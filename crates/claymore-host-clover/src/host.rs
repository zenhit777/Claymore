//! The Clover generation host: `ScheduledRuntime` + adapter + bounded loop.
//!
//! [`CloverGenerationHost`] composes the real Clover request strategy, the
//! diffusion session lifecycle of `ScheduledRuntime`, the explicit
//! scheduler↔executor adapter and the transfer/prefetch queue for real
//! byte-range expert loads. It never calls the batch
//! `reclaim_diffusion_sessions()` (C1) — retirement is always the per-session
//! host path — and it keeps the live bound (C3) by construction: a session
//! is admitted on submit and leaves the accounting only when its result was
//! consumed and its reclamation succeeded.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use claymore_device::CpuDevice;
use claymore_model_clover::{
    CloverConfig, CloverExpertCache, CloverExpertLoadSchedule, CloverGenerationOptions,
    CloverGraph, CloverGraphBackend, CloverLoadPlan,
};
use claymore_runtime::{
    CancellationToken, DiffusionRunOutcome, DiffusionSessionId, RuntimeConfig, ScheduledRuntime,
};
use claymore_scheduler::{
    ExecutionOutcome, QueueRunner, Scheduler, SchedulerConfig, TaskId, TaskKind, TaskPriority,
    TaskSnapshot, TaskSpec,
};

use crate::adapter::{
    CloverRequestPlaneRuntime, CloverSessionAdapter, HostSessionId, QueueFailure, RetireOutcome,
};
use crate::strategy::{encode_admission_request, CloverRequestStrategy};
use crate::CloverHostError;

/// Cumulative host counters. `sessions_completed` / `sessions_cancelled` /
/// `sessions_failed` are accounted at retirement from the terminal result,
/// so they count results the host actually consumed and reclaimed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CloverHostMetrics {
    pub sessions_submitted: u64,
    pub sessions_completed: u64,
    pub sessions_cancelled: u64,
    pub sessions_failed: u64,
    /// Successful `retire` calls.
    pub retires: u64,
    /// Retirements that first reported `reclaimed == false` (C4/§J.5).
    pub deferred_retires: u64,
    /// Total `retire_diffusion_session` attempts beyond the first.
    pub reclaim_retries: u64,
    /// Owner-driven drives performed to flush deferred notifications.
    pub deferred_flushes: u64,
    pub max_retained_sessions: usize,
    pub max_retained_tasks: usize,
    pub admission_requests: u64,
    pub queue_tasks_completed: u64,
    pub queue_tasks_failed: u64,
}

/// CPU Clover generation host. `B` is the graph backend of the generation
/// sessions (the real `CloverCpuBackend` in production-shaped tests, a
/// wrapper in failure-injection tests).
pub struct CloverGenerationHost<B: CloverGraphBackend> {
    runtime: CloverRequestPlaneRuntime,
    adapter: CloverSessionAdapter<B>,
    /// Shared request/transfer scheduler for generation sessions lives in
    /// `runtime`; this dedicated graph carries the `CloverExpertLoadSchedule`
    /// prefetch tasks and the compute tasks that depend on them.
    residency: Scheduler,
    cache: Rc<RefCell<CloverExpertCache<CpuDevice>>>,
    /// Largest admitted plan step count: the multiplier of the C3 task bound
    /// (kept across retirements so the bound holds at zero live sessions).
    max_plan_steps: usize,
    metrics: CloverHostMetrics,
}

impl<B: CloverGraphBackend> CloverGenerationHost<B> {
    /// Build the host over the shared graph configuration, the shared expert
    /// cache, and the checkpoint's real load plan.
    pub fn new(
        config: &CloverConfig,
        cache: Rc<RefCell<CloverExpertCache<CpuDevice>>>,
        checkpoint_root: impl AsRef<Path>,
        load_plan: CloverLoadPlan,
    ) -> Result<Self, CloverHostError> {
        let scheduler_config = SchedulerConfig::default();
        let strategy_graph = CloverGraph::new(config.clone())?;
        let strategy = CloverRequestStrategy::new(
            strategy_graph,
            Rc::clone(&cache),
            checkpoint_root.as_ref(),
            load_plan.clone(),
        );
        let runtime = ScheduledRuntime::new(RuntimeConfig::default(), scheduler_config, strategy)?;
        let adapter = CloverSessionAdapter::new(
            config.clone(),
            Rc::clone(&cache),
            checkpoint_root.as_ref(),
            load_plan,
        );
        Ok(Self {
            runtime,
            adapter,
            residency: Scheduler::new(scheduler_config)?,
            cache,
            max_plan_steps: 0,
            metrics: CloverHostMetrics::default(),
        })
    }

    pub fn runtime(&self) -> &CloverRequestPlaneRuntime {
        &self.runtime
    }

    pub fn runtime_mut(&mut self) -> &mut CloverRequestPlaneRuntime {
        &mut self.runtime
    }

    pub fn adapter(&self) -> &CloverSessionAdapter<B> {
        &self.adapter
    }

    pub fn adapter_mut(&mut self) -> &mut CloverSessionAdapter<B> {
        &mut self.adapter
    }

    pub fn cache(&self) -> &Rc<RefCell<CloverExpertCache<CpuDevice>>> {
        &self.cache
    }

    pub fn host_metrics(&self) -> CloverHostMetrics {
        self.metrics
    }

    // ---------------------------------------------------------------------
    // C3 accounting and bound
    // ---------------------------------------------------------------------

    /// `sessions_en_attente`: sessions whose terminal result has not been
    /// consumed or whose terminal notification is still owed, **plus** the
    /// non-terminal sessions still alive — exactly the sessions the adapter
    /// still owns before retirement removes them.
    pub fn sessions_en_attente(&self) -> usize {
        self.adapter.live_sessions()
    }

    pub fn retained_diffusion_sessions(&self) -> usize {
        self.runtime.retained_diffusion_sessions()
    }

    pub fn retained_diffusion_tasks(&self) -> usize {
        self.runtime.retained_diffusion_tasks()
    }

    /// Debug helper: enforces the C3 bound on the live counters. The task
    /// bound uses the largest plan step count admitted so far (all sessions
    /// share the plan shape in practice).
    pub fn assert_bounded(&self) {
        let en_attente = self.sessions_en_attente();
        assert!(
            self.retained_diffusion_sessions() <= en_attente,
            "C3 violated: retained_diffusion_sessions {} > sessions_en_attente {}",
            self.retained_diffusion_sessions(),
            en_attente,
        );
        let max_plan_steps = self.max_plan_steps;
        assert!(
            self.retained_diffusion_tasks() <= en_attente.saturating_mul(max_plan_steps),
            "C3 violated: retained_diffusion_tasks {} > sessions_en_attente {} × plan steps {}",
            self.retained_diffusion_tasks(),
            en_attente,
            max_plan_steps,
        );
    }

    fn record_bounds(&mut self) {
        self.metrics.max_retained_sessions = self
            .metrics
            .max_retained_sessions
            .max(self.retained_diffusion_sessions());
        self.metrics.max_retained_tasks = self
            .metrics
            .max_retained_tasks
            .max(self.retained_diffusion_tasks());
    }

    // ---------------------------------------------------------------------
    // Generation session lifecycle
    // ---------------------------------------------------------------------

    /// Admit one generation session: real Clover executor over the shared
    /// graph configuration, registered key, admitted diffusion plan.
    pub fn submit(
        &mut self,
        backend: B,
        prompt: Vec<u32>,
        options: CloverGenerationOptions,
        cancellation: CancellationToken,
        priority: TaskPriority,
    ) -> Result<HostSessionId, CloverHostError> {
        let (id, _session) = self.adapter.open_session(
            &mut self.runtime,
            backend,
            prompt,
            options,
            cancellation,
            priority,
        )?;
        self.max_plan_steps = self.max_plan_steps.max(
            self.adapter
                .plan_steps(id)
                .expect("just-opened session has a plan"),
        );
        self.metrics.sessions_submitted += 1;
        self.record_bounds();
        self.assert_bounded();
        Ok(id)
    }

    /// Execute at most one ready diffusion step of one session.
    pub fn advance_session(
        &mut self,
        session: HostSessionId,
    ) -> Result<DiffusionRunOutcome, CloverHostError> {
        let outcome = self.adapter.advance(&mut self.runtime, session)?;
        self.record_bounds();
        self.assert_bounded();
        Ok(outcome)
    }

    /// Drive one step for every live session, in deterministic session order,
    /// and additionally poll the residency/transfer queues and the request
    /// plane once. Bounded and non-blocking: returns `true` if any work was
    /// made, so the caller loops until it returns `false` (`Idle` behaviour).
    pub fn drain_ready(&mut self) -> Result<bool, CloverHostError> {
        let mut worked = false;
        let ids: Vec<HostSessionId> = self.adapter.live_session_ids().collect();
        for id in ids {
            if self
                .adapter
                .live_state(&self.runtime, id)
                .is_some_and(|state| {
                    matches!(
                        state,
                        claymore_runtime::DiffusionSessionState::Completed
                            | claymore_runtime::DiffusionSessionState::Failed
                            | claymore_runtime::DiffusionSessionState::Cancelled
                    )
                })
            {
                continue;
            }
            if !matches!(self.advance_session(id)?, DiffusionRunOutcome::Idle) {
                worked = true;
            }
        }
        if !matches!(self.run_transfer_queue()?, ExecutionOutcome::Idle) {
            worked = true;
        }
        if !matches!(self.run_residency_queue()?, ExecutionOutcome::Idle) {
            worked = true;
        }
        if self.runtime.run_one()?.is_some() {
            worked = true;
        }
        self.record_bounds();
        self.assert_bounded();
        Ok(worked)
    }

    /// Drain every live session, queue and request to completion (all work
    /// bounded; each inner step performs at most one unit).
    pub fn drain_all(&mut self) -> Result<(), CloverHostError> {
        while self.drain_ready()? {}
        Ok(())
    }

    /// Preferred cancellation (§J.5 C5): adapter-carrying, synchronous
    /// notification, following retire reclaims immediately.
    pub fn cancel(&mut self, session: HostSessionId) -> Result<(), CloverHostError> {
        self.adapter
            .cancel_with_executor(&mut self.runtime, session)?;
        self.metrics.sessions_cancelled += 1;
        Ok(())
    }

    /// Deferred cancellation (§J.5 C5): without the owning adapter; the
    /// following `retire` reports `reclaimed == false` until the owner is
    /// driven. Only used where the adapter must not be reached; `cancel` is
    /// preferred when it is.
    pub fn cancel_without_executor(
        &mut self,
        session: HostSessionId,
    ) -> Result<(), CloverHostError> {
        self.adapter
            .cancel_without_executor(&mut self.runtime, session)?;
        self.metrics.sessions_cancelled += 1;
        Ok(())
    }

    /// C2 step 3: consume the terminal result of one session (after
    /// termination and terminal notification, before reclamation).
    pub fn consume(
        &mut self,
        session: HostSessionId,
    ) -> Result<claymore_model_clover::CloverGenerationOutput, CloverHostError> {
        self.adapter.consume(&self.runtime, session)
    }

    /// C2 step 4 + C4: retire one consumed terminal session through the only
    /// legal host path, with the owner-driven retry loop for deferred
    /// notifications. Metrics record deferred flushes and reclaim retries.
    pub fn retire(&mut self, session: HostSessionId) -> Result<RetireOutcome, CloverHostError> {
        let outcome = self.adapter.retire(&mut self.runtime, session)?;
        self.metrics.retires += 1;
        if outcome.deferred {
            self.metrics.deferred_retires += 1;
            self.metrics.deferred_flushes += outcome.deferred_flushes as u64;
            self.metrics.reclaim_retries += (outcome.reclaimed_attempts - 1) as u64;
        }
        match outcome.result_state {
            claymore_runtime::DiffusionSessionState::Completed => {
                self.metrics.sessions_completed += 1
            }
            claymore_runtime::DiffusionSessionState::Cancelled => {}
            claymore_runtime::DiffusionSessionState::Failed => self.metrics.sessions_failed += 1,
            other => unreachable!("retirement only reports terminal states: {other:?}"),
        }
        self.record_bounds();
        self.assert_bounded();
        Ok(outcome)
    }

    // ---------------------------------------------------------------------
    // Request plane: real Clover residency admission
    // ---------------------------------------------------------------------

    /// Submit one residency-admission request for the declared experts of one
    /// layer. The request is a real Clover strategy execution against the
    /// shared expert cache.
    pub fn submit_admission(
        &mut self,
        layer: usize,
        experts: &[usize],
        priority: TaskPriority,
    ) -> Result<TaskId, CloverHostError> {
        let input = claymore_runtime::RequestInput::new(encode_admission_request(layer, experts));
        let task = self
            .runtime
            .submit_request(input, CancellationToken::new(), priority, [])?;
        self.metrics.admission_requests += 1;
        Ok(task)
    }

    /// Run one scheduled Compute request; a Completed report carries the
    /// typed `CloverAdmissionSummary` JSON in `output.payload`
    /// ([`crate::strategy::CloverAdmissionSummary::decode`]).
    pub fn run_request_one(
        &mut self,
    ) -> Result<Option<claymore_runtime::ScheduledExecution>, CloverHostError> {
        Ok(self.runtime.run_one()?)
    }

    // ---------------------------------------------------------------------
    // Transfer queue plane (tasks on the runtime's shared scheduler)
    // ---------------------------------------------------------------------

    /// Submit one Transfer task that loads the given (layer, expert) pairs:
    /// the real byte-range chunk descriptors are built from the checkpoint
    /// load plan and registered as the adapter's queue payload.
    pub fn stage_transfer(
        &mut self,
        experts: &[(usize, usize)],
        priority: TaskPriority,
        dependencies: impl IntoIterator<Item = TaskId>,
    ) -> Result<TaskId, CloverHostError> {
        let mut chunks = Vec::new();
        for &(layer, expert) in experts {
            chunks.extend(self.adapter.expert_chunks(layer, expert)?);
        }
        let mut spec = TaskSpec::new(TaskKind::Transfer).with_priority(priority);
        for dependency in dependencies {
            spec = spec.depends_on(dependency);
        }
        let task = self.runtime.submit_task(spec)?;
        self.adapter
            .register_queue_task(task, experts.to_vec(), &chunks);
        Ok(task)
    }

    /// Drive the transfer queue once through the adapter (the executor that
    /// streams the registered byte ranges through the shared cache).
    pub fn run_transfer_queue(&mut self) -> Result<ExecutionOutcome, CloverHostError> {
        let mut runner = QueueRunner::new(TaskKind::Transfer, &mut self.adapter);
        let outcome = self.runtime.run_queue_one(&mut runner)?;
        match &outcome {
            ExecutionOutcome::Completed(_) => self.metrics.queue_tasks_completed += 1,
            ExecutionOutcome::Failed { .. } => self.metrics.queue_tasks_failed += 1,
            ExecutionOutcome::Idle => {}
        }
        self.record_bounds();
        Ok(outcome)
    }

    // ---------------------------------------------------------------------
    // Residency prefetch plane (CloverExpertLoadSchedule graph)
    // ---------------------------------------------------------------------

    /// Submit one block-level prefetch task through the real
    /// `CloverExpertLoadSchedule::submit_block` on the host's residency
    /// graph. The chunk groups are the real byte-range chunk tasks; the
    /// adapter keeps their payload.
    pub fn stage_prefetch_block(
        &mut self,
        experts: &[(usize, usize)],
        priority: TaskPriority,
    ) -> Result<TaskId, CloverHostError> {
        let mut groups = Vec::with_capacity(experts.len());
        let mut all = Vec::new();
        for &(layer, expert) in experts {
            let group = self.adapter.expert_chunks(layer, expert)?;
            all.extend(group.iter().cloned());
            groups.push(group);
        }
        let schedule =
            CloverExpertLoadSchedule::submit_block(&mut self.residency, groups, priority)?;
        let task = schedule.load_task();
        self.adapter
            .register_queue_task(task, experts.to_vec(), &all);
        Ok(task)
    }

    /// Submit the Compute task that consumes a staged prefetch block on the
    /// residency graph: `TaskSpec::depends_on` the prefetch task id returned
    /// by [`Self::stage_prefetch_block`] — the scheduler↔executor dependency
    /// edge of the host.
    pub fn stage_block_compute(
        &mut self,
        load_task: TaskId,
        priority: TaskPriority,
    ) -> Result<TaskId, CloverHostError> {
        let mut spec = TaskSpec::new(TaskKind::Compute).with_priority(priority);
        spec = spec.depends_on(load_task);
        Ok(self.residency.submit(spec)?)
    }

    /// Drive the residency prefetch queue once (same adapter executor, the
    /// dedicated residency graph).
    pub fn run_residency_queue(&mut self) -> Result<ExecutionOutcome, CloverHostError> {
        let mut runner = QueueRunner::new(TaskKind::Prefetch, &mut self.adapter);
        let outcome = runner.run_one(&mut self.residency)?;
        match &outcome {
            ExecutionOutcome::Completed(_) => self.metrics.queue_tasks_completed += 1,
            ExecutionOutcome::Failed { .. } => self.metrics.queue_tasks_failed += 1,
            ExecutionOutcome::Idle => {}
        }
        Ok(outcome)
    }

    /// The scheduler's refusal to start a dependent compute task while its
    /// prefetch dependency is still queued (`None` until the prefetch task
    /// completes).
    pub fn try_start_block_compute(&mut self) -> Option<TaskId> {
        self.residency.start_next(TaskKind::Compute)
    }

    pub fn residency_task(&self, task: TaskId) -> Result<TaskSnapshot, CloverHostError> {
        Ok(self.residency.task(task)?)
    }

    pub fn take_queue_failures(&mut self) -> Vec<QueueFailure> {
        self.adapter.take_queue_failures()
    }

    pub fn diffusion_session_id(&self, session: HostSessionId) -> Option<DiffusionSessionId> {
        self.adapter.diffusion_session_id(session)
    }
}
