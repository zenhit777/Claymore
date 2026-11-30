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

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::rc::Rc;

use claymore_device::CpuDevice;
use claymore_model_clover::{
    CloverConfig, CloverExpertCache, CloverGenerationOptions, CloverGraph, CloverGraphBackend,
    CloverLoadPlan,
};
use claymore_runtime::{
    CancellationToken, DiffusionRunOutcome, DiffusionSessionId, RuntimeConfig, ScheduledRuntime,
};
use claymore_scheduler::{
    ExecutionOutcome, QueueRunner, SchedulerConfig, TaskId, TaskKind, TaskPriority, TaskSnapshot,
    TaskSpec,
};

use crate::adapter::{
    CloverRequestPlaneRuntime, CloverSessionAdapter, HostSessionId, QueueFailure, RetireOutcome,
};
use crate::strategy::{encode_admission_request, CloverRequestStrategy};
use crate::CloverHostError;

/// Maximum number of owner drives used to deliver one terminal notification
/// (the owner's cleanup may fail and leave the notification owed; each drive
/// retries it, exactly like the C4 retirement loop). Exposed so the
/// failure-injection test can assert the budget is actually consumed rather
/// than bypassed — raising it is **not** a fix for an undeliverable notification.
pub const MAX_NOTIFICATION_DELIVERY_ATTEMPTS: usize = 64;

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
    /// Sessions whose terminal notification was still owed and had to be
    /// delivered by an owner drive before their result could be consumed.
    pub notifications_delivered: u64,
    /// Owner drives performed to deliver those notifications (a cleanup that
    /// fails is retried by the next drive).
    pub notification_drives: u64,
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
    /// Expert residency, transfer, prefetch and diffusion work all live in
    /// the runtime's single shared task graph (issue #37): the host never
    /// owns a second scheduler, so a prefetch task can depend on a diffusion
    /// step and the chain `diffusion → transfer → prefetch → compute` is
    /// expressible.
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
        // One monotonic memory tick for the shared cache: the request strategy
        // and the transfer/prefetch queue both load into the same cache, and
        // its memory manager refuses a tick that moves backwards.
        let tick = Rc::new(Cell::new(0_u64));
        let strategy_graph = CloverGraph::new(config.clone())?;
        let strategy = CloverRequestStrategy::new(
            strategy_graph,
            Rc::clone(&cache),
            checkpoint_root.as_ref(),
            load_plan.clone(),
            Rc::clone(&tick),
        );
        let runtime = ScheduledRuntime::new(RuntimeConfig::default(), scheduler_config, strategy)?;
        let adapter = CloverSessionAdapter::new(
            config.clone(),
            Rc::clone(&cache),
            checkpoint_root.as_ref(),
            load_plan,
            tick,
        );
        Ok(Self {
            runtime,
            adapter,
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
        Ok(())
    }

    /// C2 step 2: deliver the terminal notification of one session by
    /// driving its **owner** (`run_diffusion_one` semantics), and report
    /// whether the notification is now delivered.
    ///
    /// The lifecycle order of #36 §J.5 C2 is *termination → terminal
    /// notification delivered → result consumed → reclamation*. A terminal
    /// session whose notification is still owed (deferred cancellation, or a
    /// cleanup that failed) must therefore be driven by its owner before the
    /// result may be consumed.
    pub fn deliver_terminal_notification(
        &mut self,
        session: HostSessionId,
    ) -> Result<bool, CloverHostError> {
        let diffusion_session = self
            .adapter
            .diffusion_session_id(session)
            .ok_or(CloverHostError::UnknownSession(session))?;
        let mut drives = 0_u64;
        for _ in 0..MAX_NOTIFICATION_DELIVERY_ATTEMPTS {
            if !self
                .runtime
                .diffusion_terminal_notification_pending(diffusion_session)?
            {
                if drives > 0 {
                    self.metrics.notifications_delivered += 1;
                    self.metrics.notification_drives += drives;
                }
                return Ok(true);
            }
            // Driving the owner flushes the pending terminal notification
            // (and runs the owner's cleanup, which may fail and leave the
            // notification owed — the next attempt retries it).
            self.advance_session(session)?;
            drives += 1;
        }
        // Exhausted budget: the drives really performed are always accounted,
        // but a delivery is credited **only** if the final check confirms the
        // notification is no longer pending. Otherwise the counter would assert
        // a contract-C2 delivery this very call reports as missing.
        let delivered = !self
            .runtime
            .diffusion_terminal_notification_pending(diffusion_session)?;
        if drives > 0 {
            self.metrics.notification_drives += drives;
            if delivered {
                self.metrics.notifications_delivered += 1;
            }
        }
        Ok(delivered)
    }

    /// C2 step 3: consume the terminal result of one session (after
    /// termination and terminal notification, before reclamation).
    ///
    /// The terminal notification must already be delivered: a session that
    /// still owes it is refused with
    /// [`CloverHostError::TerminalNotificationPending`] — drive the owner
    /// first with [`Self::deliver_terminal_notification`].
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
            claymore_runtime::DiffusionSessionState::Cancelled => {
                self.metrics.sessions_cancelled += 1
            }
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
    // Residency prefetch plane (shared task graph, issue #37)
    // ---------------------------------------------------------------------

    /// Submit one block-level prefetch task in the runtime's shared task
    /// graph. The chunk groups are the real byte-range chunk tasks of the
    /// declared experts; the adapter keeps their payload.
    ///
    /// `dependencies` are ids of the shared graph — typically the diffusion
    /// commit step of a session (see [`Self::diffusion_session_tasks`]) — so
    /// the residency work waits for the producer step.
    pub fn stage_prefetch_block(
        &mut self,
        experts: &[(usize, usize)],
        priority: TaskPriority,
        dependencies: impl IntoIterator<Item = TaskId>,
    ) -> Result<TaskId, CloverHostError> {
        let mut chunks = Vec::new();
        for &(layer, expert) in experts {
            chunks.extend(self.adapter.expert_chunks(layer, expert)?);
        }
        let mut spec = TaskSpec::new(TaskKind::Prefetch).with_priority(priority);
        for dependency in dependencies {
            spec = spec.depends_on(dependency);
        }
        let task = self.runtime.submit_task(spec)?;
        self.adapter
            .register_queue_task(task, experts.to_vec(), &chunks);
        Ok(task)
    }

    /// Submit the Compute request that consumes a staged prefetch block in
    /// the shared graph: the request declares the prefetch task id returned
    /// by [`Self::stage_prefetch_block`] as a dependency — the
    /// scheduler↔executor dependency edge of the host. The request is a
    /// real residency-admission request for the same experts.
    pub fn stage_block_compute(
        &mut self,
        load_task: TaskId,
        experts: &[(usize, usize)],
        priority: TaskPriority,
    ) -> Result<TaskId, CloverHostError> {
        let layer = experts.first().map_or(0, |(layer, _)| *layer);
        let expert_ids: Vec<usize> = experts.iter().map(|(_, expert)| *expert).collect();
        let input =
            claymore_runtime::RequestInput::new(encode_admission_request(layer, &expert_ids));
        let task =
            self.runtime
                .submit_request(input, CancellationToken::new(), priority, [load_task])?;
        self.metrics.admission_requests += 1;
        Ok(task)
    }

    /// Drive the residency prefetch queue once (same adapter executor, the
    /// runtime's shared graph).
    pub fn run_residency_queue(&mut self) -> Result<ExecutionOutcome, CloverHostError> {
        let mut runner = QueueRunner::new(TaskKind::Prefetch, &mut self.adapter);
        let outcome = self.runtime.run_queue_one(&mut runner)?;
        match &outcome {
            ExecutionOutcome::Completed(_) => self.metrics.queue_tasks_completed += 1,
            ExecutionOutcome::Failed { .. } => self.metrics.queue_tasks_failed += 1,
            ExecutionOutcome::Idle => {}
        }
        Ok(outcome)
    }

    /// The scheduler's refusal to start a dependent compute request while its
    /// prefetch dependency is still queued: the request driver returns `None`
    /// until the prefetch task completes.
    pub fn try_start_block_compute(&mut self) -> Option<TaskId> {
        self.runtime
            .run_one()
            .ok()
            .flatten()
            .map(|execution| execution.task_id)
    }

    /// Ordered shared-graph identities of one diffusion session's plan steps:
    /// the ids a host wires its cross-domain dependencies on.
    pub fn diffusion_session_tasks(
        &self,
        session: HostSessionId,
    ) -> Result<Vec<TaskId>, CloverHostError> {
        let diffusion_session = self
            .adapter
            .diffusion_session_id(session)
            .ok_or(CloverHostError::UnknownSession(session))?;
        Ok(self
            .runtime
            .diffusion_session_tasks(diffusion_session)?
            .into_iter()
            .map(|task| task.as_raw())
            .collect())
    }

    pub fn residency_task(&self, task: TaskId) -> Result<TaskSnapshot, CloverHostError> {
        Ok(self.runtime.task(task)?)
    }

    pub fn take_queue_failures(&mut self) -> Vec<QueueFailure> {
        self.adapter.take_queue_failures()
    }

    pub fn diffusion_session_id(&self, session: HostSessionId) -> Option<DiffusionSessionId> {
        self.adapter.diffusion_session_id(session)
    }
}
