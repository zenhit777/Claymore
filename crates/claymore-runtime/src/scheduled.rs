//! Request-to-task orchestration for the M7 scheduler.
//!
//! This adapter keeps the existing synchronous GenerationStrategy contract,
//! while allowing requests to wait behind task dependencies and priority
//! ordering. It executes only Compute tasks; transfer and prefetch queues are
//! driven by their own owner-thread QueueRunner instances.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::time::Instant;

use claymore_scheduler::{
    ExecutionOutcome, QueueRunner, Scheduler, SchedulerConfig, SchedulerError, TaskExecutor,
    TaskId, TaskKind, TaskPriority, TaskSnapshot, TaskSpec,
};
use thiserror::Error;

use crate::{
    CancellationToken, DiffusionError, DiffusionExecutor, DiffusionExecutorKey, DiffusionMetrics,
    DiffusionOrchestrator, DiffusionPlan, DiffusionReclaimReport, DiffusionRetryPolicy,
    DiffusionRunOutcome, DiffusionSessionId, DiffusionSessionReclaim, DiffusionSessionSnapshot,
    DiffusionSessionState, DiffusionTaskId, ExecutionReport, GenerationStrategy, HardwareProfile,
    HardwareProfileError, RequestInput, RequestState, Runtime, RuntimeConfig, RuntimeError,
};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ScheduledRuntimeError {
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
    #[error(transparent)]
    Scheduler(#[from] SchedulerError),
    #[error(transparent)]
    Profile(#[from] HardwareProfileError),
    #[error("scheduled request payload missing for task {0:?}")]
    MissingRequest(TaskId),
    #[error("Compute tasks must be submitted through submit_request")]
    ComputeTaskRequiresRequest,
    #[error("the Compute queue is reserved for ScheduledRuntime::run_one")]
    ComputeQueueReserved,
    #[error(
        "task {0:?} is a diffusion step: cancelling diffusion work goes through \
         cancel_diffusion / cancel_diffusion_with_executor, never through the request-side API"
    )]
    DiffusionStepOnRequestApi(TaskId),
    #[error(transparent)]
    Diffusion(#[from] DiffusionError),
}

/// A request report paired with the scheduler task that drove it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledExecution {
    pub task_id: TaskId,
    pub report: ExecutionReport,
}

/// One host retirement attempt on a terminal diffusion session (issue #36),
/// produced by [`ScheduledRuntime::retire_diffusion_session`]. `result` is
/// the terminal snapshot retrieved strictly before any purge, so the host
/// holds the result in every outcome; `reclaimed` reports whether the
/// orchestration state was actually removed (it stays `false` while the
/// terminal notification has not been delivered to the owning adapter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionRetiredSession {
    pub session: DiffusionSessionId,
    pub result: DiffusionSessionSnapshot,
    pub reclaimed: bool,
}

/// Cumulative request/compute timing for one ScheduledRuntime instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScheduledRuntimeMetrics {
    pub requests_started: u64,
    pub requests_completed: u64,
    pub requests_failed: u64,
    pub requests_cancelled: u64,
    pub total_execution_ns: u64,
    pub max_execution_ns: u64,
}

/// Bridges request lifecycle to deterministic Compute scheduling.
///
/// One shared task graph (issue #37): the scheduler and strategy are owned by
/// this value and never moved to worker threads; the diffusion orchestrator
/// is built over the *same* `Scheduler` instance
/// ([`DiffusionOrchestrator::from_shared_scheduler`]), so diffusion steps,
/// opaque requests and transfer/prefetch work live in one dependency graph
/// with one identity space. Cross-domain edges (`diffusion → transfer →
/// prefetch → compute`) are declared with
/// [`DiffusionTaskId::as_raw`]-revealed step ids; request-side cancellation
/// of diffusion-owned steps stays refused
/// ([`ScheduledRuntimeError::DiffusionStepOnRequestApi`]).
///
/// A request becomes a completed scheduler task only after the runtime
/// returns a Completed report. Failed and cancelled reports propagate to
/// dependent tasks through the scheduler state machine.
pub struct ScheduledRuntime<S> {
    runtime: Runtime<S>,
    /// The single shared graph: request/transfer/prefetch queues here, and
    /// the diffusion orchestrator drives the same instance.
    scheduler: Rc<RefCell<Scheduler>>,
    diffusion: DiffusionOrchestrator,
    pending: BTreeMap<TaskId, (RequestInput, CancellationToken)>,
    metrics: ScheduledRuntimeMetrics,
    last_cancelled_generation: u64,
}

impl<S: GenerationStrategy> ScheduledRuntime<S> {
    pub fn new(
        runtime_config: RuntimeConfig,
        scheduler_config: SchedulerConfig,
        strategy: S,
    ) -> Result<Self, ScheduledRuntimeError> {
        let scheduler = Rc::new(RefCell::new(Scheduler::new(scheduler_config)?));
        Ok(Self {
            runtime: Runtime::new(runtime_config, strategy)?,
            scheduler: Rc::clone(&scheduler),
            diffusion: DiffusionOrchestrator::from_shared_scheduler(scheduler),
            pending: BTreeMap::new(),
            metrics: ScheduledRuntimeMetrics::default(),
            last_cancelled_generation: 0,
        })
    }

    /// Construct the scheduler from a validated hardware profile.
    pub fn from_profile(
        profile: &HardwareProfile,
        strategy: S,
    ) -> Result<Self, ScheduledRuntimeError> {
        Self::new(
            RuntimeConfig::default(),
            profile.scheduler_config()?,
            strategy,
        )
    }

    /// Submit a Transfer or Prefetch task into the same dependency graph
    /// used by scheduled Compute requests.
    pub fn submit_task(&mut self, spec: TaskSpec) -> Result<TaskId, ScheduledRuntimeError> {
        if spec.kind == TaskKind::Compute {
            return Err(ScheduledRuntimeError::ComputeTaskRequiresRequest);
        }
        let task_id = self.scheduler.borrow_mut().submit(spec)?;
        self.prune_cancelled_requests();
        Ok(task_id)
    }

    /// Drive a non-Compute queue against this runtime's shared task graph.
    /// This is the integration point for MemoryTaskExecutor and
    /// CudaTransferExecutor; their QueueRunner must stay on its owner thread.
    /// Since issue #37 the same graph also carries diffusion steps, so a
    /// transfer/prefetch task may depend on a diffusion step (and its
    /// readiness, cancellation and failure propagate through that edge).
    ///
    /// Reentrancy (#37): the graph borrow spans exactly `runner.run_one`, and
    /// the runner is handed `&mut Scheduler` — never this runtime, never the
    /// `Rc<RefCell<Scheduler>>` handle — so a callback cannot take a second
    /// borrow of the graph while this one is held. A `BorrowMutError` on the
    /// shared graph is unreachable from any public API of this crate: the
    /// handle is never returned (`crate::SharedGraphId` carries identity
    /// only), and every entry point takes `&mut self`, which safe Rust already
    /// excludes from re-entering. The diffusion plane releases its borrow
    /// before the adapter step runs
    /// (`DiffusionOrchestrator::run_one`, pinned by
    /// `shared_graph_borrow_is_released_before_execute_step`).
    pub fn run_queue_one<E: TaskExecutor>(
        &mut self,
        runner: &mut QueueRunner<E>,
    ) -> Result<ExecutionOutcome, ScheduledRuntimeError> {
        if runner.kind() == TaskKind::Compute {
            return Err(ScheduledRuntimeError::ComputeQueueReserved);
        }
        let outcome = runner.run_one(&mut self.scheduler.borrow_mut())?;
        self.prune_cancelled_requests();
        Ok(outcome)
    }

    pub fn submit_request(
        &mut self,
        input: RequestInput,
        cancellation: CancellationToken,
        priority: TaskPriority,
        dependencies: impl IntoIterator<Item = TaskId>,
    ) -> Result<TaskId, ScheduledRuntimeError> {
        let mut spec = TaskSpec::new(TaskKind::Compute).with_priority(priority);
        for dependency in dependencies {
            spec = spec.depends_on(dependency);
        }
        let task_id = self.scheduler.borrow_mut().submit(spec)?;
        self.pending.insert(task_id, (input, cancellation));
        self.prune_cancelled_requests();
        Ok(task_id)
    }

    /// Ordered shared-graph identities of one diffusion session's plan steps
    /// (issue #37). A host uses these to declare cross-domain dependencies
    /// before any step has run — e.g. a device transfer that must wait for
    /// the session's `CommitBlock` step:
    /// `submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(tasks[last].as_raw()))`.
    pub fn diffusion_session_tasks(
        &self,
        session: DiffusionSessionId,
    ) -> Result<Vec<DiffusionTaskId>, ScheduledRuntimeError> {
        Ok(self.diffusion.session_tasks(session)?)
    }

    /// Issue the diffusion executor key bound to this adapter instance, for one
    /// session. After reclaiming that session, an adapter whose lifecycle is
    /// reusable may register again; an adapter closed at `on_session_end`
    /// (Clover) is refused — the next generation needs a new instance
    /// (M11.4 review P1/P2/P1 c).
    pub fn register_diffusion_executor<E: DiffusionExecutor + ?Sized>(
        &mut self,
        adapter: &E,
    ) -> Result<DiffusionExecutorKey, ScheduledRuntimeError> {
        Ok(self.diffusion.register_executor(adapter)?)
    }

    /// Admit a block-based diffusion plan through the ScheduledRuntime facade.
    ///
    /// The plan's steps join the single shared task graph as a serial
    /// dependency chain (issue #37) — the same graph that carries opaque
    /// requests and transfer/prefetch work, so downstream queues may depend
    /// on step ids revealed by [`DiffusionTaskId::as_raw`] /
    /// [`Self::diffusion_session_tasks`], and cancellation or failure of a
    /// session propagates through those edges. Deterministic ordering (one
    /// queue per kind, priority then FIFO by admission) is preserved. The
    /// step identities are typed separately (`DiffusionTaskId`), and the
    /// request-side `cancel_queued` refuses ids owned by a live diffusion
    /// session (M11.4 review P7 contract, kept after unification).
    pub fn submit_diffusion(
        &mut self,
        plan: DiffusionPlan,
        cancellation: CancellationToken,
        priority: TaskPriority,
        executor: DiffusionExecutorKey,
    ) -> Result<DiffusionSessionId, ScheduledRuntimeError> {
        Ok(self
            .diffusion
            .submit(plan, cancellation, priority, executor)?)
    }

    /// Execute at most one ready diffusion step of the session owned by
    /// `executor`, on the adapter instance the key was registered with.
    /// A granted step replay (issue #34) resumes before any new selection:
    /// the next call on the same key re-runs the failed step, never other
    /// work.
    pub fn run_diffusion_one<E: DiffusionExecutor + ?Sized>(
        &mut self,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) -> Result<DiffusionRunOutcome, ScheduledRuntimeError> {
        Ok(self.diffusion.run_one(executor, adapter)?)
    }

    /// The replay budget applied to diffusion sessions submitted from now on
    /// (issue #34); already-admitted sessions keep the policy captured at
    /// their `submit`.
    pub fn diffusion_retry_policy(&self) -> DiffusionRetryPolicy {
        self.diffusion.retry_policy()
    }

    /// Set the replay budget for future diffusion submissions (issue #34).
    pub fn set_diffusion_retry_policy(&mut self, policy: DiffusionRetryPolicy) {
        self.diffusion.set_retry_policy(policy);
    }

    /// The diffusion orchestrator's ready steps in scheduler selection order
    /// (issue #33 fairness rotation), with foreign request/transfer work
    /// excluded.
    pub fn ready_diffusion_steps(&self) -> Vec<DiffusionTaskId> {
        self.diffusion.ready_steps()
    }

    pub fn diffusion_session(
        &self,
        id: DiffusionSessionId,
    ) -> Result<DiffusionSessionSnapshot, ScheduledRuntimeError> {
        Ok(self.diffusion.session(id)?)
    }

    /// Whether the terminal notification of `id` is still owed to its owning
    /// adapter (issue #36 contract C2, issue #61 host integration).
    ///
    /// The lifecycle order is *termination → terminal notification delivered →
    /// result consumed → reclamation*: a host must not consume the terminal
    /// result while this is `true`.
    pub fn diffusion_terminal_notification_pending(
        &self,
        id: DiffusionSessionId,
    ) -> Result<bool, ScheduledRuntimeError> {
        Ok(self.diffusion.terminal_notification_pending(id)?)
    }

    pub fn diffusion_metrics(&self) -> DiffusionMetrics {
        self.diffusion.metrics()
    }

    /// Cancel a diffusion session through the runtime facade.
    ///
    /// Lifecycle ordering (issue #36): cancelling without the owning executor
    /// defers the terminal notification — the owning adapter never sees
    /// `on_session_end` from this call — and therefore defers reclamation:
    /// [`Self::retire_diffusion_session`] keeps reporting `reclaimed: false`
    /// until a subsequent owner-driven [`Self::run_diffusion_one`] (or a
    /// [`Self::cancel_diffusion_with_executor`]-style flush, for a session
    /// still queued) delivers the notification. Use
    /// [`Self::cancel_diffusion_with_executor`] when the host can reach the
    /// owning adapter: it flushes the owner cleanup synchronously, so the
    /// retirement that follows reclaims immediately.
    pub fn cancel_diffusion(
        &mut self,
        id: DiffusionSessionId,
    ) -> Result<(), ScheduledRuntimeError> {
        self.diffusion.cancel(id)?;
        Ok(())
    }

    /// Cancel a diffusion session and synchronously deliver its terminal
    /// notification to the owning adapter (issue #36). This is the safe host
    /// cancellation path: `on_session_end` runs on the bound instance, so a
    /// following [`Self::retire_diffusion_session`] reclaims without waiting
    /// for another owner-driven step.
    pub fn cancel_diffusion_with_executor<E: DiffusionExecutor + ?Sized>(
        &mut self,
        id: DiffusionSessionId,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) -> Result<(), ScheduledRuntimeError> {
        self.diffusion.cancel_with_executor(id, executor, adapter)?;
        Ok(())
    }

    /// Reclaim closed diffusion sessions (bounded retention, P8). Batch form:
    /// it purges *every* closed session whose terminal notification has been
    /// delivered, so a host must only call it once it has retrieved the
    /// results of all of them. The per-session host path is
    /// [`Self::retire_diffusion_session`].
    pub fn reclaim_diffusion_sessions(&mut self) -> DiffusionReclaimReport {
        self.diffusion.reclaim_closed_sessions()
    }

    /// Host-side retirement of one terminal diffusion session (issue #36):
    /// the retrieval-before-purge ordering is enforced by this public
    /// host-ready boundary, not by host discipline.
    ///
    /// Ordering: the terminal snapshot is retrieved first, then the session's
    /// orchestration state (record, plan, task index, terminal task records,
    /// executor key) is reclaimed. The retrieved result is returned in the
    /// retirement itself, so the result is never lost even when the purge
    /// succeeds. Outcomes:
    ///
    /// * `Ok(None)` — the session is not terminal: nothing was reclaimed, the
    ///   session and its result budget stay retained (defined skip, not an
    ///   error).
    /// * `Ok(Some { reclaimed: true, .. })` — the result was retrieved and
    ///   every record was removed.
    /// * `Ok(Some { reclaimed: false, .. })` — the session is terminal but
    ///   its terminal notification has not been delivered (cleanup failed, or
    ///   [`Self::cancel_diffusion`] without the executor): the result is
    ///   returned again and the session stays retained. Deliver the
    ///   notification by driving the owner with [`Self::run_diffusion_one`],
    ///   then retire again.
    /// * `Err(Diffusion(UnknownSession))` — the session id is unknown,
    ///   including one retired by an earlier retirement.
    pub fn retire_diffusion_session(
        &mut self,
        session: DiffusionSessionId,
    ) -> Result<Option<DiffusionRetiredSession>, ScheduledRuntimeError> {
        // Retrieval strictly precedes any reclaim attempt: the host-visible
        // result outlives the purge by construction.
        let result = self.diffusion.session(session)?;
        if !matches!(
            result.state,
            DiffusionSessionState::Completed
                | DiffusionSessionState::Failed
                | DiffusionSessionState::Cancelled
        ) {
            return Ok(None);
        }
        let reclaimed = match self.diffusion.reclaim_session(session)? {
            DiffusionSessionReclaim::Reclaimed => true,
            DiffusionSessionReclaim::DeferredTerminalNotification
            | DiffusionSessionReclaim::NotTerminal => false,
        };
        Ok(Some(DiffusionRetiredSession {
            session,
            result,
            reclaimed,
        }))
    }

    /// Live sessions retained by the diffusion orchestrator (issue #36):
    /// bounded by the host retiring each terminal session after consuming its
    /// result.
    pub fn retained_diffusion_sessions(&self) -> usize {
        self.diffusion.retained_sessions()
    }

    /// Task-index entries retained by the diffusion orchestrator (issue #36).
    pub fn retained_diffusion_tasks(&self) -> usize {
        self.diffusion.retained_tasks()
    }

    /// Execute at most one ready Compute request. Blocked requests remain
    /// queued until their scheduler dependencies have been confirmed complete.
    /// Only tasks registered as requests by `submit_request` are eligible:
    /// diffusion steps live in the same Compute queue of the shared graph
    /// (issue #37) and are selected exclusively through
    /// [`Self::run_diffusion_one`] with the owning session's executor filter.
    pub fn run_one(&mut self) -> Result<Option<ScheduledExecution>, ScheduledRuntimeError> {
        // The pending map is moved out to let the selection filter borrow it
        // while the shared graph is mutably borrowed; it is restored whatever
        // the selection outcome is.
        let pending = std::mem::take(&mut self.pending);
        let started = self
            .scheduler
            .borrow_mut()
            .start_next_where(TaskKind::Compute, |task_id| pending.contains_key(&task_id));
        self.pending = pending;
        let Some(task_id) = started else {
            return Ok(None);
        };
        let Some((input, cancellation)) = self.pending.remove(&task_id) else {
            self.scheduler.borrow_mut().fail(task_id)?;
            return Err(ScheduledRuntimeError::MissingRequest(task_id));
        };
        self.metrics.requests_started = self.metrics.requests_started.saturating_add(1);
        let started_at = Instant::now();
        let execution = catch_unwind(AssertUnwindSafe(|| {
            self.runtime.execute(input, cancellation)
        }))
        .unwrap_or_else(|payload| {
            let message = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("generation strategy panicked with a non-string payload");
            Err(RuntimeError::StrategyFailed(format!(
                "generation strategy panicked: {message}"
            )))
        });
        let report = match execution {
            Ok(report) => report,
            Err(error) => {
                self.record_execution_time(started_at);
                self.metrics.requests_failed = self.metrics.requests_failed.saturating_add(1);
                self.scheduler.borrow_mut().fail(task_id)?;
                self.prune_cancelled_requests();
                return Err(error.into());
            }
        };
        self.record_execution_time(started_at);
        match report.state {
            RequestState::Completed => {
                self.scheduler.borrow_mut().complete(task_id)?;
                self.metrics.requests_completed = self.metrics.requests_completed.saturating_add(1);
            }
            RequestState::Failed => {
                self.scheduler.borrow_mut().fail(task_id)?;
                self.prune_cancelled_requests();
                self.metrics.requests_failed = self.metrics.requests_failed.saturating_add(1);
            }
            RequestState::Cancelled => {
                self.scheduler.borrow_mut().cancel_running(task_id)?;
                self.prune_cancelled_requests();
                self.metrics.requests_cancelled = self.metrics.requests_cancelled.saturating_add(1);
            }
            RequestState::Created | RequestState::Running => {
                // Runtime::execute is synchronous and must always return a
                // terminal report. Treat a contract violation as a task failure.
                self.scheduler.borrow_mut().fail(task_id)?;
                self.prune_cancelled_requests();
                self.metrics.requests_failed = self.metrics.requests_failed.saturating_add(1);
                return Err(ScheduledRuntimeError::Runtime(
                    RuntimeError::StrategyFailed(
                        "runtime returned a non-terminal execution report".to_owned(),
                    ),
                ));
            }
        }
        Ok(Some(ScheduledExecution { task_id, report }))
    }

    /// Cancel a request that has not started. Running requests must be
    /// cancelled through their shared CancellationToken.
    ///
    /// Diffusion steps live in the same shared graph (issue #37) but are NOT
    /// request-side work: cancelling one through this API would strand its
    /// session, so ids owned by a live diffusion session are refused with
    /// [`ScheduledRuntimeError::DiffusionStepOnRequestApi`]. Diffusion work is
    /// cancelled through [`Self::cancel_diffusion`], which also propagates to
    /// dependent request/transfer/prefetch tasks through the graph.
    pub fn cancel_queued(&mut self, task_id: TaskId) -> Result<(), ScheduledRuntimeError> {
        if self.diffusion.owns_task(task_id) {
            return Err(ScheduledRuntimeError::DiffusionStepOnRequestApi(task_id));
        }
        self.scheduler.borrow_mut().cancel(task_id)?;
        self.prune_cancelled_requests();
        Ok(())
    }

    fn prune_cancelled_requests(&mut self) {
        let (generation, task_ids) = self
            .scheduler
            .borrow()
            .cancelled_task_ids_since(self.last_cancelled_generation);
        self.last_cancelled_generation = generation;
        for task_id in task_ids {
            self.pending.remove(&task_id);
        }
    }

    pub fn pending_request_count(&self) -> usize {
        self.pending.len()
    }

    fn record_execution_time(&mut self, started_at: Instant) {
        let elapsed_ns = started_at.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.metrics.total_execution_ns =
            self.metrics.total_execution_ns.saturating_add(elapsed_ns);
        self.metrics.max_execution_ns = self.metrics.max_execution_ns.max(elapsed_ns);
    }

    pub fn metrics(&self) -> ScheduledRuntimeMetrics {
        self.metrics
    }

    /// Inspect any task of the shared graph (issue #37): requests, transfer
    /// and prefetch tasks, and — since unification — the step tasks of live
    /// diffusion sessions too (as revealed by `DiffusionTaskId::as_raw`).
    pub fn task(&self, task_id: TaskId) -> Result<TaskSnapshot, SchedulerError> {
        self.scheduler.borrow().task(task_id)
    }

    /// Ready Compute tasks. Since issue #37 the Compute queue is shared with
    /// diffusion steps, so this counts queued request tasks *and* ready
    /// diffusion steps.
    pub fn ready_count(&self) -> usize {
        self.scheduler.borrow().ready_count(TaskKind::Compute)
    }

    /// Ready tasks of one queue of the shared graph (diffusion steps included
    /// in the Compute queue, see [`Self::ready_count`]).
    pub fn ready_count_for(&self, kind: TaskKind) -> usize {
        self.scheduler.borrow().ready_count(kind)
    }

    pub fn runtime(&self) -> &Runtime<S> {
        &self.runtime
    }

    pub fn runtime_mut(&mut self) -> &mut Runtime<S> {
        &mut self.runtime
    }

    pub fn scheduler_config(&self) -> SchedulerConfig {
        self.scheduler.borrow().config()
    }

    /// Graph identity (#37): `true` iff the diffusion orchestrator and the
    /// request/transfer plane drive the very same `Scheduler` instance — one
    /// graph, one identity space, by pointer equality, not by behaviour
    /// alone. This holds for every `ScheduledRuntime` from `new` for the
    /// runtime's whole lifetime; it exists so the contract is checkable from
    /// the host instead of inferred from green cross-domain tests.
    ///
    /// The identity is checked here with `Rc::ptr_eq` on the two handles, both
    /// of which stay crate-private: no accessor returns a graph handle, so no
    /// consumer can borrow or mutate the shared graph directly (see
    /// [`crate::SharedGraphId`], the opaque identity token hosts can compare
    /// instead — [`Self::graph_identity`] and
    /// [`Self::diffusion_graph_identity`]).
    pub fn diffusion_shares_graph(&self) -> bool {
        Rc::ptr_eq(&self.scheduler, self.diffusion.shared_scheduler())
    }

    /// Opaque identity of the graph this runtime drives with its request,
    /// transfer and prefetch planes (#37). Grants no access to the graph.
    pub fn graph_identity(&self) -> crate::SharedGraphId {
        crate::SharedGraphId::of(&self.scheduler)
    }

    /// Opaque identity of the graph the diffusion orchestrator drives (#37).
    /// Equal to [`Self::graph_identity`] for every `ScheduledRuntime`; a
    /// standalone [`DiffusionOrchestrator`] returns a different token.
    pub fn diffusion_graph_identity(&self) -> crate::SharedGraphId {
        crate::SharedGraphId::of(self.diffusion.shared_scheduler())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionContext, RequestOutput};
    use claymore_scheduler::TaskState;
    use std::cell::Cell;

    struct Echo;
    impl GenerationStrategy for Echo {
        fn execute(
            &mut self,
            _context: &mut ExecutionContext<'_>,
            input: &RequestInput,
        ) -> Result<RequestOutput, String> {
            Ok(RequestOutput::new(input.payload.clone()))
        }
    }

    struct Fail;
    impl GenerationStrategy for Fail {
        fn execute(
            &mut self,
            _context: &mut ExecutionContext<'_>,
            _input: &RequestInput,
        ) -> Result<RequestOutput, String> {
            Err("injected failure".into())
        }
    }

    struct Count(Cell<usize>);
    impl GenerationStrategy for Count {
        fn execute(
            &mut self,
            _context: &mut ExecutionContext<'_>,
            input: &RequestInput,
        ) -> Result<RequestOutput, String> {
            self.0.set(self.0.get() + 1);
            Ok(RequestOutput::new(input.payload.clone()))
        }
    }

    fn runtime<S: GenerationStrategy>(strategy: S) -> ScheduledRuntime<S> {
        ScheduledRuntime::new(
            RuntimeConfig::default(),
            SchedulerConfig::default(),
            strategy,
        )
        .unwrap()
    }

    #[test]
    fn hardware_profile_supplies_scheduler_configuration() {
        let profile =
            HardwareProfile::from_json(include_str!("../../../config/rtx5090-7950x3d.json"))
                .unwrap();
        let runtime = ScheduledRuntime::from_profile(&profile, Echo).unwrap();
        assert_eq!(runtime.scheduler_config().cpu_workers, 10);
        assert_eq!(runtime.scheduler_config().max_prefetches, 2);
    }

    struct NoopTransfer;
    impl TaskExecutor for NoopTransfer {
        fn execute(&mut self, _task: &TaskSnapshot) -> Result<(), String> {
            Ok(())
        }
    }

    struct Panics;
    impl GenerationStrategy for Panics {
        fn execute(
            &mut self,
            _context: &mut ExecutionContext<'_>,
            _input: &RequestInput,
        ) -> Result<RequestOutput, String> {
            panic!("injected strategy panic");
        }
    }

    #[test]
    fn strategy_panic_fails_request_and_cancels_dependent_work() {
        let mut runtime = runtime(Panics);
        let first = runtime
            .submit_request(
                RequestInput::new([1]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
        let dependent = runtime
            .submit_request(
                RequestInput::new([2]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [first],
            )
            .unwrap();

        let error = runtime
            .run_one()
            .expect_err("panic must become a runtime error");
        assert!(matches!(
            error,
            ScheduledRuntimeError::Runtime(RuntimeError::StrategyFailed(message))
                if message.contains("generation strategy panicked: injected strategy panic")
        ));
        assert_eq!(runtime.task(first).unwrap().state, TaskState::Failed);
        assert_eq!(runtime.task(dependent).unwrap().state, TaskState::Cancelled);
        assert_eq!(runtime.pending_request_count(), 0);
        assert_eq!(runtime.metrics().requests_failed, 1);
    }

    #[test]
    fn scheduled_runtime_collects_compute_request_metrics() {
        let mut runtime = runtime(Echo);
        runtime
            .submit_request(
                RequestInput::new([1]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
        runtime.run_one().unwrap().unwrap();
        let metrics = runtime.metrics();
        assert_eq!(metrics.requests_started, 1);
        assert_eq!(metrics.requests_completed, 1);
        assert_eq!(metrics.requests_failed, 0);
        assert_eq!(metrics.requests_cancelled, 0);
    }

    #[test]
    fn transfer_task_and_compute_request_share_one_dependency_graph() {
        let mut runtime = runtime(Echo);
        let transfer = runtime
            .submit_task(TaskSpec::new(TaskKind::Transfer))
            .unwrap();
        let request = runtime
            .submit_request(
                RequestInput::new([7, 8]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [transfer],
            )
            .unwrap();

        assert_eq!(runtime.ready_count_for(TaskKind::Transfer), 1);
        assert_eq!(runtime.ready_count(), 0);
        assert!(runtime.run_one().unwrap().is_none());

        let mut transfer_runner = QueueRunner::new(TaskKind::Transfer, NoopTransfer);
        assert_eq!(
            runtime.run_queue_one(&mut transfer_runner).unwrap(),
            ExecutionOutcome::Completed(transfer)
        );
        assert_eq!(runtime.task(request).unwrap().state, TaskState::Ready);
        assert_eq!(runtime.run_one().unwrap().unwrap().task_id, request);
        assert_eq!(runtime.task(request).unwrap().state, TaskState::Completed);
    }

    struct FailingTransfer;
    impl TaskExecutor for FailingTransfer {
        fn execute(&mut self, _task: &TaskSnapshot) -> Result<(), String> {
            Err("transfer failed".into())
        }
    }

    #[test]
    fn failed_transfer_discards_dependent_request_payload() {
        let mut runtime = runtime(Echo);
        let transfer = runtime
            .submit_task(TaskSpec::new(TaskKind::Transfer))
            .unwrap();
        runtime
            .submit_request(
                RequestInput::new([4, 5, 6]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [transfer],
            )
            .unwrap();
        assert_eq!(runtime.pending_request_count(), 1);

        let mut runner = QueueRunner::new(TaskKind::Transfer, FailingTransfer);
        assert!(matches!(
            runtime.run_queue_one(&mut runner).unwrap(),
            ExecutionOutcome::Failed { task_id, .. } if task_id == transfer
        ));
        assert_eq!(runtime.pending_request_count(), 0);
        assert!(runtime.run_one().unwrap().is_none());
    }

    #[test]
    fn request_submitted_after_failed_dependency_is_cancelled_and_payload_pruned() {
        let mut runtime = runtime(Echo);
        let failed = runtime
            .submit_task(TaskSpec::new(TaskKind::Transfer))
            .unwrap();
        let mut runner = QueueRunner::new(TaskKind::Transfer, FailingTransfer);
        assert!(matches!(
            runtime.run_queue_one(&mut runner).unwrap(),
            ExecutionOutcome::Failed { task_id, .. } if task_id == failed
        ));
        let request = runtime
            .submit_request(
                RequestInput::new([9, 8, 7]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [failed],
            )
            .unwrap();
        assert_eq!(runtime.task(request).unwrap().state, TaskState::Cancelled);
        assert_eq!(runtime.pending_request_count(), 0);
        assert!(runtime.run_one().unwrap().is_none());
    }

    #[test]
    fn request_submitted_after_cancelled_dependency_is_cancelled_and_payload_pruned() {
        let mut runtime = runtime(Echo);
        let cancelled = runtime
            .submit_task(TaskSpec::new(TaskKind::Transfer))
            .unwrap();
        runtime.cancel_queued(cancelled).unwrap();
        let request = runtime
            .submit_request(
                RequestInput::new([6, 5, 4]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [cancelled],
            )
            .unwrap();
        assert_eq!(runtime.task(request).unwrap().state, TaskState::Cancelled);
        assert_eq!(runtime.pending_request_count(), 0);
    }

    #[test]
    fn scheduled_runtime_reserves_compute_queue_for_request_payloads() {
        let mut runtime = runtime(Echo);
        assert_eq!(
            runtime.submit_task(TaskSpec::new(TaskKind::Compute)),
            Err(ScheduledRuntimeError::ComputeTaskRequiresRequest)
        );
        let mut compute_runner = QueueRunner::new(TaskKind::Compute, NoopTransfer);
        assert_eq!(
            runtime.run_queue_one(&mut compute_runner),
            Err(ScheduledRuntimeError::ComputeQueueReserved)
        );
    }

    #[test]
    fn dependent_request_waits_for_predecessor_completion() {
        let mut runtime = runtime(Echo);
        let first = runtime
            .submit_request(
                RequestInput::new([1]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
        let second = runtime
            .submit_request(
                RequestInput::new([2]),
                CancellationToken::new(),
                TaskPriority::High,
                [first],
            )
            .unwrap();

        assert_eq!(runtime.ready_count(), 1);
        assert_eq!(runtime.run_one().unwrap().unwrap().task_id, first);
        assert_eq!(runtime.task(second).unwrap().state, TaskState::Ready);
        assert_eq!(runtime.run_one().unwrap().unwrap().task_id, second);
        assert_eq!(runtime.task(second).unwrap().state, TaskState::Completed);
    }

    #[test]
    fn failed_request_cancels_dependent_request() {
        let mut runtime = runtime(Fail);
        let first = runtime
            .submit_request(
                RequestInput::new([1]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
        let second = runtime
            .submit_request(
                RequestInput::new([2]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [first],
            )
            .unwrap();

        let result = runtime.run_one().unwrap().unwrap();
        assert_eq!(result.report.state, RequestState::Failed);
        assert_eq!(runtime.task(second).unwrap().state, TaskState::Cancelled);
        assert!(runtime.run_one().unwrap().is_none());
    }

    #[test]
    fn pre_cancelled_request_cancels_scheduler_task() {
        let mut runtime = runtime(Echo);
        let token = CancellationToken::new();
        token.cancel();
        let id = runtime
            .submit_request(RequestInput::new([1]), token, TaskPriority::Normal, [])
            .unwrap();

        let result = runtime.run_one().unwrap().unwrap();
        assert_eq!(result.report.state, RequestState::Cancelled);
        assert_eq!(runtime.task(id).unwrap().state, TaskState::Cancelled);
    }

    #[test]
    fn queued_cancellation_prevents_strategy_execution() {
        let mut runtime = runtime(Count(Cell::new(0)));
        let id = runtime
            .submit_request(
                RequestInput::new([1]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
        runtime.cancel_queued(id).unwrap();
        assert_eq!(runtime.runtime().strategy().0.get(), 0);
        assert_eq!(runtime.task(id).unwrap().state, TaskState::Cancelled);
    }
    #[test]
    fn scheduled_runtime_facade_drives_diffusion_sessions() {
        use crate::{
            AdapterInstanceId, BlockId, DiffusionExecutor, DiffusionPlan, DiffusionRunOutcome,
            DiffusionStep, DiffusionStepError, DiffusionStepOutcome,
        };

        struct StepCounter(Cell<usize>, AdapterInstanceId);
        impl DiffusionExecutor for StepCounter {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.0.set(self.0.get() + 1);
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.1
            }
        }

        let mut runtime = runtime(Echo);
        let plan = DiffusionPlan::new(vec![
            DiffusionStep::PrepareBlock { block: BlockId(0) },
            DiffusionStep::Denoise {
                block: BlockId(0),
                iteration: 0,
            },
            DiffusionStep::ValidateBlock { block: BlockId(0) },
            DiffusionStep::CommitBlock { block: BlockId(0) },
        ])
        .unwrap();
        let mut executor = StepCounter(Cell::new(0), AdapterInstanceId::new());
        let key = runtime.register_diffusion_executor(&executor).unwrap();
        let id = runtime
            .submit_diffusion(plan, CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        loop {
            match runtime.run_diffusion_one(key, &mut executor).unwrap() {
                DiffusionRunOutcome::StepCompleted { .. } => {}
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                other => panic!("unexpected diffusion outcome: {other:?}"),
            }
        }
        assert_eq!(executor.0.get(), 4);
        assert_eq!(
            runtime.diffusion_session(id).unwrap().state,
            crate::DiffusionSessionState::Completed
        );
        assert_eq!(runtime.diffusion_metrics().steps_completed, 4);
    }

    /// P7: the request scheduler and the diffusion scheduler allocate opaque
    /// ids from colliding counters, so identity separation must be typed. A
    /// diffusion step task is reported as `DiffusionTaskId`, which the
    /// request-side API (`cancel_queued`, `task`) does not accept — attempting
    /// to pass one is a compile error. The runtime assertion below proves the
    /// live request task survives request-side operations while diffusion runs
    /// on its own scheduler with the numerically identical raw id.
    #[test]
    fn diffusion_and_request_task_identifier_spaces_cannot_be_confused() {
        use crate::{
            AdapterInstanceId, BlockId, DiffusionExecutor, DiffusionPlan, DiffusionRunOutcome,
            DiffusionStep, DiffusionStepError, DiffusionStepOutcome,
        };

        struct Nop(AdapterInstanceId);
        impl DiffusionExecutor for Nop {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.0
            }
        }

        let mut runtime = runtime(Echo);
        let request = runtime
            .submit_request(
                RequestInput::new([7_u8, 7]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
        let mut nop = Nop(AdapterInstanceId::new());
        let key = runtime.register_diffusion_executor(&nop).unwrap();
        let _session = runtime
            .submit_diffusion(
                DiffusionPlan::new(vec![
                    DiffusionStep::PrepareBlock { block: BlockId(0) },
                    DiffusionStep::Denoise {
                        block: BlockId(0),
                        iteration: 0,
                    },
                    DiffusionStep::ValidateBlock { block: BlockId(0) },
                    DiffusionStep::CommitBlock { block: BlockId(0) },
                ])
                .unwrap(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key,
            )
            .unwrap();
        // Since issue #37 the graph is unified: request tasks and diffusion
        // steps allocate from ONE counter, so raw ids never collide within a
        // runtime. The type separation below still prevents compile-time
        // confusion, and `cancel_queued` refuses diffusion-owned ids at run
        // time (see `tests/issue_37_unified_graph.rs`).

        let outcome = runtime.run_diffusion_one(key, &mut nop).unwrap();
        let task_id = match outcome {
            DiffusionRunOutcome::StepCompleted { task_id, .. } => task_id,
            other => panic!("unexpected diffusion outcome: {other:?}"),
        };
        // `task_id: DiffusionTaskId` — distinct from `claymore_scheduler::TaskId`.
        // `runtime.cancel_queued(task_id)` does not compile.
        let _: crate::DiffusionTaskId = task_id;
        // One shared identity space: the step's raw id differs from the
        // request's raw id (they cannot reuse the same value anymore).
        assert_ne!(task_id.as_raw(), request);
        // Request-side cancellation of a diffusion step id is refused.
        assert!(matches!(
            runtime.cancel_queued(task_id.as_raw()),
            Err(ScheduledRuntimeError::DiffusionStepOnRequestApi(id))
                if id == task_id.as_raw()
        ));

        // Cancelling the request task by its own id leaves diffusion running.
        runtime.cancel_queued(request).unwrap();
        assert_eq!(runtime.task(request).unwrap().state, TaskState::Cancelled);
        assert!(matches!(
            runtime.run_diffusion_one(key, &mut nop).unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ));
    }
}
