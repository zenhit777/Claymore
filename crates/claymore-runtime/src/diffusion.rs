//! Shared, model-neutral orchestration for block-based diffusion generation.
//!
//! The orchestrator owns lifecycle metadata and scheduler task IDs only. It
//! never owns tensors, device buffers, CUDA handles, or model weights. Model
//! adapters provide the work for each bounded step through `DiffusionExecutor`.
//! Cancellation is observed at step boundaries, so an in-flight backend call is
//! never reported cancelled before the executor returns.
//!
//! Session↔executor binding (M11.4 review P1/P2/P1 c): a `DiffusionExecutorKey`
//! is issued for one adapter *instance* (`register_executor(&adapter)`),
//! namespaced to the issuing orchestrator, admits exactly one session, and is
//! retired when that session's orchestration state is reclaimed. Instance
//! pairing uses [`AdapterInstanceId`] — minted once per instance, moved with
//! it, never an address — so a key survives a move of its instance but can
//! never be driven by a different instance, even one allocated at the address
//! of a destroyed one. Every `run_one` and `cancel_with_executor` re-validates
//! that the key is known here, was issued here, and is paired with the very
//! adapter instance passed in — so a step of session A can never be executed
//! by adapter B, and a terminal notification of A can never reset the caches
//! or residency owned by adapter B. An instance that closes its lifecycle at
//! `on_session_end` (Clover) declares it through
//! [`DiffusionExecutor::accepts_new_session`] and is refused re-registration:
//! a new generation requires a new instance (P1 c).
use std::{
    cell::RefCell,
    collections::BTreeMap,
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use claymore_scheduler::{
    Scheduler, SchedulerConfig, SchedulerError, TaskId, TaskKind, TaskPriority, TaskSpec, TaskState,
};
use thiserror::Error;

use crate::CancellationToken;

/// Stable identifier for one diffusion generation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiffusionSessionId(u64);

impl DiffusionSessionId {
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Stable identifier for a block within a generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

/// Typed scheduler identity for one diffusion step task (M11.4 review P7,
/// extended by issue #37).
///
/// Since the unified graph (issue #37), `ScheduledRuntime` drives diffusion
/// steps, opaque requests and transfer/prefetch work through **one** shared
/// task graph with one identity space, so cross-domain dependencies
/// (`diffusion → transfer → prefetch → compute`) are expressible. Typed
/// separation survives: the diffusion API accepts and returns only
/// `DiffusionTaskId`, and routing the raw id from [`Self::as_raw`] into the
/// request-side cancellation API (`cancel_queued`) is rejected at run time
/// with `ScheduledRuntimeError::DiffusionStepOnRequestApi` — cancelling
/// diffusion work always goes through its session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiffusionTaskId(TaskId);

impl DiffusionTaskId {
    /// The identity of this step in the shared task graph (issue #37). Use it
    /// to express cross-domain dependencies from other queues onto this step
    /// (`TaskSpec::depends_on`). It is not a licence to drive or cancel the
    /// step through request-side APIs: `ScheduledRuntime::cancel_queued`
    /// refuses ids owned by a live diffusion session.
    pub const fn as_raw(self) -> TaskId {
        self.0
    }
}

/// Handle for one adapter instance paired with one orchestrator
/// (M11.4 review P1/P2/P1 c).
///
/// A key is issued by [`DiffusionOrchestrator::register_executor`] **for a
/// specific adapter instance**, is namespaced to the issuing orchestrator,
/// admits exactly one session, and is retired when that session's orchestration
/// state is reclaimed. Consequences, each enforced at run time:
///
/// * a key handed to another orchestrator is rejected (`UnknownExecutor`) even
///   when both orchestrators hand out the same local id;
/// * driving the key with any other adapter instance is rejected
///   (`AdapterBindingMismatch`), so a step or a terminal notification of one
///   session can never reach a foreign adapter. Pairing uses the instance's
///   [`AdapterInstanceId`], not its address: a moved instance keeps its key, a
///   new instance at a recycled address never inherits one;
/// * the key cannot admit a second session, before or after reclamation;
/// * an instance that closed its lifecycle at `on_session_end` cannot be
///   registered again for a new generation (`ExecutorInstanceSealed`) — the
///   next generation uses a new instance (P1 c).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiffusionExecutorKey {
    /// Process-unique identity of the orchestrator that issued the key.
    orchestrator: u64,
    /// Key counter local to that orchestrator.
    id: u64,
}

impl DiffusionExecutorKey {
    /// Local sequence number of this key inside its orchestrator.
    pub const fn get(self) -> u64 {
        self.id
    }
}

/// Process-unique identity of one adapter instance (M11.4 review P1 c).
///
/// Minted once, when the adapter instance is created, and stored in the
/// instance for its whole lifetime. Unlike a memory address, this identity
/// survives the instance being *moved* (the stored value moves with it), and a
/// brand-new instance allocated at the address of a *destroyed* one gets a
/// fresh id: an address never masquerades as an instance identity.
///
/// Contract: mint exactly once per adapter instance and store the value in
/// that instance. Never copy/clone the identity into another adapter; deriving
/// Clone for an adapter must mint a fresh identity instead of copying this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterInstanceId(u64);

/// Process-unique source of adapter-instance identities.
static NEXT_ADAPTER_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

impl AdapterInstanceId {
    /// Mint a fresh process-unique identity. Call this exactly once per
    /// adapter instance, at construction, and return the stored value from
    /// [`DiffusionExecutor::adapter_instance_id`].
    pub fn new() -> Self {
        Self(NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// The minted serial. Only [`Self::new`] values are meaningful; equality,
    /// not the serial itself, is the contract.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for AdapterInstanceId {
    fn default() -> Self {
        Self::new()
    }
}

/// One registered adapter instance: the instance it is bound to, plus the single
/// session it currently owns (`None` before the first `submit`).
#[derive(Debug, Clone, Copy)]
struct ExecutorSlot {
    binding: AdapterInstanceId,
    session: Option<DiffusionSessionId>,
}

/// Process-unique namespace source for orchestrator key spaces.
static NEXT_ORCHESTRATOR_NAMESPACE: AtomicU64 = AtomicU64::new(1);

/// A bounded, model-provided unit of diffusion work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionStep {
    PrepareBlock { block: BlockId },
    Denoise { block: BlockId, iteration: u32 },
    ValidateBlock { block: BlockId },
    CommitBlock { block: BlockId },
}

/// Immutable ordered generation plan. Blocks are committed in plan order;
/// each block has its own denoising schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionPlan {
    steps: Vec<DiffusionStep>,
}

impl DiffusionPlan {
    pub fn new(steps: Vec<DiffusionStep>) -> Result<Self, DiffusionError> {
        if steps.is_empty() {
            return Err(DiffusionError::InvalidPlan(
                "plan must contain at least one step",
            ));
        }

        let mut expected_block = 0_u32;
        let mut phase = 0_u8;
        let mut next_iteration = 0_u32;
        let mut saw_denoise = false;

        for step in &steps {
            match *step {
                DiffusionStep::PrepareBlock { block } => {
                    if phase != 0 || block.0 != expected_block {
                        return Err(DiffusionError::InvalidPlan(
                            "each block must start with PrepareBlock in ascending block order",
                        ));
                    }
                    phase = 1;
                    next_iteration = 0;
                    saw_denoise = false;
                }
                DiffusionStep::Denoise { block, iteration } => {
                    if phase != 1 || block.0 != expected_block || iteration != next_iteration {
                        return Err(DiffusionError::InvalidPlan(
                            "denoising iterations must be contiguous and follow block preparation",
                        ));
                    }
                    next_iteration = next_iteration
                        .checked_add(1)
                        .ok_or(DiffusionError::InvalidPlan("denoising iteration overflow"))?;
                    saw_denoise = true;
                }
                DiffusionStep::ValidateBlock { block } => {
                    if phase != 1 || block.0 != expected_block || !saw_denoise {
                        return Err(DiffusionError::InvalidPlan(
                            "a block must be denoised before validation",
                        ));
                    }
                    phase = 2;
                }
                DiffusionStep::CommitBlock { block } => {
                    if phase != 2 || block.0 != expected_block {
                        return Err(DiffusionError::InvalidPlan(
                            "a block must be validated before commit",
                        ));
                    }
                    expected_block = expected_block
                        .checked_add(1)
                        .ok_or(DiffusionError::InvalidPlan("block identifier overflow"))?;
                    phase = 0;
                }
            }
        }

        if phase != 0 {
            return Err(DiffusionError::InvalidPlan(
                "the final block must be validated and committed",
            ));
        }
        Ok(Self { steps })
    }

    pub fn steps(&self) -> &[DiffusionStep] {
        &self.steps
    }

    pub fn block_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|step| matches!(step, DiffusionStep::PrepareBlock { .. }))
            .count()
    }
}

/// Explicit result of one bounded step (M11.4 review P10).
///
/// An adapter that reaches its own terminal condition (for example the model
/// emitted EOS mid-plan) short-circuits the remaining nominal steps. The
/// orchestrator must not count such short-circuits as completed work or as
/// committed blocks: it only accounts for work the adapter reports `Executed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionStepOutcome {
    /// The adapter performed the unit of work requested by this step.
    Executed,
    /// The adapter is already in a terminal internal state and performed
    /// nothing. The scheduler task completes and the plan advances, but the
    /// step is counted as skipped, never as effective work.
    Skipped,
}

/// Typed failure of one bounded step (issue #34).
///
/// Classification drives the orchestrator's progression policy; it is not
/// cosmetic. Adapters must classify honestly:
///
/// * [`Self::Retryable`] asserts the failed attempt left **no lasting effect**
///   on model state, so replaying the same step is safe. The orchestrator
///   replays it under the session's [`DiffusionRetryPolicy`], at most once per
///   `run_one`, on the same scheduler task. A `Retryable` reported on
///   `CommitBlock` is a protocol violation (commit is the non-idempotent
///   boundary): it is reclassified as `Fatal` and the block is never replayed.
/// * [`Self::BlockRejected`] is only valid on `ValidateBlock` and only for the
///   block being validated: the block must not be committed. The session ends
///   `Failed`, the block is never counted, and the rejection is counted in
///   `blocks_rejected`. Anywhere else it is a protocol violation, reclassified
///   as `Fatal`.
/// * [`Self::Fatal`] ends the session immediately: no retry, no resume.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DiffusionStepError {
    /// Transient failure; the attempt had no lasting effect and the step may
    /// be replayed under the retry policy.
    #[error("retryable diffusion step error: {message}")]
    Retryable { message: String },
    /// The block under validation is invalid and must never be committed
    /// (`ValidateBlock` only).
    #[error("block {block:?} rejected: {reason}")]
    BlockRejected { block: BlockId, reason: String },
    /// Unrecoverable failure; the session fails immediately.
    #[error("{0}")]
    Fatal(String),
}

impl From<String> for DiffusionStepError {
    fn from(message: String) -> Self {
        Self::Fatal(message)
    }
}

impl From<&str> for DiffusionStepError {
    fn from(message: &str) -> Self {
        Self::Fatal(message.to_owned())
    }
}

/// Configurable progression limit for replaying `Retryable` step failures
/// (issue #34). Captured per session at `submit`; later changes apply only to
/// sessions admitted afterwards.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiffusionRetryPolicy {
    /// Maximum number of replays for one plan step within one session.
    /// `0` — the default — preserves the original semantics: the first error,
    /// of any class, fails the session; nothing is ever replayed.
    pub max_retries_per_step: u32,
}

/// Executor boundary implemented by a model adapter. Implementations should
/// perform one bounded unit of work and return only after it is safe to advance.
pub trait DiffusionExecutor {
    /// Perform one bounded step. The error type is classified (issue #34):
    /// `Retryable` only when the attempt left no lasting effect,
    /// `BlockRejected` only at `ValidateBlock`, anything else `Fatal`.
    /// Returning a bare `String` error remains possible through the
    /// `From<String>` conversion, where it classifies as `Fatal`.
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError>;

    /// Release adapter-owned request state after a terminal session. The
    /// callback runs at a safe step boundary on the adapter bound to the
    /// session, and is also flushed by `cancel_with_executor` for sessions
    /// cancelled before their first step.
    ///
    /// Returning `Err` does not change the session's terminal state. The
    /// orchestrator keeps the terminal notification pending, records the
    /// cleanup failure, and retries this callback on the next owner-driven
    /// `run_one`. Implementations must therefore make cleanup idempotent:
    /// partially released resources may be encountered again (M11.4 review P4).
    fn on_session_end(
        &mut self,
        _session_id: DiffusionSessionId,
        _state: DiffusionSessionState,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Identity of this adapter *instance*, minted once at construction and
    /// stored in the instance (M11.4 review P1 c). Implementations must return
    /// the [`AdapterInstanceId`] they created in their constructor — never one
    /// minted per call, and never one derived from the instance's address.
    /// The orchestrator binds every [`DiffusionExecutorKey`] to this identity:
    /// moving the instance keeps its session, while a new instance at the
    /// address of a destroyed one is a different instance and is refused.
    fn adapter_instance_id(&self) -> AdapterInstanceId;

    /// Whether this instance may still be registered for a new session
    /// (M11.4 review P1 c). Default `true`, for adapters whose request state
    /// is genuinely reusable across sessions. An adapter that releases or
    /// closes its request-local state in [`Self::on_session_end`] (Clover: one
    /// session per instance) must return `false` once closed, so a new
    /// generation on the closed instance is refused at registration with
    /// [`DiffusionError::ExecutorInstanceSealed`] instead of admitting a
    /// session that can only fail or attribute the previous request's state.
    fn accepts_new_session(&self) -> bool {
        true
    }
}

/// Observable lifecycle of a generation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionSessionState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl DiffusionSessionState {
    const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Snapshot intentionally contains no tensor/buffer payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionSessionSnapshot {
    pub id: DiffusionSessionId,
    pub state: DiffusionSessionState,
    pub total_steps: usize,
    /// Number of terminally completed plan steps, including steps reported as Skipped.
    /// This is distinct from execution metrics, which count only work actually executed.
    pub completed_steps: usize,
    pub current_step: Option<DiffusionStep>,
    pub error: Option<String>,
}

/// Monotonic counters for orchestration diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiffusionMetrics {
    pub sessions_submitted: u64,
    pub sessions_completed: u64,
    pub sessions_failed: u64,
    pub sessions_cancelled: u64,
    pub steps_started: u64,
    pub steps_completed: u64,
    pub steps_failed: u64,
    pub steps_cancelled: u64,
    /// Nominal steps the adapter short-circuited while already stopped.
    pub steps_skipped: u64,
    /// Terminal notifications whose adapter cleanup returned `Err`.
    pub cleanups_failed: u64,
    /// Step replays scheduled under a [`DiffusionRetryPolicy`] (issue #34).
    /// Counted when the replay is granted, never as a completed or failed
    /// step; the step itself is only counted once, when it terminates.
    pub steps_retried: u64,
    /// Blocks whose validation returned [`DiffusionStepError::BlockRejected`]
    /// (issue #34). A rejected block never commits and never counts in
    /// `blocks_completed`.
    pub blocks_rejected: u64,
    /// Cumulative number of blocks admitted across all sessions.
    pub blocks_submitted: u64,
    /// Cumulative number of successfully committed blocks. A block counts
    /// only when its `CommitBlock` step reported [`DiffusionStepOutcome::Executed`].
    pub blocks_completed: u64,
    /// Current blocks not yet committed in non-terminal sessions.
    pub blocks_pending: u64,
    /// Observed executor time, in nanoseconds, grouped by step phase.
    pub prepare_duration_ns: u64,
    pub denoise_duration_ns: u64,
    pub validate_duration_ns: u64,
    pub commit_duration_ns: u64,
    /// Sum of measured executor durations; excludes scheduler and queue wait.
    pub execution_duration_ns: u64,
}

/// Result of executing at most one scheduled diffusion step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffusionRunOutcome {
    Idle,
    StepCompleted {
        session_id: DiffusionSessionId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
    },
    SessionCompleted {
        session_id: DiffusionSessionId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
    },
    StepFailed {
        session_id: DiffusionSessionId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
        error: DiffusionStepError,
    },
    /// A `Retryable` step failure was granted a replay under the session's
    /// retry policy (issue #34). The scheduler task stays running and the
    /// next `run_one` on the same key resumes the same step — it never
    /// selects other work first. `retries_remaining` is this step's budget
    /// left after the granted replay.
    StepRetryScheduled {
        session_id: DiffusionSessionId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
        error: DiffusionStepError,
        retries_remaining: u32,
    },
    SessionCancelled {
        session_id: DiffusionSessionId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
    },
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DiffusionError {
    #[error("invalid diffusion plan: {0}")]
    InvalidPlan(&'static str),
    #[error("diffusion session identifier space exhausted")]
    SessionIdExhausted,
    #[error("diffusion session {0:?} does not exist")]
    UnknownSession(DiffusionSessionId),
    #[error("diffusion session {0:?} is already terminal")]
    SessionTerminal(DiffusionSessionId),
    #[error(
        "diffusion executor key {0:?} was not issued by this orchestrator, or was retired with \
         the session it served"
    )]
    UnknownExecutor(DiffusionExecutorKey),
    #[error(
        "diffusion executor key {executor:?} is bound to another adapter instance; \
         drive it only with the instance it was registered with"
    )]
    AdapterBindingMismatch { executor: DiffusionExecutorKey },
    #[error(
        "adapter instance already holds diffusion executor key {executor:?}; reclaim its \
         session before registering the instance again"
    )]
    ExecutorAlreadyBound { executor: DiffusionExecutorKey },
    #[error(
        "adapter instance {instance:?} closed its lifecycle when its session ended; it cannot \
         serve a new generation — create a new adapter instance instead (M11.4 review P1 c)"
    )]
    ExecutorInstanceSealed { instance: AdapterInstanceId },
    #[error(
        "diffusion executor key {executor:?} still owns open session {session:?}; \
         one adapter instance serves exactly one session at a time"
    )]
    ExecutorBusy {
        executor: DiffusionExecutorKey,
        session: DiffusionSessionId,
    },
    #[error("diffusion session {0:?} is not bound to executor key {1:?}")]
    ExecutorMismatch(DiffusionSessionId, DiffusionExecutorKey),
    #[error("scheduler returned an unowned diffusion task {0:?}")]
    UnknownTask(DiffusionTaskId),
    #[error("diffusion plan for session {0:?} is missing")]
    MissingPlan(DiffusionSessionId),
    #[error(transparent)]
    Scheduler(#[from] SchedulerError),
}

/// Outcome of [`DiffusionOrchestrator::reclaim_closed_sessions`] (P8).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiffusionReclaimReport {
    /// Closed sessions whose state was removed atomically.
    pub reclaimed: Vec<DiffusionSessionId>,
    /// Closed sessions retained because their terminal notification has not
    /// been delivered to the owning adapter yet. Driving `run_one` with the
    /// owning key flushes them; only then can the session be reclaimed.
    pub deferred_terminal_notification: Vec<DiffusionSessionId>,
}

/// Outcome of [`DiffusionOrchestrator::reclaim_session`] (issue #36): the
/// selective, host-facing form of reclamation that never touches sessions the
/// host has not consumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionSessionReclaim {
    /// The session was terminal with its terminal notification delivered:
    /// its record, plan, task-index entries, terminal task records and
    /// executor key were removed together.
    Reclaimed,
    /// The session is terminal but its terminal notification has not been
    /// delivered to the owning adapter yet: nothing was removed. The host
    /// must flush the notification (owner-driven `run_one`, or
    /// `cancel_with_executor` for the cancellation path) and retry.
    DeferredTerminalNotification,
    /// The session is not terminal: retention continues.
    NotTerminal,
}

/// A granted step replay (issue #34): the running scheduler task is kept,
/// the same plan step is resumed by the next `run_one` on the owning key.
#[derive(Debug, Clone, Copy)]
struct PendingRetry {
    task: TaskId,
    index: usize,
    /// Replays already granted for this step (≥ 1).
    scheduled: u32,
}

struct SessionRecord {
    snapshot: DiffusionSessionSnapshot,
    cancellation: CancellationToken,
    tasks: Vec<TaskId>,
    completed_blocks: usize,
    terminal_notification_pending: bool,
    executor: DiffusionExecutorKey,
    /// Retry budget captured at admission (issue #34).
    retry_policy: DiffusionRetryPolicy,
    /// Set between a granted replay and its resume; `None` otherwise.
    pending_retry: Option<PendingRetry>,
}

/// Deterministic block/step orchestrator backed by Claymore's shared task
/// graph (issue #37).
///
/// All methods are synchronous and owner-thread confined by the scheduler.
/// The scheduler stores task IDs and dependency edges only; model data remains
/// with the executor and memory manager.
///
/// The scheduler handle is shareable: `ScheduledRuntime` constructs one graph
/// and drives it with the request/transfer/prefetch queues **and** with the
/// diffusion steps — a single identity space and a single dependency graph
/// ([`Self::from_shared_scheduler`]). An orchestrator built with
/// [`Self::new`] owns a private graph (single-tenant adapters, tests).
pub struct DiffusionOrchestrator {
    scheduler: Rc<RefCell<Scheduler>>,
    sessions: BTreeMap<DiffusionSessionId, SessionRecord>,
    plans: BTreeMap<DiffusionSessionId, DiffusionPlan>,
    task_index: BTreeMap<TaskId, (DiffusionSessionId, usize)>,
    /// Live adapter instances: key → (instance identity, owned session).
    executors: BTreeMap<DiffusionExecutorKey, ExecutorSlot>,
    /// This orchestrator's key namespace, distinct from every other live
    /// orchestrator in the process.
    namespace: u64,
    next_session_id: u64,
    next_executor_key: u64,
    metrics: DiffusionMetrics,
    /// Replay budget captured by each `submit` (issue #34).
    retry_policy: DiffusionRetryPolicy,
    /// Admission fault seam (issue #38): `Some(i)` makes the `i`-th scheduler
    /// admission of the next `submit` fail, exercising the mid-chain rollback
    /// path. Only ever `Some` under `cfg(test)` (the setter is test-only);
    /// reading an always-`None` option is free in the production build.
    admission_fault_at: Option<usize>,
}

impl DiffusionOrchestrator {
    pub fn new(config: SchedulerConfig) -> Result<Self, DiffusionError> {
        let scheduler = Rc::new(RefCell::new(Scheduler::new(config)?));
        Ok(Self::from_shared_scheduler(scheduler))
    }

    /// Current replay budget for newly submitted sessions (issue #34).
    pub fn retry_policy(&self) -> DiffusionRetryPolicy {
        self.retry_policy
    }

    /// Set the replay budget. Each session captures the policy at `submit`,
    /// so a change never mutates an in-flight session's progression limits
    /// (issue #34).
    pub fn set_retry_policy(&mut self, policy: DiffusionRetryPolicy) {
        self.retry_policy = policy;
    }

    /// Arm the admission fault seam (issue #38): the next `submit` fails on
    /// its `index`-th scheduler admission (0-based), consuming the arm. This
    /// exercises the mid-chain rollback path, which the public API cannot
    /// trigger by construction.
    #[cfg(test)]
    pub(crate) fn fail_admission_after(&mut self, index: usize) {
        self.admission_fault_at = Some(index);
    }

    /// Build an orchestrator over an existing shared task graph (issue #37):
    /// the scheduler instance is the one the host also drives for opaque
    /// requests and transfer/prefetch queues. There is then exactly one
    /// dependency graph and one identity space across all domains.
    pub(crate) fn from_shared_scheduler(scheduler: Rc<RefCell<Scheduler>>) -> Self {
        Self {
            scheduler,
            sessions: BTreeMap::new(),
            plans: BTreeMap::new(),
            task_index: BTreeMap::new(),
            executors: BTreeMap::new(),
            namespace: NEXT_ORCHESTRATOR_NAMESPACE.fetch_add(1, Ordering::Relaxed),
            next_session_id: 1,
            next_executor_key: 1,
            metrics: DiffusionMetrics::default(),
            retry_policy: DiffusionRetryPolicy::default(),
            admission_fault_at: None,
        }
    }

    /// The scheduler instance this orchestrator drives (#37 identity
    /// contract). **Crate-private**: a public `&Rc<RefCell<Scheduler>>` would
    /// hand any consumer indirect mutable access to the shared graph — direct
    /// borrows that bypass the typed façades and their ordering/FIFO
    /// invariants, and a `RefCell` `BorrowMutError` triggerable from outside
    /// while the runtime holds its own borrow. Inside the crate
    /// [`crate::ScheduledRuntime::diffusion_shares_graph`] still performs the
    /// `Rc::ptr_eq` identity check. Hosts compare identity through
    /// [`Self::graph_identity`] / [`crate::SharedGraphId`], which carries no
    /// access at all.
    ///
    /// A standalone `DiffusionOrchestrator::new` owns a private graph instead.
    pub(crate) fn shared_scheduler(&self) -> &Rc<RefCell<Scheduler>> {
        &self.scheduler
    }

    /// Opaque identity of the task graph this orchestrator drives (#37).
    /// Equal tokens mean the very same `Scheduler` instance; the token grants
    /// no borrow, so identity can be asserted without reopening the graph.
    pub fn graph_identity(&self) -> crate::SharedGraphId {
        crate::SharedGraphId::of(&self.scheduler)
    }

    /// Issue the key bound to this adapter *instance*. The key admits exactly
    /// one session and is retired when that session is reclaimed. Reissuing a
    /// key for the same instance afterwards depends on the instance's lifecycle
    /// contract ([`DiffusionExecutor::accepts_new_session`], P1 c):
    ///
    /// * an instance that closed its lifecycle at `on_session_end` (Clover: one
    ///   session per instance, request-local state already released) is refused
    ///   for good with [`DiffusionError::ExecutorInstanceSealed`]; the next
    ///   generation must use a new instance;
    /// * an instance whose request state is genuinely reusable may be
    ///   registered again for its next session.
    ///
    /// Registering an instance that already holds a live key is rejected with
    /// [`DiffusionError::ExecutorAlreadyBound`]: two live keys on one instance
    /// would let one adapter serve two sessions.
    pub fn register_executor<E: DiffusionExecutor + ?Sized>(
        &mut self,
        adapter: &E,
    ) -> Result<DiffusionExecutorKey, DiffusionError> {
        let binding = adapter.adapter_instance_id();
        if !adapter.accepts_new_session() {
            return Err(DiffusionError::ExecutorInstanceSealed { instance: binding });
        }
        if let Some((key, _)) = self
            .executors
            .iter()
            .find(|(_, slot)| slot.binding == binding)
            .map(|(key, slot)| (*key, *slot))
        {
            return Err(DiffusionError::ExecutorAlreadyBound { executor: key });
        }
        let key = DiffusionExecutorKey {
            orchestrator: self.namespace,
            id: self.next_executor_key,
        };
        self.next_executor_key = self
            .next_executor_key
            .saturating_add(1)
            .max(self.next_executor_key);
        self.executors.insert(
            key,
            ExecutorSlot {
                binding,
                session: None,
            },
        );
        Ok(key)
    }

    /// Accept `executor` only if this orchestrator issued it and it is bound to
    /// the very adapter instance passed in (M11.4 review P1/P2/P1 c). The check
    /// compares the instance identity the key was issued for, which survives a
    /// move of the instance and is not an address: a moved instance keeps its
    /// binding, a new instance at a reused address never inherits one. Every
    /// entry point that can run work or deliver a terminal notification calls
    /// this.
    fn validate_binding<E: DiffusionExecutor + ?Sized>(
        &self,
        executor: DiffusionExecutorKey,
        adapter: &E,
    ) -> Result<(), DiffusionError> {
        match self.executors.get(&executor) {
            None => Err(DiffusionError::UnknownExecutor(executor)),
            Some(slot) if slot.binding != adapter.adapter_instance_id() => {
                Err(DiffusionError::AdapterBindingMismatch { executor })
            }
            Some(_) => Ok(()),
        }
    }

    /// Admit a plan as a serial dependency chain bound to `executor`.
    /// Higher-priority ready work runs first. At equal priority the rotation
    /// is fair (issue #33): the first steps are ordered by admission, and
    /// after each effectively completed step the driving session's successor
    /// is requeued to the tail of the ready queue, so no session monopolises
    /// the queue until its plan terminates and independent sessions
    /// interleave step by step. A terminated, failed or cancelled session
    /// leaves the rotation immediately (its steps are no longer `Ready`).
    ///
    /// One key serves exactly one session: a second submit on a key whose
    /// session has not been reclaimed yet is rejected with
    /// [`DiffusionError::ExecutorBusy`] because the adapter instance behind the
    /// key holds request-local state.
    pub fn submit(
        &mut self,
        plan: DiffusionPlan,
        cancellation: CancellationToken,
        priority: TaskPriority,
        executor: DiffusionExecutorKey,
    ) -> Result<DiffusionSessionId, DiffusionError> {
        let Some(slot) = self.executors.get(&executor) else {
            return Err(DiffusionError::UnknownExecutor(executor));
        };
        if let Some(busy) = slot.session {
            return Err(DiffusionError::ExecutorBusy {
                executor,
                session: busy,
            });
        }

        if cancellation.is_cancelled() {
            // Preserve a visible terminal session without scheduling work.
            let id = self.allocate_session_id()?;
            self.sessions.insert(
                id,
                SessionRecord {
                    snapshot: DiffusionSessionSnapshot {
                        id,
                        state: DiffusionSessionState::Cancelled,
                        total_steps: plan.steps.len(),
                        completed_steps: 0,
                        current_step: None,
                        error: None,
                    },
                    cancellation,
                    tasks: Vec::new(),
                    completed_blocks: 0,
                    terminal_notification_pending: true,
                    executor,
                    retry_policy: self.retry_policy,
                    pending_retry: None,
                },
            );
            self.executors
                .get_mut(&executor)
                .expect("the executor key was validated at admission")
                .session = Some(id);
            self.metrics.sessions_submitted = self.metrics.sessions_submitted.saturating_add(1);
            self.metrics.blocks_submitted = self
                .metrics
                .blocks_submitted
                .saturating_add(u64::try_from(plan.block_count()).unwrap_or(u64::MAX));
            self.metrics.sessions_cancelled = self.metrics.sessions_cancelled.saturating_add(1);
            return Ok(id);
        }

        let id = self.allocate_session_id()?;
        let mut tasks = Vec::with_capacity(plan.steps.len());
        let mut previous = None;
        // Consume the (test-only) fault seam for this whole `submit`; reading
        // an always-`None` option is free in the production build.
        let admission_fault = self.admission_fault_at.take();
        for step_index in 0..plan.steps.len() {
            let mut spec = TaskSpec::new(TaskKind::Compute).with_priority(priority);
            if let Some(dependency) = previous {
                spec = spec.depends_on(dependency);
            }
            let admitted = match admission_fault {
                Some(fault_index) if step_index == fault_index => {
                    Err(SchedulerError::TaskIdExhausted)
                }
                _ => self.scheduler.borrow_mut().submit(spec),
            };
            match admitted {
                Ok(task_id) => {
                    tasks.push(task_id);
                    previous = Some(task_id);
                }
                Err(error) => {
                    // Roll back all tasks admitted for this not-yet-visible
                    // session. Cancelling alone would park them in the
                    // scheduler's terminal archive (`Cancelled` snapshots,
                    // reverse edges, cancellation-event log) that no reclaim
                    // ever reaches, because the session was never visible —
                    // unbounded shared-graph growth (issue #38). Purge them
                    // outright so the failed admission leaves no trace.
                    {
                        let mut scheduler = self.scheduler.borrow_mut();
                        for task_id in tasks.iter().copied() {
                            let _ = scheduler.cancel(task_id);
                        }
                        scheduler.forget_terminal_tasks(&tasks);
                    }
                    return Err(error.into());
                }
            }
        }

        for (index, task_id) in tasks.iter().copied().enumerate() {
            self.task_index.insert(task_id, (id, index));
        }
        self.sessions.insert(
            id,
            SessionRecord {
                snapshot: DiffusionSessionSnapshot {
                    id,
                    state: DiffusionSessionState::Queued,
                    total_steps: plan.steps.len(),
                    completed_steps: 0,
                    current_step: None,
                    error: None,
                },
                cancellation,
                tasks,
                completed_blocks: 0,
                terminal_notification_pending: false,
                executor,
                retry_policy: self.retry_policy,
                pending_retry: None,
            },
        );
        self.executors
            .get_mut(&executor)
            .expect("the executor key was validated at admission")
            .session = Some(id);
        let block_count = plan.block_count();
        self.plans.insert(id, plan);
        self.metrics.sessions_submitted = self.metrics.sessions_submitted.saturating_add(1);
        self.metrics.blocks_submitted = self
            .metrics
            .blocks_submitted
            .saturating_add(u64::try_from(block_count).unwrap_or(u64::MAX));
        Ok(id)
    }

    fn allocate_session_id(&mut self) -> Result<DiffusionSessionId, DiffusionError> {
        let id = DiffusionSessionId(self.next_session_id);
        self.next_session_id = self
            .next_session_id
            .checked_add(1)
            .ok_or(DiffusionError::SessionIdExhausted)?;
        Ok(id)
    }

    /// Run one ready step of the session owned by `executor`, on the adapter
    /// instance the key was registered with. The key is re-validated on every
    /// call: a key issued by another orchestrator (or retired by reclaim) is
    /// rejected, and so is any adapter instance other than the bound one. Only
    /// the owning session's tasks are ever selected, so `adapter` can only
    /// receive steps of its own session, and only its own pending terminal
    /// notifications are flushed, in deterministic session-id order (P1/P2/P6).
    pub fn run_one<E: DiffusionExecutor + ?Sized>(
        &mut self,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) -> Result<DiffusionRunOutcome, DiffusionError> {
        self.validate_binding(executor, adapter)?;
        self.flush_terminal_notifications(executor, adapter);

        // A granted replay precedes any new selection (issue #34): the next
        // `run_one` on this key resumes the same plan step on the same running
        // scheduler task. Cancellation is observed at this boundary before the
        // replay starts, so a cancelled session never performs a new attempt.
        if let Some(session_id) = self
            .sessions
            .iter()
            .find(|(_, session)| session.executor == executor && session.pending_retry.is_some())
            .map(|(id, _)| *id)
        {
            let retry = self
                .sessions
                .get(&session_id)
                .and_then(|session| session.pending_retry)
                .expect("the session was selected for its pending retry");
            let step = self
                .plans
                .get(&session_id)
                .and_then(|plan| plan.steps().get(retry.index))
                .copied()
                .expect("a live session's pending retry index is within its plan");
            let task_id = DiffusionTaskId(retry.task);
            if self.sessions[&session_id].cancellation.is_cancelled() {
                let cancelled_before = self.cancelled_task_count(session_id);
                self.scheduler.borrow_mut().cancel_running(retry.task)?;
                self.cancel_session_tasks(session_id)?;
                let cancelled_after = self.cancelled_task_count(session_id);
                self.metrics.steps_cancelled = self
                    .metrics
                    .steps_cancelled
                    .saturating_add(cancelled_after.saturating_sub(cancelled_before));
                if let Some(session) = self.sessions.get_mut(&session_id) {
                    session.pending_retry = None;
                }
                self.finish_cancelled(session_id);
                self.notify_session_end(session_id, executor, adapter);
                return Ok(DiffusionRunOutcome::SessionCancelled {
                    session_id,
                    task_id,
                    step,
                });
            }
            let execution = self.execute_bounded(step, adapter);
            return self.finish_step(
                session_id,
                retry.task,
                task_id,
                step,
                retry.index,
                execution,
                executor,
                adapter,
            );
        }

        let started = {
            // The shared graph is driven here with the owning session's
            // filter; the borrow never spans `execute_step`, so adapters can
            // never re-enter the graph while it is borrowed (issue #37).
            // Pinned by `shared_graph_borrow_is_released_before_execute_step`,
            // which takes `try_borrow_mut` from inside every step.
            let mut scheduler = self.scheduler.borrow_mut();
            scheduler.start_next_where(TaskKind::Compute, |task_id| {
                // On the shared graph (issue #37) the Compute queue also
                // carries opaque request tasks: foreign tasks are rejected by
                // the filter and keep their FIFO position, so driving one
                // session never consumes another domain's ready work. Only
                // the tasks of a live session bound to `executor` are started.
                match self.task_index.get(&task_id) {
                    None => false,
                    Some((session_id, _)) => self
                        .sessions
                        .get(session_id)
                        .is_some_and(|session| session.executor == executor),
                }
            })
        };
        let Some(raw_task_id) = started else {
            return Ok(DiffusionRunOutcome::Idle);
        };
        let task_id = DiffusionTaskId(raw_task_id);
        let Some((session_id, index)) = self.task_index.get(&raw_task_id).copied() else {
            self.scheduler.borrow_mut().fail(raw_task_id)?;
            return Err(DiffusionError::UnknownTask(task_id));
        };
        let Some(step) = self
            .plans
            .get(&session_id)
            .and_then(|p| p.steps.get(index))
            .copied()
        else {
            self.scheduler.borrow_mut().fail(raw_task_id)?;
            return Err(DiffusionError::MissingPlan(session_id));
        };
        let Some(session) = self.sessions.get(&session_id) else {
            self.scheduler.borrow_mut().fail(raw_task_id)?;
            return Err(DiffusionError::UnknownSession(session_id));
        };
        let cancelled_before_step = session.cancellation.is_cancelled();
        if let Some(session) = self.sessions.get_mut(&session_id) {
            session.snapshot.state = DiffusionSessionState::Running;
            session.snapshot.current_step = Some(step);
        }
        self.metrics.steps_started = self.metrics.steps_started.saturating_add(1);

        if cancelled_before_step {
            // Cancellation is observed at a safe boundary before any work:
            // the running task and every still-scheduled dependent end
            // cancelled. Count with a before/after delta around the scheduler
            // transitions so no task is counted twice and none is missed (P5).
            let cancelled_before = self.cancelled_task_count(session_id);
            self.scheduler.borrow_mut().cancel_running(raw_task_id)?;
            self.cancel_session_tasks(session_id)?;
            let cancelled_after = self.cancelled_task_count(session_id);
            self.metrics.steps_cancelled = self
                .metrics
                .steps_cancelled
                .saturating_add(cancelled_after.saturating_sub(cancelled_before));
            self.finish_cancelled(session_id);
            self.notify_session_end(session_id, executor, adapter);
            return Ok(DiffusionRunOutcome::SessionCancelled {
                session_id,
                task_id,
                step,
            });
        }

        let execution = self.execute_bounded(step, adapter);
        self.finish_step(
            session_id,
            raw_task_id,
            task_id,
            step,
            index,
            execution,
            executor,
            adapter,
        )
    }

    /// Run one bounded adapter call and account its duration by phase. Every
    /// attempt is timed, including a replayed one: the durations are observed
    /// executor time, and a replay is real executor time spent (issue #34).
    fn execute_bounded<E: DiffusionExecutor + ?Sized>(
        &mut self,
        step: DiffusionStep,
        adapter: &mut E,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        let started_at = Instant::now();
        // A panic must not strand the session task in Running forever: unwind is
        // converted into the same failed-step path as an ordinary executor error,
        // classified `Fatal` (a panicking adapter is never replayed), so the
        // session becomes terminal and `on_session_end` still runs (residency
        // and cache release depend on that notification).
        let execution = catch_unwind(AssertUnwindSafe(|| adapter.execute_step(step)))
            .unwrap_or_else(|payload| {
                let message = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("diffusion executor panicked with a non-string payload");
                Err(DiffusionStepError::Fatal(format!(
                    "executor panicked: {message}"
                )))
            });
        let elapsed_ns = u64::try_from(started_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics.execution_duration_ns = self
            .metrics
            .execution_duration_ns
            .saturating_add(elapsed_ns);
        match step {
            DiffusionStep::PrepareBlock { .. } => {
                self.metrics.prepare_duration_ns =
                    self.metrics.prepare_duration_ns.saturating_add(elapsed_ns);
            }
            DiffusionStep::Denoise { .. } => {
                self.metrics.denoise_duration_ns =
                    self.metrics.denoise_duration_ns.saturating_add(elapsed_ns);
            }
            DiffusionStep::ValidateBlock { .. } => {
                self.metrics.validate_duration_ns =
                    self.metrics.validate_duration_ns.saturating_add(elapsed_ns);
            }
            DiffusionStep::CommitBlock { .. } => {
                self.metrics.commit_duration_ns =
                    self.metrics.commit_duration_ns.saturating_add(elapsed_ns);
            }
        }
        execution
    }

    /// Account for one step attempt's result on first execution or on a retry
    /// resume. One successful or failed step is accounted exactly once,
    /// whatever the number of attempts it took (issue #34).
    #[allow(clippy::too_many_arguments)] // per-step attempt context stays explicit
    fn finish_step<E: DiffusionExecutor + ?Sized>(
        &mut self,
        session_id: DiffusionSessionId,
        raw_task_id: TaskId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
        index: usize,
        execution: Result<DiffusionStepOutcome, DiffusionStepError>,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) -> Result<DiffusionRunOutcome, DiffusionError> {
        let cancelled_after_step = self.sessions[&session_id].cancellation.is_cancelled();
        match execution {
            Ok(outcome) => {
                // A successful bounded operation has taken effect: the scheduler
                // task completes whatever the adapter reported, and the plan
                // advances so a stopped adapter still closes its session.
                self.scheduler.borrow_mut().complete(raw_task_id)?;
                // Fair inter-session rotation (issue #33): completing this step
                // has made the session's next chained step `Ready`; requeuing
                // it to the tail lets the other equal-priority sessions' ready
                // steps be selected first, so a session never monopolises the
                // ready queue until its plan terminates. The operation is
                // inert for a missing successor, for a session cancelled right
                // after this step (its successors are already cancelled), and
                // across priority bands, so the scheduler ordering contract —
                // priority-descending, FIFO by ready-queue arrival — is kept.
                if let Some(next_task) = self
                    .sessions
                    .get(&session_id)
                    .and_then(|session| session.tasks.get(index + 1))
                    .copied()
                {
                    self.scheduler.borrow_mut().requeue_ready_last(next_task)?;
                }
                // Account for effective work only (P10): a short-circuited step
                // never counts as a completed step nor commits its block.
                match outcome {
                    DiffusionStepOutcome::Executed => {
                        self.metrics.steps_completed =
                            self.metrics.steps_completed.saturating_add(1);
                    }
                    DiffusionStepOutcome::Skipped => {
                        self.metrics.steps_skipped = self.metrics.steps_skipped.saturating_add(1);
                    }
                }
                let session = self
                    .sessions
                    .get_mut(&session_id)
                    .ok_or(DiffusionError::UnknownSession(session_id))?;
                session.pending_retry = None;
                session.snapshot.completed_steps += 1;
                if matches!(step, DiffusionStep::CommitBlock { .. })
                    && matches!(outcome, DiffusionStepOutcome::Executed)
                {
                    session.completed_blocks = session.completed_blocks.saturating_add(1);
                    self.metrics.blocks_completed = self.metrics.blocks_completed.saturating_add(1);
                }
                session.snapshot.current_step = None;
                if session.snapshot.completed_steps == session.snapshot.total_steps {
                    session.snapshot.state = DiffusionSessionState::Completed;
                    session.terminal_notification_pending = true;
                    self.metrics.sessions_completed =
                        self.metrics.sessions_completed.saturating_add(1);
                    self.notify_session_end(session_id, executor, adapter);
                    Ok(DiffusionRunOutcome::SessionCompleted {
                        session_id,
                        task_id,
                        step,
                    })
                } else if cancelled_after_step {
                    self.cancel_and_count(session_id)?;
                    self.finish_cancelled(session_id);
                    self.notify_session_end(session_id, executor, adapter);
                    Ok(DiffusionRunOutcome::SessionCancelled {
                        session_id,
                        task_id,
                        step,
                    })
                } else {
                    Ok(DiffusionRunOutcome::StepCompleted {
                        session_id,
                        task_id,
                        step,
                    })
                }
            }
            Err(error) => self.fail_or_retry_step(
                session_id,
                raw_task_id,
                task_id,
                step,
                index,
                error,
                executor,
                adapter,
            ),
        }
    }

    /// Apply the typed-error phase rules and the session's progression limit
    /// (issue #34): a `Retryable` failure on a replay-eligible step replays
    /// the same scheduler task while the budget lasts; everything else —
    /// exhausted budget, rejection, fatal, protocol violation — fails the
    /// session through the one deterministic terminal path.
    #[allow(clippy::too_many_arguments)] // per-step attempt context stays explicit
    fn fail_or_retry_step<E: DiffusionExecutor + ?Sized>(
        &mut self,
        session_id: DiffusionSessionId,
        raw_task_id: TaskId,
        task_id: DiffusionTaskId,
        step: DiffusionStep,
        index: usize,
        mut error: DiffusionStepError,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) -> Result<DiffusionRunOutcome, DiffusionError> {
        enum Classified {
            Retryable,
            Rejected,
            Terminal,
        }
        let mut classified = match (&step, &error) {
            (
                DiffusionStep::ValidateBlock { block },
                DiffusionStepError::BlockRejected {
                    block: rejected, ..
                },
            ) if *block == *rejected => Classified::Rejected,
            (_, DiffusionStepError::Retryable { .. })
                if !matches!(step, DiffusionStep::CommitBlock { .. }) =>
            {
                Classified::Retryable
            }
            _ => Classified::Terminal,
        };
        // Protocol violations are reclassified deterministically as `Fatal`
        // before anything else, so an out-of-phase rejection is never counted
        // as a block rejection and a commit is never replayed.
        if matches!(classified, Classified::Terminal) {
            error = match (step, error) {
                (DiffusionStep::CommitBlock { .. }, DiffusionStepError::Retryable { message }) => {
                    DiffusionStepError::Fatal(format!(
                        "retryable error at the commit boundary is never replayed \
                         (non-idempotent commit): {message}"
                    ))
                }
                (_, DiffusionStepError::BlockRejected { block, reason }) => {
                    DiffusionStepError::Fatal(format!(
                        "block rejection is only valid at ValidateBlock; \
                         {block:?} was rejected outside validation: {reason}"
                    ))
                }
                (_, other) => other,
            };
        }

        let mut exhaustion_recorded = false;
        if matches!(classified, Classified::Retryable) {
            let policy = self.sessions[&session_id].retry_policy;
            let scheduled = self
                .sessions
                .get(&session_id)
                .and_then(|session| session.pending_retry)
                .map_or(0_u32, |retry| retry.scheduled);
            if scheduled < policy.max_retries_per_step {
                let remaining = policy.max_retries_per_step - scheduled - 1;
                if let Some(session) = self.sessions.get_mut(&session_id) {
                    session.pending_retry = Some(PendingRetry {
                        task: raw_task_id,
                        index,
                        scheduled: scheduled + 1,
                    });
                }
                self.metrics.steps_retried = self.metrics.steps_retried.saturating_add(1);
                return Ok(DiffusionRunOutcome::StepRetryScheduled {
                    session_id,
                    task_id,
                    step,
                    error,
                    retries_remaining: remaining,
                });
            }
            // Progression limit reached: the last typed error is reported
            // unchanged on the outcome (classification survives), while the
            // snapshot records explicitly that the exhaustion ended the run.
            classified = Classified::Terminal;
            exhaustion_recorded = true;
        }

        // Dependants cascade to Cancelled through the scheduler; the
        // delta around `fail` counts exactly the tasks this failure
        // cancelled (P5).
        let cancelled_before = self.cancelled_task_count(session_id);
        self.scheduler.borrow_mut().fail(raw_task_id)?;
        let cancelled_after = self.cancelled_task_count(session_id);
        self.metrics.steps_failed = self.metrics.steps_failed.saturating_add(1);
        self.metrics.steps_cancelled = self
            .metrics
            .steps_cancelled
            .saturating_add(cancelled_after.saturating_sub(cancelled_before));
        if matches!(classified, Classified::Rejected) {
            self.metrics.blocks_rejected = self.metrics.blocks_rejected.saturating_add(1);
        }
        let session = self
            .sessions
            .get_mut(&session_id)
            .ok_or(DiffusionError::UnknownSession(session_id))?;
        session.pending_retry = None;
        session.snapshot.state = DiffusionSessionState::Failed;
        session.snapshot.current_step = None;
        session.snapshot.error = Some(if exhaustion_recorded {
            format!("retry attempts exhausted: {error}")
        } else {
            error.to_string()
        });
        session.terminal_notification_pending = true;
        self.metrics.sessions_failed = self.metrics.sessions_failed.saturating_add(1);
        self.notify_session_end(session_id, executor, adapter);
        Ok(DiffusionRunOutcome::StepFailed {
            session_id,
            task_id,
            step,
            error,
        })
    }

    /// Cancel a queued session. Running work is cancelled cooperatively through
    /// its token and is observed at the next safe step boundary.
    pub fn cancel(&mut self, id: DiffusionSessionId) -> Result<(), DiffusionError> {
        let session = self
            .sessions
            .get_mut(&id)
            .ok_or(DiffusionError::UnknownSession(id))?;
        if session.snapshot.state.is_terminal() {
            return Err(DiffusionError::SessionTerminal(id));
        }
        session.cancellation.cancel();
        let safe_boundary = session.snapshot.current_step.is_none();
        let queued = session.snapshot.state == DiffusionSessionState::Queued;
        self.cancel_and_count(id)?;
        if queued || safe_boundary {
            self.finish_cancelled(id);
        }
        Ok(())
    }

    fn cancelled_task_count(&self, id: DiffusionSessionId) -> u64 {
        let Some(session) = self.sessions.get(&id) else {
            return 0;
        };
        let mut count = 0_u64;
        for task_id in &session.tasks {
            if let Ok(snapshot) = self.scheduler.borrow().task(*task_id) {
                if snapshot.state == TaskState::Cancelled {
                    count = count.saturating_add(1);
                }
            }
        }
        count
    }

    /// Cancel every still-schedulable task of the session and add the exact
    /// number of tasks that newly reached `Cancelled` (P5).
    fn cancel_and_count(&mut self, id: DiffusionSessionId) -> Result<(), DiffusionError> {
        let cancelled_before = self.cancelled_task_count(id);
        self.cancel_session_tasks(id)?;
        let cancelled_after = self.cancelled_task_count(id);
        self.metrics.steps_cancelled = self
            .metrics
            .steps_cancelled
            .saturating_add(cancelled_after.saturating_sub(cancelled_before));
        Ok(())
    }

    fn cancel_session_tasks(&mut self, id: DiffusionSessionId) -> Result<(), DiffusionError> {
        let tasks = self
            .sessions
            .get(&id)
            .ok_or(DiffusionError::UnknownSession(id))?
            .tasks
            .clone();
        for task_id in &tasks {
            let state = self.scheduler.borrow().task(*task_id)?.state;
            if matches!(state, TaskState::Ready | TaskState::Blocked) {
                self.scheduler.borrow_mut().cancel(*task_id)?;
            }
        }
        Ok(())
    }

    fn finish_cancelled(&mut self, id: DiffusionSessionId) {
        if let Some(session) = self.sessions.get_mut(&id) {
            if !session.snapshot.state.is_terminal() {
                session.snapshot.state = DiffusionSessionState::Cancelled;
                session.snapshot.current_step = None;
                session.terminal_notification_pending = true;
                self.metrics.sessions_cancelled = self.metrics.sessions_cancelled.saturating_add(1);
            }
        }
    }

    /// Deliver the terminal notification of `id` — but only to the adapter that
    /// owns the session (P2). A cleanup `Err` never reopens or reinterprets the
    /// session; it is recorded on the snapshot and counted (P4).
    fn notify_session_end<E: DiffusionExecutor + ?Sized>(
        &mut self,
        id: DiffusionSessionId,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) {
        let state = {
            let Some(session) = self.sessions.get(&id) else {
                return;
            };
            if session.executor != executor || !session.terminal_notification_pending {
                return;
            }
            session.snapshot.state
        };

        // Cleanup callbacks are retried after either an ordinary error or a
        // panic. They must be idempotent because a release may have partially
        // succeeded before reporting failure.
        let cleanup = catch_unwind(AssertUnwindSafe(|| adapter.on_session_end(id, state)))
            .unwrap_or_else(|payload| {
                let message = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("diffusion cleanup panicked with a non-string payload");
                Err(format!("executor cleanup panicked: {message}"))
            });

        match cleanup {
            Ok(()) => {
                if let Some(session) = self.sessions.get_mut(&id) {
                    session.terminal_notification_pending = false;
                    // Keep a generation failure, if any, but clear a cleanup
                    // error once a retry has successfully released resources.
                    if let Some(existing) = session.snapshot.error.take() {
                        session.snapshot.error = if let Some((base, _)) =
                            existing.split_once("; session cleanup failed: ")
                        {
                            (!base.is_empty()).then(|| base.to_owned())
                        } else if existing.starts_with("session cleanup failed: ") {
                            None
                        } else {
                            Some(existing)
                        };
                    }
                }
            }
            Err(error) => {
                self.metrics.cleanups_failed = self.metrics.cleanups_failed.saturating_add(1);
                if let Some(session) = self.sessions.get_mut(&id) {
                    // Preserve the original execution error, if present, while
                    // replacing any previous cleanup-attempt detail.
                    let existing = session.snapshot.error.take().unwrap_or_default();
                    let base = existing
                        .strip_prefix("session cleanup failed: ")
                        .map_or_else(
                            || {
                                existing
                                    .split("; session cleanup failed: ")
                                    .next()
                                    .unwrap_or(&existing)
                                    .to_owned()
                            },
                            |_| String::new(),
                        );
                    session.snapshot.error = Some(if base.is_empty() {
                        format!("session cleanup failed: {error}")
                    } else {
                        format!("{base}; session cleanup failed: {error}")
                    });
                    // Deliberately leave terminal_notification_pending=true:
                    // reclaim_closed_sessions must defer until cleanup succeeds.
                }
            }
        }
    }

    /// Flush every pending terminal notification of sessions bound to
    /// `executor`, in deterministic session-id order (P6). Notifications of
    /// other keys are untouched and stay pending until their owner is driven.
    fn flush_terminal_notifications<E: DiffusionExecutor + ?Sized>(
        &mut self,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) {
        let pending: Vec<DiffusionSessionId> = self
            .sessions
            .iter()
            .filter(|(_, session)| {
                session.terminal_notification_pending && session.executor == executor
            })
            .map(|(id, _)| *id)
            .collect();
        for id in pending {
            self.notify_session_end(id, executor, adapter);
        }
    }

    /// Cancel a session and synchronously notify the owning adapter when
    /// cancellation reaches a terminal state immediately. Running work remains
    /// cooperative; its callback is issued by run_one after the in-flight step
    /// returns. `executor` must be the key bound to `id`.
    pub fn cancel_with_executor<E: DiffusionExecutor + ?Sized>(
        &mut self,
        id: DiffusionSessionId,
        executor: DiffusionExecutorKey,
        adapter: &mut E,
    ) -> Result<(), DiffusionError> {
        let bound = {
            let session = self
                .sessions
                .get(&id)
                .ok_or(DiffusionError::UnknownSession(id))?;
            session.executor
        };
        self.validate_binding(executor, adapter)?;
        if bound != executor {
            return Err(DiffusionError::ExecutorMismatch(id, executor));
        }
        self.cancel(id)?;
        self.notify_session_end(id, executor, adapter);
        Ok(())
    }

    /// Explicit bounded retention (P8, issue #36): remove orchestration state
    /// for closed sessions — the session record, its plan, its task-index
    /// entries, the scheduler's terminal task records, and the executor key that
    /// served it — atomically per session.
    ///
    /// A closed session is never reclaimed before its terminal notification
    /// has been delivered to the owning adapter, so a host cannot lose a
    /// result or skip a residency release: deliver notifications by driving
    /// `run_one` with the owning key, then reclaim. Session snapshots stay
    /// readable through `session()` until they are reclaimed.
    ///
    /// Retiring the key is what keeps the binding honest: the adapter instance
    /// behind it has already seen `on_session_end`. Whether it may be
    /// registered again for the next request follows its lifecycle contract
    /// ([`DiffusionExecutor::accepts_new_session`]): a closed instance (Clover)
    /// is refused for good, a reusable one gets a fresh key (P1 c).
    pub fn reclaim_closed_sessions(&mut self) -> DiffusionReclaimReport {
        let closed: Vec<(DiffusionSessionId, DiffusionExecutorKey, Vec<TaskId>)> = self
            .sessions
            .iter()
            .filter(|(_, session)| session.snapshot.state.is_terminal())
            .map(|(id, session)| (*id, session.executor, session.tasks.clone()))
            .collect();
        let mut report = DiffusionReclaimReport::default();
        for (id, executor, tasks) in closed {
            if self
                .sessions
                .get(&id)
                .is_some_and(|session| session.terminal_notification_pending)
            {
                report.deferred_terminal_notification.push(id);
                continue;
            }
            self.purge_session(id, executor, &tasks);
            report.reclaimed.push(id);
        }
        report
    }

    /// Reclaim exactly one closed session (issue #36): the selective form of
    /// [`Self::reclaim_closed_sessions`], so a host retiring a consumed result
    /// never purges other closed sessions whose results it has not retrieved
    /// yet. Same ordering contract: a terminal session with an undelivered
    /// terminal notification defers instead of being purged; a non-terminal
    /// session is a defined skip; an unknown session is a typed error.
    pub fn reclaim_session(
        &mut self,
        id: DiffusionSessionId,
    ) -> Result<DiffusionSessionReclaim, DiffusionError> {
        let Some(session) = self.sessions.get(&id) else {
            return Err(DiffusionError::UnknownSession(id));
        };
        if !session.snapshot.state.is_terminal() {
            return Ok(DiffusionSessionReclaim::NotTerminal);
        }
        if session.terminal_notification_pending {
            return Ok(DiffusionSessionReclaim::DeferredTerminalNotification);
        }
        let executor = session.executor;
        let tasks = session.tasks.clone();
        self.purge_session(id, executor, &tasks);
        Ok(DiffusionSessionReclaim::Reclaimed)
    }

    /// Remove every orchestration record of one terminal session atomically:
    /// the session record, its plan, its task-index entries, the scheduler's
    /// terminal task records, and the executor key that served it.
    fn purge_session(
        &mut self,
        id: DiffusionSessionId,
        executor: DiffusionExecutorKey,
        tasks: &[TaskId],
    ) {
        self.scheduler.borrow_mut().forget_terminal_tasks(tasks);
        for task_id in tasks {
            self.task_index.remove(task_id);
        }
        self.sessions.remove(&id);
        self.plans.remove(&id);
        // The key served its only session: retire it so neither it nor the
        // adapter instance behind it can be mistaken for a live pairing.
        self.executors.remove(&executor);
    }

    /// Retained closed-or-live sessions (P8, issue #36): bounded by the host
    /// calling [`Self::reclaim_closed_sessions`] after reading each result.
    pub fn retained_sessions(&self) -> usize {
        self.sessions.len()
    }

    /// Task-index entries still held for retained sessions (P8, issue #36).
    pub fn retained_tasks(&self) -> usize {
        self.task_index.len()
    }

    pub fn session(
        &self,
        id: DiffusionSessionId,
    ) -> Result<DiffusionSessionSnapshot, DiffusionError> {
        self.sessions
            .get(&id)
            .map(|session| session.snapshot.clone())
            .ok_or(DiffusionError::UnknownSession(id))
    }

    /// Whether the terminal notification of `id` is still owed to its owning
    /// adapter (issue #36 contract C2, issue #61 host integration).
    ///
    /// The lifecycle order is *termination → terminal notification delivered →
    /// result consumed → reclamation*. A host that consumes a terminal result
    /// while this flag is `true` breaks that order, so the state has to be
    /// observable from outside the orchestrator.
    pub fn terminal_notification_pending(
        &self,
        id: DiffusionSessionId,
    ) -> Result<bool, DiffusionError> {
        self.sessions
            .get(&id)
            .map(|session| session.terminal_notification_pending)
            .ok_or(DiffusionError::UnknownSession(id))
    }

    pub fn metrics(&self) -> DiffusionMetrics {
        let mut metrics = self.metrics;
        metrics.blocks_pending = self.sessions.values().fold(0_u64, |pending, session| {
            if session.snapshot.state.is_terminal() {
                pending
            } else {
                let total = self
                    .plans
                    .get(&session.snapshot.id)
                    .map_or(0, DiffusionPlan::block_count);
                pending.saturating_add(
                    u64::try_from(total.saturating_sub(session.completed_blocks))
                        .unwrap_or(u64::MAX),
                )
            }
        });
        metrics
    }

    /// Whether `task_id` is currently owned by a live diffusion session's
    /// step chain (issue #37). `ScheduledRuntime::cancel_queued` uses this to
    /// refuse request-side cancellation of diffusion work: cancelling a step
    /// through the request API would strand its session in a non-terminal
    /// state with an unrunnable plan.
    pub(crate) fn owns_task(&self, task_id: TaskId) -> bool {
        self.task_index.contains_key(&task_id)
    }

    /// The orchestrator's own ready steps in scheduler selection order
    /// (priority-descending, FIFO by ready-queue arrival) — exactly the order
    /// a cross-session driver would consume them (issue #33). On the shared
    /// graph, foreign work (opaque requests) is excluded: only step tasks of
    /// live sessions bound to this orchestrator are listed. A fair host drives
    /// the head of this rotation; a terminated, failed or cancelled session
    /// leaves it immediately, and after each completed step the driving
    /// session's successor re-arrives at the tail, so equal-priority sessions
    /// alternate. Observation only: nothing is started.
    pub fn ready_steps(&self) -> Vec<DiffusionTaskId> {
        self.scheduler
            .borrow()
            .ready_tasks(TaskKind::Compute)
            .into_iter()
            .filter(|task_id| self.task_index.contains_key(task_id))
            .map(DiffusionTaskId)
            .collect()
    }

    /// The ordered scheduler identities of one session's plan steps. Ids are
    /// known at admission (the whole chain is submitted up-front), so a host
    /// can wire cross-domain dependencies — e.g. make a device transfer
    /// depend on the session's `CommitBlock` step — before any step has run
    /// (issue #37).
    pub fn session_tasks(
        &self,
        id: DiffusionSessionId,
    ) -> Result<Vec<DiffusionTaskId>, DiffusionError> {
        let session = self
            .sessions
            .get(&id)
            .ok_or(DiffusionError::UnknownSession(id))?;
        Ok(session.tasks.iter().copied().map(DiffusionTaskId).collect())
    }

    /// Borrow the shared task graph. Test-only and crate-private on purpose:
    /// the graph now also carries request/transfer/prefetch records
    /// (issue #37), so raw scheduler access must not escape the runtime.
    /// Public diffusion callers only ever see `DiffusionTaskId` (or, from
    /// issue #37, the explicitly-exposed `as_raw` id, which the request-side
    /// cancellation API still refuses).
    #[cfg(test)]
    pub(crate) fn scheduler(&self) -> std::cell::Ref<'_, Scheduler> {
        self.scheduler.borrow()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Recorder(Vec<DiffusionStep>, AdapterInstanceId);
    impl DiffusionExecutor for Recorder {
        fn execute_step(
            &mut self,
            step: DiffusionStep,
        ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
            self.0.push(step);
            Ok(DiffusionStepOutcome::Executed)
        }
        fn adapter_instance_id(&self) -> AdapterInstanceId {
            self.1
        }
    }

    fn plan() -> DiffusionPlan {
        DiffusionPlan::new(vec![
            DiffusionStep::PrepareBlock { block: BlockId(0) },
            DiffusionStep::Denoise {
                block: BlockId(0),
                iteration: 0,
            },
            DiffusionStep::Denoise {
                block: BlockId(0),
                iteration: 1,
            },
            DiffusionStep::ValidateBlock { block: BlockId(0) },
            DiffusionStep::CommitBlock { block: BlockId(0) },
            DiffusionStep::PrepareBlock { block: BlockId(1) },
            DiffusionStep::Denoise {
                block: BlockId(1),
                iteration: 0,
            },
            DiffusionStep::ValidateBlock { block: BlockId(1) },
            DiffusionStep::CommitBlock { block: BlockId(1) },
        ])
        .unwrap()
    }

    #[test]
    fn adapter_instance_identity_survives_a_move_and_differs_across_instances() {
        let first = Recorder(Vec::new(), AdapterInstanceId::new());
        let first_id = first.adapter_instance_id();
        let second = Recorder(Vec::new(), AdapterInstanceId::new());
        assert_ne!(first_id, second.adapter_instance_id());
        // The same instance moved into a new binding keeps its identity —
        // unlike an address, which changes on move and is recycled on realloc.
        let moved_first = first;
        assert_eq!(moved_first.adapter_instance_id(), first_id);
    }

    #[test]
    fn plan_rejects_missing_validation_and_non_contiguous_denoising() {
        assert!(DiffusionPlan::new(vec![
            DiffusionStep::PrepareBlock { block: BlockId(0) },
            DiffusionStep::Denoise {
                block: BlockId(0),
                iteration: 1
            },
        ])
        .is_err());
    }

    /// #37 borrow discipline, pinned from inside the adapter step: the
    /// mutable borrow of the shared graph taken to *select* the next step must
    /// be released **before** `execute_step` runs. The probe holds a clone of
    /// the graph handle (a crate-internal clone — no host can obtain one) and
    /// takes `try_borrow_mut` during every step: a surviving selection borrow
    /// would surface as a rejected step, not a `BorrowMutError` panic.
    #[test]
    fn shared_graph_borrow_is_released_before_execute_step() {
        struct Probe {
            graph: Rc<RefCell<Scheduler>>,
            id: AdapterInstanceId,
            steps: std::cell::Cell<usize>,
        }
        impl DiffusionExecutor for Probe {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.steps.set(self.steps.get() + 1);
                let Ok(guard) = self.graph.try_borrow_mut() else {
                    return Err("shared graph is still borrowed while the step executes".into());
                };
                // Foreign work is still selectable while the graph is free,
                // which is the property the request plane relies on.
                assert_eq!(guard.ready_count(TaskKind::Transfer), 0);
                drop(guard);
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.id
            }
        }

        let graph = Rc::new(RefCell::new(
            Scheduler::new(SchedulerConfig::default()).expect("scheduler"),
        ));
        let mut orchestrator = DiffusionOrchestrator::from_shared_scheduler(Rc::clone(&graph));
        let mut probe = Probe {
            graph: Rc::clone(&graph),
            id: AdapterInstanceId::new(),
            steps: std::cell::Cell::new(0),
        };
        let key = orchestrator.register_executor(&probe).unwrap();
        let session = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        loop {
            match orchestrator.run_one(key, &mut probe).unwrap() {
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                DiffusionRunOutcome::StepCompleted { .. } => {}
                other => panic!("unexpected outcome: {other:?}"),
            }
        }
        assert_eq!(probe.steps.get(), plan().steps().len());
        assert_eq!(
            orchestrator.session(session).unwrap().state,
            DiffusionSessionState::Completed
        );
        // The graph itself is free once the session is terminal: no borrow is
        // leaked across a step boundary.
        assert!(Rc::clone(&graph).try_borrow_mut().is_ok());
    }

    /// #37 identity contract, checked where the handle is still reachable:
    /// the host-visible opaque token and the crate-internal `Rc::ptr_eq`
    /// agree, two graphs get two tokens, and the token stays valid as long as
    /// the graph lives without ever granting access to it.
    #[test]
    fn graph_identity_token_matches_the_pointer_identity() {
        let first = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let second = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        assert_eq!(first.graph_identity(), first.graph_identity());
        assert_ne!(
            first.graph_identity(),
            second.graph_identity(),
            "private graphs must not share an identity"
        );

        let graph = Rc::new(RefCell::new(
            Scheduler::new(SchedulerConfig::default()).expect("scheduler"),
        ));
        let token = crate::SharedGraphId::of(&graph);
        let orchestrator = DiffusionOrchestrator::from_shared_scheduler(Rc::clone(&graph));
        assert!(Rc::ptr_eq(&graph, orchestrator.shared_scheduler()));
        assert_eq!(token, orchestrator.graph_identity());
        drop(orchestrator);
        // The graph outlives the orchestrator: the identity is the graph's,
        // not the orchestrator's.
        assert_eq!(token, crate::SharedGraphId::of(&graph));
    }

    #[test]
    fn executes_multiple_blocks_in_deterministic_order() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        let id = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        loop {
            match orchestrator.run_one(key, &mut recorder).unwrap() {
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                DiffusionRunOutcome::StepCompleted { .. } => {}
                other => panic!("unexpected outcome: {other:?}"),
            }
        }
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Completed
        );
        assert_eq!(recorder.0.len(), 9);
        assert_eq!(orchestrator.metrics().steps_completed, 9);
    }

    #[test]
    fn failure_cancels_remaining_dependent_steps() {
        struct FailOnce(bool, AdapterInstanceId);
        impl DiffusionExecutor for FailOnce {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                if !self.0 {
                    self.0 = true;
                    Err("synthetic failure".into())
                } else {
                    Ok(DiffusionStepOutcome::Executed)
                }
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.1
            }
        }
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut adapter = FailOnce(false, AdapterInstanceId::new());
        let key = orchestrator.register_executor(&adapter).unwrap();
        let id = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        assert!(matches!(
            orchestrator.run_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::StepFailed { .. }
        ));
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Failed
        );
        assert!(matches!(
            orchestrator.run_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::Idle
        ));
        for task_id in &orchestrator.sessions[&id].tasks {
            assert!(matches!(
                orchestrator.scheduler().task(*task_id).unwrap().state,
                TaskState::Failed | TaskState::Cancelled
            ));
        }
    }

    #[test]
    fn cancellation_during_successful_step_counts_effect_before_cancel() {
        let token = CancellationToken::new();
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        struct CancelAfterStep(CancellationToken, AdapterInstanceId);
        impl DiffusionExecutor for CancelAfterStep {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.0.cancel();
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.1
            }
        }
        let mut adapter = CancelAfterStep(token.clone(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&adapter).unwrap();
        let id = orchestrator
            .submit(plan(), token.clone(), TaskPriority::Normal, key)
            .unwrap();
        assert!(matches!(
            orchestrator.run_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::SessionCancelled { .. }
        ));
        let snapshot = orchestrator.session(id).unwrap();
        assert_eq!(snapshot.completed_steps, 1);
        assert_eq!(snapshot.state, DiffusionSessionState::Cancelled);
        assert_eq!(orchestrator.metrics().steps_completed, 1);
        assert_eq!(orchestrator.metrics().steps_cancelled, 8);
    }

    #[test]
    fn pre_cancelled_session_is_terminal_without_scheduler_tasks() {
        let token = CancellationToken::new();
        token.cancel();
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        let id = orchestrator
            .submit(plan(), token, TaskPriority::Normal, key)
            .unwrap();
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Cancelled
        );
        assert_eq!(orchestrator.scheduler().ready_count(TaskKind::Compute), 0);
    }

    #[test]
    fn token_cancellation_after_admission_prevents_step_execution() {
        let token = CancellationToken::new();
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        let id = orchestrator
            .submit(plan(), token.clone(), TaskPriority::Normal, key)
            .unwrap();
        token.cancel();
        assert!(matches!(
            orchestrator.run_one(key, &mut recorder).unwrap(),
            DiffusionRunOutcome::SessionCancelled { .. }
        ));
        assert!(recorder.0.is_empty());
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Cancelled
        );
    }

    #[test]
    fn queued_session_can_be_cancelled_before_execution() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        let id = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        orchestrator.cancel(id).unwrap();
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Cancelled
        );
        assert_eq!(orchestrator.scheduler().ready_count(TaskKind::Compute), 0);
    }

    /// A host that drives one key exclusively runs that session to completion
    /// and cannot consume the other session's steps: the fairness rotation
    /// (issue #33) governs the ready queue's selection order, not an
    /// obligation to interleave across separate owners. Cross-session
    /// alternation is proven in `tests/issue_33_fair_round_robin.rs`.
    #[test]
    fn driving_one_key_to_completion_leaves_the_other_session_queued() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder_a = Recorder(Vec::new(), AdapterInstanceId::new());
        let recorder_b = Recorder(Vec::new(), AdapterInstanceId::new());
        let key_a = orchestrator.register_executor(&recorder_a).unwrap();
        let key_b = orchestrator.register_executor(&recorder_b).unwrap();
        let first = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_a,
            )
            .unwrap();
        let second = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_b,
            )
            .unwrap();
        while orchestrator.session(first).unwrap().state != DiffusionSessionState::Completed {
            orchestrator.run_one(key_a, &mut recorder_a).unwrap();
        }
        assert_eq!(
            orchestrator.session(second).unwrap().state,
            DiffusionSessionState::Queued
        );
        assert_eq!(recorder_a.0.len(), plan().steps().len());
        assert!(recorder_b.0.is_empty());
    }

    #[test]
    fn invalid_plans_reject_empty_wrong_block_and_missing_validation() {
        assert!(DiffusionPlan::new(vec![]).is_err());
        assert!(DiffusionPlan::new(vec![
            DiffusionStep::PrepareBlock { block: BlockId(1) },
            DiffusionStep::Denoise {
                block: BlockId(1),
                iteration: 0
            },
            DiffusionStep::ValidateBlock { block: BlockId(1) },
            DiffusionStep::CommitBlock { block: BlockId(1) },
        ])
        .is_err());
        assert!(DiffusionPlan::new(vec![
            DiffusionStep::PrepareBlock { block: BlockId(0) },
            DiffusionStep::Denoise {
                block: BlockId(0),
                iteration: 0
            },
            DiffusionStep::CommitBlock { block: BlockId(0) },
        ])
        .is_err());
    }

    #[test]
    fn failure_does_not_cancel_an_independent_session() {
        struct FailFirst(bool, AdapterInstanceId);
        impl DiffusionExecutor for FailFirst {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                if !self.0 {
                    self.0 = true;
                    Err("failure".into())
                } else {
                    Ok(DiffusionStepOutcome::Executed)
                }
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.1
            }
        }
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut failed_adapter = FailFirst(false, AdapterInstanceId::new());
        let mut independent_adapter = FailFirst(true, AdapterInstanceId::new());
        let key_failed = orchestrator.register_executor(&failed_adapter).unwrap();
        let key_independent = orchestrator
            .register_executor(&independent_adapter)
            .unwrap();
        let failed = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::High,
                key_failed,
            )
            .unwrap();
        let independent = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Low,
                key_independent,
            )
            .unwrap();
        assert!(matches!(
            orchestrator
                .run_one(key_failed, &mut failed_adapter)
                .unwrap(),
            DiffusionRunOutcome::StepFailed { .. }
        ));
        assert_eq!(
            orchestrator.session(failed).unwrap().state,
            DiffusionSessionState::Failed
        );
        assert_eq!(
            orchestrator.session(independent).unwrap().state,
            DiffusionSessionState::Queued
        );
        assert!(matches!(
            orchestrator
                .run_one(key_independent, &mut independent_adapter)
                .unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ));
    }

    #[test]
    fn cancellation_is_observed_at_step_boundary() {
        let token = CancellationToken::new();
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        struct CancelAfterStep(CancellationToken, AdapterInstanceId);
        impl DiffusionExecutor for CancelAfterStep {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.0.cancel();
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.1
            }
        }
        let mut adapter = CancelAfterStep(token.clone(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&adapter).unwrap();
        let id = orchestrator
            .submit(plan(), token.clone(), TaskPriority::Normal, key)
            .unwrap();
        assert!(matches!(
            orchestrator.run_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::SessionCancelled { .. }
        ));
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Cancelled
        );
    }

    #[derive(Default)]
    struct CleanupRecorder {
        instance: AdapterInstanceId,
        ended: Vec<(DiffusionSessionId, DiffusionSessionState)>,
    }

    impl DiffusionExecutor for CleanupRecorder {
        fn execute_step(
            &mut self,
            _step: DiffusionStep,
        ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
            Ok(DiffusionStepOutcome::Executed)
        }

        fn adapter_instance_id(&self) -> AdapterInstanceId {
            self.instance
        }

        fn on_session_end(
            &mut self,
            id: DiffusionSessionId,
            state: DiffusionSessionState,
        ) -> Result<(), String> {
            self.ended.push((id, state));
            Ok(())
        }
    }

    #[test]
    fn queued_cancel_flushes_adapter_cleanup_on_next_safe_runtime_call() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = CleanupRecorder::default();
        let key = orchestrator.register_executor(&recorder).unwrap();
        let id = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        orchestrator.cancel(id).unwrap();
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Cancelled
        );

        assert_eq!(
            orchestrator.run_one(key, &mut recorder).unwrap(),
            DiffusionRunOutcome::Idle
        );
        assert_eq!(recorder.ended, vec![(id, DiffusionSessionState::Cancelled)]);
    }

    #[test]
    fn cancel_with_executor_flushes_cleanup_immediately_at_a_safe_boundary() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = CleanupRecorder::default();
        let key = orchestrator.register_executor(&recorder).unwrap();
        let id = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        orchestrator
            .cancel_with_executor(id, key, &mut recorder)
            .unwrap();
        assert_eq!(recorder.ended, vec![(id, DiffusionSessionState::Cancelled)]);
    }

    #[test]
    fn cancel_with_executor_rejects_a_foreign_key() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut owner = CleanupRecorder::default();
        let mut foreign = CleanupRecorder::default();
        let key_a = orchestrator.register_executor(&owner).unwrap();
        let key_b = orchestrator.register_executor(&foreign).unwrap();
        let id = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_a,
            )
            .unwrap();
        assert_eq!(
            orchestrator.cancel_with_executor(id, key_b, &mut foreign),
            Err(DiffusionError::ExecutorMismatch(id, key_b))
        );
        // The session was NOT cancelled by the foreign adapter: the caller must
        // go through the owning key or the plain cancel path.
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Queued
        );
        assert!(foreign.ended.is_empty());
        // A plain cancel still works and defers the notification to the owner.
        orchestrator.cancel(id).unwrap();
        orchestrator.run_one(key_a, &mut owner).unwrap();
        assert_eq!(owner.ended, vec![(id, DiffusionSessionState::Cancelled)]);
    }

    #[test]
    fn cancellation_during_a_step_notifies_adapter_after_the_step_returns() {
        struct CancelDuringStep {
            instance: AdapterInstanceId,
            token: CancellationToken,
            ended: Vec<DiffusionSessionState>,
        }
        impl DiffusionExecutor for CancelDuringStep {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.token.cancel();
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.instance
            }
            fn on_session_end(
                &mut self,
                _id: DiffusionSessionId,
                state: DiffusionSessionState,
            ) -> Result<(), String> {
                self.ended.push(state);
                Ok(())
            }
        }

        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let token = CancellationToken::new();
        let mut executor = CancelDuringStep {
            instance: AdapterInstanceId::new(),
            token: token.clone(),
            ended: Vec::new(),
        };
        let key = orchestrator.register_executor(&executor).unwrap();
        let id = orchestrator
            .submit(plan(), token.clone(), TaskPriority::Normal, key)
            .unwrap();
        assert!(matches!(
            orchestrator.run_one(key, &mut executor).unwrap(),
            DiffusionRunOutcome::SessionCancelled { .. }
        ));
        assert_eq!(
            orchestrator.session(id).unwrap().state,
            DiffusionSessionState::Cancelled
        );
        assert_eq!(executor.ended, vec![DiffusionSessionState::Cancelled]);
    }

    #[derive(Default)]
    struct Panicking {
        instance: AdapterInstanceId,
        ended: Vec<DiffusionSessionState>,
    }
    impl DiffusionExecutor for Panicking {
        fn execute_step(
            &mut self,
            _step: DiffusionStep,
        ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
            panic!("synthetic adapter panic");
        }
        fn adapter_instance_id(&self) -> AdapterInstanceId {
            self.instance
        }
        fn on_session_end(
            &mut self,
            _id: DiffusionSessionId,
            state: DiffusionSessionState,
        ) -> Result<(), String> {
            self.ended.push(state);
            Ok(())
        }
    }

    /// A panic inside an adapter is a bug in that adapter, not a licence to lose
    /// the session: without containment the task stays `Running` forever, the
    /// session never joins the closed set, and `on_session_end` (residency and
    /// cache release) is never called.
    #[test]
    fn a_panicking_adapter_fails_the_session_instead_of_leaking_the_task() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut adapter = Panicking::default();
        let key = orchestrator.register_executor(&adapter).unwrap();
        let id = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            orchestrator.run_one(key, &mut adapter)
        }));
        std::panic::set_hook(hook);

        let outcome = outcome
            .expect("run_one must not unwind out of the orchestrator")
            .unwrap();
        assert!(
            matches!(outcome, DiffusionRunOutcome::StepFailed { .. }),
            "unexpected outcome: {outcome:?}"
        );
        let session = orchestrator.session(id).unwrap();
        assert_eq!(session.state, DiffusionSessionState::Failed);
        let reason = session.error.clone().expect("a panic must be recorded");
        assert!(reason.contains("panicked"), "unhelpful reason: {reason}");
        // The failed session leaves no runnable task, and the terminal
        // notification still reaches the adapter.
        assert!(
            matches!(
                orchestrator.run_one(key, &mut adapter),
                Ok(DiffusionRunOutcome::Idle)
            ),
            "the failed session must not keep a task queued"
        );
        assert_eq!(adapter.ended, vec![DiffusionSessionState::Failed]);
    }

    // ---- M11.4 review corrections: green-phase regression tests ------------
    //
    // These are the new-API forms of the red tests captured in
    // `tests/m11_4_review_regressions.rs` (see docs/audits §9). Each failed on
    // the pre-fix code; here they pin the corrected guarantees.

    /// P1: with two sessions and two adapters, the runnable step of session A
    /// must never be executed by adapter B, even when B is the only adapter
    /// handed to `run_one` while only A has ready work.
    #[test]
    fn a_step_of_one_session_never_runs_on_another_sessions_adapter() {
        #[derive(Default)]
        struct Tagged {
            instance: AdapterInstanceId,
            calls: Vec<DiffusionStep>,
        }
        impl DiffusionExecutor for Tagged {
            fn execute_step(
                &mut self,
                step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.calls.push(step);
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.instance
            }
        }

        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut adapter_a = Tagged::default();
        let mut adapter_b = Tagged::default();
        let key_a = orchestrator.register_executor(&adapter_a).unwrap();
        let key_b = orchestrator.register_executor(&adapter_b).unwrap();
        let session_a = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_a,
            )
            .unwrap();
        let session_b = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_b,
            )
            .unwrap();

        // Deliberately alternate adapters: A runs three steps, then only B is
        // driven. Adapter B must receive B's work and never A's work.
        for _ in 0..3 {
            orchestrator.run_one(key_a, &mut adapter_a).unwrap();
        }
        assert_eq!(orchestrator.session(session_a).unwrap().completed_steps, 3);
        assert_eq!(orchestrator.session(session_b).unwrap().completed_steps, 0);

        orchestrator.run_one(key_b, &mut adapter_b).unwrap();
        assert_eq!(adapter_b.calls, vec![plan().steps()[0]]);
        orchestrator.run_one(key_b, &mut adapter_b).unwrap();
        assert_eq!(adapter_b.calls, plan().steps()[0..2].to_vec());
        assert_eq!(orchestrator.session(session_a).unwrap().completed_steps, 3);
        assert_eq!(orchestrator.session(session_b).unwrap().completed_steps, 2);

        for _ in 0..3 {
            orchestrator.run_one(key_b, &mut adapter_b).unwrap();
        }
        assert_eq!(adapter_b.calls, plan().steps()[0..5].to_vec());
        assert_eq!(adapter_a.calls.len(), 3);
        assert_eq!(orchestrator.session(session_a).unwrap().completed_steps, 3);
        assert_eq!(orchestrator.session(session_b).unwrap().completed_steps, 5);
    }

    /// P2: a terminal notification for session A must never reach adapter B,
    /// even when it is delivered lazily from `run_one`.
    #[test]
    fn a_terminal_notification_never_resets_a_foreign_adapter() {
        #[derive(Default)]
        struct ForeignProbe {
            instance: AdapterInstanceId,
            ended: Vec<DiffusionSessionId>,
            steps: usize,
        }
        impl DiffusionExecutor for ForeignProbe {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                self.steps += 1;
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.instance
            }
            fn on_session_end(
                &mut self,
                id: DiffusionSessionId,
                _state: DiffusionSessionState,
            ) -> Result<(), String> {
                self.ended.push(id);
                Ok(())
            }
        }

        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut adapter_a = ForeignProbe::default();
        let mut adapter_b = ForeignProbe::default();
        let key_a = orchestrator.register_executor(&adapter_a).unwrap();
        let key_b = orchestrator.register_executor(&adapter_b).unwrap();
        let session_a = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_a,
            )
            .unwrap();
        let _session_b = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_b,
            )
            .unwrap();

        // Drive B through one step, then cancel A without its adapter present:
        // the notification is deferred.
        orchestrator.run_one(key_b, &mut adapter_b).unwrap();
        orchestrator.cancel(session_a).unwrap();

        for _ in 0..2 {
            orchestrator.run_one(key_b, &mut adapter_b).unwrap();
        }
        // Adapter B is never the owner of A: its reset path is not invoked.
        assert!(
            adapter_b.ended.is_empty(),
            "adapter B received terminal notifications for {session_a:?}: {:?}",
            adapter_b.ended
        );
        assert_eq!(
            adapter_b.steps, 3,
            "adapter B must keep advancing its own session"
        );

        // The notification still reaches A's owner.
        orchestrator.run_one(key_a, &mut adapter_a).unwrap();
        assert_eq!(adapter_a.ended, vec![session_a]);
    }

    /// P5: cancelling before the first step must account for every planned
    /// step that ends cancelled, not just the one task observed running.
    #[test]
    fn pre_step_cancellation_counts_every_cancelled_step() {
        let token = CancellationToken::new();
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        orchestrator
            .submit(plan(), token.clone(), TaskPriority::Normal, key)
            .unwrap();
        token.cancel();
        assert!(matches!(
            orchestrator.run_one(key, &mut recorder).unwrap(),
            DiffusionRunOutcome::SessionCancelled { .. }
        ));
        assert_eq!(orchestrator.metrics().steps_cancelled, 9);
        assert_eq!(orchestrator.metrics().steps_started, 1);
        assert_eq!(orchestrator.metrics().steps_completed, 0);
    }

    /// P5: cancellation observed at the boundary after a completed step must
    /// count all remaining steps once.
    #[test]
    fn boundary_cancellation_after_a_step_counts_all_remaining_steps() {
        let token = CancellationToken::new();
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        orchestrator
            .submit(plan(), token.clone(), TaskPriority::Normal, key)
            .unwrap();
        assert!(matches!(
            orchestrator.run_one(key, &mut recorder).unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ));
        token.cancel();
        assert!(matches!(
            orchestrator.run_one(key, &mut recorder).unwrap(),
            DiffusionRunOutcome::SessionCancelled { .. }
        ));
        assert_eq!(orchestrator.metrics().steps_completed, 1);
        assert_eq!(orchestrator.metrics().steps_cancelled, 8);
    }

    /// P5 guard: a queued session cancelled through `cancel` counts all of its
    /// steps exactly once, and failure-driven dependent cancellation stacks
    /// exactly on top of it.
    #[test]
    fn queued_cancellation_and_failure_dependants_count_exactly_once() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        struct FailOnce(bool, AdapterInstanceId);
        impl DiffusionExecutor for FailOnce {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                if !self.0 {
                    self.0 = true;
                    Err("synthetic failure".into())
                } else {
                    Ok(DiffusionStepOutcome::Executed)
                }
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.1
            }
        }
        let idle = Recorder(Vec::new(), AdapterInstanceId::new());
        let mut failing = FailOnce(false, AdapterInstanceId::new());
        let key_a = orchestrator.register_executor(&idle).unwrap();
        let key_b = orchestrator.register_executor(&failing).unwrap();
        let cancelled = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_a,
            )
            .unwrap();
        orchestrator.cancel(cancelled).unwrap();
        assert_eq!(orchestrator.metrics().steps_cancelled, 9);

        let _failed = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_b,
            )
            .unwrap();
        assert!(matches!(
            orchestrator.run_one(key_b, &mut failing).unwrap(),
            DiffusionRunOutcome::StepFailed { .. }
        ));
        assert_eq!(orchestrator.metrics().steps_cancelled, 17);
        assert_eq!(orchestrator.metrics().steps_failed, 1);
    }

    /// P6: every pending terminal notification for the driven executor is
    /// flushed by one `run_one`, in deterministic session order.
    #[test]
    fn one_run_one_flushes_all_pending_terminal_notifications_in_order() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        // One key serves one open session, so three sessions need three keys;
        // determinism is asserted on session ids, not keys.
        let mut recorder_a = CleanupRecorder::default();
        let mut recorder_b = CleanupRecorder::default();
        let mut recorder_c = CleanupRecorder::default();
        let key_a = orchestrator.register_executor(&recorder_a).unwrap();
        let key_b = orchestrator.register_executor(&recorder_b).unwrap();
        let key_c = orchestrator.register_executor(&recorder_c).unwrap();
        let first = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_a,
            )
            .unwrap();
        let second = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_b,
            )
            .unwrap();
        let third = orchestrator
            .submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key_c,
            )
            .unwrap();
        orchestrator.cancel(third).unwrap();
        orchestrator.cancel(second).unwrap();
        orchestrator.cancel(first).unwrap();

        assert!(matches!(
            orchestrator.run_one(key_a, &mut recorder_a).unwrap(),
            DiffusionRunOutcome::Idle
        ));
        assert!(matches!(
            orchestrator.run_one(key_b, &mut recorder_b).unwrap(),
            DiffusionRunOutcome::Idle
        ));
        assert!(matches!(
            orchestrator.run_one(key_c, &mut recorder_c).unwrap(),
            DiffusionRunOutcome::Idle
        ));
        assert_eq!(
            recorder_a.ended,
            vec![(first, DiffusionSessionState::Cancelled)]
        );
        assert_eq!(
            recorder_b.ended,
            vec![(second, DiffusionSessionState::Cancelled)]
        );
        assert_eq!(
            recorder_c.ended,
            vec![(third, DiffusionSessionState::Cancelled)]
        );
    }

    /// P10: a skipped step (adapter already stopped) must not count as a
    /// completed step, a committed block, or effective work.
    #[test]
    fn skipped_steps_never_count_as_completed_work_or_blocks() {
        struct SelfStopping {
            instance: AdapterInstanceId,
            blocks: usize,
            stopped: bool,
        }
        impl DiffusionExecutor for SelfStopping {
            fn execute_step(
                &mut self,
                step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                if self.stopped {
                    return Ok(DiffusionStepOutcome::Skipped);
                }
                if let DiffusionStep::CommitBlock { block } = step {
                    self.blocks += 1;
                    if block.0 == 0 {
                        self.stopped = true; // model reached EOS mid-plan
                    }
                }
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.instance
            }
        }

        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut adapter = SelfStopping {
            instance: AdapterInstanceId::new(),
            blocks: 0,
            stopped: false,
        };
        let key = orchestrator.register_executor(&adapter).unwrap();
        let session = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        loop {
            match orchestrator.run_one(key, &mut adapter).unwrap() {
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                DiffusionRunOutcome::StepCompleted { .. } => {}
                other => panic!("unexpected outcome: {other:?}"),
            }
        }
        let metrics = orchestrator.metrics();
        assert_eq!(adapter.blocks, 1);
        assert_eq!(
            metrics.blocks_completed, 1,
            "the phantom second block must not be counted"
        );
        assert_eq!(metrics.steps_completed, 5);
        assert_eq!(metrics.steps_skipped, 4);
        assert_eq!(metrics.blocks_pending, 0);
        assert_eq!(orchestrator.session(session).unwrap().completed_steps, 9);
    }

    /// P4: an adapter cleanup error is surfaced on the session snapshot and
    /// counted, never swallowed.
    #[test]
    fn a_failed_session_cleanup_is_reported_on_the_session() {
        struct DirtyCleanup {
            instance: AdapterInstanceId,
            failures: usize,
        }
        impl DiffusionExecutor for DirtyCleanup {
            fn execute_step(
                &mut self,
                _step: DiffusionStep,
            ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
                Ok(DiffusionStepOutcome::Executed)
            }
            fn adapter_instance_id(&self) -> AdapterInstanceId {
                self.instance
            }
            fn on_session_end(
                &mut self,
                _id: DiffusionSessionId,
                _state: DiffusionSessionState,
            ) -> Result<(), String> {
                self.failures += 1;
                Err("expert release failed".to_owned())
            }
        }

        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut adapter = DirtyCleanup {
            instance: AdapterInstanceId::new(),
            failures: 0,
        };
        let key = orchestrator.register_executor(&adapter).unwrap();
        let session = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        loop {
            match orchestrator.run_one(key, &mut adapter).unwrap() {
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                DiffusionRunOutcome::StepCompleted { .. } => {}
                other => panic!("unexpected outcome: {other:?}"),
            }
        }
        assert_eq!(adapter.failures, 1);
        let snapshot = orchestrator.session(session).unwrap();
        let error = snapshot.error.expect("cleanup failure must be surfaced");
        assert!(
            error.contains("expert release failed"),
            "unhelpful error: {error}"
        );
        assert_eq!(orchestrator.metrics().cleanups_failed, 1);
    }

    /// P8: orchestration state for closed sessions is bounded by an explicit
    /// reclaim that removes sessions, plans, and task indexes atomically — but
    /// never before the terminal notification has been delivered.
    #[test]
    fn closed_sessions_are_reclaimed_only_after_notification_delivery() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = CleanupRecorder::default();
        let key = orchestrator.register_executor(&recorder).unwrap();
        let session = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        loop {
            match orchestrator.run_one(key, &mut recorder).unwrap() {
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                DiffusionRunOutcome::StepCompleted { .. } => {}
                other => panic!("unexpected outcome: {other:?}"),
            }
        }
        // The finished session keeps its snapshot until it is reclaimed.
        assert_eq!(
            orchestrator.session(session).unwrap().state,
            DiffusionSessionState::Completed
        );
        let cancelled_again = orchestrator.cancel(session);
        assert_eq!(
            cancelled_again,
            Err(DiffusionError::SessionTerminal(session))
        );
        let report = orchestrator.reclaim_closed_sessions();
        assert_eq!(report.reclaimed, vec![session]);
        assert!(report.deferred_terminal_notification.is_empty());
        assert!(matches!(
            orchestrator.session(session),
            Err(DiffusionError::UnknownSession(_))
        ));
        // Task index and plan maps must be gone with it (bounded retention).
        assert_eq!(orchestrator.retained_sessions(), 0);

        // A queued-cancelled session defers reclaim until its owner flushes.
        // Reclaiming `session` retired its key, so the same adapter instance is
        // registered again to serve the next request.
        let key = orchestrator.register_executor(&recorder).unwrap();
        let late = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        orchestrator.cancel(late).unwrap();
        let deferred = orchestrator.reclaim_closed_sessions();
        assert!(deferred.reclaimed.is_empty());
        assert_eq!(deferred.deferred_terminal_notification, vec![late]);
        orchestrator.run_one(key, &mut recorder).unwrap();
        let after = orchestrator.reclaim_closed_sessions();
        assert_eq!(after.reclaimed, vec![late]);
        assert_eq!(orchestrator.retained_sessions(), 0);
    }

    #[test]
    fn a_step_never_routes_to_an_unregistered_executor_key() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut foreign_orchestrator =
            DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let foreign_adapter = Recorder(Vec::new(), AdapterInstanceId::new());
        let foreign = foreign_orchestrator
            .register_executor(&foreign_adapter)
            .unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        assert!(matches!(
            orchestrator.run_one(foreign, &mut recorder),
            Err(DiffusionError::UnknownExecutor(_))
        ));
        assert!(matches!(
            orchestrator.submit(
                plan(),
                CancellationToken::new(),
                TaskPriority::Normal,
                foreign
            ),
            Err(DiffusionError::UnknownExecutor(_))
        ));
    }

    /// P1 guard: one adapter instance (one key) serves at most one open
    /// session; the key frees only when the closed session is reclaimed.
    #[test]
    fn a_key_may_drive_at_most_one_open_session_at_a_time() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = CleanupRecorder::default();
        let key = orchestrator.register_executor(&recorder).unwrap();
        let first = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        assert!(matches!(
            orchestrator.submit(plan(), CancellationToken::new(), TaskPriority::Normal, key),
            Err(DiffusionError::ExecutorBusy { .. })
        ));
        // Once the first session is closed AND reclaimed, the adapter instance
        // is free again.
        loop {
            match orchestrator.run_one(key, &mut recorder).unwrap() {
                DiffusionRunOutcome::SessionCompleted { .. } => break,
                DiffusionRunOutcome::StepCompleted { .. } => {}
                other => panic!("unexpected outcome: {other:?}"),
            }
        }
        assert!(matches!(
            orchestrator.submit(plan(), CancellationToken::new(), TaskPriority::Normal, key),
            Err(DiffusionError::ExecutorBusy { .. })
        ));
        // Reclaim retires the key that served `first`; registering the same
        // instance again issues a fresh key that admits the next session.
        orchestrator.reclaim_closed_sessions();
        let key = orchestrator.register_executor(&recorder).unwrap();
        let second = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        assert_ne!(first, second);
    }

    /// P7 (as updated by issue #37): the orchestrator's scheduler task
    /// identities are typed `DiffusionTaskId`, and successive steps carry
    /// distinct ids. Since the unified graph, the raw id of a step can be
    /// revealed deliberately (`DiffusionTaskId::as_raw`) to declare
    /// cross-domain dependencies in the shared graph — but driving or
    /// cancelling that step through the request-side API stays refused
    /// (`ScheduledRuntime::cancel_queued` →
    /// `ScheduledRuntimeError::DiffusionStepOnRequestApi`, proven in
    /// `crates/claymore-runtime/tests/issue_37_unified_graph.rs`).
    #[test]
    fn diffusion_task_ids_are_typed_and_distinct_per_step() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        let outcome = orchestrator.run_one(key, &mut recorder).unwrap();
        let task_id = match outcome {
            DiffusionRunOutcome::StepCompleted { task_id, .. } => task_id,
            other => panic!("unexpected outcome: {other:?}"),
        };
        // `task_id` is `DiffusionTaskId`: a distinct type with no `From`/`get`
        // bridge to `claymore_scheduler::TaskId`. The compile-time separation
        // is the guarantee; this assertion pins the constructor identity so a
        // future regression that returns raw ids fails.
        let again = match orchestrator.run_one(key, &mut recorder).unwrap() {
            DiffusionRunOutcome::StepCompleted { task_id, .. } => task_id,
            other => panic!("unexpected outcome: {other:?}"),
        };
        assert_ne!(task_id, again);
    }

    /// Issue #38: admission rollback must leave no trace. Scheduler tasks
    /// admitted before a mid-chain failure must be purged from the shared
    /// graph entirely — not left `Cancelled` snapshots that keep growing it —
    /// and the graph, the task index, the session map and the metrics all
    /// return to their pre-`submit` state, with the rolled-back raw ids
    /// claiming no session ownership.
    #[test]
    fn admission_rollback_purges_the_partial_chain_from_the_graph() {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut recorder = Recorder(Vec::new(), AdapterInstanceId::new());
        let key = orchestrator.register_executor(&recorder).unwrap();
        // Inject a scheduler-side failure on the third task of the chain: the
        // first two tasks have been admitted and rollback must make them
        // fully disappear.
        orchestrator.fail_admission_after(2);
        let error = orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap_err();
        assert!(matches!(error, DiffusionError::Scheduler(_)), "{error}");
        // No visible session, no index entry (so no rolled-back raw id can
        // claim session ownership), no metric spent.
        assert_eq!(orchestrator.retained_sessions(), 0);
        assert_eq!(orchestrator.retained_tasks(), 0);
        assert_eq!(orchestrator.metrics().sessions_submitted, 0);
        assert_eq!(orchestrator.metrics().blocks_submitted, 0);
        // The partial chain is gone from the shared graph, not parked in
        // `Cancelled` terminal state where it would keep growing the graph and
        // leak through every host's cancellation-event cursor. A plain
        // `cancel` rollback would leave both admitted tasks here; a real purge
        // removes them from the terminal archive, the reverse edges and the
        // cancellation-event log at once.
        let leaked = orchestrator.scheduler().cancelled_task_ids();
        assert!(
            leaked.is_empty(),
            "rollback left cancelled tasks in the shared graph: {leaked:?}"
        );
        // The executor key survived the rollback and is reusable: a failed
        // admission never marks the adapter busy.
        orchestrator
            .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        assert_eq!(orchestrator.retained_tasks(), 9);
        assert!(matches!(
            orchestrator.run_one(key, &mut recorder).unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ));
    }
}
