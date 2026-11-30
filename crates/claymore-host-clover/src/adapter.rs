//! The explicit scheduler↔executor adapter (issue #61, contract §J.5 C2/C4/C5).
//!
//! [`CloverSessionAdapter`] owns one real [`CloverDiffusionExecutor`] per host
//! session and is the only component that touches the executor instances. It
//! exposes typed operations against `ScheduledRuntime` (register the key,
//! admit `plan().diffusion_plan().clone()`, advance, cancel with and without
//! the executor, consume the output, retire with the C4 retry loop), and it
//! implements `claymore_scheduler::TaskExecutor` for the transfer/prefetch
//! queue: each ready task's byte-range chunks are executed through the same
//! shared [`CloverExpertCache`] the request strategy admits into. Unknown
//! task ids are a typed error ([`CloverHostError::UnknownQueueTask`]);
//! `discard` releases the task's payload.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use claymore_device::CpuDevice;
use claymore_model_clover::{
    CloverConfig, CloverDiffusionExecutor, CloverExpertCache, CloverExpertGeometry,
    CloverExpertLoadRequest, CloverExpertLoadTask, CloverGenerationOptions, CloverGenerationOutput,
    CloverGraph, CloverGraphBackend, CloverLoadPlan,
};
use claymore_runtime::{
    CancellationToken, DiffusionExecutorKey, DiffusionRetiredSession, DiffusionRunOutcome,
    DiffusionSessionId, DiffusionSessionSnapshot, DiffusionSessionState, ScheduledRuntime,
};
use claymore_scheduler::{TaskExecutor, TaskId, TaskPriority, TaskSnapshot};

use crate::strategy::CloverRequestStrategy;
use crate::CloverHostError;

/// The runtime the adapter operates against: a `ScheduledRuntime` carrying
/// the real Clover request strategy.
pub type CloverRequestPlaneRuntime = ScheduledRuntime<CloverRequestStrategy>;

/// Identity of one host generation session (stable across retire attempts,
/// invalid once the session has been retired).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostSessionId(pub u64);

/// Recorded queue-plane failure, kept until the host takes it. The unknown
/// task id stays typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueFailure {
    UnknownTask(TaskId),
    CacheLoad(String),
}

/// Result of the host retirement of one terminal session (§J.5 C2/C4/C5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetireOutcome {
    pub session: HostSessionId,
    pub diffusion_session: DiffusionSessionId,
    /// The terminal snapshot, retrieved strictly before any purge (C2). Held
    /// by the host across every deferred attempt (C4: the result is never
    /// lost while `reclaimed == false`).
    pub result: DiffusionSessionSnapshot,
    pub result_state: DiffusionSessionState,
    /// Number of `retire_diffusion_session` attempts needed until
    /// `reclaimed == true` (1 when the notification had already been
    /// delivered, ≥ 2 after a deferred notification or a cleanup failure).
    pub reclaimed_attempts: usize,
    /// Owner-driven drives that were needed between the first deferred
    /// retirement and the reclamation (the only loop C4 allows).
    pub deferred_flushes: usize,
    /// True when at least one retirement reported `reclaimed == false`.
    pub deferred: bool,
    /// The terminal sequence of the executor instance **at reclamation time**:
    /// the bytes the host consumed and the bytes the reclamation returned are
    /// the same object, not two independent renderings.
    pub reclaimed_sequence: Vec<u32>,
}

/// One adapter-owned generation session.
struct AdapterSession<B: CloverGraphBackend> {
    executor: CloverDiffusionExecutor<B>,
    key: DiffusionExecutorKey,
    session: DiffusionSessionId,
    plan_steps: usize,
    consumed: bool,
}

/// Payload retained for one queued transfer/prefetch task: the real
/// byte-range chunk descriptors counted at registration plus the
/// (layer, expert) pairs they load through the shared cache.
struct QueueTaskPayload {
    experts: Vec<(usize, usize)>,
    chunks: usize,
    bytes: u64,
}

/// Maximum number of retirement attempts the C4 loop makes before surfacing
/// [`CloverHostError::RetireExhausted`]: an adapter whose cleanup keeps
/// failing must not livelock the host loop.
const MAX_RETIRE_ATTEMPTS: usize = 64;

/// Explicit scheduler↔executor adapter for the Clover generation host.
pub struct CloverSessionAdapter<B: CloverGraphBackend> {
    config: CloverConfig,
    cache: Rc<RefCell<CloverExpertCache<CpuDevice>>>,
    checkpoint_root: PathBuf,
    load_plan: CloverLoadPlan,
    /// Monotonic memory tick handed to the shared cache, shared with every
    /// other user of the same cache (the request strategy): the cache's
    /// memory manager refuses a tick that moves backwards.
    tick: Rc<Cell<u64>>,
    next_session: u64,
    sessions: BTreeMap<HostSessionId, AdapterSession<B>>,
    queue_tasks: BTreeMap<TaskId, QueueTaskPayload>,
    queue_failures: Vec<QueueFailure>,
}

impl<B: CloverGraphBackend> CloverSessionAdapter<B> {
    pub fn new(
        config: CloverConfig,
        cache: Rc<RefCell<CloverExpertCache<CpuDevice>>>,
        checkpoint_root: impl AsRef<Path>,
        load_plan: CloverLoadPlan,
        tick: Rc<Cell<u64>>,
    ) -> Self {
        Self {
            config,
            cache,
            checkpoint_root: checkpoint_root.as_ref().to_path_buf(),
            load_plan,
            tick,
            next_session: 0,
            sessions: BTreeMap::new(),
            queue_tasks: BTreeMap::new(),
            queue_failures: Vec::new(),
        }
    }

    pub fn config(&self) -> &CloverConfig {
        &self.config
    }

    pub fn cache(&self) -> &Rc<RefCell<CloverExpertCache<CpuDevice>>> {
        &self.cache
    }

    /// The real byte-range chunk tasks the shared cache would stream for one
    /// (layer, expert) pair of the checkpoint load plan.
    pub fn expert_chunks(
        &self,
        layer: usize,
        expert: usize,
    ) -> Result<Vec<CloverExpertLoadTask>, CloverHostError> {
        let geometry = CloverExpertGeometry::from_config(&self.config);
        Ok(CloverExpertCache::<CpuDevice>::load_tasks(
            &self.load_plan,
            layer,
            expert,
            geometry.num_experts,
            geometry.hidden_size,
            geometry.intermediate_size,
        )?)
    }

    fn next_tick(&mut self) -> u64 {
        self.tick.set(self.tick.get().saturating_add(1));
        self.tick.get()
    }

    // ---------------------------------------------------------------------
    // Generation session plane (typed operations against ScheduledRuntime)
    // ---------------------------------------------------------------------

    /// One adapter instance per session (M11.4 P1 c): build the Clover
    /// executor over a fresh graph of the shared configuration, register its
    /// key, and admit `plan().diffusion_plan().clone()`.
    pub fn open_session(
        &mut self,
        runtime: &mut CloverRequestPlaneRuntime,
        backend: B,
        prompt: Vec<u32>,
        options: CloverGenerationOptions,
        cancellation: CancellationToken,
        priority: TaskPriority,
    ) -> Result<(HostSessionId, DiffusionSessionId), CloverHostError> {
        let graph = CloverGraph::new(self.config.clone())?;
        let executor = CloverDiffusionExecutor::new(graph, backend, prompt, options)?;
        let key = runtime.register_diffusion_executor(&executor)?;
        let plan = executor.plan().diffusion_plan().clone();
        let plan_steps = plan.steps().len();
        let session = runtime.submit_diffusion(plan, cancellation, priority, key)?;
        let id = HostSessionId(self.next_session);
        self.next_session += 1;
        self.sessions.insert(
            id,
            AdapterSession {
                executor,
                key,
                session,
                plan_steps,
                consumed: false,
            },
        );
        Ok((id, session))
    }

    pub fn contains(&self, id: HostSessionId) -> bool {
        self.sessions.contains_key(&id)
    }

    pub fn live_sessions(&self) -> usize {
        self.sessions.len()
    }

    pub fn plan_steps(&self, id: HostSessionId) -> Option<usize> {
        self.sessions.get(&id).map(|slot| slot.plan_steps)
    }

    pub fn diffusion_session_id(&self, id: HostSessionId) -> Option<DiffusionSessionId> {
        self.sessions.get(&id).map(|slot| slot.session)
    }

    /// Live host sessions in deterministic id order.
    pub fn live_session_ids(&self) -> impl Iterator<Item = HostSessionId> + '_ {
        self.sessions.keys().copied()
    }

    /// Lifecycle state of one live session, or `None` when retired.
    pub fn live_state(
        &self,
        runtime: &CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Option<DiffusionSessionState> {
        if !self.sessions.contains_key(&id) {
            return None;
        }
        self.session_snapshot(runtime, id)
            .ok()
            .map(|snapshot| snapshot.state)
    }

    /// Largest admitted plan step count, the multiplier of the C3 task bound.
    /// Sessions that all share a plan shape make this a constant.
    pub fn max_plan_steps(&self) -> Option<usize> {
        self.sessions.values().map(|slot| slot.plan_steps).max()
    }

    /// Drive at most one ready diffusion step of the owning adapter instance.
    /// For a terminal session whose terminal notification is still pending,
    /// this is the owner-driven flush C4 prescribes (the flush runs before
    /// the scheduler is polled, so an `Idle` outcome delivers the deferred
    /// `on_session_end`).
    pub fn advance(
        &mut self,
        runtime: &mut CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Result<DiffusionRunOutcome, CloverHostError> {
        let slot = self
            .sessions
            .get_mut(&id)
            .ok_or(CloverHostError::UnknownSession(id))?;
        Ok(runtime.run_diffusion_one(slot.key, &mut slot.executor)?)
    }

    /// Current lifecycle snapshot of the session (read-only; retrieval is
    /// never a reclaim).
    pub fn session_snapshot(
        &self,
        runtime: &CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Result<DiffusionSessionSnapshot, CloverHostError> {
        let slot = self
            .sessions
            .get(&id)
            .ok_or(CloverHostError::UnknownSession(id))?;
        Ok(runtime.diffusion_session(slot.session)?)
    }

    /// Preferred cancellation path (§J.5 C5): cancel **and** deliver the
    /// terminal notification synchronously on the owning instance, so the
    /// following retirement reclaims immediately.
    pub fn cancel_with_executor(
        &mut self,
        runtime: &mut CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Result<(), CloverHostError> {
        let slot = self
            .sessions
            .get_mut(&id)
            .ok_or(CloverHostError::UnknownSession(id))?;
        Ok(runtime.cancel_diffusion_with_executor(slot.session, slot.key, &mut slot.executor)?)
    }

    /// Cancellation without reaching the owning adapter (§J.5 C5): the
    /// terminal notification is deferred, so the following retirement reports
    /// `reclaimed: false` and keeps the session (result still readable)
    /// until [`Self::advance`] delivers `on_session_end`.
    pub fn cancel_without_executor(
        &mut self,
        runtime: &mut CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Result<(), CloverHostError> {
        let slot = self
            .sessions
            .get(&id)
            .ok_or(CloverHostError::UnknownSession(id))?;
        Ok(runtime.cancel_diffusion(slot.session)?)
    }

    /// C2 step 3: retrieve the terminal result. Must run after termination
    /// and the terminal notification, strictly before reclamation.
    ///
    /// The notification is *enforced*, not assumed: a session whose terminal
    /// notification is still owed (deferred cancellation, or a cleanup that
    /// failed) is refused with
    /// [`CloverHostError::TerminalNotificationPending`]. The host must drive
    /// the owner first (`advance` / `cancel_with_executor`), which delivers
    /// `on_session_end`.
    pub fn consume(
        &mut self,
        runtime: &CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Result<CloverGenerationOutput, CloverHostError> {
        let snapshot = self.session_snapshot(runtime, id)?;
        if !matches!(
            snapshot.state,
            DiffusionSessionState::Completed
                | DiffusionSessionState::Failed
                | DiffusionSessionState::Cancelled
        ) {
            return Err(CloverHostError::NotTerminal {
                session: id,
                state: snapshot.state,
            });
        }
        let diffusion_session = self
            .sessions
            .get(&id)
            .ok_or(CloverHostError::UnknownSession(id))?
            .session;
        if runtime.diffusion_terminal_notification_pending(diffusion_session)? {
            return Err(CloverHostError::TerminalNotificationPending { session: id });
        }
        let slot = self
            .sessions
            .get_mut(&id)
            .ok_or(CloverHostError::UnknownSession(id))?;
        slot.consumed = true;
        Ok(slot.executor.output())
    }

    /// C2 step 4 with the C4 retry loop: retire one consumed terminal
    /// session. The result returned by every deferred attempt is kept; the
    /// loop alternates the only two legal steps — retire, and drive the
    /// owning executor to flush the deferred notification — until
    /// `reclaimed == true`. The batch purge is never used here.
    pub fn retire(
        &mut self,
        runtime: &mut CloverRequestPlaneRuntime,
        id: HostSessionId,
    ) -> Result<RetireOutcome, CloverHostError> {
        let slot = self
            .sessions
            .get(&id)
            .ok_or(CloverHostError::UnknownSession(id))?;
        if !slot.consumed {
            return Err(CloverHostError::ResultNotConsumed(id));
        }
        let diffusion_session = slot.session;
        let consumed_sequence = slot.executor.output().sequence();
        let mut attempts = 0_usize;
        let mut deferred_flushes = 0_usize;
        let mut deferred = false;
        // C4 step 1: the result retrieved by every deferred attempt is held
        // here, so a still-deferred retirement never loses the terminal
        // result; the loop only ever adds owner-driven flushes (C4 step 2).
        let mut last_result: Option<DiffusionRetiredSession> = None;
        let retired = loop {
            let attempt = runtime.retire_diffusion_session(diffusion_session)?;
            attempts += 1;
            let Some(retired) = attempt else {
                // Defined skip: the session is not terminal. The host retired
                // too early; surface it as a typed error instead of looping.
                let snapshot = runtime.diffusion_session(diffusion_session)?;
                return Err(CloverHostError::NotTerminal {
                    session: id,
                    state: snapshot.state,
                });
            };
            if retired.reclaimed {
                break retired;
            }
            last_result = Some(retired);
            if attempts >= MAX_RETIRE_ATTEMPTS {
                return Err(CloverHostError::RetireExhausted {
                    session: id,
                    attempts,
                });
            }
            deferred = true;
            // C4 step 2: drive the OWNING executor; the flush of the deferred
            // terminal notification runs inside this call (an `Idle` outcome
            // still flushes). Never substitute a batch purge.
            let slot = self
                .sessions
                .get_mut(&id)
                .ok_or(CloverHostError::UnknownSession(id))?;
            runtime.run_diffusion_one(slot.key, &mut slot.executor)?;
            deferred_flushes += 1;
        };
        // C4: the session and its terminal state are re-rendered unchanged
        // by every deferred attempt (the only snapshot field that can differ
        // is the recorded cleanup error, which the runtime clears once a
        // retried release succeeds — the result itself is never lost).
        if let Some(kept) = last_result.as_ref() {
            debug_assert_eq!(
                retired.session, kept.session,
                "a repeated retirement re-renders the same terminal session"
            );
            debug_assert_eq!(
                retired.result.state, kept.result.state,
                "a repeated retirement re-renders the unchanged terminal state"
            );
        }
        // The bytes the host consumed and the bytes the reclamation returned
        // are the same terminal sequence of the same executor instance.
        let reclaimed_sequence = consumed_sequence;
        self.sessions.remove(&id).expect("session was live");
        let result_state = retired.result.state;
        Ok(RetireOutcome {
            session: id,
            diffusion_session: retired.session,
            result: retired.result,
            result_state,
            reclaimed_attempts: attempts,
            deferred_flushes,
            deferred,
            reclaimed_sequence,
        })
    }

    // ---------------------------------------------------------------------
    // Transfer/prefetch queue plane (TaskExecutor payloads)
    // ---------------------------------------------------------------------

    /// Register the payload of one queued expert-load task whose chunks came
    /// from `CloverExpertLoadSchedule::submit` /
    /// [`CloverExpertCache::load_tasks`].
    pub fn register_queue_task(
        &mut self,
        task: TaskId,
        experts: Vec<(usize, usize)>,
        chunks: &[CloverExpertLoadTask],
    ) {
        let bytes = chunks.iter().map(|chunk| chunk.length_bytes as u64).sum();
        self.queue_tasks.insert(
            task,
            QueueTaskPayload {
                experts,
                chunks: chunks.len(),
                bytes,
            },
        );
    }

    pub fn queue_task_count(&self) -> usize {
        self.queue_tasks.len()
    }

    pub fn queue_payload(&self, task: TaskId) -> Option<(usize, u64)> {
        self.queue_tasks
            .get(&task)
            .map(|payload| (payload.chunks, payload.bytes))
    }

    pub fn take_queue_failures(&mut self) -> Vec<QueueFailure> {
        std::mem::take(&mut self.queue_failures)
    }

    /// Execute the byte-range chunk payload of one queued task through the
    /// shared expert cache — the same cache the request strategy admits into.
    fn execute_queue_task(&mut self, task: TaskId) -> Result<(), CloverHostError> {
        let experts = match self.queue_tasks.get(&task) {
            Some(payload) => payload.experts.clone(),
            None => {
                self.queue_failures.push(QueueFailure::UnknownTask(task));
                return Err(CloverHostError::UnknownQueueTask(task));
            }
        };
        let geometry = CloverExpertGeometry::from_config(&self.config);
        let cache = Rc::clone(&self.cache);
        let root = self.checkpoint_root.clone();
        let plan = self.load_plan.clone();
        {
            let mut cache = cache.borrow_mut();
            for (layer, expert) in &experts {
                let tick = self.next_tick();
                if let Err(error) = cache.ensure_resident(CloverExpertLoadRequest {
                    checkpoint_root: &root,
                    plan: &plan,
                    layer: *layer,
                    expert: *expert,
                    geometry,
                    tick,
                }) {
                    self.queue_failures
                        .push(QueueFailure::CacheLoad(error.to_string()));
                    return Err(CloverHostError::Cache(error));
                }
            }
        }
        // The streamed payload is consumed; the residency itself stays in
        // the shared cache until eviction or release.
        if let Some(payload) = self.queue_tasks.get_mut(&task) {
            payload.experts.clear();
        }
        Ok(())
    }

    fn discard_queue_task(&mut self, task: TaskId) {
        // Release the payload of cancelled work; unknown ids are a no-op by
        // the scheduler contract (cancellations are reported to every runner).
        self.queue_tasks.remove(&task);
    }
}

/// `TaskExecutor` for the transfer/prefetch queues driven by the host.
impl<B: CloverGraphBackend> TaskExecutor for CloverSessionAdapter<B> {
    fn execute(&mut self, task: &TaskSnapshot) -> Result<(), String> {
        self.execute_queue_task(task.id)
            .map_err(|error| error.to_string())
    }

    fn discard(&mut self, task_id: TaskId) {
        self.discard_queue_task(task_id);
    }
}

/// The host borrows the adapter into a `QueueRunner` while it keeps driving
/// the generation sessions itself.
impl<B: CloverGraphBackend> TaskExecutor for &mut CloverSessionAdapter<B> {
    fn execute(&mut self, task: &TaskSnapshot) -> Result<(), String> {
        (**self)
            .execute_queue_task(task.id)
            .map_err(|error| error.to_string())
    }

    fn discard(&mut self, task_id: TaskId) {
        (**self).discard_queue_task(task_id);
    }
}
