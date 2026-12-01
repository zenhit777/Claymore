//! Review-regression proofs for the M11.4 Tech-Lead review (2026-11-28).
//!
//! RED phase: these tests were first executed against the UNCORRECTED
//! orchestrator (pre-fix API) and each failed for its defect's behavioural
//! reason — adapter B executing session A's step, A's terminal notification
//! reaching adapter B, `steps_cancelled` counting 1 instead of 8/7, only one
//! deferred notification flushed, and a diffusion task id silently cancelling
//! an unrelated queued request. The captured failure log is
//! `docs/audits/logs/m11.4-p1p2p5p6p7-red-2026-11-28.txt`.
//!
//! GREEN phase (here): the same guarantees are asserted through the corrected
//! session↔executor-bound API. P10's red proof is
//! `p10_blocks_completed_counts_only_effective_commits` in
//! `claymore-model-clover/tests/m11_4_low_confidence.rs`; its green form is
//! `p10_blocks_completed_counts_only_effective_commits` in the same file
//! together with `skipped_steps_never_count_as_completed_work_or_blocks` in
//! `claymore-runtime/src/diffusion.rs`.

use std::cell::Cell;

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionError, DiffusionExecutor,
    DiffusionOrchestrator, DiffusionPlan, DiffusionRunOutcome, DiffusionSessionSnapshot,
    DiffusionSessionState, DiffusionStep, DiffusionStepError, DiffusionStepOutcome,
    GenerationStrategy, RequestInput, RuntimeConfig, ScheduledRuntime,
};
use claymore_runtime::{ExecutionContext, RequestOutput};
use claymore_scheduler::{SchedulerConfig, TaskPriority, TaskState};

fn plan() -> DiffusionPlan {
    DiffusionPlan::new(vec![
        DiffusionStep::PrepareBlock { block: BlockId(0) },
        DiffusionStep::Denoise {
            block: BlockId(0),
            iteration: 0,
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

#[derive(Default)]
struct TaggedRecorder {
    instance: AdapterInstanceId,
    calls: Vec<DiffusionStep>,
    ended: Vec<claymore_runtime::DiffusionSessionId>,
}

impl DiffusionExecutor for TaggedRecorder {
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
    fn on_session_end(
        &mut self,
        id: claymore_runtime::DiffusionSessionId,
        _state: DiffusionSessionState,
    ) -> Result<(), String> {
        self.ended.push(id);
        Ok(())
    }
}

/// P1 — two sessions and two adapters: driving only adapter B must never
/// advance (or even touch) session A.
#[test]
fn p1_a_step_of_session_a_must_not_run_on_adapter_b() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let adapter_a = TaggedRecorder::default();
    let mut adapter_b = TaggedRecorder::default();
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

    // Driving B may only run B's work: it must not consume A's ready step.
    orchestrator.run_one(key_b, &mut adapter_b).unwrap();
    orchestrator.run_one(key_b, &mut adapter_b).unwrap();

    assert_eq!(
        orchestrator.session(session_a).unwrap().completed_steps,
        0,
        "adapter B advanced session A: {:?}",
        adapter_b.calls
    );
    assert_eq!(
        adapter_b.calls,
        plan().steps()[0..2].to_vec(),
        "adapter B must have run its own session's first two steps"
    );
}

/// P2 — a deferred terminal notification for session A must not reach the
/// adapter that owns session B (which would reset B's caches/residency).
#[test]
fn p2_a_deferred_notification_must_not_reach_a_foreign_adapter() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter_a = TaggedRecorder::default();
    let mut adapter_b = TaggedRecorder::default();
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
    orchestrator.cancel(session_a).unwrap();

    orchestrator.run_one(key_b, &mut adapter_b).unwrap();
    orchestrator.run_one(key_b, &mut adapter_b).unwrap();

    assert!(
        adapter_b.ended.is_empty(),
        "adapter B received terminal notification for session {session_a:?}: {:?}",
        adapter_b.ended
    );

    // Delivery still happens for the owner.
    orchestrator.run_one(key_a, &mut adapter_a).unwrap();
    assert_eq!(adapter_a.ended, vec![session_a]);
}

/// P5 — cancel observed before the first step: every planned step that ends
/// cancelled must be counted, not only the one task already running.
#[test]
fn p5_pre_step_cancellation_counts_every_cancelled_step() {
    let token = CancellationToken::new();
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut recorder = TaggedRecorder::default();
    let key = orchestrator.register_executor(&recorder).unwrap();
    orchestrator
        .submit(plan(), token.clone(), TaskPriority::Normal, key)
        .unwrap();
    token.cancel();
    assert!(matches!(
        orchestrator.run_one(key, &mut recorder).unwrap(),
        DiffusionRunOutcome::SessionCancelled { .. }
    ));
    assert_eq!(orchestrator.metrics().steps_cancelled, 8);
    assert_eq!(orchestrator.metrics().steps_completed, 0);
}

/// P5 — cancellation at the boundary after a completed step: the remaining
/// steps are cancelled and counted exactly once.
#[test]
fn p5_boundary_cancellation_after_a_step_counts_all_remaining_steps() {
    let token = CancellationToken::new();
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut recorder = TaggedRecorder::default();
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
    assert_eq!(orchestrator.metrics().steps_cancelled, 7);
}

/// P6 — one `run_one` flushes every pending terminal notification of the
/// driven key, in deterministic session-id order, and never duplicates.
#[test]
fn p6_one_run_flushes_all_pending_notifications_in_session_order() {
    // The one-session-per-key contract means several closed sessions for the
    // same *host* span several keys; flush routing is asserted per key and
    // exactly-once globally.
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut recorder_first = TaggedRecorder::default();
    let mut recorder_second = TaggedRecorder::default();
    let key_first = orchestrator.register_executor(&recorder_first).unwrap();
    let key_second = orchestrator.register_executor(&recorder_second).unwrap();
    let first = orchestrator
        .submit(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_first,
        )
        .unwrap();
    let second = orchestrator
        .submit(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_second,
        )
        .unwrap();
    orchestrator.cancel(second).unwrap();
    orchestrator.cancel(first).unwrap();

    assert!(matches!(
        orchestrator
            .run_one(key_first, &mut recorder_first)
            .unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert!(matches!(
        orchestrator
            .run_one(key_second, &mut recorder_second)
            .unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert_eq!(recorder_first.ended, vec![first]);
    assert_eq!(recorder_second.ended, vec![second]);

    // Driven again: no duplicate delivery.
    orchestrator
        .run_one(key_first, &mut recorder_first)
        .unwrap();
    orchestrator
        .run_one(key_second, &mut recorder_second)
        .unwrap();
    assert_eq!(recorder_first.ended, vec![first]);
    assert_eq!(recorder_second.ended, vec![second]);
}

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

/// P7 — `ScheduledRuntime` owns two schedulers whose opaque ids collide by
/// construction. The diffusion side reports `DiffusionTaskId`, which the
/// request-side API does not accept: red-phase code that extracted the raw
/// scheduler id from the outcome and cancelled through `cancel_queued` now
/// cannot even compile (see the red log). The runtime assertions below pin
/// that request-side operations cannot disturb diffusion sessions and the
/// diffusion step identity stays a `DiffusionTaskId`.
#[test]
fn p7_diffusion_task_ids_must_not_reach_the_request_scheduler() {
    let mut runtime =
        ScheduledRuntime::new(RuntimeConfig::default(), SchedulerConfig::default(), Echo).unwrap();

    let request = runtime
        .submit_request(
            RequestInput::new([7_u8, 7]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [],
        )
        .unwrap();
    #[derive(Default)]
    struct Runner(Cell<usize>, AdapterInstanceId);
    impl DiffusionExecutor for Runner {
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
    let mut runner = Runner::default();
    let key = runtime.register_diffusion_executor(&runner).unwrap();
    runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();

    let outcome = runtime.run_diffusion_one(key, &mut runner).unwrap();
    let task_id = match outcome {
        DiffusionRunOutcome::StepCompleted { task_id, .. } => task_id,
        other => panic!("unexpected outcome: {other:?}"),
    };
    // Type-level isolation: `runtime.cancel_queued(task_id)` is a compile
    // error. This line pins the required identity:
    let _: claymore_runtime::DiffusionTaskId = task_id;

    // The queued request keeps its own state: nothing about driving diffusion
    // touched the request scheduler.
    assert_eq!(runtime.task(request).unwrap().state, TaskState::Ready);
    runtime.cancel_queued(request).unwrap();
    assert_eq!(runtime.task(request).unwrap().state, TaskState::Cancelled);
    // And diffusion keeps running untouched by request-side cancellation.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut runner).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
}

/// P4 — a failed terminal cleanup remains pending, blocks reclamation, and is
/// retried on the next owner-driven run. The adapter callback must be
/// idempotent because a partial release can fail after releasing some entries.
#[derive(Default)]
struct RetryCleanupRecorder {
    instance: AdapterInstanceId,
    cleanup_calls: usize,
}

impl DiffusionExecutor for RetryCleanupRecorder {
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
        _id: claymore_runtime::DiffusionSessionId,
        _state: DiffusionSessionState,
    ) -> Result<(), String> {
        self.cleanup_calls += 1;
        if self.cleanup_calls == 1 {
            Err("transient release failure".to_owned())
        } else {
            Ok(())
        }
    }
}

#[test]
fn p4_failed_cleanup_stays_pending_until_owner_retry_succeeds() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter = RetryCleanupRecorder::default();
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

    assert_eq!(adapter.cleanup_calls, 1);
    assert_eq!(orchestrator.metrics().cleanups_failed, 1);
    let first_reclaim = orchestrator.reclaim_closed_sessions();
    assert!(
        first_reclaim.reclaimed.is_empty(),
        "a session with failed cleanup must not be reclaimed"
    );
    assert_eq!(first_reclaim.deferred_terminal_notification, vec![session]);

    assert!(matches!(
        orchestrator.run_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert_eq!(adapter.cleanup_calls, 2, "cleanup must be retried");
    assert_eq!(
        orchestrator.session(session).unwrap().error,
        None,
        "a successful retry must clear the outstanding cleanup error"
    );

    let second_reclaim = orchestrator.reclaim_closed_sessions();
    assert_eq!(second_reclaim.reclaimed, vec![session]);
    assert!(second_reclaim.deferred_terminal_notification.is_empty());
    // Reclaiming the session retires its key (P1 c), so the retired key can no
    // longer drive anything: no third cleanup is even reachable.
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter),
        Err(DiffusionError::UnknownExecutor(retired)) if retired == key
    ));
    assert_eq!(adapter.cleanup_calls, 2, "cleanup must not be duplicated");
}

// ---------------------------------------------------------------------------
// Complementary Tech-Lead review of `e7a71d7` (28/11): keys are not bound to
// an adapter instance, carry no orchestrator namespace, and survive reclaim.
// ---------------------------------------------------------------------------

/// P1(a) — the review's negative case: two sessions, two adapters, deliberately
/// alternated. A session must never be executed by the foreign adapter, and the
/// foreign adapter must not even observe the step. Each key is registered with
/// its own instance, so the crossed drive is a typed rejection.
#[test]
fn p1_alternate_driving_with_the_wrong_adapter_is_rejected() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter_a = TaggedRecorder::default();
    let mut adapter_b = TaggedRecorder::default();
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

    // Drive each key with the other session's adapter.
    assert!(matches!(
        orchestrator.run_one(key_a, &mut adapter_b),
        Err(DiffusionError::AdapterBindingMismatch { executor }) if executor == key_a
    ));
    assert!(matches!(
        orchestrator.run_one(key_b, &mut adapter_a),
        Err(DiffusionError::AdapterBindingMismatch { executor }) if executor == key_b
    ));

    assert!(
        adapter_b.calls.is_empty(),
        "adapter B executed steps of session A: {:?}",
        adapter_b.calls
    );
    assert!(
        adapter_a.calls.is_empty(),
        "adapter A executed steps of session B: {:?}",
        adapter_a.calls
    );
    assert_eq!(
        orchestrator.session(session_a).unwrap().completed_steps,
        0,
        "session A advanced through adapter B"
    );
    assert_eq!(
        orchestrator.session(session_b).unwrap().completed_steps,
        0,
        "session B advanced through adapter A"
    );

    // The legitimate pairing still works after the refused attempts.
    assert!(matches!(
        orchestrator.run_one(key_a, &mut adapter_a).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    assert_eq!(adapter_a.calls, plan().steps()[0..1].to_vec());
    assert!(adapter_b.calls.is_empty());
}

/// P2 — the deferred terminal notification of session A must not be delivered
/// through adapter B, whose `on_session_end` resets its own caches/residency.
#[test]
fn p2_a_foreign_adapter_must_not_receive_a_deferred_terminal_notification() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter_a = TaggedRecorder::default();
    let mut adapter_b = TaggedRecorder::default();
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
    orchestrator.cancel(session_a).unwrap();

    assert!(matches!(
        orchestrator.run_one(key_a, &mut adapter_b),
        Err(DiffusionError::AdapterBindingMismatch { executor }) if executor == key_a
    ));

    assert!(
        adapter_b.ended.is_empty(),
        "adapter B received the terminal notification of session {session_a:?}: {:?}",
        adapter_b.ended
    );
    assert!(
        adapter_b.calls.is_empty(),
        "adapter B consumed session A work: {:?}",
        adapter_b.calls
    );
    let snapshot_b = orchestrator.session(session_b).unwrap();
    assert_eq!(
        (snapshot_b.completed_steps, snapshot_b.state),
        (0, DiffusionSessionState::Queued),
        "session B lost state through adapter B"
    );

    // The notification is not lost: the owner still receives it.
    assert!(matches!(
        orchestrator.run_one(key_a, &mut adapter_a).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert_eq!(adapter_a.ended, vec![session_a]);
}

/// P1(b) — `DiffusionExecutorKey` must be scoped to the orchestrator that
/// issued it. Two orchestrators both hand out their first local id, so an
/// un-namespaced key passes the other orchestrator's validation.
#[test]
fn p1_a_foreign_orchestrators_executor_key_is_rejected() {
    let mut first = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut second = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let adapter_first = TaggedRecorder::default();
    let mut adapter_second = TaggedRecorder::default();
    let key_first = first.register_executor(&adapter_first).unwrap();
    let _key_second = second.register_executor(&adapter_second).unwrap();
    assert_eq!(
        key_first.get(),
        1,
        "both orchestrators hand out local id 1, so only the namespace separates them"
    );

    assert!(first
        .submit(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_first
        )
        .is_ok());
    assert!(matches!(
        second.submit(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_first
        ),
        Err(DiffusionError::UnknownExecutor(_))
    ));
    assert!(matches!(
        second.run_one(key_first, &mut adapter_second),
        Err(DiffusionError::UnknownExecutor(_))
    ));
}

/// P1(c)/P8 — a key is issued for exactly one session: once the session's
/// orchestration state is reclaimed, the key must not admit a new plan nor be
/// driven again (the adapter instance behind it already refused every further
/// step).
#[test]
fn p1_a_reclaimed_executor_key_cannot_admit_a_new_session() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter = TaggedRecorder::default();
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
    assert_eq!(
        orchestrator.reclaim_closed_sessions().reclaimed,
        vec![session]
    );
    assert!(matches!(
        orchestrator.submit(plan(), CancellationToken::new(), TaskPriority::Normal, key),
        Err(DiffusionError::UnknownExecutor(_))
    ));
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter),
        Err(DiffusionError::UnknownExecutor(_))
    ));
    // The same instance is reusable, under a freshly issued key, only because
    // its lifecycle contract allows it (`accepts_new_session`); a closed
    // instance is refused with `ExecutorInstanceSealed` instead (see the P1(c)
    // tests below).
    let second_key = orchestrator.register_executor(&adapter).unwrap();
    assert_ne!(key, second_key);
    assert!(orchestrator
        .submit(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            second_key
        )
        .is_ok());
}

/// P1 — one adapter instance cannot hold two live keys: that would let a single
/// instance serve two sessions and mix their request-local state.
#[test]
fn p1_one_adapter_instance_cannot_hold_two_live_keys() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let adapter = TaggedRecorder::default();
    let key = orchestrator.register_executor(&adapter).unwrap();
    assert!(matches!(
        orchestrator.register_executor(&adapter),
        Err(DiffusionError::ExecutorAlreadyBound { executor }) if executor == key
    ));
    // Two distinct instances of the same type get distinct keys.
    let other = TaggedRecorder::default();
    assert!(orchestrator.register_executor(&other).is_ok());
}

// ---------------------------------------------------------------------------
// Complementary Tech-Lead review of `f30e336`/`76867b1` (28/11, P1 c): a key
// retired by reclaim could be replaced by a *new* key on the very same adapter
// instance. Clover's `on_session_end` closes the adapter definitively, so that
// second key admits a session that can only fail, and instance identity was
// tracked by memory address — an address does not identify an instance across
// a move, a destruction, or an allocator reuse. These tests pin the lifecycle
// contract before the fix (RED) and after it (GREEN, see the audit dossier).
// ---------------------------------------------------------------------------

/// A recorder that closes its lifecycle when its session ends (the Clover
/// contract: one session per adapter instance).
#[derive(Default)]
struct OneShotRecorder {
    instance: AdapterInstanceId,
    calls: Vec<DiffusionStep>,
    ended: Vec<claymore_runtime::DiffusionSessionId>,
    /// Number of pending `on_session_end` calls that must fail before a
    /// successful one (0: the first cleanup succeeds).
    fail_cleanups: usize,
    cleanup_calls: usize,
    closed: bool,
}

impl DiffusionExecutor for OneShotRecorder {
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
    fn accepts_new_session(&self) -> bool {
        !self.closed
    }
    fn on_session_end(
        &mut self,
        id: claymore_runtime::DiffusionSessionId,
        _state: DiffusionSessionState,
    ) -> Result<(), String> {
        self.cleanup_calls += 1;
        if self.cleanup_calls <= self.fail_cleanups {
            return Err("expert release failed".to_owned());
        }
        self.ended.push(id);
        self.closed = true;
        Ok(())
    }
}

fn drive_to_completion(
    orchestrator: &mut DiffusionOrchestrator,
    adapter: &mut OneShotRecorder,
    key: claymore_runtime::DiffusionExecutorKey,
) {
    loop {
        match orchestrator.run_one(key, adapter).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => return,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
}

/// P1(c) — a closed adapter instance must not be re-registered for a new
/// generation. Its `on_session_end` already released request-local state; a
/// new key on it would only admit a doomed session. RED (pre-fix):
/// `register_executor` happily issues a second key for the closed instance.
#[test]
fn p1_c_a_closed_instance_must_not_be_registered_for_a_new_generation() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter = OneShotRecorder::default();
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    drive_to_completion(&mut orchestrator, &mut adapter, key);
    assert_eq!(
        orchestrator.reclaim_closed_sessions().reclaimed,
        vec![session]
    );

    // The instance served its one session: its lifecycle is closed, so a new
    // generation must be refused at registration, not admitted and failed.
    let re_registered = orchestrator.register_executor(&adapter);
    assert!(
        matches!(
            re_registered,
            Err(DiffusionError::ExecutorInstanceSealed { instance })
                if instance == adapter_instance_of(&adapter)
        ),
        "a closed adapter instance was re-registered with {re_registered:?}"
    );
}

fn adapter_instance_of<E: DiffusionExecutor + ?Sized>(adapter: &E) -> AdapterInstanceId {
    adapter.adapter_instance_id()
}

/// P1(c) — moving the adapter instance (a host storing it in a slot that is
/// later moved) must not change its identity: the same instance keeps its
/// session. A memory address is not an instance identity. RED (pre-fix): the
/// address change is misread as a foreign instance and the step is rejected.
#[test]
fn p1_c_a_moved_instance_keeps_driving_its_key() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut registered = OneShotRecorder::default();
    let key = orchestrator.register_executor(&registered).unwrap();
    orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();

    // The host moves the instance it registered (bit-for-bit move, fresh
    // address): the same live instance must keep its binding.
    let mut moved = std::mem::take(&mut registered);
    assert!(
        matches!(
            orchestrator.run_one(key, &mut moved).unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ),
        "the moved instance lost its session binding"
    );
    assert_eq!(moved.calls, plan().steps()[0..1].to_vec());
}

/// P1(c) — a brand-new instance allocated at the address of a destroyed one is
/// not the instance the key was issued for. It must not be able to execute the
/// old key's session nor receive its notifications; it may only serve a new
/// generation under a fresh key of its own. RED (pre-fix, when the allocator
/// reuses the address — it does on glibc for same-size allocations): the old
/// key silently drives the replacement instance.
#[test]
fn p1_c_an_address_reused_by_a_new_instance_is_not_the_registered_one() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let first = Box::new(OneShotRecorder::default());
    let first_address = std::ptr::from_ref(&*first) as usize;
    let key = orchestrator.register_executor(&*first).unwrap();
    orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();

    // The host destroys the registered instance (while its key still exists)
    // and allocates a replacement of the same type and size.
    drop(first);
    let mut replacement = Box::new(OneShotRecorder::default());
    let reused_address = std::ptr::from_ref(&*replacement) as usize == first_address;

    let outcome = orchestrator.run_one(key, &mut *replacement);
    assert!(
        matches!(
            outcome,
            Err(DiffusionError::AdapterBindingMismatch { executor }) if executor == key
        ),
        "replacement instance (address reused: {reused_address}) drove the old key: {outcome:?}"
    );
    assert!(
        replacement.calls.is_empty(),
        "the replacement instance executed steps of the foreign session: {:?}",
        replacement.calls
    );

    // A destroyed-and-replaced instance is a new instance: it legitimately
    // serves the next generation under a fresh key.
    let second_key = orchestrator.register_executor(&*replacement).unwrap();
    assert_ne!(key, second_key);
    assert!(orchestrator
        .submit(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            second_key
        )
        .is_ok());
}

/// P1(c) — two generations on one orchestrator, driven with deliberately
/// crossed calls: the reclaimed key never runs again, the retired generation's
/// instance never receives the current session's work or notification, and the
/// closed second instance cannot be re-registered for a third generation.
#[test]
fn p1_c_two_generations_alternate_without_mixing_instances() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();

    // Generation 1.
    let mut gen1 = OneShotRecorder::default();
    let key1 = orchestrator.register_executor(&gen1).unwrap();
    let session1 = orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key1)
        .unwrap();
    drive_to_completion(&mut orchestrator, &mut gen1, key1);
    assert_eq!(
        orchestrator.reclaim_closed_sessions().reclaimed,
        vec![session1]
    );
    let gen1_calls_after_close = gen1.calls.len();

    // Generation 2 on a new instance.
    let mut gen2 = OneShotRecorder::default();
    let key2 = orchestrator.register_executor(&gen2).unwrap();
    let session2 = orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key2)
        .unwrap();

    // Crossed attempts while generation 2 is live.
    assert!(matches!(
        orchestrator.run_one(key1, &mut gen1),
        Err(DiffusionError::UnknownExecutor(retired)) if retired == key1
    ));
    assert!(matches!(
        orchestrator.run_one(key1, &mut gen2),
        Err(DiffusionError::UnknownExecutor(retired)) if retired == key1
    ));
    assert!(matches!(
        orchestrator.run_one(key2, &mut gen1),
        Err(DiffusionError::AdapterBindingMismatch { executor }) if executor == key2
    ));
    assert!(matches!(
        orchestrator.submit(plan(), CancellationToken::new(), TaskPriority::Normal, key1),
        Err(DiffusionError::UnknownExecutor(retired)) if retired == key1
    ));
    assert_eq!(
        gen1.calls.len(),
        gen1_calls_after_close,
        "the retired generation's instance ran new work"
    );
    assert!(
        gen1.ended.iter().all(|ended| *ended == session1),
        "the retired instance received a foreign terminal notification: {:?}",
        gen1.ended
    );

    // Generation 2 completes through its own instance only.
    drive_to_completion(&mut orchestrator, &mut gen2, key2);
    assert_eq!(gen2.ended, vec![session2]);
    assert_eq!(
        orchestrator.reclaim_closed_sessions().reclaimed,
        vec![session2]
    );

    // Generation 3 cannot reuse the closed generation-2 instance.
    let re_registered = orchestrator.register_executor(&gen2);
    assert!(
        matches!(
            re_registered,
            Err(DiffusionError::ExecutorInstanceSealed { .. })
        ),
        "a closed adapter instance was re-registered with {re_registered:?}"
    );
}

/// P4/P1(c) — a terminal notification after a failing cleanup stays pending,
/// blocks reclaim, and releases exactly once: each retry is a delivery attempt
/// to the owner only, and the successful attempt is the last one. The session
/// is never reclaimed with a pending notification, and no second release ever
/// reaches the adapter.
#[test]
fn p1_c_a_terminal_notification_after_a_failed_cleanup_releases_exactly_once() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut adapter = OneShotRecorder {
        fail_cleanups: 2,
        ..Default::default()
    };
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    drive_to_completion(&mut orchestrator, &mut adapter, key);

    // Two failed attempts: the notification stays pending, reclaim defers,
    // and only an owner-driven retry attempts the release again.
    for attempt in 1..=2 {
        assert!(
            orchestrator
                .session(session)
                .unwrap()
                .error
                .as_deref()
                .is_some_and(|error| error.contains("expert release failed")),
            "attempt {attempt}: the cleanup failure must be recorded"
        );
        assert_eq!(
            orchestrator.metrics().cleanups_failed,
            attempt as u64,
            "attempt {attempt}: failed cleanup must be counted once"
        );
        assert_eq!(adapter.ended, Vec::new(), "no successful release yet");
        let report = orchestrator.reclaim_closed_sessions();
        assert!(report.reclaimed.is_empty());
        assert_eq!(report.deferred_terminal_notification, vec![session]);
        assert!(matches!(
            orchestrator.run_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::Idle
        ));
    }

    // Owner-driven retry succeeds: exactly one release, then reclaim.
    assert_eq!(
        orchestrator.metrics().cleanups_failed,
        2,
        "a successful retry must not add a cleanup failure"
    );
    assert_eq!(adapter.ended, vec![session]);
    assert_eq!(adapter.cleanup_calls, 3);
    assert!(orchestrator
        .session(session)
        .unwrap()
        .error
        .as_deref()
        .is_none_or(|error| !error.contains("expert release failed")));
    assert_eq!(
        orchestrator.reclaim_closed_sessions().reclaimed,
        vec![session]
    );

    // The retired key can never re-deliver: no fourth call is reachable.
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter),
        Err(DiffusionError::UnknownExecutor(_))
    ));
    assert_eq!(adapter.cleanup_calls, 3, "release must not be duplicated");
}

/// P8 (issue #36) — retention stays bounded while the host reclaims each
/// session after reading its result, and a result is never dropped before it
/// can be read.
#[test]
fn p8_retention_stays_bounded_when_the_host_reclaims_each_result() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let steps = plan().steps().len();
    let mut last_result: Option<DiffusionSessionSnapshot> = None;
    for round in 0..6 {
        let mut adapter = TaggedRecorder::default();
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
        // The result is still readable before reclamation.
        let snapshot = orchestrator.session(session).unwrap();
        assert_eq!(snapshot.state, DiffusionSessionState::Completed);
        assert_eq!(snapshot.completed_steps, steps);
        assert_eq!(adapter.ended, vec![session]);
        last_result = Some(snapshot);
        // Nothing is retained from previous rounds.
        assert_eq!(
            orchestrator.retained_sessions(),
            1,
            "round {round} retained more than the live session"
        );
        assert_eq!(
            orchestrator.retained_tasks(),
            steps,
            "round {round} retained more than the live session's tasks"
        );
        assert_eq!(
            orchestrator.reclaim_closed_sessions().reclaimed,
            vec![session]
        );
    }
    assert_eq!(orchestrator.retained_sessions(), 0);
    assert_eq!(orchestrator.retained_tasks(), 0);
    // The last read result is the one from the last round.
    assert_eq!(
        last_result
            .expect("a result must have been read")
            .completed_steps,
        steps
    );
    // Cumulative accounting survives reclamation.
    assert_eq!(orchestrator.metrics().sessions_completed, 6);
    assert_eq!(orchestrator.metrics().steps_completed, 6 * steps as u64);
}
