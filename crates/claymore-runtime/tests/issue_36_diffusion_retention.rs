//! Issue #36 — bounded retention and host-side retirement of terminal
//! diffusion sessions, proven through the `ScheduledRuntime` host boundary.
//!
//! RED phase (2026-11-29): every test here first failed because the host
//! lifecycle boundary was missing: `ScheduledRuntime` exposed
//! `reclaim_diffusion_sessions()` but no host-facing boundary retrieved the
//! terminal result before purging, no selective retirement existed (a batch
//! reclaim would purge *other* unconsumed closed sessions too), there was no
//! `cancel_diffusion_with_executor` flush path on the host facade, and the
//! retained-session/task counters were not observable through the host. The
//! captured red log is `docs/audits/logs/issue-36-red-2026-11-29.txt`.
//!
//! The lifecycle contract these tests pin:
//!
//! ```text
//! termination → terminal notification delivered → result retrieved/consumed → reclamation
//! ```
//!
//! A terminal notification whose cleanup fails stays pending: retirement
//! defers, the session (and its readable result) is retained, and only an
//! owner-driven `run_diffusion_one` retry that delivers the notification
//! makes retirement possible. `cancel_diffusion` without the executor defers
//! the terminal notification and therefore retirement until a subsequent
//! owner-driven `run_diffusion_one` or `cancel_diffusion_with_executor`.

use std::cell::Cell;

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionError, DiffusionExecutor,
    DiffusionPlan, DiffusionRunOutcome, DiffusionSessionId, DiffusionSessionState, DiffusionStep,
    DiffusionStepError, DiffusionStepOutcome, ExecutionContext, GenerationStrategy, RequestInput,
    RequestOutput, RuntimeConfig, ScheduledRuntime, ScheduledRuntimeError,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

fn plan() -> DiffusionPlan {
    DiffusionPlan::new(vec![
        DiffusionStep::PrepareBlock { block: BlockId(0) },
        DiffusionStep::Denoise {
            block: BlockId(0),
            iteration: 0,
        },
        DiffusionStep::ValidateBlock { block: BlockId(0) },
        DiffusionStep::CommitBlock { block: BlockId(0) },
    ])
    .unwrap()
}

const PLAN_STEPS: usize = 4;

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

fn host() -> ScheduledRuntime<Echo> {
    ScheduledRuntime::new(RuntimeConfig::default(), SchedulerConfig::default(), Echo).unwrap()
}

/// Reusable recorder: counts releases, never refuses a re-registration.
#[derive(Default)]
struct Recorder {
    instance: AdapterInstanceId,
    calls: Cell<usize>,
    ended: Vec<DiffusionSessionId>,
    /// Number of `on_session_end` attempts that must fail before one succeeds
    /// (0: the first attempt succeeds).
    fail_cleanups: usize,
    cleanup_calls: usize,
}

impl Recorder {
    fn new(fail_cleanups: usize) -> Self {
        Self {
            fail_cleanups,
            ..Default::default()
        }
    }
}

impl DiffusionExecutor for Recorder {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.calls.set(self.calls.get() + 1);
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
        self.cleanup_calls += 1;
        if self.cleanup_calls <= self.fail_cleanups {
            return Err("transient release failure".to_owned());
        }
        self.ended.push(id);
        Ok(())
    }
}

/// Drive the session bound to `key` until it reports its terminal outcome.
fn drive_to_terminal(
    runtime: &mut ScheduledRuntime<Echo>,
    key: claymore_runtime::DiffusionExecutorKey,
    adapter: &mut Recorder,
) {
    loop {
        match runtime.run_diffusion_one(key, adapter).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. }
            | DiffusionRunOutcome::StepFailed { .. }
            | DiffusionRunOutcome::SessionCancelled { .. } => return,
            DiffusionRunOutcome::StepCompleted { .. }
            | DiffusionRunOutcome::StepRetryScheduled { .. } => {}
            DiffusionRunOutcome::Idle => {
                panic!("session went idle before its terminal outcome")
            }
        }
    }
}

/// A — the host retrieves the terminal result, then retires: the snapshot is
/// available in the retirement itself (before any purge), and the session
/// becomes unknown only afterwards.
#[test]
fn a_result_is_retrieved_before_reclaim_and_never_lost() {
    let mut runtime = host();
    let mut adapter = Recorder::default();
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    drive_to_terminal(&mut runtime, key, &mut adapter);

    // The result is readable while retained.
    let readable = runtime.diffusion_session(session).unwrap();
    assert_eq!(readable.state, DiffusionSessionState::Completed);

    // Retirement hands back the retrieved result in the same operation that
    // purges the orchestration state: the host cannot lose the result.
    let retired = runtime
        .retire_diffusion_session(session)
        .expect("terminal session retires")
        .expect("terminal session is retired, not skipped");
    assert_eq!(retired.session, session);
    assert!(retired.reclaimed);
    assert_eq!(retired.result.state, DiffusionSessionState::Completed);
    assert_eq!(retired.result.completed_steps, PLAN_STEPS);
    assert_eq!(retired.result, readable);

    // Only now is the session unknown; the adapter saw exactly one release.
    assert!(matches!(
        runtime.diffusion_session(session),
        Err(ScheduledRuntimeError::Diffusion(DiffusionError::UnknownSession(id)))
            if id == session
    ));
    assert_eq!(adapter.ended, vec![session]);
}

/// B — defined, deterministic behaviour with no result to consume: a live
/// session is never purged by a retirement attempt, and an unknown session
/// is a typed error, not a silent no-op.
#[test]
fn b_retire_never_purges_a_live_or_unknown_session() {
    let mut runtime = host();
    let mut adapter = Recorder::default();
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();

    // Run a single step: the session is Running, its result not terminal yet.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    let skipped = runtime
        .retire_diffusion_session(session)
        .expect("live session is a defined skip, not an error");
    assert!(
        skipped.is_none(),
        "a live session must never be retired: {skipped:?}"
    );
    // Nothing was purged: the session and its whole step budget are retained.
    let snapshot = runtime.diffusion_session(session).unwrap();
    assert_eq!(snapshot.completed_steps, 1);
    assert_eq!(runtime.retained_diffusion_sessions(), 1);
    assert_eq!(runtime.retained_diffusion_tasks(), PLAN_STEPS);

    // Unknown session: deterministic typed error. Session ids are local per
    // orchestrator: this runtime has only ever minted one id, so the second
    // id minted by another orchestrator has never existed here.
    let mut other = host();
    let other_first = Recorder::default();
    let other_second = Recorder::default();
    let key_first = other.register_diffusion_executor(&other_first).unwrap();
    let key_second = other.register_diffusion_executor(&other_second).unwrap();
    let _ = other
        .submit_diffusion(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_first,
        )
        .unwrap();
    let foreign = other
        .submit_diffusion(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_second,
        )
        .unwrap();
    assert!(matches!(
        runtime.retire_diffusion_session(foreign),
        Err(ScheduledRuntimeError::Diffusion(
            DiffusionError::UnknownSession(id)
        )) if id == foreign
    ));

    // The live session still completes and retires normally afterwards.
    drive_to_terminal(&mut runtime, key, &mut adapter);
    let retired = runtime
        .retire_diffusion_session(session)
        .unwrap()
        .expect("terminal now");
    assert!(retired.reclaimed);
}

/// C — repeated retirement is idempotent: the second attempt is a typed
/// `UnknownSession`, batch reclaim reports nothing, and no cleanup or index
/// corruption results (a fresh session runs and retires cleanly afterwards).
#[test]
fn c_repeated_retirement_is_idempotent_and_keeps_indexes_consistent() {
    let mut runtime = host();
    let mut adapter = Recorder::default();
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    drive_to_terminal(&mut runtime, key, &mut adapter);
    assert!(
        runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("first retirement reclaims")
            .reclaimed
    );

    for attempt in 0..2 {
        assert!(
            matches!(
                runtime.retire_diffusion_session(session),
                Err(ScheduledRuntimeError::Diffusion(
                    DiffusionError::UnknownSession(id)
                )) if id == session
            ),
            "attempt {attempt}: retirement of a reclaimed session must be a typed error"
        );
        let batch = runtime.reclaim_diffusion_sessions();
        assert!(
            batch.reclaimed.is_empty() && batch.deferred_terminal_notification.is_empty(),
            "attempt {attempt}: batch reclaim must find nothing left: {batch:?}"
        );
        assert_eq!(
            adapter.cleanup_calls, 1,
            "attempt {attempt}: cleanup must never run twice"
        );
        assert_eq!(runtime.retained_diffusion_sessions(), 0);
        assert_eq!(runtime.retained_diffusion_tasks(), 0);
    }

    // Indexes are still consistent: a second session runs and retires clean.
    let mut second = Recorder::default();
    let key2 = runtime.register_diffusion_executor(&second).unwrap();
    let session2 = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key2)
        .unwrap();
    drive_to_terminal(&mut runtime, key2, &mut second);
    assert!(
        runtime
            .retire_diffusion_session(session2)
            .unwrap()
            .expect("second retirement reclaims")
            .reclaimed
    );
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
}

/// D — a failed terminal notification is measured, keeps the notification
/// pending, and defers retirement; the session and its result stay readable
/// until an owner-driven retry delivers the notification, after which the
/// retirement reclaims.
#[test]
fn d_failed_terminal_notification_defers_retirement_until_owner_retry() {
    let mut runtime = host();
    let mut adapter = Recorder::new(1); // first cleanup attempt fails
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    drive_to_terminal(&mut runtime, key, &mut adapter);

    // The failure is measured and recorded on the retained session.
    assert_eq!(runtime.diffusion_metrics().cleanups_failed, 1);
    let pending = runtime.diffusion_session(session).unwrap();
    assert_eq!(pending.state, DiffusionSessionState::Completed);
    assert!(pending
        .error
        .as_deref()
        .is_some_and(|error| error.contains("transient release failure")));

    // Retirement defers: the result is still retrieved, but nothing is purged.
    let deferred = runtime
        .retire_diffusion_session(session)
        .expect("deferral is a defined outcome, not an error")
        .expect("terminal session is reported even when deferred");
    assert!(
        !deferred.reclaimed,
        "pending notification must block reclaim"
    );
    assert_eq!(deferred.result.completed_steps, PLAN_STEPS);
    assert_eq!(runtime.retained_diffusion_sessions(), 1);
    assert_eq!(runtime.retained_diffusion_tasks(), PLAN_STEPS);

    // Owner-driven run flushes the retry; the notification then delivers.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert_eq!(adapter.ended, vec![session]);
    assert_eq!(adapter.cleanup_calls, 2);
    assert_eq!(
        runtime.diffusion_session(session).unwrap().error,
        None,
        "a successful retry clears the cleanup error"
    );

    let retired = runtime
        .retire_diffusion_session(session)
        .unwrap()
        .expect("retirement after delivery");
    assert!(retired.reclaimed);
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
}

/// D (resume ownership) — the pending notification of session A must stay
/// pending while a foreign adapter is driven, and only the owning adapter's
/// run makes A retireable.
#[test]
fn d_only_the_owning_adapter_can_flush_a_pending_notification() {
    let mut runtime = host();
    let mut adapter_a = Recorder::new(1);
    let mut adapter_b = Recorder::default();
    let key_a = runtime.register_diffusion_executor(&adapter_a).unwrap();
    let key_b = runtime.register_diffusion_executor(&adapter_b).unwrap();
    let session_a = runtime
        .submit_diffusion(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_a,
        )
        .unwrap();
    let session_b = runtime
        .submit_diffusion(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_b,
        )
        .unwrap();
    drive_to_terminal(&mut runtime, key_a, &mut adapter_a);

    // A's notification is pending. Driving only B must not deliver it.
    assert_eq!(runtime.diffusion_metrics().cleanups_failed, 1);
    drive_to_terminal(&mut runtime, key_b, &mut adapter_b);
    assert_eq!(
        adapter_a.ended,
        Vec::new(),
        "the foreign adapter must never receive A's terminal notification"
    );

    // A stays retained and deferred until its own owner retries.
    assert!(
        !runtime
            .retire_diffusion_session(session_a)
            .unwrap()
            .expect("A is terminal")
            .reclaimed
    );
    assert!(matches!(
        runtime.run_diffusion_one(key_a, &mut adapter_a).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert_eq!(adapter_a.ended, vec![session_a]);
    assert!(
        runtime
            .retire_diffusion_session(session_a)
            .unwrap()
            .expect("A retires after delivery")
            .reclaimed
    );

    // B retired independently all along.
    assert!(
        runtime
            .retire_diffusion_session(session_b)
            .unwrap()
            .expect("B retires")
            .reclaimed
    );
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
}

/// E — many successive sessions through the host boundary: every result is
/// retrieved, every terminal session is retired, and the retained session and
/// task counters stay bounded by one plan, independent of the number of
/// sessions already processed.
#[test]
fn e_retention_stays_bounded_across_many_host_sessions() {
    const ROUNDS: usize = 16;
    let mut runtime = host();
    let mut reusable = Recorder::default();
    let mut peak_sessions = 0_usize;
    let mut peak_tasks = 0_usize;
    let mut early_peak_sessions = 0_usize;
    let mut early_peak_tasks = 0_usize;

    // Fresh adapter instance per round: the common serving shape.
    for round in 0..ROUNDS {
        let mut adapter = Recorder::default();
        let key = runtime.register_diffusion_executor(&adapter).unwrap();
        let session = runtime
            .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        drive_to_terminal(&mut runtime, key, &mut adapter);
        let snapshot = runtime.diffusion_session(session).unwrap();
        assert_eq!(snapshot.state, DiffusionSessionState::Completed);
        // Sampled while the terminal session is still retained: the peak is
        // the live session plus its tasks, never the accumulated rounds.
        peak_sessions = peak_sessions.max(runtime.retained_diffusion_sessions());
        peak_tasks = peak_tasks.max(runtime.retained_diffusion_tasks());
        let retired = runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("round result");
        assert!(retired.reclaimed, "round {round} deferred unexpectedly");
        if round == 1 {
            early_peak_sessions = peak_sessions;
            early_peak_tasks = peak_tasks;
        }
    }
    // Reusing one adapter instance across rounds (its lifecycle contract
    // allows re-registration): retention stays equally bounded.
    for round in 0..4 {
        let key = runtime.register_diffusion_executor(&reusable).unwrap();
        let session = runtime
            .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        drive_to_terminal(&mut runtime, key, &mut reusable);
        peak_sessions = peak_sessions.max(runtime.retained_diffusion_sessions());
        peak_tasks = peak_tasks.max(runtime.retained_diffusion_tasks());
        let retired = runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("reuse-round result");
        assert!(
            retired.reclaimed,
            "reuse round {round} deferred unexpectedly"
        );
    }

    assert_eq!(
        runtime.diffusion_metrics().sessions_completed,
        ROUNDS as u64 + 4,
        "every round ran its session"
    );
    // Bounded by exactly one live plan — never by the number of sessions.
    assert_eq!(peak_sessions, 1);
    assert_eq!(peak_tasks, PLAN_STEPS);
    assert_eq!(peak_sessions, early_peak_sessions);
    assert_eq!(peak_tasks, early_peak_tasks);
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
    // No request-side payload was ever retained by the diffusion churn.
    assert_eq!(runtime.pending_request_count(), 0);
}

/// F — cancellation without the executor defers the terminal notification and
/// therefore retirement; the session is retained with its Cancelled result
/// readable, and an owner-driven `run_diffusion_one` is the documented
/// resume that makes retirement possible.
#[test]
fn f_cancel_without_executor_defers_retirement_until_owner_driven_flush() {
    let mut runtime = host();
    let mut adapter = Recorder::default();
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();

    runtime.cancel_diffusion(session).unwrap();
    let cancelled = runtime.diffusion_session(session).unwrap();
    assert_eq!(cancelled.state, DiffusionSessionState::Cancelled);

    // Notification not yet delivered: retirement defers, nothing is purged.
    let deferred = runtime
        .retire_diffusion_session(session)
        .unwrap()
        .expect("deferral is defined");
    assert!(!deferred.reclaimed);
    assert_eq!(deferred.result.state, DiffusionSessionState::Cancelled);
    assert_eq!(adapter.ended, Vec::new());
    assert_eq!(runtime.retained_diffusion_sessions(), 1);

    // Documented resume: an owner-driven run flushes the notification.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert_eq!(adapter.ended, vec![session]);
    assert!(
        runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("retirement after flush")
            .reclaimed
    );
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
}

/// F — `cancel_diffusion_with_executor` flushes the owner cleanup safely: the
/// notification is delivered synchronously, so the retirement that follows
/// reclaims immediately.
#[test]
fn f_cancel_with_executor_delivers_then_retirement_reclaims() {
    let mut runtime = host();
    let mut adapter = Recorder::default();
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();

    runtime
        .cancel_diffusion_with_executor(session, key, &mut adapter)
        .unwrap();
    assert_eq!(adapter.ended, vec![session]);
    assert_eq!(
        runtime.diffusion_session(session).unwrap().state,
        DiffusionSessionState::Cancelled
    );
    assert!(
        runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("retirement after executor flush")
            .reclaimed
    );
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
}

/// G — partially failed cleanup stays observable and retryable: each failed
/// attempt is counted and recorded, retirement defers every time, the
/// resources are released exactly once, and the retirement then reclaims with
/// no index or metadata residue.
#[test]
fn g_partially_failed_cleanup_retries_then_retires_exactly_once() {
    let mut runtime = host();
    let mut adapter = Recorder::new(2); // two failed attempts, then success
    let key = runtime.register_diffusion_executor(&adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    drive_to_terminal(&mut runtime, key, &mut adapter);

    for attempt in 1..=2 {
        assert_eq!(
            runtime.diffusion_metrics().cleanups_failed,
            attempt,
            "attempt {attempt}: the failure must be measured"
        );
        assert!(runtime
            .diffusion_session(session)
            .unwrap()
            .error
            .as_deref()
            .is_some_and(|error| error.contains("transient release failure")));
        let deferred = runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("deferral is defined");
        assert!(
            !deferred.reclaimed,
            "attempt {attempt}: pending cleanup must block reclaim"
        );
        assert_eq!(
            runtime.retained_diffusion_sessions(),
            1,
            "attempt {attempt}: the session stays retained until delivery"
        );
        assert!(matches!(
            runtime.run_diffusion_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::Idle
        ));
    }

    // Third attempt succeeds: exactly one release, error cleared, reclaim ok.
    assert_eq!(runtime.diffusion_metrics().cleanups_failed, 2);
    assert_eq!(adapter.ended, vec![session]);
    assert_eq!(adapter.cleanup_calls, 3);
    assert_eq!(runtime.diffusion_session(session).unwrap().error, None);
    let retired = runtime
        .retire_diffusion_session(session)
        .unwrap()
        .expect("retirement after final delivery");
    assert!(retired.reclaimed);
    assert_eq!(retired.result.state, DiffusionSessionState::Completed);
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
    assert!(runtime.reclaim_diffusion_sessions().reclaimed.is_empty());
}

/// H — prolonged mixed serving load (issue #57 complementary mission, #36
/// stress extension): 512 consecutive sessions cycling through the four host
/// shapes (clean completion, cancellation with executor flush, cancellation
/// deferred until an owner-driven flush, completion with one failed cleanup
/// then retry), each retired through `retire_diffusion_session`. At every
/// step retention is bounded by exactly one live session, every deferred
/// result stays readable across the deferral, and after the full load the
/// session and task counters drain to zero with no metadata residue. Two
/// interleaved live sessions additionally prove the bound is
/// concurrent-sessions, never accumulated-sessions.
#[test]
fn h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero() {
    // The review demands hundreds of sessions; 512 keeps the four patterns
    // exactly balanced (128 each) at well under a second of CPU.
    const SESSIONS: usize = 512;
    let mut runtime = host();
    let mut completed = 0;
    let mut cancelled = 0;
    let mut deferred = 0;
    for i in 0..SESSIONS {
        let pattern = i % 4;
        // Pattern 3: the terminal cleanup fails once and succeeds on retry.
        let mut adapter = Recorder::new(if pattern == 3 { 1 } else { 0 });
        let key = runtime.register_diffusion_executor(&adapter).unwrap();
        let session = runtime
            .submit_diffusion(plan(), CancellationToken::new(), TaskPriority::Normal, key)
            .unwrap();
        match pattern {
            0 | 3 => {
                drive_to_terminal(&mut runtime, key, &mut adapter);
                assert_eq!(
                    runtime.diffusion_session(session).unwrap().state,
                    DiffusionSessionState::Completed
                );
            }
            1 => {
                runtime
                    .cancel_diffusion_with_executor(session, key, &mut adapter)
                    .unwrap();
                cancelled += 1;
            }
            _ => {
                runtime.cancel_diffusion(session).unwrap();
                cancelled += 1;
            }
        }
        // Single live session: the retention bound is the session itself.
        assert_eq!(runtime.retained_diffusion_sessions(), 1, "session {i}");
        assert_eq!(
            runtime.retained_diffusion_tasks(),
            PLAN_STEPS,
            "session {i}"
        );
        let retired = runtime
            .retire_diffusion_session(session)
            .unwrap()
            .expect("terminal snapshot");
        if pattern == 2 || pattern == 3 {
            deferred += 1;
            assert!(
                !retired.reclaimed,
                "session {i} pattern {pattern}: a pending terminal notification must block the purge"
            );
            // The result stays readable across the deferral, then the
            // documented owner-driven resume delivers the notification.
            let readable = runtime.diffusion_session(session).unwrap();
            assert_eq!(readable.state, retired.result.state);
            assert!(matches!(
                runtime.run_diffusion_one(key, &mut adapter).unwrap(),
                DiffusionRunOutcome::Idle
            ));
            let retired_again = runtime
                .retire_diffusion_session(session)
                .unwrap()
                .expect("retry snapshot");
            assert!(
                retired_again.reclaimed,
                "session {i} pattern {pattern}: resume must make retirement possible"
            );
            assert_eq!(retired_again.result.state, retired.result.state);
        } else {
            assert!(retired.reclaimed, "session {i} pattern {pattern}");
        }
        assert!(matches!(
            retired.result.state,
            DiffusionSessionState::Completed | DiffusionSessionState::Cancelled
        ));
        if pattern == 0 {
            completed += 1;
        }
        // Nothing lags: both the session record and its task index are gone.
        assert_eq!(runtime.retained_diffusion_sessions(), 0, "session {i}");
        assert_eq!(runtime.retained_diffusion_tasks(), 0, "session {i}");
        assert!(runtime.reclaim_diffusion_sessions().reclaimed.is_empty());
    }
    assert_eq!(
        runtime.diffusion_metrics().sessions_completed,
        (completed + SESSIONS / 4) as u64,
        "patterns 0 and 3 complete"
    );
    assert_eq!(
        runtime.diffusion_metrics().sessions_cancelled,
        cancelled as u64
    );
    assert_eq!(
        runtime.diffusion_metrics().cleanups_failed,
        (deferred / 2) as u64
    );
    assert_eq!(deferred, SESSIONS / 2);

    // Concurrent shape: two live sessions at once bound retention jointly.
    let mut first = Recorder::default();
    let mut second = Recorder::default();
    let key_first = runtime.register_diffusion_executor(&first).unwrap();
    let key_second = runtime.register_diffusion_executor(&second).unwrap();
    let session_first = runtime
        .submit_diffusion(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_first,
        )
        .unwrap();
    let session_second = runtime
        .submit_diffusion(
            plan(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_second,
        )
        .unwrap();
    for _ in 0..PLAN_STEPS / 2 {
        runtime.run_diffusion_one(key_first, &mut first).unwrap();
        runtime.run_diffusion_one(key_second, &mut second).unwrap();
    }
    assert_eq!(runtime.retained_diffusion_sessions(), 2);
    assert_eq!(runtime.retained_diffusion_tasks(), 2 * PLAN_STEPS);
    drive_to_terminal(&mut runtime, key_first, &mut first);
    drive_to_terminal(&mut runtime, key_second, &mut second);
    assert_eq!(runtime.retained_diffusion_sessions(), 2);
    assert!(
        runtime
            .retire_diffusion_session(session_first)
            .unwrap()
            .expect("first concurrent result")
            .reclaimed
    );
    assert_eq!(runtime.retained_diffusion_sessions(), 1);
    assert_eq!(runtime.retained_diffusion_tasks(), PLAN_STEPS);
    assert!(
        runtime
            .retire_diffusion_session(session_second)
            .unwrap()
            .expect("second concurrent result")
            .reclaimed
    );
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);
    // Final drain: no snapshot survives its retirement anywhere.
    assert!(matches!(
        runtime.retire_diffusion_session(session_second),
        Err(ScheduledRuntimeError::Diffusion(
            DiffusionError::UnknownSession(_)
        ))
    ));
}
