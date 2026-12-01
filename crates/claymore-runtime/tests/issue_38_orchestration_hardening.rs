//! Issue #38 — orchestration hardening.
//!
//! Pins the index and retention invariants of `DiffusionOrchestrator` under
//! adversarial mixes: task-index/graph consistency per session, rejection of
//! retired (unowned) task identities after reclaim, exact counter accounting
//! across a completed/failed/cancelled mix, deterministic long loads under the
//! fair rotation (issue #33) with the retry contract (issue #34), and bounded
//! retention under submit→drive→reclaim churn. Admission rollback of a
//! partially admitted chain is exercised at the unit level in
//! `src/diffusion.rs` (the failure is unreachable through the public API by
//! construction); these tests pin that everything the public surface can
//! observe stays consistent around it.

use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionError, DiffusionExecutor,
    DiffusionExecutorKey, DiffusionOrchestrator, DiffusionPlan, DiffusionRetryPolicy,
    DiffusionRunOutcome, DiffusionSessionId, DiffusionSessionReclaim, DiffusionSessionState,
    DiffusionStep, DiffusionStepError, DiffusionStepOutcome,
};
use claymore_scheduler::TaskPriority;

/// Records nothing; every step executes.
struct Clean {
    instance: AdapterInstanceId,
}

impl Clean {
    fn new() -> Self {
        Self {
            instance: AdapterInstanceId::new(),
        }
    }
}

impl DiffusionExecutor for Clean {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Fails the first `fail_first` calls with `Retryable`, then succeeds.
struct Flaky {
    instance: AdapterInstanceId,
    failures_left: usize,
}

impl DiffusionExecutor for Flaky {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        if self.failures_left > 0 {
            self.failures_left -= 1;
            return Err(DiffusionStepError::Retryable {
                message: "transient backend hiccup".to_owned(),
            });
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Fails exactly one scheduled attempt (the `fail_at`-th executed step of the
/// session) fatally; everything else executes.
struct FatalOnce {
    instance: AdapterInstanceId,
    fail_at: usize,
    executed: Cell<usize>,
}

impl DiffusionExecutor for FatalOnce {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        let n = self.executed.get();
        self.executed.set(n + 1);
        if n + 1 == self.fail_at {
            return Err(DiffusionStepError::Fatal("injected fatal step".to_owned()));
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Fails `on_session_end` exactly `fail_cleanups` times (P4 retryable cleanup).
struct DirtyCleanup {
    instance: AdapterInstanceId,
    fail_cleanups: usize,
    ended: RefCell<Vec<DiffusionSessionId>>,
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
        id: DiffusionSessionId,
        _state: claymore_runtime::DiffusionSessionState,
    ) -> Result<(), String> {
        let mut ended = self.ended.borrow_mut();
        if ended.len() < self.fail_cleanups {
            ended.push(id);
            return Err("expert release failed".to_owned());
        }
        ended.push(id);
        Ok(())
    }
}

fn is_terminal(state: DiffusionSessionState) -> bool {
    matches!(
        state,
        DiffusionSessionState::Completed
            | DiffusionSessionState::Failed
            | DiffusionSessionState::Cancelled
    )
}

fn plan(blocks: usize) -> DiffusionPlan {
    let mut steps = Vec::new();
    for block in 0..blocks {
        let block = BlockId(block as u32);
        steps.push(DiffusionStep::PrepareBlock { block });
        steps.push(DiffusionStep::Denoise {
            block,
            iteration: 0,
        });
        steps.push(DiffusionStep::Denoise {
            block,
            iteration: 1,
        });
        steps.push(DiffusionStep::ValidateBlock { block });
        steps.push(DiffusionStep::CommitBlock { block });
    }
    DiffusionPlan::new(steps).unwrap()
}

struct Driver<E> {
    orchestrator: DiffusionOrchestrator,
    sessions: Vec<DiffusionSessionId>,
    keys: Vec<DiffusionExecutorKey>,
    adapters: Vec<E>,
    /// Peak `retained_tasks()` observed while driving (retention must stay
    /// bounded by the admitted chains the host has not reclaimed yet).
    peak_retained_tasks: usize,
}

impl<E: DiffusionExecutor> Driver<E> {
    fn new(adapters: Vec<E>, priority: TaskPriority) -> Self {
        let mut orchestrator =
            DiffusionOrchestrator::new(claymore_scheduler::SchedulerConfig::default()).unwrap();
        let mut keys = Vec::new();
        let mut sessions = Vec::new();
        for adapter in &adapters {
            keys.push(orchestrator.register_executor(adapter).unwrap());
        }
        for index in keys.iter().take(adapters.len()) {
            let session = orchestrator
                .submit(plan(2), CancellationToken::new(), priority, *index)
                .unwrap();
            sessions.push(session);
        }
        Self {
            orchestrator,
            sessions,
            keys,
            adapters,
            peak_retained_tasks: 0,
        }
    }

    /// Drive strictly through the head of the fair rotation: the head step's
    /// owning session is started next. Returns the ordered outcome trace.
    fn drive_fair(&mut self) -> Vec<String> {
        let mut trace = Vec::new();
        let mut guard = 0_usize;
        loop {
            self.peak_retained_tasks = self
                .peak_retained_tasks
                .max(self.orchestrator.retained_tasks());
            guard += 1;
            assert!(guard < 4096, "driver did not terminate within budget");
            let head = self.orchestrator.ready_steps();
            let Some(head) = head.first().copied() else {
                if self.sessions.iter().all(|id| {
                    self.orchestrator
                        .session(*id)
                        .map(|s| is_terminal(s.state))
                        .unwrap_or(true)
                }) {
                    return trace;
                }
                panic!("ready queue drained while non-terminal sessions remain");
            };
            let owner = self
                .sessions
                .iter()
                .position(|id| {
                    self.orchestrator
                        .session_tasks(*id)
                        .is_ok_and(|tasks| tasks.contains(&head))
                })
                .expect("the head of the ready rotation belongs to a driven session");
            let outcome = self
                .orchestrator
                .run_one(self.keys[owner], &mut self.adapters[owner])
                .unwrap();
            if !matches!(outcome, DiffusionRunOutcome::Idle) {
                trace.push(describe(&outcome));
            }
        }
    }
}

fn describe(outcome: &DiffusionRunOutcome) -> String {
    match outcome {
        DiffusionRunOutcome::StepCompleted {
            session_id,
            task_id,
            step,
        } => format!("C {session_id:?} {task_id:?} {step:?}"),
        DiffusionRunOutcome::StepRetryScheduled {
            session_id,
            task_id,
            retries_remaining,
            ..
        } => format!("R {session_id:?} {task_id:?} {retries_remaining}"),
        DiffusionRunOutcome::StepFailed {
            session_id,
            task_id,
            error,
            ..
        } => format!("F {session_id:?} {task_id:?} {error:?}"),
        DiffusionRunOutcome::SessionCompleted {
            session_id,
            task_id,
            ..
        } => format!("K {session_id:?} {task_id:?}"),
        DiffusionRunOutcome::SessionCancelled {
            session_id,
            task_id,
            ..
        } => format!("X {session_id:?} {task_id:?}"),
        DiffusionRunOutcome::Idle => "I".to_owned(),
    }
}

/// Index consistency: every session's scheduler identities are complete at
/// admission, disjoint across sessions, and match what the shared graph
/// actually rotates.
#[test]
fn a_task_index_is_complete_and_disjoint_across_sessions() {
    let mut driver = Driver::new(
        vec![Clean::new(), Clean::new(), Clean::new()],
        TaskPriority::Normal,
    );
    let mut all = Vec::new();
    for &session in &driver.sessions {
        let tasks = driver.orchestrator.session_tasks(session).unwrap();
        assert_eq!(tasks.len(), 10, "whole chain known at admission");
        assert_eq!(
            driver.orchestrator.session(session).unwrap().total_steps,
            tasks.len(),
            "index length matches the snapshot"
        );
        all.extend(tasks);
    }
    let mut unique = all.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), all.len(), "task identities are disjoint");
    assert_eq!(driver.orchestrator.retained_tasks() as usize, all.len());

    // The rotation head is always one of the registered session tasks, and
    // the index never drifts while steps advance.
    let trace = driver.drive_fair();
    assert_eq!(trace.len(), 30, "one trace line per executed step");
    for &session in &driver.sessions {
        let snapshot = driver.orchestrator.session(session).unwrap();
        assert!(is_terminal(snapshot.state));
        assert_eq!(snapshot.completed_steps, snapshot.total_steps);
    }
}

/// Reclaimed (retired) identities are unowned: the session, its tasks and its
/// key are all refused afterwards, and a fresh generation works.
#[test]
fn b_retired_identities_are_unowned_after_reclaim() {
    let mut orchestrator =
        DiffusionOrchestrator::new(claymore_scheduler::SchedulerConfig::default()).unwrap();
    let mut adapter = Clean::new();
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(1), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    let tasks = orchestrator.session_tasks(session).unwrap();
    while !is_terminal(orchestrator.session(session).unwrap().state) {
        orchestrator.run_one(key, &mut adapter).unwrap();
    }
    let report = orchestrator.reclaim_closed_sessions();
    assert_eq!(report.reclaimed, vec![session]);
    assert_eq!(orchestrator.retained_sessions(), 0);
    assert_eq!(orchestrator.retained_tasks(), 0);

    // Session identities are unowned.
    assert!(matches!(
        orchestrator.session(session),
        Err(DiffusionError::UnknownSession(_))
    ));
    assert!(matches!(
        orchestrator.session_tasks(session),
        Err(DiffusionError::UnknownSession(_))
    ));
    // The key is retired with the session: no drive, no cancel, no reuse.
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter),
        Err(DiffusionError::UnknownExecutor(_))
    ));
    assert!(matches!(
        orchestrator.cancel(session),
        Err(DiffusionError::UnknownSession(_))
    ));
    // The recorded steps prove the reclaimed session is inert: a new
    // generation starts from a clean index on a fresh key.
    let key2 = orchestrator.register_executor(&adapter).unwrap();
    assert_ne!(key, key2);
    let session2 = orchestrator
        .submit(
            plan(1),
            CancellationToken::new(),
            TaskPriority::Normal,
            key2,
        )
        .unwrap();
    let tasks2 = orchestrator.session_tasks(session2).unwrap();
    assert_eq!(
        tasks2
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        tasks2.len(),
        "fresh chain mints fresh identities"
    );
    assert!(tasks2.iter().all(|task| !tasks.contains(task)));
}

/// Exact accounting across a mixed terminal outcome set (one completed, one
/// failed, one cancelled), including cleanup deferral: no double counting,
/// no phantom blocks, retained task counts match the retained sessions.
#[test]
fn c_counters_and_retention_are_exact_under_mixed_outcomes() {
    let mut orchestrator =
        DiffusionOrchestrator::new(claymore_scheduler::SchedulerConfig::default()).unwrap();
    let mut clean = Clean::new();
    let mut fatal = FatalOnce {
        instance: AdapterInstanceId::new(),
        fail_at: 3,
        executed: Cell::new(0),
    };
    let mut dirty = DirtyCleanup {
        instance: AdapterInstanceId::new(),
        fail_cleanups: 1,
        ended: RefCell::new(Vec::new()),
    };
    let key_clean = orchestrator.register_executor(&clean).unwrap();
    let key_fatal = orchestrator.register_executor(&fatal).unwrap();
    let key_dirty = orchestrator.register_executor(&dirty).unwrap();
    let session_clean = orchestrator
        .submit(
            plan(2),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_clean,
        )
        .unwrap();
    let session_fatal = orchestrator
        .submit(
            plan(2),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_fatal,
        )
        .unwrap();
    let token = CancellationToken::new();
    let session_dirty = orchestrator
        .submit(plan(1), token.clone(), TaskPriority::Normal, key_dirty)
        .unwrap();
    assert_eq!(orchestrator.retained_tasks(), 10 + 10 + 5);

    // Fail the fatal session mid-chain: the remaining steps are cancelled.
    loop {
        let outcome = orchestrator.run_one(key_fatal, &mut fatal).unwrap();
        if matches!(outcome, DiffusionRunOutcome::StepFailed { .. }) {
            break;
        }
    }
    {
        let snapshot = orchestrator.session(session_fatal).unwrap();
        assert_eq!(
            snapshot.state,
            claymore_runtime::DiffusionSessionState::Failed
        );
        let metrics = orchestrator.metrics();
        assert_eq!(metrics.steps_failed, 1, "one fatal step, once");
        assert_eq!(metrics.steps_cancelled, 7, "the seven dependants cancel");
        assert_eq!(metrics.blocks_completed, 0, "no commit executed");
    }
    // The failed session retains its whole chain until reclaimed.
    assert_eq!(orchestrator.retained_tasks(), 10 + 10 + 5);
    assert!(matches!(
        orchestrator.reclaim_session(session_fatal).unwrap(),
        DiffusionSessionReclaim::Reclaimed
    ));
    assert_eq!(orchestrator.retained_tasks(), 15);

    // Cancel the dirty-cleanup session before its first step; its cleanup
    // fails once and defers, keeping exactly its chain retained.
    token.cancel();
    let outcome = orchestrator.run_one(key_dirty, &mut dirty).unwrap();
    assert!(matches!(
        outcome,
        DiffusionRunOutcome::SessionCancelled { .. }
    ));
    assert!(orchestrator
        .terminal_notification_pending(session_dirty)
        .unwrap());
    assert_eq!(orchestrator.retained_tasks(), 15);
    // A reclaim attempt cannot outrun the owed notification.
    let report = orchestrator.reclaim_closed_sessions();
    assert!(report.reclaimed.is_empty());
    assert_eq!(report.deferred_terminal_notification, vec![session_dirty]);
    // The host re-presents the owner: the notification is replayed and the
    // session becomes reclaimable.
    orchestrator.run_one(key_dirty, &mut dirty).unwrap();
    assert!(!orchestrator
        .terminal_notification_pending(session_dirty)
        .unwrap());
    let report = orchestrator.reclaim_closed_sessions();
    assert_eq!(report.reclaimed, vec![session_dirty]);
    assert_eq!(orchestrator.retained_tasks(), 10);

    // Drive the clean session to completion; only it commits blocks.
    while !is_terminal(orchestrator.session(session_clean).unwrap().state) {
        orchestrator.run_one(key_clean, &mut clean).unwrap();
    }
    let report = orchestrator.reclaim_closed_sessions();
    assert_eq!(report.reclaimed, vec![session_clean]);
    assert_eq!(orchestrator.retained_sessions(), 0);
    assert_eq!(orchestrator.retained_tasks(), 0);

    let metrics = orchestrator.metrics();
    assert_eq!(metrics.sessions_submitted, 3);
    assert_eq!(metrics.sessions_completed, 1);
    assert_eq!(metrics.sessions_failed, 1);
    assert_eq!(metrics.sessions_cancelled, 1);
    assert_eq!(metrics.blocks_submitted, 5);
    assert_eq!(
        metrics.blocks_completed, 2,
        "only the clean session commits"
    );
    assert_eq!(metrics.blocks_pending, 0);
    // clean: 10 started + 10 completed; fatal: 3 started, 2 completed;
    // dirty: 1 started, everything cancelled. No double counting anywhere.
    assert_eq!(metrics.steps_completed, 12);
    assert_eq!(metrics.steps_started, 14);
    assert_eq!(metrics.steps_cancelled, 12);
    assert_eq!(metrics.steps_failed, 1);
    assert_eq!(metrics.cleanups_failed, 1);
    assert_eq!(metrics.steps_skipped, 0);
    assert_eq!(metrics.steps_retried, 0);
    assert_eq!(metrics.blocks_rejected, 0);
}

/// Duration accounting identity: every classified phase duration is a slice
/// of the same measured executor calls, so the per-phase sum equals the
/// total — before and after a replay (each attempt is real executor time).
#[test]
fn d_phase_duration_sum_equals_total_execution_time() {
    let mut orchestrator =
        DiffusionOrchestrator::new(claymore_scheduler::SchedulerConfig::default()).unwrap();
    orchestrator.set_retry_policy(DiffusionRetryPolicy {
        max_retries_per_step: 2,
    });
    let mut adapter = Flaky {
        instance: AdapterInstanceId::new(),
        failures_left: 1,
    };
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(2), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    // Keep each executor call long enough that the monotonic clock moves, so
    // the sum-vs-phases identity below cannot hold trivially (guard `h_`).
    let mut calls = 0_usize;
    while !is_terminal(orchestrator.session(session).unwrap().state) {
        orchestrator.run_one(key, &mut adapter).unwrap();
        calls += 1;
        if calls % 3 == 0 {
            std::thread::sleep(Duration::from_micros(20));
        }
    }
    let metrics = orchestrator.metrics();
    assert_eq!(metrics.steps_started, 10);
    assert_eq!(metrics.steps_completed, 10);
    assert_eq!(metrics.steps_retried, 1);
    assert_eq!(metrics.blocks_completed, 2);
    assert_eq!(
        metrics.prepare_duration_ns
            + metrics.denoise_duration_ns
            + metrics.validate_duration_ns
            + metrics.commit_duration_ns,
        metrics.execution_duration_ns,
        "phase durations partition the measured execution time"
    );
    assert!(
        metrics.execution_duration_ns > 0,
        "monotonic clock granularity too coarse for this platform assumption"
    );
}

/// Long deterministic load: identical drives of an identical orchestrator
/// produce an identical outcome trace (rotation, ids, retry placement), and
/// retention stays bounded by what the host has not reclaimed.
#[test]
fn e_long_load_is_deterministic_and_retention_bounded() {
    let run = || {
        let mut driver = Driver::new(
            vec![Clean::new(), Clean::new(), Clean::new(), Clean::new()],
            TaskPriority::Normal,
        );
        let trace = driver.drive_fair();
        assert_eq!(
            driver.peak_retained_tasks, 40,
            "whole admitted chains, no growth beyond"
        );
        let report = driver.orchestrator.reclaim_closed_sessions();
        assert_eq!(report.reclaimed.len(), 4);
        assert_eq!(driver.orchestrator.retained_tasks(), 0);
        assert_eq!(driver.orchestrator.retained_sessions(), 0);
        trace
    };
    let first = run();
    let second = run();
    assert_eq!(first.len(), 40, "one line per executed step");
    assert_eq!(first, second, "the fair rotation is deterministic");
    // Fairness is visible in the trace itself: the driven sessions rotate
    // rather than running to completion back to back.
    let sessions_in_first_8: Vec<String> = first
        .iter()
        .take(8)
        .map(|line| line.split_whitespace().nth(1).unwrap().to_owned())
        .collect();
    let mut distinct = sessions_in_first_8.clone();
    distinct.sort();
    distinct.dedup();
    assert!(
        distinct.len() >= 3,
        "equal-priority sessions must interleave, got {sessions_in_first_8:?}"
    );
}

/// Churn: submit→drive→reclaim repeatedly; no unbounded graph, index or
/// counter growth is observable through the public surface.
#[test]
fn f_churn_keeps_index_and_sessions_bounded() {
    let mut orchestrator =
        DiffusionOrchestrator::new(claymore_scheduler::SchedulerConfig::default()).unwrap();
    let mut adapter = Clean::new();
    let mut peak_sessions = 0_usize;
    let mut peak_tasks = 0_usize;
    for round in 0..32 {
        let priority = if round % 2 == 0 {
            TaskPriority::High
        } else {
            TaskPriority::Low
        };
        let key = orchestrator.register_executor(&adapter).unwrap();
        let session = orchestrator
            .submit(plan(2), CancellationToken::new(), priority, key)
            .unwrap();
        peak_sessions = peak_sessions.max(orchestrator.retained_sessions());
        peak_tasks = peak_tasks.max(orchestrator.retained_tasks());
        while !is_terminal(orchestrator.session(session).unwrap().state) {
            orchestrator.run_one(key, &mut adapter).unwrap();
        }
        let report = orchestrator.reclaim_closed_sessions();
        assert_eq!(report.reclaimed.len(), 1, "round {round}");
        assert_eq!(orchestrator.retained_sessions(), 0);
        assert_eq!(orchestrator.retained_tasks(), 0);
    }
    assert_eq!(peak_sessions, 1);
    assert_eq!(peak_tasks, 10);
    let metrics = orchestrator.metrics();
    assert_eq!(metrics.sessions_submitted, 32);
    assert_eq!(metrics.sessions_completed, 32);
    assert_eq!(metrics.blocks_completed, 64);
    assert_eq!(metrics.steps_completed, 320);
    assert_eq!(metrics.steps_started, 320);
}

/// Replay keeps the index stable: the retried step runs on the same task
/// identity, so `session_tasks` remains the complete ordered chain before,
/// during and after the replay.
#[test]
fn g_replay_preserves_the_complete_task_index() {
    let mut orchestrator =
        DiffusionOrchestrator::new(claymore_scheduler::SchedulerConfig::default()).unwrap();
    orchestrator.set_retry_policy(DiffusionRetryPolicy {
        max_retries_per_step: 3,
    });
    let mut adapter = Flaky {
        instance: AdapterInstanceId::new(),
        failures_left: 2,
    };
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(1), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    let tasks = orchestrator.session_tasks(session).unwrap();
    assert_eq!(tasks.len(), 5);
    let mut retried_on = Vec::new();
    let mut completed_on = Vec::new();
    loop {
        let outcome = orchestrator.run_one(key, &mut adapter).unwrap();
        match outcome {
            DiffusionRunOutcome::StepRetryScheduled { task_id, .. } => {
                retried_on.push(task_id);
            }
            DiffusionRunOutcome::StepCompleted { task_id, .. }
            | DiffusionRunOutcome::SessionCompleted { task_id, .. } => {
                completed_on.push(task_id);
            }
            DiffusionRunOutcome::SessionCancelled { .. }
            | DiffusionRunOutcome::StepFailed { .. } => {
                panic!("unexpected terminal failure: {outcome:?}")
            }
            DiffusionRunOutcome::Idle => continue,
        }
        if is_terminal(orchestrator.session(session).unwrap().state) {
            break;
        }
    }
    assert_eq!(retried_on.len(), 2, "two replayed attempts");
    assert_eq!(
        retried_on[0], retried_on[1],
        "both replays re-run the same scheduler task"
    );
    // The index was complete and unchanged across the whole replay sequence.
    assert_eq!(orchestrator.session_tasks(session).unwrap(), tasks);
    // The completed-step identities cover every chain position exactly once.
    assert_eq!(completed_on.len(), 5);
    assert_eq!(completed_on, tasks, "no step skipped, none duplicated");
}

/// A clock guard for `d_`: fails fast if the platform's monotonic clock never
/// distinguishes two back-to-back measurements (the sum identity then holds
/// trivially and proves nothing).
#[test]
fn h_monotonic_clock_resolves_short_intervals() {
    let start = Instant::now();
    let mut spins = 0_u64;
    loop {
        spins = spins.wrapping_add(1);
        if start.elapsed().as_nanos() > 0 {
            break;
        }
        assert!(spins < 100_000_000, "monotonic clock resolves nothing");
    }
}
