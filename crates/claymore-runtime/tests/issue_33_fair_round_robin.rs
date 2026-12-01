//! Issue #33 — fair round-robin scheduling across diffusion sessions.
//!
//! RED phase (2026-12-01): on `main` (edabc2d) the whole plan of every session
//! is pre-admitted as one chain, and the scheduler orders the Compute ready
//! queue by (priority, submission sequence). A chained successor therefore
//! keeps the sequence of its admission moment and stays ahead of every later
//! session's steps forever: at equal priority the ready queue never rotates and
//! no cross-session driver can interleave sessions. The documented contract
//! said so explicitly (« À priorité égale, les sessions sont FIFO par admission
//! … il n'y a pas d'entrelacement ni de garantie d'équité dans M9 »).
//!
//! The red proof for the new observability API is the compile failure captured
//! in `docs/audits/logs/issue-33-red-2026-12-01.txt` (missing
//! `DiffusionOrchestrator::ready_steps`); the behavioral red it pins — a
//! chained successor ahead of a later session's step in the ready order — is
//! exactly what the sequence argument above establishes on `main`.
//!
//! Green contract: after a step is effectively completed, the driving session's
//! successor takes the tail of the ready queue, so equal-priority sessions
//! alternate; priority ordering is untouched; terminated/failed/cancelled
//! sessions leave the rotation cleanly; the rotation stays deterministic.

use std::{cell::RefCell, rc::Rc};

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionError, DiffusionExecutor,
    DiffusionExecutorKey, DiffusionOrchestrator, DiffusionPlan, DiffusionRunOutcome, DiffusionStep,
    DiffusionStepError, DiffusionStepOutcome, DiffusionTaskId,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

/// A plan with exactly `steps` nominal steps for one block: prepare,
/// (steps−3) denoise iterations, validate, commit. Minimum 4.
fn plan(steps: u32) -> DiffusionPlan {
    assert!(
        steps >= 4,
        "minimum plan is prepare/denoise/validate/commit"
    );
    let mut steps_v = vec![DiffusionStep::PrepareBlock { block: BlockId(0) }];
    for iteration in 0..steps - 3 {
        steps_v.push(DiffusionStep::Denoise {
            block: BlockId(0),
            iteration,
        });
    }
    steps_v.push(DiffusionStep::ValidateBlock { block: BlockId(0) });
    steps_v.push(DiffusionStep::CommitBlock { block: BlockId(0) });
    DiffusionPlan::new(steps_v).expect("synthetic plan is valid")
}

/// Records `(session index, plan index)` per executed step so cross-session
/// interleaving is directly observable.
#[derive(Clone)]
struct TaggedRecorder {
    instance: AdapterInstanceId,
    calls: Rc<RefCell<Vec<(usize, usize)>>>,
    session: usize,
}

impl TaggedRecorder {
    fn new(session: usize) -> Self {
        Self {
            instance: AdapterInstanceId::new(),
            calls: Rc::new(RefCell::new(Vec::new())),
            session,
        }
    }
}

impl DiffusionExecutor for TaggedRecorder {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        let index = self
            .calls
            .borrow()
            .iter()
            .filter(|(s, _)| *s == self.session)
            .count();
        self.calls.borrow_mut().push((self.session, index));
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

struct SessionFixture {
    key: DiffusionExecutorKey,
    session: claymore_runtime::DiffusionSessionId,
    tasks: Vec<DiffusionTaskId>,
    adapter: TaggedRecorder,
}

fn submit_session(
    orchestrator: &mut DiffusionOrchestrator,
    session_index: usize,
    steps: u32,
    priority: TaskPriority,
) -> SessionFixture {
    let adapter = TaggedRecorder::new(session_index);
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(steps), CancellationToken::new(), priority, key)
        .unwrap();
    let tasks = orchestrator.session_tasks(session).unwrap();
    assert_eq!(tasks.len(), steps as usize);
    SessionFixture {
        key,
        session,
        tasks,
        adapter,
    }
}

/// One step of whichever session owns the ready head, exactly as a fair host
/// would drive the rotation.
fn drive_ready_head(
    orchestrator: &mut DiffusionOrchestrator,
    fixtures: &mut [SessionFixture],
) -> DiffusionRunOutcome {
    let head = *orchestrator
        .ready_steps()
        .first()
        .expect("the rotation is not empty while sessions are live");
    let index = fixtures
        .iter()
        .position(|fixture| fixture.tasks.contains(&head))
        .expect("head belongs to a fixture");
    orchestrator
        .run_one(fixtures[index].key, &mut fixtures[index].adapter)
        .unwrap()
}

fn all_calls(fixtures: &[SessionFixture]) -> Vec<(usize, usize)> {
    // Chronological merge is not preserved per-adapter, so compare the
    // concatenated per-session timelines instead: `calls` is already in each
    // session's own execution order.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for fixture in fixtures {
        merged.extend(fixture.adapter.calls.borrow().iter().copied());
    }
    merged
}

/// A — two equal-priority sessions alternate their ready steps: after each
/// effectively completed step, the *other* session's ready step precedes the
/// driving session's successor. This is the exact behavior `main` gets wrong.
#[test]
fn a_two_equal_priority_sessions_alternate_in_ready_order() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut fixtures = vec![
        submit_session(&mut orchestrator, 0, 4, TaskPriority::Normal),
        submit_session(&mut orchestrator, 1, 4, TaskPriority::Normal),
    ];

    let initial: Vec<DiffusionTaskId> = orchestrator.ready_steps();
    assert_eq!(
        initial,
        vec![fixtures[0].tasks[0], fixtures[1].tasks[0]],
        "both first steps are ready in admission order"
    );

    // Drive session 0's first step: its successor must land BEHIND session 1's
    // ready step — the fairness rotation.
    assert!(matches!(
        drive_ready_head(&mut orchestrator, &mut fixtures),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    assert_eq!(
        orchestrator.ready_steps(),
        vec![fixtures[1].tasks[0], fixtures[0].tasks[1]],
        "after a completed step the other session's ready step comes first"
    );

    let mut completed = 0;
    loop {
        match drive_ready_head(&mut orchestrator, &mut fixtures) {
            DiffusionRunOutcome::SessionCompleted { .. } => completed += 1,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome in rotation: {other:?}"),
        }
        if completed == 2 {
            break;
        }
    }

    // Each adapter saw its own session's steps in plan order (binding intact).
    for fixture in &fixtures {
        let calls = fixture.adapter.calls.borrow();
        let expected: Vec<(usize, usize)> = (0..4).map(|i| (fixture.adapter.session, i)).collect();
        assert_eq!(*calls, expected);
    }
    assert!(orchestrator.ready_steps().is_empty());
}

/// A — three equal-priority sessions progress without starvation: driving the
/// ready head never lets one session run more than one step ahead of the
/// least-progressed live session, and all three complete.
#[test]
fn a_three_equal_priority_sessions_progress_without_starvation() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let steps = 6;
    let mut fixtures = (0..3)
        .map(|index| submit_session(&mut orchestrator, index, steps, TaskPriority::Normal))
        .collect::<Vec<_>>();

    let mut finished = 0;
    let mut guard = 0;
    while finished < 3 {
        guard += 1;
        assert!(guard < 3 * steps as usize + 3, "rotation did not terminate");
        match drive_ready_head(&mut orchestrator, &mut fixtures) {
            DiffusionRunOutcome::SessionCompleted { .. } => finished += 1,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
        // No live session may lead another live session by more than one step.
        let mut lead_min = u64::MAX;
        let mut lead_max = 0_u64;
        for fixture in fixtures.iter() {
            let done = fixture.adapter.calls.borrow().len() as u64;
            if done < steps as u64 {
                lead_min = lead_min.min(done);
                lead_max = lead_max.max(done);
            }
        }
        if lead_min != u64::MAX {
            assert!(
                lead_max - lead_min <= 1,
                "starved rotation: progress spread {:?} (calls {:?})",
                lead_max - lead_min,
                fixtures
                    .iter()
                    .map(|f| f.adapter.calls.borrow().len())
                    .collect::<Vec<_>>()
            );
        }
    }
    let total: usize = all_calls(&fixtures).len();
    assert_eq!(total, 3 * steps as usize);
    assert!(orchestrator.ready_steps().is_empty());
}

/// B — priority rules survive the rotation: a higher-priority session's ready
/// steps keep precedence over equal-or-lower-priority sessions, including over
/// a bumped successor that was enqueued earlier.
#[test]
fn b_higher_priority_session_keeps_precedence_across_rotation() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut low = submit_session(&mut orchestrator, 0, 4, TaskPriority::Low);
    let mut high = submit_session(&mut orchestrator, 1, 4, TaskPriority::High);

    assert_eq!(
        orchestrator.ready_steps(),
        vec![high.tasks[0], low.tasks[0]],
        "the later High session leads the earlier Low one"
    );

    // Run the High first step: its bumped successor stays ahead of the Low
    // step because priority outranks the requeued FIFO position.
    orchestrator.run_one(high.key, &mut high.adapter).unwrap();
    assert_eq!(
        orchestrator.ready_steps(),
        vec![high.tasks[1], low.tasks[0]],
        "requeue must not reorder across priorities"
    );

    // Run the Low first step: its bumped successor still stays behind every
    // ready High step.
    orchestrator.run_one(low.key, &mut low.adapter).unwrap();
    assert_eq!(
        orchestrator.ready_steps(),
        vec![high.tasks[1], low.tasks[1]]
    );
}

/// C — a failed session leaves the rotation and never blocks the others.
#[test]
fn c_a_failed_session_leaves_the_rotation_and_others_progress() {
    struct FailFirst(TaggedRecorder);
    impl DiffusionExecutor for FailFirst {
        fn execute_step(
            &mut self,
            step: DiffusionStep,
        ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
            if matches!(step, DiffusionStep::PrepareBlock { .. }) {
                return Err(DiffusionStepError::Fatal(
                    "injected first-step failure".to_owned(),
                ));
            }
            self.0.execute_step(step)
        }
        fn adapter_instance_id(&self) -> AdapterInstanceId {
            self.0.adapter_instance_id()
        }
    }

    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut failing_adapter = FailFirst(TaggedRecorder::new(0));
    let failing_key = orchestrator.register_executor(&failing_adapter).unwrap();
    let failing_session = orchestrator
        .submit(
            plan(4),
            CancellationToken::new(),
            TaskPriority::Normal,
            failing_key,
        )
        .unwrap();
    let _failing_tasks = orchestrator.session_tasks(failing_session).unwrap();
    let mut other = submit_session(&mut orchestrator, 1, 4, TaskPriority::Normal);

    assert!(matches!(
        orchestrator
            .run_one(failing_key, &mut failing_adapter)
            .unwrap(),
        DiffusionRunOutcome::StepFailed { .. }
    ));
    assert_eq!(
        orchestrator.ready_steps(),
        vec![other.tasks[0]],
        "the failed session's remaining steps left the rotation"
    );

    while !matches!(
        orchestrator.run_one(other.key, &mut other.adapter).unwrap(),
        DiffusionRunOutcome::SessionCompleted { .. }
    ) {}
    assert_eq!(other.adapter.calls.borrow().len(), 4);
    assert!(orchestrator.ready_steps().is_empty());
}

/// C — cancelling one session must not corrupt the rotation of the others:
/// the cancelled session's steps leave the ready queue, and the rotation of
/// the remaining sessions keeps alternating fairly until completion.
#[test]
fn c_cancelling_a_session_keeps_the_rotation_valid() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut a = submit_session(&mut orchestrator, 0, 4, TaskPriority::Normal);
    let b = submit_session(&mut orchestrator, 1, 4, TaskPriority::Normal);
    let c = submit_session(&mut orchestrator, 2, 4, TaskPriority::Normal);

    // A runs one step, then B is cancelled mid-rotation.
    assert!(matches!(
        orchestrator.run_one(a.key, &mut a.adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    orchestrator.cancel(b.session).unwrap();

    let remaining = orchestrator.ready_steps();
    assert!(
        !remaining.contains(&b.tasks[0]),
        "the cancelled session must leave the rotation: {remaining:?}"
    );
    // Session A's successor was requeued behind C's still-ready first step.
    assert_eq!(remaining, vec![c.tasks[0], a.tasks[1]]);

    // The remaining two sessions still alternate and complete.
    let mut fixtures = vec![a, c];
    let mut finished = 0;
    let mut guard = 0;
    while finished < 2 {
        guard += 1;
        assert!(guard < 12, "rotation stalled after a cancellation");
        match drive_ready_head(&mut orchestrator, &mut fixtures) {
            DiffusionRunOutcome::SessionCompleted { .. } => finished += 1,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
    assert!(orchestrator.ready_steps().is_empty());
}

/// D — a session the host never drives does not block the others: its steps
/// stay Ready in the rotation and the driven sessions complete normally.
#[test]
fn d_an_undriven_session_does_not_block_the_others() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut driven = submit_session(&mut orchestrator, 0, 4, TaskPriority::Normal);
    let mut idle = submit_session(&mut orchestrator, 1, 4, TaskPriority::Normal);

    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 10);
        match orchestrator
            .run_one(driven.key, &mut driven.adapter)
            .unwrap()
        {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
        // The idle session's first step is still ready and never consumed.
        assert!(orchestrator.ready_steps().contains(&idle.tasks[0]));
    }
    assert!(idle.adapter.calls.borrow().is_empty());

    // And it still runs afterwards.
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 10);
        match orchestrator.run_one(idle.key, &mut idle.adapter).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
}

/// E — adapters stay strictly bound to their own sessions across an
/// interleaved rotation: driving session B's ready head with A's adapter is
/// a typed refusal with no side effect on the rotation.
#[test]
fn e_adapters_remain_bound_under_interleaved_progression() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut a = submit_session(&mut orchestrator, 0, 4, TaskPriority::Normal);
    let mut b = submit_session(&mut orchestrator, 1, 4, TaskPriority::Normal);

    // A runs one step.
    assert!(matches!(
        orchestrator.run_one(a.key, &mut a.adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    // B's head is now first; trying to run it through A's adapter is refused.
    assert_eq!(orchestrator.ready_steps()[0], b.tasks[0]);
    assert_eq!(
        orchestrator.run_one(b.key, &mut a.adapter),
        Err(DiffusionError::AdapterBindingMismatch { executor: b.key })
    );
    // No side effect: B's step is untouched and A's adapter gained nothing.
    assert_eq!(orchestrator.ready_steps()[0], b.tasks[0]);
    assert_eq!(a.adapter.calls.borrow().len(), 1);
    // The correct pairing still advances B.
    assert!(matches!(
        orchestrator.run_one(b.key, &mut b.adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    assert_eq!(b.adapter.calls.borrow().len(), 1);
}

/// F — determinism: for an identical submission and drive sequence, two fresh
/// orchestrators produce the identical outcome sequence.
#[test]
fn f_identical_drive_sequence_is_deterministic() {
    fn run_once() -> Vec<DiffusionRunOutcome> {
        let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
        let mut fixtures = (0..3)
            .map(|index| submit_session(&mut orchestrator, index, 4, TaskPriority::Normal))
            .collect::<Vec<_>>();
        let mut outcomes = Vec::new();
        let mut finished = 0;
        while finished < 3 {
            let outcome = drive_ready_head(&mut orchestrator, &mut fixtures);
            if matches!(outcome, DiffusionRunOutcome::SessionCompleted { .. }) {
                finished += 1;
            }
            outcomes.push(outcome);
        }
        outcomes
    }
    let first = run_once();
    let second = run_once();
    assert_eq!(first, second);
    assert_eq!(first.len(), 12);
    // The session ids in the outcomes must follow the same owner rotation.
    let owners: Vec<DiffusionSessionIdAlias> = first
        .iter()
        .map(|outcome| match outcome {
            DiffusionRunOutcome::StepCompleted { session_id, .. }
            | DiffusionRunOutcome::SessionCompleted { session_id, .. } => *session_id,
            other => panic!("unexpected outcome: {other:?}"),
        })
        .collect();
    assert_eq!(&owners[..3], &owners[3..6]);
}

type DiffusionSessionIdAlias = claymore_runtime::DiffusionSessionId;
