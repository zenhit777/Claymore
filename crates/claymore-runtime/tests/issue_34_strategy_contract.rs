//! Issue #34 — model strategy hooks: typed step errors, block rejection,
//! retry and progression limits.
//!
//! RED phase (2026-12-01): on `main` (21659b7 for this branch, main content
//! edabc2d) every adapter failure is an unclassified `String`: the orchestrator
//! cannot distinguish a transient, replay-safe failure from a corrupt-block
//! rejection or a hard fault, there is no block-rejection outcome, no retry
//! or progression policy, and `StepFailed` carries only a string. The red
//! proof is the compile failure captured in
//! `docs/audits/logs/issue-34-red-2026-12-01.txt` (missing
//! `DiffusionStepError`, `DiffusionRetryPolicy`,
//! `DiffusionRunOutcome::StepRetryScheduled`, `steps_retried`,
//! `blocks_rejected`).
//!
//! Green contract pinned here:
//! * prepare → denoise → validate → commit stays the explicit phase
//!   separation; a phase-aware adapter observes exactly that order;
//! * errors are typed: `Retryable` (no lasting effect, replay-eligible),
//!   `BlockRejected` (ValidateBlock only, block must never commit), `Fatal`
//!   (session fails immediately);
//! * replays happen under a configurable per-step budget (`RetryPolicy`),
//!   on the same scheduler task, at most one attempt per `run_one`;
//! * `CommitBlock` is never replayed — the non-idempotent boundary;
//! * exhaustion of the budget fails the session deterministically;
//! * cancellation is still observed only at step boundaries, including
//!   between retries.

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionExecutor, DiffusionExecutorKey,
    DiffusionOrchestrator, DiffusionPlan, DiffusionRetryPolicy, DiffusionRunOutcome,
    DiffusionSessionId, DiffusionSessionState, DiffusionStep, DiffusionStepError,
    DiffusionStepOutcome,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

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
    ])
    .unwrap()
}

fn orchestrator_with(policy: DiffusionRetryPolicy) -> DiffusionOrchestrator {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    orchestrator.set_retry_policy(policy);
    orchestrator
}

struct Setup<E> {
    orchestrator: DiffusionOrchestrator,
    key: DiffusionExecutorKey,
    session: DiffusionSessionId,
    adapter: E,
}

fn setup<E: DiffusionExecutor>(mut orchestrator: DiffusionOrchestrator, adapter: E) -> Setup<E> {
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(), CancellationToken::new(), TaskPriority::Normal, key)
        .unwrap();
    Setup {
        orchestrator,
        key,
        session,
        adapter,
    }
}

/// A — explicit phase separation: a phase-aware adapter observes exactly
/// prepare → denoise → denoise → validate → commit, and every phase may rely
/// on the previous one having completed (state machine validated per step).
#[derive(Default)]
struct PhaseMachine {
    instance: AdapterInstanceId,
    phases: Vec<&'static str>,
    prepared: bool,
    denoised: u32,
    validated: bool,
    committed: bool,
}

impl DiffusionExecutor for PhaseMachine {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        match step {
            DiffusionStep::PrepareBlock { .. } => {
                assert!(!self.prepared, "prepare ran twice for one block");
                self.prepared = true;
                self.phases.push("prepare");
            }
            DiffusionStep::Denoise { iteration, .. } => {
                assert!(self.prepared, "denoise before prepare");
                assert_eq!(self.denoised, iteration, "denoise iterations ordered");
                self.denoised += 1;
                self.phases.push("denoise");
            }
            DiffusionStep::ValidateBlock { .. } => {
                assert!(self.prepared, "validate before prepare");
                assert_eq!(self.denoised, 2, "validate before all denoises");
                self.validated = true;
                self.phases.push("validate");
            }
            DiffusionStep::CommitBlock { .. } => {
                assert!(self.validated, "commit before validate");
                self.committed = true;
                self.phases.push("commit");
            }
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

#[test]
fn a_prepare_validate_commit_phases_are_explicitly_ordered_and_success_is_typed() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy::default()),
        PhaseMachine::default(),
    );
    loop {
        match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
    assert_eq!(
        s.adapter.phases,
        ["prepare", "denoise", "denoise", "validate", "commit"]
    );
    assert!(s.adapter.committed);
    assert_eq!(s.orchestrator.metrics().blocks_completed, 1);
    assert_eq!(
        s.orchestrator.session(s.session).unwrap().state,
        DiffusionSessionState::Completed
    );
}

/// B — rejection at validation: the block never commits, never counts, the
/// commit step is never even attempted, and the error is the typed rejection.
#[derive(Default)]
struct RejectOnValidate {
    instance: AdapterInstanceId,
    steps: Vec<DiffusionStep>,
}

impl DiffusionExecutor for RejectOnValidate {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.steps.push(step);
        if matches!(step, DiffusionStep::ValidateBlock { .. }) {
            return Err(DiffusionStepError::BlockRejected {
                block: BlockId(0),
                reason: "NaN energy".to_owned(),
            });
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

#[test]
fn b_block_rejected_at_validation_never_commits_or_counts() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy::default()),
        RejectOnValidate::default(),
    );
    // prepare, denoise, denoise succeed; the 4th step (validate) rejects.
    for _ in 0..3 {
        s.orchestrator.run_one(s.key, &mut s.adapter).unwrap();
    }
    let outcome = s.orchestrator.run_one(s.key, &mut s.adapter).unwrap();
    let error = match outcome {
        DiffusionRunOutcome::StepFailed { error, .. } => error,
        other => panic!("expected StepFailed, got {other:?}"),
    };
    assert_eq!(
        error,
        DiffusionStepError::BlockRejected {
            block: BlockId(0),
            reason: "NaN energy".to_owned()
        }
    );
    // The commit step was never attempted on the adapter.
    assert!(!s
        .adapter
        .steps
        .iter()
        .any(|step| matches!(step, DiffusionStep::CommitBlock { .. })));
    let snapshot = s.orchestrator.session(s.session).unwrap();
    assert_eq!(snapshot.state, DiffusionSessionState::Failed);
    let metrics = s.orchestrator.metrics();
    assert_eq!(
        metrics.blocks_completed, 0,
        "a rejected block never commits"
    );
    assert_eq!(metrics.blocks_rejected, 1);
    assert_eq!(metrics.blocks_pending, 0);
    assert_eq!(metrics.steps_failed, 1);
    // The cancelled commit step is accounted exactly once.
    assert_eq!(metrics.steps_cancelled, 1);
}

/// C — a retryable failure followed by a successful replay on the same task.
#[derive(Default)]
struct FlakyOnce {
    instance: AdapterInstanceId,
    attempts: usize,
    ended: Vec<DiffusionSessionState>,
}

impl DiffusionExecutor for FlakyOnce {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.attempts += 1;
        if self.attempts == 2 {
            return Err(DiffusionStepError::Retryable {
                message: "transient backend hiccup".to_owned(),
            });
        }
        if matches!(step, DiffusionStep::CommitBlock { .. }) {
            // The retry path must not create a second commit.
            // (attempts: prepare=1, denoise=2 failed, denoise replay=3,
            // denoise, validate, commit → commit is attempt 6.)
            assert_eq!(self.attempts, 6, "commit ran more than once");
        }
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

#[test]
fn c_retryable_error_replays_the_same_step_on_the_same_task() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy {
            max_retries_per_step: 2,
        }),
        FlakyOnce::default(),
    );

    assert!(matches!(
        s.orchestrator.run_one(s.key, &mut s.adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));

    let (retry_task, retry_step) = match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
        DiffusionRunOutcome::StepRetryScheduled {
            task_id,
            step,
            error,
            retries_remaining,
            ..
        } => {
            assert_eq!(
                error,
                DiffusionStepError::Retryable {
                    message: "transient backend hiccup".to_owned()
                }
            );
            assert_eq!(retries_remaining, 1);
            (task_id, step)
        }
        other => panic!("expected StepRetryScheduled, got {other:?}"),
    };
    // The session stays live and on the same step; nothing committed, no
    // step counted failed, and the replay is budgeted and observed.
    let snapshot = s.orchestrator.session(s.session).unwrap();
    assert_eq!(snapshot.state, DiffusionSessionState::Running);
    assert_eq!(snapshot.current_step, Some(retry_step));
    assert_eq!(snapshot.completed_steps, 1);
    assert_eq!(s.orchestrator.metrics().steps_retried, 1);
    assert_eq!(s.orchestrator.metrics().steps_failed, 0);
    assert!(s.adapter.ended.is_empty());

    let completed_task = match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
        DiffusionRunOutcome::StepCompleted { task_id, step, .. } => {
            assert_eq!(step, retry_step, "replay re-ran the same plan step");
            task_id
        }
        other => panic!("expected StepCompleted after replay, got {other:?}"),
    };
    assert_eq!(
        completed_task, retry_task,
        "the replay reuses the same scheduler task"
    );

    loop {
        match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
    let metrics = s.orchestrator.metrics();
    assert_eq!(metrics.steps_completed, 5);
    assert_eq!(metrics.steps_retried, 1);
    assert_eq!(metrics.steps_failed, 0);
    assert_eq!(metrics.blocks_completed, 1);
    assert_eq!(s.adapter.ended, vec![DiffusionSessionState::Completed]);
}

/// D — progression limit: with a bounded budget, persistent retryable
/// failures terminate the session deterministically, once the budget is
/// exhausted, without ever counting the step as failed more than once.
#[derive(Default)]
struct AlwaysRetryable {
    instance: AdapterInstanceId,
    attempts: usize,
}

impl DiffusionExecutor for AlwaysRetryable {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.attempts += 1;
        Err(DiffusionStepError::Retryable {
            message: format!("still down (attempt {})", self.attempts),
        })
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

#[test]
fn d_progression_limit_exhaustion_fails_the_session() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy {
            max_retries_per_step: 2,
        }),
        AlwaysRetryable::default(),
    );

    // 1 initial attempt + 2 replays = 3 attempts, then deterministic failure.
    for expected in 0..2_u32 {
        match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
            DiffusionRunOutcome::StepRetryScheduled {
                retries_remaining, ..
            } => assert_eq!(retries_remaining, 1 - expected),
            other => panic!("expected StepRetryScheduled, got {other:?}"),
        }
    }
    let error = match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
        DiffusionRunOutcome::StepFailed { error, step, .. } => {
            assert!(matches!(step, DiffusionStep::PrepareBlock { .. }));
            error
        }
        other => panic!("expected terminal StepFailed, got {other:?}"),
    };
    assert_eq!(
        error,
        DiffusionStepError::Retryable {
            message: "still down (attempt 3)".to_owned()
        }
    );
    assert_eq!(s.adapter.attempts, 3);
    let snapshot = s.orchestrator.session(s.session).unwrap();
    assert_eq!(snapshot.state, DiffusionSessionState::Failed);
    let reason = snapshot.error.expect("exhaustion recorded");
    assert!(
        reason.contains("retry attempts exhausted"),
        "unhelpful reason: {reason}"
    );
    let metrics = s.orchestrator.metrics();
    assert_eq!(metrics.steps_retried, 2);
    assert_eq!(metrics.steps_failed, 1);
    assert_eq!(
        metrics.steps_cancelled, 4,
        "dependants cascade exactly once"
    );
    assert_eq!(metrics.blocks_pending, 0);
}

/// E — a fatal error is never retried, whatever the policy allows.
#[derive(Default)]
struct FatalOnce {
    instance: AdapterInstanceId,
    calls: usize,
}

impl DiffusionExecutor for FatalOnce {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.calls += 1;
        Err(DiffusionStepError::Fatal(
            "model state corrupt; stop".to_owned(),
        ))
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

#[test]
fn e_fatal_error_fails_immediately_even_with_a_generous_policy() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy {
            max_retries_per_step: 9,
        }),
        FatalOnce::default(),
    );
    let error = match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
        DiffusionRunOutcome::StepFailed { error, .. } => error,
        other => panic!("expected StepFailed, got {other:?}"),
    };
    assert_eq!(
        error,
        DiffusionStepError::Fatal("model state corrupt; stop".to_owned())
    );
    assert_eq!(s.adapter.calls, 1);
    assert_eq!(s.orchestrator.metrics().steps_retried, 0);
}

/// F — the commit boundary is never replayed: a `Retryable` classification
/// on `CommitBlock` is a protocol violation and terminates deterministically.
#[derive(Default)]
struct RetryOnCommit {
    instance: AdapterInstanceId,
    commit_calls: usize,
}

impl DiffusionExecutor for RetryOnCommit {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        if matches!(step, DiffusionStep::CommitBlock { .. }) {
            self.commit_calls += 1;
            return Err(DiffusionStepError::Retryable {
                message: "commit outcome unknown".to_owned(),
            });
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

#[test]
fn f_commit_block_is_never_replayed() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy {
            max_retries_per_step: 5,
        }),
        RetryOnCommit::default(),
    );
    for _ in 0..4 {
        s.orchestrator.run_one(s.key, &mut s.adapter).unwrap();
    }
    let error = match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
        DiffusionRunOutcome::StepFailed { error, .. } => error,
        other => panic!("expected StepFailed on commit, got {other:?}"),
    };
    let DiffusionStepError::Fatal(message) = error else {
        panic!("commit retryable must be reclassified Fatal, got {error:?}");
    };
    assert!(
        message.contains("commit outcome unknown"),
        "original classification lost: {message}"
    );
    assert_eq!(s.adapter.commit_calls, 1, "commit attempted exactly once");
    let metrics = s.orchestrator.metrics();
    assert_eq!(metrics.steps_retried, 0);
    assert_eq!(metrics.blocks_completed, 0);
}

/// G — default policy keeps the original single-attempt semantics.
#[test]
fn g_default_policy_fails_on_the_first_retryable_error() {
    let mut s = setup(
        DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap(),
        AlwaysRetryable::default(),
    );
    assert!(matches!(
        s.orchestrator.run_one(s.key, &mut s.adapter).unwrap(),
        DiffusionRunOutcome::StepFailed { .. }
    ));
    assert_eq!(s.adapter.attempts, 1);
    assert_eq!(s.orchestrator.metrics().steps_retried, 0);
}

/// H — cancellation observed between retries: the replay never starts, the
/// in-flight task ends cancelled exactly once, and the adapter receives one
/// terminal notification.
#[derive(Default)]
struct RetryThenCancelled {
    instance: AdapterInstanceId,
    attempts: usize,
    ended: Vec<DiffusionSessionState>,
}

impl DiffusionExecutor for RetryThenCancelled {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.attempts += 1;
        Err(DiffusionStepError::Retryable {
            message: "transient".to_owned(),
        })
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

#[test]
fn h_cancellation_between_retries_terminates_at_the_boundary() {
    let token = CancellationToken::new();
    let mut orchestrator = orchestrator_with(DiffusionRetryPolicy {
        max_retries_per_step: 5,
    });
    let adapter = RetryThenCancelled::default();
    let key = orchestrator.register_executor(&adapter).unwrap();
    let session = orchestrator
        .submit(plan(), token.clone(), TaskPriority::Normal, key)
        .unwrap();
    let mut adapter = adapter;
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepRetryScheduled { .. }
    ));
    assert_eq!(adapter.attempts, 1);

    // Cancel between the failure and the scheduled replay.
    orchestrator.cancel(session).unwrap();
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::SessionCancelled { .. }
    ));
    assert_eq!(adapter.attempts, 1, "the replay was never started");
    assert_eq!(adapter.ended, vec![DiffusionSessionState::Cancelled]);
    // One cancelled in-flight task + the four still-scheduled dependants.
    assert_eq!(orchestrator.metrics().steps_cancelled, 5);
    assert_eq!(orchestrator.metrics().steps_retried, 1);
    assert!(matches!(
        orchestrator.run_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::Idle
    ));
}

/// I — no double commit: a committed block counts exactly once and further
/// drives cannot resurrect the step.
#[test]
fn i_commit_is_counted_exactly_once() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy::default()),
        PhaseMachine::default(),
    );
    loop {
        match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
    assert_eq!(s.orchestrator.metrics().blocks_completed, 1);
    for _ in 0..3 {
        assert!(matches!(
            s.orchestrator.run_one(s.key, &mut s.adapter).unwrap(),
            DiffusionRunOutcome::Idle
        ));
    }
    assert_eq!(s.orchestrator.metrics().blocks_completed, 1);
}

/// J — a rejection outside validation is a protocol violation: it fails the
/// session as a classified fatal error, it is never counted as a block
/// rejection, and the step runs exactly once.
#[derive(Default)]
struct RejectOnPrepare {
    instance: AdapterInstanceId,
    calls: usize,
}

impl DiffusionExecutor for RejectOnPrepare {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.calls += 1;
        Err(DiffusionStepError::BlockRejected {
            block: BlockId(0),
            reason: "refuse to prepare".to_owned(),
        })
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

#[test]
fn j_block_rejection_outside_validation_is_classified_fatal() {
    let mut s = setup(
        orchestrator_with(DiffusionRetryPolicy {
            max_retries_per_step: 2,
        }),
        RejectOnPrepare::default(),
    );
    let error = match s.orchestrator.run_one(s.key, &mut s.adapter).unwrap() {
        DiffusionRunOutcome::StepFailed { error, .. } => error,
        other => panic!("expected StepFailed, got {other:?}"),
    };
    let DiffusionStepError::Fatal(message) = error else {
        panic!("wrong-phase rejection must be Fatal, got {error:?}");
    };
    assert!(
        message.contains("refuse to prepare"),
        "original reason lost: {message}"
    );
    assert_eq!(s.adapter.calls, 1);
    let metrics = s.orchestrator.metrics();
    assert_eq!(metrics.blocks_rejected, 0);
    assert_eq!(metrics.steps_retried, 0);
}
