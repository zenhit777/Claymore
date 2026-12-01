//! Issue #35 — exact metrics accounting.
//!
//! One adversarial run mixing every outcome class (executed, skipped,
//! replayed, block-rejected, exhausted replay, cancelled session with a
//! failing cleanup) and pinning the global accounting identities the M9
//! contract promises:
//!
//! - the step algebra is closed: for the whole run, every step of every
//!   session ends exactly once as completed, skipped, failed or cancelled —
//!   no double counting, no phantom step;
//! - a granted replay never inflates `steps_started` (the scheduler task is
//!   not restarted) nor `steps_failed` (exhaustion is that step's one
//!   terminal failure), while it is visible in `steps_retried`;
//! - `blocks_completed` counts only `Executed` commits, `blocks_rejected`
//!   only explicit `ValidateBlock` rejections, `blocks_pending` only
//!   non-terminal sessions, and every submitted block lands in exactly one
//!   of these classes;
//! - `cleanups_failed` counts failed terminal notifications, and deferral
//!   keeps the session retained until delivery succeeds;
//! - the per-phase duration sums equal the total measured executor time.

use std::cell::Cell;

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionError, DiffusionExecutor,
    DiffusionExecutorKey, DiffusionOrchestrator, DiffusionPlan, DiffusionRetryPolicy,
    DiffusionRunOutcome, DiffusionSessionId, DiffusionSessionState, DiffusionStep,
    DiffusionStepError, DiffusionStepOutcome,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

/// Every step executes.
struct Clean {
    instance: AdapterInstanceId,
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

/// Reports `Skipped` exactly on `CommitBlock` (the block's other steps
/// executed): the task completes, but no commit work happens and the block
/// must never be counted.
struct SkipCommit {
    instance: AdapterInstanceId,
}

impl DiffusionExecutor for SkipCommit {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        if matches!(step, DiffusionStep::CommitBlock { .. }) {
            return Ok(DiffusionStepOutcome::Skipped);
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Fails the first `failures` attempts with `Retryable`, then succeeds.
struct Flaky {
    instance: AdapterInstanceId,
    failures: usize,
}

impl DiffusionExecutor for Flaky {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        if self.failures > 0 {
            self.failures -= 1;
            return Err(DiffusionStepError::Retryable {
                message: "transient".to_owned(),
            });
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Rejects the block once, at `ValidateBlock`.
struct RejectAtValidate {
    instance: AdapterInstanceId,
}

impl DiffusionExecutor for RejectAtValidate {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        if let DiffusionStep::ValidateBlock { block } = step {
            return Err(DiffusionStepError::BlockRejected {
                block,
                reason: "synthetic validation gate".to_owned(),
            });
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Always `Retryable` at `ValidateBlock`: with a budget of 2 two replays are
/// granted, the third attempt exhausts the budget and the step fails once.
struct AlwaysRetryableAtValidate {
    instance: AdapterInstanceId,
}

impl DiffusionExecutor for AlwaysRetryableAtValidate {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        if matches!(step, DiffusionStep::ValidateBlock { .. }) {
            return Err(DiffusionStepError::Retryable {
                message: "persistent transient".to_owned(),
            });
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Cancels its session cooperatively and fails `on_session_end` once.
struct DirtyCleanup {
    instance: AdapterInstanceId,
    cleanups: Cell<usize>,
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
        self.cleanups.set(self.cleanups.get() + 1);
        if self.cleanups.get() == 1 {
            return Err("expert release failed".to_owned());
        }
        Ok(())
    }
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

#[derive(Default)]
struct DriveSummary {
    step_completed: usize,
    retry_scheduled: usize,
    step_failed: usize,
    session_completed: usize,
    session_cancelled: usize,
}

fn terminal(orchestrator: &DiffusionOrchestrator, session: DiffusionSessionId) -> bool {
    orchestrator.session(session).map_or(true, |snapshot| {
        matches!(
            snapshot.state,
            DiffusionSessionState::Completed
                | DiffusionSessionState::Failed
                | DiffusionSessionState::Cancelled
        )
    })
}

/// Drive one key until its session is terminal, counting what the surface
/// reported per outcome class.
fn drive<E: DiffusionExecutor>(
    orchestrator: &mut DiffusionOrchestrator,
    adapter: &mut E,
    key: DiffusionExecutorKey,
    session: DiffusionSessionId,
) -> DriveSummary {
    let mut summary = DriveSummary::default();
    loop {
        match orchestrator.run_one(key, adapter).unwrap() {
            DiffusionRunOutcome::StepCompleted { .. } => summary.step_completed += 1,
            DiffusionRunOutcome::StepRetryScheduled { .. } => summary.retry_scheduled += 1,
            DiffusionRunOutcome::StepFailed { .. } => summary.step_failed += 1,
            DiffusionRunOutcome::SessionCompleted { .. } => summary.session_completed += 1,
            DiffusionRunOutcome::SessionCancelled { .. } => summary.session_cancelled += 1,
            DiffusionRunOutcome::Idle => {}
        }
        if terminal(orchestrator, session) {
            break;
        }
    }
    summary
}

#[test]
fn metrics_are_exact_and_never_double_count_across_every_outcome_class() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    orchestrator.set_retry_policy(DiffusionRetryPolicy {
        max_retries_per_step: 2,
    });

    // S1: two blocks, clean completion.
    let mut clean1 = Clean {
        instance: AdapterInstanceId::new(),
    };
    let k1 = orchestrator.register_executor(&clean1).unwrap();
    let s1 = orchestrator
        .submit(plan(2), CancellationToken::new(), TaskPriority::Normal, k1)
        .unwrap();
    // S2: one block whose commit is skipped — the session completes but the
    // block must never be counted.
    let mut skip = SkipCommit {
        instance: AdapterInstanceId::new(),
    };
    let k2 = orchestrator.register_executor(&skip).unwrap();
    let s2 = orchestrator
        .submit(plan(1), CancellationToken::new(), TaskPriority::Normal, k2)
        .unwrap();
    // S3: one block, two transient failures then success (budget 2).
    let mut flaky = Flaky {
        instance: AdapterInstanceId::new(),
        failures: 2,
    };
    let k3 = orchestrator.register_executor(&flaky).unwrap();
    let s3 = orchestrator
        .submit(plan(1), CancellationToken::new(), TaskPriority::Normal, k3)
        .unwrap();
    // S4: block rejected at validation.
    let mut reject = RejectAtValidate {
        instance: AdapterInstanceId::new(),
    };
    let k4 = orchestrator.register_executor(&reject).unwrap();
    let s4 = orchestrator
        .submit(plan(1), CancellationToken::new(), TaskPriority::Normal, k4)
        .unwrap();
    // S5: persistent transient at validation, budget 2 → two replays then
    // exhaustion.
    let mut persist = AlwaysRetryableAtValidate {
        instance: AdapterInstanceId::new(),
    };
    let k5 = orchestrator.register_executor(&persist).unwrap();
    let s5 = orchestrator
        .submit(plan(1), CancellationToken::new(), TaskPriority::Normal, k5)
        .unwrap();
    // S6: cancelled after admission, cleanup fails once then defers.
    let token = CancellationToken::new();
    let mut dirty = DirtyCleanup {
        instance: AdapterInstanceId::new(),
        cleanups: Cell::new(0),
    };
    let k6 = orchestrator.register_executor(&dirty).unwrap();
    let s6 = orchestrator
        .submit(plan(1), token.clone(), TaskPriority::Normal, k6)
        .unwrap();
    token.cancel();

    let d1 = drive(&mut orchestrator, &mut clean1, k1, s1);
    let d2 = drive(&mut orchestrator, &mut skip, k2, s2);
    let d3 = drive(&mut orchestrator, &mut flaky, k3, s3);
    let d4 = drive(&mut orchestrator, &mut reject, k4, s4);
    let d5 = drive(&mut orchestrator, &mut persist, k5, s5);
    let d6 = drive(&mut orchestrator, &mut dirty, k6, s6);

    // Outcomes as reported through the surface, per class. The final step of
    // a successful chain arrives as `SessionCompleted`; a rejected or
    // exhausted chain ends on `StepFailed`.
    assert_eq!((d1.step_completed, d1.session_completed), (9, 1));
    assert_eq!((d2.step_completed, d2.session_completed), (4, 1));
    assert_eq!(
        (d3.step_completed, d3.retry_scheduled, d3.session_completed),
        (4, 2, 1)
    );
    assert_eq!((d4.step_completed, d4.step_failed), (3, 1));
    assert_eq!(
        (d5.step_completed, d5.retry_scheduled, d5.step_failed),
        (3, 2, 1)
    );
    assert_eq!(d6.session_cancelled, 1);

    // The dirty session's terminal notification was deferred once; replay it
    // by re-presenting the owning key, then reclaim everything.
    assert!(orchestrator.terminal_notification_pending(s6).unwrap());
    let report = orchestrator.reclaim_closed_sessions();
    // Every other closed session is reclaimed; only the deferred one stays
    // retained until its notification is delivered.
    assert_eq!(report.reclaimed.len(), 5);
    assert_eq!(report.deferred_terminal_notification, vec![s6]);
    assert_eq!(orchestrator.retained_sessions(), 1);
    assert_eq!(orchestrator.retained_tasks(), 5);
    assert!(matches!(
        orchestrator.run_one(k6, &mut dirty).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert!(!orchestrator.terminal_notification_pending(s6).unwrap());
    let report = orchestrator.reclaim_closed_sessions();
    assert_eq!(report.reclaimed, vec![s6]);
    assert_eq!(orchestrator.retained_sessions(), 0);
    assert_eq!(orchestrator.retained_tasks(), 0);

    let metrics = orchestrator.metrics();

    // Step algebra is closed: 35 admitted steps, each accounted exactly once.
    const ADMITTED_STEPS: u64 = 10 + 5 + 5 + 5 + 5 + 5;
    assert_eq!(
        metrics.steps_completed
            + metrics.steps_skipped
            + metrics.steps_failed
            + metrics.steps_cancelled,
        ADMITTED_STEPS,
        "every admitted step ends exactly once"
    );
    // S1 10 + S2 4 + S3 5 + S4 3 + S5 3 (the skipped commit is not a
    // completed step; the rejected/exhausted validate is not completed).
    assert_eq!(metrics.steps_completed, 10 + 4 + 5 + 3 + 3);
    assert_eq!(
        metrics.steps_skipped, 1,
        "the skipped commit is one skipped step"
    );
    assert_eq!(metrics.steps_failed, 2, "rejection once, exhaustion once");
    assert_eq!(
        metrics.steps_cancelled,
        1 + 1 + 5,
        "the commit cancelled after rejection, the commit cancelled after exhaustion, and the whole cancelled chain"
    );
    // Four granted replays, invisible in starts and failures: each started
    // step is one scheduler task start (replays do not restart tasks), and
    // the only started-but-not-terminated step is the cancelled chain's.
    assert_eq!(metrics.steps_retried, 4, "two replays for S3, two for S5");
    assert_eq!(
        metrics.steps_started,
        metrics.steps_completed + metrics.steps_skipped + metrics.steps_failed + 1,
        "started = terminated steps + the cancelled chain's started task; replays never add starts"
    );

    // Blocks: 7 submitted = 3 committed + 1 rejected + 3 never committed
    // (skipped commit, exhausted chain, cancelled chain). `blocks_pending`
    // only ever counts non-terminal sessions, and all are terminal now.
    assert_eq!(metrics.blocks_submitted, 7);
    assert_eq!(metrics.blocks_completed, 3, "only Executed commits");
    assert_eq!(
        metrics.blocks_rejected, 1,
        "only the explicit validation gate"
    );
    assert_eq!(metrics.blocks_pending, 0);

    // Sessions and cleanup accounting.
    assert_eq!(metrics.sessions_submitted, 6);
    assert_eq!(metrics.sessions_completed, 3);
    assert_eq!(metrics.sessions_failed, 2);
    assert_eq!(metrics.sessions_cancelled, 1);
    assert_eq!(
        metrics.cleanups_failed, 1,
        "one failed notification, replayed"
    );

    // Duration identity: the phase sums partition the measured executor time,
    // replays included (every attempt is real executor time).
    assert_eq!(
        metrics.prepare_duration_ns
            + metrics.denoise_duration_ns
            + metrics.validate_duration_ns
            + metrics.commit_duration_ns,
        metrics.execution_duration_ns
    );

    // Reclaimed sessions are inert: their keys can no longer drive work and
    // no counter moves afterwards.
    let before = orchestrator.metrics();
    assert!(matches!(
        orchestrator.run_one(k1, &mut clean1),
        Err(DiffusionError::UnknownExecutor(_))
    ));
    assert_eq!(orchestrator.metrics(), before);
}
