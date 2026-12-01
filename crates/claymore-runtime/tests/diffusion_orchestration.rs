use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionExecutor, DiffusionExecutorKey,
    DiffusionOrchestrator, DiffusionPlan, DiffusionRunOutcome, DiffusionSessionState,
    DiffusionStep, DiffusionStepError, DiffusionStepOutcome,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

fn plan(blocks: u32, denoise_steps: u32) -> DiffusionPlan {
    let mut steps = Vec::new();
    for block in 0..blocks {
        steps.push(DiffusionStep::PrepareBlock {
            block: BlockId(block),
        });
        for iteration in 0..denoise_steps {
            steps.push(DiffusionStep::Denoise {
                block: BlockId(block),
                iteration,
            });
        }
        steps.push(DiffusionStep::ValidateBlock {
            block: BlockId(block),
        });
        steps.push(DiffusionStep::CommitBlock {
            block: BlockId(block),
        });
    }
    DiffusionPlan::new(steps).expect("synthetic plan is valid")
}

#[derive(Default)]
struct RecordingExecutor {
    instance: AdapterInstanceId,
    calls: Vec<DiffusionStep>,
}

impl DiffusionExecutor for RecordingExecutor {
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

fn registered<E: DiffusionExecutor + ?Sized + 'static>(
    orchestrator: &mut DiffusionOrchestrator,
    adapter: &E,
    plan: DiffusionPlan,
    token: CancellationToken,
    priority: TaskPriority,
) -> (DiffusionExecutorKey, DiffusionSessionId) {
    let key = orchestrator.register_executor(adapter).unwrap();
    let id = orchestrator.submit(plan, token, priority, key).unwrap();
    (key, id)
}

type DiffusionSessionId = claymore_runtime::DiffusionSessionId;

#[test]
fn synthetic_multiblock_session_reports_progress_and_phase_metrics() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let expected_steps = plan(3, 2).steps().to_vec();
    let mut executor = RecordingExecutor::default();
    let (key, id) = registered(
        &mut orchestrator,
        &executor,
        plan(3, 2),
        CancellationToken::new(),
        TaskPriority::Normal,
    );

    let initial = orchestrator.metrics();
    assert_eq!(initial.blocks_submitted, 3);
    assert_eq!(initial.blocks_completed, 0);
    assert_eq!(initial.blocks_pending, 3);

    // A block is complete only after its CommitBlock step succeeds.
    for _ in 0..5 {
        assert!(matches!(
            orchestrator.run_one(key, &mut executor).unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ));
    }
    let progress = orchestrator.metrics();
    assert_eq!(progress.blocks_completed, 1);
    assert_eq!(progress.blocks_pending, 2);
    assert_eq!(orchestrator.session(id).unwrap().completed_steps, 5);

    loop {
        match orchestrator.run_one(key, &mut executor).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected synthetic outcome: {other:?}"),
        }
    }

    let final_metrics = orchestrator.metrics();
    assert_eq!(
        orchestrator.session(id).unwrap().state,
        DiffusionSessionState::Completed
    );
    assert_eq!(final_metrics.blocks_completed, 3);
    assert_eq!(final_metrics.blocks_pending, 0);
    assert_eq!(final_metrics.steps_started, 15);
    assert_eq!(final_metrics.steps_completed, 15);
    assert_eq!(final_metrics.steps_skipped, 0);
    assert_eq!(final_metrics.sessions_completed, 1);
    assert_eq!(executor.calls.len(), 15);
    assert_eq!(executor.calls, expected_steps);
    assert_eq!(
        final_metrics.execution_duration_ns,
        final_metrics.prepare_duration_ns
            + final_metrics.denoise_duration_ns
            + final_metrics.validate_duration_ns
            + final_metrics.commit_duration_ns
    );
}

#[test]
fn synthetic_failure_isolated_and_reported_without_gpu() {
    struct FailOnFirst(AdapterInstanceId);
    impl DiffusionExecutor for FailOnFirst {
        fn execute_step(
            &mut self,
            _step: DiffusionStep,
        ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
            Err(DiffusionStepError::Fatal(
                "synthetic CPU failure".to_owned(),
            ))
        }
        fn adapter_instance_id(&self) -> AdapterInstanceId {
            self.0
        }
    }

    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut failing = FailOnFirst(AdapterInstanceId::new());
    let (key_failed, failed) = registered(
        &mut orchestrator,
        &failing,
        plan(2, 1),
        CancellationToken::new(),
        TaskPriority::High,
    );
    let mut executor = RecordingExecutor::default();
    let (key_independent, independent) = registered(
        &mut orchestrator,
        &executor,
        plan(1, 1),
        CancellationToken::new(),
        TaskPriority::Low,
    );

    assert!(matches!(
        orchestrator.run_one(key_failed, &mut failing).unwrap(),
        DiffusionRunOutcome::StepFailed { .. }
    ));
    assert_eq!(
        orchestrator.session(failed).unwrap().state,
        DiffusionSessionState::Failed
    );
    assert_eq!(orchestrator.metrics().sessions_failed, 1);
    assert_eq!(orchestrator.metrics().steps_failed, 1);
    // The failed first step cancels the seven remaining dependent steps (8 total).
    assert_eq!(orchestrator.metrics().steps_cancelled, 7);
    assert_eq!(orchestrator.metrics().blocks_pending, 1);

    loop {
        match orchestrator
            .run_one(key_independent, &mut executor)
            .unwrap()
        {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected independent-session outcome: {other:?}"),
        }
    }
    assert_eq!(
        orchestrator.session(independent).unwrap().state,
        DiffusionSessionState::Completed
    );
    assert_eq!(orchestrator.metrics().sessions_completed, 1);
}

#[test]
fn synthetic_cancellation_is_observed_at_a_safe_boundary() {
    let token = CancellationToken::new();
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut canceller = CancelAfterOne(token.clone(), AdapterInstanceId::new());
    let (key, id) = registered(
        &mut orchestrator,
        &canceller,
        plan(2, 1),
        token.clone(),
        TaskPriority::Normal,
    );

    struct CancelAfterOne(CancellationToken, AdapterInstanceId);
    impl DiffusionExecutor for CancelAfterOne {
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

    assert!(matches!(
        orchestrator.run_one(key, &mut canceller).unwrap(),
        DiffusionRunOutcome::SessionCancelled { .. }
    ));
    let metrics = orchestrator.metrics();
    assert_eq!(
        orchestrator.session(id).unwrap().state,
        DiffusionSessionState::Cancelled
    );
    assert_eq!(metrics.steps_completed, 1);
    assert_eq!(metrics.steps_cancelled, 7);
    assert_eq!(metrics.sessions_cancelled, 1);
    assert_eq!(metrics.blocks_pending, 0);
}

#[test]
fn pre_cancelled_plan_is_visible_but_never_scheduled() {
    let token = CancellationToken::new();
    token.cancel();
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut executor = RecordingExecutor::default();
    let (key, id) = registered(
        &mut orchestrator,
        &executor,
        plan(2, 1),
        token,
        TaskPriority::Normal,
    );

    assert_eq!(
        orchestrator.session(id).unwrap().state,
        DiffusionSessionState::Cancelled
    );
    assert_eq!(orchestrator.metrics().blocks_submitted, 2);
    assert_eq!(orchestrator.metrics().blocks_pending, 0);
    assert_eq!(orchestrator.metrics().steps_started, 0);
    assert!(matches!(
        orchestrator.run_one(key, &mut executor).unwrap(),
        DiffusionRunOutcome::Idle
    ));
}

#[test]
fn retry_uses_a_new_session_instead_of_resuming_terminal_state() {
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    let mut flush = RecordingExecutor::default();
    let (key_cancelled, cancelled) = registered(
        &mut orchestrator,
        &flush,
        plan(1, 1),
        CancellationToken::new(),
        TaskPriority::Normal,
    );
    orchestrator.cancel(cancelled).unwrap();
    assert_eq!(
        orchestrator.session(cancelled).unwrap().state,
        DiffusionSessionState::Cancelled
    );

    // M9 does not resume a terminal session. A caller may submit a fresh plan,
    // on the adapter instance that will serve it.
    let mut executor = RecordingExecutor::default();
    let (key_retry, retry) = registered(
        &mut orchestrator,
        &executor,
        plan(1, 1),
        CancellationToken::new(),
        TaskPriority::Normal,
    );
    assert_ne!(cancelled, retry);
    loop {
        match orchestrator.run_one(key_retry, &mut executor).unwrap() {
            DiffusionRunOutcome::SessionCompleted { session_id, .. } if session_id == retry => {
                break
            }
            DiffusionRunOutcome::StepCompleted { .. } => {}
            other => panic!("unexpected retry outcome: {other:?}"),
        }
    }
    assert_eq!(
        orchestrator.session(retry).unwrap().state,
        DiffusionSessionState::Completed
    );
    assert_eq!(
        orchestrator.session(cancelled).unwrap().state,
        DiffusionSessionState::Cancelled
    );
    // Bounded retention: after the cancelled session's owner flushes its
    // deferred notification, both closed sessions are reclaimable.
    orchestrator.run_one(key_cancelled, &mut flush).unwrap();
    let report = orchestrator.reclaim_closed_sessions();
    assert_eq!(report.reclaimed.len(), 2);
    assert!(report.deferred_terminal_notification.is_empty());
    assert!(matches!(
        orchestrator.session(cancelled),
        Err(claymore_runtime::DiffusionError::UnknownSession(_))
    ));
    assert!(matches!(
        orchestrator.session(retry),
        Err(claymore_runtime::DiffusionError::UnknownSession(_))
    ));
}
