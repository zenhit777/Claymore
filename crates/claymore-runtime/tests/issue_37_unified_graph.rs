//! Issue #37 — one unified typed task graph shared by diffusion, opaque
//! requests and transfer/prefetch work.
//!
//! RED phase (2026-11-29): on `main` a8c8d82, `ScheduledRuntime` owns two
//! separate `Scheduler` instances — requests/transfer/prefetch in one,
//! diffusion steps in the other. The two raw `TaskId` spaces collide by
//! construction, and a transfer task can *only* express `UnknownDependency`
//! on a diffusion step: the dependency arrow `diffusion → transfer` is not
//! representable at all. The red proof is therefore a compile failure
//! (missing `DiffusionTaskId::as_raw`, missing
//! `ScheduledRuntime::diffusion_session_tasks`, missing
//! `ScheduledRuntimeError::DiffusionStepOnRequestApi`) captured in
//! `docs/audits/logs/issue-37-red-2026-11-29.txt`; the behavioral red (an
//! `UnknownDependency` error for a transfer that depends on a diffusion
//! step, and `UnknownTask` for shared-graph inspection of a diffusion step)
//! is the structural consequence of the two graphs and is re-asserted here
//! as green against the unified graph.
//!
//! Typed separation (M11.4 P7) survives unification: a diffusion step id is
//! still a distinct type at the API boundary, and the raw shared-graph id
//! exposed by `as_raw` is refused by the request-side cancellation API.

use std::cell::RefCell;
use std::rc::Rc;

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionExecutor, DiffusionExecutorKey,
    DiffusionOrchestrator, DiffusionPlan, DiffusionRunOutcome, DiffusionSessionId, DiffusionStep,
    DiffusionStepError, DiffusionStepOutcome, ExecutionContext, GenerationStrategy, RequestInput,
    RequestOutput, RuntimeConfig, ScheduledRuntime, ScheduledRuntimeError,
};
use claymore_scheduler::{
    ExecutionOutcome, QueueRunner, SchedulerConfig, SchedulerError, TaskExecutor, TaskId, TaskKind,
    TaskPriority, TaskSnapshot, TaskSpec, TaskState,
};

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

#[derive(Default)]
struct Stepper {
    instance: AdapterInstanceId,
    calls: usize,
    /// Fails the step with this plan index (0-based) once.
    fail_at: Option<usize>,
}

impl DiffusionExecutor for Stepper {
    fn execute_step(
        &mut self,
        _step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        let index = self.calls;
        self.calls += 1;
        if self.fail_at == Some(index) {
            return Err(DiffusionStepError::Fatal(
                "injected step failure".to_owned(),
            ));
        }
        Ok(DiffusionStepOutcome::Executed)
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.instance
    }
}

/// Logs every executed queue task kind, to pin cross-domain ordering.
#[derive(Clone, Default)]
struct QueueLog {
    log: Rc<RefCell<Vec<&'static str>>>,
}

impl QueueLog {
    fn recorded(&self) -> Vec<&'static str> {
        self.log.borrow().clone()
    }
}

impl TaskExecutor for QueueLog {
    fn execute(&mut self, task: &TaskSnapshot) -> Result<(), String> {
        let name = match task.kind {
            TaskKind::Transfer => "transfer",
            TaskKind::Prefetch => "prefetch",
            TaskKind::Compute => "compute",
        };
        self.log.borrow_mut().push(name);
        Ok(())
    }
}

fn submit_session(
    runtime: &mut ScheduledRuntime<Echo>,
    adapter: &mut Stepper,
    priority: TaskPriority,
) -> (
    DiffusionExecutorKey,
    DiffusionSessionId,
    Vec<claymore_runtime::DiffusionTaskId>,
) {
    let key = runtime.register_diffusion_executor(adapter).unwrap();
    let session = runtime
        .submit_diffusion(plan(), CancellationToken::new(), priority, key)
        .unwrap();
    let tasks = runtime
        .diffusion_session_tasks(session)
        .expect("plan tasks are known at admission");
    assert_eq!(tasks.len(), PLAN_STEPS);
    (key, session, tasks)
}

fn drive_session(
    runtime: &mut ScheduledRuntime<Echo>,
    key: DiffusionExecutorKey,
    adapter: &mut Stepper,
) {
    loop {
        match runtime.run_diffusion_one(key, adapter).unwrap() {
            DiffusionRunOutcome::StepCompleted { .. } => {}
            DiffusionRunOutcome::SessionCompleted { .. } => return,
            DiffusionRunOutcome::Idle => panic!("session went idle before completing"),
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
}

/// A — one graph, one identity space: a request task and the diffusion step
/// tasks of the same `ScheduledRuntime` come from one counter (no collision),
/// a diffusion step is inspectable through the shared graph, and driving the
/// diffusion session never consumes request-side ready work.
#[test]
fn a_diffusion_and_requests_share_one_identity_and_one_inspectable_graph() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (key, _session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);

    let request = runtime
        .submit_request(
            RequestInput::new([1_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [],
        )
        .unwrap();
    let first_step = tasks[0].as_raw();

    // One identity space: distinct ids, and the request id is not equal to
    // any step id despite both being raw `TaskId`.
    let step_ids: Vec<TaskId> = tasks.iter().map(|task| task.as_raw()).collect();
    assert!(!step_ids.contains(&request), "id collision across domains");

    // Run one diffusion step, then inspect it through the request-side
    // inspection API: same graph. On the two-scheduler runtime this is
    // `UnknownTask` — behavioural red on main.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    let snapshot = runtime
        .task(first_step)
        .expect("a diffusion step is inspectable through the shared graph");
    assert_eq!(snapshot.id, first_step);
    assert_eq!(snapshot.kind, TaskKind::Compute);
    assert_eq!(snapshot.state, TaskState::Completed);

    // Driving diffusion did not consume the queued request.
    assert_eq!(runtime.task(request).unwrap().state, TaskState::Ready);
    runtime.run_one().unwrap().expect("request ran");
}

/// A (typed separation survives) — the shared-graph identity of a diffusion
/// step is refused by the request-side cancellation API: cancelling diffusion
/// work goes through its session, never through `cancel_queued`.
#[test]
fn a_cancel_queued_refuses_a_diffusion_step_id() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (key, _session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);

    let first_step = tasks[0].as_raw();
    assert!(matches!(
        runtime.cancel_queued(first_step),
        Err(ScheduledRuntimeError::DiffusionStepOnRequestApi(id)) if id == first_step
    ));
    // The refusal has no side effect: the step is still Ready and runs.
    assert_eq!(runtime.task(first_step).unwrap().state, TaskState::Ready);
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
}

/// B — the required cross-domain chain:
/// `diffusion commit step → transfer → prefetch → compute request`.
/// Each stage stays Blocked until the upstream stage completes, and each
/// stage runs exactly once, in order.
#[test]
fn b_diffusion_to_transfer_to_prefetch_to_compute_is_one_executable_chain() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (key, _session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    let commit = tasks[PLAN_STEPS - 1].as_raw();

    let queue_log = QueueLog::default();
    let mut transfer_runner = QueueRunner::new(TaskKind::Transfer, queue_log.clone());
    let mut prefetch_runner = QueueRunner::new(TaskKind::Prefetch, queue_log.clone());

    let transfer = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(commit))
        .expect("a transfer may depend on a diffusion step");
    let prefetch = runtime
        .submit_task(TaskSpec::new(TaskKind::Prefetch).depends_on(transfer))
        .expect("a prefetch may depend on a transfer");
    let request = runtime
        .submit_request(
            RequestInput::new([9_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [prefetch],
        )
        .unwrap();

    // Nothing downstream is executable while the diffusion step is pending.
    assert_eq!(runtime.task(transfer).unwrap().state, TaskState::Blocked);
    assert_eq!(runtime.task(prefetch).unwrap().state, TaskState::Blocked);
    assert_eq!(runtime.task(request).unwrap().state, TaskState::Blocked);
    assert_eq!(
        runtime.run_queue_one(&mut transfer_runner).unwrap(),
        ExecutionOutcome::Idle,
        "the transfer queue must stay idle while its diffusion dependency runs"
    );

    // Diffusion advances to the commit step: only the commit step releases
    // the transfer, not the earlier steps.
    for _ in 0..PLAN_STEPS - 1 {
        assert!(matches!(
            runtime.run_diffusion_one(key, &mut adapter).unwrap(),
            DiffusionRunOutcome::StepCompleted { .. }
        ));
        assert_eq!(runtime.task(transfer).unwrap().state, TaskState::Blocked);
    }
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::SessionCompleted { .. }
    ));
    assert_eq!(runtime.task(transfer).unwrap().state, TaskState::Ready);

    // Each downstream stage becomes ready only after its upstream completes.
    assert_eq!(
        runtime.run_queue_one(&mut transfer_runner).unwrap(),
        ExecutionOutcome::Completed(transfer)
    );
    assert_eq!(runtime.task(prefetch).unwrap().state, TaskState::Ready);
    assert_eq!(
        runtime.run_queue_one(&mut prefetch_runner).unwrap(),
        ExecutionOutcome::Completed(prefetch)
    );
    let execution = runtime.run_one().unwrap().expect("the request runs last");
    assert_eq!(execution.task_id, request);

    assert_eq!(
        queue_log.recorded(),
        vec!["transfer", "prefetch"],
        "each queue task ran exactly once, in dependency order"
    );
}

/// C — priorities and fairness: equal-priority requests and diffusion steps
/// from one runtime make progress under either driver (no starvation of one
/// domain by the other), and the shared transfer queue honours priority
/// across domains.
#[test]
fn c_no_domain_starvation_and_shared_queue_priority() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (key, _session, _tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    for payload in 0..3_u8 {
        runtime
            .submit_request(
                RequestInput::new([payload]),
                CancellationToken::new(),
                TaskPriority::Normal,
                [],
            )
            .unwrap();
    }

    // Requests run even though the diffusion session has ready steps.
    for _ in 0..3 {
        runtime.run_one().unwrap().expect("request progress");
    }
    assert_eq!(runtime.metrics().requests_completed, 3);
    // Diffusion runs even though nothing else is pending: alternate drivers
    // both make progress to completion.
    drive_session(&mut runtime, key, &mut adapter);
    assert_eq!(adapter.calls, PLAN_STEPS);

    // Priority is honoured inside a shared queue.
    let queue_log = QueueLog::default();
    let mut transfer_runner = QueueRunner::new(TaskKind::Transfer, queue_log);
    let low = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).with_priority(TaskPriority::Low))
        .unwrap();
    let high = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).with_priority(TaskPriority::High))
        .unwrap();
    assert_eq!(
        runtime.run_queue_one(&mut transfer_runner).unwrap(),
        ExecutionOutcome::Completed(high)
    );
    assert_eq!(
        runtime.run_queue_one(&mut transfer_runner).unwrap(),
        ExecutionOutcome::Completed(low)
    );
}

/// D — cancellation propagates through the graph: cancelling a diffusion
/// session cancels the transfer that depends on it and, through it, the
/// dependent request; unlinked work is untouched.
#[test]
fn d_cancelling_a_diffusion_session_cancels_dependents_across_domains() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (_key, session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    let commit = tasks[PLAN_STEPS - 1].as_raw();

    let transfer = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(commit))
        .unwrap();
    let dependent_request = runtime
        .submit_request(
            RequestInput::new([5_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [transfer],
        )
        .unwrap();
    let unrelated = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer))
        .unwrap();

    // Cancel the diffusion session: its commit step is cancelled, so the
    // linked transfer must be cancelled by graph propagation — a cross-domain
    // edge that the two-scheduler runtime cannot even represent.
    runtime.cancel_diffusion(session).unwrap();
    assert_eq!(runtime.task(transfer).unwrap().state, TaskState::Cancelled);
    assert_eq!(
        runtime.task(dependent_request).unwrap().state,
        TaskState::Cancelled
    );
    assert_eq!(runtime.task(unrelated).unwrap().state, TaskState::Ready);
    // The unrelated transfer still runs.
    let queue_log = QueueLog::default();
    let mut transfer_runner = QueueRunner::new(TaskKind::Transfer, queue_log);
    assert_eq!(
        runtime.run_queue_one(&mut transfer_runner).unwrap(),
        ExecutionOutcome::Completed(unrelated)
    );
}

/// D — the request-side direction: cancelling a queued transfer cancels the
/// dependent request while the diffusion session runs on, untouched.
#[test]
fn d_cancelling_a_transfer_cancels_dependents_not_diffusion() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (key, _session, _tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);

    let transfer = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer))
        .unwrap();
    let dependent_request = runtime
        .submit_request(
            RequestInput::new([6_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [transfer],
        )
        .unwrap();
    runtime.cancel_queued(transfer).unwrap();
    assert_eq!(
        runtime.task(dependent_request).unwrap().state,
        TaskState::Cancelled
    );

    drive_session(&mut runtime, key, &mut adapter);
    assert_eq!(adapter.calls, PLAN_STEPS);
}

/// E — upstream failure: a failed diffusion step cancels the dependent
/// transfer (and through it the dependent request) deterministically, marks
/// the session Failed, and leaves unrelated work schedulable.
#[test]
fn e_a_failed_diffusion_step_cancels_dependents_and_frees_state() {
    let mut runtime = host();
    let mut adapter = Stepper {
        fail_at: Some(1), // fail the Denoise step
        ..Default::default()
    };
    let (key, session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    let commit = tasks[PLAN_STEPS - 1].as_raw();

    let transfer = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(commit))
        .unwrap();
    let dependent_request = runtime
        .submit_request(
            RequestInput::new([7_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [transfer],
        )
        .unwrap();
    let unrelated = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer))
        .unwrap();

    // Run the failing chain.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepFailed { .. }
    ));
    assert_eq!(
        runtime.diffusion_session(session).unwrap().state,
        claymore_runtime::DiffusionSessionState::Failed
    );
    assert_eq!(runtime.task(transfer).unwrap().state, TaskState::Cancelled);
    assert_eq!(
        runtime.task(dependent_request).unwrap().state,
        TaskState::Cancelled
    );
    // A later step of the failed chain must not run and must not execute
    // downstream work by mistake.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    // Unrelated work keeps running.
    let queue_log = QueueLog::default();
    let mut transfer_runner = QueueRunner::new(TaskKind::Transfer, queue_log);
    assert_eq!(
        runtime.run_queue_one(&mut transfer_runner).unwrap(),
        ExecutionOutcome::Completed(unrelated)
    );

    // After the session is closed and its records reclaimed, its step ids
    // are forgotten in the shared graph: new dependents on erased history
    // fail explicitly, never silently.
    let report = runtime.reclaim_diffusion_sessions();
    assert_eq!(report.reclaimed.len(), 1);
    let failed_step = tasks[1].as_raw();
    assert!(matches!(
        runtime.submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(failed_step)),
        Err(ScheduledRuntimeError::Scheduler(
            SchedulerError::UnknownDependency(id)
        )) if id == failed_step
    ));
    assert!(matches!(
        runtime.task(failed_step),
        Err(SchedulerError::UnknownTask(id)) if id == failed_step
    ));
}

/// F — cycles and impossible edges: dependencies must pre-exist, so cycles
/// are impossible by construction; duplicate edges and references to
/// reclaimed (erased) ids are deterministic typed errors.
#[test]
fn f_cycles_are_impossible_and_impossible_edges_are_typed_errors() {
    let mut runtime = host();
    let first = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer))
        .unwrap();
    // Duplicate dependency.
    assert_eq!(
        runtime.submit_task(
            TaskSpec::new(TaskKind::Transfer)
                .depends_on(first)
                .depends_on(first)
        ),
        Err(ScheduledRuntimeError::Scheduler(
            SchedulerError::DuplicateDependency(first)
        ))
    );
    // An id from another runtime's graph (and, after reclaim, erased from
    // its own) cannot be a dependency here: a future task can never be a
    // dependency — acyclicity by construction. The foreign id is the fourth
    // task of the other graph; this graph has only ever allocated three, so
    // it never existed here (ids from separate graphs colliding is exactly
    // the two-graph defect that issue #37 removed within one runtime).
    let unknown = {
        let mut other = host();
        let mut other_adapter = Stepper::default();
        let (other_key, _other_session, tasks) =
            submit_session(&mut other, &mut other_adapter, TaskPriority::Normal);
        drive_session(&mut other, other_key, &mut other_adapter);
        other.reclaim_diffusion_sessions();
        tasks[3].as_raw()
    };
    // This graph has now allocated ids 1..=3; the foreign id is 4, which
    // never existed here.
    for _ in 0..2 {
        runtime
            .submit_task(TaskSpec::new(TaskKind::Transfer))
            .expect("plain transfer admission");
    }
    assert!(matches!(
        runtime.submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(unknown)),
        Err(ScheduledRuntimeError::Scheduler(
            SchedulerError::UnknownDependency(id)
        )) if id == unknown
    ));
}

/// G — memory/in-flight contracts survive on the shared graph: the prefetch
/// window bounds outstanding prefetches admitted through the facade, and
/// reclaiming a session bounds the shared graph's terminal records for its
/// steps while request-side payloads stay host-owned until consumed.
#[test]
fn g_prefetch_window_and_graph_bounding_survive_unification() {
    let mut runtime = host();
    // Default config: max_prefetches 2 + lookahead 1 → window 3.
    let window = 3;
    let mut admitted = Vec::new();
    for _ in 0..window {
        admitted.push(
            runtime
                .submit_task(TaskSpec::new(TaskKind::Prefetch))
                .expect("inside the prefetch window"),
        );
    }
    assert_eq!(
        runtime.submit_task(TaskSpec::new(TaskKind::Prefetch)),
        Err(ScheduledRuntimeError::Scheduler(
            SchedulerError::PrefetchWindowFull { limit: window }
        ))
    );
    // Releasing capacity requires completion through the prefetch runner.
    let prefetch_log = QueueLog::default();
    let mut prefetch_runner = QueueRunner::new(TaskKind::Prefetch, prefetch_log);
    for id in &admitted {
        assert_eq!(
            runtime.run_queue_one(&mut prefetch_runner).unwrap(),
            ExecutionOutcome::Completed(*id)
        );
    }
    runtime
        .submit_task(TaskSpec::new(TaskKind::Prefetch))
        .expect("capacity is released after completions");

    // Graph bounding: drive a session, reclaim it, and every step id is gone
    // from the shared graph (terminal records forgotten).
    let mut adapter = Stepper::default();
    let (key, _session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    let request = runtime
        .submit_request(
            RequestInput::new([3_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [],
        )
        .unwrap();
    // The host still owns the request payload until it is consumed.
    assert_eq!(runtime.pending_request_count(), 1);
    drive_session(&mut runtime, key, &mut adapter);
    let report = runtime.reclaim_diffusion_sessions();
    assert_eq!(report.reclaimed.len(), 1);
    for task in &tasks {
        assert!(
            matches!(
                runtime.task(task.as_raw()),
                Err(SchedulerError::UnknownTask(id)) if id == task.as_raw()
            ),
            "reclaimed step {:?} must be forgotten from the shared graph",
            task.as_raw()
        );
    }
    // The un-reclaimed request task survives untouched in the same graph.
    assert_eq!(runtime.task(request).unwrap().state, TaskState::Ready);
    runtime.run_one().unwrap().expect("request still runs");
    assert_eq!(runtime.pending_request_count(), 0);
}

/// A (instance identity, complementary mission) — the unified graph is one
/// `Scheduler` *instance*, not two behaviourally-similar graphs: the host
/// checks identity directly through the **public opaque token**
/// (`SharedGraphId`) and the boolean `diffusion_shares_graph()`, and the
/// identity survives session churn, execution, cancellation and reclamation.
/// No handle is reachable from here: the graph can neither be borrowed nor
/// mutated through the public API (encapsulation guard: `SharedGraphId`
/// doctest in `src/lib.rs`).
#[test]
fn a_scheduler_instance_is_shared_by_identity_and_survives_churn() {
    let mut runtime = host();
    assert!(
        runtime.diffusion_shares_graph(),
        "new() must share one graph"
    );
    let graph = runtime.graph_identity();
    assert_eq!(
        graph,
        runtime.diffusion_graph_identity(),
        "the request plane and the diffusion orchestrator must report one identity"
    );
    // A standalone orchestrator owns a private graph: the token must separate
    // it from the runtime's shared graph, so an equality here is meaningful.
    let standalone = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    assert_ne!(
        graph,
        standalone.graph_identity(),
        "a private diffusion graph must not share the runtime identity"
    );

    let mut adapter = Stepper::default();
    let (key, session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    assert!(runtime.diffusion_shares_graph(), "after session admission");
    assert_eq!(graph, runtime.graph_identity(), "identity after admission");

    // External work depends on a live step, then the session is cancelled
    // while live: the cascade must reach the dependent transfer through the
    // shared instance.
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));
    assert!(runtime.diffusion_shares_graph(), "after execution");
    assert_eq!(graph, runtime.graph_identity(), "identity after execution");
    // Depends on the last step, which is still pending: the first step is
    // already Completed and cannot be the cascade target.
    let victim = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(tasks[3].as_raw()))
        .unwrap();

    runtime.cancel_diffusion(session).unwrap();
    // Owner-driven flush of the pending terminal notification (the branch's
    // API surface; #36 adds `cancel_diffusion_with_executor` on top).
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::Idle
    ));
    assert!(
        runtime.diffusion_shares_graph(),
        "after cancellation cascade"
    );
    assert_eq!(
        graph,
        runtime.graph_identity(),
        "identity after the cancellation cascade"
    );

    runtime.reclaim_diffusion_sessions();
    assert!(runtime.diffusion_shares_graph(), "after reclamation");
    assert_eq!(
        graph,
        runtime.graph_identity(),
        "identity after reclamation"
    );
    assert_eq!(
        runtime.task(victim).unwrap().state,
        TaskState::Cancelled,
        "the transfer depended on the cancelled step in the same instance"
    );
}

/// H (no indefinite blocking / no deadlock, complementary mission) — a task
/// blocked on a transfer nobody ever runs stays blocked without trapping
/// either plane: unrelated queued work keeps executing, the request plane
/// stays responsive, and `cancel_queued` on the upstream releases the whole
/// dependent chain. There is no hidden deadlock edge: the graph is a DAG by
/// construction (a dependency must exist before admission), so a blocked
/// set always has a cancellable upstream — including a diffusion step.
#[test]
fn h_blocked_tasks_never_trap_the_planes_and_release_on_cancel() {
    let mut runtime = host();
    let mut adapter = Stepper::default();
    let (key, _session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);

    // The unrun upstream is a Prefetch: the transfer runner below cannot
    // consume it, so it stays deliberately unexecuted.
    let blocker = runtime
        .submit_task(TaskSpec::new(TaskKind::Prefetch))
        .unwrap();
    let blocked = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(blocker))
        .unwrap();
    let blocked_request_id = runtime
        .submit_request(
            RequestInput::new([9_u8]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [blocked],
        )
        .unwrap();
    let blocked_request = blocked_request_id;
    assert_eq!(runtime.task(blocked).unwrap().state, TaskState::Blocked);
    assert_eq!(
        runtime.task(blocked_request).unwrap().state,
        TaskState::Blocked
    );

    // Unrelated work keeps flowing while the blocked set waits: no plane is
    // trapped by an upstream that never runs.
    let free = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer))
        .unwrap();
    let _ = blocker;
    let queue_log = QueueLog::default();
    let mut runner = QueueRunner::new(TaskKind::Transfer, queue_log);
    assert_eq!(
        runtime.run_queue_one(&mut runner).unwrap(),
        ExecutionOutcome::Completed(free),
        "the scheduler skips blocked work and runs the free task"
    );
    assert_eq!(
        runtime.run_one().unwrap(),
        None,
        "blocked request is not run"
    );
    assert!(matches!(
        runtime.run_diffusion_one(key, &mut adapter).unwrap(),
        DiffusionRunOutcome::StepCompleted { .. }
    ));

    // Cancelling the upstream releases the dependent chain; nothing is stuck.
    runtime.cancel_queued(blocker).unwrap();
    assert_eq!(runtime.task(blocker).unwrap().state, TaskState::Cancelled);
    assert_eq!(
        runtime.task(blocked).unwrap().state,
        TaskState::Cancelled,
        "cancellation of the unrun upstream must reach the dependent transfer"
    );
    let after = runtime.run_one().unwrap();
    assert!(
        matches!(
            runtime.task(blocked_request).unwrap().state,
            TaskState::Cancelled | TaskState::Failed
        ),
        "the dependent request is released, not trapped: {:?}",
        runtime.task(blocked_request).unwrap().state
    );
    let _ = after;

    // A diffusion step is a legal dependency target for external work and a
    // cycle through it is structurally impossible: a step's dependencies are
    // fixed at admission (DiffusionPlan has no external-dependency surface),
    // and admission requires the dependency to already exist. So an
    // external → step → same-external cycle cannot be expressed at all.
    let step_dependent = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer).depends_on(tasks[3].as_raw()))
        .unwrap();
    assert_eq!(
        runtime.task(step_dependent).unwrap().state,
        TaskState::Blocked
    );
}

/// I — the #58 retention path through the **unified** graph. Retirement purges
/// the session's terminal tasks from the shared scheduler instance, so the purge
/// scope is now a cross-plane concern: it must forget exactly the ids of the
/// retired session and leave queued work of the other planes alive. A wrong
/// scope (forgetting foreign ids, or clearing the shared graph instead of the
/// session's entries) is invisible to a diffusion-only host and shows up here.
#[test]
fn i_retirement_purges_only_the_session_tasks_from_the_shared_graph() {
    let mut runtime = host();
    let mut adapter = Stepper::default();

    // Independent queued work of the request plane: no dependency on the
    // session, so nothing in its lifecycle may change when the session retires.
    let foreign_transfer = runtime
        .submit_task(TaskSpec::new(TaskKind::Transfer))
        .unwrap();
    let ready_before = runtime.ready_count_for(TaskKind::Transfer);
    assert_eq!(
        runtime.task(foreign_transfer).unwrap().state,
        TaskState::Ready
    );

    let (key, session, tasks) = submit_session(&mut runtime, &mut adapter, TaskPriority::Normal);
    drive_session(&mut runtime, key, &mut adapter);

    let retired = runtime
        .retire_diffusion_session(session)
        .unwrap()
        .expect("terminal snapshot");
    assert!(
        retired.reclaimed,
        "a completed session with no pending notification purges at once"
    );

    // The session's own step tasks are out of the shared graph, and no session
    // record or task-index entry lags behind.
    for task in &tasks {
        assert!(
            matches!(
                runtime.task(task.as_raw()),
                Err(SchedulerError::UnknownTask(_))
            ),
            "step task {:?} must be forgotten by the purge",
            task.as_raw()
        );
    }
    assert_eq!(runtime.retained_diffusion_sessions(), 0);
    assert_eq!(runtime.retained_diffusion_tasks(), 0);

    // The other plane is untouched: the same queued task, still Ready, still
    // counted, and one graph still serves both planes.
    assert_eq!(
        runtime.task(foreign_transfer).unwrap().state,
        TaskState::Ready,
        "retiring a diffusion session must not disturb queued transfer work"
    );
    assert_eq!(runtime.ready_count_for(TaskKind::Transfer), ready_before);
    assert!(
        runtime.diffusion_shares_graph(),
        "one graph survives retirement"
    );
}
