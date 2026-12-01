//! Synthetic CPU-only journey through M9 diffusion orchestration (issue #35).
//!
//! No GPU, no model weights, no CUDA: a deterministic fake `DiffusionExecutor`
//! stands in for a real model adapter so the whole public contract can be run
//! and read end to end:
//!
//! 1. build and validate `DiffusionPlan`s;
//! 2. register one adapter instance per session (`register_executor`);
//! 3. submit three sessions on the shared task graph (`submit`);
//! 4. drive the fair inter-session rotation (issue #33) through
//!    `ready_steps` + `run_one`, one bounded step at a time;
//! 5. observe a granted replay of a `Retryable` step failure (issue #34)
//!    without the step ever being counted twice;
//! 6. cancel a session cooperatively at a step boundary;
//! 7. read the exact metrics, then reclaim closed sessions and show that
//!    retention is bounded.
//!
//! Run with:
//!
//! ```text
//! cargo run -p claymore-runtime --example diffusion_synthetic
//! ```

use claymore_runtime::{
    AdapterInstanceId, BlockId, CancellationToken, DiffusionExecutor, DiffusionOrchestrator,
    DiffusionPlan, DiffusionRetryPolicy, DiffusionRunOutcome, DiffusionSessionId,
    DiffusionSessionState, DiffusionStep, DiffusionStepError, DiffusionStepOutcome,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

/// Deterministic stand-in for a model adapter. `transient_at` fails exactly
/// one attempt with `Retryable` (a hiccup before any lasting effect), which
/// the retry policy replays on the same scheduler task.
struct SyntheticAdapter {
    instance: AdapterInstanceId,
    transient_at: Option<usize>,
    executed: usize,
}

impl SyntheticAdapter {
    fn new(transient_at: Option<usize>) -> Self {
        Self {
            instance: AdapterInstanceId::new(),
            transient_at,
            executed: 0,
        }
    }
}

impl DiffusionExecutor for SyntheticAdapter {
    fn execute_step(
        &mut self,
        step: DiffusionStep,
    ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
        self.executed += 1;
        if self.transient_at == Some(self.executed) {
            self.transient_at = None;
            return Err(DiffusionStepError::Retryable {
                message: "synthetic transient backend hiccup".to_owned(),
            });
        }
        println!("      exec #{:<2} {}", self.executed, label(&step));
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
        // Real adapters release request-local model state here (KV cache,
        // canvas, expert residency). This one holds nothing.
        Ok(())
    }
}

fn label(step: &DiffusionStep) -> &'static str {
    match step {
        DiffusionStep::PrepareBlock { .. } => "prepare",
        DiffusionStep::Denoise { .. } => "denoise",
        DiffusionStep::ValidateBlock { .. } => "validate",
        DiffusionStep::CommitBlock { .. } => "commit",
    }
}

/// A two-block generation plan: prepare → denoise×2 → validate → commit per
/// block, in increasing block order. The plan is validated here, at build
/// time — a malformed plan never reaches the scheduler.
fn plan_two_blocks() -> DiffusionPlan {
    let mut steps = Vec::new();
    for block in [BlockId(0), BlockId(1)] {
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
    DiffusionPlan::new(steps).expect("well-formed plan")
}

fn state(name: &str, orchestrator: &DiffusionOrchestrator, id: DiffusionSessionId) {
    let snapshot = orchestrator.session(id).expect("session is retained");
    println!(
        "  {name}: {:?} ({}/{}){}",
        snapshot.state,
        snapshot.completed_steps,
        snapshot.total_steps,
        snapshot
            .error
            .as_ref()
            .map(|e| format!(" — {e}"))
            .unwrap_or_default(),
    );
}

fn main() {
    // The orchestrator owns the shared task graph. `ScheduledRuntime` offers
    // the same journey over the request-side graph (`submit_diffusion`,
    // `run_diffusion_one`, `ready_diffusion_steps`, `cancel_diffusion`); this
    // example drives the orchestrator façade directly.
    let mut orchestrator = DiffusionOrchestrator::new(SchedulerConfig::default()).unwrap();
    // Replay budget: one retryable hiccup per step is granted a replay
    // (issue #34). Zero — the default — keeps the strict first-fail semantics.
    orchestrator.set_retry_policy(DiffusionRetryPolicy {
        max_retries_per_step: 1,
    });

    println!("== 1. register adapter instances (one live key per instance) ==");
    let mut clean = SyntheticAdapter::new(None);
    let mut flaky = SyntheticAdapter::new(Some(2)); // first denoise attempt
    let mut doomed = SyntheticAdapter::new(None);
    let key_clean = orchestrator.register_executor(&clean).unwrap();
    let key_flaky = orchestrator.register_executor(&flaky).unwrap();
    let key_doomed = orchestrator.register_executor(&doomed).unwrap();

    println!("== 2. submit three sessions (whole step chain admitted up-front) ==");
    let s_clean = orchestrator
        .submit(
            plan_two_blocks(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_clean,
        )
        .unwrap();
    let s_flaky = orchestrator
        .submit(
            plan_two_blocks(),
            CancellationToken::new(),
            TaskPriority::Normal,
            key_flaky,
        )
        .unwrap();
    let doomed_token = CancellationToken::new();
    let s_doomed = orchestrator
        .submit(
            plan_two_blocks(),
            doomed_token.clone(),
            TaskPriority::Normal,
            key_doomed,
        )
        .unwrap();
    println!(
        "  admitted chains: clean={} steps, flaky={} steps, doomed={} steps (all known at submit)",
        orchestrator.session_tasks(s_clean).unwrap().len(),
        orchestrator.session_tasks(s_flaky).unwrap().len(),
        orchestrator.session_tasks(s_doomed).unwrap().len(),
    );

    println!("== 3. drive the fair rotation, one bounded step per call ==");
    let mut driven = 0_usize;
    let mut cancelled_at = None;
    let sessions = [
        (s_clean, key_clean),
        (s_flaky, key_flaky),
        (s_doomed, key_doomed),
    ];
    loop {
        let done = sessions.iter().all(|(id, _)| {
            matches!(
                orchestrator.session(*id).unwrap().state,
                DiffusionSessionState::Completed
                    | DiffusionSessionState::Failed
                    | DiffusionSessionState::Cancelled
            )
        });
        if done {
            break;
        }
        // Fairness (issue #33): take the head of the rotation and drive its
        // owning session. Each completed step re-queues the session's next
        // step at the ready-queue tail, so equal-priority sessions alternate.
        let (session, key) = match orchestrator.ready_steps().first().copied() {
            Some(head) => *sessions
                .iter()
                .find(|(id, _)| {
                    orchestrator
                        .session_tasks(*id)
                        .is_ok_and(|tasks| tasks.contains(&head))
                })
                .expect("the rotation head belongs to a live session"),
            None => {
                // The rotation is empty but a session is still running: its
                // only live task is `Running` with a granted replay pending
                // (issue #34). Driving that session resumes the same step
                // before any new selection — this is how a fair host keeps
                // progress while a replay is owed.
                *sessions
                    .iter()
                    .find(|(id, _)| {
                        !matches!(
                            orchestrator.session(*id).unwrap().state,
                            DiffusionSessionState::Completed
                                | DiffusionSessionState::Failed
                                | DiffusionSessionState::Cancelled
                        )
                    })
                    .expect("a non-terminal session is still owed a replay")
            }
        };
        driven += 1;
        // Cooperatively cancel `s_doomed` once its first block is committed:
        // the cancellation is observed at the next step boundary, never
        // mid-call.
        if session == s_doomed {
            let snapshot = orchestrator.session(session).unwrap();
            if snapshot.completed_steps == 5 && cancelled_at.is_none() {
                doomed_token.cancel();
                cancelled_at = Some(driven);
                println!("  → cancellation requested for the doomed session");
            }
        }
        let outcome = if key == key_clean {
            orchestrator.run_one(key_clean, &mut clean).unwrap()
        } else if key == key_flaky {
            orchestrator.run_one(key_flaky, &mut flaky).unwrap()
        } else {
            orchestrator.run_one(key_doomed, &mut doomed).unwrap()
        };
        match &outcome {
            DiffusionRunOutcome::StepCompleted { .. } => {}
            DiffusionRunOutcome::StepRetryScheduled {
                retries_remaining, ..
            } => println!(
                "  → Retryable failure: replay granted on the same task, {retries_remaining} left"
            ),
            DiffusionRunOutcome::SessionCompleted { .. } => println!("  → session Completed"),
            DiffusionRunOutcome::SessionCancelled { .. } => println!("  → session Cancelled"),
            DiffusionRunOutcome::StepFailed { error, .. } => {
                println!("  → session Failed: {error}");
            }
            DiffusionRunOutcome::Idle => {}
        }
    }

    println!("== 4. terminal states ==");
    state("clean ", &orchestrator, s_clean);
    state("flaky ", &orchestrator, s_flaky);
    state("doomed", &orchestrator, s_doomed);

    println!("== 5. metrics (exact, no double counting) ==");
    let metrics = orchestrator.metrics();
    println!(
        "  sessions   : submitted={} completed={} failed={} cancelled={}",
        metrics.sessions_submitted,
        metrics.sessions_completed,
        metrics.sessions_failed,
        metrics.sessions_cancelled
    );
    println!(
        "  steps      : started={} completed={} failed={} cancelled={} skipped={} retried={}",
        metrics.steps_started,
        metrics.steps_completed,
        metrics.steps_failed,
        metrics.steps_cancelled,
        metrics.steps_skipped,
        metrics.steps_retried
    );
    println!(
        "  blocks     : submitted={} completed={} pending={} rejected={}",
        metrics.blocks_submitted,
        metrics.blocks_completed,
        metrics.blocks_pending,
        metrics.blocks_rejected
    );
    println!(
        "  executor ns: prepare={} denoise={} validate={} commit={} (sum={})",
        metrics.prepare_duration_ns,
        metrics.denoise_duration_ns,
        metrics.validate_duration_ns,
        metrics.commit_duration_ns,
        metrics.execution_duration_ns
    );
    println!("  cleanups_failed={}", metrics.cleanups_failed);

    // Accounted work is exact: two finished chains executed all ten steps
    // each (the replay is real executor time but never restarts a scheduler
    // task), the doomed chain committed its first block and cancelled the
    // rest.
    assert_eq!(
        metrics.steps_started, 26,
        "scheduler task starts, replays excluded"
    );
    assert_eq!(metrics.steps_completed, 25);
    assert_eq!(metrics.steps_retried, 1);
    assert_eq!(metrics.steps_failed, 0);
    assert_eq!(metrics.steps_cancelled, 5);
    assert_eq!(metrics.blocks_completed, 5);
    assert_eq!(metrics.blocks_pending, 0);

    println!("== 6. bounded retention ==");
    println!(
        "  retained before reclaim: sessions={} tasks={}",
        orchestrator.retained_sessions(),
        orchestrator.retained_tasks()
    );
    let report = orchestrator.reclaim_closed_sessions();
    println!("  reclaimed: {:?}", report.reclaimed);
    println!(
        "  retained after reclaim: sessions={} tasks={} (deferred: {:?})",
        orchestrator.retained_sessions(),
        orchestrator.retained_tasks(),
        report.deferred_terminal_notification,
    );
    assert_eq!(orchestrator.retained_sessions(), 0);
    assert_eq!(orchestrator.retained_tasks(), 0);

    // Reclaimed identities are retired: the keys can no longer drive work.
    assert!(orchestrator.run_one(key_clean, &mut clean).is_err());
    println!(
        "== done: {} rotation-driven calls, all invariants asserted ==",
        driven
    );
}
