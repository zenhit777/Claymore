//! Issue #61 — the Clover generation host end-to-end (§J.5 contract matrix).
//!
//! Every scenario runs the real Clover generation strategy
//! (`CloverDiffusionExecutor` over the real `CloverCpuBackend` and a
//! deterministic synthetic tiny checkpoint), the real `ScheduledRuntime`,
//! the explicit scheduler↔executor adapter, the real residency
//! (`CloverExpertCache<CpuDevice>` streaming real byte-range chunks from the
//! real `CloverLoadPlan`) and the bounded session lifecycle.
//!
//! Covered matrix:
//!
//! * 200 generation sessions through clean completions, queued and
//!   mid-run cancellations on both §J.5 C5 paths, forced cleanup failures
//!   with retry, all interleaved with the residency queue and admission
//!   requests (`mixed_load_200_sessions`);
//! * deferred-notification retirement: `reclaimed == false` → the result is
//!   kept → the OWNING executor is driven → the retry reclaims
//!   (`cancel_without_executor_defers_then_owner_flush_reclaims`);
//! * forced cleanup failure then retry
//!   (`forced_cleanup_failure_keeps_result_and_retries`);
//! * the prefetch task that a consuming compute task depends on
//!   (`prefetch_task_is_dependency_of_consuming_compute_task`);
//! * the C3 counters at every step, the empty batch reclaim everywhere
//!   (C1: it is called only in these tests, to assert emptiness), a second
//!   retirement returning `Err(Diffusion(UnknownSession))`, and byte-identical
//!   determinism of the strategy with and without cancellations.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use claymore_device::CpuDevice;
use claymore_host_clover::{
    CloverAdmissionSummary, CloverGenerationHost, CloverHostError, HostSessionId, QueueFailure,
    MAX_NOTIFICATION_DELIVERY_ATTEMPTS,
};
use claymore_memory::{EvictionPolicy, MemoryBudgets};
use claymore_model_clover::synth_checkpoint::{tiny_clover_config, SynthCloverCheckpoint};
use claymore_model_clover::{
    CloverActivation, CloverCheckpointInventory, CloverConfig, CloverCpuBackend,
    CloverCpuBackendOptions, CloverGenerationOptions, CloverGraphBackend, CloverInvalidTokenPolicy,
    CloverNormKind, CloverRoutingPlan,
};
use claymore_runtime::{
    CancellationToken, DiffusionError, DiffusionRunOutcome, DiffusionSessionState,
    ScheduledRuntimeError,
};
use claymore_scheduler::{ExecutionOutcome, TaskKind, TaskPriority, TaskState};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn temp_dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("claymore-m116-{name}"));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn budgets(bytes: u64) -> MemoryBudgets {
    MemoryBudgets {
        vram_soft_bytes: bytes,
        vram_hard_bytes: bytes,
        host_bytes: bytes,
        pinned_host_bytes: bytes,
        expert_cache_target_bytes: bytes,
        expert_cache_max_bytes: bytes,
    }
}

/// The shared host admission cache: a real `CloverExpertCache<CpuDevice>`.
fn shared_cache() -> Rc<RefCell<claymore_model_clover::CloverExpertCache<CpuDevice>>> {
    Rc::new(RefCell::new(
        claymore_model_clover::CloverExpertCache::new(
            CpuDevice::new(),
            budgets(4 * 1024 * 1024),
            EvictionPolicy::Lru,
        )
        .unwrap(),
    ))
}

/// Real CPU generation backend wrapped so that the terminal release
/// (`reset_session`) can be forced to fail its first N attempts (P4 retry
/// path). `on_session_end` of the Clover adapter surfaces exactly this error.
struct FailingResetBackend {
    inner: CloverCpuBackend,
    fails: usize,
    attempts: Cell<usize>,
}

impl FailingResetBackend {
    fn new(config: &CloverConfig, root: &Path, fails: usize) -> Self {
        let inventory = CloverCheckpointInventory::inspect(root).unwrap();
        let expert_bytes = (config.moe_intermediate_size * 2 * config.hidden_size
            + config.hidden_size * config.moe_intermediate_size)
            * 2;
        let shared_bytes = (3 * config.shared_expert_intermediate_size * config.hidden_size
            + config.hidden_size)
            * 2;
        let hard = expert_bytes as u64 * 8 + shared_bytes as u64;
        Self {
            inner: CloverCpuBackend::new(
                config,
                inventory,
                CloverCpuBackendOptions {
                    expert_budgets: budgets(hard),
                    eviction: EvictionPolicy::Lru,
                    cancellation: Some(CancellationToken::new()),
                    attention_dtype: claymore_model_clover::CloverAttentionDtype::F32,
                },
            )
            .unwrap(),
            fails,
            attempts: Cell::new(0),
        }
    }
}

impl CloverGraphBackend for FailingResetBackend {
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<CloverActivation, String> {
        self.inner.embed_tokens(token_ids)
    }
    fn rms_norm(
        &mut self,
        layer: usize,
        kind: CloverNormKind,
        input: &CloverActivation,
    ) -> Result<CloverActivation, String> {
        self.inner.rms_norm(layer, kind, input)
    }
    fn forward_gdn(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        self.inner.forward_gdn(layer, input, valid, preview)
    }
    fn forward_full_attention(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        valid: &[bool],
        prefix_valid: &[bool],
        positions: &[usize],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        self.inner
            .forward_full_attention(layer, input, valid, prefix_valid, positions, preview)
    }
    fn router_logits(
        &mut self,
        layer: usize,
        input: &CloverActivation,
    ) -> Result<Vec<f32>, String> {
        self.inner.router_logits(layer, input)
    }
    fn forward_moe(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        routing: &CloverRoutingPlan,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        self.inner
            .forward_moe(layer, input, routing, valid, preview)
    }
    fn final_norm(&mut self, input: &CloverActivation) -> Result<CloverActivation, String> {
        self.inner.final_norm(input)
    }
    fn lm_head(&mut self, input: &CloverActivation) -> Result<Vec<f32>, String> {
        self.inner.lm_head(input)
    }
    fn reset_session(&mut self) -> Result<(), String> {
        let attempt = self.attempts.get() + 1;
        self.attempts.set(attempt);
        if attempt <= self.fails {
            return Err("forced expert release failure".to_owned());
        }
        self.inner.reset_session()
    }
}

/// One shared host shape: real checkpoint, real strategy, real cache.
struct Fixture {
    config: CloverConfig,
    root: PathBuf,
    cache: Rc<RefCell<claymore_model_clover::CloverExpertCache<CpuDevice>>>,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let config = tiny_clover_config();
        let root = temp_dir(name);
        SynthCloverCheckpoint::new(&config).write(&root);
        Self {
            config,
            root,
            cache: shared_cache(),
        }
    }

    fn load_plan(&self) -> claymore_model_clover::CloverLoadPlan {
        CloverCheckpointInventory::inspect(&self.root)
            .unwrap()
            .load_plan()
            .unwrap()
    }

    fn host(&self) -> CloverGenerationHost<FailingResetBackend> {
        CloverGenerationHost::new(
            &self.config,
            Rc::clone(&self.cache),
            &self.root,
            self.load_plan(),
        )
        .unwrap()
    }

    fn backend(&self, fails: usize) -> FailingResetBackend {
        FailingResetBackend::new(&self.config, &self.root, fails)
    }
}

fn options(max_new_tokens: usize) -> CloverGenerationOptions {
    CloverGenerationOptions {
        max_new_tokens,
        block_size: 2,
        threshold: 0.0,
        tokenizer_vocab_size: 8,
        invalid_token_policy: Some(CloverInvalidTokenPolicy::Mask),
        ..CloverGenerationOptions::greedy(max_new_tokens, 8)
    }
}

/// Eight distinct deterministic (prompt, options) combinations.
fn prompt_for(combo: usize) -> Vec<u32> {
    let base = (combo as u32 % 5) + 1;
    vec![base, base + 1, base + 2]
}

fn max_new_for(combo: usize) -> usize {
    if combo % 2 == 0 {
        2
    } else {
        4
    }
}

fn sequence_bytes(sequence: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(sequence.len() * 4);
    for token in sequence {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    bytes
}

fn is_terminal(state: DiffusionSessionState) -> bool {
    matches!(
        state,
        DiffusionSessionState::Completed
            | DiffusionSessionState::Failed
            | DiffusionSessionState::Cancelled
    )
}

fn assert_batch_reclaim_is_empty(host: &mut CloverGenerationHost<FailingResetBackend>) {
    // C1: this batch call appears only in these tests, to assert there is
    // never anything it could have purged under the host's own retirements.
    let report = host.runtime_mut().reclaim_diffusion_sessions();
    assert!(
        report.reclaimed.is_empty() && report.deferred_terminal_notification.is_empty(),
        "the host loop must leave nothing for the batch purge: {report:?}"
    );
}

// ---------------------------------------------------------------------------
// The 200-session mixed-load lifecycle
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    Complete,
    /// §J.5 C5 preferred path, session still queued.
    CancelWithExecutorQueued,
    /// §J.5 C5 deferred path, session still queued.
    CancelDeferredQueued,
    /// Deferred path observed at a step boundary mid-run.
    CancelDeferredMidRun,
    /// Adapter-carrying cancellation mid-run.
    CancelWithExecutorMidRun,
    /// Terminal cleanup fails `fails` times, then succeeds.
    CleanupFailure(usize),
}

fn plan_for(index: usize) -> Plan {
    if index % 20 == 19 {
        Plan::CleanupFailure(1 + index % 3)
    } else if index % 20 == 13 {
        Plan::CancelWithExecutorQueued
    } else if index % 20 == 17 {
        Plan::CancelDeferredQueued
    } else if index % 25 == 7 {
        Plan::CancelDeferredMidRun
    } else if index % 25 == 22 {
        Plan::CancelWithExecutorMidRun
    } else {
        Plan::Complete
    }
}

#[test]
fn mixed_load_200_sessions() {
    let fixture = Fixture::new("200-mixed");
    let mut host = fixture.host();

    // One prefetch block staged on the residency plane, consumed by the
    // drain rounds, so generation sessions interleave with real byte-range
    // expert loads throughout the run (its compute dependency edge is proven
    // exhaustively by its own test below).
    let prefetch = host
        .stage_prefetch_block(&[(0, 0), (0, 1)], TaskPriority::Normal, [])
        .unwrap();
    let prefetch_compute = host
        .stage_block_compute(prefetch, &[(0, 0), (0, 1)], TaskPriority::Normal)
        .unwrap();

    let waves: usize = 20;
    let per_wave: usize = 10;
    let total = waves * per_wave; // 200 sessions

    let mut references: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut completed = 0_usize;
    let mut cancelled_with_executor = 0_usize;
    let mut cancelled_deferred = 0_usize;
    let mut cleanup_failures = 0_usize;
    let mut plan_steps: Option<usize> = None;

    for wave in 0..waves {
        let mut live: Vec<(HostSessionId, usize, Plan, bool)> = Vec::new();
        for slot in 0..per_wave {
            let index = wave * per_wave + slot;
            let combo = index % 8;
            let plan = plan_for(index);
            let fails = match plan {
                Plan::CleanupFailure(n) => n,
                _ => 0,
            };
            let id = host
                .submit(
                    fixture.backend(fails),
                    prompt_for(combo),
                    options(max_new_for(combo)),
                    CancellationToken::new(),
                    TaskPriority::Normal,
                )
                .unwrap();
            plan_steps = Some(
                host.adapter()
                    .plan_steps(id)
                    .expect("live session has a plan"),
            );
            live.push((id, combo, plan, false));
        }
        let plan_steps = plan_steps.expect("plan step count known");

        // Queued cancellations first: they exercise both §J.5 C5 paths before
        // a single step has run.
        for (id, _combo, plan, _) in &mut live {
            match plan {
                Plan::CancelWithExecutorQueued => host.cancel(*id).unwrap(),
                Plan::CancelDeferredQueued => host.cancel_without_executor(*id).unwrap(),
                _ => {}
            }
        }

        // Round-robin: one step per live (still non-terminal) session per
        // round, with the C3 bound checked after every single step.
        let mut rounds = 0_usize;
        loop {
            let mut pending = false;
            for (id, _combo, plan, mid_cancelled) in &mut live {
                let state = host
                    .adapter()
                    .live_state(host.runtime(), *id)
                    .expect("live session");
                if is_terminal(state) {
                    continue;
                }
                pending = true;
                if matches!(
                    plan,
                    Plan::CancelDeferredMidRun | Plan::CancelWithExecutorMidRun
                ) && !*mid_cancelled
                    && host
                        .adapter()
                        .session_snapshot(host.runtime(), *id)
                        .unwrap()
                        .completed_steps
                        >= 1
                {
                    // Mid-run cancellation: cancel once the first step has
                    // completed, so cancellation is observed at the next
                    // step boundary.
                    match plan {
                        Plan::CancelWithExecutorMidRun => host.cancel(*id).unwrap(),
                        _ => host.cancel_without_executor(*id).unwrap(),
                    }
                    *mid_cancelled = true;
                }
                match host.advance_session(*id).unwrap() {
                    // Default retry policy: `StepRetryScheduled` never fires;
                    // listed for exhaustiveness only.
                    DiffusionRunOutcome::StepCompleted { .. }
                    | DiffusionRunOutcome::StepRetryScheduled { .. }
                    | DiffusionRunOutcome::SessionCompleted { .. }
                    | DiffusionRunOutcome::SessionCancelled { .. }
                    | DiffusionRunOutcome::StepFailed { .. } => {}
                    DiffusionRunOutcome::Idle => {
                        // A cancelled/terminal session flushing its deferred
                        // notification; state inspection drives the wait.
                    }
                }
                host.assert_bounded();
                assert!(
                    host.retained_diffusion_sessions() <= host.sessions_en_attente(),
                    "retained {} > en_attente {}",
                    host.retained_diffusion_sessions(),
                    host.sessions_en_attente(),
                );
                assert!(
                    host.retained_diffusion_tasks() <= host.sessions_en_attente() * plan_steps,
                    "retained tasks {} > en_attente {} × plan steps {}",
                    host.retained_diffusion_tasks(),
                    host.sessions_en_attente(),
                    plan_steps,
                );
            }
            // Interleave one queue round with the generation rounds.
            let _ = host.drain_ready().unwrap();
            rounds += 1;
            assert!(rounds < 400, "wave {wave} failed to terminate");
            if !pending {
                break;
            }
        }

        // C2 order per session: deliver the terminal notification (owner
        // drive), consume the result, retire (C4 loop), then assert the
        // session is unknown to the host boundary.
        for (id, combo, plan, mid_cancelled) in &live {
            // A session whose notification is still owed (deferred
            // cancellation, cleanup failure) is driven by its owner first.
            let delivered = host.deliver_terminal_notification(*id).unwrap();
            assert!(
                delivered,
                "session {id:?} still owes its terminal notification"
            );
            let output = host.consume(*id).unwrap();
            let state = host
                .adapter()
                .live_state(host.runtime(), *id)
                .expect("still live until retire");
            let diffusion_id = host.diffusion_session_id(*id).expect("still live");
            let outcome = host.retire(*id).unwrap();
            assert_eq!(outcome.result_state, state);
            assert_eq!(outcome.diffusion_session, diffusion_id);
            if matches!(
                plan,
                Plan::CancelDeferredMidRun | Plan::CancelWithExecutorMidRun
            ) {
                assert!(
                    *mid_cancelled,
                    "mid-run plan never observed a completed step to cancel after"
                );
            }
            match plan {
                Plan::Complete => {
                    completed += 1;
                    assert_eq!(outcome.result_state, DiffusionSessionState::Completed);
                    assert_eq!(outcome.reclaimed_attempts, 1);
                    assert!(!outcome.deferred);
                }
                Plan::CancelWithExecutorQueued | Plan::CancelWithExecutorMidRun => {
                    cancelled_with_executor += 1;
                    assert_eq!(outcome.result_state, DiffusionSessionState::Cancelled);
                    // §J.5 C5: the adapter-carrying path delivered the
                    // notification synchronously or via the owner step, so
                    // retirement reclaims on the first attempt.
                    assert_eq!(outcome.reclaimed_attempts, 1, "{plan:?}");
                    assert!(!outcome.deferred, "{plan:?}");
                }
                Plan::CancelDeferredQueued => {
                    cancelled_deferred += 1;
                    assert_eq!(outcome.result_state, DiffusionSessionState::Cancelled);
                    // §J.5 C5 + C2: the queued cancellation deferred the
                    // notification, so the host drove the owner (the
                    // delivery step) BEFORE consuming; the retirement that
                    // follows reclaims on the first attempt.
                    assert!(!outcome.deferred, "{plan:?}");
                    assert_eq!(outcome.reclaimed_attempts, 1, "{plan:?}");
                }
                Plan::CancelDeferredMidRun => {
                    cancelled_deferred += 1;
                    assert_eq!(outcome.result_state, DiffusionSessionState::Cancelled);
                    // The owning executor observed the cancellation token at
                    // its step boundary and delivered the notification there
                    // (C5: "until a subsequent owner-driven run_diffusion_one
                    // delivers it"), so retirement reclaims directly.
                    assert!(!outcome.deferred, "{plan:?}");
                    assert_eq!(outcome.reclaimed_attempts, 1, "{plan:?}");
                }
                Plan::CleanupFailure(_fails) => {
                    cleanup_failures += 1;
                    assert_eq!(outcome.result_state, DiffusionSessionState::Completed);
                    // The cleanup failed `fails` times: each owner drive
                    // retried it until the release succeeded, so the
                    // notification was delivered before the consumption and
                    // the retirement reclaims on the first attempt.
                    assert!(!outcome.deferred, "{plan:?}");
                    assert_eq!(outcome.reclaimed_attempts, 1, "{plan:?}");
                }
            }
            // The terminal result was retrieved strictly before the purge.
            assert_eq!(outcome.result.state, outcome.result_state);
            if matches!(outcome.result_state, DiffusionSessionState::Completed) {
                // Determinism: byte-identical to the reference run of the
                // same combination, including after cancellations, deferred
                // retirements and cleanup failures interleaved around it.
                let bytes = sequence_bytes(&output.sequence());
                match references.get(combo) {
                    Some(reference) => assert_eq!(
                        &bytes, reference,
                        "session {id:?} of combo {combo} diverged from the no-cancellation reference"
                    ),
                    None => {
                        references.insert(*combo, bytes);
                    }
                }
            }
            // A second retirement of the reclaimed session is the typed
            // unknown-session error at the runtime boundary (§J.5 C4).
            let error = host
                .runtime_mut()
                .retire_diffusion_session(diffusion_id)
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    ScheduledRuntimeError::Diffusion(DiffusionError::UnknownSession(id))
                        if id == diffusion_id
                ),
                "second retire must be typed unknown-session, got {error:?}"
            );
            // Through the host boundary, the retired id is likewise unknown.
            assert!(matches!(
                host.retire(*id).unwrap_err(),
                CloverHostError::UnknownSession(_)
            ));
            host.assert_bounded();
        }

        // End of wave: everything drained, the batch purge has nothing.
        assert_eq!(host.sessions_en_attente(), 0);
        assert_eq!(host.retained_diffusion_sessions(), 0);
        assert_eq!(host.retained_diffusion_tasks(), 0);
        assert_batch_reclaim_is_empty(&mut host);
    }

    assert_eq!(
        completed + cancelled_with_executor + cancelled_deferred + cleanup_failures,
        total
    );
    assert!(cancelled_with_executor >= 10);
    assert!(cancelled_deferred >= 10);
    assert_eq!(cleanup_failures, 10);
    assert_eq!(references.len(), 8, "every combination was completed");

    // Determinism re-check after the full mixed load: fresh runs of every
    // combination still match the first reference byte-for-byte.
    for combo in 0..8 {
        let id = host
            .submit(
                fixture.backend(0),
                prompt_for(combo),
                options(max_new_for(combo)),
                CancellationToken::new(),
                TaskPriority::Normal,
            )
            .unwrap();
        while !is_terminal(host.adapter().live_state(host.runtime(), id).expect("live")) {
            host.advance_session(id).unwrap();
        }
        let output = host.consume(id).unwrap();
        let outcome = host.retire(id).unwrap();
        assert_eq!(outcome.result_state, DiffusionSessionState::Completed);
        assert_eq!(
            sequence_bytes(&output.sequence()),
            references[&combo],
            "post-load determinism broken for combo {combo}"
        );
    }

    // Final drain of the residency plane.
    while !matches!(host.run_residency_queue().unwrap(), ExecutionOutcome::Idle) {}
    let compute_state = host.residency_task(prefetch_compute).unwrap().state;
    assert!(
        matches!(
            compute_state,
            TaskState::Ready | TaskState::Running | TaskState::Completed
        ),
        "compute request state: {compute_state:?}"
    );

    // Counters: full drain returns both to zero; bounds held across the run.
    assert_eq!(host.retained_diffusion_sessions(), 0);
    assert_eq!(host.retained_diffusion_tasks(), 0);
    assert_eq!(host.sessions_en_attente(), 0);
    let metrics = host.host_metrics();
    assert_eq!(metrics.sessions_submitted, (total + 8) as u64);
    assert_eq!(
        metrics.sessions_cancelled,
        (cancelled_with_executor + cancelled_deferred) as u64
    );
    assert_eq!(
        metrics.sessions_completed,
        (completed + cleanup_failures + 8) as u64
    );
    assert!(metrics.max_retained_sessions <= per_wave + 1);
    assert!(metrics.max_retained_tasks <= (per_wave + 1) * plan_steps.unwrap());
    // Every queued-deferred cancellation (≥ 10) and every cleanup-failure
    // session (10) had its terminal notification delivered by an owner drive
    // BEFORE the consumption (C2): the cleanup sessions each needed `fails`
    // drives (fails = 1 + index % 3 over ten sessions ≡ 20 retries).
    assert!(metrics.notifications_delivered >= 20);
    assert!(metrics.notification_drives >= 30);
    assert!(host.cache().borrow().metrics().cache_misses >= 1);
}

// ---------------------------------------------------------------------------
// §J.5 C5 deferred cancellation → C4 retry
// ---------------------------------------------------------------------------

#[test]
fn cancel_without_executor_defers_then_owner_flush_reclaims() {
    let fixture = Fixture::new("cancel-deferred");
    let mut host = fixture.host();
    let id = host
        .submit(
            fixture.backend(0),
            prompt_for(0),
            options(2),
            CancellationToken::new(),
            TaskPriority::Normal,
        )
        .unwrap();
    host.cancel_without_executor(id).unwrap();
    // The session is terminal (queued cancellation reaches the safe
    // boundary), but the owning adapter has not seen on_session_end yet.
    assert_eq!(
        host.adapter().live_state(host.runtime(), id).unwrap(),
        DiffusionSessionState::Cancelled
    );
    let en_attente = host.sessions_en_attente();
    assert_eq!(host.retained_diffusion_sessions(), en_attente);

    // C2 order: the terminal notification is delivered by the owner BEFORE
    // the result is consumed. Consuming while it is still owed is refused.
    let error = host.consume(id).unwrap_err();
    assert!(
        matches!(
            error,
            CloverHostError::TerminalNotificationPending { session } if session == id
        ),
        "got {error:?}"
    );
    assert!(host.deliver_terminal_notification(id).unwrap());
    host.consume(id).unwrap();
    // Retirement now reclaims on the first attempt: the notification was
    // already delivered by the owner drive above.
    let outcome = host.retire(id).unwrap();
    assert!(!outcome.deferred);
    assert_eq!(outcome.reclaimed_attempts, 1);
    // The result survived the deferred attempts and was reclaimed at the end.
    assert_eq!(outcome.result.state, DiffusionSessionState::Cancelled);
    assert_eq!(outcome.result_state, DiffusionSessionState::Cancelled);
    assert_eq!(host.sessions_en_attente(), 0);
    assert_eq!(host.retained_diffusion_sessions(), 0);
    assert_eq!(host.retained_diffusion_tasks(), 0);
    assert_batch_reclaim_is_empty(&mut host);
}

#[test]
fn cancel_with_executor_reclaims_on_first_attempt() {
    let fixture = Fixture::new("cancel-sync");
    let mut host = fixture.host();
    let id = host
        .submit(
            fixture.backend(0),
            prompt_for(1),
            options(2),
            CancellationToken::new(),
            TaskPriority::Normal,
        )
        .unwrap();
    host.cancel(id).unwrap();
    host.consume(id).unwrap();
    let outcome = host.retire(id).unwrap();
    assert!(!outcome.deferred);
    assert_eq!(outcome.reclaimed_attempts, 1);
    assert_eq!(outcome.result_state, DiffusionSessionState::Cancelled);
    assert_batch_reclaim_is_empty(&mut host);
}

// ---------------------------------------------------------------------------
// Forced cleanup failure → retry (P4 + C4)
// ---------------------------------------------------------------------------

#[test]
fn forced_cleanup_failure_keeps_result_and_retries() {
    let fixture = Fixture::new("cleanup-failure");
    let mut host = fixture.host();
    let id = host
        .submit(
            fixture.backend(2), // the first two terminal releases fail
            prompt_for(2),
            options(2),
            CancellationToken::new(),
            TaskPriority::Normal,
        )
        .unwrap();
    while !is_terminal(host.adapter().live_state(host.runtime(), id).expect("live")) {
        match host.advance_session(id).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            // Default retry policy: `StepRetryScheduled` never fires; listed
            // for exhaustiveness only.
            DiffusionRunOutcome::StepCompleted { .. }
            | DiffusionRunOutcome::StepRetryScheduled { .. }
            | DiffusionRunOutcome::Idle
            | DiffusionRunOutcome::SessionCancelled { .. }
            | DiffusionRunOutcome::StepFailed { .. } => {}
        }
    }
    // The terminal notification is still pending: retention keeps the whole
    // session and its readable result.
    assert_eq!(host.retained_diffusion_sessions(), 1);
    // C2 order: the result cannot be consumed while the notification is owed.
    let error = host.consume(id).unwrap_err();
    assert!(
        matches!(
            error,
            CloverHostError::TerminalNotificationPending { session } if session == id
        ),
        "got {error:?}"
    );
    // The owner's cleanup fails twice before succeeding; each owner drive
    // retries it, and the notification is delivered on the third.
    assert!(host.deliver_terminal_notification(id).unwrap());
    let output = host.consume(id).unwrap();
    let outcome = host.retire(id).unwrap();
    assert!(!outcome.deferred);
    assert_eq!(outcome.reclaimed_attempts, 1);
    // A successful retry clears the recorded cleanup failure (runtime §D).
    assert_eq!(outcome.result.state, DiffusionSessionState::Completed);
    assert!(outcome.result.error.is_none(), "{:?}", outcome.result.error);
    assert_eq!(
        host.adapter().live_state(host.runtime(), id),
        None,
        "retired session leaves the host accounting"
    );
    assert_eq!(host.retained_diffusion_sessions(), 0);
    assert_eq!(host.retained_diffusion_tasks(), 0);
    // The result the host consumed is the result that was reclaimed.
    let bytes = sequence_bytes(&output.sequence());
    assert_eq!(
        bytes,
        sequence_bytes(&outcome.reclaimed_sequence),
        "the consumed result must be the reclaimed one"
    );
    assert_batch_reclaim_is_empty(&mut host);
}

// ---------------------------------------------------------------------------
// The inter-plane chain on the single shared graph (issue #37):
// diffusion commit step → transfer → prefetch → compute request
// ---------------------------------------------------------------------------

#[test]
fn diffusion_to_transfer_to_prefetch_to_compute_is_one_executable_chain() {
    let fixture = Fixture::new("inter-plane-chain");
    let mut host = fixture.host();
    let experts = vec![(0usize, 0usize), (0usize, 1usize)];

    let session = host
        .submit(
            fixture.backend(0),
            prompt_for(0),
            options(2),
            CancellationToken::new(),
            TaskPriority::Normal,
        )
        .unwrap();
    let steps = host.diffusion_session_tasks(session).unwrap();
    assert!(
        !steps.is_empty(),
        "the session's steps are known at admission"
    );
    let commit = *steps.last().unwrap();

    // The residency work waits for the producer step of the diffusion
    // session: one shared graph, one identity space.
    let transfer = host
        .stage_transfer(&experts, TaskPriority::Normal, [commit])
        .unwrap();
    let prefetch = host
        .stage_prefetch_block(&experts, TaskPriority::Normal, [transfer])
        .unwrap();
    let compute = host
        .stage_block_compute(prefetch, &experts, TaskPriority::Normal)
        .unwrap();

    // Every downstream stage is blocked while its upstream stage is pending.
    assert_eq!(
        host.residency_task(transfer).unwrap().state,
        TaskState::Blocked
    );
    assert_eq!(
        host.residency_task(prefetch).unwrap().state,
        TaskState::Blocked
    );
    assert_eq!(
        host.residency_task(compute).unwrap().state,
        TaskState::Blocked
    );
    assert_eq!(
        host.run_transfer_queue().unwrap(),
        ExecutionOutcome::Idle,
        "the transfer must stay idle while the diffusion dependency runs"
    );

    // Drive the diffusion session to its commit step: only the commit step
    // releases the transfer.
    let plan_steps = host.adapter().plan_steps(session).unwrap();
    for _ in 0..plan_steps - 1 {
        host.advance_session(session).unwrap();
        assert_eq!(
            host.residency_task(transfer).unwrap().state,
            TaskState::Blocked
        );
    }
    while !is_terminal(
        host.adapter()
            .live_state(host.runtime(), session)
            .expect("live"),
    ) {
        host.advance_session(session).unwrap();
    }
    assert_eq!(
        host.residency_task(transfer).unwrap().state,
        TaskState::Ready
    );

    // Each downstream stage becomes ready only after its upstream completes,
    // and each runs exactly once, in order.
    assert_eq!(
        host.run_transfer_queue().unwrap(),
        ExecutionOutcome::Completed(transfer)
    );
    assert_eq!(
        host.residency_task(prefetch).unwrap().state,
        TaskState::Ready
    );
    assert_eq!(
        host.run_residency_queue().unwrap(),
        ExecutionOutcome::Completed(prefetch)
    );
    assert_eq!(
        host.residency_task(compute).unwrap().state,
        TaskState::Ready
    );
    let execution = host
        .run_request_one()
        .unwrap()
        .expect("the request runs last");
    assert_eq!(execution.task_id, compute);
    assert_eq!(
        execution.report.state,
        claymore_runtime::RequestState::Completed,
        "the admission request ran on the shared graph"
    );
    assert!(host.cache().borrow().is_resident(0, 0));
    assert!(host.cache().borrow().is_resident(0, 1));

    // The session closes through the contractual path.
    assert!(host.deliver_terminal_notification(session).unwrap());
    host.consume(session).unwrap();
    let outcome = host.retire(session).unwrap();
    assert_eq!(outcome.result_state, DiffusionSessionState::Completed);
}

// ---------------------------------------------------------------------------
// The scheduler↔executor dependency edge (prefetch → compute)
// ---------------------------------------------------------------------------

#[test]
fn prefetch_task_is_dependency_of_consuming_compute_task() {
    let fixture = Fixture::new("prefetch-edge");
    let mut host = fixture.host();
    let experts = vec![(0usize, 0usize), (0usize, 1usize)];
    let load_task = host
        .stage_prefetch_block(&experts, TaskPriority::Normal, [])
        .unwrap();
    let compute_task = host
        .stage_block_compute(load_task, &experts, TaskPriority::Normal)
        .unwrap();

    // The consuming Compute task declares the prefetch task as dependency
    // (TaskSpec::depends_on on the TaskId returned by submit_block).
    let compute = host.residency_task(compute_task).unwrap();
    assert_eq!(compute.kind, TaskKind::Compute);
    assert_eq!(compute.dependencies, vec![load_task]);
    assert_eq!(compute.state, TaskState::Blocked);
    // The scheduler refuses to start the consuming compute task while the
    // prefetch dependency is still queued.
    assert_eq!(host.try_start_block_compute(), None);

    // The prefetch payload is the real byte-range chunk tasks of the two
    // declared experts, and the executor streams them through the shared
    // real cache.
    let (chunks, bytes) = host.adapter().queue_payload(load_task).unwrap();
    assert!(
        chunks >= experts.len() * 2,
        "byte-range chunk tasks: {chunks}"
    );
    assert!(bytes > 0);
    assert!(!host.cache().borrow().is_resident(0, 0));
    assert_eq!(
        host.run_residency_queue().unwrap(),
        ExecutionOutcome::Completed(load_task)
    );
    assert!(host.cache().borrow().is_resident(0, 0));
    assert!(host.cache().borrow().is_resident(0, 1));

    // Now the consuming compute task is Ready — and only now.
    assert_eq!(
        host.residency_task(load_task).unwrap().state,
        TaskState::Completed
    );
    assert_eq!(
        host.residency_task(compute_task).unwrap().state,
        TaskState::Ready
    );
    assert_eq!(host.try_start_block_compute(), Some(compute_task));
}

// ---------------------------------------------------------------------------
// Transfer queue plane: typed unknown-task error, discard releases payload
// ---------------------------------------------------------------------------

#[test]
fn transfer_queue_executes_chunks_and_types_unknown_tasks() {
    let fixture = Fixture::new("transfer-queue");
    let mut host = fixture.host();
    let task = host
        .stage_transfer(&[(1, 2)], TaskPriority::Normal, [])
        .unwrap();
    let (chunks, bytes) = host.adapter().queue_payload(task).unwrap();
    assert!(chunks > 0 && bytes > 0);
    assert_eq!(
        host.run_transfer_queue().unwrap(),
        ExecutionOutcome::Completed(task)
    );
    assert!(host.cache().borrow().is_resident(1, 2));

    // A queued task the adapter never received a payload for: typed error,
    // surfaced through the scheduler's Failed outcome.
    let ghost = host
        .runtime_mut()
        .submit_task(claymore_scheduler::TaskSpec::new(TaskKind::Transfer))
        .unwrap();
    assert_eq!(
        host.run_transfer_queue().unwrap(),
        ExecutionOutcome::Failed {
            task_id: ghost,
            reason: format!("queue task {ghost:?} is not owned by this host adapter"),
        }
    );
    assert_eq!(
        host.take_queue_failures(),
        vec![QueueFailure::UnknownTask(ghost)]
    );

    // Cancellation releases the registered payload through `discard`.
    let doomed = host
        .stage_transfer(&[(1, 3)], TaskPriority::Normal, [])
        .unwrap();
    assert!(host.adapter().queue_payload(doomed).is_some());
    host.runtime_mut().cancel_queued(doomed).unwrap();
    // The prune of cancelled ids happens on the next queue poll.
    assert!(matches!(
        host.run_transfer_queue().unwrap(),
        ExecutionOutcome::Idle | ExecutionOutcome::Completed(_)
    ));
    assert!(host.adapter().queue_payload(doomed).is_none());
}

// ---------------------------------------------------------------------------
// Request plane: the real Clover residency-admission strategy
// ---------------------------------------------------------------------------

#[test]
fn admission_requests_run_real_residency_on_the_request_plane() {
    let fixture = Fixture::new("admission");
    let mut host = fixture.host();
    let experts = vec![1usize, 2, 3];
    let _task = host
        .submit_admission(0, &experts, TaskPriority::Normal)
        .unwrap();
    let execution = host.run_request_one().unwrap().expect("one request ran");
    let summary =
        CloverAdmissionSummary::decode(&execution.report.output.as_ref().unwrap().payload).unwrap();
    assert_eq!(summary.declared_experts, experts.len());
    assert_eq!(summary.admitted_experts, experts.len());
    assert!(
        summary.chunk_tasks >= experts.len(),
        "chunks: {:?}",
        summary.chunk_tasks
    );
    assert!(summary.planned_bytes > 0);
    assert_eq!(summary.cache_misses, experts.len() as u64);
    assert_eq!(summary.bytes_transferred, summary.planned_bytes);
    for expert in &experts {
        assert!(host.cache().borrow().is_resident(0, *expert));
    }

    // Second admission of the same experts: real cache hits, zero transfer.
    host.submit_admission(0, &experts, TaskPriority::Normal)
        .unwrap();
    let second = host.run_request_one().unwrap().expect("second request ran");
    let summary2 =
        CloverAdmissionSummary::decode(&second.report.output.as_ref().unwrap().payload).unwrap();
    assert_eq!(summary2.cache_hits, experts.len() as u64);
    assert_eq!(summary2.cache_misses, 0);
    assert_eq!(summary2.bytes_transferred, 0);

    // Bad payload reaches the runtime as a failed strategy, not a panic.
    host.runtime_mut()
        .submit_request(
            claymore_runtime::RequestInput::new(vec![1u8, 2, 3]),
            CancellationToken::new(),
            TaskPriority::Normal,
            [],
        )
        .unwrap();
    let failed = host
        .run_request_one()
        .unwrap()
        .expect("bad payload request ran");
    assert_eq!(
        failed.report.state,
        claymore_runtime::RequestState::Failed,
        "malformed admission payload must fail the request"
    );
}

// ---------------------------------------------------------------------------
// Host misuse stays typed (C2 order enforcement)
// ---------------------------------------------------------------------------

#[test]
fn consume_before_terminal_and_retire_before_consume_are_typed() {
    let fixture = Fixture::new("misuse");
    let mut host = fixture.host();
    let id = host
        .submit(
            fixture.backend(0),
            prompt_for(3),
            options(4),
            CancellationToken::new(),
            TaskPriority::Normal,
        )
        .unwrap();
    // Not terminal yet.
    let error = host.consume(id).unwrap_err();
    assert!(
        matches!(error, CloverHostError::NotTerminal { .. }),
        "got {error:?}"
    );
    // Terminal but not consumed.
    while !is_terminal(host.adapter().live_state(host.runtime(), id).expect("live")) {
        host.advance_session(id).unwrap();
    }
    let error = host.retire(id).unwrap_err();
    assert!(
        matches!(error, CloverHostError::ResultNotConsumed(_)),
        "got {error:?}"
    );
    host.consume(id).unwrap();
    let outcome = host.retire(id).unwrap();
    assert_eq!(outcome.result_state, DiffusionSessionState::Completed);
    assert_eq!(host.host_metrics().sessions_completed, 1);
    assert_eq!(host.host_metrics().sessions_submitted, 1);
}

/// C2 metric accounting under **permanent** cleanup failure.
///
/// `deliver_terminal_notification` spends its whole owner-drive budget retrying
/// the owner's cleanup. When the budget is exhausted and the notification is
/// *still* owed, the call reports `false` — so `notifications_delivered` must
/// stay untouched, otherwise the counter would claim a contract-C2 delivery that
/// never happened while the very same call says the opposite. The drives really
/// performed stay accounted in `notification_drives`: they are the evidence of
/// the retries.
#[test]
fn exhausted_notification_delivery_budget_is_not_counted_as_delivered() {
    let fixture = Fixture::new("notification-budget-exhaustion");
    let mut host = fixture.host();
    // Every terminal release fails, so the owner cleanup can never flush the
    // notification and the budget is guaranteed to be exhausted.
    let id = host
        .submit(
            fixture.backend(usize::MAX),
            prompt_for(2),
            options(2),
            CancellationToken::new(),
            TaskPriority::Normal,
        )
        .unwrap();
    let mut steps = 0_usize;
    while !is_terminal(host.adapter().live_state(host.runtime(), id).expect("live")) {
        assert!(
            steps < 512,
            "the session must reach a terminal state well within the drive budget"
        );
        match host.advance_session(id).unwrap() {
            DiffusionRunOutcome::SessionCompleted { .. } => break,
            // Default retry policy: `StepRetryScheduled` never fires; listed
            // for exhaustiveness only.
            DiffusionRunOutcome::StepCompleted { .. }
            | DiffusionRunOutcome::StepRetryScheduled { .. }
            | DiffusionRunOutcome::Idle
            | DiffusionRunOutcome::SessionCancelled { .. }
            | DiffusionRunOutcome::StepFailed { .. } => {}
        }
        steps += 1;
    }
    let before = host.host_metrics();

    // A single call already consumes the whole budget: MAX attempts, no delivery.
    assert!(
        !host.deliver_terminal_notification(id).unwrap(),
        "an owner cleanup that never succeeds cannot deliver the notification"
    );

    // Contract C2 order untouched: the notification is still owed, the result is
    // still retained and consumption is still refused.
    assert!(
        matches!(
            host.consume(id).unwrap_err(),
            CloverHostError::TerminalNotificationPending { session } if session == id
        ),
        "the notification must still be pending after exhaustion"
    );
    assert_eq!(host.retained_diffusion_sessions(), 1);

    // The defect this test pins: a delivery that failed must not be counted.
    let after = host.host_metrics();
    assert_eq!(
        after.notifications_delivered, before.notifications_delivered,
        "notifications_delivered must not move when the budget is exhausted without \
         delivering: {} -> {}",
        before.notifications_delivered, after.notifications_delivered
    );
    // The exhausted budget stays visible as real work performed.
    assert_eq!(
        after.notification_drives,
        before.notification_drives + MAX_NOTIFICATION_DELIVERY_ATTEMPTS as u64,
        "notification_drives must account every drive actually attempted"
    );
}
