use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::rc::Rc;

use claymore_api::{
    ApiError, ChatMessage, FinishReason, GeneratedText, ModelBackend, ModelDescriptor,
    NormalizedRequest,
};
use claymore_memory::{CudaTensorMemory, EvictionPolicy, MemoryBudgets};
use claymore_model_gemma::cuda_graph::CudaGraph;
use claymore_model_gemma::{
    Checkpoint, CudaGemmaBackend, DiffusionGenerationConfig, GemmaDiffusionExecutor,
    GenerationPolicy,
};
use claymore_runtime::{
    BlockId, CancellationToken, DiffusionExecutor, DiffusionExecutorKey, DiffusionMetrics,
    DiffusionPlan, DiffusionRetiredSession, DiffusionSessionId, DiffusionSessionState,
    DiffusionStep, ExecutionContext, GenerationStrategy, RequestInput, RequestOutput,
    RuntimeConfig, ScheduledRuntime, ScheduledRuntimeMetrics,
};
use claymore_scheduler::{SchedulerConfig, TaskPriority};

/// Model-specific tokenizer boundary. The implementation must apply the
/// checkpoint's audited Gemma conversation template and use the exact
/// tokenizer vocabulary associated with the pinned model revision.
pub trait GemmaChatTokenizer {
    /// Verify the tokenizer files and chat template against this exact pinned
    /// checkpoint revision. Vocabulary-size equality alone is insufficient.
    fn validate_checkpoint(&self, root: &Path) -> Result<(), String>;
    fn vocab_size(&self) -> usize;
    fn encode_chat(
        &self,
        system: Option<&str>,
        messages: &[ChatMessage],
    ) -> Result<Vec<u32>, String>;
    fn decode(&self, tokens: &[u32]) -> Result<String, String>;
}

#[derive(Clone, Copy)]
pub struct GemmaApiBackendOptions {
    pub device_id: u32,
    pub memory_budgets: MemoryBudgets,
    pub seed: u64,
}

/// CUDA-backed DiffusionGemma adapter. It reuses one resident CudaGraph and
/// drives every request through GemmaDiffusionExecutor and the shared
/// ScheduledRuntime scheduler. Generation remains block diffusion; it is
/// not converted into an autoregressive loop.
struct DiffusionOnlyRequestStrategy;

impl GenerationStrategy for DiffusionOnlyRequestStrategy {
    fn execute(
        &mut self,
        _: &mut ExecutionContext<'_>,
        _: &RequestInput,
    ) -> Result<RequestOutput, String> {
        Err(
            "DiffusionGemma accepts block-diffusion sessions, not autoregressive compute requests"
                .to_owned(),
        )
    }
}

pub struct GemmaModelBackend<T: GemmaChatTokenizer> {
    descriptor: ModelDescriptor,
    graph: Rc<RefCell<CudaGraph>>,
    runtime: ScheduledRuntime<DiffusionOnlyRequestStrategy>,
    policy: GenerationPolicy,
    vocabulary: usize,
    tokenizer: T,
    options: GemmaApiBackendOptions,
    ready: bool,
}

impl<T: GemmaChatTokenizer> GemmaModelBackend<T> {
    /// Load and validate the pinned checkpoint, generation policy and CUDA
    /// device before exposing this model through the API catalogue.
    pub fn open_pinned(
        model_id: impl Into<String>,
        root: impl AsRef<Path>,
        tokenizer: T,
        options: GemmaApiBackendOptions,
    ) -> Result<Self, String> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err("model identifier must not be empty".to_owned());
        }
        let root = root.as_ref();
        tokenizer.validate_checkpoint(root)?;
        let checkpoint = Checkpoint::open_pinned(root).map_err(|error| error.to_string())?;
        let vocabulary = checkpoint
            .config()
            .text_config
            .as_ref()
            .and_then(|text| text.vocab_size)
            .ok_or_else(|| "Gemma checkpoint has no text vocabulary size".to_owned())?;
        if tokenizer.vocab_size() != vocabulary {
            return Err(format!(
                "Gemma tokenizer vocabulary {} does not match checkpoint vocabulary {vocabulary}",
                tokenizer.vocab_size()
            ));
        }
        let generation_path = root.join("generation_config.json");
        let generation_json = fs::read_to_string(&generation_path)
            .map_err(|error| format!("cannot read {}: {error}", generation_path.display()))?;
        let generation_config = DiffusionGenerationConfig::from_json(&generation_json)
            .map_err(|error| error.to_string())?;
        let policy =
            GenerationPolicy::from_config(&generation_config).map_err(|error| error.to_string())?;
        let memory = CudaTensorMemory::new(
            options.device_id,
            options.memory_budgets,
            EvictionPolicy::Lru,
        )
        .map_err(|error| error.to_string())?;
        let graph = Rc::new(RefCell::new(CudaGraph::new(memory, checkpoint)));
        let runtime = ScheduledRuntime::new(
            RuntimeConfig::default(),
            SchedulerConfig::default(),
            DiffusionOnlyRequestStrategy,
        )
        .map_err(|error| error.to_string())?;

        Ok(Self {
            descriptor: ModelDescriptor {
                id: model_id,
                owned_by: "claymore".to_owned(),
            },
            graph,
            runtime,
            policy,
            vocabulary,
            tokenizer,
            options,
            ready: false,
        })
    }

    /// Snapshot request-plane and diffusion scheduler telemetry.
    pub fn runtime_metrics(&self) -> ScheduledRuntimeMetrics {
        self.runtime.metrics()
    }

    pub fn diffusion_metrics(&self) -> DiffusionMetrics {
        self.runtime.diffusion_metrics()
    }

    /// Execute a real one-token request before the model is advertised by
    /// ModelRegistry. This catches device, checkpoint-weight and adapter
    /// failures before GET /v1/models claims the model is usable.
    pub fn preflight(&mut self) -> Result<(), String> {
        if self.ready {
            return Ok(());
        }
        let request = NormalizedRequest {
            model: self.descriptor.id.clone(),
            system: None,
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: "ping".to_owned(),
            }],
            max_new_tokens: 1,
        };
        self.generate(&request, &CancellationToken::new())
            .map_err(|error| error.to_string())?;
        self.ready = true;
        Ok(())
    }

    fn generation_plan(denoising_steps: u32) -> Result<DiffusionPlan, ApiError> {
        if denoising_steps == 0 {
            return Err(ApiError::ExecutionFailed);
        }
        let block = BlockId(0);
        let mut steps = Vec::with_capacity(denoising_steps as usize + 3);
        steps.push(DiffusionStep::PrepareBlock { block });
        for iteration in 0..denoising_steps {
            steps.push(DiffusionStep::Denoise { block, iteration });
        }
        steps.push(DiffusionStep::ValidateBlock { block });
        steps.push(DiffusionStep::CommitBlock { block });
        DiffusionPlan::new(steps).map_err(|_| ApiError::ExecutionFailed)
    }
}

fn is_terminal_state(state: DiffusionSessionState) -> bool {
    matches!(
        state,
        DiffusionSessionState::Completed
            | DiffusionSessionState::Failed
            | DiffusionSessionState::Cancelled
    )
}

/// Guaranteed lifecycle closure of one submitted diffusion session.
///
/// The terminal state is reached (a session still live at cleanup time is
/// cancelled through its owning executor, which delivers the terminal
/// notification synchronously), the terminal notification is delivered, and
/// the session is retired with one owner-driven retry. The executor stays
/// borrowed for the whole cleanup, so no early return on an execution error
/// can strand the session and its task records inside the runtime.
fn reclaim_submitted_diffusion_session<S, E>(
    runtime: &mut ScheduledRuntime<S>,
    session: DiffusionSessionId,
    executor_key: DiffusionExecutorKey,
    executor: &mut E,
    cleanup_drives: usize,
) -> Result<DiffusionRetiredSession, ApiError>
where
    S: GenerationStrategy,
    E: DiffusionExecutor + ?Sized,
{
    for _ in 0..cleanup_drives.max(1) {
        let snapshot = match runtime.diffusion_session(session) {
            Ok(snapshot) => snapshot,
            Err(_) => break,
        };
        if is_terminal_state(snapshot.state) {
            match runtime.diffusion_terminal_notification_pending(session) {
                Ok(false) => break,
                Ok(true) => {}
                Err(_) => break,
            }
        } else {
            // Still queued or running: owner-side cancellation flushes the
            // terminal notification, so a following retirement reclaims
            // immediately.
            if runtime
                .cancel_diffusion_with_executor(session, executor_key, executor)
                .is_ok()
            {
                continue;
            }
        }
        if runtime.run_diffusion_one(executor_key, executor).is_err() {
            break;
        }
    }
    let mut retired = runtime
        .retire_diffusion_session(session)
        .map_err(|_| ApiError::ExecutionFailed)?;
    if retired.as_ref().is_none_or(|outcome| !outcome.reclaimed) {
        // One owner-driven flush for a deferred terminal notification or a
        // retried cleanup, then retirement is attempted once more.
        let _ = runtime.run_diffusion_one(executor_key, executor);
        retired = runtime
            .retire_diffusion_session(session)
            .map_err(|_| ApiError::ExecutionFailed)?;
    }
    let retired = retired.ok_or(ApiError::ExecutionFailed)?;
    if !retired.reclaimed {
        return Err(ApiError::ExecutionFailed);
    }
    Ok(retired)
}

impl<T: GemmaChatTokenizer> ModelBackend for GemmaModelBackend<T> {
    fn descriptor(&self) -> ModelDescriptor {
        self.descriptor.clone()
    }

    fn is_available(&self) -> bool {
        self.ready
    }

    fn generate(
        &mut self,
        request: &NormalizedRequest,
        cancellation: &CancellationToken,
    ) -> Result<GeneratedText, ApiError> {
        if request.model != self.descriptor.id {
            return Err(ApiError::ModelNotFound(request.model.clone()));
        }
        if cancellation.is_cancelled() {
            return Err(ApiError::Cancelled);
        }
        let max_new_tokens = request.max_new_tokens as usize;
        if max_new_tokens == 0 || max_new_tokens > self.policy.max_new_tokens {
            return Err(ApiError::InvalidField("max_tokens"));
        }
        let prompt = self
            .tokenizer
            .encode_chat(request.system.as_deref(), &request.messages)
            .map_err(|_| ApiError::InvalidField("messages"))?;
        if prompt.is_empty()
            || prompt
                .iter()
                .any(|token| *token as usize >= self.vocabulary)
        {
            return Err(ApiError::InvalidField("messages"));
        }

        let mut policy = self.policy.clone();
        policy.max_new_tokens = max_new_tokens;
        let backend = CudaGemmaBackend::new(Rc::clone(&self.graph), prompt.clone())
            .map_err(|_| ApiError::ExecutionFailed)?;
        let mut executor = GemmaDiffusionExecutor::new(
            backend,
            policy.clone(),
            self.vocabulary,
            max_new_tokens,
            self.options.seed,
        )
        .map_err(|_| ApiError::ExecutionFailed)?
        .with_cancellation(cancellation.clone());
        let plan = Self::generation_plan(policy.max_denoising_steps)?;
        let step_count = plan.steps().len();

        let executor_key = self
            .runtime
            .register_diffusion_executor(&executor)
            .map_err(|_| ApiError::ExecutionFailed)?;
        let session = self
            .runtime
            .submit_diffusion(
                plan,
                cancellation.clone(),
                TaskPriority::Normal,
                executor_key,
            )
            .map_err(|_| ApiError::ExecutionFailed)?;

        // After submission, no error may return before the session's
        // lifecycle is closed: every failure is recorded here and the
        // guaranteed reclaim below runs regardless, with the executor
        // borrowed until cleanup is complete.
        let mut drive_error: Option<ApiError> = None;
        for _ in 0..step_count.saturating_add(2) {
            match self.runtime.diffusion_session(session) {
                Ok(snapshot) if is_terminal_state(snapshot.state) => break,
                Ok(_) => {}
                Err(_) => {
                    drive_error = Some(ApiError::ExecutionFailed);
                    break;
                }
            }
            if self
                .runtime
                .run_diffusion_one(executor_key, &mut executor)
                .is_err()
            {
                drive_error = Some(ApiError::ExecutionFailed);
                break;
            }
        }
        if drive_error.is_none() {
            let terminal = self
                .runtime
                .diffusion_session(session)
                .map(|snapshot| is_terminal_state(snapshot.state))
                .unwrap_or(false);
            if !terminal {
                drive_error = Some(ApiError::ExecutionFailed);
            }
        }

        let retired = reclaim_submitted_diffusion_session(
            &mut self.runtime,
            session,
            executor_key,
            &mut executor,
            step_count.saturating_add(2),
        )?;
        if let Some(error) = drive_error {
            return Err(error);
        }

        match retired.result.state {
            DiffusionSessionState::Cancelled => return Err(ApiError::Cancelled),
            DiffusionSessionState::Failed => return Err(ApiError::ExecutionFailed),
            DiffusionSessionState::Completed => {}
            _ => return Err(ApiError::ExecutionFailed),
        }

        let block = executor
            .committed_blocks()
            .last()
            .ok_or(ApiError::ExecutionFailed)?;
        let mut generated = block.tokens.clone();
        let eos_position = generated
            .iter()
            .position(|token| policy.eos_token_ids.contains(token));
        let output_token_count = if let Some(position) = eos_position {
            generated.truncate(position);
            position + 1
        } else {
            while generated.last() == Some(&policy.pad_token_id) {
                generated.pop();
            }
            generated.len()
        };
        let output_tokens =
            u32::try_from(output_token_count).map_err(|_| ApiError::ExecutionFailed)?;
        let input_tokens = u32::try_from(prompt.len()).map_err(|_| ApiError::ExecutionFailed)?;
        let text = self
            .tokenizer
            .decode(&generated)
            .map_err(|_| ApiError::ExecutionFailed)?;
        let finish_reason = if eos_position.is_some() || generated.len() < max_new_tokens {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Ok(GeneratedText {
            text,
            input_tokens,
            output_tokens,
            finish_reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestTokenizer;

    impl GemmaChatTokenizer for TestTokenizer {
        fn validate_checkpoint(&self, _: &Path) -> Result<(), String> {
            Ok(())
        }

        fn vocab_size(&self) -> usize {
            8
        }

        fn encode_chat(&self, _: Option<&str>, _: &[ChatMessage]) -> Result<Vec<u32>, String> {
            Ok(vec![1, 2])
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(format!("decoded {}", tokens.len()))
        }
    }

    #[test]
    fn gemma_adapter_implements_the_common_model_backend_contract() {
        fn assert_model_backend<T: ModelBackend>() {}
        assert_model_backend::<GemmaModelBackend<TestTokenizer>>();
    }

    #[test]
    fn gemma_host_uses_one_shared_scheduler_graph() {
        let runtime = ScheduledRuntime::new(
            RuntimeConfig::default(),
            SchedulerConfig::default(),
            DiffusionOnlyRequestStrategy,
        )
        .unwrap();
        assert_eq!(runtime.graph_identity(), runtime.diffusion_graph_identity());
    }

    #[test]
    fn gemma_plan_preserves_diffusion_step_semantics() {
        let plan = GemmaModelBackend::<TestTokenizer>::generation_plan(3).unwrap();
        assert_eq!(plan.steps().len(), 6);
        assert!(matches!(
            plan.steps()[0],
            DiffusionStep::PrepareBlock { block: BlockId(0) }
        ));
        assert!(matches!(
            plan.steps()[1],
            DiffusionStep::Denoise { iteration: 0, .. }
        ));
        assert!(matches!(
            plan.steps()[3],
            DiffusionStep::Denoise { iteration: 2, .. }
        ));
        assert!(matches!(
            plan.steps()[4],
            DiffusionStep::ValidateBlock { .. }
        ));
        assert!(matches!(plan.steps()[5], DiffusionStep::CommitBlock { .. }));
    }

    use claymore_runtime::{
        AdapterInstanceId, DiffusionRunOutcome, DiffusionStepError, DiffusionStepOutcome,
    };

    struct ScriptedExecutor {
        instance: AdapterInstanceId,
        fail_at: Option<usize>,
        steps: usize,
    }

    impl ScriptedExecutor {
        fn new(fail_at: Option<usize>) -> Self {
            Self {
                instance: AdapterInstanceId::new(),
                fail_at,
                steps: 0,
            }
        }
    }

    impl DiffusionExecutor for ScriptedExecutor {
        fn execute_step(
            &mut self,
            _: DiffusionStep,
        ) -> Result<DiffusionStepOutcome, DiffusionStepError> {
            self.steps += 1;
            if self.fail_at == Some(self.steps) {
                return Err("injected step failure".into());
            }
            Ok(DiffusionStepOutcome::Executed)
        }

        fn adapter_instance_id(&self) -> AdapterInstanceId {
            self.instance
        }
    }

    fn reclaim_runtime() -> ScheduledRuntime<DiffusionOnlyRequestStrategy> {
        ScheduledRuntime::new(
            RuntimeConfig::default(),
            SchedulerConfig::default(),
            DiffusionOnlyRequestStrategy,
        )
        .unwrap()
    }

    #[test]
    fn submitted_gemma_session_is_reclaimed_when_a_drive_fails() {
        let mut runtime = reclaim_runtime();
        let mut executor = ScriptedExecutor::new(None);
        let key = runtime.register_diffusion_executor(&executor).unwrap();
        let session = runtime
            .submit_diffusion(
                GemmaModelBackend::<TestTokenizer>::generation_plan(3).unwrap(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key,
            )
            .unwrap();
        // A submitted session is retained until its lifecycle is closed; a
        // post-submit execution error used to return before retirement and
        // leak it.
        assert_eq!(runtime.retained_diffusion_sessions(), 1);
        let retired =
            reclaim_submitted_diffusion_session(&mut runtime, session, key, &mut executor, 5)
                .unwrap();
        assert!(retired.reclaimed);
        assert_eq!(retired.result.state, DiffusionSessionState::Cancelled);
        assert_eq!(runtime.retained_diffusion_sessions(), 0);
        assert_eq!(runtime.retained_diffusion_tasks(), 0);

        // The runtime stays usable for the next request.
        let mut next = ScriptedExecutor::new(None);
        let key = runtime.register_diffusion_executor(&next).unwrap();
        let session = runtime
            .submit_diffusion(
                GemmaModelBackend::<TestTokenizer>::generation_plan(3).unwrap(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key,
            )
            .unwrap();
        for _ in 0..16 {
            if runtime.diffusion_session(session).unwrap().state == DiffusionSessionState::Completed
            {
                break;
            }
            runtime.run_diffusion_one(key, &mut next).unwrap();
        }
        let retired = runtime.retire_diffusion_session(session).unwrap().unwrap();
        assert!(retired.reclaimed);
        assert_eq!(retired.result.state, DiffusionSessionState::Completed);
        assert_eq!(runtime.retained_diffusion_sessions(), 0);
        assert_eq!(runtime.retained_diffusion_tasks(), 0);
    }

    #[test]
    fn failed_gemma_session_is_reclaimed() {
        let mut runtime = reclaim_runtime();
        let mut executor = ScriptedExecutor::new(Some(1));
        let key = runtime.register_diffusion_executor(&executor).unwrap();
        let session = runtime
            .submit_diffusion(
                GemmaModelBackend::<TestTokenizer>::generation_plan(3).unwrap(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key,
            )
            .unwrap();
        let outcome = runtime.run_diffusion_one(key, &mut executor).unwrap();
        assert!(matches!(outcome, DiffusionRunOutcome::StepFailed { .. }));
        // The failed session stays retained until its lifecycle is closed.
        assert_eq!(runtime.retained_diffusion_sessions(), 1);
        assert!(runtime.retained_diffusion_tasks() > 0);
        let retired =
            reclaim_submitted_diffusion_session(&mut runtime, session, key, &mut executor, 4)
                .unwrap();
        assert!(retired.reclaimed);
        assert_eq!(retired.result.state, DiffusionSessionState::Failed);
        assert_eq!(runtime.retained_diffusion_sessions(), 0);
        assert_eq!(runtime.retained_diffusion_tasks(), 0);

        // The runtime stays usable for the next request: a request that
        // failed mid-execution and was reclaimed must not strand the
        // runtime for subsequent requests.
        let mut next = ScriptedExecutor::new(None);
        let key = runtime.register_diffusion_executor(&next).unwrap();
        let session = runtime
            .submit_diffusion(
                GemmaModelBackend::<TestTokenizer>::generation_plan(3).unwrap(),
                CancellationToken::new(),
                TaskPriority::Normal,
                key,
            )
            .unwrap();
        for _ in 0..16 {
            if runtime.diffusion_session(session).unwrap().state == DiffusionSessionState::Completed
            {
                break;
            }
            runtime.run_diffusion_one(key, &mut next).unwrap();
        }
        let retired = runtime.retire_diffusion_session(session).unwrap().unwrap();
        assert!(retired.reclaimed);
        assert_eq!(retired.result.state, DiffusionSessionState::Completed);
        assert_eq!(runtime.retained_diffusion_sessions(), 0);
        assert_eq!(runtime.retained_diffusion_tasks(), 0);
    }
}
