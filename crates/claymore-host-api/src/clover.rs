use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use claymore_api::{
    ApiError, ChatMessage, FinishReason, GeneratedText, ModelBackend, ModelDescriptor,
    NormalizedRequest,
};
use claymore_device::CpuDevice;
use claymore_host_clover::{CloverGenerationHost, CloverHostMetrics, HostSessionId, RetireOutcome};
use claymore_memory::{EvictionPolicy, MemoryBudgets};
use claymore_model_clover::{
    CloverAttentionDtype, CloverCheckpointInventory, CloverConfig, CloverCpuBackend,
    CloverCpuBackendOptions, CloverExpertCache, CloverGenerationOptions, CloverInvalidTokenPolicy,
};
use claymore_runtime::CancellationToken;
use claymore_scheduler::TaskPriority;

/// Model-specific tokenizer boundary. Implementations must apply the audited
/// Clover chat template; the generic HTTP layer deliberately does not invent
/// provider- or model-specific prompt formatting.
pub trait CloverChatTokenizer {
    /// Verify the tokenizer files and exact chat template against this pinned
    /// checkpoint revision. Vocabulary-size equality alone is insufficient.
    fn validate_checkpoint(&self, root: &Path) -> Result<(), String>;
    fn vocab_size(&self) -> usize;
    fn eos_token_ids(&self) -> Vec<u32>;
    fn pad_token_id(&self) -> Option<u32>;
    fn encode_chat(
        &self,
        system: Option<&str>,
        messages: &[ChatMessage],
    ) -> Result<Vec<u32>, String>;
    fn decode(&self, tokens: &[u32]) -> Result<String, String>;
}

#[derive(Clone, Copy)]
pub struct CloverApiBackendOptions {
    /// Budget for the shared host-side expert admission cache.
    pub cache_budgets: MemoryBudgets,
    /// Per-request CPU backend expert residency budget.
    pub expert_budgets: MemoryBudgets,
    /// Clover's generation confidence threshold. Not exposed as a provider
    /// sampling parameter because it is a model-specific diffusion control.
    pub threshold: f32,
}

impl CloverApiBackendOptions {
    pub fn cpu(cache_budgets: MemoryBudgets, expert_budgets: MemoryBudgets) -> Self {
        Self {
            cache_budgets,
            expert_budgets,
            threshold: 0.95,
        }
    }
}

/// Real Clover CPU generation adapter for the shared OpenAI/Anthropic model
/// registry. The checkpoint and host are validated once at construction;
/// request-local CPU executors are created against the same pinned inventory
/// and are driven through CloverGenerationHost/ScheduledRuntime.
pub struct CloverModelBackend<T: CloverChatTokenizer> {
    descriptor: ModelDescriptor,
    root: PathBuf,
    config: CloverConfig,
    host: CloverGenerationHost<CloverCpuBackend>,
    tokenizer: T,
    options: CloverApiBackendOptions,
    pinned: bool,
    ready: bool,
    preflight_output: Option<GeneratedText>,
}

impl<T: CloverChatTokenizer> CloverModelBackend<T> {
    /// Open the audited production Clover checkpoint. Only this constructor
    /// marks the backend as a production-pinned model.
    pub fn open_pinned(
        model_id: impl Into<String>,
        root: impl AsRef<Path>,
        tokenizer: T,
        options: CloverApiBackendOptions,
    ) -> Result<Self, String> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err("model identifier must not be empty".to_owned());
        }
        let root = root.as_ref().to_path_buf();
        tokenizer.validate_checkpoint(&root)?;
        let config_path = root.join("config.json");
        let config_json = fs::read_to_string(&config_path)
            .map_err(|error| format!("cannot read {}: {error}", config_path.display()))?;
        let config = CloverConfig::from_json(&config_json).map_err(|error| error.to_string())?;
        let inventory = CloverCheckpointInventory::inspect_pinned(&root, &config)
            .map_err(|error| error.to_string())?;
        let load_plan = inventory.load_plan().map_err(|error| error.to_string())?;
        Self::from_parts(model_id, root, config, load_plan, tokenizer, options, true)
    }

    fn from_parts(
        model_id: String,
        root: PathBuf,
        config: CloverConfig,
        load_plan: claymore_model_clover::CloverLoadPlan,
        tokenizer: T,
        options: CloverApiBackendOptions,
        pinned: bool,
    ) -> Result<Self, String> {
        if tokenizer.vocab_size() == 0 {
            return Err("Clover tokenizer vocabulary must not be empty".to_owned());
        }
        if !options.threshold.is_finite() || !(0.0..=1.0).contains(&options.threshold) {
            return Err("Clover generation threshold must be in [0, 1]".to_owned());
        }
        let cache = Rc::new(RefCell::new(
            CloverExpertCache::new(CpuDevice::new(), options.cache_budgets, EvictionPolicy::Lru)
                .map_err(|error| error.to_string())?,
        ));
        let host = CloverGenerationHost::new(&config, cache, &root, load_plan.clone())
            .map_err(|error| error.to_string())?;
        Ok(Self {
            descriptor: ModelDescriptor {
                id: model_id,
                owned_by: "claymore".to_owned(),
            },
            root,
            config,
            host,
            tokenizer,
            options,
            pinned,
            ready: false,
            preflight_output: None,
        })
    }

    /// Snapshot the host's admission, scheduler and session-lifecycle metrics.
    pub fn host_metrics(&self) -> CloverHostMetrics {
        self.host.host_metrics()
    }

    /// Execute a real one-token request before this model is advertised by
    /// ModelRegistry. This verifies the tokenizer, host, CPU executor and
    /// scheduler path together rather than treating checkpoint presence as
    /// proof of operational availability.
    pub fn preflight(&mut self) -> Result<GeneratedText, String> {
        if self.ready {
            if let Some(output) = &self.preflight_output {
                return Ok(output.clone());
            }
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
        let output = self
            .generate(&request, &CancellationToken::new())
            .map_err(|error| error.to_string())?;
        self.ready = true;
        self.preflight_output = Some(output.clone());
        Ok(output)
    }

    fn inspect_request_inventory(&mut self) -> Result<CloverCheckpointInventory, ApiError> {
        let result = if self.pinned {
            CloverCheckpointInventory::inspect_pinned(&self.root, &self.config)
        } else {
            CloverCheckpointInventory::inspect(&self.root)
        };
        result.map_err(|_| {
            self.ready = false;
            self.preflight_output = None;
            ApiError::ModelUnavailable
        })
    }

    fn generation_options(&self, max_new_tokens: usize) -> CloverGenerationOptions {
        let mut options =
            CloverGenerationOptions::greedy(max_new_tokens, self.tokenizer.vocab_size());
        let maximum_block = self.config.block_size.min(max_new_tokens.max(1));
        options.block_size = (1..=maximum_block)
            .rev()
            .find(|candidate| self.config.block_size % candidate == 0)
            .unwrap_or(1);
        options.threshold = self.options.threshold;
        options.invalid_token_policy = Some(CloverInvalidTokenPolicy::Mask);
        options.eos_token_ids = Some(self.tokenizer.eos_token_ids());
        options.pad_token_id = self.tokenizer.pad_token_id();
        options
    }

    #[cfg(test)]
    pub(crate) fn from_test_checkpoint(
        model_id: &str,
        root: &Path,
        config: CloverConfig,
        load_plan: claymore_model_clover::CloverLoadPlan,
        tokenizer: T,
        options: CloverApiBackendOptions,
    ) -> Result<Self, String> {
        Self::from_parts(
            model_id.to_owned(),
            root.to_path_buf(),
            config,
            load_plan,
            tokenizer,
            options,
            false,
        )
    }
}

/// Guaranteed lifecycle closure of one Clover host session.
///
/// A hard error after `submit` (drain or consume failure) can leave the
/// session live; closing it follows the host's only legal lifecycle order:
/// termination (owner-carrying cancellation, which delivers the terminal
/// notification synchronously), notification delivery, result consumption,
/// reclamation. Each step is best-effort — later steps no-op when the
/// session already passed that stage — and the final `retire` verdict is
/// propagated: `Ok` only when the session is closed and reclaimed.
fn reclaim_clover_session(
    host: &mut CloverGenerationHost<CloverCpuBackend>,
    session: HostSessionId,
) -> Result<RetireOutcome, ApiError> {
    let _ = host.cancel(session);
    let _ = host.deliver_terminal_notification(session);
    let _ = host.consume(session);
    host.retire(session).map_err(|_| ApiError::ExecutionFailed)
}

impl<T: CloverChatTokenizer> ModelBackend for CloverModelBackend<T> {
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
        let prompt = self
            .tokenizer
            .encode_chat(request.system.as_deref(), &request.messages)
            .map_err(|_| ApiError::InvalidField("messages"))?;
        if prompt.is_empty() {
            return Err(ApiError::InvalidField("messages"));
        }
        if request.max_new_tokens == 0 {
            return Err(ApiError::InvalidField("max_tokens"));
        }

        let inventory = self.inspect_request_inventory()?;
        let backend = match CloverCpuBackend::new(
            &self.config,
            inventory,
            CloverCpuBackendOptions {
                expert_budgets: self.options.expert_budgets,
                eviction: EvictionPolicy::Lru,
                cancellation: Some(cancellation.clone()),
                attention_dtype: CloverAttentionDtype::F32,
            },
        ) {
            Ok(backend) => backend,
            Err(_) => {
                self.ready = false;
                self.preflight_output = None;
                return Err(ApiError::ModelUnavailable);
            }
        };
        let generation = self.generation_options(request.max_new_tokens as usize);
        let session = self
            .host
            .submit(
                backend,
                prompt,
                generation,
                cancellation.clone(),
                TaskPriority::Normal,
            )
            .map_err(|_| ApiError::ExecutionFailed)?;

        // After submission, no return may happen before the session's
        // lifecycle is closed: a hard drain or consume failure is recorded
        // and the reclaim below closes the session in the host's legal
        // order before the error surfaces.
        let mut drive_error: Option<ApiError> = None;
        let mut output = None;
        match self.host.drain_all() {
            Ok(()) => match self.host.consume(session) {
                Ok(consumed) => output = Some(consumed),
                Err(_) => drive_error = Some(ApiError::ExecutionFailed),
            },
            Err(_) => drive_error = Some(ApiError::ExecutionFailed),
        }
        // `retire` closes a consumed session on the normal path; on any
        // failure the guaranteed reclaim closes and reclaims the session
        // (owner-side cancel while live → notification flush → consume →
        // retire).
        let retired = match self.host.retire(session) {
            Ok(retired) => retired,
            Err(_) => {
                if drive_error.is_none() {
                    drive_error = Some(ApiError::ExecutionFailed);
                }
                reclaim_clover_session(&mut self.host, session)?
            }
        };
        let output = output.ok_or(ApiError::ExecutionFailed)?;
        if let Some(error) = drive_error {
            return Err(error);
        }

        if cancellation.is_cancelled()
            || retired.result_state == claymore_runtime::DiffusionSessionState::Cancelled
        {
            return Err(ApiError::Cancelled);
        }
        if retired.result_state != claymore_runtime::DiffusionSessionState::Completed {
            return Err(ApiError::ExecutionFailed);
        }

        let eos_ids = self.tokenizer.eos_token_ids();
        let stopped_on_eos = output
            .generated_tokens
            .iter()
            .any(|token| eos_ids.contains(token));
        let output_tokens =
            u32::try_from(output.generated_tokens.len()).map_err(|_| ApiError::ExecutionFailed)?;
        let input_tokens =
            u32::try_from(output.prompt_tokens.len()).map_err(|_| ApiError::ExecutionFailed)?;
        let text = self
            .tokenizer
            .decode(&output.generated_tokens)
            .map_err(|_| ApiError::ExecutionFailed)?;
        let finish_reason =
            if stopped_on_eos || output.generated_tokens.len() < request.max_new_tokens as usize {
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
    use std::fs;

    use claymore_model_clover::synth_checkpoint::{tiny_clover_config, SynthCloverCheckpoint};

    struct TestTokenizer;

    impl CloverChatTokenizer for TestTokenizer {
        fn validate_checkpoint(&self, _: &Path) -> Result<(), String> {
            Ok(())
        }

        fn vocab_size(&self) -> usize {
            8
        }

        fn eos_token_ids(&self) -> Vec<u32> {
            Vec::new()
        }

        fn pad_token_id(&self) -> Option<u32> {
            None
        }

        fn encode_chat(
            &self,
            system: Option<&str>,
            messages: &[ChatMessage],
        ) -> Result<Vec<u32>, String> {
            assert_eq!(system, None);
            assert_eq!(messages.len(), 1);
            Ok(vec![1, 2, 3])
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(format!("decoded {} tokens", tokens.len()))
        }
    }

    fn budgets() -> MemoryBudgets {
        MemoryBudgets {
            vram_soft_bytes: 64 * 1024 * 1024,
            vram_hard_bytes: 64 * 1024 * 1024,
            host_bytes: 64 * 1024 * 1024,
            pinned_host_bytes: 64 * 1024 * 1024,
            expert_cache_target_bytes: 64 * 1024 * 1024,
            expert_cache_max_bytes: 64 * 1024 * 1024,
        }
    }

    #[test]
    fn clover_adapter_runs_real_cpu_generation_host_and_returns_backend_counts() {
        let root =
            std::env::temp_dir().join(format!("claymore-host-api-clover-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let config = tiny_clover_config();
        SynthCloverCheckpoint::new(&config).write(&root);
        let inventory = CloverCheckpointInventory::inspect(&root).unwrap();
        let load_plan = inventory.load_plan().unwrap();
        let options = CloverApiBackendOptions {
            cache_budgets: budgets(),
            expert_budgets: budgets(),
            threshold: 0.0,
        };
        let mut backend = CloverModelBackend::from_test_checkpoint(
            "clover-test",
            &root,
            config,
            load_plan,
            TestTokenizer,
            options,
        )
        .unwrap();

        assert!(!backend.is_available());
        let output = backend.preflight().unwrap();
        assert!(backend.is_available());
        assert_eq!(output.input_tokens, 3);
        assert!(output.output_tokens <= 1);
        assert!(output.text.starts_with("decoded "));
        if output.output_tokens == 1 {
            assert_eq!(output.finish_reason, FinishReason::Length);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_clover_session_is_reclaimed_and_host_stays_reusable() {
        let root = std::env::temp_dir().join(format!(
            "claymore-host-api-clover-failed-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let config = tiny_clover_config();
        SynthCloverCheckpoint::new(&config).write(&root);
        let load_plan = CloverCheckpointInventory::inspect(&root)
            .unwrap()
            .load_plan()
            .unwrap();
        let mut backend = CloverModelBackend::from_test_checkpoint(
            "clover-test",
            &root,
            config,
            load_plan,
            TestTokenizer,
            CloverApiBackendOptions {
                cache_budgets: budgets(),
                expert_budgets: budgets(),
                threshold: 0.0,
            },
        )
        .unwrap();

        // Admit the session exactly as generate() does, then force a hard
        // post-submit failure: retiring before the result is consumed fails
        // — the class of error a drain or consume failure produces at this
        // point, with the session still live.
        let inventory = backend.inspect_request_inventory().unwrap();
        let cpu = CloverCpuBackend::new(
            &backend.config,
            inventory,
            CloverCpuBackendOptions {
                expert_budgets: backend.options.expert_budgets,
                eviction: EvictionPolicy::Lru,
                cancellation: Some(CancellationToken::new()),
                attention_dtype: CloverAttentionDtype::F32,
            },
        )
        .unwrap();
        let session = backend
            .host
            .submit(
                cpu,
                vec![1, 2, 3],
                backend.generation_options(4),
                CancellationToken::new(),
                TaskPriority::Normal,
            )
            .unwrap();
        assert!(backend.host.retire(session).is_err());
        // The live session keeps its runtime records retained.
        assert_eq!(backend.host.retained_diffusion_sessions(), 1);
        assert!(backend.host.retained_diffusion_tasks() > 0);

        // The guarantee closes and reclaims the session.
        let retired = reclaim_clover_session(&mut backend.host, session).unwrap();
        assert!(!retired.deferred);
        assert_eq!(
            retired.result_state,
            claymore_runtime::DiffusionSessionState::Cancelled
        );
        assert_eq!(backend.host.retained_diffusion_sessions(), 0);
        assert_eq!(backend.host.retained_diffusion_tasks(), 0);

        // A fresh full request succeeds on the same host afterwards.
        let output = backend.preflight().unwrap();
        assert!(output.text.starts_with("decoded "));
        assert_eq!(backend.host.retained_diffusion_sessions(), 0);
        assert_eq!(backend.host.retained_diffusion_tasks(), 0);

        fs::remove_dir_all(root).unwrap();
    }
}
