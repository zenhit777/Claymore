#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use claymore_api::{ChatMessage, FinishReason, ModelBackend, ModelDescriptor, NormalizedRequest};
    use claymore_runtime::CancellationToken;
    use claymore_model_clover::synth_checkpoint::{tiny_clover_config, SynthCloverCheckpoint};

    use crate::clover::{CloverApiBackendOptions, CloverChatTokenizer, CloverModelBackend};

    struct TestTokenizer;

    impl CloverChatTokenizer for TestTokenizer {
        fn vocab_size(&self) -> usize { 8 }
        fn eos_token_ids(&self) -> Vec<u32> { vec![] }
        fn pad_token_id(&self) -> Option<u32> { None }

        fn encode_chat(&self, system: Option<&str>, messages: &[ChatMessage])
            -> Result<Vec<u32>, String>
        {
            assert_eq!(system, None);
            assert_eq!(messages.len(), 1);
            Ok(vec![1, 2, 3])
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(format!("decoded {} tokens", tokens.len()))
        }
    }

    fn temp_dir() -> PathBuf {
        let path = std::env::temp_dir().join(format!("claymore-host-api-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn budgets() -> claymore_memory::MemoryBudgets {
        claymore_memory::MemoryBudgets {
            vram_soft_bytes: 64 * 1024 * 1024,
            vram_hard_bytes: 64 * 1024 * 1024,
            host_bytes: 64 * 1024 * 1024,
            pinned_host_bytes: 64 * 1024 * 1024,
            expert_cache_target_bytes: 64 * 1024 * 1024,
            expert_cache_max_bytes: 64 * 1024 * 1024,
        }
    }

    #[test]
    fn clover_adapter_runs_the_real_cpu_generation_host_and_returns_backend_counts() {
        let root = temp_dir();
        let config = tiny_clover_config();
        SynthCloverCheckpoint::new(&config).write(&root);
        let inventory = claymore_model_clover::CloverCheckpointInventory::inspect(&root).unwrap();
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
        ).unwrap();

        let request = NormalizedRequest {
            model: "clover-test".into(),
            system: None,
            messages: vec![ChatMessage { role: "user".into(), content: "Hello".into() }],
            max_new_tokens: 2,
        };
        let output = backend.generate(&request, &CancellationToken::new()).unwrap();
        assert_eq!(output.input_tokens, 3);
        assert!(output.output_tokens <= 2);
        assert!(output.text.starts_with("decoded "));
        if output.output_tokens == 2 {
            assert_eq!(output.finish_reason, FinishReason::Length);
        }
        fs::remove_dir_all(root).unwrap();
    }
}
