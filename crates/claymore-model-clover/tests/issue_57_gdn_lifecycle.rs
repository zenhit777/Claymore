//! Issue #57: GDN preview/commit lifecycle contracts on the concrete CPU
//! backend, exercised through the public `CloverGraphBackend` surface with
//! the synthetic pinned-topology checkpoint. These pin the invariants the
//! causal differential relies on: preview purity, exactly-once commit,
//! bitwise equality between incremental and batched commit, block-boundary
//! independence of the state evolution, invalid-token transparency, and
//! session invalidation.

use std::fs;
use std::path::Path;

use claymore_model_clover::synth_checkpoint::{tiny_clover_config, SynthCloverCheckpoint};
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverCheckpointInventory, CloverConfig,
    CloverCpuBackend, CloverCpuBackendOptions, CloverGraphBackend,
};
use claymore_runtime::CancellationToken;

fn temp_dir(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("claymore-issue57-{name}"));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn open_backend(config: &CloverConfig, root: &Path) -> CloverCpuBackend {
    let inventory = CloverCheckpointInventory::inspect(root).unwrap();
    let hard = u64::MAX / 2;
    CloverCpuBackend::new(
        config,
        inventory,
        CloverCpuBackendOptions {
            expert_budgets: claymore_memory::MemoryBudgets {
                vram_soft_bytes: hard,
                vram_hard_bytes: hard,
                host_bytes: hard,
                pinned_host_bytes: hard,
                expert_cache_target_bytes: hard,
                expert_cache_max_bytes: hard,
            },
            eviction: claymore_memory::EvictionPolicy::Lru,
            cancellation: Some(CancellationToken::new()),
            attention_dtype: CloverAttentionDtype::F32,
        },
    )
    .unwrap()
}

fn fixture(name: &str) -> (CloverCpuBackend, std::path::PathBuf) {
    let config = tiny_clover_config();
    let root = temp_dir(name);
    SynthCloverCheckpoint::new(&config).write(&root);
    (open_backend(&config, &root), root)
}

fn activation(tokens: usize, seed: u32) -> CloverActivation {
    let values: Vec<claymore_tensor::Bf16> = (0..tokens * 4)
        .map(|index| {
            let value = ((index as u32 * 37 + seed * 101) % 17) as f32 / 16.0 - 0.5;
            claymore_tensor::Bf16::from_f32(value)
        })
        .collect();
    CloverActivation::new(tokens, 4, values).unwrap()
}

#[derive(PartialEq, Debug)]
struct GdnSnapshot {
    conv: Vec<u32>,
    ssm: Vec<u32>,
    committed: usize,
}

fn snapshot(backend: &CloverCpuBackend, layer: usize) -> GdnSnapshot {
    GdnSnapshot {
        conv: backend
            .gdn_conv_history(layer)
            .iter()
            .map(|&value| value.to_bits())
            .collect(),
        ssm: backend
            .gdn_ssm_state(layer)
            .iter()
            .map(|&value| value.to_bits())
            .collect(),
        committed: backend.gdn_committed_tokens(layer),
    }
}

/// Preview (GDN and full-attention) must never mutate clean state, not even
/// by one bit, and must never extend the KV cache.
#[test]
fn preview_leaves_clean_state_bitwise_identical() {
    let (mut backend, _root) = fixture("preview-purity");
    let input4 = activation(4, 1);
    let valid4 = [true, true, false, true];

    let before_gdn = snapshot(&backend, 0);
    let before_kv = backend.cached_kv_tokens(1);
    assert_eq!(before_gdn.committed, 0);
    assert_eq!(before_kv, 0);

    for _ in 0..3 {
        let out = backend
            .forward_gdn(0, &input4, &valid4, true)
            .expect("GDN preview");
        assert_eq!(out.tokens(), 4);
        backend
            .forward_full_attention(1, &input4, &valid4, &[], &[0, 1, 2, 3], true)
            .expect("attention preview");
    }

    assert_eq!(snapshot(&backend, 0).conv, before_gdn.conv);
    assert_eq!(snapshot(&backend, 0).ssm, before_gdn.ssm);
    assert_eq!(snapshot(&backend, 0).committed, before_gdn.committed);
    assert_eq!(backend.cached_kv_tokens(1), before_kv);
}

/// One causal `forward_gdn` advances the GDN state exactly once: the
/// committed token count increases by the number of valid tokens, the state
/// changes, and the output is the state-after-commit projection.
#[test]
fn causal_commit_advances_state_exactly_once() {
    let (mut backend, _root) = fixture("commit-once");
    let input4 = activation(4, 2);
    let all_valid = [true, true, true, true];
    let before = snapshot(&backend, 0);
    let _ = backend
        .forward_gdn(0, &input4, &all_valid, false)
        .expect("causal commit");
    let after = snapshot(&backend, 0);
    assert_eq!(after.committed, before.committed + 4);
    assert!(
        after.conv != before.conv || after.ssm != before.ssm,
        "causal commit must advance conv or ssm state"
    );

    let input2 = activation(2, 3);
    backend
        .forward_gdn(0, &input2, &[true, true], false)
        .expect("second commit");
    assert_eq!(snapshot(&backend, 0).committed, before.committed + 6);
}

/// Incremental causal commit is bitwise identical to one batched commit over
/// the same token stream — the recurrence advances token by token with no
/// batch coupling.
#[test]
fn incremental_commit_equals_batched_commit_bitwise() {
    let (mut batched, _root) = fixture("incremental-batched");
    let (mut incremental, _root2) = fixture("incremental-batched-inc");
    let tokens = [
        activation(1, 11),
        activation(1, 12),
        activation(1, 13),
        activation(1, 14),
    ];
    let joined: Vec<claymore_tensor::Bf16> = tokens
        .iter()
        .flat_map(|token| token.values().iter().copied())
        .collect();
    let joined = CloverActivation::new(4, 4, joined).unwrap();

    let batched_out = batched
        .forward_gdn(0, &joined, &[true; 4], false)
        .expect("batched commit");
    let mut incremental_out: Vec<claymore_tensor::Bf16> = Vec::new();
    for token in &tokens {
        let out = incremental
            .forward_gdn(0, token, &[true], false)
            .expect("incremental commit");
        incremental_out.extend(out.values().iter().copied());
    }
    assert_eq!(
        batched_out
            .values()
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
        incremental_out
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
        "commit outputs must be bitwise identical"
    );
    assert_eq!(snapshot(&batched, 0), snapshot(&incremental, 0));
}

/// Invalid tokens are transparent to the recurrent state: committing a valid
/// token around an invalid one is bitwise identical to committing the valid
/// tokens back to back, and committed counts only valid tokens.
#[test]
fn invalid_tokens_do_not_advance_recurrent_state() {
    let (mut with_hole, _root) = fixture("invalid-hole");
    let (mut compact, _root2) = fixture("invalid-compact");
    let t1 = activation(1, 21);
    let t2 = activation(1, 22);
    let t3 = activation(1, 23);

    with_hole
        .forward_gdn(0, &t1, &[true], false)
        .expect("commit t1");
    with_hole
        .forward_gdn(0, &t2, &[false], false)
        .expect("skip invalid t2");
    with_hole
        .forward_gdn(0, &t3, &[true], false)
        .expect("commit t3");
    compact
        .forward_gdn(0, &t1, &[true], false)
        .expect("commit t1");
    compact
        .forward_gdn(0, &t3, &[true], false)
        .expect("commit t3");

    assert_eq!(snapshot(&with_hole, 0), snapshot(&compact, 0));
    assert_eq!(with_hole.gdn_committed_tokens(0), 2);
}

/// The causal state evolution has no block-boundary coupling: splitting a
/// token stream at any point yields the same state as one call.
#[test]
fn block_boundary_does_not_change_state_evolution() {
    let (mut split, _root) = fixture("block-split");
    let (mut whole, _root2) = fixture("block-whole");
    let a = activation(2, 31);
    let b = activation(3, 32);
    let joined = {
        let mut values: Vec<claymore_tensor::Bf16> = a.values().to_vec();
        values.extend(b.values().iter().copied());
        CloverActivation::new(5, 4, values).unwrap()
    };
    split
        .forward_gdn(0, &a, &[true; 2], false)
        .expect("block 1");
    split
        .forward_gdn(0, &b, &[true; 3], false)
        .expect("block 2");
    whole
        .forward_gdn(0, &joined, &[true; 5], false)
        .expect("single block");
    assert_eq!(snapshot(&split, 0), snapshot(&whole, 0));
}

/// After `reset_session`, previews start from the clean state again: replaying
/// the same prompt after reset reproduces the fresh-backend preview bitwise.
#[test]
fn reset_session_restores_clean_preview_semantics() {
    let config = tiny_clover_config();
    let root = temp_dir("reset-preview");
    SynthCloverCheckpoint::new(&config).write(&root);
    let mut backend = open_backend(&config, &root);
    let prompt = activation(3, 41);
    let fresh = backend
        .forward_gdn(0, &prompt, &[true; 3], true)
        .expect("fresh preview");

    backend
        .forward_gdn(0, &prompt, &[true; 3], false)
        .expect("commit");
    assert_ne!(snapshot(&backend, 0).committed, 0);
    let advanced = backend
        .forward_gdn(0, &prompt, &[true; 3], true)
        .expect("preview on advanced state");
    assert_ne!(
        fresh
            .values()
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
        advanced
            .values()
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
        "preview must read the committed state"
    );

    backend.reset_session().expect("reset");
    assert_eq!(backend.gdn_committed_tokens(0), 0);
    assert!(backend.gdn_ssm_state(0).iter().all(|value| *value == 0.0));
    let after_reset = backend
        .forward_gdn(0, &prompt, &[true; 3], true)
        .expect("preview after reset");
    assert_eq!(
        fresh
            .values()
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
        after_reset
            .values()
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
        "preview after reset must equal the fresh-backend preview"
    );
}
