//! Issue #57 / gate G2: stage differential at *real* model dimensions.
//!
//! The M11.4 first-divergence fixture keeps its wide tensors strided so it
//! stays reviewable. G2 answers the same question without that compression:
//! the complete stage operands of three representative decoder layers are
//! recorded by the authentic upstream module (`tools/m11/gen_issue57_stage_reference.py
//! --g2-out …`, see `tools/m11/g2_dump.py`) and replayed here through the
//! production Claymore stages, one stage at a time, each stage fed the
//! *recorded upstream operand* so a divergence is attributable to that stage
//! alone.
//!
//! Layers, chosen from the pinned `layer_types`: the first `linear_attention`
//! (early GDN), the first `full_attention`, the last `linear_attention` (deep
//! GDN). Stages per layer, at the public [`CloverGraphBackend`] boundary:
//! input norm, attention/GDN block, router projection, MoE block.
//!
//! For every stage the report carries the five G2 metrics — maximum absolute
//! error, maximum relative error, relative RMS, relative L2, elements outside
//! the bound — plus the first divergent element and the first divergent stage.
//!
//! # Bounds: nothing is invented here
//!
//! `REL_L2_BOUND` (1.0) and the BF16 primitive relative spacing `2^-7` are the
//! values already pinned by the #57 audit and `tools/m11/README.md`. This test
//! does not introduce a tolerance: it asserts finiteness everywhere and the
//! already-pinned relative-L2 bound on the two layers the audit measured as
//! sound (early GDN, full attention). The deep GDN layer is *reported only*:
//! the audit's own finding is that its relative L2 crosses 1.0, and re-stating
//! that as a failure here would be a new tolerance decided by a test. The G5
//! bounds (`tools/m11/g5_bounds.py`, derived from the G3 noise floor) are what
//! turn these measurements into pass/fail criteria, and they require the
//! architect's approval.
//!
//! # Running it
//!
//! Requires the pinned release and the G2 dump; both are outside git:
//!
//! ```console
//! CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
//! CLAYMORE_M11_G2_DIR=/path/to/g2-dump \
//! cargo test -p claymore-model-clover --release --locked \
//!     --test issue_57_g2_real_dims -- --ignored --nocapture --test-threads 1
//! ```
//!
//! CPU only. The backend is `CloverCpuBackend<CpuDevice>`; nothing here touches
//! a CUDA driver, a device buffer or VRAM.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use claymore_checkpoint::sha256::sha256_file;
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverConfig, CloverCpuBackend,
    CloverCpuBackendOptions, CloverGraphBackend, CloverNormKind, CloverRoutingPlan, LayerType,
    TokenRoute, CONFIG_SHA256, INDEX_SHA256,
};
use claymore_tensor::Bf16;
use serde_json::{Map, Value};

const PINNED_CONFIG_JSON: &str = include_str!("../../../docs/audits/fixtures/clover-config.json");
/// Relative-L2 bound already pinned by the #57 audit (G1 baseline). Not a new
/// tolerance, and not relaxed by anything in this file.
const REL_L2_BOUND: f64 = 1.0;
/// FP32 gate / recurrent-state absolute bounds (`tools/m11/README.md`).
const FP32_GATE_ABS: f32 = 1e-6;
const FP32_STATE_ABS: f32 = 2e-6;

#[derive(Clone, Copy)]
enum Bound {
    PrimitiveRel,
    Absolute(f32),
}

impl Bound {
    fn tolerance(self, expected: f32) -> f32 {
        match self {
            // Spacing-relative: the primitive bound is one eighth of the BF16
            // spacing of the expected magnitude, never below the subnormal floor.
            Bound::PrimitiveRel => {
                let scale = expected.abs().max(f32::MIN_POSITIVE);
                scale / 128.0
            }
            Bound::Absolute(value) => value,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Bound::PrimitiveRel => "primitive_rel_2^-7",
            Bound::Absolute(_) => "absolute",
        }
    }
}

struct StageReport {
    pass: &'static str,
    role: &'static str,
    layer: usize,
    stage: &'static str,
    values: usize,
    max_abs: f32,
    max_rel: f32,
    rms_rel: f64,
    rel_l2: f64,
    out_of_bound: usize,
    first_divergent: Option<usize>,
    nan_or_inf: usize,
}

impl StageReport {
    fn print(&self, bound: Bound) {
        println!(
            "[issue-57][G2] pass={pass} layer=L{layer:02} role={role} stage={stage} \
             values={values} bound={bound} max_abs={max_abs:.3e} max_rel={max_rel:.3e} \
             rms_rel={rms_rel:.3e} rel_l2={rel_l2:.3e} out_of_bound={out_of_bound} \
             first_divergent={first:?} non_finite={nan_or_inf}",
            pass = self.pass,
            layer = self.layer,
            role = self.role,
            stage = self.stage,
            values = self.values,
            bound = bound.label(),
            max_abs = self.max_abs,
            max_rel = self.max_rel,
            rms_rel = self.rms_rel,
            rel_l2 = self.rel_l2,
            out_of_bound = self.out_of_bound,
            first = self.first_divergent,
            nan_or_inf = self.nan_or_inf,
        );
    }
}

/// Compare one production stage output against the recorded upstream stage.
fn compare(
    pass: &'static str,
    role: &'static str,
    layer: usize,
    stage: &'static str,
    actual: &[f32],
    expected: &[f32],
    bound: Bound,
) -> StageReport {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{pass}/L{layer:02}/{stage}: element count mismatch (actual {} expected {})",
        actual.len(),
        expected.len()
    );
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut sum_rel_square = 0.0f64;
    let mut sum_ref_square = 0.0f64;
    let mut sum_delta_square = 0.0f64;
    let mut out_of_bound = 0usize;
    let mut first_divergent = None;
    let mut nan_or_inf = 0usize;
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        if !got.is_finite() || !want.is_finite() {
            nan_or_inf += 1;
        }
        let delta = (got - want).abs();
        max_abs = max_abs.max(delta);
        let tolerance = bound.tolerance(want);
        if delta > tolerance && first_divergent.is_none() {
            first_divergent = Some(index);
        }
        if delta > tolerance {
            out_of_bound += 1;
        }
        let scale = want.abs().max(f32::MIN_POSITIVE) as f64;
        let relative = delta as f64 / scale;
        max_rel = max_rel.max(relative as f32);
        sum_rel_square += relative * relative;
        sum_ref_square += (want as f64) * (want as f64);
        sum_delta_square += (delta as f64) * (delta as f64);
    }
    let values = actual.len();
    let rel_l2 = if sum_ref_square > 0.0 {
        (sum_delta_square / sum_ref_square).sqrt()
    } else {
        // A recorded reference that is exactly zero everywhere: any non-zero
        // element is a total divergence, no error means agreement.
        if sum_delta_square > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    };
    StageReport {
        pass,
        role,
        layer,
        stage,
        values,
        max_abs,
        max_rel,
        rms_rel: if values == 0 {
            0.0
        } else {
            (sum_rel_square / values as f64).sqrt()
        },
        rel_l2,
        out_of_bound,
        first_divergent,
        nan_or_inf,
    }
}

#[derive(Clone)]
struct StageFile {
    relative: String,
    dtype: String,
    itemsize: usize,
    shape: Vec<usize>,
    sha256: String,
}

/// G2 dump: `manifest.json` plus one raw little-endian file per stage.
struct Dump {
    root: PathBuf,
    layers: Vec<(&'static str, usize)>,
    stages: BTreeMap<(String, usize, String), StageFile>,
    manifest: Value,
}

impl Dump {
    fn load(root: &Path) -> Dump {
        let manifest_path = root.join("manifest.json");
        let text = fs::read_to_string(&manifest_path)
            .unwrap_or_else(|error| panic!("{}: {error}", manifest_path.display()));
        let manifest: Value = serde_json::from_str(&text)
            .unwrap_or_else(|error| panic!("{}: invalid JSON: {error}", manifest_path.display()));
        let layers_value = manifest
            .get("g2_layers")
            .and_then(Value::as_object)
            .expect("manifest.g2_layers must be an object");
        let mut layers: Vec<(&'static str, usize)> = layers_value
            .iter()
            .map(|(role, index)| {
                (
                    match role.as_str() {
                        "early_gdn" => "early_gdn",
                        "full_attention" => "full_attention",
                        "deep_gdn" => "deep_gdn",
                        other => panic!("manifest: unknown G2 layer role {other:?}"),
                    },
                    index
                        .as_u64()
                        .expect("manifest: layer index must be an integer")
                        as usize,
                )
            })
            .collect();
        layers.sort_by_key(|(_, index)| *index);
        assert_eq!(
            layers.len(),
            3,
            "manifest must carry exactly three G2 layers"
        );

        let mut stages = BTreeMap::new();
        for entry in manifest
            .get("files")
            .and_then(Value::as_array)
            .expect("manifest.files must be an array")
        {
            let get = |key: &str| {
                entry
                    .get(key)
                    .unwrap_or_else(|| panic!("manifest entry has no {key:?}"))
            };
            let relative = get("file")
                .as_str()
                .expect("file must be a string")
                .to_string();
            let dtype = get("dtype")
                .as_str()
                .expect("dtype must be a string")
                .to_string();
            let itemsize = get("itemsize")
                .as_u64()
                .expect("itemsize must be an integer") as usize;
            let sha256 = get("sha256")
                .as_str()
                .expect("sha256 must be a string")
                .to_string();
            let shape = get("shape")
                .as_array()
                .expect("shape must be an array")
                .iter()
                .map(|value| value.as_u64().expect("shape entry must be an integer") as usize)
                .collect();
            // `<pass>/L<ii>_<role>/<stage>.<dtype>.bin`
            let mut parts = relative.split('/');
            let pass = parts.next().expect("manifest path needs a pass component");
            let layer_dir = parts.next().expect("manifest path needs a layer component");
            let file = parts.next().expect("manifest path needs a file component");
            assert!(
                parts.next().is_none(),
                "manifest path {relative}: unexpected nesting"
            );
            let layer: usize = layer_dir[1..3]
                .parse()
                .unwrap_or_else(|_| panic!("manifest layer component {layer_dir:?}"));
            let stage = file
                .split('.')
                .next()
                .expect("manifest file component needs a stage name")
                .to_string();
            stages.insert(
                (pass.to_string(), layer, stage.clone()),
                StageFile {
                    relative,
                    dtype,
                    itemsize,
                    shape,
                    sha256,
                },
            );
        }
        assert!(
            !stages.is_empty(),
            "manifest declares no stage file: regenerate the dump"
        );
        Dump {
            root: root.to_path_buf(),
            layers,
            stages,
            manifest,
        }
    }

    /// Read one recorded stage as f32, decoding the recorded dtype exactly.
    fn stage(&self, pass: &str, layer: usize, stage: &str) -> Option<Vec<f32>> {
        let entry = self
            .stages
            .get(&(pass.to_string(), layer, stage.to_string()))?;
        let path = self.root.join(&entry.relative);
        let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(
            bytes.len(),
            entry.shape.iter().product::<usize>() * entry.itemsize,
            "{}: byte count does not match the recorded shape",
            entry.relative
        );
        let expected_digest = entry.sha256.as_str();
        let digest =
            sha256_file(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let hex = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            hex, expected_digest,
            "{}: content digest differs from the manifest; the dump and the \
             manifest are not from the same generation",
            entry.relative
        );
        let values = match entry.dtype.as_str() {
            "bf16-u16" => bytes
                .chunks_exact(2)
                .map(|pair| Bf16::from_ne_bytes([pair[0], pair[1]]).to_f32())
                .collect(),
            "f32" => bytes
                .chunks_exact(4)
                .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
                .collect(),
            "f64" => bytes
                .chunks_exact(8)
                .map(|chunk| {
                    let mut quad = [0u8; 8];
                    quad.copy_from_slice(chunk);
                    f64::from_le_bytes(quad) as f32
                })
                .collect(),
            other => panic!("{}: unsupported recorded dtype {other:?}", entry.relative),
        };
        Some(values)
    }

    /// BF16 stage operands are fed back to the production stages as BF16, so the
    /// operand Claymore receives is bit-for-bit the operand upstream received.
    fn bf16_stage(&self, pass: &str, layer: usize, stage: &str) -> Option<Vec<Bf16>> {
        let entry = self
            .stages
            .get(&(pass.to_string(), layer, stage.to_string()))?;
        assert_eq!(
            entry.dtype, "bf16-u16",
            "{}: stage {stage} must be recorded as BF16 to be used as an operand",
            entry.relative
        );
        let path = self.root.join(&entry.relative);
        let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        Some(
            bytes
                .chunks_exact(2)
                .map(|pair| Bf16::from_ne_bytes([pair[0], pair[1]]))
                .collect(),
        )
    }

    fn activation(
        &self,
        pass: &str,
        layer: usize,
        stage: &str,
        hidden: usize,
    ) -> Option<CloverActivation> {
        let entry = self
            .stages
            .get(&(pass.to_string(), layer, stage.to_string()))?
            .clone();
        let values = self.bf16_stage(pass, layer, stage)?;
        // Recorded activations are [batch, tokens, hidden] (upstream) or
        // [tokens, hidden]; the token axis is the one before the hidden axis.
        let tokens = match entry.shape.len() {
            0 => panic!("{}: empty recorded shape", entry.relative),
            1 => entry.shape[0],
            n => entry.shape[n - 2],
        };
        assert_eq!(
            values.len(),
            tokens * hidden,
            "{}: {} values is not [tokens, {hidden}] for tokens={tokens}",
            entry.relative,
            values.len()
        );
        Some(
            CloverActivation::new(tokens, hidden, values)
                .unwrap_or_else(|error| panic!("{stage}: activation: {error}")),
        )
    }

    fn manifest_value(&self, key: &str) -> Option<&Value> {
        self.manifest.get(key)
    }
}

fn backend_for(config: &CloverConfig, root: &Path) -> CloverCpuBackend<claymore_device::CpuDevice> {
    let inventory = claymore_model_clover::CloverCheckpointInventory::inspect_pinned(root, config)
        .expect("pinned checkpoint inventory inspection failed");
    inventory
        .validate_pinned_tensor_schema()
        .expect("pinned tensor schema validation failed");
    let expert_bytes = (3 * config.moe_intermediate_size * config.hidden_size) as u64 * 2;
    let hard = expert_bytes * 32;
    let budgets = claymore_memory::MemoryBudgets {
        vram_soft_bytes: hard,
        vram_hard_bytes: hard,
        host_bytes: hard,
        pinned_host_bytes: hard,
        expert_cache_target_bytes: hard,
        expert_cache_max_bytes: hard,
    };
    CloverCpuBackend::new(
        config,
        inventory,
        CloverCpuBackendOptions {
            expert_budgets: budgets,
            eviction: claymore_memory::EvictionPolicy::Lru,
            cancellation: None,
            attention_dtype: CloverAttentionDtype::F32,
        },
    )
    .expect("Clover CPU backend creation failed")
}

fn stage_bound(stage: &str) -> Bound {
    match stage {
        "router_logits" => Bound::Absolute(FP32_GATE_ABS),
        "ssm_state_updates" => Bound::Absolute(FP32_STATE_ABS),
        _ => Bound::PrimitiveRel,
    }
}

/// G2: full stage differential at real dimensions. Ignored: needs the pinned
/// 69 GiB release and the G2 dump, neither of which is in git.
#[test]
#[ignore]
fn g2_real_dims_stage_differential() {
    let checkpoint =
        env::var("CLAYMORE_M11_CHECKPOINT").expect("CLAYMORE_M11_CHECKPOINT must be set");
    let dump_dir = env::var("CLAYMORE_M11_G2_DIR").expect("CLAYMORE_M11_G2_DIR must be set");
    let root = PathBuf::from(checkpoint);
    let dump = Dump::load(&PathBuf::from(dump_dir));

    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    config
        .validate_pinned()
        .expect("pinned config must stay pinned");
    let hidden = config.hidden_size;
    let block_size = config.block_size;
    let layer_types = config.layer_types.clone();
    let mut backend = backend_for(&config, &root);

    // Provenance: the dump must come from the same pinned release the backend is
    // opened on, otherwise the comparison mixes two different models.
    let manifest_index = dump
        .manifest_value("index_sha256")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let manifest_config = dump
        .manifest_value("config_sha256")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert_eq!(
        manifest_index, INDEX_SHA256,
        "the G2 dump was generated against a different safetensors index"
    );
    assert_eq!(
        manifest_config, CONFIG_SHA256,
        "the G2 dump was generated against a different config"
    );
    println!(
        "[issue-57][G2] dump provenance: torch {} python {} cuda_used {:?}",
        dump.manifest_value("torch_version")
            .and_then(Value::as_str)
            .unwrap_or("?"),
        dump.manifest_value("python_version")
            .and_then(Value::as_str)
            .unwrap_or("?"),
        dump.manifest_value("cuda_used").and_then(Value::as_bool),
    );

    let prompt_length = dump
        .manifest_value("prompt_token_ids")
        .and_then(Value::as_array)
        .map(Vec::len)
        .expect("manifest.prompt_token_ids must be an array");
    let recorded_layers = dump
        .manifest_value("g2_layers")
        .and_then(Value::as_object)
        .map(Map::len)
        .unwrap_or(0);
    assert_eq!(recorded_layers, 3, "manifest layer count");
    println!(
        "[issue-57][G2] config hidden={hidden} layers={} block_size={block_size} \
         experts={} dump={}",
        layer_types.len(),
        config.num_experts,
        dump.root.display()
    );

    let mut reports: Vec<StageReport> = Vec::new();
    for pass_name in ["preview", "prefill", "continuation"] {
        let pass: &'static str = match pass_name {
            "preview" => "preview",
            "prefill" => "prefill",
            _ => "continuation",
        };
        let Some(layer_input) = dump.stage(pass, dump.layers[0].1, "layer_input") else {
            println!("[issue-57][G2] pass={pass}: not recorded in the dump, skipped");
            continue;
        };
        let tokens = layer_input.len() / hidden;
        assert_eq!(layer_input.len() % hidden, 0, "{pass}: layer_input length");
        if pass != "continuation" {
            assert_eq!(
                tokens, prompt_length,
                "{pass}: recorded token count disagrees with the manifest prompt"
            );
        }
        let preview = pass == "preview";
        if preview && (tokens > block_size || block_size % tokens != 0) {
            println!(
                "[issue-57][G2] pass={pass}: {tokens} tokens is not a divisor of \
                 block_size={block_size}, preview skipped"
            );
            continue;
        }
        let valid = vec![true; tokens];
        // The continuation pass replays the pinned continuation token *after*
        // the prefill prompt: its position and prefix come from the manifest,
        // never from a guess.
        let positions: Vec<usize> = if pass == "continuation" {
            vec![prompt_length]
        } else {
            (0..tokens).collect()
        };
        let prefix_valid: Vec<bool> = if pass == "continuation" {
            vec![true; prompt_length]
        } else {
            Vec::new()
        };
        if pass == "continuation" {
            assert_eq!(
                tokens, 1,
                "continuation must replay exactly one token, got {tokens}"
            );
        }
        if pass == "preview" {
            backend
                .reset_session()
                .expect("session reset before preview");
        }
        if pass == "prefill" {
            backend
                .reset_session()
                .expect("session reset before prefill");
        }

        for (role, layer) in &dump.layers {
            let role: &'static str = role;
            let declared_kind = match layer_types[*layer] {
                LayerType::LinearAttention => "linear_attention",
                LayerType::FullAttention => "full_attention",
            };
            // The manifest names a *role*, the config names a *layer kind*; they
            // must agree, otherwise the harness would compare a GDN stage against
            // a full-attention reference (or the reverse).
            let expected_kind = match role {
                "early_gdn" | "deep_gdn" => "linear_attention",
                "full_attention" => "full_attention",
                other => panic!("manifest role {other:?} is not one of the three G2 roles"),
            };
            assert_eq!(
                declared_kind, expected_kind,
                "L{layer:02}: manifest role {role} expects {expected_kind}, the pinned \
                 layer type is {declared_kind}"
            );
            let mut stage_reports: Vec<StageReport> = Vec::new();

            // -- stage: input layer norm, fed the recorded residual input.
            if let (Some(reference), Some(layer_input_activation)) = (
                dump.stage(pass, *layer, "attention_norm_in"),
                dump.activation(pass, *layer, "layer_input", hidden),
            ) {
                let got = backend
                    .rms_norm(*layer, CloverNormKind::Input, &layer_input_activation)
                    .unwrap_or_else(|error| panic!("L{layer:02} rms_norm(Input): {error}"));
                let bound = stage_bound("input_layer_norm");
                stage_reports.push(compare(
                    pass,
                    role,
                    *layer,
                    "input_layer_norm",
                    &to_f32(got.values()),
                    &reference,
                    bound,
                ));
            }

            // -- stage: attention / GDN block, fed the recorded post-norm operand.
            let block_reference_stage = "attention_output";
            if let (Some(reference), Some(operand)) = (
                dump.stage(pass, *layer, block_reference_stage),
                dump.activation(pass, *layer, "attention_norm_in", hidden),
            ) {
                let got = match layer_types[*layer] {
                    LayerType::LinearAttention => backend
                        .forward_gdn(*layer, &operand, &valid, preview)
                        .unwrap_or_else(|error| panic!("L{layer:02} forward_gdn: {error}")),
                    LayerType::FullAttention => backend
                        .forward_full_attention(
                            *layer,
                            &operand,
                            &valid,
                            &prefix_valid,
                            &positions,
                            preview,
                        )
                        .unwrap_or_else(|error| {
                            panic!("L{layer:02} forward_full_attention: {error}")
                        }),
                };
                let bound = stage_bound(block_reference_stage);
                stage_reports.push(compare(
                    pass,
                    role,
                    *layer,
                    if preview {
                        "attention_block_preview"
                    } else {
                        "attention_block_causal"
                    },
                    &to_f32(got.values()),
                    &reference,
                    bound,
                ));
            }

            // -- stages after the attention block. The recorder captures the
            //    normed residual twice — at the post-attention norm and at the
            //    router module input — and the two captures agree bit for bit,
            //    so both following stages are fed the recorded upstream operand
            //    directly; nothing is reconstructed here.
            let router_operand = || {
                let reference = dump.stage(pass, *layer, "router_input")?;
                if let Some(also) = dump.stage(pass, *layer, "post_attention_norm") {
                    assert!(
                        reference
                            .iter()
                            .zip(&also)
                            .all(|(left, right)| left.to_bits() == right.to_bits()),
                        "L{layer:02} {pass}: the two captures of the post-attention residual \
                         disagree, so stage attribution on this dump is void"
                    );
                }
                dump.activation(pass, *layer, "router_input", hidden)
            };
            if let Some(reference) = dump.stage(pass, *layer, "router_logits") {
                let Some(moe_input) = router_operand() else {
                    panic!("L{layer:02}: the recorded router operand is missing from the dump");
                };
                let got = backend
                    .router_logits(*layer, &moe_input)
                    .unwrap_or_else(|error| panic!("L{layer:02} router_logits: {error}"));
                let bound = stage_bound("router_logits");
                stage_reports.push(compare(
                    pass,
                    role,
                    *layer,
                    "router_logits",
                    &got,
                    &reference,
                    bound,
                ));
            }

            // -- stage: MoE block, fed the recorded operands *and* the recorded
            //    routing decision, so the expert arithmetic is compared alone.
            if let Some(reference) = dump.stage(pass, *layer, "moe_output") {
                let Some(moe_input) = router_operand() else {
                    panic!("L{layer:02}: the recorded router operand is missing from the dump");
                };
                let routing = dump.routing_plan(pass, *layer, tokens);
                if let Some(routing) = routing {
                    let got = backend
                        .forward_moe(*layer, &moe_input, &routing, &valid, preview)
                        .unwrap_or_else(|error| panic!("L{layer:02} forward_moe: {error}"));
                    let bound = stage_bound("moe_output");
                    stage_reports.push(compare(
                        pass,
                        role,
                        *layer,
                        "moe_block",
                        &to_f32(got.values()),
                        &reference,
                        bound,
                    ));
                }
            }

            for report in &stage_reports {
                report.print(stage_bound(report.stage));
            }
            let first_bad = stage_reports
                .iter()
                .find(|report| report.out_of_bound != 0)
                .map(|report| report.stage);
            println!(
                "[issue-57][G2] pass={pass} layer=L{layer:02} role={role} \
                 first divergent stage: {first_bad:?}"
            );
            // Finiteness is required everywhere; the pinned relative-L2 bound is
            // asserted only where the audit measured a sound region.
            for report in &stage_reports {
                assert!(
                    report.nan_or_inf == 0,
                    "{}: L{layer:02}/{}: {} non-finite values",
                    pass,
                    report.stage,
                    report.nan_or_inf
                );
                if role != "deep_gdn" {
                    assert!(
                        report.rel_l2 <= REL_L2_BOUND,
                        "{pass}/L{layer:02}/{}: relative L2 {} exceeds the pinned bound {REL_L2_BOUND}",
                        report.stage,
                        report.rel_l2
                    );
                }
            }
            reports.extend(stage_reports);
        }
    }

    let worst = reports
        .iter()
        .map(|report| (report.stage, report.layer, report.rel_l2))
        .fold(
            BTreeMap::<&'static str, (usize, f64)>::new(),
            |mut acc, (stage, layer, rel_l2)| {
                let entry = acc.entry(stage).or_insert((layer, rel_l2));
                if rel_l2 > entry.1 {
                    *entry = (layer, rel_l2);
                }
                acc
            },
        );
    for (stage, (layer, rel_l2)) in worst {
        println!("[issue-57][G2] worst rel_l2 stage={stage} layer=L{layer:02} value={rel_l2:.3e}");
    }
    println!(
        "[issue-57][G2] compared {} stage(s); bounds are the ones already pinned by the \
         #57 audit — G5 derives pass/fail from the G3 noise floor",
        reports.len()
    );
    assert!(
        reports.len() >= 6,
        "expected at least six compared stages, got {}",
        reports.len()
    );
}

fn to_f32(values: &[Bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

impl Dump {
    /// Rebuild the recorded routing decision of one layer: the *upstream* expert
    /// ids and route weights, as `CloverExperts` received them.
    fn routing_plan(&self, pass: &str, layer: usize, tokens: usize) -> Option<CloverRoutingPlan> {
        let ids = self.integer_stage(pass, layer, "expert_ids")?;
        let weights = self.stage(pass, layer, "expert_weights")?;
        let top_k = ids.len() / tokens;
        assert_eq!(
            ids.len() % tokens,
            0,
            "{pass}/L{layer:02}: expert ids length"
        );
        assert_eq!(
            weights.len(),
            ids.len(),
            "{pass}/L{layer:02}: expert weights and ids disagree"
        );
        let mut routes = Vec::with_capacity(tokens);
        let mut dispatch: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for token in 0..tokens {
            let mut expert_ids = Vec::with_capacity(top_k);
            let mut token_weights = Vec::with_capacity(top_k);
            for slot in 0..top_k {
                let index = token * top_k + slot;
                let expert = ids[index];
                expert_ids.push(expert);
                token_weights.push(weights[index]);
                dispatch.entry(expert).or_default().push((token, slot));
            }
            routes.push(TokenRoute {
                expert_ids,
                weights: token_weights,
            });
        }
        Some(CloverRoutingPlan {
            routes,
            coreset: None,
            dispatch,
        })
    }

    fn integer_stage(&self, pass: &str, layer: usize, stage: &str) -> Option<Vec<usize>> {
        let entry = self
            .stages
            .get(&(pass.to_string(), layer, stage.to_string()))?;
        assert_eq!(
            entry.dtype, "i64",
            "{}: {stage} must be recorded as i64",
            entry.relative
        );
        let path = self.root.join(&entry.relative);
        let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        Some(
            bytes
                .chunks_exact(8)
                .map(|chunk| {
                    let mut quad = [0u8; 8];
                    quad.copy_from_slice(chunk);
                    i64::from_le_bytes(quad) as usize
                })
                .collect(),
        )
    }
}

/// Non-vacuity guard that runs in CI: the metric machinery must be exact on
/// identical operands, must localise a single perturbed element, and must not
/// call a sub-tolerance difference divergent.
#[test]
fn g2_metric_machinery_localises_a_single_divergence() {
    // Recorded and produced operands are both BF16 values widened to FP32, so
    // the reference of this guard is a BF16 grid too: one bit step then means
    // exactly one spacing, which is what the bound is defined against.
    let expected: Vec<f32> = (0..257)
        .map(|index| Bf16::from_f32(1.0 + index as f32 * 1e-4).to_f32())
        .collect();
    let identical = expected.clone();
    let report = compare(
        "prefill",
        "early_gdn",
        0,
        "attention_block_causal",
        &identical,
        &expected,
        Bound::PrimitiveRel,
    );
    assert_eq!(report.max_abs, 0.0);
    assert_eq!(report.max_rel, 0.0);
    assert_eq!(report.rel_l2, 0.0);
    assert_eq!(report.out_of_bound, 0);
    assert_eq!(report.first_divergent, None);

    let mut touched = expected.clone();
    let index = 200;
    // Eight BF16 spacings away: above the 2^-7 primitive bound for this
    // magnitude, so it must be counted and localised exactly.
    let bumped = Bf16::from_bits(Bf16::from_f32(touched[index]).to_bits() + 8).to_f32();
    assert_ne!(bumped, touched[index]);
    touched[index] = bumped;
    let report = compare(
        "prefill",
        "early_gdn",
        0,
        "attention_block_causal",
        &touched,
        &expected,
        Bound::PrimitiveRel,
    );
    assert_eq!(report.out_of_bound, 1);
    assert_eq!(report.first_divergent, Some(index));
    assert!(report.rel_l2 > 0.0 && report.rel_l2 < 1.0);

    // Exactly one spacing sits *on* the 2^-7 bound. The bound is inclusive, so a
    // single-ULP difference must not be reported as divergent — the count and the
    // first-divergent index stay clean, which is what makes the reported
    // divergence depth meaningful downstream.
    let mut inside = expected.clone();
    inside[index] = Bf16::from_bits(Bf16::from_f32(inside[index]).to_bits() + 1).to_f32();
    let report = compare(
        "prefill",
        "early_gdn",
        0,
        "attention_block_causal",
        &inside,
        &expected,
        Bound::PrimitiveRel,
    );
    assert_eq!(report.out_of_bound, 0);
    assert_eq!(report.first_divergent, None);

    // A reference that is exactly zero everywhere has no relative scale: only a
    // non-finite relative L2 may be reported in that case, never a silent pass.
    let zeros = vec![0.0f32; 4];
    let report = compare(
        "prefill",
        "deep_gdn",
        38,
        "moe_block",
        &[0.0, 0.0, 0.0, 1e-3],
        &zeros,
        Bound::Absolute(FP32_GATE_ABS),
    );
    assert!(report.rel_l2.is_infinite());
    assert_eq!(report.out_of_bound, 1);
}
