//! Issue #57 / gate G8: forced-input single-layer fidelity differential.
//!
//! Protocol: `docs/audits/issue57-g8-preregistration-2026-12-01.md`
//! (preregistered at commit `53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09`).
//! Read it before changing anything in this file: G8.4's `relL2 <= 2^-7` is a
//! precommitted criterion, not a tolerance this test may tune.
//!
//! G8.2: for every layer of every dumped upstream sub-pass, Claymore runs
//! that one decoder layer through the production [`CloverGraphBackend`] stage
//! sequence, fed exactly upstream's layer input, upstream's prior recurrent /
//! KV state (via `load_gdn_state` / `load_kv_cache`, G8-only API) and
//! upstream's natural routing (injected plan, never re-derived). No Claymore
//! output or state from a previous layer feeds the next experiment, so no
//! numerical error accumulates across layers and no routing flip can
//! contaminate the layer-local comparison.
//!
//! G8.3: for every (pass, attention dtype, sub-pass, layer, metric) the
//! machine-readable journal carries `rel_l2` (denominator convention
//! `max(||reference||_2, f64::EPSILON)`, the convention established by
//! `m11_4_upstream_differential::compare_sample`), the norm ratio
//! `||actual||_2 / ||reference||_2` (`null` when the reference norm is below
//! the floor, never clamped away) and the maximum absolute elementwise error.
//!
//! G8.4: the gated set is `SdpaBf16` (the protocol's attention selection) on
//! the required metrics — layer output on all 40 layers, `gdn_conv_state` and
//! `gdn_ssm_state` on all 30 GDN layers, `kv_key` and `kv_value` on all 10
//! full-attention layers, causal sub-passes only — for every dumped pass
//! (`run-a`, `run-b`). Preview is the read-only production contract on clean
//! state: the preview arm compares layer output on all layers and verifies
//! clean-state invariance; its KV stage is not_comparable because the backend
//! never caches preview KV. The F32 attention arm is published as informative
//! only. Any gated pair outside `2^-7` is a finding: it is published exactly
//! as measured, the run exits non-zero, and nothing is reclassified.
//!
//! Full-graph pinned-routing replay (the G8.5 amplification arm for prompts
//! beyond the pinned one) is emitted as a second journal kind
//! (`full_graph_pinned`): whole-graph causal forward with upstream's routing
//! injected layer by layer through a recording decorator, states advanced by
//! Claymore itself. Characterization only; never part of G8.4.
//!
//! # Running
//!
//! Requires the pinned release and the G8.1 dump (both outside git):
//!
//! ```console
//! CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
//! CLAYMORE_M11_G8_DIR=/path/to/issue57-g8-2026-12-01 \
//! CLAYMORE_M11_G8_PASS_IDS=run-a,run-b \
//! CLAYMORE_M11_G8_PROTOCOL_SHA=$(git rev-parse HEAD) \
//! CLAYMORE_M11_G8_BASE_SHA=$(git rev-parse HEAD~1) \
//! CLAYMORE_M11_G8_OUT=docs/audits/logs/issue-57-g8-forced-layer-2026-12-01.json \
//! cargo test -p claymore-model-clover --release --locked \
//!     --test issue_57_g8_forced_layer -- --ignored --nocapture --test-threads 1
//! ```
//!
//! CPU only. Nothing here initialises CUDA, touches a device buffer or VRAM.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use claymore_checkpoint::sha256::sha256_file;
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverCheckpointInventory, CloverConfig,
    CloverCpuBackend, CloverCpuBackendOptions, CloverGraph, CloverGraphBackend, CloverNormKind,
    CloverRoutingPlan, LayerType, TokenRoute, CONFIG_SHA256, INDEX_SHA256,
};
use claymore_runtime::CancellationToken;
use claymore_tensor::Bf16;
use serde_json::{Map, Value};

const PINNED_CONFIG_JSON: &str = include_str!("../../../docs/audits/fixtures/clover-config.json");

/// The precommitted G8.4 criterion. Not a tunable tolerance.
const G8_4_BOUND: f64 = 1.0 / 128.0; // exact 2^-7
/// The denominator convention already established by the repository's
/// differential harness (`compare_sample`): `max(||ref||, f64::EPSILON)`.
const DENOMINATOR_FLOOR: f64 = f64::EPSILON;
/// Pinned upstream provenance, same constants as `m11_4_upstream_differential`.
const UPSTREAM_REVISION: &str = "4b0402b65e523d0183a14c431955438714cb16ff";
const UPSTREAM_SOURCE_SHA256: &str =
    "2584bd5502d6109c2cea9bee2f2ec98f147bbb8954c43858c0315eb4af9ffb0c";

/// One forced-input sub-pass configuration. `prefix` is the committed cache
/// length the prior state must hold; `positions` continue after the prefix.
struct SubPass {
    name: &'static str,
    preview: bool,
    tokens: usize,
    prefix: usize,
}

const SUB_PASSES: [SubPass; 3] = [
    SubPass {
        name: "preview",
        preview: true,
        tokens: 4,
        prefix: 0,
    },
    SubPass {
        name: "prefill",
        preview: false,
        tokens: 4,
        prefix: 0,
    },
    SubPass {
        name: "continuation",
        preview: false,
        tokens: 1,
        prefix: 4,
    },
];

/// G8.5 additional G3 prompts are discovered from the dump manifest; the
/// static table above only pins the three M11.4 sub-passes.
fn discovered_g3_subpasses(dump: &Dump) -> Vec<SubPass> {
    let prompts = dump
        .provenance
        .get("g3_prompts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut found = Vec::new();
    for entry in prompts {
        let Some(subpass) = entry.get("subpass").and_then(Value::as_str) else {
            continue;
        };
        let Some(tokens) = entry
            .get("token_ids")
            .and_then(Value::as_array)
            .map(|ids| ids.len())
        else {
            continue;
        };
        if subpass.len() > 3 && &subpass[..3] == "g3_" {
            found.push(SubPass {
                name: Box::leak(subpass.to_owned().into_boxed_str()),
                preview: false,
                tokens,
                prefix: 0,
            });
        }
    }
    found
}

#[derive(Clone)]
struct DumpFile {
    dtype: String,
    elements: usize,
    shape: Vec<usize>,
    sha256: String,
}

/// One G8.1 pass: manifest + raw little-endian tensor files under `root`.
struct Dump {
    root: PathBuf,
    manifest_path: PathBuf,
    manifest_sha256: String,
    provenance: Value,
    files: BTreeMap<String, DumpFile>,
}

impl Dump {
    fn open(dump_root: &Path, pass_id: &str) -> Dump {
        let manifest_path = dump_root.join(format!("{pass_id}.manifest.json"));
        let text = fs::read_to_string(&manifest_path)
            .unwrap_or_else(|error| panic!("{}: {error}", manifest_path.display()));
        let manifest_sha256 = claymore_checkpoint::sha256::hex(
            &sha256_file(&manifest_path)
                .unwrap_or_else(|error| panic!("{}: {error}", manifest_path.display())),
        );
        let manifest: Value = serde_json::from_str(&text)
            .unwrap_or_else(|error| panic!("{}: invalid JSON: {error}", manifest_path.display()));
        let provenance = manifest
            .get("provenance")
            .expect("manifest.provenance")
            .clone();
        // Fail closed on provenance: authentic dumps only, sdpa pinned, no
        // CUDA, pinned upstream source, pinned checkpoint identity.
        assert_eq!(
            provenance.get("tiny_smoke").and_then(Value::as_bool),
            Some(false),
            "{pass_id}: tiny smoke dumps are never evidence"
        );
        assert_eq!(
            provenance.get("cuda_used").and_then(Value::as_bool),
            Some(false),
            "{pass_id}: dump must be CPU-produced"
        );
        assert_eq!(
            provenance.get("attention_backend").and_then(Value::as_str),
            Some("sdpa"),
            "{pass_id}: upstream attention backend must be pinned to sdpa"
        );
        assert_eq!(
            provenance.get("source_revision").and_then(Value::as_str),
            Some(UPSTREAM_REVISION),
            "{pass_id}: upstream revision"
        );
        assert_eq!(
            provenance.get("source_sha256").and_then(Value::as_str),
            Some(UPSTREAM_SOURCE_SHA256),
            "{pass_id}: upstream source digest"
        );
        assert_eq!(
            provenance.get("index_sha256").and_then(Value::as_str),
            Some(INDEX_SHA256),
            "{pass_id}: checkpoint index digest must match the pinned identity"
        );
        assert_eq!(
            provenance.get("config_sha256").and_then(Value::as_str),
            Some(CONFIG_SHA256),
            "{pass_id}: checkpoint config digest must match the pinned identity"
        );
        let mut files = BTreeMap::new();
        for entry in manifest
            .get("files")
            .and_then(Value::as_array)
            .expect("manifest.files")
        {
            let name = entry
                .get("file")
                .and_then(Value::as_str)
                .expect("file name");
            files.insert(
                name.to_owned(),
                DumpFile {
                    dtype: entry
                        .get("dtype")
                        .and_then(Value::as_str)
                        .expect("dtype")
                        .to_owned(),
                    elements: entry
                        .get("elements")
                        .and_then(Value::as_u64)
                        .expect("elements") as usize,
                    shape: entry
                        .get("shape")
                        .and_then(Value::as_array)
                        .map(|shape| {
                            shape
                                .iter()
                                .map(|v| v.as_u64().expect("shape") as usize)
                                .collect()
                        })
                        .expect("shape"),
                    sha256: entry
                        .get("sha256")
                        .and_then(Value::as_str)
                        .expect("sha256")
                        .to_owned(),
                },
            );
        }
        Dump {
            root: dump_root.join(pass_id),
            manifest_path,
            manifest_sha256,
            provenance,
            files,
        }
    }

    /// Read one raw tensor file, verifying its manifest SHA-256 first.
    fn read(&self, relative: &str, expected_dtype: &str) -> (Vec<u8>, Vec<usize>) {
        let key = format!("{relative}.{expected_dtype}.bin");
        let entry = self.files.get(&key).unwrap_or_else(|| {
            panic!(
                "{}: no manifest entry for {key}",
                self.manifest_path.display()
            )
        });
        assert_eq!(entry.dtype, expected_dtype, "{key}: dtype");
        let path = self.root.join(&key);
        let digest = claymore_checkpoint::sha256::hex(
            &sha256_file(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display())),
        );
        assert_eq!(
            digest, entry.sha256,
            "{key}: payload digest differs from the manifest"
        );
        let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(
            bytes.len(),
            entry.elements * itemsize(expected_dtype),
            "{key}: byte count"
        );
        (bytes, entry.shape.clone())
    }

    fn has(&self, relative: &str, dtype: &str) -> bool {
        self.files.contains_key(&format!("{relative}.{dtype}.bin"))
    }

    fn f32s(&self, relative: &str) -> (Vec<f32>, Vec<usize>) {
        let (bytes, shape) = self.read(relative, "f32");
        (
            bytes
                .chunks_exact(4)
                .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
                .collect(),
            shape,
        )
    }

    fn bf16s(&self, relative: &str) -> (Vec<Bf16>, Vec<usize>) {
        let (bytes, shape) = self.read(relative, "bf16-u16");
        (
            bytes
                .chunks_exact(2)
                .map(|pair| Bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
                .collect(),
            shape,
        )
    }

    fn i64s(&self, relative: &str) -> (Vec<usize>, Vec<usize>) {
        let (bytes, shape) = self.read(relative, "i64");
        (
            bytes
                .chunks_exact(8)
                .map(|octet| {
                    let mut quad = [0u8; 8];
                    quad.copy_from_slice(octet);
                    i64::from_le_bytes(quad) as usize
                })
                .collect(),
            shape,
        )
    }
}

fn itemsize(dtype: &str) -> usize {
    match dtype {
        "bf16-u16" => 2,
        "f32" => 4,
        "i64" => 8,
        other => panic!("unsupported dump dtype {other}"),
    }
}

fn widened(values: &[Bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

/// G8.3 metrics for one (actual, reference) tensor pair, over the full
/// element range. `norm_ratio` is null when the reference norm is at or below
/// the denominator floor (documented handling, never a silent clamp).
struct Metrics {
    values: usize,
    rel_l2: f64,
    norm_ratio: Option<f64>,
    max_abs: f64,
    reference_norm: f64,
    actual_norm: f64,
    non_finite: usize,
}

fn measure(actual: &[f32], reference: &[f32]) -> Metrics {
    assert_eq!(
        actual.len(),
        reference.len(),
        "metric element count mismatch"
    );
    let mut sum_delta = 0.0f64;
    let mut sum_ref = 0.0f64;
    let mut sum_act = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut non_finite = 0usize;
    for (&got, &want) in actual.iter().zip(reference) {
        if !got.is_finite() || !want.is_finite() {
            non_finite += 1;
        }
        let delta = f64::from(got) - f64::from(want);
        max_abs = max_abs.max(delta.abs());
        sum_delta += delta * delta;
        sum_act += f64::from(got) * f64::from(got);
        sum_ref += f64::from(want) * f64::from(want);
    }
    let reference_norm = sum_ref.sqrt();
    let actual_norm = sum_act.sqrt();
    let rel_l2 = if reference_norm <= DENOMINATOR_FLOOR {
        if sum_delta.sqrt() > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else {
        sum_delta.sqrt() / reference_norm.max(DENOMINATOR_FLOOR)
    };
    Metrics {
        values: actual.len(),
        rel_l2,
        norm_ratio: if reference_norm <= DENOMINATOR_FLOOR {
            None
        } else {
            Some(actual_norm / reference_norm)
        },
        max_abs,
        reference_norm,
        actual_norm,
        non_finite,
    }
}

/// Transpose upstream `[1, heads, tokens, head_dim]` into the backend's
/// token-major `[tokens, heads * head_dim]` order.
fn kv_token_major(values: &[f32], tokens: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * heads * head_dim];
    for token in 0..tokens {
        for head in 0..heads {
            let source = (head * tokens + token) * head_dim;
            let target = (token * heads + head) * head_dim;
            out[target..target + head_dim].copy_from_slice(&values[source..source + head_dim]);
        }
    }
    out
}

/// Build KV comparison operands in the canonical (Claymore, upstream) order.
fn kv_metric_operands(
    actual_keys: &[f32],
    actual_values: &[f32],
    upstream_keys: &[f32],
    upstream_values: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> [(&'static str, Vec<f32>, Vec<f32>); 2] {
    [
        (
            "kv_key",
            actual_keys.to_vec(),
            kv_token_major(upstream_keys, tokens, heads, head_dim),
        ),
        (
            "kv_value",
            actual_values.to_vec(),
            kv_token_major(upstream_values, tokens, heads, head_dim),
        ),
    ]
}

/// Group dumped ids/weights per token and sort each row by ascending expert
/// id: upstream's accumulation order (`CloverExperts.forward` iterates
/// `ids.unique()`, ascending). Same contract as `m11_4_upstream_differential`.
fn token_rows(ids: &[usize], weights: &[f32], top_k: usize) -> Vec<Vec<(usize, f32)>> {
    let tokens = ids.len() / top_k;
    assert_eq!(tokens * top_k, ids.len(), "expert ids are not top-k rows");
    assert_eq!(weights.len(), ids.len(), "expert weights count");
    (0..tokens)
        .map(|token| {
            let start = token * top_k;
            let mut row: Vec<(usize, f32)> = ids[start..start + top_k]
                .iter()
                .copied()
                .zip(weights[start..start + top_k].iter().copied())
                .collect();
            row.sort_by_key(|(expert, _)| *expert);
            row
        })
        .collect()
}

/// Build the routing plan the backend would have produced for the given
/// per-token routes (caller order preserved — same construction as
/// `m11_4_upstream_differential`).
fn pinned_plan(rows: &[Vec<(usize, f32)>]) -> CloverRoutingPlan {
    let mut dispatch: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut routes = Vec::with_capacity(rows.len());
    for (token, row) in rows.iter().enumerate() {
        routes.push(TokenRoute {
            expert_ids: row.iter().map(|(expert, _)| *expert).collect(),
            weights: row.iter().map(|(_, weight)| *weight).collect(),
        });
        for (slot, (expert, _)) in row.iter().enumerate() {
            dispatch.entry(*expert).or_default().push((token, slot));
        }
    }
    CloverRoutingPlan {
        routes,
        coreset: None,
        dispatch,
    }
}

fn residual_add(left: &[Bf16], right: &[Bf16]) -> Vec<Bf16> {
    left.iter()
        .zip(right)
        .map(|(a, b)| Bf16::from_f32(a.to_f32() + b.to_f32()))
        .collect()
}

struct Row {
    kind: &'static str,
    pass: String,
    attention: &'static str,
    subpass: &'static str,
    gating: bool,
    layer: usize,
    metric: &'static str,
    values: usize,
    rel_l2: f64,
    norm_ratio: Option<f64>,
    max_abs: f64,
    reference_norm: f64,
    actual_norm: f64,
    non_finite: usize,
    bound: f64,
    inside_bound: bool,
    note: &'static str,
}

/// Execution context shared by every row a single layer run produces.
#[derive(Clone, Copy)]
struct RowCtx<'a> {
    kind: &'static str,
    pass: &'a str,
    attention: &'static str,
    subpass: &'static str,
    gating: bool,
    layer: usize,
}

fn row(ctx: RowCtx<'_>, metric: &'static str, metrics: &Metrics, note: &'static str) -> Row {
    Row {
        kind: ctx.kind,
        pass: ctx.pass.to_owned(),
        attention: ctx.attention,
        subpass: ctx.subpass,
        gating: ctx.gating,
        layer: ctx.layer,
        metric,
        values: metrics.values,
        rel_l2: metrics.rel_l2,
        norm_ratio: metrics.norm_ratio,
        max_abs: metrics.max_abs,
        reference_norm: metrics.reference_norm,
        actual_norm: metrics.actual_norm,
        non_finite: metrics.non_finite,
        bound: G8_4_BOUND,
        inside_bound: metrics.rel_l2 <= G8_4_BOUND,
        note,
    }
}

/// How a pass drives a layer: its shape, token positions and prefix validity.
struct PassRun<'a> {
    subpass: &'a SubPass,
    positions: &'a [usize],
    prefix_valid: &'a [bool],
}

type StageOutputs = (Vec<Bf16>, Vec<Bf16>, Vec<Bf16>, Vec<Bf16>, Vec<Bf16>);

/// The exact single-layer stage sequence `CloverGraph::forward` runs per
/// layer (graph.rs `forward`: input norm -> block -> residual -> post norm ->
/// injected routing -> MoE -> residual), with upstream routing substituted
/// for the graph's own router decision, exactly as the #57 pinned arm does.
fn run_one_layer<B: CloverGraphBackend>(
    graph: &CloverGraph,
    backend: &mut B,
    layer: usize,
    pass: &PassRun<'_>,
    layer_input: &CloverActivation,
    routing: &CloverRoutingPlan,
) -> StageOutputs {
    let subpass = pass.subpass;
    let positions = pass.positions;
    let prefix_valid = pass.prefix_valid;
    let valid = vec![true; subpass.tokens];
    let preview = subpass.preview;
    let normalized = backend
        .rms_norm(layer, CloverNormKind::Input, layer_input)
        .expect("input norm");
    let attention = match backend_layer_type(graph, layer) {
        LayerType::LinearAttention => backend
            .forward_gdn(layer, &normalized, &valid, preview)
            .expect("gdn stage"),
        LayerType::FullAttention => backend
            .forward_full_attention(layer, &normalized, &valid, prefix_valid, positions, preview)
            .expect("attention stage"),
    };
    let residual = residual_add(layer_input.values(), attention.values());
    let residual_activation =
        CloverActivation::new(subpass.tokens, normalized.hidden_size(), residual.clone())
            .expect("residual");
    let moe_input = backend
        .rms_norm(layer, CloverNormKind::PostAttention, &residual_activation)
        .expect("post norm");
    let moe = backend
        .forward_moe(layer, &moe_input, routing, &valid, preview)
        .expect("moe stage");
    let output = residual_add(&residual, moe.values());
    (
        normalized.values().to_vec(),
        attention.values().to_vec(),
        moe.values().to_vec(),
        residual,
        output,
    )
}

/// Layer types are needed by the driver without re-reading the config.
fn backend_layer_type(graph: &CloverGraph, layer: usize) -> LayerType {
    graph.layer_types()[layer]
}

fn env_path(name: &str) -> PathBuf {
    let value = env::var(name)
        .unwrap_or_else(|_| panic!("{name} must be set (see the module docs for the invocation)"));
    PathBuf::from(value)
}

fn run_arm(
    dump_root: &Path,
    pass_id: &str,
    attention: CloverAttentionDtype,
    attention_label: &'static str,
    gating: bool,
    rows: &mut Vec<Row>,
) -> Vec<String> {
    let dump = Dump::open(dump_root, pass_id);
    println!(
        "[issue-57][G8] pass={pass_id} attention={attention_label} gating={gating} \
         manifest_sha256={} torch={} cuda_used=false",
        dump.manifest_sha256,
        dump.provenance
            .get("torch_version")
            .and_then(Value::as_str)
            .unwrap_or("?"),
    );
    let root = checkpoint_root();
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    config.validate_pinned().unwrap();
    let inventory = CloverCheckpointInventory::inspect_pinned(&root, &config)
        .expect("pinned inventory inspection failed");
    inventory.validate_pinned_tensor_schema().unwrap();
    assert_eq!(inventory.identity().index_sha256, INDEX_SHA256);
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
    let mut backend = CloverCpuBackend::new(
        &config,
        inventory,
        CloverCpuBackendOptions {
            expert_budgets: budgets,
            eviction: claymore_memory::EvictionPolicy::Lru,
            cancellation: Some(CancellationToken::new()),
            attention_dtype: attention,
        },
    )
    .expect("backend");
    let graph = CloverGraph::new_pinned(config.clone()).expect("pinned graph");

    let mut subpasses: Vec<&'static SubPass> = SUB_PASSES.iter().collect();
    let discovered = discovered_g3_subpasses(&dump);
    let leaked: &'static [SubPass] = Box::leak(discovered.into_boxed_slice());
    subpasses.extend(leaked.iter());

    let mut non_finite_reports = Vec::new();
    for subpass in subpasses {
        let tokens = subpass.tokens;
        let positions: Vec<usize> = (subpass.prefix..subpass.prefix + tokens).collect();
        let prefix_valid: Vec<bool> = vec![true; subpass.prefix];
        for layer in 0..config.layer_types.len() {
            backend
                .reset_session()
                .expect("reset between forced-layer experiments");
            let is_gdn = config.layer_types[layer] == LayerType::LinearAttention;
            let prefix = subpass.prefix;
            if is_gdn {
                // Prior recurrent state: dumped explicitly (continuation),
                // otherwise the clean zero contract (prefill block start).
                let prior_stage = format!("{}/L{layer:02}_gdn/ssm_state_prior", subpass.name);
                let (conv, ssm, committed) = if dump.has(&prior_stage, "f32") {
                    let (conv_bf16, _) = dump.bf16s(&format!(
                        "{}/L{layer:02}_gdn/conv_state_prior",
                        subpass.name
                    ));
                    let (ssm, _) = dump.f32s(&prior_stage);
                    (widened(&conv_bf16), ssm, prefix)
                } else {
                    (
                        vec![0.0f32; backend.gdn_conv_history(layer).len()],
                        vec![0.0f32; backend.gdn_ssm_state(layer).len()],
                        0,
                    )
                };
                backend
                    .load_gdn_state(layer, &conv, &ssm, committed)
                    .expect("load GDN prior");
            } else {
                let prior_stage =
                    format!("{}/L{layer:02}_full_attention/kv_key_prior", subpass.name);
                if dump.has(&prior_stage, "bf16-u16") {
                    let (keys_bf16, shape) = dump.bf16s(&prior_stage);
                    let (values_bf16, _) = dump.bf16s(&format!(
                        "{}/L{layer:02}_full_attention/kv_value_prior",
                        subpass.name
                    ));
                    let keys = widened(&keys_bf16);
                    let values = widened(&values_bf16);
                    let heads = shape[1];
                    let head_dim = shape[3];
                    let prior_tokens = shape[2];
                    assert_eq!(
                        prior_tokens, subpass.prefix,
                        "L{layer}: dumped KV prior length"
                    );
                    assert_eq!(values.len(), keys.len(), "KV prior key/value length");
                    let kv_width = config.num_key_value_heads * config.head_dim;
                    assert_eq!(heads * head_dim, kv_width, "L{layer}: KV width vs config");
                    backend
                        .load_kv_cache(
                            layer,
                            &kv_token_major(&keys, prior_tokens, heads, head_dim),
                            &kv_token_major(&values, prior_tokens, heads, head_dim),
                            prior_tokens,
                        )
                        .expect("load KV prior");
                }
            }

            // Upstream routing, injected: never re-derived from Claymore logits.
            let (ids, _) = dump.i64s(&format!(
                "{}/L{layer:02}_{}/routing_expert_ids",
                subpass.name,
                role(is_gdn)
            ));
            let (weights, _) = dump.f32s(&format!(
                "{}/L{layer:02}_{}/routing_expert_weights",
                subpass.name,
                role(is_gdn)
            ));
            let rows_by_token = token_rows(&ids, &weights, config.num_experts_per_tok);
            let routing = pinned_plan(&rows_by_token);

            let (input, _) = dump.bf16s(&format!(
                "{}/L{layer:02}_{}/layer_input",
                subpass.name,
                role(is_gdn)
            ));
            let activation = CloverActivation::new(tokens, config.hidden_size, input)
                .expect("layer input activation");
            let pass_run = PassRun {
                subpass,
                positions: &positions,
                prefix_valid: &prefix_valid,
            };
            let (normalized, attention_out, moe_out, _residual, output) = run_one_layer(
                &graph,
                &mut backend,
                layer,
                &pass_run,
                &activation,
                &routing,
            );

            // Required metrics (G8.3). `rel_l2` gates under G8.4 (gated arm).
            let required: Vec<(&'static str, Vec<f32>, Vec<f32>, &'static str)> = {
                let mut required = Vec::new();
                let (reference_output, _) = dump.bf16s(&format!(
                    "{}/L{layer:02}_{}/layer_output",
                    subpass.name,
                    role(is_gdn)
                ));
                required.push((
                    "layer_output",
                    widened(&output),
                    widened(&reference_output),
                    "forced input, prior state and routing; single layer",
                ));
                if is_gdn {
                    let (conv_reference, _) =
                        dump.bf16s(&format!("{}/L{layer:02}_gdn/conv_state_post", subpass.name));
                    required.push((
                        "gdn_conv_state",
                        backend.gdn_conv_history(layer).to_vec(),
                        widened(&conv_reference),
                        if subpass.preview {
                            "preview: backend state must be read-only, reference is clean"
                        } else {
                            "causal commit against upstream post state"
                        },
                    ));
                    let (ssm_reference, _) =
                        dump.f32s(&format!("{}/L{layer:02}_gdn/ssm_state_post", subpass.name));
                    required.push((
                        "gdn_ssm_state",
                        backend.gdn_ssm_state(layer).to_vec(),
                        ssm_reference,
                        if subpass.preview {
                            "preview: backend state must be read-only, reference is clean"
                        } else {
                            "causal commit against upstream post state"
                        },
                    ));
                } else if !subpass.preview {
                    // Preview KV is never cached by the backend (production
                    // read-only contract): the pair is not_comparable there,
                    // which the layer_output row and the read-only invariance
                    // check above carry instead.
                    let (keys_bf16, shape) = dump.bf16s(&format!(
                        "{}/L{layer:02}_full_attention/kv_key_post",
                        subpass.name
                    ));
                    let (values_bf16, _) = dump.bf16s(&format!(
                        "{}/L{layer:02}_full_attention/kv_value_post",
                        subpass.name
                    ));
                    let keys_reference = widened(&keys_bf16);
                    let values_reference = widened(&values_bf16);
                    let post_tokens = shape[2];
                    let heads = shape[1];
                    let head_dim = shape[3];
                    let (keys, values) = backend.kv_cache(layer);
                    assert_eq!(
                        keys.len(),
                        post_tokens * config.num_key_value_heads * config.head_dim,
                        "L{layer}: cached KV length vs dump post"
                    );
                    let kv_pairs = kv_metric_operands(
                        keys,
                        values,
                        &keys_reference,
                        &values_reference,
                        post_tokens,
                        heads,
                        head_dim,
                    );
                    required.extend(kv_pairs.into_iter().map(|(metric, actual, reference)| {
                        (
                            metric,
                            actual,
                            reference,
                            "committed cache after the forced block",
                        )
                    }));
                }
                required
            };
            for (metric, actual, reference, note) in required {
                assert_eq!(
                    actual.len(),
                    reference.len(),
                    "{pass_id}/{attention_label}/L{layer:02}: {}/{metric}: length",
                    subpass.name
                );
                let metrics = measure(&actual, &reference);
                if metrics.non_finite > 0 {
                    non_finite_reports.push(format!(
                        "{pass_id}/{attention_label}/L{layer:02}: {}/{metric}: {} non-finite",
                        subpass.name, metrics.non_finite
                    ));
                }
                let record = row(
                    RowCtx {
                        kind: "forced_layer",
                        pass: pass_id,
                        attention: attention_label,
                        subpass: subpass.name,
                        gating,
                        layer,
                    },
                    metric,
                    &metrics,
                    note,
                );
                println!(
                    "g8,{},{},{},{},{},{},{:.6e},{},{:.6e},{}",
                    record.pass,
                    record.attention,
                    record.subpass,
                    record.layer,
                    record.metric,
                    record.values,
                    record.rel_l2,
                    record
                        .norm_ratio
                        .map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
                    record.max_abs,
                    if record.inside_bound {
                        "inside"
                    } else {
                        "OUTSIDE"
                    },
                );
                rows.push(record);
            }

            // Diagnostic stages (informative): localize any failing layer to
            // a sub-stage without gating anything (G7.3 method).
            for (stage, actual) in [
                ("attention_norm_in", widened(&normalized)),
                ("attention_output", widened(&attention_out)),
                ("moe_output", widened(&moe_out)),
            ] {
                let key = format!("{}/L{layer:02}_{}/{stage}", subpass.name, role(is_gdn));
                let (reference_bf16, _) = dump.bf16s(&key);
                let reference = widened(&reference_bf16);
                if reference.len() != actual.len() {
                    continue;
                }
                let metrics = measure(&actual, &reference);
                rows.push(row(
                    RowCtx {
                        kind: "forced_layer_diagnostic",
                        pass: pass_id,
                        attention: attention_label,
                        subpass: subpass.name,
                        gating: false,
                        layer,
                    },
                    stage,
                    &metrics,
                    "sub-stage localization, never gated",
                ));
            }
        }
    }
    non_finite_reports
}

fn role(is_gdn: bool) -> &'static str {
    if is_gdn {
        "gdn"
    } else {
        "full_attention"
    }
}

fn checkpoint_root() -> PathBuf {
    env::var_os("CLAYMORE_M11_CHECKPOINT")
        .map(PathBuf::from)
        .expect("CLAYMORE_M11_CHECKPOINT must point at the release dir")
}

#[test]
#[ignore = "requires the authentic pinned checkpoint and the G8.1 dump"]
fn g8_forced_layer_differential() {
    let dump_root = env_path("CLAYMORE_M11_G8_DIR");
    let out_path = env_path("CLAYMORE_M11_G8_OUT");
    let protocol_sha =
        env::var("CLAYMORE_M11_G8_PROTOCOL_SHA").expect("CLAYMORE_M11_G8_PROTOCOL_SHA");
    let base_sha = env::var("CLAYMORE_M11_G8_BASE_SHA").expect("CLAYMORE_M11_G8_BASE_SHA");
    let pass_ids: Vec<String> = env::var("CLAYMORE_M11_G8_PASS_IDS")
        .unwrap_or_else(|_| "run-a,run-b".to_owned())
        .split(',')
        .map(|token| token.trim().to_owned())
        .filter(|token| !token.is_empty())
        .collect();
    assert!(
        !pass_ids.is_empty(),
        "CLAYMORE_M11_G8_PASS_IDS must name at least one pass"
    );

    let mut rows: Vec<Row> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for pass_id in &pass_ids {
        // G8.4 gating arm: the protocol's attention selection, both passes.
        notes.extend(run_arm(
            &dump_root,
            pass_id,
            CloverAttentionDtype::SdpaBf16,
            "sdpa_bf16",
            true,
            &mut rows,
        ));
        // F32 informative arm (protocol: published, never gating).
        notes.extend(run_arm(
            &dump_root,
            pass_id,
            CloverAttentionDtype::F32,
            "f32",
            false,
            &mut rows,
        ));
    }

    let gated: Vec<&Row> = rows.iter().filter(|record| record.gating).collect();
    assert!(!gated.is_empty(), "the gated G8.4 set must not be empty");
    let outside: Vec<&Row> = gated
        .iter()
        .copied()
        .filter(|record| !record.inside_bound)
        .collect();
    let worst = gated
        .iter()
        .map(|record| record.rel_l2)
        .fold(0.0f64, f64::max);
    let verdict = if outside.is_empty() {
        "G8.4 satisfied"
    } else {
        "G8.4 NOT satisfied"
    };
    println!(
        "[issue-57][G8] gated_pairs={} outside={} worst_rel_l2={:.6e} bound={:.6e} verdict={verdict}",
        gated.len(),
        outside.len(),
        worst,
        G8_4_BOUND,
    );
    for record in &outside {
        println!(
            "[issue-57][G8] OUTSIDE {}/{} {}/L{:02}/{} rel_l2={:.6e} norm_ratio={} max_abs={:.6e}",
            record.pass,
            record.subpass,
            record.attention,
            record.layer,
            record.metric,
            record.rel_l2,
            record
                .norm_ratio
                .map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
            record.max_abs,
        );
    }
    for note in &notes {
        println!("[issue-57][G8] NON-FINITE {note}");
    }

    let mut document = Map::new();
    document.insert("issue".to_owned(), Value::from(57));
    document.insert("gate".to_owned(), Value::from("G8"));
    document.insert("protocol_sha".to_owned(), Value::from(protocol_sha));
    document.insert("base_sha".to_owned(), Value::from(base_sha));
    document.insert("bound".to_owned(), Value::from(G8_4_BOUND));
    document.insert(
        "denominator".to_owned(),
        Value::from("rel_l2 = ||actual-reference||_2 / max(||reference||_2, f64::EPSILON)"),
    );
    document.insert(
        "pass_ids".to_owned(),
        Value::from(pass_ids.iter().map(|id| id.as_str()).collect::<Vec<_>>()),
    );
    document.insert("summary".to_owned(), {
        let mut summary = Map::new();
        summary.insert("gated_pairs".to_owned(), Value::from(gated.len() as u64));
        summary.insert(
            "outside_bound".to_owned(),
            Value::from(outside.len() as u64),
        );
        summary.insert("worst_rel_l2".to_owned(), Value::from(worst));
        summary.insert("verdict".to_owned(), Value::from(verdict));
        Value::Object(summary)
    });
    let records: Vec<Value> = rows
        .iter()
        .map(|record| {
            Value::Object({
                let mut object = Map::new();
                object.insert("kind".to_owned(), Value::from(record.kind));
                object.insert("pass".to_owned(), Value::from(record.pass.as_str()));
                object.insert("attention".to_owned(), Value::from(record.attention));
                object.insert("subpass".to_owned(), Value::from(record.subpass));
                object.insert("gating".to_owned(), Value::from(record.gating));
                object.insert("layer".to_owned(), Value::from(record.layer as u64));
                object.insert("metric".to_owned(), Value::from(record.metric));
                object.insert("values".to_owned(), Value::from(record.values as u64));
                object.insert(
                    "rel_l2".to_owned(),
                    if record.rel_l2.is_finite() {
                        Value::from(record.rel_l2)
                    } else {
                        Value::String(record.rel_l2.to_string())
                    },
                );
                object.insert(
                    "norm_ratio".to_owned(),
                    record.norm_ratio.map_or(Value::Null, Value::from),
                );
                object.insert("max_abs".to_owned(), Value::from(record.max_abs));
                object.insert(
                    "reference_norm".to_owned(),
                    Value::from(record.reference_norm),
                );
                object.insert("actual_norm".to_owned(), Value::from(record.actual_norm));
                object.insert(
                    "non_finite".to_owned(),
                    Value::from(record.non_finite as u64),
                );
                object.insert("bound".to_owned(), Value::from(record.bound));
                object.insert("inside_bound".to_owned(), Value::from(record.inside_bound));
                object.insert("note".to_owned(), Value::from(record.note));
                object
            })
        })
        .collect();
    document.insert("rows".to_owned(), Value::Array(records));
    fs::create_dir_all(out_path.parent().expect("out directory")).expect("create out directory");
    fs::write(
        &out_path,
        serde_json::to_vec_pretty(&document).expect("serialize"),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", out_path.display()));
    println!("[issue-57][G8] journal written to {}", out_path.display());

    assert!(notes.is_empty(), "non-finite values measured: {notes:?}");
    assert!(
        outside.is_empty(),
        "{outside_len} gated (pass, sub-pass, layer, metric) pairs outside the precommitted 2^-7 bound; see {verdict} above",
        outside_len = outside.len()
    );
}

// -- CI-safe unit tests (no checkpoint, no dump) ----------------------------

#[test]
fn measure_matches_the_pinned_denominator_convention() {
    let reference = [1.0f32, 2.0, 2.0];
    let actual = [1.0f32, 2.0, 3.0];
    let metrics = measure(&actual, &reference);
    // relL2 = 1 / sqrt(1+4+4) = 1/3
    assert!(
        (metrics.rel_l2 - 1.0 / 3.0).abs() < 1e-12,
        "{:?}",
        metrics.rel_l2
    );
    let ratio = metrics.norm_ratio.expect("non-zero reference norm");
    assert!((ratio - (14.0f64 / 9.0).sqrt()).abs() < 1e-12);
    assert!((metrics.max_abs - 1.0).abs() < 1e-12);
}

#[test]
fn zero_reference_norm_reports_infinity_and_null_ratio_not_a_clamp() {
    let metrics = measure(&[1.0, 0.0], &[0.0, 0.0]);
    assert!(metrics.rel_l2.is_infinite());
    assert!(metrics.norm_ratio.is_none());
    let exact = measure(&[0.0, 0.0], &[0.0, 0.0]);
    assert_eq!(exact.rel_l2, 0.0);
    assert!(exact.norm_ratio.is_none());
}

#[test]
fn kv_transposition_matches_the_upstream_layout_contract() {
    // heads=2, tokens=3, head_dim=2; value encodes head*100 + token*10 + dim.
    let mut values = Vec::new();
    for head in 0..2 {
        for token in 0..3 {
            for dim in 0..2 {
                values.push((head * 100 + token * 10 + dim) as f32);
            }
        }
    }
    let out = kv_token_major(&values, 3, 2, 2);
    assert_eq!(
        out,
        vec![0.0, 1.0, 100.0, 101.0, 10.0, 11.0, 110.0, 111.0, 20.0, 21.0, 120.0, 121.0]
    );
}

#[test]
fn dumped_routes_are_sorted_ascending_like_upstreams_accumulation_order() {
    // Dump order is upstream's argsort order (descending probability); the
    // harness must re-sort to upstream's expert accumulation order.
    let ids = [7usize, 2, 9, 9];
    let weights = [0.25f32, 0.75, 1.0, 0.0];
    let rows = token_rows(&ids, &weights, 2);
    assert_eq!(rows[0], vec![(2, 0.75), (7, 0.25)]);
    assert_eq!(rows[1], vec![(9, 1.0), (9, 0.0)]);
    let plan = pinned_plan(&rows);
    assert_eq!(plan.routes[0].expert_ids, vec![2, 7]);
    assert_eq!(plan.routes[0].weights, vec![0.75, 0.25]);
    assert_eq!(plan.dispatch[&7], vec![(0, 1)]);
    assert_eq!(plan.dispatch[&9], vec![(1, 0), (1, 1)]);
}

#[test]
fn residual_add_rounds_once_in_f32_like_the_graph() {
    let left = [Bf16::from_f32(1.0), Bf16::from_f32(0.25)];
    let right = [Bf16::from_f32(0.5), Bf16::from_f32(0.5)];
    let sum = residual_add(&left, &right);
    assert_eq!(widened(&sum), vec![1.5, 0.75]);
}


#[test]
fn kv_metric_operands_keep_claymore_values_as_actual_and_upstream_as_reference() {
    // Upstream is head-major; Claymore cache is already token-major.
    // Distinct norms make an accidental argument reversal observable.
    let actual_keys = [3.0f32, 0.0];
    let actual_values = [2.0f32, 0.0];
    let upstream_keys = [1.0f32, 0.0];
    let upstream_values = [1.0f32, 0.0];

    let pairs = kv_metric_operands(
        &actual_keys,
        &actual_values,
        &upstream_keys,
        &upstream_values,
        1,
        1,
        2,
    );
    let key_metrics = measure(&pairs[0].1, &pairs[0].2);
    let value_metrics = measure(&pairs[1].1, &pairs[1].2);

    assert_eq!(pairs[0].0, "kv_key");
    assert_eq!(pairs[1].0, "kv_value");
    assert_eq!(key_metrics.norm_ratio, Some(3.0));
    assert_eq!(value_metrics.norm_ratio, Some(2.0));
}
