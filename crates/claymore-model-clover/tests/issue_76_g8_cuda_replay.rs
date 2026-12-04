//! Issue #76 / gate G8.4: CUDA replay of the authenticated forced-layer
//! scenario, paired with a CPU replay in the same process.
//!
//! This is the CUDA arm of the G8.4 precommitted contract. Every dumped pass
//! and every sub-pass (`preview`, `prefill`, `continuation`) is replayed layer
//! by layer through the production [`CloverGraphBackend`] stage sequence with
//! upstream's layer input, prior GDN/KV state and injected routing. The CUDA
//! arm uses [`CloverAttentionDtype::SdpaBf16`], the G8.4 gated attention
//! selection, and is compared against upstream with the precommitted `2^-7`
//! relative-L2 bound. The bound is hardcoded and is never widened by this
//! test.
//!
//! The same experiment runs on the CPU backend in the same process. A second
//! journal records the CPU relative-L2 against upstream, the CUDA relative-L2
//! against upstream and the direct CPU-vs-CUDA relative-L2 per gated pair.
//! The direct CPU-vs-CUDA difference is published exactly as measured; it has
//! no second, invented tolerance.
//!
//! # Running
//!
//! Requires the pinned release, the G8.1 dump and a CUDA device:
//!
//! ```console
//! CODE_SHA=$(git rev-parse HEAD) \
//! CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
//! CLAYMORE_M11_G8_DIR=/path/to/issue57-g8-2026-12-01 \
//! CLAYMORE_M11_G8_PASS_IDS=run-a,run-b \
//! CLAYMORE_M11_G8_PROTOCOL_SHA=53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09 \
//! CLAYMORE_M11_G8_BASE_SHA=d134681e37ab7246c051196580d87bd3e52fedfa \
//! CLAYMORE_M11_G8_OUT=/path/to/issue-76-g8-cuda-replay.json \
//! CLAYMORE_M11_G8_CUDA_OUT=/path/to/issue-76-g8-cpu-cuda-comparison.json \
//! cargo test -p claymore-model-clover --features cuda-driver --release --locked \
//!     --test issue_76_g8_cuda_replay -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Environment variables:
//!
//! * `CLAYMORE_M11_CHECKPOINT` — authentic checkpoint release dir (required).
//! * `CLAYMORE_M11_G8_DIR` — G8.1 dump root (required).
//! * `CLAYMORE_M11_G8_PASS_IDS` — comma separated pass ids, default
//!   `run-a,run-b`.
//! * `CLAYMORE_M11_G8_PROTOCOL_SHA` — must equal the pinned
//!   `EXPECTED_PROTOCOL_SHA`.
//! * `CLAYMORE_M11_G8_BASE_SHA` — must equal the pinned `EXPECTED_BASE_SHA`.
//! * `CLAYMORE_M11_G8_OUT` — CUDA journal output path (required).
//! * `CLAYMORE_M11_G8_CUDA_OUT` — optional CPU/CUDA comparison journal path;
//!   when unset the comparison journal is written next to `CLAYMORE_M11_G8_OUT`
//!   with a `-cpu-cuda` suffix.
//!
//! The test is ignored by default: it needs a real GPU and the authentic
//! checkpoint.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use claymore_checkpoint::sha256::sha256_file;
use claymore_device::CpuDevice;
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverCheckpointInventory, CloverConfig,
    CloverCpuBackend, CloverCpuBackendOptions, CloverCudaBackend, CloverCudaBackendOptions,
    CloverGraph, CloverGraphBackend, CloverNormKind, CloverRoutingPlan, LayerType, TokenRoute,
    CONFIG_SHA256, INDEX_SHA256,
};
use claymore_runtime::CancellationToken;
use claymore_tensor::Bf16;
use serde_json::{json, Map, Value};

const PINNED_CONFIG_JSON: &str = include_str!("../../../docs/audits/fixtures/clover-config.json");
const A3_REFERENCE_JSON: &str =
    include_str!("../../../docs/audits/fixtures/m114-upstream-reference.json");

/// The precommitted G8.4 criterion. Not a tunable tolerance.
const G8_4_BOUND: f64 = 1.0 / 128.0; // exact 2^-7
/// The denominator convention already established by the repository's
/// differential harness (`compare_sample`): `max(||ref||, f64::EPSILON)`.
const DENOMINATOR_FLOOR: f64 = f64::EPSILON;
/// Pinned upstream provenance, same constants as `m11_4_upstream_differential`.
const UPSTREAM_REVISION: &str = "4b0402b65e523d0183a14c431955438714cb16ff";
const UPSTREAM_SOURCE_SHA256: &str =
    "2584bd5502d6109c2cea9bee2f2ec98f147bbb8954c43858c0315eb4af9ffb0c";

/// Pre-registered protocol and base revisions for the authentic G8 campaign.
/// A run is admissible only when the environment replays exactly these; they
/// are the preregistration anchor, not tunables.
const EXPECTED_PROTOCOL_SHA: &str = "53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09";
const EXPECTED_BASE_SHA: &str = "d134681e37ab7246c051196580d87bd3e52fedfa";

/// Validate a pre-registered reference before any experiment runs. Rejects an
/// absent value, a blank value, the literal `unknown`, and any mismatch.
/// Returns the pinned value so the caller cannot proceed on an unvalidated
/// string.
fn preregistered_reference(
    name: &str,
    provided: Option<String>,
    expected: &str,
) -> Result<String, String> {
    let Some(raw) = provided else {
        return Err(format!(
            "{name}: missing pre-registered reference (expected {expected})"
        ));
    };
    let value = raw.trim();
    if value.is_empty() {
        return Err(format!(
            "{name}: empty pre-registered reference (expected {expected})"
        ));
    }
    if value == "unknown" {
        return Err(format!(
            "{name}: 'unknown' is not an admissible pre-registered reference (expected {expected})"
        ));
    }
    if value != expected {
        return Err(format!(
            "{name}: pre-registered reference mismatch: got {value}, expected {expected}"
        ));
    }
    Ok(expected.to_owned())
}

/// Fail closed unless a dump manifest's provenance `pass_id` is exactly the
/// pass that was requested; a manifest must never be consumed as another pass.
fn bound_pass_id(provenance: &Value, requested: &str) -> Result<(), String> {
    match provenance.get("pass_id").and_then(Value::as_str) {
        Some(id) if id == requested => Ok(()),
        Some(id) => Err(format!(
            "manifest provenance pass_id '{id}' does not match requested pass '{requested}'"
        )),
        None => Err(format!(
            "manifest provenance has no pass_id (requested pass '{requested}')"
        )),
    }
}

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
        // Fail closed on identity: a manifest must belong to the pass it is
        // opened as, so a journal can never be attributed to the wrong pass.
        bound_pass_id(&provenance, pass_id).unwrap_or_else(|error| panic!("{pass_id}: {error}"));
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
                                .map(|value| value.as_u64().expect("shape") as usize)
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

/// The state surface both replay backends expose. The CPU and the CUDA
/// backend keep the same G8-only state API, so one harness drives both.
trait ReplayStateBackend: CloverGraphBackend {
    fn gdn_conv_history(&self, layer: usize) -> &[f32];
    fn gdn_ssm_state(&self, layer: usize) -> &[f32];
    fn kv_cache(&self, layer: usize) -> (&[f32], &[f32]);
    fn load_gdn_state(
        &mut self,
        layer: usize,
        conv_history: &[f32],
        ssm_state: &[f32],
        committed_tokens: usize,
    ) -> Result<(), String>;
    fn load_kv_cache(
        &mut self,
        layer: usize,
        keys: &[f32],
        values: &[f32],
        tokens: usize,
    ) -> Result<(), String>;
}

impl ReplayStateBackend for CloverCpuBackend<CpuDevice> {
    fn gdn_conv_history(&self, layer: usize) -> &[f32] {
        CloverCpuBackend::gdn_conv_history(self, layer)
    }

    fn gdn_ssm_state(&self, layer: usize) -> &[f32] {
        CloverCpuBackend::gdn_ssm_state(self, layer)
    }

    fn kv_cache(&self, layer: usize) -> (&[f32], &[f32]) {
        CloverCpuBackend::kv_cache(self, layer)
    }

    fn load_gdn_state(
        &mut self,
        layer: usize,
        conv_history: &[f32],
        ssm_state: &[f32],
        committed_tokens: usize,
    ) -> Result<(), String> {
        CloverCpuBackend::load_gdn_state(self, layer, conv_history, ssm_state, committed_tokens)
    }

    fn load_kv_cache(
        &mut self,
        layer: usize,
        keys: &[f32],
        values: &[f32],
        tokens: usize,
    ) -> Result<(), String> {
        CloverCpuBackend::load_kv_cache(self, layer, keys, values, tokens)
    }
}

impl ReplayStateBackend for CloverCudaBackend {
    fn gdn_conv_history(&self, layer: usize) -> &[f32] {
        CloverCudaBackend::gdn_conv_history(self, layer)
    }

    fn gdn_ssm_state(&self, layer: usize) -> &[f32] {
        CloverCudaBackend::gdn_ssm_state(self, layer)
    }

    fn kv_cache(&self, layer: usize) -> (&[f32], &[f32]) {
        CloverCudaBackend::kv_cache(self, layer)
    }

    fn load_gdn_state(
        &mut self,
        layer: usize,
        conv_history: &[f32],
        ssm_state: &[f32],
        committed_tokens: usize,
    ) -> Result<(), String> {
        CloverCudaBackend::load_gdn_state(self, layer, conv_history, ssm_state, committed_tokens)
    }

    fn load_kv_cache(
        &mut self,
        layer: usize,
        keys: &[f32],
        values: &[f32],
        tokens: usize,
    ) -> Result<(), String> {
        CloverCudaBackend::load_kv_cache(self, layer, keys, values, tokens)
    }
}

/// One journal row: one measured (pass, sub-pass, layer, metric) pair.
struct Row {
    backend: &'static str,
    pass: String,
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
    /// The measured tensor, retained so the CPU and CUDA arms can be
    /// compared directly after both arms have run.
    actual: Vec<f32>,
}

/// Execution context shared by every row a single layer run produces.
#[derive(Clone, Copy)]
struct RowCtx<'a> {
    backend: &'static str,
    pass: &'a str,
    subpass: &'static str,
    gating: bool,
    layer: usize,
}

fn row(
    ctx: RowCtx<'_>,
    metric: &'static str,
    metrics: &Metrics,
    actual: Vec<f32>,
    note: &'static str,
) -> Row {
    Row {
        backend: ctx.backend,
        pass: ctx.pass.to_owned(),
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
        actual,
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

/// The CPU arm needs a large expert budget: the CPU backend materialises the
/// routed experts it is asked to execute.
fn cpu_budgets(config: &CloverConfig) -> claymore_memory::MemoryBudgets {
    let expert_bytes = (3 * config.moe_intermediate_size * config.hidden_size) as u64 * 2;
    let hard = expert_bytes * 32;
    claymore_memory::MemoryBudgets {
        vram_soft_bytes: hard,
        vram_hard_bytes: hard,
        host_bytes: hard,
        pinned_host_bytes: hard,
        expert_cache_target_bytes: hard,
        expert_cache_max_bytes: hard,
    }
}

/// Run the forced-input single-layer experiment over one dump pass with one
/// backend. The same routine drives the CPU and the CUDA arm.
#[allow(clippy::too_many_arguments)]
fn run_arm<B: ReplayStateBackend>(
    backend_label: &'static str,
    dump_root: &Path,
    pass_id: &str,
    config: &CloverConfig,
    graph: &CloverGraph,
    backend: &mut B,
    gating: bool,
    rows: &mut Vec<Row>,
) -> Vec<String> {
    let dump = Dump::open(dump_root, pass_id);
    println!(
        "[issue-76] pass={pass_id} backend={backend_label} attention=sdpa_bf16 gating={gating} \
         manifest_sha256={} torch={} cuda_used=false",
        dump.manifest_sha256,
        dump.provenance
            .get("torch_version")
            .and_then(Value::as_str)
            .unwrap_or("?"),
    );
    let mut non_finite_reports = Vec::new();
    for subpass in &SUB_PASSES {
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

            // Upstream routing, injected: never re-derived from Claymore
            // logits.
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
            let activation =
                CloverActivation::new(tokens, config.hidden_size, input).expect("layer input");
            let pass_run = PassRun {
                subpass,
                positions: &positions,
                prefix_valid: &prefix_valid,
            };
            let (normalized, attention_out, moe_out, _residual, output) =
                run_one_layer(graph, backend, layer, &pass_run, &activation, &routing);

            // Required metrics (G8.3). `rel_l2` gates under G8.4.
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
                    // read-only contract), so the KV pair is not comparable
                    // there.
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
                    "{pass_id}/{backend_label}/L{layer:02}: {}/{metric}: length",
                    subpass.name
                );
                let metrics = measure(&actual, &reference);
                if metrics.non_finite > 0 {
                    non_finite_reports.push(format!(
                        "{pass_id}/{backend_label}/L{layer:02}: {}/{metric}: {} non-finite",
                        subpass.name, metrics.non_finite
                    ));
                }
                let record = row(
                    RowCtx {
                        backend: backend_label,
                        pass: pass_id,
                        subpass: subpass.name,
                        gating,
                        layer,
                    },
                    metric,
                    &metrics,
                    actual,
                    note,
                );
                println!(
                    "g8,{},{},{},{},{},{},{:.6e},{},{:.6e},{}",
                    record.pass,
                    record.backend,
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
                        backend: backend_label,
                        pass: pass_id,
                        subpass: subpass.name,
                        gating: false,
                        layer,
                    },
                    stage,
                    &metrics,
                    actual,
                    "sub-stage localization, never gated",
                ));
            }
        }
    }
    non_finite_reports
}

/// Serialise one journal row.
fn row_json(record: &Row) -> Value {
    let mut object = Map::new();
    object.insert("kind".to_owned(), Value::from("forced_layer"));
    object.insert("backend".to_owned(), Value::from(record.backend));
    object.insert("pass".to_owned(), Value::from(record.pass.as_str()));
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
    Value::Object(object)
}

/// The exact gated matrix this journal promises.
fn gated_matrix(config: &CloverConfig) -> Value {
    let gdn_layers: Vec<usize> = (0..config.layer_types.len())
        .filter(|&layer| config.layer_types[layer] == LayerType::LinearAttention)
        .collect();
    let attention_layers: Vec<usize> = (0..config.layer_types.len())
        .filter(|&layer| config.layer_types[layer] == LayerType::FullAttention)
        .collect();
    let all_layers: Vec<usize> = (0..config.layer_types.len()).collect();
    json!({
        "subpasses": SUB_PASSES.iter().map(|subpass| subpass.name).collect::<Vec<_>>(),
        "gdn_layers": gdn_layers,
        "attention_layers": attention_layers,
        "all_layers": all_layers,
        "kv_preview_excluded": SUB_PASSES
            .iter()
            .filter(|subpass| subpass.preview)
            .map(|subpass| subpass.name)
            .collect::<Vec<_>>(),
    })
}

fn write_journal(path: &Path, document: &Value) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create journal directory");
        }
    }
    fs::write(
        path,
        serde_json::to_vec_pretty(document).expect("serialize journal"),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    println!("[issue-76] journal written to {}", path.display());
}

#[test]
#[ignore = "requires the authentic pinned checkpoint, the G8.1 dump and a CUDA device"]
fn g8_cuda_forced_layer_replay() {
    let code_sha = env::var("CODE_SHA")
        .expect("CODE_SHA must be set by the issue #76 campaign script");
    assert_eq!(
        code_sha.len(),
        40,
        "CODE_SHA must be a full 40-character Git commit SHA"
    );
    let dump_root = env_path("CLAYMORE_M11_G8_DIR");
    let out_path = env_path("CLAYMORE_M11_G8_OUT");
    let comparison_path = env::var_os("CLAYMORE_M11_G8_CUDA_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let mut name = out_path
                .file_name()
                .unwrap_or_else(|| panic!("{}: journal path has no file name", out_path.display()))
                .to_os_string();
            name.push("-cpu-cuda");
            out_path.with_file_name(name)
        });
    let protocol_sha = preregistered_reference(
        "CLAYMORE_M11_G8_PROTOCOL_SHA",
        env::var("CLAYMORE_M11_G8_PROTOCOL_SHA").ok(),
        EXPECTED_PROTOCOL_SHA,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let base_sha = preregistered_reference(
        "CLAYMORE_M11_G8_BASE_SHA",
        env::var("CLAYMORE_M11_G8_BASE_SHA").ok(),
        EXPECTED_BASE_SHA,
    )
    .unwrap_or_else(|error| panic!("{error}"));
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

    // The pinned A3 fixture must remain loadable and must refer to the same
    // upstream revision as the dump, so a stale fixture can never silently
    // accompany a fresh dump.
    let a3_reference: Value =
        serde_json::from_str(A3_REFERENCE_JSON).expect("pinned A3 reference must parse");
    assert!(
        A3_REFERENCE_JSON.contains(UPSTREAM_REVISION),
        "pinned A3 reference does not name the pinned upstream revision"
    );
    assert_eq!(
        a3_reference.get("source_revision").and_then(Value::as_str),
        Some(UPSTREAM_REVISION),
        "pinned A3 reference upstream revision"
    );

    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    config.validate_pinned().unwrap();
    let checkpoint = checkpoint_root();
    let inventory = CloverCheckpointInventory::inspect_pinned(&checkpoint, &config)
        .expect("pinned inventory inspection failed");
    inventory.validate_pinned_tensor_schema().unwrap();
    assert_eq!(inventory.identity().index_sha256, INDEX_SHA256);
    let graph = CloverGraph::new_pinned(config.clone()).expect("pinned graph");

    let mut cuda_rows: Vec<Row> = Vec::new();
    let mut cpu_rows: Vec<Row> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    for pass_id in &pass_ids {
        println!("[issue-76] starting CUDA arm for pass {pass_id}");
        let cuda_inventory = CloverCheckpointInventory::inspect_pinned(&checkpoint, &config)
            .expect("pinned inventory inspection failed for the CUDA arm");
        let cuda_options = CloverCudaBackendOptions {
            attention_dtype: CloverAttentionDtype::SdpaBf16,
            device_ordinal: 0,
            ..CloverCudaBackendOptions::default()
        };
        let host_bytes = cuda_options.budgets.host_bytes;
        let mut cuda_backend = CloverCudaBackend::new(&config, cuda_inventory, cuda_options)
            .expect("CUDA backend construction failed");
        notes.extend(run_arm(
            "cuda",
            &dump_root,
            pass_id,
            &config,
            &graph,
            &mut cuda_backend,
            true,
            &mut cuda_rows,
        ));
        let vram_usage = cuda_backend
            .memory()
            .usage_bytes(claymore_core::MemoryTier::Vram);
        let snapshot = cuda_backend
            .memory()
            .snapshot(host_bytes, host_bytes)
            .expect("CUDA memory snapshot failed");
        println!(
            "[issue-76] cuda vram_usage_bytes={vram_usage} vram_total_bytes={} vram_free_bytes={}",
            snapshot.vram_total_bytes, snapshot.vram_free_bytes,
        );
        drop(cuda_backend);

        println!("[issue-76] starting CPU arm for pass {pass_id}");
        let cpu_inventory = CloverCheckpointInventory::inspect_pinned(&checkpoint, &config)
            .expect("pinned inventory inspection failed for the CPU arm");
        let mut cpu_backend = CloverCpuBackend::new(
            &config,
            cpu_inventory,
            CloverCpuBackendOptions {
                expert_budgets: cpu_budgets(&config),
                eviction: claymore_memory::EvictionPolicy::Lru,
                cancellation: Some(CancellationToken::new()),
                attention_dtype: CloverAttentionDtype::SdpaBf16,
            },
        )
        .expect("CPU backend construction failed");
        notes.extend(run_arm(
            "cpu",
            &dump_root,
            pass_id,
            &config,
            &graph,
            &mut cpu_backend,
            false,
            &mut cpu_rows,
        ));
    }

    // The CUDA arm carries the precommitted G8.4 criterion.
    let gated: Vec<&Row> = cuda_rows.iter().filter(|record| record.gating).collect();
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
        "[issue-76] gated_pairs={} outside={} worst_rel_l2={:.6e} bound={:.6e} verdict={verdict}",
        gated.len(),
        outside.len(),
        worst,
        G8_4_BOUND,
    );
    for record in &outside {
        println!(
            "[issue-76] OUTSIDE {}/{} L{:02}/{} rel_l2={:.6e} norm_ratio={} max_abs={:.6e}",
            record.pass,
            record.subpass,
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
        println!("[issue-76] NON-FINITE {note}");
    }

    // The CUDA journal mirrors the CPU harness's journal shape.
    let mut document = Map::new();
    document.insert("issue".to_owned(), Value::from(76));
    document.insert("gate".to_owned(), Value::from("G8"));
    document.insert("code_sha".to_owned(), Value::from(code_sha.as_str()));
    document.insert(
        "checkpoint_config_sha256".to_owned(),
        Value::from(CONFIG_SHA256),
    );
    document.insert(
        "checkpoint_index_sha256".to_owned(),
        Value::from(INDEX_SHA256),
    );
    document.insert("g8_4_matrix".to_owned(), gated_matrix(&config));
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
    document.insert(
        "rows".to_owned(),
        Value::Array(cuda_rows.iter().map(row_json).collect()),
    );
    write_journal(&out_path, &Value::Object(document));

    // The CPU/CUDA comparison journal: the CPU relative-L2 against upstream,
    // the CUDA relative-L2 against upstream, and the direct CPU-vs-CUDA
    // relative-L2. The direct difference is published as measured and has no
    // second bound.
    let mut comparison_rows: Vec<Value> = Vec::new();
    let mut comparison_worst = 0.0f64;
    for cuda_row in &cuda_rows {
        let Some(cpu_row) = cpu_rows.iter().find(|cpu_row| {
            cpu_row.pass == cuda_row.pass
                && cpu_row.subpass == cuda_row.subpass
                && cpu_row.layer == cuda_row.layer
                && cpu_row.metric == cuda_row.metric
        }) else {
            continue;
        };
        assert_eq!(
            cpu_row.actual.len(),
            cuda_row.actual.len(),
            "CPU/CUDA tensor length mismatch for {}/{}/L{:02}/{}",
            cuda_row.pass,
            cuda_row.subpass,
            cuda_row.layer,
            cuda_row.metric,
        );
        let direct = measure(&cpu_row.actual, &cuda_row.actual);
        comparison_worst = comparison_worst.max(direct.rel_l2);
        let mut object = Map::new();
        object.insert("pass".to_owned(), Value::from(cpu_row.pass.as_str()));
        object.insert("subpass".to_owned(), Value::from(cpu_row.subpass));
        object.insert("layer".to_owned(), Value::from(cpu_row.layer as u64));
        object.insert("metric".to_owned(), Value::from(cpu_row.metric));
        object.insert("gating".to_owned(), Value::from(cuda_row.gating));
        object.insert("values".to_owned(), Value::from(cpu_row.values as u64));
        object.insert("cpu_rel_l2".to_owned(), Value::from(cpu_row.rel_l2));
        object.insert("cuda_rel_l2".to_owned(), Value::from(cuda_row.rel_l2));
        object.insert("cpu_cuda_rel_l2".to_owned(), Value::from(direct.rel_l2));
        object.insert(
            "cpu_cuda_norm_ratio".to_owned(),
            direct.norm_ratio.map_or(Value::Null, Value::from),
        );
        object.insert("cpu_cuda_max_abs".to_owned(), Value::from(direct.max_abs));
        object.insert(
            "cpu_non_finite".to_owned(),
            Value::from(cpu_row.non_finite as u64),
        );
        object.insert(
            "cuda_non_finite".to_owned(),
            Value::from(cuda_row.non_finite as u64),
        );
        object.insert("bound".to_owned(), Value::from(G8_4_BOUND));
        object.insert(
            "cuda_inside_bound".to_owned(),
            Value::from(cuda_row.inside_bound),
        );
        comparison_rows.push(Value::Object(object));
    }
    let mut comparison_document = Map::new();
    comparison_document.insert("issue".to_owned(), Value::from(76));
    comparison_document.insert("gate".to_owned(), Value::from("G8"));
    comparison_document.insert("kind".to_owned(), Value::from("cpu_cuda_comparison"));
    comparison_document.insert("code_sha".to_owned(), Value::from(code_sha.as_str()));
    comparison_document.insert(
        "checkpoint_config_sha256".to_owned(),
        Value::from(CONFIG_SHA256),
    );
    comparison_document.insert(
        "checkpoint_index_sha256".to_owned(),
        Value::from(INDEX_SHA256),
    );
    comparison_document.insert("g8_4_matrix".to_owned(), gated_matrix(&config));
    comparison_document.insert("bound".to_owned(), Value::from(G8_4_BOUND));
    comparison_document.insert(
        "denominator".to_owned(),
        Value::from("rel_l2 = ||actual-reference||_2 / max(||reference||_2, f64::EPSILON)"),
    );
    comparison_document.insert(
        "pass_ids".to_owned(),
        Value::from(pass_ids.iter().map(|id| id.as_str()).collect::<Vec<_>>()),
    );
    comparison_document.insert("summary".to_owned(), {
        let mut summary = Map::new();
        summary.insert(
            "pairs".to_owned(),
            Value::from(comparison_rows.len() as u64),
        );
        summary.insert(
            "worst_cpu_cuda_rel_l2".to_owned(),
            Value::from(comparison_worst),
        );
        summary.insert("cpu_cuda_bound".to_owned(), Value::Null);
        Value::Object(summary)
    });
    comparison_document.insert("rows".to_owned(), Value::Array(comparison_rows));
    write_journal(&comparison_path, &Value::Object(comparison_document));

    assert!(notes.is_empty(), "non-finite values measured: {notes:?}");
    assert!(
        outside.is_empty(),
        "{outside_len} gated CUDA (pass, sub-pass, layer, metric) pairs outside the precommitted 2^-7 bound; see {verdict} above",
        outside_len = outside.len()
    );
}
