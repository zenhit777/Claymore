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
use claymore_model_clover::weights::CloverCpuWeightStore;
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverCheckpointInventory, CloverConfig,
    CloverCpuBackend, CloverCpuBackendOptions, CloverGraph, CloverGraphBackend, CloverNormKind,
    CloverRoutingPlan, LayerType, TokenRoute, CONFIG_SHA256, INDEX_SHA256,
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

/// Pre-registered protocol and base revisions for the authentic G8 / G8.5
/// campaigns. A run is admissible only when the environment replays exactly
/// these; they are the preregistration anchor, not tunables.
const EXPECTED_PROTOCOL_SHA: &str = "53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09";
const EXPECTED_BASE_SHA: &str = "d134681e37ab7246c051196580d87bd3e52fedfa";

/// Validate a pre-registered reference before any experiment runs. Rejects an
/// absent value, a blank value, the literal `unknown`, and any mismatch. Returns
/// the pinned value so the caller cannot proceed on an unvalidated string.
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

/// Reproduce A3's sampled relative-L2 domain using the exact strided indices
/// from its pinned fixture. This is diagnostic only; G8.5's primary metric
/// remains the full-tensor measurement above.
fn measure_strided(actual: &[f32], reference: &[f32], stride: usize) -> Metrics {
    assert!(stride > 0, "stride must be non-zero");
    assert_eq!(
        actual.len(),
        reference.len(),
        "strided metric length mismatch"
    );
    let sampled_actual: Vec<f32> = actual.iter().step_by(stride).copied().collect();
    let sampled_reference: Vec<f32> = reference.iter().step_by(stride).copied().collect();
    measure(&sampled_actual, &sampled_reference)
}

/// A3 compares KV cache rows independently and reports the worst row's
/// sampled L2. Preserve that aggregation instead of flattening all tokens.
fn worst_row_strided_rel_l2(
    actual: &[f32],
    reference: &[f32],
    row_width: usize,
    stride: usize,
) -> f64 {
    assert!(row_width > 0, "row width must be non-zero");
    assert!(stride > 0, "stride must be non-zero");
    assert_eq!(actual.len(), reference.len(), "KV metric length mismatch");
    assert_eq!(
        actual.len() % row_width,
        0,
        "KV metric must contain whole rows"
    );
    actual
        .chunks_exact(row_width)
        .zip(reference.chunks_exact(row_width))
        .map(|(actual_row, reference_row)| {
            measure_strided(actual_row, reference_row, stride).rel_l2
        })
        .fold(0.0, f64::max)
}

/// Ensure the full G8 dump and the A3 fixture refer to the same upstream
/// values at every sampled index before comparing their sampled statistics.
fn assert_a3_sample_matches(
    full_reference: &[f32],
    sample_values: &[Value],
    stride: usize,
    context: &str,
) {
    assert!(stride > 0, "{context}: stride must be non-zero");
    let selected: Vec<f32> = full_reference.iter().step_by(stride).copied().collect();
    assert_eq!(
        selected.len(),
        sample_values.len(),
        "{context}: A3 sample length does not match the G8 full reference"
    );
    for (index, (full, sample)) in selected.iter().zip(sample_values).enumerate() {
        let sample = sample
            .as_f64()
            .unwrap_or_else(|| panic!("{context}: A3 sample {index} is not numeric"));
        // The upstream reference is stored as f32. serde_json's f64 deserializer is not
        // correctly rounded, so an exact f64 comparison against f64::from(f32) fails by 1
        // ULP on some f32 values (observed: prefill/L00/gdn_ssm_state sampled index 6).
        // Compare at the reference's stored precision: any genuine reference difference
        // at f32 still fails; only the JSON-parse rounding noise is ignored.
        assert_eq!(
            *full, sample as f32,
            "{context}: A3/G8 upstream reference differs at sampled index {index} \
             (G8 f32 {full} vs A3 f32 {})",
            sample as f32,
        );
    }
}

/// KV counterpart of the A3 sample check: A3 samples each token row
/// independently, with its own stride within the head-width dimension.
fn assert_a3_kv_samples_match(
    full_reference: &[f32],
    a3_rows: &[Value],
    row_width: usize,
    stride: usize,
    context: &str,
) {
    assert!(row_width > 0, "{context}: row width must be non-zero");
    assert!(stride > 0, "{context}: stride must be non-zero");
    assert_eq!(
        full_reference.len() % row_width,
        0,
        "{context}: incomplete KV row"
    );
    let rows = full_reference.len() / row_width;
    assert_eq!(rows, a3_rows.len(), "{context}: A3/G8 token-row count");
    for (row, a3_row) in a3_rows.iter().enumerate() {
        let sample_values = a3_row
            .get("sample_values")
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("{context}: A3 row {row} has no sample_values"));
        let start = row * row_width;
        assert_a3_sample_matches(
            &full_reference[start..start + row_width],
            sample_values,
            stride,
            &format!("{context}/row-{row}"),
        );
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

    // The exact gated matrix this journal promises. `tools/m11/g8_report.py`
    // recomputes it and refuses any gated set that is not identical, so a
    // missing pass, missing sub-pass, missing pair or duplicate can never be
    // reported as "satisfied".
    let matrix_dump = Dump::open(&dump_root, pass_ids.first().expect("non-empty pass list"));
    let matrix_config =
        CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    matrix_config.validate_pinned().unwrap();
    let mut subpass_names: Vec<String> = SUB_PASSES
        .iter()
        .map(|subpass| subpass.name.to_owned())
        .collect();
    subpass_names.extend(
        discovered_g3_subpasses(&matrix_dump)
            .iter()
            .map(|subpass| subpass.name.to_owned()),
    );
    let gdn_layers: Vec<usize> = (0..matrix_config.layer_types.len())
        .filter(|&layer| matrix_config.layer_types[layer] == LayerType::LinearAttention)
        .collect();
    let attention_layers: Vec<usize> = (0..matrix_config.layer_types.len())
        .filter(|&layer| matrix_config.layer_types[layer] == LayerType::FullAttention)
        .collect();
    let all_layers: Vec<usize> = (0..matrix_config.layer_types.len()).collect();
    let kv_preview_excluded: Vec<&str> = SUB_PASSES
        .iter()
        .filter(|subpass| subpass.preview)
        .map(|subpass| subpass.name)
        .collect();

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
    document.insert(
        "g8_4_matrix".to_owned(),
        json!({
            "subpasses": subpass_names,
            "gdn_layers": gdn_layers,
            "attention_layers": attention_layers,
            "all_layers": all_layers,
            "kv_preview_excluded": kv_preview_excluded,
        }),
    );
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

// ---------------------------------------------------------------------------
// G8.5 — full-graph natural vs upstream-injected routing (protocol §7, the
// `full_graph_pinned` journal promised in the module docs). The forced-layer
// arm measures per-layer exactness with upstream inputs and states; this arm
// measures accumulation over the whole 40-layer causal graph, once under
// Claymore's natural routing and once under upstream's routing injected at
// every layer, on the architect-pinned prompt plus the three additional G3
// prompts, with the same eligible attention arms as G8 (SdpaBf16 gating,
// F32 informative). States advance by Claymore itself. Characterization
// only: never part of G8.4, never averaged, never gated.
// ---------------------------------------------------------------------------

/// The dump sub-pass replaying the architect-pinned prompt causally.
const G85_SUBPASS_PINNED: &str = "prefill";

/// Upstream routing of one layer: per token, `(expert, weight)` pairs sorted
/// by ascending expert id (upstream's accumulation order).
type PinnedLayerRows = Vec<Vec<(usize, f32)>>;

/// Group dumped ids/weights (flat `[tokens, top_k]`) per token and sort each
/// row by ascending expert id. Same contract as `token_rows`.
fn g85_pinned_rows(ids: &[usize], weights: &[f32], top_k: usize) -> PinnedLayerRows {
    assert_eq!(ids.len(), weights.len(), "routing ids and weights length");
    assert_eq!(
        ids.len() % top_k,
        0,
        "routing payload must be rows of top-k"
    );
    ids.chunks(top_k)
        .zip(weights.chunks(top_k))
        .map(|(id_row, weight_row)| {
            let mut row: Vec<(usize, f32)> = id_row
                .iter()
                .zip(weight_row)
                .map(|(id, weight)| (*id, *weight))
                .collect();
            row.sort_by_key(|(expert, _)| *expert);
            row
        })
        .collect()
}

/// The hidden state entering layer `i` is the previous layer's output. The
/// final layer output is captured at the input to `final_norm`, because
/// `CloverGraph::forward_causal` returns the already-normalized hidden state.
/// Maps the 40 layer-entry states and that pre-normalization residual to the
/// 40 per-layer outputs, aligned with the upstream `layer_output` dumps.
fn g85_layer_outputs(
    hidden_before: &[Vec<Bf16>],
    final_hidden_before_norm: &[Bf16],
) -> Vec<Vec<Bf16>> {
    let mut outputs: Vec<Vec<Bf16>> = hidden_before[1..].to_vec();
    outputs.push(final_hidden_before_norm.to_vec());
    outputs
}

/// Project logits from the causal graph's returned hidden state. The graph has
/// already applied `final_norm`; this helper must not normalize it again.
fn g85_lm_head_from_final_hidden<B: CloverGraphBackend>(
    backend: &mut B,
    final_hidden: &CloverActivation,
) -> Result<Vec<f32>, String> {
    backend.lm_head(final_hidden)
}

/// Prompt tokens and dump sub-pass names from the G8.1 manifest provenance:
/// the architect-pinned prompt is the `prefill` sub-pass; each additional G3
/// prompt carries the sub-pass name the dumper recorded.
fn g85_subpass_prompts(provenance: &Value) -> Vec<(String, Vec<u32>)> {
    let mut prompts = Vec::new();
    let pinned = provenance
        .get("prompt_token_ids")
        .and_then(Value::as_array)
        .expect("provenance.prompt_token_ids");
    prompts.push((
        G85_SUBPASS_PINNED.to_owned(),
        pinned
            .iter()
            .map(|id| id.as_u64().expect("pinned prompt token id") as u32)
            .collect(),
    ));
    let g3 = provenance
        .get("g3_prompts")
        .and_then(Value::as_array)
        .expect("provenance.g3_prompts");
    assert!(
        g3.len() >= 3,
        "G8.5 needs at least three additional G3 prompts"
    );
    for entry in g3 {
        let subpass = entry
            .get("subpass")
            .and_then(Value::as_str)
            .expect("g3 prompt subpass name")
            .to_owned();
        let tokens = entry
            .get("token_ids")
            .and_then(Value::as_array)
            .expect("g3 prompt token_ids")
            .iter()
            .map(|id| id.as_u64().expect("g3 prompt token id") as u32)
            .collect();
        prompts.push((subpass, tokens));
    }
    let mut names: Vec<&str> = prompts.iter().map(|(name, _)| name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(
        names.len(),
        prompts.len(),
        "sub-pass names must be distinct"
    );
    prompts
}

impl Dump {
    /// Read one dumped tensor as f32 whatever its stored dtype (f32 or
    /// bf16-u16), for tensors whose dtype follows the upstream model's own
    /// choice (e.g. LM-head logits).
    fn f32_any(&self, relative: &str) -> (Vec<f32>, Vec<usize>) {
        let entry = self
            .files
            .get(&format!("{relative}.f32.bin"))
            .or_else(|| self.files.get(&format!("{relative}.bf16-u16.bin")))
            .unwrap_or_else(|| panic!("{}: no f32 or bf16 dump entry", relative));
        if entry.dtype == "f32" {
            self.f32s(relative)
        } else {
            let (values, shape) = self.bf16s(relative);
            (widened(&values), shape)
        }
    }
}

/// The G3 perturbation campaign, applied while upstream routing stays pinned.
/// Baseline plus the twelve admissible perturbations from the two G3 injection
/// families. The route plan is never re-derived for a G8.5 variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum G85Order {
    Blocked64,
    Blocked256,
    Pairwise,
    Reverse,
}

impl G85Order {
    fn label(self) -> &'static str {
        match self {
            Self::Blocked64 => "blocked_64",
            Self::Blocked256 => "blocked_256",
            Self::Pairwise => "pairwise",
            Self::Reverse => "reverse",
        }
    }

    fn all() -> [Self; 4] {
        [
            Self::Blocked64,
            Self::Blocked256,
            Self::Pairwise,
            Self::Reverse,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum G85Variant {
    Baseline,
    RouterLogitsUlp { seed: u64, up: bool },
    RouterOrder(G85Order),
    LayerZeroInputUlp { seed: u64, up: bool },
}

impl G85Variant {
    /// Baseline plus the same twelve perturbation labels admitted by G3.
    fn all() -> Vec<Self> {
        let mut variants = vec![Self::Baseline];
        for seed in [1u64, 2] {
            for up in [true, false] {
                variants.push(Self::RouterLogitsUlp { seed, up });
            }
        }
        variants.extend(G85Order::all().map(Self::RouterOrder));
        for seed in [1u64, 2] {
            for up in [true, false] {
                variants.push(Self::LayerZeroInputUlp { seed, up });
            }
        }
        variants
    }

    fn label(self) -> String {
        match self {
            Self::Baseline => "baseline".to_owned(),
            Self::RouterLogitsUlp { seed, up } => format!(
                "router_logits_ulp_{}_s{}",
                if up { "up" } else { "down" },
                seed
            ),
            Self::RouterOrder(order) => format!("router_order_{}", order.label()),
            Self::LayerZeroInputUlp { seed, up } => format!(
                "layer0_input_ulp_{}_s{}",
                if up { "up" } else { "down" },
                seed
            ),
        }
    }
}

const G85_PERTURB_EVERY: u64 = 8;

const fn g85_mix(index: usize, seed: u64) -> u64 {
    (index as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
}

fn g85_bf16_ulp(value: f32, up: bool) -> f32 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let stored = Bf16::from_f32(value);
    assert_eq!(
        stored.to_f32(),
        value,
        "a G8.5 ULP perturbation requires a BF16-representable operand"
    );
    let step = if value.is_sign_negative() { -1 } else { 1 };
    let delta = if up { step } else { -step };
    let bits = i32::from(stored.to_bits()) + delta;
    Bf16::from_bits(u16::try_from(bits).expect("ULP step escapes the BF16 range")).to_f32()
}

fn g85_apply_router_ulp_perturbation(
    logits: &mut [f32],
    layer: usize,
    seed: u64,
    up: bool,
) -> bool {
    if layer != 0 {
        return false;
    }
    let mut changed = false;
    for (index, value) in logits.iter_mut().enumerate() {
        if g85_mix(index, seed) % G85_PERTURB_EVERY == 0 {
            let perturbed = g85_bf16_ulp(*value, up);
            changed |= perturbed != *value;
            *value = perturbed;
        }
    }
    changed
}

fn g85_apply_layer_zero_input_perturbation(
    input: &CloverActivation,
    seed: u64,
    up: bool,
) -> Option<CloverActivation> {
    let mut values = input.values().to_vec();
    let mut changed = false;
    for (index, value) in values.iter_mut().enumerate() {
        if g85_mix(index, seed) % G85_PERTURB_EVERY == 0 {
            let original = value.to_f32();
            let perturbed = g85_bf16_ulp(original, up);
            changed |= perturbed != original;
            *value = Bf16::from_f32(perturbed);
        }
    }
    if changed {
        Some(
            CloverActivation::new(input.tokens(), input.hidden_size(), values)
                .expect("G8.5 perturbation preserves activation shape"),
        )
    } else {
        None
    }
}

fn g85_dot_blocked(input: &[Bf16], weights: &[Bf16], chunk: usize) -> f32 {
    let mut partials = Vec::with_capacity(input.len().div_ceil(chunk));
    for offset in (0..input.len()).step_by(chunk) {
        let end = (offset + chunk).min(input.len());
        let mut partial = 0.0f32;
        for index in offset..end {
            partial += input[index].to_f32() * weights[index].to_f32();
        }
        partials.push(partial);
    }
    partials.into_iter().fold(0.0f32, |sum, part| sum + part)
}

fn g85_dot_pairwise(input: &[Bf16], weights: &[Bf16]) -> f32 {
    let mut level: Vec<f32> = input
        .iter()
        .zip(weights)
        .map(|(left, right)| left.to_f32() * right.to_f32())
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut index = 0;
        while index < level.len() {
            if index + 1 < level.len() {
                next.push(level[index] + level[index + 1]);
                index += 2;
            } else {
                next.push(level[index]);
                index += 1;
            }
        }
        level = next;
    }
    level.into_iter().next().unwrap_or(0.0)
}

fn g85_project_router_logits_ordered(
    input: &[Bf16],
    tokens: usize,
    hidden_size: usize,
    num_experts: usize,
    router_weight: &[Bf16],
    order: G85Order,
) -> Vec<f32> {
    assert_eq!(input.len(), tokens * hidden_size);
    assert_eq!(router_weight.len(), num_experts * hidden_size);
    let mut logits = Vec::with_capacity(tokens * num_experts);
    for token in 0..tokens {
        let row = &input[token * hidden_size..(token + 1) * hidden_size];
        for expert in 0..num_experts {
            let weights = &router_weight[expert * hidden_size..(expert + 1) * hidden_size];
            let sum = match order {
                G85Order::Blocked64 => g85_dot_blocked(row, weights, 64),
                G85Order::Blocked256 => g85_dot_blocked(row, weights, 256),
                G85Order::Pairwise => g85_dot_pairwise(row, weights),
                G85Order::Reverse => row
                    .iter()
                    .zip(weights)
                    .rev()
                    .fold(0.0f32, |sum, (left, right)| {
                        sum + left.to_f32() * right.to_f32()
                    }),
            };
            logits.push(Bf16::from_f32(sum).to_f32());
        }
    }
    logits
}

#[derive(Clone, Default)]
struct G85StateSnapshot {
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

trait G85StateReader {
    fn g85_conv_state(&self, layer: usize) -> Vec<f32>;
    fn g85_ssm_state(&self, layer: usize) -> Vec<f32>;
    fn g85_kv_keys(&self, layer: usize) -> Vec<f32>;
    fn g85_kv_values(&self, layer: usize) -> Vec<f32>;
}

impl G85StateReader for CloverCpuBackend<claymore_device::CpuDevice> {
    fn g85_conv_state(&self, layer: usize) -> Vec<f32> {
        self.gdn_conv_history(layer).to_vec()
    }

    fn g85_ssm_state(&self, layer: usize) -> Vec<f32> {
        self.gdn_ssm_state(layer).to_vec()
    }

    fn g85_kv_keys(&self, layer: usize) -> Vec<f32> {
        self.kv_cache(layer).0.to_vec()
    }

    fn g85_kv_values(&self, layer: usize) -> Vec<f32> {
        self.kv_cache(layer).1.to_vec()
    }
}

fn g85_snapshot(reader: &impl G85StateReader, layers: usize) -> G85StateSnapshot {
    G85StateSnapshot {
        conv: (0..layers)
            .map(|layer| reader.g85_conv_state(layer))
            .collect(),
        ssm: (0..layers)
            .map(|layer| reader.g85_ssm_state(layer))
            .collect(),
        keys: (0..layers).map(|layer| reader.g85_kv_keys(layer)).collect(),
        values: (0..layers)
            .map(|layer| reader.g85_kv_values(layer))
            .collect(),
    }
}

fn g85_upstream_state(dump: &Dump, subpass: &str, config: &CloverConfig) -> G85StateSnapshot {
    let mut state = G85StateSnapshot::default();
    for (layer, layer_type) in config.layer_types.iter().enumerate() {
        if *layer_type == LayerType::LinearAttention {
            let (conv, _) = dump.bf16s(&format!("{subpass}/L{layer:02}_gdn/conv_state_post"));
            let (ssm, _) = dump.f32s(&format!("{subpass}/L{layer:02}_gdn/ssm_state_post"));
            state.conv.push(widened(&conv));
            state.ssm.push(ssm);
            state.keys.push(Vec::new());
            state.values.push(Vec::new());
        } else {
            let (keys, shape) =
                dump.bf16s(&format!("{subpass}/L{layer:02}_full_attention/kv_key_post"));
            let (values, _) = dump.bf16s(&format!(
                "{subpass}/L{layer:02}_full_attention/kv_value_post"
            ));
            let tokens = shape[2];
            let heads = shape[1];
            let head_dim = shape[3];
            state.conv.push(Vec::new());
            state.ssm.push(Vec::new());
            state
                .keys
                .push(kv_token_major(&widened(&keys), tokens, heads, head_dim));
            state
                .values
                .push(kv_token_major(&widened(&values), tokens, heads, head_dim));
        }
    }
    state
}

/// Backend decorator that injects upstream's routing plan at every layer and
/// captures the hidden state entering each layer (the previous layer's
/// output) without perturbing any other stage.
struct FullGraphRecorder<'a, B> {
    inner: &'a mut B,
    pinned: Option<Vec<PinnedLayerRows>>,
    hidden_before: Vec<Vec<Bf16>>,
    final_hidden_before_norm: Option<Vec<Bf16>>,
    swapped: usize,
    variant: G85Variant,
    router_weights: Vec<Vec<Bf16>>,
    hidden_size: usize,
    num_experts: usize,
}

impl<'a, B> FullGraphRecorder<'a, B> {
    fn new(inner: &'a mut B, pinned: Option<Vec<PinnedLayerRows>>) -> Self {
        Self::with_variant(inner, pinned, G85Variant::Baseline, Vec::new(), 0, 0)
    }

    fn with_variant(
        inner: &'a mut B,
        pinned: Option<Vec<PinnedLayerRows>>,
        variant: G85Variant,
        router_weights: Vec<Vec<Bf16>>,
        hidden_size: usize,
        num_experts: usize,
    ) -> Self {
        FullGraphRecorder {
            inner,
            pinned,
            hidden_before: Vec::new(),
            final_hidden_before_norm: None,
            swapped: 0,
            variant,
            router_weights,
            hidden_size,
            num_experts,
        }
    }

    fn take(self) -> (Vec<Vec<Bf16>>, Option<Vec<Bf16>>, usize) {
        (
            self.hidden_before,
            self.final_hidden_before_norm,
            self.swapped,
        )
    }
}

impl<B: CloverGraphBackend> CloverGraphBackend for FullGraphRecorder<'_, B> {
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<CloverActivation, String> {
        self.inner.embed_tokens(token_ids)
    }

    fn rms_norm(
        &mut self,
        layer: usize,
        kind: CloverNormKind,
        input: &CloverActivation,
    ) -> Result<CloverActivation, String> {
        if kind == CloverNormKind::Input {
            self.hidden_before.push(input.values().to_vec());
            let _ = layer;
        }
        self.inner.rms_norm(layer, kind, input)
    }

    fn forward_gdn(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        let perturbed = match self.variant {
            G85Variant::LayerZeroInputUlp { seed, up } if layer == 0 => {
                g85_apply_layer_zero_input_perturbation(input, seed, up)
            }
            _ => None,
        };
        self.inner
            .forward_gdn(layer, perturbed.as_ref().unwrap_or(input), valid, preview)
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
        let perturbed = match self.variant {
            G85Variant::LayerZeroInputUlp { seed, up } if layer == 0 => {
                g85_apply_layer_zero_input_perturbation(input, seed, up)
            }
            _ => None,
        };
        self.inner.forward_full_attention(
            layer,
            perturbed.as_ref().unwrap_or(input),
            valid,
            prefix_valid,
            positions,
            preview,
        )
    }

    fn router_logits(
        &mut self,
        layer: usize,
        input: &CloverActivation,
    ) -> Result<Vec<f32>, String> {
        let mut logits = match self.variant {
            G85Variant::RouterOrder(order) => {
                let weights = self.router_weights.get(layer).ok_or_else(|| {
                    format!("L{layer}: G8.5 router-order weights were not loaded")
                })?;
                g85_project_router_logits_ordered(
                    input.values(),
                    input.tokens(),
                    self.hidden_size,
                    self.num_experts,
                    weights,
                    order,
                )
            }
            _ => self.inner.router_logits(layer, input)?,
        };
        if let G85Variant::RouterLogitsUlp { seed, up } = self.variant {
            g85_apply_router_ulp_perturbation(&mut logits, layer, seed, up);
        }
        Ok(logits)
    }

    fn forward_moe(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        routing: &CloverRoutingPlan,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        let injected = self
            .pinned
            .as_ref()
            .and_then(|layers| layers.get(layer))
            .map(|rows| pinned_plan(rows));
        if injected.is_some() {
            self.swapped += 1;
        }
        let effective = injected.as_ref().unwrap_or(routing);
        self.inner
            .forward_moe(layer, input, effective, valid, preview)
    }

    fn final_norm(&mut self, input: &CloverActivation) -> Result<CloverActivation, String> {
        self.final_hidden_before_norm = Some(input.values().to_vec());
        self.inner.final_norm(input)
    }

    fn lm_head(&mut self, input: &CloverActivation) -> Result<Vec<f32>, String> {
        self.inner.lm_head(input)
    }

    fn reset_session(&mut self) -> Result<(), String> {
        self.inner.reset_session()
    }
}

/// Terminal top-k overlap between Claymore and upstream logits, last row.
fn g85_top_overlap(actual: &[f32], reference: &[f32], vocabulary: usize, k: usize) -> usize {
    let top = |values: &[f32]| -> Vec<usize> {
        let row = &values[values.len() - vocabulary..];
        let mut indices: Vec<usize> = (0..vocabulary).collect();
        indices.sort_unstable_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap().reverse());
        indices.truncate(k);
        indices
    };
    let actual_top = top(actual);
    let reference_top = top(reference);
    actual_top
        .iter()
        .filter(|index| reference_top.contains(index))
        .count()
}

#[test]
#[ignore = "requires the authentic pinned checkpoint and the G8.1 dump"]
fn g8_5_full_graph_natural_vs_injected() {
    let dump_root = env_path("CLAYMORE_M11_G8_DIR");
    let out_path = env_path("CLAYMORE_M11_G85_OUT");
    let pass_id = env::var("CLAYMORE_M11_G8_PASS_IDS").unwrap_or_else(|_| "run-a".to_owned());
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
    let dump = Dump::open(&dump_root, &pass_id);
    let prompts = g85_subpass_prompts(&dump.provenance);
    let a3_fixture: Value =
        serde_json::from_str(A3_REFERENCE_JSON).expect("pinned A3 fixture must parse");
    assert_eq!(
        a3_fixture.get("source_revision").and_then(Value::as_str),
        Some(UPSTREAM_REVISION),
        "A3 fixture upstream revision"
    );
    assert_eq!(
        a3_fixture.get("source_sha256").and_then(Value::as_str),
        Some(UPSTREAM_SOURCE_SHA256),
        "A3 fixture upstream source digest"
    );
    let a3_prompt: Vec<u32> = a3_fixture
        .get("prompt_token_ids")
        .and_then(Value::as_array)
        .expect("A3 fixture pinned prompt IDs")
        .iter()
        .map(|value| value.as_u64().expect("A3 prompt token ID") as u32)
        .collect();
    let g8_prompt = prompts
        .iter()
        .find(|(name, _)| name == G85_SUBPASS_PINNED)
        .map(|(_, ids)| ids)
        .expect("G8 dump must contain the pinned prefill prompt");
    assert_eq!(&a3_prompt, g8_prompt, "A3/G8 pinned prompt token IDs");
    let a3_strides = a3_fixture
        .get("strides")
        .expect("A3 fixture sample strides");
    let a3_conv_stride = a3_strides
        .get("conv_state")
        .and_then(Value::as_u64)
        .expect("A3 conv stride") as usize;
    let a3_ssm_stride = a3_strides
        .get("ssm_state")
        .and_then(Value::as_u64)
        .expect("A3 SSM stride") as usize;
    let a3_kv_stride = a3_strides
        .get("kv")
        .and_then(Value::as_u64)
        .expect("A3 KV stride") as usize;
    assert!(a3_conv_stride > 0 && a3_ssm_stride > 0 && a3_kv_stride > 0);
    let a3_prefill_states = a3_fixture
        .get("prefill")
        .and_then(|value| value.get("states"))
        .and_then(Value::as_array)
        .expect("A3 prefill state fixture");
    let root = checkpoint_root();
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    config.validate_pinned().unwrap();
    let layers = config.layer_types.len();
    let router_inventory = CloverCheckpointInventory::inspect_pinned(&root, &config)
        .expect("pinned inventory inspection failed for G3 router-order variants");
    router_inventory
        .validate_pinned_tensor_schema()
        .expect("pinned router-order inventory schema");
    let router_store = CloverCpuWeightStore::new(&router_inventory);
    let router_weights: Vec<Vec<Bf16>> = (0..layers)
        .map(|layer| {
            let name = format!("model.layers.{layer}.mlp.gate.weight");
            let shape = router_store
                .tensor_shape(&name)
                .unwrap_or_else(|| panic!("{name}: missing from pinned inventory"));
            assert_eq!(
                shape,
                &[config.num_experts, config.hidden_size],
                "{name}: router weight shape"
            );
            router_store
                .read_bf16(&name, 0, config.num_experts * config.hidden_size)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        })
        .collect();
    let role = |layer: usize| {
        if config.layer_types[layer] == LayerType::LinearAttention {
            "gdn"
        } else {
            "full_attention"
        }
    };
    // G8.5 is characterization: the natural arm may legitimately diverge.
    // The injected arm must show the graph can be driven by upstream plans.
    let mut journal_rows: Vec<Value> = Vec::new();
    let mut summaries: Vec<Value> = Vec::new();
    let mut non_finite = Vec::new();
    for attention in [CloverAttentionDtype::SdpaBf16, CloverAttentionDtype::F32] {
        let attention_label = match attention {
            CloverAttentionDtype::SdpaBf16 => "sdpa_bf16",
            CloverAttentionDtype::F32 => "f32",
        };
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
        for (subpass, token_ids) in &prompts {
            let tokens = token_ids.len();
            let valid = vec![true; tokens];
            let positions: Vec<usize> = (0..tokens).collect();
            let pinned_layers: Vec<PinnedLayerRows> = (0..layers)
                .map(|layer| {
                    let (ids, shape) = dump.i64s(&format!(
                        "{subpass}/L{layer:02}_{}/routing_expert_ids",
                        role(layer)
                    ));
                    let (weights, _) = dump.f32s(&format!(
                        "{subpass}/L{layer:02}_{}/routing_expert_weights",
                        role(layer)
                    ));
                    assert_eq!(shape[0], tokens, "{subpass}/L{layer:02}: routing rows");
                    g85_pinned_rows(&ids, &weights, config.num_experts_per_tok)
                })
                .collect();
            let references: Vec<Vec<f32>> = (0..layers)
                .map(|layer| {
                    let (reference, _) = dump.bf16s(&format!(
                        "{subpass}/L{layer:02}_{}/layer_output",
                        role(layer)
                    ));
                    assert_eq!(
                        reference.len(),
                        tokens * config.hidden_size,
                        "{subpass}/L{layer:02}: layer_output size"
                    );
                    widened(&reference)
                })
                .collect();
            let (upstream_logits, logits_shape) =
                dump.f32_any(&format!("{subpass}/lm_head_logits"));
            assert_eq!(
                logits_shape[0], tokens,
                "{subpass}: logits rows must match the prompt"
            );
            let vocabulary = logits_shape[1];
            assert_eq!(upstream_logits.len(), tokens * vocabulary);
            let upstream_state = g85_upstream_state(&dump, subpass, &config);
            let mut baseline_injected: Option<(Vec<Vec<Bf16>>, Vec<f32>, G85StateSnapshot)> = None;
            let mut arms: Vec<(String, G85Variant, bool)> = vec![
                ("natural".to_owned(), G85Variant::Baseline, false),
                ("injected".to_owned(), G85Variant::Baseline, true),
            ];
            // G8.5's normative G3 campaign uses the architect-selected
            // SdpaBf16 attention branch. F32 remains the informative natural /
            // injected control above; it is not multiplied across all variants.
            if attention == CloverAttentionDtype::SdpaBf16 {
                arms.extend(
                    G85Variant::all()
                        .into_iter()
                        .skip(1)
                        .map(|variant| (format!("g3_variant:{}", variant.label()), variant, true)),
                );
            }
            for (arm, variant, pin_routes) in arms {
                backend
                    .reset_session()
                    .expect("reset between full-graph runs");
                let pinned = pin_routes.then(|| pinned_layers.clone());
                let (final_hidden, hidden_before, final_hidden_before_norm, swapped) = {
                    let mut recorder = FullGraphRecorder::with_variant(
                        &mut backend,
                        pinned,
                        variant,
                        router_weights.clone(),
                        config.hidden_size,
                        config.num_experts,
                    );
                    let output = graph
                        .forward_causal(&mut recorder, token_ids, &valid, &[], &positions)
                        .unwrap_or_else(|error| {
                            panic!("{subpass}/{attention_label}/{arm}: forward: {error}")
                        });
                    let final_hidden = output.hidden;
                    let (hidden_before, final_hidden_before_norm, swapped) = recorder.take();
                    let final_hidden_before_norm = final_hidden_before_norm
                        .expect("causal graph must pass the final residual through final_norm");
                    (
                        final_hidden,
                        hidden_before,
                        final_hidden_before_norm,
                        swapped,
                    )
                };
                assert_eq!(
                    hidden_before.len(),
                    layers,
                    "{subpass}/{attention_label}/{arm}: one entry capture per layer"
                );
                if pin_routes {
                    assert_eq!(swapped, layers, "{arm}: every layer must inject");
                } else {
                    assert_eq!(swapped, 0, "{arm}: the natural arm injects nothing");
                }
                let logits = g85_lm_head_from_final_hidden(&mut backend, &final_hidden)
                    .expect("lm_head from final-normalized graph output");
                let layer_outputs = g85_layer_outputs(&hidden_before, &final_hidden_before_norm);
                let state = g85_snapshot(&backend, layers);
                let mut worst = 0.0f64;
                let mut worst_state = 0.0f64;
                let mut worst_variant_delta = 0.0f64;
                for (layer, (actual, reference)) in
                    layer_outputs.iter().zip(references.iter()).enumerate()
                {
                    let metrics = measure(&widened(actual), reference);
                    if metrics.non_finite > 0 {
                        non_finite.push(format!(
                            "{pass_id}/{subpass}/{attention_label}/{arm}/L{layer:02}"
                        ));
                    }
                    worst = worst.max(metrics.rel_l2);
                    println!(
                        "g85,{arm},{attention_label},{subpass},{layer},{},{:.6e},{},{:.6e}",
                        metrics.values,
                        metrics.rel_l2,
                        metrics
                            .norm_ratio
                            .map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
                        metrics.max_abs,
                    );
                    let mut row = Map::new();
                    row.insert("kind".to_owned(), Value::from("full_graph"));
                    row.insert("pass".to_owned(), Value::from(pass_id.as_str()));
                    row.insert("arm".to_owned(), Value::from(arm.as_str()));
                    row.insert("variant".to_owned(), Value::from(variant.label()));
                    row.insert("attention".to_owned(), Value::from(attention_label));
                    row.insert("subpass".to_owned(), Value::from(subpass.as_str()));
                    row.insert("layer".to_owned(), Value::from(layer as u64));
                    row.insert("values".to_owned(), Value::from(metrics.values as u64));
                    row.insert("rel_l2".to_owned(), Value::from(metrics.rel_l2));
                    row.insert(
                        "norm_ratio".to_owned(),
                        metrics.norm_ratio.map_or(Value::Null, Value::from),
                    );
                    row.insert("max_abs".to_owned(), Value::from(metrics.max_abs));
                    row.insert(
                        "non_finite".to_owned(),
                        Value::from(metrics.non_finite as u64),
                    );
                    journal_rows.push(Value::Object(row));
                }
                for layer in 0..layers {
                    let state_metrics: Vec<(&str, &[f32], &[f32], usize)> =
                        if config.layer_types[layer] == LayerType::LinearAttention {
                            vec![
                                (
                                    "gdn_conv_state",
                                    &state.conv[layer],
                                    &upstream_state.conv[layer],
                                    a3_conv_stride,
                                ),
                                (
                                    "gdn_ssm_state",
                                    &state.ssm[layer],
                                    &upstream_state.ssm[layer],
                                    a3_ssm_stride,
                                ),
                            ]
                        } else {
                            vec![
                                (
                                    "kv_key",
                                    &state.keys[layer],
                                    &upstream_state.keys[layer],
                                    a3_kv_stride,
                                ),
                                (
                                    "kv_value",
                                    &state.values[layer],
                                    &upstream_state.values[layer],
                                    a3_kv_stride,
                                ),
                            ]
                        };
                    for (metric, actual, reference, a3_stride) in state_metrics {
                        let measured = measure(actual, reference);
                        worst = worst.max(measured.rel_l2);
                        worst_state = worst_state.max(measured.rel_l2);
                        if measured.non_finite > 0 {
                            non_finite.push(format!(
                                "{pass_id}/{subpass}/{attention_label}/{arm}/L{layer:02}/{metric}"
                            ));
                        }

                        // A3 reports sampled state L2, while G8.5 reports full-tensor
                        // L2. For the pinned prefill prompt, emit both domains and
                        // prove that their upstream reference samples are identical.
                        let a3_sampled_rel_l2 = if subpass == G85_SUBPASS_PINNED {
                            let fixture_state = a3_prefill_states
                                .get(layer)
                                .expect("A3 fixture state layer");
                            if config.layer_types[layer] == LayerType::LinearAttention {
                                let key = if metric == "gdn_conv_state" {
                                    "conv_state"
                                } else {
                                    "ssm_state"
                                };
                                let sample_values = fixture_state
                                    .get(key)
                                    .and_then(|value| value.get("sample_values"))
                                    .and_then(Value::as_array)
                                    .unwrap_or_else(|| panic!("A3 fixture missing {key} samples"));
                                assert_a3_sample_matches(
                                    reference,
                                    sample_values,
                                    a3_stride,
                                    &format!("prefill/L{layer:02}/{metric}"),
                                );
                                measure_strided(actual, reference, a3_stride).rel_l2
                            } else {
                                let key = if metric == "kv_key" { "key" } else { "value" };
                                let rows = fixture_state
                                    .get(key)
                                    .and_then(|value| value.get("rows"))
                                    .and_then(Value::as_array)
                                    .unwrap_or_else(|| panic!("A3 fixture missing {key} rows"));
                                let row_width = config.num_key_value_heads * config.head_dim;
                                assert_a3_kv_samples_match(
                                    reference,
                                    rows,
                                    row_width,
                                    a3_stride,
                                    &format!("prefill/L{layer:02}/{metric}"),
                                );
                                worst_row_strided_rel_l2(actual, reference, row_width, a3_stride)
                            }
                        } else {
                            f64::NAN
                        };
                        if subpass == G85_SUBPASS_PINNED {
                            println!(
                                "g85_a3_sampled,{arm},{attention_label},{subpass},L{layer:02},{metric},{a3_sampled_rel_l2:.6e},full_tensor_rel_l2={:.6e}",
                                measured.rel_l2
                            );
                        }
                        journal_rows.push(json!({
                            "kind": "full_graph_state",
                            "pass": pass_id,
                            "arm": arm,
                            "variant": variant.label(),
                            "attention": attention_label,
                            "subpass": subpass,
                            "layer": layer,
                            "metric": metric,
                            "values": measured.values,
                            "rel_l2": measured.rel_l2,
                            "a3_sampled_rel_l2": if a3_sampled_rel_l2.is_finite() {
                                Value::from(a3_sampled_rel_l2)
                            } else {
                                Value::Null
                            },
                            "norm_ratio": measured.norm_ratio,
                            "max_abs": measured.max_abs,
                            "non_finite": measured.non_finite,
                        }));
                    }
                }
                let logits_metrics = measure(&logits, &upstream_logits);
                if logits_metrics.non_finite > 0 {
                    non_finite.push(format!(
                        "{pass_id}/{subpass}/{attention_label}/{arm}/logits"
                    ));
                }
                let overlap = g85_top_overlap(&logits, &upstream_logits, vocabulary, 10);
                let natural_top1 = logits[logits.len() - vocabulary..]
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                    .map(|(index, _)| index)
                    .expect("vocabulary row is non-empty");
                let upstream_top1 = upstream_logits[upstream_logits.len() - vocabulary..]
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                    .map(|(index, _)| index)
                    .expect("vocabulary row is non-empty");
                worst = worst.max(logits_metrics.rel_l2);
                println!(
                    "g85,{arm},{attention_label},{subpass},final_logits,{},{:.6e},{},{:.6e},top1={}/{},top10_overlap={}",
                    logits_metrics.values,
                    logits_metrics.rel_l2,
                    logits_metrics
                        .norm_ratio
                        .map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
                    logits_metrics.max_abs,
                    natural_top1,
                    upstream_top1,
                    overlap,
                );
                let mut row = Map::new();
                row.insert("kind".to_owned(), Value::from("full_graph"));
                row.insert("pass".to_owned(), Value::from(pass_id.as_str()));
                row.insert("arm".to_owned(), Value::from(arm.as_str()));
                row.insert("variant".to_owned(), Value::from(variant.label()));
                row.insert("attention".to_owned(), Value::from(attention_label));
                row.insert("subpass".to_owned(), Value::from(subpass.as_str()));
                row.insert("layer".to_owned(), Value::from("final_logits"));
                row.insert(
                    "values".to_owned(),
                    Value::from(logits_metrics.values as u64),
                );
                row.insert("rel_l2".to_owned(), Value::from(logits_metrics.rel_l2));
                row.insert(
                    "norm_ratio".to_owned(),
                    logits_metrics.norm_ratio.map_or(Value::Null, Value::from),
                );
                row.insert("max_abs".to_owned(), Value::from(logits_metrics.max_abs));
                row.insert(
                    "non_finite".to_owned(),
                    Value::from(logits_metrics.non_finite as u64),
                );
                row.insert(
                    "top1_agreement".to_owned(),
                    Value::from(natural_top1 == upstream_top1),
                );
                row.insert("top10_overlap".to_owned(), Value::from(overlap as u64));
                journal_rows.push(Value::Object(row));

                if arm == "injected" {
                    baseline_injected =
                        Some((layer_outputs.clone(), logits.clone(), state.clone()));
                } else if arm.starts_with("g3_variant:") {
                    let (base_layers, base_logits, base_state) = baseline_injected
                        .as_ref()
                        .expect("G3 variants must run after the injected baseline");
                    for (layer, (actual, baseline)) in
                        layer_outputs.iter().zip(base_layers).enumerate()
                    {
                        let measured = measure(&widened(actual), &widened(baseline));
                        worst_variant_delta = worst_variant_delta.max(measured.rel_l2);
                        journal_rows.push(json!({
                            "kind": "g3_variant_delta",
                            "pass": pass_id,
                            "arm": arm,
                            "variant": variant.label(),
                            "attention": attention_label,
                            "subpass": subpass,
                            "layer": layer,
                            "metric": "layer_output",
                            "values": measured.values,
                            "rel_l2": measured.rel_l2,
                            "norm_ratio": measured.norm_ratio,
                            "max_abs": measured.max_abs,
                            "non_finite": measured.non_finite,
                        }));
                    }
                    for layer in 0..layers {
                        let pairs: Vec<(&str, &[f32], &[f32])> =
                            if config.layer_types[layer] == LayerType::LinearAttention {
                                vec![
                                    (
                                        "gdn_conv_state",
                                        &state.conv[layer],
                                        &base_state.conv[layer],
                                    ),
                                    ("gdn_ssm_state", &state.ssm[layer], &base_state.ssm[layer]),
                                ]
                            } else {
                                vec![
                                    ("kv_key", &state.keys[layer], &base_state.keys[layer]),
                                    ("kv_value", &state.values[layer], &base_state.values[layer]),
                                ]
                            };
                        for (metric, actual, baseline) in pairs {
                            let measured = measure(actual, baseline);
                            worst_variant_delta = worst_variant_delta.max(measured.rel_l2);
                            journal_rows.push(json!({
                                "kind": "g3_variant_delta",
                                "pass": pass_id,
                                "arm": arm,
                                "variant": variant.label(),
                                "attention": attention_label,
                                "subpass": subpass,
                                "layer": layer,
                                "metric": metric,
                                "values": measured.values,
                                "rel_l2": measured.rel_l2,
                                "norm_ratio": measured.norm_ratio,
                                "max_abs": measured.max_abs,
                                "non_finite": measured.non_finite,
                            }));
                        }
                    }
                    let logits_delta = measure(&logits, base_logits);
                    worst_variant_delta = worst_variant_delta.max(logits_delta.rel_l2);
                    journal_rows.push(json!({
                        "kind": "g3_variant_delta",
                        "pass": pass_id,
                        "arm": arm,
                        "variant": variant.label(),
                        "attention": attention_label,
                        "subpass": subpass,
                        "layer": "final_logits",
                        "metric": "lm_head_logits",
                        "values": logits_delta.values,
                        "rel_l2": logits_delta.rel_l2,
                        "norm_ratio": logits_delta.norm_ratio,
                        "max_abs": logits_delta.max_abs,
                        "non_finite": logits_delta.non_finite,
                    }));
                }

                summaries.push(json!({
                    "pass": pass_id,
                    "arm": arm,
                    "variant": variant.label(),
                    "attention": attention_label,
                    "subpass": subpass,
                    "worst_rel_l2_including_states_and_logits": worst,
                    "worst_state_rel_l2_vs_upstream": worst_state,
                    "worst_g3_variant_delta_rel_l2_vs_injected_baseline": worst_variant_delta,
                }));
                println!(
                    "[issue-57][G8.5] arm={arm} attention={attention_label} \
                     subpass={subpass} worst_rel_l2={worst:.6e}"
                );
            }
        }
    }
    assert!(
        non_finite.is_empty(),
        "G8.5 non-finite values: {non_finite:?}"
    );
    // Cumulative comparison, natural vs injected, per attention arm: the
    // amplification evidence. Characterization only; no bound is asserted.
    for subpass in prompts.iter().map(|(name, _)| name.clone()) {
        for attention_label in ["sdpa_bf16", "f32"] {
            let pull = |arm: &str| -> Option<f64> {
                summaries
                    .iter()
                    .find(|row| {
                        row["arm"] == arm
                            && row["attention"] == attention_label
                            && row["subpass"] == subpass
                    })
                    .and_then(|row| row["worst_rel_l2_including_states_and_logits"].as_f64())
            };
            if let (Some(natural), Some(injected)) = (pull("natural"), pull("injected")) {
                println!(
                    "[issue-57][G8.5] comparison attention={attention_label} \
                     subpass={subpass} natural_worst={natural:.6e} \
                     injected_worst={injected:.6e} ratio={}",
                    if injected > 0.0 {
                        format!("{:.3}", natural / injected)
                    } else {
                        "n/a".to_owned()
                    },
                );
            }
        }
    }
    let mut document = Map::new();
    document.insert("issue".to_owned(), Value::from(57));
    document.insert("section".to_owned(), Value::from("G8.5"));
    document.insert("kind".to_owned(), Value::from("full_graph_pinned"));
    document.insert("pass".to_owned(), Value::from(pass_id.as_str()));
    document.insert("g3_variant_count".to_owned(), Value::from(12));
    document.insert(
        "g3_variant_labels".to_owned(),
        Value::Array(
            G85Variant::all()
                .into_iter()
                .skip(1)
                .map(|variant| Value::from(variant.label()))
                .collect(),
        ),
    );
    document.insert(
        "g3_variants_routing".to_owned(),
        Value::from("upstream_injected_at_every_layer"),
    );
    document.insert(
        "variant_delta_reference".to_owned(),
        Value::from("same-prompt SdpaBf16 injected baseline"),
    );
    document.insert("protocol_sha".to_owned(), Value::from(protocol_sha));
    document.insert("base_sha".to_owned(), Value::from(base_sha));
    document.insert("summaries".to_owned(), Value::Array(summaries));
    document.insert("rows".to_owned(), Value::Array(journal_rows));
    let text = serde_json::to_string_pretty(&Value::Object(document)).expect("journal JSON");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create G8.5 journal directory");
    }
    fs::write(&out_path, text).expect("write G8.5 journal");
    println!("[issue-57][G8.5] journal written to {}", out_path.display());
}

#[cfg(test)]
mod g85_tests {
    use super::*;

    #[test]
    fn g85_pinned_rows_group_every_token() {
        // Flat [tokens, top_k] payload: two tokens must produce two rows,
        // each sorted by ascending expert id.
        let ids: Vec<usize> = vec![7, 3, 5, 9, 1, 4, 2, 8];
        let weights: Vec<f32> = vec![0.7, 0.3, 0.5, 0.5, 0.9, 0.1, 0.2, 0.8];
        let rows = g85_pinned_rows(&ids, &weights, 4);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec![(3, 0.3), (5, 0.5), (7, 0.7), (9, 0.5)]);
        assert_eq!(rows[1], vec![(1, 0.9), (2, 0.2), (4, 0.1), (8, 0.8)]);
    }

    #[test]
    fn g85_layer_outputs_mapping_shifts_by_one_layer() {
        let hidden_before: Vec<Vec<Bf16>> = (0..40)
            .map(|layer| vec![Bf16::from_f32(layer as f32)])
            .collect();
        // This is the residual stream captured at final_norm's input, not the
        // normalized hidden state returned by CloverGraph::forward_causal.
        let final_hidden_before_norm = vec![Bf16::from_f32(40.0)];
        let outputs = g85_layer_outputs(&hidden_before, &final_hidden_before_norm);
        assert_eq!(outputs.len(), 40);
        assert_eq!(outputs[0], vec![Bf16::from_f32(1.0)]);
        assert_eq!(outputs[38], vec![Bf16::from_f32(39.0)]);
        assert_eq!(outputs[39], vec![Bf16::from_f32(40.0)]);
    }

    #[test]
    fn g85_full_graph_recorder_captures_pre_final_norm_hidden() {
        let mut backend = RecordingBackend {
            seen: Vec::new(),
            tokens: 1,
            hidden: 4,
            final_norm_calls: 0,
        };
        let raw_hidden =
            CloverActivation::new(1, 4, vec![Bf16::from_f32(3.0); 4]).expect("raw residual hidden");
        let (normalized_hidden, captured) = {
            let mut recorder = FullGraphRecorder::new(&mut backend, None);
            let normalized_hidden = recorder.final_norm(&raw_hidden).expect("final norm");
            let (_hidden_before, final_hidden_before_norm, _swapped) = recorder.take();
            (normalized_hidden, final_hidden_before_norm)
        };
        assert_ne!(
            normalized_hidden.values(),
            raw_hidden.values(),
            "the test backend must make final_norm observably non-identity"
        );
        assert_eq!(
            captured,
            Some(raw_hidden.values().to_vec()),
            "layer 39 must capture final_norm's input, not its output"
        );
    }

    #[test]
    fn g85_lm_head_consumes_the_already_normalized_graph_output() {
        let mut backend = RecordingBackend {
            seen: Vec::new(),
            tokens: 1,
            hidden: 4,
            final_norm_calls: 0,
        };
        let raw_hidden =
            CloverActivation::new(1, 4, vec![Bf16::from_f32(3.0); 4]).expect("raw residual hidden");
        let normalized_hidden = {
            let mut recorder = FullGraphRecorder::new(&mut backend, None);
            recorder.final_norm(&raw_hidden).expect("final norm")
        };
        let _logits =
            g85_lm_head_from_final_hidden(&mut backend, &normalized_hidden).expect("lm_head");
        assert_eq!(
            backend.final_norm_calls, 1,
            "the causal graph output has already passed through final_norm"
        );
    }

    #[test]
    fn g85_subpass_prompts_follow_manifest_provenance() {
        let provenance = json!({
            "prompt_token_ids": [151644, 872, 198, 9707],
            "g3_prompts": [
                {"token_ids": [1, 2, 3, 4, 5, 6, 7, 8], "subpass": "g3_p8"},
                {"token_ids": [1, 2, 3], "subpass": "g3_p3"},
                {"token_ids": [9, 8], "subpass": "g3_p2"},
            ],
        });
        let prompts = g85_subpass_prompts(&provenance);
        assert_eq!(prompts.len(), 4);
        assert_eq!(prompts[0].0, "prefill");
        assert_eq!(prompts[0].1, vec![151644, 872, 198, 9707]);
        assert_eq!(prompts[1].0, "g3_p8");
        assert_eq!(prompts[3].0, "g3_p2");
        assert_eq!(prompts[3].1, vec![9, 8]);
    }

    #[test]
    fn g85_top_overlap_counts_shared_last_row_tokens() {
        let vocabulary = 4;
        // Last row is what must count. Actual top-2 = {pos 0 (5.0), pos 3 (4.0)};
        // reference top-2 = {pos 0 (9.0), pos 2 (4.0)} => exactly one shared.
        let actual = [0.0, 0.0, 5.0, 1.0, 3.0, 4.0];
        let reference = [0.0, 0.0, 9.0, 2.0, 4.0, 0.5];
        assert_eq!(g85_top_overlap(&actual, &reference, vocabulary, 2), 1);
        // And the earlier rows must not leak into the measurement.
        let shuffled_first_row = [7.0, 6.0, 5.0, 1.0, 3.0, 4.0];
        assert_eq!(
            g85_top_overlap(&shuffled_first_row, &reference, vocabulary, 2),
            1
        );
    }

    /// A backend double that records the routing plan fingerprint it was
    /// handed, so the recorder's swap is observable without a checkpoint.
    struct RecordingBackend {
        seen: Vec<(usize, usize, usize)>,
        tokens: usize,
        hidden: usize,
        final_norm_calls: usize,
    }

    impl RecordingBackend {
        fn activation(&self) -> Result<CloverActivation, String> {
            CloverActivation::new(
                self.tokens,
                self.hidden,
                vec![Bf16::from_f32(0.5); self.tokens * self.hidden],
            )
            .map_err(|error| error.to_string())
        }
    }

    impl CloverGraphBackend for RecordingBackend {
        fn embed_tokens(&mut self, _token_ids: &[u32]) -> Result<CloverActivation, String> {
            self.activation()
        }
        fn rms_norm(
            &mut self,
            _layer: usize,
            _kind: CloverNormKind,
            input: &CloverActivation,
        ) -> Result<CloverActivation, String> {
            Ok(input.clone())
        }
        fn forward_gdn(
            &mut self,
            _layer: usize,
            input: &CloverActivation,
            _valid: &[bool],
            _preview: bool,
        ) -> Result<CloverActivation, String> {
            Ok(input.clone())
        }
        fn forward_full_attention(
            &mut self,
            _layer: usize,
            input: &CloverActivation,
            _valid: &[bool],
            _prefix_valid: &[bool],
            _positions: &[usize],
            _preview: bool,
        ) -> Result<CloverActivation, String> {
            Ok(input.clone())
        }
        fn router_logits(
            &mut self,
            _layer: usize,
            _input: &CloverActivation,
        ) -> Result<Vec<f32>, String> {
            Ok(vec![0.0])
        }
        fn forward_moe(
            &mut self,
            _layer: usize,
            input: &CloverActivation,
            routing: &CloverRoutingPlan,
            _valid: &[bool],
            _preview: bool,
        ) -> Result<CloverActivation, String> {
            self.seen.push((
                routing.routes.len(),
                routing.dispatch.len(),
                routing.routes[0].expert_ids[0],
            ));
            Ok(input.clone())
        }
        fn final_norm(&mut self, input: &CloverActivation) -> Result<CloverActivation, String> {
            self.final_norm_calls += 1;
            CloverActivation::new(
                input.tokens(),
                input.hidden_size(),
                input
                    .values()
                    .iter()
                    .map(|value| Bf16::from_f32(value.to_f32() * 2.0))
                    .collect(),
            )
            .map_err(|error| error.to_string())
        }
        fn lm_head(&mut self, _input: &CloverActivation) -> Result<Vec<f32>, String> {
            Ok(vec![0.0])
        }
    }

    #[test]
    fn full_graph_recorder_swaps_plans_and_captures_entries() {
        // One layer's worth of pinned rows: token 0 -> {3,5}, token 1 -> {5,7}.
        let layer_rows: PinnedLayerRows =
            vec![vec![(3usize, 0.3f32), (5, 0.5)], vec![(5, 0.25), (7, 0.75)]];
        let graph_plan = pinned_plan(&[vec![(9, 0.5), (11, 0.5)], vec![(13, 1.0)]]);
        let mut backend = RecordingBackend {
            seen: Vec::new(),
            tokens: 2,
            hidden: 4,
            final_norm_calls: 0,
        };
        let (hidden_before, _final_hidden_before_norm, swapped) = {
            let mut recorder = FullGraphRecorder::new(&mut backend, Some(vec![layer_rows]));
            let input = recorder.activation_input();
            recorder
                .rms_norm(0, CloverNormKind::Input, &input)
                .expect("input norm");
            recorder
                .rms_norm(0, CloverNormKind::PostAttention, &input)
                .expect("post norm");
            recorder
                .forward_moe(0, &input, &graph_plan, &[true, true], false)
                .expect("injected moe");
            recorder.take()
        };
        assert_eq!(hidden_before.len(), 1, "only Input norms are captured");
        assert_eq!(
            backend.seen,
            vec![(2, 3, 3)],
            "the injected plan (token 0 -> expert 3 first) replaced the graph plan"
        );
        assert_eq!(swapped, 1);
    }

    #[test]
    fn full_graph_recorder_natural_arm_passes_the_graph_plan_through() {
        let graph_plan = pinned_plan(&[vec![(9, 0.5), (11, 0.5)], vec![(13, 1.0)]]);
        let mut backend = RecordingBackend {
            seen: Vec::new(),
            tokens: 2,
            hidden: 4,
            final_norm_calls: 0,
        };
        let (_hidden_before, _final_hidden_before_norm, swapped) = {
            let mut recorder = FullGraphRecorder::new(&mut backend, None);
            let input = recorder.activation_input();
            recorder
                .forward_moe(0, &input, &graph_plan, &[true, true], false)
                .expect("natural moe");
            recorder.take()
        };
        assert_eq!(
            backend.seen,
            vec![(2, 3, 9)],
            "the graph's own plan (token 0 -> expert 9 first) is untouched"
        );
        assert_eq!(swapped, 0);
    }

    impl<B> FullGraphRecorder<'_, B> {
        fn activation_input(&self) -> CloverActivation {
            CloverActivation::new(2, 4, vec![Bf16::from_f32(0.25); 8]).expect("test activation")
        }
    }

    #[test]
    fn g85_variant_matrix_contains_the_g3_baseline_and_twelve_perturbations() {
        let variants = G85Variant::all();
        let labels: Vec<String> = variants.iter().map(|variant| variant.label()).collect();
        let unique: std::collections::BTreeSet<String> = labels.iter().cloned().collect();

        assert_eq!(
            variants.len(),
            13,
            "one baseline plus twelve G3 perturbations"
        );
        assert_eq!(variants[0], G85Variant::Baseline);
        assert_eq!(unique.len(), labels.len(), "variant labels must be unique");
        for expected in [
            "router_logits_ulp_up_s1",
            "router_logits_ulp_down_s1",
            "router_logits_ulp_up_s2",
            "router_logits_ulp_down_s2",
            "router_order_blocked_64",
            "router_order_blocked_256",
            "router_order_pairwise",
            "router_order_reverse",
            "layer0_input_ulp_up_s1",
            "layer0_input_ulp_down_s1",
            "layer0_input_ulp_up_s2",
            "layer0_input_ulp_down_s2",
        ] {
            assert!(
                labels.iter().any(|label| label == expected),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn g85_router_logit_ulp_is_deterministic_and_layer_zero_only() {
        let original = vec![1.0f32; 16];
        let mut layer_zero = original.clone();
        assert!(g85_apply_router_ulp_perturbation(
            &mut layer_zero,
            0,
            1,
            true
        ));
        assert_ne!(layer_zero, original);
        assert!(layer_zero
            .iter()
            .all(|value| Bf16::from_f32(*value).to_f32() == *value));

        let mut later_layer = original.clone();
        assert!(!g85_apply_router_ulp_perturbation(
            &mut later_layer,
            1,
            1,
            true
        ));
        assert_eq!(later_layer, original);

        let mut repeated = original.clone();
        assert!(g85_apply_router_ulp_perturbation(&mut repeated, 0, 1, true));
        assert_eq!(
            layer_zero, repeated,
            "fixed seed must reproduce identical ULP steps"
        );
    }

    #[test]
    fn g85_layer_zero_input_variant_changes_the_block_operand() {
        let input =
            CloverActivation::new(1, 16, vec![Bf16::from_f32(1.0); 16]).expect("test activation");
        let perturbed = g85_apply_layer_zero_input_perturbation(&input, 1, true)
            .expect("the deterministic fixture must perturb at least one value");
        assert_ne!(perturbed.values(), input.values());
        assert!(perturbed
            .values()
            .iter()
            .all(|value| Bf16::from_f32(value.to_f32()).to_bits() == value.to_bits()));
    }

    #[test]
    fn g85_full_graph_recorder_preserves_upstream_routes_for_every_variant() {
        let layer_rows: PinnedLayerRows =
            vec![vec![(3usize, 0.3f32), (5, 0.7)], vec![(5, 0.4), (7, 0.6)]];
        let graph_plan = pinned_plan(&[vec![(9, 0.5), (11, 0.5)], vec![(13, 1.0)]]);
        for variant in G85Variant::all() {
            let mut backend = RecordingBackend {
                seen: Vec::new(),
                tokens: 2,
                hidden: 4,
                final_norm_calls: 0,
            };
            let (_hidden_before, _final_hidden_before_norm, swapped) = {
                let mut recorder = FullGraphRecorder::with_variant(
                    &mut backend,
                    Some(vec![layer_rows.clone()]),
                    variant,
                    Vec::new(),
                    4,
                    256,
                );
                let input = recorder.activation_input();
                recorder
                    .forward_moe(0, &input, &graph_plan, &[true, true], false)
                    .expect("injected moe");
                recorder.take()
            };
            assert_eq!(
                swapped,
                1,
                "{} must retain injected routing",
                variant.label()
            );
            assert_eq!(
                backend.seen,
                vec![(2, 3, 3)],
                "{} must not replace the upstream plan with a perturbed route",
                variant.label()
            );
        }
    }

    #[test]
    fn g85_full_graph_recorder_applies_layer_zero_input_variant() {
        let mut backend = RecordingBackend {
            seen: Vec::new(),
            tokens: 1,
            hidden: 16,
            final_norm_calls: 0,
        };
        let input =
            CloverActivation::new(1, 16, vec![Bf16::from_f32(1.0); 16]).expect("test activation");
        let output = {
            let mut recorder = FullGraphRecorder::with_variant(
                &mut backend,
                None,
                G85Variant::LayerZeroInputUlp { seed: 1, up: true },
                Vec::new(),
                16,
                256,
            );
            recorder
                .forward_gdn(0, &input, &[true], false)
                .expect("GDN test stage")
        };
        assert_ne!(output.values(), input.values());
    }
}

#[cfg(test)]
mod preregistration_tests {
    use super::{bound_pass_id, preregistered_reference, EXPECTED_BASE_SHA, EXPECTED_PROTOCOL_SHA};
    use serde_json::json;

    #[test]
    fn preregistered_reference_accepts_the_pinned_revision() {
        assert_eq!(
            preregistered_reference(
                "CLAYMORE_M11_G8_PROTOCOL_SHA",
                Some(EXPECTED_PROTOCOL_SHA.to_owned()),
                EXPECTED_PROTOCOL_SHA,
            )
            .as_deref(),
            Ok(EXPECTED_PROTOCOL_SHA),
        );
        assert_eq!(
            preregistered_reference(
                "CLAYMORE_M11_G8_BASE_SHA",
                Some(EXPECTED_BASE_SHA.to_owned()),
                EXPECTED_BASE_SHA,
            )
            .as_deref(),
            Ok(EXPECTED_BASE_SHA),
        );
    }

    #[test]
    fn preregistered_reference_rejects_an_absent_reference() {
        assert!(preregistered_reference("X", None, EXPECTED_PROTOCOL_SHA).is_err());
    }

    #[test]
    fn preregistered_reference_rejects_a_blank_reference() {
        assert!(
            preregistered_reference("X", Some("   ".to_owned()), EXPECTED_PROTOCOL_SHA).is_err()
        );
    }

    #[test]
    fn preregistered_reference_rejects_the_unknown_placeholder() {
        assert!(
            preregistered_reference("X", Some("unknown".to_owned()), EXPECTED_BASE_SHA).is_err()
        );
    }

    #[test]
    fn preregistered_reference_rejects_a_wrong_revision() {
        assert!(
            preregistered_reference("X", Some("deadbeef".to_owned()), EXPECTED_BASE_SHA).is_err()
        );
    }

    #[test]
    fn bound_pass_id_accepts_the_matching_manifest_provenance() {
        let provenance = json!({ "pass_id": "run-a" });
        assert!(bound_pass_id(&provenance, "run-a").is_ok());
    }

    #[test]
    fn bound_pass_id_rejects_a_mismatched_pass() {
        let provenance = json!({ "pass_id": "run-b" });
        assert!(bound_pass_id(&provenance, "run-a").is_err());
    }

    #[test]
    fn bound_pass_id_rejects_a_missing_provenance_pass_id() {
        let provenance = json!({ "attention_backend": "sdpa" });
        assert!(bound_pass_id(&provenance, "run-a").is_err());
    }
}

#[cfg(test)]
mod a3_metric_crosswalk_tests {
    use super::{measure_strided, worst_row_strided_rel_l2};

    #[test]
    fn a3_sampled_l2_uses_the_same_strided_indices_as_the_reference_harness() {
        // A3 compares only indices 0 and 2 here. Large unsampled differences
        // must not leak into its sampled relative-L2 statistic.
        let actual = [1.0, 100.0, 2.0, -200.0];
        let reference = [1.0, 0.0, 2.0, 0.0];
        let measured = measure_strided(&actual, &reference, 2);
        assert_eq!(measured.values, 2);
        assert_eq!(measured.rel_l2, 0.0);
    }

    #[test]
    fn a3_kv_crosswalk_takes_the_worst_sampled_token_row() {
        let actual = [1.0, 100.0, 2.0, 200.0, 1.0, 0.0, 0.0, 0.0];
        let reference = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let worst = worst_row_strided_rel_l2(&actual, &reference, 4, 2);
        assert!((worst - 1.0 / 2.0f64.sqrt()).abs() < 1.0e-12);
    }

    #[test]
    #[should_panic(expected = "stride must be non-zero")]
    fn a3_sampled_l2_rejects_a_zero_stride() {
        let _ = measure_strided(&[1.0], &[1.0], 0);
    }

    #[test]
    #[should_panic(expected = "row width must be non-zero")]
    fn a3_kv_crosswalk_rejects_a_zero_row_width() {
        let _ = worst_row_strided_rel_l2(&[1.0], &[1.0], 0, 1);
    }
}
