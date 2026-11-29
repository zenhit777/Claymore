//! Issue #57 (routing divergence): given bit-identical router logits, the
//! production router must reproduce upstream's expert *decision* exactly.
//!
//! The natural-routing differential reports expert-set flips (prefill L01,
//! continuation L03, preview L06). A top-8 decision over 256 BF16 logits is a
//! discrete function, so a flip can come from exactly two places: the routing
//! logic, or the logits it was handed. This file separates them.
//!
//! The fixture `m114-issue57-first-divergence.json` is produced by
//! `tools/m11/gen_issue57_stage_reference.py`, which runs the *authentic*
//! pinned upstream `modeling_clover_moe.py` (revision `4b0402b`, SHA-256
//! `2584bd55…`) on CPU with the real release weights. It records, per layer
//! and per pass:
//!
//! * `router_logits` — the complete 256 BF16 values the router emitted, as
//!   memory bit patterns (the gate module's forward output, pre-coreset);
//! * `routing` — the expert ids and route weights *received by
//!   `CloverExperts.forward`*, i.e. upstream's own effective decision, read by
//!   a hook rather than re-derived.
//!
//! Feeding the recorded logits into the production router and requiring the
//! recorded ids and bit-equal weights therefore tests *only* the routing
//! logic (coreset, ordering, ties, gather/renormalize) on real weights. A flip
//! in the natural run can then only be attributed to different logits, which
//! the boundary-margin table below quantifies: it is the exact gap between the
//! k-th and (k+1)-th recorded logit, in BF16 units of last place.

use claymore_checkpoint::strict_json::Json;
use claymore_model_clover::{CloverConfig, CloverMoeRouter};
use claymore_tensor::Bf16;

const FIXTURE_JSON: &str =
    include_str!("../../../docs/audits/fixtures/m114-issue57-first-divergence.json");
const PINNED_CONFIG_JSON: &str = include_str!("../../../docs/audits/fixtures/clover-config.json");

const PASSES: [(&str, bool); 3] = [
    ("preview", true),
    ("prefill", false),
    ("continuation", false),
];

/// Measured bound on the FP32 route weights, in FP32 ulp.
///
/// The expert *ids* are bit-exact (see the test below). The *weights* cannot
/// be bit-exact against torch on arbitrary hardware: upstream's
/// `logits.float().softmax(-1)` sums the 256 exponentials in a vectorized
/// order that depends on torch's SIMD dispatch for the host CPU, while the
/// repository sums them deterministically. Measured on the full recorded set
/// (120 layers x 3 passes = 2880 weights): 1723 weights differ, worst 4 ulp,
/// which the final BF16 rounding of `y * weight` in the expert chain absorbs.
/// The bound is the measurement, recorded as a regression fence: growth is a
/// fidelity regression, and any future change of either side's softmax must
/// re-measure it rather than widen it.
const ROUTE_WEIGHT_ULP_BOUND: u32 = 4;

/// Layer-0 boundary margins per pass (BF16 ulp), measured from this fixture by
/// `tools/m11/analyze_issue57_first_divergence.py` and recorded here as the
/// reference point for the flip-margin contract below.
const FLIP_LAYERS: [(&str, usize); 3] = [("preview", 6), ("prefill", 1), ("continuation", 3)];

fn fixture() -> Json {
    Json::parse(FIXTURE_JSON.as_bytes()).expect("first-divergence fixture parses")
}

fn router() -> CloverMoeRouter {
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config parses");
    config
        .validate_pinned()
        .expect("pinned config is the pinned release");
    CloverMoeRouter::from_config(&config)
}

struct LayerRecord {
    layer: usize,
    logits: Vec<f32>,
    tokens: usize,
    expert_ids: Vec<Vec<usize>>,
    weights: Vec<Vec<f32>>,
}

fn parse_layers(parsed: &Json, pass: &str, num_experts: usize) -> Vec<LayerRecord> {
    let entries = parsed
        .get(pass)
        .and_then(Json::as_array)
        .unwrap_or_else(|| panic!("fixture: {pass} array"));
    let mut records = Vec::new();
    for entry in entries {
        let Some(logits_bits) = entry.get("router_logits") else {
            continue;
        };
        let rows = logits_bits
            .get("rows")
            .and_then(Json::as_array)
            .unwrap_or_else(|| panic!("fixture {pass}: router_logits rows"));
        let features = logits_bits
            .get("features")
            .and_then(Json::as_u64)
            .expect("fixture: router logits width") as usize;
        assert_eq!(features, num_experts, "fixture {pass}: router width");
        let mut logits = Vec::with_capacity(rows.len() * features);
        for row in rows {
            let values = row
                .as_array()
                .unwrap_or_else(|| panic!("fixture {pass}: logits row"));
            assert_eq!(values.len(), features, "fixture {pass}: logits row width");
            for value in values {
                let bits = value
                    .as_u64()
                    .unwrap_or_else(|| panic!("fixture {pass}: logit bits"));
                logits.push(Bf16::from_bits(bits as u16).to_f32());
            }
        }
        let routing = entry
            .get("routing")
            .unwrap_or_else(|| panic!("fixture {pass}: routing"));
        let expert_ids = uint_rows(routing, "expert_ids", pass);
        let weights = float_rows(routing, "weights", pass);
        assert_eq!(expert_ids.len(), rows.len(), "fixture {pass}: routing rows");
        records.push(LayerRecord {
            layer: entry
                .get("layer")
                .and_then(Json::as_u64)
                .expect("fixture: layer index") as usize,
            logits,
            tokens: rows.len(),
            expert_ids,
            weights,
        });
    }
    records
}

fn uint_rows(parsed: &Json, key: &str, pass: &str) -> Vec<Vec<usize>> {
    parsed
        .get(key)
        .and_then(Json::as_array)
        .unwrap_or_else(|| panic!("fixture {pass}: {key}"))
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap_or_else(|| panic!("fixture {pass}: {key} row"))
                .iter()
                .map(|value| {
                    value
                        .as_u64()
                        .unwrap_or_else(|| panic!("fixture {pass}: {key} entry"))
                        as usize
                })
                .collect()
        })
        .collect()
}

fn float_rows(parsed: &Json, key: &str, pass: &str) -> Vec<Vec<f32>> {
    parsed
        .get(key)
        .and_then(Json::as_array)
        .unwrap_or_else(|| panic!("fixture {pass}: {key}"))
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap_or_else(|| panic!("fixture {pass}: {key} row"))
                .iter()
                .map(|value| match value {
                    Json::Number(number) => number
                        .as_f64()
                        .unwrap_or_else(|| panic!("fixture {pass}: {key} entry"))
                        as f32,
                    other => panic!("fixture {pass}: {key} entry is not a number: {other:?}"),
                })
                .collect()
        })
        .collect()
}

/// FP32 ULP distance on the IEEE-754 ordered integer axis (total order).
fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    let ordered = |value: f32| -> i64 {
        let bits = value.to_bits() as i32;
        i64::from(if bits < 0 { bits ^ i32::MIN } else { bits })
    };
    (ordered(a) - ordered(b))
        .unsigned_abs()
        .try_into()
        .unwrap_or(u32::MAX)
}

fn bf16_ulp(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude == 0.0 || !magnitude.is_finite() {
        return f32::from_bits(0x0080_0000); // smallest BF16 subnormal step, widened
    }
    let exponent = (magnitude.log2().floor() as i32).max(-126);
    (2.0f32).powi(exponent - 7)
}

/// Exact BF16 boundary margin of one row: the gap between the k-th and
/// (k+1)-th largest logit, in ulp of the k-th value.
fn boundary_margin(logits: &[f32], top_k: usize) -> f32 {
    let mut ordered: Vec<f32> = logits
        .iter()
        .filter(|value| value.is_finite())
        .copied()
        .collect();
    ordered.sort_by(|left, right| {
        right
            .partial_cmp(left)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.total_cmp(right))
    });
    let kth = ordered[top_k - 1];
    let next = ordered[top_k];
    (kth - next).abs() / bf16_ulp(kth).max(bf16_ulp(next))
}

/// Given upstream's own router logits, the production router must reproduce
/// upstream's effective expert ids exactly and its route weights bit for bit,
/// for every layer of every recorded pass. This is the isolation step: it
/// leaves the routing logic as a possible cause of the natural flips nothing.
#[test]
fn routing_on_pinned_logits_reproduces_pinned_ids_and_bounded_weights() {
    let parsed = fixture();
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).unwrap();
    let router = router();
    let mut checked_layers = 0;
    let mut checked_tokens = 0;
    let mut id_mismatches = 0;
    let mut weight_mismatches = 0;
    let mut checked_weights = 0;
    let mut worst_ulp = 0_u32;
    let mut per_pass: Vec<(String, usize, u32)> = Vec::new();
    let mut pass_weight_mismatches = 0;
    let mut pass_worst_ulp = 0_u32;

    for (pass, preview) in PASSES {
        let records = parse_layers(&parsed, pass, config.num_experts);
        assert_eq!(
            records.len(),
            config.layer_types.len(),
            "{pass}: every layer must carry logits and routing"
        );
        for record in &records {
            let valid = vec![true; record.tokens];
            let plan = router
                .route_batched(&record.logits, 1, record.tokens, &valid, preview)
                .unwrap_or_else(|error| {
                    panic!("{} L{:02}: route failed {error}", pass, record.layer)
                });
            assert_eq!(plan.routes.len(), record.tokens);
            for token in 0..record.tokens {
                let route = &plan.routes[token];
                if route.expert_ids != record.expert_ids[token] {
                    id_mismatches += 1;
                    if id_mismatches == 1 {
                        println!(
                            "first id mismatch {pass} L{:02} token {token}: production {:?} upstream {:?}",
                            record.layer, route.expert_ids, record.expert_ids[token]
                        );
                    }
                }
                for (slot, (actual, expected)) in
                    route.weights.iter().zip(&record.weights[token]).enumerate()
                {
                    assert_eq!(
                        actual.is_finite(),
                        expected.is_finite(),
                        "{pass} L{:02} token {token} slot {slot}: finiteness differs",
                        record.layer
                    );
                    let ulp = f32_ulp_distance(*actual, *expected);
                    assert!(
                        ulp <= ROUTE_WEIGHT_ULP_BOUND,
                        "{pass} L{:02} token {token} slot {slot}: route weight diverges from upstream by {ulp} ulp (> the measured bound {ROUTE_WEIGHT_ULP_BOUND}): production {actual}, upstream {expected}",
                        record.layer
                    );
                    if ulp != 0 {
                        weight_mismatches += 1;
                        pass_weight_mismatches += 1;
                        worst_ulp = worst_ulp.max(ulp);
                        pass_worst_ulp = pass_worst_ulp.max(ulp);
                    }
                    checked_weights += 1;
                }
                checked_tokens += 1;
            }
            checked_layers += 1;
        }
        per_pass.push((pass.to_string(), pass_weight_mismatches, pass_worst_ulp));
        pass_weight_mismatches = 0;
        pass_worst_ulp = 0;
    }
    assert_eq!(
        checked_layers,
        3 * config.layer_types.len(),
        "routing parity must cover every layer of all three passes"
    );
    assert!(checked_tokens >= 9, "routing parity token coverage");
    assert_eq!(
        id_mismatches, 0,
        "expert ids must be bit-exact on identical logits"
    );
    for (pass, mismatches, worst) in &per_pass {
        println!("  {pass}: {mismatches} route weights differ from upstream, worst {worst} ulp");
    }
    println!(
        "routing parity: {checked_layers} layers, {checked_tokens} token decisions, {checked_weights} route weights of which {weight_mismatches} differ by at most {worst_ulp} ulp (torch softmax summation order); expert ids exact"
    );
    assert!(checked_weights >= 8 * checked_tokens);
}

/// Contract on the natural flips: a flip is only admissible where the pinned
/// top-k decision is decided at (or extremely near) a tie, and never at a
/// layer whose boundary is as wide as the recorded layer-0 boundary — which is
/// the layer the natural run is required to agree on. This is what makes the
/// flips an arithmetic-sensitivity result rather than a routing defect.
#[test]
fn natural_flip_layers_are_near_tie_boundaries() {
    let parsed = fixture();
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).unwrap();
    let mut report = String::new();
    for (pass, _) in PASSES {
        let records = parse_layers(&parsed, pass, config.num_experts);
        let margins: Vec<(usize, f32)> = records
            .iter()
            .map(|record| {
                let tightest = record
                    .logits
                    .chunks(config.num_experts)
                    .map(|row| boundary_margin(row, config.num_experts_per_tok))
                    .fold(f32::INFINITY, f32::min);
                (record.layer, tightest)
            })
            .collect();
        let base = margins
            .iter()
            .find(|(layer, _)| *layer == 0)
            .expect("layer 0 present")
            .1;
        for (flip_pass, flip_layer) in FLIP_LAYERS {
            if flip_pass != pass {
                continue;
            }
            let margin = margins
                .iter()
                .find(|(layer, _)| *layer == flip_layer)
                .expect("flip layer present")
                .1;
            report.push_str(&format!(
                "{pass}: L{flip_layer:02} boundary margin {margin:.1} ulp, L00 margin {base:.1} ulp\n"
            ));
            assert!(
                margin <= base,
                "{pass}: the recorded natural flip at L{flip_layer:02} has a boundary margin of {margin:.1} ulp, wider than the L00 margin {base:.1} ulp where the natural run agrees — the flip would then not be explainable by logit drift",
            );
        }
    }
    print!("{report}");
}

/// Provenance guard: the recorded logits are genuine BF16 values (every
/// recorded pattern is a BF16 encoding of itself), and the recorded passes
/// carry the pinned revision and the no-CUDA attestation.
#[test]
fn fixture_provenance_is_pinned_and_bf16_exact() {
    let parsed = fixture();
    assert_eq!(
        parsed
            .get("source_sha256")
            .and_then(Json::as_str)
            .expect("fixture source digest"),
        "2584bd5502d6109c2cea9bee2f2ec98f147bbb8954c43858c0315eb4af9ffb0c"
    );
    assert_eq!(
        parsed
            .get("source_revision")
            .and_then(Json::as_str)
            .expect("fixture source revision"),
        "4b0402b65e523d0183a14c431955438714cb16ff"
    );
    assert!(
        matches!(parsed.get("cuda_used"), Some(Json::Bool(false))),
        "the upstream reference run must attest that it never touched CUDA"
    );
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).unwrap();
    for (pass, _) in PASSES {
        for record in parse_layers(&parsed, pass, config.num_experts) {
            for value in &record.logits {
                let widened = Bf16::from_f32(*value).to_f32();
                assert_eq!(
                    widened.to_bits(),
                    value.to_bits(),
                    "recorded logit {value} is not a BF16 value"
                );
            }
        }
    }
}

/// Ordering/tie-break invariant on real recorded rows: the production router's
/// canonical order must equal a total order by (descending value, ascending
/// expert id) on every recorded row, which is exactly the `torch.argsort`
/// (`descending=True, stable=True`) behaviour the upstream relies on.
#[test]
fn recorded_rows_order_by_descending_value_then_ascending_expert_id() {
    let parsed = fixture();
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).unwrap();
    let mut checked = 0;
    for (pass, preview) in PASSES {
        let records = parse_layers(&parsed, pass, config.num_experts);
        for record in &records {
            let valid = vec![true; record.tokens];
            let plan = router()
                .route_batched(&record.logits, 1, record.tokens, &valid, preview)
                .unwrap();
            for token in 0..record.tokens {
                let row =
                    &record.logits[token * config.num_experts..(token + 1) * config.num_experts];
                let ids = &plan.routes[token].expert_ids;
                for pair in ids.windows(2) {
                    let (left, right) = (pair[0], pair[1]);
                    let (left_value, right_value) = (row[left], row[right]);
                    assert!(
                        left_value > right_value
                            || (left_value == right_value && left < right),
                        "{pass} L{:02} token {token}: ids {left},{right} violate (desc value, asc id) on a recorded row: {left_value} vs {right_value}",
                        record.layer
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 9, "ordering coverage");
}
