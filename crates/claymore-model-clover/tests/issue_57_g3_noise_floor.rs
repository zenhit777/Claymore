//! Issue #57 / gate G3: measured noise floor of the routing decision.
//!
//! The #57 findings raise one question the audit could not answer numerically:
//! how much of the observed divergence is *unavoidable* — what does a different
//! but equally valid FP32 evaluation order, or the single least significant bit
//! of a BF16 router logit, already change? Without that floor, a G5 bound is a
//! guess and G4's "natural divergence" cannot be called natural.
//!
//! G3 measures it by re-running the production CPU path on a fixed set of
//! prompts, changing only the decision-carrying reduction:
//!
//! * `router_logits_ulp_{up,down}_s{1,2}` — one BF16 ULP on a fixed, seeded
//!   subset of the router logits. Router logits are exactly BF16-representable
//!   (the production router projection rounds to BF16), so one ULP is the
//!   smallest change that exists in the storage format.
//! * `router_order_*` — the router projection recomputed with an alternative FP32
//!   accumulation order (blocked 64, blocked 256, pairwise, reversed). The
//!   `Sequential` order reproduces the production kernel bit-for-bit, which is
//!   what makes the difference between orders a measurement and not a bug.
//!
//! Everything else (norms, attention/GDN, expert arithmetic, caches) stays the
//! production path: a variant re-derives only the routing plan from its own
//! logits and hands it to [`CloverGraphBackend::forward_moe`].
//!
//! Metrics, per prompt, variant against the same-prompt baseline:
//! * depth (layer index) of the first expert-set flip, plus the count of
//!   order-only flips (same set, different order);
//! * mean and minimum per-layer Jaccard of the selected expert sets;
//! * terminal top-1 agreement and mean top-10 overlap of the LM-head logits;
//! * per-layer relative L2 growth of the KV cache, the GDN convolution history
//!   and the GDN recurrent state.
//!
//! The campaign writes a JSON report (`CLAYMORE_M11_G3_OUT`) that
//! `tools/m11/g5_bounds.py` turns into *proposed* bounds. The proposal needs the
//! architect's approval; nothing in this file changes a tolerance.
//!
//! # Running it
//!
//! The campaign needs the pinned release (CPU streaming, no VRAM) and roughly
//! one full-stack prefill per prompt and variant:
//!
//! ```console
//! CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
//! CLAYMORE_M11_G3_OUT=docs/audits/logs/issue-57-g3-noise-floor-$(date +%F).json \
//! cargo test -p claymore-model-clover --release --locked \
//!     --test issue_57_g3_noise_floor -- --ignored --nocapture --test-threads 1
//! ```
//!
//! The non-ignored tests below validate the prompt fixture, the order machinery
//! and the ULP helper in CI, without weights.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use claymore_checkpoint::sha256::sha256;
use claymore_model_clover::weights::CloverCpuWeightStore;
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverCheckpointInventory, CloverConfig,
    CloverCpuBackend, CloverCpuBackendOptions, CloverGraph, CloverGraphBackend, CloverMoeRouter,
    CloverNormKind, CloverRoutingPlan, CONFIG_SHA256, INDEX_SHA256,
};
use claymore_tensor::Bf16;
use serde_json::{json, Value};

const PINNED_CONFIG_JSON: &str = include_str!("../../../docs/audits/fixtures/clover-config.json");
const DEFAULT_PROMPT_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/audits/fixtures/issue57-g3-prompts.json"
);
const DEFAULT_REPORT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/audits/logs/issue-57-g3-noise-floor-2026-11-29.json"
);
/// Perturb one logit out of every `PERTURB_EVERY`: a fixed, dense enough subset
/// that a routing flip cannot hide in the gaps.
const PERTURB_EVERY: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Blocked64,
    Blocked256,
    Pairwise,
    Reverse,
}

impl Order {
    fn label(self) -> &'static str {
        match self {
            Order::Blocked64 => "blocked_64",
            Order::Blocked256 => "blocked_256",
            Order::Pairwise => "pairwise",
            Order::Reverse => "reverse",
        }
    }

    fn all() -> [Order; 4] {
        [
            Order::Blocked64,
            Order::Blocked256,
            Order::Pairwise,
            Order::Reverse,
        ]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Baseline,
    RouterLogitsUlp { seed: u64, up: bool },
    LayerZeroInputUlp { seed: u64, up: bool },
    RouterOrder(Order),
}

impl Variant {
    fn label(self) -> String {
        match self {
            Variant::Baseline => "baseline".to_string(),
            Variant::RouterLogitsUlp { seed, up } => format!(
                "router_logits_ulp_{}_s{}",
                if up { "up" } else { "down" },
                seed
            ),
            Variant::LayerZeroInputUlp { seed, up } => format!(
                "layer0_input_ulp_{}_s{}",
                if up { "up" } else { "down" },
                seed
            ),
            Variant::RouterOrder(order) => format!("router_order_{}", order.label()),
        }
    }

    /// Nine variants: the baseline plus four BF16 ULP perturbations of the
    /// router logits and four alternative reduction orders.
    fn all() -> Vec<Variant> {
        let mut variants = vec![Variant::Baseline];
        for seed in [1u64, 2] {
            for up in [true, false] {
                variants.push(Variant::RouterLogitsUlp { seed, up });
            }
        }
        variants.extend(Order::all().map(Variant::RouterOrder));
        variants
    }

    /// The architect's G3 contract admits "±1 ULP BF16 sur les logits du
    /// routeur L00 / l'entrée de L00" — the layer-0 *input* is the second
    /// admissible injection point. It is measured separately from the router
    /// family: it perturbs the operand of the very first attention/GDN block,
    /// which is where the natural divergence starts.
    fn layer_zero_input_variants() -> Vec<Variant> {
        let mut variants = Vec::new();
        for seed in [1u64, 2] {
            for up in [true, false] {
                variants.push(Variant::LayerZeroInputUlp { seed, up });
            }
        }
        variants
    }
}

/// Golden-ratio mixer: fixed, seed-carrying, no RNG state, and no dependency on
/// a standard-library hash that could change between releases.
const fn mix(index: usize, seed: u64) -> u64 {
    (index as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
}

/// The neighbour of `value` that is exactly one BF16 ULP away in the direction
/// of larger (`up`) or smaller real values. Router logits are BF16 values
/// widened to FP32, so the neighbour exists in the storage format; the
/// assertion below rejects an operand for which "one ULP" would be undefined.
fn bf16_ulp(value: f32, up: bool) -> f32 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let stored = Bf16::from_f32(value);
    assert_eq!(
        stored.to_f32(),
        value,
        "the router logit {value} is not BF16-representable; a ULP step is undefined"
    );
    // Sign-magnitude layout: +1 in the bit pattern increases the magnitude of a
    // positive value and decreases the magnitude (so increases the value) of a
    // negative one.
    let step = if value.is_sign_negative() { -1 } else { 1 };
    let delta = if up { step } else { -step };
    let bits = i32::from(stored.to_bits()) + delta;
    Bf16::from_bits(u16::try_from(bits).expect("ULP step escapes the BF16 range")).to_f32()
}

fn bits(value: f32) -> u16 {
    Bf16::from_f32(value).to_bits()
}

/// Apply the deterministic BF16 perturbation to the layer-0 block input.
///
/// The architect's G3 contract admits "±1 ULP BF16 sur les logits du routeur
/// L00 / l'entrée de L00". This is the second injection point: it perturbs the
/// operand of the first attention/GDN block itself, before the residual enters
/// the block. The perturbation is applied to the *widened* activation value and
/// rounded back to BF16, so the perturbed activation stays on the BF16 grid —
/// exactly like the router-logit family.
fn apply_layer_zero_input_perturbation(
    input: &CloverActivation,
    seed: u64,
    up: bool,
) -> Option<CloverActivation> {
    let mut values: Vec<Bf16> = input.values().to_vec();
    let mut changed = false;
    for (index, value) in values.iter_mut().enumerate() {
        if mix(index, seed) % PERTURB_EVERY == 0 {
            let widened = value.to_f32();
            let perturbed = bf16_ulp(widened, up);
            if perturbed != widened {
                changed = true;
            }
            *value = Bf16::from_f32(perturbed);
        }
    }
    if !changed {
        return None;
    }
    CloverActivation::new(input.tokens(), input.hidden_size(), values).ok()
}

/// Apply the deterministic BF16 perturbation to one router-logit row.
///
/// The architect's G3 contract scopes the perturbation to the layer-0 router
/// logits (or the layer-0 input). Returning whether a value changed keeps the
/// scope explicit and testable instead of letting a later layer silently widen
/// the experiment.
fn apply_router_ulp_perturbation(logits: &mut [f32], layer: usize, seed: u64, up: bool) -> bool {
    if layer != 0 {
        return false;
    }
    let mut changed = false;
    logits.iter_mut().enumerate().for_each(|(index, value)| {
        if mix(index, seed) % PERTURB_EVERY == 0 {
            let perturbed = bf16_ulp(*value, up);
            changed |= perturbed != *value;
            *value = perturbed;
        }
    });
    changed
}

/// Production accumulation order, mirrored exactly from `moe::dot_bf16_f32`:
/// `sum + lhs * rhs`, left to right, FP32, rounded to BF16 once at the end.
/// Bit-identity with the production kernel is asserted by
/// `g3_sequential_order_reproduces_the_production_router_projection`.
fn dot_sequential(input: &[Bf16], weights: &[Bf16]) -> f32 {
    input
        .iter()
        .zip(weights)
        .fold(0.0f32, |sum, (left, right)| {
            sum + left.to_f32() * right.to_f32()
        })
}

fn dot_blocked(input: &[Bf16], weights: &[Bf16], chunk: usize) -> f32 {
    let mut partials: Vec<f32> = Vec::with_capacity(input.len().div_ceil(chunk));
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

fn dot_pairwise(input: &[Bf16], weights: &[Bf16]) -> f32 {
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

fn dot_reverse(input: &[Bf16], weights: &[Bf16]) -> f32 {
    input
        .iter()
        .zip(weights)
        .rev()
        .fold(0.0f32, |sum, (left, right)| {
            sum + left.to_f32() * right.to_f32()
        })
}

/// Router projection with an explicit reduction order; `None` is the production
/// sequential order. Each output element is rounded to BF16 exactly once, as the
/// production kernel does.
fn project_router_logits_ordered(
    input: &[Bf16],
    token_count: usize,
    hidden_size: usize,
    num_experts: usize,
    router_weight: &[Bf16],
    order: Option<Order>,
) -> Vec<f32> {
    assert_eq!(input.len(), token_count * hidden_size);
    assert_eq!(router_weight.len(), num_experts * hidden_size);
    let mut logits = Vec::with_capacity(token_count * num_experts);
    for token in 0..token_count {
        let row = &input[token * hidden_size..(token + 1) * hidden_size];
        for expert in 0..num_experts {
            let weights = &router_weight[expert * hidden_size..(expert + 1) * hidden_size];
            let sum = match order {
                None => dot_sequential(row, weights),
                Some(Order::Blocked64) => dot_blocked(row, weights, 64),
                Some(Order::Blocked256) => dot_blocked(row, weights, 256),
                Some(Order::Pairwise) => dot_pairwise(row, weights),
                Some(Order::Reverse) => dot_reverse(row, weights),
            };
            logits.push(Bf16::from_f32(sum).to_f32());
        }
    }
    logits
}

/// Reads the clean per-layer state out of the production backend. The state
/// accessors are inherent to `CloverCpuBackend`, not part of
/// [`CloverGraphBackend`], so they are reached through this trait.
trait StateReader {
    fn conv_history(&self, layer: usize) -> Vec<f32>;
    fn ssm_state(&self, layer: usize) -> Vec<f32>;
    fn kv_keys(&self, layer: usize) -> Vec<f32>;
    fn kv_values(&self, layer: usize) -> Vec<f32>;
}

impl StateReader for claymore_model_clover::CloverCpuBackend<claymore_device::CpuDevice> {
    fn conv_history(&self, layer: usize) -> Vec<f32> {
        self.gdn_conv_history(layer).to_vec()
    }
    fn ssm_state(&self, layer: usize) -> Vec<f32> {
        self.gdn_ssm_state(layer).to_vec()
    }
    fn kv_keys(&self, layer: usize) -> Vec<f32> {
        self.kv_cache(layer).0.to_vec()
    }
    fn kv_values(&self, layer: usize) -> Vec<f32> {
        self.kv_cache(layer).1.to_vec()
    }
}

/// Variant-injecting decorator around the production backend. Only
/// `router_logits` and `forward_moe` are touched; the variant re-derives the
/// routing plan and everything downstream stays production code.
struct Probe<'a, 'w, B> {
    inner: &'a mut B,
    store: &'w CloverCpuWeightStore<'w>,
    router: CloverMoeRouter,
    variant: Variant,
    hidden_size: usize,
    num_experts: usize,
    gate_weight: Vec<Bf16>,
    gate_layer: Option<usize>,
    variant_logits: Vec<f32>,
    expert_sets: Vec<Vec<Vec<usize>>>,
    order_only_flips: usize,
}

impl<B: CloverGraphBackend> Probe<'_, '_, B> {
    fn new<'a, 'w>(
        inner: &'a mut B,
        store: &'w CloverCpuWeightStore<'w>,
        router: CloverMoeRouter,
        variant: Variant,
        hidden_size: usize,
        num_experts: usize,
    ) -> Probe<'a, 'w, B> {
        Probe {
            inner,
            store,
            router,
            variant,
            hidden_size,
            num_experts,
            gate_weight: Vec::new(),
            gate_layer: None,
            variant_logits: Vec::new(),
            expert_sets: Vec::new(),
            order_only_flips: 0,
        }
    }

    fn gate(&mut self, layer: usize) -> Result<(), String> {
        if self.gate_layer == Some(layer) {
            return Ok(());
        }
        let name = format!("model.layers.{layer}.mlp.gate.weight");
        let shape = self
            .store
            .tensor_shape(&name)
            .ok_or_else(|| format!("{name}: not in the checkpoint inventory"))?
            .to_vec();
        let elements = shape.iter().product::<usize>();
        self.gate_weight = self
            .store
            .read_bf16(&name, 0, elements)
            .map_err(|error| format!("{name}: {error}"))?;
        self.gate_layer = Some(layer);
        Ok(())
    }

    fn take(self) -> (Vec<Vec<Vec<usize>>>, usize) {
        (self.expert_sets, self.order_only_flips)
    }
}

impl<B: CloverGraphBackend> CloverGraphBackend for Probe<'_, '_, B> {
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
        let perturbed;
        let input = match self.variant {
            Variant::LayerZeroInputUlp { seed, up } if layer == 0 => {
                perturbed = apply_layer_zero_input_perturbation(input, seed, up);
                perturbed.as_ref().unwrap_or(input)
            }
            _ => input,
        };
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
        let perturbed;
        let input = match self.variant {
            Variant::LayerZeroInputUlp { seed, up } if layer == 0 => {
                perturbed = apply_layer_zero_input_perturbation(input, seed, up);
                perturbed.as_ref().unwrap_or(input)
            }
            _ => input,
        };
        self.inner
            .forward_full_attention(layer, input, valid, prefix_valid, positions, preview)
    }

    fn router_logits(
        &mut self,
        layer: usize,
        input: &CloverActivation,
    ) -> Result<Vec<f32>, String> {
        let produced = match self.variant {
            Variant::Baseline => self.inner.router_logits(layer, input)?,
            Variant::RouterLogitsUlp { seed, up } => {
                let mut logits = self.inner.router_logits(layer, input)?;
                apply_router_ulp_perturbation(&mut logits, layer, seed, up);
                logits
            }
            Variant::RouterOrder(order) => {
                self.gate(layer)?;
                project_router_logits_ordered(
                    input.values(),
                    input.tokens(),
                    self.hidden_size,
                    self.num_experts,
                    &self.gate_weight,
                    Some(order),
                )
            }
            // The layer-0 input family perturbs the block operand, not the
            // router: the router keeps the production projection so the
            // measured divergence comes from the perturbed block entry only.
            Variant::LayerZeroInputUlp { .. } => self.inner.router_logits(layer, input)?,
        };
        assert_eq!(
            produced.len(),
            input.tokens() * self.num_experts,
            "L{layer}: router logit count"
        );
        assert!(
            produced.iter().all(|value| value.is_finite()),
            "L{layer}: non-finite router logit"
        );
        self.variant_logits = produced.clone();
        Ok(produced)
    }

    fn forward_moe(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        routing: &CloverRoutingPlan,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        // The baseline executes the plan the graph derived; a variant re-derives
        // its plan from its own logits and executes *that* through the production
        // MoE path.
        let effective = if self.variant == Variant::Baseline {
            routing.clone()
        } else {
            assert_eq!(
                self.variant_logits.len(),
                input.tokens() * self.num_experts,
                "L{layer}: variant logits were not produced for this token count"
            );
            self.router
                .route(&self.variant_logits, input.tokens(), valid, preview)
                .map_err(|error| format!("L{layer}: router.route: {error}"))?
        };
        // Order-only flips (same expert set, different order) are counted
        // separately: only a set change alters which experts are reachable.
        for (variant_route, base_route) in effective.routes.iter().zip(&routing.routes) {
            let mut variant_ids = variant_route.expert_ids.clone();
            let mut base_ids = base_route.expert_ids.clone();
            variant_ids.sort_unstable();
            base_ids.sort_unstable();
            if variant_ids == base_ids && variant_route.expert_ids != base_route.expert_ids {
                self.order_only_flips += 1;
            }
        }
        let sets = effective
            .routes
            .iter()
            .map(|route| {
                let mut ids = route.expert_ids.clone();
                ids.sort_unstable();
                ids
            })
            .collect();
        self.expert_sets.push(sets);
        self.inner
            .forward_moe(layer, input, &effective, valid, preview)
    }

    fn final_norm(&mut self, input: &CloverActivation) -> Result<CloverActivation, String> {
        self.inner.final_norm(input)
    }

    fn lm_head(&mut self, input: &CloverActivation) -> Result<Vec<f32>, String> {
        self.inner.lm_head(input)
    }
}

/// Per-layer clean state, read from the production backend after a run.
#[derive(Clone, Default)]
struct StateSnapshot {
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

#[derive(Clone, Default)]
struct Observation {
    logits: Vec<f32>,
    sets: Vec<Vec<Vec<usize>>>,
    order_only_flips: usize,
    state: StateSnapshot,
}

fn snapshot(reader: &impl StateReader, layers: usize) -> StateSnapshot {
    StateSnapshot {
        conv: (0..layers)
            .map(|layer| reader.conv_history(layer))
            .collect(),
        ssm: (0..layers).map(|layer| reader.ssm_state(layer)).collect(),
        keys: (0..layers).map(|layer| reader.kv_keys(layer)).collect(),
        values: (0..layers).map(|layer| reader.kv_values(layer)).collect(),
    }
}

fn rel_l2(actual: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(
        actual.len(),
        reference.len(),
        "state element count mismatch"
    );
    let mut delta = 0.0f64;
    let mut base = 0.0f64;
    for (&got, &want) in actual.iter().zip(reference) {
        let d = (got - want) as f64;
        delta += d * d;
        base += (want as f64) * (want as f64);
    }
    if base > 0.0 {
        (delta / base).sqrt()
    } else if delta > 0.0 {
        // A reference that is exactly zero everywhere has no relative scale: any
        // difference is total, never a silent zero.
        f64::INFINITY
    } else {
        0.0
    }
}

fn jaccard(left: &[usize], right: &[usize]) -> f64 {
    let mut intersection = 0usize;
    let (mut a, mut b) = (0usize, 0usize);
    while a < left.len() && b < right.len() {
        match left[a].cmp(&right[b]) {
            std::cmp::Ordering::Equal => {
                intersection += 1;
                a += 1;
                b += 1;
            }
            std::cmp::Ordering::Less => a += 1,
            std::cmp::Ordering::Greater => b += 1,
        }
    }
    let union = left.len() + right.len() - intersection;
    if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    }
}

fn overlap(a: &[usize], b: &[usize]) -> usize {
    a.iter().filter(|value| b.contains(value)).count()
}

/// Terminal top-10 vocabulary ids of each position of the block.
fn top_ten(logits: &[f32], tokens: usize) -> Vec<Vec<usize>> {
    let per_token = logits.len() / tokens;
    assert_eq!(logits.len() % tokens, 0, "terminal logits length");
    (0..tokens)
        .map(|token| {
            let row = &logits[token * per_token..(token + 1) * per_token];
            let mut order = claymore_tensor::stable_descending_order(row);
            order.truncate(10);
            order
        })
        .collect()
}

fn read_fixture(path: &Path) -> Value {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn hex(bytes: &[u8]) -> String {
    sha256(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn fixture_path() -> PathBuf {
    PathBuf::from(
        env::var("CLAYMORE_M11_G3_PROMPTS").unwrap_or_else(|_| DEFAULT_PROMPT_FIXTURE.to_string()),
    )
}

/// The committed G3 prompt set must stay fixed, distinct and in vocabulary: the
/// whole noise-floor argument depends on inputs that cannot drift.
#[test]
fn g3_prompt_fixture_is_fixed_and_in_vocabulary() {
    let path = fixture_path();
    let fixture = read_fixture(&path);
    let prompts = fixture
        .get("prompts")
        .and_then(Value::as_array)
        .expect("prompts must be an array");
    assert_eq!(prompts.len(), 8, "G3 needs eight fixed prompts");
    let vocab_high = fixture
        .pointer("/id_range/high_exclusive")
        .and_then(Value::as_u64)
        .expect("id_range.high_exclusive") as i64;
    let block_size = fixture
        .get("block_size")
        .and_then(Value::as_u64)
        .expect("block_size") as usize;
    let pinned_head = fixture
        .get("pinned_prompt_token_ids")
        .and_then(Value::as_array)
        .expect("pinned_prompt_token_ids")
        .iter()
        .map(|value| value.as_i64().expect("token id"))
        .collect::<Vec<_>>();

    let mut seen: Vec<Vec<i64>> = Vec::new();
    let mut block_aligned = 0usize;
    for (index, prompt) in prompts.iter().enumerate() {
        let ids = prompt
            .get("token_ids")
            .and_then(Value::as_array)
            .expect("token_ids must be an array")
            .iter()
            .map(|value| value.as_i64().expect("token id must be an integer"))
            .collect::<Vec<_>>();
        assert_eq!(
            ids.len(),
            prompt
                .get("tokens")
                .and_then(Value::as_u64)
                .expect("tokens") as usize,
            "P{index}: declared token count"
        );
        assert!(
            ids.iter().all(|id| *id >= 0 && *id < vocab_high),
            "P{index}: a token id escapes the recorded vocabulary range"
        );
        // Every prompt shares the pinned M11.4 head, so the embedding path stays
        // the audited one.
        assert_eq!(
            &ids[..pinned_head.len()],
            pinned_head.as_slice(),
            "P{index}: does not start with the pinned prompt"
        );
        if ids.len() % block_size == 0 {
            block_aligned += 1;
        }
        assert!(!seen.contains(&ids), "P{index}: duplicate prompt");
        seen.push(ids.clone());
        // The recorded digest is the contract with any re-generation.
        let encoded = serde_json::to_string(&ids).expect("encode ids");
        assert_eq!(
            hex(encoded.as_bytes()),
            prompt
                .get("sha256")
                .and_then(Value::as_str)
                .expect("prompt sha256"),
            "P{index}: prompt digest does not match the token ids"
        );
    }
    assert!(
        block_aligned >= 2,
        "at least two lengths must be block-aligned to straddle a block boundary"
    );
    assert!(
        seen.windows(2).all(|pair| pair[0].len() != pair[1].len()),
        "consecutive prompts must differ in length"
    );
}

/// One row of operands for the order study.
struct Operands {
    input: Vec<Bf16>,
    weight: Vec<Bf16>,
    tokens: usize,
    hidden: usize,
    experts: usize,
}

/// Well-conditioned operands: bounded magnitudes, no cancellation.
fn well_conditioned(tokens: usize, hidden: usize, experts: usize) -> Operands {
    Operands {
        input: (0..tokens * hidden)
            .map(|index| Bf16::from_f32(((index as f32) * 0.017).sin() * 0.75))
            .collect(),
        weight: (0..experts * hidden)
            .map(|index| Bf16::from_f32(((index as f32) * 0.031).cos() * 0.05))
            .collect(),
        tokens,
        hidden,
        experts,
    }
}

/// Absorption stress: one large positive and one large negative weight per
/// expert, placed in different reduction blocks, plus weights small enough to be
/// absorbed into them in FP32. The exact row sum is the small residual — which is
/// precisely the case where FP32 accumulation order decides the answer.
fn absorption_stress(tokens: usize, hidden: usize, experts: usize) -> Operands {
    let big = 2048.0f32;
    let small = 2.0f32.powi(-30);
    let weight: Vec<Bf16> = (0..experts)
        .flat_map(|expert| {
            let positive = expert % hidden;
            let negative = (expert + hidden / 2) % hidden;
            (0..hidden).map(move |column| match column {
                _ if column == positive => Bf16::from_f32(big),
                _ if column == negative => Bf16::from_f32(-big),
                _ => Bf16::from_f32(small),
            })
        })
        .collect();
    Operands {
        input: vec![Bf16::from_f32(1.0); tokens * hidden],
        weight,
        tokens,
        hidden,
        experts,
    }
}

/// Compare every alternative order against the production order for one dataset.
/// `require_primitive_bound` asserts that no order escapes the already-pinned BF16
/// spacing bound — meaningful only for well-conditioned rows (see the caller).
fn study_orders(
    label: &str,
    operands: &Operands,
    require_primitive_bound: bool,
) -> (usize, f64, usize) {
    let production = claymore_model_clover::project_router_logits_cpu(
        &operands.input,
        operands.tokens,
        operands.hidden,
        operands.experts,
        &operands.weight,
    )
    .expect("production router projection");
    let sequential = project_router_logits_ordered(
        &operands.input,
        operands.tokens,
        operands.hidden,
        operands.experts,
        &operands.weight,
        None,
    );
    assert_eq!(
        production, sequential,
        "{label}: the sequential order must reproduce the production kernel bit-for-bit"
    );

    let mut differing_total = 0usize;
    let mut worst_relative = 0.0f64;
    for order in Order::all() {
        let variant = project_router_logits_ordered(
            &operands.input,
            operands.tokens,
            operands.hidden,
            operands.experts,
            &operands.weight,
            Some(order),
        );
        assert_eq!(variant.len(), production.len());
        let mut differing = 0usize;
        let mut worst = 0.0f64;
        for (got, want) in variant.iter().zip(&production) {
            assert!(
                got.is_finite() && want.is_finite(),
                "{label}: non-finite logit"
            );
            let delta = (got - want).abs();
            let scale = want.abs().max(f32::MIN_POSITIVE);
            worst = worst.max((delta / scale) as f64);
            if delta != 0.0 {
                differing += 1;
            }
            if require_primitive_bound {
                assert!(
                    delta <= scale / 128.0,
                    "{label}/{order:?}: delta {delta:.3e} escapes the 2^-7 primitive bound \
                     at {want:.6}"
                );
            }
        }
        println!(
            "[issue-57][G3] dataset={label} order={} differing_logits={differing}/{} \
             worst_relative={worst:.3e}",
            order.label(),
            production.len(),
        );
        differing_total += differing;
        worst_relative = worst_relative.max(worst);
    }
    (differing_total, worst_relative, production.len())
}

/// The order machinery must reproduce the production router projection exactly in
/// sequential order (otherwise nothing measured downstream means anything); for
/// well-conditioned rows every alternative order must stay inside the
/// already-pinned BF16 primitive bound; and at least one dataset must be
/// order-sensitive, so the alternative kernels are demonstrably exercised.
#[test]
fn g3_sequential_order_reproduces_the_production_router_projection() {
    let benign = study_orders("well_conditioned", &well_conditioned(3, 1024, 32), true);
    println!(
        "[issue-57][G3] dataset=well_conditioned total_differing_logits={}/{} \
         worst_relative={:.3e} (inside the pinned 2^-7 bound)",
        benign.0, benign.2, benign.1
    );

    let stress = study_orders("absorption_stress", &absorption_stress(2, 1024, 16), false);
    assert!(
        stress.0 > 0,
        "no accumulation order changed a single logit on either dataset: the \
         reduction-order machinery is not being exercised"
    );
    println!(
        "[issue-57][G3] dataset=absorption_stress total_differing_logits={}/{} \
         worst_relative={:.3e} — where FP32 terms absorb into each other the accumulation \
         order is not bounded relative to the result; that is why G3 measures the floor \
         instead of assuming it",
        stress.0, stress.2, stress.1
    );
}

/// The architect's G3 contract scopes the deterministic BF16 perturbation to
/// the layer-0 router logits (or the layer-0 input). Applying it again at every
/// layer is a different, much wider experiment and must not pass as G3.
#[test]
fn g3_ulp_perturbation_is_scoped_to_layer_zero() {
    let mut layer_zero = vec![1.0f32; 16];
    let layer_zero_changed = apply_router_ulp_perturbation(&mut layer_zero, 0, 1, true);
    assert!(layer_zero_changed);
    assert!(layer_zero.iter().any(|value| *value != 1.0));

    let mut later_layer = vec![1.0f32; 16];
    let later_layer_changed = apply_router_ulp_perturbation(&mut later_layer, 1, 1, true);
    assert!(!later_layer_changed);
    assert!(later_layer.iter().all(|value| *value == 1.0));
}

/// A one-ULP router-logit perturbation must be exactly one bit, and must be able
/// to change a routing decision — otherwise the ULP variants measure nothing.
#[test]
fn g3_ulp_helper_is_one_bit_and_decision_relevant() {
    let value = 1.25f32;
    let up = bf16_ulp(value, true);
    let down = bf16_ulp(value, false);
    assert!(up > value && down < value);
    assert_eq!(bits(up) - bits(value), 1);
    assert_eq!(bits(value) - bits(down), 1);
    // Negative operands: "up" moves towards zero, and the step is still one bit.
    let negative = -1.25f32;
    let negative_up = bf16_ulp(negative, true);
    assert!(negative_up > negative);
    assert_eq!(bits(negative) - bits(negative_up), 1);

    // Two experts whose logits differ by exactly one ULP: moving the leading one
    // down and the trailing one up by that same ULP strictly inverts them, so the
    // top-1 expert must change while the top-k width stays the same. A two-ULP gap
    // would only produce a tie, and a tie keeps the lower index — which would test
    // the tie rule, not the sensitivity.
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    let router = CloverMoeRouter::from_config(&config);
    let mut logits = vec![0.0f32; router.num_experts];
    let leading = Bf16::from_f32(1.0).to_f32();
    logits[7] = leading;
    logits[11] = bf16_ulp(leading, false);
    assert!(logits[7] > logits[11] && bits(logits[7]) - bits(logits[11]) == 1);
    let valid = vec![true];
    let base = router
        .route(&logits, 1, &valid, false)
        .expect("baseline routing");
    assert_eq!(
        base.routes[0].expert_ids[0], 7,
        "the crafted row must rank expert 7 first"
    );
    let mut perturbed = logits.clone();
    perturbed[7] = bf16_ulp(perturbed[7], false);
    perturbed[11] = bf16_ulp(perturbed[11], true);
    let flipped = router
        .route(&perturbed, 1, &valid, false)
        .expect("perturbed routing");
    assert_ne!(
        flipped.routes[0].expert_ids[0], base.routes[0].expert_ids[0],
        "a one-ULP swap of two nearly tied logits must change the top-1 expert"
    );
    assert_eq!(
        flipped.routes[0].expert_ids.len(),
        router.experts_per_token,
        "the top-k width must not change"
    );
}

/// Metric helpers must not hide a divergence behind an empty reference.
#[test]
fn g3_metric_helpers_are_vacuity_resistant() {
    let ids: Vec<usize> = vec![1, 4, 9];
    assert_eq!(jaccard(&ids, &ids), 1.0);
    assert_eq!(jaccard(&ids, &[1, 4, 10]), 2.0 / 4.0);
    assert_eq!(overlap(&[1, 2, 3], &[3, 4, 5]), 1);
    assert_eq!(rel_l2(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    assert!(rel_l2(&[1.0, 2.0], &[0.0, 0.0]).is_infinite());
    let top = top_ten(&[0.1f32, 0.9, 0.5, 0.4, 0.8, 0.2], 2);
    assert_eq!(top.len(), 2);
    assert_eq!(top[0][0], 1, "the largest logit of the first row");
    assert_eq!(top[1][0], 1, "the largest logit of the second row");
}

/// G3 campaign. Ignored: needs the pinned release (CPU streaming) and roughly one
/// full-stack prefill per prompt and variant.
#[test]
#[ignore]
fn g3_noise_floor_campaign() {
    let checkpoint =
        env::var("CLAYMORE_M11_CHECKPOINT").expect("CLAYMORE_M11_CHECKPOINT must be set");
    let root = PathBuf::from(checkpoint);
    let fixture = fixture_path();
    let report_path = PathBuf::from(
        env::var("CLAYMORE_M11_G3_OUT").unwrap_or_else(|_| DEFAULT_REPORT.to_string()),
    );
    let max_prompts = env::var("CLAYMORE_M11_G3_MAX_PROMPTS")
        .ok()
        .map(|value| value.parse::<usize>().expect("CLAYMORE_M11_G3_MAX_PROMPTS"))
        .unwrap_or(usize::MAX);
    let selected: Vec<String> = env::var("CLAYMORE_M11_G3_VARIANTS")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let fixture_json = read_fixture(&fixture);
    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).expect("pinned config must parse");
    config
        .validate_pinned()
        .expect("pinned config must stay pinned");
    let store_inventory = CloverCheckpointInventory::inspect_pinned(&root, &config)
        .expect("pinned checkpoint inventory inspection failed (store)");
    store_inventory
        .validate_pinned_tensor_schema()
        .expect("pinned tensor schema validation failed (store)");
    let store = CloverCpuWeightStore::new(&store_inventory);
    let backend_inventory = CloverCheckpointInventory::inspect_pinned(&root, &config)
        .expect("pinned checkpoint inventory inspection failed (backend)");
    backend_inventory
        .validate_pinned_tensor_schema()
        .expect("pinned tensor schema validation failed (backend)");
    let router = CloverMoeRouter::from_config(&config);
    let layers = config.layer_types.len();
    let hidden = config.hidden_size;
    let experts = config.num_experts;
    let block_size = config.block_size;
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
        backend_inventory,
        CloverCpuBackendOptions {
            expert_budgets: budgets,
            eviction: claymore_memory::EvictionPolicy::Lru,
            cancellation: None,
            attention_dtype: CloverAttentionDtype::F32,
        },
    )
    .expect("Clover CPU backend creation failed");
    let graph = CloverGraph::new_pinned(config.clone()).expect("pinned graph");

    let mut all_variants = Variant::all();
    all_variants.extend(Variant::layer_zero_input_variants());
    let variants: Vec<Variant> = all_variants
        .into_iter()
        .filter(|variant| selected.is_empty() || selected.contains(&variant.label()))
        .collect();
    assert!(
        variants.contains(&Variant::Baseline),
        "the baseline variant is required and cannot be filtered out"
    );
    println!(
        "[issue-57][G3] layers={layers} hidden={hidden} experts={experts} block={block_size} \
         variants={} fixture={}",
        variants.len(),
        fixture.display()
    );

    let prompts = fixture_json
        .get("prompts")
        .and_then(Value::as_array)
        .expect("prompts must be an array");
    let mut report_prompts = Vec::new();
    let mut envelope: BTreeMap<String, f64> = BTreeMap::new();

    for prompt in prompts.iter().take(max_prompts) {
        let id = prompt
            .get("id")
            .and_then(Value::as_str)
            .expect("prompt id")
            .to_string();
        let ids: Vec<u32> = prompt
            .get("token_ids")
            .and_then(Value::as_array)
            .expect("token_ids")
            .iter()
            .map(|value| value.as_u64().expect("token id") as u32)
            .collect();
        let tokens = ids.len();
        let valid = vec![true; tokens];
        let positions: Vec<usize> = (0..tokens).collect();
        println!("[issue-57][G3] prompt={id} tokens={tokens}");

        let mut baseline: Option<Observation> = None;
        let mut variants_report = Vec::new();
        for variant in &variants {
            backend.reset_session().expect("session reset between runs");
            let observation = {
                let mut probe = Probe::new(&mut backend, &store, router, *variant, hidden, experts);
                let output = graph
                    .forward_causal(&mut probe, &ids, &valid, &[], &positions)
                    .unwrap_or_else(|error| panic!("{id}/{}: forward: {error}", variant.label()));
                let (sets, order_only_flips) = probe.take();
                let normalized = backend
                    .final_norm(&output.hidden)
                    .expect("final norm for the terminal readout");
                let logits = backend
                    .lm_head(&normalized)
                    .expect("lm_head for the terminal readout");
                let state = snapshot(&backend, layers);
                Observation {
                    logits,
                    sets,
                    order_only_flips,
                    state,
                }
            };
            if *variant == Variant::Baseline {
                assert_eq!(observation.sets.len(), layers, "one routing plan per layer");
                for (layer, plan) in observation.sets.iter().enumerate() {
                    assert_eq!(plan.len(), tokens, "L{layer}: one route per token");
                    assert!(
                        plan.iter().all(|ids| ids.len() == router.experts_per_token),
                        "L{layer}: every route must select top-k experts"
                    );
                }
                baseline = Some(observation.clone());
                println!("[issue-57][G3] prompt={id} variant=baseline reference captured");
                continue;
            }
            let reference = baseline
                .as_ref()
                .expect("the baseline must run before any variant");

            // -- routing metrics
            let mut first_flip_layer: Option<usize> = None;
            let mut first_flip_token = 0usize;
            let mut jaccard_by_layer = Vec::with_capacity(layers);
            for (layer, (got, want)) in observation.sets.iter().zip(&reference.sets).enumerate() {
                assert_eq!(got.len(), want.len(), "{id}: token count per layer");
                let mut sum = 0.0f64;
                for (token, (got_ids, want_ids)) in got.iter().zip(want).enumerate() {
                    sum += jaccard(got_ids, want_ids);
                    if got_ids != want_ids && first_flip_layer.is_none() {
                        first_flip_layer = Some(layer);
                        first_flip_token = token;
                        println!(
                            "[issue-57][G3] prompt={id} variant={} first expert-set flip \
                             layer=L{layer:02} token={token} got={got_ids:?} want={want_ids:?}",
                            variant.label()
                        );
                    }
                }
                jaccard_by_layer.push(sum / got.len() as f64);
            }
            let mean_jaccard = jaccard_by_layer.iter().sum::<f64>() / jaccard_by_layer.len() as f64;
            let min_jaccard = jaccard_by_layer
                .iter()
                .fold(f64::INFINITY, |acc, &value| acc.min(value));

            // -- terminal readout
            let got_top10 = top_ten(&observation.logits, tokens);
            let want_top10 = top_ten(&reference.logits, tokens);
            let mut top1_hits = 0usize;
            let mut overlap_sum = 0usize;
            for (got, want) in got_top10.iter().zip(&want_top10) {
                if got.first() == want.first() {
                    top1_hits += 1;
                }
                overlap_sum += overlap(got, want);
            }
            let top1_agreement = top1_hits as f64 / tokens as f64;
            let mean_overlap = overlap_sum as f64 / tokens as f64;

            // -- clean state growth
            let mut max_state_rel = 0.0f64;
            let mut per_layer_state = Vec::with_capacity(layers);
            for layer in 0..layers {
                let conv = rel_l2(&observation.state.conv[layer], &reference.state.conv[layer]);
                let ssm = rel_l2(&observation.state.ssm[layer], &reference.state.ssm[layer]);
                let keys = rel_l2(&observation.state.keys[layer], &reference.state.keys[layer]);
                let values = rel_l2(
                    &observation.state.values[layer],
                    &reference.state.values[layer],
                );
                max_state_rel = max_state_rel.max(conv).max(ssm).max(keys).max(values);
                per_layer_state.push(json!({
                    "layer": layer,
                    "conv_rel_l2": conv,
                    "ssm_rel_l2": ssm,
                    "kv_keys_rel_l2": keys,
                    "kv_values_rel_l2": values,
                }));
            }

            let order_only_flips = observation.order_only_flips;
            println!(
                "[issue-57][G3] prompt={id} variant={variant} first_flip_layer={first_flip:?} \
                 first_flip_token={first_flip_token} order_only_flips={order_only_flips} \
                 mean_jaccard={mean_jaccard:.6} min_jaccard={min_jaccard:.6} \
                 top1_agreement={top1_agreement:.6} top10_overlap={mean_overlap:.4} \
                 max_state_rel_l2={max_state_rel:.3e}",
                variant = variant.label(),
                first_flip = first_flip_layer,
            );
            variants_report.push(json!({
                "prompt": id,
                "tokens": tokens,
                "variant": variant.label(),
                "first_expert_flip_layer": first_flip_layer,
                "first_expert_flip_token": first_flip_token,
                "order_only_flips": observation.order_only_flips,
                "mean_expert_jaccard": mean_jaccard,
                "min_layer_expert_jaccard": min_jaccard,
                "terminal_top1_agreement": top1_agreement,
                "terminal_top10_mean_overlap": mean_overlap,
                "max_state_rel_l2": max_state_rel,
                "per_layer_state": per_layer_state,
            }));
            for (key, value) in [
                ("expert_set_divergence", 1.0 - mean_jaccard),
                ("terminal_top1_disagreement", 1.0 - top1_agreement),
                ("terminal_top10_disagreement", 1.0 - mean_overlap / 10.0),
                ("max_state_rel_l2", max_state_rel),
            ] {
                let entry = envelope.entry(key.to_string()).or_insert(0.0);
                if value > *entry {
                    *entry = value;
                }
            }
        }
        report_prompts.push(json!({
            "prompt": id,
            "tokens": tokens,
            "prompt_sha256": prompt.get("sha256"),
            "variants": variants_report,
        }));
    }

    let envelope_json = json!({
        "status": "proposed_unapproved",
        "note": "G3 measured envelope: G5 turns these worst-case deviations into candidate \
                 bounds and the architect approves or rejects them. Nothing here relaxes \
                 an existing tolerance.",
        "worst_deviation": envelope,
    });
    let report = json!({
        "issue": 57,
        "gate": "G3",
        "reference_kind": "claymore_cpu_production_path_vs_variant_rederivation",
        "config_sha256": CONFIG_SHA256,
        "index_sha256": INDEX_SHA256,
        "prompt_fixture": fixture.display().to_string(),
        "prompt_fixture_sha256": hex(
            fs::read(&fixture).expect("read the prompt fixture").as_slice()
        ),
        "block_size": block_size,
        "layers": layers,
        "hidden_size": hidden,
        "num_experts": experts,
        "variants": variants
            .iter()
            .map(|variant| variant.label())
            .collect::<Vec<_>>(),
        "prompts": report_prompts,
        "envelope": envelope_json,
    });
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent).expect("create the report directory");
    }
    fs::write(
        &report_path,
        format!(
            "{}\n",
            serde_json::to_string_pretty(&report).expect("serialize the report")
        ),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", report_path.display()));
    println!(
        "[issue-57][G3] wrote {} ({} prompt groups)",
        report_path.display(),
        report_prompts.len()
    );
    println!("[issue-57][G3] envelope: {envelope_json}");
    assert!(
        !report_prompts.is_empty(),
        "the campaign compared no prompt"
    );
}
