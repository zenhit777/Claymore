//! Forensics for the A3.4 preview-logit ranking divergence
//! (`docs/audits/m11.4-a34-root-cause-forensics-2026-11-29.md`).
//!
//! Runs the pinned-preview pass (upstream routing injected) and dumps, per
//! preview logits row:
//!   * whole-row logits aggregates (absmax, sum of squares) versus the
//!     upstream fixture aggregates — this covers all 248 320 logits, not only
//!     the recorded top ten;
//!   * the top-14 vocab ids and values under an unstable sort with no tie
//!     rule (the comparator A3.4 used before the canonical ranking rule) and
//!     under the upstream rule (`torch.argsort(descending=True, stable=True)`:
//!     descending value, ties broken by ascending vocab id);
//!   * the tie cluster (count of ids sharing the same exact FP32 value) around
//!     the top-10 boundary, ranks 8..=14.
//!
//! The asserted invariant is the strongest statement that holds under the
//! current numeric contract: with upstream's routing injected, the top-1 of
//! every preview logits row equals upstream's argmax under the canonical
//! (upstream-faithful) ranking rule. The top-10 *membership* is deliberately
//! not asserted here — that is A3.4's contract; this test measures why it
//! currently cannot hold at the measured chain precision. The test is
//! self-contained (no production ranking helper) so the same file runs
//! unchanged on pre-B1 and post-B1 trees for the A/B.
//!
//! Requires the authentic checkpoint:
//!   CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
//!     cargo test --release -p claymore-model-clover \
//!       --test m11_4_upstream_logits_forensics -- --ignored --nocapture

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::path::PathBuf;

use claymore_checkpoint::strict_json::Json;
use claymore_model_clover::{
    CloverActivation, CloverAttentionDtype, CloverCheckpointInventory, CloverConfig,
    CloverCpuBackend, CloverCpuBackendOptions, CloverGraph, CloverGraphBackend, CloverNormKind,
    CloverRoutingPlan, TokenRoute,
};
use claymore_runtime::CancellationToken;

const PINNED_CONFIG_JSON: &str = include_str!("../../../docs/audits/fixtures/clover-config.json");
const FIXTURE_JSON: &str =
    include_str!("../../../docs/audits/fixtures/m114-upstream-reference.json");

fn object<'a>(json: &'a Json, key: &str, context: &str) -> &'a Json {
    json.get(key)
        .unwrap_or_else(|| panic!("{context}: missing key {key}"))
}

fn number(json: &Json, key: &str, context: &str) -> f64 {
    match object(json, key, context) {
        Json::Number(value) => value
            .as_f64()
            .unwrap_or_else(|| panic!("{context}: key {key} is not a float")),
        other => panic!("{context}: key {key} is {} not a number", other.type_name()),
    }
}

fn array<'a>(json: &'a Json, key: &str, context: &str) -> &'a [Json] {
    object(json, key, context)
        .as_array()
        .unwrap_or_else(|| panic!("{context}: key {key} is not an array"))
}

fn floats(json: &Json, key: &str, context: &str) -> Vec<f64> {
    array(json, key, context)
        .iter()
        .map(|value| match value {
            Json::Number(number) => number
                .as_f64()
                .unwrap_or_else(|| panic!("{context}: {key} entry is not a float")),
            other => panic!("{context}: {key} entry is {}", other.type_name()),
        })
        .collect()
}

fn float_rows(json: &Json, key: &str, context: &str) -> Vec<Vec<f64>> {
    array(json, key, context)
        .iter()
        .map(|entry| {
            entry
                .as_array()
                .unwrap_or_else(|| panic!("{context}: {key} row is not an array"))
                .iter()
                .map(|value| match value {
                    Json::Number(number) => number
                        .as_f64()
                        .unwrap_or_else(|| panic!("{context}: {key} entry is not a float")),
                    other => panic!("{context}: {key} entry is {}", other.type_name()),
                })
                .collect()
        })
        .collect()
}

fn uint_rows(json: &Json, key: &str, context: &str) -> Vec<Vec<usize>> {
    array(json, key, context)
        .iter()
        .map(|entry| {
            entry
                .as_array()
                .unwrap_or_else(|| panic!("{context}: {key} row is not an array"))
                .iter()
                .map(|value| {
                    value
                        .as_u64()
                        .unwrap_or_else(|| panic!("{context}: {key} entry is not an integer"))
                        as usize
                })
                .collect()
        })
        .collect()
}

fn uint_row(json: &Json, context: &str) -> Vec<usize> {
    json.as_array()
        .unwrap_or_else(|| panic!("{context}: expected an array of integers"))
        .iter()
        .map(|value| {
            value
                .as_u64()
                .unwrap_or_else(|| panic!("{context}: entry is not an integer"))
                as usize
        })
        .collect()
}

fn usize_array(json: &Json, key: &str, context: &str) -> Vec<usize> {
    uint_row(object(json, key, context), context)
}

type PinnedLayer = Vec<Vec<(usize, f32)>>;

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

/// Minimal pinning recorder: replaces the routing plan of every layer with
/// upstream's, records nothing.
struct Pinning<'a, B> {
    inner: &'a mut B,
    pinned: Vec<PinnedLayer>,
}

impl<B> Pinning<'_, B> {
    fn pin(&mut self, pass: &Json, tokens: usize, top_k: usize) {
        let mut layers = Vec::new();
        for (layer, reference) in array(pass, "layers", "pin").iter().enumerate() {
            let context = format!("pin layer {layer}");
            let routing = object(reference, "routing", &context);
            let ids = uint_rows(routing, "expert_ids", &context);
            let weights = float_rows(routing, "weights", &context);
            let rows: Vec<Vec<(usize, f32)>> = ids
                .into_iter()
                .zip(weights)
                .map(|(id_row, weight_row)| {
                    let mut row: Vec<(usize, f32)> = id_row
                        .into_iter()
                        .zip(weight_row)
                        .map(|(expert, weight)| (expert, weight as f32))
                        .collect();
                    row.sort_by_key(|(expert, _)| *expert);
                    row
                })
                .collect();
            assert_eq!(rows.len(), tokens, "{context}: token count");
            assert!(
                rows.iter().all(|row| row.len() == top_k),
                "{context}: top-k"
            );
            layers.push(rows);
        }
        self.pinned = layers;
    }
}

impl<B: CloverGraphBackend> CloverGraphBackend for Pinning<'_, B> {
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
        self.inner
            .forward_full_attention(layer, input, valid, prefix_valid, positions, preview)
    }
    fn router_logits(
        &mut self,
        layer: usize,
        input: &CloverActivation,
    ) -> Result<Vec<f32>, String> {
        self.inner.router_logits(layer, input)
    }
    fn forward_moe(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        routing: &CloverRoutingPlan,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        let pinned = self
            .pinned
            .get(layer)
            .map(|rows| pinned_plan(rows))
            .unwrap_or_else(|| routing.clone());
        self.inner
            .forward_moe(layer, input, &pinned, valid, preview)
    }
    fn final_norm(&mut self, input: &CloverActivation) -> Result<CloverActivation, String> {
        self.inner.final_norm(input)
    }
    fn lm_head(&mut self, input: &CloverActivation) -> Result<Vec<f32>, String> {
        self.inner.lm_head(input)
    }
    fn reset_session(&mut self) -> Result<(), String> {
        self.inner.reset_session()
    }
}

#[test]
#[ignore = "requires the authentic pinned Clover checkpoint (set CLAYMORE_M11_CHECKPOINT)"]
fn preview_logit_ranking_forensics_on_the_pinned_checkpoint() {
    let root = env::var_os("CLAYMORE_M11_CHECKPOINT")
        .map(PathBuf::from)
        .expect("CLAYMORE_M11_CHECKPOINT must point at the release dir");
    let fixture = Json::parse(FIXTURE_JSON.as_bytes()).expect("fixture must parse");
    let prompt = usize_array(&fixture, "prompt_token_ids", "fixture");
    let prompt32: Vec<u32> = prompt.iter().map(|&id| id as u32).collect();
    let tokens = prompt.len();
    let positions: Vec<usize> = (0..tokens).collect();
    let valid = vec![true; tokens];

    let config = CloverConfig::from_json(PINNED_CONFIG_JSON).unwrap();
    config.validate_pinned().unwrap();
    let inventory = CloverCheckpointInventory::inspect_pinned(&root, &config)
        .expect("pinned inventory inspection failed");
    inventory.validate_pinned_tensor_schema().unwrap();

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
    let options = CloverCpuBackendOptions {
        expert_budgets: budgets,
        eviction: claymore_memory::EvictionPolicy::Lru,
        cancellation: Some(CancellationToken::new()),
        attention_dtype: CloverAttentionDtype::F32,
    };
    let mut backend = CloverCpuBackend::new(&config, inventory, options).unwrap();
    let graph = CloverGraph::new_pinned(config.clone()).unwrap();
    let preview = object(&fixture, "preview", "fixture");
    let mut recorder = Pinning {
        inner: &mut backend,
        pinned: Vec::new(),
    };
    recorder.pin(preview, tokens, config.num_experts_per_tok);
    let output = graph
        .forward_preview(&mut recorder, &prompt32, &valid, &[], &positions)
        .unwrap();
    let logits = output.logits.expect("preview emits logits");
    let vocab = config.vocab_size;

    for (row, reference) in array(preview, "logits", "preview").iter().enumerate() {
        let context = format!("preview logits row {row}");
        let row_logits = &logits[row * vocab..(row + 1) * vocab];
        let upstream_ids = usize_array(reference, "ids", &context);
        let upstream_values = floats(reference, "values", &context);

        let claymore_absmax = row_logits
            .iter()
            .fold(0f32, |acc, value| acc.max(value.abs())) as f64;
        let claymore_sum_squares: f64 = row_logits.iter().fold(0f64, |acc, value| {
            acc + f64::from(*value) * f64::from(*value)
        });
        println!(
            "diag,{context},aggregate,vocab_absmax={:.6e},fixture_absmax={:.6e},vocab_sum_squares={:.6e},fixture_sum_squares={:.6e}",
            claymore_absmax,
            number(reference, "absmax", &context),
            claymore_sum_squares,
            number(reference, "sum_squares", &context),
        );

        // Ranking under the comparator currently used by A3.4: unstable sort
        // over (id, value) with `total_cmp`, no tie rule.
        let mut unstable: Vec<(usize, f32)> = row_logits.iter().copied().enumerate().collect();
        unstable.sort_unstable_by(|left, right| right.1.total_cmp(&left.1));
        // Ranking under the upstream rule: torch.argsort(descending=True,
        // stable=True) — descending value, ties by ascending index.
        let mut stable: Vec<(usize, f32)> = row_logits.iter().copied().enumerate().collect();
        stable.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });

        let overlap = |order: &[(usize, f32)]| {
            let top10: Vec<usize> = order.iter().take(10).map(|(id, _)| *id).collect();
            upstream_ids.iter().filter(|id| top10.contains(id)).count()
        };
        println!(
            "diag,{context},overlap,unstable={}/10,stable={}/10,unstable_top1={},stable_top1={}",
            overlap(&unstable),
            overlap(&stable),
            unstable[0].0,
            stable[0].0,
        );
        // The invariant that still holds under the current numeric contract:
        // under the canonical (upstream-faithful) ranking rule the top-1
        // equals upstream's argmax on every preview row.
        assert_eq!(
            stable[0].0,
            number(reference, "argmax", &context) as usize,
            "{context}: canonical top-1 diverges from upstream argmax",
        );
        println!(
            "diag,{context},unstable_top14: {}",
            unstable
                .iter()
                .take(14)
                .map(|(id, value)| format!("{id}/{value}/0x{:08x}", value.to_bits()))
                .collect::<Vec<String>>()
                .join(" ")
        );
        println!(
            "diag,{context},stable_top14: {}",
            stable
                .iter()
                .take(14)
                .map(|(id, value)| format!("{id}/{value}/0x{:08x}", value.to_bits()))
                .collect::<Vec<String>>()
                .join(" ")
        );
        println!(
            "diag,{context},upstream_top10: {}",
            upstream_ids
                .iter()
                .zip(&upstream_values)
                .map(|(id, value)| format!(
                    "{id}/{value}/claymore={}/0x{:08x}",
                    row_logits[*id],
                    row_logits[*id].to_bits()
                ))
                .collect::<Vec<String>>()
                .join(" ")
        );

        // Tie clusters of the exact FP32 value at ranks 8..=14 (1-based) of
        // the upstream-faithful order: how many vocab ids share each boundary
        // value across the whole row.
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for value in row_logits {
            *counts.entry(value.to_bits()).or_insert(0) += 1;
        }
        let clusters: Vec<String> = (7..14)
            .map(|rank| {
                let (id, value) = stable[rank];
                format!(
                    "rank{}/id{}/value{}/bits0x{:08x}/tied_ids={}",
                    rank + 1,
                    id,
                    value,
                    value.to_bits(),
                    counts[&value.to_bits()]
                )
            })
            .collect();
        println!("diag,{context},boundary_ties: {}", clusters.join(" "));
    }
}
