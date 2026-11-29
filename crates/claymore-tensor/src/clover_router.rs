//! Tensor-level CPU reference for Clover's natural MoE routing.
//!
//! This module is the dispatch-registered home of the Clover router
//! semantics. `claymore-model-clover/src/moe.rs` depends on this crate (it
//! consumes `stable_descending_order` and `Bf16`), so the direction of
//! dependencies prevents the registered reference from calling
//! `CloverMoeRouter::route_batched` directly. The formulas below are the
//! same formula, point by point:
//!
//! * softmax scope: per-token softmax over the full expert dimension, FP32,
//!   max-shifted exponential then division by the sum (used only for the
//!   coreset mass, exactly like the model reference);
//! * selection: canonical `stable_descending_order` over the score row with
//!   the coreset mask folded in as `f32::NEG_INFINITY`, truncated to `top_k`
//!   (never `aten::topk`, which is unstable inside tie groups — that is the
//!   M10 `RouterTopK` kind and stays separate);
//! * renormalization: a single division of each selected shifted exponential
//!   by the bounded selected sum (`exp(score - max)` numerators), with
//!   coreset-masked experts contributing exactly 0.0;
//! * bounds: a token whose best selected score is not finite, or whose
//!   selected sum is not a positive finite value, is a typed
//!   `EmptyRouterRoute`, mirroring `CloverMoeError::EmptyTokenRoute`;
//! * tie-breaking: descending score, ties by ascending expert id, identical
//!   to the pinned `torch.argsort(descending=True, stable=True)` rule;
//! * coreset mask: per-batch mass from the top-k probabilities of *valid*
//!   tokens only, normalized, cumulative selection while the running mass
//!   stays below `top_p` (first expert always selected); invalid tokens are
//!   deliberately not masked in the routing row itself, matching
//!   `route_batched`;
//! * dtype: logits and weights are FP32 tensors; the upstream BF16 router
//!   projection result is widened bit-exactly before this operation, and the
//!   only cross-dtype step stays the explicit `Widen` kind.
//!
//! Bit-identity against `CloverMoeRouter::route_batched` (expert ids and
//! FP32 weights, exact bit patterns) is proven by
//! `crates/claymore-model-clover/tests/m11_5_wp0_router_parity.rs`.

use claymore_device::{DType, Device};

use crate::ops::{read_numeric, write_numeric, OpError};
use crate::Tensor;

/// Clover's per-token softmax over the full expert row, FP32, max-shifted
/// exponentials divided by their sum. Identical transcription to the private
/// `softmax` in `claymore-model-clover/src/moe.rs`.
fn softmax(logits: &[f32]) -> Vec<f32> {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values: Vec<f32> = logits
        .iter()
        .map(|value| (*value - maximum).exp())
        .collect();
    let sum: f32 = values.iter().sum();
    for value in &mut values {
        *value /= sum;
    }
    values
}

/// Block coreset for one batch, transcribed point by point from
/// `select_block_coreset` in `claymore-model-clover/src/moe.rs`.
fn select_block_coreset(
    probabilities: &[Vec<f32>],
    logits: &[f32],
    valid: &[bool],
    token_range: std::ops::Range<usize>,
    expert_count: usize,
    top_k: usize,
    top_p: f32,
) -> Result<Vec<usize>, OpError> {
    let mut totals = vec![0.0f32; expert_count];
    for token in token_range {
        if !valid[token] {
            continue;
        }
        let row = &logits[token * expert_count..(token + 1) * expert_count];
        let ids = crate::ops::stable_descending_order(row);
        for &expert in ids.iter().take(top_k) {
            totals[expert] += probabilities[token][expert];
        }
    }

    let total_mass: f32 = totals.iter().sum();
    if !total_mass.is_finite() {
        return Err(OpError::InvalidCoresetMass);
    }
    // With no valid tokens the source's clamped zero-mass coreset is
    // immaterial: invalid tokens are deliberately not masked.
    if total_mass <= 0.0 {
        return Ok(Vec::new());
    }
    for value in &mut totals {
        *value /= total_mass;
    }

    let order = crate::ops::stable_descending_order(&totals);
    let mut selected = Vec::new();
    let mut cumulative = 0.0f32;
    for expert in order {
        if cumulative < top_p || selected.is_empty() {
            selected.push(expert);
            cumulative += totals[expert];
        } else {
            break;
        }
    }
    Ok(selected)
}

/// Clover natural routing through the tensor contract.
///
/// `logits` is a contiguous FP32 `[batch_size * tokens_per_batch, experts]`
/// row; `valid` is the matching FP32 `[batch_size * tokens_per_batch]` flag
/// row where a non-zero value marks a valid token. The returned tensor is
/// FP32 `[tokens, 2 * top_k]`: columns `[0, top_k)` hold the normalized
/// route weights in selection order, columns `[top_k, 2 * top_k)` hold the
/// expert ids encoded as exact F32 integers.
#[allow(clippy::too_many_arguments)]
pub fn router_top_k_clover(
    device: &dyn Device,
    logits: &Tensor,
    valid: &Tensor,
    batch_size: usize,
    tokens_per_batch: usize,
    top_k: usize,
    coreset_enabled: bool,
    coreset_top_p: f32,
    preview: bool,
) -> Result<Tensor, OpError> {
    if batch_size == 0 || tokens_per_batch == 0 {
        return Err(OpError::ShapeMismatch);
    }
    let shape = logits.layout().shape();
    if shape.len() != 2 {
        return Err(OpError::ShapeMismatch);
    }
    let (token_count, experts) = (shape[0], shape[1]);
    let expected_tokens = batch_size
        .checked_mul(tokens_per_batch)
        .ok_or(OpError::ShapeMismatch)?;
    if token_count != expected_tokens {
        return Err(OpError::ShapeMismatch);
    }
    if top_k == 0 || top_k > experts {
        return Err(OpError::InvalidTopK(top_k, experts));
    }
    if !coreset_top_p.is_finite() || coreset_top_p <= 0.0 || coreset_top_p > 1.0 {
        return Err(OpError::InvalidCoresetTopP);
    }
    let logits_numeric = read_numeric(device, logits)?;
    if logits_numeric.dtype() != DType::F32 {
        return Err(OpError::UnsupportedDType);
    }
    let valid_numeric = read_numeric(device, valid)?;
    if valid_numeric.dtype() != DType::F32 {
        return Err(OpError::IndexDTypeMismatch);
    }
    if valid_numeric.to_f32().len() != token_count {
        return Err(OpError::ScaleMismatch);
    }
    let logits = logits_numeric.to_f32();
    let valid: Vec<bool> = valid_numeric
        .to_f32()
        .iter()
        .map(|flag| *flag != 0.0)
        .collect();

    for token in 0..token_count {
        for expert in 0..experts {
            if !logits[token * experts + expert].is_finite() {
                return Err(OpError::InvalidRouterLogit { token, expert });
            }
        }
    }

    let probabilities = (0..token_count)
        .map(|token| softmax(&logits[token * experts..(token + 1) * experts]))
        .collect::<Vec<_>>();

    let coreset = if preview && coreset_enabled {
        let mut batch_coresets = Vec::with_capacity(batch_size);
        for batch in 0..batch_size {
            batch_coresets.push(select_block_coreset(
                &probabilities,
                &logits,
                &valid,
                batch * tokens_per_batch..(batch + 1) * tokens_per_batch,
                experts,
                top_k,
                coreset_top_p,
            )?);
        }
        Some(batch_coresets)
    } else {
        None
    };

    let allowed = coreset.as_ref().map(|sets| {
        sets.iter()
            .map(|ids| {
                let mut mask = vec![false; experts];
                for &id in ids {
                    mask[id] = true;
                }
                mask
            })
            .collect::<Vec<_>>()
    });

    let mut out = vec![0.0f32; token_count * 2 * top_k];
    for token in 0..token_count {
        let row = &logits[token * experts..(token + 1) * experts];
        let batch_mask = allowed
            .as_ref()
            .map(|masks| &masks[token / tokens_per_batch]);
        let mut scores: Vec<f32> = row.to_vec();
        if valid[token] {
            if let Some(mask) = batch_mask {
                for (expert, &allowed) in mask.iter().enumerate() {
                    if !allowed {
                        scores[expert] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let mut candidates = crate::ops::stable_descending_order(&scores);
        candidates.truncate(top_k);

        let maximum = candidates
            .iter()
            .map(|&expert| scores[expert])
            .fold(f32::NEG_INFINITY, f32::max);
        if !maximum.is_finite() {
            return Err(OpError::EmptyRouterRoute { token });
        }
        let mut denominator = 0.0f32;
        for &expert in &candidates {
            let score = if scores[expert] == f32::NEG_INFINITY {
                0.0
            } else {
                (scores[expert] - maximum).exp()
            };
            denominator += score;
        }
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(OpError::EmptyRouterRoute { token });
        }
        for (slot, &expert) in candidates.iter().enumerate() {
            // Recompute the numerator exactly as the model reference does
            // while building the weight vector: the value order and the
            // single division by the bounded selected sum are identical.
            let value = if scores[expert] == f32::NEG_INFINITY {
                0.0
            } else {
                (scores[expert] - maximum).exp()
            };
            out[token * 2 * top_k + slot] = value / denominator;
            out[token * 2 * top_k + top_k + slot] = expert as f32;
        }
    }
    write_numeric(device, &out, vec![token_count, 2 * top_k], DType::F32)
}
