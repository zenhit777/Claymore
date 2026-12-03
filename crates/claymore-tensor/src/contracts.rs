//! Explicit operation contracts and deterministic backend dispatch.
//!
//! Every M8 operation is described before it is executed: dtype, layout,
//! shape rules, aliasing/mutability, and the backend capabilities required to
//! run it. Dispatch never casts, broadcasts, silently falls back to the CPU or
//! copies host memory to the device. A rejected operation is always explained
//! by a typed reason.

use std::fmt;

use claymore_core::MemoryTier;
use claymore_device::{CpuDevice, DType, Device, DeviceKind};

use crate::clover_gdn::{GdnDimensions, GdnOutputDType};
use crate::ops::{self, OpError};
use crate::{Bf16, Tensor};

/// The complete set of tensor operations covered by the Claymore contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    Add,
    MatMul,
    SoftmaxLastDim,
    RmsNorm,
    /// Dense projection without bias: `[tokens, in] x [out, in] -> [tokens, out]`.
    Linear,
    /// Rotary embedding applied to `[tokens, heads, head_dim]`.
    RotaryEmbed,
    /// Grouped-query multi-head attention.
    Attention,
    /// Logit soft-capping: `cap * tanh(x / cap)`.
    SoftCap,
    /// Explicit broadcast multiplication by a factor tensor.
    Scale,
    /// Explicit multiplication by an FP32 scalar. The factor is a scalar, not
    /// a tensor: the product is evaluated in FP32 and rounded once to the
    /// input dtype, exactly like the upstream's `tensor * python_float`.
    ScaleScalar,
    /// Bit-exact BF16 widening to F32 (the only cross-dtype operation in the
    /// contract, declared explicitly so no implicit cast path exists).
    Widen,
    /// Router selection: stable softmax, top-k, weight normalization and
    /// per-expert scaling, emitted as `[tokens, 2 * top_k]` F32.
    RouterTopK,
    /// MoE gated activation: `gelu_pytorch_tanh(gate) * up`.
    GeluMulUp,
    /// Row gather by F32-encoded integer indices.
    GatherRows,
    /// Weighted row scatter-add into a pre-zeroed output.
    ScatterAdd,
    /// Embedding gather by F32-encoded token ids with explicit scale.
    EmbedGather,
    /// Per-row zeroing by F32 flags.
    RowMask,
    /// Explicit `(x * scale) - bias` over the last dimension.
    ScaleBias,
    /// Clover GDN gate derivation: FP32 decay `-exp(A_log) * softplus(a +
    /// dt_bias)` and `sigmoid(b)` rounded to an explicit activation dtype.
    GdnGates,
    /// Clover causal depthwise convolution with SiLU and an explicit conv
    /// state transition (invalid tokens do not advance history).
    CausalConvSilu,
    /// Clover bidirectional block-preview convolution over the clean causal
    /// history.
    BlockConvSilu,
    /// Clover recurrent delta-rule commit over an FP32 state.
    RecurrentCommit,
    /// Clover read-only bidirectional block preview over a clean FP32 state.
    BlockPreview,
    /// Clover GDN RMSNorm with a SiLU output gate (FP32 until the single
    /// final output rounding).
    RmsNormSiluGate,
    /// Clover SwiGLU intermediate activation `silu(gate) * up`, rounded once
    /// at output (distinct from the Gemma `gelu_mul_up` rounding points).
    SiluMulUp,
    /// Clover natural routing: stable softmax, block coreset, canonical
    /// stable-descending top-k over the score row and a single renormalizing
    /// division. Distinct from [`OpKind::RouterTopK`]: that kind selects with
    /// ATen's unstable `topk` over FP32 probabilities and multiplies a
    /// per-expert scale; Clover ranks the raw FP32 logits with the canonical
    /// stable order (ties by ascending id), masks by coreset, and never
    /// applies a per-expert scale.
    RouterTopKClover,
}

impl OpKind {
    pub const ALL: [OpKind; 26] = [
        OpKind::Add,
        OpKind::MatMul,
        OpKind::SoftmaxLastDim,
        OpKind::RmsNorm,
        OpKind::Linear,
        OpKind::RotaryEmbed,
        OpKind::Attention,
        OpKind::SoftCap,
        OpKind::Scale,
        OpKind::ScaleScalar,
        OpKind::Widen,
        OpKind::RouterTopK,
        OpKind::GeluMulUp,
        OpKind::GatherRows,
        OpKind::ScatterAdd,
        OpKind::EmbedGather,
        OpKind::RowMask,
        OpKind::ScaleBias,
        OpKind::GdnGates,
        OpKind::CausalConvSilu,
        OpKind::BlockConvSilu,
        OpKind::RecurrentCommit,
        OpKind::BlockPreview,
        OpKind::RmsNormSiluGate,
        OpKind::SiluMulUp,
        OpKind::RouterTopKClover,
    ];

    pub fn name(self) -> &'static str {
        match self {
            OpKind::Add => "add",
            OpKind::MatMul => "matmul",
            OpKind::SoftmaxLastDim => "softmax_last_dim",
            OpKind::RmsNorm => "rms_norm",
            OpKind::Linear => "linear",
            OpKind::RotaryEmbed => "rotary_embed",
            OpKind::Attention => "attention",
            OpKind::SoftCap => "soft_cap",
            OpKind::Scale => "scale",
            OpKind::ScaleScalar => "scale_scalar",
            OpKind::Widen => "widen",
            OpKind::RouterTopK => "router_top_k",
            OpKind::GeluMulUp => "gelu_mul_up",
            OpKind::GatherRows => "gather_rows",
            OpKind::ScatterAdd => "scatter_add",
            OpKind::EmbedGather => "embed_gather",
            OpKind::RowMask => "row_mask",
            OpKind::ScaleBias => "scale_bias",
            OpKind::GdnGates => "gdn_gates",
            OpKind::CausalConvSilu => "causal_conv_silu",
            OpKind::BlockConvSilu => "block_conv_silu",
            OpKind::RecurrentCommit => "recurrent_commit",
            OpKind::BlockPreview => "block_preview",
            OpKind::RmsNormSiluGate => "rms_norm_silu_gate",
            OpKind::SiluMulUp => "silu_mul_up",
            OpKind::RouterTopKClover => "router_top_k_clover",
        }
    }
}

impl fmt::Display for OpKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Layout forms accepted by an operation. Strided inputs are never silently
/// materialized into a contiguous temporary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutRequirement {
    Contiguous,
}

impl fmt::Display for LayoutRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutRequirement::Contiguous => formatter.write_str("contiguous"),
        }
    }
}

/// M8 aliasing rule: inputs are read-only and the result is always a freshly
/// allocated tensor. There is no in-place or output-aliasing path yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasRule {
    ReadOnlyInputsFreshOutput,
}

/// A backend declares what it can actually execute. Capabilities are facts
/// supplied by the backend implementation, not assumptions made by dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpSupport {
    pub kind: OpKind,
    pub dtype: DType,
    pub input_tier: MemoryTier,
    pub output_tier: MemoryTier,
    pub layout: LayoutRequirement,
    pub alias_rule: AliasRule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub name: &'static str,
    pub device_kind: DeviceKind,
    pub supported_ops: &'static [OpSupport],
}

impl BackendCapabilities {
    /// Returns the exact matching support entry, never a compatible-looking
    /// substitute such as BF16 for F32 or strided for contiguous.
    pub fn support_for(
        &self,
        kind: OpKind,
        dtype: DType,
        input_tier: MemoryTier,
        output_tier: MemoryTier,
        layout: LayoutRequirement,
        alias_rule: AliasRule,
    ) -> Option<&'static OpSupport> {
        self.supported_ops.iter().find(|support| {
            support.kind == kind
                && support.dtype == dtype
                && support.input_tier == input_tier
                && support.output_tier == output_tier
                && support.layout == layout
                && support.alias_rule == alias_rule
        })
    }
}

/// A fully described operation. Tensors are borrowed: execution never mutates
/// an input and never takes ownership away from the caller.
#[derive(Debug)]
pub enum TensorOp<'a> {
    Add {
        lhs: &'a Tensor,
        rhs: &'a Tensor,
    },
    MatMul {
        lhs: &'a Tensor,
        rhs: &'a Tensor,
    },
    SoftmaxLastDim {
        input: &'a Tensor,
    },
    RmsNorm {
        input: &'a Tensor,
        scale: &'a Tensor,
        epsilon: f32,
    },
    Linear {
        input: &'a Tensor,
        weight: &'a Tensor,
    },
    RotaryEmbed {
        input: &'a Tensor,
        cos: &'a Tensor,
        sin: &'a Tensor,
    },
    Attention {
        query: &'a Tensor,
        key: &'a Tensor,
        value: &'a Tensor,
        mask: Option<&'a Tensor>,
        scale: f32,
    },
    SoftCap {
        input: &'a Tensor,
        cap: f32,
    },
    Scale {
        input: &'a Tensor,
        factor: &'a Tensor,
    },
    ScaleScalar {
        input: &'a Tensor,
        factor: f32,
    },
    Widen {
        input: &'a Tensor,
    },
    RouterTopK {
        scores: &'a Tensor,
        per_expert_scale: &'a Tensor,
        top_k: usize,
    },
    GeluMulUp {
        gate: &'a Tensor,
        up: &'a Tensor,
    },
    GatherRows {
        input: &'a Tensor,
        indices: &'a Tensor,
    },
    ScatterAdd {
        source: &'a Tensor,
        weights: &'a Tensor,
        rows: &'a Tensor,
        out_rows: usize,
    },
    EmbedGather {
        ids: &'a Tensor,
        table: &'a Tensor,
        scale: f32,
    },
    RowMask {
        input: &'a Tensor,
        flags: &'a Tensor,
    },
    ScaleBias {
        input: &'a Tensor,
        scale: &'a Tensor,
        bias: &'a Tensor,
    },
    /// Clover GDN gate derivation. `a` and `b` are F32 `[tokens,
    /// value_heads]`; `a_log` and `dt_bias` are F32 `[value_heads]`. The
    /// output dtype of the activation values is an explicit parameter;
    /// the decay always stays FP32.
    GdnGates {
        a: &'a Tensor,
        b: &'a Tensor,
        a_log: &'a Tensor,
        dt_bias: &'a Tensor,
        output_dtype: GdnOutputDType,
    },
    /// Clover causal depthwise conv + SiLU. `input` is F32 `[tokens,
    /// channels]`, `weights` F32 `[channels, kernel_width]`, `valid` F32
    /// `[tokens]` flags (non-zero marks a valid token). The conv state
    /// history is F32 `[channels, kernel_width - 1]`; the zero-length state
    /// of `kernel_width == 1` is carried as the contract's degenerate
    /// one-element rank-1 tensor `[1]`, whose value is never read.
    CausalConvSilu {
        input: &'a Tensor,
        history: &'a Tensor,
        weights: &'a Tensor,
        kernel_width: usize,
        valid: &'a Tensor,
        output_dtype: GdnOutputDType,
    },
    /// Clover bidirectional block-preview convolution. Same slots as
    /// [`TensorOp::CausalConvSilu`] plus F32 `[channels, kernel_width - 1]`
    /// right-context weights; the clean history is read-only.
    BlockConvSilu {
        input: &'a Tensor,
        clean_history: &'a Tensor,
        causal_weights: &'a Tensor,
        right_weights: &'a Tensor,
        kernel_width: usize,
        valid: &'a Tensor,
        output_dtype: GdnOutputDType,
    },
    /// Clover recurrent delta-rule commit. `q`/`k` are F32 `[tokens,
    /// key_heads, key_dim]`, `v` F32 `[tokens, value_heads, value_dim]`,
    /// `g`/`beta` F32 `[tokens, value_heads]`, `state` the FP32
    /// `[value_heads, value_dim, key_dim]` input state (never mutated; the
    /// committed state is returned as the trailing output region), `valid`
    /// F32 `[tokens]` flags.
    RecurrentCommit {
        dims: GdnDimensions,
        q: &'a Tensor,
        k: &'a Tensor,
        v: &'a Tensor,
        g: &'a Tensor,
        beta: &'a Tensor,
        valid: &'a Tensor,
        output_dtype: GdnOutputDType,
        state: &'a Tensor,
    },
    /// Clover read-only bidirectional block preview. Same tensor slots as
    /// [`TensorOp::RecurrentCommit`] minus `beta`, with the clean state in
    /// place of the mutable state and three F32 `[value_heads]` calibration
    /// vectors.
    BlockPreview {
        dims: GdnDimensions,
        q: &'a Tensor,
        k: &'a Tensor,
        v: &'a Tensor,
        g: &'a Tensor,
        valid: &'a Tensor,
        clean_state: &'a Tensor,
        scale: f32,
        output_dtype: GdnOutputDType,
        logit_scale: &'a Tensor,
        history_bias: &'a Tensor,
        history_c: &'a Tensor,
    },
    /// Clover GDN RMSNorm with SiLU output gate, mirroring
    /// [`TensorOp::RmsNorm`] plus a gate of the input shape.
    RmsNormSiluGate {
        input: &'a Tensor,
        scale: &'a Tensor,
        gate: &'a Tensor,
        epsilon: f32,
    },
    /// Clover SwiGLU intermediate: `silu(gate) * up`, both F32 or both BF16,
    /// rank-2 `[tokens, intermediate]`.
    SiluMulUp {
        gate: &'a Tensor,
        up: &'a Tensor,
    },
    /// Clover natural routing. `logits` is F32 `[batch_size *
    /// tokens_per_batch, experts]`, `valid` the matching F32 `[tokens]`
    /// flags. The coreset parameters and the preview/commit mode are
    /// explicit: no defaulting and no hidden per-expert scale.
    RouterTopKClover {
        logits: &'a Tensor,
        valid: &'a Tensor,
        batch_size: usize,
        tokens_per_batch: usize,
        top_k: usize,
        coreset_enabled: bool,
        coreset_top_p: f32,
        preview: bool,
    },
}

impl<'a> TensorOp<'a> {
    pub fn kind(&self) -> OpKind {
        match self {
            TensorOp::Add { .. } => OpKind::Add,
            TensorOp::MatMul { .. } => OpKind::MatMul,
            TensorOp::SoftmaxLastDim { .. } => OpKind::SoftmaxLastDim,
            TensorOp::RmsNorm { .. } => OpKind::RmsNorm,
            TensorOp::Linear { .. } => OpKind::Linear,
            TensorOp::RotaryEmbed { .. } => OpKind::RotaryEmbed,
            TensorOp::Attention { .. } => OpKind::Attention,
            TensorOp::SoftCap { .. } => OpKind::SoftCap,
            TensorOp::Scale { .. } => OpKind::Scale,
            TensorOp::ScaleScalar { .. } => OpKind::ScaleScalar,
            TensorOp::Widen { .. } => OpKind::Widen,
            TensorOp::RouterTopK { .. } => OpKind::RouterTopK,
            TensorOp::GeluMulUp { .. } => OpKind::GeluMulUp,
            TensorOp::GatherRows { .. } => OpKind::GatherRows,
            TensorOp::ScatterAdd { .. } => OpKind::ScatterAdd,
            TensorOp::EmbedGather { .. } => OpKind::EmbedGather,
            TensorOp::RowMask { .. } => OpKind::RowMask,
            TensorOp::ScaleBias { .. } => OpKind::ScaleBias,
            TensorOp::GdnGates { .. } => OpKind::GdnGates,
            TensorOp::CausalConvSilu { .. } => OpKind::CausalConvSilu,
            TensorOp::BlockConvSilu { .. } => OpKind::BlockConvSilu,
            TensorOp::RecurrentCommit { .. } => OpKind::RecurrentCommit,
            TensorOp::BlockPreview { .. } => OpKind::BlockPreview,
            TensorOp::RmsNormSiluGate { .. } => OpKind::RmsNormSiluGate,
            TensorOp::SiluMulUp { .. } => OpKind::SiluMulUp,
            TensorOp::RouterTopKClover { .. } => OpKind::RouterTopKClover,
        }
    }

    pub fn inputs(&self) -> Vec<&'a Tensor> {
        match self {
            TensorOp::Add { lhs, rhs } | TensorOp::MatMul { lhs, rhs } => vec![lhs, rhs],
            TensorOp::SoftmaxLastDim { input } => vec![input],
            TensorOp::RmsNorm { input, scale, .. } => vec![input, scale],
            TensorOp::Linear { input, weight } => vec![input, weight],
            TensorOp::RotaryEmbed { input, cos, sin } => vec![input, cos, sin],
            TensorOp::Attention {
                query,
                key,
                value,
                mask,
                ..
            } => {
                let mut inputs: Vec<&'a Tensor> = vec![query, key, value];
                if let Some(mask) = *mask {
                    inputs.push(mask);
                }
                inputs
            }
            TensorOp::SoftCap { input, .. } => vec![input],
            TensorOp::Scale { input, factor } => vec![input, factor],
            TensorOp::ScaleScalar { input, .. } => vec![input],
            TensorOp::Widen { input } => vec![input],
            TensorOp::RouterTopK {
                scores,
                per_expert_scale,
                ..
            } => vec![scores, per_expert_scale],
            TensorOp::GeluMulUp { gate, up } => vec![gate, up],
            TensorOp::GatherRows { input, indices } => vec![input, indices],
            TensorOp::ScatterAdd {
                source,
                weights,
                rows,
                ..
            } => vec![source, weights, rows],
            TensorOp::EmbedGather { ids, table, .. } => vec![ids, table],
            TensorOp::RowMask { input, flags } => vec![input, flags],
            TensorOp::ScaleBias { input, scale, bias } => vec![input, scale, bias],
            TensorOp::GdnGates {
                a,
                b,
                a_log,
                dt_bias,
                ..
            } => vec![a, b, a_log, dt_bias],
            TensorOp::CausalConvSilu {
                input,
                history,
                weights,
                valid,
                ..
            } => vec![input, history, weights, valid],
            TensorOp::BlockConvSilu {
                input,
                clean_history,
                causal_weights,
                right_weights,
                valid,
                ..
            } => vec![input, clean_history, causal_weights, right_weights, valid],
            TensorOp::RecurrentCommit {
                q,
                k,
                v,
                g,
                beta,
                valid,
                state,
                ..
            } => vec![q, k, v, g, beta, valid, state],
            TensorOp::BlockPreview {
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                logit_scale,
                history_bias,
                history_c,
                ..
            } => vec![
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                logit_scale,
                history_bias,
                history_c,
            ],
            TensorOp::RmsNormSiluGate {
                input, scale, gate, ..
            } => vec![input, scale, gate],
            TensorOp::SiluMulUp { gate, up } => vec![gate, up],
            TensorOp::RouterTopKClover { logits, valid, .. } => vec![logits, valid],
        }
    }

    pub fn output_shape(&self) -> Vec<usize> {
        match self {
            TensorOp::Add { lhs, .. } => lhs.layout().shape().to_vec(),
            TensorOp::MatMul { lhs, rhs } => {
                vec![lhs.layout().shape()[0], rhs.layout().shape()[1]]
            }
            TensorOp::SoftmaxLastDim { input } => input.layout().shape().to_vec(),
            TensorOp::RmsNorm { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Linear { input, weight } => {
                vec![input.layout().shape()[0], weight.layout().shape()[0]]
            }
            TensorOp::RotaryEmbed { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Attention { query, .. } => query.layout().shape().to_vec(),
            TensorOp::SoftCap { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Scale { input, .. } => input.layout().shape().to_vec(),
            TensorOp::ScaleScalar { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Widen { input } => input.layout().shape().to_vec(),
            TensorOp::RouterTopK { scores, top_k, .. } => {
                vec![scores.layout().shape()[0], 2 * top_k]
            }
            TensorOp::GeluMulUp { gate, .. } => gate.layout().shape().to_vec(),
            TensorOp::GatherRows { input, indices } => {
                vec![indices.layout().numel(), input.layout().shape()[1]]
            }
            TensorOp::ScatterAdd {
                source, out_rows, ..
            } => vec![*out_rows, source.layout().shape()[1]],
            TensorOp::EmbedGather { ids, table, .. } => {
                vec![ids.layout().numel(), table.layout().shape()[1]]
            }
            TensorOp::RowMask { input, .. } => input.layout().shape().to_vec(),
            TensorOp::ScaleBias { input, .. } => input.layout().shape().to_vec(),
            TensorOp::GdnGates { a, .. } => {
                let shape = a.layout().shape();
                vec![shape[0], 2 * shape[1]]
            }
            TensorOp::CausalConvSilu {
                input,
                kernel_width,
                ..
            } => {
                let shape = input.layout().shape();
                let (tokens, channels) = (shape[0], shape[1]);
                vec![tokens * channels + channels * (kernel_width - 1)]
            }
            TensorOp::BlockConvSilu { input, .. } => input.layout().shape().to_vec(),
            TensorOp::RecurrentCommit { dims, valid, .. } => {
                let tokens = valid.layout().shape()[0];
                vec![
                    tokens * dims.value_heads * dims.value_dim
                        + dims.value_heads * dims.value_dim * dims.key_dim,
                ]
            }
            TensorOp::BlockPreview { dims, valid, .. } => {
                let tokens = valid.layout().shape()[0];
                vec![tokens, dims.value_heads, dims.value_dim]
            }
            TensorOp::RmsNormSiluGate { input, .. } => input.layout().shape().to_vec(),
            TensorOp::SiluMulUp { gate, .. } => gate.layout().shape().to_vec(),
            TensorOp::RouterTopKClover { logits, top_k, .. } => {
                vec![logits.layout().shape()[0], 2 * top_k]
            }
        }
    }

    pub fn alias_rule(&self) -> AliasRule {
        AliasRule::ReadOnlyInputsFreshOutput
    }

    /// Validate shape, dtype, layout, epsilon and device consistency before
    /// any backend is considered. This is the single source of truth for the
    /// CPU reference and CUDA execution paths.
    pub fn validate(&self) -> Result<ValidatedOp, OpError> {
        let inputs = self.inputs();
        // Input slots that carry F32-encoded integer indices, weights or flags.
        // These are explicitly typed so no implicit cast path exists.
        let index_slots: &[usize] = match self {
            TensorOp::GatherRows { .. } => &[1],
            TensorOp::ScatterAdd { .. } => &[1, 2],
            TensorOp::EmbedGather { .. } => &[0],
            TensorOp::RowMask { .. } => &[1],
            TensorOp::RouterTopK { .. } => &[0, 1],
            // Clover's CUDA router consumes FP32 logits and FP32 validity
            // flags; the latter is an explicitly typed scalar/index slot.
            TensorOp::RouterTopKClover { .. } => &[1],
            TensorOp::Attention { mask, .. } => {
                if mask.is_some() {
                    &[3]
                } else {
                    &[]
                }
            }
            _ => &[],
        };
        let primary = match self {
            TensorOp::EmbedGather { .. } => 1,
            _ => 0,
        };
        let dtype = inputs[primary].layout().dtype();
        // FP16 (and every other metadata-only dtype) is explicitly refused:
        // no CPU reference, kernel or conversion path exists for it.
        if !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(OpError::UnsupportedDType);
        }
        for (slot, input) in inputs.iter().enumerate() {
            if index_slots.contains(&slot) {
                if input.layout().dtype() != DType::F32 {
                    return Err(OpError::IndexDTypeMismatch);
                }
            } else if input.layout().dtype() != dtype {
                return Err(OpError::MixedDType);
            }
            if !input.layout().is_contiguous() {
                return Err(OpError::NonContiguous);
            }
            if input.storage().device_instance_id()
                != inputs[primary].storage().device_instance_id()
            {
                return Err(OpError::MixedDevices);
            }
        }
        match self {
            TensorOp::Add { lhs, rhs } => {
                if lhs.layout().shape() != rhs.layout().shape() {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::MatMul { lhs, rhs } => {
                let left = lhs.layout().shape();
                let right = rhs.layout().shape();
                if left.len() != 2 || right.len() != 2 || left[1] != right[0] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::SoftmaxLastDim { input } => {
                if input.layout().shape().is_empty() {
                    return Err(OpError::InvalidRank);
                }
            }
            TensorOp::RmsNorm {
                input,
                scale,
                epsilon,
            } => {
                if input.layout().shape().is_empty() {
                    return Err(OpError::InvalidRank);
                }
                let width = input.layout().shape().last().copied().unwrap_or(0);
                if scale.layout().shape() != [width] {
                    return Err(OpError::ScaleMismatch);
                }
                if !epsilon.is_finite() || *epsilon < 0.0 {
                    return Err(OpError::InvalidEpsilon);
                }
            }
            TensorOp::Linear { input, weight } => {
                let input_shape = input.layout().shape();
                let weight_shape = weight.layout().shape();
                if input_shape.len() != 2 || weight_shape.len() != 2 {
                    return Err(OpError::ShapeMismatch);
                }
                if input_shape[1] != weight_shape[1] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RotaryEmbed { input, cos, sin } => {
                let shape = input.layout().shape();
                if shape.len() != 3 || shape[2] % 2 != 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if cos.layout().shape() != [shape[0], shape[2]]
                    || sin.layout().shape() != [shape[0], shape[2]]
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::Attention {
                query,
                key,
                value,
                mask,
                scale,
            } => {
                let query_shape = query.layout().shape();
                let key_shape = key.layout().shape();
                let value_shape = value.layout().shape();
                if query_shape.len() != 3 || key_shape.len() != 3 || value_shape.len() != 3 {
                    return Err(OpError::ShapeMismatch);
                }
                if key_shape != value_shape || key_shape[2] != query_shape[2] {
                    return Err(OpError::ShapeMismatch);
                }
                if query_shape[1] == 0 || key_shape[1] == 0 || query_shape[1] % key_shape[1] != 0 {
                    return Err(OpError::InvalidHeadConfiguration(format!(
                        "heads {} must be a non-zero multiple of kv_heads {}",
                        query_shape[1], key_shape[1]
                    )));
                }
                if !scale.is_finite() || *scale == 0.0 {
                    return Err(OpError::InvalidAttentionScale);
                }
                if let Some(mask) = *mask {
                    if mask.layout().shape() != [query_shape[0], key_shape[0]] {
                        return Err(OpError::ShapeMismatch);
                    }
                }
            }
            TensorOp::SoftCap { input, cap } => {
                let _ = input;
                if !cap.is_finite() || *cap <= 0.0 {
                    return Err(OpError::InvalidSoftCap);
                }
            }
            TensorOp::Scale { input, factor } => {
                let shape = input.layout().shape();
                if shape.is_empty() {
                    return Err(OpError::InvalidRank);
                }
                let width = shape[shape.len() - 1];
                let factor_shape = factor.layout().shape();
                if factor_shape != [1] && factor_shape != [width] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::ScaleScalar { factor, .. } => {
                if !factor.is_finite() {
                    return Err(OpError::InvalidScaleFactor);
                }
            }
            TensorOp::Widen { input } => {
                // The contract pins the only cross-dtype operation: BF16 in, F32 out.
                if input.layout().dtype() != DType::BF16 {
                    return Err(OpError::UnsupportedDType);
                }
            }
            TensorOp::RouterTopK {
                scores,
                per_expert_scale,
                top_k,
            } => {
                let shape = scores.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if *top_k == 0 || *top_k > shape[1] {
                    return Err(OpError::InvalidTopK(*top_k, shape[1]));
                }
                if per_expert_scale.layout().shape() != [shape[1]] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::GeluMulUp { gate, up } => {
                if gate.layout().shape() != up.layout().shape() || gate.layout().shape().len() != 2
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::GatherRows { input, indices } => {
                let shape = input.layout().shape();
                if shape.len() != 2 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if indices.layout().shape().len() != 1 {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::ScatterAdd {
                source,
                weights,
                rows,
                out_rows,
            } => {
                let shape = source.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if *out_rows == 0 {
                    return Err(OpError::InvalidOutputRows);
                }
                if weights.layout().shape() != [shape[0]] || rows.layout().shape() != [shape[0]] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::EmbedGather { ids, table, scale } => {
                if ids.layout().shape().len() != 1 || ids.layout().numel() == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                let shape = table.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if !scale.is_finite() {
                    return Err(OpError::InvalidEmbedScale);
                }
            }
            TensorOp::RowMask { input, flags } => {
                let shape = input.layout().shape();
                if shape.len() != 2 {
                    return Err(OpError::ShapeMismatch);
                }
                if flags.layout().shape() != [shape[0]] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::ScaleBias { input, scale, bias } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                if input.layout().shape().len() != 2 {
                    return Err(OpError::ShapeMismatch);
                }
                if scale.layout().shape() != [width] || bias.layout().shape() != [width] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::GdnGates {
                a,
                b,
                a_log,
                dt_bias,
                ..
            } => {
                let shape = a.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if b.layout().shape() != shape
                    || a_log.layout().shape() != [shape[1]]
                    || dt_bias.layout().shape() != [shape[1]]
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::CausalConvSilu {
                input,
                history,
                weights,
                kernel_width,
                valid,
                ..
            } => {
                Self::validate_conv_shapes(input, *kernel_width, history, valid)?;
                if weights.layout().shape() != [input.layout().shape()[1], *kernel_width] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::BlockConvSilu {
                input,
                clean_history,
                causal_weights,
                right_weights,
                kernel_width,
                valid,
                ..
            } => {
                Self::validate_conv_shapes(input, *kernel_width, clean_history, valid)?;
                let channels = input.layout().shape()[1];
                if causal_weights.layout().shape() != [channels, *kernel_width] {
                    return Err(OpError::ShapeMismatch);
                }
                let right_shape = if *kernel_width == 1 {
                    vec![1]
                } else {
                    vec![channels, *kernel_width - 1]
                };
                if right_weights.layout().shape() != right_shape {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RecurrentCommit {
                dims,
                q,
                k,
                v,
                g,
                beta,
                valid,
                state,
                ..
            } => {
                Self::validate_gdn_dims(*dims)?;
                let tokens = Self::validate_gdn_qkv(dims, q, k, v, g, valid)?;
                if beta.layout().shape() != [tokens, dims.value_heads] {
                    return Err(OpError::ShapeMismatch);
                }
                if state.layout().shape() != [dims.value_heads, dims.value_dim, dims.key_dim] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::BlockPreview {
                dims,
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                scale,
                logit_scale,
                history_bias,
                history_c,
                ..
            } => {
                Self::validate_gdn_dims(*dims)?;
                if !scale.is_finite() || *scale <= 0.0 {
                    return Err(OpError::InvalidGdnScale);
                }
                Self::validate_gdn_qkv(dims, q, k, v, g, valid)?;
                if clean_state.layout().shape() != [dims.value_heads, dims.value_dim, dims.key_dim]
                    || logit_scale.layout().shape() != [dims.value_heads]
                    || history_bias.layout().shape() != [dims.value_heads]
                    || history_c.layout().shape() != [dims.value_heads]
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RmsNormSiluGate {
                input,
                scale,
                gate,
                epsilon,
            } => {
                if input.layout().shape().is_empty() {
                    return Err(OpError::InvalidRank);
                }
                let width = input.layout().shape().last().copied().unwrap_or(0);
                if scale.layout().shape() != [width] {
                    return Err(OpError::ScaleMismatch);
                }
                if gate.layout().shape() != input.layout().shape() {
                    return Err(OpError::ShapeMismatch);
                }
                if !epsilon.is_finite() || *epsilon < 0.0 {
                    return Err(OpError::InvalidEpsilon);
                }
            }
            TensorOp::SiluMulUp { gate, up } => {
                if gate.layout().shape() != up.layout().shape() || gate.layout().shape().len() != 2
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RouterTopKClover {
                logits,
                valid,
                batch_size,
                tokens_per_batch,
                top_k,
                coreset_top_p,
                ..
            } => {
                // The only Clover router kernel is an FP32 kernel. Reject
                // BF16 here rather than letting dispatch reinterpret its
                // two-byte elements as four-byte floats.
                if logits.layout().dtype() != DType::F32 {
                    return Err(OpError::UnsupportedDType);
                }
                let Some(expected_tokens) = batch_size.checked_mul(*tokens_per_batch) else {
                    return Err(OpError::ShapeMismatch);
                };
                if *batch_size == 0 || *tokens_per_batch == 0 || expected_tokens == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                let shape = logits.layout().shape();
                if shape.len() != 2 || shape[0] != expected_tokens || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if *top_k == 0 || *top_k > shape[1] {
                    return Err(OpError::InvalidTopK(*top_k, shape[1]));
                }
                if valid.layout().shape() != [expected_tokens] {
                    return Err(OpError::ScaleMismatch);
                }
                if !coreset_top_p.is_finite() || *coreset_top_p <= 0.0 || *coreset_top_p > 1.0 {
                    return Err(OpError::InvalidCoresetTopP);
                }
            }
        }
        let output_dtype = match self {
            TensorOp::Widen { .. } => DType::F32,
            // The GDN references consume exact-widened FP32 and emit FP32
            // regions (BF16 activations are rounded to their BF16 value but
            // represented in FP32, exactly as the pinned PyTorch path
            // materializes and immediately widens them; the recurrent state
            // is always FP32). The Clover router consumes FP32 logits.
//! Explicit operation contracts and deterministic backend dispatch.
//!
//! Every M8 operation is described before it is executed: dtype, layout,
//! shape rules, aliasing/mutability, and the backend capabilities required to
//! run it. Dispatch never casts, broadcasts, silently falls back to the CPU or
//! copies host memory to the device. A rejected operation is always explained
//! by a typed reason.

use std::fmt;

use claymore_core::MemoryTier;
use claymore_device::{CpuDevice, DType, Device, DeviceKind};

use crate::clover_gdn::{GdnDimensions, GdnOutputDType};
use crate::ops::{self, OpError};
use crate::{Bf16, Tensor};

/// The complete set of tensor operations covered by the Claymore contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    Add,
    MatMul,
    SoftmaxLastDim,
    RmsNorm,
    /// Dense projection without bias: `[tokens, in] x [out, in] -> [tokens, out]`.
    Linear,
    /// Rotary embedding applied to `[tokens, heads, head_dim]`.
    RotaryEmbed,
    /// Grouped-query multi-head attention.
    Attention,
    /// Logit soft-capping: `cap * tanh(x / cap)`.
    SoftCap,
    /// Explicit broadcast multiplication by a factor tensor.
    Scale,
    /// Explicit multiplication by an FP32 scalar. The factor is a scalar, not
    /// a tensor: the product is evaluated in FP32 and rounded once to the
    /// input dtype, exactly like the upstream's `tensor * python_float`.
    ScaleScalar,
    /// Bit-exact BF16 widening to F32 (the only cross-dtype operation in the
    /// contract, declared explicitly so no implicit cast path exists).
    Widen,
    /// Router selection: stable softmax, top-k, weight normalization and
    /// per-expert scaling, emitted as `[tokens, 2 * top_k]` F32.
    RouterTopK,
    /// MoE gated activation: `gelu_pytorch_tanh(gate) * up`.
    GeluMulUp,
    /// Row gather by F32-encoded integer indices.
    GatherRows,
    /// Weighted row scatter-add into a pre-zeroed output.
    ScatterAdd,
    /// Embedding gather by F32-encoded token ids with explicit scale.
    EmbedGather,
    /// Per-row zeroing by F32 flags.
    RowMask,
    /// Explicit `(x * scale) - bias` over the last dimension.
    ScaleBias,
    /// Clover GDN gate derivation: FP32 decay `-exp(A_log) * softplus(a +
    /// dt_bias)` and `sigmoid(b)` rounded to an explicit activation dtype.
    GdnGates,
    /// Clover causal depthwise convolution with SiLU and an explicit conv
    /// state transition (invalid tokens do not advance history).
    CausalConvSilu,
    /// Clover bidirectional block-preview convolution over the clean causal
    /// history.
    BlockConvSilu,
    /// Clover recurrent delta-rule commit over an FP32 state.
    RecurrentCommit,
    /// Clover read-only bidirectional block preview over a clean FP32 state.
    BlockPreview,
    /// Clover GDN RMSNorm with a SiLU output gate (FP32 until the single
    /// final output rounding).
    RmsNormSiluGate,
    /// Clover SwiGLU intermediate activation `silu(gate) * up`, rounded once
    /// at output (distinct from the Gemma `gelu_mul_up` rounding points).
    SiluMulUp,
    /// Clover natural routing: stable softmax, block coreset, canonical
    /// stable-descending top-k over the score row and a single renormalizing
    /// division. Distinct from [`OpKind::RouterTopK`]: that kind selects with
    /// ATen's unstable `topk` over FP32 probabilities and multiplies a
    /// per-expert scale; Clover ranks the raw FP32 logits with the canonical
    /// stable order (ties by ascending id), masks by coreset, and never
    /// applies a per-expert scale.
    RouterTopKClover,
}

impl OpKind {
    pub const ALL: [OpKind; 26] = [
        OpKind::Add,
        OpKind::MatMul,
        OpKind::SoftmaxLastDim,
        OpKind::RmsNorm,
        OpKind::Linear,
        OpKind::RotaryEmbed,
        OpKind::Attention,
        OpKind::SoftCap,
        OpKind::Scale,
        OpKind::ScaleScalar,
        OpKind::Widen,
        OpKind::RouterTopK,
        OpKind::GeluMulUp,
        OpKind::GatherRows,
        OpKind::ScatterAdd,
        OpKind::EmbedGather,
        OpKind::RowMask,
        OpKind::ScaleBias,
        OpKind::GdnGates,
        OpKind::CausalConvSilu,
        OpKind::BlockConvSilu,
        OpKind::RecurrentCommit,
        OpKind::BlockPreview,
        OpKind::RmsNormSiluGate,
        OpKind::SiluMulUp,
        OpKind::RouterTopKClover,
    ];

    pub fn name(self) -> &'static str {
        match self {
            OpKind::Add => "add",
            OpKind::MatMul => "matmul",
            OpKind::SoftmaxLastDim => "softmax_last_dim",
            OpKind::RmsNorm => "rms_norm",
            OpKind::Linear => "linear",
            OpKind::RotaryEmbed => "rotary_embed",
            OpKind::Attention => "attention",
            OpKind::SoftCap => "soft_cap",
            OpKind::Scale => "scale",
            OpKind::ScaleScalar => "scale_scalar",
            OpKind::Widen => "widen",
            OpKind::RouterTopK => "router_top_k",
            OpKind::GeluMulUp => "gelu_mul_up",
            OpKind::GatherRows => "gather_rows",
            OpKind::ScatterAdd => "scatter_add",
            OpKind::EmbedGather => "embed_gather",
            OpKind::RowMask => "row_mask",
            OpKind::ScaleBias => "scale_bias",
            OpKind::GdnGates => "gdn_gates",
            OpKind::CausalConvSilu => "causal_conv_silu",
            OpKind::BlockConvSilu => "block_conv_silu",
            OpKind::RecurrentCommit => "recurrent_commit",
            OpKind::BlockPreview => "block_preview",
            OpKind::RmsNormSiluGate => "rms_norm_silu_gate",
            OpKind::SiluMulUp => "silu_mul_up",
            OpKind::RouterTopKClover => "router_top_k_clover",
        }
    }
}

impl fmt::Display for OpKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Layout forms accepted by an operation. Strided inputs are never silently
/// materialized into a contiguous temporary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutRequirement {
    Contiguous,
}

impl fmt::Display for LayoutRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutRequirement::Contiguous => formatter.write_str("contiguous"),
        }
    }
}

/// M8 aliasing rule: inputs are read-only and the result is always a freshly
/// allocated tensor. There is no in-place or output-aliasing path yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasRule {
    ReadOnlyInputsFreshOutput,
}

/// A backend declares what it can actually execute. Capabilities are facts
/// supplied by the backend implementation, not assumptions made by dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpSupport {
    pub kind: OpKind,
    pub dtype: DType,
    pub input_tier: MemoryTier,
    pub output_tier: MemoryTier,
    pub layout: LayoutRequirement,
    pub alias_rule: AliasRule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub name: &'static str,
    pub device_kind: DeviceKind,
    pub supported_ops: &'static [OpSupport],
}

impl BackendCapabilities {
    /// Returns the exact matching support entry, never a compatible-looking
    /// substitute such as BF16 for F32 or strided for contiguous.
    pub fn support_for(
        &self,
        kind: OpKind,
        dtype: DType,
        input_tier: MemoryTier,
        output_tier: MemoryTier,
        layout: LayoutRequirement,
        alias_rule: AliasRule,
    ) -> Option<&'static OpSupport> {
        self.supported_ops.iter().find(|support| {
            support.kind == kind
                && support.dtype == dtype
                && support.input_tier == input_tier
                && support.output_tier == output_tier
                && support.layout == layout
                && support.alias_rule == alias_rule
        })
    }
}

/// A fully described operation. Tensors are borrowed: execution never mutates
/// an input and never takes ownership away from the caller.
#[derive(Debug)]
pub enum TensorOp<'a> {
    Add {
        lhs: &'a Tensor,
        rhs: &'a Tensor,
    },
    MatMul {
        lhs: &'a Tensor,
        rhs: &'a Tensor,
    },
    SoftmaxLastDim {
        input: &'a Tensor,
    },
    RmsNorm {
        input: &'a Tensor,
        scale: &'a Tensor,
        epsilon: f32,
    },
    Linear {
        input: &'a Tensor,
        weight: &'a Tensor,
    },
    RotaryEmbed {
        input: &'a Tensor,
        cos: &'a Tensor,
        sin: &'a Tensor,
    },
    Attention {
        query: &'a Tensor,
        key: &'a Tensor,
        value: &'a Tensor,
        mask: Option<&'a Tensor>,
        scale: f32,
    },
    SoftCap {
        input: &'a Tensor,
        cap: f32,
    },
    Scale {
        input: &'a Tensor,
        factor: &'a Tensor,
    },
    ScaleScalar {
        input: &'a Tensor,
        factor: f32,
    },
    Widen {
        input: &'a Tensor,
    },
    RouterTopK {
        scores: &'a Tensor,
        per_expert_scale: &'a Tensor,
        top_k: usize,
    },
    GeluMulUp {
        gate: &'a Tensor,
        up: &'a Tensor,
    },
    GatherRows {
        input: &'a Tensor,
        indices: &'a Tensor,
    },
    ScatterAdd {
        source: &'a Tensor,
        weights: &'a Tensor,
        rows: &'a Tensor,
        out_rows: usize,
    },
    EmbedGather {
        ids: &'a Tensor,
        table: &'a Tensor,
        scale: f32,
    },
    RowMask {
        input: &'a Tensor,
        flags: &'a Tensor,
    },
    ScaleBias {
        input: &'a Tensor,
        scale: &'a Tensor,
        bias: &'a Tensor,
    },
    /// Clover GDN gate derivation. `a` and `b` are F32 `[tokens,
    /// value_heads]`; `a_log` and `dt_bias` are F32 `[value_heads]`. The
    /// output dtype of the activation values is an explicit parameter;
    /// the decay always stays FP32.
    GdnGates {
        a: &'a Tensor,
        b: &'a Tensor,
        a_log: &'a Tensor,
        dt_bias: &'a Tensor,
        output_dtype: GdnOutputDType,
    },
    /// Clover causal depthwise conv + SiLU. `input` is F32 `[tokens,
    /// channels]`, `weights` F32 `[channels, kernel_width]`, `valid` F32
    /// `[tokens]` flags (non-zero marks a valid token). The conv state
    /// history is F32 `[channels, kernel_width - 1]`; the zero-length state
    /// of `kernel_width == 1` is carried as the contract's degenerate
    /// one-element rank-1 tensor `[1]`, whose value is never read.
    CausalConvSilu {
        input: &'a Tensor,
        history: &'a Tensor,
        weights: &'a Tensor,
        kernel_width: usize,
        valid: &'a Tensor,
        output_dtype: GdnOutputDType,
    },
    /// Clover bidirectional block-preview convolution. Same slots as
    /// [`TensorOp::CausalConvSilu`] plus F32 `[channels, kernel_width - 1]`
    /// right-context weights; the clean history is read-only.
    BlockConvSilu {
        input: &'a Tensor,
        clean_history: &'a Tensor,
        causal_weights: &'a Tensor,
        right_weights: &'a Tensor,
        kernel_width: usize,
        valid: &'a Tensor,
        output_dtype: GdnOutputDType,
    },
    /// Clover recurrent delta-rule commit. `q`/`k` are F32 `[tokens,
    /// key_heads, key_dim]`, `v` F32 `[tokens, value_heads, value_dim]`,
    /// `g`/`beta` F32 `[tokens, value_heads]`, `state` the FP32
    /// `[value_heads, value_dim, key_dim]` input state (never mutated; the
    /// committed state is returned as the trailing output region), `valid`
    /// F32 `[tokens]` flags.
    RecurrentCommit {
        dims: GdnDimensions,
        q: &'a Tensor,
        k: &'a Tensor,
        v: &'a Tensor,
        g: &'a Tensor,
        beta: &'a Tensor,
        valid: &'a Tensor,
        output_dtype: GdnOutputDType,
        state: &'a Tensor,
    },
    /// Clover read-only bidirectional block preview. Same tensor slots as
    /// [`TensorOp::RecurrentCommit`] minus `beta`, with the clean state in
    /// place of the mutable state and three F32 `[value_heads]` calibration
    /// vectors.
    BlockPreview {
        dims: GdnDimensions,
        q: &'a Tensor,
        k: &'a Tensor,
        v: &'a Tensor,
        g: &'a Tensor,
        valid: &'a Tensor,
        clean_state: &'a Tensor,
        scale: f32,
        output_dtype: GdnOutputDType,
        logit_scale: &'a Tensor,
        history_bias: &'a Tensor,
        history_c: &'a Tensor,
    },
    /// Clover GDN RMSNorm with SiLU output gate, mirroring
    /// [`TensorOp::RmsNorm`] plus a gate of the input shape.
    RmsNormSiluGate {
        input: &'a Tensor,
        scale: &'a Tensor,
        gate: &'a Tensor,
        epsilon: f32,
    },
    /// Clover SwiGLU intermediate: `silu(gate) * up`, both F32 or both BF16,
    /// rank-2 `[tokens, intermediate]`.
    SiluMulUp {
        gate: &'a Tensor,
        up: &'a Tensor,
    },
    /// Clover natural routing. `logits` is F32 `[batch_size *
    /// tokens_per_batch, experts]`, `valid` the matching F32 `[tokens]`
    /// flags. The coreset parameters and the preview/commit mode are
    /// explicit: no defaulting and no hidden per-expert scale.
    RouterTopKClover {
        logits: &'a Tensor,
        valid: &'a Tensor,
        batch_size: usize,
        tokens_per_batch: usize,
        top_k: usize,
        coreset_enabled: bool,
        coreset_top_p: f32,
        preview: bool,
    },
}

impl<'a> TensorOp<'a> {
    pub fn kind(&self) -> OpKind {
        match self {
            TensorOp::Add { .. } => OpKind::Add,
            TensorOp::MatMul { .. } => OpKind::MatMul,
            TensorOp::SoftmaxLastDim { .. } => OpKind::SoftmaxLastDim,
            TensorOp::RmsNorm { .. } => OpKind::RmsNorm,
            TensorOp::Linear { .. } => OpKind::Linear,
            TensorOp::RotaryEmbed { .. } => OpKind::RotaryEmbed,
            TensorOp::Attention { .. } => OpKind::Attention,
            TensorOp::SoftCap { .. } => OpKind::SoftCap,
            TensorOp::Scale { .. } => OpKind::Scale,
            TensorOp::ScaleScalar { .. } => OpKind::ScaleScalar,
            TensorOp::Widen { .. } => OpKind::Widen,
            TensorOp::RouterTopK { .. } => OpKind::RouterTopK,
            TensorOp::GeluMulUp { .. } => OpKind::GeluMulUp,
            TensorOp::GatherRows { .. } => OpKind::GatherRows,
            TensorOp::ScatterAdd { .. } => OpKind::ScatterAdd,
            TensorOp::EmbedGather { .. } => OpKind::EmbedGather,
            TensorOp::RowMask { .. } => OpKind::RowMask,
            TensorOp::ScaleBias { .. } => OpKind::ScaleBias,
            TensorOp::GdnGates { .. } => OpKind::GdnGates,
            TensorOp::CausalConvSilu { .. } => OpKind::CausalConvSilu,
            TensorOp::BlockConvSilu { .. } => OpKind::BlockConvSilu,
            TensorOp::RecurrentCommit { .. } => OpKind::RecurrentCommit,
            TensorOp::BlockPreview { .. } => OpKind::BlockPreview,
            TensorOp::RmsNormSiluGate { .. } => OpKind::RmsNormSiluGate,
            TensorOp::SiluMulUp { .. } => OpKind::SiluMulUp,
            TensorOp::RouterTopKClover { .. } => OpKind::RouterTopKClover,
        }
    }

    pub fn inputs(&self) -> Vec<&'a Tensor> {
        match self {
            TensorOp::Add { lhs, rhs } | TensorOp::MatMul { lhs, rhs } => vec![lhs, rhs],
            TensorOp::SoftmaxLastDim { input } => vec![input],
            TensorOp::RmsNorm { input, scale, .. } => vec![input, scale],
            TensorOp::Linear { input, weight } => vec![input, weight],
            TensorOp::RotaryEmbed { input, cos, sin } => vec![input, cos, sin],
            TensorOp::Attention {
                query,
                key,
                value,
                mask,
                ..
            } => {
                let mut inputs: Vec<&'a Tensor> = vec![query, key, value];
                if let Some(mask) = *mask {
                    inputs.push(mask);
                }
                inputs
            }
            TensorOp::SoftCap { input, .. } => vec![input],
            TensorOp::Scale { input, factor } => vec![input, factor],
            TensorOp::ScaleScalar { input, .. } => vec![input],
            TensorOp::Widen { input } => vec![input],
            TensorOp::RouterTopK {
                scores,
                per_expert_scale,
                ..
            } => vec![scores, per_expert_scale],
            TensorOp::GeluMulUp { gate, up } => vec![gate, up],
            TensorOp::GatherRows { input, indices } => vec![input, indices],
            TensorOp::ScatterAdd {
                source,
                weights,
                rows,
                ..
            } => vec![source, weights, rows],
            TensorOp::EmbedGather { ids, table, .. } => vec![ids, table],
            TensorOp::RowMask { input, flags } => vec![input, flags],
            TensorOp::ScaleBias { input, scale, bias } => vec![input, scale, bias],
            TensorOp::GdnGates {
                a,
                b,
                a_log,
                dt_bias,
                ..
            } => vec![a, b, a_log, dt_bias],
            TensorOp::CausalConvSilu {
                input,
                history,
                weights,
                valid,
                ..
            } => vec![input, history, weights, valid],
            TensorOp::BlockConvSilu {
                input,
                clean_history,
                causal_weights,
                right_weights,
                valid,
                ..
            } => vec![input, clean_history, causal_weights, right_weights, valid],
            TensorOp::RecurrentCommit {
                q,
                k,
                v,
                g,
                beta,
                valid,
                state,
                ..
            } => vec![q, k, v, g, beta, valid, state],
            TensorOp::BlockPreview {
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                logit_scale,
                history_bias,
                history_c,
                ..
            } => vec![
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                logit_scale,
                history_bias,
                history_c,
            ],
            TensorOp::RmsNormSiluGate {
                input, scale, gate, ..
            } => vec![input, scale, gate],
            TensorOp::SiluMulUp { gate, up } => vec![gate, up],
            TensorOp::RouterTopKClover { logits, valid, .. } => vec![logits, valid],
        }
    }

    pub fn output_shape(&self) -> Vec<usize> {
        match self {
            TensorOp::Add { lhs, .. } => lhs.layout().shape().to_vec(),
            TensorOp::MatMul { lhs, rhs } => {
                vec![lhs.layout().shape()[0], rhs.layout().shape()[1]]
            }
            TensorOp::SoftmaxLastDim { input } => input.layout().shape().to_vec(),
            TensorOp::RmsNorm { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Linear { input, weight } => {
                vec![input.layout().shape()[0], weight.layout().shape()[0]]
            }
            TensorOp::RotaryEmbed { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Attention { query, .. } => query.layout().shape().to_vec(),
            TensorOp::SoftCap { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Scale { input, .. } => input.layout().shape().to_vec(),
            TensorOp::ScaleScalar { input, .. } => input.layout().shape().to_vec(),
            TensorOp::Widen { input } => input.layout().shape().to_vec(),
            TensorOp::RouterTopK { scores, top_k, .. } => {
                vec![scores.layout().shape()[0], 2 * top_k]
            }
            TensorOp::GeluMulUp { gate, .. } => gate.layout().shape().to_vec(),
            TensorOp::GatherRows { input, indices } => {
                vec![indices.layout().numel(), input.layout().shape()[1]]
            }
            TensorOp::ScatterAdd {
                source, out_rows, ..
            } => vec![*out_rows, source.layout().shape()[1]],
            TensorOp::EmbedGather { ids, table, .. } => {
                vec![ids.layout().numel(), table.layout().shape()[1]]
            }
            TensorOp::RowMask { input, .. } => input.layout().shape().to_vec(),
            TensorOp::ScaleBias { input, .. } => input.layout().shape().to_vec(),
            TensorOp::GdnGates { a, .. } => {
                let shape = a.layout().shape();
                vec![shape[0], 2 * shape[1]]
            }
            TensorOp::CausalConvSilu {
                input,
                kernel_width,
                ..
            } => {
                let shape = input.layout().shape();
                let (tokens, channels) = (shape[0], shape[1]);
                vec![tokens * channels + channels * (kernel_width - 1)]
            }
            TensorOp::BlockConvSilu { input, .. } => input.layout().shape().to_vec(),
            TensorOp::RecurrentCommit { dims, valid, .. } => {
                let tokens = valid.layout().shape()[0];
                vec![
                    tokens * dims.value_heads * dims.value_dim
                        + dims.value_heads * dims.value_dim * dims.key_dim,
                ]
            }
            TensorOp::BlockPreview { dims, valid, .. } => {
                let tokens = valid.layout().shape()[0];
                vec![tokens, dims.value_heads, dims.value_dim]
            }
            TensorOp::RmsNormSiluGate { input, .. } => input.layout().shape().to_vec(),
            TensorOp::SiluMulUp { gate, .. } => gate.layout().shape().to_vec(),
            TensorOp::RouterTopKClover { logits, top_k, .. } => {
                vec![logits.layout().shape()[0], 2 * top_k]
            }
        }
    }

    pub fn alias_rule(&self) -> AliasRule {
        AliasRule::ReadOnlyInputsFreshOutput
    }

    /// Validate shape, dtype, layout, epsilon and device consistency before
    /// any backend is considered. This is the single source of truth for the
    /// CPU reference and CUDA execution paths.
    pub fn validate(&self) -> Result<ValidatedOp, OpError> {
        let inputs = self.inputs();
        // Input slots that carry F32-encoded integer indices, weights or flags.
        // These are explicitly typed so no implicit cast path exists.
        let index_slots: &[usize] = match self {
            TensorOp::GatherRows { .. } => &[1],
            TensorOp::ScatterAdd { .. } => &[1, 2],
            TensorOp::EmbedGather { .. } => &[0],
            TensorOp::RowMask { .. } => &[1],
            TensorOp::RouterTopK { .. } => &[0, 1],
            // Clover's CUDA router consumes FP32 logits and FP32 validity
            // flags; the latter is an explicitly typed scalar/index slot.
            TensorOp::RouterTopKClover { .. } => &[1],
            TensorOp::Attention { mask, .. } => {
                if mask.is_some() {
                    &[3]
                } else {
                    &[]
                }
            }
            _ => &[],
        };
        let primary = match self {
            TensorOp::EmbedGather { .. } => 1,
            _ => 0,
        };
        let dtype = inputs[primary].layout().dtype();
        // FP16 (and every other metadata-only dtype) is explicitly refused:
        // no CPU reference, kernel or conversion path exists for it.
        if !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(OpError::UnsupportedDType);
        }
        for (slot, input) in inputs.iter().enumerate() {
            if index_slots.contains(&slot) {
                if input.layout().dtype() != DType::F32 {
                    return Err(OpError::IndexDTypeMismatch);
                }
            } else if input.layout().dtype() != dtype {
                return Err(OpError::MixedDType);
            }
            if !input.layout().is_contiguous() {
                return Err(OpError::NonContiguous);
            }
            if input.storage().device_instance_id()
                != inputs[primary].storage().device_instance_id()
            {
                return Err(OpError::MixedDevices);
            }
        }
        match self {
            TensorOp::Add { lhs, rhs } => {
                if lhs.layout().shape() != rhs.layout().shape() {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::MatMul { lhs, rhs } => {
                let left = lhs.layout().shape();
                let right = rhs.layout().shape();
                if left.len() != 2 || right.len() != 2 || left[1] != right[0] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::SoftmaxLastDim { input } => {
                if input.layout().shape().is_empty() {
                    return Err(OpError::InvalidRank);
                }
            }
            TensorOp::RmsNorm {
                input,
                scale,
                epsilon,
            } => {
                if input.layout().shape().is_empty() {
                    return Err(OpError::InvalidRank);
                }
                let width = input.layout().shape().last().copied().unwrap_or(0);
                if scale.layout().shape() != [width] {
                    return Err(OpError::ScaleMismatch);
                }
                if !epsilon.is_finite() || *epsilon < 0.0 {
                    return Err(OpError::InvalidEpsilon);
                }
            }
            TensorOp::Linear { input, weight } => {
                let input_shape = input.layout().shape();
                let weight_shape = weight.layout().shape();
                if input_shape.len() != 2 || weight_shape.len() != 2 {
                    return Err(OpError::ShapeMismatch);
                }
                if input_shape[1] != weight_shape[1] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RotaryEmbed { input, cos, sin } => {
                let shape = input.layout().shape();
                if shape.len() != 3 || shape[2] % 2 != 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if cos.layout().shape() != [shape[0], shape[2]]
                    || sin.layout().shape() != [shape[0], shape[2]]
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::Attention {
                query,
                key,
                value,
                mask,
                scale,
            } => {
                let query_shape = query.layout().shape();
                let key_shape = key.layout().shape();
                let value_shape = value.layout().shape();
                if query_shape.len() != 3 || key_shape.len() != 3 || value_shape.len() != 3 {
                    return Err(OpError::ShapeMismatch);
                }
                if key_shape != value_shape || key_shape[2] != query_shape[2] {
                    return Err(OpError::ShapeMismatch);
                }
                if query_shape[1] == 0 || key_shape[1] == 0 || query_shape[1] % key_shape[1] != 0 {
                    return Err(OpError::InvalidHeadConfiguration(format!(
                        "heads {} must be a non-zero multiple of kv_heads {}",
                        query_shape[1], key_shape[1]
                    )));
                }
                if !scale.is_finite() || *scale == 0.0 {
                    return Err(OpError::InvalidAttentionScale);
                }
                if let Some(mask) = *mask {
                    if mask.layout().shape() != [query_shape[0], key_shape[0]] {
                        return Err(OpError::ShapeMismatch);
                    }
                }
            }
            TensorOp::SoftCap { input, cap } => {
                let _ = input;
                if !cap.is_finite() || *cap <= 0.0 {
                    return Err(OpError::InvalidSoftCap);
                }
            }
            TensorOp::Scale { input, factor } => {
                let shape = input.layout().shape();
                if shape.is_empty() {
                    return Err(OpError::InvalidRank);
                }
                let width = shape[shape.len() - 1];
                let factor_shape = factor.layout().shape();
                if factor_shape != [1] && factor_shape != [width] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::ScaleScalar { factor, .. } => {
                if !factor.is_finite() {
                    return Err(OpError::InvalidScaleFactor);
                }
            }
            TensorOp::Widen { input } => {
                // The contract pins the only cross-dtype operation: BF16 in, F32 out.
                if input.layout().dtype() != DType::BF16 {
                    return Err(OpError::UnsupportedDType);
                }
            }
            TensorOp::RouterTopK {
                scores,
                per_expert_scale,
                top_k,
            } => {
                let shape = scores.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if *top_k == 0 || *top_k > shape[1] {
                    return Err(OpError::InvalidTopK(*top_k, shape[1]));
                }
                if per_expert_scale.layout().shape() != [shape[1]] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::GeluMulUp { gate, up } => {
                if gate.layout().shape() != up.layout().shape() || gate.layout().shape().len() != 2
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::GatherRows { input, indices } => {
                let shape = input.layout().shape();
                if shape.len() != 2 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if indices.layout().shape().len() != 1 {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::ScatterAdd {
                source,
                weights,
                rows,
                out_rows,
            } => {
                let shape = source.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if *out_rows == 0 {
                    return Err(OpError::InvalidOutputRows);
                }
                if weights.layout().shape() != [shape[0]] || rows.layout().shape() != [shape[0]] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::EmbedGather { ids, table, scale } => {
                if ids.layout().shape().len() != 1 || ids.layout().numel() == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                let shape = table.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if !scale.is_finite() {
                    return Err(OpError::InvalidEmbedScale);
                }
            }
            TensorOp::RowMask { input, flags } => {
                let shape = input.layout().shape();
                if shape.len() != 2 {
                    return Err(OpError::ShapeMismatch);
                }
                if flags.layout().shape() != [shape[0]] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::ScaleBias { input, scale, bias } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                if input.layout().shape().len() != 2 {
                    return Err(OpError::ShapeMismatch);
                }
                if scale.layout().shape() != [width] || bias.layout().shape() != [width] {
                    return Err(OpError::ScaleMismatch);
                }
            }
            TensorOp::GdnGates {
                a,
                b,
                a_log,
                dt_bias,
                ..
            } => {
                let shape = a.layout().shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if b.layout().shape() != shape
                    || a_log.layout().shape() != [shape[1]]
                    || dt_bias.layout().shape() != [shape[1]]
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::CausalConvSilu {
                input,
                history,
                weights,
                kernel_width,
                valid,
                ..
            } => {
                Self::validate_conv_shapes(input, *kernel_width, history, valid)?;
                if weights.layout().shape() != [input.layout().shape()[1], *kernel_width] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::BlockConvSilu {
                input,
                clean_history,
                causal_weights,
                right_weights,
                kernel_width,
                valid,
                ..
            } => {
                Self::validate_conv_shapes(input, *kernel_width, clean_history, valid)?;
                let channels = input.layout().shape()[1];
                if causal_weights.layout().shape() != [channels, *kernel_width] {
                    return Err(OpError::ShapeMismatch);
                }
                let right_shape = if *kernel_width == 1 {
                    vec![1]
                } else {
                    vec![channels, *kernel_width - 1]
                };
                if right_weights.layout().shape() != right_shape {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RecurrentCommit {
                dims,
                q,
                k,
                v,
                g,
                beta,
                valid,
                state,
                ..
            } => {
                Self::validate_gdn_dims(*dims)?;
                let tokens = Self::validate_gdn_qkv(dims, q, k, v, g, valid)?;
                if beta.layout().shape() != [tokens, dims.value_heads] {
                    return Err(OpError::ShapeMismatch);
                }
                if state.layout().shape() != [dims.value_heads, dims.value_dim, dims.key_dim] {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::BlockPreview {
                dims,
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                scale,
                logit_scale,
                history_bias,
                history_c,
                ..
            } => {
                Self::validate_gdn_dims(*dims)?;
                if !scale.is_finite() || *scale <= 0.0 {
                    return Err(OpError::InvalidGdnScale);
                }
                Self::validate_gdn_qkv(dims, q, k, v, g, valid)?;
                if clean_state.layout().shape() != [dims.value_heads, dims.value_dim, dims.key_dim]
                    || logit_scale.layout().shape() != [dims.value_heads]
                    || history_bias.layout().shape() != [dims.value_heads]
                    || history_c.layout().shape() != [dims.value_heads]
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RmsNormSiluGate {
                input,
                scale,
                gate,
                epsilon,
            } => {
                if input.layout().shape().is_empty() {
                    return Err(OpError::InvalidRank);
                }
                let width = input.layout().shape().last().copied().unwrap_or(0);
                if scale.layout().shape() != [width] {
                    return Err(OpError::ScaleMismatch);
                }
                if gate.layout().shape() != input.layout().shape() {
                    return Err(OpError::ShapeMismatch);
                }
                if !epsilon.is_finite() || *epsilon < 0.0 {
                    return Err(OpError::InvalidEpsilon);
                }
            }
            TensorOp::SiluMulUp { gate, up } => {
                if gate.layout().shape() != up.layout().shape() || gate.layout().shape().len() != 2
                {
                    return Err(OpError::ShapeMismatch);
                }
            }
            TensorOp::RouterTopKClover {
                logits,
                valid,
                batch_size,
                tokens_per_batch,
                top_k,
                coreset_top_p,
                ..

                if *batch_size == 0 || *tokens_per_batch == 0 || expected_tokens == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                let shape = logits.layout().shape();
                if shape.len() != 2 || shape[0] != expected_tokens || shape[1] == 0 {
                    return Err(OpError::ShapeMismatch);
                }
                if *top_k == 0 || *top_k > shape[1] {
                    return Err(OpError::InvalidTopK(*top_k, shape[1]));
                }
                if valid.layout().shape() != [expected_tokens] {
                    return Err(OpError::ScaleMismatch);
                }
                if !coreset_top_p.is_finite() || *coreset_top_p <= 0.0 || *coreset_top_p > 1.0 {
                    return Err(OpError::InvalidCoresetTopP);
                }
            }
        }
        let output_dtype = match self {
            TensorOp::Widen { .. } => DType::F32,
            // The GDN references consume exact-widened FP32 and emit FP32
            // regions (BF16 activations are rounded to their BF16 value but
            // represented in FP32, exactly as the pinned PyTorch path
            // materializes and immediately widens them; the recurrent state
            // is always FP32). The Clover router consumes FP32 logits.
            TensorOp::GdnGates { .. }
            | TensorOp::CausalConvSilu { .. }
            | TensorOp::BlockConvSilu { .. }
            | TensorOp::RecurrentCommit { .. }
            | TensorOp::BlockPreview { .. }
            | TensorOp::RouterTopKClover { .. } => DType::F32,
            _ => dtype,
        };
        Ok(ValidatedOp {
            kind: self.kind(),
            dtype,
            output_dtype,
            shape: self.output_shape(),
            input_tier: inputs[primary].storage().tier(),
            output_tier: inputs[primary].storage().tier(),
            layout: LayoutRequirement::Contiguous,
            alias_rule: self.alias_rule(),
            device_instance_id: inputs[primary].storage().device_instance_id(),
        })
    }

    /// Shared shape rule for the two convolutions: rank-2 `[tokens,
    /// channels]` input, a rank-2 `[channels, kernel_width - 1]` history
    /// (the zero-length state of `kernel_width == 1`, which the layout
    /// contract cannot express as an empty dimension, is carried as the
    /// degenerate one-element rank-1 tensor `[1]` whose value is never
    /// read), and rank-1 `[tokens]` validity flags.
    fn validate_conv_shapes(
        input: &Tensor,
        kernel_width: usize,
        history: &Tensor,
        valid: &Tensor,
    ) -> Result<(), OpError> {
        let shape = input.layout().shape();
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || kernel_width == 0 {
            return Err(OpError::ShapeMismatch);
        }
        let (tokens, channels) = (shape[0], shape[1]);
        let history_shape: Vec<usize> = if kernel_width == 1 {
            vec![1]
        } else {
            vec![channels, kernel_width - 1]
        };
        if history.layout().shape() != history_shape || valid.layout().shape() != [tokens] {
            return Err(OpError::ShapeMismatch);
        }
        Ok(())
    }

    fn validate_gdn_dims(dims: GdnDimensions) -> Result<(), OpError> {
        if dims.key_heads == 0
            || dims.value_heads == 0
            || dims.key_dim == 0
            || dims.value_dim == 0
            || dims.value_heads % dims.key_heads != 0
        {
            return Err(OpError::InvalidGdnDimensions);
        }
        Ok(())
    }

    /// Shared q/k/v/gate/flag shape rule for the recurrent stages; returns
    /// the token count after checking it against every declared dimension.
    fn validate_gdn_qkv(
        dims: &GdnDimensions,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        valid: &Tensor,
    ) -> Result<usize, OpError> {
        let shape = q.layout().shape();
        if shape.len() != 3
            || shape[0] == 0
            || shape[1] != dims.key_heads
            || shape[2] != dims.key_dim
        {
            return Err(OpError::ShapeMismatch);
        }
        let tokens = shape[0];
        if k.layout().shape() != shape
            || v.layout().shape() != [tokens, dims.value_heads, dims.value_dim]
            || g.layout().shape() != [tokens, dims.value_heads]
            || valid.layout().shape() != [tokens]
        {
            return Err(OpError::ShapeMismatch);
        }
        Ok(tokens)
    }
}

/// Backend-neutral launch dimensions derived from a validated operation. It
/// contains no CUDA types and can be checked without a GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShapeSignature {
    Elementwise {
        numel: usize,
    },
    MatMul {
        m: usize,
        k: usize,
        n: usize,
    },
    LastDim {
        rows: usize,
        width: usize,
        epsilon: Option<f32>,
    },
    Linear {
        tokens: usize,
        in_features: usize,
        out_features: usize,
    },
    RotaryEmbed {
        tokens: usize,
        heads: usize,
        head_dim: usize,
    },
    Attention {
        query_tokens: usize,
        key_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        masked: bool,
    },
    SoftCap {
        numel: usize,
        cap: f32,
    },
    Scale {
        numel: usize,
        width: usize,
        factor_width: usize,
    },
    ScaleScalar {
        numel: usize,
        factor: f32,
    },
    Widen {
        numel: usize,
    },
    RouterTopK {
        rows: usize,
        width: usize,
        top_k: usize,
    },
    GeluMulUp {
        numel: usize,
    },
    GatherRows {
        out_rows: usize,
        width: usize,
    },
    ScatterAdd {
        out_rows: usize,
        pairs: usize,
        width: usize,
    },
    EmbedGather {
        tokens: usize,
        vocab: usize,
        width: usize,
    },
    RowMask {
        rows: usize,
        width: usize,
    },
    ScaleBias {
        numel: usize,
        width: usize,
    },
    /// M11.5 Clover launch configurations. These signatures carry a real CUDA
    /// grid plus kernel-shape constraints (`CLOVER_MAX_*`): dispatch refuses a
    /// shape the kernels cannot execute with a typed `KernelConstraint`, and
    /// the launchers re-check the same bounds before `cuLaunchKernel`.
    GdnGates {
        tokens: usize,
        value_heads: usize,
        output_dtype: GdnOutputDType,
    },
    ConvSilu {
        tokens: usize,
        channels: usize,
        kernel_width: usize,
        bidirectional: bool,
        output_dtype: GdnOutputDType,
    },
    RecurrentCommit {
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        output_dtype: GdnOutputDType,
    },
    BlockPreview {
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        scale: f32,
        output_dtype: GdnOutputDType,
    },
    RmsNormSiluGate {
        rows: usize,
        width: usize,
        epsilon: f32,
    },
    SiluMulUp {
        numel: usize,
    },
    RouterTopKClover {
        rows: usize,
        experts: usize,
        top_k: usize,
        batch_size: usize,
        tokens_per_batch: usize,
        coreset: bool,
        coreset_top_p: f32,
        preview: bool,
    },
}

/// CUDA grid limits for the launch configurations used by the Claymore kernels.
const CUDA_GRID_X_MAX: usize = 2_147_483_647;
const CUDA_GRID_Y_MAX: usize = 65_535;

/// M11.5 Clover kernel shape constraints (register windows, per-thread
/// scratch, and the 48 KiB dynamic shared-memory budget of the launch
/// configurations in `claymore-cuda/kernels/clover.cu`). `claymore-cuda`'s
/// `CLOVER_MAX_*` constants are the launch-side mirror; a unit test in
/// `claymore-memory` pins the two sets equal.
pub const CLOVER_MAX_KERNEL_WIDTH: usize = 8;
pub const CLOVER_MAX_HEAD_DIM: usize = 1024;
pub const CLOVER_MAX_PREVIEW_TOKENS: usize = 1024;
pub const CLOVER_MAX_EXPERTS: usize = 1024;
pub const CLOVER_MAX_TOP_K: usize = 64;
pub const CLOVER_MAX_ATTENTION_KEYS: usize = 6144;

fn kernel_constraint(
    constraint: &'static str,
    value: usize,
    maximum: usize,
) -> Option<UnsupportedReason> {
    if value > maximum {
        Some(UnsupportedReason::KernelConstraint {
            constraint,
            value,
            maximum,
        })
    } else {
        None
    }
}

fn cuda_grid_limit(signature: ShapeSignature) -> Option<UnsupportedReason> {
    let (grid_x, grid_y) = match signature {
        ShapeSignature::Elementwise { numel } => (numel.div_ceil(256), 1),
        ShapeSignature::MatMul { m, n, .. } => (n.div_ceil(16), m.div_ceil(16)),
        ShapeSignature::LastDim { rows, .. } => (rows, 1),
        ShapeSignature::Linear {
            tokens,
            out_features,
            ..
        } => (out_features.div_ceil(256), tokens),
        ShapeSignature::RotaryEmbed { tokens, heads, .. } => (tokens.saturating_mul(heads), 1),
        ShapeSignature::Attention {
            query_tokens,
            heads,
            ..
        } => (query_tokens.saturating_mul(heads), 1),
        ShapeSignature::SoftCap { numel, .. } => (numel.div_ceil(256), 1),
        ShapeSignature::Scale { numel, .. } => (numel.div_ceil(256), 1),
        ShapeSignature::ScaleScalar { numel, .. } => (numel.div_ceil(256), 1),
        ShapeSignature::Widen { numel } => (numel.div_ceil(256), 1),
        ShapeSignature::RouterTopK { rows, .. } => (rows, 1),
        ShapeSignature::GeluMulUp { numel } => (numel.div_ceil(256), 1),
        ShapeSignature::GatherRows { out_rows, width } => (out_rows, width.div_ceil(256)),
        ShapeSignature::ScatterAdd {
            out_rows, width, ..
        } => (out_rows, width.div_ceil(256)),
        ShapeSignature::EmbedGather { tokens, width, .. } => (tokens, width.div_ceil(256)),
        ShapeSignature::RowMask { rows, width } => (rows, width.div_ceil(256)),
        ShapeSignature::ScaleBias { numel, .. } => (numel.div_ceil(256), 1),
        // M11.5 Clover launch configurations, matching `clover.cu` and the
        // launchers in `claymore-cuda/src/compute.rs` one-for-one. A shape the
        // kernels cannot execute is refused here at dispatch time, before any
        // device work; the launchers re-check the same bounds as defence in
        // depth. No truncation, no splitting, no host fallback.
        ShapeSignature::GdnGates {
            tokens,
            value_heads,
            ..
        } => (tokens.saturating_mul(value_heads).div_ceil(256), 1),
        ShapeSignature::ConvSilu {
            tokens,
            channels,
            kernel_width,
            bidirectional,
            ..
        } => {
            if let Some(refusal) =
                kernel_constraint("clover_kernel_width", kernel_width, CLOVER_MAX_KERNEL_WIDTH)
            {
                return Some(refusal);
            }
            if bidirectional {
                (tokens.saturating_mul(channels).div_ceil(256), 1)
            } else {
                (channels.div_ceil(256), 1)
            }
        }
        ShapeSignature::RecurrentCommit {
            value_heads,
            key_dim,
            value_dim,
            ..
        } => {
            if let Some(refusal) =
                kernel_constraint("clover_head_dim", key_dim, CLOVER_MAX_HEAD_DIM)
            {
                return Some(refusal);
            }
            if let Some(refusal) =
                kernel_constraint("clover_head_dim", value_dim, CLOVER_MAX_HEAD_DIM)
            {
                return Some(refusal);
            }
            (value_heads, 1)
        }
        ShapeSignature::BlockPreview {
            tokens,
            value_heads,
            key_dim,
            value_dim,
            ..
        } => {
            if let Some(refusal) =
                kernel_constraint("clover_head_dim", key_dim, CLOVER_MAX_HEAD_DIM)
            {
                return Some(refusal);
            }
            if let Some(refusal) =
                kernel_constraint("clover_head_dim", value_dim, CLOVER_MAX_HEAD_DIM)
            {
                return Some(refusal);
            }
            if let Some(refusal) =
                kernel_constraint("clover_preview_tokens", tokens, CLOVER_MAX_PREVIEW_TOKENS)
            {
                return Some(refusal);
            }
            (value_heads, tokens)
        }
        ShapeSignature::RmsNormSiluGate { rows, .. } => (rows, 1),
        ShapeSignature::SiluMulUp { numel } => (numel.div_ceil(256), 1),
        ShapeSignature::RouterTopKClover {
            experts,
            top_k,
            batch_size,
            ..
        } => {
            if let Some(refusal) = kernel_constraint("clover_experts", experts, CLOVER_MAX_EXPERTS)
            {
                return Some(refusal);
            }
            if let Some(refusal) = kernel_constraint("clover_top_k", top_k, CLOVER_MAX_TOP_K) {
                return Some(refusal);
            }
            (batch_size, 1)
        }
    };
    if grid_x > CUDA_GRID_X_MAX {
        return Some(UnsupportedReason::LaunchLimit {
            axis: "x",
            blocks: grid_x,
            maximum: CUDA_GRID_X_MAX,
        });
    }
    if grid_y > CUDA_GRID_Y_MAX {
        return Some(UnsupportedReason::LaunchLimit {
            axis: "y",
            blocks: grid_y,
            maximum: CUDA_GRID_Y_MAX,
        });
    }
    None
}

impl TensorOp<'_> {
    pub fn shape_signature(&self) -> ShapeSignature {
        match self {
            TensorOp::Add { lhs, .. } => ShapeSignature::Elementwise {
                numel: lhs.layout().numel(),
            },
            TensorOp::MatMul { lhs, rhs } => ShapeSignature::MatMul {
                m: lhs.layout().shape()[0],
                k: lhs.layout().shape()[1],
                n: rhs.layout().shape()[1],
            },
            TensorOp::SoftmaxLastDim { input } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                ShapeSignature::LastDim {
                    rows: input.layout().numel() / width,
                    width,
                    epsilon: None,
                }
            }
            TensorOp::RmsNorm { input, epsilon, .. } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                ShapeSignature::LastDim {
                    rows: input.layout().numel() / width,
                    width,
                    epsilon: Some(*epsilon),
                }
            }
            TensorOp::Linear { input, weight } => ShapeSignature::Linear {
                tokens: input.layout().shape()[0],
                in_features: input.layout().shape()[1],
                out_features: weight.layout().shape()[0],
            },
            TensorOp::RotaryEmbed { input, .. } => ShapeSignature::RotaryEmbed {
                tokens: input.layout().shape()[0],
                heads: input.layout().shape()[1],
                head_dim: input.layout().shape()[2],
            },
            TensorOp::Attention {
                query, key, mask, ..
            } => ShapeSignature::Attention {
                query_tokens: query.layout().shape()[0],
                key_tokens: key.layout().shape()[0],
                heads: query.layout().shape()[1],
                kv_heads: key.layout().shape()[1],
                head_dim: query.layout().shape()[2],
                masked: mask.is_some(),
            },
            TensorOp::SoftCap { input, cap } => ShapeSignature::SoftCap {
                numel: input.layout().numel(),
                cap: *cap,
            },
            TensorOp::Scale { input, factor } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                ShapeSignature::Scale {
                    numel: input.layout().numel(),
                    width,
                    factor_width: factor.layout().numel(),
                }
            }
            TensorOp::ScaleScalar { input, factor } => ShapeSignature::ScaleScalar {
                numel: input.layout().numel(),
                factor: *factor,
            },
            TensorOp::Widen { input } => ShapeSignature::Widen {
                numel: input.layout().numel(),
            },
            TensorOp::RouterTopK { scores, top_k, .. } => ShapeSignature::RouterTopK {
                rows: scores.layout().shape()[0],
                width: scores.layout().shape()[1],
                top_k: *top_k,
            },
            TensorOp::GeluMulUp { gate, .. } => ShapeSignature::GeluMulUp {
                numel: gate.layout().numel(),
            },
            TensorOp::GatherRows { input, indices } => ShapeSignature::GatherRows {
                out_rows: indices.layout().numel(),
                width: input.layout().shape()[1],
            },
            TensorOp::ScatterAdd {
                source, out_rows, ..
            } => ShapeSignature::ScatterAdd {
                out_rows: *out_rows,
                pairs: source.layout().shape()[0],
                width: source.layout().shape()[1],
            },
            TensorOp::EmbedGather { ids, table, .. } => ShapeSignature::EmbedGather {
                tokens: ids.layout().numel(),
                vocab: table.layout().shape()[0],
                width: table.layout().shape()[1],
            },
            TensorOp::RowMask { input, .. } => ShapeSignature::RowMask {
                rows: input.layout().shape()[0],
                width: input.layout().shape()[1],
            },
            TensorOp::ScaleBias { input, .. } => ShapeSignature::ScaleBias {
                numel: input.layout().numel(),
                width: input.layout().shape()[1],
            },
            TensorOp::GdnGates {
                a, output_dtype, ..
            } => {
                let shape = a.layout().shape();
                ShapeSignature::GdnGates {
                    tokens: shape[0],
                    value_heads: shape[1],
                    output_dtype: *output_dtype,
                }
            }
            TensorOp::CausalConvSilu {
                input,
                kernel_width,
                output_dtype,
                ..
            } => {
                let shape = input.layout().shape();
                ShapeSignature::ConvSilu {
                    tokens: shape[0],
                    channels: shape[1],
                    kernel_width: *kernel_width,
                    bidirectional: false,
                    output_dtype: *output_dtype,
                }
            }
            TensorOp::BlockConvSilu {
                input,
                kernel_width,
                output_dtype,
                ..
            } => {
                let shape = input.layout().shape();
                ShapeSignature::ConvSilu {
                    tokens: shape[0],
                    channels: shape[1],
                    kernel_width: *kernel_width,
                    bidirectional: true,
                    output_dtype: *output_dtype,
                }
            }
            TensorOp::RecurrentCommit {
                dims,
                valid,
                output_dtype,
                ..
            } => ShapeSignature::RecurrentCommit {
                tokens: valid.layout().shape()[0],
                key_heads: dims.key_heads,
                value_heads: dims.value_heads,
                key_dim: dims.key_dim,
                value_dim: dims.value_dim,
                output_dtype: *output_dtype,
            },
            TensorOp::BlockPreview {
                dims,
                valid,
                scale,
                output_dtype,
                ..
            } => ShapeSignature::BlockPreview {
                tokens: valid.layout().shape()[0],
                key_heads: dims.key_heads,
                value_heads: dims.value_heads,
                key_dim: dims.key_dim,
                value_dim: dims.value_dim,
                scale: *scale,
                output_dtype: *output_dtype,
            },
            TensorOp::RmsNormSiluGate { input, epsilon, .. } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                ShapeSignature::RmsNormSiluGate {
                    rows: input.layout().numel() / width,
                    width,
                    epsilon: *epsilon,
                }
            }
            TensorOp::SiluMulUp { gate, .. } => ShapeSignature::SiluMulUp {
                numel: gate.layout().numel(),
            },
            TensorOp::RouterTopKClover {
                logits,
                batch_size,
                tokens_per_batch,
                top_k,
                coreset_enabled,
                coreset_top_p,
                preview,
                ..
            } => ShapeSignature::RouterTopKClover {
                rows: logits.layout().shape()[0],
                experts: logits.layout().shape()[1],
                top_k: *top_k,
                batch_size: *batch_size,
                tokens_per_batch: *tokens_per_batch,
                coreset: *coreset_enabled,
                coreset_top_p: *coreset_top_p,
                preview: *preview,
            },
        }
    }
}

/// Result of the contract checks; used by dispatch and by backend adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedOp {
    pub kind: OpKind,
    pub dtype: DType,
    /// Output dtype is identical to the input dtype except for `Widen`, the
    /// one explicitly declared BF16 -> F32 operation.
    pub output_dtype: DType,
    pub shape: Vec<usize>,
    pub input_tier: MemoryTier,
    pub output_tier: MemoryTier,
    pub layout: LayoutRequirement,
    pub alias_rule: AliasRule,
    pub device_instance_id: claymore_device::DeviceInstanceId,
}

/// Reasons a backend may not execute an operation. Every refusal is typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnsupportedReason {
    OperationNotImplemented,
    /// The operation's CUDA launch grid exceeds a hardware axis limit.
    LaunchLimit {
        axis: &'static str,
        blocks: usize,
        maximum: usize,
    },
    /// The operation fits the hardware axis limits but violates a shape
    /// constraint the CUDA kernels are written against (register/shared-memory
    /// budgets). The refusal is typed; the backend never truncates, splits or
    /// falls back.
    KernelConstraint {
        constraint: &'static str,
        value: usize,
        maximum: usize,
    },
    DType {
        dtype: DType,
    },
    Layout {
        layout: LayoutRequirement,
    },
    Tier {
        tier: MemoryTier,
    },
    Aliasing {
        rule: AliasRule,
    },
    DeviceKind {
        kind: DeviceKind,
    },
    LowerPriority,
}

impl fmt::Display for UnsupportedReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnsupportedReason::OperationNotImplemented => {
                formatter.write_str("operation is not implemented by this backend")
            }
            UnsupportedReason::LaunchLimit {
                axis,
                blocks,
                maximum,
            } => {
                write!(
                    formatter,
                    "CUDA grid axis {axis} requires {blocks} blocks; maximum is {maximum}"
                )
            }
            UnsupportedReason::KernelConstraint {
                constraint,
                value,
                maximum,
            } => {
                write!(
                    formatter,
                    "kernel constraint {constraint} violated: {value} exceeds maximum {maximum}"
                )
            }
            UnsupportedReason::DType { dtype } => {
                write!(formatter, "dtype {dtype:?} is not implemented")
            }
            UnsupportedReason::Layout { layout } => write!(formatter, "requires {layout} layout"),
            UnsupportedReason::Tier { tier } => {
                write!(formatter, "tier {tier:?} is not implemented")
            }
            UnsupportedReason::Aliasing { rule } => {
                write!(formatter, "aliasing rule {rule:?} is not implemented")
            }
            UnsupportedReason::DeviceKind { kind } => {
                write!(formatter, "device kind {kind:?} is not implemented")
            }
            UnsupportedReason::LowerPriority => {
                formatter.write_str("capable, but a higher-priority backend was selected")
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum DispatchError {
    UnknownBackend(String),
    NoCapableBackend {
        op: OpKind,
        refusals: Vec<(String, UnsupportedReason)>,
    },
    Contract(OpError),
}

impl From<OpError> for DispatchError {
    fn from(error: OpError) -> Self {
        DispatchError::Contract(error)
    }
}

impl fmt::Display for DispatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DispatchError::UnknownBackend(name) => write!(formatter, "unknown backend {name}"),
            DispatchError::NoCapableBackend { op, refusals } => {
                write!(formatter, "no backend can execute {op}:")?;
                for (backend, reason) in refusals {
                    write!(formatter, " {backend} refuses ({reason}),")?;
                }
                Ok(())
            }
            DispatchError::Contract(error) => write!(formatter, "invalid operation: {error}"),
        }
    }
}

impl std::error::Error for DispatchError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchPlan {
    pub backend: &'static str,
    pub op: OpKind,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendDecision {
    Selected(DispatchPlan),
    Refused {
        backend: &'static str,
        reason: UnsupportedReason,
    },
}

/// Complete, human-readable explanation of a dispatch decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchReport {
    pub op: OpKind,
    pub decisions: Vec<BackendDecision>,
}

impl fmt::Display for DispatchReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "dispatch for {}", self.op)?;
        for decision in &self.decisions {
            match decision {
                BackendDecision::Selected(plan) => {
                    writeln!(formatter, "  SELECT {} — {}", plan.backend, plan.reason)?;
                }
                BackendDecision::Refused { backend, reason } => {
                    writeln!(formatter, "  REFUSE {backend} — {reason}")?;
                }
            }
        }
        Ok(())
    }
}

/// A backend announces its real capabilities and performs execution. It must
/// not fall back to another backend internally.
pub trait TensorComputeBackend {
    fn capabilities(&self) -> BackendCapabilities;
    fn execute(&self, op: &TensorOp<'_>) -> Result<Tensor, OpError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendPreference {
    /// Deterministic registration-order selection among capable backends.
    Auto,
    /// Require a named backend. A refusal is an error, never a fallback.
    Explicit(String),
}

#[derive(Debug)]
pub struct ExecutionRequest<'a> {
    pub op: TensorOp<'a>,
    pub preference: BackendPreference,
}

impl<'a> ExecutionRequest<'a> {
    pub fn new(op: TensorOp<'a>) -> Self {
        Self {
            op,
            preference: BackendPreference::Auto,
        }
    }

    pub fn on(mut self, backend: impl Into<String>) -> Self {
        self.preference = BackendPreference::Explicit(backend.into());
        self
    }
}

#[derive(Debug)]
pub enum ExecutionError {
    Dispatch(DispatchError),
    Operation(OpError),
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionError::Dispatch(error) => error.fmt(formatter),
            ExecutionError::Operation(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ExecutionError {}

impl From<DispatchError> for ExecutionError {
    fn from(error: DispatchError) -> Self {
        ExecutionError::Dispatch(error)
    }
}

impl From<OpError> for ExecutionError {
    fn from(error: OpError) -> Self {
        ExecutionError::Operation(error)
    }
}

/// Deterministic dispatcher. Backends are evaluated in registration order;
/// the first exact capability match wins. No implicit conversions or fallbacks.
pub struct TensorDispatcher {
    backends: Vec<Box<dyn TensorComputeBackend>>,
}

impl TensorDispatcher {
    pub fn new(backends: Vec<Box<dyn TensorComputeBackend>>) -> Self {
        Self { backends }
    }

    pub fn backend_names(&self) -> Vec<&'static str> {
        self.backends
            .iter()
            .map(|backend| backend.capabilities().name)
            .collect()
    }

    fn refusal(
        capabilities: &BackendCapabilities,
        validated: &ValidatedOp,
        op: &TensorOp<'_>,
    ) -> UnsupportedReason {
        if capabilities.device_kind != DeviceKind::Cpu
            && capabilities.device_kind != DeviceKind::Cuda
        {
            return UnsupportedReason::DeviceKind {
                kind: capabilities.device_kind,
            };
        }
        if capabilities.device_kind == DeviceKind::Cuda {
            if let Some(reason) = cuda_grid_limit(op.shape_signature()) {
                return reason;
            }
        }
        let support = capabilities.support_for(
            validated.kind,
            validated.dtype,
            validated.input_tier,
            validated.output_tier,
            validated.layout,
            validated.alias_rule,
        );
        match support {
            Some(_) => UnsupportedReason::OperationNotImplemented,
            None if !capabilities
                .supported_ops
                .iter()
                .any(|entry| entry.kind == validated.kind) =>
            {
                UnsupportedReason::OperationNotImplemented
            }
            None if !capabilities
                .supported_ops
                .iter()
                .any(|entry| entry.kind == validated.kind && entry.dtype == validated.dtype) =>
            {
                // The kind is declared, but never with this dtype: the
                // refusal is a dtype refusal for this operation, never a
                // hint that some substitute dtype might run.
                UnsupportedReason::DType {
                    dtype: validated.dtype,
                }
            }
            None if !capabilities
                .supported_ops
                .iter()
                .any(|entry| entry.input_tier == validated.input_tier) =>
            {
                UnsupportedReason::Tier {
                    tier: validated.input_tier,
                }
            }
            None if !capabilities
                .supported_ops
                .iter()
                .any(|entry| entry.layout == validated.layout) =>
            {
                UnsupportedReason::Layout {
                    layout: validated.layout,
                }
            }
            None => UnsupportedReason::Aliasing {
                rule: validated.alias_rule,
            },
        }
    }

    fn is_supported(
        capabilities: &BackendCapabilities,
        validated: &ValidatedOp,
        op: &TensorOp<'_>,
    ) -> bool {
        (capabilities.device_kind != DeviceKind::Cuda
            || cuda_grid_limit(op.shape_signature()).is_none())
            && capabilities
                .support_for(
                    validated.kind,
                    validated.dtype,
                    validated.input_tier,
                    validated.output_tier,
                    validated.layout,
                    validated.alias_rule,
                )
                .is_some()
    }

    /// Explain every candidate decision without executing anything.
    pub fn explain(&self, request: &ExecutionRequest<'_>) -> Result<DispatchReport, DispatchError> {
        let validated = request.op.validate()?;
        let mut report = DispatchReport {
            op: validated.kind,
            decisions: Vec::new(),
        };
        match &request.preference {
            BackendPreference::Auto => {
                let mut selected = false;
                for backend in &self.backends {
                    let capabilities = backend.capabilities();
                    if Self::is_supported(&capabilities, &validated, &request.op) {
                        if selected {
                            report.decisions.push(BackendDecision::Refused {
                                backend: capabilities.name,
                                reason: UnsupportedReason::LowerPriority,
                            });
                        } else {
                            report.decisions.push(BackendDecision::Selected(DispatchPlan {
                                backend: capabilities.name,
                                op: validated.kind,
                                reason: format!(
                                    "exact capability match: {} / {:?} / {} / {:?} / {:?}; first capable backend in registration order",
                                    validated.kind,
                                    validated.dtype,
                                    validated.layout,
                                    validated.input_tier,
                                    validated.output_tier
                                ),
                            }));
                            selected = true;
                        }
                    } else {
                        report.decisions.push(BackendDecision::Refused {
                            backend: capabilities.name,
                            reason: Self::refusal(&capabilities, &validated, &request.op),
                        });
                    }
                }
                if !report
                    .decisions
                    .iter()
                    .any(|decision| matches!(decision, BackendDecision::Selected(_)))
                {
                    let refusals = report
                        .decisions
                        .iter()
                        .map(|decision| match decision {
                            BackendDecision::Refused { backend, reason } => {
                                ((*backend).to_owned(), reason.clone())
                            }
                            BackendDecision::Selected(_) => unreachable!(),
                        })
                        .collect();
                    return Err(DispatchError::NoCapableBackend {
                        op: validated.kind,
                        refusals,
                    });
                }
            }
            BackendPreference::Explicit(name) => {
                let Some(backend) = self
                    .backends
                    .iter()
                    .find(|backend| backend.capabilities().name == name)
                else {
                    return Err(DispatchError::UnknownBackend(name.clone()));
                };
                let capabilities = backend.capabilities();
                if Self::is_supported(&capabilities, &validated, &request.op) {
                    report
                        .decisions
                        .push(BackendDecision::Selected(DispatchPlan {
                            backend: capabilities.name,
                            op: validated.kind,
                            reason: "explicitly requested backend has an exact capability match"
                                .into(),
                        }));
                } else {
                    let reason = Self::refusal(&capabilities, &validated, &request.op);
                    report.decisions.push(BackendDecision::Refused {
                        backend: capabilities.name,
                        reason: reason.clone(),
                    });
                    return Err(DispatchError::NoCapableBackend {
                        op: validated.kind,
                        refusals: vec![(capabilities.name.to_owned(), reason)],
                    });
                }
            }
        }
        Ok(report)
    }

    /// Return the selected plan. Outputs can be inspected with `explain`.
    pub fn plan(&self, request: &ExecutionRequest<'_>) -> Result<DispatchPlan, DispatchError> {
        let report = self.explain(request)?;
        report
            .decisions
            .into_iter()
            .find_map(|decision| match decision {
                BackendDecision::Selected(plan) => Some(plan),
                BackendDecision::Refused { .. } => None,
            })
            .ok_or(DispatchError::NoCapableBackend {
                op: request.op.kind(),
                refusals: Vec::new(),
            })
    }

    pub fn execute(&self, request: &ExecutionRequest<'_>) -> Result<Tensor, ExecutionError> {
        let plan = self.plan(request)?;
        let backend = self
            .backends
            .iter()
            .find(|backend| backend.capabilities().name == plan.backend)
            .expect("a planned backend must be registered");
        Ok(backend.execute(&request.op)?)
    }
}

/// CPU F32 reference backend. It is intentionally restricted to Host buffers
/// on the CpuDevice: no VRAM allocation, no hidden host/device transfer.
pub struct CpuReferenceBackend {
    device: CpuDevice,
}

impl Default for CpuReferenceBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuReferenceBackend {
    pub fn new() -> Self {
        Self {
            device: CpuDevice::new(),
        }
    }

    /// Attach the reference backend to an existing CPU device instance so
    /// callers can create input tensors on the exact device used for reads.
    pub fn with_device(device: CpuDevice) -> Self {
        Self { device }
    }

    pub fn device(&self) -> &CpuDevice {
        &self.device
    }

    /// Allocate a contiguous F32 Host tensor owned by this backend's device.
    pub fn tensor(&self, shape: Vec<usize>, values: &[f32]) -> Result<Tensor, OpError> {
        let layout = crate::TensorLayout::contiguous(shape, DType::F32)?;
        let expected = layout.numel();
        if values.len() != expected {
            return Err(OpError::ShapeMismatch);
        }
        let mut storage = self.device.allocate(
            MemoryTier::Host,
            u64::try_from(layout.span_bytes())
                .map_err(|_| OpError::Device(claymore_device::DeviceError::SizeOverflow))?,
        )?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        self.device.write(storage.as_mut(), 0, &bytes)?;
        Ok(Tensor::with_layout(storage, layout, 0)?)
    }

    /// Allocate a contiguous BF16 Host tensor with exact 16-bit storage.
    pub fn tensor_bf16(&self, shape: Vec<usize>, values: &[Bf16]) -> Result<Tensor, OpError> {
        let layout = crate::TensorLayout::contiguous(shape, DType::BF16)?;
        if values.len() != layout.numel() {
            return Err(OpError::ShapeMismatch);
        }
        let mut storage = self.device.allocate(
            MemoryTier::Host,
            u64::try_from(layout.span_bytes())
                .map_err(|_| OpError::Device(claymore_device::DeviceError::SizeOverflow))?,
        )?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        self.device.write(storage.as_mut(), 0, &bytes)?;
        Ok(Tensor::with_layout(storage, layout, 0)?)
    }
}

const CPU_OPS: [OpSupport; 44] = {
    const fn entry(kind: OpKind, dtype: DType) -> OpSupport {
        OpSupport {
            kind,
            dtype,
            input_tier: MemoryTier::Host,
            output_tier: MemoryTier::Host,
            layout: LayoutRequirement::Contiguous,
            alias_rule: AliasRule::ReadOnlyInputsFreshOutput,
        }
    }
    [
        entry(OpKind::Add, DType::F32),
        entry(OpKind::Add, DType::BF16),
        entry(OpKind::MatMul, DType::F32),
        entry(OpKind::MatMul, DType::BF16),
        entry(OpKind::SoftmaxLastDim, DType::F32),
        entry(OpKind::SoftmaxLastDim, DType::BF16),
        entry(OpKind::RmsNorm, DType::F32),
        entry(OpKind::RmsNorm, DType::BF16),
        entry(OpKind::Linear, DType::F32),
        entry(OpKind::Linear, DType::BF16),
        entry(OpKind::RotaryEmbed, DType::F32),
        entry(OpKind::RotaryEmbed, DType::BF16),
        entry(OpKind::Attention, DType::F32),
        entry(OpKind::Attention, DType::BF16),
        entry(OpKind::SoftCap, DType::F32),
        entry(OpKind::SoftCap, DType::BF16),
        entry(OpKind::Scale, DType::F32),
        entry(OpKind::Scale, DType::BF16),
        entry(OpKind::ScaleScalar, DType::F32),
        entry(OpKind::ScaleScalar, DType::BF16),
        entry(OpKind::Widen, DType::BF16),
        entry(OpKind::RouterTopK, DType::F32),
        entry(OpKind::GeluMulUp, DType::F32),
        entry(OpKind::GeluMulUp, DType::BF16),
        entry(OpKind::GatherRows, DType::F32),
        entry(OpKind::GatherRows, DType::BF16),
        entry(OpKind::ScatterAdd, DType::F32),
        entry(OpKind::ScatterAdd, DType::BF16),
        entry(OpKind::EmbedGather, DType::F32),
        entry(OpKind::EmbedGather, DType::BF16),
        entry(OpKind::RowMask, DType::F32),
        entry(OpKind::RowMask, DType::BF16),
        entry(OpKind::ScaleBias, DType::F32),
        entry(OpKind::ScaleBias, DType::BF16),
        // Clover primitives. The GDN references and the Clover router are
        // declared for FP32 tensors only: the pinned upstream path widens
        // BF16 activations exactly before these stages (the only
        // cross-dtype step stays the explicit `Widen` kind), the conv state
        // and recurrent state are FP32 by contract, and the activation
        // rounding precision is an explicit `GdnOutputDType` parameter of
        // the operation, not a tensor dtype. The single declared exception
        // is the zero-length conv state of `kernel_width == 1`, carried as
        // the contract's degenerate one-element history tensor.
        entry(OpKind::GdnGates, DType::F32),
        entry(OpKind::CausalConvSilu, DType::F32),
        entry(OpKind::BlockConvSilu, DType::F32),
        entry(OpKind::RecurrentCommit, DType::F32),
        entry(OpKind::BlockPreview, DType::F32),
        entry(OpKind::RouterTopKClover, DType::F32),
        // Tensor-dtype-preserving activations: input and output share the
        // tensor dtype, FP32 until the single final output rounding.
        entry(OpKind::RmsNormSiluGate, DType::F32),
        entry(OpKind::RmsNormSiluGate, DType::BF16),
        entry(OpKind::SiluMulUp, DType::F32),
        entry(OpKind::SiluMulUp, DType::BF16),
    ]
};

impl TensorComputeBackend for CpuReferenceBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "cpu-reference",
            device_kind: DeviceKind::Cpu,
            supported_ops: &CPU_OPS,
        }
    }

    fn execute(&self, op: &TensorOp<'_>) -> Result<Tensor, OpError> {
        op.validate()?;
        match op {
            TensorOp::Add { lhs, rhs } => ops::add(&self.device, lhs, rhs),
            TensorOp::MatMul { lhs, rhs } => ops::matmul(&self.device, lhs, rhs),
            TensorOp::SoftmaxLastDim { input } => ops::softmax_last_dim(&self.device, input),
            TensorOp::RmsNorm {
                input,
                scale,
                epsilon,
            } => ops::rms_norm(&self.device, input, scale, *epsilon),
            TensorOp::Linear { input, weight } => {
                crate::diffusion::linear(&self.device, input, weight)
            }
            TensorOp::RotaryEmbed { input, cos, sin } => {
                crate::diffusion::rotary_embed(&self.device, input, cos, sin)
            }
            TensorOp::Attention {
                query,
                key,
                value,
                mask,
                scale,
            } => crate::diffusion::attention(&self.device, query, key, value, *mask, *scale),
            TensorOp::SoftCap { input, cap } => {
                crate::diffusion::soft_cap(&self.device, input, *cap)
            }
            TensorOp::Scale { input, factor } => {
                crate::diffusion::scale(&self.device, input, factor)
            }
            TensorOp::ScaleScalar { input, factor } => {
                crate::diffusion::scale_scalar(&self.device, input, *factor)
            }
            TensorOp::Widen { input } => crate::diffusion::widen(&self.device, input),
            TensorOp::RouterTopK {
                scores,
                per_expert_scale,
                top_k,
            } => crate::diffusion::router_top_k(&self.device, scores, per_expert_scale, *top_k),
            TensorOp::GeluMulUp { gate, up } => {
                crate::diffusion::gelu_mul_up(&self.device, gate, up)
            }
            TensorOp::GatherRows { input, indices } => {
                crate::diffusion::gather_rows(&self.device, input, indices)
            }
            TensorOp::ScatterAdd {
                source,
                weights,
                rows,
                out_rows,
            } => crate::diffusion::scatter_add(&self.device, source, weights, rows, *out_rows),
            TensorOp::EmbedGather { ids, table, scale } => {
                crate::diffusion::embed_gather(&self.device, ids, table, *scale)
            }
            TensorOp::RowMask { input, flags } => {
                crate::diffusion::row_mask(&self.device, input, flags)
            }
            TensorOp::ScaleBias { input, scale, bias } => {
                crate::diffusion::scale_bias(&self.device, input, scale, bias)
            }
            TensorOp::GdnGates {
                a,
                b,
                a_log,
                dt_bias,
                output_dtype,
            } => crate::clover_gdn::gdn_gates_op(&self.device, a, b, a_log, dt_bias, *output_dtype),
            TensorOp::CausalConvSilu {
                input,
                history,
                weights,
                kernel_width,
                valid,
                output_dtype,
            } => crate::clover_gdn::causal_conv_silu_op(
                &self.device,
                input,
                history,
                weights,
                *kernel_width,
                valid,
                *output_dtype,
            ),
            TensorOp::BlockConvSilu {
                input,
                clean_history,
                causal_weights,
                right_weights,
                kernel_width,
                valid,
                output_dtype,
            } => crate::clover_gdn::block_conv_silu_op(
                &self.device,
                input,
                clean_history,
                causal_weights,
                right_weights,
                *kernel_width,
                valid,
                *output_dtype,
            ),
            TensorOp::RecurrentCommit {
                dims,
                q,
                k,
                v,
                g,
                beta,
                valid,
                output_dtype,
                state,
            } => crate::clover_gdn::recurrent_commit_op(
                &self.device,
                *dims,
                q,
                k,
                v,
                g,
                beta,
                valid,
                *output_dtype,
                state,
            ),
            TensorOp::BlockPreview {
                dims,
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                scale,
                output_dtype,
                logit_scale,
                history_bias,
                history_c,
            } => crate::clover_gdn::block_preview_op(
                &self.device,
                *dims,
                q,
                k,
                v,
                g,
                valid,
                clean_state,
                *scale,
                *output_dtype,
                logit_scale,
                history_bias,
                history_c,
            ),
            TensorOp::RmsNormSiluGate {
                input,
                scale,
                gate,
                epsilon,
            } => ops::rms_norm_silu_gate(&self.device, input, scale, gate, *epsilon),
            TensorOp::SiluMulUp { gate, up } => ops::silu_mul_up(&self.device, gate, up),
            TensorOp::RouterTopKClover {
                logits,
                valid,
                batch_size,
                tokens_per_batch,
                top_k,
                coreset_enabled,
                coreset_top_p,
                preview,
            } => crate::clover_router::router_top_k_clover(
                &self.device,
                logits,
                valid,
                *batch_size,
                *tokens_per_batch,
                *top_k,
                *coreset_enabled,
                *coreset_top_p,
                *preview,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use claymore_core::MemoryTier;
    use claymore_device::{DType, Device};

    fn host_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut storage = device
            .allocate(MemoryTier::Host, bytes.len() as u64)
            .unwrap();
        device.write(storage.as_mut(), 0, &bytes).unwrap();
        Tensor::new(storage, shape, DType::F32).unwrap()
    }

    fn dispatcher() -> (TensorDispatcher, CpuDevice) {
        let backend = CpuReferenceBackend::new();
        let device = backend.device().clone();
        (TensorDispatcher::new(vec![Box::new(backend)]), device)
    }

    fn f32_values(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
        device
            .read(
                tensor.storage(),
                tensor.offset_bytes(),
                tensor.layout().span_bytes(),
            )
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn cuda_launch_grid_limits_are_axis_specific_and_typed() {
        assert_eq!(
            cuda_grid_limit(ShapeSignature::MatMul {
                m: 65_535 * 16,
                k: 1,
                n: 16,
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::MatMul {
                m: 65_536 * 16,
                k: 1,
                n: 16,
            }),
            Some(UnsupportedReason::LaunchLimit {
                axis: "y",
                blocks: 65_536,
                maximum: CUDA_GRID_Y_MAX,
            })
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::LastDim {
                rows: CUDA_GRID_X_MAX + 1,
                width: 1,
                epsilon: None,
            }),
            Some(UnsupportedReason::LaunchLimit {
                axis: "x",
                blocks: CUDA_GRID_X_MAX + 1,
                maximum: CUDA_GRID_X_MAX,
            })
        );
    }

    #[test]
    fn scale_factor_shape_is_validated_and_explained() {
        let (dispatcher, device) = dispatcher();
        let input = host_tensor(&device, vec![2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // A scalar factor is accepted and keeps the input shape.
        let scalar = host_tensor(&device, vec![1], &[0.5]);
        let op = TensorOp::Scale {
            input: &input,
            factor: &scalar,
        };
        assert_eq!(op.kind(), OpKind::Scale);
        assert_eq!(op.output_shape(), vec![2, 3]);
        assert_eq!(
            op.shape_signature(),
            ShapeSignature::Scale {
                numel: 6,
                width: 3,
                factor_width: 1
            }
        );
        let request = ExecutionRequest::new(TensorOp::Scale {
            input: &input,
            factor: &scalar,
        });
        assert_eq!(dispatcher.plan(&request).unwrap().backend, "cpu-reference");
        let values = f32_values(&device, &dispatcher.execute(&request).unwrap());
        assert_eq!(values, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);

        // A per-column factor is accepted.
        let columns = host_tensor(&device, vec![3], &[1.0, 2.0, 3.0]);
        let request = ExecutionRequest::new(TensorOp::Scale {
            input: &input,
            factor: &columns,
        });
        let values = f32_values(&device, &dispatcher.execute(&request).unwrap());
        assert_eq!(values, [1.0, 4.0, 9.0, 4.0, 10.0, 18.0]);

        // A factor matching neither [1] nor the last dimension is refused by
        // the contract, so no backend is ever consulted.
        let rows = host_tensor(&device, vec![2], &[1.0, 2.0]);
        let request = ExecutionRequest::new(TensorOp::Scale {
            input: &input,
            factor: &rows,
        });
        assert_eq!(
            dispatcher.explain(&request).unwrap_err(),
            DispatchError::Contract(OpError::ScaleMismatch)
        );
        assert!(matches!(
            dispatcher.execute(&request),
            Err(ExecutionError::Dispatch(DispatchError::Contract(
                OpError::ScaleMismatch
            )))
        ));
    }

    #[test]
    fn scale_uses_the_elementwise_launch_grid_rule() {
        // The scale kernel is a strided elementwise kernel: 256 threads per
        // block on the x axis, and the y axis stays at 1.
        assert_eq!(
            cuda_grid_limit(ShapeSignature::Scale {
                numel: 6 * 256,
                width: 3,
                factor_width: 1
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::Scale {
                numel: (CUDA_GRID_X_MAX + 1) * 256,
                width: 3,
                factor_width: 3
            }),
            Some(UnsupportedReason::LaunchLimit {
                axis: "x",
                blocks: (CUDA_GRID_X_MAX + 1) * 256 / 256,
                maximum: CUDA_GRID_X_MAX,
            })
        );
    }

    #[test]
    fn dispatch_explains_an_exact_match() {
        let (dispatcher, device) = dispatcher();
        let lhs = host_tensor(&device, vec![2], &[1.0, 2.0]);
        let rhs = host_tensor(&device, vec![2], &[3.0, 4.0]);
        let request = ExecutionRequest::new(TensorOp::Add {
            lhs: &lhs,
            rhs: &rhs,
        });
        let report = dispatcher.explain(&request).unwrap();
        let text = report.to_string();
        assert!(text.contains("SELECT cpu-reference"), "{text}");
        assert!(text.contains("exact capability match"), "{text}");
        assert_eq!(dispatcher.plan(&request).unwrap().backend, "cpu-reference");
    }

    #[test]
    fn dispatch_executes_through_the_cpu_reference_backend() {
        let (dispatcher, device) = dispatcher();
        let lhs = host_tensor(&device, vec![2], &[1.0, 2.0]);
        let rhs = host_tensor(&device, vec![2], &[3.0, 4.0]);
        let result = dispatcher
            .execute(&ExecutionRequest::new(TensorOp::Add {
                lhs: &lhs,
                rhs: &rhs,
            }))
            .unwrap();
        assert_eq!(f32_values(&device, &result), [4.0, 6.0]);
    }

    #[test]
    fn dispatch_rejects_unknown_and_unsupported_backends_without_fallback() {
        let (dispatcher, device) = dispatcher();
        let lhs = host_tensor(&device, vec![2], &[1.0, 2.0]);
        let rhs = host_tensor(&device, vec![2], &[3.0, 4.0]);
        let request = ExecutionRequest::new(TensorOp::Add {
            lhs: &lhs,
            rhs: &rhs,
        })
        .on("nonexistent");
        assert_eq!(
            dispatcher.plan(&request).unwrap_err(),
            DispatchError::UnknownBackend("nonexistent".into())
        );
        assert_eq!(
            dispatcher.explain(&request).unwrap_err(),
            DispatchError::UnknownBackend("nonexistent".into())
        );
    }

    #[test]
    fn cpu_dispatch_refuses_vram_inputs_without_implicit_transfer() {
        let device = CpuDevice::new();
        let mut storage = device.allocate(MemoryTier::Vram, 8).unwrap();
        device.write(storage.as_mut(), 0, &[0; 8]).unwrap();
        let lhs = Tensor::new(storage, vec![2], DType::F32).unwrap();
        let rhs = host_tensor(&device, vec![2], &[3.0, 4.0]);
        let request = ExecutionRequest::new(TensorOp::Add {
            lhs: &lhs,
            rhs: &rhs,
        });
        assert!(matches!(
            dispatcher().0.plan(&request),
            Err(DispatchError::NoCapableBackend {
                refusals,
                ..
            }) if refusals.iter().any(|(_, reason)| matches!(reason, UnsupportedReason::Tier { .. }))
        ));
    }

    #[test]
    fn shape_signature_is_backend_neutral_and_checked_without_gpu() {
        let device = CpuDevice::new();
        let lhs = host_tensor(&device, vec![2, 3], &[1.0; 6]);
        let rhs = host_tensor(&device, vec![3, 4], &[2.0; 12]);
        assert_eq!(
            TensorOp::MatMul {
                lhs: &lhs,
                rhs: &rhs
            }
            .shape_signature(),
            ShapeSignature::MatMul { m: 2, k: 3, n: 4 }
        );
        let row = host_tensor(&device, vec![8], &[1.0; 8]);
        assert_eq!(
            TensorOp::SoftmaxLastDim { input: &row }.shape_signature(),
            ShapeSignature::LastDim {
                rows: 1,
                width: 8,
                epsilon: None
            }
        );
        let scale = host_tensor(&device, vec![8], &[1.0; 8]);
        assert_eq!(
            TensorOp::RmsNorm {
                input: &row,
                scale: &scale,
                epsilon: 1e-5
            }
            .shape_signature(),
            ShapeSignature::LastDim {
                rows: 1,
                width: 8,
                epsilon: Some(1e-5)
            }
        );
    }

    #[test]
    fn fp16_is_not_claimed_as_supported() {
        let device = CpuDevice::new();
        let mut storage = device.allocate(MemoryTier::Host, 4).unwrap();
        device.write(storage.as_mut(), 0, &[0; 4]).unwrap();
        let tensor = Tensor::new(storage, vec![2], DType::F16).unwrap();
        let request = ExecutionRequest::new(TensorOp::SoftmaxLastDim { input: &tensor });
        assert_eq!(
            dispatcher().0.plan(&request).unwrap_err(),
            DispatchError::Contract(OpError::UnsupportedDType)
        );
        for support in CPU_OPS {
            assert_ne!(support.dtype, DType::F16);
        }
    }

    #[test]
    fn bf16_is_dispatched_and_executed_by_the_cpu_reference() {
        let backend = CpuReferenceBackend::new();
        let device = backend.device().clone();
        let dispatcher = TensorDispatcher::new(vec![Box::new(backend)]);
        let mut lhs_storage = device.allocate(MemoryTier::Host, 4).unwrap();
        device.write(lhs_storage.as_mut(), 0, &[0; 4]).unwrap();
        let lhs = Tensor::new(lhs_storage, vec![2], DType::BF16).unwrap();
        let rhs = host_tensor(&device, vec![2], &[1.0, 2.0]);
        let mixed = ExecutionRequest::new(TensorOp::Add {
            lhs: &lhs,
            rhs: &rhs,
        });
        assert_eq!(
            dispatcher.plan(&mixed).unwrap_err(),
            DispatchError::Contract(OpError::MixedDType)
        );

        let rhs_bf16 = {
            let mut storage = device.allocate(MemoryTier::Host, 4).unwrap();
            device.write(storage.as_mut(), 0, &[0; 4]).unwrap();
            Tensor::new(storage, vec![2], DType::BF16).unwrap()
        };
        let request = ExecutionRequest::new(TensorOp::Add {
            lhs: &lhs,
            rhs: &rhs_bf16,
        });
        let plan = dispatcher.plan(&request).unwrap();
        assert_eq!(plan.backend, "cpu-reference");
        assert!(plan.reason.contains("BF16"), "{}", plan.reason);
        let output = dispatcher.execute(&request).unwrap();
        assert_eq!(output.layout().dtype(), DType::BF16);
        assert_eq!(output.layout().numel(), 2);
        assert_eq!(output.layout().span_bytes(), 4);
    }

    #[test]
    fn cpu_capabilities_cover_both_dtypes_for_every_operation() {
        // Every operation is declared for both F32 and BF16, with typed
        // exceptions fixed by the contract: `widen` is defined for BF16
        // inputs only (BF16 -> F32 is the sole cross-dtype operation), both
        // routers operate on FP32 scores only, and the GDN references are
        // FP32-tensor contracts (exact-widened activations, FP32 state; the
        // activation rounding precision is an explicit operation parameter,
        // not a tensor dtype).
        let capabilities = CpuReferenceBackend::new().capabilities();
        let single_dtype_ops = [
            (OpKind::Widen, DType::BF16),
            (OpKind::RouterTopK, DType::F32),
            (OpKind::GdnGates, DType::F32),
            (OpKind::CausalConvSilu, DType::F32),
            (OpKind::BlockConvSilu, DType::F32),
            (OpKind::RecurrentCommit, DType::F32),
            (OpKind::BlockPreview, DType::F32),
            (OpKind::RouterTopKClover, DType::F32),
        ];
        assert_eq!(
            capabilities.supported_ops.len(),
            OpKind::ALL.len() * 2 - single_dtype_ops.len()
        );
        for dtype in [DType::F32, DType::BF16] {
            for kind in OpKind::ALL {
                let supports = capabilities.support_for(
                    kind,
                    dtype,
                    MemoryTier::Host,
                    MemoryTier::Host,
                    LayoutRequirement::Contiguous,
                    AliasRule::ReadOnlyInputsFreshOutput,
                );
                if let Some(declared) = single_dtype_ops.iter().find(|(k, _d)| *k == kind) {
                    if dtype == declared.1 {
                        assert!(supports.is_some(), "missing support for {kind} / {dtype:?}");
                    } else {
                        assert!(
                            supports.is_none(),
                            "{kind} must refuse {dtype:?}: it is a typed single-dtype operation"
                        );
                    }
                } else {
                    assert!(supports.is_some(), "missing support for {kind} / {dtype:?}");
                }
            }
        }
    }

    #[test]
    fn clover_signatures_carry_parameters_and_bound_the_cuda_grid_rule() {
        let device = CpuDevice::new();
        let f32_tensor = |shape: Vec<usize>, values: &[f32]| {
            let mut bytes = Vec::new();
            for value in values {
                bytes.extend_from_slice(&value.to_ne_bytes());
            }
            let mut storage = device
                .allocate(MemoryTier::Host, bytes.len() as u64)
                .unwrap();
            device.write(storage.as_mut(), 0, &bytes).unwrap();
            Tensor::new(storage, shape, DType::F32).unwrap()
        };
        assert_eq!(
            TensorOp::GdnGates {
                a: &f32_tensor(vec![4, 2], &[0.0; 8]),
                b: &f32_tensor(vec![4, 2], &[0.0; 8]),
                a_log: &f32_tensor(vec![2], &[0.0; 2]),
                dt_bias: &f32_tensor(vec![2], &[0.0; 2]),
                output_dtype: GdnOutputDType::BF16,
            }
            .shape_signature(),
            ShapeSignature::GdnGates {
                tokens: 4,
                value_heads: 2,
                output_dtype: GdnOutputDType::BF16,
            }
        );
        assert_eq!(
            TensorOp::BlockConvSilu {
                input: &f32_tensor(vec![3, 2], &[0.0; 6]),
                clean_history: &f32_tensor(vec![2, 3], &[0.0; 6]),
                causal_weights: &f32_tensor(vec![2, 4], &[0.0; 8]),
                right_weights: &f32_tensor(vec![2, 3], &[0.0; 6]),
                kernel_width: 4,
                valid: &f32_tensor(vec![3], &[1.0; 3]),
                output_dtype: GdnOutputDType::F32,
            }
            .shape_signature(),
            ShapeSignature::ConvSilu {
                tokens: 3,
                channels: 2,
                kernel_width: 4,
                bidirectional: true,
                output_dtype: GdnOutputDType::F32,
            }
        );
        assert_eq!(
            TensorOp::RouterTopKClover {
                logits: &f32_tensor(vec![6, 4], &[0.0; 24]),
                valid: &f32_tensor(vec![6], &[1.0; 6]),
                batch_size: 3,
                tokens_per_batch: 2,
                top_k: 2,
                coreset_enabled: true,
                coreset_top_p: 0.9,
                preview: true,
            }
            .shape_signature(),
            ShapeSignature::RouterTopKClover {
                rows: 6,
                experts: 4,
                top_k: 2,
                batch_size: 3,
                tokens_per_batch: 2,
                coreset: true,
                coreset_top_p: 0.9,
                preview: true,
            }
        );
        // M11.5: the Clover signatures now carry real CUDA launch grids and
        // kernel constraints. Within-bound shapes carry no grid refusal; a
        // constraint violation is typed `KernelConstraint`, never a silent
        // truncation or fallback.
        let f32 = GdnOutputDType::F32;
        assert_eq!(
            cuda_grid_limit(ShapeSignature::GdnGates {
                tokens: 1_000_000,
                value_heads: 32,
                output_dtype: f32,
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::ConvSilu {
                tokens: 8,
                channels: 5,
                kernel_width: CLOVER_MAX_KERNEL_WIDTH,
                bidirectional: false,
                output_dtype: f32,
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::ConvSilu {
                tokens: 8,
                channels: 5,
                kernel_width: CLOVER_MAX_KERNEL_WIDTH + 1,
                bidirectional: true,
                output_dtype: f32,
            }),
            Some(UnsupportedReason::KernelConstraint {
                constraint: "clover_kernel_width",
                value: CLOVER_MAX_KERNEL_WIDTH + 1,
                maximum: CLOVER_MAX_KERNEL_WIDTH,
            })
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::RecurrentCommit {
                tokens: usize::MAX,
                key_heads: 1,
                value_heads: 1,
                key_dim: CLOVER_MAX_HEAD_DIM,
                value_dim: CLOVER_MAX_HEAD_DIM,
                output_dtype: f32,
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::RecurrentCommit {
                tokens: 1,
                key_heads: 1,
                value_heads: 1,
                key_dim: CLOVER_MAX_HEAD_DIM + 1,
                value_dim: 1,
                output_dtype: f32,
            }),
            Some(UnsupportedReason::KernelConstraint {
                constraint: "clover_head_dim",
                value: CLOVER_MAX_HEAD_DIM + 1,
                maximum: CLOVER_MAX_HEAD_DIM,
            })
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::BlockPreview {
                tokens: CLOVER_MAX_PREVIEW_TOKENS,
                key_heads: 1,
                value_heads: 2,
                key_dim: 128,
                value_dim: 128,
                scale: 1.0,
                output_dtype: f32,
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::BlockPreview {
                tokens: CLOVER_MAX_PREVIEW_TOKENS + 1,
                key_heads: 1,
                value_heads: 2,
                key_dim: 128,
                value_dim: 128,
                scale: 1.0,
                output_dtype: f32,
            }),
            Some(UnsupportedReason::KernelConstraint {
                constraint: "clover_preview_tokens",
                value: CLOVER_MAX_PREVIEW_TOKENS + 1,
                maximum: CLOVER_MAX_PREVIEW_TOKENS,
            })
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::RouterTopKClover {
                rows: 16,
                experts: CLOVER_MAX_EXPERTS,
                top_k: CLOVER_MAX_TOP_K,
                batch_size: 8,
                tokens_per_batch: 2,
                coreset: true,
                coreset_top_p: 0.9,
                preview: true,
            }),
            None
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::RouterTopKClover {
                rows: 16,
                experts: CLOVER_MAX_EXPERTS + 1,
                top_k: 8,
                batch_size: 8,
                tokens_per_batch: 2,
                coreset: true,
                coreset_top_p: 0.9,
                preview: true,
            }),
            Some(UnsupportedReason::KernelConstraint {
                constraint: "clover_experts",
                value: CLOVER_MAX_EXPERTS + 1,
                maximum: CLOVER_MAX_EXPERTS,
            })
        );
        assert_eq!(
            cuda_grid_limit(ShapeSignature::RouterTopKClover {
                rows: 16,
                experts: 256,
                top_k: CLOVER_MAX_TOP_K + 1,
                batch_size: 8,
                tokens_per_batch: 2,
                coreset: true,
                coreset_top_p: 0.9,
                preview: true,
            }),
            Some(UnsupportedReason::KernelConstraint {
                constraint: "clover_top_k",
                value: CLOVER_MAX_TOP_K + 1,
                maximum: CLOVER_MAX_TOP_K,
            })
        );
        // Hardware axis rules stay active alongside the constraints: `Linear`
        // puts tokens on grid.y, which is capped at 65_535.
        assert_eq!(
            cuda_grid_limit(ShapeSignature::Linear {
                tokens: 65_536,
                in_features: 8,
                out_features: 8,
            }),
            Some(UnsupportedReason::LaunchLimit {
                axis: "y",
                blocks: 65_536,
                maximum: CUDA_GRID_Y_MAX,
            })
        );
        // Validation rules: bad dimensions and a degenerate conv history are
        // typed contract errors before any backend is consulted.
        let q = f32_tensor(vec![1, 2, 2], &[0.0; 4]);
        let k = f32_tensor(vec![1, 2, 2], &[0.0; 4]);
        let v = f32_tensor(vec![1, 3, 2], &[0.0; 6]);
        let g = f32_tensor(vec![1, 3], &[0.0; 3]);
        let beta = f32_tensor(vec![1, 3], &[0.0; 3]);
        let valid = f32_tensor(vec![1], &[1.0]);
        let state = f32_tensor(vec![3, 2, 2], &[0.0; 12]);
        let request = ExecutionRequest::new(TensorOp::RecurrentCommit {
            dims: GdnDimensions {
                key_heads: 2,
                value_heads: 3,
                key_dim: 2,
                value_dim: 2,
            },
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            valid: &valid,
            output_dtype: GdnOutputDType::F32,
            state: &state,
        });
        assert_eq!(
            dispatcher().0.plan(&request).unwrap_err(),
            DispatchError::Contract(OpError::InvalidGdnDimensions)
        );
        let input = f32_tensor(vec![2, 2], &[0.0; 4]);
        // A `[2, 2]` history cannot be the `[channels, kernel_width - 1]`
        // conv state of a width-4 kernel: typed shape refusal.
        let history = f32_tensor(vec![2, 2], &[0.0; 4]);
        let weights = f32_tensor(vec![2, 4], &[0.0; 8]);
        let valid = f32_tensor(vec![2], &[1.0; 2]);
        let request = ExecutionRequest::new(TensorOp::CausalConvSilu {
            input: &input,
            history: &history,
            weights: &weights,
            kernel_width: 4,
            valid: &valid,
            output_dtype: GdnOutputDType::F32,
        });
        assert_eq!(
            dispatcher().0.plan(&request).unwrap_err(),
            DispatchError::Contract(OpError::ShapeMismatch)
        );
    }

    fn bf16_host_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[u16]) -> Tensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let mut storage = device
            .allocate(MemoryTier::Host, bytes.len() as u64)
            .unwrap();
        device.write(storage.as_mut(), 0, &bytes).unwrap();
        Tensor::new(storage, shape, DType::BF16).unwrap()
    }

    #[test]
    fn clover_router_requires_fp32_logits_and_valid_flags() {
        let device = CpuDevice::new();
        let logits = host_tensor(&device, vec![1, 2], &[0.25, 0.75]);
        let valid = host_tensor(&device, vec![1], &[1.0]);
        let f32_op = TensorOp::RouterTopKClover {
            logits: &logits,
            valid: &valid,
            batch_size: 1,
            tokens_per_batch: 1,
            top_k: 1,
            coreset_enabled: false,
            coreset_top_p: 1.0,
            preview: false,
        };
        assert!(f32_op.validate().is_ok());

        let bf16_logits = bf16_host_tensor(&device, vec![1, 2], &[0x3e80, 0x3f40]);
        let bf16_logits_op = TensorOp::RouterTopKClover {
            logits: &bf16_logits,
            valid: &valid,
            batch_size: 1,
            tokens_per_batch: 1,
            top_k: 1,
            coreset_enabled: false,
            coreset_top_p: 1.0,
            preview: false,
        };
        assert_eq!(bf16_logits_op.validate(), Err(OpError::UnsupportedDType));

        let bf16_valid = bf16_host_tensor(&device, vec![1], &[0x3f80]);
        let bf16_valid_op = TensorOp::RouterTopKClover {
            logits: &logits,
            valid: &bf16_valid,
            batch_size: 1,
            tokens_per_batch: 1,
            top_k: 1,
            coreset_enabled: false,
            coreset_top_p: 1.0,
            preview: false,
        };
        assert_eq!(bf16_valid_op.validate(), Err(OpError::IndexDTypeMismatch));
    }

    #[test]
    fn contract_rejects_non_contiguous_and_mixed_devices() {
        let first = CpuDevice::new();
        let second = CpuDevice::new();
        let storage = first.allocate(MemoryTier::Host, 40).unwrap();
        let strided = Tensor::with_layout(
            storage,
            crate::TensorLayout::strided(vec![2, 2], vec![3, 1], DType::F32).unwrap(),
            0,
        )
        .unwrap();
        let request = ExecutionRequest::new(TensorOp::SoftmaxLastDim { input: &strided });
        assert_eq!(
            dispatcher().0.plan(&request).unwrap_err(),
            DispatchError::Contract(OpError::NonContiguous)
        );

        let lhs = host_tensor(&first, vec![2], &[1.0, 2.0]);
        let rhs = host_tensor(&second, vec![2], &[3.0, 4.0]);
        let request = ExecutionRequest::new(TensorOp::Add {
            lhs: &lhs,
            rhs: &rhs,
        });
        assert_eq!(
            dispatcher().0.plan(&request).unwrap_err(),
            DispatchError::Contract(OpError::MixedDevices)
        );
    }
}
