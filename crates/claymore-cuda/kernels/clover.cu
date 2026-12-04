/*
 * Claymore M11.5 Clover primitive kernels (F32, plus BF16 for the
 * dtype-preserving activations).
 *
 * This file is the source of truth for
 * crates/claymore-cuda/src/kernels/clover.ptx. Regenerate with (CUDA 13.0 or
 * newer, Blackwell sm_120):
 *
 *   nvcc -arch=compute_120 -code=compute_120 -O3 -ptx -fmad=false \
 *     -o crates/claymore-cuda/src/kernels/clover.ptx \
 *     crates/claymore-cuda/kernels/clover.cu
 *
 * The build never invokes nvcc: the generated PTX is checked in and loaded
 * through the CUDA Driver API at runtime. The M10 PTX modules are frozen and
 * are never regenerated from this file.
 *
 * Numerical policy (identical to the CPU references in
 * claymore-tensor/src/{clover_gdn.rs, clover_router.rs, ops.rs,
 * activations.rs, diffusion.rs}):
 *   - every GDN tensor slot is FP32; the activation rounding precision is an
 *     explicit `output_dtype` parameter (0 = F32, 1 = BF16), never an implicit
 *     cast. A BF16 activation step is evaluated in FP32 and narrowed with the
 *     exact `Bf16::from_f32` rule (`claymore_round_activation`), widened back
 *     into the FP32 slot exactly like the pinned PyTorch path;
 *   - recurrent state stays FP32 everywhere; the commit kernel never mutates
 *     its input state (the committed state is the trailing output region,
 *     matching the dispatch contract);
 *   - every reduction runs in the reference's index order on a single thread;
 *     explicit `fmaf` appears only where the Rust reference uses `mul_add`
 *     (dot products, the value reduction). Sums the reference evaluates as
 *     plain `+=` of rounded products (conv taps, preview accumulation) use
 *     separate multiplies and adds; `-fmad=false` guarantees no contraction;
 *   - NaN and Inf propagate with IEEE semantics: invalid tokens emit zero via
 *     `value * 0.0`, and NaN * 0 stays NaN, matching the reference exactly;
 *   - no FP16 path, no implicit cast, no host fallback.
 *
 * Launch constraints (mirrored as typed refusals in the Rust launch layer and
 * the dispatch capability check; violating them is a refusal, never a
 * miscompute):
 *   - causal conv kernel width <= CLAYMORE_CLOVER_MAX_KERNEL_WIDTH;
 *   - GDN key_dim and value_dim <= CLAYMORE_CLOVER_MAX_HEAD_DIM (1024);
 *   - block-preview tokens <= CLAYMORE_CLOVER_MAX_PREVIEW_TOKENS (1024);
 *   - router experts <= CLAYMORE_CLOVER_MAX_EXPERTS (1024);
 *   - attention key_tokens * 8 bytes of shared memory <= 48 KiB
 *     (key_tokens <= CLAYMORE_CLOVER_MAX_ATTENTION_KEYS = 6144).
 */

#include "clover_math.cuh"

#define CLAYMORE_CLOVER_MAX_KERNEL_WIDTH 8
#define CLAYMORE_CLOVER_MAX_HEAD_DIM 1024
#define CLAYMORE_CLOVER_MAX_PREVIEW_TOKENS 1024
#define CLAYMORE_CLOVER_MAX_EXPERTS 1024
#define CLAYMORE_CLOVER_MAX_ATTENTION_KEYS 6144
#define CLAYMORE_CLOVER_ELEMENTWISE_BLOCK 256

// ---------------------------------------------------------------------------
// GdnGates — decay and update gates from the two projected gate streams.
// Mirrors `clover_gdn::gdn_gates` element for element; elements are
// independent, so no ordering constraint applies.
// Output: packed [tokens, 2 * value_heads] — [0, heads) decay (FP32, never
// rounded), [heads, 2 * heads) beta rounded to the activation dtype.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_gdn_gates_f32(
    const float *__restrict__ a,
    const float *__restrict__ b,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ out,
    uint64_t tokens,
    uint64_t value_heads,
    int32_t output_dtype) {
  const uint64_t numel = tokens * value_heads;
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t token = index / value_heads;
    const uint64_t head = index - token * value_heads;
    const float preactivation = a[index] + dt_bias[head];
    const float magnitude = fabsf(preactivation);
    const float softplus =
        fmaxf(preactivation, 0.0f) + claymore_log1pf(claymore_expf(-magnitude));
    const float decay = -claymore_expf(a_log[head]) * softplus;
    const float beta = claymore_round_activation(claymore_sigmoid_scalar(b[index]),
                                                 output_dtype);
    out[token * 2 * value_heads + head] = decay;
    out[token * 2 * value_heads + value_heads + head] = beta;
  }
}

// ---------------------------------------------------------------------------
// CausalConvSilu — depthwise causal conv + SiLU with explicit state
// transition. One thread per channel; the token loop is sequential, matching
// the reference's history advance (invalid tokens do not advance history).
// Output: flat [tokens * channels + channels * (kernel_width - 1)] — the
// row-major activations, then the row-major next conv history, verbatim.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_causal_conv_silu_f32(
    const float *__restrict__ input,
    const float *__restrict__ history,
    const float *__restrict__ weights,
    const float *__restrict__ valid,
    float *__restrict__ out,
    uint64_t tokens,
    uint64_t channels,
    int32_t kernel_width,
    int32_t output_dtype) {
  const int history_width = kernel_width - 1;
  const uint64_t channel = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) {
    return;
  }
  // Local copy of the conv history; the reference copies the caller's state
  // and mutates only the copy. `window` holds the taps, last entry = current.
  float window[CLAYMORE_CLOVER_MAX_KERNEL_WIDTH];
  for (int tap = 0; tap < history_width; ++tap) {
    window[tap] = history[channel * history_width + tap];
  }
  float *next_history = out + tokens * channels + channel * history_width;
  for (uint64_t token = 0; token < tokens; ++token) {
    const int32_t is_valid = valid[token] != 0.0f;
    const float mask = is_valid ? 1.0f : 0.0f;
    const float current =
        claymore_round_product(input[token * channels + channel], mask, output_dtype);
    window[history_width] = current;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel_width; ++tap) {
      sum += claymore_round_product(window[tap],
                                    weights[channel * kernel_width + tap], output_dtype);
    }
    const float activated = claymore_round_activation(claymore_silu_scalar(sum),
                                                      output_dtype);
    out[token * channels + channel] = claymore_round_product(activated, mask, output_dtype);
    if (is_valid) {
      for (int tap = 0; tap < history_width; ++tap) {
        window[tap] = window[tap + 1];
      }
    }
  }
  // Invalid trailing tokens never advanced the window, so it already holds
  // the next history for valid advances.
  for (int tap = 0; tap < history_width; ++tap) {
    next_history[tap] = window[tap];
  }
}

// ---------------------------------------------------------------------------
// BlockConvSilu — bidirectional block-preview convolution over the clean
// causal history. Threads are independent: the joined window values are
// recomputed from the read-only inputs, and every joined value is a pure
// function of (channel, index), so recomputation is bit-identical to the
// reference's shared `joined` buffer.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_block_conv_silu_f32(
    const float *__restrict__ input,
    const float *__restrict__ clean_history,
    const float *__restrict__ causal_weights,
    const float *__restrict__ right_weights,
    const float *__restrict__ valid,
    float *__restrict__ out,
    uint64_t tokens,
    uint64_t channels,
    int32_t kernel_width,
    int32_t output_dtype) {
  const uint64_t numel = tokens * channels;
  const int history_width = kernel_width - 1;
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t token = index / channels;
    const uint64_t channel = index - token * channels;
    const float mask = valid[token] != 0.0f ? 1.0f : 0.0f;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel_width; ++tap) {
      const int64_t joined_token = (int64_t)token + tap - history_width;
      float joined_value;
      if (joined_token < 0) {
        joined_value = clean_history[channel * history_width + (joined_token + history_width)];
      } else if ((uint64_t)joined_token < tokens) {
        joined_value = claymore_round_product(
            input[(uint64_t)joined_token * channels + channel],
            valid[(uint64_t)joined_token] != 0.0f ? 1.0f : 0.0f,
            output_dtype);
      } else {
        joined_value = 0.0f;  // never read: the causal loop stops at tap < K
      }
      sum += joined_value * causal_weights[channel * kernel_width + tap];
    }
    for (int distance = 1; distance < kernel_width; ++distance) {
      const uint64_t future = token + (uint64_t)distance;
      if (future < tokens) {
        const float future_value = claymore_round_product(
            input[future * channels + channel],
            valid[future] != 0.0f ? 1.0f : 0.0f,
            output_dtype);
        sum += future_value * right_weights[channel * history_width + distance - 1];
      }
    }
    out[index] =
        claymore_round_activation(claymore_silu_scalar(sum) * mask, output_dtype);
  }
}

// ---------------------------------------------------------------------------
// RecurrentCommit — causal delta-rule commit over the FP32 state.
// One block per value head, one thread per value row (value_dim threads).
// Threads own disjoint state rows; the token loop is sequential per row and
// matches the reference's per-row order exactly. q/k normalization runs on
// thread 0 (the reference's `l2_normalize` order is single-thread sequential)
// and is published through shared memory.
// Output: flat [tokens * value_heads * value_dim + value_heads * value_dim *
// key_dim] — the row-major activations, then the committed state. The input
// state is never written.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_recurrent_commit_f32(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ g,
    const float *__restrict__ beta,
    const float *__restrict__ valid,
    const float *__restrict__ state,
    float *__restrict__ out,
    uint64_t tokens,
    uint64_t key_heads,
    uint64_t value_heads,
    uint64_t key_dim,
    uint64_t value_dim,
    int32_t output_dtype,
    float query_scale) {
  extern __shared__ float shared[];
  float *q_norm = shared;                       // key_dim
  float *k_norm = shared + key_dim;             // key_dim
  const uint64_t value_head = blockIdx.x;
  const uint64_t row = threadIdx.x;             // value index within the head
  const uint64_t repeat = value_heads / key_heads;
  const uint64_t key_head = value_head / repeat;
  float *out_state = out + tokens * value_heads * value_dim +
                     (value_head * value_dim + row) * key_dim;
  const float *in_state = state + (value_head * value_dim + row) * key_dim;

  // The thread copies its own state row into the output region once; the
  // token loop then reads and rewrites this private region, so the caller's
  // state stays read-only while invalid tokens keep their row untouched.
  for (uint64_t index = 0; index < key_dim; ++index) {
    out_state[index] = in_state[index];
  }

  for (uint64_t token = 0; token < tokens; ++token) {
    if (threadIdx.x == 0) {
      const uint64_t qk_base = (token * key_heads + key_head) * key_dim;
      float sum = 0.0f;
      for (uint64_t index = 0; index < key_dim; ++index) {
        sum += q[qk_base + index] * q[qk_base + index];
      }
      const float inverse = 1.0f / sqrtf(sum + 1e-6f);
      for (uint64_t index = 0; index < key_dim; ++index) {
        q_norm[index] = q[qk_base + index] * inverse;
      }
      sum = 0.0f;
      for (uint64_t index = 0; index < key_dim; ++index) {
        sum += k[qk_base + index] * k[qk_base + index];
      }
      const float inverse_k = 1.0f / sqrtf(sum + 1e-6f);
      for (uint64_t index = 0; index < key_dim; ++index) {
        k_norm[index] = k[qk_base + index] * inverse_k;
      }
    }
    __syncthreads();

    const int32_t is_valid = valid[token] != 0.0f;
    const float mask = is_valid ? 1.0f : 0.0f;
    const float decay = claymore_expf(g[token * value_heads + value_head]);
    const float beta_value = beta[token * value_heads + value_head];
    const float v_value =
        v[(token * value_heads + value_head) * value_dim + row];

    float remembered = 0.0f;
    for (uint64_t index = 0; index < key_dim; ++index) {
      const float decayed = out_state[index] * decay;
      remembered = fmaf(decayed, k_norm[index], remembered);
    }
    const float delta = (v_value - remembered) * beta_value;

    float queried = 0.0f;
    for (uint64_t index = 0; index < key_dim; ++index) {
      const float current = out_state[index];
      if (is_valid) {
        const float decayed = current * decay + delta * k_norm[index];
        out_state[index] = decayed;
        queried = fmaf(decayed, q_norm[index], queried);
      } else {
        queried = fmaf(current, q_norm[index], queried);
      }
    }
    const float query_value = queried * query_scale * mask;
    out[(token * value_heads + value_head) * value_dim + row] =
        claymore_round_activation(query_value, output_dtype);
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// BlockPreview — read-only bidirectional block preview over a clean FP32
// state. One block per (query token, value head); one thread per value row.
// The reference evaluates, per (query, head): q normalization, the calibrated
// history vector, the local logits (with per-key k normalization), one stable
// softmax over tokens + 1 logits, then a plain-sum value accumulation. The
// single-thread steps run on thread 0 in the reference's index order; the
// per-row steps run on the owning thread. The clean state is never written.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_block_preview_f32(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ g,
    const float *__restrict__ valid,
    const float *__restrict__ clean_state,
    const float *__restrict__ logit_scale,
    const float *__restrict__ history_bias,
    const float *__restrict__ history_c,
    float *__restrict__ out,
    uint64_t tokens,
    uint64_t key_heads,
    uint64_t value_heads,
    uint64_t key_dim,
    uint64_t value_dim,
    int32_t output_dtype,
    float scale) {
  extern __shared__ float shared[];
  float *q_norm = shared;                       // key_dim
  float *k_norm = q_norm + key_dim;             // key_dim
  float *logits = k_norm + key_dim;             // tokens + 1
  float *weights = logits + tokens + 1;         // tokens + 1
  const uint64_t value_head = blockIdx.x;
  const uint64_t query_token = blockIdx.y;
  const uint64_t row = threadIdx.x;             // value index within the head
  const uint64_t repeat = value_heads / key_heads;
  const uint64_t head_of_value = value_head / repeat;

  const int32_t query_valid = valid[query_token] != 0.0f;
  const float query_mask = query_valid ? 1.0f : 0.0f;

  if (threadIdx.x == 0) {
    const uint64_t q_base = (query_token * key_heads + head_of_value) * key_dim;
    float sum = 0.0f;
    for (uint64_t index = 0; index < key_dim; ++index) {
      sum += q[q_base + index] * q[q_base + index];
    }
    const float inverse = 1.0f / sqrtf(sum + 1e-6f);
    for (uint64_t index = 0; index < key_dim; ++index) {
      q_norm[index] = q[q_base + index] * inverse;
    }

    uint64_t valid_count = 0;
    for (uint64_t token = 0; token < tokens; ++token) {
      if (valid[token] != 0.0f) {
        valid_count += 1;
      }
    }
    if (valid_count == 0) {
      valid_count = 1;
    }
    const float block_log_ratio = claymore_logf((float)valid_count / 32.0f);
    const float history_logit =
        history_bias[value_head] + history_c[value_head] * block_log_ratio;

    const float head_logit_scale = logit_scale[value_head];
    for (uint64_t key_token = 0; key_token < tokens; ++key_token) {
      if (valid[key_token] != 0.0f) {
        const uint64_t k_base = (key_token * key_heads + head_of_value) * key_dim;
        float key_sum = 0.0f;
        for (uint64_t index = 0; index < key_dim; ++index) {
          key_sum += k[k_base + index] * k[k_base + index];
        }
        const float key_inverse = 1.0f / sqrtf(key_sum + 1e-6f);
        for (uint64_t index = 0; index < key_dim; ++index) {
          k_norm[index] = k[k_base + index] * key_inverse;
        }
        float score = 0.0f;
        for (uint64_t index = 0; index < key_dim; ++index) {
          score = fmaf(q_norm[index], k_norm[index], score);
        }
        logits[key_token] = score * head_logit_scale;
      } else {
        logits[key_token] = -INFINITY;
      }
    }
    logits[tokens] = history_logit;

    // `clover_gdn::stable_softmax`: fmax-based maximum in index order, all
    // -inf yields exact zeros, else max-shifted `expf` divided by the
    // index-order sum. No NaN special-casing: the reference has none.
    float maximum = -INFINITY;
    for (uint64_t index = 0; index < tokens + 1; ++index) {
      maximum = fmaxf(maximum, logits[index]);
    }
    if (maximum == -INFINITY) {
      for (uint64_t index = 0; index < tokens + 1; ++index) {
        weights[index] = 0.0f;
      }
    } else {
      float denominator = 0.0f;
      for (uint64_t index = 0; index < tokens + 1; ++index) {
        weights[index] = claymore_expf(logits[index] - maximum);
        denominator += weights[index];
      }
      for (uint64_t index = 0; index < tokens + 1; ++index) {
        weights[index] = weights[index] / denominator;
      }
    }
  }
  __syncthreads();

  const float decay = claymore_expf(g[query_token * value_heads + value_head]);
  const float *state_row =
      clean_state + (value_head * value_dim + row) * key_dim;
  float dot_history = 0.0f;
  for (uint64_t index = 0; index < key_dim; ++index) {
    dot_history = fmaf(state_row[index], q_norm[index], dot_history);
  }
  const float history_value = dot_history * scale * decay;

  float local = 0.0f;
  for (uint64_t key_token = 0; key_token < tokens; ++key_token) {
    const float key_mask = valid[key_token] != 0.0f ? 1.0f : 0.0f;
    local += weights[key_token] *
             (v[(key_token * value_heads + value_head) * value_dim + row] * key_mask);
  }
  const float result = weights[tokens] * history_value + local;
  out[(query_token * value_heads + value_head) * value_dim + row] =
      claymore_round_activation(result * query_mask, output_dtype);
}

// ---------------------------------------------------------------------------
// RmsNormSiluGate — GDN RMSNorm with SiLU output gate. The mean square is a
// single-thread FP32 sum in index order (no FMA), as on the CPU; the per-row
// normalization then runs across threads. One final rounding at store.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_rms_norm_silu_gate_f32(
    const float *__restrict__ input,
    const float *__restrict__ scale,
    const float *__restrict__ gate,
    float *__restrict__ out,
    uint64_t rows,
    uint64_t width,
    float epsilon) {
  (void)rows;
  const uint64_t row = blockIdx.x;
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    const float *source = input + row * width;
    float sum = 0.0f;
    for (uint64_t index = 0; index < width; ++index) {
      sum += source[index] * source[index];
    }
    const float mean_square = sum / (float)width;
    inv_rms = 1.0f / sqrtf(mean_square + epsilon);
  }
  __syncthreads();
  for (uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const uint64_t slot = row * width + index;
    const float normalized = input[slot] * inv_rms * scale[index];
    out[slot] = normalized * claymore_silu_scalar(gate[slot]);
  }
}

extern "C" __global__ void claymore_rms_norm_silu_gate_bf16(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ scale,
    const __nv_bfloat16 *__restrict__ gate,
    uint16_t *__restrict__ out,
    uint64_t rows,
    uint64_t width,
    float epsilon) {
  (void)rows;
  const uint64_t row = blockIdx.x;
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    const __nv_bfloat16 *source = input + row * width;
    float sum = 0.0f;
    for (uint64_t index = 0; index < width; ++index) {
      const float value = to_f32(source[index]);
      sum += value * value;
    }
    const float mean_square = sum / (float)width;
    inv_rms = 1.0f / sqrtf(mean_square + epsilon);
  }
  __syncthreads();
  for (uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const uint64_t slot = row * width + index;
    const float normalized = to_f32(input[slot]) * inv_rms * to_f32(scale[index]);
    const float result = normalized * claymore_silu_scalar(to_f32(gate[slot]));
    out[slot] = claymore_bf16_bits_cpu(result);
  }
}

// ---------------------------------------------------------------------------
// SiluMulUp — SwiGLU intermediate: `silu(gate) * up`, one final rounding.
// The activation itself is never intermediate-rounded (unlike Gemma's
// `gelu_mul_up`).
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_silu_mul_up_f32(
    const float *__restrict__ gate,
    const float *__restrict__ up,
    float *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] = claymore_silu_scalar(gate[index]) * up[index];
  }
}

extern "C" __global__ void claymore_silu_mul_up_bf16(
    const __nv_bfloat16 *__restrict__ gate,
    const __nv_bfloat16 *__restrict__ up,
    uint16_t *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] =
        claymore_bf16_bits_cpu(claymore_silu_scalar(to_f32(gate[index])) * to_f32(up[index]));
  }
}

// ---------------------------------------------------------------------------
// RouterTopKClover — natural Clover routing with block coreset.
// One block per batch; all selection orderings are total orders on
// (total_cmp key descending, expert id ascending), so repeated-minimum
// extraction reproduces `stable_descending_order` exactly. Thread 0 performs
// the sequential coreset reduction (per-token softmax, top-k mass, cumulative
// selection) in the reference's token order; every thread then routes its own
// tokens — the per-token pipeline (softmax, mask, top-k, renormalized
// weights) is independent.
// Output: [tokens, 2 * top_k] F32 — columns [0, top_k) the normalized
// weights in selection order, columns [top_k, 2 * top_k) the expert ids as
// exact F32 integers.
// A non-finite total coreset mass (CPU: `InvalidCoresetMass`) cannot abort a
// launch; the kernel emits all-NaN route rows instead, so no plausible
// weights are ever returned for a mass the CPU rejects.
// ---------------------------------------------------------------------------
// Shared-memory layout (dynamic, (4 * experts + 1) floats):
//   selected_mask[experts] | totals[experts] | probabilities[experts]
//   | removed[experts] | status[1]
// status: 0 normal, 1 non-finite coreset mass. A zero coreset mass is NOT an
// error: the reference returns the empty coreset and routes every valid
// token's row fully masked with zero weights, which the all-zero
// selected_mask reproduces exactly. Only a non-finite mass poisons the route
// rows with NaN (a launch cannot abort; NaN is never a plausible route).
// Launch: one block per batch, `CLAYMORE_CLOVER_ELEMENTWISE_BLOCK` threads.
// Per-thread routing scratch (probabilities, effective scores, removed flags,
// selected ids/probabilities) lives in local memory with a compile-time bound
// of CLAYMORE_CLOVER_MAX_EXPERTS / CLAYMORE_CLOVER_MAX_TOP_K, checked on the
// host before launch.
#define CLAYMORE_CLOVER_MAX_TOP_K 64

extern "C" __global__ void claymore_router_top_k_clover_f32(
    const float *__restrict__ logits,
    const float *__restrict__ valid,
    float *__restrict__ out,
    uint64_t tokens_per_batch,
    uint64_t experts,
    int32_t top_k,
    int32_t coreset_enabled,
    float coreset_top_p,
    int32_t preview) {
  extern __shared__ float shared[];
  float *selected_mask = shared;              // experts
  float *totals = selected_mask + experts;    // experts (thread 0)
  float *probabilities = totals + experts;    // experts (thread 0)
  float *removed = probabilities + experts;   // experts (thread 0)
  float *status = removed + experts;          // 1 float
  const uint64_t batch = blockIdx.x;
  const uint64_t first_token = batch * tokens_per_batch;
  const int32_t coreset_active = coreset_enabled != 0 && preview != 0;

  if (threadIdx.x == 0) {
    status[0] = 0.0f;
  }
  if (threadIdx.x == 0 && coreset_active) {
    // Per-expert mass of the top-k probabilities of valid tokens, in the
    // reference's token order (per token: full-row softmax, top-k by the
    // canonical stable descending order over the raw score row).
    for (uint64_t expert = 0; expert < experts; ++expert) {
      totals[expert] = 0.0f;
    }
    for (uint64_t offset = 0; offset < tokens_per_batch; ++offset) {
      const uint64_t token = first_token + offset;
      if (valid[token] == 0.0f) {
        continue;
      }
      const float *row = logits + token * experts;
      float maximum = -INFINITY;
      for (uint64_t expert = 0; expert < experts; ++expert) {
        maximum = fmaxf(maximum, row[expert]);
      }
      float sum = 0.0f;
      for (uint64_t expert = 0; expert < experts; ++expert) {
        probabilities[expert] = claymore_expf(row[expert] - maximum);
        sum += probabilities[expert];
      }
      for (uint64_t expert = 0; expert < experts; ++expert) {
        probabilities[expert] = probabilities[expert] / sum;
        removed[expert] = 0.0f;
      }
      for (int32_t slot = 0; slot < top_k; ++slot) {
        // Repeated argmax by (total_cmp descending, id ascending) over the
        // still-unextracted experts: identical prefix to the reference's
        // full sort followed by truncation, because the comparator is a
        // strict total order.
        int64_t best = -1;
        int32_t best_key = 0;
        for (uint64_t expert = 0; expert < experts; ++expert) {
          if (removed[expert] != 0.0f) {
            continue;
          }
          const int32_t key = claymore_total_cmp_key(row[expert]);
          if (best < 0 || key > best_key || (key == best_key && (int64_t)expert < best)) {
            best = (int64_t)expert;
            best_key = key;
          }
        }
        removed[best] = 1.0f;
        totals[best] += probabilities[best];
      }
    }
    float total_mass = 0.0f;
    for (uint64_t expert = 0; expert < experts; ++expert) {
      total_mass += totals[expert];
    }
    for (uint64_t expert = 0; expert < experts; ++expert) {
      selected_mask[expert] = 0.0f;
    }
    if (isfinite(total_mass) == 0) {
      // CPU: `InvalidCoresetMass`. A launch cannot abort; poison the rows.
      status[0] = 1.0f;
    } else if (total_mass > 0.0f) {
      for (uint64_t expert = 0; expert < experts; ++expert) {
        totals[expert] = totals[expert] / total_mass;
      }
      float cumulative = 0.0f;
      uint64_t selected_count = 0;
      for (uint64_t rank = 0; rank < experts; ++rank) {
        int64_t best = -1;
        int32_t best_key = 0;
        for (uint64_t expert = 0; expert < experts; ++expert) {
          if (selected_mask[expert] == 1.0f) {
            continue;
          }
          const int32_t key = claymore_total_cmp_key(totals[expert]);
          if (best < 0 || key > best_key || (key == best_key && (int64_t)expert < best)) {
            best = (int64_t)expert;
            best_key = key;
          }
        }
        if (cumulative < coreset_top_p || selected_count == 0) {
          selected_mask[best] = 1.0f;
          cumulative += totals[best];
          selected_count += 1;
        } else {
          break;
        }
      }
    }
  }
  __syncthreads();

  if (coreset_active && status[0] != 0.0f) {
    for (uint64_t offset = threadIdx.x; offset < tokens_per_batch; offset += blockDim.x) {
      const uint64_t token = first_token + offset;
      for (int32_t slot = 0; slot < top_k; ++slot) {
        out[token * 2 * top_k + slot] = NAN;
        out[token * 2 * top_k + top_k + slot] = NAN;
      }
    }
    return;
  }

  for (uint64_t offset = threadIdx.x; offset < tokens_per_batch; offset += blockDim.x) {
    const uint64_t token = first_token + offset;
    const float *row = logits + token * experts;
    const int32_t token_valid = valid[token] != 0.0f;

    // Full-row softmax probabilities in the reference's exact order.
    float thread_probabilities[CLAYMORE_CLOVER_MAX_EXPERTS];
    float thread_scores[CLAYMORE_CLOVER_MAX_EXPERTS];
    int32_t thread_removed[CLAYMORE_CLOVER_MAX_EXPERTS];
    int32_t selected_ids[CLAYMORE_CLOVER_MAX_TOP_K];
    float selected_probabilities[CLAYMORE_CLOVER_MAX_TOP_K];

    float maximum = -INFINITY;
    for (uint64_t expert = 0; expert < experts; ++expert) {
      maximum = fmaxf(maximum, row[expert]);
    }
    for (uint64_t expert = 0; expert < experts; ++expert) {
      thread_probabilities[expert] = claymore_expf(row[expert] - maximum);
    }
    float sum = 0.0f;
    for (uint64_t expert = 0; expert < experts; ++expert) {
      sum += thread_probabilities[expert];
    }
    for (uint64_t expert = 0; expert < experts; ++expert) {
      thread_probabilities[expert] = thread_probabilities[expert] / sum;
    }
    for (uint64_t expert = 0; expert < experts; ++expert) {
      thread_removed[expert] = 0;
      // The coreset mask is folded into the routing row only for valid
      // tokens (invalid tokens are deliberately unmasked, like the
      // reference; masked entries remain selectable with probability 0.0).
      if (token_valid && coreset_active && selected_mask[expert] == 0.0f) {
        thread_scores[expert] = -INFINITY;
      } else {
        thread_scores[expert] = row[expert];
      }
    }

    float denominator = 0.0f;
    for (int32_t slot = 0; slot < top_k; ++slot) {
      int64_t best = -1;
      int32_t best_key = 0;
      for (uint64_t expert = 0; expert < experts; ++expert) {
        if (thread_removed[expert] != 0) {
          continue;
        }
        const int32_t key = claymore_total_cmp_key(thread_scores[expert]);
        if (best < 0 || key > best_key || (key == best_key && (int64_t)expert < best)) {
          best = (int64_t)expert;
          best_key = key;
        }
      }
      thread_removed[best] = 1;
      // A coreset-masked entry contributes exactly 0.0 (upstream masks the
      // logits before the softmax); a genuinely -inf logit likewise.
      const float probability =
          thread_scores[best] == -INFINITY ? 0.0f : thread_probabilities[best];
      selected_ids[slot] = (int32_t)best;
      selected_probabilities[slot] = probability;
      denominator += probability;
    }
    const float clamped = fmaxf(denominator, 1e-12f);
    for (int32_t slot = 0; slot < top_k; ++slot) {
      out[token * 2 * top_k + slot] = selected_probabilities[slot] / clamped;
      out[token * 2 * top_k + top_k + slot] = (float)selected_ids[slot];
    }
  }
}

// ---------------------------------------------------------------------------
// RmsNormZeroCentered — Clover zero-centered RMSNorm. The effective scale
// is `1 + weight` in FP32; the row mean square is a plain FP32 sum in index
// order (no FMA), and the output is rounded exactly once at store.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_rms_norm_zero_centered_f32(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    float *__restrict__ out,
    uint64_t rows,
    uint64_t width,
    float epsilon) {
  (void)rows;
  const uint64_t row = blockIdx.x;
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    const float *source = input + row * width;
    float sum = 0.0f;
    for (uint64_t index = 0; index < width; ++index) {
      sum += source[index] * source[index];
    }
    const float mean_square = sum / (float)width;
    inv_rms = 1.0f / sqrtf(mean_square + epsilon);
  }
  __syncthreads();
  for (uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const uint64_t slot = row * width + index;
    const float normalized = input[slot] * inv_rms;
    out[slot] = normalized * (1.0f + weight[index]);
  }
}

extern "C" __global__ void claymore_rms_norm_zero_centered_bf16(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ weight,
    uint16_t *__restrict__ out,
    uint64_t rows,
    uint64_t width,
    float epsilon) {
  (void)rows;
  const uint64_t row = blockIdx.x;
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    const __nv_bfloat16 *source = input + row * width;
    float sum = 0.0f;
    for (uint64_t index = 0; index < width; ++index) {
      const float value = to_f32(source[index]);
      sum += value * value;
    }
    const float mean_square = sum / (float)width;
    inv_rms = 1.0f / sqrtf(mean_square + epsilon);
  }
  __syncthreads();
  for (uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const uint64_t slot = row * width + index;
    const float normalized = to_f32(input[slot]) * inv_rms;
    const float effective = 1.0f + to_f32(weight[index]);
    out[slot] = claymore_bf16_bits_cpu(normalized * effective);
  }
}

// ---------------------------------------------------------------------------
// AttentionOutputGate — `attention * sigmoid(gate)`. The sigmoid is rounded
// to the storage dtype first (the pinned PyTorch execution boundary), then
// the product is rounded once more.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_attention_output_gate_f32(
    const float *__restrict__ attention,
    const float *__restrict__ gate,
    float *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] = attention[index] * claymore_sigmoid_scalar(gate[index]);
  }
}

extern "C" __global__ void claymore_attention_output_gate_bf16(
    const __nv_bfloat16 *__restrict__ attention,
    const __nv_bfloat16 *__restrict__ gate,
    uint16_t *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    const float gate_value =
        claymore_round_bf16(claymore_sigmoid_scalar(to_f32(gate[index])));
    const float result = to_f32(attention[index]) * gate_value;
    out[index] = claymore_bf16_bits_cpu(result);
  }
}

// ---------------------------------------------------------------------------
// Sigmoid — elementwise logistic sigmoid, one final storage-dtype rounding.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_sigmoid_f32(
    const float *__restrict__ input,
    float *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] = claymore_sigmoid_scalar(input[index]);
  }
}

extern "C" __global__ void claymore_sigmoid_bf16(
    const __nv_bfloat16 *__restrict__ input,
    uint16_t *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] = claymore_bf16_bits_cpu(claymore_sigmoid_scalar(to_f32(input[index])));
  }
}

// ---------------------------------------------------------------------------
// Mul — elementwise product of two same-shape, same-dtype tensors, one
// final storage-dtype rounding.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_mul_f32(
    const float *__restrict__ lhs,
    const float *__restrict__ rhs,
    float *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] = lhs[index] * rhs[index];
  }
}

extern "C" __global__ void claymore_mul_bf16(
    const __nv_bfloat16 *__restrict__ lhs,
    const __nv_bfloat16 *__restrict__ rhs,
    uint16_t *__restrict__ out,
    uint64_t numel) {
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < numel;
       index += (uint64_t)gridDim.x * blockDim.x) {
    out[index] = claymore_bf16_bits_cpu(to_f32(lhs[index]) * to_f32(rhs[index]));
  }
}

// ---------------------------------------------------------------------------
// RotaryEmbedPartial — Clover partial RoPE (rotary_dim < head_dim), the
// pinned reference `diffusion::rotary_embed_partial`. One block per head
// column, blocks stride the token axis. The unrotated tail is copied with the
// input's exact bits (the CPU clones the input).
// For BF16, every product is rounded once and every sum/difference is rounded
// once, exactly like the reference's `round` closure.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_rotary_embed_partial_f32(
    const float *__restrict__ input,
    const float *__restrict__ cos_table,
    const float *__restrict__ sin_table,
    float *__restrict__ out,
    uint64_t tokens,
    uint64_t heads,
    uint64_t head_dim,
    uint64_t rotary_dim) {
  const uint64_t head = blockIdx.x;
  if (head >= heads) {
    return;
  }
  const uint64_t half = rotary_dim / 2;
  for (uint64_t token = blockIdx.y; token < tokens; token += gridDim.y) {
    const float *in = input + (token * heads + head) * head_dim;
    float *dst = out + (token * heads + head) * head_dim;
    const float *cos_row = cos_table + token * rotary_dim;
    const float *sin_row = sin_table + token * rotary_dim;
    for (uint64_t pair = threadIdx.x; pair < head_dim; pair += blockDim.x) {
      if (pair >= rotary_dim) {
        dst[pair] = in[pair];  // clone: exact input bits, no rounding
      }
    }
    for (uint64_t pair = threadIdx.x; pair < half; pair += blockDim.x) {
      const float first = in[pair];
      const float second = in[half + pair];
      const float first_cos = cos_row[pair];
      const float first_sin = sin_row[pair];
      const float second_cos = cos_row[half + pair];
      const float second_sin = sin_row[half + pair];
      dst[pair] = first * first_cos - second * first_sin;
      dst[half + pair] = second * second_cos + first * second_sin;
    }
  }
}

extern "C" __global__ void claymore_rotary_embed_partial_bf16(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ cos_table,
    const __nv_bfloat16 *__restrict__ sin_table,
    uint16_t *__restrict__ out,
    uint64_t tokens,
    uint64_t heads,
    uint64_t head_dim,
    uint64_t rotary_dim) {
  const uint64_t head = blockIdx.x;
  if (head >= heads) {
    return;
  }
  const uint64_t half = rotary_dim / 2;
  for (uint64_t token = blockIdx.y; token < tokens; token += gridDim.y) {
    const __nv_bfloat16 *in = input + (token * heads + head) * head_dim;
    uint16_t *dst = out + (token * heads + head) * head_dim;
    const __nv_bfloat16 *cos_row = cos_table + token * rotary_dim;
    const __nv_bfloat16 *sin_row = sin_table + token * rotary_dim;
    for (uint64_t pair = threadIdx.x; pair < head_dim; pair += blockDim.x) {
      if (pair >= rotary_dim) {
        // The reference reads the storage dtype through `Bf16::to_f32`
        // (signaling NaNs are quieted) and re-rounds with `Bf16::from_f32`
        // (NaN -> 0x7FC0). A raw bit clone would keep a signaling payload and
        // diverge, so the tail round-trips through the same conversions.
        dst[pair] = claymore_bf16_bits_cpu(
            claymore_bf16_bits_to_f32_cpu(((const uint16_t *)in)[pair]));
      }
    }
    for (uint64_t pair = threadIdx.x; pair < half; pair += blockDim.x) {
      const float first = to_f32(in[pair]);
      const float second = to_f32(in[half + pair]);
      const float first_cos = to_f32(cos_row[pair]);
      const float first_sin = to_f32(sin_row[pair]);
      const float second_cos = to_f32(cos_row[half + pair]);
      const float second_sin = to_f32(sin_row[half + pair]);
      // round(round(a * cos) - round(b * sin)), per-product rounding.
      const float rounded_first =
          claymore_round_bf16(first * first_cos) - claymore_round_bf16(second * first_sin);
      const float rounded_second =
          claymore_round_bf16(second * second_cos) + claymore_round_bf16(first * second_sin);
      dst[pair] = claymore_bf16_bits_cpu(rounded_first);
      dst[half + pair] = claymore_bf16_bits_cpu(rounded_second);
    }
  }
}

// ---------------------------------------------------------------------------
// Attention with the Clover pinned-reference score policy
// (`diffusion::attention_fp32_scores`): the whole score chain stays FP32 —
// no activation-dtype score is materialized — and only the softmax
// probabilities are rounded to the value dtype before the FP32 value
// reduction. Distinct from the frozen M10 attention kernels, which implement
// the Gemma `MaterializeActivation` policy and must not be repurposed.
// ---------------------------------------------------------------------------
extern "C" __global__ void claymore_attention_fp32_scores_f32(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ mask,
    float *__restrict__ out,
    float scale,
    uint64_t query_tokens,
    uint64_t key_tokens,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    int32_t masked) {
  const uint64_t token = blockIdx.y;
  const uint64_t head = blockIdx.x;
  if (token >= query_tokens || head >= heads) {
    return;
  }
  extern __shared__ float shared[];
  float *scores = shared;                      // key_tokens
  float *probabilities = shared + key_tokens;  // key_tokens
  const uint64_t groups = heads / kv_heads;
  const uint64_t kv_head = head / groups;
  const float *q = query + (token * heads + head) * head_dim;
  const uint64_t tid = threadIdx.x;

  for (uint64_t index = tid; index < key_tokens; index += blockDim.x) {
    const float *k_row = key + (index * kv_heads + kv_head) * head_dim;
    float accumulator = 0.0f;
    for (uint64_t dim = 0; dim < head_dim; ++dim) {
      accumulator = fmaf(q[dim], k_row[dim], accumulator);
    }
    float score = accumulator * scale;
    if (masked && mask != nullptr) {
      score += mask[token * key_tokens + index];
    }
    scores[index] = score;
  }
  __syncthreads();
  if (tid == 0) {
    claymore_softmax_row(scores, probabilities, key_tokens);
  }
  __syncthreads();
  for (uint64_t dim = tid; dim < head_dim; dim += blockDim.x) {
    float accumulator = 0.0f;
    for (uint64_t index = 0; index < key_tokens; ++index) {
      const float *v_row = value + (index * kv_heads + kv_head) * head_dim;
      accumulator = fmaf(probabilities[index], v_row[dim], accumulator);
    }
    out[(token * heads + head) * head_dim + dim] = accumulator;
  }
}

extern "C" __global__ void claymore_attention_fp32_scores_bf16(
    const __nv_bfloat16 *__restrict__ query,
    const __nv_bfloat16 *__restrict__ key,
    const __nv_bfloat16 *__restrict__ value,
    const float *__restrict__ mask,
    uint16_t *__restrict__ out,
    float scale,
    uint64_t query_tokens,
    uint64_t key_tokens,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    int32_t masked) {
  const uint64_t token = blockIdx.y;
  const uint64_t head = blockIdx.x;
  if (token >= query_tokens || head >= heads) {
    return;
  }
  extern __shared__ float shared[];
  float *scores = shared;                      // key_tokens
  float *probabilities = shared + key_tokens;  // key_tokens
  const uint64_t groups = heads / kv_heads;
  const uint64_t kv_head = head / groups;
  const __nv_bfloat16 *q = query + (token * heads + head) * head_dim;
  const uint64_t tid = threadIdx.x;

  // Scores stay FP32: the product chain and the mask addition never narrow
  // to BF16 (this is the entire difference from the M10 kernel).
  for (uint64_t index = tid; index < key_tokens; index += blockDim.x) {
    const __nv_bfloat16 *k_row = key + (index * kv_heads + kv_head) * head_dim;
    float accumulator = 0.0f;
    for (uint64_t dim = 0; dim < head_dim; ++dim) {
      accumulator = fmaf(to_f32(q[dim]), to_f32(k_row[dim]), accumulator);
    }
    float score = accumulator * scale;
    if (masked && mask != nullptr) {
      score += mask[token * key_tokens + index];
    }
    scores[index] = score;
  }
  __syncthreads();
  if (tid == 0) {
    claymore_softmax_row(scores, probabilities, key_tokens);
    // The pinned reference narrows each probability to BF16 (with the CPU
    // NaN rule) before the value reduction.
    for (uint64_t index = 0; index < key_tokens; ++index) {
      probabilities[index] = claymore_round_bf16(probabilities[index]);
    }
  }
  __syncthreads();
  for (uint64_t dim = tid; dim < head_dim; dim += blockDim.x) {
    float accumulator = 0.0f;
    for (uint64_t index = 0; index < key_tokens; ++index) {
      const __nv_bfloat16 *v_row = value + (index * kv_heads + kv_head) * head_dim;
      accumulator = fmaf(probabilities[index], to_f32(v_row[dim]), accumulator);
    }
    out[(token * heads + head) * head_dim + dim] = claymore_bf16_bits_cpu(accumulator);
  }
}
