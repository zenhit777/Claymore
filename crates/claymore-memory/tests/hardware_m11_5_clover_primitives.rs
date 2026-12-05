//! Hardware differential validation of the M11.5 and M11.6 Clover operations.
//!
//! These tests require a real NVIDIA driver and device. They are ignored by
//! default so CI stays hardware-independent. Run them with:
//!
//! ```text
//! RUSTFLAGS="-L native=/usr/lib/wsl/lib" \
//! LD_LIBRARY_PATH=/usr/lib/wsl/lib \
//! cargo test -p claymore-memory --features cuda-driver \
//!   --test hardware_m11_5_clover_primitives -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! M11.5 and M11.6 declare the differential tolerance BEFORE the campaign: every Clover
//! op must match the CPU reference bit-exact (0 ULP) for every FP32 output
//! word that is not NaN; where both sides are NaN the comparison requires
//! NaN-on-both-sides and discloses the count (payload/sign not compared —
//! IEEE 754-2019 §6.2 leaves the sign and payload of a propagated FP32 NaN
//! unspecified, and CPU-Rust versus CUDA genuinely differ for identical
//! arithmetic, observed 0xFFC00000 vs 0x7FC00000, so no FP32 NaN payload is
//! pinnable); BF16 outputs compare strict including their raw bits (both sides
//! canonicalize NaN to 0x7FC0, so no exception is needed anywhere);
//! NaN-vs-number remains a hard failure everywhere, and `+0.0`/`-0.0` stay
//! distinct. The CUDA kernels are byte-exact ports of the same glibc-2.39
//! libm paths (`claymore_math.cuh`/`clover_math.cuh`) and reduction orders;
//! any deviation is a defect to root-cause, never a tolerance to widen.
//! Non-finite behaviour: inf/nan inputs must produce bit-identical results
//! (`claymore_expf` special cases + exact-RNE bf16 NaN->0x7FC0 rule); the
//! `logf` port is glibc-faithful, which makes `block_preview` bit-exact by
//! construction.
//!
//! Comparison mechanics: every value on both sides is reduced to a raw bit
//! pattern before comparison. FP32 output regions go through
//! `common::assert_bits_eq` (strict word equality except NaN-on-both-sides,
//! with the count disclosed on stdout per comparison); BF16-dtype output
//! regions go through `common::assert_bf16_words_eq`, which is strict with no
//! exception. Storage-dtype-preserving operations (`RmsNormSiluGate`, `SiluMulUp`, partial
//! RoPE, FP32-score attention, zero-centered RMSNorm, attention output gate,
//! sigmoid and multiplication) support BF16 as well as F32 where declared;
//! the GDN and router outputs are FP32 tensors by contract (a GDN
//! `GdnOutputDType::BF16` rounding is materialized as an exact-widened FP32
//! word) and are compared as 32-bit words.
//!
//! Feature gating: the test target is registered with
//! `required-features = ["cuda-driver"]` exactly like the M8/M10 hardware
//! files, so a default `cargo test --workspace --all-targets` never compiles
//! it against the driver and CI stays hardware-independent. Inside the file,
//! each CUDA test creates a `CudaTensorMemory` (hence a CUDA context) and is
//! additionally `#[ignore]`d, so even a driver-enabled run executes them only
//! through the explicit recipe above. The single exception is
//! `hw_m11_5_10_refusals_without_gpu`: it needs no driver at all (dispatch
//! refusals against a test-local `DeviceKind::Cuda` backend), so it is not
//! `#[ignore]`d and the CI `cuda-driver` stub job executes it on every run.

#[cfg(feature = "cuda-driver")]
mod cuda {
    use claymore_core::MemoryTier;
    use claymore_device::{CpuDevice, DType, Device};
    use claymore_memory::CUDA_BACKEND_NAME;
    use claymore_tensor::{
        attention_fp32_scores, attention_output_gate, block_conv_silu, block_preview,
        causal_conv_silu, gdn_gates, mul, recurrent_commit, rms_norm_silu_gate,
        rms_norm_zero_centered, rotary_embed_partial, router_top_k_clover, sigmoid, silu_mul_up,
        Bf16, CpuReferenceBackend, ExecutionRequest, GdnDimensions, GdnOutputDType, Tensor,
        TensorDispatcher, TensorLayout, TensorOp,
    };

    /// Epsilon for every `RmsNormSiluGate` case: the contract's reference
    /// epsilon, never re-tuned per shape.
    const RMS_EPSILON: f32 = 1.0e-6;

    /// Deterministic ramp with no RNG: the CPU reference and the device always
    /// see byte-identical inputs, and a failure is reproducible word for word.
    fn ramp(index: usize, period: usize, scale: f32) -> f32 {
        let centre = (period - 1) as f32 / 2.0;
        ((index % period) as f32 - centre) * scale
    }

    /// Validity flags in the contract's F32 encoding: a non-zero flag marks a
    /// valid token.
    fn flag_values(valid: &[bool]) -> Vec<f32> {
        valid
            .iter()
            .map(|is_valid| if *is_valid { 1.0 } else { 0.0 })
            .collect()
    }

    /// Raw 32-bit patterns of an F32 reference region.
    fn f32_words(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Inverse of [`f32_words`], used to feed a device-produced region (for
    /// example a committed conv history) back into the next launch.
    fn f32_from_words(words: &[u32]) -> Vec<f32> {
        words.iter().map(|word| f32::from_bits(*word)).collect()
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_01_gdn_gates() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for &(tokens, heads) in &[(1usize, 1usize), (3, 2), (131, 32)] {
            let values = tokens * heads;
            // `a` drives the softplus: a large negative pre-activation
            // underflows `expf(-|x|)` to exactly 0 (so softplus is 0 and the
            // decay keeps the sign of `-exp(a_log) * 0`), `f32::MIN` exercises
            // the widest finite magnitude, and 1e30 saturates the linear term.
            let a: Vec<f32> = (0..values)
                .map(|index| match index % 8 {
                    0 => -1.0e4,
                    1 => f32::MIN,
                    2 => 1.0e30,
                    3 => -0.75,
                    4 => 0.0,
                    5 => -1.0e-30,
                    6 => 120.0,
                    _ => ramp(index, 37, 0.125),
                })
                .collect();
            // `b` drives the beta sigmoid: both infinities and a NaN are
            // pinned by `sigmoid_scalar`'s explicit special cases.
            let b: Vec<f32> = (0..values)
                .map(|index| match index % 6 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    3 => 88.0,
                    4 => -88.0,
                    _ => ramp(index + 5, 29, 0.5),
                })
                .collect();
            // `a_log` overflows `expf` to +inf, and the negative infinity
            // column makes the decay exactly `-0.0` for a positive softplus.
            let a_log: Vec<f32> = (0..heads)
                .map(|head| match head % 4 {
                    0 => 90.0,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => -0.25 * head as f32,
                })
                .collect();
            let dt_bias: Vec<f32> = (0..heads).map(|head| ramp(head + 3, 11, 0.25)).collect();

            for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                let (decay, beta) =
                    gdn_gates(&a, &b, &a_log, &dt_bias, tokens, heads, output_dtype).unwrap();
                // The packed contract: per token, the FP32 decay columns then
                // the activation-dtype-rounded beta columns.
                let mut expected: Vec<f32> = Vec::with_capacity(2 * values);
                for token in 0..tokens {
                    expected.extend_from_slice(&decay[token * heads..(token + 1) * heads]);
                    expected.extend_from_slice(&beta[token * heads..(token + 1) * heads]);
                }

                let a_device = memory.upload_f32(vec![tokens, heads], &a).unwrap();
                let b_device = memory.upload_f32(vec![tokens, heads], &b).unwrap();
                let a_log_device = memory.upload_f32(vec![heads], &a_log).unwrap();
                let dt_bias_device = memory.upload_f32(vec![heads], &dt_bias).unwrap();
                let words = common::run_f32(
                    &memory,
                    &dispatcher,
                    TensorOp::GdnGates {
                        a: &a_device,
                        b: &b_device,
                        a_log: &a_log_device,
                        dt_bias: &dt_bias_device,
                        output_dtype,
                    },
                );
                common::assert_bits_eq(
                    &words,
                    &f32_words(&expected),
                    &format!("gdn_gates tokens={tokens} heads={heads} dtype={output_dtype:?}"),
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_02_causal_conv_silu() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        const CHANNELS: usize = 5;
        for kernel_width in [1usize, 2, 4, 8] {
            let history_width = kernel_width - 1;
            let weights: Vec<f32> = (0..CHANNELS * kernel_width)
                .map(|index| ramp(index + 2, 13, 0.125) + 0.0625)
                .collect();

            for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                // (a) one call whose trailing tokens are invalid: the invalid
                // rows are masked and must not advance the conv history.
                let tokens = 6usize;
                let input: Vec<f32> = (0..tokens * CHANNELS)
                    .map(|index| ramp(index, 17, 0.25) + 0.03125)
                    .collect();
                let valid = vec![true, true, true, true, false, false];
                let history: Vec<f32> = if history_width == 0 {
                    // The contract carries the zero-length state of
                    // kernel_width == 1 as a degenerate one-element tensor.
                    vec![0.0]
                } else {
                    (0..CHANNELS * history_width)
                        .map(|index| ramp(index + 7, 7, 0.5))
                        .collect()
                };
                let history_region = &history[..CHANNELS * history_width];

                let (output, next_history) = causal_conv_silu(
                    &input,
                    tokens,
                    CHANNELS,
                    history_region,
                    &weights,
                    kernel_width,
                    &valid,
                    output_dtype,
                )
                .unwrap();
                let mut expected = output;
                expected.extend_from_slice(&next_history);

                let words = common::run_f32(
                    &memory,
                    &dispatcher,
                    TensorOp::CausalConvSilu {
                        input: &memory.upload_f32(vec![tokens, CHANNELS], &input).unwrap(),
                        history: &memory
                            .upload_f32(history_shape(CHANNELS, kernel_width), &history)
                            .unwrap(),
                        weights: &memory
                            .upload_f32(vec![CHANNELS, kernel_width], &weights)
                            .unwrap(),
                        kernel_width,
                        valid: &memory
                            .upload_f32(vec![tokens], &flag_values(&valid))
                            .unwrap(),
                        output_dtype,
                    },
                );
                common::assert_bits_eq(
                    &words,
                    &f32_words(&expected),
                    &format!(
                        "causal_conv_silu single-call tokens={tokens} kernel_width={kernel_width} dtype={output_dtype:?}"
                    ),
                );

                // (b) streaming continuation: 4 tokens then 6 tokens, with the
                // second launch reading the history region the first launch
                // committed, must equal one 10-token call bit-for-bit.
                let split = 4usize;
                let total = 10usize;
                let long_input: Vec<f32> = (0..total * CHANNELS)
                    .map(|index| ramp(index + 3, 19, 0.375) - 0.0625)
                    .collect();
                let long_valid = vec![true, true, true, true, true, true, true, true, false, false];
                let zero_history: Vec<f32> = vec![0.0; history.len()];
                let zero_region = &zero_history[..CHANNELS * history_width];

                let (long_output, long_history) = causal_conv_silu(
                    &long_input,
                    total,
                    CHANNELS,
                    zero_region,
                    &weights,
                    kernel_width,
                    &long_valid,
                    output_dtype,
                )
                .unwrap();
                let (first_output, first_history) = causal_conv_silu(
                    &long_input[..split * CHANNELS],
                    split,
                    CHANNELS,
                    zero_region,
                    &weights,
                    kernel_width,
                    &long_valid[..split],
                    output_dtype,
                )
                .unwrap();
                let (second_output, second_history) = causal_conv_silu(
                    &long_input[split * CHANNELS..],
                    total - split,
                    CHANNELS,
                    &first_history,
                    &weights,
                    kernel_width,
                    &long_valid[split..],
                    output_dtype,
                )
                .unwrap();

                let long_words = common::run_f32(
                    &memory,
                    &dispatcher,
                    TensorOp::CausalConvSilu {
                        input: &memory
                            .upload_f32(vec![total, CHANNELS], &long_input)
                            .unwrap(),
                        history: &memory
                            .upload_f32(history_shape(CHANNELS, kernel_width), &zero_history)
                            .unwrap(),
                        weights: &memory
                            .upload_f32(vec![CHANNELS, kernel_width], &weights)
                            .unwrap(),
                        kernel_width,
                        valid: &memory
                            .upload_f32(vec![total], &flag_values(&long_valid))
                            .unwrap(),
                        output_dtype,
                    },
                );
                let mut long_expected = long_output;
                long_expected.extend_from_slice(&long_history);
                common::assert_bits_eq(
                    &long_words,
                    &f32_words(&long_expected),
                    &format!(
                        "causal_conv_silu one-call tokens={total} kernel_width={kernel_width} dtype={output_dtype:?}"
                    ),
                );

                let first_words = common::run_f32(
                    &memory,
                    &dispatcher,
                    TensorOp::CausalConvSilu {
                        input: &memory
                            .upload_f32(vec![split, CHANNELS], &long_input[..split * CHANNELS])
                            .unwrap(),
                        history: &memory
                            .upload_f32(history_shape(CHANNELS, kernel_width), &zero_history)
                            .unwrap(),
                        weights: &memory
                            .upload_f32(vec![CHANNELS, kernel_width], &weights)
                            .unwrap(),
                        kernel_width,
                        valid: &memory
                            .upload_f32(vec![split], &flag_values(&long_valid[..split]))
                            .unwrap(),
                        output_dtype,
                    },
                );
                let mut first_expected = first_output;
                first_expected.extend_from_slice(&first_history);
                common::assert_bits_eq(
                    &first_words,
                    &f32_words(&first_expected),
                    &format!(
                        "causal_conv_silu segment 1 tokens={split} kernel_width={kernel_width} dtype={output_dtype:?}"
                    ),
                );

                // The second launch consumes the history the first launch
                // committed on the device, exactly as a streaming decode loop
                // does: the slice is the trailing `channels * (K - 1)` words.
                let device_history = if history_width == 0 {
                    vec![0.0]
                } else {
                    f32_from_words(
                        &first_words[split * CHANNELS..split * CHANNELS + CHANNELS * history_width],
                    )
                };
                let second_words = common::run_f32(
                    &memory,
                    &dispatcher,
                    TensorOp::CausalConvSilu {
                        input: &memory
                            .upload_f32(
                                vec![total - split, CHANNELS],
                                &long_input[split * CHANNELS..],
                            )
                            .unwrap(),
                        history: &memory
                            .upload_f32(history_shape(CHANNELS, kernel_width), &device_history)
                            .unwrap(),
                        weights: &memory
                            .upload_f32(vec![CHANNELS, kernel_width], &weights)
                            .unwrap(),
                        kernel_width,
                        valid: &memory
                            .upload_f32(vec![total - split], &flag_values(&long_valid[split..]))
                            .unwrap(),
                        output_dtype,
                    },
                );
                let mut second_expected = second_output;
                second_expected.extend_from_slice(&second_history);
                common::assert_bits_eq(
                    &second_words,
                    &f32_words(&second_expected),
                    &format!(
                        "causal_conv_silu segment 2 tokens={} kernel_width={kernel_width} dtype={output_dtype:?}",
                        total - split
                    ),
                );

                // Continuation equivalence with the single long call: the
                // concatenated activations and the final conv state.
                let mut continued = first_words[..split * CHANNELS].to_vec();
                continued.extend_from_slice(&second_words[..(total - split) * CHANNELS]);
                common::assert_bits_eq(
                    &continued,
                    &long_words[..total * CHANNELS],
                    &format!(
                        "causal_conv_silu continuation tokens={total} kernel_width={kernel_width} dtype={output_dtype:?}"
                    ),
                );
                if history_width > 0 {
                    let state_len = CHANNELS * history_width;
                    common::assert_bits_eq(
                        &second_words[second_words.len() - state_len..],
                        &long_words[long_words.len() - state_len..],
                        &format!(
                            "causal_conv_silu committed history kernel_width={kernel_width} dtype={output_dtype:?}"
                        ),
                    );
                }
            }
        }
    }

    /// Contract history shape: `[channels, kernel_width - 1]`, or the
    /// degenerate one-element rank-1 tensor when `kernel_width == 1`.
    fn history_shape(channels: usize, kernel_width: usize) -> Vec<usize> {
        if kernel_width == 1 {
            vec![1]
        } else {
            vec![channels, kernel_width - 1]
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_03_block_conv_silu() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        const CHANNELS: usize = 3;
        const TOKENS: usize = 6;
        const KERNEL_WIDTH: usize = 4;
        let clean_history: Vec<f32> = (0..CHANNELS * (KERNEL_WIDTH - 1))
            .map(|index| ramp(index + 5, 11, 0.25))
            .collect();
        let causal_weights: Vec<f32> = (0..CHANNELS * KERNEL_WIDTH)
            .map(|index| ramp(index, 13, 0.125) + 0.1875)
            .collect();
        let right_weights: Vec<f32> = (0..CHANNELS * (KERNEL_WIDTH - 1))
            .map(|index| ramp(index + 9, 7, 0.125) - 0.0625)
            .collect();
        // An infinite input value sitting on an invalid row: `inf * 0` is NaN,
        // and that NaN reaches the right-context taps of earlier valid rows.
        let mut input: Vec<f32> = (0..TOKENS * CHANNELS)
            .map(|index| ramp(index + 2, 17, 0.3125) + 0.0625)
            .collect();
        input[2 * CHANNELS + 1] = f32::INFINITY;
        input[4 * CHANNELS] = f32::NEG_INFINITY;
        let valid = vec![true, true, false, true, false, true];

        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let expected = block_conv_silu(
                &input,
                TOKENS,
                CHANNELS,
                &clean_history,
                &causal_weights,
                &right_weights,
                KERNEL_WIDTH,
                &valid,
                output_dtype,
            )
            .unwrap();
            let words = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::BlockConvSilu {
                    input: &memory.upload_f32(vec![TOKENS, CHANNELS], &input).unwrap(),
                    clean_history: &memory
                        .upload_f32(vec![CHANNELS, KERNEL_WIDTH - 1], &clean_history)
                        .unwrap(),
                    causal_weights: &memory
                        .upload_f32(vec![CHANNELS, KERNEL_WIDTH], &causal_weights)
                        .unwrap(),
                    right_weights: &memory
                        .upload_f32(vec![CHANNELS, KERNEL_WIDTH - 1], &right_weights)
                        .unwrap(),
                    kernel_width: KERNEL_WIDTH,
                    valid: &memory
                        .upload_f32(vec![TOKENS], &flag_values(&valid))
                        .unwrap(),
                    output_dtype,
                },
            );
            common::assert_bits_eq(
                &words,
                &f32_words(&expected),
                &format!(
                    "block_conv_silu channels={CHANNELS} tokens={TOKENS} dtype={output_dtype:?}"
                ),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_04_recurrent_commit() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        const TOKENS: usize = 9;
        const DIMS: [GdnDimensions; 2] = [
            GdnDimensions {
                key_heads: 2,
                value_heads: 4,
                key_dim: 8,
                value_dim: 3,
            },
            GdnDimensions {
                key_heads: 1,
                value_heads: 2,
                key_dim: 3,
                value_dim: 2,
            },
        ];
        // Every third token is invalid: its activation row is masked and the
        // recurrent state must stay exactly as it was.
        let valid: Vec<bool> = (0..TOKENS).map(|token| token % 3 != 2).collect();

        for dims in DIMS {
            let q: Vec<f32> = (0..TOKENS * dims.key_heads * dims.key_dim)
                .map(|index| ramp(index + 4, 23, 0.125) + 0.25)
                .collect();
            let k: Vec<f32> = (0..TOKENS * dims.key_heads * dims.key_dim)
                .map(|index| ramp(index + 11, 19, 0.1875) - 0.125)
                .collect();
            let v: Vec<f32> = (0..TOKENS * dims.value_heads * dims.value_dim)
                .map(|index| ramp(index + 6, 13, 0.3125))
                .collect();
            // `g` covers the decay extremes: `expf(200.0)` is +inf, a very
            // negative gate flushes the state to 0, and one NaN gate must
            // propagate to the activation row and the committed state.
            let g: Vec<f32> = (0..TOKENS * dims.value_heads)
                .map(|index| match index % 7 {
                    0 => 200.0,
                    1 => -200.0,
                    2 => f32::NAN,
                    _ => ramp(index, 11, 0.5),
                })
                .collect();
            let beta: Vec<f32> = (0..TOKENS * dims.value_heads)
                .map(|index| match index % 5 {
                    0 => f32::NAN,
                    1 => 1.0,
                    2 => 0.0,
                    _ => ramp(index + 3, 17, 0.0625) + 0.5,
                })
                .collect();
            let state: Vec<f32> = (0..dims.value_heads * dims.value_dim * dims.key_dim)
                .map(|index| ramp(index + 8, 17, 0.0625) - 0.03125)
                .collect();

            for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                // The reference mutates its state slice in place and returns
                // only the activations; the dispatch contract returns one flat
                // buffer: activations first, then the committed FP32 state.
                let mut next_state = state.clone();
                let activations = recurrent_commit(
                    dims,
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    &valid,
                    output_dtype,
                    &mut next_state,
                )
                .unwrap();

                let words = common::run_f32(
                    &memory,
                    &dispatcher,
                    TensorOp::RecurrentCommit {
                        dims,
                        q: &memory
                            .upload_f32(vec![TOKENS, dims.key_heads, dims.key_dim], &q)
                            .unwrap(),
                        k: &memory
                            .upload_f32(vec![TOKENS, dims.key_heads, dims.key_dim], &k)
                            .unwrap(),
                        v: &memory
                            .upload_f32(vec![TOKENS, dims.value_heads, dims.value_dim], &v)
                            .unwrap(),
                        g: &memory
                            .upload_f32(vec![TOKENS, dims.value_heads], &g)
                            .unwrap(),
                        beta: &memory
                            .upload_f32(vec![TOKENS, dims.value_heads], &beta)
                            .unwrap(),
                        valid: &memory
                            .upload_f32(vec![TOKENS], &flag_values(&valid))
                            .unwrap(),
                        output_dtype,
                        state: &memory
                            .upload_f32(
                                vec![dims.value_heads, dims.value_dim, dims.key_dim],
                                &state,
                            )
                            .unwrap(),
                    },
                );
                let label = format!(
                    "recurrent_commit dims={:?} dtype={output_dtype:?}",
                    (
                        dims.key_heads,
                        dims.value_heads,
                        dims.key_dim,
                        dims.value_dim
                    )
                );
                let activations_len = TOKENS * dims.value_heads * dims.value_dim;
                assert_eq!(
                    words.len(),
                    activations_len + dims.value_heads * dims.value_dim * dims.key_dim,
                    "{label}: flat output length"
                );
                common::assert_bits_eq(
                    &words[..activations_len],
                    &f32_words(&activations),
                    &format!("{label}: activations region"),
                );
                common::assert_bits_eq(
                    &words[activations_len..],
                    &f32_words(&next_state),
                    &format!("{label}: committed state region"),
                );
            }
        }
    }

    /// GDN recurrent-STATE prefix continuation at realistic scale: a
    /// 128-token prefix commits its state on the device, and the very next
    /// launch consumes *that* device-produced state — the flat output's
    /// trailing `[value_heads, value_dim, key_dim]` region, converted from the
    /// downloaded words into a fresh VRAM tensor, with no host re-derivation
    /// and no re-upload of any CPU-side state — to commit 12 more tokens with
    /// invalid tokens mixed in. Both the continuation activations and the
    /// final state must match one single 140-token CPU reference run word for
    /// word under the NaN policy declared in the file header. Inputs are
    /// finite and ramp-deterministic, so a mismatch can only be a
    /// reduction-order or state-handling defect, never a non-finite edge case.
    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_11_recurrent_commit_128_prefix_continuation() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        const PREFIX: usize = 128;
        const EXTRA: usize = 12;
        const TOTAL: usize = PREFIX + EXTRA;
        let dims = GdnDimensions {
            key_heads: 2,
            value_heads: 4,
            key_dim: 64,
            value_dim: 64,
        };
        let activations_len = |tokens: usize| tokens * dims.value_heads * dims.value_dim;
        let state_len = dims.value_heads * dims.value_dim * dims.key_dim;
        let qk_prefix_len = PREFIX * dims.key_heads * dims.key_dim;
        let gate_prefix_len = PREFIX * dims.value_heads;

        let q: Vec<f32> = (0..TOTAL * dims.key_heads * dims.key_dim)
            .map(|index| ramp(index + 4, 23, 0.125) + 0.25)
            .collect();
        let k: Vec<f32> = (0..TOTAL * dims.key_heads * dims.key_dim)
            .map(|index| ramp(index + 11, 19, 0.1875) - 0.125)
            .collect();
        let v: Vec<f32> = (0..TOTAL * dims.value_heads * dims.value_dim)
            .map(|index| ramp(index + 6, 13, 0.3125))
            .collect();
        let g: Vec<f32> = (0..TOTAL * dims.value_heads)
            .map(|index| ramp(index, 11, 0.25))
            .collect();
        let beta: Vec<f32> = (0..TOTAL * dims.value_heads)
            .map(|index| match index % 5 {
                0 => 0.0,
                1 => 1.0,
                _ => ramp(index + 3, 17, 0.0625) + 0.5,
            })
            .collect();
        let clean_state: Vec<f32> = (0..state_len)
            .map(|index| ramp(index + 8, 17, 0.0625) - 0.03125)
            .collect();
        // The prefix is entirely valid; the continuation mixes invalid tokens,
        // which must leave the recurrent state untouched for those tokens.
        let mut valid = vec![true; TOTAL];
        for index in 0..EXTRA {
            valid[PREFIX + index] = index % 4 != 1;
        }

        // One single CPU reference over the whole 140-token sequence: it
        // supplies both the prefix activations and the continuation's expected
        // activations and final state.
        let mut cpu_final_state = clean_state.clone();
        let cpu_activations = recurrent_commit(
            dims,
            &q,
            &k,
            &v,
            &g,
            &beta,
            &valid,
            GdnOutputDType::F32,
            &mut cpu_final_state,
        )
        .unwrap();

        // Launch 1: the 128-token prefix from the clean state.
        let prefix_words = common::run_f32(
            &memory,
            &dispatcher,
            TensorOp::RecurrentCommit {
                dims,
                q: &memory
                    .upload_f32(
                        vec![PREFIX, dims.key_heads, dims.key_dim],
                        &q[..qk_prefix_len],
                    )
                    .unwrap(),
                k: &memory
                    .upload_f32(
                        vec![PREFIX, dims.key_heads, dims.key_dim],
                        &k[..qk_prefix_len],
                    )
                    .unwrap(),
                v: &memory
                    .upload_f32(
                        vec![PREFIX, dims.value_heads, dims.value_dim],
                        &v[..activations_len(PREFIX)],
                    )
                    .unwrap(),
                g: &memory
                    .upload_f32(vec![PREFIX, dims.value_heads], &g[..gate_prefix_len])
                    .unwrap(),
                beta: &memory
                    .upload_f32(vec![PREFIX, dims.value_heads], &beta[..gate_prefix_len])
                    .unwrap(),
                valid: &memory
                    .upload_f32(vec![PREFIX], &flag_values(&valid[..PREFIX]))
                    .unwrap(),
                output_dtype: GdnOutputDType::F32,
                state: &memory
                    .upload_f32(
                        vec![dims.value_heads, dims.value_dim, dims.key_dim],
                        &clean_state,
                    )
                    .unwrap(),
            },
        );
        assert_eq!(
            prefix_words.len(),
            activations_len(PREFIX) + state_len,
            "recurrent_commit 128-token prefix: flat output length"
        );
        common::assert_bits_eq(
            &prefix_words[..activations_len(PREFIX)],
            &f32_words(&cpu_activations[..activations_len(PREFIX)]),
            "recurrent_commit 128-token prefix: activations region",
        );

        // The continuation consumes the state region this launch committed:
        // raw device words become the exact FP32 values that seed launch 2.
        let device_state = f32_from_words(&prefix_words[activations_len(PREFIX)..]);
        assert_eq!(
            device_state.len(),
            state_len,
            "recurrent_commit 128-token prefix: committed state region length"
        );

        // Launch 2: 12 further tokens on the device-produced state.
        let second_words = common::run_f32(
            &memory,
            &dispatcher,
            TensorOp::RecurrentCommit {
                dims,
                q: &memory
                    .upload_f32(
                        vec![EXTRA, dims.key_heads, dims.key_dim],
                        &q[qk_prefix_len..],
                    )
                    .unwrap(),
                k: &memory
                    .upload_f32(
                        vec![EXTRA, dims.key_heads, dims.key_dim],
                        &k[qk_prefix_len..],
                    )
                    .unwrap(),
                v: &memory
                    .upload_f32(
                        vec![EXTRA, dims.value_heads, dims.value_dim],
                        &v[activations_len(PREFIX)..],
                    )
                    .unwrap(),
                g: &memory
                    .upload_f32(vec![EXTRA, dims.value_heads], &g[gate_prefix_len..])
                    .unwrap(),
                beta: &memory
                    .upload_f32(vec![EXTRA, dims.value_heads], &beta[gate_prefix_len..])
                    .unwrap(),
                valid: &memory
                    .upload_f32(vec![EXTRA], &flag_values(&valid[PREFIX..]))
                    .unwrap(),
                output_dtype: GdnOutputDType::F32,
                state: &memory
                    .upload_f32(
                        vec![dims.value_heads, dims.value_dim, dims.key_dim],
                        &device_state,
                    )
                    .unwrap(),
            },
        );
        assert_eq!(
            second_words.len(),
            activations_len(EXTRA) + state_len,
            "recurrent_commit 128+12 continuation: flat output length"
        );
        common::assert_bits_eq(
            &second_words[..activations_len(EXTRA)],
            &f32_words(&cpu_activations[activations_len(PREFIX)..]),
            "recurrent_commit 128+12 continuation: activations region",
        );
        common::assert_bits_eq(
            &second_words[activations_len(EXTRA)..],
            &f32_words(&cpu_final_state),
            "recurrent_commit 128+12 continuation: final state region",
        );
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_05_block_preview() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        const TOKENS: usize = 4;
        const SCALE: f32 = 0.5;
        const DIMS: [GdnDimensions; 2] = [
            GdnDimensions {
                key_heads: 2,
                value_heads: 4,
                key_dim: 8,
                value_dim: 3,
            },
            GdnDimensions {
                key_heads: 1,
                value_heads: 2,
                key_dim: 3,
                value_dim: 2,
            },
        ];
        // The all-invalid block pins `valid_count.max(1)`: the history logit
        // is calibrated by `ln(1 / 32)` instead of `ln(0 / 32)`.
        const VALID_PATTERNS: [&[bool]; 2] =
            [&[true, true, false, true], &[false, false, false, false]];

        for dims in DIMS {
            let q: Vec<f32> = (0..TOKENS * dims.key_heads * dims.key_dim)
                .map(|index| ramp(index + 2, 23, 0.1875) + 0.125)
                .collect();
            let k: Vec<f32> = (0..TOKENS * dims.key_heads * dims.key_dim)
                .map(|index| ramp(index + 13, 19, 0.25) - 0.0625)
                .collect();
            let v: Vec<f32> = (0..TOKENS * dims.value_heads * dims.value_dim)
                .map(|index| ramp(index + 5, 17, 0.25) + 0.0625)
                .collect();
            let g: Vec<f32> = (0..TOKENS * dims.value_heads)
                .map(|index| ramp(index + 1, 13, 0.25))
                .collect();
            let clean_state: Vec<f32> = (0..dims.value_heads * dims.value_dim * dims.key_dim)
                .map(|index| ramp(index + 9, 29, 0.0625) + 0.015625)
                .collect();
            let logit_scale: Vec<f32> = (0..dims.value_heads)
                .map(|head| ramp(head, 7, 0.125) + 1.0)
                .collect();
            let history_bias: Vec<f32> = (0..dims.value_heads)
                .map(|head| ramp(head + 4, 5, 0.5))
                .collect();
            let history_c: Vec<f32> = (0..dims.value_heads)
                .map(|head| ramp(head + 2, 11, 0.25) + 0.75)
                .collect();

            for valid in VALID_PATTERNS {
                for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                    let expected = block_preview(
                        dims,
                        &q,
                        &k,
                        &v,
                        &g,
                        valid,
                        &clean_state,
                        SCALE,
                        output_dtype,
                        &logit_scale,
                        &history_bias,
                        &history_c,
                    )
                    .unwrap();
                    let words = common::run_f32(
                        &memory,
                        &dispatcher,
                        TensorOp::BlockPreview {
                            dims,
                            q: &memory
                                .upload_f32(vec![TOKENS, dims.key_heads, dims.key_dim], &q)
                                .unwrap(),
                            k: &memory
                                .upload_f32(vec![TOKENS, dims.key_heads, dims.key_dim], &k)
                                .unwrap(),
                            v: &memory
                                .upload_f32(vec![TOKENS, dims.value_heads, dims.value_dim], &v)
                                .unwrap(),
                            g: &memory
                                .upload_f32(vec![TOKENS, dims.value_heads], &g)
                                .unwrap(),
                            valid: &memory
                                .upload_f32(vec![TOKENS], &flag_values(valid))
                                .unwrap(),
                            clean_state: &memory
                                .upload_f32(
                                    vec![dims.value_heads, dims.value_dim, dims.key_dim],
                                    &clean_state,
                                )
                                .unwrap(),
                            scale: SCALE,
                            output_dtype,
                            logit_scale: &memory
                                .upload_f32(vec![dims.value_heads], &logit_scale)
                                .unwrap(),
                            history_bias: &memory
                                .upload_f32(vec![dims.value_heads], &history_bias)
                                .unwrap(),
                            history_c: &memory
                                .upload_f32(vec![dims.value_heads], &history_c)
                                .unwrap(),
                        },
                    );
                    common::assert_bits_eq(
                        &words,
                        &f32_words(&expected),
                        &format!(
                            "block_preview dims=({},{},{},{}) valid={valid:?} dtype={output_dtype:?}",
                            dims.key_heads, dims.value_heads, dims.key_dim, dims.value_dim
                        ),
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_06_rms_norm_silu_gate() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for shape in [vec![3usize, 5usize], vec![1usize, 1usize]] {
            let numel = shape[0] * shape[1];
            let width = shape[1];
            let mut input: Vec<f32> = (0..numel)
                .map(|index| ramp(index + 3, 17, 0.375) + 0.0625)
                .collect();
            // Row 1 of the rank-2 case overflows the sum of squares to +inf,
            // so `inv_rms` is exactly 0 and the normalized row is 0 (or NaN
            // where the gate carries an infinity).
            if numel > width {
                for index in 0..width {
                    input[width + index] = f32::MAX;
                }
            }
            let scale: Vec<f32> = (0..width)
                .map(|index| ramp(index, 11, 0.25) + 1.0)
                .collect();
            let gate: Vec<f32> = (0..numel)
                .map(|index| match index % 6 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    _ => ramp(index + 7, 13, 0.5) - 0.25,
                })
                .collect();

            let f32_expected = common::values(
                &cpu,
                &rms_norm_silu_gate(
                    &cpu,
                    &common::f32_tensor(&cpu, shape.clone(), &input),
                    &common::f32_tensor(&cpu, vec![width], &scale),
                    &common::f32_tensor(&cpu, shape.clone(), &gate),
                    RMS_EPSILON,
                )
                .unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::RmsNormSiluGate {
                    input: &memory.upload_f32(shape.clone(), &input).unwrap(),
                    scale: &memory.upload_f32(vec![width], &scale).unwrap(),
                    gate: &memory.upload_f32(shape.clone(), &gate).unwrap(),
                    epsilon: RMS_EPSILON,
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("rms_norm_silu_gate shape={shape:?} dtype=F32"),
            );

            let input_bf16: Vec<Bf16> = input.iter().map(|value| Bf16::from_f32(*value)).collect();
            let scale_bf16: Vec<Bf16> = scale.iter().map(|value| Bf16::from_f32(*value)).collect();
            let gate_bf16: Vec<Bf16> = gate.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &rms_norm_silu_gate(
                    &cpu,
                    &common::bf16_tensor(&cpu, shape.clone(), &input_bf16),
                    &common::bf16_tensor(&cpu, vec![width], &scale_bf16),
                    &common::bf16_tensor(&cpu, shape.clone(), &gate_bf16),
                    RMS_EPSILON,
                )
                .unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::RmsNormSiluGate {
                    input: &memory.upload_bf16(shape.clone(), &input_bf16).unwrap(),
                    scale: &memory.upload_bf16(vec![width], &scale_bf16).unwrap(),
                    gate: &memory.upload_bf16(shape.clone(), &gate_bf16).unwrap(),
                    epsilon: RMS_EPSILON,
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("rms_norm_silu_gate shape={shape:?} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_07_silu_mul_up() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for shape in [vec![1usize, 1usize], vec![8usize, 125usize]] {
            let numel = shape[0] * shape[1];
            let gate: Vec<f32> = (0..numel)
                .map(|index| match index % 9 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    3 => -1.0e4,
                    _ => ramp(index + 5, 23, 0.5) - 0.125,
                })
                .collect();
            let up: Vec<f32> = (0..numel)
                .map(|index| match index % 11 {
                    0 => f32::MAX,
                    1 => f32::MIN,
                    2 => f32::NAN,
                    _ => ramp(index + 2, 19, 0.25) + 0.375,
                })
                .collect();

            let f32_expected = common::values(
                &cpu,
                &silu_mul_up(
                    &cpu,
                    &common::f32_tensor(&cpu, shape.clone(), &gate),
                    &common::f32_tensor(&cpu, shape.clone(), &up),
                )
                .unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::SiluMulUp {
                    gate: &memory.upload_f32(shape.clone(), &gate).unwrap(),
                    up: &memory.upload_f32(shape.clone(), &up).unwrap(),
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("silu_mul_up shape={shape:?} dtype=F32"),
            );

            let gate_bf16: Vec<Bf16> = gate.iter().map(|value| Bf16::from_f32(*value)).collect();
            let up_bf16: Vec<Bf16> = up.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &silu_mul_up(
                    &cpu,
                    &common::bf16_tensor(&cpu, shape.clone(), &gate_bf16),
                    &common::bf16_tensor(&cpu, shape.clone(), &up_bf16),
                )
                .unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::SiluMulUp {
                    gate: &memory.upload_bf16(shape.clone(), &gate_bf16).unwrap(),
                    up: &memory.upload_bf16(shape.clone(), &up_bf16).unwrap(),
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("silu_mul_up shape={shape:?} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_6_01_rotary_embed_partial() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        // The rotary prefix is even and strictly smaller than the head width,
        // so the unrotated tail is exercised too.
        for &(tokens, heads, head_dim, rotary_dim) in &[
            (1usize, 1usize, 8usize, 2usize),
            (5usize, 3usize, 16usize, 8usize),
        ] {
            let input: Vec<f32> = (0..tokens * heads * head_dim)
                .map(|index| ramp(index + 3, 17, 0.375) + 0.0625)
                .collect();
            let cos: Vec<f32> = (0..tokens * rotary_dim)
                .map(|index| ramp(index + 1, 7, 0.25) + 0.5)
                .collect();
            let sin: Vec<f32> = (0..tokens * rotary_dim)
                .map(|index| ramp(index + 5, 11, 0.25) - 0.5)
                .collect();

            let f32_expected = common::values(
                &cpu,
                &rotary_embed_partial(
                    &cpu,
                    &common::f32_tensor(&cpu, vec![tokens, heads, head_dim], &input),
                    &common::f32_tensor(&cpu, vec![tokens, rotary_dim], &cos),
                    &common::f32_tensor(&cpu, vec![tokens, rotary_dim], &sin),
                )
                .unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::RotaryEmbedPartial {
                    input: &memory
                        .upload_f32(vec![tokens, heads, head_dim], &input)
                        .unwrap(),
                    cos: &memory.upload_f32(vec![tokens, rotary_dim], &cos).unwrap(),
                    sin: &memory.upload_f32(vec![tokens, rotary_dim], &sin).unwrap(),
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("rotary_embed_partial tokens={tokens} heads={heads} head_dim={head_dim} rotary_dim={rotary_dim} dtype=F32"),
            );

            let input_bf16: Vec<Bf16> = input.iter().map(|value| Bf16::from_f32(*value)).collect();
            let cos_bf16: Vec<Bf16> = cos.iter().map(|value| Bf16::from_f32(*value)).collect();
            let sin_bf16: Vec<Bf16> = sin.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &rotary_embed_partial(
                    &cpu,
                    &common::bf16_tensor(&cpu, vec![tokens, heads, head_dim], &input_bf16),
                    &common::bf16_tensor(&cpu, vec![tokens, rotary_dim], &cos_bf16),
                    &common::bf16_tensor(&cpu, vec![tokens, rotary_dim], &sin_bf16),
                )
                .unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::RotaryEmbedPartial {
                    input: &memory
                        .upload_bf16(vec![tokens, heads, head_dim], &input_bf16)
                        .unwrap(),
                    cos: &memory
                        .upload_bf16(vec![tokens, rotary_dim], &cos_bf16)
                        .unwrap(),
                    sin: &memory
                        .upload_bf16(vec![tokens, rotary_dim], &sin_bf16)
                        .unwrap(),
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("rotary_embed_partial tokens={tokens} heads={heads} head_dim={head_dim} rotary_dim={rotary_dim} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_6_02_attention_fp32_scores() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        // Grouped-query attention: heads must be a multiple of kv_heads.
        for &(query_tokens, key_tokens, heads, kv_heads, head_dim, masked) in &[
            (1usize, 4usize, 2usize, 1usize, 8usize, false),
            (3usize, 5usize, 4usize, 2usize, 16usize, true),
        ] {
            let query: Vec<f32> = (0..query_tokens * heads * head_dim)
                .map(|index| ramp(index + 3, 17, 0.375) + 0.0625)
                .collect();
            let key: Vec<f32> = (0..key_tokens * kv_heads * head_dim)
                .map(|index| ramp(index + 7, 13, 0.25) - 0.125)
                .collect();
            let value: Vec<f32> = (0..key_tokens * kv_heads * head_dim)
                .map(|index| ramp(index + 11, 19, 0.375) + 0.25)
                .collect();
            let mask: Vec<f32> = (0..query_tokens * key_tokens)
                .map(|index| match index % 4 {
                    0 => f32::NEG_INFINITY,
                    _ => 0.0,
                })
                .collect();
            let scale = 0.125f32;

            let cpu_mask = if masked {
                Some(common::f32_tensor(
                    &cpu,
                    vec![query_tokens, key_tokens],
                    &mask,
                ))
            } else {
                None
            };
            let f32_expected = common::values(
                &cpu,
                &attention_fp32_scores(
                    &cpu,
                    &common::f32_tensor(&cpu, vec![query_tokens, heads, head_dim], &query),
                    &common::f32_tensor(&cpu, vec![key_tokens, kv_heads, head_dim], &key),
                    &common::f32_tensor(&cpu, vec![key_tokens, kv_heads, head_dim], &value),
                    cpu_mask.as_ref(),
                    scale,
                )
                .unwrap(),
            );
            let device_mask = if masked {
                Some(
                    memory
                        .upload_f32(vec![query_tokens, key_tokens], &mask)
                        .unwrap(),
                )
            } else {
                None
            };
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::AttentionFp32Scores {
                    query: &memory
                        .upload_f32(vec![query_tokens, heads, head_dim], &query)
                        .unwrap(),
                    key: &memory
                        .upload_f32(vec![key_tokens, kv_heads, head_dim], &key)
                        .unwrap(),
                    value: &memory
                        .upload_f32(vec![key_tokens, kv_heads, head_dim], &value)
                        .unwrap(),
                    mask: device_mask.as_ref(),
                    scale,
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("attention_fp32_scores masked={masked} dtype=F32"),
            );

            let query_bf16: Vec<Bf16> = query.iter().map(|value| Bf16::from_f32(*value)).collect();
            let key_bf16: Vec<Bf16> = key.iter().map(|value| Bf16::from_f32(*value)).collect();
            let value_bf16: Vec<Bf16> = value.iter().map(|value| Bf16::from_f32(*value)).collect();
            let cpu_mask_bf16 = if masked {
                Some(common::f32_tensor(
                    &cpu,
                    vec![query_tokens, key_tokens],
                    &mask,
                ))
            } else {
                None
            };
            let bf16_expected = common::bf16_values(
                &cpu,
                &attention_fp32_scores(
                    &cpu,
                    &common::bf16_tensor(&cpu, vec![query_tokens, heads, head_dim], &query_bf16),
                    &common::bf16_tensor(&cpu, vec![key_tokens, kv_heads, head_dim], &key_bf16),
                    &common::bf16_tensor(&cpu, vec![key_tokens, kv_heads, head_dim], &value_bf16),
                    cpu_mask_bf16.as_ref(),
                    scale,
                )
                .unwrap(),
            );
            let device_mask_bf16 = if masked {
                Some(
                    memory
                        .upload_f32(vec![query_tokens, key_tokens], &mask)
                        .unwrap(),
                )
            } else {
                None
            };
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::AttentionFp32Scores {
                    query: &memory
                        .upload_bf16(vec![query_tokens, heads, head_dim], &query_bf16)
                        .unwrap(),
                    key: &memory
                        .upload_bf16(vec![key_tokens, kv_heads, head_dim], &key_bf16)
                        .unwrap(),
                    value: &memory
                        .upload_bf16(vec![key_tokens, kv_heads, head_dim], &value_bf16)
                        .unwrap(),
                    mask: device_mask_bf16.as_ref(),
                    scale,
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("attention_fp32_scores masked={masked} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    // M11.6-only forward operations; kept in the shared Clover hardware suite.
    fn hw_m11_6_03_rms_norm_zero_centered() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for shape in [vec![3usize, 5usize], vec![1usize, 1usize]] {
            let numel = shape[0] * shape[1];
            let width = shape[1];
            let input: Vec<f32> = (0..numel)
                .map(|index| ramp(index + 3, 17, 0.375) + 0.0625)
                .collect();
            let weight: Vec<f32> = (0..width)
                .map(|index| ramp(index, 11, 0.25) - 0.5)
                .collect();

            let f32_expected = common::values(
                &cpu,
                &rms_norm_zero_centered(
                    &cpu,
                    &common::f32_tensor(&cpu, shape.clone(), &input),
                    &common::f32_tensor(&cpu, vec![width], &weight),
                    RMS_EPSILON,
                )
                .unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::RmsNormZeroCentered {
                    input: &memory.upload_f32(shape.clone(), &input).unwrap(),
                    scale: &memory.upload_f32(vec![width], &weight).unwrap(),
                    epsilon: RMS_EPSILON,
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("rms_norm_zero_centered shape={shape:?} dtype=F32"),
            );

            let input_bf16: Vec<Bf16> = input.iter().map(|value| Bf16::from_f32(*value)).collect();
            let weight_bf16: Vec<Bf16> =
                weight.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &rms_norm_zero_centered(
                    &cpu,
                    &common::bf16_tensor(&cpu, shape.clone(), &input_bf16),
                    &common::bf16_tensor(&cpu, vec![width], &weight_bf16),
                    RMS_EPSILON,
                )
                .unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::RmsNormZeroCentered {
                    input: &memory.upload_bf16(shape.clone(), &input_bf16).unwrap(),
                    scale: &memory.upload_bf16(vec![width], &weight_bf16).unwrap(),
                    epsilon: RMS_EPSILON,
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("rms_norm_zero_centered shape={shape:?} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_6_04_attention_output_gate() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for shape in [vec![1usize, 1usize], vec![4usize, 6usize]] {
            let numel = shape[0] * shape[1];
            let attention: Vec<f32> = (0..numel)
                .map(|index| ramp(index + 2, 19, 0.25) + 0.375)
                .collect();
            let gate: Vec<f32> = (0..numel)
                .map(|index| match index % 9 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    3 => -1.0e4,
                    _ => ramp(index + 5, 23, 0.5) - 0.125,
                })
                .collect();

            let f32_expected = common::values(
                &cpu,
                &attention_output_gate(
                    &cpu,
                    &common::f32_tensor(&cpu, shape.clone(), &attention),
                    &common::f32_tensor(&cpu, shape.clone(), &gate),
                )
                .unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::AttentionOutputGate {
                    attention: &memory.upload_f32(shape.clone(), &attention).unwrap(),
                    gate: &memory.upload_f32(shape.clone(), &gate).unwrap(),
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("attention_output_gate shape={shape:?} dtype=F32"),
            );

            let attention_bf16: Vec<Bf16> = attention
                .iter()
                .map(|value| Bf16::from_f32(*value))
                .collect();
            let gate_bf16: Vec<Bf16> = gate.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &attention_output_gate(
                    &cpu,
                    &common::bf16_tensor(&cpu, shape.clone(), &attention_bf16),
                    &common::bf16_tensor(&cpu, shape.clone(), &gate_bf16),
                )
                .unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::AttentionOutputGate {
                    attention: &memory.upload_bf16(shape.clone(), &attention_bf16).unwrap(),
                    gate: &memory.upload_bf16(shape.clone(), &gate_bf16).unwrap(),
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("attention_output_gate shape={shape:?} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_6_05_sigmoid() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for shape in [vec![1usize, 1usize], vec![8usize, 125usize]] {
            let numel = shape[0] * shape[1];
            let input: Vec<f32> = (0..numel)
                .map(|index| match index % 9 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    3 => -1.0e4,
                    _ => ramp(index + 5, 23, 0.5) - 0.125,
                })
                .collect();

            let f32_expected = common::values(
                &cpu,
                &sigmoid(&cpu, &common::f32_tensor(&cpu, shape.clone(), &input)).unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::Sigmoid {
                    input: &memory.upload_f32(shape.clone(), &input).unwrap(),
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("sigmoid shape={shape:?} dtype=F32"),
            );

            let input_bf16: Vec<Bf16> = input.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &sigmoid(&cpu, &common::bf16_tensor(&cpu, shape.clone(), &input_bf16)).unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::Sigmoid {
                    input: &memory.upload_bf16(shape.clone(), &input_bf16).unwrap(),
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("sigmoid shape={shape:?} dtype=BF16"),
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_6_06_mul() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        for shape in [vec![1usize, 1usize], vec![4usize, 6usize]] {
            let numel = shape[0] * shape[1];
            let lhs: Vec<f32> = (0..numel)
                .map(|index| match index % 7 {
                    0 => f32::MAX,
                    1 => f32::MIN,
                    2 => f32::NAN,
                    _ => ramp(index + 2, 19, 0.25) + 0.375,
                })
                .collect();
            let rhs: Vec<f32> = (0..numel)
                .map(|index| ramp(index + 11, 13, 0.375) - 0.125)
                .collect();

            let f32_expected = common::values(
                &cpu,
                &mul(
                    &cpu,
                    &common::f32_tensor(&cpu, shape.clone(), &lhs),
                    &common::f32_tensor(&cpu, shape.clone(), &rhs),
                )
                .unwrap(),
            );
            let f32_words_got = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::Mul {
                    lhs: &memory.upload_f32(shape.clone(), &lhs).unwrap(),
                    rhs: &memory.upload_f32(shape.clone(), &rhs).unwrap(),
                },
            );
            common::assert_bits_eq(
                &f32_words_got,
                &f32_words(&f32_expected),
                &format!("mul shape={shape:?} dtype=F32"),
            );

            let lhs_bf16: Vec<Bf16> = lhs.iter().map(|value| Bf16::from_f32(*value)).collect();
            let rhs_bf16: Vec<Bf16> = rhs.iter().map(|value| Bf16::from_f32(*value)).collect();
            let bf16_expected = common::bf16_values(
                &cpu,
                &mul(
                    &cpu,
                    &common::bf16_tensor(&cpu, shape.clone(), &lhs_bf16),
                    &common::bf16_tensor(&cpu, shape.clone(), &rhs_bf16),
                )
                .unwrap(),
            );
            let bf16_words_got = common::run_bf16(
                &memory,
                &dispatcher,
                TensorOp::Mul {
                    lhs: &memory.upload_bf16(shape.clone(), &lhs_bf16).unwrap(),
                    rhs: &memory.upload_bf16(shape.clone(), &rhs_bf16).unwrap(),
                },
            );
            common::assert_bf16_words_eq(
                &bf16_words_got,
                &common::bf16_words(&bf16_expected),
                &format!("mul shape={shape:?} dtype=BF16"),
            );
        }
    }

    /// Deterministic Clover router logits with deliberate ties: the pattern
    /// repeats modulo 5 over the expert axis, so whole rows (and the selected
    /// top-k set inside them) are exact duplicates. All logits are finite: the
    /// reference rejects non-finite logits by contract.
    fn router_logits(rows: usize, experts: usize) -> Vec<f32> {
        (0..rows)
            .flat_map(|row| {
                (0..experts).map(move |expert| {
                    let key = (row * 7 + expert * 3) % 5;
                    (key as f32 - 2.0) * 0.5
                })
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_08_router_top_k_clover() {
        let _serial = common::serial();
        let cpu = common::cpu();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);

        const BATCH: usize = 2;
        const PER_BATCH: usize = 5;
        const TOKENS: usize = BATCH * PER_BATCH;
        const EXPERTS: usize = 6;
        const TOP_K: usize = 3;
        let logits = router_logits(TOKENS, EXPERTS);
        let valid = vec![true, true, false, true, true, true, false, true, true, true];
        // Exact duplicate rows (row 0 and row 5 share the pattern) plus a
        // five-way tie inside every row pin the stable ascending-id order.
        let all_tied = vec![0.25f32; TOKENS * EXPERTS];

        // Shape tuples here are test fixtures, not domain types.
        #[allow(clippy::type_complexity)]
        let cases: [(&str, &[f32], bool, f32, bool, &[bool]); 4] = [
            (
                "coreset-preview top_p 0.9",
                &logits,
                true,
                0.9,
                true,
                &valid,
            ),
            (
                "commit mode (preview false, coreset ignored)",
                &logits,
                true,
                0.9,
                false,
                &valid,
            ),
            (
                "all-equal logits (max tie)",
                &all_tied,
                true,
                0.5,
                true,
                &valid,
            ),
            (
                "all-invalid token batch (coreset mass 0)",
                &logits,
                true,
                0.9,
                true,
                &[false; TOKENS],
            ),
        ];
        for (label, case_logits, coreset_enabled, coreset_top_p, preview, case_valid) in cases {
            let expected = common::values(
                &cpu,
                &router_top_k_clover(
                    &cpu,
                    &common::f32_tensor(&cpu, vec![TOKENS, EXPERTS], case_logits),
                    &common::f32_tensor(&cpu, vec![TOKENS], &flag_values(case_valid)),
                    BATCH,
                    PER_BATCH,
                    TOP_K,
                    coreset_enabled,
                    coreset_top_p,
                    preview,
                )
                .unwrap(),
            );
            let words = common::run_f32(
                &memory,
                &dispatcher,
                TensorOp::RouterTopKClover {
                    logits: &memory
                        .upload_f32(vec![TOKENS, EXPERTS], case_logits)
                        .unwrap(),
                    valid: &memory
                        .upload_f32(vec![TOKENS], &flag_values(case_valid))
                        .unwrap(),
                    batch_size: BATCH,
                    tokens_per_batch: PER_BATCH,
                    top_k: TOP_K,
                    coreset_enabled,
                    coreset_top_p,
                    preview,
                },
            );
            assert_eq!(words.len(), TOKENS * 2 * TOP_K, "{label}: packed length");
            common::assert_bits_eq(
                &words,
                &f32_words(&expected),
                &format!("router_top_k_clover {label}"),
            );
        }

        // Single-expert edge: top_k equals experts, so the route mass is the
        // whole softmax row and the denominator clamp is the only rounding.
        let single_logits = vec![1.5f32, -2.25];
        let single_valid = [true, false];
        let expected = common::values(
            &cpu,
            &router_top_k_clover(
                &cpu,
                &common::f32_tensor(&cpu, vec![2, 1], &single_logits),
                &common::f32_tensor(&cpu, vec![2], &flag_values(&single_valid)),
                BATCH,
                1,
                1,
                true,
                0.9,
                true,
            )
            .unwrap(),
        );
        let words = common::run_f32(
            &memory,
            &dispatcher,
            TensorOp::RouterTopKClover {
                logits: &memory.upload_f32(vec![2, 1], &single_logits).unwrap(),
                valid: &memory
                    .upload_f32(vec![2], &flag_values(&single_valid))
                    .unwrap(),
                batch_size: BATCH,
                tokens_per_batch: 1,
                top_k: 1,
                coreset_enabled: true,
                coreset_top_p: 0.9,
                preview: true,
            },
        );
        common::assert_bits_eq(
            &words,
            &f32_words(&expected),
            "router_top_k_clover experts=1 top_k=1",
        );
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hw_m11_5_09_dispatch_identity_cuda_native() {
        let _serial = common::serial();
        let memory = common::memory();
        let dispatcher = common::dispatcher(&memory);
        assert_eq!(dispatcher.backend_names(), vec![CUDA_BACKEND_NAME]);

        // A GdnGates op with CUDA-native operands: the GDN capability entries
        // declare the Vram tiers only, so the plan proves the request reaches
        // the native backend rather than any host substitute.
        let a = memory
            .upload_f32(vec![3, 2], &[0.25, -1.5, 2.0, 0.0, -0.5, 4.0])
            .unwrap();
        let b = memory
            .upload_f32(vec![3, 2], &[1.0, -1.0, 0.5, -0.5, 3.0, -3.0])
            .unwrap();
        let a_log = memory.upload_f32(vec![2], &[0.5, -0.25]).unwrap();
        let dt_bias = memory.upload_f32(vec![2], &[0.125, -0.0625]).unwrap();
        let request = ExecutionRequest::new(TensorOp::GdnGates {
            a: &a,
            b: &b,
            a_log: &a_log,
            dt_bias: &dt_bias,
            output_dtype: GdnOutputDType::F32,
        });
        let plan = dispatcher
            .plan(&request)
            .expect("cuda-native plan for GdnGates");
        assert_eq!(plan.backend, CUDA_BACKEND_NAME);
        assert_eq!(plan.op, claymore_tensor::OpKind::GdnGates);

        // The same op on host tensors, with only the CPU reference registered,
        // is selected by the CPU backend: the dispatch identity is decided by
        // operand residency and capability tables, never by an implicit cast.
        let backend = CpuReferenceBackend::new();
        let cpu = backend.device().clone();
        let cpu_dispatcher = TensorDispatcher::new(vec![Box::new(backend)]);
        let host_a = common::f32_tensor(&cpu, vec![3, 2], &[0.25, -1.5, 2.0, 0.0, -0.5, 4.0]);
        let host_b = common::f32_tensor(&cpu, vec![3, 2], &[1.0, -1.0, 0.5, -0.5, 3.0, -3.0]);
        let host_a_log = common::f32_tensor(&cpu, vec![2], &[0.5, -0.25]);
        let host_dt_bias = common::f32_tensor(&cpu, vec![2], &[0.125, -0.0625]);
        let host_request = ExecutionRequest::new(TensorOp::GdnGates {
            a: &host_a,
            b: &host_b,
            a_log: &host_a_log,
            dt_bias: &host_dt_bias,
            output_dtype: GdnOutputDType::F32,
        });
        let cpu_plan = cpu_dispatcher
            .plan(&host_request)
            .expect("cpu-reference plan for GdnGates");
        // The CPU reference backend's registered name; it is not `cpu`, and
        // the campaign pins the exact string so a rename cannot silently make
        // a plan assertion vacuous.
        assert_eq!(cpu_plan.backend, "cpu-reference");
        assert_eq!(cpu_plan.op, claymore_tensor::OpKind::GdnGates);
    }

    mod common {
        use super::*;
        use claymore_memory::{CudaTensorBackend, CudaTensorMemory};

        pub(super) fn serial() -> std::sync::MutexGuard<'static, ()> {
            static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
            GPU_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }

        pub(super) fn cpu() -> CpuDevice {
            CpuDevice::new()
        }

        pub(super) fn memory() -> CudaTensorMemory {
            // M10 budget envelope: 26 GiB soft, 28 GiB hard on the 32 GiB
            // device. The Clover operands are token-sized, so the envelope is
            // never the binding constraint here.
            let budgets = claymore_memory::MemoryBudgets {
                vram_soft_bytes: 26 * 1024 * 1024 * 1024,
                vram_hard_bytes: 28 * 1024 * 1024 * 1024,
                host_bytes: 32 * 1024 * 1024 * 1024,
                pinned_host_bytes: 8 * 1024 * 1024 * 1024,
                expert_cache_target_bytes: 4 * 1024 * 1024 * 1024,
                expert_cache_max_bytes: 8 * 1024 * 1024 * 1024,
            };
            CudaTensorMemory::new(0, budgets, claymore_memory::EvictionPolicy::Lru)
                .expect("CUDA tensor memory within the M10 budgets")
        }

        pub(super) fn dispatcher(memory: &CudaTensorMemory) -> TensorDispatcher {
            TensorDispatcher::new(vec![Box::new(CudaTensorBackend::new(memory))])
        }

        /// Dispatch one Clover op on the CUDA backend, wait for the kernel
        /// event, download the FP32 output, and return the raw 32-bit words.
        /// `CudaTensorMemory::download_f32` performs the pinned D2H copy and
        /// reassembles native-endian bytes into `f32` values; `to_bits` reads
        /// those bytes back verbatim, so the returned words are exactly what
        /// the device wrote.
        pub(super) fn run_f32(
            memory: &CudaTensorMemory,
            dispatcher: &TensorDispatcher,
            op: TensorOp<'_>,
        ) -> Vec<u32> {
            let output = dispatcher
                .execute(&ExecutionRequest::new(op))
                .expect("Clover kernel launch and completion");
            let words: Vec<u32> = memory
                .download_f32(&output)
                .expect("F32 download")
                .iter()
                .map(|value| value.to_bits())
                .collect();
            drop(output);
            words
        }

        /// Dispatch one Clover op with a BF16 tensor dtype and return the raw
        /// 16-bit patterns, each widened into its own `u32` word so
        /// [`assert_bf16_words_eq`] can compare both widths strictly.
        pub(super) fn run_bf16(
            memory: &CudaTensorMemory,
            dispatcher: &TensorDispatcher,
            op: TensorOp<'_>,
        ) -> Vec<u32> {
            let output = dispatcher
                .execute(&ExecutionRequest::new(op))
                .expect("Clover kernel launch and completion");
            let words: Vec<u32> = memory
                .download_bf16(&output)
                .expect("BF16 download")
                .iter()
                .map(|value| u32::from(u16::from_ne_bytes(value.to_ne_bytes())))
                .collect();
            drop(output);
            words
        }

        /// Raw 16-bit patterns of a BF16 reference region, widened to `u32`.
        pub(super) fn bf16_words(values: &[Bf16]) -> Vec<u32> {
            values
                .iter()
                .map(|value| u32::from(u16::from_ne_bytes(value.to_ne_bytes())))
                .collect()
        }

        /// Compare two FP32 output regions as raw 32-bit words: strict word
        /// equality for every word that is not NaN on both sides.
        ///
        /// IEEE 754-2019 §6.2 leaves the sign and the payload of a propagated
        /// FP32 NaN unspecified, and the CPU-Rust and CUDA paths genuinely
        /// differ for identical arithmetic (observed 0xFFC00000 vs
        /// 0x7FC00000), so a payload cannot be pinned: a pair where *both*
        /// words are NaN passes and is counted, and the count is disclosed on
        /// stdout after every comparison (including `0`, which proves the case
        /// never entered the NaN path). Everything else is a hard failure:
        /// NaN on one side only, a differing finite value, and `+0.0` vs
        /// `-0.0`. The tolerance is declared in the file header, before the
        /// campaign; a mismatch is a defect to root-cause, never a tolerance to
        /// widen.
        pub(super) fn assert_bits_eq(actual: &[u32], expected: &[u32], label: &str) {
            assert_eq!(actual.len(), expected.len(), "{label}: word count");
            let mut nan_pairs = 0usize;
            for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
                if f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan() {
                    nan_pairs += 1;
                    continue;
                }
                assert_eq!(
                    got, want,
                    "{label}: word {index} (device 0x{got:08X}, cpu reference 0x{want:08X})"
                );
            }
            println!(
                "{label}: {nan_pairs} NaN-on-both-sides word(s) of {} \
                 (payload/sign not compared per IEEE 754-2019 6.2)",
                actual.len()
            );
        }

        /// Compare two BF16 output regions strictly: each side's exact 16-bit
        /// pattern, widened into a `u32`, must be equal. No NaN exception — the
        /// CPU reference and the device both canonicalize NaN to the raw 16-bit
        /// pattern 0x7FC0 through the same exact-RNE conversion, so the bit
        /// pattern is pinnable and pinned.
        pub(super) fn assert_bf16_words_eq(actual: &[u32], expected: &[u32], label: &str) {
            assert_eq!(actual.len(), expected.len(), "{label}: word count");
            for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(
                    got, want,
                    "{label}: BF16 word {index} (device 0x{got:04X}, cpu reference 0x{want:04X})"
                );
            }
        }

        pub(super) fn f32_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
            let layout = TensorLayout::contiguous(shape, DType::F32).unwrap();
            let mut storage = device
                .allocate(MemoryTier::Host, layout.span_bytes() as u64)
                .unwrap();
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            device.write(storage.as_mut(), 0, &bytes).unwrap();
            Tensor::new(storage, layout.shape().to_vec(), DType::F32).unwrap()
        }

        pub(super) fn bf16_tensor(
            device: &CpuDevice,
            shape: Vec<usize>,
            values: &[Bf16],
        ) -> Tensor {
            let layout = TensorLayout::contiguous(shape, DType::BF16).unwrap();
            let mut storage = device
                .allocate(MemoryTier::Host, layout.span_bytes() as u64)
                .unwrap();
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            device.write(storage.as_mut(), 0, &bytes).unwrap();
            Tensor::new(storage, layout.shape().to_vec(), DType::BF16).unwrap()
        }

        pub(super) fn values(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
            let bytes = device
                .read(
                    tensor.storage(),
                    tensor.offset_bytes(),
                    tensor.layout().span_bytes(),
                )
                .unwrap();
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
                .collect()
        }

        pub(super) fn bf16_values(device: &CpuDevice, tensor: &Tensor) -> Vec<Bf16> {
            let bytes = device
                .read(
                    tensor.storage(),
                    tensor.offset_bytes(),
                    tensor.layout().span_bytes(),
                )
                .unwrap();
            bytes
                .chunks_exact(2)
                .map(|c| Bf16::from_ne_bytes(c.try_into().unwrap()))
                .collect()
        }
    }
}

/// The one test in this file that needs no driver, no device and no CUDA
/// context: it inspects the dispatcher's typed `KernelConstraint` refusals
/// against a test-local backend that merely declares `DeviceKind::Cuda`. It is
/// compiled in both feature configurations, so the default workspace build
/// still compiles the file (with the nine CUDA-context tests gated out).
mod dispatch_refusals {
    use claymore_core::MemoryTier;
    use claymore_device::{CpuDevice, DType, Device, DeviceKind};
    use claymore_tensor::{
        AliasRule, BackendCapabilities, DispatchError, ExecutionRequest, GdnDimensions,
        GdnOutputDType, LayoutRequirement, OpError, OpKind, OpSupport, Tensor,
        TensorComputeBackend, TensorDispatcher, TensorLayout, TensorOp, UnsupportedReason,
        CLOVER_MAX_ATTENTION_KEYS, CLOVER_MAX_EXPERTS, CLOVER_MAX_HEAD_DIM,
        CLOVER_MAX_KERNEL_WIDTH, CLOVER_MAX_PREVIEW_TOKENS, CLOVER_MAX_TOP_K,
    };

    /// Deterministic ramp with no RNG, matching the CUDA half of the file.
    fn ramp(index: usize, period: usize, scale: f32) -> f32 {
        let centre = (period - 1) as f32 / 2.0;
        ((index % period) as f32 - centre) * scale
    }

    fn flag_values(valid: &[bool]) -> Vec<f32> {
        valid
            .iter()
            .map(|is_valid| if *is_valid { 1.0 } else { 0.0 })
            .collect()
    }

    fn host_f32(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
        let layout = TensorLayout::contiguous(shape, DType::F32).unwrap();
        let mut storage = device
            .allocate(MemoryTier::Host, layout.span_bytes() as u64)
            .unwrap();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        device.write(storage.as_mut(), 0, &bytes).unwrap();
        Tensor::new(storage, layout.shape().to_vec(), DType::F32).unwrap()
    }

    /// A test-local backend that declares `DeviceKind::Cuda` with a Clover-only
    /// capability table but executes nothing. `TensorDispatcher::refusal` runs
    /// the Clover launch-configuration gate on the backend's device *kind*, so
    /// the typed kernel-constraint refusal is pinned without a driver, a
    /// device, or a CUDA context.
    struct FakeCudaCloverBackend;

    /// Host tiers on purpose: a shape that satisfies every constraint must
    /// then refuse with `OperationNotImplemented`, which proves the
    /// `KernelConstraint` refusal is shape-specific rather than tier noise.
    const FAKE_CUDA_CLOVER_OPS: [OpSupport; 14] = {
        const fn entry(kind: OpKind) -> OpSupport {
            OpSupport {
                kind,
                dtype: DType::F32,
                input_tier: MemoryTier::Host,
                output_tier: MemoryTier::Host,
                layout: LayoutRequirement::Contiguous,
                alias_rule: AliasRule::ReadOnlyInputsFreshOutput,
            }
        }
        [
            entry(OpKind::GdnGates),
            entry(OpKind::CausalConvSilu),
            entry(OpKind::BlockConvSilu),
            entry(OpKind::RecurrentCommit),
            entry(OpKind::BlockPreview),
            entry(OpKind::RmsNormSiluGate),
            entry(OpKind::SiluMulUp),
            entry(OpKind::RouterTopKClover),
            entry(OpKind::RmsNormZeroCentered),
            entry(OpKind::RotaryEmbedPartial),
            entry(OpKind::AttentionFp32Scores),
            entry(OpKind::AttentionOutputGate),
            entry(OpKind::Sigmoid),
            entry(OpKind::Mul),
        ]
    };

    impl TensorComputeBackend for FakeCudaCloverBackend {
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                name: "fake-cuda-clover",
                device_kind: DeviceKind::Cuda,
                supported_ops: &FAKE_CUDA_CLOVER_OPS,
            }
        }

        fn execute(&self, op: &TensorOp<'_>) -> Result<Tensor, OpError> {
            Err(OpError::Backend {
                backend: "fake-cuda-clover",
                reason: format!("test-local fake never executes {}", op.kind()),
            })
        }
    }

    /// Pin the exact dispatch outcome `TensorDispatcher::plan` produces for
    /// `request`. Every out-of-bounds case expects a typed
    /// `UnsupportedReason::KernelConstraint` naming the Clover launch
    /// constraint; every in-bounds control expects the plan to succeed on the
    /// fake (it declares the kind and accepts the shape — the fake's
    /// `execute` is never reached from `plan`), which proves the constraint
    /// gate is shape-specific rather than a blanket refusal.
    #[derive(Clone, Debug)]
    enum Expectation {
        Refused(UnsupportedReason),
        Planned,
    }

    fn assert_outcome(
        dispatcher: &TensorDispatcher,
        request: &ExecutionRequest<'_>,
        expected: Expectation,
        label: &str,
    ) {
        match (dispatcher.plan(request), expected) {
            (
                Err(DispatchError::NoCapableBackend { refusals, .. }),
                Expectation::Refused(reason),
            ) => assert_eq!(
                refusals,
                vec![("fake-cuda-clover".to_owned(), reason)],
                "{label}: refusals"
            ),
            (Ok(plan), Expectation::Planned) => {
                assert_eq!(plan.backend, "fake-cuda-clover", "{label}: plan backend")
            }
            (other, expectation) => {
                panic!("{label}: expected {expectation:?}, got {other:?}")
            }
        }
    }

    /// The outcome a Clover shape must produce: the typed constraint refusal
    /// when out of bounds, a successful plan when inside the limits.
    fn expectation(
        limited: bool,
        constraint: &'static str,
        value: usize,
        maximum: usize,
    ) -> Expectation {
        if limited {
            Expectation::Refused(UnsupportedReason::KernelConstraint {
                constraint,
                value,
                maximum,
            })
        } else {
            Expectation::Planned
        }
    }

    /// No driver needed: pure dispatch refusals. It runs in the CI
    /// `cuda-driver` (stub) job; everything else in this file is `#[ignore]`d.
    #[test]
    fn hw_m11_5_10_refusals_without_gpu() {
        let device = CpuDevice::new();
        let dispatcher = TensorDispatcher::new(vec![Box::new(FakeCudaCloverBackend)]);

        // --- CausalConvSilu / BlockConvSilu: kernel_width ---
        // The in-bounds width is the positive control: the same op shape with
        // a legal kernel width must not be refused by the constraint gate.
        for kernel_width in [CLOVER_MAX_KERNEL_WIDTH, CLOVER_MAX_KERNEL_WIDTH + 1] {
            let history_width = kernel_width - 1;
            let limited = kernel_width > CLOVER_MAX_KERNEL_WIDTH;
            let tokens = 2usize;
            let channels = 2usize;
            let input: Vec<f32> = (0..tokens * channels)
                .map(|index| ramp(index, 7, 0.25))
                .collect();
            let history: Vec<f32> = vec![0.0; channels * history_width];
            let weights: Vec<f32> = (0..channels * kernel_width)
                .map(|index| ramp(index, 5, 0.125))
                .collect();
            let flags = flag_values(&[true, false]);
            // Named tensors: the request borrows them, so they must outlive it.
            let input_tensor = host_f32(&device, vec![tokens, channels], &input);
            let history_tensor = host_f32(&device, vec![channels, history_width], &history);
            let weights_tensor = host_f32(&device, vec![channels, kernel_width], &weights);
            let flags_tensor = host_f32(&device, vec![tokens], &flags);
            let kernel = expectation(
                limited,
                "clover_kernel_width",
                kernel_width,
                CLOVER_MAX_KERNEL_WIDTH,
            );

            assert_outcome(
                &dispatcher,
                &ExecutionRequest::new(TensorOp::CausalConvSilu {
                    input: &input_tensor,
                    history: &history_tensor,
                    weights: &weights_tensor,
                    kernel_width,
                    valid: &flags_tensor,
                    output_dtype: GdnOutputDType::F32,
                }),
                kernel.clone(),
                &format!("causal_conv_silu kernel_width={kernel_width}"),
            );
            assert_outcome(
                &dispatcher,
                &ExecutionRequest::new(TensorOp::BlockConvSilu {
                    input: &input_tensor,
                    clean_history: &history_tensor,
                    causal_weights: &weights_tensor,
                    right_weights: &history_tensor,
                    kernel_width,
                    valid: &flags_tensor,
                    output_dtype: GdnOutputDType::F32,
                }),
                kernel,
                &format!("block_conv_silu kernel_width={kernel_width}"),
            );
        }

        // --- RecurrentCommit: head dimension ---
        for over in [false, true] {
            let head_dim = if over {
                CLOVER_MAX_HEAD_DIM + 1
            } else {
                CLOVER_MAX_HEAD_DIM
            };
            let dims = GdnDimensions {
                key_heads: 1,
                value_heads: 1,
                key_dim: head_dim,
                value_dim: 1,
            };
            let qk = vec![0.25f32; head_dim];
            let q_tensor = host_f32(&device, vec![1, 1, head_dim], &qk);
            let k_tensor = host_f32(&device, vec![1, 1, head_dim], &qk);
            let v_tensor = host_f32(&device, vec![1, 1, 1], &[0.5]);
            let g_tensor = host_f32(&device, vec![1, 1], &[0.0]);
            let beta_tensor = host_f32(&device, vec![1, 1], &[1.0]);
            let flags_tensor = host_f32(&device, vec![1], &[1.0]);
            let state_tensor = host_f32(&device, vec![1, 1, head_dim], &qk);
            assert_outcome(
                &dispatcher,
                &ExecutionRequest::new(TensorOp::RecurrentCommit {
                    dims,
                    q: &q_tensor,
                    k: &k_tensor,
                    v: &v_tensor,
                    g: &g_tensor,
                    beta: &beta_tensor,
                    valid: &flags_tensor,
                    output_dtype: GdnOutputDType::F32,
                    state: &state_tensor,
                }),
                expectation(over, "clover_head_dim", head_dim, CLOVER_MAX_HEAD_DIM),
                &format!("recurrent_commit key_dim={head_dim}"),
            );
        }

        // --- BlockPreview: preview token window ---
        for over in [false, true] {
            let tokens = if over {
                CLOVER_MAX_PREVIEW_TOKENS + 1
            } else {
                CLOVER_MAX_PREVIEW_TOKENS
            };
            let dims = GdnDimensions {
                key_heads: 1,
                value_heads: 1,
                key_dim: 1,
                value_dim: 1,
            };
            let per_token: Vec<f32> = (0..tokens).map(|index| ramp(index, 5, 0.125)).collect();
            let q_tensor = host_f32(&device, vec![tokens, 1, 1], &per_token);
            let k_tensor = host_f32(&device, vec![tokens, 1, 1], &per_token);
            let v_tensor = host_f32(&device, vec![tokens, 1, 1], &per_token);
            let g_tensor = host_f32(&device, vec![tokens, 1], &per_token);
            let flags_tensor = host_f32(&device, vec![tokens], &vec![1.0f32; tokens]);
            let state_tensor = host_f32(&device, vec![1, 1, 1], &[0.0]);
            let calibration_tensor = host_f32(&device, vec![1], &[1.0]);
            let bias_tensor = host_f32(&device, vec![1], &[0.0]);
            assert_outcome(
                &dispatcher,
                &ExecutionRequest::new(TensorOp::BlockPreview {
                    dims,
                    q: &q_tensor,
                    k: &k_tensor,
                    v: &v_tensor,
                    g: &g_tensor,
                    valid: &flags_tensor,
                    clean_state: &state_tensor,
                    scale: 1.0,
                    output_dtype: GdnOutputDType::F32,
                    logit_scale: &calibration_tensor,
                    history_bias: &bias_tensor,
                    history_c: &calibration_tensor,
                }),
                expectation(
                    over,
                    "clover_preview_tokens",
                    tokens,
                    CLOVER_MAX_PREVIEW_TOKENS,
                ),
                &format!("block_preview tokens={tokens}"),
            );
        }

        // --- RouterTopKClover: experts and top_k ---
        let experts_over = CLOVER_MAX_EXPERTS + 1;
        let over_logits = vec![0.125f32; 2 * experts_over];
        let over_tensor = host_f32(&device, vec![2, experts_over], &over_logits);
        let pair_flags = host_f32(&device, vec![2], &[1.0, 0.0]);
        assert_outcome(
            &dispatcher,
            &ExecutionRequest::new(TensorOp::RouterTopKClover {
                logits: &over_tensor,
                valid: &pair_flags,
                batch_size: 2,
                tokens_per_batch: 1,
                top_k: 3,
                coreset_enabled: false,
                coreset_top_p: 0.9,
                preview: false,
            }),
            expectation(true, "clover_experts", experts_over, CLOVER_MAX_EXPERTS),
            &format!("router_top_k_clover experts={experts_over}"),
        );

        for over in [false, true] {
            let top_k = if over {
                CLOVER_MAX_TOP_K + 1
            } else {
                CLOVER_MAX_TOP_K
            };
            let logits = vec![0.125f32; 2 * top_k];
            let logits_tensor = host_f32(&device, vec![2, top_k], &logits);
            assert_outcome(
                &dispatcher,
                &ExecutionRequest::new(TensorOp::RouterTopKClover {
                    logits: &logits_tensor,
                    valid: &pair_flags,
                    batch_size: 2,
                    tokens_per_batch: 1,
                    top_k,
                    coreset_enabled: false,
                    coreset_top_p: 0.9,
                    preview: false,
                }),
                expectation(over, "clover_top_k", top_k, CLOVER_MAX_TOP_K),
                &format!("router_top_k_clover top_k={top_k}"),
            );
        }

        // --- AttentionFp32Scores: key-token window ---
        for over in [false, true] {
            let key_tokens = if over {
                CLOVER_MAX_ATTENTION_KEYS + 1
            } else {
                CLOVER_MAX_ATTENTION_KEYS
            };
            let q_tensor = host_f32(&device, vec![1, 1, 1], &[0.25]);
            let k_tensor = host_f32(&device, vec![key_tokens, 1, 1], &vec![0.25; key_tokens]);
            let v_tensor = host_f32(&device, vec![key_tokens, 1, 1], &vec![0.5; key_tokens]);
            assert_outcome(
                &dispatcher,
                &ExecutionRequest::new(TensorOp::AttentionFp32Scores {
                    query: &q_tensor,
                    key: &k_tensor,
                    value: &v_tensor,
                    mask: None,
                    scale: 0.125,
                }),
                expectation(
                    over,
                    "attention_key_tokens",
                    key_tokens,
                    CLOVER_MAX_ATTENTION_KEYS,
                ),
                &format!("attention_fp32_scores key_tokens={key_tokens}"),
            );
        }
    }
}
