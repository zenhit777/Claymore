//! M11.5 WP0: every dispatch-registered Clover primitive must be
//! bit-identical (exact FP32 bit patterns, NaN-sign-aware via `to_bits`) to
//! the direct call of the same production reference, over every registered
//! tensor dtype and a representative set of shapes, including the declared
//! edge cases: a masked/invalid token row, an all-equal-scores router tie, a
//! zero-length conv state (`kernel_width == 1`) and a coreset-masked row.
//!
//! The refusal half of the file pins the "no fallback, no implicit
//! conversion" rule: an unregistered `(kind, dtype)` pair, a non-contiguous
//! layout and a kind absent from a second backend's capability table all
//! produce typed `DispatchError`/`OpError` values, never a substituted
//! execution.

use claymore_core::MemoryTier;
use claymore_device::{CpuDevice, DType, Device, DeviceKind};
use claymore_tensor::{
    block_conv_silu, block_preview, causal_conv_silu, gdn_gates, recurrent_commit,
    router_top_k_clover, AliasRule, BackendCapabilities, Bf16, CpuReferenceBackend, DispatchError,
    ExecutionError, ExecutionRequest, GdnDimensions, GdnOutputDType, LayoutRequirement, OpError,
    OpKind, OpSupport, Tensor, TensorComputeBackend, TensorDispatcher, TensorOp, UnsupportedReason,
};

// The device of the CPU reference backend, kept beside the dispatcher so
// test tensors live on the exact device instance used for the reads.
struct Fixture {
    device: CpuDevice,
    dispatcher: TensorDispatcher,
}

fn fixture() -> Fixture {
    let backend = CpuReferenceBackend::new();
    let device = backend.device().clone();
    Fixture {
        device,
        dispatcher: TensorDispatcher::new(vec![Box::new(backend)]),
    }
}

/// A fixture whose dispatcher is the CPU reference plus a second backend with
/// a deliberate capability gap.
fn fixture_with_fake(fake_ops: &'static [OpSupport]) -> Fixture {
    let backend = CpuReferenceBackend::new();
    let device = backend.device().clone();
    Fixture {
        device,
        dispatcher: TensorDispatcher::new(vec![Box::new(backend), Box::new(FakeBackend(fake_ops))]),
    }
}

struct FakeBackend(&'static [OpSupport]);

impl TensorComputeBackend for FakeBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "fake-cpu",
            device_kind: DeviceKind::Cpu,
            supported_ops: self.0,
        }
    }

    fn execute(&self, op: &TensorOp<'_>) -> Result<Tensor, OpError> {
        // Reaching this point would mean dispatch ignored the capability
        // table. Fail with a typed error instead of executing.
        Err(OpError::Backend {
            backend: "fake-cpu",
            reason: format!("declines {} without a capability entry", op.kind()),
        })
    }
}

fn f32(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    let mut storage = device
        .allocate(MemoryTier::Host, bytes.len() as u64)
        .unwrap();
    device.write(storage.as_mut(), 0, &bytes).unwrap();
    Tensor::new(storage, shape, DType::F32).unwrap()
}

fn bf16(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        bytes.extend_from_slice(&Bf16::from_f32(*value).to_ne_bytes());
    }
    let mut storage = device
        .allocate(MemoryTier::Host, bytes.len() as u64)
        .unwrap();
    device.write(storage.as_mut(), 0, &bytes).unwrap();
    Tensor::new(storage, shape, DType::BF16).unwrap()
}

fn f32_values(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
    assert_eq!(tensor.layout().dtype(), DType::F32);
    let bytes = device
        .read(
            tensor.storage(),
            tensor.offset_bytes(),
            tensor.layout().span_bytes(),
        )
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn read_values(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
    match tensor.layout().dtype() {
        DType::F32 => f32_values(device, tensor),
        DType::BF16 => {
            let bytes = device
                .read(
                    tensor.storage(),
                    tensor.offset_bytes(),
                    tensor.layout().span_bytes(),
                )
                .unwrap();
            bytes
                .chunks_exact(2)
                .map(|chunk| Bf16::from_ne_bytes(chunk.try_into().unwrap()).to_f32())
                .collect()
        }
        dtype => panic!("unsupported dtype {dtype:?}"),
    }
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{context}: element {index}");
    }
}

fn flags(device: &CpuDevice, valid: &[bool]) -> Tensor {
    let values: Vec<f32> = valid
        .iter()
        .map(|is_valid| if *is_valid { 1.0 } else { 0.0 })
        .collect();
    f32(device, vec![values.len()], &values)
}

fn execute(fixture: &Fixture, op: TensorOp<'_>) -> Tensor {
    match fixture.dispatcher.execute(&ExecutionRequest::new(op)) {
        Ok(tensor) => tensor,
        Err(error) => panic!("dispatched execution failed: {error}"),
    }
}

fn round_bf16(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| Bf16::from_f32(*value).to_f32())
        .collect()
}

// ---------------------------------------------------------------------------
// 1. gdn_gates
// ---------------------------------------------------------------------------

#[test]
fn gdn_gates_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    // Representative fixture shape [3, 2] (BF16-rounded upstream gate values)
    // and the minimal [1, 1] shape.
    type GateCase = (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
    let cases: [GateCase; 2] = [
        (
            3,
            2,
            vec![0.2, -0.4, 0.7, 0.1, -0.3, 0.6],
            vec![0.3, -0.8, 0.5, 0.2, -0.1, 0.9],
            vec![0.1, -0.2],
            vec![1.0, 0.8],
        ),
        (1, 1, vec![-0.25], vec![3.5], vec![0.5], vec![-1.0]),
    ];
    for (tokens, heads, a, b, a_log, dt_bias) in cases {
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let a_tensor = f32(device, vec![tokens, heads], &a);
            let b_tensor = f32(device, vec![tokens, heads], &b);
            let a_log_tensor = f32(device, vec![heads], &a_log);
            let dt_bias_tensor = f32(device, vec![heads], &dt_bias);
            let (decay, beta) =
                gdn_gates(&a, &b, &a_log, &dt_bias, tokens, heads, output_dtype).unwrap();
            let mut expected = Vec::with_capacity(2 * decay.len());
            for token in 0..tokens {
                expected.extend_from_slice(&decay[token * heads..(token + 1) * heads]);
                expected.extend_from_slice(&beta[token * heads..(token + 1) * heads]);
            }
            let output = execute(
                &fixture,
                TensorOp::GdnGates {
                    a: &a_tensor,
                    b: &b_tensor,
                    a_log: &a_log_tensor,
                    dt_bias: &dt_bias_tensor,
                    output_dtype,
                },
            );
            assert_eq!(output.layout().dtype(), DType::F32);
            assert_eq!(output.layout().shape(), [tokens, 2 * heads]);
            assert_bits_eq(
                &f32_values(device, &output),
                &expected,
                &format!("gdn_gates {tokens}x{heads} {output_dtype:?}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. causal_conv_silu (incl. zero-length conv state and masked rows)
// ---------------------------------------------------------------------------

#[test]
fn causal_conv_silu_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    let history_seed = [0.1f32, -0.2, 0.3, -0.4, 0.2, 0.05];
    let weights_seed = [0.2f32, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3];

    // Representative fixture shape: [4 tokens, 2 channels], kernel 4, with a
    // masked (invalid) token row at index 1.
    {
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let raw = round_bf16(&[0.2, -0.4, 0.0, 0.0, 0.7, 0.1, -0.3, 0.6]);
            let history = round_bf16(&history_seed);
            let weights = round_bf16(&weights_seed);
            let valid = [true, false, true, true];
            let input = f32(device, vec![4, 2], &raw);
            let history_tensor = f32(device, vec![2, 3], &history);
            let weights_tensor = f32(device, vec![2, 4], &weights);
            let valid_tensor = flags(device, &valid);
            let (direct, next_history) =
                causal_conv_silu(&raw, 4, 2, &history, &weights, 4, &valid, output_dtype).unwrap();
            let mut expected = direct;
            expected.extend_from_slice(&next_history);
            let output = execute(
                &fixture,
                TensorOp::CausalConvSilu {
                    input: &input,
                    history: &history_tensor,
                    weights: &weights_tensor,
                    kernel_width: 4,
                    valid: &valid_tensor,
                    output_dtype,
                },
            );
            assert_eq!(output.layout().shape(), [4 * 2 + 2 * 3]);
            assert_bits_eq(
                &f32_values(device, &output),
                &expected,
                &format!("causal_conv 4x2 k=4 {output_dtype:?}"),
            );
        }
    }

    // Zero-length conv state: kernel_width == 1 (history is the degenerate
    // one-element slot). Also exercises a masked row.
    {
        let raw = [1.0f32, -2.5, 0.25];
        let weights = [0.75f32];
        let valid = [true, false, true];
        let input = f32(device, vec![3, 1], &raw);
        let history_tensor = f32(device, vec![1], &[99.0]); // never read
        let weights_tensor = f32(device, vec![1, 1], &weights);
        let valid_tensor = flags(device, &valid);
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let (direct, next_history) =
                causal_conv_silu(&raw, 3, 1, &[], &weights, 1, &valid, output_dtype).unwrap();
            assert!(next_history.is_empty());
            let mut expected = direct;
            expected.extend_from_slice(&next_history);
            let output = execute(
                &fixture,
                TensorOp::CausalConvSilu {
                    input: &input,
                    history: &history_tensor,
                    weights: &weights_tensor,
                    kernel_width: 1,
                    valid: &valid_tensor,
                    output_dtype,
                },
            );
            assert_eq!(output.layout().shape(), [3]);
            assert_bits_eq(
                &f32_values(device, &output),
                &expected,
                &format!("causal_conv 3x1 k=1 {output_dtype:?}"),
            );
        }
    }

    // Kernel 2 with a single token: minimum history depth.
    {
        let raw = [0.9f32];
        let history = [-0.5f32];
        let weights = [0.5f32, -0.25f32];
        let valid = [true];
        let input = f32(device, vec![1, 1], &raw);
        let history_tensor = f32(device, vec![1, 1], &history);
        let weights_tensor = f32(device, vec![1, 2], &weights);
        let valid_tensor = flags(device, &valid);
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let (direct, next_history) =
                causal_conv_silu(&raw, 1, 1, &history, &weights, 2, &valid, output_dtype).unwrap();
            let mut expected = direct;
            expected.extend_from_slice(&next_history);
            let output = execute(
                &fixture,
                TensorOp::CausalConvSilu {
                    input: &input,
                    history: &history_tensor,
                    weights: &weights_tensor,
                    kernel_width: 2,
                    valid: &valid_tensor,
                    output_dtype,
                },
            );
            assert_bits_eq(
                &f32_values(device, &output),
                &expected,
                &format!("causal_conv 1x1 k=2 {output_dtype:?}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. block_conv_silu
// ---------------------------------------------------------------------------

#[test]
fn block_conv_silu_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    let history = round_bf16(&[0.1f32, -0.2, 0.3, -0.4, 0.2, 0.05]);
    let weights = round_bf16(&[0.2f32, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3]);
    let right = round_bf16(&[0.15f32, -0.25, 0.35, -0.1, 0.2, 0.3]);

    // Representative fixture shape: [3 tokens, 2 channels], kernel 4, with a
    // masked (invalid) token row.
    for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
        let raw = round_bf16(&[0.2, -0.4, 0.7, 0.1, -0.3, 0.6]);
        let valid = [true, true, false];
        let input = f32(device, vec![3, 2], &raw);
        let history_tensor = f32(device, vec![2, 3], &history);
        let causal_tensor = f32(device, vec![2, 4], &weights);
        let right_tensor = f32(device, vec![2, 3], &right);
        let valid_tensor = flags(device, &valid);
        let direct = block_conv_silu(
            &raw,
            3,
            2,
            &history,
            &weights,
            &right,
            4,
            &valid,
            output_dtype,
        )
        .unwrap();
        let output = execute(
            &fixture,
            TensorOp::BlockConvSilu {
                input: &input,
                clean_history: &history_tensor,
                causal_weights: &causal_tensor,
                right_weights: &right_tensor,
                kernel_width: 4,
                valid: &valid_tensor,
                output_dtype,
            },
        );
        assert_eq!(output.layout().shape(), [3, 2]);
        assert_bits_eq(
            &f32_values(device, &output),
            &direct,
            &format!("block_conv 3x2 k=4 {output_dtype:?}"),
        );
    }

    // Zero-length context: kernel_width == 1 (both state slots degenerate).
    {
        let raw = [1.5f32, -0.5];
        let weights = [1.25f32];
        let valid = [true, false];
        let input = f32(device, vec![2, 1], &raw);
        let history_tensor = f32(device, vec![1], &[7.0]); // never read
        let causal_tensor = f32(device, vec![1, 1], &weights);
        let right_tensor = f32(device, vec![1], &[3.0]); // never read
        let valid_tensor = flags(device, &valid);
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let direct =
                block_conv_silu(&raw, 2, 1, &[], &weights, &[], 1, &valid, output_dtype).unwrap();
            let output = execute(
                &fixture,
                TensorOp::BlockConvSilu {
                    input: &input,
                    clean_history: &history_tensor,
                    causal_weights: &causal_tensor,
                    right_weights: &right_tensor,
                    kernel_width: 1,
                    valid: &valid_tensor,
                    output_dtype,
                },
            );
            assert_bits_eq(
                &f32_values(device, &output),
                &direct,
                &format!("block_conv 2x1 k=1 {output_dtype:?}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. recurrent_commit
// ---------------------------------------------------------------------------

#[test]
fn recurrent_commit_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    let dims = GdnDimensions {
        key_heads: 1,
        value_heads: 2,
        key_dim: 2,
        value_dim: 2,
    };
    // Representative fixture shape: 3 tokens with a masked (invalid) row,
    // BF16-rounded upstream inputs.
    {
        let q = round_bf16(&[0.3, -0.7, 1.1, 0.2, -0.4, 0.9]);
        let k = round_bf16(&[-0.2, 0.8, 0.5, -0.3, 1.0, 0.4]);
        let v = round_bf16(&[
            0.2, 0.7, -0.5, 0.3, 0.8, -0.1, 0.4, 0.9, -0.6, 0.2, 0.1, -0.8,
        ]);
        let g = [-0.2f32, -0.1, -0.4, -0.3, -0.1, -0.25];
        let beta = round_bf16(&[0.6, 0.4, 0.7, 0.5, 0.3, 0.8]);
        let state = [0.1f32, -0.2, 0.3, 0.05, -0.15, 0.25, 0.2, -0.1];
        let valid = [true, false, true];
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let mut direct_state = state;
            let direct = recurrent_commit(
                dims,
                &q,
                &k,
                &v,
                &g,
                &beta,
                &valid,
                output_dtype,
                &mut direct_state,
            )
            .unwrap();
            let mut expected = direct;
            expected.extend_from_slice(&direct_state);
            let output = execute(
                &fixture,
                TensorOp::RecurrentCommit {
                    dims,
                    q: &f32(device, vec![3, 1, 2], &q),
                    k: &f32(device, vec![3, 1, 2], &k),
                    v: &f32(device, vec![3, 2, 2], &v),
                    g: &f32(device, vec![3, 2], &g),
                    beta: &f32(device, vec![3, 2], &beta),
                    valid: &flags(device, &valid),
                    output_dtype,
                    state: &f32(device, vec![2, 2, 2], &state),
                },
            );
            assert_eq!(
                output.layout().shape(),
                [3 * 2 * 2 + 2 * 2 * 2],
                "packed output + committed state"
            );
            assert_bits_eq(
                &f32_values(device, &output),
                &expected,
                &format!("recurrent_commit fixture {output_dtype:?}"),
            );
        }
    }

    // Minimal single-head dims with an all-invalid token row: the committed
    // state region must equal the input state bit-for-bit.
    {
        let small = GdnDimensions {
            key_heads: 1,
            value_heads: 1,
            key_dim: 2,
            value_dim: 1,
        };
        let state = [0.25f32, -0.5];
        let valid = [false];
        for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
            let mut direct_state = state;
            let direct = recurrent_commit(
                small,
                &[1.0, 0.0],
                &[1.0, 0.0],
                &[3.0],
                &[0.0],
                &[1.0],
                &valid,
                output_dtype,
                &mut direct_state,
            )
            .unwrap();
            assert_eq!(direct_state, state);
            let mut expected = direct;
            expected.extend_from_slice(&direct_state);
            let output = execute(
                &fixture,
                TensorOp::RecurrentCommit {
                    dims: small,
                    q: &f32(device, vec![1, 1, 2], &[1.0, 0.0]),
                    k: &f32(device, vec![1, 1, 2], &[1.0, 0.0]),
                    v: &f32(device, vec![1, 1, 1], &[3.0]),
                    g: &f32(device, vec![1, 1], &[0.0]),
                    beta: &f32(device, vec![1, 1], &[1.0]),
                    valid: &flags(device, &valid),
                    output_dtype,
                    state: &f32(device, vec![1, 1, 2], &state),
                },
            );
            assert_bits_eq(
                &f32_values(device, &output),
                &expected,
                &format!("recurrent_commit invalid-row {output_dtype:?}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. block_preview
// ---------------------------------------------------------------------------

#[test]
fn block_preview_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    let dims = GdnDimensions {
        key_heads: 1,
        value_heads: 2,
        key_dim: 2,
        value_dim: 2,
    };
    let q = round_bf16(&[0.3, -0.7, 1.1, 0.2, -0.4, 0.9]);
    let k = round_bf16(&[-0.2, 0.8, 0.5, -0.3, 1.0, 0.4]);
    let v = round_bf16(&[
        0.2, 0.7, -0.5, 0.3, 0.8, -0.1, 0.4, 0.9, -0.6, 0.2, 0.1, -0.8,
    ]);
    let g = [-0.2f32, -0.1, -0.4, -0.3, -0.1, -0.25];
    let state = [0.1f32, -0.2, 0.3, 0.05, -0.15, 0.25, 0.2, -0.1];
    let scale = 1.0f32 / 2.0f32.sqrt();

    // Representative fixture shape: 3 tokens with a masked row.
    for output_dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
        let valid = [true, false, true];
        let direct = block_preview(
            dims,
            &q,
            &k,
            &v,
            &g,
            &valid,
            &state,
            scale,
            output_dtype,
            &[10.0, 9.0],
            &[5.0, 4.5],
            &[1.0, 0.75],
        )
        .unwrap();
        let output = execute(
            &fixture,
            TensorOp::BlockPreview {
                dims,
                q: &f32(device, vec![3, 1, 2], &q),
                k: &f32(device, vec![3, 1, 2], &k),
                v: &f32(device, vec![3, 2, 2], &v),
                g: &f32(device, vec![3, 2], &g),
                valid: &flags(device, &valid),
                clean_state: &f32(device, vec![2, 2, 2], &state),
                scale,
                output_dtype,
                logit_scale: &f32(device, vec![2], &[10.0, 9.0]),
                history_bias: &f32(device, vec![2], &[5.0, 4.5]),
                history_c: &f32(device, vec![2], &[1.0, 0.75]),
            },
        );
        assert_eq!(output.layout().shape(), [3, 2, 2]);
        assert_bits_eq(
            &f32_values(device, &output),
            &direct,
            &format!("block_preview fixture {output_dtype:?}"),
        );
    }

    // All-invalid token row edge: the reference returns zeros, the
    // dispatched result must match bit-for-bit (including +0.0 signs).
    {
        let valid = [false, false, false];
        let direct = block_preview(
            dims,
            &q,
            &k,
            &v,
            &g,
            &valid,
            &state,
            scale,
            GdnOutputDType::F32,
            &[10.0, 9.0],
            &[5.0, 4.5],
            &[1.0, 0.75],
        )
        .unwrap();
        let output = execute(
            &fixture,
            TensorOp::BlockPreview {
                dims,
                q: &f32(device, vec![3, 1, 2], &q),
                k: &f32(device, vec![3, 1, 2], &k),
                v: &f32(device, vec![3, 2, 2], &v),
                g: &f32(device, vec![3, 2], &g),
                valid: &flags(device, &valid),
                clean_state: &f32(device, vec![2, 2, 2], &state),
                scale,
                output_dtype: GdnOutputDType::F32,
                logit_scale: &f32(device, vec![2], &[10.0, 9.0]),
                history_bias: &f32(device, vec![2], &[5.0, 4.5]),
                history_c: &f32(device, vec![2], &[1.0, 0.75]),
            },
        );
        assert_bits_eq(
            &f32_values(device, &output),
            &direct,
            "block_preview all-invalid",
        );
    }
}

// ---------------------------------------------------------------------------
// 6. rms_norm_silu_gate (registered for F32 and BF16)
// ---------------------------------------------------------------------------

#[test]
fn rms_norm_silu_gate_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    // Representative fixture shape [2, 4] plus the [1, 2] deep-negative-gate
    // edge (the SiLU limit lands on the exact IEEE zero).
    let input_values = [0.2f32, -0.7, 1.1, 0.3, -0.4, 0.6, 0.1, -0.9];
    let weight_values = [0.5f32, 1.0, 1.5, 0.25];
    let gate_values = [-0.2f32, 0.4, 0.8, -1.0, 0.3, -0.5, 0.1, 0.7];
    for dtype in [DType::F32, DType::BF16] {
        for epsilon in [1e-6f32, 0.0] {
            let make = |shape: Vec<usize>, values: &[f32]| match dtype {
                DType::F32 => f32(device, shape, values),
                _ => bf16(device, shape, values),
            };
            let input = make(vec![2, 4], &input_values);
            let scale = make(vec![4], &weight_values);
            let gate = make(vec![2, 4], &gate_values);
            let direct = ops_direct_rms_norm_silu_gate(device, &input, &scale, &gate, epsilon);
            let output = execute(
                &fixture,
                TensorOp::RmsNormSiluGate {
                    input: &input,
                    scale: &scale,
                    gate: &gate,
                    epsilon,
                },
            );
            assert_eq!(output.layout().dtype(), dtype);
            assert_bits_eq(
                &read_values(device, &output),
                &direct,
                &format!("rms_norm_silu_gate {dtype:?} eps={epsilon}"),
            );
        }
    }
    // [1, 2] edge: gate = -inf, epsilon = 0.
    let input = f32(device, vec![1, 2], &[3.0, 4.0]);
    let scale = f32(device, vec![2], &[1.0, 1.0]);
    let gate = f32(device, vec![1, 2], &[0.0, f32::NEG_INFINITY]);
    let direct = ops_direct_rms_norm_silu_gate(device, &input, &scale, &gate, 0.0);
    let output = execute(
        &fixture,
        TensorOp::RmsNormSiluGate {
            input: &input,
            scale: &scale,
            gate: &gate,
            epsilon: 0.0,
        },
    );
    assert_bits_eq(
        &f32_values(device, &output),
        &direct,
        "rms_norm_silu_gate deep-negative gate",
    );
}

fn ops_direct_rms_norm_silu_gate(
    device: &CpuDevice,
    input: &Tensor,
    scale: &Tensor,
    gate: &Tensor,
    epsilon: f32,
) -> Vec<f32> {
    let tensor = claymore_tensor::rms_norm_silu_gate(device, input, scale, gate, epsilon).unwrap();
    read_values(device, &tensor)
}

// ---------------------------------------------------------------------------
// 7. silu_mul_up (registered for F32 and BF16)
// ---------------------------------------------------------------------------

#[test]
fn silu_mul_up_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    // Representative [2, 4] plus an edge row with exact zeros, a large
    // positive gate (SiLU is the identity in the limit) and a deep negative
    // gate (the -0.0 limit).
    let gate_values = [-0.2f32, 0.4, 0.0, 30.0, -60.0, -0.5, 0.1, 0.7];
    let up_values = [1.3f32, -0.9, 0.0, 0.25, -2.5, 0.5, -0.75, 4.0];
    for dtype in [DType::F32, DType::BF16] {
        let make = |shape: Vec<usize>, values: &[f32]| match dtype {
            DType::F32 => f32(device, shape, values),
            _ => bf16(device, shape, values),
        };
        let gate = make(vec![2, 4], &gate_values);
        let up = make(vec![2, 4], &up_values);
        let direct = claymore_tensor::silu_mul_up(device, &gate, &up).unwrap();
        let output = execute(
            &fixture,
            TensorOp::SiluMulUp {
                gate: &gate,
                up: &up,
            },
        );
        assert_eq!(output.layout().dtype(), dtype);
        assert_bits_eq(
            &read_values(device, &output),
            &read_values(device, &direct),
            &format!("silu_mul_up {dtype:?}"),
        );
    }
    // Exact-bit cross-check against the pinned model formula:
    // `Bf16::from_f32(silu_scalar(gate_f32) * up_f32)` on BF16-representable
    // gate/up values (the shape of every SwiGLU intermediate in `moe.rs`).
    let gate = bf16(device, vec![2, 2], &[-0.2, 0.4, 30.0, -60.0]);
    let up = bf16(device, vec![2, 2], &[1.3, -0.9, 0.25, -2.5]);
    let output = execute(
        &fixture,
        TensorOp::SiluMulUp {
            gate: &gate,
            up: &up,
        },
    );
    let expected: Vec<f32> = [(-0.2f32, 1.3f32), (0.4, -0.9), (30.0, 0.25), (-60.0, -2.5)]
        .into_iter()
        .map(|(g, u)| {
            Bf16::from_f32(
                claymore_tensor::silu_scalar(Bf16::from_f32(g).to_f32())
                    * Bf16::from_f32(u).to_f32(),
            )
            .to_f32()
        })
        .collect();
    assert_bits_eq(
        &read_values(device, &output),
        &expected,
        "silu_mul_up against the moe.rs formula",
    );
}

// ---------------------------------------------------------------------------
// 8. router_top_k_clover (incl. tie row and coreset-masked row)
// ---------------------------------------------------------------------------

#[test]
fn router_top_k_clover_dispatch_is_bit_identical_to_direct_call() {
    let fixture = fixture();
    let device = &fixture.device;
    // 4 tokens in one batch of 4: a normal row, an all-equal-scores tie row,
    // a row whose winner is masked out by the coreset, and an invalid token.
    let logits = vec![
        0.5, 1.5, -0.25, 2.0, // normal row
        1.0, 1.0, 1.0, 1.0, // exact tie across the whole row
        0.1, 0.2, 3.0, 0.05, // expert 2 dominates, gets coreset-masked
        -1.0, 0.5, 0.25, 0.75, // invalid token row (never masked)
    ];
    let valid = [true, true, true, false];
    let top_k = 2;
    for (coreset_enabled, preview, top_p) in
        [(false, false, 0.9), (true, true, 0.6), (true, false, 0.9)]
    {
        let logits_tensor = f32(device, vec![4, 4], &logits);
        let valid_tensor = flags(device, &valid);
        let direct = router_top_k_clover(
            device,
            &logits_tensor,
            &valid_tensor,
            1,
            4,
            top_k,
            coreset_enabled,
            top_p,
            preview,
        )
        .unwrap();
        let output = execute(
            &fixture,
            TensorOp::RouterTopKClover {
                logits: &logits_tensor,
                valid: &valid_tensor,
                batch_size: 1,
                tokens_per_batch: 4,
                top_k,
                coreset_enabled,
                coreset_top_p: top_p,
                preview,
            },
        );
        assert_eq!(output.layout().dtype(), DType::F32);
        assert_eq!(output.layout().shape(), [4, 2 * top_k]);
        assert_bits_eq(
            &f32_values(device, &output),
            &f32_values(device, &direct),
            &format!("router coreset={coreset_enabled} preview={preview} top_p={top_p}"),
        );
    }

    // Multi-batch boundary: two batches of two tokens; the coreset is
    // selected per batch, so the batches can mask different experts.
    let batch_logits = vec![
        2.0, 0.1, 0.2, 0.3, // batch 0: expert 0 dominant
        0.1, 2.0, 0.2, 0.3, // batch 1: expert 1 dominant
    ];
    let logits_tensor = f32(device, vec![2, 4], &batch_logits);
    let valid_tensor = flags(device, &[true, true]);
    let direct = router_top_k_clover(
        device,
        &logits_tensor,
        &valid_tensor,
        2,
        1,
        1,
        true,
        0.5,
        true,
    )
    .unwrap();
    let output = execute(
        &fixture,
        TensorOp::RouterTopKClover {
            logits: &logits_tensor,
            valid: &valid_tensor,
            batch_size: 2,
            tokens_per_batch: 1,
            top_k: 1,
            coreset_enabled: true,
            coreset_top_p: 0.5,
            preview: true,
        },
    );
    assert_bits_eq(
        &f32_values(device, &output),
        &f32_values(device, &direct),
        "router per-batch coreset",
    );
    // With top_p = 0.5 and one dominant expert per batch, each coreset keeps
    // exactly one expert: the selected id is the batch winner, weight 1.0.
    let values = f32_values(device, &output);
    assert_eq!(values[0], 1.0);
    assert_eq!(values[1], 0.0); // batch 0 winner: expert 0
    assert_eq!(values[2], 1.0);
    assert_eq!(values[3], 1.0); // batch 1 winner: expert 1
}

// ---------------------------------------------------------------------------
// Refusal: unregistered (kind, dtype), non-contiguous layout, kind missing
// from a second backend's table. No fallback, no implicit conversion.
// ---------------------------------------------------------------------------

#[test]
fn bf16_gdn_gates_is_refused_by_the_capability_table_not_reinterpreted() {
    let fixture = fixture();
    let device = &fixture.device;
    // The BF16-vs-F32 swap on a registered kind: `GdnGates` is declared for
    // FP32 only, and dispatch must refuse with the typed dtype reason
    // instead of widening the BF16 inputs behind the caller's back.
    let a = bf16(device, vec![1, 2], &[0.25, -0.5]);
    let b = bf16(device, vec![1, 2], &[0.0, 1.0]);
    let a_log = bf16(device, vec![2], &[0.1, 0.2]);
    let dt_bias = bf16(device, vec![2], &[1.0, 0.8]);
    let request = ExecutionRequest::new(TensorOp::GdnGates {
        a: &a,
        b: &b,
        a_log: &a_log,
        dt_bias: &dt_bias,
        output_dtype: GdnOutputDType::BF16,
    });
    let error = fixture.dispatcher.plan(&request).unwrap_err();
    assert!(
        matches!(
            &error,
            DispatchError::NoCapableBackend {
                op: OpKind::GdnGates,
                refusals,
            } if refusals.iter().any(|(backend, reason)| backend == "cpu-reference"
                && matches!(reason, UnsupportedReason::DType { dtype: DType::BF16 }))
        ),
        "{error}"
    );
    assert!(matches!(
        fixture.dispatcher.execute(&request),
        Err(ExecutionError::Dispatch(
            DispatchError::NoCapableBackend { .. }
        ))
    ));
}

#[test]
fn mixed_dtype_gdn_inputs_are_a_contract_error_not_a_widening() {
    let fixture = fixture();
    let device = &fixture.device;
    // FP32 stream with a BF16 gate stream: the contract refuses the mix;
    // implicit conversion exists only through the explicit `Widen` kind.
    let a = f32(device, vec![1, 2], &[0.25, -0.5]);
    let b = bf16(device, vec![1, 2], &[0.0, 1.0]);
    let a_log = f32(device, vec![2], &[0.1, 0.2]);
    let dt_bias = f32(device, vec![2], &[1.0, 0.8]);
    let request = ExecutionRequest::new(TensorOp::GdnGates {
        a: &a,
        b: &b,
        a_log: &a_log,
        dt_bias: &dt_bias,
        output_dtype: GdnOutputDType::F32,
    });
    assert_eq!(
        fixture.dispatcher.plan(&request).unwrap_err(),
        DispatchError::Contract(OpError::MixedDType)
    );
}

#[test]
fn non_contiguous_gdn_input_is_refused_by_the_contract() {
    let fixture = fixture();
    let device = &fixture.device;
    // A strided [2, 2] view of a [2, 3] buffer: never materialized into a
    // contiguous temporary, refused with the typed contract error.
    let mut storage = device.allocate(MemoryTier::Host, 24).unwrap();
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    device.write(storage.as_mut(), 0, &bytes).unwrap();
    let a = Tensor::with_layout(
        storage,
        claymore_tensor::TensorLayout::strided(vec![2, 2], vec![3, 1], DType::F32).unwrap(),
        0,
    )
    .unwrap();
    assert!(!a.layout().is_contiguous());
    let b = f32(device, vec![2, 2], &[0.0, 1.0, 2.0, 3.0]);
    let a_log = f32(device, vec![2], &[0.1, 0.2]);
    let dt_bias = f32(device, vec![2], &[1.0, 0.8]);
    let request = ExecutionRequest::new(TensorOp::GdnGates {
        a: &a,
        b: &b,
        a_log: &a_log,
        dt_bias: &dt_bias,
        output_dtype: GdnOutputDType::F32,
    });
    assert_eq!(
        fixture.dispatcher.plan(&request).unwrap_err(),
        DispatchError::Contract(OpError::NonContiguous)
    );
}

#[test]
fn a_kind_missing_from_the_second_backend_is_refused_not_executed() {
    // The fake backend declares `gdn_gates` only. A `block_conv_silu`
    // request must be refused by it with a typed reason naming the kind as
    // not implemented, and must never be executed by the fake — dispatch
    // selects the CPU reference solely from its own capability table.
    const FAKE_OPS: [OpSupport; 1] = [OpSupport {
        kind: OpKind::GdnGates,
        dtype: DType::F32,
        input_tier: MemoryTier::Host,
        output_tier: MemoryTier::Host,
        layout: LayoutRequirement::Contiguous,
        alias_rule: AliasRule::ReadOnlyInputsFreshOutput,
    }];
    let fixture = fixture_with_fake(&FAKE_OPS);
    let device = &fixture.device;
    let input = f32(device, vec![1, 1], &[1.0]);
    let clean_history = f32(device, vec![1], &[0.0]);
    let causal_weights = f32(device, vec![1, 1], &[1.0]);
    let right_weights = f32(device, vec![1], &[0.0]);
    let valid = flags(device, &[true]);
    let request = ExecutionRequest::new(TensorOp::BlockConvSilu {
        input: &input,
        clean_history: &clean_history,
        causal_weights: &causal_weights,
        right_weights: &right_weights,
        kernel_width: 1,
        valid: &valid,
        output_dtype: GdnOutputDType::F32,
    });
    let plan = fixture.dispatcher.plan(&request).unwrap();
    assert_eq!(plan.backend, "cpu-reference");
    let report = fixture.dispatcher.explain(&request).unwrap();
    let text = report.to_string();
    assert!(text.contains("SELECT cpu-reference"), "{text}");
    assert!(text.contains("REFUSE fake-cpu"), "{text}");
    assert!(
        report
            .decisions
            .iter()
            .any(|decision| { format!("{decision:?}").contains("OperationNotImplemented") }),
        "{text}"
    );
}

#[test]
fn a_cpu_only_kind_on_a_fake_cuda_style_backend_never_executes() {
    // A second backend that declares the kind but cannot execute it must be
    // refused before it can run: here the fake is the only backend and the
    // CPU reference is absent, so an unregistered kind cannot leak.
    const FAKE_OPS: [OpSupport; 1] = [OpSupport {
        kind: OpKind::GdnGates,
        dtype: DType::F32,
        input_tier: MemoryTier::Host,
        output_tier: MemoryTier::Host,
        layout: LayoutRequirement::Contiguous,
        alias_rule: AliasRule::ReadOnlyInputsFreshOutput,
    }];
    let device = CpuDevice::new();
    let dispatcher = TensorDispatcher::new(vec![Box::new(FakeBackend(&FAKE_OPS))]);
    let q = f32(&device, vec![1, 1, 1], &[0.0]);
    let k = f32(&device, vec![1, 1, 1], &[0.0]);
    let v = f32(&device, vec![1, 1, 1], &[0.0]);
    let g = f32(&device, vec![1, 1], &[0.0]);
    let beta = f32(&device, vec![1, 1], &[1.0]);
    let valid = flags(&device, &[true]);
    let state = f32(&device, vec![1, 1, 1], &[0.0]);
    let request = ExecutionRequest::new(TensorOp::RecurrentCommit {
        dims: GdnDimensions {
            key_heads: 1,
            value_heads: 1,
            key_dim: 1,
            value_dim: 1,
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
    assert!(matches!(
        dispatcher.plan(&request).unwrap_err(),
        DispatchError::NoCapableBackend {
            op: OpKind::RecurrentCommit,
            refusals,
        } if refusals == vec![("fake-cpu".to_owned(), UnsupportedReason::OperationNotImplemented)]
    ));
}

#[test]
fn vram_resident_gdn_input_is_refused_without_transfer() {
    let fixture = fixture();
    let device = &fixture.device;
    let mut storage = device.allocate(MemoryTier::Vram, 4).unwrap();
    device.write(storage.as_mut(), 0, &[0; 4]).unwrap();
    let vram = Tensor::new(storage, vec![1, 1], DType::F32).unwrap();
    let history = f32(device, vec![1], &[0.0]);
    let weights = f32(device, vec![1, 1], &[1.0]);
    let valid = flags(device, &[true]);
    let request = ExecutionRequest::new(TensorOp::CausalConvSilu {
        input: &vram,
        history: &history,
        weights: &weights,
        kernel_width: 1,
        valid: &valid,
        output_dtype: GdnOutputDType::F32,
    });
    assert!(matches!(
        fixture.dispatcher.plan(&request),
        Err(DispatchError::NoCapableBackend {
            refusals,
            ..
        }) if refusals.iter().any(|(_, reason)| matches!(
            reason,
            UnsupportedReason::Tier {
                tier: MemoryTier::Vram
            }
        ))
    ));
}
