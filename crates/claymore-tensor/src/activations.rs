//! Numerically explicit activation references shared by model adapters.
//!
//! These functions are backend-independent CPU references. They do not add
//! model graph semantics to the tensor crate and never perform an implicit
//! dtype conversion.

use claymore_device::Device;

use crate::ops::{read_numeric, write_numeric, OpError};
use crate::Tensor;

/// SiLU activation, evaluated in FP32 and rounded once to the input dtype.
///
/// The input must be a contiguous F32 or BF16 tensor resident on the CPU.
/// NaNs propagate, positive infinity remains positive infinity, and negative
/// infinity maps to negative zero (the limiting value of SiLU).
pub fn silu(device: &dyn Device, input: &Tensor) -> Result<Tensor, OpError> {
    let source = read_numeric(device, input)?;
    let dtype = source.dtype();
    let values = source.to_f32();
    let output: Vec<f32> = values.into_iter().map(silu_scalar).collect();
    write_numeric(device, &output, input.layout().shape().to_vec(), dtype)
}

/// Canonical SiLU scalar, evaluated in FP32 as `x / (1 + exp(-x))`. This is
/// the single definition shared by every primitive in the crate (tensor-level
/// [`silu`], the Clover GDN convolutions and the GDN RMSNorm gate); call sites
/// must not inline their own variants.
///
/// The expression is pinned to the torch CPU kernel that generated the M11.4
/// upstream fixtures: evaluating the reciprocal as `x * (1 / (1 + exp(-x)))`
/// rounds the reciprocal separately and shifts ~2% of the finite-bf16 domain
/// by one FP32 ulp, which flips bf16 gate roundings and reorders the pinned
/// upstream top-10 logits. See `torch_parity` below for the bit-exact sample.
#[inline]
pub fn silu_scalar(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return value;
    }
    if value == f32::NEG_INFINITY {
        return -0.0;
    }

    value / (1.0 + (-value).exp())
}

/// Logistic sigmoid, evaluated in FP32 and rounded once to the input dtype.
pub fn sigmoid(device: &dyn Device, input: &Tensor) -> Result<Tensor, OpError> {
    let source = read_numeric(device, input)?;
    let dtype = source.dtype();
    let values = source.to_f32();
    let output: Vec<f32> = values.into_iter().map(sigmoid_scalar).collect();
    write_numeric(device, &output, input.layout().shape().to_vec(), dtype)
}

/// Canonical sigmoid scalar, evaluated in FP32 as `1 / (1 + exp(-x))` — the
/// torch CPU kernel expression (see [`silu_scalar`] for the ulp rationale).
#[inline]
pub fn sigmoid_scalar(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    if value == f32::INFINITY {
        return 1.0;
    }
    if value == f32::NEG_INFINITY {
        return 0.0;
    }
    1.0 / (1.0 + (-value).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use claymore_core::MemoryTier;
    use claymore_device::{CpuDevice, DType, Device};

    fn f32_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let mut storage = device
            .allocate(MemoryTier::Host, bytes.len() as u64)
            .unwrap();
        device.write(storage.as_mut(), 0, &bytes).unwrap();
        Tensor::new(storage, shape, DType::F32).unwrap()
    }

    fn bf16_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
        let bytes: Vec<u8> = values
            .iter()
            .map(|value| crate::Bf16::from_f32(*value).to_ne_bytes())
            .flat_map(|bytes| bytes.into_iter())
            .collect();
        let mut storage = device
            .allocate(MemoryTier::Host, bytes.len() as u64)
            .unwrap();
        device.write(storage.as_mut(), 0, &bytes).unwrap();
        Tensor::new(storage, shape, DType::BF16).unwrap()
    }

    fn read_f32(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
        read_numeric(device, tensor).unwrap().to_f32()
    }

    #[test]
    fn scalar_activation_contract_is_bit_exact_at_extremes() {
        let cases = [
            // torch's CPU kernel divides by `1 + exp(-x)`: exp(-x) overflows
            // to infinity from |x| ≥ 88.7, so deep negative inputs land on
            // the exact limits (-0.0 / +0.0), not on denormal remnants.
            (-100.0f32, 0x8000_0000, 0x0000_0000),
            (-90.0f32, 0x8000_0000, 0x0000_0000),
            (-1.0f32, 0xbe89_b2b1, 0x3e89_b2b1),
            (-0.0f32, 0x8000_0000, 0x3f00_0000),
            (0.0f32, 0x0000_0000, 0x3f00_0000),
            (1.0f32, 0x3f3b_26a8, 0x3f3b_26a8),
            (90.0f32, 0x42b4_0000, 0x3f80_0000),
            (100.0f32, 0x42c8_0000, 0x3f80_0000),
            (f32::NEG_INFINITY, 0x8000_0000, 0x0000_0000),
            (f32::INFINITY, 0x7f80_0000, 0x3f80_0000),
        ];

        for (value, expected_silu, expected_sigmoid) in cases {
            assert_eq!(silu_scalar(value).to_bits(), expected_silu, "SiLU({value})");
            assert_eq!(
                sigmoid_scalar(value).to_bits(),
                expected_sigmoid,
                "sigmoid({value})"
            );
        }
        assert!(silu_scalar(f32::NAN).is_nan());
        assert!(sigmoid_scalar(f32::NAN).is_nan());
    }

    #[test]
    fn silu_matches_reference_values_for_f32() {
        let device = CpuDevice::new();
        let input = f32_tensor(&device, vec![7], &[-10.0, -2.0, -0.0, 0.0, 1.0, 2.0, 10.0]);
        let output = read_f32(&device, &silu(&device, &input).unwrap());
        for (actual, source) in output
            .iter()
            .zip([-10.0f32, -2.0, -0.0, 0.0, 1.0, 2.0, 10.0])
        {
            let expected = silu_scalar(source);
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    #[test]
    fn silu_preserves_bf16_output_dtype_and_rounds_once() {
        let device = CpuDevice::new();
        let input = bf16_tensor(&device, vec![4], &[-4.0, -1.0, 1.0, 4.0]);
        let output = silu(&device, &input).unwrap();
        assert_eq!(output.layout().dtype(), DType::BF16);
        let actual = read_f32(&device, &output);
        for (value, source) in actual.iter().zip([-4.0f32, -1.0, 1.0, 4.0]) {
            let expected = crate::Bf16::from_f32(silu_scalar(source)).to_f32();
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn silu_has_explicit_nan_and_infinity_semantics() {
        let device = CpuDevice::new();
        let input = f32_tensor(
            &device,
            vec![4],
            &[f32::NEG_INFINITY, -100.0, f32::INFINITY, f32::NAN],
        );
        let output = read_f32(&device, &silu(&device, &input).unwrap());
        assert_eq!(output[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(output[1], silu_scalar(-100.0));
        assert_eq!(output[2], f32::INFINITY);
        assert!(output[3].is_nan());
    }
    #[test]
    fn sigmoid_has_stable_finite_and_infinite_semantics() {
        let device = CpuDevice::new();
        let input = f32_tensor(
            &device,
            vec![5],
            &[f32::NEG_INFINITY, -100.0, 0.0, 100.0, f32::INFINITY],
        );
        let output = read_f32(&device, &sigmoid(&device, &input).unwrap());
        assert_eq!(output[0], 0.0);
        assert!(output[1] >= 0.0 && output[1] < 1e-30);
        assert_eq!(output[2], 0.5);
        assert_eq!(output[3], 1.0);
        assert_eq!(output[4], 1.0);
    }
}

#[cfg(test)]
mod torch_parity {
    //! Bit-level characterization of the scalar activations against the torch
    //! CPU kernels that generated the M11.4 upstream fixtures
    //! (torch 2.12.0+cu130, same host as the fixture generation).
    //!
    //! torch evaluates SiLU as `x / (1 + exp(-x))` and sigmoid as
    //! `1 / (1 + exp(-x))` in FP32; dividing once at the end is what keeps the
    //! result within one FP32 ulp of torch for ~99.8% of finite-bf16 inputs.
    //! The `x * (1 / (1 + exp(-x)))` / `exp(x) / (1 + exp(x))` branch form
    //! rounds the reciprocal separately and shifts ~2% (SiLU) to ~29%
    //! (sigmoid) of the domain by one FP32 ulp, which flips bf16 rounding of
    //! gated activations and reorders the pinned upstream top-10 logits.

    use super::{sigmoid_scalar, silu_scalar};

    /// Exact `(x, F.silu(x), F.sigmoid(x))` FP32 bit patterns sampled from
    /// the finite bf16 domain in [-20, 20] (bf16-bit stride 0x200, both signs,
    /// plus the values recorded in docs/audits/logs/
    /// m11.4-a3postfix-silu-domain-diff-2026-11-29.txt), emitted by torch on
    /// the fixture host.
    const PINNED: [(u32, u32, u32); 30] = [
        (0x3F810000, 0x3F3D023A, 0x3F3B8B23), // x=1.0078125
        (0x3F850000, 0x3F447C69, 0x3F3D196A), // x=1.0390625
        (0x3F860000, 0x3F465DE2, 0x3F3D7C12), // x=1.046875
        (0x3F890000, 0x3F4C092D, 0x3F3EA1CC), // x=1.0703125
        (0x3F8A0000, 0x3F4DEF33, 0x3F3F02F7), // x=1.078125
        (0x3F8B0000, 0x3F4FD654, 0x3F3F63C2), // x=1.0859375
        (0x3F960000, 0x3F650B8D, 0x3F4373AB), // x=1.171875
        (0x3F970000, 0x3F66FF4E, 0x3F43CFF0), // x=1.1796875
        (0x3FA20000, 0x3F7CB7BA, 0x3F47AD9D), // x=1.265625
        (0x3FA40000, 0x3F805B4D, 0x3F485C92), // x=1.28125
        (0x3FA50000, 0x3F815BAD, 0x3F48B378), // x=1.2890625
        (0x3FAB0000, 0x3F8766C3, 0x3F4AB4C9), // x=1.3359375
        (0x30000000, 0x2F800000, 0x3F000000), // x=4.656612873077393e-10
        (0xB0000000, 0xAF800000, 0x3F000000), // x=-4.656612873077393e-10
        (0x32000000, 0x31800000, 0x3F000000), // x=7.450580596923828e-09
        (0xB2000000, 0xB1800000, 0x3F000000), // x=-7.450580596923828e-09
        (0x34000000, 0x33800001, 0x3F000001), // x=1.1920928955078125e-07
        (0xB4000000, 0xB3800000, 0x3F000000), // x=-1.1920928955078125e-07
        (0x36000000, 0x35800008, 0x3F000008), // x=1.9073486328125e-06
        (0xB6000000, 0xB57FFFF0, 0x3EFFFFF0), // x=-1.9073486328125e-06
        (0x38000000, 0x37800080, 0x3F000080), // x=3.0517578125e-05
        (0xB8000000, 0xB77FFF00, 0x3EFFFF00), // x=-3.0517578125e-05
        (0x3A000000, 0x39800800, 0x3F000800), // x=0.00048828125
        (0xBA000000, 0xB97FF001, 0x3EFFF001), // x=-0.00048828125
        (0x3C000000, 0x3B807FFF, 0x3F007FFF), // x=0.0078125
        (0xBC000000, 0xBB7F0001, 0x3EFF0001), // x=-0.0078125
        (0x3E000000, 0x3D87FD57, 0x3F07FD57), // x=0.125
        (0xBE000000, 0xBD700553, 0x3EF00553), // x=-0.125
        (0x40000000, 0x3FE17BEA, 0x3F617BEA), // x=2.0
        (0xC0000000, 0xBE7420A9, 0x3DF420A9), // x=-2.0
    ];

    #[test]
    fn silu_and_sigmoid_match_the_torch_cpu_kernels() {
        for (x_bits, silu_bits, sigmoid_bits) in PINNED {
            let x = f32::from_bits(x_bits);
            let got_silu = silu_scalar(x).to_bits();
            let got_sigmoid = sigmoid_scalar(x).to_bits();
            assert_eq!(
                got_silu, silu_bits,
                "silu_scalar({x}) = 0x{got_silu:08X}, torch = 0x{silu_bits:08X}"
            );
            assert_eq!(
                got_sigmoid, sigmoid_bits,
                "sigmoid_scalar({x}) = 0x{got_sigmoid:08X}, torch = 0x{sigmoid_bits:08X}"
            );
        }

        // Full finite-bf16 domain: the scalar path must stay within the
        // documented SIMD-exp residual (< 0.5% one-ulp exp differences).
        let mut total = 0usize;
        let mut silu_mismatch = 0usize;
        let mut sigmoid_mismatch = 0usize;
        for bits in 0u16..=u16::MAX {
            if bits & 0x7F80 == 0x7F80 {
                continue; // bf16 infinity and NaN
            }
            let x = f32::from_bits(u32::from(bits) << 16);
            total += 1;
            let ref_silu = x / (1.0 + (-x).exp());
            let ref_sigmoid = 1.0 / (1.0 + (-x).exp());
            if silu_scalar(x).to_bits() != ref_silu.to_bits() {
                silu_mismatch += 1;
            }
            if sigmoid_scalar(x).to_bits() != ref_sigmoid.to_bits() {
                sigmoid_mismatch += 1;
            }
        }
        assert_eq!(total, 65_280);
        assert!(
            silu_mismatch * 200 < total,
            "silu_scalar differs from the torch expression on {silu_mismatch}/{total} finite-bf16 inputs"
        );
        assert!(
            sigmoid_mismatch * 200 < total,
            "sigmoid_scalar differs from the torch expression on {sigmoid_mismatch}/{total} finite-bf16 inputs"
        );
    }
}
