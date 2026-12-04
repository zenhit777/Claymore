//! M11.5 kernel-order parity for the Clover CUDA primitives (issue #52).
//
// The libm transcriptions below mirror the glibc C statement-for-statement
// (declarations separated from their uses, early `return`s in branches) so a
// reviewer can diff them against `e_logf.c`/`s_log1pf.c` line by line. Those
// idioms are intentional, not Rust style.
#![allow(
    clippy::needless_return,
    clippy::needless_late_init,
    // `(x - x) / (x - x)` is glibc's own invalid-NaN idiom from math_errf.c;
    // `eq_op` must not "fix" a faithful port.
    clippy::eq_op,
    // C literals like `0x1.5p-2` are transcribed at double precision and then
    // cast; rewriting them re-derives the constants.
    clippy::excessive_precision,
    // Kernel transcriptions keep the CUDA kernel's parameter list and
    // index arithmetic verbatim: same arity, same `arr[i]` loops as the
    // `blockIdx/threadIdx` strides in `clover.cu`.
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::assign_op_pattern
)]
//
//!
//! This test holds a Rust transcription of every arithmetic step of the 14
//! Clover kernels in `crates/claymore-cuda/kernels/clover.cu` (the same
//! expression tree, the same reduction order, the same narrowing points, the
//! same branch guards) and asserts bit-exact equality against the CPU
//! references they implement: `claymore-tensor/src/clover_gdn.rs`,
//! `clover_router.rs`, `ops.rs`, `activations.rs` and `diffusion.rs`.
//!
//! **The transcription *is* the device semantics for this proof; no GPU is
//! touched.** Hardware execution of `clover.ptx` is a separate, hardware-gated
//! suite (`crates/claymore-memory/tests/hardware_m11_5_clover_primitives.rs`,
//! `#[ignore]`d); nothing here initialises a CUDA driver, allocates device
//! memory, or runs a kernel. What is proven on the CPU is that the arithmetic
//! the kernels perform — as written in `clover.cu`, which is the source of
//! truth for the checked-in PTX — equals the reference bit for bit. If a
//! kernel's order changes, the transcription here must change with it and the
//! equality must still hold; that is the point of the test. A transcription
//! that fails against the reference is a real kernel/reference divergence, and
//! neither side is adjusted to make this file pass: it is reported.
//!
//! ## The transcendental contract, and the oracle
//!
//! `clover.cu` never calls the device intrinsics for `expf`, `log1pf` and
//! `logf`; it calls the literal glibc-2.39 transcriptions in
//! `kernels/claymore_math.cuh` (`claymore_expf`) and
//! `kernels/clover_math.cuh` (`claymore_log1pf`, `claymore_logf`). The
//! transcriptions below mirror those ports, so they are host-independent. The
//! CPU references, in contrast, call the *installed* libm (`f32::exp`,
//! `f32::ln_1p`, `f32::ln`). The oracle for both is glibc 2.39 — the release
//! of the campaign host that produced the golden inputs and measured the
//! CUDA-to-CPU bit parity (`ldd (Ubuntu GLIBC 2.39-0ubuntu8.12) 2.39`), exactly
//! as in `crates/claymore-model-gemma/tests/kernel_order_parity.rs`, whose
//! methodology this file reuses. On a host whose libm is not the oracle, the
//! reference is not measuring the pinned semantics, so the op-level comparisons
//! announce a skip instead of asserting a moving target (see
//! [`glibc_log_tables::installed_libm_matches_the_pinned_oracle`]); the pinned
//! tables are still asserted in full, on every host.
//!
//! Two tiers, per port:
//!   * tier one, on **every** host: the port must keep producing the glibc 2.39
//!     results committed in `tests/data/glibc_2_39_log1pf.bin` and
//!     `glibc_2_39_logf.bin` (written by the `#[ignore]`d
//!     `regenerate_glibc_2_39_log_tables`, same `CMP1` container, same
//!     decimated-pitch convention as the M10 tables);
//!   * tier two, only when the installed libm agrees with those tables: the
//!     port must also equal the installed libm on **every swept input**, which
//!     keeps the dense pitch under contract where the tables do not reach.
//!
//! `expf` reuses the single committed M10 table
//! (`claymore-model-gemma/tests/data/glibc_2_39_expf.bin`) rather than
//! duplicating it; re-asserting it here is what pins the `claymore_expf`
//! transcription this file depends on.
//!
//! ## Rounding points
//!
//! `clover.cu` is built `-fmad=false`, so `a * b + c` in the kernels is a
//! rounded multiply and a rounded add, and only the explicit `fmaf` sites are
//! fused. Every transcription site therefore cites the reference line it
//! mirrors: fused where the reference writes `mul_add` (`clover_gdn::dot`,
//! `diffusion::attention_with_score_policy`), separate `*` and `+=` where the
//! reference writes a plain add (conv taps, preview accumulation, the sum of
//! squares). BF16 narrows happen only at the reference's rounding points, with
//! the exact `Bf16::from_f32` rule (RNE, every NaN canonicalized to `0x7FC0`),
//! which is asserted against the kernel's `claymore_bf16_bits_cpu` port in
//! [`bf16_narrowing_ports_match_the_rust_rule`].
//!
//! ## Seeds and sizes
//!
//! All inputs come from a deterministic SplitMix64 stream (fixed seeds, no
//! standard-library RNG) mixed with the crafted pools in
//! [`ADVERSARIAL_F32`] / [`ADVERSARIAL_BF16`], each of which documents the
//! branch or rounding boundary it exists to cover. Every tensor stays under
//! ~2000 elements so the whole suite runs in well under a second per kernel.
//! BF16 comparisons are always on raw `u16` bit patterns.
//! NaN and overflowing magnitudes are throttled in the inputs whose reduction
//! they would poison wholesale ([`SplitMix64::cold`],
//! [`SplitMix64::exponent_arg`]); each kernel still receives NaN, both NaN
//! payloads, infinities and the saturation branches, and every test prints how
//! many words it compared as NaN-vs-NaN so the coverage is visible.
//!
//! ## What FP32 NaN payloads are not
//!
//! For FP32 outputs, a word that is NaN on both sides is compared as "both are
//! NaN" and counted ([`check_bits_nan_equal`]); every other word is compared
//! bit-for-bit, and a NaN against a number is a hard failure. IEEE 754-2019
//! §6.2 leaves the sign and payload of a propagated NaN unspecified, and the two
//! sides really do disagree for the *same* arithmetic: the reference's
//! `input.iter().map(|x| x * x).sum()` over a row holding both `+NaN` and
//! `-NaN` folds to `0xffc00000` where the kernel's sequential `sum += x * x`
//! folds to `0x7fc00000`. BF16 outputs are always compared strictly, because
//! both sides canonicalize every NaN to `0x7FC0`.
//!
//! ## Fixed kernel defects, pinned as parity
//!
//! Two real defects that this suite first found in the kernel sources are fixed
//! there and pinned here as strict equality, so they cannot regress silently.
//!
//! * **`claymore_logf` (`clover_math.cuh`) is now glibc 2.39 `logf`.** It used to
//!   differ through three literals: the `claymore_logf_invc` slots 3..8 carried
//!   exponent fields 3-5 bits too low (`0x3FC3C995B0B80385` for glibc's
//!   `0x3FF3C995B0B80385`, so `r = z * invc - 1` left the range the polynomial
//!   approximates), the pipelined polynomial was evaluated with the coefficient
//!   indices rotated (`poly[0] * r + poly[1]` then `poly[2] * r2`, where glibc
//!   writes `A[1] * r + A[2]` then `A[0] * r2`), and the subnormal normalization
//!   recursed on the wrapped bit pattern instead of falling through with it
//!   (`logf(2^-149)` came out NaN). On the only domain the kernels reach,
//!   `(valid_count as f32) / 32.0f` with `valid_count` in `1..=1024`
//!   (`clover.cu:358`), that had been 989 differing FP32 results of 1024, 389 of
//!   them still after BF16 narrowing, and it moved `block_preview` outputs. It is
//!   now bit-exact everywhere: [`glibc_log_tables::claymore_logf_matches_glibc_2_39_bit_for_bit`]
//!   (pinned table + full sweep + the independent `e_logf.c`-verbatim oracle),
//!   [`glibc_log_tables::logf_invc_table_matches_glibc_data`],
//!   [`glibc_log_tables::logf_polynomial_uses_glibc_coefficient_indices`],
//!   [`glibc_log_tables::logf_subnormal_normalization_matches_glibc`],
//!   [`glibc_log_tables::claymore_logf_reachable_domain_matches_glibc`], and
//!   [`block_preview_calibration_has_no_logf_divergence`].
//!   [`kernel_block_preview`] therefore uses the kernel's own transcription of
//!   `claymore_logf` directly — no injected logarithm anywhere in this file.
//!   [`glibc_log_tables::logf_constants_match_the_kernel_header`] parses the
//!   header at test time and pins the table literals, the `invc` exponent fields,
//!   the polynomial read order and the non-recursive subnormal path.
//! * **The BF16 rotary tail (`clover.cu:808`) round-trips through
//!   `claymore_bf16_bits_cpu(claymore_bf16_bits_to_f32_cpu(..))`.** As a raw bit
//!   clone it kept a signaling-NaN payload that the reference's
//!   `Bf16::to_f32` + `Bf16::from_f32` round-trip canonicalizes to `0x7FC0`;
//!   pinned by [`rotary_bf16_tail_canonicalizes_the_signaling_nan_payload`].

use claymore_core::MemoryTier;
use claymore_device::{CpuDevice, DType, Device};
use claymore_tensor::{
    attention_fp32_scores, block_conv_silu, block_preview, causal_conv_silu, gdn_gates,
    recurrent_commit, rms_norm_silu_gate, rotary_embed_partial, router_top_k_clover, silu_mul_up,
    Bf16, GdnDimensions, GdnOutputDType, Tensor,
};

// ---------------------------------------------------------------------------
// Bit-level helpers
// ---------------------------------------------------------------------------

fn bits_of(value: f32) -> u32 {
    value.to_bits()
}

fn f32_of_bits(bits: u32) -> f32 {
    f32::from_bits(bits)
}

fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Bit-exact comparison of a transcription's FP32 output against the CPU
/// reference. Fails on the first word that is not the same bit pattern;
/// returns the number of words compared (the per-kernel counts the acceptance
/// criteria ask for).
fn check_bits(label: &str, got: &[u32], want: &[u32]) -> u64 {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: the transcription emitted {} values, the reference {} ",
        got.len(),
        want.len()
    );
    for (index, (lhs, rhs)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            lhs,
            rhs,
            "{label}[{index}]: kernel={:08x} ({}) reference={:08x} ({})",
            lhs,
            f32_of_bits(*lhs),
            rhs,
            f32_of_bits(*rhs)
        );
    }
    got.len() as u64
}

/// Bit-exact comparison for the FP32 outputs of the op kernels, with the one
/// escape IEEE-754 forces on any such contract: when **both** sides are a NaN
/// the test asserts that both are NaN, but it does not compare the sign and
/// payload.
///
/// IEEE 754-2019 §6.2 leaves the sign and payload of a propagated NaN
/// unspecified: `ADDSD`/`MULSD` return whichever operand's NaN they happen to
/// select, `SQRTSD` may flip the sign of a NaN, and the device and the host
/// select differently even for the *same* operation. The ambiguity is not even
/// stable between two equivalent folds on this host: the reference's
/// `input.iter().map(|x| x * x).sum()` over a row containing both `+NaN` and
/// `-NaN` gives `0xffc00000` where the kernel's sequential `sum += x * x` gives
/// `0x7fc00000` for the same input (this is the `rms_norm_silu_gate` row at
/// seed 51, `1x64`, `epsilon = 0`). Asserting the payload would assert the
/// host's NaN selection, not the kernel's arithmetic.
///
/// Everything else stays bit-exact, and a NaN on one side against a number on
/// the other is a hard failure, so no real divergence is hidden. BF16 outputs
/// never need this: both sides narrow every NaN to `0x7FC0`
/// ([`cuda_bf16_bits_cpu`] / `Bf16::from_f32`) and are compared strictly.
///
/// Returns the words compared and adds the words that were NaN on both sides
/// to `both_nan`.
fn check_bits_nan_equal(label: &str, got: &[u32], want: &[u32], both_nan: &mut u64) -> u64 {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: the transcription emitted {} values, the reference {} ",
        got.len(),
        want.len()
    );
    let mut compared = 0u64;
    for (index, (lhs, rhs)) in got.iter().zip(want).enumerate() {
        compared += 1;
        let (left, right) = (f32_of_bits(*lhs), f32_of_bits(*rhs));
        if left.is_nan() && right.is_nan() {
            *both_nan += 1;
            continue;
        }
        assert_eq!(
            lhs, rhs,
            "{label}[{index}]: kernel={lhs:08x} ({left:?}) reference={rhs:08x} ({right:?})",
        );
    }
    compared
}

/// Bit-exact comparison of a BF16 transcription against the raw `u16` bit
/// patterns the reference stored.
fn check_bf16(label: &str, got: &[u16], want: &[u16]) -> u64 {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: the transcription emitted {} values, the reference {} ",
        got.len(),
        want.len()
    );
    for (index, (lhs, rhs)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            lhs, rhs,
            "{label}[{index}]: kernel={lhs:04x} reference={rhs:04x}"
        );
    }
    got.len() as u64
}

// ---------------------------------------------------------------------------
// Tensor plumbing for the tensor-typed references (ops.rs, diffusion.rs,
// clover_router.rs). Inputs are written as raw bit patterns so the crafted
// adversarial values reach the reference unmodified.
// ---------------------------------------------------------------------------

fn device() -> CpuDevice {
    CpuDevice::new()
}

fn f32_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    host_tensor(device, shape, DType::F32, bytes)
}

fn bf16_bit_tensor(device: &CpuDevice, shape: Vec<usize>, bits: &[u16]) -> Tensor {
    let mut bytes = Vec::with_capacity(bits.len() * 2);
    for bit in bits {
        bytes.extend_from_slice(&bit.to_ne_bytes());
    }
    host_tensor(device, shape, DType::BF16, bytes)
}

fn host_tensor(device: &CpuDevice, shape: Vec<usize>, dtype: DType, bytes: Vec<u8>) -> Tensor {
    let mut storage = device
        .allocate(MemoryTier::Host, bytes.len() as u64)
        .unwrap();
    device.write(storage.as_mut(), 0, &bytes).unwrap();
    Tensor::new(storage, shape, dtype).unwrap()
}

fn read_f32_bits(device: &CpuDevice, tensor: &Tensor) -> Vec<u32> {
    let bytes = read_bytes(device, tensor);
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn read_bf16_bits(device: &CpuDevice, tensor: &Tensor) -> Vec<u16> {
    let bytes = read_bytes(device, tensor);
    bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn read_bytes(device: &CpuDevice, tensor: &Tensor) -> Vec<u8> {
    device
        .read(
            tensor.storage(),
            tensor.offset_bytes(),
            tensor.layout().span_bytes(),
        )
        .unwrap()
}

/// The kernel's `int32_t output_dtype` parameter: 0 = F32, 1 = BF16, never a
/// silent default (mirrors `claymore_round_activation`).
const DTYPE_F32: i32 = 0;
const DTYPE_BF16: i32 = 1;

fn dtype_code(dtype: GdnOutputDType) -> i32 {
    match dtype {
        GdnOutputDType::F32 => DTYPE_F32,
        GdnOutputDType::BF16 => DTYPE_BF16,
    }
}

// ---------------------------------------------------------------------------
// Crafted inputs. Each value exists to cover a specific branch or rounding
// boundary of the kernels; the comment states which.
// ---------------------------------------------------------------------------

/// FP32 bit patterns. The pool is sampled by [`SplitMix64::adversarial`].
const ADVERSARIAL_F32: &[u32] = &[
    0x0000_0000, // +0.0: exact zero; silu(0) = 0/(1+1); `fmaxf(x, 0)` picks the zero
    0x8000_0000, // -0.0: sign of zero through `fmaxf(x, 0)`, the mask multiply and the BF16 store
    0x3f80_0000, // +1.0: exact in BF16; the logf early return; silu(1) = 1/(1+e^-1)
    0xbf80_0000, // -1.0: makes `1.0 + x` exactly 0 inside log1pf, and `1 - (-1)` in softplus
    0x0000_0001, // 2^-149, smallest subnormal: BF16 truncation to zero with a set sticky bit
    0x0040_0000, // 2^-129 subnormal: BF16 rounds a subnormal up to the smallest normal
    0x007f_ffff, // largest subnormal: BF16 rounds up to 2^-126 (normal carries out of the subnormals)
    0x0080_0000, // 2^-126, smallest normal
    0x3380_0000, // 2^-24: exact BF16 rounding-bit tie, rounds to even (down)
    0x3380_0001, // the same tie with the sticky bit set: rounds up
    0x3f80_8000, // 1 + 2^-8: exact BF16 tie between 1.0 and 1.0 + 2^-7, ties to even (down)
    0x3f80_8001, // the same tie with sticky: rounds up to 1.0 + 2^-7
    0x7f7f_ffff, // FLT_MAX: BF16 round-to-nearest carries out to +inf; exp overflow probe
    0xff7f_ffff, // -FLT_MAX: BF16 carries out to -inf
    0x42b1_7217, // 88.722839: the expf overflow threshold itself (largest non-inf result)
    0x42b1_7218, // one ulp above: `claymore_expf` returns +inf, so softplus becomes +inf
    0xc2cf_f1b4, // -103.97640: the expf underflow threshold itself (subnormal result, not zero)
    0xc2cf_f1b5, // one ulp below: `claymore_expf` returns exactly +0.0
    0x42d0_0000, // +104.0: expf(+104) = +inf, so log1pf(+inf) must return +inf
    0xc2d0_0000, // -104.0: expf(-104) = 0, so log1pf(0) must return exactly +0.0
    0x4220_0000, // 40.0: expf(-40) ~ 2^-58 drops into log1pf's `|x| < 2^-54 -> return x` branch
    0x41a0_0000, // 20.0: expf(-20) ~ 2^-29 sits on the `|x| < 2^-29` branch boundary
    0x3f2a_aaab, // 0.66666669: the log1pf port's 2/3 coefficient, a neighbouring mantissa
    0x3f00_0000, // 0.5: the `k != 0` normalization path, u exactly on a binade edge
    0x7f80_0000, // +inf: silu(+inf) = +inf, log1pf(+inf) = +inf, expf(+inf) = +inf
    0xff80_0000, // -inf: silu(-inf) = -0.0, expf(-inf) = +0.0, sigmoid(-inf) = 0.0
    0x7fc0_0000, // quiet NaN: propagates through every sum, product and reduction
    0x7f80_0001, // signaling NaN payload: the BF16 store canonicalizes it to 0x7fc0
    0xffc0_0000, // negative quiet NaN: sign must survive `fmaxf`/`fabsf` handling
];

/// BF16 bit patterns for the BF16-typed kernels.
const ADVERSARIAL_BF16: &[u16] = &[
    0x0000, // +0
    0x8000, // -0: the mask multiply and the store keep the sign
    0x3f80, // +1
    0xbf80, // -1: rotary's `second * sin` cancellation
    0x3f00, // +0.5
    0xbf00, // -0.5
    0x0001, // 2^-133: smallest BF16 subnormal
    0x007f, // largest BF16 subnormal
    0x0080, // 2^-126: smallest normal
    0x7f7f, // 3.3895e38, largest finite BF16: products overflow to +inf
    0xff7f, // its negation
    0x7f80, // +inf
    0xff80, // -inf
    0x7fc0, // canonical quiet NaN
    0x7f81, // signaling NaN payload: `Bf16::to_f32` quiets it, `__bfloat162float` does not
    0xff81, // negative signaling NaN
];

/// Deterministic SplitMix64 (no standard-library RNG, so the corpus cannot
/// move with a toolchain update).
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    fn sign(&mut self) -> u32 {
        if self.next_u64() & 1 == 0 {
            0
        } else {
            0x8000_0000
        }
    }

    /// A crafted value from [`ADVERSARIAL_F32`]. The three NaN payloads are
    /// drawn one sixteenth as often as the other entries: every adversarial
    /// boundary (+inf, -inf, FLT_MAX, the expf thresholds, the BF16 ties, the
    /// subnormals) keeps its full frequency, while a NaN that would poison a
    /// whole reduction or a persistent state row stays rare.
    fn adversarial(&mut self) -> f32 {
        let mut value = f32_of_bits(ADVERSARIAL_F32[self.below(ADVERSARIAL_F32.len())]);
        while value.is_nan() && self.below(16) != 0 {
            value = f32_of_bits(ADVERSARIAL_F32[self.below(ADVERSARIAL_F32.len() - 3)]);
        }
        value
    }

    /// A finite value with a random sign, an exponent in 2^-40..2^40 and a
    /// random mantissa: exercises the ordinary rounding paths.
    fn sane(&mut self) -> f32 {
        let exponent = (self.below(81) as u32 + (127 - 40)) << 23;
        let mantissa = (self.next_u64() & 0x007F_FFFF) as u32;
        f32_of_bits(exponent | mantissa | self.sign())
    }

    /// Any bit pattern at all: subnormals, infinities and NaN payloads.
    fn wild(&mut self) -> f32 {
        f32_of_bits((self.next_u64() >> 32) as u32)
    }

    /// The default mixture: a quarter crafted, a majority finite, a fifth
    /// arbitrary bits. NaN draws are throttled to one in sixteen: a single NaN
    /// in a `recurrent_commit` state row, an attention score or a conv history
    /// window poisons everything derived from it, so at the mixture's natural
    /// ~3% rate the corpora of the recurrent kernels collapse into NaN-vs-NaN
    /// comparisons and stop proving any arithmetic. NaN coverage stays, and
    /// [`SplitMix64::values`] guarantees it explicitly.
    fn value(&mut self) -> f32 {
        let mut value = match self.below(100) {
            0..=24 => self.adversarial(),
            25..=79 => self.sane(),
            _ => self.wild(),
        };
        if value.is_nan() && self.below(16) != 0 {
            value = self.sane();
        }
        value
    }

    /// A finite variant of [`SplitMix64::value`], for the inputs a reference
    /// rejects when non-finite (router logits, attention scale).
    fn finite(&mut self) -> f32 {
        let mut value = self.value();
        while !value.is_finite() {
            value = self.sane();
        }
        value
    }

    /// A NaN-free **and** magnitude-capped member of the mixture: an input where
    /// a NaN or an overflowing operand would cascade through a whole reduction or
    /// a persistent state row (`recurrent_commit`'s key/value tensors,
    /// `block_preview`'s key, the attention keys and values,
    /// `rms_norm_silu_gate`'s row of squares) and drown the arithmetic in
    /// NaN-vs-NaN comparisons. Without the cap a single pair of 1e38 operands in
    /// an attention inner product turns the score into `+inf`, and two `+inf`
    /// scores turn the softmax into `inf - inf = NaN`: that alone accounted for
    /// a third of the attention comparisons. The same tests keep NaN and the
    /// unbounded magnitudes in their sibling inputs, and `recurrent_commit` and
    /// `block_preview` pin the expf saturation branches in deterministic blocks,
    /// so propagation is still proven; each test prints its NaN-vs-NaN count.
    fn cold(&mut self) -> f32 {
        let mut value = self.value();
        while value.is_nan() || !value.is_finite() || value.abs() > 1_073_741_824.0 {
            value = self.small();
        }
        value
    }

    /// A finite value with a random sign, an exponent in 2^-30..2^30 and a random
    /// mantissa: the magnitude range in which an inner product of eight terms
    /// cannot overflow.
    fn small(&mut self) -> f32 {
        let exponent = (self.below(61) as u32 + (127 - 30)) << 23;
        let mantissa = (self.next_u64() & 0x007F_FFFF) as u32;
        f32::from_bits(exponent | mantissa | self.sign())
    }

    fn values_cold(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.cold()).collect()
    }

    /// An exponent argument: `|x| <= 32` on a 1/1024 grid, so that `expf(x)`
    /// stays finite and the decay it produces cannot turn a state row into
    /// `inf - inf`. Used for the bulk corpora of `recurrent_commit` and
    /// `block_preview`; the expf overflow/underflow branches are pinned in
    /// deterministic dedicated cases instead, where the poisoning stays in one
    /// row instead of cascading through every later token.
    fn exponent_arg(&mut self) -> f32 {
        let magnitude = (self.next_u64() % (32 * 1024)) as f32 / 1024.0;
        if self.next_u64() & 1 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    /// [`SplitMix64::value`] over `len` elements. NaN reaches the tensors only
    /// through the throttled mixture (see [`SplitMix64::value`]); the tests print
    /// how many words each kernel compared as NaN-vs-NaN, which is the NaN
    /// coverage evidence.
    fn values(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.value()).collect()
    }

    fn finite_values(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.finite()).collect()
    }

    /// A validity flag: the kernels read these as FP32 and test `!= 0.0f`, so
    /// -0.0 marks an invalid token and NaN marks a valid one — both sides.
    fn flag(&mut self) -> f32 {
        match self.below(100) {
            0..=54 => 1.0,
            55..=79 => 0.0,
            80..=89 => -0.0,
            _ => self.value(),
        }
    }

    fn flags(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.flag()).collect()
    }

    fn bf16_bits(&mut self) -> u16 {
        if self.below(100) < 40 {
            ADVERSARIAL_BF16[self.below(ADVERSARIAL_BF16.len())]
        } else {
            (self.next_u64() >> 32) as u16
        }
    }

    fn bf16_bit_values(&mut self, len: usize) -> Vec<u16> {
        (0..len).map(|_| self.bf16_bits()).collect()
    }
}

/// Turn FP32 validity flags into the reference's `&[bool]`. Both the CUDA
/// kernels (`valid[token] != 0.0f`) and the reference (`clover_gdn.rs:577
/// validity_flags`, `*flag != 0.0`) use the same non-zero test, so NaN marks a
/// valid token and -0.0 an invalid one on both sides.
fn flags_to_valid(flags: &[f32]) -> Vec<bool> {
    flags.iter().map(|flag| *flag != 0.0).collect()
}

/// Skip a reference-parity test on a host that is not the pinned oracle, with
/// the reason on stderr (mirrors the tier-two skip in `kernel_order_parity.rs`).
fn oracle_or_skip(name: &str) -> bool {
    if glibc_log_tables::installed_libm_matches_the_pinned_oracle() {
        true
    } else {
        eprintln!(
            "{name}: skipped. The CPU reference evaluates expf/ln_1p/ln with the installed \
             libm, so bit parity against it is only the pinned contract on a glibc-2.39 host; \
             this host's libm disagrees with the committed glibc 2.39 tables. The port tests \
             in glibc_log_tables still asserted those tables in full."
        );
        false
    }
}

// ---------------------------------------------------------------------------
// Transcription of the pinned libm ports of `claymore_math.cuh` and
// `clover_math.cuh`: expf, log1pf, logf, and the sweeps that pin them.
// ---------------------------------------------------------------------------

mod glibc_log_tables {
    use std::sync::LazyLock;

    use super::{cuda_bf16_bits_cpu, Bf16, ADVERSARIAL_BF16, ADVERSARIAL_F32};

    pub fn bits_of(value: f32) -> u32 {
        value.to_bits()
    }

    pub fn f32_of_bits(bits: u32) -> f32 {
        f32::from_bits(bits)
    }

    fn f64_of_bits(bits: u64) -> f64 {
        f64::from_bits(bits)
    }

    // -- `claymore_expf` (claymore_math.cuh), identical to the M10 mirror in
    //    kernel_order_parity.rs; the glibc EXP2F table is the same one.
    const EXP2F_TAB: [u64; 32] = [
        0x3ff0000000000000,
        0x3fefd9b0d3158574,
        0x3fefb5586cf9890f,
        0x3fef9301d0125b51,
        0x3fef72b83c7d517b,
        0x3fef54873168b9aa,
        0x3fef387a6e756238,
        0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715,
        0x3feef1a7373aa9cb,
        0x3feedea64c123422,
        0x3feece086061892d,
        0x3feebfdad5362a27,
        0x3feeb42b569d4f82,
        0x3feeab07dd485429,
        0x3feea47eb03a5585,
        0x3feea09e667f3bcd,
        0x3fee9f75e8ec5f74,
        0x3feea11473eb0187,
        0x3feea589994cce13,
        0x3feeace5422aa0db,
        0x3feeb737b0cdc5e5,
        0x3feec49182a3f090,
        0x3feed503b23e255d,
        0x3feee89f995ad3ad,
        0x3feeff76f2fb5e47,
        0x3fef199bdd85529c,
        0x3fef3720dcef9069,
        0x3fef5818dcfba487,
        0x3fef7c97337b9b5f,
        0x3fefa4afa2a490da,
        0x3fefd0765b6e4540,
    ];

    pub fn cuda_expf(x: f32) -> f32 {
        let bits = x.to_bits();
        let abstop = (bits >> 20) & 0x7ff;
        if abstop >= 0x42b {
            if bits == 0xff80_0000 {
                return 0.0;
            }
            if abstop >= 0x7f8 {
                return x + x;
            }
            if x > f32_of_bits(0x42b1_7217) {
                return f32_of_bits(0x7f80_0000);
            }
            if x < f32_of_bits(0xc2cf_f1b4) {
                return 0.0;
            }
        }
        let invln = f64_of_bits(0x4047_1547_652B_82FE);
        let shift = f64_of_bits(0x4338_0000_0000_0000);
        let xd = x as f64;
        // The kernel computes these with `fma()`, so the mirror uses the fused
        // form: `mul_add` is Rust's fused multiply-add, not a multiply and an
        // add.
        let z = invln.mul_add(xd, shift);
        let ki = (z.to_bits() as i64) as u64;
        let kd = z - shift;
        let r = invln.mul_add(xd, -kd);
        // Unsigned wrap-around, as in C: the table entry and the exponent shift
        // are added modulo 2^64.
        let s = f64_of_bits(EXP2F_TAB[(ki % 32) as usize].wrapping_add(ki << 47));
        let a = r.mul_add(
            f64_of_bits(0x3ebc_6af8_4b91_2394),
            f64_of_bits(0x3f2e_bfce_50fa_c4f3),
        );
        let r2 = r * r;
        let y = r.mul_add(f64_of_bits(0x3f96_2e42_ff0c_52d6), 1.0);
        (a.mul_add(r2, y) * s) as f32
    }

    // -- `claymore_log1pf` (clover_math.cuh, a literal transcription of
    //    glibc 2.39 `sysdeps/ieee754/flt-32/s_log1pf.c`). The FP-exception
    //    helpers of the C source never change the returned value and are
    //    omitted, exactly as in the header.
    pub fn cuda_log1pf(x: f32) -> f32 {
        const LN2_HI: f32 = f32::from_bits(0x3f31_7180);
        const LN2_LO: f32 = f32::from_bits(0x3717_f7d1);
        const LP1: f32 = f32::from_bits(0x3f2a_aaab);
        const LP2: f32 = f32::from_bits(0x3ecc_cccd);
        const LP3: f32 = f32::from_bits(0x3e92_4925);
        const LP4: f32 = f32::from_bits(0x3e63_8e29);
        const LP5: f32 = f32::from_bits(0x3e3a_3325);
        const LP6: f32 = f32::from_bits(0x3e1c_d04f);
        const LP7: f32 = f32::from_bits(0x3e17_8897);

        // Declared separately, as in the C source, because each branch of the
        // argument reduction assigns them exactly once.
        let hfsq;
        let mut f = 0.0f32;
        let mut c = 0.0f32;
        let s;
        let z;
        let r;
        let mut u;
        let mut k: i32;
        let mut hu: i32 = 0;

        let hx = x.to_bits() as i32;
        let ax = hx & 0x7fff_ffff;

        k = 1;
        if hx < 0x3ed4_13d7 {
            // x < 0.41422
            if ax >= 0x3f80_0000 {
                // x <= -1.0
                if x == -1.0 {
                    return f32::NEG_INFINITY; // log1p(-1) = -inf
                } else {
                    return (x - x) / (x - x); // log1p(x < -1) = NaN
                }
            }
            if ax < 0x3100_0000 {
                // |x| < 2^-29
                if ax < 0x2480_0000 {
                    // |x| < 2^-54
                    return x;
                } else {
                    return x - x * x * 0.5;
                }
            }
            if hx > 0 || hx <= 0xbe95_f61fu32 as i32 {
                // -0.2929 < x < 0.41422
                k = 0;
                f = x;
                hu = 1;
            }
        }
        if hx >= 0x7f80_0000 {
            return x + x; // +inf and NaN pass through
        }
        if k != 0 {
            if hx < 0x5a00_0000 {
                u = 1.0 + x;
                hu = u.to_bits() as i32;
                k = (hu >> 23) - 127;
                // correction term
                c = if k > 0 { 1.0 - (u - x) } else { x - (u - 1.0) };
                c /= u;
            } else {
                u = x;
                hu = u.to_bits() as i32;
                k = (hu >> 23) - 127;
                c = 0.0;
            }
            hu &= 0x007f_ffff;
            if (hu as u32) < 0x0035_04f7 {
                u = f32::from_bits((hu as u32) | 0x3f80_0000); // normalize u
            } else {
                k += 1;
                u = f32::from_bits((hu as u32) | 0x3f00_0000); // normalize u/2
                hu = (0x0080_0000 - hu) >> 2;
            }
            f = u - 1.0;
        }
        hfsq = 0.5 * f * f;
        if hu == 0 {
            // |f| < 2^-20
            if f == 0.0 {
                if k == 0 {
                    return 0.0;
                } else {
                    c += k as f32 * LN2_LO;
                    return k as f32 * LN2_HI + c;
                }
            }
            r = hfsq * (1.0 - 0.66666666666666666f32 * f);
            if k == 0 {
                return f - r;
            } else {
                return k as f32 * LN2_HI - ((r - (k as f32 * LN2_LO + c)) - f);
            }
        }
        s = f / (2.0 + f);
        z = s * s;
        r = z * (LP1 + z * (LP2 + z * (LP3 + z * (LP4 + z * (LP5 + z * (LP6 + z * LP7))))));
        if k == 0 {
            return f - (hfsq - s * (hfsq + r));
        } else {
            return k as f32 * LN2_HI - ((hfsq - (s * (hfsq + r) + (k as f32 * LN2_LO + c))) - f);
        }
    }

    // -- `claymore_logf` (clover_math.cuh, a literal transcription of glibc
    //    2.39 `e_logf.c` with the `__logf_data` table; LOGF_TABLE_BITS = 4,
    //    LOGF_POLY_ORDER = 4). The `math_errf.c` helpers return the plain IEEE
    //    values, written out here as in the header.
    // Written out as the exact 16-digit bit patterns of the header, without
    // digit grouping, so a stray digit cannot slip in.
    const LOGF_INVC: [u64; 16] = [
        0x3FF661EC79F8F3BE,
        0x3FF571ED4AAF883D,
        0x3FF49539F0F010B0,
        0x3FF3C995B0B80385,
        0x3FF30D190C8864A5,
        0x3FF25E227B0B8EA0,
        0x3FF1BB4A4A1A343F,
        0x3FF12358F08AE5BA,
        0x3FF0953F419900A7,
        0x3FF0000000000000,
        0x3FEE608CFD9A47AC,
        0x3FECA4B31F026AA0,
        0x3FEB2036576AFCE6,
        0x3FE9C2D163A1AA2D,
        0x3FE886E6037841ED,
        0x3FE767DCF5534862,
    ];
    const LOGF_LOGC: [u64; 16] = [
        0xBFD57BF7808CAADE,
        0xBFD2BEF0A7C06DDB,
        0xBFD01EAE7F513A67,
        0xBFCB31D8A68224E9,
        0xBFC6574F0AC07758,
        0xBFC1AA2BC79C8100,
        0xBFBA4E76CE8C0E5E,
        0xBFB1973C5A611CCC,
        0xBFA252F438E10C1E,
        0x0000000000000000,
        0x3FAAA5AA5DF25984,
        0x3FBC5E53AA362EB4,
        0x3FC526E57720DB08,
        0x3FCBC2860D224770,
        0x3FD1058BC8A07EE1,
        0x3FD4043057B6EE09,
    ];
    const LOGF_POLY: [u64; 3] = [0xBFD00EA348B88334, 0x3FD5575B0BE00B6A, 0xBFDFFFFEF20A4123];
    const LOGF_LN2: u64 = 0x3FE62E42FEFA39EF;

    pub fn cuda_logf(x: f32) -> f32 {
        let mut ix = x.to_bits();

        // Fix sign of zero with downward rounding when x == 1.
        if ix == 0x3f80_0000 {
            return 0.0;
        }
        if ix.wrapping_sub(0x0080_0000) >= 0x7f80_0000 - 0x0080_0000 {
            // x < 0x1p-126 or inf or nan.
            if ix.wrapping_mul(2) == 0 {
                return f32::NEG_INFINITY; // __math_divzerof(1): -1/0 = -inf
            }
            if ix == 0x7f80_0000 {
                return x; // log(inf) == inf
            }
            if (ix & 0x8000_0000) != 0 || ix.wrapping_mul(2) >= 0xff00_0000 {
                return (x - x) / (x - x); // __math_invalidf
            }
            // x is subnormal, normalize it and fall through: glibc rewrites `ix`
            // in place and continues into the table reduction, so the wrapped
            // pattern is only ever used arithmetically. There is no second
            // evaluation of the logarithm and no re-entry of the special-case
            // prologue.
            ix = (x * 8388608.0f32).to_bits().wrapping_sub(23 << 23);
        }

        // x = 2^k z; where z is in range [OFF, 2*OFF] and exact.
        let tmp = ix.wrapping_sub(0x3f33_0000);
        let i = ((tmp >> (23 - 4)) % 16) as usize;
        let k = (tmp as i32) >> 23; // arithmetic shift
        let iz = ix.wrapping_sub(tmp & (0x1ff << 23));
        let invc = f64_of_bits(LOGF_INVC[i]);
        let logc = f64_of_bits(LOGF_LOGC[i]);
        let z = f32::from_bits(iz) as f64;

        // log(x) = log1p(z/c-1) + log(c) + k*Ln2
        let r = z * invc - 1.0;
        let y0 = logc + (k as f64) * f64_of_bits(LOGF_LN2);

        // Pipelined polynomial evaluation to approximate log1p(r), with glibc's
        // coefficient indices: `A[1] * r + A[2]`, then `A[0] * r2`. The kernel
        // is compiled -fmad=false, so these are separate double multiplies and
        // adds; Rust never contracts `a * b + c` either.
        let r2 = r * r;
        let mut y = f64_of_bits(LOGF_POLY[1]) * r + f64_of_bits(LOGF_POLY[2]);
        y = f64_of_bits(LOGF_POLY[0]) * r2 + y;
        y = y * r2 + (y0 + r);
        y as f32
    }

    // -------------------------------------------------------------------------
    // The pinned glibc 2.39 tables, the sweep convention, and the host probe.
    // -------------------------------------------------------------------------

    /// Sentinel inputs that identify the oracle, copied from
    /// `kernel_order_parity.rs`: swept points where a newer glibc (measured:
    /// the runner image `ubuntu-26.04`) differs from glibc 2.39, whose
    /// algorithms these ports implement. They are a host probe, never a
    /// tolerance.
    const SENTINELS_GLIBC_2_39: [(&str, u32, u32); 2] = [
        // expm1f(2^-23): the glibc 2.39 result is the argument exactly;
        // glibc >= 2.4x returns one ulp higher.
        ("expm1f", 0x3400_0000, 0x3400_0000),
        // tanhf(2^-7): glibc >= 2.4x returns one ulp higher.
        ("tanhf", 0x3c00_0000, 0x3bff_feaa),
    ];

    /// Reference results of glibc 2.39: magic `CMP1`, the entry count as a
    /// little-endian `u32`, then that many little-endian `(input bits, result
    /// bits)` pairs sorted by input bits.
    ///
    /// `expf` reuses the single committed M10 table instead of a duplicate
    /// copy; asserting it here is what pins the `cuda_expf` transcription this
    /// file's kernels run on. `log1pf`/`logf` are this crate's own tables,
    /// written by [`regenerate_glibc_2_39_log_tables`].
    const REFERENCE_GLIBC_2_39_EXPF: &[u8] =
        include_bytes!("../../claymore-model-gemma/tests/data/glibc_2_39_expf.bin");
    const REFERENCE_GLIBC_2_39_LOG1PF: &[u8] = include_bytes!("data/glibc_2_39_log1pf.bin");
    const REFERENCE_GLIBC_2_39_LOGF: &[u8] = include_bytes!("data/glibc_2_39_logf.bin");

    /// Parses a reference table, refusing anything that is not a sorted
    /// duplicate-free sequence of pairs. Same container as the M10 loader.
    pub fn reference_table(name: &str, blob: &[u8]) -> Vec<(u32, u32)> {
        if blob.len() < 8 || &blob[..4] != b"CMP1" {
            panic!(
                "{name}: the committed reference table is not a `CMP1` table ({} bytes). \
                 Regenerate it on the glibc 2.39 reference host with \
                 cargo test -p claymore-model-clover --test m11_5_clover_kernel_parity -- \
                 --ignored regenerate_glibc_2_39_log_tables",
                blob.len()
            );
        }
        let count = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
        if blob.len() != 8 + 8 * count {
            panic!(
                "{name}: the committed reference table announces {count} entries but holds {} \
                 -- regenerate it on the glibc 2.39 reference host",
                (blob.len() - 8) / 8
            );
        }
        let mut table = Vec::with_capacity(count);
        for chunk in blob[8..].chunks_exact(8) {
            table.push((
                u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            ));
        }
        assert!(
            table.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "{name}: the committed reference table is not sorted by input bits"
        );
        table
    }

    /// True when the installed libm is the pinned oracle: it agrees with
    /// glibc 2.39 on the two measured sentinels **and** on every entry of every
    /// committed reference table. This is the probe the op-level parity tests
    /// and the tier-two sweeps gate on; unlike a fixed sentinel set, the
    /// table half covers exactly the three functions the Clover kernels depend
    /// on (`expf`, `log1pf`, `logf`) rather than the two the M10 file happened
    /// to measure.
    fn oracle_probe() -> bool {
        let sentinels = [
            ("expm1f", f32::exp_m1 as fn(f32) -> f32),
            ("tanhf", f32::tanh as fn(f32) -> f32),
        ];
        let sentinel_ok = SENTINELS_GLIBC_2_39.iter().all(|(name, input, expected)| {
            let probe = sentinels
                .iter()
                .find(|(probe, _)| probe == name)
                .expect("a sentinel without an installed-libm probe")
                .1;
            bits_of(probe(f32_of_bits(*input))) == *expected
        });
        let tables_ok = [
            (
                "expf",
                REFERENCE_GLIBC_2_39_EXPF,
                f32::exp as fn(f32) -> f32,
            ),
            (
                "log1pf",
                REFERENCE_GLIBC_2_39_LOG1PF,
                f32::ln_1p as fn(f32) -> f32,
            ),
            ("logf", REFERENCE_GLIBC_2_39_LOGF, f32::ln as fn(f32) -> f32),
        ]
        .into_iter()
        .all(|(name, blob, installed)| {
            let table = reference_table(name, blob);
            let stale = table
                .iter()
                .filter(|(input, expected)| bits_of(installed(f32_of_bits(*input))) != *expected)
                .count();
            if stale != 0 {
                eprintln!(
                    "{name}: installed libm disagrees with the pinned glibc 2.39 table on \
                     {stale} of {} entries",
                    table.len()
                );
                return false;
            }
            true
        });
        sentinel_ok && tables_ok
    }

    static PINNED_ORACLE: LazyLock<bool> = LazyLock::new(oracle_probe);

    pub fn installed_libm_matches_the_pinned_oracle() -> bool {
        *PINNED_ORACLE
    }

    /// Decimation of the dense pitch held in the reference tables: the sweeps
    /// step the mantissa by `0x1000`, the tables keep every 16th line
    /// (`0x10000`), which still samples the reduction range more finely than
    /// the structural grids. Structural inputs are always held: the grids build
    /// their mantissas as multiples of `0x40000`, which is a multiple of
    /// `0x10000`. Same convention as `kernel_order_parity.rs`.
    const PINNED_PITCH: u32 = 0x1_0000;

    /// Swept inputs, split into everything swept and what the reference table
    /// must cover.
    #[derive(Default)]
    pub struct Sweep {
        all: Vec<u32>,
        pinned: Vec<u32>,
    }

    impl Sweep {
        /// A structural input, or a dense line whose mantissa is held: it joins
        /// the reference table.
        fn push(&mut self, bits: u32) {
            self.push_at(bits, true);
        }

        fn push_at(&mut self, bits: u32, held: bool) {
            self.all.push(bits);
            if held {
                self.pinned.push(bits);
            }
        }

        /// A dense-pitch line: swept always, held every `PINNED_PITCH`.
        fn push_dense(&mut self, bits: u32, mantissa: u32) {
            self.push_at(bits, mantissa % PINNED_PITCH == 0);
        }

        fn push_dense_pair(&mut self, bits: u32, mantissa: u32) {
            self.push_dense(bits, mantissa);
            self.push_dense(bits | 0x8000_0000, mantissa);
        }

        /// Held inputs, deduplicated and sorted by input bits: what a reference
        /// table must contain.
        fn pinned_inputs(&self) -> Vec<u32> {
            let mut inputs = self.pinned.clone();
            inputs.sort_unstable();
            inputs.dedup();
            inputs
        }
    }

    /// The contract, in two tiers, exactly as in `kernel_order_parity.rs`: the
    /// table on every host, the installed libm on a pinned host only.
    fn assert_transcendental_parity(
        name: &str,
        sweep: &Sweep,
        blob: &[u8],
        port: fn(f32) -> f32,
        installed: fn(f32) -> f32,
    ) {
        let table = reference_table(name, blob);
        assert_eq!(
            table.iter().map(|(input, _)| *input).collect::<Vec<u32>>(),
            sweep.pinned_inputs(),
            "{name}: the inputs held by the reference table and the inputs the sweep pins no \
             longer agree -- regenerate the table on the glibc 2.39 reference host"
        );
        let mut tier_one = 0u64;
        for (input, bits) in &table {
            let x = f32_of_bits(*input);
            let got = port(x);
            tier_one += 1;
            assert_eq!(
                bits_of(got),
                *bits,
                "{name}({x:?}) moved off the pinned glibc 2.39 result: port={got:?} \
                 glibc 2.39={:?}",
                f32_of_bits(*bits)
            );
        }
        if installed_libm_matches_the_pinned_oracle() {
            let mut tier_two = 0u64;
            for input in &sweep.all {
                let x = f32_of_bits(*input);
                let got = port(x);
                let glibc = installed(x);
                tier_two += 1;
                assert_eq!(
                    bits_of(got),
                    bits_of(glibc),
                    "{name}({x:?}) port={got:?} glibc={glibc:?}"
                );
            }
            eprintln!("{name}: {tier_one} pinned table entries, {tier_two} swept inputs vs the installed libm");
        } else {
            eprintln!(
                "{name}: installed libm is not glibc 2.39 (a sentinel or a pinned table entry \
                 differs), skipping the {}-input comparison against the host; the pinned table \
                 of {tier_one} glibc 2.39 results was asserted in full.",
                sweep.all.len()
            );
        }
    }

    /// The M10 `expf` sweep, reproduced verbatim from `kernel_order_parity.rs`
    /// (`expf_samples`) so the pinned input set of the committed table is
    /// checked against the same grid: the equality assertion in
    /// [`assert_transcendental_parity`] is what proves this file's sweep is
    /// theirs.
    fn expf_samples() -> Sweep {
        let mut samples = Sweep::default();
        for e in 0u32..=127 {
            for m in 0..64u32 {
                let bits = (e << 23) | ((m * 0x40000) & 0x007f_ffff);
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        for boundary in [
            0x42b1_7217u32,
            0x42b1_7218,
            0x42b1_7180,
            0x42b1_7181,
            0x7f80_0000,
            0x7f80_0001,
            0xff80_0000,
            0x0000_0000,
            0x8000_0000,
            0x42ce_8ecf,
            0x42ce_8ed0,
        ] {
            for d in -2i64..=2 {
                let bits = (boundary as i64 + d) as u32;
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        for e in 132u32..=135 {
            for m in (0..0x800000u32).step_by(0x1000) {
                let bits = (e << 23) | m;
                samples.push_dense_pair(bits, m);
            }
        }
        samples
    }

    #[test]
    fn portable_expf_matches_glibc() {
        let sweep = expf_samples();
        assert_transcendental_parity(
            "expf",
            &sweep,
            REFERENCE_GLIBC_2_39_EXPF,
            cuda_expf,
            f32::exp,
        );
    }

    /// Swept inputs for `log1pf`, on the same grid convention as the M10 port
    /// tests: every exponent slot with 64 mantissa slots for both signs, the
    /// branch-boundary neighbourhoods of the glibc port, and a dense pitch
    /// placed where the kernels actually reach. The only `log1pf` argument the
    /// Clover kernels produce is the GDN softplus's `expf(-|x|)`, which is
    /// always in (0, +1] and equals +inf when `expf` overflows, hence the pitch
    /// below 1.0 and the infinities in the boundary set.
    fn log1pf_samples() -> Sweep {
        let mut samples = Sweep::default();
        for e in 0u32..=127 {
            for m in 0..64u32 {
                let bits = (e << 23) | ((m * 0x40000) & 0x007f_ffff);
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        for boundary in [
            0x3ed4_13d7u32, // 0.41422: the `k`-branch threshold of the port
            0x3f80_0000,    // +1: the `u = 1 + x` normalization
            0xbf80_0000,    // -1: the domain edge, log1p(-1) = -inf
            0x3100_0000,    // 2^-29: the `|x| < 2^-29` branch
            0x2480_0000,    // 2^-54: the `|x| < 2^-54` branch (`return x`)
            0xbe95_f61f,    // -0.2929: the `k = 0` window edge
            0x5a00_0000,    // 2^108: the `u = 1 + x` overflow guard
            0x7f80_0000,    // +inf: `hx >= 0x7f800000`, returns x + x
            0x7f80_0001,    // NaN payload: returns x + x
            0x0000_0000,    // +0: the exact-zero return path
            0x8000_0000,    // -0: the same path with a negative sign
            0x007f_ffff,    // largest subnormal
            0x0080_0000,    // smallest normal
        ] {
            for d in -2i64..=2 {
                let bits = (boundary as i64 + d) as u32;
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        // Dense pitch over the exponent slots the GDN softplus reaches
        // (expf(-|x|) spans 2^-127..=1); the coarse grids above carry the rest.
        for e in 100u32..=127 {
            for m in (0..0x800000u32).step_by(0x1000) {
                let bits = (e << 23) | m;
                samples.push_dense_pair(bits, m);
            }
        }
        samples
    }

    #[test]
    fn portable_log1pf_matches_glibc() {
        let sweep = log1pf_samples();
        assert_transcendental_parity(
            "log1pf",
            &sweep,
            REFERENCE_GLIBC_2_39_LOG1PF,
            cuda_log1pf,
            f32::ln_1p,
        );
    }

    /// Swept inputs for `logf`, same convention. The kernels call it on
    /// `valid_count / 32.0` (a small positive float), so the dense pitch sits
    /// on the subnormal slot and on the [0.5, 32) reduction range, plus an
    /// explicit grid over the 16 `__logf_data` table slots and their
    /// boundaries. Negative inputs and the zero/inf/NaN edges are covered by
    /// the sign-mirrored grids.
    fn logf_samples() -> Sweep {
        let mut samples = Sweep::default();
        for e in 0u32..=127 {
            for m in 0..64u32 {
                let bits = (e << 23) | ((m * 0x40000) & 0x007f_ffff);
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        for boundary in [
            0x3f80_0000u32, // +1: the `if (ix == 0x3f800000) return 0` early return
            0xbf80_0000,    // -1: negative -> NaN
            0x0000_0000,    // +0: -inf
            0x8000_0000,    // -0: the sign-of-zero branch
            0x0000_0001,    // smallest subnormal: the normalize-and-recurse path
            0x007f_ffff,    // largest subnormal
            0x0080_0000,    // smallest normal: leaves the subnormal branch
            0x7f7f_ffff,    // FLT_MAX
            0x7f80_0000,    // +inf: returns x
            0x7f80_0001,    // NaN payload: returns x
            0x3f33_0000,    // the `tmp = ix - 0x3f330000` base, table index 0
        ] {
            for d in -2i64..=2 {
                let bits = (boundary as i64 + d) as u32;
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        // One sample on each of the 16 `__logf_data` table slots and one just
        // below each slot boundary, in the [0.5, 1) binade.
        for index in 0u32..16 {
            let bits = (126u32 << 23) | (index << 19);
            for d in -1i64..=1 {
                let bits = (bits as i64 + d) as u32;
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        for e in [0u32, 126, 127, 128, 129] {
            for m in (0..0x800000u32).step_by(0x1000) {
                let bits = (e << 23) | m;
                samples.push_dense_pair(bits, m);
            }
        }
        samples
    }

    /// glibc 2.39 `e_logf.c` verbatim: the `__logf_data` table, the coefficient
    /// indices as glibc indexes them, and the subnormal normalization as a
    /// fall-through rather than a recursive call. Kept as an independent second
    /// implementation of the same function: `claymore_logf` (the kernel port
    /// above) must equal it on every pinned entry and every swept input, so a
    /// future edit to either one that breaks the algorithm is caught by the
    /// other. It never stands in for the kernel transcription; it checks it.
    pub fn glibc_logf_faithful(x: f32) -> f32 {
        let mut ix = x.to_bits();
        if ix == 0x3f80_0000 {
            return 0.0;
        }
        if ix.wrapping_sub(0x0080_0000) >= 0x7f80_0000 - 0x0080_0000 {
            if ix.wrapping_mul(2) == 0 {
                return f32::NEG_INFINITY;
            }
            if ix == 0x7f80_0000 {
                return x;
            }
            if (ix & 0x8000_0000) != 0 || ix.wrapping_mul(2) >= 0xff00_0000 {
                return (x - x) / (x - x);
            }
            // Normalize and fall through. Only the bit pattern is used from
            // here on, so the wrapped `ix` is fine: it carries k = -149 etc.
            ix = (x * 8388608.0f32).to_bits().wrapping_sub(23 << 23);
        }
        let tmp = ix.wrapping_sub(0x3f33_0000);
        let i = ((tmp >> (23 - 4)) % 16) as usize;
        let k = (tmp as i32) >> 23;
        let iz = ix.wrapping_sub(tmp & (0x1ff << 23));
        let invc = f64_of_bits(GLIBC_LOGF_INVC[i]);
        let logc = f64_of_bits(LOGF_LOGC[i]);
        let z = f32::from_bits(iz) as f64;
        let r = z * invc - 1.0;
        let y0 = logc + (k as f64) * f64_of_bits(LOGF_LN2);
        let r2 = r * r;
        let mut y = f64_of_bits(LOGF_POLY[1]) * r + f64_of_bits(LOGF_POLY[2]);
        y = f64_of_bits(LOGF_POLY[0]) * r2 + y;
        y = y * r2 + (y0 + r);
        y as f32
    }

    /// glibc 2.39 `__logf_data.tab[...].invc` from
    /// `sysdeps/ieee754/flt-32/e_logf_data.c`, as the bit patterns the header
    /// stores. `clover_math.cuh:claymore_logf_invc` agrees with every entry;
    /// slots 3..8 used to carry an exponent field 3-5 bits too low, which
    /// `logf_constants_match_the_kernel_header` now guards directly.
    const GLIBC_LOGF_INVC: [u64; 16] = [
        0x3FF661EC79F8F3BE,
        0x3FF571ED4AAF883D,
        0x3FF49539F0F010B0,
        0x3FF3C995B0B80385,
        0x3FF30D190C8864A5,
        0x3FF25E227B0B8EA0,
        0x3FF1BB4A4A1A343F,
        0x3FF12358F08AE5BA,
        0x3FF0953F419900A7,
        0x3FF0000000000000,
        0x3FEE608CFD9A47AC,
        0x3FECA4B31F026AA0,
        0x3FEB2036576AFCE6,
        0x3FE9C2D163A1AA2D,
        0x3FE886E6037841ED,
        0x3FE767DCF5534862,
    ];
    /// Reads `clover_math.cuh` so the assertions about the kernel below are
    /// provably about the kernel and not about this transcription.
    fn kernel_math_header() -> String {
        std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../claymore-cuda/kernels/clover_math.cuh"
        ))
        .expect("clover_math.cuh is part of the same repository")
    }

    /// The `claymore_logf` function body, up to its closing brace: the region of
    /// the header whose control flow the transcription mirrors.
    fn kernel_logf_body(header: &str) -> &str {
        let start = header
            .find("claymore_logf(float x)")
            .expect("claymore_logf disappeared from clover_math.cuh");
        let end = header[start..]
            .find("\n}")
            .unwrap_or_else(|| panic!("claymore_logf has no closing brace in clover_math.cuh"));
        &header[start..start + end]
    }

    /// `claymore_logf`, as transcribed above, **is** glibc 2.39 `logf`: tier one
    /// asserts every entry of the pinned glibc 2.39 table on every host, tier two
    /// (gated on the host probe) every swept input against the installed libm.
    /// `claymore_logf` used to diverge through three header literals — the
    /// `claymore_logf_invc` slots 3..8, the coefficient index order of the
    /// pipelined polynomial, and a subnormal normalization that recursed instead
    /// of falling through. They are fixed in `clover_math.cuh`; each of the three
    /// shapes is guarded by its own test below so it cannot silently return.
    #[test]
    fn claymore_logf_matches_glibc_2_39_bit_for_bit() {
        let sweep = logf_samples();
        assert_transcendental_parity(
            "logf",
            &sweep,
            REFERENCE_GLIBC_2_39_LOGF,
            cuda_logf,
            f32::ln,
        );
        // The independent `e_logf.c`-verbatim oracle is a second implementation
        // of the same function, so it is compared unconditionally: no host can
        // make two Rust functions disagree.
        let mut agreement = 0u64;
        for input in sweep.all.iter().chain(sweep.pinned.iter()) {
            let x = f32_of_bits(*input);
            let port = bits_of(cuda_logf(x));
            let oracle = bits_of(glibc_logf_faithful(x));
            assert_eq!(
                port, oracle,
                "claymore_logf and the independent glibc-faithful port diverge at input \
                 {input:#010x} ({x:?}): kernel port {port:#010x} vs oracle {oracle:#010x}"
            );
            agreement += 1;
        }
        eprintln!("claymore_logf vs the independent glibc 2.39 port: {agreement} inputs bit-exact");
    }

    /// The `claymore_logf_invc` table is `__logf_data`'s table: every slot equals
    /// the glibc entry. The exponent-field shape is asserted separately because
    /// it is what used to break: all sixteen `invc` values live in `[0.5, 2)`
    /// (glibc's span is roughly `[0.73, 1.24]`, slot 9 being exactly 1), while
    /// slots 3..8 used to carry `0x3FC`, `0x3FC`, `0x3FC`, `0x3FB`, `0x3FB`,
    /// `0x3FA` — the same mantissas, 8x-32x smaller — which turned
    /// `r = z * invc - 1` into a large negative number and evaluated the log1p
    /// polynomial far outside the range it approximates.
    #[test]
    fn logf_invc_table_matches_glibc_data() {
        assert_eq!(
            LOGF_INVC, GLIBC_LOGF_INVC,
            "claymore_logf_invc no longer matches glibc 2.39 __logf_data"
        );
        for (index, bits) in LOGF_INVC.iter().enumerate() {
            let exponent = bits >> 52;
            assert!(
                exponent == 0x3FF || exponent == 0x3FE,
                "claymore_logf_invc slot {index} ({bits:#018x}) left [0.5, 2): the table \
                 reduction no longer produces a small r, which is the defect that made \
                 claymore_logf diverge from glibc 2.39"
            );
        }
        eprintln!(
            "claymore_logf_invc: 16/16 slots equal __logf_data, every exponent field 0x3FE/0x3FF \
             (slot 3 = {:?})",
            f64::from_bits(LOGF_INVC[3])
        );
    }

    /// The coefficient-index shape of the pipelined polynomial, read out of the
    /// header: glibc evaluates `A[1] * r + A[2]` and then `A[0] * r2`, i.e. the
    /// index sequence 1, 2, 0. The header used to read 0, 1, 2 (`poly[0] * r +
    /// poly[1]`, then `poly[2] * r2`), which moves the quadratic term from
    /// `-0.5 * r^2` to `+0.3333 * r^2`. The witness that separated the two orders
    /// sits in table slot 9 (the `invc == 1` slot) so only the polynomial can
    /// explain it: glibc answers `0x33ffffff` for `logf(1 + 2^-23)`, the rotated
    /// order gave the next FP32 up, `0x34000000`.
    #[test]
    fn logf_polynomial_uses_glibc_coefficient_indices() {
        let header = kernel_math_header();
        let body = kernel_logf_body(&header);
        let mut order = Vec::new();
        for (at, _) in body.match_indices("claymore_logf_poly)") {
            let digits: String = body[..at]
                .trim_end()
                .trim_end_matches(',')
                .chars()
                .rev()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            order.push(
                digits
                    .parse::<usize>()
                    .expect("every claymore_logf_poly read is indexed by a literal"),
            );
        }
        assert_eq!(
            order,
            vec![1, 2, 0],
            "claymore_logf no longer evaluates the polynomial with glibc's coefficient indices"
        );
        let input = f32::from_bits(0x3f80_0001); // 1 + 2^-23
        assert_eq!(
            bits_of(cuda_logf(input)),
            0x33ff_ffff,
            "claymore_logf(1 + 2^-23) moved off glibc 2.39's result"
        );
        assert_eq!(
            bits_of(glibc_logf_faithful(input)),
            0x33ff_ffff,
            "the independent glibc-faithful port moved off glibc 2.39's result"
        );
        if installed_libm_matches_the_pinned_oracle() {
            assert_eq!(
                bits_of(input.ln()),
                0x33ff_ffff,
                "the installed libm is not the pinned glibc 2.39 oracle"
            );
        }
        eprintln!(
            "logf(0x3f800001) = 33ffffff in the kernel, in the independent glibc port and in \
             glibc 2.39; polynomial read order in the header: {order:?}"
        );
    }

    /// `claymore_logf` on the only arguments it is ever called with inside the
    /// Clover kernels: `(float)valid_count / 32.0f` with `valid_count` in
    /// `1..=1024` (`clover.cu:358`, mirrored by `clover_gdn.rs:481`), the value
    /// that scales `history_c` into `history_logit` and therefore into the
    /// softmax of `block_preview`. Zero differences, before and after BF16
    /// narrowing.
    #[test]
    fn claymore_logf_reachable_domain_matches_glibc() {
        if !installed_libm_matches_the_pinned_oracle() {
            eprintln!("logf reachable domain: skipped, the installed libm is not the pinned glibc 2.39 oracle");
            return;
        }
        let mut differing_f32 = 0u64;
        let mut differing_bf16 = 0u64;
        for valid_count in 1..=1024u32 {
            let input = valid_count as f32 / 32.0f32;
            let kernel = cuda_logf(input);
            let reference = input.ln();
            differing_f32 += u64::from(bits_of(kernel) != bits_of(reference));
            differing_bf16 +=
                u64::from(cuda_bf16_bits_cpu(kernel) != cuda_bf16_bits_cpu(reference));
        }
        // (valid_count, glibc 2.39 bits): one below 1, one in a table slot with a
        // non-zero r, one just above a slot boundary, one large. A regression in
        // any of the three header literals moves at least one of these.
        const WITNESSES: [(u32, u32); 4] = [
            (1, 0xc05dce9e),
            (3, 0xc0177ef4),
            (33, 0x3cfc14d8),
            (96, 0x3f8c9f54),
        ];
        for (valid_count, glibc) in WITNESSES {
            let input = valid_count as f32 / 32.0f32;
            assert_eq!(
                bits_of(input.ln()),
                glibc,
                "valid_count={valid_count}: the installed libm is not the pinned oracle"
            );
            assert_eq!(
                bits_of(cuda_logf(input)),
                glibc,
                "valid_count={valid_count}: claymore_logf no longer matches the pinned glibc 2.39 \
                 result"
            );
        }
        eprintln!(
            "claymore_logf on its only reachable domain (valid_count/32, valid_count 1..=1024): \
             {differing_f32}/1024 FP32 and {differing_bf16}/1024 BF16-narrowed results differ \
             from glibc 2.39 logf"
        );
        assert_eq!(
            differing_f32, 0,
            "claymore_logf diverged from the reference on the kernel's \
                                      only reachable domain"
        );
        assert_eq!(differing_bf16, 0);
    }

    /// The transcribed `claymore_logf` constants are the kernel header's
    /// literals, checked against the header source itself, so the finding above
    /// is provably about the kernel and not about this transcription.
    #[test]
    fn logf_constants_match_the_kernel_header() {
        let header = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../claymore-cuda/kernels/clover_math.cuh"
        ))
        .expect("clover_math.cuh is part of the same repository");
        let arrays = [
            ("claymore_logf_invc", &LOGF_INVC as &[u64]),
            ("claymore_logf_logc", &LOGF_LOGC),
            ("claymore_logf_poly", &LOGF_POLY),
        ];
        for (name, expected) in arrays {
            let marker = format!("{name}[");
            let start = header
                .find(&marker)
                .unwrap_or_else(|| panic!("{name} disappeared from clover_math.cuh"));
            let open = header[start..]
                .find('{')
                .unwrap_or_else(|| panic!("{name}: no opening brace"));
            let close = header[start + open..]
                .find('}')
                .unwrap_or_else(|| panic!("{name}: no closing brace"));
            let body = &header[start + open + 1..start + open + close];
            let found: Vec<u64> = body
                .split_whitespace()
                .filter_map(|token| {
                    let token = token.trim_end_matches([',', ';']);
                    let hex = token.strip_suffix("ULL").unwrap_or(token);
                    u64::from_str_radix(hex.strip_prefix("0x")?, 16).ok()
                })
                .collect();
            assert_eq!(
                found.as_slice(),
                expected,
                "{name}: the transcribed table no longer matches clover_math.cuh"
            );
        }
        assert!(
            header.contains("0x3FE62E42FEFA39EFULL"),
            "CLAYMORE_LOGF_LN2 no longer carries 0x3FE62E42FEFA39EFULL in clover_math.cuh"
        );
        assert_eq!(
            f64::from_bits(LOGF_LN2),
            f64::from_bits(0x3FE62E42FEFA39EF),
            "CLAYMORE_LOGF_LN2"
        );
        // The three shapes that used to make `claymore_logf` disagree with glibc
        // are pinned in the header text, not only in the transcription: the
        // `invc` exponent fields, the polynomial read order and a non-recursive
        // subnormal normalization.
        let header_invc = {
            let marker = "claymore_logf_invc[".to_string();
            let start = header
                .find(&marker)
                .expect("claymore_logf_invc disappeared from clover_math.cuh");
            let open = header[start..]
                .find('{')
                .expect("claymore_logf_invc: no opening brace");
            let close = header[start + open..]
                .find('}')
                .expect("claymore_logf_invc: no closing brace");
            header[start + open + 1..start + open + close]
                .split_whitespace()
                .filter_map(|token| {
                    let token = token.trim_end_matches([',', ';']);
                    let hex = token.strip_suffix("ULL").unwrap_or(token);
                    u64::from_str_radix(hex.strip_prefix("0x")?, 16).ok()
                })
                .collect::<Vec<u64>>()
        };
        assert_eq!(header_invc.len(), 16);
        for (index, bits) in header_invc.iter().enumerate() {
            let exponent = bits >> 52;
            assert!(
                exponent == 0x3FF || exponent == 0x3FE,
                "clover_math.cuh claymore_logf_invc slot {index} ({bits:#018x}) left [0.5, 2): \
                 the table reduction can no longer produce a small r, which is the defect that \
                 made claymore_logf diverge from glibc 2.39"
            );
        }
        let body = kernel_logf_body(&header);
        let order: Vec<usize> = body
            .match_indices("claymore_logf_poly)")
            .map(|(at, _)| {
                body[..at]
                    .trim_end()
                    .trim_end_matches(',')
                    .chars()
                    .rev()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>()
                    .parse()
                    .expect("a literal polynomial index")
            })
            .collect();
        assert_eq!(
            order,
            vec![1, 2, 0],
            "clover_math.cuh no longer indexes the logf polynomial as glibc does"
        );
        let inner = &body[body.find('{').expect("claymore_logf has no opening brace") + 1..];
        assert!(
            !inner.contains("claymore_logf("),
            "claymore_logf calls itself: the subnormal path must normalize ix and fall through, \
             as glibc does, instead of re-entering the special-case prologue"
        );
        let compact: String = body.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            compact.contains("ix-=23u<<23;"),
            "the in-place subnormal normalization is gone from claymore_logf"
        );
        eprintln!(
            "logf: 35 header literals + the ln2 constant + the invc exponent fields + the \
             polynomial read order {order:?} + the non-recursive subnormal path all match \
             clover_math.cuh"
        );
    }

    /// The subnormal-normalization shape: glibc rewrites `ix` with
    /// `__float_as_uint(x * 0x1p23f) - (23 << 23)` and falls through into the
    /// table reduction, so the wrapped pattern is only ever used arithmetically
    /// and `logf(2^-149)` stays finite. The header used to **recurse** instead,
    /// which sent the wrapped pattern back through the special-case prologue and
    /// reported `log(negative) = NaN` (`0x00000001`) or `log(+0) = -inf`
    /// (`0x00400000`).
    #[test]
    fn logf_subnormal_normalization_matches_glibc() {
        if !installed_libm_matches_the_pinned_oracle() {
            eprintln!(
                "logf subnormals: skipped, the installed libm is not the pinned glibc 2.39 oracle"
            );
            return;
        }
        // 2^-149: `x * 0x1p23f` is 2^-126 (0x0080_0000); subtracting 23 << 23
        // wraps to 0xF500_0000, which glibc only uses arithmetically.
        const SUBNORMALS: [(u32, u32); 2] =
            [(0x0000_0001, 0xc2ce_8ed0), (0x0040_0000, 0xc2b0_0f34)];
        for (bits, expected) in SUBNORMALS {
            let value = f32::from_bits(bits);
            let reference = value.ln();
            assert_eq!(
                bits_of(reference),
                expected,
                "glibc 2.39 logf({value:?}) is pinned as {expected:#010x}"
            );
            assert!(reference.is_finite(), "logf({value:?}) must stay finite");
            assert_eq!(
                bits_of(cuda_logf(value)),
                expected,
                "claymore_logf({bits:#010x}) no longer matches glibc 2.39 on the subnormal \
                 normalization path"
            );
            assert_eq!(bits_of(glibc_logf_faithful(value)), expected);
        }
        // Above the subnormal range the normalization never triggered: the
        // smallest normal was already bit-exact before the fix.
        let smallest_normal = f32::from_bits(0x0080_0000);
        assert_eq!(cuda_logf(smallest_normal), smallest_normal.ln());
        assert_eq!(
            glibc_logf_faithful(smallest_normal),
            smallest_normal.ln(),
            "the smallest normal is expected to agree with glibc"
        );
        eprintln!(
            "logf subnormals: 0x00000001 -> {:08x} and 0x00400000 -> {:08x} in the kernel, the \
             independent glibc port and glibc 2.39",
            bits_of(cuda_logf(f32::from_bits(0x0000_0001))),
            bits_of(cuda_logf(f32::from_bits(0x0040_0000)))
        );
    }

    /// Writes the glibc 2.39 `log1pf`/`logf` reference tables consumed by the
    /// parity tests, from the installed libm of the machine running it. That is
    /// only sound on the reference host, so the probe of
    /// [`installed_libm_matches_the_pinned_oracle`] gates the write.
    ///
    /// Reference host as of this work: Ubuntu 24.04.5,
    /// `ldd (Ubuntu GLIBC 2.39-0ubuntu8.12) 2.39` — the same release
    /// `kernel_order_parity.rs` documents as the campaign host. Run
    ///
    /// ```text
    /// cargo test -p claymore-model-clover --test m11_5_clover_kernel_parity -- \
    ///     --ignored regenerate_glibc_2_39_log_tables
    /// ```
    ///
    /// then commit the two files with the measurement that justified it.
    #[test]
    #[ignore = "rewrites the committed reference tables; only sound on the glibc 2.39 reference host"]
    fn regenerate_glibc_2_39_log_tables() {
        assert!(
            installed_libm_matches_the_pinned_oracle(),
            "the installed libm disagrees with the glibc 2.39 sentinels or with the committed \
             tables: this host is not the oracle, so its results must not become the reference \
             tables"
        );
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
        std::fs::create_dir_all(dir).expect("the reference table directory");
        for (name, sweep, blob, installed) in [
            (
                "log1pf",
                log1pf_samples(),
                REFERENCE_GLIBC_2_39_LOG1PF,
                f32::ln_1p as fn(f32) -> f32,
            ),
            (
                "logf",
                logf_samples(),
                REFERENCE_GLIBC_2_39_LOGF,
                f32::ln as fn(f32) -> f32,
            ),
        ] {
            let inputs = sweep.pinned_inputs();
            let mut bytes: Vec<u8> = Vec::with_capacity(8 + 8 * inputs.len());
            bytes.extend_from_slice(b"CMP1");
            bytes.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
            for input in &inputs {
                bytes.extend_from_slice(&input.to_le_bytes());
                bytes.extend_from_slice(&bits_of(installed(f32_of_bits(*input))).to_le_bytes());
            }
            let path = format!("{dir}/glibc_2_39_{name}.bin");
            if blob == bytes.as_slice() {
                eprintln!("{path}: unchanged ({} entries)", inputs.len());
                continue;
            }
            std::fs::write(&path, &bytes).expect("write the reference table");
            eprintln!("{path}: rewritten ({} entries)", inputs.len());
        }
    }

    /// The BF16 rounding-rule ports are also exercised on crafted inputs so a
    /// future change in the pool cannot silently stop covering the NaN rules.
    #[test]
    fn crafted_pools_keep_their_special_meanings() {
        let mut seen_negative_zero = false;
        let mut seen_nan = false;
        let mut seen_infinity = false;
        let mut seen_subnormal = false;
        for bits in ADVERSARIAL_F32 {
            let value = f32_of_bits(*bits);
            if value == 0.0 && bits_of(value) == 0x8000_0000 {
                seen_negative_zero = true;
            }
            seen_nan |= value.is_nan();
            seen_infinity |= value.is_infinite();
            seen_subnormal |= value != 0.0 && !value.is_normal() && value.is_finite();
        }
        assert!(seen_negative_zero && seen_nan && seen_infinity && seen_subnormal);
        assert!(ADVERSARIAL_BF16
            .iter()
            .any(|bits| Bf16::from_bits(*bits).to_f32().is_nan()));
        assert!(ADVERSARIAL_BF16
            .iter()
            .any(|bits| *bits & 0x7f80 == 0x7f80 && *bits & 0x007f != 0 && *bits & 0x0040 == 0));
    }
}

use glibc_log_tables::{cuda_expf, cuda_log1pf, cuda_logf};

// ---------------------------------------------------------------------------
// Transcription of the rest of `clover_math.cuh`
// ---------------------------------------------------------------------------

/// `claymore_bf16_bits_cpu` (clover_math.cuh): the exact `Bf16::from_f32` rule
/// — every NaN maps to the canonical quiet pattern `0x7FC0`, round-to-nearest
/// on bit 15 with bits 14..0 as the sticky bit, carry out of the significand
/// producing infinity. Transcribed literally (not by calling the Rust rule) so
/// that [`bf16_narrowing_ports_match_the_rust_rule`] is a real assertion.
fn cuda_bf16_bits_cpu(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return 0x7FC0;
    }
    let truncated = (bits >> 16) as u16;
    let round_bit = (bits >> 15) & 1;
    let sticky = (bits & 0x7fff) != 0;
    let lsb = (truncated as u32) & 1;
    if round_bit == 1 && (sticky || lsb == 1) {
        return truncated + 1;
    }
    truncated
}

/// `claymore_bf16_bits_to_f32_cpu`: exact widening, with a signaling BF16 NaN
/// quieted exactly like `Bf16::to_f32`.
fn cuda_bf16_bits_to_f32_cpu(bits: u16) -> f32 {
    let mut word = (bits as u32) << 16;
    if (bits & 0x7f80) == 0x7f80 && (bits & 0x007f) != 0 {
        word |= 0x0040_0000;
    }
    f32_of_bits(word)
}

fn cuda_round_bf16(value: f32) -> f32 {
    cuda_bf16_bits_to_f32_cpu(cuda_bf16_bits_cpu(value))
}

fn cuda_round_activation(value: f32, dtype: i32) -> f32 {
    if dtype == DTYPE_BF16 {
        cuda_round_bf16(value)
    } else {
        value
    }
}

fn cuda_round_product(lhs: f32, rhs: f32, dtype: i32) -> f32 {
    cuda_round_activation(lhs * rhs, dtype)
}

/// How the Clover kernels widen a BF16 slot: `to_f32` in `claymore_math.cuh`
/// is `__bfloat162float`, a plain left shift. It differs from `Bf16::to_f32`
/// only for a signaling NaN payload, which the reference quiets: both widen to
/// a NaN, and every consumer either propagates NaN or re-canonicalizes on
/// store, so the two agree on every result these kernels produce (see
/// [`bf16_widening_ports`] and the rotary tail note).
fn cuda_widen(bits: u16) -> f32 {
    f32_of_bits((bits as u32) << 16)
}

/// `claymore_silu_scalar`: `x / (1 + exp(-x))`, the torch CPU expression — not
/// `x * sigmoid(x)`, which rounds the reciprocal separately and moves ~2% of
/// the finite-BF16 domain by one FP32 ulp (`activations.rs::silu_scalar`).
fn cuda_silu_scalar(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return value;
    }
    if value == f32::NEG_INFINITY {
        return -0.0;
    }
    value / (1.0 + cuda_expf(-value))
}

/// `claymore_sigmoid_scalar`, the bit-exact mirror of
/// `activations.rs::sigmoid_scalar` (used by `gdn_gates` for beta).
fn cuda_sigmoid_scalar(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    if value == f32::INFINITY {
        return 1.0;
    }
    if value == f32::NEG_INFINITY {
        return 0.0;
    }
    1.0 / (1.0 + cuda_expf(-value))
}

/// `claymore_total_cmp_key`: a monotonic signed-integer transform of the FP32
/// word, so `-0.0` sorts below `+0.0` and the kernels' repeated-argmax
/// reproduces `ops::stable_descending_order`.
fn cuda_total_cmp_key(value: f32) -> i32 {
    let bits = value.to_bits() as i32;
    bits ^ ((bits >> 31) & 0x7fff_ffff)
}

/// `claymore_softmax_row` (claymore_math.cuh, the attention softmax): max and
/// sum reduced in index order on one thread, then a division by that sum.
fn cuda_softmax_row(scores: &[f32], out: &mut [f32]) {
    let width = scores.len();
    let mut max_value = f32::NEG_INFINITY;
    let mut has_nan = false;
    for score in scores {
        if score.is_nan() {
            has_nan = true;
            break;
        }
        max_value = max_value.max(*score);
    }
    if has_nan || max_value == f32::INFINITY {
        out.fill(f32::NAN);
        return;
    }
    if max_value == f32::NEG_INFINITY {
        out.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for i in 0..width {
        let value = cuda_expf(scores[i] - max_value);
        out[i] = value;
        sum += value;
    }
    if !(sum > 0.0 && sum.is_finite()) {
        out.fill(f32::NAN);
        return;
    }
    for value in out.iter_mut() {
        *value /= sum;
    }
}

/// `l2_normalize` as the kernels inline it (clover.cu:252-265, clover.cu:344-352):
/// the sum of squares is a plain `+=` of rounded squares — `clover_gdn.rs:540`
/// writes `values.iter().map(|v| v * v).sum()`, never `mul_add` — and the
/// inverse is `1.0f / sqrtf(sum + 1e-6f)`, which is the same division as the
/// reference's `(sum + 1e-6).sqrt().recip()`.
fn cuda_l2_normalize(values: &[f32]) -> Vec<f32> {
    let mut sum = 0.0f32;
    for value in values {
        sum += value * value;
    }
    let inverse = 1.0f32 / (sum + 1e-6f32).sqrt();
    values.iter().map(|value| value * inverse).collect()
}

/// `clover_gdn::stable_softmax` as `block_preview` inlines it
/// (clover.cu:399-413): an `fmaxf` maximum in index order, all `-inf` yielding
/// exact zeros, otherwise max-shifted `claymore_expf` divided by the index-order
/// sum. Like the reference there is no NaN special-casing and no denominator
/// guard: a `+inf` maximum therefore yields NaN weights on both sides (the
/// `expf(+inf - +inf) = NaN` term poisons the sum), which is the documented
/// behaviour of the reference, and a zero or negative denominator is
/// unreachable because the maximal element always contributes `expf(0) = 1`.
fn cuda_stable_softmax(logits: &[f32]) -> Vec<f32> {
    let mut maximum = f32::NEG_INFINITY;
    for logit in logits {
        maximum = maximum.max(*logit);
    }
    if maximum == f32::NEG_INFINITY {
        return vec![0.0; logits.len()];
    }
    let mut weights = vec![0.0f32; logits.len()];
    let mut denominator = 0.0f32;
    for index in 0..logits.len() {
        weights[index] = cuda_expf(logits[index] - maximum);
        denominator += weights[index];
    }
    for weight in weights.iter_mut() {
        *weight /= denominator;
    }
    weights
}

/// Repeated argmax over the total order the kernels use: `total_cmp` key
/// descending, index ascending on ties (clover.cu:636-645 and 726-735). The
/// comparator is a strict total order, so extracting the maximum `k` times
/// yields the same prefix as `ops::stable_descending_order` (ops.rs:397-405)
/// followed by `truncate(k)`.
fn argmax_key(values: &[f32], excluded: &[bool]) -> usize {
    let mut best: i64 = -1;
    let mut best_key = 0i32;
    for (index, value) in values.iter().enumerate() {
        if excluded[index] {
            continue;
        }
        let key = cuda_total_cmp_key(*value);
        if best < 0 || key > best_key || (key == best_key && (index as i64) < best) {
            best = index as i64;
            best_key = key;
        }
    }
    best as usize
}

// ---------------------------------------------------------------------------
// Rounding-rule and ordering parity, independent of the kernels themselves
// ---------------------------------------------------------------------------

#[test]
fn bf16_narrowing_ports_match_the_rust_rule() {
    let mut comparisons = 0u64;
    for bits in ADVERSARIAL_F32.iter().copied().chain(0..0x0100_0000u32) {
        let value = f32_of_bits(bits);
        comparisons += 1;
        assert_eq!(
            cuda_bf16_bits_cpu(value),
            Bf16::from_f32(value).to_bits(),
            "claymore_bf16_bits_cpu({bits:08x}) moved off Bf16::from_f32"
        );
    }
    let mut rng = SplitMix64::new(0xB17E_0000_0000_0001);
    for _ in 0..200_000 {
        let value = rng.value();
        comparisons += 1;
        assert_eq!(
            cuda_bf16_bits_cpu(value),
            Bf16::from_f32(value).to_bits(),
            "claymore_bf16_bits_cpu({value:?}) moved off Bf16::from_f32"
        );
    }
    eprintln!("bf16 narrowing port: {comparisons} bit-exact comparisons");
}

#[test]
fn bf16_widening_ports() {
    let mut comparisons = 0u64;
    for bits in 0u32..=0xFFFF {
        let bits = bits as u16;
        let device = cuda_widen(bits);
        let reference = Bf16::from_bits(bits).to_f32();
        let signaling_nan = bits & 0x7f80 == 0x7f80 && bits & 0x007f != 0 && bits & 0x0040 == 0;
        if signaling_nan {
            // `__bfloat162float` keeps the payload, `Bf16::to_f32` quiets it.
            // Both widen to a NaN, and the kernels never compare a widening
            // bit-for-bit, so no result depends on the difference — the one
            // place that copied raw BF16 bits, the rotary tail, now round-trips
            // through both conversions, pinned by
            // `rotary_bf16_tail_canonicalizes_the_signaling_nan_payload`.
            comparisons += 1;
            assert!(device.is_nan() && reference.is_nan());
        } else {
            comparisons += 1;
            assert_eq!(bits_of(device), bits_of(reference));
        }
        comparisons += 1;
        assert_eq!(
            bits_of(cuda_bf16_bits_to_f32_cpu(bits)),
            bits_of(reference),
            "claymore_bf16_bits_to_f32_cpu({bits:04x}) moved off Bf16::to_f32"
        );
    }
    eprintln!("bf16 widening ports: {comparisons} bit-exact comparisons");
}

#[test]
fn total_cmp_key_orders_like_the_reference_comparator() {
    let mut comparisons = 0u64;
    let mut rng = SplitMix64::new(0x7A1E_0000_0000_0003);
    let mut values: Vec<f32> = ADVERSARIAL_F32
        .iter()
        .map(|bits| f32_of_bits(*bits))
        .collect();
    values.extend(rng.values(512));
    // Exact ties, and the -0.0/+0.0 pair total_cmp distinguishes.
    values.extend([1.5f32, 1.5, -0.0, 0.0, 1.5]);
    for lhs in &values {
        for rhs in &values {
            let key_order = cuda_total_cmp_key(*lhs).cmp(&cuda_total_cmp_key(*rhs));
            let reference_order = lhs.total_cmp(rhs);
            comparisons += 1;
            assert_eq!(
                key_order, reference_order,
                "claymore_total_cmp_key disagrees with f32::total_cmp on {lhs:?} vs {rhs:?}"
            );
        }
    }
    eprintln!("total_cmp key: {comparisons} ordering comparisons");
}

// ---------------------------------------------------------------------------
// GdnGates
// ---------------------------------------------------------------------------

/// `claymore_gdn_gates_f32`. Elements are independent, so no reduction-order
/// constraint applies; the only shared structure is the output packing
/// `[tokens, 2 * value_heads]` = `[decay | beta]`.
fn kernel_gdn_gates(
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    tokens: usize,
    value_heads: usize,
    dtype: i32,
) -> Vec<u32> {
    let mut out = vec![0u32; tokens * 2 * value_heads];
    for index in 0..tokens * value_heads {
        let token = index / value_heads;
        let head = index - token * value_heads;
        // clover_gdn.rs:93 `a[index] + dt_bias[head]`
        let preactivation = a[index] + dt_bias[head];
        let magnitude = preactivation.abs();
        // clover_gdn.rs:94 `preactivation.max(0.0) + (-preactivation.abs()).exp().ln_1p()`.
        // The reference is *not* the branch-free `ln(1 + exp(x))`: both sides
        // use the `max(x, 0) + log1p(exp(-|x|))` form, so they agree by
        // construction and no branch can diverge. `fmaxf(x, 0)` and
        // `f32::max` both return the non-NaN operand.
        let softplus = preactivation.max(0.0) + cuda_log1pf(cuda_expf(-magnitude));
        // clover_gdn.rs:95 `-a_log[head].exp() * softplus` == (-exp(a_log)) * softplus
        let decay = -cuda_expf(a_log[head]) * softplus;
        // clover_gdn.rs:96-99: sigmoid rounded to the activation dtype, the F32
        // arm being the identity.
        let beta = cuda_round_activation(cuda_sigmoid_scalar(b[index]), dtype);
        out[token * 2 * value_heads + head] = bits_of(decay);
        out[token * 2 * value_heads + value_heads + head] = bits_of(beta);
    }
    out
}

#[test]
fn gdn_gates_kernel_matches_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("gdn_gates") {
        return;
    }
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    // The a_log pool drives claymore_expf through every branch: below the
    // overflow threshold (88.722839), exactly on it, one ulp above (+inf),
    // underflow to zero (-104.0), and the exact zero/one cases.
    let a_log_pool = [
        0.0f32,
        1.0,
        -1.0,
        88.722839,
        f32_of_bits(0x42b1_7218),
        f32_of_bits(0xc2cf_f1b4),
        -104.0,
        20.0,
        -20.0,
        40.0,
        f32::MAX,
        f32::MIN_POSITIVE,
    ];
    // dt_bias values that put `a + dt_bias` exactly on the softplus sign and
    // saturation boundaries: 0.0, +/-20, +/-40, and infinities that make the
    // inner expf overflow.
    let dt_bias_pool = [
        0.0f32,
        20.0,
        -20.0,
        40.0,
        -40.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for seed in [1u64, 2, 3] {
        for &(tokens, heads) in &[(1usize, 1usize), (5, 3), (13, 8)] {
            let mut rng = SplitMix64::new(seed.rotate_left(17) ^ 0x9A7E);
            let a = rng.values(tokens * heads);
            let b = rng.values(tokens * heads);
            let a_log: Vec<f32> = (0..heads)
                .map(|head| {
                    if rng.below(100) < 60 {
                        a_log_pool[head % a_log_pool.len()]
                    } else {
                        rng.value()
                    }
                })
                .collect();
            let dt_bias: Vec<f32> = (0..heads)
                .map(|head| {
                    if rng.below(100) < 60 {
                        dt_bias_pool[head % dt_bias_pool.len()]
                    } else {
                        rng.value()
                    }
                })
                .collect();
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                let (reference_decay, reference_beta) =
                    gdn_gates(&a, &b, &a_log, &dt_bias, tokens, heads, dtype).unwrap();
                let got =
                    kernel_gdn_gates(&a, &b, &a_log, &dt_bias, tokens, heads, dtype_code(dtype));
                // The kernel's packing is per-token `[decay | beta]`
                // (`out[token * 2 * heads + head]` and
                // `out[token * 2 * heads + heads + head]`), the reference's is
                // two separate rows, so compare after undoing the interleave.
                let mut got_decay = Vec::with_capacity(tokens * heads);
                let mut got_beta = Vec::with_capacity(tokens * heads);
                for token in 0..tokens {
                    let row = token * 2 * heads;
                    got_decay.extend_from_slice(&got[row..row + heads]);
                    got_beta.extend_from_slice(&got[row + heads..row + 2 * heads]);
                }
                comparisons += check_bits_nan_equal(
                    &format!("gdn_gates.decay seed={seed} {tokens}x{heads} {dtype:?}"),
                    &got_decay,
                    &f32_bits(&reference_decay),
                    &mut nan_comparisons,
                );
                comparisons += check_bits_nan_equal(
                    &format!("gdn_gates.beta seed={seed} {tokens}x{heads} {dtype:?}"),
                    &got_beta,
                    &f32_bits(&reference_beta),
                    &mut nan_comparisons,
                );
            }
        }
    }
    eprintln!(
        "gdn_gates: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN, see \
         check_bits_nan_equal)"
    );
}

// ---------------------------------------------------------------------------
// CausalConvSilu
// ---------------------------------------------------------------------------

/// `claymore_causal_conv_silu_f32`. One thread per channel with a sequential
/// token loop, matching the reference's history advance: an invalid token is
/// multiplied by the mask and does **not** advance the window
/// (clover_gdn.rs:199 `if valid[token] && history_width > 0`).
fn kernel_causal_conv_silu(
    input: &[f32],
    history: &[f32],
    weights: &[f32],
    valid: &[f32],
    tokens: usize,
    channels: usize,
    kernel_width: usize,
    dtype: i32,
) -> Vec<u32> {
    let history_width = kernel_width - 1;
    // Flat output: row-major activations, then row-major next conv history.
    let mut out = vec![0u32; tokens * channels + channels * history_width];
    for channel in 0..channels {
        let mut window = vec![0.0f32; kernel_width];
        for tap in 0..history_width {
            window[tap] = history[channel * history_width + tap];
        }
        for token in 0..tokens {
            let is_valid = valid[token] != 0.0;
            let mask = if is_valid { 1.0f32 } else { 0.0 };
            let current = cuda_round_product(input[token * channels + channel], mask, dtype);
            window[history_width] = current;
            let mut sum = 0.0f32;
            for tap in 0..kernel_width {
                // clover.cu:127 `sum += claymore_round_product(...)` mirrors
                // clover_gdn.rs:189 `sum += round_product(...)`: a plain `+=` of
                // rounded products. NEVER mul_add here (-fmad=false keeps the
                // kernel's multiply and add separate).
                sum +=
                    cuda_round_product(window[tap], weights[channel * kernel_width + tap], dtype);
            }
            let activated = cuda_round_activation(cuda_silu_scalar(sum), dtype);
            out[token * channels + channel] = bits_of(cuda_round_product(activated, mask, dtype));
            if is_valid {
                for tap in 0..history_width {
                    window[tap] = window[tap + 1];
                }
            }
        }
        for tap in 0..history_width {
            out[tokens * channels + channel * history_width + tap] = bits_of(window[tap]);
        }
    }
    out
}

#[test]
fn causal_conv_silu_kernel_matches_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("causal_conv_silu") {
        return;
    }
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    for seed in [11u64, 12] {
        // kernel_width 1 (no history at all), 2, 4 and the maximum 8.
        for &(tokens, channels, kernel_width) in &[
            (1usize, 1usize, 1usize),
            (7, 3, 4),
            (17, 5, 8),
            (9, 2, 2),
            (5, 4, 1),
        ] {
            let history_width = kernel_width - 1;
            let mut rng = SplitMix64::new(seed.rotate_left(23) ^ 0xC0FFEE);
            let input = rng.values(tokens * channels);
            let history = rng.values(channels * history_width);
            let weights = rng.values(channels * kernel_width);
            // Crafted invalid patterns: no invalid token, all invalid, and a
            // trailing run (which must leave the history untouched).
            let valid = match rng.below(3) {
                0 => vec![1.0f32; tokens],
                1 => vec![0.0f32; tokens],
                _ => rng.flags(tokens),
            };
            let reference_valid = flags_to_valid(&valid);
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                let (output, next_history) = causal_conv_silu(
                    &input,
                    tokens,
                    channels,
                    &history,
                    &weights,
                    kernel_width,
                    &reference_valid,
                    dtype,
                )
                .unwrap();
                let got = kernel_causal_conv_silu(
                    &input,
                    &history,
                    &weights,
                    &valid,
                    tokens,
                    channels,
                    kernel_width,
                    dtype_code(dtype),
                );
                comparisons += check_bits_nan_equal(
                    &format!(
                        "causal_conv_silu.out seed={seed} {tokens}x{channels} k={kernel_width} {dtype:?}"
                    ),
                    &got[..tokens * channels],
                    &f32_bits(&output),
                    &mut nan_comparisons,
                );
                // The reference narrows its whole output with `round_output`
                // (clover_gdn.rs:202) while the kernel narrows at the store;
                // both produce BF16-representable values, so the extra pass is
                // the identity and the bit patterns still agree.
                comparisons += check_bits_nan_equal(
                    &format!(
                        "causal_conv_silu.history seed={seed} {tokens}x{channels} k={kernel_width} {dtype:?}"
                    ),
                    &got[tokens * channels..],
                    &f32_bits(&next_history),
                    &mut nan_comparisons,
                );
            }
        }
    }
    eprintln!(
        "causal_conv_silu: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)"
    );
}

// ---------------------------------------------------------------------------
// BlockConvSilu
// ---------------------------------------------------------------------------

/// `claymore_block_conv_silu_f32`. Threads are independent and recompute the
/// joined window from the read-only inputs; every joined value is a pure
/// function of `(channel, index)`, which is bit-identical to the reference's
/// shared `joined` buffer (clover_gdn.rs:236-246).
fn kernel_block_conv_silu(
    input: &[f32],
    clean_history: &[f32],
    causal_weights: &[f32],
    right_weights: &[f32],
    valid: &[f32],
    tokens: usize,
    channels: usize,
    kernel_width: usize,
    dtype: i32,
) -> Vec<u32> {
    let history_width = kernel_width - 1;
    let mut out = vec![0u32; tokens * channels];
    for index in 0..tokens * channels {
        let token = index / channels;
        let channel = index - token * channels;
        let mask = if valid[token] != 0.0 { 1.0f32 } else { 0.0 };
        let mut sum = 0.0f32;
        for tap in 0..kernel_width {
            let joined_token = token as i64 + tap as i64 - history_width as i64;
            let joined_value = if joined_token < 0 {
                // The clean causal history occupies the first history_width
                // joined slots (clover_gdn.rs:238-240).
                clean_history
                    [channel * history_width + (joined_token + history_width as i64) as usize]
            } else if (joined_token as usize) < tokens {
                let joined_token = joined_token as usize;
                cuda_round_product(
                    input[joined_token * channels + channel],
                    if valid[joined_token] != 0.0 { 1.0 } else { 0.0 },
                    dtype,
                )
            } else {
                0.0 // never read: the causal loop stops at tap < kernel_width
            };
            // clover.cu:185 == clover_gdn.rs:261: plain `+=` of a rounded
            // product, never an fma.
            sum += joined_value * causal_weights[channel * kernel_width + tap];
        }
        for distance in 1..kernel_width {
            let future = token + distance;
            if future < tokens {
                let future_value = cuda_round_product(
                    input[future * channels + channel],
                    if valid[future] != 0.0 { 1.0 } else { 0.0 },
                    dtype,
                );
                // clover.cu:194 == clover_gdn.rs:267: again plain `+=`.
                sum += future_value * right_weights[channel * history_width + distance - 1];
            }
        }
        // clover_gdn.rs:271 `round_value(silu_scalar(sum) * mask, dtype)`.
        out[index] = bits_of(cuda_round_activation(cuda_silu_scalar(sum) * mask, dtype));
    }
    out
}

#[test]
fn block_conv_silu_kernel_matches_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("block_conv_silu") {
        return;
    }
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    for seed in [21u64, 22] {
        for &(tokens, channels, kernel_width) in
            &[(1usize, 1usize, 1usize), (6, 3, 3), (12, 4, 8), (3, 7, 2)]
        {
            let history_width = kernel_width - 1;
            let mut rng = SplitMix64::new(seed.rotate_left(11) ^ 0xB10C);
            let input = rng.values(tokens * channels);
            let clean_history = rng.values(channels * history_width);
            let causal_weights = rng.values(channels * kernel_width);
            let right_weights = rng.values(channels * history_width);
            let valid = rng.flags(tokens);
            let reference_valid = flags_to_valid(&valid);
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                let output = block_conv_silu(
                    &input,
                    tokens,
                    channels,
                    &clean_history,
                    &causal_weights,
                    &right_weights,
                    kernel_width,
                    &reference_valid,
                    dtype,
                )
                .unwrap();
                let got = kernel_block_conv_silu(
                    &input,
                    &clean_history,
                    &causal_weights,
                    &right_weights,
                    &valid,
                    tokens,
                    channels,
                    kernel_width,
                    dtype_code(dtype),
                );
                comparisons += check_bits_nan_equal(
                    &format!(
                        "block_conv_silu seed={seed} {tokens}x{channels} k={kernel_width} {dtype:?}"
                    ),
                    &got,
                    &f32_bits(&output),
                    &mut nan_comparisons,
                );
            }
        }
    }
    eprintln!(
        "block_conv_silu: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)"
    );
}

// ---------------------------------------------------------------------------
// RecurrentCommit
// ---------------------------------------------------------------------------

/// `claymore_recurrent_commit_f32`. One block per value head, one thread per
/// value row; each thread owns a disjoint state row and matches the
/// reference's per-row order. The q/k normalization is thread 0's sequential
/// `l2_normalize` (`clover_gdn.rs:540`), and the decay multiply happens
/// **after** the normalization, in place, on the private output region — the
/// caller's state is never written.
fn kernel_recurrent_commit(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    valid: &[f32],
    state: &[f32],
    tokens: usize,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    dtype: i32,
) -> (Vec<u32>, Vec<u32>) {
    // The launcher's query_scale (cuda.rs:1687) is the reference's
    // (clover_gdn.rs:369), expression for expression.
    let query_scale = (key_dim as f32).sqrt().recip();
    let repeat = value_heads / key_heads;
    let mut out = vec![0u32; tokens * value_heads * value_dim];
    // The thread's private copy of its state row: the output region the token
    // loop reads and rewrites.
    let mut work = state.to_vec();
    for token in 0..tokens {
        let is_valid = valid[token] != 0.0;
        let mask = if is_valid { 1.0f32 } else { 0.0 };
        for value_head in 0..value_heads {
            let key_head = value_head / repeat;
            let qk_base = (token * key_heads + key_head) * key_dim;
            let q_norm = cuda_l2_normalize(&q[qk_base..qk_base + key_dim]);
            let k_norm = cuda_l2_normalize(&k[qk_base..qk_base + key_dim]);
            let decay = cuda_expf(g[token * value_heads + value_head]);
            let beta_value = beta[token * value_heads + value_head];
            for row in 0..value_dim {
                let row_base = (value_head * value_dim + row) * key_dim;
                let mut remembered = 0.0f32;
                for index in 0..key_dim {
                    // clover.cu:278-279: the decayed value is a *separately
                    // rounded* multiply (-fmad=false), then fmaf, which is
                    // `dot`'s mul_add fold (clover_gdn.rs:546) over the
                    // `current_row * decay` map (clover_gdn.rs:387-389).
                    let decayed = work[row_base + index] * decay;
                    remembered = decayed.mul_add(k_norm[index], remembered);
                }
                // clover_gdn.rs:392 `(value - remembered) * beta[gate_index]`.
                let delta = (v[(token * value_heads + value_head) * value_dim + row] - remembered)
                    * beta_value;
                let mut queried = 0.0f32;
                for index in 0..key_dim {
                    let current = work[row_base + index];
                    if is_valid {
                        // clover.cu:287 `current * decay + delta * k_norm[index]`
                        // mirrors clover_gdn.rs:387-394 (`value * decay`, then
                        // `decayed_row[k] += delta * k_norm[k]`): two rounded
                        // products and a plain add. NOT an fma.
                        let decayed = current * decay + delta * k_norm[index];
                        work[row_base + index] = decayed;
                        queried = decayed.mul_add(q_norm[index], queried);
                    } else {
                        // Invalid tokens leave the row untouched and query the
                        // pre-update row (clover_gdn.rs:398-403).
                        queried = current.mul_add(q_norm[index], queried);
                    }
                }
                // clover_gdn.rs:404 `dot(output_state, &q_norm) * query_scale * mask`.
                let query_value = queried * query_scale * mask;
                out[(token * value_heads + value_head) * value_dim + row] =
                    bits_of(cuda_round_activation(query_value, dtype));
            }
        }
    }
    (out, f32_bits(&work))
}

#[test]
fn recurrent_commit_kernel_matches_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("recurrent_commit") {
        return;
    }
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    // key_dim 1 pins the degenerate single-element dot; the other shapes cover
    // key-head repetition (value_heads > key_heads).
    let shapes = [
        (1usize, 1usize, 1usize, 1usize),
        (1, 2, 3, 2),
        (2, 4, 5, 3),
        (1, 3, 8, 4),
    ];
    for seed in [31u64, 32] {
        for &(key_heads, value_heads, key_dim, value_dim) in &shapes {
            let tokens = 7usize;
            let mut rng = SplitMix64::new(seed.rotate_left(7) ^ 0xC0FFEE00);
            let q = rng.values(tokens * key_heads * key_dim);
            // A NaN in `k` or `v` poisons the state row for that token and every
            // later token of the head, so these two draws stay NaN-free; q, g and
            // beta still carry NaN, and the state pool still contains a NaN row.
            let k = rng.values_cold(tokens * key_heads * key_dim);
            let v = rng.values_cold(tokens * value_heads * value_dim);
            // g stays inside expf's finite range (see `exponent_arg`) so that one
            // saturated decay cannot turn every later token of the head into
            // NaN; the expf overflow and underflow branches are pinned in the
            // deterministic block after this loop. beta still reaches inf/NaN so
            // the delta rule's IEEE propagation is compared too.
            let g: Vec<f32> = (0..tokens * value_heads)
                .map(|_| rng.exponent_arg())
                .collect();
            let beta = rng.values(tokens * value_heads);
            // The state pool covers zero rows, denormal rows, an infinite row
            // and a NaN row: the read-modify-write path of the commit.
            let state: Vec<f32> = (0..value_heads * value_dim * key_dim)
                .map(|_| {
                    if rng.below(100) < 45 {
                        rng.adversarial()
                    } else {
                        rng.sane()
                    }
                })
                .collect();
            let valid = rng.flags(tokens);
            let reference_valid = flags_to_valid(&valid);
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                let dims = GdnDimensions {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                };
                let mut reference_state = state.clone();
                let output = recurrent_commit(
                    dims,
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    &reference_valid,
                    dtype,
                    &mut reference_state,
                )
                .unwrap();
                let (got, got_state) = kernel_recurrent_commit(
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    &valid,
                    &state,
                    tokens,
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    dtype_code(dtype),
                );
                comparisons += check_bits_nan_equal(
                    &format!(
                        "recurrent_commit.out seed={seed} kh={key_heads} vh={value_heads} \
                         kd={key_dim} vd={value_dim} {dtype:?}"
                    ),
                    &got,
                    &f32_bits(&output),
                    &mut nan_comparisons,
                );
                comparisons += check_bits_nan_equal(
                    &format!(
                        "recurrent_commit.state seed={seed} kh={key_heads} vh={value_heads} \
                         kd={key_dim} vd={value_dim} {dtype:?}"
                    ),
                    &got_state,
                    &f32_bits(&reference_state),
                    &mut nan_comparisons,
                );
            }
        }
    }
    // Deterministic expf-branch coverage for the decay, outside the randomized
    // sweep so that a saturated state cannot swallow it: 104.0 overflows
    // (`claymore_expf` -> +inf, and the delta rule turns the row into NaN),
    // -104.0 underflows (expf -> +0, the state is forgotten exactly),
    // 88.722839 is the largest argument that stays finite, and FLT_MAX is the
    // widest overflow. One head, one key and value element, three tokens: the
    // poisoning stays inside a single row.
    {
        let dims = GdnDimensions {
            key_heads: 1,
            value_heads: 1,
            key_dim: 1,
            value_dim: 1,
        };
        let q = [0.5f32, -0.25, 3.0];
        let k = [1.5f32, 0.0, -2.0];
        let v = [0.75f32, -1.0, 2.25];
        let beta = [0.5f32, 1.0, -0.5];
        let valid = [1.0f32, 1.0, 1.0];
        let reference_valid = flags_to_valid(&valid);
        for decay_arg in [104.0f32, -104.0, 88.722839, f32::MAX, f32::MIN] {
            let g = [decay_arg; 3];
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                let mut reference_state = [0.25f32];
                let output = recurrent_commit(
                    dims,
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    &reference_valid,
                    dtype,
                    &mut reference_state,
                )
                .unwrap();
                let (got, got_state) = kernel_recurrent_commit(
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    &valid,
                    &[0.25],
                    3,
                    1,
                    1,
                    1,
                    1,
                    dtype_code(dtype),
                );
                comparisons += check_bits_nan_equal(
                    &format!("recurrent_commit.decay g={decay_arg} {dtype:?} out"),
                    &got,
                    &f32_bits(&output),
                    &mut nan_comparisons,
                );
                comparisons += check_bits_nan_equal(
                    &format!("recurrent_commit.decay g={decay_arg} {dtype:?} state"),
                    &got_state,
                    &f32_bits(&reference_state),
                    &mut nan_comparisons,
                );
            }
        }
    }
    eprintln!(
        "recurrent_commit: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)"
    );
}

// ---------------------------------------------------------------------------
// BlockPreview
// ---------------------------------------------------------------------------

/// `claymore_block_preview_f32`. One block per (query token, value head); the
/// single-thread steps of the reference (q/k normalization, the calibrated
/// history vector, the local logits, one stable softmax over `tokens + 1`
/// logits) run on thread 0 in the reference's index order, the per-row steps on
/// the owning thread. The clean state is read-only.
fn kernel_block_preview(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    valid: &[f32],
    clean_state: &[f32],
    logit_scale: &[f32],
    history_bias: &[f32],
    history_c: &[f32],
    tokens: usize,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    dtype: i32,
    scale: f32,
) -> Vec<u32> {
    let repeat = value_heads / key_heads;
    let mut out = vec![0u32; tokens * value_heads * value_dim];
    // clover.cu:358-359 == clover_gdn.rs:481: max(valid_count, 1) as f32 / 32,
    // then the logarithm. The kernel calls `claymore_logf`
    // (`glibc_log_tables::cuda_logf`), which is glibc 2.39 `logf` bit for bit
    // (`claymore_logf_matches_glibc_2_39_bit_for_bit`), and the reference calls
    // `.ln()` on the same host, so the two meet without an injected logarithm.
    let mut valid_count = 0usize;
    for flag in valid {
        if *flag != 0.0 {
            valid_count += 1;
        }
    }
    let valid_count = valid_count.max(1);
    let block_log_ratio = cuda_logf(valid_count as f32 / 32.0);

    for value_head in 0..value_heads {
        let head_of_value = value_head / repeat;
        // clover_gdn.rs:478 `history_bias[h] + history_c[h] * block_log_ratio`.
        let history_logit = history_bias[value_head] + history_c[value_head] * block_log_ratio;
        for query_token in 0..tokens {
            let q_base = (query_token * key_heads + head_of_value) * key_dim;
            let q_norm = cuda_l2_normalize(&q[q_base..q_base + key_dim]);

            let mut logits = vec![f32::NEG_INFINITY; tokens + 1];
            for key_token in 0..tokens {
                if valid[key_token] != 0.0 {
                    let k_base = (key_token * key_heads + head_of_value) * key_dim;
                    let k_norm = cuda_l2_normalize(&k[k_base..k_base + key_dim]);
                    let mut score = 0.0f32;
                    for index in 0..key_dim {
                        // clover.cu:380 fmaf == `dot(&q_norm, &k_norm)`
                        // (clover_gdn.rs:504, dot at :546).
                        score = q_norm[index].mul_add(k_norm[index], score);
                    }
                    logits[key_token] = score * logit_scale[value_head];
                } else {
                    logits[key_token] = f32::NEG_INFINITY;
                }
            }
            logits[tokens] = history_logit;
            let weights = cuda_stable_softmax(&logits);

            let decay = cuda_expf(g[query_token * value_heads + value_head]);
            for row in 0..value_dim {
                let state_row = &clean_state[(value_head * value_dim + row) * key_dim
                    ..(value_head * value_dim + row + 1) * key_dim];
                let mut dot_history = 0.0f32;
                for index in 0..key_dim {
                    // clover.cu:418 fmaf == clover_gdn.rs:495-496 `dot(state_row, &q_norm)`.
                    dot_history = state_row[index].mul_add(q_norm[index], dot_history);
                }
                // clover_gdn.rs:496 `* scale * decay`, left-associated on both sides.
                let history_value = dot_history * scale * decay;

                let mut local = 0.0f32;
                for key_token in 0..tokens {
                    let key_mask = if valid[key_token] != 0.0 { 1.0f32 } else { 0.0 };
                    // clover.cu:425 `local += weights[...] * (v * key_mask)`
                    // mirrors clover_gdn.rs:518: two rounded products, plain `+=`.
                    local += weights[key_token]
                        * (v[(key_token * value_heads + value_head) * value_dim + row] * key_mask);
                }
                // clover_gdn.rs:520 `weights[tokens] * history[i] + local`.
                let result = weights[tokens] * history_value + local;
                let query_mask = if valid[query_token] != 0.0 {
                    1.0f32
                } else {
                    0.0
                };
                out[(query_token * value_heads + value_head) * value_dim + row] =
                    bits_of(cuda_round_activation(result * query_mask, dtype));
            }
        }
    }
    out
}

#[test]
fn block_preview_kernel_matches_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("block_preview") {
        return;
    }
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    let shapes = [(1usize, 2usize, 4usize, 3usize), (2, 4, 3, 2), (1, 1, 1, 1)];
    for seed in [41u64, 42] {
        for &(key_heads, value_heads, key_dim, value_dim) in &shapes {
            let tokens = 6usize;
            let mut rng = SplitMix64::new(seed.rotate_left(13) ^ 0x9E1D);
            let q = rng.values(tokens * key_heads * key_dim);
            // A NaN in `k` lands in every logit of every query token, which turns
            // the whole output into NaN-vs-NaN; this draw stays NaN-free while q,
            // v, g and the clean state keep theirs.
            let k = rng.values_cold(tokens * key_heads * key_dim);
            let v = rng.values(tokens * value_heads * value_dim);
            // g stays inside expf's finite range (see `exponent_arg`); the decay
            // overflow branches are pinned in a deterministic block after this
            // loop.
            let g: Vec<f32> = (0..tokens * value_heads)
                .map(|_| rng.exponent_arg())
                .collect();
            // Three validity patterns: the ordinary mixture, every key invalid
            // (only the history bucket competes, and the block log ratio
            // becomes ln(1/32)), and every key valid (ln(tokens/32)).
            let patterns: Vec<Vec<f32>> = match rng.below(3) {
                0 => vec![vec![1.0; tokens]],
                1 => vec![vec![0.0; tokens]],
                _ => vec![rng.flags(tokens)],
            };
            for valid in patterns {
                let reference_valid = flags_to_valid(&valid);
                let clean_state: Vec<f32> = (0..value_heads * value_dim * key_dim)
                    .map(|_| {
                        if rng.below(100) < 35 {
                            rng.adversarial()
                        } else {
                            rng.sane()
                        }
                    })
                    .collect();
                // history_bias = +inf makes the history logit infinite, which
                // poisons the softmax into NaN weights on both sides (the
                // reference has no NaN special-casing, and neither does the
                // kernel). Half of the draws keep it finite so the calibration
                // and softmax arithmetic is compared, not only NaN propagation;
                // history_c = 0 removes the block-size calibration.
                let logit_scale: Vec<f32> = (0..value_heads).map(|_| rng.finite()).collect();
                let history_bias: Vec<f32> = (0..value_heads)
                    .map(|head| {
                        if head == 0 && rng.below(2) == 0 {
                            f32::INFINITY
                        } else {
                            rng.finite()
                        }
                    })
                    .collect();
                let history_c: Vec<f32> = (0..value_heads)
                    .map(|head| if head % 2 == 0 { 0.0 } else { rng.finite() })
                    .collect();
                for (scale, dtype) in [
                    (1.0f32, GdnOutputDType::F32),
                    (0.17677669237613678, GdnOutputDType::BF16),
                    (8.0, GdnOutputDType::F32),
                ] {
                    let dims = GdnDimensions {
                        key_heads,
                        value_heads,
                        key_dim,
                        value_dim,
                    };
                    let output = block_preview(
                        dims,
                        &q,
                        &k,
                        &v,
                        &g,
                        &reference_valid,
                        &clean_state,
                        scale,
                        dtype,
                        &logit_scale,
                        &history_bias,
                        &history_c,
                    )
                    .unwrap();
                    let got = kernel_block_preview(
                        &q,
                        &k,
                        &v,
                        &g,
                        &valid,
                        &clean_state,
                        &logit_scale,
                        &history_bias,
                        &history_c,
                        tokens,
                        key_heads,
                        value_heads,
                        key_dim,
                        value_dim,
                        dtype_code(dtype),
                        scale,
                    );
                    comparisons += check_bits_nan_equal(
                        &format!(
                            "block_preview seed={seed} kh={key_heads} vh={value_heads} \
                             kd={key_dim} vd={value_dim} scale={scale} {dtype:?}"
                        ),
                        &got,
                        &f32_bits(&output),
                        &mut nan_comparisons,
                    );
                }
            }
        }
    }
    // Deterministic expf-branch coverage for the history decay, kept out of the
    // randomized sweep the same way as in `recurrent_commit`: 104.0 overflows to
    // +inf (the history row saturates and the softmax turns the query row into
    // NaN), -104.0 underflows to +0 (the history contributes exactly zero),
    // 88.722839 is the largest finite result, FLT_MAX is the widest overflow.
    {
        let dims = GdnDimensions {
            key_heads: 1,
            value_heads: 1,
            key_dim: 2,
            value_dim: 1,
        };
        let q = [0.5f32, -0.25, 1.5, 0.0];
        let k = [1.5f32, 0.0, -2.0, 0.75];
        let v = [0.75f32, -1.0];
        let valid = [1.0f32, 0.0];
        let reference_valid = flags_to_valid(&valid);
        for decay_arg in [104.0f32, -104.0, 88.722839, f32::MAX] {
            let g = [decay_arg; 2];
            for (scale, dtype) in [
                (1.0f32, GdnOutputDType::F32),
                (0.17677669237613678, GdnOutputDType::BF16),
            ] {
                let output = block_preview(
                    dims,
                    &q,
                    &k,
                    &v,
                    &g,
                    &reference_valid,
                    &[0.25, -3.0],
                    scale,
                    dtype,
                    &[0.5],
                    &[-0.25],
                    &[1.5],
                )
                .unwrap();
                let got = kernel_block_preview(
                    &q,
                    &k,
                    &v,
                    &g,
                    &valid,
                    &[0.25, -3.0],
                    &[0.5],
                    &[-0.25],
                    &[1.5],
                    2,
                    1,
                    1,
                    2,
                    1,
                    dtype_code(dtype),
                    scale,
                );
                comparisons += check_bits_nan_equal(
                    &format!("block_preview.decay g={decay_arg} scale={scale} {dtype:?}"),
                    &got,
                    &f32_bits(&output),
                    &mut nan_comparisons,
                );
            }
        }
    }
    eprintln!("block_preview: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)");
}

/// What the device really computes for the calibration path, end to end: the
/// kernel transcription with the kernel's own `claymore_logf` in place of the
/// reference's `.ln()` (`clover.cu:358` computes `block_log_ratio`, which scales
/// `history_c` into the history logit and therefore into every softmax weight of
/// `block_preview`). Inputs are deterministic and shaped so the calibration
/// actually participates: `history_c` is non-zero for every head and
/// `history_bias` is finite, which the bit-parity test does not need but this
/// measurement does. Zero differing outputs: `claymore_logf` is glibc 2.39
/// `logf`, so the calibration cannot move a result.
#[test]
fn block_preview_calibration_has_no_logf_divergence() {
    if !oracle_or_skip("block_preview") {
        return;
    }
    let mut compared = 0u64;
    let mut differing = 0u64;
    let mut both_nan = 0u64;
    let mut witness: Option<String> = None;
    for seed in [41u64, 42, 43] {
        for &(key_heads, value_heads, key_dim, value_dim) in &[
            (1usize, 2usize, 4usize, 3usize),
            (2usize, 4usize, 3usize, 2usize),
        ] {
            let tokens = 6usize;
            let mut rng = SplitMix64::new(seed.rotate_left(17) ^ 0x5A17);
            let q = rng.values(tokens * key_heads * key_dim);
            let k = rng.values(tokens * key_heads * key_dim);
            let v = rng.values(tokens * value_heads * value_dim);
            let g: Vec<f32> = (0..tokens * value_heads)
                .map(|_| rng.exponent_arg())
                .collect();
            let clean_state: Vec<f32> = (0..value_heads * value_dim * key_dim)
                .map(|_| rng.sane())
                .collect();
            let logit_scale: Vec<f32> = (0..value_heads).map(|_| rng.finite()).collect();
            let history_bias: Vec<f32> = (0..value_heads).map(|_| rng.finite()).collect();
            let history_c: Vec<f32> = (0..value_heads)
                .map(|_| {
                    let mut value = rng.finite();
                    if value == 0.0 {
                        value = 0.5;
                    }
                    value
                })
                .collect();
            // Validity counts 6, 0 and 5: three different block_log_ratio
            // arguments, ln(6/32), ln(1/32) and ln(5/32).
            let patterns = vec![
                vec![1.0f32; tokens],
                vec![0.0f32; tokens],
                vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            ];
            for valid in patterns {
                let reference_valid = flags_to_valid(&valid);
                let dims = GdnDimensions {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                };
                let scale = 0.5f32;
                let reference = block_preview(
                    dims,
                    &q,
                    &k,
                    &v,
                    &g,
                    &reference_valid,
                    &clean_state,
                    scale,
                    GdnOutputDType::F32,
                    &logit_scale,
                    &history_bias,
                    &history_c,
                )
                .unwrap();
                // The transcription reads the kernel's `claymore_logf`, exactly
                // as `clover.cu:358` does.
                let device = kernel_block_preview(
                    &q,
                    &k,
                    &v,
                    &g,
                    &valid,
                    &clean_state,
                    &logit_scale,
                    &history_bias,
                    &history_c,
                    tokens,
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    dtype_code(GdnOutputDType::F32),
                    scale,
                );
                for (index, (&got, want)) in device.iter().zip(f32_bits(&reference)).enumerate() {
                    compared += 1;
                    let (left, right) = (f32_of_bits(got), f32_of_bits(want));
                    if left.is_nan() && right.is_nan() {
                        both_nan += 1;
                        continue;
                    }
                    if got != want {
                        differing += 1;
                        if witness.is_none() {
                            witness = Some(format!(
                                "seed={seed} kh={key_heads} vh={value_heads} kd={key_dim} \
                                 vd={value_dim} valid_count={} element {index}: kernel \
                                 {got:08x} ({left:?}) vs reference {want:08x} ({right:?})",
                                valid.iter().filter(|&&flag| flag != 0.0).count().max(1),
                            ));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        differing,
        0,
        "block_preview moved off the CPU reference with the kernel's claymore_logf: {}",
        witness.unwrap_or_default()
    );
    eprintln!(
        "block_preview with the kernel's claymore_logf: {differing}/{compared} FP32 outputs \
         differ from the CPU reference ({both_nan} compared as NaN-vs-NaN)"
    );
}

// ---------------------------------------------------------------------------
// RmsNormSiluGate
// ---------------------------------------------------------------------------

/// `claymore_rms_norm_silu_gate_f32`: the mean square is a single-thread FP32
/// sum of separately rounded squares in index order — no FMA — then the
/// normalization runs per element with exactly one rounding at the store.
fn kernel_rms_norm_silu_gate_f32(
    input: &[f32],
    scale: &[f32],
    gate: &[f32],
    rows: usize,
    width: usize,
    epsilon: f32,
) -> Vec<u32> {
    let mut out = vec![0u32; rows * width];
    for row in 0..rows {
        let source = &input[row * width..(row + 1) * width];
        let mut sum = 0.0f32;
        for value in source {
            // clover.cu:453 `sum += source[index] * source[index]` mirrors
            // ops.rs:287 `src.iter().map(|x| x * x).sum()`: plain `+=`, never
            // mul_add.
            sum += value * value;
        }
        let mean_square = sum / width as f32;
        // ops.rs:288 `1.0f32 / (mean_square + epsilon).sqrt()`.
        let inv_rms = 1.0f32 / (mean_square + epsilon).sqrt();
        for index in 0..width {
            // ops.rs:290 `src[index] * inv_rms * weights[index]`, left-associated.
            let normalized = source[index] * inv_rms * scale[index];
            // ops.rs:293 `normalized * silu_scalar(gate)`; silu is
            // `x / (1 + exp(-x))`, not `x * sigmoid(x)` (activations.rs:41).
            out[row * width + index] =
                bits_of(normalized * cuda_silu_scalar(gate[row * width + index]));
        }
    }
    out
}

/// `claymore_rms_norm_silu_gate_bf16`: identical graph on the exact-widened
/// inputs, with the single rounding happening at the store (the only BF16
/// narrowing point, exactly like `write_numeric` in the reference).
fn kernel_rms_norm_silu_gate_bf16(
    input: &[u16],
    scale: &[u16],
    gate: &[u16],
    rows: usize,
    width: usize,
    epsilon: f32,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * width];
    for row in 0..rows {
        let source = &input[row * width..(row + 1) * width];
        let mut sum = 0.0f32;
        for bits in source {
            let value = cuda_widen(*bits);
            // clover.cu:482 == ops.rs:287 on widened inputs.
            sum += value * value;
        }
        let mean_square = sum / width as f32;
        let inv_rms = 1.0f32 / (mean_square + epsilon).sqrt();
        for index in 0..width {
            let normalized =
                cuda_widen(input[row * width + index]) * inv_rms * cuda_widen(scale[index]);
            let result = normalized * cuda_silu_scalar(cuda_widen(gate[row * width + index]));
            out[row * width + index] = cuda_bf16_bits_cpu(result);
        }
    }
    out
}

#[test]
fn rms_norm_silu_gate_kernels_match_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("rms_norm_silu_gate") {
        return;
    }
    let device = device();
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    for seed in [51u64, 52] {
        // width 1 with epsilon 0 pins the degenerate row (inv_rms = 1/sqrt(0) =
        // +inf, so a zero input row emits NaN), and the wide rows pin the
        // multi-thread reduction shape.
        for &(rows, width) in &[(1usize, 1usize), (2, 3), (3, 17), (1, 64)] {
            for epsilon in [0.0f32, 1e-6, 1e-5] {
                let mut rng = SplitMix64::new(seed.rotate_left(5) ^ 0x9F5);
                for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                    match dtype {
                        GdnOutputDType::F32 => {
                            // One NaN in a row makes its mean square NaN and
                            // therefore the whole row; the row stays NaN-free
                            // while scale and gate keep their NaN payloads.
                            let input = rng.values_cold(rows * width);
                            let gate = rng.values(rows * width);
                            let scale = rng.values(width);
                            let tensor = rms_norm_silu_gate(
                                &device,
                                &f32_tensor(&device, vec![rows, width], &input),
                                &f32_tensor(&device, vec![width], &scale),
                                &f32_tensor(&device, vec![rows, width], &gate),
                                epsilon,
                            )
                            .unwrap();
                            let kernel = kernel_rms_norm_silu_gate_f32(
                                &input, &scale, &gate, rows, width, epsilon,
                            );
                            comparisons += check_bits_nan_equal(
                                &format!(
                                    "rms_norm_silu_gate.f32 seed={seed} {rows}x{width} eps={epsilon}"
                                ),
                                &kernel,
                                &read_f32_bits(&device, &tensor),
                                &mut nan_comparisons,
                            );
                        }
                        GdnOutputDType::BF16 => {
                            // The reference widens the BF16 slots itself, so the
                            // bits written into the tensors are exactly the bits
                            // the transcription consumes.
                            let input = rng.bf16_bit_values(rows * width);
                            let gate = rng.bf16_bit_values(rows * width);
                            let scale = rng.bf16_bit_values(width);
                            let tensor = rms_norm_silu_gate(
                                &device,
                                &bf16_bit_tensor(&device, vec![rows, width], &input),
                                &bf16_bit_tensor(&device, vec![width], &scale),
                                &bf16_bit_tensor(&device, vec![rows, width], &gate),
                                epsilon,
                            )
                            .unwrap();
                            comparisons += check_bf16(
                                &format!(
                                    "rms_norm_silu_gate.bf16 seed={seed} {rows}x{width} eps={epsilon}"
                                ),
                                &kernel_rms_norm_silu_gate_bf16(
                                    &input, &scale, &gate, rows, width, epsilon,
                                ),
                                &read_bf16_bits(&device, &tensor),
                            );
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "rms_norm_silu_gate: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)"
    );
}

// ---------------------------------------------------------------------------
// SiluMulUp
// ---------------------------------------------------------------------------

fn kernel_silu_mul_up_f32(gate: &[f32], up: &[f32]) -> Vec<u32> {
    gate.iter()
        .zip(up)
        // clover.cu:517 `claymore_silu_scalar(gate[i]) * up[i]` ==
        // ops.rs:322 `silu_scalar(gate) * up`, rounded once at the store.
        .map(|(gate_value, up_value)| bits_of(cuda_silu_scalar(*gate_value) * *up_value))
        .collect()
}

fn kernel_silu_mul_up_bf16(gate: &[u16], up: &[u16]) -> Vec<u16> {
    gate.iter()
        .zip(up)
        .map(|(gate_bits, up_bits)| {
            cuda_bf16_bits_cpu(cuda_silu_scalar(cuda_widen(*gate_bits)) * cuda_widen(*up_bits))
        })
        .collect()
}

#[test]
fn silu_mul_up_kernels_match_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("silu_mul_up") {
        return;
    }
    let device = device();
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    for seed in [61u64, 62, 63] {
        for len in [1usize, 17, 256, 1024] {
            let mut rng = SplitMix64::new(seed.rotate_left(3) ^ 0x517);
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                match dtype {
                    GdnOutputDType::F32 => {
                        let gate = rng.values(len);
                        let up = rng.values(len);
                        let tensor = silu_mul_up(
                            &device,
                            &f32_tensor(&device, vec![len], &gate),
                            &f32_tensor(&device, vec![len], &up),
                        )
                        .unwrap();
                        comparisons += check_bits_nan_equal(
                            &format!("silu_mul_up.f32 seed={seed} len={len}"),
                            &kernel_silu_mul_up_f32(&gate, &up),
                            &read_f32_bits(&device, &tensor),
                            &mut nan_comparisons,
                        );
                    }
                    GdnOutputDType::BF16 => {
                        let gate = rng.bf16_bit_values(len);
                        let up = rng.bf16_bit_values(len);
                        let tensor = silu_mul_up(
                            &device,
                            &bf16_bit_tensor(&device, vec![len], &gate),
                            &bf16_bit_tensor(&device, vec![len], &up),
                        )
                        .unwrap();
                        comparisons += check_bf16(
                            &format!("silu_mul_up.bf16 seed={seed} len={len}"),
                            &kernel_silu_mul_up_bf16(&gate, &up),
                            &read_bf16_bits(&device, &tensor),
                        );
                    }
                }
            }
        }
    }
    eprintln!("silu_mul_up: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)");
}

// ---------------------------------------------------------------------------
// RouterTopKClover
// ---------------------------------------------------------------------------

/// `claymore_router_top_k_clover_f32`. Thread 0 runs the sequential coreset
/// reduction (per-token full softmax, top-k mass, cumulative selection) in the
/// reference's token order; each thread then routes its own tokens. The output
/// is `[tokens, 2 * top_k]`: the normalized weights in selection order, then
/// the expert ids as exact FP32 integers.
fn kernel_router_top_k_clover(
    logits: &[f32],
    valid: &[f32],
    batch_size: usize,
    tokens_per_batch: usize,
    experts: usize,
    top_k: usize,
    coreset_enabled: bool,
    coreset_top_p: f32,
    preview: bool,
) -> Vec<u32> {
    let coreset_active = coreset_enabled && preview;
    let mut out = vec![0u32; batch_size * tokens_per_batch * 2 * top_k];
    for batch in 0..batch_size {
        let first_token = batch * tokens_per_batch;
        let mut selected_mask = vec![false; experts];
        let mut status = 0.0f32;
        if coreset_active {
            let mut totals = vec![0.0f32; experts];
            for offset in 0..tokens_per_batch {
                let token = first_token + offset;
                if valid[token] == 0.0 {
                    continue;
                }
                let row = &logits[token * experts..(token + 1) * experts];
                // Per-token full-row softmax, exactly clover_router.rs:50-59
                // (the reference's `softmax`), in index order.
                let mut maximum = f32::NEG_INFINITY;
                for value in row {
                    maximum = maximum.max(*value);
                }
                let mut probabilities = vec![0.0f32; experts];
                let mut sum = 0.0f32;
                for expert in 0..experts {
                    probabilities[expert] = cuda_expf(row[expert] - maximum);
                    sum += probabilities[expert];
                }
                for expert in 0..experts {
                    probabilities[expert] /= sum;
                }
                // Top-k mass of the raw score row (clover.cu:627-645): repeated
                // argmax by (total_cmp descending, id ascending), the same
                // prefix as `stable_descending_order(..).take(top_k)`
                // (clover_router.rs:71-73).
                let mut removed = vec![false; experts];
                for _slot in 0..top_k {
                    let best = argmax_key(row, &removed);
                    removed[best] = true;
                    totals[best] += probabilities[best];
                }
            }
            let mut total_mass = 0.0f32;
            for expert in 0..experts {
                total_mass += totals[expert];
            }
            if !total_mass.is_finite() {
                // CPU: `OpError::InvalidCoresetMass` (clover_router.rs:82-84).
                // A launch cannot abort, so the kernel poisons the route rows
                // with NaN instead of returning plausible weights. With finite
                // logits the mass is always finite (every probability is in
                // [0, 1] and the token count is tiny), so this arm is
                // unreachable — which is exactly why the reference can afford
                // to *refuse* here and no reference parity exists for it.
                status = 1.0;
            } else if total_mass > 0.0 {
                for expert in 0..experts {
                    totals[expert] /= total_mass;
                }
                let mut cumulative = 0.0f32;
                let mut selected_count = 0usize;
                for _rank in 0..experts {
                    // Re-select the maximum unselected expert by the same total
                    // order (clover_router.rs:93 `stable_descending_order(&totals)`).
                    let best = argmax_key(&totals, &selected_mask);
                    if cumulative < coreset_top_p || selected_count == 0 {
                        selected_mask[best] = true;
                        cumulative += totals[best];
                        selected_count += 1;
                    } else {
                        break;
                    }
                }
            }
        }
        if coreset_active && status != 0.0 {
            for offset in 0..tokens_per_batch {
                let token = first_token + offset;
                for slot in 0..top_k {
                    out[token * 2 * top_k + slot] = bits_of(f32::NAN);
                    out[token * 2 * top_k + top_k + slot] = bits_of(f32::NAN);
                }
            }
            continue;
        }
        for offset in 0..tokens_per_batch {
            let token = first_token + offset;
            let row = &logits[token * experts..(token + 1) * experts];
            let token_valid = valid[token] != 0.0;
            let mut maximum = f32::NEG_INFINITY;
            for value in row {
                maximum = maximum.max(*value);
            }
            let mut probabilities = vec![0.0f32; experts];
            for expert in 0..experts {
                probabilities[expert] = cuda_expf(row[expert] - maximum);
            }
            let mut sum = 0.0f32;
            for expert in 0..experts {
                sum += probabilities[expert];
            }
            for expert in 0..experts {
                probabilities[expert] /= sum;
            }
            // The coreset mask is folded into the routing row only for valid
            // tokens (clover.cu:716-721 == clover_router.rs:194-202); invalid
            // tokens are deliberately unmasked.
            let scores: Vec<f32> = (0..experts)
                .map(|expert| {
                    if token_valid && coreset_active && !selected_mask[expert] {
                        f32::NEG_INFINITY
                    } else {
                        row[expert]
                    }
                })
                .collect();
            let mut removed = vec![false; experts];
            let mut ids = Vec::with_capacity(top_k);
            let mut selected_probabilities = Vec::with_capacity(top_k);
            let mut denominator = 0.0f32;
            for _slot in 0..top_k {
                let best = argmax_key(&scores, &removed);
                removed[best] = true;
                // A coreset-masked entry contributes exactly 0.0, and so does a
                // genuinely -inf logit (clover.cu:744-746 ==
                // clover_router.rs:211-215).
                let probability = if scores[best] == f32::NEG_INFINITY {
                    0.0
                } else {
                    probabilities[best]
                };
                ids.push(best);
                selected_probabilities.push(probability);
                denominator += probability;
            }
            // clover.cu:749 `fmaxf(denominator, 1e-12f)` ==
            // clover_router.rs:217 `denominator.max(1e-12)`.
            let clamped = denominator.max(1e-12f32);
            for (slot, best) in ids.iter().enumerate() {
                out[token * 2 * top_k + slot] = bits_of(selected_probabilities[slot] / clamped);
                out[token * 2 * top_k + top_k + slot] = bits_of(*best as f32);
            }
        }
    }
    out
}

#[test]
fn router_top_k_clover_kernel_matches_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("router_top_k_clover") {
        return;
    }
    let device = device();
    let mut comparisons = 0u64;
    for seed in [71u64, 72, 73] {
        for &(batch_size, tokens_per_batch, experts, top_k) in &[
            (1usize, 5usize, 8usize, 2usize),
            (3, 4, 12, 3),
            (2, 7, 6, 1),
            (1, 6, 16, 4),
        ] {
            let tokens = batch_size * tokens_per_batch;
            let mut rng = SplitMix64::new(seed.rotate_left(9) ^ 0x077E);
            // Non-finite logits are a typed refusal on the reference
            // (`InvalidRouterLogit`, clover_router.rs:163-169), so the corpus
            // is finite by construction. Ties are explicit: an exactly
            // duplicated row pins the ascending-id tie-break, and the -0.0 /
            // +0.0 pair pins the total_cmp ordering the kernels reproduce.
            let mut logits = rng.finite_values(tokens * experts);
            let tie_rows = [rng.below(tokens), rng.below(tokens)];
            for row in tie_rows {
                for expert in 1..experts {
                    logits[row * experts + expert] = logits[row * experts];
                }
            }
            let zero_row = rng.below(tokens);
            logits[zero_row * experts] = -0.0;
            logits[zero_row * experts + 1] = 0.0;
            // Validity patterns include the all-invalid batch (zero coreset
            // mass: the reference returns the empty coreset and routes the
            // valid-token rows fully masked, which the all-zero mask
            // reproduces; here every token is invalid, so nothing is masked).
            let valid: Vec<f32> = match rng.below(4) {
                0 => vec![1.0; tokens],
                1 => vec![0.0; tokens],
                2 => (0..tokens)
                    .map(|token| {
                        if token / tokens_per_batch == 0 {
                            0.0
                        } else {
                            1.0
                        }
                    })
                    .collect(),
                _ => rng.flags(tokens),
            };
            for top_p in [0.05f32, 0.5, 1.0] {
                for coreset_enabled in [false, true] {
                    for preview in [false, true] {
                        let tensor = router_top_k_clover(
                            &device,
                            &f32_tensor(&device, vec![tokens, experts], &logits),
                            &f32_tensor(&device, vec![tokens], &valid),
                            batch_size,
                            tokens_per_batch,
                            top_k,
                            coreset_enabled,
                            top_p,
                            preview,
                        )
                        .unwrap();
                        let got = kernel_router_top_k_clover(
                            &logits,
                            &valid,
                            batch_size,
                            tokens_per_batch,
                            experts,
                            top_k,
                            coreset_enabled,
                            top_p,
                            preview,
                        );
                        comparisons += check_bits(
                            &format!(
                                "router_top_k_clover seed={seed} b={batch_size} \
                                 tpb={tokens_per_batch} e={experts} k={top_k} p={top_p} \
                                 coreset={coreset_enabled} preview={preview}"
                            ),
                            &got,
                            &read_f32_bits(&device, &tensor),
                        );
                    }
                }
            }
        }
    }
    eprintln!("router_top_k_clover: {comparisons} bit-exact comparisons");
}

// ---------------------------------------------------------------------------
// RotaryEmbedPartial
// ---------------------------------------------------------------------------

fn kernel_rotary_embed_partial_f32(
    input: &[f32],
    cos_table: &[f32],
    sin_table: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
) -> Vec<u32> {
    let half = rotary_dim / 2;
    // The reference starts from `x.clone()` (diffusion.rs:327), so the
    // unrotated tail keeps the input's exact bits.
    let mut out = f32_bits(input);
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            let table_base = token * rotary_dim;
            for pair in 0..half {
                let first = input[base + pair];
                let second = input[base + half + pair];
                let first_cos = cos_table[table_base + pair];
                let first_sin = sin_table[table_base + pair];
                let second_cos = cos_table[table_base + half + pair];
                let second_sin = sin_table[table_base + half + pair];
                // F32: `round` is the identity (diffusion.rs:319-325), so the
                // two products and the difference are plain FP32 ops — no fma,
                // matching clover.cu:781 under -fmad=false.
                out[base + pair] = bits_of(first * first_cos - second * first_sin);
                out[base + half + pair] = bits_of(second * second_cos + first * second_sin);
            }
        }
    }
    out
}

fn kernel_rotary_embed_partial_bf16(
    input: &[u16],
    cos_table: &[u16],
    sin_table: &[u16],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
) -> Vec<u16> {
    let half = rotary_dim / 2;
    // The unrotated tail round-trips through the widening and narrowing
    // conversions (clover.cu:808, `claymore_bf16_bits_cpu(claymore_bf16_bits_to_f32_cpu(..))`),
    // exactly like the reference's `Bf16::to_f32` + `write_numeric`: the identity
    // for every pattern except a signaling NaN, which both quiet and
    // canonicalize to 0x7FC0. See
    // `rotary_bf16_tail_canonicalizes_the_signaling_nan_payload`.
    let mut out = input.to_vec();
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for pair in rotary_dim..head_dim {
                out[base + pair] = cuda_bf16_bits_cpu(cuda_widen(input[base + pair]));
            }
        }
    }
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            let table_base = token * rotary_dim;
            for pair in 0..half {
                let first = cuda_widen(input[base + pair]);
                let second = cuda_widen(input[base + half + pair]);
                let first_cos = cuda_widen(cos_table[table_base + pair]);
                let first_sin = cuda_widen(sin_table[table_base + pair]);
                let second_cos = cuda_widen(cos_table[table_base + half + pair]);
                let second_sin = cuda_widen(sin_table[table_base + half + pair]);
                // diffusion.rs:339-341 `round(round(a * cos) - round(b * sin))`:
                // every product is rounded once, then the sum/difference is
                // rounded once at the store.
                let rounded_first =
                    cuda_round_bf16(first * first_cos) - cuda_round_bf16(second * first_sin);
                let rounded_second =
                    cuda_round_bf16(second * second_cos) + cuda_round_bf16(first * second_sin);
                out[base + pair] = cuda_bf16_bits_cpu(rounded_first);
                out[base + half + pair] = cuda_bf16_bits_cpu(rounded_second);
            }
        }
    }
    out
}

#[test]
fn rotary_embed_partial_kernels_match_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("rotary_embed_partial") {
        return;
    }
    let device = device();
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    // (tokens, heads, head_dim, rotary_dim). head_dim > rotary_dim exercises
    // the unrotated tail; rotary_dim == 2 the single-pair minimum, and
    // rotary_dim == head_dim the no-tail case.
    let shapes = [
        (3usize, 2usize, 8usize, 6usize),
        (2, 1, 4, 4),
        (5, 3, 6, 2),
        (1, 4, 12, 10),
    ];
    for seed in [81u64, 82] {
        for &(tokens, heads, head_dim, rotary_dim) in &shapes {
            let mut rng = SplitMix64::new(seed.rotate_left(19) ^ 0x07E);
            for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                match dtype {
                    GdnOutputDType::F32 => {
                        let input = rng.values(tokens * heads * head_dim);
                        let cos_table = rng.values(tokens * rotary_dim);
                        let sin_table = rng.values(tokens * rotary_dim);
                        let tensor = rotary_embed_partial(
                            &device,
                            &f32_tensor(&device, vec![tokens, heads, head_dim], &input),
                            &f32_tensor(&device, vec![tokens, rotary_dim], &cos_table),
                            &f32_tensor(&device, vec![tokens, rotary_dim], &sin_table),
                        )
                        .unwrap();
                        comparisons += check_bits_nan_equal(
                            &format!(
                                "rotary_embed_partial.f32 seed={seed} {tokens}x{heads}x{head_dim} \
                                 rotary={rotary_dim}"
                            ),
                            &kernel_rotary_embed_partial_f32(
                                &input, &cos_table, &sin_table, tokens, heads, head_dim, rotary_dim,
                            ),
                            &read_f32_bits(&device, &tensor),
                            &mut nan_comparisons,
                        );
                    }
                    GdnOutputDType::BF16 => {
                        // The unrotated tail is cloned as raw bits by the
                        // kernel; keep the tail clear of signaling-NaN payloads,
                        // whose only divergence is pinned by its own test.
                        let mut input = rng.bf16_bit_values(tokens * heads * head_dim);
                        for token in 0..tokens {
                            for head in 0..heads {
                                for index in rotary_dim..head_dim {
                                    let slot = (token * heads + head) * head_dim + index;
                                    if is_signaling_bf16(input[slot]) {
                                        input[slot] = Bf16::QUIET_NAN_BITS;
                                    }
                                }
                            }
                        }
                        let cos_table = rng.bf16_bit_values(tokens * rotary_dim);
                        let sin_table = rng.bf16_bit_values(tokens * rotary_dim);
                        let tensor = rotary_embed_partial(
                            &device,
                            &bf16_bit_tensor(
                                &device,
                                vec![tokens, heads, head_dim],
                                input.as_slice(),
                            ),
                            &bf16_bit_tensor(&device, vec![tokens, rotary_dim], &cos_table),
                            &bf16_bit_tensor(&device, vec![tokens, rotary_dim], &sin_table),
                        )
                        .unwrap();
                        comparisons += check_bf16(
                            &format!(
                                "rotary_embed_partial.bf16 seed={seed} {tokens}x{heads}x{head_dim} \
                                 rotary={rotary_dim}"
                            ),
                            &kernel_rotary_embed_partial_bf16(
                                &input, &cos_table, &sin_table, tokens, heads, head_dim, rotary_dim,
                            ),
                            &read_bf16_bits(&device, &tensor),
                        );
                    }
                }
            }
        }
    }
    eprintln!(
        "rotary_embed_partial: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)"
    );
}

fn is_signaling_bf16(bits: u16) -> bool {
    bits & 0x7f80 == 0x7f80 && bits & 0x007f != 0 && bits & 0x0040 == 0
}

/// The BF16 rotary tail, pinned on the payload that made the difference
/// visible: the kernel (`clover.cu:808`) round-trips the unrotated elements
/// through `claymore_bf16_bits_cpu(claymore_bf16_bits_to_f32_cpu(..))`, the
/// reference clones them through `Bf16::to_f32` + `write_numeric`, and both quiet
/// a signaling NaN and canonicalize it to `0x7FC0`. It used to be a raw bit
/// clone (`((const uint16_t *)in)[pair]`), which emitted the signaling payload
/// the reference never produces.
#[test]
fn rotary_bf16_tail_canonicalizes_the_signaling_nan_payload() {
    let device = device();
    const TOKENS: usize = 1;
    const HEADS: usize = 1;
    const HEAD_DIM: usize = 4;
    const ROTARY_DIM: usize = 2;
    // Indices 0 and 1 are the rotated half (rotary_dim = 2), indices 2 and 3
    // are the unrotated tail: index 3 carries the signaling NaN payload.
    let input = [0x3F80u16, 0xBF80, 0x3F80, 0x7F81];
    let cos_table = [0x3F80u16, 0x0000];
    let sin_table = [0x0000u16, 0x3F80];
    let tensor = rotary_embed_partial(
        &device,
        &bf16_bit_tensor(&device, vec![TOKENS, HEADS, HEAD_DIM], &input),
        &bf16_bit_tensor(&device, vec![TOKENS, ROTARY_DIM], &cos_table),
        &bf16_bit_tensor(&device, vec![TOKENS, ROTARY_DIM], &sin_table),
    )
    .unwrap();
    let reference = read_bf16_bits(&device, &tensor);
    let kernel = kernel_rotary_embed_partial_bf16(
        &input, &cos_table, &sin_table, TOKENS, HEADS, HEAD_DIM, ROTARY_DIM,
    );
    assert!(is_signaling_bf16(input[ROTARY_DIM + 1]));
    // The rotated half and the tail both agree with the reference.
    check_bf16(
        "rotary_embed_partial.bf16 signaling-NaN tail",
        &kernel,
        &reference,
    );
    assert_eq!(
        &kernel[ROTARY_DIM..],
        &[0x3F80, Bf16::QUIET_NAN_BITS],
        "the BF16 rotary tail no longer canonicalizes the signaling NaN payload"
    );
    eprintln!(
        "rotary_embed_partial.bf16 tail: {:04x}/{:04x} on both sides for input {:04x}/{:04x} \
         (2 comparisons)",
        kernel[2], kernel[3], input[2], input[3]
    );
}

// ---------------------------------------------------------------------------
// AttentionFp32Scores
// ---------------------------------------------------------------------------

/// `claymore_attention_fp32_scores_f32` / `_bf16`: the whole score chain stays
/// FP32 — this is the `Fp32UntilSoftmax` policy of
/// `diffusion::attention_with_score_policy` (diffusion.rs:462-470) and the
/// entire difference from the frozen M10 attention kernels. Only the softmax
/// probabilities narrow to the value dtype before the FP32 value reduction
/// (diffusion.rs:476-481, the `round_to_dtype` of the probabilities).
fn kernel_attention_fp32_scores(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    mask: Option<&[f32]>,
    scale: f32,
    query_tokens: usize,
    key_tokens: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<u32> {
    let groups = heads / kv_heads;
    let mut out = vec![0u32; query_tokens * heads * head_dim];
    for token in 0..query_tokens {
        for head in 0..heads {
            let kv_head = head / groups;
            let q =
                &query[(token * heads + head) * head_dim..(token * heads + head + 1) * head_dim];
            let mut scores = vec![0.0f32; key_tokens];
            for index in 0..key_tokens {
                let k_row = &key[(index * kv_heads + kv_head) * head_dim
                    ..(index * kv_heads + kv_head + 1) * head_dim];
                let mut accumulator = 0.0f32;
                for dim in 0..head_dim {
                    // clover.cu:871 fmaf == diffusion.rs:446
                    // `accumulator = q[..].mul_add(k[..], accumulator)`.
                    accumulator = q[dim].mul_add(k_row[dim], accumulator);
                }
                let mut score = accumulator * scale;
                if let Some(mask) = mask {
                    // clover.cu:875 `score += mask[...]` == diffusion.rs:467
                    // (a plain FP32 add, no rounding point in between).
                    score += mask[token * key_tokens + index];
                }
                scores[index] = score;
            }
            let mut probabilities = vec![0.0f32; key_tokens];
            cuda_softmax_row(&scores, &mut probabilities);
            for dim in 0..head_dim {
                let mut accumulator = 0.0f32;
                for index in 0..key_tokens {
                    let v_row = &value[(index * kv_heads + kv_head) * head_dim
                        ..(index * kv_heads + kv_head + 1) * head_dim];
                    // clover.cu:888 fmaf == diffusion.rs:480
                    // `out_row[dim] = probability.mul_add(v[..], out_row[dim])`;
                    // both sides accumulate over key_tokens in index order for
                    // a fixed dim, which is the same chain.
                    accumulator = probabilities[index].mul_add(v_row[dim], accumulator);
                }
                out[(token * heads + head) * head_dim + dim] = bits_of(accumulator);
            }
        }
    }
    out
}

fn kernel_attention_fp32_scores_bf16(
    query: &[u16],
    key: &[u16],
    value: &[u16],
    mask: Option<&[f32]>,
    scale: f32,
    query_tokens: usize,
    key_tokens: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<u16> {
    let groups = heads / kv_heads;
    let mut out = vec![0u16; query_tokens * heads * head_dim];
    for token in 0..query_tokens {
        for head in 0..heads {
            let kv_head = head / groups;
            let q_base = (token * heads + head) * head_dim;
            let mut scores = vec![0.0f32; key_tokens];
            for index in 0..key_tokens {
                let k_base = (index * kv_heads + kv_head) * head_dim;
                let mut accumulator = 0.0f32;
                for dim in 0..head_dim {
                    // Scores stay FP32: neither the product chain nor the mask
                    // addition ever narrows to BF16 (clover.cu:920-931, the
                    // documented difference from the M10 kernel).
                    accumulator = cuda_widen(query[q_base + dim])
                        .mul_add(cuda_widen(key[k_base + dim]), accumulator);
                }
                let mut score = accumulator * scale;
                if let Some(mask) = mask {
                    score += mask[token * key_tokens + index];
                }
                scores[index] = score;
            }
            let mut probabilities = vec![0.0f32; key_tokens];
            cuda_softmax_row(&scores, &mut probabilities);
            // The pinned reference narrows each probability to BF16 (with the
            // CPU NaN rule) before the value reduction: `round_to_dtype(&probs,
            // BF16)` at diffusion.rs:476.
            for probability in probabilities.iter_mut() {
                *probability = cuda_round_bf16(*probability);
            }
            for dim in 0..head_dim {
                let mut accumulator = 0.0f32;
                for index in 0..key_tokens {
                    let v_base = (index * kv_heads + kv_head) * head_dim;
                    accumulator =
                        probabilities[index].mul_add(cuda_widen(value[v_base + dim]), accumulator);
                }
                out[(token * heads + head) * head_dim + dim] = cuda_bf16_bits_cpu(accumulator);
            }
        }
    }
    out
}

#[test]
fn attention_fp32_scores_kernels_match_the_cpu_reference_bit_for_bit() {
    if !oracle_or_skip("attention_fp32_scores") {
        return;
    }
    let device = device();
    let mut comparisons = 0u64;
    let mut nan_comparisons = 0u64;
    // (query_tokens, key_tokens, heads, kv_heads, head_dim). kv_heads < heads
    // pins the grouped-query broadcast.
    let shapes = [
        (2usize, 3usize, 2usize, 2usize, 4usize),
        (3, 5, 4, 2, 8),
        (1, 1, 1, 1, 3),
        (2, 7, 3, 1, 5),
    ];
    for seed in [91u64, 92] {
        for &(query_tokens, key_tokens, heads, kv_heads, head_dim) in &shapes {
            let scale_pool = [1.0f32, 0.35355338, -0.5, 8.0];
            for scale in scale_pool {
                let mask_modes = [None, Some("additive"), Some("fully masked row")];
                for mask_mode in mask_modes {
                    for dtype in [GdnOutputDType::F32, GdnOutputDType::BF16] {
                        let mut rng = SplitMix64::new(
                            seed.rotate_left(29)
                                ^ 0xAE17
                                ^ (bits_of(scale) as u64)
                                ^ (mask_mode.unwrap_or("") == "additive") as u64
                                ^ (mask_mode.unwrap_or("") == "fully masked row") as u64
                                ^ (dtype_code(dtype) as u64) << 7,
                        );
                        let mask: Option<Vec<f32>> = match mask_mode {
                            None => None,
                            // The additive mask is the contract's F32 slot: a
                            // blocked key is -inf, an open key is 0.0
                            // (diffusion.rs:410-418).
                            Some("additive") => Some(
                                (0..query_tokens * key_tokens)
                                    .map(|_| {
                                        if rng.below(100) < 40 {
                                            f32::NEG_INFINITY
                                        } else {
                                            0.0
                                        }
                                    })
                                    .collect(),
                            ),
                            // A fully masked row yields an all-zero probability
                            // row and therefore a zero output row, never NaN;
                            // mask builders reject such masks, the kernels and
                            // the reference both implement the convention.
                            _ => {
                                let mut mask = vec![0.0f32; query_tokens * key_tokens];
                                for index in 0..key_tokens {
                                    mask[index] = f32::NEG_INFINITY;
                                }
                                Some(mask)
                            }
                        };
                        let mask_tensor = mask
                            .as_ref()
                            .map(|mask| f32_tensor(&device, vec![query_tokens, key_tokens], mask));
                        match dtype {
                            GdnOutputDType::F32 => {
                                let query = rng.values(query_tokens * heads * head_dim);
                                // A NaN key poisons every softmax row of every
                                // query token, a NaN value every output column;
                                // the keys and values stay NaN-free, the queries
                                // keep their NaN payloads.
                                let key = rng.values_cold(key_tokens * kv_heads * head_dim);
                                let value = rng.values_cold(key_tokens * kv_heads * head_dim);
                                let tensor = attention_fp32_scores(
                                    &device,
                                    &f32_tensor(
                                        &device,
                                        vec![query_tokens, heads, head_dim],
                                        &query,
                                    ),
                                    &f32_tensor(
                                        &device,
                                        vec![key_tokens, kv_heads, head_dim],
                                        &key,
                                    ),
                                    &f32_tensor(
                                        &device,
                                        vec![key_tokens, kv_heads, head_dim],
                                        &value,
                                    ),
                                    mask_tensor.as_ref(),
                                    scale,
                                )
                                .unwrap();
                                comparisons += check_bits_nan_equal(
                                    &format!(
                                        "attention_fp32_scores.f32 seed={seed} \
                                         {query_tokens}x{key_tokens}x{heads}x{kv_heads}x{head_dim} \
                                         scale={scale} mask={mask_mode:?}"
                                    ),
                                    &kernel_attention_fp32_scores(
                                        &query,
                                        &key,
                                        &value,
                                        mask.as_deref(),
                                        scale,
                                        query_tokens,
                                        key_tokens,
                                        heads,
                                        kv_heads,
                                        head_dim,
                                    ),
                                    &read_f32_bits(&device, &tensor),
                                    &mut nan_comparisons,
                                );
                            }
                            GdnOutputDType::BF16 => {
                                let query = rng.bf16_bit_values(query_tokens * heads * head_dim);
                                let key = rng.bf16_bit_values(key_tokens * kv_heads * head_dim);
                                let value = rng.bf16_bit_values(key_tokens * kv_heads * head_dim);
                                let tensor = attention_fp32_scores(
                                    &device,
                                    &bf16_bit_tensor(
                                        &device,
                                        vec![query_tokens, heads, head_dim],
                                        &query,
                                    ),
                                    &bf16_bit_tensor(
                                        &device,
                                        vec![key_tokens, kv_heads, head_dim],
                                        &key,
                                    ),
                                    &bf16_bit_tensor(
                                        &device,
                                        vec![key_tokens, kv_heads, head_dim],
                                        &value,
                                    ),
                                    mask_tensor.as_ref(),
                                    scale,
                                )
                                .unwrap();
                                comparisons += check_bf16(
                                    &format!(
                                        "attention_fp32_scores.bf16 seed={seed} \
                                         {query_tokens}x{key_tokens}x{heads}x{kv_heads}x{head_dim} \
                                         scale={scale} mask={mask_mode:?}"
                                    ),
                                    &kernel_attention_fp32_scores_bf16(
                                        &query,
                                        &key,
                                        &value,
                                        mask.as_deref(),
                                        scale,
                                        query_tokens,
                                        key_tokens,
                                        heads,
                                        kv_heads,
                                        head_dim,
                                    ),
                                    &read_bf16_bits(&device, &tensor),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "attention_fp32_scores: {comparisons} bit-exact comparisons ({nan_comparisons} NaN-vs-NaN)"
    );
}
