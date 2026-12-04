/*
 * Claymore M11.5 Clover device math.
 *
 * Additional FP32 helpers for the Clover kernels (`clover.cu`). This header
 * is deliberately separate from `claymore_math.cuh`: the M10 PTX modules are
 * frozen (they are never regenerated), so no symbol — including `__constant__`
 * tables — may be added to the shared header. Everything here compiles only
 * into `clover.ptx`.
 *
 * Numerical policy (identical to the CPU references in
 * `claymore-tensor/src/clover_gdn.rs`, `clover_router.rs`, `ops.rs`,
 * `activations.rs` and `diffusion.rs`):
 *   - BF16 values are widened bit-exactly to FP32;
 *   - reductions run in FP32 in the reference's index order; explicit
 *     `fmaf` only where the Rust reference uses `mul_add`;
 *   - only the documented rounding points narrow to BF16, with the exact
 *     `Bf16::from_f32` rule (RNE, NaN canonicalized to 0x7FC0);
 *   - `log1pf` and `logf` are transcriptions of the glibc 2.39
 *     implementations installed on the campaign target
 *     (`sysdeps/ieee754/flt-32/s_log1pf.c`, `e_logf.c`, `e_logf_data.c`,
 *     `math_errf.c`), reached on the CPU side through Rust `f32::ln_1p` and
 *     `f32::ln`; the same `expf` port as the M10 kernels comes from
 *     `claymore_math.cuh`;
 *   - build every PTX with `-fmad=false` (see the regeneration command in
 *     `clover.cu`). The Rust mirror in
 *     `crates/claymore-model-clover/tests/m11_5_clover_kernel_parity.rs`
 *     sweeps these ports against the pinned glibc 2.39 oracle.
 */

#ifndef CLAYMORE_CLOVER_MATH_CUH
#define CLAYMORE_CLOVER_MATH_CUH

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "claymore_math.cuh"

// ---------------------------------------------------------------------------
// BF16 rounding with the exact CPU `Bf16::from_f32` / `to_f32` semantics.
//
// The M10 header exposes `__float2bfloat16_rn`, which keeps arbitrary NaN
// payloads; `Bf16::from_f32` canonicalizes every NaN to the quiet pattern
// 0x7FC0, and `Bf16::to_f32` quiets a signaling BF16 NaN on widening. The
// Clover references use the Rust rule at every rounding point, so the Clover
// kernels must too. These helpers reproduce the Rust rule bit for bit; they do
// not replace the M10 helpers, which stay frozen with their PTX.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t claymore_bf16_bits_cpu(float value) {
  const uint32_t bits = __float_as_uint(value);
  // Bf16::from_f32: every NaN maps to the canonical quiet pattern 0x7FC0.
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
    return 0x7FC0u;
  }
  // Round-to-nearest-even on the low 16 bits: bit 15 is the rounding bit,
  // bits 14..0 form the sticky bit (the Rust reference's exact rule). A
  // carry out of the significand increments the exponent, producing the
  // infinity pattern on overflow, exactly like the Rust wrapping add.
  const uint16_t truncated = (uint16_t)(bits >> 16);
  const uint32_t round_bit = (bits >> 15) & 1u;
  const uint32_t sticky = (bits & 0x7FFFu) != 0u;
  const uint32_t lsb = (uint32_t)truncated & 1u;
  if (round_bit && (sticky || lsb)) {
    return (uint16_t)(truncated + 1u);
  }
  return truncated;
}

__device__ __forceinline__ float claymore_bf16_bits_to_f32_cpu(uint16_t bits) {
  // Exact widening; a signaling BF16 NaN is quieted, matching
  // `Bf16::to_f32`.
  uint32_t word = ((uint32_t)bits) << 16;
  if ((bits & 0x7F80u) == 0x7F80u && (bits & 0x007Fu) != 0u) {
    word |= 0x00400000u;
  }
  return __uint_as_float(word);
}

// Round a float through BF16 (round-to-nearest-even with the CPU NaN rule)
// and widen back, exactly like `round_value` / `round_output` /
// `GdnOutputDType::BF16` on the CPU. `dtype` is the kernel's explicit
// activation-dtype parameter: 0 = F32, 1 = BF16 (never a silent default).
__device__ __forceinline__ float claymore_round_bf16(float value) {
  return claymore_bf16_bits_to_f32_cpu(claymore_bf16_bits_cpu(value));
}

__device__ __forceinline__ float claymore_round_activation(float value,
                                                           int32_t dtype) {
  return (dtype == 1) ? claymore_round_bf16(value) : value;
}

__device__ __forceinline__ float claymore_round_product(float lhs, float rhs,
                                                        int32_t dtype) {
  return claymore_round_activation(lhs * rhs, dtype);
}

// ---------------------------------------------------------------------------
// Canonical scalar activations (bit-exact mirrors of
// `claymore_tensor::activations::{silu_scalar, sigmoid_scalar}`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float claymore_silu_scalar(float value) {
  if (isnan(value) || value == INFINITY) {
    return value;
  }
  if (value == -INFINITY) {
    return -0.0f;
  }
  return value / (1.0f + claymore_expf(-value));
}

__device__ __forceinline__ float claymore_sigmoid_scalar(float value) {
  if (isnan(value)) {
    return value;
  }
  if (value == INFINITY) {
    return 1.0f;
  }
  if (value == -INFINITY) {
    return 0.0f;
  }
  return 1.0f / (1.0f + claymore_expf(-value));
}

// ---------------------------------------------------------------------------
// `f32::total_cmp` key: a monotonic signed-integer transform of the FP32
// word. `stable_descending_order` compares `total_cmp` results, so the
// kernels order through these keys (-0.0 sorts below +0.0).
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t claymore_total_cmp_key(float value) {
  const int32_t bits = __float_as_int(value);
  return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}

// ---------------------------------------------------------------------------
// glibc 2.39 `log1pf` (sysdeps/ieee754/flt-32/s_log1pf.c), transcribed
// literally. FP exception raising (`math_force_eval`,
// `math_check_force_underflow`) has no GPU meaning and is omitted; it never
// changes the returned value. `__log1pf(-1)` returns -inf and `__log1pf(x<-1)`
// returns NaN, matching the CPU values consumed by the GDN softplus chain.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float claymore_log1pf(float x) {
  const float ln2_hi = __uint_as_float(0x3f317180); /* 6.9313812256e-01  */
  const float ln2_lo = __uint_as_float(0x3717f7d1); /* 9.0580006145e-06  */
  const float two25 = __uint_as_float(0x4c000000);  /* 3.355443200e+07   */
  const float Lp1 = __uint_as_float(0x3F2AAAAB);    /* 6.6666668653e-01  */
  const float Lp2 = __uint_as_float(0x3ECCCCCD);    /* 4.0000000596e-01  */
  const float Lp3 = __uint_as_float(0x3E924925);    /* 2.8571429849e-01  */
  const float Lp4 = __uint_as_float(0x3E638E29);    /* 2.2222198546e-01  */
  const float Lp5 = __uint_as_float(0x3E3A3325);    /* 1.8183572590e-01  */
  const float Lp6 = __uint_as_float(0x3E1CD04F);    /* 1.5313838422e-01  */
  const float Lp7 = __uint_as_float(0x3E178897);    /* 1.4798198640e-01  */
  const float zero = 0.0f;

  float hfsq, f = 0.0f, c = 0.0f, s, z, R, u = 0.0f;
  int32_t k, hx, hu = 0, ax;

  hx = __float_as_int(x);
  ax = hx & 0x7FFFFFFF;

  k = 1;
  if (hx < 0x3ED413D7) { /* x < 0.41422  */
    if (ax >= 0x3F800000) {              /* x <= -1.0 */
      if (x == (float)-1.0f) return -INFINITY; /* -two25/zero: log1p(-1)=-inf */
      else return (x - x) / (x - x);               /* log1p(x<-1)=NaN */
    }
    if (ax < 0x31000000) { /* |x| < 2**-29 */
      if (ax < 0x24800000) /* |x| < 2**-54 */
        return x;
      else
        return x - x * x * (float)0.5;
    }
    if (hx > 0 || hx <= (int32_t)0xBE95F61F) {
      k = 0;
      f = x;
      hu = 1;
    } /* -0.2929<x<0.41422 */
  }
  if (hx >= 0x7F800000) return x + x;
  if (k != 0) {
    if (hx < 0x5A000000) {
      u = (float)1.0 + x;
      hu = __float_as_int(u);
      k = (hu >> 23) - 127;
      /* correction term */
      c = (k > 0) ? (float)1.0 - (u - x) : x - (u - (float)1.0);
      c /= u;
    } else {
      u = x;
      hu = __float_as_int(u);
      k = (hu >> 23) - 127;
      c = 0;
    }
    hu &= 0x007FFFFF;
    if (hu < 0x3504F7) {
      u = __int_as_float(hu | 0x3F800000); /* normalize u */
    } else {
      k += 1;
      u = __int_as_float(hu | 0x3F000000); /* normalize u/2 */
      hu = (0x00800000 - hu) >> 2;
    }
    f = u - (float)1.0;
  }
  hfsq = (float)0.5 * f * f;
  if (hu == 0) { /* |f| < 2**-20 */
    if (f == zero) {
      if (k == 0)
        return zero;
      else {
        c += k * ln2_lo;
        return k * ln2_hi + c;
      }
    }
    R = hfsq * (1.0f - 0.66666666666666666f * f);
    if (k == 0)
      return f - R;
    else
      return k * ln2_hi - ((R - (k * ln2_lo + c)) - f);
  }
  s = f / ((float)2.0 + f);
  z = s * s;
  R = z * (Lp1 + z * (Lp2 + z * (Lp3 + z * (Lp4 + z * (Lp5 + z * (Lp6 + z * Lp7))))));
  if (k == 0)
    return f - (hfsq - s * (hfsq + R));
  else
    return k * ln2_hi - ((hfsq - (s * (hfsq + R) + (k * ln2_lo + c))) - f);
}

// ---------------------------------------------------------------------------
// glibc 2.39 `logf` (sysdeps/ieee754/flt-32/e_logf.c with the `__logf_data`
// table from `e_logf_data.c`), transcribed literally. The error helpers from
// `math_errf.c` return the plain IEEE values: logf(+0) = -inf, logf(x<0 or
// NaN) = the default quiet NaN produced by (x - x) / (x - x).
// LOGF_TABLE_BITS = 4, LOGF_POLY_ORDER = 4.
// ---------------------------------------------------------------------------

__constant__ unsigned long long claymore_logf_invc[16] = {
    0x3FF661EC79F8F3BEULL, 0x3FF571ED4AAF883DULL, 0x3FF49539F0F010B0ULL, 0x3FF3C995B0B80385ULL,
    0x3FF30D190C8864A5ULL, 0x3FF25E227B0B8EA0ULL, 0x3FF1BB4A4A1A343FULL, 0x3FF12358F08AE5BAULL,
    0x3FF0953F419900A7ULL, 0x3FF0000000000000ULL, 0x3FEE608CFD9A47ACULL, 0x3FECA4B31F026AA0ULL,
    0x3FEB2036576AFCE6ULL, 0x3FE9C2D163A1AA2DULL, 0x3FE886E6037841EDULL, 0x3FE767DCF5534862ULL,
};
__constant__ unsigned long long claymore_logf_logc[16] = {
    0xBFD57BF7808CAADEULL, 0xBFD2BEF0A7C06DDBULL, 0xBFD01EAE7F513A67ULL, 0xBFCB31D8A68224E9ULL,
    0xBFC6574F0AC07758ULL, 0xBFC1AA2BC79C8100ULL, 0xBFBA4E76CE8C0E5EULL, 0xBFB1973C5A611CCCULL,
    0xBFA252F438E10C1EULL, 0x0000000000000000ULL, 0x3FAAA5AA5DF25984ULL, 0x3FBC5E53AA362EB4ULL,
    0x3FC526E57720DB08ULL, 0x3FCBC2860D224770ULL, 0x3FD1058BC8A07EE1ULL, 0x3FD4043057B6EE09ULL,
};
__constant__ unsigned long long claymore_logf_poly[3] = {
    0xBFD00EA348B88334ULL, 0x3FD5575B0BE00B6AULL, 0xBFDFFFFEF20A4123ULL,
};
#define CLAYMORE_LOGF_LN2 (__longlong_as_double(0x3FE62E42FEFA39EFULL))

__device__ __forceinline__ double claymore_logf_tab(int index, const unsigned long long *table) {
  // The glibc table entries are exact double bit patterns; the constants above
  // are those patterns, so no reinterpretation is needed beyond the cast.
  return __longlong_as_double(table[index]);
}

__device__ __forceinline__ float claymore_logf(float x) {
  uint32_t ix = __float_as_uint(x);
  double z, r, r2, y, y0, invc, logc;
  uint32_t iz, tmp;
  int k, i;

  /* Fix sign of zero with downward rounding when x==1. */
  if (ix == 0x3F800000) return 0.0f;
  if (ix - 0x00800000 >= 0x7F800000 - 0x00800000) {
    /* x < 0x1p-126 or inf or nan. */
    if (ix * 2 == 0) return -INFINITY; /* __math_divzerof(1): -1/0 = -inf */
    if (ix == 0x7F800000) return x;    /* log(inf) == inf */
    if ((ix & 0x80000000) || ix * 2 >= 0xFF000000)
      return (x - x) / (x - x); /* __math_invalidf */
    /* x is subnormal, normalize it and fall through (glibc normalizes ix in
       place; there is no second evaluation of the log). */
    ix = __float_as_uint(x * 0x1p23f);
    ix -= 23u << 23;
  }

  /* x = 2^k z; where z is in range [OFF,2*OFF] and exact. */
  tmp = ix - 0x3F330000u;
  i = (int)(tmp >> (23 - 4)) % 16;
  k = (int32_t)tmp >> 23; /* arithmetic shift */
  iz = ix - (tmp & (0x1FFu << 23));
  invc = claymore_logf_tab(i, claymore_logf_invc);
  logc = claymore_logf_tab(i, claymore_logf_logc);
  z = (double)__uint_as_float(iz);

  /* log(x) = log1p(z/c-1) + log(c) + k*Ln2 */
  r = z * invc - 1;
  y0 = logc + (double)k * CLAYMORE_LOGF_LN2;

  /* Pipelined polynomial evaluation to approximate log1p(r). */
  r2 = r * r;
  y = claymore_logf_tab(1, claymore_logf_poly) * r + claymore_logf_tab(2, claymore_logf_poly);
  y = claymore_logf_tab(0, claymore_logf_poly) * r2 + y;
  y = y * r2 + (y0 + r);
  return (float)y;
}

#endif  // CLAYMORE_CLOVER_MATH_CUH
