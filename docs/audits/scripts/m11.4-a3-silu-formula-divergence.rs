// Throwaway diagnostic (not committed): compares the two SiLU formulations present
// at HEAD c9b0ede — moe.rs local `value/(1+exp(-value))` vs canonical
// claymore-tensor `x*sigmoid` with stable branch.
fn silu_local(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}
fn silu_canonical(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return value;
    }
    if value == f32::NEG_INFINITY {
        return -0.0;
    }
    let sigmoid = if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    };
    value * sigmoid
}
fn main() {
    let mut mismatches = 0usize;
    let mut total = 0usize;
    let mut max_abs_diff = 0f32;
    let mut worst = (0f32, 0f32, 0f32);
    // deterministic LCG over [-40, 40]
    let mut state: u64 = 0x9E3779B97F4A7C15;
    for i in 0..20_000_000usize {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        let x = (u * 80.0 - 40.0) as f32;
        let a = silu_local(x);
        let b = silu_canonical(x);
        total += 1;
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
            let d = (a - b).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
                worst = (x, a, b);
            }
        }
        if i == 0 {
            println!("sanity x=1 local={:e} canon={:e}", silu_local(1.0), silu_canonical(1.0));
        }
    }
    println!(
        "samples={total} bit_mismatches={mismatches} rate={:.4}%",
        100.0 * mismatches as f64 / total as f64
    );
    println!(
        "max_abs_diff={max_abs_diff:e} at x={:e} local={:e} canonical={:e}",
        worst.0, worst.1, worst.2
    );
    for x in [-100.0f32, -90.0, -1.0, -0.0, 0.0, 1.0, 90.0, 100.0] {
        println!(
            "x={x:e} local_bits={:#010x} canonical_bits={:#010x}",
            silu_local(x).to_bits(),
            silu_canonical(x).to_bits()
        );
    }
}
