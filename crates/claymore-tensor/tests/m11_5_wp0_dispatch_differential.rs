//! M11.5 WP0 differential harness: drives the Clover GDN stage ladder and
//! the RMSNorm-SiLU gate / SiLU·up / Clover router stages **through
//! `TensorDispatcher::execute`** and reports each stage against the pinned
//! torch-CPU goldens in `claymore_gdn_upstream_fixtures`.
//!
//! Bounds are the predeclared comparison policy of `tools/m11/README.md`,
//! unchanged: relative 2⁻⁷ (≤ 2 BF16 ULPs of the expected value) for BF16
//! outputs, absolute 1e-6 for FP32 gate values and absolute 2e-6 for the
//! FP32 recurrent state. There is no upstream golden fixture for the SwiGLU
//! intermediate or for the Clover router in this fixture set, so those two
//! stages are compared bit-exactly (bound 0) against the pinned upstream
//! formula transcribed here directly from the reference semantics
//! (`Bf16::from_f32(silu(gate_f32) * up_f32)`; the routing selection and
//! renormalization rule). Bit-identity of the router against the production
//! `route_batched` is proven separately in the model crate.
//!
//! Per stage the harness reports: max absolute difference, max relative
//! difference, relative RMS, the out-of-bound element count and the index of
//! the first divergent element, then asserts zero out-of-bound elements and
//! prints the first divergent stage.

use claymore_core::MemoryTier;
use claymore_device::{CpuDevice, DType, Device};
use claymore_tensor::clover_gdn_upstream_fixtures as fixtures;
use claymore_tensor::{
    Bf16, CpuReferenceBackend, ExecutionRequest, GdnDimensions, GdnOutputDType, Tensor,
    TensorDispatcher, TensorOp,
};

struct StageReport {
    name: &'static str,
    max_abs: f32,
    max_rel: f32,
    rel_rms: f32,
    out_of_bounds: usize,
    first_divergent: Option<usize>,
}

impl StageReport {
    fn new(
        name: &'static str,
        actual: &[f32],
        expected: &[f32],
        bound: &dyn Fn(usize) -> f32,
    ) -> Self {
        assert_eq!(actual.len(), expected.len(), "{name}: stage length");
        let mut report = StageReport {
            name,
            max_abs: 0.0,
            max_rel: 0.0,
            rel_rms: 0.0,
            out_of_bounds: 0,
            first_divergent: None,
        };
        let mut squared = 0.0f64;
        let mut expected_energy = 0.0f64;
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            let diff = (a - e).abs();
            report.max_abs = report.max_abs.max(diff);
            let relative = diff / e.abs().max(f32::MIN_POSITIVE);
            report.max_rel = report.max_rel.max(relative);
            squared += (diff as f64) * (diff as f64);
            expected_energy += (*e as f64) * (*e as f64);
            if diff > bound(index) {
                report.out_of_bounds += 1;
                if report.first_divergent.is_none() {
                    report.first_divergent = Some(index);
                }
            }
        }
        report.rel_rms = if expected_energy > 0.0 {
            ((squared / expected_energy).sqrt()) as f32
        } else {
            (squared.sqrt()) as f32
        };
        report
    }
}

/// Predeclared relative bound: at most 2 representable BF16 ULPs of the
/// expected value (spacing `max(abs(expected), 2^-126) / 128`).
fn bf16_relative_bound(expected: &[f32]) -> impl Fn(usize) -> f32 + '_ {
    move |index| expected[index].abs().max(f32::MIN_POSITIVE) / 128.0
}

fn absolute_bound(value: f32) -> impl Fn(usize) -> f32 {
    move |_index| value
}

/// Exact-bit bound (formula transcriptions): any bit difference diverges.
fn zero_bound() -> impl Fn(usize) -> f32 {
    |_index| 0.0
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

fn bf16_tensor(device: &CpuDevice, shape: Vec<usize>, values: &[f32]) -> Tensor {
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

fn read_f32(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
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
        DType::F32 => read_f32(device, tensor),
        _ => {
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
    }
}

fn round_bf16(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| Bf16::from_f32(*value).to_f32())
        .collect()
}

fn flag_values(valid: &[bool]) -> Vec<f32> {
    valid
        .iter()
        .map(|is_valid| if *is_valid { 1.0 } else { 0.0 })
        .collect()
}

fn execute(dispatcher: &TensorDispatcher, op: TensorOp<'_>) -> Tensor {
    match dispatcher.execute(&ExecutionRequest::new(op)) {
        Ok(tensor) => tensor,
        Err(error) => panic!("stage failed to dispatch: {error}"),
    }
}

#[test]
fn gdn_stage_ladder_and_activations_run_through_the_dispatcher_within_pinned_bounds() {
    let backend = CpuReferenceBackend::new();
    let device = backend.device().clone();
    let dispatcher = TensorDispatcher::new(vec![Box::new(backend)]);

    let mut stages: Vec<StageReport> = Vec::new();

    // -- Stage 1: GDN gate derivation -------------------------------------
    // Inputs exactly as pinned by `tools/m11/gen_cpu_reference.py` (the BF16
    // gate streams widened to FP32, the way the upstream path feeds the
    // stage), executed with the explicit BF16 activation rounding.
    {
        let gate_a = round_bf16(&[0.2, -0.4, 0.7, 0.1, -0.3, 0.6]);
        let gate_b = round_bf16(&[0.3, -0.8, 0.5, 0.2, -0.1, 0.9]);
        let a_log = [0.1f32, -0.2];
        let dt_bias = [1.0f32, 0.8];
        let output = execute(
            &dispatcher,
            TensorOp::GdnGates {
                a: &f32(&device, vec![3, 2], &gate_a),
                b: &f32(&device, vec![3, 2], &gate_b),
                a_log: &f32(&device, vec![2], &a_log),
                dt_bias: &f32(&device, vec![2], &dt_bias),
                output_dtype: GdnOutputDType::BF16,
            },
        );
        let packed = read_f32(&device, &output);
        let mut decay = Vec::with_capacity(6);
        let mut beta = Vec::with_capacity(6);
        for row in packed.chunks_exact(4) {
            decay.extend_from_slice(&row[..2]);
            beta.extend_from_slice(&row[2..]);
        }
        stages.push(StageReport::new(
            "gdn_gates.decay",
            &decay,
            fixtures::GATE_DECAY,
            &absolute_bound(1e-6),
        ));
        stages.push(StageReport::new(
            "gdn_gates.beta",
            &beta,
            fixtures::GATE_BETA,
            &bf16_relative_bound(fixtures::GATE_BETA),
        ));
    }

    // -- Stage 2: causal depthwise conv + SiLU -----------------------------
    {
        let raw = round_bf16(&[0.2, -0.4, 0.0, 0.0, 0.7, 0.1, -0.3, 0.6]);
        let history = round_bf16(&[0.1, -0.2, 0.3, -0.4, 0.2, 0.05]);
        let weights = round_bf16(&[0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3]);
        let valid = [true, false, true, true];
        let output = execute(
            &dispatcher,
            TensorOp::CausalConvSilu {
                input: &f32(&device, vec![4, 2], &raw),
                history: &f32(&device, vec![2, 3], &history),
                weights: &f32(&device, vec![2, 4], &weights),
                kernel_width: 4,
                valid: &f32(&device, vec![4], &flag_values(&valid)),
                output_dtype: GdnOutputDType::BF16,
            },
        );
        let packed = read_f32(&device, &output);
        let (activation, next_history) = packed.split_at(4 * 2);
        stages.push(StageReport::new(
            "causal_conv_silu.activation",
            activation,
            fixtures::CAUSAL_OUTPUT,
            &bf16_relative_bound(fixtures::CAUSAL_OUTPUT),
        ));
        stages.push(StageReport::new(
            "causal_conv_silu.next_state",
            next_history,
            fixtures::CAUSAL_STATE_OUT,
            &bf16_relative_bound(fixtures::CAUSAL_STATE_OUT),
        ));
    }

    // -- Stage 3: bidirectional block-preview convolution -------------------
    {
        let raw = round_bf16(&[0.2, -0.4, 0.7, 0.1, -0.3, 0.6]);
        let history = round_bf16(&[0.1, -0.2, 0.3, -0.4, 0.2, 0.05]);
        let weights = round_bf16(&[0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3]);
        let right = round_bf16(&[0.15, -0.25, 0.35, -0.1, 0.2, 0.3]);
        let valid = [true, true, false];
        let output = execute(
            &dispatcher,
            TensorOp::BlockConvSilu {
                input: &f32(&device, vec![3, 2], &raw),
                clean_history: &f32(&device, vec![2, 3], &history),
                causal_weights: &f32(&device, vec![2, 4], &weights),
                right_weights: &f32(&device, vec![2, 3], &right),
                kernel_width: 4,
                valid: &f32(&device, vec![3], &flag_values(&valid)),
                output_dtype: GdnOutputDType::BF16,
            },
        );
        let activation = read_f32(&device, &output);
        stages.push(StageReport::new(
            "block_conv_silu.activation",
            &activation,
            fixtures::BLOCK_OUTPUT,
            &bf16_relative_bound(fixtures::BLOCK_OUTPUT),
        ));
    }

    // -- Stage 4: recurrent delta-rule commit -------------------------------
    // The clean prefix state, shared with the read-only preview stage below.
    let state = [0.1f32, -0.2, 0.3, 0.05, -0.15, 0.25, 0.2, -0.1];
    {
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
        let beta = round_bf16(&[0.6, 0.4, 0.7, 0.5, 0.3, 0.8]);
        let valid = [true, false, true];
        let output = execute(
            &dispatcher,
            TensorOp::RecurrentCommit {
                dims,
                q: &f32(&device, vec![3, 1, 2], &q),
                k: &f32(&device, vec![3, 1, 2], &k),
                v: &f32(&device, vec![3, 2, 2], &v),
                g: &f32(&device, vec![3, 2], &g),
                beta: &f32(&device, vec![3, 2], &beta),
                valid: &f32(&device, vec![3], &flag_values(&valid)),
                output_dtype: GdnOutputDType::BF16,
                state: &f32(&device, vec![2, 2, 2], &state),
            },
        );
        let packed = read_f32(&device, &output);
        let (activation, next_state) = packed.split_at(3 * 2 * 2);
        stages.push(StageReport::new(
            "recurrent_commit.activation",
            activation,
            fixtures::REC_OUTPUT,
            &bf16_relative_bound(fixtures::REC_OUTPUT),
        ));
        stages.push(StageReport::new(
            "recurrent_commit.state",
            next_state,
            fixtures::REC_STATE_OUT,
            &absolute_bound(2e-6),
        ));
    }

    // -- Stage 5: read-only bidirectional block preview ---------------------
    {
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
        let valid = [true, false, true];
        let output = execute(
            &dispatcher,
            TensorOp::BlockPreview {
                dims,
                q: &f32(&device, vec![3, 1, 2], &q),
                k: &f32(&device, vec![3, 1, 2], &k),
                v: &f32(&device, vec![3, 2, 2], &v),
                g: &f32(&device, vec![3, 2], &g),
                valid: &f32(&device, vec![3], &flag_values(&valid)),
                clean_state: &f32(&device, vec![2, 2, 2], &state),
                scale: 1.0 / 2.0f32.sqrt(),
                output_dtype: GdnOutputDType::BF16,
                logit_scale: &f32(&device, vec![2], &[10.0, 9.0]),
                history_bias: &f32(&device, vec![2], &[5.0, 4.5]),
                history_c: &f32(&device, vec![2], &[1.0, 0.75]),
            },
        );
        let activation = read_f32(&device, &output);
        stages.push(StageReport::new(
            "block_preview.activation",
            &activation,
            fixtures::PREVIEW_OUTPUT,
            &bf16_relative_bound(fixtures::PREVIEW_OUTPUT),
        ));
    }

    // -- Stage 6: GDN RMSNorm with SiLU output gate --------------------------
    {
        let input = bf16_tensor(
            &device,
            vec![2, 4],
            &[0.2, -0.7, 1.1, 0.3, -0.4, 0.6, 0.1, -0.9],
        );
        let scale = bf16_tensor(&device, vec![4], &[0.5, 1.0, 1.5, 0.25]);
        let gate = bf16_tensor(
            &device,
            vec![2, 4],
            &[-0.2, 0.4, 0.8, -1.0, 0.3, -0.5, 0.1, 0.7],
        );
        let output = execute(
            &dispatcher,
            TensorOp::RmsNormSiluGate {
                input: &input,
                scale: &scale,
                gate: &gate,
                epsilon: 1e-6,
            },
        );
        let activation = read_values(&device, &output);
        stages.push(StageReport::new(
            "rms_norm_silu_gate.activation",
            &activation,
            fixtures::NORM_GATE_OUT,
            &bf16_relative_bound(fixtures::NORM_GATE_OUT),
        ));
    }

    // -- Stage 7: SwiGLU intermediate `silu(gate) * up` ----------------------
    // No committed upstream golden for this stage; the bound is exact-bit
    // against the pinned formula transcription.
    {
        let gate_values = [-0.2f32, 0.4, 0.0, 30.0, -60.0, -0.5, 0.1, 0.7];
        let up_values = [1.3f32, -0.9, 0.0, 0.25, -2.5, 0.5, -0.75, 4.0];
        let gate = bf16_tensor(&device, vec![2, 4], &gate_values);
        let up = bf16_tensor(&device, vec![2, 4], &up_values);
        let output = execute(
            &dispatcher,
            TensorOp::SiluMulUp {
                gate: &gate,
                up: &up,
            },
        );
        let activation = read_values(&device, &output);
        let expected: Vec<f32> = gate_values
            .iter()
            .zip(up_values.iter())
            .map(|(g, u)| {
                let gate_wide = Bf16::from_f32(*g).to_f32();
                let up_wide = Bf16::from_f32(*u).to_f32();
                let silu = if gate_wide == f32::NEG_INFINITY {
                    -0.0
                } else if gate_wide == f32::INFINITY || gate_wide.is_nan() {
                    gate_wide
                } else {
                    gate_wide / (1.0 + (-gate_wide).exp())
                };
                Bf16::from_f32(silu * up_wide).to_f32()
            })
            .collect();
        stages.push(StageReport::new(
            "silu_mul_up.activation",
            &activation,
            &expected,
            &zero_bound(),
        ));
    }

    // -- Stage 8: Clover natural routing -------------------------------------
    // One batch of four FP32 logit rows: a normal row, an all-equal tie row,
    // a row whose winner is masked out by the block coreset, and an invalid
    // token (never masked). The expectation transcribes the pinned upstream
    // rule: softmax mass feeds the coreset; selection is canonical stable
    // descending order over the masked score row; weights are a single
    // division of the shifted exponentials by the selected sum, with masked
    // experts exactly 0.0. Bit-identity against `route_batched` is proven in
    // the model crate.
    {
        let logits = vec![
            0.5, 1.5, -0.25, 2.0, // normal row
            1.0, 1.0, 1.0, 1.0, // exact tie across the row
            0.1, 0.2, 3.0, 0.05, // expert 2 dominates, gets coreset-masked
            -1.0, 0.5, 0.25, 0.75, // invalid token row
        ];
        let valid = [true, true, true, false];
        let top_k = 2;
        let top_p = 0.6f32;
        let logits_tensor = f32(&device, vec![4, 4], &logits);
        let valid_tensor = f32(&device, vec![4], &flag_values(&valid));
        let output = execute(
            &dispatcher,
            TensorOp::RouterTopKClover {
                logits: &logits_tensor,
                valid: &valid_tensor,
                batch_size: 1,
                tokens_per_batch: 4,
                top_k,
                coreset_enabled: true,
                coreset_top_p: top_p,
                preview: true,
            },
        );
        let routed = read_f32(&device, &output);

        // Independent transcription of the upstream expectation.
        let mut expected = vec![0.0f32; 4 * 2 * top_k];
        {
            // Per-token softmax probabilities (max-shifted, FP32).
            let probabilities: Vec<Vec<f32>> = (0..4)
                .map(|token| {
                    let row = &logits[token * 4..token * 4 + 4];
                    let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut values: Vec<f32> =
                        row.iter().map(|value| (*value - maximum).exp()).collect();
                    let sum: f32 = values.iter().sum();
                    for value in &mut values {
                        *value /= sum;
                    }
                    values
                })
                .collect();
            // Block coreset: top-k probability mass over valid tokens,
            // normalized, cumulative selection while below top_p.
            let mut totals = [0.0f32; 4];
            for token in 0..4 {
                if !valid[token] {
                    continue;
                }
                let row = &logits[token * 4..token * 4 + 4];
                let mut ids: Vec<usize> = (0..4).collect();
                ids.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
                for &expert in ids.iter().take(top_k) {
                    totals[expert] += probabilities[token][expert];
                }
            }
            let mass: f32 = totals.iter().sum();
            assert!(mass.is_finite() && mass > 0.0);
            let mut normalized = totals;
            for value in &mut normalized {
                *value /= mass;
            }
            let mut order: Vec<usize> = (0..4).collect();
            order.sort_by(|a, b| normalized[*b].total_cmp(&normalized[*a]).then(a.cmp(b)));
            let mut coreset: Vec<usize> = Vec::new();
            let mut cumulative = 0.0f32;
            for expert in order {
                if cumulative < top_p || coreset.is_empty() {
                    coreset.push(expert);
                    cumulative += normalized[expert];
                } else {
                    break;
                }
            }
            for token in 0..4 {
                let row = &logits[token * 4..token * 4 + 4];
                let mut scores: Vec<f32> = row.to_vec();
                if valid[token] {
                    for (expert, score) in scores.iter_mut().enumerate() {
                        if !coreset.contains(&expert) {
                            *score = f32::NEG_INFINITY;
                        }
                    }
                }
                let mut ids: Vec<usize> = (0..4).collect();
                ids.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
                ids.truncate(top_k);
                let maximum = ids
                    .iter()
                    .map(|&expert| scores[expert])
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut numerators = Vec::with_capacity(top_k);
                let mut denominator = 0.0f32;
                for &expert in &ids {
                    let value = if scores[expert] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (scores[expert] - maximum).exp()
                    };
                    numerators.push(value);
                    denominator += value;
                }
                for slot in 0..top_k {
                    expected[token * 2 * top_k + slot] = numerators[slot] / denominator;
                    expected[token * 2 * top_k + top_k + slot] = ids[slot] as f32;
                }
            }
        }
        stages.push(StageReport::new(
            "router_top_k_clover.route",
            &routed,
            &expected,
            &zero_bound(),
        ));
        // Semantic pins on top of the bound: with this mass distribution the
        // coreset keeps experts {1, 2}; the all-equal tie row must rank the
        // equally-scored allowed experts by ascending expert id.
        let row1_ids = &routed[2 * top_k + top_k..4 * top_k];
        assert_eq!(
            (row1_ids[0], row1_ids[1]),
            (1.0, 2.0),
            "an exact tie selects by ascending expert id"
        );

        // Coreset-masked row: a tight top_p keeps only the highest-mass
        // expert {2}. The winner of row 0 (expert 3, score 2.0) is then
        // masked out and the token falls back to the single allowed expert
        // with weight exactly 1.0, the masked slot routing exactly 0.0.
        let tight_output = execute(
            &dispatcher,
            TensorOp::RouterTopKClover {
                logits: &logits_tensor,
                valid: &valid_tensor,
                batch_size: 1,
                tokens_per_batch: 4,
                top_k,
                coreset_enabled: true,
                coreset_top_p: 0.323,
                preview: true,
            },
        );
        let tight = read_f32(&device, &tight_output);
        let row0_weights = &tight[..top_k];
        let row0_ids = &tight[top_k..2 * top_k];
        assert_eq!(
            row0_ids[0], 2.0,
            "the tight coreset masks the row winner (expert 3) and forces the fallback"
        );
        assert_eq!(row0_weights[0], 1.0);
        assert_eq!(
            row0_weights[1], 0.0,
            "a coreset-masked expert routes exactly 0.0"
        );
        // The invalid token row is never masked: its top expert (3) is still
        // selected despite being outside the coreset.
        let row3_ids = &tight[3 * 2 * top_k + top_k..4 * 2 * top_k];
        assert_eq!(
            row3_ids[0], 3.0,
            "invalid tokens are not masked by the coreset"
        );
    }

    // -- Report ---------------------------------------------------------------
    println!("M11.5 WP0 dispatch differential (through TensorDispatcher::execute)");
    println!(
        "{:<32} {:>12} {:>12} {:>12} {:>8} {:>16}",
        "stage", "max abs", "max rel", "rel RMS", "out-of-b", "first divergent"
    );
    let mut any_out_of_bounds = false;
    let mut first_divergent_stage: Option<&str> = None;
    for stage in &stages {
        println!(
            "{:<32} {:>12.3e} {:>12.3e} {:>12.3e} {:>8} {:>16}",
            stage.name,
            stage.max_abs,
            stage.max_rel,
            stage.rel_rms,
            stage.out_of_bounds,
            stage
                .first_divergent
                .map_or("none".to_owned(), |index| index.to_string()),
        );
        if stage.out_of_bounds > 0 {
            any_out_of_bounds = true;
            if first_divergent_stage.is_none() {
                first_divergent_stage = Some(stage.name);
            }
        }
    }
    println!(
        "first divergent stage: {}",
        first_divergent_stage.unwrap_or("none")
    );
    assert!(
        !any_out_of_bounds,
        "at least one stage exceeded its pinned bound; first divergent stage: {}",
        first_divergent_stage.unwrap_or("none")
    );
}
