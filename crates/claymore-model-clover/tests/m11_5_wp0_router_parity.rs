//! M11.5 WP0: the dispatch-registered Clover router CPU reference
//! (`claymore_tensor::router_top_k_clover`, kind `router_top_k_clover`) must
//! be bit-identical to the production natural routing in
//! `claymore_model_clover::moe.rs`.
//!
//! The dependency direction (`moe.rs` consumes `stable_descending_order` and
//! `Bf16` from `claymore-tensor`) prevents the registered reference from
//! calling `route_batched`, so this test is the pinned equivalence proof:
//! for every configuration — commit and preview, coreset on and off,
//! multi-batch boundaries, exact tie rows, coreset-masked rows, invalid
//! tokens and zero-mass blocks — the dispatched `[tokens, 2 * top_k]` tensor
//! must equal `route_batched`'s per-token `expert_ids` and FP32 `weights`
//! bit for bit.
//!
//! The second test proves the same for the SwiGLU intermediate: the
//! dispatch-registered `silu_mul_up` emits exactly the per-element formula
//! `execute_moe_cpu` applies to every routed and shared expert
//! (`Bf16::from_f32(silu(gate_f32) * up_f32)`).

use claymore_core::MemoryTier;
use claymore_device::{CpuDevice, DType, Device};
use claymore_model_clover::moe::CloverMoeRouter;
use claymore_tensor::{
    Bf16, CpuReferenceBackend, ExecutionRequest, Tensor, TensorDispatcher, TensorOp,
};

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

fn read_f32(device: &CpuDevice, tensor: &Tensor) -> Vec<f32> {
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

fn flag_values(valid: &[bool]) -> Vec<f32> {
    valid
        .iter()
        .map(|is_valid| if *is_valid { 1.0 } else { 0.0 })
        .collect()
}

/// One configuration of the parity proof.
struct Configuration {
    name: &'static str,
    /// Flattened logits [batch_size * tokens_per_batch, experts].
    logits: Vec<f32>,
    valid: Vec<bool>,
    batch_size: usize,
    tokens_per_batch: usize,
    top_k: usize,
    coreset_enabled: bool,
    coreset_top_p: f32,
    preview: bool,
}

fn assert_route_parity(fixture: &Fixture, case: &Configuration) {
    let experts = case.logits.len() / (case.batch_size * case.tokens_per_batch);
    let token_count = case.batch_size * case.tokens_per_batch;
    let router = CloverMoeRouter {
        num_experts: experts,
        experts_per_token: case.top_k,
        coreset_enabled: case.coreset_enabled,
        coreset_top_p: case.coreset_top_p,
    };
    let plan = router
        .route_batched(
            &case.logits,
            case.batch_size,
            case.tokens_per_batch,
            &case.valid,
            case.preview,
        )
        .unwrap_or_else(|error| panic!("{}: reference routing failed: {error}", case.name));

    let logits = f32(&fixture.device, vec![token_count, experts], &case.logits);
    let valid = f32(
        &fixture.device,
        vec![token_count],
        &flag_values(&case.valid),
    );
    let output = fixture
        .dispatcher
        .execute(&ExecutionRequest::new(TensorOp::RouterTopKClover {
            logits: &logits,
            valid: &valid,
            batch_size: case.batch_size,
            tokens_per_batch: case.tokens_per_batch,
            top_k: case.top_k,
            coreset_enabled: case.coreset_enabled,
            coreset_top_p: case.coreset_top_p,
            preview: case.preview,
        }))
        .unwrap_or_else(|error| panic!("{}: dispatched routing failed: {error}", case.name));
    assert_eq!(output.layout().shape(), [token_count, 2 * case.top_k]);
    let routed = read_f32(&fixture.device, &output);

    for (token, route) in plan.routes.iter().enumerate() {
        for slot in 0..case.top_k {
            let weight_index = token * 2 * case.top_k + slot;
            let id_index = weight_index + case.top_k;
            let dispatched_weight = routed[weight_index];
            let reference_weight = route.weights[slot];
            assert_eq!(
                dispatched_weight.to_bits(),
                reference_weight.to_bits(),
                "{}: token {token} slot {slot} route weight",
                case.name
            );
            let dispatched_id = routed[id_index];
            assert_eq!(
                dispatched_id as usize, route.expert_ids[slot],
                "{}: token {token} slot {slot} expert id",
                case.name
            );
            // The F32 encoding is exact for the expert count in use.
            assert_eq!(dispatched_id, route.expert_ids[slot] as f32);
        }
    }
}

#[test]
fn dispatched_clover_router_is_bit_identical_to_route_batched() {
    let fixture = fixture();
    // Six experts, four tokens per configuration unless stated otherwise.
    // The rows deliberately include: a normal distribution, an exact tie
    // across the whole row, a row whose winner is expected to be outside a
    // preview coreset, a strongly skewed row, and configurations where an
    // entire batch is invalid (zero-mass coreset).
    let rows: [Vec<f32>; 4] = [
        vec![0.5, 1.5, -0.25, 2.0, 0.125, -1.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.1, 0.2, 3.0, 0.05, -0.5, 0.3],
        vec![-4.0, 4.0, -0.75, 0.0, 2.5, 2.5],
    ];
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();

    let cases = [
        // Commit mode, no coreset: pure stable-descending top-k with the
        // single renormalizing division; includes the tie rows.
        Configuration {
            name: "commit no-coreset top-2",
            logits: flat.clone(),
            valid: vec![true, true, true, true],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 2,
            coreset_enabled: false,
            coreset_top_p: 0.9,
            preview: false,
        },
        // Preview with the block coreset enabled at the shipped top_p.
        Configuration {
            name: "preview coreset top-2",
            logits: flat.clone(),
            valid: vec![true, true, true, true],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 2,
            coreset_enabled: true,
            coreset_top_p: 0.8,
            preview: true,
        },
        // Tight coreset: masks winners of specific rows.
        Configuration {
            name: "preview coreset top-3 tight",
            logits: flat.clone(),
            valid: vec![true, true, true, true],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 3,
            coreset_enabled: true,
            coreset_top_p: 0.3,
            preview: true,
        },
        // Invalid token rows: never masked; coreset mass ignores them.
        Configuration {
            name: "preview coreset with invalid tokens",
            logits: flat.clone(),
            valid: vec![true, false, true, false],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 2,
            coreset_enabled: true,
            coreset_top_p: 0.6,
            preview: true,
        },
        // All tokens invalid: the zero-mass coreset path (empty selection,
        // routing proceeds unmasked like the pinned reference).
        Configuration {
            name: "preview coreset all-invalid",
            logits: flat.clone(),
            valid: vec![false, false, false, false],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 2,
            coreset_enabled: true,
            coreset_top_p: 0.5,
            preview: true,
        },
        // Multi-batch: the coreset boundary is per sequence; the two batches
        // have opposite dominant experts.
        Configuration {
            name: "preview coreset two batches",
            logits: vec![
                2.0, 0.1, 0.2, 0.3, 0.4, 0.5, // batch 0: expert 0 dominant
                0.1, 2.0, 0.2, 0.3, 0.4, 0.5, // batch 1: expert 1 dominant
                0.1, 0.2, 2.0, 0.3, 0.4, 0.5, // batch 2: expert 2 dominant
            ],
            valid: vec![true, true, true],
            batch_size: 3,
            tokens_per_batch: 1,
            top_k: 1,
            coreset_enabled: true,
            coreset_top_p: 0.5,
            preview: true,
        },
        // top-k == experts: full row selected, still one division.
        Configuration {
            name: "commit full top-k",
            logits: flat.clone(),
            valid: vec![true, true, true, true],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 6,
            coreset_enabled: false,
            coreset_top_p: 1.0,
            preview: false,
        },
        // Coreset enabled but commit mode: the coreset must stay inactive.
        Configuration {
            name: "commit with coreset flag",
            logits: flat.clone(),
            valid: vec![true, true, true, true],
            batch_size: 1,
            tokens_per_batch: 4,
            top_k: 2,
            coreset_enabled: true,
            coreset_top_p: 0.4,
            preview: false,
        },
    ];
    for case in &cases {
        assert_route_parity(&fixture, case);
    }
}

/// Independent pin of the upstream routing rule itself (architect decision on
/// #52): the route weights gather the **full-row** softmax probabilities of
/// the selected experts and renormalize once by the selected sum clamped at
/// `1e-12`.
///
/// The row below is discriminating: re-deriving a shifted-exponential
/// softmax over the selected scores only is algebraically identical but
/// rounds one ULP differently on this row (measured 1 ULP on the pinned
/// fixture), so the test fails against the pre-#60 formula and passes only
/// with the upstream gather/clamp sequence.
#[test]
fn dispatched_clover_router_follows_the_upstream_gather_and_clamp_rule() {
    let fixture = fixture();
    let device = &fixture.device;
    // Shortest round-trip decimal literals: each one denotes exactly the same
    // FP32 value as the upstream capture, with no excess precision.
    let logits = [
        -3.1579297f32,
        -5.3887796,
        0.19672425,
        -1.7591171,
        -0.69842434,
        0.13672584,
        2.0217543,
        -1.7505734,
        1.5926136,
    ];
    let experts = logits.len();
    let top_k = 5;

    // Full-row softmax, transcribed independently of the implementation.
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities: Vec<f32> = logits
        .iter()
        .map(|value| (*value - maximum).exp())
        .collect();
    let sum: f32 = probabilities.iter().sum();
    for value in &mut probabilities {
        *value /= sum;
    }

    // Canonical order: descending score, ties by ascending expert id.
    let mut ids: Vec<usize> = (0..experts).collect();
    ids.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    ids.truncate(top_k);

    let mut selected = Vec::with_capacity(top_k);
    let mut denominator = 0.0f32;
    for &expert in &ids {
        selected.push(probabilities[expert]);
        denominator += probabilities[expert];
    }
    let denominator = denominator.max(1e-12);

    let logits_tensor = f32(device, vec![1, experts], &logits);
    let valid_tensor = f32(device, vec![1], &[1.0]);
    let output = fixture
        .dispatcher
        .execute(&ExecutionRequest::new(TensorOp::RouterTopKClover {
            logits: &logits_tensor,
            valid: &valid_tensor,
            batch_size: 1,
            tokens_per_batch: 1,
            top_k,
            coreset_enabled: false,
            coreset_top_p: 1.0,
            preview: false,
        }))
        .expect("dispatched routing");
    let routed = read_f32(device, &output);

    for (slot, &expert) in ids.iter().enumerate() {
        assert_eq!(
            routed[top_k + slot],
            expert as f32,
            "slot {slot}: expert id"
        );
        assert_eq!(
            routed[slot].to_bits(),
            (selected[slot] / denominator).to_bits(),
            "slot {slot}: route weight must follow the upstream gather/clamp rule"
        );
    }
}

#[test]
fn dispatched_silu_mul_up_is_bit_identical_to_the_moe_intermediate_formula() {
    // `execute_moe_cpu` computes every SwiGLU intermediate element as
    // `Bf16::from_f32(silu_scalar(gate.to_f32()) * up.to_f32())` where
    // `gate`/`up` are the BF16-rounded projections. The dispatched BF16
    // `silu_mul_up` on exactly those widened values must emit the identical
    // BF16 bit patterns, elementwise, including the SiLU limits (-60 is
    // already past exp overflow into the -0.0 limit, 30 into the identity
    // region) and exact zeros.
    let fixture = fixture();
    let device = &fixture.device;
    let gates = [-0.2f32, 0.4, 0.0, 30.0, -60.0, -0.5, 0.1, 0.7, 12.5, -3.25];
    let ups = [1.3f32, -0.9, 0.0, 0.25, -2.5, 0.5, -0.75, 4.0, -1.5, 0.125];
    let gate = bf16(device, vec![2, 5], &gates);
    let up = bf16(device, vec![2, 5], &ups);
    let output = fixture
        .dispatcher
        .execute(&ExecutionRequest::new(TensorOp::SiluMulUp {
            gate: &gate,
            up: &up,
        }))
        .unwrap();
    assert_eq!(output.layout().dtype(), DType::BF16);
    let bytes = device
        .read(
            output.storage(),
            output.offset_bytes(),
            output.layout().span_bytes(),
        )
        .unwrap();
    let dispatched: Vec<Bf16> = bytes
        .chunks_exact(2)
        .map(|chunk| Bf16::from_ne_bytes(chunk.try_into().unwrap()))
        .collect();
    assert_eq!(dispatched.len(), gates.len());
    for (index, (gate_value, up_value)) in gates.iter().zip(ups.iter()).enumerate() {
        let gate_bf16 = Bf16::from_f32(*gate_value);
        let up_bf16 = Bf16::from_f32(*up_value);
        let silu = if gate_bf16.to_f32() == f32::NEG_INFINITY {
            -0.0
        } else if gate_bf16.to_f32() == f32::INFINITY || gate_bf16.to_f32().is_nan() {
            gate_bf16.to_f32()
        } else {
            gate_bf16.to_f32() / (1.0 + (-gate_bf16.to_f32()).exp())
        };
        let expected = Bf16::from_f32(silu * up_bf16.to_f32());
        assert_eq!(
            dispatched[index].to_bits(),
            expected.to_bits(),
            "silu_mul_up element {index} against the execute_moe_cpu formula"
        );
    }
}
