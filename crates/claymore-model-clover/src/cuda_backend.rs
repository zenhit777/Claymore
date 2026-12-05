//! Integrated CUDA execution backend for the Clover graph.
//!
//! This adapter is feature-gated by `cuda-driver`. Every mathematical
//! operator is dispatched through `claymore-memory`'s
//! `CudaTensorBackend`/`TensorDispatcher`; no raw kernel pointer, private CUDA
//! allocation, or unmanaged event is used here.
//!
//! Residency and transfer rules:
//!
//! * dense checkpoint matrices are read through
//!   `CloverCheckpointInventory::read_bf16_range` in at most 8 MiB chunks;
//! * a dense projection materializes only one bounded row tile of its matrix
//!   at a time, so neither the complete checkpoint nor the vocabulary matrix
//!   is ever resident;
//! * routed and shared expert projections are different: their BF16 payloads
//!   are streamed in bounded chunks directly into pinned expert allocations
//!   owned by the shared CUDA memory manager, then reused by subsequent MoE
//!   invocations while resident;
//! * expert admission observes both general VRAM and expert-cache budgets. The
//!   backend applies deterministic LRU eviction by dropping its tensor owners;
//!   live owners remain pinned against policy eviction;
//! * the host is used for input/output/state injection, for mask/table and
//!   interleaved-projection composition that has no tensor-operation contract,
//!   and for the MoE accumulator. The accumulator is deliberately a host
//!   transfer because the pinned contract requires a per-pair BF16 rounding
//!   of the route-weighted down projection before FP32 accumulation;
//! * clean GDN and KV state is injected/inspected on the host and uploaded
//!   through the shared CUDA memory owner for each operation;
//!
//! The VRAM budget is the admission budget supplied in
//! [`CloverCudaBackendOptions`]. Temporary activation tensors are dropped at
//! the end of each operation; resident expert weights remain cached until LRU
//! pressure or session reset releases their shared-manager allocations.

use std::collections::BTreeMap;

use claymore_checkpoint::safetensors::MAX_CHUNK_BYTES;
use claymore_memory::{
    CudaMemoryError, CudaTensorBackend, CudaTensorMemory, EvictionPolicy, MemoryBudgets,
    MemoryError,
};
use claymore_tensor::{
    full_attention_mask, rope_tables_partial, Bf16, ExecutionRequest, GdnDimensions,
    GdnOutputDType, Tensor, TensorDispatcher, TensorOp, CLOVER_MAX_ATTENTION_KEYS,
};

use crate::cpu_backend::{CloverAttentionDtype, EMBED_TENSOR, FINAL_NORM_TENSOR, LM_HEAD_TENSOR};
use crate::{
    CloverActivation, CloverCheckpointInventory, CloverConfig, CloverGraphBackend, CloverNormKind,
    CloverRoutingPlan, LayerType,
};

/// Maximum number of BF16 elements read from the checkpoint in one call.
const CHECKPOINT_CHUNK_ELEMENTS: usize = MAX_CHUNK_BYTES / 2;

/// Maximum number of rows of one dense matrix resident in VRAM at once.
const MATRIX_TILE_ROWS: usize = 1024;

/// Reject attention contexts unsupported by the current single-launch CUDA
/// kernel before projections or the quadratic host-side mask are allocated.
fn checked_attention_key_count(prefix_tokens: usize, query_tokens: usize) -> Result<usize, String> {
    let key_tokens = prefix_tokens
        .checked_add(query_tokens)
        .ok_or_else(|| "attention key count overflow".to_owned())?;
    if key_tokens > CLOVER_MAX_ATTENTION_KEYS {
        return Err(format!(
            "attention key count {key_tokens} exceeds CUDA kernel maximum {CLOVER_MAX_ATTENTION_KEYS}"
        ));
    }
    Ok(key_tokens)
}

/// Select a positive row tile whose BF16 weights fit in one bounded
/// checkpoint read. Returning an error is preferable to a zero-row tile,
/// which would otherwise leave the caller's projection loop non-terminating.
fn projection_tile_rows(remaining_rows: usize, in_cols: usize) -> Result<usize, String> {
    if remaining_rows == 0 {
        return Ok(0);
    }
    if in_cols == 0 {
        return Err("projection input width must be non-zero".to_owned());
    }
    let rows_per_chunk = CHECKPOINT_CHUNK_ELEMENTS / in_cols;
    if rows_per_chunk == 0 {
        return Err("one projection row exceeds the checkpoint chunk budget".to_owned());
    }
    Ok(MATRIX_TILE_ROWS.min(remaining_rows).min(rows_per_chunk))
}

/// Select a positive row tile for the BF16 Linear projection path. Keep this
/// guard shared with the FP32 offset-projection path so oversized rows fail
/// instead of producing a zero-row tile and a non-terminating loop.
fn linear_projection_tile_rows(remaining_rows: usize, in_features: usize) -> Result<usize, String> {
    projection_tile_rows(remaining_rows, in_features)
}

/// Calculate a dense projection output length without allowing dimension
/// multiplication to wrap before the host output buffer is allocated.
fn checked_projection_output_len(tokens: usize, out_features: usize) -> Result<usize, String> {
    tokens
        .checked_mul(out_features)
        .ok_or_else(|| "dense projection output size overflow".to_owned())
}

/// Calculate every GDN state buffer width with checked arithmetic before
/// creating a CUDA context or allocating host state.
fn checked_gdn_state_geometry(
    key_heads: usize,
    key_dim: usize,
    value_heads: usize,
    value_dim: usize,
    kernel_width: usize,
) -> Result<(usize, usize, usize, usize, usize), String> {
    if kernel_width < 2 {
        return Err("GDN convolution kernel width must be at least two".to_owned());
    }
    let key_width = key_heads
        .checked_mul(key_dim)
        .ok_or("GDN key geometry overflow")?;
    let value_width = value_heads
        .checked_mul(value_dim)
        .ok_or("GDN value geometry overflow")?;
    let channels = key_width
        .checked_mul(2)
        .and_then(|width| width.checked_add(value_width))
        .ok_or("GDN channel geometry overflow")?;
    let conv_history_width = channels
        .checked_mul(kernel_width - 1)
        .ok_or("GDN convolution history geometry overflow")?;
    let ssm_state_width = value_heads
        .checked_mul(value_dim)
        .and_then(|width| width.checked_mul(key_dim))
        .ok_or("GDN recurrent state geometry overflow")?;
    Ok((
        key_width,
        value_width,
        channels,
        conv_history_width,
        ssm_state_width,
    ))
}

/// Convert an expert matrix index into a checked BF16 element offset.
fn checked_expert_weight_offset(
    expert: usize,
    rows_per_expert: usize,
    in_features: usize,
) -> Result<u64, String> {
    let offset = expert
        .checked_mul(rows_per_expert)
        .and_then(|rows| rows.checked_mul(in_features))
        .ok_or("expert checkpoint offset overflow")?;
    u64::try_from(offset).map_err(|_| "expert checkpoint offset exceeds u64".to_owned())
}

/// Validate routing metadata before it is used to gather input rows or
/// compute checkpoint offsets. The graph normally supplies a router-produced
/// plan, but the backend trait is public and must not trust arbitrary plans.
fn validate_routing_plan(
    routing: &CloverRoutingPlan,
    tokens: usize,
    num_experts: usize,
    max_routes_per_token: usize,
) -> Result<(), String> {
    if routing.routes.len() != tokens
        || num_experts == 0
        || max_routes_per_token == 0
        || max_routes_per_token > num_experts
    {
        return Err("MoE routing plan dimensions do not match the backend".to_owned());
    }
    let mut expected_dispatch = BTreeMap::<usize, Vec<(usize, usize)>>::new();
    for (token, route) in routing.routes.iter().enumerate() {
        if route.expert_ids.len() != route.weights.len()
            || route.expert_ids.len() > max_routes_per_token
        {
            return Err(format!(
                "MoE route {token} has inconsistent expert/weight counts"
            ));
        }
        let mut seen = BTreeMap::new();
        for (slot, (&expert, &weight)) in route.expert_ids.iter().zip(&route.weights).enumerate() {
            if expert >= num_experts {
                return Err(format!(
                    "MoE route {token} references invalid expert {expert}"
                ));
            }
            if seen.insert(expert, ()).is_some() {
                return Err(format!(
                    "MoE route {token} contains duplicate expert {expert}"
                ));
            }
            if !weight.is_finite() || weight < 0.0 {
                return Err(format!("MoE route {token} contains invalid route weight"));
            }
            expected_dispatch
                .entry(expert)
                .or_default()
                .push((token, slot));
        }
    }
    if routing.dispatch != expected_dispatch {
        return Err("MoE dispatch index does not match per-token routes".to_owned());
    }
    Ok(())
}

/// Options for the CUDA Clover backend.
#[derive(Debug, Clone)]
pub struct CloverCudaBackendOptions {
    /// Admission budgets used by the shared CUDA memory manager.
    pub budgets: MemoryBudgets,
    /// Eviction policy used by the shared CUDA memory manager.
    pub eviction: EvictionPolicy,
    /// CUDA device ordinal.
    pub device_ordinal: u32,
    /// Attention dtype contract. `F32` is the runtime default.
    pub attention_dtype: CloverAttentionDtype,
}

impl Default for CloverCudaBackendOptions {
    fn default() -> Self {
        Self {
            budgets: MemoryBudgets {
                vram_soft_bytes: 16 * 1024 * 1024 * 1024,
                vram_hard_bytes: 20 * 1024 * 1024 * 1024,
                host_bytes: 8 * 1024 * 1024 * 1024,
                pinned_host_bytes: 1024 * 1024 * 1024,
                expert_cache_target_bytes: 4 * 1024 * 1024 * 1024,
                expert_cache_max_bytes: 8 * 1024 * 1024 * 1024,
            },
            eviction: EvictionPolicy::Lru,
            device_ordinal: 0,
            attention_dtype: CloverAttentionDtype::F32,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct GdnState {
    conv_history: Vec<f32>,
    ssm_state: Vec<f32>,
    committed_tokens: usize,
}

#[derive(Debug, Clone, Default)]
struct KvState {
    keys: Vec<f32>,
    values: Vec<f32>,
    tokens: usize,
}

/// Commit a completed causal GDN step only after every shape and counter
/// precondition has been checked. A failed commit leaves the previous state
/// untouched.
/// Apply a GDN state transition. Preview is deliberately a no-op, even
/// though the candidate activations and next-state tensors were computed.
fn apply_gdn_state(
    state: &mut GdnState,
    preview: bool,
    next_conv_history: Option<Vec<f32>>,
    next_ssm_state: Option<Vec<f32>>,
    valid: &[bool],
) -> Result<(), String> {
    if preview {
        return Ok(());
    }
    let next_conv_history = next_conv_history.ok_or("GDN causal path lacks history")?;
    let next_ssm_state = next_ssm_state.ok_or("GDN causal path lacks recurrent state")?;
    commit_gdn_state(state, next_conv_history, next_ssm_state, valid)
}

fn commit_gdn_state(
    state: &mut GdnState,
    next_conv_history: Vec<f32>,
    next_ssm_state: Vec<f32>,
    valid: &[bool],
) -> Result<(), String> {
    if next_conv_history.len() != state.conv_history.len()
        || next_ssm_state.len() != state.ssm_state.len()
    {
        return Err("GDN next-state geometry does not match the resident state".to_owned());
    }
    let committed = valid.iter().filter(|&&is_valid| is_valid).count();
    let next_committed_tokens = state
        .committed_tokens
        .checked_add(committed)
        .ok_or("GDN committed token count overflow")?;

    state.conv_history = next_conv_history;
    state.ssm_state = next_ssm_state;
    state.committed_tokens = next_committed_tokens;
    Ok(())
}

/// Append a KV block atomically. Both key/value geometry and the new token
/// count are validated before either cache vector is mutated.
/// Apply a KV cache transition. Preview computes against a temporary
/// concatenation but never appends it to the resident cache.
fn apply_kv_state(
    state: &mut KvState,
    preview: bool,
    keys: &[f32],
    values: &[f32],
    tokens: usize,
    row_width: usize,
) -> Result<(), String> {
    if preview {
        return Ok(());
    }
    commit_kv_state(state, keys, values, tokens, row_width)
}

fn commit_kv_state(
    state: &mut KvState,
    keys: &[f32],
    values: &[f32],
    tokens: usize,
    row_width: usize,
) -> Result<(), String> {
    if row_width == 0 {
        return Err("KV row width must be non-zero".to_owned());
    }
    let append_len = tokens
        .checked_mul(row_width)
        .ok_or("KV append length overflow")?;
    if keys.len() != append_len || values.len() != append_len {
        return Err("KV append geometry does not match token count".to_owned());
    }
    // Check the monotonic token counter before validating resident lengths:
    // this keeps the overflow guard directly testable without constructing an
    // impossible host vector whose length approaches usize::MAX.
    let next_tokens = state
        .tokens
        .checked_add(tokens)
        .ok_or("attention cache token count overflow")?;
    let existing_len = state
        .tokens
        .checked_mul(row_width)
        .ok_or("KV existing cache length overflow")?;
    if state.keys.len() != existing_len || state.values.len() != existing_len {
        return Err("KV resident cache geometry is inconsistent".to_owned());
    }
    let next_len = next_tokens
        .checked_mul(row_width)
        .ok_or("KV next cache length overflow")?;
    if state.keys.len().checked_add(keys.len()) != Some(next_len)
        || state.values.len().checked_add(values.len()) != Some(next_len)
    {
        return Err("KV next cache geometry is inconsistent".to_owned());
    }

    state.keys.extend_from_slice(keys);
    state.values.extend_from_slice(values);
    state.tokens = next_tokens;
    Ok(())
}

/// Retryable cleanup for allocations created while loading an expert but not
/// yet published in the resident cache. Successful releases are dropped;
/// failed owners remain in the vector so the backend can retry during reset.
fn cleanup_partial_load_owners(
    owners: &mut Vec<Tensor>,
    mut release: impl FnMut(&mut Tensor) -> Result<(), String>,
) -> Result<(), String> {
    let mut retained = Vec::new();
    let mut failures = Vec::new();
    for mut tensor in owners.drain(..) {
        match release(&mut tensor) {
            Ok(()) => {}
            Err(error) => {
                retained.push(tensor);
                failures.push(error);
            }
        }
    }
    *owners = retained;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// CUDA-resident weights for one routed or shared expert.
struct ResidentExpertWeights {
    gate_up: Tensor,
    up: Option<Tensor>,
    down: Tensor,
    shared_gate: Option<Tensor>,
    bytes: u64,
    last_used: u64,
    /// Set before a fallible owner release starts. A partially released entry
    /// must never be treated as a cache hit; a later release attempt resumes it.
    release_pending: bool,
}

#[cfg(test)]
fn release_resident_expert_with(
    entry: &mut ResidentExpertWeights,
    mut release: impl FnMut(&mut Tensor) -> Result<(), String>,
) -> Result<(), String> {
    entry.release_pending = true;
    release(&mut entry.gate_up)?;
    if let Some(up) = entry.up.as_mut() {
        release(up)?;
    }
    release(&mut entry.down)?;
    if let Some(shared_gate) = entry.shared_gate.as_mut() {
        release(shared_gate)?;
    }
    entry.release_pending = false;
    Ok(())
}

/// Release an expert entry while decrementing its byte accounting after each
/// successful physical release, even if a later tensor fails.
fn release_resident_expert_accounted_with(
    entry: &mut ResidentExpertWeights,
    mut release: impl FnMut(&mut Tensor) -> Result<u64, String>,
) -> (Result<(), String>, u64) {
    entry.release_pending = true;
    let mut released_bytes = 0u64;
    let result = (|| {
        released_bytes = released_bytes.saturating_add(release(&mut entry.gate_up)?);
        if let Some(up) = entry.up.as_mut() {
            released_bytes = released_bytes.saturating_add(release(up)?);
        }
        released_bytes = released_bytes.saturating_add(release(&mut entry.down)?);
        if let Some(shared_gate) = entry.shared_gate.as_mut() {
            released_bytes = released_bytes.saturating_add(release(shared_gate)?);
        }
        Ok::<(), String>(())
    })();
    entry.bytes = entry.bytes.saturating_sub(released_bytes);
    if result.is_ok() {
        entry.release_pending = false;
    }
    (result, released_bytes)
}

fn tensor_owner_bytes(owners: &[Tensor]) -> u64 {
    owners.iter().fold(0u64, |total, tensor| {
        total.saturating_add(tensor.layout().span_bytes() as u64)
    })
}

/// Observable counters for the CUDA expert-residency cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CloverCudaExpertCacheMetrics {
    pub hits: u64,
    pub misses: u64,
    pub loads: u64,
    pub evictions: u64,
    pub resident_bytes: u64,
    pub resident_experts: usize,
}

fn checked_expert_cache_bytes(
    hidden: usize,
    intermediate: usize,
    shared: bool,
) -> Result<u64, String> {
    let elements = intermediate
        .checked_mul(hidden)
        .and_then(|value| value.checked_mul(3))
        .and_then(|value| {
            if shared {
                value.checked_add(hidden)
            } else {
                Some(value)
            }
        })
        .ok_or_else(|| "expert cache size overflow".to_owned())?;
    u64::try_from(elements)
        .ok()
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| "expert cache byte size overflow".to_owned())
}

fn lru_victim<K: Ord + Clone>(entries: impl Iterator<Item = (K, u64)>) -> Option<K> {
    entries
        .min_by(|(left_key, left_tick), (right_key, right_tick)| {
            left_tick
                .cmp(right_tick)
                .then_with(|| left_key.cmp(right_key))
        })
        .map(|(key, _)| key)
}

/// Integrated CUDA backend for the Clover decoder.
pub struct CloverCudaBackend {
    config: CloverConfig,
    inventory: CloverCheckpointInventory,
    memory: CudaTensorMemory,
    dispatcher: TensorDispatcher,
    gdn: Vec<Option<GdnState>>,
    kv: Vec<Option<KvState>>,
    gdn_dims: GdnDimensions,
    gdn_channels: usize,
    gdn_key_width: usize,
    gdn_value_width: usize,
    kernel_width: usize,
    eps: f32,
    attention_dtype: CloverAttentionDtype,
    expert_cache: BTreeMap<(usize, Option<usize>), ResidentExpertWeights>,
    /// Tensor owners retained when cleanup of a pre-insertion load failed.
    /// No new expert may be admitted until reset successfully releases them.
    orphaned_expert_tensors: Vec<Tensor>,
    expert_cache_bytes: u64,
    expert_cache_tick: u64,
    expert_cache_metrics: CloverCudaExpertCacheMetrics,
}

/// Scatter one row tile returned by `TensorOp::Linear` into a token-major
/// projection output. The kernel result is `[tokens, rows]`; concatenating
/// successive tiles would instead produce tile-major order whenever tokens > 1.
fn scatter_projection_tile<T: Copy>(
    output: &mut [T],
    tile: &[T],
    tokens: usize,
    out_features: usize,
    row_offset: usize,
    rows: usize,
) -> Result<(), &'static str> {
    let output_len = tokens
        .checked_mul(out_features)
        .ok_or("projection output size overflow")?;
    let tile_len = tokens
        .checked_mul(rows)
        .ok_or("projection tile size overflow")?;
    let row_end = row_offset
        .checked_add(rows)
        .ok_or("projection tile row range overflow")?;
    if rows == 0
        || out_features == 0
        || row_end > out_features
        || output.len() != output_len
        || tile.len() != tile_len
    {
        return Err("projection tile shape mismatch");
    }

    for token in 0..tokens {
        let source_start = token
            .checked_mul(rows)
            .ok_or("projection tile source offset overflow")?;
        let source_end = source_start
            .checked_add(rows)
            .ok_or("projection tile source range overflow")?;
        let destination_start = token
            .checked_mul(out_features)
            .and_then(|base| base.checked_add(row_offset))
            .ok_or("projection output offset overflow")?;
        let destination_end = destination_start
            .checked_add(rows)
            .ok_or("projection output range overflow")?;
        let source = tile
            .get(source_start..source_end)
            .ok_or("projection tile source range is invalid")?;
        let destination = output
            .get_mut(destination_start..destination_end)
            .ok_or("projection output range is invalid")?;
        destination.copy_from_slice(source);
    }
    Ok(())
}

impl CloverCudaBackend {
    /// Construct the backend over a validated checkpoint inventory.
    pub fn new(
        config: &CloverConfig,
        inventory: CloverCheckpointInventory,
        options: CloverCudaBackendOptions,
    ) -> Result<Self, String> {
        config.validate().map_err(|error| error.to_string())?;
        let gdn_dims = GdnDimensions {
            key_heads: config.linear_num_key_heads,
            value_heads: config.linear_num_value_heads,
            key_dim: config.linear_key_head_dim,
            value_dim: config.linear_value_head_dim,
        };
        let (
            gdn_key_width,
            gdn_value_width,
            gdn_channels,
            gdn_conv_history_width,
            gdn_ssm_state_width,
        ) = checked_gdn_state_geometry(
            gdn_dims.key_heads,
            gdn_dims.key_dim,
            gdn_dims.value_heads,
            gdn_dims.value_dim,
            config.linear_conv_kernel_dim,
        )?;
        let memory =
            CudaTensorMemory::new(options.device_ordinal, options.budgets, options.eviction)
                .map_err(|error| error.to_string())?;
        let dispatcher = TensorDispatcher::new(vec![Box::new(CudaTensorBackend::new(&memory))]);
        let mut gdn = Vec::with_capacity(config.layer_types.len());
        let mut kv = Vec::with_capacity(config.layer_types.len());
        for layer_type in &config.layer_types {
            match layer_type {
                LayerType::LinearAttention => {
                    gdn.push(Some(GdnState {
                        conv_history: vec![0.0; gdn_conv_history_width],
                        ssm_state: vec![0.0; gdn_ssm_state_width],
                        committed_tokens: 0,
                    }));
                    kv.push(None);
                }
                LayerType::FullAttention => {
                    gdn.push(None);
                    kv.push(Some(KvState::default()));
                }
            }
        }
        Ok(Self {
            config: config.clone(),
            inventory,
            memory,
            dispatcher,
            gdn,
            kv,
            gdn_dims,
            gdn_channels,
            gdn_key_width,
            gdn_value_width,
            kernel_width: config.linear_conv_kernel_dim,
            eps: config.rms_norm_eps as f32,
            attention_dtype: options.attention_dtype,
            expert_cache: BTreeMap::new(),
            orphaned_expert_tensors: Vec::new(),
            expert_cache_bytes: 0,
            expert_cache_tick: 0,
            expert_cache_metrics: CloverCudaExpertCacheMetrics::default(),
        })
    }

    /// Current expert-cache hit/miss and residency counters.
    pub fn expert_cache_metrics(&self) -> CloverCudaExpertCacheMetrics {
        let mut metrics = self.expert_cache_metrics;
        metrics.resident_bytes = self
            .expert_cache_bytes
            .saturating_add(tensor_owner_bytes(&self.orphaned_expert_tensors));
        metrics.resident_experts = self
            .expert_cache
            .values()
            .filter(|entry| !entry.release_pending)
            .count();
        metrics
    }

    fn next_expert_cache_tick(&mut self) -> u64 {
        self.expert_cache_tick = self.expert_cache_tick.saturating_add(1);
        self.expert_cache_tick
    }

    fn release_expert_entry(
        &mut self,
        key: &(usize, Option<usize>),
        count_eviction: bool,
    ) -> Result<bool, String> {
        let memory = &self.memory;
        let Some(entry) = self.expert_cache.get_mut(key) else {
            return Ok(false);
        };
        // Release each allocation explicitly while its Tensor owner remains in
        // the cache. If one release fails, the entry stays present and marked
        // release_pending; retry skips allocations already released.
        let (release_result, released_bytes) =
            release_resident_expert_accounted_with(entry, |tensor| {
                let id = memory
                    .buffer_id(tensor)
                    .map_err(|error| error.to_string())?;
                let was_live = memory.manager().allocation(&id).is_some();
                let bytes = tensor.layout().span_bytes() as u64;
                memory
                    .release_tensor(tensor)
                    .map_err(|error| error.to_string())?;
                Ok(if was_live { bytes } else { 0 })
            });
        self.expert_cache_bytes = self.expert_cache_bytes.saturating_sub(released_bytes);
        release_result?;
        let entry = self
            .expert_cache
            .remove(key)
            .ok_or("expert cache entry disappeared after successful release")?;
        if count_eviction {
            self.expert_cache_metrics.evictions =
                self.expert_cache_metrics.evictions.saturating_add(1);
        }
        drop(entry);
        Ok(true)
    }

    fn evict_lru_expert(&mut self) -> Result<bool, String> {
        let key = lru_victim(
            self.expert_cache
                .iter()
                .map(|(key, entry)| (*key, entry.last_used)),
        );
        let Some(key) = key else {
            return Ok(false);
        };
        self.release_expert_entry(&key, true)
    }

    fn expert_resident_bytes(&self, expert: Option<usize>) -> Result<u64, String> {
        let intermediate = if expert.is_some() {
            self.config.moe_intermediate_size
        } else {
            self.config.shared_expert_intermediate_size
        };
        checked_expert_cache_bytes(self.config.hidden_size, intermediate, expert.is_none())
    }

    fn load_resident_matrix(
        &mut self,
        name: &str,
        element_offset: u64,
        rows: usize,
        columns: usize,
    ) -> Result<Tensor, String> {
        let count = rows
            .checked_mul(columns)
            .ok_or("resident expert matrix element count overflow")?;
        let tensor = self
            .memory
            .allocate_expert_bf16_tensor(vec![rows, columns])
            .map_err(|error| error.to_string())?;
        let load_result = (|| {
            let mut loaded = 0usize;
            while loaded < count {
                let chunk = CHECKPOINT_CHUNK_ELEMENTS.min(count - loaded);
                let offset = element_offset
                    .checked_add(u64::try_from(loaded).map_err(|_| "expert offset overflow")?)
                    .ok_or("expert checkpoint offset overflow")?;
                let values = self.read_range(name, offset, chunk)?;
                self.memory
                    .upload_expert_bf16_chunk(&tensor, loaded, &values)
                    .map_err(|error| error.to_string())?;
                loaded += chunk;
            }
            Ok::<(), String>(())
        })();

        match load_result {
            Ok(()) => Ok(tensor),
            Err(load_error) => {
                let mut owners = vec![tensor];
                let cleanup = cleanup_partial_load_owners(&mut owners, |tensor| {
                    self.memory
                        .release_tensor(tensor)
                        .map_err(|error| error.to_string())
                });
                if !owners.is_empty() {
                    self.orphaned_expert_tensors.extend(owners);
                }
                match cleanup {
                    Ok(()) => Err(load_error),
                    Err(cleanup_error) => Err(format!(
                        "{load_error}; partial matrix cleanup failed and was retained for reset: {cleanup_error}"
                    )),
                }
            }
        }
    }

    fn load_resident_expert(
        &mut self,
        layer: usize,
        expert: Option<usize>,
        bytes: u64,
        last_used: u64,
    ) -> Result<ResidentExpertWeights, String> {
        let hidden = self.config.hidden_size;
        let mut owners = Vec::new();
        let load_result = (|| -> Result<(), String> {
            if let Some(expert) = expert {
                let intermediate = self.config.moe_intermediate_size;
                let gate_rows = intermediate
                    .checked_mul(2)
                    .ok_or("expert gate/up row count overflow")?;
                let gate_name =
                    format!("{}.mlp.experts.gate_up_proj", Self::layer_prefix(layer));
                let down_name =
                    format!("{}.mlp.experts.down_proj", Self::layer_prefix(layer));
                let gate_offset = checked_expert_weight_offset(expert, gate_rows, hidden)?;
                let down_offset = checked_expert_weight_offset(expert, hidden, intermediate)?;
                owners.push(self.load_resident_matrix(
                    &gate_name,
                    gate_offset,
                    gate_rows,
                    hidden,
                )?);
                owners.push(self.load_resident_matrix(
                    &down_name,
                    down_offset,
                    hidden,
                    intermediate,
                )?);
            } else {
                let intermediate = self.config.shared_expert_intermediate_size;
                let prefix = format!("{}.mlp.shared_expert", Self::layer_prefix(layer));
                owners.push(self.load_resident_matrix(
                    &format!("{prefix}.gate_proj.weight"),
                    0,
                    intermediate,
                    hidden,
                )?);
                owners.push(self.load_resident_matrix(
                    &format!("{prefix}.up_proj.weight"),
                    0,
                    intermediate,
                    hidden,
                )?);
                owners.push(self.load_resident_matrix(
                    &format!("{prefix}.down_proj.weight"),
                    0,
                    hidden,
                    intermediate,
                )?);
                owners.push(self.load_resident_matrix(
                    &format!(
                        "{}.mlp.shared_expert_gate.weight",
                        Self::layer_prefix(layer)
                    ),
                    0,
                    1,
                    hidden,
                )?);
            }
            Ok(())
        })();

        if let Err(load_error) = load_result {
            let cleanup = cleanup_partial_load_owners(&mut owners, |tensor| {
                self.memory
                    .release_tensor(tensor)
                    .map_err(|error| error.to_string())
            });
            if !owners.is_empty() {
                self.orphaned_expert_tensors.extend(owners);
            }
            return match cleanup {
                Ok(()) => Err(load_error),
                Err(cleanup_error) => Err(format!(
                    "{load_error}; earlier expert matrices could not all be released and were retained for reset: {cleanup_error}"
                )),
            };
        }

        let mut owners = owners.into_iter();
        if expert.is_some() {
            let gate_up = owners.next().ok_or("expert load lost its gate/up owner")?;
            let down = owners.next().ok_or("expert load lost its down owner")?;
            if owners.next().is_some() {
                return Err("expert load produced unexpected matrix owners".to_owned());
            }
            Ok(ResidentExpertWeights {
                gate_up,
                up: None,
                down,
                shared_gate: None,
                bytes,
                last_used,
                release_pending: false,
            })
        } else {
            let gate = owners.next().ok_or("shared expert load lost its gate owner")?;
            let up = owners.next().ok_or("shared expert load lost its up owner")?;
            let down = owners.next().ok_or("shared expert load lost its down owner")?;
            let shared_gate = owners
                .next()
                .ok_or("shared expert load lost its scalar gate owner")?;
            if owners.next().is_some() {
                return Err("shared expert load produced unexpected matrix owners".to_owned());
            }
            Ok(ResidentExpertWeights {
                gate_up: gate,
                up: Some(up),
                down,
                shared_gate: Some(shared_gate),
                bytes,
                last_used,
                release_pending: false,
            })
        }
    }

    fn ensure_expert_resident(
        &mut self,
        layer: usize,
        expert: Option<usize>,
    ) -> Result<(), String> {
        if !self.orphaned_expert_tensors.is_empty() {
            return Err(format!(
                "{} partially loaded expert allocation(s) still require reset cleanup",
                self.orphaned_expert_tensors.len()
            ));
        }
        let key = (layer, expert);
        let tick = self.next_expert_cache_tick();
        if let Some(entry) = self.expert_cache.get_mut(&key) {
            if !entry.release_pending {
                entry.last_used = tick;
                self.expert_cache_metrics.hits = self.expert_cache_metrics.hits.saturating_add(1);
                return Ok(());
            }
        }
        // A previous release may have failed after releasing only part of an
        // entry. Finish that release before allowing a reload for the same key.
        if self.expert_cache.contains_key(&key) {
            self.release_expert_entry(&key, true)?;
        }
        self.expert_cache_metrics.misses = self.expert_cache_metrics.misses.saturating_add(1);
        let bytes = self.expert_resident_bytes(expert)?;
        let budgets = self.memory.manager().budgets();
        if bytes > budgets.expert_cache_max_bytes {
            return Err(format!(
                "expert requires {bytes} bytes, exceeding expert-cache maximum {}",
                budgets.expert_cache_max_bytes
            ));
        }
        while self.expert_cache_bytes.saturating_add(bytes) > budgets.expert_cache_max_bytes {
            if !self.evict_lru_expert()? {
                return Err("expert cache cannot satisfy its configured VRAM budget".to_owned());
            }
        }

        // Ask the shared memory policy first. It will prefer reclaiming
        // ordinary idle allocations; if all possible victims are protected
        // resident experts, evict one LRU owner and retry.
        loop {
            let admission = {
                let tick = self.memory.tick();
                self.memory
                    .manager_mut()
                    .plan_expert_vram_admission(bytes, tick)
            };
            match admission {
                Ok(_) => break,
                Err(CudaMemoryError::Policy(MemoryError::InsufficientReclaimable { .. })) => {
                    if !self.evict_lru_expert()? {
                        return Err(
                            "CUDA expert admission has insufficient reclaimable VRAM".to_owned()
                        );
                    }
                }
                Err(error) => return Err(error.to_string()),
            }
        }

        let entry = self.load_resident_expert(layer, expert, bytes, tick)?;
        self.expert_cache_bytes = self.expert_cache_bytes.saturating_add(bytes);
        self.expert_cache.insert(key, entry);
        self.expert_cache_metrics.loads = self.expert_cache_metrics.loads.saturating_add(1);
        Ok(())
    }

    fn linear_resident_bf16(
        &self,
        weight: &Tensor,
        input: &[Bf16],
        tokens: usize,
        in_features: usize,
    ) -> Result<Vec<Bf16>, String> {
        let expected = tokens
            .checked_mul(in_features)
            .ok_or("resident projection input size overflow")?;
        if input.len() != expected {
            return Err("resident projection input shape mismatch".to_owned());
        }
        let input_tensor = self.upload_bf16(vec![tokens, in_features], input)?;
        let result = self.exec(TensorOp::Linear {
            input: &input_tensor,
            weight,
        })?;
        self.download_bf16(&result)
    }

    /// Execute a BF16-input/BF16-weight projection with an FP32 result.
    ///
    /// The routed MoE down projection must remain FP32 until its route weight
    /// has been applied. Widening is exact for BF16 values; the F32 Linear
    /// contract therefore preserves the CPU reference's FP32 dot result.
    fn linear_resident_bf16_f32(
        &self,
        weight: &Tensor,
        input: &[Bf16],
        tokens: usize,
        in_features: usize,
    ) -> Result<Vec<f32>, String> {
        let expected = tokens
            .checked_mul(in_features)
            .ok_or("resident FP32 projection input size overflow")?;
        if input.len() != expected {
            return Err("resident FP32 projection input shape mismatch".to_owned());
        }
        let input_tensor = self.upload_bf16(vec![tokens, in_features], input)?;
        let input_f32 = self.exec(TensorOp::Widen {
            input: &input_tensor,
        })?;
        let weight_f32 = self.exec(TensorOp::Widen { input: weight })?;
        let result = self.exec(TensorOp::Linear {
            input: &input_f32,
            weight: &weight_f32,
        })?;
        self.download_f32(&result)
    }

    /// The shared CUDA memory owner used by this backend.
    pub fn memory(&self) -> &CudaTensorMemory {
        &self.memory
    }

    /// Clean convolution history of one GDN layer.
    pub fn gdn_conv_history(&self, layer: usize) -> &[f32] {
        self.gdn
            .get(layer)
            .and_then(Option::as_ref)
            .map(|state| state.conv_history.as_slice())
            .unwrap_or(&[])
    }

    /// Clean recurrent state of one GDN layer.
    pub fn gdn_ssm_state(&self, layer: usize) -> &[f32] {
        self.gdn
            .get(layer)
            .and_then(Option::as_ref)
            .map(|state| state.ssm_state.as_slice())
            .unwrap_or(&[])
    }

    /// Cached prefix keys and values of one full-attention layer.
    pub fn kv_cache(&self, layer: usize) -> (&[f32], &[f32]) {
        match self.kv.get(layer).and_then(Option::as_ref) {
            Some(state) => (state.keys.as_slice(), state.values.as_slice()),
            None => (&[], &[]),
        }
    }

    /// Number of tokens cached for one full-attention layer.
    pub fn cached_kv_tokens(&self, layer: usize) -> usize {
        self.kv
            .get(layer)
            .and_then(Option::as_ref)
            .map_or(0, |state| state.tokens)
    }

    /// Number of tokens causally committed into one GDN layer.
    pub fn gdn_committed_tokens(&self, layer: usize) -> usize {
        self.gdn
            .get(layer)
            .and_then(Option::as_ref)
            .map_or(0, |state| state.committed_tokens)
    }

    /// Inject clean GDN state for one layer.
    pub fn load_gdn_state(
        &mut self,
        layer: usize,
        conv_history: &[f32],
        ssm_state: &[f32],
        committed_tokens: usize,
    ) -> Result<(), String> {
        let state = self
            .gdn
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("layer {layer} is not a GDN layer"))?;
        let conv_width = self.gdn_channels * (self.kernel_width - 1);
        let ssm_width = self.gdn_dims.value_heads * self.gdn_dims.value_dim * self.gdn_dims.key_dim;
        if conv_history.len() != conv_width {
            return Err(format!(
                "conv history holds {} values, expected {conv_width}",
                conv_history.len()
            ));
        }
        if ssm_state.len() != ssm_width {
            return Err(format!(
                "recurrent state holds {} values, expected {ssm_width}",
                ssm_state.len()
            ));
        }
        state.conv_history.copy_from_slice(conv_history);
        state.ssm_state.copy_from_slice(ssm_state);
        state.committed_tokens = committed_tokens;
        Ok(())
    }

    /// Inject the prefix KV cache of one full-attention layer.
    pub fn load_kv_cache(
        &mut self,
        layer: usize,
        keys: &[f32],
        values: &[f32],
        tokens: usize,
    ) -> Result<(), String> {
        let state = self
            .kv
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("layer {layer} is not a full-attention layer"))?;
        let row_width = self
            .config
            .num_key_value_heads
            .checked_mul(self.config.head_dim)
            .ok_or("KV row width overflow")?;
        let expected = tokens
            .checked_mul(row_width)
            .ok_or("KV cache length overflow")?;
        if keys.len() != expected || values.len() != expected {
            return Err(format!(
                "KV cache mismatch: keys={}, values={}, expected {expected} for {tokens} tokens",
                keys.len(),
                values.len()
            ));
        }
        state.keys = keys.to_vec();
        state.values = values.to_vec();
        state.tokens = tokens;
        Ok(())
    }

    fn exec(&self, op: TensorOp<'_>) -> Result<Tensor, String> {
        self.dispatcher
            .execute(&ExecutionRequest::new(op))
            .map_err(|error| error.to_string())
    }

    fn upload_bf16(&self, shape: Vec<usize>, values: &[Bf16]) -> Result<Tensor, String> {
        self.memory
            .upload_bf16(shape, values)
            .map_err(|error| error.to_string())
    }

    fn upload_f32(&self, shape: Vec<usize>, values: &[f32]) -> Result<Tensor, String> {
        self.memory
            .upload_f32(shape, values)
            .map_err(|error| error.to_string())
    }

    fn download_bf16(&self, tensor: &Tensor) -> Result<Vec<Bf16>, String> {
        self.memory
            .download_bf16(tensor)
            .map_err(|error| error.to_string())
    }

    fn download_f32(&self, tensor: &Tensor) -> Result<Vec<f32>, String> {
        self.memory
            .download_f32(tensor)
            .map_err(|error| error.to_string())
    }

    fn tensor_shape(&self, name: &str) -> Result<Vec<usize>, String> {
        self.inventory
            .tensor(name)
            .map(|tensor| tensor.shape.clone())
            .ok_or_else(|| format!("checkpoint tensor {name} is missing"))
    }

    /// Read a bounded BF16 range from the checkpoint.
    fn read_range(&self, name: &str, offset: u64, count: usize) -> Result<Vec<Bf16>, String> {
        if count > CHECKPOINT_CHUNK_ELEMENTS {
            return Err("checkpoint read exceeds the 8 MiB chunk bound".to_owned());
        }
        Ok(self
            .inventory
            .read_bf16_range(name, offset, count)
            .map_err(|error| error.to_string())?
            .into_iter()
            .map(Bf16::from_bits)
            .collect())
    }

    /// Read a full tensor in bounded chunks. Used only for compact tensors.
    fn read_compact(&self, name: &str, count: usize) -> Result<Vec<Bf16>, String> {
        let mut values = Vec::with_capacity(count);
        let mut offset = 0u64;
        while offset < count as u64 {
            let chunk = CHECKPOINT_CHUNK_ELEMENTS.min(count - offset as usize);
            values.extend(self.read_range(name, offset, chunk)?);
            offset += chunk as u64;
        }
        Ok(values)
    }

    /// Stream one dense matrix through bounded row tiles and execute each tile
    /// with the CUDA `Linear` operator.
    fn linear(&self, name: &str, input: &[Bf16], tokens: usize) -> Result<Vec<Bf16>, String> {
        let shape = self.tensor_shape(name)?;
        if shape.len() != 2 {
            return Err(format!("checkpoint tensor {name} is not a matrix"));
        }
        let (out_features, in_features) = (shape[0], shape[1]);
        let input_len = tokens
            .checked_mul(in_features)
            .ok_or("dense projection input size overflow")?;
        if input.len() != input_len {
            return Err(format!("input for {name} has the wrong shape"));
        }
        let output_len = checked_projection_output_len(tokens, out_features)?;
        // The activation is uploaded once: every row tile consumes the same
        // input rows, so re-uploading it per tile would multiply the transfer
        // volume by the number of tiles for no numerical effect.
        let input_tensor = self.upload_bf16(vec![tokens, in_features], input)?;
        let mut output = vec![Bf16::from_f32(0.0); output_len];
        let mut row = 0usize;
        while row < out_features {
            let rows = linear_projection_tile_rows(out_features - row, in_features)?;
            let offset = row
                .checked_mul(in_features)
                .and_then(|value| u64::try_from(value).ok())
                .ok_or("dense matrix offset overflow")?;
            let weight_count = rows
                .checked_mul(in_features)
                .ok_or("dense weight tile size overflow")?;
            let weights = self.read_range(name, offset, weight_count)?;
            let weight_tensor = self.upload_bf16(vec![rows, in_features], &weights)?;
            let result = self.exec(TensorOp::Linear {
                input: &input_tensor,
                weight: &weight_tensor,
            })?;
            let tile = self.download_bf16(&result)?;
            scatter_projection_tile(&mut output, &tile, tokens, out_features, row, rows)?;
            row += rows;
        }
        Ok(output)
    }

    fn layer_prefix(layer: usize) -> String {
        format!("model.layers.{layer}")
    }

    fn norm_tensor(layer: usize, kind: CloverNormKind) -> String {
        let leaf = match kind {
            CloverNormKind::Input => "input_layernorm.weight",
            CloverNormKind::PostAttention => "post_attention_layernorm.weight",
        };
        format!("{}.{leaf}", Self::layer_prefix(layer))
    }

    fn activation(&self, tokens: usize, values: Vec<Bf16>) -> Result<CloverActivation, String> {
        CloverActivation::new(tokens, self.config.hidden_size, values)
            .map_err(|error| error.to_string())
    }

    fn zero_centered_norm(
        &self,
        rows: &[Bf16],
        row_count: usize,
        width: usize,
        scale_name: &str,
    ) -> Result<Vec<Bf16>, String> {
        let scale = self.read_compact(scale_name, width)?;
        let input = self.upload_bf16(vec![row_count, width], rows)?;
        let scale_tensor = self.upload_bf16(vec![width], &scale)?;
        let output = self.exec(TensorOp::RmsNormZeroCentered {
            input: &input,
            scale: &scale_tensor,
            epsilon: self.eps,
        })?;
        self.download_bf16(&output)
    }

    fn rope(
        &self,
        data: &[Bf16],
        tokens: usize,
        heads: usize,
        head_dim: usize,
        positions: &[usize],
    ) -> Result<Vec<Bf16>, String> {
        let positions_u32: Vec<u32> = positions
            .iter()
            .map(|position| {
                u32::try_from(*position)
                    .map_err(|_| format!("position {position} exceeds u32 range"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (cos, sin) = rope_tables_partial(
            &positions_u32,
            head_dim,
            self.config.rope_parameters.rope_theta,
            self.config.partial_rotary_factor,
        )
        .map_err(|error| error.to_string())?;
        let rotary_dim = cos.len() / tokens;
        let cos: Vec<Bf16> = cos.iter().map(|value| Bf16::from_f32(*value)).collect();
        let sin: Vec<Bf16> = sin.iter().map(|value| Bf16::from_f32(*value)).collect();
        let input = self.upload_bf16(vec![tokens, heads, head_dim], data)?;
        let cos_tensor = self.upload_bf16(vec![tokens, rotary_dim], &cos)?;
        let sin_tensor = self.upload_bf16(vec![tokens, rotary_dim], &sin)?;
        let output = self.exec(TensorOp::RotaryEmbedPartial {
            input: &input,
            cos: &cos_tensor,
            sin: &sin_tensor,
        })?;
        self.download_bf16(&output)
    }

    /// Execute the GDN projection/convolution/recurrent chain.
    fn gdn_forward(
        &mut self,
        layer: usize,
        input: &[Bf16],
        tokens: usize,
        valid: &[bool],
        preview: bool,
    ) -> Result<Vec<Bf16>, String> {
        let prefix = format!("{}.linear_attn", Self::layer_prefix(layer));
        let hidden = self.config.hidden_size;
        let mut masked = input.to_vec();
        for (token, &is_valid) in valid.iter().enumerate() {
            if !is_valid {
                for value in &mut masked[token * hidden..(token + 1) * hidden] {
                    *value = Bf16::from_f32(0.0);
                }
            }
        }
        let raw_bf16 = self.linear(&format!("{prefix}.in_proj_qkv.weight"), &masked, tokens)?;
        let a_bf16 = self.linear(&format!("{prefix}.in_proj_a.weight"), &masked, tokens)?;
        let b_bf16 = self.linear(&format!("{prefix}.in_proj_b.weight"), &masked, tokens)?;
        let z_bf16 = self.linear(&format!("{prefix}.in_proj_z.weight"), &masked, tokens)?;

        let raw: Vec<f32> = raw_bf16.iter().map(|value| value.to_f32()).collect();
        let valid_f32: Vec<f32> = valid
            .iter()
            .map(|&value| if value { 1.0 } else { 0.0 })
            .collect();
        let valid_tensor = self.upload_f32(vec![tokens], &valid_f32)?;

        let state = self
            .gdn
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("layer {layer} is not a GDN layer"))?;
        let conv_weights: Vec<f32> = self
            .read_compact(
                &format!("{prefix}.conv1d.weight"),
                self.gdn_channels * self.kernel_width,
            )?
            .iter()
            .map(|value| value.to_f32())
            .collect();
        let weights_tensor =
            self.upload_f32(vec![self.gdn_channels, self.kernel_width], &conv_weights)?;
        let raw_tensor = self.upload_f32(vec![tokens, self.gdn_channels], &raw)?;
        let history_tensor = self.upload_f32(
            vec![self.gdn_channels, self.kernel_width - 1],
            &state.conv_history,
        )?;
        let (mixed, next_history) = if preview {
            let right: Vec<f32> = self
                .read_compact(
                    &format!("{prefix}.conv_right_weight"),
                    self.gdn_channels * (self.kernel_width - 1),
                )?
                .iter()
                .map(|value| value.to_f32())
                .collect();
            let right_tensor =
                self.upload_f32(vec![self.gdn_channels, self.kernel_width - 1], &right)?;
            let output = self.exec(TensorOp::BlockConvSilu {
                input: &raw_tensor,
                clean_history: &history_tensor,
                causal_weights: &weights_tensor,
                right_weights: &right_tensor,
                kernel_width: self.kernel_width,
                valid: &valid_tensor,
                output_dtype: GdnOutputDType::BF16,
            })?;
            (self.download_f32(&output)?, None)
        } else {
            let output = self.exec(TensorOp::CausalConvSilu {
                input: &raw_tensor,
                history: &history_tensor,
                weights: &weights_tensor,
                kernel_width: self.kernel_width,
                valid: &valid_tensor,
                output_dtype: GdnOutputDType::BF16,
            })?;
            let flat = self.download_f32(&output)?;
            let token_values = tokens * self.gdn_channels;
            if flat.len() < token_values {
                return Err("GDN convolution output is too short".to_owned());
            }
            (
                flat[..token_values].to_vec(),
                Some(flat[token_values..].to_vec()),
            )
        };

        let mut q = Vec::with_capacity(tokens * self.gdn_key_width);
        let mut k = Vec::with_capacity(tokens * self.gdn_key_width);
        let mut v = Vec::with_capacity(tokens * self.gdn_value_width);
        for token in 0..tokens {
            let row = &mixed[token * self.gdn_channels..(token + 1) * self.gdn_channels];
            q.extend_from_slice(&row[..self.gdn_key_width]);
            k.extend_from_slice(&row[self.gdn_key_width..2 * self.gdn_key_width]);
            v.extend_from_slice(&row[2 * self.gdn_key_width..]);
        }

        let a: Vec<f32> = a_bf16.iter().map(|value| value.to_f32()).collect();
        let b: Vec<f32> = b_bf16.iter().map(|value| value.to_f32()).collect();
        let a_log: Vec<f32> = self
            .read_compact(&format!("{prefix}.A_log"), self.gdn_dims.value_heads)?
            .iter()
            .map(|value| value.to_f32())
            .collect();
        let dt_bias: Vec<f32> = self
            .read_compact(&format!("{prefix}.dt_bias"), self.gdn_dims.value_heads)?
            .iter()
            .map(|value| value.to_f32())
            .collect();
        let a_tensor = self.upload_f32(vec![tokens, self.gdn_dims.value_heads], &a)?;
        let b_tensor = self.upload_f32(vec![tokens, self.gdn_dims.value_heads], &b)?;
        let a_log_tensor = self.upload_f32(vec![self.gdn_dims.value_heads], &a_log)?;
        let dt_bias_tensor = self.upload_f32(vec![self.gdn_dims.value_heads], &dt_bias)?;
        let gates = self.exec(TensorOp::GdnGates {
            a: &a_tensor,
            b: &b_tensor,
            a_log: &a_log_tensor,
            dt_bias: &dt_bias_tensor,
            output_dtype: GdnOutputDType::BF16,
        })?;
        let gate_values = self.download_f32(&gates)?;
        let gate_width = self.gdn_dims.value_heads;
        // The gate output is [tokens, 2 * value_heads]: decay first, beta
        // second, per token row.
        let mut decay = Vec::with_capacity(tokens * gate_width);
        let mut beta = Vec::with_capacity(tokens * gate_width);
        for row in gate_values.chunks_exact(2 * gate_width) {
            decay.extend_from_slice(&row[..gate_width]);
            beta.extend_from_slice(&row[gate_width..]);
        }

        let q_tensor = self.upload_f32(
            vec![tokens, self.gdn_dims.key_heads, self.gdn_dims.key_dim],
            &q,
        )?;
        let k_tensor = self.upload_f32(
            vec![tokens, self.gdn_dims.key_heads, self.gdn_dims.key_dim],
            &k,
        )?;
        let v_tensor = self.upload_f32(
            vec![tokens, self.gdn_dims.value_heads, self.gdn_dims.value_dim],
            &v,
        )?;
        let decay_tensor = self.upload_f32(vec![tokens, gate_width], &decay)?;
        let beta_tensor = self.upload_f32(vec![tokens, gate_width], &beta)?;
        let state_tensor = self.upload_f32(
            vec![
                self.gdn_dims.value_heads,
                self.gdn_dims.value_dim,
                self.gdn_dims.key_dim,
            ],
            &state.ssm_state,
        )?;

        let (core, next_state) = if preview {
            let logit_scale: Vec<f32> = self
                .read_compact(
                    &format!("{prefix}.bd_softmax_logit_scale"),
                    self.gdn_dims.value_heads,
                )?
                .iter()
                .map(|value| value.to_f32())
                .collect();
            let history_bias: Vec<f32> = self
                .read_compact(
                    &format!("{prefix}.bd_softmax_history_bias"),
                    self.gdn_dims.value_heads,
                )?
                .iter()
                .map(|value| value.to_f32())
                .collect();
            let history_c: Vec<f32> = self
                .read_compact(
                    &format!("{prefix}.bd_softmax_history_c"),
                    self.gdn_dims.value_heads,
                )?
                .iter()
                .map(|value| value.to_f32())
                .collect();
            let scale_tensor = self.upload_f32(vec![self.gdn_dims.value_heads], &logit_scale)?;
            let bias_tensor = self.upload_f32(vec![self.gdn_dims.value_heads], &history_bias)?;
            let c_tensor = self.upload_f32(vec![self.gdn_dims.value_heads], &history_c)?;
            let output = self.exec(TensorOp::BlockPreview {
                dims: self.gdn_dims,
                q: &q_tensor,
                k: &k_tensor,
                v: &v_tensor,
                g: &decay_tensor,
                valid: &valid_tensor,
                clean_state: &state_tensor,
                scale: (self.gdn_dims.key_dim as f32).sqrt().recip(),
                output_dtype: GdnOutputDType::BF16,
                logit_scale: &scale_tensor,
                history_bias: &bias_tensor,
                history_c: &c_tensor,
            })?;
            (self.download_f32(&output)?, None)
        } else {
            let output = self.exec(TensorOp::RecurrentCommit {
                dims: self.gdn_dims,
                q: &q_tensor,
                k: &k_tensor,
                v: &v_tensor,
                g: &decay_tensor,
                beta: &beta_tensor,
                valid: &valid_tensor,
                output_dtype: GdnOutputDType::BF16,
                state: &state_tensor,
            })?;
            let flat = self.download_f32(&output)?;
            let token_values = tokens * self.gdn_dims.value_heads * self.gdn_dims.value_dim;
            if flat.len() < token_values {
                return Err("GDN recurrent output is too short".to_owned());
            }
            (
                flat[..token_values].to_vec(),
                Some(flat[token_values..].to_vec()),
            )
        };

        let norm: Vec<Bf16> =
            self.read_compact(&format!("{prefix}.norm.weight"), self.gdn_dims.value_dim)?;
        let core_bf16: Vec<Bf16> = core.iter().map(|value| Bf16::from_f32(*value)).collect();
        let core_tensor = self.upload_bf16(
            vec![tokens * self.gdn_dims.value_heads, self.gdn_dims.value_dim],
            &core_bf16,
        )?;
        let norm_tensor = self.upload_bf16(vec![self.gdn_dims.value_dim], &norm)?;
        let z_tensor = self.upload_bf16(
            vec![tokens * self.gdn_dims.value_heads, self.gdn_dims.value_dim],
            &z_bf16,
        )?;
        let normed = self.exec(TensorOp::RmsNormSiluGate {
            input: &core_tensor,
            scale: &norm_tensor,
            gate: &z_tensor,
            epsilon: self.eps,
        })?;
        let normed = self.download_bf16(&normed)?;

        let output = self.linear(&format!("{prefix}.out_proj.weight"), &normed, tokens)?;
        let state = self
            .gdn
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("layer {layer} is not a GDN layer"))?;
        apply_gdn_state(state, preview, next_history, next_state, valid)?;
        Ok(output)
    }

    /// Execute the full-attention projection/norm/RoPE/attention chain.
    #[allow(clippy::too_many_arguments)]
    fn attention_forward(
        &mut self,
        layer: usize,
        input: &[Bf16],
        tokens: usize,
        valid: &[bool],
        prefix_valid: &[bool],
        positions: &[usize],
        preview: bool,
    ) -> Result<Vec<Bf16>, String> {
        // Fail before Q/K/V projections and, critically, before allocating the
        // dense [query_tokens, key_tokens] host mask.
        let key_tokens = checked_attention_key_count(prefix_valid.len(), tokens)?;
        let prefix = format!("{}.self_attn", Self::layer_prefix(layer));
        let query_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let query_width = query_heads * head_dim;

        let q_proj = self.linear(&format!("{prefix}.q_proj.weight"), input, tokens)?;
        let k_proj = self.linear(&format!("{prefix}.k_proj.weight"), input, tokens)?;
        let v_proj = self.linear(&format!("{prefix}.v_proj.weight"), input, tokens)?;

        // The pinned q projection interleaves [query | output gate] per head.
        // There is no strided-slice tensor operation in the shared contract,
        // so this host-side composition is the only host transfer beyond
        // activation/state boundaries.
        let mut query = Vec::with_capacity(tokens * query_width);
        let mut gate = Vec::with_capacity(tokens * query_width);
        for row in q_proj.chunks_exact(2 * query_width) {
            for head in 0..query_heads {
                let base = head * 2 * head_dim;
                query.extend_from_slice(&row[base..base + head_dim]);
                gate.extend_from_slice(&row[base + head_dim..base + 2 * head_dim]);
            }
        }
        let query = self.zero_centered_norm(
            &query,
            tokens * query_heads,
            head_dim,
            &format!("{prefix}.q_norm.weight"),
        )?;
        let key = self.zero_centered_norm(
            &k_proj,
            tokens * kv_heads,
            head_dim,
            &format!("{prefix}.k_norm.weight"),
        )?;
        let query = self.rope(&query, tokens, query_heads, head_dim, positions)?;
        let key = self.rope(&key, tokens, kv_heads, head_dim, positions)?;

        let state = self
            .kv
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("layer {layer} is not a full-attention layer"))?;
        if state.tokens != prefix_valid.len() {
            return Err(format!(
                "attention cache holds {} tokens but the prefix validity mask has {}",
                state.tokens,
                prefix_valid.len()
            ));
        }
        let mask =
            full_attention_mask(prefix_valid, valid, preview).map_err(|error| error.to_string())?;
        let mask_tensor = self.upload_f32(vec![tokens, key_tokens], &mask)?;
        let scale = (head_dim as f32).sqrt().recip();

        let current_keys: Vec<f32> = key.iter().map(|value| value.to_f32()).collect();
        let current_values: Vec<f32> = v_proj.iter().map(|value| value.to_f32()).collect();
        let mut keys = state.keys.clone();
        keys.extend_from_slice(&current_keys);
        let mut values = state.values.clone();
        values.extend_from_slice(&current_values);

        let gated = match self.attention_dtype {
            CloverAttentionDtype::F32 => {
                let q_tensor =
                    self.upload_f32(vec![tokens, query_heads, head_dim], &query_f32(&query))?;
                let k_tensor =
                    self.upload_f32(vec![key_tokens, kv_heads, head_dim], &keys)?;
                let v_tensor = self.upload_f32(
                    vec![key_tokens, kv_heads, head_dim],
                    &values,
                )?;
                let attended = self.exec(TensorOp::AttentionFp32Scores {
                    query: &q_tensor,
                    key: &k_tensor,
                    value: &v_tensor,
                    mask: Some(&mask_tensor),
                    scale,
                })?;
                let attended = self.download_f32(&attended)?;
                let attended_tensor = self.upload_f32(vec![tokens, query_width], &attended)?;
                let gate_tensor = self.upload_f32(vec![tokens, query_width], &gate_f32(&gate))?;
                let gated = self.exec(TensorOp::AttentionOutputGate {
                    attention: &attended_tensor,
                    gate: &gate_tensor,
                })?;
                let gated = self.download_f32(&gated)?;
                gated.iter().map(|value| Bf16::from_f32(*value)).collect()
            }
            CloverAttentionDtype::SdpaBf16 => {
                // The SDPA branch keeps BF16 KV values (widened losslessly for
                // the FP32 score core) and rounds the attention output to BF16
                // before the output gate.
                let keys: Vec<f32> = keys
                    .iter()
                    .map(|value| Bf16::from_f32(*value).to_f32())
                    .collect();
                let values: Vec<f32> = values
                    .iter()
                    .map(|value| Bf16::from_f32(*value).to_f32())
                    .collect();
                let q_tensor =
                    self.upload_f32(vec![tokens, query_heads, head_dim], &query_f32(&query))?;
                let k_tensor =
                    self.upload_f32(vec![key_tokens, kv_heads, head_dim], &keys)?;
                let v_tensor = self.upload_f32(
                    vec![key_tokens, kv_heads, head_dim],
                    &values,
                )?;
                let attended = self.exec(TensorOp::AttentionFp32Scores {
                    query: &q_tensor,
                    key: &k_tensor,
                    value: &v_tensor,
                    mask: Some(&mask_tensor),
                    scale,
                })?;
                let attended = self.download_f32(&attended)?;
                let attended: Vec<Bf16> = attended
                    .iter()
                    .map(|value| Bf16::from_f32(*value))
                    .collect();
                let attended_tensor = self.upload_bf16(vec![tokens, query_width], &attended)?;
                let gate_tensor = self.upload_bf16(vec![tokens, query_width], &gate)?;
                let gated = self.exec(TensorOp::AttentionOutputGate {
                    attention: &attended_tensor,
                    gate: &gate_tensor,
                })?;
                self.download_bf16(&gated)?
            }
        };

        let output = self.linear(&format!("{prefix}.o_proj.weight"), &gated, tokens)?;
        let state = self
            .kv
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("layer {layer} is not a full-attention layer"))?;
        let row_width = kv_heads
            .checked_mul(head_dim)
            .ok_or("KV row width overflow")?;
        apply_kv_state(
            state,
            preview,
            &current_keys,
            &current_values,
            tokens,
            row_width,
        )?;
        Ok(output)
    }

    /// Execute a matrix projection whose checkpoint rows start at
    /// `element_offset`, streaming bounded row tiles. The weights are widened
    /// to FP32 so the accumulation stays exact in FP32.
    /// Execute one routed expert for the selected tokens, returning FP32
    /// down-projection rows.
    fn routed_expert_rows(
        &mut self,
        layer: usize,
        expert: usize,
        input: &[Bf16],
        tokens: &[usize],
    ) -> Result<Vec<f32>, String> {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.moe_intermediate_size;
        let gate_rows = intermediate
            .checked_mul(2)
            .ok_or("expert gate/up row count overflow")?;
        self.ensure_expert_resident(layer, Some(expert))?;

        let rows: Vec<Bf16> = tokens
            .iter()
            .flat_map(|token| input[token * hidden..(token + 1) * hidden].to_vec())
            .collect();
        let resident = self
            .expert_cache
            .get(&(layer, Some(expert)))
            .ok_or("expert cache entry disappeared after admission")?;
        // BF16 Linear accumulates in FP32 and rounds once to BF16, matching
        // the pinned CPU dot-product contract while reusing resident weights.
        let gate_up = self.linear_resident_bf16(&resident.gate_up, &rows, tokens.len(), hidden)?;
        if gate_up.len() != tokens.len() * gate_rows {
            return Err("resident gate/up projection returned an invalid shape".to_owned());
        }
        let mut gate = Vec::with_capacity(tokens.len() * intermediate);
        let mut up = Vec::with_capacity(tokens.len() * intermediate);
        for row in gate_up.chunks_exact(gate_rows) {
            gate.extend_from_slice(&row[..intermediate]);
            up.extend_from_slice(&row[intermediate..]);
        }
        let gate_tensor = self.upload_bf16(vec![tokens.len(), intermediate], &gate)?;
        let up_tensor = self.upload_bf16(vec![tokens.len(), intermediate], &up)?;
        let hidden_values = self.exec(TensorOp::SiluMulUp {
            gate: &gate_tensor,
            up: &up_tensor,
        })?;
        let hidden_values = self.download_bf16(&hidden_values)?;
        // Keep the routed down projection in FP32: CPU applies route_weight
        // before its single BF16 rounding, so narrowing here would double-round.
        self.linear_resident_bf16_f32(&resident.down, &hidden_values, tokens.len(), intermediate)
    }

    /// Execute the shared expert for the selected tokens.
    fn shared_expert_rows(
        &mut self,
        layer: usize,
        input: &[Bf16],
        tokens: &[usize],
    ) -> Result<Vec<f32>, String> {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.shared_expert_intermediate_size;
        self.ensure_expert_resident(layer, None)?;

        let rows: Vec<Bf16> = tokens
            .iter()
            .flat_map(|token| input[token * hidden..(token + 1) * hidden].to_vec())
            .collect();
        let resident = self
            .expert_cache
            .get(&(layer, None))
            .ok_or("shared expert cache entry disappeared after admission")?;
        let up_weight = resident
            .up
            .as_ref()
            .ok_or("shared expert cache is missing its up projection")?;
        let shared_gate_weight = resident
            .shared_gate
            .as_ref()
            .ok_or("shared expert cache is missing its scalar gate")?;

        let gate = self.linear_resident_bf16(&resident.gate_up, &rows, tokens.len(), hidden)?;
        let up = self.linear_resident_bf16(up_weight, &rows, tokens.len(), hidden)?;
        let gate_tensor = self.upload_bf16(vec![tokens.len(), intermediate], &gate)?;
        let up_tensor = self.upload_bf16(vec![tokens.len(), intermediate], &up)?;
        let hidden_values = self.exec(TensorOp::SiluMulUp {
            gate: &gate_tensor,
            up: &up_tensor,
        })?;
        let hidden_values = self.download_bf16(&hidden_values)?;
        let output =
            self.linear_resident_bf16(&resident.down, &hidden_values, tokens.len(), intermediate)?;

        // Preserve the CPU shared-expert scalar gate contract: BF16 dot,
        // FP32 sigmoid, then BF16 multiplication of each output element.
        let gate_dot =
            self.linear_resident_bf16(shared_gate_weight, &rows, tokens.len(), hidden)?;
        let gate_f32: Vec<f32> = gate_dot.iter().map(|value| value.to_f32()).collect();
        let gate_tensor = self.upload_f32(vec![tokens.len(), 1], &gate_f32)?;
        let gate_tensor = self.exec(TensorOp::Sigmoid {
            input: &gate_tensor,
        })?;
        let gate_tensor = self.download_f32(&gate_tensor)?;
        let gate_values: Vec<Bf16> = gate_tensor
            .iter()
            .map(|value| Bf16::from_f32(*value))
            .collect();
        let mut expanded_gate = Vec::with_capacity(output.len());
        for &gate in &gate_values {
            expanded_gate.extend(std::iter::repeat_n(gate, hidden));
        }
        let output_tensor = self.upload_bf16(vec![tokens.len(), hidden], &output)?;
        let gate_tensor = self.upload_bf16(vec![tokens.len(), hidden], &expanded_gate)?;
        let gated = self.exec(TensorOp::Mul {
            lhs: &output_tensor,
            rhs: &gate_tensor,
        })?;
        Ok(widen(&self.download_bf16(&gated)?))
    }
}

fn route_weighted_down_projection(down_f32: f32, route_weight: f32) -> Bf16 {
    Bf16::from_f32(down_f32 * route_weight)
}

fn widen(values: &[Bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

fn query_f32(values: &[Bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

fn gate_f32(values: &[Bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

impl CloverGraphBackend for CloverCudaBackend {
    fn embed_tokens(&mut self, token_ids: &[u32]) -> Result<CloverActivation, String> {
        let shape = self.tensor_shape(EMBED_TENSOR)?;
        if shape.len() != 2 {
            return Err("embedding tensor is not a matrix".to_owned());
        }
        let (vocab, hidden) = (shape[0], shape[1]);
        let mut values = Vec::with_capacity(token_ids.len() * hidden);
        for &token_id in token_ids {
            let row = usize::try_from(token_id)
                .ok()
                .filter(|&row| row < vocab)
                .ok_or_else(|| format!("token {token_id} is outside the vocabulary"))?;
            values.extend(self.read_range(EMBED_TENSOR, (row * hidden) as u64, hidden)?);
        }
        self.activation(token_ids.len(), values)
    }

    fn rms_norm(
        &mut self,
        layer: usize,
        kind: CloverNormKind,
        input: &CloverActivation,
    ) -> Result<CloverActivation, String> {
        let values = self.zero_centered_norm(
            input.values(),
            input.tokens(),
            self.config.hidden_size,
            &Self::norm_tensor(layer, kind),
        )?;
        self.activation(input.tokens(), values)
    }

    fn forward_gdn(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        valid: &[bool],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        if valid.len() != input.tokens() {
            return Err(format!(
                "GDN validity mask has {} entries, expected {}",
                valid.len(),
                input.tokens()
            ));
        }
        let values = self.gdn_forward(layer, input.values(), input.tokens(), valid, preview)?;
        self.activation(input.tokens(), values)
    }

    fn forward_full_attention(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        valid: &[bool],
        prefix_valid: &[bool],
        positions: &[usize],
        preview: bool,
    ) -> Result<CloverActivation, String> {
        if valid.len() != input.tokens() || positions.len() != input.tokens() {
            return Err("attention validity or position mask mismatch".to_owned());
        }
        let values = self.attention_forward(
            layer,
            input.values(),
            input.tokens(),
            valid,
            prefix_valid,
            positions,
            preview,
        )?;
        self.activation(input.tokens(), values)
    }

    fn router_logits(
        &mut self,
        layer: usize,
        input: &CloverActivation,
    ) -> Result<Vec<f32>, String> {
        let name = format!("{}.mlp.gate.weight", Self::layer_prefix(layer));
        let logits = self.linear(&name, input.values(), input.tokens())?;
        Ok(logits.iter().map(|value| value.to_f32()).collect())
    }

    fn forward_moe(
        &mut self,
        layer: usize,
        input: &CloverActivation,
        routing: &CloverRoutingPlan,
        _valid: &[bool],
        _preview: bool,
    ) -> Result<CloverActivation, String> {
        let hidden = self.config.hidden_size;
        let tokens = input.tokens();
        validate_routing_plan(
            routing,
            tokens,
            self.config.num_experts,
            self.config.num_experts_per_tok,
        )?;
        let mut output = vec![0.0f32; tokens * hidden];

        // Ascending expert order is the pinned CPU contract. Each down
        // projection is route-weighted and rounded to BF16 before the FP32
        // accumulator is updated.
        let mut experts: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (token, route) in routing.routes.iter().enumerate() {
            for (&expert, &weight) in route.expert_ids.iter().zip(&route.weights) {
                if weight > 0.0 {
                    experts.entry(expert).or_default().push((token, weight));
                }
            }
        }
        for (expert, assignments) in experts {
            let token_ids: Vec<usize> = assignments.iter().map(|(token, _)| *token).collect();
            let rows = self.routed_expert_rows(layer, expert, input.values(), &token_ids)?;
            for (row_index, row) in rows.chunks_exact(hidden).enumerate() {
                let token = token_ids[row_index];
                let weight = assignments[row_index].1;
                for column in 0..hidden {
                    let routed = route_weighted_down_projection(row[column], weight);
                    output[token * hidden + column] += routed.to_f32();
                }
            }
        }

        // The accumulator is rounded to BF16 before the shared expert is added.
        let mut result: Vec<Bf16> = output.iter().map(|value| Bf16::from_f32(*value)).collect();
        if self.config.num_shared_experts > 0 {
            let token_ids: Vec<usize> = (0..tokens).collect();
            let shared = self.shared_expert_rows(layer, input.values(), &token_ids)?;
            for (row_index, row) in shared.chunks_exact(hidden).enumerate() {
                for (column, value) in row.iter().enumerate() {
                    let index = row_index * hidden + column;
                    result[index] = Bf16::from_f32(result[index].to_f32() + *value);
                }
            }
        }
        self.activation(tokens, result)
    }

    fn final_norm(&mut self, input: &CloverActivation) -> Result<CloverActivation, String> {
        let values = self.zero_centered_norm(
            input.values(),
            input.tokens(),
            self.config.hidden_size,
            FINAL_NORM_TENSOR,
        )?;
        self.activation(input.tokens(), values)
    }

    fn lm_head(&mut self, input: &CloverActivation) -> Result<Vec<f32>, String> {
        let shape = self.tensor_shape(LM_HEAD_TENSOR)?;
        if shape.len() != 2 {
            return Err("LM head tensor is not a matrix".to_owned());
        }
        let (vocab, hidden) = (shape[0], shape[1]);
        let input_len = input
            .tokens()
            .checked_mul(hidden)
            .ok_or("LM head input size overflow")?;
        if input.values().len() != input_len {
            return Err("LM head input shape mismatch".to_owned());
        }
        let logits_len = input
            .tokens()
            .checked_mul(vocab)
            .ok_or("LM head output size overflow")?;
        // The vocabulary matrix is never resident in full: bounded row tiles
        // are uploaded and projected one at a time. The hidden state is
        // uploaded once and reused by every tile.
        let input_tensor = self.upload_bf16(vec![input.tokens(), hidden], input.values())?;
        let mut logits = vec![0.0f32; logits_len];
        let mut row = 0usize;
        while row < vocab {
            let rows = projection_tile_rows(vocab - row, hidden)?;
            let offset = row
                .checked_mul(hidden)
                .and_then(|value| u64::try_from(value).ok())
                .ok_or("LM head offset overflow")?;
            let weight_count = rows
                .checked_mul(hidden)
                .ok_or("LM head weight tile size overflow")?;
            let weights = self.read_range(LM_HEAD_TENSOR, offset, weight_count)?;
            let weight_tensor = self.upload_bf16(vec![rows, hidden], &weights)?;
            let result = self.exec(TensorOp::Linear {
                input: &input_tensor,
                weight: &weight_tensor,
            })?;
            let tile: Vec<f32> = self
                .download_bf16(&result)?
                .iter()
                .map(|value| value.to_f32())
                .collect();
            scatter_projection_tile(&mut logits, &tile, input.tokens(), vocab, row, rows)?;
            row += rows;
        }
        Ok(logits)
    }

    fn reset_session(&mut self) -> Result<(), String> {
        for state in self.gdn.iter_mut().flatten() {
            state.conv_history.fill(0.0);
            state.ssm_state.fill(0.0);
            state.committed_tokens = 0;
        }
        for state in self.kv.iter_mut().flatten() {
            state.keys.clear();
            state.values.clear();
            state.tokens = 0;
        }
        // Expert weights are session-resident in this backend contract. Drop
        // their Tensor owners so every allocation is released through the
        // shared CUDA manager before the next session starts.
        while let Some(key) = self.expert_cache.keys().next().copied() {
            self.release_expert_entry(&key, false)?;
        }
        self.expert_cache_bytes = 0;

        let mut orphaned = std::mem::take(&mut self.orphaned_expert_tensors);
        let cleanup = cleanup_partial_load_owners(&mut orphaned, |tensor| {
            self.memory
                .release_tensor(tensor)
                .map_err(|error| error.to_string())
        });
        self.orphaned_expert_tensors = orphaned;
        cleanup?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        apply_gdn_state, apply_kv_state, checked_expert_cache_bytes, checked_expert_weight_offset,
        release_resident_expert_accounted_with, tensor_owner_bytes,
        checked_attention_key_count, checked_gdn_state_geometry, checked_projection_output_len,
        commit_gdn_state,
        commit_kv_state, linear_projection_tile_rows, lru_victim, projection_tile_rows,
        cleanup_partial_load_owners, route_weighted_down_projection, scatter_projection_tile,
        validate_routing_plan,
        CloverRoutingPlan, GdnState, KvState, CHECKPOINT_CHUNK_ELEMENTS, MATRIX_TILE_ROWS,
    };

    use claymore_core::MemoryTier;
    use claymore_device::{CpuDevice, DType, Device};
    use claymore_tensor::{Bf16, Tensor};

    use super::{release_resident_expert_with, ResidentExpertWeights};

    fn test_resident_tensor() -> Tensor {
        let device = CpuDevice::new();
        let storage = device.allocate(MemoryTier::Host, 2).unwrap();
        Tensor::new(storage, vec![1], DType::BF16).unwrap()
    }

    fn test_resident_expert() -> ResidentExpertWeights {
        ResidentExpertWeights {
            gate_up: test_resident_tensor(),
            up: Some(test_resident_tensor()),
            down: test_resident_tensor(),
            shared_gate: Some(test_resident_tensor()),
            bytes: 8,
            last_used: 1,
            release_pending: false,
        }
    }

    #[test]
    fn attention_key_count_rejects_oversized_context_before_mask_construction() {
        assert_eq!(checked_attention_key_count(6_112, 32), Ok(6_144));
        assert_eq!(
            checked_attention_key_count(6_113, 32),
            Err("attention key count 6145 exceeds CUDA kernel maximum 6144".to_owned())
        );
        assert_eq!(
            checked_attention_key_count(usize::MAX, 1),
            Err("attention key count overflow".to_owned())
        );
    }

    #[test]
    fn partial_expert_load_cleanup_retains_failed_owners_for_reset_retry() {
        let mut owners = vec![
            test_resident_tensor(),
            test_resident_tensor(),
            test_resident_tensor(),
        ];
        let mut calls = 0;
        let first = cleanup_partial_load_owners(&mut owners, |_tensor| {
            calls += 1;
            if calls == 2 {
                Err("injected partial-load cleanup failure".to_owned())
            } else {
                Ok(())
            }
        });
        assert_eq!(
            first,
            Err("injected partial-load cleanup failure".to_owned())
        );
        assert_eq!(calls, 3);
        assert_eq!(owners.len(), 1, "only the failed owner must be retained");

        cleanup_partial_load_owners(&mut owners, |_tensor| Ok(())).unwrap();
        assert!(owners.is_empty(), "successful reset retry releases the owner");
    }

    #[test]
    fn routed_down_projection_rounds_only_after_route_weighting() {
        // A one-term BF16 dot product: 8.0625 * 8.125 = 65.5078125.
        // Rounding the dot before applying 0.75 produces 49.0, while the
        // CPU contract applies the route weight in FP32 and rounds once to 49.25.
        let lhs = Bf16::from_f32(8.0625);
        let rhs = Bf16::from_f32(8.125);
        let dot_f32 = lhs.to_f32() * rhs.to_f32();
        assert_eq!(dot_f32, 65.507_81);

        let expected = Bf16::from_f32(dot_f32 * 0.75);
        assert_eq!(expected.to_f32(), 49.25);
        assert_eq!(route_weighted_down_projection(dot_f32, 0.75), expected);

        let double_rounded = Bf16::from_f32(Bf16::from_f32(dot_f32).to_f32() * 0.75);
        assert_eq!(double_rounded.to_f32(), 49.0);
        assert_ne!(
            route_weighted_down_projection(dot_f32, 0.75),
            double_rounded
        );
    }

    #[test]
    fn partial_expert_release_decrements_only_physically_released_bytes() {
        let mut entry = test_resident_expert();
        assert_eq!(entry.bytes, 8);

        let mut calls = 0;
        let (first, released) = release_resident_expert_accounted_with(&mut entry, |_tensor| {
            calls += 1;
            if calls == 2 {
                Err("injected second-tensor release failure".to_owned())
            } else {
                Ok(2)
            }
        });
        assert_eq!(
            first,
            Err("injected second-tensor release failure".to_owned())
        );
        assert_eq!(released, 2);
        assert_eq!(entry.bytes, 6);
        assert!(entry.release_pending);

        let mut retry_calls = 0;
        let (retry, released) = release_resident_expert_accounted_with(&mut entry, |_tensor| {
            retry_calls += 1;
            // The first tensor was already physically released before the
            // previous attempt failed; the owner release is idempotent.
            Ok(if retry_calls == 1 { 0 } else { 2 })
        });
        retry.unwrap();
        assert_eq!(released, 6);
        assert_eq!(entry.bytes, 0);
        assert!(!entry.release_pending);
    }

    #[test]
    fn orphaned_expert_bytes_remain_visible_in_residency_metrics() {
        let owners = vec![test_resident_tensor(), test_resident_tensor()];
        assert_eq!(tensor_owner_bytes(&owners), 4);
    }

    #[test]
    fn failed_expert_release_retains_all_tensor_owners_for_retry() {
        let mut entry = test_resident_expert();
        let mut calls = 0;
        let first = release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            if calls == 2 {
                Err("injected release failure".to_owned())
            } else {
                Ok(())
            }
        });
        assert_eq!(first, Err("injected release failure".to_owned()));
        assert!(entry.release_pending);
        assert!(entry.up.is_some());
        assert!(entry.shared_gate.is_some());
        assert_eq!(calls, 2);

        release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert!(!entry.release_pending);
        assert_eq!(calls, 6);
    }

    #[test]
    fn failed_release_of_the_first_tensor_keeps_every_owner_for_retry() {
        let mut entry = test_resident_expert();
        let mut calls = 0;
        let first = release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            Err("injected first-tensor release failure".to_owned())
        });
        assert_eq!(
            first,
            Err("injected first-tensor release failure".to_owned())
        );
        assert!(entry.release_pending);
        // The failed attempt must not have advanced past the first tensor.
        assert_eq!(calls, 1);
        assert!(entry.up.is_some());
        assert!(entry.shared_gate.is_some());

        release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert!(!entry.release_pending);
        assert_eq!(calls, 5);
    }

    #[test]
    fn failed_release_of_the_last_tensor_still_requires_full_retry() {
        let mut entry = test_resident_expert();
        let mut calls = 0;
        let first = release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            if calls == 4 {
                Err("injected last-tensor release failure".to_owned())
            } else {
                Ok(())
            }
        });
        assert_eq!(
            first,
            Err("injected last-tensor release failure".to_owned())
        );
        assert!(entry.release_pending);
        assert!(entry.up.is_some());
        assert!(entry.shared_gate.is_some());

        release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert!(!entry.release_pending);
        assert_eq!(calls, 8);
    }

    #[test]
    fn repeated_release_failures_never_clear_the_retry_marker() {
        let mut entry = test_resident_expert();
        for attempt in 0..3 {
            let mut calls = 0;
            let failure = release_resident_expert_with(&mut entry, |_tensor| {
                calls += 1;
                // Each attempt fails once, then the entry is retained whole.
                if calls == attempt + 1 {
                    Err("injected repeated release failure".to_owned())
                } else {
                    Ok(())
                }
            });
            assert_eq!(
                failure,
                Err("injected repeated release failure".to_owned()),
                "attempt {attempt} must report the injected failure"
            );
            assert!(
                entry.release_pending,
                "attempt {attempt} must keep the entry resumable"
            );
        }

        let mut calls = 0;
        release_resident_expert_with(&mut entry, |_tensor| {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert!(!entry.release_pending);
        assert_eq!(calls, 4);
    }

    #[test]
    fn expert_cache_byte_accounting_includes_every_projection() {
        assert_eq!(checked_expert_cache_bytes(8, 4, false), Ok(192));
        // Shared expert has gate/up/down matrices plus its scalar gate vector.
        assert_eq!(checked_expert_cache_bytes(8, 4, true), Ok(208));
        assert!(checked_expert_cache_bytes(usize::MAX, 2, true).is_err());
    }

    #[test]
    fn expert_cache_lru_is_deterministic_for_equal_access_ticks() {
        let entries = [
            ((2usize, Some(4usize)), 10u64),
            ((1usize, Some(8usize)), 10u64),
            ((0usize, None), 11u64),
        ];
        assert_eq!(lru_victim(entries.into_iter()), Some((1, Some(8))));
    }

    #[test]
    fn expert_cache_lru_prefers_the_least_recently_used_entry() {
        let entries = [
            ((0usize, Some(0usize)), 8u64),
            ((0usize, Some(1usize)), 3u64),
            ((1usize, None), 5u64),
        ];
        assert_eq!(lru_victim(entries.into_iter()), Some((0, Some(1))));
    }

    #[test]
    fn gdn_state_geometry_uses_checked_products_for_all_buffers() {
        assert_eq!(
            checked_gdn_state_geometry(2, 3, 4, 5, 3),
            Ok((6, 20, 32, 64, 60))
        );
        assert!(checked_gdn_state_geometry(usize::MAX, 2, 1, 1, 3).is_err());
        assert!(checked_gdn_state_geometry(1, 1, usize::MAX, 2, 3).is_err());
        assert!(checked_gdn_state_geometry(usize::MAX / 2, 1, 2, 1, 3).is_err());
        assert!(checked_gdn_state_geometry(1, 1, 1, 1, usize::MAX).is_err());
        assert!(checked_gdn_state_geometry(1, 1, 1, 1, 1).is_err());
    }

    #[test]
    fn gdn_preview_does_not_mutate_recurrent_state() {
        let mut state = GdnState {
            conv_history: vec![1.0, 2.0],
            ssm_state: vec![3.0],
            committed_tokens: 4,
        };
        apply_gdn_state(&mut state, true, None, None, &[true, true]).unwrap();
        assert_eq!(state.conv_history, [1.0, 2.0]);
        assert_eq!(state.ssm_state, [3.0]);
        assert_eq!(state.committed_tokens, 4);
    }

    #[test]
    fn attention_preview_does_not_mutate_kv_cache() {
        let mut state = KvState {
            keys: vec![1.0, 2.0],
            values: vec![3.0, 4.0],
            tokens: 1,
        };
        apply_kv_state(&mut state, true, &[5.0, 6.0], &[7.0, 8.0], 1, 2).unwrap();
        assert_eq!(state.keys, [1.0, 2.0]);
        assert_eq!(state.values, [3.0, 4.0]);
        assert_eq!(state.tokens, 1);
    }

    #[test]
    fn expert_weight_offsets_reject_overflow_before_checkpoint_reads() {
        assert_eq!(checked_expert_weight_offset(2, 4, 8), Ok(64));
        assert!(checked_expert_weight_offset(usize::MAX, 2, 2).is_err());
        assert!(checked_expert_weight_offset(2, usize::MAX, 2).is_err());
    }

    #[test]
    fn routing_plan_validation_rejects_malformed_routes_before_moe_indexing() {
        use crate::moe::TokenRoute;
        use std::collections::BTreeMap;

        let plan = |expert_ids: Vec<usize>, weights: Vec<f32>| {
            let mut dispatch: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for (slot, &expert) in expert_ids.iter().enumerate() {
                dispatch.entry(expert).or_default().push((0, slot));
            }
            CloverRoutingPlan {
                routes: vec![TokenRoute {
                    expert_ids,
                    weights,
                }],
                coreset: None,
                dispatch,
            }
        };

        assert!(validate_routing_plan(&plan(vec![0, 1], vec![1.0]), 1, 2, 2).is_err());
        assert!(validate_routing_plan(&plan(vec![2], vec![1.0]), 1, 2, 2).is_err());
        assert!(validate_routing_plan(&plan(vec![0], vec![f32::NAN]), 1, 2, 2).is_err());
        assert!(validate_routing_plan(&plan(vec![0], vec![-0.1]), 1, 2, 2).is_err());
        assert!(validate_routing_plan(&plan(vec![0, 0], vec![0.5, 0.5]), 1, 2, 2).is_err());
        assert!(validate_routing_plan(&plan(vec![0, 1, 0], vec![0.3, 0.3, 0.4]), 1, 2, 2).is_err());
        assert!(validate_routing_plan(&plan(vec![0, 1], vec![0.4, 0.6]), 1, 2, 2).is_ok());

        let mut missing_dispatch = plan(vec![0, 1], vec![0.4, 0.6]);
        missing_dispatch.dispatch.clear();
        assert!(validate_routing_plan(&missing_dispatch, 1, 2, 2).is_err());

        let mut wrong_slots = plan(vec![0, 1], vec![0.4, 0.6]);
        wrong_slots.dispatch.insert(0, vec![(0, 1)]);
        assert!(validate_routing_plan(&wrong_slots, 1, 2, 2).is_err());

        let mut extraneous_dispatch = plan(vec![0, 1], vec![0.4, 0.6]);
        extraneous_dispatch.dispatch.insert(2, vec![(0, 0)]);
        assert!(validate_routing_plan(&extraneous_dispatch, 1, 2, 2).is_err());

        let wrong_token_count = CloverRoutingPlan {
            routes: Vec::new(),
            coreset: None,
            dispatch: BTreeMap::new(),
        };
        assert!(validate_routing_plan(&wrong_token_count, 1, 2, 2).is_err());
    }

    #[test]
    fn projection_tile_rows_never_returns_zero_for_nonempty_work() {
        assert_eq!(projection_tile_rows(0, 0), Ok(0));
        assert_eq!(projection_tile_rows(17, 1024), Ok(17));
        assert_eq!(
            projection_tile_rows(MATRIX_TILE_ROWS + 1, 1),
            Ok(MATRIX_TILE_ROWS)
        );
        assert_eq!(projection_tile_rows(1, CHECKPOINT_CHUNK_ELEMENTS), Ok(1));
        assert!(projection_tile_rows(1, 0).is_err());
        assert!(projection_tile_rows(1, CHECKPOINT_CHUNK_ELEMENTS + 1).is_err());
    }

    #[test]
    fn linear_projection_output_length_rejects_integer_overflow() {
        assert_eq!(checked_projection_output_len(3, 4), Ok(12));
        assert_eq!(
            checked_projection_output_len(usize::MAX, 2),
            Err("dense projection output size overflow".to_owned())
        );
    }

    #[test]
    fn linear_projection_rejects_a_row_larger_than_the_checkpoint_chunk() {
        assert_eq!(
            linear_projection_tile_rows(1, CHECKPOINT_CHUNK_ELEMENTS + 1),
            Err("one projection row exceeds the checkpoint chunk budget".to_owned())
        );
    }

    #[test]
    fn tiled_projection_scatter_preserves_token_major_output() {
        let mut output = vec![0i32; 2 * 5];

        scatter_projection_tile(&mut output, &[10, 11, 20, 21], 2, 5, 0, 2).unwrap();
        scatter_projection_tile(&mut output, &[12, 13, 22, 23], 2, 5, 2, 2).unwrap();
        scatter_projection_tile(&mut output, &[14, 24], 2, 5, 4, 1).unwrap();

        assert_eq!(output, [10, 11, 12, 13, 14, 20, 21, 22, 23, 24]);
    }

    #[test]
    fn tiled_projection_scatter_rejects_invalid_windows() {
        let mut output = vec![0i32; 2 * 4];

        assert!(scatter_projection_tile(&mut output, &[1, 2, 3], 2, 4, 0, 2).is_err());
        assert!(scatter_projection_tile(&mut output, &[1, 2, 3, 4], 2, 4, 3, 2).is_err());
        assert!(scatter_projection_tile(&mut output, &[1, 2, 3, 4], usize::MAX, 4, 0, 2).is_err());
    }
    #[test]
    fn gdn_commit_rejects_shape_mismatch_without_mutating_state() {
        let mut state = GdnState {
            conv_history: vec![1.0, 2.0],
            ssm_state: vec![3.0],
            committed_tokens: 7,
        };
        let before = state.clone();
        let result = commit_gdn_state(&mut state, vec![9.0], vec![8.0], &[true]);
        assert!(result.is_err());
        assert_eq!(state.conv_history, before.conv_history);
        assert_eq!(state.ssm_state, before.ssm_state);
        assert_eq!(state.committed_tokens, before.committed_tokens);
    }

    #[test]
    fn gdn_commit_rejects_counter_overflow_without_partial_mutation() {
        let mut state = GdnState {
            conv_history: vec![1.0],
            ssm_state: vec![2.0],
            committed_tokens: usize::MAX,
        };
        let before = state.clone();
        let result = commit_gdn_state(&mut state, vec![3.0], vec![4.0], &[true]);
        assert!(result.is_err());
        assert_eq!(state.conv_history, before.conv_history);
        assert_eq!(state.ssm_state, before.ssm_state);
        assert_eq!(state.committed_tokens, before.committed_tokens);
    }

    #[test]
    fn kv_commit_rejects_counter_overflow_without_partial_mutation() {
        let mut state = KvState {
            keys: Vec::new(),
            values: Vec::new(),
            tokens: usize::MAX,
        };
        let before = state.clone();
        let result = commit_kv_state(&mut state, &[3.0], &[4.0], 1, 1);
        assert_eq!(
            result,
            Err("attention cache token count overflow".to_owned())
        );
        assert_eq!(state.keys, before.keys);
        assert_eq!(state.values, before.values);
        assert_eq!(state.tokens, before.tokens);
    }

    #[test]
    fn kv_commit_rejects_inconsistent_key_value_rows_without_mutation() {
        let mut state = KvState {
            keys: vec![1.0, 2.0],
            values: vec![3.0, 4.0],
            tokens: 2,
        };
        let before = state.clone();
        let result = commit_kv_state(&mut state, &[5.0, 6.0], &[7.0], 1, 2);
        assert!(result.is_err());
        assert_eq!(state.keys, before.keys);
        assert_eq!(state.values, before.values);
        assert_eq!(state.tokens, before.tokens);
    }

    #[test]
    fn gdn_commit_updates_both_states_and_counts_only_valid_tokens() {
        let mut state = GdnState {
            conv_history: vec![1.0, 2.0],
            ssm_state: vec![3.0],
            committed_tokens: 4,
        };
        commit_gdn_state(&mut state, vec![5.0, 6.0], vec![7.0], &[true, false, true]).unwrap();
        assert_eq!(state.conv_history, [5.0, 6.0]);
        assert_eq!(state.ssm_state, [7.0]);
        assert_eq!(state.committed_tokens, 6);
    }

    #[test]
    fn kv_commit_appends_keys_values_and_token_count_atomically() {
        let mut state = KvState {
            keys: vec![1.0, 2.0],
            values: vec![3.0, 4.0],
            tokens: 1,
        };
        commit_kv_state(&mut state, &[5.0, 6.0], &[7.0, 8.0], 1, 2).unwrap();
        assert_eq!(state.keys, [1.0, 2.0, 5.0, 6.0]);
        assert_eq!(state.values, [3.0, 4.0, 7.0, 8.0]);
        assert_eq!(state.tokens, 2);
    }

    fn assert_backend_values_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} length");
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite()
                    && expected.is_finite()
                    && (actual - expected).abs() <= tolerance,
                "{label}[{index}] differs: CUDA={actual}, CPU={expected}, tolerance={tolerance}"
            );
        }
    }

    fn activation_values(activation: &crate::CloverActivation) -> Vec<f32> {
        activation
            .values()
            .iter()
            .map(|value| value.to_f32())
            .collect()
    }

    /// End-to-end differential for the integrated backend. This is deliberately
    /// ignored by ordinary CI: it requires a real CUDA device and exercises the
    /// GDN, full-attention/GQA, MoE, preview, causal commit, and prefix-cache path.
    #[test]
    #[ignore = "requires an explicitly provisioned CUDA device"]
    fn cuda_forward_preview_and_causal_match_cpu_on_synthetic_checkpoint() {
        use crate::synth_checkpoint::{tiny_clover_config, SynthCloverCheckpoint};
        use crate::{
            CloverAttentionDtype, CloverCheckpointInventory, CloverCpuBackend,
            CloverCpuBackendOptions, CloverGraph, CloverGraphBackend,
        };
        use claymore_memory::{EvictionPolicy, MemoryBudgets};
        use std::fs;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);
        let root: PathBuf = std::env::temp_dir().join(format!(
            "claymore-m11-6-cuda-forward-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();

        let config = tiny_clover_config();
        SynthCloverCheckpoint::new(&config).write(&root);

        let expert_bytes = (config.moe_intermediate_size * 2 * config.hidden_size
            + config.hidden_size * config.moe_intermediate_size)
            * 2;
        let shared_bytes = (3 * config.shared_expert_intermediate_size * config.hidden_size
            + config.hidden_size)
            * 2;
        let hard = expert_bytes as u64 * config.num_experts as u64 + shared_bytes as u64;
        let graph = CloverGraph::new(config.clone()).unwrap();
        for attention_dtype in [CloverAttentionDtype::F32, CloverAttentionDtype::SdpaBf16] {
            let cpu_inventory = CloverCheckpointInventory::inspect(&root).unwrap();
            let mut cpu = CloverCpuBackend::new(
                &config,
                cpu_inventory,
                CloverCpuBackendOptions {
                    expert_budgets: MemoryBudgets {
                        vram_soft_bytes: hard / 2,
                        vram_hard_bytes: hard,
                        host_bytes: hard,
                        pinned_host_bytes: hard,
                        expert_cache_target_bytes: hard,
                        expert_cache_max_bytes: hard,
                    },
                    eviction: EvictionPolicy::Lru,
                    cancellation: None,
                    attention_dtype,
                },
            )
            .unwrap();
            let cuda_inventory = CloverCheckpointInventory::inspect(&root).unwrap();
            let mut cuda = super::CloverCudaBackend::new(
                &config,
                cuda_inventory,
                super::CloverCudaBackendOptions {
                    budgets: MemoryBudgets {
                        vram_soft_bytes: 32 * 1024 * 1024,
                        vram_hard_bytes: 64 * 1024 * 1024,
                        host_bytes: 64 * 1024 * 1024,
                        pinned_host_bytes: 16 * 1024 * 1024,
                        expert_cache_target_bytes: 16 * 1024 * 1024,
                        expert_cache_max_bytes: 32 * 1024 * 1024,
                    },
                    attention_dtype,
                    ..super::CloverCudaBackendOptions::default()
                },
            )
            .unwrap();

            let preview_ids = [1, 2];
            let preview_valid = [true, false];
            let preview_positions = [0, 1];
            let cpu_preview = graph
                .forward_preview(
                    &mut cpu,
                    &preview_ids,
                    &preview_valid,
                    &[],
                    &preview_positions,
                )
                .unwrap();
            let cuda_preview = graph
                .forward_preview(
                    &mut cuda,
                    &preview_ids,
                    &preview_valid,
                    &[],
                    &preview_positions,
                )
                .unwrap();
            assert_backend_values_close(
                &activation_values(&cuda_preview.hidden),
                &activation_values(&cpu_preview.hidden),
                2.0e-2,
                "preview hidden",
            );
            assert_backend_values_close(
                cuda_preview.logits.as_deref().unwrap(),
                cpu_preview.logits.as_deref().unwrap(),
                2.0e-2,
                "preview logits",
            );
            assert_eq!(cuda_preview.routing, cpu_preview.routing);
            let first_cache_metrics = cuda.expert_cache_metrics();
            assert!(first_cache_metrics.loads > 0);
            assert!(first_cache_metrics.resident_experts > 0);
            assert!(first_cache_metrics.resident_bytes > 0);

            // Replaying the same preview must reuse routed and shared expert
            // weights rather than rereading their checkpoint ranges.
            let repeated_preview = graph
                .forward_preview(
                    &mut cuda,
                    &preview_ids,
                    &preview_valid,
                    &[],
                    &preview_positions,
                )
                .unwrap();
            assert_backend_values_close(
                &activation_values(&repeated_preview.hidden),
                &activation_values(&cuda_preview.hidden),
                2.0e-2,
                "repeated preview hidden",
            );
            let repeated_cache_metrics = cuda.expert_cache_metrics();
            assert!(repeated_cache_metrics.hits > first_cache_metrics.hits);
            assert_eq!(repeated_cache_metrics.loads, first_cache_metrics.loads);
            assert_eq!(
                repeated_cache_metrics.resident_bytes,
                first_cache_metrics.resident_bytes
            );
            assert_eq!(cuda.gdn_committed_tokens(0), 0);
            assert_eq!(cpu.gdn_committed_tokens(0), 0);
            assert_eq!(cuda.cached_kv_tokens(1), 0);
            assert_eq!(cpu.cached_kv_tokens(1), 0);
            assert!(cuda.gdn_conv_history(0).iter().all(|value| *value == 0.0));
            assert!(cuda.gdn_ssm_state(0).iter().all(|value| *value == 0.0));
            assert!(cpu.gdn_conv_history(0).iter().all(|value| *value == 0.0));
            assert!(cpu.gdn_ssm_state(0).iter().all(|value| *value == 0.0));
            let (cuda_preview_keys, cuda_preview_values) = cuda.kv_cache(1);
            let (cpu_preview_keys, cpu_preview_values) = cpu.kv_cache(1);
            assert!(cuda_preview_keys.is_empty() && cuda_preview_values.is_empty());
            assert!(cpu_preview_keys.is_empty() && cpu_preview_values.is_empty());

            let first_ids = [1, 2];
            let first_valid = [true, false];
            let first_positions = [0, 1];
            let cpu_first = graph
                .forward_causal(&mut cpu, &first_ids, &first_valid, &[], &first_positions)
                .unwrap();
            let cuda_first = graph
                .forward_causal(&mut cuda, &first_ids, &first_valid, &[], &first_positions)
                .unwrap();
            assert_backend_values_close(
                &activation_values(&cuda_first.hidden),
                &activation_values(&cpu_first.hidden),
                2.0e-2,
                "first causal hidden",
            );
            assert_eq!(cuda.gdn_committed_tokens(0), 1);
            assert_eq!(cuda.gdn_committed_tokens(0), cpu.gdn_committed_tokens(0));
            assert_eq!(cuda.cached_kv_tokens(1), 2);
            assert_eq!(cuda.cached_kv_tokens(1), cpu.cached_kv_tokens(1));
            assert_backend_values_close(
                cuda.gdn_conv_history(0),
                cpu.gdn_conv_history(0),
                2.0e-2,
                "GDN convolution history",
            );
            assert_backend_values_close(
                cuda.gdn_ssm_state(0),
                cpu.gdn_ssm_state(0),
                2.0e-2,
                "GDN recurrent state",
            );
            let (cuda_keys, cuda_values) = cuda.kv_cache(1);
            let (cpu_keys, cpu_values) = cpu.kv_cache(1);
            assert_backend_values_close(cuda_keys, cpu_keys, 2.0e-2, "KV keys");
            assert_backend_values_close(cuda_values, cpu_values, 2.0e-2, "KV values");

            let next_ids = [3];
            let next_valid = [true];
            let next_prefix_valid = [true, false];
            let next_positions = [2];
            let cpu_next = graph
                .forward_causal(
                    &mut cpu,
                    &next_ids,
                    &next_valid,
                    &next_prefix_valid,
                    &next_positions,
                )
                .unwrap();
            let cuda_next = graph
                .forward_causal(
                    &mut cuda,
                    &next_ids,
                    &next_valid,
                    &next_prefix_valid,
                    &next_positions,
                )
                .unwrap();
            assert_backend_values_close(
                &activation_values(&cuda_next.hidden),
                &activation_values(&cpu_next.hidden),
                2.0e-2,
                "continued causal hidden",
            );
            assert_eq!(cuda.gdn_committed_tokens(0), 2);
            assert_eq!(cuda.gdn_committed_tokens(0), cpu.gdn_committed_tokens(0));
            assert_eq!(cuda.cached_kv_tokens(1), 3);
            assert_eq!(cuda.cached_kv_tokens(1), cpu.cached_kv_tokens(1));
            let (cuda_keys, cuda_values) = cuda.kv_cache(1);
            let (cpu_keys, cpu_values) = cpu.kv_cache(1);
            assert_backend_values_close(cuda_keys, cpu_keys, 2.0e-2, "continued KV keys");
            assert_backend_values_close(cuda_values, cpu_values, 2.0e-2, "continued KV values");

            let before_reset = cuda.expert_cache_metrics();
            assert!(before_reset.hits > 0);
            assert!(before_reset.loads > 0);
            CloverGraphBackend::reset_session(&mut cuda).unwrap();
            let after_reset = cuda.expert_cache_metrics();
            assert_eq!(after_reset.resident_experts, 0);
            assert_eq!(after_reset.resident_bytes, 0);
            assert_eq!(cuda.gdn_committed_tokens(0), 0);
            assert_eq!(cuda.cached_kv_tokens(1), 0);

            drop(cuda);
            drop(cpu);
        }
        fs::remove_dir_all(root).unwrap();
    }
}
