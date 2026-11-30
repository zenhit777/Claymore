//! The real Clover strategy on the request plane.
//!
//! [`CloverRequestStrategy`] implements `claymore_runtime::GenerationStrategy`
//! and performs real Clover model work through `claymore-model-clover`: for
//! every declared routed expert of a request it builds the real byte-range
//! chunk tasks from the real [`CloverLoadPlan`] of the (synthetic) checkpoint
//! and drives them to residency through the shared
//! [`CloverExpertCache`]`<CpuDevice>`. The request output is a typed summary
//! (counts + bytes), never tensor payloads.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use claymore_device::CpuDevice;
use claymore_model_clover::{
    CloverExpertCache, CloverExpertGeometry, CloverExpertLoadRequest, CloverGraph, CloverLoadPlan,
};
use claymore_runtime::{ExecutionContext, GenerationStrategy, RequestInput, RequestOutput};
use serde::{Deserialize, Serialize};

use crate::CloverHostError;

/// Typed summary returned by every admission request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloverAdmissionSummary {
    /// Experts declared by the request payload.
    pub declared_experts: usize,
    /// Distinct (layer, expert) allocations resident after the request.
    pub admitted_experts: usize,
    /// Real byte-range chunk tasks built from the checkpoint load plan.
    pub chunk_tasks: usize,
    /// Bytes those chunk tasks move.
    pub planned_bytes: u64,
    /// Expert residency cache hits observed during this request.
    pub cache_hits: u64,
    /// Expert residency cache misses observed during this request.
    pub cache_misses: u64,
    /// Bytes actually transferred during this request.
    pub bytes_transferred: u64,
}

impl CloverAdmissionSummary {
    pub fn encode(&self) -> Vec<u8> {
        // Serialization of this plain structure cannot fail.
        serde_json::to_vec(self).expect("summary serialization")
    }

    pub fn decode(payload: &[u8]) -> Result<Self, CloverHostError> {
        serde_json::from_slice(payload).map_err(|error| {
            CloverHostError::Payload(format!("admission summary is not valid JSON: {error}"))
        })
    }
}

/// Encodes one admission request: a layer and its declared routed experts.
/// Layout: `layer` as little-endian `u32`, then one little-endian `u32` per
/// expert id.
pub fn encode_admission_request(layer: usize, experts: &[usize]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + 4 * experts.len());
    payload.extend_from_slice(&(layer as u32).to_le_bytes());
    for expert in experts {
        payload.extend_from_slice(&(*expert as u32).to_le_bytes());
    }
    payload
}

/// Decodes [`encode_admission_request`].
pub fn decode_admission_request(payload: &[u8]) -> Result<(usize, Vec<usize>), CloverHostError> {
    if payload.len() < 4 || payload.len() % 4 != 0 {
        return Err(CloverHostError::Payload(format!(
            "admission payload must be a u32 layer followed by u32 expert ids, got {} bytes",
            payload.len()
        )));
    }
    let read_u32 = |chunk: &[u8]| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    let layer = usize::try_from(read_u32(&payload[0..4]))
        .map_err(|_| CloverHostError::Payload("layer id does not fit usize".to_owned()))?;
    let mut experts = Vec::with_capacity(payload.len() / 4 - 1);
    for chunk in payload[4..].chunks_exact(4) {
        experts
            .push(usize::try_from(read_u32(chunk)).map_err(|_| {
                CloverHostError::Payload("expert id does not fit usize".to_owned())
            })?);
    }
    Ok((layer, experts))
}

/// Clover's real residency-admission strategy on the shared request plane.
///
/// The strategy and the host share the expert cache through
/// `Rc<RefCell<CloverExpertCache<CpuDevice>>>`. The borrow of the cache is
/// taken only inside `execute`, around real cache work; it is never held
/// across a scheduler call.
pub struct CloverRequestStrategy {
    /// Shared Clover graph: the strategy uses its validated configuration
    /// (expert geometry) for every real load-plan operation.
    graph: CloverGraph,
    cache: Rc<RefCell<CloverExpertCache<CpuDevice>>>,
    checkpoint_root: PathBuf,
    load_plan: CloverLoadPlan,
    /// Monotonic memory tick handed to the shared cache. It is **shared with
    /// every other user of the same cache** (the host's transfer/prefetch
    /// queue): the cache's memory manager refuses a tick that moves
    /// backwards, so a per-component counter would break as soon as two
    /// components interleave their loads.
    tick: Rc<Cell<u64>>,
}

impl CloverRequestStrategy {
    pub fn new(
        graph: CloverGraph,
        cache: Rc<RefCell<CloverExpertCache<CpuDevice>>>,
        checkpoint_root: impl AsRef<Path>,
        load_plan: CloverLoadPlan,
        tick: Rc<Cell<u64>>,
    ) -> Self {
        Self {
            graph,
            cache,
            checkpoint_root: checkpoint_root.as_ref().to_path_buf(),
            load_plan,
            tick,
        }
    }

    pub fn graph(&self) -> &CloverGraph {
        &self.graph
    }

    fn admit(&mut self, layer: usize, experts: &[usize]) -> Result<CloverAdmissionSummary, String> {
        let config = self.graph.config();
        let geometry = CloverExpertGeometry::from_config(config);
        let mut cache = self.cache.borrow_mut();
        let metrics_before = cache.metrics();
        let mut chunk_tasks = 0_usize;
        let mut planned_bytes = 0_u64;
        let mut admitted = 0_usize;
        for &expert in experts {
            // Real byte-range chunk tasks from the real load plan: this is the
            // same descriptor set the transfer queue executes.
            let tasks = CloverExpertCache::<CpuDevice>::load_tasks(
                &self.load_plan,
                layer,
                expert,
                config.num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
            )
            .map_err(|error| error.to_string())?;
            chunk_tasks += tasks.len();
            planned_bytes += tasks
                .iter()
                .map(|task| task.length_bytes as u64)
                .sum::<u64>();
            self.tick.set(self.tick.get().saturating_add(1));
            let tick = self.tick.get();
            cache
                .ensure_resident(CloverExpertLoadRequest {
                    checkpoint_root: &self.checkpoint_root,
                    plan: &self.load_plan,
                    layer,
                    expert,
                    geometry,
                    tick,
                })
                .map_err(|error| error.to_string())?;
            admitted += 1;
        }
        let metrics_after = cache.metrics();
        Ok(CloverAdmissionSummary {
            declared_experts: experts.len(),
            admitted_experts: admitted,
            chunk_tasks,
            planned_bytes,
            cache_hits: metrics_after.cache_hits - metrics_before.cache_hits,
            cache_misses: metrics_after.cache_misses - metrics_before.cache_misses,
            bytes_transferred: metrics_after.bytes_transferred - metrics_before.bytes_transferred,
        })
    }
}

impl GenerationStrategy for CloverRequestStrategy {
    fn execute(
        &mut self,
        context: &mut ExecutionContext<'_>,
        input: &RequestInput,
    ) -> Result<RequestOutput, String> {
        context
            .check_cancelled()
            .map_err(|error| error.to_string())?;
        let (layer, experts) =
            decode_admission_request(&input.payload).map_err(|error| error.to_string())?;
        if experts.is_empty() {
            return Err("admission request declares no expert".to_owned());
        }
        if let Some(&out_of_range) = experts
            .iter()
            .find(|&&e| e >= self.graph.config().num_experts)
        {
            return Err(format!(
                "declared expert {out_of_range} is outside the configured expert count {}",
                self.graph.config().num_experts
            ));
        }
        if layer >= self.graph.config().num_hidden_layers {
            return Err(format!(
                "declared layer {layer} is outside the configured layer count {}",
                self.graph.config().num_hidden_layers
            ));
        }
        // The cache borrow is taken and released strictly inside `admit`;
        // nothing here touches the scheduler while the cache is borrowed.
        let summary = self.admit(layer, &experts)?;
        Ok(RequestOutput::new(summary.encode()))
    }
}
