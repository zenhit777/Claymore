//! CUDA-backed allocation execution for the host-side memory policy.
//!
//! This adapter is opt-in. Policy tests remain hardware-independent. Every
//! asynchronous transfer is associated with a real CUDA event; allocations
//! touched by unfinished transfers remain non-evictable until synchronization.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::{
    AdmissionPlan, Allocation, EvictionPolicy, MemoryBudgets, MemoryError, MemoryOrchestrator,
    MemorySnapshot,
};
use claymore_core::MemoryTier;
use claymore_cuda::{
    CudaComputeEngine, CudaDeviceBuffer, CudaDriver, CudaError, CudaEvent, CudaStream,
    PinnedHostBuffer,
};
use claymore_device::DType;
use claymore_tensor::{OpError, TensorOp};

const IN_FLIGHT: u64 = crate::lifecycle::IN_FLIGHT_TICK;
static NEXT_TRANSFER_ID: AtomicU64 = AtomicU64::new(1);

/// Deterministic, test-only fault injection for `launch_tensor_op`. It is
/// compiled out of every non-test build; production behavior is unchanged.
/// Thread-local state keeps parallel unit tests independent.
#[cfg(test)]
mod launch_faults {
    use std::cell::RefCell;

    #[derive(Debug, Default, Clone, Copy)]
    pub struct Faults {
        pub create_event_code: Option<i32>,
        pub launch_code: Option<i32>,
        pub record_code: Option<i32>,
        pub stream_sync_code: Option<i32>,
        pub fail_guard_at: Option<usize>,
    }

    thread_local! {
        static FAULTS: RefCell<Faults> = const {
            RefCell::new(Faults {
                create_event_code: None,
                launch_code: None,
                record_code: None,
                stream_sync_code: None,
                fail_guard_at: None,
            })
        };
    }

    pub fn current() -> Faults {
        FAULTS.with(|faults| *faults.borrow())
    }

    pub fn set(faults: Faults) {
        FAULTS.with(|cell| *cell.borrow_mut() = faults);
    }

    pub fn reset() {
        set(Faults::default());
    }
}

#[cfg(test)]
fn injected_driver_error(operation: &'static str, code: i32) -> CudaError {
    CudaError::Driver { operation, code }
}

fn allocate_transfer_id() -> Result<u64, CudaMemoryError> {
    let mut current = NEXT_TRANSFER_ID.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .ok_or(CudaMemoryError::TransferIdExhausted)?;
        match NEXT_TRANSFER_ID.compare_exchange_weak(
            current,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(current),
            Err(observed) => current = observed,
        }
    }
}

fn validate_monotonic_tick(previous: Option<u64>, provided: u64) -> Result<(), CudaMemoryError> {
    if let Some((previous, provided)) = crate::lifecycle::backwards_tick(previous, provided) {
        return Err(CudaMemoryError::NonMonotonicTick { previous, provided });
    }
    Ok(())
}

fn ensure_release_safe(id: &str, safe_after_tick: u64, tick: u64) -> Result<(), CudaMemoryError> {
    if !crate::lifecycle::release_is_safe(safe_after_tick, tick) {
        return Err(MemoryError::AllocationBusy(id.to_owned()).into());
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum CudaMemoryError {
    #[error(transparent)]
    Policy(#[from] MemoryError),
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error("allocation {0} does not exist")]
    UnknownAllocation(String),
    #[error("allocation {0} has the wrong memory tier")]
    WrongTier(String),
    #[error("allocation size must be greater than zero")]
    ZeroSizedAllocation,
    #[error("byte range {offset}..{end} exceeds pinned buffer capacity {capacity}")]
    BufferRangeOutOfBounds {
        offset: usize,
        end: usize,
        capacity: usize,
    },
    #[error("CUDA reports only {free} free bytes; {requested} bytes were requested")]
    InsufficientDeviceMemory { requested: u64, free: u64 },
    #[error("logical tick moved backwards: previous {previous}, provided {provided}")]
    NonMonotonicTick { previous: u64, provided: u64 },
    #[error("CUDA memory manager is poisoned after an uncertain transfer synchronization failure")]
    ManagerPoisoned,
    #[error("CUDA transfer token identifier space exhausted")]
    TransferIdExhausted,
    #[error("CUDA transfer token {0} is not owned by this manager")]
    UnknownTransferToken(u64),
    #[error(transparent)]
    Tensor(#[from] claymore_tensor::OpError),
    #[error("tensor launch inputs do not match the operation descriptor")]
    TensorInputMismatch,
    #[error("compute output allocation {0} aliases a read-only input")]
    OutputAliasesInput(String),
    #[error("compute output allocation is missing from the VRAM map")]
    ComputeOutputMissing,
}

/// Enforces the tensor contract that inputs are read-only and the output
/// belongs to a fresh allocation. Input/input aliasing remains valid because
/// every input is read-only; only output/input aliasing is forbidden.
fn validate_fresh_output_allocation(
    input_ids: &[&str],
    output_id: &str,
) -> Result<(), CudaMemoryError> {
    if input_ids.contains(&output_id) {
        return Err(CudaMemoryError::OutputAliasesInput(output_id.to_owned()));
    }
    Ok(())
}

/// Private operation boundary for event lifecycle. Production delegates to
/// CUDA Driver API handles; tests inject deterministic event outcomes without
/// constructing or submitting fabricated handles to a real driver.
trait CudaEventOps {
    fn is_complete(&self) -> Result<bool, CudaError>;
    fn synchronize(&self) -> Result<(), CudaError>;
}

impl CudaEventOps for CudaEvent {
    fn is_complete(&self) -> Result<bool, CudaError> {
        CudaEvent::is_complete(self)
    }
    fn synchronize(&self) -> Result<(), CudaError> {
        CudaEvent::synchronize(self)
    }
}

trait CudaStreamOps {
    fn synchronize(&self) -> Result<(), CudaError>;
}
impl CudaStreamOps for CudaStream {
    fn synchronize(&self) -> Result<(), CudaError> {
        CudaStream::synchronize(self)
    }
}

trait CudaBufferRelease {
    fn release(&mut self) -> Result<(), CudaError>;
}
impl CudaBufferRelease for CudaDeviceBuffer {
    fn release(&mut self) -> Result<(), CudaError> {
        // SAFETY: callers synchronize every event that may reference this buffer.
        unsafe { self.free() }
    }
}
impl CudaBufferRelease for PinnedHostBuffer {
    fn release(&mut self) -> Result<(), CudaError> {
        // SAFETY: callers synchronize every event that may reference this buffer.
        unsafe { self.free() }
    }
}

struct PendingTransfer<E> {
    id: u64,
    allocation_ids: Vec<String>,
    event: E,
    completed: Arc<AtomicBool>,
}

/// State shared by the production CUDA manager and deterministic manager-level
/// tests. Keeping policy and pending events together prevents tests from
/// validating helper functions while bypassing the manager's transfer state.
struct CudaTransferTracker<E> {
    policy: MemoryOrchestrator,
    pending: Vec<PendingTransfer<E>>,
}

impl<E: CudaEventOps> CudaTransferTracker<E> {
    fn poll(&mut self, tick: u64) -> Result<usize, CudaMemoryError> {
        poll_pending_transfers(&mut self.policy, &mut self.pending, tick)
    }

    fn wait_for_allocation(&mut self, id: &str, tick: u64) -> Result<(), CudaMemoryError> {
        wait_for_pending_allocation(&mut self.policy, &mut self.pending, id, tick)
    }

    fn wait_for_allocations(&mut self, ids: &[&str], tick: u64) -> Result<(), CudaMemoryError> {
        for id in ids {
            self.wait_for_allocation(id, tick)?;
        }
        Ok(())
    }

    fn plan_admission(
        &mut self,
        tier: MemoryTier,
        bytes: u64,
        tick: u64,
    ) -> Result<AdmissionPlan, CudaMemoryError> {
        plan_admission_after_poll(&mut self.policy, &mut self.pending, tier, bytes, tick)
    }
}

fn poll_pending_transfers<E: CudaEventOps>(
    policy: &mut MemoryOrchestrator,
    pending: &mut Vec<PendingTransfer<E>>,
    tick: u64,
) -> Result<usize, CudaMemoryError> {
    let mut retired = 0;
    let mut index = 0;
    while index < pending.len() {
        if !pending[index].event.is_complete()? {
            index += 1;
            continue;
        }
        let ids = pending[index].allocation_ids.clone();
        for completed_id in &ids {
            let still_in_flight = pending.iter().enumerate().any(|(pending_index, transfer)| {
                pending_index != index
                    && transfer
                        .allocation_ids
                        .iter()
                        .any(|pending_id| pending_id == completed_id)
            });
            if !still_in_flight {
                policy.mark_in_flight_until(completed_id, tick)?;
            }
        }
        let transfer = pending.remove(index);
        transfer.completed.store(true, Ordering::Release);
        retired += 1;
    }
    Ok(retired)
}

fn plan_admission_after_poll<E: CudaEventOps>(
    policy: &mut MemoryOrchestrator,
    pending: &mut Vec<PendingTransfer<E>>,
    tier: MemoryTier,
    bytes: u64,
    tick: u64,
) -> Result<AdmissionPlan, CudaMemoryError> {
    // This ordering is the fail-closed contract used by CudaMemoryManager::make_room.
    poll_pending_transfers(policy, pending, tick)?;
    Ok(policy.plan_admission(tier, bytes, tick)?)
}

fn wait_for_pending_allocation<E: CudaEventOps>(
    policy: &mut MemoryOrchestrator,
    pending: &mut Vec<PendingTransfer<E>>,
    id: &str,
    tick: u64,
) -> Result<(), CudaMemoryError> {
    let mut index = 0;
    while index < pending.len() {
        if pending[index]
            .allocation_ids
            .iter()
            .any(|candidate| candidate == id)
        {
            pending[index].event.synchronize()?;
            let transfer = pending.remove(index);
            transfer.completed.store(true, Ordering::Release);
            for completed_id in transfer.allocation_ids {
                let still_in_flight = pending.iter().any(|other| {
                    other
                        .allocation_ids
                        .iter()
                        .any(|pending_id| pending_id == &completed_id)
                });
                if !still_in_flight {
                    policy.mark_in_flight_until(&completed_id, tick)?;
                }
            }
        } else {
            index += 1;
        }
    }
    Ok(())
}

fn synchronize_stream<S: CudaStreamOps>(stream: &S) -> Result<(), CudaError> {
    stream.synchronize()
}

/// Attempt both stream synchronizations during shutdown. Do not short-circuit:
/// a failure on the transfer stream says nothing about whether compute work
/// can be drained, and vice versa.
fn synchronize_shutdown_streams<T: CudaStreamOps, C: CudaStreamOps>(
    transfer_stream: &T,
    compute_stream: &C,
) -> bool {
    let transfer_result = synchronize_stream(transfer_stream);
    let compute_result = synchronize_stream(compute_stream);
    transfer_result.is_ok() && compute_result.is_ok()
}

/// Recover a failed synchronous router preflight without freeing pinned memory
/// while a possibly-enqueued D2H copy can still reference it.
///
/// The temporary pinned owner stays in the manager's pinned map until its
/// release is fully confirmed through `release_owned`; this helper never holds
/// or drops the owner, so a failed driver free cannot lose it.
///
/// If stream quiescence cannot be proven, fail closed: poison the manager,
/// retain the source allocation's in-flight guard, and leave the staging owner
/// untouched in the map — neither a driver free nor the buffer's `Drop` may
/// run while the DMA may still use it, and shutdown leaks retained buffers
/// whose release was never confirmed.
struct RouterPreflightRecovery<'a> {
    staging_id: &'a str,
    logits_id: &'a str,
    policy: &'a mut MemoryOrchestrator,
    poisoned: &'a mut bool,
    tick: u64,
}

fn recover_router_preflight_failure<S: CudaStreamOps, B: CudaBufferRelease>(
    stream: &S,
    staging_owners: &mut HashMap<String, B>,
    recovery: RouterPreflightRecovery<'_>,
    original_error: CudaError,
) -> CudaMemoryError {
    match synchronize_stream(stream) {
        Ok(()) => match release_owned(
            staging_owners,
            recovery.policy,
            recovery.staging_id,
            recovery.tick,
        ) {
            Ok(_) => original_error.into(),
            Err(error) => error,
        },
        Err(sync_error) => {
            *recovery.poisoned = true;
            if recovery.policy.allocation(recovery.logits_id).is_some() {
                let _ = recovery
                    .policy
                    .mark_in_flight_until(recovery.logits_id, IN_FLIGHT);
            }
            if recovery.policy.allocation(recovery.staging_id).is_some() {
                let _ = recovery
                    .policy
                    .mark_in_flight_until(recovery.staging_id, IN_FLIGHT);
            }
            // The DMA may still reference this host allocation. The owner
            // stays in the pinned map so its `Drop` cannot run; freeing or
            // dropping it here would permit a DMA use-after-free.
            sync_error.into()
        }
    }
}

/// Recover the temporary D2H staging allocation used by GatherRows preflight.
///
/// The copy may have been enqueued even when submission, event creation,
/// recording, or synchronization reports an error. The temporary pinned owner
/// stays in the manager's pinned map until its release is fully confirmed
/// through `release_owned`; this helper never holds or drops the owner.
///
/// If stream quiescence cannot be proven, fail closed: poison the manager,
/// retain the source allocation's in-flight guard, and leave the staging owner
/// untouched in the map — neither a driver free nor the buffer's `Drop` may
/// run while the DMA may still use it, and shutdown leaks retained buffers
/// whose release was never confirmed.
struct GatherPreflightRecovery<'a> {
    staging_id: &'a str,
    indices_id: &'a str,
    policy: &'a mut MemoryOrchestrator,
    poisoned: &'a mut bool,
    tick: u64,
}

fn recover_gather_indices_preflight_failure<S: CudaStreamOps, B: CudaBufferRelease>(
    stream: &S,
    staging_owners: &mut HashMap<String, B>,
    recovery: GatherPreflightRecovery<'_>,
    original_error: CudaError,
) -> CudaMemoryError {
    match synchronize_stream(stream) {
        Ok(()) => match release_owned(
            staging_owners,
            recovery.policy,
            recovery.staging_id,
            recovery.tick,
        ) {
            Ok(_) => original_error.into(),
            Err(error) => error,
        },
        Err(sync_error) => {
            *recovery.poisoned = true;
            if recovery.policy.allocation(recovery.indices_id).is_some() {
                let _ = recovery
                    .policy
                    .mark_in_flight_until(recovery.indices_id, IN_FLIGHT);
            }
            if recovery.policy.allocation(recovery.staging_id).is_some() {
                let _ = recovery
                    .policy
                    .mark_in_flight_until(recovery.staging_id, IN_FLIGHT);
            }
            // The DMA may still reference this host allocation. The owner
            // stays in the pinned map so its `Drop` cannot run; freeing or
            // dropping it here would permit a DMA use-after-free.
            sync_error.into()
        }
    }
}

/// The compute-stream synchronization used by tensor-launch recovery. The
/// injected failure simulates a driver that cannot confirm stream quiescence.
fn synchronize_compute_stream<S: CudaStreamOps>(stream: &S) -> Result<(), CudaError> {
    #[cfg(test)]
    if let Some(code) = launch_faults::current().stream_sync_code {
        return Err(injected_driver_error("cuStreamSynchronize", code));
    }
    synchronize_stream(stream)
}

/// Encodes the explicit activation rounding precision for the Clover GDN
/// kernels: 0 = FP32, 1 = BF16. The tensor storage dtype of every GDN slot is
/// FP32; this code is the only carrier of the rounding contract, so it can
/// never be inferred (or defaulted) from the tensors themselves.
fn gdn_output_dtype_code(dtype: &claymore_tensor::GdnOutputDType) -> i32 {
    match dtype {
        claymore_tensor::GdnOutputDType::F32 => 0,
        claymore_tensor::GdnOutputDType::BF16 => 1,
    }
}

/// Install one in-flight guard. `index` allows fault injection to fail partway
/// through a multi-allocation launch.
fn mark_launch_guard(
    policy: &mut MemoryOrchestrator,
    id: &str,
    safe_after_tick: u64,
    _index: usize,
) -> Result<(), MemoryError> {
    #[cfg(test)]
    if launch_faults::current().fail_guard_at == Some(_index) {
        return Err(MemoryError::AllocationNotFound(id.to_owned()));
    }
    policy.mark_in_flight_until(id, safe_after_tick)
}

/// Single recovery boundary for every post-submission tensor-launch failure.
///
/// On a recoverable failure the compute stream is synchronized, the guards
/// installed so far are lifted to `tick`, and the original error is returned:
/// no allocation stays in flight. If synchronization cannot be confirmed, the
/// manager is poisoned and every allocation touched by the launch is pinned at
/// `IN_FLIGHT`, so nothing that the GPU may still be using can be released.
#[allow(clippy::too_many_arguments)]
fn recover_launch_failure<S: CudaStreamOps, E>(
    original: CudaMemoryError,
    allocation_ids: &[String],
    guarded: &[String],
    pending: &[PendingTransfer<E>],
    stream: &S,
    policy: &mut MemoryOrchestrator,
    tick: u64,
    poisoned: &mut bool,
) -> CudaMemoryError {
    match synchronize_compute_stream(stream) {
        Ok(()) => {
            for id in guarded {
                // A successful compute-stream sync only proves that work on
                // that stream is quiescent. Another tracked transfer may still
                // reference the same allocation (for example H2D/D2H on the
                // dedicated transfer stream), so preserve its guard until the
                // shared pending-work tracker retires that event.
                let still_in_flight = pending.iter().any(|transfer| {
                    transfer
                        .allocation_ids
                        .iter()
                        .any(|pending_id| pending_id == id)
                });
                if still_in_flight {
                    continue;
                }
                if let Err(error) = policy.mark_in_flight_until(id, tick) {
                    // Lifting a guard failed; fail closed instead of allowing                    // an uncertain allocation to become evictable.
                    *poisoned = true;
                    for id in allocation_ids {
                        let _ = policy.mark_in_flight_until(id, IN_FLIGHT);
                    }
                    return error.into();
                }
            }
            original
        }
        Err(sync_error) => {
            *poisoned = true;
            for id in allocation_ids {
                let _ = policy.mark_in_flight_until(id, IN_FLIGHT);
            }
            sync_error.into()
        }
    }
}

/// Recover an asynchronous copy submission error before returning ownership.
fn recover_transfer_submission_failure<S: CudaStreamOps>(
    stream: &S,
    allocation_ids: &[String],
    policy: &mut MemoryOrchestrator,
    poisoned: &mut bool,
    original_error: CudaError,
) -> CudaMemoryError {
    match synchronize_stream(stream) {
        Ok(()) => original_error.into(),
        Err(sync_error) => {
            *poisoned = true;
            for id in allocation_ids {
                let _ = policy.mark_in_flight_until(id, IN_FLIGHT);
            }
            sync_error.into()
        }
    }
}

/// Register a submitted transfer before installing its allocation guards.
///
/// If guard installation fails partway through, the pending event is already
/// owned by the manager. A successful stream synchronization retires that
/// event and lifts only guards not shared with other pending work. If
/// synchronization fails, the event remains tracked and every touched
/// allocation is pinned while the manager is poisoned.
fn register_transfer_with_guards<S: CudaStreamOps, E>(
    pending: &mut Vec<PendingTransfer<E>>,
    transfer: PendingTransfer<E>,
    stream: &S,
    policy: &mut MemoryOrchestrator,
    tick: u64,
    poisoned: &mut bool,
) -> Result<(), CudaMemoryError> {
    let transfer_id = transfer.id;
    let allocation_ids = transfer.allocation_ids.clone();
    pending.push(transfer);

    for (index, id) in allocation_ids.iter().enumerate() {
        if let Err(original_error) = mark_launch_guard(policy, id, IN_FLIGHT, index) {
            match synchronize_stream(stream) {
                Ok(()) => {
                    let position = pending
                        .iter()
                        .position(|item| item.id == transfer_id)
                        .expect("newly registered transfer remains pending");
                    let retired = pending.remove(position);
                    retired.completed.store(true, Ordering::Release);

                    for completed_id in &allocation_ids {
                        let still_in_flight = pending.iter().any(|other| {
                            other
                                .allocation_ids
                                .iter()
                                .any(|pending_id| pending_id == completed_id)
                        });
                        if !still_in_flight {
                            if let Err(error) = policy.mark_in_flight_until(completed_id, tick) {
                                *poisoned = true;
                                for id in &allocation_ids {
                                    let _ = policy.mark_in_flight_until(id, IN_FLIGHT);
                                }
                                return Err(error.into());
                            }
                        }
                    }
                    return Err(original_error.into());
                }
                Err(sync_error) => {
                    *poisoned = true;
                    for touched_id in &allocation_ids {
                        let _ = policy.mark_in_flight_until(touched_id, IN_FLIGHT);
                    }
                    return Err(sync_error.into());
                }
            }
        }
    }
    Ok(())
}

fn release_and_confirm<B: CudaBufferRelease>(
    buffer: &mut B,
    policy: &mut MemoryOrchestrator,
    id: &str,
    tick: u64,
) -> Result<Allocation, CudaMemoryError> {
    buffer.release()?;
    Ok(policy.confirm_owner_release(id, tick)?)
}

/// Release the physical owner recorded in `owners` for `id` and remove it from
/// the map only after both the driver release and the policy confirmation
/// succeeded. If either step fails, the owner stays in the map: a policy
/// accounting entry and its physical owner are never separated, so a retry can
/// still reach the live buffer and eviction never observes a counted
/// allocation without an owner. `PinnedHostBuffer::free` and
/// `CudaDeviceBuffer::free` are idempotent after a successful free, so the
/// retry converges even when only the confirmation step failed.
fn release_owned<B: CudaBufferRelease>(
    owners: &mut HashMap<String, B>,
    policy: &mut MemoryOrchestrator,
    id: &str,
    tick: u64,
) -> Result<Allocation, CudaMemoryError> {
    let buffer = owners
        .get_mut(id)
        .ok_or_else(|| CudaMemoryError::UnknownAllocation(id.to_owned()))?;
    let allocation = release_and_confirm(buffer, policy, id, tick)?;
    owners.remove(id);
    Ok(allocation)
}

#[derive(Debug, Clone)]
pub struct TransferToken {
    manager_id: u64,
    id: u64,
    allocation_ids: Vec<String>,
    completed: Arc<AtomicBool>,
}

impl TransferToken {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn allocation_ids(&self) -> &[String] {
        &self.allocation_ids
    }
}

pub struct CudaMemoryManager {
    manager_id: u64,
    driver: CudaDriver,
    transfer_stream: CudaStream,
    /// The single compute stream reserved by the hardware profile. It is kept
    /// separate from the DMA stream so kernel work never uses the legacy
    /// default stream and never implicitly synchronizes with transfers.
    compute_stream: CudaStream,
    compute_engine: CudaComputeEngine,
    transfers: CudaTransferTracker<CudaEvent>,
    device: HashMap<String, CudaDeviceBuffer>,
    pinned: HashMap<String, PinnedHostBuffer>,
    last_tick: Option<u64>,
    poisoned: bool,
}

fn rowwise_launch_dimensions(shape: &[usize], numel: usize) -> Result<(usize, usize), OpError> {
    let width = shape.last().copied().ok_or(OpError::InvalidRank)?;
    if width == 0 || numel % width != 0 {
        return Err(OpError::ShapeMismatch);
    }
    Ok((numel / width, width))
}
fn router_logits_window_len(
    allocation_len: usize,
    offset_bytes: usize,
    rows: usize,
    experts: usize,
) -> Result<usize, OpError> {
    let elements = rows.checked_mul(experts).ok_or(OpError::ShapeMismatch)?;
    let byte_len = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(OpError::ShapeMismatch)?;
    let end = offset_bytes
        .checked_add(byte_len)
        .ok_or(OpError::ShapeMismatch)?;
    if offset_bytes % std::mem::align_of::<f32>() != 0 || end > allocation_len {
        return Err(OpError::ShapeMismatch);
    }
    Ok(byte_len)
}

fn validate_router_logits_bytes(
    bytes: &[u8],
    offset_bytes: usize,
    rows: usize,
    experts: usize,
) -> Result<(), OpError> {
    router_logits_window_len(bytes.len(), offset_bytes, rows, experts)?;

    for token in 0..rows {
        for expert in 0..experts {
            let index = token * experts + expert;
            let start = offset_bytes + index * std::mem::size_of::<f32>();
            let value = f32::from_ne_bytes(
                bytes[start..start + 4]
                    .try_into()
                    .expect("validated four-byte router logit"),
            );
            if !value.is_finite() {
                return Err(OpError::InvalidRouterLogit { token, expert });
            }
        }
    }
    Ok(())
}

impl CudaMemoryManager {
    pub fn new(
        ordinal: u32,
        budgets: MemoryBudgets,
        eviction: EvictionPolicy,
    ) -> Result<Self, CudaMemoryError> {
        let manager_id = allocate_transfer_id()?;
        let driver = CudaDriver::new(ordinal)?;
        let transfer_stream = driver.create_stream()?;
        let compute_stream = driver.create_stream()?;
        let compute_engine = driver.create_compute_engine()?;
        let policy = MemoryOrchestrator::new(budgets, eviction)?;
        Ok(Self {
            manager_id,
            driver,
            transfer_stream,
            compute_stream,
            compute_engine,
            transfers: CudaTransferTracker {
                policy,
                pending: Vec::new(),
            },
            device: HashMap::new(),
            pinned: HashMap::new(),
            last_tick: None,
            poisoned: false,
        })
    }

    /// Enforce one monotonic logical clock for every operation on this manager.
    fn advance_tick(&mut self, tick: u64) -> Result<(), CudaMemoryError> {
        if self.poisoned {
            return Err(CudaMemoryError::ManagerPoisoned);
        }
        validate_monotonic_tick(self.last_tick, tick)?;
        self.last_tick = Some(tick);
        Ok(())
    }

    pub fn device_info(&self) -> &claymore_cuda::CudaDeviceInfo {
        self.driver.device_info()
    }

    pub fn snapshot(
        &self,
        host_total_bytes: u64,
        host_available_bytes: u64,
    ) -> Result<MemorySnapshot, CudaMemoryError> {
        let (vram_free_bytes, vram_total_bytes) = self.driver.memory_info()?;
        let snapshot = MemorySnapshot {
            vram_total_bytes,
            vram_free_bytes,
            host_total_bytes,
            host_available_bytes,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    pub fn usage_bytes(&self, tier: MemoryTier) -> u64 {
        self.transfers.policy.usage_bytes(tier)
    }

    /// The declared tier budgets this manager admits against.
    pub fn budgets(&self) -> MemoryBudgets {
        self.transfers.policy.budgets()
    }

    /// Policy accounting entry for one managed allocation, if it is live.
    pub fn allocation(&self, id: &str) -> Option<&Allocation> {
        self.transfers.policy.allocation(id)
    }

    /// Whether an allocation is protected from automatic admission eviction.
    pub fn is_pinned(&self, id: &str) -> bool {
        self.transfers.policy.is_pinned(id)
    }

    /// Pin an allocation while a live tensor/cache owner retains its handle.
    pub fn pin_allocation(&mut self, id: &str) -> Result<(), CudaMemoryError> {
        self.transfers.policy.pin_allocation(id)?;
        Ok(())
    }

    /// Unpin an allocation after its final owning tensor/cache handle is gone.
    pub fn unpin_allocation(&mut self, id: &str) -> Result<(), CudaMemoryError> {
        self.transfers.policy.unpin_allocation(id)?;
        Ok(())
    }

    /// Store an observed/estimated reload cost for adaptive eviction.
    pub fn record_reload_cost(
        &mut self,
        id: &str,
        cost_ns: u64,
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        self.transfers.policy.record_reload_cost(id, cost_ns)?;
        Ok(())
    }

    /// Preview expert admission using the same combined VRAM/expert policy
    /// that allocate_device will enforce. The backend may release one of its
    /// own LRU cache owners and retry when every policy candidate is pinned.
    pub fn plan_expert_vram_admission(
        &mut self,
        bytes: u64,
        tick: u64,
    ) -> Result<AdmissionPlan, CudaMemoryError> {
        self.poll_completed_transfers(tick)?;
        Ok(self
            .transfers
            .policy
            .plan_expert_vram_admission(bytes, tick)?)
    }

    pub fn allocate_device(
        &mut self,
        id: impl Into<String>,
        bytes: u64,
        tick: u64,
        expert: bool,
    ) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        let id = id.into();
        if bytes == 0 {
            return Err(CudaMemoryError::ZeroSizedAllocation);
        }
        self.ensure_new_id(&id)?;
        if expert {
            self.make_room_for_expert(bytes, tick)?;
        } else {
            self.make_room(MemoryTier::Vram, bytes, tick)?;
        }
        let (free, _) = self.driver.memory_info()?;
        if bytes > free {
            return Err(CudaMemoryError::InsufficientDeviceMemory {
                requested: bytes,
                free,
            });
        }
        let buffer = self.driver.allocate(bytes)?;
        let allocation = Allocation {
            id: id.clone(),
            tier: MemoryTier::Vram,
            bytes,
            last_used_tick: tick,
            hit_count: 0,
            safe_after_tick: tick,
            expert,
        };
        if let Err(error) = self.transfers.policy.record_allocation(allocation) {
            drop(buffer);
            return Err(error.into());
        }
        self.device.insert(id, buffer);
        Ok(())
    }

    pub fn allocate_pinned(
        &mut self,
        id: impl Into<String>,
        bytes: u64,
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        let id = id.into();
        if bytes == 0 {
            return Err(CudaMemoryError::ZeroSizedAllocation);
        }
        self.ensure_new_id(&id)?;
        self.make_room(MemoryTier::PinnedHost, bytes, tick)?;
        let buffer = self.driver.allocate_pinned(bytes)?;
        let allocation = Allocation {
            id: id.clone(),
            tier: MemoryTier::PinnedHost,
            bytes,
            last_used_tick: tick,
            hit_count: 0,
            safe_after_tick: tick,
            expert: false,
        };
        if let Err(error) = self.transfers.policy.record_allocation(allocation) {
            drop(buffer);
            return Err(error.into());
        }
        self.pinned.insert(id, buffer);
        Ok(())
    }

    /// Writes bytes into a pinned buffer before an H2D transfer.
    pub fn write_pinned(
        &mut self,
        id: &str,
        offset: usize,
        data: &[u8],
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        self.wait_for_allocation(id, tick)?;
        let buffer = self
            .pinned
            .get_mut(id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(id.to_owned()))?;
        let end =
            offset
                .checked_add(data.len())
                .ok_or(CudaMemoryError::BufferRangeOutOfBounds {
                    offset,
                    end: usize::MAX,
                    capacity: buffer.len(),
                })?;
        if end > buffer.len() {
            return Err(CudaMemoryError::BufferRangeOutOfBounds {
                offset,
                end,
                capacity: buffer.len(),
            });
        }
        // SAFETY: the range is checked and no transfer can be in flight while
        // the caller mutably borrows this manager to write the buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                buffer.as_mut_ptr().add(offset),
                data.len(),
            );
        }
        Ok(())
    }

    /// Waits for outstanding D2H work and returns a copy of the requested bytes.
    pub fn read_pinned(
        &mut self,
        id: &str,
        offset: usize,
        len: usize,
        tick: u64,
    ) -> Result<Vec<u8>, CudaMemoryError> {
        self.advance_tick(tick)?;
        self.wait_for_allocation(id, tick)?;
        let buffer = self
            .pinned
            .get_mut(id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(id.to_owned()))?;
        let end = offset
            .checked_add(len)
            .ok_or(CudaMemoryError::BufferRangeOutOfBounds {
                offset,
                end: usize::MAX,
                capacity: buffer.len(),
            })?;
        if end > buffer.len() {
            return Err(CudaMemoryError::BufferRangeOutOfBounds {
                offset,
                end,
                capacity: buffer.len(),
            });
        }
        // SAFETY: the range is checked and wait_for_allocation completed every
        // CUDA operation that could write this pinned buffer.
        let bytes = unsafe { std::slice::from_raw_parts(buffer.as_mut_ptr().add(offset), len) };
        Ok(bytes.to_vec())
    }

    pub fn copy_h2d(
        &mut self,
        pinned_id: &str,
        device_id: &str,
        bytes: usize,
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        self.advance_tick(tick)?;
        // The DMA stream is independent from compute and any prior transfers.
        // Wait for both the pinned source and device destination before reuse.
        self.transfers
            .wait_for_allocations(&[pinned_id, device_id], tick)?;
        let transfer_id = allocate_transfer_id()?;
        let event = self.driver.create_event()?;
        let allocation_ids = vec![pinned_id.to_owned(), device_id.to_owned()];
        let source = self
            .pinned
            .get(pinned_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(pinned_id.to_owned()))?;
        let destination = self
            .device
            .get_mut(device_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(device_id.to_owned()))?;
        // SAFETY: both allocations stay owned by this manager until the event completes.
        let copy_result =
            unsafe { destination.copy_from_pinned_async(source, bytes, &self.transfer_stream) };
        if let Err(error) = copy_result {
            return Err(recover_transfer_submission_failure(
                &self.transfer_stream,
                &allocation_ids,
                &mut self.transfers.policy,
                &mut self.poisoned,
                error,
            ));
        }
        if let Err(error) = event.record(&self.transfer_stream) {
            if let Err(sync_error) = self.transfer_stream.synchronize() {
                // The copy may still be using either allocation. Fail closed:
                // prevent every subsequent operation and keep both allocations
                // non-evictable until manager destruction can synchronize again.
                self.poisoned = true;
                self.transfers
                    .policy
                    .mark_in_flight_until(pinned_id, IN_FLIGHT)?;
                self.transfers
                    .policy
                    .mark_in_flight_until(device_id, IN_FLIGHT)?;
                return Err(sync_error.into());
            }
            return Err(error.into());
        }
        let allocation_ids = vec![pinned_id.to_owned(), device_id.to_owned()];
        let completed = Arc::new(AtomicBool::new(false));
        register_transfer_with_guards(
            &mut self.transfers.pending,
            PendingTransfer {
                id: transfer_id,
                allocation_ids: allocation_ids.clone(),
                event,
                completed: Arc::clone(&completed),
            },
            &self.transfer_stream,
            &mut self.transfers.policy,
            tick,
            &mut self.poisoned,
        )?;
        self.transfers.policy.touch(pinned_id, tick)?;
        self.transfers.policy.touch(device_id, tick)?;
        Ok(TransferToken {
            manager_id: self.manager_id,
            id: transfer_id,
            allocation_ids,
            completed,
        })
    }

    pub fn copy_h2d_range(
        &mut self,
        pinned_id: &str,
        device_id: &str,
        device_offset: usize,
        bytes: usize,
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        self.advance_tick(tick)?;
        // The DMA stream is independent from compute and any prior transfers.
        // Wait for both the pinned source and device destination before reuse.
        self.transfers
            .wait_for_allocations(&[pinned_id, device_id], tick)?;
        let transfer_id = allocate_transfer_id()?;
        let event = self.driver.create_event()?;
        let allocation_ids = vec![pinned_id.to_owned(), device_id.to_owned()];
        let source = self
            .pinned
            .get(pinned_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(pinned_id.to_owned()))?;
        let destination = self
            .device
            .get_mut(device_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(device_id.to_owned()))?;
        // SAFETY: both allocations stay owned by this manager until the event completes.
        let copy_result = unsafe {
            destination.copy_from_pinned_range_async(
                source,
                device_offset,
                bytes,
                &self.transfer_stream,
            )
        };
        if let Err(error) = copy_result {
            return Err(recover_transfer_submission_failure(
                &self.transfer_stream,
                &allocation_ids,
                &mut self.transfers.policy,
                &mut self.poisoned,
                error,
            ));
        }
        if let Err(error) = event.record(&self.transfer_stream) {
            if let Err(sync_error) = self.transfer_stream.synchronize() {
                // The copy may still be using either allocation. Fail closed:
                // prevent every subsequent operation and keep both allocations
                // non-evictable until manager destruction can synchronize again.
                self.poisoned = true;
                self.transfers
                    .policy
                    .mark_in_flight_until(pinned_id, IN_FLIGHT)?;
                self.transfers
                    .policy
                    .mark_in_flight_until(device_id, IN_FLIGHT)?;
                return Err(sync_error.into());
            }
            return Err(error.into());
        }
        let allocation_ids = vec![pinned_id.to_owned(), device_id.to_owned()];
        let completed = Arc::new(AtomicBool::new(false));
        register_transfer_with_guards(
            &mut self.transfers.pending,
            PendingTransfer {
                id: transfer_id,
                allocation_ids: allocation_ids.clone(),
                event,
                completed: Arc::clone(&completed),
            },
            &self.transfer_stream,
            &mut self.transfers.policy,
            tick,
            &mut self.poisoned,
        )?;
        self.transfers.policy.touch(pinned_id, tick)?;
        self.transfers.policy.touch(device_id, tick)?;
        Ok(TransferToken {
            manager_id: self.manager_id,
            id: transfer_id,
            allocation_ids,
            completed,
        })
    }

    pub fn copy_d2h(
        &mut self,
        device_id: &str,
        pinned_id: &str,
        bytes: usize,
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        self.advance_tick(tick)?;
        // The DMA stream is independent from compute and any prior transfers.
        // Wait for both the device source and pinned destination before reuse.
        self.transfers
            .wait_for_allocations(&[device_id, pinned_id], tick)?;
        let transfer_id = allocate_transfer_id()?;
        let event = self.driver.create_event()?;
        let allocation_ids = vec![device_id.to_owned(), pinned_id.to_owned()];
        let source = self
            .device
            .get(device_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(device_id.to_owned()))?;
        let destination = self
            .pinned
            .get_mut(pinned_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(pinned_id.to_owned()))?;
        // SAFETY: both allocations stay owned by this manager until the event completes.
        let copy_result =
            unsafe { source.copy_to_pinned_async(destination, bytes, &self.transfer_stream) };
        if let Err(error) = copy_result {
            return Err(recover_transfer_submission_failure(
                &self.transfer_stream,
                &allocation_ids,
                &mut self.transfers.policy,
                &mut self.poisoned,
                error,
            ));
        }
        if let Err(error) = event.record(&self.transfer_stream) {
            if let Err(sync_error) = self.transfer_stream.synchronize() {
                // The copy may still be using either allocation. Fail closed:
                // prevent every subsequent operation and keep both allocations
                // non-evictable until manager destruction can synchronize again.
                self.poisoned = true;
                self.transfers
                    .policy
                    .mark_in_flight_until(device_id, IN_FLIGHT)?;
                self.transfers
                    .policy
                    .mark_in_flight_until(pinned_id, IN_FLIGHT)?;
                return Err(sync_error.into());
            }
            return Err(error.into());
        }
        let allocation_ids = vec![device_id.to_owned(), pinned_id.to_owned()];
        let completed = Arc::new(AtomicBool::new(false));
        register_transfer_with_guards(
            &mut self.transfers.pending,
            PendingTransfer {
                id: transfer_id,
                allocation_ids: allocation_ids.clone(),
                event,
                completed: Arc::clone(&completed),
            },
            &self.transfer_stream,
            &mut self.transfers.policy,
            tick,
            &mut self.poisoned,
        )?;
        self.transfers.policy.touch(device_id, tick)?;
        self.transfers.policy.touch(pinned_id, tick)?;
        Ok(TransferToken {
            manager_id: self.manager_id,
            id: transfer_id,
            allocation_ids,
            completed,
        })
    }

    pub fn copy_d2h_range(
        &mut self,
        device_id: &str,
        pinned_id: &str,
        device_offset: usize,
        bytes: usize,
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        self.advance_tick(tick)?;
        // The DMA stream is independent from compute and any prior transfers.
        // Wait for both the device source and pinned destination before reuse.
        self.transfers
            .wait_for_allocations(&[device_id, pinned_id], tick)?;
        let transfer_id = allocate_transfer_id()?;
        let event = self.driver.create_event()?;
        let allocation_ids = vec![device_id.to_owned(), pinned_id.to_owned()];
        let source = self
            .device
            .get(device_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(device_id.to_owned()))?;
        let destination = self
            .pinned
            .get_mut(pinned_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(pinned_id.to_owned()))?;
        // SAFETY: both allocations stay owned by this manager until the event completes.
        let copy_result = unsafe {
            source.copy_to_pinned_range_async(
                destination,
                device_offset,
                bytes,
                &self.transfer_stream,
            )
        };
        if let Err(error) = copy_result {
            return Err(recover_transfer_submission_failure(
                &self.transfer_stream,
                &allocation_ids,
                &mut self.transfers.policy,
                &mut self.poisoned,
                error,
            ));
        }
        if let Err(error) = event.record(&self.transfer_stream) {
            if let Err(sync_error) = self.transfer_stream.synchronize() {
                // The copy may still be using either allocation. Fail closed:
                // prevent every subsequent operation and keep both allocations
                // non-evictable until manager destruction can synchronize again.
                self.poisoned = true;
                self.transfers
                    .policy
                    .mark_in_flight_until(device_id, IN_FLIGHT)?;
                self.transfers
                    .policy
                    .mark_in_flight_until(pinned_id, IN_FLIGHT)?;
                return Err(sync_error.into());
            }
            return Err(error.into());
        }
        let allocation_ids = vec![device_id.to_owned(), pinned_id.to_owned()];
        let completed = Arc::new(AtomicBool::new(false));
        register_transfer_with_guards(
            &mut self.transfers.pending,
            PendingTransfer {
                id: transfer_id,
                allocation_ids: allocation_ids.clone(),
                event,
                completed: Arc::clone(&completed),
            },
            &self.transfer_stream,
            &mut self.transfers.policy,
            tick,
            &mut self.poisoned,
        )?;
        self.transfers.policy.touch(device_id, tick)?;
        self.transfers.policy.touch(pinned_id, tick)?;
        Ok(TransferToken {
            manager_id: self.manager_id,
            id: transfer_id,
            allocation_ids,
            completed,
        })
    }

    /// Validate Clover router logits against the CPU contract before launch.
    ///
    /// The reference rejects every NaN and infinity with the exact token/expert
    /// coordinates. A device kernel cannot return that typed error, so the
    /// manager waits for prior writes and performs a bounded D2H preflight.
    /// This is deliberately correctness-first; a future device-side status
    /// protocol may remove the synchronization without changing the contract.
    fn validate_router_logits(
        &mut self,
        logits_id: &str,
        offset_bytes: usize,
        rows: usize,
        experts: usize,
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        self.wait_for_allocation(logits_id, tick)?;
        let allocation_len = self
            .device
            .get(logits_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(logits_id.to_owned()))?
            .len();
        let staging_len = router_logits_window_len(allocation_len, offset_bytes, rows, experts)
            .map_err(CudaMemoryError::Tensor)?;
        let staging_bytes = u64::try_from(staging_len).map_err(|_| CudaError::SizeOverflow)?;
        let staging_id = format!(
            "__router_preflight_{}_{}",
            self.manager_id,
            allocate_transfer_id()?
        );
        // Temporary readback participates in the same pinned-host admission
        // budget as every other managed pinned allocation. The staging owner
        // stays in `self.pinned` until its release is fully confirmed, so a
        // failed driver free can never separate the accounting entry from its
        // physical owner.
        self.allocate_pinned(staging_id.clone(), staging_bytes, tick)?;
        {
            let staging = self
                .pinned
                .get_mut(&staging_id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation(staging_id.clone()))?;
            let buffer = self
                .device
                .get(logits_id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation(logits_id.to_owned()))?;
            // SAFETY: the input allocation and staging buffer remain owned for
            // the entire asynchronous transfer. Recovery synchronizes before
            // either allocation can be released.
            if let Err(error) = unsafe {
                buffer.copy_to_pinned_range_async(
                    staging,
                    offset_bytes,
                    staging_len,
                    &self.transfer_stream,
                )
            } {
                return Err(recover_router_preflight_failure(
                    &self.transfer_stream,
                    &mut self.pinned,
                    RouterPreflightRecovery {
                        staging_id: &staging_id,
                        logits_id,
                        policy: &mut self.transfers.policy,
                        poisoned: &mut self.poisoned,
                        tick,
                    },
                    error,
                ));
            }
        }
        let event = match self.driver.create_event() {
            Ok(event) => event,
            Err(error) => {
                return Err(recover_router_preflight_failure(
                    &self.transfer_stream,
                    &mut self.pinned,
                    RouterPreflightRecovery {
                        staging_id: &staging_id,
                        logits_id,
                        policy: &mut self.transfers.policy,
                        poisoned: &mut self.poisoned,
                        tick,
                    },
                    error,
                ));
            }
        };
        if let Err(error) = event.record(&self.transfer_stream) {
            return Err(recover_router_preflight_failure(
                &self.transfer_stream,
                &mut self.pinned,
                RouterPreflightRecovery {
                    staging_id: &staging_id,
                    logits_id,
                    policy: &mut self.transfers.policy,
                    poisoned: &mut self.poisoned,
                    tick,
                },
                error,
            ));
        }
        if let Err(error) = event.synchronize() {
            return Err(recover_router_preflight_failure(
                &self.transfer_stream,
                &mut self.pinned,
                RouterPreflightRecovery {
                    staging_id: &staging_id,
                    logits_id,
                    policy: &mut self.transfers.policy,
                    poisoned: &mut self.poisoned,
                    tick,
                },
                error,
            ));
        }
        let validation = {
            let staging = self
                .pinned
                .get_mut(&staging_id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation(staging_id.clone()))?;
            // SAFETY: the event above completed the bounded D2H transfer, and
            // the staging owner stays in `self.pinned` until the release below
            // is confirmed.
            let bytes = unsafe { std::slice::from_raw_parts(staging.as_mut_ptr(), staging_len) };
            validate_router_logits_bytes(bytes, 0, rows, experts)
        };
        release_owned(
            &mut self.pinned,
            &mut self.transfers.policy,
            &staging_id,
            tick,
        )?;
        validation.map_err(CudaMemoryError::Tensor)
    }

    /// Host-side validation of `GatherRows` indices, mirroring the CPU
    /// primitive: any index outside `[0, input_rows)` (non-finite, negative,
    /// non-integral or out of range) is refused with `OpError::InvalidIndex`
    /// before any kernel is launched. The index tensor is read back
    /// synchronously through a temporary pinned staging buffer so no device
    /// work can observe out-of-range reads. `offset`/`count` describe the
    /// tensor window inside its allocation.
    fn validate_gather_indices(
        &mut self,
        indices_id: &str,
        offset: usize,
        count: usize,
        input_rows: usize,
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        // The transfer stream is independent from the compute stream. A prior
        // kernel may still be producing this indices allocation, so wait for
        // every tracked use before issuing the D2H preflight copy.
        self.wait_for_allocation(indices_id, tick)?;
        let bytes = self
            .device
            .get(indices_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(indices_id.to_owned()))?
            .len();
        if bytes == 0 {
            return Ok(());
        }
        let window = count.checked_mul(4).ok_or(CudaError::SizeOverflow)?;
        let end = offset.checked_add(window).ok_or(CudaError::SizeOverflow)?;
        if end > bytes {
            return Err(CudaMemoryError::Cuda(CudaError::BufferTooSmall {
                requested: end,
                capacity: bytes,
            }));
        }
        if window == 0 {
            return Ok(());
        }
        let staging_bytes = u64::try_from(window).map_err(|_| CudaError::SizeOverflow)?;
        let staging_id = format!(
            "__gather_preflight_{}_{}",
            self.manager_id,
            allocate_transfer_id()?
        );
        // Temporary readback participates in the pinned-host admission budget.
        // The staging owner stays in `self.pinned` until its release is fully
        // confirmed, so a failed driver free can never separate the accounting
        // entry from its physical owner.
        self.allocate_pinned(staging_id.clone(), staging_bytes, tick)?;
        // SAFETY: both allocations are owned by this manager. Every failure
        // after submission passes through recovery, which synchronizes the
        // transfer stream before staging can be released.
        let copy_result = {
            let staging = self
                .pinned
                .get_mut(&staging_id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation(staging_id.clone()))?;
            let indices = self
                .device
                .get(indices_id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation(indices_id.to_owned()))?;
            unsafe {
                indices.copy_to_pinned_range_async(staging, offset, window, &self.transfer_stream)
            }
        };
        if let Err(error) = copy_result {
            return Err(recover_gather_indices_preflight_failure(
                &self.transfer_stream,
                &mut self.pinned,
                GatherPreflightRecovery {
                    staging_id: &staging_id,
                    indices_id,
                    policy: &mut self.transfers.policy,
                    poisoned: &mut self.poisoned,
                    tick,
                },
                error,
            ));
        }
        let event = match self.driver.create_event() {
            Ok(event) => event,
            Err(error) => {
                return Err(recover_gather_indices_preflight_failure(
                    &self.transfer_stream,
                    &mut self.pinned,
                    GatherPreflightRecovery {
                        staging_id: &staging_id,
                        indices_id,
                        policy: &mut self.transfers.policy,
                        poisoned: &mut self.poisoned,
                        tick,
                    },
                    error,
                ));
            }
        };
        if let Err(error) = event.record(&self.transfer_stream) {
            return Err(recover_gather_indices_preflight_failure(
                &self.transfer_stream,
                &mut self.pinned,
                GatherPreflightRecovery {
                    staging_id: &staging_id,
                    indices_id,
                    policy: &mut self.transfers.policy,
                    poisoned: &mut self.poisoned,
                    tick,
                },
                error,
            ));
        }
        if let Err(error) = event.synchronize() {
            return Err(recover_gather_indices_preflight_failure(
                &self.transfer_stream,
                &mut self.pinned,
                GatherPreflightRecovery {
                    staging_id: &staging_id,
                    indices_id,
                    policy: &mut self.transfers.policy,
                    poisoned: &mut self.poisoned,
                    tick,
                },
                error,
            ));
        }
        let validation = {
            let staging = self
                .pinned
                .get_mut(&staging_id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation(staging_id.clone()))?;
            // SAFETY: the event above completed the bounded D2H transfer, and
            // the staging owner stays in `self.pinned` until the release below
            // is confirmed.
            let raw = unsafe { std::slice::from_raw_parts(staging.as_mut_ptr(), window) };
            raw.chunks_exact(4).try_for_each(|chunk| {
                let value = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !value.is_finite()
                    || value < 0.0
                    || value >= input_rows as f32
                    || (value as usize) as f32 != value
                {
                    Err(CudaMemoryError::Tensor(OpError::InvalidIndex))
                } else {
                    Ok(())
                }
            })
        };
        release_owned(
            &mut self.pinned,
            &mut self.transfers.policy,
            &staging_id,
            tick,
        )?;
        validation
    }

    /// Enqueue one native CUDA kernel for a validated M8 tensor operation.
    ///
    /// Output allocation has already gone through `allocate_device` (and thus
    /// through the memory policy). Input tensor `offset_bytes` values are
    /// applied to their device pointers; the output is always written at the
    /// base of its allocation because `TensorOp` carries no output view.
    ///
    /// The kernel is enqueued before this method installs its in-flight guards.
    /// This ordering is safe because the exclusive `&mut self` borrow prevents
    /// every other manager operation (release, eviction, transfer submission,
    /// or another launch) from interleaving between enqueue and guard setup.
    /// Once installed, the guards remain protected by a real CUDA event on the
    /// dedicated compute stream. The returned token must be waited on with
    /// `wait_for_transfer` before the caller may read, release or evict any of
    /// those allocations. On a recoverable launch/event failure, stream
    /// quiescence is confirmed before guards are lifted; guards still covered
    /// by another pending transfer remain in flight. If quiescence cannot be
    /// confirmed the guards are retained and the manager is poisoned.
    pub fn launch_tensor_op(
        &mut self,
        op: &TensorOp<'_>,
        input_ids: &[&str],
        output_id: &str,
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        let inputs = op.inputs();
        if input_ids.len() != inputs.len() {
            return Err(CudaMemoryError::TensorInputMismatch);
        }
        // Enforce ReadOnlyInputsFreshOutput before advancing manager state,
        // preflighting inputs, creating events, or submitting any device work.
        validate_fresh_output_allocation(input_ids, output_id)?;
        self.advance_tick(tick)?;
        let validated = op.validate()?;
        // Compute and DMA use independent CUDA streams. Before a kernel reads
        // any input or writes its output, retire all tracked work that could
        // still access those allocations on the other stream.
        let mut accessed_ids = input_ids.to_vec();
        accessed_ids.push(output_id);
        self.transfers.wait_for_allocations(&accessed_ids, tick)?;
        // `GatherRows` indices are data, not descriptors: refuse an
        // out-of-range index on the host, exactly like the CPU primitive,
        // before any kernel can read outside the input allocation.
        if let TensorOp::GatherRows { input, indices } = op {
            let input_rows = input.layout().shape()[0];
            let offset = indices.offset_bytes();
            let count = indices.layout().numel();
            self.validate_gather_indices(input_ids[1], offset, count, input_rows, tick)?;
        }
        if let TensorOp::RouterTopKClover { logits, .. } = op {
            let shape = logits.layout().shape();
            self.validate_router_logits(
                input_ids[0],
                logits.offset_bytes(),
                shape[0],
                shape[1],
                tick,
            )?;
        }
        if !self.device.contains_key(output_id) {
            return Err(CudaMemoryError::ComputeOutputMissing);
        }
        let mut allocation_ids: Vec<String> = input_ids.iter().map(|id| (*id).to_owned()).collect();
        allocation_ids.push(output_id.to_owned());
        let mut pointers = Vec::with_capacity(allocation_ids.len());
        for (index, id) in input_ids.iter().enumerate() {
            let buffer = self
                .device
                .get(*id)
                .ok_or_else(|| CudaMemoryError::UnknownAllocation((*id).to_owned()))?;
            let tensor = inputs[index];
            let offset = tensor.offset_bytes();
            let end =
                offset
                    .checked_add(tensor.layout().span_bytes())
                    .ok_or(CudaMemoryError::Tensor(OpError::Tensor(
                        claymore_tensor::TensorError::SizeOverflow,
                    )))?;
            if end > buffer.len() {
                return Err(CudaMemoryError::Cuda(CudaError::BufferTooSmall {
                    requested: end,
                    capacity: buffer.len(),
                }));
            }
            let pointer = buffer
                .device_ptr()
                .checked_add(u64::try_from(offset).map_err(|_| CudaError::SizeOverflow)?)
                .ok_or(CudaError::SizeOverflow)?;
            pointers.push(pointer);
        }
        let output_buffer = self
            .device
            .get(output_id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(output_id.to_owned()))?;
        let output_elements = validated.shape.iter().try_fold(1usize, |n, d| {
            n.checked_mul(*d).ok_or(CudaError::SizeOverflow)
        })?;
        let output_bytes = output_elements
            .checked_mul(validated.output_dtype.element_size_bytes())
            .ok_or(CudaError::SizeOverflow)?;
        if output_bytes > output_buffer.len() {
            return Err(CudaMemoryError::Cuda(CudaError::BufferTooSmall {
                requested: output_bytes,
                capacity: output_buffer.len(),
            }));
        }
        pointers.push(output_buffer.device_ptr());

        let shapes = op.shape_signature();
        // Allocate fallible bookkeeping resources before submitting device work.
        let transfer_id = allocate_transfer_id()?;
        #[cfg(test)]
        if let Some(code) = launch_faults::current().create_event_code {
            return Err(injected_driver_error("cuEventCreate", code).into());
        }
        let event = self.driver.create_event()?;

        // The M10 diffusion primitives are launched through the same manager and
        // event tracker, but they keep their own explicit pointer bookkeeping.
        let m10_launch = match self.launch_m10_op(op, &pointers) {
            Ok(handled) => handled,
            Err(error) => {
                // A driver error may be reported after the kernel was partially
                // submitted. Prove stream quiescence before returning control to
                // the caller, so no allocation is left in flight unguarded.
                return Err(recover_launch_failure(
                    error,
                    &allocation_ids,
                    &[],
                    &self.transfers.pending,
                    &self.compute_stream,
                    &mut self.transfers.policy,
                    tick,
                    &mut self.poisoned,
                ));
            }
        };
        if let Some(()) = m10_launch {
            let launch_tick = tick;
            // A running kernel reads its input buffers and writes its output
            // buffer: those allocations must stay pinned until the completion
            // event is observed, exactly like the M8 launch path. Without this
            // guard an eviction could free a buffer the device is still using.
            let mut guarded: Vec<String> = Vec::with_capacity(allocation_ids.len());
            for (index, id) in allocation_ids.iter().enumerate() {
                if let Err(error) =
                    mark_launch_guard(&mut self.transfers.policy, id, IN_FLIGHT, index)
                {
                    return Err(recover_launch_failure(
                        error.into(),
                        &allocation_ids,
                        &guarded,
                        &self.transfers.pending,
                        &self.compute_stream,
                        &mut self.transfers.policy,
                        launch_tick,
                        &mut self.poisoned,
                    ));
                }
                guarded.push(id.clone());
            }
            let record = event.record(&self.compute_stream);
            #[cfg(test)]
            let record = match launch_faults::current().record_code {
                Some(code) => Err(injected_driver_error("cuEventRecord", code)),
                None => record,
            };
            if let Err(error) = record {
                return Err(recover_launch_failure(
                    error.into(),
                    &allocation_ids,
                    &allocation_ids,
                    &self.transfers.pending,
                    &self.compute_stream,
                    &mut self.transfers.policy,
                    launch_tick,
                    &mut self.poisoned,
                ));
            }
            self.transfers.pending.push(PendingTransfer {
                id: transfer_id,
                allocation_ids: allocation_ids.clone(),
                event,
                completed: Arc::new(AtomicBool::new(false)),
            });
            let completed = Arc::clone(&self.transfers.pending.last().unwrap().completed);
            for id in &allocation_ids {
                self.transfers.policy.touch(id, tick)?;
            }
            return Ok(TransferToken {
                manager_id: self.manager_id,
                id: transfer_id,
                allocation_ids,
                completed,
            });
        }

        let engine = &self.compute_engine;
        let stream = &self.compute_stream;
        let output_ptr = pointers[pointers.len() - 1];
        // Dispatch is exact on both dtype and shape signature. There is no
        // cross-dtype launch path: BF16 uses its own kernels, F32 keeps its own.
        // SAFETY: this manager owns every allocation ID above, validates
        // tensor byte spans and offsets, and installs in-flight guards before
        // returning; the stream event below is the completion boundary.
        let launch = unsafe {
            match (validated.dtype, shapes) {
                (DType::F32, claymore_tensor::ShapeSignature::Elementwise { numel }) => {
                    engine.add(pointers[0], pointers[1], output_ptr, numel, stream)
                }
                (DType::BF16, claymore_tensor::ShapeSignature::Elementwise { numel }) => {
                    engine.add_bf16(pointers[0], pointers[1], output_ptr, numel, stream)
                }
                (DType::F32, claymore_tensor::ShapeSignature::MatMul { m, k, n }) => {
                    engine.matmul(pointers[0], pointers[1], output_ptr, m, k, n, stream)
                }
                (DType::BF16, claymore_tensor::ShapeSignature::MatMul { m, k, n }) => {
                    engine.matmul_bf16(pointers[0], pointers[1], output_ptr, m, k, n, stream)
                }
                (
                    DType::F32,
                    claymore_tensor::ShapeSignature::LastDim {
                        rows,
                        width,
                        epsilon,
                    },
                ) => match epsilon {
                    Some(value) => engine.rms_norm(
                        pointers[0],
                        pointers[1],
                        output_ptr,
                        rows,
                        width,
                        value,
                        stream,
                    ),
                    None => engine.softmax_last_dim(pointers[0], output_ptr, rows, width, stream),
                },
                (
                    DType::BF16,
                    claymore_tensor::ShapeSignature::LastDim {
                        rows,
                        width,
                        epsilon,
                    },
                ) => match epsilon {
                    Some(value) => engine.rms_norm_bf16(
                        pointers[0],
                        pointers[1],
                        output_ptr,
                        rows,
                        width,
                        value,
                        stream,
                    ),
                    None => {
                        engine.softmax_last_dim_bf16(pointers[0], output_ptr, rows, width, stream)
                    }
                },
                (_dtype, _) => {
                    return Err(CudaMemoryError::Tensor(OpError::UnsupportedDType));
                }
            }
        };
        #[cfg(test)]
        let launch = match launch_faults::current().launch_code {
            Some(code) => Err(injected_driver_error("cuLaunchKernel", code)),
            None => launch,
        };
        if let Err(error) = launch {
            // A driver error may be reported after work was partially submitted.
            // Prove stream quiescence before returning control to the caller.
            return Err(recover_launch_failure(
                error.into(),
                &allocation_ids,
                &[],
                &self.transfers.pending,
                stream,
                &mut self.transfers.policy,
                tick,
                &mut self.poisoned,
            ));
        }

        // The manager is exclusively borrowed for this whole method, so no
        // release/eviction can race between enqueue and installing these guards.
        let mut guarded: Vec<String> = Vec::with_capacity(allocation_ids.len());
        for (index, id) in allocation_ids.iter().enumerate() {
            if let Err(error) = mark_launch_guard(&mut self.transfers.policy, id, IN_FLIGHT, index)
            {
                return Err(recover_launch_failure(
                    error.into(),
                    &allocation_ids,
                    &guarded,
                    &self.transfers.pending,
                    stream,
                    &mut self.transfers.policy,
                    tick,
                    &mut self.poisoned,
                ));
            }
            guarded.push(id.clone());
        }

        let record = event.record(&self.compute_stream);
        #[cfg(test)]
        let record = match launch_faults::current().record_code {
            Some(code) => Err(injected_driver_error("cuEventRecord", code)),
            None => record,
        };
        if let Err(error) = record {
            return Err(recover_launch_failure(
                error.into(),
                &allocation_ids,
                &allocation_ids,
                &self.transfers.pending,
                stream,
                &mut self.transfers.policy,
                tick,
                &mut self.poisoned,
            ));
        }
        self.transfers.pending.push(PendingTransfer {
            id: transfer_id,
            allocation_ids: allocation_ids.clone(),
            event,
            completed: Arc::new(AtomicBool::new(false)),
        });
        let completed = Arc::clone(&self.transfers.pending.last().unwrap().completed);
        for id in &allocation_ids {
            self.transfers.policy.touch(id, tick)?;
        }
        Ok(TransferToken {
            manager_id: self.manager_id,
            id: transfer_id,
            allocation_ids,
            completed,
        })
    }

    /// Reports an injected `cuLaunchKernel` failure on the M10 launch path, so
    /// fault-injection tests exercise the same recovery boundary as the M8 path.
    /// Production builds pass the real driver result through unchanged.
    fn honor_launch_fault(&self, result: Result<(), CudaError>) -> Result<(), CudaError> {
        #[cfg(test)]
        if let Some(code) = launch_faults::current().launch_code {
            return Err(injected_driver_error("cuLaunchKernel", code));
        }
        result
    }

    /// Launch the M10 diffusion primitives (linear, rotary embedding,
    /// attention, logit soft-capping) on the shared compute stream.
    ///
    /// Returns `Ok(true)` when the operation was handled here and the caller
    /// must register the event and the in-flight guards, `Ok(false)` when it is
    /// not a primitive handled by this path, and an error when the primitive is
    /// known but the launch was refused. No implicit host copy, no fallback and
    /// no untracked allocation happens here: every pointer comes from the
    /// manager's own device allocations.
    fn launch_m10_op(
        &self,
        op: &TensorOp<'_>,
        pointers: &[u64],
    ) -> Result<Option<()>, CudaMemoryError> {
        let handled = match op {
            TensorOp::Linear { input, weight } => {
                let shape = input.layout().shape();
                let out_features = weight.layout().shape()[0];
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.linear_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            shape[0],
                            shape[1],
                            out_features,
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.linear(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            shape[0],
                            shape[1],
                            out_features,
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RotaryEmbed { input, .. } => {
                let shape = input.layout().shape();
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.rotary_embed_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            pointers[3],
                            shape[0],
                            shape[1],
                            shape[2],
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.rotary_embed(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            pointers[3],
                            shape[0],
                            shape[1],
                            shape[2],
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::Attention {
                query,
                key,
                value: _,
                mask,
                scale,
            } => {
                let query_shape = query.layout().shape();
                let key_shape = key.layout().shape();
                let masked = mask.is_some();
                // With a mask the kernel reads the mask from pointer slot 3.
                let mask_pointer = if masked { pointers[3] } else { 0 };
                let output = pointers[pointers.len() - 1];
                let launch = if query.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.attention_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            mask_pointer,
                            output,
                            *scale,
                            query_shape[0],
                            key_shape[0],
                            query_shape[1],
                            key_shape[1],
                            query_shape[2],
                            masked,
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.attention(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            mask_pointer,
                            output,
                            *scale,
                            query_shape[0],
                            key_shape[0],
                            query_shape[1],
                            key_shape[1],
                            query_shape[2],
                            masked,
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::SoftCap { input, cap } => {
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.soft_cap_bf16(
                            pointers[0],
                            pointers[1],
                            input.layout().numel(),
                            *cap,
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.soft_cap(
                            pointers[0],
                            pointers[1],
                            input.layout().numel(),
                            *cap,
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::Scale { input, factor } => {
                let width = input.layout().shape().last().copied().unwrap_or(0);
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.scale_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            input.layout().numel(),
                            width,
                            factor.layout().numel(),
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.scale(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            input.layout().numel(),
                            width,
                            factor.layout().numel(),
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::ScaleScalar { input, factor } => {
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.scale_scalar_bf16(
                            pointers[0],
                            pointers[1],
                            input.layout().numel(),
                            *factor,
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.scale_scalar(
                            pointers[0],
                            pointers[1],
                            input.layout().numel(),
                            *factor,
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::Widen { input } => {
                let launch = unsafe {
                    self.compute_engine.widen_bf16(
                        pointers[0],
                        pointers[1],
                        input.layout().numel(),
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RouterTopK {
                scores,
                per_expert_scale: _,
                top_k,
            } => {
                let shape = scores.layout().shape();
                let launch = unsafe {
                    self.compute_engine.router_top_k(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        shape[0],
                        shape[1],
                        *top_k,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::GeluMulUp { gate, .. } => {
                let launch = if gate.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.gelu_mul_up_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            gate.layout().numel(),
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.gelu_mul_up(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            gate.layout().numel(),
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::GatherRows { input, indices } => {
                let input_rows = input.layout().shape()[0];
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.gather_rows_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            input_rows,
                            indices.layout().numel(),
                            input.layout().shape()[1],
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.gather_rows(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            input_rows,
                            indices.layout().numel(),
                            input.layout().shape()[1],
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::ScatterAdd {
                source,
                weights: _,
                rows: _,
                out_rows,
            } => {
                // One block per destination row; the kernel writes every cell,
                // so no pre-zero is issued.
                let width = source.layout().shape()[1];
                let launch = if source.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.scatter_add_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            pointers[3],
                            source.layout().shape()[0],
                            width,
                            *out_rows,
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.scatter_add(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            pointers[3],
                            source.layout().shape()[0],
                            width,
                            *out_rows,
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::EmbedGather { ids, table, scale } => {
                let launch = if table.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.embed_gather_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            ids.layout().numel(),
                            table.layout().shape()[1],
                            *scale,
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.embed_gather(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            ids.layout().numel(),
                            table.layout().shape()[1],
                            *scale,
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RowMask { input, flags: _ } => {
                let shape = input.layout().shape();
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.row_mask_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            shape[0],
                            shape[1],
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.row_mask(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            shape[0],
                            shape[1],
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::ScaleBias { input, .. } => {
                let launch = if input.layout().dtype() == DType::BF16 {
                    unsafe {
                        self.compute_engine.scale_bias_bf16(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            pointers[3],
                            input.layout().numel(),
                            input.layout().shape()[1],
                            &self.compute_stream,
                        )
                    }
                } else {
                    unsafe {
                        self.compute_engine.scale_bias(
                            pointers[0],
                            pointers[1],
                            pointers[2],
                            pointers[3],
                            input.layout().numel(),
                            input.layout().shape()[1],
                            &self.compute_stream,
                        )
                    }
                };
                self.honor_launch_fault(launch)?;
                true
            }
            // ---------------------------------------------------------------
            // M11.5 Clover primitives. The pointer slots follow each
            // `TensorOp::inputs()` order with the output last; dimensions come
            // from the op itself, never re-derived from the memory manager.
            // Every GDN slot is FP32 in storage; the explicit activation
            // rounding precision travels as `GdnOutputDType`, so no implicit
            // BF16 cast can appear on the device path.
            // ---------------------------------------------------------------
            TensorOp::GdnGates {
                a, output_dtype, ..
            } => {
                let shape = a.layout().shape();
                let launch = unsafe {
                    self.compute_engine.gdn_gates(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[3],
                        pointers[4],
                        shape[0],
                        shape[1],
                        gdn_output_dtype_code(output_dtype),
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::CausalConvSilu {
                input,
                kernel_width,
                output_dtype,
                ..
            } => {
                let shape = input.layout().shape();
                let launch = unsafe {
                    self.compute_engine.causal_conv_silu(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[3],
                        pointers[4],
                        shape[0],
                        shape[1],
                        *kernel_width,
                        gdn_output_dtype_code(output_dtype),
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::BlockConvSilu {
                input,
                kernel_width,
                output_dtype,
                ..
            } => {
                let shape = input.layout().shape();
                let launch = unsafe {
                    self.compute_engine.block_conv_silu(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[3],
                        pointers[4],
                        pointers[5],
                        shape[0],
                        shape[1],
                        *kernel_width,
                        gdn_output_dtype_code(output_dtype),
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RecurrentCommit {
                dims,
                q,
                output_dtype,
                ..
            } => {
                // The reference computes the query scale on the host as
                // `(key_dim as f32).sqrt().recip()`; the kernel receives the
                // exact same FP32 value instead of re-deriving it.
                let query_scale = (dims.key_dim as f32).sqrt().recip();
                let tokens = q.layout().shape()[0];
                let launch = unsafe {
                    self.compute_engine.recurrent_commit(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[3],
                        pointers[4],
                        pointers[5],
                        pointers[6],
                        pointers[7],
                        tokens,
                        dims.key_heads,
                        dims.value_heads,
                        dims.key_dim,
                        dims.value_dim,
                        gdn_output_dtype_code(output_dtype),
                        query_scale,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::BlockPreview {
                dims,
                q,
                scale,
                output_dtype,
                ..
            } => {
                let tokens = q.layout().shape()[0];
                let launch = unsafe {
                    self.compute_engine.block_preview(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[3],
                        pointers[4],
                        pointers[5],
                        pointers[6],
                        pointers[7],
                        pointers[8],
                        pointers[9],
                        tokens,
                        dims.key_heads,
                        dims.value_heads,
                        dims.key_dim,
                        dims.value_dim,
                        gdn_output_dtype_code(output_dtype),
                        *scale,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RmsNormSiluGate { input, epsilon, .. } => {
                let (rows, width) =
                    rowwise_launch_dimensions(input.layout().shape(), input.layout().numel())?;
                let launch = unsafe {
                    self.compute_engine.rms_norm_silu_gate(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[3],
                        rows,
                        width,
                        *epsilon,
                        input.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::SiluMulUp { gate, .. } => {
                let launch = unsafe {
                    self.compute_engine.silu_mul_up(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        gate.layout().numel(),
                        gate.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RouterTopKClover {
                logits,
                valid: _,
                batch_size,
                tokens_per_batch,
                top_k,
                coreset_enabled,
                coreset_top_p,
                preview,
            } => {
                let experts = logits.layout().shape()[1];
                let launch = unsafe {
                    self.compute_engine.router_top_k_clover(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        *batch_size,
                        *tokens_per_batch,
                        experts,
                        *top_k,
                        *coreset_enabled,
                        *coreset_top_p,
                        *preview,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RmsNormZeroCentered { input, epsilon, .. } => {
                let (rows, width) =
                    rowwise_launch_dimensions(input.layout().shape(), input.layout().numel())?;
                let launch = unsafe {
                    self.compute_engine.rms_norm_zero_centered(
                        pointers[0],
                        pointers[1],
                        pointers[pointers.len() - 1],
                        rows,
                        width,
                        *epsilon,
                        input.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::RotaryEmbedPartial { input, cos, .. } => {
                let shape = input.layout().shape();
                let rotary_dim = cos.layout().shape()[1];
                let launch = unsafe {
                    self.compute_engine.rotary_embed_partial(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        pointers[pointers.len() - 1],
                        shape[0],
                        shape[1],
                        shape[2],
                        rotary_dim,
                        input.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::AttentionFp32Scores {
                query,
                key,
                mask,
                scale,
                ..
            } => {
                let query_shape = query.layout().shape();
                let key_shape = key.layout().shape();
                let masked = mask.is_some();
                // With a mask the kernel reads the mask from pointer slot 3.
                let mask_pointer = if masked { pointers[3] } else { 0 };
                let output = pointers[pointers.len() - 1];
                let launch = unsafe {
                    self.compute_engine.attention_fp32_scores(
                        pointers[0],
                        pointers[1],
                        pointers[2],
                        mask_pointer,
                        output,
                        *scale,
                        query_shape[0],
                        key_shape[0],
                        query_shape[1],
                        key_shape[1],
                        query_shape[2],
                        masked,
                        query.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::AttentionOutputGate { attention, .. } => {
                let launch = unsafe {
                    self.compute_engine.attention_output_gate(
                        pointers[0],
                        pointers[1],
                        pointers[pointers.len() - 1],
                        attention.layout().numel(),
                        attention.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::Sigmoid { input } => {
                let launch = unsafe {
                    self.compute_engine.sigmoid(
                        pointers[0],
                        pointers[pointers.len() - 1],
                        input.layout().numel(),
                        input.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            TensorOp::Mul { lhs, .. } => {
                let launch = unsafe {
                    self.compute_engine.mul(
                        pointers[0],
                        pointers[1],
                        pointers[pointers.len() - 1],
                        lhs.layout().numel(),
                        lhs.layout().dtype() == DType::BF16,
                        &self.compute_stream,
                    )
                };
                self.honor_launch_fault(launch)?;
                true
            }
            _ => false,
        };
        Ok(if handled { Some(()) } else { None })
    }

    /// Poll every pending transfer without blocking and retire only events
    /// that CUDA positively reports as complete.
    ///
    /// If any event query fails, the error is returned and that event remains
    /// tracked with its allocation guards intact. A completed event is also kept
    /// tracked until every guard no longer covered by another pending transfer
    /// has been lifted successfully; policy errors therefore remain retryable.
    /// Earlier completed events may already have been retired; an error is never
    /// treated as success.
    pub fn poll_completed_transfers(&mut self, tick: u64) -> Result<usize, CudaMemoryError> {
        self.advance_tick(tick)?;
        self.transfers.poll(tick)
    }

    /// Query the associated CUDA event without blocking. A token is complete
    /// after its event query succeeds or an explicit wait synchronizes it.
    /// This query does not retire the pending event or release allocation guards;
    /// call wait_for_transfer (or wait_for_allocation) to retire the tracked work.
    pub fn is_transfer_complete(&self, token: &TransferToken) -> Result<bool, CudaMemoryError> {
        if token.manager_id != self.manager_id {
            return Err(CudaMemoryError::UnknownTransferToken(token.id));
        }
        if token.completed.load(Ordering::Acquire) {
            return Ok(true);
        }
        if let Some(transfer) = self.transfers.pending.iter().find(|transfer| {
            transfer.id == token.id
                && transfer.allocation_ids == token.allocation_ids
                && Arc::ptr_eq(&transfer.completed, &token.completed)
        }) {
            let is_complete = transfer.event.is_complete()?;
            if is_complete {
                transfer.completed.store(true, Ordering::Release);
            }
            Ok(is_complete)
        } else {
            Err(CudaMemoryError::UnknownTransferToken(token.id))
        }
    }

    /// Wait for the exact transfer represented by the token. A synchronization
    /// error leaves the event and its allocation protections tracked.
    pub fn wait_for_transfer(
        &mut self,
        token: &TransferToken,
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        if token.manager_id != self.manager_id {
            return Err(CudaMemoryError::UnknownTransferToken(token.id));
        }
        let allocation_ids = self
            .transfers
            .pending
            .iter()
            .find(|transfer| {
                transfer.id == token.id
                    && transfer.allocation_ids == token.allocation_ids
                    && Arc::ptr_eq(&transfer.completed, &token.completed)
            })
            .map(|transfer| transfer.allocation_ids.clone());
        if let Some(allocation_ids) = allocation_ids {
            if let Some(id) = allocation_ids.first() {
                self.wait_for_allocation(id, tick)?;
            }
            token.completed.store(true, Ordering::Release);
            return Ok(());
        }
        if token.completed.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(CudaMemoryError::UnknownTransferToken(token.id))
        }
    }

    pub fn wait_for_allocation(&mut self, id: &str, tick: u64) -> Result<(), CudaMemoryError> {
        self.advance_tick(tick)?;
        self.transfers.wait_for_allocation(id, tick)
    }

    pub fn release(&mut self, id: &str, tick: u64) -> Result<Allocation, CudaMemoryError> {
        self.advance_tick(tick)?;
        self.wait_for_allocation(id, tick)?;
        let allocation = self
            .transfers
            .policy
            .allocation(id)
            .ok_or_else(|| CudaMemoryError::UnknownAllocation(id.to_owned()))?;
        ensure_release_safe(id, allocation.safe_after_tick, tick)?;
        let tier = allocation.tier;
        match tier {
            MemoryTier::Vram => {
                if !self.device.contains_key(id) {
                    return Err(CudaMemoryError::WrongTier(id.to_owned()));
                }
                release_owned(&mut self.device, &mut self.transfers.policy, id, tick)
            }
            MemoryTier::PinnedHost => {
                if !self.pinned.contains_key(id) {
                    return Err(CudaMemoryError::WrongTier(id.to_owned()));
                }
                release_owned(&mut self.pinned, &mut self.transfers.policy, id, tick)
            }
            MemoryTier::Host => Err(CudaMemoryError::WrongTier(id.to_owned())),
        }
    }

    fn ensure_new_id(&self, id: &str) -> Result<(), CudaMemoryError> {
        if self.transfers.policy.allocation(id).is_some()
            || self.device.contains_key(id)
            || self.pinned.contains_key(id)
        {
            return Err(MemoryError::DuplicateAllocation(id.to_owned()).into());
        }
        Ok(())
    }

    fn make_room_for_expert(&mut self, bytes: u64, tick: u64) -> Result<(), CudaMemoryError> {
        self.poll_completed_transfers(tick)?;
        // Compute one victim set against both constraints. Independently
        // planning expert and general VRAM admission can over-evict when the
        // two plans choose different candidates.
        let plan = self
            .transfers
            .policy
            .plan_expert_vram_admission(bytes, tick)?;
        for id in plan.evict_ids {
            self.release(&id, tick)?;
        }
        Ok(())
    }

    fn make_room(
        &mut self,
        tier: MemoryTier,
        bytes: u64,
        tick: u64,
    ) -> Result<(), CudaMemoryError> {
        // Reclaim transfers already completed by the device before planning
        // evictions. Polling errors abort admission before any victim is released.
        let plan = self.transfers.plan_admission(tier, bytes, tick)?;
        for id in plan.evict_ids {
            self.release(&id, tick)?;
        }
        Ok(())
    }
}

impl Drop for CudaMemoryManager {
    fn drop(&mut self) {
        // Do not destroy buffers while queued DMA may still reference them.
        // Only a successful synchronization of the transfer stream proves that
        // every operation enqueued on it has completed. Older events in
        // `pending` cannot prove completion of a later copy whose event record
        // failed, so never use them as a fallback.
        let safe_to_drop =
            synchronize_shutdown_streams(&self.transfer_stream, &self.compute_stream);
        if safe_to_drop {
            for transfer in self.transfers.pending.drain(..) {
                transfer.completed.store(true, Ordering::Release);
                drop(transfer.event);
            }
        } else {
            // A failed driver synchronization leaves device work uncertain.
            // Keep the loaded PTX modules alive as well: unloading a module
            // while one of its kernels may still be executing is unsafe.
            // CudaComputeEngine is Rc-backed, so leaking one clone preserves
            // every module and its retained context without changing the
            // manager's public ownership model.
            std::mem::forget(self.compute_engine.clone());

            // Leak buffers and event handles rather than risk freeing or
            // destroying resources that queued device work may still use.
            for (_, buffer) in self.device.drain() {
                std::mem::forget(buffer);
            }
            for (_, buffer) in self.pinned.drain() {
                std::mem::forget(buffer);
            }
            for transfer in self.transfers.pending.drain(..) {
                std::mem::forget(transfer.event);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaTensorMemory;
    use claymore_tensor::Tensor;
    #[test]
    fn fresh_output_rejects_alias_with_first_input() {
        assert!(matches!(
            validate_fresh_output_allocation(&["input-a", "input-b"], "input-a"),
            Err(CudaMemoryError::OutputAliasesInput(id)) if id == "input-a"
        ));
    }

    #[test]
    fn fresh_output_rejects_alias_with_any_other_input() {
        assert!(matches!(
            validate_fresh_output_allocation(&["input-a", "input-b", "input-c"], "input-c"),
            Err(CudaMemoryError::OutputAliasesInput(id)) if id == "input-c"
        ));
    }

    #[test]
    fn fresh_output_accepts_distinct_allocation() {
        assert!(validate_fresh_output_allocation(&["input-a", "input-b"], "output").is_ok());
    }

    #[test]
    fn fresh_output_accepts_duplicate_read_only_inputs() {
        assert!(
            validate_fresh_output_allocation(&["shared-input", "shared-input"], "output").is_ok()
        );
    }

    /// Resets injected faults even when a test panics, so worker-thread state
    /// cannot leak into another test.
    struct FaultGuard;
    impl FaultGuard {
        fn set(faults: launch_faults::Faults) -> Self {
            launch_faults::set(faults);
            Self
        }
    }
    impl Drop for FaultGuard {
        fn drop(&mut self) {
            launch_faults::reset();
        }
    }

    /// Staging owner recorded in a pinned-owner map shared with the recovery
    /// helpers: deterministic, driver-free `cuMemFreeHost` failure injection
    /// plus release-count and drop tracking. The owner object is the sole
    /// handle to the physical allocation, exactly like `PinnedHostBuffer`.
    struct FailingStaging {
        fail_free: Arc<AtomicBool>,
        releases: Arc<AtomicU64>,
        dropped: Arc<AtomicBool>,
    }

    impl FailingStaging {
        fn new(
            fail_free: Arc<AtomicBool>,
            releases: Arc<AtomicU64>,
            dropped: Arc<AtomicBool>,
        ) -> Self {
            Self {
                fail_free,
                releases,
                dropped,
            }
        }
    }

    impl CudaBufferRelease for FailingStaging {
        fn release(&mut self) -> Result<(), CudaError> {
            self.releases.fetch_add(1, Ordering::Relaxed);
            if self.fail_free.load(Ordering::Relaxed) {
                return Err(injected_driver_error("cuMemFreeHost", 12));
            }
            Ok(())
        }
    }

    impl Drop for FailingStaging {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    fn tracked_staging(policy: &mut MemoryOrchestrator, id: &str) {
        policy
            .record_allocation(Allocation {
                id: id.to_owned(),
                tier: MemoryTier::PinnedHost,
                bytes: 4,
                last_used_tick: 0,
                hit_count: 0,
                safe_after_tick: 0,
                expert: false,
            })
            .unwrap();
    }

    fn staging_owner_map(
        fail_free: Arc<AtomicBool>,
        releases: Arc<AtomicU64>,
        dropped: Arc<AtomicBool>,
    ) -> HashMap<String, FailingStaging> {
        let mut pinned: HashMap<String, FailingStaging> = HashMap::new();
        pinned.insert(
            "staging".to_owned(),
            FailingStaging::new(fail_free, releases, dropped),
        );
        pinned
    }

    #[test]
    fn gather_preflight_recovery_removes_staging_after_stream_quiescence() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "indices");
        tracked_staging(&mut policy, "staging");
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );
        let mut poisoned = false;

        let error = recover_gather_indices_preflight_failure(
            &FakeStream(None),
            &mut pinned,
            GatherPreflightRecovery {
                staging_id: "staging",
                indices_id: "indices",
                policy: &mut policy,
                poisoned: &mut poisoned,
                tick: 10,
            },
            CudaError::Driver {
                operation: "cuEventCreate",
                code: 719,
            },
        );

        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventCreate",
                code: 719
            })
        ));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
        // The owner leaves the map and is dropped only after the confirmed
        // release: map entry and accounting disappear together.
        assert!(pinned.is_empty());
        assert!(dropped.load(Ordering::Acquire));
        assert!(!poisoned);
        assert_eq!(
            policy.allocation("indices").unwrap().safe_after_tick,
            IN_FLIGHT
        );
        assert!(policy.allocation("staging").is_none());
    }

    #[test]
    fn gather_preflight_recovery_retains_staging_owner_when_stream_is_uncertain() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "indices");
        tracked_staging(&mut policy, "staging");
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );
        let mut poisoned = false;

        let error = recover_gather_indices_preflight_failure(
            &FakeStream(Some(901)),
            &mut pinned,
            GatherPreflightRecovery {
                staging_id: "staging",
                indices_id: "indices",
                policy: &mut policy,
                poisoned: &mut poisoned,
                tick: 10,
            },
            CudaError::Driver {
                operation: "cuEventSynchronize",
                code: 722,
            },
        );

        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            })
        ));
        // Fail closed: the DMA may still reference the staging buffer, so it
        // is never freed and its owner stays reachable in the pinned map.
        assert_eq!(releases.load(Ordering::Relaxed), 0);
        assert!(
            pinned.contains_key("staging"),
            "uncertain DMA must keep the staging owner reachable in the pinned map"
        );
        assert!(!dropped.load(Ordering::Acquire));
        assert!(poisoned);
        assert_eq!(
            policy.allocation("indices").unwrap().safe_after_tick,
            IN_FLIGHT
        );
        assert_eq!(
            policy.allocation("staging").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn router_preflight_recovery_removes_staging_after_stream_quiescence() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "logits");
        policy.mark_in_flight_until("logits", 0).unwrap();
        tracked_staging(&mut policy, "staging");
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );
        let mut poisoned = false;
        let error = recover_router_preflight_failure(
            &FakeStream(None),
            &mut pinned,
            RouterPreflightRecovery {
                staging_id: "staging",
                logits_id: "logits",
                policy: &mut policy,
                poisoned: &mut poisoned,
                tick: 0,
            },
            CudaError::Driver {
                operation: "cuEventRecord",
                code: 700,
            },
        );
        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventRecord",
                code: 700
            })
        ));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
        assert!(pinned.is_empty());
        assert!(dropped.load(Ordering::Acquire));
        assert!(!poisoned);
        assert_eq!(policy.allocation("logits").unwrap().safe_after_tick, 0);
        assert!(policy.allocation("staging").is_none());
    }

    #[test]
    fn router_preflight_recovery_retains_staging_owner_when_stream_is_uncertain() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "logits");
        tracked_staging(&mut policy, "staging");
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );
        let mut poisoned = false;
        let error = recover_router_preflight_failure(
            &FakeStream(Some(719)),
            &mut pinned,
            RouterPreflightRecovery {
                staging_id: "staging",
                logits_id: "logits",
                policy: &mut policy,
                poisoned: &mut poisoned,
                tick: 0,
            },
            CudaError::Driver {
                operation: "cuEventSynchronize",
                code: 722,
            },
        );
        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 719
            })
        ));
        // Fail closed: the DMA may still reference the staging buffer, so it
        // is never freed and its owner stays reachable in the pinned map.
        assert_eq!(releases.load(Ordering::Relaxed), 0);
        assert!(
            pinned.contains_key("staging"),
            "uncertain DMA must keep the staging owner reachable in the pinned map"
        );
        assert!(!dropped.load(Ordering::Acquire));
        assert!(poisoned);
        assert_eq!(
            policy.allocation("logits").unwrap().safe_after_tick,
            IN_FLIGHT
        );
        assert_eq!(
            policy.allocation("staging").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn router_preflight_release_failure_retains_staging_owner_and_retry_clears_both() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "logits");
        tracked_staging(&mut policy, "staging");
        let fail_free = Arc::new(AtomicBool::new(true));
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::clone(&fail_free),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );
        let mut poisoned = false;

        // Router preflight passed synchronization, then `cuMemFreeHost` fails.
        let error = recover_router_preflight_failure(
            &FakeStream(None),
            &mut pinned,
            RouterPreflightRecovery {
                staging_id: "staging",
                logits_id: "logits",
                policy: &mut policy,
                poisoned: &mut poisoned,
                tick: 10,
            },
            CudaError::Driver {
                operation: "cuEventRecord",
                code: 700,
            },
        );
        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuMemFreeHost",
                code: 12
            })
        ));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
        // The sole physical owner stays reachable in the pinned map, and the
        // policy accounting still matches the map exactly.
        assert!(pinned.contains_key("staging"));
        assert!(!dropped.load(Ordering::Acquire));
        assert!(policy.allocation("staging").is_some());
        assert_eq!(policy.usage_bytes(MemoryTier::PinnedHost), 4);
        assert!(!poisoned);

        // Retry with a recovered driver: owner and accounting entry disappear
        // together, so a later admission or eviction release never observes a
        // counted staging allocation without an owner.
        fail_free.store(false, Ordering::Relaxed);
        let released = release_owned(&mut pinned, &mut policy, "staging", 11).unwrap();
        assert_eq!(released.bytes, 4);
        assert_eq!(releases.load(Ordering::Relaxed), 2);
        assert!(pinned.is_empty());
        assert!(policy.allocation("staging").is_none());
        assert_eq!(policy.usage_bytes(MemoryTier::PinnedHost), 0);
    }

    #[test]
    fn gather_preflight_release_failure_retains_staging_owner_and_retry_clears_both() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "indices");
        tracked_staging(&mut policy, "staging");
        let fail_free = Arc::new(AtomicBool::new(true));
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::clone(&fail_free),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );
        let mut poisoned = false;

        // Gather preflight passed synchronization, then `cuMemFreeHost` fails.
        let error = recover_gather_indices_preflight_failure(
            &FakeStream(None),
            &mut pinned,
            GatherPreflightRecovery {
                staging_id: "staging",
                indices_id: "indices",
                policy: &mut policy,
                poisoned: &mut poisoned,
                tick: 10,
            },
            CudaError::Driver {
                operation: "cuEventSynchronize",
                code: 722,
            },
        );
        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuMemFreeHost",
                code: 12
            })
        ));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
        // The sole physical owner stays reachable in the pinned map, and the
        // policy accounting still matches the map exactly.
        assert!(pinned.contains_key("staging"));
        assert!(!dropped.load(Ordering::Acquire));
        assert!(policy.allocation("staging").is_some());
        assert_eq!(policy.usage_bytes(MemoryTier::PinnedHost), 4);
        assert!(!poisoned);

        // Retry with a recovered driver: owner and accounting entry disappear
        // together, so a later admission or eviction release never observes a
        // counted staging allocation without an owner.
        fail_free.store(false, Ordering::Relaxed);
        let released = release_owned(&mut pinned, &mut policy, "staging", 11).unwrap();
        assert_eq!(released.bytes, 4);
        assert_eq!(releases.load(Ordering::Relaxed), 2);
        assert!(pinned.is_empty());
        assert!(policy.allocation("staging").is_none());
        assert_eq!(policy.usage_bytes(MemoryTier::PinnedHost), 0);
    }

    #[test]
    fn failed_staging_release_retry_never_exposes_counted_allocation_without_owner() {
        // Drives `release_owned`, the shared tail of `validate_router_logits`,
        // `validate_gather_indices`, and `CudaMemoryManager::release`.
        let mut policy = fake_policy();
        tracked_staging(&mut policy, "staging");
        let fail_free = Arc::new(AtomicBool::new(true));
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::clone(&fail_free),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );

        let error = release_owned(&mut pinned, &mut policy, "staging", 10)
            .expect_err("injected cuMemFreeHost failure must propagate");
        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuMemFreeHost",
                code: 12
            })
        ));
        // The invariant `release()` and eviction rely on: a counted staging
        // allocation always has its owner in the map, so a retry reaches the
        // live buffer and never reports `WrongTier`.
        assert_eq!(
            policy.allocation("staging").is_some(),
            pinned.contains_key("staging")
        );
        assert!(pinned.contains_key("staging"));
        assert!(!dropped.load(Ordering::Acquire));

        fail_free.store(false, Ordering::Relaxed);
        release_owned(&mut pinned, &mut policy, "staging", 11).unwrap();
        assert_eq!(releases.load(Ordering::Relaxed), 2);
        // Both views empty together: no accounting entry without an owner and
        // no owner without an accounting entry.
        assert!(policy.allocation("staging").is_none());
        assert!(!pinned.contains_key("staging"));
        assert!(matches!(
            release_owned(&mut pinned, &mut policy, "staging", 12),
            Err(CudaMemoryError::UnknownAllocation(_))
        ));
    }

    #[test]
    fn confirm_owner_release_failure_retains_owner_for_retry() {
        let mut policy = fake_policy();
        policy
            .record_allocation(Allocation {
                id: "staging".to_owned(),
                tier: MemoryTier::PinnedHost,
                bytes: 4,
                last_used_tick: 0,
                hit_count: 0,
                safe_after_tick: 5,
                expert: false,
            })
            .unwrap();
        let releases = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut pinned = staging_owner_map(
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&releases),
            Arc::clone(&dropped),
        );

        // The driver free succeeds but the policy refuses confirmation: the
        // owner must stay in the map so the accounting entry never loses it.
        let error = release_owned(&mut pinned, &mut policy, "staging", 3)
            .expect_err("safe horizon not reached");
        assert!(matches!(
            error,
            CudaMemoryError::Policy(MemoryError::AllocationBusy(id)) if id == "staging"
        ));
        assert_eq!(releases.load(Ordering::Relaxed), 1);
        assert!(pinned.contains_key("staging"));
        assert!(!dropped.load(Ordering::Acquire));
        assert!(policy.allocation("staging").is_some());

        // Retry after the safe horizon: `PinnedHostBuffer::free` is idempotent
        // after a successful free, so the retry confirms and removes both.
        release_owned(&mut pinned, &mut policy, "staging", 7).unwrap();
        assert_eq!(releases.load(Ordering::Relaxed), 2);
        assert!(pinned.is_empty());
        assert!(policy.allocation("staging").is_none());
    }

    #[test]
    fn rms_norm_silu_gate_launch_dimensions_flatten_all_leading_axes() {
        assert_eq!(rowwise_launch_dimensions(&[8], 8).unwrap(), (1, 8));
        assert_eq!(rowwise_launch_dimensions(&[2, 3, 4], 24).unwrap(), (6, 4));
        assert_eq!(
            rowwise_launch_dimensions(&[2, 3, 4, 5], 120).unwrap(),
            (24, 5)
        );
        assert!(rowwise_launch_dimensions(&[2, 0], 0).is_err());
    }
    #[test]
    fn router_logits_preflight_stages_only_the_tensor_window() {
        assert_eq!(
            router_logits_window_len(64 * 1024 * 1024, 4096, 2, 2).unwrap(),
            16
        );
        assert!(matches!(
            router_logits_window_len(64, 60, 2, 2),
            Err(OpError::ShapeMismatch)
        ));
        assert!(matches!(
            router_logits_window_len(64, 2, 2, 2),
            Err(OpError::ShapeMismatch)
        ));
        assert!(matches!(
            router_logits_window_len(usize::MAX, usize::MAX - 3, 1, 1),
            Err(OpError::ShapeMismatch)
        ));
    }

    #[test]
    fn router_logits_validation_rejects_non_finite_values_and_reports_coordinates() {
        for (bits, expected_token, expected_expert) in [
            (f32::NAN.to_bits(), 0usize, 1usize),
            (f32::INFINITY.to_bits(), 1usize, 0usize),
            (f32::NEG_INFINITY.to_bits(), 1usize, 1usize),
        ] {
            let mut values = [1.0f32, 2.0, 3.0, 4.0];
            values[expected_token * 2 + expected_expert] = f32::from_bits(bits);
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect();
            assert!(matches!(
                validate_router_logits_bytes(&bytes, 0, 2, 2),
                Err(OpError::InvalidRouterLogit { token, expert })
                    if token == expected_token && expert == expected_expert
            ));
        }
    }

    #[test]
    fn router_logits_validation_respects_tensor_offset_and_accepts_finite_values() {
        let values = [99.0f32, 1.0, -2.0, 3.5, 4.0, 88.0];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        assert!(validate_router_logits_bytes(&bytes, 4, 2, 2).is_ok());

        let mut invalid = values;
        invalid[3] = f32::NAN;
        let invalid: Vec<u8> = invalid
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        assert!(matches!(
            validate_router_logits_bytes(&invalid, 4, 2, 2),
            Err(OpError::InvalidRouterLogit {
                token: 1,
                expert: 0
            })
        ));
    }

    fn tensor_memory() -> CudaTensorMemory {
        CudaTensorMemory::new(
            0,
            MemoryBudgets {
                vram_soft_bytes: 64 << 20,
                vram_hard_bytes: 128 << 20,
                host_bytes: 64 << 20,
                pinned_host_bytes: 16 << 20,
                expert_cache_target_bytes: 0,
                expert_cache_max_bytes: 0,
            },
            EvictionPolicy::Lru,
        )
        .expect("CUDA tensor memory")
    }

    /// Builds the three managed allocations every launch-fault test needs.
    /// Returns the managed owner, its tensors and their allocation ids.
    fn launch_inputs() -> (CudaTensorMemory, Tensor, Tensor, Tensor, Vec<String>) {
        let memory = tensor_memory();
        let lhs = memory
            .upload_f32(vec![4], &[1.0, 2.0, 3.0, 4.0])
            .expect("lhs upload");
        let rhs = memory
            .upload_f32(vec![4], &[5.0, 6.0, 7.0, 8.0])
            .expect("rhs upload");
        let output = memory
            .allocate_tensor(vec![4], DType::F32)
            .expect("output allocation");
        let ids = vec![
            memory.buffer_id(&lhs).unwrap(),
            memory.buffer_id(&rhs).unwrap(),
            memory.buffer_id(&output).unwrap(),
        ];
        (memory, lhs, rhs, output, ids)
    }

    fn launch_add(
        manager: &mut CudaMemoryManager,
        lhs: &Tensor,
        rhs: &Tensor,
        ids: &[String],
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        manager.launch_tensor_op(
            &TensorOp::Add { lhs, rhs },
            &[ids[0].as_str(), ids[1].as_str()],
            &ids[2],
            tick,
        )
    }

    /// Builds the three managed allocations an M10 launch-fault test needs: a
    /// real `Linear` op (input, weight, freshly allocated output). The M10 path
    /// installs its own guards, so it must be injected on its own boundary.
    fn m10_launch_inputs() -> (CudaTensorMemory, Tensor, Tensor, Tensor, Vec<String>) {
        let memory = tensor_memory();
        let input = memory
            .upload_f32(vec![4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("linear input upload");
        let weight = memory
            .upload_f32(vec![4, 2], &[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
            .expect("linear weight upload");
        let output = memory
            .allocate_tensor(vec![4, 4], DType::F32)
            .expect("linear output allocation");
        let ids = vec![
            memory.buffer_id(&input).unwrap(),
            memory.buffer_id(&weight).unwrap(),
            memory.buffer_id(&output).unwrap(),
        ];
        (memory, input, weight, output, ids)
    }

    fn launch_m10_linear(
        manager: &mut CudaMemoryManager,
        input: &Tensor,
        weight: &Tensor,
        ids: &[String],
        tick: u64,
    ) -> Result<TransferToken, CudaMemoryError> {
        manager.launch_tensor_op(
            &TensorOp::Linear { input, weight },
            &[ids[0].as_str(), ids[1].as_str()],
            &ids[2],
            tick,
        )
    }

    fn fake_policy() -> MemoryOrchestrator {
        MemoryOrchestrator::new(
            MemoryBudgets {
                vram_soft_bytes: 8,
                vram_hard_bytes: 16,
                host_bytes: 32,
                pinned_host_bytes: 8,
                expert_cache_target_bytes: 0,
                expert_cache_max_bytes: 0,
            },
            EvictionPolicy::Lru,
        )
        .unwrap()
    }

    fn guarded_allocation(policy: &mut MemoryOrchestrator, id: &str) {
        policy
            .record_allocation(Allocation {
                id: id.to_owned(),
                tier: MemoryTier::Vram,
                bytes: 4,
                last_used_tick: 0,
                hit_count: 0,
                safe_after_tick: IN_FLIGHT,
                expert: false,
            })
            .unwrap();
    }

    struct FakeEvent {
        complete: bool,
        query_error: Option<i32>,
        sync_error: Option<i32>,
    }

    impl CudaEventOps for FakeEvent {
        fn is_complete(&self) -> Result<bool, CudaError> {
            if let Some(code) = self.query_error {
                Err(CudaError::Driver {
                    operation: "cuEventQuery",
                    code,
                })
            } else {
                Ok(self.complete)
            }
        }

        fn synchronize(&self) -> Result<(), CudaError> {
            if let Some(code) = self.sync_error {
                Err(CudaError::Driver {
                    operation: "cuEventSynchronize",
                    code,
                })
            } else {
                Ok(())
            }
        }
    }

    struct FakeStream(Option<i32>);
    impl CudaStreamOps for FakeStream {
        fn synchronize(&self) -> Result<(), CudaError> {
            match self.0 {
                Some(code) => Err(CudaError::Driver {
                    operation: "cuStreamSynchronize",
                    code,
                }),
                None => Ok(()),
            }
        }
    }

    #[derive(Clone)]
    struct CountingStream {
        calls: Arc<AtomicU64>,
        error: Option<i32>,
    }

    impl CudaStreamOps for CountingStream {
        fn synchronize(&self) -> Result<(), CudaError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            match self.error {
                Some(code) => Err(CudaError::Driver {
                    operation: "cuStreamSynchronize",
                    code,
                }),
                None => Ok(()),
            }
        }
    }

    #[test]
    fn shutdown_attempts_compute_sync_even_when_transfer_sync_fails() {
        let transfer_calls = Arc::new(AtomicU64::new(0));
        let compute_calls = Arc::new(AtomicU64::new(0));
        let transfer = CountingStream {
            calls: Arc::clone(&transfer_calls),
            error: Some(901),
        };
        let compute = CountingStream {
            calls: Arc::clone(&compute_calls),
            error: None,
        };

        assert!(!synchronize_shutdown_streams(&transfer, &compute));
        assert_eq!(transfer_calls.load(Ordering::Relaxed), 1);
        assert_eq!(compute_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn shutdown_succeeds_only_when_both_streams_synchronize() {
        let calls = Arc::new(AtomicU64::new(0));
        let transfer = CountingStream {
            calls: Arc::clone(&calls),
            error: None,
        };
        let compute = CountingStream {
            calls: Arc::clone(&calls),
            error: None,
        };

        assert!(synchronize_shutdown_streams(&transfer, &compute));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    struct FakeBufferRelease(Option<i32>);
    impl CudaBufferRelease for FakeBufferRelease {
        fn release(&mut self) -> Result<(), CudaError> {
            match self.0 {
                Some(code) => Err(CudaError::Driver {
                    operation: "cuMemFree",
                    code,
                }),
                None => Ok(()),
            }
        }
    }

    #[test]
    fn transfer_submission_failure_syncs_before_returning_original_error() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "pinned");
        guarded_allocation(&mut policy, "device");
        policy.mark_in_flight_until("pinned", 0).unwrap();
        policy.mark_in_flight_until("device", 0).unwrap();
        let ids = vec!["pinned".to_owned(), "device".to_owned()];
        let mut poisoned = false;
        let original = CudaError::Driver {
            operation: "cuMemcpyAsync",
            code: 700,
        };

        let error = recover_transfer_submission_failure(
            &FakeStream(None),
            &ids,
            &mut policy,
            &mut poisoned,
            original,
        );

        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuMemcpyAsync",
                code: 700
            })
        ));
        assert!(!poisoned);
        for id in &ids {
            assert_eq!(policy.allocation(id).unwrap().safe_after_tick, 0);
        }
    }

    #[test]
    fn transfer_submission_failure_poisons_and_pins_when_sync_is_uncertain() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "pinned");
        guarded_allocation(&mut policy, "device");
        let ids = vec!["pinned".to_owned(), "device".to_owned()];
        let mut poisoned = false;

        let error = recover_transfer_submission_failure(
            &FakeStream(Some(901)),
            &ids,
            &mut policy,
            &mut poisoned,
            CudaError::Driver {
                operation: "cuMemcpyAsync",
                code: 700,
            },
        );

        assert!(matches!(
            error,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            })
        ));
        assert!(poisoned);
        for id in &ids {
            assert_eq!(policy.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
        }
    }

    #[test]
    fn transfer_guard_failure_synchronizes_and_retires_registered_event() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "pinned");
        guarded_allocation(&mut policy, "device");
        let completed = Arc::new(AtomicBool::new(false));
        let mut pending = Vec::new();
        let mut poisoned = false;
        let _faults = FaultGuard::set(launch_faults::Faults {
            fail_guard_at: Some(1),
            ..Default::default()
        });

        let result = register_transfer_with_guards(
            &mut pending,
            PendingTransfer {
                id: 700,
                allocation_ids: vec!["pinned".to_owned(), "device".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&completed),
            },
            &FakeStream(None),
            &mut policy,
            12,
            &mut poisoned,
        );

        assert!(matches!(
            result,
            Err(CudaMemoryError::Policy(MemoryError::AllocationNotFound(id))) if id == "device"
        ));
        assert!(pending.is_empty());
        assert!(completed.load(Ordering::Acquire));
        assert!(!poisoned);
        for id in ["pinned", "device"] {
            assert_eq!(policy.allocation(id).unwrap().safe_after_tick, 12);
        }
    }

    #[test]
    fn transfer_guard_failure_keeps_event_and_pins_allocations_when_sync_fails() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "pinned");
        guarded_allocation(&mut policy, "device");
        let completed = Arc::new(AtomicBool::new(false));
        let mut pending = Vec::new();
        let mut poisoned = false;
        let _faults = FaultGuard::set(launch_faults::Faults {
            fail_guard_at: Some(1),
            ..Default::default()
        });

        let result = register_transfer_with_guards(
            &mut pending,
            PendingTransfer {
                id: 701,
                allocation_ids: vec!["pinned".to_owned(), "device".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&completed),
            },
            &FakeStream(Some(901)),
            &mut policy,
            12,
            &mut poisoned,
        );

        assert!(matches!(
            result,
            Err(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            }))
        ));
        assert_eq!(pending.len(), 1);
        assert!(!completed.load(Ordering::Acquire));
        assert!(poisoned);
        for id in ["pinned", "device"] {
            assert_eq!(policy.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
        }
    }

    #[test]
    fn injected_not_ready_event_keeps_event_and_allocation_guard() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "buffer");
        let completed = Arc::new(AtomicBool::new(false));
        let mut pending = vec![PendingTransfer {
            id: 1,
            allocation_ids: vec!["buffer".to_owned()],
            event: FakeEvent {
                complete: false,
                query_error: None,
                sync_error: None,
            },
            completed: Arc::clone(&completed),
        }];

        assert_eq!(
            poll_pending_transfers(&mut policy, &mut pending, 10).unwrap(),
            0
        );
        assert_eq!(pending.len(), 1);
        assert!(!completed.load(Ordering::Acquire));
        assert_eq!(
            policy.allocation("buffer").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn injected_query_failure_preserves_pending_event_and_every_guard() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "buffer");
        let completed = Arc::new(AtomicBool::new(false));
        let mut pending = vec![PendingTransfer {
            id: 2,
            allocation_ids: vec!["buffer".to_owned()],
            event: FakeEvent {
                complete: false,
                query_error: Some(719),
                sync_error: None,
            },
            completed: Arc::clone(&completed),
        }];

        assert!(matches!(
            poll_pending_transfers(&mut policy, &mut pending, 10),
            Err(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventQuery",
                code: 719
            }))
        ));
        assert_eq!(pending.len(), 1);
        assert!(!completed.load(Ordering::Acquire));
        assert_eq!(
            policy.allocation("buffer").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn injected_event_synchronization_failure_preserves_pending_event_and_guards() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "buffer");
        let completed = Arc::new(AtomicBool::new(false));
        let mut pending = vec![PendingTransfer {
            id: 6,
            allocation_ids: vec!["buffer".to_owned()],
            event: FakeEvent {
                complete: false,
                query_error: None,
                sync_error: Some(722),
            },
            completed: Arc::clone(&completed),
        }];

        assert!(matches!(
            wait_for_pending_allocation(&mut policy, &mut pending, "buffer", 10),
            Err(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventSynchronize",
                code: 722
            }))
        ));
        assert_eq!(pending.len(), 1);
        assert!(!completed.load(Ordering::Acquire));
        assert_eq!(
            policy.allocation("buffer").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn successful_event_retirement_lifts_guards_only_after_last_shared_event() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "buffer");
        let first = Arc::new(AtomicBool::new(false));
        let second = Arc::new(AtomicBool::new(false));
        let mut pending = vec![
            PendingTransfer {
                id: 3,
                allocation_ids: vec!["buffer".to_owned()],
                event: FakeEvent {
                    complete: true,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&first),
            },
            PendingTransfer {
                id: 4,
                allocation_ids: vec!["buffer".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&second),
            },
        ];

        assert_eq!(
            poll_pending_transfers(&mut policy, &mut pending, 10).unwrap(),
            1
        );
        assert!(first.load(Ordering::Acquire));
        assert!(!second.load(Ordering::Acquire));
        assert_eq!(pending.len(), 1);
        assert_eq!(
            policy.allocation("buffer").unwrap().safe_after_tick,
            IN_FLIGHT
        );

        pending[0].event = FakeEvent {
            complete: true,
            query_error: None,
            sync_error: None,
        };
        assert_eq!(
            poll_pending_transfers(&mut policy, &mut pending, 11).unwrap(),
            1
        );
        assert!(second.load(Ordering::Acquire));
        assert!(pending.is_empty());
        assert_eq!(policy.allocation("buffer").unwrap().safe_after_tick, 11);
    }

    #[test]
    fn unrelated_event_query_error_fails_closed_before_admission_planning() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "unrelated");
        let completed = Arc::new(AtomicBool::new(false));
        let mut pending = vec![PendingTransfer {
            id: 5,
            allocation_ids: vec!["unrelated".to_owned()],
            event: FakeEvent {
                complete: false,
                query_error: Some(999),
                sync_error: None,
            },
            completed,
        }];

        let admission =
            plan_admission_after_poll(&mut policy, &mut pending, MemoryTier::Vram, 8, 10)
                .map(|plan| plan.evict_ids);
        assert!(matches!(admission, Err(CudaMemoryError::Cuda(_))));
        assert_eq!(pending.len(), 1);
        assert!(policy.allocation("unrelated").is_some());
        assert_eq!(
            policy.allocation("unrelated").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn failed_backend_release_retains_policy_ownership_until_retry_succeeds() {
        let mut policy = fake_policy();
        policy
            .record_allocation(Allocation {
                id: "buffer".to_owned(),
                tier: MemoryTier::Vram,
                bytes: 4,
                last_used_tick: 0,
                hit_count: 0,
                safe_after_tick: 0,
                expert: false,
            })
            .unwrap();
        let mut backend = FakeBufferRelease(Some(700));

        assert!(matches!(
            release_and_confirm(&mut backend, &mut policy, "buffer", 1),
            Err(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuMemFree",
                code: 700
            }))
        ));
        assert!(policy.allocation("buffer").is_some());
        assert_eq!(policy.usage_bytes(MemoryTier::Vram), 4);

        backend.0 = None;
        release_and_confirm(&mut backend, &mut policy, "buffer", 1).unwrap();
        assert!(policy.allocation("buffer").is_none());
        assert_eq!(policy.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    fn launch_recovery_keeps_guard_while_another_pending_transfer_uses_allocation() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "shared");
        guarded_allocation(&mut policy, "launch-only");
        let completed = Arc::new(AtomicBool::new(false));
        let pending = vec![PendingTransfer {
            id: 90,
            allocation_ids: vec!["shared".to_owned()],
            event: FakeEvent {
                complete: false,
                query_error: None,
                sync_error: None,
            },
            completed,
        }];
        let allocation_ids = vec!["shared".to_owned(), "launch-only".to_owned()];
        let original = CudaMemoryError::Cuda(CudaError::Driver {
            operation: "cuLaunchKernel",
            code: 700,
        });
        let mut poisoned = false;

        let recovered = recover_launch_failure(
            original,
            &allocation_ids,
            &allocation_ids,
            &pending,
            &FakeStream(None),
            &mut policy,
            10,
            &mut poisoned,
        );

        assert!(matches!(
            recovered,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuLaunchKernel",
                code: 700
            })
        ));
        assert!(!poisoned);
        assert_eq!(
            policy.allocation("shared").unwrap().safe_after_tick,
            IN_FLIGHT
        );
        assert_eq!(
            policy.allocation("launch-only").unwrap().safe_after_tick,
            10
        );
    }

    #[test]
    fn launch_recovery_poisons_and_pins_every_touched_allocation_when_sync_fails() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "input");
        guarded_allocation(&mut policy, "output");
        let allocation_ids = vec!["input".to_owned(), "output".to_owned()];
        let original = CudaMemoryError::Cuda(CudaError::Driver {
            operation: "cuLaunchKernel",
            code: 700,
        });
        let mut poisoned = false;

        let recovered = recover_launch_failure(
            original,
            &allocation_ids,
            &allocation_ids,
            &[] as &[PendingTransfer<FakeEvent>],
            &FakeStream(Some(901)),
            &mut policy,
            10,
            &mut poisoned,
        );

        assert!(matches!(
            recovered,
            CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            })
        ));
        assert!(poisoned);
        for id in &allocation_ids {
            assert_eq!(policy.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
        }
    }

    #[test]
    fn injected_stream_synchronization_error_is_not_treated_as_success() {
        assert!(matches!(
            synchronize_stream(&FakeStream(Some(901))),
            Err(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            })
        ));
        assert!(synchronize_stream(&FakeStream(None)).is_ok());
    }

    // These tests exercise the exact transfer-state component owned by
    // CudaMemoryManager, rather than calling the free helper functions directly.
    #[test]
    fn manager_tracker_poll_and_admission_share_the_production_state() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "guarded");
        let completed = Arc::new(AtomicBool::new(false));
        let mut tracker = CudaTransferTracker {
            policy,
            pending: vec![PendingTransfer {
                id: 41,
                allocation_ids: vec!["guarded".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&completed),
            }],
        };

        // NOT_READY must preserve the manager-owned pending record and guard.
        assert_eq!(tracker.poll(10).unwrap(), 0);
        assert_eq!(tracker.pending.len(), 1);
        assert!(!completed.load(Ordering::Acquire));
        assert_eq!(
            tracker
                .policy
                .allocation("guarded")
                .unwrap()
                .safe_after_tick,
            IN_FLIGHT
        );

        // A query failure through the manager tracker must abort admission
        // before a plan can release any victim.
        tracker.pending[0].event.query_error = Some(719);
        assert!(matches!(
            tracker.plan_admission(MemoryTier::Vram, 8, 11),
            Err(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventQuery",
                code: 719
            }))
        ));
        assert_eq!(tracker.pending.len(), 1);
        assert!(tracker.policy.allocation("guarded").is_some());
        assert_eq!(
            tracker
                .policy
                .allocation("guarded")
                .unwrap()
                .safe_after_tick,
            IN_FLIGHT
        );
        assert!(!completed.load(Ordering::Acquire));
    }

    #[test]
    fn manager_tracker_wait_and_shared_event_retirement_preserve_guards() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "shared");
        let first = Arc::new(AtomicBool::new(false));
        let second = Arc::new(AtomicBool::new(false));
        let mut tracker = CudaTransferTracker {
            policy,
            pending: vec![
                PendingTransfer {
                    id: 42,
                    allocation_ids: vec!["shared".to_owned()],
                    event: FakeEvent {
                        complete: true,
                        query_error: None,
                        sync_error: None,
                    },
                    completed: Arc::clone(&first),
                },
                PendingTransfer {
                    id: 43,
                    allocation_ids: vec!["shared".to_owned()],
                    event: FakeEvent {
                        complete: false,
                        query_error: None,
                        sync_error: None,
                    },
                    completed: Arc::clone(&second),
                },
            ],
        };

        assert_eq!(tracker.poll(10).unwrap(), 1);
        assert!(first.load(Ordering::Acquire));
        assert!(!second.load(Ordering::Acquire));
        assert_eq!(tracker.pending.len(), 1);
        assert_eq!(
            tracker.policy.allocation("shared").unwrap().safe_after_tick,
            IN_FLIGHT
        );

        tracker.pending[0].event.complete = true;
        assert_eq!(tracker.poll(11).unwrap(), 1);
        assert!(second.load(Ordering::Acquire));
        assert!(tracker.pending.is_empty());
        assert_eq!(
            tracker.policy.allocation("shared").unwrap().safe_after_tick,
            11
        );
    }

    #[test]
    fn gather_indices_readback_waits_for_prior_compute_write_event() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "indices");
        guarded_allocation(&mut policy, "other");
        let completed = Arc::new(AtomicBool::new(false));
        let mut tracker = CudaTransferTracker {
            policy,
            pending: vec![PendingTransfer {
                id: 45,
                allocation_ids: vec!["indices".to_owned(), "other".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&completed),
            }],
        };

        tracker.wait_for_allocation("indices", 10).unwrap();

        assert!(tracker.pending.is_empty());
        assert!(completed.load(Ordering::Acquire));
        assert_eq!(
            tracker
                .policy
                .allocation("indices")
                .unwrap()
                .safe_after_tick,
            10
        );
        assert_eq!(
            tracker.policy.allocation("other").unwrap().safe_after_tick,
            10
        );
    }

    #[test]
    fn manager_tracker_waits_for_compute_inputs_and_output_from_transfer_stream() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "input");
        guarded_allocation(&mut policy, "output");
        let completed = Arc::new(AtomicBool::new(false));
        let mut tracker = CudaTransferTracker {
            policy,
            pending: vec![PendingTransfer {
                id: 47,
                allocation_ids: vec!["input".to_owned(), "output".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&completed),
            }],
        };

        tracker
            .wait_for_allocations(&["input", "output"], 13)
            .unwrap();

        assert!(tracker.pending.is_empty());
        assert!(completed.load(Ordering::Acquire));
        for id in ["input", "output"] {
            assert_eq!(tracker.policy.allocation(id).unwrap().safe_after_tick, 13);
        }
    }

    #[test]
    fn manager_tracker_waits_for_every_allocation_before_cross_stream_copy() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "pinned");
        guarded_allocation(&mut policy, "device");
        let completed = Arc::new(AtomicBool::new(false));
        let mut tracker = CudaTransferTracker {
            policy,
            pending: vec![PendingTransfer {
                id: 46,
                allocation_ids: vec!["device".to_owned(), "other".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: None,
                },
                completed: Arc::clone(&completed),
            }],
        };
        guarded_allocation(&mut tracker.policy, "other");

        tracker
            .wait_for_allocations(&["pinned", "device"], 10)
            .unwrap();

        assert!(tracker.pending.is_empty());
        assert!(completed.load(Ordering::Acquire));
        assert_eq!(
            tracker.policy.allocation("device").unwrap().safe_after_tick,
            10
        );
        assert_eq!(
            tracker.policy.allocation("other").unwrap().safe_after_tick,
            10
        );
        assert_eq!(
            tracker.policy.allocation("pinned").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn manager_tracker_wait_failure_keeps_event_and_every_guard() {
        let mut policy = fake_policy();
        guarded_allocation(&mut policy, "buffer");
        let completed = Arc::new(AtomicBool::new(false));
        let mut tracker = CudaTransferTracker {
            policy,
            pending: vec![PendingTransfer {
                id: 44,
                allocation_ids: vec!["buffer".to_owned()],
                event: FakeEvent {
                    complete: false,
                    query_error: None,
                    sync_error: Some(722),
                },
                completed: Arc::clone(&completed),
            }],
        };

        assert!(matches!(
            tracker.wait_for_allocation("buffer", 10),
            Err(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventSynchronize",
                code: 722
            }))
        ));
        assert_eq!(tracker.pending.len(), 1);
        assert!(!completed.load(Ordering::Acquire));
        assert_eq!(
            tracker.policy.allocation("buffer").unwrap().safe_after_tick,
            IN_FLIGHT
        );
    }

    #[test]
    fn transfer_token_clones_share_completion_state() {
        let completed = Arc::new(AtomicBool::new(false));
        let token = TransferToken {
            manager_id: 1,
            id: 2,
            allocation_ids: vec!["device".to_owned(), "pinned".to_owned()],
            completed: Arc::clone(&completed),
        };
        let clone = token.clone();

        clone.completed.store(true, Ordering::Release);
        assert!(token.completed.load(Ordering::Acquire));
    }

    #[test]
    fn logical_ticks_must_be_monotonic() {
        assert!(validate_monotonic_tick(None, 10).is_ok());
        assert!(validate_monotonic_tick(Some(10), 10).is_ok());
        assert!(validate_monotonic_tick(Some(10), 11).is_ok());
        assert!(matches!(
            validate_monotonic_tick(Some(10), 9),
            Err(CudaMemoryError::NonMonotonicTick {
                previous: 10,
                provided: 9
            })
        ));
    }

    #[test]
    fn release_guard_rejects_tick_before_safe_horizon() {
        assert!(matches!(
            ensure_release_safe("buffer", 10, 9),
            Err(CudaMemoryError::Policy(MemoryError::AllocationBusy(id))) if id == "buffer"
        ));
        assert!(ensure_release_safe("buffer", 10, 10).is_ok());
    }

    // ---- B2: manager-level fault injection for launch_tensor_op -------------
    // Each test drives the real manager (real driver, streams, events and
    // allocations) and injects only the failing API outcome. No compilation
    // check is treated as proof of recovery.

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_create_event_failure_leaves_every_allocation_releasable() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                create_event_code: Some(719),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventCreate",
                code: 719
            }))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            for id in &ids {
                assert!(manager.allocation(id).is_some());
            }
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_launch_failure_with_successful_sync_releases_every_allocation() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let before: Vec<u64> = {
            let manager = memory.manager();
            ids.iter()
                .map(|id| manager.allocation(id).unwrap().safe_after_tick)
                .collect()
        };
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                launch_code: Some(700),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuLaunchKernel",
                code: 700
            }))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            for (id, previous) in ids.iter().zip(before) {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, previous);
            }
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_launch_failure_with_sync_error_poisons_and_pins_all_allocations() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let used_before = memory.usage_bytes(MemoryTier::Vram);
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                launch_code: Some(700),
                stream_sync_code: Some(901),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            }))
        ));
        {
            let manager = memory.manager();
            assert!(manager.poisoned);
            for id in &ids {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
            }
            assert_eq!(manager.usage_bytes(MemoryTier::Vram), used_before);
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            assert!(matches!(
                manager.release(id, release_tick),
                Err(CudaMemoryError::ManagerPoisoned)
            ));
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_event_record_failure_with_successful_sync_lifts_every_guard() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                record_code: Some(702),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventRecord",
                code: 702
            }))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            for id in &ids {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, tick);
            }
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_event_record_failure_with_sync_error_preserves_gpu_guards() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let used_before = memory.usage_bytes(MemoryTier::Vram);
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                record_code: Some(702),
                stream_sync_code: Some(901),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            }))
        ));
        {
            let manager = memory.manager();
            assert!(manager.poisoned);
            for id in &ids {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
            }
            assert_eq!(manager.usage_bytes(MemoryTier::Vram), used_before);
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            assert!(matches!(
                manager.release(id, release_tick),
                Err(CudaMemoryError::ManagerPoisoned)
            ));
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_partial_guard_failure_with_successful_sync_lifts_only_installed_guards() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let before: Vec<u64> = {
            let manager = memory.manager();
            ids.iter()
                .map(|id| manager.allocation(id).unwrap().safe_after_tick)
                .collect()
        };
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                fail_guard_at: Some(1),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Policy(MemoryError::AllocationNotFound(_)))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            // The first guard was installed, then lifted on recovery.
            assert_eq!(manager.allocation(&ids[0]).unwrap().safe_after_tick, tick);
            // The failing and not-yet-installed guards keep their prior horizon.
            assert_eq!(
                manager.allocation(&ids[1]).unwrap().safe_after_tick,
                before[1]
            );
            assert_eq!(
                manager.allocation(&ids[2]).unwrap().safe_after_tick,
                before[2]
            );
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_partial_guard_failure_with_sync_error_poisons_and_pins_all_allocations() {
        let (memory, lhs, rhs, _output, ids) = launch_inputs();
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                fail_guard_at: Some(2),
                stream_sync_code: Some(901),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_add(&mut manager, &lhs, &rhs, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            }))
        ));
        {
            let manager = memory.manager();
            assert!(manager.poisoned);
            for id in &ids {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
            }
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            assert!(matches!(
                manager.release(id, release_tick),
                Err(CudaMemoryError::ManagerPoisoned)
            ));
        }
    }

    // ---- B3: manager-level fault injection for the M10 launch path -----------
    //
    // The M10 diffusion primitives share `launch_tensor_op`, the event tracker
    // and the recovery boundary, but they install their guards on their own
    // branch. These tests inject failures on that branch and require exactly the
    // same fail-closed behaviour as the M8 path.

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_m10_launch_failure_with_successful_sync_releases_every_allocation() {
        let (memory, input, weight, _output, ids) = m10_launch_inputs();
        let before: Vec<u64> = {
            let manager = memory.manager();
            ids.iter()
                .map(|id| manager.allocation(id).unwrap().safe_after_tick)
                .collect()
        };
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                launch_code: Some(700),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_m10_linear(&mut manager, &input, &weight, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuLaunchKernel",
                code: 700
            }))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            for (id, previous) in ids.iter().zip(before) {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, previous);
            }
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_m10_launch_failure_with_sync_error_poisons_and_pins_all_allocations() {
        let (memory, input, weight, _output, ids) = m10_launch_inputs();
        let used_before = memory.usage_bytes(MemoryTier::Vram);
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                launch_code: Some(700),
                stream_sync_code: Some(901),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_m10_linear(&mut manager, &input, &weight, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuStreamSynchronize",
                code: 901
            }))
        ));
        {
            let manager = memory.manager();
            assert!(manager.poisoned);
            for id in &ids {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, IN_FLIGHT);
            }
            assert_eq!(manager.usage_bytes(MemoryTier::Vram), used_before);
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            assert!(matches!(
                manager.release(id, release_tick),
                Err(CudaMemoryError::ManagerPoisoned)
            ));
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_m10_partial_guard_failure_with_successful_sync_lifts_only_installed_guards() {
        let (memory, input, weight, _output, ids) = m10_launch_inputs();
        let before: Vec<u64> = {
            let manager = memory.manager();
            ids.iter()
                .map(|id| manager.allocation(id).unwrap().safe_after_tick)
                .collect()
        };
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                fail_guard_at: Some(1),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_m10_linear(&mut manager, &input, &weight, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Policy(MemoryError::AllocationNotFound(_)))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            // The input guard was installed, then lifted on recovery.
            assert_eq!(manager.allocation(&ids[0]).unwrap().safe_after_tick, tick);
            // The failing and not-yet-installed guards keep their prior horizon.
            assert_eq!(
                manager.allocation(&ids[1]).unwrap().safe_after_tick,
                before[1]
            );
            assert_eq!(
                manager.allocation(&ids[2]).unwrap().safe_after_tick,
                before[2]
            );
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver; fault injection targets the real manager"]
    fn injected_m10_event_record_failure_with_successful_sync_lifts_every_guard() {
        let (memory, input, weight, _output, ids) = m10_launch_inputs();
        let tick = memory.tick();
        let error = {
            let _faults = FaultGuard::set(launch_faults::Faults {
                record_code: Some(702),
                ..Default::default()
            });
            let mut manager = memory.manager_mut();
            launch_m10_linear(&mut manager, &input, &weight, &ids, tick).err()
        };
        assert!(matches!(
            error,
            Some(CudaMemoryError::Cuda(CudaError::Driver {
                operation: "cuEventRecord",
                code: 702
            }))
        ));
        {
            let manager = memory.manager();
            assert!(!manager.poisoned);
            assert!(manager.transfers.pending.is_empty());
            for id in &ids {
                assert_eq!(manager.allocation(id).unwrap().safe_after_tick, tick);
            }
        }
        let release_tick = memory.tick();
        let mut manager = memory.manager_mut();
        for id in &ids {
            manager.release(id, release_tick).unwrap();
        }
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 0);
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn hardware_poll_retires_completed_transfer_before_admission_without_wait() {
        use std::time::{Duration, Instant};

        let budgets = MemoryBudgets {
            vram_soft_bytes: 1024 * 1024,
            vram_hard_bytes: 1024 * 1024,
            host_bytes: 2 * 1024 * 1024,
            pinned_host_bytes: 64 * 1024,
            expert_cache_target_bytes: 0,
            expert_cache_max_bytes: 0,
        };
        let mut manager =
            CudaMemoryManager::new(0, budgets, EvictionPolicy::Lru).expect("CUDA memory manager");
        manager
            .allocate_pinned("host", 4096, 1)
            .expect("pinned allocation");
        manager
            .allocate_device("victim", 768 * 1024, 2, false)
            .expect("victim allocation");
        let expected = vec![0x5a_u8; 4096];
        manager
            .write_pinned("host", 0, &expected, 3)
            .expect("pinned write");
        manager
            .copy_h2d("host", "victim", expected.len(), 4)
            .expect("H2D enqueue");

        // Exercise the actual manager-level polling API until the event is
        // positively completed and retired. No token wait or allocation wait
        // is permitted in this scenario.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut tick = 5_u64;
        let retired = loop {
            let count = manager
                .poll_completed_transfers(tick)
                .expect("non-blocking transfer poll");
            tick += 1;
            if count == 1 {
                break count;
            }
            assert!(
                Instant::now() < deadline,
                "completed H2D event was not retired within the deadline"
            );
            std::thread::yield_now();
        };
        assert_eq!(retired, 1);
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 768 * 1024);

        // Admission pressure must now evict the completed victim without an
        // explicit wait_for_transfer or wait_for_allocation call.
        manager
            .allocate_device("replacement", 512 * 1024, tick, false)
            .expect("admission after poll-driven retirement");
        assert_eq!(manager.usage_bytes(MemoryTier::Vram), 512 * 1024);
        assert!(matches!(
            manager.release("victim", tick + 1),
            Err(CudaMemoryError::UnknownAllocation(id)) if id == "victim"
        ));
        manager
            .release("replacement", tick + 1)
            .expect("replacement release");
        manager.release("host", tick + 1).expect("pinned release");
        println!(
            "M5-HW-POLL-01 retired={retired}; admission evicted completed victim without explicit wait"
        );
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn cuda_manager_reports_device_memory() {
        let gib = 1024_u64.pow(3);
        let budgets = MemoryBudgets {
            vram_soft_bytes: 26 * gib,
            vram_hard_bytes: 28 * gib,
            host_bytes: 80 * gib,
            pinned_host_bytes: 8 * gib,
            expert_cache_target_bytes: 14 * gib,
            expert_cache_max_bytes: 16 * gib,
        };
        let mut manager = CudaMemoryManager::new(0, budgets, EvictionPolicy::Lru).unwrap();
        let (free, total) = manager.driver.memory_info().unwrap();
        assert!(free <= total);
        assert!(manager.device_info().compute_capability.is_some());
        let peer_driver = CudaDriver::new(0).unwrap();
        assert!(manager.driver.shares_context_with(&peer_driver));

        let expected = b"clay";
        manager
            .allocate_pinned("host", expected.len() as u64, 1)
            .unwrap();
        manager
            .allocate_device("device", expected.len() as u64, 1, false)
            .unwrap();
        manager.write_pinned("host", 0, expected, 2).unwrap();
        let h2d = manager
            .copy_h2d("host", "device", expected.len(), 3)
            .unwrap();
        // Polling is explicitly non-blocking; the transfer may or may not have
        // completed by this point. Either result is valid.
        let _ = manager.is_transfer_complete(&h2d).unwrap();
        manager.wait_for_transfer(&h2d, 4).unwrap();
        let d2h = manager
            .copy_d2h("device", "host", expected.len(), 5)
            .unwrap();
        manager.wait_for_transfer(&d2h, 6).unwrap();
        assert_eq!(
            manager.read_pinned("host", 0, expected.len(), 7).unwrap(),
            expected
        );
        manager.release("device", 8).unwrap();
        manager.release("host", 8).unwrap();
    }
}
