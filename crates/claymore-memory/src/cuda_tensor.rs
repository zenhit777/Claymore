//! CUDA tensor execution integrated with the Claymore memory policy.
//!
//! This adapter is the only M8 path that allocates VRAM tensor outputs. Every
//! allocation goes through `CudaMemoryManager::allocate_device`, which applies
//! the configured admission/eviction policy and the driver's free-memory check.
//! Kernel work is tracked by real CUDA events through the same pending-work
//! tracker used for H2D/D2H transfers, so buffers stay protected until the
//! event has been waited on. Tensors remain owned by the caller; the scheduler
//! only ever sees task ids and descriptors, never tensor values.

use std::any::Any;
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::BTreeMap;
use std::rc::Rc;

use claymore_core::MemoryTier;
use claymore_cuda::CudaDeviceInfo;
use claymore_device::{DType, DeviceBuffer, DeviceError, DeviceInstanceId};
use claymore_scheduler::{TaskExecutor, TaskId, TaskKind, TaskSnapshot};
use claymore_tensor::{
    AliasRule, BackendCapabilities, Bf16, LayoutRequirement, OpError, OpKind, OpSupport, Tensor,
    TensorComputeBackend, TensorLayout, TensorOp,
};
use thiserror::Error;

use crate::{CudaMemoryError, CudaMemoryManager, EvictionPolicy, MemoryBudgets, MemorySnapshot};

/// Dtype-neutral backend identifier used in dispatch plans and error messages.
pub const CUDA_BACKEND_NAME: &str = "cuda-native";

fn validate_tensor_owner<T>(
    buffer_owner: &Rc<T>,
    expected_owner: &Rc<T>,
) -> Result<(), CudaTensorError> {
    if Rc::ptr_eq(buffer_owner, expected_owner) {
        Ok(())
    } else {
        Err(CudaTensorError::ForeignOwner)
    }
}

fn validate_contiguous_transfer_layout(layout: &TensorLayout) -> Result<(), CudaTensorError> {
    if layout.is_contiguous() {
        Ok(())
    } else {
        Err(CudaTensorError::NonContiguousLayout)
    }
}

fn checked_tensor_window(
    offset_bytes: usize,
    span_bytes: usize,
    allocation_len: usize,
) -> Result<(usize, usize), CudaMemoryError> {
    let end = offset_bytes
        .checked_add(span_bytes)
        .ok_or(CudaMemoryError::Cuda(
            claymore_cuda::CudaError::SizeOverflow,
        ))?;
    if end > allocation_len {
        return Err(CudaMemoryError::Cuda(
            claymore_cuda::CudaError::BufferTooSmall {
                requested: end,
                capacity: allocation_len,
            },
        ));
    }
    Ok((offset_bytes, end))
}

/// Release temporary pinned staging when an operation fails. The cleanup
/// attempt is deliberately best-effort: if the manager cannot prove that a
/// transfer is quiescent, its release path retains the allocation and guards.
fn cleanup_staging_on_error<T>(
    result: Result<T, CudaTensorError>,
    cleanup: impl FnOnce() -> Result<(), CudaMemoryError>,
) -> Result<T, CudaTensorError> {
    match result {
        Ok(value) => Ok(value),
        Err(operation_error) => match cleanup() {
            Ok(()) => Err(operation_error),
            // A failed cleanup can mean CUDA work is still in flight. Surface
            // that error rather than hiding the manager's safety state.
            Err(cleanup_error) => Err(cleanup_error.into()),
        },
    }
}

#[derive(Debug, Error)]
pub enum CudaTensorError {
    #[error(transparent)]
    Memory(#[from] CudaMemoryError),
    #[error(transparent)]
    Tensor(#[from] claymore_tensor::TensorError),
    #[error(transparent)]
    Op(#[from] OpError),
    #[error(
        "only F32 and BF16 tensors are implemented on the CUDA backend (FP16 is not supported)"
    )]
    UnsupportedDType,
    #[error("tensor storage is not a CUDA-managed buffer")]
    ForeignBuffer,
    #[error("CUDA tensor release failed: {0}")]
    ReleaseFailed(String),
    #[error("tensor inputs belong to a different CUDA memory owner")]
    ForeignOwner,
    #[error("CUDA tensor transfers require a contiguous layout")]
    NonContiguousLayout,
    #[error("float byte count does not match the tensor layout")]
    ValueCountMismatch,
}

fn map_backend_error(error: CudaTensorError) -> OpError {
    match error {
        // Preserve operation/data-contract errors produced before the kernel
        // launch. Wrapping these as generic backend failures would make the
        // CUDA path observably diverge from the CPU reference.
        CudaTensorError::Op(error) | CudaTensorError::Memory(CudaMemoryError::Tensor(error)) => {
            error
        }
        other => OpError::Backend {
            backend: CUDA_BACKEND_NAME,
            reason: other.to_string(),
        },
    }
}

fn release_owned_buffer(
    released: &mut bool,
    release: impl FnOnce() -> Result<(), DeviceError>,
) -> Result<(), DeviceError> {
    if *released {
        return Ok(());
    }
    release()?;
    *released = true;
    Ok(())
}

struct CudaTensorInner {
    manager: RefCell<CudaMemoryManager>,
    next_tick: Cell<u64>,
    next_id: Cell<u64>,
    device_id: String,
    instance_id: DeviceInstanceId,
    device_info: CudaDeviceInfo,
}

impl CudaTensorInner {
    fn tick(&self) -> u64 {
        let tick = self.next_tick.get() + 1;
        self.next_tick.set(tick);
        tick
    }

    fn id(&self, purpose: &str) -> String {
        let sequence = self.next_id.get() + 1;
        self.next_id.set(sequence);
        format!("m8-{purpose}-{sequence}")
    }
}

/// Owner-thread handle to CUDA tensor allocations. It is deliberately
/// `!Send + !Sync`: CUDA primary-context resources must stay on the thread
/// that created them.
pub struct CudaTensorMemory {
    inner: Rc<CudaTensorInner>,
}

impl Clone for CudaTensorMemory {
    fn clone(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }
}

impl CudaTensorMemory {
    pub fn new(
        ordinal: u32,
        budgets: MemoryBudgets,
        eviction: EvictionPolicy,
    ) -> Result<Self, CudaTensorError> {
        let manager = CudaMemoryManager::new(ordinal, budgets, eviction)?;
        let device_info = manager.device_info().clone();
        let device_id = device_info.name.clone();
        Ok(Self {
            inner: Rc::new(CudaTensorInner {
                manager: RefCell::new(manager),
                next_tick: Cell::new(0),
                next_id: Cell::new(0),
                device_id,
                instance_id: DeviceInstanceId::new(),
                device_info,
            }),
        })
    }

    /// Build a tensor memory owner on top of an existing `CudaMemoryManager`
    /// (the streaming executor and the CUDA graph must share one admission
    /// owner, never two parallel managers).
    pub fn from_manager(manager: CudaMemoryManager) -> Result<Self, CudaTensorError> {
        let device_info = manager.device_info().clone();
        let device_id = device_info.name.clone();
        Ok(Self {
            inner: Rc::new(CudaTensorInner {
                manager: RefCell::new(manager),
                next_tick: Cell::new(0),
                next_id: Cell::new(0),
                device_id,
                instance_id: DeviceInstanceId::new(),
                device_info,
            }),
        })
    }

    /// Next monotonic logical tick shared by this memory owner and every
    /// tensor buffer it manages. Callers driving low-level launch/wait APIs
    /// must use this clock instead of inventing ticks.
    pub fn tick(&self) -> u64 {
        self.inner.tick()
    }

    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.inner.device_info
    }

    /// Explicitly release a managed tensor while retaining its owner handle.
    ///
    /// Unlike relying on Drop, this method reports CUDA release failures and
    /// leaves the tensor storage available for a later retry.
    pub fn release_tensor(&self, tensor: &mut Tensor) -> Result<(), CudaTensorError> {
        let buffer = managed_mut(tensor)?;
        validate_tensor_owner(&buffer.inner, &self.inner)?;
        if buffer.released {
            return Ok(());
        }
        buffer
            .release()
            .map_err(|error| CudaTensorError::ReleaseFailed(error.to_string()))
    }

    /// Identity of the policy/backend allocation backing a managed tensor.
    pub fn buffer_id(&self, tensor: &Tensor) -> Result<String, CudaTensorError> {
        let buffer = managed(tensor)?;
        validate_tensor_owner(&buffer.inner, &self.inner)?;
        Ok(buffer.id.clone())
    }

    pub fn usage_bytes(&self, tier: MemoryTier) -> u64 {
        self.inner.manager.borrow().usage_bytes(tier)
    }

    pub fn snapshot(
        &self,
        host_total_bytes: u64,
        host_available_bytes: u64,
    ) -> Result<MemorySnapshot, CudaTensorError> {
        Ok(self
            .inner
            .manager
            .borrow()
            .snapshot(host_total_bytes, host_available_bytes)?)
    }

    pub fn manager(&self) -> Ref<'_, CudaMemoryManager> {
        self.inner.manager.borrow()
    }

    pub fn manager_mut(&self) -> RefMut<'_, CudaMemoryManager> {
        self.inner.manager.borrow_mut()
    }

    /// Allocate a fresh VRAM-backed tensor through the memory policy.
    /// F32 (4 bytes/element) and BF16 (2 bytes/element) are supported;
    /// FP16 and metadata-only dtypes are explicitly refused.
    pub fn allocate_tensor(
        &self,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<Tensor, CudaTensorError> {
        if !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(CudaTensorError::UnsupportedDType);
        }
        let layout = TensorLayout::contiguous(shape, dtype)?;
        let bytes =
            u64::try_from(layout.span_bytes()).map_err(|_| CudaMemoryError::ZeroSizedAllocation)?;
        let id = self.inner.id("vram");
        let mut manager = self.inner.manager.borrow_mut();
        manager.allocate_device(id.clone(), bytes, self.inner.tick(), false)?;
        // A live Tensor owns its VRAM allocation. Admission eviction must not
        // invalidate that handle while it is still used by a later operation.
        if let Err(error) = manager.pin_allocation(&id) {
            let _ = manager.release(&id, self.inner.tick());
            return Err(error.into());
        }
        let storage = ManagedCudaBuffer {
            inner: Rc::clone(&self.inner),
            id,
            len: layout.span_bytes(),
            device_id: self.inner.device_id.clone(),
            instance_id: self.inner.instance_id,
            released: false,
        };
        Ok(Tensor::with_layout(Box::new(storage), layout, 0)?)
    }

    /// Allocate an expert-cache tensor through the shared manager. Unlike a
    /// transient tensor, its allocation is pinned against automatic eviction
    /// for the entire lifetime of the returned Tensor owner.
    pub fn allocate_expert_tensor(
        &self,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<Tensor, CudaTensorError> {
        if !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(CudaTensorError::UnsupportedDType);
        }
        let layout = TensorLayout::contiguous(shape, dtype)?;
        let bytes =
            u64::try_from(layout.span_bytes()).map_err(|_| CudaMemoryError::ZeroSizedAllocation)?;
        let id = self.inner.id("expert");
        let mut manager = self.inner.manager.borrow_mut();
        manager.allocate_device(id.clone(), bytes, self.inner.tick(), true)?;
        if let Err(error) = manager.pin_allocation(&id) {
            let _ = manager.release(&id, self.inner.tick());
            return Err(error.into());
        }
        let storage = ManagedCudaBuffer {
            inner: Rc::clone(&self.inner),
            id,
            len: layout.span_bytes(),
            device_id: self.inner.device_id.clone(),
            instance_id: self.inner.instance_id,
            released: false,
        };
        Ok(Tensor::with_layout(Box::new(storage), layout, 0)?)
    }

    /// Allocate a BF16 expert matrix in the shared, pinned VRAM cache.
    pub fn allocate_expert_bf16_tensor(
        &self,
        shape: Vec<usize>,
    ) -> Result<Tensor, CudaTensorError> {
        self.allocate_expert_tensor(shape, DType::BF16)
    }

    /// Upload resident BF16 expert weights. The returned tensor owns a pinned
    /// expert allocation and must be retained by the CUDA expert cache.
    pub fn upload_expert_bf16(
        &self,
        shape: Vec<usize>,
        values: &[Bf16],
    ) -> Result<Tensor, CudaTensorError> {
        let tensor = self.allocate_expert_tensor(shape, DType::BF16)?;
        if values.len() != tensor.layout().numel() {
            return Err(CudaTensorError::ValueCountMismatch);
        }
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        self.upload_bytes(&tensor, &bytes)?;
        Ok(tensor)
    }

    /// Upload one BF16 range into an existing expert allocation. This keeps
    /// checkpoint-to-VRAM transfers bounded instead of materializing an entire
    /// expert in a second host-side staging vector.
    pub fn upload_expert_bf16_chunk(
        &self,
        tensor: &Tensor,
        element_offset: usize,
        values: &[Bf16],
    ) -> Result<(), CudaTensorError> {
        if tensor.layout().dtype() != DType::BF16 {
            return Err(CudaTensorError::UnsupportedDType);
        }
        let end = element_offset
            .checked_add(values.len())
            .ok_or(CudaTensorError::ValueCountMismatch)?;
        if end > tensor.layout().numel() {
            return Err(CudaTensorError::ValueCountMismatch);
        }
        let byte_offset = element_offset
            .checked_mul(2)
            .ok_or(CudaTensorError::ValueCountMismatch)?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        self.upload_bytes_range(tensor, byte_offset, &bytes)
    }

    /// Upload explicit F32 values through pinned staging and a real H2D event.
    pub fn upload_f32(&self, shape: Vec<usize>, values: &[f32]) -> Result<Tensor, CudaTensorError> {
        let tensor = self.allocate_tensor(shape, DType::F32)?;
        let expected = tensor.layout().numel();
        if values.len() != expected {
            return Err(CudaTensorError::ValueCountMismatch);
        }
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        self.upload_bytes(&tensor, &bytes)?;
        Ok(tensor)
    }

    /// Read tensor values back through pinned staging. The D2H event is waited
    /// on before the bytes are returned.
    pub fn download_f32(&self, tensor: &Tensor) -> Result<Vec<f32>, CudaTensorError> {
        if tensor.layout().dtype() != DType::F32 {
            return Err(CudaTensorError::UnsupportedDType);
        }
        let bytes = self.download_bytes(tensor)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes(chunk.try_into().expect("four-byte f32 chunk")))
            .collect())
    }

    /// Upload explicit BF16 values through pinned staging and a real H2D event.
    /// The 16-bit patterns are written verbatim: no FP32 conversion occurs on
    /// the host side of the transfer.
    pub fn upload_bf16(
        &self,
        shape: Vec<usize>,
        values: &[Bf16],
    ) -> Result<Tensor, CudaTensorError> {
        let tensor = self.allocate_tensor(shape, DType::BF16)?;
        if values.len() != tensor.layout().numel() {
            return Err(CudaTensorError::ValueCountMismatch);
        }
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        self.upload_bytes(&tensor, &bytes)?;
        Ok(tensor)
    }

    /// Read BF16 patterns back through pinned staging. The D2H event is waited
    /// on before the bytes are returned and reinterpreted as 16-bit values.
    pub fn download_bf16(&self, tensor: &Tensor) -> Result<Vec<Bf16>, CudaTensorError> {
        if tensor.layout().dtype() != DType::BF16 {
            return Err(CudaTensorError::UnsupportedDType);
        }
        let bytes = self.download_bytes(tensor)?;
        Ok(bytes
            .chunks_exact(2)
            .map(|chunk| Bf16::from_ne_bytes(chunk.try_into().expect("two-byte bf16 chunk")))
            .collect())
    }

    fn upload_bytes(&self, tensor: &Tensor, bytes: &[u8]) -> Result<(), CudaTensorError> {
        if bytes.len() != tensor.layout().span_bytes() {
            return Err(CudaTensorError::ValueCountMismatch);
        }
        self.upload_bytes_range(tensor, 0, bytes)
    }

    fn upload_bytes_range(
        &self,
        tensor: &Tensor,
        relative_offset: usize,
        bytes: &[u8],
    ) -> Result<(), CudaTensorError> {
        validate_contiguous_transfer_layout(tensor.layout())?;
        let buffer = managed(tensor)?;
        validate_tensor_owner(&buffer.inner, &self.inner)?;
        let absolute_offset = tensor
            .offset_bytes()
            .checked_add(relative_offset)
            .ok_or(CudaMemoryError::ZeroSizedAllocation)?;
        let (offset, end) = checked_tensor_window(absolute_offset, bytes.len(), buffer.len())?;
        let byte_len = end - offset;
        let device_id = buffer.id.clone();
        let host_id = self.inner.id("h2d");
        let pinned_bytes =
            u64::try_from(byte_len).map_err(|_| CudaMemoryError::ZeroSizedAllocation)?;
        let mut manager = self.inner.manager.borrow_mut();
        manager.allocate_pinned(host_id.clone(), pinned_bytes, self.inner.tick())?;
        let operation = (|| {
            manager.write_pinned(&host_id, 0, bytes, self.inner.tick())?;
            let token = manager.copy_h2d_range(
                &host_id,
                &device_id,
                offset,
                byte_len,
                self.inner.tick(),
            )?;
            manager.wait_for_transfer(&token, self.inner.tick())?;
            Ok::<(), CudaTensorError>(())
        })();
        cleanup_staging_on_error(operation, || {
            manager.release(&host_id, self.inner.tick()).map(|_| ())
        })?;
        manager.release(&host_id, self.inner.tick())?;
        Ok(())
    }

    fn download_bytes(&self, tensor: &Tensor) -> Result<Vec<u8>, CudaTensorError> {
        validate_contiguous_transfer_layout(tensor.layout())?;
        let buffer = managed(tensor)?;
        validate_tensor_owner(&buffer.inner, &self.inner)?;
        let (offset, end) = checked_tensor_window(
            tensor.offset_bytes(),
            tensor.layout().span_bytes(),
            buffer.len(),
        )?;
        let byte_len = end - offset;
        let device_id = buffer.id.clone();
        let host_id = self.inner.id("d2h");
        let mut manager = self.inner.manager.borrow_mut();
        manager.allocate_pinned(
            host_id.clone(),
            u64::try_from(byte_len).map_err(|_| CudaMemoryError::ZeroSizedAllocation)?,
            self.inner.tick(),
        )?;
        let operation = (|| {
            let token = manager.copy_d2h_range(
                &device_id,
                &host_id,
                offset,
                byte_len,
                self.inner.tick(),
            )?;
            manager.wait_for_transfer(&token, self.inner.tick())?;
            Ok::<Vec<u8>, CudaTensorError>(manager.read_pinned(
                &host_id,
                0,
                byte_len,
                self.inner.tick(),
            )?)
        })();
        let bytes = cleanup_staging_on_error(operation, || {
            // A failed wait may mean DMA is still active. The manager's
            // release path waits for tracked work and refuses unsafe frees.
            manager.release(&host_id, self.inner.tick()).map(|_| ())
        })?;
        manager.release(&host_id, self.inner.tick())?;
        Ok(bytes)
    }
}

/// VRAM allocation owned by `CudaTensorMemory`. Releasing the buffer asks the
/// manager to wait for outstanding events, free the physical allocation and
/// only then remove the policy accounting entry.
struct ManagedCudaBuffer {
    inner: Rc<CudaTensorInner>,
    id: String,
    len: usize,
    device_id: String,
    instance_id: DeviceInstanceId,
    released: bool,
}

impl DeviceBuffer for ManagedCudaBuffer {
    fn device_id(&self) -> &str {
        &self.device_id
    }

    fn device_instance_id(&self) -> DeviceInstanceId {
        self.instance_id
    }

    fn tier(&self) -> MemoryTier {
        MemoryTier::Vram
    }

    fn len(&self) -> usize {
        self.len
    }

    fn release(&mut self) -> Result<(), DeviceError> {
        let inner = &self.inner;
        let id = &self.id;
        release_owned_buffer(&mut self.released, || {
            let tick = inner.tick();
            // Keep owner protection installed until physical deallocation is confirmed.
            // confirm_owner_release removes the pin only with allocation removal.
            inner
                .manager
                .borrow_mut()
                .release(id, tick)
                .map(|_| ())
                .map_err(|error| DeviceError::ReleaseFailed(error.to_string()))
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Drop for ManagedCudaBuffer {
    fn drop(&mut self) {
        // Explicit owners (notably the expert cache) release fallibly before
        // dropping. Keep this best-effort fallback for ordinary temporary
        // tensors, but never issue a second release after success.
        if !self.released {
            let _ = self.release();
        }
    }
}

fn managed_mut(tensor: &mut Tensor) -> Result<&mut ManagedCudaBuffer, CudaTensorError> {
    tensor
        .storage_mut()
        .as_any_mut()
        .downcast_mut::<ManagedCudaBuffer>()
        .ok_or(CudaTensorError::ForeignBuffer)
}

fn managed(tensor: &Tensor) -> Result<&ManagedCudaBuffer, CudaTensorError> {
    tensor
        .storage()
        .as_any()
        .downcast_ref::<ManagedCudaBuffer>()
        .ok_or(CudaTensorError::ForeignBuffer)
}

const CUDA_OPS: [OpSupport; 56] = {
    const fn entry(kind: OpKind, dtype: DType) -> OpSupport {
        OpSupport {
            kind,
            dtype,
            input_tier: MemoryTier::Vram,
            output_tier: MemoryTier::Vram,
            layout: LayoutRequirement::Contiguous,
            alias_rule: AliasRule::ReadOnlyInputsFreshOutput,
        }
    }
    [
        entry(OpKind::Add, DType::F32),
        entry(OpKind::Add, DType::BF16),
        entry(OpKind::MatMul, DType::F32),
        entry(OpKind::MatMul, DType::BF16),
        entry(OpKind::SoftmaxLastDim, DType::F32),
        entry(OpKind::SoftmaxLastDim, DType::BF16),
        entry(OpKind::RmsNorm, DType::F32),
        entry(OpKind::RmsNorm, DType::BF16),
        entry(OpKind::Linear, DType::F32),
        entry(OpKind::Linear, DType::BF16),
        entry(OpKind::RotaryEmbed, DType::F32),
        entry(OpKind::RotaryEmbed, DType::BF16),
        entry(OpKind::Attention, DType::F32),
        entry(OpKind::Attention, DType::BF16),
        entry(OpKind::SoftCap, DType::F32),
        entry(OpKind::SoftCap, DType::BF16),
        entry(OpKind::Scale, DType::F32),
        entry(OpKind::Scale, DType::BF16),
        entry(OpKind::ScaleScalar, DType::F32),
        entry(OpKind::ScaleScalar, DType::BF16),
        entry(OpKind::Widen, DType::BF16),
        entry(OpKind::RouterTopK, DType::F32),
        entry(OpKind::GeluMulUp, DType::F32),
        entry(OpKind::GeluMulUp, DType::BF16),
        entry(OpKind::GatherRows, DType::F32),
        entry(OpKind::GatherRows, DType::BF16),
        entry(OpKind::ScatterAdd, DType::F32),
        entry(OpKind::ScatterAdd, DType::BF16),
        entry(OpKind::EmbedGather, DType::F32),
        entry(OpKind::EmbedGather, DType::BF16),
        entry(OpKind::RowMask, DType::F32),
        entry(OpKind::RowMask, DType::BF16),
        entry(OpKind::ScaleBias, DType::F32),
        entry(OpKind::ScaleBias, DType::BF16),
        // M11.5 Clover primitives. The GDN slots and the Clover router are
        // FP32 in storage by contract (the activation rounding precision is a
        // separate `GdnOutputDType` argument, never the tensor dtype), so no
        // BF16 entry exists for them.
        entry(OpKind::GdnGates, DType::F32),
        entry(OpKind::CausalConvSilu, DType::F32),
        entry(OpKind::BlockConvSilu, DType::F32),
        entry(OpKind::RecurrentCommit, DType::F32),
        entry(OpKind::BlockPreview, DType::F32),
        entry(OpKind::RmsNormSiluGate, DType::F32),
        entry(OpKind::RmsNormSiluGate, DType::BF16),
        entry(OpKind::SiluMulUp, DType::F32),
        entry(OpKind::SiluMulUp, DType::BF16),
        entry(OpKind::RouterTopKClover, DType::F32),
        // Clover tensor-dtype-preserving primitives.
        entry(OpKind::RmsNormZeroCentered, DType::F32),
        entry(OpKind::RmsNormZeroCentered, DType::BF16),
        entry(OpKind::RotaryEmbedPartial, DType::F32),
        entry(OpKind::RotaryEmbedPartial, DType::BF16),
        entry(OpKind::AttentionFp32Scores, DType::F32),
        entry(OpKind::AttentionFp32Scores, DType::BF16),
        entry(OpKind::AttentionOutputGate, DType::F32),
        entry(OpKind::AttentionOutputGate, DType::BF16),
        entry(OpKind::Sigmoid, DType::F32),
        entry(OpKind::Sigmoid, DType::BF16),
        entry(OpKind::Mul, DType::F32),
        entry(OpKind::Mul, DType::BF16),
    ]
};

/// Native CUDA backend for the M8 operation set. It never reads host bytes
/// implicitly: inputs must already be VRAM tensors from the same memory owner.
pub struct CudaTensorBackend {
    memory: CudaTensorMemory,
    inner: Rc<CudaTensorInner>,
}

impl CudaTensorBackend {
    pub fn new(memory: &CudaTensorMemory) -> Self {
        Self {
            memory: memory.clone(),
            inner: Rc::clone(&memory.inner),
        }
    }
}

impl TensorComputeBackend for CudaTensorBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: CUDA_BACKEND_NAME,
            device_kind: claymore_device::DeviceKind::Cuda,
            supported_ops: &CUDA_OPS,
        }
    }

    fn execute(&self, op: &TensorOp<'_>) -> Result<Tensor, OpError> {
        let validated = op.validate()?;
        let backend_error = map_backend_error;
        let mut input_ids = Vec::with_capacity(op.inputs().len());
        for input in op.inputs() {
            let buffer = managed(input).map_err(backend_error)?;
            if !Rc::ptr_eq(&buffer.inner, &self.inner) {
                return Err(OpError::MixedDevices);
            }
            input_ids.push(buffer.id.clone());
        }
        // The output dtype is the contract's, not the input's: `Widen` is the
        // only cross-dtype operation (BF16 in, F32 out).
        let output = self
            .memory
            .allocate_tensor(validated.shape, validated.output_dtype)
            .map_err(backend_error)?;
        let output_id = managed(&output).map_err(backend_error)?.id.clone();
        let input_refs: Vec<&str> = input_ids.iter().map(String::as_str).collect();
        let result = (|| -> Result<(), CudaTensorError> {
            let mut manager = self.inner.manager.borrow_mut();
            let launch_tick = self.inner.tick();
            let token = manager.launch_tensor_op(op, &input_refs, &output_id, launch_tick)?;
            let wait_tick = self.inner.tick();
            manager.wait_for_transfer(&token, wait_tick)?;
            Ok(())
        })();
        if let Err(error) = result {
            // Dropping the output releases the allocation through the manager.
            return Err(backend_error(error));
        }
        Ok(output)
    }
}

/// Payload stored by the scheduler-facing executor. Tensors are owned here,
/// never by `Scheduler`, which continues to see only task ids and states.
pub enum CudaTensorTask {
    Add {
        lhs: Tensor,
        rhs: Tensor,
    },
    MatMul {
        lhs: Tensor,
        rhs: Tensor,
    },
    SoftmaxLastDim {
        input: Tensor,
    },
    RmsNorm {
        input: Tensor,
        scale: Tensor,
        epsilon: f32,
    },
    Linear {
        input: Tensor,
        weight: Tensor,
    },
    RotaryEmbed {
        input: Tensor,
        cos: Tensor,
        sin: Tensor,
    },
    Attention {
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Option<Tensor>,
        scale: f32,
    },
    SoftCap {
        input: Tensor,
        cap: f32,
    },
    Scale {
        input: Tensor,
        factor: Tensor,
    },
    ScaleScalar {
        input: Tensor,
        factor: f32,
    },
    RmsNormZeroCentered {
        input: Tensor,
        scale: Tensor,
        epsilon: f32,
    },
    RotaryEmbedPartial {
        input: Tensor,
        cos: Tensor,
        sin: Tensor,
    },
    AttentionFp32Scores {
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Option<Tensor>,
        scale: f32,
    },
    AttentionOutputGate {
        attention: Tensor,
        gate: Tensor,
    },
    Sigmoid {
        input: Tensor,
    },
    Mul {
        lhs: Tensor,
        rhs: Tensor,
    },
}

impl CudaTensorTask {
    pub fn as_op(&self) -> TensorOp<'_> {
        match self {
            CudaTensorTask::Add { lhs, rhs } => TensorOp::Add { lhs, rhs },
            CudaTensorTask::MatMul { lhs, rhs } => TensorOp::MatMul { lhs, rhs },
            CudaTensorTask::SoftmaxLastDim { input } => TensorOp::SoftmaxLastDim { input },
            CudaTensorTask::RmsNorm {
                input,
                scale,
                epsilon,
            } => TensorOp::RmsNorm {
                input,
                scale,
                epsilon: *epsilon,
            },
            CudaTensorTask::Linear { input, weight } => TensorOp::Linear { input, weight },
            CudaTensorTask::RotaryEmbed { input, cos, sin } => {
                TensorOp::RotaryEmbed { input, cos, sin }
            }
            CudaTensorTask::Attention {
                query,
                key,
                value,
                mask,
                scale,
            } => TensorOp::Attention {
                query,
                key,
                value,
                mask: mask.as_ref(),
                scale: *scale,
            },
            CudaTensorTask::SoftCap { input, cap } => TensorOp::SoftCap { input, cap: *cap },
            CudaTensorTask::Scale { input, factor } => TensorOp::Scale { input, factor },
            CudaTensorTask::ScaleScalar { input, factor } => TensorOp::ScaleScalar {
                input,
                factor: *factor,
            },
            CudaTensorTask::RmsNormZeroCentered {
                input,
                scale,
                epsilon,
            } => TensorOp::RmsNormZeroCentered {
                input,
                scale,
                epsilon: *epsilon,
            },
            CudaTensorTask::RotaryEmbedPartial { input, cos, sin } => {
                TensorOp::RotaryEmbedPartial { input, cos, sin }
            }
            CudaTensorTask::AttentionFp32Scores {
                query,
                key,
                value,
                mask,
                scale,
            } => TensorOp::AttentionFp32Scores {
                query,
                key,
                value,
                mask: mask.as_ref(),
                scale: *scale,
            },
            CudaTensorTask::AttentionOutputGate { attention, gate } => {
                TensorOp::AttentionOutputGate { attention, gate }
            }
            CudaTensorTask::Sigmoid { input } => TensorOp::Sigmoid { input },
            CudaTensorTask::Mul { lhs, rhs } => TensorOp::Mul { lhs, rhs },
        }
    }
}

/// Runs registered tensor operations from a `Compute` queue runner. A task is
/// reported complete only after the CUDA backend has waited on the real event
/// protecting every input and output allocation.
pub struct CudaTensorComputeExecutor {
    backend: CudaTensorBackend,
    operations: BTreeMap<TaskId, CudaTensorTask>,
    results: BTreeMap<TaskId, Tensor>,
}

impl CudaTensorComputeExecutor {
    pub fn new(memory: &CudaTensorMemory) -> Self {
        Self {
            backend: CudaTensorBackend::new(memory),
            operations: BTreeMap::new(),
            results: BTreeMap::new(),
        }
    }

    pub fn register(&mut self, task_id: TaskId, task: CudaTensorTask) -> Result<(), String> {
        if self.operations.contains_key(&task_id) || self.results.contains_key(&task_id) {
            return Err(format!("duplicate tensor task {task_id:?}"));
        }
        self.operations.insert(task_id, task);
        Ok(())
    }

    pub fn take_result(&mut self, task_id: TaskId) -> Option<Tensor> {
        self.results.remove(&task_id)
    }

    pub fn pending_operations(&self) -> usize {
        self.operations.len()
    }

    pub fn pending_results(&self) -> usize {
        self.results.len()
    }
}

impl TaskExecutor for CudaTensorComputeExecutor {
    fn execute(&mut self, task: &TaskSnapshot) -> Result<(), String> {
        if task.kind != TaskKind::Compute {
            return Err(format!(
                "tensor task {:?} requires the Compute queue",
                task.id
            ));
        }
        let payload = self
            .operations
            .remove(&task.id)
            .ok_or_else(|| format!("no tensor payload for {:?}", task.id))?;
        let output = self
            .backend
            .execute(&payload.as_op())
            .map_err(|error| error.to_string())?;
        self.results.insert(task.id, output);
        Ok(())
    }

    fn discard(&mut self, task_id: TaskId) {
        self.operations.remove(&task_id);
        self.results.remove(&task_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_owner_state_changes_only_after_physical_release_succeeds() {
        let mut released = false;
        let failure = release_owned_buffer(&mut released, || {
            Err(DeviceError::ReleaseFailed(
                "injected CUDA free failure".to_owned(),
            ))
        });
        assert!(matches!(failure, Err(DeviceError::ReleaseFailed(_))));
        assert!(!released);

        release_owned_buffer(&mut released, || Ok(())).unwrap();
        assert!(released);

        let mut unexpected_retry = false;
        release_owned_buffer(&mut released, || {
            unexpected_retry = true;
            Ok(())
        })
        .unwrap();
        assert!(!unexpected_retry);
    }

    #[test]
    fn tensor_memory_rejects_buffers_from_another_owner() {
        let owner = Rc::new(());
        let same_owner = Rc::clone(&owner);
        let other_owner = Rc::new(());

        assert!(matches!(validate_tensor_owner(&owner, &same_owner), Ok(())));
        assert!(matches!(
            validate_tensor_owner(&owner, &other_owner),
            Err(CudaTensorError::ForeignOwner)
        ));
    }

    #[test]
    #[ignore = "requires a CUDA driver and a usable NVIDIA device"]
    fn live_tensor_allocation_stays_pinned_until_physical_release() {
        let memory = CudaTensorMemory::new(
            0,
            MemoryBudgets {
                vram_soft_bytes: 1024,
                vram_hard_bytes: 2048,
                host_bytes: 1024,
                pinned_host_bytes: 1024,
                expert_cache_target_bytes: 512,
                expert_cache_max_bytes: 1024,
            },
            EvictionPolicy::Lru,
        )
        .unwrap();
        let mut tensor = memory.allocate_tensor(vec![4], DType::BF16).unwrap();
        let id = memory.buffer_id(&tensor).unwrap();

        assert!(memory.manager().is_pinned(&id));
        assert!(memory.manager().allocation(&id).is_some());

        memory.release_tensor(&mut tensor).unwrap();

        assert!(!memory.manager().is_pinned(&id));
        assert!(memory.manager().allocation(&id).is_none());
    }

    #[test]
    fn tensor_transfer_rejects_non_contiguous_layouts() {
        let contiguous = TensorLayout::contiguous(vec![2, 2], DType::F32).unwrap();
        assert!(matches!(
            validate_contiguous_transfer_layout(&contiguous),
            Ok(())
        ));

        let strided = TensorLayout::strided(vec![2, 2], vec![3, 1], DType::F32).unwrap();
        assert!(matches!(
            validate_contiguous_transfer_layout(&strided),
            Err(CudaTensorError::NonContiguousLayout)
        ));
    }

    #[test]
    fn tensor_transfer_window_honors_offset_and_checks_capacity() {
        assert_eq!(checked_tensor_window(4, 8, 16).unwrap(), (4, 12));
        assert!(matches!(
            checked_tensor_window(12, 8, 16),
            Err(CudaMemoryError::Cuda(
                claymore_cuda::CudaError::BufferTooSmall {
                    requested: 20,
                    capacity: 16,
                }
            ))
        ));
        assert!(matches!(
            checked_tensor_window(usize::MAX, 1, usize::MAX),
            Err(CudaMemoryError::Cuda(
                claymore_cuda::CudaError::SizeOverflow
            ))
        ));
    }

    #[test]
    fn staging_cleanup_runs_only_on_failure_and_surfaces_cleanup_errors() {
        let mut cleanup_count = 0;
        let success: Result<u8, CudaTensorError> = Ok(7);
        assert!(matches!(
            cleanup_staging_on_error(success, || {
                cleanup_count += 1;
                Ok(())
            }),
            Ok(7)
        ));
        assert_eq!(cleanup_count, 0);

        let failure: Result<(), CudaTensorError> = Err(CudaTensorError::ValueCountMismatch);
        assert!(matches!(
            cleanup_staging_on_error(failure, || {
                cleanup_count += 1;
                Ok(())
            }),
            Err(CudaTensorError::ValueCountMismatch)
        ));
        assert_eq!(cleanup_count, 1);

        let failure: Result<(), CudaTensorError> = Err(CudaTensorError::ValueCountMismatch);
        assert!(matches!(
            cleanup_staging_on_error(failure, || {
                cleanup_count += 1;
                Err(CudaMemoryError::UnknownAllocation("staging".to_owned()))
            }),
            Err(CudaTensorError::Memory(CudaMemoryError::UnknownAllocation(id)))
                if id == "staging"
        ));
        assert_eq!(cleanup_count, 2);
    }

    #[test]
    fn backend_preserves_typed_tensor_validation_errors_from_memory_manager() {
        let error = map_backend_error(CudaTensorError::Memory(CudaMemoryError::Tensor(
            OpError::InvalidRouterLogit {
                token: 7,
                expert: 3,
            },
        )));
        assert!(matches!(
            error,
            OpError::InvalidRouterLogit {
                token: 7,
                expert: 3
            }
        ));
    }

    #[test]
    fn cuda_capabilities_declare_only_implemented_f32_and_bf16_vram_ops() {
        // Typed single-dtype exceptions fixed by the contract: `widen` is
        // BF16 -> F32 only, the routers operate on FP32 scores only, and the
        // GDN slots are FP32 in storage (their activation rounding precision
        // is a separate `GdnOutputDType`, never the tensor dtype).
        let single_dtype_ops = [
            (OpKind::Widen, DType::BF16),
            (OpKind::RouterTopK, DType::F32),
            (OpKind::GdnGates, DType::F32),
            (OpKind::CausalConvSilu, DType::F32),
            (OpKind::BlockConvSilu, DType::F32),
            (OpKind::RecurrentCommit, DType::F32),
            (OpKind::BlockPreview, DType::F32),
            (OpKind::RouterTopKClover, DType::F32),
        ];
        // The kinds with implemented CUDA kernels. Since M11.5 the Clover
        // primitives (GDN stages, SiLU activations, the Clover router) have
        // dedicated kernels; every OpKind in the registry is now dispatchable
        // on this backend.
        const CUDA_KINDS: [OpKind; 32] = [
            OpKind::Add,
            OpKind::MatMul,
            OpKind::SoftmaxLastDim,
            OpKind::RmsNorm,
            OpKind::Linear,
            OpKind::RotaryEmbed,
            OpKind::Attention,
            OpKind::SoftCap,
            OpKind::Scale,
            OpKind::ScaleScalar,
            OpKind::Widen,
            OpKind::RouterTopK,
            OpKind::GeluMulUp,
            OpKind::GatherRows,
            OpKind::ScatterAdd,
            OpKind::EmbedGather,
            OpKind::RowMask,
            OpKind::ScaleBias,
            OpKind::GdnGates,
            OpKind::CausalConvSilu,
            OpKind::BlockConvSilu,
            OpKind::RecurrentCommit,
            OpKind::BlockPreview,
            OpKind::RmsNormSiluGate,
            OpKind::SiluMulUp,
            OpKind::RouterTopKClover,
            OpKind::RmsNormZeroCentered,
            OpKind::RotaryEmbedPartial,
            OpKind::AttentionFp32Scores,
            OpKind::AttentionOutputGate,
            OpKind::Sigmoid,
            OpKind::Mul,
        ];
        assert_eq!(
            CUDA_KINDS.len(),
            claymore_tensor::OpKind::ALL.len(),
            "every OpKind must be classified as CUDA-implemented"
        );
        assert_eq!(
            CUDA_OPS.len(),
            CUDA_KINDS.len() * 2 - single_dtype_ops.len()
        );
        for support in CUDA_OPS {
            assert!(matches!(support.dtype, DType::F32 | DType::BF16));
            assert_eq!(support.input_tier, MemoryTier::Vram);
            assert_eq!(support.output_tier, MemoryTier::Vram);
            assert_eq!(support.layout, LayoutRequirement::Contiguous);
            assert_eq!(support.alias_rule, AliasRule::ReadOnlyInputsFreshOutput);
        }
        for dtype in [DType::F32, DType::BF16] {
            for kind in CUDA_KINDS {
                let declared = single_dtype_ops.iter().find(|(k, _d)| *k == kind);
                if let Some((_, d)) = declared {
                    if dtype == *d {
                        assert!(
                            CUDA_OPS
                                .iter()
                                .any(|support| support.kind == kind && support.dtype == dtype),
                            "missing CUDA support for {kind} / {dtype:?}"
                        );
                    }
                } else {
                    assert!(
                        CUDA_OPS
                            .iter()
                            .any(|support| support.kind == kind && support.dtype == dtype),
                        "missing CUDA support for {kind} / {dtype:?}"
                    );
                }
            }
            for (kind, supported) in single_dtype_ops {
                if dtype != supported {
                    assert!(
                        !CUDA_OPS
                            .iter()
                            .any(|support| support.kind == kind && support.dtype == dtype),
                        "the CUDA backend must not declare {kind} / {dtype:?}"
                    );
                }
            }
        }
        assert!(!CUDA_OPS.iter().any(|support| support.dtype == DType::F16));
    }

    #[test]
    fn cuda_backend_uses_the_dtype_neutral_name() {
        assert_eq!(CUDA_BACKEND_NAME, "cuda-native");
        assert!(!CUDA_BACKEND_NAME.contains("f32"));
    }

    #[test]
    fn dispatch_and_launch_kernel_constraints_are_the_same_constants() {
        // The dispatch capability check (claymore-tensor) and the CUDA engine
        // launchers (claymore-cuda) enforce identical Clover kernel
        // constraints. If either moves without the other, dispatch could plan
        // a launch the kernels refuse (or the reverse).
        assert_eq!(
            claymore_tensor::CLOVER_MAX_KERNEL_WIDTH,
            claymore_cuda::CLOVER_MAX_KERNEL_WIDTH
        );
        assert_eq!(
            claymore_tensor::CLOVER_MAX_HEAD_DIM,
            claymore_cuda::CLOVER_MAX_HEAD_DIM
        );
        assert_eq!(
            claymore_tensor::CLOVER_MAX_PREVIEW_TOKENS,
            claymore_cuda::CLOVER_MAX_PREVIEW_TOKENS
        );
        assert_eq!(
            claymore_tensor::CLOVER_MAX_EXPERTS,
            claymore_cuda::CLOVER_MAX_EXPERTS
        );
        assert_eq!(
            claymore_tensor::CLOVER_MAX_TOP_K,
            claymore_cuda::CLOVER_MAX_TOP_K
        );
        assert_eq!(
            claymore_tensor::CLOVER_MAX_ATTENTION_KEYS,
            claymore_cuda::CLOVER_MAX_ATTENTION_KEYS
        );
    }
}
