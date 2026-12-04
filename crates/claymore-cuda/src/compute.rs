//! Native CUDA kernel execution for the M8 F32 and BF16 operations.
//!
//! Both PTX images are generated from the checked-in CUDA sources under
//! `kernels/` for `sm_120`, so the default build (and CI) never needs `nvcc`
//! or a GPU. A compute engine loads both modules eagerly through the Driver
//! API and launches kernels only on a stream belonging to the same retained
//! primary context. Every launch is explicit: no implicit host copy, no CPU
//! fallback and no global `cuCtxSynchronize` inside this layer.
//!
//! BF16 kernels widen to FP32, accumulate/evaluate in FP32 and narrow with
//! round-to-nearest-even at the output, exactly like the CPU reference.

use std::ffi::{c_uint, c_void, CStr, CString};
use std::ptr;
use std::rc::Rc;

use crate::driver::{
    check, ensure_same_context, ContextInner, CuFunctionRaw, CuModuleRaw, CudaStream, CUDA_SUCCESS,
};
use crate::CudaError;

const EMBEDDED_PTX: &str = include_str!("kernels/m8_f32.ptx");
const EMBEDDED_PTX_BF16: &str = include_str!("kernels/m8_bf16.ptx");
const EMBEDDED_PTX_M10: &str = include_str!("kernels/m10.ptx");
const EMBEDDED_PTX_CLOVER: &str = include_str!("kernels/clover.ptx");

const ADD_KERNEL: &[u8] = b"claymore_add_f32\0";
const MATMUL_KERNEL: &[u8] = b"claymore_matmul_f32\0";
const SOFTMAX_KERNEL: &[u8] = b"claymore_softmax_last_dim_f32\0";
const RMS_NORM_KERNEL: &[u8] = b"claymore_rms_norm_f32\0";

const ADD_KERNEL_BF16: &[u8] = b"claymore_add_bf16\0";
const MATMUL_KERNEL_BF16: &[u8] = b"claymore_matmul_bf16\0";
const SOFTMAX_KERNEL_BF16: &[u8] = b"claymore_softmax_last_dim_bf16\0";
const RMS_NORM_KERNEL_BF16: &[u8] = b"claymore_rms_norm_bf16\0";

// M10 diffusion primitives. Each symbol is F32/BF16 specific: dispatch never
// shares a kernel across dtypes.
const LINEAR_F32: &[u8] = b"claymore_linear_f32\0";
const ROTARY_F32: &[u8] = b"claymore_rotary_embed_f32\0";
const ATTENTION_F32: &[u8] = b"claymore_attention_f32\0";
const SOFT_CAP_F32: &[u8] = b"claymore_soft_cap_f32\0";
const SCALE_F32: &[u8] = b"claymore_scale_f32\0";
const SCALE_SCALAR_F32: &[u8] = b"claymore_scale_scalar_f32\0";
const LINEAR_BF16: &[u8] = b"claymore_linear_bf16\0";
const ROTARY_BF16: &[u8] = b"claymore_rotary_embed_bf16\0";
const ATTENTION_BF16: &[u8] = b"claymore_attention_bf16\0";
const SOFT_CAP_BF16: &[u8] = b"claymore_soft_cap_bf16\0";
const SCALE_BF16: &[u8] = b"claymore_scale_bf16\0";
const SCALE_SCALAR_BF16: &[u8] = b"claymore_scale_scalar_bf16\0";

const WIDEN_BF16_F32: &[u8] = b"claymore_widen_bf16_f32\0";
const ROUTER_TOP_K_F32: &[u8] = b"claymore_router_top_k_f32\0";
const GELU_MUL_UP_F32: &[u8] = b"claymore_gelu_mul_up_f32\0";
const GELU_MUL_UP_BF16: &[u8] = b"claymore_gelu_mul_up_bf16\0";
const GATHER_ROWS_F32: &[u8] = b"claymore_gather_rows_f32\0";
const GATHER_ROWS_BF16: &[u8] = b"claymore_gather_rows_bf16\0";
const SCATTER_ADD_F32: &[u8] = b"claymore_scatter_add_f32\0";
const SCATTER_ADD_BF16: &[u8] = b"claymore_scatter_add_bf16\0";
const EMBED_GATHER_F32: &[u8] = b"claymore_embed_gather_f32\0";
const EMBED_GATHER_BF16: &[u8] = b"claymore_embed_gather_bf16\0";
const ROW_MASK_F32: &[u8] = b"claymore_row_mask_f32\0";
const ROW_MASK_BF16: &[u8] = b"claymore_row_mask_bf16\0";
const SCALE_BIAS_F32: &[u8] = b"claymore_scale_bias_f32\0";
const SCALE_BIAS_BF16: &[u8] = b"claymore_scale_bias_bf16\0";

// M11.5 Clover primitives. Every symbol is implemented exclusively in
// `kernels/clover.cu` / compiled into `kernels/clover.ptx`; the frozen M10
// kernels (attention, full rotary) must never be substituted for them: the
// Clover contracts pin a different score-materialization policy and a partial
// rotary width with its own rounding points.
const GDN_GATES_F32: &[u8] = b"claymore_gdn_gates_f32\0";
const CAUSAL_CONV_SILU_F32: &[u8] = b"claymore_causal_conv_silu_f32\0";
const BLOCK_CONV_SILU_F32: &[u8] = b"claymore_block_conv_silu_f32\0";
const RECURRENT_COMMIT_F32: &[u8] = b"claymore_recurrent_commit_f32\0";
const BLOCK_PREVIEW_F32: &[u8] = b"claymore_block_preview_f32\0";
const RMS_NORM_SILU_GATE_F32: &[u8] = b"claymore_rms_norm_silu_gate_f32\0";
const RMS_NORM_SILU_GATE_BF16: &[u8] = b"claymore_rms_norm_silu_gate_bf16\0";
const SILU_MUL_UP_F32: &[u8] = b"claymore_silu_mul_up_f32\0";
const SILU_MUL_UP_BF16: &[u8] = b"claymore_silu_mul_up_bf16\0";
const ROUTER_TOP_K_CLOVER_F32: &[u8] = b"claymore_router_top_k_clover_f32\0";
const ROTARY_EMBED_PARTIAL_F32: &[u8] = b"claymore_rotary_embed_partial_f32\0";
const ROTARY_EMBED_PARTIAL_BF16: &[u8] = b"claymore_rotary_embed_partial_bf16\0";
const ATTENTION_FP32_SCORES_F32: &[u8] = b"claymore_attention_fp32_scores_f32\0";
const ATTENTION_FP32_SCORES_BF16: &[u8] = b"claymore_attention_fp32_scores_bf16\0";
const RMS_NORM_ZERO_CENTERED_F32: &[u8] = b"claymore_rms_norm_zero_centered_f32\0";
const RMS_NORM_ZERO_CENTERED_BF16: &[u8] = b"claymore_rms_norm_zero_centered_bf16\0";
const ATTENTION_OUTPUT_GATE_F32: &[u8] = b"claymore_attention_output_gate_f32\0";
const ATTENTION_OUTPUT_GATE_BF16: &[u8] = b"claymore_attention_output_gate_bf16\0";
const SIGMOID_F32: &[u8] = b"claymore_sigmoid_f32\0";
const SIGMOID_BF16: &[u8] = b"claymore_sigmoid_bf16\0";
const MUL_F32: &[u8] = b"claymore_mul_f32\0";
const MUL_BF16: &[u8] = b"claymore_mul_bf16\0";

/// Kernel-shape constraints enforced identically in `clover.cu`, in the
/// dispatch capability check (`claymore-tensor`'s `cuda_grid_limit`) and here,
/// at launch. A violation is a typed refusal, never a miscompute.
pub const CLOVER_MAX_KERNEL_WIDTH: usize = 8;
pub const CLOVER_MAX_HEAD_DIM: usize = 1024;
pub const CLOVER_MAX_PREVIEW_TOKENS: usize = 1024;
pub const CLOVER_MAX_EXPERTS: usize = 1024;
pub const CLOVER_MAX_TOP_K: usize = 64;
pub const CLOVER_MAX_ATTENTION_KEYS: usize = 6144;
const CLOVER_BLOCK: u32 = 256;
const CLOVER_MAX_BLOCK_THREADS: usize = 1024;

const ELEMENTWISE_BLOCK: u32 = 256;
const MATMUL_TILE: u32 = 16;
const LINEAR_TILE: u32 = 64;
const ROTARY_BLOCK: u32 = 256;
const ATTENTION_THREADS: u32 = 64;
const CUDA_GRID_X_MAX: u64 = 2_147_483_647;
const CUDA_GRID_Y_MAX: u64 = 65_535;

struct ModuleInner {
    raw: CuModuleRaw,
    context: Rc<ContextInner>,
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if self.context.activate().is_ok() {
            // SAFETY: this owner balances exactly one successful module load.
            unsafe {
                let _ = crate::driver::cuModuleUnload(self.raw);
            }
        }
    }
}

struct Kernels {
    add: CuFunctionRaw,
    matmul: CuFunctionRaw,
    softmax: CuFunctionRaw,
    rms_norm: CuFunctionRaw,
    add_bf16: CuFunctionRaw,
    matmul_bf16: CuFunctionRaw,
    softmax_bf16: CuFunctionRaw,
    rms_norm_bf16: CuFunctionRaw,
    linear_f32: CuFunctionRaw,
    rotary_f32: CuFunctionRaw,
    attention_f32: CuFunctionRaw,
    soft_cap_f32: CuFunctionRaw,
    scale_f32: CuFunctionRaw,
    scale_scalar_f32: CuFunctionRaw,
    linear_bf16: CuFunctionRaw,
    rotary_bf16: CuFunctionRaw,
    attention_bf16: CuFunctionRaw,
    soft_cap_bf16: CuFunctionRaw,
    scale_bf16: CuFunctionRaw,
    scale_scalar_bf16: CuFunctionRaw,
    widen_bf16_f32: CuFunctionRaw,
    router_top_k_f32: CuFunctionRaw,
    gelu_mul_up_f32: CuFunctionRaw,
    gelu_mul_up_bf16: CuFunctionRaw,
    gather_rows_f32: CuFunctionRaw,
    gather_rows_bf16: CuFunctionRaw,
    scatter_add_f32: CuFunctionRaw,
    scatter_add_bf16: CuFunctionRaw,
    embed_gather_f32: CuFunctionRaw,
    embed_gather_bf16: CuFunctionRaw,
    row_mask_f32: CuFunctionRaw,
    row_mask_bf16: CuFunctionRaw,
    scale_bias_f32: CuFunctionRaw,
    scale_bias_bf16: CuFunctionRaw,
    gdn_gates_f32: CuFunctionRaw,
    causal_conv_silu_f32: CuFunctionRaw,
    block_conv_silu_f32: CuFunctionRaw,
    recurrent_commit_f32: CuFunctionRaw,
    block_preview_f32: CuFunctionRaw,
    rms_norm_silu_gate_f32: CuFunctionRaw,
    rms_norm_silu_gate_bf16: CuFunctionRaw,
    silu_mul_up_f32: CuFunctionRaw,
    silu_mul_up_bf16: CuFunctionRaw,
    router_top_k_clover_f32: CuFunctionRaw,
    rotary_embed_partial_f32: CuFunctionRaw,
    rotary_embed_partial_bf16: CuFunctionRaw,
    attention_fp32_scores_f32: CuFunctionRaw,
    attention_fp32_scores_bf16: CuFunctionRaw,
    rms_norm_zero_centered_f32: CuFunctionRaw,
    rms_norm_zero_centered_bf16: CuFunctionRaw,
    attention_output_gate_f32: CuFunctionRaw,
    attention_output_gate_bf16: CuFunctionRaw,
    sigmoid_f32: CuFunctionRaw,
    sigmoid_bf16: CuFunctionRaw,
    mul_f32: CuFunctionRaw,
    mul_bf16: CuFunctionRaw,
}

/// Owns the embedded PTX modules. Cheap to clone; all clones share one module
/// per dtype and one primary context, matching Claymore's single-compute-stream
/// rule.
#[derive(Clone)]
pub struct CudaComputeEngine {
    context: Rc<ContextInner>,
    module: Rc<ModuleInner>,
    module_bf16: Rc<ModuleInner>,
    module_m10: Rc<ModuleInner>,
    module_clover: Rc<ModuleInner>,
    kernels: Rc<Kernels>,
}

impl CudaComputeEngine {
    pub(crate) fn new(context: Rc<ContextInner>) -> Result<Self, CudaError> {
        context.activate()?;
        let module = Rc::new(load_module(Rc::clone(&context), EMBEDDED_PTX)?);
        let module_bf16 = Rc::new(load_module(Rc::clone(&context), EMBEDDED_PTX_BF16)?);
        let module_m10 = Rc::new(load_module(Rc::clone(&context), EMBEDDED_PTX_M10)?);
        let module_clover = Rc::new(load_module(Rc::clone(&context), EMBEDDED_PTX_CLOVER)?);
        let kernels = Rc::new(Kernels {
            add: load_function(&module, ADD_KERNEL, "claymore_add_f32")?,
            matmul: load_function(&module, MATMUL_KERNEL, "claymore_matmul_f32")?,
            softmax: load_function(&module, SOFTMAX_KERNEL, "claymore_softmax_last_dim_f32")?,
            rms_norm: load_function(&module, RMS_NORM_KERNEL, "claymore_rms_norm_f32")?,
            add_bf16: load_function(&module_bf16, ADD_KERNEL_BF16, "claymore_add_bf16")?,
            matmul_bf16: load_function(&module_bf16, MATMUL_KERNEL_BF16, "claymore_matmul_bf16")?,
            softmax_bf16: load_function(
                &module_bf16,
                SOFTMAX_KERNEL_BF16,
                "claymore_softmax_last_dim_bf16",
            )?,
            rms_norm_bf16: load_function(
                &module_bf16,
                RMS_NORM_KERNEL_BF16,
                "claymore_rms_norm_bf16",
            )?,
            linear_f32: load_function(&module_m10, LINEAR_F32, "claymore_linear_f32")?,
            rotary_f32: load_function(&module_m10, ROTARY_F32, "claymore_rotary_embed_f32")?,
            attention_f32: load_function(&module_m10, ATTENTION_F32, "claymore_attention_f32")?,
            soft_cap_f32: load_function(&module_m10, SOFT_CAP_F32, "claymore_soft_cap_f32")?,
            scale_f32: load_function(&module_m10, SCALE_F32, "claymore_scale_f32")?,
            scale_scalar_f32: load_function(
                &module_m10,
                SCALE_SCALAR_F32,
                "claymore_scale_scalar_f32",
            )?,
            linear_bf16: load_function(&module_m10, LINEAR_BF16, "claymore_linear_bf16")?,
            rotary_bf16: load_function(&module_m10, ROTARY_BF16, "claymore_rotary_embed_bf16")?,
            attention_bf16: load_function(&module_m10, ATTENTION_BF16, "claymore_attention_bf16")?,
            soft_cap_bf16: load_function(&module_m10, SOFT_CAP_BF16, "claymore_soft_cap_bf16")?,
            scale_bf16: load_function(&module_m10, SCALE_BF16, "claymore_scale_bf16")?,
            scale_scalar_bf16: load_function(
                &module_m10,
                SCALE_SCALAR_BF16,
                "claymore_scale_scalar_bf16",
            )?,
            widen_bf16_f32: load_function(&module_m10, WIDEN_BF16_F32, "claymore_widen_bf16_f32")?,
            router_top_k_f32: load_function(
                &module_m10,
                ROUTER_TOP_K_F32,
                "claymore_router_top_k_f32",
            )?,
            gelu_mul_up_f32: load_function(
                &module_m10,
                GELU_MUL_UP_F32,
                "claymore_gelu_mul_up_f32",
            )?,
            gelu_mul_up_bf16: load_function(
                &module_m10,
                GELU_MUL_UP_BF16,
                "claymore_gelu_mul_up_bf16",
            )?,
            gather_rows_f32: load_function(
                &module_m10,
                GATHER_ROWS_F32,
                "claymore_gather_rows_f32",
            )?,
            gather_rows_bf16: load_function(
                &module_m10,
                GATHER_ROWS_BF16,
                "claymore_gather_rows_bf16",
            )?,
            scatter_add_f32: load_function(
                &module_m10,
                SCATTER_ADD_F32,
                "claymore_scatter_add_f32",
            )?,
            scatter_add_bf16: load_function(
                &module_m10,
                SCATTER_ADD_BF16,
                "claymore_scatter_add_bf16",
            )?,
            embed_gather_f32: load_function(
                &module_m10,
                EMBED_GATHER_F32,
                "claymore_embed_gather_f32",
            )?,
            embed_gather_bf16: load_function(
                &module_m10,
                EMBED_GATHER_BF16,
                "claymore_embed_gather_bf16",
            )?,
            row_mask_f32: load_function(&module_m10, ROW_MASK_F32, "claymore_row_mask_f32")?,
            row_mask_bf16: load_function(&module_m10, ROW_MASK_BF16, "claymore_row_mask_bf16")?,
            scale_bias_f32: load_function(&module_m10, SCALE_BIAS_F32, "claymore_scale_bias_f32")?,
            scale_bias_bf16: load_function(
                &module_m10,
                SCALE_BIAS_BF16,
                "claymore_scale_bias_bf16",
            )?,
            gdn_gates_f32: load_function(&module_clover, GDN_GATES_F32, "claymore_gdn_gates_f32")?,
            causal_conv_silu_f32: load_function(
                &module_clover,
                CAUSAL_CONV_SILU_F32,
                "claymore_causal_conv_silu_f32",
            )?,
            block_conv_silu_f32: load_function(
                &module_clover,
                BLOCK_CONV_SILU_F32,
                "claymore_block_conv_silu_f32",
            )?,
            recurrent_commit_f32: load_function(
                &module_clover,
                RECURRENT_COMMIT_F32,
                "claymore_recurrent_commit_f32",
            )?,
            block_preview_f32: load_function(
                &module_clover,
                BLOCK_PREVIEW_F32,
                "claymore_block_preview_f32",
            )?,
            rms_norm_silu_gate_f32: load_function(
                &module_clover,
                RMS_NORM_SILU_GATE_F32,
                "claymore_rms_norm_silu_gate_f32",
            )?,
            rms_norm_silu_gate_bf16: load_function(
                &module_clover,
                RMS_NORM_SILU_GATE_BF16,
                "claymore_rms_norm_silu_gate_bf16",
            )?,
            silu_mul_up_f32: load_function(
                &module_clover,
                SILU_MUL_UP_F32,
                "claymore_silu_mul_up_f32",
            )?,
            silu_mul_up_bf16: load_function(
                &module_clover,
                SILU_MUL_UP_BF16,
                "claymore_silu_mul_up_bf16",
            )?,
            router_top_k_clover_f32: load_function(
                &module_clover,
                ROUTER_TOP_K_CLOVER_F32,
                "claymore_router_top_k_clover_f32",
            )?,
            rotary_embed_partial_f32: load_function(
                &module_clover,
                ROTARY_EMBED_PARTIAL_F32,
                "claymore_rotary_embed_partial_f32",
            )?,
            rotary_embed_partial_bf16: load_function(
                &module_clover,
                ROTARY_EMBED_PARTIAL_BF16,
                "claymore_rotary_embed_partial_bf16",
            )?,
            attention_fp32_scores_f32: load_function(
                &module_clover,
                ATTENTION_FP32_SCORES_F32,
                "claymore_attention_fp32_scores_f32",
            )?,
            attention_fp32_scores_bf16: load_function(
                &module_clover,
                ATTENTION_FP32_SCORES_BF16,
                "claymore_attention_fp32_scores_bf16",
            )?,
            rms_norm_zero_centered_f32: load_function(
                &module_clover,
                RMS_NORM_ZERO_CENTERED_F32,
                "claymore_rms_norm_zero_centered_f32",
            )?,
            rms_norm_zero_centered_bf16: load_function(
                &module_clover,
                RMS_NORM_ZERO_CENTERED_BF16,
                "claymore_rms_norm_zero_centered_bf16",
            )?,
            attention_output_gate_f32: load_function(
                &module_clover,
                ATTENTION_OUTPUT_GATE_F32,
                "claymore_attention_output_gate_f32",
            )?,
            attention_output_gate_bf16: load_function(
                &module_clover,
                ATTENTION_OUTPUT_GATE_BF16,
                "claymore_attention_output_gate_bf16",
            )?,
            sigmoid_f32: load_function(&module_clover, SIGMOID_F32, "claymore_sigmoid_f32")?,
            sigmoid_bf16: load_function(&module_clover, SIGMOID_BF16, "claymore_sigmoid_bf16")?,
            mul_f32: load_function(&module_clover, MUL_F32, "claymore_mul_f32")?,
            mul_bf16: load_function(&module_clover, MUL_BF16, "claymore_mul_bf16")?,
        });
        Ok(Self {
            context,
            module,
            module_bf16,
            module_m10,
            module_clover,
            kernels,
        })
    }

    fn prepare(&self, stream: &CudaStream) -> Result<(), CudaError> {
        ensure_same_context(self.context.raw, stream.context.raw)?;
        ensure_same_context(self.context.raw, self.module.context.raw)?;
        ensure_same_context(self.context.raw, self.module_bf16.context.raw)?;
        ensure_same_context(self.context.raw, self.module_m10.context.raw)?;
        ensure_same_context(self.context.raw, self.module_clover.context.raw)?;
        self.context.activate()
    }

    /// Elementwise F32 addition. All three device pointers must reference live
    /// allocations of at least `numel` F32 elements in this context.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn add(
        &self,
        lhs: u64,
        rhs: u64,
        output: u64,
        numel: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "add requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&lhs), p(&rhs), p(&output), p(&count)];
        // SAFETY: the module and stream belong to the current context; the
        // caller guarantees that every device pointer stays live until the
        // stream's completion event has been observed.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.add,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(add)",
            )
        }
    }

    /// Rank-2 row-major F32 matrix multiplication.
    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn matmul(
        &self,
        lhs: u64,
        rhs: u64,
        output: u64,
        rows: usize,
        inner: usize,
        cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (rows64, inner64, cols64) = checked_matmul(rows, inner, cols)?;
        let grid_x = grid_for(cols64, MATMUL_TILE, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(rows64, MATMUL_TILE, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&lhs),
            p(&rhs),
            p(&output),
            p(&rows64),
            p(&inner64),
            p(&cols64),
        ];
        // SAFETY: see `add`; the caller owns every referenced allocation.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.matmul,
                    grid_x,
                    grid_y,
                    1,
                    MATMUL_TILE,
                    MATMUL_TILE,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(matmul)",
            )
        }
    }

    /// Stable softmax over the last dimension, one CUDA block per row.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn softmax_last_dim(
        &self,
        input: u64,
        output: u64,
        rows: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (rows64, width64) = checked_last_dim(rows, width)?;
        let grid = grid_for(rows64, 1, CUDA_GRID_X_MAX)?;
        let params = [p(&input), p(&output), p(&rows64), p(&width64)];
        // SAFETY: see `add`; dynamic shared memory holds one float per thread.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.softmax,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    ELEMENTWISE_BLOCK * 4,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(softmax_last_dim)",
            )
        }
    }

    /// RMS normalization over the last dimension with an explicit F32 scale.
    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn rms_norm(
        &self,
        input: u64,
        scale: u64,
        output: u64,
        rows: usize,
        width: usize,
        epsilon: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        validate_nonnegative_finite(epsilon, "RMSNorm epsilon")?;
        let (rows64, width64) = checked_last_dim(rows, width)?;
        let grid = grid_for(rows64, 1, CUDA_GRID_X_MAX)?;
        let params = [
            p(&input),
            p(&scale),
            p(&output),
            p(&rows64),
            p(&width64),
            &epsilon as *const f32 as *const c_void,
        ];
        // SAFETY: see `add`; dynamic shared memory holds one float per thread.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.rms_norm,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    ELEMENTWISE_BLOCK * 4,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rms_norm)",
            )
        }
    }

    /// Elementwise BF16 addition. Pointers address 16-bit elements; the kernel
    /// widens to FP32 and rounds the sum to nearest-even BF16.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn add_bf16(
        &self,
        lhs: u64,
        rhs: u64,
        output: u64,
        numel: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "add_bf16 requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&lhs), p(&rhs), p(&output), p(&count)];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.add_bf16,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(add_bf16)",
            )
        }
    }

    /// Rank-2 row-major BF16 matrix multiplication with FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn matmul_bf16(
        &self,
        lhs: u64,
        rhs: u64,
        output: u64,
        rows: usize,
        inner: usize,
        cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (rows64, inner64, cols64) = checked_matmul(rows, inner, cols)?;
        let grid_x = grid_for(cols64, MATMUL_TILE, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(rows64, MATMUL_TILE, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&lhs),
            p(&rhs),
            p(&output),
            p(&rows64),
            p(&inner64),
            p(&cols64),
        ];
        // SAFETY: identical lifetime contract to `matmul`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.matmul_bf16,
                    grid_x,
                    grid_y,
                    1,
                    MATMUL_TILE,
                    MATMUL_TILE,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(matmul_bf16)",
            )
        }
    }

    /// Stable BF16 softmax over the last dimension, one CUDA block per row.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn softmax_last_dim_bf16(
        &self,
        input: u64,
        output: u64,
        rows: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (rows64, width64) = checked_last_dim(rows, width)?;
        let grid = grid_for(rows64, 1, CUDA_GRID_X_MAX)?;
        let params = [p(&input), p(&output), p(&rows64), p(&width64)];
        // SAFETY: identical lifetime contract to `softmax_last_dim`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.softmax_bf16,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    ELEMENTWISE_BLOCK * 4,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(softmax_last_dim_bf16)",
            )
        }
    }

    /// RMS normalization over the last dimension with an explicit BF16 scale.
    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context. The allocations must remain live and
    /// inaccessible to conflicting operations until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn rms_norm_bf16(
        &self,
        input: u64,
        scale: u64,
        output: u64,
        rows: usize,
        width: usize,
        epsilon: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        validate_nonnegative_finite(epsilon, "RMSNorm epsilon")?;
        let (rows64, width64) = checked_last_dim(rows, width)?;
        let grid = grid_for(rows64, 1, CUDA_GRID_X_MAX)?;
        let params = [
            p(&input),
            p(&scale),
            p(&output),
            p(&rows64),
            p(&width64),
            &epsilon as *const f32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `rms_norm`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.rms_norm_bf16,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    ELEMENTWISE_BLOCK * 4,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rms_norm_bf16)",
            )
        }
    }

    /// Dense linear projection: `[tokens, in_features] x [out_features, in_features]`
    /// -> `[tokens, out_features]`. Every product is accumulated in FP32.
    ///
    /// Pointers are device addresses (the driver's `CUdeviceptr`).
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn linear(
        &self,
        input: u64,
        weight: u64,
        output: u64,
        tokens: usize,
        in_features: usize,
        out_features: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.linear_dispatch(
            input,
            weight,
            output,
            tokens,
            in_features,
            out_features,
            false,
            stream,
        )
    }

    /// BF16 variant of `linear`.
    ///
    /// Pointers are device addresses (the driver's `CUdeviceptr`).
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn linear_bf16(
        &self,
        input: u64,
        weight: u64,
        output: u64,
        tokens: usize,
        in_features: usize,
        out_features: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.linear_dispatch(
            input,
            weight,
            output,
            tokens,
            in_features,
            out_features,
            true,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn linear_dispatch(
        &self,
        input: u64,
        weight: u64,
        output: u64,
        tokens: usize,
        in_features: usize,
        out_features: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (tokens64, inner64, cols64) = checked_matmul(tokens, in_features, out_features)?;
        let grid_x = grid_for(cols64, LINEAR_TILE, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(tokens64, 1, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&input),
            p(&weight),
            p(&output),
            p(&tokens64),
            p(&inner64),
            p(&cols64),
        ];
        let function = if bf16 {
            self.kernels.linear_bf16
        } else {
            self.kernels.linear_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    LINEAR_TILE,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(linear)",
            )
        }
    }

    /// Apply rotary embeddings to `[tokens, heads, head_dim]` activations.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rotary_embed(
        &self,
        input: u64,
        cos: u64,
        sin: u64,
        output: u64,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.rotary_dispatch(
            input, cos, sin, output, tokens, heads, head_dim, false, stream,
        )
    }

    /// BF16 variant of `rotary_embed`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rotary_embed_bf16(
        &self,
        input: u64,
        cos: u64,
        sin: u64,
        output: u64,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.rotary_dispatch(
            input, cos, sin, output, tokens, heads, head_dim, true, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn rotary_dispatch(
        &self,
        input: u64,
        cos: u64,
        sin: u64,
        output: u64,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if tokens == 0 || heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
            return Err(invalid(
                "rotary dimensions must be non-zero with an even head_dim",
            ));
        }
        let tokens64 = u64::try_from(tokens).map_err(|_| invalid("rotary token count overflow"))?;
        let heads64 = u64::try_from(heads).map_err(|_| invalid("rotary head count overflow"))?;
        let dim64 = u64::try_from(head_dim).map_err(|_| invalid("rotary dimension overflow"))?;
        let grid_x = grid_for(heads64, 1, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(tokens64, 1, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&input),
            p(&cos),
            p(&sin),
            p(&output),
            p(&tokens64),
            p(&heads64),
            p(&dim64),
        ];
        let function = if bf16 {
            self.kernels.rotary_bf16
        } else {
            self.kernels.rotary_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ROTARY_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rotary_embed)",
            )
        }
    }

    /// Grouped-query multi-head attention with an optional additive mask.
    ///
    /// `mask` is 0 when no mask tensor is supplied.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention(
        &self,
        query: u64,
        key: u64,
        value: u64,
        mask: u64,
        output: u64,
        scale: f32,
        query_tokens: usize,
        key_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        masked: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.attention_dispatch(
            query,
            key,
            value,
            mask,
            output,
            scale,
            query_tokens,
            key_tokens,
            heads,
            kv_heads,
            head_dim,
            masked,
            false,
            stream,
        )
    }

    /// BF16 variant of `attention`.
    ///
    /// `mask` is 0 when no mask tensor is supplied.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_bf16(
        &self,
        query: u64,
        key: u64,
        value: u64,
        mask: u64,
        output: u64,
        scale: f32,
        query_tokens: usize,
        key_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        masked: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.attention_dispatch(
            query,
            key,
            value,
            mask,
            output,
            scale,
            query_tokens,
            key_tokens,
            heads,
            kv_heads,
            head_dim,
            masked,
            true,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_dispatch(
        &self,
        query: u64,
        key: u64,
        value: u64,
        mask: u64,
        output: u64,
        scale: f32,
        query_tokens: usize,
        key_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        masked: bool,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if query_tokens == 0 || key_tokens == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(invalid("attention dimensions must be non-zero"));
        }
        if heads % kv_heads != 0 {
            return Err(invalid("attention heads must be a multiple of kv_heads"));
        }
        validate_attention_scale(scale)?;
        if masked && mask == 0 {
            return Err(invalid("masked attention requires a mask pointer"));
        }
        // The kernel keeps the score and probability vectors in dynamic shared
        // memory: two FP32 vectors of `key_tokens` entries.
        let key_tokens32 =
            u32::try_from(key_tokens).map_err(|_| invalid("attention key count overflow"))?;
        let shared = key_tokens32
            .checked_mul(2)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("attention shared memory overflow"))?;
        if shared > 48 * 1024 {
            return Err(invalid(
                "attention key length exceeds the 48 KiB static shared memory budget",
            ));
        }
        let (grid_x, grid_y) = attention_grid(heads, query_tokens)?;
        let query64 =
            u64::try_from(query_tokens).map_err(|_| invalid("attention query count overflow"))?;
        let key64 =
            u64::try_from(key_tokens).map_err(|_| invalid("attention key count overflow"))?;
        let heads64 = u64::try_from(heads).map_err(|_| invalid("attention head count overflow"))?;
        let kv64 =
            u64::try_from(kv_heads).map_err(|_| invalid("attention KV head count overflow"))?;
        let dim64 =
            u64::try_from(head_dim).map_err(|_| invalid("attention head dimension overflow"))?;
        let masked_flag: u64 = if masked { 1 } else { 0 };
        let params = [
            p(&query),
            p(&key),
            p(&value),
            p(&mask),
            p(&output),
            &scale as *const f32 as *const c_void,
            p(&query64),
            p(&key64),
            p(&heads64),
            p(&kv64),
            p(&dim64),
            p(&masked_flag),
        ];
        let function = if bf16 {
            self.kernels.attention_bf16
        } else {
            self.kernels.attention_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ATTENTION_THREADS,
                    1,
                    1,
                    shared,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(attention)",
            )
        }
    }

    /// Logit soft-capping: `cap * tanh(x / cap)`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    pub unsafe fn soft_cap(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        cap: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.soft_cap_dispatch(input, output, numel, cap, false, stream)
    }

    /// BF16 variant of `soft_cap`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn soft_cap_bf16(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        cap: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.soft_cap_dispatch(input, output, numel, cap, true, stream)
    }

    unsafe fn soft_cap_dispatch(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        cap: f32,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        validate_positive_finite(cap, "soft cap")?;
        let count = checked_count(numel, "soft_cap requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [
            p(&input),
            p(&output),
            p(&count),
            &cap as *const f32 as *const c_void,
        ];
        let function = if bf16 {
            self.kernels.soft_cap_bf16
        } else {
            self.kernels.soft_cap_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(soft_cap)",
            )
        }
    }

    /// Multiply by an explicit factor tensor. `factor_width` is 1 for a
    /// broadcast scalar factor, or `width` for a per-column factor.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scale(
        &self,
        input: u64,
        factor: u64,
        output: u64,
        numel: usize,
        width: usize,
        factor_width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scale_dispatch(
            input,
            factor,
            output,
            numel,
            width,
            factor_width,
            false,
            stream,
        )
    }

    /// BF16 variant of `scale`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scale_bf16(
        &self,
        input: u64,
        factor: u64,
        output: u64,
        numel: usize,
        width: usize,
        factor_width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scale_dispatch(
            input,
            factor,
            output,
            numel,
            width,
            factor_width,
            true,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn scale_dispatch(
        &self,
        input: u64,
        factor: u64,
        output: u64,
        numel: usize,
        width: usize,
        factor_width: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "scale requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        // A scalar factor needs no column rule, so `width` stays non-zero for
        // the per-column case only; the kernel ignores it when factor_width is 1.
        let columns = u64::try_from(width).map_err(|_| invalid("width overflow"))?;
        let factors = u64::try_from(factor_width).map_err(|_| invalid("factor width overflow"))?;
        if factor_width != 1 && factor_width != width {
            return Err(invalid(
                "scale factor must have one element or the last dimension",
            ));
        }
        if factor_width == 1 && width == 0 {
            return Err(invalid("scale requires a non-empty tensor"));
        }
        let params = [
            p(&input),
            p(&factor),
            p(&output),
            p(&count),
            p(&columns),
            p(&factors),
        ];
        let function = if bf16 {
            self.kernels.scale_bf16
        } else {
            self.kernels.scale_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(scale)",
            )
        }
    }

    /// Multiply by an FP32 scalar. The factor is a scalar, not a tensor: the
    /// product is evaluated in FP32 and rounded once to the input dtype.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn scale_scalar(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        factor: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scale_scalar_dispatch(input, output, numel, factor, false, stream)
    }

    /// BF16 variant of `scale_scalar`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context and stay live until the stream completion
    /// event has been observed by the caller.
    pub unsafe fn scale_scalar_bf16(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        factor: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scale_scalar_dispatch(input, output, numel, factor, true, stream)
    }

    unsafe fn scale_scalar_dispatch(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        factor: f32,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if !factor.is_finite() {
            return Err(invalid("scale factor must be finite"));
        }
        let count = checked_count(numel, "scale_scalar requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [
            p(&input),
            p(&output),
            p(&count),
            &factor as *const f32 as *const c_void,
        ];
        let function = if bf16 {
            self.kernels.scale_scalar_bf16
        } else {
            self.kernels.scale_scalar_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(scale_scalar)",
            )
        }
    }

    /// Zero a live device allocation. Kept for callers that need a cleared
    /// buffer: the accumulation kernels write their destination in full, so
    /// they no longer require a pre-zero.
    /// # Safety
    /// `output` must reference a live allocation of at least `bytes` bytes in
    /// this engine's CUDA context.
    pub unsafe fn zero(
        &self,
        output: u64,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if bytes == 0 {
            return Err(invalid("zero-sized memset"));
        }
        // SAFETY: the memset targets a live allocation on this stream.
        unsafe {
            check(
                crate::driver::cuMemsetD8Async(output, 0, bytes, stream.raw),
                "cuMemsetD8Async",
            )
        }
    }

    /// Bit-exact BF16 widening to F32. The BF16 input uses `numel` elements;
    /// the F32 output must reserve `numel * 4` bytes.
    /// # Safety
    /// Both pointers must reference live, sufficiently sized allocations in
    /// this engine's CUDA context.
    pub unsafe fn widen_bf16(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "widen requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&input), p(&output), p(&count)];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.widen_bf16_f32,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(widen)",
            )
        }
    }

    /// Router selection for `[tokens, experts]` FP32 scores. One block per
    /// token; the block covers every expert, so `experts` must not exceed the
    /// launch block width.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_top_k(
        &self,
        scores: u64,
        per_expert_scale: u64,
        output: u64,
        tokens: usize,
        experts: usize,
        top_k: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if tokens == 0 || experts == 0 || top_k == 0 || top_k > experts {
            return Err(invalid("router dimensions are invalid"));
        }
        if experts > ELEMENTWISE_BLOCK as usize {
            return Err(invalid(
                "router expert count exceeds the launch block width",
            ));
        }
        // The row probabilities and their expert indices live in dynamic
        // shared memory; the block-wide maximum uses a static buffer.
        let experts32 =
            u32::try_from(experts).map_err(|_| invalid("router expert count overflow"))?;
        let shared = experts32
            .checked_mul(8)
            .ok_or_else(|| invalid("router shared memory overflow"))?;
        if shared > 48 * 1024 {
            return Err(invalid("router shared memory exceeds 48 KiB"));
        }
        let tokens64 = u64::try_from(tokens).map_err(|_| invalid("token count overflow"))?;
        let experts64 = u64::try_from(experts).map_err(|_| invalid("expert count overflow"))?;
        let top_k64 = u64::try_from(top_k).map_err(|_| invalid("top-k overflow"))?;
        let params = [
            p(&scores),
            p(&per_expert_scale),
            p(&output),
            p(&tokens64),
            p(&experts64),
            p(&top_k64),
        ];
        let grid_x = grid_for(tokens64, 1, CUDA_GRID_X_MAX)?;
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.router_top_k_f32,
                    grid_x,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    shared,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(router_top_k)",
            )
        }
    }

    /// `gelu_pytorch_tanh(gate) * up` over `[rows, cols]`, F32.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    pub unsafe fn gelu_mul_up(
        &self,
        gate: u64,
        up: u64,
        output: u64,
        numel: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.gelu_mul_up_dispatch(gate, up, output, numel, false, stream)
    }

    /// BF16 variant of `gelu_mul_up`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    pub unsafe fn gelu_mul_up_bf16(
        &self,
        gate: u64,
        up: u64,
        output: u64,
        numel: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.gelu_mul_up_dispatch(gate, up, output, numel, true, stream)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn gelu_mul_up_dispatch(
        &self,
        gate: u64,
        up: u64,
        output: u64,
        numel: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "gelu_mul_up requires at least one element")?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&gate), p(&up), p(&output), p(&count)];
        let function = if bf16 {
            self.kernels.gelu_mul_up_bf16
        } else {
            self.kernels.gelu_mul_up_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(gelu_mul_up)",
            )
        }
    }

    /// Row gather with F32-encoded indices: `input [rows, width]`,
    /// `indices [out_rows]` -> `output [out_rows, width]`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gather_rows(
        &self,
        input: u64,
        indices: u64,
        output: u64,
        input_rows: usize,
        out_rows: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.gather_rows_dispatch(
            input, indices, output, input_rows, out_rows, width, false, stream,
        )
    }

    /// BF16 variant of `gather_rows`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gather_rows_bf16(
        &self,
        input: u64,
        indices: u64,
        output: u64,
        input_rows: usize,
        out_rows: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.gather_rows_dispatch(
            input, indices, output, input_rows, out_rows, width, true, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn gather_rows_dispatch(
        &self,
        input: u64,
        indices: u64,
        output: u64,
        input_rows: usize,
        out_rows: usize,
        width: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (rows64, width64) = checked_last_dim(out_rows, width)?;
        let input_rows64 =
            u64::try_from(input_rows).map_err(|_| invalid("input row count overflow"))?;
        let grid_x = grid_for(rows64, 1, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(width64, ELEMENTWISE_BLOCK, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&input),
            p(&indices),
            p(&output),
            p(&input_rows64),
            p(&rows64),
            p(&width64),
        ];
        let function = if bf16 {
            self.kernels.gather_rows_bf16
        } else {
            self.kernels.gather_rows_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(gather_rows)",
            )
        }
    }

    /// Weighted scatter-add, accumulated in the CPU reference's order: one
    /// thread sums each destination row over the pairs in increasing pair index
    /// in FP32, then narrows once. The destination is written in full, so no
    /// pre-zero is needed.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scatter_add(
        &self,
        source: u64,
        weights: u64,
        rows: u64,
        output: u64,
        pairs: usize,
        width: usize,
        out_rows: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scatter_add_dispatch(
            source, weights, rows, output, pairs, width, out_rows, false, stream,
        )
    }

    /// BF16 variant of `scatter_add`: FP32 accumulation in pair order, narrowed
    /// to BF16 once at output, exactly as the CPU reference.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scatter_add_bf16(
        &self,
        source: u64,
        weights: u64,
        rows: u64,
        output: u64,
        pairs: usize,
        width: usize,
        out_rows: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scatter_add_dispatch(
            source, weights, rows, output, pairs, width, out_rows, true, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn scatter_add_dispatch(
        &self,
        source: u64,
        weights: u64,
        rows: u64,
        output: u64,
        pairs: usize,
        width: usize,
        out_rows: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (pairs64, width64) = checked_last_dim(pairs, width)?;
        let out_rows64 =
            u64::try_from(out_rows).map_err(|_| invalid("output row count overflow"))?;
        let grid_x = grid_for(out_rows64, 1, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(width64, ELEMENTWISE_BLOCK, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&source),
            p(&weights),
            p(&rows),
            p(&output),
            p(&pairs64),
            p(&width64),
            p(&out_rows64),
        ];
        let function = if bf16 {
            self.kernels.scatter_add_bf16
        } else {
            self.kernels.scatter_add_f32
        };
        // SAFETY: identical lifetime contract to `add`; the grid runs one block
        // per destination row, which writes every output cell.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(scatter_add)",
            )
        }
    }

    /// Embedding gather with F32-encoded ids and an explicit scale:
    /// `ids [tokens]`, `table [vocab, width]` -> `output [tokens, width]`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn embed_gather(
        &self,
        ids: u64,
        table: u64,
        output: u64,
        tokens: usize,
        width: usize,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.embed_gather_dispatch(ids, table, output, tokens, width, scale, false, stream)
    }

    /// BF16 variant of `embed_gather`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn embed_gather_bf16(
        &self,
        ids: u64,
        table: u64,
        output: u64,
        tokens: usize,
        width: usize,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.embed_gather_dispatch(ids, table, output, tokens, width, scale, true, stream)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn embed_gather_dispatch(
        &self,
        ids: u64,
        table: u64,
        output: u64,
        tokens: usize,
        width: usize,
        scale: f32,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        validate_finite(scale, "embedding scale")?;
        let (tokens64, width64) = checked_last_dim(tokens, width)?;
        let grid_x = grid_for(tokens64, 1, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(width64, ELEMENTWISE_BLOCK, CUDA_GRID_Y_MAX)?;
        let params = [
            p(&ids),
            p(&table),
            p(&output),
            p(&tokens64),
            p(&width64),
            &scale as *const f32 as *const c_void,
        ];
        let function = if bf16 {
            self.kernels.embed_gather_bf16
        } else {
            self.kernels.embed_gather_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(embed_gather)",
            )
        }
    }

    /// Per-row zeroing by F32 flags: `flags [rows]`, `flags[row] == 1.0`
    /// yields zeros for that row.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    pub unsafe fn row_mask(
        &self,
        input: u64,
        flags: u64,
        output: u64,
        rows: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.row_mask_dispatch(input, flags, output, rows, width, false, stream)
    }

    /// BF16 variant of `row_mask`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    pub unsafe fn row_mask_bf16(
        &self,
        input: u64,
        flags: u64,
        output: u64,
        rows: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.row_mask_dispatch(input, flags, output, rows, width, true, stream)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn row_mask_dispatch(
        &self,
        input: u64,
        flags: u64,
        output: u64,
        rows: usize,
        width: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (rows64, width64) = checked_last_dim(rows, width)?;
        let grid_x = grid_for(rows64, 1, CUDA_GRID_X_MAX)?;
        let grid_y = grid_for(width64, ELEMENTWISE_BLOCK, CUDA_GRID_Y_MAX)?;
        let params = [p(&input), p(&flags), p(&output), p(&rows64), p(&width64)];
        let function = if bf16 {
            self.kernels.row_mask_bf16
        } else {
            self.kernels.row_mask_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(row_mask)",
            )
        }
    }

    /// `(x * scale) - bias` over the last dimension, F32.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scale_bias(
        &self,
        input: u64,
        scale: u64,
        bias: u64,
        output: u64,
        numel: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scale_bias_dispatch(input, scale, bias, output, numel, width, false, stream)
    }

    /// BF16 variant of `scale_bias`.
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scale_bias_bf16(
        &self,
        input: u64,
        scale: u64,
        bias: u64,
        output: u64,
        numel: usize,
        width: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.scale_bias_dispatch(input, scale, bias, output, numel, width, true, stream)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn scale_bias_dispatch(
        &self,
        input: u64,
        scale: u64,
        bias: u64,
        output: u64,
        numel: usize,
        width: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let (count, width64) = checked_last_dim(numel, width)?;
        let grid = grid_for(count, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [
            p(&input),
            p(&scale),
            p(&bias),
            p(&output),
            p(&count),
            p(&width64),
        ];
        let function = if bf16 {
            self.kernels.scale_bias_bf16
        } else {
            self.kernels.scale_bias_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    ELEMENTWISE_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(scale_bias)",
            )
        }
    }

    // -----------------------------------------------------------------------
    // M11.5 Clover primitive launchers.
    //
    // Every launcher re-checks the `clover.cu` shape constraints
    // (`CLOVER_MAX_*`) and the CUDA grid axes before `cuLaunchKernel`, so a
    // configuration the kernels cannot execute is a typed
    // `InvalidLaunchConfiguration`, never a miscompute. The scalar
    // `output_dtype` argument encodes the explicit activation rounding
    // precision: 0 = F32, 1 = BF16; it is never inferred from the tensor
    // dtype, which is FP32 for every GDN slot.
    // -----------------------------------------------------------------------

    /// GDN decay and update gates: F32 `[tokens, heads]` streams plus
    /// `[heads]` parameters in, packed F32 `[tokens, 2 * heads]` out.
    ///
    /// # Safety
    /// Every pointer must reference a live, sufficiently sized allocation in
    /// this engine's CUDA context, live until the stream completion event has
    /// been observed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_gates(
        &self,
        a: u64,
        b: u64,
        a_log: u64,
        dt_bias: u64,
        output: u64,
        tokens: usize,
        value_heads: usize,
        output_dtype: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        check_activation_dtype(output_dtype)?;
        if tokens == 0 || value_heads == 0 {
            return Err(invalid("gdn_gates dimensions must be non-zero"));
        }
        let numel = checked_output_product("gdn_gates input", &[tokens, value_heads])?;
        checked_gdn_gates_output_elements(tokens, value_heads)?;
        let grid = grid_for(numel, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let tokens64 = tokens as u64;
        let heads64 = value_heads as u64;
        let params = [
            p(&a),
            p(&b),
            p(&a_log),
            p(&dt_bias),
            p(&output),
            p(&tokens64),
            p(&heads64),
            &output_dtype as *const i32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.gdn_gates_f32,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(gdn_gates)",
            )
        }
    }

    /// Causal depthwise conv + SiLU with explicit state transition. Output is
    /// the flat packed region `[tokens * channels + channels * (K - 1)]`.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn causal_conv_silu(
        &self,
        input: u64,
        history: u64,
        weights: u64,
        valid: u64,
        output: u64,
        tokens: usize,
        channels: usize,
        kernel_width: usize,
        output_dtype: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        check_activation_dtype(output_dtype)?;
        if tokens == 0 || channels == 0 {
            return Err(invalid("causal_conv_silu dimensions must be non-zero"));
        }
        if kernel_width == 0 || kernel_width > CLOVER_MAX_KERNEL_WIDTH {
            return Err(invalid(
                "causal_conv_silu kernel_width must be in [1, CLOVER_MAX_KERNEL_WIDTH]",
            ));
        }
        checked_causal_conv_output_elements(tokens, channels, kernel_width)?;
        let grid = grid_for(channels as u64, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let tokens64 = tokens as u64;
        let channels64 = channels as u64;
        let kernel_width32 = i32::try_from(kernel_width).map_err(|_| invalid("K overflow"))?;
        let params = [
            p(&input),
            p(&history),
            p(&weights),
            p(&valid),
            p(&output),
            p(&tokens64),
            p(&channels64),
            &kernel_width32 as *const i32 as *const c_void,
            &output_dtype as *const i32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.causal_conv_silu_f32,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(causal_conv_silu)",
            )
        }
    }

    /// Bidirectional block-preview conv over the read-only clean history.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block_conv_silu(
        &self,
        input: u64,
        clean_history: u64,
        causal_weights: u64,
        right_weights: u64,
        valid: u64,
        output: u64,
        tokens: usize,
        channels: usize,
        kernel_width: usize,
        output_dtype: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        check_activation_dtype(output_dtype)?;
        if tokens == 0 || channels == 0 {
            return Err(invalid("block_conv_silu dimensions must be non-zero"));
        }
        if kernel_width == 0 || kernel_width > CLOVER_MAX_KERNEL_WIDTH {
            return Err(invalid(
                "block_conv_silu kernel_width must be in [1, CLOVER_MAX_KERNEL_WIDTH]",
            ));
        }
        let (numel, _, _) = checked_block_conv_windows(tokens, channels, kernel_width)?;
        let grid = grid_for(numel, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let tokens64 = tokens as u64;
        let channels64 = channels as u64;
        let kernel_width32 = i32::try_from(kernel_width).map_err(|_| invalid("K overflow"))?;
        let params = [
            p(&input),
            p(&clean_history),
            p(&causal_weights),
            p(&right_weights),
            p(&valid),
            p(&output),
            p(&tokens64),
            p(&channels64),
            &kernel_width32 as *const i32 as *const c_void,
            &output_dtype as *const i32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.block_conv_silu_f32,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(block_conv_silu)",
            )
        }
    }

    /// Recurrent delta-rule commit over the FP32 state. One block per value
    /// head, one thread per value-dim row; `query_scale` is the caller's
    /// `(key_dim as f32).sqrt().recip()` — computed on the host exactly like
    /// the reference, never re-derived on the device.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`; `state` is read-only,
    /// `output` carries activations then the committed state.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_commit(
        &self,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        valid: u64,
        state: u64,
        output: u64,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        output_dtype: i32,
        query_scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        check_activation_dtype(output_dtype)?;
        validate_positive_scale(query_scale)?;
        if tokens == 0 || key_heads == 0 || value_heads == 0 || key_dim == 0 || value_dim == 0 {
            return Err(invalid("recurrent_commit dimensions must be non-zero"));
        }
        if value_heads % key_heads != 0 {
            return Err(invalid(
                "recurrent_commit requires value_heads % key_heads == 0",
            ));
        }
        if key_dim > CLOVER_MAX_HEAD_DIM || value_dim > CLOVER_MAX_HEAD_DIM {
            return Err(invalid(
                "recurrent_commit head dimensions exceed CLOVER_MAX_HEAD_DIM",
            ));
        }
        if value_dim > CLOVER_MAX_BLOCK_THREADS {
            return Err(invalid(
                "recurrent_commit block exceeds CUDA block thread limit",
            ));
        }
        checked_recurrent_commit_output_elements(
            tokens,
            key_heads,
            value_heads,
            value_dim,
            key_dim,
        )?;
        let grid = grid_for(value_heads as u64, 1, CUDA_GRID_X_MAX)?;
        let shared = (key_dim as u32)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("recurrent_commit shared memory overflow"))?;
        let tokens64 = tokens as u64;
        let key_heads64 = key_heads as u64;
        let value_heads64 = value_heads as u64;
        let key_dim64 = key_dim as u64;
        let value_dim64 = value_dim as u64;
        let params = [
            p(&q),
            p(&k),
            p(&v),
            p(&g),
            p(&beta),
            p(&valid),
            p(&state),
            p(&output),
            p(&tokens64),
            p(&key_heads64),
            p(&value_heads64),
            p(&key_dim64),
            p(&value_dim64),
            &output_dtype as *const i32 as *const c_void,
            &query_scale as *const f32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.recurrent_commit_f32,
                    grid,
                    1,
                    1,
                    value_dim as u32,
                    1,
                    1,
                    shared,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(recurrent_commit)",
            )
        }
    }

    /// Read-only bidirectional block preview. One block per (query token,
    /// value head), one thread per value-dim row.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`; `clean_state` is
    /// read-only.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block_preview(
        &self,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        valid: u64,
        clean_state: u64,
        logit_scale: u64,
        history_bias: u64,
        history_c: u64,
        output: u64,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        output_dtype: i32,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        check_activation_dtype(output_dtype)?;
        validate_positive_scale(scale)?;
        if tokens == 0 || key_heads == 0 || value_heads == 0 || key_dim == 0 || value_dim == 0 {
            return Err(invalid("block_preview dimensions must be non-zero"));
        }
        if value_heads % key_heads != 0 {
            return Err(invalid(
                "block_preview requires value_heads % key_heads == 0",
            ));
        }
        if key_dim > CLOVER_MAX_HEAD_DIM || value_dim > CLOVER_MAX_HEAD_DIM {
            return Err(invalid(
                "block_preview head dimensions exceed CLOVER_MAX_HEAD_DIM",
            ));
        }
        if tokens > CLOVER_MAX_PREVIEW_TOKENS {
            return Err(invalid(
                "block_preview tokens exceed CLOVER_MAX_PREVIEW_TOKENS",
            ));
        }
        if value_dim > CLOVER_MAX_BLOCK_THREADS {
            return Err(invalid(
                "block_preview block exceeds CUDA block thread limit",
            ));
        }
        checked_output_product("block_preview output", &[tokens, value_heads, value_dim])?;
        let grid_y = u32::try_from(tokens).map_err(|_| invalid("tokens overflow grid.y"))?;
        if grid_y > 65_535 {
            return Err(invalid("block_preview grid.y exceeds CUDA axis maximum"));
        }
        let grid_x = grid_for(value_heads as u64, 1, CUDA_GRID_X_MAX)?;
        let shared = (2 * key_dim + 2 * (tokens + 1))
            .checked_mul(4)
            .ok_or_else(|| invalid("block_preview shared memory overflow"))?;
        if shared > 48 * 1024 {
            return Err(invalid("block_preview shared memory exceeds 48 KiB budget"));
        }
        let tokens64 = tokens as u64;
        let key_heads64 = key_heads as u64;
        let value_heads64 = value_heads as u64;
        let key_dim64 = key_dim as u64;
        let value_dim64 = value_dim as u64;
        let params = [
            p(&q),
            p(&k),
            p(&v),
            p(&g),
            p(&valid),
            p(&clean_state),
            p(&logit_scale),
            p(&history_bias),
            p(&history_c),
            p(&output),
            p(&tokens64),
            p(&key_heads64),
            p(&value_heads64),
            p(&key_dim64),
            p(&value_dim64),
            &output_dtype as *const i32 as *const c_void,
            &scale as *const f32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.block_preview_f32,
                    grid_x,
                    grid_y,
                    1,
                    value_dim as u32,
                    1,
                    1,
                    shared as u32,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(block_preview)",
            )
        }
    }

    /// GDN RMSNorm with SiLU output gate; `bf16` selects the tensor-dtype
    /// variant (input, scale and gate share the storage dtype; the single
    /// rounding happens at store).
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm_silu_gate(
        &self,
        input: u64,
        scale: u64,
        gate: u64,
        output: u64,
        rows: usize,
        width: usize,
        epsilon: f32,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if rows == 0 || width == 0 {
            return Err(invalid("rms_norm_silu_gate dimensions must be non-zero"));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(invalid(
                "rms_norm_silu_gate epsilon must be finite and non-negative",
            ));
        }
        checked_rowwise_output_elements(rows, width)?;
        let grid = grid_for(rows as u64, 1, CUDA_GRID_X_MAX)?;
        let rows64 = rows as u64;
        let width64 = width as u64;
        let params = [
            p(&input),
            p(&scale),
            p(&gate),
            p(&output),
            p(&rows64),
            p(&width64),
            &epsilon as *const f32 as *const c_void,
        ];
        let function = if bf16 {
            self.kernels.rms_norm_silu_gate_bf16
        } else {
            self.kernels.rms_norm_silu_gate_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rms_norm_silu_gate)",
            )
        }
    }

    /// SwiGLU intermediate `silu(gate) * up`, one final rounding.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    pub unsafe fn silu_mul_up(
        &self,
        gate: u64,
        up: u64,
        output: u64,
        numel: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "silu_mul_up requires at least one element")?;
        let grid = grid_for(count, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&gate), p(&up), p(&output), p(&count)];
        let function = if bf16 {
            self.kernels.silu_mul_up_bf16
        } else {
            self.kernels.silu_mul_up_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(silu_mul_up)",
            )
        }
    }

    /// Clover natural routing with block coreset. One block per batch.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_top_k_clover(
        &self,
        logits: u64,
        valid: u64,
        output: u64,
        batch_size: usize,
        tokens_per_batch: usize,
        experts: usize,
        top_k: usize,
        coreset_enabled: bool,
        coreset_top_p: f32,
        preview: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if batch_size == 0 || tokens_per_batch == 0 || experts == 0 {
            return Err(invalid("router_top_k_clover dimensions must be non-zero"));
        }
        if top_k == 0 || top_k > experts {
            return Err(invalid("router_top_k_clover top_k must be in [1, experts]"));
        }
        if experts > CLOVER_MAX_EXPERTS {
            return Err(invalid(
                "router_top_k_clover experts exceed CLOVER_MAX_EXPERTS",
            ));
        }
        if top_k > CLOVER_MAX_TOP_K {
            return Err(invalid(
                "router_top_k_clover top_k exceeds CLOVER_MAX_TOP_K",
            ));
        }
        if !coreset_top_p.is_finite() || coreset_top_p <= 0.0 || coreset_top_p > 1.0 {
            return Err(invalid(
                "router_top_k_clover coreset_top_p must be in (0, 1]",
            ));
        }
        checked_router_output_elements(batch_size, tokens_per_batch, experts, top_k)?;
        let grid = grid_for(batch_size as u64, 1, CUDA_GRID_X_MAX)?;
        let shared = (4 * experts + 1)
            .checked_mul(4)
            .ok_or_else(|| invalid("router_top_k_clover shared memory overflow"))?;
        if shared > 48 * 1024 {
            return Err(invalid(
                "router_top_k_clover shared memory exceeds 48 KiB budget",
            ));
        }
        let tokens_per_batch64 = tokens_per_batch as u64;
        let experts64 = experts as u64;
        let top_k32 = i32::try_from(top_k).map_err(|_| invalid("top_k overflow"))?;
        let coreset_enabled32 = i32::from(coreset_enabled);
        let preview32 = i32::from(preview);
        let params = [
            p(&logits),
            p(&valid),
            p(&output),
            p(&tokens_per_batch64),
            p(&experts64),
            &top_k32 as *const i32 as *const c_void,
            &coreset_enabled32 as *const i32 as *const c_void,
            &coreset_top_p as *const f32 as *const c_void,
            &preview32 as *const i32 as *const c_void,
        ];
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    self.kernels.router_top_k_clover_f32,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    shared as u32,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(router_top_k_clover)",
            )
        }
    }

    /// Clover partial RoPE. `rotary_dim < head_dim` rotates only the first
    /// `rotary_dim` positions (pairing at `rotary_dim / 2`); the tail is
    /// copied with the input's exact bits. Not the frozen M10 full rotary.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rotary_embed_partial(
        &self,
        input: u64,
        cos_table: u64,
        sin_table: u64,
        output: u64,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if tokens == 0 || heads == 0 || head_dim == 0 || rotary_dim == 0 {
            return Err(invalid("rotary_embed_partial dimensions must be non-zero"));
        }
        if rotary_dim % 2 != 0 || rotary_dim > head_dim {
            return Err(invalid(
                "rotary_embed_partial requires even rotary_dim <= head_dim",
            ));
        }
        checked_partial_rotary_windows(tokens, heads, head_dim, rotary_dim)?;
        let (grid_x, grid_y) = rotary_grid(heads, tokens)?;
        let tokens64 = tokens as u64;
        let heads64 = heads as u64;
        let head_dim64 = head_dim as u64;
        let rotary_dim64 = rotary_dim as u64;
        let params = [
            p(&input),
            p(&cos_table),
            p(&sin_table),
            p(&output),
            p(&tokens64),
            p(&heads64),
            p(&head_dim64),
            p(&rotary_dim64),
        ];
        let function = if bf16 {
            self.kernels.rotary_embed_partial_bf16
        } else {
            self.kernels.rotary_embed_partial_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rotary_embed_partial)",
            )
        }
    }

    /// Clover pinned-reference attention (`Fp32UntilSoftmax`): the score
    /// chain stays FP32; only the softmax probabilities narrow before the
    /// value reduction. Distinct from the frozen M10 attention, which
    /// materializes activation-dtype scores.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`; `mask` must be non-null
    /// exactly when `masked` is set.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_fp32_scores(
        &self,
        query: u64,
        key: u64,
        value: u64,
        mask: u64,
        output: u64,
        scale: f32,
        query_tokens: usize,
        key_tokens: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        masked: bool,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        validate_attention_scale(scale)?;
        if query_tokens == 0 || key_tokens == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(invalid("attention_fp32_scores dimensions must be non-zero"));
        }
        if heads % kv_heads != 0 {
            return Err(invalid(
                "attention_fp32_scores heads must be a multiple of kv_heads",
            ));
        }
        if masked && mask == 0 {
            return Err(invalid("masked attention requires a mask pointer"));
        }
        if key_tokens > CLOVER_MAX_ATTENTION_KEYS {
            return Err(invalid(
                "attention_fp32_scores key length exceeds the 48 KiB shared memory budget",
            ));
        }
        if query_tokens > 65_535 {
            return Err(invalid(
                "attention_fp32_scores grid.y exceeds CUDA axis maximum",
            ));
        }
        checked_clover_attention_windows(query_tokens, heads, head_dim, key_tokens, kv_heads)?;
        let (grid_x, grid_y) = attention_grid(heads, query_tokens)?;
        let shared = (key_tokens as u32)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("attention shared memory overflow"))?;
        let query64 = query_tokens as u64;
        let key64 = key_tokens as u64;
        let heads64 = heads as u64;
        let kv64 = kv_heads as u64;
        let dim64 = head_dim as u64;
        let masked_flag: u64 = u64::from(masked);
        let params = [
            p(&query),
            p(&key),
            p(&value),
            p(&mask),
            p(&output),
            &scale as *const f32 as *const c_void,
            p(&query64),
            p(&key64),
            p(&heads64),
            p(&kv64),
            p(&dim64),
            p(&masked_flag),
        ];
        let function = if bf16 {
            self.kernels.attention_fp32_scores_bf16
        } else {
            self.kernels.attention_fp32_scores_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    ATTENTION_THREADS,
                    1,
                    1,
                    shared,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(attention_fp32_scores)",
            )
        }
    }

    /// Clover zero-centered RMSNorm: effective scale `1 + weight`, plain FP32
    /// row sum, one final storage-dtype rounding.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm_zero_centered(
        &self,
        input: u64,
        scale: u64,
        output: u64,
        rows: usize,
        width: usize,
        epsilon: f32,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        if rows == 0 || width == 0 {
            return Err(invalid(
                "rms_norm_zero_centered dimensions must be non-zero",
            ));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(invalid(
                "rms_norm_zero_centered epsilon must be finite and non-negative",
            ));
        }
        checked_rowwise_output_elements(rows, width)?;
        let grid = grid_for(rows as u64, 1, CUDA_GRID_X_MAX)?;
        let rows64 = rows as u64;
        let width64 = width as u64;
        let params = [
            p(&input),
            p(&scale),
            p(&output),
            p(&rows64),
            p(&width64),
            &epsilon as *const f32 as *const c_void,
        ];
        let function = if bf16 {
            self.kernels.rms_norm_zero_centered_bf16
        } else {
            self.kernels.rms_norm_zero_centered_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(rms_norm_zero_centered)",
            )
        }
    }

    /// Clover attention output gate: `attention * sigmoid(gate)` with the
    /// sigmoid rounded to the storage dtype before the product.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    pub unsafe fn attention_output_gate(
        &self,
        attention: u64,
        gate: u64,
        output: u64,
        numel: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "attention_output_gate requires at least one element")?;
        let grid = grid_for(count, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&attention), p(&gate), p(&output), p(&count)];
        let function = if bf16 {
            self.kernels.attention_output_gate_bf16
        } else {
            self.kernels.attention_output_gate_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(attention_output_gate)",
            )
        }
    }

    /// Elementwise logistic sigmoid, one final storage-dtype rounding.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    pub unsafe fn sigmoid(
        &self,
        input: u64,
        output: u64,
        numel: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "sigmoid requires at least one element")?;
        let grid = grid_for(count, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&input), p(&output), p(&count)];
        let function = if bf16 {
            self.kernels.sigmoid_bf16
        } else {
            self.kernels.sigmoid_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(sigmoid)",
            )
        }
    }

    /// Elementwise multiplication of two same-shape, same-dtype tensors.
    ///
    /// # Safety
    /// Same pointer-lifetime contract as `gdn_gates`.
    pub unsafe fn mul(
        &self,
        lhs: u64,
        rhs: u64,
        output: u64,
        numel: usize,
        bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.prepare(stream)?;
        let count = checked_count(numel, "mul requires at least one element")?;
        let grid = grid_for(count, CLOVER_BLOCK, CUDA_GRID_X_MAX)?;
        let params = [p(&lhs), p(&rhs), p(&output), p(&count)];
        let function = if bf16 {
            self.kernels.mul_bf16
        } else {
            self.kernels.mul_f32
        };
        // SAFETY: identical lifetime contract to `add`.
        unsafe {
            check(
                crate::driver::cuLaunchKernel(
                    function,
                    grid,
                    1,
                    1,
                    CLOVER_BLOCK,
                    1,
                    1,
                    0,
                    stream.raw,
                    params.as_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(mul)",
            )
        }
    }
}

fn validate_attention_scale(scale: f32) -> Result<(), CudaError> {
    if !scale.is_finite() || scale == 0.0 {
        return Err(invalid("attention scale must be finite and non-zero"));
    }
    Ok(())
}

fn validate_finite(value: f32, label: &str) -> Result<(), CudaError> {
    if !value.is_finite() {
        return Err(invalid(&format!("{label} must be finite")));
    }
    Ok(())
}

fn validate_nonnegative_finite(value: f32, label: &str) -> Result<(), CudaError> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid(&format!("{label} must be finite and non-negative")));
    }
    Ok(())
}

fn validate_positive_finite(value: f32, label: &str) -> Result<(), CudaError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid(&format!(
            "{label} must be finite and strictly positive"
        )));
    }
    Ok(())
}

fn validate_positive_scale(scale: f32) -> Result<(), CudaError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid("scale must be finite and strictly positive"));
    }
    Ok(())
}

fn check_activation_dtype(output_dtype: i32) -> Result<(), CudaError> {
    if output_dtype == 0 || output_dtype == 1 {
        Ok(())
    } else {
        Err(invalid(
            "activation output_dtype must be 0 (F32) or 1 (BF16): no implicit rounding",
        ))
    }
}

fn load_module(context: Rc<ContextInner>, image: &str) -> Result<ModuleInner, CudaError> {
    let image = CString::new(image)
        .map_err(|_| CudaError::InvalidLaunchConfiguration("PTX contains a NUL byte".into()))?;
    let mut raw = ptr::null_mut();
    // SAFETY: image is a NUL-terminated PTX string and raw is valid output storage.
    let code = unsafe { crate::driver::cuModuleLoadData(&mut raw, image.as_ptr().cast()) };
    if code != CUDA_SUCCESS {
        return Err(CudaError::KernelModuleLoad { code });
    }
    Ok(ModuleInner { raw, context })
}

fn checked_count(numel: usize, message: &str) -> Result<u64, CudaError> {
    if numel == 0 {
        return Err(invalid(message));
    }
    u64::try_from(numel).map_err(|_| invalid("element count overflow"))
}

fn checked_matmul(rows: usize, inner: usize, cols: usize) -> Result<(u64, u64, u64), CudaError> {
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(invalid("matmul dimensions must be non-zero"));
    }
    Ok((
        u64::try_from(rows).map_err(|_| invalid("row count overflow"))?,
        u64::try_from(inner).map_err(|_| invalid("inner dimension overflow"))?,
        u64::try_from(cols).map_err(|_| invalid("column count overflow"))?,
    ))
}

fn checked_last_dim(rows: usize, width: usize) -> Result<(u64, u64), CudaError> {
    if rows == 0 || width == 0 {
        return Err(invalid("softmax/rms_norm dimensions must be non-zero"));
    }
    Ok((
        u64::try_from(rows).map_err(|_| invalid("row count overflow"))?,
        u64::try_from(width).map_err(|_| invalid("width overflow"))?,
    ))
}

fn checked_output_product(label: &str, dimensions: &[usize]) -> Result<u64, CudaError> {
    dimensions.iter().try_fold(1_u64, |product, dimension| {
        let dimension = u64::try_from(*dimension)
            .map_err(|_| invalid(&format!("{label} dimension overflow")))?;
        product
            .checked_mul(dimension)
            .ok_or_else(|| invalid(&format!("{label} element count overflow")))
    })
}

fn checked_clover_attention_windows(
    query_tokens: usize,
    heads: usize,
    head_dim: usize,
    key_tokens: usize,
    kv_heads: usize,
) -> Result<(u64, u64, u64), CudaError> {
    let query_output = checked_output_product(
        "Clover attention query/output",
        &[query_tokens, heads, head_dim],
    )?;
    let key_value = checked_output_product(
        "Clover attention key/value",
        &[key_tokens, kv_heads, head_dim],
    )?;
    let mask = checked_output_product("Clover attention mask", &[query_tokens, key_tokens])?;
    Ok((query_output, key_value, mask))
}

fn checked_rowwise_output_elements(rows: usize, width: usize) -> Result<u64, CudaError> {
    checked_output_product("Clover rowwise output", &[rows, width])
}

fn checked_partial_rotary_windows(
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
) -> Result<(u64, u64), CudaError> {
    let output_elements =
        checked_output_product("partial rotary input/output", &[tokens, heads, head_dim])?;
    let table_elements = checked_output_product("partial rotary tables", &[tokens, rotary_dim])?;
    Ok((output_elements, table_elements))
}

fn checked_block_conv_windows(
    tokens: usize,
    channels: usize,
    kernel_width: usize,
) -> Result<(u64, u64, u64), CudaError> {
    if kernel_width == 0 || kernel_width > CLOVER_MAX_KERNEL_WIDTH {
        return Err(invalid(
            "block convolution kernel width is outside the supported range",
        ));
    }
    let history_width = kernel_width - 1;
    let tokens64 =
        u64::try_from(tokens).map_err(|_| invalid("block convolution token count overflow"))?;
    let history_width64 = u64::try_from(history_width)
        .map_err(|_| invalid("block convolution history width overflow"))?;
    // The CUDA kernel uses a signed token coordinate for its left-hand
    // history window. Keep every intermediate addition representable.
    if tokens64 > (i64::MAX as u64).saturating_sub(history_width64) {
        return Err(invalid("block convolution token coordinate exceeds i64"));
    }
    let activations = checked_output_product("block convolution activations", &[tokens, channels])?;
    let history = checked_output_product("block convolution history", &[channels, history_width])?;
    let weights = checked_output_product("block convolution weights", &[channels, kernel_width])?;
    Ok((activations, history, weights))
}
fn checked_causal_conv_output_elements(
    tokens: usize,
    channels: usize,
    kernel_width: usize,
) -> Result<u64, CudaError> {
    if kernel_width == 0 {
        return Err(invalid("causal convolution kernel width must be non-zero"));
    }
    let activations =
        checked_output_product("causal convolution activations", &[tokens, channels])?;
    let history =
        checked_output_product("causal convolution history", &[channels, kernel_width - 1])?;
    activations
        .checked_add(history)
        .ok_or_else(|| invalid("causal convolution output element count overflow"))
}

fn checked_gdn_gates_output_elements(tokens: usize, value_heads: usize) -> Result<u64, CudaError> {
    checked_output_product("GDN gates output", &[tokens, 2, value_heads])
}

fn checked_recurrent_commit_output_elements(
    tokens: usize,
    key_heads: usize,
    value_heads: usize,
    value_dim: usize,
    key_dim: usize,
) -> Result<u64, CudaError> {
    checked_output_product("recurrent query/key windows", &[tokens, key_heads, key_dim])?;
    let state_width = checked_output_product("recurrent state width", &[value_heads, value_dim])?;
    let activations =
        checked_output_product("recurrent activations", &[tokens, value_heads, value_dim])?;
    let state = state_width
        .checked_mul(
            u64::try_from(key_dim).map_err(|_| invalid("recurrent key dimension overflow"))?,
        )
        .ok_or_else(|| invalid("recurrent state element count overflow"))?;
    activations
        .checked_add(state)
        .ok_or_else(|| invalid("recurrent output element count overflow"))
}

fn checked_router_output_elements(
    batch_size: usize,
    tokens_per_batch: usize,
    experts: usize,
    top_k: usize,
) -> Result<u64, CudaError> {
    let rows = checked_output_product("router rows", &[batch_size, tokens_per_batch])?;
    checked_output_product("router logits", &[batch_size, tokens_per_batch, experts])?;
    let width = checked_output_product("router output width", &[2, top_k])?;
    rows.checked_mul(width)
        .ok_or_else(|| invalid("router output element count overflow"))
}

fn invalid(message: &str) -> CudaError {
    CudaError::InvalidLaunchConfiguration(message.to_owned())
}

fn p(value: &u64) -> *const c_void {
    value as *const u64 as *const c_void
}

fn rotary_grid(heads: usize, tokens: usize) -> Result<(c_uint, c_uint), CudaError> {
    let heads = u64::try_from(heads).map_err(|_| invalid("rotary head count overflow"))?;
    let tokens = u64::try_from(tokens).map_err(|_| invalid("rotary token count overflow"))?;
    let grid_x = grid_for(heads, 1, CUDA_GRID_X_MAX)?;
    // The kernel strides over tokens by gridDim.y, so saturating this axis is
    // intentional; unlike attention, it does not omit tokens above the limit.
    let grid_y = grid_for(tokens.min(CUDA_GRID_Y_MAX), 1, CUDA_GRID_Y_MAX)?;
    Ok((grid_x, grid_y))
}

fn attention_grid(heads: usize, query_tokens: usize) -> Result<(c_uint, c_uint), CudaError> {
    let heads = u64::try_from(heads).map_err(|_| invalid("attention head count overflow"))?;
    let query_tokens =
        u64::try_from(query_tokens).map_err(|_| invalid("attention query count overflow"))?;
    Ok((
        grid_for(heads, 1, CUDA_GRID_X_MAX)?,
        grid_for(query_tokens, 1, CUDA_GRID_Y_MAX)?,
    ))
}

fn grid_for(total: u64, block: u32, maximum: u64) -> Result<c_uint, CudaError> {
    let blocks = total.div_ceil(u64::from(block));
    if blocks > maximum {
        return Err(CudaError::InvalidLaunchConfiguration(format!(
            "grid dimension requires {blocks} blocks; CUDA axis maximum is {maximum}"
        )));
    }
    c_uint::try_from(blocks).map_err(|_| invalid("grid dimension exceeds CUDA limit"))
}

fn load_function(
    module: &ModuleInner,
    name: &[u8],
    label: &'static str,
) -> Result<CuFunctionRaw, CudaError> {
    let symbol = CStr::from_bytes_with_nul(name).map_err(|_| {
        CudaError::InvalidLaunchConfiguration("kernel name is not NUL-terminated".into())
    })?;
    let mut function = ptr::null_mut();
    let code =
        unsafe { crate::driver::cuModuleGetFunction(&mut function, module.raw, symbol.as_ptr()) };
    if code != CUDA_SUCCESS {
        return Err(CudaError::MissingKernel(label));
    }
    Ok(function)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clover_attention_windows_reject_u64_overflow() {
        assert_eq!(
            checked_clover_attention_windows(2, 3, 4, 1, 2).unwrap(),
            (24, 8, 2)
        );
        assert!(checked_clover_attention_windows(2, usize::MAX, 4, 1, 2).is_err());
        assert!(checked_clover_attention_windows(2, 1, 4, usize::MAX, 2).is_err());
        assert!(checked_clover_attention_windows(2, 1, 4, 1, usize::MAX).is_err());
    }

    #[test]
    fn clover_rowwise_output_windows_reject_u64_overflow() {
        assert_eq!(checked_rowwise_output_elements(3, 5).unwrap(), 15);
        assert!(matches!(
            checked_rowwise_output_elements(usize::MAX, 2),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
        assert!(matches!(
            checked_rowwise_output_elements(2, usize::MAX),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
    }

    #[test]
    fn partial_rotary_windows_reject_u64_overflow() {
        assert_eq!(checked_partial_rotary_windows(2, 3, 4, 2).unwrap(), (24, 4));
        assert!(matches!(
            checked_partial_rotary_windows(u64::MAX as usize, 2, 2, 2),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
        assert!(matches!(
            checked_partial_rotary_windows(2, u64::MAX as usize, 2, 2),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
        assert!(matches!(
            checked_partial_rotary_windows(2, 2, u64::MAX as usize, 2),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
    }

    #[test]
    fn clover_block_conv_windows_reject_index_overflow() {
        assert_eq!(checked_block_conv_windows(3, 5, 3).unwrap(), (15, 10, 15));
        assert!(checked_block_conv_windows(1, usize::MAX, 2).is_err());
        assert!(checked_block_conv_windows(1, 1, usize::MAX).is_err());
        #[cfg(target_pointer_width = "64")]
        assert!(checked_block_conv_windows(i64::MAX as usize, 1, 2).is_err());
    }

    #[test]
    fn clover_output_windows_reject_u64_overflow() {
        for result in [
            checked_causal_conv_output_elements(usize::MAX, 1, 2),
            checked_gdn_gates_output_elements(1, usize::MAX / 2 + 1),
            checked_recurrent_commit_output_elements(usize::MAX, 1, 1, 1, 1),
            checked_router_output_elements(usize::MAX, 2, 1, 1),
        ] {
            assert!(matches!(
                result,
                Err(CudaError::InvalidLaunchConfiguration(_))
            ));
        }

        #[cfg(target_pointer_width = "64")]
        assert!(
            checked_recurrent_commit_output_elements(u64::MAX as usize / 2, 1, 1, 1, 1024).is_err()
        );

        #[cfg(target_pointer_width = "64")]
        assert!(checked_router_output_elements(u64::MAX as usize / 2, 1, 1024, 1).is_err());

        assert_eq!(checked_causal_conv_output_elements(2, 3, 2).unwrap(), 9);
        assert_eq!(checked_gdn_gates_output_elements(2, 3).unwrap(), 12);
        assert_eq!(
            checked_recurrent_commit_output_elements(2, 1, 1, 2, 3).unwrap(),
            10
        );
        assert_eq!(checked_router_output_elements(2, 3, 4, 2).unwrap(), 24);
    }

    #[test]
    fn embedded_ptx_targets_blackwell_sm_120() {
        for ptx in [
            EMBEDDED_PTX,
            EMBEDDED_PTX_BF16,
            EMBEDDED_PTX_M10,
            EMBEDDED_PTX_CLOVER,
        ] {
            assert!(
                ptx.contains(".target sm_120"),
                "embedded PTX must target the RTX 5090 compute capability 12.0"
            );
        }
        for symbol in [ADD_KERNEL, MATMUL_KERNEL, SOFTMAX_KERNEL, RMS_NORM_KERNEL] {
            assert!(
                EMBEDDED_PTX.contains(std::str::from_utf8(symbol).unwrap().trim_end_matches('\0'))
            );
        }
        for symbol in [
            ADD_KERNEL_BF16,
            MATMUL_KERNEL_BF16,
            SOFTMAX_KERNEL_BF16,
            RMS_NORM_KERNEL_BF16,
        ] {
            assert!(EMBEDDED_PTX_BF16
                .contains(std::str::from_utf8(symbol).unwrap().trim_end_matches('\0')));
        }
        for symbol in [
            LINEAR_F32,
            ROTARY_F32,
            ATTENTION_F32,
            SOFT_CAP_F32,
            LINEAR_BF16,
            ROTARY_BF16,
            ATTENTION_BF16,
            SOFT_CAP_BF16,
        ] {
            assert!(EMBEDDED_PTX_M10
                .contains(std::str::from_utf8(symbol).unwrap().trim_end_matches('\0')));
        }
        for symbol in [
            GDN_GATES_F32,
            CAUSAL_CONV_SILU_F32,
            BLOCK_CONV_SILU_F32,
            RECURRENT_COMMIT_F32,
            BLOCK_PREVIEW_F32,
            RMS_NORM_SILU_GATE_F32,
            RMS_NORM_SILU_GATE_BF16,
            SILU_MUL_UP_F32,
            SILU_MUL_UP_BF16,
            ROUTER_TOP_K_CLOVER_F32,
            ROTARY_EMBED_PARTIAL_F32,
            ROTARY_EMBED_PARTIAL_BF16,
            ATTENTION_FP32_SCORES_F32,
            ATTENTION_FP32_SCORES_BF16,
            RMS_NORM_ZERO_CENTERED_F32,
            RMS_NORM_ZERO_CENTERED_BF16,
            ATTENTION_OUTPUT_GATE_F32,
            ATTENTION_OUTPUT_GATE_BF16,
            SIGMOID_F32,
            SIGMOID_BF16,
            MUL_F32,
            MUL_BF16,
        ] {
            assert!(EMBEDDED_PTX_CLOVER
                .contains(std::str::from_utf8(symbol).unwrap().trim_end_matches('\0')));
        }
    }

    #[test]
    fn clover_kernels_are_never_substituted_by_the_frozen_m10_kernels() {
        // The M10 module is frozen: it must not grow Clover entry points, and
        // the Clover module must own the dedicated partial-rotary and
        // FP32-score attention kernels.
        for foreign in [
            "claymore_gdn_gates_f32",
            "claymore_rotary_embed_partial_f32",
            "claymore_attention_fp32_scores_f32",
            "claymore_router_top_k_clover_f32",
        ] {
            assert!(
                !EMBEDDED_PTX_M10.contains(foreign),
                "frozen M10 PTX must not contain {foreign}"
            );
        }
        assert!(EMBEDDED_PTX_CLOVER.contains("claymore_rotary_embed_partial_f32"));
        assert!(EMBEDDED_PTX_CLOVER.contains("claymore_attention_fp32_scores_bf16"));
        // The M10 kernels stay byte-frozen as shipped in main.
        assert!(EMBEDDED_PTX_M10.contains("claymore_rotary_embed_f32"));
        assert!(EMBEDDED_PTX_M10.contains("claymore_attention_bf16"));
    }

    #[test]
    fn bf16_ptx_declares_round_to_nearest_even_and_fp32_accumulation() {
        // Guards against accidentally regenerating with a different rounding
        // mode or with native BF16 accumulation.
        assert!(EMBEDDED_PTX_BF16.contains("cvt.rn.bf16.f32"));
        assert!(EMBEDDED_PTX_BF16.contains("fma.rn.f32"));
        assert!(!EMBEDDED_PTX_BF16.contains(".target sm_90"));
    }

    #[test]
    fn attention_scale_matches_cpu_contract() {
        assert!(validate_attention_scale(1.0).is_ok());
        assert!(validate_attention_scale(-0.5).is_ok());
        for scale in [0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                validate_attention_scale(scale),
                Err(CudaError::InvalidLaunchConfiguration(_))
            ));
        }
    }

    #[test]
    fn block_preview_scale_matches_cpu_contract() {
        assert!(validate_positive_scale(1.0).is_ok());
        for scale in [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                validate_positive_scale(scale),
                Err(CudaError::InvalidLaunchConfiguration(_))
            ));
        }
    }

    #[test]
    fn rotary_grid_checks_x_limit_and_preserves_y_stride() {
        assert_eq!(rotary_grid(1, 1).unwrap(), (1, 1));
        assert_eq!(
            rotary_grid(1, usize::try_from(CUDA_GRID_Y_MAX).unwrap()).unwrap(),
            (1, 65_535)
        );
        assert_eq!(
            rotary_grid(1, usize::try_from(CUDA_GRID_Y_MAX + 1).unwrap()).unwrap(),
            (1, 65_535)
        );
        let too_many_heads = usize::try_from(CUDA_GRID_X_MAX + 1).unwrap();
        assert!(matches!(
            rotary_grid(too_many_heads, 1),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
    }

    #[test]
    fn attention_grid_rejects_either_axis_beyond_cuda_limits() {
        assert_eq!(attention_grid(1, 1).unwrap(), (1, 1));
        let too_many_heads = usize::try_from(CUDA_GRID_X_MAX + 1).unwrap();
        assert!(matches!(
            attention_grid(too_many_heads, 1),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
        let too_many_queries = usize::try_from(CUDA_GRID_Y_MAX + 1).unwrap();
        assert!(matches!(
            attention_grid(1, too_many_queries),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
    }

    #[test]
    fn generic_scalar_parameters_match_tensor_contracts() {
        assert!(validate_nonnegative_finite(0.0, "epsilon").is_ok());
        assert!(validate_nonnegative_finite(1e-5, "epsilon").is_ok());
        for value in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_nonnegative_finite(value, "epsilon").is_err());
        }

        assert!(validate_positive_finite(1.0, "soft cap").is_ok());
        for value in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_positive_finite(value, "soft cap").is_err());
        }

        assert!(validate_finite(-1.0, "embedding scale").is_ok());
        assert!(validate_finite(0.0, "embedding scale").is_ok());
        assert!(validate_finite(f32::NAN, "embedding scale").is_err());
        assert!(validate_finite(f32::INFINITY, "embedding scale").is_err());
    }

    #[test]
    fn row_per_block_launch_grids_reject_cuda_axis_overflow() {
        let too_many = usize::try_from(CUDA_GRID_X_MAX)
            .expect("CUDA grid limit fits usize")
            .saturating_add(1);
        assert!(grid_for(too_many as u64, 1, CUDA_GRID_X_MAX).is_err());
        assert!(grid_for(too_many as u64, 1, CUDA_GRID_Y_MAX).is_err());
        assert_eq!(grid_for(1, 1, CUDA_GRID_X_MAX).unwrap(), 1);
    }

    #[test]
    fn grid_rounding_and_axis_limits_are_explicit() {
        assert_eq!(grid_for(1, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX).unwrap(), 1);
        assert_eq!(
            grid_for(257, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX).unwrap(),
            2
        );
        assert_eq!(
            grid_for(4096, ELEMENTWISE_BLOCK, CUDA_GRID_X_MAX).unwrap(),
            16
        );
        assert_eq!(
            grid_for(65_535 * 16, MATMUL_TILE, CUDA_GRID_Y_MAX).unwrap(),
            65_535
        );
        assert!(matches!(
            grid_for(65_536 * 16, MATMUL_TILE, CUDA_GRID_Y_MAX),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
        assert!(matches!(
            grid_for(CUDA_GRID_X_MAX + 1, 1, CUDA_GRID_X_MAX),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
        assert!(matches!(
            grid_for(u64::MAX, 1, CUDA_GRID_X_MAX),
            Err(CudaError::InvalidLaunchConfiguration(_))
        ));
    }
}
