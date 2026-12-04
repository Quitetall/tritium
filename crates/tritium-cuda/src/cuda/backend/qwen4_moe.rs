//! Qwen4 mixture-of-experts device kernels: routing, the grouped expert GEMVs'
//! glue, and the layer combine (`kernels/qwen4_moe.cu`, plus
//! `salt_v2_stream_f32_experts` in `kernels/salt_v2.cu`).
//!
//! A Qwen4 MoE layer at decode is five launches with no host round trip:
//! `q4_router_topk` turns the router logits into 8 expert ids and weights on the
//! device; `salt_v2_stream_f32_experts` runs the 8 selected experts' gate_up rows
//! (8 x 1024 outputs) out of the layer's stacked gate_up tensor; `q4_expert_swiglu`
//! forms silu(gate) * up per slot; `salt_v2_stream_f32_experts` again runs the 8
//! down projections (8 x 2048 outputs, each slot reading its own input row); and
//! `q4_moe_combine` forms sum_k w_k * y_k + sigmoid(shared_gate) * shared.
//!
//! The executor wiring lives with the Qwen4 executor; this module owns the launch
//! wrappers and `#[doc(hidden)]` entry points that gate each kernel on synthetic
//! inputs.

use super::salt_v2_runtime::{
    SALT_STREAM_DESCRIPTOR_WORDS, SaltExpertLaunch, launch_salt_v2_stream_experts_on,
    salt_stream_descriptor,
};
use super::*;

/// Router warps per block (`kRouterWarpsPerBlock` in `qwen4_moe.cu`).
const ROUTER_WARPS_PER_BLOCK: u32 = 4;
/// Largest expert count the router holds in registers (`kRouterMaxExperts`).
pub(super) const ROUTER_MAX_EXPERTS: usize = 512;
/// Largest top-k the router serves: one rank per lane (`kRouterMaxTopK`).
pub(super) const ROUTER_MAX_TOP_K: usize = 32;
/// Threads per block of the element-wise SwiGLU and combine kernels.
const ELEMENTWISE_THREADS: u32 = 256;

fn invalid(message: &str) -> BackendError {
    BackendError::InvalidInput(message.into())
}

fn to_u32(value: usize, name: &str) -> Result<u32, BackendError> {
    u32::try_from(value)
        .map_err(|_| BackendError::InvalidInput(format!("{name} exceeds the u32 kernel ABI")))
}

/// The resolved Qwen4 MoE kernels.
pub(super) struct Qwen4MoeKernels {
    pub(super) router_topk: CudaFunction,
    pub(super) expert_swiglu: CudaFunction,
    pub(super) combine: CudaFunction,
}

impl Qwen4MoeKernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, BackendError> {
        let resolve = |name: &str| {
            module
                .load_function(name)
                .map_err(|error| driver_err("resolve Qwen4 MoE kernel", &error))
        };
        Ok(Self {
            router_topk: resolve("q4_router_topk")?,
            expert_swiglu: resolve("q4_expert_swiglu")?,
            combine: resolve("q4_moe_combine")?,
        })
    }
}

/// Route `m` token rows: `logits` `[m, expert_count]` -> `expert_ids` and
/// `weights`, both `[m, top_k]` in rank order. One warp per row.
///
/// # Errors
/// Rejects an expert count or top-k past the kernel's limits or buffers too small
/// for the shape, or returns a driver failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_q4_router_topk_on(
    stream: &CudaStream,
    function: &CudaFunction,
    logits: &CudaSlice<f32>,
    expert_ids: &mut CudaSlice<u32>,
    weights: &mut CudaSlice<f32>,
    m: usize,
    expert_count: usize,
    top_k: usize,
) -> Result<(), BackendError> {
    if expert_count == 0 || expert_count > ROUTER_MAX_EXPERTS {
        return Err(invalid("router expert count must be in 1..=512"));
    }
    if top_k == 0 || top_k > ROUTER_MAX_TOP_K || top_k > expert_count {
        return Err(invalid("router top-k must be in 1..=min(32, experts)"));
    }
    let selected = m
        .checked_mul(top_k)
        .ok_or_else(|| invalid("router outputs overflow"))?;
    if logits.len() < m * expert_count || expert_ids.len() < selected || weights.len() < selected {
        return Err(invalid("router buffers are too small for the shape"));
    }
    if m == 0 {
        return Ok(());
    }
    let rows = to_u32(m, "router rows")?;
    let cfg = LaunchConfig {
        grid_dim: (rows.div_ceil(ROUTER_WARPS_PER_BLOCK), 1, 1),
        block_dim: (ROUTER_WARPS_PER_BLOCK * 32, 1, 1),
        shared_mem_bytes: 0,
    };
    let expert_count = to_u32(expert_count, "router experts")?;
    let top_k = to_u32(top_k, "router top-k")?;
    let mut launch = stream.launch_builder(function);
    launch
        .arg(logits)
        .arg(expert_ids)
        .arg(weights)
        .arg(&rows)
        .arg(&expert_count)
        .arg(&top_k);
    // SAFETY: buffers checked against `[m, expert_count]` in and `[m, top_k]` out;
    // the kernel's register file holds up to 512 experts and 32 ranks, checked above.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch Qwen4 router top-k", &error))
    }
}

/// silu(gate) * up per slot: `gate_up` `[slots, 2 * intermediate]` ->
/// `output` `[slots, intermediate]`.
///
/// # Errors
/// Rejects buffers too small for the shape, or returns a driver failure.
pub(super) fn launch_q4_expert_swiglu_on(
    stream: &CudaStream,
    function: &CudaFunction,
    gate_up: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
    slots: usize,
    intermediate: usize,
) -> Result<(), BackendError> {
    let outputs = slots
        .checked_mul(intermediate)
        .ok_or_else(|| invalid("SwiGLU outputs overflow"))?;
    if gate_up.len() < outputs * 2 || output.len() < outputs {
        return Err(invalid("SwiGLU buffers are too small for the shape"));
    }
    if outputs == 0 {
        return Ok(());
    }
    let total = to_u32(outputs, "SwiGLU outputs")?;
    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(ELEMENTWISE_THREADS), 1, 1),
        block_dim: (ELEMENTWISE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let slots = to_u32(slots, "SwiGLU slots")?;
    let intermediate = to_u32(intermediate, "SwiGLU width")?;
    let mut launch = stream.launch_builder(function);
    launch
        .arg(gate_up)
        .arg(output)
        .arg(&slots)
        .arg(&intermediate);
    // SAFETY: buffers checked against the shape above; one write per output.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch Qwen4 expert SwiGLU", &error))
    }
}

/// The MoE layer output for `m` tokens:
/// `out[t] = sum_r weights[t, r] * expert_out[t * top_k + r] + sigmoid(shared_gate[t]) * shared_out[t]`.
///
/// # Errors
/// Rejects buffers too small for the shape, or returns a driver failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_q4_moe_combine_on(
    stream: &CudaStream,
    function: &CudaFunction,
    expert_out: &CudaSlice<f32>,
    weights: &CudaSlice<f32>,
    shared_gate: &CudaSlice<f32>,
    shared_out: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
    m: usize,
    top_k: usize,
    hidden: usize,
) -> Result<(), BackendError> {
    let outputs = m
        .checked_mul(hidden)
        .ok_or_else(|| invalid("combine outputs overflow"))?;
    let expert_values = outputs
        .checked_mul(top_k)
        .ok_or_else(|| invalid("combine inputs overflow"))?;
    if expert_out.len() < expert_values
        || weights.len() < m * top_k
        || shared_gate.len() < m
        || shared_out.len() < outputs
        || output.len() < outputs
    {
        return Err(invalid("combine buffers are too small for the shape"));
    }
    if outputs == 0 {
        return Ok(());
    }
    let rows = to_u32(m, "combine rows")?;
    let columns = to_u32(hidden, "combine width")?;
    let cfg = LaunchConfig {
        grid_dim: (columns.div_ceil(ELEMENTWISE_THREADS), rows, 1),
        block_dim: (ELEMENTWISE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let top_k = to_u32(top_k, "combine top-k")?;
    let mut launch = stream.launch_builder(function);
    launch
        .arg(expert_out)
        .arg(weights)
        .arg(shared_gate)
        .arg(shared_out)
        .arg(output)
        .arg(&rows)
        .arg(&top_k)
        .arg(&columns);
    // SAFETY: buffers checked against the shape above; one write per output.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch Qwen4 MoE combine", &error))
    }
}

impl CudaBackend {
    fn qwen4_upload<T: cudarc::driver::DeviceRepr>(
        &self,
        host: &[T],
        what: &str,
    ) -> Result<CudaSlice<T>, BackendError> {
        self.stream
            .clone_htod(host)
            .map_err(|error| driver_err(what, &error))
    }

    fn qwen4_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, BackendError> {
        self.stream.alloc_zeros::<T>(len.max(1)).map_err(|error| {
            alloc_or_backend(
                "allocate Qwen4 MoE test buffer",
                &error,
                len * core::mem::size_of::<T>(),
            )
        })
    }

    fn qwen4_download<T: cudarc::driver::DeviceRepr + Default + Clone>(
        &self,
        device: &CudaSlice<T>,
        len: usize,
    ) -> Result<Vec<T>, BackendError> {
        let mut host = vec![T::default(); device.len()];
        self.stream
            .memcpy_dtoh(device, &mut host)
            .map_err(|error| driver_err("read Qwen4 MoE test output", &error))?;
        host.truncate(len);
        Ok(host)
    }

    /// Run `q4_router_topk` on `logits` (`[m, expert_count]`, `m` inferred) and
    /// return `(expert_ids, weights)`, each `[m, top_k]` in rank order.
    ///
    /// # Errors
    /// Rejects a malformed shape, or returns a driver failure.
    #[doc(hidden)]
    pub fn qwen4_router_topk(
        &self,
        logits: &[f32],
        expert_count: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        if expert_count == 0 || logits.is_empty() || !logits.len().is_multiple_of(expert_count) {
            return Err(invalid("router logits are not whole rows"));
        }
        let m = logits.len() / expert_count;
        let kernels = Qwen4MoeKernels::load(&self.qwen4_moe_module)?;
        let logits = self.qwen4_upload(logits, "upload router test logits")?;
        let mut ids = self.qwen4_zeros::<u32>(m * top_k)?;
        let mut weights = self.qwen4_zeros::<f32>(m * top_k)?;
        launch_q4_router_topk_on(
            &self.stream,
            &kernels.router_topk,
            &logits,
            &mut ids,
            &mut weights,
            m,
            expert_count,
            top_k,
        )?;
        Ok((
            self.qwen4_download(&ids, m * top_k)?,
            self.qwen4_download(&weights, m * top_k)?,
        ))
    }

    /// Run the grouped expert GEMV `salt_v2_stream_f32_experts` over the stacked
    /// `tensor` (experts of `rows_per_expert` rows) for the selected `expert_ids`,
    /// and return the `[expert_ids.len(), rows_per_expert]` output. Slot `s` reads
    /// `activation[(s / slot_group) * activation_stride ..][..columns]`.
    ///
    /// # Errors
    /// Rejects a tensor from another context, a shape the kernel cannot serve or an
    /// activation too short, or returns a driver failure.
    #[doc(hidden)]
    pub fn qwen4_experts_stream(
        &self,
        tensor: &SaltV2ResidentTensor,
        rows_per_expert: usize,
        expert_ids: &[u32],
        slot_group: usize,
        activation_stride: usize,
        activation: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        self.validate_salt_v2_resident_context(tensor)?;
        let layout = SaltExpertLaunch::new(
            tensor,
            rows_per_expert,
            expert_ids.len(),
            slot_group,
            activation_stride,
        )?;
        if activation.len() < layout.activation_len() {
            return Err(invalid("expert activation is too short for its slots"));
        }
        let input = self.qwen4_upload(activation, "upload expert test activation")?;
        let ids = self.qwen4_upload(expert_ids, "upload expert test ids")?;
        let mut output = self.qwen4_zeros::<f32>(layout.outputs())?;
        let words: [u64; SALT_STREAM_DESCRIPTOR_WORDS] =
            salt_stream_descriptor(tensor, &self.stream, 0, 0)?;
        let descriptor = self.qwen4_upload(&words, "upload expert test descriptor")?;
        launch_salt_v2_stream_experts_on(
            &self.stream,
            &self.func_salt_v2_stream_experts,
            &descriptor,
            &ids,
            layout,
            &input,
            &mut output,
        )?;
        self.qwen4_download(&output, layout.outputs())
    }

    /// Run `q4_expert_swiglu` on `gate_up` (`[slots, 2 * intermediate]`).
    ///
    /// # Errors
    /// Rejects a malformed shape, or returns a driver failure.
    #[doc(hidden)]
    pub fn qwen4_expert_swiglu(
        &self,
        gate_up: &[f32],
        intermediate: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if intermediate == 0 || !gate_up.len().is_multiple_of(2 * intermediate) {
            return Err(invalid("SwiGLU input is not whole slots"));
        }
        let slots = gate_up.len() / (2 * intermediate);
        let kernels = Qwen4MoeKernels::load(&self.qwen4_moe_module)?;
        let input = self.qwen4_upload(gate_up, "upload SwiGLU test input")?;
        let mut output = self.qwen4_zeros::<f32>(slots * intermediate)?;
        launch_q4_expert_swiglu_on(
            &self.stream,
            &kernels.expert_swiglu,
            &input,
            &mut output,
            slots,
            intermediate,
        )?;
        self.qwen4_download(&output, slots * intermediate)
    }

    /// Run `q4_moe_combine` for `shared_gate.len()` tokens of width `hidden`.
    ///
    /// # Errors
    /// Rejects a malformed shape, or returns a driver failure.
    #[doc(hidden)]
    pub fn qwen4_moe_combine(
        &self,
        expert_out: &[f32],
        weights: &[f32],
        shared_gate: &[f32],
        shared_out: &[f32],
        top_k: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let m = shared_gate.len();
        if expert_out.len() != m * top_k * hidden
            || weights.len() != m * top_k
            || shared_out.len() != m * hidden
        {
            return Err(invalid("combine inputs disagree on the shape"));
        }
        let kernels = Qwen4MoeKernels::load(&self.qwen4_moe_module)?;
        let expert_out = self.qwen4_upload(expert_out, "upload combine test experts")?;
        let weights = self.qwen4_upload(weights, "upload combine test weights")?;
        let shared_gate = self.qwen4_upload(shared_gate, "upload combine test gate")?;
        let shared_out = self.qwen4_upload(shared_out, "upload combine test shared")?;
        let mut output = self.qwen4_zeros::<f32>(m * hidden)?;
        launch_q4_moe_combine_on(
            &self.stream,
            &kernels.combine,
            &expert_out,
            &weights,
            &shared_gate,
            &shared_out,
            &mut output,
            m,
            top_k,
            hidden,
        )?;
        self.qwen4_download(&output, m * hidden)
    }
}
