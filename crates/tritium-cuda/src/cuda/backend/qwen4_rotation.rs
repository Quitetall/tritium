//! Online input rotations of the Qwen4 resident executor (the checkpoint's
//! `hadamard-rotation` extension).
//!
//! A rotated linear stores `Q(W R^T)` and must be fed `R x`, with
//! `R = H_block D`: `D` a fixed +/-1 diagonal over the input width, `H_block`
//! the normalized Sylvester-Walsh-Hadamard transform of every `block`-wide
//! slice. The executor computes `R x` with `q35_signed_fwht_rows` (the Bonsai
//! basis kernel, bit-identical to `tritium_core::fwht_normalized` after the
//! signs) into a scratch buffer just before the rotated GEMVs; the un-rotated
//! input stays where it was for everything else that reads it (the router, the
//! DeltaNet `b`/`a` GEMV, Q8_0 linears). Decode rotates one row, the batched
//! prefill `m` rows (`m * slots` for the expert down projection) in one launch
//! of the same per-row arithmetic, so the two stay bit-identical.

use super::*;

/// Largest rotation block: the kernel holds one block in shared memory
/// (`block * 4` bytes, within the default 48 KiB).
pub const QWEN4_ROTATION_MAX_BLOCK: usize = 8192;

/// One online input rotation `R = H_block D`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ResidentRotation {
    block: usize,
    signs: Vec<f32>,
}

impl Qwen4ResidentRotation {
    /// `R = H_block D` over `signs.len()` columns.
    ///
    /// # Errors
    /// `block` is not a power of two in `1..=`[`QWEN4_ROTATION_MAX_BLOCK`]
    /// dividing the width, or a sign is not +/-1.
    pub fn new(block: usize, signs: Vec<f32>) -> Result<Self, BackendError> {
        if !block.is_power_of_two()
            || block > QWEN4_ROTATION_MAX_BLOCK
            || signs.is_empty()
            || !signs.len().is_multiple_of(block)
        {
            return Err(BackendError::InvalidInput(format!(
                "a rotation block of {block} over {} columns is not a power of two \
                 (at most {QWEN4_ROTATION_MAX_BLOCK}) dividing the width",
                signs.len()
            )));
        }
        if signs.iter().any(|&sign| sign != 1.0 && sign != -1.0) {
            return Err(BackendError::InvalidInput(
                "rotation signs must be +1 or -1".into(),
            ));
        }
        Ok(Self { block, signs })
    }

    /// Input width.
    #[must_use]
    pub fn width(&self) -> usize {
        self.signs.len()
    }

    /// Walsh-Hadamard block.
    #[must_use]
    pub const fn block(&self) -> usize {
        self.block
    }

    /// The diagonal of `D`.
    #[must_use]
    pub fn signs(&self) -> &[f32] {
        &self.signs
    }

    /// The butterfly's final multiplier, `1 / sqrt(block)` as the host computes it.
    pub(super) fn scale(&self) -> f32 {
        let mut unit = vec![0.0f32; self.block];
        unit[0] = 1.0;
        tritium_core::fwht_normalized(&mut unit);
        unit[0]
    }
}

/// The online rotations of one decoder layer's input sites; `None` = not rotated.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Qwen4ResidentLayerRotation {
    /// The mixer's input projections (DeltaNet `qkv`, `z`; attention `q`, `k`,
    /// `v`), width `H`.
    pub mixer_in: Option<Qwen4ResidentRotation>,
    /// The mixer's output projection (DeltaNet `out`, width `value_width`;
    /// attention `o`, width `query_width`).
    pub mixer_out: Option<Qwen4ResidentRotation>,
    /// The stacked expert gate|up projection (routed experts, and the shared
    /// expert when it is in the stack), width `H`.
    pub experts_in: Option<Qwen4ResidentRotation>,
    /// The stacked expert down projection, width `I`.
    pub experts_down: Option<Qwen4ResidentRotation>,
}

impl Qwen4ResidentLayerRotation {
    /// Whether no site of the layer is rotated.
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.mixer_in.is_none()
            && self.mixer_out.is_none()
            && self.experts_in.is_none()
            && self.experts_down.is_none()
    }
}

/// A rotation uploaded for the plan: its signs' device address and launch shape.
#[derive(Clone, Copy, Debug)]
pub(super) struct DeviceRotation {
    pub(super) signs: sys::CUdeviceptr,
    pub(super) width: usize,
    pub(super) block: usize,
    pub(super) scale: f32,
}

impl DeviceRotation {
    /// `(grid x, threads, shared bytes)` of one `q35_signed_fwht_rows` launch.
    pub(super) fn launch_shape(&self) -> Result<(u32, u32, u32), BackendError> {
        let slices = u32::try_from(self.width / self.block)
            .map_err(|_| BackendError::InvalidInput("rotation width overflows".into()))?;
        let threads = u32::try_from((self.block / 2).clamp(1, 512))
            .map_err(|_| BackendError::InvalidInput("rotation block overflows".into()))?;
        let shared = u32::try_from(self.block * 4)
            .map_err(|_| BackendError::InvalidInput("rotation block overflows".into()))?;
        Ok((slices, threads, shared))
    }
}

/// Device scratch the rotated GEMVs read: `R x` of the mixer input (also the MoE
/// input, later in the layer), of the mixer's output-projection input and of the
/// expert activations. `rows` rows each (1 for decode, the prefill chunk for the
/// batched prefill).
pub(super) struct RotationScratch {
    pub(super) input: CudaSlice<f32>,
    pub(super) mixer_out: CudaSlice<f32>,
    pub(super) expert_act: CudaSlice<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_geometry_is_checked() {
        assert!(Qwen4ResidentRotation::new(128, vec![1.0; 512]).is_ok());
        assert!(Qwen4ResidentRotation::new(1, vec![-1.0; 3]).is_ok());
        assert!(Qwen4ResidentRotation::new(96, vec![1.0; 384]).is_err());
        assert!(Qwen4ResidentRotation::new(256, vec![1.0; 384]).is_err());
        assert!(Qwen4ResidentRotation::new(16384, vec![1.0; 16384]).is_err());
        assert!(Qwen4ResidentRotation::new(0, vec![1.0; 4]).is_err());
        assert!(Qwen4ResidentRotation::new(2, vec![1.0, 0.5]).is_err());
        assert!(Qwen4ResidentRotation::new(4, Vec::new()).is_err());
    }

    #[test]
    fn scale_is_the_host_normalization() {
        for (block, expected) in [
            (1, 1.0f32),
            (4, 0.5),
            (128, 0.088_388_35),
            (4096, 0.015_625),
        ] {
            let rotation = Qwen4ResidentRotation::new(block, vec![1.0; block]).unwrap();
            assert!((rotation.scale() - expected).abs() <= 1e-7, "{block}");
        }
    }
}
