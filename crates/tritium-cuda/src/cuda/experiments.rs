//! Independent opt-ins for the packed 2B4T graph. No change to canonical KV.
use super::*;

pub(super) const AFFINE: bool = matches!(env!("TRITIUM_AFFINE").as_bytes(), b"1");
pub(super) const TRIO: bool = matches!(env!("TRITIUM_TRIO").as_bytes(), b"1");

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Experiments {
    pub(super) fuse: bool,
    pub(super) keys: bool,
    pub(super) head: bool,
}

impl Experiments {
    pub(super) fn bits(self) -> u8 {
        u8::from(self.fuse) | (u8::from(self.keys) << 1) | (u8::from(self.head) << 2)
    }
    pub(super) fn read() -> Result<Self, BackendError> {
        let mut result = Self::default();
        let Ok(options) = std::env::var("TRITIUM_DECODE_EXPERIMENTS") else {
            return Ok(result);
        };
        for name in options.split(',') {
            match name {
                "fuse" => result.fuse = true,
                "keys" => result.keys = true,
                "head4" => result.head = true,
                _ => {
                    return Err(BackendError::InvalidInput(format!(
                        "unknown decode experiment {name:?}"
                    )));
                }
            }
        }
        if !TRIO
            || (result.fuse && std::env::var("TRITIUM_FUSE_QKV").as_deref() == Ok("1"))
            || (result.head && std::env::var_os("TRITIUM_FULL_HEAD").is_some())
        {
            return Err(BackendError::InvalidInput("decode experiments require the current image and compatible projection/head options".into()));
        }
        eprintln!("Rust decode experiments {result:?}");
        Ok(result)
    }
}

pub(super) struct ExtraKernels {
    pub(super) refresh: sys::CUfunction,
    pub(super) rope: sys::CUfunction,
    pub(super) attention: sys::CUfunction,
    pub(super) projection: sys::CUfunction,
    pub(super) bounds: sys::CUfunction,
}

// Keep the previous scale ABI for older pinned images. New metadata is
// two raw FP16 endpoints in one 32-bit slot. Nonfinite groups
// force an exhaustive FP16 read by making their radius nonfinite.
pub(super) fn pack_head4(table: &[u16]) -> (Vec<i8>, Vec<f32>) {
    let mut bytes = vec![0i8; table.len() / 2];
    let mut scales = Vec::with_capacity(table.len() / 64);
    for (group, dst) in table
        .as_chunks::<64>()
        .0
        .iter()
        .zip(bytes.as_chunks_mut::<32>().0)
    {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in group {
            let x = half::f16::from_bits(v).to_f32();
            if !x.is_finite() {
                lo = f32::NEG_INFINITY;
                hi = f32::INFINITY;
                break;
            }
            lo = lo.min(x);
            hi = hi.max(x);
        }
        let step = if AFFINE {
            let bits = |v| u32::from(half::f16::from_f32(v).to_bits());
            scales.push(f32::from_bits(bits(lo) | (bits(hi) << 16)));
            (hi - lo) / 15.
        } else {
            let scale = hi.max(-lo) / 7.;
            scales.push(scale);
            scale
        };
        if step > 0. && step.is_finite() {
            let code = |i: usize| {
                let x = half::f16::from_bits(group[i]).to_f32();
                if AFFINE {
                    ((x - lo) / step).round().clamp(0., 15.) as u8
                } else {
                    ((x / step).round() as i32 + 7) as u8
                }
            };
            for (lane, b) in dst.iter_mut().enumerate() {
                *b = (code(lane) | (code(lane + 32) << 4)) as i8;
            }
        }
    }
    // One word per lane for four neighboring groups. No row crosses
    // the 128-byte tile boundary, including all-zero groups.
    if matches!(env!("TRITIUM_VECTOR_HEAD").as_bytes(), b"1") {
        for tile in bytes.as_chunks_mut::<128>().0 {
            let original = *tile;
            for (i, byte) in tile.iter_mut().enumerate() {
                *byte = original[(i % 4) * 32 + i / 4];
            }
        }
    }
    (bytes, scales)
}

impl CudaDecodeModel {
    pub(super) fn extra(&self) -> &ExtraKernels {
        self.raw()
            .extra
            .as_ref()
            .expect("validated decode experiment image")
    }

    // Eager, prefill and tree paths append to canonical storage. Only
    // transpose missing rows, once before the next graph or chain.
    pub(super) fn refresh_tiled_prefix(&mut self) -> Result<(), BackendError> {
        if self.tiled_keys.is_empty() || self.mirrored >= self.cache_len {
            return Ok(());
        }
        let start = self.mirrored as u32;
        let end = self.cache_len as u32;
        let stream = &self.cap_stream;
        for (src, dst) in self.kv_k.iter().zip(&self.tiled_keys) {
            let k = dptr(src, stream);
            let mirror = dptr(dst, stream);
            raw_launch(
                self.extra().refresh,
                (((end - start) * 640).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream.cu_stream(),
                &mut [pp(&k), pp(&mirror), pp(&start), pp(&end)],
            )?;
        }
        self.mirrored = self.cache_len;
        Ok(())
    }

    pub(super) fn cooperative_projection(
        &self,
        p: &GraphPtrs,
        gain: sys::CUdeviceptr,
        lin: &LinPtrs,
        out: sys::CUdeviceptr,
    ) -> Result<(), BackendError> {
        let rows = lin.n as u32;
        let mut args = [
            pp(&p.d_x),
            pp(&gain),
            pp(&self.rms_eps),
            pp(&lin.w),
            pp(&lin.sc),
            pp(&out),
            pp(&p.d_qact),
            pp(&p.d_act_scale),
            pp(&rows),
        ];
        // SAFETY: only the pinned target image supplies this signature.
        // One grid barrier, reached by every lane. The driver checks
        // co-residency and must reject unsupported launches. Never use
        // an ordinary launch for this kernel.
        #[allow(unsafe_code)]
        unsafe {
            result::launch_cooperative_kernel(
                self.extra().projection,
                (120, 1, 1),
                (256, 1, 1),
                0,
                self.cap_stream.cu_stream(),
                &mut args,
            )
        }
        .map_err(|e| driver_err("cooperative packed projection", &e))
    }
}
