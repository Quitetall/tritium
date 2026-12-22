//! Independent opt-ins for the packed 2B4T graph. No change to canonical KV.
use super::*;

pub(super) const AFFINE: bool = matches!(env!("TRITIUM_AFFINE").as_bytes(), b"1");
pub(super) const TRIO: bool = matches!(env!("TRITIUM_TRIO").as_bytes(), b"1");

// Select once, before allocating prefill shadows and the optional
// vocabulary filter. Non-BitNet models stay on the general Rust image.
pub(super) fn graph_mode(
    spec: &DecodeModelSpec<'_>,
    kv: KvDtype,
    head: LmHeadDtype,
    ada: bool,
) -> Result<String, BackendError> {
    match std::env::var("TRITIUM_GEMV_PILOT") {
        Ok(mode) => return Ok(mode),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(BackendError::InvalidInput("invalid GEMV mode".into()));
        }
        Err(std::env::VarError::NotPresent) => {}
    }
    let target = (
        spec.n_embd,
        spec.n_ff,
        spec.n_head,
        spec.n_head_kv,
        spec.head_dim,
        spec.layers.len(),
    );
    let packed = ada
        && TRIO
        && cfg!(oxide_general)
        && kv == KvDtype::F32
        && head == LmHeadDtype::F16
        && spec.vocab == 128256
        && spec.max_ctx <= 4096
        && matches!(
            target,
            (2560, 6912, 20, 5, 128, 30) | (768, 2048, 12, 3, 64, 8)
        )
        && spec.layers.iter().all(|l| {
            l.attn_sub_norm.len() == spec.n_embd
                && l.ffn_sub_norm.len() == spec.n_ff
                && [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]
                    .iter()
                    .all(|v| {
                        v.weights
                            .as_any()
                            .downcast_ref::<CudaBuffer>()
                            .is_some_and(|b| {
                                b.decode_row_bytes() == Some((b.dims().1 / 256 * 66, false))
                            })
                    })
        });
    Ok(if packed { "rust" } else { "base" }.into())
}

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
