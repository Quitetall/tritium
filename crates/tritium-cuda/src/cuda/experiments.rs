//! Internal layout selection for the packed 2B4T graph. Canonical KV stays unchanged.
use super::*;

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
pub(super) enum HeadLayout {
    #[default]
    FiveBit,
    Grouped,
    Cascade,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Experiments {
    pub(super) fuse: bool,
    pub(super) keys: bool,
    pub(super) head: HeadLayout,
}

impl Experiments {
    pub(super) fn bits(self) -> u8 {
        let layout = match self.head {
            HeadLayout::FiveBit => 0,
            HeadLayout::Grouped => 4,
            HeadLayout::Cascade => 8,
        };
        u8::from(self.fuse) | (u8::from(self.keys) << 1) | layout
    }

    pub(super) fn read(device: &str, ada: bool) -> Result<Self, BackendError> {
        let options = std::env::var("TRITIUM_DECODE_EXPERIMENTS").ok();
        let result = Self::select(
            device,
            ada,
            options.as_deref(),
            std::env::var_os("TRITIUM_FULL_HEAD").is_some(),
            std::env::var("TRITIUM_FUSE_QKV").as_deref() == Ok("1"),
        )?;
        eprintln!("Rust decode experiments {result:?}");
        Ok(result)
    }

    fn select(
        device: &str,
        ada: bool,
        options: Option<&str>,
        full: bool,
        fuse_qkv: bool,
    ) -> Result<Self, BackendError> {
        let mut result = Self::default();
        let mut explicit_head = None;
        for name in options.into_iter().flat_map(|v| v.split(',')) {
            match name {
                "fuse" => result.fuse = true,
                "keys" => result.keys = true,
                "head4" | "head5" | "cascade" => {
                    let head = match name {
                        "head4" => HeadLayout::Grouped,
                        "head5" => HeadLayout::FiveBit,
                        _ => HeadLayout::Cascade,
                    };
                    if full || explicit_head.is_some_and(|other| other != head) {
                        return Err(BackendError::InvalidInput(
                            "conflicting greedy head options".into(),
                        ));
                    }
                    explicit_head = Some(head);
                }
                _ => {
                    return Err(BackendError::InvalidInput(format!(
                        "unknown decode experiment {name:?}"
                    )));
                }
            }
        }
        if result.fuse && fuse_qkv {
            return Err(BackendError::InvalidInput(
                "conflicting projection options".into(),
            ));
        }
        // Only this packed target has been measured on a physical board.
        // Unknown devices and laptop parts retain the previous filter.
        result.head =
            explicit_head.unwrap_or(if !full && ada && device == "NVIDIA GeForce RTX 4090" {
                HeadLayout::Cascade
            } else {
                HeadLayout::FiveBit
            });
        Ok(result)
    }
}

pub(super) struct ExtraKernels {
    pub(super) refresh: sys::CUfunction,
    pub(super) rope: sys::CUfunction,
    pub(super) attention: sys::CUfunction,
    pub(super) projection: sys::CUfunction,
    pub(super) bounds: sys::CUfunction,
    pub(super) primary: sys::CUfunction,
    pub(super) correction: sys::CUfunction,
}

// Metadata stores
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
        let bits = |v| u32::from(half::f16::from_f32(v).to_bits());
        scales.push(f32::from_bits(bits(lo) | (bits(hi) << 16)));
        let step = (hi - lo) / 15.;
        if step > 0. && step.is_finite() {
            let code = |i: usize| {
                let x = half::f16::from_bits(group[i]).to_f32();
                ((x - lo) / step).round().clamp(0., 15.) as u8
            };
            for (lane, b) in dst.iter_mut().enumerate() {
                *b = (code(lane) | (code(lane + 32) << 4)) as i8;
            }
        }
    }
    // One word per lane for four neighboring groups. No row crosses
    // the 128-byte tile boundary, including all-zero groups.
    for tile in bytes.as_chunks_mut::<128>().0 {
        let original = *tile;
        for (i, byte) in tile.iter_mut().enumerate() {
            *byte = original[(i % 4) * 32 + i / 4];
        }
    }
    (bytes, scales)
}

// For each row, 960 bytes of 3-bit groups and 320 bytes of sign
// residuals. Each row has 10 pairs of FP16 scales, two error norms
// and a correction. The original FP16 table is always retained.
pub(super) fn pack_cascade(
    stream: &Arc<CudaStream>,
    table: &CudaSlice<u16>,
    rows: usize,
) -> Result<(CudaSlice<i8>, CudaSlice<f32>), BackendError> {
    if rows == 0 || rows > 128256 || table.len() != rows * 2560 {
        return Err(BackendError::InvalidInput(
            "invalid FP16 cascade geometry".into(),
        ));
    }
    let module = stream
        .context()
        .load_module(Ptx::from_src(include_str!(concat!(
            env!("OUT_DIR"),
            "/pilot.ptx"
        ))))
        .map_err(|e| driver_err("load head packer", &e))?;
    let kernel = module
        .load_function("head_pack3")
        .map_err(|e| driver_err("resolve head packer", &e))?;
    let mut bytes = stream
        .alloc_zeros::<i8>(rows * 1280)
        .map_err(|e| driver_err("allocate head codes", &e))?;
    let mut scale = stream
        .alloc_zeros::<f32>(rows * 13)
        .map_err(|e| driver_err("allocate head metadata", &e))?;
    let config = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (160, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: One block of five complete warps per checked 2560-wide
    // input row. Outputs are disjoint and own the full row strides.
    #[allow(unsafe_code)]
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(table)
            .arg(&mut bytes)
            .arg(&mut scale)
            .launch(config)
            .map_err(|e| driver_err("pack cascade", &e))?;
    }
    Ok((bytes, scale))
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

#[cfg(test)]
mod cascade_tests {
    use super::pack_cascade;
    use cudarc::driver::CudaContext;
    use half::f16;
    #[test]
    fn select_only_the_measured_target_and_separate_cache_keys() {
        use super::{Experiments, HeadLayout};
        let name = "NVIDIA GeForce RTX 4090";
        let choose =
            |options: Option<&str>| Experiments::select(name, true, options, false, false).unwrap();
        assert_eq!(choose(None).head, HeadLayout::Cascade);
        assert_eq!(choose(Some("cascade")), choose(None));
        for (device, ada, full) in [
            ("other", true, false),
            ("NVIDIA GeForce RTX 4090 Laptop GPU", true, false),
            (name, false, false),
            (name, true, true),
        ] {
            assert_eq!(
                Experiments::select(device, ada, None, full, false)
                    .unwrap()
                    .head,
                HeadLayout::FiveBit
            );
        }
        let mut keys = std::collections::HashSet::new();
        for layout in ["head5", "head4", "cascade"] {
            for features in ["", ",fuse", ",keys", ",keys,fuse"] {
                let option = format!("{layout}{features}");
                assert!(keys.insert(choose(Some(&option)).bits()));
            }
            assert!(Experiments::select(name, true, Some(layout), true, false).is_err());
        }
        for options in [
            "",
            "cascade,head4",
            "head5,head4",
            "cascade,head5",
            "unknown",
        ] {
            assert!(Experiments::select(name, true, Some(options), false, false).is_err());
        }
        assert!(Experiments::select(name, true, Some("fuse"), false, true).is_err());
    }

    #[test]
    fn decode_crossing_codes_and_recompute_both_radii() {
        let mut state = 75u32;
        let mut table = (0..2560 * 79)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 16) as u16 & 0xfbff
            })
            .collect::<Vec<_>>();
        table[..2560].fill(0);
        table[2560..5120].fill(0x8001);
        table[5120..7680].fill(f16::MAX.to_bits());
        table[7680] = f16::NAN.to_bits();
        table[10240] = f16::NEG_INFINITY.to_bits();
        let stream = CudaContext::new(0).unwrap().default_stream();
        let device = stream.clone_htod(&table).unwrap();
        for count in [0, 78, 80, usize::MAX] {
            assert!(pack_cascade(&stream, &device, count).is_err());
        }
        let (bytes, meta) = pack_cascade(&stream, &device, 79).unwrap();
        let packed = stream.clone_dtoh(&bytes).unwrap();
        let scale = stream.clone_dtoh(&meta).unwrap();
        let (repeat, repeated) = pack_cascade(&stream, &device, 79).unwrap();
        assert_eq!(stream.clone_dtoh(&repeat).unwrap(), packed);
        assert_eq!(
            stream
                .clone_dtoh(&repeated)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            scale.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(packed.len(), 79 * 1280);
        assert_eq!(scale.len(), 79 * 13);
        for (r, row) in table.as_chunks::<2560>().0.iter().enumerate() {
            let m = &scale[r * 13..][..13];
            if r == 3 || r == 4 {
                assert_eq!(m[10], f32::INFINITY);
                assert_eq!(m[12], f32::INFINITY);
                continue;
            }
            let b = &packed[r * 1280..][..1280];
            let mut residual = [0f64; 2];
            let mut sq = [0f64; 3];
            let mut abs = 0f64;
            for (i, v) in row.iter().enumerate() {
                let group = i / 128;
                let step =
                    f16::from_bits((m[group / 2].to_bits() >> ((group % 2) * 16)) as u16).to_f64();
                let mut bits = 0u64;
                let mut sign = 0u16;
                let base = i / 512 * 192 + (i % 32) * 2;
                for j in 0..3 {
                    let at = base + 64 * j;
                    bits |=
                        u64::from(u16::from_le_bytes([b[at] as u8, b[at + 1] as u8])) << (16 * j);
                }
                for j in 0..2 {
                    let at = 960 + i / 512 * 64 + i % 32 * 2 + j;
                    sign |= u16::from(b[at] as u8) << (8 * j);
                }
                let s = i / 32 % 16;
                let a = (((bits >> (3 * s)) & 7) as f64 - 3.5) * step;
                let x = f16::from_bits(*v).to_f64();
                let rem = x - a;
                assert_eq!(sign >> s & 1, u16::from(rem < 0.));
                let c = if rem < 0. {
                    -f64::from(m[11])
                } else {
                    f64::from(m[11])
                };
                residual[0] += rem * rem;
                residual[1] += (rem - c) * (rem - c);
                abs += rem.abs();
                sq[0] += x * x;
                sq[1] += a * a;
                sq[2] += c * c;
            }
            // Parallel FP32 reductions can straddle a half-precision
            // midpoint. The two radii must cover the actual stored fit.
            let mean = abs / 2560.;
            assert!((f64::from(m[11]) - mean).abs() <= 0.00051 * mean + 3.0e-8);
            assert!(m[10].is_finite() && m[12].is_finite());
            let pad = 0.000049 * (sq[0].sqrt() + sq[1].sqrt());
            assert!(f64::from(m[10]) >= residual[0].sqrt() + pad);
            assert!(f64::from(m[12]) >= residual[1].sqrt() + pad + 0.000049 * sq[2].sqrt());
        }
    }
}
