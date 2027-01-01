//! Experimental bounded BF16 greedy head. Full logits and multi-row
//! verification always use the unmodified exhaustive projection.
use super::*;

pub(super) struct Screen {
    pub(super) ops: Vec<Op>,
    pub(super) graph: Option<SendGraph>,
    _codes: CudaSlice<i8>,
    _meta: CudaSlice<f32>,
    _lower: CudaSlice<f32>,
    _cutoff: CudaSlice<f32>,
}

impl Screen {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        kernels: &mut Kernels,
        head: &[Op],
        weights: &CudaSlice<u16>,
        buffers: &Buffers,
    ) -> Result<Self, BackendError> {
        const N: usize = 248320;
        if head.len() != 5
            || head[2].phase() != Qwen4ResidentPhase::Head
            || weights.len() != N * 2048
            || buffers.logits.len() != N
        {
            return Err(invalid("unexpected Qwen4 head layout"));
        }
        let integer = std::env::var("TRITIUM_QWEN4_SCREEN").as_deref() == Ok("dp4a");
        let once = std::env::var("TRITIUM_QWEN4_SCREEN").as_deref() == Ok("once");
        let parallel =
            integer || once || std::env::var("TRITIUM_QWEN4_SCREEN").as_deref() == Ok("parallel");
        let tight = parallel || std::env::var("TRITIUM_QWEN4_SCREEN").as_deref() == Ok("tight");
        #[cfg(feature = "qsa-half")]
        let extra = if tight {
            Some(
                stream
                    .context()
                    .load_module(Ptx::from_src(include_str!(concat!(
                        env!("OUT_DIR"),
                        "/qsa_half.ptx"
                    ))))
                    .map_err(|e| driver_err("tight head", &e))?,
            )
        } else {
            None
        };
        #[cfg(not(feature = "qsa-half"))]
        let extra: Option<Arc<CudaModule>> = None;
        if tight && extra.is_none() {
            return Err(invalid("tight screen requires qsa-half"));
        }
        let codes = stream
            .alloc_zeros::<i8>(N * 2048)
            .map_err(|e| driver_err("head codes", &e))?;
        let meta = stream
            .alloc_zeros::<f32>(if integer {
                4 * N + 4 + 2 * 2048 / 4
            } else if once {
                3 * N + 2
            } else if tight {
                3 * N
            } else {
                2 * N
            })
            .map_err(|e| driver_err("head metadata", &e))?;
        const PARTIALS: usize = N.div_ceil(1024);
        let lower = stream
            .alloc_zeros::<f32>(N + if parallel { PARTIALS } else { 0 })
            .map_err(|e| driver_err("head lower", &e))?;
        let cutoff = stream
            .alloc_zeros::<f32>(1)
            .map_err(|e| driver_err("head cutoff", &e))?;
        let mut make = |name: &str, blocks, args| -> Result<Op, BackendError> {
            let module = if name.starts_with("tight_") || name.starts_with("int_") {
                extra.as_ref().unwrap()
            } else {
                &kernels.oxide
            };
            let f = module
                .load_function(name)
                .map_err(|e| driver_err("screen kernel", &e))?;
            Ok(Op::Launch {
                function: kernels.raw(f),
                grid: (blocks, 1, 1),
                block: (256, 1, 1),
                shared: 0,
                args,
                phase: Qwen4ResidentPhase::Head,
            })
        };
        let blocks = N as u32 / 8;
        let n = Arg::U32(N as u32);
        let w = Arg::Ptr(dptr(weights, stream));
        let q = Arg::Ptr(dptr(&codes, stream));
        let s = Arg::Ptr(dptr(&meta, stream));
        let x = Arg::Ptr(dptr(&buffers.mixed, stream));
        let y = Arg::Ptr(dptr(&buffers.logits, stream));
        let l = Arg::Ptr(dptr(&lower, stream));
        let c = Arg::Ptr(dptr(&cutoff, stream));
        make(
            if integer {
                "int_pack"
            } else if tight {
                "tight_pack"
            } else {
                "q4s_pack"
            },
            blocks,
            vec![w, q, s, n],
        )?
        .run(stream.cu_stream())?;
        let mut ops = head[..2].to_vec();
        if integer {
            let stats = Arg::Ptr(dptr(&meta, stream) + (4 * N * 4) as u64);
            ops.push(make("int_input", 1, vec![x, stats])?);
        } else if once {
            let norms = Arg::Ptr(dptr(&meta, stream) + (3 * N * 4) as u64);
            ops.push(make("tight_norms", 1, vec![x, norms])?);
        }
        ops.push(make(
            if integer {
                "int_bounds"
            } else if once {
                "tight_once"
            } else if tight {
                "tight_bounds"
            } else {
                "q4s_bounds"
            },
            blocks,
            vec![q, s, x, y, l, n],
        )?);
        if parallel {
            // A separate suffix avoids racing blocks that still read lower values.
            let partial = Arg::Ptr(dptr(&lower, stream) + (N * 4) as u64);
            ops.push(make("tight_partial", PARTIALS as u32, vec![l, n, partial])?);
            ops.push(make(
                "q4s_cutoff",
                1,
                vec![partial, Arg::U32(PARTIALS as u32), c],
            )?);
        } else {
            ops.push(make("q4s_cutoff", 1, vec![l, n, c])?);
        }
        ops.push(make("q4s_refine", blocks, vec![w, x, c, y, n])?);
        ops.extend_from_slice(&head[3..]);
        eprintln!("Qwen4 Oxide greedy BF16 screen active");
        Ok(Self {
            ops,
            graph: None,
            _codes: codes,
            _meta: meta,
            _lower: lower,
            _cutoff: cutoff,
        })
    }
}
