use super::*;
use tritium_format::salt_v2_package::SALT_V2_ALLOCATION_TILE_SIZE;

/// Words per fused-launch descriptor: the Rust salt image reads
/// four device pointers and eight `u32`s, 64 bytes.
pub(super) const SALT_STREAM_DESCRIPTOR_WORDS: usize = 8;

/// Pack one tensor of a fused row-stream launch into the kernel's descriptor.
///
/// The device reads the descriptor in little-endian order, with
/// four pointers, then the eight `u32` fields paired into four words. `output` is
/// the tensor's own destination, so one launch can fill several buffers.
pub(super) fn salt_stream_descriptor(
    tensor: &SaltV2ResidentTensor,
    stream: &CudaStream,
    output: sys::CUdeviceptr,
    first_row: u32,
) -> Result<[u64; SALT_STREAM_DESCRIPTOR_WORDS], BackendError> {
    let narrow = |value: usize, name: &str| {
        u32::try_from(value)
            .map_err(|_| BackendError::InvalidInput(format!("{name} exceeds the u32 kernel ABI")))
    };
    let pair = |low: u32, high: u32| u64::from(low) | (u64::from(high) << 32);
    let index_metadata = tensor.index_metadata.as_ref().unwrap_or(&tensor.payload);
    Ok([
        crate::cuda::graph_raw::dptr(&tensor.payload, stream),
        crate::cuda::graph_raw::dptr(&tensor.scales, stream),
        crate::cuda::graph_raw::dptr(index_metadata, stream),
        output,
        pair(
            narrow(tensor.rows, "SALT V2 rows")?,
            narrow(tensor.tile_count, "SALT V2 tile count")?,
        ),
        pair(
            narrow(tensor.plane_count, "SALT V2 plane count")?,
            tensor.allocation_map_bytes,
        ),
        pair(tensor.rank_prefix_count, tensor.terminal_map_value),
        pair(first_row, 0),
    ])
}

/// Launch a fused row-stream GEMV over `tensor_count` descriptors (m = 1).
///
/// # Errors
/// Returns a driver failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_salt_v2_stream_multi_on(
    stream: &CudaStream,
    function: &CudaFunction,
    descriptors: &CudaSlice<u64>,
    tensor_count: u32,
    total_rows: u32,
    k: u32,
    table_bytes: u32,
    input: &CudaSlice<f32>,
) -> Result<(), BackendError> {
    let cfg = LaunchConfig {
        grid_dim: (total_rows.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
        block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
        shared_mem_bytes: SALT_V2_B3_TABLE_BYTES + table_bytes * SALT_V2_STREAM_WARPS,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(input)
        .arg(descriptors)
        .arg(&tensor_count)
        .arg(&total_rows)
        .arg(&k)
        .arg(&table_bytes);
    // SAFETY: every descriptor was built from a validated resident tensor this
    // backend owns and an output buffer sized for that tensor's rows; the kernel
    // writes each fused row once, into its own tensor's buffer.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 fused row-stream forward", &error))
    }
}

/// Shape of one grouped expert row-stream launch (`salt_v2_stream_f32_experts`).
///
/// The stacked tensor holds `expert_count` experts of `rows_per_expert` rows each;
/// the launch runs `slots` selected experts. Slot `s` reads its activation at
/// `(s / slot_group) * activation_stride`: stride 0 makes every slot read one
/// input (gate_up at decode), `slot_group` 1 with stride `k` gives each slot its
/// own input row (down).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SaltExpertLaunch {
    pub(super) slots: u32,
    pub(super) rows_per_expert: u32,
    pub(super) expert_count: u32,
    pub(super) slot_group: u32,
    pub(super) activation_stride: u32,
    pub(super) k: u32,
    pub(super) table_bytes: u32,
}

impl SaltExpertLaunch {
    /// Validate a grouped launch over `tensor` split into experts of
    /// `rows_per_expert` rows, and size it.
    ///
    /// # Errors
    /// Rejects a tensor the row-stream kernel cannot serve, a row count that is not
    /// a whole number of experts, a zero slot group, or a shape past the u32 ABI.
    pub(super) fn new(
        tensor: &SaltV2ResidentTensor,
        rows_per_expert: usize,
        slots: usize,
        slot_group: usize,
        activation_stride: usize,
    ) -> Result<Self, BackendError> {
        let invalid = |message: &str| BackendError::InvalidInput(message.into());
        let narrow = |value: usize, name: &str| {
            u32::try_from(value).map_err(|_| {
                BackendError::InvalidInput(format!("{name} exceeds the u32 kernel ABI"))
            })
        };
        let table_bytes =
            salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
                .ok_or_else(|| invalid("row-stream GEMV cannot serve this SALT V2 tensor"))?;
        if rows_per_expert == 0 || !tensor.rows.is_multiple_of(rows_per_expert) {
            return Err(invalid(
                "stacked expert tensor rows are not a whole number of experts",
            ));
        }
        if slot_group == 0 {
            return Err(invalid("expert slot group must be nonzero"));
        }
        let outputs = slots
            .checked_mul(rows_per_expert)
            .ok_or_else(|| invalid("expert outputs overflow"))?;
        narrow(outputs, "expert outputs")?;
        narrow(tensor.rows, "SALT V2 rows")?;
        Ok(Self {
            slots: narrow(slots, "expert slots")?,
            rows_per_expert: narrow(rows_per_expert, "rows per expert")?,
            expert_count: narrow(tensor.rows / rows_per_expert, "expert count")?,
            slot_group: narrow(slot_group, "expert slot group")?,
            activation_stride: narrow(activation_stride, "expert activation stride")?,
            k: narrow(tensor.columns, "SALT V2 columns")?,
            table_bytes,
        })
    }

    /// Output elements: `[slots, rows_per_expert]`.
    pub(super) fn outputs(self) -> usize {
        self.slots as usize * self.rows_per_expert as usize
    }

    /// Activation elements the launch reads: up to the end of the last slot's input.
    pub(super) fn activation_len(self) -> usize {
        if self.slots == 0 {
            return 0;
        }
        ((self.slots - 1) / self.slot_group) as usize * self.activation_stride as usize
            + self.k as usize
    }
}

/// Launch the grouped expert row-stream GEMV: `layout.slots` experts chosen by the
/// device array `expert_ids`, read from the stacked tensor described by
/// `descriptor` (one [`salt_stream_descriptor`]; its output and first-row words are
/// ignored), into `output` as `[slots, rows_per_expert]`.
///
/// One warp per output row, `SALT_V2_STREAM_WARPS` warps per block, exactly as
/// `salt_v2_stream_f32`; every output is bit-identical to that kernel on the same
/// row of the stacked tensor.
///
/// # Errors
/// Rejects buffers too small for `layout`, or returns a driver failure.
pub(super) fn launch_salt_v2_stream_experts_on(
    stream: &CudaStream,
    function: &CudaFunction,
    descriptor: &CudaSlice<u64>,
    expert_ids: &CudaSlice<u32>,
    layout: SaltExpertLaunch,
    input: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
) -> Result<(), BackendError> {
    if descriptor.len() < SALT_STREAM_DESCRIPTOR_WORDS
        || expert_ids.len() < layout.slots as usize
        || input.len() < layout.activation_len()
    {
        return Err(BackendError::InvalidInput(
            "grouped expert launch buffers are too small for its shape".into(),
        ));
    }
    if output.len() < layout.outputs() {
        return Err(BackendError::ShapeMismatch {
            expected: layout.outputs(),
            got: output.len(),
        });
    }
    if layout.slots == 0 {
        return Ok(());
    }
    let total_rows = layout.slots * layout.rows_per_expert;
    let cfg = LaunchConfig {
        grid_dim: (total_rows.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
        block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
        shared_mem_bytes: SALT_V2_B3_TABLE_BYTES + layout.table_bytes * SALT_V2_STREAM_WARPS,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(input)
        .arg(descriptor)
        .arg(expert_ids)
        .arg(output)
        .arg(&layout.slots)
        .arg(&layout.rows_per_expert)
        .arg(&layout.expert_count)
        .arg(&layout.slot_group)
        .arg(&layout.activation_stride)
        .arg(&layout.k)
        .arg(&layout.table_bytes);
    // SAFETY: the descriptor was built from a validated resident tensor whose rows
    // are `expert_count * rows_per_expert`; the kernel bounds-checks every expert
    // id against `expert_count`, reads at most `activation_len` inputs and writes
    // each of the `outputs` elements once, all checked above.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 grouped expert row-stream", &error))
    }
}

/// Device scratch for the tensor-core SALT V2 GEMM, sized once for up to
/// [`SALT_V2_MMA_ROWS_MAX`] activation rows of width `max_k` and fused groups of
/// up to `max_total_rows` rows.
pub(super) struct SaltMmaScratch {
    /// `[64, max_k]` f16 bits: the activation's high halves, in slot order.
    act_hi: CudaSlice<u16>,
    /// `[64, max_k]` f16 bits: the remainders.
    act_lo: CudaSlice<u16>,
    /// `[64]` power-of-two row scales.
    row_scale: CudaSlice<f32>,
    /// K-split partials, `[splits, 64, rows]` for the largest split group.
    partial: CudaSlice<f32>,
    /// The v2 int8 GEMM's fragment-ordered activation limbs,
    /// [`SALT_V2_IMMA2_TILE_WORDS`] per 256-column tile. Allocated whichever
    /// kernel is selected (816 KiB at K = 17408), so
    /// `TRITIUM_SALT_MMA_SMALL` can switch to `imma2` between forwards of a
    /// loaded model, as it can between `int8` and `f16`.
    imma2_frags: CudaSlice<u32>,
    /// The v2 int8 GEMM's per-row group scales,
    /// [`SALT_V2_IMMA2_TILE_META_WORDS`] per tile.
    imma2_meta: CudaSlice<u32>,
    /// Tiles the v2 buffers hold: `max_k / 256`.
    imma2_tiles: usize,
    max_k: usize,
    max_total_rows: usize,
    /// Blocks of the GEMM resident at once on this device (two per SM).
    resident: u32,
}

/// Most K-splits the tensor-core GEMM launches.
const SALT_V2_MMA_MAX_SPLITS: u32 = 8;

/// Every 256-column tile contains two batches of eight rows, two
/// scale groups, four K32 steps and three signed limbs. Each lane reads
/// a pair of 32-bit words per limb. See prepared_dot in salt_mma.rs.
pub(super) const SALT_V2_IMMA2_TILE_WORDS: usize = 2 * 2 * 4 * 3 * 32 * 2;
/// One inverse activation scale for each row and 128-column group.
pub(super) const SALT_V2_IMMA2_TILE_META_WORDS: usize = 16 * 2;

impl SaltMmaScratch {
    /// The most fused rows one launch can take.
    pub(super) const fn max_total_rows(&self) -> usize {
        self.max_total_rows
    }

    /// Scratch for fused groups of the given `(total_rows, k)` shapes, for every
    /// small-m kernel.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        shapes: &[(usize, usize)],
    ) -> Result<Self, BackendError> {
        let sms = stream
            .context()
            .attribute(sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(|error| driver_err("query SM count", &error))?;
        let resident = 2 * u32::try_from(sms.max(1)).unwrap_or(1);
        let max_k = shapes.iter().map(|&(_, k)| k).max().unwrap_or(0);
        let max_total_rows = shapes.iter().map(|&(rows, _)| rows).max().unwrap_or(0);
        let partial_rows = shapes
            .iter()
            .map(|&(rows, k)| {
                let splits = salt_v2_mma_splits(rows as u32, k as u32, resident) as usize;
                if splits > 1 { splits * rows } else { 0 }
            })
            .max()
            .unwrap_or(0)
            .max(1);
        let rows = SALT_V2_MMA_ROWS_MAX as usize;
        let alloc_u16 = |len: usize| {
            stream.alloc_zeros::<u16>(len).map_err(|error| {
                alloc_or_backend("allocate tensor-core GEMM scratch", &error, len * 2)
            })
        };
        let alloc_f32 = |len: usize| {
            stream.alloc_zeros::<f32>(len).map_err(|error| {
                alloc_or_backend("allocate tensor-core GEMM scratch", &error, len * 4)
            })
        };
        let alloc_u32 = |len: usize| {
            stream.alloc_zeros::<u32>(len).map_err(|error| {
                alloc_or_backend("allocate int8 tensor-core GEMM scratch", &error, len * 4)
            })
        };
        let imma2_tiles = max_k / SALT_V2_ALLOCATION_TILE_SIZE;
        Ok(Self {
            act_hi: alloc_u16(rows * max_k)?,
            act_lo: alloc_u16(rows * max_k)?,
            row_scale: alloc_f32(rows)?,
            partial: alloc_f32(rows * partial_rows)?,
            imma2_frags: alloc_u32((imma2_tiles * SALT_V2_IMMA2_TILE_WORDS).max(1))?,
            imma2_meta: alloc_u32((imma2_tiles * SALT_V2_IMMA2_TILE_META_WORDS).max(1))?,
            imma2_tiles,
            max_k,
            max_total_rows,
            resident,
        })
    }
}

/// K-splits for a fused group, chosen against wave quantization: with
/// `resident` blocks running at once, `s` splits cost about
/// `ceil(blocks * s / resident)` waves of `ceil(tiles / s)` tiles each; take
/// the cheapest, preferring fewer splits on a tie (each split adds a partial
/// pass). Before this the last wave of most Qwen3.6 shapes ran 6-60% full.
/// A function of the weight shape and the device only, so a row's result never
/// depends on how many activation rows share the launch.
fn salt_v2_mma_splits(total_rows: u32, k: u32, resident: u32) -> u32 {
    let blocks = total_rows.div_ceil(16 * SALT_V2_MMA_WARPS).max(1);
    let tiles = (k / SALT_V2_ALLOCATION_TILE_SIZE as u32).max(1);
    let resident = resident.max(1);
    // Four or more waves already: quantization costs little, and the partials of
    // a wide group (the language head) would cost tens of MB of VRAM.
    if blocks >= 4 * resident {
        return 1;
    }
    (1..=SALT_V2_MMA_MAX_SPLITS.min(tiles))
        .min_by_key(|&splits| {
            (
                (blocks * splits).div_ceil(resident) * tiles.div_ceil(splits),
                splits,
            )
        })
        .unwrap_or(1)
}

/// Which tensor-core kernel serves a launch of at most 16 activation rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SmallRows {
    /// `salt_v2_imma_rows16_f32`: int8 MMAs, activations split into three int8
    /// limbs per 128-column group inside the matrix product.
    Int8,
    /// `salt_v2_mma_rows16_f32`: f16 hi/lo MMAs after a separate split launch.
    F16,
    /// `salt_v2_imma2_split_act` then `salt_v2_imma2_rows{8,16}_f32`: the int8
    /// kernel's arithmetic, bit for bit, with the activation split done once per
    /// launch. A warp reuses its weights across up to two eight-row products.
    Imma2,
}

impl SmallRows {
    // Keep the portable fallback until hardware measurements support
    // different defaults there. A diagnostic override always wins.
    fn for_image(floor: (i32, i32)) -> Self {
        if floor == (8, 9) {
            Self::Imma2
        } else {
            Self::Int8
        }
    }

    /// Read once per forward. Explicit int8, f16 and imma2 values select
    /// a fixed method. Unknown values warn and use the inline int8 path.
    pub(super) fn from_env() -> Self {
        match std::env::var("TRITIUM_SALT_MMA_SMALL") {
            Err(std::env::VarError::NotPresent) => Self::for_image(crate::cuda::image_floor()),
            Ok(value) => match value.as_str() {
                "" => Self::for_image(crate::cuda::image_floor()),
                "int8" => Self::Int8,
                "f16" => Self::F16,
                "imma2" => Self::Imma2,
                _ => Self::unknown(&format!("{value:?}")),
            },
            Err(error) => Self::unknown(&error.to_string()),
        }
    }

    /// The int8 kernel, after warning (once per process) that
    /// `TRITIUM_SALT_MMA_SMALL` holds `value`, which names no kernel.
    fn unknown(value: &str) -> Self {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            eprintln!(
                "tritium-cuda: TRITIUM_SALT_MMA_SMALL={value} names no small-m kernel \
                 (int8, f16 or imma2); using int8"
            );
        });
        Self::Int8
    }
}

/// Tensor-core SALT V2 GEMM over a fused group: `m` (at most 64) activation rows
/// of `k` floats in `input`, each tensor writing an `[m, rows]` output.
///
/// Fast tier within RFC 0001, not bit-identical with the row-stream GEMV. The
/// f16 kernels carry ~22 significant bits per product; the int8 kernel that
/// serves `m <= 16` by default rounds each activation to 23 bits with the sign
/// relative to its 128-column group's peak and sums exactly in int32. Either way
/// the K-sum order is fixed by the weight shape, so an activation row's outputs
/// do not depend on `m` or on the other rows of the launch.
/// Requires every tensor's row count to be a multiple of 16 (the caller checks).
///
/// # Errors
/// Rejects `m` or `k` beyond the scratch, or returns a driver failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_salt_v2_mma_rows_on(
    stream: &CudaStream,
    kernels: &SaltMmaKernels,
    scratch: &mut SaltMmaScratch,
    descriptors: &CudaSlice<u64>,
    tensor_count: u32,
    total_rows: u32,
    k: u32,
    input: &CudaSlice<f32>,
    m: u32,
    small: SmallRows,
) -> Result<(), BackendError> {
    if m == 0
        || m > SALT_V2_MMA_ROWS_MAX
        || k as usize > scratch.max_k
        || total_rows as usize > scratch.max_total_rows
        || !(k as usize).is_multiple_of(SALT_V2_ALLOCATION_TILE_SIZE)
        || !total_rows.is_multiple_of(16)
    {
        return Err(BackendError::InvalidInput(format!(
            "tensor-core SALT V2 GEMM cannot take m={m}, k={k}, rows={total_rows}"
        )));
    }
    let padded = m.div_ceil(8) * 8;
    let run = |builder: &mut cudarc::driver::LaunchArgs<'_>, cfg: LaunchConfig, name: &str| {
        // SAFETY: the scratch holds `64 * max_k` halves per array and
        // `MAX_SPLITS * 64 * max_total_rows` partials, both checked above against
        // this launch's `m`, `k` and rows, and the v2 kernels' fragments and
        // scales for `imma2_tiles` tiles, checked against `k` before they launch;
        // the caller sized `input` for `m * k` floats and every descriptor's
        // output for `m * rows` floats.
        #[allow(unsafe_code)]
        unsafe {
            builder
                .launch(cfg)
                .map(|_| ())
                .map_err(|error| driver_err(name, &error))
        }
    };
    let splits = salt_v2_mma_splits(total_rows, k, scratch.resident);
    let grid = (total_rows.div_ceil(16 * SALT_V2_MMA_WARPS), splits, 1);
    if m <= 16 && small == SmallRows::Imma2 {
        let tiles = k / SALT_V2_ALLOCATION_TILE_SIZE as u32;
        if tiles as usize > scratch.imma2_tiles {
            return Err(BackendError::InvalidInput(format!(
                "the v2 int8 GEMM scratch holds {} tiles, k={k} needs {tiles}",
                scratch.imma2_tiles
            )));
        }
        let n_tiles = m.div_ceil(8);
        let mut builder = stream.launch_builder(&kernels.imma2_split);
        builder
            .arg(input)
            .arg(&mut scratch.imma2_frags)
            .arg(&mut scratch.imma2_meta)
            .arg(&m)
            .arg(&k);
        run(
            &mut builder,
            LaunchConfig {
                grid_dim: (tiles, n_tiles, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            "launch v2 int8 tensor-core GEMM activation split",
        )?;
        let function = if n_tiles == 1 {
            &kernels.imma2_rows8
        } else {
            &kernels.imma2_rows16
        };
        let mut builder = stream.launch_builder(function);
        builder
            .arg(&scratch.imma2_frags)
            .arg(&scratch.imma2_meta)
            .arg(descriptors)
            .arg(&tensor_count)
            .arg(&total_rows)
            .arg(&k)
            .arg(&m)
            .arg(&mut scratch.partial);
        run(
            &mut builder,
            LaunchConfig {
                grid_dim: grid,
                block_dim: (SALT_V2_MMA_WARPS * 32, 1, 1),
                shared_mem_bytes: 0,
            },
            "launch v2 int8 tensor-core SALT V2 GEMM",
        )?;
        return reduce_splits(
            stream,
            kernels,
            scratch,
            descriptors,
            tensor_count,
            total_rows,
            m,
            splits,
        );
    }
    if m <= 16 && small == SmallRows::Int8 {
        let mut builder = stream.launch_builder(&kernels.imma16);
        builder
            .arg(input)
            .arg(descriptors)
            .arg(&tensor_count)
            .arg(&total_rows)
            .arg(&k)
            .arg(&m)
            .arg(&mut scratch.partial);
        run(
            &mut builder,
            LaunchConfig {
                grid_dim: grid,
                block_dim: (SALT_V2_MMA_WARPS * 32, 1, 1),
                shared_mem_bytes: 0,
            },
            "launch int8 tensor-core SALT V2 GEMM",
        )?;
        return reduce_splits(
            stream,
            kernels,
            scratch,
            descriptors,
            tensor_count,
            total_rows,
            m,
            splits,
        );
    }
    let mut builder = stream.launch_builder(&kernels.split_act);
    builder
        .arg(input)
        .arg(&mut scratch.act_hi)
        .arg(&mut scratch.act_lo)
        .arg(&mut scratch.row_scale)
        .arg(&m)
        .arg(&k);
    run(
        &mut builder,
        LaunchConfig {
            grid_dim: (
                padded,
                (k / SALT_V2_ALLOCATION_TILE_SIZE as u32).clamp(1, 8),
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
        "launch tensor-core GEMM activation split",
    )?;

    let function = if m <= 16 {
        &kernels.rows16
    } else {
        &kernels.rows64
    };
    let mut builder = stream.launch_builder(function);
    builder
        .arg(&scratch.act_hi)
        .arg(&scratch.act_lo)
        .arg(&scratch.row_scale)
        .arg(descriptors)
        .arg(&tensor_count)
        .arg(&total_rows)
        .arg(&k)
        .arg(&m)
        .arg(&mut scratch.partial);
    run(
        &mut builder,
        LaunchConfig {
            grid_dim: grid,
            block_dim: (SALT_V2_MMA_WARPS * 32, 1, 1),
            shared_mem_bytes: 0,
        },
        "launch tensor-core SALT V2 GEMM",
    )?;
    reduce_splits(
        stream,
        kernels,
        scratch,
        descriptors,
        tensor_count,
        total_rows,
        m,
        splits,
    )
}

/// Sum a tensor-core GEMM's K-split partials into the outputs, when it split.
#[allow(clippy::too_many_arguments)]
fn reduce_splits(
    stream: &CudaStream,
    kernels: &SaltMmaKernels,
    scratch: &SaltMmaScratch,
    descriptors: &CudaSlice<u64>,
    tensor_count: u32,
    total_rows: u32,
    m: u32,
    splits: u32,
) -> Result<(), BackendError> {
    if splits > 1 {
        let outputs = m * total_rows;
        let mut builder = stream.launch_builder(&kernels.reduce);
        builder
            .arg(&scratch.partial)
            .arg(descriptors)
            .arg(&tensor_count)
            .arg(&total_rows)
            .arg(&m)
            .arg(&splits);
        // SAFETY: `partial` holds `MAX_SPLITS * 64 * max_total_rows` floats (the
        // caller checked `m` and the rows against it) and every descriptor's
        // output takes `m * rows` floats.
        #[allow(unsafe_code)]
        unsafe {
            builder
                .launch(LaunchConfig {
                    grid_dim: (outputs.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|error| driver_err("launch tensor-core GEMM split reduce", &error))?;
        }
    }
    Ok(())
}

/// Launch the multi-row (prefill) fused row-stream GEMV over `tensor_count`
/// descriptors: `m` activation rows of `k` floats, each tensor writing an
/// `[m, rows]` output. Every output equals `launch_salt_v2_stream_multi_on` run
/// on that activation row alone, bit for bit.
///
/// # Errors
/// Returns a driver failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_salt_v2_stream_rows_on(
    stream: &CudaStream,
    function: &CudaFunction,
    descriptors: &CudaSlice<u64>,
    tensor_count: u32,
    total_rows: u32,
    k: u32,
    table_bytes: u32,
    input: &CudaSlice<f32>,
    m: u32,
) -> Result<(), BackendError> {
    let cfg = LaunchConfig {
        grid_dim: (
            total_rows.div_ceil(SALT_V2_STREAM_WARPS),
            m.div_ceil(SALT_V2_STREAM_ROWS_MAX),
            1,
        ),
        block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
        shared_mem_bytes: SALT_V2_B3_TABLE_BYTES + table_bytes * SALT_V2_STREAM_WARPS,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(input)
        .arg(descriptors)
        .arg(&tensor_count)
        .arg(&total_rows)
        .arg(&k)
        .arg(&table_bytes)
        .arg(&m);
    // SAFETY: as `launch_salt_v2_stream_multi_on`; the caller sized `input` for
    // `m * k` floats and every descriptor's output for `m * rows` floats.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 multi-row row-stream forward", &error))
    }
}

/// Quantize `groups` 128-coefficient groups of f32 activations to int8 with one
/// scale per group, for the A8 row-stream GEMV.
///
/// # Errors
/// Returns a driver failure.
pub(super) fn launch_salt_v2_quant_act_on(
    stream: &CudaStream,
    function: &CudaFunction,
    input: &CudaSlice<f32>,
    quantized: &mut CudaSlice<i8>,
    group_scale: &mut CudaSlice<f32>,
    groups: u32,
) -> Result<(), BackendError> {
    let warps = 8u32;
    let cfg = LaunchConfig {
        grid_dim: (groups.div_ceil(warps), 1, 1),
        block_dim: (warps * 32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(input)
        .arg(quantized)
        .arg(group_scale)
        .arg(&groups);
    // SAFETY: the caller sized `input`/`quantized` for `groups * 128` values and
    // `group_scale` for `groups`; one warp writes each group once.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 activation quantizer", &error))
    }
}

/// Launch the A8 row-stream GEMV between device buffers (m = 1).
///
/// # Errors
/// Rejects a tensor the kernel cannot serve, or returns a driver failure.
pub(super) fn launch_salt_v2_stream_i8_on(
    stream: &CudaStream,
    function: &CudaFunction,
    tensor: &SaltV2ResidentTensor,
    quantized: &CudaSlice<i8>,
    group_scale: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
) -> Result<(), BackendError> {
    let table_bytes =
        salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
            .ok_or_else(|| {
                BackendError::InvalidInput("A8 row-stream GEMV cannot serve this tensor".into())
            })?;
    let narrow = |value: usize, name: &str| {
        u32::try_from(value)
            .map_err(|_| BackendError::InvalidInput(format!("{name} exceeds the u32 kernel ABI")))
    };
    let m = 1u32;
    let n = narrow(tensor.rows, "SALT V2 rows")?;
    let k = narrow(tensor.columns, "SALT V2 columns")?;
    let tile_count = narrow(tensor.tile_count, "SALT V2 tile count")?;
    let plane_count = narrow(tensor.plane_count, "SALT V2 plane count")?;
    let index_metadata = tensor.index_metadata.as_ref().unwrap_or(&tensor.payload);
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
        block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
        shared_mem_bytes: SALT_V2_B3_INT8_TABLE_BYTES + table_bytes * SALT_V2_STREAM_WARPS,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(quantized)
        .arg(group_scale)
        .arg(&tensor.payload)
        .arg(&tensor.scales)
        .arg(index_metadata)
        .arg(output)
        .arg(&m)
        .arg(&n)
        .arg(&k)
        .arg(&tile_count)
        .arg(&plane_count)
        .arg(&tensor.allocation_map_bytes)
        .arg(&tensor.rank_prefix_count)
        .arg(&tensor.terminal_map_value)
        .arg(&table_bytes);
    // SAFETY: validated resident handle; the caller sized the quantized input for
    // `columns` and the output for `rows`.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 A8 row-stream forward", &error))
    }
}

/// Launch a fused A8 row-stream GEMV over descriptors (m = 1).
///
/// # Errors
/// Returns a driver failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_salt_v2_stream_i8_multi_on(
    stream: &CudaStream,
    function: &CudaFunction,
    descriptors: &CudaSlice<u64>,
    tensor_count: u32,
    total_rows: u32,
    k: u32,
    table_bytes: u32,
    quantized: &CudaSlice<i8>,
    group_scale: &CudaSlice<f32>,
) -> Result<(), BackendError> {
    let cfg = LaunchConfig {
        grid_dim: (total_rows.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
        block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
        shared_mem_bytes: SALT_V2_B3_INT8_TABLE_BYTES + table_bytes * SALT_V2_STREAM_WARPS,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(quantized)
        .arg(group_scale)
        .arg(descriptors)
        .arg(&tensor_count)
        .arg(&total_rows)
        .arg(&k)
        .arg(&table_bytes);
    // SAFETY: as `launch_salt_v2_stream_multi_on`.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 fused A8 row-stream forward", &error))
    }
}

/// Launch the row-stream GEMV between two device buffers, with no host transfer.
///
/// The resident executor's projection primitive: `input` is `[m, columns]` and
/// `output` `[m, rows]`, both already on the device. The caller has checked that the
/// tensor is one [`salt_v2_stream_dispatch`] accepts and belongs to `stream`'s context.
///
/// # Errors
/// Rejects a tensor the kernel cannot serve or a buffer too small for the shape, or
/// returns a driver failure.
pub(super) fn launch_salt_v2_stream_on(
    stream: &CudaStream,
    function: &CudaFunction,
    tensor: &SaltV2ResidentTensor,
    input: &CudaSlice<f32>,
    m: u32,
    output: &mut CudaSlice<f32>,
) -> Result<(), BackendError> {
    let table_bytes =
        salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
            .ok_or_else(|| {
                BackendError::InvalidInput(
                    "row-stream GEMV cannot serve this SALT V2 tensor".into(),
                )
            })?;
    let m_usize = m as usize;
    if input.len() < m_usize * tensor.columns || output.len() < m_usize * tensor.rows {
        return Err(BackendError::ShapeMismatch {
            expected: m_usize * tensor.rows,
            got: output.len(),
        });
    }
    let narrow = |value: usize, name: &str| {
        u32::try_from(value)
            .map_err(|_| BackendError::InvalidInput(format!("{name} exceeds the u32 kernel ABI")))
    };
    let n = narrow(tensor.rows, "SALT V2 rows")?;
    let k = narrow(tensor.columns, "SALT V2 columns")?;
    let tile_count = narrow(tensor.tile_count, "SALT V2 tile count")?;
    let plane_count = narrow(tensor.plane_count, "SALT V2 plane count")?;
    let outputs = narrow(m_usize * tensor.rows, "SALT V2 outputs")?;
    let index_metadata = tensor.index_metadata.as_ref().unwrap_or(&tensor.payload);
    let cfg = LaunchConfig {
        grid_dim: (outputs.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
        block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
        shared_mem_bytes: SALT_V2_B3_TABLE_BYTES + table_bytes * SALT_V2_STREAM_WARPS,
    };
    let mut launch = stream.launch_builder(function);
    launch
        .arg(input)
        .arg(&tensor.payload)
        .arg(&tensor.scales)
        .arg(index_metadata)
        .arg(output)
        .arg(&m)
        .arg(&n)
        .arg(&k)
        .arg(&tile_count)
        .arg(&plane_count)
        .arg(&tensor.allocation_map_bytes)
        .arg(&tensor.rank_prefix_count)
        .arg(&tensor.terminal_map_value)
        .arg(&table_bytes);
    // SAFETY: validated resident handle, buffers checked against the shape above,
    // one write per `[m, rows]` element, whole aligned B3 plane-tiles per the
    // eligibility check.
    #[allow(unsafe_code)]
    unsafe {
        launch
            .launch(cfg)
            .map(|_| ())
            .map_err(|error| driver_err("launch SALT V2 row-stream forward", &error))
    }
}

/// Per-warp shared bytes for the row-streaming kernel, or `None` when it cannot
/// serve the tensor.
///
/// The kernel reads B3 plane-tiles as thirteen 32-bit words and splits each word
/// at the 128-trit scale boundary, so it needs codec B3, scale group 128, and a
/// width that is a whole number of 256-coefficient tiles. Its per-row table maps
/// each of up to three plane-tiles per tile to a one-byte tile index, which caps
/// a row at 256 tiles.
pub(super) fn salt_v2_stream_dispatch(
    columns: usize,
    scale_group_size: u32,
    codec_tag: u32,
) -> Option<u32> {
    const B3: u32 = 1;
    if codec_tag != B3 || scale_group_size != 128 {
        return None;
    }
    if columns == 0 || !columns.is_multiple_of(SALT_V2_ALLOCATION_TILE_SIZE) {
        return None;
    }
    let tiles_per_row = columns / SALT_V2_ALLOCATION_TILE_SIZE;
    if tiles_per_row > 256 {
        return None;
    }
    // Up to three plane-tiles per tile, one byte each, rounded to whole words.
    u32::try_from((tiles_per_row * 3).div_ceil(4) * 4).ok()
}

/// Geometry for the warp-per-row SALT V2 kernel, or `None` when the scalar
/// kernel must handle the shape.
///
/// The warp kernel places group `i` of a row at column `i * scale_group_size`.
/// That holds only when `k` is a whole number of allocation tiles and a scale
/// group divides a tile: otherwise a row's groups straddle tile boundaries and
/// segments come out shorter than one group, which is the variable-stride walk
/// the scalar kernel does. A zero or over-large scale group is rejected outright.
///
/// Returns `(groups_per_row, warps_per_block, slot_bytes_per_warp)`. Slots are
/// the ordered contribution buffer: three per group, because
/// `plane_count_for_tile` yields at most three planes for a tile.
pub(super) fn salt_v2_warp_dispatch(
    columns: usize,
    scale_group_size: u32,
) -> Option<(u32, u32, u32)> {
    let group = usize::try_from(scale_group_size).ok()?;
    if group == 0 || !columns.is_multiple_of(SALT_V2_ALLOCATION_TILE_SIZE) {
        return None;
    }
    if !SALT_V2_ALLOCATION_TILE_SIZE.is_multiple_of(group) {
        return None;
    }
    let groups_per_row = u32::try_from(columns / group).ok()?;
    let slot_bytes = groups_per_row
        .checked_mul(3)?
        .checked_mul(core::mem::size_of::<f32>() as u32)?;
    if slot_bytes == 0 {
        return None;
    }
    // The B3 digit table is block-wide, so it comes out of the budget once
    // rather than per warp.
    let warp_budget = SALT_V2_WARP_SHARED_BYTES.checked_sub(SALT_V2_B3_TABLE_BYTES)?;
    let warps_per_block = (warp_budget / slot_bytes).min(SALT_V2_WARP_MAX_WARPS);
    if warps_per_block == 0 {
        // One warp's slots alone exceed the shared-memory budget.
        return None;
    }
    Some((groups_per_row, warps_per_block, slot_bytes))
}

#[cfg(feature = "device-loss-qualification")]
fn qualification_fatal_driver_error(error: &DriverError) -> bool {
    matches!(
        error.0,
        sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS
            | sys::CUresult::CUDA_ERROR_CONTEXT_IS_DESTROYED
            | sys::CUresult::CUDA_ERROR_ASSERT
            | sys::CUresult::CUDA_ERROR_HARDWARE_STACK_ERROR
            | sys::CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
            | sys::CUresult::CUDA_ERROR_MISALIGNED_ADDRESS
            | sys::CUresult::CUDA_ERROR_INVALID_ADDRESS_SPACE
            | sys::CUresult::CUDA_ERROR_INVALID_PC
            | sys::CUresult::CUDA_ERROR_LAUNCH_FAILED
    )
}

#[cfg(all(test, feature = "device-loss-qualification"))]
mod qualification_error_tests {
    use super::*;

    #[test]
    fn fatal_cuda_execution_error_set_is_complete_and_bounded() {
        for result in [
            sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
            sys::CUresult::CUDA_ERROR_CONTEXT_IS_DESTROYED,
            sys::CUresult::CUDA_ERROR_ASSERT,
            sys::CUresult::CUDA_ERROR_HARDWARE_STACK_ERROR,
            sys::CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION,
            sys::CUresult::CUDA_ERROR_MISALIGNED_ADDRESS,
            sys::CUresult::CUDA_ERROR_INVALID_ADDRESS_SPACE,
            sys::CUresult::CUDA_ERROR_INVALID_PC,
            sys::CUresult::CUDA_ERROR_LAUNCH_FAILED,
        ] {
            assert!(qualification_fatal_driver_error(&DriverError(result)));
        }
        assert!(!qualification_fatal_driver_error(&DriverError(
            sys::CUresult::CUDA_ERROR_INVALID_VALUE
        )));
    }
}

/// Checked requested-device-allocation ledger for one SALT V2 row gather.
///
/// The persistent component is the original encoded tensor. Per-call bytes are
/// only the selected row IDs and reconstructed output; no full dense table or
/// other dense weight shadow is created.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaltV2GatherReceipt {
    resident: SaltV2ResidentAllocationReceipt,
    row_index_bytes: u64,
    output_bytes: u64,
    peak_resident_bytes: u64,
}

impl SaltV2GatherReceipt {
    fn new(
        resident: SaltV2ResidentAllocationReceipt,
        selected_rows: usize,
        output_elements: usize,
    ) -> Result<Self, BackendError> {
        let checked_bytes = |elements: usize, element_bytes: usize, field: &str| {
            elements
                .checked_mul(element_bytes)
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    BackendError::InvalidInput(format!(
                        "SALT V2 gather {field} byte count overflows u64"
                    ))
                })
        };
        let row_index_bytes =
            checked_bytes(selected_rows, core::mem::size_of::<u32>(), "row-index")?;
        let output_bytes = checked_bytes(output_elements, core::mem::size_of::<f32>(), "output")?;
        let peak_resident_bytes = resident
            .steady_resident_bytes()
            .checked_add(row_index_bytes)
            .and_then(|value| value.checked_add(output_bytes))
            .ok_or_else(|| {
                BackendError::InvalidInput(
                    "SALT V2 gather peak resident byte count overflows u64".into(),
                )
            })?;
        Ok(Self {
            resident,
            row_index_bytes,
            output_bytes,
            peak_resident_bytes,
        })
    }

    /// Persistent encoded-weight and compact-index bytes used by this launch.
    #[must_use]
    pub fn resident_allocation(self) -> SaltV2ResidentAllocationReceipt {
        self.resident
    }

    /// Persistent encoded-weight and compact-index bytes.
    #[must_use]
    pub fn steady_resident_bytes(self) -> u64 {
        self.resident.steady_resident_bytes()
    }

    /// Per-call selected-row index bytes uploaded to the device.
    #[must_use]
    pub fn row_index_bytes(self) -> u64 {
        self.row_index_bytes
    }

    /// Per-call reconstructed output bytes allocated on the device.
    #[must_use]
    pub fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    /// Dense dequantized weight bytes, always zero.
    #[must_use]
    pub fn dense_weight_bytes(self) -> u64 {
        0
    }

    /// Persistent bytes plus row-index and output allocations live at launch.
    #[must_use]
    pub fn peak_resident_bytes(self) -> u64 {
        self.peak_resident_bytes
    }
}

impl CudaBackend {
    #[cfg(feature = "device-loss-qualification")]
    fn maybe_poison_context_for_qualification(&self) -> Result<(), BackendError> {
        if !take_destructive_context_loss_qualification_request() {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_qualification_poison);
        #[allow(unsafe_code)]
        // SAFETY: qualification kernel has no parameters and exactly one thread.
        // Its intentional `trap` is destructive to this CUDA context, not host
        // memory. Caller must replace the serving process after this returns.
        unsafe { launch.launch(cfg) }.map_err(|error| {
            BackendError::Backend(format!(
                "destructive CUDA context-loss qualification trap did not launch: {error}"
            ))
        })?;
        let failure = match self.stream.synchronize() {
            Ok(()) => {
                return Err(BackendError::Backend(
                    "destructive CUDA context-loss qualification trap returned CUDA success".into(),
                ));
            }
            Err(error) => error,
        };
        if !qualification_fatal_driver_error(&failure) {
            return Err(BackendError::Backend(format!(
                "destructive CUDA context-loss qualification observed non-fatal sync error: {failure}"
            )));
        }
        let follow_up = match self.stream.synchronize() {
            Ok(()) => {
                return Err(BackendError::Backend(
                    "destructive CUDA context-loss qualification context accepted follow-up synchronization"
                        .into(),
                ));
            }
            Err(error) => error,
        };
        if !qualification_fatal_driver_error(&follow_up) {
            return Err(BackendError::Backend(format!(
                "destructive CUDA context-loss qualification follow-up was not sticky: {follow_up}"
            )));
        }
        Err(BackendError::Backend(format!(
            "destructive CUDA context-loss qualification observed sticky driver failure: initial={failure}; follow_up={follow_up}"
        )))
    }

    pub(super) fn validate_salt_v2_resident_context(
        &self,
        tensor: &SaltV2ResidentTensor,
    ) -> Result<(), BackendError> {
        if !self.same_context(&tensor.payload)
            || !self.same_context(&tensor.scales)
            || tensor
                .index_metadata
                .as_ref()
                .is_some_and(|metadata| !self.same_context(metadata))
        {
            return Err(BackendError::InvalidInput(
                "SALT V2 resident tensor belongs to a different CUDA context".into(),
            ));
        }
        Ok(())
    }

    /// Execute the deterministic SALT V2 projection into caller-owned host memory.
    ///
    /// Model runners can reuse the published output slice. Results are downloaded
    /// into private host staging and validated before publication, so `output`
    /// remains unchanged on every error. The encoded tensor remains resident
    /// without a dense shadow; transient device activation/output allocations are
    /// reported by the returned receipt.
    ///
    /// # Errors
    /// Returns the errors documented by [`Self::salt_v2_forward_exact`] and a
    /// [`BackendError::ShapeMismatch`] unless `output` is exactly `[M, N]`.
    pub fn salt_v2_forward_exact_into(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
        output: &mut [f32],
    ) -> Result<SaltV2ForwardReceipt, BackendError> {
        let (receipt, output_elements) = self.salt_v2_forward_preflight(
            tensor,
            activation,
            m,
            Some(output.len()),
            SaltV2ForwardMode::Exact,
        )?;
        let staged =
            self.salt_v2_forward_launch(tensor, activation, m, output_elements, receipt)?;
        output.copy_from_slice(&staged);
        Ok(receipt)
    }

    /// Execute the fast SALT V2 projection into caller-owned host memory.
    ///
    /// As [`Self::salt_v2_forward_exact_into`], but reduced by warp shuffle
    /// rather than by replaying the scalar kernel's addition order, so results
    /// are close to the CPU reference rather than equal to it. The returned
    /// receipt names the kernel that actually ran: a shape the fast kernel
    /// cannot serve answers with the exact image and says
    /// [`SaltV2ForwardMode::FastAliasesExact`].
    ///
    /// # Errors
    /// Returns the errors documented by [`Self::salt_v2_forward_exact_into`].
    pub fn salt_v2_forward_fast_into(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
        output: &mut [f32],
    ) -> Result<SaltV2ForwardReceipt, BackendError> {
        let (receipt, output_elements) = self.salt_v2_forward_preflight(
            tensor,
            activation,
            m,
            Some(output.len()),
            SaltV2ForwardMode::FastWarpReduce,
        )?;
        let staged =
            self.salt_v2_forward_launch(tensor, activation, m, output_elements, receipt)?;
        output.copy_from_slice(&staged);
        Ok(receipt)
    }

    /// Run the multi-row prefill row-stream GEMV on `m` activation rows, for
    /// parity gates. Returns `[m, rows]` outputs.
    ///
    /// # Errors
    /// Rejects a tensor the kernel cannot serve or a wrong activation length, or
    /// returns a driver failure.
    pub fn salt_v2_forward_rows_probe(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, BackendError> {
        self.validate_salt_v2_resident_context(tensor)?;
        let table_bytes =
            salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
                .ok_or_else(|| {
                    BackendError::InvalidInput("multi-row stream needs a row-stream tensor".into())
                })?;
        if m == 0 || activation.len() != m * tensor.columns {
            return Err(BackendError::ShapeMismatch {
                expected: m * tensor.columns,
                got: activation.len(),
            });
        }
        let narrow = |value: usize| {
            u32::try_from(value)
                .map_err(|_| BackendError::InvalidInput("exceeds the u32 kernel ABI".into()))
        };
        let input = self
            .stream
            .clone_htod(activation)
            .map_err(|error| driver_err("upload multi-row probe input", &error))?;
        let output = self
            .stream
            .alloc_zeros::<f32>(m * tensor.rows)
            .map_err(|error| {
                alloc_or_backend("allocate multi-row probe output", &error, m * tensor.rows)
            })?;
        let words = salt_stream_descriptor(
            tensor,
            &self.stream,
            crate::cuda::graph_raw::dptr(&output, &self.stream),
            0,
        )?;
        let descriptors = self
            .stream
            .clone_htod(&words)
            .map_err(|error| driver_err("upload multi-row probe descriptor", &error))?;
        launch_salt_v2_stream_rows_on(
            &self.stream,
            &self.func_salt_v2_stream_rows,
            &descriptors,
            1,
            narrow(tensor.rows)?,
            narrow(tensor.columns)?,
            table_bytes,
            &input,
            narrow(m)?,
        )?;
        self.stream
            .clone_dtoh(&output)
            .map_err(|error| driver_err("read multi-row probe output", &error))
    }

    /// Tensor-core SALT V2 GEMM with host input and output, for gates and probes:
    /// `m` (at most 64) activation rows, `[m, rows]` outputs.
    ///
    /// # Errors
    /// Rejects a tensor the kernel cannot serve (not row-stream shaped, or a row
    /// count that is not a multiple of 16) or a wrong activation length, or
    /// returns a driver failure.
    pub fn salt_v2_forward_mma_probe(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, BackendError> {
        self.salt_v2_mma_probe(
            std::slice::from_ref(tensor),
            activation,
            m,
            SmallRows::Int8,
            0,
        )
        .map(|(output, _)| output)
    }

    /// [`Self::salt_v2_forward_mma_probe`] with the f16 kernel at `m <= 16` too,
    /// for comparing the two.
    ///
    /// # Errors
    /// As [`Self::salt_v2_forward_mma_probe`].
    pub fn salt_v2_forward_mma_f16_probe(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, BackendError> {
        self.salt_v2_mma_probe(
            std::slice::from_ref(tensor),
            activation,
            m,
            SmallRows::F16,
            0,
        )
        .map(|(output, _)| output)
    }

    /// [`Self::salt_v2_forward_mma_probe`] with the v2 int8 kernel
    /// (`TRITIUM_SALT_MMA_SMALL=imma2`) at `m <= 16`, for comparing the two: its
    /// outputs must be bit-identical to the int8 kernel's.
    ///
    /// # Errors
    /// As [`Self::salt_v2_forward_mma_probe`].
    #[doc(hidden)]
    pub fn salt_v2_forward_mma_imma2_probe(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, BackendError> {
        self.salt_v2_mma_probe(
            std::slice::from_ref(tensor),
            activation,
            m,
            SmallRows::Imma2,
            0,
        )
        .map(|(output, _)| output)
    }

    /// Performance probe: the tensor-core GEMM with the small-m kernel `small`
    /// named as `TRITIUM_SALT_MMA_SMALL` spells it (`int8`, `f16` or `imma2`),
    /// timed with device events over `launches` back-to-back launches after one
    /// warm-up launch per copy. A launch is everything one projection costs: the
    /// activation split where the kernel has one, the GEMM and the K-split
    /// reduce. Launch `i` reads `copies[i % copies.len()]`, all of one shape:
    /// copies of the same weights whose total exceeds the L2 cache make every
    /// launch stream its weights from DRAM, as a verification does (each layer
    /// has its own), where a single copy would stay in L2 after the first launch.
    /// Returns the outputs and the mean microseconds per launch.
    ///
    /// # Errors
    /// Rejects an unknown kernel name, `launches == 0`, no copies or copies of
    /// different shapes, else as [`Self::salt_v2_forward_mma_probe`].
    #[doc(hidden)]
    pub fn salt_v2_mma_timing_probe(
        &self,
        copies: &[SaltV2ResidentTensor],
        activation: &[f32],
        m: usize,
        small: &str,
        launches: usize,
    ) -> Result<(Vec<f32>, f64), BackendError> {
        let small = match small {
            "int8" => SmallRows::Int8,
            "f16" => SmallRows::F16,
            "imma2" => SmallRows::Imma2,
            other => {
                return Err(BackendError::InvalidInput(format!(
                    "unknown small-m tensor-core kernel {other:?} (int8, f16 or imma2)"
                )));
            }
        };
        if launches == 0 {
            return Err(BackendError::InvalidInput(
                "a timing probe needs at least one launch".into(),
            ));
        }
        self.salt_v2_mma_probe(copies, activation, m, small, launches)
    }

    /// Run the tensor-core GEMM once per tensor of `copies` (all of one shape),
    /// then, when `launches > 0`, `launches` more times between two timing
    /// events, rotating through the copies; returns the last launch's outputs
    /// and the mean microseconds per timed launch (0 when untimed).
    fn salt_v2_mma_probe(
        &self,
        copies: &[SaltV2ResidentTensor],
        activation: &[f32],
        m: usize,
        small: SmallRows,
        launches: usize,
    ) -> Result<(Vec<f32>, f64), BackendError> {
        let Some(tensor) = copies.first() else {
            return Err(BackendError::InvalidInput(
                "the tensor-core probe needs a tensor".into(),
            ));
        };
        let shape = |t: &SaltV2ResidentTensor| (t.rows, t.columns, t.scale_group_size, t.codec_tag);
        for copy in copies {
            self.validate_salt_v2_resident_context(copy)?;
            if shape(copy) != shape(tensor) {
                return Err(BackendError::InvalidInput(
                    "the tensor-core probe's copies must share one shape".into(),
                ));
            }
        }
        salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
            .ok_or_else(|| {
                BackendError::InvalidInput("the tensor-core GEMM needs a row-stream tensor".into())
            })?;
        if m == 0 || activation.len() != m * tensor.columns {
            return Err(BackendError::ShapeMismatch {
                expected: m * tensor.columns,
                got: activation.len(),
            });
        }
        let narrow = |value: usize| {
            u32::try_from(value)
                .map_err(|_| BackendError::InvalidInput("exceeds the u32 kernel ABI".into()))
        };
        let input = self
            .stream
            .clone_htod(activation)
            .map_err(|error| driver_err("upload tensor-core probe input", &error))?;
        let output = self
            .stream
            .alloc_zeros::<f32>(m * tensor.rows)
            .map_err(|error| {
                alloc_or_backend("allocate tensor-core probe output", &error, m * tensor.rows)
            })?;
        let address = crate::cuda::graph_raw::dptr(&output, &self.stream);
        let descriptors = copies
            .iter()
            .map(|copy| {
                let words = salt_stream_descriptor(copy, &self.stream, address, 0)?;
                self.stream
                    .clone_htod(&words)
                    .map_err(|error| driver_err("upload tensor-core probe descriptor", &error))
            })
            .collect::<Result<Vec<_>, BackendError>>()?;
        let mut scratch = SaltMmaScratch::new(&self.stream, &[(tensor.rows, tensor.columns)])?;
        let (rows, columns, m) = (narrow(tensor.rows)?, narrow(tensor.columns)?, narrow(m)?);
        let launch = |scratch: &mut SaltMmaScratch, descriptor: &CudaSlice<u64>| {
            launch_salt_v2_mma_rows_on(
                &self.stream,
                &self.salt_v2_mma,
                scratch,
                descriptor,
                1,
                rows,
                columns,
                &input,
                m,
                small,
            )
        };
        // One warm-up launch per copy.
        for descriptor in &descriptors {
            launch(&mut scratch, descriptor)?;
        }
        let mut micros = 0.0;
        if launches > 0 {
            let context = self.stream.context();
            let timing = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
            let event = || {
                context
                    .new_event(timing)
                    .map_err(|error| driver_err("tensor-core timing event", &error))
            };
            let (start, end) = (event()?, event()?);
            start
                .record(&self.stream)
                .map_err(|error| driver_err("record tensor-core timing start", &error))?;
            for index in 0..launches {
                launch(&mut scratch, &descriptors[index % descriptors.len()])?;
            }
            end.record(&self.stream)
                .map_err(|error| driver_err("record tensor-core timing end", &error))?;
            self.stream
                .synchronize()
                .map_err(|error| driver_err("tensor-core timing sync", &error))?;
            let millis = start
                .elapsed_ms(&end)
                .map_err(|error| driver_err("tensor-core timing elapsed", &error))?;
            micros = f64::from(millis) * 1000.0 / launches as f64;
        }
        let output = self
            .stream
            .clone_dtoh(&output)
            .map_err(|error| driver_err("read tensor-core probe output", &error))?;
        Ok((output, micros))
    }

    /// A8 row-stream projection with host input and output, for gates and probes.
    ///
    /// Quantizes `activation` on the device to int8 with one scale per 128-wide
    /// group (`q = round_ties_even(x * 127 / absmax)`, scale `absmax / 127`) and runs
    /// the dp4a row-stream GEMV. Returns the output and the device's quantized
    /// activations and scales, so a caller can build an exact reference from the
    /// same inputs the kernel saw. `m` must be 1.
    ///
    /// # Errors
    /// Rejects a tensor the kernel cannot serve or `m != 1`, or returns a driver
    /// failure.
    #[allow(clippy::type_complexity)]
    pub fn salt_v2_forward_a8_probe(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
    ) -> Result<(Vec<f32>, Vec<i8>, Vec<f32>), BackendError> {
        self.validate_salt_v2_resident_context(tensor)?;
        if m != 1 || activation.len() != tensor.columns || !tensor.columns.is_multiple_of(128) {
            return Err(BackendError::ShapeMismatch {
                expected: tensor.columns,
                got: activation.len(),
            });
        }
        let groups = tensor.columns / 128;
        let input = self
            .stream
            .clone_htod(activation)
            .map_err(|error| driver_err("upload A8 probe activation", &error))?;
        let mut quantized = self
            .stream
            .alloc_zeros::<i8>(tensor.columns)
            .map_err(|error| driver_err("allocate A8 probe activations", &error))?;
        let mut scale = self
            .stream
            .alloc_zeros::<f32>(groups)
            .map_err(|error| driver_err("allocate A8 probe scales", &error))?;
        let mut output = self
            .stream
            .alloc_zeros::<f32>(tensor.rows)
            .map_err(|error| driver_err("allocate A8 probe output", &error))?;
        launch_salt_v2_quant_act_on(
            &self.stream,
            &self.func_salt_v2_quant_act,
            &input,
            &mut quantized,
            &mut scale,
            u32::try_from(groups).map_err(|_| {
                BackendError::InvalidInput("A8 probe group count exceeds u32".into())
            })?,
        )?;
        launch_salt_v2_stream_i8_on(
            &self.stream,
            &self.func_salt_v2_stream_i8,
            tensor,
            &quantized,
            &scale,
            &mut output,
        )?;
        let mut host_output = vec![0.0f32; tensor.rows];
        let mut host_quantized = vec![0i8; tensor.columns];
        let mut host_scale = vec![0.0f32; groups];
        self.stream
            .memcpy_dtoh(&output, &mut host_output)
            .map_err(|error| driver_err("read A8 probe output", &error))?;
        self.stream
            .memcpy_dtoh(&quantized, &mut host_quantized)
            .map_err(|error| driver_err("read A8 probe activations", &error))?;
        self.stream
            .memcpy_dtoh(&scale, &mut host_scale)
            .map_err(|error| driver_err("read A8 probe scales", &error))?;
        Ok((host_output, host_quantized, host_scale))
    }

    /// Whether the warp kernels can serve this tensor's geometry.
    ///
    /// Mirrors the launch's own choice, including the tiled opt-in, so the
    /// receipt cannot claim a kernel the launch will not run.
    fn salt_v2_warp_eligible(&self, tensor: &SaltV2ResidentTensor) -> bool {
        let tiled = env_flag_on("TRITIUM_SALT_V2_TILED") && tensor.columns.is_multiple_of(256);
        !tiled && salt_v2_warp_dispatch(tensor.columns, tensor.scale_group_size).is_some()
    }

    pub(super) fn salt_v2_forward_preflight(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
        output_len: Option<usize>,
        mode: SaltV2ForwardMode,
    ) -> Result<(SaltV2ForwardReceipt, usize), BackendError> {
        self.validate_salt_v2_resident_context(tensor)?;
        let activation_elements = m.checked_mul(tensor.columns).ok_or_else(|| {
            BackendError::InvalidInput("SALT V2 activation length overflows usize".into())
        })?;
        if activation.len() != activation_elements {
            return Err(BackendError::ShapeMismatch {
                expected: activation_elements,
                got: activation.len(),
            });
        }
        if let Some((index, value)) = activation
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 activation {index} is non-finite ({:#010x})",
                value.to_bits()
            )));
        }
        let output_elements = m.checked_mul(tensor.rows).ok_or_else(|| {
            BackendError::InvalidInput("SALT V2 output length overflows usize".into())
        })?;
        if let Some(got) = output_len
            && got != output_elements
        {
            return Err(BackendError::ShapeMismatch {
                expected: output_elements,
                got,
            });
        }
        // Label the receipt with the mode that will actually run. The fast kernel
        // is a variant of the warp kernel, so it serves exactly the shapes the
        // warp kernel serves; anything else answers with the exact image, and a
        // receipt that claimed otherwise would be the only record a caller has.
        // The fast entry point takes the best fast kernel the geometry allows:
        // the row-streaming GEMV where it applies (opt out with
        // TRITIUM_SALT_V2_STREAM=0), else the warp kernel's shuffle variant, else
        // the exact image under its own name.
        let resolved = match mode {
            SaltV2ForwardMode::FastWarpReduce => {
                let stream = env_flag_default_on("TRITIUM_SALT_V2_STREAM")
                    && salt_v2_stream_dispatch(
                        tensor.columns,
                        tensor.scale_group_size,
                        tensor.codec_tag,
                    )
                    .is_some();
                if stream {
                    SaltV2ForwardMode::FastRowStream
                } else if self.salt_v2_warp_eligible(tensor) {
                    SaltV2ForwardMode::FastWarpReduce
                } else {
                    SaltV2ForwardMode::FastAliasesExact
                }
            }
            other => other,
        };
        let receipt = SaltV2ForwardReceipt::new(
            resolved,
            tensor.receipt,
            activation_elements,
            output_elements,
        )?;
        Ok((receipt, output_elements))
    }

    pub(super) fn salt_v2_forward_launch(
        &self,
        tensor: &SaltV2ResidentTensor,
        activation: &[f32],
        m: usize,
        output_elements: usize,
        receipt: SaltV2ForwardReceipt,
    ) -> Result<Vec<f32>, BackendError> {
        #[cfg(feature = "device-loss-qualification")]
        self.maybe_poison_context_for_qualification()?;
        if output_elements == 0 {
            return Ok(Vec::new());
        }

        let m_u32 = u32::try_from(m).map_err(|_| {
            BackendError::InvalidInput("SALT V2 batch rows exceed the u32 kernel ABI".into())
        })?;
        let n_u32 = u32::try_from(tensor.rows).map_err(|_| {
            BackendError::InvalidInput("SALT V2 output rows exceed the u32 kernel ABI".into())
        })?;
        let k_u32 = u32::try_from(tensor.columns).map_err(|_| {
            BackendError::InvalidInput("SALT V2 columns exceed the u32 kernel ABI".into())
        })?;
        let tile_count = u32::try_from(tensor.tile_count).map_err(|_| {
            BackendError::InvalidInput("SALT V2 tile count exceeds the u32 kernel ABI".into())
        })?;
        let plane_count = u32::try_from(tensor.plane_count).map_err(|_| {
            BackendError::InvalidInput("SALT V2 plane count exceeds the u32 kernel ABI".into())
        })?;
        let total_outputs = u32::try_from(output_elements).map_err(|_| {
            BackendError::InvalidInput("SALT V2 output elements exceed the u32 launch grid".into())
        })?;
        let payload_bytes = tensor.receipt.payload_bytes();
        let scale_count = tensor.receipt.scale_bytes() / core::mem::size_of::<u16>() as u64;
        let index_metadata = tensor.index_metadata.as_ref().unwrap_or(&tensor.payload);
        let activation_bytes = usize::try_from(receipt.activation_bytes()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 activation bytes exceed host usize".into())
        })?;
        let output_bytes = usize::try_from(receipt.output_bytes()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 output bytes exceed host usize".into())
        })?;

        // Qwen prompt/decode executes hundreds of projections per request. Keep
        // transient activation/output allocations in a small backend-owned pool;
        // this removes repeated device allocation/free synchronization while
        // preserving exact launch and readback semantics.
        let mut workspace = self
            .salt_v2_workspace
            .lock()
            .map_err(|_| BackendError::Backend("SALT V2 workspace mutex poisoned".to_owned()))?;
        let mut d_activation = workspace
            .take(&self.stream, activation.len())
            .map_err(|error| {
                alloc_or_backend("allocate SALT V2 activation", &error, activation_bytes)
            })?;
        self.stream
            .memcpy_htod(activation, &mut d_activation)
            .map_err(|error| driver_err("upload SALT V2 activation", &error))?;
        let mut d_output = workspace
            .take(&self.stream, output_elements)
            .map_err(|error| alloc_or_backend("allocate SALT V2 output", &error, output_bytes))?;
        if receipt.mode() == SaltV2ForwardMode::FastRowStream {
            let table_bytes =
                salt_v2_stream_dispatch(tensor.columns, tensor.scale_group_size, tensor.codec_tag)
                    .ok_or_else(|| {
                        BackendError::InvalidInput(
                            "SALT V2 row-stream receipt on a tensor the kernel cannot serve".into(),
                        )
                    })?;
            let cfg = LaunchConfig {
                grid_dim: (total_outputs.div_ceil(SALT_V2_STREAM_WARPS), 1, 1),
                block_dim: (SALT_V2_STREAM_WARPS * 32, 1, 1),
                shared_mem_bytes: SALT_V2_B3_TABLE_BYTES + table_bytes * SALT_V2_STREAM_WARPS,
            };
            let mut launch = self.stream.launch_builder(&self.func_salt_v2_stream);
            launch
                .arg(&d_activation)
                .arg(&tensor.payload)
                .arg(&tensor.scales)
                .arg(index_metadata)
                .arg(&mut d_output)
                .arg(&m_u32)
                .arg(&n_u32)
                .arg(&k_u32)
                .arg(&tile_count)
                .arg(&plane_count)
                .arg(&tensor.allocation_map_bytes)
                .arg(&tensor.rank_prefix_count)
                .arg(&tensor.terminal_map_value)
                .arg(&table_bytes);
            // SAFETY: as for the other SALT V2 kernels -- validated resident
            // handle, checked operand lengths, one write per `[M, N]` element.
            // The kernel reads whole 52-byte B3 plane-tiles as aligned words,
            // which the eligibility check guarantees.
            #[allow(unsafe_code)]
            unsafe {
                launch
                    .launch(cfg)
                    .map_err(|error| driver_err("launch SALT V2 row-stream forward", &error))?;
            }
        } else {
            // Qwen's hidden/intermediate widths are 256-aligned. For those
            // matrices, stage each activation tile once per output-row block;
            // irregular shapes retain scalar exact dispatch.
            // Experimental until a broad shape sweep proves a win. The current
            // 4090 benchmark favors scalar dispatch for short prompts; keep this
            // opt-in so production latency never regresses by default.
            let use_tiled =
                env_flag_on("TRITIUM_SALT_V2_TILED") && tensor.columns.is_multiple_of(256);

            // Warp-per-row dispatch; see `salt_v2_warp_dispatch`.
            let warp_dispatch = salt_v2_warp_dispatch(tensor.columns, tensor.scale_group_size);
            let (warp_groups_per_row, warps_per_block, warp_slot_bytes) =
                warp_dispatch.unwrap_or((0, 0, 0));
            let use_warp = !use_tiled && warps_per_block > 0;
            let warp_groups_u32 = warp_groups_per_row;
            // The fast kernel is a variant of the warp kernel, so it serves exactly
            // the shapes the warp kernel serves. Anything else keeps the exact
            // image, and the receipt already says `FastAliasesExact` for that.
            let use_fast = use_warp && receipt.mode() == SaltV2ForwardMode::FastWarpReduce;

            let (grid_x, grid_y, block_x, shared_mem_bytes) = if use_warp {
                (
                    total_outputs.div_ceil(warps_per_block),
                    1,
                    warps_per_block * 32,
                    // The fast kernel keeps no contribution slots; only the table.
                    if use_fast {
                        SALT_V2_B3_TABLE_BYTES
                    } else {
                        SALT_V2_B3_TABLE_BYTES + warp_slot_bytes * warps_per_block
                    },
                )
            } else if use_tiled {
                (
                    n_u32.div_ceil(SALT_V2_TILED_THREADS),
                    m_u32,
                    SALT_V2_TILED_THREADS,
                    256 * core::mem::size_of::<f32>() as u32,
                )
            } else {
                (
                    total_outputs.div_ceil(THREADS_PER_BLOCK),
                    1,
                    THREADS_PER_BLOCK,
                    0,
                )
            };
            let cfg = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes,
            };
            let kernel = if use_fast {
                &self.func_salt_v2_warp_fast
            } else if use_warp {
                &self.func_salt_v2_warp
            } else if use_tiled {
                &self.func_salt_v2_tiled
            } else {
                &self.func_salt_v2_exact
            };
            let mut launch = self.stream.launch_builder(kernel);
            launch
                .arg(&d_activation)
                .arg(&tensor.payload)
                .arg(&tensor.scales)
                .arg(index_metadata)
                .arg(&mut d_output)
                .arg(&m_u32)
                .arg(&n_u32)
                .arg(&k_u32)
                .arg(&tensor.codec_tag)
                .arg(&tensor.scale_group_size)
                .arg(&tile_count)
                .arg(&plane_count)
                .arg(&payload_bytes)
                .arg(&scale_count)
                .arg(&tensor.allocation_map_bytes)
                .arg(&tensor.rank_prefix_count)
                .arg(&tensor.terminal_map_value);
            // Only the warp kernel takes the group count; the other two derive their
            // own geometry from `k`.
            if use_warp {
                launch.arg(&warp_groups_u32);
            }
            // SAFETY: the private handle owns codec payload/scales/index metadata
            // validated at upload. Input/output lengths and every scalar ABI bound
            // are checked above, and the kernel writes each `[M, N]` element once.
            #[allow(unsafe_code)]
            unsafe {
                launch
                    .launch(cfg)
                    .map_err(|error| driver_err("launch SALT V2 exact forward", &error))?;
            }
        }
        let mut staged = Vec::new();
        staged.try_reserve_exact(output_elements).map_err(|error| {
            BackendError::Backend(format!(
                "allocate SALT V2 host output staging for {output_elements} f32 values: {error}"
            ))
        })?;
        staged.resize(output_elements, 0.0f32);
        {
            let d_output_view = d_output.slice(..output_elements);
            self.stream
                .memcpy_dtoh(&d_output_view, &mut staged)
                .map_err(|error| driver_err("download SALT V2 output", &error))?;
        }
        workspace.put(d_activation);
        workspace.put(d_output);
        if let Some((index, value)) = staged
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 output {index} is non-finite ({:#010x})",
                value.to_bits()
            )));
        }
        Ok(staged)
    }

    /// Reconstruct selected semantic rows into caller-owned host memory.
    ///
    /// `rows` is ordered and may contain duplicates, matching token-embedding
    /// gather semantics. The kernel reads D2/B3/S34 payloads and declared-group scales
    /// directly. It never creates or retains the full dense table. Private host
    /// staging makes publication transactional: `output` is unchanged on error.
    ///
    /// # Errors
    /// Rejects an output length other than `rows.len() * tensor.columns()`, any
    /// row outside `[0, tensor.rows())`, a foreign CUDA context, launch-bound
    /// overflow, non-finite reconstructed output, or a CUDA driver failure.
    pub fn salt_v2_gather_rows(
        &self,
        tensor: &SaltV2ResidentTensor,
        rows: &[u32],
        output: &mut [f32],
    ) -> Result<SaltV2GatherReceipt, BackendError> {
        #[cfg(feature = "device-loss-qualification")]
        self.maybe_poison_context_for_qualification()?;
        self.validate_salt_v2_resident_context(tensor)?;
        let output_elements = rows.len().checked_mul(tensor.columns).ok_or_else(|| {
            BackendError::InvalidInput("SALT V2 gather output length overflows usize".into())
        })?;
        if output.len() != output_elements {
            return Err(BackendError::ShapeMismatch {
                expected: output_elements,
                got: output.len(),
            });
        }
        if let Some((selection, row)) = rows
            .iter()
            .copied()
            .enumerate()
            .find(|(_, row)| *row as u64 >= tensor.rows as u64)
        {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 gather row {selection} is {row}, but the tensor has {} rows",
                tensor.rows
            )));
        }
        let receipt = SaltV2GatherReceipt::new(tensor.receipt, rows.len(), output_elements)?;
        if output_elements == 0 {
            return Ok(receipt);
        }

        let selected_rows = u32::try_from(rows.len()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 selected row count exceeds the u32 ABI".into())
        })?;
        let n_u32 = u32::try_from(tensor.rows).map_err(|_| {
            BackendError::InvalidInput("SALT V2 row count exceeds the u32 kernel ABI".into())
        })?;
        let k_u32 = u32::try_from(tensor.columns).map_err(|_| {
            BackendError::InvalidInput("SALT V2 columns exceed the u32 kernel ABI".into())
        })?;
        let tile_count = u32::try_from(tensor.tile_count).map_err(|_| {
            BackendError::InvalidInput("SALT V2 tile count exceeds the u32 kernel ABI".into())
        })?;
        let plane_count = u32::try_from(tensor.plane_count).map_err(|_| {
            BackendError::InvalidInput("SALT V2 plane count exceeds the u32 kernel ABI".into())
        })?;
        let total_outputs = u32::try_from(output_elements).map_err(|_| {
            BackendError::InvalidInput(
                "SALT V2 gather output elements exceed the u32 launch grid".into(),
            )
        })?;
        let payload_bytes = tensor.receipt.payload_bytes();
        let scale_count = tensor.receipt.scale_bytes() / core::mem::size_of::<u16>() as u64;
        let index_metadata = tensor.index_metadata.as_ref().unwrap_or(&tensor.payload);
        let row_index_bytes = usize::try_from(receipt.row_index_bytes()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 row-index bytes exceed host usize".into())
        })?;
        let output_bytes = usize::try_from(receipt.output_bytes()).map_err(|_| {
            BackendError::InvalidInput("SALT V2 gather output bytes exceed host usize".into())
        })?;

        let d_rows = self.stream.clone_htod(rows).map_err(|error| {
            alloc_or_backend("upload SALT V2 row indices", &error, row_index_bytes)
        })?;
        let mut d_output = self
            .stream
            .alloc_zeros::<f32>(output_elements)
            .map_err(|error| {
                alloc_or_backend("allocate SALT V2 gather output", &error, output_bytes)
            })?;
        let cfg = LaunchConfig {
            grid_dim: (total_outputs.div_ceil(THREADS_PER_BLOCK), 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.func_salt_v2_gather);
        launch
            .arg(&tensor.payload)
            .arg(&tensor.scales)
            .arg(index_metadata)
            .arg(&d_rows)
            .arg(&mut d_output)
            .arg(&selected_rows)
            .arg(&n_u32)
            .arg(&k_u32)
            .arg(&tensor.codec_tag)
            .arg(&tensor.scale_group_size)
            .arg(&tile_count)
            .arg(&plane_count)
            .arg(&payload_bytes)
            .arg(&scale_count)
            .arg(&tensor.allocation_map_bytes)
            .arg(&tensor.rank_prefix_count)
            .arg(&tensor.terminal_map_value);
        // SAFETY: row IDs are bounds-checked before upload; the private handle
        // owns validated payload/scales/index metadata, output is exactly
        // `selected_rows * K`, and every scalar matches the kernel's u32/u64 ABI.
        #[allow(unsafe_code)]
        unsafe {
            launch
                .launch(cfg)
                .map_err(|error| driver_err("launch SALT V2 row gather", &error))?;
        }
        let mut staged = vec![0.0f32; output_elements];
        self.stream
            .memcpy_dtoh(&d_output, &mut staged)
            .map_err(|error| driver_err("download SALT V2 gathered rows", &error))?;
        if let Some((index, value)) = staged
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(BackendError::InvalidInput(format!(
                "SALT V2 gathered output {index} is non-finite ({:#010x})",
                value.to_bits()
            )));
        }
        output.copy_from_slice(&staged);
        Ok(receipt)
    }
}

#[cfg(test)]
mod fragment_tests {
    use super::{SALT_V2_IMMA2_TILE_META_WORDS, SALT_V2_IMMA2_TILE_WORDS, SmallRows};

    #[test]
    fn prepared_dispatch_is_specific_to_the_ada_bundle() {
        assert_eq!(SmallRows::for_image((8, 9)), SmallRows::Imma2);
        for floor in [(7, 5), (8, 0)] {
            assert_eq!(SmallRows::for_image(floor), SmallRows::Int8);
        }
    }

    #[test]
    fn producer_and_consumer_cover_each_fragment_exactly_once() {
        let mut owner = [usize::MAX; SALT_V2_IMMA2_TILE_WORDS];
        let mut used = [false; SALT_V2_IMMA2_TILE_META_WORDS];
        for row in 0..16 {
            for group in 0..2 {
                assert!(!std::mem::replace(&mut used[row * 2 + group], true));
                for lane in 0..32 {
                    for limb in 0..3 {
                        let pair = (row % 8 * 4 + lane % 4) * 2;
                        let at = (2 * (row / 8) + group) * 768
                            + (lane / 8) * 192
                            + pair
                            + (lane / 4) % 2
                            + limb * 64;
                        let expected = (row * 64 + group * 32 + lane) * 3 + limb;
                        assert_eq!(std::mem::replace(&mut owner[at], expected), usize::MAX);
                    }
                }
            }
        }
        assert!(used.into_iter().all(|b| b));
        for batch in 0..2 {
            for group in 0..2 {
                for step in 0..4 {
                    for limb in 0..3 {
                        for lane in 0..32 {
                            let at = batch * 1536 + group * 768 + step * 192 + limb * 64 + lane * 2;
                            let row = batch * 8 + lane / 4;
                            for h in 0..2 {
                                let col = group * 128 + step * 32 + h * 16 + lane % 4 * 4;
                                assert_eq!(owner[at + h], (row * 64 + col / 4) * 3 + limb);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rank_chunk_arithmetic_includes_empty_tiles() {
        for value in 0u32..=255 {
            let code = value ^ 0x55 ^ ((value & 0x55) << 1);
            let total = (code & 0x55).count_ones() + 2 * (code & 0xaa).count_ones();
            let reference = (0..4).map(|i| ((value >> (2 * i)) + 1) & 3).sum::<u32>();
            assert_eq!(total, reference);
        }
    }
}

#[cfg(test)]
mod warp_dispatch_tests {
    use super::salt_v2_warp_dispatch;

    #[test]
    fn the_warp_parity_gate_actually_reaches_the_warp_kernel() {
        // `tests/salt_v2_warp.rs` builds a 512-column, 64-group tensor. If this
        // shape were ineligible that file would silently be testing the scalar
        // kernel a second time and asserting nothing about the warp kernel.
        let (groups, warps, slot_bytes) =
            salt_v2_warp_dispatch(512, 64).expect("512 columns at group 64 must use the warp path");
        assert_eq!(groups, 8);
        assert_eq!(slot_bytes, 8 * 3 * 4);
        assert_eq!(warps, super::SALT_V2_WARP_MAX_WARPS);
    }

    #[test]
    fn shapes_that_straddle_a_tile_stay_on_the_scalar_kernel() {
        // 576 is the width the other SALT tests use: 2.25 allocation tiles, so a
        // row's groups do not start at `i * scale_group_size` and the warp
        // kernel's precondition fails.
        assert!(salt_v2_warp_dispatch(576, 64).is_none());
        // A scale group that does not divide a 256-coefficient tile.
        assert!(salt_v2_warp_dispatch(512, 96).is_none());
        // Degenerate widths.
        assert!(salt_v2_warp_dispatch(512, 0).is_none());
        assert!(salt_v2_warp_dispatch(0, 64).is_none());
    }

    #[test]
    fn a_row_too_wide_for_one_warps_slots_falls_back() {
        // Slots are 3 floats per group, and the block-wide B3 digit table takes
        // 512 B off the 48 KiB before any warp gets a share: 48640 / 12 = 4053
        // groups. A width must also be a whole number of 256-coefficient tiles,
        // which at group 64 means a multiple of 4 groups, so 4052 fits and the
        // next admissible width, 4056, does not.
        assert!(salt_v2_warp_dispatch(4052 * 64, 64).is_some());
        assert!(salt_v2_warp_dispatch(4056 * 64, 64).is_none());
    }
}
