//! QSA selection kernels run alone: `#[doc(hidden)]` parity probes for tests
//! against the host reference (`tritium-nn`'s `qwen4_qsa_block_scores`,
//! `qwen4_qsa_select` and `Qwen4QsaIndexer`). Each call loads the module,
//! uploads its inputs, launches the kernels with the executor's launch shapes and
//! reads the result back. Nothing here is on the executor's path.

use super::*;

/// `ctrl` for a QSA probe: row `t`'s position at `4 t`, each with at most
/// `blocks` complete blocks.
fn qsa_probe_ctrl(
    positions: &[usize],
    ratio: usize,
    blocks: usize,
) -> Result<Vec<i32>, BackendError> {
    let mut ctrl = vec![0i32; positions.len() * 4];
    for (row, &position) in positions.iter().enumerate() {
        if (position + 1) / ratio > blocks {
            return Err(invalid(format!(
                "Qwen4 QSA probe position {position} has more complete blocks than the {blocks} \
                 given"
            )));
        }
        ctrl[4 * row] = to_i32(position, "QSA probe position")?;
    }
    Ok(ctrl)
}

impl CudaBackend {
    fn qwen4_qsa_probe_kernel(
        &self,
        name: &str,
    ) -> Result<(Arc<CudaModule>, CudaFunction), BackendError> {
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(QWEN4_RESIDENT_PTX))
            .map_err(|error| driver_err("load qwen4_resident ptx", &error))?;
        let function = module
            .load_function(name)
            .map_err(|error| driver_err("resolve resident Qwen4 kernel", &error))?;
        Ok((module, function))
    }

    /// `q4r_qsa_scores_rows` alone: the block scores of query rows at token
    /// `positions` (`query`: `[m, heads * head_dim]`, normed and rotated) against
    /// the pooled block keys `blocks` (`[n, head_dim]`), as `[m, n]`. The kernel
    /// skips a row whose complete blocks fit the budget and the columns past a
    /// row's complete blocks; those stay 0.
    ///
    /// # Errors
    /// Inconsistent shapes, a position with more than `n` complete blocks, or a
    /// driver failure.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_qsa_scores_probe(
        &self,
        query: &[f32],
        blocks: &[f32],
        positions: &[usize],
        heads: usize,
        head_dim: usize,
        budget: usize,
        compress_ratio: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let m = positions.len();
        if m == 0
            || heads == 0
            || head_dim == 0
            || compress_ratio == 0
            || budget == 0
            || !budget.is_multiple_of(compress_ratio)
            || query.len() != m * heads * head_dim
            || blocks.is_empty()
            || !blocks.len().is_multiple_of(head_dim)
            || heads * head_dim * 4 > QSA_SHARED_LIMIT
        {
            return Err(invalid("Qwen4 QSA score probe shapes are inconsistent"));
        }
        let n = blocks.len() / head_dim;
        let ctrl = qsa_probe_ctrl(positions, compress_ratio, n)?;
        let (_module, function) = self.qwen4_qsa_probe_kernel("q4r_qsa_scores_rows")?;
        let stream = &self.stream;
        let upload = |values: &[f32], name: &str| {
            stream
                .clone_htod(values)
                .map_err(|error| driver_err(name, &error))
        };
        let query_device = upload(query, "upload Qwen4 QSA probe query")?;
        let blocks_device = upload(blocks, "upload Qwen4 QSA probe blocks")?;
        let ctrl_device = stream
            .clone_htod(&ctrl)
            .map_err(|error| driver_err("upload Qwen4 QSA probe ctrl", &error))?;
        let scores_device = stream
            .alloc_zeros::<f32>(m * n)
            .map_err(|error| driver_err("allocate Qwen4 QSA probe scores", &error))?;
        let grid = to_u32(
            n.div_ceil(QSA_SCORE_THREADS as usize / 32)
                .clamp(1, QSA_SCORE_BLOCKS),
            "QSA score blocks",
        )?;
        Op::Launch {
            function: function.cu_function(),
            grid: (grid, to_u32(m, "QSA probe rows")?, 1),
            block: (QSA_SCORE_THREADS, 1, 1),
            shared: to_u32(heads * head_dim * 4, "QSA query bytes")?,
            args: vec![
                Arg::Ptr(dptr(&query_device, stream)),
                Arg::Ptr(dptr(&blocks_device, stream)),
                Arg::Ptr(dptr(&scores_device, stream)),
                Arg::Ptr(dptr(&ctrl_device, stream)),
                Arg::I32(to_i32(heads, "QSA heads")?),
                Arg::I32(to_i32(head_dim, "QSA head dim")?),
                Arg::I32(to_i32(compress_ratio, "QSA compress ratio")?),
                Arg::I32(to_i32(budget / compress_ratio, "QSA block budget")?),
                Arg::I32(to_i32(n, "QSA score stride")?),
                Arg::F32((head_dim as f32).sqrt()),
            ],
            phase: Qwen4ResidentPhase::AttentionCore,
        }
        .run(stream.cu_stream())?;
        let mut scores = vec![0.0f32; m * n];
        stream
            .memcpy_dtoh(&scores_device, &mut scores)
            .map_err(|error| driver_err("read Qwen4 QSA probe scores", &error))?;
        Ok(scores)
    }

    /// The indexer kernels the executor runs after `index_qk_proj`
    /// (`q4r_qsa_query_rows`, `q4r_qsa_compress_rows`, `q4r_qsa_tail_rows`,
    /// `q4r_qsa_scores_rows`, `q4r_qsa_topk_rows`), with the executor's launch
    /// shapes, over a whole sequence fed in `chunks` (a prefill chunk or a
    /// one-row decode step each; the pooled block keys and the unfinished
    /// block's raw keys persist between them). `qk` is the projection output,
    /// `[tokens, (heads + 1) * head_dim]`, token `i` at position `i`. Returns every
    /// token's block scores (`[tokens, tokens / compress_ratio]`, 0 for a row
    /// that selects every token and past a row's complete blocks) and its
    /// selected tokens (empty for a row that selects every token).
    ///
    /// # Errors
    /// Inconsistent shapes or chunks, an indexer geometry the kernels cannot
    /// run, or a driver failure.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn qwen4_qsa_indexer_probe(
        &self,
        qk: &[f32],
        qsa: &Qwen4ResidentQsaSpec<'_>,
        indexer: &Qwen4ResidentIndexerSpec<'_>,
        rotary_dim: usize,
        rope_theta: f32,
        eps: f32,
        chunks: &[usize],
    ) -> Result<(Vec<f32>, Vec<Vec<i32>>), BackendError> {
        let (heads, d, ratio) = (qsa.heads, qsa.head_dim, qsa.compress_ratio);
        let qk_width = (heads + 1) * d;
        let tokens = chunks.iter().sum::<usize>();
        if heads == 0
            || d == 0
            || !d.is_multiple_of(32)
            || d > 1024
            || ratio == 0
            || qsa.budget == 0
            || !qsa.budget.is_multiple_of(ratio)
            || rotary_dim == 0
            || !rotary_dim.is_multiple_of(2)
            || rotary_dim > d
            || heads * d * 4 > QSA_SHARED_LIMIT
            || tokens < ratio
            || qk.len() != tokens * qk_width
            || chunks.contains(&0)
            || indexer.q_norm.len() != d
            || indexer.k_norm.len() != d
        {
            return Err(invalid("Qwen4 QSA indexer probe shapes are inconsistent"));
        }
        let max_blocks = tokens / ratio;
        let block_budget = qsa.block_budget();
        let stride = qsa.max_selected();
        let (module, query_kernel) = self.qwen4_qsa_probe_kernel("q4r_qsa_query_rows")?;
        let resolve = |name: &str| {
            module
                .load_function(name)
                .map_err(|error| driver_err("resolve resident Qwen4 kernel", &error))
        };
        let compress_kernel = resolve("q4r_qsa_compress_rows")?;
        let tail_kernel = resolve("q4r_qsa_tail_rows")?;
        let scores_kernel = resolve("q4r_qsa_scores_rows")?;
        let topk_kernel = resolve("q4r_qsa_topk_rows")?;
        let stream = &self.stream;
        let upload = |values: &[f32], name: &str| {
            stream
                .clone_htod(values)
                .map_err(|error| driver_err(name, &error))
        };
        let zeros = |len: usize, name: &str| {
            stream
                .alloc_zeros::<f32>(len.max(1))
                .map_err(|error| driver_err(name, &error))
        };
        let half = rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|lane| 1.0 / rope_theta.powf((2 * lane) as f32 / rotary_dim as f32))
            .collect();
        let inv_freq = upload(&inv_freq, "upload Qwen4 QSA probe RoPE frequencies")?;
        let q_norm = upload(indexer.q_norm, "upload Qwen4 QSA probe q_layernorm")?;
        let k_norm = upload(indexer.k_norm, "upload Qwen4 QSA probe k_layernorm")?;
        let blocks = zeros(max_blocks * d, "allocate Qwen4 QSA probe block keys")?;
        let tail = zeros(ratio * d, "allocate Qwen4 QSA probe tail keys")?;
        let lanes = to_u32(d, "QSA head dim")?;
        let int = |value: usize, name: &str| to_i32(value, name).map(Arg::I32);
        let score_grid = to_u32(
            max_blocks
                .div_ceil(QSA_SCORE_THREADS as usize / 32)
                .clamp(1, QSA_SCORE_BLOCKS),
            "QSA score blocks",
        )?;

        let mut scores = Vec::with_capacity(tokens * max_blocks);
        let mut selections = Vec::with_capacity(tokens);
        let mut start = 0usize;
        for &m in chunks {
            let ctrl: Vec<i32> = (start..start + m)
                .map(|position| to_i32(position, "QSA probe position"))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flat_map(|position| [position, 0, 0, 0])
                .collect();
            let ctrl = stream
                .clone_htod(&ctrl)
                .map_err(|error| driver_err("upload Qwen4 QSA probe ctrl", &error))?;
            let qk_chunk = upload(
                &qk[start * qk_width..(start + m) * qk_width],
                "upload Qwen4 QSA probe qk",
            )?;
            let query = zeros(m * heads * d, "allocate Qwen4 QSA probe query")?;
            let chunk_scores = zeros(m * max_blocks, "allocate Qwen4 QSA probe scores")?;
            let selected = stream
                .alloc_zeros::<i32>(m * stride)
                .map_err(|error| driver_err("allocate Qwen4 QSA probe selection", &error))?;
            let rows = to_u32(m, "QSA probe rows")?;
            let ptr = |buffer: &CudaSlice<f32>| Arg::Ptr(dptr(buffer, stream));
            let ops = [
                Op::Launch {
                    function: query_kernel.cu_function(),
                    grid: (to_u32(heads, "QSA heads")?, rows, 1),
                    block: (lanes, 1, 1),
                    shared: lanes * 4,
                    args: vec![
                        ptr(&qk_chunk),
                        ptr(&q_norm),
                        ptr(&inv_freq),
                        ptr(&query),
                        Arg::Ptr(dptr(&ctrl, stream)),
                        int(heads, "QSA heads")?,
                        int(d, "QSA head dim")?,
                        int(rotary_dim, "rotary dim")?,
                        Arg::F32(eps),
                    ],
                    phase: Qwen4ResidentPhase::AttentionCore,
                },
                Op::Launch {
                    function: compress_kernel.cu_function(),
                    grid: (rows, 1, 1),
                    block: (lanes, 1, 1),
                    shared: lanes * 4,
                    args: vec![
                        ptr(&qk_chunk),
                        ptr(&k_norm),
                        ptr(&inv_freq),
                        ptr(&tail),
                        ptr(&blocks),
                        Arg::Ptr(dptr(&ctrl, stream)),
                        int(heads, "QSA heads")?,
                        int(d, "QSA head dim")?,
                        int(rotary_dim, "rotary dim")?,
                        int(ratio, "QSA compress ratio")?,
                        Arg::F32(eps),
                    ],
                    phase: Qwen4ResidentPhase::AttentionCore,
                },
                Op::Launch {
                    function: tail_kernel.cu_function(),
                    grid: (rows, 1, 1),
                    block: (lanes, 1, 1),
                    shared: 0,
                    args: vec![
                        ptr(&qk_chunk),
                        ptr(&tail),
                        Arg::Ptr(dptr(&ctrl, stream)),
                        int(m, "QSA probe rows")?,
                        int(heads, "QSA heads")?,
                        int(d, "QSA head dim")?,
                        int(ratio, "QSA compress ratio")?,
                    ],
                    phase: Qwen4ResidentPhase::AttentionCore,
                },
                Op::Launch {
                    function: scores_kernel.cu_function(),
                    grid: (score_grid, rows, 1),
                    block: (QSA_SCORE_THREADS, 1, 1),
                    shared: to_u32(heads * d * 4, "QSA query bytes")?,
                    args: vec![
                        ptr(&query),
                        ptr(&blocks),
                        ptr(&chunk_scores),
                        Arg::Ptr(dptr(&ctrl, stream)),
                        int(heads, "QSA heads")?,
                        int(d, "QSA head dim")?,
                        int(ratio, "QSA compress ratio")?,
                        int(block_budget, "QSA block budget")?,
                        int(max_blocks, "QSA score stride")?,
                        Arg::F32((d as f32).sqrt()),
                    ],
                    phase: Qwen4ResidentPhase::AttentionCore,
                },
                Op::Launch {
                    function: topk_kernel.cu_function(),
                    grid: (rows, 1, 1),
                    block: (QSA_TOPK_THREADS, 1, 1),
                    shared: 0,
                    args: vec![
                        ptr(&chunk_scores),
                        Arg::Ptr(dptr(&selected, stream)),
                        Arg::Ptr(dptr(&ctrl, stream)),
                        int(ratio, "QSA compress ratio")?,
                        int(block_budget, "QSA block budget")?,
                        int(max_blocks, "QSA score stride")?,
                        int(stride, "QSA selection stride")?,
                    ],
                    phase: Qwen4ResidentPhase::AttentionCore,
                },
            ];
            let raw = stream.cu_stream();
            for op in &ops {
                op.run(raw)?;
            }
            let mut chunk_out = vec![0.0f32; m * max_blocks];
            stream
                .memcpy_dtoh(&chunk_scores, &mut chunk_out)
                .map_err(|error| driver_err("read Qwen4 QSA probe scores", &error))?;
            scores.extend(chunk_out);
            let mut chunk_selected = vec![0i32; m * stride];
            stream
                .memcpy_dtoh(&selected, &mut chunk_selected)
                .map_err(|error| driver_err("read Qwen4 QSA probe selection", &error))?;
            for (row, position) in chunk_selected.chunks_exact(stride).zip(start..start + m) {
                selections.push(if (position + 1) / ratio <= block_budget {
                    Vec::new()
                } else {
                    row[..qsa.budget + (position + 1) % ratio].to_vec()
                });
            }
            start += m;
        }
        Ok((scores, selections))
    }

    /// `q4r_qsa_topk_rows` alone: each row's selected token indices from its
    /// block scores (`scores`: `[m, n]`, row `t` for token `positions[t]`, every
    /// score `>= 0` or NaN, as the score kernel writes them). The kernel skips a
    /// row whose complete blocks fit the budget (it selects every token); its
    /// entry is empty.
    ///
    /// # Errors
    /// Inconsistent shapes, a position with more than `n` complete blocks, or a
    /// driver failure.
    #[doc(hidden)]
    pub fn qwen4_qsa_topk_probe(
        &self,
        scores: &[f32],
        positions: &[usize],
        budget: usize,
        compress_ratio: usize,
    ) -> Result<Vec<Vec<i32>>, BackendError> {
        let m = positions.len();
        if m == 0
            || compress_ratio == 0
            || budget == 0
            || !budget.is_multiple_of(compress_ratio)
            || scores.is_empty()
            || !scores.len().is_multiple_of(m)
        {
            return Err(invalid("Qwen4 QSA top-k probe shapes are inconsistent"));
        }
        let n = scores.len() / m;
        let ctrl = qsa_probe_ctrl(positions, compress_ratio, n)?;
        let block_budget = budget / compress_ratio;
        let stride = budget + compress_ratio - 1;
        let (_module, function) = self.qwen4_qsa_probe_kernel("q4r_qsa_topk_rows")?;
        let stream = &self.stream;
        let scores_device = stream
            .clone_htod(scores)
            .map_err(|error| driver_err("upload Qwen4 QSA probe scores", &error))?;
        let ctrl_device = stream
            .clone_htod(&ctrl)
            .map_err(|error| driver_err("upload Qwen4 QSA probe ctrl", &error))?;
        let selected_device = stream
            .alloc_zeros::<i32>(m * stride)
            .map_err(|error| driver_err("allocate Qwen4 QSA probe selection", &error))?;
        Op::Launch {
            function: function.cu_function(),
            grid: (to_u32(m, "QSA probe rows")?, 1, 1),
            block: (QSA_TOPK_THREADS, 1, 1),
            shared: 0,
            args: vec![
                Arg::Ptr(dptr(&scores_device, stream)),
                Arg::Ptr(dptr(&selected_device, stream)),
                Arg::Ptr(dptr(&ctrl_device, stream)),
                Arg::I32(to_i32(compress_ratio, "QSA compress ratio")?),
                Arg::I32(to_i32(block_budget, "QSA block budget")?),
                Arg::I32(to_i32(n, "QSA score stride")?),
                Arg::I32(to_i32(stride, "QSA selection stride")?),
            ],
            phase: Qwen4ResidentPhase::AttentionCore,
        }
        .run(stream.cu_stream())?;
        let mut selected = vec![0i32; m * stride];
        stream
            .memcpy_dtoh(&selected_device, &mut selected)
            .map_err(|error| driver_err("read Qwen4 QSA probe selection", &error))?;
        Ok(positions
            .iter()
            .zip(selected.chunks_exact(stride))
            .map(|(&position, row)| {
                if (position + 1) / compress_ratio <= block_budget {
                    Vec::new()
                } else {
                    row[..budget + (position + 1) % compress_ratio].to_vec()
                }
            })
            .collect())
    }
}
