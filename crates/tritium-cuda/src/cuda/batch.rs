//! M=N continuous-batching decode: KV adoption, the batched step,
//! mdecode split kernels and the batched capture/replay graphs
//! (P2a split: move-only from `cuda/mod.rs`; same `impl CudaDecodeModel`,
//! continued in a sibling module — field/parent-method access unchanged).

use super::*;

impl CudaDecodeModel {
    // Wait only on cancellation, never at an ordinary checkpoint. Both owned
    // streams may produce batch data; driver errors cannot become `None`.
    fn batch_decode_cancelled(&self, query: &dyn Fn() -> bool) -> Result<bool, BackendError> {
        if !query() {
            return Ok(false);
        }
        self.stream
            .synchronize()
            .map_err(|e| driver_err("batch decode cancel working sync", &e))?;
        self.cap_stream
            .synchronize()
            .map_err(|e| driver_err("batch decode cancel capture sync", &e))?;
        Ok(true)
    }

    /// Debug/test access: dtoh one K row of a batch slot (raw element bytes —
    /// f32 or, on the f16 rung, __half).
    #[doc(hidden)]
    pub fn debug_batch_kv_row(
        &self,
        batch: &BatchKv,
        li: usize,
        row_slot: usize,
        row: usize,
        v: bool,
    ) -> Result<Vec<u8>, BackendError> {
        let rb = self.kv_width * batch.kv_elem;
        let off = match batch.pages.as_ref() {
            None => (row_slot * batch.max_ctx + row) * rb,
            Some(pg) => {
                let page = pg.table[row_slot * pg.tstride + row / KV_PAGE_TOKENS];
                if page < 0 {
                    return Err(BackendError::InvalidInput(format!(
                        "debug_batch_kv_row: slot {row_slot} token {row} unmapped"
                    )));
                }
                (page as usize * KV_PAGE_TOKENS + row % KV_PAGE_TOKENS) * rb
            }
        };
        let arena = if v { &batch.kv_v[li] } else { &batch.kv_k[li] };
        let view = arena.slice(off..off + rb);
        let mut out = vec![0u8; rb];
        self.stream
            .memcpy_dtoh(&view, &mut out)
            .map_err(|e| driver_err("debug batch kv row dtoh", &e))?;
        Ok(out)
    }

    /// Continuous-batching admission: copy this model's single-sequence KV
    /// rows `[0, len)` (every layer, K and V) into batch slot `row`'s arena.
    /// The caller prefills the prompt through the SINGLE-sequence path (the
    /// optimized prefill), then adopts the cache into the slot and
    /// [`BatchKv::set_position`]s it — zero new kernels.
    ///
    /// Batch arenas follow the model's KV rung on f32 and (ADR 0036 L6
    /// stage 2) f16, so the copy is a raw byte move either way; the scale
    /// rungs (i8/t2 — a side scale arena the batch has no twin of) are
    /// rejected loudly.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] on a bad row/len or a scale KV rung.
    pub fn copy_kv_into_batch_row(
        &self,
        batch: &mut BatchKv,
        row: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        if self.kv_dtype.has_scales() {
            return Err(BackendError::InvalidInput(
                "continuous batching requires the f32 or f16 KV rung (the i8/t2 \
                 scale arenas have no batch twin); set TRITIUM_KV=f32|f16"
                    .into(),
            ));
        }
        if row >= batch.n {
            return Err(BackendError::InvalidInput(format!(
                "copy_kv_into_batch_row: row {row} >= batch n {}",
                batch.n
            )));
        }
        if len > batch.max_ctx || len > self.max_ctx {
            return Err(BackendError::InvalidInput(format!(
                "copy_kv_into_batch_row: len {len} exceeds max_ctx {}",
                batch.max_ctx.min(self.max_ctx)
            )));
        }
        if len > self.cache_len {
            return Err(BackendError::InvalidInput(format!(
                "copy_kv_into_batch_row: len {len} > cache_len {} — prefill the \
                 prompt through the single-sequence path first",
                self.cache_len
            )));
        }
        // Destination spans: ONE contiguous copy for the dense arena, or one
        // copy per page for paged mode (ADR 0025) — (dst element offset, src
        // element offset, element count) triples, identical bytes either way
        // (elements are kv_elem bytes; the copy is dtype-agnostic).
        let spans: Vec<(usize, usize, usize)> = match batch.pages.as_ref() {
            None => vec![(row * batch.max_ctx * self.kv_width, 0, len * self.kv_width)],
            Some(pg) => {
                let mut v = Vec::new();
                let mut done = 0usize;
                while done < len {
                    let page = pg.table[row * pg.tstride + done / KV_PAGE_TOKENS];
                    if page < 0 {
                        return Err(BackendError::InvalidInput(format!(
                            "copy_kv_into_batch_row: token {done} has no reserved \
                             page (reserve_pages before adopting)"
                        )));
                    }
                    let take = (KV_PAGE_TOKENS).min(len - done);
                    v.push((
                        page as usize * KV_PAGE_TOKENS * self.kv_width,
                        done * self.kv_width,
                        take * self.kv_width,
                    ));
                    done += take;
                }
                v
            }
        };
        let s = &self.stream;
        for li in 0..self.layers.len() {
            for (src, dst) in [
                (&self.kv_k[li], &mut batch.kv_k[li]),
                (&self.kv_v[li], &mut batch.kv_v[li]),
            ] {
                let (src_base, sg) = src.device_ptr(s);
                let (dst_base, dg) = dst.device_ptr(s);
                for &(dst_off, src_off, count) in &spans {
                    // element offsets → byte pointer offsets ×kv_elem.
                    let dst_ptr = dst_base + (dst_off * self.kv_elem) as sys::CUdeviceptr;
                    let src_ptr = src_base + (src_off * self.kv_elem) as sys::CUdeviceptr;
                    #[allow(unsafe_code)]
                    // SAFETY: raw byte copy between live device allocations on
                    // this model's stream: src holds the single-seq arena's
                    // rows [src_off, src_off+count) and dst the slot's mapped
                    // span (dense row or a reserved page); sizes checked above
                    // and by the span construction; both arenas share this
                    // model's kv_elem.
                    unsafe {
                        result::memcpy_dtod_async(
                            dst_ptr,
                            src_ptr,
                            count * self.kv_elem,
                            s.cu_stream(),
                        )
                    }
                    .map_err(|e| driver_err("batch row adopt dtod", &e))?;
                }
                drop(sg);
                drop(dg);
            }
        }
        // Belt-and-braces ordering: decode_batch_graph's replay already
        // syncs the default stream first, so this is redundant for the
        // current caller — kept so future capture-stream consumers can't
        // read a half-landed adoption.
        s.synchronize()
            .map_err(|e| driver_err("batch row adopt sync", &e))?;
        Ok(())
    }

    /// The REVERSE adoption: copy batch slot `row`'s KV rows `[0, len)` (every
    /// layer, K and V) into this model's single-sequence arena and make them
    /// the current sequence (`cache_len = len`, any pending tree invalidated).
    /// After this, the single-seq path can extend the sequence directly — a
    /// mid-stream `prefill` at positions `len..` attends the copied prefix —
    /// which is what makes a DELTA re-enrollment expressible for a kept
    /// multi-spec row whose watermark fell a probe-period behind: adopt-from,
    /// forward only the gap, adopt back (three D2D/prefill costs sized by the
    /// gap and the copy, not by a full re-prefill of the history).
    ///
    /// Dense batches only in v1: the one consumer (the drafter pool) is
    /// always dense; paged rows are refused loudly and the caller falls back
    /// to the reset + full re-prefill path.
    ///
    /// # Errors
    /// [`BackendError::InvalidInput`] on a bad row/len, a scale KV rung, or a
    /// paged batch — all refused BEFORE any copy, state untouched. A device
    /// copy/sync failure mid-loop may leave earlier layers' single-seq rows
    /// overwritten with the watermark NOT advanced; callers recover with
    /// `reset()` + re-prefill (the serve delta path's fallback does exactly
    /// this).
    pub fn copy_batch_row_into_kv(
        &mut self,
        batch: &BatchKv,
        row: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        if self.kv_dtype.has_scales() {
            return Err(BackendError::InvalidInput(
                "continuous batching requires the f32 or f16 KV rung (the i8/t2 \
                 scale arenas have no batch twin); set TRITIUM_KV=f32|f16"
                    .into(),
            ));
        }
        if batch.pages.is_some() {
            return Err(BackendError::InvalidInput(
                "copy_batch_row_into_kv: paged batches are not supported (the \
                 drafter pool is dense; re-prefill instead)"
                    .into(),
            ));
        }
        if row >= batch.n {
            return Err(BackendError::InvalidInput(format!(
                "copy_batch_row_into_kv: row {row} >= batch n {}",
                batch.n
            )));
        }
        if len > batch.max_ctx || len > self.max_ctx {
            return Err(BackendError::InvalidInput(format!(
                "copy_batch_row_into_kv: len {len} exceeds max_ctx {}",
                batch.max_ctx.min(self.max_ctx)
            )));
        }
        if len > batch.positions[row] {
            return Err(BackendError::InvalidInput(format!(
                "copy_batch_row_into_kv: len {len} > row watermark {} — the \
                 slot holds no such rows",
                batch.positions[row]
            )));
        }
        // Invalidate before the first copy, including partial failure.
        #[cfg(gemv_pilot)]
        {
            self.mirrored = 0;
        }
        let src_off = row * batch.max_ctx * self.kv_width;
        let count = len * self.kv_width;
        let s = &self.stream;
        for li in 0..self.layers.len() {
            for (src, dst) in [
                (&batch.kv_k[li], &mut self.kv_k[li]),
                (&batch.kv_v[li], &mut self.kv_v[li]),
            ] {
                let (src_base, sg) = src.device_ptr(s);
                let (dst_base, dg) = dst.device_ptr(s);
                let src_ptr = src_base + (src_off * self.kv_elem) as sys::CUdeviceptr;
                #[allow(unsafe_code)]
                // SAFETY: raw byte copy between live device allocations on
                // this model's stream: src holds the dense slot's rows
                // [0, len) at the row's arena offset (bounds checked above,
                // watermark checked against positions[row]); dst is the
                // single-seq arena from element 0; both share this model's
                // kv_elem.
                unsafe {
                    result::memcpy_dtod_async(
                        dst_base,
                        src_ptr,
                        count * self.kv_elem,
                        s.cu_stream(),
                    )
                }
                .map_err(|e| driver_err("batch row reverse-adopt dtod", &e))?;
                drop(sg);
                drop(dg);
            }
        }
        // The copied prefix becomes the current sequence only after the
        // copies land; the sync also orders them before any subsequent
        // prefill launched on this same stream.
        s.synchronize()
            .map_err(|e| driver_err("batch row reverse-adopt sync", &e))?;
        self.pending_tree = None;
        self.cache_len = len;
        Ok(())
    }

    /// Allocate batched-decode state for `n` concurrent sequences: a per-sequence KV arena
    /// (`[n, max_ctx, kv_width]` per layer) + the M=N scratch, all starting empty.
    ///
    /// # Errors
    /// [`BackendError`] on a device allocation failure.
    pub fn new_batch(&self, n: usize) -> Result<BatchKv, BackendError> {
        self.build_batch(n, None)
    }

    /// Paged-KV sibling of [`new_batch`](Self::new_batch) (ADR 0025): instead
    /// of dense `[n, max_ctx, kv_width]` arenas, each layer gets K/V page
    /// POOLS of `pool_pages` pages (`KV_PAGE_TOKENS` tokens each) shared by
    /// all slots through a per-slot page table. KV VRAM becomes
    /// `pool_pages · KV_PAGE_TOKENS` tokens total instead of `n · max_ctx` —
    /// the caller sizes the pool to the expected aggregate footprint and
    /// [`BatchKv::reserve_pages`] admissions against it.
    ///
    /// # Errors
    /// [`BackendError`] on a zero-size pool or an allocation failure.
    pub fn new_batch_paged(&self, n: usize, pool_pages: usize) -> Result<BatchKv, BackendError> {
        if pool_pages == 0 {
            return Err(BackendError::InvalidInput(
                "new_batch_paged: pool_pages must be >= 1".into(),
            ));
        }
        self.build_batch(n, Some(pool_pages))
    }

    fn build_batch(&self, n: usize, pool_pages: Option<usize>) -> Result<BatchKv, BackendError> {
        let s = &self.stream;
        let alloc =
            |k: usize, what: &str| s.alloc_zeros::<f32>(k).map_err(|e| driver_err(what, &e));
        // Batch arenas follow the model's rung on f32/f16 (ADR 0036 L6
        // stage 2: the mdecode/split/tree kernels have `_h` twins); the scale
        // rungs keep the historical f32-arena batch behavior (their batch
        // entries either reject — adoption, slot verify — or run the f32
        // batch kernels over these f32 arenas exactly as before stage 2).
        let kv_elem = if self.kv_dtype == KvDtype::F16 { 2 } else { 4 };
        let kv_bytes = match pool_pages {
            Some(p) => p * KV_PAGE_TOKENS * self.kv_width * kv_elem,
            None => n * self.max_ctx * self.kv_width * kv_elem,
        };
        let mut kv_k = Vec::with_capacity(self.layers.len());
        let mut kv_v = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            kv_k.push(
                s.alloc_zeros::<u8>(kv_bytes)
                    .map_err(|e| driver_err("batch kv_k", &e))?,
            );
            kv_v.push(
                s.alloc_zeros::<u8>(kv_bytes)
                    .map_err(|e| driver_err("batch kv_v", &e))?,
            );
        }
        let pages = match pool_pages {
            None => None,
            Some(pp) => {
                let tstride = self.max_ctx.div_ceil(KV_PAGE_TOKENS);
                let table = vec![-1i32; n * tstride];
                let mut d_table = s
                    .alloc_zeros::<i32>(n * tstride)
                    .map_err(|e| driver_err("batch d_table", &e))?;
                s.memcpy_htod(&table, &mut d_table)
                    .map_err(|e| driver_err("batch d_table init", &e))?;
                Some(BatchPages {
                    d_table,
                    table,
                    tstride,
                    // Hand out low ids first (pop from the back).
                    free: (0..pp as i32).rev().collect(),
                })
            }
        };
        Ok(BatchKv {
            n,
            max_ctx: self.max_ctx,
            kv_k,
            kv_v,
            kv_elem,
            positions: vec![0; n],
            live: vec![true; n],
            pages,
            d_tokens: s
                .alloc_zeros::<i32>(n)
                .map_err(|e| driver_err("batch d_tokens", &e))?,
            d_positions: s
                .alloc_zeros::<i32>(n)
                .map_err(|e| driver_err("batch d_positions", &e))?,
            d_x: alloc(n * self.n_embd, "batch d_x")?,
            d_normed: alloc(n * self.n_embd, "batch d_normed")?,
            d_q: alloc(n * self.q_width, "batch d_q")?,
            d_k: alloc(n * self.kv_width, "batch d_k")?,
            d_v: alloc(n * self.kv_width, "batch d_v")?,
            d_attn: alloc(n * self.q_width, "batch d_attn")?,
            d_proj: alloc(n * self.n_embd, "batch d_proj")?,
            d_gate: alloc(n * self.n_ff, "batch d_gate")?,
            d_up: alloc(n * self.n_ff, "batch d_up")?,
            d_qact: s
                .alloc_zeros::<i8>(n * self.n_ff)
                .map_err(|e| driver_err("batch d_qact", &e))?,
            d_act_scale: alloc(n, "batch d_act_scale")?,
            d_attn_partials: alloc(
                n * self.n_head * self.max_ctx.div_ceil(ATTN_SPLIT_CHUNK) * (self.head_dim + 2),
                "batch d_attn_partials",
            )?,
            d_h: alloc(self.n_embd, "batch d_h")?,
            d_logits: alloc(self.vocab, "batch d_logits")?,
            d_logits_batch: alloc(n * self.vocab, "batch d_logits_batch")?,
            d_argmax: s
                .alloc_zeros::<i32>(n)
                .map_err(|e| driver_err("batch d_argmax", &e))?,
            graph: None,
            graph_argmax: None,
            tree_scratch: None,
            tree_graphs: None,
            tree_slots_graphs: None,
            raw_keepalive: None,
        })
    }

    /// One batched decode step: `tokens[r]` is sequence `r`'s next token (at its own
    /// position `batch.positions[r]`). Runs the M=N forward — each row attends its OWN KV
    /// slice — appends `n` k/v rows, advances every position by 1, and returns each
    /// sequence's next-token logits `[vocab]`. Bit-identical per row to a single-sequence
    /// `step_graph` (the batch kernels share the M=1 reduction order).
    ///
    /// # Errors
    /// [`BackendError`] on a length/token guard, capacity overflow, or device failure.
    pub fn decode_batch(
        &mut self,
        batch: &mut BatchKv,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        self.decode_batch_cancellable(batch, tokens, &|| false)
            .map(|output| output.expect("never-cancelled eager batch decode"))
    }

    /// Cooperative eager lockstep decode (ADR 0051). `None` settles submitted
    /// work and preserves all entry positions/liveness and committed prefixes.
    /// No row output is published; provisional writes are overwritten on retry.
    /// Queries must be cheap, nonblocking and non-panicking. Driver/validation
    /// errors retain ordinary semantics, not successful cancellation.
    pub fn decode_batch_cancellable(
        &mut self,
        batch: &mut BatchKv,
        tokens: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        if is_cancelled() {
            return Ok(None);
        }
        macro_rules! checkpoint {
            () => {
                if self.batch_decode_cancelled(is_cancelled)? {
                    return Ok(None);
                }
            };
        }
        let n = batch.n;
        if tokens.len() != n {
            return Err(BackendError::InvalidInput(format!(
                "decode_batch expects {n} tokens, got {}",
                tokens.len()
            )));
        }
        for ((&t, &p), &l) in tokens.iter().zip(&batch.positions).zip(&batch.live) {
            // The vocab bound is unconditional: the embed gather reads
            // `table[tokens[row]]` for EVERY row, dead or not — an
            // out-of-range token on a dead row is still an OOB device read.
            if t as usize >= self.vocab {
                return Err(BackendError::InvalidInput(format!(
                    "decode_batch token {t} out of range"
                )));
            }
            // Dead rows' positions are frozen and skipped by the
            // positions-reading kernels (sentinel -1) — no overflow check.
            if l && p >= self.max_ctx {
                return Err(BackendError::InvalidInput(
                    "decode_batch context overflow".into(),
                ));
            }
        }
        // Paged (ADR 0025): every live row's write position must land on a
        // reserved page — an unmapped (-1) entry inside a kernel is UB, so it
        // is a loud host error instead (reserve_pages at admission).
        for (r, (&p, &l)) in batch.positions.iter().zip(&batch.live).enumerate() {
            if l && !batch.page_mapped(r, p) {
                return Err(BackendError::InvalidInput(format!(
                    "decode_batch: row {r} position {p} has no reserved page \
                     (call reserve_pages before stepping)"
                )));
            }
        }
        let s = &self.stream;
        let (n_embd, q_width, kv_width, n_ff) =
            (self.n_embd, self.q_width, self.kv_width, self.n_ff);
        let (n_head, n_head_kv, head_dim, max_ctx) =
            (self.n_head, self.n_head_kv, self.head_dim, self.max_ctx);

        let tok_i: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i = batch.device_positions();
        s.memcpy_htod(&tok_i, &mut batch.d_tokens)
            .map_err(|e| driver_err("batch tokens htod", &e))?;
        s.memcpy_htod(&pos_i, &mut batch.d_positions)
            .map_err(|e| driver_err("batch pos htod", &e))?;
        if let Some(pg) = batch.pages.as_mut() {
            s.memcpy_htod(&pg.table, &mut pg.d_table)
                .map_err(|e| driver_err("batch table htod", &e))?;
        }
        checkpoint!();

        Self::bl_embed(
            s,
            &self.f_embed_batch,
            &self.d_token_embd,
            &batch.d_tokens,
            n_embd,
            n,
            &mut batch.d_x,
        )?;
        checkpoint!();

        for li in 0..self.layers.len() {
            checkpoint!();
            // q/k/v share one fused rmsnorm+quant of d_x (ADR 0036 L5).
            Self::bl_rmsnorm_quant(
                s,
                &self.f_rmsnorm_quant_batch,
                &batch.d_x,
                &self.layers[li].attn_norm,
                self.rms_eps,
                n_embd,
                n,
                &mut batch.d_qact,
                &mut batch.d_act_scale,
            )?;
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].q,
                &batch.d_act_scale,
                n,
                &mut batch.d_q,
            )?;
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].k,
                &batch.d_act_scale,
                n,
                &mut batch.d_k,
            )?;
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].v,
                &batch.d_act_scale,
                n,
                &mut batch.d_v,
            )?;
            Self::bl_rope(
                s,
                &self.f_rope_batch,
                &mut batch.d_q,
                &self.d_cos,
                &self.d_sin,
                &batch.d_positions,
                n_head,
                head_dim,
                n,
            )?;
            Self::bl_rope(
                s,
                &self.f_rope_batch,
                &mut batch.d_k,
                &self.d_cos,
                &self.d_sin,
                &batch.d_positions,
                n_head_kv,
                head_dim,
                n,
            )?;
            let f_append = if batch.pages.is_some() {
                &self.f_kv_append_mdecode_paged
            } else {
                &self.f_kv_append_mdecode
            };
            let f_partial = if batch.pages.is_some() {
                &self.f_attn_split_partial_paged
            } else {
                &self.f_attn_split_partial
            };
            Self::md_kv_append(
                s,
                f_append,
                &batch.d_k,
                &mut batch.kv_k[li],
                &batch.d_positions,
                batch.pages.as_ref().map(|g| (&g.d_table, g.tstride as i32)),
                max_ctx,
                kv_width,
                n,
            )?;
            Self::md_kv_append(
                s,
                f_append,
                &batch.d_v,
                &mut batch.kv_v[li],
                &batch.d_positions,
                batch.pages.as_ref().map(|g| (&g.d_table, g.tstride as i32)),
                max_ctx,
                kv_width,
                n,
            )?;
            Self::md_attn(
                s,
                f_partial,
                &self.f_attn_combine,
                &batch.d_q,
                &batch.kv_k[li],
                &batch.kv_v[li],
                &mut batch.d_attn,
                &mut batch.d_attn_partials,
                &batch.d_positions,
                batch.pages.as_ref().map(|g| (&g.d_table, g.tstride as i32)),
                max_ctx,
                n_head,
                n_head_kv,
                head_dim,
                self.attn_scale,
                n,
            )?;
            if let Some(sn) = self.layers[li].attn_sub_norm.as_ref() {
                // Fused sub-norm + quant (ADR 0036 L5): skips d_attn_sn.
                Self::bl_rmsnorm_quant(
                    s,
                    &self.f_rmsnorm_quant_batch,
                    &batch.d_attn,
                    sn,
                    self.rms_eps,
                    q_width,
                    n,
                    &mut batch.d_qact,
                    &mut batch.d_act_scale,
                )?;
            } else {
                Self::bl_quant(
                    s,
                    &self.f_quant_batch,
                    &batch.d_attn,
                    q_width,
                    n,
                    &mut batch.d_qact,
                    &mut batch.d_act_scale,
                )?;
            }
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].o,
                &batch.d_act_scale,
                n,
                &mut batch.d_proj,
            )?;
            Self::bl_residual(
                s,
                &self.f_residual,
                &mut batch.d_x,
                &batch.d_proj,
                n * n_embd,
            )?;

            checkpoint!();
            // Fused rmsnorm+quant (ADR 0036 L5).
            Self::bl_rmsnorm_quant(
                s,
                &self.f_rmsnorm_quant_batch,
                &batch.d_x,
                &self.layers[li].ffn_norm,
                self.rms_eps,
                n_embd,
                n,
                &mut batch.d_qact,
                &mut batch.d_act_scale,
            )?;
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].gate,
                &batch.d_act_scale,
                n,
                &mut batch.d_gate,
            )?;
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].up,
                &batch.d_act_scale,
                n,
                &mut batch.d_up,
            )?;
            Self::bl_relu2(s, &self.f_relu2, &mut batch.d_gate, &batch.d_up, n * n_ff)?;
            if let Some(sn) = self.layers[li].ffn_sub_norm.as_ref() {
                // Fused sub-norm + quant (ADR 0036 L5): skips d_gate_sn.
                Self::bl_rmsnorm_quant(
                    s,
                    &self.f_rmsnorm_quant_batch,
                    &batch.d_gate,
                    sn,
                    self.rms_eps,
                    n_ff,
                    n,
                    &mut batch.d_qact,
                    &mut batch.d_act_scale,
                )?;
            } else {
                Self::bl_quant(
                    s,
                    &self.f_quant_batch,
                    &batch.d_gate,
                    n_ff,
                    n,
                    &mut batch.d_qact,
                    &mut batch.d_act_scale,
                )?;
            }
            Self::bl_matmul(
                s,
                &self.f_tiled_scaled,
                &self.f_tq1_tiled_scaled,
                &batch.d_qact,
                &self.layers[li].down,
                &batch.d_act_scale,
                n,
                &mut batch.d_proj,
            )?;
            Self::bl_residual(
                s,
                &self.f_residual,
                &mut batch.d_x,
                &batch.d_proj,
                n * n_embd,
            )?;
        }

        checkpoint!();
        // Final norm (all n rows) then per-row LM head.
        Self::bl_rmsnorm(
            s,
            &self.f_rmsnorm_batch,
            &batch.d_x,
            &self.d_output_norm,
            self.rms_eps,
            n_embd,
            n,
            &mut batch.d_normed,
        )?;
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            checkpoint!();
            {
                let row = batch.d_normed.slice(r * n_embd..(r + 1) * n_embd);
                s.memcpy_dtod(&row, &mut batch.d_h)
                    .map_err(|e| driver_err("batch row copy", &e))?;
            }
            self.launch_head_warp(s, &batch.d_h, &mut batch.d_logits)?;
            let mut logits = vec![0.0f32; self.vocab];
            s.memcpy_dtoh(&batch.d_logits, &mut logits)
                .map_err(|e| driver_err("batch logits dtoh", &e))?;
            out.push(logits);
        }
        checkpoint!();
        batch.advance_live();
        Ok(Some(out))
    }

    /// `paged`: `(d_table, tstride)` selects the ADR 0025 paged twin (then
    /// `kv_base` is the page pool and `max_ctx` is unused).
    #[allow(clippy::too_many_arguments)]
    fn md_kv_append(
        s: &Arc<CudaStream>,
        f: &CudaFunction,
        src: &CudaSlice<f32>,
        kv_base: &mut CudaSlice<u8>,
        positions: &CudaSlice<i32>,
        paged: Option<(&CudaSlice<i32>, i32)>,
        max_ctx: usize,
        kv_width: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        let (mc_i, kw_i, n_i) = (max_ctx as i32, kv_width as i32, n as i32);
        let cfg = LaunchConfig {
            grid_dim: (((n * kv_width) as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = s.launch_builder(f);
        l.arg(src).arg(kv_base).arg(positions);
        let ts_i;
        if let Some((table, tstride)) = paged {
            ts_i = tstride;
            l.arg(table).arg(&ts_i);
        } else {
            l.arg(&mc_i);
        }
        l.arg(&kw_i).arg(&n_i);
        // SAFETY: matches `kv_append_mdecode_f32(src, kv_base, pos, max_ctx, kv_width, n)`
        // or `kv_append_mdecode_paged_f32(src, pool, pos, table, tstride, kv_width, n)` —
        // the caller pairs `f` with the matching `paged` argument; the `_h`
        // twins share both signatures (kv_base is a byte arena the selected
        // kernel interprets).
        #[allow(unsafe_code)]
        unsafe {
            l.launch(cfg)
                .map_err(|e| driver_err("launch mdecode kv_append", &e))?;
        }
        Ok(())
    }

    /// `paged`: `(d_table, tstride)` selects the ADR 0025 paged partial twin
    /// (then `k`/`v` are the page pools; the combine never touches KV).
    #[allow(clippy::too_many_arguments)]
    fn md_attn(
        s: &Arc<CudaStream>,
        f_partial: &CudaFunction,
        f_combine: &CudaFunction,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u8>,
        v: &CudaSlice<u8>,
        out: &mut CudaSlice<f32>,
        partials: &mut CudaSlice<f32>,
        positions: &CudaSlice<i32>,
        paged: Option<(&CudaSlice<i32>, i32)>,
        max_ctx: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        scale: f32,
        n: usize,
    ) -> Result<(), BackendError> {
        let n_split = max_ctx.div_ceil(ATTN_SPLIT_CHUNK);
        let (mc_i, nh_i, nhkv_i, hd_i, n_i, ns_i, ck_i) = (
            max_ctx as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
            n as i32,
            n_split as i32,
            ATTN_SPLIT_CHUNK as i32,
        );
        // Partial: one warp (32 threads) per (row, head, split).
        {
            let cfg = LaunchConfig {
                grid_dim: ((n * n_head * n_split) as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = s.launch_builder(f_partial);
            l.arg(q).arg(k).arg(v).arg(&mut *partials).arg(positions);
            let ts_i;
            if let Some((table, tstride)) = paged {
                ts_i = tstride;
                l.arg(table).arg(&ts_i);
            } else {
                l.arg(&mc_i);
            }
            l.arg(&nh_i)
                .arg(&nhkv_i)
                .arg(&hd_i)
                .arg(&scale)
                .arg(&n_i)
                .arg(&ns_i)
                .arg(&ck_i);
            // SAFETY: matches `gqa_attention_split_partial_f32(q, k, v, partials, positions,
            // max_ctx, n_head, n_head_kv, head_dim, scale, n, n_split, chunk)` or the paged
            // twin `(..., positions, table, tstride, n_head, ...)` — the caller pairs
            // `f_partial` with the matching `paged` argument. Only `partials` mutable;
            // partials is `n·n_head·n_split·(head_dim+2)`; grid covers n·n_head·n_split warps.
            #[allow(unsafe_code)]
            unsafe {
                l.launch(cfg)
                    .map_err(|e| driver_err("launch md split partial", &e))?;
            }
        }
        // Combine: one warp per (row, head).
        {
            let cfg = LaunchConfig {
                grid_dim: ((n * n_head) as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = s.launch_builder(f_combine);
            l.arg(&*partials)
                .arg(out)
                .arg(&nh_i)
                .arg(&hd_i)
                .arg(&n_i)
                .arg(&ns_i);
            // SAFETY: matches `gqa_attention_combine_f32(partials, out, n_head, head_dim, n, n_split)`;
            // only `out` mutable; out is `n·n_head·head_dim`; grid covers n·n_head warps.
            #[allow(unsafe_code)]
            unsafe {
                l.launch(cfg)
                    .map_err(|e| driver_err("launch md split combine", &e))?;
            }
        }
        Ok(())
    }

    /// **Graph-captured batched (M=N) decode** — the Track-2 perf sibling of
    /// [`decode_batch`](Self::decode_batch). The device-resident M=N body is recorded once
    /// into a CUDA graph (per batch, since the capture bakes in *these* buffers' pointers)
    /// and replayed per step, eliminating the per-kernel launch overhead that left the
    /// eager M=N path slower than the M=1 [`step_graph`](Self::step_graph). Bit-identical
    /// to `decode_batch` per row — the graph replays the exact same kernels in the same
    /// order over the same buffers; only the launch mechanism differs — gated by
    /// `cuda_batch_decode_graph_matches_eager`. The LM head stays eager (per-row), like
    /// `decode_batch`.
    ///
    /// # Errors
    /// [`BackendError`] on a length/token guard, capacity overflow, or device failure.
    pub fn decode_batch_graph(
        &mut self,
        batch: &mut BatchKv,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        self.decode_batch_graph_cancellable(batch, tokens, &|| false)
            .map(|output| output.expect("never-cancelled graph batch decode"))
    }

    /// Cooperative graph-logit lockstep decode. Capture/replay remain enabled
    /// and queries run only outside them, plus between eager head rows and
    /// before the single batch commit. `None` settles streams, preserves entry
    /// positions/liveness, pages and committed prefixes, and publishes no rows.
    /// Queries must not block or panic; driver errors retain ordinary semantics.
    pub fn decode_batch_graph_cancellable(
        &mut self,
        batch: &mut BatchKv,
        tokens: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        if is_cancelled() {
            return Ok(None);
        }
        macro_rules! checkpoint {
            () => {
                if self.batch_decode_cancelled(is_cancelled)? {
                    return Ok(None);
                }
            };
        }
        let n = batch.n;
        if tokens.len() != n {
            return Err(BackendError::InvalidInput(format!(
                "decode_batch_graph expects {n} tokens, got {}",
                tokens.len()
            )));
        }
        for ((&t, &p), &l) in tokens.iter().zip(&batch.positions).zip(&batch.live) {
            // The vocab bound is unconditional: the embed gather reads
            // `table[tokens[row]]` for EVERY row, dead or not — an
            // out-of-range token on a dead row is still an OOB device read.
            if t as usize >= self.vocab {
                return Err(BackendError::InvalidInput(format!(
                    "decode_batch_graph token {t} out of range"
                )));
            }
            // Dead rows' positions are frozen and skipped by the
            // positions-reading kernels (sentinel -1) — no overflow check.
            if l && p >= self.max_ctx {
                return Err(BackendError::InvalidInput(
                    "decode_batch_graph context overflow".into(),
                ));
            }
        }
        // Paged (ADR 0025): every live row's write position must land on a
        // reserved page — an unmapped (-1) entry inside a kernel is UB, so it
        // is a loud host error instead (reserve_pages at admission).
        for (r, (&p, &l)) in batch.positions.iter().zip(&batch.live).enumerate() {
            if l && !batch.page_mapped(r, p) {
                return Err(BackendError::InvalidInput(format!(
                    "decode_batch_graph: row {r} position {p} has no reserved page \
                     (call reserve_pages before stepping)"
                )));
            }
        }

        // Lazily load the raw batch kernels, then capture this batch's graph (per-N).
        if self.batch_raw.is_none() {
            let ctx = self.cap_stream.context().clone();
            self.batch_raw = Some(Arc::new(BatchRawKernels::load(&ctx, self.kv_dtype)?));
        }
        if batch.graph.is_none() {
            let g = self.record_graph_batch(batch, false)?;
            batch.graph = Some(SendGraph(g));
            // Keep the modules the captured graph references alive for as long as this
            // batch lives (see `BatchKv::raw_keepalive`).
            batch.raw_keepalive = self.batch_raw.clone();
        }

        checkpoint!();
        // Drain any pending default-stream work before the graph (on `cap_stream`) touches
        // the shared batch buffers, exactly as `step_graph` does for the M=1 path.
        self.stream
            .synchronize()
            .map_err(|e| driver_err("batch graph pre default sync", &e))?;

        // Upload this step's tokens + positions on the capture stream, ordered before the
        // replay (the captured embed/rope/kv/attn read them as stable pointers — the M=N
        // analogue of the M=1 `d_ctrl`).
        let tok_i: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i = batch.device_positions();
        self.cap_stream
            .memcpy_htod(&tok_i, &mut batch.d_tokens)
            .map_err(|e| driver_err("batch graph tokens htod", &e))?;
        self.cap_stream
            .memcpy_htod(&pos_i, &mut batch.d_positions)
            .map_err(|e| driver_err("batch graph pos htod", &e))?;
        if let Some(pg) = batch.pages.as_mut() {
            self.cap_stream
                .memcpy_htod(&pg.table, &mut pg.d_table)
                .map_err(|e| driver_err("batch graph table htod", &e))?;
        }
        checkpoint!();
        batch
            .graph
            .as_ref()
            .expect("graph captured above")
            .launch()
            .map_err(|e| driver_err("batch graph launch", &e))?;
        self.cap_stream
            .synchronize()
            .map_err(|e| driver_err("batch graph sync", &e))?;
        checkpoint!();

        // Final norm landed in `d_normed`; run the per-row LM head eagerly (one warp head
        // per row over the f16 token table), mirroring `decode_batch`'s tail bit-for-bit.
        // The tail stays on `cap_stream` — the same stream the graph ran on — so the read
        // of `d_normed` is plain stream-ordered after the graph's write, with no
        // cross-stream handoff (the M=1 `step_graph` keeps its post-graph dtoh on
        // `cap_stream` for the same reason).
        let s = &self.cap_stream;
        let n_embd = self.n_embd;
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            checkpoint!();
            {
                let row = batch.d_normed.slice(r * n_embd..(r + 1) * n_embd);
                s.memcpy_dtod(&row, &mut batch.d_h)
                    .map_err(|e| driver_err("batch graph row copy", &e))?;
            }
            self.launch_head_warp(s, &batch.d_h, &mut batch.d_logits)?;
            let mut logits = vec![0.0f32; self.vocab];
            s.memcpy_dtoh(&batch.d_logits, &mut logits)
                .map_err(|e| driver_err("batch graph logits dtoh", &e))?;
            out.push(logits);
        }
        checkpoint!();
        batch.advance_live();
        Ok(Some(out))
    }

    /// **On-device-sampling batched decode** — the serving fast path. Same M=N forward as
    /// [`decode_batch_graph`](Self::decode_batch_graph), but the captured graph also runs a
    /// batched LM head + greedy argmax, so only `n` token ids (`n·4` bytes) come back instead
    /// of `n·vocab·4` bytes of logits (the readback that caps the eager-tail path). Each
    /// returned token equals the host `sample_greedy` of the logits the logits-path would
    /// produce (the batched LM head is bit-identical per row to the single-row kernel; the
    /// argmax tie rule matches `max_by`), gated by `cuda_batch_decode_graph_argmax_matches_greedy`.
    ///
    /// # Errors
    /// [`BackendError`] on a length/token guard, capacity overflow, or device failure.
    pub fn decode_batch_graph_argmax(
        &mut self,
        batch: &mut BatchKv,
        tokens: &[u32],
    ) -> Result<Vec<u32>, BackendError> {
        self.decode_batch_graph_argmax_cancellable(batch, tokens, &|| false)
            .map(|output| output.expect("never-cancelled argmax batch decode"))
    }

    /// Cooperative graph-argmax lockstep decode. No query executes inside
    /// capture/replay. Successful cancellation settles submitted work and
    /// preserves entry positions/liveness, pages and committed prefixes without
    /// publishing any ids. Queries must not block or panic; errors stay errors.
    pub fn decode_batch_graph_argmax_cancellable(
        &mut self,
        batch: &mut BatchKv,
        tokens: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<u32>>, BackendError> {
        if is_cancelled() {
            return Ok(None);
        }
        macro_rules! checkpoint {
            () => {
                if self.batch_decode_cancelled(is_cancelled)? {
                    return Ok(None);
                }
            };
        }
        let n = batch.n;
        if tokens.len() != n {
            return Err(BackendError::InvalidInput(format!(
                "decode_batch_graph_argmax expects {n} tokens, got {}",
                tokens.len()
            )));
        }
        for ((&t, &p), &l) in tokens.iter().zip(&batch.positions).zip(&batch.live) {
            // The vocab bound is unconditional: the embed gather reads
            // `table[tokens[row]]` for EVERY row, dead or not — an
            // out-of-range token on a dead row is still an OOB device read.
            if t as usize >= self.vocab {
                return Err(BackendError::InvalidInput(format!(
                    "decode_batch_graph_argmax token {t} out of range"
                )));
            }
            // Dead rows' positions are frozen and skipped by the
            // positions-reading kernels (sentinel -1) — no overflow check.
            if l && p >= self.max_ctx {
                return Err(BackendError::InvalidInput(
                    "decode_batch_graph_argmax context overflow".into(),
                ));
            }
        }
        // Paged (ADR 0025): every live row's write position must land on a
        // reserved page — an unmapped (-1) entry inside a kernel is UB, so it
        // is a loud host error instead (reserve_pages at admission).
        for (r, (&p, &l)) in batch.positions.iter().zip(&batch.live).enumerate() {
            if l && !batch.page_mapped(r, p) {
                return Err(BackendError::InvalidInput(format!(
                    "decode_batch_graph_argmax: row {r} position {p} has no reserved page \
                     (call reserve_pages before stepping)"
                )));
            }
        }

        if self.batch_raw.is_none() {
            let ctx = self.cap_stream.context().clone();
            self.batch_raw = Some(Arc::new(BatchRawKernels::load(&ctx, self.kv_dtype)?));
        }
        if batch.graph_argmax.is_none() {
            let g = self.record_graph_batch(batch, true)?;
            batch.graph_argmax = Some(g);
            batch.raw_keepalive = self.batch_raw.clone();
        }
        checkpoint!();
        self.stream
            .synchronize()
            .map_err(|e| driver_err("batch argmax pre default sync", &e))?;

        let tok_i: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i = batch.device_positions();
        self.cap_stream
            .memcpy_htod(&tok_i, &mut batch.d_tokens)
            .map_err(|e| driver_err("batch argmax tokens htod", &e))?;
        self.cap_stream
            .memcpy_htod(&pos_i, &mut batch.d_positions)
            .map_err(|e| driver_err("batch argmax pos htod", &e))?;
        if let Some(pg) = batch.pages.as_mut() {
            self.cap_stream
                .memcpy_htod(&pg.table, &mut pg.d_table)
                .map_err(|e| driver_err("batch argmax table htod", &e))?;
        }
        checkpoint!();
        batch
            .graph_argmax
            .as_ref()
            .expect("argmax graph captured above")
            .launch()
            .map_err(|e| driver_err("batch argmax graph launch", &e))?;
        self.cap_stream
            .synchronize()
            .map_err(|e| driver_err("batch argmax graph sync", &e))?;
        checkpoint!();

        // The graph wrote the n greedy token ids into d_argmax; copy back just those.
        let mut ids = vec![0i32; n];
        self.cap_stream
            .memcpy_dtoh(&batch.d_argmax, &mut ids)
            .map_err(|e| driver_err("batch argmax dtoh", &e))?;
        checkpoint!();
        batch.advance_live();
        Ok(Some(ids.into_iter().map(|t| t as u32).collect()))
    }

    /// **I1 batched greedy drafting** (L3 batch-slot spec decode): for each
    /// LIVE slot, draft up to `k` greedy tokens by running `k` lockstep steps
    /// of [`decode_batch_graph_argmax`](Self::decode_batch_graph_argmax) with
    /// the host feeding each step's argmax back as the next step's token —
    /// the batched sibling of [`draft_chain`](Self::draft_chain).
    /// Correctness-first: the per-step host round-trip (one sync + `n`×4 B
    /// readback) is the pre-L1' shape; a device-side chained variant (the
    /// M=N analogue of `draft_chain_advance`) was built + MEASURED on
    /// 2026-08-08 (Track B) and REVERTED: bit-identical and fully gated, but
    /// -2.4%..+1.6% at N=4 across three interleaved ABBA sessions — after
    /// the Track A bucket snap the shared k is ~2-3, so a round has only
    /// 1-2 per-step round-trips left to amortize and the gap-close k=1 call
    /// saves none; the theoretical ceiling (~1-4%) sits under the 3% bar.
    ///
    /// Per-row semantics match `draft_chain` exactly:
    /// - `out[r]` is truncated at the first EOS **inclusive**: the EOS is
    ///   drafted (returned) but never fed. A row that drafts EOS at step `i`
    ///   is temporarily marked dead (`live[r] = false`) for steps `i+1..k`,
    ///   so the remaining lockstep steps touch NONE of its state — the C2
    ///   dead-row contract (device position sentinel `-1`: rope/kv-append
    ///   skip the row, ZERO arena bytes written, host position frozen by
    ///   `advance_live`; see [`BatchKv::set_live`] and the
    ///   `cuda_batch_dead_row_touches_nothing` gate) is exactly the halted
    ///   behavior required, and the same gate pins that dead rows leave the
    ///   other rows' outputs bit-identical to an all-live batch. The
    ///   entry-time liveness is restored before returning (on success AND on
    ///   error), which is safe because a dead row's stored position is
    ///   untouched while dead.
    /// - Rows DEAD at entry draft nothing (`out[r]` empty, their
    ///   `last_tokens` entry is ignored) and stay dead.
    /// - KV/position contract per live row `r` (same as `draft_chain`): with
    ///   `m = out[r].len()`, the slot's KV gained rows for exactly the `m`
    ///   FED tokens `[last_tokens[r], out[r][0], .., out[r][m-2]]` and
    ///   `positions[r]` advanced by `m` — the last drafted id (EOS or the
    ///   k-th token) is never fed. The caller reconciles after verify the
    ///   same way the single-seq spec loop does (`draft_greedy_tokens`'s
    ///   `draft_fed`/`draft_pos` bookkeeping in tritium-serve: feeds matching
    ///   the committed history advance the watermark; a rejected feed forces
    ///   reset + re-prefill).
    ///
    /// On a mid-loop step error, liveness is restored and the error is
    /// returned; positions/KV reflect the steps that completed, but the
    /// tokens fed at those steps were internal argmax results the caller
    /// never saw — the state is NOT reconcilable via `draft_fed`
    /// bookkeeping, and the only recovery is `reset()` + re-prefill of every
    /// live row (a device error usually poisons the context anyway).
    ///
    /// # Errors
    /// [`BackendError`] on a length guard, `k` out of range, a per-row
    /// capacity/page-reservation guard, a token guard, or a device failure.
    pub fn draft_batch(
        &mut self,
        batch: &mut BatchKv,
        last_tokens: &[u32],
        k: usize,
        eos: u32,
    ) -> Result<Vec<Vec<u32>>, BackendError> {
        self.draft_batch_cancellable(batch, last_tokens, k, eos, &|| false)
            .map(|output| output.expect("never-cancelled batch draft"))
    }

    /// Cooperative batched drafting. A cancelled call settles stream work,
    /// restores entry positions/liveness and publishes no draft output.
    /// Committed prefix bytes/pages and unrelated solo authority survive.
    /// Driver errors retain the ordinary partial-state error semantics.
    pub fn draft_batch_cancellable(
        &mut self,
        batch: &mut BatchKv,
        last_tokens: &[u32],
        k: usize,
        eos: u32,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<u32>>>, BackendError> {
        if is_cancelled() {
            return Ok(None);
        }
        let n = batch.n;
        if last_tokens.len() != n {
            return Err(BackendError::InvalidInput(format!(
                "draft_batch expects {n} tokens, got {}",
                last_tokens.len()
            )));
        }
        if k == 0 || k > DRAFT_CHAIN_MAX {
            return Err(BackendError::InvalidInput(format!(
                "draft_batch k={k} out of range (1..={DRAFT_CHAIN_MAX})"
            )));
        }
        // Full-room guards up front (draft_chain's shape): no live row may
        // overflow its arena or outrun its page reservation mid-draft, so a
        // failed guard can never leave the batch partially advanced.
        for (r, (&p, &l)) in batch.positions.iter().zip(&batch.live).enumerate() {
            if !l {
                continue;
            }
            if p + k > batch.max_ctx {
                return Err(BackendError::InvalidInput(format!(
                    "draft_batch overflow: row {r} position {p} + k={k} > max_ctx {}",
                    batch.max_ctx
                )));
            }
            // Reservation is prefix-contiguous, so the last position's page
            // implies every earlier one (dense batches are always mapped).
            if !batch.page_mapped(r, p + k - 1) {
                return Err(BackendError::InvalidInput(format!(
                    "draft_batch: row {r} positions {p}..{} not page-reserved \
                     (call reserve_pages before drafting)",
                    p + k
                )));
            }
        }

        let entry_live = batch.live.clone();
        let entry_positions = batch.positions.clone();
        macro_rules! checkpoint {
            () => {
                if is_cancelled() {
                    let settled = self.settle_cancelled_draft();
                    // As on ordinary device errors, restore liveness even if
                    // settling fails. Only a successful wait permits rollback.
                    batch.live.clone_from(&entry_live);
                    settled?;
                    batch.positions.clone_from(&entry_positions);
                    return Ok(None);
                }
            };
        }
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); n];
        // Step-0 feeds. Dead rows' tokens are ignored but still embed-gathered
        // on device (the unconditional vocab guard in
        // decode_batch_graph_argmax), so pin them to a safe in-range id.
        let mut feed: Vec<u32> = last_tokens
            .iter()
            .zip(&batch.live)
            .map(|(&t, &l)| if l { t } else { 0 })
            .collect();

        let mut result = Ok(());
        for _ in 0..k {
            checkpoint!();
            if batch.live.iter().all(|&l| !l) {
                break; // every row dead or halted: the draft is complete
            }
            let ids = match self.decode_batch_graph_argmax(batch, &feed) {
                Ok(ids) => ids,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            };
            for r in 0..n {
                // Dead at entry, or halted by EOS in an earlier step: its
                // ids[r] is masked junk (zero-attention logits) — discard.
                if !batch.live[r] {
                    continue;
                }
                out[r].push(ids[r]);
                if ids[r] == eos {
                    // Halt: the EOS is drafted, never fed. Dead-marking
                    // freezes the row (sentinel -1, zero KV bytes, frozen
                    // position) for the remaining steps; restored below.
                    batch.live[r] = false;
                    feed[r] = 0;
                } else {
                    feed[r] = ids[r];
                }
            }
            checkpoint!();
        }
        if result.is_ok() {
            checkpoint!();
        }
        // Restore entry liveness: rows dead at entry stay dead; halted rows
        // come back live with their frozen (= post-last-feed) position.
        batch.live = entry_live;
        result.map(|()| Some(out))
    }

    /// Extract every batch + weight buffer's stable device pointer (guards dropped here,
    /// outside capture), then capture the full M=N forward via raw launches on
    /// `cap_stream`. Mirrors [`record_graph`](Self::record_graph) for the batched path,
    /// reading the **per-batch** KV arenas and the **unfused** q/k/v/gate/up projections
    /// (the eager `decode_batch` is unfused — fusing is the follow-on).
    ///
    /// `with_head`: when true, the capture also runs the batched LM head + greedy argmax
    /// after the final RMSNorm (the on-device-sampling graph, ending at `d_argmax`); when
    /// false it ends at `d_normed` and the LM head is the eager per-row tail.
    fn record_graph_batch(
        &self,
        batch: &BatchKv,
        with_head: bool,
    ) -> Result<CudaGraph, BackendError> {
        let s = &self.cap_stream;
        let n = batch.n;
        let lin = |l: &ResidentLinear| LinPtrs {
            w: dptr(l.device.as_ref(), s),
            sc: dptr(&l.scales, s),
            // Batch/tree launches use the dense kernel (no _sparse residual /
            // batch twins yet — Track B consolidation first); fields unused
            // there but kept uniform.
            bm: l.bitmap.as_ref().map_or(0, |b| dptr(b, s)),
            wpr: l.k.div_ceil(256).div_ceil(32) as i32,
            tq1: l.tq1,
            n: l.n,
            k: l.k,
            rb: l.row_bytes,
        };
        let layers: Vec<BatchLayerPtrs> = self
            .layers
            .iter()
            .enumerate()
            .map(|(li, l)| BatchLayerPtrs {
                attn_norm: dptr(&l.attn_norm, s),
                attn_sub_norm: l.attn_sub_norm.as_ref().map(|b| dptr(b, s)),
                ffn_norm: dptr(&l.ffn_norm, s),
                ffn_sub_norm: l.ffn_sub_norm.as_ref().map(|b| dptr(b, s)),
                q: lin(&l.q),
                k: lin(&l.k),
                v: lin(&l.v),
                o: lin(&l.o),
                gate: lin(&l.gate),
                up: lin(&l.up),
                down: lin(&l.down),
                kv_k: dptr(&batch.kv_k[li], s),
                kv_v: dptr(&batch.kv_v[li], s),
            })
            .collect();
        let p = BatchPtrs {
            d_tokens: dptr(&batch.d_tokens, s),
            d_positions: dptr(&batch.d_positions, s),
            d_x: dptr(&batch.d_x, s),
            d_normed: dptr(&batch.d_normed, s),
            d_q: dptr(&batch.d_q, s),
            d_k: dptr(&batch.d_k, s),
            d_v: dptr(&batch.d_v, s),
            d_attn: dptr(&batch.d_attn, s),
            d_proj: dptr(&batch.d_proj, s),
            d_gate: dptr(&batch.d_gate, s),
            d_up: dptr(&batch.d_up, s),
            d_qact: dptr(&batch.d_qact, s),
            d_act_scale: dptr(&batch.d_act_scale, s),
            d_attn_partials: dptr(&batch.d_attn_partials, s),
            d_cos: dptr(&self.d_cos, s),
            d_sin: dptr(&self.d_sin, s),
            d_token_embd: dptr(&self.d_token_embd, s),
            d_output_norm: dptr(&self.d_output_norm, s),
            d_token_embd_f16: dptr(&self.d_token_embd_f16, s),
            d_token_embd_i8: self.d_token_embd_i8.as_ref().map_or(0, |b| dptr(b, s)),
            d_lm_head_scales: self.d_lm_head_scales.as_ref().map_or(0, |b| dptr(b, s)),
            d_logits_batch: dptr(&batch.d_logits_batch, s),
            d_argmax: dptr(&batch.d_argmax, s),
            paged: batch
                .pages
                .as_ref()
                .map(|pg| (dptr(&pg.d_table, s), pg.tstride as i32)),
        };
        // Drain the events the device_ptr extraction recorded, so the capture (raw
        // launches only) carries no pre-capture dependency.
        s.synchronize()
            .map_err(|e| driver_err("batch pre-capture cap sync", &e))?;
        self.stream
            .synchronize()
            .map_err(|e| driver_err("batch pre-capture default sync", &e))?;

        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| driver_err("batch begin_capture", &e))?;

        capture_body(s, || {
            // The exact op order of `decode_batch`, all raw-launched on `cap_stream`.
            self.gb_embed(p.d_token_embd, p.d_tokens, p.d_x, n)?;
            for lp in &layers {
                self.gb_layer(&p, lp, n)?;
            }
            self.gb_rmsnorm(p.d_x, p.d_output_norm, self.n_embd, p.d_normed, n)?;
            if with_head {
                // Batched LM head over all n rows → d_logits_batch, then per-row greedy argmax →
                // d_argmax. Both raw-launched into the capture; only d_argmax is read back.
                self.gb_lm_head_batch(
                    p.d_normed,
                    p.d_token_embd_f16,
                    p.d_token_embd_i8,
                    p.d_lm_head_scales,
                    p.d_logits_batch,
                    n,
                )?;
                self.gb_argmax(p.d_logits_batch, p.d_argmax, n)?;
            }
            Ok(())
        })?;

        let graph = s
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .map_err(|e| driver_err("batch end_capture", &e))?
            .ok_or_else(|| BackendError::Backend("batch graph capture produced no graph".into()))?;
        Ok(graph)
    }

    /// One transformer block of the M=N forward, raw-launched into the capture. Mirrors
    /// the per-layer body of [`decode_batch`](Self::decode_batch) op-for-op.
    pub(super) fn gb_layer(
        &self,
        p: &BatchPtrs,
        l: &BatchLayerPtrs,
        n: usize,
    ) -> Result<(), BackendError> {
        let (n_embd, q_width, kv_width, n_ff) =
            (self.n_embd, self.q_width, self.kv_width, self.n_ff);
        let (n_head, n_head_kv, head_dim) = (self.n_head, self.n_head_kv, self.head_dim);

        // pre-norm attention. q/k/v share ONE fused rmsnorm+quant of d_x
        // (ADR 0036 L5: the normed rows never round-trip through d_normed),
        // then three unfused GEMMs.
        self.gb_rmsnorm_quant(p.d_x, l.attn_norm, n_embd, p.d_qact, p.d_act_scale, n)?;
        self.gb_matmul(&l.q, p.d_qact, p.d_act_scale, p.d_q, n)?;
        self.gb_matmul(&l.k, p.d_qact, p.d_act_scale, p.d_k, n)?;
        self.gb_matmul(&l.v, p.d_qact, p.d_act_scale, p.d_v, n)?;
        self.gb_rope(p.d_q, p.d_cos, p.d_sin, p.d_positions, n_head, head_dim, n)?;
        self.gb_rope(
            p.d_k,
            p.d_cos,
            p.d_sin,
            p.d_positions,
            n_head_kv,
            head_dim,
            n,
        )?;
        self.gb_kv_append(p.d_k, l.kv_k, p.d_positions, p.paged, kv_width, n)?;
        self.gb_kv_append(p.d_v, l.kv_v, p.d_positions, p.paged, kv_width, n)?;
        self.gb_attn(
            p.d_q,
            l.kv_k,
            l.kv_v,
            p.d_attn,
            p.d_attn_partials,
            p.d_positions,
            p.paged,
            n,
        )?;
        if let Some(sn) = l.attn_sub_norm {
            // Fused sub-norm + quant (ADR 0036 L5): skips d_attn_sn.
            self.gb_rmsnorm_quant(p.d_attn, sn, q_width, p.d_qact, p.d_act_scale, n)?;
        } else {
            self.gb_quant(p.d_attn, q_width, p.d_qact, p.d_act_scale, n)?;
        }
        self.gb_matmul(&l.o, p.d_qact, p.d_act_scale, p.d_proj, n)?;
        self.gb_residual(p.d_x, p.d_proj, n * n_embd)?;

        // pre-norm ReLU² MLP. gate/up unfused; relu2 writes gate = relu(gate)² ⊙ up.
        // Fused rmsnorm+quant (ADR 0036 L5).
        self.gb_rmsnorm_quant(p.d_x, l.ffn_norm, n_embd, p.d_qact, p.d_act_scale, n)?;
        self.gb_matmul(&l.gate, p.d_qact, p.d_act_scale, p.d_gate, n)?;
        self.gb_matmul(&l.up, p.d_qact, p.d_act_scale, p.d_up, n)?;
        self.gb_relu2(p.d_gate, p.d_up, n * n_ff)?;
        if let Some(sn) = l.ffn_sub_norm {
            // Fused sub-norm + quant (ADR 0036 L5): skips d_gate_sn.
            self.gb_rmsnorm_quant(p.d_gate, sn, n_ff, p.d_qact, p.d_act_scale, n)?;
        } else {
            self.gb_quant(p.d_gate, n_ff, p.d_qact, p.d_act_scale, n)?;
        }
        self.gb_matmul(&l.down, p.d_qact, p.d_act_scale, p.d_proj, n)?;
        self.gb_residual(p.d_x, p.d_proj, n * n_embd)?;
        Ok(())
    }

    // Raw-launch helpers for the batched capture (`gb_*`): each mirrors the matching safe
    // `bl_*`/`md_*` helper 1:1 — same grid/block/smem and the same kernel-param order —
    // but builds the params from pre-extracted device pointers and raw-launches on
    // `cap_stream`. `n` is the batch (row) count.

    pub(super) fn gb_embed(
        &self,
        table: sys::CUdeviceptr,
        tokens: sys::CUdeviceptr,
        out: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let (ne_i, n_i) = (self.n_embd as i32, n as i32);
        let grid = (((n * self.n_embd) as u32).div_ceil(256), 1, 1);
        let mut params = [pp(&table), pp(&tokens), pp(&ne_i), pp(&n_i), pp(&out)];
        raw_launch(
            self.batch_raw().embed,
            grid,
            (256, 1, 1),
            0,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    pub(super) fn gb_rmsnorm(
        &self,
        x: sys::CUdeviceptr,
        w: sys::CUdeviceptr,
        dim: usize,
        out: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let eps = self.rms_eps;
        let (dim_i, n_i) = (dim as i32, n as i32);
        let smem = (dim * 4) as u32;
        let mut params = [pp(&x), pp(&w), pp(&eps), pp(&dim_i), pp(&n_i), pp(&out)];
        raw_launch(
            self.batch_raw().rmsnorm,
            (n as u32, 1, 1),
            (256, 1, 1),
            smem,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    pub(super) fn gb_quant(
        &self,
        d_in: sys::CUdeviceptr,
        k: usize,
        d_qact: sys::CUdeviceptr,
        d_act_scale: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let (k_i, n_i) = (k as i32, n as i32);
        let mut params = [pp(&d_in), pp(&k_i), pp(&n_i), pp(&d_qact), pp(&d_act_scale)];
        raw_launch(
            self.batch_raw().quant,
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    /// ADR 0036 L5: fused rmsnorm+quant capture node — one node replacing the
    /// `gb_rmsnorm` → `gb_quant` pair, bit-identical to it.
    pub(super) fn gb_rmsnorm_quant(
        &self,
        x: sys::CUdeviceptr,
        w: sys::CUdeviceptr,
        dim: usize,
        d_qact: sys::CUdeviceptr,
        d_act_scale: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let eps = self.rms_eps;
        let (dim_i, n_i) = (dim as i32, n as i32);
        let smem = (dim * 4) as u32;
        let mut params = [
            pp(&x),
            pp(&w),
            pp(&eps),
            pp(&dim_i),
            pp(&n_i),
            pp(&d_qact),
            pp(&d_act_scale),
        ];
        raw_launch(
            self.batch_raw().rmsnorm_quant,
            (n as u32, 1, 1),
            (256, 1, 1),
            smem,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    pub(super) fn gb_matmul(
        &self,
        lin: &LinPtrs,
        d_qact: sys::CUdeviceptr,
        d_act_scale: sys::CUdeviceptr,
        d_out: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let cs = self.cap_stream.cu_stream();
        let (m_i, n_out_i, k_i, rb_i) = (n as i32, lin.n as i32, lin.k as i32, lin.rb as i32);
        // v1.x: one fused i8 dp4a launch — the `_scaled` epilogue folds the per-row
        // act_scale, replacing the former tiled + scale_mul_batch pair. The multiply
        // order is unchanged ((acc·weight_scale)·act_scale) and the int32 contraction
        // is exact, so the batch-graph argmax lockstep gate is unaffected.
        // T5: the TQ1-native twin shares the dense 9-arg signature and the exact
        // integer accumulator, so a TQ1 row dispatches here bit-identically.
        let grid = ((lin.n as u32).div_ceil(WARPS_PER_BLOCK), n as u32, 1);
        let mut params = [
            pp(&d_qact),
            pp(&lin.w),
            pp(&lin.sc),
            pp(&d_act_scale),
            pp(&d_out),
            pp(&m_i),
            pp(&n_out_i),
            pp(&k_i),
            pp(&rb_i),
        ];
        raw_launch(
            if lin.tq1 {
                self.batch_raw().tq1_tiled_scaled
            } else {
                self.batch_raw().tiled_scaled
            },
            grid,
            (WARPS_PER_BLOCK * 32, 1, 1),
            0,
            cs,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gb_rope(
        &self,
        x: sys::CUdeviceptr,
        cos_t: sys::CUdeviceptr,
        sin_t: sys::CUdeviceptr,
        positions: sys::CUdeviceptr,
        n_head: usize,
        head_dim: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        let (nh_i, hd_i, n_i) = (n_head as i32, head_dim as i32, n as i32);
        let total = (n * n_head * (head_dim / 2)) as u32;
        let grid = (total.div_ceil(256), 1, 1);
        let mut params = [
            pp(&x),
            pp(&cos_t),
            pp(&sin_t),
            pp(&positions),
            pp(&nh_i),
            pp(&hd_i),
            pp(&n_i),
        ];
        raw_launch(
            self.batch_raw().rope,
            grid,
            (256, 1, 1),
            0,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    pub(super) fn gb_kv_append(
        &self,
        src: sys::CUdeviceptr,
        kv_base: sys::CUdeviceptr,
        positions: sys::CUdeviceptr,
        paged: Option<(sys::CUdeviceptr, i32)>,
        kv_width: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        let (mc_i, kw_i, n_i) = (self.max_ctx as i32, kv_width as i32, n as i32);
        let grid = (((n * kv_width) as u32).div_ceil(256), 1, 1);
        let cs = self.cap_stream.cu_stream();
        // SAFETY (both arms): params match the launched kernel's signature
        // one-to-one; only kv_base is written; grid covers n·kv_width threads.
        if let Some((table, tstride)) = paged {
            let mut params = [
                pp(&src),
                pp(&kv_base),
                pp(&positions),
                pp(&table),
                pp(&tstride),
                pp(&kw_i),
                pp(&n_i),
            ];
            raw_launch(
                self.batch_raw().kv_append_paged,
                grid,
                (256, 1, 1),
                0,
                cs,
                &mut params,
            )
        } else {
            let mut params = [
                pp(&src),
                pp(&kv_base),
                pp(&positions),
                pp(&mc_i),
                pp(&kw_i),
                pp(&n_i),
            ];
            raw_launch(
                self.batch_raw().kv_append,
                grid,
                (256, 1, 1),
                0,
                cs,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gb_attn(
        &self,
        q: sys::CUdeviceptr,
        k: sys::CUdeviceptr,
        v: sys::CUdeviceptr,
        out: sys::CUdeviceptr,
        partials: sys::CUdeviceptr,
        positions: sys::CUdeviceptr,
        paged: Option<(sys::CUdeviceptr, i32)>,
        n: usize,
    ) -> Result<(), BackendError> {
        let n_split = self.max_ctx.div_ceil(ATTN_SPLIT_CHUNK);
        let (mc_i, nh_i, nhkv_i, hd_i, n_i, ns_i, ck_i) = (
            self.max_ctx as i32,
            self.n_head as i32,
            self.n_head_kv as i32,
            self.head_dim as i32,
            n as i32,
            n_split as i32,
            ATTN_SPLIT_CHUNK as i32,
        );
        let scale = self.attn_scale;
        let cs = self.cap_stream.cu_stream();
        {
            let grid = ((n * self.n_head * n_split) as u32, 1, 1);
            // SAFETY (both arms): params match the launched kernel's
            // signature one-to-one; only partials is written.
            if let Some((table, tstride)) = paged {
                let mut params = [
                    pp(&q),
                    pp(&k),
                    pp(&v),
                    pp(&partials),
                    pp(&positions),
                    pp(&table),
                    pp(&tstride),
                    pp(&nh_i),
                    pp(&nhkv_i),
                    pp(&hd_i),
                    pp(&scale),
                    pp(&n_i),
                    pp(&ns_i),
                    pp(&ck_i),
                ];
                raw_launch(
                    self.batch_raw().attn_split_partial_paged,
                    grid,
                    (32, 1, 1),
                    0,
                    cs,
                    &mut params,
                )?;
            } else {
                let mut params = [
                    pp(&q),
                    pp(&k),
                    pp(&v),
                    pp(&partials),
                    pp(&positions),
                    pp(&mc_i),
                    pp(&nh_i),
                    pp(&nhkv_i),
                    pp(&hd_i),
                    pp(&scale),
                    pp(&n_i),
                    pp(&ns_i),
                    pp(&ck_i),
                ];
                raw_launch(
                    self.batch_raw().attn_split_partial,
                    grid,
                    (32, 1, 1),
                    0,
                    cs,
                    &mut params,
                )?;
            }
        }
        {
            let grid = ((n * self.n_head) as u32, 1, 1);
            let mut params = [
                pp(&partials),
                pp(&out),
                pp(&nh_i),
                pp(&hd_i),
                pp(&n_i),
                pp(&ns_i),
            ];
            raw_launch(
                self.batch_raw().attn_combine,
                grid,
                (32, 1, 1),
                0,
                cs,
                &mut params,
            )?;
        }
        Ok(())
    }

    pub(super) fn gb_residual(
        &self,
        x: sys::CUdeviceptr,
        y: sys::CUdeviceptr,
        total: usize,
    ) -> Result<(), BackendError> {
        let total_i = total as i32;
        let grid = ((total as u32).div_ceil(256), 1, 1);
        let mut params = [pp(&x), pp(&y), pp(&total_i)];
        raw_launch(
            self.batch_raw().residual,
            grid,
            (256, 1, 1),
            0,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    pub(super) fn gb_relu2(
        &self,
        gate: sys::CUdeviceptr,
        up: sys::CUdeviceptr,
        total: usize,
    ) -> Result<(), BackendError> {
        let total_i = total as i32;
        let grid = ((total as u32).div_ceil(256), 1, 1);
        let mut params = [pp(&gate), pp(&up), pp(&total_i)];
        raw_launch(
            self.batch_raw().relu2,
            grid,
            (256, 1, 1),
            0,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    /// Batched LM head over all `n` rows: `d_normed[n, n_embd] · token_embd → d_logits[n, vocab]`.
    /// One warp per vocab row, computing `LMHEAD_ROW_TILE` output rows per launch so the embd
    /// table is read once per row-tile (not once per row); `grid.y = ceil(n / TILE)`.
    /// Bit-identical per row to the single-row head of the SAME dtype: f16 tiled by
    /// default; the ADR 0036 L2 opt-in rung captures the i8 tiled twin (table + scales).
    pub(super) fn gb_lm_head_batch(
        &self,
        h: sys::CUdeviceptr,
        embd_f16: sys::CUdeviceptr,
        embd_i8: sys::CUdeviceptr,
        scales: sys::CUdeviceptr,
        d_logits: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let (ne_i, v_i, n_i) = (self.n_embd as i32, self.vocab as i32, n as i32);
        let grid = (
            (self.vocab as u32).div_ceil(8),
            (n as u32).div_ceil(LMHEAD_ROW_TILE),
            1,
        );
        match self.head_dtype {
            LmHeadDtype::F16 => {
                let mut params = [
                    pp(&h),
                    pp(&embd_f16),
                    pp(&ne_i),
                    pp(&v_i),
                    pp(&n_i),
                    pp(&d_logits),
                ];
                raw_launch(
                    self.batch_raw().lm_head_tiled,
                    grid,
                    (256, 1, 1),
                    0,
                    self.cap_stream.cu_stream(),
                    &mut params,
                )
            }
            LmHeadDtype::I8 => {
                let mut params = [
                    pp(&h),
                    pp(&embd_i8),
                    pp(&scales),
                    pp(&ne_i),
                    pp(&v_i),
                    pp(&n_i),
                    pp(&d_logits),
                ];
                raw_launch(
                    self.batch_raw().lm_head_tiled_i8,
                    grid,
                    (256, 1, 1),
                    0,
                    self.cap_stream.cu_stream(),
                    &mut params,
                )
            }
        }
    }

    /// Per-row greedy argmax `d_logits[n, vocab] → d_out[n]` (i32). One block per row.
    pub(super) fn gb_argmax(
        &self,
        d_logits: sys::CUdeviceptr,
        d_out: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), BackendError> {
        let (v_i, n_i) = (self.vocab as i32, n as i32);
        let grid = (n as u32, 1, 1);
        let mut params = [pp(&d_logits), pp(&v_i), pp(&n_i), pp(&d_out)];
        raw_launch(
            self.batch_raw().argmax,
            grid,
            (256, 1, 1),
            0,
            self.cap_stream.cu_stream(),
            &mut params,
        )
    }

    pub(super) fn batch_raw(&self) -> &BatchRawKernels {
        self.batch_raw
            .as_ref()
            .expect("batch raw kernels loaded before record")
    }
}
