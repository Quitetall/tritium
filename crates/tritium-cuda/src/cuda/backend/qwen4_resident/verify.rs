//! Small-row greedy verification. Reuse the exact prefill arithmetic and
//! materialize the final pending HC update, which ordinary prefill skips.
use super::*;

pub(super) const MAX_ROWS: usize = 4;

pub(super) struct Verification {
    // These allocations never move during graph replay.
    _snapshot: CudaSlice<u8>,
    backup: Vec<Op>,
    restore: Vec<Op>,
    backup_graph: Option<SendGraph>,
    restore_graph: Option<SendGraph>,
    logits: CudaSlice<f32>,
    tokens: CudaSlice<u32>,
    mix: Vec<RowsOp>,
    projection: Vec<RowsOp>,
    partial: sys::CUfunction,
    argmax: sys::CUfunction,
    graphs: Vec<Option<SendGraph>>,
    pub(super) saved: Option<usize>,
}

impl Verification {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        spans: &[(sys::CUdeviceptr, usize)],
        logits: CudaSlice<f32>,
        mix: Vec<RowsOp>,
        projection: Vec<RowsOp>,
        partial: sys::CUfunction,
        argmax: sys::CUfunction,
    ) -> Result<Self, BackendError> {
        let size = spans
            .iter()
            .try_fold(0usize, |n, (_, bytes)| n.checked_add(*bytes))
            .ok_or_else(|| invalid("state snapshot too large"))?;
        let snapshot = stream
            .alloc_zeros::<u8>(size.max(1))
            .map_err(|e| driver_err("Qwen4 snapshot", &e))?;
        let tokens = stream
            .alloc_zeros::<u32>(MAX_ROWS)
            .map_err(|e| driver_err("Qwen4 verify tokens", &e))?;
        let mut ptr = dptr(&snapshot, stream);
        let mut backup = Vec::new();
        let mut restore = Vec::new();
        for &(src, bytes) in spans {
            backup.push(Op::Copy {
                src,
                dst: ptr,
                bytes,
            });
            restore.push(Op::Copy {
                src: ptr,
                dst: src,
                bytes,
            });
            ptr += bytes as u64;
        }
        Ok(Self {
            _snapshot: snapshot,
            backup,
            restore,
            backup_graph: None,
            restore_graph: None,
            tokens,
            logits,
            mix,
            projection,
            partial,
            argmax,
            graphs: (0..MAX_ROWS).map(|_| None).collect(),
            saved: None,
        })
    }

    fn ops(
        &self,
        target: &Qwen4Resident,
        prefill: &Prefill,
        n: usize,
    ) -> Result<Vec<Op>, BackendError> {
        let mut ops: Vec<_> = prefill
            .ops
            .iter()
            .chain(&self.mix)
            .chain(&self.projection)
            .map(|op| op.instantiate(n))
            .collect();
        let buffers = &target.buffers;
        let ptr = |x: &CudaSlice<f32>| Arg::Ptr(dptr(x, &target.stream));
        for row in 0..n {
            let index = Arg::Ptr(dptr(&buffers.argmax_index, &target.stream));
            let scores = dptr(&self.logits, &target.stream) + (row * target.vocab * 4) as u64;
            let output = dptr(&self.tokens, &target.stream) + (row * 4) as u64;
            ops.push(Op::Launch {
                function: self.partial,
                grid: (ARGMAX_BLOCKS, 1, 1),
                block: (ARGMAX_THREADS, 1, 1),
                shared: 0,
                phase: Qwen4ResidentPhase::Argmax,
                args: vec![
                    Arg::Ptr(scores),
                    Arg::I32(to_i32(target.vocab, "verify vocab")?),
                    ptr(&buffers.argmax_value),
                    index,
                ],
            });
            ops.push(Op::Launch {
                function: self.argmax,
                grid: (1, 1, 1),
                block: (32, 1, 1),
                shared: 0,
                phase: Qwen4ResidentPhase::Argmax,
                args: vec![
                    ptr(&buffers.argmax_value),
                    index,
                    Arg::I32(ARGMAX_BLOCKS as i32),
                    Arg::Ptr(output),
                ],
            });
        }
        Ok(ops)
    }
}

impl Qwen4Resident {
    /// Prompt body plus the missing final residual update, without a
    /// vocabulary projection on every prompt token. One chunk only.
    #[doc(hidden)]
    pub fn feed_hc(&mut self, embeddings: &[f32], ple: &[f32]) -> Result<Vec<f32>, BackendError> {
        self.feed_device_hc(embeddings, ple)?;
        self.read_hc(embeddings.len() / self.hidden)
    }

    #[doc(hidden)]
    pub fn feed_device_hc(&mut self, embeddings: &[f32], ple: &[f32]) -> Result<(), BackendError> {
        let n = embeddings.len() / self.hidden;
        if n == 0
            || self.verification.is_none()
            || self.prefill.as_ref().is_none_or(|p| n > p.chunk)
        {
            return Err(invalid("invalid HC prompt chunk"));
        }
        self.feed_rows(embeddings, Some(ple))?;
        let v = self.verification.as_ref().unwrap();
        v.mix[0].instantiate(n).run(self.stream.cu_stream())?;
        Ok(())
    }
    fn read_hc(&self, n: usize) -> Result<Vec<f32>, BackendError> {
        let rb = &self.prefill.as_ref().unwrap().buffers;
        let mut states = vec![0.; n * self.hidden * self.hc_count];
        self.stream
            .memcpy_dtoh(&rb.state.slice(..states.len()), &mut states)
            .map_err(|e| driver_err("read prompt states", &e))?;
        Ok(states)
    }

    /// Start a single provisional block. KV is append-only, hence only
    /// recurrence and convolution spans need copies; QSA is not admitted.
    #[doc(hidden)]
    pub fn save_verify_state(&mut self) -> Result<(), BackendError> {
        if let Some(v) = &self.verification
            && v.backup_graph.is_none()
            && !v.backup.is_empty()
        {
            let backup = self.capture_graph(&v.backup)?;
            let restore = self.capture_graph(&v.restore)?;
            let v = self.verification.as_mut().unwrap();
            v.backup_graph = Some(backup);
            v.restore_graph = Some(restore);
        }
        let v = self
            .verification
            .as_mut()
            .ok_or_else(|| invalid("verification not enabled"))?;
        if v.saved.is_some() {
            return Err(invalid("nested verification"));
        }
        if let Some(graph) = &v.backup_graph {
            graph
                .launch()
                .map_err(|e| driver_err("save Qwen4 recurrent state", &e))?;
        }
        v.saved = Some(self.position);
        Ok(())
    }

    /// End the block. On a miss, replay the accepted inputs after restoring.
    #[doc(hidden)]
    pub fn finish_verify_state(&mut self, commit: bool) -> Result<(), BackendError> {
        let v = self
            .verification
            .as_mut()
            .ok_or_else(|| invalid("verification not enabled"))?;
        let position = v.saved.take().ok_or_else(|| invalid("missing snapshot"))?;
        if !commit {
            if let Some(graph) = &v.restore_graph {
                graph
                    .launch()
                    .map_err(|e| driver_err("restore Qwen4 recurrent state", &e))?;
            }
            self.position = position;
        }
        Ok(())
    }
    /// Run one small causal block and return each row's prediction and HC
    /// residual. Caller must explicitly commit or restore a speculative block.
    #[doc(hidden)]
    pub fn verify_rows(
        &mut self,
        embeddings: &[f32],
        ple: &[f32],
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        let tokens = self.verify_device_rows(embeddings, ple)?;
        let states = self.read_hc(tokens.len())?;
        Ok((tokens, states))
    }
    #[doc(hidden)]
    pub fn verify_device_rows(
        &mut self,
        embeddings: &[f32],
        ple: &[f32],
    ) -> Result<Vec<u32>, BackendError> {
        let n = embeddings.len() / self.hidden;
        let p = self
            .prefill
            .as_ref()
            .ok_or_else(|| invalid("no row plan"))?;
        if n == 0
            || n > MAX_ROWS.min(p.capacity)
            || self.position + n > self.max_context
            || embeddings.len() != n * self.hidden
            || ple.len() != n * self.ple_dim
        {
            return Err(invalid("invalid verification geometry"));
        }
        let v = self
            .verification
            .as_ref()
            .ok_or_else(|| invalid("verification not enabled"))?;
        if v.graphs[n - 1].is_none() {
            let graph = self.capture_graph(&v.ops(self, p, n)?)?;
            self.verification.as_mut().unwrap().graphs[n - 1] = Some(graph);
        }
        let rb = &mut self.prefill.as_mut().unwrap().buffers;
        let mut input = Vec::with_capacity(embeddings.len() + ple.len());
        let mut ctrl = Vec::with_capacity(n * 4);
        for i in 0..n {
            input.extend_from_slice(&embeddings[i * self.hidden..(i + 1) * self.hidden]);
            input.extend_from_slice(&ple[i * self.ple_dim..(i + 1) * self.ple_dim]);
            ctrl.extend([to_i32(self.position + i, "position")?, 0, 0, 0]);
        }
        self.stream
            .memcpy_htod(&input, &mut rb.input.slice_mut(..input.len()))
            .map_err(|e| driver_err("verify inputs", &e))?;
        self.stream
            .memcpy_htod(&ctrl, &mut rb.ctrl.slice_mut(..ctrl.len()))
            .map_err(|e| driver_err("verify ctrl", &e))?;
        let v = self.verification.as_ref().unwrap();
        v.graphs[n - 1]
            .as_ref()
            .unwrap()
            .launch()
            .map_err(|e| driver_err("verify graph", &e))?;
        let mut tokens = vec![0u32; n];
        self.stream
            .memcpy_dtoh(&v.tokens.slice(..n), &mut tokens)
            .map_err(|e| driver_err("verify tokens", &e))?;
        self.position += n;
        Ok(tokens)
    }
}
