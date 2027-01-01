//! Fixed-count greedy feedback for the 35B B3 checkpoint. Keep the large
//! immutable table in mapped host memory, with no host callbacks in decode.
use super::*;

const ROWS: usize = 160_003_584;

pub(super) struct Feedback {
    // Destroy the graph before any of its captured addresses.
    graph: SendGraph,
    _function: CudaFunction,
    _embedding: CudaSlice<u16>,
    _table: MappedKv,
    _metadata: CudaSlice<i64>,
    state: CudaSlice<u32>,
    ids: CudaSlice<u32>,
}

impl Qwen4Resident {
    #[doc(hidden)]
    pub fn clear_feedback(&mut self) {
        self.feedback = None;
    }
    /// Prepare the optional fixed-count feedback graph at a sequence boundary.
    /// # Errors
    /// Unsupported geometry, missing memory or an invalid B3 snapshot.
    #[doc(hidden)]
    pub fn prepare_feedback(
        &mut self,
        embedding: &[u16],
        meta: &[i64],
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<(), BackendError> {
        if self.position != 0
            || self.feedback.is_some()
            || self.draft.is_some()
            || self.hidden != 2048
            || self.ple_dim != 2048
            || self.vocab != 248320
            || embedding.len() != 248320 * 2048
            || meta.len() != 36
            || !(0..248320).contains(&meta[3])
            || (0..16).any(|i| {
                !(1..=ROWS as i64).contains(&meta[4 + i])
                    || !(0..=ROWS as i64 - meta[4 + i]).contains(&meta[20 + i])
            })
        {
            return Err(invalid("unsupported Qwen4 feedback state or geometry"));
        }
        let s = &self.stream;
        let Kv::Host(mut table) = Kv::allocate(s, ROWS * 28, true, true, 32, None)? else {
            return Err(invalid("unmapped PLE table"));
        };
        let ptr = table
            ._allocation
            .as_mut_ptr()
            .map_err(|e| driver_err("feedback snapshot", &e))?;
        // SAFETY: cuMemHostAlloc returns unset storage. Initialize the entire
        // exclusive mapping before handing a typed slice to the table reader.
        // No device operation has been submitted against this allocation.
        #[allow(unsafe_code)]
        unsafe {
            ptr.write_bytes(0, ROWS * 28);
        }
        let data = table
            ._allocation
            .as_mut_slice()
            .map_err(|e| driver_err("feedback host memory", &e))?;
        fill(bytemuck::cast_slice_mut(data)).map_err(invalid)?;
        let emb = s
            .clone_htod(embedding)
            .map_err(|e| driver_err("feedback embedding", &e))?;
        let metadata = s
            .clone_htod(meta)
            .map_err(|e| driver_err("feedback metadata", &e))?;
        let state = s
            .alloc_zeros::<u32>(260)
            .map_err(|e| driver_err("feedback state", &e))?;
        let ids = s
            .alloc_zeros::<u32>(2048)
            .map_err(|e| driver_err("feedback output", &e))?;
        let f = s
            .context()
            .load_module(Ptx::from_src(include_str!(concat!(
                env!("OUT_DIR"),
                "/qsa_half.ptx"
            ))))
            .and_then(|m| m.load_function("feedback"))
            .map_err(|e| driver_err("feedback function", &e))?;
        let mut ops = vec![Op::Launch {
            function: f.cu_function(),
            grid: (1, 1, 1),
            block: (256, 1, 1),
            shared: 0,
            phase: Qwen4ResidentPhase::Ple,
            args: vec![
                Arg::Ptr(dptr(&emb, s)),
                Arg::Ptr(table.ptr),
                Arg::Ptr(dptr(&metadata, s)),
                Arg::Ptr(dptr(&self.buffers.token, s)),
                Arg::Ptr(dptr(&state, s)),
                Arg::Ptr(dptr(&ids, s)),
                Arg::Ptr(dptr(&self.buffers.ctrl, s)),
                Arg::Ptr(dptr(&self.buffers.input, s)),
            ],
        }];
        ops.extend_from_slice(&self.body);
        ops.extend_from_slice(
            self.screen
                .as_ref()
                .map_or(&self.head, |screen| &screen.ops),
        );
        let graph = self.capture_graph(&ops)?;
        self.feedback = Some(Feedback {
            graph,
            _function: f,
            _embedding: emb,
            _table: table,
            _metadata: metadata,
            state,
            ids,
        });
        Ok(())
    }

    /// Consume the seed then subsequent greedy decisions, returning only
    /// predictions. The last returned ID is still pending. No EOS stopping.
    /// # Errors
    /// Invalid state, malformed PLE record or CUDA error. Reset after failure.
    #[doc(hidden)]
    pub fn feedback_steps(
        &mut self,
        seed: u32,
        history: [u32; 2],
        count: usize,
    ) -> Result<Vec<u32>, BackendError> {
        if self.feedback.is_none()
            || self.draft.is_some()
            || self
                .verification
                .as_ref()
                .is_some_and(|v| v.saved.is_some())
            || seed as usize >= self.vocab
            || !(1..=2048).contains(&count)
            || count > self.max_context - self.position
        {
            return Err(invalid("invalid feedback request"));
        }
        self.admit_kv(self.position + count, 1024 << 20)?;
        let f = self.feedback.as_mut().unwrap();
        let mut state = [0u32; 260];
        state[..3].copy_from_slice(&[self.position as u32, history[0], history[1]]);
        let s = &self.stream;
        s.memcpy_htod(&state, &mut f.state)
            .map_err(|e| driver_err("feedback cursor", &e))?;
        s.memcpy_htod(&[seed], &mut self.buffers.token)
            .map_err(|e| driver_err("feedback seed", &e))?;
        for _ in 0..count {
            f.graph
                .launch()
                .map_err(|e| driver_err("feedback graph", &e))?;
        }
        let mut ids = vec![0; count];
        s.memcpy_dtoh(&f.state, &mut state)
            .map_err(|e| driver_err("feedback status", &e))?;
        if state[3] as usize != count || state[4..].iter().any(|&v| v != 0) {
            return Err(invalid("invalid B3 row or feedback token"));
        }
        if count > 1 {
            s.memcpy_dtoh(&f.ids.slice(1..count), &mut ids[..count - 1])
                .map_err(|e| driver_err("feedback IDs", &e))?;
        }
        s.memcpy_dtoh(&self.buffers.token, &mut ids[count - 1..])
            .map_err(|e| driver_err("feedback tail", &e))?;
        self.position += count;
        Ok(ids)
    }
}
