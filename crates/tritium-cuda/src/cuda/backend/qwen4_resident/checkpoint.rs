//! State only. Never save weights, launch descriptors, addresses or stale KV.
use super::*;

impl Qwen4Resident {
    fn regions(&self, position: usize) -> Result<Vec<(sys::CUdeviceptr, usize)>, BackendError> {
        if position == 0 || position > self.max_context || self.draft.is_some() {
            return Err(invalid("expected a populated non-speculative Qwen4 state"));
        }
        // Includes PLE convolution, DeltaNet convolution and recurrent state.
        let mut regions = self.resettable.clone();
        for layer in &self._layers {
            if layer._kv.is_empty() {
                continue;
            }
            for kv in &layer._kv {
                let bytes = match kv {
                    Kv::Virtual(_) => {
                        return Err(invalid("elastic KV snapshots are not supported"));
                    }
                    Kv::Device(v) => v.len() * 4,
                    Kv::Int8(v) | Kv::Half(v) => v.len() * 2,
                    Kv::Host(_) => return Err(invalid("mapped KV snapshots are not supported")),
                };
                regions.push((kv.ptr(&self.stream), bytes / self.max_context * position));
            }
            // Compressed block keys and the in-progress projection tail.
            if let Some((dim, ratio, _)) = self.qsa_shape {
                let [blocks, tail] = layer._states.as_slice() else {
                    return Err(invalid("unexpected QSA layout"));
                };
                for (v, count) in [
                    (blocks, position / ratio * dim),
                    (tail, position % ratio * dim),
                ] {
                    if count > v.len() {
                        return Err(invalid("invalid QSA extent"));
                    }
                    if count > 0 {
                        regions.push((dptr(v, &self.stream), count * 4));
                    }
                }
            }
        }
        Ok(regions)
    }

    /// Export one device-resident sequence for a trusted, model-bound checkpoint.
    /// The caller must also preserve position and host token history.
    ///
    /// # Errors
    /// Fails for empty, mapped or speculative state, or a CUDA transfer failure.
    pub fn export_sequence(&mut self) -> Result<Vec<u8>, BackendError> {
        let regions = self.regions(self.position)?;
        self.stream
            .synchronize()
            .map_err(|e| driver_err("checkpoint barrier", &e))?;
        let mut out = Vec::new();
        for (src, n) in regions {
            let start = out.len();
            out.resize(start + n, 0);
            // SAFETY: all ranges are derived from live owned allocations. The
            // stream is idle and the synchronous copy completes before resize.
            #[allow(unsafe_code)]
            unsafe { result::memcpy_dtoh_sync(&mut out[start..], src) }
                .map_err(|e| driver_err("checkpoint download", &e))?;
        }
        Ok(out)
    }

    /// Import trusted state exported by an identical executor. The caller must
    /// authenticate the model, layout, position, owner and contents first.
    ///
    /// # Errors
    /// Rejects unsupported state, mismatched length and CUDA failures.
    pub fn import_sequence(&mut self, position: usize, data: &[u8]) -> Result<(), BackendError> {
        let regions = self.regions(position)?;
        if regions.iter().map(|(_, n)| *n).sum::<usize>() != data.len() {
            return Err(invalid("Qwen4 checkpoint length mismatch"));
        }
        self.reset()?;
        self.stream
            .synchronize()
            .map_err(|e| driver_err("restore barrier", &e))?;
        let mut input = data;
        for (dst, n) in regions {
            let (part, rest) = input.split_at(n);
            // SAFETY: fixed allocation-derived ranges, no addresses from the
            // checkpoint, exclusive executor access and synchronous copies.
            #[allow(unsafe_code)]
            unsafe { result::memcpy_htod_sync(dst, part) }
                .map_err(|e| driver_err("checkpoint upload", &e))?;
            input = rest;
        }
        self.position = position;
        Ok(())
    }
}

impl Qwen4Resident {
    /// Read the last sparse decode selection for a locality experiment.
    /// Only valid immediately after a single-token step (last indexed layer).
    ///
    /// # Errors
    /// Rejects dense positions and unavailable index buffers.
    pub fn last_sparse_selection(&self) -> Result<Vec<i32>, BackendError> {
        let (_, ratio, budget) = self.qsa_shape.ok_or_else(|| invalid("QSA required"))?;
        if self.position / ratio <= budget / ratio {
            return Err(invalid("dense position"));
        }
        let n = budget + self.position % ratio;
        self.stream
            .clone_dtoh(&self._qsa[0].selected.slice(..n))
            .map_err(|e| driver_err("selection download", &e))
    }

    /// Research probe only. Round the populated FP32 KV rows through a
    /// symmetric per-group quantizer. Storage and kernels remain FP32.
    ///
    /// # Errors
    /// Rejects unsupported precision or a non-FP32 cache.
    pub fn round_kv_probe(&mut self, bits: u32) -> Result<(), BackendError> {
        if !matches!(bits, 4 | 8) || self.position == 0 {
            return Err(invalid("expected INT4 or INT8 probe"));
        }
        let q = ((1u32 << (bits - 1)) - 1) as f32;
        for layer in &mut self._layers {
            for kv in &mut layer._kv {
                let Kv::Device(v) = kv else {
                    return Err(invalid("FP32 KV required"));
                };
                let n = v.len() / self.max_context * self.position;
                let mut rows = v.slice_mut(..n);
                let mut data = self
                    .stream
                    .clone_dtoh(&rows)
                    .map_err(|e| driver_err("probe download", &e))?;
                for group in data.chunks_mut(64) {
                    let scale = group.iter().map(|x| x.abs()).fold(0f32, f32::max) / q;
                    if scale > 0.0 {
                        for x in group {
                            *x = (*x / scale).round().clamp(-q, q) * scale;
                        }
                    }
                }
                self.stream
                    .memcpy_htod(&data, &mut rows)
                    .map_err(|e| driver_err("probe upload", &e))?;
            }
        }
        self.stream
            .synchronize()
            .map_err(|e| driver_err("probe barrier", &e))
    }
}
