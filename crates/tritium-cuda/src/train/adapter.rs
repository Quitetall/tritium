//! Opt-in packed rank correction for inference and first-order training.
use super::{BackendError, CudaBackend, CudaSlice, DeviceTensor, DeviceTensorVersion};
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::{Arc, atomic::AtomicU64};

fn driver(e: cudarc::driver::DriverError) -> BackendError {
    BackendError::Backend(format!("resident adapter: {e}"))
}
fn invalid() -> BackendError {
    BackendError::InvalidInput("invalid adapter layout, slot or device".into())
}

fn size(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b)
        .filter(|&v| v > 0 && v <= i32::MAX as usize)
        .ok_or_else(invalid)
}

/// Two resident D2 corrections to one frozen row-major FP32 matrix.
/// Requires a source-pinned extended image bundle. See ADR 0206.
pub struct ResidentAdapter<'a> {
    backend: &'a CudaBackend,
    weight: CudaSlice<f32>,
    packed: CudaSlice<u8>,
    slots: CudaSlice<u32>,
    rows: u32,
    cols: u32,
    rank: u32,
    gain: f32,
    project: CudaFunction,
    hidden: CudaFunction,
    factors: CudaFunction,
    input: CudaFunction,
}

impl std::fmt::Debug for ResidentAdapter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidentAdapter")
            .field("shape", &[self.rows, self.cols, self.rank])
            .field("gain", &self.gain)
            .field("resident_bytes", &self.resident_bytes())
            .finish_non_exhaustive()
    }
}

impl<'a> ResidentAdapter<'a> {
    /// Payload bytes in owned resident allocations, excluding driver overhead and scratch.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.weight.len() * size_of::<f32>()
            + self.packed.len()
            + self.slots.len() * size_of::<u32>()
    }

    /// Upload an N×K base and two packed slots, each containing B[N,R] then A[R,K].
    /// Low two bits first, codes 0, 1 and 2 denote negative, zero and positive.
    /// # Errors
    /// Rejects malformed geometry, nonfinite weights or gain, and incompatible images.
    pub fn upload(
        backend: &'a CudaBackend,
        weight: &[f32],
        packed: &[u8],
        shape: [usize; 3],
        gain: f32,
    ) -> Result<Self, BackendError> {
        let [m, n, r] = shape;
        let count = size(m.checked_add(n).ok_or_else(invalid)?, r)?;
        if r > 32
            || !count.is_multiple_of(4)
            || weight.len() != size(m, n)?
            || packed.len() != count / 2
            || !gain.is_finite()
            || !weight.iter().all(|x| x.is_finite())
            || packed.iter().any(|&x| (x & (x >> 1) & 0x55) != 0)
        {
            return Err(invalid());
        }
        let s = backend.stream();
        if s.context().compute_capability().map_err(driver)? < crate::cuda::image_floor() {
            return Err(invalid());
        }
        let module = s
            .context()
            .load_module(Ptx::from_src(include_str!(concat!(
                env!("OUT_DIR"),
                "/value.ptx"
            ))))
            .map_err(driver)?;
        Ok(Self {
            backend,
            weight: backend.dev_upload(weight)?,
            packed: s.clone_htod(packed).map_err(driver)?,
            slots: s.clone_htod(&[0u32, 1, 2]).map_err(driver)?,
            rows: m as u32,
            cols: n as u32,
            rank: r as u32,
            gain,
            project: module.load_function("value_project").map_err(driver)?,
            hidden: module.load_function("value_hidden").map_err(driver)?,
            factors: module.load_function("value_factors").map_err(driver)?,
            input: module.load_function("value_input").map_err(driver)?,
        })
    }

    fn check(&self, x: &DeviceTensor, slot: usize) -> Result<u32, BackendError> {
        let n = self.cols as usize;
        if slot > 2 || !self.backend.same_context(&x.buf) || !x.len().is_multiple_of(n) {
            return Err(invalid());
        }
        let batch = x.len() / n;
        for d in [self.rows, self.cols, self.rank] {
            size(batch, d as usize)?;
        }
        Ok(batch as u32)
    }

    fn tensor(buf: CudaSlice<f32>) -> DeviceTensor {
        DeviceTensor {
            buf,
            version: Arc::new(DeviceTensorVersion {
                generation: AtomicU64::new(0),
            }),
        }
    }

    /// Compute XWᵀ + gain × (XAᵀ)Bᵀ on the backend stream. Slot 2 bypasses the adapter.
    /// # Errors
    /// Returns an error for invalid geometry, context, slot, allocation or launch.
    pub fn forward(&self, x: &DeviceTensor, slot: usize) -> Result<DeviceTensor, BackendError> {
        let batch = self.check(x, slot)?;
        let mut y = self
            .backend
            .dev_alloc_zeros(size(batch as usize, self.rows as usize)?)?;
        let selected = self.slots.slice(slot..slot + 1);
        let s = self.backend.stream();
        // SAFETY: check bounds all matrix extents. One 256-thread block per input
        // row writes a distinct output row. The validated rank fits shared storage.
        #[allow(unsafe_code)]
        unsafe {
            s.launch_builder(&self.project)
                .arg(&x.buf)
                .arg(&self.weight)
                .arg(&self.packed)
                .arg(&selected)
                .arg(&mut y)
                .arg(&self.rows)
                .arg(&self.cols)
                .arg(&self.rank)
                .arg(&self.gain)
                .launch(LaunchConfig {
                    grid_dim: (batch, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(driver)?;
        }
        Ok(Self::tensor(y))
    }

    /// Return the input gradient and the selected slot's flat [dB, dA] gradient.
    /// Supply the same X and slot as forward. Slot 2 returns zero factor gradients.
    /// # Errors
    /// Rejects mismatched gradients or streams and propagates driver failures.
    pub fn backward(
        &self,
        x: &DeviceTensor,
        dy: &DeviceTensor,
        slot: usize,
    ) -> Result<(DeviceTensor, DeviceTensor), BackendError> {
        let batch = self.check(x, slot)?;
        if !self.backend.same_context(&dy.buf)
            || dy.len() != size(batch as usize, self.rows as usize)?
        {
            return Err(invalid());
        }
        let hlen = size(batch as usize, self.rank as usize)?;
        let flen = self.packed.len() * 2;
        let mut h = self.backend.dev_alloc_zeros(hlen)?;
        let mut g = self.backend.dev_alloc_zeros(hlen)?;
        let mut dx = self.backend.dev_alloc_zeros(x.len())?;
        let mut df = self.backend.dev_alloc_zeros(flen)?;
        let selected = self.slots.slice(slot..slot + 1);
        let s = self.backend.stream();
        // SAFETY: all buffers are resident in this context and dimensions were
        // checked above. Separate outputs and ordered launches preserve h and g.
        #[allow(unsafe_code)]
        unsafe {
            s.launch_builder(&self.hidden)
                .arg(&x.buf)
                .arg(&dy.buf)
                .arg(&self.packed)
                .arg(&selected)
                .arg(&mut h)
                .arg(&mut g)
                .arg(&self.rows)
                .arg(&self.cols)
                .arg(&self.rank)
                .arg(&batch)
                .arg(&self.gain)
                .launch(LaunchConfig::for_num_elems(hlen as u32))
                .map_err(driver)?;
            s.launch_builder(&self.factors)
                .arg(&x.buf)
                .arg(&dy.buf)
                .arg(&h)
                .arg(&g)
                .arg(&mut df)
                .arg(&self.rows)
                .arg(&self.cols)
                .arg(&self.rank)
                .arg(&batch)
                .arg(&self.gain)
                .launch(LaunchConfig::for_num_elems(flen as u32))
                .map_err(driver)?;
            s.launch_builder(&self.input)
                .arg(&self.weight)
                .arg(&dy.buf)
                .arg(&self.packed)
                .arg(&selected)
                .arg(&g)
                .arg(&mut dx)
                .arg(&self.rows)
                .arg(&self.cols)
                .arg(&self.rank)
                .arg(&batch)
                .launch(LaunchConfig::for_num_elems(x.len() as u32))
                .map_err(driver)?;
        }
        Ok((Self::tensor(dx), Self::tensor(df)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the extended production CUDA image and a guarded GPU"]
    fn resident_adapter_roundtrip() -> Result<(), BackendError> {
        let backend = CudaBackend::new(0)?;
        let w = [1., 0., 0., 1.];
        let p = [0xaa, 0x00]; // two all-positive / all-negative rank-one factorizations
        let a = ResidentAdapter::upload(&backend, &w, &p, [2, 2, 1], 0.5)?;
        assert_eq!(a.resident_bytes(), 30);
        let x = DeviceTensor::upload(&backend, &[1., 3., 2., 4.])?;
        let dy = DeviceTensor::upload(&backend, &[1., 1., 1., 1.])?;
        for slot in 0..3 {
            let out = a.forward(&x, slot)?.download(&backend)?;
            let (dx, df) = a.backward(&x, &dy, slot)?;
            let sign = if slot == 0 { 1. } else { -1. };
            if slot == 2 {
                assert_eq!(out, [1., 3., 2., 4.]);
                assert_eq!(dx.download(&backend)?, [1.; 4]);
                assert_eq!(df.download(&backend)?, [0.; 4]);
            } else {
                assert_eq!(out, [3., 5., 5., 7.]);
                assert_eq!(dx.download(&backend)?, [2.; 4]);
                assert_eq!(
                    df.download(&backend)?,
                    [5. * sign, 5. * sign, 3. * sign, 7. * sign]
                );
            }
        }
        assert!(a.forward(&x, 3).is_err());
        assert!(ResidentAdapter::upload(&backend, &w, &[0xff, 0], [2, 2, 1], 1.).is_err());
        assert!(ResidentAdapter::upload(&backend, &w, &p, [usize::MAX, 2, 1], 1.).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the extended production CUDA image and a guarded GPU"]
    fn resident_adapter_nonuniform() -> Result<(), BackendError> {
        let backend = CudaBackend::new(0)?;
        let (m, n, r, batch) = (259usize, 17usize, 4usize, 3usize);
        let vals = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i * seed + i / 7) % 5) as f32 - 2.)
                .collect()
        };
        let w = vals(m * n, 3);
        let x = vals(batch * n, 2);
        let dy = vals(batch * m, 4);
        let count = (m + n) * r;
        let codes: Vec<u8> = (0..2 * count)
            .map(|i| ((i + i / 11 + i / count) % 3) as u8)
            .collect();
        let packed: Vec<_> = codes
            .chunks_exact(4)
            .map(|t| t[0] | (t[1] << 2) | (t[2] << 4) | (t[3] << 6))
            .collect();
        let adapter = ResidentAdapter::upload(&backend, &w, &packed, [m, n, r], 0.5)?;
        let xd = DeviceTensor::upload(&backend, &x)?;
        let gd = DeviceTensor::upload(&backend, &dy)?;
        for slot in 0..2 {
            let f = |j: usize| f32::from(codes[slot * count + j]) - 1.;
            let mut out = vec![0.; batch * m];
            let mut dx = vec![0.; batch * n];
            let mut df = vec![0.; count];
            for t in 0..batch {
                for i in 0..m {
                    let value = dy[t * m + i];
                    for j in 0..n {
                        let input = x[t * n + j];
                        let mut weight = w[i * n + j];
                        for k in 0..r {
                            let l = i * r + k;
                            let h = m * r + k * n + j;
                            weight += 0.5 * f(l) * f(h);
                            df[l] += 0.5 * value * f(h) * input;
                            df[h] += 0.5 * value * f(l) * input;
                        }
                        out[t * m + i] += weight * input;
                        dx[t * n + j] += weight * value;
                    }
                }
            }
            let y = adapter.forward(&xd, slot)?;
            let (xg, fg) = adapter.backward(&xd, &gd, slot)?;
            assert_eq!(y.download(&backend)?, out);
            assert_eq!(xg.download(&backend)?, dx);
            assert_eq!(fg.download(&backend)?, df);
        }
        assert!(adapter.backward(&xd, &xd, 0).is_err());
        Ok(())
    }
}
