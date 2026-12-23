//! EAT-O dispatch for resident leaves. The host owns no shadow parameters.
use super::{BackendError, CudaBackend, CudaSlice, DeviceGradients, DeviceTensor, Ordering};
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tritium_train::{Checkpoint, Eat, LeafCheckpoint};

fn driver(e: cudarc::driver::DriverError) -> BackendError {
    BackendError::Backend(format!("resident EAT-O: {e}"))
}

struct Leaf {
    weights: DeviceTensor,
    residual: CudaSlice<i32>,
}

/// Ternary parameters and EAT-O carry on one CUDA backend. Build with
/// `TRITIUM_EAT_OXIDE_PTX`. Use the same leaf order for the tape and TOPT.
/// A failed device update invalidates this collection until restored.
pub struct ResidentTrits<'a> {
    backend: &'a CudaBackend,
    leaves: Vec<Leaf>,
    completed: u64,
    validate: CudaFunction,
    update: CudaFunction,
    invalid: CudaSlice<u32>,
    poisoned: bool,
}

impl<'a> ResidentTrits<'a> {
    /// Upload a TOPT checkpoint, including a step-zero checkpoint for new weights.
    /// # Errors
    /// Rejects empty, oversized or nonternary leaves, mismatched residuals,
    /// unsupported devices and driver failures.
    pub fn upload(
        backend: &'a CudaBackend,
        state: &Checkpoint<Vec<i32>>,
    ) -> Result<Self, BackendError> {
        let stream = backend.stream();
        let floor = if cfg!(oxide_sm75) {
            (7, 5)
        } else if cfg!(oxide_sm80) {
            (8, 0)
        } else {
            (8, 9)
        };
        if stream.context().compute_capability().map_err(driver)? < floor {
            return Err(BackendError::InvalidInput(
                "EAT-O requires a device compatible with its kernel image".into(),
            ));
        }
        if state.leaves.is_empty()
            || state.leaves.iter().any(|l| {
                l.param.is_empty()
                    || l.param.len() > i32::MAX as usize
                    || l.state.len() != l.param.len()
                    || !l.param.iter().all(|&x| matches!(x, -1.0 | 0.0 | 1.0))
            })
        {
            return Err(BackendError::InvalidInput(
                "invalid ternary checkpoint".into(),
            ));
        }
        let module = stream
            .context()
            .load_module(Ptx::from_src(include_str!(concat!(
                env!("OUT_DIR"),
                "/eat.ptx"
            ))))
            .map_err(driver)?;
        let mut leaves = Vec::with_capacity(state.leaves.len());
        for l in &state.leaves {
            leaves.push(Leaf {
                weights: DeviceTensor::upload(backend, &l.param)?,
                residual: stream.clone_htod(&l.state).map_err(driver)?,
            });
        }
        Ok(Self {
            backend,
            leaves,
            completed: state.step,
            validate: module.load_function("eat_validate").map_err(driver)?,
            update: module.load_function("eat_step").map_err(driver)?,
            invalid: stream.alloc_zeros(1).map_err(driver)?,
            poisoned: false,
        })
    }

    fn ready(&self) -> Result<(), BackendError> {
        if self.poisoned {
            return Err(BackendError::Backend(
                "restore failed EAT-O update from checkpoint".into(),
            ));
        }
        Ok(())
    }

    /// Borrow a parameter for [super::DeviceTape::leaf_device].
    /// # Errors
    /// Rejects an invalid index or an incomplete update.
    pub fn parameter(&self, index: usize) -> Result<&DeviceTensor, BackendError> {
        self.ready()?;
        self.leaves
            .get(index)
            .map(|l| &l.weights)
            .ok_or_else(|| BackendError::InvalidInput("EAT-O leaf out of range".into()))
    }

    /// Copy the complete state to host for the existing TOPT writer.
    /// # Errors
    /// Rejects incomplete updates and driver failures.
    pub fn checkpoint(&self) -> Result<Checkpoint<Vec<i32>>, BackendError> {
        self.ready()?;
        let mut leaves = Vec::with_capacity(self.leaves.len());
        for l in &self.leaves {
            leaves.push(LeafCheckpoint {
                param: l.weights.download(self.backend)?,
                state: self
                    .backend
                    .stream()
                    .clone_dtoh(&l.residual)
                    .map_err(driver)?,
            });
        }
        Ok(Checkpoint {
            step: self.completed,
            leaves,
        })
    }

    /// Consume [super::DeviceTape::xent_backward_device] gradients in leaf order.
    /// Only the four-byte validation flag crosses to the host each step.
    /// # Errors
    /// Rejects gaps, wrong shapes or contexts, nonfinite gradients and driver failures.
    pub fn step(
        &mut self,
        opt: Eat,
        grads: DeviceGradients,
        step: u64,
    ) -> Result<(), BackendError> {
        self.ready()?;
        if self.completed.checked_add(1) != Some(step) || grads.len() != self.leaves.len() {
            return Err(BackendError::InvalidInput(
                "unexpected EAT-O step or leaf count".into(),
            ));
        }
        for (l, g) in self.leaves.iter().zip(&grads.bufs) {
            if !self.backend.same_context(g) || g.len() != l.weights.len() {
                return Err(BackendError::InvalidInput(
                    "EAT-O gradient context or length mismatch".into(),
                ));
            }
        }
        let stream = self.backend.stream();
        stream.memset_zeros(&mut self.invalid).map_err(driver)?;
        for g in &grads.bufs {
            let n = g.len() as i32;
            // SAFETY: upload and shape checks bound n. The kernel only reads
            // the gradient and atomically sets the single shared status word.
            #[allow(unsafe_code)]
            unsafe {
                stream
                    .launch_builder(&self.validate)
                    .arg(g)
                    .arg(&n)
                    .arg(&mut self.invalid)
                    .launch(LaunchConfig::for_num_elems(n as u32))
                    .map_err(driver)?;
            }
        }
        if stream.clone_dtoh(&self.invalid).map_err(driver)?[0] != 0 {
            return Err(BackendError::InvalidInput(
                "nonfinite EAT-O gradient".into(),
            ));
        }
        self.poisoned = true;
        let units = opt.units_per_gradient();
        for (l, g) in self.leaves.iter_mut().zip(&grads.bufs) {
            let n = g.len() as i32;
            l.weights.version.generation.fetch_add(1, Ordering::AcqRel);
            // SAFETY: disjoint owned allocations with identical checked
            // lengths. Only this kernel mutates the validated ternary buffer.
            #[allow(unsafe_code)]
            unsafe {
                stream
                    .launch_builder(&self.update)
                    .arg(&mut l.weights.buf)
                    .arg(g)
                    .arg(&mut l.residual)
                    .arg(&n)
                    .arg(&units)
                    .launch(LaunchConfig::for_num_elems(n as u32))
                    .map_err(driver)?;
            }
        }
        stream.synchronize().map_err(driver)?;
        self.completed = step;
        self.poisoned = false;
        Ok(())
    }
}

impl core::fmt::Debug for ResidentTrits<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ResidentTrits")
            .field("leaves", &self.leaves.len())
            .field("completed", &self.completed)
            .field("poisoned", &self.poisoned)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::{DeviceBackwardStats, DeviceTape};
    use tritium_train::{
        Optimizer,
        checkpoint::{read_checkpoint, write_checkpoint},
    };

    fn gradients(b: &CudaBackend, host: &[Vec<f32>]) -> DeviceGradients {
        DeviceGradients {
            bufs: host.iter().map(|g| b.dev_upload(g).unwrap()).collect(),
            stats: DeviceBackwardStats::default(),
        }
    }

    #[test]
    fn resident_eat_matches_host_and_resumes() {
        let backend = CudaBackend::new(0).unwrap();
        let opt = Eat::new(0.25);
        let mut state = Checkpoint {
            step: 0,
            leaves: vec![
                LeafCheckpoint {
                    param: vec![0.; 1025],
                    state: vec![0; 1025],
                },
                LeafCheckpoint {
                    param: vec![1., -1.],
                    state: vec![i32::MAX, i32::MIN],
                },
            ],
        };
        let mut resident = ResidentTrits::upload(&backend, &state).unwrap();
        let mut invalid = state.clone();
        invalid.leaves[1].param[0] = 0.25;
        assert!(ResidentTrits::upload(&backend, &invalid).is_err());
        let mut g = vec![vec![-2.; 1025], vec![f32::MAX, -f32::MAX]];
        for step in [0, 2] {
            assert!(resident.step(opt, gradients(&backend, &g), step).is_err());
        }
        for bad in [vec![0.], vec![0., f32::NAN], vec![f32::INFINITY, 1.]] {
            let bad = vec![g[0].clone(), bad];
            assert!(resident.step(opt, gradients(&backend, &bad), 1).is_err());
            assert_eq!(resident.checkpoint().unwrap(), state);
        }
        for step in 1..=17 {
            g[0][1] = 2.;
            g[0][2] = -1e-15;
            g[0][1024] = if step % 2 == 0 { 3.9 } else { -4.2 };
            resident.step(opt, gradients(&backend, &g), step).unwrap();
            for (leaf, grad) in state.leaves.iter_mut().zip(&g) {
                opt.step(step, &mut leaf.param, grad, &mut leaf.state);
            }
            state.step = step;
            let bytes = write_checkpoint(&opt, &resident.checkpoint().unwrap());
            assert_eq!(bytes, write_checkpoint(&opt, &state));
            if step == 9 {
                resident = ResidentTrits::upload(&backend, &read_checkpoint(&opt, &bytes).unwrap())
                    .unwrap();
            }
            g[1].reverse();
        }
    }

    #[test]
    fn resident_eat_trains_from_device_tape() {
        let backend = CudaBackend::new(0).unwrap();
        let opt = Eat::new(1.);
        let state = Checkpoint {
            step: 0,
            leaves: vec![LeafCheckpoint {
                param: vec![0.; 4],
                state: opt.init_state(4),
            }],
        };
        let mut resident = ResidentTrits::upload(&backend, &state).unwrap();
        let target = DeviceTensor::upload(&backend, &[1., 0., 0., 1.]).unwrap();
        let begin = std::time::Instant::now();
        for step in 1..=32 {
            let mut tape = DeviceTape::new(&backend, 4).unwrap();
            let x = tape.leaf_device(&target).unwrap();
            let w = tape.leaf_device(resident.parameter(0).unwrap()).unwrap();
            let logits = tape.matmul(x, w, 2, 2, 2).unwrap();
            let grads = tape
                .xent_backward_device(logits, &target, 2, 2, &[w])
                .unwrap();
            resident.step(opt, grads, step).unwrap();
        }
        eprintln!("32 resident tape steps {:?}", begin.elapsed());
        let out = resident.checkpoint().unwrap();
        assert_eq!(out.step, 32);
        assert_eq!(out.leaves[0].param, [1., -1., -1., 1.]);
    }
}
