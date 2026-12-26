//! Differential and CPU checks for trusted PTX. The same fixtures exercise
//! archived controls, cross-architecture images and the production bundle.
use super::*;
use cudarc::driver::{CudaModule, CudaSlice, DevicePtr, DeviceRepr};
use half::f16;
use std::collections::HashMap;
mod attention;
mod projection;
mod recurrent;
mod semantic;
mod training;

struct Image {
    module: Arc<CudaModule>,
    kernels: HashMap<String, CudaFunction>,
    digest: blake3::Hash,
}

impl Image {
    fn open(d: &Driver, path: &str) -> Result<Self> {
        let source = std::fs::read_to_string(path)?;
        let digest = blake3::hash(source.as_bytes());
        eprintln!("{path} blake3={digest}");
        let module = d.stream.context().load_module(Ptx::from_src(source))?;
        Ok(Self {
            module,
            kernels: HashMap::new(),
            digest,
        })
    }

    fn function(&mut self, name: &str) -> Result<&CudaFunction> {
        if !self.kernels.contains_key(name) {
            self.kernels
                .insert(name.into(), self.module.load_function(name)?);
        }
        Ok(&self.kernels[name])
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [kind, reference, candidate, options @ ..] = args else {
        anyhow::bail!(
            "expected check attention|head|qkv|delta|external|semantic REF.ptx TEST.ptx [tiled|time|long|coop|check]"
        );
    };
    let mode = match options {
        [] => "",
        [opt] => opt.as_str(),
        _ => anyhow::bail!("too many options"),
    };
    ensure!(
        matches!(
            (kind.as_str(), mode),
            ("qkv", "" | "coop")
                | ("attention", "" | "tiled" | "time" | "long")
                | ("head", "" | "check")
                | ("delta" | "external" | "semantic", "")
        ),
        "unknown check arguments"
    );
    let d = Driver::open()?;
    let mut images = [Image::open(&d, reference)?, Image::open(&d, candidate)?];
    ensure!(
        kind == "qkv" || images[0].digest != images[1].digest,
        "identical differential inputs"
    );
    match kind.as_str() {
        "attention" => attention::run(&d, &mut images, mode),
        "head" => projection::head(&d, &mut images, mode == "check"),
        "qkv" => projection::qkv(&d, &mut images, mode == "coop"),
        "external" => training::run(&d, &mut images),
        "delta" => recurrent::run(&d, &mut images),
        "semantic" => semantic::run(&d, &mut images),
        _ => unreachable!(),
    }
}

fn grid(x: usize, y: usize, threads: usize, shared: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: shared as u32,
    }
}

fn compare(label: &str, want: &[f32], got: &[f32], tol: f32) -> Result<f32> {
    ensure!(want.len() == got.len(), "{label} length mismatch");
    let mut worst = 0f32;
    for (i, (&a, &b)) in want.iter().zip(got).enumerate() {
        let err = (a - b).abs();
        let same = if tol == 0. {
            a.to_bits() == b.to_bits()
        } else {
            err <= tol
        };
        ensure!(
            err.is_finite() && same,
            "{label} at {i}: {a:?} ({:08x}) vs {b:?} ({:08x})",
            a.to_bits(),
            b.to_bits()
        );
        worst = worst.max(err);
    }
    Ok(worst)
}

fn tree(sums: &mut [f32]) -> f32 {
    assert!(sums.len().is_power_of_two());
    let mut stride = sums.len() / 2;
    while stride > 0 {
        for i in 0..stride {
            sums[i] += sums[i + stride];
        }
        stride /= 2;
    }
    sums[0]
}

fn download<T: DeviceRepr>(d: &Driver, buf: &CudaSlice<T>) -> Result<Vec<T>> {
    let data = d.stream.clone_dtoh(buf)?;
    d.stream.synchronize()?;
    Ok(data)
}

// Typed storage for mixed precision checks. Cudarc's launch builder borrows
// each parameter through dispatch. The allocations stay live until readback.
enum Arg<'a> {
    Buffer(&'a CudaSlice<u8>),
    Word(u32),
    Wide(u64),
}

fn bytes(data: &[f32], half: bool) -> Vec<u8> {
    if half {
        data.iter()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect()
    } else {
        data.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

fn floats(data: &[u8]) -> Vec<f32> {
    assert!(data.len().is_multiple_of(4));
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}

fn check_widths(f: &CudaFunction, args: &[Arg<'_>]) -> Result<()> {
    let mut count = 0;
    // SAFETY: f holds its module and each result pointer is writable.
    unsafe {
        sys::cuFuncGetParamCount(f.cu_function(), &mut count).result()?;
    }
    ensure!(
        args.len() == count,
        "expected {count} arguments, got {}",
        args.len()
    );
    for (i, arg) in args.iter().enumerate() {
        let (mut offset, mut size) = (0, 0);
        // SAFETY: the parameter index is in range and the outputs are distinct.
        unsafe {
            sys::cuFuncGetParamInfo(f.cu_function(), i, &mut offset, &mut size).result()?;
        }
        ensure!(
            size == if matches!(arg, Arg::Word(_)) { 4 } else { 8 },
            "parameter {i} size {size}"
        );
    }
    Ok(())
}

// All accesses are ordered on a single stream. Separate host references
// exercise both modules with the same inputs and independent output buffers.
fn dispatch(
    d: &Driver,
    image: &mut Image,
    name: &str,
    cfg: LaunchConfig,
    args: &[Arg<'_>],
) -> Result<()> {
    let f = image.function(name)?;
    check_widths(f, args)?;
    let mut launch = d.stream.launch_builder(f);
    for arg in args {
        match arg {
            Arg::Buffer(buf) => launch.arg(*buf),
            Arg::Word(value) => launch.arg(value),
            Arg::Wide(value) => launch.arg(value),
        };
    }
    // SAFETY: only internal fixed fixtures call this function. Their buffer
    // sizes, access modes and grids follow the reviewed launch inventory.
    // Buffers are disjoint except for repeated read-only inputs and remain
    // alive on the one ordered stream through synchronization.
    unsafe {
        launch.launch(cfg)?;
    }
    d.stream.synchronize()?;
    Ok(())
}

fn compare_bytes(label: &str, want: &[u8], got: &[u8]) -> Result<()> {
    ensure!(want.len() == got.len(), "{label} byte length mismatch");
    if let Some(i) = want.iter().zip(got).position(|(a, b)| a != b) {
        anyhow::bail!("{label} at byte {i}: {:02x} vs {:02x}", want[i], got[i]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comparisons_reject_missing_writes_and_bad_shapes() {
        assert!(compare("bits", &[-0.], &[0.], 0.).is_err());
        assert!(compare("nan", &[f32::NAN], &[f32::NAN], 1e-5).is_err());
        assert!(compare("inf", &[1.], &[f32::INFINITY], 1e-5).is_err());
        assert!(compare("size", &[1.], &[], 1e-5).is_err());
        assert!(compare("error", &[0.], &[0.000011], 1e-5).is_err());
        assert!(compare("boundary", &[0.], &[1e-5], 1e-5).is_ok());
        assert!(compare_bytes("truncated", &[0, 1], &[0]).is_err());
        assert!(compare_bytes("tail", &[0, 1], &[0, 2]).is_err());
        assert_eq!(floats(&bytes(&[2., -3.5], false)), [2., -3.5]);
        assert_eq!(bytes(&[1., -2.], true), [0, 60, 0, 192]);
    }
}
