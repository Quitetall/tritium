//! Driver-only parity probes. Run with trusted PTX from a pinned producer.
//! Timings include dispatch gaps. Validation never contributes to event time.
use anyhow::{Result, ensure};
use cudarc::{
    driver::{CudaContext, CudaEvent, CudaFunction, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::Ptx,
};
use std::{path::Path, sync::Arc};

mod checks;
mod eat;
mod gemv;
mod general;
mod residual;
mod sparse;

const MAX: usize = 1 << 24;
const SIZES: [usize; 13] = [
    0, 1, 31, 32, 33, 255, 256, 257, 4096, 4099, 65536, 1048576, MAX,
];

/// Match the original mt19937 fixtures, including the order of raw draws.
struct Random {
    state: [u32; 624],
    index: usize,
}

impl Random {
    fn new(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let pair = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (pair >> 1)
                    ^ if pair & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }
}

struct Driver {
    stream: Arc<CudaStream>,
    start: CudaEvent,
    end: CudaEvent,
}

impl Driver {
    fn open() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: all buffers and launches use this one nonblocking stream.
        // Explicit synchronization precedes every CPU inspection.
        unsafe {
            ctx.disable_event_tracking();
        }
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        Ok(Self {
            stream: ctx.new_stream()?,
            start: ctx.new_event(flags)?,
            end: ctx.new_event(flags)?,
        })
    }

    fn function(&self, path: &str, name: &str) -> Result<CudaFunction> {
        let src = std::fs::read_to_string(Path::new(path))?;
        eprintln!("{path} {name} blake3={}", blake3::hash(src.as_bytes()));
        let f = self
            .stream
            .context()
            .load_module(Ptx::from_src(src))?
            .load_function(name)?;
        eprintln!("{name} registers {}", f.num_regs()?);
        Ok(f)
    }

    fn time(&self, mut action: impl FnMut() -> Result<()>) -> Result<f64> {
        self.start.record(&self.stream)?;
        action()?;
        self.end.record(&self.stream)?;
        let us = f64::from(self.start.elapsed_ms(&self.end)?) * 1000.;
        ensure!(us.is_finite() && us > 0., "invalid CUDA event time");
        Ok(us)
    }
}

fn config(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn paired(
    n: usize,
    pairs: usize,
    mut measure: impl FnMut(usize, usize) -> Result<f64>,
) -> Result<()> {
    if pairs == 0 || n < 256 || !n.is_power_of_two() {
        return Ok(());
    }
    let batch = ((1 << 25) / n).clamp(8, 256);
    for p in 0..pairs + 2 {
        let first = p % 2;
        let mut us = [0.; 2];
        for k in [first, 1 - first] {
            us[k] = measure(k, batch)? / batch as f64;
        }
        if p >= 2 {
            println!("{n},{},{first},{batch},{:.9},{:.9}", p - 2, us[0], us[1]);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [command, path] = args.as_slice()
        && command == "sparse"
    {
        return sparse::run(&Driver::open()?, path);
    }
    if let [command, name] = args.as_slice()
        && command == "general-cpu"
    {
        return general::run(name);
    }
    if let [command, tail @ ..] = args.as_slice()
        && command == "check"
    {
        return checks::run(tail);
    }
    let [mode, reference, candidate, pairs, rest @ ..] = args.as_slice() else {
        anyhow::bail!("expected residual|eat|gemv REF.ptx CANDIDATE.ptx PAIRS [WARPS READ.ptx]");
    };
    let pairs: usize = pairs.parse()?;
    ensure!(pairs <= 10_000, "pair count out of range");
    let d = Driver::open()?;
    match (mode.as_str(), rest) {
        ("residual", []) => residual::run(&d, reference, candidate, pairs),
        ("eat", []) => eat::run(&d, reference, candidate, pairs),
        ("gemv", [warps, read]) => gemv::run(&d, reference, candidate, pairs, warps.parse()?, read),
        _ => anyhow::bail!("wrong parity arguments"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_standard_mt19937() {
        let mut rng = Random::new(5489);
        assert_eq!(rng.next(), 3499211612);
        for _ in 1..9999 {
            rng.next();
        }
        assert_eq!(rng.next(), 4123659995);
    }

    #[test]
    fn alternating_pairs_and_warmups() {
        let mut calls = vec![];
        for n in SIZES {
            paired(n, 2, |k, batch| {
                calls.push((n, k, batch));
                Ok(1.)
            })
            .unwrap();
        }
        assert_eq!(calls.len(), 5 * 4 * 2);
        assert_eq!(
            calls[..4],
            [(256, 0, 256), (256, 1, 256), (256, 1, 256), (256, 0, 256)]
        );
        assert_eq!(calls.last(), Some(&(MAX, 0, 8)));
    }
}
