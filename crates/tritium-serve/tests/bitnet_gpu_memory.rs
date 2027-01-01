//! BitNet's `gpu` tier against the device memory the CUDA backend really holds
//! (manual, gated). Build with `--features e2e,cuda`, then set
//! `TRITIUM_SERVE_E2E=1` and `TRITIUM_MODEL_PATH=<BitNet GGUF>`.
//!
//! It loads the model through the serve path, reads one prompt as long as the
//! context and decodes until the context is full, then compares the CUDA
//! memory pool's high-water mark with `--identify`. The pool holds every
//! allocation the backend makes, and nothing of the CUDA context.
#![cfg(all(feature = "e2e", feature = "cuda"))]

use std::path::Path;

use tritium_serve::identify::{Binary, identify_for};
use tritium_serve::{GenRequest, Generator, RunnerGenerator, Sampling};

#[test]
#[ignore = "real model on CUDA: set TRITIUM_SERVE_E2E=1 + TRITIUM_MODEL_PATH=<BitNet GGUF>"]
fn bitnet_gpu_tier_covers_the_measured_peak() {
    assert_eq!(
        std::env::var("TRITIUM_SERVE_E2E").as_deref(),
        Ok("1"),
        "explicitly selected real-model tests require TRITIUM_SERVE_E2E=1; missing inputs are not a pass"
    );
    let path = std::env::var("TRITIUM_MODEL_PATH").expect("TRITIUM_MODEL_PATH must name a GGUF");
    let id = identify_for(Path::new(&path), Binary { cuda: true }).expect("identify");
    let tier = id
        .context
        .tiers
        .iter()
        .find(|t| t.name == "gpu")
        .expect("gpu tier");
    let reported = tier.vram_bytes.expect("gpu vram_bytes");
    let ctx = usize::try_from(tier.max_ctx).unwrap();

    // A second backend on the same device reads the shared memory pool.
    let probe = tritium_cuda::CudaBackend::new(0).expect("CUDA device");
    let (device, memory) = probe.start_memory_telemetry().expect("pool telemetry");
    let start = memory.reset_synchronized().unwrap();

    let bytes = std::fs::read(&path).expect("read model");
    let file = tritium_format::read_gguf(&bytes).expect("GGUF");
    let backend = tritium_cuda::CudaBackend::new(0).expect("CUDA backend");
    let runner = tritium_nn::ModelRunner::load(&file, &bytes, Box::new(backend)).expect("load");
    drop(bytes);
    let loaded = memory.sample_synchronized().unwrap();

    // Leave room for a few decode steps, so the decode graph is captured.
    let decode = 8;
    let request = GenRequest {
        prompt_tokens: (0..ctx - decode)
            .map(|i| 1000 + (i % 5000) as u32)
            .collect(),
        max_new: decode,
        sampling: Sampling::Greedy,
        stop_eos: false,
        logprobs: None,
    };
    let mut generator = RunnerGenerator::new(runner, u32::MAX);
    let mut steps = 0;
    generator
        .generate(&request, &mut |_| {
            steps += 1;
            true
        })
        .expect("generate");
    let done = memory.sample_synchronized().unwrap();
    drop(generator);

    let base = start.pool_used_current_bytes;
    let resident = loaded.pool_used_current_bytes - base;
    let peak = done.pool_used_high_water_bytes - base;
    let mib = |b: u64| b as f64 / f64::from(1 << 20);
    eprintln!(
        "{} ({}): ctx {ctx}, {steps} steps; pool resident after load {:.1} MiB, \
         after decode {:.1} MiB, peak {:.1} MiB; identify {:.1} MiB; \
         device used {:.1} MiB",
        device.device_name,
        device.pci_bus_id,
        mib(resident),
        mib(done.pool_used_current_bytes - base),
        mib(peak),
        mib(reported),
        mib(done.device_used_sample_bytes),
    );
    assert_eq!(
        steps, decode,
        "the context filled before the decode graph ran"
    );
    assert!(
        peak <= reported,
        "measured peak {peak} B exceeds the gpu tier's {reported} B"
    );
    // The tier may take the larger side of a card-dependent choice, but it
    // should not be a blanket overestimate.
    assert!(
        reported - peak <= reported / 10,
        "the gpu tier's {reported} B is more than 10% above the measured {peak} B"
    );
}
