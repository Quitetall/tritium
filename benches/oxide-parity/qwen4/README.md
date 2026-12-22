# Qwen4 Ada qualification (experimental)

This is a developer comparison of two builds of the **same** Qwen4 serving
path. It does not change the public inference API, installed launcher or
release gates. The baseline uses NVCC; the candidate embeds a pinned Oxide
module. There is no runtime compilation of Rust source by the serving process.

## Build and verify

Linux, RTX 4090, CUDA 13.5 with `ptxas`, `tileiras`, Compute Sanitizer,
Python 3.11+ and NumPy. Put LLVM's `opt`, `llc` and `llvm-link` on PATH.
Use a clean [CUDA Rust checkout](../README.md) at
`6450374d9b346a46c0de11f283ebd4d8db036622` and a trusted backend built
from that checkout. The device compiler uses 1.99.1 with rustc-dev; the
cuTile compiler uses Rust 1.98.0. Never export bootstrap to the host build.

```bash
# Set CUDA_RUST and WORK to absolute external source and build directories.
export CUDA_HOME=/opt/cuda CUDA_PATH=/opt/cuda
export CUDA_OXIDE_BACKEND="$WORK/compiler/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
timeout 540 priority-build env RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 \
  CARGO_TARGET_DIR="$WORK/compiler" cargo build --locked --target x86_64-unknown-linux-gnu \
  --manifest-path "$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/Cargo.toml"
# OUT must be a new empty directory outside the checkout.
mkdir -m 700 "$OUT"
timeout 580 priority-build just qwen4-oxide "$CUDA_RUST" "$OUT"
```

The gate builds baseline and candidate, locates the actual Cargo build
outputs, compares PTX argument layouts, runs memcheck and synccheck on
small resident-shape fixtures, checks graph replay, and exercises tiny
resident checkpoints including every rejection position. This is **not**
a whole-model sanitizer or speed test. The manual GitHub workflow runs
only from yellow on a provisioned GPU runner with offline caches, the two
compiler path variables and, for the optional model run, the five
`QWEN4_*` variables listed there. Never upload prompts or weights to CI.

For other developer binaries, set `TRITIUM_QWEN4_SERVING_PTX=$OUT/qwen4_oxide.ptx`
**at build time**. Only the reviewed byte digest is accepted; a changed
digest requires an explicit rebuild, comparison and pin change. Check-only
PTX and non-Ada execution are rejected. Unset image overrides and rebuild
with `TRITIUM_CUDA_BACKEND=nvcc` to restore NVCC. Keep the overlay-only comparison separate from the
all-Rust build in the kernel crate. For an isolated Q8 comparison,
append `--prior /absolute/path/to/previous.ptx` to q8_timing.py.
For widths divisible by 512, aligned Q8 projections use 16-byte loads.
The row kernel shares one decoded four-row weight tile across up to eight
activations. Tail warps and unaligned inputs have a general path. The HC
up projection reuses four streams of rank-256 weights; HC down tiles of
four or more tokens share weights. Exercise decode, verifier and prefill
shapes with device_checks.py.

For uniform two-plane B3 routed experts, aligned 2048- and 512-column
activations use a single 26-word pass per 256 columns. Each warp reuses
decoded words within pairs of slots for the same expert. The last word
of each plane contains 16 live inputs. The two FP16 scales for a plane
switch after column 127. Splitting word six into eight and twelve terms
keeps accumulation order identical to the reference. Other uniform
geometries and alignments retain the scalar path. The general image
still handles nonuniform allocation. Grouping improves reuse in prompt
and verifier batches. A single slot has no cross-token reuse.

Installed Ada builds require the new Qwen4 image. To evaluate privately
without changing the installed symlink, point `TRITIUM_CUDA_IMAGES` at
a complete freshly built images directory and select
`TRITIUM_CUDA_BACKEND=rust`. Do not substitute an older serving image.

After profile admission and graph setup, serving measures serial and
depth 1/2/3 rounds locally. One warmup and nine timed rounds per depth
are charged to load time. The fixed prefix and all calibration state
are discarded before serving. A losing local estimate disables the
corresponding draft; it never grants a previously denied profile.
Request-local timing uses a three-sample median per depth before the
20% update. Misses still affect acceptance immediately. The trace line
`Qwen4 local MTP seconds=` is emitted only with the existing trace switch.
A serial-only run is not MTP performance evidence.

## Measurement

Use the same trusted 40-layer P2 + Q8 + T2/B3 checkpoint, NVMe prepack,
[adaptive P2 profile](../../../docs/research/qwen4-native-mtp-2026-12-19.md),
34-request JSONL and serial response oracle. The two JSONL hashes are
pinned in paired.py. Use absolute paths. Reserve the GPU first. Do not evict
other users. For long runs use a supervised job with a timeout.

```bash
B=benches/oxide-parity/qwen4
timeout 120 priority-build python3 -B "$B/screen.py" "$OUT/qwen4_oxide.ptx" \
  "$OUT/qwen4_resident.ptx" "$CHECKPOINT"
timeout 180 priority-build python3 -B "$B/q8_timing.py" "$OUT"
timeout 3600 heavy python3 -B "$B/paired.py" --baseline "$OUT/baseline" \
  --oxide "$OUT/oxide" --profile "$PROFILE" --prepack "$PREPACK" \
  --checkpoint "$CHECKPOINT" --requests "$REQUESTS" --reference "$REFERENCE" \
  --output "$OUT/paired"
```

- Q8 timing is a resident, repeated 2048-square **microbenchmark**. CUDA
  events enclose one 128-node graph per implementation; discard two warmups,
  alternate order for 60 samples. Weights can hit L2. `--check` skips timing.
  Do not select cuTile in serving from a projection result alone.
- Each ABBA block starts four fresh processes. Each runs the 34 requests
  twice, recording first-use separately from warm throughput. No page-cache
  flush. Times include rendering, prefill, generation, streaming and
  detokenization. Admission requires 22,000 MiB free, no competing compute
  and host headroom. Sampled contention, wrong model, nonmatching outputs,
  altered token IDs or a serial-only run invalidate the comparison.
- `--blocks 1` is a smoke test. The full five blocks test both warm mixed
  and chat for >2.5% improvement and a positive lower paired 95% t bound.
  First-use and subgroup results, loading and sampled peak VRAM remain in
  the report. A failed threshold retains the raw evidence. These are
  development checks, not approval to change the production backend.
- Test `--screen` in a separate directory. It adds a rowwise int8 copy of
  the BF16 head and a conservative error estimate, using the greatest
  lower bound as the cutoff and recomputing survivors in BF16. Greedy
  target and draft heads only. Full logits and multi-row verification
  remain exhaustive. The standalone check uses real weights and synthetic
  activations; it cannot prove a universal numerical bound.

## Retirement boundary

Short-context uniform B3, Q8, HC, PLE, attention, recurrent, routed expert,
draft and verifier launches are candidates. Nonuniform SALT, low-rank
corrections and QSA still need NVCC. Keep the reference and default paths
until independent hardware evidence covers each replacement, including
rollback, the full target and supported shapes. Do not infer a chat win
from counting throughput, device-only parity, or an earlier MTP baseline.

## Independent CPU projection checks

Build `host_reference.rs` with the host compiler and run its tests and
a separate scalar matrix check inside a build slot.

```bash
rustc --edition 2024 --test -Dwarnings benches/oxide-parity/qwen4/host_reference.rs -o "$OUT/test-reference"
"$OUT/test-reference"
rustc --edition 2024 -O -C target-cpu=native -Dwarnings benches/oxide-parity/qwen4/host_reference.rs -o "$OUT/host-reference"
python3 -B benches/oxide-parity/qwen4/check_reference.py "$OUT/host-reference"
```

The Rust process reads little-endian arrays on stdin and returns one f32
per output. It decodes FP16 scales, BF16 weights, Q8 blocks, two D2 draft
planes, and B3 tiles with one, two or three planes. CPU tests cover every
B3 code, scale subnormals, split-scale boundaries and exact integer dots.
The Python fixture check uses independently constructed, exactly representable
matrices and repeated expert IDs. No CUDA driver is opened by either check.

The device checks require `--oracle "$OUT/host-reference"` and compare
every projection result bitwise to this process, in addition to the
second device implementation. The gate supplies this automatically.
Hyperconnection and draft normalization are separate device comparisons.
For a deterministic host calculation use a CPU with native f32 FMA.
These checks do not qualify real-model throughput or calibration quality.
