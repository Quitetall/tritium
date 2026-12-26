# Qwen4 Ada qualification (experimental)

The device gate compares optimized CUDA Rust against a separately compiled
scalar Rust reference and the independent host arithmetic. The full-model
gate uses a frozen historical executable as its comparator. Tritium never
loads its device code into a production process. The benchmark acceptance
thresholds and public inference API are unchanged.

## Build and verify

Linux, RTX 4090, CUDA 13.5 with `ptxas`, `tileiras`, Compute Sanitizer,
Python 3.11+ and NumPy. Put LLVM's `opt`, `llc` and `llvm-link` on PATH.
Use a clean [CUDA Rust checkout](../README.md) at
`6450374d9b346a46c0de11f283ebd4d8db036622` and a trusted backend built
from that checkout. The device compiler uses 1.99.1 with rustc-dev; the
cuTile compiler uses Rust 1.100.1. Never export bootstrap to the host build.

```bash
# Set CUDA_RUST and WORK to absolute external source and build directories.
export CUDA_HOME=/opt/cuda CUDA_PATH=/opt/cuda
export CUDA_OXIDE_BACKEND="$WORK/compiler/x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
timeout 540 priority-build env RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 \
  CARGO_TARGET_DIR="$WORK/compiler" cargo build --locked --target x86_64-unknown-linux-gnu \
  --manifest-path "$CUDA_RUST/cuda-oxide/crates/rustc-codegen-cuda/Cargo.toml"
# Supply a complete, matching Rust image root on the provisioned runner.
export TRITIUM_CUDA_IMAGES="$WORK/images"
# For the independent historical comparison only, also set QWEN4_BASELINE.
# OUT must be a new empty directory outside the checkout.
mkdir -m 700 "$OUT"
timeout 580 priority-build just qwen4-oxide "$CUDA_RUST" "$OUT"
```

The gate builds a scalar reference and candidate, locates the actual Cargo build
outputs, compares PTX argument layouts, runs memcheck and synccheck on
small resident-shape fixtures, checks graph replay, and exercises tiny
resident checkpoints including every rejection position. This is **not**
a whole-model sanitizer or speed test. The manual GitHub workflow runs
only from yellow on a provisioned GPU runner with offline caches, the compiler paths,
the Rust image root, and, for the optional model run, the six
`QWEN4_*` variables listed there. Never upload prompts or weights to CI.

The original comparator is the host executable
from the December 19 pilot at `09bcd5bf3b198d683d48634937228ea180a03ab4`
with SHA256 `403d07bd3c8941e2039fd2e8bb890d0e551e7ed262b3cc65a2fc85beecfe72e0`.
Set `QWEN4_BASELINE` to the trusted executable before the build step for
a full-model comparison. The device-only gate requires no historical binary.
The harness verifies the digest after copying and paired.py checks graph,
model, responses and token identities again. Preserve the old reports
under their original implementation names. Q8 timings from this checkout
use the label `scalar_rust` for the independent Rust image.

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

## Portable image correctness

For an SM 75 or SM 80 compatibility run on Ada use the same pinned
compiler and one matching, validated Rust bundle. Keep the separate
Ada gate above intact. Set `IMAGES` to the unpacked bundle, `OUT` to
an empty external directory, and `TRITIUM_OXIDE_TARGET` to its target.
Build the [host reference](#independent-cpu-projection-checks) first and set
`ORACLE` to its executable. Run from the checkout root in a build slot.

```bash
set -euo pipefail
B=benches/oxide-parity/qwen4
target="${TRITIUM_OXIDE_TARGET:?set sm_75 or sm_80}"
case "$target" in sm_75|sm_80) ;; *) exit 2 ;; esac
(cd "$IMAGES" && sha256sum --strict --check SHA256SUMS)
python3 -B crates/tritium-cuda-kernels/launch_abi.py "$IMAGES" --target "$target"
bash "$B/build_reference.sh" "$CUDA_RUST" "$OUT"
for pair in qwen4:qwen4_oxide qwen4_moe:qwen4_moe qwen35_decode:qwen35_decode deltanet:qwen35_deltanet salt:salt_v2; do
    module=${pair%:*}
    install -m 644 "$IMAGES/$module/ptx/$module.ptx" "$OUT/${pair#*:}.ptx"
done
python3 -B "$B/check_abi.py" "$OUT" --target "$target"
sha256sum "$ORACLE" "$OUT"/*.ptx
```

Verify the production pins during [installation](../../../crates/tritium-cuda-kernels/README.md#install-and-select-one-bundle).
On a free GPU, record the GPU UUID, architecture and driver. Use the
same inputs and numerical checks on each image.

```bash
nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version --format=csv
for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 42 python3 -B \
        "$B/device_checks.py" "$OUT" --target "$target" --oracle "$ORACLE"
done
python3 -B "$B/q8_timing.py" "$OUT" --target "$target" --check
```

The portable suite requires 73 projection and composition checks and a
2,048-word graph replay. Exclude the four extra cuTile comparisons
because the accompanying cubin targets Ada. Timing still requires the
complete SM 89 comparison. Record the physical GPU separately from
the PTX target. Portable PTX on Ada cannot qualify Turing or Ampere.

## Measurement

Use the same trusted 40-layer P2 + Q8 + T2/B3 checkpoint, NVMe prepack,
[adaptive P2 profile](../../../docs/research/qwen4-native-mtp-2026-12-19.md),
34-request JSONL and serial response oracle. The two JSONL hashes are
pinned in paired.py. Use absolute paths. Reserve the GPU first. Do not evict
other users. For long runs use a supervised job with a timeout.

For the full-model comparison, install the Python `blake3` module used
by the MTP profile tool. Before either process starts, the harness checks
the historical comparator, all 43 checkpoint files, five configuration
and tokenizer files, both draft files, and the expert payload. These
reads warm the filesystem cache. Do not report a disk-cold startup time.

The pilot recorded a file ID for local session reuse. Mount aliases,
device numbers and inode changes can give identical weights a different
ID. The harness requires the original checkpoint path and the requested
path to resolve to the same directory. It then computes the exact ID that
`tritium-ai` should report on this Linux host. Both processes must return
that ID and all frozen model fields, including the canonical paths. The
input file stamps must stay unchanged across every leg. If the original
path no longer resolves, restore the original mount or its existing
alias before attempting the comparison.

Score the same 34 requests twice. Keep the original response file
unchanged. The token control pins the SHA-256 of the concatenated 68
lowercase token digests from the previously verified greedy trace.
The model pin is SHA-256 over a sorted, compact JSON object mapping
`checkpoint/<name>` and `source/<name>` to their original SHA-256 values.
The layout pin covers the compact, sorted expert index with only the
per-layer `local` fields removed. The harness verifies those fields
against the 40 current files separately. An obsolete prepack still
fails. Rebuild with the offline Rust prepack tool and measure a fresh
adaptive profile for that exact index. Keep the historical timings
separate.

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

## Qualification scope

The scalar device source reuses the separately maintained resident code
for the generic path, plus test-only MTP arithmetic. It exercises the
same draft normalization layout with an independent reduction. This
does not replace long-context QSA, rollback, low-rank, nonuniform expert
or full-model checks. Record the exact input and execution identities
on hardware before making a performance or numerical claim.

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
