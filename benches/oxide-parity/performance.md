# RTX 4090 performance runs

Use [the migration plan](../../docs/plans/0062-cuda-rust-milestones.md) for
acceptance and [the paired Qwen4 protocol](qwen4/README.md) for the frozen
inputs. This Linux development tool executes real binaries. Run from a
clean checkout with Python 3.11+, blake3, Git, nvidia-smi, pgrep and a
user systemd session. Keep inputs and run directories outside the repository.
Use the same existing lock file as every other local GPU check. The lock
does not prevent other applications using CUDA.

## Build and probe

Set `TRITIUM_CUDA_IMAGES` to the installed SM 89 bundle root and
`CARGO_TARGET_DIR` to an external target directory. Use a build slot.
Keep exact build logs with the run, including flags, toolchains, revision
and the hashes of the actual binaries. A tool checkout alone cannot
establish the origin of an arbitrary executable.

```sh
export TRITIUM_CUDA_BACKEND=rust TRITIUM_OXIDE_TARGET=sm_89 TRITIUM_NVCC_FREE=rust
cargo build --release --locked -p tritium-benches --features cuda --example gemv_decode
cargo build --release --locked -p tritium-nn --features cuda,tokenizer --example qwen4_mtp_native
cargo build --release --locked -p tritium-ai --features cuda --example qwen4_pilot
BIN="$CARGO_TARGET_DIR/release/examples"
python3 -B scripts/ada_performance.py probe
```

A probe is a single observation. Run only when the device is free.
The runner rechecks the GPU, host, video engines and competing processes
before every invocation, then samples during it. It refuses competing
compute clients except the desktop compositor, missing observations,
insufficient headroom, or a `stop-after-check` file beside the lock.
Use CUDA ordinal zero. It never stops another job. Wait for the
workstation to be free before retrying with a new output directory.

## BitNet b1.58 2B4T I2_S

```sh
python3 -B scripts/ada_performance.py bitnet --images "$TRITIUM_CUDA_IMAGES" \
  --lock "$LOCK" --binary "$BIN/gemv_decode" --model "$GGUF" --output "$RUN"
python3 -B scripts/ada_performance.py replay "$RUN"
```

A private cache is refreshed once. Five new default processes must load
the same schedule. Discard repetition zero of seven per process. Each of
the five medians must reach 800 tok/s using 256 outputs divided by
prefill plus decode time. Check the reference teacher logits, all greedy
IDs, the independent 109-token prefix, 1,785 exhaustive head decisions
and 5,626 long-context decisions. Long-window rates are separate.
Perplexity and damaged-cache checks remain separate correctness gates.

## Qwen4 35B A3B P2 + Q8 + T2/B3

```sh
python3 -B scripts/ada_performance.py qwen4 --images "$TRITIUM_CUDA_IMAGES" \
  --lock "$LOCK" --baseline "$HISTORICAL" --oxide "$BIN/qwen4_pilot" \
  --native "$BIN/qwen4_mtp_native" --prepack "$PREPACK" --checkpoint "$B3" \
  --requests "$REQUESTS" --reference "$REFERENCE" --draft "$DRAFT" \
  --compact "$COMPACT" --trace "$HIDDEN" --bf16 "$BF16" --output "$RUN"
python3 -B scripts/ada_performance.py replay "$RUN"
```

Supply the frozen historical executable, pilot requests, reference JSONL,
the parent and compact MTP weights, hidden-state JSONL and BF16 reference.
Each invocation requires two minutes of quiet host samples. Calibration
checks 14 forced histories, nine warmups and 680 requests before creating
a new profile. The runner compares adaptive Rust serving first to the
historical executable and separately to serial Rust. Each comparison
uses five ABBA blocks. Each process serves the 34 requests twice.
Use the mean of five candidate warm mixed block rates for the 150 tok/s
target. Check the mixed and chat improvements separately against 2.5%
and positive lower paired 95% bounds. First pass, load, first token,
first visible output, and speculative acceptance are retained separately.

## Reading the evidence

Every invocation has a command, exit status, observed process group,
admission history, telemetry, stdout and stderr. Replaying a completed
directory checks file digests and reconstructs the measurements without
a GPU. Retain a trusted copy of the summary hash separately. An incomplete
directory or exclusion is never a pass. Report the raw observations
along with controls, including any misses. Process-wide board power
includes loading and setup and is not inference energy. These are local
measurements. Independent qualification, external comparisons and release
approval remain separate.
