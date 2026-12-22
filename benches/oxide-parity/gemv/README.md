# Single-token packed TQ2_0 GEMV

This standalone RTX 4090 benchmark compares the shipping
`tq2_0_add_mpgemm_tiled_i8_scaled` kernel at M=1 with a CUDA Oxide
implementation. Both read Tritium's 66-byte blocks directly. Each group
of 256 trits uses 64 packed bytes and a two-byte scale slot. This path
uses the separate row scale and activation scale. We count the full
storage footprint, including the two unused bytes per group. No unpacked
matrix is written. Inline PTX implements signed dp4a and warp reduction.

## Running

Follow the [Oxide toolchain setup](../README.md) through backend installation.
Set OUT to a fresh empty directory outside the checkout for every build.
The backend's PTX side output can be stale on incremental rebuilds.
From the checkout root in a build slot, run

```sh
bash benches/oxide-parity/device.sh "$CUDA_RUST" "$OUT" gemv "$PWD/benches/oxide-parity/gemv/gemv.rs"
bash benches/oxide-parity/gemv/build.sh "$OUT"
bash benches/oxide-parity/gemv/run.sh "$OUT" 8 4 1
(cd "$OUT" && compute-sanitizer --tool memcheck --error-exitcode 42 ./parity 0 8)
```

The last arguments of run.sh are warps per block for both kernels.
Eight matches Tritium's dispatch. Save warp*.csv and warp*.log before
repeating a configuration. The C++ baseline uses Tritium's compute_75
PTX build and the Rust candidate targets sm_89. Differences include
implementation, target and compiler choices.

## Measurement

The CPU generates legal packed bytes independently of the GPU decoder
and sums signed int8 products in i32. Both device outputs must match
every reference float bit on the first matrix of each shape, with intact
guards. Fifteen shapes include partial rows and partial blocks. Timed
matrices have full blocks. Across a batch we cycle through distinct
matrices totaling at least 256 MiB, keeping activations and scales resident.
The read control streams the same allocation in 16-byte loads and writes
one XOR checksum per warp. Its throughput counts input bytes only.

After three warm-ups, 60 CUDA event triples rotate through all six orderings.
Positive paired time change means Oxide took longer. Intervals invert a
two-sided sign test assuming independent observations. Repeated runs on
a shared GPU can be correlated. Bandwidth is packed bytes per matrix
divided by median time, normalized to the measured read control. It
describes useful storage throughput and is not a hardware counter.
The two-byte scale slot means a payload-only rate is 64/66 of that value.

These trials exclude activation quantization, model loading, host transfers,
sampling and framework dispatch. The implementation is experimental and
does not change the production inference path.

## BitNet 2B4T graph pilot

Build the above Oxide kernel in a fresh directory. The optional Tritium build
checks the PTX digest before embedding the nine-argument kernel. Use the
normal repository toolchain for the host. Set MODEL to the BitNet I2_S GGUF,
RUN to an empty scratch directory and CARGO_TARGET_DIR outside the checkout.

```sh
TRITIUM_GEMV_PILOT_PTX="$OUT/ptx/gemv.ptx" cargo build --locked --release \
  -p tritium-benches --example gemv_decode --features cuda
bash benches/oxide-parity/gemv/decode.sh \
  "$CARGO_TARGET_DIR/release/examples/gemv_decode" "$MODEL" "$RUN"
python3 benches/oxide-parity/gemv/decode_report.py "$RUN"
```

This build adds four experimental CUDA graph modes. Normal builds omit
the pilot. Dispatch uses the dense Oxide kernel for 3840 by 2560 QKV
(eight warps) and 13824 by 2560 gate/up (four warps), including zero
blocks that the sparse-aware baseline can skip. Other shapes and TQ1 keep
their existing paths. Fusion performs ReLU squared times up while staging
the input to the existing 6912-wide RMSNorm and int8 quantizer. It preserves
the reduction order. Both enables the two changes together. Base uses the
original launches. Only single-token graph decode changes.

The driver runs these modes in forward and reverse order. Each process
does an untimed teacher-forced logit comparison and seven fixed-length
greedy generations from the six-token reference prompt. The first generation
warms up. Prefill includes host argmax. Decode covers 255 device-argmax graph
steps, including host round trips. Timing excludes load and tokenization.
The driver retains the baseline logit file for inspection. The report
requires identical greedy tokens across modes and matching logit digests.
Exit 3 means that the common sequence differs from bitnet_accept.json.
An internal match alone cannot establish external quality parity.

## CPU comparison and identical histories

Use a separate, pinned [Microsoft BitNet](https://github.com/microsoft/BitNet/tree/0b341e582afbf9e1011f24744b554c96a3477eb5)
checkout including the llama.cpp submodule. Build the external CPU engine
with clang, GGML_NATIVE, I2_S, TL2 off and the llama-bench target.
The optional Rust client generates the C bindings from the same pinned
checkout using libclang. It does not change the Tritium dependency graph.
Set MS to the external checkout, BUILD to its CMake build directory, OUT
to a fresh external directory, and MODEL to the same I2_S GGUF used by
Tritium. Run these commands from the Tritium root in a build slot.

```sh
tools=benches/oxide-parity/gemv
bash "$tools/build_bitnet.sh" "$MS" "$BUILD" "$OUT"
python3 -B -c 'import json; x=json.load(open("tools/reference/bitnet_accept.json")); print(*x["token_ids"], *x["greedy_ids"])' > "$OUT/input"
"$OUT/bitnet" "$MODEL" < "$OUT/input" > "$OUT/timing.jsonl"
"$OUT/bitnet" "$MODEL" --conditional < "$OUT/input" > "$OUT/ms.jsonl"
cargo build --locked --release -p tritium-benches --example bitnet_conditional
"$CARGO_TARGET_DIR/release/examples/bitnet_conditional" cpu "$MODEL" > "$OUT/cpu.jsonl"
python3 -B "$tools/conditional.py" "$OUT/ms.jsonl" "$OUT/cpu.jsonl"
```

The external timing client takes 14 threads, one warmup and three warm
generations. The input IDs bypass tokenization. The diagnostic compares
free greedy generation, forced continuation after the full prompt and
the token-by-token perplexity path. Use `--features cuda` at build time
and the `cuda` backend in the Rust diagnostic to check the regular CUDA
forward separately from graph timing. Each output must have 773 rows,
including the prompt transitions in the last pass. A mismatch in a
generated sequence can change every subsequent prediction. The forced
comparison measures next-token agreement on identical histories.
Only the token-by-token pass has the same perplexity denominator as
the acceptance test.

See the [conditional comparison](../../../docs/research/bitnet-conditional-2026-12-22.md)
for the activation mismatch found at the pinned external revision.
