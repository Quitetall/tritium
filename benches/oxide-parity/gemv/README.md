# Single-token packed TQ2_0 GEMV

This standalone RTX 4090 benchmark compares the shipping
`tq2_0_add_mpgemm_tiled_i8_scaled` kernel at M=1 with a CUDA Oxide
implementation. Both read Tritium's 66-byte blocks directly. Each group
of 256 trits uses 64 packed bytes and a two-byte scale slot. This path
uses the separate row scale and activation scale. We count the full
storage footprint, including the two unused bytes per group. No unpacked
matrix is written. Inline PTX implements signed dp4a and warp reduction.

## Running

Follow the [common build instructions](../README.md) in a build slot.
Compare the production TQ2 module with the standalone packed GEMV kernel
and an independent Rust streaming-read control. Both image families target
sm_89. Each timed read has one checksum per warp. The driver checks the
complete final checksum against host XORs and repeats the read during
sanitizer runs.

```sh
bash benches/oxide-parity/gemv/run.sh "$OUT" 8 4 1
```

The last arguments select warps per block for both kernels.
Save the CSV and logs before repeating a configuration.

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
Positive paired time change means the standalone candidate took longer. Intervals invert a
two-sided sign test assuming independent observations. Repeated runs on
a shared GPU can be correlated. Bandwidth is packed bytes per matrix
divided by median time, normalized to the measured read control. It
describes useful storage throughput and is not a hardware counter.
The two-byte scale slot means a payload-only rate is 64/66 of that value.

These trials exclude activation quantization, model loading, host transfers,
sampling and framework dispatch. The implementation is experimental and
does not change the production inference path.

## BitNet 2B4T graph

Use the [full graph harness](../decode/README.md) with the complete image
bundle. Measure prefill and 255 decode steps separately. Preserve
teacher-forced logit digests and the greedy sequence against both the
untuned configuration and the Transformers reference. Report the first
divergence independently of any agreement between device variants.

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

## Microsoft GPU comparison

Use the [pinned external environment and reproduction steps](../../../docs/experiments/bitnet/external-gpu-20261223/README.md).
The [client](ms_gpu.py) times fixed-length generation separately from
self replay, teacher forcing and a dense decode diagnostic. Its report
mode needs only Python and the saved data. Do not compare rates as
matched quality when the generated IDs or weight formats differ.
