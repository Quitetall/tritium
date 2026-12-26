# Finite integer training replay on Ada

This lab kernel uses the [compact P2 rule](../../../docs/experiments/eat-o/compact-20261222/README.md).
It is separate from the public fixed-point residual optimizer. Each
training step launches one kernel for the hidden preactivations, one
for the ten signed output errors, one for input evidence and one for
output evidence. Intermediate state stays on the device. The host
checks the outputs after each checkpoint. No STE, float weights,
per-edge gradient vector or independent trit array enters this path.

Use the pinned [Oxide setup](../README.md) in a build slot. Use a
training replay exported by the CPU example for one of the ten frozen
20,000-step runs. Use an empty OUT directory on scratch. The driver
checks the complete input stream and checkpoint digests, entry types
and pinned PTX before executing. Preflight reads the files without CUDA.

```bash
cat crates/tritium-train/examples/ternary_discrete/bank.rs benches/oxide-parity/eat/finite.rs > "$OUT/finite.rs"
bash crates/tritium-cuda-kernels/device.sh "$CUDA_RUST" "$OUT" finite "$OUT/finite.rs"
cmd=(python3 -B benches/oxide-parity/eat/finite_replay.py "$OUT/ptx/finite.ptx" "$FIXTURE")
"${cmd[@]}" --preflight
```

Only run device work when the GPU is available. First run short
differentials under Compute Sanitizer, followed by the complete
trajectory and a resume. Check both the output values and exit codes.
A failed graph, driver error, guard mutation, changed cursor, hidden
sum, signed error or evidence word fails the run.

```bash
compute-sanitizer --tool memcheck --error-exitcode 42 "${cmd[@]}" --until 64
compute-sanitizer --tool synccheck --error-exitcode 42 "${cmd[@]}" --until 64
"${cmd[@]}"
"${cmd[@]}" --resume 10000
```

The device has 406,528 bytes of mutable model and evidence, 556 bytes
of reusable scratch including the sample cursor, and 128 bytes of
canaries. The frozen input stream is resident for replay. Each graph
contains at most 64 serial steps. Device events and wall times cover
graph replays, including the first launch. They exclude setup, graph
capture, file I/O, upload, downloads and comparison. Report them
separately from CPU timing, full training and inference. The checks
on a single device cannot qualify another architecture.
