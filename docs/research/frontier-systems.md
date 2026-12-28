# Paper IV · Sparse CUDA Rust and adaptive serving

## Figure and claim boundaries

Diagram the frozen base, packed correction, compact evidence, block IDs
and dense gradient separately. Place device correctness beside the
[training results](plasticity-frontier.md). The training experiments ran
on CPU. The device experiment establishes arithmetic parity for one
update kernel. Neither establishes accelerated end-to-end fine-tuning.

## Packed sparse carry

The research kernel lives in `benches/oxide-parity/sparse/sparse.rs`.
It reads a dense FP32 gradient and host-supplied FP64 uniform draws.
One thread owns a D2 byte (four trits). Each unique u32 block ID selects
256 coordinates, with one signed byte of residual per active coordinate.
No inactive state is required. The correction array itself spans the
whole model. The CPU compact comparison instead uses active int8 trits
and 64-bit indices. Keep those byte budgets separate.

For each coordinate, floor the scaled gradient plus draw after clipping
to ±1024. Subtract this integer from 128 times the old trit plus the old
residual and saturate to ±255. Emit +1 at or above 64, −1 at or below
−64 and zero otherwise. Store the difference from 128 times that trit.
Unique IDs and valid packed codes are host preconditions.

| Build or run | Outcome |
|---|---|
| CUDA Oxide and ptxas, SM75/80/89 | Each used 21 registers, zero spill loads or stores |
| RTX 4090, SM89 | Exact packed bytes and residuals after each of 42 steps |
| Physical SM75 and SM80 | Unmeasured |
| Training integration, sanitizer, speed and production dispatch | Open for this kernel |

For each of 1, 3, 4, 5, 41, 1,014 and 4,056 active blocks use six steps,
seed 31, reversed even IDs and untouched odd gaps. Include half-steps,
extreme finite gradients and random values. Compare all bytes to the
Rust reference after each launch. One launch attempt stopped at
`foreign compute change` before dispatch. The monitored retry waited
for five low-use checks. Only this small correctness test ran on the GPU.

## Adaptive serving

With the existing adaptive-v2 candidate, the CUDA-enabled release test
binary built and the host boundary test passed. It checked the base,
layer shapes, expert maps, 53,479,424 extra bytes including slot maps, and
the normal loader's refusal of the candidate. This is the weight-error
plan, distinct from the new [joint plan](joint-allocation.md).
The CUDA cancellation and deterministic replay test was enumerated.
It requires an idle device without a uniform prepack or MTP profile.
Keep the production restriction in place through execution, physical
memory accounting, quality review and the serving acceptance decision.

## Reproduction

Read the local receipts in
`/mnt/data/artifacts/Tritium/keep/plasticity-frontier-1228`.
The device and parity source is in e61ced6f, based on c7f640c7.
Each launcher records the starting HEAD. Match the working source hashes
and PTX hashes in device.log and host.log before reproducing. Use
device.sh, host.sh, guard2.py and parity2.log for the exact flags,
admission and results. Use service.sh, preflight.cmd and service.log for
the release test and image identity checks. Run from the checkout root
with the pinned CUDA Oxide tree, backend and Rust images as in those
receipts. The parity probe requires the guarded hardware reservation.

```sh
TRITIUM_OXIDE_TARGET=sm_89 bash crates/tritium-cuda-kernels/device.sh \
  "$OXIDE_TREE" "$OUT" sparse "$PWD/benches/oxide-parity/sparse/sparse.rs"
ptxas -v -arch=sm_89 "$OUT/ptx/sparse.ptx" -o "$OUT/asm.cubin"
cargo build --locked --offline -p tritium-cuda --release --features cuda --example oxide_parity
"$PARITY_BIN" sparse "$OUT/ptx/sparse.ptx"
"$SERVICE_TEST_BIN" --ignored check_adaptive_serving_boundary
python scripts/ada_performance.py probe
```

## Throughput ledger · 2026-12-28

Across the initial probe and 325 scheduled samples, all 326 reported
other compute clients. Zero admitted BitNet, Qwen4 serial, adaptive or
calibration. No new tok/s, latency or physical memory result is available.
The 150 tok/s Qwen4 35B A3B and 800 tok/s BitNet targets remain open.
The sampler exited after the CPU replay. No benchmark is queued.

Keep probe.json, window-*.json, watch.sh and watch.exit in A. A quiet
sample is only the first check. Use the existing guarded performance
runner with the shared lock, image identities, model hashes, repeated
admission and live monitoring. For Qwen4 require at least 22,000 MiB
free for serial and 22,450 MiB for adaptive or calibration, plus the
host and service checks in scripts/ada_performance.py. Run cancellation
and replay on the validated candidate separately. Do not compare the
contended parity probe to a quiet generation run.
