# EAT-O residual-carry update on Ada

This benchmark implements the update in tritium_train::Eat for valid inputs.
The standalone harness leaves dispatch unchanged. See the production ResidentTrits adapter in tritium-cuda for device tape integration. Both device kernels take disjoint
arrays of f32 trits, finite f32 gradients and i32 residuals. The host supplies
a nonnegative signed count and the finite nonnegative f32 learning rate times
65536 in f64. Use a one-dimensional grid with signed 32-bit indices. The caller
must validate these inputs before launch. An unchecked conversion relies on
the trit invariant. The Rust kernel uses Oxide inline PTX to bound and floor
the step, matching the new CUDA C++ baseline. The residual is the only
persistent optimizer state.

## Reproduction

Follow the [Oxide setup](../README.md) through backend installation.
Set CUDA_RUST, CUDA_OXIDE_BACKEND and CUDA_HOME. Set OUT to a new empty
absolute directory outside the checkout. From the repo root, run in a build
slot. Use the repository Rust toolchain for host.sh. The device script pins
its own compiler. Use separate build directories for the two toolchains.

```sh
CARGO_TARGET_DIR="$OUT/device-target" bash benches/oxide-parity/device.sh \
  "$CUDA_RUST" "$OUT" eat "$PWD/benches/oxide-parity/eat/eat.rs"
env -u RUSTUP_TOOLCHAIN -u RUSTC_BOOTSTRAP CARGO_TARGET_DIR="$OUT/host-target" \
  bash benches/oxide-parity/eat/host.sh "$OUT"
bash benches/oxide-parity/eat/run.sh "$OUT"
```

## Checks and timing

The C++ launcher calls the Rust CPU optimizer through oracle.rs. Compare
every weight and residual bit after every step and check gradient immutability
and guard words. The 13 sizes include a host skip for zero and warp/block tails.
Sizes through 65536 run 32 steps including reversals, exact half steps,
subnormals, extreme finite inputs, zero rate and saturated state. Larger
sizes run two steps. Memcheck repeats the correctness suite.

Time 60 alternating launch pairs per size in each of two trials using
CUDA events, after two warm-up pairs. Timed batches reuse resident gradients
and reset weights and state before each batch, outside the interval.
The last element is checked against the CPU after each batch.
A positive paired change means Rust took longer. Read the ±3% verdict
from the [shared report](../report.py). Timing includes dispatch gaps and
excludes transfers, input validation, gradient generation and CPU checks.

For N weights and median time T in microseconds, throughput is N / (1000 T)
billion updates/s. Logical bandwidth is 20 times that value in GB/s
(three four-byte reads and two four-byte writes). Cache effects and memory
transactions can make it differ from physical DRAM bandwidth. This optimizer
runs during training. Measure inference separately using prefill and decode.
