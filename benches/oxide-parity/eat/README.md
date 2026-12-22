# EAT-O residual-carry update on Ada

This benchmark implements the update in tritium_train::Eat for valid inputs.
The standalone harness leaves dispatch unchanged. See the production
`ResidentTrits` adapter in `tritium-cuda` for device tape integration.
Both device kernels take disjoint
arrays of f32 trits, finite f32 gradients and i32 residuals. The host supplies
a nonnegative signed count and the finite nonnegative f32 learning rate times
65536 in f64. Use a one-dimensional grid with signed 32-bit indices. The caller
must validate these inputs before launch. An unchecked conversion relies on
the trit invariant. The Rust kernel uses Oxide inline PTX to bound and floor
the step. The independent device control uses binary64 floor and
arithmetic. The residual is the only
persistent optimizer state.

## Reproduction

Follow the [common build instructions](../README.md) in a build slot.
The same external directory holds the driver executable, the production
optimizer module and the independently compiled reference.

```sh
bash benches/oxide-parity/eat/run.sh "$OUT"
```

## Checks and timing

The driver calls `tritium_train::Eat` directly. Compare
every weight and residual bit after every step and check gradient immutability
and guard words. The 13 sizes include a host skip for zero and warp/block tails.
Sizes through 65536 run 32 steps including reversals, exact half steps,
subnormals, extreme finite inputs, zero rate and saturated state. Larger
sizes run two steps. Memcheck and synccheck repeat the correctness suite.

Time 60 alternating launch pairs per size in each of two trials using
CUDA events, after two warm-up pairs. Timed batches reuse resident gradients
and reset weights and state before each batch, outside the interval.
The last element is checked against the CPU after each batch.
A positive paired change means the production kernel took longer. Read the ±3% verdict
from the [shared report](../report.py). Timing includes dispatch gaps and
excludes transfers, input validation, gradient generation and CPU checks.

For N weights and median time T in microseconds, throughput is N / (1000 T)
billion updates/s. Logical bandwidth is 20 times that value in GB/s
(three four-byte reads and two four-byte writes). Cache effects and memory
transactions can make it differ from physical DRAM bandwidth. This optimizer
runs during training. Measure inference separately using prefill and decode.
