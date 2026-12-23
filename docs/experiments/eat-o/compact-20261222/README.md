# Two evidence words per edge

The fixed `salt/cost@6`, shift 3 research rule recovers both trits from
its optimizer state. The [ten replays](replay.csv) reproduced every
parameter and both 16-bit evidence values after each training step, and
all ten final [frozen model identities](../transfer-20261222/trials.csv).
No test-set examples entered this comparison. We did not change the
public `Eat` optimizer, TOPT or the SALT checkpoint format.

## Why the reconstruction works

Each edge stores an independent signed 16-bit counter per plane. The
coarse counter occupies the low half of a u32. Decode each counter as
−1 below or at −256, +1 above or at +256, and zero otherwise. The
effective numerator is three times the coarse digit plus the fine digit.

After a transition the original rule halves the distance to the new
digit's center, truncating toward that center. Both the counter before
retention and the center belong to the same integer interval. Halving
cannot cross its boundary. A non-transition already leaves the counter
in the correct interval. The argument requires zero hysteresis. A
history-dependent threshold could assign two different digits to the
same counter and needs separate storage.

Input updates use the pre-update output matrix. Evaluate both potential
digit transitions against the same activations and errors. Only after
all input updates finish may the output matrix change. A pixel affects
a hidden preactivation by at most 765, less than the integer quantum of
768. Each direction crosses at most one activation level. The input
layer's absolute preactivation is bounded by 784 × 255 × 4 = 799,680.
The hidden maximum is 1,041, the logit numerator is at most 532,992
in magnitude, and the largest label correction is 1,536. These fit
i32. Loss-credit products use signed i64. The fixed rule clamps to
±32,767, leaving −32,768 invalid.

## Storage and timing

For 101,632 edges, the compact bank takes **406,528 bytes**. The original
explicit research representation used 406,528 evidence bytes plus
304,896 bytes for two trit planes and the effective numerator. Removing
the three redundant arrays saves 42.9% of persistent model and optimizer
storage. The optimizer counters themselves take the same space. This
count excludes input data, ephemeral activations, the reference model,
instrumentation and allocations used exclusively for verification. It
does not describe total process memory.

The paired measurements used one CPU thread per model and alternated
which implementation ran first on each example. Times exclude
serialization, snapshot checks and fixture export. Multiprogrammed
i9-14900K, rustc 1.98.0, five seeds per dataset, 20,000 steps each.

| Training set | Original median seconds | Compact median seconds | Median paired time ratio |
|---|---:|---:|---:|
| MNIST | 2.772 | 2.899 | 1.053 |
| Fashion-MNIST | 3.964 | 3.823 | 0.974 |

The memory reduction held for every run. The timing differences went in
opposite directions. We did not establish a general speed advantage.
The reference also records transition and saturation statistics that
the compact implementation does not collect.

## Reproduce

Use the [frozen inputs](../transfer-20261222/input.sha256) and training
protocol. The original run used `0164e36b492e42f76db42476f26f52b4fa17a361`
plus these example changes. The SHA-256 of `git diff HEAD -- crates/tritium-train`
was `d14f3cb84e59a30282b212f1e8584f7c699fdb16068c6ee01e67c823ef825dd0`.
The executable SHA-256 was
`a3a8ed072f4e8c7032457e8981fb36d1c5ca5e1331b88c07a4ba1d83a15951ce`.
Use a build slot with the following environment. Set DATA to the parent
of the mnist and fashion directories, OUT to fresh scratch and EXAMPLES
to the release examples directory.

```bash
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo test --locked --release -p tritium-train --example ternary_discrete
cargo build --locked --release -p tritium-train --example ternary_discrete
for seed in 1 2 3 4 5; do
  for kind in mnist fashion; do
    "$EXAMPLES/ternary_discrete" --finite-replay "$DATA/$kind" "$OUT/$kind-$seed" "$seed" 20000
  done
done
```

The replay serializes and restores the compact state at powers of two,
every 5,000 steps and the final step. It compares all 101,632 words at
every step and checks the trits against the independent implementation.
Compare the final hash, transition counts, reversals, jumps, saturation
and underflow counts against the frozen results. A second decoder using
signed halfwords and integer nearest rounding verified every terminal
model hash. The input SHA-256 covers the concatenation of sampled pixels
and labels. Keep these data and snapshots out of the repository.
Local experiment identifiers are bankHost2, bankProof1 and bankProofAudit.

## RTX 4090 replay on 2026-12-23 UTC

[Device commands and memory layout](../../../../benches/oxide-parity/eat/finite.md)
use the same CPU fixtures and inputs. The [24 traces](ada.jsonl) contain
the input, fixture, PTX and log hashes, checkpoint indices, cumulative
CUDA event times, replay wall times and evidence comparisons. Verify the
complete matrix and rederive the medians with `python3 -B check_ada.py`
in this directory. The data came from clean Tritium
`e62aedeb760dc95962d56deaa94b2f9d09777920`, NVIDIA CUDA Oxide
`6450374d9b346a46c0de11f283ebd4d8db036622`, Rust 1.99.1 for the device,
CUDA 13.5, driver 620.85.02 and one RTX 4090. No other compute job was
observed in the admitted samples. Subsecond jobs can fall between samples,
so a zero in peak_sampled_mib means no observed allocation.

| Start → end | Runs | Checkpoints | Event ms, median (range) | Median wall ms |
| --- | ---: | ---: | ---: | ---: |
| 0 → 20,000 | 10 | 190 | 142.346 (138.379–149.621) | 142.864 |
| 10,000 → 20,000 | 10 | 30 | 70.965 (64.822–73.893) | 71.634 |

Each dataset used seeds 1 through 5. All 22,359,040 evidence words
compared at these checkpoints matched CPU Rust. The driver also checked
the cursor, raw hidden sums, errors and buffer guards. For each dataset,
seed 1 passed Compute Sanitizer memcheck and synccheck through step 64
(seven checkpoints per tool). These are extra checks outside the table.
The initial analysis script read the metadata header as a checkpoint.
The corrected reader verified separate headers on all reruns. Local
experiment identifiers are eatDeviceA, eatDeviceB, eatDeviceC and
bankVerify23.

The device observations cover checkpoints. The CPU replay above checks
every step. The timings exclude graph construction, file I/O, transfers
and verification and include the first graph launch. They measure the
compact fixed-rule training replay only. They cannot establish an
end-to-end training advantage or qualify the public optimizer.
