# One 16-bit word for two ternary planes

Freeze the design before the first training run. The previous
[rounding study](../p2-rounding-20261223/results.md) compressed two
evidence fields independently. Here the 3:1 numerator
`q = 3 * coarse + fine` has exactly nine states from −4 through +4.
Use the unique balanced representation for every q. For example, a step
from 1 to 2 updates both trits from (0, 1) to (1, −1). Every method
starts with a random coarse trit, zero fine trit, 128 hidden units,
the original integer activations, and output divisor 6.

## Interventions

- **Pair** stores q in four bits and two unsigned six-bit counters, one
  per adjacent direction. Compute the exact single-coordinate reduction
  in pre-division squared loss for each legal move against one frozen
  forward pass. Add signed credit after scaling its magnitude by 32/9,
  truncating, then rounding to the closest counter unit at shift + 5.
  Negative totals clamp to zero. At 64 take one legal step and clear
  both counters. A move never skips an intermediate integer level.
  No floating-point state, master parameter or STE participates.
- **Decay** is pair with release of the nearest integer to 1/16 of
  each pending total per informative event. Idle coordinates keep
  their state. **Compete** instead clears the opposite direction
  on positive raw credit, including positive sub-unit events.
- **Carry** uses a signed 16-bit latent, 512 units per level and half
  retention at a transition. Round the signed step at shift + 7 using
  the original rule. Use a centered difference in the interior and
  the one legal direction at an endpoint. Large updates can skip levels.
- **STE** uses the same signed latent and retention as carry with the
  linear extension of the activation for active units. The logarithmic
  learning-rate grid is the same for both. These two have fixed-point
  master semantics even though neither uses a floating master.
- Replay three two-counter controls in the original harness, independent
  finite credit (`salt/cost@6`), i16 STE (`salt/ste16@6`) and FP32 master
  STE (`salt/master@6`). They store two independent fields with the
  existing half-rate fine plane. These controls cache execution weights.
  The [compact representation](../compact-20261222/README.md) reproduces
  the finite model without the cached weights. Charge the actual bytes
  and show the compact baseline separately.

## Selection and measurement

Use the four original [training files](../transfer-20261222/input.sha256).
No test records. Use indices 0 through 54,999 as the training pool.
Tune all eight methods on MNIST seed 101 for 10,000 sampled updates
with shifts 0 through 7. Select by minimum squared loss on indices
55,000 through 55,999, breaking ties by smaller shift. Record the
complete selection before validation. Report any grid boundary selections
without adjusting them during this experiment.

Train from scratch on each dataset with each selected MNIST setting,
20,000 sampled examples per seed, seeds 1 through 5. Compare on
indices 56,000 through 59,999. Rotate order and reverse on alternate
seeds. Each trial includes the initialization, then evaluation every
5,000 examples. Rebuild joint-level states from the stored bytes halfway.
Keep the timestamps, command, inputs and diagnostics for every run.

Primary contrast is pair versus STE at equal joint storage. Also report
carry versus STE, pair versus carry, and all differences versus independent
finite credit. Use descriptive paired 95% t intervals over the five
training seeds, accuracy, raw loss, per-plane changes, sign jumps,
reversals, skipped levels, byte counts and throughput. Keep activation
and diagnostic scratch separate. Counts of plane reversals include
arithmetic carries, which can reverse the fine trit without reversing q.
This is a study of one layer pair on reused development data. No test,
GPU or production optimizer conclusions follow.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-levels.py "$EXAMPLES/ternary_discrete" "$DATA" "$OUT" --workers 2
```

Local execution uses a build slot and fresh output directory. The runner
requires a clean study checkout and checks all previous model identities
that overlap the scale study. The command is confined to research examples.
