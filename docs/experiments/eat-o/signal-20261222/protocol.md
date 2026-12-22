# Integer activations, error precision and a learned output scale

Use the [matched protocol](../matched-20261222/protocol.md), the same
55,000 training records, tuning and held-out slices, and sampled example
order. Keep each control at its earlier selected setting and require exact
trajectory replay. Use five seeds after selecting the minimum tuning loss
at seed 101. Preserve the unsuccessful settings. This is an exploratory
MNIST experiment on a reused split with no official test data.

## Signal boundaries

Start each new branch with the two-plane finite update from `salt/cost`.
The two signed i16 banks have 512 units per trit. Halve the fine-plane
step. Keep half the overshoot after a change. No floating master or STE
is used in these branches. Compare changes separately at shifts 3–6.

- A8 saturates nonnegative hidden activations to 255. A4 represents
  the nearest multiple of four in [0,60], rounding ties upward. Use the
  same activation at evaluation. Compute adjacent loss differences using
  the exact change of the quantized activation, including zero steps
  inside bins and both saturation boundaries.
- E8 and E4 round the ten signed pre-division logit errors to a common
  binary shift and at most 127 or 7 magnitude units. Choose the smallest
  shift that fits. Ties round away from zero. This is error quantization
  before the linear loss term. Keep the curvature term exact. Use wide
  accumulators. Also test A8+E8 and A4+E4.
- Learn a single common output denominator from the previous 256
  training predictions. Start at 24. Move at most one unit in [12,48]
  toward the lowest unrounded squared loss. Check this by exact integer
  cross multiplication. Use the new divisor for subsequent target
  construction and evaluation. Compare this alone and with A8+E8.
  A change in denominator also changes the effective loss scale.
- Probe hysteresis by increasing the threshold for leaving a trit by
  64 evidence units in either direction. Compare alone and with A8+E8.
  Record delayed moves, reversals and the final accuracy.

No claim of sub-byte allocation follows from a restricted set of values.
Count optimizer arrays, execution storage and adaptive statistics explicitly.
Report changed activation and error counts, convergence, saturation and
shared-host throughput. Retain the original matched P2 finite, FP32-master
STE and i16 STE controls plus the original single-plane carry.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-discrete.py "$EXAMPLES/ternary_discrete" "$IDX" "$OUT" --workers 4 --study signal
```
