# How much precision does each P2 plane need?

Freeze before the runs. This experiment uses the [finite P2 rule](../compact-20261222/README.md)
and hidden width 128. It never changes the public optimizer, TOPT,
checkpoint formats or inference. All settings use the same two-plane
model, integer finite loss credits, 3:1 scale ladder, divisor 6, shift 3
and one-bit smaller fine-plane step. The only intervention is the storage
of the two signed evidence counters after each update. Both trits must be
recoverable directly from stored evidence, without separate trit storage.
There are no floating-point master weights.

## Fixed arms

A magnitude of 256 selects a nonzero trit and 512 is its center. Preserve
the sign and current region during rounding so storage alone cannot flip
a trit. Round the magnitude to nearest with ties upward and clamp to the
representable range. Reserve each signed minimum. Keep the ±32,767
update clamp and the existing half retention on transitions.

| Arm | Coarse | Fine | Bytes per edge |
| --- | --- | --- | ---: |
| exact | i16 | i16 | 4 |
| coarse | i16 | tapered 8 | 3 |
| fine | tapered 8 | i16 | 3 |
| linear12 | signed 12, spacing 4 | signed 12, spacing 4 | 3 |
| wide12 | signed 12, spacing 16 | signed 12, spacing 16 | 3 |
| linear8 | signed 8, spacing 16 | signed 8, spacing 16 | 2 |
| wide8 | signed 8, spacing 64 | signed 8, spacing 64 | 2 |
| tapered8 | tapered 8 | tapered 8 | 2 |

Tapered 8 encodes magnitudes 0–31 as multiples of 16, then groups of
16 codes with doubled spacing at every power of two, starting at 512.
The first group is 512 through 992, then 1,024 through 1,984 and so on
through 31,744. This keeps the threshold and both trit centers exact.

## Paired validation only

Use the four training IDX files from the [frozen input list](../transfer-20261222/input.sha256).
Do not read either test split. Each dataset uses indices 0–54,999 for
training and 56,000–59,999 for validation. Seeds 1 through 5, 20,000
sampled updates per seed. Evaluate at 0, 5,000, 10,000, 15,000 and
20,000. Rotate method order and reverse on alternate seeds. All controls
must match the previous [compact replay](../compact-20261222/replay.csv)
model and bank hashes and the MNIST [scale study](../scale-20261222/curve.csv)
at every matching point. Check the two matrix shapes, initialization,
thresholds, exact bank round trips, reserved codes, physical storage
size and resume at step 10,000. Retain failed runs.

Primary contrasts are tapered8 and linear12 minus exact. Report the
mean change in validation accuracy in percentage points with descriptive
paired 95% t intervals across five training seeds. For the remaining arms
report all outcomes as exploratory. Include training-only duration,
physical storage, loss, per-plane changes, reversals, sign jumps, range
clamps and nonzero evidence updates rounded away. Count direction memory
separately as diagnostic state. Speed on the shared CPU cannot establish
GPU performance. No tuning or adoption based on test-set scores.

```sh
cargo test --release --locked -p tritium-train --example ternary_discrete
cargo build --release --locked -p tritium-train --example ternary_discrete
# DATA holds mnist and fashion subdirectories. OUT must be new.
python3 -B scripts/run-eat-p2-state.py "$EXAMPLES/ternary_discrete" "$DATA" "$OUT"
```
