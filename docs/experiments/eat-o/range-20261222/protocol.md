# Range and sparse evidence

Reuse the [full-coverage protocol](../discrete-20261222/protocol.md), data,
seeds, validation, and control. Select each new rule by minimum tuning
loss on the grid 3, 4, 5, 6. Hold the streamed exact rule at 4 to reproduce
raw-edge half retention. Repeat the original packed arm at its selected 5.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-discrete.py "$EXAMPLES/ternary_discrete" "$IDX" "$OUT" --workers 4 --study range
```

With integer output sums, let e be the raw error vector, w the old output
weight column for a hidden unit, and d its change in activation. The loss
change before rescaling is d × (2 e·w + d w·w). A legal adjacent move gives
d in {−1, 0, 1}. Once these two sums are known the update needs only a
pixel, the preactivation remainder and its original trit. Skip zeros.
Finish all first-layer coordinates before changing any output weights.
A zero step has no time decay in these arms. Equivalence requires every
element of i32 state, each trit and all counters to match the dense rule.

Each linear arm uses an actual i16 with nearest rounding and fixed
2^9 or 2^11 units per trit. The tapered arms store a signed i16 code,
exact below magnitude 4096. Each further group of 2048 codes doubles
spacing. Use 2^11 or 2^15 units per trit. Clamp a rounded zero-cell value
inside its cell. Report lost updates and range saturation separately.

The adjacent arm forces a direct sign jump to stop in the zero cell.
The adaptive arm uses the previous rate of changes to shift the next
step down by one more bit above 64 changes, or up below eight changes,
with zero to three extra right shifts. All use half retention. Include
a separate execution copy of the trits when accounting for memory. A
lower number of changes does not guarantee better training. The same
validation data are being reused, so results remain exploratory.
