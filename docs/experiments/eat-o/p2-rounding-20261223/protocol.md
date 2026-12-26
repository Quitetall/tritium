# Does stochastic rounding preserve small evidence updates?

Freeze before training. Repeat the [finite P2 storage study](../p2-state-20261223/protocol.md)
with the same inputs, split, training order, initialization, evaluation
rule, step counts, validation sizes, diagnostics and byte accounting.
No test data, STE, hidden master weights or per-weight random state.
The 3:1 model and integer loss-change rule are unchanged.

## Mechanism

Compute the two new counters and any trit transition in the original
signed arithmetic, then store each counter. For a magnitude between
adjacent codes in the same trit region, select the higher magnitude
with probability equal to its fractional distance from the lower one.
Apply the sign afterward. For spacing 16 and magnitude 37, the possible
stored magnitudes are 32 and 48, with probabilities 11/16 and 5/16.
At the top of the neutral region, if the next grid point would turn
the trit on, keep the largest neutral magnitude. Clip overflow at the
largest non-reserved magnitude. Those two cases remain biased. The
unchanged ±256 thresholds and ±512 centers remain exactly representable.

Use the high half of the SplitMix64 output for the counter
`(seed << 48) | (step << 18) | (edge << 1) | plane`. The low bits of
that half give an integer in the power-of-two gap. Step numbers start
at zero. The two planes use distinct draws. Training order and
initialization have independent streams. Resuming needs the normal seed
and step plus the packed bytes. Exercise restart at step 10,000. Test
every interval, endpoint, sign and available draw in the host suite.

## Measurement

Each of MNIST and Fashion-MNIST gets five paired seeds, 20,000 updates
each. Include exact 16+16 and both rounding rules for coarse, fine,
linear12, tapered8, linear8 and wide8. The names denote the same formats
as in the previous study. For example, fine preserves the fine bank
exactly and rounds only the tapered coarse bank. Stochastic arms start
with `sr-`. Replay all 350 nearest and exact observations against the
previous study. Include all six stochastic variants, even failures.
Rerun one paired seed for determinism. Use only training IDX inputs.

The primary contrast is stochastic versus nearest for tapered8 on each
dataset. Report paired mean accuracy differences in percentage points,
descriptive 95% t intervals over the five seeds, loss, reversals, jumps,
clamps, updates rounded away, training rate and physical bank bytes.
Treat wide8 stability and the other contrasts as exploratory. Compare
against the exact bank separately. This is an optimizer-state experiment.
It cannot establish performance on GPU, other architectures or a final
test set. Keep the inference and public optimizer implementations unchanged.

```sh
cargo test --release --locked -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --release --locked -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-p2-state.py "$EXAMPLES/ternary_discrete" "$DATA" "$OUT" --workers 2 --rounding
```
