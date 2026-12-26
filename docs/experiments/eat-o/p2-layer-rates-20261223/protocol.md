# Separating update sizes on the two-layer integer classifier

The [joint update study](../p2-levels-20261223/results.md) selected the
largest available shift for the direct rule. Test two explanations for
its accuracy gap against matched STE. Is the overall step too large,
and does the output layer need a different step from the hidden layer?

Use the previous architecture, initialization, update, activation,
normalization, evaluation splits and midway restart unchanged. Pair,
carry and STE each have 101,632 state words (203,264 bytes, including
both deployed trits). Only pair has neither a latent master nor an STE.
The diagnostic last-direction bytes are never read by the update.
Count integer level changes separately for hidden and output weights.
Each coordinate sees the loss signal from the original forward pass.

## Selection and controls

Before examining new scores, freeze the complete 12 by 12 grid of
hidden and output shifts from 0 through 11 for each rule. The grid
contains the original eight tied rates and 4 slower tied rates. Each
increment halves the nominal update before rounding. Very small steps
may quantize to zero. Require exact historical scores, counters and
bank hashes on all overlapping tied runs. Do not extrapolate beyond
this grid. Flag any optimum touching either end.

1. Train for 10,000 examples from MNIST training indices 0..54999 with
   seed 101. Evaluate the next 1,000 images. Choose the smallest raw
   loss sum separately on the diagonal and across all pairs. Break ties
   by ascending hidden shift then output shift.
2. Freeze all six selections before validation. Run each distinct
   selection on both MNIST and Fashion-MNIST for seeds 1 through 5.
   Use 20,000 examples and the last 4,000 images of each training set
   for evaluation. Share identical runs between policies. Never open
   official test files. Earlier studies have used these validation
   splits. These are exploratory comparisons.
3. Report paired differences in percentage points and descriptive
   two-sided 95% Student intervals over five seeds. Primary comparisons
   are split pair versus tied pair and split pair versus split STE.
   Also report accuracy, loss, throughput, layer movement and reversals.
   CPU durations on a shared machine are descriptive. No inference,
   production optimizer or GPU claims follow.

## Reproduction

Use the four training-file digests in
[the manifest](../transfer-20261222/input.sha256) with sibling
`mnist` and `fashion` directories in `$DATA`.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --locked --release -p tritium-train --example ternary_discrete
python3 scripts/run-eat-levels.py "$CARGO_TARGET_DIR/release/examples/ternary_discrete" \
  "$DATA" "$OUT" --workers 2 --layer-rates
```

Each job records the command, initial and final host loads, trace, bank
and model hashes, bytes and elapsed training microseconds. A failed
job invalidates the sweep. Keep the original output directory unchanged.
