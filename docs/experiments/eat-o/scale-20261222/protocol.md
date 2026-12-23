# Match output scale and learning-rate searches across P2 rules

All ten adaptive runs in the [signal study](../signal-20261222/results.md)
ended at the smallest allowed denominator. The earlier STE controls
used a larger target. Give all three methods the same search budget
and separate fixed-scale gains from learning the scale.

Use the existing MNIST records, model, sampled examples, split and seeds.
No new data. Keep the coarse and fine trits, initial states, exact forward
pass, evaluation and cost of the fine plane the same. Change only the
following factors.

- Test finite adjacent changes with the i16 evidence bank (`cost`),
  STE sharing that bank (`ste16`) and STE with FP32 master parameters
  (`master`). Replay the one-plane carry at the original shift 4.
- For each method, try a fixed output divisor of 6, 9, 12, 18 or 24.
  Add the earlier 12–48 adaptive search and a wider 6–48 search, both
  starting at 24. Both update after every 256 training predictions.
  The objective uses the pre-division error against 256 times the
  divisor. A smaller divisor changes the training objective and the
  effective step. Scale adaptation uses no validation labels.
- Tune shifts 2 through 7 for each method and divisor on the seed-101
  tuning split. Select the lowest integer tuning loss, then smaller
  shift and lexical arm for ties, both within each divisor and across
  all seven choices per method. Save all selections before testing
  seeds 1 through 5. The across-divisor choice is the primary comparison.

Retain all 127 tuning and 110 paired trials. Compare means, paired
95% t intervals, loss, reversals, speed, state and final divisor.
Report the same-divisor results even if they disagree with the primary
comparison. With 42 choices per rule and a reused 1,000-example tuning
split the selected winner can be unstable. Generalization requires an
independent dataset and evaluation. No default changes.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-discrete.py "$EXAMPLES/ternary_discrete" "$IDX" "$OUT" --workers 4 --study scale
```
