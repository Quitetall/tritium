# Can direct ternary training use loss beyond an activation plateau?

This experiment follows [the layer-rate study](../p2-layer-rates-20261223/results.md).
Changing the hidden and output rates did not close the direct rule's
gap to STE. Here we change how far the *loss calculation* can look
without increasing the size of a transition. Freeze the design and
implementation in Git before examining new training scores.

## Rule

Use the two-plane integer classifier and [direct pair rule](../p2-levels-20261223/protocol.md).
Each edge stores a deployed numerator q in −4 through 4 and two six-bit
counters. Initialization, output layer, activation, loss, counter scale,
rounding, clipping and reset stay fixed. Do not use the diagnostic
directions in training. All credits use the same frozen forward pass.

The hidden activation is the positive part of the raw sum divided by
768 and rounded down. A nonzero pixel x is at most 255. For each
direction, find the **first legal integer distance** d that would change
this activation by one bin. Require the candidate numerator to be in
range. Discard distances larger than the arm's radius. If no such change
is possible, that direction has zero credit. Otherwise compute the
reduction in raw squared loss at that candidate. Divide by d with signed
truncation toward zero before the usual pair update. The score at d is
an exact finite difference. Using it to move just one level is a
heuristic. A positive long-distance score need not reduce current loss
on that first step. Simultaneous changes can also interact.

- `probe1` measures the adjacent rule using the new calculation. Require
  exact agreement with `pair` on all overlapping trajectories.
- `probe3` can reach the neighboring coarse trit spacing.
- `probe8` can reach the entire remaining legal range.
- `ste` and `carry` are unchanged 16-bit latent controls. The direct
  arms have neither a latent master nor an STE. The trained model and
  optimizer together use 203,264 bytes in each arm.

## Frozen comparisons

Use only the four training IDX files pinned by [the manifest](../transfer-20261222/input.sha256).
Keep the previous seed schedule, hidden width of 128, output divisor of
6, training pool 0–54,999 and byte-only network restart at halfway.

1. Fix the direct output shift at 7, the previous study's selection.
   Tune each radius at all 12 hidden shifts, 0 through 11, on MNIST
   seed 101 for 10,000 updates. Also run the original pair calculation
   at those shifts. Evaluate training indices 55,000–55,999 and select
   minimum total integer loss, breaking ties by lower shift. Pin all
   choices before validation. Flag boundary selections.
2. For each dataset and each seed 1–5, train each selected radius and
   each radius at the previous fixed shifts (7, 7). Include pair at
   (7, 7) and at its selected shifts, plus the prior tied STE and
   finite carry controls at (1, 1). Share identical jobs. Rotate
   order across seeds and reverse alternate blocks. Record scores every
   5,000 updates through 20,000 on training indices 56,000–59,999.
   Repeat all selected direct arms on clothing seed 5 in fresh
   processes. Match hashes and counts again.
3. The primary contrast is probe3 minus probe1 at (7, 7). Report
   probe8 minus probe1, each tuned arm versus tuned probe1 and tied
   STE, and the selected controls separately. Use paired percentage
   point differences and descriptive two-sided 95% Student intervals
   over five seeds. Report loss per example, throughput, movement,
   reversals, activation coverage and physical bytes. Reused validation
   data and shared CPU load limit interpretation. No new test-split,
   GPU, public optimizer, checkpoint format or inference claims follow.

For probe arms count reachable legal activation changes and nonzero
scores by distance, including both signs. Count far scores that survive
the integer update and far scores triggering a transition. Count actual
numerator reversals independently from coarse and fine reversals.
Balanced carries can reverse a fine trit without reversing q. Keep
diagnostic, activation and restart memory separate from persistent
weights and evidence. Preserve unsuccessful runs and commands. No
incomplete grid or failed replay can support a comparison.

## Reproduce

Run the following in a build slot from the frozen clean revision with
the datasets under `$DATA/mnist` and `$DATA/fashion` and an unused
output directory. The runner verifies the training inputs and records
the source, command, compiler, executable and host load.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-probes.py "$CARGO_TARGET_DIR/release/examples/ternary_discrete" "$DATA" "$OUT" --workers 2
```
