# Locked test of 16-bit direct two-plane training

The [validation study](../p2-bin-credit-20261227/results.md) found that
a finite bin average could match or beat the joint STE on some clothing
runs while reducing weight reversals. Digits showed a different result.
Replicate using unseen training seeds, keeping both outcomes. Freeze
the implementation, schedule and this protocol before computing any
new test scores. The public optimizer and its state format stay unchanged.

## What is fixed

Use the [input digests](../transfer-20261222/input.sha256) for the
official MNIST and Fashion-MNIST training and test IDX files. The prior
[transfer study](../transfer-20261222/results.md) has used these test
sets for other training rules. No claim of a new dataset follows.

Train from scratch with the exact same integer 784–128–10 model,
output divisor six, 20,000 sampled examples from training indices
0 through 54,999, deterministic index schedule and byte-only halfway
restart. Keep the validation study's selected rates on both tasks.
Exclude the retention variants, which showed no consistent advantage.
No early stopping, tuning, checkpoint selection, teacher or test-time
augmentation. No discarded seeds. Record every command and failure.

| Method | Hidden shift | Output shift |
| --- | ---: | ---: |
| Bin-averaged finite credit | 6 | 7 |
| Direct probe of radius eight | 7 | 7 |
| Joint STE with an integer latent | 1 | 1 |
| Finite carry with an integer latent | 1 | 1 |

1. Use seeds 1 through 5 as replication controls. Require their final
   bank and model digests and all movement counts to reproduce the
   previously recorded validation runs exactly. The original data are
   immutable. Use seeds 6 through 15 as the **primary** cohort. Report
   the two cohorts separately. Rotate the four methods by seed,
   reversing on even seeds, on both datasets.
2. Complete all 120 training jobs and freeze their hashes **before**
   scoring the test examples. The training command must never open
   a test file. Export the deployed scores' integer weights and the
   complete transition bank to a private directory. For all new seeds,
   initialization must agree across methods. The deployed numerator
   is the only weight used for inference. Keep every model.
3. Use only the final checkpoint to score all 10,000 test cases per
   model. Reconstruct the integer logits from the bank, using nonnegative
   hidden sums divided by 768, then signed truncation toward zero after
   division by six at output. Choose the first maximum. Report correct
   counts, integer sum of squared errors, and the hash of the ordered
   predictions. Require a second implementation to recover the deployed
   model and match every prediction and the total integer loss. No test
   score is used as a training input or selection criterion.
4. The primary comparison is bin minus joint STE on each dataset for
   seeds 6 through 15, in accuracy percentage points. Report all paired
   counts, wins, ties, losses, mean and two-sided paired 95% Student
   intervals for seed variation, plus both finite controls. Compare
   exact reversals, transitions, per-image loss, persistent state and
   observed training speed. Report the paired mean number of correct
   models per test image as a separate sensitivity check with a 95%
   interval over images. This conditions on the trained models and
   does not replace the seed analysis or a joint uncertainty estimate.
   Report both datasets even if their conclusions differ. No adjustment
   for multiple comparisons, GPU claim or production adoption.

The [runner](../../../../scripts/run-eat-bin-test.py) stages training
and scoring separately and supports one to four CPU workers. Use the
same checked-out revision and binary for both stages. Set `IDX` to the
external data root and `OUT` to a fresh private folder.

```sh
timeout 2700 cargo build --locked --release -p tritium-train --example ternary_discrete
EXE="$CARGO_TARGET_DIR/release/examples/ternary_discrete"
timeout 12700 python3 -B scripts/run-eat-bin-test.py train "$EXE" "$IDX" "$OUT" --workers 2
timeout 7200 python3 -B scripts/run-eat-bin-test.py score "$EXE" "$IDX" "$OUT" --workers 2
```

Use one shared slot. The independent scoring check needs NumPy and
the Python blake3 package. All rates are descriptive under shared load.
