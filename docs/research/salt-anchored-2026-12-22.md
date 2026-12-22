# Qwen4 SALT selective third plane and scale regularization

Reuse the [first frontier](salt-frontier-2026-12-22.md) model, CPU
reference, expert panel, inputs and evaluation metrics. Repeat the command
with `--study anchored` and a new report path. Recheck the original P2
and geometric P3 controls before comparing outcomes. Reusing these
held-out sequences after inspecting the first run makes this exploratory.

At the original P2 byte budget solve a regularized least-squares update
to the stored scales. Add a quadratic penalty centered on the original
scales, with coefficient equal to the mean diagonal of the row's normal
matrix times 32, 128, 512 or 2048, divided by its calibration sample count.
Keep the nonnegative FP16-rounded proposal only if calibration error falls
and weight-error energy grows by at most 1% on the row. This restriction
is local to the probe.

For 1, 2, 4, 6 or 7 eighths of the tiles replace stored GPTQ P2 by geometric
P3. This is a complete tile replacement, including both initial planes.
Charge one extra selector bit per tile. Compare three strategies.

- Sort isolated improvements in squared weight error.
- Sort isolated improvements in calibration output error.
- Consider all 256 assignments of eight tiles per row. For each possible
  number of upgrades keep the best full-row assignment. Solve the exact
  allocation across rows with dynamic programming. Test the result against
  exhaustive evaluation on a small matrix.

The whole-row method includes cross terms between tiles. It minimizes
the sampled calibration objective. Assess its generalization separately,
including all per-expert losses and the sparse counterexample. These
measurements do not alter checkpoint formats, schedules or dispatch.

## Results

The 189 records at `5e74beb0fed41401362f73f468864b07bfd796f3` use the
protocol above. The [full dataset](../experiments/salt/anchored-20261222/trials.jsonl)
contains all original and reconstructed tensor hashes.
The [summary](../experiments/salt/anchored-20261222/summary.csv) includes
all alternatives. The command was the original study with
`--study anchored`, in the same CPU environment. No checkpoint was
written. All 18 repeated controls matched exactly, as did the selected
experts, sample counts, routing IDs, activation and source row digests.

| Method | B3 bits/weight | Shared error | Median routed error | Wins over stored P2 |
|---|---:|---:|---:|---:|
| Stored GPTQ P2 | 3.5000 | 0.001852 | 0.010390 | — |
| Scale prior 32 | 3.5000 | 0.001842 | 0.010390 | 1/8 |
| Scale prior 128 | 3.5000 | 0.001841 | 0.010380 | 4/8 |
| Scale prior 512 | 3.5000 | 0.001826 | 0.010185 | 7/8 |
| Scale prior 2048 | 3.5000 | 0.001800 | 0.010247 | 8/8 |
| Row, 1/8 | 3.7227 | 0.001298 | 0.008774 | 8/8 |
| Row, 1/4 | 3.9414 | 0.001054 | 0.007689 | 8/8 |
| Weight, 1/2 | 4.3789 | 0.001162 | 0.005653 | 8/8 |
| Output, 1/2 | 4.3789 | 0.000946 | 0.005809 | 8/8 |
| Row, 1/2 | 4.3789 | 0.000844 | 0.005599 | 8/8 |
| Row, 3/4 | 4.8164 | 0.000707 | 0.003707 | 8/8 |
| Row, 7/8 | 5.0352 | 0.000660 | 0.002831 | 8/8 |
| Geometric P3 | 5.2500 | 0.001063 | 0.003006 | 8/8 |

Expert 166 had route-weighted error 0.018015 at P2 and 216.878 on the
first unconstrained scale refit. All four anchored fits kept its error at
or below 0.018124. Prior 2048 attained 0.017991 on that slice and improved
the median per-expert error by 1.38% at constant size. It is the most
consistent of the tested priors. Prior 512 has a lower aggregate median
but lost one expert comparison. The anchor and the 1% trust region were
tested together, so their effects cannot be separated here.

For each routed expert compute (P2 error − mixed error) / (P2 error − P3
error). At half upgrades, the median fraction was 70.49% for whole-row
selection, 63.75% for weight error and 63.33% for isolated output error.
Whole-row 7/8 beat uniform geometric P3 on six of eight routed slices
and the shared slice. It lost on experts 194 and 166 by 0.83% and 4.59%.
The mixed rows can outperform P3 because some original P2 tiles remain
more accurate and neighboring tile errors interact. They cannot be
deployed by simply appending a bitstream to the old two planes.

The payload measurement excludes rank directories, alignment and package
metadata. Recalibrate on fresh rows before recommending changes to whole
layers. The original and the follow-up reused the same evaluation set,
one layer and one model. No full-model loss or throughput is inferred.

The local archive `/mnt/4tb/artifacts/Tritium/keep/oxide-complete-1222`
contains `saltStudy2.sh`, `anchorAudit.sh` and `verify_anchor.py`.
The independent audit recomputed byte counts, compared all controls
and confirmed that row calibration cost never exceeded either isolated
choice at the same budget. Seven CPU tests passed in both environments.
