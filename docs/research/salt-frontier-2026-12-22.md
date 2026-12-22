# Qwen4 SALT gate projection study

## Protocol

Keep quantization work separate from the lossless execution experiments.
Use the BF16 checkpoint and the stored P2 GPTQ checkpoint from
[the multi-plane run](qwen4-ptq-multiplane-2026-12-04.md). The probe
pins the original calibration and evaluation files independently by SHA256.
Use a local CPU environment with the Qwen4 reference modules.

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -B scripts/tests/test_salt_frontier.py -v
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -B scripts/salt_frontier.py \
    --model "$BF16" --ternary "$GPTQ" --data "$DATA" --output "$REPORT"
```

Capture the input to the first layer's MLP experts from the reference
model. Take 16 sequences at equal strides from each split and use the
first 256 tokens per sequence. Keep token positions and top-eight routing
from BF16. Take every eighth gate row (64 of 512), all 2048 columns, the
shared expert and eight evenly spaced quantiles of routed experts with
at least 32 calibration hits. Use stable expert ID ties. Never select by
held-out routing. Report missing held-out coverage explicitly.

Measure the squared output error divided by held-out BF16 weight projection
energy, accumulated in FP64, with and without routing probabilities. The
shared projection uses unit routing weights. Report per-panel errors and the
median over the routed panel. These are projection proxies and cannot establish
full-model quality. Hash the source rows, inputs, route IDs and decoded weights.

Keep the stored P2 model fixed as a control. Test P1 through P4 balanced
base-three geometric ladders, P1 through P3 independent activation-weighted
scales, uniform weight-only P2, full-row joint scale refits after FP16
rounding, an additive P1 residual on GPTQ P2 and BF16 low-rank corrections
of rank 2 and 8. For the fresh fits, use six iterations and two restarts.
Mix the independent P1, P2 and P3 candidates at 1.25 to 2.75 planes per
tile in quarter-plane increments. Use marginal gains of the isolated tile
weighted by calibration outputs or by squared weight error. Pool adjacent
increasing gains and break ties in plane-major order. This heuristic can
miss the optimum when errors on different tiles are correlated.

Compare actual D2 and B3 payloads on 256-element execution tiles. Include
the two G128 half scales per plane, final B3 padding, a packed two-bit
selector per mixed tile, and both low-rank factors when used. Exclude
container metadata, offsets, alignment and host staging. The numbers apply
to the measured row slices. Rank overhead depends on the number of rows.
Keep the canonical checkpoints immutable. The run emits measurements only.

## First run

Measured at `4dee03a5a2bc7d61ac3a7eb16c2dc07406c9cca1` with the commands
above. The executable script, inputs and methods were frozen before the
measurements. The [252 measurements](../experiments/salt/frontier-20261222/trials.jsonl)
and [summary](../experiments/salt/frontier-20261222/summary.csv) cover
all nine slices. The last two columns below use route-weighted error,
with one observation per selected expert. A win means lower error than
the stored GPTQ slice. A median can hide catastrophic failures.

| Method | D2 bits/weight | B3 bits/weight | Shared error | Median routed error | Routed wins of 8 |
|---|---:|---:|---:|---:|---:|
| GPTQ P2 | 4.250 | 3.500 | 0.001852 | 0.010390 | — |
| GPTQ P2 scale refit | 4.250 | 3.500 | 0.001733 | 0.015327 | 0 |
| Geometric P1 | 2.125 | 1.750 | 0.089316 | 0.154491 | 0 |
| Geometric P2 | 4.250 | 3.500 | 0.008989 | 0.030446 | 0 |
| Geometric P3 | 6.375 | 5.250 | 0.001063 | 0.003006 | 8 |
| Geometric P4 | 8.500 | 7.000 | 0.000096 | 0.000351 | 8 |
| Diagonal P2 | 4.250 | 3.500 | 0.003849 | 0.024258 | 0 |
| Diagonal P3 | 6.375 | 5.250 | 0.001273 | 0.005634 | 6 |
| GPTQ + P1 residual | 6.375 | 5.250 | 0.000938 | 0.005619 | 7 |
| GPTQ + rank 2 | 4.766 | 4.016 | 0.001608 | 0.009819 | 8 |
| GPTQ + rank 8 | 6.313 | 5.563 | 0.001223 | 0.008410 | 8 |
| Output-weighted mix, 2.75 | 5.852 | 4.820 | 0.001342 | 0.007695 | 6 |

The fresh diagonal fits used far fewer calibration tokens than the original
GPTQ checkpoint. Their loss relative to GPTQ does not isolate the fitting
algorithm. The geometric P3 result suggests testing selective upgrades to
the stored P2 model. The mixed trial above instead chooses between fresh
independent fits.

**Counterexample.** Expert 166 has just 32 calibration hits, equal to the
number of fitted scale parameters per row. Its GPTQ scale refit reduced
calibration error to 0.000020 while route-weighted held-out error reached
216.878. The new diagonal fit followed by scale refitting also failed
(196.534). Reject both unconstrained refits for routed use. The first
local audit rejected these two outliers, and a second pass retained them
as explicit rejections while checking finite metrics and byte arithmetic
for the complete grid. Both original observations remain in the report.

Local evidence under `/mnt/4tb/artifacts/Tritium/keep/oxide-complete-1222`
includes `saltStudy1.sh`, `auditFrontier.sh` and `auditFrontier2.sh`.
PyTorch 2.11.0 and Transformers 5.27.0.dev0 ran on the i9-14900K with
four worker threads. Reference PyTorch convolution and gated delta rule
were active. The initial fast gate picked an older installed Python wheel.
A test-only resolution fix bound the reference modules to the checkout.
No inference checkpoint or production dispatch was changed.
