# Qwen4 layer zero mixture output and precision budgets

## Protocol

Freeze selection before observing the held-out output errors. This
follow-up measures the full 256-expert mixture on the layer zero BF16
inputs of Qwen4 35B A3B. The control uses the actual P2 expert weights
and Q8 shared expert of the Q8-mixer checkpoint. Keep the BF16 router,
routing IDs, gates and input activations fixed. Compute projections in
FP32 and measure error in FP64. This isolates the nonlinear MLP under
fixed routes. It does not measure perplexity, generated tokens, device
throughput or errors accumulated in other layers.

Use the calibration sequences from the [earlier panel](salt-frontier-2026-12-22.md).
Use the 16 odd-numbered evaluation sequences, indexed from zero, instead
of the 16 even ones used by the panel. Take the first 256 tokens in
each sequence. Check both dataset hashes and the selected rows. Reject
overlap of complete sequences and verify original calibration routing.
Do not inspect evaluation data when choosing experts.

Reconstruct each stored expert and a candidate with one additional
plane. Keep the first two planes byte for byte. Fit the third to the
residual with the G128 geometric fitter and calibration second moments
from the input of each matrix. Use the original BF16 gate and up weights
for the down input. Experts with no calibration examples use a uniform
diagonal. Compute reference, P2 and P2-plus-residual expert outputs
including SiLU, up and down. Look for losses caused by nonlinear
composition, including shared-expert and routed contributions. Compare
the following rankings at 8, 16, 32, 64 and 128 upgraded experts.

- Random permutation with seed 20261222.
- Calibration route counts.
- Sum of squared calibration route weights.
- Reduction of route-weighted squared expert output error.
- Greedy improvement of the complete mixture with cross terms between
  co-routed experts, including error in the fixed Q8 shared branch.

Cap the chosen sets at those exact sizes even if a marginal gain is
negative. Use stable expert IDs to break ties. Include all P2 and all
upgraded controls and compare the fixed upgrade applied only to
gate/up and only to down for attribution. Report per-sequence errors,
all expert gains and losses, stored bytes for D2 and B3 plus a 256-entry
i32 slot map for mixed assignments. Include the FP16 group scales.
Report shared Q8 storage separately. Count routed payload per token
under no reuse, plus distinct-expert bytes per fixed eight-token group.
Treat these as logical demands. Exclude headers, alignment, routing,
scratch and launch overhead. No new checkpoint, runtime option or format
is produced.

Use a local CPU environment with the same reference modules as the panel.
Set MODEL to the BF16 source, QUANT to the P2 checkpoint with Q8 mixers,
DATA to the two pinned token files' directory and REPORT to a fresh
external report. In a build slot run

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python3 -B scripts/salt_moe_output.py --model "$MODEL" --ternary "$QUANT" \
  --data "$DATA" --output "$REPORT"
```

## Results

The [complete run](../experiments/salt/moe-output-20261222/trials.jsonl)
on `2c3ec7da435b04cfa70f5ca3223d9a9bae798ed4` took 215 seconds on
the shared i9-14900K with PyTorch 2.11.0. Peak RSS was 4,122,656 KiB.
The [summary](../experiments/salt/moe-output-20261222/summary.csv)
covers all 29 mixtures. The reference used the PyTorch fallback for
the convolution and gated delta rule. The calibration routes matched
the earlier panel. All 32,768 routed positions in each split were covered.
Four experts had no calibration hits and nine had no evaluation hits.
The input record binds the files, selection, activations, routes and
probabilities. Local commands and independent accounting checks are in
moeInputs, moeTests1, moeSweep1 and moeAudit1.

The error ratio is total squared output error divided by total squared
BF16-source output energy over 16 held-out sequences. Gain is the
fraction of the gap from P2 to P3 removed by a method. Logical bytes
count the routed branch only. The common Q8 shared expert adds 3,342,336
stored bytes. The reuse column assumes one load per distinct expert
in each consecutive eight-token window, including repeats from different
top-eight slots. It is an ideal payload estimate.

| Selection | B3 bits/weight | Error ratio | Gain | MB/token | MB/token with reuse |
|---|---:|---:|---:|---:|---:|
| P2 | 3.500 | 0.004270 | 0% | 11.010 | 7.985 |
| Joint, 8 | 3.555 | 0.003851 | 16.7% | 11.438 | 8.287 |
| Joint, 16 | 3.609 | 0.003466 | 32.1% | 11.924 | 8.611 |
| Random, 32 | 3.719 | 0.003964 | 12.2% | 11.484 | 8.342 |
| Hits, 32 | 3.719 | 0.003302 | 38.6% | 12.939 | 9.222 |
| Gain, 32 | 3.719 | 0.002836 | 57.2% | 12.590 | 9.118 |
| Joint, 32 | 3.719 | 0.002889 | 55.1% | 12.526 | 9.073 |
| Joint, 64 | 3.938 | 0.002246 | 80.8% | 13.821 | 9.975 |
| Down only, all | 4.083 | 0.002872 | 55.8% | 12.845 | 9.315 |
| Gain, 128 | 4.375 | 0.001876 | 95.6% | 15.235 | 10.994 |
| Gate/up only, all | 4.667 | 0.003070 | 47.9% | 14.680 | 10.646 |
| P3 | 5.250 | 0.001765 | 100% | 16.515 | 11.977 |

**Where to spend a plane.** Selecting 32 experts by their isolated
output gain reduced error on every evaluation sequence. It used 6.25%
more static space than P2 and 14.35% more logical routed bytes per token.
Popular experts affect traffic more than model size. A bandwidth budget
should charge the observed route counts too. The down-only intervention
also beat gate/up-only at half the added payload. These attribution
experiments do not imply mixed matrix depths are supported by the
checkpoint reader.

**Counterevidence.** At 32 upgrades, the joint calibration ranking and
the isolated gain ranking agreed on 31 experts. The joint choice lost
on all 16 evaluation sequences. At 64 upgrades the joint choice won
eight sequences and had slightly lower aggregate error. Ten experts had
higher isolated held-out error with an extra plane. Their IDs were 37,
89, 90, 102, 115, 119, 134, 177, 182 and 223. No single ranking won at
every budget. Keep all methods experimental until the full model and
actual latency are measured.
