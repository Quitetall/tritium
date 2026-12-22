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
