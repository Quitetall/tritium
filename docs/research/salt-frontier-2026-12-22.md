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
