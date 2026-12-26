# Does more calibration improve a fixed-size Qwen4 SALT expert?

## Question

The [fixed-cap study](../expert-cap-20261223/README.md) recovered 85.89%
of the P2 to P3 error gap on calibration and 51.24% and 53.47% on two
other panels at the middle budget. Test how much of this gap reflects
the choice of which rows get a third plane. Keep the plane values,
scales and per-expert payload identical across selection methods.

## Frozen experiment

Use Qwen4 35B A3B layer zero, all 256 routed experts, SiLU, the dense
BF16 source, eight fixed router selections per token and the same shared
Q8 branch. Use the original G128 P2 trits and scales. Refit the residual
plane **once**, only on the original 16 sequences (calibration offset
zero with stride nine). Check every matrix against the pinned study,
including the residual codes and scales. Reproduce every original refit
mask, plus the original per-expert losses and full calibration mixture
before interpreting any gain. Retain the same ascending ID tie break and
exact budget search within each prefix in
[`fit_options`](../../../../scripts/salt_expert_cap.py).

Use 16 sequences of 256 tokens per panel. Add calibration offset 6 with
the same stride to form a 32-sequence selection set. Score separately on
offsets 7 and 8 and even rows of `evaluation.pt`. The first two panels
may have influenced the stored P2 model. The last is disjoint by full row
from the previous study. None can enter the extra-plane fit, score
prior or mask search. Check all hashes and reject duplicate rows across
all 176 new and previously used sequences. Report the two training panels
as diagnostics only. These are fixed-routing layer output errors.

## Selection methods

For each expert compare four refit policies. The number denotes routed
selection sequences. `direct16` repeats the previous study. `direct32`
adds another panel. `prior16` and `prior32` each add the same 256
background activations from the original panel. Take positions 8, 24, …
248 in each of the 16 sequences, without using router membership or
evaluation data. Background includes ordinary rows that may also route
to this expert. An overlap is an intentional extra contribution to the
fit. Every policy still evaluates each real routed token only once.

The existing objective weights each squared expert error by the square
of its routing probability. Let `s` be the sum of squared probabilities
and `n = s² / sum(p⁴)` be the effective count. Give every background
row a weight of `sqrt(64 * s / (256 * n))`. Its total contribution to
the normalized objective is therefore `64 / (n + 64)`. At zero routed
mass, use only the background with unit weights for the prior methods.
Direct methods retain the original fallback to weight error when no
rows are routed. The prior strength is fixed in advance. The comparison
does not select it from the check panels.

For each method try 32, 64 and 128 whole-expert equivalents at the
same 6.25%, 12.5% and 25% extra trit and scale bytes per expert.
Include uniform P2 and P3 as controls. Save a digest of every mask,
the two upgraded row counts and the expert error per panel. Evaluate
the complete routed sum including the shared branch and measure relative
squared error, fraction of the P2 to P3 error gap recovered and per-row
wins. Verify the selected computations against explicit dequantized
matrices for experts 0, 1, 6, 166 and 255.

The primary comparison is **prior32 versus direct32 at 12.5% on the
even evaluation rows**. Report the relative reduction in summed squared
mixture error and its paired 95% percentile interval from 10,000
resamples of the 16 sequences with replacement, Python `Random(1226)`.
Require a positive lower bound and lower total error on both calibration
check panels to recommend testing the prior further. All other contrasts
are exploratory. Keep negative results. At this same middle budget
serialize prior32 with the Rust SALT v2 writer, read it back strictly
as D2 and B3 and require the same decoded digest and exact byte counts.
Count serialized bytes separately from indexed resident requirements.
Report logical trit and scale bytes for one routed token and ideal
reuse in groups of eight, separately from actual device memory traffic.

## Run

Use a clean checkout and the [same environment](../expert-cap-20261223/protocol.md#reproduction).
Use the original local BF16 and P2 source directories, the pinned data
and a new JSONL file on the evidence volume. Place the private staging
file under the task's RAM scratch directory and delete it after the
physical checks. Run each job in a build slot with a bounded timeout.

```sh
export CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python3 -B -m unittest scripts.tests.test_salt_shrinkage scripts.tests.test_salt_expert_cap
python3 -B scripts/salt_shrinkage.py --model "$MODEL" --ternary "$QUANT" \
    --data "$DATA" --output "$OUTPUT" --staging "$STAGING"
cargo run --locked --release -p tritium-format --example salt_v2_expert_roundtrip -- "$STAGING"
```

This study leaves checkpoint formats, runtime dispatch, routing,
training, calibration gates and public APIs unchanged. Do not infer
perplexity, task quality or device speed from its output.
