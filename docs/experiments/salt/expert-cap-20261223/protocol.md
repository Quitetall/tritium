# A fixed residual plane budget for every Qwen4 expert

The [matrix allocation study](../../../research/salt-route-budget-2026-12-22.md)
met aggregate limits with a reserve. Some requests still exceeded their
additional payload allowance. Can an unconditional cap on each expert
recover enough of the layer output quality at the same maximum traffic?

## Freeze before measuring

Keep the pinned Qwen4 35B A3B layer zero, BF16 source, Q8 shared path,
G128 scales, original P2 planes and diagonal-calibrated third residual
from the earlier experiment. Use its 16 calibration sequences. Verify
the previous calibration activations, routes, probabilities, all 512
matrix identities, and per-expert P2 and P3 losses. Recheck the full
calibration mixtures with relative tolerance 2e−5 and absolute tolerance
1e−9 for loss summation differences. Calibrate all alternatives before
scoring that expert on the check panels.

Use calibration-file offsets 4 and 5 with stride nine, 16 distinct
sequences per offset and 256 tokens per sequence. Check token hashes
and reject any full-row overlap with the earlier panels. Keep the two
panels separate. They are development checks. The earlier P2 checkpoint
may have used these inputs. No held-out task or model-level claim follows.

## Exact extra payload per expert

Every expert has 512 hidden channels and 2,048 outputs. A gate/up
channel adds one plane on each of its two rows of eight tiles. A down
row costs two tiles. At a budget of N whole-expert equivalents, use
exactly N/256 of the 12,288 tiles on **every** expert. Count payload
including the two FP16 scales per 256 trits. The base has two planes.
The 32, 64 and 128 budgets add 6.25%, 12.5% and 25% to P2, respectively.
Since each expert has the same number of planes in total, the ratio
also holds for any collection of expert calls and for any set of
distinct experts reused over eight tokens. No per-request changes are
allowed. This bound concerns trits and scales read once per expert.
Physical DRAM traffic, bandwidth waste, headers and other layers are
separate questions.

Test both uniform controls and three assignment methods at each cap.

1. **Weight** ranks gate/up channel pairs and down rows by reduction
   in weight squared error. Sort each class once, then check every
   feasible split of the budget using its two prefix sums.
2. **Output** uses route-weighted squared output error on calibration.
   For a single gate/up channel change, project the error onto its P2
   down column and subtract the squared norm of the output change.
   For a down row compare upgraded and original outputs at P2 hidden
   activations. Use the same exact split search on these isolated gains.
3. **Refit** tries five evenly spaced feasible prefix lengths in the
   output ranking, including the two endpoints, plus the output split.
   Recompute hidden activations and down-row gains for each prefix.
   Choose the lowest full routed expert error. This refits the selection
   only. It leaves all plane codes and scales unchanged.

Use lower row IDs to break equal scores. Prefer the smaller gate prefix
on equal objectives. Experts absent from calibration use the weight
ranking. Preserve all outcomes including regressions. Score the
complete nonlinear mixture including the shared branch. Report
relative squared output error, fraction of the P2 to P3 gap recovered,
per-sequence comparisons, trit and scale demand, and physical storage.
Compare refit to output at N=64 as the primary comparison. The remaining
cells are exploratory.

For the 64-budget refit only, stage each expert's two matrices with
one count per tile, then tile-major D2 planes and exact FP16 scales.
The private staging file goes in RAM and is deleted after checking both
codecs. Use the existing Rust serializer, strict reader and physical
ledger to verify those weights separately. This study does not change
model loading, the checkpoint format, runtime dispatch or public APIs.

## Reproduction

Use the environment and paths in the previous study, a fresh output
file on the evidence volume and a fresh private staging path in RAM.
Run in a build slot with CUDA hidden, OMP and MKL threads set to four
and OpenBLAS threads set to one.

```sh
python3 -B -m unittest scripts.tests.test_salt_expert_cap scripts.tests.test_salt_frontier
python3 -B scripts/salt_expert_cap.py --model "$MODEL" --ternary "$QUANT" \
  --data "$DATA" --staging "$STAGING" --output "$OUTPUT"
```
