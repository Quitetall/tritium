# When should a ternary model stop learning?

## Paper V · Start with the crossover

Follow-up to [the equal-work study](adaptive-evidence.md). The original
order effect survived a lower rate, but the best choice between changing
the number of active blocks and changing the step size depends on the
starting rate. Use two figures. Plot the paired difference at each rate
with separate points for each seed. Then show the two-domain tradeoff
after reactivation. Keep exploratory panels separate.

### Design

Freeze the same seed-32 1,161,312-parameter base (2.93711 validation
bits per byte, lower is better). Apply the prior carry8 protocol to 4,056
blocks of 256 projection trits. The original model stays frozen. The
trainable object is an additive half-amplitude ternary correction.
Each run samples eight 64-target windows per update from the final quarter
of WikiText-2 raw train. Use 500 updates, 20 periods of 25, and the same
65,536 fixed validation targets as before. Pair batch streams and mask
priority within each seed. Different active counts consume different
numbers of stochastic rounding draws. Validation has been reused.
There is no independent test-set claim.

Let f be the rounded target block count divided by 4056. The linear
target decreases from 1 to .06. For the alternatives use .53 + .47 cos(πt),
.06 to the power t, or a step at the midpoint, where t runs from 0 to 1.
Freeze by removing the end of a seeded random ordering. An inactive block
keeps its correction and releases its residual. Compare the following
rules period by period at starting rate η.

| Rule | Active share | Rate | Product |
|---|---:|---:|---:|
| Plasticity decay | f | η | ηf |
| Learning-rate decay | 1 | ηf | ηf |
| Mixed | g ≈ √f | ηf/g | ηf |
| Both at full strength | f | ηf | ηf² |

The first three match nominal exposure. This is an accounting control,
not a match for actual transitions, FLOPs or gradient norms. Dense
backpropagation runs in all CPU arms. Applying both at full strength
deliberately tests a smaller exposure. Report the endpoint after all
steps, with no best-checkpoint selection.

### Shape comparison · seeds 81–83

| Schedule, start 1024 | Plasticity BPB | Rate BPB | Mean active with freezing |
|---|---:|---:|---:|
| Linear | 2.78762 | 2.77888 | 53.00% |
| Cosine | 2.79582 | 2.81563 | 53.00% |
| Exponential | 2.79831 | 2.79990 | 34.45% |
| Step | 3.19275 | 3.16531 | 53.00% |

Constant dense rates 1024 and 256 gave 3.09922 and 2.85238. Linear
decay of both at full strength gave 2.79626 at 1024. At 256 linear
freezing gave 2.83959, rate decay 2.84897 and both 2.85823. Step
schedules were unstable. These results motivated the mixed comparison.

### Matched exposure · seeds 88–90

| Starting rate | Freeze | Decay LR | Mixed random | Mixed, FFN retained |
|---:|---:|---:|---:|---:|
| 256 | 2.83926 | 2.84920 | 2.84464 | 2.84808 |
| 512 | 2.80493 | 2.81188 | 2.80653 | 2.80844 |
| 1024 | 2.82390 | 2.78217 | 2.78188 | 2.77890 |

Mixed updates averaged 69.46% active. At 1024 pure freezing had losses
2.78973, 2.88869 and 2.79327. Keep the outlier visible. Mixed FFN
beat dense rate decay on all three high-rate pairs by a small margin.
The low-rate ordering reversed. Do not claim an optimal universal
schedule. Test intermediate rates and replicate with new bases.

### Evidence and projection family

Seeds 81–83, linear freezing at 1024. Rank active blocks by the mean
absolute signed-byte residual immediately before shrinking. This measures
distance from the current correction centre. It does not establish
confidence. Excluded blocks stay frozen. Break equal-score ties by ID.
For the family controls assign blocks by their centre coordinate and
retain the named family longest, random within ties.

| Retained longest | BPB |
|---|---:|
| Random | 2.78762 |
| Large residuals (freeze small first) | 2.89649 |
| Small residuals (freeze large first) | 2.78966 |
| Feed-forward | 2.78355 |
| Attention | 2.95334 |
| Earliest layers | 2.85714 |
| Latest layers | 2.78874 |

With additional full-strength LR decay the two residual arms gave
2.79007 and 2.80790 respectively. FFN retention at constant 256 gave
2.84517, behind random freezing. Evidence magnitude alone is an
unreliable consolidation rule. Report both directions and the interaction
with rate. The 33M pilot below tests whether that conclusion transfers.

### Controlled reactivation · WikiText → Rust → WikiText

Run 150 updates per stage without resetting the adapter. Use the prior
[deduplicated Rust file split](plasticity-frontier.md). The initial
stage shrinks to 243 blocks. Keep these incumbents. At each known
boundary either stay closed, restart dense linear freezing, or expand to
1,014 blocks and retire additions over six periods. Rank additions by
the first new batch's gradient energy or sample uniformly. Reopened
coordinates keep their corrections and receive zero residuals.

| Seeds 81–83 | Prose after Rust | Rust after Rust | Final prose | Final Rust |
|---|---:|---:|---:|---:|
| Closed | 3.39135 | 3.73550 | 2.87108 | 6.09225 |
| Random expansion | 3.55945 | 3.23188 | 2.88529 | 5.42504 |
| Energy expansion | 3.61774 | 3.26486 | 2.90367 | 5.55169 |
| Dense restart | 4.32522 | 3.70210 | 3.08322 | 6.02905 |

**Boundary-free trigger.** Check the current minibatch loss every 25
steps against an exponential average of earlier batch losses with update
coefficient .05. If the ratio exceeds 1.25, the active share is at most
25% and six periods have elapsed since the last opening, expand randomly
to 25% and return to 6% over six periods. The controller receives no
domain label. The initial shrink horizon and cooldown equal the stage
length. Randomize stage lengths before claiming general change detection.

| Seeds 85–87 | Rust after Rust | Final prose | Final Rust |
|---|---:|---:|---:|
| Closed | 3.73237 | 2.86907 | 6.09266 |
| Random at both boundaries | 3.25549 | 2.88663 | 5.40853 |
| Energy at both boundaries | 3.34465 | 2.91079 | 5.80445 |
| Loss trigger | 3.25912 | 2.93684 | 4.49975 |
| Replay first opening, force second | 3.25912 | 2.88489 | 5.41471 |
| Alternate random ordering, one opening | 3.26333 | 2.94155 | 4.53297 |

The trigger fired only at update 150 on all three runs. It detected the
harder transition and missed the return at 300. In the forced replay,
losses through Rust matched exactly for every seed. Opening again
improved final prose by .05195 BPB and worsened final Rust by .91496.
This is a retention versus recovery decision. The alternate ordering
reverses the candidate list before shuffling and is not a complementary
mask. Compare the triggered controller against a single timed expansion
on unknown shifts before attributing the benefit to online detection.

## Paper III · Tuned BF16 LoRA and scale

Use [the earlier geometry](plasticity-frontier.md), rank 8 on all four
projections per layer. Native BF16 factors and AdamW moments, zero weight
decay. On seed 80 reserve the last tenth of the adaptation suffix for
256 evaluation windows, train on the rest for 200 steps, choose the
lowest pilot loss independently per schedule, then restart on the full
adaptation suffix. The held-out pilot loss is distinct from validation.

| LoRA schedule | .001 pilot | .003 pilot | .01 pilot | Selected | Validation 81–83 |
|---|---:|---:|---:|---:|---:|
| Flat | 2.84803 | 2.85172 | 2.95101 | .001 | 2.84567 |
| Linear decay | 2.85439 | 2.84075 | 2.83758 | .01 | 2.81936 |

Both optima were on grid boundaries. At 1024 linear rate decay and
plasticity decay gave 2.77888 and 2.78762. This compares the same data,
base and updates. The EAT-O sweep had more exploratory variants and
different optimizer storage. It cannot demonstrate general superiority
over LoRA or optimal tuning. Extend the grid before a confirmatory run.

### Extended 33,495,808-parameter base

Seven blocks, width 768, twelve heads. STE projection rate 800,
shared AdamW .003, seed 74, four CPU threads. The 500-step checkpoint
matched the [prior pilot](adaptive-evidence.md) byte for byte.

| Step | Validation BPB | Projection trits differing from initialization |
|---:|---:|---:|
| 500 | 3.52517 | 95,807 |
| 1000 | 3.43512 | 213,146 |
| 1500 | 3.13114 | 446,532 |
| 2000 | 2.87869 | 746,013 |

Freeze the endpoint. As in the earlier pilot, record a separate serial
reference (2.878686842982235 versus 2.878686821484404 at four threads)
and require exact serial replay. Run 100 adaptation steps, seed 84, four
periods, initial carry rate 1024. No maturity or convergence claim.

| Adapter | BPB |
|---|---:|
| Freeze small residual first | 2.81046 |
| BF16 LoRA, flat .003 | 2.82517 |
| Random freezing | 2.82596 |
| LR decay | 2.83466 |
| Freeze large residual first | 2.85327 |

The evidence ranking reversed relative to the smaller base. This is
one seed and uses a different horizon and LoRA setting. Replicate at
both horizons on the same model before interpreting it as a scale effect.

## Papers I and II · SALT in the answer subspace

Use the fourth archived item in every fifth sorted MMLU subject, 12
items disjoint from the 12 unlabeled calibration prompts. Capture P2
routes at layers 11 and 23 as in [the prior comparison](joint-allocation.md).
Centre the four output letter weight vectors and normalize each row
to form B. For route-weighted expert output change d and P2 mixture
residual r, sum 2⟨Br,Bd⟩ − ‖Bd‖² over affected rows. Rank once, choose
2 and 62 experts respectively. This is a local output-direction proxy.
It omits subsequent layers and the final mixer. It is not an exact
downstream derivative. Run each allocation through all 40 layers.

| Policy | Correct /12 | Changed letters vs BF16 | Mean answer KL in nats |
|---|---:|---:|---:|
| BF16 | 8 | 0 | ≈0 |
| Uniform P2 | 7 | 5 | 2.53877 |
| Weight error | 7 | 5 | 2.34057 |
| Weighted output | 7 | 5 | 1.87792 |
| Answer projection | 7 | 5 | 2.49722 |
| Random | 7 | 5 | 2.27366 |

Projection replaced one and fourteen weighted selections in layers
11 and 23. It trailed weighted and random on full-vocabulary KL at the
answer position. Report as a small negative pilot. The ordering on
previous panels varied. Do not change the production allocation.

## Paper IV · State release, resident CUDA and performance

**Packed CPU experiment.** Four correction trits per D2 byte. Linear
freezing replaces the residual tensor with its active subset at each
refresh. On seeds 81–83 the final effective tensor hashes, move counts
and BPB matched the byte-per-correction path exactly. The live correction
plus active residual and 64-bit ID tensors fell from 1,330,368 to 323,736
bytes. The packed correction itself remains 259,584 bytes. This is
algorithmic storage. The full random ordering, allocator, temporary
copies, gradients, base and evaluation are excluded. No RSS or device
allocator release follows from these counts.

**Resident experiment.** The monitored RTX 4090 run used the prior
CUDA Oxide SM89 sparse kernel and PyTorch device forward, backward,
gathers, packing reads and draws. Three ten-step intervals activated
4,056, 2,150 and 243 blocks. Upload sorted masks and subset mappings
before the loop. Shrink evidence by gathering survivors on device.
Each step checks the entire packed result and signed residual against
a tensor reference computed on GPU, accumulating a device error flag.
Only after the loop read status, losses and final digests. All 30
steps passed. Peak PyTorch allocation was 116,173,312 bytes including
checking. This is a research path with host launches. No production
integration, end-to-end Rust graph, convergence or speed claim.

All 140 scheduled samples had foreign clients. Zero qualified for
benchmarks. Monitoring ended. Qwen4 150 tok/s and BitNet 800 tok/s
remain open under the [existing admission gate](frontier-systems.md).

## Experiment ledger · 2026-12-29 UTC

A is `/mnt/data/artifacts/Tritium/keep/consolidation-1230`. The suffix
is a directory identifier. Runs started on 8636a5e7 with changes in
566a36e4 and 5ee4e0c0. See each NAME.sh, NAME.log and NAME.exit for
arguments, launch revision, available working hashes and status. Read
plan.md and plan-*.md for the order of exploratory follow-ups. The
writing kit includes crossover, reopen and packing in SVG, PNG and PDF,
runs.csv, panels.csv, periods.csv, the study rows and quality2.jsonl.
The extended checkpoints are in checkpoints.zip. Keep local data private.

| Launchers | Rows | Purpose |
|---|---:|---|
| mask, lr, select | 54 | Shape, packing, residual and family controls |
| domain | 12 | Known switches |
| lora, lora2 | 6 + 6 | Train-only pilots and validation |
| rates | 18 | Lower rate and dual decay |
| trigger, timed | 12 + 6 | Unannounced switches and replay |
| mix88–90 | 36 | Matched exposure at three rates |
| scale | 5 | Extended 33M base |
| Total | 155 | Includes six pilots, excludes pretraining, SALT and GPU checks |

Commands from the checkout root. W is the cached WikiText-2 raw Arrow
directory, B is the prior base32.pt, and NEW is an empty output directory.
The experiment launch scripts specify the exact paths and environment.

```sh
python scripts/consolidation.py "$W" "$B" 81 mask --shape linear
python scripts/consolidation.py "$W" "$B" 81 lr --shape linear
python scripts/consolidation.py "$W" "$B" 88 mixffn --rate 512
python scripts/consolidation.py "$W" "$B" 85 trigger --domain "$DOMAIN" --steps 150
python scripts/adaptive_bases.py "$W" "$NEW/mature.pt" --large --extended --projection-rate 800
python scripts/adaptive_replay.py "$W" "$NEW/mature.pt" > "$NEW/serial.json"
python scripts/consolidation.py "$W" "$NEW/mature.pt" 84 low --steps 100 --serial "$NEW/serial.json"
python scripts/consolidation_results.py "$A"
PYTHONPATH=scripts A="$A" python "$A/figures.py"
```

Rebuild DOMAIN with frontier_campaign.rust_data and verify the manifest.
Use quality2.sh for the projected panel and gpu2.sh with guard2.py only
under the monitored correctness admission protocol. The first CUDA
attempt used the default width 96 with a width-208 checkpoint and failed
before training. The retry selected the correct geometry. The first LoRA
validation wrapper passed an empty argument after six successful pilots.
lora2 used explicit branches. The initial quality launcher reached layer
zero and then tried deleting a variable used only in integer controls.
The corrected replay restarted from layer zero. Preserve the failed logs.
Focused regression run tests2 passed 106 tests and five subtests.
