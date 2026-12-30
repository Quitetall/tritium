# Factor initialization and autonomous memory valuation

Follow-up to [direct ternary factors](autonomous-rank.md). Use the
failed replication as the main result for Paper III. Paper V has a
stronger positive result for historical memory valuation. Paper IV
covers fused CUDA Rust arithmetic and the boundary between scheduling
and benchmark admission. These are exploratory local CPU training
experiments and guarded GPU correctness tests.

## III · Can both factors learn on the first update?

As before, the correction is 0.5 BA / √(dr), rank 24. The original
initialization sets B to zero and A to random trits. Therefore the first
gradient of A is zero. In the paired arm each adjacent pair of columns
in B is b, −b and each corresponding pair of rows in A is a, a.
Every pair contributes exactly zero. For output gradient G the
factor gradients are proportional to GAᵀ and BᵀG. Both now have a
path on the first backward pass. The harness required zero initial
correction. The observed first gradient support changed from 100%/0%
to 100%/100% in the main comparison. Pairs begin redundant and can
subsequently separate.

**Normalization.** Compute the RMS of each factor gradient in each
projection. Set the target to the square root of the arithmetic mean
of their squared RMS values. Multiply each gradient by target divided
by its own RMS, with a numerical floor and multiplier clipped to
[0.25, 4]. Accumulate the result with the existing carry8 update.
This rescales evidence increments. It does not resurrect zero gradients.

**Scaling.** For each rank component estimate occupancy from the product
of mean squared trits in its column and row. Divide 2/3 by the square
root of that product floored at 1/3. Clip the resulting gain to [0.5, 2].
Recompute without gradient tracking. No per-weight floating master is
introduced. Paired columns have identical initial gain.

### Figure 1 · Fixed rate 128

Use initialization.svg. Compare final bits per byte (BPB, lower is better)
averaged equally over WikiText, Rust and Python. Reuse the previous
anonymous three-slot LRU router. Match all sampled batch bytes and
check the decision trace across methods. The reference is BF16 LoRA
rank 4 at .003. The small base uses 80 updates/stage. Short and long
33.5M runs use 24 and 100. Dashes indicate unmeasured arms.

| Method | Small 133–135 | Small 142–144 | 33M short 136–138 | 33M long 136–138 |
|---|---:|---:|---:|---:|
| Original | 3.32800 | 3.31403 | 3.88719 | 3.56960 |
| Paired only | 3.33643 | — | 3.90776 | — |
| Normalize only | 3.32914 | — | 3.93046 | — |
| Both | 3.28168 | 3.34098 | 3.89499 | 3.55081 |
| Both plus adaptive gain | 3.29691 | 3.31906 | 3.88963 | — |
| BF16 reference | 3.27652 | 3.25546 | 3.93169 | 3.33502 |

Both interventions together improved all three initial pairs by .04632
BPB on average. They lost all three repeat pairs by .02695 on average.
On the longer 33M panel the paired differences were −.05683, +.04804
and −.04758. BF16 won all three. On the short panel its weak mean is
driven by seed 138 at 4.67914. Preserve all seed points and avoid a
blanket ranking. Small and large have one pretrained base each.

At 64, the original, paired, normalized, both and both with gain scored
3.38596, 3.37794, 3.40012, 3.36713 and 3.36836 on 133–135. Normalization
and scaling without pairing gave 3.33694 at 64 but 3.87092 at 128.
The pilot on training tails selected 128 for original, normalized, both
and both with gain, and 64 for paired alone and normalized with gain
without pairing. The complete grid was 16/64/128 on seed 132, 30 updates
per stage and 64 evaluation windows per domain. Keep pilot selection
separate from fixed-rate controls added to isolate individual effects.

### Figure 2 · Which corrections have appreciable magnitude?

Use magnitude.svg. At 33M short, the original method had 5.87% nonzero
entries, pairing plus normalization 7.67%, and adding adaptive gain
63.91%. For the last method only 9.65% exceeded or equaled 0.0001
in absolute value and 7.68% reached 0.001. BF16 reached 49.44% at
0.001. Adaptive gain can break exact cancellation without producing
a useful large correction. Nonzero count alone overstates the change.

On longer runs, support increased from 13.40% to 16.67% with both
interventions. At the same time, BPB improved only .01879. The result
supports measuring useful magnitudes, direction and validation loss
together. It does not establish a causal effect of coverage. Some
early runs predate magnitude logging and have only exact support.

## V · What does a memory contribute when it is useful?

When a slot is active, periodically evaluate the same training batch
with that slot, the other occupied slot and the frozen base. Estimate
its contribution as the positive part of the best alternative loss
minus active loss, in nats. Every eight steps update its exponential
mean with coefficient .2. On a full-bank miss evict the smallest
historical value divided by 1 + age/500, breaking ties by age.
This estimates past counterfactual benefit on recently seen batches.
It is selection-biased because inactive slots are sampled as alternatives.
The controller retains scalars and histogram counts, no replay text.

**Six-domain stress.** Two slots, 12 unlabeled stages and 1,116 updates.
Independently shuffle two permutations of six domains, avoiding a
repeated neighbor at the join. Shuffle durations 60 to 126 in steps
of six. The first four domains follow the prior work. Add disjoint
local roff manual pages (man1/man5) and headers (GLM/fmt). The latter
two splits represent changes in tool family and source library as well
as text format. The router compares the latest four batches with the
previous 24. A total variation distance above .16 triggers a change.
The closest slot is reused below or at .115. On a miss, allocate a free
slot before running an eviction policy. No controller sees stage IDs.

### Figure 3 · Six domains competing for two slots

Use memory.svg. These are seeds 139–141 on the 1.16M model. The main
fixed-gain pilot choice was original rank 24 at 128. Each run ends with
a mean BPB across six equally weighted held-out domains. The primary
read uses a centroid from eight unscored windows. The alternative read
chooses the best occupied slot or frozen base using those eight windows
and scores the following 256 windows. That additional selection costs
forward passes. It does not use the scored targets.

| Write policy | Ternary | BF16 | Ternary alternative read | BF16 alternative read |
|---|---:|---:|---:|---:|
| LRU | 4.28473 | 4.24895 | 4.04715 | 3.99992 |
| Current-loss admission | 4.12147 | 4.77341 | 4.11257 | 4.65894 |
| Historical value | 4.08424 | 4.08545 | 3.81200 | 3.81230 |
| Three-vote guard | 4.26349 | 4.05068 | 4.05213 | 3.90156 |

Historical valuation beat ternary LRU on all three pairs, by .20049
BPB on average. The close comparison against BF16 under historical
valuation does not demonstrate equivalence. There were 29 hits within
ten updates of 33 boundaries and one extra event. Historical valuation
cost 420 probes across three seeds, each computing both slots and the
base. Report computation alongside the reduction in loss.

**Contamination controls.** Immediate admission reuses a slot if it
beats the frozen base by at least .1 nats on the incoming batch and
otherwise evicts the worst predictor. Delayed admission requires three
consecutive votes for the same slot with that margin. The first two
updates are withheld. If every slot is worse than or equal to the base
on all three and the lowest historical victim has raw value below .05,
reset that slot. Otherwise bypass writes until another detected shift.
End-of-run scoring still uses the stored bank. The bypass is a training
decision. It does not erase or disable the bank at evaluation.

Ternary guard skipped 1,242 of 3,348 updates, BF16 skipped 1,031.
On the same streams, paired-normalized ternary LRU, guard and effective
merge scored 4.29050, 4.23259 and 4.34959. The more permissive retry
policy below was added after observing the cost of prolonged bypass.

| Fresh orders 142–144 | Mean BPB | Alternative read | Skipped updates |
|---|---:|---:|---:|
| Paired-normalized LRU | 4.47125 | 4.14264 | 0 |
| Historical | 4.12809 | 3.94668 | 0 |
| Guard | 3.99532 | 3.86565 | 784 |
| Retry with historical eviction | 4.11174 | 3.88110 | 46 |
| BF16 historical | 4.12584 | 3.93330 | 0 |

The retry policy falls back to historical eviction after an inconclusive
vote. It scored 3.86125, 3.77944 and 4.69454. Keep the last-seed failure.
Historical scoring tied LRU once and improved twice. The detector found
27 of 33 switches with one extra event. The paired initialization changed
between panels. Do not pool means or count these as six same-method pairs.

### Effective correction merging

Under the same centroid trigger and fallback as the previous merge
policy, form a target matrix from the visit-weighted sum of the two
products. For each projection start with the best of the two source
factorizations and the rounded average. Run three alternating coordinate
sweeps, projecting each row or column update to the nearest trit.
This minimizes local squared reconstruction error at fixed rank. No
persistent dense matrix is added. Dense temporary work is still needed.

On the 14 merges in the original-factor panel, summed unscaled squared
error fell from 2,590,052 to 2,067,488 against the rounded-factor
candidate for each current pair. End-to-end BPB improved from 4.73947
for factor averaging to 4.41680. LRU still scored 4.28473 and historical
eviction 4.08424. Local reconstruction improvement did not justify
automatic merging under this policy.

## IV · Fused projections and admission

The isolated CUDA Oxide research path computes Wx + g B(Ax) directly
from two packed factor slots and FP32 frozen weights. One block owns
one vector. Ax stays in shared memory. No dense adapter correction is
constructed by the forward kernel. The native backward path computes
hidden activations and credits, factor gradients and input gradients
in three launches. A separate dense implementation is a verification
oracle. The remaining transformer, launch coordination, loss and
reference tensors still use PyTorch. This is not production dispatch.

The device admission kernel consumes per-slot and frozen-base losses,
maintains a two-slot value, and selects a slot or frozen fallback.
Checks cover immediate choice, frozen fallback, unanimous and split
votes. The device guard uses raw history for its victim, without the
CPU age discount. The training smoke supplies synthetic losses to
exercise both physical slots. It does not connect the complete six-domain
controller to GPU training. There is no claim of GPU quality or speed.

| Guarded SM89 check | Result |
|---|---|
| Packed projections, two widths, four shapes, ranks 4/24, both slots and bypass | 48 passed, maximum absolute error 7.63e−6 |
| Device decisions | 14 passed |
| Training through the frozen small model | 8 updates, 20,480 packed bytes differed from initialization |
| Maximum logit / factor gradient error | 4.77e−6 / 1.86e−8 |
| Packed carry and residuals | Exact at every update |

SM75, SM80 and SM89 compiled and assembled with zero spills. Only
SM89 ran physically. Checks used absolute and relative tolerances
2e−5 for projections and absolute bounds 1e−3 / 1e−5 for logits and
factor gradients. Use native.json and nativeproj.json for the final
five-kernel image. The first projection script incorrectly required
individual projections to contain a multiple of 256 trits. It failed
before the numerical comparison. Padding the packing scratch and slicing
the exact byte extent fixed it. gpu2 and training cover the earlier
forward-only image with analytical tensor backward.

CPU diagnostics on 33M at 100 steps/stage gave median training targets/s
of 233 original, 269 paired-normalized and 349 BF16. Process peak RSS
medians were 1,521, 1,554 and 1,467 MiB. Shared host, one CPU thread
per run, includes routing and stream hashing. These are not quiet
inference benchmarks. The 3 MiB and 360 KiB ceilings cover persistent
adapter tensors and the bounded router directory as defined in
[the earlier guide](autonomous-rank.md). Temporary tensors, Python
objects, logs, dense gradients and allocator overhead are outside them.

## BLUT and the 4090

BLUT 0.4.0-alpha.1+8930a57d1fb5 scheduled the CPU panels, tests and CUDA
compilation as local batch commands requesting one CPU and 4 GiB each.
The first three launches failed before training because the nested
workstation slot wrappers needed the user-session bus environment.
Explicitly supplying XDG_RUNTIME_DIR and DBUS_SESSION_BUS_ADDRESS
resolved the failure. The queue recorded 25 completed jobs and three
failed launches. Local job IDs and states are in verified/blut.csv.
One job can contain multiple runs. Raw JSON remains the per-run ledger.
The generic command queue does not automatically parse Tritium metrics.
The local resource wrappers can wait after BLUT admits a job. BLUT's
running count therefore includes time waiting for those slots.

All 94 probes had foreign GPU clients. Free VRAM peaked at 21,514 MiB,
below Qwen4 serial 22,000 and adaptive 22,450. The Qwen4 guard also
counts all active services matching *blut* and *lamquant*, including
blut-web.service and gh-runner@lamquant.service on all 94 samples.
A BLUT-launched command can match its own guard. BitNet ignores that
service list but still requires no foreign compute contexts. No new
150/800 timing qualified. Monitoring ended. No workloads were evicted.
The guarded small correctness probes ran separately from BLUT.

Before scheduling production timing through BLUT, distinguish an
idle control service from an actual competing workload and identify
the benchmark's own unit. Requalify any changed admission policy
separately. The existing gate was unchanged.

## Reproduction ledger · 2026-12-30 UTC

Start from 0d848e72. Study revisions 7aa95484, fe851c13 and 18f2a789.
Some launches used working changes before commit. NAME.sh, NAME.cmd,
NAME.log and NAME.exit give wrapper, command, launch hashes and status.
Local A is `/mnt/data/artifacts/Tritium/keep/evidence-value-1230`.
Use plan.md, plan-fixed.md, plan-memory.md, plan-follow.md and
plan-retry.md to distinguish planned and exploratory panels. The first
nine LRU pilots predate the probe-count field. The verifier assigns
zero only for these pilot records. LRU performs no counterfactual probes.

| Launch group | Runs | Scope |
|---|---:|---|
| pilot1–3 | 18 | Train-only rates |
| small133–135, factorial | 39 | Two initialization × normalization grids and gains |
| large136–138, pairlarge | 24 | Short 33M and rate-matched pairing |
| repeat within factorial | 12 | New small-model seeds |
| long136–138 | 9 | 33M, 100 steps/stage |
| memory139–141, historypair | 39 | Historical eviction, merge and guard |
| retry142–144 | 15 | New six-domain orders |
| Total | 156 | Includes pilots and controls |

The consolidated index contains 1,373 records with distinct endpoints.
Use verified/outcomes.csv, means.csv, events.csv and panels.json for
paired figures. Each record retains seed, checkpoint hash, stream hash,
rates, decisions and losses. As in the prior study, use byte prediction,
not claims about code execution or language understanding. Model inputs
are local only. Two new source manifests are retained without source
bytes. The original WikiText validation targets were reused.

Use the prior adapter environment, W for the pinned WikiText Arrow folder,
B for base32.pt, L for mature.pt and NEW for a fresh local directory.
Prepare the original four domains with rank_data.py and the other two
with value_data.py. Verify the six file manifests in A before replay.
Reproduce the 18 seed-132 pilot records using pilot1.cmd through pilot3.cmd
with the new output directory. The launcher accepts one combined seed
panel and keeps the original workstation resource wrapper inside BLUT.
The --preview command prints the plan without queueing a job.

```sh
python scripts/value_blut.py "$W" "$B" "$NEW" small 133 --preview
python scripts/value_blut.py "$W" "$B" "$NEW" memory 139
python scripts/value_campaign.py "$W" "$L" "$NEW" large 136
python scripts/value_study.py "$W" "$B" "$NEW/data" 142 extended both 128 --slots 2 --policy retry
python scripts/value_results.py "$A" "$NEW/verified"
```

Rebuilding the master index requires the earlier evidence folders beside
A. Keep the same rate and horizon for the next replication. The strongest
next test is historical eviction versus LRU with equal probe compute,
more unrelated corpora, unseen orderings and a second pretrained base.
