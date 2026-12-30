# Direct ternary factors and autonomous memory

Follow-up to [the fixed-budget study](ternary-memory.md). The central
question for Paper III is whether full-matrix reach closes the gap to
BF16 LoRA. For Paper V, ask when an autonomous bank should refuse a
write. Paper IV covers cost, cold recall and native device checks.
This is exploratory work on reused development data. The optimizer and
router are research implementations, outside production dispatch.

## III · Train both low-rank factors directly

For each fused QKV, attention output, expansion and contraction matrix,
add a correction BA × 0.5 / √(dr) to the frozen effective weights.
Here d is model width and r is rank. Initialize B to zero and A to
seeded random trits. All ternary slots start in the same basis. Decode
two-bit trits for the forward pass, differentiate the product in FP32
and apply stochastic carry8 directly to each factor. Persist the
repacked factors and one signed residual byte per active factor value.
There is no continuous optimizer master for the factors. The factors
are ternary, but their product need not be ternary. The frozen base was
pretrained with STE. BF16 LoRA uses zero and Kaiming factors, unit
multiplier, BF16 AdamW moments and zero weight decay. Every switch
resets active evidence or moments, including a reuse decision.

A sparse correction adds half-amplitude trits scaled by 1/√d on random
256-position blocks. The mixed control adds both terms before computing
loss. Include the rank and actual storage in every comparison. There are
12 × d × depth × r factor values F. For S slots, logical routing overhead
H is 512 + 28 × 256 × 2 + 1024S bytes. With K sparse blocks, packed
ternary state uses H + F(1 + S/4) + K(260 + 64S). BF16 uses
H + 2F(S + 2) + 32 × depth. The common base, dense effective weights,
gradients, transient tensors, framework and diagnostic logs are excluded.
This is persistent adaptation storage, not process RSS.

### Figure 1 · Three-slot automatic routing

Use rank.svg. Lower final bits per byte (BPB) is better. Average the
three held-out domain losses equally per run, then average seeds.
All methods within a panel receive the same batch bytes and the same
histogram-based LRU router. No adaptation boundary signal is provided.
The small model has a 360 KiB ceiling and the larger model 3 MiB.

| Adapter | Small, 80 steps/stage | 33.5M, 24 | 33.5M, 100 | Large bytes |
|---|---:|---:|---:|---:|
| BF16 rank 4 | 3.21925 | 3.57933 | 3.31297 | 2,598,624 |
| EAT-O rank 4 | 3.51812 | 3.93474 | — | 469,504 |
| EAT-O rank 24 | 3.43720 | 3.83080 | 3.54640 | 2,727,424 |
| Sparse EAT-O | 3.31730 | 3.88045 | 3.56201 | 3,145,308 |
| Mixed rank 4 | 3.67800 | 3.89061 | — | 3,145,344 |
| Mixed rank 12 | 3.46135 | 3.89293 | 3.55605 | 3,145,416 |

The 100-step mixed row uses separate rates. Dashes were unmeasured.
Small bytes in table order were 317,536, 70,336, 332,416, 368,220,
368,204 and 368,624. The larger rank-24 bank was about 5% larger than
BF16 rank 4 and supported six times its rank. It improved over sparse
by .01561 BPB at 100 steps, winning two pairs and losing one. BF16
won every pair against rank 24. Do not infer superiority from rank
or the small difference between the two ternary methods.

With true stage IDs and known boundaries, small rank 24 reached 3.24974
versus 3.25278 BF16 and 3.17342 sparse. Large short runs gave 3.93909,
3.53836 and 4.13718 respectively. Labeled rank 4 scored 3.43160 and
4.25506. Labeled mixed rank 12 scored 3.34764 and 4.19077. The labeled
control also changes the timing of evidence resets. It is not an upper
bound on final quality.

### Figure 2 · Potential versus realized coverage

Pair a common random mask across all methods. Use 700 blocks at width
208 and 5,700 at width 768. The sparse arm allocates exactly that many.
Factor arms zero all other entries in their effective correction before
loss and backpropagation. The 32-bit ID array is charged to the budget.
Both models use their short protocols. Report nonzero entries averaged
over the final routed corrections and paired seeds. Matching the allowed
coordinates does not force the learned products to occupy all of them.

| Adapter | Small BPB | Small nonzero | Large BPB | Large nonzero | Large bytes |
|---|---:|---:|---:|---:|---:|
| BF16 rank 4 | 3.30762 | 17.26% | 3.71278 | 4.42% | 2,621,424 |
| Ternary rank 4 | 3.56948 | 7.30% | 5.68991 | 0.11% | 492,304 |
| Ternary rank 24 | 3.48133 | 10.55% | 5.24217 | 0.59% | 2,750,224 |
| Sparse | 3.32041 | 7.04% | 3.91903 | 0.21% | 2,594,320 |

Reach.svg shows the large panel. Unrestricted rank 24 changed 5.19%
at 24 steps per stage and 13.07% at 100. Sparse changed .21% and .47%.
These are final nonzero fractions, not cumulative trit moves. The
coverage follow-up transferred rates from unrestricted pilots. Masking
can change gradient scale. Test active-row initialization and normalized
factor updates on new data before attributing the gap to precision alone.

### Tuning and sensitivity

Seed 116, 30 updates per stage, first 90% of each adaptation stream for
training, last tenth for pilot evaluation. Original carry rates were
64/256/1024. Add 4/16/32/128 for factors and mixed, 2048 for sparse.
BF16 grid .0003/.001/.003/.01/.03. Choose lowest pilot final mean per
representation before running the main panels. These are different
tuning budgets. Transfer selected rates to the larger base. The initial
rank-4 pilot at 1024 degraded to 8.36954 BPB. Preserve that failure.

| Method | Selected rate | Pilot BPB |
|---|---:|---:|
| Rank 4 | 32 | 3.51469 |
| Rank 24 | 128 | 3.29810 |
| Mixed 4 | 64 | 3.41612 |
| Mixed 12 | 64 | 3.41598 |
| Sparse | 1024 | 3.20610 |
| BF16 | .003 | 3.23364 |

On new seeds 123–125 the standard rank-24 result was 3.35836.
Halving gain and quadrupling rate gave 3.96475. Doubling gain and
quartering rate gave 3.40741. Using a separate sparse rate of 1024
with factor rates 32 and 64 gave 3.28749 and 3.33087 for mixed ranks
4 and 12. BF16 scored 3.24031 and sparse 3.26511. Different seeds
prevent isolating the effect of split rates against the first panel.

## V · Autonomous memory without stage labels

The training harness selects which text to draw. The automatic router
receives a minibatch without its domain or stage. Count the 512 target
bytes per batch. Compare the four most recent histograms with the
preceding 24 by total variation. Above .16, clear the history and
select the closest centroid. Beyond .115 allocate an unused slot or
apply the full-bank policy. Refine the centroid after eight batches.
Evaluation routes from eight unscored windows before scoring the next
windows. The controller is a heuristic, not a trained gate.

On the three-domain panel, a detection within the first ten updates
after a switch counted as a hit. There were 6/12 hits at small scale
and 7/12 on each large horizon. The code domains can share a slot.
At 24 steps the 28-batch warmup exceeds one stage. Missed switches
and transfer between related languages both affect this comparison.

### Figure 3 · More domains than slots

Train on WikiText, Rust, Python, technical Markdown, Rust, Markdown,
WikiText, Python and WikiText. Shuffle stage lengths 45, 57, 69, 81,
93, 105, 117, 129, 141 by seed. Each run uses 837 batches and four
held-out domains. Compare two slots at width 208. LRU evicts the
least recently selected slot. Utility evicts the smallest visit count
divided by one plus its age in hundreds of updates. Merge combines
the nearest pair below .22 centroid distance, weighted by visits,
then frees one slot. Otherwise it uses utility. Average corresponding
factor entries or sparse trits, rounding ternary values to nearest.
Averaging factors is not equivalent to averaging their products.
BF16 slots also have independent initial bases.

| Seeds 117–119 | LRU | Utility | Merge |
|---|---:|---:|---:|
| BF16 rank 4 | 3.85428 | 3.85428 | 4.63568 |
| Ternary rank 4 | 4.04762 | 4.04762 | 4.50330 |
| Sparse | 3.82071 | 3.82071 | 3.97197 |

The detector hit 18/24 transitions. Each LRU and utility arm made 14
evictions across seeds. Merge made 12 evictions and two merges. Utility
failed to separate from LRU. No quality benefit from this merge rule.

**Predictive admission.** On a full-bank miss, evaluate each slot and
the frozen base on the current training batch. Reuse the best slot if
it improves on the base by at least .10 cross-entropy nats. Otherwise
evict the worst predictor. This incurs S + 1 extra forwards per miss.
The comparison shares the decision rule across methods. The selected
slot depends on the adapter's predictions.

| Seeds 126–128 | LRU | Merge | Predictive | Predictive, 3 slots |
|---|---:|---:|---:|---:|
| BF16 rank 4 | 3.78170 | 4.14548 | 4.37276 | 3.66719 |
| Ternary rank 24 | 3.90014 | 4.02862 | 4.39040 | 3.65641 |
| Sparse | 3.80311 | 3.89720 | 3.59304 | — |

There were 19/24 hits and one extra event. Two-slot admission cut
evictions from twelve to one per method. Sparse improved in all three
pairs. Both low-rank methods improved on seeds 126 and 127 but failed
on 128. Show the individual dots in eviction.svg. The three-slot gap
is small and does not establish equivalence. The extra slot costs more.

**Failure diagnosis.** At update 759 on seed 128, no slot cleared the
gain threshold on prose. The worst current predictor was the code slot.
Replacing it destroyed both low-rank code capabilities. Rank-24 final
Rust/Python BPB rose to 8.04161/8.60032. Its mean was 6.03982. A
post hoc safeguard declined that write and skipped 78 training updates
until the next detection or end. It retained both slots and lowered the
mean to 3.80105. Choosing a slot or the frozen base by loss on the eight
unscored evaluation windows gave 3.95330 without the safeguard and
3.76293 with it. This read policy has additional inference cost.

Across 126–128 protection gave 3.57295 BF16, 3.64414 rank 24 and
3.61442 sparse. On fresh schedules 129–131 the detector hit 17/24
transitions. No bypass occurred. Both policies scored 3.52128, 3.63669
and 3.55342 respectively. The safeguard has one diagnosed success,
no fresh activation and no independently established benefit.

## IV · Resident routing, persistent images and cost

**CUDA Oxide.** The isolated Rust kernels memory_route, memory_prepare
and memory_step implement two-slot byte routing, slot initialization,
weighted merging, utility eviction and carry8 updates to packed factors.
One CUDA stream orders all three launches. The reference trace never
selects the kernel's slot. A separate tensor calculation checks packed
values and residuals at every step. Device code chooses the active
slot. PyTorch provides the transformer, factor product, gradients,
uniform draws and tensor reference. Host code launches the operations.
This covers the merge policy, not predictive admission or protected
fallback. The one-thread router is a correctness implementation.

Build and assembly passed SM75/80/89 with zero spills. SM89 register
counts were 64, 20 and 21. On the monitored RTX 4090 the synthetic
four-distribution test passed 144 updates. It allocated at 39, merged
at 72 and evicted at 108. Peak framework allocation was 50,735,104
bytes including checking. The device check exercised equal-visit merge.
No physical SM75/80 result or production admission follows.

**Persistence.** TRA1 is a local research image for packed CPU banks.
Its 512-byte header holds model and integrity digests, geometry, rate,
clock, counters and active slot. The payload contains the histogram
ring, centroids, sparse IDs, trits and reusable signed residuals.
Three seeds each at rank 24, mixed rank 12 and sparse matched original
scores and transition counts on rerun. All nine images decoded and
re-encoded byte-identically and reproduced final routing and BPB in
a separate process. A test also checks one further update with identical
externally supplied random draws. Sampler and random generator state
are external. This is not an exact full-training restart image.

**CPU diagnostics.** Measure the full training loop with one CPU thread
per process, including routing and hashing the paired stream, excluding
setup and evaluation. For inference alternate order for 18 passes,
discard the first three and take the median per batch of eight 64-token
inputs. Base has no adapter, cached uses precomputed dense FP32 effective
matrices and live reconstructs each correction on every batch. The latter
two include context selection. Report the median across seeds 120–122.
These are shared-host diagnostics, not decoder benchmarks.

| 33M, 100 steps/stage | Train targets/s | Base ms | Cached ms | Live ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| BF16 rank 4 | 292 | 372 | 386 | 649 | 1967 |
| Ternary rank 24 | 231 | 325 | 318 | 520 | 1623 |
| Sparse | 287 | 393 | 446 | 785 | 1976 |
| Mixed rank 12 | 183 | 608 | 613 | 1034 | 1519 |

The cached path adds 264,241,152 or 396,361,728 bytes for two or three
matrices, well beyond the persistent adapter budget. Peak RSS includes
the benchmark. The changing base times show host contention. Do not
interpret small timing differences as wins. Future work should fuse
the two factor projections into the inference path before comparing
against a packed deployment engine.

All 125 admission samples saw other compute clients. None qualified
for quiet timing. Qwen4 150 tok/s and BitNet 800 tok/s remain open.
Monitoring ended. The checked synthetic CUDA run does not qualify either.

## Reproduction ledger · 2026-12-30 UTC

Base 35a12934. Initial experiment code 3e16650b, follow-ups d0432d09
and 7060dcd2. Launchers recorded earlier HEADs when changes were in
progress. Consult each NAME.sh, NAME.log and NAME.exit for the invocation,
available source hashes and result. The queued device build was moved
to an available slot before compilation. Use oxide.sh and oxide.log
for completed builds. The first nine pilots predate the restrict field
and the verifier treats only missing pilot flags as unrestricted.

Local A is `/mnt/data/artifacts/Tritium/keep/autonomous-rank-1230`.
Read plan.md, plan-controls.md, plan-admit.md, plan-protect.md and
plan-reach.md for the sequence of decisions. Per-seed results, aggregate
tables and routing events are in verified/results.csv, means.csv and
decisions.csv. The 1,217-row index includes 952 earlier records. Its
different endpoints are separate studies. The kit retains each source
JSON. No training text is shipped.

| Panel | Rows | Purpose |
|---|---:|---|
| pilot | 37 | Train-only rates |
| small, large | 36 | Shared automatic router |
| labels, biglabels | 30 | Supplied domain and stage controls |
| coverage, bigcoverage, reach, bigreach | 24 | Matched positions |
| stress | 27 | Four domains and utility or merge |
| confirm | 21 | Gain, rate and timing diagnostics |
| long | 12 | Extended 33M adaptation |
| admit, three | 33 | Predictive reuse and capacity |
| protect | 36 | Failure diagnosis and fresh schedules |
| archive | 9 | Repeated trajectories with saved images |
| Total | 265 | Includes pilots, sensitivity and replay controls |

The three-domain sequence is WikiText, Rust, Python, Rust, WikiText.
Exchange the code languages on even seeds. Use 117–119 on the frozen
seed-32 1.16M base and 120–122 on the seed-74 33.5M base from the
[fixed-budget study](ternary-memory.md). The short panels have
80 and 24 updates per stage respectively. Long has 100. Use 512
sampled targets per training update, 256 scored windows per domain
for small validation and 64 for large and pilot. Window length is
64 targets. Technical Markdown uses docs/adr for training and
docs/plans for scoring, deduplicated by file hash. Byte prediction
does not establish programming ability. All code and Markdown come
from the same repository. Only one base per size was used here.

The earlier data manifest remains pinned. Recreate the source split
from the base tree and verify data/*/sources.json. The analysis scripts
are in scripts/rank_*.py. W is the pinned WikiText Arrow folder, B is
base32.pt and L is mature.pt. Use fresh output paths for training, and
the saved pilot grid to replay a panel. Index rebuilding also requires
the earlier archived runs. The isolated GPU check requires the checked
PTX digest and the monitored admission wrapper in guard.py.

```sh
python scripts/rank_data.py "$NEW/data"
python scripts/rank_study.py "$W" "$B" "$NEW/data" 116 pilot rank 128 --rank 24
python scripts/rank_campaign.py "$W" "$B" "$NEW" small 117
python scripts/rank_campaign.py "$W" "$L" "$NEW" large 120
python scripts/rank_study.py "$W" "$B" "$NEW/data" 128 stress rank 128 --rank 24 --slots 2 --policy protect --read
python scripts/rank_recall.py "$W" "$B" "$A"
python scripts/rank_results.py "$A" "$NEW/verified"
```

Prioritize a matched rerun of split and single rates on identical
seeds, and a write decision tested against unseen domain orders. Require
a benefit on multiple independent bases before recommending deployment.
