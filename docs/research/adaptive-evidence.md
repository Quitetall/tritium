# Adaptive plasticity · Results and writing guide

Follow-up to [the frozen-base study](plasticity-frontier.md). Start Paper V
with the equal-work intervention. Use the lower-rate replication in the
main figure. Put the rank-8 comparisons in Paper III. The final sections
cover the downstream SALT experiment and device boundary for Papers I,
II and IV. These are exploratory local measurements on reused validation
data. The study did not train a meta-optimizer.

## V · Which blocks should learn, and for how long?

**Main result.** At fixed total block updates on one pretrained base,
shrinking the active set beat both a nearly constant budget and the
reversed schedule on every paired seed at both rates. Several rules for
choosing membership instead lost to a stable random ordering. A schedule
can be useful even when its proposed importance score fails.

Use validation bits per byte (BPB, lower is better). Start from 2.937110.
Freeze all original tensors. For width d, apply (base trit + 0.5 ×
correction trit) / √d to each projection. Use stochastic carry8 with
signed byte evidence. Each refresh preserves corrections, transfers
residuals for overlapping blocks and clears evicted residuals. A frozen
block can still contain a learned correction. Active fraction, union of
touched positions and actual trit moves measure different things.

### Figure 1 · Separate order from total updates

Initial seeds 71–73 gave 2.80363 with linear freezing versus 2.85258
with fixed 6% and 2.85346 with full carry at its earlier selected rate
256. This observation motivated a second set of adaptation seeds.
For 75–77 use 20 periods of 25 steps, 4,056 blocks of 256 projection
positions, and the same random priority throughout each run. Linear
freezing follows round(4056 × (1 − .94j/19)) for j from 0 to 19.
Reverse uses the same counts backwards. The flat control uses 2,150
blocks for 13 periods and 2,149 for seven. Each schedule spends 42,993
block-periods or 275,155,200 active coordinate updates. This matches
update count only. Gradients are dense. The flat mask visits 53% of
positions, and the other two visit all positions.

| Rate | Schedule | Seed 75 | Seed 76 | Seed 77 | Mean |
|---:|---|---:|---:|---:|---:|
| 1024 | Shrink | 2.86078 | 2.78844 | 2.78654 | 2.81192 |
| 1024 | Flat | 2.93897 | 2.87192 | 2.89799 | 2.90296 |
| 1024 | Grow | 3.48200 | 3.00937 | 3.04173 | 3.17770 |
| 256 | Shrink | 2.83823 | 2.84009 | 2.83785 | 2.83873 |
| 256 | Flat | 2.84776 | 2.84469 | 2.85346 | 2.84864 |
| 256 | Grow | 2.85705 | 2.85293 | 2.85846 | 2.85615 |

The shrink–flat advantage fell from .09104 to .00991 BPB. Full carry
gave 3.00556 at 1024 and 2.85459 at 256. High-rate instability amplifies
the effect. On the new seeds fixed 6% scored 2.85310 and BF16 rank-8
LoRA 2.85219. High-rate shrinking lost to LoRA on seed 75 and won twice.
It starts dense, uses 2,109,120 algorithmic bytes at peak and touches all
positions. Do not use the 6% endpoint as a claim about total storage.

### Figure 2 · Adaptive decisions and their controls

Report means on seeds 71–73. These runs share the full adaptation suffix
unless marked as probe runs. Fix rate 1024 except for the full 256
control. Show trajectories and union beside the final loss.

| Rule | Mean active % | Union % | BPB |
|---|---:|---:|---:|
| Fixed random | 5.99 | 5.99 | 2.85258 |
| Rank by gradient energy | 5.99 | 13.55 | 2.88674 |
| Rank once after 25 random steps | 5.99 | 11.61 | 2.89196 |
| Effective support and energy rank | 25.00 | 47.45 | 2.91674 |
| Same counts, stable random | 25.00 | 25.00 | 2.85561 |
| Double incumbent scores | 25.00 | 34.69 | 2.93956 |
| Move feedback, stable random | 16.60 | 25.00 | 2.88600 |
| Replay feedback, energy rank | 16.60 | 38.31 | 2.96646 |
| Replay feedback, fresh random | 16.60 | 97.75 | 2.87102 |
| Probe agreement | 9.94 | 16.62 | 2.84781 |
| Probe counts, stable random | 9.94 | 10.01 | 2.84438 |
| Probe split, fixed 6% | 5.99 | 5.99 | 2.85130 |
| Probe split, initial agreement 6% | 5.99 | 5.99 | 2.85311 |

1. **Gradient energy.** Update an exponential mean of per-block mean
   squared gradient every step with coefficient .1. Every 25 steps rank
   blocks by this score. Effective support is (Σs)²/Σs² clipped to
   1–25% of blocks. This hit the ceiling throughout the mature small
   panel. A 6% ceiling reproduced the fixed-count ranked result.
   Doubling incumbent scores reduced turnover but worsened loss.
2. **Transition feedback.** Starting at 6%, multiply the count by the
   square root of the previous interval's trit move fraction divided by
   .01. Bound the multiplier to .75–1.25 and the fraction to 1–25%.
   Replay the resulting counts with other membership rules. Many moves
   can indicate thrashing. This signal drove expansion to the cap.
3. **Agreement.** Reserve the last tenth of adaptation text as a probe.
   At refresh compute the mean product of fit and probe gradients within
   each block, smooth with coefficient .2 and rank by four parts random
   rank plus one part agreement rank. For nested 2/4/6/8/10% masks
   maximize summed agreement divided by square root of active count.
   The controller chose 10% in 58 of 60 decisions. Stable random replay
   won all three pairs. Extra probe backward passes cost compute.
   The fixed alignment arm scores once, then holds membership.
4. **Reversals.** On seeds 75–77, track direction of the last nonzero
   trit change per coordinate. Count opposite moves per block over 25
   steps, retaining direction between periods. Freeze highest reversal
   fractions first. Ties favor lower IDs for retention. At the linear
   counts this scored 2.90775, 2.77805 and 2.77656 (mean 2.82079).
   Two wins against random shrinking coexist with a worse mean.
   In the variable version, drop the share of blocks exceeding 25%
   reversals, clipped to 5–30% per refresh with a 6% floor. All seeds
   hit maximum shrinkage until the floor. Counts were 4056, 2839, 1987,
   1391, 974, 682, 477, 334, then 243 throughout. This averaged 19.30%
   active and scored 2.83348 versus 2.83200 for stable random replay.
   Tracking direction and counters pushed peak state plus adapter to
   3,179,904 bytes. The replay reached similar loss without them.

The most useful next test would hold the final 6% longer or shorter on
new pretrained bases. Compare against a simple predetermined decay,
report compute and memory, and require the online rule to outperform its
own exact count replay before claiming useful learned placement.

### Maturity and repeated domains

The seed-32 pretraining rerun reproduced the original 3,000-step file
byte for byte. Evaluate intermediate snapshots with the same 500-step
adapter protocol and seeds 71–73. All three checkpoints are correlated.

| STE steps | Frozen | Energy support | Fixed 6% | Full 256 |
|---:|---:|---:|---:|---:|
| 500 | 3.55267 | 3.49070 | 3.49834 | 3.50201 |
| 1500 | 3.36440 | 3.24010 | 3.25811 | 3.23992 |
| 3000 | 2.93711 | 2.91674 | 2.85258 | 2.85346 |

The ordering changes as pretraining progresses. Budget and membership
are confounded here. Repeat with matched counts at each snapshot before
claiming a mechanism.

Carry the same adapter and optimizer across 100 updates each of WikiText,
Rust and WikiText. Rust uses the [previous file split](plasticity-frontier.md).
Each entry shows WikiText / Rust BPB on the same evaluation windows.

| Adapter | After WikiText | After Rust | After returning to WikiText |
|---|---:|---:|---:|
| Energy support | 3.0375 / 7.9062 | 3.9842 / 3.6179 | 3.0678 / 5.5553 |
| Same counts, random | 2.9094 / 8.0995 | 3.6457 / 3.3075 | 2.9412 / 5.3304 |
| Fixed 6% | 2.8849 / 8.2144 | 3.4635 / 3.7589 | 2.8964 / 5.7960 |
| FP32 LoRA | 2.8933 / 8.1940 | 3.7896 / 3.3197 | 2.9023 / 6.3952 |

All lost substantial Rust performance on return. The 25% random mask
retained the most Rust ability but recovered less prose quality than
fixed 6%. This covers two domains and byte prediction only.

## III · LoRA and compact adaptation

Match the [original adapter geometry](plasticity-frontier.md) on seeds
71–73. Rank 8 has 59,904 FP32 or BF16 factor values. Zero one factor,
use Kaiming initialization for the other, alpha 8, no dropout or weight
decay, Adam step size .003. BF16 casts both trainable factors and uses
native BF16 AdamW moments. Its product is converted to float before adding
to the base. The two research byte optimizers retain FP32 factors and
use one FP32 scale per 256 values, signed linear first moment, unsigned
second moment, and int64 steps. One encodes v directly and the other
encodes √v and squares the decoded values. Neither is a vendor optimizer.

| Adapter | Persistent bytes | Mean BPB |
|---|---:|---:|
| LoRA FP32 | 718,944 | 2.85171 |
| LoRA BF16 | 359,520 | 2.84911 |
| LoRA linear byte moments | 366,168 | 3.59896 |
| LoRA RMS byte moments | 366,168 | 2.85176 |
| Compact carry 234 blocks, 1024 | 121,680 | 2.85292 |
| Compact carry 691 blocks, 256 / 1024 | 359,320 | 2.85343 / 2.84664 |
| Compact carry 704 blocks, 256 / 1024 | 366,080 | 2.85330 / 2.84644 |

Direct linear quantization of v gave 5.08938, 2.85223 and 2.85526.
The RMS follow-up gave 2.85185, 2.85333 and 2.85009. A synthetic test
demonstrates small-value resolution loss. It does not establish the cause
of seed 71's failure. At matched BF16 bytes, rate 1024 won all three
pairs and 256 lost all three. Report both rates. At equal trainable
counts the 234-block adapter trailed LoRA on average. These small gaps
need independent replication and balanced tuning.

Compact storage counts a byte per trit, one byte of evidence per active
position and eight bytes per block ID. Other carry arms store the full
int8 correction, active IDs, active residuals and any score or direction
state. These are algorithmic budgets. Exclude the shared frozen base,
gradients, RNG, temporary dense matrices, allocator and instrumentation.
CPU runtime and actual peak memory are not conclusions of this comparison.

### Scale pilot · 33,495,808 parameters

Seven blocks, width 768, twelve heads, seed 74. Two 500-step runs start
from the same initialization, BPB 8.36481. At projection master rate 80,
zero projection positions differed at the endpoint, although shared
parameters trained. At rate 800, 95,807 of 33,030,144 trits differed.
These are endpoint differences, not cumulative move counts.

| Frozen checkpoint | Initial | Energy | Random matched | Fixed 6% | Full 256 | FP32 LoRA |
|---|---:|---:|---:|---:|---:|---:|
| Rate 80 | 3.56680 | 3.52716 | 3.52878 | 3.53305 | 3.55190 | 3.55915 |
| Rate 800 | 3.52517 | 3.49947 | 3.50013 | 3.50427 | 3.51553 | 3.52999 |

Just 50 adaptation steps, one seed and unmatched budgets. The second
base chose 28,228 then 32,256 of 129,024 blocks. The first chose 32,256
twice. Avoid extrapolating from this undertrained pilot to mature models.

## I and II · Downstream SALT sensitivity

Use the archived [second](qwen-allocation.md) and [third](joint-allocation.md)
57-item Qwen4 panels. Check disjoint item IDs, identical input identities
and identical expert sets for each policy across panels. Select the policy
with lowest full-vocabulary answer KL on one panel without using gold,
then score it on the other. This tests selection among existing plans.
It does not estimate individual expert sensitivities or fit new planes.

| Calibrate → evaluate | Choices | Selection | Test KL minus P2 | Correct vs P2 |
|---|---|---|---:|---:|
| Second → third | Weight error, weighted output | Weight error | +.03437 | 44 vs 47 |
| Third → second | Same | Weight error | −.06948 | 49 vs 48 |
| Second → third | Add P2 | Weight error | +.03437 | 44 vs 47 |
| Third → second | Add P2 | P2 | 0 | 48 vs 48 |

With abstention the selector picked the worse of P2 and weight error
on both held-out folds. The two panels were previously inspected.
Preserve the sign change as counterevidence. No production policy change.

## IV · Training bridge and throughput

The experimental CUDA path loads the pinned CUDA Oxide SM89 sparse PTX
via the driver and keeps a D2 correction resident across optimizer steps.
The host retains mask management, residual transfer, gradient computation,
uniform draws and the independent CPU update. Read back the complete
packed correction and residuals, require exact equality including gaps,
then feed the device result into the next step. This is a checked hybrid
training loop. Dense host traffic and the reference computation remain.

A monitored 4090 correctness run on seed 71 completed 30 updates with
1,014 blocks per period, replacing 305 after step 25. It recorded 42,142
trit changes and final 2.93872 BPB. This covers a live mask transition
and end-to-end feedback. It is not evidence of acceleration or a training
quality improvement. No change to production dispatch or serving admission.

All 66 admission samples reported other clients. None admitted a benchmark.
The Qwen4 150 and BitNet 800 tok/s targets remain open. Monitoring ended.
Use [Paper IV's admission protocol](frontier-systems.md) for the next
quiet run. Neither adaptive serving nor a new throughput claim is cleared.

## Evidence ledger · 2026-12-29

Local A is `/mnt/data/artifacts/Tritium/keep/adaptive-evidence-1229`.
The writing kit includes the guides, CSVs, plots, raw run rows and plans.
Use order.svg for Paper V, budgets.svg for its mechanism discussion and
retention.svg for transfer. Use panels.csv and runs.csv for Paper III
and salt.json for Papers I–II. checkpoints.zip preserves five base files.
SHA256SUMS covers retained evidence. The runtime was PyTorch 2.11.0+cu130
on an i9-14900K, apart from the monitored CUDA update probe.

Base revision a9b4e13f. Experiment code landed in a5c69ccb, 732814a4,
ad1b9a90, b090b7ab and 7d2da674. Some launchers started from an earlier
HEAD with working changes. See each NAME.sh for exact arguments, NAME.log
for launch revision and available hashes, NAME.exit for completion.
Plans were extended as findings arrived. The equal-byte, probe, reversal,
rate and scale follow-ups are exploratory. Refer to the
[prior protocol](plasticity-frontier.md) for corpus and window hashes,
LoRA geometry, shared weights and stochastic rounding. Each standard
run samples eight 64-target windows per step, evaluates the same 65,536
validation targets and leaves the official test split unused. Batch,
rounding and mask seeds are offset by 800, 900 and 1,000. Probe batches
use offset 1,200. The Rust split is recoverable from domain/sources.json.

| Launch or panel | Completed adaptation runs | Role |
|---|---:|---|
| main2 | 24 | Energy, retention, cap and full controls |
| lowprecision2 | 9 | LoRA FP32, BF16 and linear byte moments |
| feedback | 15 | Feedback, replay, warm mask, RMS byte moments |
| probe | 12 | Split training text, score agreement and replay |
| sequence | 12 | Three stages without resets |
| ages | 18 | Paired maturity controls at 500 and 1500 |
| compact2 | 15 | Matched resident bytes and trainable counts |
| order | 18 | Independent adaptation seeds and order controls |
| rate75, rate76, rate77 | 12 | Lower rate replication |
| reversal, replay | 9 | Fixed and adaptive freezing plus replay |
| largepanel, trainedpanel | 10 | Two 33M bases |
| Total | 154 | Excludes pretraining and device parity |

Representative commands at 7d2da674, with W the cached WikiText-2 raw
Arrow directory and B the seed-32 checkpoint. Write new runs to a fresh
directory. The final three analysis commands read existing evidence.

```sh
python scripts/adaptive_bases.py "$W" "$NEW/maturity.pt"
python scripts/adaptive_bases.py "$W" "$NEW/trained.pt" --large --projection-rate 800
python scripts/adaptive_replay.py "$W" "$NEW/trained.pt" > "$NEW/serial.json"
python scripts/adaptive_evidence.py "$W" "$NEW/trained.pt" adaptive 74 --steps 50 --serial "$NEW/serial.json"
python scripts/adaptive_evidence.py "$W" "$B" anneal 75 --rate 256
python scripts/adaptive_evidence.py "$W" "$B" probe 71 > "$NEW/probe.json"
python scripts/adaptive_evidence.py "$W" "$B" replay 71 --plan "$NEW/probe.json"
python scripts/plasticity_frontier.py "$W" "$B" compact 691 1024 71
python scripts/adaptive_results.py "$A"
python scripts/adaptive_salt.py "$A/../selective-plasticity-1228/quality.jsonl" "$A/../plasticity-frontier-1228/quality.jsonl"
PYTHONPATH=scripts A="$A" python "$A/figures.py"
```

**Failed attempts.** The main and lowprecision wrappers replaced W with
10800. Both failed opening the train file. The corrected launchers passed
CORPUS explicitly. The first compact launcher passed an empty size and
failed parsing. The retry used separate size and rate loops. The first
test launcher timed out waiting for a slot. tests2 passed, followed by
97 tests and five subtests in finaltests after adding reversal coverage.

Scale and scale2 rejected exact four-thread replay. The second measured
3.5667993718313356 versus stored 3.5667994470737456. Thread setup order
did not fix it. The cause remains unresolved. The scale pilots use new
single-thread references from unchanged checkpoint files, checking
absolute drift below 1e−5 against the original and exact equality against
the separately recorded serial value on every run. The serial references
are 3.566799393329167 and 3.5251701757702327. They do not clear the
original four-thread reproducibility check.
