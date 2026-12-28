# Papers III and V · How little plasticity is enough?

## Lead and figures

Lead with a conditional answer. On this frozen 1.16M-position WikiText
base, **5% of projection positions retained 90.55% of the mean improvement
of retuned dense carry**. Six percent cleared that bar in every follow-up
seed and retained over 90% of the best mask improvement. On a larger
checkpoint and a shift from prose to Rust, much higher fractions helped.
Avoid presenting 5% as a property of ternary networks.

1. Plot the 1–10% curve with two horizontal lines, 90% of the dense gain
   and 90% of the best observed gain. Mark each seed separately.
2. Plot LoRA and carry against trainable values, then against allocated
   adapter plus optimizer bytes. Show the change of ordering.
3. Plot adaptation to Rust against increased WikiText loss. Lower left is
   desirable. Preserve the scale counterexample and timing caveats.

## Paper V · Smallest fraction

Same seed-32 base as [the pretrained study](pretrained-plasticity.md).
Every original tensor stays fixed. Baseline 2.937110 validation bits per
byte (BPB, lower is better). For fraction f, plot
`(baseline − loss(f)) / (baseline − loss(dense))`, using means first.
A nonpositive denominator gives no meaningful threshold. Nested masks
use a seeded random ordering of 4,056 blocks of 256 positions each.
The percentages refer to the 1,038,336 projection coordinates. The base
also contains 122,976 fixed shared parameters.

| Nominal mask | Active positions | BPB seeds 62–64 | Dense gain retained |
|---|---:|---:|---:|
| 1% | 10,496 | 2.89470 | 48.3% |
| 2% | 20,736 | 2.87892 | 66.3% |
| 3% | 31,232 | 2.86910 | 77.5% |
| 4% | 41,472 | 2.86262 | 84.8% |
| 5% | 51,968 | 2.85761 | 90.55% |
| 6% | 62,208 | 2.85408 | 94.6% |
| 7% | 72,704 | 2.85178 | 97.2% |
| 8% | 82,944 | 2.84943 | 99.9% |
| 9% | 93,440 | 2.84753 | 102.0% |
| 10% | 103,936 | 2.84739 | 102.2% |
| 25% | 259,584 | 2.84858 | 100.8% |
| 100% | 1,038,336 | 2.84931 | 100% |

Individual dense thresholds were 6%, 5%, 6%. The best-mask threshold
was 6% for each. This is the smallest **tested** fraction on a discrete
grid, not a continuous minimum. For seeds 51–53, 54–56 and 57–59 the
smallest tested mean crossing versus retuned dense carry was also 5%.
The smallest tested mean crossing against the best observed arm was
10%, 5% and 6% respectively. The grids differed. The 3–4% follow-up
was added after examining 5%, so its role is exploratory. No independent
test set or new corpus replication is claimed.

### Preserve the weak dense baseline

The first sweep transferred the 5% pilot's rate of 1,024 to all masks.
With seeds 51–53, losses at 1/2/5/10/25/50/100% were 2.89363,
2.87633, 2.85696, 2.84742, 2.85395, 2.88363 and 2.99038. Dense carry
at that rate got worse than no update, invalidating the original ratio.
Tuning dense carry separately on training data selected 256 and produced
2.84943. Dense continuous correction at its separately selected rate 64
reached 2.82734. At 1,024 it reached only 3.00295. This control prevents
mistaking step-size sensitivity for a sparse-training advantage.

### Mask turnover versus evidence eviction

All four arms here use 5% active coordinates at a time, rate 1,024,
seeds 51–53. Refresh every 25 steps, retain learned corrections even
after eviction. Never pool these controls with the rate-tuned panels.

| Policy | BPB | Update bytes including indices |
|---|---:|---:|
| Fixed, keep residual | 2.85696 | 53,592 |
| Fixed, clear residual periodically | 2.88107 | 53,592 |
| Rotate, evict inactive residuals | 2.87178 | 53,592 |
| Rotate, retain all residuals | 2.86746 | 1,039,960 |

Resetting alone cost 0.02411 BPB. Remembering inactive residuals recovered
0.00433 BPB in the rotating comparison but still trailed stable membership.
Thus memory loss contributes under this schedule. The rotating arms also
visit more coordinates, and retaining all history pays nearly dense cost.
Use the [previous experiment](pretrained-plasticity.md) for the separate
gradient-ranked comparison.

## Paper III · Matched LoRA controls

Use one low-rank update per fused QKV, attention output, MLP expansion
and contraction in each of three layers. Initialize one factor to zero
and one by Kaiming uniform. Alpha equals rank, no dropout, FP32 AdamW
with zero weight decay. For width 208 there are 7,488r trainable values.
Carry uses an additive ternary correction at half amplitude, stochastic
8-bit residuals, and a frozen ternary base. All original parameters,
prompts, sampled minibatches, optimizer steps and evaluation windows match
within each seed. Different update parameterizations are intentional.

| Matched condition, seeds 62–64 | EAT-O BPB | LoRA BPB | Carry bytes | LoRA bytes |
|---|---:|---:|---:|---:|
| 29,952 trainable values vs rank 4 | 2.86997 | 2.85642 | 60,840 | 359,520 |
| 59,904 trainable values vs rank 8 | 2.85438 | 2.85416 | 121,680 | 718,944 |
| About 90 KB vs rank 1 | 2.86170 | 2.87210 | 89,960 | 89,952 |
| About 719 KB vs rank 8 | 2.84775 | 2.85416 | 718,640 | 718,944 |

Bytes here count the **compact resident correction plus optimizer state**,
excluding the common frozen base, gradients, allocator and temporary
effective matrix. Carry costs 256 int8 trits, 256 residual bytes and one
8-byte ID per block. LoRA counts FP32 parameters, two FP32 moments and
24 scalar step counters. Equal trainable values are not equal capacity.
At 59,904 coordinates the paired differences (carry minus LoRA) were
+0.00636, −0.00327, −0.00243. The mean difference of +0.00022 does
not demonstrate statistical equivalence. At about 90 KB, carry won
three pairs. At about 719 KB it won two.

The initial rank sweep at .003 (seeds 51–53) gave 2.87174, 2.86249,
2.85445, 2.85010, 2.85761 and 2.87747 for ranks 1/2/4/8/16/32.
Additional ranks 7 and 12 gave 2.85052 and 2.85478. Do not claim monotone
improvement with rank. On seeds 57–59 before per-size tuning, the 719 KB
carry arm scored 2.87223 versus 2.85814 for rank 8. Its selected rate
later fell from 1,024 to 256. The seed group changed too.

### What the bytes do and do not establish

Fixed percentage arms store a full int8 correction even for sparse masks.
Only the explicit compact arms allocate just the selected trits. Even
they materialize dense FP32 projections and gradients for this research
loop. At equal 59,904 positions, median process peak RSS was 805.1 MiB
for compact carry and 795.4 MiB for LoRA. Median training loop times were
71.7 and 69.8 seconds. Measurements include instrumentation, exclude
evaluation and ran under variable shared host load. These are diagnostics.
The packed GPU probe is separate from these CPU experiments.

## Domain shift · Rust source

Use Rust files from tritium-nn, tritium-train and tritium-format for
adaptation (5,097,309 bytes) and tritium-serve for evaluation (786,524
bytes). Sort by path and drop identical files by SHA-256. Shared syntax,
near-duplicates and the common repository limit independence. Measure
byte prediction, not code correctness. Initial Rust BPB 8.17257.
The last column is the **increase** over 2.93711 WikiText BPB. Positive
values indicate forgetting.

| Seeds 51–53 | Rust BPB | WikiText increase |
|---|---:|---:|
| Carry 1% | 6.7033 | 0.0858 |
| Carry 5% | 3.8074 | 0.4609 |
| Carry 25% | 2.9838 | 0.8028 |
| Carry 100% | 3.0597 | 1.1867 |
| LoRA 1 | 3.3291 | 0.7486 |
| LoRA 8 | 3.0105 | 0.9086 |
| LoRA 32 | 2.9102 | 1.0267 |
| Continuous 100%, rate 1,024 | 3.0884 | 1.1277 |

Here 25% was the smallest original grid point to cross 90% of the
full-mask gain. No finer Rust threshold is established. At equal
29,952/59,904 positions, carry scored 4.78593/3.70946 versus LoRA
3.09239/2.99438 on seeds 57–59. At about 90 KB carry lost 4.05176
to 3.33192. At about 719 KB carry won 2.91628 to 2.99438 and its
WikiText penalty was lower (0.84433 vs 0.91745). Keep the small-budget
losses beside that result. The domain panel transferred WikiText rates
and was not tuned on Rust.

## Scale check · 10,792,192 parameters

One STE pretraining run (seed 61), five blocks, width 512, eight heads,
10,485,760 projection trits and 306,432 shared parameters. Use the same
corpus cut and byte vocabulary. The projection master rate was 80,
shared AdamW rate .003. Over 3,000 updates validation BPB fell from
8.12596 to 3.15173. Freeze that checkpoint and restart each adapter.

| Adapter | Rate | Seed 61 BPB | Seed 62 BPB |
|---|---:|---:|---:|
| Fixed 1% | 1024 | 3.09579 | — |
| Fixed 5% | 1024 | 3.07302 | 3.09119 |
| Fixed 10% | 1024 | 3.06307 | — |
| Fixed 25% | 1024 | 3.07096 | 3.07275 |
| Fixed 50% | 1024 | 3.05051 | — |
| Fixed 75% | 1024 | 3.01623 | — |
| Fixed 100% | 1024 | 3.03891 | 3.02049 |
| Fixed 25% | 256 | 3.08793 | — |
| Fixed 100% | 256 | 3.07997 | 3.07348 |
| LoRA rank 4 | .003 | 3.05386 | — |
| LoRA rank 8 | .003 | 3.05713 | 3.03902 |
| LoRA rank 16 | .003 | 3.06406 | — |
| Continuous 100% | 64 | 3.04919 | — |
| Continuous 100% | 1024 | 3.46635 | — |

At 1,024 the 5% mask retained 69.8% and 46.1% of dense gain.
On seed 61, 50% retained 89.7% and 75% was the first tested crossing.
Seed 62 only tests 5/25/100% at that rate. Dense beat rank 8 twice,
but the trainable counts were very different. The smaller model's
preferred dense rate 256 was weaker here. The initial seven runs were
followed by twelve exploratory runs. Dashes are unmeasured. Replicate
75%, retune per size, and match pretraining progress before attributing
this change to scale. These are adaptation seeds on one base per size.

## Methods and reproduction for both papers

All 328 adapter runs used PyTorch 2.11.0+cu130 on CPU (i9-14900K).
There were 69 train-only pilots and 259 evaluation runs. The unit of
replication is an adaptation seed within a panel, never a validation
window. Use the original WikiText-2 raw train stream (10,951,562 bytes),
cut at 8,213,671. Pretrain on the prefix. Adapt on the suffix. For
pilots only, reserve its last tenth and score 256 windows there.
Each update samples eight 64-target windows with replacement. Use 200
pilot steps or 500 evaluation steps (256,000 sampled targets). Report
the final checkpoint on 1,024 fixed 64-target validation windows,
not the best point on the curve. The official test split was unused.

Batch, rounding and mask streams use seed offsets 800, 900 and 1,000.
Check exact base BPB on replay and frozen tensor identity at exit.
For width d the effective matrix is (base trits + 0.5 × correction)
divided by √d. The continuous control uses clipped SGD in the same
correction coordinates. LoRA adds its product in effective weight space.
The loop uses floating-point backpropagation. A ternary correction can
produce a combined matrix with more than three values. No claim of
end-to-end ternary arithmetic or master-free pretraining follows.

Use the local evidence directory
`/mnt/data/artifacts/Tritium/keep/plasticity-frontier-1228` as A.
For each launch NAME, read NAME.sh for the complete command, NAME.log
for the starting commit and source hashes, and NAME.exit for status.
Runs started from yellow c7f640c7 with working changes recorded in
9ea3e347, e61ced6f, cddabca7 and 390de11d. Use 390de11d for replay.
The plans are plan.md and plan-*.md. Checkpoint SHA-256 values are

- base32.pt — `116de9aa9a7a0631e26c6fe824690746be59184185fa8b5c633dce9295ad1130`
- scale.pt — `e2a34349f43a2b7843db2c12a2f7c2b61e39d18e5c5d1215edc5f1c51f305fb0`

| Launches in A | Cells | Inputs or purpose |
|---|---:|---|
| pilot, dense2 | 12 | Seed 50, fixed 5%, rank 8, full carry and continuous |
| wikipanel, rustpanel | 54 + 24 | Seeds 51–53, original rates including continuous 5% on WikiText |
| follow2 | 42 | Seeds 51–56, dense retune, additional ranks and replication |
| confirm | 63 | Seeds 57–59, fine grid, matched WikiText and Rust transfer |
| tuned, low | 57 + 57 | Seed 60 tuning, then three runs per selected cell on seeds 62–64 |
| scale, scalereplay, scalef | 19 adapters | Separate pretraining, first seven adapters and extension |

For each size-specific pilot use 64/256/1024 for carry and
.0003/.003/.03 for LoRA. Seed 60 selected 1024 through 10% and
for 117/173/234 compact blocks, 256 for 25%, 100% and 1,382 blocks,
and .003 for ranks 1/4/8. See rates.json, dense-rates.json,
size-rates.json and low-rates.json. Preserve all per-seed rows,
including the pilots, in the writing kit. The raw JSON includes hashes,
curves, move counts and RSS. The payload estimate uses two bytes per
block ID plus 64 packed bytes per nonempty block. It excludes headers.
LoRA and continuous controls allocate unused scratch in this reference
loop. RSS includes scratch while the algorithmic state budget excludes it.

Run these read-only checks against the retained evidence from the repo root.

```sh
A=/mnt/data/artifacts/Tritium/keep/plasticity-frontier-1228
python scripts/frontier_results.py "$A"
python scripts/frontier_scale_results.py "$A"
```

Keep the initial failures in the appendix. The first dense launcher
resolved the corpus to 10800 and the dependent follow-up could not run.
Use dense2 and follow2. The initial large adapter check refused a one-thread
replay of two-thread pretraining. Matching the original reduction order
restored exact replay without relaxing the check. Use scalereplay.
For sparse device correctness see [Paper IV](frontier-systems.md).
