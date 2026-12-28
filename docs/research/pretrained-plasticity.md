# Papers III and V · Selective plasticity on pretrained ternary projections

## Suggested lead for Paper V

Can a model adapt by changing only a fixed subset of ternary corrections?
Lead with the experiment where **all original parameters stay fixed**.
A random quarter of blocks with persistent eight-bit evidence came within
0.00124 validation bits per byte of dense STE while using 93.16% less
projection update state. It lost to STE in all three pairs. Do not claim
equivalence. The state saving did not translate into a comparable peak
memory saving.

### Figure 1 · Hold the pretrained model fixed

Second base, seeds 47–49. Means over three adaptation runs, with sample SD.
The final columns are medians of Linux process high-water RSS before export
and training-loop seconds to the first sampled crossing. Lower loss is better.

| Correction | Bits/byte | SD | Update bytes | Peak MiB | Seconds to target |
|---|---:|---:|---:|---:|---:|
| No update | 2.93711 | — | 0 | — | — |
| Continuous SGD | 2.84401 | 0.00570 | 0 | 824.9 | 17.99 |
| Dense STE | 2.84778 | 0.00202 | 4,153,344 | 821.8 | 11.19 |
| Dense carry 8 | 2.84596 | 0.00092 | 1,038,336 | 860.0 | 18.42 |
| Fixed random quarter | 2.84902 | 0.00192 | 283,920 | 817.6 | 8.15 |
| Dynamic quarter | 2.85757 | 0.00286 | 283,920 | 819.6 | 10.04 |
| Randomize base, dense carry 8 | 3.47270 | 0.01674 | 1,038,336 | 862.1 | Never |

The fixed mask improved 0.08809 bits/byte from the pretrained starting
point. Dense carry 8 beat STE in three pairs, but continuous SGD had the
best average. Its floating-point correction takes four bytes per position
instead of one. The randomization control replaces pretrained projections
while retaining other learned tensors, which disrupts their coadaptation.
It is not an independently trained random-feature baseline.

The sparse arms retain 1,014 of 4,056 blocks of 256 positions. Their
283,920 bytes are 259,584 residuals, 8,112 bytes of indices and 16,224
bytes for the block score buffer. The fixed control allocates that buffer
for comparability. Both keep a full int8 correction and base in memory.
A floating effective projection and dense gradients are still materialized.
Do not report a 93% reduction in peak memory.

### Figure 2 · Fixed versus changing allocation

On the first checkpoint the exploratory seeds 41–43 gave 2.84602 for
fixed random, 2.85508 for fixed first-batch gradient ranking, 2.85851
for dynamic gradient ranking and 2.87046 for periodic random replacement.
Choose the better fixed rule on these seeds only. On seeds 44–46 the
fixed random rule scored 2.84568 versus 2.85354 for dynamic, 2.84867
for dense eight-bit and 2.84906 for STE. It lost two of three STE pairs.

On the second checkpoint with shared parameters trainable, fixed random
averaged 2.83778 versus dynamic 2.84572, dense eight-bit 2.84025,
STE 2.83977 and continuous SGD 2.83869. With every original tensor frozen
the ranking against dense carry reversed. Plot paired points. Fixed
random beat dynamic in each of the three held pairs, three second-base
shared pairs and three frozen pairs. The last two panels reuse seeds.

Hypotheses to test next include destructive evidence eviction, sensitivity
to the first minibatch, and a regularization effect from limiting the
trainable subspace. Hold mask membership constant while resetting evidence
to isolate the cost of forgetting. Compare layer-stratified random masks
at multiple active fractions. The current study cannot identify the cause.

### Figure 3 · Correction file cost

For the fully frozen second base, store nonzero blocks as uint16 IDs,
four trits per byte, base SHA-256 and half-scale metadata in an
uncompressed NumPy archive. Median complete file sizes were 64,518 bytes
for fixed random, 59,436 for dynamic, 221,664 for dense eight-bit and
206,352 for STE. All twelve files reconstructed the correction bit for
bit. File size depends on the final nonzero blocks, not the total number
visited. This research encoding needs the exact base and is not a Tritium
wire format, a standalone model or a resumable optimizer checkpoint.

## Paper III · Precision controls on the first base

Pretraining seed 31 reached 2.94522. On adaptation seeds 41–43 the
predeclared difference carry 8 minus STE was +0.00077 bits/byte (paired
SD 0.00223). Preserve the opposite sign on the next panel. The packed
4-bit rule was substantially worse.

| Rule | Mean bits/byte | Projection update bytes |
|---|---:|---:|
| Shared parameters only | 2.87537 | 0 |
| FP32 master STE | 2.86067 | 4,153,344 |
| Packed 4-bit carry | 2.89842 | 519,168 |
| 8-bit carry | 2.86144 | 1,038,336 |
| Q16 carry | 2.85998 | 4,153,344 |
| Continuous correction | 2.84821 | 0 |
| Joint 8-bit carry | 2.85949 | 2,076,672 |
| Dynamic quarter | 2.85851 | 283,920 |
| Dense 8-bit correction only | 2.87174 | 1,038,336 |
| Replaced base, dense 8-bit | 3.42434 | 1,038,336 |

Add 983,880 shared AdamW bytes except in the correction-only arm.
Precision, saturation range and rounding policy are coupled. Low-width
states use stochastic rounding and 32-bit carry uses floored Q16 updates.

## Reproduction and boundaries

Study code at `dc08bc456a11163536742ee582e013bee0030c3c`.
CPU PyTorch research implementation on an i9-14900K. Use
the cached WikiText-2 raw splits from the [preceding study](wikitext-carry.md).
Train on the first 8,213,671 bytes and adapt on the remaining 2,737,891.
Validation is the same set of 65,536 prediction targets. Test is untouched.
One base per pretraining seed 31 and 32. Each has 1,161,312 original
positions, including 1,038,336 ternary projection weights. Three causal
blocks, width 208, four heads, context 64, batch eight. STE pretraining
runs 3,000 updates with rate 80 and shared AdamW at 0.003. Discard the
master and optimizer state. This is short, local pretraining, not a
converted large language model.

For 500 adaptation updates use a zero half-scale correction at rate 256,
fresh shared AdamW at 0.0003 where enabled, and base rate 16 for joint
updates. The dynamic rule recomputes the top quarter by EMA of mean squared
gradient every 25 updates. Retain overlapping state, evict inactive state
and keep learned trits. Dormant coordinates still get gradients. The
fixed and rotating controls use the same counts and independent mask RNG.

Run one process per condition. Time from the start of updates to the
first 100-step sample at least 0.02 bits/byte below the pretrained loss.
Exclude validation, startup and loading. Include instrumentation. The
shared host, order and coarse sampling preclude speed rankings. Peak RSS
includes the interpreter, corpus and checkpoint. All 33 second-base model
exports replayed their final loss. They omit optimizer state.

```bash
python scripts/selective_plasticity.py "$WIKI" "$BASE" pretrain 32
python scripts/selective_plasticity.py "$WIKI" "$BASE" fixed-random 47 \
  --freeze-shared --save "$NEW_FILE"
python scripts/plasticity_results.py adapt "$RUN"
python scripts/mask_results.py "$RUN"
python scripts/plasticity_replay.py "$RUN" --weights "$EXPORTED"
python scripts/correction_probe.py "$BASE" "$EXPORTED" "$NEW_DELTA_DIR"
```

The companion ledger supplies the full run matrix, hashes and exact commands.
These are exploratory results with two pretrained initializations and one
validation corpus. No independent model-quality or performance claim.
