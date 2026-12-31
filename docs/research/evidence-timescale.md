# How long should ternary evidence survive?

2026-12-30 to 31 UTC · Papers III and V · [Earlier reset study](scale-probe.md)

**Keep the state of an unchanged active slot for both methods.** With
matched tuning, BF16 LoRA led ordinary EAT-O by .0750 bits per byte
(BPB) over three new schedules. Saving inactive evidence in four bits
improved EAT-O on every order and narrowed the observed gap to .0037
BPB. That is a secondary comparison at higher memory cost. Three
orders on one base do not establish equivalence or superiority.

## III · Matched search first

Use tuning.svg. Base 74 is the earlier frozen 33.5M byte transformer.
Each method gets three rates on orders 179 and 180, 948 batches of
512 targets per order, identical sampled bytes and the same anonymous
adaptive reuse rule. Both keep active optimizer state on reselection
of the same correction. Both reset on replacement. Tune by minimum
mean final nearest-centroid BPB, equally weighting eight domains then
orders. Resolve ties by lower rate. Each row uses its own rate units.

| Method | Low | Middle | High | Selected |
|---|---:|---:|---:|---:|
| Rank 24 EAT-O at 64, 128, 256 | 4.1156 | 3.9733 | 4.0337 | 128 |
| Rank 4 BF16 AdamW at .0015, .003, .006 | 3.9391 | 3.9222 | 3.9628 | .003 |

Both previous defaults won. Freeze rates before orders 181–183. The five
EAT-O variants below use 128 without a second search. Keep all variants
visible. Comparing the most favorable of several EAT-O results to a
single LoRA result creates selection bias. The first two rows are the
primary comparison. Lower BPB is better. Use effects.svg.

| Method | 181 | 182 | 183 | Mean | Alternate read | Logical bytes |
|---|---:|---:|---:|---:|---:|---:|
| EAT-O | 4.9303 | 4.0915 | 4.7087 | 4.5768 | 4.1735 | 2,339,328 |
| BF16 LoRA | 5.0737 | 4.0444 | 4.3875 | 4.5019 | 4.2100 | 2,081,504 |
| Layer RMS | 4.8267 | 4.0707 | 4.6986 | 4.5320 | 4.1212 | 2,339,328 |
| Adaptive threshold | 4.9608 | 4.1660 | 4.7750 | 4.6340 | 4.2381 | 2,339,342 |
| Packed inactive evidence | 4.8920 | 4.0383 | 4.5864 | 4.5056 | 4.0880 | 3,113,474 |
| Selective decay | 5.0118 | 4.1664 | 4.7357 | 4.6380 | 4.2413 | 2,339,328 |
| All four mechanisms | 4.8598 | 4.3411 | 4.8440 | 4.6816 | 4.2920 | 3,113,488 |

Frozen mean 6.5805. The default read selects by byte-histogram distance.
The alternate read selects the lowest loss among occupied slots and the
frozen base on eight preceding context windows. It reverses the primary
ranking and costs additional forward passes. This points to retrieval
as an important follow-up. Do not mix read rules. Controllers share
policy and data but can route differently based on their losses.

**Layer normalization.** For each transformer block take the RMS of all
its factor gradients. Multiply by the square root of global RMS divided
by block RMS, bounded to [.5, 2]. The seven mean gains in depth order
were .933, 1.020, 1.193, 1.171, 1.348, 1.281 and .857. This improved
every order by .0101–.1036 BPB at no additional persistent tensor cost.
The mean transition fraction fell slightly, from .01149% to .01110%.
Increasing the number of changes alone is not the objective.

**Adaptive thresholds.** Use H = round(64 √(block RMS / .00003))
clipped to 40–64. Use raw gradients to choose H even in the combined
arm. Evidence increments retain 128 ticks per rate-scaled gradient.
Trit centers are 2H apart with saturation at ±(4H−1). Rescale the
old residual by H / previous H, truncate toward zero and project into
the range preserving the current trit. Store H per block per slot.
This lost on all three orders. Transition fraction fell to .00754%.
H changed between consecutive steps for 40%, 59% and 48% of block
observations including switches. Frequent truncation could leak weak
evidence. Test fixed H, hysteresis and unbiased rescaling separately
before attributing the loss to that cause.

## V · Return to an inactive slot

**Packed state.** Active evidence stays int8. On switching slots,
retrieve the incoming residual if valid before overwriting the inactive
buffer with the outgoing one. Store one sign bit and three bits choosing
the nearest magnitude among 0, 1, 3, 7, 15, 31, 63 and 127, breaking ties
toward zero. Clip restored residuals to preserve the trit under zero
gradient. Never restore a replaced slot. One 774,144-byte buffer plus
two logical metadata bytes fits the original 3 MiB cap. Packed EAT-O
uses 49.6% more persistent bytes than the rank-4 BF16 arm. The cap
includes the earlier directory allowance and active state. It excludes
temporary products, compression scratch, host objects, logs and the base.

The router restored saved evidence 11 times across three orders. EAT-O
improved by .0384, .0531 and .1223 BPB. It beat BF16 on two orders
but lost by .1989 on 183. The mean advantage over ordinary EAT-O
came from better acquisition despite more deterioration.

| Method | At last exposure | Final minus last | Factor changes per step |
|---|---:|---:|---:|
| EAT-O | 4.2318 | +.3450 | .01149% |
| BF16 | 3.7794 | +.7225 | 83.23986% |
| Layer RMS | 4.2241 | +.3079 | .01110% |
| Threshold | 4.3080 | +.3259 | .00754% |
| Packed | 4.0812 | +.4244 | .03669% |
| Selective decay | 4.2916 | +.3464 | .00805% |
| Combined | 4.4001 | +.2815 | .00340% |

Each last exposure score uses the same domain windows immediately after
its last visit. Deterioration includes routing changes. Changes count
active numerical factor values, excluding evidence, moments and resets.
The comparison says nothing about physical writes, energy or speed.

**Consolidation and decay.** Preserve stronger evidence and halve
residuals below H/2 toward zero at same-slot activation or restoration.
Decay alone removed a mean 35.25 million absolute ticks per order and
hurt all three endpoints. The combined arm had the smallest deterioration
and the worst endpoint. Lower deterioration can follow poor acquisition.

**Forced-switch control.** Use switch.svg. Supply slot identity and
alternate Rust and Python every 32 updates for two visits each. Rate
128, rank 24, 64 scoring windows per domain starting at 912. Compare
identical first visits and average the two second-visit scores.

| Policy | 184 | 185 | Mean |
|---|---:|---:|---:|
| Discard on switch | 4.3617 | 4.5401 | 4.4509 |
| Restore | 4.2338 | 4.4091 | 4.3214 |
| Restore and decay | 4.2433 | 4.3828 | 4.3131 |

Restoration helped both seeds. Decay after restoration was mixed.
This isolates switching with known identity. The eight-domain results
are the autonomous tests.

## Data checks and limits

Use the [matched study](fair-reuse.md) source splits and [reset protocol](scale-probe.md).
Tuning contexts start at window 392 and evaluation contexts at 800.
Score the following 64 windows per domain. None of 512 scored evaluation
windows exactly matched a tuning window in the 65-byte audit. Four
appeared in adaptation text (one docs, two CMake, one Vim). A post hoc
restriction to the other five domains gave 4.2733 EAT-O, 4.3496 BF16,
4.2191 layer RMS and 4.2017 packed. This changes the domain mix and
reverses the primary ranking. The scan cannot exclude partial matches,
prior pretraining exposure or earlier use of the same sources.

The next fair comparison should preselect layer RMS plus packed state,
test each alone and together on fresh orders and another base, and give
LoRA the same opportunity to spend the remaining budget. Rank 6 with
active AdamW state fits this 3 MiB cap. Include a matched read rule and
test persistent AdamW moments separately. Neither treatment was part of
the locked rank-4 comparison here.

## Reproduction ledger

A is /mnt/data/artifacts/Tritium/keep/evidence-timescale-1230.
Base 3512d371, tuning 326390c4, variants e2677bf1, verification and
evaluation 11eb6c9d. See plan.md and variants.md for pre-result decisions.
NAME.sh, NAME.cmd, NAME.log and NAME.exit pin launches, inputs and
BLUT receipts. CPU PyTorch, i9-14900K, one thread per process. All
41 BLUT jobs completed including tests and overlap audit. The targeted
suite passed 76 tests, including a separate rerun on the final code.
All 245 GPU checks had competing clients. No qualifying throughput
measurements. Monitoring ended. No production defaults changed.

Prepare data as in the earlier guide with eca4b6dd as the repository
source tree. Match all seven source manifests. W is the pinned WikiText
Arrow folder and L is mature.pt. NEW is an empty sibling of
scale-probe-1230 containing data and runs directories. Use bounded
workstation slots for each command.

```sh
for seed in 179 180
do
    for arm in eat24 bf4
    do
        python scripts/timescale.py "$W" "$L" "$NEW" "$seed" "$arm"
    done
done
python scripts/timescale_results.py "$NEW"
for seed in 181 182 183
do
    for arm in eat24 bf4 layer threshold packed decay joint
    do
        python scripts/timescale.py "$W" "$L" "$NEW" "$seed" "$arm"
    done
done
for seed in 184 185
do
    for arm in reset packed packed_decay
    do
        python scripts/timescale_bank.py "$W" "$L" "$NEW" "$seed" "$arm"
    done
done
python scripts/timescale_results.py "$NEW" --verify "$NEW/verified"
```

Actual tuning launches split rates with --index. Verification checks
historical hashes, paired streams, actions, rates, optimizer ages,
restoration, threshold and gain traces. Two passes reproduced all five
core CSVs. The 39 scored runs comprise 12 tuning, 21 evaluation and
six forced-switch runs. verified/all-runs.csv has 1,713 entries
across heterogeneous studies. Use outcomes.csv, means.csv, layers.csv,
stress.csv and domains.csv separately. The local writing-kit.zip includes
raw records, audit scripts, figures and receipts.
