# Why did EAT-O change so few trits at 33.5M?

2026-12-30 UTC · Papers III and V · [Matched comparison](fair-reuse.md)

The larger base delivered smaller gradients per factor. The controller
also cleared the active optimizer buffer even when it selected the same
correction again. Preserving that buffer improved endpoint loss on all
four routed orders. The fresh paired comparison shows better acquisition
with almost unchanged forgetting. BF16 LoRA still led.

## V · Retain state only while the same correction stays active

Lead with repeat.svg and report the fresh orders separately. The initial
test used schedules 173–174 and the same 33.5M checkpoint as the previous
study. After inspecting those results, we froze a paired replication on
177–178, new orders and scoring windows on that same base. Each used
948 batches of 512 targets across eight domains with three visits each.
The controller has no domain or boundary labels. It estimates changes
from byte histograms and uses the earlier adaptive reuse policy.

Baseline clears state on every activation. Keep preserves the active
carry or the AdamW optimizer including moments and step counters only
when the same slot continues with the same factors. A slot switch or
replacement clears it, including when the index is recycled. This needs
no second buffer. The study code is opt-in. Production defaults are unchanged.

| Fresh comparison | 177 BPB | 178 BPB | Mean | At last exposure | Deterioration |
|---|---:|---:|---:|---:|---:|
| EAT-O reset | 4.9309 | 4.4856 | 4.7082 | 4.5811 | .1272 |
| EAT-O keep | 4.5702 | 4.1449 | 4.3575 | 4.2300 | .1276 |
| BF16 reset | 4.3065 | 4.0030 | 4.1548 | 3.8481 | .3066 |
| BF16 keep | 4.3076 | 3.9812 | 4.1444 | 3.8622 | .2822 |

BPB is mean bits per byte across eight domains, lower is better. Last
exposure scores each domain immediately after its final visit on the
same windows. Deterioration is final minus last. The EAT-O improvement
was .3507 BPB, versus .0104 for BF16. Both retained state 18 times on
177 and 19 times on 178. The gap fell from .5535 to .2132 BPB, a 61.5%
reduction on these two orders. The EAT-O transition fraction rose from
.002529% to .019944%. Alternative loss-based reads also favor keeping
state for EAT-O (4.2506 to 3.7946), with BF16 still ahead at 3.6217.
The methods see paired batches and use identical policy rules, with
their own loss-dependent actions. State retention can alter later routing.

Use rank 24 carry8 at 128 versus rank 4 BF16 AdamW at .003 with no weight
decay. Both retain the previous 3 MiB logical ceiling (2,339,328 and
2,081,504 bytes respectively). Use nearest-centroid reads, eight context
windows and 64 scoring windows per domain. Context begins at 640 for
replication and 256 for the initial panel. The prior guide describes
training data, source overlap risks and accounting. New window positions
do not guarantee novel text. No new rate selection or new pretraining
seeds. This is an exploratory paired intervention, not a population estimate.

## III · Separate scale, rank and schedule length

Use transitions.svg. Align order, sampled bytes and rank before comparing
model sizes. Long uses the same order with 60–106 batches per visit,
short uses 28–51. All rows below average 173 and 174. Changes count
factor transitions per active coordinate per step. Exclude replacements
and evidence writes. Mean absolute increment is in carry8 units before
rounding. Sub-unit includes zero gradients.

| Base and intervention | Changes | Changes/step | Increment | Sub-unit | Final BPB |
|---|---:|---:|---:|---:|---:|
| 1.16M rank 20 long | .20603% | 309 | 1.134 | 63.7% | 4.1833 |
| 1.16M rank 20 short | .15023% | 225 | 1.184 | 64.6% | 4.3371 |
| 1.16M rank 24 short | .12000% | 216 | .998 | 70.8% | 4.2671 |
| 33.5M rank 24 short | .003746% | 58 | .119 | 98.7% | 4.5068 |
| Large, full rate on reuse | .007192% | 111 | .187 | 97.2% | 4.4657 |
| Large, preserve active carry | .010760% | 167 | .134 | 98.4% | 4.2293 |
| Large, base rate 512 | .15370% | 2,380 | .866 | 84.0% | 4.5386 |

Shorter exposure and higher rank each reduce the observed transition
fraction on the small base. With both matched, a 32-fold difference
remains. Rank 24 has 179,712 active values on the small checkpoint and
1,548,288 on the large. Absolute transitions per step also fall. Width,
depth, training history and frozen model quality differ together.
Do not interpret this as an isolated width law.

**Mechanism.** The correction is .5 BA / √(width × rank). At zero B,
the initial gradient for A vanishes and the B gradient scales with the
output loss gradient times A transpose and this prefactor. The measured
first-step RMS over all factors falls from .000292 to .0000470 at matched
rank. Average per-step RMS falls from .000139 to .0000284. Mean applied
rates are similar (94.24 and 91.92). This implicates signal magnitude
before the controller has had time to reset anything. Further layerwise
analysis is needed to separate the prefactor from upstream gradients.

Carry8 subtracts a stochastically rounded 128 × rate × gradient from
128 × trit plus signed residual. It clips to ±255 and emits a nonzero
trit at magnitude 64. Smaller increments can accumulate. They do not
all round to zero. Signed increments may cancel. The average absolute
post-step residual on the large base rose from 1.74 to 4.72 with
preservation, at similar effective rates (91.92 vs 91.38). The share at
absolute residual ≥48 rose from .134% to .696%. This is a residual
diagnostic, not a transition probability. Increasing rate fourfold
instead produced 41 times as many changes and slightly worse mean BPB.

### Single-source control

Use reset.svg. Remove routing, train one rank-24 correction on the same
128 sampled Rust batches at both scales and evaluate on Rust windows
512–575. Each pair shares initialization and rounding stream. Compare
clearing evidence after each 32-step block with continuous accumulation.
At rate 128 the first 32 traces and scores matched exactly in all pairs.
The larger model started at 7.7374 BPB.

| Width | Rate | Reset interval | 175 | 176 | Mean BPB |
|---|---:|---|---:|---:|---:|
| 208 | 32 | 32 | 4.8403 | 4.7226 | 4.7814 |
| 208 | 128 | 32 | 4.1460 | 4.5574 | 4.3517 |
| 208 | 128 | never | 4.2025 | 4.0513 | 4.1269 |
| 208 | 512 | 32 | 5.1773 | 5.2021 | 5.1897 |
| 768 | 128 | 32 | 4.5191 | 4.4649 | 4.4920 |
| 768 | 128 | never | 4.1967 | 4.1204 | 4.1586 |
| 768 | 256 | 32 | 4.2427 | 4.1970 | 4.2199 |
| 768 | 512 | 32 | 5.0636 | 5.3996 | 5.2316 |
| 768 | 512 | never | 5.6377 | 3.5854 | 4.6116 |
| 768 | 1024 | 32 | 4.7947 | 4.9666 | 4.8807 |

At rate 128 the larger base improved on both seeds without resets.
The small base regressed on 175. At 512 with resets the larger base
spiked to 9.82 and 11.34 at intermediate evaluations. Report the
unstable continuous 512 pair together. Do not select the best seed.

## Evidence ledger and reproduction

A is /mnt/data/artifacts/Tritium/keep/scale-probe-1230. Base 2ae669ee.
Initial training 25699c9c, first verifier b06562b7, replication dccf8595,
final verifier fd499e3a. See plan.md and replication.md for sequencing,
NAME.sh, NAME.cmd, NAME.log and NAME.exit for invocation, environment,
hashes and status. Launches used BLUT batch, one CPU and 4 GiB per
job on i9-14900K, CPU PyTorch. All 24 jobs succeeded including two
test invocations. Final suite passed 65 tests. All 165 strict GPU probes
had other clients. No 4090 timing qualified. Monitoring ended.

Rebuild seven source manifests per the prior guide. W is the pinned
WikiText Arrow folder. B and L are base32.pt and mature.pt. Use a
fresh sibling of fair-reuse-1230 with data and empty runs directories.
Use bounded workstation slots for each command.

```sh
for seed in 173 174
do
    python scripts/scale_probe.py "$W" "$L" "$NEW" "$seed" base keep fixed boost
    python scripts/scale_probe.py "$W" "$B" "$NEW" "$seed" small rank20 long
done
for seed in 175 176
do
    python scripts/scale_probe.py "$W" "$B" "$NEW" "$seed" 208
    python scripts/scale_probe.py "$W" "$L" "$NEW" "$seed" 768
done
for seed in 177 178
do
    for method in eat24 bf4
    do
        for policy in reset keep
        do
            python scripts/scale_repeat.py "$W" "$L" "$NEW" "$seed" "$method" "$policy"
        done
    done
done
python scripts/scale_results.py "$NEW" "$NEW/verified"
```

The verifier checks receipts, rates, optimizer age, activation decisions,
paired streams and hashes. Both baseline replays matched every previously
recorded field except elapsed seconds. Count 42 executions (14 routed,
20 Rust, 8 replication), 40 new cells and 1,674 total ledger entries.
Two verification passes reproduced all four result CSVs byte for byte.
Use verified/outcomes.csv and means.csv for the initial panels and
repeat.csv for replication. writing-kit.zip includes both replays,
the ledger, raw records and figures. Next isolate per-layer evidence
scaling on new tuning orders while keeping same-slot state for both methods.
