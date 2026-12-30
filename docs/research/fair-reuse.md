# Does EAT-O outperform BF16 LoRA with the same memory controller?

2026-12-30 UTC · Papers III and V · [Prior controller study](value-control.md)

**BF16 LoRA had lower endpoint loss with adaptive reuse.** On the small
base, EAT-O won under LRU and lost when both methods could reuse a helpful
slot. The earlier comparison against BF16 with historical eviction cannot
establish optimizer superiority. Both methods benefited from reuse.

## Paper V · Cross the method with the policy

Use paired.svg. The primary contrast is rank-20 EAT-O minus rank-4
BF16 LoRA on the frozen 1.16M base. Lower bits per byte (BPB) is better.
Means weight all eight domains equally, then weight all six schedules
equally. The frozen reference scored 6.5780. Seed is the unit of comparison.

| Policy | EAT-O | BF16 | Mean difference | Median difference | Lower EAT-O |
|---|---:|---:|---:|---:|---:|
| LRU | 4.6993 | 4.7386 | −.0393 | −.1006 | 5/6 |
| Helpful reuse, fixed rate | 4.2856 | 4.1083 | +.1773 | +.1125 | 1/6 |
| Helpful reuse, historical rate | 4.2726 | 4.1378 | +.1347 | +.0768 | 1/6 |

Adaptive differences in order 167–172 were +.1069, +.0023, −.0024,
+.4995, +.1553 and +.0467. The near ties and the large effect on 170
matter. BF16 also led with the alternative read rule (3.9367 vs 4.0585).
The six orders reuse one base and source collection. No population-level
significance claim. Fixed and LRU controls use rates tuned for adaptive
reuse, so these are within-rate interventions, not best-policy searches.

### Retention and acquisition

Use retention.svg. For each domain score the same windows right after
its last training stage and again at the end. Report final minus last.
Positive means deterioration. The last domain contributes zero. This
includes routing changes and any generalization from intervening stages.

| Policy | EAT-O last | EAT-O change | BF16 last | BF16 change |
|---|---:|---:|---:|---:|
| LRU | 4.1176 | +.5817 | 4.3268 | +.4118 |
| Fixed | 3.9950 | +.2906 | 3.9625 | +.1458 |
| Adaptive | 4.0750 | +.1975 | 4.0192 | +.1186 |
| 33.5M adaptive | 4.4617 | +.0451 | 3.7814 | +.1620 |

Historical rate control reduced deterioration for both small methods
relative to fixed reuse. EAT-O improved final loss by .0130 while BF16
worsened by .0295. Weaker acquisition can leave less to forget. This is
particularly visible at 33.5M. Compare absolute final quality alongside
retention for every claim.

## Paper III · Holding rank or memory approximately constant

| Adaptive arm | Logical bytes | BPB | Changed values per active step |
|---|---:|---:|---:|
| EAT-O 4 | 61,824 | 4.3239 | 0.5199% |
| BF16 4 | 256,608 | 4.1378 | 69.8665% |
| EAT-O 20 | 241,536 | 4.2726 | 0.2194% |
| EAT-O 28 | 331,392 | 4.3515 | 0.4849% |
| BF16 5 | 316,512 | 4.0763 | 76.9203% |
| 33.5M EAT-O 24 | 2,339,328 | 4.5068 | 0.0037% |
| 33.5M BF16 4 | 2,081,504 | 3.9434 | 86.7915% |

At equal rank the small EAT-O bank used 75.9% fewer persistent bytes
and gave up .1860 BPB. At the largest supported ranks under 360 KiB
the deficit was .2752. EAT-O requires whole blocks of 256 factors.
BF16 does not and the layout check now allows rank 5. Under 3 MiB
the 33.5M transfer comparison uses prior ranks and default rates
128 and .003, two orders 173–174 on base 74, 948 batches each.
The differences were +.6404 and +.4865 against a frozen score of
6.2827. This is a default-rate transfer check, with no large-model tuning.

Count numerical changes to active factor values before and after each
optimizer step, excluding initialization, resets, evidence and moments.
Primary adaptive means were 654,643 and 41,685,422. One trit transition
and one BF16 change have different magnitudes. Neither number measures
physical stores. EAT-O repacks arrays even for unchanged factors.
The very low large-base transition rate warrants a gradient scale
and evidence accumulation study before inferring superior stability.

### Protocol and residual confounds

Use two slots, identical anonymous detector, probes every eight batches
and on full misses, same initial zero correction, same frozen weights,
same 512 target bytes per batch, identical update count and stage lengths.
Both use the [previous rules](value-control.md) for LRU, fixed or adaptive
reuse. The adaptive rule applies the actual rate multiplier to AdamW
parameter groups as well as carry8. Both discard active optimizer state
on router activation. Each makes its own decisions from its own losses.
Probe counts can differ. Compare the entire adapter methods. EAT-O uses
random ternary A and scaled FP32 products. LoRA uses Kaiming A, BF16
products, parameters and AdamW moments with zero weight decay. Each
uses zero B. The optimizer, arithmetic, initialization and scale vary.
A pure optimizer effect cannot be isolated from this comparison.

For F factor values per slot, the directory allowance is 16,896 bytes.
Add 1.5F bytes for two packed trit slots and active int8 evidence,
or 8F + 32 × depth bytes for BF16 slots, active moments and counters.
Training activations, frozen base, gradients, diagnostic clones and host
overhead are outside this persistent budget. Shared CPU timings include
instrumentation and exclude evaluation. Avoid speed or energy claims.

### Tuning and data audit

Each small configuration received two tuning schedules 165–166, three
rates and 1,992 batches per run. Minimize mean final centroid-read BPB.
Columns correspond to 64, 128, 256 for EAT-O or .0015, .003, .006 for BF16.

| Configuration | Low | Middle | High | Selected |
|---|---:|---:|---:|---:|
| EAT-O 4 | 4.1261 | 5.9551 | 6.4497 | 64 |
| EAT-O 20 | 4.3038 | 4.0382 | 5.0841 | 128 |
| EAT-O 28 | 4.3225 | 4.1925 | 4.1556 | 256 |
| BF16 4 | 3.9175 | 4.0877 | 4.1172 | .0015 |
| BF16 5 | 4.0960 | 4.0616 | 4.1143 | .003 |

Three winners are at boundaries. Search wider on new tuning schedules
before claiming optimality. The plan was fixed before training. Small
evaluation used disjoint positions and schedules, with the same domains
as tuning. Use eight context windows at offset 0 for tuning or 256 for
evaluation, then score 128 windows (64 at 33.5M). Default read picks
nearest centroid. Alternative read minimizes context loss including
the frozen model. Repeated evaluation never controls the updates.

Post hoc audit of full 65-byte windows found no exact evaluation matches
to tuning windows. Ten of 1,024 small evaluation windows appeared in
adaptation text (Rust 1, docs 2, manuals 2, CMake 5). Restricting scoring
to WikiText, Python, headers and Vim gave 4.0388 vs 3.8980 small and
4.1902 vs 3.6415 large. BF16 led all eight paired comparisons in this
sensitivity check. Training still used all domains. This scan cannot
exclude partial matches, pretraining overlap or reuse by earlier studies.

## Reproduction ledger

Local A is /mnt/data/artifacts/Tritium/keep/fair-reuse-1230.
Base revision d7d20288, training abe3e7e1, verifier and tests 9ff9cb82.
Use plan.md, rates.json, NAME.sh, NAME.cmd, NAME.log, NAME.exit and
verified/blut.csv for exact inputs, BLUT IDs, source hashes and launch
environment. All 16 BLUT jobs completed, including audit and 60 targeted
tests. CPU PyTorch on i9-14900K, one thread per training process.
All 67 GPU monitoring samples had other clients. No qualifying 4090
timing, no Qwen4 or BitNet throughput claim. Monitoring ended.

Recreate seven file manifests as in the prior guide with eca4b6dd
as the source tree. W is the pinned WikiText Arrow directory, B is
base32.pt and L is mature.pt. Use a fresh sibling of value-control-1230
with data and empty runs directories. The verification step needs the
prior campaign and archived sources. Run in bounded workstation slots.

```sh
for i in 165 166
do
    python scripts/fair_reuse.py "$W" "$B" "$NEW" "$i"
done
python scripts/fair_results.py "$NEW"
for i in 167 168 169 170 171 172
do
    python scripts/fair_reuse.py "$W" "$B" "$NEW" "$i"
done
for i in 173 174
do
    python scripts/fair_reuse.py "$W" "$L" "$NEW" "$i"
done
python scripts/fair_results.py "$NEW" --verify "$NEW/verified"
```

Launchers split tuning by arm. The 88 unique cells consist of 30 tuning,
54 small evaluation and four large transfers. Verification checked stream
hashes, schedules, detection traces, rate selection, probes, actions,
budgets and endpoint consistency. Rebuilding the four main CSVs produced
identical bytes. See verified/paired.csv for 32 differences, domains.csv
for per-source scores, means.csv and outcomes.csv for aggregates and
all-runs.csv for 1,634 heterogeneous records. Keep tuning rows separate.
Local writing-kit.zip includes the scored JSON, figures and audit scripts.
The strongest next control is a matched search on large bases, followed
by equal-rank factor scaling and evidence-reset ablations on fresh sources.
