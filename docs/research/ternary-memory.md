# Persistent ternary memory under a fixed adaptation budget

## Writing order for Papers V, III and IV

Lead with the controlled contrast between a shared correction and a
bank of corrections on the **same frozen base**. Show the known-domain
LoRA bank alongside the known-domain ternary bank. Then show automatic
routing, including the eviction failure. End with the independent 33M
replication. These results support protecting useful corrections across
unrelated updates. They do not establish a general advantage for ternary
storage over low-rank adaptation.

This follows [joint plasticity](joint-plasticity.md). The earlier work
detected shifts in an unsegmented stream. Here **stage boundaries are
provided** to every bank. The automatic router receives no domain ID for
its decision. It gets a short context at the start of each stage. A
future experiment must connect detection and routing before claiming
autonomous continual learning.

## V · What survives when another domain is learned?

Start from the frozen 1,161,312-parameter WikiText-2 byte model. For odd
seeds train on prose, Rust, Python, Rust and prose. Swap Rust and Python
for even seeds. Use 100 updates per stage, eight windows of 64 targets
per update. The same batch bytes are verified across paired policies.
Seeds 103–105 are the main small panel, 110–112 a follow-up. Use mean
final bits per byte across equally weighted domains as the primary score
(lower is better). Evaluate all three at every boundary.

Define an absence as the interval between finishing a domain and the
next time it is trained, or the end of the run if never revisited. Skip
empty intervals. The **absence gap** is BPB just before relearning minus
BPB at departure, averaged over absences within a run and then seeds.
A positive gap measures forgetting and a negative gap can reflect
transfer or a routing change. The worst-domain number is the mean across
seeds of the maximum domain BPB in each run. For a labeled bank with
unchanged inactive tensors, exact zero gap is expected by construction.
A zero gap does not establish successful acquisition.

### Figure 1 · Three ceilings on one base

Use budget.svg. Each column reports mean final BPB for the same three
adaptation seeds. Shared LoRA and shared ternary each use one correction.
Labeled banks use the true domain to select one of three corrections.
Automatic uses a byte histogram from the first batch.

| Ceiling | Shared ternary | Shared BF16 LoRA | Automatic ternary | Labeled ternary | Labeled LoRA |
|---|---:|---:|---:|---:|---:|
| 90 KiB | 4.66398 | 4.53750 | 3.60565 | 3.58094 | 3.31151 |
| 180 KiB | 4.42687 | 4.74101 | 3.34282 | 3.29995 | 3.24041 |
| 360 KiB | 4.41277 | 4.75428 | 3.24081 | 3.18268 | 3.21935 |

The labeled ternary bank beat the labeled LoRA bank on all three pairs
at 360 KiB. LoRA won at both smaller ceilings. The automatic bank at
360 KiB trailed labeled LoRA by .02146 BPB. The budgets are upper
bounds, not exact byte matches. For 90/180/360 KiB the labeled ternary
banks used 91,792/184,000/368,416 bytes. The labeled LoRA banks used
75,104/149,984/299,744 bytes. The next integer rank would exceed the
cap. Fixed seed comparisons under different caps change capacity too.

### Figure 2 · Retrieval, isolation and revisits

Use recall.svg for a seed-level trajectory and report the means here.
The baseline carry rate is 1024 except for the independently selected
shared rate 256 in the preceding table. In the three-slot bank at
360 KiB the correction covers 808 blocks of 256 positions. The
single-slot matched control uses exactly those positions, the same
initial block permutation, but only 262,944 bytes.

| 360 KiB, seeds 103–105 | Final mean | Absence gap | Worst domain |
|---|---:|---:|---:|
| Shared, full budget, 1024 | 5.03062 | 1.65411 | 6.3421 |
| Shared, matched positions | 5.12246 | 1.67909 | 6.5019 |
| Shared, tuned 256 | 4.41277 | 1.00065 | 5.4257 |
| Reset shared at every stage | 6.45346 | 2.72351 | 8.5063 |
| Automatic bank | 3.24081 | .06376 | 3.6443 |
| Labeled bank, clear slot on arrival | 3.22731 | 0 | 3.4985 |
| Labeled bank, retain on arrival | 3.18268 | 0 | 3.4612 |
| Labeled LoRA bank | 3.21935 | 0 | 3.4942 |
| Shared LoRA, reset moments | 4.97698 | 1.48727 | 6.2699 |

The clearing control protects a slot while absent, then discards it
immediately before relearning. Retaining that slot improved the final
score by .04463 BPB. Most of the gain over the shared correction comes
from isolation. Do not attribute it entirely to warm starts.

For nine stages, append the last four stages once and keep the same
budget. Means were 5.00842 for shared carry at 1024, 3.26634 for the
automatic bank and 3.11669 for known-domain retrieval. The latter
improved from 3.18268. The automatic bank lost ground and evicted one
slot across three runs. On the five-stage follow-up seeds 110–112,
shared, automatic, labeled ternary and labeled LoRA gave 4.98018,
3.23879, 3.18699 and 3.23371. Grouping both code streams under one
known code ID gave 3.18627.

### Routing and memory pressure

A slot stores an average of normalized context byte histograms. Assign
to the nearest occupied slot by total variation. If the distance exceeds
the threshold at training time, take an empty slot or evict the least
recently trained one and clear it. Evaluation chooses the nearest
occupied slot without writing. Its context is eight separate, unscored
windows. No replay corpus is stored. The long-context variant previews
eight upcoming training batches from a cloned sampler. It consumes the
same training stream, with more lookahead. The pair sketch hashes
adjacent bytes into 256 bins. It costs the same centroid storage.

| Seeds 103–105 and 110–112, 360 KiB | Slots | Threshold | Mean | Gap | Evictions/run |
|---|---:|---:|---:|---:|---:|
| Eight batches | 3 | .20 | 3.19909 | .05706 | 0 |
| Adjacent-byte sketch | 3 | .20 | 3.20480 | .04493 | 0 |
| Eight batches | 2 | .20 | 3.18524 | .05840 | 0 |
| Eight batches | 3 | .10 | 3.21142 | −.01032 | 0 |
| Eight batches | 2 | .10 | 3.26445 | .22297 | 2 |

With two slots at .20, every run used one for prose and one for both
code domains. This increased the active count to 944 blocks. The .10
threshold forced two evictions per run. A separate one-batch two-slot
control on 103–105 gave 3.23868, a .24739 gap and 1.67 evictions per
run. The router can select a different correction for unchanged text
even if the original bytes remain intact. Do not equate byte preservation
with successful recall.

## III · Transfer to larger frozen transformers

### Figure 3 · Replicate on an independent base

Use scale.svg. Each comparison uses a fixed 3 MiB adaptation ceiling,
64 scored windows per domain and the original five-stage sequence.
Small-model rows here use 360 KiB and are only matched on stream and
horizon. Labeled ternary and LoRA banks both get the correct domain ID.
The automatic column uses one training batch and threshold .20.

| Model and base seed | Updates/stage | Shared ternary | Auto bank | Labeled bank | Labeled LoRA |
|---|---:|---:|---:|---:|---:|
| 1.16M, 32 | 24 | 4.34407 | 3.76699 | 3.58868 | — |
| 33.5M, 74 | 24 | 4.09741 | 4.16875 | 4.13313 | 3.52374 |
| 33.5M, 74 | 100 | 4.02005 | 3.67366 | 3.67238 | 3.19256 |
| 33.5M, 113 | 24 | 4.01659 | 4.00971 | 4.07573 | 3.49869 |
| 33.5M, 113 | 100 | 3.94113 | 3.64818 | 3.61236 | 3.20273 |
| 67.7M, 114 | 24 | 4.60789 | 4.66980 | 4.75601 | 3.89374 |

Base 74 and the small bridge use adaptation seeds 106–108. Bases 113
and 114 each use one adaptation seed, 115. No general scaling law
follows. The 33M labeled bank beat shared carry after 100 updates per
stage on both bases, but lost at 24. Labeled LoRA beat both at both
horizons. The 67M model is an undertrained feasibility pilot. The same
6,952 blocks cover 5.39% of 33M projection coordinates and only 2.65%
at 67M, versus 19.92% at 1.16M and 360 KiB. Model size, budget density,
pretraining quality and domain order can all affect the comparison.

At 24 steps on base 74, the matched-position shared control gave
4.15653, the eight-batch automatic bank 4.13011 and the shared 256
control 5.47862. Shared rank-8 LoRA gave 4.75840 versus 4.63812 in the
small bridge. At 100 steps on base 74, automatic two-slot carry gave
3.65494 and labeled prose/code grouping 3.63615. The latter preserved
prose well but trailed labeled LoRA on all three seeds.

**Tuning and limits.** Small train-tail pilots used seed 109, 40 updates
per stage and the last tenth of each adaptation stream for evaluation.
Use the lowest unweighted mean at each ceiling. Carry compared 256
and 1024, selecting 256 for shared and 1024 for automatic. Reuse the
latter for labeled. Shared BF16 LoRA ranks 2/4/8 selected .001 on a
.001/.003/.01 grid. Labeled ranks 1/2/4 selected .01. Both optima
are at grid boundaries. LoRA uses native BF16 factors and moments on
QKV, output, expansion and contraction, zero weight decay and alpha
equal to rank. Labeled banks allocate three factor sets with one live
optimizer reset at each stage. Ternary evidence is also reset at each
stage. The main shared LoRA control retains moments. Larger models
use fixed .003 for LoRA and 1024 for carry, without a large-model sweep.
Rank 4 fits at 33M and rank 3 at 67M. No equal-compute or SOTA claim.

**Pretraining.** STE, projection rate 800, shared AdamW .003, four CPU
threads. The independent 33,495,808-parameter model reached 2.89665
after 2,000 steps with 716,576 endpoint trits changed. The 67,733,760-
parameter model reached 3.52285 after 500 steps with 69,190 changes.
Use separate, hash-bound single-thread references for adaptation, as
in [the prior guide](adaptive-evidence.md). Full validation BPB from
pretraining differs from the panel BPB on smaller window subsets.

## IV · Storage, restoration and admission

For S slots and K selected blocks of 256 positions, store one shared
sorted int32 ID per block, 64 D2 bytes per block per slot, a single
signed-byte residual per active coordinate and one 256-bin FP32 centroid
per slot. The fixed-length image costs exactly

```
128 + 1024 S + K (260 + 64 S) bytes
```

The 128-byte header includes the base digest, integrity digest, policy,
seed, threshold, allocation, clock, visit counts and last use. The
three-slot images hold 808 blocks in 368,416 bytes and 6,952 blocks in
3,145,504 bytes. The correction is added at half amplitude before
scaling by inverse square root of width. Combined effective values can
have more than three levels. Each inactive slot remains byte-identical
during updates elsewhere. New evidence begins at zero. These files
persist adapter memory and routing, not a complete process or sampler
resume. TMB1 is a local research layout, not a production format.

Serialize and reload after each stage, then separately encode and
decode all 18 small and 12 large primary carry banks. Require equality
of every stored tensor and metadata field. In a fresh Python process,
reconstruct the original frozen model, route each held-out context and
compare final scores exactly. All 30 files passed. See images.log and
recall208.jsonl / recall768.jsonl. This covers the primary panels only.

The cap covers persistent adaptation tensors plus metadata, not the
base, gradients, temporary unpacked projections, training data, Python
objects or allocator. LoRA accounting includes factor and moment bytes,
FP32 step counters and the same metadata allowance. The labeled 33M
LoRA bank used 2,580,832 bytes. The 67M bank used 2,949,504. The actual
mean process peak for 360 KiB automatic runs was 865.7 MiB in the budget
panel. The 33M automatic 100-step runs averaged 1,727.9 MiB. These CPU
measurements demonstrate why adapter size and peak process memory need
separate reporting.

All 266 scheduled 4090 probes reported foreign clients. No benchmark
was admitted and the watcher exited. The Qwen4 150 and BitNet 800 tok/s
targets remain open under [the existing admission gate](frontier-systems.md).

## Reproduction ledger · 2026-12-29 to 30 UTC

Use A = `/mnt/data/artifacts/Tritium/keep/ternary-memory-1230`.
Source starts at 06cf3c0c, with the experiment changes in d08371a2,
43d46896, 0281a620, 4a240756 and 90e20312. Launches include working
edits before their commits. NAME.sh, NAME.log and NAME.exit identify
the commands, launch revisions, available source hashes and exit
statuses. The extra108 queue was stopped before dispatch and rerun as
extra108b in an available slot. The incomplete inventory check refused
the unfinished extra panel. Final verification includes all cells.

Inputs are the previous WikiText-2 train suffix and validation windows,
the [previous Rust split](plasticity-frontier.md) and Python from
crates/tritium-py/python/tritium for training and scripts/tests for
evaluation. The Python generator skips memory-study tests and exact
duplicates. The two code languages share a repository. Syntax and near
duplicates limit independence. Context windows 0–7 are never scored.
The next 512 or 64 windows are fixed for each protocol. These are
reused development data. Score byte prediction, not programming ability.
Single-thread adaptation used PyTorch 2.11.0+cu130 on an i9-14900K.
Batch, rounding and block generators use seed offsets 800, 900 and 1000.

| Launch groups | Rows | Purpose |
|---|---:|---|
| pilot, tune, controls, lowrank | 33 pilots | Train-only rates |
| small, controls | 24 | Main comparison and LoRA controls |
| budget, lowrank | 42 | Three ceilings, includes six exact repeats |
| stress | 12 | Two slots and nine-stage revisit |
| router, longlora, strict, pressure | 45 | Context, thresholds, repeat and grouping |
| bridge | 12 | Matched short schedule |
| big106–108, extra106–108b | 24 | Primary large short schedule |
| long106–108, longlora | 18 | Primary large long schedule |
| rep113p0/p1, rep114p0/p1 | 12 | Independent base and larger pilot |
| Total | 222 | 189 evaluation rows plus 33 tuning rows |

Read plan.md and the budget, controls, scale, horizon, lora, pressure
and replication addenda for the order of follow-ups. The master index
has 952 rows including earlier studies. Six repeated 360 KiB ternary
trajectories were checked exactly. Do not treat them as independent.
The complete per-run and stage files are verified/outcomes.csv and
verified/stages.csv. The final table generator checks inventory, caps,
pilot choices, paired batch hashes, evaluation scores and saved-bank
receipts. The automatic router's domain assignments can be inspected
in stages.csv. Domain IDs 0, 1 and 2 mean prose, Rust and Python.

Example commands from the checkout. W is the cached WikiText Arrow
directory, B is base32.pt, NEW is a new directory and A is the archived
run. For a training replay use the recorded source revision and compare
the regenerated code manifest to data/*/sources.json before running.
The index command needs the earlier campaign folders beside A.

```sh
mkdir -p "$NEW/banks"
python scripts/memory_data.py "$NEW/data"
python scripts/ternary_memory.py "$W" "$B" "$NEW/data" 103 auto \
  --steps 100 --rate 1024 --save "$NEW/banks/small-103-auto.pt"
python scripts/memory_image.py "$NEW/banks"
python scripts/memory_scale.py "$W" "$NEW/base113.pt" 113
python scripts/memory_scale.py "$W" "$NEW/base113.pt" 113 --reference
python scripts/memory_results.py "$A"
python scripts/memory_index.py "$A" "$NEW/verified"
```

The next discriminating experiment is an automatic LoRA bank with the
same router, preview and eviction policy as ternary memory. Equalize
active coordinate coverage as a separate control. Repeat on unknown
boundaries and held-out repositories before claiming generalization.
