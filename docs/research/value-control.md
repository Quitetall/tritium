# What should history control in a ternary memory?

2026-12-30 UTC · Papers V, III and IV · Follow-up to
[initialization and valuation](evidence-value.md).
The strongest evidence favors checking whether an existing correction helps
on the incoming batch before overwriting a slot. Discounting the step by
historical value reduced trit changes. Its incremental quality benefit remains
unproven. Use the paired controls below before attributing a gain to history.

## V · Reuse, eviction and write intensity

Use reuse.svg, writes.svg and transfer.svg in that order. Report the
unweighted mean of final bits per byte (BPB, lower is better) across
eight domains. Retain separate panels. Each small panel has three shuffled
schedules on one frozen 1.16M base. The small router has two rank-20
ternary corrections for eight sources. The 33.5M transfer panel has two
rank-24 slots and one common schedule on two frozen bases.

Each stream concatenates three shuffled permutations of WikiText, Rust,
Python, documentation, manuals, headers, CMake and Vim syntax files.
Adjacent domains differ. Shuffle lengths 60, 62, …, 106 for 1,992 batches
or 28 through 51 for 948 on transfer. Each batch contains 512 target bytes.
The learner sees neither domain names nor boundaries. Compare the previous
24 batch histograms to the last four at total variation above .16.
After a change, reuse within .115 of a centroid, otherwise allocate if
possible. Clear the detection window on each event.

At a full miss and every eight batches, score both slots and the frozen
base on the incoming batch before updating. Count a shared probe once.
For active slot i, periodically update Vᵢ ← .8 Vᵢ + .2 max(0, Lalt − Lᵢ),
where Lalt is the best occupied alternative including the base, in nats.
Discount Vᵢ by dividing by 1 + steps since selection / 500 to get cost Cᵢ.
Evict the minimum cost with recency breaking ties. LRU uses only recency.
All arms pay periodic probe costs. These comparisons match sampled batches,
with different forward and backward counts.

**Reuse rule.** At a full miss, let g be the positive part of frozen
loss minus best existing slot loss. If g is positive, keep that slot,
adapt its centroid and write to it. Otherwise replace the victim at
full rate. On reuse, multiply rate 128 by .10 + .90 g/(g + .10 + Cbest).
The current-only arm drops Cbest from the denominator. The fixed arm
uses multiplier 1. Both keep historical eviction. The recency arm keeps
the historical denominator and chooses victims by LRU.

| Write policy | 151–153 | Recovery 159–161 | Fresh 162–164 |
|---|---:|---:|---:|
| LRU | 4.8145 | 4.5201 | 4.6405 |
| Historical eviction | 4.6774 | 4.6624 | 4.4133 |
| Reuse with history | 4.1533 | 4.0780 | 4.2845 |
| Fixed reuse | 4.1235 | — | 4.3196 |
| Current-only rate | 4.1264 | — | 4.2736 |
| Recency victim | 4.1470 | — | 4.2806 |
| BF16 rank 4 with historical eviction | 4.6726 | — | — |
| Risk-based merge | 4.6774 | — | — |
| Trial | 4.5543 | — | — |
| Joint | 4.2547 | — | — |
| Always reuse best at .15 | — | 4.3443 | — |
| Trial with restart | — | 4.2829 | — |
| Joint with restart | — | 4.3515 | — |

Values in tables are displayed to about four decimals. Dashes are untested.
The fixed, current-only and recency controls were added after inspecting
151–153. Keep the fresh test separate. On 162–164, historical rate control
averaged 563,103 transitions versus 1,039,710 with current-only rates.
A similar reduction occurred on 151–153 (509,431 vs 1,001,862). These
are changes in logical factor values. Packing still rewrites whole arrays.
The BF16 comparison changes both optimizer and control rule relative to
adaptive reuse. Test BF16 with the same reuse rule before claiming superiority.

**Read control.** Default reads use the nearest centroid based on eight
context windows. Also choose by minimum loss on those windows including
the frozen base. Score on the next 128 windows per domain (64 at 33M).
On 151–153 the latter read changes LRU to 4.4174, history to 4.4167 and
reuse with history to 4.0483. On 162–164 these reach 4.4188, 4.2413 and
4.0795. Routing contributes to the apparent gap. The detector found 65,
61 and 60 of 69 transitions within ten batches across the respective
small panels, with 7, 5 and 12 other events.

**Reversible writes.** Snapshot both packed slots, values, directory and
centroids before a full miss. After eight updates, require proposed loss
plus .05 times risk to beat the best old slot or base on the next unseen
training batch. On rejection restore the snapshot, clear active evidence
and suppress writes until the next event. This protects corrections
without saving examples. It does not recover the prior optimizer trajectory.
Trial accepted 6/69 and skipped 4,693/5,976 updates. Joint accepted 44/65
and skipped 1,479. Trial used 947 probe calls versus 803 for continuous
reuse, each scoring three alternatives. On 159–161, restarting on the
best restored slot at .15 rate after rejection avoided skipped steps.
Trial and joint restart accepted 1/62 and 34/57, respectively. Neither
matched continuous reuse.

**Merge.** Weight the victim by (Cv + .01)/(C₀ + C₁ + .02) during
effective-space recompression. Sum each cost times fractional squared
distortion capped at one. Merge only when that proxy is below the
cost of eviction. Joint first attempts helpful reuse, then considers
a merge and subjects the write to probation. The standalone proxy chose
only two merges on 151–153 and tied ordinary history at the endpoint.
This is too sparse to validate the proxy as an estimate of future loss.

| Transfer | Base 74 | Base 113 |
|---|---:|---:|
| LRU | 4.7377 | 4.6672 |
| Historical eviction | 4.8360 | 4.7662 |
| Reuse with history | 4.4846 | 4.4249 |
| Joint | 4.5580 | 4.4978 |

Reuse with history improved on LRU by .2531 and .2423 BPB. Loss-based
reads narrow those gaps to .0625 and .0429. The joint arm skipped
348 and 376 batches. Historical eviction alone hurt both bases.
These are two checkpoints on stream 154, with 155 denoting the second
checkpoint. Run fixed and current-only rates on more large-base orders
before attributing the gain to a particular rate law.

## III · How much signal reaches the factors?

Use factors.svg. Three slots, three domains, five stages alternating
WikiText → one code source → the other → the first → WikiText. Match
sampled bytes. Use 80 updates per stage on the small base and 24 at
33.5M. The standard correction is .5 BA / √(width × 24), with zero B
and random ternary A. Paired initialization gives neighboring columns
b, −b and rows a, a so the initial product stays zero. Use carry8 and
rate 128 except where specified. BF16 LoRA uses rank 4 and .003.

| Method | Small 145–147 | Small 156–158 | 33.5M 148–150 |
|---|---:|---:|---:|
| Zero B | 3.4270 | 3.3616 | 3.8693 |
| Paired | 3.4616 | — | 3.8525 |
| Factor RMS | 3.4689 | 3.3703 | 3.8902 |
| Learned gain | 3.5511 | — | 4.0663 |
| Progressive rank | 3.4781 | — | 3.9770 |
| Latent feedback | 5.2233 | — | 4.1639 |
| Combined | 4.5854 | — | 4.4138 |
| Block rounding feedback | 3.4336 | 3.3768 | — |
| BF16 | 3.3256 | 3.2921 | 3.7124 |

1. Learn one FP32 gain per projection and slot by subtracting twice
   its gradient and clipping to [.125, 2]. It worsened both panels.
2. Pairing opened both first-step gradient paths. At slot ages
   0, 1, 9, 29, 59 and 99 where reached, sum absolute adjacent A
   gradient row sums and divide by total absolute gradient. Paired
   ratios averaged .152 small and .051 large. In output space,
   ‖ΔB A + B ΔA‖² divided by the sum of the two individual squared
   norms averaged 1.007 and 1.001. Opposed gradients alone do not
   establish destructive cancellation. This diagnostic omits ΔB ΔA.
3. Factor RMS equalization uses the [previous clipped rule](evidence-value.md).
   Feeding half the signed carry back into the descent direction,
   capped at half the raw step, amplified transitions from 294k to
   2.38M on the small base. Existing carry already retains evidence.
   A follow-up instead retained just the clipped mean unfulfilled
   rounding step per 256 values in FP32, reset on activation. It did
   not improve either small mean.
4. Grow active rank from 4 by one every three slot updates to 24.
   Reserve all ranks and keep the denominator fixed. Short stages may
   never reach full rank. Combined uses growth, gain and latent feedback.

| Rate sweep 145–147 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| Zero B | 3.5951 | 3.5156 | 3.4717 | 3.4270 |
| Learned gain | 3.6616 | 3.5875 | 3.4994 | 3.5511 |
| Feedback | 4.6319 | 5.8721 | 5.0037 | 5.2233 |
| Combined | 4.4669 | 5.0411 | 4.9013 | 4.5854 |

The sweep followed the initial regressions. No rate rescued latent
feedback. These small studies reuse validation sources. Avoid claims
about unseen tasks, general learning dynamics or state of the art.

## IV · Memory, execution and performance

Budget includes a 28 × 256 ring of two-byte counts, FP32 centroids,
512 bytes of policy metadata allowance, persistent adapter tensors
and reservations. The small memory bank uses 241,536 bytes, 316,416
with merge scratch or 318,464 with rollback. Rank 24 with rollback
would exceed 360 KiB, so all small ternary memory arms use rank 20.
BF16 uses 256,608 bytes. Large transfer uses 2,339,328 or 3,115,520
with rollback under 3 MiB. These are logical budgets. Python objects,
diagnostic logs, temporary dense products, autograd and allocator costs
are separate. Peak RSS in outcomes.csv is a process high-water mark,
possibly inherited from earlier arms. CPU training throughput includes
routing and batch hashing, excludes final evaluation and ran under load.

[ADR 0206](../adr/0206-value-adapter.md) covers the opt-in Rust backend.
ResidentAdapter keeps a frozen FP32 matrix and two packed D2 slots.
It fuses the selected correction with projection and exposes input and
factor derivatives. The caller controls selection and updates. Resident
bytes exclude scratch. The default installation and dispatch stay unchanged.
Rebuilt SM75, SM80 and SM89 PTX matched the prior images byte for byte,
passed ABI checks and assembled. Two guarded SM89 tests passed on the
4090, including nonuniform 259 × 17 rank 4. No physical SM75 or SM80
qualification, full on-device optimizer or serving speedup follows.

**BLUT.** The scored runs used BLUT batch commands requesting one CPU
and 4 GiB apiece with workstation slots. The job ledger includes tests
and setup. Of 35 command receipts, 27 completed. Six initial panel jobs
had the wrong data path, one transfer wrapper lacked a variable and a
no-wait probe hit RAM admission. Corrected jobs succeeded. Separately,
ten native plans passed preview. Uncached small plan 20261230-173720-370572775
reran 27 cells on three nodes. After filling absent rank and skipped
fields from the protocol, only peak RSS and seconds differed. These
duplicates do not count toward sample size. BLUT marked custody restricted.
Keep receipts local. BLUT handles scheduling and replay. Tritium still
checks paired inputs, intervention semantics and quality.

**GPU timing.** Both BLUT benchmark previews succeeded. Explicit development
mode distinguishes the benchmark's own service and known idle control
processes. A live self-probe still blocked other jobs. Preserve strict
default qualification. All 141 strict probes had other GPU clients.
Free VRAM peaked at 21,514 MiB. No 150 tok/s Qwen4 or 800 tok/s BitNet
run qualified. Monitoring ended without evictions.

## Reproduction and writing ledger

Local A is /mnt/data/artifacts/Tritium/keep/value-control-1230.
Source base eca4b6dd, study commits a7da1140, 4c06ef07, ede7dea0 and
verifier 84cf35d9. Some launches preceded their commits. Use NAME.sh,
NAME.cmd, NAME.log and NAME.exit including launch hashes, plan.md
and the feedback, separate, recovery and ablation amendments. The
first Rust build lacked a path variable, a staging path changed under
the slot wrapper and the first Clippy pass required Debug. See
rustbuild2, rustv3, v3.cmd, adapter3.out, reproduce and clippy2 for
the corrected checks. tests3 ran 170 tests and 25 subtests successfully.

| Jobs | Scored runs |
|---|---:|
| factor145–150, rounding including fresh seeds | 63 |
| sweep145–147 | 36 |
| memory151–153 plus additional controls | 30 |
| recover159–161 and ablate162–164 | 36 |
| transfer154, transfer2 and adapt154–155 | 8 |

Use verified/outcomes.csv for per-domain scores, worst domain, moves
and overhead. decisions.csv retains 1,863 policy records. means.csv and
panels.json give panel statistics. all-runs.csv checks source hashes
across 1,546 heterogeneous records. Never average that index as one study.
The local writing-kit.zip contains scored raw records and figures.
Manifests omit source bytes. Checkpoints are separately retained under
expire and may age out.

Run the study scripts from the new revision. For rank_data only, use
the eca4b6dd source tree as working directory to reproduce the frozen
file list. Match all seven source manifests. The two new source families
hold out files by SHA-256 prefix modulo four equal to zero, deduplicating
within each family. W is the pinned WikiText Arrow directory. MODELS
contains base32.pt, mature.pt and base113.pt. NEW is an empty study
directory next to evidence-value-1230 for ledger reconstruction.
Use the Python environment recorded in the launch scripts.

```sh
python scripts/rank_data.py "$NEW/data"
python scripts/value_data.py "$NEW/data"
python scripts/control_data.py "$NEW/data"
for panel in small large rate16 rate32 rate64 memory fresh recovery ablation transfer
do
    python scripts/control_blut.py "$W" "$MODELS" "$NEW" "$panel" --run
done
python scripts/control_results.py "$NEW" "$NEW/verified"
```

Omit --run to preview. Recreate figures with A pointing at the verified
campaign and run figures.py. For the CUDA build use reproduce.sh and
v3.cmd as environment records, regenerating the normal images first.
Use scripts/control_benchmark.py with a pinned ready manifest, the
shared lock and a new output path. Only run under quiet admission.
