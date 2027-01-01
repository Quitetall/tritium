# Paper IV · How much does a warm prefix hide?

Follow [the ring experiments](qwen4-ring-2027-01-01.md) and
[ADR 0212](../adr/0212-qwen4-feedback.md). Local development checks
on RTX 4090, Qwen4 35B A3B P2 + Q8 with B3 embeddings. Evidence lives
in Tritium/keep/q4-feedback under the artifact root. Set A to that
directory and B to its sibling qwen-ring-0101. Each job records its
launcher, log and exit code. Inspect each arm's exit inside the logs.
Use python -B "$A/results.py" cases vcases to reduce the traces.
Early builds used working changes over 170aef01 (committed in b9e41388)
and b9e41388 (committed in 8b8a6949). Binary hashes are in the arm logs.

## Method

Run the ignored feedback_parity test with qwen4-long. The short prompt
is [760, 6511, 314, 9338, 369]. Text uses the first 256 tokens of the
engine contract. Each arm generates 128 greedy tokens per prompt without
EOS stopping. Time 127 decisions after prefill. The exhaustive reference
first downloads logits and takes the CPU argmax. This warms the exact
future embedding rows before the two host feedback trials. Check all
IDs and the hash of the next full logit row after consuming the last ID.
The test also exercises reset and the transition back to CPU feedback.
These development timings are sensitive to cache residency and concurrent
stress jobs. They cannot qualify a target or establish a speedup over
another engine.

## Table N · Compressed head and four-stream fusion

Run cases.sh. Each row below is a separate load. Rates are generated
tokens per second with warmed lookup rows. Count BF16 rows on another
16 decisions per prompt outside timing.

| Arm | Short trials | Text trials | Mean BF16 rows short / text |
|---|---|---|---|
| Exhaustive | 158.23, 157.59 | 147.05, 146.93 | 248320 / 248320 |
| Previous INT8 | 147.15, 147.28 | 136.32, 136.55 | 3.31 / 5.88 |
| L1 and L2 | 146.37, 145.55 | 135.80, 135.22 | 3.19 / 5.00 |
| Four-stream fusion | 159.23, 159.02 | 145.75, 146.31 | 248320 / 248320 |

Every row matched both reference ID arrays and continuation hashes.
The prior screen already skips almost every row. Decreasing the survivor
count buys very little. The second implementation shares activation
norms across eight warps and loads four codes per lane. Keep the full
BF16 head for fallback. The compressed pass adds 508559360 code bytes,
2979840 metadata bytes and scratch, so it increases resident memory.

Run python -B scripts/qwen4-screen-check.py. The first CPU fixture divided
by zero on a zero row. Applying the device's unit scale for zero rows
fixed the fixture. Both scalar and vector checks preserved 96 winners
and enclosed all 12288 sampled scores, including ties. Wide and combined
bounds refined 3050 and 2455 rows. This synthetic result exaggerates
the practical opportunity. It cannot prove universal equivalence.

## Table O · Expert scheduling and longer context

Run the cache_logits arms qsa, group and tile in cases.sh. Reserve
131072 positions with elastic FP16 KV. Use Rust and prose prompts
at 2049 and 4097, 32 predictions each. All four full-logit hashes
matched for each of the occupancy-based grouping and four-value QSA
variants. The first adapts to chunk size and expected expert occupancy,
without observing per-expert load. The second preserves accumulation order
while exposing independent loads. Capacity differs from actual prompt
length. Longer populated contexts and isolated phase timings remain open.

### Table P · Change the memory access pattern

Run vcases.sh with the 8b8a6949 device sources. Vectorized screening
ran before the fresh control. Order is a confound. Same two prompts,
same fallback counts as the tighter scalar path and all IDs and tail
hashes matched. Mean warm rates improved 5.26% and 4.19% relative to
the control. This is the strongest candidate for a longer randomized
comparison. The experiment changed both norm sharing and code loads,
so it cannot assign the improvement to either change alone.

| Pass | Short | Text |
|---|---|---|
| Vectorized screening | 167.48, 167.46 | 153.37, 152.28 |
| Exhaustive | 159.13, 159.06 | 146.54, 146.83 |

## Figure P · Device feedback

The graph consumes its own predicted IDs and computes the PLE hash and
B3 decoding. The host submits graph launches. Each trial returns after
one step and resumes for another 126 in one chunk. IDs, raw two-token
history, KV cursor and recurrent state must remain usable by ordinary
host decode. The check compares the full continuation logit hash and
all 128 IDs. The mapped B3 snapshot requires 8960200704 pinned host
bytes and the device BF16 input embedding requires 1017118720 bytes.
The large snapshot is an experimental tradeoff, especially under host
memory pressure.

In cases.sh the first feedback setup took 8.73 s. Device steps ran at
159.93, 159.93 and 147.32, 147.12 tok/s versus host 160.27, 160.24 and
147.44, 147.38. The combined scalar screen, four-stream kernel and
feedback graph took 4.90 s to prepare feedback and ran at 146.60,
146.69 and 136.13, 136.03 versus 145.65, 146.45 and 135.57, 136.07.
Every continuation passed. Removing round trips barely changed the
warm path. Measure the first generation separately before deciding
whether the extra memory pays for itself.

Run vcases.sh to compare the final vectorized version. The feedback-only
and combined configurations took 8.93 and 6.84 seconds respectively to
prepare feedback. The following rates exclude setup and prefill.

| Path | Short host | Short device | Text host | Text device |
|---|---|---|---|---|
| Feedback only | 159.61, 159.13 | 159.84, 159.82 | 146.82, 146.58 | 147.28, 147.09 |
| Vector head + fusion + feedback | 166.03, 165.21 | 166.33, 166.41 | 152.41, 152.59 | 152.72, 152.81 |

### Change which path sees the sequence first

Run coldruns.sh, test source f355f568. Each order uses a new process.
Both load the entire mapped table before decode. The host row cache
starts unwarmed for the short prompt, but the OS page cache can be warm.
Text follows short. No system caches were flushed. Entries in each cell
are in execution order. Full logits are checked last.

| Order | Setup seconds | Short | Text |
|---|---:|---|---|
| GPU, host, host, GPU | 7.06 | 159.08, 158.34, 159.86, 160.19 | 147.47, 144.78, 147.26, 147.58 |
| Host, GPU, GPU, host | 6.72 | 154.67, 160.28, 159.97, 159.70 | 143.70, 147.37, 147.55, 146.89 |

The small first-use advantage cannot recover several seconds of loading
on a short request. Device feedback is a candidate for sustained workloads
or constrained CPU latency. Evaluate long-lived sessions before allocating
a second copy of the B3 table in any production route.

### Populated long contexts

Use QKV_LONG=1 in coldruns.sh. Each text repeats six times so even the
shorter document supplies the requested prefix. Every tile and group
hash matched the reference again. Numbers below are milliseconds from
prefix_ms and suffix_ms in coldruns.log, in that order. Prefix includes
the first full-logit decision for synchronization. Suffix includes the
remaining 31 decisions plus host distribution, hashing and scoring work
for all 32. None of these are pure kernel timings.

| Variant | Rust 8193 | Rust 16385 | Prose 8193 | Prose 16385 |
|---|---|---|---|---|
| Standard | 12421 / 715 | 22848 / 662 | 12147 / 664 | 22935 / 733 |
| Tile four | 12414 / 724 | 22650 / 655 | 12007 / 649 | 22678 / 700 |
| Auto grouping | 12332 / 671 | 22943 / 660 | 12120 / 657 | 22914 / 664 |

Single fixed-order trials, repeated text and varying file warmth confound
these small differences. Auto grouping still chooses eight for full
256-row chunks. Most work therefore uses the original geometry. Test
short tail batches across occupancy boundaries before drawing conclusions
about expert scheduling. Repeated text here tests addressing and parity,
not long-range retrieval quality.

## First-use combined control and disposition

In first.sh the combined graph ran before the exhaustive pass. Setup
took 4.27 seconds. GPU, host, host, GPU rates were 165.20, 164.18,
166.39, 166.24 short and 152.60, 149.97, 152.59, 152.62 text. A
separate vector head alone without mapping the table gave 163.34 and
167.37 short, 150.32 and 153.44 text, host first and repeated. No cache
flush. The vector head alone deserves priority for serving evaluation.

The final implementation explicitly initializes mapped memory before
exposing a typed slice. Earlier feedback timings predate this change.
initbuild failed the safety-comment lint. Moving the explanation beside
the write fixed the lint. Run rebuild.sh and retest.sh on bebf8fbc.
Preparation took 4.73 seconds. Combined GPU, host, host, GPU results
were 165.39, 165.04, 166.29, 166.44 short and 152.63, 150.15, 152.67,
152.75 text. The first GPU pass on each prompt ran before the full
reference. The post-generation logits and generated IDs matched again.
Use python -B "$A/results.py" cases vcases coldruns first retest for
summary.txt, including full-logit control timings. All 21 model arms
exited successfully under the shared GPU correctness guard.

The first two image jobs waited for occupied build slots and were
cancelled. ptx.sh and vec.sh used the active build pool instead. The
11 entry points passed ABI checks and assembly for sm_75, sm_80 and
sm_89. Physical tests cover only sm_89. checks and finalchecks ran 120
tests with two ignored and checked CUDA Clippy. Rebuild rechecked the
final diagnostic. No change to the installed LAMU engine, generation
defaults or speed gates. Nine calls to python -B scripts/ada_performance.py
probe denied both targets. The last reported 21590 MiB free, stress
workers, active services and other GPU clients. The Qwen4 150 and BitNet
800 targets remain unqualified. Run the quiet suite with the experimental
head explicitly identified before comparing to Strata or promoting it.
