# Tritium research papers and experiment guide

## 2026-12-31 · Evidence identity and predictive reads

[Paper III and V guide](learned-evidence.md) covers two bases,
eight new domains, byte-matched LoRA, shuffled and compressed residuals,
stochastic rescaling and learned retrieval. Local figures and 1,771-row
ledger are under `/mnt/data/artifacts/Tritium/keep/learned-evidence-1231/`.

## 2026-12-31 · How long should evidence survive?

[Paper III and V guide](evidence-timescale.md) reports the paired
33.5M rate search, layer normalization, adaptive thresholds, packed
inactive state and decay. Local writing kit and 1,713-row ledger are in
`/mnt/data/artifacts/Tritium/keep/evidence-timescale-1230/`.

## 2026-12-30 · Evidence resets at scale

[Paper III and V guide](scale-probe.md) separates gradient size,
exposure length and repeated optimizer resets. Preserving same-slot
state improved EAT-O acquisition. BF16 still led on fresh orders.
Local figures and 1,674-row ledger are in
`/mnt/data/artifacts/Tritium/keep/scale-probe-1230/`.

## 2026-12-30 · Matched adaptive reuse

[Paper III and V guide](fair-reuse.md) compares EAT-O with BF16
LoRA under identical routing rules. Includes retention, equal rank,
capacity controls, tuning and exact overlap audit across 88 runs.
Local writing kit and 1,634-row ledger are in
`/mnt/data/artifacts/Tritium/keep/fair-reuse-1230/`.

## 2026-12-30 · Historical write control

[Paper V, III and IV guide](value-control.md) covers 173 scored runs,
eight-domain transfer, historical rate and eviction controls, negative
factor results, BLUT replay and CUDA Rust adapter checks. Local figures
and the 1,546-row ledger are in
`/mnt/data/artifacts/Tritium/keep/value-control-1230/`.

## 2026-12-30 · Initialization and memory valuation

[Combined Papers III, V and IV guide](evidence-value.md) covers paired
trits, normalization, historical utility, six-domain stress, the failed
small-model replication, CUDA Rust parity and BLUT scheduling.
Local writing kit and 1,373-row index are under
`/mnt/data/artifacts/Tritium/keep/evidence-value-1230/`.

## 2026-12-30 · Direct ternary factors and autonomous routing

[Paper III, V and IV results and reproduction ledger](autonomous-rank.md)
compare low-rank EAT-O, BF16 LoRA, sparse and mixed corrections on
anonymous streams. The 265-run campaign includes matched-coordinate
controls, capacity failures, checked device routing and CPU timing.
Local kit and 1,217-row index are in
`/mnt/data/artifacts/Tritium/keep/autonomous-rank-1230/`.

## 2026-12-30 · Persistent memory at fixed capacity

[Combined Papers V, III and IV guide](ternary-memory.md) covers the
three-domain bank, eviction, paired shared and labeled controls, 33M
replication and 67M pilot. The local writing kit and verified 952-row
index are under `/mnt/data/artifacts/Tritium/keep/ternary-memory-1230/`.

## 2026-12-29 · Joint continual adaptation

[Paper V controller study and Paper III comparisons](joint-plasticity.md)
combine the four online-control questions in one 93-run campaign.
Use the standalone controls alongside the schedule replays. The verified
730-row experiment index, with separate endpoints, and writing kit are
in `/mnt/data/artifacts/Tritium/keep/joint-plasticity-1230/`.

## 2026-12-29 · Consolidation and controlled reopening

[Results, figures, failure ledger and reproduction guide](consolidation.md).
Lead Paper V with the rate crossover and the paired second opening.
Paper III includes tuned BF16 LoRA and extended 33M pretraining.
Papers I, II and IV include the projected SALT comparison and resident
training checks. Local kit and tables are in
`/mnt/data/artifacts/Tritium/keep/consolidation-1230/writing-kit.zip`.

## 2026-12-29 · Adaptive plasticity

Read the [five-paper update and experiment ledger](adaptive-evidence.md).
Lead Paper V with the equal-work freezing comparison. Paper III now
includes reduced-precision LoRA and a 33M pilot. Papers I, II and IV
cover downstream plan selection and checked CUDA training updates.
Figures and tables are in
`/mnt/data/artifacts/Tritium/keep/adaptive-evidence-1229/writing-kit.zip`.

## 2026-12-28 · Follow-up writing guides

- [Papers I and II — joint SALT and five random controls](joint-allocation.md)
- [Papers III and V — plasticity thresholds, LoRA, forgetting and scale](plasticity-frontier.md)
- [Paper IV — packed updates, serving and performance admission](frontier-systems.md)

Use the local writing kit in
`/mnt/data/artifacts/Tritium/keep/plasticity-frontier-1228/writing-kit.zip`
for the underlying tables, figures and protocols. Keep the previous
experiments below as distinct panels.

See the [paper-by-paper findings and controls](paper-findings.md).

Write the measurement paper first. It supplies the evaluation method for
the allocation study. The training study can proceed independently.
Keep the service acceptance matrix and compiler migration in the systems
artifact. These are proposed questions. Establish novelty against prior
work and freeze fresh evaluation sets before confirmatory experiments.

## 1. When accuracy hides answer changes in quantized language models

**Opening question.** If two checkpoints receive the same score, do they
solve the same questions? Define paired wins, losses, wrong-to-wrong
switches and total answer changes. Distinguish answer choice from token
agreement. Use a repeated BF16 execution to measure variability.

**Write in this order.** Describe the model and PLE table representations,
prompt construction and scoring. Give a transition matrix before aggregate
accuracy. Show uncertainty by subject and include the subject distribution.
Then relate changed answers to margins, routing, KL and numerical drift.
State which observations survive a fresh sample.

**Figures.** Plot accuracy difference against answer churn, with the BF16
repeat on both axes. Break down gains and losses by subject. Add a second
model, matched integer controls, several BF16 repeats, and free generation.
The existing multiple-choice replay cannot establish broad equivalence.
Predeclare equivalence margins. An interval crossing zero does not prove
equivalence. Report exploratory comparisons separately.

## 2. Allocating ternary refinement planes under a byte budget

**Opening question.** Does assigning extra planes to selected experts
preserve more task quality per byte than uniform precision?

**Method.** Define D2 trit bytes, FP16 scales and per-layer slot maps.
For equal-size experts, the best set of k experts in a layer under an
additive objective is its k largest positive gains. Exchanging a smaller
gain for a larger one cannot raise cost. Combine layer options with a
budgeted dynamic program including the fixed layer cost. State why the
proof does not extend to interacting experts or end-to-end loss.

**Figures.** Show rank stability between row splits, routing frequency
versus gain, and the task quality frontier against installed and resident
bytes separately. Compare allocation by error, random selection, routing,
activation-weighted error and uniform P2/P3. Keep the same fitting budget.
Refit the selected plan and evaluate held-out tasks including routing
changes. Compare storage and latency with Q4 and Q8. If the reconstruction
gain disappears on tasks, report the failure of the proxy.

## 3. What does a ternary optimizer remember?

**Opening question.** How much of an apparent training gain comes from
residual precision, and how much comes from assigning credit to legal
transitions? Derive the latent representation of residual carry and compare
with an equally sized STE master. Separate the public optimizer from the
experimental credit estimator. Include [classifier counterexamples](../eat-o-experiment-log.md).

**Method.** In the additive byte model, moving a single active logit by d
changes negative log likelihood by
`log(1 + p_i (exp(d) - 1)) - d [i = target]`. At zero average the
forward and backward secants. At the bounds use the inward secant.
Accumulate those slopes through Eat. This identity holds at the output
layer. Hidden layers and simultaneous moves require additional work.

**Figures.** Plot held-out bits per byte versus examples and physical state
bytes, and useful updates versus reversals. Compare bounded SGD, STE,
residual carry, finite credit and a discrete flip baseline. Match tuning
budgets, repeat on independent text and a model with hidden layers, then
vary state width, thresholds and carry. Test checkpoint continuation.
A smaller reversal count alone is not a learning result.

## 4. Conditional systems paper on packed ternary inference

Lead with a measured systems tradeoff, such as when an execution layout
repays its preparation and memory cost. Describe the canonical format,
packing, Rust kernels, specialization, fallback and service lifetime.
Compare matched engines under [the performance protocol](../../benches/oxide-parity/performance.md).
Report cold start, time to first token, context scaling, warm throughput,
host and device residency, and failed optimizations. Include token agreement
and competing quality measurements. Keep physical SM 75/80 claims open
until tested. If the data only establish portability and parity, publish
a reproducibility report with the migration and Foundation tests instead.

## Reproduction

The working examples below use the study implementation at
`74f60a03ad9e01608f1de9e2d5af4edb1569d037`. Use a clean external RUN directory.
The paired script accepts the existing Qwen4 task bench samples or MMLU
reports. Check task, split, prompt, scorer, model hashes and decoding
settings before comparing sample files. Equal IDs cannot prove provenance.
For code generation only use previously sandboxed scores. The script runs
no generated code. Its normal intervals cluster MMLU by subject and other
tasks by item. They are descriptive and unadjusted for multiple comparisons.

```sh
python scripts/quality_pairs.py mmlu --expected 2850 "$MMLU"/part-*.json
python scripts/quality_pairs.py tasks --expected "$N" "$REF" "$TRIAL"
python scripts/physical_memory.py --files checkpoint "$CHECKPOINT" \
  --files prepack "$PREPACK" --files draft "$DRAFT"
python scripts/physical_memory.py --pid "$PID" --gpu
python scripts/salt_expert_budget.py "$BF16" "$P2" "$P3" \
  --layers 11 23 --bytes 53479424 > "$RUN/plan.json"
```

The SALT pilot needs NumPy, safetensors and CPU Torch. Use matched source
and fits with the Qwen4 35B dimensions. Supply the output to the existing
`qwen4-ptq.py calibrate --extra-plane-experts` option. Checkpoint headers,
runtime caches and alignment outside the tensors are excluded from that
budget. File groups include all supplied files. The combined count
deduplicates hard links and file symlinks by inode. Sparse allocation is
reported separately. Reflinks can share extents. Include external model
dependencies explicitly. A process snapshot reports host RSS, PSS, RSS
high-water mark and optional current GPU allocation. Sample during each
phase. Never add file sizes to process RSS or infer peak VRAM from one sample.

```sh
export LC_ALL=C
for f in docs/book/src/*.md; do
  case "$f" in */training.md|*/serving.md) continue ;; esac
  cat "$f"
  echo
done > "$RUN/train"
cat docs/book/src/{serving,training}.md > "$RUN/eval"
cargo run --locked --release -p tritium-train --example eat_lm -- \
  "$RUN/train" "$RUN/eval" 1500 5
```

The four-lag example uses separate chapters of the same manual. Shared
phrasing and corpus size limit generalization. All modes use f32 buffers.
The state figures exclude gradients, telemetry, scratch and allocator
overhead. Timings include instrumentation and are unsuitable for speed claims.

## Local measurements for the outline

On Linux x86-64 the archived Qwen4 development MMLU shards from
`5601ad6a` contained 50 questions per subject across 57 subjects. The
replay above reproduced all ten original aggregate accuracies. Against
2,323 correct BF16 answers, P2 + Q8 + T2 had 2,332. It changed 285
answer choices, gaining 114, losing 105 and switching between wrong
choices 66 times. The descriptive subject-cluster interval for the
difference was −0.64 to +1.27 percentage points. Repeated BF16 changed
114 choices. These are archived evaluation streams, separate from
the serving binaries and B3 storage inventory.

The Qwen4 P2 + Q8 + T2/B3 directory, expert prepack and compact draft
accounted for 30,406,717,385, 14,092,880,944 and 427,819,472 logical bytes
respectively. Count these as three installed groups. No device memory
claim follows. The separate BitNet CPU server sample reported 2,570,946,560
bytes PSS and 3,758,731,264 bytes RSS high-water mark during the local
reload experiment. See [Foundation progress](../plans/0059-tritium-foundation.md).

The expert experiment compared the existing P2 and mixed P3 layer fits
with their original BF16 routed projections on CPU. The 53,479,424-byte budget
paid for 51 MiB of expert planes and two 1 KiB slot maps. Fitting the selection on even rows
picked two experts in layer 11 and 62 in layer 23. On odd rows the squared
error reduction was 2,560.20 from a P2 total of 19,473.30. Uniform random
selection within layers at the same counts has expected reduction
2,232.29. Both fits had already seen the weights. This split tests the
ranking only. A new sequential fit may give different results.
