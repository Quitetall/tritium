# Writing guide and results by paper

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

Read the [57-question allocation comparison](qwen-allocation.md) and [pretrained selective plasticity study](pretrained-plasticity.md) for the follow-up experiments.

See the follow-up on [matched Qwen4](qwen-matched.md) and [WikiText-2 training](wikitext-carry.md).

Use this alongside the [paper outlines](ternary-paper-series.md). The tables
are local exploratory results. Start with the question in each section and
use the figure suggestions as a checklist. Do a prior-art review before
claiming novelty. Keep each model, split, backend and precision profile
identifiable in every caption.

## I. When accuracy hides answer changes

**Lead with the transition matrix.** Start with the archived Qwen4 MMLU
comparison of BF16 against P2 + Q8 + T2. Of 2,850 questions, 114 answers
became correct, 105 became incorrect, 66 changed between two incorrect
choices, and 2,565 stayed fixed. Thus the accuracy difference is nine
questions while disagreement is 285. Repeated BF16 changed 114 answers.
See [the original breakdown and interval](ternary-paper-series.md#local-measurements-for-the-outline).
A repeated run measures variability for this setup and cannot be
subtracted as if independent noise.

**Then separate the answer from its wording.** Replay of the validated
Qwen4 Foundation preread pair compares P2 against P2 + Q8, both with the
same INT8 table. The 20 chat prompts produced 13 changed strings. Automatic
checks passed on 19 and 18 respectively, with one lost pass. All eight
GSM8K strings changed. Both passed all eight final numeric checks. These
are different profiles and prompts from the preceding MMLU comparison.

**Use a second model for a controlled precision intervention.** The CPU
SmolLM2-135M pilot starts from the same BF16 source for each condition.
Round 210 attention and feed-forward projections to signed symmetric groups
of 64 and convert back to BF16 for inference. The levels are −7 to 7 or
−127 to 127. Keep all other tensors intact. These are simulated weight
precisions. They say nothing about packed integer speed. The local Qwen4
Q4_K_M file is derived from Q8 and cannot isolate direct BF16 conversion.

| SmolLM2 measure | BF16 | 8-bit vs BF16 | 4-bit vs BF16 |
|---|---:|---:|---:|
| MMLU correct, one question per subject | 11/57 | 12/57 | 10/57 |
| MMLU choices changed | — | 5/57 | 32/57 |
| MMLU wins / losses | — | 1 / 0 | 6 / 7 |
| Reasoning continuations changed | — | 3/8 | 8/8 |
| Code continuations changed | — | 0/8 | 4/8 |
| Instruction continuations changed | — | 5/8 | 8/8 |

Use the first test question per subject and the first eight prompts per
generation task. Compare up to 32 greedy tokens. No generated code was
executed. All eight changed 8-bit continuations started with the same
token as BF16. Of the 20 changed 4-bit continuations, eight diverged at
the first token. The base model's multiple-choice accuracy is low. Do
not extrapolate to a competent instruction model, coding pass rates or
full task scores. Show first-token divergence separately from sequence
divergence. Next use a direct Qwen4 conversion, a stronger model, fresh
questions and sandboxed code scoring.

## II. Adaptive SALT under physical constraints

**Start with the cost discontinuity.** The previous report rounded the
budget to 51 MiB. Each of 64 experts costs 835,584 bytes for one additional
plane across two projections. Add two 256-entry int32 slot maps. The exact
payload is 53,479,424 bytes (51 MiB plus 2 KiB). The two safetensors files
grew by 53,480,704 bytes including header changes, excluding the manifest.
Repeating the allocator with a strict 51 MiB payload ceiling fits 63 experts
and gives a held-row reduction of 2,522.98. Only the 64-expert version
was materialized.

**Figure.** Plot reconstruction error against bytes for these two layers.
Use a separate marker for the analytical random expectation. Use the same
axes for later routing-weighted and activation-weighted fits.

| Original BF16 routed weights, odd rows | P2 | Adaptive | P3 |
|---|---:|---:|---:|
| Layer 11, two selected experts | 9,008.21 | 8,930.83 | 1,268.00 |
| Layer 23, 62 selected experts | 10,465.09 | 7,982.27 | 1,497.56 |
| Total sum of squared errors | 19,473.30 | 16,913.10 | 2,765.56 |

The selection uses even rows of existing joint fits. Both fits had
already seen the weights. Compare the 2,560.20 reduction with 2,232.29
expected for random selection at identical per-layer counts. This is
13.15% less reconstruction error than P2 and 14.69% more error reduction
than that random expectation. P3 here means all routed experts in the two
tested layers. Other layers and model quality were not evaluated by this
table.

**Artifact.** Replace all three planes for each selected expert with the
joint P3 solution, storing its leading two planes in the stack. Leave other
experts unchanged. Use symbolic links for unmodified files. Preserve BF16
tensors with the Torch writer. The Python reader compared all 1,024
expert/projection combinations to source packed codes and scales. The
independent Rust test checked the inventory and payload. The resulting
research checkpoint depends on the local base. The Foundation serving
allowlist rejects this extension. Keep this rejection visible. A sequential
refit and a held-out evaluation through an extension-aware executor remain
open.

## III. What does a ternary optimizer remember?

**Keep this distinct from the [earlier finite-credit experiment](../eat-o-experiment-log.md).**
This one-block causal transformer learns next bytes with context 32,
width 32 and one attention head. Its four projection matrices contain
8,192 scalar positions. The embedding, position, normalization and output
parameters (17,856) share floating-point AdamW. The updates below use
backpropagated gradients. The carry implementation is a PyTorch research
port. The public Rust API is unchanged.

| Projection update, discovery seeds 1–5 | Mean bits/byte ↓ | Persistent projection update state | Reversals / moves |
|---|---:|---:|---:|
| Continuous SGD clipped to ±1 | 4.09380 | 0 | — |
| Floating master STE | 4.12786 | 32 KiB | 98,111 / 105,894 |
| Moving average with reset | 4.15252 | 32 KiB | 8,605 / 16,900 |
| Sign-gated moving average | 4.16467 | 32 KiB | 6,192 / 18,821 |
| Packed 4-bit carry | 4.13669 | 4 KiB | 53,071 / 72,720 |
| 8-bit carry | 4.12391 | 8 KiB | 94,491 / 102,534 |
| 16-bit carry | 4.12966 | 16 KiB | 97,748 / 105,492 |
| 32-bit Q16 carry | 4.13243 | 32 KiB | 98,137 / 105,875 |
| 32-bit bounded stochastic carry | 4.12824 | 32 KiB | 98,306 / 106,089 |

The bounded arms use stochastic rounding and a narrower latent range.
The Q16 arm floors the step. Keep the bounded 32-bit control in the table
to expose this confound. The two moving averages use a fixed threshold
of 0.0005 and interpolation factor 0.1. They are directional controls,
not reproductions of Bop or NITI. They reduce transitions but lose quality.
Eight-bit carry beats STE on four of five discovery seeds and three of
five follow-up seeds. The order of 8-bit and Q16 reverses on follow-up.
The first claim to test is a storage tradeoff, not superior convergence.
Show every seed and a paired loss plot. Tune all methods equally before
claiming an advantage.

The trits occupy 8 KiB per plane in int8 buffers. The shared Adam state
adds 142,888 bytes. Moving from 32 to 8 bits therefore saves 24,576
persistent bytes on the projections. Temporary unpacking, gradients,
activations and parameter buffers are outside the update-state column.
These counts are not peak training memory.

## IV. Systems evidence and acceptance

**Use this as an artifact appendix for now.** A monitored RTX 4090
correctness check on the pinned BitNet 2B4T I2_S GGUF matched CPU and
CUDA on text, finish reason and token counts after cancelling a turn.
The Torch-free CUDA wheel built at `847df209` rejected a request exceeding
context 256 and then returned the same two-token greeting for buffered
and streaming requests. See [Foundation](../plans/0059-tritium-foundation.md).
Other clients were active. Do not use these timings to estimate throughput.

Keep the full Qwen4 profile, CUDA interface, token and stop-ID matrix,
concurrent start and memory pressure checks open. Use the
[performance protocol](../../benches/oxide-parity/performance.md) for
150 tok/s Qwen4 and 800 tok/s BitNet. Neither rate was measured here.

## V. Does a second plane need a different step size?

**Write as an ablation in paper III until there is independent evidence.**
The second plane starts at zero with half the base amplitude. Its gradient
also has half the base scale. At update 251 add the new plane, holding
the initialization, first 250 updates and subsequent batches fixed across
conditions. The 1× follow-up repeats the original arm. Never count those
five runs as independent replications.

| Schedule, seeds 1–5 | Mean bits/byte ↓ | Second-plane moves across seeds |
|---|---:|---:|
| P2 from start, 1× | 4.12729 | 13,103 |
| Add random plane halfway, 1× | 4.13056 | 3 |
| Add zero plane halfway, 1× | 4.13323 | 10 |
| Add zero plane halfway, 4× | 4.11786 | 43,564 |
| Add zero plane halfway, 16× | 4.09584 | 414,611 |

Count moves after initialization only. The large step restores activity.
It also increases churn. Show trajectories at the midpoint and end, and
avoid inferring the best multiplier from a sweep on the same chapters.

| Confirmation on seeds 6–10, same chapters | Mean bits/byte ↓ |
|---|---:|
| Continuous SGD clipped to ±1 | 4.10056 |
| STE | 4.13424 |
| 8-bit carry | 4.13293 |
| Q16 carry | 4.13144 |
| Delayed plane, 1× | 4.13144 |
| Delayed plane, 16× | 4.10450 |
| Both planes from start, 16× | 4.09548 |

The delayed 1× plane never moved on these seeds. Starting both planes
at 16× beat delayed growth on all five. This comparison argues against
delaying the second plane under this schedule. It leaves the mechanism
open. The extra plane doubles projection state and extends range to ±1.5.

**Include the counterexample.** On the same five seeds, widening the
continuous projection range to ±1.5 gave 4.09056. Multiplying the continuous
step by five gave 4.08365, beating P2 at 16× in every pair. The multiplier
comes from 1 + 16 × 0.5² for an unconstrained update of the effective
weight. Rounding and saturation make that a control, not an exact
equivalence. Do not claim two planes beat continuous training. Test on
fresh text and independently chosen rates before considering a separate
paper. Count the 125 training runs as 115 distinct configurations including
seed, plus ten repeat controls.

## How to rebuild the tables

Use study revision `d278a61dfd17951b2572e17c93afc2c72a3a40a0` on Linux.
The development runs used the i9-14900K, Torch 2.11.0 and the local Qwen4
PTQ environment. The archived Foundation pilot used the same requests
and scored task definitions for both profiles. The scripts require trusted
inputs, NumPy, safetensors, PyArrow and Transformers. Use existing pinned
datasets under the task benchmark's data root. Never execute generated
code from the precision pilot.

```bash
export LC_ALL=C CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
python scripts/paper_quality.py "$SMOLLM2_135M" --items 8 --steps 32 > "$RUN/quality.jsonl"
python scripts/paper_tables.py quality "$RUN/quality.jsonl"
python scripts/paper_tables.py qwen "$FOUNDATION_PILOT"
python scripts/paper_salt.py "$BF16" "$P2" "$P3" "$PLAN" "$NEW_DIR"
TRITIUM_ADAPTIVE_STUDY="$NEW_DIR" cargo test --locked -p tritium-nn --test qwen4_expert_study -- --ignored
for f in docs/book/src/*.md; do
  case "$f" in */training.md|*/serving.md) continue ;; esac
  cat "$f"
  echo
done > "$RUN/train"
cat docs/book/src/{serving,training}.md > "$RUN/eval"
for variant in training growth replicate range; do
  flags=()
  case "$variant" in
    growth) flags=(--growth) ;;
    replicate) flags=(--replicate) ;;
    range) flags=(--range-check) ;;
  esac
  python scripts/paper_training.py "$RUN/train" "$RUN/eval" --steps 500 --seeds 5 "${flags[@]}" > "$RUN/$variant.jsonl"
  python scripts/paper_tables.py "$variant" "$RUN/$variant.jsonl"
done
```

The training and evaluation SHA-256 values are
`76c54e5f3c75eeb1205671f271141805f0a92c8fb1e0dd72961eaab6a8434cb8`
and `37369f0fc1bd10fb6e8c0b34bcbd702161cb7175e757fc145ba7edcfc1462527`.
The byte model in the earlier guide used a different chapter ordering.
Do not pool them. Every run uses 500 updates of 16 windows of length 32.
For each plot keep seed, condition, checkpoint identity, split, protocol
and exclusions with the source table. No independent qualification is
implied by these observations.
