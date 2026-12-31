# EAT-O experiment journal

This is the durable index and chronological log of EAT-O experiments. Each new
campaign freezes its protocol before execution. Every run records a start event,
command, report, verification result, and completion or failure event. Compact
reports, receipts and summaries live under `docs/experiments/eat-o/` so they can
be versioned with this repository. Large checkpoints and frozen executables live
under `target/eat-o-campaigns/`; their hashes and locations are recorded, but
that directory is disposable and is not a durable checkpoint archive.

All entries are research evidence. Reused validation data, independent arithmetic
verification, matched-work comparisons, and release qualification remain distinct.
No failed or inconclusive run should be silently dropped. Corrections should be
new entries referencing the original run, not edits to frozen receipts.

## 2026-12-31 · Evidence identity and predictive reads

[Paper III and V guide](research/learned-evidence.md) covers two bases,
eight new domains, byte-matched LoRA, shuffled and compressed residuals,
stochastic rescaling and learned retrieval. Local figures and 1,771-row
ledger are under `/mnt/data/artifacts/Tritium/keep/learned-evidence-1231/`.

## 2026-12-31 · How long should evidence survive?

[Paper III and V guide](research/evidence-timescale.md) reports the paired
33.5M rate search, layer normalization, adaptive thresholds, packed
inactive state and decay. Local writing kit and 1,713-row ledger are in
`/mnt/data/artifacts/Tritium/keep/evidence-timescale-1230/`.

## 2026-12-30 · Evidence resets at scale

[Paper III and V guide](research/scale-probe.md) separates gradient size,
exposure length and repeated optimizer resets. Preserving same-slot
state improved EAT-O acquisition. BF16 still led on fresh orders.
Local figures and 1,674-row ledger are in
`/mnt/data/artifacts/Tritium/keep/scale-probe-1230/`.

## 2026-12-30 · Matched adaptive reuse

[Paper III and V guide](research/fair-reuse.md) compares EAT-O with BF16
LoRA under identical routing rules. Includes retention, equal rank,
capacity controls, tuning and exact overlap audit across 88 runs.
Local writing kit and 1,634-row ledger are in
`/mnt/data/artifacts/Tritium/keep/fair-reuse-1230/`.

## 2026-12-30 · Historical write control

[Paper V, III and IV guide](research/value-control.md) covers 173 scored runs,
eight-domain transfer, historical rate and eviction controls, negative
factor results, BLUT replay and CUDA Rust adapter checks. Local figures
and the 1,546-row ledger are in
`/mnt/data/artifacts/Tritium/keep/value-control-1230/`.

## Earlier campaigns

- September 28, 2026: [original classifier campaign](eat-o-classifier-results.md),
  36 tuning and 90 evaluation runs. Full EAT-O 48.61%, STE 91.19%; advancement blocked.
- October 1, 2026: [coverage and hysteresis follow-up](eat-o-followup-results.md),
  17 runs. Statistics-only, 4,096 coordinates and hysteresis reached 73.30%;
  scoring-only control preserved the original state with 7.995× less counted work.
  These older campaigns predate the per-run durable journal below.

## Precision ablation campaign

Campaign: `precision-20261001`. Compare adaptive at 12 bytes/parameter with
adaptive, fixed8, fixed24 and integer32 at a shared 24-byte/parameter allocation
cap. Each runs seeds 1–5 for 20,000 fresh examples. Fixed recipe: statistics-only,
no replay, 4,096 coordinates, hysteresis on, threshold zero, exact incremental
scoring. No hyperparameter tuning or test-set evaluation. All 25 runs are reported.

The common cap removes the old replay-capacity confound; actual allocations can
still differ. Fixed modes permit exponent coarsening; adaptive also periodically
refines/shrinks. These compare implemented precision policies, not mantissa width
alone. Counted contraction work is a proxy, not wall time or total operations.
Primary contrasts compare each fixed policy against adaptive24 using paired
five-seed loss differences and 95% t intervals. They are exploratory and not
multiplicity-adjusted. There is no language-model advancement decision here.

Protocol and complete data: [campaign directory](experiments/eat-o/precision-20261001/).

## Run events

- 2026-10-01T18:47:02.573580+00:00 — `precision-20261001/adaptive12-1` **STARTED**.
- 2026-10-01T18:47:02.573781+00:00 — `precision-20261001/adaptive12-2` **STARTED**.
- 2026-10-01T18:47:44.893808+00:00 — `precision-20261001/adaptive12-1` **VERIFIED**; accuracy 68.800%; mean loss 41047.507; work 19,646,963,470; state 1,031,840 bytes; growth 815; clips 0.
- 2026-10-01T18:47:44.898979+00:00 — `precision-20261001/adaptive12-3` **STARTED**.
- 2026-10-01T18:47:45.522112+00:00 — `precision-20261001/adaptive12-2` **VERIFIED**; accuracy 74.975%; mean loss 38972.272; work 20,119,937,814; state 1,030,176 bytes; growth 780; clips 0.
- 2026-10-01T18:47:45.525908+00:00 — `precision-20261001/adaptive12-4` **STARTED**.
- 2026-10-01T18:48:50.296212+00:00 — `precision-20261001/adaptive12-3` **VERIFIED**; accuracy 67.575%; mean loss 43378.439; work 19,969,699,253; state 1,031,008 bytes; growth 783; clips 0.
- 2026-10-01T18:48:50.302436+00:00 — `precision-20261001/adaptive12-5` **STARTED**.
- 2026-10-01T18:48:51.878593+00:00 — `precision-20261001/adaptive12-4` **VERIFIED**; accuracy 78.900%; mean loss 38616.311; work 21,733,992,005; state 1,031,008 bytes; growth 793; clips 0.
- 2026-10-01T18:48:51.885061+00:00 — `precision-20261001/adaptive24-1` **STARTED**.
- 2026-10-01T18:50:03.328229+00:00 — `precision-20261001/adaptive12-5` **VERIFIED**; accuracy 76.250%; mean loss 43022.302; work 19,593,908,549; state 1,031,008 bytes; growth 793; clips 0.
- 2026-10-01T18:50:03.338713+00:00 — `precision-20261001/adaptive24-2` **STARTED**.
- 2026-10-01T18:50:06.911031+00:00 — `precision-20261001/adaptive24-1` **VERIFIED**; accuracy 68.800%; mean loss 41047.507; work 19,646,963,470; state 1,031,840 bytes; growth 815; clips 0.
- 2026-10-01T18:50:06.913429+00:00 — `precision-20261001/adaptive24-3` **STARTED**.
- 2026-10-01T18:50:48.119667+00:00 — `precision-20261001/adaptive24-2` **VERIFIED**; accuracy 74.975%; mean loss 38972.272; work 20,119,937,814; state 1,030,176 bytes; growth 780; clips 0.
- 2026-10-01T18:50:48.122712+00:00 — `precision-20261001/adaptive24-4` **STARTED**.
- 2026-10-01T18:50:50.830064+00:00 — `precision-20261001/adaptive24-3` **VERIFIED**; accuracy 67.575%; mean loss 43378.439; work 19,969,699,253; state 1,031,008 bytes; growth 783; clips 0.
- 2026-10-01T18:50:50.832903+00:00 — `precision-20261001/adaptive24-5` **STARTED**.
- 2026-10-01T18:51:31.172591+00:00 — `precision-20261001/adaptive24-4` **VERIFIED**; accuracy 78.900%; mean loss 38616.311; work 21,733,992,005; state 1,031,008 bytes; growth 793; clips 0.
- 2026-10-01T18:51:31.175943+00:00 — `precision-20261001/fixed8-1` **STARTED**.
- 2026-10-01T18:51:33.556415+00:00 — `precision-20261001/adaptive24-5` **VERIFIED**; accuracy 76.250%; mean loss 43022.302; work 19,593,908,549; state 1,031,008 bytes; growth 793; clips 0.
- 2026-10-01T18:51:33.559034+00:00 — `precision-20261001/fixed8-2` **STARTED**.
- 2026-10-01T18:52:13.742532+00:00 — `precision-20261001/fixed8-1` **VERIFIED**; accuracy 71.300%; mean loss 39393.666; work 19,574,319,508; state 1,029,344 bytes; growth 0; clips 0.
- 2026-10-01T18:52:13.745390+00:00 — `precision-20261001/fixed8-3` **STARTED**.
- 2026-10-01T18:52:16.334348+00:00 — `precision-20261001/fixed8-2` **VERIFIED**; accuracy 71.700%; mean loss 39749.550; work 19,438,297,418; state 1,029,344 bytes; growth 0; clips 0.
- 2026-10-01T18:52:16.337518+00:00 — `precision-20261001/fixed8-4` **STARTED**.
- 2026-10-01T18:53:05.986513+00:00 — `precision-20261001/fixed8-3` **VERIFIED**; accuracy 71.550%; mean loss 41646.896; work 20,545,063,815; state 1,029,344 bytes; growth 0; clips 0.
- 2026-10-01T18:53:05.994941+00:00 — `precision-20261001/fixed8-5` **STARTED**.
- 2026-10-01T18:53:10.940613+00:00 — `precision-20261001/fixed8-4` **VERIFIED**; accuracy 77.950%; mean loss 39221.031; work 22,659,133,057; state 1,029,344 bytes; growth 0; clips 0.
- 2026-10-01T18:53:10.965893+00:00 — `precision-20261001/fixed24-1` **STARTED**.
- 2026-10-01T18:54:22.045878+00:00 — `precision-20261001/fixed8-5` **VERIFIED**; accuracy 80.750%; mean loss 39106.325; work 20,452,367,958; state 1,029,344 bytes; growth 0; clips 0.
- 2026-10-01T18:54:22.048951+00:00 — `precision-20261001/fixed24-2` **STARTED**.
- 2026-10-01T18:54:50.062981+00:00 — `precision-20261001/fixed24-1` **VERIFIED**; accuracy 68.800%; mean loss 41047.507; work 19,646,963,470; state 2,350,560 bytes; growth 0; clips 0.
- 2026-10-01T18:54:50.068799+00:00 — `precision-20261001/fixed24-3` **STARTED**.
- 2026-10-01T18:55:29.293145+00:00 — `precision-20261001/fixed24-2` **VERIFIED**; accuracy 74.975%; mean loss 38972.272; work 20,119,937,814; state 2,350,560 bytes; growth 0; clips 0.
- 2026-10-01T18:55:29.296018+00:00 — `precision-20261001/fixed24-4` **STARTED**.
- 2026-10-01T18:55:57.044101+00:00 — `precision-20261001/fixed24-3` **VERIFIED**; accuracy 67.575%; mean loss 43378.439; work 19,969,699,253; state 2,350,560 bytes; growth 0; clips 0.
- 2026-10-01T18:55:57.048769+00:00 — `precision-20261001/fixed24-5` **STARTED**.
- 2026-10-01T18:56:34.431261+00:00 — `precision-20261001/fixed24-4` **VERIFIED**; accuracy 78.900%; mean loss 38616.311; work 21,733,992,005; state 2,350,560 bytes; growth 0; clips 0.
- 2026-10-01T18:56:34.436539+00:00 — `precision-20261001/integer32-1` **STARTED**.
- 2026-10-01T18:57:04.841145+00:00 — `precision-20261001/fixed24-5` **VERIFIED**; accuracy 76.250%; mean loss 43022.302; work 19,593,908,549; state 2,350,560 bytes; growth 0; clips 0.
- 2026-10-01T18:57:04.846937+00:00 — `precision-20261001/integer32-2` **STARTED**.
- 2026-10-01T18:57:27.414881+00:00 — `precision-20261001/integer32-1` **VERIFIED**; accuracy 68.800%; mean loss 41047.507; work 19,646,963,470; state 1,994,848 bytes; growth 0; clips 0.
- 2026-10-01T18:57:27.418859+00:00 — `precision-20261001/integer32-3` **STARTED**.
- 2026-10-01T18:57:56.288015+00:00 — `precision-20261001/integer32-2` **VERIFIED**; accuracy 74.975%; mean loss 38972.272; work 20,119,937,814; state 1,994,848 bytes; growth 0; clips 0.
- 2026-10-01T18:57:56.292906+00:00 — `precision-20261001/integer32-4` **STARTED**.
- 2026-10-01T18:58:18.549276+00:00 — `precision-20261001/integer32-3` **VERIFIED**; accuracy 67.575%; mean loss 43378.439; work 19,969,699,253; state 1,994,848 bytes; growth 0; clips 0.
- 2026-10-01T18:58:18.554752+00:00 — `precision-20261001/integer32-5` **STARTED**.
- 2026-10-01T18:58:46.331639+00:00 — `precision-20261001/integer32-4` **VERIFIED**; accuracy 78.900%; mean loss 38616.311; work 21,733,992,005; state 1,994,848 bytes; growth 0; clips 0.
- 2026-10-01T18:59:07.764884+00:00 — `precision-20261001/integer32-5` **VERIFIED**; accuracy 76.250%; mean loss 43022.302; work 19,593,908,549; state 1,994,848 bytes; growth 0; clips 0.
- 2026-10-01T18:59:07.770021+00:00 — `precision-20261001/campaign` **COMPLETE**.

## Precision campaign conclusion

All 25 runs completed, with independently recomputed checkpoint evaluations,
zero accumulator clipping, and an independently checked statistical summary.
The two adaptive budgets, fixed24, and integer32 produced identical final models
for every paired seed. Additional permanent accumulator width did not improve
this recipe at 20,000 examples.

| Policy | Five-seed accuracy | Mean final optimizer state |
|---|---:|---:|
| Adaptive, 12-byte cap | 73.30% ± 4.90 pp | 1,031,008 bytes |
| Adaptive, 24-byte cap | 73.30% ± 4.90 pp | 1,031,008 bytes |
| Fixed8, 24-byte cap | 74.65% ± 4.41 pp | 1,029,344 bytes |
| Fixed24, 24-byte cap | 73.30% ± 4.90 pp | 2,350,560 bytes |
| Integer32, 24-byte cap | 73.30% ± 4.90 pp | 1,994,848 bytes |

Adaptive used about 56.1% less final state than fixed24 while matching its final
models. The original 12-byte cap was not limiting these runs. Fixed8's mean loss
was 1,183.87 lower than adaptive24, but the paired 95% interval was
[−3,590.78, +1,223.03], so the apparent gain is inconclusive. Its mean counted
work was slightly higher, not lower. State figures exclude model weights,
datasets, transient buffers, allocator overhead and runtime memory.

Decision: retain adaptive12 as the reference recipe; do not increase its budget
or permanent accumulator width on this evidence. Fixed8 remains a candidate for
confirmation rather than a demonstrated winner. These results isolate implemented
precision policies, including their different exponent handling, not mantissa
width in every possible setting. They do not settle activation precision, other
training objectives, larger models, matched-work quality or SOTA.

- [Complete results with every seed](experiments/eat-o/precision-20261001/results.md)
- [Per-run machine-readable data](experiments/eat-o/precision-20261001/runs.csv)
- [Independent analysis](experiments/eat-o/precision-20261001/independent-analysis.json)
- Reproduction runner: `scripts/run-eat-o-precision.py`; analysis:
  `scripts/analyze-eat-o-precision.py`. Frozen copies accompany the records.
- Validation this round: five Python tests, Python compilation checks, and local
  precommit checks passed. No Rust training code changed in this precision round;
  the previous frozen, tested executable was used.

For subsequent experiments, create a new campaign ID, record the hypothesis and
controls before launching, and retain commands, failures and verified results.
A STARTED event without a terminal event is incomplete, never a pass. Use a new
output directory for reruns; do not overwrite existing reports or receipts.
Large local checkpoints need a separate backup if they must survive target-directory
cleanup; the compact data and checkpoint hashes are retained in this repository.

## Exact discrete credit campaign

Campaign `credit-20261001`: freeze the previous adaptive12, statistics-only,
4,096-coordinate, hysteresis-on, threshold-zero recipe. Compare approximate
backprop sensitivity with exact finite-change loss evidence, seeds 1–5,
20,000 fresh examples each, validation examples 1000–4999. Both routes use raw
sum caches for exact candidate scoring and accepted updates. No signal compression,
replay, tuning, official-test evaluation, or work-matched claim. Report every seed.
Primary contrast: probe minus backprop mean squared loss, paired 95% t interval;
accuracy and counted work reported separately. Validation remains reused.
A probe seed-1 control without raw caching must reproduce the same final model.
Each backprop seed must reproduce the prior hysteresis model. These are cache
correctness checks, separate from whether exact credit improves learning.
Raw sums are transient per-example working memory (138 i64 values for MNIST),
not checkpointed optimizer history. The work proxy counts scalar weight/activation
correction products as well as full contractions, but not all arithmetic.

- 2026-10-01T20:56:03.445324+00:00 — `credit-20261001/backprop-1` **STARTED**.
- 2026-10-01T20:56:03.445958+00:00 — `credit-20261001/backprop-2` **STARTED**.
- 2026-10-01T20:56:03.451118+00:00 — `credit-20261001/backprop-1` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'backprop', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '1', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/backprop-1.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/backprop-1.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.453200+00:00 — `credit-20261001/backprop-3` **STARTED**.
- 2026-10-01T20:56:03.453773+00:00 — `credit-20261001/backprop-2` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'backprop', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '2', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/backprop-2.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/backprop-2.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.457340+00:00 — `credit-20261001/backprop-3` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'backprop', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '3', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/backprop-3.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/backprop-3.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.457811+00:00 — `credit-20261001/backprop-4` **STARTED**.
- 2026-10-01T20:56:03.461721+00:00 — `credit-20261001/backprop-5` **STARTED**.
- 2026-10-01T20:56:03.465328+00:00 — `credit-20261001/backprop-4` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'backprop', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '4', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/backprop-4.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/backprop-4.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.467120+00:00 — `credit-20261001/backprop-5` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'backprop', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '5', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/backprop-5.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/backprop-5.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.467660+00:00 — `credit-20261001/probe-1` **STARTED**.
- 2026-10-01T20:56:03.471390+00:00 — `credit-20261001/probe-2` **STARTED**.
- 2026-10-01T20:56:03.475201+00:00 — `credit-20261001/probe-1` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'probe', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '1', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/probe-1.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/probe-1.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.477032+00:00 — `credit-20261001/probe-3` **STARTED**.
- 2026-10-01T20:56:03.477307+00:00 — `credit-20261001/probe-2` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'probe', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '2', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/probe-2.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/probe-2.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.479972+00:00 — `credit-20261001/probe-3` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'probe', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '3', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/probe-3.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/probe-3.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.482007+00:00 — `credit-20261001/probe-4` **STARTED**.
- 2026-10-01T20:56:03.483468+00:00 — `credit-20261001/probe-5` **STARTED**.
- 2026-10-01T20:56:03.488104+00:00 — `credit-20261001/probe-4` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'probe', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '4', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/probe-4.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/probe-4.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.490775+00:00 — `credit-20261001/probe_reference-1` **STARTED**.
- 2026-10-01T20:56:03.489661+00:00 — `credit-20261001/probe-5` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'probe', '--raw-cache', 'yes', '--precision', 'adaptive', '--budget', '1219584', '--seed', '5', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/probe-5.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/probe-5.checkpoint.json']' returned non-zero exit status 1..
- 2026-10-01T20:56:03.494176+00:00 — `credit-20261001/probe_reference-1` **FAILED**; Command '['/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/ternary_lab', '--data', '/home/brianklam/Desktop/Tritium/target/eat-o-data/mnist', '--history', 'statistics', '--replay', '0', '--coordinates', '4096', '--hysteresis', 'yes', '--threshold', '0', '--incremental', 'yes', '--route', 'probe', '--raw-cache', 'no', '--precision', 'adaptive', '--budget', '1219584', '--seed', '1', '--steps', '20000', '--eval-offset', '1000', '--eval-limit', '4000', '--report', '/home/brianklam/Desktop/Tritium/docs/experiments/eat-o/credit-20261001/probe_reference-1.json', '--checkpoint', '/home/brianklam/Desktop/Tritium/target/eat-o-campaigns/credit-20261001/probe_reference-1.checkpoint.json']' returned non-zero exit status 1..

## Exact credit launch correction

`credit-20261001` failed before training: all 11 attempts used a stale binary
copied while the new release build was still running, and rejected `--raw-cache`.
The FAILED events and commands are retained. No quality result came from that
campaign. The corrected `credit-20261002` uses the completed executable and a
preflight that rejects binaries missing the option before creating run records.
The experimental recipe and comparison remain unchanged.

- 2026-10-02T19:05:06.665754+00:00 — `credit-20261002/backprop-1` **STARTED**.
- 2026-10-02T19:05:06.667431+00:00 — `credit-20261002/backprop-2` **STARTED**.
- 2026-10-02T19:06:01.995968+00:00 — `credit-20261002/backprop-2` **VERIFIED**; accuracy 74.975%; mean loss 38972.272; work 3,204,926,422; state 1,030,176 bytes; growth 780; clips 0.
- 2026-10-02T19:06:02.365451+00:00 — `credit-20261002/backprop-3` **STARTED**.
- 2026-10-02T19:06:02.946971+00:00 — `credit-20261002/backprop-1` **VERIFIED**; accuracy 68.800%; mean loss 41047.507; work 3,203,190,434; state 1,031,840 bytes; growth 815; clips 0.
- 2026-10-02T19:06:02.972589+00:00 — `credit-20261002/backprop-4` **STARTED**.
- 2026-10-02T19:06:45.264322+00:00 — `credit-20261002/backprop-4` **VERIFIED**; accuracy 78.900%; mean loss 38616.311; work 3,205,539,815; state 1,031,008 bytes; growth 793; clips 0.
- 2026-10-02T19:06:45.299998+00:00 — `credit-20261002/backprop-3` **VERIFIED**; accuracy 67.575%; mean loss 43378.439; work 3,205,656,365; state 1,031,008 bytes; growth 783; clips 0.
- 2026-10-02T19:06:45.311807+00:00 — `credit-20261002/backprop-5` **STARTED**.
- 2026-10-02T19:06:45.314929+00:00 — `credit-20261002/probe-1` **STARTED**.
- 2026-10-02T19:07:24.633053+00:00 — `credit-20261002/backprop-5` **VERIFIED**; accuracy 76.250%; mean loss 43022.302; work 3,204,368,301; state 1,031,008 bytes; growth 793; clips 0.
- 2026-10-02T19:07:24.641073+00:00 — `credit-20261002/probe-2` **STARTED**.
- 2026-10-02T19:07:28.339044+00:00 — `credit-20261002/probe-1` **VERIFIED**; accuracy 65.875%; mean loss 45707.821; work 3,218,231,688; state 1,031,008 bytes; growth 779; clips 0.
- 2026-10-02T19:07:28.341028+00:00 — `credit-20261002/probe-3` **STARTED**.
- 2026-10-02T19:08:07.322787+00:00 — `credit-20261002/probe-2` **VERIFIED**; accuracy 67.075%; mean loss 46920.287; work 3,217,787,402; state 1,031,008 bytes; growth 749; clips 0.
- 2026-10-02T19:08:07.353780+00:00 — `credit-20261002/probe-4` **STARTED**.
- 2026-10-02T19:08:10.830114+00:00 — `credit-20261002/probe-3` **VERIFIED**; accuracy 65.500%; mean loss 46312.090; work 3,217,906,658; state 1,031,008 bytes; growth 732; clips 0.
- 2026-10-02T19:08:10.833533+00:00 — `credit-20261002/probe-5` **STARTED**.
- 2026-10-02T19:09:07.559503+00:00 — `credit-20261002/probe-4` **VERIFIED**; accuracy 64.975%; mean loss 47099.586; work 3,219,449,162; state 1,031,008 bytes; growth 765; clips 0.
- 2026-10-02T19:09:07.575460+00:00 — `credit-20261002/probe_reference-1` **STARTED**.
- 2026-10-02T19:09:10.840867+00:00 — `credit-20261002/probe-5` **VERIFIED**; accuracy 68.975%; mean loss 46197.267; work 3,217,402,530; state 1,031,840 bytes; growth 759; clips 0.
- 2026-10-02T19:11:21.600237+00:00 — `credit-20261002/probe_reference-1` **VERIFIED**; accuracy 65.875%; mean loss 45707.821; work 233,401,937,952; state 1,031,008 bytes; growth 779; clips 0.
- 2026-10-02T19:11:21.677219+00:00 — `credit-20261002/campaign` **COMPLETE**.

## Exact credit conclusion and commit checkpoint

The corrected `credit-20261002` campaign completed all 11 runs. Every checkpoint
passed independent integer evaluation, with zero clipping; an independent analysis
recomputed the paired comparison. Approximate evidence achieved 73.30% ± 4.90 pp;
exact finite-change evidence achieved 66.48% ± 1.60 pp. Exact minus approximate
mean loss was +5,440.04, paired 95% t interval [+2,180.13, +8,699.96]. Exact credit
therefore did not improve this recipe. This is reused-validation research, not a
universal statement about discrete optimization or a matched-work gate.

The raw-sum cache reproduced all five prior backprop models. Mean counted work
fell from 20,212,900,218.2 to 3,204,736,267.4 terms, about 6.3× less. The exact-probe
seed-1 cache control also reproduced its uncached model, with 3,218,231,688 versus
233,401,937,952 counted terms. These are arithmetic-work proxies, not measured
wall-time speedups or hardware qualification. The cache uses transient integer
sums; optimizer-state accounting does not include those buffers.

Decision: retain approximate evidence with hysteresis as the reference. Keep exact
finite-change scoring available for audits and future proposal calibration.
Quantization plateaus, example-specific benefits, and interactions among weights
are hypotheses for the poorer exact-credit result; this experiment did not isolate
them. A hybrid proposal/verification controller remains untested.

- [Exact-credit results and every seed](experiments/eat-o/credit-20261002/results.md)
- [Independent analysis](experiments/eat-o/credit-20261002/independent-analysis.json)
- [Failed launch explanation](experiments/eat-o/credit-20261001/README.md)

Current-source checks before the local commit: 19 Rust tests, scoped Clippy with
warnings denied, and five Python tests passed. The Spark test profile could not
run with this account, so the parent executed the named checks directly. The
commit hook checks the exact staged tree; full workspace CI, hardware performance,
release qualification and production integration are not claimed.

The future credit runner now preflights both the CLI option and the executable's
compiled source digest before creating a campaign. The corrected campaign itself
used the earlier option check; a separate source-binding receipt verifies its
frozen executable reports against its frozen sources. Existing receipts are not
rewritten to imply a stronger preflight than actually ran.

## Coverage × fractional credit: factorial-20261002

Frozen before launch: four arms (4096 or 101632 coordinates × 0 or 11
fractional bits), five paired seeds 1–5, 20000 training examples each.
All use approximate backprop, sequential updates, adaptive precision, a
1219584-byte state budget, statistics-only history, hysteresis, threshold zero,
and exact raw-cache scoring. No tuning or selection; report every arm.
Same reused validation slice (offset 1000, count 4000); official test untouched.
This is equal-data research, not matched-work or SOTA qualification.

Q11 scales the sensitivity numerator before division by the fixed forward
scales, preserving its fractional part exactly for this MNIST architecture.
Thresholds, block noise, evidence, and exact-benefit audit quantities share the
same units. Adaptive bank rounding remains, and its growth/coarsening under
this unchanged memory cap is part of the intervention. Coverage also changes
EMA time constants measured in examples and repeated sequential interactions.

Protocol, source/binary/data hashes, commands, reports, and independent evaluation
receipts: `docs/experiments/eat-o/factorial-20261002/`. Checkpoints stay in the
matching local target campaign directory. Every sparse/integer model must equal
its prior credit-20261002 backprop control. Before launch: 21 Rust tests and scoped
Clippy passed, including fractional arithmetic, threshold scaling, invalid-bit
rejection, and exact checkpoint resume. No new floating-point training path.
- 2026-10-02T20:50:56.927527+00:00 — `factorial-20261002/sparse_int-1` **STARTED**.
- 2026-10-02T20:50:56.927647+00:00 — `factorial-20261002/sparse_int-2` **STARTED**.
- 2026-10-02T20:51:44.820338+00:00 — `factorial-20261002/sparse_int-2` **VERIFIED**; accuracy 74.975%; mean loss 38972.272; work 3,204,926,422; state 1,030,192 bytes; growth 780; clips 0.
- 2026-10-02T20:51:44.824993+00:00 — `factorial-20261002/sparse_int-3` **STARTED**.
- 2026-10-02T20:51:46.811443+00:00 — `factorial-20261002/sparse_int-1` **VERIFIED**; accuracy 68.800%; mean loss 41047.507; work 3,203,190,434; state 1,031,856 bytes; growth 815; clips 0.
- 2026-10-02T20:51:46.833389+00:00 — `factorial-20261002/sparse_int-4` **STARTED**.
- 2026-10-02T20:52:37.204868+00:00 — `factorial-20261002/sparse_int-3` **VERIFIED**; accuracy 67.575%; mean loss 43378.439; work 3,205,656,365; state 1,031,024 bytes; growth 783; clips 0.
- 2026-10-02T20:52:37.210290+00:00 — `factorial-20261002/sparse_int-5` **STARTED**.
- 2026-10-02T20:52:38.361984+00:00 — `factorial-20261002/sparse_int-4` **VERIFIED**; accuracy 78.900%; mean loss 38616.311; work 3,205,539,815; state 1,031,024 bytes; growth 793; clips 0.
- 2026-10-02T20:52:38.366053+00:00 — `factorial-20261002/sparse_frac-1` **STARTED**.
- 2026-10-02T20:53:21.381883+00:00 — `factorial-20261002/sparse_int-5` **VERIFIED**; accuracy 76.250%; mean loss 43022.302; work 3,204,368,301; state 1,031,024 bytes; growth 793; clips 0.
- 2026-10-02T20:53:21.388967+00:00 — `factorial-20261002/sparse_frac-2` **STARTED**.
- 2026-10-02T20:53:31.236016+00:00 — `factorial-20261002/sparse_frac-1` **VERIFIED**; accuracy 74.475%; mean loss 41611.395; work 3,201,666,147; state 1,219,056 bytes; growth 610; clips 0.
- 2026-10-02T20:53:31.241163+00:00 — `factorial-20261002/sparse_frac-3` **STARTED**.
- 2026-10-02T20:54:14.202100+00:00 — `factorial-20261002/sparse_frac-2` **VERIFIED**; accuracy 72.600%; mean loss 41887.311; work 3,204,730,021; state 1,219,056 bytes; growth 668; clips 0.
- 2026-10-02T20:54:14.207226+00:00 — `factorial-20261002/sparse_frac-4` **STARTED**.
- 2026-10-02T20:54:20.952726+00:00 — `factorial-20261002/sparse_frac-3` **VERIFIED**; accuracy 72.375%; mean loss 40023.965; work 3,200,701,036; state 1,219,056 bytes; growth 637; clips 0.
- 2026-10-02T20:54:20.958355+00:00 — `factorial-20261002/sparse_frac-5` **STARTED**.
- 2026-10-02T20:55:02.187507+00:00 — `factorial-20261002/sparse_frac-4` **VERIFIED**; accuracy 72.100%; mean loss 39107.691; work 3,201,011,897; state 1,219,056 bytes; growth 677; clips 0.
- 2026-10-02T20:55:02.189857+00:00 — `factorial-20261002/dense_int-1` **STARTED**.
- 2026-10-02T20:55:13.172584+00:00 — `factorial-20261002/sparse_frac-5` **VERIFIED**; accuracy 75.000%; mean loss 40972.145; work 3,203,879,236; state 1,219,056 bytes; growth 675; clips 0.
- 2026-10-02T20:55:13.179935+00:00 — `factorial-20261002/dense_int-2` **STARTED**.
- 2026-10-02T21:05:50.407499+00:00 — `factorial-20261002/dense_int-1` **VERIFIED**; accuracy 73.100%; mean loss 37600.051; work 30,771,544,011; state 1,037,680 bytes; growth 3113; clips 0.
- 2026-10-02T21:05:50.413166+00:00 — `factorial-20261002/dense_int-3` **STARTED**.
- 2026-10-02T21:06:02.191462+00:00 — `factorial-20261002/dense_int-2` **VERIFIED**; accuracy 73.750%; mean loss 40401.022; work 30,822,623,656; state 1,037,680 bytes; growth 3111; clips 0.
- 2026-10-02T21:06:02.196947+00:00 — `factorial-20261002/dense_int-4` **STARTED**.
- 2026-10-02T21:14:18.713577+00:00 — `factorial-20261002/dense_int-3` **VERIFIED**; accuracy 63.725%; mean loss 42539.210; work 30,735,239,436; state 1,037,680 bytes; growth 3109; clips 0.
- 2026-10-02T21:14:18.732808+00:00 — `factorial-20261002/dense_int-5` **STARTED**.
- 2026-10-02T21:14:37.194881+00:00 — `factorial-20261002/dense_int-4` **VERIFIED**; accuracy 73.875%; mean loss 40783.679; work 30,780,309,036; state 1,037,680 bytes; growth 3105; clips 0.
- 2026-10-02T21:14:37.197730+00:00 — `factorial-20261002/dense_frac-1` **STARTED**.
- 2026-10-02T21:28:27.996228+00:00 — `factorial-20261002/dense_int-5` **VERIFIED**; accuracy 76.850%; mean loss 37523.807; work 30,756,080,859; state 1,037,680 bytes; growth 3102; clips 0.
- 2026-10-02T21:28:28.005103+00:00 — `factorial-20261002/dense_frac-2` **STARTED**.
- 2026-10-02T21:30:57.588357+00:00 — `factorial-20261002/dense_frac-1` **VERIFIED**; accuracy 72.875%; mean loss 42308.117; work 30,792,846,953; state 1,219,056 bytes; growth 2123; clips 0.
- 2026-10-02T21:30:57.609024+00:00 — `factorial-20261002/dense_frac-3` **STARTED**.
- 2026-10-02T21:42:22.903723+00:00 — `factorial-20261002/dense_frac-2` **VERIFIED**; accuracy 74.900%; mean loss 41791.349; work 30,695,035,839; state 1,219,056 bytes; growth 2238; clips 0.
- 2026-10-02T21:42:22.908528+00:00 — `factorial-20261002/dense_frac-4` **STARTED**.
- 2026-10-02T21:44:32.892396+00:00 — `factorial-20261002/dense_frac-3` **VERIFIED**; accuracy 68.325%; mean loss 42078.528; work 30,692,602,085; state 1,219,056 bytes; growth 2773; clips 0.
- 2026-10-02T21:44:32.903068+00:00 — `factorial-20261002/dense_frac-5` **STARTED**.
- 2026-10-02T21:55:17.386439+00:00 — `factorial-20261002/dense_frac-4` **VERIFIED**; accuracy 64.825%; mean loss 43980.648; work 30,729,970,889; state 1,219,056 bytes; growth 2029; clips 0.
- 2026-10-02T21:57:21.062927+00:00 — `factorial-20261002/dense_frac-5` **VERIFIED**; accuracy 73.025%; mean loss 40529.823; work 30,643,337,649; state 1,219,056 bytes; growth 2552; clips 0.
- 2026-10-02T21:57:21.068516+00:00 — `factorial-20261002/campaign` **COMPLETE**.

## Coverage × fractional credit: completed conclusion

All 20 runs completed, with five paired seeds per arm and 20,000 training examples per run. Every checkpoint passed separate integer evaluation; the independent analyzer checked source/binary binding, report/checkpoint identities, the historical controls, means, standard deviations, and paired contrasts. No runs failed and no accumulator clipping occurred.

| Coverage | Credit | Accuracy, mean ± SD | Mean loss | Mean counted work |
|---|---|---:|---:|---:|
| 4096 | whole units | 73.300% ± 4.896 pp | 41007.366 | 3,204,736,267 |
| 4096 | Q11 | 73.310% ± 1.328 pp | 40720.501 | 3,202,397,667 |
| 101632 | whole units | 72.260% ± 4.986 pp | 39769.554 | 30,773,159,400 |
| 101632 | Q11 | 70.790% ± 4.120 pp | 42137.693 | 30,710,758,683 |

Neither increased coverage nor fractional credit demonstrated an improvement in this recipe. All five exploratory paired loss intervals include zero. Sparse fractional credit nearly tied the original mean accuracy; its smaller observed seed spread is not a confirmed variance improvement from five seeds. Dense fractional credit had the lowest mean accuracy. Dense/integer used 9.60 times the sparse/integer counted work. These results do not close the gap to the earlier 91.19% STE+Adam reference, which was not rerun in this campaign.

Interpretation limits: Q11 changes both pre-accumulation sensitivity resolution and the rounding/coarsening behavior of the evidence banks under the same byte cap. Fractional arms ended near that cap. Dense sweeps change visit-based EMA timescales and always start at coordinate zero, whereas sparse tiles rotate. Thus this is a test of these implemented policies, not proof that coverage or fractional information is intrinsically useless. Reused validation and unadjusted intervals remain exploratory; the official test set was untouched.

Decision: retain sparse whole-unit credit as the reference. Keep the new fractional mode opt-in. The next proposed direction is controller normalization and time-scale calibration, including a simpler Bop-inspired ternary controller; that experiment has not been run. No model promotion, LM advancement, or SOTA claim.

Validation: 21 Rust example tests, scoped Clippy with warnings denied, five Python tests, Python syntax checks, and all 20 separate checkpoint evaluations passed. Default-path controls also matched all prior evidence banks, visit/cooldown/direction metadata, cursor, and RNG state. The added configuration field increases reported allocation by 16 bytes without changing those control trajectories.

[Complete results](experiments/eat-o/factorial-20261002/results.md) · [Paired contrasts](experiments/eat-o/factorial-20261002/independent-analysis.json) · [Control-state comparison](experiments/eat-o/factorial-20261002/control-state.json)

## Controller audit: controller-audit-20261002

Read-only audit of all 20 frozen factorial checkpoints, plus source-derived timing. No new training. Tests snapshot shared-noise veto prevalence, effective EMA timescales, and reset counts. Snapshot predicates are not historical rejection rates or evidence of a quality fix.

- 2026-10-02T22:10:33.328407+00:00 — `controller-audit-20261002` **STARTED**.
- 2026-10-02T22:12:41.526266+00:00 — `controller-audit-20261002` **VERIFIED**: 20 checkpoint hashes and gate counts checked. Shared noise vetoed 95.82% of positive dual-evidence mature input candidates and 98.37% of output candidates in reference snapshots. This is not a historical rejection rate or a causal quality finding. Nominal fast/slow memory shortens by 24.81× at dense coverage.

[Audit and next test](experiments/eat-o/controller-audit-20261002/results.md). No training-policy change; next proposed step is decision-time instrumentation, followed by a normalization-only ablation.

## 2026-12-22 · Full-coverage finite differences

The [protocol](experiments/eat-o/discrete-20261222/protocol.md) tests all
coordinates against the same frozen integer model. It separates legal endpoint
and adjacent-transition loss signals, final output rounding, residual retention,
physically packed state and paired controls. Training research only.

[Results and all 103 trials](experiments/eat-o/discrete-20261222/results.md)
include 10 independently regenerated carry controls. Adjacent legal loss
differences on integer pre-division logits came close to the FP32 master
control on MNIST. A two-byte representation saturated and lost accuracy.

## 2026-12-22 · Evidence range and streamed updates

The [range protocol](experiments/eat-o/range-20261222/protocol.md) freezes
a follow-up to the saturation seen with packed state. It also tests exact
sparse accumulation, mandatory zero crossings and adaptive rate limits.

[All 78 trials and outcomes](experiments/eat-o/range-20261222/results.md)
include an exact streamed identity check. Two-byte range choices recovered
the earlier accuracy on this split. The adaptive and mandatory-zero arms
lost accuracy. No production default changed.

## 2026-12-22 · Independent SALT planes

The [plane protocol](experiments/eat-o/planes-20261222/protocol.md)
extends integer adjacent-trit credit to two-plane learning. Progressive
growth and output-only refinement are compared with full P2 training.

[Measured results](experiments/eat-o/planes-20261222/results.md)
include the model capacity caveat, plane-specific transition counts,
and exact one-plane trajectory replay. Output-only growth was the most
economical of the measured additions in optimizer bytes.

## 2026-12-22 · Capacity-matched training controls

[Protocol](experiments/eat-o/matched-20261222/protocol.md) for the
two-plane STE and integer comparison, including conventional SGD,
teacher hints, output-only growth and a NITI-style int8 update.

[Results](experiments/eat-o/matched-20261222/results.md) cover all 92 trials.
Full P2 finite and FP32 STE matched mean accuracy on this split. Same-state
STE was faster with fewer reversals. The NITI-style int8 control and
continuous SGD reached higher accuracy.

## 2026-12-22 · Integer signal precision

[Protocol](experiments/eat-o/signal-20261222/protocol.md) for saturation
and binning in the forward activation, quantizing the output error,
adaptive scale learning and direction-sensitive transition thresholds.
Hold all use of the evaluation records outside training.

[All 114 trials](experiments/eat-o/signal-20261222/results.md) show a
large gain from reducing the output denominator. Each learned denominator
ended at the lower limit. The original STE comparisons used fixed scale,
so a matched scale test is needed before drawing an optimizer conclusion.

## 2026-12-22 · Matched output scale

[Protocol](experiments/eat-o/scale-20261222/protocol.md) for equal
learning-rate and scale searches under finite credit, same-bank STE
and FP32-master STE. Select both the rate and scale before reporting
paired validation results.

[Results and counterexamples](experiments/eat-o/scale-20261222/results.md)
cover all 237 trials. Finite P2 at divisor 6 led the matched validation
comparison. Same-bank STE was faster, made fewer reversals at 6, and
led on accuracy at 18. Freeze the selected configurations before testing.

## 2026-12-22 · Frozen scale evaluation

[Protocol](experiments/eat-o/transfer-20261222/protocol.md) for terminal
MNIST test evaluation and transfer to Fashion-MNIST. Lock settings to the
preceding validation runs. Do not use test data to change the methods.

[Terminal results](experiments/eat-o/transfer-20261222/results.md) include
70 independent test evaluations and all validation model hashes. Finite
P2 beat the two selected STE configurations on MNIST. The Fashion-MNIST
interval against the i16 STE control included zero. Keep the test scores
out of tuning.

## 2026-12-22 · Compact finite P2 replay

[Ten frozen training replays](experiments/eat-o/compact-20261222/README.md)
matched all 20,326,400,000 evidence-word comparisons. The compact
representation removes three cached bytes per edge, reducing persistent
model and optimizer storage by 42.9%. CPU timing favored different
implementations on the two datasets. The reconstruction only applies
to the fixed, zero-hysteresis research rule.

## 2026-12-23 · CUDA Rust finite P2 replay

[All ten 20,000-step runs and ten midpoint resumes](experiments/eat-o/compact-20261222/README.md#rtx-4090-replay-on-2026-12-23-utc)
matched the frozen CPU checkpoints. Both datasets passed short memcheck
and synccheck runs. The event median was 142.346 ms for a full replay,
excluding setup, transfers and validation. This result covers a research
rule with two i16 counters per edge and zero hysteresis.

## 2026-12-23 · State and transition comparisons

The [state study](experiments/eat-o/p2-state-20261223/results.md) and
[rounding study](experiments/eat-o/p2-rounding-20261223/results.md)
found that compressing both evidence fields to bytes lost accuracy.
Stochastic rounding retained more small updates and increased reversals.
The [joint direct rule](experiments/eat-o/p2-levels-20261223/results.md)
used one 16-bit word per edge but trailed matched STE. The
[layer-rate study](experiments/eat-o/p2-layer-rates-20261223/results.md)
selected the same hidden and output shifts for the direct rule.

## 2026-12-26 · Credit across quantized activation boundaries

[Probe3](experiments/eat-o/p2-probes-20261226/results.md) improved MNIST
validation accuracy by 0.745 percentage points and Fashion-MNIST by 1.795
over adjacent direct credit. Every direct arm kept 16 bits per edge and
moved by at most one level. The eight-level probe gained 2.510 points
on clothing and remained 0.410 below STE. Wider probes cost CPU time.
None of the 112 runs used a test file. Keep this research separate from
the public optimizer and its CUDA checkpoint contract.

## 2026-12-27 · Average the loss across one activation bin

The [bin-credit study](experiments/eat-o/p2-bin-credit-20261227/results.md)
averaged legal finite loss changes over all 768 integer remainders in
the current nonnegative hidden bin. With the previous probe's shifts
it gained 0.930 percentage points on clothing and lost 0.520 on digits.
The validation-selected bin rule beat the matched joint STE by 0.590
points on Fashion-MNIST and trailed by 0.425 on MNIST. It used 16 bits
per edge and reversed direction less often. Keeping half the excess
evidence gave mixed results. All 132 jobs used training files only.
These observations on reused validation splits do not change the
public optimizer.

## 2026-12-27 · Locked test of direct bin credit

The [official test split comparison](experiments/eat-o/p2-bin-test-20261227/results.md)
covered 120 models and 1.2 million predictions. The five prior seeds
retained the clothing advantage over the joint STE. On the ten new
seeds the direct bin rule won only three clothing pairs and trailed STE
by 0.168 points on average. It lost all ten digit pairs by 0.513 points
on average. It beat the earlier direct probe in every new pair and made
82.46% fewer weight reversals on digits and 83.70% fewer on clothing
than the joint STE. Both used 16 bits per edge. All rates were frozen
before testing. Keep these results separate from GPU and production
claims.

## 2026-12-28 · Four-lag byte prediction

The [study guide](research/ternary-paper-series.md) gives the CPU command,
corpus construction, estimator and limitations for `74f60a03`. The Rust
example has 262,144 parameters and uses batches of 128 for 1,500 updates
per seed. Evaluation covers 17,056 bytes minus four initial context bytes.
All four modes used the same five initializations and batches.

| Method | Mean bits per byte ↓ | Moves across five seeds | Reversals | Optimizer or master bytes |
|---|---:|---:|---:|---:|
| Bounded continuous SGD | 5.53690 | — | — | 0 |
| Public Eat | 5.78163 | 10,566 | 5,682 | 1,048,576 |
| STE with float master | 5.78961 | 10,561 | 5,743 | 1,048,576 |
| Eat with finite secants | 5.79754 | 6,994 | 2,293 | 1,048,576 |

A reversal changes direction relative to the last move of that coordinate.
Finite credit reduced the reversal fraction from 54.4% of moves under STE
to 32.8%, while its mean loss rose slightly. Bounded SGD had the lowest
loss. Every arm also used a 1 MiB f32 model buffer and a 1 MiB gradient
or credit buffer. No training memory saving was demonstrated. This small
additive model uses floating-point softmax. It cannot establish performance
on transformers or integer-only training.

## 2026-12-28 · Transformer carry and plane schedules

See [the study tables and reproduction commands](research/paper-findings.md)
for the 60-run precision sweep, 15-run growth sweep, 35-run follow-up and
15-run range control. The latter three include ten repeat controls in
total. Eight-bit carry was competitive with STE on this small corpus.
The second plane needed a much larger update to move regularly. Starting
both planes together beat delayed growth in the matched 16× comparison.
Continuous SGD won with matched range and increased step. The shared
AdamW parameters and the research implementation limit generalization.

## 2026-12-28 · Larger transformer and fresh text

The [WikiText-2 study](research/wikitext-carry.md) covers a three-layer,
278,080-position byte transformer, 91 executions including six repeats,
and the frozen-base control. Earlier 500-step observations did not predict
when the first plane began to move. On five follow-up seeds, frozen 8-bit
carry averaged 3.08304 bits/byte versus 3.09000 for its matching STE master.
The difference changed sign between discovery and follow-up. Continuous
SGD remained ahead. Use the linked panel definitions and paired differences.

## 2026-12-28 · Pretrained projections and selective plasticity

See [the pretrained-base study](research/pretrained-plasticity.md) for
two independent million-position checkpoints, discovery and held seeds,
frozen shared-parameter controls, process peaks and exported corrections.
Fixed random quarters beat the rotating gradient policy across the held
pairs. When every original parameter was frozen, the fixed quarter trailed
dense carry and STE slightly. Persistent optimizer savings greatly exceeded
the measured process RSS reduction.

## 2026-12-28 · Frozen-base plasticity and matched LoRA

See the [writing guide and run inventory](research/plasticity-frontier.md)
and [device checks](research/frontier-systems.md). The 1.16M WikiText
panel crossed 90% of retuned dense gain at 5% on average and 6% across
all three final seeds. The larger base and Rust transfer required more.
LoRA led at 29,952 trainable values. Compact carry led at matched adapter
plus optimizer bytes on the final WikiText panel. Preserve the weaker
initial dense control, rate changes and all failed launches in the guide.

## 2026-12-29 · Adaptive evidence, reduced-precision LoRA and schedule order

[Writing guide, methods and run ledger](research/adaptive-evidence.md).
Across 154 adapter runs, the most consistent finding was the advantage
of gradual freezing over equal-work flat and growing schedules in the
paired order study. The ranking rules failed to beat stable random
membership consistently. Preserve the unstable 8-bit moment result,
the zero-change 33M pilot and the four-thread replay discrepancy.
The checked CUDA training bridge completed 30 monitored updates.

## 2026-12-29 · Plasticity versus rate decay and controlled reactivation

[Full five-paper ledger](research/consolidation.md). 155 adapter runs
including six pilots. The preferred decay mechanism changed with starting
rate. A loss trigger detected entry into Rust on three seeds. Forcing a
second opening improved prose recovery while sacrificing Rust retention.
The 33M single-seed residual ranking reversed the small-model ordering.
Packed CPU parity and 30 resident CUDA updates passed. Timing remains open.

## 2026-12-29 · Joint continual adaptation

[Four combined questions, 93 runs, full controls and evidence ledger](research/joint-plasticity.md).
Window detection found both switch directions, but reopening on every
event hurt retention. Selective joint adaptation beat fixed 12% on final
two-domain BPB, and fixed 25% beat joint on three standalone pairs.
The historical index now covers 730 rows across four campaigns.

## 2026-12-30 · Persistent correction banks

[Combined fixed-budget study and writing guide](research/ternary-memory.md).
222 adapter runs including 33 pilots. Serial replay of 30 packed banks
reproduced the original routing and final losses. Protected corrections
helped retention on the small model. Separate BF16 LoRA adapters led
at the two smaller ceilings and on the larger models. Stage boundaries
were supplied. No production admission or throughput change.

## 2026-12-30 · Ternary factors and autonomous routing

[Paper guide and 265-row ledger](research/autonomous-rank.md).
Direct rank-24 EAT-O improved over rank 4, but trailed BF16 on the
automatic main panels. Preserve the failed high-rate pilot, destructive
merge results and the seed-128 eviction. Nine cold images reproduced
their scores. The SM89 synthetic route and update test passed 144 steps.

## 2026-12-30 · Counterfactual value and paired factors

[156-run methods, controls, failures and outcomes](research/evidence-value.md).
Both factors received first-step gradients. Initial validation gains
did not replicate. Historical value improved ternary eviction decisions
over LRU on the first panel and two of three follow-up pairs. Native
projection and gradient correctness passed. Quiet timing remains open.
