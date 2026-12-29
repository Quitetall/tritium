# Paper V · Detecting a change and deciding whether to reopen

Follow-up to [consolidation](consolidation.md). This study combines rate
control, evidence ranking, bidirectional detection and randomized continual
adaptation. It uses one frozen base, shared streams and schedule replays.
The controller is hand-designed. No meta-optimizer was trained.

## First figure · The detection failure and its correction

Each alternating stream starts in WikiText and switches four times
between prose and Rust, ending in prose. Sample eight 64-target windows
per update. Shuffle five unequal durations with the adaptation seed.
Use 65/80/95/110/125 updates for seeds 91–93 and 52/73/99/118/133 for
subsequent seeds. Each run receives 475 updates. The boundary labels go
to the evaluator and the oracle. Ordinary controllers see the current
minibatch and past statistics. A hit must occur in the first ten updates
after the switch. Extra events and missed switches are counted separately.

| Detector | Seeds | Into Rust | Return to prose | Extra events |
|---|---|---:|---:|---:|
| Upward loss only | 91–93 | 6/6 | 0/6 | 1 |
| Two-sided loss | 91–93 | 5/6 | 0/6 | 4 |
| Two-sided loss or byte drift | 91–93 | 5/6 | 0/6 | 5 |
| Adjacent byte windows, same streams | 91–93 | 6/6 | 6/6 | 0 |
| Adjacent byte windows, fresh streams | 94–96 | 6/6 | 6/6 | 0 |

Start with the failed detector. Compare current loss to its prior
exponential mean, updated with coefficient .05. Signal above 1.25 or
below .8 times the mean, or when byte total variation exceeds .30
against an exponential histogram. Ignore the first 25 updates and use
a 30-update cooldown. Reset the reference on detection. Rapid loss
decreases while learning Rust can trigger another event inside Rust.

The replacement compares normalized target-byte histograms over the
latest four batches and the preceding 24. Trigger above .18 total
variation and clear the buffer. On seeds 94–96 the delay was one to
three updates. Separate uninterrupted WikiText and Rust runs test false
events. Those were identical-domain streams for 475 updates each.
The detector cannot fire for the first 27 samples after a reset.
Byte statistics are input signals, not optimizer-local evidence. These
two domains differ substantially in syntax. The study does not establish
detection of topic changes within a language.

## Controller and paired controls

Use the frozen seed-32 transformer, 1,038,336 ternary projection positions
in 4,056 blocks. Apply an additive half-amplitude correction with the
existing carry8 rule. Refresh every ten steps and immediately on a
reopening event. If time since reopening is a, set target fraction
f = max(.06, .25 − .19a/60). Let r be the share of trit moves reversing
the preceding nonzero direction within the previous interval. Set
p = clip((r − .10)/.40, 0, 1). Activate the nearest whole-block count
for min(.25, f × (1 + .25p)). Use the trit-coordinate rate
(256 + 768 max(0, 1 − a/60)) × (1 − .5p). The reversal adjustment can
raise the count above the nominal floor. These constants were chosen
for the experiment, not fitted to held-out performance.

When shrinking, retain the blocks with highest score. Add mean absolute
carry residual divided by 128 to net absolute displacement per move,
then subtract reversals per move. Use a denominator of at least one.
High scores favor persistent motion and unresolved evidence. Break
ties by block ID. When growing, keep incumbents and fill from a static
random ordering. Clear residuals on eviction and preserve the learned
D2 corrections. Reopened blocks start with zero residual. The random
control uses the same counts and rates with nested random membership.
The residual-only control uses just the first score term.

The replay rate control holds a fixed random 25% mask and scales the
rate to preserve active count × rate. The replay mask control fixes rate
1024 and rounds the count to match that product, so it can fall below
6%. Neither replay is a standalone optimizer. The 6% flat control always
uses 1024. Disabling reopening still permits the initial consolidation
schedule. Oracle means exact switch times, not an upper bound on quality.

**Resource accounting.** The full correction is 259,584 bytes. At the
1,014-block cap the active IDs and residuals require 267,696 bytes.
The research implementation also tracks interval-start trits, directions
and two int32 counters, 520 bytes per active block, plus a fixed random
ordering and detector history. The 28 FP32 histograms use 28,672 bytes.
These are logical buffers. The harness retains diagnostics even for
controls. Gradients are dense. No inference-speed or peak-memory saving
is established by a smaller active fraction.

## Paper III and V · Outcomes and interpretation

Primary endpoint is the unweighted mean of final WikiText and Rust
validation bits per byte (BPB, lower is better). Both use 1,024 fixed
windows per domain. The secondary endpoint averages the current domain's
BPB at each of five stage ends on every eighth validation window. It
emphasizes adaptation to the latest stream. It is not interchangeable
with retaining both domains. Report both, with component scores.

| First panel, 91–93 | Final mean | Stage mean | Mean active % |
|---|---:|---:|---:|
| Joint controller | 3.40958 | 3.20646 | 13.41 |
| Random replay | 3.41801 | 3.19780 | 13.41 |
| Residual replay | 3.46440 | 3.16428 | 13.41 |
| Rate replay | 3.35969 | 3.18835 | 25.00 |
| Mask replay | 3.43853 | 3.25793 | 5.29 |
| Loss only, two directions | 3.38459 | 3.21268 | 12.98 |
| Upward loss only | 3.43315 | 3.23655 | 12.35 |
| Reopening off | 3.70692 | 3.35659 | 8.53 |
| Oracle boundaries | 3.70251 | 3.19261 | 15.18 |
| Flat 6% | 4.22114 | 3.27556 | 5.99 |

On the original streams replacing the detector improved stage mean to
3.19373 but worsened retention to 3.65945. Detecting the easier return
and automatically reopening weights can erase useful Rust corrections.

| Window detector, 94–96 | Final mean | Stage mean | Mean active % |
|---|---:|---:|---:|
| Joint controller | 3.67534 | 3.20803 | 15.09 |
| Random replay | 3.67842 | 3.21657 | 15.09 |
| Residual replay | 3.71319 | 3.18726 | 15.09 |
| Rate replay | 3.64020 | 3.20424 | 25.00 |
| Mask replay | 3.79380 | 3.22339 | 6.68 |
| Reopening off | 3.81038 | 3.37933 | 8.52 |
| Oracle boundaries | 3.68588 | 3.19674 | 15.10 |
| Flat 6% | 4.42661 | 3.28285 | 5.99 |

### Second figure · Reopen only for a harder transition

After a byte shift compare mean training loss over the same four recent
and 24 older batches. Reopen only above a ratio of 1.05. In seeds 97–99
the detector found all 12 changes. The policy reopened for the six Rust
entries and declined the six returns. Replays borrow its decisions.
The upward-only and rate and mask replays were added after inspecting
the first four arms.

| Policy, 97–99 | Final prose | Final Rust | Final mean | Stage mean | Active % |
|---|---:|---:|---:|---:|---:|
| Selective joint | 3.07175 | 3.77584 | 3.42380 | 3.25540 | 11.86 |
| Always reopen | 2.93202 | 4.39497 | 3.66349 | 3.19637 | 15.10 |
| Reopening off | 2.93801 | 4.52866 | 3.73334 | 3.37111 | 8.54 |
| Random replay | 3.04861 | 3.84076 | 3.44468 | 3.25566 | 11.86 |
| Rate replay | 3.04943 | 3.74111 | 3.39527 | 3.23423 | 25.00 |
| Mask replay | 3.23073 | 3.71408 | 3.47241 | 3.32797 | 4.40 |
| Upward loss only | 3.06546 | 3.79150 | 3.42848 | 3.24686 | 12.39 |

Selective reopening improved the final mean by .23970 BPB against
always reopening, at a .13973 prose cost. It beat random membership in
all three pairs. The much simpler upward loss trigger nearly matched
the final result. Fixed-mask rate replay beat joint in all three pairs
while using more active positions. A replay needs another run's schedule,
so use the independent comparison below to judge deployability.

### Third figure · Standalone comparison

No schedule is borrowed in this panel. Each arm calculates its own loss,
reversals and target exposure, using the same window test and 1.05 loss
filter. For fixed membership, multiply the controller's rate by target
count / fixed count, capped at 1024. All three methods detected four
switches and acted on the two Rust entries per seed. For fixed masks
acting means restarting the rate schedule. It never changes membership.

| Seeds 100–102 | Active % | Prose | Rust | Final mean | Stage mean |
|---|---:|---:|---:|---:|---:|
| Fixed 12% | 12.01 | 3.00054 | 3.85016 | 3.42535 | 3.22078 |
| Joint | 11.82 | 3.08175 | 3.74996 | 3.41585 | 3.25109 |
| Fixed 25% | 25.00 | 3.07145 | 3.72217 | 3.39681 | 3.24492 |

All three seeds gave the same final ordering. Joint improved .00950 BPB
over fixed 12% at similar average activity, but both peak capacity and
rate clipping differ. Fixed 25% improved .01905 over joint. Fixed 12%
had the best stage mean. Use fixed 25% as the next retention baseline
and fixed 12% as the adaptation baseline. Avoid a claim of superiority
for dynamic membership. Repeat with an equal peak and a cap on total
updates, multiple independently pretrained bases and unrelated corpora.

### Limits and reproduction

This is exploratory research on reused validation targets. Seeds vary
batch streams, ordering and rounding, not pretraining. Some duration
permutations recur across panels, including seeds 97 and 100. The two
streams are distinguishable by byte statistics. No schedule selection
uses validation during training. Earlier panels informed later designs.
The loss signals do not measure semantic novelty. Historical comparisons
in [the index](ternary-paper-series.md) have different endpoints and
must not be pooled.

- Base revision 94a88927. Controller and paper analysis revisions
  e20c3469, ce2e6301 and db85fff8. Some jobs started with working
  changes before commit. The retained launch scripts and logs identify
  commands, source hashes at launch, machine and starting revision.
- Local evidence directory A is
  `/mnt/data/artifacts/Tritium/keep/joint-plasticity-1230`. Runs occurred
  on 2026-12-29 UTC. The folder suffix is an identifier. Read plan.md,
  plan-window.md, plan-decision.md, plan-rate.md and plan-online.md in
  that order. Each launch has a script, log and exit status. Use
  verified.json and all-runs.csv for the final inventory.
- Four new panels comprise 30 initial runs, 33 window runs including
  three repeats and six uninterrupted controls, 21 decision runs and
  nine standalone runs. The 730-row index also maps 328 earlier
  frontier, 154 adaptive and 155 consolidation rows to their original
  receipts. The historical SHA-256 digests, seeds, checkpoints and
  scores were verified. Repeated configurations remain distinct rows.
- Intel Core i9-14900K, single-thread CPU per run, PyTorch 2.11.0+cu130.
  The seed-32 checkpoint has SHA-256
  `116de9aa9a7a0631e26c6fe824690746be59184185fa8b5c633dce9295ad1130`.
  See [the base study](plasticity-frontier.md) for WikiText and Rust
  split construction. The Rust manifest matched the consolidation study.
  Batch, rounding and mask generators use offsets 800, 900 and 1000.
  Within a paired panel, the SHA-256 of the complete sampled training
  stream must match. Rounding draws depend on active tensor shape.
- Use switch.svg, retention.svg and budget.svg in order. controls.csv
  has per-refresh decisions, panel-means.csv has aggregate scores and
  all-runs.csv contains per-run endpoints. Each raw JSON retains stage
  scores, stream identity and active-mask digests. The index uses the
  local keep directory as the parent of each campaign.
- Paper IV admission check recorded 40 probes with other clients,
  zero eligible. No new 4090 timing or production qualification.
  Monitoring ended. The 150 and 800 tok/s targets remain open.

Run from the checkout with CORPUS set to the pinned WikiText-2 raw
Arrow directory, B to base32.pt and NEW to a fresh output directory.
The index option additionally requires the three earlier evidence
directories as siblings. Omit it for standalone verification.

```sh
mkdir -p "$NEW"
PYTHONPATH=scripts python -c 'from frontier_campaign import rust_data; from pathlib import Path; import sys; rust_data(Path(sys.argv[1]))' "$NEW/domain"
for seed in $(seq 91 102); do
  python scripts/joint_campaign.py "$CORPUS" "$B" "$NEW/domain" "$NEW" "$seed"
done
python scripts/joint_results.py "$NEW" --index "$NEW/all-runs.csv"
```
