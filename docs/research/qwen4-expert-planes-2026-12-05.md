# Qwen4-35B-A3B: hot experts and a third-plane budget (2026-12-05)

Question: once the mixers and shared expert are Q8_0
(`qwen4-q8-mixers-2026-12-05.md`), where should the remaining device memory
go? The candidate is a third ternary plane on routed experts, which cuts an
expert's block error about 7x (0.018 → 0.0026 in the mixed-plane run).

## What the existing artifacts say about expert skew

Per-expert routed-token counts were **not saved**.
`calibration-summary.json` keeps only per-layer `expert_tokens_min`,
`expert_tokens_median` and `experts_unrouted`. The error-floor `pass*.json`
files keep routing flip and total-variation statistics, not counts. What
those per-layer numbers show, over 294,912 calibration tokens (144 × 2048),
where the mean is 9,216 routed tokens per expert:

* The median expert gets 0.47–0.85 of the mean (average 0.70). The
  distribution is right-skewed: a minority of experts carries well over
  1/256 of the traffic each.
* 25 (layer, expert) pairs got no routed calibration token (0–6 per layer,
  mostly layers 29–39). 22 of 40 layers have an expert with fewer than 10.

So hot experts exist, but how concentrated they are (how many experts carry
80% of the traffic) is unknown. `scripts/qwen4-expert-usage.py collect`
measures it (GPU, not run).

## The format supports per-layer planes, not per-expert planes

* Format v2 stacks the routed experts as `[P, E, rows, cols/4]`, one plane
  count per tensor. The manifest has `planes` / `planes_by_layer`. The Rust
  reader requires every tensor of a layer to have that layer's count.
* The resident executor uploads each layer's stacked experts as one uniform
  B3 tensor, so all experts in a layer have the same plane count.
* The calibrator supports per-layer counts (`qwen4-ptq.py calibrate
  --layer-planes 11-23=3`), already used for the mixed-plane checkpoint.

A per-expert third plane needs:

1. a format extension, for example `mlp.experts.*.extra_plane.trits_d2`
   `[1, E_hot, …]` plus `.scales` and an `expert_ids` list;
2. a fitter that fits three planes for the chosen experts and two for the
   rest;
3. resident support: either a non-uniform B3 stack (the SALT V2 allocation
   map can express per-tile plane counts, but the uniform upload path is
   what Qwen4 uses), or a second GEMV pass that adds the extra plane for hot
   experts.

None of this exists yet. The per-layer route works today.

## Budget (exact allocations, `scripts/qwen4-resident-budget.py`)

One B3 plane on one routed expert (gate_up `[1024, 2048]` plus down
`[2048, 512]`) costs 691,384 B resident, so 176,994,304 B per layer. The
card is 24,564 MiB, minus an estimated 600 MiB for the context, modules and
allocator slack, minus about 111 MiB for the compositor.

| configuration (Q8 mixers + shared) | 3-plane layers | allocations | headroom |
|---|---|---|---|
| 2 planes everywhere | 0 | 16.51 GiB | 6.90 GiB |
| 3 planes in 11–23 (current mixed recipe) | 13 | 18.64 GiB | 4.76 GiB |
| 3 planes in 11–39 | 29 | 21.26 GiB | 2.14 GiB |
| **3 planes in all but 0, 1, 5, 6, 14, 33, 36** | 33 | 21.92 GiB | 1.48 GiB |
| 3 planes in all but 0, 1, 5, 6, 14 | 35 | 22.25 GiB | 1.15 GiB |
| 3 planes everywhere | 40 | 23.07 GiB | 0.33 GiB |

Which layers to leave at two planes comes from the measured per-layer update
error of the 2-plane checkpoint
(`/mnt/4tb/artifacts/Tritium/keep/qwen4-ptq/round2-full/quality-report.json`,
`local_update_relative_error`). The lowest are layers 0 (0.099), 1 (0.105),
14 (0.156), 6 (0.166), 5 (0.168), 33 (0.183), 4 (0.183) and 36 (0.196). In
layers 11–23 the third plane cut that error to 0.06–0.15 from 0.16–0.35,
about 55%. So the third plane goes where the 2-plane error is highest.

**Proposal:** Q8 mixers and shared expert, with 3 planes in the 33 layers
`2-4 7-13 15-32 34-35 37-39`. This leaves 1.48 GiB of headroom, which is
safe given that the reserve is an estimate. Once the context/module reserve
is measured, step up to 35 layers if it allows.

Speed: each active expert reads 50% more bytes in a 3-plane layer. That is
about +150 MB per token over 33 layers (8 experts × 33 × 0.69 MB), or
roughly +0.2–0.3 ms per token on top of the Q8 mixers' +1.1–1.5 ms.

A per-expert budget (after the format work above) would spend the same 6.9
GiB on whichever (layer, expert) pairs carry the most traffic. Under uniform
routing, 4.76 GiB covers 72% of routed traffic (`qwen4-expert-usage.py plan
--uniform 40 256`). With the measured skew it covers more. `collect`
measures that skew.

## Run plan (GPU; nothing here has run)

```text
PY=/mnt/4tb/tmp/tritium-qwen4-ptq/venv/bin/python
D=/mnt/4tb/tmp/tritium-qwen4-ptq/data
K=/mnt/4tb/artifacts/Tritium/keep/qwen4-quality
# 1. Expert usage on the calibration tokens, bf16 and 2-plane streams (~20-30 min).
$PY scripts/qwen4-expert-usage.py collect --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --sequences 144 \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq --out $K/expert-usage.json
$PY scripts/qwen4-expert-usage.py plan $K/expert-usage.json --budget-gib 4.76 --out $K/expert-plan.json
# 2. Recalibrate with the proposed per-layer planes (~3.3 h: 33 x ~300 s + 7 x ~140 s fit, ~15 min capture/write).
$PY scripts/qwen4-ptq.py calibrate --model /mnt/2tb/models/qwen4-35b-a3b --tokens $D/calibration.pt \
    --ngram-rows $D/ngram-rows.pt --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-p3x33 \
    --planes 2 --gptq --layer-planes 2-4=3 7-13=3 15-32=3 34-35=3 37-39=3
# 3. Q8 mixers + shared on top (CPU, as for the 2-plane checkpoint).
$PY scripts/qwen4-q8-mixers.py --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-p3x33 \
    --source /mnt/2tb/models/qwen4-35b-a3b --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-p3x33-q8mixers
# 4. Evaluate (~21 min), then the resident oracle test.
$PY scripts/qwen4-ptq.py evaluate --model /mnt/2tb/models/qwen4-35b-a3b --tokens $D/evaluation.pt \
    --ngram-rows $D/ngram-rows.pt --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-p3x33-q8mixers \
    --label p3x33-q8mixers --report $K/p3x33-q8mixers-eval.json
```

Wrap each step in `systemd-run --user --unit=… timeout …`.

Caveat: the calibrator fits the experts on the output of the *ternary*
mixer. In the final checkpoint the mixer is Q8, which is closer to bf16, so
the experts see slightly different inputs than they were fitted on. That is
a second-order effect. Fitting against a Q8 mixer in the loop would need
`calibrate` to take the Q8 mixers as a fixed stage, which it does not yet do.

Disk: the 2-plane checkpoint is 20 GB and the 11–23 mixed one is 22 GB. A
33-layer 3-plane checkpoint is about 26 GB D2, and its Q8 derivative about
27 GB. /mnt/2tb has 598 GB free.
