# Qwen4-35B-A3B ternary PTQ, round 2: multi-plane, GPTQ, staged layers

Status: run on the real checkpoint. Follows
[qwen4-ptq-2026-12-04.md](qwen4-ptq-2026-12-04.md) (single plane, unusable:
top-1 11.8%, PPL 887). Same data, metrics, hardware and reference forward.
Evidence: `/mnt/4tb/artifacts/Tritium/keep/qwen4-ptq/round2-pilots/`,
`round2-full/` and `round2-mixed/` under the same directory. A reference oracle
for native executors is in `…/qwen4-ptq/oracle/`.

## What changed

1. **2- and 3-plane GPU fitter** (`gpu_ternary_fit.fit_planes_diagonal`): a
   port of the Rust `fit_joint_ternary` diagonal fit for P = 1..3. It includes
   the P-plane deterministic starts (residual means, halving quantile anchors,
   the P = 2 max-minus-min basin), sequential relay scale prefixes with
   threshold and shift, the 3^P-state exact nearest-code assignment
   (lowest-state ties, ill-conditioned oracle), the P x P scale solve
   (condition ridge from Jacobi eigen extrema, Gauss-Jordan with last-max
   pivoting, sign/permutation canonicalization) and the recursive lower-plane
   fallback basin. `test_gpu_multi_plane_fit_matches_rust_fitter` requires
   bit-identical trits and scales and an objective within 1e-9 against the
   native fitter for P = 1, 2, 3 on five synthetic weight families. Jacobi
   extrema are replayed exactly only for near-limit systems; well-conditioned
   ones (closed-form condition estimate < 1e5) get the configured ridge either
   way. Throughput on the 4090: about 12, 6 and 2.6 M weights/s for P = 1, 2, 3.
2. **GPTQ error feedback inside each G128 block**
   (`gptq_refine_planes`, algorithm `tritium.g128-block-gptq-act-order-refit-best-of-1`):
   * The input is the per-group 128 x 128 second-moment block, damped by
     0.01 x mean diagonal.
   * Each group starts from the diagonal fit's scales. Its columns are
     quantized in descending-curvature order to the nearest representable
     code, and each column's error is fed forward through the upper Cholesky
     factor of `H^-1`.
   * The P scales are then refit by least squares under `H`, with trits
     fixed and canonicalized to non-negative, descending f16 scales.
   * Two rounds are run, and each (row, group) keeps whichever of the
     diagonal and GPTQ fits has the lower damped block objective. GPTQ won
     99.3-99.99% of cells.

   Only the G128 blocks are used: correlations across groups are not
   modelled.
3. **Mixer first, then MLP** (`LayerStreamedCalibrator(stages=...)`,
   `MIXER_STAGE`, `MLP_STAGE`): a layer is captured and fitted in two passes.
   The attention/DeltaNet linears are fitted first. The shared and routed
   experts are then calibrated on the output of the already-quantized mixer.
   A final pass propagates the fully quantized layer. That makes three
   forward passes per layer.
4. **Borrowed expert statistics** (`shrink_expert_statistics`): each routed
   expert's diagonal and block statistics become
   `(S_e + tau * pooled) / (n_e + tau)`, where `pooled` is the layer's
   routed-token mean and `tau` = 128 pseudo-tokens. An expert with no routed
   tokens gets the pooled statistics instead of an unweighted fit. Even at
   295k calibration tokens, 0-8 experts per layer received no tokens.
5. **Checkpoint format v2** (`tritium.qwen4-ternary-ptq-safetensors-v2`):
   * The tensors are `<name>.trits_d2 [P, ..., cols/4]` and
     `<name>.scales [P, ..., cols/128]`, with planes leading.
   * `weight = sum_p scales[p] * trits[p]`, accumulated in f32 in plane order.
   * The manifest records, per tensor: `planes`, block relative error, GPTQ
     win fraction, per-plane zero fraction, and trit and scale bytes.

## Pilot: layers 0-3 ternary, 4-39 bf16, 294,912 calibration tokens

Each pilot was evaluated jointly on the same 65,536 held-out tokens (one
bf16 reference stream plus one stream per config). Bits/weight include the
G128 f16 scales (0.125 bits per plane). Byte figures are for all 33.62 B
ternary parameters of the 40-layer model. "Active" counts the 2.41 B ternary
parameters one token reads (all mixer and shared-expert linears plus 8 of 256
routed experts), so it does not include the bf16 tensors (embeddings,
`lm_head`, router, PLE table rows).

| config | planes | GPTQ | KL(bf16 ‖ q) | top-1 | PPL bf16 → q | bits/w D2 (B3) | 40-layer ternary bytes D2 (B3) | active bytes/token D2 (B3) |
|---|---|---|---|---|---|---|---|---|
| p1 (baseline) | 1 | no | 0.6007 | 74.78% | 6.240 → 6.943 | 2.125 (1.725) | 8.93 GB (7.25 GB) | 0.641 GB (0.520 GB) |
| (a) p1-gptq | 1 | yes | 0.3896 | 80.53% | 6.240 → 6.684 | 2.125 (1.725) | 8.93 GB (7.25 GB) | 0.641 GB (0.520 GB) |
| (b) p2 | 2 | no | 0.1040 | 90.57% | 6.240 → 6.221 | 4.250 (3.450) | 17.86 GB (14.50 GB) | 1.281 GB (1.040 GB) |
| (c) p2-gptq | 2 | yes | 0.0863 | 91.40% | 6.240 → 6.252 | 4.250 (3.450) | 17.86 GB (14.50 GB) | 1.281 GB (1.040 GB) |
| (d) p3-gptq | 3 | yes | 0.0569 | 93.28% | 6.240 → 6.224 | 6.375 (5.175) | 26.79 GB (21.75 GB) | 1.922 GB (1.560 GB) |

How the pilot numbers break down:

* **By source:**
  * WikiText-2 test, KL / top-1: p1 0.5455 / 72.53%, p1-gptq 0.3392 /
    78.69%, p2 0.0652 / 89.86%, p2-gptq 0.0538 / 90.70%, p3-gptq 0.0329 /
    92.91%.
  * PerfectBlend held-out, KL / top-1: p1 0.6559 / 77.03%, p1-gptq 0.4400 /
    82.38%, p2 0.1428 / 91.28%, p2-gptq 0.1188 / 92.09%, p3-gptq 0.0808 /
    93.65%.
* **Against round 1:** the round-1 single-plane pilot (8k calibration
  tokens, one pass per layer, unweighted unrouted experts) had KL 0.6226,
  top-1 70.25% and PPL 11.09. The new p1 baseline uses the same fitter with
  stages, borrowing and 295k tokens.
* **What GPTQ buys:** it cuts KL by 35% at one plane and 17% at two planes.
  Moving from one plane to two cuts KL by 6x.
* **Calibration wall time** for 4 layers: p1 360 s, p1-gptq 363 s, p2 714 s,
  p2-gptq 786 s, p3-gptq 1,344 s. Fitting dominates. The 3-plane diagonal fit
  alone is ~250 s per layer for the routed experts.

The rule was to run the cheapest config with pilot top-1 ≥ 90%. That is
2 planes: (b) and (c) have identical bytes, and (c) is better on KL and top-1,
so the full run is **p2-gptq**.

## Full run: all 40 layers, 2 planes + GPTQ

The checkpoint is at `/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq/` (format v2). It
replaces the unusable single-plane checkpoint at that path; the reports
still name the directory it was written to,
`…-ternary-ptq-p2-gptq`. On disk it is 20 GB:

* ternary data: 17,859,215,360 bytes, of which 16,808,673,280 are D2 trits
  and 1,050,542,080 are f16 scales. That is 4.25 bits/weight over
  33.62 B ternary parameters.
* `preserved.safetensors`: 2.0 GB.
* the bf16 remainder of each layer.

The PLE n-gram table is read from the source checkpoint.

| eval set (65,536 held-out tokens) | KL(bf16 ‖ q) | top-1 | PPL bf16 → q |
|---|---|---|---|
| all | 0.2452 | 83.04% | 6.215 → 6.439 |
| WikiText-2 test | 0.2337 | 80.98% | 6.970 → 7.314 |
| PerfectBlend held-out | 0.2566 | 85.10% | 5.542 → 5.669 |

Compared with round 1 (single plane, all 40 layers), KL drops from 5.584 to
0.2452, top-1 rises from 11.78% to 83.04%, and PPL drops from 886.70 to 6.439.

The bf16 perplexity differs slightly between runs (6.232, 6.240, 6.215).
Every run streams the same tokens through the same reference forward, so the
difference is bf16 kernel nondeterminism (MoE scatter, DeltaNet fallback). The
KL and top-1 compare against the reference stream of the same run.

The per-layer error profile is
`local update error / accumulated stream error`, where the update error is
measured on the bf16 inputs:

* It starts at 0.099 / 0.099 at layer 0.
* The update error is 0.10-0.35 in every layer, worst in layers 15-23
  (0.27-0.35). It is lower in the first two layers (~0.10) and the last few
  (~0.20).
* The stream error grows to 0.448 at layer 23, then settles around
  0.34-0.41. It ends at 0.390.

Within each layer:

* The routed experts' block relative error (the output proxy) has a median
  of 0.018 for `gate_up` and 0.022 for `down`.
* GPTQ won 97.4-99.97% of (row, group) cells.
* 0-6 experts per layer received no routed calibration tokens; 25 in total
  across the 40 layers, mostly in layers 29-39. Their statistics were
  borrowed.

Wall time:

* Calibration took 7,413 s: fit 6,177 s, capture 858 s, write 180 s, load
  27 s. That is 3 forward passes per layer plus G128 block capture.
* Evaluation took 1,115 s.
* Peak CUDA allocation between layers during evaluation was 2.86 GiB.

## Assessment

* **Two planes plus GPTQ makes the PTQ usable.** It keeps 83% top-1
  agreement and a 3.6% perplexity increase (6.215 → 6.439) at 4.25
  bits/weight (D2) or 3.45 (B3). One plane is not usable without training,
  even with GPTQ (pilot top-1 80.5% with only 4 of 40 layers quantized).
* **The pilot overstates full-model quality.** With 4 ternary layers, 2
  planes gave 91.4% top-1. All 40 give 83.0%. The error accumulates mostly
  through layers 11-23. Three planes + GPTQ (pilot top-1 93.3%) would raise
  the full-model number at 6.375 bits (D2) or 5.175 (B3), which is more than
  4-bit formats. The mixed-plane run below is the per-layer version of that trade.
* **Decode traffic.** Per token, a decoder reads ~1.28 GB of ternary data in
  D2 (1.04 GB in B3) for the 2.41 B active ternary parameters, plus the
  bf16 tensors.
* **GPTQ here only sees each 128-wide group.** Error feedback across groups
  would need the full input Gram. That is cheap for attention and the shared
  expert (2048² per site) but 8.6 GB in f64 for the routed `gate_up`
  experts. It is the next lever after per-layer plane allocation.

## Mixed planes: 3 planes + GPTQ in layers 11-23, 2 planes + GPTQ elsewhere

The checkpoint is at `/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-mixed-p3-l11-23/`
(format v2; the manifest has `planes_by_layer`), 22 GB on disk. It was
produced with `--planes 2 --layer-planes 11-23=3 --gptq` and the same data and
recipe.

| config | KL(bf16 ‖ q) | top-1 | PPL bf16 → q | bits/w D2 (B3) | ternary bytes D2 (B3) | active bytes/token D2 (B3) |
|---|---|---|---|---|---|---|
| 2 planes + GPTQ, all layers | 0.2452 | 83.04% | 6.215 → 6.439 | 4.250 (3.450) | 17.86 GB (14.50 GB) | 1.281 GB (1.040 GB) |
| 3 planes in layers 11-23, 2 elsewhere | 0.2044 | 84.84% | 6.225 → 6.424 | 4.940 (4.010) | 20.76 GB (16.85 GB) | 1.488 GB (1.208 GB) |

By source, the mixed checkpoint gives:

| eval set | KL | top-1 | PPL bf16 → q |
|---|---|---|---|
| WikiText-2 test | 0.1842 | 82.97% | 6.967 → 7.260 |
| PerfectBlend held-out | 0.2245 | 86.72% | 5.561 → 5.685 |

Exact D2 bytes are 20,760,084,480: 19,538,903,040 for the trits and
1,221,181,440 for the scales. That is 2.90 GB (+16%) more than the 2-plane
checkpoint.

Calibration took 9,496 s: fit 8,176 s, capture 868 s, write 224 s. A
3-plane layer fits in about 300 s, against about 140 s for a 2-plane layer.
Evaluation took 1,251 s.

The third plane cuts the per-layer update error in layers 11-23 from
0.16-0.35 to 0.06-0.15. The accumulated stream error at layer 23 drops from
0.448 to 0.348 and ends at 0.360 (2-plane run: 0.390). The routed experts'
block relative error in those layers is about 0.0025-0.0027 (2-plane run:
about 0.018). Layers 24-39 still add 0.18-0.31 update error each, so the
stream error stays near 0.30-0.36 to the end.

Verdict: +16% bytes buys 1.8 points of top-1 (83.04% → 84.84%) and 17% less
KL. Layers 0-10 and 24-39 now carry most of the remaining error. Spending
the third plane on the layers with the highest update error per byte, or
applying cross-group GPTQ, is the next step. Taking one or two more points
from planes alone would cost several GB more.

## Reproduce

```
python scripts/qwen4-ptq.py calibrate --model <qwen4-35b-a3b> --tokens calibration.pt \
    --ngram-rows ngram-rows.pt --out <dir> --planes 2 --gptq [--layers 4] [--layer-planes 11-23=3]
python scripts/qwen4-ptq.py evaluate --model <qwen4-35b-a3b> --tokens evaluation.pt \
    --ngram-rows ngram-rows.pt --ternary <dir> [<dir2> ...] --label <l1> [<l2> ...] --report report.json
python scripts/qwen4-ptq.py oracle --model <qwen4-35b-a3b> --ternary <dir> --out <oracle dir>
```
