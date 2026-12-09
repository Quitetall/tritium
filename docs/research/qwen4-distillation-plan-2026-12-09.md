# Qwen4-35B-A3B ternary: a costed distillation / QAT plan (2026-12-09)

Status: **a plan for the owner to approve or reject.** Nothing was trained,
rented, bought or signed up for, and no GPU was used. Prices were read from
public pages between 2026-12-01 and 2026-12-09; each row gives its source.

Every number carries a tag:

* **[M]** measured in this repo; the evidence path is given or is the cited
  repo doc;
* **[S]** sourced from a public page (link in the text and in "Sources");
* **[E]** estimated; the derivation is in the text.

Arithmetic that only combines tagged inputs on the same line is not tagged
again.

## 0. Decision summary

* **The gap.** The best measured configuration keeps the routed experts at
  2 planes + GPTQ and the mixers and shared expert at Q8_0 (emulated
  bit-for-bit). It gives KL 0.1434 and top-1 87.53%. The bf16-vs-bf16 floor
  is KL 0.0395 and top-1 94.43% [M, `research/evidence/qwen4-ptq/error-floor/README.md`].
* **Targets.**
  * Top-1 ≥ 90% corresponds to KL ≲ 0.089 [E: least-squares fit
    `top1 = 75.11 − 6.158 ln KL` over 16 measured normal-routing rows, RMS
    residual 0.57 points; the measured neighbours are 0.0853 → 91.64% and
    0.1311 → 88.06%].
  * The floor target, KL 0.045-0.05, corresponds to top-1 93.6-94.2% [E,
    same fit].
* **Recommendation.**
  1. Spend nothing until the go/no-go measurements in §10 pass: task
     benchmarks after the cheap levers, a free local pilot and a ~$10
     throughput smoke test.
  2. If they pass, run **Option S**: a block-wise stage, then end-to-end
     distillation of the continuous parameters on 300M tokens on 8×H100.
     That is ~111 GPU-h: $442-895 on demand, ~$222 preemptible [E]. The
     chance of reaching top-1 ≥ 90% is about even [E].
  3. If S stops short of 90%, run **Option M**: S plus straight-through
     training of the routed-expert trits, 1B tokens on 8×H200. That is
     ~238 GPU-h, $1,257-1,934 [E], with about a 3-in-4 chance of ≥ 90% [E].
  4. Run **Option F** (the floor) only if Q8-level quality is wanted and low
     odds are acceptable: 2-5B tokens, $1.8-7.5k on demand [E], with about a
     1-in-3 chance of KL ≤ 0.05 [E].
* **Compute is the cheap part.** No trainer exists for this architecture.
  Training through the reference eager modules multiplies every bill by
  3.5-8x (§6). Building an efficient trainer (≈1-2 weeks of engineering [E])
  is the real cost.
* **Format.** S, M and F change tensor values only, so the resident executor
  needs no format or kernel change. The Python evaluator needs one additive
  flag (§11). Low-rank residual adapters (an F variant) would need a format
  extension and a kernel, and would compete with the third plane for the
  6.90 GiB of headroom [M].

## 1. What training has to fix

All rows are [M], from the error-floor study (pass A-D). "Routing part" is
normal-routing KL minus forced-routing KL.

| configuration | KL normal | KL routing forced | routing part | top-1 normal |
|---|---|---|---|---|
| q2: experts + mixer + shared at 2 planes | 0.2457 | 0.1627 | 0.083 | 82.88% |
| q2 experts + Q8_0 mixer/shared | 0.1434 | 0.0736 | 0.070 | 87.53% |
| only routed experts ternary | 0.1431 | 0.0728 | 0.070 | 87.64% |
| p2 in layers 0-3 only | 0.0853 | 0.0138 | 0.072 | 91.64% |
| p2 in layers 11-23 only | 0.1311 | 0.0608 | 0.070 | 88.06% |
| p3 in layers 11-23 only | 0.0591 | 0.0108 | 0.048 | 92.62% |
| Python Q8_0 of all PTQ tensors | 0.0430 | 0.00085 | 0.042 | 94.22% |
| bf16 rerun (the floor) | 0.0395 | 0.00047 | 0.039 | 94.43% |

What the table says:

1. **The routing part does not scale with weight error.** It is ≈0.07
   whenever the stream carries a moderate perturbation, whether the forced
   (weight-error) KL is 0.014 or 0.074. It falls toward the 0.039 floor only
   when the perturbation is tiny (p3, Q8_0). Example: p2 in layers 0-3 has a
   fifth of the weight error of q2+Q8 but the same routing part. So PTQ gains
   that leave a moderate stream error in every layer will not move it [E,
   inference from these rows].
2. **Reaching 0.089 from 0.1434 needs both parts to shrink.** For example,
   weight part 0.074 → ~0.035 and routing part 0.070 → ~0.055 [E]. Routing
   training can recover at most 0.070 − 0.039 = 0.031 (the floor is
   unavoidable); realistically about half of that [E].
3. **The floor target is Q8-class fidelity.** A KL of 0.045-0.05 needs a
   routing part near 0.04 and a weight part ≲ 0.008. The p3 layers reach
   0.011 for 13 layers only, so this is about 9x below today's 0.074 across
   all 40 layers, from ~4.25 bits per weight [E].
4. **Why training and not more PTQ.** Every PTQ objective here is local: one
   G128 block, one layer. Neither the routing response nor the cross-layer
   accumulation appears in any of them. The stream error grows from 0.099 at
   layer 0 to 0.448 at layer 23 [M]. The continuous parameters can already
   compensate: forcing the HC gating to its bf16 values made KL worse
   (0.163 → 0.194), because the gating computed on the quantized stream
   partly corrects it [M]. Trained end to end, they can learn more of that.
5. **The routers are fragile by construction.**
   * On 32% of tokens per layer, the teacher's 8th and 9th router logits are
     within 0.01; the median margin is 0.03125, one bf16 ulp [M].
   * q2 changes the top-8 set on 77% of tokens per layer, 1.32 of 8 experts
     [M].
   * Two bf16 runs already differ on 34% of tokens, 0.43 experts [M].

## 2. What is trained

| parameter set | count | runtime form | L (local) | S | M | F |
|---|---|---|---|---|---|---|
| routed-expert scales (2 planes, G128) | 0.503 B [M: 32.21 B × 2 / 128] | f16 | yes, per layer | yes | yes | yes |
| routed-expert trits (STE on a latent weight) | 32.21 B [M] | D2 / B3 trits | yes, per layer | frozen (from L) | yes | yes |
| router `mlp.gate` | 0.021 B [M] | bf16 | yes | yes | yes | yes |
| hyper-connection weights | 0.343 B [M] | bf16 | the layer's own | yes | yes | yes |
| norms, `shared_expert_gate`, DeltaNet `in_proj_a/b`, `A_log`, conv | ~0.006 B [M] | bf16 | yes | yes | yes | yes |
| Q8_0 mixers + shared expert (Q8 STE) | 1.405 B [M] | Q8_0 | frozen | frozen | frozen | yes |
| low-rank residual, r = 16, on routed experts | 0.92 B [E] | bf16 | – | – | – | optional |

Always frozen: `embed_tokens`, `lm_head`, the PLE n-gram table and PLE
projections, the QSA indexer, the MTP block and the vision tower. Parameter
counts come from the safetensors headers of `/mnt/2tb/models/qwen4-35b-a3b`
[M]:

* routed experts: 33.02 B, of which 32.21 B are in the 40 decoder layers and
  the rest in MTP;
* mixers (ternarized linears): 1.279 B;
* shared expert: 0.129 B;
* PLE n-gram table: 20.48 B;
* `embed_tokens` and `lm_head`: 0.509 B each;
* hyper-connections: 0.343 B;
* text decoder without PLE, MTP and vision: 35.04 B.

### The quantizer under training

* **Forward.** `w = Σ_p s_p t_p` per G128 group. The codes `t` are the exact
  nearest 2-plane code of the latent weight `w̃` under the current scales.
  That is the same 3^P-state assignment the PTQ fitter uses
  (`gpu_ternary_fit._assign_planes`), wrapped in the trainer's own module.
* **Backward.** The gradient passes straight through to `w̃`. The scale
  gradient is exact: `∂L/∂s_p = Σ_group (∂L/∂w) ⊙ t_p` (LSQ-style, as in
  ParetoQ and EfficientQAT [S]).
* **Reassignment.** Codes are reassigned every k steps (k ≈ 16 [E]), not
  every step, to limit oscillation at decision boundaries.
* **Initialization matters.** GPTQ trits are *not* the nearest codes of the
  bf16 weights; GPTQ feeds each column's error forward. Initializing
  `w̃` from the bf16 weights would reassign the codes and throw that away. In
  the 4-layer pilot, the nearest-code fit (p2) gave KL 0.1040 against 0.0863
  for p2-gptq [M]. So `w̃` starts at the dequantized GPTQ weight, which
  reproduces the codes exactly, and the gradient moves it from there.
* **Fallback.** A PV-Tuning-style discrete step [S] can replace the latent
  weights: per step it flips the τ ≈ 1% of codes per matrix with the largest
  linearized gain. It needs no latent weights, so it has S-sized memory.
  PV-Tuning beat STE in every setting of its Table 1, and PV+STE was best in
  most (Llama-2-7B AQLM 2-bit WikiText-2 PPL: STE 6.41, PV 6.13, PV+STE
  5.90 [S]).
* **Export.** Scales are rounded to f16 and canonicalized (non-negative,
  descending) as format v2 requires. The rounded model is evaluated, not the
  fp32 one.
* **Low-rank residual (F, optional).** `y = W_tern x + B (A x)` per expert.
  * Size: at r = 16, an expert carries 16 × (1024 + 2048 + 2048 + 512) =
    89,856 parameters. Over 10,240 experts that is 0.92 B parameters, or
    1.84 GB (1.71 GiB) in bf16 [E]. It fits in the 6.90 GiB of headroom [M]
    but takes about a quarter of it.
  * Runtime: a rank-16 GEMV per active expert reads about +58 MB per token
    (8 experts × 40 layers × 180 KB) [E].
  * Compared with the third plane: 46 MB per layer resident, against 177 MB
    per layer for a third B3 plane [M, `qwen4-expert-planes-2026-12-05.md`].
    Which one buys more KL per byte is measured in the local pilot (§10,
    step 2b).
  * Related PTQ-side work: LQER and QERA [S].

## 3. Objective

```
L = KL(p_T ‖ p_S)                                   full vocabulary, T = 1
  + β · Σ_{l ∈ H} ‖h_S^l − h_T^l‖² / ‖h_T^l‖²        H = outputs of the 10 full-attention layers (3, 7, …, 39)
  + γ · mean_l R_l                                  routing consistency
  [+ η · L_AD]                                      optional: BitDistill attention-relation loss at one late full-attention layer
```

* **KL direction.** The KL is forward, teacher to student: the same
  direction and full-vocabulary form as the reported metric.
* **Hidden matching.** `h` is the 4-stream hyper-connection hidden state,
  4 × 2048 [M, config `hc_count`, `hidden_size`]. It is matched where the
  error study measures stream error.
* **Routing consistency `R_l`** combines three terms per token (teacher and
  student routers each run on their own stream, as at inference):
  * **value term:** `KL(softmax(z_T) ‖ softmax(z_S))` over the 256 experts,
    EAQuant-style [S];
  * **boundary term:** for tokens whose teacher margin
    `m_T = z_T(8) − z_T(9) ≥ δ`, the hinge
    `max(0, δ − (min_{i ∈ K_T} z_S,i − max_{j ∉ K_T} z_S,j))`, which aligns
    the top-k decision boundary as VSRAQ does [S]. δ = 0.0625, two bf16 ulps
    at the measured median margin [E]. Tokens inside δ are *not* forced: the
    teacher flips them itself (34% of tokens per layer between two bf16 runs
    [M]), so forcing them would fit noise;
  * **weight term:** MSE between the teacher's normalized top-8 weights and
    the student's weights renormalized over `K_T`. Routing weights are 10% of
    the q2 KL [M].
* **No teacher forcing of routes,** except as a warm-up over the first ~5% of
  steps [E]. Training the experts on the teacher's expert indices fits them
  to a routing the student will not reproduce.
* **Starting weights [E, to tune in the 50M-token pilot].**
  * β = 1.0, falling linearly to 0 over the first 60% of tokens. Hidden
    matching guides early training; BitDistill found that representation
    distillation adds to logit distillation [S]. The end of training then
    optimizes the metric itself.
  * γ = 0.05.
  * η = 0 unless the ablation pays.
  * No cross-entropy on ground-truth tokens: the goal is fidelity to bf16,
    not perplexity. An optional 0.1 × CE on real text can act as a
    regularizer.
* **Deterministic teacher.** The teacher's routed-expert combine must be
  deterministic: a sorted segment sum instead of `index_add_` atomics. The
  atomics cause the 0.039 rerun KL; a deterministic forward is
  bit-reproducible [M]. Without this the targets carry floor-sized label
  noise: harmless for S, a real limit for F.
* **Online teacher, not cached logits.**
  * Full-vocabulary logits are 248,320 × 2 B = 497 KB per token [E, from
    `vocab_size`]; 300M tokens would be 149 TB.
  * Cached top-64 (6 B per entry, 115 GB for 300M tokens) is feasible but
    biased (Sparse Logit Sampling [S]).
  * The hidden and router targets need the online teacher anyway. It costs
    1/5 of the step FLOPs (§6).
* **KD kernel.** A chunked, fused `lm_head` + KL: 2,048 tokens per chunk,
  4.1 GB fp32 for both sides [E]. The full logits are never materialized.

## 4. Data

Sources:

1. **Self-generated by the teacher** (bf16, or the Q8_0 GGUF, which sits at
   the floor: KL 0.0430 against 0.0395 [M]).
   * Prompts: Open-PerfectBlend prompts from the calibration rows only, plus
     WikiText-style prefixes.
   * Sampling: T = 1.0, top-p 1.0 so that the whole distribution is covered;
     reasoning on and off through the chat template; 1-4k tokens per sample.
   * Expert-balanced selection, after MoEQuant's EBSS [S]: generate about
     twice the needed sequences, score each by how much it raises coverage of
     under-used experts per layer (counts from
     `qwen4-expert-usage.py collect`), and keep the better half [E design].
   * Why: 25 (layer, expert) pairs received no routed token in the 294,912
     calibration tokens [M], and training cannot reach an expert no token
     routes to. EBSS + AGQ added +4.5 HumanEval points on Mixtral-8x7B at
     4 bits (27.60 → 32.15) [S].
2. **Open-PerfectBlend**: math, code, chat and instruction following; 1.48 GB,
   ≈1.42 M rows after deduplication, Apache-2.0 [S]. That is ≈0.7-1.0 B
   tokens [E: ~500-700 tokens per row].
3. **WikiText-103 train**: 1,801,350 rows, CC BY-SA [S]; ≈0.12-0.14 B Qwen
   tokens [E].
4. **For F only:** a permissively licensed web and code sample (FineWeb-Edu
   style).

Exclusions: the evaluation rows (16 WikiText-2 test sequences and 16
PerfectBlend held-out sequences [M]) and the MMLU, GSM8K and HumanEval test
sets, removed by 13-gram deduplication before training [E design].

| option | tokens | self-generated | PerfectBlend | WikiText-103 | other | sequence length |
|---|---|---|---|---|---|---|
| L (local) | 1.2 M per layer, 2 epochs | 0 | 0.9 M | 0.3 M | – | 2,048 |
| S | 300 M | 90 M (30%) | 160 M | 50 M | – | 4,096, +5% at 16k |
| M | 1 B | 250 M | 550 M | 100 M | 100 M web/code | 4,096, +5% at 16-32k |
| F | 2 B (cap 5 B) | 200-500 M | 0.8-2 B (≤ 2 epochs) | 0.13-0.26 B | rest web/code | as M |

All rows are [E]. L generates no data: bf16 generation is infeasible locally
(9-20 minutes of HDD I/O per decode step [M-derived, task-bench doc]), and
llama.cpp Q8_0 decodes at an assumed ~20 tok/s.

* **Sequence length.** The QSA indexer budget is 2,048 [M, config], so
  4,096-token sequences exercise the sparse-attention path. A 5% long slice
  protects long context (`max_position_embeddings` = 1,048,576 [M, config]).
* **Token budgets in the literature, all [S]:**
  * EfficientQAT: Block-AP on 4,096 × 2,048 tokens for 2 epochs per block,
    then E2E-QP on 4,096 × 4,096 tokens. S's 300M is ~18x E2E-QP.
  * BitDistill: 10 B tokens of continued pretraining for single-plane
    absmean ternary from full precision.
  * ParetoQ, QAT without distillation: 3- and 4-bit come close to full
    precision after 10 B tokens; ternary and 2-bit saturate at ~30 B.
  * Hugging Face's 1.58-bit Llama-3-8B: 10-100 B tokens.

  Our starting point is much stronger. It is 2-plane GPTQ, a non-uniform
  9-level code per G128 group, at KL 0.143, where those methods start
  several nats away. The objective is distillation. So budgets of 0.3-5 B
  tokens are an extrapolation [E].

## 5. Memory

**Teacher.** 35.04 B parameters in bf16 = 70.1 GB [M-derived].

* The PLE table (41 GB) stays in host RAM. The per-row int8 table is an
  alternative: 20.5 GB, relative error 0.0065 [M].
* Per token the host gathers 16 PLE rows, 4 KiB [M, `qwen4_ternary.rs`].
  That is negligible bandwidth.
* If memory is short, a Q8/FP8 teacher (≈35 GB) is acceptable: Q8_0 is at
  the floor [M].

**Student, frozen part [E from M counts].**

* routed-expert trits (D2, 2 planes): 16.1 GB;
* their scales: 1.0 GB;
* Q8_0 mixers and shared expert: 1.49 GB;
* bf16 rest (embeddings, `lm_head`, HC, router, norms): ~2.8 GB.

**Trainable state.** Mixed-precision Adam costs 16 B per parameter (fp32
master, m, v and gradient; ZeRO's accounting [S]):

* continuous set (S): 0.873 B parameters → 14.0 GB;
* plus routed-expert latents (M): 32.21 B → 515 GB. With bf16 moments that
  is 10 B/param → 322 GB; with bf16 latents and 8-bit Adam, 6 B/param →
  193 GB;
* plus Q8 mixer and shared latents (F): 1.405 B → 22.5 GB.

**Activations per GPU [E].** For a micro-batch of 16,384 tokens, with a
checkpoint at every decoder-layer boundary:

* student checkpoints: 40 × 16 KiB per token, the 4-stream HC state in bf16
  [M, config];
* teacher hidden targets: 10 × 16 KiB per token;
* one layer's recompute working set: ~200 KiB per token [E].

That is 16.8 GB in total. Also per GPU [E]:

* the fused KD chunk: 4.1 GB;
* transient layer weights (student experts dequantized to bf16 1.6 GB, plus
  the teacher layer 1.75 GB): 3.4 GB;
* NCCL and allocator slack: 6 GB.

Sharding: expert parallelism EP = 8 for the routed experts of teacher and
student (32 experts per GPU per layer), FSDP2 for everything else,
activation checkpointing per decoder layer, and the PLE gather on the host.

| configuration | per GPU [E] | fits |
|---|---|---|
| S on 8×H100 (80 GB [S]) | 43 GB | yes |
| S on 4×H100 | 56 GB | yes: half the throughput, same cost |
| M on 8×H100, 16 B/param | 108 GB | no |
| M on 8×H100, 6 B/param (bf16 latents + 8-bit Adam) | 68 GB | yes, but bf16 latents drop small updates; needs stochastic rounding or Kahan summation |
| M on 16×H100, 16 B/param | 69 GB | yes |
| M on 8×H200 (141 GB [S]), 16 B/param | 108 GB | yes |
| F on 8×H200 / 8×B200 (180 GB [S-derived]) / 8×MI300X (192 GB [S]) | 111 GB | yes |

**Node storage [E].** The bf16 checkpoint is 106 GB and the student 19-26 GB
[M]. Add up to 20 GB of tokenized data, and for M and F two optimizer
checkpoints of ~540 GB each. That needs ≥ 1.5 TB of local NVMe.

**Local RTX 4090 (Option L) [E].** Per layer:

* expert latents: 0.805 B × 12 B (fp32 latent, fp32 gradient, bf16 Adam
  moments) = 9.7 GB;
* teacher layer in bf16: 1.75 GB;
* student weights dequantized: 1.6 GB;
* 4,096-token micro-batch: 1-2 GB.

That is ~15 GB of the 24 GB, so the card must be free: the resident executor
alone holds 16.51 GiB [M].

**Local end-to-end training is not feasible.** The student's trits (16.1 GB)
plus Adam for the continuous set (14 GB) exceed 24 GB, and the host (~15 GB
free RAM, swap full [M]) cannot take the offload.

## 6. Throughput

**Work per token [E, from M counts].**

* Active parameters per token: 3.32 B. That is 8/256 of the experts
  (1.007 B), shared 0.126, mixers 1.279, `lm_head` 0.509, HC 0.343, and
  router, PLE and indexer 0.055.
* Forward: 7.1 GFLOP per token, including ~0.44 GFLOP of attention at 4k
  context and DeltaNet chunk work.
* A training token: student forward, recompute and backward (4x) plus the
  teacher forward (1x) = **35.4 GFLOP**.

| tier | what it is | H100 | H200 | B200 | basis |
|---|---|---|---|---|---|
| reference eager | the `transformers` qwen4_moe modules as the PTQ pipeline runs them (PyTorch DeltaNet fallback, `grouped_mm` experts) | ~400 | ~420 | ~700 | see below [E from M] |
| optimized | fla chunked Gated DeltaNet forward/backward kernels [S], FlashAttention, grouped-GEMM experts with fused fake-quant, fused chunked KD loss, FSDP2 + EP | 3,300 | 3,650 | 6,700 | see below [E] |
| Megatron-class | a Megatron port of Qwen4 (not planned) | ~7,800 | – | – | see below [S anchor, E scaling] |

Rates are tokens/s per GPU. Basis for each tier:

* **Reference eager.** The 4090 runs one layer over 294,912 tokens in
  ≤ 7.9 s (round-2 calibration: a median 23.6 s per layer for three passes,
  `round2-full/calibrate.log` [M]). That is ~940 tok/s for a full forward,
  or 5.7 TFLOP/s effective. An H100 is assumed to do 2-3x that on this
  overhead-bound code.
* **Optimized.** 12% of dense BF16 peak:
  * H100 and H200: 989 TF, half the 1,979 TF quoted "with sparsity" [S];
    H200 gets +10% for its bandwidth.
  * B200: ~2.25 PF, assumed to be half of the 4.5 PF dense FP8 per GPU [E].
    The 4.5 PF is derived from DGX B200's 72 PF FP8, quoted sparse,
    halved and divided over 8 GPUs [S]. B200 is then derated to 2x an
    H100.
* **Megatron-class.** Qwen3-30B-A3B BF16 pretraining runs at 11,963 tok/s
  per GPU on 8×H100 at 27.9% MFU, and NVIDIA publishes 12,040 tok/s at 28%
  [S, ATTUNE]. That is scaled down by our ~1.5x more work per token
  (teacher forward, recompute) [E].

The optimized tier is 43% of the Megatron-class rate, plausible for a
hand-built FSDP2 trainer [E]. Its MFU assumption is the main uncertainty in
every cost below; the §10 smoke test measures it before any node is rented.

**MI300X.**

* Specs: 192 GB HBM3, 5.3 TB/s, 1,307 TF dense BF16 [S]. fla supports ROCm
  [S].
* Rate: grouped-GEMM MoE and FSDP2 + EP are less proven on ROCm, so assume
  0.8x an H100, ~2,700 tok/s [E].
* Price: the cheapest per GPU-hour ($2.59-3.99 [S]). Its memory suits M and
  F, but it is not recommended for a first run.

## 7. Options: wall-clock and cost

### Prices

Prices are USD per GPU-hour, on demand unless marked. 8-GPU instance prices
are divided by 8.

| provider | H100 | H200 | B200 | preemptible / spot | source, date read |
|---|---|---|---|---|---|
| Together AI | 3.99 | 5.99 | 9.29 | 2.00 / 3.00 / 4.65 | [together.ai/pricing](https://www.together.ai/pricing), 2026-12-09 |
| Nebius | 4.50 | 5.40 | 8.50 (B300 9.50) | "from" 0.79 / 0.79 / 0.99, dynamic | [nebius.com/prices](https://nebius.com/prices), 2026-12-09 |
| Lambda | 4.59 (8×), 4.89 (1×) | not listed | 1-Click Cluster only: 9.86 (16 GPUs) to 8.87 (256+), 2-week minimum | – | [lambda.com/pricing](https://lambda.com/pricing), 2026-12-09 |
| RunPod Secure / Community | 4.39 / 2.69 | 5.29 / 3.59 | 8.99 / 5.98 | none ("on-demand pods") | [runpod.io/pricing](https://www.runpod.io/pricing), 2026-12-09 |
| CoreWeave | 8.07 ($64.56 per 8) | 8.14 ($65.12) | 14.38 ($115.04) | – | [coreweave.com/pricing](https://www.coreweave.com/pricing), 2026-12-09 |
| AWS p5 / p5en / p6-b200 | 6.88 ($55.04) | 7.91 ($63.30) | 14.24 ($113.93) | spot 3.59 / 4.72 / 9.41 | Vantage: [p5](https://instances.vantage.sh/aws/ec2/p5.48xlarge), [p5en](https://instances.vantage.sh/aws/ec2/p5en.48xlarge), [p6-b200](https://instances.vantage.sh/aws/ec2/p6-b200.48xlarge), 2026-12-09 |
| GCP a3-highgpu-8g, us-central1 | 11.06 ($88.49) | – | – | spot 6.59 ($52.70) | [gcloud-compute.com](https://gcloud-compute.com/a3-highgpu-8g.html), data of 2026-12-06 |
| Azure ND96isr H100 v5 | 12.29 ($98.32) | – | – | spot 2.27 ($18.17), region not stated | [Vantage](https://instances.vantage.sh/azure/vm/nd96isrh100-v5), 2026-12-09 |
| MI300X: DigitalOcean / Crusoe / Vultr | 2.59 / 3.45 / 3.99 | | | Vultr spot 1.85 | [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x), checked 2026-12-01 |

All prices are [S]. A cross-check of 13 providers on 2026-12-03 found H100
SXM at $2.69-8.07, H200 at $3.59-8.14 and B200 at $5.98-14.38
([gpuwerk](https://gpuwerk.com/blog/h100-h200-b200-rental-prices/)) [S].

### Cost formula [E]

* Node-hours = (training + self-generation + block stage 2 h + setup 1 h +
  evaluations) × 1.5, for debugging and failed runs.
* Self-generation runs at 12,000 tok/s per 8-GPU node (≈1,500 tok/s per GPU
  of batched decode for a 3.3B-active model).
* Price range:
  * low: the cheapest listed 8-GPU on-demand rate (Together $3.99 for H100,
    RunPod Secure $5.29 for H200, Nebius $8.50 for B200);
  * high: CoreWeave;
  * preemptible: Together.

### Options

| option | what it trains | tokens | hardware | training time, optimized / eager | GPU-h, optimized / eager | $ on demand, optimized | $ preemptible, optimized | $ on demand, eager | expected KL / top-1 [E] |
|---|---|---|---|---|---|---|---|---|---|
| **L** (local) | per layer: trits (STE), scales, router, HC | 1.2 M per layer, 2 epochs | 1× RTX 4090 | 7-14 h, card to itself | – | $0 | – | – | 0.115-0.13 / ~88% |
| **S** | L's block stage, then end-to-end training of the continuous set | 300 M | 8×H100 | 3.2 h / 26 h | 111 / 386 | $442-895 | $222 | $1,538-3,111 | 0.085-0.105 / 89-90.5%; P(≥ 90%) ≈ 1/2 |
| **M** | S + STE on the routed-expert trits | 1 B | 8×H200 | 9.5 h / 83 h | 238 / 1,116 | $1,257-1,934 | $713 | $5,901-9,080 | 0.065-0.085 / 90.5-92.5%; P(≥ 90%) ≈ 3/4 |
| **F**, 2 B | M + Q8 STE on mixers and shared, deterministic teacher; init from p3x33 or with a low-rank residual (owner's choice) | 2 B | 8×B200 | 10.4 h / 99 h | 240 / 1,306 | $2,039-3,450 | $1,116 | $11.1-18.8k | 0.05-0.065 (2 planes); 0.045-0.055 (3-plane init); P(KL ≤ 0.05) ≈ 1/3 |
| **F**, 5 B | as above | 5 B | 8×B200 | 26 h / 248 h | 522 / 3,187 | $4,436-7,504 | $2,427 | $27.1-45.8k | as above, if the curve has not flattened by 2 B |
| F, 2 B, on H200 | as above | 2 B | 8×H200 | 19 h / 165 h | 344 / 2,100 | $1,819-2,799 | $1,032 | $11.1-17.1k | as above |

The expected outcomes are judgment calls [E]. They rest on the §1
decomposition and on the size of the gaps in the literature [S]:

* EfficientQAT stays 2.93 points below full precision at 2 bits and 0.65 at
  3 bits on Llama-2-70B.
* PV+STE beat STE alone at 2 bits.
* ParetoQ reaches near full precision at 3 bits after 10 B tokens.
* Moonshot applied INT4 QAT to the MoE weights of Kimi K2 Thinking during
  post-training and reports its benchmarks at INT4; it published no recipe
  [S].

Not in the dollar figures:

* engineering time for the trainer (≈1-2 weeks [E]);
* moving the weights: 106 GB down to the node (from the hub if the model is
  published there, otherwise uploaded); egress of the 19-26 GB result costs a
  few dollars on hyperscalers and nothing on most neoclouds [E];
* hyperscaler on-demand rates, which are 1.5-3x the neocloud ones [S].

Spot capacity on AWS and Azure is cheap (H100 $3.59 / $2.27 [S]), but it
needs checkpoint and resume every ≤ 30 minutes. For M and F the optimizer
state is ~540 GB per checkpoint, minutes of writing each time [E].

Lambda's page lists no H200, and B200 only as 1-Click Clusters with a
2-week minimum [S]: 16 × 336 h × $9.86 ≈ $53k for even the smallest B200
cluster. That rules those out for runs measured in hours; its 8×H100
instances remain an option.

## 8. The local option: block-wise distillation on the 4090

It reuses the PTQ pipeline: `LayerStreamedCalibrator` (two resident layers,
side-stream prefetch, pinned chunks), the stage order (mixer, then MLP) and
`propagate="quantized"`.

For layer `i`:

1. **Buffers.** Keep the teacher stream `X_T`, the student stream `X_S`
   (16 KiB per token each) and the teacher targets `Y_T = f_T(X_T)`, together
   with the teacher's router logits on `X_T`.
2. **Train** the student layer on `X_S` with
   `nMSE(f_S(X_S), Y_T) + α · nMSE(f_S(X_S), f_T(X_S)) + γ · R`.
   * The first term asks the layer to correct the drift it inherits: the
     accumulated stream error is 0.10-0.45 [M].
   * The second is the local, GPTQ-like target. α is ablated in the pilot.
   * Trainable: the routed-expert latents (STE, initialized at the GPTQ
     dequantization), the scales, the router, and the layer's HC weights and
     norms. The Q8 mixers stay frozen.
   * Hyperparameters from EfficientQAT's Block-AP [S]: 2 epochs, learning
     rate 1e-4 for scales and 2e-5 for latents (its 2-bit setting), 2
     sequences per batch.
3. **Propagate:** `X_S ← f_S(X_S)` and `X_T ← Y_T`; write both for the next
   layer.

**Data.** 1.2 M tokens (586 × 2,048), 4x the PTQ calibration set [E]. Each
buffer is 19.7 GB; three live buffers plus the next layer's outputs need
~80 GB of NVMe scratch under `/mnt/4tb/tmp`. Host RAM (~15 GB free [M])
cannot hold them.

**Time [E from M].**

* A layer forward over 294,912 tokens takes ≤ 7.9 s [M-derived].
* Per layer:
  * training: 2 epochs × 1.2 M tokens × ≈3 forward-equivalents (forward +
    backward);
  * single passes: 1.2 M × 3 (teacher target, two propagations).
* That is 10.8 M token-layer forwards, 290 s at the measured rate.
* Overheads: x2-4 for autograd, the DeltaNet backward (PyTorch fallback, or
  fla on the 4090) and STE reassignment, giving 10-20 minutes per layer.
  Add 13-28 s of HDD layer load [M].
* Totals:
  * all 40 layers: **7-14 h**;
  * the layers 11-23 pilot: 2.2-4.3 h;
  * evaluation: 19-21 minutes [M: 1,115-1,251 s].

**Expected result [E]: KL 0.143 → 0.115-0.13, top-1 ~88%.** Block-wise
training reduces the weight error and each layer's router mismatch, but it
never sees the end-to-end routing response. Either way it is the first stage
of S and M; on a rented node it takes ~2 h [E].

## 9. Risks

1. **No trainer exists.** This is the main risk. The architecture is new:
   4-stream hyper-connections, the PLE n-gram table, Gated DeltaNet, the QSA
   indexer and 256-expert MoE. No Megatron or vLLM support is known, and the
   reference modules need `transformers` at commit 6259c23 [M].
   Mitigation: build on the reference modules plus fla kernels, and check
   them against the existing reference forward and KL tools before renting
   anything.
2. **Throughput lands at the eager tier.** Costs then grow 3.5-8x (§7).
   Mitigation: the 1×H100 smoke gate in §10.
3. **Noisy targets.**
   * 32% of tokens have near-tied teacher routers [M], and teacher
     nondeterminism sets a 0.039 floor [M].
   * Mitigation: a deterministic teacher and the margin-gated boundary loss.
   * Progress below ~0.04 cannot be measured against a nondeterministic
     reference. The evaluator's deterministic reference and noise-floor
     stream [M, task-bench doc] are required for F.
4. **KL improves but tasks do not**, or reasoning and code regress.
   Mitigation: task-benchmark gates, deduplicated held-out data and the chat
   sanity set.
5. **Long-context regression** from training at 4k. Mitigation: the 5% long
   slice. A needle-style check is not in the harness yet; add one before F.
6. **Expert collapse or imbalance** once the routers train. The KL to the
   teacher router preserves its balance; monitor per-layer expert usage
   (`qwen4-expert-usage.py collect`) and unrouted experts.
7. **STE instability with 2 planes:** codes oscillating at decision
   boundaries. Mitigation: reassign every k steps, freeze settled codes over
   time, or fall back to PV-style flips. Initialize from the GPTQ
   dequantization (§2).
8. **Export mismatch.** f16 scale rounding and plane canonicalization can
   move the result. Check it with the oracle test
   (`qwen4_ternary_oracle.rs`) and the resident parity tests (GPU) before
   reporting.
9. **VRAM competition.** The third plane (sibling `qwen4-expert-planes`) and
   a low-rank residual compete for the same 6.90 GiB [M]. Decide them
   together; S and M use no extra VRAM.
10. **Preemption and flaky storage.** Checkpoint every 30 minutes. Do not
    keep the only copy of a result on `/mnt/4tb`; copy it to `/mnt/2tb` and
    `artifacts/keep`.
11. **Licences.**
    * The model is Apache-2.0 [M, `LICENSE`].
    * Open-PerfectBlend components are Apache-2.0 or MIT [S].
    * WikiText is CC BY-SA [S].

    That is fine for internal training; check again before distributing
    derived weights.
12. **Interaction with sibling branches.** Rotation, scale tuning, QSA and
    expert planes may change the best starting checkpoint. Every option
    starts from whichever checkpoint wins §10 step 0.
13. **Price drift.** The prices are as of the read dates; re-check them at
    approval time.

## 10. Go/no-go measurements, in order

0. **Finish the cheap levers.** These run on sibling branches and the local
   GPU, with no spending:
   * evaluate the real Q8-mixer checkpoint (`qwen4-ptq.py evaluate`,
     ~21 minutes [M]);
   * expert planes p3x33 (~3.3 h of calibration plus evaluation [E,
     `qwen4-expert-planes-2026-12-05.md`]);
   * rotation, scale tuning and QSA.

   Record the best KL and top-1, with the noise floor printed beside them.
1. **Task benchmarks** of the best cheap-lever checkpoint against the Q8_0
   GGUF reference. The harness is built but not yet run [M]:
   * MMLU, 50 per subject, 0-shot: ~65-75 minutes for reference, noise floor
     and 3 configurations [E, task-bench doc];
   * GSM8K-250, HumanEval-164 and chat-20 on the resident executor:
     ~17 minutes per checkpoint [E];
   * the same on llama.cpp Q8_0: ~2.8 h [E].

   **NO-GO** (stop and ship the cheap levers) if either holds:
   * KL ≤ 0.089 (top-1 ≥ 90%) is already reached;
   * every task delta against Q8_0 is within noise: MMLU net paired flips
     ≤ 1 point (the accuracy SE is ~0.9 points at 2,850 items [M, task-bench
     doc]), GSM8K-250 and HumanEval-164 each within 3 points, and chat-20
     within 1 pass [E thresholds].

   **GO** to step 2 otherwise.
2. **Local pilot** (free; 2-4 h with the 4090 to itself): block-wise
   distillation of layers 11-23 only, all other layers bf16. This is the
   error study's partial protocol, so the baselines are measured: p2 in
   11-23 gives 0.1311 normal / 0.0608 forced, p3 in 11-23 gives 0.0591 /
   0.0108 [M].
   * (a) **GO** for S if the 2-plane pilot reaches forced KL ≤ 0.042 (−30%)
     and normal KL ≤ 0.105 [E thresholds].
   * (b) Repeat the pilot with an r = 16 residual on layers 11-23
     (+46 MB per layer) and compare it per byte with p3 (+177 MB per
     layer). This decides whether F uses a low-rank residual or the third
     plane.
   * **NO-GO** for S if the forced KL improves by less than 15%: block-wise
     training is not moving the weight error. Go straight to the M smoke
     test, or stop.
3. **Trainer smoke test** on one H100 rented by the hour (~2 h, ≈$10 [E:
   2 × $4.39-4.89]).
   * Numerics: a 2-layer truncated model against the reference.
   * Throughput: one layer, forward and backward, on one GPU.

   **GO** if the projection is ≥ 2,000 tok/s per GPU, which is within 40% of
   the optimized tier. Otherwise fix the kernels before renting a node.
4. **S pilot:** the first 50 M tokens of S on 8×H100 (~0.5 h of training at
   the optimized rate; ~1.5 node-hours with setup, ~$50 [E]).
   * **GO** if KL against the deterministic reference (65,536 evaluation
     tokens) falls ≥ 15% from the starting checkpoint and the flip rate
     falls.
   * **STOP** if KL rises or chat-20 regresses.
5. **After S,** measure KL and the tasks.
   * Stop if top-1 ≥ 90% and the tasks are within noise.
   * Otherwise run M, with its own gate: KL must keep falling by ≥ 5% per
     100 M tokens [E].
   * Run F only on the owner's explicit request, after the third-plane vs
     low-rank decision.

## 11. Code this plan needs (none of it is written)

All of it is additive and in new files; no shared function is refactored.

* **`crates/tritium-py/python/tritium/torch/qwen4_distill.py`** (new):
  * fake-quant routed experts: grouped GEMM over dequantized 2-plane weights,
    STE with nearest-code reassignment, LSQ-style scale gradients;
  * the deterministic MoE combine;
  * the routing-consistency loss and the chunked fused KD loss;
  * hidden-matching hooks;
  * FSDP2 + EP wiring;
  * a block-wise mode on `LayerStreamedCalibrator`.
* **`scripts/qwen4-distill.py`** (new): `block`, `train` and `export`
  subcommands.
* **Export.**
  * Write a format-v2 checkpoint through `TernaryCheckpointWriter`, with the
    trained trits and scales.
  * Put the trained bf16 tensors (router, HC, norms) in the layer files and
    `preserved.safetensors`.
  * Add a manifest extension, `"distilled-dense"`, that lists the bf16
    tensors that differ from the source.
* **Evaluator.**
  * The problem: `qwen4-ptq.py evaluate` takes every non-ternary tensor from
    the bf16 source (`Qwen4LayerSource`), and `read_ternary_layer` returns
    only trits and Q8 [M, code]. Trained router, HC and norm values would be
    silently ignored.
  * The fix: read those tensors from the checkpoint when the extension is
    present.
  * The Rust loader already reads bf16 tensors from the checkpoint's own
    layer files and `preserved.safetensors` [M, `qwen4_ternary.rs` module
    doc], so the resident executor needs no change.
* **Tests.** CPU tests on a tiny random Qwen4, as the task-bench tests do:
  * the STE forward equals `dequantize_planes` of the assigned codes;
  * the scale gradient matches finite differences;
  * export round-trips through `read_ternary_layer`;
  * readers refuse the new extension when they do not know it.

## Sources

Pricing and specifications (read 2026-12-01 to 2026-12-09):

* Together AI pricing: https://www.together.ai/pricing
* Nebius prices: https://nebius.com/prices
* Lambda pricing: https://lambda.com/pricing
* RunPod pricing: https://www.runpod.io/pricing
* CoreWeave pricing: https://www.coreweave.com/pricing
* AWS via Vantage: https://instances.vantage.sh/aws/ec2/p5.48xlarge ,
  https://instances.vantage.sh/aws/ec2/p5en.48xlarge ,
  https://instances.vantage.sh/aws/ec2/p6-b200.48xlarge
* Azure via Vantage: https://instances.vantage.sh/azure/vm/nd96isrh100-v5
* GCP a3-highgpu-8g: https://gcloud-compute.com/a3-highgpu-8g.html
* MI300X price table: https://www.amcompute.com/gpu-cloud-prices/mi300x ;
  DigitalOcean AMD pricing: https://docs.digitalocean.com/products/amd/details/pricing/
* Cross-provider check: https://gpuwerk.com/blog/h100-h200-b200-rental-prices/
* NVIDIA H100: https://www.nvidia.com/en-us/data-center/h100/ ; H200:
  https://www.nvidia.com/en-us/data-center/h200/ ; DGX B200:
  https://www.nvidia.com/en-us/data-center/dgx-b200/
* AMD MI300X data sheet:
  https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf ;
  dense BF16 figure: https://inferencex.semianalysis.com/chips/mi300x

Training throughput anchors:

* ATTUNE (Qwen3-30B-A3B on 8×H100, BF16): https://arxiv.org/abs/2610.17528
* Megatron Bridge performance archive:
  https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary-archive.html
* flash-linear-attention (Gated DeltaNet kernels, NVIDIA/AMD):
  https://github.com/fla-org/flash-linear-attention

Methods:

* BitNet Distillation (BitDistill): https://arxiv.org/abs/2510.13998
* ParetoQ: https://arxiv.org/abs/2502.02631
* EfficientQAT: https://arxiv.org/abs/2407.11062
* PV-Tuning: https://arxiv.org/abs/2405.14852
* MoEQuant (EBSS, AGQ): https://arxiv.org/abs/2505.03804
* EAQuant (router consistency): https://arxiv.org/abs/2506.13329
* VSRAQ (value and structure alignment for routing-consistent quantization):
  https://arxiv.org/abs/2606.05688
* Sparse Logit Sampling (unbiased cached-logit KD): https://arxiv.org/abs/2503.16870
* Hugging Face, fine-tuning LLMs to 1.58 bit:
  https://huggingface.co/blog/1_58_llm_extreme_quantization
* LQER: https://arxiv.org/abs/2402.02446 ; QERA: https://arxiv.org/abs/2410.06040
* ZeRO (16 B/parameter mixed-precision Adam): https://arxiv.org/abs/1910.02054
* Kimi K2 Thinking (INT4 QAT of MoE weights in post-training; no recipe
  published): https://www.kimi.com/blog/kimi-k2-thinking.html

Data:

* Open-PerfectBlend: https://huggingface.co/datasets/mlabonne/open-perfectblend
* WikiText: https://huggingface.co/datasets/Salesforce/wikitext

Repo evidence:

* `research/evidence/qwen4-ptq/error-floor/README.md` and `pass*.json`
  (KL decomposition, router ties and flips);
* `/mnt/4tb/artifacts/Tritium/keep/qwen4-ptq/round2-full/` (calibration
  timings);
* `docs/research/qwen4-ptq-multiplane-2026-12-04.md`,
  `qwen4-q8-mixers-2026-12-05.md`, `qwen4-expert-planes-2026-12-05.md` and
  `qwen4-task-bench-2026-12-05.md`;
* parameter counts from the safetensors headers of
  `/mnt/2tb/models/qwen4-35b-a3b`.
