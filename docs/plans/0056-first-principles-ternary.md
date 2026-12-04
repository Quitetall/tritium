# 0056 — First-principles ternary: what the error actually is (updated 2026-10-07)

Research program from plan `vast-wibbling-gadget` (ADR 0044's consolidation plan moved to 0055).
Goal: decide what information would improve ternary quantization **fundamentally**, before building a
method, for two objectives:

- **A. Conversion** — fp model → 100% ternary arithmetic at fp quality (larger is fine; any PTQ +
  training phases).
- **B. Size vs quality** — sub-3-plane, 1.7–3.5 bpw.

All results: branch `research/first-principles` (worktree `~/tritium-fp`), harnesses under
`crates/tritium-nn/tests/`, each with its measured table in the module doc. SmolLM2-135M on the
WikiText-2 400k/32,768 basis unless stated; Qwen3.5-0.8B-Base on the same protocol re-tokenized.
Host (CPU tape / host runner) measurements; fp activations unless stated. Quality results only —
none of this is a speed claim.

## Results

| # | Question | Answer | Commit |
|---|---|---|---|
| H7 | Were ternary activations measured in the right basis? | **No.** The 2026-09-16 table quantized activations unrotated while weights were rotated. In the executed basis: x5 +0.32→**+0.11%**, x4 +3.49→**+0.87%**, x3 +37.9→**+8.0%**, int4-g128 +208→**+33%**. Promote bar (rotated x4 ≤ +0.5%) missed; full-ternary point stays x5. | e93cf25b |
| H1 | Is the quadratic model valid at ternary error sizes? | **Yes, exactly.** Loss along each quantization ray is quadratic (R = 1.00/1.01 at T=2/3) and additive (joint/Σ 1.02–1.03, 42 tensors). Gram / diag-Fisher rank the curvature part at +0.76..+0.86. | 3ce37be9 |
| H1b | Then why does allocation fail? | The measured per-tensor cost is dominated by a first-order term `gᵀE` (odd part 1.8× the even part at T=3; 16/42 tensors *improve* loss alone), and that term **does not replicate** across disjoint text (r = −0.46..+0.38). It is sample noise: first-order, while reallocation gains are second-order, and per-unit SNR falls with finer granularity. | 3ce37be9 |
| H4 | Does recurrent (DeltaNet) error amplify with position? | **Not within 2k tokens** (Qwen3.5-0.8B, T=2). DeltaNet gates — Bonsai's fp holdout — cost ~0.001 nats, flat, = their matched MLP control. DeltaNet-proj rise past 512 not resolved vs control; softmax-attention excess *falls* with position. Long context (16k+) untested. | 901ed12c |
| H3 | How much gauge is left beyond the Hadamard? | **~2% at T=2, ~0 at T=3.** Hadamard beats a random dense rotation by 16%/3.4% (structure, not incoherence). Sign gauge: noise floor SD 0.9%/0.6%; best-of-16 signs −3.15% vs H128 at T=2 but +1.40% at T=3; block size within noise. | 42182cac |

Also landed: tied-embedding Qwen3.5 loading + a doc-hidden tensor-transform research seam
(11e8ab35; fp matches transformers within 0.13%).

## Thesis status

- **T2 (beyond quadratic): KILLED** (H1).
- **T3 (temporal amplification): unsupported ≤ 2k** (H4); a long-context arm is the only open test.
- **T1 (gauge-fixing): the Hadamard already harvests it**; admissible residual is noise-level and
  T-dependent (H3). Not the method core.

## What this says, from first principles

1. The ternary error's effect on loss is a stable **quadratic form** plus a **first-order sample term
   of the same size**. Anything that ranks units, configurations or methods by measured loss on a
   finite sample is fighting a first-order noise with a second-order signal. That single fact
   explains the whole allocation record (lost to uniform, to random, and on a 5-unit exact problem).
2. The quadratic form is **well estimated by cheap proxies** (Gram/Fisher, rank ~0.8), so the stable
   objective exists — what has been missing is the discipline to optimize and *score* it rather
   than raw per-unit loss.
3. The big exact symmetries are **already used** (Hadamard ≫ random rotation ≫ none). Residual
   gauge search sits at the configuration-noise floor (0.6–0.9% ppl, 1 SD).
4. For Objective A, activations are **cheaper than we believed** in the executed basis: rotated x4
   (6.34 bits, multiply-free) is +0.87% and already beats shipping int8-per-row (+1.09%).

## Measurement rule adopted

Single-draw comparisons between quantizer configurations below **~2% ppl are unresolved**
(gauge noise SD 0.6–0.9%); per-unit measured loss is not a valid allocation or ranking signal.
Compare methods with seed/gauge replication or score the curvature (even) part.

## Open (not run)

- **Trellis-coded trit-planes** — Viterbi-decoded convolutional code over F₃, any rate.
- **H2** — pairwise interactions; largely answered by joint/Σ = 1.02–1.03.
- **H4b** — 16k-token recurrent amplification.
- Whether the curvature (even) part replicates across samples — assumed (PSD sum), not measured.

## Round 2 (2026-09-24 .. 10-07): H6, H8, BlockLDLQ, H5

| # | Question | Answer | Commit |
|---|---|---|---|
| H6 | Does output-side curvature help GPTQ? | **Yes.** Kronecker GPTQ (`A ⊗ G`, sampled-label Fisher G, λ_G=0.5) vs shipping input-only GPTQ: T=2 ppl −3.3%, curvature −4.5%; T=3 curvature −6.0% (ppl −0.6%, in noise). Fitter `salt_fit::fit_tensor_kronecker`, = GPTQ bit-exact at G=I. | e3647ff6, e906a31e |
| H8 | Are ternary planes the best additive structure? | The 1/3 ladder is already the optimal **scalar** structure (free scales/Lloyd ≤0.2 dB; rotated weights are Gaussian to 0.03 dB). Coding the finest plane with the extended ternary Golay code [12,6,6] (Construction A, T+½ trits, still a ternary plane, 0.73 dB granular gain) beats every uncoded structure at equal bits: 18× ppl at 2.50 bpw and −16% at 4.09 bpw vs time-sharing; −41% / −3.6% vs the best single scalar. | 8ccb0f5a |
| H8b | Does GPTQ-style feedback compose with the code? | **Yes.** Golay + BlockLDLQ (12-column blocks): 1+½ ppl 129→82.6; 2+½ curvature −15%, half of ladder+GPTQ interpolated at the same 4.09 bpw. | 8d888e22, bec3a59c |
| H8c | Does the output side compose with the code? | **Yes.** Golay + Kronecker LDLQ (A ⊗ G): 1+½ ppl 82.6→76.7 (−7.2%), curvature −7.9%; 2+½ curvature −4.8% (ppl in noise). Best 4.09-bpw fit. | 03c31d0d, this note |
| H8d | Does the Golay gain transfer? | **Yes, larger.** Qwen3.5-0.8B, plain fit: vs time-share 8.2× ppl at ~2.5 bpw, −10.9% at ~4.1 bpw (curvature halved at both); vs best single scalar 3.3× / −1.7% ppl, −45% / −22% curvature. | this note |
| H8e | Does a trellis code beat Golay? | **No — ties.** SmolLM2 plain Viterbi, 64/256 states: +0.60/+0.53 dB over the ladder curve vs Golay +0.64/+0.57; curvature 0.70×/0.84× vs Golay 0.74×/0.84×. Golay keeps random-access 12-blocks, so it stays the structure. | coded_planes.rs |
| H5 | Does WikiText ppl rank methods correctly? | **It is the noisy one.** A null pair of equivalent sign gauges differs 5.8% in ppl at T=2 but 0.8% in the antithetic curvature; curvature's noise floor is 0.04 / 0.25 of the method spread (T=2 / T=3), ppl's 0.33 / 0.25. Self-trace calibration wins on-policy KL and loses on WikiText: each calibration wins on its own domain. | a47e162d, 8931e133 |

### Method direction this points to (Objective B, 1.7–3.5 bpw)

Code across weights (Golay planes; trellis-coded planes for arbitrary rates), fit against the
stable curvature objective with both input and output sides (BlockLDLQ × Kronecker), calibrate on
the deployment distribution, and score with the antithetic curvature plus on-policy KL — never
single-draw ppl below ~2%.

### Integer-only training (Objective A side study, branch `research/eat-residual-carry`)

An integer latent that carries its remainder in optimizer state matches fp32 STE+SGD exactly
(92.05% vs 92.03% on the EAT-O MNIST protocol); EAT-O's 73% was its controller discarding
evidence. Extra optimizer state buys only averaging (as in fp32); the ceiling was the model, and
capacity lifts it: a correct global scale (free) 92→95.5%, width and planes stack to 97.25%, and
at equal bytes width beats planes at small budgets. Commits e64b46e7, bf7d60c3, 88914045.

All results here are the performer's own measurements; per AGENTS.md they await independent
review before any paper claim.
