# Qwen4-35B-A3B: frozen-trit scale tuning and low-rank compensation (2026-12-09)

Status: **built and tested on CPU; nothing has run on the GPU.**

* The Python calibration stage and its tests pass.
* The Rust host reader and reference pass their tests.
* The resident executor, its CUDA kernels, and the four GPU parity tests compile:
  clippy is clean with and without `--features cuda`, nvcc builds the PTX, and
  `--no-run` builds the tests.

Branch `agent/qwen4-scale-tune`, based on `agent/qwen4-quality` (PR #107). The RTX
4090 belonged to another session, so every number here comes from CPU runs. The GPU
commands are in [GPU follow-ups](#gpu-follow-ups).

Two cheap corrections run after the 2-plane GPTQ fit. Neither needs a training run.

* **(A) Scale tuning.** The trits stay frozen and only the f16 G128 scales move. Adam
  tunes an f32 master copy against the layer's bf16 outputs on calibration
  activations, then the result is rounded back to f16. The format does not change.
* **(B) Low-rank compensation** (LQER / EoRA). The forward becomes
  `y = W_hat x + U (V x)`, with bf16 `U [rows, r]` and `V [r, cols]` fitted to the
  quantization error `W - W_hat`. This adds a documented checkpoint extension,
  `lowrank-correction`.

## Bottom line

Measured on CPU, on real layers 0 (DeltaNet) and 3 (attention) of the existing
2-plane GPTQ checkpoint. Errors are held out. "Joint" is (B), then (A), then (B)
again; see [below](#both-alternate-do-not-stack).

* **Best cheap configuration: joint, rank 32, on the mixers and the shared
  expert, with the routed experts left at their GPTQ scales.**
  * It adds 73 MiB of VRAM.
  * It lowers the layer-local update error by 9.5 % (layer 0) and 7.9 % (layer 3).
  * EoRA alone gets 6.4 % and 6.6 %. (A) alone, at zero bytes, gets 4.9 % and
    2.9 %.
  * Per tensor, joint 32 lowers error by 19 % on the mixers and 34 % on the
    shared-expert linears (geometric means).
  * The calibration stage runs this configuration with
    `--scale-tune --lowrank-rank 32 --no-expert-scale-tune`. Without
    `--no-expert-scale-tune` it also tunes the routed experts, which the
    layer-level numbers above do not include (see the next bullets); that is the
    A/B variant in the GPU follow-ups.
* **Stacking (A) then (B) loses to (B) alone per tensor from rank ~16-32 up**
  (geometric means at r=32: mixers -15.7 % against -16.6 %, shared -31.6 %
  against -32.6 %). At the layer level it still beats (B) alone (-9.1 % against
  -6.4 % on layer 0, -7.4 % against -6.6 % on layer 3), so the per-tensor and
  layer-level measures disagree on stacking; the proxy does not separate why. The
  alternation beats both at every level measured: held out it beats (B) alone on
  38 of 39 (tensor, rank) pairs, and on the mixer linears it is never worse than
  (B) alone on the calibration objective.
* **(A) generalises unevenly.**
  * On layer 3 it raises held-out error on `o_proj` (+3.4 %) and the shared gate /
    up, while its calibration objective falls by up to 17 %. The exact optimum of
    the scales does the same.
  * The routed experts' tied tuning helps layer 0 (-8.4 %) and is neutral to
    slightly harmful on layer 3 (+0.4 %), so the recommended run leaves it off.
  * The real run uses 18x more calibration tokens than the proxy, which should
    help, but only the GPU evaluation can settle this.
* **Routed-expert LQER is not worth its VRAM.** It lowers block error by about
  2 % at rank 4 (440 MiB) and 4 % at rank 8 (880 MiB), and moves the layer error
  by 0.3-0.4 points. It stays optional and off by default.
* **Q8_0 mixers + shared expert remain far stronger**: -47 % / -36 % layer-local
  error for 836 MiB. Low-rank correction is a VRAM-cheap partial step toward Q8_0,
  not a replacement for it. Use it when the 836 MiB does not fit.
* **A rough guess at the KL payoff.** Assume KL tracks the layer-local error as it
  did for Q8_0 (KL 0.246 → 0.143 for -47 % / -36 %). Then joint 32 would recover
  about a fifth of that gap, landing near KL 0.225. This is a heuristic, not a
  measurement; step 4 of the GPU follow-ups measures it.

## (A) Scale tuning

Code: `crates/tritium-py/python/tritium/torch/ternary_corrections.py` holds the
algorithm. `qwen4_corrections.py` runs it as a calibration stage.

* Parametrisation: `s = s0 + rho * delta`. `rho` is the row's mean `|s0|`, so
  `delta` is dimensionless. Adam (lr 2e-3, betas 0.9/0.99, cosine schedule down to
  5 %, 300 steps) updates an f32 master copy. The result is rounded to f16.
* **Mixer linears** (DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj`; attention
  `q/k/v/o_proj`) minimise `tr(E H E^T) / tr(W H W^T)`, where `E = W - W_hat` and
  `H` is the full input second moment from the calibrator's `full` statistics over
  all calibration tokens.
  * With frozen trits, each row's objective is a quadratic form in its `P x G`
    scales. `linear_normal_equations` builds it once, in `O(P R C^2)`, and Adam
    runs on that form.
  * The same form gives the unrounded exact optimum (`exact_linear_scales`), which
    is the reference in the tests.
  * Each row keeps its new scales only if its rounded objective went down.
* **Shared expert**: tuned as one SwiGLU block, `down(silu(gate x) * up x)`, against
  the bf16 block's outputs.
  * It uses up to `--correction-rows` (8192) sampled input rows.
  * 25 % of the samples are held out, and the tuned scales are kept only if the
    held-out error falls.
* **Routed experts**: each expert is tuned as a SwiGLU block on its own routed
  tokens, 16 experts per batch.
  * Each expert gets up to `--correction-expert-tokens` (1024) of the
    `--correction-expert-rows` (32768) sampled hidden rows.
  * Acceptance is per expert, on held-out tokens.
  * Experts with fewer than 16 sampled tokens are left alone.
  * By default (`tie_groups`), each (plane, row) gets one `delta` shared by all its
    groups: `s = s0 (1 + delta)`. That is 16x fewer free parameters, because an
    expert's sample is small. `--expert-untied-scales` turns this off.
  * `--no-expert-scale-tune` leaves the routed experts at their GPTQ scales and
    tunes only the mixers and the shared expert. The manifest records
    `tune_experts`. This is the configuration the proxy measured at the layer
    level, and the recommended one. The proxy finds routed tuning mixed (see
    below), so turning it on is the A/B variant for the GPU evaluation. With it
    off, the stage does not sample routed tokens at all.
* The stage runs after GPTQ in each calibrator stage (mixer, then MLP). The
  corrected weights are written back into the resident layer, so later stages and
  layers calibrate on the corrected model.
  * The manifest gets a `scale_tune` block.
  * Each tensor gets a `layers.<i>.<name>.scale_tune` record with the objective
    before and after, rows or experts accepted, and tokens.

## (B) Low-rank compensation

### Fit

The rank-`r` `U V` that minimises `tr((E - U V) H (E - U V)^T)` is found this way:

1. Whiten the error, `E S`, where `S S^T = H + damp * mean(diag H) * I` and
   damp = 1e-4.
2. Take the truncated SVD of `E S` and map it back with `S^-1`.
3. Split `Sigma` evenly between `U` and `V`, then cast both to bf16.

There are two variants:

* **EoRA** uses the full `H`. It applies to the mixers and the shared expert.
* **LQER** uses only `diag H`. It applies to the routed experts, using each
  expert's `E[x^2]` shrunk toward the layer's pooled routed statistics
  (`shrink_expert_statistics`, prior 128 tokens).

Ranks are nested truncations of one SVD, so the error falls monotonically with `r`
(tested).

### Both: alternate, do not stack

Running (A) first and then fitting (B) to what is left gives a **worse** per-tensor
result than (B) alone once the rank is moderate (from about rank 16-32 on the real
layers below; at the layer level the stacked order still beats (B) alone, see the
layer table). Tuning the scales removes error that the correction would have removed
anyway, and what remains is harder to capture with a low-rank correction.

So when both are on, the stage alternates. For each **mixer linear**
(`tune_and_correct_linear`):

1. Fit `U0 V0` to the GPTQ residual.
2. Tune the scales against `W - U0 V0`. A row keeps its new scales only if that
   objective falls.
3. Refit `U V` to the new residual, and keep whichever of the two corrections is
   better.

Each step lowers the calibration objective, so for the mixer linears the result is
never worse than (B) alone on that objective.

The **shared and routed experts** have no such guarantee. Their block tuning takes
the first-pass corrections as fixed offsets, and keeps the tuned scales only if the
held-out block error falls (per block for the shared expert, per expert for the
routed experts). The correction is then refitted to the tuned planes
unconditionally (the (B) pass for the shared expert, `_lowrank_routed` for the
routed experts). Nothing compares the result with GPTQ + `U0 V0` under the
per-linear objective, so a tensor can end worse than (B) alone. The proxy measured
the shared expert's joint 32 at or below EoRA 32 on both layers. The records carry
`order`.

### Format: the `lowrank-correction` extension

| Tensor | dtype | shape |
|---|---|---|
| `<name>.lowrank_u` (beside `<name>.trits_d2` / `.scales`, or `.q8_0`) | BF16 | `[rows, r]`; stacked experts `[E, rows, r]` |
| `<name>.lowrank_v` | BF16 | `[r, cols]`; stacked experts `[E, r, cols]` |

* The manifest lists `"extensions": [..., "lowrank-correction"]` and adds a
  `lowrank_correction` block (scheme, `rank`, `expert_rank`, `damp`).
* Each corrected tensor gets a `layers.<i>.<name>.lowrank` record with the rank,
  the objective before and after, and the bytes.
* Readers refuse anything they do not understand:
  * Rust `Qwen4TernaryCheckpoint::open` refuses any extension other than
    `q8_0-linears`, `expert-extra-planes`, `lowrank-correction` and
    `hadamard-rotation`.
  * `Qwen4TernaryCheckpoint::linear` returns `W_hat` alone. The correction comes
    from `lowrank` / `lowrank_experts` (one stem) or `layer_lowrank` (every
    correction of a layer, which the resident loader uses).
  * `layer_lowrank` lists every `.lowrank_u` / `.lowrank_v` in the layer file. It
    refuses the layer if the manifest does not declare the extension, or if a
    correction sits on a projection the layer does not correct (another mixer
    kind's, or an unknown stem). So the resident executor never drops a correction
    silently. `lowrank` refuses an undeclared correction of the stem it is asked
    for.
  * A `U` without its `V` (or the reverse), a wrong shape, or a rank above 256 is
    refused.
  * The writer refuses ranks the readers would refuse before it calibrates:
    `--lowrank-rank` at most 256, `--lowrank-expert-rank` at most 8
    (`CorrectionOptions` checks the same).
  * The Python reader (`read_ternary_layer`) folds every correction it finds and
    refuses a `U` without its tensor or its `V` (or the reverse), and, when the
    directory has a manifest, a correction the manifest does not declare.
* The format is recorded as a proposed ADR:
  [`docs/adr/0190-qwen4-lowrank-correction-extension.md`](../adr/0190-qwen4-lowrank-correction-extension.md).
* `scripts/qwen4-q8-mixers.py` drops the corrections of the linears it replaces
  with Q8_0 and records `dropped_lowrank_rank`. The expert corrections stay.
* The Python readers fold the correction in: `read_ternary_layer` returns a
  `LowRankCorrected` entry, and `qwen4-ptq.py evaluate` / `oracle` run the forward
  with `W_hat + U V`.
* The oracle's `dequantized_checksums` describe `W_hat` alone, as before; a
  corrected tensor's entry adds `lowrank` with the rank and the checksums of `U`
  and `V`. The folded weight is not checksummed, because its low bits depend on
  the matmul's summation order. `qwen4_ternary_oracle.rs` checks both parts and
  fails if the checkpoint and the oracle disagree on which tensors carry a
  correction.

### Host reference and resident executor

* **Host reference.** `Qwen4LowRankCorrection::apply` (in
  `crates/tritium-nn/src/model/qwen4_ternary/lowrank.rs`) computes `t = V x` and
  then `y += U t`, accumulating in f32 in index order. `fold_into` adds `U V` to a
  dense weight.
* **Resident executor.** In `crates/tritium-cuda/src/cuda/backend/qwen4_resident/lowrank.rs`,
  each corrected projection gets two launches right after it, before anything reads
  its output.
  * `q4r_lowrank_down_rows` computes `t = V x`. Each warp handles one rank
    component, with lane-strided columns and a xor-tree warp sum.
  * `q4r_lowrank_up_rows` computes `y += U t`. Each thread handles one output row,
    summing over the rank in order.
  * The kernels are appended to `kernels/qwen4_resident.cu`.
  * Routed experts use the stacked `[E, ...]` factors, indexed by each slot's
    routed expert id. The shared expert's corrections target its slot (`top_k`),
    whether it sits in the stack or runs at Q8_0.
* **Decode and prefill are designed to be bit-identical** (not yet run on the
  GPU). Each decode launch is the batched prefill `RowsOp` instantiated for one
  token, and no output's arithmetic depends on the chunk size. The two prefill
  parity tests that check this are compiled only (step 1 of the GPU follow-ups).
* **Loading.** `Qwen4TernaryResident::load` uploads every correction of a layer
  that `layer_lowrank` returns (`Qwen4ResidentLayerSpec::lowrank_corrections`).
  The loader refuses undeclared corrections and corrections on a projection the
  layer does not correct (see the format section). The executor build refuses:
  * two corrections of one target;
  * a correction of the wrong geometry;
  * a correction that no projection of the layer takes, such as an attention
    target on a DeltaNet layer.
* **VRAM by default.** EoRA is on for the mixers and the shared expert whenever the
  manifest has a nonzero `rank`. The routed experts are optional
  (`--lowrank-expert-rank`, at most 8, enforced by the writer). Their cost is shown
  below and by `scripts/qwen4-resident-budget.py`.

## With the other extensions

* **`q8_0-linears`**: `scripts/qwen4-q8-mixers.py` drops the corrections of the
  linears it replaces (above), and the budget prices none on a Q8_0 linear; the
  expert corrections stay.
* **`expert-extra-planes`**: on a routed stack with extra planes, `W_hat` is the
  stack with each expert's extra planes folded in, and `U V` comes after them
  (Rust `dequantize_linear` then `fold_into`; Python
  `LowRankCorrected(base=ExpertExtraPlanes)`; the oracle folds the extra planes,
  records the checksums, then folds `U V`). `calibrate` composes the extra planes
  with the mixer and shared-expert corrections, and refuses them with routed-expert
  corrections (routed `--scale-tune`, `--lowrank-expert-rank`), which would see the
  stack's `P` planes alone; `correct_stage` refuses the same.
* **QSA**: independent of the weights; the corrections run under indexed attention
  unchanged (`qsa_lowrank_resident_matches_the_host_runner_past_the_budget`).
* **`hadamard-rotation`**: `U` / `V` act on the unrotated input, `W = unrotate(W_hat')
  + U V` (the executor's correction launches read the site's input, not the rotated
  scratch). `calibrate` refuses `--rotate` with any correction for now: the stage fits
  against the unrotated weights, and a tuned fit would lose its rotation record;
  `correct_stage` refuses rotated fits.

## Tests (CPU)

| Test | What it shows |
|---|---|
| `crates/tritium-py/tests/test_ternary_corrections.py` (9 tests) | Synthetic linear, 512 columns, 2-plane GPTQ fit, correlated inputs. **(A)** lowers the calibration objective from 5.465e-3 to 5.150e-3 (-5.8 %), within 0.04 % of the exact unrounded optimum (5.148e-3). Held-out output error drops from 5.577e-3 to 5.258e-3 (-5.7 %). A row is never accepted worse (checked with a deliberately overshooting learning rate). SwiGLU block tuning with tied and untied scales lowers held-out block error on a ragged 3-expert batch. **(B)** Held-out output error falls strictly with rank (EoRA / LQER: r0 5.86e-3 / 5.86e-3, r4 4.24e-3 / 4.48e-3, r16 2.13e-3 / 2.51e-3, r64 3.4e-4 / 5.2e-4). EoRA beats LQER at every rank on correlated inputs. Full rank is exact. `U (V x)` equals the folded dense weight. Batched expert fits equal one-at-a-time fits, and the randomized SVD is within 5 % of exact. **Alternating** (B, A, B), synthetic 64x512: every step lowers the objective. At rank 4 / 16 it reaches 3.91e-3 / 1.61e-3 on calibration, against 4.28e-3 / 1.80e-3 for (B) alone and 4.01e-3 / 1.72e-3 for (A) then (B). Held out it also beats (B) alone (4.13e-3 vs 4.51e-3 at rank 4). |
| `crates/tritium-py/tests/test_qwen4_corrections.py` (8 tests) | A tiny synthetic `Qwen4MoeForCausalLM` (H=256, 2 layers, 4 experts top-2, PLE) is calibrated on CPU through the real `LayerStreamedCalibrator` + `correct_stage` + `TernaryCheckpointWriter`, and the manifest is written through the script's `correction_manifest` / `write_manifest_with_extensions`. Every scale-tune and low-rank record improves its objective. `read_ternary_layer` reads back exactly the propagated weights. The corrected model's logits are closer to bf16 than the uncorrected model's. With `tune_experts=False` the routed experts get no scale-tune record while the mixers and shared expert are still tuned. The script's manifest entries for four option sets, and the extension merging beside another feature's `extensions`. Ranks above 256 (above 8 for the routed experts) are refused by `CorrectionOptions` and by the argument parser. The oracle's checksums cover `W_hat` and `U` / `V` separately, and its fold is `W_hat + U V`. |
| `crates/tritium-nn/src/model/qwen4_ternary/lowrank.rs` (4 unit tests) | Reading, `apply` == `fold_into`, stacked experts, and refusal of undeclared corrections (by `lowrank`, `lowrank_stems` and `layer_lowrank`), unknown extensions and malformed factors. `layer_lowrank` (the resident loader's path) reads each correction at its projection's real geometry and refuses a correction on an attention stem in a DeltaNet layer, on an unknown stem, or a `V` without its `U`. `cargo test -p tritium-nn --lib qwen4_ternary`: 8 passed, including these 4. |
| `crates/tritium-nn/tests/qwen4_ternary_oracle.rs` (ignored, real checkpoint) | `dequantization_reproduces_the_oracle_checksums` also checks each correction's `U` / `V` checksums against the oracle's `lowrank` entries. **Compiled (`--no-run`), not yet run** (step 5 of the GPU follow-ups). |
| `crates/tritium-nn/tests/qwen4_resident.rs` (4 new GPU tests) | Rank-8 corrections on every projection, plain and Q8_0 mixers. The resident executor must match the host reference per layer and per token, and batched prefill must be bit-identical to token-by-token decode. They skip at runtime without a CUDA device. **Compiled (`--no-run`), not yet run.** |

Commands (CPU only; the `--noconftest` avoids the native-extension conftest):

```
CUDA_VISIBLE_DEVICES= python -m pytest -q --noconftest \
    crates/tritium-py/tests/test_ternary_corrections.py \
    crates/tritium-py/tests/test_qwen4_corrections.py      # 17 passed, ~2 min idle (11 min on a loaded host)
```

## CPU proxy on real layers

`scripts/qwen4-corrections-proxy.py` runs on the CPU and needs about 10 GB of RAM.
It measures the corrections on real layers without a calibration run.

* **Data.** The bf16 model's real layers run on 32 calibration sequences x 512
  tokens (16,384 tokens) and 8 held-out evaluation sequences x 512 (4,096 tokens,
  from wikitext2-test and perfectblend-heldout).
* **Checkpoint.** It uses the existing 2-plane GPTQ checkpoint's trits and scales
  (`/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq`).
* **What it measures.** For each correction it measures held-out output error
  against bf16, at three levels:
  * per tensor: `||X (W - W_hat)^T||^2 / ||X W^T||^2`;
  * per SwiGLU block: shared expert, and routed experts on their routed tokens;
  * per layer: the local update error `||f_hat(h) - f(h)|| / ||f(h) - h||`, the
    quantity `qwen4-ptq.py evaluate` reports. For this checkpoint the GPU
    evaluation gave 0.099 (layer 0) and 0.220 (layer 3); the proxy measures 0.101
    and 0.217.
* **Limits.**
  * Inputs are the bf16 model's, with no quantized propagation.
  * The calibration statistics come from 16k tokens, not the real run's 295k.
  * Routed-expert scale tuning ran on the 32 most-routed experts only, because of
    CPU time. The layer-level rows keep the routed experts at GPTQ, or GPTQ + LQER.
* **Layers.** The full analysis covers layer 0 (DeltaNet) and layer 3 (the first
  attention layer). Layers 1-2 are only propagated. One analysed layer takes 45-60
  min on the shared, loaded CPU.
* **Output.** Reports are `proxy-layer0.json` / `proxy-layer3.json` in
  `/mnt/4tb/artifacts/Tritium/keep/qwen4-scale-tune/`. The system OOM killer (swap
  full, other sessions' jobs) stopped the first layer-3 run in its routed-expert
  phase. Its per-tensor and shared-block numbers come from that run's log. The
  routed and layer-level numbers come from a rerun of the same layer with only the
  rank-32 sweep (`--ranks 32 --joint-ranks 32`). The rerun reproduced the first
  run's rank-32 numbers to within 0.1 %.

Command:

```text
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python scripts/qwen4-corrections-proxy.py \
    --model /mnt/2tb/models/qwen4-35b-a3b --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq \
    --calibration $D/calibration.pt --evaluation $D/evaluation.pt --ngram-rows $D/ngram-rows.pt \
    --layers 4 --analyze-layers 0 3 --calibration-sequences 32 --evaluation-sequences 8 \
    --length 512 --expert-tokens 512 --tune-experts 32 --report proxy.json
```

### Per tensor (held-out output error, change from GPTQ)

"(A) tune" is scale tuning alone, and "exact scales" is the unrounded least-squares
optimum of the scales. "(A)→EoRA" is (A) followed by (B) fitted to the residual.
"joint" is the alternation the calibration stage uses.

| layer | tensor | GPTQ error | (A) tune | exact scales | EoRA 8 | EoRA 32 | EoRA 128 | LQER 32 | (A)→EoRA 32 | joint 8 | joint 32 | joint 128 | Q8_0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (DeltaNet) | `out_proj` | 0.00942 | -7.6 % | -7.8 % | -5.2 % | -17.4 % | -43.4 % | -7.1 % | -20.2 % | -11.9 % | -22.2 % | -45.5 % | -99.7 % |
| 0 (DeltaNet) | `in_proj_qkv` | 0.00459 | -3.2 % | -3.1 % | -5.2 % | -15.6 % | -36.8 % | -9.1 % | -13.8 % | -8.0 % | -17.6 % | -38.1 % | -99.9 % |
| 0 (DeltaNet) | `in_proj_z` | 0.00217 | -3.9 % | -3.8 % | -6.6 % | -17.8 % | -40.7 % | -11.6 % | -16.4 % | -9.4 % | -19.9 % | -42.0 % | -99.9 % |
| 0 (DeltaNet) | `shared gate_proj` | 0.00199 | -2.1 % | -1.9 % | -12.8 % | -32.1 % | -68.0 % | -28.9 % | -32.0 % | -14.7 % | -34.1 % | -68.7 % | -99.8 % |
| 0 (DeltaNet) | `shared up_proj` | 0.00167 | -2.1 % | -2.1 % | -11.8 % | -30.3 % | -66.4 % | -26.4 % | -29.2 % | -14.2 % | -32.3 % | -67.2 % | -99.8 % |
| 0 (DeltaNet) | `shared down_proj` | 0.00118 | -12.7 % | -14.3 % | -24.8 % | -62.6 % | -94.4 % | -23.3 % | -62.1 % | -33.3 % | -64.7 % | -94.5 % | -98.9 % |
| 3 (attention) | `q_proj` | 0.00205 | -1.7 % | -1.7 % | -2.9 % | -10.4 % | -29.7 % | -5.0 % | -9.3 % | -4.6 % | -11.7 % | -30.8 % | -99.9 % |
| 3 (attention) | `k_proj` | 0.0177 | -0.5 % | -0.5 % | -8.3 % | -25.4 % | -61.1 % | -23.7 % | -25.1 % | -9.9 % | -27.4 % | -62.1 % | -99.8 % |
| 3 (attention) | `v_proj` | 0.0166 | -2.0 % | -2.0 % | -5.6 % | -19.4 % | -54.7 % | -15.9 % | -19.7 % | -7.9 % | -21.4 % | -55.8 % | -99.8 % |
| 3 (attention) | `o_proj` | 0.0148 | +3.4 % | +3.8 % | -3.0 % | -9.0 % | -28.6 % | -5.8 % | -3.4 % | -0.9 % | -9.4 % | -29.9 % | -99.7 % |
| 3 (attention) | `shared gate_proj` | 0.0111 | +0.9 % | +1.0 % | -5.0 % | -18.4 % | -52.1 % | -16.1 % | -16.2 % | -5.2 % | -19.1 % | -52.9 % | -99.8 % |
| 3 (attention) | `shared up_proj` | 0.0228 | +0.6 % | +0.6 % | -4.9 % | -17.1 % | -50.3 % | -15.1 % | -15.2 % | -5.3 % | -18.0 % | -51.1 % | -99.8 % |
| 3 (attention) | `shared down_proj` | 0.0198 | -0.1 % | -0.1 % | -7.2 % | -21.8 % | -56.4 % | -17.3 % | -21.0 % | -7.6 % | -22.5 % | -57.0 % | -99.8 % |

Geometric mean over the tensors, change in held-out error from GPTQ:

| rank | whole-model bytes (mixers + shared) | mixers: EoRA | LQER | (A)→EoRA | joint | shared expert: EoRA | LQER | (A)→EoRA | joint |
|---|---|---|---|---|---|---|---|---|---|
| 0, (A) only | 0 | -2.3 % | | | | -2.7 % | | | |
| 8 | 18 MiB | -5.3 % | -3.0 % | -6.2 % | -7.6 % | -11.4 % | -7.6 % | -12.8 % | -14.0 % |
| 16 | 37 MiB | -9.5 % | -6.1 % | -9.6 % | - | -20.1 % | -12.8 % | -20.4 % | - |
| 32 | 73 MiB | -16.6 % | -11.4 % | -15.7 % | -18.7 % | -32.6 % | -21.4 % | -31.6 % | -34.2 % |
| 64 | 146 MiB | -27.6 % | -20.4 % | -25.5 % | - | -49.5 % | -35.1 % | -48.0 % | - |
| 128 | 292 MiB | -43.3 % | -34.6 % | -40.5 % | -44.6 % | -70.8 % | -58.4 % | -69.2 % | -71.3 % |

(7 mixer tensors and 6 shared-expert tensors over layers 0, 3. The exact unrounded optimum of the scales: mixers -2.2 %, shared -3.0 %.)

* **(A) reaches its optimum, but the optimum does not always generalise.**
  * Adam's held-out error is within 0.4 % of the exact optimum's on every tensor
    except layer 0's shared `down_proj` (1.9 %).
  * On layer 0 it helps every tensor. On layer 3 it raises held-out error on
    `o_proj` and the shared gate / up, although the calibration objective falls on
    all of them (by 17 % on `o_proj`).
  * The exact optimum does the same, so the cause is the calibration statistics,
    not the optimiser: 16k tokens, and a shift between the calibration mix and the
    held-out text.
  * More tokens help everywhere:

| layer | tensor | 4k tokens | 8k | 16k | calibration objective at 16k |
|---|---|---|---|---|---|
| 0 | `out_proj` | -6.3 % | -7.1 % | -7.6 % | -16.0 % |
| 0 | `in_proj_qkv` | -2.4 % | -3.0 % | -3.2 % | -8.8 % |
| 0 | `in_proj_z` | -3.0 % | -3.7 % | -3.9 % | -8.8 % |
| 0 | `shared gate_proj` | -1.4 % | -2.0 % | -2.1 % | -10.2 % |
| 0 | `shared up_proj` | -1.5 % | -1.9 % | -2.1 % | -10.6 % |
| 0 | `shared down_proj` | -12.3 % | -12.7 % | -12.7 % | -19.4 % |
| 3 | `q_proj` | -1.2 % | -1.6 % | -1.7 % | -7.0 % |
| 3 | `k_proj` | +0.0 % | -0.4 % | -0.5 % | -5.6 % |
| 3 | `v_proj` | -1.6 % | -1.9 % | -2.0 % | -7.7 % |
| 3 | `o_proj` | +4.6 % | +3.8 % | +3.4 % | -17.2 % |
| 3 | `shared gate_proj` | +1.5 % | +1.0 % | +0.9 % | -6.6 % |
| 3 | `shared up_proj` | +1.0 % | +0.7 % | +0.6 % | -6.5 % |
| 3 | `shared down_proj` | +0.1 % | -0.0 % | -0.1 % | -2.5 % |

  The real run tunes on 295k tokens, the same statistics GPTQ used, so its held-out
  gain should be at or above these numbers. The layer-3 sign flip is the risk the
  GPU evaluation has to rule out. See [Not done](#not-done).
* **(B) gain by rank.** EoRA (full second moment) gets about 1.5-2x the reduction
  LQER (diagonal) gets at the same rank. That is why the mixers and the shared
  expert use EoRA.
* **Order matters.**
  * (A) then (B) beats (B) alone at rank 8, but loses to it on most tensors from
    rank 16-32 up.
  * The alternation beats (A) then (B) on every tensor and rank measured.
  * It beats (B) alone on 38 of 39 (tensor, rank) pairs held out. The exception is
    layer-3 `o_proj` at rank 8 (-0.9 % against -3.0 %), the tensor where (A) itself
    does not generalise.

### Shared expert as a block (held-out block output error)

| layer | GPTQ error | per-linear (A) | block (A) | EoRA 8 | EoRA 32 | block (A)→EoRA 32 | joint 32 | EoRA 128 | Q8_0 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00178 | -14.8 % | -22.4 % | -27.6 % | -61.3 % | -56.4 % | -62.3 % | -92.1 % | -99.2 % |
| 3 | 0.0469 | -2.3 % | +1.6 % | -7.7 % | -23.8 % | -15.6 % | -23.8 % | -58.7 % | -99.9 % |

* **Layer 0.** Block tuning beats tuning each linear separately, because it sees
  the SwiGLU nonlinearity. Followed by EoRA it loses to EoRA alone; the alternation
  wins.
* **Layer 3.** Block tuning raises held-out block error by 1.6 %, although it
  passed its own check on the 25 % of calibration rows it holds out. In the
  alternation, the same held-out check (now with the first EoRA corrections
  applied) rejected the tuned scales, so joint 32 equals EoRA 32. That is the
  block tuning's acceptance test (`_tune_block` in the stage), not a
  keep-the-better comparison, which only the mixer linears have.

### Routed experts (held-out routed tokens)

| layer | experts | GPTQ error | LQER 1 | LQER 2 | LQER 4 | LQER 8 | tied (A) | untied (A) | tied (A)→LQER 4 | joint LQER 4 | tied (A)→LQER 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | all 256 (median 402 calibration tokens) | 0.024 | -0.5 % | -1.1 % | -2.2 % | -4.2 % | - | - | - | - | - |
| 0 | 32 most routed (1006-2793 tokens) | 0.0257 | -0.4 % | -0.8 % | -1.8 % | -3.6 % | -8.4 % | -2.6 % | -9.9 % | -10.2 % | -11.4 % |
| 3 | all 256 (median 285 calibration tokens) | 0.0419 | -0.5 % | -1.0 % | -1.8 % | -3.5 % | - | - | - | - | - |
| 3 | 32 most routed (1001-8156 tokens) | 0.049 | -0.6 % | -1.1 % | -2.0 % | -3.6 % | +0.4 % | +3.6 % | -1.3 % | -1.4 % | -2.7 % |

LQER bytes per layer: r=1: 2.75 MiB, r=2: 5.50 MiB, r=4: 11.00 MiB, r=8: 22.00 MiB (x40 layers for the model).

* **LQER buys little.** On the routed experts it lowers error by about 2 % at rank 4
  (440 MiB) and 3.5-4 % at rank 8 (880 MiB). With few tokens per expert (median
  285-402 here), the diagonal statistics do not find much low-rank structure.
  That is why routed LQER is off by default.
* **Tied scale tuning is free, but its effect is mixed.**
  * On layer 0's most-routed experts it lowers error by 8.4 %. On layer 3's it
    raises error by 0.4 %, although 31 of 32 experts passed their per-expert
    held-out check.
  * Untied tuning is worse on both layers. This is why routed tuning defaults to
    `tie_groups`.
  * The GPU evaluation decides whether it stays on. `--no-expert-scale-tune`
    turns it off and still tunes the mixers and the shared expert.

### Layer-local update error (held-out)

| layer | GPTQ | (A) mixers + shared | EoRA 32 | EoRA 32 + LQER 4 | (A)→EoRA 32 | (A)→EoRA 32 + LQER 4 | joint 32 | joint 32 + LQER 4 | Q8_0 mixers + shared | Q8_0 + LQER 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (DeltaNet) | 0.101 | -4.9 % | -6.4 % | -6.7 % | -9.1 % | -9.4 % | -9.5 % | -9.8 % | -46.7 % | -47.1 % |
| 3 (attention) | 0.2173 | -2.9 % | -6.6 % | -7.0 % | -7.4 % | -7.8 % | -7.9 % | -8.3 % | -36.3 % | -36.9 % |

* **Joint.** At the layer level, the alternation at r=32 (73 MiB for the whole
  model) lowers the local update error by 9.5 % (layer 0) and 7.9 % (layer 3).
  EoRA alone gets 6.4 % and 6.6 %.
* **(A) alone** gets 4.9 % and 2.9 %, at no cost. That holds even on layer 3, where
  `o_proj` alone got worse: the q / k / v gains outweigh it.
* **Routed LQER at r=4** adds only 0.3-0.4 points for 440 MiB.
* **Q8_0 is far stronger.** The Q8_0 mixers and shared expert lower the error by
  47 % and 36 %, for 836 MiB.
  * EoRA approaches Q8_0 per tensor only at rank 128 or more (-29 to -94 %).
  * Q8_0's per-tensor error is about 100-1000x lower than the 2-plane fit's.

So low-rank correction is a VRAM-cheap partial step toward Q8_0 quality, not a
replacement for it. Use it only where the budget rules Q8_0 out. On a Q8_0-mixer
checkpoint, the corrections that still apply are the routed-expert scale tuning
(free) and the optional routed LQER (weak).

## VRAM

Each correction costs `2 * r * (rows + cols)` bytes in bf16, plus a few KB of
`t = V x` scratch. Per layer at rank `r`:

| Family | bytes per layer |
|---|---|
| DeltaNet mixer (qkv 8192x2048, z 4096x2048, out 2048x4096) | 45,056 r |
| Attention mixer (q 8192x2048, k/v 512x2048, o 2048x4096) | 43,008 r |
| Shared expert (gate/up 512x2048, down 2048x512) | 15,360 r |
| All 40 layers, mixers + shared expert | 2,396,160 r |
| Routed experts, 256 x (gate_up 1024x2048 + down 2048x512), all 40 layers | 115,343,360 r |

`scripts/qwen4-resident-budget.py` gives the exact totals for the current 2-plane
checkpoint (`/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq`; 24 GiB card, 600 MiB
context reserve):

| Configuration | total | headroom | added |
|---|---|---|---|
| 2-plane GPTQ, no corrections | 15.690 GiB | 7.713 GiB | - |
| + EoRA r=16 (mixers + shared) | 15.726 GiB | 7.677 GiB | 36 MiB |
| + EoRA r=32 | 15.761 GiB | 7.641 GiB | 73 MiB |
| + EoRA r=64 | 15.833 GiB | 7.570 GiB | 146 MiB |
| + EoRA r=128 | 15.976 GiB | 7.427 GiB | 292 MiB |
| + EoRA r=32 + routed LQER r=4 | 16.191 GiB | 7.211 GiB | 513 MiB |
| + EoRA r=32 + routed LQER r=8 | 16.621 GiB | 6.782 GiB | 953 MiB |
| Q8_0 mixers + shared expert (for comparison) | 16.506 GiB | 6.896 GiB | 836 MiB |
| Q8_0 mixers + shared + routed LQER r=4 | 16.936 GiB | 6.466 GiB | 1,276 MiB |

The routed-expert corrections cost 110 MiB per unit of rank (r=4: 440 MiB; r=8:
880 MiB). That is why they are off by default.

Decode reads are small. Every token reads all mixer and shared-expert factors
(76.7 MB at r=32, about 0.08 ms at 1 TB/s), but only its 8 routed experts' factors.

Launch count matters more. Each correction adds two kernel launches per projection
per token. At r=32 on mixers and shared that is 2 x (3 + 3) x 30 DeltaNet layers +
2 x (4 + 3) x 10 attention layers = 500 extra graph nodes per decode token, or
~0.5-1 ms at ~1-2 us per node. Expert
corrections add 4 more per layer. If the GPU measurement shows this matters, merge
the down-projections that share an input (qkv with z, gate with up, and routed with
shared) into one launch.

## GPU follow-ups

None of these commands has been run. Run each one detached:
`systemd-run --user --unit=... timeout ...`. The time estimates are for the 4090
when nothing else is using it. Steps 2-5 run the recommended configuration (routed
experts at their GPTQ scales, as the proxy measured it); the variants after them
are the A/B runs.

```text
PY=/mnt/4tb/tmp/tritium-qwen4-ptq/venv/bin/python
D=/mnt/4tb/tmp/tritium-qwen4-ptq/data
K=/mnt/4tb/artifacts/Tritium/keep/qwen4-scale-tune
M=/mnt/2tb/models
# 1. Resident parity: four rank-8 tests (plain and Q8_0 mixers). Each checks the
#    executor against the folded host reference per layer and per token, and
#    checks that batched prefill is bit-identical to decode. Also rerun the
#    existing tests to catch regressions.
#    ~2-4 min GPU (synthetic tiny model), after a ~10-20 min build.
cargo test --locked -p tritium-nn --features cuda --test qwen4_resident lowrank -- --test-threads=1 --nocapture
cargo test --locked -p tritium-nn --features cuda --test qwen4_resident -- --test-threads=1
# 2. Pilot: 4 layers with both corrections; read the per-tensor records
#    (~15 min: ~185 s per layer for capture + fit, plus an estimated <1 min of
#    corrections per layer without the routed tuning).
$PY scripts/qwen4-ptq.py calibrate --model $M/qwen4-35b-a3b --tokens $D/calibration.pt \
    --ngram-rows $D/ngram-rows.pt --out $M/qwen4-35b-a3b-ternary-ptq-joint-pilot \
    --planes 2 --gptq --scale-tune --lowrank-rank 32 --no-expert-scale-tune --layers 4
# 3. Full calibration (~2.5 h, estimate). The baseline 2-plane GPTQ run took
#    7,413 s; the mixer and shared-expert corrections add an estimated <1 min per
#    layer.
$PY scripts/qwen4-ptq.py calibrate --model $M/qwen4-35b-a3b --tokens $D/calibration.pt \
    --ngram-rows $D/ngram-rows.pt --out $M/qwen4-35b-a3b-ternary-ptq-joint32 \
    --planes 2 --gptq --scale-tune --lowrank-rank 32 --no-expert-scale-tune
# 4. KL / top-1 against bf16 (~21 min).
$PY scripts/qwen4-ptq.py evaluate --model $M/qwen4-35b-a3b --tokens $D/evaluation.pt \
    --ngram-rows $D/ngram-rows.pt --ternary $M/qwen4-35b-a3b-ternary-ptq-joint32 \
    --label joint32 --report $K/joint32-eval.json
# 5. Oracle on the corrected checkpoint (~7 min), then the resident oracle test
#    (~10 min). The oracle checksums W_hat and the U / V factors separately and
#    folds U V into the forward; the test checks both checksums against the
#    checkpoint, then parity. It also reports decode and prefill rates, which is
#    where the cost of the extra launches shows.
$PY scripts/qwen4-ptq.py oracle --model $M/qwen4-35b-a3b --ternary $M/qwen4-35b-a3b-ternary-ptq-joint32 \
    --out $K/oracle-joint32
TRITIUM_QWEN4_TERNARY=$M/qwen4-35b-a3b-ternary-ptq-joint32 TRITIUM_QWEN4_ORACLE=$K/oracle-joint32/oracle.json \
    cargo test -p tritium-nn --release --features cuda --test qwen4_ternary_oracle -- --ignored --nocapture --test-threads=1
# Variant R: routed-expert scale tuning on as well (~3-3.5 h: the routed block
#    tuning, 16 batches x 300 Adam steps per layer, adds roughly 1-1.5 min per
#    layer), then Q8_0 mixers + shared expert on top (CPU; keeps the tuned routed
#    experts and drops the mixer and shared corrections), then both evaluated
#    (~40 min).
$PY scripts/qwen4-ptq.py calibrate --model $M/qwen4-35b-a3b --tokens $D/calibration.pt \
    --ngram-rows $D/ngram-rows.pt --out $M/qwen4-35b-a3b-ternary-ptq-joint32-routed \
    --planes 2 --gptq --scale-tune --lowrank-rank 32
$PY scripts/qwen4-q8-mixers.py --ternary $M/qwen4-35b-a3b-ternary-ptq-joint32-routed \
    --source $M/qwen4-35b-a3b --out $M/qwen4-35b-a3b-ternary-ptq-joint32-routed-q8mixers
$PY scripts/qwen4-ptq.py evaluate --model $M/qwen4-35b-a3b --tokens $D/evaluation.pt \
    --ngram-rows $D/ngram-rows.pt \
    --ternary $M/qwen4-35b-a3b-ternary-ptq-joint32-routed $M/qwen4-35b-a3b-ternary-ptq-joint32-routed-q8mixers \
    --label joint32-routed joint32-routed-q8mixers --report $K/joint32-routed-eval.json
```

Total: about 3.5 h of GPU time for steps 1-5, most of it step 3. Steps 1 and 2 are
the cheap go/no-go checks. Variant R adds about 4 h.

* Compare the result with 2-plane GPTQ: KL 0.246, top-1 82.9 %.
* Compare it with Q8_0 mixers + shared expert: KL 0.143, top-1 87.5 %.
* Variant R decides whether the routed tuning stays: the proxy saw -8.4 % on
  layer 0's most-routed experts and +0.4 % on layer 3's.
* Routed LQER (`--lowrank-expert-rank 4`) is only worth a separate run if step 4
  shows the routed experts dominate. The proxy says it buys little for 440 MiB.
* If step 4 falls short of the proxy, the scale tuning is the first suspect,
  because the proxy saw it fail to generalise on layer 3. Rerun step 3 without
  `--scale-tune` (EoRA alone; ~2.3 h calibration and ~21 min evaluation) to
  separate the effects.

Disk: each checkpoint is about 20 GB. The corrections add 73 MB at r=32. The
Q8_0 derivative is about 21 GB.

## Merging with sibling branches

`agent/qwen4-expert-planes` adds the `expert-extra-planes` extension from the same
base. Two things need care when the branches merge; neither shows up as a textual
conflict by itself:

* **The manifest's `extensions` list.** This branch never passes `extensions=` as a
  keyword of the manifest `dict(...)`. `calibrate` writes the manifest through
  `write_manifest_with_extensions`, which merges `corrections.extensions` into
  whatever list the other entries carry. Keep the sibling's `**extension` inside
  the `dict(...)` and this wrapper around it. Two `extensions=` keywords in one
  `dict(...)` raise a `TypeError` at manifest-write time, after the whole
  calibration.
* **The sibling's Python extension check.** That branch adds `KNOWN_EXTENSIONS`
  and `check_extensions` to `qwen4_ptq.py` and calls the check from
  `read_ternary_layer` and `oracle`. Add `"lowrank-correction"` to
  `KNOWN_EXTENSIONS` in the merge, or `evaluate`, task-bench and expert-usage raise
  on every corrected checkpoint. Also confirm the oracle's `layer_state` keeps the
  `.lowrank_u` / `.lowrank_v` entries for `record_checksums` and
  `fold_lowrank_corrections`.
* Both branches edit the known-extension check in `Qwen4TernaryCheckpoint::open`
  (a textual conflict). The merged check must accept all three names and still
  set the `lowrank` flag this branch reads.

## Not done

* **Nothing has run on the GPU.** That covers the resident parity tests, a real
  calibration with the corrections, and the KL / top-1 evaluation; steps 1-5 above
  do all three. Until then the only real-model evidence is the CPU proxy, on 2 of 40
  layers.
* **Decode cost is not measured.** Each correction adds two launches per corrected
  projection (500 graph nodes per decode token at r=32). Merging the
  down-projections that share an input is not implemented.
* **The mixer scale-tune acceptance is in-sample.**
  * A row keeps its tuned scales if the objective on the full calibration second
    moment falls. The proxy shows this can raise held-out error (layer-3 `o_proj`).
  * A held-out check would need a second second-moment accumulator over a slice
    of the calibration tokens. That accumulator lives in the shared calibrator, so
    it is left for after the GPU evaluation shows whether the 295k-token run has
    the problem. A cheaper alternative is a ridge pull toward the GPTQ scales.
  * The shared and routed blocks already hold out 25 % of their samples. On layer
    3 that check still passed tuned scales that were worse on the evaluation text.
* **Proxy limits.**
  * Inputs are the bf16 model's, with no quantized propagation.
  * The calibration statistics come from 16k tokens.
  * Routed scale tuning and routed joint were measured on the 32 most-routed
    experts per layer only.
* **`scripts/qwen4-q8-mixers.py` on a corrected checkpoint** (dropping the replaced
  linears' corrections) has not been run end to end on a real checkpoint.
* **No CPU test runs the script's `calibrate` itself**: it needs CUDA. The
  end-to-end CPU test repeats its per-layer wiring (sampler, `correct_stage`, the
  record merge) and writes the manifest through the script's own
  `correction_manifest` and `write_manifest_with_extensions`. The sampler sizing
  (`rows_per_call` over the real chunk count) and the rest of the script path first
  run in step 2.
* **The shared and routed experts have no keep-the-better step** in the
  alternation (see [above](#both-alternate-do-not-stack)). Adding one would compare
  the refitted result with GPTQ + `U0 V0` under the block objective on held-out
  samples.
