# Qwen4-35B-A3B: block-wise distillation on the 4090 (2026-12-09)

Status: **built and tested on CPU; nothing has run on the GPU.** The RTX 4090 was lent
to another session while this was written, so every number marked [E] below is an
estimate and the GPU commands are ready to run, not run.

This is option **L** of the distillation plan
([qwen4-distillation-plan-2026-12-09.md](qwen4-distillation-plan-2026-12-09.md), §8 and
§10 step 2). Each decoder layer is trained on its own, one at a time, against the bf16
layer. The result is written as an ordinary format-v2 checkpoint that the Python
evaluator, the oracle and the Rust loader read.

* Code: [`qwen4_distill.py`](../../crates/tritium-py/python/tritium/torch/qwen4_distill.py)
  (the stage), [`scripts/qwen4-distill.py`](../../scripts/qwen4-distill.py) (the CLI),
  and reader changes in `scripts/qwen4-ptq.py` and `qwen4_ternary.rs`.
* Tests: [`test_qwen4_distill.py`](../../crates/tritium-py/tests/test_qwen4_distill.py)
  (CPU, tiny synthetic Qwen4) and the Rust test
  `distilled_dense_tensors_are_read_from_the_layer_file`.

## What one layer does

For decoder layer `i` in `--layers FIRST-LAST`, with the bf16 model as the teacher:

1. **Teacher pass.** The bf16 layer runs on the teacher stream `X_T`. It writes `Y_T`
   (the next teacher stream) and, if a routing loss is on, its router logits. On the
   held-out sequences it also keeps the local target `f_T(X_S)`. With `--alpha` it
   writes `f_T(X_S)` for the training sequences too.
2. **Student.** The same resident layer gets the start checkpoint's layer, loaded
   through the checkpoint readers (trits and f16 scales, Q8_0 linears, low-rank
   corrections, distilled tensors). Its standard forward on the held-out student
   stream gives the "before" numbers.
3. **Train** the trainable groups (next section) on the student stream `X_S`, against
   ```
   ||f_S(X_S) - Y_T||^2 / ||Y_T||^2
     + alpha * ||f_S(X_S) - f_T(X_S)||^2 / ||f_T(X_S)||^2
     + route_kl * KL(softmax z_T || softmax z_S)
     + route_margin * hinge + route_weight * top-k weight MSE
   ```
   The routing terms are the plan's §3 `R_l`:
   * the hinge is `max(0, delta - (min_{K_T} z_S - max_{not K_T} z_S))`, counted only
     on tokens whose teacher 8th/9th logit margin is at least `delta` (0.0625);
   * the weight term is the squared difference of the top-8 weights, renormalized
     over the teacher's set `K_T`.

   Every one of these weights defaults to 0: the default objective is the stream nMSE
   alone, EfficientQAT's Block-AP objective.
4. **Export** (format v2, next sections). Then read the layer back through the
   readers into the resident layer. The "after" numbers come from that read-back
   layer, so they describe the file, not the trainer's in-memory state.
5. **Accept or revert.** If training made the held-out objective worse, the start
   checkpoint's layer is written unchanged and the record says `accepted: false`
   (`--no-accept` turns this off).
6. **Propagate.** `X_S <- f_S(X_S)` with the written weights, through the standard
   forward under deterministic kernels. `X_T <- Y_T`. The next layer trains on the
   already-distilled student stream (sequential, as the plan asks).

Layers before `FIRST` run as the bf16 model on one shared stream. For the 11-23 pilot,
`X_S = X_T` at layer 11.

### What trains (`--train`)

| group | tensors | how |
|---|---|---|
| `scales` | routed experts' G128 plane scales | fp32 masters, Adam. Exact LSQ-style gradient `dL/ds_p = sum_group dL/dW * t_p`. Exported rounded to f16 |
| `latents` | routed experts' weights | STE. The fp32 latent starts at the **dequantized start checkpoint** (`sum_p s_p t_p`), not at bf16, so the GPTQ codes are reproduced exactly. Every `--reassign-every` steps (16) the trits are re-assigned to the exact nearest 2-plane code under the f16-rounded scales (`_assign_planes`, the PTQ's own assignment). Adam moments in bf16 (`--latent-moments`) |
| `lowrank` | per-expert `U [rows, r]`, `V [r, cols]` | fp32, Adam. Initialized by LQER: an activation-weighted SVD of `W_bf16 - W_hat`, under the routed tokens' shrunk `E[x^2]` from the teacher pass. `--lowrank-init zero` or `checkpoint` (the start's own factors) are the alternatives |
| `router` | `mlp.gate.weight` | fp32 master, Adam |
| `shared-gate` | `mlp.shared_expert_gate.weight` | fp32 master, Adam |
| `norms` / `norms-mlp` | HC `hc_norm`s, DeltaNet `norm`, attention `q_norm`/`k_norm`, PLE norms / only the MLP HC norm | fp32 masters, Adam |
| `hc` / `hc-mlp` | both hyper-connections / only the MLP one | fp32 masters, Adam |
| `deltanet-gates` | `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias` | fp32 masters, Adam |

The Q8_0 mixers and shared expert, the QSA indexer and the PLE projections never
train. The default is `scales,latents,router`. `--train scales` alone keeps the trits
frozen and tunes only the scales.

Two execution paths:

* **MLP half only.** When nothing in the mixer half trains (PLE, attention HC,
  attention or DeltaNet), the mixer half's output is computed once per layer and
  cached. Training then runs only the MLP half: HC, router, shared expert and
  experts. This is the default groups' path.
* **Whole layer.** When a mixer-half group trains, the whole layer runs with autograd,
  the mixer half under activation checkpointing. This is slower because of the
  DeltaNet backward.

The routed-expert forward used in training sorts the (token, slot) rows by expert. It
runs one SwiGLU per expert with a hand-written backward, so the weight gradient is one
buffer per tensor, not one per expert. It then permutes the rows back to slot order and
sums over the 8 slots. There is no `index_add_`, so it is deterministic. The dense
expert weights are rebuilt every micro-batch from the int8 trits and fp32 scales (plus
`U V`), in 16-expert chunks. The backward saves nothing of the weights' size.

Learning rates follow EfficientQAT's 2-bit Block-AP setting where it has one: 1e-4 for
scales, 2e-5 for latents, 2 epochs, 2 sequences per optimizer step. Each group's rate
follows a cosine schedule down to 10% of its start. Low-rank uses 1e-4 and dense
tensors 2e-5 [E: no published setting].

### Determinism and resume

* Every layer's shuffling and initialization is seeded by `sha256(seed, layer)`.
* The teacher pass, propagation and held-out metrics run under
  `torch.use_deterministic_algorithms` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
* Streams live in memory-mapped files in `--work`, 16 KiB per token each:
  `t-NN.bin` (teacher), `s-NN.bin` (student), `y.bin`, `mid.bin`, `zt.bin`, and
  `yts.bin` with `--alpha`.
* `progress.json` records the next layer, the stream files and every finished layer's
  record. It is written atomically after the layer's checkpoint file and manifest.
* Rerunning the same command resumes at the next layer. A rerun with different options
  or data is refused (the options hash is stored).
* `--stop-after N` stops cleanly after layer N.
* The test `test_resume_from_a_layer_checkpoint_is_identical` checks that a run
  stopped after layer 0 and resumed writes byte-identical layer files and identical
  records to an uninterrupted run.

## How it is stored

The output is format v2 (`tritium.qwen4-ternary-ptq-safetensors-v2`). Each written
layer `layer-NN.safetensors` holds:

* **routed experts:** `<name>.trits_d2` (D2-packed, `[P, E, R, C/4]`) and `<name>.scales`
  (f16 `[P, E, R, C/128]`), in the canonical form: non-negative scales, descending per
  group;
* **low-rank** (if trained or present in the start): `<name>.lowrank_u` /
  `.lowrank_v` (bf16), extension `lowrank-correction`, as the scale-tune branch
  defined it;
* **everything else from the start layer file, byte for byte:** the Q8_0 linears and
  every bf16 tensor;
* **trained bf16 tensors** in place of the start's values, under their own names and
  dtype (bf16).

The manifest (`tritium-ternary.json`) is the start manifest plus:

* `extensions` += `distilled-dense` (when a dense group trains) and
  `lowrank-correction` (when `lowrank` trains);
* `distilled_dense`: the full names of the bf16 tensors that differ from the bf16
  source (a trained tensor that ended equal to the source is not listed);
* `layers["i"]`: the writer's records, with `distill` (algorithm, `rejected`, groups)
  and `lowrank` entries;
* `distillation`: the run identity (options, data, held-out indices) and each layer's
  before/after numbers;
* `derived_from`: the start checkpoint.

`preserved.safetensors` (embeddings, `lm_head`, HC mixer) is hard-linked from the start
once every layer of the model is written. A pilot over 11-23 writes only those layer
files, which is what `qwen4-ptq.py evaluate` expects of a partial checkpoint.

**Readers.**

* **Rust** (`Qwen4TernaryCheckpoint::open`) already read every bf16 tensor from the
  layer files (`layer_bf16(index, "mlp.gate.weight", ...)`). It now accepts the
  `distilled-dense` extension (`QWEN4_DISTILLED_DENSE_EXTENSION`) and still refuses
  unknown ones.
* **`qwen4-ptq.py evaluate`** took every non-ternary tensor from the bf16 source, so it
  ignored trained tensors. It now applies the `distilled_dense` tensors of each label's
  layer after its ternary and Q8 tensors, and restores the source values before the
  next label. It refuses a manifest extension outside `q8_0-linears`,
  `lowrank-correction` and `distilled-dense`.
* **`qwen4-ptq.py oracle`** loads every layer-file tensor, so it already used them. It
  now refuses unknown extensions too.
* **`qwen4-error-floor.py`** (branch `agent/qwen4-error-floor`, not merged) still takes
  only trits. Evaluate distilled checkpoints with `qwen4-ptq.py evaluate`, which now
  also has the forced-routing view (below).

**Forced routing in the evaluator.** `qwen4-ptq.py evaluate --forced-routing` adds a
`LABEL@forced` stream per config. At every layer, its expert indices and weights are
replaced by the reference forward's, the error study's `route: forced`. The go/no-go
gates need both KL views from one deterministic evaluation. The extra streams cost
16 KiB per token each on the GPU: 1 GiB per label for the 65,536 evaluation tokens.

## Tests (CPU, tiny synthetic Qwen4)

`crates/tritium-py/tests/test_qwen4_distill.py` uses a randomized bf16
`Qwen4MoeForCausalLM`: H=256, 2 layers (DeltaNet with PLE, full attention), 4 experts,
top-2. The fixture calibrates it into a 2-plane GPTQ checkpoint, then moves its mixers
and shared expert to Q8_0 with `qwen4-q8-mixers.py`, which is the pilot's starting
point.

Run: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -m pytest --noconftest -q crates/tritium-py/tests/test_qwen4_distill.py`.

All 18 tests pass in ~60 s with `OMP_NUM_THREADS=4`. With the default thread count on a
loaded machine, the same run took over 9 minutes. The suites that share
`qwen4-ptq.py` also pass: `test_qwen4_corrections`, `test_qwen4_ptq`,
`test_ternary_corrections` and `scripts/tests/test_qwen4_task_bench`, 65 passed and 1
skipped together. The Rust reader tests (`q8_checkpoint_tests`, 3 tests) and
`cargo clippy -p tritium-nn --all-targets -D warnings` are clean.

What the tests check:

* **The split forward is the layer.** `mixer_half` then `mlp_half` equals
  `Qwen4ChunkRunner.forward_layer` bit for bit, on a DeltaNet layer, an attention layer
  and the fixture's PLE layer. The training expert combine (slot order, no
  `index_add_`) matches it to 1e-5.
* **Gradients.**
  * The hand-written SwiGLU expert backward equals autograd through a naive per-token
    loop, in f64 to 1e-10, and passes `gradcheck`.
  * The plane-weight function's scale, `U` and `V` gradients equal autograd's, and the
    scale gradient matches a central finite difference.
  * The latent gets the weight gradient unchanged (straight through).
* **STE keeps valid trits.**
  * A latent initialized at the dequantized GPTQ weights re-assigns to the same weights,
    so the GPTQ codes are reproduced.
  * After perturbing the latents and scales, every weight takes the nearest of the 9
    two-plane codes under the f16 scales.
  * Export gives non-negative, descending f16 scales whose dequantization equals the
    nearest-code model.
* **Training reduces block error vs the PTQ init** (2-plane GPTQ + Q8_0 start, `scales,latents`,
  3 epochs of 6 steps):

  | layer | held-out objective before -> after | stream rel. error before -> after |
  |---|---|---|
  | 0 (DeltaNet + PLE) | 0.01468 -> 0.01356 (-7.6%) | 0.1211 -> 0.1164 |
  | 1 (attention) | 0.06770 -> 0.06383 (-5.7%) | 0.2598 -> 0.2523 |

  With `lowrank` (r = 4, LQER init) added, the objective falls to 0.01324 and 0.06172.
  At this learning rate no code flips in 18 steps, so `latents` adds nothing over
  `scales` here. At `lr_latents=1e-2`, 0.27% of codes flip per reassignment.

  Layer 1's *local* update error rises slightly (0.1656 -> 0.1661). That is expected at
  `alpha = 0`: the objective is `Y_T`, and the layer trades some local error for
  correcting the drift it inherits.
* **Resume is identical.** A run stopped after layer 0 and resumed matches an
  uninterrupted run (low-rank, flipping latents, router):
  * the records are identical;
  * every tensor in both layer files is equal bit for bit, and so is their metadata
    (safetensors orders metadata keys by hash, so the raw bytes are not compared);
  * the manifests agree.

  A changed option set is refused on the same work directory.
* **Export round-trips through the readers.**
  * Trits and scales are written; the Q8_0 linears and every untrained tensor are byte
    for byte the start's.
  * `distilled_dense` lists the trained router and MLP HC tensors.
  * `read_distilled_dense` and `layer_overrides` return them, and nothing is returned
    without the extension.
  * The low-rank factors come back as `LowRankCorrected`.
  * The final propagated student stream equals a fresh forward of the written checkpoint
    loaded through the readers, bit for bit.
* **The evaluator uses distilled tensors.** `qwen4-ptq.py evaluate`:
  * gives different KL for the distilled checkpoint with and without the
    `distilled-dense` declaration;
  * restores the source tensors between labels, so a second label's KL is the same as
    when it runs alone;
  * adds `LABEL@forced` streams whose normal-routing KL is unchanged;
  * refuses an unknown extension.
* **Reverting.** A layer trained at absurd learning rates (most codes rewritten in
  place) is rejected. The written layer is the start's, trits and scales equal, and its
  held-out numbers are the start's.
* **Also covered:** `alpha` plus all three routing terms on a shared and a distilled
  stream; mixer-half groups (`hc`, `norms`) training through the checkpointed mixer;
  the CLI (`--dry-run`, `--stop-after`, resume, `subset`).

## Commands

The same variables are used throughout:

```sh
PY=/mnt/4tb/tmp/tritium-qwen4-ptq/venv/bin/python
R=<checkout>                               # the repo with this branch merged
M=/mnt/2tb/models
D=/mnt/4tb/tmp/tritium-qwen4-ptq/data      # calibration.pt (144 x 2048), evaluation.pt, ngram-rows.pt
W=/mnt/4tb/tmp/tritium-qwen4-distill       # stream scratch (NVMe), removed after each run
```

Check `df -h /mnt/4tb` first. The run refuses to start if its peak streams would push
the work filesystem past 90% (`--disk-limit`). `qwen4-distill.py run --dry-run ...`
prints the plan without loading anything.

### 0. Data

**Quick set (exists).** `$D/calibration.pt` holds 144 sequences (295 k tokens), and
`$D/ngram-rows.pt` covers it. Run the pilot on it first: it is a quarter of the plan's
data, and it measures the real per-layer cost.

**Plan set (1.2 M tokens).** 588 sequences = 392 PerfectBlend + 196 WikiText-2 train.
The evaluation split depends only on `--blend-rows`, the shuffle seed and the eval
counts, so `evaluation.pt` comes out identical. Check it with `cmp`, then build the
n-gram rows over the new calibration and the evaluation tokens:

```sh
timeout 3600 $PY $R/scripts/qwen4-ptq.py prepare-data --model $M/qwen4-35b-a3b \
  --perfectblend <Open-PerfectBlend arrow dir> --wikitext <wikitext arrow dir> \
  --out $D/x4 --calibration-blend 392 --calibration-wiki 196
cmp $D/x4/evaluation.pt $D/evaluation.pt
timeout 7200 $PY $R/scripts/qwen4-ptq.py ngram-rows --model $M/qwen4-35b-a3b \
  --tokens $D/x4/calibration.pt $D/evaluation.pt --out $D/x4/ngram-rows.pt
```

### 1. Matched baselines (CPU and symlinks, minutes)

The plan's gates compare the pilot with the *matched* baseline: experts at 2 planes in
11-23 only, Q8_0 mixers and shared expert there, bf16 everywhere else. The 12-05
`q8mixers` checkpoint has exactly that in every layer, so a symlinked view of its
layers 11-23 is the p2 baseline. It is also the pilot's start, so the pilot's untrained
state *is* this baseline. The p3 baseline needs Q8_0 mixers on the mixed-p3
checkpoint's layers 11-23 first.

```sh
timeout 600 $PY $R/scripts/qwen4-distill.py subset \
  --checkpoint $M/qwen4-35b-a3b-ternary-ptq-q8mixers --layers 11-23 --out $M/qwen4-p2e-q8ms-l11-23
timeout 7200 $PY $R/scripts/qwen4-q8-mixers.py --ternary $M/qwen4-35b-a3b-ternary-ptq-mixed-p3-l11-23 \
  --source $M/qwen4-35b-a3b --out $M/qwen4-35b-a3b-ternary-ptq-mixed-p3-l11-23-q8ms --layers 11-23 --threads 8
timeout 600 $PY $R/scripts/qwen4-distill.py subset \
  --checkpoint $M/qwen4-35b-a3b-ternary-ptq-mixed-p3-l11-23-q8ms --layers 11-23 --out $M/qwen4-p3e-q8ms-l11-23
```

### 2. Pilot: layers 11-23, 2 planes (option L, plan §10 step 2a)

Start from the 2-plane GPTQ experts with Q8_0 mixers (`q8mixers`). Train scales,
latents and router. Layers 0-10 run bf16.

```sh
systemd-run --user --unit=qwen4-distill-pilot --working-directory=$R \
  timeout 36000 $PY $R/scripts/qwen4-distill.py run \
  --model $M/qwen4-35b-a3b --start $M/qwen4-35b-a3b-ternary-ptq-q8mixers \
  --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --held-out 8 \
  --out $M/qwen4-35b-a3b-distill-p2-l11-23 --work $W/pilot-p2 \
  --layers 11-23 --train scales,latents,router --micro-sequences 2 --batch-sequences 2
```

* For the plan's data, use `--tokens $D/x4/calibration.pt --ngram-rows $D/x4/ngram-rows.pt --held-out 12`.
* The run deletes each layer's streams once the next pair is written, and the last
  pair when it completes. After it finishes, `$W/pilot-p2` holds only `progress.json`
  (the per-layer records, also in the output manifest); remove it.
* To resume after a stop, run the same command again.
* Ablations named by the plan, each with its own `--out` and `--work`:
  * `--alpha 1` (the local target);
  * `--route-kl 1 --route-margin 1` (routing consistency);
  * `--train scales` (frozen trits).

### 3. Pilot (b): r = 16 low-rank residual on 11-23

The same pilot with a trained rank-16 `U V` per routed expert, LQER-initialized. It
adds 46 MB per layer; p3 experts add 177 MB. Compare it per byte with the p3 baseline.

```sh
systemd-run --user --unit=qwen4-distill-pilot-r16 --working-directory=$R \
  timeout 36000 $PY $R/scripts/qwen4-distill.py run \
  --model $M/qwen4-35b-a3b --start $M/qwen4-35b-a3b-ternary-ptq-q8mixers \
  --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --held-out 8 \
  --out $M/qwen4-35b-a3b-distill-p2r16-l11-23 --work $W/pilot-p2r16 \
  --layers 11-23 --train scales,latents,lowrank,router --lowrank-rank 16 --micro-sequences 2
```

The Python PTQ CLI caps expert rank at 8 (`LOWRANK_MAX_EXPERT_RANK`, a VRAM budget for
all 40 layers). The distiller and the Rust reader allow up to 256. Rank 16 on 13 layers
costs ~0.57 GiB of VRAM in the executor [E: 110 MiB per unit rank over 40 layers, x 16
x 13/40].

### 4. Evaluation (plan §10 step 2 gates)

One deterministic evaluation of the baselines and the pilots, with the noise floor and
both routing views:

```sh
systemd-run --user --unit=qwen4-distill-eval --working-directory=$R \
  timeout 10800 $PY $R/scripts/qwen4-ptq.py evaluate --model $M/qwen4-35b-a3b \
  --tokens $D/evaluation.pt --ngram-rows $D/ngram-rows.pt \
  --ternary $M/qwen4-p2e-q8ms-l11-23 $M/qwen4-35b-a3b-distill-p2-l11-23 \
            $M/qwen4-p3e-q8ms-l11-23 $M/qwen4-35b-a3b-distill-p2r16-l11-23 \
  --label p2e-q8ms-l11-23 distill-p2-l11-23 p3e-q8ms-l11-23 distill-p2r16-l11-23 \
  --forced-routing --deterministic --noise-floor --report <evidence dir>/pilot-eval.json
```

`--deterministic` and `--noise-floor` are the defaults; they are spelled out here.

### 5. Full run (all 40 layers)

Only after a GO at step 2. Start from the matched full checkpoint, `q8mixers`, which
has 2-plane experts in every layer. Use the plan data and the options the pilot chose.

```sh
systemd-run --user --unit=qwen4-distill-full --working-directory=$R \
  timeout 86400 $PY $R/scripts/qwen4-distill.py run \
  --model $M/qwen4-35b-a3b --start $M/qwen4-35b-a3b-ternary-ptq-q8mixers \
  --tokens $D/x4/calibration.pt --ngram-rows $D/x4/ngram-rows.pt --held-out 12 \
  --out $M/qwen4-35b-a3b-distill-p2 --work $W/full --layers 0-39 \
  --train scales,latents,router --micro-sequences 2
```

Evaluate it with the command in step 4, using
`--ternary $M/qwen4-35b-a3b-ternary-ptq-q8mixers $M/qwen4-35b-a3b-distill-p2`.

## GPU time and disk [E]

Nothing here has been measured on the GPU. The estimates start from the plan's measured
layer forward (≤ 7.9 s per 294,912 tokens) and 13-28 s HDD layer load. The per-step
costs are kernel-count and memory-traffic estimates for the 4090.

| step | tokens | per distilled layer | total |
|---|---|---|---|
| pilot 11-23, quick set | 295 k | ~2-4 min | **~45-75 min** (13 layers, plus ~8 min for the bf16 prefix 0-10) |
| pilot 11-23, plan set | 1.2 M | ~6-11 min [E]; plan: 10-20 | **~1.5-2.6 h** (plan: 2.2-4.3 h) |
| pilot (b) r = 16 | same | +10-20% (factor GEMMs) | as above, +10-20% |
| full 0-39, plan set | 1.2 M | as above | **~4-7.5 h** (plan: 7-14 h) |
| evaluation, 4 labels + forced | 65 k | | **~35-45 min** (plan measured 19-21 min for 2-3 labels) |

Per distilled layer at 1.2 M tokens:

* teacher pass ~35 s;
* mixer cache ~15 s;
* training 3-8 min:
  * 576 optimizer steps of 4,096 tokens each;
  * per step: the per-expert loop (~5,600 kernel launches), rebuilding the 805 M
    expert weights from trits, their scale and latent gradients, and the chunked latent
    Adam, about 0.25-0.6 s per step;
  * reassignment every 16 steps, ~1-2 s each;
* propagation ~35 s;
* NVMe writes of 3 x 18.4 GiB.

The plan's 10-20 minutes assumed x2-4 autograd overhead over the forward count. The
cached mixer half avoids most of it for the default groups. Groups that train the mixer
half (`hc`, `norms`, `deltanet-gates`) bring back the DeltaNet backward and are closer
to the plan's figure.

**Measure before committing to the full run:** the per-layer `seconds` in the pilot's
log (`teacher`, `build`, `train`, `export`, `propagate`, `load`) replace these
estimates.

**VRAM [E, 805 M expert parameters per layer].** Peak ~19 GB with the default groups:

* trits 1.6 GB;
* fp32 latents 3.2 GB, their gradient 3.2 GB, a transient fp32 copy of the gradient
  3.2 GB, and bf16 Adam moments 3.2 GB;
* rebuilt bf16 weights 1.6 GB and their gradient 1.6 GB;
* the layer's other weights ~0.3 GB;
* activations ~1 GB at 4,096 tokens.

`--train scales` (frozen trits) drops the latent terms, to ~6 GB.

**Disk.** Each stream is `tokens x 16 KiB`: 4.5 GiB at 295 k tokens and 18.4 GiB at
1.2 M. At most four are live (teacher in and out, student in, and the mixer cache or
the student out), plus `yts.bin` with `--alpha` and 0.5 GiB of router logits with a
routing loss.

* Quick set: peak ~18 GiB.
* Plan set: peak ~74 GiB (~92 GiB with `--alpha`). With 507 GB free on `/mnt/4tb`
  today, that takes it from 86% to ~88% used.
* The output checkpoint goes to `/mnt/2tb`: ~0.6 GB per distilled layer, ~25 GB for
  40 layers (the `q8mixers` size).
* `/mnt/4tb` is scratch only, and it is failing. Nothing to keep belongs in `$W`.

## Go / no-go (plan §10 step 2)

All comparisons use the step-4 evaluation, with deterministic reference. The
noise-floor KL (~0.039 for the default nondeterministic bf16 rerun) is reported beside
each number. A difference smaller than it is not a result.

1. **Matched baseline.** Read `p2e-q8ms-l11-23` (normal) and `p2e-q8ms-l11-23@forced`.
   The plan predicts ~0.076-0.097 normal and ~0.027 forced. The old 0.1311 / 0.0608
   rows are not this baseline.
2. **(a) GO for S** if `distill-p2-l11-23@forced` is ≥ 30% below
   `p2e-q8ms-l11-23@forced` **and** `distill-p2-l11-23` is ≥ 20% below
   `p2e-q8ms-l11-23`.
3. **NO-GO for S** if the forced KL improves by less than 15% on the matched baseline:
   block-wise training is not moving the weight error. Go straight to the M smoke test,
   or stop.
4. Between 15% and 30% (forced), or forced passing while normal does not: no decision.
   Run the `--route-kl/--route-margin` and `--alpha` ablations before deciding.
5. **(b) Low-rank or third plane for F.** Compare `distill-p2r16-l11-23` (+46 MB per
   layer) with `p3e-q8ms-l11-23` (+177 MB per layer) and with `distill-p2-l11-23`.
   * If the r = 16 pilot reaches the p3 baseline's forced KL, F uses the low-rank
     residual.
   * Otherwise compare per byte: the KL cut over `distill-p2-l11-23`, divided by
     46 MB, against the p3 cut divided by 177 MB.

Per-layer diagnostics in the run log and the output manifest's `distillation.layers`:

* held-out `stream_relative_error` (vs `Y_T`);
* `local_update_relative_error` (vs `f_T(X_S)`, as the evaluator defines it);
* the objective;
* `router_kl` and `router_flip` (top-8 set changes vs the teacher's router);
* for latents, `reassign_changed` (the share of weights whose code changed at each
  reassignment).

A layer whose held-out error rose is reverted and marked `accepted: false`.

## Limits

* **Nothing has run on the GPU.** Throughput, VRAM and the expected KL are estimates,
  and the first pilot is the measurement.
* **The training forward is not the inference forward.** Training sums the expert slots
  in slot order; inference uses `index_add_` (or the executor's kernel). Both are
  correct, but they round differently. The before/after numbers and propagation use the
  standard forward of the written checkpoint, so what is reported is what is
  evaluated.
* **Rounding mismatch.** STE trains against fp32 master scales but assigns codes under
  their f16 rounding. Export rounds the scales to f16 and re-assigns, so the written
  model is the exact nearest-code model.
* **The routing loss is local.** It matches each layer's router to the teacher's
  router at the teacher's input, but block-wise training never sees the end-to-end
  routing response (the plan's caveat for L).
* **`qwen4-error-floor.py` does not read distilled tensors.** Use
  `qwen4-ptq.py evaluate --forced-routing` instead.
