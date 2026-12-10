# Qwen4-35B-A3B: Hadamard rotation of the ternary linears (2026-12-09)

The ternary code fits one scale per 128-column group. Real Qwen4 weights and
activations have outlier channels: a few input columns whose weights or
activation variance are many times the median. Over 4,096 calibration
tokens, the max/median input variance (the diagonal of `S = E[x xᵀ]`) in
layer 0 is 134 for `in_proj_qkv`, 603 for `out_proj` and 4,114 for the
shared expert's `down_proj`. In layer 3 it is 16-64. The routed experts'
`down_proj` input, pooled over routed tokens, is much flatter: 5.2 in
layer 0 and 3.9 in layer 3. These come from `qwen4-rotation-proxy.py capture
--summary` (see Evidence). One outlier sets its
group's scale and the other 127 weights of every row in that group round
badly. QuIP#/QuaRot-style incoherence processing removes this. For
`y = W x`, the checkpoint stores `Q(W R^T)` and the executor feeds it `R x`
with an orthogonal `R`. In exact arithmetic `(W R^T)(R x) = W x`, and `W R^T`
has the outlier's mass spread over the block.

This change adds the whole path:

* rotated fitting in the PTQ pipeline;
* a format extension;
* the host reference and the resident executor;
* a CPU proxy experiment that predicts the gain;
* tests.

The GPU runs are listed at the end. None were run here.

## The rotation

`R = H_block D`:

* `D = diag(±1)` over the input width. Column `i` gets `-1` when the top bit
  of the `i`-th SplitMix64 output of the recorded 64-bit seed is set
  (generator `splitmix64-msb`: `state += 0x9E3779B97F4A7C15`, then the
  standard mix).
* `H_block` is the normalized Sylvester-Walsh-Hadamard transform, entries
  `(-1)^popcount(i & j) / sqrt(block)`. It is applied to each `block`-wide
  slice of the input.

`R x` is exactly the Bonsai/PrismML basis transform: signs, then the
butterfly. That is `SignedBlockHadamard::rotate` on the host and the
`q35_signed_fwht_rows` kernel on the device; the two agree bit for bit. The
stored row `w'` maps back to the input basis as `R^T w' = D (H w')`, which is
`SignedBlockHadamard::unrotate`.

**Sites.** Every ternary linear that reads the same activation shares one
rotation, so the executor rotates that activation once. Each `(layer, site)`
gets its own seed, the first SplitMix64 output of the state
`base_seed ^ (layer << 8) ^ site`:
`splitmix64_mix(((base_seed ^ (layer << 8) ^ site) + 0x9E3779B97F4A7C15) mod 2⁶⁴)`,
with base `0x51A70D1EC0DE0001` and `site` the row index in the table
below. Readers use each tensor's recorded seed, not this rule.

| site | linears | input width (Qwen4) | default block |
|---|---|---|---|
| `mixer_in` | `in_proj_qkv`, `in_proj_z` / `q_proj`, `k_proj`, `v_proj` | 2048 | 128 (`--rotation-mixer-block`) |
| `mixer_out` | `linear_attn.out_proj` / `self_attn.o_proj` | 4096 / 4096 | 128 (`--rotation-mixer-block`) |
| `mlp_in` | shared `gate_proj`, `up_proj`, routed `gate_up_proj` | 2048 | 128 |
| `mlp_down` | shared `down_proj`, routed `down_proj` | 512 | 128 |

**Input widths.** Every ternary linear's input width was checked
(`qwen4_rotation.qwen4_input_widths`, `RotationPlan.audit`, which is written
into the manifest). All Qwen4 widths are powers of two: 2048, 4096 and 512.
For other models the block is the largest power of two that divides the
width and does not exceed the site's block. A width of 1536 therefore gets a
block Hadamard over 512-wide blocks. If that block would be under 16, the
input stays unrotated and the reason is recorded.

**Why the MLP block is at most 128.** The routed experts share the MLP sites
with the shared expert: one rotated activation feeds the whole stacked expert
GEMV. The calibrator keeps only G128 block second moments for the experts. A
per-expert full Gram of `gate_up` would be 256 × 2048² × 8 B = 8.6 GB per
layer. A block that divides 128 maps every G128 group to itself, so the
rotated statistics follow exactly from the blocks (next section).

## Calibration statistics in the rotated basis

The fitter consumes the input second moment `S = E[x xᵀ]` through two things:

* its diagonal, the weights of the diagonal objective;
* its G128 diagonal blocks, for GPTQ.

In the rotated basis the second moment is `R S Rᵀ`.
`qwen4_rotation.rotate_statistics` computes both pieces:

* **From the full Gram**, for any block. The calibrator captures it for the
  ordinary linears (`full=True`) only when a mixer block wider than 128 is
  requested.
* **From the G128 blocks alone**, when the block divides 128. Then
  `(R S Rᵀ)_gg = R_g S_gg R_gᵀ`. This is exact, and it is the only option
  for the routed experts.

The rotated diagonal depends on the off-diagonal terms of `S`. A rotated fit
therefore always captures block statistics, even without GPTQ, and
`qwen4-ptq.py calibrate --rotate` turns them on. The expert shrinkage toward
the pooled routed tokens is linear, so it is applied first and the result is
rotated. GPTQ then runs on the rotated blocks. Each fitted module is
replaced by `Q(W Rᵀ) R`, the quantized weight in the input basis, so
quantized propagation through the layer is unchanged.

The reported `weighted_relative_error` and `block_relative_error` are
computed in the rotated basis. Since `R` is orthogonal, they equal the
input-basis errors under the same `S`.

## Format extension `hadamard-rotation`

The manifest keeps `"format": "tritium.qwen4-ternary-ptq-safetensors-v2"`
and adds:

* `"hadamard-rotation"` in `"extensions"`;
* `"rotation"`: the plan (base seed, seed derivation, sites, blocks, the
  block rule, the per-module width audit and the scheme text);
* a `"rotation"` record on each rotated tensor's entry in `layers`:
  `{"kind": "hadamard", "block": B, "seed": S, "sign_generator": "splitmix64-msb", "width": C}`.

Tensor names, dtypes and bytes are those of the base format. The planes hold
`W Rᵀ`. A reader that ignored the extension would compute a wrong `W x`, so
readers must refuse what they do not know.

* **Rust** (`Qwen4TernaryCheckpoint::open`, `rotation`,
  `input_basis_weights`) refuses every extension other than `q8_0-linears`,
  `expert-extra-planes`, `lowrank-correction` and `hadamard-rotation`.
* **Python** (`qwen4_rotation.read_manifest`, `read_rotations`,
  `dequantized_layer`) is a layer on top of the base reader
  `read_ternary_layer`. On a checkpoint that declares `hadamard-rotation` it
  refuses every extension outside `KNOWN_EXTENSIONS` (`hadamard-rotation`,
  `q8_0-linears`, `expert-extra-planes`, `lowrank-correction`), because their
  composition with the rotation is not defined. A checkpoint with neither the
  extension nor rotation records is the base format, and its other extensions
  stay the base reader's business, as before this change.
* **With the other extensions** a linear's weight in the input basis is
  `W = unrotate(stack planes, then any expert extra planes) + U V`. Expert
  extra planes are planes of their stack's `W R^T`: they take its rotation
  (the resident executor runs them as rows of the same ragged stack, on the
  rotated input), and a rotation record of their own is refused. `U` / `V`
  act on the unrotated input: the executor's correction launches read the
  site's input buffer, not the rotated scratch, and `input_basis_weights` /
  `dequantized_layer` / the oracle undo the rotation before adding `U V`.

Both readers also refuse:

* rotation records when the extension is not declared;
* a rotation record on a Q8_0 linear;
* unknown rotation kinds and sign generators;
* a recorded width other than the tensor's column count.

**Calibrations in progress.** The base writer writes the manifest after the
last layer. `RotatedCheckpointWriter` also writes it when it starts and
after every layer, marked `"in_progress": true` until the final write. A
rotated layer file is therefore never on disk without its records, and
evaluating a calibration that is still running (`evaluate --ternary-layers`)
folds the rotations or refuses; it never reads `W Rᵀ` as `W`. The Python
reader refuses a layer file that a rotated manifest does not list yet. A
directory with layer files and no manifest is an unrotated run in progress
and reads as the base format. `calibrate` without `--rotate` first removes a
previous run's manifest from its output directory.

**Python readers.** Every Python reader of ternary layers goes through
`dequantized_layer`, which folds each rotation on the GPU in row chunks:
`qwen4-ptq.py evaluate`, `qwen4-task-bench.py mmlu` and
`qwen4-expert-usage.py`. `oracle` records its dequantization checksums from
the stored planes, which is what the Rust reader's `linear()` returns, and
folds the rotations (`read_rotations`) before the forward.

**With `q8_0-linears`.** `scripts/qwen4-q8-mixers.py` reads the manifest
with `read_manifest` and builds the Q8_0 weights from the bf16 source. It
rewrites each converted linear's manifest entry, which drops the rotation
record; the old record is kept as `replaced_rotation`. Its
`replaced_relative_error` is measured after folding the replaced planes back
to `W`. It also takes the converted linears out of the manifest's rotation
plan: out of `sites`, and marked unrotated in the width audit. Q8_0 linears
therefore stay in the input basis, and the executor feeds them the unrotated
activation.

## Executor

`CudaBackend::build_qwen4_resident_rotated(spec, rotations)` takes one
`Qwen4ResidentLayerRotation { mixer_in, mixer_out, experts_in, experts_down }`
per layer. `build_qwen4_resident(spec)` is the same call with none.
`Qwen4TernaryResident::load` collects the rotations from the checkpoint and
requires each site's ternary linears to share one rotation.

For each rotated site, one `q35_signed_fwht_rows` launch writes `R x` into a
scratch buffer just before the site's ternary GEMVs:

* `mixer_in` and `mlp_in` read the scratch copy of `mixed`;
* `mixer_out` reads the scratch copy of `gated` / `attended`;
* `mlp_down` reads the scratch copy of all `top_k + 1` expert activation rows.

Everything else keeps reading the unrotated buffer: the DeltaNet `b|a` GEMV
and core kernel, the router, the shared-expert gate, and any Q8_0 linear.
The fused row-stream GEMV splits a site's members, so ternary members get
`R x` and Q8_0 members get `x`. With no rotation the plan is the same
sequence of launches as before.

**Decode and prefill.** The batched prefill uses the same kernel over `m`
rows (`m × (top_k + 1)` for `mlp_down`) in one launch. Each row's arithmetic
is the decode launch's, so batched prefill stays bit-identical to
token-by-token decode. The GPU tests gate this.

**Not fused yet.** The rotation is a separate launch. Fusing it into its
producer is possible but not cheap:

* `q4r_hc_up` computes `mixed` one output element per warp, so it does not
  hold a whole 128-block;
* the SwiGLU kernel is elementwise.

A fused SwiGLU+FWHT kernel for `mlp_down` is the cheapest next step. QuaRot
instead folds `R` into the producer's weights, here the bf16 `input_mix_weight_up`.
That would also rotate the router's and DeltaNet `b|a`'s inputs, so their bf16
weights would have to be rotated and re-rounded. This trades exactness against
the current reference for a free transform.

## Costs

Per decode token, with all four sites rotated in all 40 layers:

* **Launches:** +4 per layer, +160 in total. Each is a tiny kernel inside
  the CUDA graph, at an estimated 2-4 µs, mostly launch latency. The estimate
  is 0.3-0.6 ms per token, to be measured (GPU follow-up 3).
* **Arithmetic:** `n log2(block)` add/subtract pairs per row. That is
  2048 × 11 for a full-width `mixer_in` against the 8192 × 2048 `in_proj_qkv`
  GEMV, about 0.1% of the weight traffic. With 128-wide blocks it is
  2048 × 7.
* **Memory:** f32 signs over each site's width, 34 KiB per layer (1.3 MiB in
  total). Scratch is 42 KiB for decode and 11 MiB for a 256-token prefill
  chunk.
* **Calibration:** the rotation transforms of `S` and `W` are small next to
  the fit. The default 128-wide blocks need only the G128 blocks that GPTQ
  already captures. Wider mixer blocks capture full Grams: 32-128 MiB per
  mixer site per layer.
* **Checkpoint:** no change in size.

## CPU proxy experiment

`scripts/qwen4-rotation-proxy.py` runs on CPU only (`CUDA_VISIBLE_DEVICES=""`).

**What it fits.** The production fitter, `fit_planes_diagonal`, plus
`gptq_refine_planes` when the metric has off-diagonal structure, at 1, 2 and
3 planes. Each matrix is fitted three ways:

* `none`, the current recipe;
* `h128`, with `R = H_128 D`;
* `full`, with `R = H_C D` over the whole width `C`.

**What it reports**, in the input basis:

* `rel_fro = ‖W − Ŵ‖_F / ‖W‖_F`;
* the output-weighted proxy `out_rel = sqrt(tr(E S Eᵀ) / tr(W S Wᵀ))`, with
  `E = W − Ŵ`. With `S = I` it equals `rel_fro`.

**Inputs:**

* **Synthetic** 128 × 2048 weights in four families:
  * Gaussian;
  * 1% outlier columns at 10×;
  * Student-t with 3 degrees of freedom;
  * 0.2% sparse spikes at 25×.

  Each family is fitted under `S = I` and under a synthetic activation `S`.
  That `S` has lognormal channel scales, 0.5% massive channels at 100×
  variance and a rank-16 correlated part.
* **Real tensors** read on CPU from `/mnt/2tb/models/qwen4-35b-a3b`:
  * mixer projections;
  * the shared expert;
  * routed experts 0, 101 and 202, or 0 and 101 for the captured runs.

  A random sample of rows is fitted (128 rows, 48 for the captured runs) to
  bound the time. The sample is the same for all variants, so the ratios are
  paired.

**Second moments.** No saved Qwen4 calibration statistics exist on disk. The
GPU calibrator keeps them only in memory. The experiment therefore uses:

* **Identity `S`** for the deep layers 21 and 39, and also for layer 0.
* **Captured `S`** for layers 0 and 3, from a bf16 CPU forward of 4 × 1024
  calibration tokens (`proxy.py capture`).
  * Linears get their full input Gram.
  * Routed experts get their G128 blocks, shrunk toward the pooled routed
    tokens with 128 pseudo-tokens as in the pipeline. Their `S` is
    block-diagonal, so `full` for an expert is scored against that
    approximation.

### Results

Lower is better. A ratio is the geometric mean over a family's matrices of
`out_rel(rotated) / out_rel(none)`, at equal planes.

**Captured `S`, layers 0 and 3** (48 sampled rows per matrix; GPTQ on the
G128 blocks of the rotated `S`, as `calibrate --gptq --rotate` does):

| family | S | P | n | geomean out_rel ratio h128/none | full/none |
|---|---|---|---|---|---|
| mixer | captured | 1 | 6 | 0.702 | 0.787 |
| mixer | captured | 2 | 6 | 0.688 | 0.780 |
| mixer | captured | 3 | 6 | 0.676 | 0.773 |
| routed experts | captured | 1 | 8 | 0.937 | 1.102 |
| routed experts | captured | 2 | 8 | 0.911 | 1.081 |
| routed experts | captured | 3 | 8 | 0.890 | 1.048 |
| shared expert | captured | 1 | 6 | 0.690 | 0.742 |
| shared expert | captured | 2 | 6 | 0.637 | 0.688 |
| shared expert | captured | 3 | 6 | 0.585 | 0.644 |

The unweighted error tells a different story for `full`:

| family | P | rel_fro ratio h128/none | full/none | out_rel ratio h128/none | full/none |
|---|---|---|---|---|---|
| mixer | 2 | 0.725 | 0.688 | 0.688 | 0.780 |
| shared expert | 2 | 0.712 | 0.716 | 0.637 | 0.688 |
| routed experts | 2 | 0.915 | 0.868 | 0.911 | 1.081 |

**Identity `S`, layers 0, 21 and 39** (128 sampled rows, routed experts 0,
101 and 202; with `S = I` GPTQ has nothing to add and is off, and
`out_rel = rel_fro`):

| family | S | P | n | geomean out_rel ratio h128/none | full/none |
|---|---|---|---|---|---|
| mixer | identity | 1 | 9 | 0.856 | 0.863 |
| mixer | identity | 2 | 9 | 0.792 | 0.800 |
| mixer | identity | 3 | 9 | 0.788 | 0.799 |
| routed experts | identity | 1 | 18 | 0.956 | 0.958 |
| routed experts | identity | 2 | 18 | 0.931 | 0.934 |
| routed experts | identity | 3 | 18 | 0.918 | 0.923 |
| shared expert | identity | 1 | 9 | 0.837 | 0.850 |
| shared expert | identity | 2 | 9 | 0.772 | 0.785 |
| shared expert | identity | 3 | 9 | 0.767 | 0.785 |

**Synthetic** (128 × 2048):

| family | S | P | n | geomean out_rel ratio h128/none | full/none |
|---|---|---|---|---|---|
| synthetic | identity | 1 | 4 | 0.763 | 0.816 |
| synthetic | identity | 2 | 4 | 0.749 | 0.803 |
| synthetic | identity | 3 | 4 | 0.714 | 0.765 |
| synthetic | synthetic | 1 | 4 | 0.662 | 0.913 |
| synthetic | synthetic | 2 | 4 | 0.549 | 0.841 |
| synthetic | synthetic | 3 | 4 | 0.429 | 0.663 |

**Reading the numbers.**

* Rotation helps every real family at every plane count. Under captured
  statistics, 128-wide rotation lowers the output-weighted error by about
  30% on the mixer projections (ratio 0.70 / 0.69 / 0.68 at 1 / 2 / 3
  planes) and by 31-42% on the shared expert. It lowers it by only 6-11% on
  the routed experts. The identity runs give the same ordering across layers
  0, 21 and 39: mixers 0.79, shared expert 0.77, routed experts 0.93 at
  P = 2. The gain grows with the plane count, so rotation and extra planes
  stack.
* In log terms (`ln(h128/none at P = 2) / ln(none P3/P2)`), rotation at
  P = 2 is worth about 0.38 of an extra plane on the mixers and half a plane
  on the shared expert. The unrotated P3/P2 ratios are 0.370 and 0.404. On
  the routed experts (P3/P2 0.376) it is worth under a tenth of a plane
  (0.095). It costs no checkpoint bytes.
* **128-wide beats full-width.** A full-width rotation spreads outliers more
  (lower `rel_fro` on the mixers and routed experts), but its output error is
  higher: 0.78 vs 0.69 on the mixers. On the routed experts it is worse than
  no rotation (1.05-1.10). The fitter weights the diagonal of `R S Rᵀ` and
  GPTQ compensates within G128 blocks. A full-width `R` moves most of `S`'s
  structure (the massive activation channels and their correlations) out of
  the G128 diagonal blocks, so neither part sees it. A 128-wide `R` maps each
  group to itself, so the block statistics stay complete. The synthetic runs
  show the same thing: under the synthetic `S`, h128 gives 0.55 at P = 2 and
  full 0.84.
* Gaussian weights under `S = I` gain nothing (ratio 1.00), as expected,
  since they are already incoherent. The gain on real weights is the effect
  of their outlier structure.
* **Default.** `RotationPlan()` and `calibrate --rotate` therefore use
  128-wide blocks at all four sites. That needs only the G128 blocks the
  GPTQ capture already records (no full Gram), and the MLP sites could not
  go wider anyway.

**Prediction.** At P = 2 with GPTQ, expect the weighted error of each layer's
mixer projections and shared expert to fall by roughly 30-36%, and of its
routed experts by roughly 9%. The routed experts hold about 96% of the
ternary weights, but each token reads only 8 of 256 experts, and the
attention and DeltaNet projections see every token. How these per-matrix
gains turn into perplexity and KL is what the GPU pilot below measures. The
proxy fits matrices independently: it has no error propagation between
layers, and its `S` comes from 4,096 tokens (identity in the deep layers).

**Caveats.**

* Rows are sampled: 48 of each matrix for the captured runs and 128 for the
  others. The sample is shared across variants, so the ratios are paired.
* Layer 3's `S` comes from an unquantized bf16 forward through layers 0-2.
* The routed experts' `S` is block-diagonal: shrunk G128 blocks, which is
  what the pipeline keeps.

**Run time.** All runs were CPU only, 8 threads:

* captured: 9 min to capture each layer, then 5.5 min to fit;
* identity: 29 min;
* synthetic: 44 min.

Reproduce with:

```text
CUDA_VISIBLE_DEVICES= python scripts/qwen4-rotation-proxy.py synthetic --out synthetic.json --threads 8
CUDA_VISIBLE_DEVICES= python scripts/qwen4-rotation-proxy.py real --model /mnt/2tb/models/qwen4-35b-a3b \
    --layers 0 21 39 --experts 0 101 202 --rows 128 --threads 8 --out real-identity.json
CUDA_VISIBLE_DEVICES= python scripts/qwen4-rotation-proxy.py capture --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens calibration.pt --layer 0 --sequences 4 --length 1024 --out stats-layer0.pt \
    --summary input-variance-layer0.json --threads 8
CUDA_VISIBLE_DEVICES= python scripts/qwen4-rotation-proxy.py capture --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens calibration.pt --ngram-rows ngram-rows.pt --layer 3 --sequences 4 --length 1024 \
    --out stats-layer3.pt --summary input-variance-layer3.json --threads 8
CUDA_VISIBLE_DEVICES= python scripts/qwen4-rotation-proxy.py real --model /mnt/2tb/models/qwen4-35b-a3b \
    --layers 0 3 --experts 0 101 --rows 48 --stats stats-layer0.pt stats-layer3.pt --threads 8 \
    --out real-captured.json
python scripts/qwen4-rotation-proxy.py table synthetic.json real-identity.json real-captured.json
```

**Evidence.** `/mnt/4tb/artifacts/Tritium/keep/qwen4-rotation/` holds
`synthetic.json`, `real-identity-deep.json` (layers 0, 21 and 39),
`real-captured.json`, their Markdown tables, and
`input-variance-layer0.json` / `input-variance-layer3.json` (the max/median
input variance per site quoted at the top). The captured `stats-layer*.pt`
files were deleted. The two `capture` commands above regenerate them and
the summaries; the kept summaries were made that way on 2026-12-09 with
`--experts 0`, which does not affect them.

<details><summary>Per-matrix results, captured S (all planes)</summary>

| matrix | S | P | rel_fro none | h128 | full | out_rel none | h128 | full | best gain (out) |
|---|---|---|---|---|---|---|---|---|---|
| layer0/expert0.down | captured | 1 | 0.4716 | 0.4629 | 0.4500 | 0.3939 | 0.3661 | 0.4006 | +7.1% |
| layer0/expert0.down | captured | 2 | 0.1821 | 0.1733 | 0.1678 | 0.1463 | 0.1348 | 0.1492 | +7.9% |
| layer0/expert0.down | captured | 3 | 0.0725 | 0.0634 | 0.0616 | 0.0565 | 0.0491 | 0.0545 | +13.2% |
| layer0/expert0.gate_up | captured | 1 | 0.5611 | 0.5025 | 0.4669 | 0.2758 | 0.2504 | 0.3333 | +9.2% |
| layer0/expert0.gate_up | captured | 2 | 0.2184 | 0.1912 | 0.1760 | 0.1019 | 0.0907 | 0.1241 | +11.0% |
| layer0/expert0.gate_up | captured | 3 | 0.0822 | 0.0709 | 0.0648 | 0.0382 | 0.0337 | 0.0451 | +11.7% |
| layer0/expert101.down | captured | 1 | 0.4709 | 0.4562 | 0.4417 | 0.4278 | 0.3956 | 0.4190 | +7.5% |
| layer0/expert101.down | captured | 2 | 0.1814 | 0.1703 | 0.1666 | 0.1612 | 0.1456 | 0.1562 | +9.7% |
| layer0/expert101.down | captured | 3 | 0.0684 | 0.0631 | 0.0606 | 0.0592 | 0.0535 | 0.0571 | +9.6% |
| layer0/expert101.gate_up | captured | 1 | 0.5533 | 0.4999 | 0.4652 | 0.3023 | 0.2753 | 0.3680 | +8.9% |
| layer0/expert101.gate_up | captured | 2 | 0.2275 | 0.1896 | 0.1743 | 0.1171 | 0.0997 | 0.1353 | +14.9% |
| layer0/expert101.gate_up | captured | 3 | 0.0920 | 0.0708 | 0.0643 | 0.0471 | 0.0371 | 0.0495 | +21.4% |
| layer0/linear_attn.in_proj_qkv | captured | 1 | 0.6570 | 0.4967 | 0.4760 | 0.1831 | 0.1185 | 0.1336 | +35.3% |
| layer0/linear_attn.in_proj_qkv | captured | 2 | 0.2530 | 0.1846 | 0.1779 | 0.0602 | 0.0400 | 0.0452 | +33.5% |
| layer0/linear_attn.in_proj_qkv | captured | 3 | 0.0916 | 0.0672 | 0.0649 | 0.0203 | 0.0144 | 0.0164 | +29.0% |
| layer0/linear_attn.in_proj_z | captured | 1 | 0.6787 | 0.4982 | 0.4782 | 0.1371 | 0.0833 | 0.0928 | +39.2% |
| layer0/linear_attn.in_proj_z | captured | 2 | 0.2498 | 0.1872 | 0.1778 | 0.0417 | 0.0284 | 0.0319 | +31.9% |
| layer0/linear_attn.in_proj_z | captured | 3 | 0.0872 | 0.0692 | 0.0648 | 0.0140 | 0.0104 | 0.0114 | +25.1% |
| layer0/linear_attn.out_proj | captured | 1 | 0.6874 | 0.5309 | 0.4789 | 0.2552 | 0.1646 | 0.1980 | +35.5% |
| layer0/linear_attn.out_proj | captured | 2 | 0.3127 | 0.2053 | 0.1828 | 0.0917 | 0.0563 | 0.0684 | +38.6% |
| layer0/linear_attn.out_proj | captured | 3 | 0.1508 | 0.0758 | 0.0692 | 0.0398 | 0.0204 | 0.0260 | +48.8% |
| layer0/mlp.shared_expert.down_proj | captured | 1 | 0.6118 | 0.5120 | 0.5104 | 0.0801 | 0.0411 | 0.0497 | +48.7% |
| layer0/mlp.shared_expert.down_proj | captured | 2 | 0.3189 | 0.2022 | 0.2030 | 0.0377 | 0.0144 | 0.0179 | +61.7% |
| layer0/mlp.shared_expert.down_proj | captured | 3 | 0.2051 | 0.0798 | 0.0855 | 0.0224 | 0.0057 | 0.0077 | +74.3% |
| layer0/mlp.shared_expert.gate_proj | captured | 1 | 0.5939 | 0.4749 | 0.4705 | 0.1218 | 0.0876 | 0.0936 | +28.1% |
| layer0/mlp.shared_expert.gate_proj | captured | 2 | 0.2435 | 0.1786 | 0.1771 | 0.0453 | 0.0317 | 0.0334 | +30.1% |
| layer0/mlp.shared_expert.gate_proj | captured | 3 | 0.0912 | 0.0666 | 0.0660 | 0.0164 | 0.0117 | 0.0125 | +28.5% |
| layer0/mlp.shared_expert.up_proj | captured | 1 | 0.6659 | 0.4664 | 0.4713 | 0.1107 | 0.0662 | 0.0720 | +40.2% |
| layer0/mlp.shared_expert.up_proj | captured | 2 | 0.2667 | 0.1754 | 0.1787 | 0.0384 | 0.0238 | 0.0262 | +38.0% |
| layer0/mlp.shared_expert.up_proj | captured | 3 | 0.1030 | 0.0642 | 0.0666 | 0.0144 | 0.0086 | 0.0097 | +40.1% |
| layer3/expert0.down | captured | 1 | 0.4787 | 0.4685 | 0.4551 | 0.3671 | 0.3526 | 0.3906 | +4.0% |
| layer3/expert0.down | captured | 2 | 0.1840 | 0.1766 | 0.1679 | 0.1369 | 0.1295 | 0.1421 | +5.4% |
| layer3/expert0.down | captured | 3 | 0.0697 | 0.0648 | 0.0615 | 0.0513 | 0.0477 | 0.0517 | +7.0% |
| layer3/expert0.gate_up | captured | 1 | 0.5141 | 0.4884 | 0.4576 | 0.3017 | 0.2905 | 0.3692 | +3.7% |
| layer3/expert0.gate_up | captured | 2 | 0.1986 | 0.1850 | 0.1715 | 0.1126 | 0.1065 | 0.1355 | +5.4% |
| layer3/expert0.gate_up | captured | 3 | 0.0742 | 0.0686 | 0.0629 | 0.0419 | 0.0394 | 0.0496 | +6.0% |
| layer3/expert101.down | captured | 1 | 0.4628 | 0.4512 | 0.4423 | 0.4129 | 0.3955 | 0.4163 | +4.2% |
| layer3/expert101.down | captured | 2 | 0.1809 | 0.1679 | 0.1650 | 0.1581 | 0.1458 | 0.1536 | +7.8% |
| layer3/expert101.down | captured | 3 | 0.0647 | 0.0601 | 0.0603 | 0.0564 | 0.0521 | 0.0560 | +7.6% |
| layer3/expert101.gate_up | captured | 1 | 0.5072 | 0.4758 | 0.4533 | 0.3387 | 0.3189 | 0.3835 | +5.8% |
| layer3/expert101.gate_up | captured | 2 | 0.1977 | 0.1791 | 0.1699 | 0.1285 | 0.1174 | 0.1416 | +8.7% |
| layer3/expert101.gate_up | captured | 3 | 0.0741 | 0.0661 | 0.0621 | 0.0481 | 0.0432 | 0.0515 | +10.2% |
| layer3/mlp.shared_expert.down_proj | captured | 1 | 0.5195 | 0.4757 | 0.4614 | 0.3437 | 0.2947 | 0.3095 | +14.3% |
| layer3/mlp.shared_expert.down_proj | captured | 2 | 0.2111 | 0.1777 | 0.1760 | 0.1357 | 0.1078 | 0.1136 | +20.5% |
| layer3/mlp.shared_expert.down_proj | captured | 3 | 0.0830 | 0.0653 | 0.0637 | 0.0522 | 0.0391 | 0.0410 | +25.0% |
| layer3/mlp.shared_expert.gate_proj | captured | 1 | 0.5945 | 0.4553 | 0.4620 | 0.2901 | 0.2144 | 0.2208 | +26.1% |
| layer3/mlp.shared_expert.gate_proj | captured | 2 | 0.2480 | 0.1703 | 0.1738 | 0.1127 | 0.0769 | 0.0796 | +31.8% |
| layer3/mlp.shared_expert.gate_proj | captured | 3 | 0.0917 | 0.0628 | 0.0646 | 0.0411 | 0.0281 | 0.0295 | +31.5% |
| layer3/mlp.shared_expert.up_proj | captured | 1 | 0.5748 | 0.4585 | 0.4605 | 0.3890 | 0.2997 | 0.3064 | +23.0% |
| layer3/mlp.shared_expert.up_proj | captured | 2 | 0.2328 | 0.1722 | 0.1730 | 0.1466 | 0.1086 | 0.1103 | +25.9% |
| layer3/mlp.shared_expert.up_proj | captured | 3 | 0.0902 | 0.0640 | 0.0638 | 0.0566 | 0.0402 | 0.0406 | +28.9% |
| layer3/self_attn.k_proj | captured | 1 | 0.6015 | 0.4667 | 0.4665 | 0.3348 | 0.2319 | 0.2492 | +30.7% |
| layer3/self_attn.k_proj | captured | 2 | 0.2530 | 0.1745 | 0.1743 | 0.1253 | 0.0801 | 0.0869 | +36.1% |
| layer3/self_attn.k_proj | captured | 3 | 0.0928 | 0.0638 | 0.0641 | 0.0446 | 0.0290 | 0.0312 | +34.9% |
| layer3/self_attn.o_proj | captured | 1 | 0.6781 | 0.5308 | 0.4928 | 0.2724 | 0.2263 | 0.2639 | +16.9% |
| layer3/self_attn.o_proj | captured | 2 | 0.2865 | 0.2052 | 0.1880 | 0.1054 | 0.0798 | 0.0970 | +24.3% |
| layer3/self_attn.o_proj | captured | 3 | 0.1227 | 0.0765 | 0.0709 | 0.0432 | 0.0300 | 0.0366 | +30.6% |
| layer3/self_attn.q_proj | captured | 1 | 0.5474 | 0.4779 | 0.4676 | 0.1373 | 0.1122 | 0.1182 | +18.3% |
| layer3/self_attn.q_proj | captured | 2 | 0.2188 | 0.1795 | 0.1750 | 0.0492 | 0.0386 | 0.0406 | +21.6% |
| layer3/self_attn.q_proj | captured | 3 | 0.0820 | 0.0649 | 0.0641 | 0.0178 | 0.0138 | 0.0148 | +22.5% |

</details>

<details><summary>Per-matrix results, identity S (P = 2)</summary>

| matrix (P = 2, S = I) | none | h128 | full | best gain |
|---|---|---|---|---|
| layer0/expert0.down | 0.1655 | 0.1605 | 0.1603 | +3.1% |
| layer0/expert0.gate_up | 0.1729 | 0.1605 | 0.1611 | +7.1% |
| layer0/expert101.down | 0.1715 | 0.1605 | 0.1622 | +6.5% |
| layer0/expert101.gate_up | 0.1765 | 0.1607 | 0.1609 | +9.0% |
| layer0/expert202.down | 0.1699 | 0.1602 | 0.1608 | +5.7% |
| layer0/expert202.gate_up | 0.1845 | 0.1609 | 0.1613 | +12.8% |
| layer0/linear_attn.in_proj_qkv | 0.2005 | 0.1594 | 0.1609 | +20.5% |
| layer0/linear_attn.in_proj_z | 0.1969 | 0.1604 | 0.1607 | +18.5% |
| layer0/linear_attn.out_proj | 0.2016 | 0.1588 | 0.1605 | +21.2% |
| layer0/mlp.shared_expert.down_proj | 0.2035 | 0.1588 | 0.1606 | +22.0% |
| layer0/mlp.shared_expert.gate_proj | 0.1923 | 0.1546 | 0.1598 | +19.6% |
| layer0/mlp.shared_expert.up_proj | 0.2089 | 0.1523 | 0.1599 | +27.1% |
| layer21/expert0.down | 0.1674 | 0.1605 | 0.1617 | +4.1% |
| layer21/expert0.gate_up | 0.1692 | 0.1607 | 0.1609 | +5.0% |
| layer21/expert101.down | 0.1638 | 0.1616 | 0.1605 | +2.0% |
| layer21/expert101.gate_up | 0.1636 | 0.1609 | 0.1610 | +1.6% |
| layer21/expert202.down | 0.1654 | 0.1610 | 0.1609 | +2.7% |
| layer21/expert202.gate_up | 0.1748 | 0.1614 | 0.1609 | +8.0% |
| layer21/linear_attn.in_proj_qkv | 0.2048 | 0.1588 | 0.1607 | +22.5% |
| layer21/linear_attn.in_proj_z | 0.1882 | 0.1608 | 0.1613 | +14.6% |
| layer21/linear_attn.out_proj | 0.1744 | 0.1606 | 0.1608 | +7.9% |
| layer21/mlp.shared_expert.down_proj | 0.1784 | 0.1608 | 0.1610 | +9.9% |
| layer21/mlp.shared_expert.gate_proj | 0.1995 | 0.1608 | 0.1611 | +19.4% |
| layer21/mlp.shared_expert.up_proj | 0.2049 | 0.1603 | 0.1606 | +21.8% |
| layer39/expert0.down | 0.1625 | 0.1613 | 0.1621 | +0.7% |
| layer39/expert0.gate_up | 0.1685 | 0.1605 | 0.1609 | +4.7% |
| layer39/expert101.down | 0.1788 | 0.1609 | 0.1624 | +10.0% |
| layer39/expert101.gate_up | 0.1954 | 0.1589 | 0.1605 | +18.7% |
| layer39/expert202.down | 0.1771 | 0.1600 | 0.1614 | +9.6% |
| layer39/expert202.gate_up | 0.1837 | 0.1607 | 0.1615 | +12.5% |
| layer39/mlp.shared_expert.down_proj | 0.2194 | 0.1585 | 0.1610 | +27.8% |
| layer39/mlp.shared_expert.gate_proj | 0.2149 | 0.1575 | 0.1602 | +26.7% |
| layer39/mlp.shared_expert.up_proj | 0.2223 | 0.1578 | 0.1603 | +29.0% |
| layer39/self_attn.k_proj | 0.2485 | 0.1555 | 0.1604 | +37.4% |
| layer39/self_attn.o_proj | 0.1907 | 0.1604 | 0.1613 | +15.9% |
| layer39/self_attn.q_proj | 0.2119 | 0.1594 | 0.1608 | +24.8% |

</details>

<details><summary>Per-matrix results, synthetic</summary>

| matrix | S | P | rel_fro none | h128 | full | out_rel none | h128 | full | best gain (out) |
|---|---|---|---|---|---|---|---|---|---|
| synthetic/gaussian | identity | 1 | 0.4323 | 0.4333 | 0.4319 | 0.4323 | 0.4333 | 0.4319 | +0.1% |
| synthetic/gaussian | identity | 2 | 0.1611 | 0.1614 | 0.1608 | 0.1611 | 0.1614 | 0.1608 | +0.2% |
| synthetic/gaussian | identity | 3 | 0.0588 | 0.0592 | 0.0589 | 0.0588 | 0.0592 | 0.0589 | -0.1% |
| synthetic/gaussian | synthetic | 1 | 0.6536 | 0.5719 | 0.5215 | 0.2078 | 0.1748 | 0.2307 | +15.9% |
| synthetic/gaussian | synthetic | 2 | 0.2533 | 0.2218 | 0.1974 | 0.0694 | 0.0572 | 0.0819 | +17.6% |
| synthetic/gaussian | synthetic | 3 | 0.1069 | 0.0818 | 0.0729 | 0.0262 | 0.0210 | 0.0302 | +19.7% |
| synthetic/heavy_tail | identity | 1 | 0.5853 | 0.4171 | 0.4290 | 0.5853 | 0.4171 | 0.4290 | +28.7% |
| synthetic/heavy_tail | identity | 2 | 0.2464 | 0.1545 | 0.1596 | 0.2464 | 0.1545 | 0.1596 | +37.3% |
| synthetic/heavy_tail | identity | 3 | 0.0867 | 0.0560 | 0.0582 | 0.0867 | 0.0560 | 0.0582 | +35.5% |
| synthetic/heavy_tail | synthetic | 1 | 0.9252 | 0.5516 | 0.5181 | 0.2699 | 0.1733 | 0.2337 | +35.8% |
| synthetic/heavy_tail | synthetic | 2 | 0.4615 | 0.2127 | 0.1958 | 0.1133 | 0.0553 | 0.0823 | +51.2% |
| synthetic/heavy_tail | synthetic | 3 | 0.2707 | 0.0773 | 0.0719 | 0.0525 | 0.0198 | 0.0302 | +62.2% |
| synthetic/outlier_columns | identity | 1 | 0.6278 | 0.3988 | 0.4292 | 0.6278 | 0.3988 | 0.4292 | +36.5% |
| synthetic/outlier_columns | identity | 2 | 0.2351 | 0.1470 | 0.1596 | 0.2351 | 0.1470 | 0.1596 | +37.5% |
| synthetic/outlier_columns | identity | 3 | 0.0922 | 0.0529 | 0.0582 | 0.0922 | 0.0529 | 0.0582 | +42.6% |
| synthetic/outlier_columns | synthetic | 1 | 0.9720 | 0.5269 | 0.5176 | 0.3035 | 0.1821 | 0.2517 | +40.0% |
| synthetic/outlier_columns | synthetic | 2 | 0.4924 | 0.2021 | 0.1959 | 0.1225 | 0.0577 | 0.0890 | +52.9% |
| synthetic/outlier_columns | synthetic | 3 | 0.3527 | 0.0732 | 0.0719 | 0.0649 | 0.0206 | 0.0326 | +68.3% |
| synthetic/sparse_spikes | identity | 1 | 0.4701 | 0.3504 | 0.4166 | 0.4701 | 0.3504 | 0.4166 | +25.5% |
| synthetic/sparse_spikes | identity | 2 | 0.1628 | 0.1305 | 0.1540 | 0.1628 | 0.1305 | 0.1540 | +19.8% |
| synthetic/sparse_spikes | identity | 3 | 0.0683 | 0.0477 | 0.0553 | 0.0683 | 0.0477 | 0.0553 | +30.1% |
| synthetic/sparse_spikes | synthetic | 1 | 0.8716 | 0.4671 | 0.5039 | 0.2573 | 0.1525 | 0.2245 | +40.7% |
| synthetic/sparse_spikes | synthetic | 2 | 0.4470 | 0.1790 | 0.1888 | 0.0979 | 0.0469 | 0.0787 | +52.1% |
| synthetic/sparse_spikes | synthetic | 3 | 0.2970 | 0.0660 | 0.0680 | 0.0483 | 0.0170 | 0.0281 | +64.8% |

</details>

## Tests

CPU, passing:

* `crates/tritium-py/tests/test_qwen4_rotation.py`, 25 tests (run with
  `pytest --noconftest`; the source-tree conftest needs the compiled
  extension):
  * the SplitMix64 sign stream, pinned and shared with Rust;
  * `R` is the signed block Sylvester matrix, orthogonal, and its round trip
    is exact;
  * `(W Rᵀ)(R x) = W x` in f64;
  * the rotated statistics equal the statistics of rotated activations (from
    the full Gram, and from G128 blocks when group-local);
  * the plan, block rule and width audit;
  * records round-trip, and unknown kinds and generators are refused;
  * rotated fit → writer → reader round trip on a tiny layer;
  * rotation lowers the fit error of an outlier layer;
  * plain checkpoints read as before, and unknown extensions are refused;
  * `mlp_in` or `mlp_down` alone rotates one expert projection and fits the
    other exactly as `fit_layer` does;
  * rotation records without the declared extension are refused;
  * a rotated calibration in progress is folded or refused, never misread;
  * unrotated layers read as before without a manifest or with other
    extensions, and an extension that does not compose with rotation is
    refused on a rotated checkpoint;
  * the recorded seed derivation matches `derive_seed`;
  * `qwen4-q8-mixers.py` on a rotated checkpoint measures the replaced
    error in the input basis and updates the rotation plan.
* `scripts/tests/test_qwen4_rotation_readers.py`, 2 tests on a tiny random
  Qwen4: `qwen4-task-bench.py mmlu` and `qwen4-expert-usage.py collect` fold
  a rotated layer and reproduce the bf16 reference exactly (KL 0, identical
  routing), while the same planes read as `W` do not.
* `tritium-nn` `model::qwen4_rotation::tests`:
  * signs equal the Python writer's;
  * orthogonality, and host transform against the explicit matrix;
  * the f64 exactness of `(W Rᵀ)(R x)`;
  * the record round trip and refusals;
  * manifest parsing;
  * a rotated checkpoint opens, folds through `input_basis_weights` and the
    online transform reproduces `W x`;
  * undeclared records and unknown extensions or kinds are refused.
* `tritium-cuda` `qwen4_rotation::tests`: rotation geometry checks, and the
  scale equals the host normalization.

GPU, compiled with `--no-run` and not run, in
`tritium-nn/tests/qwen4_resident.rs`. The synthetic checkpoint gets rotation
records on every ternary site, with blocks varying per layer (64, 128, 256,
512, full), except that layer 1 leaves `mlp_down` and layer 2 leaves
`mlp_in` unrotated (one-site plans). The host reference runs the folded `W`.

* `rotated_resident_matches_the_host_reference_per_layer_and_per_token`
* `rotated_q8_mixers_resident_matches_the_host_reference_per_layer_and_per_token`
  (routed experts rotated, Q8_0 mixers and shared expert unrotated)
* `rotated_batched_prefill_is_bit_identical_to_token_by_token`
* `rotated_q8_mixers_batched_prefill_is_bit_identical_to_token_by_token`

## Merging with the sibling branches

Resolved in the merge train (QSA, expert extra planes, scale tuning / low-rank):

* **One resident builder.** `build_qwen4_resident_with(spec, &Qwen4ResidentOptions
  { qsa, rotations })` takes both the QSA option and the per-layer rotations;
  `build_qwen4_resident`, `build_qwen4_resident_qsa` and
  `build_qwen4_resident_rotated` are thin wrappers. The loader passes both.
* **Low-rank corrections** act on the unrotated input (above); `U V` is fitted
  to the residual of `W`, not of `W R^T`. Readers: Rust allow-list,
  `KNOWN_EXTENSIONS`, `dequantized_layer` (unrotate, then add `U V`), the
  oracle (checksums of the stored planes, unrotate, then fold `U V`).
* **Expert extra planes** take their stack's rotation (above).
* **`calibrate`** refuses `--rotate` with any correction (`--scale-tune`,
  `--lowrank-rank`, `--lowrank-expert-rank`: the correction stage fits against
  the unrotated weights and would drop a tuned fit's rotation record;
  `correct_stage` refuses rotated fits too) and with `--extra-plane-experts`
  (the joint `P + X` fit has no rotated form yet). The format and every reader
  support those combinations; only the writer does not produce them yet.
* Tests: `test_rotated_checkpoints_compose_with_extra_planes_and_lowrank_corrections`,
  `test_rotation_with_corrections_or_extra_planes_is_refused_in_calibrate`,
  `rotated_expert_extra_planes_with_lowrank_corrections_on_the_host` (CPU), and
  the ignored GPU gates `rotated_lowrank_expert_extra_planes_*` and
  `qsa_rotated_resident_matches_the_host_runner_past_the_budget`.

## GPU follow-ups

Nothing here was run: the GPU belonged to another session. `D` below is the
data directory of the PTQ runs (`calibration.pt`, `evaluation.pt`,
`ngram-rows.pt`, made by `qwen4-ptq.py prepare-data` and `ngram-rows`;
currently `/mnt/4tb/tmp/tritium-qwen4-ptq/data`).

```text
# 1. Executor parity: 8 tests (plain, Q8, rotated, rotated + Q8; decode and
#    batched prefill). About 5 min, most of it the build.
cargo test -p tritium-nn --release --features cuda --test qwen4_resident -- --test-threads=1

# 2. Pilot: rotate the first 4 layers (P = 2, GPTQ), about 15 min. Then
#    evaluate it against the same 4 layers of the current p2-gptq checkpoint,
#    about 20 min for both labels.
python scripts/qwen4-ptq.py calibrate --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --planes 2 --gptq --layers 4 \
    --rotate --out /mnt/4tb/artifacts/Tritium/expire/qwen4-rot-pilot
python scripts/qwen4-ptq.py evaluate --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/evaluation.pt --ngram-rows $D/ngram-rows.pt --ternary-layers 4 \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq /mnt/4tb/artifacts/Tritium/expire/qwen4-rot-pilot \
    --label p2-gptq p2-gptq-rot --report /mnt/4tb/artifacts/Tritium/keep/qwen4-rot/pilot-eval.json

# 3. Full model, if the pilot gains. Calibration takes about 2.1 h (the p2-gptq
#    run took 7,413 s, and the 128-wide rotation adds little). Evaluation takes
#    about 20 min, the oracle about 30 min, and the resident oracle test with
#    decode and prefill rates about 10 min. Compare its tokens/s with the
#    unrotated checkpoint for the cost of the 160 extra launches per token.
python scripts/qwen4-ptq.py calibrate --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --planes 2 --gptq --rotate \
    --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-rot
python scripts/qwen4-ptq.py evaluate --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/evaluation.pt --ngram-rows $D/ngram-rows.pt \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-rot \
    --label p2-gptq p2-gptq-rot --report /mnt/4tb/artifacts/Tritium/keep/qwen4-rot/eval.json
python scripts/qwen4-ptq.py oracle --model /mnt/2tb/models/qwen4-35b-a3b \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-rot --out /mnt/4tb/artifacts/Tritium/keep/qwen4-rot/oracle
TRITIUM_QWEN4_TERNARY=/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-rot \
TRITIUM_QWEN4_ORACLE=/mnt/4tb/artifacts/Tritium/keep/qwen4-rot/oracle/oracle.json \
  cargo test -p tritium-nn --release --features cuda --test qwen4_ternary_oracle -- \
  --ignored --nocapture --test-threads=1

# 4. Task accuracy (after 3): MMLU cap-50 in 4 shards, as in
#    docs/research/qwen4-task-bench-2026-12-05.md (items and PLE rows prepared
#    there, $T = its data directory). Estimate 30-40 min per shard: one
#    pass over the bf16 weights (9-20 min of HDD reads) and four streams.
for k in 0 1 2 3; do
  python scripts/qwen4-task-bench.py mmlu --tokens $T/mmlu-s$k/mmlu-tokens.pt \
    --ngram-rows $T/mmlu-all/mmlu-ngram-rows.pt \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-rot \
    --label p2-gptq p2-gptq-rot --report /mnt/4tb/artifacts/Tritium/keep/qwen4-rot/mmlu-s$k.json
done
python scripts/qwen4-task-bench.py mmlu-merge --reports /mnt/4tb/artifacts/Tritium/keep/qwen4-rot/mmlu-s?.json \
    --out /mnt/4tb/artifacts/Tritium/keep/qwen4-rot/mmlu.json
```

`--rotation-mixer-block`, `--rotation-mlp-block` and `--rotation-sites` select
the plan. The default is 128-wide blocks at all four sites (see the results).
`--rotation-sites` takes any subset. `mlp_in` and `mlp_down` are independent,
so a routed expert can have `gate_up` rotated and `down` not. A projection
whose site is not in the plan gets the same trits and scales as `fit_layer`
gives it without `--rotate`.
