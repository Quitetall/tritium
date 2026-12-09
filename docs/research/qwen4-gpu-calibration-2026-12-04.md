# GPU calibration and fitting for Qwen4-35B-A3B ternarization

Status: implemented for statistics, S2KF interchange, the single-plane
diagonal fit, and a model-agnostic layer-streamed driver. Not yet run on the
real checkpoint.

Code: `crates/tritium-py/python/tritium/torch/gpu_calibration.py`,
`gpu_ternary_fit.py`, `layer_streamed_calibration.py`; tests in
`crates/tritium-py/tests/test_gpu_calibration.py`.

## 1. What each fitter consumes

All curvature is input-side unless noted. `x` is one token's input row to a
linear tensor, `w_t` an optional token weight (mask = weight 0), `G = 128`.

| Consumer | Statistic | Precision and reduction order today |
| --- | --- | --- |
| Live-module PTQ, `ptq._collect_activations` -> `_joint_additive_fit` (`fit_joint_ternary`, `JointFitMetric::DiagonalF64`) | Diagonal second moment `sum_t x_t^2` per input column, stored unnormalized as `curvature-NNNNN.f64le` with a `samples` count; divided by `samples` before fitting and shared by every output row | Rows widened to f64 on the activation's device in chunks of `2^20 / C` rows, summed per chunk, chunk sums added in order on the CPU |
| S2KF `input-hessian` records -> `salt_v2_model` (Qwen3.6 campaign, `fit_kronecker_group`) | G128 block diagonal of the input Gram, `sum_t w_t x x^T / sum_t w_t`, one 128x128 block per column group; output weights all 1.0; damping | Per sample: f32 inputs widened to f64, every product `w * x_i * x_j` formed in f64 (exact for f32 inputs), one 128x128 f64 buffer allocated per sample per group, sample digest hashed with blake3; samples merged by a dyadic (power-of-two-aligned) pairwise tree over global sample ordinals; remaining segments summed left to right; divided by total weight |
| S2KF `guided-fisher` / `forward-kl-kronecker` (K-FAC) | As above for the input side, plus one output scalar per row: `sum_t w_t g_{t,r}^2 / sum_t w_t` where `g` is the gradient at the module output (loss gradient, or a Rademacher softmax-Fisher probe) | Same f64 per-sample products and dyadic tree; needs a backward pass |
| QTEA reference fit (`qtea_reference::TensorFit`) | Full input Gram `X^T X` (`InputGram`, C x C) | f64, same accumulator family |

The fitter's metric for row `r`, group `g` is `output_weights[r] * input_block[g] + damping * I`
(dense 128x128) for S2KF, or the shared diagonal for live-module PTQ.

**A single-plane ternary fit needs only the input diagonal** when it uses the
default PTQ metric (`DiagonalF64`): `E[x_j^2]` per input column, one vector
per input site, per expert for routed experts. The dense G128 blocks are
needed only for the output-aware S2KF fit (dense coordinate-descent
assignment), and output factors only for guided/forward-KL curvature, which
requires a backward through the rest of the model and so does not fit a
layer-streamed forward-only pass. The full Gram is needed only for QTEA.

Why the CPU path is slow: a 2048-column tensor costs 16 x 128 x 128 = 262k
f64 products, a 2 MiB allocation, and 16 blake3 hashes *per token*, the
dyadic state is cloned per batch for atomicity, every tensor sharing an
input repeats this work, and every batch is copied to host first.

## 2. GPU accumulation (`gpu_calibration.py`)

* `GpuInputStatistics`: diagonal, G128 blocks, optional full Gram for one
  input site. Each batch is reduced on the GPU in `compute_dtype` (fp32 by
  default, TF32 disabled; fp64 available) and added to **fp64 running sums**,
  so only the in-batch reduction is fp32. Token masks/weights follow the CPU
  semantics (masked tokens count as samples, not weight).
* `SharedInputCapture`: forward pre-hooks on the selected `nn.Linear`s; tensors
  that receive the same input tensor object in one forward (q/k/v, gate/up,
  router + shared expert) form one site with one accumulation. Inputs seen in
  a batch are held until `end_batch()`, so `data_ptr` identity cannot alias a
  freed tensor.
* `capture_routed_experts` / `routed_expert_forward`: replaces a fused-expert
  module's forward (`Qwen4MoeTextExperts` contract: `gate_up_proj [E, 2I, H]`,
  `down_proj [E, H, I]`) with a grouped implementation that sorts
  (token, slot) pairs by expert once and, from the same matmuls, accumulates
  per-expert statistics of the gate/up input (routed hidden states) and the
  down input (`act(gate) * up`) plus a per-expert count. A token routed twice
  to one expert counts twice. Unrouted experts get an explicit identity
  substitute (or an error with `empty="error"`).
* `EvidenceWriter` / `encode_s2kf_record`: writes canonical `NNNNNN.s2kf`
  records (same layout and blake3 checksum as `SaltV2KroneckerEvidence`) that
  the Rust readers admit unchanged. The upstream-evidence digest uses a GPU
  domain (`tritium gpu calibration evidence v1`) over the record values,
  because per-sample traces are not computed; records are value-equivalent,
  not byte-identical, to CPU records. The activation-cache digest is bound to
  the objective exactly as the CPU writer does.
* `repair_psd_blocks`: fp32-accumulated rank-deficient blocks (fewer than 128
  tokens, e.g. rarely routed experts) can be indefinite at 1e-7 relative,
  which the Rust PSD check rejects at ~1e-12; the writer adds the smallest
  `10^k * eps_f32 * max|block|` diagonal jitter that passes an fp64 Cholesky
  with margin, and replaces all-zero blocks by identity. Use
  `compute_dtype=torch.float64` to avoid any repair.

Measured agreement (tests): fp32 compute is within 2e-6 relative of an fp64
reference (max-abs over the block scale) and of the CPU S2KF records; fp64
compute agrees to 1e-12. Fits from GPU and CPU records give the same trits on
>= 99.9% of entries and objectives within 1e-5.

## 3. Batched single-plane fit (`gpu_ternary_fit.py`)

Port of `fit_joint_ternary` for `planes = 1`, `DiagonalF64`, with the live
PTQ configuration (16 iterations, ridge 1e-8, 4 restarts, f16 scales, both
CAT-Q relay basins; algorithm `tritium.salt-v2-joint-diagonal-catq-relays-1@1`).
All (row, group) problems of a batch of same-shape matrices (e.g. all 256
experts of a layer) are solved at once; problems that stop improving are
compacted out each iteration. Reductions are f64 on the GPU in a different
order than the sequential Rust loops; on every synthetic family tested
(Gaussian, bf16 ties, heavy tails, 70% zeros, five-level grids, uniform
curvature) trits and scales were bit-identical to the Rust fitter and
objectives equal to 1e-9 relative. Not ported: 2-3 planes (lower-plane
fallback, 3x3 solves) and the dense G128 metric.

## 4. Layer-streamed driver (`layer_streamed_calibration.py`)

`LayerStreamedCalibrator(num_layers, load_layer, forward_layer, on_layer)`:

1. `load_layer(i, device)` materializes layer `i` on the GPU (Qwen4: ~1.7 GB
   bf16 experts + attention); layer `i+1` is prefetched on a side stream in a
   worker thread, so at most two layers are resident.
2. Calibration hidden states (all sequences) live in pinned host memory
   (`storage="pinned"`, or `"device"` when they fit) and stream through the
   layer in chunks, with the next chunk's host-to-device copy overlapped.
   Qwen4 hidden state is `4 x 2048` bf16 = 16 KiB/token (four
   hyper-connection streams), so 128k tokens need 2 GiB per buffer and two
   buffers (inputs, outputs). This machine has ~14 GiB free host RAM: budget
   <= ~300k tokens, or spill chunks to NVMe.
3. While resident, every selected `nn.Linear` and every fused-expert module is
   captured; `on_layer(i, layer, stats)` writes S2KF records and/or fits the
   layer on the GPU while its weights are already there.
4. `propagate="quantized"` re-runs the layer after `on_layer` has replaced its
   weights so the next layer calibrates on quantized activations.

GPU memory per layer (Qwen4, fp64 sums): experts gate/up blocks
256 x 16 x 128 x 128 x 8 B = 512 MiB, down blocks 128 MiB, diagonals ~5 MiB;
other sites < 100 MiB. Use `block=False` for a diagonal-only single-plane run
(~5 MiB).

### Qwen4 adapter

Implemented in `qwen4_ptq.py` and run on the real checkpoint; see
[qwen4-ptq-2026-12-04.md](qwen4-ptq-2026-12-04.md) for the recipe, the
checkpoint format and the measured quality. The original plan follows.

The installed `transformers` 5.5.3 cannot import `qwen4_moe` (missing
`use_kernel_func_from_hub_with_fallback` and newer masking/output utilities),
and `_external/transformers-qwen4` is a sparse checkout of
`src/transformers/models/qwen4_{moe,exp}` only, so it is not installable. To
run against the reference modules, install transformers at commit 6259c23 in
a venv under `/mnt/4tb/tmp` (full checkout or a matching release). Then:

* layer-0 input: `embed_tokens(ids).repeat(1, 1, hc_count)`;
* `forward_layer(layer, h, c)`: `layer(h, position_embeddings=rotary(h, pos_c),
  attention_mask=mask_c, conv_mask=None, cache=None, ple_input_ids=ids_c)`
  with per-chunk `ids`, positions (three equal M-RoPE rows) and masks kept in
  the closure (full sequences per chunk: DeltaNet is recurrent);
* `load_layer`: build `Qwen4MoeTextDecoderLayer(config, i)` on the meta
  device and `load_state_dict(..., assign=True)` from the safetensors shard
  slices for `model.language_model.layers.{i}.*`, then `.to("cuda")`;
* `linear_filter`: attention / DeltaNet projections and `mlp.shared_expert.*`;
  the router (`mlp.gate.weight`, a raw parameter), `shared_expert_gate`, and
  hyper-connection linears stay high precision; experts are captured by
  `expert_filter` automatically;
* the final mixer and `lm_head` need one extra pass on the last layer's
  outputs.

## 5. Measurements (RTX 4090 shared with other jobs, 32-core host under load)

* Statistics, one block (q/k/v/o, gate/up/down; H=1024, I=2048, bf16), 16,384
  tokens, input-hessian: existing CPU path (`capture_kronecker_module_group`)
  59.8 s; GPU fp32 0.376 s end to end (0.020 s accumulation, 0.356 s writing
  seven S2KF records incl. blake3 and PSD checks), 159x; GPU fp64 compute
  0.592 s, 101x. The forward alone was 0.036 s.
* Single-plane fit, 1024x2048 matrices: GPU 23-31 M weights/s (256 experts of
  one layer: 0.090 s/expert, 5.5 GiB peak); the existing Rust rayon fitter on
  32 threads 10-28 M weights/s depending on host load, so 1.1-2.3x. The fit
  is not the bottleneck for this recipe; the GPU path mainly avoids host
  transfers and frees the CPU. A fused per-group Triton kernel (all 128
  values in registers) is the next step if fit throughput matters.

## 6. Remaining before the real run

* Qwen4 adapter above, against an installable reference `transformers`.
* Decide propagation (`original` vs `quantized`) and the calibration token
  budget given host RAM.
* Package assembly: map per-expert fits / S2KF records to the tensor naming and
  ordinals the Qwen4 package writer will use (the Qwen3.6 driver's
  506-record namespace does not cover experts).
* Multi-plane or dense-metric fits on the GPU if the single-plane diagonal fit
  is not good enough.
