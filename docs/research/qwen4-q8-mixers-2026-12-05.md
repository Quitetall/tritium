# Qwen4-35B-A3B: Q8_0 mixers and shared expert (2026-12-05)

The error-floor study (`/mnt/4tb/artifacts/Tritium/keep/qwen4-ptq/error-floor/`)
emulated Q8_0 for the attention/DeltaNet projections and the shared expert,
leaving the routed experts as 2-plane ternary. KL(bf16 ‖ q) fell from 0.246
to 0.143, against a noise floor of 0.039, for +0.75 GB. This change makes
that configuration a real checkpoint that the resident executor can run.

## Format: `q8_0-linears`, an extension of checkpoint v2

The manifest keeps `"format": "tritium.qwen4-ternary-ptq-safetensors-v2"` and
adds:

* `"extensions": ["q8_0-linears"]`. Readers refuse any extension they do not
  know, so an older loader fails clearly. An extension-unaware loader fails
  on the first missing `.trits_d2`.
* `"q8_0_linears"`: the module names stored as Q8_0, for example
  `linear_attn.in_proj_qkv`, `self_attn.q_proj`, `mlp.shared_expert.down_proj`.
  They are removed from `ternary_linears`.
* `"q8_0_scheme"`: a text description of the scheme, and `"derived_from"`
  (tool, inputs, bytes, seconds).

Each such linear `<name>.weight` is stored as:

* `<name>.weight.q8_0`: `I8 [rows, cols]`;
* `<name>.weight.q8_0_scales`: `F16 [rows, cols / 32]`.

These replace its `.trits_d2` and `.scales`. The per-layer manifest entry
gets `format: "q8_0"`, the Q8 relative error and the replaced ternary
tensor's error.

Scheme: ggml Q8_0 along the input dimension, made by round-to-nearest from
the bf16 weights, bit-for-bit the error study's `q8_0_emulate`:

* `d = amax / 127` in f32, stored as f16;
* `q = clamp(round_half_even(x × (1 / d_f32)), -127, 127)`;
* `w = q × f32(d_f16)`.

No calibration runs. The routed experts' planes and every bf16 tensor are
copied byte for byte, and `preserved.safetensors` is hard-linked.

Readers:

* Python: `qwen4_ptq.read_ternary_layer` returns `Q8Linear` and
  `dequantized_overrides` dequantizes it, so `qwen4-ptq.py evaluate` runs it
  as is. `qwen4-ptq.py oracle` also reads `.q8_0`.
* Rust: `Qwen4TernaryCheckpoint::{is_q8, q8, linear}` return `Qwen4Linear`
  (`Ternary` or `Q8`).

## Resident executor

Kernels in `kernels/qwen4_resident.cu`:

* `q4r_gemv_q8_warp` (decode): one warp per output row. Each lane takes
  32-column blocks `lane + 32i` and reads 16 codes per `uint4`.
* `q4r_gemv_q8_warp_rows` (batched prefill): each warp computes 4 weight rows
  × 8 activation rows.

Both use the same `q8_chunk` arithmetic: 16 explicit `fmaf` into a partial,
then `acc = fmaf(d, partial, acc)`, and the same `warp_sum`. Batched prefill
therefore stays bit-identical to token-by-token decode, which is the
invariant the existing prefill tests check.

Mixers: each projection is a `Qwen4ResidentLinear`, either ternary (SALT V2
B3) or `Q8(Qwen4Q8ResidentTensor)`. Ternary members of a fused group still
share one row-stream launch, and Q8 members each get one launch.

Shared expert: under Q8 it leaves the stacked expert tensor, which then
holds the 256 routed experts only. Its `gate_up` writes slot `top_k` of
`expert_gate_up` and its `down` reads and writes slot `top_k`, so the
combine kernel is unchanged. In batched prefill, `q4r_group_experts` takes a
new `stacked_shared` flag, so the stack no longer groups a shared slot.
Mixing Q8 and ternary within the shared expert is refused.

## Output

`/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers/` is made from
`…-ternary-ptq` (2 planes + GPTQ) by:

```text
nice python scripts/qwen4-q8-mixers.py --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq \
    --source /mnt/2tb/models/qwen4-35b-a3b \
    --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers --threads 4
```

The log is `/mnt/4tb/artifacts/Tritium/keep/qwen4-quality/q8mixers-export.log`.
On a layer-3 smoke test, the Q8 relative error per linear was 0.0063–0.0076,
against 0.21–0.24 for the 2-plane tensors it replaces.

## Device memory (exact allocations, `scripts/qwen4-resident-budget.py`)

The script mirrors every `alloc` of `build_qwen4_resident` and the loader:

* B3 tensors: per 256-weight tile and plane, 52 payload bytes and 4 scale
  bytes, plus the 2-bit map and the rank prefixes;
* Q8 tensors: 1 byte per weight plus an f16 per 32 weights;
* bf16/f32 parameters, activations for decode and for 256-row prefill, the
  KV caches (2,048 positions) and the DeltaNet/PLE states.

The card is the RTX 4090's 24,564 MiB (25,757,220,864 B). The reserve for
the CUDA context, modules and allocator slack is an estimate (600 MiB);
measure it once on the GPU.

| configuration | allocations | headroom after 600 MiB reserve |
|---|---|---|
| 2 planes (current) | 16,846,829,800 B (15.69 GiB) | 7.71 GiB |
| 2 planes + Q8 mixers/shared | 17,723,546,480 B (16.51 GiB) | 6.90 GiB |
| + 3 planes in layers 11–23 | 20,013,636,464 B (18.64 GiB) | 4.76 GiB |
| + 3 planes in layers 11–39 | 22,832,208,752 B (21.26 GiB) | 2.14 GiB |
| + 3 planes in all layers | 24,769,977,200 B (23.07 GiB) | 0.33 GiB |

Q8 for the mixers and shared expert adds 876,716,680 B over 2-plane
ternary:

* mixers: 561.0 MB to 1,359.2 MB;
* shared expert: 55.2 MB to 133.7 MB.

The compositor (kwin) also holds a little VRAM on this card, about 111 MiB
at the time of writing.

## Expected speed

Decode reads every mixer and shared-expert weight once per token. Q8 raises
those reads from 0.62 GB to 1.49 GB per token, +0.88 GB. At 580–800 GB/s
(the measured bf16-GEMV rate up to a good row-stream rate), that is +1.1 to
+1.5 ms per token on the 6.93 ms step (144.4 tok/s), or about 119–125 tok/s.
This estimate is not measured. Prefill is compute-bound per 256-token chunk,
and the Q8 rows kernel reads each weight once per 8 tokens.

## Tests

CPU tests, passing:

* `tritium-nn` `q8_checkpoint_tests`: Q8 and ternary linears are read side
  by side, dequantization is exact, the wrong geometry is refused, and
  unknown extensions are refused.
* `test_qwen4_int8.py::test_q8_0_matches_the_error_study_emulation`
  (bit-exact against `q8_0_emulate`).
* `test_q8_mixer_exporter_rewrites_only_the_chosen_linears`: runs the
  exporter end to end and reads the result back through `qwen4_ptq`.

GPU tests (compiled, not run), in `tritium-nn/tests/qwen4_resident.rs`:

* `q8_mixers_resident_matches_the_host_reference_per_layer_and_per_token`;
* `q8_mixers_batched_prefill_is_bit_identical_to_token_by_token`.

On the real checkpoint, the oracle test runs unchanged once
`TRITIUM_QWEN4_ORACLE` points at an oracle made from the Q8 checkpoint.

```text
cargo test -p tritium-nn --release --features cuda --test qwen4_resident -- --test-threads=1
python scripts/qwen4-ptq.py oracle --model /mnt/2tb/models/qwen4-35b-a3b \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers --out <oracle-q8 dir>
TRITIUM_QWEN4_TERNARY=/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers \
TRITIUM_QWEN4_ORACLE=<oracle-q8 dir>/oracle.json \
  cargo test -p tritium-nn --release --features cuda --test qwen4_ternary_oracle -- \
  --ignored --nocapture --test-threads=1
python scripts/qwen4-ptq.py evaluate --model /mnt/2tb/models/qwen4-35b-a3b --tokens evaluation.pt \
    --ngram-rows ngram-rows.pt --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers \
    --label q8mixers --report q8mixers-eval.json
```
