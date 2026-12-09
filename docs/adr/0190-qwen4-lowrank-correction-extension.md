# ADR 0190 — Qwen4 ternary checkpoint extension `lowrank-correction`

Status: **PROPOSED** (2026-12-09)

- **Deciders:** Brian Lam
- **Relates:** the Qwen4 ternary checkpoint format (`tritium-ternary.json`,
  `crates/tritium-nn/src/model/qwen4_ternary.rs`) and its `q8_0-linears`
  extension; the measurements and GPU follow-ups in
  [`docs/research/qwen4-scale-tune-lowrank-2026-12-09.md`](../research/qwen4-scale-tune-lowrank-2026-12-09.md).

## Context

The 2-plane GPTQ ternary checkpoint of Qwen4-35B-A3B leaves a large layer-local
error (KL 0.246 against bf16). Replacing the mixers and the shared expert with
Q8_0 recovers much of it but costs 836 MiB of VRAM. A rank-`r` correction fitted
to the activation-weighted quantization error, `y = W_hat x + U (V x)` (LQER /
EoRA), is a cheaper partial step: 73 MiB at `r = 32` on the mixers and the shared
expert. It needs tensors the format cannot express today.

## Proposal

Add a checkpoint extension named `lowrank-correction`. A checkpoint that carries
any correction lists it in the manifest's `extensions` array, beside any other
extension it uses.

| Tensor (in the layer file) | dtype | shape |
|---|---|---|
| `<name>.lowrank_u`, beside `<name>.trits_d2` / `.scales` or `.q8_0` | BF16 | `[rows, r]`; stacked routed experts `[E, rows, r]` |
| `<name>.lowrank_v` | BF16 | `[r, cols]`; stacked routed experts `[E, r, cols]` |

* Meaning: `y = W_hat x + U (V x)`, where `W_hat` is what the base tensor encodes
  unchanged. `t = V x` and `U t` accumulate in f32. For stacked experts, expert
  `e` uses `U[e]` and `V[e]`.
* `1 <= r <= 256`. Corrections may sit only on the DeltaNet `in_proj_qkv`,
  `in_proj_z` and `out_proj`; the attention `q_proj`, `k_proj`, `v_proj` and
  `o_proj`; the shared expert's `gate_proj`, `up_proj` and `down_proj`; and the
  routed `mlp.experts.gate_up_proj` / `down_proj`.
* The manifest's `lowrank_correction` block (scheme, `rank`, `expert_rank`,
  `damp`) and the per-tensor `lowrank` records are informational. Readers do not
  depend on them.
* Producers: `scripts/qwen4-ptq.py calibrate --lowrank-rank R
  [--lowrank-expert-rank R_e]`, with `R <= 256` and `R_e <= 8`.
  `scripts/qwen4-q8-mixers.py` drops the corrections of the linears it replaces
  and keeps the rest.

Readers must not drop a correction silently:

* A reader that does not know the extension refuses the checkpoint, as for any
  unknown extension.
* Factors in a layer file whose manifest does not declare the extension are
  refused.
* A correction on a projection the reader does not correct is refused (for
  example an attention stem in a DeltaNet layer).
* A factor without its partner, a wrong dtype or shape, or a rank outside
  `1..=256` is refused.

This adds a representable candidate, not a default. No quality or speed claim
follows from format, host-reference or compile-only parity. The quality and
decode-cost gates are the GPU follow-ups in the research note.

## Compatibility and rollback

Checkpoints without the extension keep their exact meaning and bytes. Readers
that do not know the extension refuse checkpoints with it, so an old reader
fails closed and never runs `W_hat` alone. Rollback means producing checkpoints
without `--lowrank-rank`, or stripping the factors and the extension name
together (no tool does this yet). Removing reader support from the Rust host
reader, the resident executor or the Python readers needs a separate decision
while corrected checkpoints exist.

## Status boundary

Implemented on branch `agent/qwen4-scale-tune` and tested on CPU only. The
resident executor support compiles, but its parity tests have not run on a GPU.
Accepting this ADR does not make low-rank correction the default calibration,
and does not change any frozen gate.
