# Qwen4-35B-A3B: a third plane on selected routed experts (2026-12-09)

Follow-up to `qwen4-expert-planes-2026-12-05.md`. That note found that a
third ternary plane cuts an expert's weight error energy about 7x; in the
error study (layers 11-23 with routing forced) it cut the model's KL 5.6x.
It also found that the format, the fitter and the resident
executor could only give a third plane to a whole layer. This change adds
per-expert plane counts, so the third plane can go to the (layer, expert)
pairs that carry the most routed traffic.

**Status:**

* Format, fitter, planner, budget and resident loader are written.
* The CPU tests pass.
* The GPU tests are written and compile-only. Nothing has run on the GPU. No
  real checkpoint with extra planes exists yet.

## Design

### Format: the `expert-extra-planes` extension

This extends `tritium.qwen4-ternary-ptq-safetensors-v2`. It is additive:
layers without extra planes are byte-for-byte unchanged.

The existing `P`-plane stacks keep their shape:

* `mlp.experts.{gate_up_proj,down_proj}.{trits_d2,scales}`, shape `[P, E, rows, cols/4]` / `[P, E, rows, cols/128]`.

A layer that has extra planes adds three tensors:

| tensor | dtype | shape |
|---|---|---|
| `mlp.experts.extra_plane_slots` | I32 | `[E]`: the slot of expert `e`, or `-1` |
| `mlp.experts.gate_up_proj.extra_plane.trits_d2` / `.scales` | U8 / F16 | `[X, n, 2I, H/4]` / `[X, n, 2I, H/128]` |
| `mlp.experts.down_proj.extra_plane.trits_d2` / `.scales` | U8 / F16 | `[X, n, H, I/4]` / `[X, n, H, I/128]` |

`n` is the number of experts with extra planes. The non-negative slot
entries are exactly `0..n`, each used once. Writers assign slots in
ascending expert order; readers accept any bijection.

The manifest adds:

```json
"extensions": ["expert-extra-planes"],
"expert_extra_planes": {"planes": X, "experts_by_layer": [[e, ...], ...]}
```

`experts_by_layer` has one ascending list per decoder layer, empty for a
layer without extra planes. `P + X <= 3` must hold in every layer that has
extra experts.

**Meaning.** An expert with a slot has `P + X` planes: its stack planes, then
its slot's planes. Its weight is `sum_p s_p t_p`, accumulated in f32 in that
plane order, which is exactly a `P + X`-plane D2 tensor
(`tritium_format::expert_extra_planes::merged_expert_d2`).

Such an expert's stack planes are the first `P` planes of a joint
`P + X`-plane fit, not a `P`-plane fit. A reader that ignored the extension
would therefore run those experts with degraded weights. That is why every
reader refuses unknown extensions, and refuses extra planes that disagree with
the manifest:

* a slot map or extra-plane tensors in a layer the manifest lists no experts
  for, including a checkpoint that does not declare the extension;
* a layer the manifest lists experts for that does not store their planes;
* a slot map whose experts are not the manifest's list, extra planes whose
  count is not the manifest's `X`, one projection without the other, and
  `expert_extra_planes` without the extension.

The readers are the Rust `Qwen4TernaryCheckpoint::open` /
`expert_extra_planes`, and the Python `read_ternary_layer` and the
`qwen4-ptq.py oracle` subcommand, both through `check_extensions` and
`check_layer_extra_planes`.

All of them dequantize a hot expert plane by plane in that order, so `X = 2`
(on a 1-plane stack) gives the same f32 bits as the `P + X`-plane tensor.
Python's `fold_extra_planes` adds the slot's planes to the dequantized stack
one at a time; adding their sum instead would change the rounding when the
scales are far apart.

`scripts/qwen4-q8-mixers.py` copies these tensors unchanged and keeps the
manifest's extensions, so a Q8-mixers derivative keeps the extra planes.

### Fit: one joint `P + X` fit per hot expert

`qwen4_ptq.fit_layer_expert_extra_planes` works as follows:

* It fits the mixer and shared expert exactly as `fit_layer` does.
* It fits the cold experts at `P` planes, with the same shrunk statistics and
  G128 block grams. They come out the same as `fit_layer` would make them;
  the CPU test checks this bit for bit.
* It fits each hot expert as **one** `P + X`-plane fit: the diagonal fit and
  then GPTQ over all `P + X` planes. It is not a `P`-plane fit plus a residual
  plane.
* The fit orders planes by descending scale. The first `P` planes go to the
  stack, the last `X` to `.extra_plane`.
* The module's weights become the merged dequantization, so sequential
  propagation sees the extra planes.

`qwen4-ptq.py calibrate --extra-plane-experts PLAN.json [L:e,e ...]
[--extra-planes 1]` drives it:

* It accepts the planner's JSON (`experts_by_layer`, or the older `chosen`)
  and inline specs.
* It refuses a layer whose `P + X` would exceed 3.
* It writes the slot map and the extension fields.

`qwen4-ptq.py oracle` folds the extra planes into the stack before the f32
forward. Its checksums are of the folded stacks, which is what the Rust
`dequantize_linear` reproduces; the oracle test skips the `.extra_plane`
records.

### Resident: one ragged B3 stack, no kernel changes

The loader (`Qwen4TernaryResident::load`) merges each projection's stack and
its extra planes into **one** SALT V2 B3 tensor:

* the rows of an expert with a slot carry `P + X` plane-tiles per 256-column tile;
* every other row carries `P`;
* with a ternary shared expert, its rows follow at `P`.

The pieces involved:

* `tritium_format::expert_extra_planes::pack_expert_b3_into` packs the bytes.
* `RaggedB3Index` builds the allocation map, the terminal map bits and the
  u32 rank prefixes. These should be byte-identical to what `upload_salt_v2`
  builds from the same tiles. The CPU test checks them against a restatement
  of that builder over a `SaltV2Tensor`, because the builder in
  `salt_v2_reader_upload.rs` stages device buffers as it goes. The GPU test
  `salt_v2_ragged_upload` compares against the real upload.
* `CudaBackend::upload_salt_v2_b3_row_planes` uploads it. This is a new
  file, `backend/salt_v2_ragged_upload.rs`.

Why there are no executor changes:

* The row-stream kernels already find each row's plane-tiles from the
  allocation map and rank prefixes. They are `salt_v2_stream_f32_experts`
  for the decode grouped expert GEMV and `salt_v2_stream_rows_experts` for
  the batched-prefill grouped GEMV.
* Their per-row tile table is sized for three plane-tiles per tile.
* `crates/tritium-cuda/tests/qwen4_moe.rs` already gates ragged plane counts
  through the grouped launch.

So the decode and batched-prefill expert GEMVs add the extra plane wherever
the map says so. They need no new launches or kernels, and no change to
`qwen4_resident.rs`.

Decode/prefill bit identity is inherited: both paths run the same per-row
plane loop in the same order (`--fmad=false`). The GPU test checks it anyway
on a synthetic model with 3-plane experts.

Two alternatives were rejected:

* A separate extra-plane tensor plus a second GEMV pass needs a second launch
  per projection and its own map and rank prefixes, which add 3,256 B per
  expert.
* Fusing the extra plane into the GEMV kernel means new kernel code and a
  new path to prove bit-identical between decode and prefill.

The ragged stack costs only the extra payload and scales.

## VRAM math

One extra plane on one routed expert adds 56 B per 256-weight tile to the
ragged stack: 52 B3 payload bytes plus two f16 scales. The allocation map and
rank prefixes are per tile, so they do not grow. Per expert:

* gate_up `[1024, 2048]`: 8,192 tiles
* down `[2048, 512]`: 4,096 tiles
* total 12,288 tiles × 56 B = **688,128 B** (the 2026-12-05 estimate was
  691,384 B, for a separate tensor with its own index)

`scripts/qwen4-resident-budget.py` prices this exactly (`--expert-plan`,
`--extra-plane-top N`, or the manifest). It produced the worked budget below
from the real Q8-mixers checkpoint's manifest. That checkpoint has Q8 mixers
and shared expert, 2 planes everywhere, max context 2048, a 24,564 MiB card
and an estimated 600 MiB reserve.

```text
python scripts/qwen4-resident-budget.py /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers \
    --sweep-top 0 8 16 32 48 64 96 128 160 192 256
```

| extra-plane experts per layer | experts (40 layers) | extra | allocations | headroom |
|---|---|---|---|---|
| 0 | 0 | 0.000 GiB | 16.506 GiB | 6.896 GiB |
| 8 | 320 | 0.205 GiB | 16.711 GiB | 6.691 GiB |
| 16 | 640 | 0.410 GiB | 16.916 GiB | 6.486 GiB |
| 32 | 1,280 | 0.820 GiB | 17.327 GiB | 6.076 GiB |
| 48 | 1,920 | 1.230 GiB | 17.737 GiB | 5.666 GiB |
| 64 | 2,560 | 1.641 GiB | 18.147 GiB | 5.255 GiB |
| 96 | 3,840 | 2.461 GiB | 18.967 GiB | 4.435 GiB |
| 128 | 5,120 | 3.281 GiB | 19.788 GiB | 3.615 GiB |
| 160 | 6,400 | 4.102 GiB | 20.608 GiB | 2.794 GiB |
| 192 | 7,680 | 4.922 GiB | 21.428 GiB | 1.974 GiB |
| 256 | 10,240 | 6.562 GiB | 23.069 GiB | 0.334 GiB |

Equivalently, the extra cost is 0.6563 MiB × experts. A budget in GiB buys
`floor(budget × 2^30 / 688,128)` expert-planes. For example, keeping the
1.48 GiB headroom of the 2026-12-05 per-layer proposal leaves 5.41 GiB, which
buys 8,448 experts (82.5% of them).

**Uniform routing gains nothing.** If routing were uniform, a per-expert
plan would cover exactly as much traffic as a per-layer plan of the same
bytes: 8,448 of 10,240 experts covers 82.5%, and 33 of 40 layers covers
82.5%. The per-expert route pays off only through routing skew, plus any
per-layer sensitivity weighting (`plan --layer-weights`). The skew is still
unmeasured: `qwen4-expert-usage.py collect` (GPU) has not run. Run it before
choosing N or a budget.

**Speed.** Decode reads each active expert's plane-tiles. An expert with a
third plane reads 50% more expert bytes, about +0.69 MB per active expert
per layer. If the hot experts carry a fraction `f` of routed traffic, the
extra read per token is about `8 × 40 × f × 0.69 MB`. At `f = 0.5` that is
about 110 MB, versus about 440 MB of expert reads at 2 planes.

## Planner

`scripts/qwen4-expert-usage.py plan` takes a usage JSON (or `--uniform`) and
offers two modes:

* `--budget-gib` / `--budget-bytes`: global traffic-weighted greedy choice
  of (layer, expert) pairs at 688,128 B each.
* `--top-per-layer N`: each layer's N most-routed experts, ties to the lower
  id.

`--manifest` skips layers whose `P + X` would exceed 3. The output keeps
`chosen` and adds `experts_by_layer` (what `calibrate` reads), `pairs` and
`resident_bytes`.

## Tests

CPU, run and passing (with `CUDA_VISIBLE_DEVICES=""`):

* `cargo test -p tritium-format --lib expert_extra_planes`: the slot map; the
  ragged pack, index and plan against the SALT V2 tensor of the same tiles;
  host dequantization; `P = 1`, `X = 2` with slots out of expert order (each
  hot expert's merged planes are exactly the 3-plane tensor it was split
  from); malformed inputs.
* `cargo test -p tritium-nn --lib expert_extra_planes_tests`: the reader
  round trip, and folding equal to stack plus slot. Also refusals:
  * an unknown extension;
  * the spec without the extension;
  * planes over 3;
  * a slot map that disagrees with the manifest;
  * manifest experts whose planes are not stored;
  * extra-plane tensors without a slot map, with or without the extension;
  * stray slot tensors, bad shapes, and duplicate slots.
* `cargo test -p tritium-nn --features cuda --test qwen4_resident --
  expert_extra_planes_move_the_host_reference`: the premise of the GPU gates
  below, on the host only (no device). The synthetic extra planes must move the
  host logits by more than 1e-2 relative L2; the parity tolerance is 1e-3.
  Measured: 2.79e-2 (ternary mixers) and 2.09e-2 (Q8 mixers) at this test's
  seeds; 2.00e-2 and 2.08e-2 at the device parity gates' seeds (checked once
  with the seeds swapped in).
* `pytest --noconftest crates/tritium-py/tests/test_qwen4_expert_extra_planes.py`:
  * the joint fit (hot experts equal the joint 3-plane fit split 2 + 1, cold
    experts equal `fit_layer`, with and without GPTQ, and the third plane
    halves the hot experts' error or better);
  * the format round trip and merged dequantization;
  * `P = 1`, `X = 2` with scales spread 2^4 / 2^-10 / 2^-18, so that the
    order of the f32 additions shows in the bits;
  * reader refusals, including manifest experts without stored planes and a
    plane count that differs from the manifest's;
  * the planner (`--top-per-layer`, the budget, `--manifest`, and
    `calibrate`'s plan parser);
  * exact budget pricing and the sweep.

GPU, compiled with `--no-run` only and ignored by default. They need the RTX
4090 and must run when the card is free:

```text
# Ragged upload == tile upload, grouped expert GEMV bit-identical (~1 min incl. build if cached).
cargo test -p tritium-cuda --features cuda --test salt_v2_ragged_upload -- --ignored
# Synthetic model with 3-plane experts vs the host reference, and batched prefill
# bit-identical to token-by-token, ternary and Q8-mixer variants (~3-5 min).
cargo test -p tritium-nn --features cuda --test qwen4_resident -- --ignored expert_extra_planes
```

## Run plan on the real model (GPU; nothing here has run)

```text
PY=/mnt/4tb/tmp/tritium-qwen4-ptq/venv/bin/python
D=/mnt/4tb/tmp/tritium-qwen4-ptq/data
K=/mnt/4tb/artifacts/Tritium/keep/qwen4-quality
# 1. Expert usage (~20-30 min), then a plan: N per layer or a budget.
$PY scripts/qwen4-expert-usage.py collect --model /mnt/2tb/models/qwen4-35b-a3b \
    --tokens $D/calibration.pt --ngram-rows $D/ngram-rows.pt --sequences 144 \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq --out $K/expert-usage.json
$PY scripts/qwen4-expert-usage.py plan $K/expert-usage.json --top-per-layer 64 --out $K/expert-plan-top64.json
python scripts/qwen4-resident-budget.py /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-q8mixers \
    --expert-plan $K/expert-plan-top64.json
# 2. Recalibrate at 2 planes + extra planes (~2.5 h: the 2-plane GPTQ run plus a 3-plane
#    joint fit for N/256 of the experts, ~+40 s per layer at N = 64).
$PY scripts/qwen4-ptq.py calibrate --model /mnt/2tb/models/qwen4-35b-a3b --tokens $D/calibration.pt \
    --ngram-rows $D/ngram-rows.pt --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-x64 \
    --planes 2 --gptq --extra-plane-experts $K/expert-plan-top64.json
# 3. Q8 mixers + shared (CPU), then evaluate (~21 min) against the 2-plane Q8 baseline (KL 0.143).
$PY scripts/qwen4-q8-mixers.py --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-x64 \
    --source /mnt/2tb/models/qwen4-35b-a3b --out /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-x64-q8mixers
$PY scripts/qwen4-ptq.py evaluate --model /mnt/2tb/models/qwen4-35b-a3b --tokens $D/evaluation.pt \
    --ngram-rows $D/ngram-rows.pt --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-x64-q8mixers \
    --label x64-q8mixers --report $K/x64-q8mixers-eval.json
# 4. Oracle + resident gates on the real checkpoint (oracle ~30 min, resident tests ~10 min).
$PY scripts/qwen4-ptq.py oracle --model /mnt/2tb/models/qwen4-35b-a3b \
    --ternary /mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-x64-q8mixers --out $K/x64-oracle
TRITIUM_QWEN4_TERNARY=/mnt/2tb/models/qwen4-35b-a3b-ternary-ptq-x64-q8mixers \
TRITIUM_QWEN4_ORACLE=$K/x64-oracle/oracle.json \
    cargo test -p tritium-nn --features cuda --release --test qwen4_ternary_oracle -- --ignored
```

Wrap each step in `systemd-run --user --unit=… timeout …`.

## Merging with the sibling branches

`agent/qwen4-rotation` and `agent/qwen4-scale-tune` start from the same base
and touch the same files, so the merges will conflict (`git merge-tree`:
`qwen4_ternary.rs`, `tests/qwen4_resident.rs`, `scripts/qwen4-ptq.py`, and
`model/mod.rs` with both, plus `qwen4_ptq.py` and `lib.rs` with scale-tune).
`agent/qwen4-qsa` (at `c45e2be4`) conflicts in `qwen4_ternary.rs` and
`tests/qwen4_resident.rs` only where both add imports, header lines and tests
in the same place; keep both. Most hunks are additions side by side: the extension allow-list in
`Qwen4TernaryCheckpoint::open` and `KNOWN_EXTENSIONS` must take the union, and
`model/mod.rs` and `lib.rs` re-export both. Two interactions need more than conflict-marker
resolution:

* **Scale-tune's routed-expert corrections.** Its `calibrate` passes the
  `fit_layer` fits to `correct_stage`. Here `on_layer` calls
  `fit_layer_expert_extra_planes`, whose routed stack fit holds only the first
  `P` planes of each hot expert, and whose module weights hold the `P + X`
  dequantization. `_tune_routed` and `_lowrank_routed` would fit against, and
  write back, the `P`-plane stack alone, dropping the extra plane from the
  propagated weights. Mixer and shared-expert corrections are unaffected.
  **Resolved (scale-tune merge):** `calibrate` refuses `--extra-plane-experts`
  with routed-expert tuning (`--scale-tune` without `--no-expert-scale-tune`) or
  `--lowrank-expert-rank` (`check_calibration_combination`), and `correct_stage`
  refuses the same on its own (`CorrectionOptions.corrects_routed`). With the
  mixer and shared-expert corrections it composes, and the manifest declares
  both extensions.
* **Oracle folds.** In `layer_state`, fold the extra planes before applying a
  low-rank correction (`W = W_hat + U V`, where `W_hat` is the `P + X`
  dequantization), and keep `check_layer_extra_planes` on that path.
  **Resolved:** `layer_state` folds the extra planes, `record_checksums` records
  `W_hat` with them and `U` / `V` beside it, then `fold_lowrank_corrections`
  adds `U V`. `read_ternary_layer` reads such a stack as
  `LowRankCorrected(base=ExpertExtraPlanes)`, and the Rust host reference and
  the resident executor apply the correction after the ragged stack.

Composition tests: `test_expert_extra_planes_compose_with_mixer_and_shared_corrections`,
`test_extra_planes_fold_before_a_lowrank_correction` and
`test_routed_corrections_with_extra_planes_are_refused`
(`test_qwen4_corrections.py`); `expert_extra_planes_with_lowrank_corrections_on_the_host`
and the ignored GPU gates `lowrank_expert_extra_planes_*` and
`qsa_lowrank_resident_matches_the_host_runner_past_the_budget`
(`tests/qwen4_resident.rs`). Rotation (merged after): extra planes take their
stack's rotation; `rotated_expert_extra_planes_with_lowrank_corrections_on_the_host`
runs a checkpoint with `add_extra_planes` applied to a rotated one, and `calibrate`
refuses `--rotate` with `--extra-plane-experts` until the joint fit has a rotated
form (see `docs/research/qwen4-rotation-2026-12-09.md`).

The caveat from 2026-12-05 still applies: experts are fitted on the ternary
mixer's output, while the deployed mixer is Q8.
