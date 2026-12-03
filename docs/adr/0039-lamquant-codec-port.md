# ADR 0039 — Finish the LamQuant codec port: SSM numerics, decoder-op scope, packing, and MCU silicon

Status: **PROPOSED** (2026-08-08) — response to LamQuant's RFC

- **Deciders:** Brian Lam
- **Responds to:** `LamQuant/docs/proposals/tritium-lamquant-codec-spec.md` (2026-08-08)
- **Relates:** supersedes-in-part [ADR 0030](./0030-ternary-codec-substrate.md) Tiers 3–4
  (`tritium-mcu`, conformance vectors); consumes the reference-oracle contract in
  `crates/tritium-core/src/reference.rs`; the trainer-contract seam of
  [ADR 0037](./0037-one-training-system.md) is the other half of the same two-project boundary.
- **User decisions bound (2026-08-08):** (1) §2.1 is answered with a **split numeric contract** —
  `1e-4`-graded on host/CUDA, **bit-exact via integer LUT on MCU**; (2) §2.2 splits as **Tritium
  owns GRN / SubPixelShuffle1d / SEBlock**, LamQuant composes `InceptionDWConv1d`; (3) the two
  defects found during exploration (duplicated DeltaNet helpers; undocumented libm dependence)
  are fixed here.

> **Claim boundary.** This ADR records decisions and an implementation sequence. It asserts no
> benchmark result. Every code fact cited below was read from the tree on 2026-08-08 and is quoted
> with its path so LamQuant can verify each one independently.

## Context

LamQuant asked Tritium to close the gap between `tritium-core`'s three reference ops
(`reference_mpgemm`, `reference_conv1d`, `reference_fsq`) and a complete LamQuant forward pass, so
they can retire their Python inference path. Their §7 states items 1–2 are **decisions, not code**,
and unblock their planning immediately: *"If you can answer only one thing, answer §2.1."* This ADR
answers both, corrects three premises, and stages the code behind the checkpoint they will pin.

### The central correction: the SSM primitive already exists, under a different name

LamQuant grepped `selective_scan` / `Mamba` / `ssm_block` and got zero hits. **Tritium calls it
DeltaNet.** `crates/tritium-nn/src/layers/qwen35_deltanet.rs:610` runs their exact recurrence:

```rust
let g = -self.weights.a_log[value_head].exp()
      * softplus(decay_logits[gate_base + value_head] + self.weights.dt_bias[value_head]);
let decay = g.exp();
for state_value in &mut recurrent_state[state_base..state_base + dk * dv] { *state_value *= decay; }
```

Δ/decay term, `softplus`, cumulative scan, `sigmoid` gate — shipped and running Qwen3.5, with an
ONNX mirror at `crates/tritium-onnx/src/onnx_op.rs:1349`.

This does **not** make §2.1 free, and it is important to say why:

- **It is not under the byte-identity contract.** That contract
  (`crates/tritium-mcu/src/lib.rs:10-16` — *"only `+ − ×` and integer rounding — no `libm`
  transcendentals, no fused multiply-add"*) scopes to `tritium-core`'s reference oracles. DeltaNet
  lives in `tritium-nn` (std) and calls `value.exp().ln_1p()`.
- **Its cross-backend parity is held by literal duplication.** `deltanet_softplus`
  (`onnx_op.rs:1349`) is a character-for-character copy of `softplus`
  (`qwen35_deltanet.rs:678`). That agrees only while both call the same libm. It is not
  bit-identity across platforms, no test asserts it, and it cannot transfer to an MCU.
- **The repo has precedent for the exact-arithmetic route.** `ste.rs:513` `ladder_grid_factor`
  replaces `exp2` with a four-entry table plus exact halving *specifically* so host and CUDA select
  bit-identical grid candidates; `reference_fsq` uses an explicit round-half-away instead of
  `rintf` for the same reason.

So the recurrence *math* is solved and the open question is narrowly the *numerics*.

### Corrections to §2.3

- **`salt_v2_activation.rs` is not activation quantization.** It is a content-addressed activation
  **cache for the SALT V2 calibration pipeline** (`crates/tritium-quantize/src/salt_v2_activation.rs:1`).
  The INT8 bottleneck they want is `quantize_activation_int8` in
  `crates/tritium-nn/src/ops/act_quant.rs:94` (per-token absmax, BitNet W1.58A8) — and it is in a
  **std** crate, so it is not reachable from `tritium-mcu` today.
- **The learned 32×32 rotation does not fall out of `reference_mpgemm`.** That op takes
  `&[Trit]` weights (`reference.rs:25`). `tritium-core` has **no fp dense matmul at all** — three
  reference ops, total. Planning otherwise would fail late.
- **But the format already carries what they thought was missing.** The TCDC codec bundle
  (`crates/tritium-format/src/codec_bundle.rs`) already defines `RotationMatrix` (`:130`),
  `CdfLut` (`:119`), `LsqAlpha` (`:110`), `Conv1dTensorMeta` (`:69`) and `FsqLayerMeta` (`:93`),
  and is blake3-checksummed over the whole byte string (`:239`). What is missing is a **writer**:
  nothing outside that module calls `write_codec_bundle`.

## Decision

---

## WS-A — §2.1: a split numeric contract

**The asymmetry that justifies splitting rather than picking one option:** the decay term is
evaluated **per `(head, token)`, not per element**. In the shipped DeltaNet loop, `softplus`/`exp`
run once per head per token and the result then multiplies an entire `dk·dv` state block. A lookup
table there costs almost nothing. `Snake1d` is per-element and is not comparable — see WS-B.

- **Host / CUDA leg — `1e-4`-graded**, the same class as `mpGEMM`. Stated explicitly; no
  bit-exactness is implied or claimed.
- **MCU leg — bit-exact**, via additions to `tritium-core` (`no_std`, `+ − ×` and integer ops only,
  no libm):
  - `reference_softplus_q` and `reference_exp_neg_q` over a declared Q-format, as an int16/int32
    LUT with linear interpolation, carrying a **declared error bound** and a monotonicity property
    test.
  - `reference_ssm_scan(...)` — the gated linear recurrence, taking its decay through that path.
  - LUT constants are frozen data, commented with every consumer that must stay bit-identical —
    the discipline `ladder_grid_factor` already uses.
- **What the parity test asserts** (their explicit ask — *"we need to know what the parity test will
  actually assert before we build a gate on top of it"*): `SsmVector` grades
  `Tolerance::relative(1e-4)` on host/CUDA and `Tolerance::bit_exact()` through the MCU executor,
  using the existing `Tolerance` type (`crates/tritium-testkit/src/vector.rs:68-96`). Both graders
  ship; neither is implied.
- Precedent that the integer route is exact: `tritium-cpu`'s order-free int8 accumulate
  (`crates/tritium-cpu/src/kernel.rs:910` — *"order-free: integer adds are exact"*).

## WS-B — §2.2: decoder-op scope split

- **Tritium adds as `tritium-core` reference ops**, because they are pure reductions/reshapes and
  are exactly where LamQuant fears a silent double-implementation:
  `reference_grn` (L2 over time, mean over channels), `reference_subpixel_shuffle1d`
  (`C → L`, `C % r == 0`), `reference_se_block` (avg-pool → FC → ReLU → FC → sigmoid; its sigmoid
  reuses WS-A's LUT on the MCU leg).
- **LamQuant composes `InceptionDWConv1d`.** `ConvShape` (`crates/tritium-core/src/shape.rs:44-64`)
  already carries `groups`, `stride`, `dilation`, `pad_left`, `pad_right` — so it is expressible
  **today**, with no new op. Their guess was right; this removes an item from their list at zero
  cost to either side.
- **`Snake1d` (`x + sin²(ax)/a`) is deferred deliberately.** It is a *per-element* transcendental —
  the expensive case, unlike the SSM decay — and it sits inside decoder composition LamQuant lists
  as **unstable** (§6, *"V1 vs V2 is still an open question on our side"*). Position: it gets the
  same LUT treatment as WS-A once the decoder freezes. Building it now would be building against a
  moving target, which §6 explicitly warns against.

## WS-C — §2.3: corrections, and the work they imply

- Lower `quantize_activation_int8` from `tritium-nn` into `tritium-core` so the INT8 bottleneck is
  reachable from `tritium-mcu`.
- The rotation needs either a new `reference_dense_matmul` (fp weights) in `tritium-core`, or a
  decision to ternarize the rotation. Decide at implementation time — but LamQuant should plan on
  **`reference_mpgemm` not covering it**.
- CDF-LUT and rotation are already carried by TCDC; the format gap they assumed does not exist.
  Only the ops and the writer do.

## WS-D — §3: the `.ckpt → pack` converter

- Build the missing writer: PyTorch `state_dict` → `CodecBundle` → `write_codec_bundle`, embedding
  the conv weights through the existing `write_salt_bundle`
  (`crates/tritium-format/src/salt_bundle.rs:269`).
- Surface it as a CLI subcommand **and** through `tritium-py` so their trainer exports directly.
- Per-output-channel scales preserved into `Conv1dTensorMeta` / `scale_n`.
- **Digest:** the trailing blake3 over the whole byte string (`codec_bundle.rs:239`) already
  satisfies their *"digest computable without loading the model"* — hash the file, compare, never
  parse. That is the `production_sha256` contract for their PCCP promotion gate; the converter
  emits it.

## WS-E — §4: conformance vectors with declared tolerances

- Add `SsmVector`, `GrnVector`, `SubPixelVector`, `SeBlockVector` to
  `crates/tritium-testkit/src/codec_vectors.rs` in the existing `Conv1dVector`/`FsqVector` shape
  (`:19`, `:36`), each with `generate_*` and `grade_*`.
- **Every grader names its tolerance in its doc comment** — `bit_exact` for FSQ / reshape / integer
  legs, `relative(1e-4)` for the host scan. Per §4.2 this must be *stated rather than implied*.
- Accept LamQuant's golden EEG windows as extra cases — `codec_vectors.rs:9` already anticipates
  precisely this.
- The transitive-parity argument is preserved: the oracle stays gated against the training ops by
  `crates/tritium-train/tests/reference_parity.rs`, so *"matches the oracle"* keeps meaning
  *"matches what the trainer emitted."*
- Per §4.3, any kernel change that would alter output bytes is a **versioned, announced** change
  requiring a new golden table — not a silent improvement.

## WS-F — §5: `thumbv8m` cross-compile

- No `thumbv8m` target config or CI lane exists today (`.cargo/config.toml`, workflows, `Cargo.toml`
  → nothing). Add the target, a `.cargo/config.toml` entry, and a build-only CI lane for
  `tritium-mcu`.
- This is toolchain work, not a rewrite: `tritium-mcu` is already
  `#![cfg_attr(not(test), no_std)]` + `#![forbid(unsafe_code)]` with a bump `Arena`
  (`crates/tritium-mcu/src/lib.rs:20-21,44`). WS-A's LUT must stay `no_std`.
- **Acceptance:** LamQuant has a Pico 2 and a working on-silicon lossless bench and offered to
  validate the day it cross-compiles. Take them up on it — on-silicon validation by LamQuant is the
  acceptance step for this workstream, not a Tritium-side simulation.

## WS-G — Two defects found during exploration

- **De-duplicate** `softplus` / `sigmoid` / `silu`: one definition (in `tritium-core` once WS-A
  lands), consumed by `qwen35_deltanet.rs:670-684` and `onnx_op.rs:1345-1356`. Two copies of a
  numeric kernel whose only purpose is cross-backend agreement is a latent parity bug.
- **Document the real guarantee.** Current ONNX↔native DeltaNet agreement rests on both sides
  calling the same libm `exp`/`ln_1p`. That is not cross-platform bit-identity, and no test asserts
  it. Either add the assertion or state the caveat — do not leave it implied.

### Why "once WS-A lands" is load-bearing, not scheduling (verified 2026-08-26)

The duplication is confirmed — `sigmoid`/`silu`/`softplus` are character-for-character identical
across the two files. But **neither obvious destination is safe today**, so the de-dup must not be
done eagerly:

- **`tritium-core` would break the guarantee it exists to provide.** The crate is
  `no_std`-able, dependency-free, and today contains **zero transcendentals** — verified by grep for
  `.exp()` / `.ln()` / `.sqrt()` / `ln_1p` across `crates/tritium-core/src/*.rs`, which returns
  nothing. That is not incidental: it is precisely the property `crates/tritium-mcu/src/lib.rs:10-16`
  cites for CPU↔MCU byte-identity (*"only `+ − ×` and integer rounding — no `libm`
  transcendentals"*). Moving `value.exp().ln_1p()` there would introduce the first libm dependence
  into the crate whose whole claim is the absence of one, and break `no_std` besides.
- **`tritium-nn` would need a new dependency edge.** `tritium-onnx` does depend on `tritium-nn`, but
  only behind the `qwen-package` feature; the ONNX custom ops live behind `onnx`, which does not
  include it. Sharing through `tritium-nn` means adding it to `onnx` — a heavy dependency for a
  crate that deliberately keeps the default build at *zero* external deps.

So WS-A's split numeric contract is the actual prerequisite: once `softplus` has an
integer-LUT/exact form for the MCU tier, the shared definition can live in `tritium-core` **without**
a transcendental, and the de-dup becomes free. Doing it before then trades a latent parity bug for a
broken byte-identity claim.

**Interim, and cheap:** pin the current agreement with golden vectors rather than leaving it
implied — one checked-in table of `(input, expected_bits)` asserted from *both* crates. That
enforces the duplication's only purpose without any dependency change, and converts a silent drift
into a failing test. Do this now; delete it when WS-A lands and the copies collapse.

### Interim DONE (2026-08-26, merged as PR #18)

`tritium_testkit::DELTANET_ACTIVATION_VECTORS` — 12 inputs covering both `softplus` branches, the
`> 20.0` boundary, the sign change and both saturating tails — asserted from `tritium-nn`
(`activation_parity`) and `tritium-onnx` (`deltanet_activation_parity`). Bit patterns, not
epsilons, so a divergence cannot hide under a tolerance.

**The gate was shown to have teeth, not assumed to.** Rewriting the ONNX sigmoid from `1/(1+e^-x)`
to the *algebraically identical* `e/(1+e)` fails it:

```
sigmoid(-30) = 0x29d2b706, expected 0x29d2b707
```

One ULP, from a change that reads as pure cleanup — which is exactly the silent parity break this
exists to stop.

Two scope facts recorded in the module rather than left implied:

- These bits are **not** a cross-platform bit-identity claim. Both sides call the same libm, so both
  move together where `exp`/`ln_1p` differ. This catches drift *between the copies*, which is the
  real failure mode. (That is WS-G's second bullet, "document the real guarantee".)
- `softplus(19.9)` and `softplus(20.0)` both return their input exactly in f32 — `ln_1p(exp(x))` has
  already saturated by there, so the `> 20.0` branch is continuous. Pinned so moving the threshold
  shows up as a diff instead of silence.

Delete the table when WS-A supplies the exact/LUT form and the copies collapse into `tritium-core`.

## WS-H — §6 / §8 housekeeping

- Build only against what LamQuant marks **stable**: the op set, the §1 signal contract
  (21ch × 2,500, Q16 microvolt), FSQ levels `(2,3,5,8,16,32)` with per-channel selection, and the
  §3–4 packing/conformance requirements.
- **Hard-code nothing unstable** — no `LATENT_DIM=32`, no `LATENT_T=79`, no fixed channel widths or
  block counts. Every new op is shape-parameterised. If an implementation is forced toward an
  unstable constant, that is the signal §6 asks for: tell them to freeze it deliberately rather
  than discover it as a bug.
- `reference_fsq(levels: &[u32])` keeps its per-channel signature — they asked, and it is already
  the shape they need.
- Licence: Apache-2.0 → AGPL-3.0-or-later is fine in that direction. No action; recorded so nobody
  re-derives it.
- Offer a **git tag** when the codec surface stabilises; LamQuant pins by rev, not branch.

---

## Sequencing

1. **WS-A + WS-B decisions** — written and sent before any code. Their §7 says this alone unblocks
   their planning.
2. **WS-C corrections** — same document. They are currently planning on two false premises.
3. **WS-A** LUT + `reference_ssm_scan`; **WS-B** three reference ops.
4. **WS-E** vectors with declared tolerances (depends on 3).
5. **WS-D** converter — gated on the checkpoint LamQuant said they will pin.
6. **WS-F** cross-compile → LamQuant silicon validation.
7. **WS-G** de-duplication — independent, land any time.

## Consequences

- `tritium-core` grows from three reference ops to roughly eight, and takes on an integer LUT whose
  constants are frozen data. That is a deliberate widening of the "obviously correct ground truth"
  surface, and every addition needs a conformance vector or it does not belong there.
- The numeric contract becomes **two-tier and must be stated per leg** everywhere it appears. The
  cost of ambiguity here is a partner building a release gate on an assumption we did not hold.
- Deferring `Snake1d` means the decoder is not fully portable until LamQuant freezes it. That is
  the correct trade, and it is their §6 asking for it.
- WS-G touches a shipped Qwen3.5 path; the de-duplication must not move any DeltaNet output byte.

## Verification

- `cargo test -p tritium-core` — LUT error-bound and monotonicity property tests; the new reference
  ops.
- `cargo test -p tritium-testkit` — `generate_*`/`grade_*` round-trips, and the existing
  "grader rejects a perturbation" pattern (`codec_vectors.rs:257`) extended to every new vector.
- `cargo test -p tritium-mcu` — the executor drives the new vectors through the `Arena` and grades
  **bit-exact**; peak arena usage asserted as a stable, inspectable number.
- `cargo build -p tritium-mcu --target thumbv8m.main-none-eabihf` in CI; on-silicon validation by
  LamQuant on a Pico 2.
- Round-trip: `state_dict → write_codec_bundle → read_codec_bundle` reproduces every field, and the
  file's blake3 equals the digest the converter reported **without parsing the file**.
- `crates/tritium-train/tests/reference_parity.rs` stays green, preserving the transitive
  oracle⟷trainer argument.
- WS-G regression: DeltaNet outputs byte-identical before and after de-duplication.
- Full gate before each commit: `cargo fmt --check`,
  `cargo test --workspace --exclude tritium-py`,
  `cargo clippy --workspace --all-targets -- -D warnings`.
