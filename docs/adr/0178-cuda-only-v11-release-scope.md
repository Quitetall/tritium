# ADR 0178 — Scope v1.1 release gates to CUDA; defer Metal, ROCm and MCU

Status: **ACCEPTED** (decided 2026-11-19; recorded 2026-12-09)

> **Amended 2026-12-09 ([Amendment 1](#amendment-1--receipts-record-the-release-scope-2026-12-09)):**
> backend and performance receipts move to schema v2, which records the release scope, and
> the scope moves into one module, `scripts/_release_scope.py`. This supersedes D5's
> "No schema bump" bullet, the matching rejected alternative and the file names in D4 step 3.
> The text below is unchanged.

- **Decider:** Brian Lam
- **Decision date:** 2026-11-19. **Recorded:** 2026-12-09, from the owner decision noted in
  [`docs/ROADMAP.md`](../ROADMAP.md) ("Scope decision", refreshed 2026-12-03).
- **Amends:** [ADR 0033](./0033-v11-full-public-release.md) §6 (declared backends), §8
  (browser smoke in the five-minute tier) and the v1.1 release-gate boxes for native
  backends and browser WebGPU; [plan 0044](../plans/0044-v11-full-public-release.md) fixed
  decisions and acceptance matrix; plans
  [0049](../plans/0049-portable-training-manifest.md),
  [0050](../plans/0050-web-training-session.md),
  [0051](../plans/0051-onnx-packaging-colab.md),
  [0052](../plans/0052-hardened-serving-deployment.md),
  [0053](../plans/0053-zoo-community-release.md) and
  [0058](../plans/0058-browser-full-model-assets.md), and proposed
  [ADR 0086](./0086-browser-segmented-training-assets.md), where they require
  deferred-backend evidence; the release-gate policy in `scripts/release-evidence-status.py`
  and the receipt verifiers it calls.
- **Relates:** [ADR 0009](./0009-v070-backend-breadth.md) (backend breadth),
  [ADR 0011](./0011-v090-hardening.md) (fenced GPU validation),
  [ADR 0030](./0030-ternary-codec-substrate.md) and [ADR 0039](./0039-lamquant-codec-port.md)
  (MCU legs).

> **Claim boundary.** This ADR narrows what v1.1 must prove. It proves nothing itself: no
> gate turns green because of it, and no backend gains or loses a support claim beyond what
> its receipts already show. It deletes no code, crate, feature, CI job or evidence. CPU and
> CUDA gates keep every threshold, receipt and independence rule they had.

## Context

ADR 0033 §6 requires CPU, CUDA, ROCm, Metal, native wgpu, WASI/WASM and MCU to pass the same
versioned semantic vectors on actual targets, and Chrome, Firefox and Safari to prove real
WebGPU training. It states that failure on any declared backend blocks v1.1 until the ADR is
explicitly amended. Plan 0044 repeats the list as a fixed decision and counts skipped or
zero-test hardware lanes as failures.

On 2026-11-19 the owner limited the current release to CUDA only: Metal, ROCm, MCU and the
other backends return later. This is a scope decision. Hardware explains the three backends
it names: the release loop has one accelerator, a shared RTX 4090, and no Apple-silicon Metal
device, AMD GPU with ROCm or MCU board; Safari WebGPU needs physical macOS. The Metal and
ROCm conformance runs recorded in ADR 0011 (Apple M1 at `v0.6.9`, AMD MI300X at `v0.7.0`)
were one-off fenced sessions on hardware outside the release loop, and they predate the v1.1
schemas.

Hardware does not explain the rest. Native wgpu runs on the RTX 4090's Vulkan adapter (plan
0049), the WASI/WASM target already passes all 117 cases under wasmtime (plan 0049), and
Chrome and Firefox WebGPU traces exist for source `7523eb94` (`docs/release-candidate.md`).
They are deferred because the owner scoped the release to CUDA and said the other backends
return later, not because the loop cannot run them. They are the cheapest to bring back
(D4), and the owner may narrow D2 to the three named backends (see Open question).

Until this decision is recorded and the release tooling follows it, v1.1 cannot pass its own
gates.

### Where deferred-backend evidence was required (`main` at `f19fa8e9`)

| Location | Requirement | Handling |
|---|---|---|
| ADR 0033 §6 and release-gate box 4 | `TrainingOpManifestV2` on seven native targets, actual hardware | D1, D2; amendment banner |
| ADR 0033 release-gate box 6, §8 five-minute tier | Chrome, Firefox and Safari WebGPU; browser smoke | D2; amendment banner |
| Plan 0044 fixed decisions, "Portable and browser training" matrix | same seven targets plus three browsers | amendment banner |
| Plan 0049 slices 4–6, evidence refresh | ROCm, Metal, wgpu adapters; WASI and MCU constrained targets; seven-target receipts | amendment banner |
| Plan 0050 physical browser lanes | ordered Chrome, Firefox, Safari receipts | amendment banner |
| Plan 0051 slice 4 | ROCm/Metal capability labels where artifacts exist; skipped lanes fail | amendment banner |
| Plan 0052 remaining v1.1 qualification (three lists) | every declared or physical native backend; Chrome/Firefox/Safari training, lifecycle and fault matrix | amendment banner |
| Plan 0053 browser admission | physical Chrome, Firefox and Safari identities for `browser-conformance` | amendment banner |
| Plan 0058 step 9, proposed ADR 0086 | physical Chrome, Firefox and macOS Safari lanes | amendment banners |
| `docs/release-candidate.md` gate-status table and blocker grouping | `native-backends` needs AMD, Apple and an MCU board; `browser` needs three lanes including Safari | rows rewritten to the D5 policy |
| `release/compatibility-v1.1.json` | `non-nvidia-gpu-backend`, `chrome-webgpu`, `firefox-webgpu`, `safari-webgpu` pending on physical receipts | blocker text records the deferral; rows stay non-qualified |
| `scripts/release-evidence-status.py` `GATES` | `native-backends` (`backend-manifest`, `performance`) and `browser` (`browser-conformance`) | D5 |
| `scripts/verify-training-backend-receipt.py`, `verify-training-performance-receipt.py`, `qualify-training-backends.py`, `qualify-training-performance.py` | `FAMILIES` fixed at `cpu, cuda, rocm, metal, wgpu, wasi, mcu`, all mandatory | D5 |
| `scripts/qualify-independent-review.py` | pre-review registry must hold every known kind, so `browser-conformance` too | D5 |
| `scripts/verify-browser-training-receipt.py`, `qualify-browser-training.py` | `ENGINES` fixed at `chrome, firefox, safari` | unchanged: applies only when a browser receipt is registered (D5) |
| `.github/workflows/ci.yml`, `.githooks/pre-push` | `metal`, `rocm`, `wgpu`, `wasm` lanes; thumbv7em `no_std` check; ROCm/Metal/wgpu clippy legs | follow-up F1 (decided 2026-12-13, below) |

None of the CI items is release evidence. `ci-required` aggregates no hardware lane: the
`metal` job runs only on `main` and on dispatch and self-skips without a Metal device, `rocm`
and `wgpu` run only on dispatch, and the required jobs that touch deferred backends
(`gpu-feature-check`, the thumbv7em check in `cpu-only-green`, `wasm`) are compile or host
checks.

## Decision

### D1. v1.1 declares two backends: CPU and CUDA

- **CUDA** is the only accelerator backend v1.1 qualifies. Every CUDA gate is unchanged.
- **CPU** stays declared as the reference path: the native CPU backend, the plan 0049 CPU
  reference adapter, the CPU wheels, ONNX Runtime CPU and the CPU OCI image. CPU remains the
  conformance oracle that CUDA results are compared against.
- Wherever ADR 0033, plan 0044 or a child plan says "every declared backend", "every
  inference backend" or "all-backend", read: CPU and CUDA. A skipped, zero-test or emulated
  lane on a declared backend still fails.

### D2. Deferred backends do not gate v1.1

Deferred by name in the owner decision:

- **Apple Metal:** `tritium-metal`, the wgpu Metal HAL path, and Safari WebGPU (Metal on
  physical macOS).
- **AMD ROCm:** `tritium-rocm` and any ROCm wheel.
- **MCU:** `tritium-mcu` and physical or emulated microcontroller runs, including the MCU legs
  of ADR 0030 and ADR 0039.

Also deferred, because the scope is CUDA only and "other backends return later", although the
release loop can run them (see Context):

- **native wgpu/Vulkan** (`tritium-wgpu`) as a training or inference backend;
- **WASI/WASM** semantic lanes (`tritium-wasm`, the plan 0049 constrained target);
- **browser WebGPU training** in Chrome and Firefox (plan 0050's physical lanes) and the
  browser leg of the five-minute tier.

For v1.1, a deferred backend needs no physical, emulated or compile-only evidence, makes no
support claim, and keeps its compatibility rows non-qualified. Its absence is a scope fact,
not a failure and not a pass; reports must not show it as green. The `@tritium-ai/web` archive
and the Node 22 row are packaging, not backend evidence, and are unchanged; the package must
not claim WebGPU training support without the receipts this ADR defers.

### D3. What stays

- **Code and CI.** No backend crate, feature, kernel or CI job is deleted or disabled. The
  compile-only and host checks (`gpu-feature-check` legs, the thumbv7em `no_std` foundation
  check, the `wasm` lane) keep running as code-health checks. They were never release
  evidence and do not become evidence now.
- **Schemas.** `TrainingOpManifestV2`, the vector corpora, receipt formats, receipt schema
  strings and the backend trait stay backend-neutral. A deferred backend returns without a
  schema change.
- **Historical evidence.** The ADR 0011 Metal, ROCm, wgpu and WASM runs remain historical
  records of their tags. They are not v1.1 evidence.
- **Platform wheels.** The packages gate still binds three CPU wheels (Linux x86_64, macOS
  arm64, Windows x86_64). These are CPU reference paths built on hosted runners, not Metal.

### D4. How a deferred backend comes back

A deferred backend rejoins a release only through a new ADR or an amendment to this one. That
record must name:

1. the target release, and hardware the owner or CI can reach for repeated runs: for Metal, a
   physical Apple-silicon host (the GitHub-hosted `macos-14` runner may expose only a
   paravirtual Metal device, and the `metal` CI lane self-skips without one, so a run there
   counts only if it records a physical device identity); for ROCm or wgpu, a registered
   self-hosted runner; for MCU, a board; or a fenced-session pattern like ADR 0011's
   amendment;
2. the evidence lane that runs on the current head, after its bit-rot is fixed;
3. the backend's return to the declared set in the release tooling: its family appended to
   `FAMILIES` in the backend and performance verifiers, or, for the browser lane, the
   `browser` gate restored in `GATES` (D5);
4. the receipts it must produce: the full frozen vector corpus on actual hardware with
   physical device identity, its performance tier, and its compatibility rows.

A returning backend meets the same semantic-vector, receipt and independence rules as CUDA.
Deferral never lowers that bar.

### D5. Release tooling follows the declared set

The gate policy is code, so the decision is applied there, not only in prose:

- **`scripts/release-evidence-status.py`.** The `browser` gate is removed from `GATES`.
  `browser-conformance` stays in `KNOWN_KINDS`: a registered browser receipt is still
  validated in full against the three-engine verifier, but no gate requires it.
  `native-backends` still requires `backend-manifest`, `cuda-training` and `performance`.
- **Backend and performance verifiers.** `FAMILIES = ("cpu", "cuda")` in
  `verify-training-backend-receipt.py` and `verify-training-performance-receipt.py`; the
  qualify scripts take the tuple from them. The deferred families keep their identity rules
  (`BACKEND_PREFIXES`, listed as `DEFERRED_FAMILIES`), so a returning backend rejoins the
  tuple. Every per-family check is unchanged: frozen corpus, physical device identity,
  no emulation, CPU first as the performance reference.
- **No schema bump.** The receipt format and schema strings do not change. A receipt binds
  its source revision and candidate, and the verifiers at that revision define which
  families it must cover, the same way `GATES` does. A seven-family receipt from before this
  change could not be reused anyway, because it binds another revision.
- **`scripts/qualify-independent-review.py`.** The pre-review registry must hold every gated
  kind once. A known kind that no gate requires may appear at most once; it is still
  validated and reviewed.

Regression tests pin the declared families, the gate set and the optional browser kind.

## Open question

The owner decision names Metal, ROCm and MCU and says "CUDA only; other backends return
later". This ADR reads that as deferring native wgpu, WASI/WASM and Chrome/Firefox WebGPU too
(D2). The owner should confirm that reading. If any of them should stay in v1.1, an
amendment restores it under D4; `docs/ROADMAP.md` lists this among the owner decisions.

## Follow-ups (not done in this change)

- **F1. CI lanes.** Decided 2026-12-13; see the note below.
- **F2. Backend code.** `tritium-metal`, `tritium-rocm`, `tritium-mcu`, `tritium-wgpu`,
  `tritium-wasm`, the HIP and MSL kernels, their workspace membership and `deny.toml`
  entries. Keeping or archiving them is a separate decision.
- **F3. Compatibility rows.** Decide whether the deferred rows move from `pending` to
  `unsupported` with `TRITIUM_UNSUPPORTED_*_V1_1` diagnostics that the code actually emits,
  as the ROCm and Metal wheel rows already do.
- **F4. User-facing docs.** README, the book (`backends.md`, `introduction.md`,
  `architecture.md`), `docs/STABILITY.md` tier 3 and `okf/` still describe all-backend
  parity. Update them to the CPU and CUDA scope before v1.1 ships.

### Follow-up F1 decided 2026-12-13

The owner decided that deferred-backend lanes stop running on promotion pull requests into
green. They keep their jobs and code and run only on `workflow_dispatch`. Compile-only clippy
legs keep running. Nothing was deleted. F2 to F4 stay open.

| Lane | Old trigger | New status |
|---|---|---|
| `metal` (macos-14 conformance) | promotion PR into green and dispatch; not in `ci-required` | dispatch-only |
| `wasm` (wasm32-wasip1 conformance) | promotion PR into green and dispatch; in `ci-required` | dispatch-only; removed from `ci-required` |
| `rocm` (self-hosted) | dispatch-only | unchanged, dispatch-only |
| `wgpu` (self-hosted) | dispatch-only | unchanged, dispatch-only |
| `gpu-feature-check` ROCm, Metal and wgpu clippy legs | promotion PR and dispatch; required | kept (compile-only clippy) |
| `tritium-cli`/`tritium-benches` `rocm`, `metal`, `wgpu` clippy leg | promotion PR and dispatch; required | kept (compile-only clippy) |
| `.githooks/pre-push` clippy legs | pre-push | kept (compile-only clippy) |
| thumbv7em `no_std` check in `cpu-only-green` | promotion PR and dispatch; required | kept: a step inside a required job, pinned by `test_foundation_toolchain.py`; ambiguous, left running for the owner to confirm |

`ci-required` no longer lists `wasm`. No remaining job `needs:` a dispatch-only lane.

## Consequences

- The v1.1 backend gates can be met with hardware the release loop owns: `native-backends`
  needs physical CPU and RTX 4090 runs, and no gate requires browser evidence. The other
  gates are unchanged and remain open on their own evidence.
- The v1.1 claim narrows: no Apple, AMD, microcontroller or browser training support. ADR
  0033's "whole-Tape semantic parity on every inference backend" now means CPU and CUDA.
- Deferred backends can rot. The compile-only CI legs catch API drift, not numerical drift;
  the first returning run must expect repair work.
- Plan 0050's browser work stays in the tree with its structural receipts. It is not wasted,
  but it is not on the v1.1 path.

## Rejected alternatives

- **Keep the gates and wait for hardware.** Blocks v1.1 indefinitely on hardware the owner
  has chosen not to buy or rent.
- **Accept compile-only, emulated or historical runs as evidence.** ADR 0033 forbids
  relabeling a failed or missing lane green, and AGENTS.md rule 5 bounds claims by evidence.
- **Delete the deferred backends now.** Irreversible, and the decision is a deferral.
- **Edit ADR 0033 and the plans in place.** Their gates are frozen records; the repository
  convention is a dated amendment that leaves the original text intact.
- **Bump the backend and performance receipt schemas.** Adds a second reader and changes no
  check, because receipts are already bound to the revision whose policy applies (D5).

## Rollback

Supersede this ADR with a later amendment, then revert everything its change touched:

- the amendment banners on ADR 0033 and ADR 0086 and on plans 0044, 0049, 0050, 0051, 0052,
  0053 and 0058;
- the four `blocker` strings in `release/compatibility-v1.1.json`, then regenerate
  `docs/compatibility.md` with `scripts/generate-compatibility.py`;
- the ROADMAP "Next", "Scope decision" and owner-decision text;
- the gate-status table, gate count and blocker grouping in `docs/release-candidate.md`;
- the D5 tooling and its tests: restore the `browser` gate, the seven-family `FAMILIES`
  tuples, the "all seven" messages and the every-known-kind rule in
  `qualify-independent-review.py`.

All of it is in the one commit that introduced this ADR, so reverting that commit restores
the previous state. No receipt format or schema string changed, so no stored receipt needs
migration.

## Amendment 1 — receipts record the release scope (2026-12-09)

D5 applied the scope by editing `FAMILIES` in both verifiers and kept the schema strings.
That left three problems:

1. **One schema string, two meanings.** `tritium.training-backend-qualification.v1` and
   `tritium.training-performance-qualification.v1` meant "all seven families" before D5 and
   "CPU and CUDA" after it. A receipt did not say which rule it was produced under, so a
   reader needed the verifier at the receipt's revision to tell a scoped receipt from a
   truncated one.
2. **Old receipts stopped verifying.** A seven-family v1 receipt that passed before D5
   failed the current verifiers on its family count, although it proves more than v1.1
   asks.
3. **The scope lived in three places:** the `FAMILIES` tuple in each verifier and the
   `GATES` list. The report did not list the deferred lanes at all.

**Amended decision:**

- **One source of truth.** `scripts/_release_scope.py` holds the scope:
  `DECLARED_FAMILIES = ("cpu", "cuda")` out of the seven `BACKEND_FAMILIES`,
  `DECLARED_ENGINES = ()` out of the three `BROWSER_ENGINES`, and `DECISION = "ADR 0178"`.
  The backend and performance verifiers, their qualify scripts and `GATES` in
  `release-evidence-status.py` read it, and through `GATES` so does
  `qualify-independent-review.py`. The module rejects a scope the verifiers cannot enforce:
  CPU must come first, families must be known and in order, and the browser engines return
  together, because the browser receipt has no scoped form.
- **Schema v2 records the scope.** The qualify scripts write
  `tritium.training-backend-qualification.v2` and
  `tritium.training-performance-qualification.v2`. Each adds one field,
  `scope = {"decision", "families", "deferred_families"}`, and lists bundles or measurements
  for exactly `families`. A v2 receipt verifies only if its scope equals the declared
  scope. Every per-family check is unchanged.
- **v1 keeps its meaning.** A v1 receipt must still carry all seven families in order and
  verifies exactly as it did before this ADR. It proves a superset of any declared scope,
  so it still satisfies its evidence kind. A performance receipt must measure the same
  bundles as its backend-manifest parent, so v1 and v2 receipts cannot be paired.
- **Deferred lanes are reported as deferred.** The gate report adds a `deferred` list. The
  text report prints one `DEFERRED` line per lane, ending
  `deferred (ADR 0178): rocm,metal,wgpu,wasi,mcu` for `native-backends` and
  `deferred (ADR 0178): chrome,firefox,safari` for `browser`. Deferred lanes are not gate
  rows, so they never show as `MISSING` and never count toward `ready`. `GATES` includes
  the `browser` gate only when the scope declares the browser engines. The report keeps
  `tritium.release-gate-report.v1`: the added field changes no existing field.
- **Returning a backend (replaces D4 step 3).** Add the family to `DECLARED_FAMILIES`, or
  set `DECLARED_ENGINES = BROWSER_ENGINES` for the browser lane, in the same change as the
  ADR that brings it back. No schema changes. A v2 receipt produced under the old scope
  stops satisfying the new one.

D3 still holds: a deferred backend returns without a schema change, because v2 takes its
family list from the scope. The browser receipt stays
`tritium.browser-training-qualification.v1`; bringing back only some engines (for example
Chrome and Firefox without Safari) would first need a scoped browser schema.

The owner restated the scope on 2026-12-09 as "CUDA only for now".

Rollback: revert the commit that added this amendment. D5 then applies as first recorded,
and v2 receipts stop verifying.
