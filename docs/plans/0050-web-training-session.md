# 0050 — Compiled browser training session

> **Amended by [ADR 0178](../adr/0178-cuda-only-v11-release-scope.md) (decided 2026-11-19, recorded 2026-12-09):**
> browser WebGPU training is deferred from v1.1. The physical Chrome, Firefox and Safari lanes
> below no longer block v1.1, and the package must not claim WebGPU training support without
> them. No release gate requires `browser-conformance` any more; the browser verifier still
> requires all three engines when a receipt is registered. The text below is unchanged.

Status: **IN PROGRESS** (2026-07-20)

- **Decision:** [ADR 0033](../adr/0033-v11-full-public-release.md)
- **Parent:** [plan 0044](./0044-v11-full-public-release.md)
- **Dependency:** [plan 0049](./0049-portable-training-manifest.md) — schema and
  vectors frozen; native backend parity continues in parallel
- **Package:** `@tritium-ai/web` (local archive only until publication is
  explicitly authorized)

## Goal

Ship a strict-TypeScript browser product that executes a compiled ternary
training recipe through current frozen `TrainingOpManifestV2`. WebGPU is the
accelerated implementation; deterministic WASM is a separately receipted
fallback. Neither path exposes an arbitrary JavaScript autograd graph.

The public lifecycle is:

```typescript
const session = await tritium.prepareTraining(model, config);
const result = await session.forward(batch);
await session.backward(result.loss);
await session.step();
const checkpoint = await session.checkpoint();
await session.resume(checkpoint);
const artifact = await session.export();
```

## Frozen public contracts

Add `packages/tritium-web` with these exported, schema-versioned types:

- `TrainingRecipeV1`, `TrainingBatchV1`, `TrainingResultV1` and
  `TrainingErrorV1`;
- `WebTrainingConfigV1`, including explicit backend policy, memory ceiling,
  deterministic seed and capability requirements;
- `WebTrainingCapabilitiesV1` and `WebTrainingReceiptV1`, carrying the exact
  manifest/vector digests, implementation/build identity, browser adapter and
  physical GPU identity when disclosed;
- `WebTrainingSession`, with `forward`, `backward`, `step`, `checkpoint`,
  `resume`, `export`, `dispose` and read-only `capabilities`;
- `prepareTraining(model, config)` and `inspectWebArtifact(source)`.

Unknown fields, versions, operation IDs, dtypes and artifact formats fail
closed. `backend: "webgpu"` never falls back. `backend: "auto"` may select
WASM only when `allowWasmFallback` is true, and the resulting receipt must say
`wasm-fallback` rather than `webgpu`.

Session calls form a checked state machine:

```text
prepared -> forward-complete -> backward-complete -> stepped -> prepared
    |              |                  |
    +---------- checkpoint/resume/export ---------+
```

Invalid ordering is a typed error and cannot mutate model or optimizer state.
`dispose` is idempotent and terminal.

## Slice 1 — reproducible package and schema mirror

Status: **DONE** — `@tritium-ai/web` follows the workspace release version
(currently `1.1.0-rc.2`) and is a private local-RC package
with an exact lockfile, strict TypeScript 7 check, deterministic browser ESM
bundle, fail-closed manifest tests, BLAKE3-bound manifest/vector identities,
license/notice payloads and a clean-directory archive import. Publication
remains disabled.

Create the package without a repository-relative runtime dependency:

- `packages/tritium-web/package.json`, strict `tsconfig` files and deterministic
  ESM build;
- generated copies of the canonical manifest, vector digest and shared public
  schemas, plus a generator that refuses drift from `spec/training/v2`;
- package exports for browser ESM, types and the WASM asset;
- tests for exact Rust/Python/TypeScript fixture parity and unknown-schema
  rejection.

`npm pack` must exclude sources, fixtures not required at runtime, temporary
receipts and absolute paths. The archive is inspected before installation.

Gate:

```bash
npm --prefix packages/tritium-web ci
npm --prefix packages/tritium-web run check
npm --prefix packages/tritium-web pack --dry-run
```

## Slice 2 — deterministic WASM controller

Status: **IN PROGRESS** — `tritium-wasm` now builds as an actual
`wasm32-unknown-unknown` cdylib, the local npm archive bundles the bindgen guest,
and Node instantiation executes all 36 operations / 117 canonical cases twice
with zero failures under the guest's 64 MiB caller-buffer ceiling. The receipt
binds the exact guest bytes, embedded manifest/vector identities, deterministic
normalized execution digest and linker-enforced 192 MiB linear-memory maximum.
The guest now exposes a strict V1 request/response ABI using exact f32 bit
patterns, canonical request/output digests, structured stable errors and
pre-mutation output preservation. Its JSON transport is capped at 8 MiB, its
caller buffers at 64 MiB, and V1 `u64` fields are JavaScript-safe integers;
the JavaScript boundary maps release-profile guest aborts to `guest_trap`.
The wrapper limits itself to JSON serialization/size checks, validates success
receipts by recomputing canonical request/output digests, and leaves semantic
request validation plus stable error identity to Rust.
Typed lifecycle compilers now derive canonical checkpoint/resume layouts for
all five optimizers and strict SALT V2 export/reload requests, with exact-state
round trips through the admitted guest. A bounded lifecycle state owner copies
optimizer planes and commits and resumes only after canonical guest success; a
separate boundary admits caller-supplied SALT packages through strict reload.
The canonical corpus now generates the 32-operation / 59-execution role
registry used to compile immutable typed-array stores into exact forward, VJP
and optimizer-step portable requests. The package gate rejects registry drift,
unknown buffers, role drift, dtype/shape mismatches and malformed compiled
plans before guest entry. It remains explicitly `wasm-fallback`; session-owned
forward/VJP/optimizer execution now uses one admitted guest without per-dispatch
guest rehashing. A canonical 64 MiB-bounded `TRWEBP1` container initializes
root parameter and optimizer-state owners with BLAKE3 integrity and exact
little-endian lanes; aliases, gradients, activations and loss seeds are derived
from the compiled plan. Same-kind optimizer groups now checkpoint through
canonical plan-0049 bytes and resume atomically into fresh sessions with exact
step/plane recovery. Structural compilation, mixed-optimizer admission and
static portable buffer/request/lifecycle capacity checks fail before guest
creation. Lower-level schedule/lifecycle compiler failures normalize to the
stable session error surface. Receipts now carry planner-accounted phase peaks.
Forward, backward, step, checkpoint, resume and export accept an optional
`AbortSignal`; pre-dispatch and
cooperative in-flight cancellation return an identity-bound recoverable
failure receipt without advancing state. Adapters must commit cancellation
atomically and reject other recoverable typed errors before mutation. Typed
device loss during validation, preparation or a prepared
operation returns a nonrecoverable failure receipt, clears the active result,
makes the session terminal and disposes allocated adapter state exactly once.
Unknown failures or malformed post-dispatch results fail closed the same way.
Explicit disposal terminalizes before cleanup and permits only cleanup retry
after failure.
These structural receipts are not substitutes for the still-open physical
browser memory and device-loss evidence.
All 32 non-lifecycle operations now receive allocation-free canonical ABI,
forward-shape, attribute-domain and worst-case scratch validation before any
adapter allocation. Physical Chrome/Firefox runs remain open.

Compile `tritium-spec`, the bounded portable executor and SALT V2 strict reader
to `wasm32-unknown-unknown`. JavaScript owns only lifecycle orchestration and
typed-array views; Rust owns validation, request digests, execution semantics,
checkpoint encoding and package admission.

- Use a declared linear-memory ceiling and checked allocation before mutation.
- Do not read wall-clock, random globals, filesystem state or network state
  during execution.
- Seeded stochastic estimators receive the recipe seed explicitly.
- Repeated executions of every bounded vector produce byte-identical outputs,
  checkpoints, artifacts and receipts.
- Oversized shapes and memory growth return typed capacity errors.

The WASM lane executes the complete manifest at bounded shapes in Node and in
each release browser. It remains a fallback identity and cannot satisfy a
WebGPU gate.

## Slice 3 — compiled session and artifact lifecycle

Status: **IN PROGRESS** — the strict public types, fail-closed adapter boundary,
backend/fallback policy, manifest coverage validation, immutable capability
snapshot, receipt/memory validation, serialized state machine, failure-stable
transitions, checkpoint/resume/export byte isolation and idempotent terminal
dispose are implemented and tested. Recipes now compile before `adapter.prepare`
may allocate into an immutable operation schedule and 16-byte-aligned static
buffer plan; tensor ownership, tied-parameter allocation, exact batch staging,
safe-integer byte accounting, preparation peak ceilings, and one-gradient /
one-optimizer ownership for each tied-parameter group fail closed.
The adapter boundary now separates allocation-free, non-mutating, non-retaining
structural/subset validation from persistent preparation; preparation may
allocate decoded state but may not mutate or retain its inputs. The complete
32-operation geometry/attribute catalog is checked against every canonical
forward/step success, output-shape drift and bounded attribute failures.
Preparation peak accounting includes the isolated validation and preparation
payloads. The compiler now derives the reachable reverse-mode VJP schedule from
the single declared loss, assigns canonical backend roles to saved inputs and
cotangents, reserves the loss seed, marks declared gradients for clearing at
each backward boundary, and emits deterministic `graph.add` fan-in reductions
into each tied parameter owner's sole gradient buffer. Generated canonical
bindings now lower every frozen forward, VJP, fan-in and optimizer step into a
typed portable dispatch with copied inputs and explicit output buffer IDs.
The bundled fallback now owns decoded buffers, stages checked batches, executes
that schedule through one prepared guest, resets reverse seeds, commits each
guest dispatch only after validated success and commits multi-group optimizer
steps atomically. Default `backend: "wasm"` and admitted `auto` fallback select
it without caller adapter wiring. Checkpoint and resume use canonical WASM
transactions directly; candidate planes and step commit only after every
returned plane validates. The built-in adapter now derives canonical B3 SALT V2
packages from the current owned parameters at every `graph.salt_ste` export
site, fits one to three additive planes using stored f16 group128 scales, and
passes the resulting bytes twice through the strict Rust reader/writer over a
direct binary WASM boundary before release. The compiled plan accounts the
package, fit scratch, doubled semantic storage, six simultaneous package
copies, a fixed metadata margin and returned artifacts in
`exportPackageBytes`, `exportPeakBytes` and the session peak. Required exports
fail before adapter allocation when no
target exists, a row boundary cannot share canonical group128 scales, the
plane count exceeds the SALT V2 container, or the exact package exceeds 8 MiB.
Physical WebGPU device-loss injection remains open; the public transaction and
failure-receipt contract is complete.

Compile a `TrainingRecipeV1` into an immutable operation schedule, buffer plan
and optimizer-state layout. Preparation validates all roles, shapes, dtypes,
alias groups, memory ceilings and export targets before allocating device
state.

- Parameters, gradients, optimizer state and activations have explicit owners.
- Tied parameters occupy one allocation and receive one accumulated update.
- Forward/backward/step reuse prepared tensor owners; transient request
  snapshots and atomic candidate outputs remain capacity-bound.
- Checkpoint/resume uses the canonical plan-0049 lifecycle encoding.
- Export writes canonical SALT V2 bytes, admits them over a binary WASM
  boundary, proves the guest output equals the live-state artifact, and
  immediately strict-reloads those bytes again before returning.
- Certified cancellation leaves the session reusable from its last complete
  step. Device loss, unknown post-dispatch failure, and malformed results make
  it terminal with a typed receipt; partial state is never presented as
  committed.

Reference tests compare every lifecycle transition and final artifact byte for
byte with the CPU adapter.

## Slice 4 — complete WebGPU backend

Status: **IN PROGRESS** — the npm archive now embeds a curated portable-training
candidate set copied byte-for-byte from `tritium-wgpu`, and binds those bytes
plus a candidate 32-operation module-dependency index into one SHA-256 identity.
Generation fails on manifest drift or missing candidate modules. The native
inference-only `mpgemm.wgsl` is intentionally outside this training candidate
set. A generated, schema-versioned catalog now freezes all 59 execution forms,
including ordered stages, native pointwise selectors, entry points, dispatch
geometry and repeated-stage policy. The browser bundle derives immutable
binding declarations and workgroup sizes from the exact bundled WGSL and
generation rejects missing modules or entry points. Native `tritium-wgpu`
consumes the same catalog for pointwise selector selection and compiles every
unique catalog module/entry-point pair on the selected physical adapter before
running all 117 portable-training vectors. A low-level resident runtime now
admits declared WebGPU limits, compiles
catalog pipelines, allocates zero-offset GPU buffers per root tensor owner,
uses a device-aligned uniform arena, caches bind groups and submits multi-stage
transactions without mapping or readback. It now owns declared auxiliary
constant/scratch resources and checked resident-to-resident copies in the same
submission as dependent compute, enabling specialized kernel packing without
CPU tensor staging. Only its explicit `read` boundary
creates and maps a staging buffer; device loss invalidates dispatch. Generated
The plan-level resident schedule now owns operation-to-uniform/binding lowering
for all 34 pointwise forms plus SALT, FSQ, embedding, RoPE, column concat,
convolutions, attention and softmax cross entropy forward/VJP forms. It packs immutable auxiliary constants and bounded
scratch resources once, then emits fresh uniform snapshots and resident binding
transactions without exposing packing details to session callers. Compilation
captures the caller plan once and admits the plan peak, auxiliary resources,
uniform arena and zero binding against an explicit `maxPeakBytes` ceiling before
materializing constants. Softmax cross
entropy and sparse top-k knowledge-distillation VJPs consume scalar cotangents
through resident storage in both native and browser WGSL. This covers all 54
graph/loss catalog forms plus transactional SGD, AdamW, cautious AdamW, int8
AdamW and Muon (all 59 catalog forms).
Optimizer transactions require a positive runtime step,
compute into auxiliary candidates, then commit into live owners only after all
compute dispatches complete in the same submission. Compact int8 AdamW state is
unpacked into widened candidate storage before its unchanged eight-stage math,
then repacked four codes per word for padded, tail-safe state commits. Cautious AdamW resets its
atomic alignment count in that submission; Muon snapshots mutable inputs into
candidates before its in-place kernel. Convolution
and attention VJPs clear resident accumulation outputs through budgeted zero-buffer
copies before dispatch. An explicit `createWebGpuTrainingAdapter(device, options)`
boundary now connects an already-authorized device to the checked session. It
uploads admitted batch roots, issues one command buffer for the complete
graph/loss phase, one for the complete reverse phase (including same-submission
gradient clears), and one transactional optimizer command buffer when no
cancellation signal is supplied. Signalled optimizer execution separates
candidate compute from the final commit command buffer. Only the
scalar loss crosses back to the host during the training loop. Checkpoint/resume
and SALT export now snapshot only at their explicit readback boundaries, use the
canonical Rust/WASM codecs, compare live and guest artifact bytes, and atomically
install capacity-bound candidate owners. All five optimizer layouts match
portable WASM checkpoint bytes; cooperative lifecycle cancellation leaves the
last committed state reusable. Compute-phase cancellation after GPU submission
now retains optimizer candidates until an uncancelled commit point, preserves
committed parameter/state owners byte-for-byte, and permits exact retry.
Transient batch, activation, result and gradient owners are logically rolled
back: they remain unreachable from the prior public state and retry must
deterministically reconstruct them before observation. Physical browser
execution remains open. With no explicit adapter, the checked
entry point now requests a high-performance device from `navigator.gpu`;
strict WebGPU mode fails closed, while auto mode may fall back only under its
explicit policy. Submitted phases await queue completion and race device loss before
issuing a success receipt; receipts include scheduled auxiliary, uniform, zero
binding and scalar-readback residency. The explicit factory transfers exclusive
device ownership to the adapter.

The generated-registry lowering derives exact registry roles, f32/u32 uniform
packing, stage-specific lengths, workgroups, resident bindings and operation
geometry from the compiled plan without tensor values. MSE and softmax cross
entropy VJPs read scalar cotangents from resident storage bindings instead of
requiring host scalar readback. Column concat forward packs resident parts with
same-submission GPU copies and its VJP emits ordered resident slices. All 59 catalog
forms now lower; the core forward/backward/step session adapter is integrated.

Implement all 36 manifest operations with WGSL compute pipelines and explicit
VJPs. Kernels may be fused after semantic parity, but the frozen public
operation IDs and vector behavior cannot change.

- F32 is mandatory. F16 is advertised only when the browser feature and every
  declared operation pass a separate vector set.
- Validate `maxComputeWorkgroupsPerDimension`, storage-buffer sizes and binding
  limits before dispatch.
- Keep parameters, gradients, optimizer state and intermediate tensors in GPU
  buffers from prepared-session setup through receipt finalization.
- No per-operation `mapAsync`, `readBuffer`, staging readback or queue fence is
  allowed. Read back only explicit public results, checkpoints, exports and
  final receipts.
- Pipeline caches are scoped to device, build identity, operation, dtype and
  specialization constants. Device loss invalidates them.
- Numerical tolerances come only from the canonical vectors. A browser-specific
  relaxation requires an ADR amendment.

GPU-capture or browser tracing must prove zero steady-state GPU-to-CPU tensor
readback and no hidden WASM execution when the receipt says `webgpu`.

## Slice 5 — real-browser conformance and fault injection

Status: **IN PROGRESS** — the source-free npm archive now exposes a separate
qualification subpath with an embedded exact 117-vector inventory. Its deep
runner executes all 68 successful non-lifecycle cases on one resident WebGPU
device and grades explicit outputs against frozen tolerances. Four canonical
lifecycle codecs and all 45 expected-invalid admissions stay in the declared
Rust/WASM validation lane; the trace labels those calls and records zero WASM
tensor dispatches. A second deep runner now reacquires one-use physical adapters,
rejects fallback identity, instruments every buffer mapping, runs the frozen
SALT-STE/SGD lifecycle, compares the exported package byte-for-byte with a
source-bound native CPU reference, and injects all six fault classes. The
source-free WebDriver producer installs exact candidate bytes offline, retains
and revalidates canonical clean npm/native receipts, binds loopback-local
host/browser identity, and atomically publishes
canonical lane/trace fragments. The native CPU producer now executes the same
SALT-STE/MSE/SGD step, seals exact native export and reload receipts, and matches
the browser/WASM artifact byte-for-byte. The final aggregator parses retained
the browser/WASM artifact byte-for-byte. The final aggregator parses retained
traces instead of trusting lane booleans. Actual Chrome/Firefox/Safari evidence
remains open.

Run an installed package, not source imports, under current stable Chrome,
Firefox and Safari on physical WebGPU adapters. Each lane must:

1. execute every valid and invalid canonical vector;
2. run prepare through forward/backward/step/checkpoint/resume/export/reload;
3. compare the final artifact with the CPU reference;
4. record browser/version, OS, adapter/vendor/device description, limits,
   manifest/vector/build digests and peak buffer bytes;
5. inject device loss, allocation failure, malformed checkpoint, malformed SALT
   artifact, cancellation and out-of-order lifecycle calls.

Software adapters, headless no-GPU modes, emulators and WASM fallback are
structural evidence only. Missing physical identity, skipped tests or a zero
case count fail the release lane.

Admission is frozen as `tritium.browser-training-qualification.v1`. One
candidate-npm-bound receipt must contain ordered Chrome, Firefox and Safari
lanes. Every lane executes exactly 72 successful and 45 expected-error vectors,
the complete training/checkpoint/export lifecycle and all six fault classes;
records physical adapter/OS/browser identity and admitted limits; and retains a
content-bound trace proving zero steady-state readbacks and zero WASM dispatch.
Safari must run on physical macOS, software-adapter markers fail closed, and all
trace files are contained, size-bounded and rehashed. The release registry now
dispatches this validator as `browser-conformance`, but the gate remains
`MISSING` until the three physical lanes are actually run on candidate bytes.
`scripts/qualify-browser-training.py` is the sole aggregator: on a clean exact
revision it revalidates each ordered lane fragment in its original directory,
copies and rehashes three distinct traces, assembles the candidate archive and
frozen schema identities, validates the final receipt, fsyncs the evidence tree
and atomically publishes it. It cannot replace the physical browser harness.

```bash
WEB_RELEASE=$(node -p "JSON.parse(require('node:fs').readFileSync('packages/tritium-web/package.json', 'utf8')).version")
python scripts/qualify-browser-training.py \
  --artifact "dist/tritium-ai-web-${WEB_RELEASE}.tgz" \
  --chrome-lane evidence/chrome/lane.json \
  --firefox-lane evidence/firefox/lane.json \
  --safari-lane evidence/safari/lane.json \
  --source-revision "$(git rev-parse HEAD)" \
  --release "$WEB_RELEASE" --run-id browser-candidate-1 \
  --output-dir evidence/browser-qualified
```

## Slice 6 — local archive and five-minute tutorial

Status: **IN PROGRESS** — a clean checkout of `da0e980f7dfe6cbd2dd030ae3702bdf9f83a6d73`
passed `npm run check` for `1.1.0-rc.2` on Linux x64, Node 24.21.0/npm 12.0.2:
strict TypeScript/WASM build, 143 Node tests, and offline archive verification.
The local ignored evidence at
`release/v1.1/evidence/npm-archive-da0e980f/` contains receipt
`sha256:d171527717ba049600d59e26377c9f10aa338c660902a941f264fb11e64617bd`
and archive SHA-256 `a98e564931e114b5c811d8fcb7fbb097e7ff7b88ede2f8840c21d21ffdabab84`.
The matching native CPU reference receipt is
`sha256:d8cd6c3ea0cc0ddbfe3abc543ff852120ce9c53c06b0de6132bdf93ee7afc8d0`.
The current browser parents validate together, but this is not candidate-registry
admission or physical browser qualification. `npm run check` creates an exact 16-file archive,
rejects file-set, mode, path, npm-integrity and embedded-source drift, installs
that tarball offline with lifecycle scripts disabled into a fresh project,
proves ESM resolution stays under the consumer's `node_modules`, executes the
bundled 117-case WASM corpus twice and compiles the installed declarations with
strict TypeScript. A clean-revision CI receipt, physical-browser tutorial and
five-minute hardware timing remain open.

- Install the exact `npm pack` archive into an empty strict-TypeScript project.
- Pass `tsc --noEmit`, production bundling and a browser smoke without network
  access after fixtures are staged.
- Publish a tiny SmolLM2-135M recipe demonstrating load, one PTQ calibration
  slice, one QAT optimizer step, checkpoint/resume, export/reload and generation.
- Finish within five minutes on the declared Colab/browser reference hardware,
  excluding the first model download.
- Generate capability and performance tables exclusively from admitted
  receipts.

Registry publication and npm name reservation are out of scope until Brian Lam
explicitly authorizes them.

## Exact-source archive and native parity replay (2026-10-10)

Clean executed source `a3542beebd2e8bc518544e0b795a448b94203b24` now has
retained hosted npm inputs and a separately executed native CPU reference for
the physical-browser runner. CI run `38040527733`, web job `114179696616`,
verified the exact source and passed 149 tests with no failures/skips and the
offline installed-archive check. Its original artifact `11665432234` ZIP digest
matched GitHub metadata. The original 627941-byte tarball SHA-256 is
`35f0f44c618dfc7dcb3ce3a9a6e089a95f4ca99d353da1ee7ca7375603284781`;
Node `v22.23.3`/npm `10.9.9` receipt identity is
`sha256:d8978f975a0493dd25a46134eb7710d3dbf53abdef3f550abe060aecf5f61a43`.
The unchanged Python npm validator re-admitted its bytes, and compatibility
projection used this hosted Node 22 receipt, not the later local Node 24 run.

The native producer executed the frozen SALT-STE/MSE/SGD scenario at that same
clean source, exported and strict-reloaded its 224-byte SALT package, and sealed
receipt `sha256:6438dcb24883b9c284431f8b081f5abcf9462a7acf732593ba73d6a8f27e81ef`.
The unchanged browser producer independently re-admitted both npm and native
inputs. The installed archive then ran on local Node `v24.21.0`: public imports
resolved under its empty consumer, all 117 WASM cases executed twice at the
exact guest/build identity, strict consumer TypeScript passed, and one training
step/checkpoint/fresh-session resume/export matched native bytes exactly.
Export SHA-256 is
`6e889858c06a7eb91133f69a948ab8356a444c677eecd9e800ec689380a6e17e`;
checkpoint SHA-256 is
`43fa2cf70f020ee94d5146cc08c3a9ae19367fb4c45d3c087c850b8e54d61189`.
The local result is expressly WASM/Node 24 evidence, not WebGPU or Node 22.
Three synthetic Python input-validator suites passed 11 tests separately.

No display was attached and agent-workspace-linux's MCP tool family was
unavailable. Its GUI isolation boundary was preserved; no host browser/profile,
workaround display or software fallback was used as physical evidence. Fresh
Chrome/Firefox runs remain open; Safari requires physical macOS. Older retained
Chrome/Firefox traces are not relabeled for this source.

Public original receipts/local result and authored execution record live under
`docs/research/evidence/web-a3542bee/` and
`docs/research/web-archive-native-parity-2026-10-10.md`.
The durable original archive, SBOM, native reference, job/provenance logs and
local harness/results are retained at
`/home/brianklam/Projects/Tritium/archive/verification/web-a3542bee-20261010/`.
Owned installed consumer dependencies and temporary validator symlink were
removed after execution; results were moved out of scratch. Foreign work,
shared cache, old August scratch and model weights remain untouched.

Remaining full-release fronts:

1. Serving latency/cancellation/concurrency/resource/fault qualification.
2. PyTorch/HF lifecycle, PTQ/refinement and distributed empirical evidence.
3. Remaining ROCm/Metal/MCU physical lanes, all-target performance/transfer
   traces, and complete Chrome/Firefox/Safari training/fault qualification.
4. Whole-model ONNX, complete candidate/package matrix, tutorials and Colab.
5. Recipe freeze and Qwen language/MTP source, quality, bytes, runtime/replay.
6. Real security scans and production deployment/observability faults.
7. Audited model zoo, bounded docs and governance/community deliverables.
8. Independent clearance, signing, human activation and authorized publication.

## Verification cadence

```bash
npm --prefix packages/tritium-web run format:check
npm --prefix packages/tritium-web run lint
npm --prefix packages/tritium-web run typecheck
npm --prefix packages/tritium-web test
cargo test -p tritium-wasm -p tritium-wgpu
git diff --check
```

Browser lanes archive trace plus receipt artifacts. Final admission verifies
their manifest/vector/build digests against the candidate revision.

## Stop conditions

- Stop before weakening the complete-manifest, actual-browser, no-readback,
  artifact-parity or fail-closed gates.
- Stop if WebGPU execution requires a host implementation for an advertised
  operation; either implement the kernel or amend ADR 0033.
- Stop before npm publication, hosted browser purchases or paid test services
  without explicit authorization.

## Done criterion

The local npm archive installs in a clean project; strict types and production
bundle pass; deterministic WASM passes the bounded complete manifest under its
own identity; Chrome, Firefox and Safari pass the complete manifest and session
lifecycle on actual WebGPU; traces prove no steady-state readback; checkpoint
and SALT V2 artifacts reload identically through native Tritium; capability and
performance docs are receipt-generated.

## Commit sequence

```text
docs(plan-0050): freeze browser training work order
feat(web): scaffold strict training package
feat(wasm): add bounded portable training controller
feat(web): compile checked training sessions
feat(webgpu): conform portable training manifest
test(web): admit physical browser receipts
docs(web): publish receipted browser tutorial
```
