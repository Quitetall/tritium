# 0049 — Portable training manifest and native backend conformance

> **Amended by [ADR 0178](../adr/0178-cuda-only-v11-release-scope.md) (decided 2026-11-19, recorded 2026-12-09):**
> v1.1 requires actual-target receipts from CPU and CUDA only. The ROCm, Metal and wgpu
> adapters (slice 4), the WASI and MCU constrained targets (slice 5) and their seven-target
> receipts are deferred and no longer block v1.1. The backend and performance verifiers
> require the declared families only, `DECLARED_FAMILIES = ("cpu", "cuda")` in
> `scripts/_release_scope.py`. Under ADR 0178 amendment 1, new receipts use schema v2
> (`tritium.training-backend-qualification.v2`, `tritium.training-performance-qualification.v2`),
> which records that scope; the v1 schemas described below keep their seven-family meaning
> and still verify. The text below is unchanged.

Status: **IN PROGRESS** (2026-07-20)

### Evidence refresh — 2026-10-05

The current Tritium candidate has advanced the portable training registry to
V3 while retaining V1/V2 readers. The exact-source Rust contract suite passed:
`cargo test --locked -p tritium-spec --test training_vectors` (6 passed),
including `manifest_v3_adds_only_hestia_relax_to_v2`, the V3 Hestia forward/VJP
and invalid-request vectors, and the V1 backward-read compatibility check.
The local backend and performance receipt producer/validator suites also passed
(5 tests each). These are software-contract checks only: they do not seal
physical backend receipts, qualify performance, or close any hardware target.
ROCm, Metal, MCU, and actual-browser lanes remain open; the 4 TB candidate
campaign remains separate and was not started.

- **Decision:** [ADR 0033](../adr/0033-v11-full-public-release.md)
- **Parent:** [plan 0044](./0044-v11-full-public-release.md)
- **Dependencies:** [plan 0045](./0045-torch-reference-conversion.md) schema
  vocabulary; portable Conv2d reference in `tritium-train`
- **Successor:** plan 0050 browser `WebTrainingSession`

## Goal

Freeze one language-neutral `TrainingOpManifestV1`, one fallible
`TrainBackendV1` seam and one canonical vector corpus. Every declared training
backend must execute that same corpus without hidden host execution. Receipts,
not compile success or skipped tests, prove support.

### V1 to V2 migration

V1 remains byte-frozen at 35 operations and 114 cases. Sparse top-k knowledge
distillation changes operation and conformance-vector registries, so current
writes use `TrainingOpManifestV2`, vector schema V2 and WebGPU dispatch catalog
V2 under `spec/training/v2/`. Rust retains strict V1 readers and exact V1
canonical bytes. Backends, receipts and generated browser/Python/TypeScript
bindings target V2. V1 artifacts never receive silent regeneration.

This plan owns semantic portability. Plan 0050 owns browser product packaging
and WebGPU session orchestration; plan 0051 owns public package publication.

## Non-goals

- No public native dynamic `Tensor`/`Module` interface; ADR 0033 reserves that
  for v1.2.
- No arbitrary JavaScript autograd graph; plan 0050 exposes a compiled session.
- No inference-only fallback counted as training support.
- No relaxed operation set for constrained targets. Shape ceilings may differ;
  semantics may not.

## Contract placement

`tritium-spec` owns language-neutral descriptors and strict schema parsing. It
is the seam shared by training and all backend adapters; no backend
implementation enters that crate. `tritium-train` owns reference semantics and
the CPU reference adapter. Device crates own their adapters.

Canonical fixtures live under versioned `spec/training/v1/` and
`spec/training/v2/` roots. Source-tree tests read current V2 bytes while
compatibility tests preserve exact V1 reads. Packaged copies
must be byte-identical and digest-verified. Divergent
generated fixtures are forbidden.

Stable interface:

```rust
pub struct TrainingOpManifestV1;

impl TrainingOpManifestV1 {
    pub const SCHEMA_ID: &'static str;
    pub const SCHEMA_VERSION: u32;
    pub fn operations() -> &'static [TrainingOpDescriptorV1];
    pub fn parse_json(bytes: &[u8]) -> Result<Self, TrainingManifestError>;
    pub fn canonical_json() -> &'static [u8];
}

pub trait TrainBackendV1 {
    fn capabilities(&self) -> TrainCapabilitiesV1;
    fn execute(
        &self,
        request: TrainRequestV1<'_>,
        output: &mut TrainOutputV1<'_>,
    ) -> Result<TrainReceiptV1, TrainBackendError>;
}
```

`execute` is intentionally one deep interface. Operation dispatch, validation,
buffer ownership, first-order VJP, optimizer state mutation and receipt
construction remain behind it. Backend-specific convenience methods stay
private.

Manifest JSON uses UTF-8, LF, two-space indentation, one terminal newline and
fixed field/descriptor order. It contains no JSON floats. Its identity is the
BLAKE3 digest of exact canonical bytes. Each descriptor contains exactly
`id`, `category`, `forward`, `vjp`, `mutates`, and `checkpoint_planes`; parsers
reject unknown or missing fields rather than normalize them.

## Frozen operation registry

Every ID is lowercase ASCII and permanent within schema v1. Descriptor order is
canonical. Graph operations declare `forward` and `first_order_vjp`; stateful
operations declare mutation and checkpoint planes explicitly.

### Graph

- `graph.ste_surrogate`, `graph.salt_ste`, `graph.lsq_ste`, `graph.fsq`
- `graph.dense_matmul`, `graph.ternary_matmul`, `graph.transpose`
- `graph.embedding_gather`, `graph.slice_cols`, `graph.concat_cols`
- `graph.detach`, `graph.scale_const`, `graph.bias`, `graph.add`, `graph.mul`
- `graph.conv1d`, `graph.conv2d`
- `graph.relu2`, `graph.silu`, `graph.rmsnorm`, `graph.softmax`
- `graph.causal_mask`, `graph.rope`, `graph.attention`
- `loss.mse`, `loss.softmax_cross_entropy`,
  `loss.topk_knowledge_distillation`

### Optimizer and lifecycle

- `optimizer.sgd`, `optimizer.adamw`, `optimizer.cautious_adamw`
- `optimizer.int8_adamw`, `optimizer.muon`
- `lifecycle.checkpoint`, `lifecycle.resume`
- `lifecycle.export`, `lifecycle.reload`

`graph.attention` is a projection-free scaled-dot-product attention boundary:
Q/K/V projection and RoPE remain separate graph operations, while causal or
noncausal GQA forward/VJP can map directly to a fused backend kernel. SGD
receives a portable reference implementation before registry closure.
`optimizer.sgd` is stateless
plain SGD with `parameter -= lr * gradient` in f32 order; momentum and weight
decay require distinct future operation identities.

## Slice 1 — schema, registry and exhaustive audit

Status: **DONE** — the Rust registry/parser and exhaustive source audit are
landed, and Python plus dependency-free TypeScript parsers accept the same
semantics, reject duplicate/unknown/type/order drift, and re-emit byte-identical
canonical JSON. Python passed the complete 92-test suite; Deno type-check and
three parser tests passed. Slice 2 and the CPU semantic matrix are complete;
accelerator adapters are next.

The Slice 2 tracer corpus now carries 117 cases across all 36 operations. In
addition to the primitive and shape clusters, it covers `graph.ste_surrogate`,
bounded multi-plane `graph.salt_ste`, `graph.lsq_ste`, configurable `graph.fsq`,
grouped/depthwise asymmetric `graph.conv1d` and `graph.conv2d`, `graph.dense_matmul`,
scale-bearing `graph.ternary_matmul`, `graph.rmsnorm`, row-wise `graph.softmax`,
`graph.causal_mask`, zero-scratch `graph.rope` with target-independent `u32`
positions, and projection-free causal/noncausal grouped-query
`graph.attention`, plus `loss.softmax_cross_entropy` and sparse top-k knowledge
distillation forward/VJP semantics,
`graph.transpose`, repeated
`graph.embedding_gather`, `graph.slice_cols`, and dynamic-role
`graph.concat_cols`, each in forward and VJP phases. Stateful vectors exercise
resumed AdamW, masked Cautious AdamW, block-boundary quiet/spike Int8 AdamW,
and rectangular Muon state transitions. Int8 optimizer planes use canonical
two's-complement bytes for q8 state and f32 block scales. Lifecycle vectors bind
multi-leaf TOPT checkpoint/resume and strict SALT V2 package export/reload.
Error sentinels cover shape
mismatch, invalid quantizer geometry/configuration, out-of-range tokens, slice
bounds, concat geometry, non-finite input, and an intentionally malformed
duplicate-input request.
A generic testkit runner poisons success outputs, preserves error sentinels,
grades structured error identity, independently recomputes request/output
receipt digests, and binds every successful receipt to the exact corpus bytes.
This closes Slice 2 corpus coverage and the CPU semantic matrix; accelerator and
constrained-target receipts remain required for release closure.

CUDA adapter work has started against the same seam. Current actual-RTX-4090
evidence covers all 117 canonical cases across 36/36 operations: STE surrogate, SALT
STE, LSQ, FSQ, dense and scale-bearing ternary matmul, transpose, embedding,
column slice/concat, detach,
scale, bias, add, multiply, ReLU2, SiLU, RMSNorm, softmax, causal mask, and RoPE.
MSE, softmax cross-entropy and sparse top-k distillation forward/VJP plus SGD,
AdamW, cautious AdamW, and
blockwise int8 AdamW steps are resident as well. Cautious AdamW uses a resident
two-pass masked update; int8 AdamW keeps blockwise moments and scales resident.
Muon uses a deterministic resident Newton--Schulz kernel with bounded global
scratch matching the frozen ledger. Grouped Conv1d supports asymmetric padding,
stride, dilation, deterministic forward/VJP reductions, and bounded resident
scratch. Grouped Conv2d matches the frozen 32-row tiling order across asymmetric
NCHW forward/VJP geometry. Grouped-query attention preserves the canonical
stable-softmax order, reverse-head shared-KV VJP accumulation, causal masking,
and bounded resident probability scratch. The four lifecycle operations share
the canonical host-visible control-plane serializer and strict parser; this is
byte artifact handling, not CPU tensor execution or an accelerator fallback.
STE, LSQ, and FSQ use dedicated forward/VJP kernels, including deterministic
row-order LSQ alpha reduction and seeded stochastic FSQ. SALT supports the full
1--64-plane contract with row-sequential reductions and one-row scratch. Bias
and ReLU2 use dedicated resident kernels; training RoPE positions are unsigned
end-to-end, matching the frozen `u32` contract rather than narrowing to signed
indices. Each success emits a physical-device-bound receipt; the adapter
advertises only this proved subset and never delegates to CPU. This is
development evidence until the receipt artifact is sealed on actual hardware;
the CUDA semantic matrix itself is complete.

The constrained WASI/WASM adapter is complete for the frozen corpus. It compiles
the deterministic scalar semantic executor into the guest rather than calling a
host fallback, advertises all 36 operations, enforces 8 MiB per-buffer and
64 MiB aggregate caller-payload ceilings before mutation, and rebinds receipts
to the actual engine identity. Native structural tests and an actual
`wasm32-wasip1` run under wasmtime 46.0.0/Cranelift both pass all 117 cases.
This closes WASI/WASM semantic parity; browser WASM packaging remains plan 0050,
and MCU constrained-target parity remains open.

Native wgpu work has begun on the RTX 4090 Vulkan adapter. Current evidence
covers all 117 vectors and 36 operations across STE surrogate, multi-plane SALT STE, LSQ, FSQ, dense and scale-bearing ternary matmul, embedding gather, transpose, column slice/concat, detach, constant scale, bias, add, multiply, grouped Conv1d/Conv2d and grouped-query attention forward and VJP, ReLU2,
SiLU, RMSNorm, causal masking, RoPE, row softmax, MSE, softmax cross-entropy and
sparse top-k distillation losses, SGD, AdamW, cautious AdamW, int8 AdamW, Muon,
and all four lifecycle operations. Pointwise tensor work executes through resident WGSL
storage buffers; lifecycle uses the shared canonical control-plane byte
implementation. AdamW uses ordered storage passes to preserve the frozen f32
rounding points without a host tensor roundtrip; cautious AdamW adds a native
atomic aligned-element reduction and device-side rescaling. Int8 AdamW keeps
packed state and 256-element scale reductions on device; integer
guard/round/sticky division removes driver-dependent WGSL quotient drift.
Muon uses one packed device workspace, serial reference-order folds, and
storage rounding barriers through Newton-Schulz orthogonalization.
SALT preserves ascending-column AbsMean folds and the bounded one-row scratch
contract while keeping all residual planes device-resident.
FSQ covers clamp/tanh bounds and hard, annealed soft-round, and seeded
stochastic estimators; emulated u64 xorshift preserves the frozen seed stream.
RoPE covers forward and inverse-rotation VJP with device trigonometry.
Receipts bind the physical NVIDIA adapter, and no additional
tensor operation is advertised before its WGSL path passes the corpus. ROCm
implementation/evidence is currently target-blocked on this host: no AMD device
or ROCm compiler/runtime tools are installed.

Semantic receipt admission is implemented at the generic seam. The sealer runs
the backend itself and emits canonical `tritium.training_receipts` v1 JSON containing every ordered
success/error case, exact manifest/vector identities, full-worktree source
identity, physical target, limits, residency, per-case request/output digests and
scratch ledger. Admission requires a separately trusted expected bundle digest
and rejects unknown/noncanonical JSON, partial or reordered coverage,
anonymous/nonresident targets, request/resident-byte drift, scratch overruns and
duplicate backend identities. Capability Markdown is generated only from
content-addressed admitted bundles. The CPU example sealed and reopened 117/117
cases locally. Its emitted `DIGEST=PATH` binding is a local workflow convenience,
not a release trust root: candidate manifests must pin the digest independently.
Binary/toolchain provenance, performance receipts, and checked-in release bundles
remain pending candidate-revision runs on every required physical target.
Release-registry admission now recognizes only
`tritium.training-backend-qualification.v1`. Its independent parser binds the
frozen manifest/vector bytes and all seven candidate receipt bundles, then
rechecks 36-operation/117-case order, success/error outcomes, clean build
revision, physical backend/device identity, resident execution, zero host
transfers, dtype/limit declarations and per-vector scratch ceilings. CPU, CUDA,
ROCm, Metal, native wgpu, WASI and MCU are all mandatory; emulation/fallback
markers and duplicate identities fail. This is validator infrastructure only:
ROCm, Metal and MCU implementations/physical candidate receipts remain open.
The clean-revision backend aggregator now consumes seven explicit
family-to-candidate-artifact bindings in frozen order, rejects duplicate or
misassigned bundles, derives every artifact identity from the candidate, and
self-validates the final receipt before atomic publication. It cannot turn a
missing target or emulated bundle into release evidence.
Performance is a separate exact child receipt,
`tritium.training-performance-qualification.v1`. It must measure the same seven
candidate bundles and physical device identities under the complete 117-case
workload, with a content-bound budget, >=10 warmups, >=30 samples, recomputed
median throughput and CPU-relative speed, p95, resident/scratch peaks, zero host
transfers/global synchronizations, native execution and a passing regression
budget. Throughput and bounded-latency tiers remain distinct. No empirical
seven-target performance receipt exists.
The performance producer now consumes raw per-target traces rather than caller
supplied aggregates, validates the exact backend-manifest parent and device,
requires the complete workload with at least ten warmups and thirty samples,
computes median, nearest-rank p95, throughput, CPU-relative speed, memory peaks,
transfer/synchronization totals and energy, retains every trace byte, and
self-validates the result. Receipt admission independently reopens those traces
and recomputes the aggregates. Producer availability does not substitute for
the seven physical target runs.
Release admission accepts only a clean immutable Git commit identity. The shared
build helper also fingerprints dirty development trees and registers git metadata
plus every tracked and currently-untracked source path as Cargo rebuild inputs,
but those bundles require explicit `Development`/`--allow-dirty` admission and
cannot feed the default release table.

Edits:

- Add strict manifest types/parser to `tritium-spec/src/training.rs`.
- Add `spec/training/v1/manifest.json` as canonical bytes.
- Add V2 manifest/vector/dispatch roots for top-k distillation without changing
  V1 bytes.
- Add Python dataclasses/parser under
  `crates/tritium-py/python/tritium/portable/manifest.py`.
- Add dependency-free strict TypeScript parser under
  `bindings/typescript/src/training_manifest.ts` with a strict `tsconfig.json`.
- Add a source audit in `tritium-train` mapping every public Tape operation,
  optimizer and lifecycle seam to one manifest ID. Additions without registry
  entries fail CI.

Failure gates:

- unknown schema ID/version, fields, operation IDs, duplicates or order fail;
- missing/extra registry entries fail;
- malformed UTF-8, JSON, booleans or capability fields fail;
- Rust/Python/TypeScript re-emit byte-identical canonical JSON.

## Slice 2 — canonical semantic vectors

Add `spec/training/v1/vectors/` with small, adversarial f32 cases for every
operation. Each case binds:

- manifest digest, operation ID and deterministic case ID;
- exact input/output shapes and little-endian f32 payload digests;
- forward output, every first-order input gradient and mutated state;
- tolerance policy (`bit_exact` or fixed absolute/relative bounds);
- expected structured error for invalid cases;
- peak temporary-byte ceiling where bounded scratch is contractual.

Vectors include zeros, ties, non-finite rejection, ragged groups, grouped and
depthwise convolution, asymmetric padding, stride/dilation, repeated embedding
indices, masked rows, optimizer quiet/spike blocks, resume after mutation and
export/reload parity. Vector generation is a checked-in tool; fixture review
uses its human-readable source plus output digest.

## Slice 3 — fallible seam and CPU reference adapter

- Add owned/borrowed tensor descriptors with checked dtype, rank, shape, byte
  count, aliasing and mutability rules.
- Add structured `TrainBackendError`; no public request path may panic.
- Route all current Tape forward/VJP semantics through a CPU adapter without
  changing numeric order.
- Add portable SGD. Adapt AdamW, CautiousAdamW, Int8AdamW and Muon through the
  same request interface.
- Adapt `TOPT` checkpoint/resume and canonical hard-artifact export/reload.
- Emit receipts binding backend build, physical device, manifest/vector digest,
  executed operation set, dtype, shape ceilings, host-transfer counters, peak
  resident/scratch bytes and result digest.

Gate: CPU executes every valid and invalid vector. Direct existing reference
tests and adapter results match. Catch-unwind tests prove malformed requests
return errors.

## Slice 4 — accelerator adapters

Implement adapters in this order:

1. CUDA
2. ROCm
3. Metal
4. native wgpu

No adapter may call CPU reference execution after setup. Profilers must show
zero steady-state device-to-host/host-to-device tensor transfers and zero
global synchronization not required by receipt finalization. Unsupported dtype
or shape returns a capability error; fallback never greens a device gate.

Each adapter runs full vectors on actual hardware and emits a signed or
content-addressed receipt. CI artifact presence without device identity fails.

## Slice 5 — constrained adapters

- WASI/WASM: deterministic f32 fallback, bounded arena, no filesystem or clock
  dependence inside execution.
- MCU: no allocator during prepared execution; declared static arena and shape
  ceilings; full operation set exercised at bounded shapes.

Cross-compile or emulator evidence is labeled structural only. v1.1 requires
actual target receipts. Zero-test or skipped lanes fail.

## Slice 6 — capability and release evidence

- Validate all receipts against exact manifest/vector digests.
- Generate capability/performance tables solely from admitted receipts.
- Reject duplicate backend identities, stale builds, fallback identities,
  partial operation sets and missing physical-memory counters.
- Feed canonical schema and backend contract into plan 0050 without widening
  it from TypeScript.

## Executed frozen V2 CPU lane (2026-10-10)

Clean main source `b7b03ace4bfbd83f1e40b063f1f27e7cfe5d02b8` now has an
executed CPU reference bundle for all 36 V2 operations and 117 cases (72
successful executions, 45 expected errors). Two executions produced identical
bytes. Separate strict Rust release-candidate admission and Python CPU bundle
validation passed. The two Python backend admission/qualification suites
passed 5/5 in 11.398s. No dirty-source allowance or source identity override
was used.

Physical identity is the local i9-14900K with 32 logical CPUs. Bundle BLAKE3 is
`0d9b585dfc4093ffc4bf5a3d08360b854de0a99c9787d1706383410e755fd549`;
SHA-256 is `11322be6c18d62b89290a017842f87b71dbaa478f8cdd65bf0b4abd7cfb5c9fa`.
The raw immutable bundle is retained in main
`docs/research/evidence/cpu-v2-b7b03ace/`, with the execution record in
`docs/research/cpu-v2-conformance-2026-10-10.md`. Original bytes, generated
Rust/Python validation outputs, replay binding, executable hashes and build
journal are archived under
`/home/brianklam/Projects/Tritium/archive/verification/cpu-manifest-b7b03ace-20261010/`.

This proves only the named CPU corpus execution/admission, not all-seven
qualification, performance, whole-model memory, SOTA quality or independent
public-release approval. The 4192 resident/132032 scratch byte counters are
backend-reported allocations for these small vectors, not process RSS or model
memory. Future source revisions require new source-bound bundles.

Remaining full-public-release fronts:

1. Candidate-bound serving latency, cancellation, concurrency and resource/
   failure evidence.
2. PyTorch/HF training lifecycle, PTQ/refinement and distributed qualification.
3. Six other physical native V2 backend lanes, the CPU/all-target performance
   matrix and full physical Chrome/Firefox/Safari training/fault evidence.
4. Whole-model ONNX parity, fresh complete package inventory, tutorials/Colab.
5. Authorized scalable recipe freeze and Qwen language/MTP source admission,
   PTQ/refined quality, physical bytes, runtime/memory and reproduction.
6. Actual CPU/CUDA image security/runtime and production Kubernetes/serverless/
   observability qualification.
7. Audited four-model zoo, bounded claims/docs, governance/community.
8. Independent replay/clearance, signed clean v1.1.0, explicit human activation,
   authorized publication and post-publication smoke.

Scratch results were moved to durable storage and the identical replay copy
removed. The app refused archival of the owned clean managed worktree because
it is protected by a pinned task/workspace; no manual bypass was used. The build
unit completed and unloaded; no campaign/model/GPU/cloud work was started and
unrelated edits, shared cache and August artifacts were preserved.

The public execution record and unmodified bundle are committed and pushed as
`5caee9f6adcc34daed33c821584d8ab265604381`; remote readback confirmed that SHA.
Normal staged-tree/commit gates passed formatting, whitespace and JSON parse;
normal pre-push passed exact-commit formatting and workspace/all-target Clippy
(8.48s profile). Its clean committed tree passed the two backend verifier/
qualification suites, 5/5 in 15.859s. Reading the bundle from the Git object
reproduced its recorded SHA-256. These checks do not relabel the empirical
bundle's executed source from `b7b03ace` to the documentation commit.

At hosted inspection, docs `38035326354` passed; CodeQL `38035326350`, wheels
`38035326343`, CI `38035326347` and capstone `38035326441` were in progress.
This snapshot is not their completion or release approval. The protected
managed source checkout occupies about 58 MiB; archived results occupy about
72 KiB. Per-run scratch no longer exists, and no owned background workload
remains. Toolchain metadata was retained in the durable archive after execution.

## Verification cadence

```bash
cargo fmt --check
cargo test -p tritium-spec -p tritium-train
cargo clippy -p tritium-spec -p tritium-train --all-targets -- -D warnings
receipt_binding=$(cargo run -q -p tritium-train --example seal_cpu_training_receipts -- --schema v2 target/training-receipts)
cargo run -p tritium-testkit --example training_capability_table -- --allow-dirty --schema v2 "$receipt_binding"
PYTHONPATH=crates/tritium-py/python pytest -q \
  crates/tritium-py/tests/test_training_manifest.py
npx tsc -p bindings/typescript/tsconfig.json --noEmit
git diff --check
```

Backend lanes additionally run their feature-gated conformance binary on real
hardware. Final gate admits receipts with one exact manifest/vector digest.

For the frozen v1.1 seven-backend gate, select `--schema v2` explicitly in
both the sealer and table command. Both now default to V3 (including Hestia);
a default invocation
therefore produces a different manifest/corpus identity and cannot feed the
V2 release aggregator. `CpuTrainBackendV2` preserves the complete frozen V2
operation set and rebinds its receipts to the V2 digest; it rejects V3-only
operations rather than relabeling them. V3 development evidence remains
separate. This command clarification does not waive any V2 operation, physical
target, clean-source, residency or performance requirement.

## Executed frozen V2 CUDA lane and identity repair (2026-10-10)

The first native CUDA observation at `b7b03ace` passed all 117 semantic cases,
strict Rust admission, structural Python validation and byte-identical replay,
but its physical identity omitted the driver UUID. A separate driver comparison
failed twice, and a new live regression failed with
`CUDA training receipts omitted the physical driver UUID`. That original bundle
is archived as diagnostic-only evidence, not retrospectively qualified.

Repair source `172a37f2d66c7e0dae142337d35ac407bc099758` uses the existing
`TernaryBackend::physical_device_id()` contract, retaining logical backend ID,
schema bytes, vectors and admission rules. Its clean native CUDA integration
suite passed 3/3 (0.50s, zero skipped). All 36 V2 operations and 117 cases ran
on the RTX 4090; both sealed executions produced identical bytes. Separate
strict Rust admission, Python validation and independent `nvidia-smi` UUID/name
comparison passed. The two Python backend qualification/admission suites
passed 5/5 in 0.029s at this exact clean source.

Bundle BLAKE3 is
`ac7c4e1800116341d301641e62fb19c256639eb0b98ea12817ac241a9c3131ce`;
SHA-256 is `4d6f718d31fc79ac800e8164824b42b529ed2b20272197e49e39cef1b0557538`.
Physical identity contains the independently observed
`GPU-1790118a-a6d7-4eaf-fcac-dcacac5f4351`. The immutable public bundle and
execution record live in `docs/research/evidence/cuda-v2-172a37f2/` and
`docs/research/cuda-v2-conformance-2026-10-10.md` in main. Original bytes,
driver check, capability table, executable hashes and native build/test journal
are archived at
`/home/brianklam/Projects/Tritium/archive/verification/cuda-manifest-172a37f2-20261010/`.

This is a CUDA semantic/device-binding lane, not all-seven qualification,
performance, model quality or final independent approval. Reported resident/
scratch bytes (4192/132032) and zero transfers describe tiny vector backend
counters, not an independent steady-state profiler or whole-model memory.
CPU's older bundle uses a different source; a common-source candidate must
regenerate both rather than relabel either. ROCm, Metal, native wgpu, WASI and
MCU physical lanes, full performance traces and the browser matrix remain open.
All other eight release fronts listed above remain required. No model fitting,
paid cloud, destructive device fault, deployment or signing occurred. August
scratch and foreign staged/untracked work were preserved. Owned scratch was
archived and its verified duplicate removed; the pinned managed source checkout
and shared build cache remain preserved.

## Common-source local V2 subset (2026-10-10)

Executed clean source `38e0f2411d423bae909d44f81696d83c92bea9c9` now has
CPU, CUDA and native wgpu bundles from one source, including separate NVIDIA
discrete and Intel integrated Vulkan configurations. Every configuration ran
all 36 operations and 117 cases (72 successes, 45 expected errors), and each
second execution produced byte-identical bytes. Strict Rust and separate
Python admission passed. CPU identity matched /proc/cpuinfo; CUDA UUID matched
nvidia-smi; wgpu's locally unique adapter-name/class pairs matched independent
Vulkan device/vendor/class enumeration. The wgpu bundles do not embed the
independently observed UUIDs; do not describe their binding as uniquely
instance-qualified on arbitrary multi-GPU hosts.

Adapter-selected wgpu tests passed 1/1 on NVIDIA (1.58s) and Intel (0.54s),
without skips. CPU integration suites passed 13/13, CUDA 3/3 (0.70s) and Python
backend admission/qualification suites 5/5 (5.989s). Combining both wgpu rows
correctly failed the existing DuplicateBackend rule; each was admitted
separately, and the three-family table uses NVIDIA wgpu only. No gate or schema
was changed, and no all-seven receipt was fabricated.

Main retains four original bundles under
`docs/research/evidence/local-v2-38e0f241/` and the execution record in
`docs/research/local-backends-v2-conformance-2026-10-10.md`.
The 296 KiB durable archive is
`/home/brianklam/Projects/Tritium/archive/verification/local-backends-v2-38e0f241-20261010/`.
Owned scratch was moved there after comparison and verified duplicate replay
files removed. No new worktree/branch was created, no model or paid cloud run
was started, and August scratch, active workloads, shared cache and foreign
edits were preserved.

Remaining full-release fronts are unchanged in scope:

1. Candidate-bound serving latency/cancellation/concurrency/resource/fault runs.
2. PyTorch/HF lifecycle, PTQ/refinement and distributed empirical qualification.
3. ROCm, Metal, WASI and MCU physical V2 lanes; all-target performance/transfer/
   sync traces; full Chrome/Firefox/Safari training/fault matrix. A future
   candidate source must regenerate every source-bound backend bundle.
4. Whole-model ONNX and complete package/tutorial/Colab/provenance evidence.
5. Authorized recipe freeze, Qwen language/MTP source admission, quality/task
   retention, physical bytes, runtime/memory and reproduction.
6. Actual OCI security/runtime and production deployment/observability faults.
7. Audited model zoo, bounded claims/docs, governance/community deliverables.
8. Independent replay/clearance, signing, human activation and publication.

## Hosted WASI common-source replay and stamp repair (2026-10-10)

The source-38 evidence subset now also has actual hosted WASI execution:
CI run `38036743231`, job `114168705032`, artifact `11664068563`.
The original ZIP SHA-256 matched GitHub's recorded digest
`971db8e3d71cc343c9dacefeee1d1be1fe57e77ef5f1d88617b8a6dd11062d8e`.
Job logs verified the checkout at
`38e0f2411d423bae909d44f81696d83c92bea9c9`, observed Wasmtime 48.0.1/x86_64,
passed 14 guest tests without skips and executed the actual guest sealer.
The original 36-operation/117-case bundle is
`ba4cbd6b3a12b2dbed857ee977491e4c2984ce5df351285a7f28adee2bba1830`,
SHA-256 `9f81bb4aaee550d437f4b06c02351f6ff9222f2a42938c768c827e79120e97d4`.
Strict Rust and separate Python admission passed. Two local executions of the
clean source-38 guest under checksum-verified official Wasmtime 48.0.1 produced
byte-identical hosted bytes despite a different local rustc version. This is a
bounded source-38 WASI result, not all-seven/final-release qualification.

The first local invocation incorrectly used systemd's default environment
expansion, which emptied shell-local version/architecture before bash populated
them. Its `wasmtime::` bundle is diagnostic only. A minimized red/green probe
confirmed `--expand-environment=no` repairs that invocation without source changes.
The sealer nevertheless accepted the incomplete stamp under its old guard.
Commit `a3542beebd2e8bc518544e0b795a448b94203b24` repairs this existing documented
non-placeholder requirement and adds two example regressions to WASI CI, while
preserving doctest selection. No receipt schema/consumer gate was changed.
The actual WASI regression failed with `Some("wasmtime::")` versus `None`
before repair; 14 library plus 2 example tests passed after repair, without skips.
An earlier native compile attempt timed out before reaching tests and is not
counted as pass/fail test evidence.

At clean repaired source a3542bee, real guest main rejected the incomplete stamp
with its expected identity error before creating output. The positive control
used the observed runtime/architecture, executed all 117 cases, and produced
distinct bundle `9e7ff7f6a784d8fca639421b74011c4e84106437135b03bad7fcfe94b98ce781`.
Strict Rust and separate Python admission passed for that new-source control;
it is not relabeled as the hosted source-38 artifact.

Public original bytes and record are in
`docs/research/evidence/wasi-v2-38e0f241/` and
`docs/research/wasi-v2-hosted-replay-2026-10-10.md`.
The durable raw archive is
`/home/brianklam/Projects/Tritium/archive/verification/wasi-v2-38e0f241-20261010/`.
Temporary runtime downloads and byte-compared duplicate replay JSON files were
removed after tests; original hosted ZIP/JSON, diagnostic bundle, guest modules,
retrieval/build/test/validation logs and the new-source positive control remain.
No global install, old August scratch deletion, model campaign, paid compute,
deployment or signing occurred. The foreign staged diff was unchanged across
fast-forward integration. The owned repair branch is cleaned up after integration;
the pinned managed checkout and shared cache remain preserved.

Remaining full-release fronts, unchanged in scope:

1. Candidate-bound serving latency/cancellation/concurrency/resource/fault runs.
2. PyTorch/HF lifecycle, PTQ/refinement and distributed empirical qualification.
3. ROCm, Metal and MCU physical semantic lanes; all-target performance/transfer/
   sync traces; full Chrome/Firefox/Safari training/fault matrix. Every future
   candidate source requires regeneration of all source-bound bundles.
4. Whole-model ONNX and complete package/tutorial/Colab/provenance evidence.
5. Authorized recipe freeze, Qwen language/MTP source admission, quality/task
   retention, physical bytes, runtime/memory and reproduction.
6. Actual OCI security/runtime and production deployment/observability faults.
7. Audited model zoo, bounded claims/docs, governance/community deliverables.
8. Independent replay/clearance, signing, human activation and publication.

## Review and commits

Every commit receives mandatory lamu `review_commit` with this file as
`plan_file`; findings are verified before fixes.

Expected commit series:

```text
docs(plan-0049): freeze portable training work order
feat(spec): freeze training operation manifest v1
test(train): publish canonical training semantic vectors
feat(train): add portable CPU training adapter
feat(cuda): conform portable training backend
feat(rocm): conform portable training backend
feat(metal): conform portable training backend
feat(wgpu): conform portable training backend
feat(wasm): conform portable training backend
feat(mcu): conform portable training backend
docs(training): generate backend receipts and capability table
```

## Done criterion

Rust, Python and TypeScript accept and re-emit one canonical schema; exhaustive
audit covers every frozen operation; all valid/error vectors pass through the
fallible seam; CPU, CUDA, ROCm, Metal, wgpu, WASI/WASM and MCU produce actual
target receipts for every operation; generated capability tables match those
receipts; plan 0050 consumes the frozen contract unchanged.
