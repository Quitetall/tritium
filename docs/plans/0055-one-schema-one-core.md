# Tritium consolidation — one schema, one core, thin surfaces

## Context

Tritium (origin/main f72785cf, 24 crates, ~280k LOC) grew by accretion: each campaign added its own
format, loader, fitter and receipt. Measured duplication: one ternary tensor has 5 on-disk encodings
+ 2 in-memory layouts; 13 model-load functions and 6 runner types; SALT bypasses the backend trait
(downcasts + `cfg(cuda)` arms) so only CUDA/host run it; 7 fitters, 2 GPTQ loops, 5 allocators, 6
calibration collectors, 6 pipelines (two quantization stacks sharing no code); ~134 JSON schema ids
in two naming styles, ~110 receipt structs, ~18 binary evidence magics, no shared envelope; ~15k LOC
dead or research-only.

**User decisions (fixed):** keep every function (PTQ, train/recover, execute+serve, evidence) and
every surface (CLI, HTTP, Python, C ABI, wasm/TS, ONNX, Burn/Candle, MCU); all backends first-class,
every backend runs every format; a **new unified format**; scale law = per-tensor mode, extensible;
**direct fit per quality level** (no prefix slicing); evidence = a `tracing`-based crate where logs
*are* the evidence, with a deterministic CLI level; one-way `tritium migrate` then delete legacy;
**explicit emulated tier** for missing native kernels; **no global plane cap** (u8, validated per law).

**Outcome:** every artifact, tensor, manifest and evidence record is defined once, in Rust, and
every surface is a thin adapter over one loader, one runner, one quantization engine and one
evidence log.

## Target architecture

### 1. One schema — `tritium-schema` (new crate, `no_std` core + `alloc`/`std` features)
Rust types are the single source of truth. Encodings and projections are derived, never hand-written.
- **Types:** `ScaleLaw { anchor: Anchor{Group,Row,Tensor,Channel}, relation: PlaneRelation{Free,
  Tied{num,den}}, precision: {F16,Bf16,F32} }`; `Basis {Identity, Hadamard{block}, SignedRht{block,
  seed, domain}}`; `PlaneCodec {D2,B3,S34}`; `Transport {Raw, JointHuffman{block}}`; `AdditiveLayout`
  (rows, cols, tile=256, group, max_planes: u8, alloc Uniform|PerTile, codec, law, basis);
  `TensorMeta`, `Level`, `LevelFit {Direct{evidence}, ImportedPrefixOf, Imported}`, `ModelManifest`,
  `ModelId`/`PackageId`/`BlobId`/`SemanticTensorDigest` (blake3), `SchemaId`, `EvidenceEnvelope`,
  `Verdict {Pass, Fail, Unknown{reason}}`, `QuantPlan`.
- All enums `#[non_exhaustive]`, one wire tag each; `ADMITTED_LAWS` lists admitted (anchor,
  relation, precision) combos, each declaring its own max planes; unknown tags or unadmitted combos →
  typed `UnsupportedSchema` error (fail closed).
- **Encodings:** tensor payload = raw aligned content-addressed blobs; metadata (manifest, tensor
  records, levels) = deterministic CBOR (RFC 8949 §4.2) hashed with blake3; evidence = JSON lines,
  digest over JCS (RFC 8785) canonical form.
- **Generated, drift-checked projections:** normative CDDL + byte-layout spec (for external
  implementers), JSON Schema (schemars), Python type stubs, TypeScript types. Replaces the 3 copies of
  the training-op manifest and the untyped `json!` writer of `tritium.json`
  (`crates/tritium-py/src/salt.rs:429`).

### 2. One format — `.trit` (tritium-format)
- 64 B header (magic, major/minor, `required_features` bitset), 256 B-aligned blob store (4 KiB
  option for mmap), footer-located directory (streamable writer), CBOR manifest.
- Blob kinds: `AdditiveTensor`, `DenseTensor{dtype}`, `Asset{name}` (config, tokenizer, template).
- Levels = direct fits at their own plane counts; a level maps tensor → blob id; identical blobs are
  stored once (dedup). Entropy coding (TSLJ joint Huffman) is a transport only.
- Built by generalizing `salt_v2_package.rs` (`SaltV2SemanticTensorHasher`, bounded tile stream,
  `reader.rs`, `stream_writer.rs`) and `artifact.rs` (`SemanticModelManifest`).
- In memory: `tritium-schema`/core `AdditiveView<'a>` (borrowed, `no_std`, zero-copy from mmap) with
  `validate`, `dequant_row_into`; `tritium-format::AdditiveTensor` (owned, aligned) produced by every
  fitter and by training (replaces `PackedTrainingSaltSnapshot`).
- Basis is bound at load: `BasisBound<AdditiveView>` constructed with `Consumer::{Matmul, Gather}` —
  matmul rotates the activation, gather un-rotates output rows. Replaces the bare `Option<usize>`
  threaded through `hf.rs` → `SaltLinear`/`TokenEmbedding` (the 1.3e16-ppl bug class).

### 3. One execution path (tritium-spec, tritium-core, tritium-nn)
- **Backend trait** (`tritium-spec/src/lib.rs`): replace `upload_weights`/`mpgemm`/`as_concrete` with
  `upload_tensor(TensorView::{Additive, Dense})`, `matmul(TernaryMatmul{act, tensor, ActQuant})`,
  `embed_rows`, `tensor_caps() -> per-combo Native|Emulated`, optional `resident(spec) ->
  Option<Box<dyn Executor>>`.
- **Emulated tier:** no native kernel → decode to dense at upload + plain GEMM; reported in
  `tensor_caps`, logged as an evidence event, refused by memory admission
  (`tritium-serve/src/admission.rs`), and an error under `--native-only`.
- **Reference:** `tritium-core` `reference_ternary_matmul` / `reference_embed` / `apply_basis`
  (`fast_hadamard` moves from `tritium-train/src/ops/ste.rs:205`; SignedRht maths from
  `salt_v2_package.rs`). `ReferenceBackend` always registered (incl. wasm, MCU).
- **Conformance:** `tritium-testkit` frozen vectors over admitted law × basis × planes × group ×
  degenerate shapes; every backend's `tensor_caps` entry must pass or CI fails.
- **One loader:** `tritium_nn::load(ModelSource, backend) -> LoadedModel { ArchitectureSpec, Weights,
  Tokenizer, LoadReceipt }`; every linear is `Linear { dev }` (collapses the 6-variant `Projection`
  enum); one `Embedding`.
- **One runner:** `Runner` over `Box<dyn Executor>` (`prefill`, `step(batch)`, `tree_verify`, `kv()`,
  `draft`); `HostExecutor` generic over the trait; CUDA returns a resident executor wrapping
  `CudaDecodeModel`, paged KV, batching, tree verify, MTP. Architecture is data (`ArchitectureSpec`
  with `LayerKind::{Attention, DeltaNet}`), reusing `config.rs` / `qwen35_config.rs` parsers.

### 4. One production path (tritium-quantize `engine/`)
- `Engine::run(QuantPlan, WeightSource, TensorSink, Evidence)`.
- **Feedback engine:** built on `salt_v2_feedback.rs::fit_with_feedback` (pluggable fitter, LDL,
  validated) with decay/ramp/`auto_decay` ported from `tritium-nn/src/salt_fit.rs`;
  `WorkPrecision::{F32Accum64, F64}`, default F32Accum64 until a perplexity A/B.
- **Fitters** behind one trait, law as a parameter: `ClosedFormFitter` (ladder, from
  `geometric_ladder_fit` / `ladder_step`) and `JointFitter` (`fit_joint_ternary`); `search_row` as an
  optional polish stage.
- **Calibration:** one collector on `salt_v2_curvature.rs` (`InputGramAccumulator`,
  `OutputFisherAccumulator`, `build_kfac_metric`) fed by `calibrate.rs` taps; fold diagonal from the
  Gram.
- **Allocator:** direct fit per level; knapsack core from `allocate_nested_profiles` without nesting;
  `compact_uniform.rs` as the `Uniform` policy; blake3 dedup.
- **Entry points build a `QuantPlan`:** `tritium quantize`, `tritium convert`, `tritium quantize
  --arch qwen36` (the Qwen3.6 driver becomes a `WeightSource` + tap), Python `tritium.torch.ptq` via a
  pyo3 `engine_run`.
- **Training:** `tritium-train` tape/STE + `pv_tuning` (absorbing `tritium-nn/src/pv_recovery`) is
  the recovery engine; `campaign run` and Python QAT read/write `AdditiveTensor`.

### 5. One evidence log — `tritium-evidence` (new crate)
- `evidence::emit!(...)` over `tracing` with typed, registered events; plain `tracing` logs are
  diagnostics only.
- `EvidenceEnvelope { schema, v, run, seq, span, parent, t, payload, digest }`, hash-chained per span;
  run root = blake3 over span roots.
- **Levels:** `--evidence off|summary|full|det` (default `summary`), `--evidence-out`; the same
  setter exists in Python, C ABI and wasm.
- **`det` mode:** per-span sequence counters (no thread-order dependence), logical time (wall-clock
  goes to an unhashed `timing.jsonl`), canonical floats, allowlisted environment capture, recorded
  seeds. Two `det` runs of the same plan produce the same root digest.
- **Receipts are views:** `ReceiptView::fold(&[Envelope])`, rendered by
  `tritium evidence view|verify`. The Qwen3.6 admission→master→allocation→package→execution chain
  becomes nested spans.
- **Verdicts and digests:** `Verdict::Unknown` never coerces to pass. A claim marked
  `requires_independent` cannot pass from the producing run (AGENTS.md rules 1–2). blake3 is
  canonical; sha256 survives only as `external_digests` on release/distribution events.

### 6. Thin surfaces
Every surface calls `load` + `Runner` (or `Engine::run`) and nothing else:
- **CLI:** `generate`, `inspect`, `quantize`, `convert`, `migrate`, `evidence`.
- **serve:** one `startup::load_model`, one `RunnerGenerator`. `qwen_generator.rs` is deleted.
- **FFI:** same ABI plus a backend parameter, with an ABI version bump.
- **Python:** `Model.load(path, backend=)`.
- **wasm/TS:** `load_bytes` + `step` over the explicit `Registry::with([...])`.
- **ONNX:** the exporter walks `ArchitectureSpec` + `TensorMeta`, with one `ternary_matmul`/`ternary_embed` op pair.
- **Burn/Candle/MCU:** go through `Arc<dyn TernaryBackend>` / the reference. Direct `reference_mpgemm` calls stop.
- **Shared generation loop:** `session::generate_stream` removes the three copies of CPU GGUF generate.

## Phases (tree green at every step; each phase ends with its gate)

| Phase | Work | Gate |
|---|---|---|
| **P0** | **ADR 0044** (supersedes ADR 0028's 2026-07-15 prefix amendment and `.tsalt2`'s one-codec rule): schema SoT + encodings, `.trit` layout, law admission rule, basis semantics (axis, normalization, block vs group), direct-fit levels, emulated tier, trait contract, evidence envelope/verdict/`det` spec, identity domains + legacy-id map, deletion timeline. Commit the **4090 decode perf baseline** (`benches/benches/decode_gate.rs`, BitNet-2B TQ2_0, ctx 128/2k, batch 1/8, tree verify). | ADR accepted by the user; baseline committed as JSON |
| **P1** | Add-only: `tritium-schema` + generators/drift check; core `AdditiveView`, `apply_basis`, `reference_ternary_matmul`; testkit vectors + `ReferenceBackend`; `tritium-evidence` core + CLI flag. | conformance vectors frozen; `det` reproducibility test (two runs, identical root) |
| **P2** | `.trit` reader/writer; trait extension with defaults (emulated tier) on all backends; native overrides: CPU (`tritium-cpu/src/salt_v2.rs` + SIMD), CUDA (`salt_v2_runtime.rs`, `salt_v2.cu`, fused RHT). | every backend passes conformance; fuzz target for `.trit` |
| **P3** | `engine/` + fitters + calibration + direct-fit allocator writing `.trit`; move `convert` → `quantize` → Qwen3.6 → pyo3 one per PR, dual-writing legacy receipts until views match. | `decay=1.0` bit-exact vs plain GPTQ; engine F32Accum64 == `salt_fit::fit_tensor` bit-exact on fixtures; direct-fit vs prefix ppl A/B recorded as evidence |
| **P4** | nn onto the trait: `Linear{dev}`, `BasisBound`, remove `as_concrete` sites; CUDA `resident()` executor; one loader. | decode perf gate ≤2% median regression over 5 runs; logits parity vs legacy loader |
| **P5** | One `Runner`/`ArchitectureSpec`; Qwen hybrid on it. | Qwen MTP oracle transcripts (`qwen35_mtp_oracle.rs`, `qwen35_execution.rs`) bit-for-bit on the host executor |
| **P6** | Surfaces become adapters (serve, FFI, Python, wasm/TS, ONNX, Burn, Candle, MCU); `tritium migrate` from every legacy format (27B `.tsalt2` bundle → levels tagged `Imported`/`ImportedPrefixOf`); evidence importer; `scripts/verify-*.py` → `tritium evidence verify`. | every committed fixture + the 27B artifact migrate and re-verify (trits + scale bits identical); `scripts/verify-gates.sh` green |
| **P7** | Delete (list below); CI lint forbidding duplicate `cholesky|gram|perplexity|hadamard|read_fp_prefix` definitions in tests (harnesses use `tritium-testkit::research`). | CI green; independent review per AGENTS.md |

## Deletion list (P7)

- **format:** `salt.rs`, `sparse.rs`, `salt_bundle{,_reader}.rs`, `salt_gguf{,_reader}.rs`,
  `salt_joint_bundle.rs` (the coder stays as a transport), `salt_v2_package/` (logic absorbed),
  `training_salt.rs`, `tqbin`/`tqidx`/`topk_teacher_cache` (no consumers). `salt_v2_master.rs` moves
  to the salt work store. `migrate/legacy/` itself is deleted once known artifacts are converted.
- **quantize:** `salt_v2_model.rs`, V1 `quantize.rs`/`plane.rs`/`allocate.rs`, `salt_v2_evidence.rs`,
  and the binary evidence magics.
- **nn:** `salt_fit.rs` (after parity), the `Projection` enum, `layers/{salt, packed_salt,
  salt_v2_host, q2}.rs`, the legacy loaders in `model/`, the extra runner types, the `cfg(cuda)`
  blocks and `tritium_cuda` re-exports, `pv_recovery/`.
- **train:** `salt_v2_recovery.rs`, dead ITF, `lora.rs`.
- **salt:** `pipeline.rs`, `stage7_evidence.rs`, `additive_master` / `selected_allocation` /
  `package_admission` (their receipts become views). `frontier_v3/` moves to research.
- **spec:** `as_concrete`, `upload_weights`, `mpgemm_with_act_quant`, and `TernaryFormat` as a wire
  type.
- **serve:** `qwen_generator.rs`.
- **Receipts:** ~110 receipt structs and ~134 legacy schema ids, after the importer has run over
  every fixture.

## Critical files

- `crates/tritium-format/src/salt_v2_package.rs` (+ `reader.rs`, `stream_writer.rs`) and
  `artifact.rs`: base of `.trit`
- `crates/tritium-spec/src/lib.rs`, `crates/tritium-core/src/reference.rs`,
  `crates/tritium-testkit/src/lib.rs`: trait, reference, conformance
- `crates/tritium-nn/src/model/runner.rs`, `layers/projection.rs`, `layers/token_embedding.rs`,
  `layers/salt.rs`: loader, runner, basis binding
- `crates/tritium-quantize/src/salt_v2_feedback.rs`, `salt_v2_curvature.rs`, `salt_v2_allocator.rs`,
  `crates/tritium-nn/src/salt_fit.rs`: engine
- `crates/tritium-cuda/src/cuda/{mod,batch,tree}.rs`, `backend/salt_v2_runtime.rs`: resident executor
- `crates/tritium-serve/src/generator.rs`, `crates/tritium-py/src/salt.rs`, `crates/tritium-ffi`:
  surfaces

## Verification

- **Per phase:** the phase's gate above, run on the commit tree via `scripts/verify-gates.sh` plus the
  named tests; results recorded as `tritium-evidence` claims with model/data/revision/machine
  identity.
- **Performance:** the P0 4090 decode gate runs on every PR touching `tritium-cuda` or
  `tritium-nn`; CUDA resident kernels (`decode.cu`, imma) stay byte-identical through P3–P5.
- **Numerics:** bit-exact parity gates (decay=1, engine vs `fit_tensor`, Qwen transcripts); logits
  parity on migration; any quality change (F64 default, direct-fit levels) ships only with a recorded
  perplexity A/B through `ModelRunner` on WikiText-2 (`TRITIUM_CORPUS` set).
- **Evidence:** `det` runs reproduce identical root digests; `Unknown` verdicts never aggregate to
  pass; claims needing independent review cannot self-pass.
- **Completion:** independent review before any phase is called complete (AGENTS.md required loop);
  hardware-bound results stay `UNKNOWN` until measured.

## Progress 2026-10-10 — shared feedback policy prerequisite

Public code `5828a72c478503e03d462ae8ecbafdce1adaf798` implements ADR 0044 D11's
shared constant/ramped column-order decay policy and historical `auto_decay`
rule. The shipping NN ladder fitter and f64 reference feedback fitter consume
the same validated core policy. Refits retain the selected policy; zero decay
does not bypass metric validation; unit decay preserves original arithmetic.

On the clean code commit: core/quantizer tests 318 passed, 0 failed, 10 declared
ignores; NN fitting tests 6 passed; frozen original scale/trit digest tests
2 passed (16 configurations). A separately executed probe compiles the actual
original `33337528` feedback source and matches 80 cases bit-for-bit before and
after refits. Scoped Clippy, formatting and no_std check pass. Public authored
record: `docs/research/shared-feedback-decay-2026-10-10.md`; source/log/probe
archive: `/home/brianklam/Projects/Tritium/archive/verification/shared-feedback-decay-5828a72c-20261010`.

This is **P3 prerequisite progress only**, not P1, P2 or P3 completion. The
working-precision engines remain separate: F32Accum64 is still the intended
default, and the f64 reference is not silently promoted to production. The
unified QuantPlan/engine, direct-fit allocator, `.trit` integration, shipping
engine parity and model-quality A/B gates still remain. No format, recipe,
package identity, CUDA resident kernel or precision default changed. P0-P7
phase gates and full Stage-7 measurements/auxiliary producers remain open;
fixture and custody results are not release or SOTA qualification.

## Progress 2026-10-10 — integrate existing foundation candidate

Public merge `a863f85df05b08cb529ee6a4f51de30a5c1357ee` brings the existing
`49bad5b7` foundation candidate onto `4e42b029`, preserving current shared
feedback and CLI in-loop scale-refitting behavior. Integrated schema/core,
reference testkit, format codec and evidence modules remain partial P1/P2
implementation, not phase clearance. JSON projections are generator-owned.

A real bare-metal compile exposed an implicit schema/std dependency in core's
no-default feature configuration. Explicit feature forwarding repairs it;
CI and canonical prepush/ci/release now require the actual bare-metal target.
Host-only checks cannot establish this property. No physical MCU claim follows.

Committed foundation/CLI tests: 495 passed, 0 failed, 15 declared real-model
ignores. Quantizer regression tests: 311 passed, 0 failed, 10 declared
profile/model ignores. Two actual CPU-registry CLI invocations produce matching
det JSONL and verified root
`0716a05a59e12b39248c3262abced2366eb2c8391ec57c52beb2dfe78d2f01d0`.
This is command lifecycle evidence, not model replay. Public report:
`docs/research/unified-foundations-integration-2026-10-10.md`; durable archive:
`/home/brianklam/Projects/Tritium/archive/verification/unified-foundations-a863f85d-20261010`.

The imported P0 benchmark remains bound to `61ddf72f`, with 39% GPU activity
before measurement; it does not fulfill the accepted quiet-box/per-kernel
baseline or qualify this merge. CUDA source is unchanged. Remaining P1/P2 work
includes normative CDDL/byte layout and Python/TS projections, manifest/level/
QuantPlan types, canonical new identities, inverse gather/basis binding,
bounded/tracing evidence, all-backend caps/emulation/native-only/admission,
streaming/mmap/shards, row/per-tile payloads and fuzzing. P3–P7, full Stage-7,
Qwen quality/runtime/reproduction and all empirical release gates remain open.

Separately, hosted wheel run `38061136994` at the previous source `4e42b029`
failed the public convert performance gate: 1.388913829x speedup versus 1.5x
required, despite matching fitted artifact digests. CI/CodeQL/docs/capstone at
that source passed. Retain the failure and profile the real public conversion
path and runner capacity next; do not lower the gate, infer a cause from one
timing, or treat a retry as qualification.

Final integration local checks: canonical prepush finished successfully
(formatting, projections, bare-metal, default/all-features Clippy and Windows
GNU cross-check). Its restricted PATH skipped actionlint; explicit all-workflow
actionlint with shellcheck passes separately. NN fitting tests 6 passed and
original shipping payload regressions 2 passed, both zero failures. These
checks retain the phase/release claim boundaries above.

## Progress 2026-10-10 — target setup and PTQ observability

Public code `def8b6eefbf4a23a2fb5b4894745be91b36507ce` repairs the
actual hosted bare-metal target setup failure: the action installed for floating
stable while Cargo selected repository-pinned 1.98.0. The mandatory target is
now declared in the canonical toolchain file, with the required CI command and
compiler pin unchanged. A local wrong-toolchain negative control reproduces
E0463; the configuration regression and actual pinned bare-metal check pass.
Fresh same-source hosted OS jobs still must verify this repair.

The earlier 1.388913829x public PTQ timing failure remains unexplained. Its
exact installed `4e42b029` wheel passes three local unchanged probes, and the
ordinary `a776c731` source-push wheel run passes at 2.54x; neither erases the
failure or establishes causation. New diagnostics separate native wall/CPU
time from complete public conversion time and report bounded, privacy-safe
cgroup observations without relaxing the 1.5x gate or changing fitters.

The committed controller's full script sweep passes 655 tests in 88.760s,
using the explicitly older native wheel, not a new-source wheel qualification.
Diagnostic/toolchain contracts pass 18 tests; cache-hook fixtures plus real-Git
context-isolation tests pass 4. Three stale Git stubs were repaired without
changing production hooks. Two early diagnostic deadlines and their unknown
cause remain retained. Canonical prepush passes with ShellCheck explicitly
absent locally. Report: `docs/research/ptq-performance-diagnostics-and-toolchain-2026-10-10.md`.
Archive: `/home/brianklam/Projects/Tritium/archive/verification/ptq-diagnostics-def8b6ee-20261010`.

This is prerequisite and diagnostic progress only. P0–P7, full Stage-7,
Qwen language/MTP quality/runtime/physical-byte/reproduction, all physical
backend/distributed training, serving/security, model zoo, independent release
clearance and explicit human activation remain open.

## Progress 2026-10-10 — typed basis consumers and reference gather

Public code `8dd43018cac644a0b0bcd7180b53f82625521690` implements part of
D3/D8/P1: private-field Matmul/Gather bindings, inverse-basis reconstruction,
allocation-free reference embedding gather and the backend gather contract.
The existing reference matmul now requires its correct consumer type. SignedRht
inverse uses Hadamard then signs, not a second forward transform. Invalid IDs
and output lengths are rejected before any output write. The testkit reference
backend handles additive and dense gather; other backend defaults fail closed.

Committed foundation suite: 67 passed, 0 failed, 0 ignored. New frozen gather
vectors cover all currently admitted laws, three bases, multiple blocks,
consumer agreement and invalid/empty/repeated IDs. Two compile-fail doctests
reject crossed consumers. Original absent-interface, invalid-fixture admission
and test Clippy failures are retained. No admission cap or production kernel,
loader, model artifact or numerical default changed.

Previous-source CI `38065369024` and wheels `38065369027` at `0d83bc63`
pass; bare-metal checks pass on all three OS jobs, and the diagnostic PTQ
probe passes at 2.51x. This verifies the previous setup repair, not current
gather qualification or the cause of the earlier timing failure.

Report: `docs/research/basis-bound-gather-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/basis-bound-gather-8dd43018-20261010`.
Production load-time binding, all-backend/native-emulated gather and capability
admission, wasm/MCU reference registration, remaining P0–P7 and all full Stage-7,
Qwen and independent empirical release gates remain open. This is prerequisite
implementation progress, not phase or release completion.

Final canonical prepush passes on the committed code: format/projection drift,
bare-metal compilation, default/all-features Clippy, Windows GNU cross-check
and actionlint. Local ShellCheck is absent, explicitly warned and not claimed.

## Progress 2026-10-10 — production CPU semantic execution

Public code `ee03b86faa346a70b6707e3a384717ed0015d62e` connects production
CPU upload/matmul/gather to canonical owned additive tensors and the typed core
reference semantics. New core DenseView replaces duplicate reference dense
execution loops and is shared with CPU. Payload reservations are fallible;
declared scale precision remains exact; invalid IDs and shapes fail before
writing. This is scalar execution with decoded payload byte reporting, not
packed SIMD/residency or model-memory qualification.

The actual CPU upload tests first fail at its missing semantic method; final
four tests pass, including real D2/B3/S34 payload roundtrips over three bases,
every currently admitted law, ownership, malformed inputs and foreign handles.
Committed regression suite: 474 passed, 0 failed, 6 declared benchmark/Qwen
artifact-dependent ignores. Two consumer compile-fail doctests pass. Canonical
prepush passes format/projection/bare-metal/Clippy/Windows/actionlint checks;
local ShellCheck is explicitly absent. Previous-source CI and wheels at
`89e244be` pass, but current-source hosted checks remain required.

Report: `docs/research/cpu-semantic-tensors-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/cpu-semantic-ee03b86f-20261010`.
Caps/native-only/emulation/admission, all-backend execution, packed/per-tile
residency, load-time binding and remaining P0–P7/Qwen/empirical release gates
remain open. No phase, physical-performance or release clearance is claimed.

## Progress 2026-10-10 — semantic capability and checked upload

Public code `25592183245411c4d85439c867f74107d93314e8` implements shared
Rust schema types for Native/Emulated execution, per-view payload capabilities
and upload policy, with generated JSON Schema projections. The object-safe
checked-upload guard refuses undeclared support, non-native execution under
native-only, and payload budgets before upload; it rejects inconsistent actual
buffer sizes afterward. ISA flags never imply semantic support. Canonical
scale-precision validation is reused without allocating and before copying.

CPU/reference declare direct scalar support for current laws and G32/G128;
G64/G256 remain serializable but undeclared in the checked execution path.
Three consumer tests execute 60 frozen combinations per backend (120 total),
including all current plane counts, three bases, multiple/ragged groups, budget
boundaries and malformed inputs. Two spec controls establish zero uploads on
policy rejection; they do not establish a working accelerator emulation tier.
Committed regression suite: 492 passed, 0 failed, 6 declared benchmark/Qwen
ignores. One format doctest passes; the other named crates have none. Canonical
prepush passes, with local ShellCheck explicitly absent. Initial contract,
fixture and Clippy failures are retained without changing production math or
weakening warnings/thresholds. Previous-source hosted workflows at `a818bdfa`
all pass; current-source hosted results remain required.

Report: `docs/research/tensor-capability-admission-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/tensor-admission-25592183-20261010`.
Raw upload remains policy-unchecked during migration. CLI/NN/serving wiring,
typed emulation events, actual all-backend emulation, aggregate physical-memory
admission and full conformance remain. Payload accounting excludes allocator,
scratch, KV and other tensors. This is D8/D9 prerequisite progress, not P2,
performance, model-memory, SOTA or release clearance. Remaining P0–P7, Stage-7,
Qwen language/MTP, physical training/backend, serving/security, RC/zoo/community,
independent empirical gates and human authorization remain open.

## Progress 2026-10-10 — shared CUDA dense execution prerequisite

Public code `f85e4aadf1e3e5ad2a9fc8349af710b2d9c69c55` implements dense
f32 capability/upload/matmul/gather through the shared tensor interface on real
CUDA. Handles retain only device weight storage and their owning stream/context;
foreign instances and CPU/legacy handle types fail closed. Empty geometry avoids
driver allocation/launch; malformed shapes/IDs and int32 indexing bounds are
validated before writes. Matmul reuses the unchanged exact-f32 GPU training
kernel with unit scales, not TF32, CPU fallback or ternary clipping. Gather copies
selected device rows. Originally dense support is Native; additive remains
explicitly unsupported until the separate emulation adapter is implemented.

Initial two physical tests fail at UnsupportedTensor; three final committed
tests pass without self-skip, including eight shape cases against the shared
core oracle at unchanged 1e-4 tolerance. Compute Sanitizer executes all three
and reports zero errors. CPU/foundation/default-CUDA regression: 502 passed,
zero failed, six declared microbenchmark/Qwen artifact-dependent ignores. Scoped
CUDA Clippy and canonical prepush pass; local ShellCheck is absent and warned.
Verification invocation `ceaf2acd56914a8d876de3ddc895e5dc` is terminal success.
Previous `a86c406e` source has all five hosted workflows green; new-source hosted
checks remain required. The recorded BitNet fixture path is absent, so no fresh
D14 decode/perplexity performance clearance is claimed.

Report: `docs/research/cuda-semantic-dense-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/cuda-semantic-f85e4aad-20261010`.
This establishes a GPU prerequisite for explicit additive-to-dense upload, not
all-backend emulation, native packed semantic kernels, physical-memory admission,
Qwen chat acceleration or P2/release completion. Remaining: typed emulation events
and checked policy wiring; all-backend/basis conformance; unified loader/runner,
container/schema/engine/migration/evidence P0–P7; full Stage-7 and official Qwen
language/MTP quality/runtime/physical-byte/reproduction; physical training and
backend matrix; serving/security; RC/zoo/docs/community; independent clearance
and explicit human activation. No model or campaign payload was modified.

## Progress 2026-10-10 — explicit CUDA additive emulation and typed upload

Public code `c4ce8d3114faec3a2eaf8bc2f9d69254ad80aef9` implements additive
GPU emulation through the shared tensor interface: exact-scale validation,
G32/G128 admission, expanded f32 payload accounting, one-time upload expansion,
device-only owned weights, shared host activation/inverse-gather basis transforms
and existing unchanged CUDA GEMM. Nonfinite expansion fails before device transfer.
Native-only and budget checks reject before upload. Native packed/resident decode
kernels are unchanged; no packed speed/memory saving or Qwen chat gain is claimed.

Shared frozen vectors replace the CPU-local harness and execute 180 combinations
each on CPU, reference and GPU (540 total), over all current law/plane counts,
three bases and three codec metadata variants. Inputs are decoded views, not
540 packed-file roundtrips. Existing numerical thresholds remain unchanged.
Six committed physical tests pass without self-skip; Compute Sanitizer executes
all six and reports zero errors. Default regression: 511 passed, zero failed,
six declared microbenchmark/Qwen ignores. CUDA Clippy and canonical prepush pass,
with local ShellCheck absent and explicitly warned. Verification invocation
`0445afabbcff44efbbe928947cb51320` is terminal success. Initial unsupported
capability and import failure are retained. Previous-source `28eb0b0f` hosted
workflows all pass; new-source hosted and fresh D14 performance remain separate.

Schema-owned TensorUploaded has generated strict JSON projections and a
registered evidence event. A new runtime logged-upload facade refuses policy
failures without emitting success, drops handles on recording failure and records
explicit tier/checked payload bytes. Physical observations replay deterministic
roots; controlled tests prove failure cleanup, not release approval. Production
CLI/NN/serve adoption and aggregate physical-memory admission remain open.

Report: `docs/research/cuda-additive-emulation-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/cuda-emulation-c4ce8d31-20261010`.
No phase or full goal is complete. Remaining: logged policy wiring, native packed
semantic execution and other-backend emulation/conformance; schema/container/
engine/loader/resident runner/surface/migration/evidence P0–P7; full Stage-7 and
official Qwen language/MTP quality/runtime/physical-byte/reproduction; physical
browser/distributed/backend training; serving/security; fresh RC/packages,
audited zoo/docs/community; independent clearance and explicit human activation.

## Progress 2026-10-10 — physical WebGPU semantic tensors

Public code `89b4535e1175038b571b3acf6ca6b2137f1c570f` extends D8/D9
execution to wgpu: device-owned dense f32 handles, explicit additive emulation,
one-time stored-basis expansion, host shared basis/inverse-basis transforms,
plain WGSL GPU GEMM and device gather copies, with no retained host shadow or
CPU GEMM fallback. Exact backend-instance ownership, device binding/index/grid
limits, checked native-only/budget policy and expansion-overflow rejection are
tested. The physical-device descriptor now names the selected adapter instead
of only `wgpu`; it is not a globally unique GPU UUID.

On the clean commit, NVIDIA Vulkan and Intel RPL-S Vulkan each execute six strict
semantic tests, zero failures/ignores, including 180 frozen decoded-view additive
combinations per adapter at unchanged tolerances. These are not packed-codec
file roundtrips. Concurrent callers, dense/zero/ragged shapes, wrong ownership,
invalid IDs, policy failures and deterministic logged uploads are exercised.
The existing 117-case portable-training test also passes on each adapter;
this does not qualify full model training, speed or browser execution.

Default regression: 501 passed, zero failed, six declared benchmark/Qwen
artifact-dependent ignores. Scoped wgpu Clippy and canonical prepush pass
(format/projections, actual bare-metal compile, default/all-feature Clippy,
Windows GNU check, actionlint); local ShellCheck remains absent and warned.
Verification invocation `b3e2e9f3c3714d278a08cfda54d1d8e2` is terminal
success. Initial missing capability and generic physical-device receipt failures
are retained. All five previous-source hosted workflows at `e00c26e5` pass;
new-source hosted checks remain separate. CUDA/NN and legacy shaders are unchanged.

Report: `docs/research/wgpu-semantic-tensors-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/wgpu-semantic-89b4535e-20261010`.
No phase or full goal is complete. Expanded f32 payload budgets exclude
transient/driver/KV/aggregate memory and earn no packed-memory reduction credit.
Production facade adoption, native packed semantics, remaining backend/browser
conformance, schema/container/engine/loader/resident runner/surfaces/migration/
evidence P0–P7, full Stage-7 and official Qwen language/MTP quality/runtime/
physical-byte/reproduction, distributed/physical training, serving/security,
fresh RC/packages, audited zoo/docs/community, independent clearance and explicit
human activation remain open. No campaign or model payload was modified.

## Progress 2026-10-10 — shared lifetime-bound payload admission

Public code `6c7343c2b51f02f2cd33af1158eb9a3c6646bd74` adds D9's shared
owned-payload ledger and an admitted logged-upload facade. An atomic reservation
is acquired before upload and attached to the returned backend-compatible
handle. Budget clones coordinate; tied consumers sharing one Arc count once;
buffer destruction precedes lease release. Upload/evidence failures, inaccurate
payload declarations and capability drift drop buffers/release leases without
new successful observations. One shared per-tensor policy validator preserves
native-only and per-tensor limits. The original facade remains compatible.

This is not complete physical/model-memory admission. Independent ledgers and
unguarded uploads do not coordinate. Host expansion, scratch, output/readback,
KV and driver/allocator overhead need separate reservations; misreporting
backends are rejected after allocation rather than physically prevented from
allocating. Whole-model preflight and production CLI/NN/serve wiring remain.
Serving's existing admission module governs principal/request rates, not weights.

Five controlled facade tests plus one arithmetic unit test cover final-owner
lifetime, buffer-drop ordering, limit reuse/no eviction, concurrent uploads,
policy/shape/schema/backend failures, mismatch/drift, overflow and zero leases.
Seven strict semantic tests pass on each NVIDIA/Intel Vulkan adapter, including
real GPU execution through admitted/tied handles and 180 unchanged decoded-view
additive combinations each. The 117-case training test passes on each adapter;
six existing CUDA semantic tests also pass. CUDA/NN and all kernel arithmetic
are unchanged; this is not a new CUDA aggregate-admission or decode-speed result.

Default regression: 517 passed, zero failed, six declared benchmark/Qwen
artifact ignores. Scoped Clippy and canonical prepush pass (format/projections,
actual bare-metal, default/all-feature Clippy, Windows GNU, actionlint); local
ShellCheck remains absent/warned. Verification invocation
`c7f19c3538c24a5f837808b0a1da1cf0` is terminal success. Initial missing
public-interface failure is retained. All five previous-source hosted workflows
at `92790963` pass; new-source hosted/independent clearance remains separate.

Report: `docs/research/shared-tensor-payload-budget-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/tensor-budget-6c7343c2-20261010`.
No phase or full goal is complete. Remaining: production policy/evidence wiring
and full memory preflight, native packed/other-backend execution, schema/container/
engine/loader/resident runner/surfaces/migration/evidence P0–P7, full Stage-7 and
official Qwen language/MTP quality/runtime/physical-byte/reproduction, physical
browser/distributed/backend training, serving/security, fresh RC/packages,
audited zoo/docs/community, independent clearance and explicit human activation.
No campaign/model payload, dependency, schema or numerical threshold changed.

## Progress 2026-10-10 — native packed CPU semantic tensors

Public code `c68fb6545bf63e0c2a53c78e2c5996a622459e31` replaces decoded
CPU tensor residency with one canonical packed D2/B3/S34 plane/scale payload.
Stored f16/f32 scale bits are retained exactly and widened on use. Matmul reads
symbols directly with add/subtract/skip in the unchanged reference sum order;
independent output rows use rayon. Gather uses the inverse shared core basis.
No full decoded-trit/dense-weight shadow or per-call decode buffer exists. One
caller-owned format codec seam removes per-plane upload allocations, sharing
canonical encoders with the existing allocating functions. S34 structure is
validated before capability/admission/allocation; unknown groups remain rejected.

Six new production-seam tests include 31,080 exhaustive-symbol cases, 180 ragged
multi-group/plane cases and 1,320 larger rotation cases in one/four-thread pools;
outputs/gather bits match the unchanged core reference. The 180-combination
frozen CPU/reference tests keep numerical tolerances unchanged. Actual admitted
CPU execution checks 10 packed bytes versus 16 decoded source bytes, shared
20-byte admission, tied handles, rejection without success events and release/
reuse. The added codec-buffer test checks canonical bytes and failure before
mutation. New test authoring corrected an S34 byte literal; no existing vector
changed. Cargo changes only existing schema/evidence dependency placement/list,
not dependency versions, schema, laws, CUDA/NN or resident kernel arithmetic.

On the clean code commit: default regression 524 passed, zero failed, six declared
benchmark/Qwen artifact ignores; scoped Clippy and canonical prepush pass
(format/projections, actual bare-metal, default/all-feature Clippy, Windows GNU,
actionlint). Local ShellCheck remains absent/warned. Verification invocation
`d209bb929cc54583aa8df02231e244ce` is terminal success. Feature-gated
GPU bodies execute no cases in this default command; no new GPU or browser
qualification follows. All five previous-source hosted workflows at `f32fbacb`
pass; new-source hosted and independent release clearance remain separate.

Report: `docs/research/cpu-packed-semantic-tensors-2026-10-10.md`; archive:
`/home/brianklam/Projects/Tritium/archive/verification/cpu-packed-c68fb654-20261010`.
This is P2 prerequisite progress only. Payload bytes exclude allocator/handle
overhead, shared tables, source view, outputs/scratch/rayon/KV/driver state; not
a model-wide RSS, speed or 10x claim. Production loaders remain legacy. Remaining:
SIMD/native GPU/other backends, all P0-P7 container/schema/engine/loader/runner/
surface/migration/evidence gates, production full-memory admission, Stage-7 and
official Qwen language/MTP quality/runtime/bytes/reproduction, physical/browser/
distributed training, serving/security, same-source RC/packages/zoo/docs/community,
independent empirical clearance and explicit human activation. No phase or full
goal is complete; no campaign/model artifact was changed.

## Progress 2026-10-10 — shared backend tensors in actual NN/HF execution

Public code `762054f52e2b7d04dd5a1bbad858e77f41088e36` adds `TensorLoader`
and immutable shared `Linear` handles through the existing admitted/logged tensor
upload. Projection, original-coordinate embedding gather and tied logits use
the same opaque tensor contract. Clones share one payload budget lease; no
host readback/downcast/fallback is introduced by the NN module. New opt-in
`ModelWeights::load_hf_admitted` / `ModelRunner::from_hf_admitted` seek-read and
upload one 2D tensor at a time through the existing canonical model assembly;
1D vectors remain validated host data. Failed assembly drops all unpublished
weights, retaining earlier tensor observations without a whole-model verdict.

This is transitional P4 prerequisite implementation, not an additional final
loader ecosystem. Legacy dense-master loaders remain unchanged for fitting,
training and the numerical oracle until their consumers migrate. Opaque weights
are explicitly rejected by old master-extraction adapters. Backend/core/schema/
format/CUDA kernel sources, admitted laws, activation modes and numerical
tolerances are unchanged; no dependency version changed.

On the clean source commit: NN regression 166 unit plus four integration tests
passed, zero failed. Real RTX 4090 integration with `TRITIUM_REQUIRE_CUDA=1`
passes five tests, including six file-backed HF model executions and 18 bit-exact
prefill/cached-decode logit comparisons against the unchanged dense runner.
CPU and reference cover twelve variants each: Llama/Qwen2 bias/Qwen3 QK-norm,
tied/untied head, head widths four/six. These are synthetic small fixtures, not
pretrained Qwen quality or performance. Tests also cover aggregate lifetime
admission, registered evidence verification, invalid geometry/IDs/weights,
missing later tensors, budget exhaustion and complete unpublished-payload release.

Backend regression: 524 passed, zero failed, six declared benchmark/model/master
ignores. Scoped NN Clippy and canonical prepush pass format/projections, actual
bare-metal, default/all-feature Clippy, Windows GNU and actionlint. ShellCheck
remains absent/warned. Verification invocation
`954c6dfc8b784bd6ab31d60deb465d2b` reached terminal success. All five prior-source
hosted workflows at `9186200d` pass; new-source hosted/independent clearance is
separate. The BitNet-2B4T P0/P4 fixture remains absent: required quiet five-run
decode performance and trace gates stay UNKNOWN, not waived or passed.

Report: `docs/research/nn-backend-tensor-loading-2026-10-10.md`; custody archive:
`/home/brianklam/Projects/Tritium/archive/verification/nn-tensor-loading-762054f5-20261010`.
Weight payload admission excludes source decode, host vectors, scratch, KV,
allocator/driver overhead and full-model peak preflight. Host-orchestrated GPU
execution makes no resident throughput/no-transfer/physical-memory claim.

Remaining: `.trit` typed manifest/per-tile/stream/shard/migration/model loading;
one engine/calibration/direct-fit allocator; native/SIMD backends and resident
executor/architecture/runner consolidation; thin surfaces and legacy deletion;
full-memory preflight; Stage-7 recipe freeze/solver evidence and official Qwen
language-plus-MTP PTQ/refined quality/runtime/physical-byte/reproduction gates;
physical browser/backend/distributed training; serving/deployment/security;
same-source RC/packages/audited zoo/docs/community; second-machine reproduction,
independent empirical clearance and explicit human activation/publication smoke.
No phase or full goal is complete. No campaign or model artifact was changed.

## Progress 2026-10-10 — typed `.trit` model bindings

Public code `025435674fb83dde5763c485bda5d6fb4d79705c` adds shared Rust
model/tensor/level/asset/shard/ancestry metadata and a canonical typed CBOR codec.
Detailed field profile: ADR 0054 **PROPOSED**, not owner-accepted or release-
admitted. Generic `.trit` envelopes no longer have to stand in for model metadata:
the explicit typed consumer validates complete inventories, names/references,
geometry/plane counts, all-level payload kind/dtype/length/finite/canonical-codec
consistency, and true imported prefixes using logical trits/exact scale bits.
Borrowed original-directory indexes share stored payloads across level references.
Recorded direct-fit ancestry does not verify external evidence or self-approve a
quality claim. No semantic ModelId is invented from a blob or package hash.

Eleven generated JSON Schemas join the drift checker. Seven existing projections
gain unknown-object-field rejection through their owning serde generation; their
recognized fields/tags, law registry, numeric payloads and frozen vectors remain
unchanged. Normative CDDL/layout/Python/TypeScript and a canonical human JSON view
remain obligations. Sharded/per-tile/entropy metadata is representable, but this
reader explicitly rejects those unavailable payload capabilities. Additive checking
temporarily decodes one tensor (two for prefix checks), not mmap/streaming or
whole-model memory admission. Actual config/tokenizer execution admission and
whole `.trit` model loading are still the next implementation slice.

Seventeen public-interface tests cover real packages, all dense precisions,
18 free/group codec-precision-basis cases plus tied-group/tensor-wide laws, exact
scale/code corruption with recomputed hashes, genuine cross-codec prefixes and
false claims, strict/hostile metadata, shared borrowing, structural failures and
explicit unavailable capabilities; bounded arbitrary-byte property testing is
not full fuzz/security qualification. New fixture authoring corrected missing
S34 zeros and a tensor-wide plane count above its existing one-plane cap, without
changing validators, old vectors or numerical tolerances.

Exact-commit verification invocation `f3859b8e1e7a49e98fe51cb82afc70a3`
reached terminal success: foundation/backend 541 passed, zero failed, six declared
benchmark/model/master ignores; NN 166 unit plus four integration passed; strict
RTX 4090 HF-loading regression five passed. The latter is unchanged synthetic HF
execution, not typed `.trit` GPU loading or pretrained Qwen quality. Scoped Clippy,
actual bare-metal alloc+serde compile and canonical prepush pass (fmt/projections,
bare-metal foundations, default/all-feature check-only Clippy, Windows GNU,
actionlint); ShellCheck remains unavailable/warned. All five prior-source hosted
workflows at `e22c1bf5` pass; new-source hosted/independent release clearance is
separate. Missing BitNet decode fixture leaves five quiet runs/trace baseline UNKNOWN.

Report: `docs/research/trit-model-manifest-2026-10-10.md`; custody archive:
`/home/brianklam/Projects/Tritium/archive/verification/model-manifest-02543567-20261010`.
This is P1/P4 prerequisite progress only. Remaining: owner-accepted profile,
semantic identities/vectors and all projections; complete `.trit` loader plus
shards/per-tile/entropy/stream/mmap/verified migration; unified engine/calibration/
direct-fit allocator/frontier fitting/refinement; native/SIMD backends and resident
architecture/hybrid DeltaNet/MTP/runner; thin surfaces/evidence views/legacy deletion;
full-memory preflight/performance; Stage-7 recipe freeze/solver evidence and official
Qwen language-plus-MTP quality/task-retention/runtime/physical-byte/reproduction;
physical/browser/distributed training; serving/deployment/security; same-source
RC/packages/audited zoo/docs/community; second-machine/operator independent
clearance, signing, human activation/publication smoke. No phase or full goal is
complete. No campaign/model artifact was changed; old scratch deletion is pending.

## Progress 2026-10-10 — shared typed-package model execution

Implementation `29570d06acdc90748d5df09b279a7db570eb5e82`, verified code tree
`81d244c53849a5561ea154225e50b4f029d526ae`, advances D8-D10/D12. One
ModelSource selector routes indexed HF and typed `.trit` bytes through the shared
standard-model builder, architecture feature detector and admitted tensor uploads.
Existing HF admitted helpers delegate. With the tokenizer feature, `tritium_nn::load`
returns an actual HF tokenizer, architecture variation data and shared runner.
Config/geometry/coverage, assets/special tokens, vocabulary bounds, payload budget,
native-only policy and registered evidence fail closed; unpublished handles release.

Uniform/raw additive matrices, all three dense storage precisions and tied
embedding/head handles execute without retained source-model shadows. Package bytes
are borrowed during loading. Config/tokenizer input limits are not full-memory
admission. Coverage and vocabulary checks are not all-before-allocation preflight.
No semantic ModelId/load receipt, hybrid/MTP executor, native additive CUDA, mmap,
shards/per-tile/entropy or migration/deletion is claimed. ADR 0054 remains PROPOSED.

Exact-tree invocation `cf94241ff6cb444f8632b320996a82ce` reached terminal success:
foundation/backend 541 passed, zero failed, six declared ignores; NN default
166 unit plus eight integration; tokenizer 167 plus ten; strict real CUDA/tokenizer
12 integration. CUDA cases use RTX 4090 and explicit emulation/native-only policy;
these synthetic fixtures are not pretrained Qwen or speed/memory/quality evidence.
Scoped real-feature Clippy, warning-denied rustdoc and canonical prepush pass.
ShellCheck remains unavailable/warned. The original rustdoc failure is retained;
a qualified pre-existing link fixed it without weakening the gate.

Report: `docs/research/trit-model-loading-2026-10-10.md`; custody archive:
`/home/brianklam/Projects/Tritium/archive/verification/model-loading-81d244c5-20261010`.
All five prior-source hosted workflows at `3d6f8e89` pass; new-source hosted and
independent empirical clearance are separate. Missing BitNet leaves quiet decode/
trace gates UNKNOWN. Remaining: accepted profile/identities/projections/full loader,
shards/per-tile/transport/stream/mmap/migration; unified engine/calibration/direct-fit
allocation/frontier fitting/refinement; native/SIMD and resident architecture/hybrid/
MTP/runner/full-memory/performance; thin surfaces/evidence views/legacy deletion;
Stage-7 recipe/solver/refinement/auxiliary evidence and official Qwen language/MTP
quality/runtime/bytes/reproduction; physical/browser/distributed training;
serving/deployment/security; fresh same-source RC/packages/audited zoo/docs/community;
second-machine/operator independent clearance, signing, human activation/publication.
No phase or full goal is complete. No old scratch or campaign artifact was deleted.

## Progress 2026-10-10 — candidate logical tensor/model identities

Implementation `cd6660b4bbef12a1e03466697120984d4fac4f25`, verified code
`e82c7d9fdce010bce05098fc9571b552ce97c095`, adds Rust-owned candidate
preimage metadata/generated JSON Schemas and checked per-level ModelId/tensor
digest getters. All-level validation derives IDs from logical trits/exact stored
scale bits or finite raw dense bytes. Names, architecture, every named asset,
geometry/law/precision/basis/actual planes participate; physical codecs/transport,
unused capacity, level labels/provenance, other levels and legacy aliases do not.
Existing PackageId/BlobId and immutable legacy identities remain unchanged.
Profile ADR 0054 stays PROPOSED, without owner acceptance or release freeze.

Five public-interface tests bring manifest coverage to 22, including repacking,
all identity-affecting mutations, RHT block/seed/domain, aliases/independent levels
and four fixed preimages. A separately executed Python/cbor2 canonical encoder
assembles independent preimages and agrees on dense/additive/tied/model vectors.
This is implementation-level cross-encoder agreement, not independent human
acceptance or empirical quality/release clearance. Existing numeric vectors,
tolerances, laws and parser bounds are unchanged.

Exact-tree invocation `cbf051a96eeb42149e848929bd36b8f0` reached terminal success:
foundation 546 passed, zero failed, six declared ignores; default NN 166 unit plus
eight integration; tokenizer 167 plus ten; strict real CUDA/tokenizer twelve
integration. Scoped Clippy, warning-denied docs, actual bare-metal alloc+serde
and canonical prepush pass; local ShellCheck remains unavailable/warned.
Original missing-interface/fixture failures and the first strict-rustdoc failure
are retained; final code repairs only the pre-existing private GGUF doc link.
All five previous-source `285c0569` hosted workflows pass; new-source hosted and
independent empirical release clearance remain separate. Missing BitNet leaves
quiet decode/trace gates UNKNOWN. CUDA regressions are synthetic execution, not
pretrained Qwen/native packed CUDA/memory/throughput qualification.

Report: `docs/research/trit-semantic-identities-2026-10-10.md`; custody destination:
`/home/brianklam/Projects/Tritium/archive/verification/semantic-identities-e82c7d9f-20261010`.
Hash staging uses 1024 bytes plus serialized metadata/digest inventories; additive
validation still decodes a tensor and prefix checks can decode two. Full peak-
memory/preflight, stream/mmap, per-tile/shard/transport, LoadedModel receipts,
HF identities and verified legacy migration remain work. No old cache/campaign
artifact, recipe or model weight was changed.

No phase or full goal is complete. Remaining: accepted/frozen profile/identities/
all projections; complete loader/receipt/shards/per-tile/transport/stream/mmap/
migration/legacy deletion; unified engine/calibration/direct-fit allocator/frontier
GPU/out-of-core/refinement and thin surfaces/evidence views; native/SIMD backends,
resident architecture/hybrid DeltaNet/MTP/runner/full-memory/performance; Stage-7
recipe/solver/refinement/auxiliary evidence and official Qwen language/MTP quality/
task-retention/runtime/physical-byte/reproduction; physical browser/backend/
distributed training; serving/deployment/security; fresh same-source RC/packages/
ONNX/Colab/audited zoo/docs/community; second-machine/operator independent
clearance, signing, human activation/publication smoke.

## Progress 2026-10-10 — actual load identities and recorded receipt views

Verified code `952855de1a2d2867b6a29e8f9f7bd2ec9bcc5135` binds the actual text
load result to schema-owned `ModelLoaded`/`LoadedSourceIdentity` and a registered
immutable envelope/observation view. Typed sources retain checked package/model/
explicit-level identity without rereading bytes or rewriting old receipts; HF
identity is explicitly MissingCapability, never a path/hash substitution.
The view describes initial load, not future mutable state, completed-run root,
fit provenance, physical memory/performance or release clearance. ADR 0054 is
still PROPOSED. Failed final recording drops unpublished runner/payload leases;
prior upload observations remain without a successful model-load event.

One shared replay fold verifies chains/root/known version/strict payload; CLI
verify/view call it without a second schema or changed output shape. Payload
errors expose only category, not untrusted contents. Two JSON projections are
generator-owned. Six evidence tests and two CLI tests cover recording/replay,
tampering, future/hostile schemas, unknown identity/no invented receipts and
unchanged failure sequence. Actual text tests verify binding/replay on CPU/
reference/CUDA. Nine selected-level loads across three codecs prove content
aliases/distinct levels and exact package binding; both HF/typed final-recording
failure release all unpublished payloads. Existing numerical tolerances stay fixed.

Invocation `46308a8a060440108c544069bf8613d5` is terminal success: foundation
552 passed, zero failed, six declared ignores; default NN 166 unit plus eight
integration; tokenizer 167 plus twelve; strict CUDA/tokenizer fourteen integration;
full CLI sixty pass, one external-BitNet ignore. Scoped real-feature Clippy,
warning-denied docs, actual bare-metal alloc+serde, unchanged independent candidate
vectors and canonical prepush pass. ShellCheck remains unavailable/warned.
Initial missing interface/package wrapper/test import/clone-lint failures and
projection invocation error are retained without gate relaxation. All five
previous-source `8cd23356` hosted workflows pass; new-source hosted and independent
empirical clearance are separate. BitNet repack/quiet decode/trace remain UNKNOWN.

Report: `docs/research/trit-model-load-evidence-2026-10-10.md`; custody destination:
`/home/brianklam/Projects/Tritium/archive/verification/load-evidence-952855de-20261010`.
No phase/full goal is complete. Remaining: accepted/frozen profile/all projections,
full preflight/HF identity/shards/per-tile/transport/stream/mmap/migration/legacy
deletion; unified engine/calibration/direct-fit allocator/frontier GPU/out-of-core/
refinement/thin surfaces/shared tracing evidence; native/SIMD/resident architecture/
hybrid DeltaNet/MTP/runner/full-memory/performance; Stage-7 and official Qwen
quality/task-retention/runtime/physical-byte/reproduction; physical browser/backend/
distributed training; serving/plugins/deployment/security; fresh same-source RC/
packages/ONNX/Colab/audited zoo/docs/community; independent second-machine/operator/
security/signing clearance and explicit human activation/publication. No old cache,
campaign, recipe or model artifact was changed.

## Progress 2026-10-10 — shared model metadata preflight

Verified code `a51ffc0426f0a2d5c4a7d736e007fc691607e0d1` moves config,
exact complete name inventory, matrix/vector shapes, storage and tokenizer-ID
admission before backend upload. One private standard-transformer description
drives both metadata preflight and actual legacy/shared assembly, not a second
schema or fake-model dry run. Prepared loading retains parsed config/spec and
selected typed source or already-open HF shard readers. Admitted HF rejects
extras; legacy dense-master load_hf remains a separate compatibility consumer.
This is not a frozen HF snapshot or HF content identity. Payload reads/finiteness,
capability, policy and payload-budget failures can still occur during assembly;
unpublished leases drop, prior genuine upload observations remain.

The recorder's proposed nonmutating `check_emit<E>` factors current registration,
version/span/parent/time/sequence checks into the same implementation used by
actual emit. It reserves nothing and validates no payload/ancestry or future
emission. Text loading checks both event contexts before source parsing; admitted
weights-only helpers check TensorUploaded. Missing registration now rejects early.
No evidence wire schema/identity, model payload, numeric tolerance/default,
resident kernel, recipe or frozen gate changed. ADR 0054 remains PROPOSED.

Invocation `66e78afdecc347b7867b616f9f8b3272` is terminal success: 553
foundation tests, zero failures, six declared ignores; default NN 166 plus nine,
tokenizer NN 167 plus thirteen, strict CUDA/tokenizer fifteen integration; CLI
sixty with one external-BitNet ignore. Real-feature scoped Clippy, warning-denied
docs, actual bare-metal schema alloc+serde, unchanged independent candidate identity
vectors and canonical prepush pass. ShellCheck remains unavailable/warned.
Upload-probe tests count actual CPU upload calls on metadata/tokenizer/registration
rejection; thirty HF invalid-inventory cases span three architectures and both
head modes. Seven evidence tests include nonmutating precheck/unchanged sequence.
Original red rejection tests and intermediate expectation/EmptyRun test failures
are retained. Existing legacy assembly consumes the same description: path parity
is regression evidence, not independent architecture/model verification. Real
CUDA tests use synthetic models; additive CUDA is still Emulated. All five hosted
jobs on prior source 17b35699 pass; new-source hosted results are separate.

Report: `docs/research/trit-model-preflight-2026-10-10.md`; custody destination:
`/home/brianklam/Projects/Tritium/archive/verification/model-preflight-a51ffc04-20261010`.
This clears no full phase or empirical release gate. Full remaining scope:
accepted/frozen profile/all projections; HF identity/full source/caps/memory
admission, shards/per-tile/transport/stream/mmap/migration/legacy deletion;
unified Engine/QuantPlan/calibration/direct-fit allocator/SALT/QTEA/ExTernD/TWLA/
frontier GPU/out-of-core/refinement/thin surfaces/bounded tracing evidence;
native/SIMD/resident architecture/hybrid DeltaNet/MTP/runner/full-memory/quiet
performance; Stage7 recipe/solver/refinement/auxiliary evidence and official Qwen
language+MTP quality/task-retention/runtime/physical-byte/reproduction; physical
backend/browser/distributed training; serving/plugins/deployment/security/human
acceptance; fresh same-source RC/packages/ONNX/Colab/docs/tutorials/audited zoo/
community; independent second-machine/operator/security/signing clearance and
explicit human public activation. BitNet repack/quiet decode/trace remain UNKNOWN.
No older caches, campaign, recipe or model artifact were changed.

### Progress 2026-10-10 — durable cache transport candidate

### Progress 2026-10-11 — calibrated complete model conversion candidate

Recorded per-tensor bea5a0d4 is published with ordinary hooks; its exact committed
all-target/canonical verifier and normal push both exited0. Hosted exact-source
CI38113909117 is terminal SUCCESS; physical backend, real-model serve, fuzz and
performance jobs were skipped. Local ShellCheck remains missing. Full controls,
terminal logs and hosted job JSON are archived under recorded-calibrated-bea5a0d4-20261011.
No empirical gate or profile acceptance follows from those software results.

ADR0062 is a separate proposed complete calibrated-model lifecycle. The owned
candidate reuses the terminal cache checkout at clean bea, with one common
borrowed request view, validator, conversion/blob/package/sink path and receipt
fold. It does not replace actual row-specific caches with an Identity/raw-Gram
projection or fake v1 event. In-memory and bounded .trit providers consume real
immutable cache data. Actual consumed original identity must match model/cache
context before calibrated completion/publication; complete fit-class/output
ancestry is checked on replay and actual package admission. File loading drops
the previous decoded cache before the next pair, but whole encoded/decoded
overlap and other residency remain; this is not complete RSS/spool/mmap admission.

Twenty actual model-engine tests pass, including 24 precision/partition/consumer
contexts through both cache adapters. Cache-file, duplicate/missing inventories,
source/assets, budget and recomputed-chain source/fit/version/root faults reject.
The actual bea production engine and candidate produce identical package/log/
identity bytes in nine original-precision x Identity/Gram/dense conversions.
Both execute one shared caller fixture against their real production code;
no numerical/model/hash implementation is copied. Existing safetensors/tokenizer/
Reference/CPU execution test passes both plain and calibrated synthetic Qwen3
paths. This is not real Qwen quality/recipe truth or physical backend clearance.
Five new JSON projections are generated; old projections are unchanged.

The first guarded scoped run passed74 tests, then failed Clippy collapsible_if.
The failed log/exit/source are preserved; only the validator conditional was
simplified, with unchanged admission rules. Corrected scoped invocation
26a3f0f4a119494095024cab95026354 is terminal exit0: all74 tests, strict Clippy/
docs/drift, actual alloc+serde bare-metal schema, fmt, final differential bytes
and all source/status/HEAD guards pass. Original and corrected source/controls
are durably archived at
/home/brianklam/Projects/Tritium/archive/verification/calibrated-model-wip-20261011.

Candidate da4e68c2634430ba4cf37392118c05e0c823c501 is committed with ordinary
hooks, clean checkout, no bypass. Exact all-target/canonical verification is
terminal exit0 in tritium-calibrated-model-exact-20261011, launch invocation
90403f89e4a743ee92ed9e028ed3552f. All114 test summaries total818 passed,0 failed,
60 declared ignores; projection drift, canonical prepush, clean HEAD guards
and final nine-case actual-engine byte comparison pass. ShellCheck is missing
and explicitly warned, so actionlint is not complete workflow run-block lint.
Full committed source/controls/terminal logs and bounded result are archived
under calibrated-model-da4e68c2-20261011. Normal hook-enabled public push is
terminal exit0 in tritium-calibrated-model-push-20261011, launch invocation
dfb77e4b5bdd4ead8f8b8dd34ae8f944. Remote feat/release-input-admission was
independently reread at exactda4; the writer remains clean. Push log/exit are
archived and byte-compared. Hosted exact-source CI38116845725 is terminal
SUCCESS, as are wheels/docs/CodeQL/capstone CPU smoke; full terminal job/workflow
JSON is archived. Real-model serving, physical CUDA/ROCm/Metal/Vulkan, fuzz and
performance jobs were skipped and remain separate empirical obligations.
No new worktree/build cache was created, main
and foreign research WIP are untouched, and no August caches/campaigns were deleted.

Next surface migration inspection at exactda4 (not an accepted new contract):
`engine/sources.rs::SafeTensorsWeightSource` already supports multiple seekable
shards and rejects duplicate tensor names. Reuse it; do not build a second shard
parser. The CLI's `convert.rs` still extracts a loaded architecture, calibrates,
applies the graph-level fold, runs shared ladder/legacy packing and writes a
legacy bundle plus folded dense norms. The fold also scales down-projection
inputs inversely into up-projection output rows (`nn/calibrate.rs::fold`), not
only projection columns into preceding norms. Migration must preserve every
paired change and original-source-to-derived-weight provenance; feeding folded
weights into the engine as if they were the untouched original is not admission.
Calibrated model conversion currently requires KeepDense bytes to be preserved,
so transformed norms cannot silently use that action. Put graph transformation
semantics and their evidence in the owning shared Rust module through an ADR
before replacing this path. Basis/group/ragged behavior, tied gather/head,
activation-aware decay/ramp/scale refit and current singular-metric fallback
must each be matched or explicitly amended, never silently dropped.

The Python `torch/ptq.py::convert` has three actual discriminants: QAT hard
conversion, live-module calibrated PTQ via `_fit_module`, and Qwen path-backed
PTQ via `reconcile_qwen36_ptq_packages`/the existing salt work store. A single
thin pyo3 adapter must preserve these contracts and real cache/source/alias
bindings; routing just one through a renamed entrypoint is not full migration.
First exercise the shared engine from actual CLI source/cache/sink adapters;
then migrate model-aware convert with the paired transform, bare quantize,
Qwen and Python/HF in the accepted P3 order. Gate with production legacy-vs-new
numerics and actual loaded execution, plus tamper/no-publication faults, and
retain all legacy producers until committed fixtures and both known campaigns
have verified numerical/artifact/receipt meaning. Existing software checks do
not replace the required real-model/performance A/B or release gates.

ADR0063 candidate (2026-10-11) now implements that first actual CLI filesystem
adapter in the owned codex/conversion-plan-cli writer at parentda4. Existing
convert gains explicit plain/calibrated typed-plan modes, mutually exclusive
with legacy flags, exact shard/asset/Gram/cache binding and mandatory explicit
conversion run identity. Numerical/source identity/log/package/publication work
delegates the actual shared engine. Existing multi-shard parser/cache decoder/
no-clobber sink are reused. Raw Grams are read lazily per requested tensor;
logical/file bounds are not full retained-process RSS. Command and conversion
evidence remain separate runs/roots, not a fabricated combined provenance tree.
Four actual command tests cover both plan classes, all3 original precisions,
engine byte parity, deterministic reruns, real raw-Gram identity and cache/source/
file/inventory/budget/destination rejection. Scoped4 passed them and the parser,
then failed strict chunk-conversion lint; earlier compile/parser/test-call failures
and source snapshots are archived. Corrected scoped5 ad72aa5235764a28a303ac3fa6a7780f
is terminal exit0: all5 narrow tests, strict all-target CLI Clippy and fmt pass.
Candidate5093e234f7c3146d4b9055f4dbf435a52c56e0df is committed with ordinary
hooks and a clean owned writer. Exact committed CLI/canonical verification is
terminal exit0 in tritium-conversion-plan-cli-exact-20261011, invocation
3f0e015f326349c4a401803f3f239083: 69 CLI/command tests passed, one declared
ignore, canonical fmt/drift/bare-metal/default and check-only all-feature Clippy/
Windows GNU/actionlint passed. ShellCheck was unavailable/warned. Normal hooked
push cbcd4017e974428b8a0ef2cd50ded897 is terminal exit0 with exact remote5093.
Hosted CI38118636184 is terminal FAILURE on native Windows large_enum_variant,
also reproduced through actual Windows GNU CLI Clippy. Docs/CPU smoke passed
separately, not the complete required CI aggregate. The ADR0063 repair amendment
boxes the flattened args and strengthens canonical cross-lint; actual Windows
lint and exact committed gates/normal publication must clear the repair.
Exact source/controls/terminal log/exit are archived under
conversion-plan-cli-5093e234-20261011. No new checkout/build cache or old-cache/
campaign deletion. Hosted checks,
paired model transformation/provenance, full legacy/Qwen/Python/HF/training
migration and the complete remaining scope above are unchanged obligations.

ADR0064 now records the next required seam: one shared paired salience module,
an explicit original A -> transformed dense B -> fitted C lifecycle and admitted
cross-stage lineage. A's raw bytes and B's actually transformed bytes have distinct
observed source identities; caches measured on B bind B. KeepDense on B means
preserve B, never unchanged A. Graph roles/order, exact f32 operations and source/
statistics/numerical-policy provenance cannot be hidden in a CLI source adapter.
Start with shared checked paired numerics and the actual legacy graph adapter,
then typed transformation/receipt/source admission, real folded cache capture,
model-aware CLI integration and both campaigns' verified migration. No invented
identity/cache/v1 observation or premature retirement is admitted. This is a
proposed migration contract, not owner acceptance or an executed recipe claim.
The candidate shared numerical module and actual NN graph adapter are implemented
on codex/paired-salience-fold. Initial scoped invocation7c2d6180cc534f6bb92735611fd2290c
failed101 on missing-debug-implementations for the public pair. Source/control/
failure log/exit are preserved in paired-fold-wip-20261011. Debug was added;
corrected invocation1005e77dff9f40b4b65fdcac439fce96 is terminal101 after all173
paired/NN graph/oracle/library tests and scoped strict Clippy passed: strict
rustdoc rejected unresolved alpha-comment link `0,1`. Second source/control/
failure log/exit/hash are archived. Corrected scoped3 invocation
1d47e2921eb740ee90f2bdbc1e59661a is terminal exit0:173 candidate tests,
strict scoped Clippy/docs/fmt/guards and18 actual cleanbea5 production fold
weight/norm byte comparisons pass. Temporary baseline probe removed/clean verified.
The numerical hashes were unchanged after fast-forwarding CLI repairb4d4ef28;
fold69067b79a370644cc6b949b313c350cefa0de3f0 committed with ordinary hooks.
Exact source/scoped controls/log/exit/actual oracle bytes are archived under
paired-fold-69067b79-20261011. Windows repair scoped verifier
69c768d6286d4dd7888316d3a8b7092f is terminal exit0: all69 CLI tests passed,
one ignore, Linux/Windows GNU lint/fmt/shell syntax/source guards passed.
Repair b4d4ef282f17ec37127543552c8790ca35a0f2a7 is committed clean with
ordinary hooks; exact CLI/canonical verificationceffe0c7539c41fe9435c8aca80a12f6
is terminal exit0 with69 tests/one ignore/full strict canonical including Windows
GNU workspace lint. ShellCheck remains unavailable/warned. Source/scoped/exact/
push controls/logs/exits are archived in cli-windows-size-b4d4ef28-20261011.
Normal public push7cbc390d15e64e6085ca92edab88982f is terminal exit0 with
exact remoteb4d4ef28 and clean source guards; native repair CI remains pending. Completed CLI
scratch144KiB was fully archived/compared then removed after all its jobs ended;
old caches/campaigns/shared targets/foreign WIP remain untouched.
Fold exactc88535a253cb4819a98f8639e619c285 is terminal101: combined-package
test compilation links a cached library missing actual committed new exports.
Single-package tests pass; minimized quantize+CLI selection repeats E0432. Cargo
metadata points at the correct checkout, but linked library dep-info omits the
salience module. Stable source-path namespace probeea46ecdfe00642adbcbbcddd76175daa
passes the same5 tests unchanged. This supports stale feature-selected shared-
cache artifacts, not a source fix. Failed/diagnostic logs are preserved. Full
original committed tests/docs/canonical rerun is live under
db66036ee0aa4cc099c9df838826a748 with the stable checkout namespace and existing
b2 cache; no new build directory or cache deletion. Next: complete corrected
exact/normal publication/native CI; integrate durable shared-cache source
namespace controls, then actual typed transform/capture/source/package lineage
and model-aware migration. No recipe/source lineage, complete CLI migration,
full phase or release clearance.

Full remaining scope: typed profile acceptance/all projections and thin CLI/HF/
Qwen/training producer migration, legacy fixtures and both campaigns' verified
migration; shared ladder-feedback/direct allocator, SALT/QTEA/ExTernD/TWLA/frontier
refinement, structured/lazy metrics, full RSS/source/cache/output spool/mmap/stream/
shards/per-tile/entropy and GPU/out-of-core; native SIMD/all-backend conformance,
resident Runner/architecture/hybrid DeltaNet/MTP/KV/tokenizer/full memory/quiet
performance; scalable Stage7 recipe/refinement/auxiliary work and official Qwen
language+MTP quality/task retention/runtime/physical bytes/independent reproduction;
physical hardware/browser/training/distributed coverage; serving residency/KV/
cancellation/concurrency/fault/latency/plugins/deployment/security/human acceptance;
same-source RC archives/wheels/ONNX/Colab/compat/docs/tutorials/audited zoo/community;
independent second-machine/operator/security/signing clearance and explicit human
public activation. The full ADR0033/0044 goal remains active and unchanged.

### Progress 2026-10-11 — actual calibration factors in direct fitting

Terminal committed-gate checkpoint (2026-10-11): parentc7 full verifier
05ac3aabc6034e79b09cbe76bd081570 and e65 changed-package/canonical verifier
e560a09293d04192bdbd8facf36f211f are inactive/dead, MainPID0, exit0; exact
clean HEAD guards passed. Their log/exit/terminal observations are durably
archived and checksum-verified. Parent additionally ran actual SmolLM2 with
30 layers/212 roles and relative-logit-range-error6.840371498e-6. Both canonical
entrypoints warned ShellCheck is absent: local actionlint is not complete
workflow run-block lint or hosted CI. No empirical release obligation cleared.

Normal public push of e65 to feat/release-input-admission completed exit0 in
tritium-calibrated-fit-push-20261011, invocation3bae95282615410d8811b0afb4179cde,
with ordinary hooks and reusedb2/jobs2. ls-remote confirmed exact e65; source
checkout remains clean. Push control/log/exit are archived and checksum-verified.
Next owned branch codex/calibrated-fit-observation reuses the terminal writer
checkout at e65; no new checkout/build cache. Proposed ADR0061 records the
separate typed calibrated observation and actual-cache entrypoint. Existing
v1 direct event, numerical fit/reducer/hash and release semantics stay unchanged.

Earlier launch observations below are historical, not current live handles.

Hosted exact e65 CI38112097700 is now terminal SUCCESS; archived full jobs JSON
and checksum verify. Required CPU/Linux/Windows/macOS, workflow lint, MSRV,
package/compatibility/ONNX/interops and check-only GPU legs are green. Real
model serve, Metal/CUDA/ROCm/Vulkan, fuzz and performance jobs were skipped;
none are empirical clearance. Docs, CodeQL, wheels and capstone CPU smoke also
reported terminal success in the current commit run listing. Both owned terminal
scratch directories were fully tar-compared/checksummed into durable archives,
then removed after no accessible process references; no August cache/campaign
or shared build cache was deleted. The dirty main checkout remains preserved
at328 with unchanged staged/unstaged hashes, while the public branch is at e65.

ADR0061 implementation candidate now includes CalibratedFitPlan, a separate
registered calibrated_levels_fitted@1 event/fold, actual-cache recorded consumer
and CLI typed-fold admission. Common cache reduction-plan construction, source
digest/output semantic hashing and old fit-output/JCS structural helpers are
reused, not copied. Generated JSON projections succeeded; no old projection
changed. Guarded first scoped check ef03bfc989d049d19ad752bdca5296e6 ended101:
new fixture1MB budget was below existing full-collector2.05MB admission. Existing
consumer/cache/transport4+4+7 tests passed; new recorded tests1/6 passed before
fixture budget rejection. Retained source/control/log/exit and corrected only
the new test's budget via the existing required_numeric_bytes calculation.
All15 other source/projection hashes are unchanged. Corrected invocation
7c331832574745bc9191a8321499b16a also ended101: 4/6 new tests passed, ragged
grouped cases needed1024 bytes of first-window packing scratch beyond the exact
retained-reducer base. Existing accumulate admission and its existing budget
mutation test already distinguish this; no production bug or weakened rule is
claimed. Retained all control/source/log/exit evidence. Changed only the fixture
to shared base requirement plus actual full cache payload bytes, a conservative
scratch allowance without copied reducer arithmetic.

Earlier launch observation: invocation01b9c0de31474879b70ee8ec03e2a3ac was live in
tritium-recorded-calibrated-check3-20261011.service on reused70/jobs2, now past
all27 quantization tests (6 new recorded,6 unchanged v1 recorded,4 numerical
consumer,4 cache,7 transport). Evidence/CLI tests, strict Clippy/docs, projection
drift and final source/status guards remain in progress. Candidate source,
projections and all three controls are archived/checksummed; both failed runs
are retained. No completed candidate gate, commit/public integration or
empirical qualification is claimed yet.

Latest terminal observation supersedes that launch: corrected01b9c0de ended0
with52 tests (27 quantization,16 evidence,9 CLI), strict four-package all-target
Clippy, three-package Rustdoc, generated drift/fmt and all exact source/status
guards intact. Archived terminal log/exit and hashes verify; all prior failures
retained. Normal commitbea5a0d4f007cb9ce19e6e2d9bb2f13ef6b4c24f is clean and
archived with complete source and exact expected-HEAD verifier. The new
tritium-recorded-calibrated-verify-20261011.service (invocation
b39e40461a0845da892e93e1cbca2de8) is confirmed live and runs three-crate all-target,
CLI evidence, projection drift and canonical prepush on reused70/jobs2. Its
guarded source stays unchanged; no public push or completed committed gate is
claimed at launch. Full remaining scope above/below remains unchanged.

Terminal correction and checkpoint: invocation365caf9cf20149fda0037e59665156db
ended101 after3/4 new tests passed. The new zero-Fisher test's undamped success
expectation contradicted existing DensePsdMetric::ZeroMetric admission, mapped
by the existing builder toInvalidKfacMetric. Retained original source/control/
log/exit, corrected only tests after terminal confirmation, and kept all three
production hashes unchanged. No PSD/tolerance/damping/fitter contract weakened.
Corrected613a0888beb14d92b290e89a6053fc53 ended0 with38 tests (4 new,4 cache,
16 collector,14 direct) plus strict all-target quantize Clippy/Rustdoc/fmt and
unchanged code/base guards. Normal commit
e65cce3c78538d8ed0f1af8c242d095d94a9ce34 is clean and archived.

Exact committed changed-package/all-target and canonical-prepush verifier
e560a09293d04192bdbd8facf36f211f is live in
tritium-calibrated-fit-verify-20261011.service on reusedb2/jobs2. Parentc7f04a78
six-crate/full gate05ac3aabc6034e79b09cbe76bd081570 remains live on70, now running
actual test binaries. Neither guarded source tree is changed. No public push,
completed committed gate or empirical qualification is claimed. ProposedADR0060
also retains structured/lazy factor reuse rather than repeated dense row PSD
work as the final optimized path; this consumer is conformance groundwork only.

Earlier launch observations follow; full remaining scope below is unchanged.

Revalidated full verifier05ac3aabc6034e79b09cbe76bd081570 live with real
Cargo/linker descendants on exact clean c7f04a78; its guarded checkout stays
unchanged. The previous owned cache139b3fcf verifier is terminal and that checkout
is clean with no accessible process cwd/exe reference. Reused it atc7f04a78 on
new owned branch codex/calibrated-metric-binding; no new checkout/cache created.

Proposed ADR0060 now documents the numerical consumer. fit_calibrated_levels
checks expected source context and aggregate admission, assembles actual full
or explicitly grouped source-basis metrics, invokes existing per-row K-FAC and
the unchanged direct controller for every original row/level, and installs the
already-rounded owned outputs. No copied fitter/reducer/hash, average Fisher,
identity fallback, new numerical tolerance or relabeled v1 observation.

Guarded candidate invocation365caf9cf20149fda0037e59665156db is live in
tritium-calibrated-fit-check-20261011.service on reusedb2/jobs2. Candidate tests
cover profiles/codecs/basis/ragged widths, actual row metrics and original-level
fits, core execution/payload roundtrip, input-only/dense/indexed/gather factors,
grouped/full diagonal parity, negative context/aggregate/source and zero-Fisher.
No pass, commit, public push or empirical clearance is claimed at launch.

This consumer's runtime context check is not raw-file/model provenance. Full
registered calibrated observations, engine actual source equality and package/log
replay remain next integration; no caller hash is promoted into verified source
truth. Source/window spooling/mmap/streaming decode/aggregate RSS, full direct
allocator/f64/shipping feedback/frontier/refinement/GPU/out-of-core/thin surfaces/
legacy migration, native resident/hybrid/MTP, Stage7/official Qwen quality/runtime/
physical bytes/reproduction, physical backend/browser/distributed training,
serving/deployment/security/acceptance, same-source RC/wheels/ONNX/Colab/docs/zoo/
community/second-operator/signing/human activation remain required.

#### Continuation — writer-backed calibration export and hosted source checks

#### Terminal cache/writer checks and integration

Latest checkpoint: guarded adapter a857c2b98bae4308a3b0f324c182c3f1 is terminal
exit0 (7 transport, 4 cache, 5 stream tests; strict Clippy/Rustdoc/fmt and
unchanged six source hashes/base guards). Normal commit
c7f04a78cc3fa00be35c6dc7401028562d40176f includes the shared preparation and
writer-backed calibration export. Clean-tree full verifier
05ac3aabc6034e79b09cbe76bd081570 is live in
tritium-cache-transport-full-20261011.service on the reused70 cache. Source,
control and expected HEAD custody is under calibration-transport-c7f04a78-20261011.
No full gate or public push completion is claimed. Main32853e49 foreign staged
and unstaged diffs still match c4dbfb4610a65b3c57fdf6ffc2d7c817f83ea53ad562c7d03420778382348e75
and16c03fc2f117f52092bff61d28b79f1f6e02925972c77fbfd3025e996e6b4edd.
All13 writer scratch files were compared to durable archived controls before
removal of that owned scratch only; active transport scratch is retained.

The following records describe earlier observed states before this checkpoint.

Cache/source-guard verifier 307101bc581c4700b626cb3ced0a91d8 is now terminal
exit0 on exact clean139b3fcf, including six-crate all-target tests, actual
SmolLM forward/backward taps, projection drift and canonical prepush. All seven
owned scratch files were compared against the checksummed durable control tar
before removal of that now-empty scratch directory; campaign/model/shared
caches remain untouched.

Corrected writer check 0ac3cf25c00f4ba3a4d4a307546b3297 is terminal exit0 with
unchanged production and probe controls: five stream tests, eight filtered
format tests, 17 exact old-writer byte/identity differential cases, strict
format all-target Clippy/Rustdoc/fmt. Preserved the initial missing-dependency
failure. Normal writer commit f0304c8845e488a504b41ed6474eb7cc3fb5d47b was
integrated into the owned transport branch as d5ec6a3c1156098389e5b4df469f8edca86067a5.
The three uncommitted cache-export source diffs remained byte-identical across
integration (SHA256 ce491cdde32de0b7fd4efab00270b9a77edc60298d6dbd88aac1ed7cfaf287cb).

Guarded adapter check a857c2b98bae4308a3b0f324c182c3f1 is live in
tritium-cache-writer-check-20261011.service on the reused70 cache, jobs2. No
adapter pass, public commit/push or combined committed gate is claimed yet.
Remaining scope is unchanged, including encoded/source/window spooling,
streaming decode/mmap/full RSS; source/data/recipe/row-specific calibrated fit
and registered log/package replay; frontend/legacy migration, direct allocator,
full f64/shipping parity/frontier profiles/refinement/GPU/out-of-core; native
backends/resident/hybrid/MTP; Stage7/official Qwen quality/runtime/physical bytes/
reproduction; physical backend/browser/distributed training; serving/security/
acceptance; RC/wheels/ONNX/Colab/docs/zoo/community/second operator/signing/human
activation. These checkpoints are software evidence, not empirical clearance.

#### Earlier observation — before terminal cache/writer results

Hosted CI run 38109268432 now terminal success at source checkpoint
32853e49b8374e4dc57e09fa3300f5b6c82c1986, including native Linux, Windows and
macOS CPU test/Clippy/fmt. Real-model serve, physical Vulkan/ROCm/CUDA/Metal,
fuzz and performance jobs are skipped, not qualified. Raw terminal job output
is saved with a SHA256 index under original-source-32853e49-20261010.

The cache full verifier 307101bc581c4700b626cb3ced0a91d8 and corrected writer
check 0ac3cf25c00f4ba3a4d4a307546b3297 remain live with real Cargo descendants.
Neither guarded checkout was edited or restarted. Writer compatibility is
waiting behind the common b2 build cache, not declared failed from that wait.

In the unguarded owned transport checkout at 34ec0393, added an uncommitted
CalibrationCache::write_package_to adapter and shared private preparation for
both buffered and writer exports, with typed I/O errors and tests for every
encoding, short writes/interruption, untouched pre-admission failure, actual
prefix faults, nonretaining output and owned-file cleanup. Proposed ADR0060
documents the interface. Tests are not yet executed; integration awaits the
writer's terminal check. This removes a complete-output allocation only;
immutable cache/scalar staging/metadata still remain, and spooling/mmap/decode/
aggregate RSS and the full release scope below remain required.

After verifying that its previous source-guard check was terminal and checkout
clean, reused the owned calibration-core checkout: fast-forward to 139b3fcf and
new codex/calibration-cache-transport branch. No new worktree or build cache was
created. Proposed ADR0060 now records the additive typed calibration-cache profile
inside the unchanged `.trit` envelope, canonical scalar encoding/asset inventory,
actual reconstruction, expected identity and explicit whole-package limitation.

Schema owns CalibrationCacheManifest and its projection generator; format reuses
the existing canonical CBOR implementation; quantization reconstructs immutable
actual payloads through the same builder, hasher and numerical collector. This
does not introduce a new magic, independent receipt or copied reduction/hash.
Candidate tests exercise four encodings, context/replay/bit identity, owned-file
I/O cleanup, receiving admission and correctly rehashed semantic/inventory tamper.
Invocation 3096c7aeb4184420ab758c81e030dcf9 is live on seven guarded unchanged Rust
files, queued on the existing 70 cache behind the normal source checkpoint push.
Scoped tests/projection/Clippy/docs/no_std completion is not claimed. Initial
source/control custody is checksummed in calibration-transport-wip-20261010.

Combined cache/source-guard verifier 307101bc581c4700b626cb3ced0a91d8 and normal
source-identity push 19836571d7fc45778a75f358dae3c4e9 were revalidated live, with
actual Cargo/rustc descendants; no lock/observation timeout was treated as terminal.
No empirical or release gate is cleared. Full remaining work is unchanged:
streaming/spooled/mmap/shared cache and aggregate RSS/source/data/recipe admission;
registered row-specific calibrated metric fitting/log/package replay/tamper and
complete CLI/Qwen/Python/HF/legacy migration; shipping feedback/full f64/direct
allocator/frontier/refinement/GPU/out-of-core; frozen profiles/projections/caps/
shards/entropy; native backends/resident/Qwen hybrid/MTP; Stage7/official quality/
runtime/physical bytes/independent reproduction; physical hardware/browser/WASM/
MCU/distributed training; serving/deployment/security/acceptance; RC/wheels/ONNX/
Colab/audited zoo/docs/community/second operator/signing and human activation.

## Progress 2026-10-10 — production fitting kernel ownership

Code `d8bcfa056bbbfd0a5ef9ef278e0db77d3f109f2d` includes numerical relocation
`96c03744`, strict documentation repair `6265f32a`, and a discovered optional
core-serde no-std defect repair. The actual shipping F32Accum64 ladder fitter,
refit/search and artifact-rounded reconstruction now live in quantize's engine
module. NN keeps taps and compatibility reexports; training consumes the sole
ladder grid/round/group fit. Core owns the shared f32 Hadamard; legacy ragged
tail behavior remains distinct from admitted typed basis blocks. No F64 default
flip, numeric tolerance/default, artifact/recipe/identity, resident kernel or
law/group/basis/backend admission changed. Candidate ADR0055 remains PROPOSED.

Terminal verifier `2989f8889b6047db83db7c750f624295` at 19:02:37 EDT checks the
clean code tree: core/quantize/train all-targets 624 passed, zero failed, ten
declared ignores; serde wire conformance eight; default NN 179; tokenizer NN
184; CLI artifact roundtrip two; physical CUDA ladder two (288 kernel cases);
CUDA/tokenizer fitting/loading seventeen. Frozen pre-move output hashes remain
unchanged. Actual original e7bc4f9f STE source compiles separately and matches
1,620 ladder cases and thirteen Hadamard lengths exactly. Normalization matches
original bits for every usize-representable power of two. Warning-denied docs,
canonical prepush and actual wasm32 unknown/WASI and core bare-metal serde with/
without alloc pass. ShellCheck remains unavailable/warned, not passed.
Windows/all-feature/toolkit-free compilation is not physical hardware evidence.
Both harness mistakes, strict-doc failures and original serde std-dependency
failure are retained. The earlier preflight bare-metal result is clarified as
schema-only; it did not cover this optional core feature.

Public record: `docs/research/production-fitting-kernel-ownership-2026-10-10.md`.
Durable source/probe/log custody destination:
`/home/brianklam/Projects/Tritium/archive/verification/production-fitting-d8bcfa05-20261010`.

This clears no full P0–P7 phase or empirical release gate. Next code work is the
real typed QuantPlan/source/sink/evidence engine with common precision-aware
feedback and fitter selection, unified calibration and direct-fit allocator;
not another parallel pipeline or a façade over legacy entrypoints. Full remaining
scope: accepted/frozen profile/all projections; HF content/full source/caps/
memory admission, shards/per-tile/entropy/stream/mmap/migration/legacy deletion;
SALT/QTEA/ExTernD/TWLA/frontier GPU/out-of-core/refinement and all thin surfaces/
bounded tracing evidence; native/SIMD/resident architecture/hybrid DeltaNet/MTP/
runner/full-memory/quiet performance; Stage7 recipe/solver/refinement/auxiliary
evidence and official Qwen language+MTP quality/task retention/runtime/physical
bytes/reproduction; physical backend/browser/WASM/MCU/distributed training;
serving/plugins/deployment/security/human acceptance; same-source RC/packages/
ONNX/Colab/compatibility/docs/tutorials/audited zoo/community; independent
second-machine/operator/security/signing clearance and explicit human public
activation. BitNet repack/quiet decode/trace remain UNKNOWN. No older caches,
campaigns, model payloads or foreign working-tree edits were changed.

## Progress 2026-10-10 — typed direct-level fitting

Code `0fa5d0bc788a7846cc4537adc9da653e59a102e8` adds the shared Rust
`DirectFitPlan` per-tensor candidate and seven derived JSON projections.
The quantize engine fits every named plane count from the original source and
produces validated owned `AdditiveTensor` values, never master prefixes or
another level's reconstruction. It reuses the actual shipping activation-aware
ladder and actual joint group solver without copying math or switching defaults.
JointIndependentGroups is explicitly not full cross-group feedback/output-KFAC
SALT. Input-axis Hadamard block width is independent of scale group; source and
metric transform together. Scales are rounded before owned construction; input,
basis or stored-scale overflow is an error, not clamping or silent fallback.

Law/group/profile/geometry/options/levels, exact input shapes, finite/symmetric
Gram with nonnegative diagonals and logical source/metric/aggregate-output
limits are admitted before numerical allocations. Limits do not establish
complete temporary/RSS/Rayon/device/KV/model memory. SignedRht fitting, sparse
S34 fitting, per-tile and entropy output remain unsupported, not auto-admitted.
Returned levels receive no fabricated evidence root or manifest Direct label.
ADR0056 remains PROPOSED, with no owner acceptance/recipe freeze.

Terminal verifier `3b651b4467314902bed8b70b9253ab0a` passes on the clean
code tree at 19:28:45 EDT: schema/format/quantize all-targets 704 passed,
zero failed, fifteen declared model/manual ignores; unchanged NN numerical
goldens four passed; strict docs; actual bare-metal schema alloc+serde; wasm
unknown/WASI compilation; canonical prepush including projection drift,
no-std foundations, default/all-feature/toolkit-free Clippy, Windows cfg and
actionlint. ShellCheck is unavailable/warned, not passed. Eleven direct-fit
tests are included in 704, not counted twice. Packing/scale/trit assertions
remain exact; core consumer arithmetic uses existing testkit tolerance.
Initial test-interface, new ad-hoc absolute-threshold and duplicate Clippy-flag
mistakes are recorded, not hidden by changing original goldens/frozen gates.

Public record: `docs/research/typed-direct-level-fitting-2026-10-10.md`.
Custody destination:
`/home/brianklam/Projects/Tritium/archive/verification/direct-level-fitting-0fa5d0bc-20261010`.

This clears no full P0–P7 phase or empirical release gate. Next is real model
QuantPlan/source/sink/evidence binding, precision-aware common feedback/fitter
selection, unified calibration and direct-fit allocator/package writing, then
thin convert/quantize/Qwen/Python entrypoint migration with parity. Full scope
still includes all SALT/QTEA/ExTernD/TWLA/frontier GPU/out-of-core/refinement;
accepted/frozen profile/all projections, HF content/source/caps/memory,
shards/per-tile/entropy/stream/mmap/exact legacy migration/deletion; native
SIMD/GPU/resident Executor/Runner/ArchitectureSpec/hybrid DeltaNet/MTP/full
memory/quiet performance; Stage7 authorized recipe/solver/refinement/auxiliary
evidence and official Qwen language+MTP quality/task retention/runtime/bytes/
reproduction; physical backend/browser/WASM/MCU/distributed training; serving/
plugins/deployment/security/human acceptance; same-source RC archives/wheels/
ONNX/Colab/compatibility/docs/tutorials/community/audited zoo; independent
second-machine/operator/security/signing clearance and explicit human public
activation. Native Rust frontend v1.2/arbitrary trainable ONNX v1.3 remain
distinct. BitNet repack/quiet decode/per-kernel trace remain UNKNOWN. No older
caches, campaign/model payloads or foreign WIP were changed.

## Progress 2026-10-10 — source-bound direct-fit observations

Public code `107fb0b36ec85a7d8254c796c76fc1ee3b206a74` adds one recorded
entrypoint around the unchanged direct controller. Rust-owned proposed ADR0057
observations bind actual original f32 source bits, explicit identity/original f64
Gram bits, full per-tensor plan, actual Rayon pool size and actual output semantic
digests. They do not claim original BF16/HF or calibration dataset identity.
Registered events and immutable typed folds reuse the existing JCS log; CLI
verify/view reject malformed recognized events, not merely malformed hashes.
The view normalizes transient serde float/integer representations to canonical
wire spelling; existing numerical source, goldens and thresholds are unchanged.

Exact-code software checks: 724 schema/format/evidence/quantizer tests, seven
filtered CLI evidence tests and four NN parity/feedback tests pass: 735 total,
zero failures, 15 declared artifact/manual ignores. Six new controller tests
are included. Strict docs, bare-metal alloc+serde schema and canonical gates pass.
The initial detached PATH skipped actionlint; the corrected-PATH canonical rerun
passes actionlint. ShellCheck is absent and remains explicitly warned/skipped.
Independent Python preimages agree on pinned f32/Gram input vectors; this is not
owner profile acceptance or empirical release qualification. Initial 3-pass/
1-failure JCS Number mismatch is retained with the fix. Verification invocation
`13d9abb132164e51a50858af3c29c2a7` is terminal success (MainPID0/exit0).

Report: `docs/research/recorded-direct-fitting-2026-10-10.md`; custody:
`/home/brianklam/Projects/Tritium/archive/verification/recorded-direct-fit-107fb0b3-20261010`.
This does not assign Direct manifest provenance, seal a model conversion, write a
package or clear any full phase. Next: full QuantPlan/source/sink/evidence engine
with exact stored source/assets/inventory, real sealed ancestry and `.trit` package
writing/dedup/consumer execution; common precision-aware feedback, fitter seam,
unified calibration/direct allocator and thin entrypoint migration with parity.
Full SALT/QTEA/ExTernD/TWLA/frontier GPU/out-of-core/refinement; frozen profile/all
projections/HF/caps/full-memory/shards/perTile/entropy/stream/mmap/exact migration/
gated deletion; native SIMD/GPU/all-backend/resident/hybrid/MTP/memory/quiet perf;
Stage7 and official Qwen language+MTP quality/task retention/runtime/physical bytes/
reproduction; physical browser/backend/WASM/MCU/distributed training; serving/
plugins/deployment/security/human acceptance; same-source RC/ONNX/Colab/zoo/docs/
community/independent reproduction/security/signing and explicit human activation
remain. Native Rust v1.2/arbitrary trainable ONNX v1.3 remain distinct. Fresh
BitNet repack/decode/nsys remains UNKNOWN. Old payloads/caches and foreign WIP
were preserved; own scratch/branch are cleaned after custody/merge.

## Progress 2026-10-10 — complete typed model source-to-package engine

Public code `4bcda7da5d0624d39abbc03efbe0474277ecc7a8` implements the
proposed ADR0058 candidate (private ADR commit `5c2f856`). Engine::run now owns
complete original-precision/raw-byte inventories, two real source adapters,
existing production direct fitting, actual sealed fit-stage ancestry, deduplicated
typed package writing, package/log semantic binding and two no-overwrite sinks.
Sources do not supply trusted hashes or predecoded purported original weights.
Requested Gram absence/content mismatch fails, never falls back. Dense-only
levels are Imported; fitted levels use real run/span/root Direct ancestry.
Directory publication has a no-clobber hard-link commit point and explicit
post-commit cleanup/durability warnings. This is not an independent refit,
immutable HF identity, model-quality, performance or release admission.

Exact-code verifier `a2b66d0af57b4933973d0569393db70b` exits 0. Software
tests: 734 schema/format/evidence/quantizer, 14 actual NN/tokenizer/loading,
8 filtered CLI evidence: 756 total, zero failed, 15 artifact/manual ignores.
Ten new engine cases are included. The shared text loader executes an actual
engine-produced ternary Qwen3-shaped synthetic model through CPU/reference
generation, not a copied neural oracle or official Qwen quality result. Strict
docs, bare-metal alloc+serde schema and canonical prepush pass, including
default/all-feature/toolkit-free workspace Clippy, Windows cfg and actionlint.
ShellCheck is absent/warned, not passed. Initial new-source/Clippy errors were
fixed without weakening numerical goldens, tolerances or any frozen gate.

Report: `docs/research/typed-model-engine-2026-10-10.md`; custody:
`/home/brianklam/Projects/Tritium/archive/verification/model-engine-4bcda7da-20261010`.
The initial engine retains encoded blobs and the final package in memory;
logical byte bounds are not full RSS/solver/Rayon/source-header/tokenizer/device/
KV admission or out-of-core support. ADR0058 remains PROPOSED; no profile freeze
or human public activation is recorded. No full P0-P7 phase is complete.

Next: common precision-aware feedback/fitter selection, unified calibration and
direct-fit allocator; thin convert/quantize/Qwen/Python entrypoints with parity.
Full SALT/QTEA/ExTernD/TWLA/frontier GPU/out-of-core/refinement; frozen profile/all
projections/HF/caps/full-memory/shards/perTile/entropy/stream/mmap/exact migration/
gated deletion; native SIMD/GPU/all-backend/resident/hybrid/MTP/memory/quiet perf;
Stage7 and official Qwen language+MTP quality/task retention/runtime/physical bytes/
independent reproduction; physical browser/backend/WASM/MCU/distributed training;
serving/plugins/deployment/security/human acceptance; same-source RC/ONNX/Colab/
zoo/docs/community/second-machine reproduction/security/signing and explicit
human public activation remain. Native Rust v1.2/arbitrary trainable ONNX v1.3
remain distinct; fresh BitNet repack/decode/nsys UNKNOWN. Old campaigns/caches
and all unrelated WIP remain preserved; own scratch is removed after custody.

### Progress 2026-10-10 — joint feedback candidate, committed verification in progress

Code `078fc3710a3c55e5113b60332e7ed1354d03a146` is saved on
`codex/joint-feedback-engine` in the reused clean implementation checkout.
ADR0059 remains PROPOSED, committed/pushed as private research `0237eac`.
The new `JointFeedbackGroups` profile uses the actual joint fitter and validated
Schur feedback with explicit F32Accum64/F64 working arithmetic, damping and
decay/ramp. Both modes keep the existing f32-input joint solver. A shared
law-bearing internal level-fitter seam and common joint output installer remove
duplicate dispatch/packing; the shipping inverse is shared without an unused
second Cholesky on the group-feedback path. No default ladder arithmetic changes.
The candidate QuantAction fit plan is boxed (Rust builder migration only;
derived JSON payload shape remains transparent). No lint or frozen gate is weakened.

Focused iteration checks passed 32 tests before the final shared-output refactor;
final source narrow strict Clippy and staged-tree commit checks passed. A
separately executed differential against the actual pre-change `9b9d92ab` source
passed 108 F64 feedback/refit cases bit-for-bit. Full committed-tree software
verification is still running under invocation
`5b878eb1dc924483b813bbf32e843757`, unit
`tritium-joint-feedback-verify-20261010.service`; do not promote this pending run
to PASS, publish a final closeout or claim P3/release qualification from it.
The candidate code has not yet been pushed to the shared release branch.
The completed four-crate all-targets lane on this exact commit is **740 passed,
0 failed, 15 declared ignores**; remaining NN/tokenizer, CLI, strict docs,
bare-metal schema and canonical gates are still live, not assumed passed.

The previous `9b9d92ab` CI completed with docs/capstone/wheels/CodeQL success,
but CI 38100096606 failed Windows job 114354068217 at the directory-sink test's
`result.warnings.is_empty()` assertion. The old assertion does not identify
which post-commit warning occurred. A full Windows cross-build was explicitly
cancelled to release the Cargo lock amid shared swap/I/O pressure. A minimized
unchanged production-sink probe compiled, but Wine initialization expired with
exit 124 before execution. No native Windows reproduction/root-cause closure
or weakened warning assertion is claimed. Only owned Wine processes were stopped.

Checkpoint custody is under
`~/Projects/Tritium/archive/verification/joint-feedback-078fc371-20261010`.
Live verifier controls/logs remain in owned scratch until terminal custody and
cleanup; old campaigns, caches, foreign WIP and shared build targets are preserved.
Next: finish exact-code gates, obtain the native Windows warning/fix/reproduction,
then normal push and guarded main fast-forward. Continue unified calibration/
direct-fit allocation and thin production adapters afterward. The shipping
ladder per-column/in-loop-refit feedback is not yet consolidated; full f64 joint
fitting and F32-memory optimization remain. All full-scope frontier/GPU/out-of-core/
refinement, profile/projection/source/caps/RSS/stream/shards/entropy/migration,
native backend/resident/Qwen hybrid/MTP, Stage7/official Qwen empirical gates,
physical browser/backend/training, serving/deployment/security, RC/ONNX/Colab/
zoo/docs/community/independent reproduction/signing/human activation obligations
remain. No full phase or v1.1 release gate is complete.

### Progress 2026-10-10 — directory publication warning correction and verification retry

Code `b1b9cce5c0bc5a820fe1ab3af9e8a44ebd3a4e41` follows the saved
`078fc371` joint-feedback candidate. The latter's exact verifier terminated
with exit 124 at CLI compilation's 600-second local deadline, after 740
four-crate tests, 14 actual NN/tokenizer/loader tests and 108 old-source F64
differential cases passed. Strict docs, bare-metal and canonical prepush did
not run; this is PARTIAL, not PASS. Original terminal controls/log/exit are
archived without replacing the prior in-progress snapshot.

The native Windows CI failure at `9b9d92ab` is still present (run 38100096606,
job 114354068217, rechecked completed/failure). A minimized probe imports the
unchanged real production sink. Wine 11.19 produces `[DirectorySync]`; opening
the directory fails with Windows error 5 before sync. Publication bytes/log,
pending cleanup and overwrite refusal work. The original empty-warning
assertion exits 101; the capability-aware assertion exits 0. This is emulated
I/O diagnosis, not actual package validation, native Windows or durability
qualification. Intermittent startup/kill deadlines and a server-connect/PID
collision are retained, not counted as additional sink-test results.

The complete regression now requires exactly the warning corresponding to the
independently observed directory-sync capability, preserving all real source,
fit/package/log, no-pending and no-overwrite checks. PendingCleanup remains an
error in this test; in-memory sink assertions remain strict. The sink and
ADR0058's explicit post-commit-warning contract are unchanged. The corrected
complete Linux regression passes (1 test); fmt and staged-tree commit checks
pass. Report: `docs/research/windows-publication-warning-2026-10-10.md`.

Fresh exact-source verification is live under unit
`tritium-joint-feedback-verify2-20261010.service`, invocation
`81d04a4d33d74735b6adb2d686452366`. Its bounded local CLI compilation deadline
is 1200 seconds, with the original 124 retained; no frozen/performance gate is
changed. Do not publish a successful closeout or source-push before terminal
gate evidence. New native Windows CI still must validate the correction.
This fresh exact `b1b9cce5` run has now completed 754 software tests (740
four-crate plus 14 NN/tokenizer/loader), zero failures and 15 declared ignores,
and again passed all 108 old-source F64 differential cases. CLI compilation,
strict docs, bare-metal and canonical prepush remain pending; the service is
confirmed live, not assumed terminal or restarted because of observation waits.
Both candidate source commits remain local; private progress records are pushed
independently. Main checkout's foreign staged/unstaged WIP is unchanged.

Custody is under `~/Projects/Tritium/archive/verification/joint-feedback-078fc371-20261010/`
in `terminal-124` and `windows-warning`, including a transparent addendum for
the corrected timing language, iteration compiler error and repaired checksum
index. The owned Wine prefix and compiled probes are removed. Active verifier
controls remain until terminal custody; old caches/campaigns and shared targets
are untouched. The proposed old-cache deletion still requires user confirmation.

Next: finish software gates and native Windows confirmation, normal source push
and guarded main fast-forward; shared shipping-ladder parity, calibration,
direct-fit allocator and thin entrypoint migration. Full frontier/GPU/out-of-core/
refinement; profile/all projections/source/caps/full RSS/stream/mmap/shards/
entropy/migration; native SIMD/GPU/all-backend/resident/Qwen hybrid/MTP;
Stage7 and official language+MTP quality/runtime/bytes/independent reproduction;
physical browser/backend/WASM/MCU/distributed training; serving/deployment/
security/acceptance; RC/ONNX/Colab/zoo/docs/community/independent signing and
explicit human public activation remain. No full P0-P7 phase or v1.1 release
gate is complete; native Rust v1.2/arbitrary trainable ONNX v1.3 remain distinct.

### Progress 2026-10-10 — calibration seam design and additional software lanes

Proposed ADR0060 is saved/pushed in private research (`f6bd986`, clarified in
`9174875`). Inspection of actual `b1b9cce5` identified source/data/selection
binding and row-specific K-FAC as missing from the raw-Gram engine request,
and post-backward/OProj/Head coverage as missing from the production calibration
tap. Existing bound reducers hash source identity into every selection leaf,
so finalized evidence cannot be rebound to a newly invented live-cache identity.
The design reuses the actual reducers with a verified cache/spool pass and one
collector/tap interface; it does not add another numerical pipeline, force the
legacy S2KF G128/alignment profile onto new tensors, claim gradients from forward
activations, or declare a full P3 implementation/qualification.

Exact-source verifier `81d04a4d33d74735b6adb2d686452366` has now also completed
the eight CLI evidence tests, strict documentation and bare-metal schema check.
Completed software test total is 762 (740 + 14 + 8), zero failures, 15 declared
ignores; 108 pre-change F64 differential cases remain passing. Canonical prepush
is still live: default workspace Clippy completed, all-feature/toolkit-free
workspace and subsequent Windows/workflow checks remain pending. Do not treat
an active unit's Result=success/ExecMainStatus=0 as a terminal gate verdict.

No source push, main fast-forward, profile freeze, model campaign, phase clearance
or empirical release claim is made from this pending run. Next remains terminal
software gate custody/publication/native Windows verification, then ADR0060's
collector/tap/metric-binding implementation and the complete existing roadmap.

### Progress 2026-10-10 — joint checkpoint published; shared collector implemented

The exact `b1b9cce5` verifier is terminal success (exit 0, invocation
`81d04a4d33d74735b6adb2d686452366`): 762 software tests, zero failures, 15
declared ignores; all 108 old-source F64 differential cases; strict docs,
bare-metal compilation and canonical prepush, including default/all-feature
toolkit-free Clippy, Windows GNU cfg and actionlint. ShellCheck was absent,
not passed. These are software checks, not empirical release clearance.

The first normal push terminated 141 after GitHub closed the SSH transport
while hooks were running. That failed log is retained. A terminal retry with
SSH keepalives and unchanged normal hooks (invocation
`aaac58f67ef24746a01b124c9d6cc47d`) exited 0 and verified remote `b1b9cce5`.
Main was fast-forwarded only after checking exact staged/unstaged guard hashes;
both hashes are unchanged afterward. CI 38104700127 is live on that exact tip;
new native Windows validation is still pending, not inferred from Wine/compile.
Custody: `~/Projects/Tritium/archive/verification/joint-feedback-b1b9cce5-20261010/`.

ADR0060 step-1 candidate `3fa7b54b381704e6c0cfc68d59ef4099815a3763`
adds the common collector at the actual quantization-engine seam, Rust-owned
request/factor vocabulary and seven derived JSON projections. It reuses actual
InputGram/dense/indexed Fisher/row-KFAC primitives. Full/grouped/ragged/oversized
partitions, explicit gather identity and input-only factors are supported without
the legacy S2KF G128/alignment contract. Paired batches/shards fail atomically;
read-only finalized outputs retain actual content/selection identities.
The 16 focused cases pass; scoped strict Clippy passes after three test-style
fixes; normal staged-tree commit checks pass. Proposed ADR0060 is not promoted
to an accepted frozen profile, and no legacy producer or receipt is removed.

The numerical byte bound includes reducer/transaction/finalization arrays and
grouped batch scratch, but excludes metadata/allocator overhead, caller buffers
and total RSS. Declared source/cache/token identities are bound, not independently
verified here. This is not source-byte admission, a registered observation,
sealed package replay, model quality or a physical memory/performance receipt.
The next work remains actual forward/tape inputs and post-objective gradients,
OProj/Head/embedding/MTP/hybrid coverage, original source-byte inventory,
row-aware fitting/registered log/package binding and adapter migration.

Exact committed-tree regression/docs/no_std/canonical prepush for `3fa7b54b`
is now running under `tritium-calibration-core-verify-20261010.service`, invocation
`b27c0719b0574541b3b5f49152c8b07f`. Do not claim final success/publication until
terminal. The new attached managed checkout is owned and retained until custody
and integration; old implementation checkout, foreign main/research edits,
campaigns and shared targets are preserved. Source archive is prepared at
`~/Projects/Tritium/archive/verification/shared-calibration-3fa7b54b-20261010/`.
No model campaign or cloud compute was launched. Live disk audit corrected the
old Aug12 cache estimate: 11 directories total 10.52 GiB, not 434 GB; SSD is 79%
used. Those old caches still await explicit deletion confirmation; Stage7 scratch
is not included, and no old artifact was deleted.

Full remaining scope: common shipping-ladder feedback parity, full f64 joint fit,
direct allocation and complete calibration/binding/migration; frontier solver/
refinement/GPU/out-of-core; profile/all projections/immutable source/data/caps/
full RSS/streaming/spool/mmap/shards/entropy and known-fixture migration; native
SIMD/GPU/all-backend/resident architecture/Qwen hybrid/MTP; Stage7 scalable recipe
and official language+MTP quality/runtime/physical bytes/independent reproduction;
physical hardware/browser/WASM/MCU/distributed training; serving/observability/
deployment/security/acceptance; RC/wheels/ONNX/Colab/zoo/docs/community/second
operator/signing and explicit human public activation. No full P0-P7 phase or
v1.1 release gate is complete; native Rust v1.2/arbitrary trainable ONNX v1.3
remain separately accepted future scope.

### Progress 2026-10-10 — actual caller-owned tape observations and native CI

Rechecked CI 38104700127 on exact published `b1b9cce5`: terminal success;
native Windows job 114367603156, Linux 114367603123 and macOS 114367603173
completed successfully. This validates the repaired publication-warning software
test natively, not physical durability, GPU/backend, model quality or release
activation. Optional hardware lanes remain distinct and are not green by inference.

The `3fa7b54b` collector verifier is still live under its original invocation
`b27c0719b0574541b3b5f49152c8b07f`. Its four-crate tests have passed 756 cases,
zero failures and 15 declared ignores, with strict docs/no_std checks completed.
Canonical default and toolkit-free/all-feature Clippy completed; Windows GNU
cfg/workflow finish remains pending. Do not restart or publish based solely on
observation timeout or a live unit's zero ExecMainStatus.

The clean existing implementation checkout was fast-forwarded to `3fa7b54b`
for ADR0060 step-2 code, while the exact-source verifier checkout stayed clean.
The actual supported tied-head full-RoPE GQA/SwiGLU forward now has one implementation
behind plain, activation-transformed and legacy three-role fold adapters.
`forward_observed` exposes original projection input/output IDs on a caller-owned
tape. Q/K outputs are before RoPE, gate before SiLU; Q/K/V and gate/up reuse actual
inputs. Embedding/head are distinct consumers of the same original weight index.
Legacy fold calibration still stops before the vocabulary head; no unnecessary
head allocation or new legacy Fisher claim is introduced. An unused private
duplicate is removed, not any legacy producer, artifact or receipt contract.

New tests have passed three ordinary graph/VJP/diagonal/collector replay cases
and one explicitly executed actual SmolLM2-135M fixture case: 30 layers, 212
observations, matching argmax 28, relative logit-range error `6.840371498e-6`
under the unchanged 0.5% range contract, and finite nonzero actual declared-MSE
backward gradients at every emitted role. Explicit fixture execution took 7.54s
inside the software test; it is not an inference/training performance or quality
receipt. Actual gather-output-to-indexed-Fisher estimator binding, objective/cache
spooling, source inventory, hybrid/MTP/untied/other graph coverage and full RSS
remain open. The toy diagnostic cache is hashed before bound replay, not passed
off as a canonical/registered source inventory or an independently verified cache.

Initial tap check invocation `682ae49398a54520aec81f58d584f1ee` terminated 101:
the new explicit-fixture test supplied a backend factory where the actual current
loader accepts a backend value. Corrected that test call; retained the original
script/log/exit. Retry `79523acd6c4e4525ab06794108892ae1` is live, with source hashes
guarding the three changed Rust files. Scoped strict Clippy/docs completed; the
27-case exact-original calibration-source differential probe is compiling and
must finish before compatibility closeout. No new source commit/push is claimed
yet. Public report draft: `docs/research/shared-calibration-taps-2026-10-10.md`.
All run scratch is retained until terminal custody; old caches/campaigns and
foreign main/research WIP remain untouched.

Next: terminal collector custody/normal push/main integration; tap differential,
complete training regression and exact committed gates/custody/publication; then
ADR0060 original-source/cache/objective/selection binding, row-aware direct fitting,
registered observations/sealed package replay and migration onto common adapters.
The complete remaining scope listed above is unchanged: shared shipping fitter
parity/full f64/direct allocation/frontier/refinement/GPU/out-of-core; frozen
profiles/all projections/source/caps/full RSS/streaming/mmap/shards/entropy/
migration; native all-backend/resident/Qwen hybrid/MTP; Stage7 and official
language+MTP quality/runtime/bytes/independent reproduction; physical hardware/
browser/WASM/MCU/distributed training; serving/deployment/security/acceptance;
RC/wheels/ONNX/Colab/zoo/docs/community/second-operator/signing and explicit human
activation. No full phase or public release gate is cleared by these checks.

### Progress 2026-10-10 — collector publication and original-source identity

The original collector verifier invocation `b27c0719b0574541b3b5f49152c8b07f`
finished exit 0 on exact `3fa7b54b`: 756 tests, zero failures, 15 declared ignores;
strict docs, bare-metal schema and canonical prepush checks completed. ShellCheck
remained unavailable and warned, not passed. Normal hooked push invocation
`1f02bb367caf46f89f29b37c3be7633c` finished exit 0 and remote lookup confirmed
`3fa7b54b` on feat/release-input-admission. Main was guarded-fast-forwarded from
b1b9cce5 with identical foreign staged/unstaged patch hashes before and after.
Terminal source/check/push controls are checksummed in
`~/Projects/Tritium/archive/verification/shared-calibration-3fa7b54b-20261010/`.
Its owned completed scratch was removed only after checksum verification and
an accessible-process open-path check. Managed worktree archival was refused
because a pinned task/workspace protects it; that checkout is left untouched.

Tap check2 invocation `79523acd6c4e4525ab06794108892ae1` also finished exit 0:
three ordinary tests, explicitly executed real 30-layer/212-role SmolLM fixture,
strict scoped Clippy/docs and 27 exact differential cases. Failed initial check
and corrected terminal controls are both retained. Source was committed normally
as `360d40e6c7a5f11caf52e5a4a8b13ae27310e8fc`. Exact committed full train/NN
regression, explicit fixture and canonical gates are now running under invocation
`8d577179c6e647e092f73690dd67f36b`; publication awaits their terminal outcome.
Full source/verification script custody is prepared separately from the WIP tar.

New original-source identity WIP is isolated on codex/source-binding at parent
3fa7b54b in a managed checkout. The distinct OriginalSourceId vocabulary and
one incremental original inventory hasher live in schema/evidence, without adding
format dependencies to evidence. Engine pre-calibration observation reads actual
original bytes under logical limits; conversion and typed receipt replay derive
the same original identity from actual recorded source bindings. Existing event
payload/version/root and fitted model/package identities remain unchanged.
Proposed ADR0060 now specifies the candidate domain/preimage. This observation
does not lock mutable sources or yet enforce calibration-source equality before
publication. Cache/objective/selection verification and row-aware package binding
remain required; legacy raw Gram requests are not relabeled as audited calibration.
Candidate check invocation `6e7abc20bbfd45ec92ea32e99f4b72a0` is live; evidence/
schema tests have passed, model-engine checks/projection/scoped gates are pending.
Do not commit its guarded Rust sources or report overall success while live.

Next is terminal tap publication and source-identity candidate validation/custody,
then actual source/cache/objective/selection admission, row-specific KFAC direct
fitting, registered metric observations/sealed package tamper rejection and
CLI/Qwen/Python/HF migration. The complete remaining scope is unchanged: shared
shipping feedback parity/full f64/direct allocation/frontier/refinement/GPU/
out-of-core; frozen profiles/all projections/source/caps/full RSS/streaming/mmap/
shards/entropy/fixture migration; native all-backend/resident/Qwen hybrid/MTP;
Stage7 and official language+MTP quality/runtime/bytes/independent reproduction;
physical hardware/browser/WASM/MCU/distributed training; serving/deployment/
security/acceptance; RC/wheels/ONNX/Colab/zoo/docs/community/second-operator/signing
and explicit human activation. No full phase or public release gate is cleared.

### Progress 2026-10-11 — paired numerical fold and native CI fixture diagnosis

Paired-fold commit69067b79 centralizes the actual legacy salience math in
quantize and makes NN the checked graph adapter (proposed ADR0064). The
source-namespaced exact verifier db66036ee0aa4cc099c9df838826a748 is terminal
exit0:838 tests passed/69 declared ignores, actual clean old-fold comparison
over18 contexts, docs and canonical checks including Windows GNU lint pass.
ShellCheck is absent and explicitly unclaimed. Source/log/control/exit/oracle
bytes are retained in the durable paired-fold-69067b79-20261011 archive.
This does not yet implement typed transform requests or A->B->C lineage.

Hosted parentb4d CI38120324242 is terminal red. All three native OS default
Clippy jobs passed the Windows layout repair; three conversion parity tests
then failed on package identity. Unchanged local source passes with two
parent Rayon threads; changing only the parent to three reproduces all3
failures. The child had a hardcoded two-thread pool, unlike the reference.
Actual fit-context thread count correctly participates in log/package identity.
The candidate test adapter now matches the actual reference pool, with extra
plain/calibrated/raw-Gram checks under one- and three-thread local pools.
All5 corrected command cases pass with a three-thread parent; strict scoped
lint/format/source guards pass under terminal invocation
dfe96d5fdbf64908b3b0a107bfa76872. Commit-tree checks, normal publication and
native rerun remain pending. Production numerics, identities and byte-equality gates stay
unchanged. Diagnosis and original failures are archived in cli-parity-20261011.

Next: finish/commit/publish the fixture repair plus fold, verify native CI, and
make cache ownership obey the new per-checkout build-dir policy. Then implement
typed transform observations, immutable derived B, actual B-bound capture and
complete admitted A->B->C packages before model-aware surface migration.

Remaining full scope: frozen profiles and every projection; legacy fixtures
and both campaign migrations; shared shipping feedback/full f64/direct
allocator/frontier methods/refinement/GPU/out-of-core/full RSS/source guards/
streaming/mmap/shards/per-tile/entropy; native SIMD/all physical backends/
resident runner/architecture/hybrid/MTP; Stage7 and official Qwen language+MTP
quality/runtime/bytes/independent reproduction; browser/WASM/MCU/distributed
training; serving/plugins/deployment/security/observability/acceptance;
same-source RC/wheels/ONNX/Colab/audited zoo/docs/community/signing/second
operator and explicit human activation. No full phase or release is cleared.

### Progress 2026-10-10 — shared streaming writer and owned cleanup

Original source checkpoint publication, committed cache verifier and transport
check were revalidated via their existing live systemd handles/actual compiler
descendants, not restarted from an observation timeout. Transport's four new
round-trip/file/admission/tamper tests and four existing cache cases passed.
Format regression and manifest projection generation/drift subsequently finished;
scoped Clippy/docs/no_std and full committed/publication gates remain pending.
No overall transport success or empirical clearance is claimed.

Completed source-admission scratch was removed only after terminal exit 0,
byte-for-byte comparison of all four files to durable archived copies, all source/
terminal checksum indexes passing, ownership checks and no accessible open/mapped/
executable/cwd process references. Cleanup is recorded under the original archive.
No old cache/campaign/model/shared target/foreign WIP was deleted; Aug12 cache
removal still awaits owner confirmation.

Reused the clean owned tap checkout after its terminal verifier, fast-forwarded
to 139b3fcf, and created codex/trit-stream-writer. Proposed ADR0058 records a shared
validated layout/chunk emitter for Vec and caller-owned Write adapters. The new
adapter admits the complete byte bound before writing, emits borrowed blobs and
bounded padding without a complete output Vec, and returns actual PackageId via
the existing PackageHasher only after complete success. Destination faults stay
explicit partial-I/O errors; no implicit flush/sync/publication or wire change.

Five software tests cover parity/order/dedup/alignment/empty, short/Interrupted/
WriteZero/fault behavior, an 8 MiB borrowed payload to a non-retaining hash sink,
and real owned-file I/O cleanup. A separate 17-case probe includes the actual
pre-change writer source from commit 139b3fcf and compares bytes and identity with
both adapters, not a hand-authored encoder. Scoped guarded invocation
fed3c8837e2447728c34eb1e2b12a140 is live on the existing b2 cache. Source/probe/control
custody is checksummed at trit-stream-wip-20261010. Success/commit/publication is not
claimed until terminal evidence. No new worktree or build target was created.

Remaining: terminal/commit/publication gates and actual engine/cache adoption;
bounded streaming/spooled/mmap/shared source and cache replay plus aggregate RSS/
immutable source/data/typed recipe admission; registered row-specific calibrated
fitting/log/package replay and complete surface/legacy migration; shipping feedback/
full f64/direct allocator/frontier/refinement/GPU/out-of-core; frozen profiles/all
projections/caps/shards/entropy; native backends/resident/Qwen hybrid/MTP;
Stage7/official quality/runtime/physical bytes/independent reproduction; physical
hardware/browser/WASM/MCU/distributed training; serving/deployment/security/acceptance;
RC/wheels/ONNX/Colab/audited zoo/docs/community/second operator/signing and explicit
human activation. Full release objective remains open and unshrunk.

### Progress 2026-10-10 — retained lint failure and corrected transport check

Existing transport invocation 3096c7aeb4184420ab758c81e030dcf9 ended exit 101,
not an observation timeout: four transport, four original cache and eight filtered
format tests passed, manifest generation/drift passed, then strict Clippy rejected
chunks_exact_to_as_chunks at transport.rs:198 and :294. The full original failure
log/exit and generated projection are checksummed in the WIP archive. After
terminal confirmation only, both loops were changed to as_chunks; no lint
suppression, bound/scalar-order change or tolerance weakening was introduced.

Corrected source/control snapshot is separately checksummed. New scoped invocation
732800f4ab304075bed5cdc3bbff33f5 is live on seven unchanged guarded Rust files and
the same parent 139b3fcf. It reruns all narrow tests, manifest drift, strict Clippy,
docs, bare-metal schema and format checks; no complete success or commit is claimed.
The stream writer's five actual short-write/fault/large-input/file/parity tests
passed under unchanged invocation fed3c8837e2447728c34eb1e2b12a140; filtered format,
17-case pre-change source probe, strict Clippy/docs and terminal guards remain live.
The source push and committed cache verifier were revalidated live with actual
compiler/linker descendants. No frozen source tree/HEAD was mutated during checks.

This slice adds no new candidate/build/worktree or heavy model/cloud campaign.
Full remaining scope remains terminal/committed gates and publication; actual
engine/cache streaming adoption, bounded/spooled/mmap/shared source/cache and
aggregate RSS/immutable source/data/typed recipe admission; registered row-specific
calibrated fitting/log/package replay and complete surface/legacy migration; shared
shipping feedback/full f64/direct allocator/frontier/refinement/GPU/out-of-core;
frozen profiles/projections/caps/shards/entropy; native backends/resident/Qwen hybrid/
MTP; Stage7/official quality/runtime/bytes/independent reproduction; physical
hardware/browser/WASM/MCU/distributed training; serving/deployment/security/acceptance;
RC/wheels/ONNX/Colab/audited zoo/docs/community/second operator/signing and human
activation. Old campaign/model/cache payloads, unrelated processes and foreign WIP
remain preserved. Full public release is not achieved or narrowed.

### Progress 2026-10-10 — source checkpoint published and transport committed

Normal source-identity push 19836571d7fc45778a75f358dae3c4e9 ended exit 0 and
confirmed exact remote 32853e49b8374e4dc57e09fa3300f5b6c82c1986. Main advanced
3fa7b54b to 32853e49 only after matching original foreign staged/unstaged patch
hashes; both hashes remained identical afterward. All ten completed source scratch
files were archived byte-identically and checksummed before removal after no live
references. The source worktree is app-protected by a pinned task/workspace; archive
was refused and the checkout/branch were preserved, not forcibly removed. Hosted
runs 38109268453/38109268432 were in progress and 38109268413 succeeded at observation;
no complete hosted/physical/quality/release qualification is claimed.

Corrected transport scoped invocation 732800f4ab304075bed5cdc3bbff33f5 ended exit 0
on unchanged source: four new transport, four cache and eight filtered format cases,
manifest drift, strict scoped Clippy/docs, bare-metal alloc/serde schema and fmt
passed. Original failed lint/source controls remain separately checksummed. After
terminal confirmation, report updated and normal hooked commit succeeded as
34ec0393e465ef261b15c203a1e6d507d3010fff; complete committed source is checksummed in
calibration-transport-34ec0393-20261010. This candidate is not yet public or cleared
by combined committed canonical gates; those follow checked writer integration.

The first writer invocation fed3c8837e2447728c34eb1e2b12a140 passed five stream and
eight filtered format cases, then its temporary pre-change probe failed E0432
(missing direct tritium_schema dependency). Retained failure/probe snapshots are
checksummed. Only after terminal confirmation, the probe manifest/lock were fixed;
production/pre-change source and assertions remain unchanged. Corrected invocation
0ac3cf25c00f4ba3a4d4a307546b3297 is live with original source and corrected control
guards; no 17-case parity or overall writer pass is claimed until it runs. Committed
cache verifier 307101bc581c4700b626cb3ced0a91d8 remains live; exact committed guards
are preserved. No new candidate/build/worktree/model/cloud campaign was created.

Remaining after this implementation milestone: terminal writer/cache and combined
committed canonical/publication gates; actual engine/cache streaming adoption,
bounded/spooled/mmap/shared source/cache replay and aggregate RSS/immutable source/
data/typed recipe admission; registered row-specific calibrated fitting/log/package
replay and complete surface/legacy migration; shared shipping feedback/full f64/
direct allocator/frontier/refinement/GPU/out-of-core; frozen profiles/projections/
caps/shards/entropy; native backends/resident/Qwen hybrid/MTP; Stage7/official quality/
runtime/physical bytes/independent reproduction; physical hardware/browser/WASM/MCU/
distributed training; serving/deployment/security/acceptance; RC/wheels/ONNX/Colab/
audited zoo/docs/community/second operator/signing and explicit human activation.
The full release objective remains active, with no empirical gate self-approved.

### Progress 2026-10-10 — terminal tap/source guard and finalized paired cache

Tap verifier `8d577179c6e647e092f73690dd67f36b` finished exit 0 on clean exact
360d40e6: full train/NN regression, explicit real SmolLM fixture and canonical
prepush passed. ShellCheck remained warned unavailable, not passed. Terminal
controls and the complete owned scratch (including initial failed check and actual
original-source differential oracle) are checksummed under the committed source
archive. After checksum/open-path checks, that owned completed scratch was deleted.
Original-source integrated verifier `c3278537980745c59259466781c8e8d5` remains
live on 32853e49, now in canonical prepush; no terminal/publication is inferred.

Source-guard candidate check `a61f93931c7b43868ac4aa4a6b06ea42` finished exit 0:
all 15 model-engine cases and scoped strict Clippy/docs passed. Normal commit
`2ffb5cf9fab71a95be6ac077a0b05229f9af347e` follows 32853e49. Complete committed
source custody is checksummed in source-admission-2ffb5cf9-20261010, and terminal
WIP controls remain separate. Full committed gates/publication remain pending;
batch them with the next cache candidate on the exact combined tree rather than
inferring them from unit/scoped checks. Runtime source expectation remains a
non-recorded control, not audited cache/metric or immutable-source admission.

Both existing implementation/identity trees were guarded by live jobs when cache
work began, so a new attached managed checkout at 32853e49 isolates
codex/calibration-cache; no new build cache was created. Rust-owned cache request/
limits/binding/id vocabulary and an owned capture/finalize/replay module now bind
actual tokenizer/objective bytes, token IDs/context boundaries, paired original
f32 inputs/gradients or explicit gather/indexed factors, f64 weights and masks.
Capture admits logical payload/sample/window limits before copying and rejects
invalid masked data atomically. Finish consumes the builder before numerical
reduction; there are no fake bootstrap hashes, copied Gram/Fisher loops or new
forward passes. The same real shared collector handles full/grouped/ragged KFAC
and explicit input-only replay. Cache IDs exclude physical replay chunking and
numerical partition/damping; context-window boundaries remain semantic.

The actual toy tape test's hand-authored diagnostic model/cache/token hashing is
replaced by canonical inventory identity of its actual matrix/norm/config inputs
and owned post-MSE gradient capture, then chunked/full same-cache replay. This is
not production HF/tokenizer/recipe admission or model quality. Candidate check
`1e8a85b96198470db2f279f27a0eb9c5` is live on unchanged guarded source: four cache
cases and three ordinary actual-tape cases passed; the explicit real fixture is
declared ignored in this invocation, not silently passed or newly cache-qualified.
Projection generation/drift and scoped Clippy/docs/no_std remain pending.
Source/control WIP is archived in finalized-cache-wip-20261010. No cache candidate
commit or complete gate success is claimed yet. Proposed ADR0060 now records the
candidate hash preimage and explicit non-qualification/remaining boundaries.

Next is terminal identity publication, cache validation/combined source-guard
commit gates, then durable/shared/spooled/mmap cache and immutable source/data/
recipe verification, registered row-specific calibrated metric fitting/package
replay/tamper rejection, complete tensor inventories and CLI/Qwen/Python/HF/legacy
fixture migration. Full remaining scope is unchanged: shipping feedback/full f64/
direct allocator/frontier/refinement/GPU/out-of-core; frozen profiles/all projections/
caps/full RSS/streaming/mmap/shards/entropy; native all-backend/resident/Qwen hybrid/
MTP; Stage7 and official language+MTP quality/runtime/bytes/independent reproduction;
physical hardware/browser/WASM/MCU/distributed training; serving/deployment/security/
acceptance; RC/wheels/ONNX/Colab/audited zoo/docs/community/second-operator/signing
and explicit human activation. No full phase or public release gate is cleared,
no heavy model/cloud campaign started, and old caches/artifacts/shared targets and
foreign WIP remain untouched. Active new scratch/checkouts are retained for checks.

### Progress 2026-10-10 — terminal original-source gate and committed cache

Revalidated the existing source identity verifier handle rather than restarting:
invocation c3278537980745c59259466781c8e8d5 is terminal exit 0 on clean
32853e49b8374e4dc57e09fa3300f5b6c82c1986. Six-crate all-target regression,
explicit actual SmolLM fixture, projection drift and canonical prepush finished.
ShellCheck was unavailable and remains a warning, not a pass. Original terminal
log/exit are separately checksummed in original-source-32853e49-20261010.
Normal hooked publication is running under invocation
19836571d7fc45778a75f358dae3c4e9; exact remote identity is not yet claimed.

The finalized-cache scoped check 1e8a85b96198470db2f279f27a0eb9c5 is terminal
exit 0: four cache cases, three actual-tape cases, four generated projections and
drift, scoped strict Clippy/docs and bare-metal schema passed. The real fixture
was explicitly ignored in this scoped invocation. The initial normal commit
attempt was interrupted during staged snapshot creation and did not land; a
normal hooked retry succeeded, with no gate bypass. The immutable cache is now
139b3fcff25e0873570afacdefb56c9374865add over source guard 2ffb5cf9.

Combined committed verifier 307101bc581c4700b626cb3ced0a91d8 is live on the exact
clean 139b3fcf tree: six-crate all-target tests, explicit actual SmolLM fixture,
projection drift and canonical gates. Source/script custody is checksummed at
finalized-cache-139b3fcf-20261010; terminal success/publication remain pending.
No software test is promoted to audited recipe execution or empirical clearance.

Remaining after this implementation milestone: durable/shared/spooled/mmap cache,
immutable source/data/typed recipe verification, registered row-specific calibrated
metrics and direct fitting/log/package replay/tamper rejection, complete inventories
and CLI/Qwen/Python/HF/legacy fixture migration; shipping feedback/full f64/direct
allocator/frontier/refinement/GPU/out-of-core; frozen profiles/all projections/caps/
full RSS/streaming/shards/entropy; native all-backend/resident/Qwen hybrid/MTP;
Stage7/official language+MTP quality/runtime/bytes/independent reproduction;
physical hardware/browser/WASM/MCU/distributed training; serving/deployment/security/
acceptance; RC/wheels/ONNX/Colab/audited zoo/docs/community/second-operator/signing
and explicit human activation. The full objective remains open. No old cache or
campaign was deleted; 11 Aug12 caches were freshly measured at 10.52 GiB and still
await confirmation. No new build cache, heavy model or cloud campaign was created.
Old Aug12 caches still await explicit removal confirmation; no old campaign,
model artifact, shared cache or foreign WIP was deleted and no heavy model or
cloud campaign was launched.

### Progress 2026-10-10 — source identity committed and runtime guard

Original-source candidate invocation `6e7abc20bbfd45ec92ea32e99f4b72a0`
completed exit 0: 36 evidence/schema/model-engine tests, derived projection/drift,
scoped strict Clippy/docs and bare-metal alloc/serde schema passed. Terminal
controls remain separately checksummed beside the initial immutable WIP custody.
After the guarded check ended, its checkout was fast-forwarded to tap commit
360d40e6 and original-source identity committed normally as
`32853e49b8374e4dc57e09fa3300f5b6c82c1986`. Complete committed source/verification
script is checksummed at `~/Projects/Tritium/archive/verification/original-source-32853e49-20261010/`.
Combined six-crate regression, explicit real SmolLM fixture, projection drift
and canonical gates are now live under `c3278537980745c59259466781c8e8d5`.
This commit is not yet publicly pushed and no terminal combined success is claimed.

The tap verifier retains its original live invocation
`8d577179c6e647e092f73690dd67f36b`. Full train/NN regression and the explicit
real fixture completed; canonical toolkit-free/all-feature Clippy is now running.
Windows cfg/workflow finish and publication remain pending. No observation timeout
was treated as job termination or used to restart it.

Reused the clean, previously owned calibration-core checkout (no new worktree or
build cache) at 32853e49 on codex/calibration-source-admission for the next candidate.
`Engine::run_with_source_guard` shares the actual engine, compares the preparation
identity with the independently consumed complete original inventory, and rejects
a mismatch before final package allocation or any sink call. It adds no second
source pass and no fallback. Tests cover changed fitted/preserved bytes/assets,
bad expectations, mutation during source reads, exact read counts/no publication,
and identical successful guarded/ordinary v1 package/evidence bytes.
This runtime control does not lock files, verify cache/objective/token data or
record an audited expected-source claim. Typed calibrated metrics/log/package
binding is still required; legacy raw Gram is not promoted to audited calibration.

Guarded source-admission check `a61f93931c7b43868ac4aa4a6b06ea42` is live and
queued on the existing b2 cache behind the tap verifier; do not mutate its two
guarded Rust files/HEAD or restart merely for the cache lock. Source binding uses
the existing 70 cache. Both are bounded detached software jobs, not new model or
cloud campaigns. The source-admission WIP/source/control files are archived in
`~/Projects/Tritium/archive/verification/source-admission-wip-20261010/`.
Active scratch/checkouts are retained until terminal custody; the original Aug12
cache deletion still awaits confirmation, and foreign WIP/shared caches/campaign
artifacts remain untouched.

Next: terminal checks and normal publication of taps/source identity, then
source guard verification/commit, verified immutable cache/objective/selection
binding, row-specific KFAC direct fitting and registered metric/package tamper
verification, followed by actual surface/legacy fixture migration. Full remaining
scope stays shared shipping feedback/full f64/direct allocator and frontier/
refinement/GPU/out-of-core; frozen profiles/projections/source/caps/full RSS/
streaming/mmap/shards/entropy/migration; native all-backend/resident/Qwen hybrid/
MTP; Stage7 and official language+MTP quality/runtime/bytes/independent reproduction;
physical hardware/browser/WASM/MCU/distributed training; serving/deployment/security/
acceptance; RC/wheels/ONNX/Colab/audited zoo/docs/community/second-operator/signing
and explicit human activation. No full phase or public release gate is cleared.
