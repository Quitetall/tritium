# ADR 0044 — One schema, one core, thin surfaces

Status: **ACCEPTED** (2026-09-23)

- **Deciders:** Brian Lam
- **Supersedes:** [ADR 0028](./0028-salt-v2-additive-ternarization.md) amendment 2026-07-15
  "prefix pricing" (its second paragraph: the exact Compact-prefix invariant) and the `.tsalt2`
  one-codec-per-package rule. Keeps ADR 0028's B3 physical-rate accounting and its "entropy coding is
  an outer transport" boundary unchanged.
- **Relates:** 0005 (perf-regression gate), 0013/0018 (resident decode, canonical sum order), 0014
  (tree verify), 0025 (paged KV), 0036 (decode endgame), 0037 (one training system), 0038 (model
  coverage), 0043 (frontier levers).
- **Plan:** `docs/plans/0055-one-schema-one-core.md` (phases P0–P7, gates, deletion list).

> **Claim boundary.** This ADR records an architecture decision. The duplication counts below come
> from three read-only inventories of `origin/main` at `f72785cf` (2026-09-23); they are counts of
> definitions and call sites, not measurements of quality or speed. Every quality or performance
> consequence stated here is a gate to be measured, not a result.

## Context

Tritium grew by accretion. Each campaign added its own format, loader, fitter and receipt, and
nothing retired the previous one:

| Concern | Today |
|---|---|
| Additive ternary tensor on disk | 5 encodings (TSLT rows in TSLB v1/v2, SALT-GGUF type 169, TSLJ, `.tsalt2`) + 2 in-memory training layouts + a TCDC wrapper |
| Plane cap / group size / rotation | cap defined as 3 (×7), 8, 9, 64; group 256/128/64 in 6+ places; rotation in 4 representations |
| Model loading | 13 public load functions, 6 runner types; each surface exposes a different subset |
| Backend contract | SALT bypasses `TernaryBackend` via `as_concrete` downcasts and `cfg(feature = "cuda")` enum arms, so only CUDA and host code can run SALT |
| Quantization | 7 fitters, 2 GPTQ loops, 5 allocators, 6 calibration collectors, 6 pipelines; two stacks that share no code |
| Evidence | ~134 JSON schema ids in two naming styles, ~110 receipt structs, ~18 binary magics, no shared envelope, no `Unknown` verdict |

The cost is paid on every change. Shipping rotation in SALT V2 needs 9 transform-gate edits and 4
backend rewrites. The GPTQ decay (ADR 0043 L-B) had to be written twice. A research harness can
measure code that does not ship. A silent wrong-basis bug (embedding gather returned rotated rows,
1.3e16 perplexity) came from rotation travelling as a bare `Option<usize>`, and the same shape is
still live in `SaltLinear::from_packed_rows`.

The owner decided to keep every function (PTQ, train/recover, execute+serve, evidence) and every
surface (CLI, HTTP, Python, C ABI, wasm/TS, ONNX, Burn/Candle, MCU), with every backend running every
format, and to minimize duplicate surface area so that everything shares one schema.

## Decisions

### D1. Rust types are the single source of truth

A new crate, `tritium-schema` (`no_std` core, `alloc` and `std` features), defines every shared type:
scale law, basis, plane codec, transport, additive layout, tensor metadata, levels, model manifest,
identities, schema ids, the evidence envelope, verdicts, and the quantization plan.

Encodings are derived from those types, never hand-written:

| Data | Encoding | Identity |
|---|---|---|
| Tensor payloads | raw, aligned, content-addressed blobs | blake3 of stored bytes |
| Metadata (manifest, tensor records, levels) | deterministic CBOR, RFC 8949 §4.2 | blake3 of canonical bytes |
| Evidence | JSON lines | blake3 over the JCS (RFC 8785) canonical form |

Projections are generated and drift-checked, the same generate-then-check pattern the repo already
uses: a normative CDDL + byte-layout specification for external implementers, JSON Schema, Python
type stubs, and TypeScript types. Hand-maintained copies of a schema are forbidden.

**Why not an IDL.** Tensor payloads are tens of gigabytes and need mmap, zero-copy and device-aligned
upload; protobuf and FlatBuffers cap a message near 2 GB (the reason ONNX needs external data), and
the formats that won for weights (safetensors, GGUF) use a small header over raw blobs, not an IDL.
Content addressing needs a canonical encoding, which protobuf does not have. Every non-Rust consumer
reaches this data through Rust (pyo3, wasm-bindgen), so an IDL would add a second type system for
callers that already call Rust. External implementers get the CDDL specification instead, which is
how GGUF and safetensors got third-party readers.

### D2. Scale law is two orthogonal fields, admitted per combination

```text
ScaleLaw = { anchor: Group | Row | Tensor | Channel,
             relation: Free | Tied { num, den },      // s_p = s_0 · (num/den)^p
             precision: F16 | Bf16 | F32 }
```

The ladder is `Group × Tied(1/3)`; SALT V2's joint fit is `Group × Free`. A future anchor or relation
is a new value of one field, not a new format.

- All enums are `#[non_exhaustive]` with exactly one wire tag per variant.
- `ADMITTED_LAWS` lists the admitted combinations, and **each declares its own maximum plane count**.
  There is no global plane cap; the plane count is a `u8` validated against the law.
- Unknown tags, and valid-but-unadmitted combinations, are rejected with a typed `UnsupportedSchema`
  error.
- **Admission rule:** adding a combination requires, in the same change, a reference implementation
  in the core, frozen conformance vectors, and a conformance pass on every backend (native or
  emulated, D9).

Initially admitted: `Group × Free × {F16, F32}` (SALT V2, TSLT rows, training), `Group × Tied(1/3) ×
F16` (ladder), `Tensor × Free × F32` (I2_S import).

### D3. Basis is a first-class tensor field with one semantics

```text
Basis = Identity | Hadamard { block } | SignedRht { block, seed, domain }
```

- The basis rotates the **input axis**: the stored weights are `W·Bᵀ` and a matmul computes
  `y = (W·Bᵀ)·(B·x)`. Rotation is block-diagonal with a power-of-two `block` that divides `cols`.
- `Hadamard` is the normalized, self-inverse fast Walsh–Hadamard transform (today's
  `tritium-train` `fast_hadamard`, which moves to the core). `SignedRht` is a deterministic sign
  vector derived from `(seed, domain)` followed by the same transform, and **must** carry a block
  width (today's `SignedRht { seed, domain }` has none, which is why every runtime rejects it).
- The basis block is independent of the scale group.
- The basis is bound at load to its consumer: a matmul rotates the activation; a gather (embedding)
  un-rotates the gathered rows. The loaded type makes the wrong combination unrepresentable.

### D4. One container: `.trit`

- 64-byte header: magic, major/minor version, a `required_features` bitset (an unknown bit is an
  error), and offsets/digests for the directory and manifest.
- Blob store aligned to 256 bytes (CUDA/ROCm transfer, wgpu copy alignment, AVX-512), with a 4 KiB
  option for page-aligned mmap. Blob kinds: `AdditiveTensor`, `DenseTensor { dtype }`,
  `Asset { name }` (config, tokenizer, chat template).
- Directory at the end, located by a fixed footer, so writers can stream to a non-seekable sink.
- One CBOR manifest replacing `tritium.json`, `FrontierArtifactManifest`, `Qwen35CoverageManifest`
  and the manifest role of `SemanticModelManifest`, with a strict JSON view for humans and tools.
- `AdditiveTensor` geometry: 256-coefficient tiles, row-aligned (a ragged last tile is stored without
  padding); `group` ∈ {32, 64, 128, 256} dividing the tile; per-tile plane counts (`Uniform` or
  `PerTile`), where zero planes means a pruned tile. The plane codec is chosen **per tensor**.
- G64 and G256 are serializable, but each group size needs its own conformance vectors and parity
  evidence before it is admitted for a law (carries ADR 0028's G128-first requirement forward).

### D5. Quality/size levels are direct fits

Each level is fitted at its own plane count from the original weights. A level maps tensor names to
blob ids; identical blobs are stored once. Each level records its provenance:
`Direct { evidence }`, `ImportedPrefixOf { level }` or `Imported`.

This **supersedes** ADR 0028's exact Compact-prefix invariant. The reason is measured (2026-09-19/20,
Qwen3.6-27B fp master, Identity metric): the joint fit is not prefix-stable, so a sliced prefix is
1.6× worse than a direct fit at one plane and 2.4× worse at two, and ranking the allocator on those
prefix losses cost 14.34% of true distortion at the 27B compact operating point. A direct fit is
never described as a byte prefix, which remains consistent with ADR 0028's wording on refits.

Cost accepted: two levels of the same model store roughly the sum of both unless tensors coincide.

### D6. Entropy coding stays a transport

Joint-symbol Huffman (today's TSLJ code) becomes `Transport::JointHuffman { block }` on a tensor. It
expands to the tensor's plane codec before execution; the expanded codec defines resident bytes.
This keeps ADR 0028's transport boundary, including independently bounded chunks and seekable
random access.

### D7. Identity

New blake3 domains: `tritium.trit.additive.v1` for a tensor's semantic digest (law, basis,
geometry, allocation, canonical trits and exact scale bits; independent of codec and transport),
blob id over stored bytes, per-level `ModelId`, and a whole-file `PackageId`. The migrator records
every legacy id in the manifest so receipts and evidence pinned to old ids stay resolvable.

### D8. One backend contract

`TernaryBackend` gains tensor-level operations and loses its escape hatch:

```text
upload_tensor(TensorView::{Additive, Dense}) -> DeviceTensor
matmul(TernaryMatmul { act, tensor, act_quant })     // M >= 1
embed_rows(tensor, ids, out)
tensor_caps() -> per (law, basis, planes, group): Native | Emulated
resident(spec) -> Option<Box<dyn Executor>>          // optional
```

`as_concrete`, `upload_weights`, `mpgemm_with_act_quant` and `TernaryFormat` as a wire type are
removed. The scale law and basis travel inside the tensor, never as call arguments. The reference
implementation (`reference_ternary_matmul`, `reference_embed`, `apply_basis`) lives in the core, and
a `ReferenceBackend` is always registered, including on wasm and MCU.

### D9. Emulated tier

A backend with no native kernel for a combination decodes the tensor to dense at upload and runs a
plain GEMM. This is never silent: it is reported by `tensor_caps`, emitted as an evidence event,
subject to memory admission, and an error under `--native-only`. Every `tensor_caps` entry,
native or emulated, must pass the frozen conformance vectors or CI fails.

### D10. One loader, one runner

`tritium_nn::load(source, backend)` returns an architecture description, one weights type (every
linear is `Linear { dev }`, one `Embedding`), a tokenizer and a load receipt. Architecture is data
(`LayerKind::{Attention, DeltaNet}`, MLP kind, MTP head). One `Runner` drives a `Box<dyn Executor>`
(`prefill`, `step(batch)`, `tree_verify`, `kv`, `draft`). A backend's resident executor (today's
`CudaDecodeModel`, paged KV, batching, tree verify, MTP) is returned through `resident()`, so the
network crate never names a backend crate.

### D11. One quantization engine

`Engine::run(QuantPlan, WeightSource, TensorSink, Evidence)` in `tritium-quantize`.

- The feedback engine is `fit_with_feedback` (pluggable fitter, LDL, validated inputs), extended with
  the decay, ramp and `auto_decay` from `salt_fit.rs`. **`decay = 1.0` must reproduce plain GPTQ bit
  for bit.**
- Working precision is a parameter: `F32Accum64` (matches today's shipping `fit_tensor`) is the
  default until a recorded perplexity A/B justifies `F64`.
- Fitters sit behind one trait with the scale law as a parameter: a closed-form ladder fitter and the
  joint fitter.
- One calibration collector (input Gram, output Fisher, Kronecker metric) fed by one tap mechanism.
- One allocator: direct fit per level with blob dedup.
- `tritium quantize`, `tritium convert`, the Qwen3.6 path and Python `tritium.torch.ptq` each only
  build a `QuantPlan`.

### D12. Evidence is the log

A new crate, `tritium-evidence`, built on `tracing`.

- Typed, registered events emitted through `evidence::emit!`. Plain `tracing` events are
  diagnostics and never count as evidence.
- Envelope: `{ schema, v, run, seq, span, parent, t, payload, digest }`, hash-chained per span; a
  run's root digest is blake3 over its span roots.
- Schema ids are `tritium.<domain>.<name>` with an integer version field. The two legacy naming
  styles are imported, never written.
- Levels: `--evidence off | summary | full | det` (default `summary`) and `--evidence-out`, with the
  same setter in Python, the C ABI and wasm.
- **`det`:** per-span sequence counters (so thread interleaving cannot reorder events), logical time
  (wall-clock goes to an unhashed `timing.jsonl`), canonical floats, an allowlisted environment
  capture, and recorded seeds. Two `det` runs of the same plan on the same backend produce the same
  root digest. Numeric results are not promised identical across backends; the backend is part of
  the run fingerprint.
- **Receipts are views** folded over the log (`tritium evidence view | verify`), not stored objects.
- **Verdicts:** `Pass | Fail | Unknown { reason }`. `Unknown` never coerces to pass, and an
  aggregate over any `Unknown` required claim is `Unknown`. A claim marked `requires_independent`
  cannot pass from the run that produced it. This encodes AGENTS.md rules 1 and 2.
- blake3 is the canonical digest. sha256 appears only as `external_digests` on release and
  distribution events, where outside tools expect it.

### D13. One-way migration, then deletion

`tritium migrate` converts every legacy format into `.trit`, re-deriving and checking each legacy id
first and verifying trits and scale bits after writing. It never labels an imported level `Direct`;
turning an imported prefix level into a direct fit requires refitting from source weights. Legacy
`SignedRht` tensors without a block width are rejected. Once the committed fixtures and known
artifacts (including the Qwen3.6-27B bundle) are converted, the legacy readers are deleted, then the
migrator's legacy module itself. The deletion list is in the plan.

### D14. Performance gate

The existing CUDA decode gate (`benches/benches/e2e.rs`, `TRITIUM_2B4T_DECODE_4090`, ADR 0005's
`>5%` threshold) guards every change to `tritium-cuda` and `tritium-nn`. The resident CUDA kernels
stay byte-identical until the runner consolidation is complete, so the executor refactor can change
who builds the resident model but not what it runs. The baseline is re-recorded in P0 (see Open
questions).

## Consequences

- One definition per concept. A new transform, scale law or plane codec is one change in one place
  plus conformance, instead of 9 gates and 4 backend rewrites.
- Every backend runs every admitted tensor on day one through the emulated tier; native kernels
  become performance work with a correctness oracle already in place.
- Artifact ids change. Old ids stay resolvable through the manifest's legacy-id map.
- The C ABI version increments (the loader gains a backend parameter).
- Direct-fit levels cost more storage than prefix slicing when several levels ship together.
- Roughly 15k lines of dead or research-only code, ~110 receipt structs and five legacy formats are
  deleted over the migration.
- Research velocity for new scale laws slows by design: admission requires conformance everywhere.

## Open questions (to settle before or during implementation)

1. **Decode baseline.** Measured in P0 on `origin/main` `c9cf0b73`, 4090, BitNet 2B4T TQ2_0,
   `cargo bench -p tritium-benches --features cuda --bench e2e`, five runs on a quiet desktop:
   **373.9 / 374.7 / 380.3 / 380.9 / 382.1 tok/s** (median 380.3, spread 2.2%), perplexity 1.403205
   vs reference 1.402832 (rel 2.659e-4) on every run. The committed gate
   (`TRITIUM_2B4T_DECODE_4090` = 270 tok/s, 5% threshold) sits 29% below that median, so it cannot
   catch a regression smaller than ~31%. Decide whether to re-record it near the quiet-box floor
   (e.g. 360 tok/s, which a 5% drop puts at ~342) and whether to add per-kernel nsys medians as the
   contention-proof signal. Changing the constant is a gate change, so it rides on this ADR.
2. **Single file or sharded `.trit`** for models larger than a single file comfortably holds (the
   27B bundle is ~12 GB per level).
3. **`det` and thread count.** Whether `det` must also pin the rayon pool size, or whether per-span
   sequencing is sufficient.
4. **frontier_v3.** Whether it survives as a research crate on the unified tensor, or is deleted.
5. **Dual-write window.** How long legacy receipts are written alongside evidence views before the
   receipt structs are deleted.

## Definition of done

- [x] ADR accepted by the owner (2026-09-23).
- [ ] P0: decode baseline re-recorded and committed.
- [ ] P1–P7 gates in the plan, each recorded as evidence claims and independently reviewed.

## Acceptance 2026-09-23 — open questions resolved

Accepted by the owner with the recommended resolution of each open question:

1. **Decode gate:** re-record `TRITIUM_2B4T_DECODE_4090` near the quiet-box floor (360 tok/s against
   the measured 373.9–382.1, median 380.3), keeping ADR 0005's 5% threshold, and add per-kernel nsys
   medians for the resident decode kernels as the contention-proof signal.
2. **Container size:** `.trit` shards above a size threshold; the directory and manifest name every
   shard and its digest, and a single-shard file is the common case.
3. **`det` and threads:** `det` records the rayon pool size in the environment capture rather than
   pinning it. Per-span sequencing already removes interleaving from the hashed stream.
4. **frontier_v3:** deleted. Any solver in it that is wanted becomes a fitter behind the engine's
   fitter trait (D11).
5. **Dual-write window:** legacy receipts are written alongside evidence views until each view
   matches its legacy receipt on every committed fixture; the receipt struct is deleted then.
