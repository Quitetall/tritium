# ADR 0058 — Typed model quantization engine and package/log binding

Status: **PROPOSED** (implementation candidate, 2026-10-10)

- Decider: Brian Lam; no owner profile freeze or release authorization recorded.
- Implements accepted ADR0044 D1/D4/D5/D11/D12; follows ADR0054/0056/0057 candidates.

## Decision candidate

Define a Rust-owned model `QuantPlan` with an exact complete source tensor
inventory (name, shape, original F16/BF16/F32 precision), dense preservation or
per-tensor direct fit and explicit metric selection, complete named assets,
global quality level labels and explicit logical byte limits. Fit counts may
vary per tensor/level. Retained dense values are not described as ternary.

`Engine::run(plan, WeightSource, TensorSink, EvidenceRecorder)` owns conversion.
Two real source adapters provide original raw bytes: in-memory and already-open
seek-backed multi-shard safetensors. The engine checks exact inventories, validates
plans before payload work, computes original byte digests itself, and widens the
same actual bytes through the shared format decoder. Adapters never supply a
trusted content hash or a different purported decoded source. A requested Gram
must be present, bounded, valid and match its requested digest; no fallback.
Assets retain exact bytes. This binds observed tensor content, not HF repository,
container header/index identity, stable source files or calibration dataset identity.
Concurrent source mutation still needs immutable-source/reproduction admission.

Registered `quantization_started@1` and `quantization_completed@1` observations
surround the existing per-tensor recorded controller. The completed observation
binds original raw sources, assets and complete output inventories without fit
annotations. A consuming evidence seal exposes immutable JSONL/root/log views.
Only a verified complete fit log supplies actual run/span/root references for
`LevelFit::Direct`. Dense-only conversion is `Imported`, not fictitious fitting.
The fit-stage run is sealed before package writing, avoiding a manifest/log hash
cycle. It records successful fitting, not publication or release approval.

Reuse canonical typed manifest encoding and the existing package writer, which
deduplicates actual stored bytes. Add a bounded writer entrypoint that checks
the computed complete size before output allocation; the legacy writer remains
byte-identical and retains its previous behavior. After writing, bind the actual
typed package back to the sealed log: architecture/assets/inventories/provenance,
dense preservation and fitted semantic digests must agree before any publication.
Replay checks strict registered payloads and complete plan/source/output/fit
correspondence, not truth by independently refitting or approving quality.

Memory and directory sinks publish the same checked package and sealed fit log.
The directory sink creates a new output directory exclusively, writes/syncs
evidence and an unpublished package, and commits `model.trit` with a no-clobber
hard link. Before that commit point, errors leave no public model; cleanup removes
only known owned files, never unrelated injected data. Post-commit cleanup or
directory-sync problems are explicit warnings, not hidden errors claiming no
artifact exists. OS sync success is not power-loss/security qualification.
Existing destinations are never overwritten. No external command is required.

## Boundaries and full remaining work

This is the common engine's initial model path, not another numerical pipeline.
It still retains encoded blobs and the final single-file package in memory.
The next additive writer candidate shares one validated deterministic layout and
chunk emitter between the original Vec writer and a caller-owned `std::io::Write`
adapter. The latter admits the complete physical byte bound before its first
write, emits borrowed blobs and bounded padding without materializing the complete
package, and computes PackageId through the existing incremental PackageHasher.
Invalid plans leave the destination untouched; an I/O error is explicitly partial
output with no returned success identity. It does not flush/sync, overwrite or
publish for the caller, and must be used behind existing no-clobber publication.
Golden old-writer byte/identity parity, dedup/order/alignment, short writes,
Interrupted/WriteZero/fault failures, pre-write rejection and actual file I/O
are required. Borrowed source payloads and metadata remain retained; this alone
does not clear source/encoded-blob spooling, mmap or aggregate process RSS gates.
Logical source/asset/retained-blob/package bounds are not complete process RSS,
solver/Rayon/source-header/tokenizer/device/KV admission. Streaming/spooled sinks,
mmap, physical shards/per-tile/entropy and GPU/out-of-core fitting remain required;
they must preserve this source/log/package binding. Common feedback/fitter seam,
unified calibration/direct allocator/frontier profiles and thin convert/quantize/
Qwen/Python migration remain. The standard loader owns architecture/tokenizer
admission; engine format integrity does not assert arbitrary model execution.

No existing law/group/plane limit, golden, numeric precision or release gate is
weakened. Owner acceptance/all projections/migration, official Qwen language+MTP
quality/runtime/bytes/reproduction, all physical backend/browser/training/serving/
security, RC/zoo/community/independent clearance and human activation remain open.

## Verification and rollback

Exercise both source/sink adapters, multiple real safetensors shards and original
F16/BF16/F32 bits; independently fitted levels versus the actual shared fitter;
dedup and exact dense preservation; recorded/replayed/package-bound provenance;
bounded writer byte parity and pre-allocation rejection; invalid inventories,
missing/changed metrics, source/sink failure, tampered logs/packages and existing
output preservation. Load an engine-produced complete model through the actual
shared NN/tokenizer/CPU path using existing fixtures, without a copied neural
oracle. Run narrow tests and canonical gates on the committed tree. These are
software candidate checks, not Qwen quality, speed, memory or release clearance.
Rollback removes only the additive candidate; legacy entrypoints/evidence and
immutable artifacts are neither relabeled nor rewritten.
