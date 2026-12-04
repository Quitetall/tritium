# ADR 0067 — Qwen hybrid/MTP assembly through the shared tensor contract

Status: **PROPOSED** (implementation candidate, 2026-10-12)

- Decider: Brian Lam; no model-quality, backend/performance or public-release clearance.
- Implements ADR0044 D8–D10 and plan0055 P4/P5 prerequisites; does not replace their end state.

## Problem

The standard typed loader uses TensorLoader/Linear, but rejects qwen3_5 hybrid
config. The existing Qwen language/MTP graph builder supports substitutable
tensor sources yet the packed path still constructs SALT-specific projections.
An imported .trit therefore cannot feed that graph through the shared backend
contract. Another decoded dense model or SALT reader would preserve the wrong
architecture and erase memory/basis/backend semantics.

## Decision and interface

Add a weights-assembly method on the existing Qwen35TextWeights type, accepting
an already admitted retained TritModelReader, explicit complete level, existing
TensorLoader and explicit positive source/decode ceilings. Return the actual
parsed Qwen family config, language weights and unbound Qwen35MtpWeights.
Do not add another model runner, codec, fitter, receipt dialect or filesystem
extractor. Reuse the same language/MTP schema, graph builders and standard
typed dense/additive upload helpers. Every matrix, including embeddings and MTP,
becomes the existing shared Linear handle; preserved vectors/convolution tensors
retain exact shape and widening semantics. Basis stays inside the shared tensor
backend and gather/matmul consumer binding, not a guessed rotation parameter.

Require exact language-plus-MTP inventory (no unreported vision/deferred names),
manifest/config architecture agreement, exact shapes and appropriate storage.
Use the retained reader's actual directory lengths to check each encoded cap
before reservation. Use core UniformPlan/PerTilePlan to compute decoded trits,
f32 scales and count/index logical bytes without allocating. Dense decoded size
is exact element count times four. Check every tensor's shape/storage/logical
limits and recorder context before the first upload; source payload/capability
failures still retain their original semantics during assembly. Config reads
are separately capped. Stream one encoded tensor into a bounded temporary Vec,
reuse the existing decoder and upload, then release that source/decode storage.
No complete source/output package Vec or retained dense matrix shadow is required.

Reverify the complete retained source before and after private assembly. Failure
drops the partial language/MTP handles and their payload leases; prior registered
tensor upload observations are observations, not successful model-load receipts.
No ModelLoaded/completion/quality event is invented by a weights builder.
The caller may construct the existing Qwen35TextRunner and UnverifiedQwen35Mtp;
MTP execution remains behind the existing source-bound parity promotion gate.

Limits describe encoded and logical decode bytes, not capacity slack, metadata
already owned by the reader, backend allocations, parsed config, all preserved
vectors, concurrent uploads, KV/scratch/page cache or aggregate process RSS.
TensorPayloadBudget still controls shared retained payload leases, not those
other allocations. Immutable external source custody remains required; terminal
verification is not an atomic external-writer snapshot/security qualification.

## Gate and completion boundaries

Exercise the public weights builder with actual typed seek sources, original
complete Qwen fixtures and actual migration-produced PerTile models. Compare
language prefill/decode/cache progression against the existing dense graph on
CPU/reference, check MTP remains unverified, and test complete inventory, wrong
shape/storage/config, source/decode ceilings, missing registration, upload
failure/budget cleanup and actual source mutation before terminal publication.
Retain exact numeric comparisons and source identities. Fixture correctness
must not be represented as official27B quality, native GPU, performance or
production MTP clearance.

This is the actual shared-weight assembly prerequisite, not completion of the
unified public loader/ArchitectureSpec/Runner/Executor. Those must subsequently
consume this assembly, represent hybrid caches/graph variation as data, and
replace the separate legacy loading/execution routes after parity/runtime gates.
MoE, multimodal execution, full memory admission, resident GPU and all surface/
physical/quality/reproduction/public-activation obligations remain in full scope.
Rollback removes the new assembly seam, not existing artifacts/readers/gates.

## Candidate implementation checkpoint — 2026-10-12

Code `e4aa75e8b201b8e8aaebbc9cf08c7613211310c1` on the owned
`codex/seek-package-reader` worktree implements the weights builder and the two
retained-reader encoded-length queries. It reuses the existing typed decoder,
TensorLoader, Linear, language/MTP schema and graph builders. No new runner or
mathematical implementation was introduced. Every expected matrix name,
including the shared embedding, untied head and MTP projections, is checked
against actual registered upload observations. MTP remains Unverified.

Seven new interface tests cover 18 execution combinations: ordinary dense and
uniform packages on CPU/reference (four), actual B3 SALT imports into D2/B3 at
groups 32/128 with F32/F16/BF16 preserved tensors (twelve), and SignedRht binding
through embeddings/projections on CPU/reference (two). Three-token prefill and
two cached decode steps compare final hidden rows/logits/cache progression with
the existing dense Qwen graph after dropping the typed source. Largest measured
absolute fixture error is `4.7683716e-7` (fixed fixture bound `1e-5`). Numeric
reference execution is explicitly emulated, not native-device qualification.
These tiny profiles establish no practical compression ratio or 27B quality.

Negatives check missing/extra/renamed/vision names, matrix/vector shapes,
additive preserved storage, manifest/config architecture, malformed config,
absent level, positive/zero config/source/logical-decode ceilings, missing
registration, actual PerTile decoded limits, payload-budget/backend failure,
and original File mutation after config admission. Failure leaves no successful
weights return and releases every private payload lease; earlier tensor upload
observations are not retracted or promoted to successful model-load evidence.
The original seek-reader parity tests also verify exact encoded lengths and
absent-name errors against the borrowed reader's actual bytes.

Frozen scoped verifier `tritium-qwen-shared-scoped-20261012.service`, invocation
`4e02997f65c84b3cbcb77e542f8eee2a`, ended at `2026-10-12T09:36:09Z`, exit 0;
fresh terminal state is inactive/dead with MainPID 0, Result success and Exec 0.
Format/NN libraries, typed manifest/PerTile/retained-reader tests, Qwen HF/text/
MTP/shared tensor-loading tests and original model-import caller: **578 passed,
zero failed, zero ignored, ten test runners**. Scoped strict Clippy, warning-denied
docs, canonical precommit, diff and before/after source hashes passed. The normal
hooked commit matches all nine frozen files exactly and the owned code tree is
clean. This is not full workspace/all-feature/physical/model verification.

Start/done and terminal journal accounting join the exact invocation: whole-check
peak `1,672,646,656` bytes, CPU `75,007,833,000` ns, wall `2m18s`. These include
compilation/tests/docs and are not load/inference RSS or performance receipts.
Custody: `/home/brianklam/Projects/Tritium/archive/verification/qwen-shared-assembly-wip-20261012`.
Frozen source tar SHA256:
`3494d2cba066427206283557f8558769b34162943c3ad3906bd0bea934e69773`;
scoped log SHA256:
`934154cc50ce7cc611987b45d48c60ad10cf6efc8191391d8fde365d161d1c90`.
Pre-freeze fixture/compiler mistakes are recorded in custody, not erased from
the account. Own scratch is removed after custody; original campaigns, old
caches, protected bundles, shared caches/services and foreign WIP are untouched.

Code remains unpublished: fresh remote release-branch readback is
`70ed41f7bbe9019f121f2b3024afcf6ac8c53306`; `/mnt/4tb` is 91% used and the
full publisher/prepush build remains disk-gated. No hook bypass is authorized.
ADR0067 remains PROPOSED and clears no complete P4/P5 or public-release gate.

Next integrate this assembly into ADR0044/plan0055's one public loader,
ArchitectureSpec/weights/Runner/Executor, with hybrid/MTP caches represented by
the shared graph contract; retain source/model identities and MTP promotion,
then migrate actual surfaces and retire legacy paths only after parity/runtime
gates. Full scope also remains source/shards/mmap/full memory and four actual
bundle migrations; PyTorch/HF training; frontier solvers/refinement/activation/
mixed precision/nine levels; GPU/out-of-core/capacity; Stage7 and official Qwen
language/MTP quality/tasks/runtime/physical-byte/reproduction; physical backend/
browser/WASM/MCU/distributed training; production serving/plugins/deployment/
security/acceptance; same-source RC/wheels/ONNX/Colab/docs/community/audited zoo;
independent security/operator/signing gates and explicit human public activation.
