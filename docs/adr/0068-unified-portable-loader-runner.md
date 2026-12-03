# ADR0068 — Unified portable text loading and execution

Status: PROPOSED (implementation candidate, 2026-10-12)

Implements ADR0044 D10 / plan0055 P4–P5; no empirical/public-release clearance.

## Decision

The existing `tritium_nn::load` becomes the common text-loading entrypoint for
standard HF/typed graphs and complete retained-file typed hybrid language/MTP
graphs. Its LoadedModel contains one `Runner` with an immutable ArchitectureSpec,
one private boxed host-executor interface, the real tokenizer and the existing
registered ModelLoaded view. Replace the return contract and migrate actual
callers; do not add a parallel public Qwen text loader. Legacy concrete runners
remain internal numerical adapters and legacy compatibility interfaces pending
their broader migration/deletion gates. No attention/DeltaNet math is copied.

ArchitectureSpec carries actual standard config/variation/vocabulary or exact
hybrid config, exposes ordered Attention/DeltaNet kinds and dimensions, and drives
the common runner's vocabulary, context, contiguous position and cache policy.
Standard and hybrid adapters own one stream, use their existing transactional
forward/cancellation/reset implementations, and report committed cursor only
after success. Prefill requires an empty stream; step requires a committed
prefix. The compatibility forward validates contiguous supplied positions.
Cancellation returns None and errors publish no output. Common greedy generation
reuses one extracted loop across legacy and common runners, preserving existing
EOS, maximum-new-token and reset behavior. MTP weights are bound privately as
Unverified; the common interface exposes status only, never executable draft or
tree verification without the existing parity authority.

Add explicit `ModelSource::TritFile` with path, level, existing receiving caps and
positive encoded/config/logical-decode caps. Open one retained File reader;
reuse actual directory lengths, decoder, shared TensorLoader/Linear, standard
model plan and ADR0067 hybrid assembly. No complete file read/extraction or
retained dense matrix shadow. Borrowed typed sources may use the same retained
reader over a Cursor, without copying the caller's complete source. Joined
salience still requires its admitted lineage carrier; do not reinterpret it as
an unbound ordinary file. Legacy weights-only entrypoints explicitly refuse the
new file source and direct users to common load rather than silently bypassing
text/architecture admission.

Derive architecture from actual config and selected complete tensor inventory.
Admit shapes/storage, every source/decode ceiling, required recorder context and
the real tokenizer/vocabulary before the first backend upload. Tokenizer source
caps remain 256 MiB JSON and 16 MiB config. Final retained-source verification,
runner construction and actual registered ModelLoaded emission precede return;
failure drops all private handles/leases. Source/package/model/level and actual
backend identities are observations, not complete/official/quality evidence.
HF identity remains explicitly unknown under the existing contract.

## Migration and rollback

LoadedModel.runner changes from ModelRunner to Runner and architecture changes
from ArchSpec to ArchitectureSpec; callers use architecture accessors rather
than pretend every graph has homogeneous ModelConfig. CLI shared loading and
tests migrate to the common return type. Legacy GGUF/SALT generation can adapt
its existing concrete runner without duplicating tokenization/output behavior.
Rollback restores the old return contract and removes the new file variant;
preserve old artifacts, gates and empirical receipts.

## Verification and limits

Test actual public load with typed standard and complete hybrid files, real
tokenizer assets, CPU/reference execution, retained identities and registered
load logs; compare prefill/decode/generation with original dense graphs. Check
positions, context, IDs, reset, cancellation/error rollback, private payload
cleanup, missing registration/assets, bad inventories/caps/tokenizer and actual
source mutation. Run existing standard/typed/lineage and Qwen parity suites and
compile migrated real callers.

This is the portable public loader/runner consolidation milestone, not full
P4/P5 completion. The first executor interface is internal and NN-owned;
backend-owned resident executors, paged/batched KV, tree verification/draft,
one final weights/graph type, physical native performance, full memory/capacity/
concurrency admission, HF hybrid/MoE/multimodal migration and deletion of all
legacy concrete interfaces remain required. Source custody is external;
terminal hashes are not an atomic external-writer snapshot. All original v1.1
training/frontier/Stage7/quality/hardware/serving/packaging/zoo/security/repro/
independent signing and human-public-activation obligations remain in scope.

## Implementation checkpoint — 2026-10-12

Code candidate `28a48300d1cef8a4d27a7828683ab08f579b90db` replaces the public
return contract and migrates the actual shared CLI caller. Retained ordinary
typed standard/hybrid graphs and borrowed typed graphs use the same public
loader and Runner. Existing joined-lineage loading retains its admitted carrier.
The generation loop is shared with the legacy numerical adapter, not copied.

Frozen default/tokenizer NN suites recorded 501 passes, zero failed/ignored;
strict scoped Clippy, CLI build/Clippy, docs, canonical precommit, formatting and
before/after source guards passed. Eight public hybrid dense/Uniform ×
CPU/reference × borrowed/file combinations and 24 actual B3 SALT-import fixture
executions (D2/B3 × group32/128 × preserved F32/F16/BF16 × CPU/reference)
exercise prefill/steps, with maximum public-runner logit error 2.3841858e-7
against the original dense fixture graph. Standard dense/SignedRHT file
generation matches its existing graph. Admission, cache failure/cancellation
rollback and unpublished-payload cleanup are tested through public load/Runner.

Durable evidence: `../archive/verification/unified-loader-wip-20261012/` in the
Tritium project directory (adjacent to this research checkout); controller,
frozen source/hash, terminal invocation/resource join, exact log and scope README.
This is NOT official 27B quality/performance, GPU, complete phase or v1.1 release
clearance; MTP remains Unverified. All remaining obligations above are unchanged.
Code publication still needs the applicable full gate; this checkpoint does not
grant a bypass, owner approval or public activation.
