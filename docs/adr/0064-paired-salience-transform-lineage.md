# ADR 0064 — Paired salience folding and derived-source lineage

Status: **PROPOSED** (2026-10-11; no owner acceptance or empirical clearance)

- Decider: Brian Lam.
- Implements ADR0044 D1/D11/D12, ADR0060/0062/0063 and plan0055 P3.
- Inspected software source: 5093e234f7c3146d4b9055f4dbf435a52c56e0df.

## Problem

The actual legacy convert path measures salience on the original dense model,
folds both projection weights and their graph partners, then measures fitting
Grams on the **folded** model. Its source identity cannot truthfully collapse
these two models. The current typed engine's KeepDense preserves exact source
bytes; it cannot represent a modified norm as an unchanged original norm.
CalibrationCacheRequest.model currently binds the actual source consumed by
fitting. A cache measured after folding cannot be declared measured on the
untouched HF source just because both models are mathematically related.

The numerical fold currently lives in NN calibration. Moving only a renamed
CLI entrypoint, injecting silently pretransformed weights, or copying another
fold/identity/receipt pipeline would preserve the architectural gap.

## Decision candidate

Use one shared Rust numerical module in tritium-quantize for the paired fold.
The existing NN Arch/name mapping remains a real graph adapter; quantize must
not depend on NN. A paired operation scales projection input columns and divides
the corresponding preceding norm channels or linear partner output rows by the
same actual scales. Shape/statistics/alpha/finite-positive scale validation
precedes mutation; failures cannot leave caller-owned tensors partly modified.
Do not turn checked primitives into claims that an arbitrary graph is foldable.

Preserve the valid legacy profile's exact ordered operations: f64 second moments
divided by actual sample rows; sqrt with 1e-8 floor; ordered log-sum/geometric
mean; powf(alpha); f32 scale cast; then f32 multiplication/division. Alpha must
be finite in [0,1]; rows and channel counts positive; second moments finite and
nonnegative; stored scales finite and positive. Reject malformed geometry and
nonfinite transformed outputs explicitly. This new checked path need not
reproduce legacy panic/NaN behavior for invalid inputs.

For each supported tied-head SwiGLU layer, preserve this order:

1. Scale q/k/v input columns; divide attention norm channels.
2. Scale gate/up input columns; divide feed-forward norm channels.
3. Scale down input columns; divide **up output rows**.

In particular up's column multiplication precedes its row division; combining
the factors changes f32 rounding. Preserve untouched o_proj, tied embedding/
head and final norm. Do not invent partners for these tensors. Untied, biased,
hybrid, MoE and MTP graphs require explicit graph-specific admissions, never
fallback to a purported universal SwiGLU recipe. Algebraic cancellation is not
bit-identical finite-precision logits or a quality guarantee.

## Source and evidence lifecycle

The complete migration must represent three actual stages, not a fake v1 fit:

```
original dense A --paired graph transform--> derived dense B
derived dense B --actual cache capture and direct fitting--> quantized C
```

A and B use the existing observed raw-content identity derivation on their own
complete tensor/asset inventories, including actual dtype and byte bits. A
derived identity is not a pointer to A, a copied A hash, or a hash of only the
transform request. Keep unmodified raw tensor/asset bytes exact where possible;
declare transformed output dtype explicitly (legacy calculation/output f32).
The intermediate dense source is staged immutably/no-clobber and may be reused
without repeating calibration. An identity transform still has a stage record;
do not require A != B when the actual complete contents are equal.

Add Rust-owned typed transformation request/observations and derived projections
before serialized producers. Bind A, B, the exact ordered named graph pairs,
actual second-moment content/row counts, alpha bits, numerical policy and capture
context. Typed start/completion observations derive identities from bytes actually
consumed/produced, not caller-supplied assertions. Existing identity domains,
v1 numerical events and their bytes stay unchanged. Recipe/context declarations
are not proof that token selection, tokenizer, teacher or graph execution ran;
record and replay actual capture evidence before making those claims.

Caches for the fitting stage bind **B**, the actual tensor interpretations and
executed capture context. Existing Engine runs on actual B using its existing
guard, cache/fit/log/package/sink implementation. KeepDense there preserves B;
it does not claim that the same tensor was untouched in A. Direct-fit evidence
means direct fitting from B, not direct fitting from A. Required lineage joins
the admitted transform root A->B and fitting root B->C. A package/log admission
that claims the complete transformation must require both roots and exact shared
B identity, reject missing/foreign/ambiguous stages, and make the chain available
to an independent verifier. Decide the exact typed carrier/version through this
ADR's implementation amendment; do not smuggle lineage into an optional asset
that ordinary verification silently ignores. No fabricated quantization_started
or Identity metric substitutes for executed transformation/calibration.

Limits distinguish source payload, current decoded tensor, scale/statistics,
derived spool, retained output and complete process RSS. Initial in-memory
numerical integration is not out-of-core or RSS admission. Complete source lock,
durable spool/mmap/streaming and mutation detection remain obligations before
large model qualification. Do not add a second full-model clone to the fitting
engine or start a heavy campaign to validate a software-only refactor.

## Execution and verification sequence

1. Centralize checked paired numerics and adapt the actual legacy fold without
   copying graph/name/forward logic. Compare bit patterns against the actual
   clean pre-change production fold, not a copied formula in a test. Exercise
   multiple layers, zero/unbalanced moments, alpha 0/0.75/1, shape failures and
   overflow; confirm no caller mutation on error and unchanged o_proj/head.
2. Add typed transform request/observations/projections and actual A/B source
   and sink integration. Replay full inventories, ordered operations and
   outputs; reject changed source/statistics/order/dtype/context/missing partners,
   budgets, partial writes and existing destinations. Preserve old event bytes.
3. Capture actual folded-model B inputs on the shared tape; bind/replay caches
   with existing cache machinery. Test A-cache/B-fit swaps and foreign transform
   roots. Do not rescale old caches and pretend the declared capture ran.
4. Admit complete A->B->C lineage through one shared typed verifier and actual
   package loader. Require semantic output/root agreement; missing or unknown
   mandatory stage versions fail closed. Legacy C-only artifacts remain explicitly
   legacy/imported, not retroactively transformed-source-qualified.
5. Route actual model-aware CLI conversion through those modules, preserving
   rotation, tied gather/head, ragged groups, ladder/GPTQ decay/ramp/refit and
   declared singular-metric behavior. Run actual legacy numerical/artifact/
   loaded-logit differential fixtures, then verify migration of **both** known
   campaigns before retiring producers. Extend Qwen/Python/HF afterward in P3 order.
6. Run narrow tests, fmt/drift/strict lint, exact-commit canonical checks and
   normal publication. Software fixtures are not real-Qwen quality/performance,
   physical-backend, byte-reduction, SOTA or independent reproduction gates.

Rollback removes only the additive candidate path; preserve immutable stage
artifacts/logs and existing legacy readers/producers until migration admission.
No source/model weights, foreign WIP or old campaign outputs are deletion targets.

## Full remaining scope

This is the required paired-transform migration contract, not all P3 or v1.1.
Shared shipping feedback/full f64/direct allocation/frontier methods/refinement,
GPU/out-of-core/full RSS/frozen profiles/projections/shards/entropy; native SIMD/
physical backends/resident architecture/hybrid/MTP; Stage7/official Qwen language
and MTP quality/runtime/physical bytes/independent reproduction; browser/WASM/MCU/
distributed training; production serving/deployment/security/acceptance; source-
identical RC/wheels/ONNX/Colab/audited zoo/docs/community/signing/second operator
and explicit human activation all remain required under the unchanged ADR0033.

## Numerical implementation checkpoint

The owned codex/paired-salience-fold candidate centralizes actual smooth_scales,
scale_cols and divide_rows in tritium-quantize; legacy NN research imports remain
compatible reexports. The real NN fold is now the graph adapter to SaliencePair,
with fallible try_fold and unchanged ordered operations for valid inputs. It
still clones the model; it does not yet execute/record the typed A->B->C lifecycle.
Five paired numerical tests cover norm/linear partners, alpha0 bits, bad stats/
geometry/scales and late overflow/nonfinite rejection without partial mutation.
Actual production caller fixtures cover 18 layer/statistics/alpha contexts and
unchanged tied embedding/o_proj/final norm, with an optional explicit byte output
for comparison against the actual clean pre-change production fold.

Initial scoped invocation7c2d6180cc534f6bb92735611fd2290c failed101 on the
public type's missing Debug implementation. Source/control/log/exit were archived
in paired-fold-wip-20261011 before correction. Corrected invocation
1005e77dff9f40b4b65fdcac439fce96 is terminal101: all173 paired/NN graph/oracle/
library tests and scoped strict all-target Clippy passed, then strict rustdoc
rejected the alpha comment's unresolved link `0,1`. Complete second source/
failure log/exit/hash are retained before correction. Code-formatting that range
fixes the doc without suppressing the gate. Scoped3 invocation
1d47e2921eb740ee90f2bdbc1e59661a is terminal exit0:173 candidate tests, strict
scoped Clippy/docs/fmt/guards passed; actual cleanbea5 production fold matches18
complete weight/norm output fixtures bit-for-bit. Temporary baseline probe was
removed and clean tree verified. Both78912-byte outputs have SHA256
8e33fc23650b6cb27933a00fa58d28b94e511995de0e044b3c582ff386afa0fc.
After the numerical hashes were verified unchanged, parentCLI repairb4d4ef28
was fast-forwarded and source69067b79a370644cc6b949b313c350cefa0de3f0 committed
with ordinary hooks. Exact source/scoped terminal controls/log/exit/actual oracle
bytes are saved in paired-fold-69067b79-20261011.

Exact invocationc88535a253cb4819a98f8639e619c285 is terminal101: combined
package test compilation links a cached quantize library missing the two new
exports. The committed source unconditionally exports them and Cargo metadata
points at the correct checkout. Single-package tests pass; quantize+CLI selection
repeats E0432 without concurrency or source changes. Its selected cached library's
dependency list omits the salience module. This is a cached-library discrepancy;
source is unchanged. Stable checkout build-flag namespace probe
ea46ecdfe00642adbcbbcddd76175daa is terminal exit0: same minimized combined
selection now passes all5 cases and source guards. This supports stale feature-
selected shared-cache artifacts; no numerical/source change. Diagnostic logs/
controls are archived. Full original committed regression/docs/canonical checks
under db66036ee0aa4cc099c9df838826a748 are now terminal exit0 with stable
source-path remapping, reusing b2:838 passed/69 declared ignores across128 test
targets; actual old-fold byte comparison, strict docs, canonical projection/
bare-metal/default/all-feature/Windows GNU lint and actionlint pass. ShellCheck
is unavailable and explicitly warned, not claimed. Actual oracle bytes retain
SHA2568e33fc23650b6cb27933a00fa58d28b94e511995de0e044b3c582ff386afa0fc;
the complete exact log is e97b14150e154c326671f3b1a42a7e6c158adaed2dbbf2203433a6e77abeb0e8.
Terminal controls/log/exit/bytes are archived under paired-fold-69067b79-20261011.
No cache deletion/new build directory. Normal publication and native hosted
checks remain required. Parentb4d hosted CI is red on an unrelated CLI fixture
context mismatch diagnosed in ADR0063; the test adapter repair remains a
separate candidate. Durable verification namespace behavior must follow the
new per-checkout Cargo build-dir policy without shared explicit overrides.
Failed exact results are preserved.
No complete migration/lineage/quality/performance/empirical clearance is claimed.

## Implementation amendment — declared-statistics source stage

Add the Rust-owned SalienceTransformPlan with complete original tensor/asset
inventories, expected observed original source, ordered uniquely named paired
operations, explicit norm-channel/linear-output-row inverse axes, exact alpha
bytes, exact little-endian f64 moment content/count/declared rows and the one
LegacyF64ScaleF32V1 numerical policy. Transformed tensors are stored as F32;
untouched tensor dtype/raw bits and every asset remain exact. Projection/partner
aliasing inside a pair rejects. A tensor may occur in later pairs so the actual
up-column-then-up-row composition remains expressible; do not sort operations.

The initial source-stage controller consumes the actual existing WeightSource
and shared dense validation/decoding/identity derivation, applies SaliencePair
in declared order and returns one private-field immutable in-memory B source
with a typed complete A/B observation. It does not copy fitting/sink/identity
algorithms or emit fake v1 quantization events. Reusing B through WeightSource
lets the existing engine and calibration cache builder consume its true identity.
Caller source bytes are never mutated; failures return no derived source.
Bound original/derived payload totals and pair working vectors before allocation.
These are logical limits, not full RSS, source locking, durable spool or out-of-core.

This first profile explicitly declares statistics rather than claiming executed
graph/token/teacher capture. The observation must say Declared; hashes/shape
agreement cannot promote it to an admitted captured-statistics recipe. Actual
NN capture and typed start/completion event replay remain mandatory next steps.
Likewise this is not the final package carrier: the in-memory stage has no
publication or standalone release-admission path. Do not put its metadata into
an optional asset or call ordinary B->C verification complete A->B->C admission.
Before any serialized derived-stage/model producer, specify the mandatory
versioned manifest/log carrier and rejection behavior in a further amendment.

Verify actual A/B identities, exact untouched bits/assets, F16/BF16/F32 touched
output dtype, ordered shared numerics, alpha0 identity on F32, wrong original/
moment bindings, aliases/missing partners/inventories/budgets, late overflow,
no caller mutation and real B->C engine/cache binding. No heavy model campaign.
Full typed event/capture/carrier, durable staging, surface/campaign migrations
and every full v1.1 obligation above remain required.

### Declared source-stage software checkpoint

The actual controller now consumes WeightSource A, verifies complete raw
identity/statistics/geometry/bounds, applies the shared ordered SaliencePair,
and returns private-field immutable in-memory B with typed observation. Nine
JSON projections come from the owning Rust generator. Existing source binding,
decoding, identity, cache, fitter, package/log verification and sink machinery
are reused; no fake v1 transformation fit or old-A Gram reuse was introduced.

Invocation9b9eb883ce8b42abbb7dca8c8650a1a1 failed101:7/8 focused tests passed,
but the new output-free cache fixture requested forbidden nonzero damping.
Invocationef645eb811334824bef12d2c10174043 failed101:9/11 focused tests passed;
two cache fixtures underdeclared the existing collector's required1710080-byte
numerical budget. Both complete source snapshots/control/log/exit are archived
under source-transform-wip-20261011 before corrections. Fixture damping is now
zero and budget derives from the actual collector plus retained cache payload;
no production gate was weakened. Invocation2dd769ecdeaf4b4381cb54d394b2a42d is
terminal0:all11 focused cases, full quantize all-target tests (10 declared ignores),
actual generator/drift check, strict schema/quantize all-target Clippy/docs/fmt
and diff/parent guards passed. Scoped logSHA256 is
3e5b2033b888c4884cd39d5f3ffb04b4b31d819e6f972447efb5520b22b62cf3.
Actual memory/safetensors adapters, plain and calibrated B->C Engine/package/log
calls and A-cache/source-swap rejection are exercised by toy software fixtures.
No captured real-model statistics, durable stage/carrier, full lineage, quality,
performance, SOTA or release admission is claimed. Exact committed checks and
normal publication remain next; the full unchanged v1.1 scope still applies.

## Implementation amendment — standalone declared transform evidence

Add distinct Rust-owned SalienceTransformStarted/Completed payloads and v1
tritium.quantize.salience_transform_started/completed registrations, using the
existing envelope/JCS/sequence/hash-chain/run-root implementation unchanged.
One root span records the typed request at sequence0 and actual complete A/B
observation at sequence1. Start is a request, not a claim that A was observed.
Completion binds actual source inventories/digests, ordered actual stored scales,
and the same complete request; Declared statistics remain Declared.

The typed view rechecks integrity/version/strict fields, lifecycle/ancestry,
complete ordered inventories and pairs, output dtype/shape, unchanged tensor
content, valid positive finite scale bits and independently derives both recorded
identities through the existing source identity module. Hashes alone do not prove
the transform's arithmetic, original bytes, graph or capture execution. A start
without completion returns no complete view; orphan/duplicate completions fail.

The recorded controller consumes a real source through the existing SourceTransform,
emits only these real transform events, seals the actual recorder and checks its
one complete view before returning B and evidence. Replay through the same shared
controller consumes actual A and declared moment vectors again, and compares the
entire computed observation against the sealed typed view. It rejects a foreign
source, moments, policy/order or output even when a malicious log has a valid
new hash chain. A recorded claim may pass structural folding yet fail actual
byte/numerical replay. Do not collapse those two verification levels.

This standalone log publishes no dense/model payload or optional package asset.
It is not a durable serialized derived-model stage, mandatory A->B->C carrier,
captured-graph admission or qualification receipt. No existing C-only artifact
claims transform lineage from this additive path. The exact mandatory versioned
model/stage manifest carrier and loader rejection rules must still be decided
before any such artifact producer. Durable staging, actual B-bound capture,
complete joined loader/verifier, all surface/campaign migrations and full v1.1
requirements remain required. Old event bytes/domains/readers stay unchanged.

The existing CLI evidence verify/view commands must invoke this shared typed
view for recognized transform schemas, so a malformed known payload with a valid
hash chain cannot be reported as generic integrity success. Their existing
integrity-only output is unchanged: neither command performs actual source/
numerical replay or establishes full qualification. Test real recorded transform
acceptance and valid-chain unknown-field rejection through both commands.

### Recorded-transform software checkpoint

The candidate now implements those two distinct events, shared structural view,
actual run_recorded/replay controllers and actual CLI verify/view integration.
Scoped invocation4a4c75eb9b0d41989a91a99bad4d20f6 passed17 focused plus full
evidence/quantize tests and strict lint/docs/drift. Expanded invocation
9fd480bf21a84ec7b6604f4c29e09209 failed101 because two new CLI fixtures omitted
required config/tokenizer assets; source/control/log/exit were preserved before
fixture correction. Invocation2be024f85a594370a3f886d3193730ee is terminal0:
all17 focused, full evidence/quantize all-target and12 actual CLI evidence tests,
strict schema/evidence/quantize/CLI all-target Clippy, strict docs, projection
generation/drift, fmt and parent guards pass. Its457 test executions include the
focused suite repeated;10 declared real-model ignores are not qualification.
LogSHA256251891ef63cef249c7321f494c1818a7cb24137e6f7387f75d785177d4c369a.

Source-stage72fa exact invocation9161f05c3a95444f88416ee8f74c5548 failed101 on
four unchanged CLI child60-second deadlines. The actual unchanged narrow fixture
passed0.406sec and full default-parallel5-case target passed2.414sec in separate
terminal controls; host IO pressure declined, but causality/performance is not
proved. No deadline, concurrency or production code changed for those probes.
Exact retry712a94da542c404984d82603b4ade3f3 passed all5 command parity cases,
then failed three legacy generated-directory tests with OS NotFound: they guessed
the executable beside intermediate test binaries, contrary to the workstation's
split Cargo build-dir policy. ADR0063 records the separate three-helper repair
committed201a0ab9fa53e0b434ff117f95f9c1e7b67ac93c. Both exact failures remain
archived and failed. No canonical/full release clearance follows from scoped
checks. The repaired parent was fast-forwarded only after both owned verifiers
were terminal; exact combined committed verification/publication remain next.

No full A->B->C carrier, durable model staging, actual captured-statistics
admission, model-aware surface/campaign migration or empirical obligation has
been removed. The full unchanged ADR0033 objective remains active.

The recorded controller is now ordinary committed7e0d4c8e5d2685f79a611ee253ee6ba9f49ab6a4
over201a0ab9. Complete committed sources/scoped controls are saved at
transform-evidence-7e0d4c8e-20261011 and binary-paths-201a0ab9-20261011.
Exact invocation6c1ee3acb99546369460bec7324974ad is terminal101:881 tests
passed with69 declared ignores across132 targets, and the actual old-fold output
matches all78912 bytes (SHA2568e33fc23650b6cb27933a00fa58d28b94e511995de0e044b3c582ff386afa0fc).
Strict docs expanded to the CLI then failed its preexisting backends.rs link:
`error: unresolved link to TernaryBackend`. The trait exists in tritium-spec,
but is not imported into that module. Preserve the failed exact log
SHA25630eb56db72dc3a1a113427feed60c90ba953cfc70b0c3af74b88a9c0c03a11d4.
Canonical prepush was not reached; public code remains unpushed. A qualified
intra-doc link repair must pass the original strict command and new exact
committed gates without allowances or removing the CLI from the docs sweep.

The strict CLI-only rustdoc command reproduced the same unresolved link on
unchanged7e0d4c8e. Replacing only the link with the qualified
tritium_spec::TernaryBackend passed that exact command (-D warnings), fmt and
ordinary hooks; repairc620712e89e5ecae2043d0234865901d129257f1 is clean.
The complete combined/old-fold/docs/canonical check is rerunning on that exact
commit under invocation6a62f61ecec04988b8ec97ddbc0147d0; terminal
success/publication remain unclaimed.

That exact invocation is now terminal exit0 on clean c620712e:881 tests passed,
69 declared ignores across132 targets; actual original-fold78912-byte equality,
strict schema/evidence/quantize/NN/CLI docs, canonical fmt/projection drift,
bare-metal foundations, strict default/all-feature check-only workspace lint,
Windows GNU workspace lint and actionlint passed. ShellCheck is unavailable and
explicitly warned, not green. Complete terminal source/control/log/exit/oracle
bytes are retained at transform-evidence-c620712e-20261011. Ordinary hook-enabled
public push is a separate live operation; remote/native hosted success and all
empirical release gates remain unclaimed. No full phase or v1.1 clearance follows.

## Implementation amendment — mandatory durable stage and joined carrier

The dense B stage uses the unchanged .trit envelope with canonical CBOR
`["tritium.salience-source-stage.v1", SalienceSourceStageManifest]`. The Rust-owned
manifest contains schema1.0, the mandatory actual transform EvidenceReference,
and its complete observation. Payload bindings come from that observation:
every derived tensor is a DenseTensor blob of its exact declared precision and
content; every original asset keeps its exact basename/content; actual f64 moment
bytes are mandatory Asset blobs named `__tritium_salience_moments_{index:08}.bin`
in operation order. Original assets using that reserved prefix reject. Moment
payloads retain their exact bits, channels and declared rows; they are not a
claim of executed activation capture. Duplicate content may physically deduplicate
through the existing package writer, but missing/extra directory bindings reject.

The common package reader gains `read_trit_package_with_manifest_limit`: the
existing reader delegates with its unchanged global ceiling; the stage reader
supplies its receiving metadata cap. The shared header validation rejects that
cap before canonical CBOR parsing/typed allocation. Directory metadata retains
the common global ceiling; this is not an end-to-end RSS admission.

Opening a stage requires the exact complete transform log, not just a digest.
The common strict typed view must agree with every manifest observation/reference;
actual B bytes are finite/dtype/shape checked and independently rebound through
the existing source identity module. Actual stored moment vectors are checked
against the request before exposure. Unknown profile/version/field, noncanonical
encoding, wrong log/root/source/inventory/dtype/scalars or receiving byte limits
fail closed. Ordinary ModelManifest readers reject this different mandatory
profile; never tag B as Imported or fabricate a Direct fit to make it load.
A borrowed stage implements the existing WeightSource, without copying its dense
payload or silently retaining A Grams. Actual A->B numerical replay separately
uses the stored moments and a caller-supplied actual A, through SourceTransform.
Structural stage admission alone cannot establish arithmetic/captured-graph truth.

Buffered and writer exports share the existing .trit layout/dedup/hash/emitter.
The writer must not retain a second complete output package. Directory publication
uses the same no-clobber log/pending-file/hard-link commit and post-commit warnings
as DirectoryTensorSink, via one common callback implementation, not a copied
publication protocol. Receiver/producer caps distinguish package, metadata,
derived tensor, original asset and raw statistic bytes; they are not full RSS.
This first stage still starts from the in-memory controller. File-backed pair
fitting, source locks, mmap ownership and end-to-end out-of-core remain mandatory.

The subsequent quantized C carrier is fixed as canonical CBOR
`["tritium.salience-conversion.v1", SalienceConversionManifest]`, containing the
unchanged inner ModelManifest plus mandatory B stage PackageId, original A and
derived B identities, transform EvidenceReference and complete conversion root
EvidenceReference. New C producers/readers require the actual B package and both
logs; plain ModelManifest readers must reject this profile, never unwrap it and
ignore lineage. The common joined verifier requires the exact shared B identity,
full inventory/asset agreement, exact stage/package and both root references,
and existing fit-log semantic output agreement. Actual original/moment replay
is a separate explicit verifier level, required before any claim of verified
transform arithmetic. No missing stage/log can be synthesized from C.
Implement C production through the existing Engine's preparation/fit/seal/
package/sink implementation with an explicit derived-source context, not by
patching a published C package or building a second fitter/receipt pipeline.
No C producer ships before that shared joined loader/verifier is implemented.
Legacy C-only artifacts retain their old explicit semantics and event bytes.

The joined implementation exposes the actual complete conversion
EvidenceReference from the existing plain/calibrated views; it does not derive
one by guessing a span or selecting the first fitted level. Both views retain
the existing shared validator's actual run/span/run-root ancestry, including
dense-only conversions. No event serialization or identity domain changes.
SalienceConversionManifest fields are schema, model, stage_package,
original_source, derived_source, transform and conversion. Separate explicit
SalienceConversionLimits bound physical package and encoded manifest bytes;
these are not process RSS or a captured-statistics claim.

Extract the existing model payload validator as `bind_trit_model_payloads`,
consumed by the actual ordinary model reader and joined loader. This generic
typed-package binding operation is not provenance admission: callers must have
decoded/admitted their mandatory profile. The ordinary read_trit_model still
rejects the C tuple. The public joined loader requires an actual validated
StagedSalienceSource (whose construction requires B bytes and its transform log),
the C bytes and actual complete fit log, then reuses the same payload/fit-log
semantic validator. It returns no joined model on absent/foreign stage, source,
inventory, assets, references or fit output. The admitted fit log must contain
exactly the one completed conversion and its selected fit events, with no
unknown or unconsumed extra events. Structural joined success remains distinct
from re-executing actual A with the durable moments and from capture/quality.

Joined C admission also requires complete physical directory coverage. Add a
common TritModel payload-inventory validator using the reader's same typed blob
index selectors; every directory entry must be referenced by an admitted tensor
or named asset. Deduplicated shared entries remain valid. The joined reader
requires this check; the ordinary reader keeps its compatibility behavior.
No unreferenced asset, wrong-kind alias or extra payload is silently admitted.

Engine entrypoints for the plain and calibrated stage path require the actual
StagedSalienceSource; construct an internal immutable metadata-only context from
it, use B as the source guard and use the unchanged preparation/fit/seal/blob
path. Select mandatory C metadata before the one package write and run the
common joined validator before the existing sink publishes. Never first publish
or decode/repack a legacy C artifact. Metadata may be retained twice; no dense
B clone is introduced and full RSS remains a separate obligation. Calibrated
plans/caches must still bind actual B. Actual graph capture and model-aware
surface migration remain required after these software interfaces.

### Candidate joined runtime loading

Extend the existing non-exhaustive ModelSource with JoinedSalience containing
a borrowed JoinedSalienceModel and an explicit complete level. Construction of
that proof-bearing model still requires actual C bytes, the admitted B stage
and both actual logs through the shared joined verifier. There is no C-bytes-only
shortcut, optional lineage asset or ordinary ModelManifest unwrapping. The
existing ordinary Trit source continues to reject this mandatory profile.

Internally the prepared source either owns the ordinary TritModel metadata or
borrows the already admitted joined model view. Reuse the same prepare_trit,
complete standard-model inventory/config admission, load_trit, tensor upload,
tokenizer and recorded-load implementation. Do not copy graph assembly or retain
the dense B package in a runtime loader. The joined view owns only metadata and
borrows C; after admission the caller may drop B and its logs before loading.
The resulting runner owns its uploaded handles and may outlive C and the joined
view. LoadedSourceIdentity remains the actual C PackageId and selected semantic
ModelId, not the B stage identity or a new quality/provenance receipt. Structural
joined admission does not assert actual A arithmetic or activation capture.

Test Engine-produced dense and additive joined models through actual prefill
and cached decode on CPU/reference, after dropping B/logs, against the existing
legacy HF numerical oracle for the same stored C values. Test missing levels,
config/inventory mismatches before uploads, ordinary-reader rejection, payload
budget cleanup and actual tokenizer/load observation with the tokenizer feature.
This standard host-orchestrated path adds no hybrid/MTP or resident GPU claim.
Actual B-bound capture, model-aware CLI/Qwen/Python/HF and both campaign migrations
remain required; rollback removes only the new selector and its private adapter.

Stage tests must cross the actual record/export/open/source/sink interfaces:
buffered/writer byte identity, cold durable reopen after dropping B, exact mixed
precision/untouched/zero-alpha content, real B->C fitting, replay from stored
moments, wrong/missing/foreign log, rehashed payload/manifest substitutions,
strict profile/fields/canonical order, receiving limits, partial write cleanup,
existing destinations and post-commit warnings. Toy buffers are not physical
memory/performance, real-model quality, SOTA or release qualification. Complete
C integration, B-bound graph capture, all migrations and full ADR0033 scope remain.

### Durable-stage implementation checkpoint (committed, scoped checks passed)

The owned codex/paired-transform-stage checkout has ordinary committed
71d6b4049cf5f5a343436a68c4024e098b7efd6e over c620712e, implementing the Rust stage manifest/limits, canonical
mandatory profile, buffered/writer exports, common directory publisher callback
and borrowed StagedSalienceSource. Opening binds actual B payload/precision,
original assets and stored moments to the complete actual transform log;
verify_against_original separately re-executes the shared numerical controller.
No A Grams are retained. The common reader checks receiving manifest size before
CBOR parsing, retaining its unchanged default/global directory ceilings.

Scoped invocation8c40ed2490be4334aafa7cb8da297339 is terminal exit0:27 focused
source-transform tests, generation/drift, four-package all-target tests and
strict schema/format/quantize all-target lint/docs/fmt passed. Expanded invocation
835df0d3871548afbe77bf7507baed24 is terminal exit0:28 focused tests (11 new stage
cases),854 test executions including the focused suite repeated,15 explicit
ignores across48 targets, generation/drift, strict lint/docs/fmt and parent
guards passed. Its logSHA256 is
157be32f29aaeef2d2c527b14cbf3a86801cb1f1bdab57abe8dc3b092a2ab33c.
Calibrated fitting now exercises both in-memory B and a cold durable B stage;
actual negative-zero statistic bits and rehashed NaN/Inf/negative scalar
substitutions are covered. Focused
software cases include cold reopening after B is dropped, exact BF16 negative
zero/asset/moment bindings, actual guarded B->C fitting, identity/deduplicated
payloads, validly rehashed substitutions, strict fields/profiles/caps, actual
partial writer failure and no-clobber directory cleanup preserving an injected
foreign file. A self-consistent scale lie is structurally admitted but fails
actual A replay. Full-memory, captured-graph, physical backend, quality/SOTA,
power-loss/security and release gates remain unproved. WIP source/control are
retained at source-stage-wip-20261011. Exact committed canonical checks and
normal publication of71d6b404 remain unclaimed.

The previous clean c620712e public publication is now independently observed
terminal0 under push invocation8104e4abc8b043eaa8d6efd5a54b80d5; actual remote
feat/release-input-admission equals c620712e89e5ecae2043d0234865901d129257f1.
Hosted docs run38128240435 passed. Native CI38128240464 is terminal FAILURE:
macos-latest cargo test fails in the unchanged SALT pipeline fork test at
pipeline.rs:253 while setting UnixStream's five-second read timeout, with
OS22 InvalidInput "Invalid argument". Actual failed job114436980415 log is
preserved under the archive below. Ubuntu and native Windows jobs pass;
the ci-required aggregate correctly remains failed. Linux scoped checks cannot
prove a native macOS repair. Physical GPU/performance/real-serving jobs are
skipped, not qualification. Other hosted run verdicts require current observation.
Complete push/source/local verification evidence is archived at
transform-evidence-c620712e-20261011. The three finished owned verification
scratch directories were archived, tar-compared and removed; historical
campaigns and the unapproved August build caches remain untouched.

Next obligations remain exact verification/publication of the stage, joined
carrier and runtime adapter, actual B-bound graph capture/replay, model-aware CLI/Qwen/Python-HF migration
and both historical campaigns; shared shipping fitter/allocator/frontier
profiles, GPU/out-of-core/RSS and frozen projections; native/physical/browser
execution and training; official Qwen language/MTP refinement/quality/runtime/
physical-byte/independent reproduction; production serving/deployment/security
and human acceptance; same-source RC/wheels/ONNX/Colab/docs/community/audited
zoo/signing and explicit human public activation. No phase or v1.1 completion
is claimed.

### Joined-carrier software checkpoint (committed, scoped checks passed)

The owned codex/paired-transform-joined checkout has fast-forwarded the actual
durable-stage commit71d6b404 while preserving its separate C work. The candidate
now exports the Rust manifest/limits and mandatory canonical C codec, actual
conversion references, common payload binder/complete-directory validator,
JoinedSalienceModel and Engine's plain/calibrated stage entrypoints. Both use
the existing preparation/fit/seal/blob/write/sink path; joined admission occurs
before publication. No dense B clone, copied fitter or legacy-C repacking.

Preliminary cargo check is terminal0 (session3659). The initial180-second focused
test command is terminal124 (session33835) during compilation, with no test
verdict. Controlled invocation4820cde0d91e401582edec0d208772da is terminal101:
35/36 focused cases passed, but the unfinished-conversion fixture tried to seal
an empty recorder, which correctly returned EmptyRun. Source/control/log/exit
were preserved before correcting the fixture to emit an actual started event
without completion. No production or verification gate changed.

Corrected invocation5292ccfa155d4876a7237690828ed855 is terminal0: all36 focused
cases, generation/drift, four-package all-target tests, strict lint/docs/fmt
and parent guards passed. There were870 test executions including the focused
suite repeated,15 explicit ignores across48 targets. LogSHA256 is
94dca901bf134c3c71b41ac083108549ca58c595d12525d5abb6a2851e52b8f9.
The full corrected source/control/log/exit are retained under
joined-salience-wip-20261011. Ordinary hook-enabled commit
090b4f2783a003380cf17d24b823a4d3f7ef041b records the candidate over71d6b404.
Exact joined commit/canonical checks and publication remain unclaimed.

Separate clean71d6b404 exact invocation2a6eaa6d398546a59098df33296f54db is
terminal124: compilation consumed29m29s of its1800-second build-and-test bound;
no failing test verdict preceded that timeout. Preserved attempt4 logSHA256 is
59a05e1b7ca43ed36f897b6319778c57b8954d2f7b410b477219528c21bbd2b8.
Cached unchanged retry1d31bb05b8534670802743aa3c3e4165 is terminal101: compilation
finished2.39s, then three convert_plan_cli fixtures exceeded their unchanged
60-second child deadlines. Two cases passed; the target finished112.62s.
Preserved attempt5 logSHA256 is
4838df49b5e06d3b12a4893f3a86553d30382f8facbb75963f2c29742fb66271.
An unchanged single-case binary invocation of actual_plain_filesystem_conversion_
matches_engine_for_all_original_precisions passed80.20s with one case and four
filtered. During it an actual CLI child was sampled in uninterruptible D state,
while host IO pressure was some65.12/full60.32 percent over ten seconds. This
shows real IO waiting, not proof of the complete deadline failure's root cause.
No deadline, test assertion or source was relaxed. Canonical/publication checks
were not reached by these failed exact attempts and remain required.

The unchanged c620712e native hosted CI38128240464 attempt2 is now observed
terminal SUCCESS, including actual macOS job114444152577. The original fork-drop
test passes in its archived retry log; SHA256 is
68702d9cee3c09364d7b56d10af9d358374d87e535b3e7476169b1001572bf1f.
Attempt1 remains failed and preserved. One FAIL and one PASS do not prove a
macOS repair or reliable behavior, and neither qualifies the newer stage/joined
source. No capture, full RSS, real-model, physical backend, quality, SOTA or
release clearance follows from these software checkpoints.

### Joined runtime software checkpoint (committed, scoped checks passed)

The owned joined checkout now implements ModelSource::JoinedSalience with the
private owned/borrowed TritModel adapter. Config/inventory/tokenizer/weights and
recorded-load handling reuse the existing prepared-source implementation; no
second model builder, dense B clone or C-only admission shortcut was introduced.
The actual C PackageId/selected semantic ModelId remain the recorded load identity.

Scoped invocation19d70d420f09449993ce5d4ff0032eef was intentionally stopped by
the owner agent during compilation, before any test verdict, to remove an
unnecessary RUSTFLAGS namespace change and reuse the prior checkout configuration.
Its source/control/log and explicit interruption note are preserved; it is not
a test pass or demonstrated source defect. Strict Clippy and rustdoc stay enabled.

Corrected invocationdde56c606f0d4df990a74be6e82eb43f is terminal0: two focused
default-feature cases and three focused tokenizer-feature cases, then the full
NN tokenizer/all-target suite, strict NN all-target Clippy, strict docs, fmt,
diff and unchanged parent/source guards passed. There were351 test executions
including focused repeats,49 explicit ignores across91 target executions.
LogSHA256 is69a116dd954dd233f4d35115ce05662ef9e9bfa8b2db993a340881b7d19adba0.
The complete source/control/log/exit are retained at joined-runtime-wip-20261011.
Toy fixtures execute actual recorded transforms, cold stage opening, Engine
plain dense/additive production and joined admission, then CPU/reference prefill
and cached decode after dropping B and both logs, and after dropping C following
runner construction. They reject ordinary-C unwrapping, absent levels and
config geometry before upload, and release failed payload leases. Actual
tokenization/generation/load-event C identity are exercised with the tokenizer
feature. These are software conformance, not real-model quality or performance.

After terminal scoped checks, only the package README was added to explain this
experimental interface. The original strict NN tokenizer rustdoc command passed
again in41.24s, and fmt/diff checks passed. Ordinary hook-enabled commit
8a59d0f5d7e6ae98e9df3c45cd9ee98d4ea86ed9 is clean. Its full committed source
archive SHA256 is0b1acef238e28faac6cdd2f1e8f6ec4a56cb7a9d54f2805ae70820ef085ca148.
Exact six-package/all-target, original-fold byte equality, strict docs and
canonical prepush checks are live under invocation5e3f9f829b304775b5ca856bfde319a5.
Source/HEAD remain frozen. Public code push/native hosted success remain unclaimed.

Next surface facts are source-inspected, not migration completion: CLI generate
still dispatches GGUF or legacy model.tslb directories, not this joined carrier.
NN calibration extract requires legacy dense masters and panics on backend-owned
Projection::Tensor; it is not an implicit dense-B capture adapter. Before using
the actual shared tape for B-bound capture, provide explicit source/profile
admission and real logits/tap/cache differentials rather than silently reading
back uploaded handles or treating a load-family name as graph support. Untied,
biased, q/k-normalized, hybrid, MoE and MTP coverage must be established for the
actual graph, not inferred from ordinary model loading or this toy fixture.
All capture, CLI/Qwen/Python-HF and both campaign migrations, frontier/GPU/
out-of-core/refinement, physical/quality/reproduction and full ADR0033 release
obligations remain active. No phase or public release is declared complete.

## Implementation amendment — differentiable per-head Q/K normalization

The actual inference block applies optional learned per-head Q/K RMSNorm before
RoPE; the calibration Arch and shared tape attention presently omit that step.
Extend the experimental Arch with one optional query/key norm pair per layer,
extracted from the actual dense-master runner and retained by folding. Export
these unchanged dense norm tensors under the loader-owned names. Existing Arch
literal callers must explicitly supply absent pairs; ordinary unnormalized
attention and legacy fold output bits remain unchanged.

Add a shared traced-attention entrypoint accepting optional tape-owned Q/K norm
values and epsilon. The old traced entrypoint delegates with no normalization.
Both execute the same projection, RoPE, GQA, masking, softmax and concatenation
implementation. Normalize each query/key head over head_dim using the existing
Tape RMSNorm forward/backward; do not copy attention or invent an STE for norms.
Validate norm lengths, finite values and positive finite epsilon before recording
the normalized graph. ProjectionTrace and calibration taps remain the original
linear outputs before normalization and RoPE, so their VJPs are still those of
the actual original projections. The normalized values feed actual attention.

Verify the public calibration forward against the actual HF-loaded host runner
on small Qwen3 fixtures with GQA, explicit head_dim and nonuniform learned norms;
check real post-backward projection taps and finite-difference gradients through
normalization, and compare actual old-fold bytes. This adds standard QK-normalized
graph coverage, not hybrid Qwen3.6/3.8, QKV-bias, untied-head, MoE or MTP coverage,
nor B-bound captured-statistics evidence. Those admissions and real-model/physical
quality, memory, runtime and independent release gates remain mandatory.
Rollback removes this additive tape entrypoint/Arch field and restores old
callers; no model artifact, receipt, wire schema or frozen gate is rewritten.

### Q/K capture candidate checkpoint (verification running)

The separate owned codex/calibration-qk-normalization checkout starts at
8a59d0f5 and implements the optional learned norm pair, unchanged norm export,
and one shared traced attention implementation using existing Tape RMSNorm.
Existing unnormalized Arch fixtures explicitly supply absent pairs. Actual
Qwen3 HF fixtures compare the public calibration graph with the deployed runner
for head_dim2/6 and several sequence lengths, with nonuniform learned weights;
raw projection VJPs, unchanged folded norms, absent-normalization exact values/
gradients, malformed-input pre-mutation rejection and finite-difference gradients
are included. None of those new tests is claimed passed before execution.

An initial narrow compile was intentionally interrupted (tool session77752,
terminal143) before test results to correct the nonexistent fixture reset_kv
call to the actual reset helper and finish the gradient tests. Its console-only
interruption note is retained, not represented as a complete raw run log.
Candidate source tar SHA256 is
aef33d2d46d73f49e44d601a6ba6dc9f9c992ffa5496bd73ba7b81e2e4422417,
saved with control and source hashes in qk-capture-wip-20261011. Detached scoped
invocationf6bad21a7e5d4708abbb8a961f8024ce is live, with source/HEAD frozen.
It runs attention and actual runner/capture cases, the original78912-byte fold
comparison, full train/NN tokenizer suites, strict lint/docs/fmt and source guards.
No new code commit, public publication or empirical clearance is claimed yet.

The separate exact joined-runtime invocation5e3f9f829b304775b5ca856bfde319a5
has observed1283 passing test executions and74 explicit ignores across151
targets, actual original-fold comparison and strict docs, then entered canonical
prepush workspace checks. It remains live; these observations do not substitute
for a terminal exact verdict, normal publication or native hosted CI.

### Q/K software checkpoint (committed, scoped checks passed)

Scoped invocationf6bad21a7e5d4708abbb8a961f8024ce is now terminal0, with
MainPID0 and closing source/parent guards passed. Six attention tests, actual
Qwen3 runner/capture differential, projection taps and checked/production fold
tests passed, followed by full train/NN tokenizer all-target suites, strict
all-target Clippy, strict docs, fmt and diff checks. There were658 passing test
executions including focused repeats,50 explicit ignores across140 target
executions. The actual78912-byte fold output is unchanged. Complete source,
control, terminal log/exit and bytes are saved in qk-capture-wip-20261011;
terminal log SHA256 is
cf23074e569f4c88dc31eaccc63041477fab6c8238c8e93165512d1c572d4f05.

Ordinary staged-tree hooks passed and clean commit
dfce6bbaaf28459871c223e846170afffad7a774 records eight changed files over8a59d0f5.
The full committed source archive SHA256 is
cbcf1dfc56a631e45d96175b7f04e7c7fbd050f2dd402c0367f3f40fd91c582e.
These fixtures establish software graph conformance, not real-Qwen quality,
physical performance, complete source/profile capture or empirical qualification.

The joined-runtime exact invocation5e3f9f829b304775b5ca856bfde319a5 has passed
strict default and all-feature workspace Clippy and is running Windows GNU
checks. Guarded ordinary publication invocation8ed016ce805941f8a0999c02b5641706
waits for its exact terminal success, clean8a59d0f5 and the unchanged expected
public parent. It retains normal hooks and rejects failure or foreign advancement.
No publication success is claimed yet.

New exact-Q/K invocation4f85c4350a53428bbd17bb58ae1fad6c waits for that publication
to finish successfully before fast-forwarding only the clean owned joined
checkout todfce6bba. It then runs seven-package/all-target checks, actual fold-byte
equality, strict docs and canonical prepush using that checkout's existing cache.
This avoids duplicating the cold all-feature/Windows build in another checkout.
All source transitions are guarded and normal push/native hosted checks remain
unclaimed fordfce6bba. B-bound graph capture/replay, surface and both campaign
migrations, all frontier/out-of-core/hybrid/MTP/physical/quality/reproduction
work and the complete unchanged ADR0033 public-release scope remain required.

### Exact joined-runtime completion and controller recovery

Exact invocation5e3f9f829b304775b5ca856bfde319a5 completed0 on unchanged clean
8a59d0f5:1283 passing test executions,74 explicit ignores across151 targets,
actual78912-byte old-fold equality, strict docs, canonical formatting/projection/
foundation/default/all-feature/Windows GNU checks and actionlint passed.
ShellCheck remains unavailable and explicitly WARN, not PASS. Complete terminal
control/log/exit/bytes are archived in joined-runtime-8a59d0f5-exact-20261011;
log SHA256 isb90bbacbf63e04b7870f1c5e21fc317f4968fb2d83792ae4e12f096bea603964.

The dependent publication controller8ed016ce and queued QK controller4f85c435
both failed1 without publishing or changing source: the successful transient
exact unit was garbage collected and no longer exposed its InvocationID. The
correctly configured real user-bus minimal comparison reproduced the empty-ID
rejection; an earlier probe without bus variables was discarded as a different
failure. Both original failed controls/logs/exits remain preserved.

The corrected publication control admits this closed execution using its exact
log digest, archived control/log/exit equality, closing source/PASS guards,
actual oracle bytes and unchanged clean tree; missing unit status alone never
means success. Its real check-only regression passed. Ordinary hook-enabled
publication retry invocation0d7520a4507a4876a2652ec87e355834 is running;
no successful verifier was restarted, no hook bypass or empirical clearance
introduced. Remote success/native hosted checks remain unclaimed. QK exact
verification must be resumed after actual publication succeeds, using the
existing joined-checkout cache and preserving both failed controller records.

### Publication completed; exact Q/K commit running

Publication retry0d7520a4507a4876a2652ec87e355834 completed0 with ordinary
hooks, including default and GPU-feature check-only lint. Actual public
feat/release-input-admission now equals8a59d0f5d7e6ae98e9df3c45cd9ee98d4ea86ed9.
Its final log SHA256 is
2d29e20eae06c69b4edcd5ea10ba18ef19e193afaa6ab1f9ee7b728fe34eb71d,
archived with exit/control in joined-runtime-8a59d0f5-exact-20261011.
These check-only hook legs are not physical GPU qualification.

Hosted docs38139123660 passed on actual8a59d0f5. CI38139123580,
wheels38139123596, CodeQL38139123602 and capstone38139123605 were observed
in progress; no terminal native/package/security/smoke clearance is claimed.

Only after publication's terminal0, remote equality and clean source were
verified, the owned joined checkout fast-forwarded to the immutable committed
QK candidatedfce6bba. New exact invocationeb2f4d9372444d62934740fbecfd49b5
runs seven-package/all-target checks, actual production-fold byte equality,
strict docs and canonical prepush on that clean tree with its warm cache.
The previous dependent controller failed before tests and remains failed;
this is the first actual exact verification ofdfce6bba, not a restarted
successful verifier. No QK public publication, B-bound graph capture, campaign
migration, real-model quality, physical performance or full release admission
follows from these source/publication checkpoints.

### Hosted joined runtime passed; exact Q/K failure retained

Actual8a59d0f5 hosted CI38139123580 is now completed success, including native
Linux/Windows/macOS, package/API/compatibility checks. Docs38139123660,
wheels38139123596, CodeQL38139123602 and CPU capstone38139123605 also completed
success. Physical CUDA/wgpu/Metal/ROCm conformance, fuzz, performance-regression
and real-model serving legs were skipped, not independently cleared. These
software checks do not qualify real Qwen quality, physical bytes/performance,
independent reproduction or public activation.

Exact QK invocationeb2f4d9372444d62934740fbecfd49b5 is terminal101 on clean
dfce6bba, MainPID0. The CLI integration target failed three existing per-command
60-second deadlines (2 passed/3 failed in167.39 seconds); subsequent exact docs,
fold comparison and canonical checks did not run. Complete original log/exit
remain in qk-capture-wip-20261011. Log SHA256:
38320cd8c076033184315ca61f459f4fa6034771213940a12fe736970b189e83.
This exact run remains failed and dfce6bba remains unpublished.

The unchanged compiled calibrated-conversion test, executed alone in tool
session81037 with identical Rayon count and existing command deadlines, passed
in160.96 seconds. Actual child samples showed ext4 journal waits, essentially
zero CPU time and only12288 written bytes; host I/O full pressure was roughly
49-53 percent over the10/60-second windows. Those are observed publication-side
waits, not proof of every timeout's cause. Shared journal contention, avoidable
sync cost and a conversion regression remain ranked hypotheses. No deadline,
fsync, no-clobber assertion, empirical gate or foreign process was changed.
The focused pass does not substitute for a successful complete exact run.

### Shared admission prerequisite for actual B capture

The owned codex/shared-calibration-admission candidate overdfce6bba moves exact
name/count/rank/geometry coverage into the existing StandardModelPlan. Actual
HF and typed-package runtime adapters provide borrowed native/stored/additive
geometry; both retain complete coverage and unsupported-storage rejection before
backend allocation. This is a private refactor, not a new source/wire contract,
copied builder or public calibration interface. Cross-source fixtures exercise
Llama/Qwen2/Qwen3, tied/untied heads and missing/extra/matrix/vector mismatches
through actual sources, checking zero uploads/events/payload-budget consumption.

Scoped invocationa73dbd14122440fdabde26abe24285ca is running with candidate
source/HEAD frozen. The new cross-source test has passed; full NN tokenizer/
all-target tests, actual old-fold comparison, strict lint/docs/fmt and closing
guards are not claimed terminal before execution completes. Candidate source,
hashes and control are saved in shared-admission-wip-20261011.

Next actual implementation must load the already admitted mandatory B stage,
retain its actual OriginalSourceId, reuse this inventory and graph assembler,
and consume/move dense masters into an immutable capture model without a second
full-model clone. Bind actual forward/backward/tokens/objective execution and
cache collection/replay through existing machinery; declared recipe bytes alone
remain declarations. Config/decoded-master limits must be explicit without
pretending they budget source/spool/tape/cache/full RSS. Legacy SwiGLU graph
limitations must fail closed until actual biased/untied/hybrid/MoE/MTP execution
and taps are implemented; this is not permission to omit those release goals.
Then migrate actual convert, quantize, Qwen and Python/HF in P3 order and verify
both historical campaigns before retiring legacy producers. All unchanged
ADR0033 empirical/physical/serving/browser/packaging/model-zoo/human gates remain.

### Implementation amendment — immutable staged calibration model

Add an experimental NN `calibrate::StagedCalibrationModel`, constructed only
from an already admitted `StagedSalienceSource` and explicit config-byte,
decoded-dense-byte and per-window-token limits. The original mandatory stage/log
admission remains quantize-owned. Preserve its checked complete B OriginalSourceId;
physical stage PackageId is not a substitute. Reuse the existing HF config/name/
optional-feature parsers, StandardModelPlan inventory admission and actual graph
assembler. Decode exact F16/Bf16/F32 stage payloads with the existing checked
format decoder. Do not reinterpret B as an ordinary imported ModelManifest,
replace required lineage by optional assets, or copy a model builder/identity.

Validate architecture/config agreement, complete consumed inventory, optional
features and aggregate widened dense bytes before payload allocation. Bounds
apply to config input bytes and retained dense values; they do not charge parsed
JSON, source/package/spool, metadata, tape, activations, gradients, cache, KV,
driver memory or full RSS. Arithmetic overflow and unavailable graph features
are explicit errors. Window tokens must be nonempty, in vocabulary and within
the caller's declared cap before adding any tape values.

Assemble one owned dense ModelWeights and consume its embedding, projections and
norms into immutable calibration masters, rather than retaining a second full
dense master. Use one crate-private consuming token-table extraction, rejecting
backend-owned/packed storage instead of silently reading it back. Forward uses
the existing traced differentiable graph and tape leaf ownership; copying masters
into the caller's tape is explicit transient memory, not zero-copy/out-of-core
or full-memory admission. No mutation interface can change masters while keeping
the model's B source identity. The caller owns objective/backward and observations.

The initial adapter admits the actual graph currently implemented by shared
calibration: tied-head, full-RoPE GQA/SwiGLU with optional learned Q/K norms.
Bias, untied-head, sub-norm/Relu2, hybrid DeltaNet, MoE and MTP graphs must reject
until their actual numerical graph and projection taps are implemented. They
remain release requirements, not an amended narrower v1.1 target. Source dtype
identity remains the exact stored B bytes while execution declares widened f32;
do not invent a new raw source identity for that execution representation.

Verify against a separately executed actual dense-B runtime loaded through the
existing joined source, using F32/F16/Bf16 fixtures, nonuniform Q/K norms, GQA,
head dimensions and sequence lengths. Check actual post-backward projection VJPs,
outliving dropped B bytes/logs, source-B identity, budget/token failures before
tape mutation, and unsupported/extra/missing/wrong-geometry rejection. These are
software conformance cases, not real-Qwen or independent quality qualification.
The adapter alone does not produce a captured-statistics receipt: integrate
actual token/objective/backward/cache execution and existing cache replay next,
with A-cache/B-fit swaps rejected. No declared recipe/hash may promote itself to
captured graph truth. Rollback removes the additive adapter, preserving immutable
artifacts and old interfaces; no wire record or frozen numerical gate changes.

### Exact QK passed and immutable B adapter executing

Serial exact invocation50d031619d724e868b33781e99cbbcf8 completed0 on clean
dfce6bba:1583 passing test executions,74 explicit ignores across197 targets,
unchanged78912-byte old-fold output, strict docs and canonical source/projection/
default/all-feature/Windows GNU checks. ShellCheck remains explicitly WARN
(unavailable), not PASS; hosted CI is authoritative. Complete actual/archived
log equality was checked; log SHA256 is
928462a8668a71a3c7d71728392412be562f88f53dcd930dee1b0340d2e92a7a.
The original exact2 parallel deadline failure remains failed. Serial scheduling
with identical source/scope/deadlines passed; publication-side journal waits were
observed, but this is not a diagnosed/repaired universal fsync or native flake.
Normal public-branch publication invocation9bfc64e7cc9c4c298cddd68a9d386385
is running with remote-parent/clean-source guards and no hook bypass; no remote
success or native dfce6bba CI result is claimed yet.

The shared-admission change01b47e583ee8a51b4f430b84f3b0c7678d455e48 completed
normal feature-branch publication7912928a41024496bfbc726396d49f40 with
default/GPU-feature check-only lint and remote readback. It is published on
codex/shared-calibration-admission, not a release activation. Complete archived
publication log SHA256 is
cbce2c61750af2a86905980ef0f648f98c962a89c905336bf7be1ca8567b182c.
After terminal proof/archive comparisons, only its completed owned run scratch
was removed; old August caches and both historical campaigns remain untouched.

The owned codex/staged-calibration-b branch now implements the immutable actual
B adapter under the amendment above. It reuses graph admission/assembly and the
format decoder, moves owned dense allocations and exposes actual shared tape
projection taps with B identity. The first compile failed101 before tests on
a missing test import; its pre-fix source/console-only note are retained. The
corrected seven-file source tar SHA256 is
52e8bf0804e6728fc2c7ee792ccba2bfb432deeb37617eab8823f4321396ac06.
Scoped invocation8bb18f9c661540ec942b0f19980d8b0d is live and source/HEAD
remain frozen. All three focused B/runtime/VJP/limits/graph-rejection tests passed;
full NN, fold equality, strict lint/docs/fmt/closing guards remain in progress.
No B adapter code commit, captured-cache receipt, campaign migration, real-model
quality/physical performance/SOTA or full release gate is claimed completed.

### Immutable B adapter scoped checks passed and committed

Scoped invocation8bb18f9c661540ec942b0f19980d8b0d completed0:354 passing test
executions including focused repeats,49 explicit ignores across90 targets,
actual old-fold byte equality, strict NN lint/docs/fmt and closing source guards.
Complete terminal log SHA256 is
ceb990a5041920f25e11cd900b1eeafe089a83a41dcaa2bef0c205996075a63a;
actual/archived log equality and source tar/hash comparisons were verified.
Ordinary hooks passed and clean commit1d0162ea621ea575d3bffd3c5a2e9241d1354027
records the seven-file adapter/tests. Committed full-source archive SHA256 is
45a05d4d270a5806b5cd805712eeadfbffc681d07851d0293330db99dfae1be4.
This is scoped software graph conformance, not captured-cache evidence or quality.

QK publication9bfc64e7cc9c4c298cddd68a9d386385 completed0 with normal hooks,
closing source guards and actual remote feat/release-input-admission=dfce6bba.
Publication log SHA256 is
6bad3930304b411f524ab5bd5a6dbc81b2a94537b791868974d6c9f931b8695b.
Hosted docs38142624325 and CPU capstone38142624295 passed; CI38142624275,
wheels38142624291 and CodeQL38142624274 were observed in progress. No native
QK verdict or physical/quality qualification follows from pending hosted jobs.

Only after actual QK publication success/clean source, the separate warm-cache
owned verifier checkout fast-forwarded to1d0162ea. Exact invocation
0b01198b07da4525b7d32f51c620d163 is running seven-package/all-target tests,
old-fold equality, strict docs and canonical checks with the same serial test
scheduling. Source/HEAD are frozen. Ordinary 1d0162ea publication, actual cache/
token/objective capture/replay, both campaign migrations and the unchanged full
ADR0033 release scope remain uncompleted; no empirical self-approval is added.

### Implementation amendment — executed B next-token cache capture

Add an experimental in-process `StagedCalibrationModel::capture_next_token`
interface using the already admitted actual B stage, ordered token-ID windows
and explicit per-cache/aggregate retained-payload caps. Reject a stage with a
different complete B source identity before capture. Obtain each tensor's exact
stored interpretation and the exact tokenizer.json bytes from that stage; no
caller may supply model, tensor, tokenizer or objective identities. Reuse the
shared weight-name mapping, traced forward, Tape backward, CalibrationCacheBuilder
and collector rather than adding a second graph, loss, reducer or cache format.

For each complete window, execute the first N-1 tokens as model input, with the
remaining N-1 tokens as targets. Execute the existing sparse top-k cross-entropy
with k=1, unit target probability and the existing per-window mean normalization.
Capture actual original-projection inputs and post-backward output gradients for
all seven per-layer matrix consumers and the tied head. The embedding gather is
not a dense matrix consumer and must not be mislabeled: its separate indexed
estimator and tied-consumer combination remain required migration work.

The fixed objective bytes are ASCII
`tritium.capture.next-token-window-mean-k1-f32.v1` followed by little-endian u64
window count and, in supplied order, u64 target count plus each target's u32
little-endian token ID. Thus changing even a window's final target changes the
objective/cache identity. These bytes describe the operation this controller
actually executes; they are not an independent replay/quality receipt. Input
token IDs/window boundaries remain bound by the existing cache transport. The
caller supplies pretokenized IDs; obtaining actual tokenizer bytes is not proof
that text tokenization executed. A future text adapter/registered execution
receipt must establish that separately, without retroactive promotion.

Reject empty/one-token/out-of-vocabulary/oversized windows, sample/window and
overflowing logical budgets before graph execution. Each cache retains the exact
same tokenizer and fixed objective bytes; account for that duplication in an
aggregate cap, along with actual tokens, default unit weights/true masks, dense
input values and dense output gradients. This cap excludes metadata, masters,
tape/activation/gradient scratch, package/spool and complete RSS. No full-memory,
out-of-core, objective-quality or independent release claim follows. Any failure
returns no cache set; immutable B masters and source remain unchanged.

Verify real B F32/F16/Bf16 capture against separately executed shared forward,
one-hot cross-entropy/backward and the existing collector, including Q/K norms,
head and raw tensor precision. Check exact budget boundaries, deterministic replay,
window/target changes, A/B and foreign-stage swaps, and normal cache transport
round-trip/tamper rejection. Register/replay capture evidence, implement gather/
tied-consumer and biased/untied/hybrid/MoE/MTP paths, migrate both historical
campaigns and clear the unchanged full ADR0033 gates afterward. This amendment
does not clear those obligations or alter a frozen numerical gate.

### Actual B next-token capture candidate executing

Owned codex/staged-cache-capture over1d0162ea implements the fixed controller
above, reusing actual B graph/taps, existing sparse CE/backward and immutable
cache construction/replay. Four changed/new files are frozen for scoped checks;
candidate tar SHA256 is
6126c6c5e9bcf49d70ad470c158e0c5c3a8b4ea5088e9b328bfcbd93367e67e3.
Scoped invocation4fd0d0c143854abd943253e3fd5c07cb is confirmed running,
not terminal or passing. Exact parent1d invocation0b01198b07da4525b7d32f51c620d163
is also live in the separate frozen verifier checkout. Guarded ordinary
publication invocationd784c5b14a484e43933d32093f250ffd waits for exact exit0,
actual archived-log/fold equality and clean unchanged1d before normal hooks;
it is not yet a successful push. Both scratch/control/source archives are
retained until terminal custody. No old caches/campaign artifacts were deleted.

All hosted dfce6bba workflows are now terminal SUCCESS: CI38142624275,
wheels38142624291, docs38142624325, CodeQL38142624274 and CPUcapstone38142624295.
Actual CI jobs include Linux/Windows/macOS, API/package/MSRV/workflow lint and
interop. Physical CUDA/wgpu/Metal/ROCm, fuzz, real-model serving and performance
were SKIPPED, not cleared. This is QK software evidence, not1d/native-capture,
real-model quality, physical bytes/performance/SOTA or public release activation.

Next: terminal scoped capture checks, ordinary source commit, exact checks and
publication; registered capture/replay, actual text and gather/tied-consumer
admissions, calibrated B->C and both campaign/surface migrations. Every unchanged
full ADR0033 hardware/browser/quality/reproduction/serving/packaging/security/zoo/
community and explicit human activation obligation remains required.

### Exact parent failure preserved; new capture focused cases passed

Parent1d exact invocation0b01198b07da4525b7d32f51c620d163 completed101:
CLI library67pass/1ignore, conversion integration4pass/1fail in201.55seconds.
Actual plain conversion failed its existing60-second child deadline; subsequent
packages/fold/docs/canonical gates were not reached. Complete archived log
SHA256 is f9ecca50e6f31344892a99c1bb1b8f5def2953a7da9d3b8e9ae19a2f2aaf904e.
Publisherd784c5b14a484e43933d32093f250ffd completed1 before git push because
exact.exit=101. Neither parent1d nor the new capture source is publicly published.

Focused unchanged binary probe7dbe7c515d5e484faccf1fca6aae903f reproduced the
same timeout,0pass/1fail in86seconds. Its actual child3470600 was observed
D/jbd2_log_wait_commit at22/25/28/50seconds with negligible CPU and12288
written bytes. Host full I/O pressure was about52-66percent. This probe directly
shows a journal wait, not expensive fitting, without claiming a universal root
cause or repair. No deadline/durability/no-clobber assertion/source or foreign job
changed. Original full/focused failed verdicts/logs remain archived.

The new capture candidate's five actual focused graph/runtime/VJP/cache/dense-CE/
replay/tamper/limits/foreign-stage cases passed in13.20seconds. Full NN/fold/strict
lint/docs/source guards remain live under4fd0d0c143854abd943253e3fd5c07cb;
source/HEAD are frozen, not yet committed or fully verified. The full goal remains
active; this failure does not authorize self-clearance, scope reduction or release.

### Implementation amendment — actual staged text capture adapter

Under NN's existing tokenizer feature, add `capture_next_token_text` to the
immutable B model. It takes ordered raw text windows, the existing capture limits
and explicit positive aggregate UTF-8-input/tokenizer-config-byte limits. Verify
actual B source equality first, then load bounded tokenizer.json and
tokenizer_config.json from that same admitted stage. Reuse HfJsonTokenizer's
actual parsing, complete vocabulary admission and encode implementation; extend
its existing vocabulary validator to crate-private visibility, not a second
tokenizer/parser or external mutable path. Tokenizer.json bytes stay bounded by
the existing per-cache payload cap. Temporary owned asset copies and parser/
tokenizer/tape state are not full-RSS admitted by these input-byte limits.

Encoding follows the existing shared runtime contract: raw text, no automatic
BOS/EOS or chat-template insertion, and one complete model-context
window per supplied string. Each encoded window must contain at least two token
IDs and fit the current model/caller input-window and cache bounds; delegate the
actual objective/backward/cache work to capture_next_token. Missing/malformed
assets, configured tokenizer truncation/padding, unused out-of-range vocabulary
IDs, foreign B, zero/overflowing/exceeded
byte caps and invalid encoded windows reject without fallback. No caller-provided
tokenizer, tokens, objective identity or implicit recipe may override execution.
Capture checks the shared tokenizer's actual truncation/padding configuration;
it neither silently disables that source policy nor changes ordinary runtime
encoding behavior. This explicit fixed capture profile requires unmodified,
unpadded windows, so rejection happens before encoding/graph execution.

This adapter actually executes tokenization in-process. Its returned cache
binding still uses the fixed token/objective profile above, so equal token IDs
produce equal caches. It does NOT certify raw text identity or independent
tokenization/graph replay: registered capture must separately bind text bytes,
tokenizer/config identity and encode policy before assigning that provenance.
No cache transport/schema/numerical gate changes or retrospective promotions.

Verify actual text capture against separately executed shared tokenizer plus
token-ID capture, all asset/vocabulary/window/input-cap rejection cases, and
captured B caches consumed by the existing calibrated-salience engine. Load and
execute the mandatory joined C with existing runtime/CPU/reference adapters;
reject A/B cache/source and foreign-root swaps without successful publication.
These are toy software integration cases, not Qwen quality/performance or public
activation. Registered replay, gather/tied-estimator, hybrid/MTP, actual surfaces,
both campaigns and every unchanged full ADR0033 obligation remain required.

### Actual B capture committed; staged text/joined-C candidate running

Scoped capture invocation4fd0d0c143854abd943253e3fd5c07cb completed0/MainPID0:
358 passing executions,49 explicit ignores across90 targets, actual78912-byte
fold equality, strict NN lint/docs/fmt and closing source/HEAD guards. Complete
actual/archived log and candidate tar/hash equality were checked. Passing log
SHA256 is dae48a32255c5799ad1f906b78e4176786bf65b6f01d9a9960d20f289d150be0.
Normal hooks committed clean a40f2ebb7cd4c04852e91cf7359adb771087bef7;
committed full-source tar SHA256 is
1869da1d89fb52e40405d404bb968d640d5ac78ea75dec813046ad8504e61fa4.

Exact invocation19dd1e5313f647af86ab2ca900389f0e is live on clean a40f2ebb
in the separate owned verifier checkout. All five unchanged actual CLI conversion
tests passed in3.47seconds in this run. Parent1d's full and focused failures
remain failed/preserved; no source deadline, fsync or no-clobber assertion changed.
Complete tests/docs/canonical terminal outcome is not yet claimed. Normal public-
branch publisher4553e0f32feb4b9ab36d684a627af30a waits for actual exact exit0,
archived-log/fold/clean-head/remote-parent guards before git push with normal hooks.
No successful a40f2ebb publication or native hosted result is claimed yet.

Owned codex/staged-text-calibration over a40f2ebb implements the text adapter
above and real B-cache -> calibrated engine -> mandatory joined C -> shared
runtime integration fixtures. It uses actual runtime tokenizer/config/vocabulary
admission and rejects configured truncation/padding without altering ordinary
runtime behavior. Tied embedding/head are explicitly kept dense pending complete
gather/tied-consumer admission. Actual F32 A-cache swaps use an executed alpha0
stage with the same observed complete raw A identity, not a relabeled cache.
Seven changed/new files are frozen under scoped invocation
c0e66275ed16499babfaf69394b6e0ef. Candidate tar SHA256 is
a210442b24f6263acf2da59cc637bde8396eacec1ead0f2fe76a5002444d26c3.
All eight focused cases passed in84.23seconds; broader checks were running at
this checkpoint, with no full/terminal pass or source publication claimed.
Complete controls/source snapshots are durable
under b-cache-wip-20261011 and b-text-wip-20261011; active dependencies are retained.

Registered capture/replay and raw-text identity, complete gather/biased/untied/
hybrid/MoE/MTP graphs, actual CLI/quantize/Qwen/Python/HF and both campaign migrations
remain next. Full SOTA/refinement/GPU/out-of-core/full RSS/profiles/format/shards,
native/resident/hardware/browser/training/serving/security, official language+MTP
quality/runtime/bytes/independent reproduction, release packages/ONNX/Colab/zoo/
docs/community/signing and explicit human public activation remain unchanged.

### B capture exact/publication passed; text slice committed and exact-running

Exact a40f2ebb invocation19dd1e5313f647af86ab2ca900389f0e completed0/MainPID0:
1589 passing executions,74 explicit ignores across197 targets, unchanged actual
old-fold bytes, strict seven-package docs and canonical fmt/projection/bare-metal/
default/all-feature/Windows GNU checks. Complete archived log SHA256 is
d584f3fd6155349ab9b1db99d26c3c67a66ccecf9773f0e5db4bfa96e8e68843.
Its narrow control PATH omitted installed actionlint and explicitly SKIPPED
workflow lint. Supplementary clean exact-a40 workflow syntax execution with the
actual /home/brianklam/go/bin/actionlint v1.7.7 completed0; log SHA256 is
751b8a211070d39afcdfd715c4ba744c9a209ca7a1160898b503b002dace9899.
ShellCheck remains unavailable/WARN, not PASS; shell-run-block checks remain
native hosted CI obligations. No source or frozen gate was relaxed.

Normal hook-enabled publication4553e0f32feb4b9ab36d684a627af30a completed0
with actual remote feat/release-input-admission=a40f2ebb and clean unchanged
source guards. Complete actual/archived publication log equality was checked;
SHA256 is 26ce8ff7335c39963653213fac31c90cf051f8322d297bc1a796d84e131a3356.
Hosted docs38145574722 and CPUcapstone38145574742 passed; CI38145574684,
wheels38145574680 and CodeQL38145574702 were observed in progress. Publication
is source availability, not native/physical/quality/release activation clearance.

Text/joined-C scoped invocationc0e66275ed16499babfaf69394b6e0ef completed0:
364 passing executions,49 explicit ignores across90 targets, actual old-fold
equality, strict NN lint/docs/fmt and default all-target compile checks. Actual
archive/source/hash/tar comparisons preceded normal-hook clean commit
852ea7d389b46d281682f63bab382251a4922818. Complete scoped log SHA256 is
6434bb49a59826331abf0e6b2a08cc7736c9e9562d7a06db1872cb77b8b812f9;
committed full-source tar SHA256 is
913ee523b857814ed7b6d7b53934b9b07e6133d2eaed02995a20998f4f6877de.
After actual a40 terminal publication/clean source, the separate verifier safely
fast-forwarded to852ea7d3. Exact invocation3ef36b1753a34601bf2386ae3ec8d9f5
and guarded ordinary publisher787dc94a7e864709ad32a9c484a1be6a are live with
source/HEAD frozen. New controls include the installed actionlint path; absent
ShellCheck must remain explicitly warned. No exact852/publication/native verdict
is claimed before terminal execution. Both active scratch dependencies are kept.

Next remains registered capture/replay and raw-text identity, original-A salience
capture rather than declared moments, complete gather/biased/untied/hybrid/MoE/MTP
graphs, model-aware CLI/quantize/Qwen/Python/HF and both campaign migrations.
Full SOTA/refinement/GPU/out-of-core/full RSS/profiles/format/shards, native/
resident/hardware/browser/training/serving/security, official language+MTP
quality/runtime/bytes/independent reproduction and complete release packages/
ONNX/Colab/zoo/docs/community/signing/human activation remain required.

## Implementation amendment — recorded B capture and actual replay

Add distinct Rust-owned CalibrationCaptureStarted/Completed observations and
`tritium.calibration.capture_started/completed` v1 registrations. The existing
recorder, canonical envelope, hash chain and run-root machinery are unchanged.
One standalone root span records the actual controller-owned request and its
complete output; a start without completion produces no complete view. Unknown
versions/fields, orphan or duplicate completions, changed request ancestry,
missing/extra/reordered consumers and inconsistent samples/context reject.

The request binds actual B PackageId, complete stored-byte source identity and
mandatory transform reference; exact tokenizer.json identity (and config identity
for text); the ordered raw token windows or exact raw UTF-8 text windows; the
fixed next-token window-mean k1/f32 objective/graph execution profile; actual ordered
matrix interpretations; and explicit model/input/cache logical limits. The
controller derives these bindings from the admitted B and its immutable masters,
never accepts caller-provided provenance hashes. Text uses the same fixed runtime
encode policy already admitted above, with no BOS/EOS/chat template, truncation,
padding or fallback. Exact encoded windows including final labels and the complete
ordered immutable cache bindings belong in the completion. Raw text is recorded
verbatim in the private evidence log; do not publish private calibration data.

The shared typed view checks structural lifecycle/profile/context agreement; it
does not certify numerical execution. Actual replay takes the complete verified
standalone log, actual admitted B stage and separate receiving limits. Before
building a graph, check the actual stage/source/transform/tokenizer assets and
reject recorded limits exceeding receiver admission. Rebuild immutable masters
from actual B, rerun the shared tokenizer where applicable, then the existing
forward/objective/backward/cache controller, and compare every complete binding
and encoded window. Rehashing a forged completion cannot turn changed gradients,
labels, consumers, raw text or source into replay success. Equal-token text may
produce equal cache identities, but its recorded raw text remains distinct and
is actually retokenized. No cache wire/profile or old event domain changes.

The actual CLI evidence verify/view entrypoints must invoke this known typed view;
generic integrity success must not silently accept malformed recognized payloads.
Those commands remain structural only, not actual source/graph replay. Replay
equality establishes deterministic software reproduction on the supplied stage,
not independent real-model quality, physical performance, SOTA or release clearance.
Caps cover logical retained inputs/masters/cache payloads, not complete process
RSS, tape copies, gradients, parser state, source package, log metadata or spool.

Test real token and text record/seal/fold/cold-replay paths, F32/F16/Bf16 storage,
registered CLI decoding, missing registrations and incomplete lifecycle, receiving
caps, valid-chain tampering and foreign-stage rejection. Original-A salience,
gather/tied/hybrid/MTP capture, model-aware surfaces, both campaign migrations and
the full unchanged ADR0033 scope remain required. Rollback removes only this
additive observation/controller path and preserves existing caches/artifacts.

### Text capture exact/publication passed; recorded replay candidate running

Exact852ea7d3 invocation3ef36b1753a34601bf2386ae3ec8d9f5 completed0:
1592 passing executions,74 explicit ignores across197 targets, actual unchanged
old-fold bytes, strict docs and canonical source/projection/default/all-feature/
Windows GNU/actionlint checks. ShellCheck remains explicitly WARN/unavailable,
not PASS. Actual/archived exact log equality and old-fold equality were checked;
log SHA256 is 2cd619a71c28122061150bcdc0572a3eafe713a7d4e1c09d3fb0893b5874982f.
Normal-hook publication787dc94a7e864709ad32a9c484a1be6a completed0 with actual
remote feat/release-input-admission=852ea7d389b46d281682f63bab382251a4922818,
unchanged clean closing source and archived publication log equality. Publication
log SHA256 is 5af8b2a76ed5ca53adc4cb2d6ed0f1306683c74169461f0496cf6013ba86937d.
Hosted docs38147017358 and CPUcapstone38147017351 passed; CI38147017375,
wheels38147017349 and CodeQL38147017361 were observed in progress.
All preceding a40 hosted software workflows passed. No physical/quality/SOTA/
release acceptance gate follows from these software results.

Owned codex/recorded-staged-capture over852ea7d3 implements typed observations,
registered structural view, actual CLI recognition, token/text recording and
cold B-stage graph/tokenizer/backward/cache replay. It reuses existing capture,
encoding and cache identity/transport paths. The actual fixed objective encoder
is shared without changing its bytes. Initial source snapshot SHA256 is
b5c91ff57519bdd28907f0516aa67de7477ae3cbf3d0c825fc052575dbd92d33.
Focused invocation8e5da512bed64edb9d048c3c55c6676a is confirmed running with
source/HEAD frozen; no pass, commit, publication or empirical clearance is claimed.
Complete source/control/log custody is under recorded-capture-wip-20261011.
Actual-A capture, gather/tied/hybrid/MTP, surface/campaign migration, memory/GPU
scaling and all unchanged full ADR0033 obligations remain required.

### Recorded capture focused checks passed; broader regression live

Focused8e5da512bed64edb9d048c3c55c6676a completed0/MainPID0:11 actual
staged graph/capture/B-to-C/cold-replay cases passed in6.68seconds. Valid-chain
fabricated cache and changed raw-text claims reject on actual replay; F32/F16/
Bf16 stored-source cases preserve actual cache transport bytes. Complete focused
log SHA256 is c3abd5211f7025fe7858019638e82846a0873c730c87618f8fb0119bb9149de0.
The actual Rust projection generator completed0 and six projections are retained.
Complete candidate source snapshot SHA256 is
4f508251065cfdae486935870a53f7eae048251095f46aec8a0adf0d899ed2fe.
Broader scoped invocation601bd3e4568b47faada79b1d8ec778d9 is confirmed active
with MainPID446509, running five-package all-target tests, actual CLI verify/view,
old-fold equality, strict lint/docs, default NN/no_std+alloc checks, fmt/drift and
closing guards. Source/HEAD remain frozen. No broad pass, code commit, exact
gate, public candidate/native verdict or empirical clearance is claimed yet.

Only completed owned B-text scratch was removed after durable source/control/
log/exit/fold comparisons and accessible active-reference checks. Actual live
recorded-capture scratch remains; both campaigns and old August caches were
not deletion targets. Hosted852 wheels38147017349 also passed; CI38147017375
and CodeQL38147017361 remain in progress at this checkpoint. Physical backend,
fuzz, real-model serving and performance jobs are skipped, not qualified.
All unchanged remaining v1.1 obligations above remain required.

## Implementation amendment — mandatory captured conversion admission

The existing `tritium.salience-conversion.v1` carrier admits actual A->B->C
structural lineage but does not require recorded B graph capture. Preserve its
exact bytes and explicit semantics; do not retroactively promote old artifacts.
Add a distinct mandatory `tritium.captured-salience-conversion.v1` carrier with
Rust-owned CapturedSalienceConversionManifest containing the existing complete
SalienceConversionManifest as lineage and one mandatory capture EvidenceReference.
The capture reference must come from exactly one complete standalone registered
capture log. Unknown versions/fields, missing log, wrong root or ordinary C-only
loading fail closed. Never put this provenance into an optional named asset.

The actual producer requires admitted B, the complete capture log, the actual
CalibratedQuantPlan/cache provider and existing sink/recorder/byte limits. Before
fitting, bind capture PackageId/source/transform/tokenizer assets and each actual
ordered captured matrix interpretation to B. Each CalibratedFit action must match
the corresponding complete capture binding exactly. KeepDense remains explicit;
plain uncalibrated Fit actions reject in this captured profile rather than being
silently recast as calibrated. A captured head may be explicitly kept dense while
gather/tied-consumer estimation is incomplete; unused captured consumers do not
become claims of fitted or gather-calibrated weights.

Extend the existing private SalienceProductionContext and Engine entrypoint to
select the mandatory carrier before the single package write. Reuse preparation,
actual cache reconstruction, fitting, lifecycle/fit logs, semantic output binding,
payload inventory, writer and no-clobber publication. The producer must check the
captured join before publishing, not publish legacy C then decode/repack it.
Do not add another fitter or publication protocol, retain dense B twice, introduce
NN dependencies into quantize, or use a fake Identity metric/receipt.

Opening captured C requires actual B plus its transform log, the exact standalone
capture log and actual complete calibrated conversion log. Require exact joined
stage/source/root agreement and exact complete cache binding for every calibrated
fit observation, with no plain fits or unconsumed/unknown fit-log events. The
existing ordinary joined opener continues to reject this new profile; a separate
explicit captured opener performs the extra admission. After admission retain
only C metadata and mandatory capture reference in the proof-bearing model view,
not B payloads, capture text or gradients. Reuse the existing runtime joined-model
selector, graph assembly, tensor upload and recorded-load implementation after
that proof-bearing admission; no new graph or C-only loading shortcut.

Structural captured admission is not numerical capture truth: actual cold B
replay and A->B arithmetic replay remain distinct explicit verifier levels.
Independent real-model fitting quality, memory/RSS, physical bytes/performance,
second-machine reproduction and release acceptance remain separate gates.
Existing package/manifest bounds apply; retained log/view metadata is not RSS
admission. Test actual record->capture->fit->publish->cold open->runtime, foreign
roots/caches/stages and valid-chain/rehash substitutions, missing/extra consumer
bindings, all reader/profile rejection paths and pre-publication failure cleanup.
Original-A salience, gather/hybrid/MTP and both campaign/surface migrations plus
all unchanged ADR0033 obligations remain required. Rollback removes only the new
producer/opener/profile; preserve old artifacts and immutable capture evidence.

### Recorded replay published; captured conversion focused pass

Recorded-capture broad invocation601bd3e4568b47faada79b1d8ec778d9 completed0:
917 passing executions,69 explicit ignores across132 targets, actual CLI
verify/view, unchanged production-fold bytes, strict lint/docs/default NN/
no_std+alloc schema/fmt/drift and closing source guards passed. Ordinary staged
hooks committed13c26d73afc6ae8b396cb58c366e0329f6d1acf1; complete source archive
SHA256 is5bb18c86a157dbdfffb7a134af45a7f46b23cfc3f276c79b1944dc28c4b513ed.
Separate-checkout exact invocationfb8503f9a5a04f5387726f6e24239029 completed0:
1596 passing executions,74 explicit ignores across197 targets, actual CLI
structural verification/view, old-fold equality, strict docs and canonical
prepush checks passed. ShellCheck remains explicitly WARN/unavailable, not PASS.
Exact log SHA256 isf3a18baca0cbee7598e741c896c3ae7b4d2e16a1f44fc9dc8a1568e3197f3d4c.
Guarded normal publication3ad5f47c6c1e45c8a14b2b7b487028f7 completed0; actual
remote feat/release-input-admission was reread at exact13c26d73 and clean closing
source/log archive equality checked. Publication log SHA256 is
b3b806f40d9736c2d5b8686b45f5bda41067a43be9a0a8762331f65bd9fdff29.
Hosted docs38149862582 passed; CI38149862635, wheels38149862552,
CodeQL38149862533 and CPUcapstone38149862496 were observed running.
All five preceding852 hosted software workflows passed. Skipped physical,
real-model, fuzz and performance jobs are not qualified.

Owned codex/captured-salience-conversion over13c26d73 implements the mandatory
captured carrier, producer and opener through the shared production context,
codec, engine and runtime selector. No second fitter, graph or package publisher
was introduced. Complete candidate archive SHA256 is
310895759fb4526d332292e09f9207fea9ebd317b8ff0ea708ee69bb0fb686ee.
Focused invocation55686ec2a81f4d268b526ad83a3571b7 completed0: two actual
record/replay/fit/cold-open/runtime and rejection tests passed in1.02seconds,
including three stored precisions and CPU/reference prefill/cached decode.
Focused log SHA256 is705ea25eac89d387f8c92f2fde6f4dcf1f2714261b0f5dd87d09b86d9748cbf5.
Six-package scoped invocationf68a3187827f4ae38d9fec29fd8faff4 was confirmed
active/MainPID1345164 with source/HEAD frozen. No scoped pass, code commit,
exact candidate check, publication or empirical clearance is claimed yet.
Full source/control/log custody is under captured-conversion-wip-20261011.
Original-A salience capture, complete gather/hybrid/MTP graphs, surface and both
campaign migrations, GPU/memory scaling and every unchanged full ADR0033
empirical/product/release obligation remain required.

## Implementation amendment — observed raw-source calibration prerequisite

Actual original-A salience capture must consume the same raw source whose
complete identity the transform later binds. The current Engine::observe_source
returns only an identity, while the immutable calibration constructor accepts
only an already admitted B stage. Merely observing A before and after decoding
does not prove that the intervening graph read those exact bytes if a mutable
adapter changes and restores a tensor. Do not create a purported immutable A
by silently applying an identity transform, copying a complete second raw model,
or trusting caller-provided source/hash assertions.

Add an observed-source adapter at the existing WeightSource seam. Refactor the
existing complete inventory/assets/tensor observation and identity derivation
into one shared implementation, preserving observe_source's existing interface
and identity bytes. A checked constructor consumes the actual source under the
existing complete QuantPlan/source/asset limits and retains only complete
interpretations, raw-content bindings and asset digests, not all raw payloads.
The borrowing adapter exposes its controller-derived source identity and frozen
metadata. Each returned tensor/asset must match that observed interpretation,
exact length and content digest before the caller may decode/use it. No caller
can replace its private expected bindings. Explicit revalidation checks current
complete inventories/content through the same observer. This is observed content
consistency, not filesystem locking, an immutable storage snapshot or full RSS
admission. Input Grams retain their existing explicit semantics; this adapter
does not certify their source/objective/recipe or invent identity Grams.

Generalize only the existing private dense-stage loader to consume this checked
raw-source seam, with an explicit expected architecture. Reuse actual config
parsing, StandardModelPlan admission, optional Q/K normalization, dense decoder,
NameSchema and model assembler. Keep the current immutable B constructor and
its public semantics unchanged. Move the existing owned dense graph/masters
assembly into one private implementation shared by the staged-B adapter and a
new explicit original-source calibration adapter; no second graph, config
parser or full-model runner extraction. Move decoded weights into immutable
masters once, and preserve the actual raw-source identity across widening.
Existing per-window tape leaf copies remain explicit and are not out-of-core or
whole-process-memory qualification. Reject unsupported graph families just as
the current graph admission does; this does not remove the required gather,
biased/untied, hybrid/MoE and MTP extensions.

This prerequisite must be tested through the actual observer/source/model
interfaces: F32/F16/Bf16 raw payloads; unchanged old identity bytes and old B
construction; real config/geometry/source bindings; actual CPU/reference/tape
execution; changed payloads or assets between observation and graph reads;
changed inventories, missing/extra names, caps, nonfinite values and failure
without returning a partial immutable model. No mocked hash or copied decoder,
source identity preimage or numerical forward may stand in for these checks.

The next mandatory slice records original-A token/text execution and exact
ordered f64 salience sums/row counts using the existing Calib/accumulate and
shared forward hooks. Its complete typed lifecycle, cold original-A graph replay
and mandatory source-stage/captured-conversion ancestry require a further
serialized-contract amendment before producers. Until that executes, statistics
stay explicitly Declared; neither this adapter nor B capture promotes them to
captured truth. Preserve old stage/C profiles and their bytes. Actual legacy
calibration/fold/cache/package/loaded-logit differential fixtures, full CLI,
quantize, Qwen/Python/HF and both campaign migrations remain mandatory in P3
order. All unchanged full ADR0033 empirical/product/release requirements remain.

### Captured conversion published; observed source/model focused pass

Captured-conversion scoped invocationf68a3187827f4ae38d9fec29fd8faff4 completed0:
1299 passed,74 explicit ignores across151 targets, actual CLI, old-fold bytes,
strict lint/docs/default NN/no_std+alloc schema/fmt/drift and source guards passed.
Scoped log SHA256 is5e14a8e7927c27525fee1f53e9fcfeaef51bd9040a05a01cb553498f2a8b8818.
Normal-hook commitcb0dc3de0b6587a9d1bbfa945213186e1178e7aa and complete source
archive SHA2567cf1377396ab964fe85d41165708570881d6620ff558373c177c56146715e030
are retained in captured-conversion-wip-20261011. Separate-checkout exact
invocation813ff22647f647a99004d4be09665e46 completed0:1598 passed/74 ignored
across197 targets plus CLI, old-fold, strict docs and canonical prepush gates.
ShellCheck remains explicitly WARN/unavailable. Exact log SHA256 is
2c5046577d15ca5fd580a22906c60d3d6d39039a015c53d4c44273a28072b611.
Normal publisher534f31b79b3c4b05af4b7fc7354bbd0d completed0, with actual remote
feat/release-input-admission reread at exactcb0 and clean closing source. Log
SHA256 isf742b2e18d1a8b8a8a3b62fa879b67cd5a869edecc8abafbfe9b4f9630cbfca8.
Actual/archived terminal logs compare equal. Hosted docs38151845946 passed;
CI38151845937, wheels38151845962, CodeQL38151846022 and CPUcapstone38151845956
were observed running. All five preceding13c hosted software workflows passed.
Physical/real-model/performance/fuzz/independent acceptance remains separate.

Owned codex/observed-source-calibration overcb0 implements the raw-source
prerequisite using one observer, checked borrowing adapter, shared dense loader
and immutable masters/graph. Before production edits, the actual old observer
passed a twelve-context F32/F16/Bf16/raw asset/signed-zero/inventory oracle probe.
Its384-byte baseline SHA256 is
e1071ccc76105652adf962c73a4c835cf1bb4089b1fed5600d7cae59643aec75.
First focusedec7eeae828ba44acb64faa42f8dce682 failed101:24 engine tests and
the exact old identity comparison passed, then E0433 identified a missing
ScalePrecision import in the new NN test. Initial source/control/log/exit and
passing bytes are preserved before correction. Only the test import changed;
no production behavior, limits, timeouts or gate were weakened.
Corrected candidate source archive SHA256 is
34e0bcca2e168f73f1a2f085e7a2b47e1e9ee7de7b9069a2c60f7fad0d2f736a.
Focused2 invocation1f02e398d9fd4be59f1b8cc0a1a5d438 completed0:24 engine and
18 actual original/B/captured-C loader/capture/runtime tests passed; actual old
identity bytes match. New original masters execute after raw source drop, match
existing legacy/CPU/reference loaded paths in three precisions, and reject actual
external safetensors mutation before returning masters. Focused log SHA256 is
e19bda740ff660264c187c65786d236ab8144c6d929fb197a8adfa3ed57b1e63.
Six-package scoped5bac0c6beeaf4e2191a53ac1d5ac8c52 is confirmed active/
MainPID2179271 with source/HEAD frozen. It also compares complete old observer,
production-fold and recorded-capture bytes before strict checks. No broad pass,
code commit, exact source gate, publication or empirical clearance is claimed.
Custody is under observed-source-wip-20261011. Actual original-A salience
recording/replay/ancestry, complete graph families, surface and both campaign
migrations, full GPU/SOTA/memory and every unchanged full release gate remain.

## Implementation amendment — original-A salience recording and cold replay

Add a distinct OriginalSalienceCaptureStarted/Completed lifecycle with its own
registered v1 events and one standalone root span. Do not reuse the B next-token
capture schema or invent a loss/gradient/objective for forward-only salience.
Use one fixed original-window/all-token/f64-second-moment profile: execute every
token in each nonempty ordered window, including the final token. This differs
explicitly from B next-token capture, which omits final labels from its inputs.
Preserve legacy accumulation order: windows in caller order, rows in token order,
channels in stored order, f32 activation widened to f64, then ordered x*x sums.
Reuse Calib/accumulate and the actual shared forward/projection hooks, not a new
moment formula or copied graph. Do not average/reweight/window-normalize these
sums, infer omitted samples or silently pad/truncate/reorder tokens.

The controller derives the request from actual ObservedWeightSource and its
SourceCalibrationModel: complete stored-byte A identity/architecture/raw tensor
bindings and asset digests; exact tokenizer identity (and actual config for text);
ordered raw token or exact UTF-8 text windows; actual complete ordered graph
pairs and projection/inverse interpretations; the fixed profile and explicit
receiving/config/master/window/total-token/moment/input limits. No caller-owned
Arch, tensor names, hashes, graph partners or row-count assertions stand in for
these facts. Text uses the same fixed runtime encoding policy with no BOS/EOS,
template, padding, truncation or fallback; raw text stays private in the log.

For the currently admitted tied SwiGLU graph, observe q input once for each
q/k/v-plus-attention-norm pair, gate input once for each gate/up-plus-FFN-norm
pair, and down input once for each down-plus-up-output-row pair. Use the existing
NameSchema/graph descriptors for names and shape/axis interpretations. Preserve
per-layer attention->FFN->down operation order. Do not count shared q/k/v inputs
three times or gate/up twice. No invented o-projection/head/gather partner is
admitted. Unsupported biased/untied/hybrid/MoE/MTP graphs reject explicitly until
their actual graph-specific pair/capture policies execute; these extensions
remain mandatory, not removed from the full product goal.

Preflight every window, total rows, moment geometry and positive limits before
allocating output vectors or mutating a tape. Actual taps must cover each
expected operation exactly once per window with matching dimensions/rows;
missing/duplicate/foreign consumers, nonfinite inputs/sums and overflow reject
without a completed result. Completion records exact encoded windows and one
ordered operation name plus actual existing SalienceMomentBinding per output,
with complete observed row counts. Return the actual moment vectors with the
sealed evidence for the existing transform seam, without copying another dense
model. Existing logical master/tape limits are not full source/parser/RSS/spool
or GPU/out-of-core admission.

The shared typed view checks registration/version/strict fields/standalone
lifecycle, complete inventories and identity derivation, ordered pair/output/
window/count/limit agreement. This is structural, not numerical capture truth.
Actual cold replay takes the complete verified log, actual raw A and separate
receiving limits; rebuild the observed source and immutable shared graph, run
the real tokenizer/forward/reducer, then compare exact encoded windows and every
moment binding. Rehashed fabricated moments, changed text/tokens/consumers/
counts/source, or receiver-cap escalation cannot become numerical replay success.
Actual CLI evidence verify/view must recognize this typed lifecycle but remain
structural only. Test legacy accumulation/fold numerical differential fixtures,
all stored precisions, actual raw source/text replay, valid-chain lies, incomplete
lifecycle, foreign matrices/assets and caps before any serialized producer.

This recording alone does not qualify a declared-statistics B stage. Mandatory
original-capture-to-transform/staged-B-to-captured-C ancestry, physical carrier
profiles and joined opener/producer rejection behavior need their own next
amendment before publishing those carriers. Preserve old profiles, event/identity
domains and Declared semantics; no optional provenance asset, boolean promotion
or identity-transform stand-in. Complete legacy/CLI/quantize/Qwen/Python/HF and
both campaign migrations, numerical/quality/performance A/B and every unchanged
full ADR0033 empirical/product/release obligation remain required.

### Observed source/model scoped pass and committed verifier

Scoped5bac0c6beeaf4e2191a53ac1d5ac8c52 completed0:1305 passed/74 explicit
ignores across151 targets. Complete actual old observer, production-fold and
registered-capture bytes match; CLI verify/view, strict six-package Clippy/docs,
default NN/no_std+alloc schema/fmt/drift and closing source/HEAD guards passed.
Scope log SHA256 isab69fe8691c64d0fbcc2b1ffa54ba24b2c5171452c8d8230d8eeeff07ba8c92e.
Normal hooks committed04f608d35df80d596f99654937b91c9f353ffe23 (15files) on
codex/observed-source-calibration. The surrounding20-second shell wrapper then
expired124 before archival. The commit was not repeated: actual HEAD/parent/
branch, clean status, all fifteen source hashes, tested candidate tar and scope
archive equality were rechecked successfully before archiving the actual commit.
Committed full-source archive SHA256 is
d5062d258ac19934ae85ab0667eb132bf0504725a5e82dc7d15118cb0c01e0b0.
The initial wrapper124 is not a passing controller receipt or a failed commit.
Actual unchanged-source recovery proves custody; empirical clearance does not
follow from source custody or software tests.

After actual parentcb0 terminal publication and clean separate checkout, the
verifier fast-forwarded to exact04. Exact3e6e3dee29664caea568efb3a09f83d1 is
confirmed live/MainPID2481630; guarded normal publisher
b45c1a6e45ac43f69e0cfbcf4fefbc06 is live/MainPID2481634. Source/HEAD stay frozen
there until both finish. The verifier runs seven-package all-target tests,
the three actual pre-change byte differentials, CLI, strict docs and canonical
prepush; publication requires terminal PASS, clean unchanged source, expected
remote parentcb0, normal hooks and remote readback. No exact04 pass, publication
or hosted-source verdict is claimed before terminal evidence. Active scratch
dependencies remain. Original-A salience recording/replay/ancestry is the next
software milestone, followed by complete graph families, surface/campaign
migrations and every unchanged full SOTA/GPU/memory/hardware/browser/quality/
runtime/bytes/reproduction/production/release obligation.

### Observed-source milestone exact and publication pass

Exact invocation3e6e3dee29664caea568efb3a09f83d1 completed0/MainPID0:
1604 tests passed,74 explicit ignores across197 targets. The actual pre-change
observer, production-fold and B-capture bytes match; CLI, strict docs and the
canonical prepush gates passed. Local ShellCheck remains WARN/unavailable, not
a lint PASS. Exact log SHA256 is
fd7138361aa143503a94565ad2fb38f999b75dcfc0e8c4503153c779126852c4.
Normal publisherb45c1a6e45ac43f69e0cfbcf4fefbc06 completed0/MainPID0 and
remote feat/release-input-admission was independently reread at exact
04f608d35df80d596f99654937b91c9f353ffe23. Publication log SHA256 is
24e6eb907ebcd82772bd5aacf43d599898acd330af1d0ed7f697b2582bc66a7b.
Actual/archive logs and exits compare equal. Hosted docs38153950019 and
CPUcapstone38153950005 passed; CI38153950006, wheels38153950014 and
CodeQL38153950009 were observed running. This is software progress, not physical
hardware, real-model quality/performance, independent reproduction or activation.

The next owned branch codex/original-salience-lifecycle implements the distinct
schema/registered typed view/CLI structural contract before any numerical
producer. It reuses the existing source identity and pair geometry, preserves
old domains/profiles, and explicitly tests that rehashed fabricated moments are
structurally coherent but unproven. Actual original-A forward/reducer/tokenizer
recording and cold replay, mandatory A/B/C capture ancestry, complete graph
families, surfaces/both campaign migrations and all unchanged full ADR0033
SOTA/GPU/memory/hardware/browser/quality/runtime/bytes/reproduction/production/
public-release obligations remain. No numerical producer or milestone completion
is claimed by these structural types.

## Original salience execution interface details

The immutable SourceCalibrationModel owns original masters already decoded from
checked observed reads. Its recorded capture methods accept the actual guarded
source, exact windows, explicit logical caps and the registered recorder. Model
config/master caps in the request must match the actual constructor's limits;
window admission may be explicitly narrower than the model's effective context.
Source tensor totals, aggregate actual asset reads, every window/total row and
moment geometry are admitted before moment allocation or forward execution.
Complete checked source reads and closing inventory checks are not file locks.
No second complete raw or dense model is copied to establish an input identity.

Extract only the existing private dense-model window admission so both forward
and salience preflight use it. The salience reducer uses existing calibrate_tapped,
Calib and accumulate: this is the same shared block graph and three legacy input
hooks, with no vocabulary-head/loss/backward computation added. Each complete
window still executes every input token. Check exact layer/input-kind order,
dimensions, row counts, complete once-per-operation coverage and finite actual
buffers/sums. NameSchema supplies actual pair/inverse names; no caller may supply
an Arch, graph partner inventory or statistics assertions to the producer.

Share actual tokenizer loading/encoding with the existing B text path through a
private helper. Keep B's original minimum window/final-label/sample semantics,
event/profile and exact recorded bytes unchanged. Original A admits one-token
windows and counts all tokens; both retain the fixed runtime no-special-token,
no-template/no-padding/no-truncation/no-fallback policy. Returned actual original
statistics and sealed evidence have read-only accessors, not replaceable fields.

Cold replay observes the actual raw source using the existing observation-only
QuantPlan/KeepDense metadata seam (no fit, package, fake B or observation event),
rebuilds immutable masters and reruns exact encoding/forward/reduction under the
recorded caps after separate receiver admission. It compares the actual complete
derived request, encoded windows and every ordered raw moment binding. This
establishes numerical agreement for that exact input claim, not historical
authorship, independent qualification or complete RSS/GPU admission.

Clarification: different raw strings can encode to exactly the same tokens.
Their standalone numerical outputs can be identical; their sealed raw-input
contexts/references must differ. Cold replay cannot authenticate the historical
author of a newly rehashed but mathematically coherent claim. Changed text that
changes encoded windows, fabricated moments/counts/consumers/source and receiver
cap escalation reject. Equal-token text substitutions cannot reuse the original
capture reference in the mandatory subsequent A/B/C ancestry carrier. Preserve
this distinction in tests and claims rather than claiming hash integrity is
authentication. No frozen quality/performance/release gate is changed.

### Original salience structural contract checkpoint

Normal hooks committed67e59743c7fc5a3bdaef4427c530b1ec47a323ec. Scoped
invocatione7cc4c215c9245b89b2423b885280590 completed0:1314 tests passed,
74 explicit ignores across152 targets. Complete old observer, production-fold
and B-capture bytes matched; actual CLI verify/view, strict scoped Clippy/docs,
default NN, no_std+alloc schema, format and projection drift checks passed.
Committed full-source archive SHA256 is
359481f34f80d5b9179a9167ae83600260e938ac3d503c4c4680115d5cc46518.

Separate-checkout exact invocation64a20acab3a24f6997acbf3d548b1af8 completed0/
MainPID0:1613 tests passed,74 explicit ignores across198 targets. It checked
the three old byte differentials and the new structural fixture, actual CLI,
strict docs, canonical prepush, clean commit/source guards and archived terminal
evidence. Exact log SHA256 is
d9837f0e6e01a7286e4daba5a2eb42f5f91104cff0b9b8976782ea9b1aa5584c.
Normal publisher70a98c1a9dcb4030969f0f74fcc98f92 completed0/MainPID0; actual
remote feat/release-input-admission was reread at exact67e59743. Publication
log SHA256 is8850562765de4aad1d80e2ca23a23ebdf3eafc785fd434b1bdb4c04319cfd424.
Actual/archive logs and exit records compare equal. Hosted docs38157158026
and CPUcapstone38157157924 passed; CI38157157893, wheels38157157910 and
CodeQL38157157921 were observed running, not claimed complete. Local
ShellCheck remains WARN/unavailable. Full custody is under
archive/verification/original-salience-lifecycle-wip-20261011.

This clears software verification for the distinct structural contract only:
no numerical producer/replay, A/B/C carrier ancestry, official-model quality,
physical hardware/performance, independent empirical qualification or public
activation follows. The numerical controller and cold replay are being verified
on codex/original-salience-capture over exact67e59743. Unsupported graph families,
surface/both campaign migrations, full memory/GPU/out-of-core admission and all
unchanged ADR0033 product/SOTA/empirical/release obligations remain required.

## Implementation amendment — mandatory original-capture ancestry through B and C

Original-A numerical recording/replay alone must not turn an old declared B or
old B-captured C into an artifact with original-capture ancestry. Add two distinct
mandatory profiles, without changing existing profile bytes, source/transform
identity domains, numerical routines or Declared statistics semantics:

- `tritium.original-captured-salience-source-stage.v1`, with Rust-owned
  OriginalCapturedSalienceSourceStageManifest containing the existing complete
  SalienceSourceStageManifest as lineage and one mandatory original_capture
  EvidenceReference.
- `tritium.original-captured-salience-conversion.v1`, with Rust-owned
  OriginalCapturedSalienceConversionManifest containing the existing complete
  CapturedSalienceConversionManifest as lineage and the same mandatory
  original_capture EvidenceReference. The inner capture remains the distinct
  actual B next-token capture, never the A forward-only capture.

Require strict version/fields and nonzero valid references. The B physical
PackageId changes because its mandatory metadata changes; actual derived B
source identity and tensor/asset/moment bytes do not change. B next-token capture
then binds that new exact stage PackageId and existing transform reference. C
binds that exact stage, both capture references and the actual conversion log.
Do not put provenance in optional assets, silently unwrap the new profiles into
old profiles, or reinterpret a legacy Declared moment as captured truth.

### One shared structural join and existing producer paths

At the quantize stage seam, one private original-capture join must require exactly
one complete standalone OriginalSalienceCaptureView. Compare the complete actual
A source/architecture/raw tensor interpretations and contents/assets against the
transform observation, not just operation names or one digest. Ordered pairs
and outputs must match every transform operation's name, complete projection
consumer order, inverse name/axis, channel geometry and exact moment binding.
Missing/extra/reordered consumers, rows, moments, foreign source/assets, unknown
versions/fields and incomplete or substituted roots reject. Alpha/numerical/byte
policy remains the explicit transform request and existing validator; capture
does not invent that policy or an identity transform.

Extend RecordedSalienceSource's existing encode/write/publish implementation
with explicit original-captured entrypoints taking actual statistics plus the
complete original-capture log. Validate the join before the single common
package writer or directory publication. Reuse the actual B/moment binding,
bounded codec, reserved namespace, payload inventory and no-clobber commit
protocol; do not retain another dense B or decode/repack a published old stage.
These lower-level entrypoints establish structural agreement with their supplied
log, not proof that an arbitrary caller ran the graph.

Use SourceTransform::run_original_captured_recorded as the single lower-level
recorded transform entrypoint for this join. It takes the explicit existing
plan, actual source, moment map, complete original-capture log and recorder.
The shared private join validates plan/input/moment context before the existing
run_recorded controller, then checks the complete actual resulting observation
before returning. The NN owning-stage method delegates to it with its private
actual capture. Stage encoding/opening use the same join, not another copy of
source/pair/output comparisons. This does not turn the returned old Declared
transform into a new physical carrier or prove an arbitrary caller's graph
execution; only the explicit original-captured stage producer writes that
mandatory metadata. No numerical routine or old profile/identity changes.

The NN producer supplies the execution path: consuming the private immutable
RecordedOriginalSalienceCapture through transform_recorded validates the proposed
transform against its actual capture, the actual checked original source and
existing SourceTransform recorder. Return a small owning recorded-stage module
that retains this capture and the actual RecordedSalienceSource; expose bounded
encode/write/publish methods without asking callers to resupply moments, capture
references or graph partners. Internally delegate to the quantize join/producer.
Do not add NN dependencies to quantize, duplicate a graph/reducer/fold/publisher,
copy raw A into the result or manufacture an evidence-only fake capture. The
transform plan remains an explicit policy request, not authoritative source or
statistics assertions. Read-only evidence accessors may expose private input
logs only when requested; raw text is never copied into public stage metadata.

StagedSalienceSource::open_original_captured requires actual B bytes, the complete
transform log and the complete original-capture log under explicit stage caps.
Reuse the existing payload/source/moment checks plus the shared original join.
Retain only the mandatory reference and necessary checked metadata, not the
capture's raw text or a second B. The old open rejects the new profile and the
new open rejects old profiles; never infer ancestry from a similarly named asset.
The existing immutable B model and B capture controller execute against the new
admitted stage unchanged, binding its actual PackageId in their existing logs.

Engine::run_original_captured_salience explicitly requires the original-captured
admitted stage, complete actual B capture log, calibrated plan/cache provider,
sink/recorder and receiving conversion caps. Extend the existing private
SalienceProductionContext selector to issue the new carrier before the single
common C write. Reuse exact captured-action/cache/fit-log/output checks; plain
Fit actions still reject and KeepDense remains explicit. An original-capture
reference cannot be supplied separately to bypass stage admission.
JoinedSalienceModel::open_original_captured requires that admitted stage, complete
B-capture and conversion logs and actual C bytes. Require exact agreement with
both mandatory references and all existing stage/source/cache/output bindings.
Retain C metadata/references after admission, not B, text or gradients. Reuse
the common runtime joined-model selector, graph/upload/load implementation.
Every old ordinary/B-captured opener rejects this new profile; the new opener
rejects old profiles or a declared-only stage instead of upgrading them.

### Explicit verifier levels and acceptance

Structural opening is not numerical truth, authentication or qualification.
The NN cold verifier separately takes actual raw A, the complete original-capture
log, the admitted original-captured B and independent receiver limits. Rerun
replay_original_salience_capture and compare every actual resulting moment with
the stage's stored moment payloads, then use the existing actual A->B transform
replay. B graph replay and B->C cache/fitting replay remain distinct existing
steps. Do not rerun A automatically during ordinary inference or pretend a log
hash proves execution. Different equal-token raw text aliases can replay
numerically, but their references differ: a new alias reference cannot open an
old B/C carrier. Independent real-model quality/runtime/bytes/reproduction and
release acceptance remain separate full gates.

Test actual raw A->recorded salience->recorded transform->single B publication->
cold B admission->actual B capture->single calibrated C publication->cold joined
open->CPU/reference prefill/cached decode. Compare legacy accumulation, folded
weights and untouched old-profile bytes in all stored precisions. Test valid-
chain rehash substitutions of source, text alias, consumers, moments and either
root; missing/extra/incomplete logs; actual corrupted payloads; every ordinary
reader/profile rejection; receiving caps; sink/write/publication faults before
commit with no admitted destination. Actual cold A moments/fold and cold B
capture/cache verification must pass separately; structural tests cannot stand
in for those executions. Record exact source and immutable evidence custody.

Rollback removes only the new explicit producers/openers/profile selection and
preserves all immutable old/new artifacts and logs. Logical package/manifest/
payload limits are not full source/parser/tape/RSS/GPU/out-of-core admission.
Complete gather/biased/untied/hybrid/MoE/MTP policy, convert->quantize->Qwen->
Python/HF dual-write parity, both campaign migrations and every full unchanged
ADR0033 product/SOTA/hardware/browser/serving/empirical/release obligation remain.
This is a proposed implementation contract, not human ADR acceptance or a
qualified original-captured public model.

### Original numerical capture verification checkpoint

The seven-file actual NN producer/cold replay is implemented over67e59743 on
codex/original-salience-capture. Source2 candidate archive SHA256 is
681ac33759acfba567be069b15aa714f3c5c083879e17f64e64e2355603ffeac.
Fresh focused2 completed0: five actual toy execution tests passed, including
legacy all-token moments/fold bits across llama/qwen3 and F32/F16/Bf16, raw
safetensors/source/caps/nonfinite rejection, actual text encoding, rehashed-
claim challenge and cold replay. Focused log SHA256 is
764309882d61c9ec123969dcd3028b45c1a2a9c3b1ecbdaaebb97c601bcfb3f5.

Scoped8e36b05406964a2d8d857a0e58d68ee9 completed101/MainPID0 after all1319
six-package tests passed (74 ignores/152 targets), complete old observer/fold/
B-capture bytes matched, actual original-record repetition matched and CLI
verify/view passed. Strict Clippy rejected two test lints verbatim: `this if
statement can be collapsed` and `using chunks_exact_mut with a constant chunk
size`. Source/archive/log/exit equality was checked before correction, and
immutable scoped-source2.log SHA256 is
8d584e0762303e5d1e9e4c4d6cb728b48c90f57370d19ffd7b89d4b9d4bd98e5.
No broad PASS, docs/default-feature pass, code commit or publication follows
from the test phase alone. No lint suppression or weakened gate was introduced.

Source3 corrects those test lints and adds a distinct fail-fast guard: without
the tokenizer feature, raw-text replay rejects before any source observation
or master decoding, after independent receiver admission. A direct actual
default-feature regression passed and measured zero inventory/asset/tensor/Gram
calls through its actual fixture adapter for both capability and earlier cap
rejection. Source notes now explicitly identify existing per-window master-leaf
copies/graph retention; no no-grad/RSS/out-of-core qualification is implied.
Source3 archive SHA256 is
39395a866d616145939b5b783e3a045c4a65977572fa0c9c0aa3c0e003542e3f.

Focused3d0db1fac7e2c47f8a12ab438c5cc396b completed0: ten test executions
(five per feature mode), strict narrow lint in both modes, repeated actual record
bytes and closing source guards passed. Scoped3
1aa63e584093486f910ea620d243b324 completed0 with1324 passed/74 ignored/
153 targets, byte/CLI/strict/default/no_std/fmt/drift and closing source guards.
Normal-hook commit783f39fbb8c1e4624c105cfc6dc1907538287ca9 contains the
seven-file numerical producer/replay. Its full committed source archive SHA256
is e023d8a056f46c91cd3e5b2207e90b5c5632de3e56b893c6bfbeb8bf55b5d024.

Separate-checkout exact3d9733825506048c7ad345f7bc9b7599d completed0 with
1623 passed/74 ignored/199 targets and the canonical pre-push gate. Its log
SHA256 is31a78c2683632b9a69d26ca709115406b78be2860330b6b3da100ba04a4938e4.
Guarded normal publisherb75bb76eb9034c8d9de147eafa7728f0 completed0;
current remote readback independently confirms exact783 on
feat/release-input-admission. Publication log SHA256 is
460279df060dce0e0cecf882b13aa2472ec4afd4d73729b59243767f130f3c60.
Both units are terminal/MainPID0 and actual/archive log/exit pairs compare equal.
All five hosted software workflows passed: docs38160664586, CPU smoke38160664555,
wheels38160664557, CI38160664544 and CodeQL38160664548.
This is software-fixture verification, not model, hardware or release clearance.

The next owned branch codex/original-capture-lineage implements the proposed
new carrier schemas/codecs, private shared original join, existing B/C writer/
publication selection and small NN owning-stage/cold-A verifier. Its initial
tokenizer-enabled NN check completed0. Actual all-precision A->B->capture->C->
CPU/reference runtime and substitution/publication-fault tests are being added;
The initial direct default-feature two-test run passed actual six llama/qwen3
F32/F16/Bf16 cold A/B and CPU/reference prefill/cached decode paths plus negative
substitution/caps/write/publication checks. A helper extraction initially broke
tokenizer child-test imports (CalibrationCache/CalibratedQuantAction); explicit
child imports repaired that test-only compile issue. Candidate2 archive SHA256
is ca9a5a070b7d864483c85469d456085e274c2a7d038d731096c1f3c40638d67b.
Focused2ba6895d7a59d4f458cbda114220c15e1 completed0/MainPID0: nineteen
actual tests (nine default, ten tokenizer), strict narrow lint in both modes,
fmt/schema drift and closing source/HEAD guards passed. Equal-token raw-text
aliases both cold-replay numerically but cannot replace either B/C ancestry.
Actual/archive log/exit and six tiny chain output/log files compare equal.
Focused log SHA256 is
8fa98ef3c589373fc9fb18ab10420f81b2d1963e9580398796588cba336d9d89.
Scoped2f9f02a26cee84b988fe83080397fcbfe completed0/MainPID0:1351 passed/
74 ignored/153 targets, six-package byte/CLI/strict/docs/default/no_std/fmt/drift
checks and closing guards. Actual/archive source tar/log/exit/output equality
was verified. Scoped2 log SHA256 is
ab5e98ffe23e76a7988f963eea237f3be5ce00f8208b3b6a13a23abdfb97529f.
Candidate3 adds actual cold C refitting from separately reconstructed B caches,
comparing complete C/log bytes and identities in all six contexts, plus producer
rejection of incomplete capture/old declared stage without admitted output.
Only tests change; source archive SHA256 is
cee5e7bd416974aebb0f8157789d1d26c5f216bcd4d74a38e13f15ba5ca84b1a.
Focused3 690a86b5f56c41a5828698aa827d2ece completed0/MainPID0:19 actual
tests, strict lint in both modes, unchanged emitted chain bytes, fmt/drift and
closing guards; log SHA256 is
6e631ef27b48d377bed7ef7cb1768180e83fbbf2501d6858b2415aeddb2a8472.
Scoped3 4bbc897e446549319648e4e4f9b1c902 is confirmed live/MainPID2143544
running fresh full checks. Guarded normal commit controller
fa07a6b798984eb0ad2ab1b3a6705a76 is live/MainPID2286805, requiring actual
scoped terminal PASS and source/archive guards before normal-hook commit.
Prepared exact/publication controls have not been dispatched. No candidate3
scoped/commit/publication/empirical PASS is inferred from earlier verification.
Numerical capture source/control/log/exit custody is under
archive/verification/original-salience-capture-wip-20261011; the distinct carrier
candidate and checks are under original-capture-lineage-wip-20261011. Required A/B/C
carriers, complete graph families, surfaces/both campaign migrations and every
unchanged full ADR0033 product/SOTA/GPU/memory/hardware/browser/model/serving/
empirical/release obligation remain under the full active goal.

## Next surface amendment — explicit staged CLI adapter, not legacy retirement

Source inspection locates the filesystem seam in CLI `convert_plan.rs`:
PlanArgs currently accepts exactly one plain/calibrated Rust JSON request;
bounded regular-file inputs feed SafeTensorsWeightSource/TritCalibrationSource
and the existing DirectoryTensorSink/Engine. `main.rs` groups typed conversion
against legacy recipe arguments. Legacy `convert.rs` still runs actual HF load,
all-token Calib/fold, optional B TapGrams and ladder fitting; `generate.rs`
recognizes GGUF or legacy SALT directories, not the new joined carriers.
Do not replace that complete model-aware route with a structural toy adapter.

After carrier verification, extend this existing typed-plan module with an
explicit original-captured-stage input mode for `convert --calibrated-plan`.
The mode takes `--original-captured-stage`, `--transform-evidence`,
`--original-salience-evidence`, `--capture-evidence`, `--stage-limits` and
`--conversion-limits`; the two limits files deserialize the existing strict
Rust SalienceStageLimits/SalienceConversionLimits, not a CLI-owned schema.
`--max-evidence-bytes` is a positive aggregate independent log-read bound
(default16MiB); existing `--max-plan-bytes` also bounds the tiny limits files.
The raw source-shard/assets/Gram mode and this stage mode are mutually exclusive;
every stage/log/limits flag is required together and only a calibrated plan is
admitted. Existing plain/raw-calibrated invocations and defaults stay unchanged.

Use the existing bounded regular-file read, canonical evidence verification,
StagedSalienceSource::open_original_captured, exact named cache inventory and
TritCalibrationSource. Invoke Engine::run_original_captured_salience once into
the existing no-clobber DirectoryTensorSink. No frontend statistic/fitting/
identity/manifest formula, source assertion override, plain-Fit fallback, fake
capture, or old-profile unwrap. Errors precede publication; output summary IDs
come only from the actual admitted stage/common Engine result. This route admits
and fits supplied immutable B/caches structurally; it must not claim that the
CLI reran A or B capture. The existing cold NN replay remains a separate check.

Test actual CLI/library byte/log equality and actual cold joined loading, with
complete graph-produced tiny A/B inputs rather than copied reducers or losses.
Exercise source-mode/legacy-flag conflicts, missing/duplicate/foreign caches,
either incomplete/rehash-substituted capture, old stage/profile, strict caps,
changed B payload, regular-file failures and existing output; failure leaves no
admitted destination. Preserve the earlier actual old-profile byte baselines.
Before closing the carrier milestone, also independently rerun the common C
producer from cold admitted B and cold reconstructed caches and compare entire
C/log bytes; structural C opening is not numerical fitting replay.

CLI generation still needs an explicit joined admission input containing the
actual B and mandatory logs before the proof-bearing C selector is available.
Do not silently use the ordinary reader or automatically copy a full dense B
into every C output. Deployment-resident C may drop B/logs after admission, but
the current cold opener requires them; standalone distribution, mmap/streaming
admission, source/RSS bounds and complete physical artifact accounting remain
release work. Logical C bytes alone cannot qualify a standalone public model or
the end-to-end byte-reduction claim when its required custody inputs are omitted.

The complete model-aware conversion migration still preserves rotation/basis,
gather/tied-head combination, biased/untied/hybrid/MoE/MTP graphs, ragged groups,
ladder/GPTQ decay/ramp/refit and singular-metric policies. Continue dual-writing
legacy receipts until actual numerical, artifact and loaded-logit views match;
then migrate quantize, Qwen and Python/HF in P3 order and both historical
campaigns before deletion. No legacy/default producer is retired by the first
typed staged adapter. All unchanged ADR0033 requirements remain binding.

### Carrier checkpoint — final scoped verification and normal commit

The final carrier candidate3 passed the complete scoped software verifier on
2026-10-11:1351 passing executions,74 explicit ignores across153 targets,
unchanged old observer/fold/B-capture/original-capture byte baselines, repeated
actual six-file A/B/C chain bytes, CLI log verification, strict scoped
Clippy/docs, default NN checks, no_std schema, format and projection drift.
Scoped log SHA256 is
`71aab013e3151d74b0ecbd863f08639eef4db5a312800c59febad3bb252617fc`.

The initial commit3 controller failed before commit on an asymmetrically sorted
path-list comparison. Its failure and the stopped handover3 remain preserved.
The separately executed commit4 compared both exact file sets under LC_ALL=C,
rechecked all26 frozen source hashes and the candidate archive, and performed a
normal hook-enabled commit without changing source or weakening a gate:
`fa4c3bcd98b7ff80d3fcec2696a5e3fd28dea617`.
The full committed-source archive SHA256 is
`ae9267acee5aeb2d9ce518871577e680939712ee022b61eb267cfccc7b1b8f40`.
Actual/archive commit logs and exit0 were compared before advancing the writer
checkout to the separate `codex/original-captured-cli` branch.

Handover4 fast-forwarded the clean verifier checkout to that exact commit and
dispatched exact3 (invocation `012ef59c80e340828a479d5b83cf6174`) and its guarded
normal publisher (invocation `7dcbbb0ea4a5459e976e490e3ee82a9a`). Both handles
were confirmed live; neither exact verification nor publication is yet claimed
passed at this checkpoint. The publisher still requires exact exit0, clean
source/byte guards, expected remote parent and normal push/readback. No Qwen
quality, physical bytes, hardware, SOTA or public activation gate is cleared.

The next staged CLI adapter has a passing production compile check; its actual
graph-produced filesystem tests are under iteration. The first test compile
failed on `Vec<usize>` versus `Vec<u64>` fixture shapes and omitted codec size
arguments. Only the test fixture was corrected; no validator or public codec
was relaxed. This checkpoint does not claim those new tests passed.

### Carrier publication and staged CLI checkpoint

Exact carrier `fa4c3bcd98b7ff80d3fcec2696a5e3fd28dea617` subsequently passed
1650 software executions,74 explicit ignores across199 targets, all six actual
carrier-chain and four old byte differentials, strict docs, default NN checks
and the canonical prepush gate. Actual/archive log/exit0 and chain files were
compared. Exact log SHA256:
`39c8384cf30d717fd7cccb44a249cb3b92aef84e35bfde9fc9cd787880024f75`.
Normal hook-enabled publication passed, with fresh remote readback of that
exact commit. Publication log SHA256:
`9946e00c7882b52044367fb534e04143215cd10abc261075893409c59093a389`.
Hosted docs run38165870669 passed; CI38165870692, CodeQL38165870633,
CPU smoke38165870642 and wheels38165870647 were still live when inspected.
Those are hosted software checks, not empirical or release clearance.

The explicit staged CLI adapter is normally committed as
`b2b2afa96ff7ac50bf7af1edda92b903a41e6369`. It uses the existing bounded
regular-file reader, strict receiving limits and canonical log verifier, actual
original-captured B admission, exact named cache inventory and common calibrated
C producer/sink. Raw modes and legacy flags remain distinct. The source module
does not implement another statistic, fit, identity, manifest or publisher.
The codebase-design skill kept this filesystem seam as a thin adapter to the
existing deep Rust modules rather than another model controller.

All8 conversion-command tests passed, including the5 unchanged old cases and
new actual graph-produced Qwen-shaped F32/F16/Bf16 CLI/library full C/log byte
and CPU prefill/cached-decode parity. Candidate2 additionally passed108
executions,10 explicit ignores across15 CLI targets, schema drift, format,
strict all-target Clippy/docs, four actual log verifications and exact source
guards. The positive case saved the actual B, plan/limits, seven caches,
original/transform/B-capture logs and CLI/common-engine C/log outputs for cold
reproduction. Aggregate log limits reject even when each file independently
fits the chosen ceiling. These remain tiny software checks, not27B quality.
Scoped log SHA256:
`16645cd5957631add9aafb769b7c90a251f32376f278f76e9362b60b7e58b273`.
Candidate2 source archive SHA256:
`f77ccf828fcf4781270349e5b4c510b3ef652a1a7bcfa16a236c18d70a68b380`.
Full committed-source archive SHA256:
`41f1b2fcde5d79cc6d4daf307cfff2550fa9ee663886f8bd17561984be45041b`.

Diagnosis isolated one incorrect negative-test assumption: a complete B log
with identical actual payloads under a new run is a new producer input, not
substitution into an existing frozen C. The common producer binds its new
mandatory reference and physical C changes. The test now proves that C opens
only with the supplied new reference and rejects the original capture log;
rehashing changed labels without matching caches still rejects. Original-A
reroots still reject at B, incomplete logs/foreign caches/old profiles/changed
payloads/caps/regular-file failures and output replacement still reject. No
production validator, numerical routine or frozen gate was relaxed. Logs are
still structural custody, not authentication or proof of a newly executed graph.

The first broad CLI control failed127 on a nonexistent shell drift-check name;
its log remains preserved. The successor used the actual Rust projection
generator and passed. A handover controller then stopped because the already
completed commit service had been garbage-collected before dispatch. Neither
commit nor publication was restarted. A successor verified actual/archive
terminal outputs, clean committed source and fresh remote parent before
fast-forwarding the separate verifier checkout. Exact staged CLI invocation
`db58548d791e465c883a54ba7d9967cf` and guarded normal publication invocation
`438e532795ec4493b8b7b399756373a5` are now live; neither is claimed passed.
Source and artifacts remain under
`~/Projects/Tritium/archive/verification/original-captured-cli-wip-20261011`.
All full ADR0033, complete P3 conversion migration, both historical campaigns,
joined generation/distribution and empirical/human release obligations remain.

## Next surface amendment — proof-bearing joined CLI generation

Keep existing GGUF/SALT `generate` defaults and errors intact. Add an explicit
joined original-captured mode: `--model` names the actual C .trit file; reuse
the six B/log/limits flags from staged conversion and require
`--conversion-evidence`, explicit `--level`, positive `--max-payload-bytes` and
explicit `--eos`. The latter is an explicit stop-token policy, including a
caller-selected non-vocabulary sentinel to disable EOS, not an inferred
BitNet token or changed model tokenizer. `--max-limits-bytes` independently
bounds each limits JSON file (default16MiB). `--max-evidence-bytes` is the same
positive aggregate bound but now covers all four input logs. `--native-only`
optionally requires the common tensor loader's native execution policy; the
default preserves its explicit emulated-tier semantics, not a GPU/performance
claim. Mode-only flags reject outside this joined mode and partial inputs
reject before execution. Sampling remains unsupported; no flag silently changes
greedy behavior.

Deepen the existing filesystem cluster into one private CLI stage-input module.
Move—not copy—the current bounded regular-file read, canonical log read/budget,
strict receiving-limits decoding and original-captured stage input arguments
from convert_plan. Conversion and generation are the two real callers. An
owning input object retains the one B byte vector and complete verified logs
and exposes ordinary structural B opening and a bounded fourth-log read. Do
not store a self-referential B view, clone B, duplicate joins, or introduce a
CLI-owned wire schema. Existing raw conversion readers share the same bounded
file helper. Source-mode grouping still requires a calibrated plan for stage
conversion and rejects all raw/legacy conflicts.

Generation reads C under the existing SalienceConversionLimits, opens B through
StagedSalienceSource::open_original_captured, then obtains the actual
JoinedSalienceModel::open_original_captured proof view with both capture logs
and the complete conversion log. Pass only that view and the explicit level
to ModelSource::JoinedSalience. Token-ID prompts use the existing weights-only
ModelRunner::from_source_admitted path without consulting or inventing a text
tokenizer. Text prompts use the existing tritium_nn::load path, which parses
the actual C tokenizer/config and validates its vocabulary before upload.
Missing or malformed tokenizer assets are a capability error, not a fallback.
Both paths use the same actual CPU backend, TensorPayloadBudget, upload policy
and registered load/upload recorder; no alternate graph, decoder, upload path,
tokenizer formula, source-ID override or profile unwrap is added. The existing
greedy generation/rendering implementation is shared with legacy commands.
After admission/upload, input C/B/log buffers may be dropped; the runner owns
its backend payload leases. This is not streaming/mmap or full-memory admission,
and upload observations are not independently qualified load/runtime receipts.

Test the command against actual graph-produced A/B captures, caches and C from
the common engine, not a hand-authored carrier. Preserve those earlier fixture
bytes unchanged and add a separately produced valid-text-tokenizer case.
Compare actual CLI generated IDs with the same admitted library runner across
F32/F16/Bf16, and text-generated IDs with exact encoded-token generation. Test
zero-token output, missing/foreign/rehashed/incomplete logs, either capture-root
substitution into frozen C, wrong/absent level, C/B corruption and old profiles,
caps including fourth-log aggregate accounting, regular-file failures and
native/payload policies. Rejected invocations must emit no generated token
report and no panic. Preserve legacy generation/conversion tests and actual
conversion C/log byte baselines. Record source and actual cold admission inputs.

The shared standard graph's current architecture coverage remains the limit:
this does not make official hybrid Qwen/MTP, sharded/entropy runtime, standalone
public distribution or LAMU/serving integration complete. Complete P3/P4/P5/P6
migration and all ADR0033 empirical and human release gates remain binding.
Rollback removes only the explicit joined generation adapter; shared file
loading must preserve the already committed conversion behavior and artifacts.

### Joined generation software checkpoint and hosted portability finding

The staged CLI commit `b2b2afa96ff7ac50bf7af1edda92b903a41e6369` passed its
separate exact verifier:1624 executions,74 explicit ignores across198 targets,
canonical prepush and full saved input/C/log comparisons. Exact actual/archive
logs and exit0 were compared. Normal hook-enabled publication completed, and
fresh remote readback equals that exact commit. Publication log SHA256:
`f25f8ee7fdf21b9d7533c4526551c1ef6c2a67031df7cbe8e4908e0d802fe6af`.
Hosted docs38167109573,CPU smoke38167109580 and CodeQL38167109578 passed;
CI38167109564 and wheels38167109568 were still running when inspected.

Joined generation and the shared private stage-input adapter now pass all five
new command tests. Candidate3 additionally passed113 executions,10 explicit
ignores across15 CLI targets, strict all-target Clippy/docs, format, schema drift,
eight canonical log verifications and all prior conversion byte comparisons.
Actual cold text inputs and exact generated IDs/report are durably saved beside
the unchanged conversion inputs. Scoped log SHA256:
`de8b9a0f262c4daeedf3ccf6483dc92e32448e1f0067643a2fa420421b171594`.
This is toy CPU/shared-runner software evidence, not official Qwen coherence,
native throughput, memory reduction or standalone public distribution.

The preceding carrier's hosted CI38165870692 completed with a Windows failure:
the new original-captured chain test assumed publication warnings were always
empty. The common sink already reports a post-commit `DirectorySync` warning
when actual directory open/sync is unavailable; existing publication tests
check that observed capability. Candidate4 gives the new test the same exact
check and adds explicit pending-file cleanup. Unexpected warnings still fail,
and byte identity, no-clobber, joins and numerical gates remain unchanged.
The focused default NN chain test passed locally, but no Windows fix is claimed
verified until a new native hosted run executes it. No production sink or
publication contract was changed. Other carrier workflows passed; skipped
physical backend/performance/model jobs remain unqualified.

Candidate4 source archive SHA256:
`89afd3b97087018ddca00c3b2960aae9ec5fcdc6b40e98e30ffb2e441d727a4c`.
The expanded seven-package scoped verifier is live under invocation
`a1bdabb0358443049b23fd2aaa2b7b45`; no terminal result, new source commit or
publication is yet claimed. Durable source, actual inputs, failure evidence and
controls are in `~/Projects/Tritium/archive/verification/joined-generation-wip-20261011`.
The full release scope and all P3/P4/P5/P6/P7, campaign, physical hardware,
quality/runtime/reproduction and human authorization obligations remain open.

### Joined generation committed software milestone

Candidate4 completed1629 passing software executions,74 explicit ignores
across198 targets, strict CLI/NN all-target Clippy/docs, format/projection drift,
eight canonical log verifications and exact old conversion/new generation
custody comparisons. Actual/archive terminal logs, exit0 and both complete
input/output directories were compared. Scoped log SHA256:
`4c344743f83df339827ae46076aa34d18b97adb9e1bdcd45198f2288ce00075c`.
Normal hooks committed exactly the eight owned source/doc/test files as
`b788ab9273fb5213508bc7c97b0431530d891b47`; the writer is clean. Full committed
source archive SHA256:
`cae5bf137511b89b77fca104fd06f8f405097d3f9ec887cd68dea1337e8c67b4`.
No validator, fitter, graph, sink semantics or release gate was weakened.

After actual commit/archive comparisons, a guarded normal handover fast-forwarded
the clean separate verifier. Exact invocation `67c63f72aa24401fa3f31ba4954adb65`
and publication invocation `3c730eee07ca4be7a361101a878508c2` are confirmed live.
Neither exact PASS nor publication is claimed at this checkpoint. The publisher
requires actual exact exit0, identical saved custody inputs/outputs, clean source,
unchanged expected remote parent and normal hook/readback evidence.
Staged CLI CI38167109564 reproduced the same Windows empty-warning assertion;
all four other workflows passed. New native Windows confirmation remains open.

Remaining work is unchanged: exact/published/hosted closure for this adapter;
complete conversion/Qwen/Python migration and both historical campaigns;
shared hybrid/MoE/MTP/GPU-resident graph and out-of-core/memory-bound fitting;
the full differentiable PyTorch/HF, portable/browser and serving surfaces;
physical model quality/size/runtime/hardware and independent reproduction;
packaging, audited zoo, security, documentation and explicit human release
authorization. This software milestone does not complete ADR0033 or the goal.

### Joined generation independent exact and normal publication closure

Exact invocation `67c63f72aa24401fa3f31ba4954adb65` is terminal0:1629 passing
software tests,74 declared ignores across198 targets, all saved conversion/
generation input/output comparisons, eight canonical log verifications and full
canonical prepush. Actual/archive terminal log/exit and complete custody files
were compared. Exact log SHA256:
`bab1d912f3c8276909b8e347a8d07a9bcaef47376cb9900248bee3536583464f`.
Ordinary hook-enabled publication invocation
`3c730eee07ca4be7a361101a878508c2` is terminal0; actual/archive publisher
log/exit were compared and fresh remote readback equals
`b788ab9273fb5213508bc7c97b0431530d891b47`. Publisher log SHA256:
`120de398b8eb559cba693fbd0281e633b7f3ed617f0735fc81ba882d22dedf39`.

Same-source docs38169830509 and CPU smoke38169830507 passed; CI38169830440
was still running its native Windows/macOS tests while the Linux OS job passed.
Wheels38169830436 and CodeQL38169830520 remained running at inspection.
Physical GPU/ROCm/Metal/wgpu, real-model serving, fuzz and performance jobs
were explicitly skipped, not qualified. No native Windows or broad release
clearance is inferred from local checks. Original hosted failures remain failed.
This closes ordinary publication of the shared toy CPU generation adapter,
not complete model-aware migration, official Qwen/MTP, campaign migration,
memory/runtime/SOTA/quality/reproduction or any full public release gate.

### Native joined-generation hosted software confirmation

CI38169830440 at b788 is now terminal success, including native Linux, macOS
and Windows strict lint/tests. Docs38169830509, CPU smoke38169830507,
CodeQL38169830520 and wheels38169830436 also passed. This confirms the earlier
Windows warning-test portability repair on its actual native target; it does
not erase the prior failed runs. Physical model/GPU/backend/performance jobs
were still explicitly skipped; the complete hardware/model/release obligations
remain open. No arbitrary unexecuted feature combination is claimed qualified.
