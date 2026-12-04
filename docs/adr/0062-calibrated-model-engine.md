# ADR 0062 — Calibrated model conversion and sealed package admission

Status: **PROPOSED** (implementation candidate, 2026-10-11)

- Decider: Brian Lam; no profile freeze or empirical/release clearance.
- Implements ADR0044 D1/D5/D11/D12 and ADR0060/0061, following ADR0058.
- Inspected baseline: bea5a0d4f007cb9ce19e6e2d9bb2f13ef6b4c24f.

## Decision candidate

Add a distinct Rust-owned CalibratedQuantPlan with complete original tensor,
asset and level inventories, expected OriginalSourceId, explicit dense/plain-fit/
calibrated-fit actions and logical limits. Each calibrated action contains the
actual CalibratedFitPlan; its complete tensor/model/cache/recipe context must
agree with the model request. At least one calibrated action is required.
Aggregate captured payload and per-cache physical-package bounds are explicit;
they are not retained-process RSS or GPU workspace admission.

Use separate registered calibrated_model_started@1 and
calibrated_model_completed@1 observations. Existing quantization_started@1,
quantization_completed@1, direct_levels_fitted@1 and their meaning/bytes stay
unchanged. Completion binds actual consumed original-source inventory/assets,
derived original identity, complete encoded output inventory and the actual
per-tensor plain/calibrated observations through the sealed log.

One borrowed Rust-only plan/action view and shared validation expose both real
request classes to the existing engine. This view is not a serialized recipe
and must never map calibrated work to an invented Identity/raw-Gram request.
There is one source decoding, blob deduplication, tensor output assembly, package
writer and no-clobber sink path. V1 and calibrated lifecycles supply their actual
typed start/complete events and fit dispatch; no copied model conversion loop,
hash, reducer, fitter, neural forward or publication mechanism is admitted.

An injected CalibrationSource has two real adapters: actual immutable in-memory
caches and bounded existing .trit cache files. Exact requested cache-name
inventory is checked; load verifies actual complete binding/content through the
same cache decoder/recorded consumer. Files enforce per-cache physical bounds
before allocation and retain at most the current decoded cache. In-memory
providers may retain all caller-owned caches. Neither claims spool/mmap/full RSS.

The engine derives original identity from raw bytes actually consumed by this
conversion and checks equality with the expected model/cache context before
emitting successful calibrated model completion or publishing. Fits may already
have occurred; no second raw-source read or fallback. This is content admission,
not a source lock or proof that declared objective/tokenizer/teacher recipes ran.

The typed calibrated receipt fold shares inventory, source identity, dense
preservation, layout/output and manifest ancestry validation with the v1 fold.
It additionally requires exactly the requested calibrated/plain fit classes,
full plans/cache contexts, model source equality and no missing/extra/foreign
fit. Package admission compares the actual manifest/root and every actual output
semantic digest with the correct completed lifecycle. CLI uses those same folds.

Reuse the existing typed model manifest and generic LevelFit::Direct only after
a complete verified fit-stage view establishes actual direct original-source
fitting. Its actual evidence root references the new calibrated lifecycle, not
fictitious v1 records or a release verdict. No manifest layout, .trit magic,
legacy bytes, numerical tolerance or profile limit is changed. V1-only admission
does not magically support calibrated evidence; new package/log admission must
dispatch the explicit registered lifecycle. Unrecognized versions stay rejected.

## Verification and rollout

Exercise actual mixed dense/plain/calibrated full model conversion through both
cache adapters and existing raw source/sink adapters. Use real original F16 /
BF16/F32 bytes, full/ragged statistics, input-only/dense/indexed/gather contexts
and actual production numerical consumer comparisons. Verify sealed replay,
package semantic identity/dense preservation and actual shared NN execution on
available fixtures. Reject swapped source/assets/cache/corpus/gradients/recipe,
layout/partition/damping, missing/extra/foreign fit classes, roots/versions,
inventories, bounds, I/O failures and existing destinations without publication.
Preserve actual pre-change v1 package/log bytes across the shared refactor;
do not use a copied numerical/model pipeline as the differential oracle.
Generate projections, run narrow tests then canonical exact-commit gates.

Rollout is additive; only migrate CLI/HF/Qwen and retire old producers after
legacy fixtures and both known campaigns retain their numerical/artifact/receipt
meaning. Rollback removes the candidate/adapters, never rewrites old evidence.

## Full remaining scope

This is logical provenance integration, not full v1.1 qualification. Immutable
raw source/recipe execution, structured/lazy metrics, source/cache/encoded-output
spool/mmap/stream decode, complete RSS, GPU/out-of-core, SOTA methods/refinement,
activation/mixed precision, complete language/MTP taps, native resident executor
and physical backend/browser/training/serving/security matrices remain required.
Official Qwen quality/runtime/bytes/reproduction, source-identical RC archives/
wheels/ONNX/Colab, audited zoo/docs/community, independent clearance and explicit
human public activation remain open. ADR0033's full objective is unchanged.

## Implementation checkpoint

The owned candidate on codex/calibrated-model-engine implements separate typed
model lifecycle/cache requests over the shared engine, receipt validation and
package/sink path. Twenty model-engine tests pass, including 24 calibrated
source-precision/partition/consumer contexts and file/source/budget/replay faults.
The actual clean pre-change bea engine and candidate produce identical package,
log and identity bytes for nine original-precision x Identity/Gram/dense cases.
Both invoke the same caller fixture and their own production engine; no copied
model/hash/numerical oracle. The actual safetensors/tokenizer/Reference/CPU loader
test passes both plain and calibrated synthetic Qwen3 conversions. Five new JSON
projections were generated, with no old projection changes.

The first guarded scoped verifier passed74 tests, then failed strict Clippy's
collapsible_if check. Its complete failed result is preserved; the correction
only simplifies that conditional, with unchanged admission semantics. Corrected
guarded verifier26a3f0f4a119494095024cab95026354 is terminal exit0: all74 tests,
strict Clippy/docs/drift, actual alloc+serde bare-metal schema, fmt, final source/
status/HEAD guards and final nine-case actual-engine differential bytes pass.
Original and corrected full snapshots/controls are saved at
/home/brianklam/Projects/Tritium/archive/verification/calibrated-model-wip-20261011.

Candidate da4e68c2634430ba4cf37392118c05e0c823c501 is committed with ordinary
hooks and a clean checkout. Exact all-target/canonical verification is terminal
exit0 in tritium-calibrated-model-exact-20261011, launch invocation
90403f89e4a743ee92ed9e028ed3552f: 818 tests passed,0 failed,60 declared ignores,
projection drift, canonical prepush and final nine-case actual-engine byte
comparison passed. Local ShellCheck is unavailable/warned; actionlint alone
does not establish workflow shell run-block lint. Its source/controls/terminal
log/exit and bounded result are archived under calibrated-model-da4e68c2-20261011.
Normal hook-enabled push is terminal exit0 in
tritium-calibrated-model-push-20261011, launch invocation
dfb77e4b5bdd4ead8f8b8dd34ae8f944. Remote feat/release-input-admission matches
exactda4; the source checkout remains clean. Push log/exit were archived and
byte-compared. Hosted exact-source CI38116845725 is terminal SUCCESS, as are
wheels/docs/CodeQL/capstone CPU smoke. Full terminal jobs/workflow JSON is
archived. Real-model serve, physical CUDA/ROCm/Metal/Vulkan, fuzz and performance
jobs were skipped; software green is not empirical release clearance.
CLI/HF/Qwen producer migration, all other projections/profile freeze and both
campaigns' migration are not complete. Status remains PROPOSED.
