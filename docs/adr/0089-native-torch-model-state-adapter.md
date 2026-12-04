# Native Torch model state adapter

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends candidate
ADR 0088 and accepted ADR 0044's shared engine direction; no owner freeze,
empirical acceptance or public activation is inferred.

Provide an opt-in `tritium.torch.convert_native_module` adapter from an existing
PTQ PreparedModel to the same Rust QuantPlan/Engine/publication path used by CLI
and abi3 Python. Caller-supplied existing DirectFitPlan/metric actions explicitly
select the native numerical profile for every selected tensor owner; old phased
PTQ/QAT lineages and their algorithm identities are unchanged. The adapter is
not a Python fitter and cannot reinterpret an old diagonal calibration receipt
as a native bound calibration cache.

Inventory the complete persistent Torch state and exact storage aliases before
copying payloads. Positive-shaped F16/BF16/F32 owners become native source
tensors: selected weights Fit, every other such owner KeepDense. Preserve all
remaining admitted safetensors state, including scalar/integer/boolean/empty
buffers, in an explicitly named original-state asset. A bounded state catalog
asset records every owner, alias, dtype, shape and disposition, configuration
and source coverage. Both assets participate in the existing package's observed
SourceId and exact asset/log binding; they are not executable tensors silently
admitted by an unsupported native backend. No new tensor storage tag, model
format, receipt schema or complete-model flag is introduced.

Exact aliases share one owner. Nonidentical views sharing storage, unsupported
non-tensor/custom/sparse/quantized/meta state, conflicting slot interpretations,
changed prepared parameter coverage, action/target disagreement and excessive
declared byte limits fail before payload copying. The official safetensors
writer owns its format; no Python header/reader is copied. Temporary original
source files live only inside the caller's existing work directory and are
removed on success or error; post-publication cleanup faults are explicit
warnings on the successful native result. Caller assets and published outputs
are preserved. The initial state dtype profile admits F16/BF16/F32/F64,
I8/I16/I32/I64, U8 and bool; other dtypes fail before copying. Original
config/tokenizer assets remain required by the existing native plan. Explicit
actions do not silently implement an old target_bpw request.

The initial adapter retains framework/safetensors copy costs and bounds logical
source/asset bytes, not aggregate RSS or immutable concurrent-writer custody.
Native plan validation precedes source payload IO. The readonly native result
can verify its package/log and read bounded preserved tensors/assets. This
closes source/preserved-state packaging, not fresh-shell application, native
packed Torch/HF execution, calibrated phase migration or whole-model release
qualification. Those steps must consume the catalog strictly and prove aliases,
output/export/reload parity and no dense selected-weight shadows before promotion.

Test actual Torch models with tied selected weights, tied preserved state,
biases/norms, original F16/BF16/F32 bits, scalar/integer/boolean/empty buffers,
asset identity, distinct source/metric/profile errors and temporary-file cleanup.
Reject stale aliases and overlap before writes. Retain the legacy PTQ/QAT and
native file conversion tests. Rejected alternatives are silently dropping state,
copying dense selected weights into preservation assets, or relabeling matrix-only
artifacts as complete models. Rollback removes only this additive adapter; it
does not rewrite existing artifacts, receipts or numerical defaults.

The normal pushed-tree hook and canonical tiers additionally mirror the existing
CI public-API projection drift check. This changes its local execution placement,
not the frozen compatibility criterion. Regenerate through the owning generator,
never hand-edit the report. A real-Git fixture with the actual generator must
reject stale pushed exports while preserving an unrelated origin HEAD/index.
