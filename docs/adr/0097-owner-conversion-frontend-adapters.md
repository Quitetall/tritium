# Owner conversion through Python and CLI adapters

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends ADR0096
without widening old K-FAC, plain-plan or public phased-conversion meanings.

Actual captured owner windows must reach the shared model engine before the
research frontend can use their fitted models. Add explicit owner adapters,
rather than another fitter or an implicit interpretation of legacy calibration.

Expose `convert_owner_model_plan` in the native Python extension. It consumes a
strict OwnerQuantPlan, original safetensors shards/assets and canonical lower-hex
identity-addressed owner cache paths. Mixed plans may also supply legacy cache
and explicit raw-Gram paths. Reuse the old conversion receiver's source reader,
engine, no-clobber sink and immutable result assembly. The old bool-calibrated
entrypoint and its defaults keep their meanings.

Add an observed-source `owner_plan_json` compiler. It binds actual native cache
handles to the complete observed original inventory and tokenizer, preserves
dense state and transforms each selected Identity fit into a distinct OwnerFit.
Require complete selected owner coverage, ordered window weights, common cache
context within each owner, explicit metric/row/cache/package bounds and bounded
input/output plan JSON. Reject unsupported actions, missing/extra owners and
foreign sources; never turn missing calibration into plain fitting.

`tritium.torch.convert_owner_native_module` accepts an actual native preparation
and bounded lists/tuples of durable NativeOwnerWindowCapture objects and weights.
Freeze their order and reject bad aggregate admission before publication. Use
the existing actual-source compiler, export distinct immutable caches once,
and call the native owner receiver. Repeated cache identities remain repeated
observations without cloned numerical payloads. Verify published artifacts
through the ordinary NativeModelConversion and load_native_module interfaces,
preserving tied Embedding/Linear ownership and exact original dense state.

Temporary source/cache outputs are owned and cleaned on success or failure.
Cleanup after successful publication becomes an explicit result warning rather
than a false failed conversion. Original model state and caller-owned captures
are not changed. This path still snapshots complete source state and overlaps
in-memory caches, package encoding and file-backed decode; it is not bounded
whole-process RSS, immutable writer custody, spool/mmap or GPU fitting.

Both `tritium convert` and `tritium quantize` accept mutually exclusive
`--owner-plan`, with repeated `--owner-cache TENSOR=LOWER_HEX_CACHE_ID=PATH`.
Reject duplicate bindings, malformed identities, conflicts with old plan or
original-captured salience modes, and incomplete caches. Both commands call the
same OwnerQuantPlan engine; no CLI-local fitting or receipt construction.

Test actual tied Torch and tiny HF scalar objectives through fitting, cold
package loading and generation, source precisions, ordered repeated windows,
mixed CLI fit classes, old-path byte compatibility, admission/corruption/source
mutation/cleanup and no-clobber failures. These tests establish the exercised
integration, not qualified probe recipes, full language/MTP quality or release
clearance. Public prepare/calibrate/convert recipe migration, qualified profiles,
structured/lazy metrics and all independent ADR0033 release gates remain open.

Rollback removes these additive adapters. It never rewrites already published
owner artifacts or relabels their evidence as old plain/K-FAC records.
