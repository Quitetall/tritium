# Public owner calibration phases

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends ADR0097.

Expose actual owner-window fitting through the ordinary Python phase functions
without converting owner scores into legacy diagonal, K-FAC or Fisher receipts.
The shared Rust cache, plan compiler, model engine and packed loader remain the
only numerical and artifact implementations. Explicit research options are not
qualified compact or near-lossless deployment profiles.

`prepare(model, config, inplace=..., native_options=...)` opts a live PTQ module
into the existing NativeModulePreparation observation. Native options are exactly
the existing actions, levels, source/storage limits, work directory, assets and
optional architecture. Normal preparation still returns PreparedModel; native
preparation returns its existing distinct type. TernaryConfig selects module
coverage; explicit native actions/levels govern fitting. target_bpw is rejected
rather than silently approximated. QAT, local-directory preparation, unknown
native options and omitted ownership choices cannot enter this route.

`OwnerCalibrationRecipe` freezes declared objective bytes, ordered window weights
and the existing capture/fit options. Numeric dictionaries returned to callers
are detached copies. It is an orchestration value, not a new serialized schema,
content-hash domain, estimator identity, immutable callback or qualification.
`calibrate(source, windows, objective=..., owner_recipe=...)` requires a bounded
list/tuple of actual windows matching those weights. Arbitrary iterators are
rejected before execution. Each objective runs through the existing actual eager
CPU owner collector. Aggregate retained numerical payload is admitted between
windows; source/context/graph mutation detection and hook/gradient cleanup remain
the collector's responsibility. No Torch tape or complete-process RSS bound is
claimed by these payload limits.

Return NativeOwnerCalibration, a distinct immutable runtime carrier of the
source, ordered actual native caches and recipe. Existing per-window native
save/open can reconstruct it without a second aggregate cache format. The
ordered cache identities and fitting semantics enter the actual Rust model plan
and evidence log at conversion. Independently frozen qualified probe recipes,
immutable writer custody and an aggregate on-disk resume interface remain open.

`convert(source, calibration, output_dir=..., run_id=...)` requires that native
preparation's owner calibration. It rejects legacy package/campaign, packing,
work-directory and fitter arguments rather than ignoring them. Convert options
come from the frozen recipe. Existing complete source/cache checks, native
no-clobber publication and cleanup warnings are reused. The result remains the
ordinary NativeModelConversion; no wrapper result or alternate fit log is added.
Legacy prepare/calibrate/convert calls, receipt classes and default meanings
remain unchanged. Owner options supplied with a legacy preparation fail closed.

`inspect(native_source)` verifies actual source observation and returns its
existing selected-owner coverage. `load(result)` verifies a typed native result;
`load(result_or_directory, model=shell, level=..., load_run_id=..., inplace=...)`
uses the same native packed shell loader. Explicit model/level/load identity and
ownership are required for native execution; legacy device/profile arguments
cannot silently select another path. Native export and one-call quantize/profile
migration remain separate work, not implied by this phase integration.

Exercise real tied Embedding/Linear ownership across F16/BF16/F32, per-window
cache reopen and byte-identical replay, option immutability, source/asset and
phase conflicts, admission before callbacks, and actual tiny HF loss, packed
reload, logits and greedy generation. Preserve old frontend suites and normal
local gates. These checks prove the exercised software paths, not Qwen quality,
physical memory/performance, physical GPU/browser/distributed coverage or any
ADR0033 release clearance. Rollback removes additive phase dispatch and carrier
types without rewriting native artifacts or interpreting them as legacy evidence.
