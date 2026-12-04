# Native Torch calibration phases

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends candidates
0060–0062 and 0088–0090; no owner freeze or empirical acceptance is inferred.

Expose source observation and immutable cache capture through thin abi3 adapters
to the existing Engine/ObservedWeightSource/CalibrationCacheBuilder. Native
observations derive complete source identity from actual stored tensors/assets;
cache builders inherit that identity and exact tensor interpretation, and check
the original tokenizer bytes. DLPack transports actual CPU buffers. Rust owns
cache identities, transport, reducers, row-specific metrics and fitting. No
Python hash domain, fitter, cache reader or second neural forward is introduced.

Add explicit native prepare, calibrate and calibrated-convert Torch adapters,
alongside the unchanged legacy diagonal lifecycle. Reuse the existing complete
state source compiler and native packed loader. Preparation and later phases
re-observe actual source content; conversion uses CalibratedQuantPlan and its
separate registered lifecycle. Never reinterpret a legacy diagonal receipt,
invent a bootstrap cache identity or ignore a requested raw Gram. Persist actual
caches through their existing .trit transport for strict restart/reopen.

The Torch capture adapter executes caller-supplied objectives once per declared
token window, captures selected Linear inputs/outputs at actual eager hooks,
and obtains output gradients through autograd.grad without accumulating source
parameter gradients. Each required consumer must execute with matching sample
geometry and participate in the loss. Source state and graph contracts are
checked before and after capture; all hooks are removed on errors. Objective
bytes declare a recipe but are not independent proof of its execution. Capture
observations are not quality, performance, physical-memory or release receipts.

The first adapter supports compatible CPU Linear consumers, including multiple
Matmul aliases of one owner, and explicit full/grouped Gram plus actual dense
Fisher or declared input-only capture. Mixed gather/matmul roles and arbitrary
architectures remain unresolved requirements, not silently dropped coverage.
Gather/indexed support in the shared engine remains available to expert callers.
Cache/sample/window/numerical/package/aggregate logical limits stay explicit;
framework tapes, source copies, owned caches and full RSS remain separate.
Optional per-window `calibration_weights` and `calibration_mask` explicitly
select statistical weighting/filtering, shared by every consumer of that token
window. They do not change the objective or imply attention-mask selection.
Weights are finite nonnegative CPU floating tensors, widened to f64; masks are
CPU bool tensors, encoded as native 0/1 bytes. Exact input_ids shape is required;
no broadcasting or selection inference is permitted. Missing selection remains
unit/true with unchanged cache identities/bytes. Masked numerical data still
requires validation. Snapshot token/selection context before objective execution
and reject visible content/shape/dtype changes afterward; this is not concurrent
writer custody or independent recipe proof. Cache reopen applies the remaining
aggregate payload allowance through the shared decoder before decoded payload
copies, while physical input/package and full-RSS limits remain separate.
Source-plan JSON is capped at 1 MiB. Preparation binds
relative work/asset paths at creation but retains a live framework source rather
than a durable immutable snapshot; immutable writer custody remains open.

Validate real objective execution, source/asset/config changes, missing or
disconnected consumers, token/shape/gradient/budget failures, cache corruption,
restart, no-clobber publication, hook/gradient cleanup, sealed calibrated replay,
complete preserved state, native packed outputs and generation. Preserve old
direct/diagonal/QAT fixtures. Rollback removes these additive adapters without
rewriting immutable artifacts or weakening any release gate. Full calibrated
HF/language/MTP coverage, immutable source custody, structured metrics, GPU/
out-of-core, backend/distributed and empirical gates remain required.
