# ADR 0057 — Recorded direct-fit observations

Status: **PROPOSED** (implementation candidate, 2026-10-10)

- Decider: Brian Lam; no owner acceptance or profile freeze recorded.
- Implements ADR0044 D5/D11/D12, following ADR0054/0056 candidates.

## Decision candidate

The production per-tensor controller gains a recorded entrypoint, not another
solver. It checks the evidence context before fitting, calls `fit_direct_levels`
unchanged, hashes the actual original inputs and validated outputs, then records
one registered `tritium.quantize.direct_levels_fitted@1` observation. No successful
observation or returned fit escapes on fitting, hashing or recording failure.

Rust owns `FitInputDigest`, `DirectFitMetric`, `DirectFitOutput` and
`DirectLevelsFitted`; JSON Schema is generated. The observation binds the tensor
name, full typed plan, actual Rayon pool size, original row-major f32 input bits,
explicit identity metric or original row-major f64 Gram bits, and every returned
level's name/count and existing additive semantic digest. No full weights or Gram
are copied into the log. The recorder uses the existing JCS envelope/hash chain.

Candidate input digest profiles use BLAKE3 `new_derive_key`. For context
`tritium.quantize.source-f32.v1`, hash rows and cols as u64 little endian, then
each original IEEE f32 bit pattern as u32 little endian. For context
`tritium.quantize.input-gram-f64.v1`, hash cols as u64 little endian, then each
original IEEE f64 bit pattern as u64 little endian. Exact lengths and finite
inputs have already passed the existing controller. Signed zero is preserved.
These are distinct from stored BlobId, semantic additive tensor digest, HF model
identity, source-file digest, package identity and calibration dataset identity.
In particular, widened f32 inputs never claim original BF16/safetensors identity.
Identity metric and an explicitly supplied identity Gram have distinct ancestry.

The immutable receipt view folds over recorded envelopes. Replay rechecks chains,
run root, event version and strict typed payload, plus tensor/level names, output
count and correspondence to the typed plan. Replay does not independently verify
source/output truth or rerun the solver. CLI evidence verify/view use the same
fold for recognized events; unknown event schemas remain a separate registry
obligation. No separate handwritten receipt/wire vocabulary is introduced.
Views normalize the payload to its actual JCS wire representation: transient
serde float/integer distinctions (such as 1000000.0 versus 1000000) must not make
recorded and replayed views unequal. This does not change the hashed meaning or
source/Gram bit digests, nor alter any numerical fitter option.

## Claim boundary and next steps

This is a per-tensor observation, not a completed model conversion. It does not
assign `LevelFit::Direct`, invent a completed-run evidence reference, write a
model package, or clear recipe/model-quality/performance/memory/release gates.
The model QuantPlan/WeightSource/TensorSink engine must bind exact stored source
dtype/content, assets, complete inventory and outputs; seal the actual log; write
and verify the `.trit` package; and attach its real run/span/root references.
Streaming/shards/dedup, common feedback/calibration/allocator and thin CLI/HF/Qwen
entrypoints remain required by ADR0044. Current logical limits are not total RSS.

## Verification and rollback

Exercise the recorded entrypoint against the unchanged production controller;
verify source/Gram/plan/output changes alter actual observations, fixed runs
replay identically, original inputs remain unchanged, and invalid registration,
context, source and fit produce no success. Reject tampered roots, unsupported
versions, unknown payload fields and structurally mismatched plan/output lists.
Run generated projection drift, narrow tests and canonical gates on the committed
tree. Do not change numerical goldens or tolerance. Rollback removes only this
additive candidate and its projections; immutable logs/legacy APIs stay intact.
