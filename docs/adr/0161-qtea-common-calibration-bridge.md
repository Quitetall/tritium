# Feed QTEA from the existing immutable full-input calibration result

Status: **PROPOSED implementation candidate**,2026-10-24. Continues ADR0160;
not real-model capture evidence, Registered/Certified trust or release acceptance.

Reuse `CalibrationCollector` and the existing finalized-cache collection path.
Add a checked `QteaTensorWorkPlan::from_calibrated` seam over their actual
`CalibratedTensor`, not a parallel Gram reducer, persistence format or caller-supplied
raw matrix labelled as capture. The numeric plan borrows the actual full Gram;
existing masks/weights/ordinals/dyadic reduction/digests remain unchanged.

## Binding and allowed data

The input supplies expected original tensor interpretation, expected source-model
content ID, actual widened-f32 weights, actual immutable calibration and declared
work origin. Require exact tensor name/shape/original precision and source-model
agreement; work owner must equal that expected tensor name. Campaign source ID
remains a different namespace. Origin ordinal/raw-storage digest stay explicitly
caller-declared because CalibrationPlan does not contain or authenticate them.

Require explicitly Full, Matmul, input-only calibration with exactly one matching
full InputGram and no output factor. Reject grouped statistics even when one group
happens to span all columns; reject GatherIdentity and dense/indexed Fisher rather
than silently relabel or discard them. Check actual Gram source/cache/token binding
against the immutable collector plan. Planning/execution then use the existing
native numerical and owner-work constructors and their byte/refusal contracts.

Source/context equality does not prove that caller weights are the checkpoint
identified by those assertions, nor that the cache/tokenizer/corpus is independently
authorized or complete. Source/cache producers and model drivers retain those
obligations. A subset capture is not made complete by this bridge.

Normalization is the common collector's existing Gram divided by selected sample
weight. It is not relabelled as the author's sequence-normalized QTEA capture
recipe. No matrix rescaling, identity/diagonal fallback, rotation or extra fitting
damping is introduced. Native policy/recipe and resulting bytes remain unchanged
when the same actual full Gram is supplied.

## Ownership, admission and verification

No new full Gram or weight copy. The returned work plan borrows immutable
calibration/weights/owner through fitting. Capture admission remains the existing
CalibrationPlan numeric budget; native-fit and fit/export logical ceilings remain
separate. Calibrator/cache/metadata/caller/process residency is not promoted into
physical-memory qualification. Finalized caches may be replayed through the same
collector; no new forward pass is required for this consumption step.

Use this bridge in the real adapter conformance producer. Compare full collector
versus direct reducer/fit bytes and existing IDs, including changed batch/shard
boundaries, masks/weights/ordinals. Test wrong context/name/precision/source/shape,
grouped/gather/output rejection, numerical/codec/logical caps, immutable borrowing
and zero planning heap requests with positive control. Add an actual existing-cache
collect-to-QTEA test, not just a hand-filled Gram. Run separate wire/forward replay
and full relevant default/lint/package/normal-push checks on the exact commit.

The synthesis crate gains only an explicit dependency on the already-used shared
schema crate; no Torch/runtime dependency, new schema/wire or trust/catalog change.
Rollback removes this additive bridge and keeps raw numerical/work paths intact.
All model import/loading, original-source authenticity, quality, physical/backend,
performance, security and human release obligations remain open.
