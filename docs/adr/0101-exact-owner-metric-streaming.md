# Exact owner metric streaming

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends ADR0094–0095
and ADR0100. Product commit `8284dd0515e9f8cbb531557c9270e1c23e1a87eb`
implements the bounded strip reducer and independent Identity-basis owner path.
Verification status is in `checkpoints/owner-stream-20261014.md`; implementation
does not imply ADR acceptance, qualified profiles or empirical release clearance.

Preserve the complete source-basis owner metric and its existing identity while
streaming its numerical values in bounded row strips. Independent-group fitting
may retain only its required local submatrices, but those solver-local views are
not a block-diagonal replacement for the source metric. Retaining v1 identities
costs full D*D entry evaluation and hashing even when the selected solver reads
only groups. Avoiding that work would require a separately versioned contract.

## Arithmetic and identity

Reuse the actual Gram contribution, canonical sample-segment merge, leading +0,
normalization and owner damping implementations. The dense reducer evaluates an
upper-triangle contribution as `(weight * g[min(i,j)]) * g[max(i,j)]` and copies
it to the lower triangle. Strip execution must preserve this multiplication
order as well as every addition; exchanging factors or rotating score vectors
first can change f64 bits. Public reusable f32 Gram/K-FAC evidence stays unchanged.

Bind every declared window in its original order, including repeats and zero
weights. Reconstruct each owner's actual f64 score across all supported uses;
do not substitute per-use or per-token outer products. Validate the complete
score and every resulting metric entry, including entries not read by the
independent solver. Stream all damped source-basis values in original row-major
order into the unchanged `tritium.owner-window.row-metric.v1` preimage.

Observe the completed row identity during the same fitting pass. The public
`OwnerScoreMetrics::row_metric` remains a dense diagnostic/oracle with actual
full values; never return an empty or partial matrix pretending to be that value.
Private observers may consume a completed digest without requiring a dense
public OwnerRowMetric. Sealed events, inventory IDs and fitted package identities
must remain byte-identical to the original dense execution for the same request.

## Solver admission and bounded storage

Add a private solver-local view distinct from actual block-diagonal covariance.
It must bind the execution group width and full column coverage. Admit it only
for the matching existing JointIndependentGroups profile in Identity basis.
Reject attempts to materialize omitted cross-group entries as zeros or use the
view for feedback, ladder, a different grouping or a basis transform. Those
profiles retain their complete dense metric until an exact coupled adapter is
implemented and separately verified.

Check retained window-score entries, strip/transactional reduction storage and
retained local submatrices before allocating them. All old v1 window, payload,
row, direct logical D*D and output limits remain in force. A private storage
selection may use streaming only when its checked scalar storage fits the existing
bound and improves on the dense scalar bound; otherwise retain the same dense solver
and objective. Never drop observations or change a profile to satisfy a budget.
This is numerical-buffer admission, not complete metadata/source/cache/tape,
allocator, process-RSS or GPU/out-of-core qualification. Explicit disk spooling,
coupled factorization and device fitting remain separate work.

## Verification and rollout

First extract a shared strip-capable reducer without exposing partial matrices
as public InputGram evidence. Compare full and strip results bit-for-bit for
strip widths 1, 3, 13, 32 and full width; ragged tails; canonical segment depths;
repeats and zero weights; signed zero; cancellation; extreme finite f64 scores;
and overflow. Preserve legacy reusable/consuming f32/f64 tests, traces, merge
order, masking and transactional rejection. No duplicated numerical reducer is
acceptable as the streaming implementation or its oracle.

Then connect the actual owner-cache provider and common fitter. Compare complete
source-metric digests, row inventories, original-level trits/scale bits,
canonical logs and packages with the prior installed dense wheel. Exercise real
mixed-use/tied-owner capture, replay, tamper rejection and complete model
conversion. Keep feedback/ladder/basis profiles on their unchanged dense path
and check their prior-wheel parity too. Invalid requests publish no partial
success. Use a declared allocation fixture to demonstrate removal of full D*D
requests and separately measure total live bytes/RSS before broader claims.

Retain old artifacts and dense diagnostic execution for rollback and replay.
Neither this proposal nor local bit parity qualifies an estimator, changes a
default, authenticates official Qwen weights or clears an ADR0033 release gate.
