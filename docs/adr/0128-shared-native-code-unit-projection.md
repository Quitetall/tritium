# Shared native code-unit projection without representation coercion

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0109
and ADR0114–0127; not native alternating-PV lifecycle or release qualification.

Put the discrete code-unit solver in the allocation-free common core. Its native
adapter borrows an exact AdditiveView, a logical row-major unit index, one stored-
basis proposal (one value for D2/B3, four for S34), an optional absolute squared-
change budget and caller-owned candidate trits. Resolve actual offsets/scales
through existing uniform/compact row cursors, including free/tied group and tensor
anchors. Preserve layout, allocation, basis, scales, codec and transport. Missing
planes and all-pruned units stay absent; no full dense matrix or optimizer state
is allocated. The proposal is already in stored coordinates: do not silently
rotate an original-coordinate gradient or claim to compute an owner adjoint.

For dense units enumerate the existing one-to-three-plane ternary tuples in
base-three order, plane zero least significant; zero scales propose zero codes.
For S34 sweep present planes in order, testing the existing four zero positions
and eight sign patterns per plane. Keep the current tuple/pattern on equal loss.
This is conditional exact search for S34, not a global sparse-code optimum.
Accumulate decoded values in f32 plane order and squared errors/deltas in f64.
Reject nonfinite inputs/original decoding, invalid selected S34 structure, bad
indices/lengths/budgets and unsupported capacity before touching candidate output.
Ignore nonfinite trial decodings; they cannot improve finite initial loss. Trust
refusal leaves output unchanged. Accepted calls write only this unit's present
coefficient offsets; the caller initializes the rest of its candidate buffer.
Return actual before/after surrogate, squared movement and changed/trust status.
These are numerical observations, not artifact identities or quality receipts.

Route the existing legacy PV projector through the same solver using only a
stack-sized one-unit adapter with losslessly widened f16 scales. Preserve legacy
selection/trust order, update equations, receipts and TPV1/TPVB1 bytes. This avoids
maintaining another ternary search algorithm while not coercing native tensors
into the legacy uniform/f16 representation. Compare actual public legacy steps
and checkpoint outputs with fixed pre-change vectors, and test native profiles,
compact/pruned geometry, basis labels, exhaustive dense and sparse-search oracles,
ties, bounds, nonfinite failures and zero heap use.

This is a numerical prerequisite, not an enabled native AlternatingPv recipe.
Native code moments, bounded owner-wide atomic P/V steps, exact checkpoints,
journaling/replay/publication, packed/Python backward adapters and all independent
model/hardware/release gates remain owed. Existing scale-only entrypoints still
reject AlternatingPv. Rollback removes this additive interface and restores the
legacy adapter without rewriting prior artifacts, records or checkpoints.

Legacy blockwise compatibility: finite stored moments can still produce a
nonfinite proposal through f32 underflow/overflow. Its prior search selected no
candidate because all loss comparisons were non-improving. Retain that behavior
in the legacy adapter, rather than panicking on the strict core rejection or
silently changing the frozen legacy optimizer. The common native solver continues
to reject nonfinite proposals before output writes. Nonfinite legacy surrogates
are not useful quality evidence and do not grant native recipe admission.
