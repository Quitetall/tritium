# Shared additive input adjoint

Status: **PROPOSED implementation candidate**, 2026-10-21. Continues ADR0044
and the independent numerical prerequisite of ADR0109; this is not owner
acceptance of the native refinement child contract or a training capability claim.

The common core already defines forward matmul and original-coordinate gather
over validated additive views, but lacks the input adjoint needed to propagate
loss through a native selected owner. Put this reference in the same core, not
in a second Python numerical implementation or an unlabelled dense fallback.
Its interface takes an existing matmul-bound view, batched output cotangents,
one caller-owned row workspace and caller-owned input-adjoint output. It neither
allocates nor retains a dense matrix; the semantic view itself contains decoded
trits, so this alone is not a packed backend implementation.

For stored matrix `A = W B^T` and forward `y = A B x`, compute the adjoint as
`dx = B^T A^T dy`. Reuse exact admitted scale-law/allocation interpretation by
decoding one stored-basis row through AdditiveView, accumulate output rows in
ascending order with ordinary f32 multiply/add, then apply the existing inverse
basis once per input vector. SignedRht is generally not self-inverse: applying
its forward transform in backward is wrong. This is the mathematical linear
operator adjoint evaluated with the stated floating-point order, not a derivative
of floating-point rounding, a scale/code gradient, an STE or a hard-code update.

Check all dimension products and exact slice lengths before mutating either
output/workspace. A zero batch accepts empty cotangents/output and still requires
a columns-wide row workspace, which remains untouched. As with existing forward
reference math, finite-input/overflow policy belongs to the caller. No new scale
law/precision/plane count is admitted; existing validated uniform and compact
per-tile views, including all-pruned tensors, are the test surface. Consumer
markers prevent passing a gather binding into this matmul adjoint.

Verify the interface against original-coordinate rows, the real forward
inner-product identity and finite differences, including non-self-inverse signed
rotation, ragged groups/tiles, varied counts, pruning, empty batches and rejection
before mutation. Keep the core allocation-free/no_std. Frozen backend vectors,
packed kernels, native autograd and owner reduction, scale/code refinement,
ancestry/publication, physical memory/performance and independent release gates
remain separate obligations. This additive reference leaves forward results,
formats, identities, numerical recipes and existing capability reports unchanged.

The alternative of transposing/materializing an entire dense matrix is simpler
for a caller but defeats the intended weight-memory bound and replicates basis
semantics across surfaces. A new backend-training trait is premature here: the
reference establishes numerical ground truth without claiming a native kernel
or forcing an interface on all backends before the complete training contract.
Rollback removes the additive reference/export/tests without rewriting artifacts.
