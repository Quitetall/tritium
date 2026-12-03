# CPU packed additive input adjoint

Status: **PROPOSED implementation candidate**, 2026-10-21. Continues ADR0044,
ADR0110 and the numerical prerequisites of ADR0109. This does not adopt the
pending native refinement child contract or qualify a complete training backend.

Implement `CpuBackend::additive_matmul_input_vjp` on existing opaque CPU semantic
additive handles. It accepts output cotangents, batch, caller-owned columns-wide
row workspace and caller-owned input-adjoint output, matching ADR0110's shape,
empty-batch, accumulation and finite-value policy. Read canonical D2/B3/S34
symbols and exact stored-precision scales directly. Reuse the existing packed
gather row reconstruction by factoring its unchanged stored-basis row loop;
then accumulate output rows and apply the common inverse basis. No decoded-trit
array, dense matrix, hidden transposition or heap scratch is introduced.

This additive CPU entrypoint rejects dense, legacy-packed and foreign handles
before output/workspace mutation; it does not silently execute a fallback. Both
direct and canonical-stream upload handles must work, including compact/pruned
allocation. Check all dimension products and exact lengths before mutation;
zero batch retains but does not touch a columns-wide workspace. Uploaded bytes,
inference capability reports, existing forward/gather arithmetic and wire/recipe
identities stay unchanged. The handle is immutable and may be shared across calls;
the caller owns nonaliasing buffers through Rust borrows.

The alternative of changing the universal backend training trait now would force
all backends to implement a partial training contract before weight/scale/code
adjoints, update semantics and capability reporting are specified. Keep this
explicit CPU prerequisite separate; it can later sit behind that complete seam.
Another alternative, decoding a dense matrix or round-tripping gathered rows
through forward rotation, respectively violates the intended memory constraint
or changes numerical results through an unnecessary transform pair.

Verify through uploaded public handles against ADR0110's unchanged common
reference: admitted laws/groups/planes, each codec, Identity/Hadamard/SignedRht,
ragged rows/tiles, variable and all-pruned counts, multiple/empty batches, stream
uploads, invalid shapes/overflow/handle ownership, immutable payload accounting
and actual no-heap-call observations. Existing forward/gather conformance and
local gates remain required. This is not Python autograd integration, a weight
gradient/STE, owner reduction, native refinement, GPU/other-backend support,
physical memory/performance, model quality or independent release qualification.
Rollback removes the additive entrypoint and tests while retaining existing
artifacts and readers; the factored row implementation can remain if equivalent.
