# Present stored-weight adjoints for native P/V refinement

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0115,
ADR0116 and ADR0129; not training, backend, model-quality or release qualification.

Expose allocation-free continuous present-weight VJPs in the shared core and
through immutable packed CPU handles. The differentiated variable is the logical
stored-basis matrix A in y=A B x, not a trit, scale, original-basis matrix or
per-plane coefficient. This is the weight-gradient input of ADR0129's native V
step; the discrete projector and scale adjoints remain separate and unchanged.

Reuse the existing sealed scale-adjoint geometry and row/tile cursors. Output
contains one f64 value per present base-plane coordinate, in compact plane-zero
order, including zero trits. All-pruned tensors have zero outputs; pruned tiles
have none. This is the same coordinate order/count as native P/V code moments.
Code, scale and plane relation values do not enter this derivative. The
continuous derivative ignores floating-point rounding, as do scale VJPs. Codecs and
scale precision do not change the adjoint's meaning or the forward arithmetic.

Matmul accumulates dy*(B x) in batch, row, present-tile, column order. Embedding
accumulates B dy in index-occurrence, present-tile, column order, including repeated
indices. Signed RHT uses the forward basis in both cases, not its inverse.
Caller supplies exactly columns f32 scratch and present-coordinate-count f64
output. All shape/product/index checks precede mutation; empty uses leave both
buffers untouched. No heap, decoded trits, weight read or dense master is needed.
Finite/overflow policy belongs to the caller, matching the core scale VJPs.

The packed adapter uses the same checked geometry for direct/streamed roots and
scale snapshots, validates handle ownership and claimed byte length, and retains
the existing original-root guard for snapshots. It does not authenticate package
lineage, an objective or a complete graph. Existing capability reports do not
become full-training qualification. Python's P/V training guard remains closed.

Verify against independently constructed original-basis matrix Jacobians, wrong
basis controls, repeated uses, ragged/compact/all-pruned layouts, every admitted
law and codec, zero-allocation probes, packed/core parity, snapshot equality and
preflight rejection without buffer mutation. Later work must add immutable
changed-code packed snapshots and atomic consumer reduction/journal staging,
then the Python P/V controller and objective/data/teacher evidence. The rejected
alternative is a dense logical gradient or per-plane STE that duplicates or
changes ADR0129's coordinate semantics. Rollback removes the additive APIs and
adapters; no wire, checkpoint, deployed forward or existing scale API changes.
