# Native consumer scale adjoints and owner reduction

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0109,
ADR0110 and ADR0114; not backend/model-quality qualification or release approval.

Put continuous stored-scale adjoints for matmul and embedding in the shared
allocation-free core, behind the existing Matmul/Gather consumer bindings. For
stored `A = W B^T`, matmul uses `Bx` and embedding `B dy`, including signed RHT:
using the inverse basis in either scale adjoint is wrong. Reuse the sealed shared
row/tile cursors for exact free/tied and group/tensor scale ownership. Tied plane
`p` contributes the f32 ratio multiplied from one `p` times; gradients ignore
storage narrowing and floating-point rounding, not differentiate their steps.
Do not change the deployed forward's scale multiplication or accumulation order.

Both operations accumulate into caller-owned f64 stored-scale cotangents, with
one columns-wide f32 basis workspace and no heap or dense owner-gradient matrix.
Matmul accumulation order is batch, row, plane, tile, column; embedding is index
occurrence, plane, tile, column. Trit zero contributes nothing. Products and exact
slice lengths, and every embedding index, are checked before mutation. Empty
uses leave output/workspace untouched but still require the row workspace. As
with existing core references, finite/overflow policy belongs to the caller.
These are continuous scale adjoints, not STEs or code gradients.

Add one common Rust recovery entrypoint accepting an explicitly ordered consumer
list for every selected owner: Matmul activations/output cotangents or embedding
indices/output cotangents. Reduce repeated/tied consumers to one f64 gradient per
stored owner scale, narrow once to f32 with finite checks, then invoke ADR0114's
existing atomic step. The declared window weight is still applied exactly once
there. An empty owner-use list means a zero gradient and still receives the
declared optimizer/decay update, not an implicit skipped optimizer. These arrays
do not authenticate a graph, objective, data identity or complete use inventory.

Preflight all consumer shapes/indices/finite inputs and the schedule before
native scratch allocation. Reuse one maximum-row workspace and one maximum-owner
f64 gradient buffer. Retain f32 owner gradients until the ordinary step. If `S`
is total stored scales, `M` maximum owner scale count and `C` maximum columns,
the conservative logical peak is `max(4S+8M+4C,20S)` bytes, excluding metadata,
allocator capacity, caller inputs and external graphs. Check that against the
existing max-workspace limit before allocation; drop accumulation scratch before
the atomic update. Existing direct-step ledger/checkpoint bytes are unchanged.
No extra optimizer or checkpoint format is introduced.

Test shared adjoints against scale-basis Jacobians and actual forward finite
differences, wrong-basis controls, ragged/pruned allocation, tensor/tied scales,
duplicate indices, repeat reduction and zero-heap probes. Test the recovery seam
against the existing direct-gradient step, restart equivalence, rejection/rollback
and an actual tiny tied-consumer loss improvement. The alternative of dense
logical gradients replicates scale geometry and needlessly expands selected
weights. Packed/native Python adapters, code updates, authenticated objective
replay/evidence and complete child publication remain required. Rollback removes
the additive adjoints/entrypoint without changing existing forward/checkpoints.
