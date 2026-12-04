# Spill QTEA feedback state without changing its scalar recipe

Status: **PROPOSED implementation candidate**, 2026-10-26. Continues ADR0171;
not GPU fitting, complete out-of-core conversion, performance or release approval.

Add an explicit native seek-backed tensor fit with independent positive logical
RAM and scratch-payload caps. Keep ordinary `fit` and its existing ceiling as the
default. Price the alternative before scans, allocation or scratch access; reject
nonempty scratch rather than overwriting caller data. The caller supplies an empty
private readable/writable/seekable stream and owns exclusive custody and disposal
on success or error. No path selection, hidden file creation, deletion, resumable
checkpoint or durable publication is implied.

Move only the mutable row-major feedback matrix to that stream. Keep group fitting,
saliency, pivot order, full Gram factorization, original weights, column-wide
refinement/residual reductions and owned result in memory. Whole-row column
reductions cannot be independently row-tiled without changing this recipe.
Use one shared scalar sweep with resident and seek-backed storage adapters;
preserve every arithmetic operation and traversal order. Scratch encodes exact
little-endian f32 bits, with bounded row staging and checked exact I/O. Refuse
stream errors, invalid seek positions and nonfinite readback without a fitted
result or fallback. I/O failures may leave private scratch bytes to discard.

The new RAM ceiling conservatively counts newly owned arrays, nested metadata and
temporary scalar staging, excluding borrowed weights/Gram, stream-owned buffers,
allocator overhead, OS page cache and RSS. The separate exact scratch payload is
4*rows*columns. A Cursor exercises the same interface but is not an out-of-core
memory observation. Input/recipe/wire identities remain unchanged only because
the complete fitted result and encoded bytes must match ordinary fitting exactly.
Do not register a new qualified solver or silently select this path in campaigns.

Verify all pinned tensor fixtures and actual file-backed fits for exact fitted and
encoded equality, zero/signed-zero/dead channels, multiple groups and saliency,
budget boundaries before scratch access, nonempty/read/write/seek/truncation errors,
late failures, scratch extent, allocation scope and source immutability. Preserve
failed-stream transactionality and cleanup of test-owned files. Large-model, GPU,
physical-memory, performance, custody and independent release gates stay open.
Rollback removes the additive entrypoint and private adapter, not the wire format.
