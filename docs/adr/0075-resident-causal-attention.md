# ADR0075 — Transactional backend-owned causal attention

Status: PROPOSED (2026-10-13). ADR0044 P4/P5 implementation prerequisite.

The common host executor now owns one weights aggregate, but standard and hybrid
full attention still retain their KV streams on the host. Add an optional
`TernaryBackend::resident_attention(AttentionGeometry, AttentionLimits)` factory
and a small `ResidentAttention` interface. A returned executor owns its stream,
functions, KV storage and bounded workspace; it remains usable after the factory
backend is dropped and needs no concrete-backend downcast from the network crate.

Geometry declares query heads, KV heads and head width. Limits declare context,
maximum segment tokens and maximum owned device payload bytes. Validate positive
dimensions, whole GQA groups, checked byte arithmetic and payload admission before
allocation. `None` means unsupported geometry/backend, never an allocation error
or a successful host fallback. The initial CUDA implementation supports head
widths through 1024 and a flattened u32 query-head launch extent.

Stage accepts contiguous post-normalization/post-RoPE Q/K/V rows, their explicit
finite score scale, and an output buffer. New keys/values occupy only the tail
after the committed cursor. All shape, capacity and finite-input checks precede
writes. A stage replaces any abandoned stage; errors invalidate staging without
changing the committed prefix, cursor or caller output. Output is copied only
after successful execution and finite readback. Commit publishes the pending
cursor without allocation or driver work. Abort discards that cursor; reset
sets the visible length to zero without scrubbing the inaccessible allocation.
Callers must abort on cancellation and commit only after the whole graph succeeds.

CUDA uses a causal online softmax kernel: one block per query/head, cooperative
dot reduction and value lanes, with O(head width) shared scratch rather than a
query-by-context score matrix. KV never has an ordinary-path host shadow or
readback. The public host operand adapter does transfer Q/K/V and output; an
internal device operand implementation is retained for the future whole-graph
executor. This is device-f32 arithmetic, not bit-identical host softmax: its
parallel reduction and expf require explicit opt-in by invoking this factory.
Existing host dispatch, exact matrix/basis gates and legacy resident kernels
remain unchanged. No automatic model dispatch is enabled by this candidate.

Payload accounting covers two full KV arrays plus fixed maximum-segment Q/K/V
and output workspace. It excludes allocator/driver overhead, weights and other
graph storage, so it is not a physical-memory or model-admission receipt.
Tests must compare actual CUDA prefill and cached segments with the existing host
GQA oracle, exercise GQA mapping and ragged head widths, abandoned/replaced stages,
invalid inputs, capacity, reset and backend lifetime. Checked geometry tests run
without CUDA. No SOTA, throughput, whole-model residency, release qualification
or public activation follows from these software checks.

Remaining integration is mandatory: common standard/hybrid GPU executor,
device-resident projections/norm/RoPE/MLP/logits, graph-wide transactional commit,
MTP/batching/tree verification and physical-byte/performance/quality gates.

## Developer checkpoint — 2026-10-13

Code `a56057b6248907d90c4d876044b4095f120a1a94` implements this candidate.
Frozen-source verification invocation `92a955dda3684d3d9da576c6edf8b16a`
finished controller exit0 at `2026-10-13T06:18:34Z`:243 tests passed, zero
failed/ignored, strict scoped Clippy passed. Required actual RTX4090 tests
include148 counted host/GPU comparisons, GQA and ragged head widths through1024,
contexts through257, zero/negative/peaked scales, abort/replacement/retry/reset,
capacity/budget/finite-input rejection and use after dropping the factory backend.
Fixture tolerance is absolute3e-5 plus relative3e-5, not a model-quality bound.
Six source files matched frozen and committed-tree hashes. Existing physical
DeltaNet, SwiGLU and shared-loader tests also passed; no throughput measurement
or whole-model graph dispatch is claimed.

Canonical staged and normal commit hooks passed. Full normal prepush passed
formatting, workspace and GPU-feature strict Clippy; publication invocation
`bc48588462464df09d526965e8d39666` finished controller exit0 at
`2026-10-13T06:23:13Z`, and the public branch remote was verified at the code
commit above. The candidate remains PROPOSED; no frozen release gate was changed.
Durable source/control/log custody, exact commands and the full remaining scope
are in [the developer checkpoint](../checkpoints/resident-attention-20261013.md)
and `/mnt/4tb/artifacts/Tritium/keep/verification/resident-attention-20261013/`.
