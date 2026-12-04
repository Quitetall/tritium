# ADR0074 — Bounded shared-stream admission

Status: PROPOSED (2026-10-13). ADR0044 P4/P5 prerequisite, not full residency.

Weight payload admission does not bound the length of a model's language stream
or an individual forward segment. Add `load_with_limits(..., StreamLimits, ...)`
to the existing common loader: validate selected context, segment and logical
host-cache payload bounds from the actual admitted architecture before any
matrix upload or hybrid cache allocation, then enforce them in the common Runner.

`StreamLimits` requires positive `max_context`, `max_segment_tokens` and
`max_host_cache_payload_bytes`. Context cannot exceed source capacity; segment
cannot exceed selected context. No hidden clamp, source-config rewrite or global
environment toggle. Existing `load` keeps compatibility behavior; callers that
need bounded execution select the explicit new contract. Both calls use the
same source preparation/assembly, not a second loader.

Cache planning uses the real graph's attention schedule and declared head widths,
plus both committed/staged host convolution and recurrent arrays for DeltaNet.
Checked arithmetic fails closed. Standard KV caches and hybrid caches are created
with the selected context. Rejected prefill/continuation segments cannot invoke
the graph or advance its committed cursor. Reset retains the selected limits.
The immutable admission view is available on the actual Runner; mutable loaded
architecture snapshots are not execution authority.

These are logical payload bounds, not measured RSS/VRAM or allocator capacity.
Weights, preserved vectors, tokenizer, source decode, scratch/workspaces, optional
device recurrence state, driver/allocator overhead and unverified MTP cache are
not counted as host cache. Their full memory admission remains required for the
final resident executor. Existing model-load evidence does not magically become
a policy-bound full-memory receipt; source/model/package identities are unchanged.

Test the actual public loader on standard and hybrid graphs, file and borrowed
sources: invalid/undersized limits reject before uploads, accepted bounded streams
match compatibility logits, exact boundaries pass, overruns preserve cursor and
output behavior, cancellation keeps its existing precedence, and reset reuses
the limits. Keep legacy numerical and physical backend gates unchanged. No
model fitting, SOTA/performance/memory qualification or public activation is
authorized by this candidate.

## Developer checkpoint — 2026-10-13

Code `ffa412068e410ea541cf731c4a237dd499a2af7c` records the implementation.
The same common source preparation, retained reader and numerical executors are
used by both public loader calls. Prefill checks its extent before allocating
the positions vector. All forward paths enforce the admitted segment/context;
the standard KV metadata and hybrid cache use selected capacity. Reset preserves
admission, and modifying the loaded architecture snapshot cannot enlarge it.

Frozen-source unit `tritium-stream-admission-scoped-20261013`, invocation
`05d218c3f1f440388baa4f876c9f8763`, completed controller exit0 at
`2026-10-13T04:51:00Z`; journal corroborates completion and no process remains.
116 tests passed, zero failed/ignored. Default/tokenizer strict Clippy passed;
CUDA/tokenizer Clippy is compile-only, while actual CUDA tests ran with check-only
unset. The physical bounded standard stream matches CPU logits and rejects a
context overrun; existing DeltaNet/SwiGLU physical checks also passed. Ten source
files matched their hashes before/after and matched the committed tree. Canonical
staged precommit and the normal commit hook passed.

The standard fixture's planned host cache is192 bytes (context4, KV-head1,
actual head-dim6); hybrid is448 (KV128 + host convolution/recurrence320). These
are logical toy-cache calculations, not model RAM/VRAM measurements. Before
freezing the candidate, a fixture lacking its required EOS failed tokenizer
validation and was corrected; this did not bypass the tokenizer contract.

Durable commands/source/logs and all remaining release tracks:
`/mnt/4tb/artifacts/Tritium/keep/verification/stream-admission-20261013/README.md`.
The candidate remains PROPOSED. Existing compatibility callers remain unbounded
by this optional policy; serving/CLI/Python adoption, full shared Weights/resident
Executor, physical memory and all independent v1.1 gates remain open.

Normal full prepush passed pushed-tree formatting, workspace strict Clippy and
all GPU-feature Clippy legs without bypass. Publication unit
`tritium-stream-admission-publish-20261013`, invocation
`2f3742cce49f48e38b8efc5eb42097df`, finished controller exit0 at
`2026-10-13T04:57:33Z`. Remote `feat/release-input-admission` independently
rechecked as `ffa412068e410ea541cf731c4a237dd499a2af7c`. The owned code
worktree is clean; hosted CI and full empirical release approval are not claimed.
