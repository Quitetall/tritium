# ADR0077 — Device-f32 DeltaNet mixer with owned transactional state

Status: PROPOSED (2026-10-13). Hybrid resident-decoder computation prerequisite.

The existing optional DeltaNet recurrence is exact because its L2 inverses,
sigmoid/decay and gated normalization are computed on the host. It does not
support a fully device-owned language graph. Add a separate explicitly requested
`resident_delta_mixer` computation over already projected QKV/Z/B/A operands,
with owned depthwise-convolution and recurrent double buffers. Preserve the old
exact recurrence/default hybrid path and its numerical gates unchanged.

Geometry binds the existing recurrence layout, causal convolution kernel width
and gated RMSNorm epsilon. Preserved vectors are convolution coefficients,
per-value-lane norm weights, dt bias and A log. Checked context/segment/payload
admission validates the whole plan before allocation. The payload includes both
convolution/recurrent buffers, preserved vectors and maximum-segment workspace;
it excludes allocator/driver/host overhead and projections, so it is not full
model memory or physical VRAM proof.

Stage computes causal convolution/SiLU, grouped query/key L2 normalization
(epsilon1e-6), sigmoid beta, softplus-derived exponential decay, recurrence and
per-head gated RMSNorm on device. It returns the value-width activation before
the output projection. The internal device-operand path reads neither state nor
activations back; the public host operand adapter exists for differential tests
and explicit callers, and does transfer operands/output. Device exp/sqrt are an
explicit device-f32 arithmetic profile, not host bit identity or model quality.

Stage replaces pending state from the committed prefix; all input/extent/finite
checks precede mutation. Failed staging invalidates pending publication and leaves
committed state/cursor and caller output unchanged. Commit swaps both state pairs
without driver work; abort discards staging. Reset clears visibility and causes
the next stage to initialize zeros, without fallible device work. Initial prefill
accepts a bounded positive segment; cached continuation accepts exactly one token,
matching the current Qwen contract. Explicit state readback is diagnostic only.

CUDA kernels consume contiguous active rows, with one convolution lane per channel
and one recurrent block per value head. Every token updates the staged state in
order. No new model parser, model runner or network-crate backend downcast is
introduced. The computation must be used by the same shared resident executor
when its hybrid graph view is extended; completing this primitive alone is not
whole-Qwen residency, MTP support, usable chat acceleration or a release gate.

Verify against the actual existing Qwen35DeltaNet forward/cache (not a hand-coded
surrogate), including unequal key/value widths, GQA groups, kernel1/4, prefill,
continuation, replacement/abort/reset, payload/capacity/finite failures and exact
retry within the selected device profile. Preserve the existing exact device
recurrence test. Real model, physical byte/performance/quality and independent
release qualification remain required; no heavy/cloud fitting is authorized.

## Developer checkpoint — 2026-10-13

Implementation `3c62f4ecddaec58f1385cda24dfd7fbdec3ef687` is published with
normal hooks. Frozen-source invocation `e333f8a0044a4bc79de07858564c6292` finished
controller exit0 at `2026-10-13T21:37:14Z`:392 tests passed, zero failed/ignored,
strict scoped Clippy passed. Actual required RTX4090 checks include32 actual
Qwen module/output/cache comparisons, groups/unequal widths/kernel1/4, softplus
tails, replacement/abort/reset, payload/capacity failures and forced-overflow
rejection with exact retry. The existing exact device recurrence still passes.
Six source files matched frozen and committed-tree hashes. No physical-memory,
performance, model-quality or whole-hybrid residency claim is made.

Full normal prepush passed format/workspace/GPU-feature strict Clippy without
bypass. Publication invocation `57f3cf7518fc4b13aad1ae2f511b1da5` finished
controller exit0 at `2026-10-13T21:43:43Z`, and remote code identity was verified.
Candidate remains PROPOSED; default inference and frozen gates remain unchanged.
[The developer checkpoint](../checkpoints/delta-mixer-20261013.md) records precise
scope, remaining integration and durable source/control/log custody at
`/mnt/4tb/artifacts/Tritium/keep/verification/delta-mixer-20261013/`.
