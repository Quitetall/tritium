# ADR0078 — One resident loop for standard and hybrid language graphs

Status: PROPOSED (2026-10-13). Extends ADR0076/0077 under ADR0044 P4/P5.

Extend the existing runtime graph view with explicit standard/hybrid layer
variants and graph numerical semantics. Keep one backend factory, one common
Runner and one CUDA embedding/mixer/MLP/final-logit loop. Hybrid nodes carry either
actual full-attention or DeltaNet bindings, never dummy attention projections.
This evolves the proposed Rust compilation interface before stable release;
all in-repository callers migrate together. Artifact formats/identities and
default host/legacy arithmetic are unchanged.

Qwen uses one-plus-weight decoder/QK normalization, per-head interleaved fused
query/sigmoid gate, and fp32 partial NeoX RoPE tables. Standard graphs retain
direct norms and their f64 full-rotation table construction. Delta nodes consume
already admitted shared projections and reuse ADR0077's device computation/state.
Shared scratch is sized from actual nodes, reused sequentially, and transforms
only active prefixes; no per-layer host activation/state transfer is introduced.

Validate all ownership, geometry, coefficients, required numerical settings,
checked allocation bounds and the complete device payload plan before allocation.
Count retained MTP matrix handles without pretending the drafter is executed or
qualified. Preserve its unverified status and target identity. MTP execution,
MoE, batching/tree support and full physical-memory admission remain required.

Every mixer stages from its committed prefix. Publish all attention cursors and
both recurrent state pairs only after finite final-logit readback and cancellation
preflight; error/cancellation abort every pending recurrence. Cached hybrid
continuation with any DeltaNet remains one token. Reset retains capacity and
clears visibility, not secure memory. Explicit opt-in remains mandatory; requested
unsupported graphs must error, not silently run a partial/host graph.

Test the actual public loader on mixed schedules, dense/native additive codecs
and bases, partial rotation/gating/norms, prefix continuation/reset, early/late
cancel and failure/retry, exact payload limits and lease release. Existing exact
host/Qwen/MTP/matrix/basis/legacy decode gates remain unchanged. These developer
checks cannot establish official Qwen quality, throughput, physical-byte savings,
SOTA, independent release clearance or public activation.

## Developer checkpoint — 2026-10-13

Code `6a87745e04fb5e08b5eb4f9f0a06fb32f9d83673` connects actual hybrid language
bindings to the same resident CUDA loop. Frozen verifier invocation
`3d2ceb644a174e54964d9dd6e58d040d` finished exit0 at22:21:07Z:394 tests passed,
zero failed/ignored. New public-loader tests make120 host comparisons across20
small dense/packed/rotated/per-tile mixed-cadence graphs, and cover cancellation,
head-overflow rollback/exact retry, limits, logical payload and lease release.
Existing160 standard comparisons, exact basis/DeltaNet, host and MTP gates pass.

Nineteen source files match frozen/commit-tree hashes. Normal hooks and full
pre-push passed without bypass; publication invocation
`ef33036e5b464a83aa4ec39a5682d1c0` finished exit0 at22:23:41Z with exact remote
verification. Candidate remains PROPOSED. The
[checkpoint](../checkpoints/hybrid-resident-20261013.md) records scope, source/
terminal custody and all remaining release work. No real-model throughput,
physical-memory, model-quality, serving adoption or MTP execution is qualified.
