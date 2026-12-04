# Shared-owner row-score calibration

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends 0060–0062
and 0091; no estimator freeze, quality clearance or public activation is inferred.

One logical tensor owner can be used by both an embedding and an output head.
Collect every actual invocation's input and full downstream output adjoint, then
sum their contributions in canonical owner coordinates **before** forming a
row metric. Separate consumer metrics omit cross-use terms and are not a valid
substitute. Aliases do not duplicate invocations. The first numerical seam
supports ordinary `z = x W^T` and ordinary lookup `h = W[indices]`, without
transposed views, custom backward, embedding padding/frequency/max-norm rules,
parametrizations or an omitted direct loss dependence on W.

For one declared scalar window loss, reconstruct row r as
`g_r = sum_s delta_z[s,r] x[s,:] + sum_(s: index[s]=r) delta_h[s,:]`, across
all uses. The retained observations are CPU f32; multiply and accumulate in
f64, in declared use/sample order. This is the chain rule on supplied values,
not bit-exact equivalence to a framework's f32 reduction order. Validate every
shape, signed index and numerical value, including unused rows, before exposing
the window. Reconstruct only the requested row with admitted D*8 output bytes;
never allocate a V*D owner gradient. A separate observation-byte limit covers
the logical borrowed input/adjoint/index buffers. Neither limit admits metadata,
framework tape, model, allocator overhead, external copies or total RSS.

Expose that numerical implementation once in quantization and a private thin
CPU DLPack adapter for framework callers. No Python gradient reconstruction,
metric reducer, hash domain or fitter is introduced. These observations carry
no source/recipe/consumer-coverage proof; caller-supplied adjoints are not an
audited objective execution. Existing native mixed gather/matmul calibration
continues to reject until the full capture/cache/recorded-fit integration lands.

Name `average_w(a_w g_wr g_wr^T)` an **uncentered empirical window-score
row-block matrix**, with declared nonnegative window weights and denominator.
It retains within-row cross-use/cross-token terms and deliberately drops
inter-row blocks. Window partition and loss reduction are semantic inputs.
Observed-label window scores are not generally Hessian, model Fisher, GGN or
per-token empirical Fisher. Do not reinterpret the old `guided-fisher` string
or token-selection cache as this estimator. Output-loss masks must not discard
upstream occurrences that influence later selected outputs.

The same collector can receive adjoints from output-curvature probes: with
`E[b b^T] = H_output`, `q_r = J_r^T b` gives GGN row blocks in expectation.
Declare the output/loss split, covariance, independent output-block probes,
shared consumer realization, seed/ensemble, sample unit and normalization.
Loss weights enter probe factors through square roots. A deterministic hash-sign
probe alone is a particular sketch, not proof of an unbiased MC estimator.
The lazy tied-owner extension is our derivation from the chain rule and GGN
definition, not an empirical result or a theorem attributed to another tool.
See [primary-source research and proposed conformance checks](../docs/tied-owner-curvature-research-20261014.md).

## Rollout and rollback

1. Shared bounded numerical reconstruction and thin adapter: actual tied Torch
   nonlinear/repeated-call autograd oracles, reinforcement/cancellation cases,
   finite differences, unused-row validation, geometry/index/admission failures.
2. Full owner-use capture: source/catalog coverage, invocation deduplication,
   immutable window/adjoint snapshots, unsupported-semantics rejection, exact
   causal upstream coverage, objective and probe conformance. No head-only fit.
3. Rust-owned versioned estimator/cache/schema bindings with generated
   projections, durable restart/replay, original-source and complete invocation
   inventory identities. Keep legacy caches byte/identity stable. Do not encode
   owner window scores as old per-token K-FAC samples or invent a bootstrap ID.
4. Reuse the common reducers and direct fitter through a structured/lazy
   row-metric seam, recorded metric/fit observations and sealed package replay.
   Bound aggregate retained observations, metric/solver workspaces, spool and
   GPU/out-of-core execution; test numerical/artifact parity or explicitly
   versioned differences. Do not duplicate a reducer merely to accept f64.
5. Actual complete HF language/MTP conversion/reload, quality/performance/RSS
   experiments and independent frozen release gates. Tiny CPU conformance
   cannot clear official Qwen, GPU, SOTA or full-release obligations.

Rollback removes additive adapters/profile selection without changing existing
artifacts, identities, receipts, tolerances or release status. All five stages
remain required; the numerical seam alone does not complete tied calibration.

## Invocation capture candidate

`NativeModulePreparation.capture_owner_window` executes one caller objective
under eager CPU autograd. Bind each selected tensor's actual source observation
and deduplicated exact Linear/Embedding modules; preserve repeated actual calls
in execution order. Dispatch admission rejects unrecognized reads/views or
direct regularizers of selected owner storage, rather than silently ignoring
functional consumers. Only ordinary module operations with their declared
geometry/backward options are supported; concurrent foreign writers and opaque
custom operations are not independently audited by this guard.

Reject padding/frequency-scaled/sparse/max-norm embeddings, overridden forwards,
existing consumer hooks, inference mode, missing/disconnected required consumers,
nonfinite data, changed source/module/context state and exceeded invocation,
sample, observation or context limits. Token context is window context, not
necessarily one token per head sample. Statistical token masks/weights from old
K-FAC capture are not implicitly applied to whole-window scores. Hooks always
clean up; the adapter uses autograd.grad, not parameter-gradient accumulation.
Frozen ordinary consumer outputs may become autograd leaves to expose adjoints;
source parameter flags and gradients stay unchanged by the adapter.

Snapshot admitted input/index/adjoint arrays into immutable Rust-owned windows
through the common numerical implementation. Reconstruct rows without repeated
all-buffer validation or borrowing Python storage after return. Expose original
source/tensor context and actual invocation metadata, but no estimator/cache
identity, persisted recipe, numerical fit or audited coverage receipt. Source
byte re-observation before/after execution detects visible changes; it is not
writer custody. Explicit limits cover logical captured/context bytes and counts,
not peak source/copy overlap, metadata, tapes or process RSS. This additive
ephemeral capture cannot be passed off as NativeModuleCalibration; durable
schema/cache/probe/recorded-fit integration and full release work remain required.
