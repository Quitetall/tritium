# ADR0069 — Common runner serving and one portable streaming loop

Status: PROPOSED (implementation candidate, 2026-10-12)

Implements ADR0068 / plan0055 P6 prerequisites; not P4/P5/P6 qualification.

## Decision

The existing public RunnerGenerator becomes one serving interface with private
common-Runner and transitional legacy-numerical adapters. Preserve its legacy
constructor/builders and native speculative/tree behavior. Add from_runner for
the actual common loaded Runner. No parallel public typed/Qwen serving generator
is introduced. Legacy internals remain temporarily for existing CUDA tree/batch
interfaces until backend-owned resident migration; they are not the final design.

Extract one plain token streaming loop for standard, legacy Qwen and common
graphs, retaining per-step greedy/top-k/top-p seeds, emitted EOS, logprobs,
finish reasons, context clamping and callback cancellation. Numerical forward
operations stay in their owning runner; no copied attention/DeltaNet/kernels.
Expose consuming Qwen text output into_last_logits to transfer its logits buffer
without a per-token vocabulary-sized copy. It discards the consumed hidden-state
view and grants no MTP authority. Common generation resets per request and
retires its cache on cancellation, callback stop or backend error. Validate all
prompt IDs/context before work. Pre-cancellation skips validation and inference.
Unavailable common tree/model-draft/batching routes remain NotEnabled and
Unsupported, not fabricated capabilities. Legacy-only model draft attached to
a common adapter fails before generation rather than being silently ignored.

## Actual server entrypoint

Add --typed <load-json>, FileConfig.typed and TRITIUM_TYPED, mutually exclusive
with --model/--converted/--bundle. Load JSON is a bounded regular file (16KiB),
deny_unknown_fields, with mandatory path, explicit level, positive source,
manifest, directory, config, encoded tensor, logical decoded tensor and backend
payload limits, and explicit native_only boolean. Reject malformed options/caps
before backend init, including raw-token/spec/draft/batch/KV-pool combinations.
Require loopback bind for this unqualified candidate route. Read the actual
retained source via tritium_nn::load, real tokenizer, actual load recorder and
backend policy; transfer its Runner into the existing generator/worker/router.
Print only the bounded initial ModelLoaded observation, not weights/full logs.
Use explicit QwenIm template for admitted qwen3_5, otherwise existing Concat;
arbitrary template/HF ecosystem migration remains open.

The candidate uses existing governed compatibility serving with no
ProductionReadiness/StartupReceiptV1. Do not reinterpret its ModelLoaded view as
schema-v3 SALT production admission or official source/quality evidence. Strict
bundle startup/self-test/public authority contracts stay unchanged. Existing
compatibility health/ready signals mean worker liveness, not public release
qualification. Full typed production custody/readiness admission is still owed.

## Verification and rollback

Exercise actual common standard/hybrid dense/additive fixture generation through
the shared streaming interface and actual HTTP/SSE router. Test deterministic
sampling/logprobs/EOS/length, repeat requests, callback/query cancellation,
invalid prompts and denied optional operations; CLI/config source conflicts,
limits, loopback and failed source admission. Run existing serve default/runtime
and NN suites; native CUDA checks are compile-only unless physical runs occur.
Rollback removes the typed source and common adapter while preserving original
bundle gates/artifacts and restoring the old generator name/loop.

Remaining: backend-owned resident executors, batch/paged KV/tree/verified MTP,
one final weights/graph type, all thin-surface and real-artifact migrations,
legacy deletion, typed full-memory/capacity/concurrency and production readiness,
official Qwen quality/runtime/reproduction and every original v1.1 gate.

## Implementation checkpoint — 2026-10-12

Code candidate `a8cb144b1f83e09febbe73110f3a0e13e560347c` implements the actual
common RunnerGenerator path and bounded typed binary source, preserves private
legacy resident/spec/tree compatibility, and replaces three plain streaming
loops with one policy. Strict schema-v3 production authority is unchanged.

Frozen scoped checks: 410 tests passed, zero failed/ignored in selected compiled
targets; serve default/runtime and relevant NN suites, strict Clippy, docs,
canonical precommit, fmt/diff and before/after source guards passed. A
toolkit-free CUDA Rust compile check passed; this is not physical GPU evidence.
Feature-gated real e2e/native batch runners were not exercised. Tiny real
standard/hybrid × dense/additive graphs execute seeded sampling/cancellation/
recovery, matching buffered/SSE router output, and all four actual built-binary
socket chat cases return HTTP200 with unqualified compatibility readiness.
No official 27B coherence, quality, performance, memory or release claim follows.

Evidence is retained at
`/home/brianklam/Projects/Tritium/archive/verification/common-serving-wip-20261012/`
(frozen source/hash, controller/log, exact terminal invocation/resource join and
scope README). The owned code worktree is clean after the normal hooked commit;
code publication still requires full applicable verification. Research
checkpoint publication is separate and grants no bypass or owner approval.
All remaining obligations above remain unchanged; the full goal is active.
