# 0053 — Measured observability witnesses

Status: **PROPOSED — human adoption pending** (2026-10-10)

## Context

ADR 0033 prohibits copied counters as installed observability qualification.
The v1 producer supplies process memory=4096, decode latency=3.5 and teacher
KL=0.125 literally, and its portable validator requires those exact values.
Three retained real local/hosted/source-free v1 receipts reproduce admission
of these samples. They establish adapter I/O, not measured runtime, residency
or teacher/student quality. Historical receipts must not be rewritten.

## Proposed decision

Migrate release admission to `tritium.installed-observability.v2`, with a
source/release/wheel/run-bound, retained numerical measurement witness.

- Keep the existing fixed tied 4x2 CPU QAT fixture and all histogram, gradient,
  scale, saturation, physical-code-byte, inventory and adapter byte checks.
- Measure **CPU forward latency**, not LLM decode: five warmups, 31 synchronous
  forward intervals from `perf_counter_ns`, median elapsed nanoseconds / 1e6.
  Retain every start/end and prove each timed result equals the frozen student
  result. Use `runtime/forward_ms`; do not relabel it as full-model decoding.
- Measure **whole-process current RSS** after inference, before telemetry:
  Linux `/proc/self/statm` resident pages times `SC_PAGE_SIZE`. Retain the raw
  kernel record and page size. This includes framework/allocator memory and
  is neither model-only packed bytes nor peak/GPU memory. Unsupported platforms
  remain UNKNOWN; do not substitute `ru_maxrss` under the same metric name.
- Compute **KL(teacher || student)** at temperature 1, mean over fixture rows,
  using float64 log-softmax of actual float32 output logits. The teacher uses
  the exact dense fixture weights; the student executes the actual hard QAT
  forward. Retain input, teacher and hard-projection weights and both outputs.
  Independently derive projection, forward arithmetic and KL, rejecting drift,
  NaN/Inf, shape/domain changes and copied scalar values.
- Bind all three adapter outputs to witness-derived scalars. TensorBoard's
  float32 encoding gets only its declared conversion tolerance, not arbitrary
  numerical slack. W&B/OpenTelemetry values and measurement names must match.
- Validate exact installed candidate code before measurements. Do not accept
  caller-reported runtime/RSS/KL or a standalone witness as a release receipt.

The initial private witness family is explicitly `draft1`, not an admitted
receipt. Human adoption precedes changing public release admission. No agent
may mark this ADR accepted or diagnostics qualified from implementation alone.

## Migration, rollback and compatibility

After adoption, change producer, portable validator, installed replay, release
registry, CI retention and docs together. Keep an explicit historical v1
reader for inspection, but v1 supplies no v2 release credit. Never rewrite or
upgrade old payloads, identifiers or signatures. Unknown schemas fail closed.
Rollback may restore historical inspection; it must leave measured diagnostics
MISSING/UNKNOWN, not re-admit fixed counters or waive ADR 0033's requirement.

## Gates

1. Original v1 counterexample is rejected by measured release admission while
   an explicit historical reader still identifies it as adapter-only evidence.
2. Witness tampering, re-signing inconsistent fields, invalid intervals, false
   RSS arithmetic, altered weights/logits/KL and candidate mismatches fail.
3. The exact candidate wheel produces actual source/compiler/network-free
   TensorBoard, offline W&B and OpenTelemetry evidence with raw witnesses.
4. A separate verifier reopens all bytes and recomputes numerical/telemetry
   bindings. No fixed runtime, process-memory or KL scalar is a pass condition.
5. A clean candidate CI run and independent release audit clear the new receipt.

This fixture qualifies diagnostics semantics/I/O only. It cannot establish
SOTA, model quality, compression ratios, GPU residency, optimized performance,
distributed training, serving telemetry or second-machine reproduction.
