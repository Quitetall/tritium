# ADR0079 — Explicit common resident selection and bounded serving

Status: PROPOSED (2026-10-13). Extends ADR0074/0076/0078 under accepted ADR0044.

Keep typed candidate serving on the common loader/Runner. Add an object-safe,
fallible backend request for resident execution before graph construction, so
registry-created backends can be configured without downcasts or a second CUDA
model loader. Default backends reject the request; CUDA records a positive
logical device-payload ceiling. Success must expose mandatory selection, and
requested unsupported graphs must fail, never fall back to host. Existing concrete
opt-in and default host behavior remain available and unchanged.

Typed load JSON gains optional `stream_limits` (the existing context/segment/
logical host-cache policy) and `execution`: omitted or `{"kind":"host"}` preserves
host compatibility; `{"kind":"resident_device_f32","max_device_payload_bytes":N}`
requires explicit positive stream limits and device ceiling. Unknown/missing
variant fields, zero bounds and segment greater than context fail before backend
initialization. Model-dependent admission stays in the common loader. A host
request must not silently accept an already resident-selected backend either.

The serving generator reports the actual admitted context, not source capacity.
HTTP rejects over-context tokenized prompts before enqueue with400; completion
length keeps the existing truncation policy at the remaining context capacity.
It prevalidates the whole prompt, resets once and prefills bounded segments,
using one-token cached continuation for graphs with DeltaNet. Cancellation/error
resets the whole request; no prompt result is delivered before prefill completes.
This does not change Runner's segment contract or grant batching/tree/MTP execution.

Add nullable readiness `runtime_info` sampled from the configured generator before
worker handoff: actual execution kind, selected context/segment limits and logical
resident payload. Undeclared/legacy generators return null. This is descriptive
configuration, not immutable evidence, physical VRAM, self-test or release
qualification. Typed candidates remain loopback-only with production_artifact
false and startup_receipt null. Legacy/strict bundle startup authority is unchanged;
ADR0045's separate proposed legacy fast-tier behavior is not substituted here.

Verify public CPU/CUDA loader→generator→HTTP/SSE and actual typed server binary,
bounded prompts longer than one segment, effective limits/diagnostics, unsupported
selection/no fallback, malformed configuration before init, cancellation/reset/
retry and lease release. Preserve production-readiness, default inference and
frozen numerical/performance gates. Actual Qwen quality/throughput/memory,
LAMU manager adoption and independent public-release gates remain required.

## Developer checkpoint — 2026-10-13

Implementation078f8e8798c58523469cf5d77d0a5b911b42fbea is published with normal
hooks. Frozen verifier invocation f5d78ad2369942ff94fec499d2d00c3b finished exit0
at22:44:26Z:701 tests passed, zero failed/ignored or logged skips. Actual CPU/CUDA
public-generator and server-subprocess tests exercise bounded dense/packed
standard/hybrid chat/SSE, admitted readiness diagnostics, cancellation/reset/
retry, malformed configuration, unsupported selection and over-context400.
Existing production/default/native contracts still pass. Ten source files match
frozen and commit-tree hashes; source, commands and logs are in durable custody.

Full normal pre-push passed without bypass. Publication invocation
b1503a712f5d44549989ab8575d6177e finished exit0 at22:47:19Z with exact remote
verification. Candidate remains PROPOSED. The
[checkpoint](../checkpoints/resident-serving-20261013.md) records scope, the local
legacy drafter regression observation, excluded real-model campaigns, custody
and all remaining release work. No official Qwen model quality, throughput,
physical-memory, typed production or LAMU manager adoption is qualified.
