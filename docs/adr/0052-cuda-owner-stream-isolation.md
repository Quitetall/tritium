# ADR 0052 — CUDA backend-owned nonblocking streams

Status: **IMPLEMENTED — LOCAL REGRESSION CHECKS PASSED** (2026-10-10;
candidate-bound performance/resource and independent qualification remain open)

Relates: ADR 0010, ADR 0033, ADR 0051; plan 0052 hardened serving.

## Context

Independent CUDA serving fixtures exposed `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`
and `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` during graph capture. The selected
fixtures temporarily isolate complete lifetimes under a test-only mutex. That
does not repair production ownership or qualify concurrent models.

A deterministic two-owner physical regression holds a nonblocking stream's
THREAD_LOCAL capture open while another backend creates its first auxiliary
stream. The call fails in about 0.3 seconds. Upload and stream synchronization
alone passed; removing those operations still reproduces the stream-creation
error. Precreating and retaining one peer auxiliary stream makes the same call
pass. Replacing the cold creation with cudarc's safe `CudaStream::fork()` also
passes without changing capture mode or disabling graphs.

cudarc 0.19.9 retains the device's primary context in each `CudaContext` wrapper,
but tracks stream count independently per wrapper. `new_stream()` increments
that count and calls context synchronization on the first transition while
event tracking is enabled. Tritium previously retained only the legacy null
stream in each backend, so resident decode's first auxiliary stream could
perform that synchronization during another owner's capture.

NVIDIA's [CUDA Graphs capture restrictions](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#prohibited-and-unhandled-operations)
prohibit synchronization of a device/context containing an actively captured
stream. THREAD_LOCAL capture does not make that context-wide operation valid.

## Decision

1. Each `CudaBackend` owns a distinct nonblocking working stream for its full
   lifetime, before any backend-owned device allocation. Preserve the primary
   CUDA context, ordinal/UUID reporting and caller-current-context restoration.
2. Construct that stream with the safe cudarc operation
   `ctx.default_stream().fork()`, not `ctx.new_stream()`. The wrapper is freshly
   created and has no Tritium allocations or work to migrate. Fork creates a
   nonblocking stream, increments stream tracking and explicitly joins prior
   legacy-stream work by event. No context-wide synchronization is introduced.
3. Keep this owned stream alive while any decoder/training work owned by the
   backend can create further streams. Those streams use the existing cudarc
   allocation/event tracking. Same-owner ordering remains explicit; independent
   owners do not gain an implicit global ordering contract.
4. Leave capture mode, graph eligibility/replay, kernel math, reduction tier,
   cancellation/rollback, backend selection and error classification unchanged.
   No production serialization mutex, event-tracking disable, private context,
   unsafe stream wrapper or graph fallback is added.
5. Framework-owned buffers and raw external operations continue on their
   explicitly supplied framework stream with the existing pointer/lifetime and
   `record_stream` contract. The new internal stream is not a substitute for
   their caller stream. No ABI or external stream parameter changes.

This fixes Tritium's wrapper-local first-stream synchronization pattern. It
does not guarantee that arbitrary foreign code may synchronize the shared
primary context during a capture. Foreign device loss remains a fatal shared
context event. Concurrent models still share device capacity and require
candidate-bound resource/performance qualification.
Cold framework construction inside a foreign blocking/global capture is not
qualified by Tritium-owned nonblocking THREAD_LOCAL checks; the PyTorch/HF
physical capture/interoperability matrix remains a separate obligation.

## Verification

- Keep the deterministic two-owner regression red before changing production
  construction, then prove stream creation and graph replay complete exactly.
- Exercise peer construction both before and during an open owner capture;
  assert distinct non-null working stream handles and exact replay/download.
- Repeat without a fixture ownership mutex. Run physical native decode/tree
  graph and eager recovery, dense/paged KV peer isolation, f32/f16 KV and
  serving cancellation checks. Remove temporary controls after their result is
  recorded. Fixture serialization alone cannot satisfy concurrency evidence.
- Retain ordinary CUDA conformance, external-stream/current-context, training
  and host-offload checks. Run relevant formatting and warnings-denied Clippy.
- Record exact source/build/device identities, red and green commands, skips
  and scope. Tiny physical tests are not real-model performance, resource,
  model-quality, SOTA or independent public-release qualification.

## Alternatives

- Prewarm every model's auxiliary streams: caller ordering leaks across modules
  and cannot cover backend construction during another owner's capture.
- Share a cached context wrapper: adds a global ownership/error-state cache and
  still needs an initially live stream; unnecessary for this first-stream fix.
- Use `new_stream()` for the working stream: a fresh wrapper still triggers the
  same context synchronization and fails when another owner is capturing.
- Serialize all production capture/initialization: avoids a timing window but
  reduces concurrent ownership and leaves global synchronization coupling.
- Disable event tracking or graphs: weakens memory safety or dispatch rather
  than fixing ownership.

## Rollback

Implementation: Tritium commit `43ed455f40ee6d476dd12c9bab6c29b3f11dd096`,
with commands, binary identities and retained red/control evidence in
`docs/research/cuda-owner-stream-isolation-2026-10-10.md`. Managed validation
invocation `967b506d46e44e6eb491acfb1951ed13` finished successfully at
2026-10-10 00:16:08 EDT: 155 CUDA-feature library tests (12 ignored), both
nine-test native KV suites, ten further two-owner repetitions, both 75-test
unguarded CUDA serving suites, 112 software serving tests, scoped all-target
warnings-denied Clippy, formatting and whitespace checks passed. A final
source-quiescent refresh (`138d1271fa934dad86f8847cfaa8083b`) finished
successfully at 00:17:43 EDT with the final CUDA pair, both native suites and
50 extra unguarded serving checks. These are local checks, not independent
candidate-bound empirical qualification or public activation.

Revert the constructor and stream documentation together if validation fails.
Retain the original capture-concurrency obligation and diagnostic evidence;
restore fixture isolation explicitly if necessary without claiming a production
fix. Do not weaken candidate-bound qualification or alter numerical tolerances.
