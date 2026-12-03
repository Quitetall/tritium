# ADR0102 — Reserved resident payload envelopes

Status: PROPOSED implementation candidate, 2026-10-15. Extends ADR0079 and
ADR0085 under ADR0033; no public activation or empirical qualification.

The resource-admitted retained loader currently refuses every resident graph,
and typed encoded streaming consequently requires host execution. Admit an
explicit resident payload envelope through the same loader instead of adding
another model path or guessing a second graph allocation formula. The envelope
is the backend's positive configured ceiling for matrices plus resident vectors,
caches and workspace, not their measured or exactly planned consumption.

## Contract

`TernaryBackend::resident_decoder_payload_limit()` defaults to unknown (`None`).
A selected backend supporting bounded resident loading returns its fixed positive
configured limit and guarantees that its real factory checks the complete
matrix/vector/cache/workspace payload against that limit before graph allocation.
CUDA uses its existing factory and checked allocation plan. Host selection must
report no resident limit; requested execution with unknown/inconsistent limits
still refuses before complete tensor materialization or upload.

The common loader retains its exact per-matrix native upload plans and reserves
the complete configured resident ceiling in the caller's payload ledger after
source verification/metadata preparation but before complete matrix collection,
decoding or upload. Existing canonical verification may read bounded source
windows before that reservation. Child matrix leases consume the partition without a second parent
charge. Existing source, upload host/device workspace and retained-host ledgers
remain additional covered domains. Reusing a ledger intentionally aggregates
simultaneously live domains; it cannot admit the same bytes twice for free.

`ModelResourceAdmission.payload_bytes` remains the exact declared matrix payload.
An additional optional `resident_device_payload_limit` identifies the reserved
envelope separately. It is not an exact graph byte estimate. Host requests retain
their original matrix-only reservation and behavior. A resident envelope smaller
than the matrix sum or larger than available parent capacity refuses before
upload. The selected limit is rechecked before graph construction; changed
selection, declined/wrong execution, missing/undersized/over-limit actual resident
payload and aggregate matrix-plan drift reject without ModelLoaded publication.

Runner retains the payload partition after its executor in field-drop order,
alongside the existing retained-host guard. This keeps the entire envelope
charged until graph state and scratch have dropped, including when the Runner
is moved out of LoadedModel. Matrix leases may extend partition custody beyond
Runner if callers retain them. Every failure drops private resources before
their last admission owner releases; an earlier tensor observation is not model
success.

Typed JSON may combine `resident_device_f32` and `streamed_resources` with explicit
stream limits. The configured resident ceiling must fit `max_payload_bytes`;
that parent cap covers the reserved envelope, not just matrices in this new
combination. Existing host requests and compatibility resident requests are
unchanged. CLI and serving remain thin adapters over the same configuration and
loader; no decoded fallback, model-format change or backend downcast.
Serving readiness exposes the optional envelope in its resource-admission view;
omission for host admission preserves the existing five-field host JSON shape.
The separate resident payload diagnostic remains the actual declared graph size.

## Verification and limits

Exercise standard and hybrid public loaders on real small CUDA fixtures, dense
and packed storage, tied/retained matrices, bounded continuation and reset.
Compare actual logits to the existing CPU oracle. Check pre-upload envelope
refusal, shared-ledger concurrent refusal, backend selection drift, construction
and late source/evidence faults, exact parent charging and final ownership/drop
order. Cover typed CLI generation and serving selection without a second loader.
Unknown backends must remain fail-closed rather than borrowing CUDA's contract.

The envelope is deliberately conservative and does not replace a future exact
whole-graph structural preflight, measured physical RAM/VRAM, pinned-Qwen load/
chat/quality/runtime gates, independent release review or human activation.
Metadata, tokenizer/allocator/driver/pinned overhead, host execution scratch and
resident host metadata remain separately uncovered; no physical-fit claim is introduced.
No official weights, heavy model campaign, paid compute or public release action
is authorized by this implementation candidate.
