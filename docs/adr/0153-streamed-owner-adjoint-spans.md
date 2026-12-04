# Stream owner adjoint spans into the existing pending window

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0150–0151;
not whole-model out-of-core/GPU, objective custody, physical-memory or release approval.

Implementation candidate001208b9 was normally pushed on2026-10-24. Exact-source
CPU observations passed60 core tests/doc-tests,105 CPU tests (one ignored
microbenchmark),39 Python-Rust/ONNX tests,56 installed capture/refinement cases,
683 script tests and961 installed regression cases (15 skipped), plus both actual
Rust/Python producer-receiver probes. Low-cap Matmul/Embed backward succeeds while
the old full-output VJP refuses, with recorded checkpoint/journal parity. Scoped
Clippy and no-std compilation passed. The retained archive is
adjoint-spans-001208b9-20261024; physical/model/performance acceptance remains open.
The run retains exit2 for the three unwaived ZIP advisories, not release clearance.

The captured CPU P/V path currently avoids all-owner Torch gradients but still
materializes one complete owner f64 VJP before writing its seek-backed window.
Add bounded stored-coordinate adjoint spans to the shared scale/weight VJP plans
and packed CPU adapter. A span is an output view into one original owner, not a
new tensor, cropped owner, synthetic plan or altered optimizer recipe. Retain
the existing full-output methods' exact shape/preflight and numerical behavior.
The new span output validates checked start/length against the actual stored-scale
or present-base-weight count before mutation; preserve signed-RHT orientation,
tied-plane factors, compact/pruned coordinates, repeated indices and per-coordinate
batch/occurrence accumulation order. No heap allocation belongs in core plans.

Route capture-mode Matmul/Embed backward through the existing Rust controller
directly into its current pending window, using at most16MiB of f64 contribution
scratch (or less under the existing native output cap), separate row/index scratch
and the existing bounded file I/O. Never export a complete owner-gradient tensor
or silently fall back to it in capture mode. Check current owner/handle/revision,
input shapes/indices, resource admission and serialized callback lifetime. Keep
resident/direct-gradient interfaces unchanged.

Complete each coordinate's callback reduction from zero before adding it once
to the pending f64 window, in the original serialized callback order. Do not add
per-batch fragments directly to the window: floating-point reassociation would
change recorded updates. Mark a contribution seen/count it only after every span,
flush and extent/header validation succeeds. Any late I/O/numerical/reader failure
or unwind poisons pending work until zero_grad; committed state remains unchanged.
The private pending-window format, TNPV/TNPJ/TNPB, replay, single-level immutable
child publication, source/graph/alias guards and false custody/quality flags stay.

Retain the existing conservative gradient admission cap8(S+W)+16384 instead of
silently redefining it as a chunk cap. Numerical-owner/step-transfer, packed model,
saved input, teacher/activations/logits, metadata, OS/allocator and disk/I/O costs
remain distinct. One full numerical optimizer owner still resides in memory.
These CPU helper additions do not add a new portable training-manifest operation
or claim implementation on another backend. GPU, compact/within-owner numerical
state and complete model-memory work remain required later.

Verify no-allocation core span/full bitwise parity and refusal, actual packed
CPU parity across admitted laws/codecs/bases/allocations, and installed captured
forward/backward/step/resume/publication parity, including multiple spans, tied/
repeated/empty/pruned uses, stale/foreign handles, low caps and late failures.
Prove the capture path refuses fallback to the old full-output VJP. Physical
memory and throughput require separately executed receipts; small fixtures,
logical caps and compile checks do not prove them. Rollback removes additive
span adapters/capture routing without changing persisted recovery or artifacts.
