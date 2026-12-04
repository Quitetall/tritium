# Packed CPU stored-scale adjoints through shared geometry

Status: **PROPOSED implementation candidate**, 2026-10-22. Continues ADR0111,
ADR0115 and the native refinement prerequisites; not full training qualification.

Decoded views and packed CPU handles now need the same continuous scale adjoint.
Put the existing loop behind an allocation-free AdditiveScaleVjpPlan constructed
only from checked UniformPlan or PerTileIndex. The plan owns no tensor/scales and
does not authenticate a payload. Its explicit matmul/embed methods receive a
coefficient reader returning Trit for `(plane, absolute plane-major coefficient
offset)`. The reader is called only after complete shape/index preflight and only
at present coefficients described by the sealed geometry. Callers must provide
consistent admitted storage; arbitrary reader side effects/panics are not a
transaction or admission proof. Preserve the existing typed decoded-view wrappers,
f64 accumulation order, one-row f32 workspace, basis direction, tied multiplier,
empty semantics and caller-owned finite/overflow policy exactly.

Implement explicit CpuBackend accumulating Matmul/Embed scale-VJP methods on the
same immutable opaque CPU additive handles used by inference. Expose the actual
stored-scale count for bounded caller allocation; the count is geometry, not a
training capability. Read canonical D2/B3/S34 symbols directly through the shared
loop, adapting absolute uniform offsets to the existing
per-plane reader; compact offsets already use the checked index. Reuse actual
owned compact geometry or a small checked uniform plan, not decoded trits or a
dense master. Reject dense, foreign and legacy handles before touching buffers.
No upload payload, inference capability, forward/gather arithmetic, checkpoint,
recipe identity or universal backend-training trait changes.

Capture the pre-refactor decoded output/workspace bits, then require exact replay
over that corpus. Compare direct and canonical-stream CPU uploads bit-for-bit
against the same shared reference across admitted CPU laws/groups, codecs,
planes, ragged rows/tiles, compact/pruned counts, rotations and empty/repeated
uses. Check invalid inputs before mutation/reader calls, dropped-source handle
lifetime, concurrent callers, unchanged payload accounting and actual zero-heap
calls. Python mutable scale autograd, owner-session integration, code updates,
publication, other backends, physical speed/memory and empirical release gates
remain required. The alternative of a second packed gradient implementation
duplicates numerical/basis/scale rules; decoding full weights defeats the memory
constraint. Rollback removes the additive plan/CPU methods without rewriting
artifacts or altering the previous reference's results.
