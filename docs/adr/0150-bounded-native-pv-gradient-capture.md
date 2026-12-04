# Bounded native P/V adjoint capture instead of all-owner Torch leaves

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0149;
not objective/data/teacher attestation, physical-memory, quality or release approval.

Add an explicit optional NativePvPagedGradientLimits capture mode to the paged
CPU trainer. Existing resident and paged-gradient-input behavior stays unchanged.
Use scalar private autograd tokens, not full-size f64 leaf values/grad tensors.
The same packed Matmul/Embed VJP produces one bounded owner contribution, which
is accumulated in f64 into one private seek-backed pending gradient window.
Contributions follow serialized backward callback order; preserve the first
contribution's bits and narrow once per owner before the common updater. This
does not make Torch's scheduling order an attested objective or a new recipe.

Reuse anonymous workspace byte/file admission and owned-only cleanup. Freeze
separate total spool, largest-owner adjoint-plus-I/O and contribution-count caps.
Reserve the complete logical extent before creation; initialize holes without a
whole-window zero buffer and bound read/modify/write windows. Metadata, caller
activations, packed models and OS/allocator costs remain separate. One owner VJP
and one numerical owner still need memory; disk and I/O costs remain substantial.

Capture/transfer failure or unwind poisons pending work, never committed training
state. zero_grad discards pending work and admits a fresh window; only successful
recorded commit retires consumed observations. Failed source admission keeps
committed state unchanged; uncertain spool reads require clearing pending work.
Enforce original revision/window/alias/graph/input-version and first-order guards.
Serialize capture callbacks and step/clear operations within this mode to bound
simultaneous contribution scratch; no concurrent external mutation is supported.

Feed the resulting unweighted split f32 adjoints through the existing paged CPU
transaction. TNPJ/TNPB/checkpoint/artifact bytes and release gates do not change.
Resume bundles omit pending observations, just as they omit pending Torch grads.
Actual-parent replay/publication and false objective/quality flags remain intact.
No silent fallback if capture is unavailable or capped; direct gradient-input
step is not accepted for a capture-mode controller.

Verify real installed-wheel forward/backward/step/resume/publication, tied and
repeated uses, unused/pruned owners, dtype/codec/basis coverage, scalar-token and
absent leaf-grad storage, exact recorded parity where accumulation agrees,
refusal/poison/zero-grad/lifetime/source/version behavior and bounded sparse-file
storage. High-level teacher/data facade integration, GPU/within-owner/compact
optimizer state and full empirical release qualification remain work. Rollback
removes this additive mode without rewriting existing artifacts or receipts.
