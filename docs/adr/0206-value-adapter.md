# ADR 0206 — Opt-in resident correction projection and BLUT admission

Status **PROPOSED** for development, 2026-12-30. Extends [work order 0062](../plans/0062-cuda-rust-milestones.md), ADR 0204 and
0205. No default dispatch, release, qualification or serving change.

For the optional value-adapter feature, require the complete normal
Rust image bundle plus a target-specific digest-pinned value module in
the same root. Keep the existing default bundle and installer unchanged.
Build the additional image offline using the existing pinned producer.
Use the existing CUDA stream, DeviceTensor and driver error boundary.
The new resident projection owns a frozen FP32 matrix, packed two-slot
D2 factors, and a selector. It exposes forward and first-order input and
factor derivatives. The caller owns factor updates and must use the same
slot and input for a matching backward pass. No unverified module or
external pointer is accepted. A host allocation or kernel failure is
an error. No fallback to an unqualified implementation.

For development benchmarking retain strict admission for recorded and
release evidence. Provide a separate, explicitly requested BLUT-aware
development classification. Account for the benchmark unit itself and
quiescent control services only after checking their actual cgroups.
Unknown workloads, unreadable state, other GPU clients, low VRAM and
pressure remain blockers. Preserve raw service lists in every record.
Requalify on independent hardware before promoting either change.
