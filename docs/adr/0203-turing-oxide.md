# ADR 0203 — Turing-targeted Rust device images

Status **PROPOSED** for development qualification, 2026-12-22.
Extends [ADR 0202](0202-portable-oxide.md).

## Context

The historical add kernel targeted compute 7.5. The resident backend
also loads IMMA and SALT MMA on initialization. Their original instruction
forms require compute 8.0. Keeping the documented 7.5 floor requires a
different implementation of these instructions and warp reductions.

## Decision

Produce a third immutable distribution with `TRITIUM_OXIDE_TARGET=sm_75`.
Use two 16×8×8 FP16 matrix products or four 8×8×16 signed integer products
in place of the larger Ampere operations, preserving fragment ownership.
The [PTX matrix fragment specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-8816)
defines the lane layout. Use the typed CUDA Oxide intrinsics so the producer
requests PTX ISA 6.5. Reduce unsigned maxima and integer sums with full-warp
butterfly shuffles. Keep the Ada packed graph admission rule unchanged.
Support requires no public model or checkpoint change.

## Qualification and rollback

A duplicate build, cross-assembly, host lane checks and execution on a
newer architecture cannot substitute for a Turing run. Keep this target
explicit. Exercise the full IMMA tail suite, SALT integer and FP16 cases,
DFlash, training dispatch, graph replay, semantic, device-memory checks
and model conformance before any native Turing qualification claim. Require
the same numerical tolerances as the other targets. No fault is armed by
the build or installation procedure. For rollback, clear the target and
private image overrides, then rebuild using the prior matching installation.
