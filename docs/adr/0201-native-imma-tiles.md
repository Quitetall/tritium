# ADR 0201 — Precompiled IMMA tiles

Status: **PROPOSED**, 2026-12-22. Development builds. Updates the tile
implementation in [ADR 0005](0005-v030-performance.md), with the same
numerical contract and public API.

## Decision

Resolve the eight precompiled CUDA Rust configurations in the pinned
IMMA image. Each warp computes one 16 by 8 tile. An unsupported geometry
must fail resolution before launch. The portable reference retains its
previously compiled single-warp anchor. It does not need an online compiler
or an autotune sweep. This can reduce prefill throughput outside the Rust
path and needs per-architecture validation before release.

The CUDA driver still compiles PTX to machine code. Tritium does not
render C++ or call NVRTC. The cudarc nvrtc feature gates its PTX container
and driver loader. There is no device-source compiler dependency at runtime.

## Invariants

- Compare every selectable tile, cold and warm handles, and an independent
  load with an uncompressed signed integer host contraction. Preserve
  exact FP32 scale order, including the sign of zero. Keep tail cases
  from the previous staging tests and add odd K and partial output tiles.
- Keep comparison to the CPU backend, DP4A and the original reference
  image. This supersedes the obsolete compile-on-demand geometry tests.
- Revision six invalidates runtime-compiled cache entries. Reject a
  geometry absent from the active image. Retain an untuned anchor on
  cache misses or failed candidate validation.
- Check both build variants. Trace the actual GPU tests and reject
  loading libnvrtc. Keep the existing independent release gates.

## Recovery

Use the prior build and its matching PTX bundle for a regression comparison.
No model or optimizer state changes. Stale tuning files can remain on disk.
