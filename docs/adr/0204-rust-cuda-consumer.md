# ADR 0204 — One Rust image bundle per CUDA consumer

Status **PROPOSED** for development and validation, 2026-12-22.
Extends [ADR 0199](0199-ada-rust-default.md),
[ADR 0201](0201-native-imma-tiles.md),
[ADR 0202](0202-portable-oxide.md) and [ADR 0203](0203-turing-oxide.md).

## Decision

Move CUDA device compilation entirely into the pinned Rust image producer.
Use a single, source-pinned bundle in the CUDA backend and the Linux CUDA
wheel builder. Use the Ada target for all-8.9 fleets, the Ampere target
for other fleets with a minimum of 8.0 and the Turing target for fleets
including 7.5. When cross-compiling or when there is no probe, choose
the portable 7.5 target. Reject malformed responses, unsupported devices
and mismatched module digests. Check the actual context at runtime.
The existing packed BitNet admission policy still requires Ada hardware.

Support explicit selection of an entire bundle for cross builds, testing
and distribution. Retire partial overrides, the legacy decode image and
the old kernel-crate `oxide_image` helper. These allowed independently
selected images with different layouts. Consumers use `embed_image` with
a single pin per target and module. Reject the old environment variables
instead of silently accepting a configuration that no longer takes effect.
The ordinary CUDA consumer omits the trap module and its entry points.
The installer checks the trap digest without executing it.

CPU-only builds remain independent of the toolkit. Static CI may use
check-only placeholders. The Rust-only migration gate forbids them.
The cudarc feature named `nvrtc` supplies the PTX type and driver loader.
Tritium does not call its compiler. Keep runtime library tracing in
addition to the build trace.

## Compatibility and migration

Install the matching [bundle](../../crates/tritium-cuda-kernels/README.md)
before enabling CUDA. Rebuild shared caches with an explicit target on
a different fleet. Remove per-image and legacy compiler environment
settings. Select the general Rust decode graph for unsupported packed
shapes. No changes to checkpoint bytes, optimizer selection, public
tensor types or inference entry points are needed. Source distribution
and package validation must include the kernel crate and digest files.

## Verification and rollback

Keep this change separate from scheduling or arithmetic experiments.
Before removing historical references, require numerical comparisons,
model conformance, sanitizer checks and independent verification on the
applicable targets. Keep the previous working build and matching bundle
available on unverified hardware. Assembly for a device, and executing
its forward-compatible image on a later GPU, do not qualify that device.
Roll back by restoring the prior source revision and its matching bundle
together. Never reuse a cache after changing device images.

This decision does not clear a release, an empirical claim, a change to
the supported hardware list or the existing Qwen4 paired performance gate.

## Amendment of 2026-12-23

Under [ADR 0205](0205-ada-migration-criteria.md), the required
replacement checks for source deletion run on the RTX 4090, including
compatibility runs of the portable images. Complete source removal
belongs to milestone A. Physical Turing and Ampere qualification remains
a separate gate and blocks neither A nor B. See the
[retirement checklist](../plans/0062-cuda-rust-milestones.md#milestone-a).
