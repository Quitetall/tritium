# ADR 0202 — Portable SM 80 Rust PTX for qualification

Status: **PROPOSED**, 2026-12-22. Extends [ADR 0199](0199-ada-rust-default.md).

Build two distributions from the same device sources. SM 89 keeps its
existing pinned compiler and dispatch. SM 80 uses an explicit producer
and consumer target and requires a complete independently pinned set.
Reject mixed module overrides. Separate installation symlinks preserve
both bundles. Use image digests and the actual driver and architecture
in tuning identities. Never treat cross-assembly as evidence of execution.

The common PTX floor follows the existing tensor-core path. Some reference
kernels target SM 75, but the backend also loads SM 80 IMMA on initialization.
Preserve the reference sources while qualifying devices. Do not turn on
the Ada-only packed BitNet graph on an untested GPU. Portable Qwen4 and
EAT-O dispatch require the portable bundle and a compatible driver.

Validate the full image inventory with ptxas on each target. Run numerical,
memory, synchronization and representative model checks on real devices
before enabling another default. Roll back by clearing TRITIUM_OXIDE_TARGET
and TRITIUM_CUDA_IMAGES, then rebuilding for the original device.

## Amendment of 2026-12-23

[ADR 0205](0205-ada-migration-criteria.md) supersedes the requirement
to keep the CUDA C++ controls in the checkout until physical testing.
After verification on the RTX 4090, preserve them in Git history.
Physical Ampere qualification still requires a matching device.
