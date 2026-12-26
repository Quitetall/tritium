# ADR 0205 — Complete CUDA Rust migration on the RTX 4090

Status **ACCEPTED** for development scope by owner decision, 2026-12-23.
[Work order 0062](../plans/0062-cuda-rust-milestones.md) defines the checks.
This amends the source retention and rollback requirements in
[ADR 0199](0199-ada-rust-default.md), [ADR 0202](0202-portable-oxide.md)
and [ADR 0204](0204-rust-cuda-consumer.md). The physical qualification
rules in [ADR 0203](0203-turing-oxide.md) still apply.

## Decision

The RTX 4090 (Ada, SM 89) is sufficient hardware to complete **A**, the
native CUDA Rust migration including deletion of all CUDA C++ sources,
and **B**, the sustained inference benchmarks. Neither milestone depends
on access to a physical Turing or Ampere GPU. Evaluate them independently.
Research and stretch targets belong to C.

A portable PTX image can run on the 4090 through the driver's JIT. The
driver generates code for the actual device. Record three distinct kinds
of evidence for each image.

| Evidence | What it establishes |
| --- | --- |
| Build-supported | Two reproducible Rust builds, matching pins and launch ABI, and successful assembly for the requested target |
| Compatibility-tested | The identified image executed on the recorded GPU and passed the applicable numerical, model, memory and synchronization checks |
| Hardware-qualified | Independent qualification passed on a physical device of the claimed architecture |

Record both the PTX target and physical GPU for every execution. Keep
physical Turing and Ampere results **UNKNOWN** until each has its own
evidence. A 4090 run of SM 75 or SM 80 PTX can establish compatibility
on Ada only. This decision leaves the support floor, device admission,
architecture-specific defaults and published compatibility matrix intact.

## Source retirement and rollback

Require the replacement evidence in [work order 0062](../plans/0062-cuda-rust-milestones.md#milestone-a)
before deleting a control. Preserve the pinned historical source revision
in Git and the digests, fixtures and comparison results outside the shipping
path. Independent Rust references must suffice for routine correctness.
A frozen historical executable may still serve as an isolated comparator
where a benchmark explicitly requires it. Never compile the old sources as
part of a current build, test, installation or serving path.

Close A only after the integrated tree contains **zero** Tritium CUDA C++
sources, including archived controls, and the build and runtime checks
pass without NVCC or CUDA C++ compilation via NVRTC. The CUDA driver,
PTX assembler and Rust bindings for loading PTX remain supported.

For a regression, restore the prior verified revision and its matching
bundle together, invalidate affected tuning caches and repeat the failing
comparison. Recover historical control sources from Git in an isolated
checkout if needed. Do not add a compiler fallback to the current consumer.

## Independent obligations

The separate physical gate covers Turing and Ampere independently. It
continues to govern native hardware claims and any expansion of defaults.
All existing parity bands, quality checks, the historical Qwen4 paired
comparison, release requirements and human authorization remain in force.
Adopting this scope supplies no benchmark result or qualification receipt.
