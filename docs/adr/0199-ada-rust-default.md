# ADR 0199 — Select pinned CUDA Rust images on Ada

Status: **PROPOSED**, 2026-12-22. Development builds only.

## Decision

On native Linux x86-64 builds with CUDA enabled, select the installed
sm_89 bundle when every GPU reported by nvidia-smi is Ada. Set
`CUDA_COMPUTE_CAP=89` or `8.9` for a reproducible target selection.
Detection runs when Cargo executes the build script. Use an explicit
target on shared build caches. Mixed or unknown fleets retain NVCC.
CPU-only and check-only builds need no images.

Install using the [kernel instructions](../../crates/tritium-cuda-kernels/README.md).
Validate the images against compiled digest allowlists before switching
the local symlink. Reject missing or unknown images. Never complete an
explicit PTX experiment from the local installation. The fault-injection
image stays separate from production SALT. Loading it requires the
qualification feature and launching it still requires the existing arming
procedure.

Select the packed graph once per supported BitNet model with FP32 KV,
FP16 head and TQ2 weights. Other layouts keep the general kernels.
The serving API, checkpoint formats and release gates are unchanged.

## Rollback and qualification

Use `TRITIUM_GEMV_PILOT=base` for the general graph. To rebuild against
CUDA C++ unset PTX and NVCC-free overrides and set
`TRITIUM_CUDA_BACKEND=nvcc`. Retain reference sources for parity and
other architectures. Run `bash tools/ada_policy.sh` in a build slot with
both backends available, and `just nvcc-free` against the installation.

This selection implements a development migration preference. It does
not certify faster inference. In particular, the earlier Qwen4 Rust
overlay failed the paired mixed-throughput threshold. The unchanged
paired gate, resident correctness checks and device qualification remain
independent requirements before promotion.

## Amendment of 2026-12-23

[ADR 0204](0204-rust-cuda-consumer.md) replaced the mixed-fleet NVCC
path with complete Rust bundles. The current consumer rejects the old
NVCC setting. [ADR 0205](0205-ada-migration-criteria.md) supersedes the
source retention rule above. Use Git history and the prior matching
bundle for rollback. The paired comparison remains independent.
