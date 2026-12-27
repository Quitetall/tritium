# Tritium roadmap

## Goal

Make a ternary model easy to run, build and train. Demonstrate faster CUDA
decoding than matched integer baselines at comparable quality on **Qwen4-35B-A3B**.
The [flagship decision](adr/0192-unified-developer-experience.md) replaces the
earlier Qwen targets. BitNet is the lightweight reference.

## Next, in order

| Stage | Priority | Work order |
|---|---|---|
| 0 | Consolidate documentation and scope | [Research policy](RESEARCH.md) and [ADR 0192](adr/0192-unified-developer-experience.md) |
| **1** | **Foundation — load, chat and serve** | [0059](plans/0059-tritium-foundation.md) |
| 2 | Shared conversion engine, calibration, recipes, memory planning and GPU fitting | [0055](plans/0055-one-schema-one-core.md) |
| 3 | QAT, refinement, distillation and resume | [0048](plans/0048-estimator-catalog-salt-refinement.md) |
| 4 | Framework adapters, C ABI and ONNX | [0047](plans/0047-huggingface-qat-ptq-facade.md), [0051](plans/0051-onnx-packaging-colab.md) |
| 5 | Qwen4 quality, MTP, physical bytes, runtime and reproduction | [0043](plans/0043-salt-v2-sota-campaign.md) and its required Qwen4 preregistration |
| 6 | Packages, serving, security, zoo, independent review and authorized activation | [0044](plans/0044-v11-full-public-release.md), [0052](plans/0052-hardened-serving-deployment.md), [0053](plans/0053-zoo-community-release.md) |

## Current scope

The [Foundation API is frozen](adr/0193-inference-api-freeze.md) at
`e208fcbf`. Run [Qwen4 development benchmarks](plans/0060-qwen4-benchmarks.md)
alongside Stage 1 acceptance. This does not advance the Stage 5 release gates.

For the packed P2 + Q8 + T2 candidate see [ADR 0196](adr/0196-qwen4-inference-optimization.md)
and the [ten inference work orders](plans/0061-qwen4-inference-optimization.md).
[Work order 0062](plans/0062-cuda-rust-milestones.md) tracks CUDA Rust
migration and inference performance separately. Both can finish on the
RTX 4090. The [source retirement evidence](experiments/cuda/retirement-20261227/README.md)
links each historical CUDA C++ file to its Rust replacement, tested images
and reference checks. Throughput needs separate measurements. Physical
Turing and Ampere qualification has its own gate under
[ADR 0205](adr/0205-ada-migration-criteria.md).

Foundation starts on Linux x86-64. Follow [plan 0059](plans/0059-tritium-foundation.md)
for live progress, supported model/device pairs and explicit exclusions. Use the
[book](book/src/SUMMARY.md) for commands available today. New requests outside
the seven commitments go to the backlog. MCP, skills and multi-model scheduling
are deferred. LAMU is a later standard-client test.

CPU reference and CUDA are the v1.1 hardware gates under
[ADR 0178](adr/0178-cuda-only-v11-release-scope.md). Portable and browser work
remains available separately. Review [Qwen4 experiments](research/qwen4-ptq-multiplane-2026-12-04.md)
as research. The Qwen3.6 campaign and source-identity proposal are historical.
The current Qwen4 release evidence chain still needs its own verified revision,
coverage and independent verifiers. No paid or large-model campaign starts from
this roadmap. See [release evidence](release-candidate.md) for qualification.
