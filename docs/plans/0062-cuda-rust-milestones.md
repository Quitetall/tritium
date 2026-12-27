---
format: openwarrant/1.0
profile: plan
---

# 0062 — CUDA Rust migration and inference milestones

Status **OPEN**, 2026-12-23. [ADR 0205](../adr/0205-ada-migration-criteria.md)
defines the scope. The RTX 4090 is sufficient for both A and B. Record
separate results for each milestone and physical architecture. Keep
compiler migration and optimization in distinct changes as required by
[ADR 0196](../adr/0196-qwen4-inference-optimization.md) and
[work order 0061](0061-qwen4-inference-optimization.md).

## Milestone A

**Native CUDA Rust, including complete CUDA C++ removal.** Work from
the [kernel build and validation guide](../../crates/tritium-cuda-kernels/README.md).
The following checks apply to the candidate revision.

1. Build the complete SM 75, SM 80 and SM 89 bundles twice in fresh
   directories with the pinned Rust producer. Compare bytes, assemble
   for each intended target with `ptxas`, and verify digests, launch ABI,
   installation, selection, rejection and distribution. Keep the isolated
   qualification image subject to its existing arming rules.
2. On the 4090, test the native SM 89 bundle and explicitly load each
   portable bundle in a matching consumer. Verify actual image identity
   and dispatch. Exercise supported paths against independent Rust
   references, including boundary and tail cases, graph replay, model
   conformance, Compute Sanitizer memcheck and synccheck. Preserve
   numerical tolerances, exact decisions and the existing paired parity
   criteria. Keep Ada-only dispatch restricted and test its fallbacks.
3. Before retiring any historical control, map its operations to their
   Rust replacements, independent oracles, applicable target results and
   preserved counterexamples. Cover packed GEMV and GEMM, attention and
   KV, routing, sampling, SALT, TQ2, QTEA, semantic operations, Qwen 3.5,
   Qwen4, DFlash, BitNet, training and EAT-O. Include checkpoint and
   resume tests. Missing replacement evidence keeps that control open.
4. Remove covered files and their inventory entries together. The
   [historical source tree](https://github.com/Quitetall/tritium/tree/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels)
   remains recoverable in Git. At final removal retire the archive
   exception and enforce the empty source set in CI. Require
   `just cuda-source-free` on a clean committed checkout. Reject embedded,
   generated or renamed CUDA C++ and remove obsolete compiler paths.
   Check source packages and wheels as well as the checkout.
5. Run `just nvcc-free`, the compiler and image rejection tests and
   `just cuda-runtime` against real Rust bundles. Preserve the full CUDA
   suites beyond the traced subset. Verify specialization, cache
   invalidation and safe fallback, update installation and reference
   documentation, and recheck the integrated revision on yellow.

The [retirement report](../experiments/cuda/retirement-20261227/README.md)
records the per-target checks behind deletion. The [replacement map](../experiments/cuda/ada-replacements-20261224/README.md)
preserves the historical interfaces outside the consumer. The clean-tree
source check is required in CI. Run the build and runtime traces separately
to establish compiler independence and device execution.

## Milestone B

**Sustained, single-sequence, end-to-end inference on the RTX 4090.**
Use clean repeated runs, matching input and model identities, and the
established quality and timing contracts. Exclude contended runs.

| Workload | Required rate | Protocol |
| --- | ---: | --- |
| Qwen4 35B A3B P2 + Q8 + T2/B3 | 150 tok/s | [34-request pilot](../../benches/oxide-parity/qwen4/README.md#measurement), repeated warm mixed rate, first use reported separately |
| BitNet b1.58 2B4T I2_S | 800 tok/s | [Six warm requests](../experiments/bitnet/ada-head-20261223/README.md#protocol), including prefill and all 256 outputs |

Keep Qwen4 serial and speculative results separate. Require token and
response agreement, rejection-state checks and acceptance reporting.
Retain the independent five-block ABBA comparison to the pinned historical
executable. Both warm mixed and chat must improve by more than 2.5% with
a positive lower paired 95% bound for that gate. Report the absolute
targets and the paired verdict separately. Keep BitNet greedy, perplexity
and long-context controls. Report first-token latency, prefill, loading,
memory, context scaling, concurrency and power where measurable. Record
differences in hardware, model, placement and quality for external engine
comparisons. A speed threshold alone establishes no SOTA claim.

## Milestone C

Continue SALT execution and quality research, EAT-O comparisons and the
200 and 1,000 tok/s stretch targets for Qwen4 and BitNet respectively.
Open research questions do not delay A or B. Adopted changes still need
the relevant production and quality checks.

## Separate physical qualification gate

| Physical hardware | Required run | Initial status |
| --- | --- | --- |
| Turing | Matching SM 75 bundle on Turing | UNKNOWN |
| Ampere | Matching SM 80 bundle on Ampere | UNKNOWN |

On each physical device verify the GPU identity, driver, image, IMMA
tails, SALT integer and FP16 paths, semantic operations, DFlash, graph
replay, training, model conformance and sanitizers. Record each independent
verdict. Keep failures and missing coverage visible. These checks remain
required for claims about those devices, independently of source deletion
and the 4090 verdicts.

## Evidence and integration

For each run retain the source and working diff, commands, device and
toolchain identities, PTX and binary digests, inputs, outputs, contention,
raw results, failures and decision. Keep large artifacts outside Git.
Use independent verification where required. Run the fast gate on each
commit and verify merged ancestry on yellow. These milestones grant no
permission to promote green or main, activate a release or arm a fault.
