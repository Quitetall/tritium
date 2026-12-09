# Tritium roadmap

Refreshed 2026-12-03 from the plan files and the `Quitetall/tritium` default branch. This file
covers only what is current and what comes next. Shipped milestones (v0.1 through v1.0) and
closed plans 0001–0042 are in the ADRs, the plan files and this file's git history.

## Goal

A ternary runtime that decodes a state-of-the-art model faster than the best integer quants at
comparable quality, on CUDA. The proof target is `Qwen/Qwen3.6-27B`.

## Next, in order

1. **Land the open code work.** PR #73 (seek-backed QTEA fitting), six Dependabot PRs, and the
   failing nightly Miri test.
2. **Capture and score the flagship properly.** An admitted 512×2048 capture, then perplexity
   and task quality for the three-plane candidate against the dense model and a 4-bit quant.
3. **Make a low-plane model coherent.** Allocation work toward 1.6–2 bits per weight. This is
   the only route to a speed advantage over integer quants; at 5.2 bits per weight there is none.
4. **Measure speculative decoding on that model**, and plain decode on a higher-bandwidth GPU.
   The target is 200 tok/s single-stream.
5. **Release v1.1** once the gates in plan 0044 pass under the scope amended by ADR 0178.

## Current state

### Scope decision

On 2026-11-19 the owner limited the current release to **CUDA only**; Metal, ROCm, MCU and
other backends return later. [ADR 0178](./adr/0178-cuda-only-v11-release-scope.md) records it
(2026-12-09) and amends ADR 0033, proposed ADR 0086 and plans 0044, 0049–0053 and 0058: v1.1
declares CPU (the reference path) and CUDA, and Metal, ROCm, MCU, native wgpu, WASI/WASM and
browser WebGPU no longer gate it. The release-evidence tooling follows it: the `browser` gate
is gone, and `native-backends` requires the CPU and CUDA families only. No backend code or CI
job was removed; ADR 0178 lists those decisions as follow-ups.

### Code state (`Quitetall/tritium`, `main` at `cee301bf`)

| Area | State |
|---|---|
| Decode runtime | PR #71 merged 2026-11-20: resident SALT decode, tensor-core prefill, DFlash speculative decoding. Author-measured on a shared RTX 4090 with the three-plane Qwen3.6-27B candidate: 31.6 ms/token plain (about 32 tok/s), 12.4 ms/token speculative (about 81 tok/s), 512-token prefill in 0.95 s. The previous host path was about 1,430 ms/token. |
| Real-model parity for #71 | **Not run on the merged tree.** The 27B bundle needs about 18 GB of VRAM and desktop applications held about 7 GB of the shared 24 GB RTX 4090. |
| Package format and schema | PRs #55 and #56 merged: model metadata, CDDL projection, frozen `.trit` byte layout. |
| Seek-backed QTEA fitting | PR #73 open. The whole branch is merged with `main` and is in CI; ADRs 0171–0177 on this line describe it. |
| Dependency hygiene | PRs #79, #80, #81, #59, #60 merged. Six Dependabot PRs (#82, #84–#88) are open. |
| Nightly sanitizers | Failing since 2026-11-30: Miri fails `automatic_calibration_rule_is_bit_exact_and_bounded` in `tritium-core`. Not investigated. |

### Flagship (plan 0043, Qwen3.6-27B)

- 506 tensor masters were fitted in August 2026, CPU-only, in about 99 hours. They were fitted
  from a one-sequence (2,048-token) capture, which the frozen plan does not admit; it requires
  512 sequences of 2,048 tokens.
- The three-plane candidate is 17.7 GB (about 5.2 bits per weight). Its only quality number is
  a first-logit KL of 0.032 on one prompt. The compact profile (about 7.7 GB) decodes at
  66–74 tok/s but its first-logit KL is 8.6, so it is not usable.
- Decode is bound by memory bandwidth. On a 4090 the three-plane ceiling is about 60 tok/s
  plain; 200 tok/s single-stream needs a coherent model near 1.6–2 bits per weight, a
  higher-bandwidth GPU, or both.
- Open, in order: an admitted 512×2048 capture; candidate scoring (perplexity and task
  quality); the low-plane allocation work that would make a compact profile coherent.

### Open plans

Status is quoted from each plan file. Where a plan carries a second, slice-level status line,
the plan-level one is used.

| Plan | Subject | Status in the plan file |
|---|---|---|
| 0043 | SALT V2 and the Qwen3.6-27B campaign | in progress; claim not achieved |
| 0044 | v1.1 full public release | in progress; claim not achieved |
| 0045 | PyTorch reference conversion | done (`67fb0c9`) |
| 0046 | PyTorch dispatcher, zero-copy CPU/CUDA | in progress |
| 0047 | Hugging Face QAT/PTQ facade | in progress |
| 0048 | Estimator catalog and SALT refinement | in progress |
| 0049 | Portable training manifest | in progress |
| 0050 | Compiled browser training session | in progress |
| 0051 | Whole-model ONNX, packages, Colab | in progress |
| 0052 | Hardened serving and deployment | ready; implementation open |
| 0053 | Model zoo, community, v1.1 release | ready; implementation open |
| 0054 | Frontier-methods integration (ADR 0035) | in progress; empirical gates open |
| 0055 | One schema, one core | no status line; schema and format slices merged as #55 and #56 |
| 0056 | First-principles ternary | interim research note; no status line |
| 0057 | Qwen3.6 official source identity | proposed; awaits owner acceptance of ADR 0046. The plan and ADR are uncommitted in the working checkout. |
| 0058 | Browser full-model assets | proposed (implements proposed ADR 0086) |

### Decisions waiting on the owner

1. Acceptance of ADR 0046, which unblocks plan 0057 slices 3–6.
2. A spend amendment to plan 0043 if the capture and scoring run on rented GPUs. The estimate
   for the PTQ track is $40–90 over about two weeks.
3. Review of research PR #2 (this branch line, 557 commits ahead of `main`), which holds
   the ADRs written since October, up to 0177.
4. Confirmation that "CUDA only" also defers native wgpu, WASI/WASM and Chrome/Firefox WebGPU
   from v1.1, as ADR 0178 reads it (its open question). The release loop can run all three.

## Generated status

`docs/warrants/generated/CORPUS_STATUS.md` is compiled by OpenWarrant (`war admin compile`) and
is not edited by hand. As of this date it shows three draft Warrants and no recorded gate runs,
so it does not yet replace this file.
