# 0060 — Qwen4 benchmark suite

Status: **IN PROGRESS**, 2026-12-13. [ADR 0193](../adr/0193-inference-api-freeze.md)
freezes inference. [ADR 0192](../adr/0192-unified-developer-experience.md)
governs qualification. Local development only; no release credit or paid runs.

## Pilot v1 — fixed before measuring

Use the release-mode Rust tritium-ai facade, CUDA:0, batch 1, greedy, thinking
off, no MTP, context 2048. One fresh process per profile. No clearing OS page
cache. Use Qwen4-35B-A3B (local HF metadata revision
`849378c8db0d4537b7c6731738147378729d8920`, not independently admitted).
Start with two planes + Q8 mixers/shared expert + file-backed INT8 PLE. Follow
with two planes + the same INT8 table. Compare BF16 PLE separately. Keep the
third-plane research variant outside the frozen product interface.

1. Time metadata and model loading separately. After loading, repeat one fixed
   counting request with a 128-token cap once for first use and five times warm.
   Report time to first token and visible text, total request time, actual
   token counts, and median warm post-first-token throughput. Use
   (completion tokens − 1) / (elapsed − first token), including the final
   stop check and detokenization. Report short/empty responses explicitly.
   Require matching text, counts and finish reason for repeated greedy requests.
2. Run all 20 existing chat sanity prompts in file order using their own caps
   and the first eight GSM8K test questions with 512 new tokens each. No
   retries or sample replacement. Reuse the existing scorers, keep each output
   and identify truncations. Do not tune on test examples. These small
   diagnostics do not estimate benchmark-wide accuracy.
3. Record source revision, binary and input hashes, device, sampled process
   GPU footprint, host peak RSS and checkpoint/table bytes separately. Reject
   incomplete, misordered, inconsistent or mismatched runs. Keep raw data
   even when checks fail. A local file identity or manifest hash is not a
   full payload verification. A process-first run is not a disk-cold run.

## Next gates

- Cross-check exact prompt IDs and both stop IDs against the existing JSONL
  engine and HF reference. Add prefill/context sweeps and wall-clock CLI,
  managed HTTP and concurrent latency; keep device timing separate.
- Freeze Qwen4 full weight/tokenizer/table hashes, expert routing and MTP
  coverage, immutable splits, PTQ/refined tracks and comparable baselines
  before formal scoring. Audit actual Q4_K_M (local copy is requantized from
  Q8), Q8_0, BF16 and reproduced ternary controls, offload and KV settings.
  Report all disk/host/VRAM bytes including non-ternary parts and absent rows.
- Extend the [task harness](../research/qwen4-task-bench-2026-12-05.md)
  to matched MMLU, GSM8K, sandboxed HumanEval, chat, perplexity, KL and
  agreement with the held-out reference and its noise floor. Preserve the
  six-task gate, uncertainty and independent reproduction requirements of
  [plan 0043](0043-salt-v2-sota-campaign.md). No extrapolation from pilot.
- Profile the gaps before changing performance or quality algorithms.
  Keep clean installs, parity and recovery work on [0059](0059-tritium-foundation.md).
