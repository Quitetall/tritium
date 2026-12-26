# 0060 — Qwen4 benchmark suite

Status: **IN PROGRESS**, 2026-12-13. [ADR 0193](../adr/0193-inference-api-freeze.md)
freezes inference. [ADR 0192](../adr/0192-unified-developer-experience.md)
governs qualification. Local development only; no release credit or paid runs.

2026-12-14 follow-up: [plan 0061](0061-qwen4-inference-optimization.md)
continues with a [separate T2 profile](../research/qwen4-t2-profile-2026-12-14.md).
Do not pool that profile with the INT8 pilot below.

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

## Second regime — file-backed table with an explicit pre-read

The first mixed-profile development run exposed disk stalls on the HDD.
Retain that run, including any incomplete samples. For a **separate** paired
comparison, after loading each model sequentially read and hash the complete
INT8 table before the first request. Report this cost separately and include
it in time to first response. Use identical prompts, order, caps and scorers.
This is reclaimable OS cache, not guaranteed residency; report its file bytes
in addition to process RSS. Never pool these results with on-demand reads.

**Storage control (2026-12-13).** During the HDD pre-read, only about 2 GiB
remained in page cache after reading more than 12 GiB. For the paired run,
stage the identical INT8 table and its manifest on NVMe, leave checkpoint shards
on the original drive, use `--pre-read` for both profiles, and require a match
against the original table's BLAKE3 as well as each other. Keep SSD staging
outside request timing and disclose the additional scratch copy. Retain the
incomplete HDD runs but exclude them from task scores and paired comparisons.

## Reproduce the local pilot

Run from a clean checkout, with CUDA, Python and pyarrow installed. Use an
unused output directory on persistent storage. The local pilot uses the
original source directory including Hub metadata and manifests pinned in
`scripts/qwen4-foundation-bench.py`. Do not run both models concurrently.

Set `MODELS` to the model parent, `TABLE` to the staged directory containing
`ple-int8.json` and `ple-int8.safetensors`, and `RUN` to the experiment root.
On the workstation, check free space first and use a new scratch directory.
For example, after setting `MODELS` and `RUN`, stage the table once:

```sh
TABLE=$(mktemp -d /mnt/4tb/tmp/tritium-qwen4-table.XXXXXXXX)
timeout 480 heavy /usr/bin/cp --no-clobber \
  "$MODELS/qwen4-35b-a3b-ple-int8/ple-int8.json" \
  "$MODELS/qwen4-35b-a3b-ple-int8/ple-int8.safetensors" "$TABLE/"
```

Run both loads with the same staged table:

```sh
timeout 550 oneoff cargo build --release --locked -p tritium-ai --features cuda --example qwen4_pilot \
  --config 'profile.release.lto=false' --config 'profile.release.codegen-units=16'
timeout 565 oneoff env CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=8 python scripts/qwen4-foundation-bench.py \
  --binary "${CARGO_TARGET_DIR:-target}/release/examples/qwen4_pilot" \
  --checkpoint "$MODELS/qwen4-35b-a3b-ternary-ptq-q8mixers" \
  --ple-int8 "$TABLE" --out "$RUN/mixed-preread" --pre-read
```

Repeat the second command
with the checkpoint suffix `-q8mixers` removed and `--out "$RUN/p2-preread"`.
Omit `--pre-read` and change the output path for the on-demand regime. A
timeout leaves partial JSONL without a summary. Keep it as counterevidence.

Compare two **complete** runs using the same release binary and source:

```sh
python scripts/qwen4-foundation-bench.py compare "$RUN/mixed-preread" "$RUN/p2-preread"
```

After comparing, remove only the two scratch copies and their temporary
directory, never the source.

This replays task scoring and verifies input and output hashes. The reported
task rate includes all 28 request times and excludes setup. Warm repeated
decode is a separate measure. Neither substitutes for matched baselines.

To check every prompt independently with a local Transformers installation:

```sh
python scripts/qwen4-foundation-bench.py prompts --out "$RUN/hf-prompts.jsonl"
TRITIUM_QWEN4_TOKENIZER="$MODELS/qwen4-35b-a3b/tokenizer-compat" \
TRITIUM_QWEN4_PROMPTS="$RUN/hf-prompts.jsonl" \
cargo test --locked -p tritium-ai --test qwen4_prompt_parity -- --ignored
```

## First observations (development only)

2026-12-13, RTX 4090, driver 620.85.02, local evidence under
`artifacts/keep/qwen4-foundation-20261213/`. Both mixed-model trials used
the same 34 requests (SHA-256
`186762d33ce6f5832204f0127988e945f50d8003601b23ffc58b9c3792fa6f14`).
The offline HF comparison matched every prompt (2,970 tokens total).

- `mixed-int8` on `9102109f`: 1.29 s inspection, 240.07 s load, 17.62 s
  to first visible text after load, 3.43 post-first tokens/s on first use.
  Five identical repeats: median 61 ms to first token, 157.95 post-first
  tokens/s. All six responses matched (44 prompt, 128 output, length).
  Ten additional chat requests completed before the 510 s timeout. A
  previously unseen 3-token answer took 4.91 s. The GPU worker was observed
  waiting on file reads. Do not use warm repeated throughput as chat speed.
- `mixed-preread` on `b1320c7c`: 215.41 s load plus 276.55 s pre-read under
  concurrent HDD activity. Only about 265 MiB remained cached shortly after
  the scan. Timed out at 540 s without a completed request. The 20,800,466,144
  byte table hashed to BLAKE3
  `aeb37f8e59eecd37f77e4cc7268d60376eea602a476b5bd105e679f6e510af7e`.

Both runs are incomplete. No aggregate accuracy, profile ranking, or
controlled comparison follows. The paired NVMe run remains next.

## Next gates

- [ADR 0195](../adr/0195-qwen4-ple-t2.md): compare P2 + Q8 with a file-backed
  T2 table. Check the full conversion against the MMLU rows, then use the
  same pilot prompts and scoring. Keep this run separate from pilot v1:
  table format, asset hashes and binary differ. Do not count a dequantized
  MMLU forward as a packed-runtime measurement.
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
