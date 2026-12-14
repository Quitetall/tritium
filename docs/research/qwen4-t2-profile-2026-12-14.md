# Qwen4 P2 + Q8 + T2 profile — 2026-12-14

Development evidence, [work order 1](../plans/0061-qwen4-inference-optimization.md).
No migration branch, alternate compiler, tuning, new quantization or public
interface. **Application replay complete; resident phase measurements pending.**

## What we can already attribute

The actual packed CUDA pilot ran on a shared RTX 4090 (driver 620.85.02)
using reader `dfe58ed9b3afbce37ef8252c8c043718c38cba86` from
[PR #143](https://github.com/Quitetall/tritium/pull/143). Its binary SHA-256
was `351f6f8669f39c5b630aaa78094ef2935469a0c88141e3d272633605a81f2616`.
The model stamp began `e3d78c0e42a4`; checkpoint 21,446,497,199 bytes, T2
payload 10,880,243,712 bytes. The layer files reference HDD storage;
the table is on NVMe. Shared dependencies, cache and VRAM are separate.
These identities are not full source-weight admission. Batch 1, greedy,
thinking and MTP off, context 2048. No explicit pre-read; parity just read
many table rows. Neither device isolation nor cold caches are assumed.

Replayed 34 requests from the saved JSONL. First use and five repeated
counts used 44 prompt tokens and 128 output tokens; all six outputs matched.
The remaining rows are 20 chat and eight GSM8K requests in pilot order.

| Scope | Measurement | Interpretation |
|---|---:|---|
| Metadata / model load | 0.543 / 227.043 s | No GPU kernel attribution yet |
| First visible after load | 365 ms | First count, not a warm chat |
| All request execution | 27.430 s | Sum of model request times; excludes startup |
| Warm repeated count | 157.68 tok/s | Median of five, excludes first token |
| Varied requests | 2,064 tokens / 21.182 s = 97.44 tok/s | Includes prefill and stop handling |
| Chat first visible | 120 ms median / 338 ms p95 | Nearest-rank p95, only 20 observations |
| Prompt length split | 100 vs 308 ms median | 16 below 100 tokens, four at least 100; exploratory |
| Sampled process VRAM | 17,324 MiB | Not a guaranteed peak or a RAM measurement |

Load accounts for **89.0%** of inspection + load + summed request time
in this particular run. Waiting for the first token accounted for 5.106 s
of 21.182 s on the varied requests (24.1%); this includes more than prefill.
The four longer prompts are not a context sweep. Do not extrapolate a
speedup from this split. A separate CLI run took 224 s including startup
and remembered a word over two turns. Of 20 chat checks, two hit their
caps; a third answer exceeded its two-sentence instruction but passed the
keyword check. The eight math questions are a smoke test. The separate
2,850-item MMLU run was **not** packed inference.

During a later, already-running T2 chat load, process counters rose from
3.00 to 10.55 GB of storage reads and 3,046 to 10,086 MiB GPU allocation
between process ages 41 and 132 s. This is a partial passive observation
on a shared machine, not an isolated timing. The process ended before we
observed readiness. No prompt data was sampled. Read time, CPU repack and
upload can overlap. Next compare identical shards on NVMe and instrument
the stages in `Qwen4TernaryResident::load` and `upload_stacked`.

The current worker resets before each prefill (`tritium-ai/src/qwen.rs`).
Its resident path currently gathers host rows, copies step inputs and
returns one token to the host. Graph replay already covers body and head.
Profile these costs, including synchronizations, before changing them.
Do not transplant phase percentages from earlier BF16-table or synthetic runs.

## Reproduce

Set `KEEP` to the project's artifacts/keep directory. The replay needs
Python 3.11+, the original raw.jsonl, pilot.json, launch.json, show.json,
pilot binary and request file. Use a fresh output path for each run.

```sh
PILOT="$KEEP/qwen4-ple-t2-20261214"
REQ="$KEEP/qwen4-foundation-20261213/nvme-0517/mixed-preread/requests.jsonl"
python3 -B scripts/qwen4-profile.py --pilot "$PILOT" --requests "$REQ" --out "$RUN/replay.json"
```

The resident probe requires the T2 reader. Until #143 lands, use an
isolated worktree at the reader SHA above and apply *only* this change's
`crates/tritium-ai/Cargo.toml` example declaration and
`crates/tritium-ai/examples/qwen4_profile.rs`. The two files must match
this profiler checkout. A checkout without T2 support should reject the
checkpoint. No replacement model or fallback is allowed.

```sh
# From the reader checkout. Set TARGET to the external build directory.
NVCC_CCBIN=/usr/bin/g++-14 CARGO_TARGET_DIR="$TARGET" CARGO_INCREMENTAL=0 \
  CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  priority-build cargo build --locked --release -p tritium-ai --features cuda --example qwen4_profile
# From the profiler checkout. Use a time-bounded heavy slot, never a second copy beside a live chat.
CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=6 timeout 1150 heavy python3 -B scripts/qwen4-profile.py \
  --pilot "$PILOT" --requests "$REQ" --binary "$TARGET/release/examples/qwen4_profile" --out "$RUN/resident"
```

Record the actual build tree and overlay; the reader field identifies the
saved pilot, not an attestation of arbitrary binaries. Keep build logs,
UTC, binary and source hashes, events, samples, stderr, and incomplete runs.
Local evidence directory: `qwen4-t2-profile-20261214-0644` under KEEP.
`pilot-replay.json` and `observe.jsonl` are different measurements.

For a storage-only control, stage the 40 layer files, preserved weights and
manifest on NVMe. Reference the same T2 inode and original tokenizer/config.
Run `tritium --evidence off show STAGED` and save the JSON. Add
`--staged-info PATH_TO_JSON` to the resident command above, using a new
output directory. This verifies both sets of bytes before timing, so this
is a **pre-read** run. Do not infer a cold-load SSD speedup from it. For
an A/B comparison use identical preconditioning and the same build in each
arm. Record staging, verification, inspection and loading independently.

The example measures inspection (including reopening the checkpoint and
rendering), CUDA initialization and synchronized load separately. It times
one first and five warm 128-token generations; 127 intervals per warm run
include host gather, copies and the token read, but not text streaming.
It requires repeat token equality and compares decoded text with the
actual pilot. The prefill sweep cycles the prompt IDs, records four trials
per length and takes medians after the first. Executor time includes
transfer and one head step. Five additional eager decode and 256-token
prefill probes use CUDA events around operations. They include instrumentation
overhead and cannot be added to graph timings. Sampled GPU/host telemetry
is not a hardware-counter trace. Nsight bandwidth, occupancy, launch gaps
and stage-specific load costs remain separate open measurements.
