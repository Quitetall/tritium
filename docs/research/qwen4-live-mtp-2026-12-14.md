# Qwen4 live MTP: experimental CUDA comparison

Development only. Extends the [serial control](qwen4-mtp-2026-12-14.md)
and [tree investigation](qwen4-tree-decision-2026-12-14.md), without a
new CLI flag, service, or compiler migration. This branch integrates the
T2, compact, session, prepack, and overlap branches. Nothing is enabled
for ordinary inference. Only the short-context dense-equivalent target is
supported: at most 2048 tokens, batch one, greedy, no QSA state rollback.

## Setup

Use trusted private paths. The result directories must be new. Build release
`qwen4_prepack`, `qwen4_ple_b3`, `qwen4_mtp_target` and `qwen4_pilot` with
tritium-nn, tritium-ai and tritium-cli/cuda enabled. Use the pinned BF16
source and original T2 oracles described in the serial control. The scripts
require PyTorch, safetensors, blake3 and Transformers with qwen4_exp.
`qwen4-mtp-refresh.py` uses the original shard prefixes, downloads updated
tails from the pinned official revision, and checks **complete shard SHA-256s**
before extracting the new drafter. Use an empty exclusive scratch directory.
The child prepack is a fresh index and a hard link on the same filesystem;
both the full T2 conversion and all 80 packed tensors are compared first.

```sh
python scripts/qwen4-prepack-rebind.py "$BIN/qwen4_prepack" "$D2" "$B3" "$OLD_IMAGE" "$OUTPUT"
python scripts/qwen4-mtp-refresh.py "$SCRATCH" "$SOURCE" "$OUTPUT/1207"
python scripts/qwen4-mtp-replay.py --device cpu --depth 3 --source "$SOURCE" \
  --sidecar "$OUTPUT/1207/mtp.safetensors" --preserved "$B3/preserved.safetensors" \
  --trace "$TRACE" --states "$STATES" --out "$OUTPUT/control.json"
python scripts/qwen4-mtp-tree.py "$TRACE" "$OUTPUT/control.json"
```

For `scripts/qwen4_mtp_live.py`, always supply the same source, sidecar,
preserved, trace and states plus `--oracle "$OUTPUT/control.json"`.
Run `--action oracle --device cpu` first. `--action fit --device cpu` checks
full one-step prefix argmax agreement before fitting the two routed expert
stacks as two residual ternary planes, four threshold/mean updates per
G128 group per plane, FP16 gains and canonical SALT D2. Use a fresh
`--out "$OUTPUT/p2.json"` and repeat the oracle with
`--compact "$OUTPUT/p2.json"`. The compact draft still needs the BF16
parent for non-routed weights. The Python implementation unpacks only
selected experts, and is a reference, not a fused packed matrix kernel.

## Measured comparison protocol

Set `TRITIUM_QWEN4_VERIFY=1`, `TRITIUM_QWEN4_PREPACK` to the new pin,
`TRITIUM_QWEN4_PREPACK_OVERLAP=1`, `CUDA_VISIBLE_DEVICES=0`, eight Rayon
threads. First run the fixed 34-request qwen4_pilot and check it against
the parent. Run the live script with the same common arguments and
`--action bench --device cuda --target "$BIN/qwen4_mtp_target" --checkpoint "$B3" --requests "$REQUESTS" --blocks 5 --out "$OUTPUT/bf16-live.jsonl"`.
Repeat with the compact draft under a different output name. Schedule
each as a bounded, isolated job. Use a quiet GPU, no competing chat.
Do not combine these two processes' workloads with any other GPU job.

The Rust target owns the exact token history and prefill, captures each
HC row, and runs causal blocks of 1–4 rows with the original row kernels
and vocabulary head. A miss restores the device convolution and recurrent
buffers, rewinds the KV watermark, restores the host n-gram history, then
replays committed inputs. Rejecting a token never commits it. The Python
drafter keeps GPU-resident weights and position-indexed KV and overwrites
provisional positions with the target residuals. IPC copies, host gathers,
draft computation, rollback and synchronization count in wall time. A
client interruption invalidates the benchmark process, not a chat session.

The test checks forced HC states and continuation after deliberate misses,
then calibrates depths 0–3 on three non-pilot prompts. The best nonzero
depth by expected decisions per second is compared against serial in
five ABBA blocks over the same ordered pilot. A separate adaptive pass
may select off. Serial uses ordinary prefill and step, no per-token IPC.
Primary metric is visible output tokens (excluding stop IDs) divided by
total warm request wall seconds per leg. Report paired block differences
with 95% t interval. Times are token availability, not user-visible
detokenized deltas; no load time in the throughput denominator. Keep
failed runs. Never substitute offline acceptance or launch counts for
end-to-end speed, and leave speculation off absent a verified gain.
