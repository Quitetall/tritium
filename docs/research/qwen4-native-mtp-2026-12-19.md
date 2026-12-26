# Native Qwen4 MTP: experimental short-context benchmark

Extends the [live benchmark](qwen4-live-mtp-2026-12-14.md) for the exact
P2 + Q8 + T2/B3 35B A3B target. The native benchmark bypasses serving;
an optional pinned profile exercises direct inference separately. No change
to inference defaults or to the separate compiler migration. Requires a
quiet CUDA device. This benchmark is not a qualification receipt.

The Rust owner runs both graphs on one stream. Draft projections read the
selected BF16 or P2 routed matrices directly. The P2 kernel consumes two
D2 bytes per lane per plane, with little-endian FP16 gains per 128 inputs;
no intermediate dense matrix. The shared expert stays BF16. The draft
uses FP32 arithmetic with the existing CUDA HC, attention, routing, and
target vocabulary kernels. This can change draft decisions relative to
the Python BF16 reference; agreement must be reported separately. Only
target decisions are authoritative.

Prompt body rows advance draft KV with shifted embeddings. Verification
leaves HC rows in device scratch. A proposal miss restores recurrent
and convolution buffers via a cached graph and rewinds host PLE history
and KV position. Native verification records per-layer projected QKV and
gate rows. A miss replays only the committed convolution, prep and
recurrence steps, using scratch for the PLE residual add. The diagnostic
readback path retains full replay as a reference. Draft KV positions past
the last committed pair are overwritten from target features at the
next round. Only IDs and host embedding/PLE inputs cross devices during
timed generation. The explicit trace preflight reads HC for comparison.
QSA, sampling and cross-request reuse are out of scope.

## Reproduction

Use a trusted local draft and the matching child digest from the P2
receipt; the benchmark does not authenticate external data. Use the
same requests, target traces, model, and prepack pin as the prior run.
The preflight verifies every recorded target HC hash and forced
continuation, records one-step draft predictions (null means a draft stop),
then tests depths 1, 2, and 3 on disjoint warmup prompts. Use a fresh
output file per invocation.

```sh
cargo build --release --locked -p tritium-nn --features cuda,tokenizer --example qwen4_mtp_native
export CUDA_VISIBLE_DEVICES=0 TRITIUM_QWEN4_VERIFY=1 RAYON_NUM_THREADS=8
export TRITIUM_QWEN4_PREPACK="$IMAGE" TRITIUM_QWEN4_PREPACK_OVERLAP=1
"$BIN/qwen4_mtp_native" "$B3" "$DRAFT" - "$TRACE" "$REQUESTS" 5 1
"$BIN/qwen4_mtp_native" "$B3" "$DRAFT" "$P2" "$TRACE" "$REQUESTS" 5 1
```

Use depth 1 for the primary comparison to match the prior forced setting.
A = ordinary serial decode; B = native speculation. For each variant run
five ABBA blocks of all 34 requests. Each leg's wall throughput is total
output tokens excluding stop IDs divided by summed request time, including
rendering, prefill, draft, verification and rejection work, excluding load,
JSON serialization and detokenization. Compute paired differences across
blocks and 95% t intervals. Report warm count decode and chat separately.
Do not pool variants or treat a comparison with an earlier binary as a
same-run speedup. Failure, contention or loss of exact parity invalidates
a timing claim. Leave speculation off absent a verified net improvement.

## Adaptive experiment and opt-in dispatch

Replace the final depth with `auto` for the five-block comparison. Median
serial step time and median round times at each depth come from three
separate warmup prompts (minimum eight samples each). The request starts
at depth one if predicted throughput beats serial by 2.5%. After three
and six consecutive full hits the controller can also choose depths two
and three. It compares expected committed tokens per second, using a
geometric survival estimate, with 20% updates to acceptance and cost.
Stops count as lost capacity. A serial step retires the draft for the rest
of the request. The JSONL `adaptive` flag distinguishes adaptive legs from
serial controls; use each round's depth, not the top-level zero.

### Replay and pin an adaptive calibration

Run the [offline verifier](../../scripts/qwen4_mtp_audit.py) on the complete
five-block `auto` log. Use the original 14 forced traces as `TRACE` and
the CPU BF16 replay (`refreshed-cpu.json`) as `CPU`. The latter measures
draft disagreement separately from the required target decisions.
The verifier needs Python 3.11 or newer. Profile creation also needs
the Python `blake3` package. Use a new path for `CHECKED`.

Keep the sibling `.samples` and `.log` files from the same monitored run.
Sample every 1.5 seconds. A gap of three seconds or more invalidates the
replay. Each sample records UTC, GPU readings, CPU pressure, the PID,
executable and memory of each compute process, and competing clients. The log
records the physical GPU, start, each completed block and leg, and exit
status. Keep the original admission and contention checks in the launcher.
Replay can only check recorded samples.

The trusted launcher manifest maps the raw file stem to the exact command
in `commands` and absolute input paths to SHA-256 in `sha256`. Include
the binary, target manifest, prepack index, both drafts for P2, traces,
CPU control and requests. The profile builder checks those inputs and
independently recomputes the report, including the five paired samples
per metric. A consistent change to every leg must still fail. The serial
pin covers the ordered request IDs, rendered prompt IDs, output IDs
including stops and consumed positions from the first serial leg of the
[December 14 pilot](qwen4-live-mtp-2026-12-14.md). Profile creation does
not authorize a performance or release claim.

```sh
python3 -B scripts/qwen4_mtp_audit.py "$RAW" "$REQUESTS" "$TRACE" "$CPU" "$CHECKED"
python3 scripts/qwen4-mtp-profile.py "$RAW" "$CHECKED" "$REQUESTS" "$IMAGE" "$DRAFT" "$OUT" "$INPUTS" --compact "$P2"
TRITIUM_QWEN4_MTP_PROFILE="$OUT/$HASH" "$BIN/qwen4_pilot" "$B3" < "$REQUESTS"
```

Keep the prepack and verifier environment from above. Profile path is
absolute, filename the BLAKE3 of its contents. The same CUDA name, pinned
prepack, draft bytes and 2048 context are required. Allow 22,000 MiB
after CUDA initialization plus 3 GiB free after target load (4 for BF16).
Mixed and relevant subgroup must each gain over 2.5% with positive lower
paired 95% bound. The short-budget proxy uses chat, the >256 budget proxy
the eight 512-cap math prompts; not a guarantee for arbitrary workloads.
Prefix reuse, other stop sets and absent or invalid profiles stay serial.
No public flags or changes to the installed launcher. Unset the profile
and verifier at process start to roll back.

## December 19 development measurements

One RTX 4090, driver 620.85.02, Linux x86-64, P2 routed draft. Fixed
screens, one block each at 6da9102e, serial → trial mixed tokens/s:
K1 119.07 → 131.30, K2 107.84 → 135.06, K3 119.09 → 140.41. K2 first
serial pass was 97.06 versus 118.62 at end. Do not rank from single blocks.
All 408 prompt/output/position signatures matched the prior serial control.

Native auto at 997ecc44, five uninterrupted ABBA blocks, 680/680 exact:

| tokens/s | serial | auto | paired difference 95% interval |
|---|---:|---:|---:|
| Mixed | 116.09 | 143.44 | +23.71 to +31.01 |
| Chat | 101.21 | 110.91 | +3.85 to +15.54 |
| GSM8K | 119.62 | 148.09 | +24.69 to +32.25 |
| Warm counting | 142.49 | 227.51 | +82.35 to +87.70 |

Excluding block one: mixed +22.13%, chat +7.38% (sensitivity only).
Chat p95 token-availability gap increased 9.10 → 14.67 ms. Peak sampled
process VRAM 18,908 MiB. Dynamic depths 0/1/2/3: 2815/4317/2572/2825
rounds. No sampled concurrent compute in included trials. CPU load varied.
This measures repeated prompts, not accuracy or generalization.

Direct `qwen4_pilot` at 2bf43b67 includes detokenization and streaming.
Three consecutive passes per process, separate serial and profiled loads,
204/204 responses identical including finish reason and usage. Aggregate
mixed 109.06 → 114.80; chat 92.56 → 89.05. Individual profiled passes
104.93/132.54/110.39 mixed. Variable host I/O, no paired serving claim.
Keep the profile experimental. A matched, interleaved direct serving gate
with cold and warm I/O controls is still needed before rollout.
