# Native Qwen4 MTP: experimental short-context benchmark

Extends the [live benchmark](qwen4-live-mtp-2026-12-14.md) for the exact
P2 + Q8 + T2/B3 35B A3B target, no session or serving dispatch. No change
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
and KV position. Only committed inputs replay. Draft KV positions past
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
