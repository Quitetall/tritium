# BitNet 2B4T greedy inference on the desktop RTX 4090

The 4090 build selected the device-packed cascade automatically. With
an empty tuning cache the median warm request rate was **844.52 tok/s**
and the six rates ranged from 844.20 to 845.86. After calibration the
default cache hit gave **849.73 tok/s**. These are local, single-sequence
development measurements. The 800 target applies to the fixed workload
below. The 1,000 stretch target and any claim of superiority to another
engine remain open.

## Protocol

The production-path binary used the exact source change committed in
`50619e8339e62fd29c667acc39b57a21c1902321` over
`d004488f0e4d239b4a11ad7454844d00e24046a9`. It was built before commit.
[Binary, PTX and diff hashes](identities.csv) identify the artifacts,
including earlier candidates. Measurements used Linux x86-64, an
i9-14900K, GeForce RTX 4090, driver 620.85.02, Rust 1.98.0 on the host,
CUDA 13.5 and Rust 1.99.1 with NVIDIA CUDA Oxide
`6450374d9b346a46c0de11f283ebd4d8db036622`.
The decode PTX built identically in two clean output directories per
target and assembled for SM 75, 80 and 89. Physical execution here was on
Ada only. The packed graph keeps its Ada requirement.

The BitNet b1.58 2B4T I2_S GGUF SHA-256 was
`4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`.
Each fresh process used the [committed six-token prompt](../../../../tools/reference/bitnet_accept.json).
It first dumped the teacher-forced logits, then generated seven independent
256-token continuations. The first output comes from prefill, followed by
255 greedy choices including the final readback. Warm request rate is
256 divided by elapsed prefill plus decode seconds, excluding file I/O,
runner setup, teacher forcing and the first repetition. The decode-only
column uses 255 divided by decode seconds. File read and setup are separate
in the [run log](runs.csv). Runner setup includes CUDA initialization
and allocations through ModelRunner::load. Lazy first-forward work can
occur later. These figures do not measure a network server.

[Individual observations](repeats.csv) retain warmup and all measured
repetitions. Run `python3 -B docs/experiments/bitnet/ada-head-20261223/verify.py`
to recompute the medians and check the records. The local telemetry
monitor checked for competing GPU compute before and during execution.
Host load varied, including load averages above 40. Board power averages
include setup and idle intervals. Do not infer per-token energy savings
from them.

## Head and schedule comparisons

These rates come from two separate experiments. The first used one
binary with explicit layout selection and fixed scheduling, in the
order below. The second used the same device code with device-based
selection, a separate cache and explicit corruption checks.

| Run | Layout | Request tok/s | Decode tok/s | Prefill µs |
| --- | --- | ---: | ---: | ---: |
| pack3BA | Cascade | 834.77 | 853.56 | 7,738 |
| pack3BB | Five-bit | 800.81 | 811.65 | 5,579 |
| pack3BC | Grouped | 815.24 | 826.36 | 5,511.5 |
| pack3BD | Grouped | 813.71 | 825.84 | 5,433 |
| pack3BE | Five-bit | 800.32 | 811.35 | 5,504.5 |
| pack3BF | Cascade | 842.70 | 854.96 | 5,532 |

| Production run | Request tok/s | Decode tok/s | Prefill µs |
| --- | ---: | ---: | ---: |
| Cold cache, fixed schedule | 844.52 | 856.07 | 5,244 |
| Explicit refresh | 850.22 | 862.03 | 5,231 |
| Explicit cache load | 845.21 | 858.45 | 5,798 |
| Automatic cache hit | 849.73 | 861.91 | 5,345.5 |
| Grouped head, separate key | 815.54 | 826.22 | 5,364.5 |
| Malformed entry, fixed fallback | 843.65 | 855.45 | 5,282 |

Both cascade legs beat both five-bit and grouped legs. The original
CPU-packed cascade used a separate sign pass. Fusing residual screening
with exact scoring saved a graph node and a second full scan of bounds.
The final packer builds the fit directly from the resident FP16 table.
The maximum observed process memory was 4,302 MiB with the cascade
and 4,334 MiB with the grouped or five-bit controls in the fixed run.
This is sampled memory. The exact extra persistent allocation for the
cascade is 128,256 × 1,336 bytes. See the
[algorithm and fallback rules](../../../../benches/oxide-parity/decode/README.md#bounded-greedy-fp16-head).

The tuner selected four warps in each projection, prefetch counts
0/64/56/0 for QKV, down, projection and late scheduling, 16 KV blocks
and stripes 64/0/0/64. The full FP16 alternative lost on feedback chains.
Cache reuse was checked twice. A layout change and an incomplete entry
both missed without initiating a search. The small differences between
refresh and cache hits are within observed variability.

[Long-context windows](long.csv) measure repeated 64-step chains ending
at each indicated position. All 5,626 recorded decisions per execution,
including warmup and cursor advances, matched the control.

| End | Original control | Device cascade | Tuned cascade |
| ---: | ---: | ---: | ---: |
| 512 | 638.17 | 667.64 | 676.86 |
| 1,024 | 479.84 | 499.42 | 504.60 |
| 2,048 | 323.90 | 331.55 | 333.68 |
| 4,096 | 195.92 | 199.01 | 197.86 |

The tuned schedule did not improve every window. Long-context attention
remains a bottleneck. The initial split and fused runs include a partial
sequence of five admitted processes in runs.csv. An external compute job
interrupted the sixth and the first long retry could not obtain the
device. Only the later complete ordered sequences support the layout
and schedule comparison above.

## Correctness

All 147 outputs in the timing table matched the Tritium greedy control
through token 256. Every teacher-forced logits dump had SHA-256
`5d30a2ddb3e811e8e8c2687171201fc754ba11b2131b054b15e0df41738e7722`.
The token digest in runs.csv hashes the compact JSON array of output IDs.
The Transformers reference shares the first 109 IDs. The frozen gate
requires 96. Perplexity was 1.403205 versus 1.402832, relative difference
0.0002659, within the existing 1% gate. Eleven real-model tests passed,
including 512-token integer matrix multiplication versus DP4A over
128,256 logits, greedy device selection, paged and dense KV, graph and
eager batching, inactive rows and truncation.

[Audited row counts](retained.csv) retain one trace per layout after
checking seven identical repetitions. Each audit rescored every row
from FP16 for each of 1,785 decisions and checked every retained score
bit and the winning ID. The GPU-packed median was 627 survivors of
128,256, range 35 to 32,648. No candidate cap is imposed. One ordinary
and two instrumented test groups passed, including repeated GPU packing,
an independent CPU reconstruction of both bounds, invalid geometries,
ties, outliers, nonfinite inputs and underflow. Compute Sanitizer
memcheck and synccheck each reported zero errors.

## Reproduce

Use the complete matching [Rust bundle](../../../../crates/tritium-cuda-kernels/README.md),
an empty external OUT directory and an available GPU inside a build
slot. Set MODEL to the verified GGUF and TRITIUM_MODEL_DIR to its model
root. Retain the compiler and device identities. Use separate output
names and an isolated cache. Never damage a shared tuning cache.

```bash
export TRITIUM_CUDA_IMAGES="$IMAGES" TRITIUM_OXIDE_TARGET=sm_89
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export XDG_CACHE_HOME="$OUT/cache" TRITIUM_GENERATE_CHUNK=64
unset TRITIUM_DECODE_EXPERIMENTS TRITIUM_FULL_HEAD TRITIUM_AUDIT_HEAD
cargo build --locked --release -p tritium-benches --features cuda --example gemv_decode
exe="$CARGO_TARGET_DIR/release/examples/gemv_decode"
run_case() {
    TRITIUM_DECODE_TUNE="$2" "$exe" "$MODEL" "$OUT/$1.bin" >"$OUT/$1.jsonl" 2>"$OUT/$1.log"
    sha256sum "$OUT/$1.bin"
}
run_case cold ""
run_case fresh refresh
run_case hit load
run_case default ""
TRITIUM_DECODE_EXPERIMENTS=head4 run_case grouped ""
TRITIUM_LONG_DECODE=1 TRITIUM_DECODE_TUNE=load "$exe" "$MODEL" >"$OUT/long.jsonl"
TRITIUM_GENERATE_CHUNK=1 TRITIUM_AUDIT_HEAD=1 TRITIUM_DECODE_TUNE=off \
    "$exe" "$MODEL" >"$OUT/audit.jsonl" 2>"$OUT/audit.log"
python3 -B benches/oxide-parity/decode/audit_head.py "$OUT/audit.log" "$OUT/cold.jsonl"
cargo test --locked --release -p tritium-nn --features cuda --test acceptance -- \
    --nocapture --test-threads=1 --exact cuda_greedy_matches_transformers \
    cuda_perplexity_within_1pct \
    cuda_decode_greedy_step_matches_host_argmax \
    cuda_truncate_kv_matches_fresh_prefill \
    cuda_imma_prefill_matches_dp4a_bit_exact \
    cuda_batch_and_graph_single_token_bit_identical \
    cuda_batch_decode_graph_argmax_matches_greedy \
    cuda_batch_dead_row_touches_nothing \
    cuda_batch_decode_graph_matches_eager \
    cuda_batch_paged_matches_dense_bit_exact \
    cuda_batch_decode_matches_single
```

For a fixed comparison set the experiment option in turn to
`cascade, head5, head4, head4, head5, cascade`, one value per invocation,
with tuning off. To repeat the malformed-entry check replace only the
single file in the newly created isolated cache with incomplete JSON,
rerun the default case and confirm the log shows no hit or sweep.
For the sanitizer checks run the [head audit tests](../../../../benches/oxide-parity/decode/README.md#audit)
under both tools with `--target-processes all --error-exitcode 42`.
These observations do not qualify another device or approve a release.
