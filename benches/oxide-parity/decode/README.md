# BitNet single-token CUDA Oxide graph

This opt-in benchmark covers all kernels executed by the captured M=1
BitNet 2B4T forward graph, the two greedy argmax launches and prompt prefill.
Rust prefill uses the batched dp4a kernel for every prompt length and the
ordered, warp-per-head attention route. The original pilot settings below
describe the development benchmark. For the normal Rust image selection,
see the [kernel crate](../../../crates/tritium-cuda-kernels/README.md).
Concurrent sequences, speculative verification, other KV formats, training
and other model families need their own checks.

## Reproduce

Use a complete [Rust kernel bundle](../../../crates/tritium-cuda-kernels/README.md#build-and-install-a-target-bundle)
from the same checkout. Set IMAGES to the unpacked directory containing
SHA256SUMS, OUT to an empty external directory and MODEL to the BitNet
2B4T GGUF file. Use a build slot and a free Ada device. The five-trit
kernels in compact.rs use a separate residual epilogue. The control
graph, fused projections and packed decode all run Rust kernels.
The benchmark compares the general graph (base), combined dispatch and
fusion (both), full vocabulary scan (exhaustive) and screened head (rust).
The build checks every image against the pinned digest. Remove any
legacy per-module PTX overrides before building.

```sh
export CARGO_TARGET_DIR="$OUT/host"
export TRITIUM_CUDA_IMAGES="$IMAGES" TRITIUM_OXIDE_TARGET=sm_89
unset RUSTUP_TOOLCHAIN RUSTC_BOOTSTRAP
cargo build --release --locked -p tritium-benches --example gemv_decode --features cuda
mkdir "$OUT/results"
bash benches/oxide-parity/decode/run.sh "$CARGO_TARGET_DIR/release/examples/gemv_decode" "$MODEL" "$OUT/results"
python3 benches/oxide-parity/decode/report.py "$OUT/results"
```

Use the same model and acceptance tests as the [graph pilot](../gemv/README.md).
Run in a build slot. For the model-backed CUDA tests set TRITIUM_MODEL_DIR
to the parent of bitnet-2b4t-gguf. The cache test also needs
blut/data/drafter-8L768-s3.gguf. Check the log for skips.

```sh
TRITIUM_GEMV_PILOT=rust cargo test --locked --release -p tritium-nn --features cuda --test acceptance -- --nocapture --test-threads=1 cuda_greedy_matches_transformers cuda_perplexity_within_1pct cuda_truncate_kv_matches_fresh_prefill
```

## Device-resident greedy generation

With the current Rust image and screened target, the existing
`decode_greedy_chain` and cancellable variant feed each selected ID
directly into the next graph replay. The host queues one replay per
step, uploads one control header and reads one ID array per chain.
The last kernel writes the selected ID, updates the position and switches
attention widths at bucket boundaries. EOS is included once. Remaining
replays freeze the input and return sentinel IDs. Cancellation drains
outstanding work without publishing a new KV watermark. The full-logit
path, older images and the drafter retain the previous chain implementation.

For the benchmark, set `TRITIUM_GENERATE_CHUNK=64` for up to 64 tokens per
transfer. Use 1 (default) for per-token greedy steps. The fixed-length
benchmark disables EOS termination and includes the final readback in
elapsed time. Use the per-token path for the exhaustive head audit.
The serving generator keeps its existing streaming chunk limits.

## Packed target experiments

Use the current pinned Rust image and set `TRITIUM_DECODE_EXPERIMENTS` to
one or more of `fuse,keys,head4,head5,cascade` separated by commas.
Unset it for automatic selection. Pick at most one head. All explicit
head choices conflict with `TRITIUM_FULL_HEAD`. These options apply to the
2560-wide target. Each combination
has a separate tuning cache. Use `TRITIUM_DECODE_TUNE=off` for fixed
launch geometry when comparing the options.

* `fuse` uses one cooperative launch for each of QKV and gate/up. Block
  zero computes the canonical activation normalization and quantization.
  Other blocks prefetch packed rows. All 120 blocks cross a grid barrier
  before consuming the shared result from the existing device scratch.
  This saves two launches per layer and retains the global activation
  scratch. The driver must support cooperative launches and the grid
  must fit. Do not combine with the older `TRITIUM_FUSE_QKV=1` pilot.
* `keys` mirrors keys as [tile, KV head, component, lane] with 32 tokens
  per tile. Warp lanes read adjacent keys at the same component. Values
  already have contiguous output columns and stay in the canonical arena.
  RoPE writes both key layouts. After prefill or other canonical writes
  the next graph step refreshes missing rows. The mirror costs 300 MiB
  for 30 layers at capacity 4096. Rollback truncates its valid prefix.
* `cascade` selects the [two-stage filter](#bounded-greedy-fp16-head)
  used on the desktop RTX 4090. `head5` selects the previous five-bit
  filter, still the default for other eligible devices.
* `head4` uses 40 groups of 64 FP16 weights per row. The current
  image stores the FP16 minimum and maximum in each metadata word,
  with two unsigned codes per byte. Four consecutive groups form
  one u32 per lane. This layout reads 1440 bytes per row.
  For the new image let s = (max - min)/15 and M = max(abs(min), abs(max)).
  The radius is the sum of (0.501 s + 0.00005 M) times each group
  activation L1 norm, plus 1e-25. Nearest rounding costs half a step.
  The magnitude term covers endpoint arithmetic, the estimate and the
  exact dot even for constant groups. Only the estimate uses explicit
  FMA and multiplication by rounded 1/15. Each dot has fewer than 100 FP32
  roundings on a path (relative error below 0.000006 when normal).
  Subtraction and reconstruction cost less than 0.000002 M, leaving
  slack for norm and final endpoint rounding. As with the five-bit
  screen, the absolute term covers underflow.
  Nonfinite rows and unsafe norms force full evaluation. Every surviving
  row is rescored from FP16. Use the head audit to measure total logical
  reads, since extra survivors can erase the screening savings.
  Do not combine with `TRITIUM_FULL_HEAD=1`.

For long contexts, append `long` to the attention checker invocation.
It checks both layouts against split attention and alternates their
order in six rounds of 128 launches. Each line gives context, stripe
width (0 means adaptive), round, tiled flag and microseconds per launch.
These repeated reads use warm caches. Exclude round zero.
For full-model measurements set `TRITIUM_LONG_DECODE=1` on gemv_decode
with the GGUF as its only argument. Compare unset experiments against
`keys`. Each process grows one prefix, then replays the final 64 tokens
of each supported window through 4096 seven times. Exclude repetition
zero and verify the JSONL tokens including the intervening chains.

Run the existing attention checker with the extra argument `tiled` to
check incremental mirror construction and all target stripe widths.
Run the QKV checker with the extra argument `coop` for both cooperative
projection sizes. The standard commands below still exercise the baseline.

## Native decode tuning

Build the current decode image, select the Rust graph and set
`TRITIUM_DECODE_TUNE=on` to tune once on an idle Ada GPU. Use `load`
(default) for a cache-only lookup, `refresh` for a new sweep or `off`
for the original geometry. Use `split` for a fixed split prefetch
schedule. Attention issues ten 128 KiB output requests followed by
38 gate/up requests. The following FFN normalization requests the
remaining 64 chunks of 32 KiB, starting at the first untouched byte.
The tuner also compares other partitions with early-only plans.
Its v5 cache rejects overlapping or out-of-range requests.
This setting is independent of IMMA tuning.
The drafter and older pinned images keep their existing geometry.

The cold sweep uses an empty KV arena and a synthetic token before graph
capture for serving. It replays the 30 transformer layers at several prefix
lengths. The early search runs the trunk only. Candidate hidden vectors must match the untuned
graph bit for bit. CUDA events measure the median of three batches of
three replays. The search starts with complete projection schedules, then
crosses the attention weight and KV prefetch budgets, then explores packed
GEMV warp counts and pairs of QKV and down budgets. Every plan is measured
with adaptive, 32-, 64- and 128-column attention. It keeps one graph-wide
projection schedule and selects the fastest width within that schedule
for lengths 1–64, 65–127, 128–255 and 256 or more. The last bucket uses a
384-token probe when capacity permits.

Finalists replay the full graph in forward and reverse order at the
bucket edges and at 1024, 2048, 4096 and the actual capacity where
available. With the bounded greedy head, each plan competes with an
exhaustive FP16 alternative through the same argmax pair. Fixed-position timing sets the
feedback cursor to -1 so repeated launches never advance the prefix.
Compare all hidden-state bits, every retained logit, all maximal ties and
the selected ID with the baseline exhaustive graph. Reject nonfinite
references and invalid times. A failed driver operation propagates. When
there is no verified winner the fixed schedule remains in effect.

After the fixed checks, feedback-capable finalists also generate 24
tokens each from three independent single-token seeds. An exhaustive
reference forward selects the greatest index on ties and supplies every
expected token. Each graph gets a fresh position-zero control block for
every chain. CUDA events time the three repeated chains per seed, and
the tuner uses their median. The cursor and all generated IDs must match
on every repetition, in both orders. The final score adds those chain
times to the sum of the fixed-position timings. An exhaustive head must
win both overall and on the chains to replace a verified screened head.
If no screened schedule validates, retain the fixed path. This avoids
learning the head choice from one repeated synthetic activation. The
older v4 cache cannot be reused.

The default lookup never starts a sweep. A fresh cache needs no model
hashing. A populated cache or explicit calibration hashes model parameters
while host copies are available, including the packed projection bytes.
Keys also cover source identity, driver, GPU UUID, compute capability,
image digest, geometry, capacity, numerical tier and options. Entries
under `$XDG_CACHE_HOME/tritium/bitnet-joint-v5` (or `~/.cache/tritium/bitnet-joint-v5`)
are disposable. A malformed, oversized or modified entry is a miss.
Calibration is skipped on nonempty caches or capacities below 256.
Verify first-load cost and steady-state throughput separately on a free
device. A cache hit alone supplies no performance evidence.

## Launch contracts

Rust mode refuses incompatible geometry before capture. The target uses 30
layers, f32 KV, 20 query heads, five KV heads, 128 dimensions per head,
context up to 4096, a 2560-wide hidden state, a 6912-wide FFN and 128256
vocabulary rows. The eight-layer drafter uses 12 query heads, three KV
heads, 64 dimensions per head, hidden width 768 and FFN width 2048.
The captured grid reserves one 256-thread block per 32-column stripe.
By default the live KV length selects 32 columns per active block through token 64,
64 columns at lengths 65–255 and a full head from length 256. Unused blocks
return before the first barrier. Each output warp writes a different
32-column stripe and can load the first 128 values
per lane before the denominator is ready. All dot products, the denominator
and the value accumulation retain their original order. On the packed target,
Up to 64 extra blocks issue L2 prefetch hints for the output and gate/up weights
during attention. Each of their 256 threads requests four 128-byte lines.
Normalization skips these two projections. By default it requests all 60 blocks
of QKV weights and the first 96 blocks of down weights (32 KiB per block).
The target defaults to 21 additional 256-thread blocks during RoPE.
Each thread requests one 128-byte line from each committed K and V prefix
(up to 5,376 lines each). The current token is excluded. These are cache
hints only. The drafter does not use these prefetch blocks.

Before capture, Rust mode packs the target's QKV, gate/up, output and
down projections on the CPU. Each byte holds five trits 128 columns
apart. Four 128-byte groups cover width 2560. Eleven groups cover 6912,
with the final 128 padded columns excluded from activation reads.
Each warp extracts the trits using powers of three and byte permutations,
accumulates four independent signed dp4a sums and reduces them with integer
redux. The screened greedy graph also captures both argmax launches.
The residual epilogue supports aliased input and output. The original
TQ2 buffers stay available for prefill and other paths. The extra target
buffers require 30 × (20224 × 512 + 2560 × 1408) bytes, or 399.375 MiB,
plus transient host packing space. Startup and packing are outside the
warm decode measurement. The drafter keeps TQ2 projections.

Normalization
uses the canonical 256-slot reduction. For the 2560-wide target decode
each thread owns ten elements and retains them through quantization.
The 6912-wide fused FFN gate uses 27 elements per thread in the same
256-thread layout.
The first warp finishes the sum in the original tree order. Warp maxima
use disjoint scratch so the sum remains readable. ReLU squared, gating, normalization
and quantization share a kernel for the FFN. The host supplies dynamic shared
memory for the full row or attention context. The head reads f16 weights
in groups of eight warp-strided loads per lane. Both validated widths are
multiples of 256. Each lane keeps the original f32 accumulation order.
Greedy selection prefers the highest index on ties.

Each run compares baseline, mixed, exhaustive Rust and screened Rust in forward and reverse
order. Each mode gets two warmups and twelve measured generations. The
script requires byte-identical teacher-forced logits and the report checks
greedy traces. The stored Transformers reference is a separate comparison.

## Bounded greedy FP16 head

The 2560-wide packed target screens greedy steps and device feedback
chains. Prefill, full logits and the drafter retain the exhaustive FP16
head. Set `TRITIUM_FULL_HEAD=1` for exhaustive greedy selection. The
tuner checks the hidden states, every retained logit, the winning ID and
seeded feedback chains before caching a schedule. The layout identity
is part of its key. See the [paired measurements](../../../docs/experiments/bitnet/ada-head-20261223/README.md).

### Desktop RTX 4090

One 160-thread block per row builds both stages on the GPU from the
existing FP16 table. A row stores 960 bytes of three-bit codes and
320 bytes of residual signs. The 52 metadata bytes hold twenty FP16
scales, two FP32 bounds and a row correction. One extra FP32 estimate
per row gives 128256 × 1336 bytes. The FP16 table remains authoritative.

The first estimate uses 128-column groups with half-integer levels
from −3.5 to +3.5. The second adds the fitted row correction times
the sign of each residual. The warp considers the second stage only
when the first bound could still beat or tie an **exact** cutoff.
The cutoff is the best finite FP16 dot among 16 estimated candidates.
A poor estimate can increase work. It cannot raise this cutoff above
the true maximum. The first estimate slot now holds that cutoff, so
row zero bypasses sign correction. Every surviving row is scored with
the original ordered FP16 dot. Selection retains the highest tied ID.

For the stored fit q and original row w, the scalar error is bounded
by ‖h‖₂ ‖w − q‖₂. The packer measures this residual again after the
sign correction. It adds 8e-5 times the sum of the two operand norms
and, for stage two, 8e-5 times 51 times the correction magnitude
(√2560 < 51). Both dots and the squared-norm reductions have fewer
than 100 roundings per dependency path, giving a normal FP32 error
factor below 6e-6 per path. The padding covers reduction and subtraction
errors, scale reconstruction and endpoint rounding. The kernel adds
1e-25 for underflow. A nonfinite row, invalid estimate or squared hidden
norm outside [1e-24, 1e36) forces an exact read for the uncertain row.
The audit reports final survivors. Exact intermediate traffic requires
a separate trace of the first-stage survivor count.

### Five-bit control

The copy, scale and estimate buffers cost 128256 × (1600 + 8) bytes.
Each lane packs 16 offset codes into five 16-bit words. The words are
interleaved across the warp for consecutive addresses. The existing
logits buffer holds upper bounds and then the retained exact scores.

For a row with scale s = max(abs(w)) / 15, the host rounds w/s to
the nearest integer q in [-15, 15]. A warp estimates the score as s times the
ordered dot of q and the hidden vector h. The interval radius is
0.505 × s × sum(abs(h)) + 1e-25. Each of 16 warps selects its highest
estimated row and recomputes the FP16 score. The best finite score among
those rows is a lower bound on the full maximum, regardless of how the
estimates ranked the rows. A row is dropped only when its upper bound
is strictly below that cutoff. With no finite candidate the cutoff is
negative infinity. Survivors use the same FP16 dot and tie
rule as the exhaustive implementation. No fixed candidate cap applies.

For the admitted width, each path through the f32 dot has at most 80
additions, five shuffle additions, one product and one final rescaling.
With u = 2^-24, 87u/(1-87u) is below 5.2e-6. The two dot errors cost
at most 2 × 16 × 5.2e-6 in units of s times the true L1 norm. The
division and integer rounding error is below 0.50002 in those units.
The remaining margin covers the rounded norm, radius and endpoints.
The absolute term covers subnormal rounding. A nonfinite weight forces
its row to be read in full. A nonfinite or excessively large hidden L1
norm (at least 1e28) forces the entire table to be read in full.

### Audit

Check decisions outside timing. The audit recomputes the exhaustive
head on each hidden vector, checks every retained logit bit and the
winning index, and reports the number of retained rows for finite inputs.

```sh
TRITIUM_GEMV_PILOT=rust TRITIUM_AUDIT_HEAD=1 "$CARGO_TARGET_DIR/release/examples/gemv_decode" "$MODEL" > "$OUT/audit.jsonl" 2> "$OUT/audit.log"
python3 benches/oxide-parity/decode/audit_head.py "$OUT/audit.log" "$OUT/results/base.jsonl"
cargo test --locked -p tritium-cuda --features cuda --lib -- head_screen_ grouped_head_matches cascade_matches_fp16 cascade_tests --test-threads=1
```

## QTEA V1

The bundled QTEA module supplies the three QTEA V1 kernels. It uses
the checked layout and the existing Rust launchers. The ordered product
uses four warps per block with 32 shared products per warp. The row gather
and SwiGLU kernels use 1D launches. The latter reports non-finite values
to device status and retains its tolerance-based contract.

```sh
export TRITIUM_QTEA_CUDA_CASES_DIR="$CASES"
cargo test --locked -p tritium-cuda --features cuda --test qtea -- --ignored --nocapture --test-threads=1
```

CASES must hold the eight admitted case-000.qtea through case-007.qtea
files. Check the ignored test log for evidence of device execution.

## Qwen4 mixture of experts

The bundled qwen4_moe module covers fast-tier routing, expert SwiGLU
and combination. For the separate resident module and SALT projections
see [resident parity](../resident/README.md).

```sh
cargo test --locked -p tritium-cuda --features cuda --test qwen4_moe -- --nocapture --test-threads=1
```

Check for device skips in the log. These are functional tests. No Qwen4
model-level performance claim follows from them.

## Teardown regression check

Use the pilot build above with the following command. The smoke path runs
a real prefill and two greedy graph replays, then drops the runner and raw
modules. Keep CUDA API error reporting enabled. A lost context at unload
can otherwise pass a numerical comparison.

```sh
TRITIUM_DECODE_SMOKE=1 TRITIUM_IMMA_TUNE=off TRITIUM_GEMV_PILOT=rust \
  compute-sanitizer --tool memcheck --error-exitcode 42 \
  "$CARGO_TARGET_DIR/release/examples/gemv_decode" "$MODEL"
```

## Decode and training comparisons

Use a release build of the [Rust driver](../README.md) from the checkout
under test. It loads trusted prebuilt PTX through the CUDA driver. The
input directories below are **unpacked distribution archives** with their
own SHA256SUMS. Set PARITY to the absolute path to the oxide_parity binary.
A control from a different architecture is useful for comparison on a
compatible GPU. A run on Ada cannot qualify an Ampere or Turing device.

```bash
suite=(python3 -B benches/oxide-parity/decode/checks.py "$PARITY" "$IMAGES"
       --target sm_89 --control "$CONTROL" --control-target sm_80)
"${suite[@]}" --preflight
"${suite[@]}" --tool memcheck
"${suite[@]}" --tool synccheck
"${suite[@]}"
```

Run each device command only on a free device. The preflight checks the
five image digests and their driver signatures without loading CUDA.
The driver uses CUDA 13.2 parameter introspection for mixed buffers.
The suite rejects identical controls. The QKV check compares two different
algorithms in the same bundle when using an archive without packed decode.
See the [Ada comparison results and control provenance](../../../docs/experiments/cuda/rust-controls-20261223/README.md).
Only the optional historical comparison needs archived data. Replace
`--control "$CONTROL" --control-target sm_80` with
`--archive "$ARCHIVE" --control-target sm_75` to read the original
`ref/{decode,train_grad,semantic_additive,qwen35_deltanet}.ptx` files and
their manifest.sha256. Verify the producer and the manifest independently.

For an untimed correctness pass, add `--correctness-only` to the suite.
The FP16 head check still compares both images bit for bit to the CPU
on all 128,256 rows at widths 768 and 2,560. It fills the output with a
different NaN sentinel before each launch. It skips the subsequent timed
repetitions and prints two PASS records instead of timing pairs. All other
cases and the free-device requirement stay unchanged. The default suite
retains its 40 measured pairs at each width and checks every timed result.

The Rust checks evaluate all six former C++ fixtures with scalar CPU
references. For the 110 general operations the Python driver supplies
the same inputs to an independent CPU Rust interpreter and both device
images. All three outputs must agree byte for byte, including scratch
and padding. The signed zero in an empty logit shard matters. Keep the
original seeded fixtures and the two-image differential even if the
interpreter fails.

Run the following offline to check every fixture without a device. The
composition tests independently check grouped attention with a dense
FP64 softmax, paged addressing, inactive rows, fused versus separate
normalization and quantization, cache formats, vocabulary tiling, tied
maxima, stop handling and one-byte mutations. The numerical tolerance
in this high-precision cross-check does not change the bitwise gate.

```bash
python3 -B benches/oxide-parity/decode/verify_cpu.py "$PARITY"
python3 -B benches/oxide-parity/decode/general_check.py --oracle "$PARITY" --cpu-only \
  "$CONTROL/general/ptx/general.ptx" "$IMAGES/general/ptx/general.ptx"
```

Timings from instrumented runs are diagnostic only.
Use the plain run for CUDA events and the generation harness for tokens/s.
Pass `--only` more than once to select a subset. Run the full suite for
a migration decision.

## DeltaNet recurrence

The two Qwen3.5/3.6 recurrence entry points accept host-normalized keys
and queries. The multi-token path holds a 128-element column per lane
and only commits the final state when requested. Use the same Ada setup.

```sh
"${suite[@]}" --only delta --tool memcheck
```

Tests compare every state and output bit against the CPU and both images, including
partial warps, grouped heads, padded inputs and speculative reads. This
module covers the recurrence only. Qwen projection and convolution code
live in separate modules.

## Portable training (Linux, 64-bit)

The pinned training image supplies all 78 kernels used by the portable
CUDA training backend. It covers the
ternary forward and three gradients, TQ2 projected input gradients, SGD,
standard and cautious AdamW, 8-bit moments, BF16 master updates and
stochastic BF16 grid rounding,
Muon, SiLU, ReLU squared, elementwise operations, RMSNorm, softmax, causal
mask, column copies, transpose, embedding gradients, bias, MSE, dense
cross-entropy, sparse top-k distillation, STE, LSQ, FSQ, training RoPE,
HESTIA relaxation and its weight and temperature gradients,
projected weight gradients and row-wise SALT (including bounded scratch
and the optional Sherry blend). The compact SALT
packer, embedding gather, scalar and tiled contractions also use Oxide.
Exact forward and input gradients reuse a 64-deep reconstructed tile
across 16 rows. Fast kernels use four rows and preserve the group and
plane order of the archived implementation. Grouped SALT uses
128 threads per group and 384 shared floats. Both iterative fitting and
the geometric ladder support rotated groups and ragged tails. The ladder
uses the host's quarter-octave constants and tie order. Grouped 1D and 2D
convolution and grouped-query attention include forward and backward passes.
The training image also provides 13 external Linear entry points.
It shares two with portable training for a total of 89 symbols.
A missing or stale module fails the build. Throughput requires
a separate training workload.

The Rust comparison packs rows with the tritium-format encoder.
It checks packing, both forward geometries with and without bias, input
and master gradients, autocast and bias gradients at five widths.

```sh
"${suite[@]}" --only external --tool memcheck
cargo test --locked -p tritium-cuda --features cuda --lib -- external_linear_tiled_matches external_linear_tiled_f16_matches --nocapture --test-threads=1
cargo test --locked -p tritium-cuda --features cuda --test portable_training -- --nocapture --test-threads=1
cargo test --locked -p tritium-cuda --features cuda --lib -- adamw_step_8bit adamw_step_bf16 stochastic_grid packed_projected_vjp device_tape_hestia salt_quantize_grouped_matches_cpu_oracle salt_quantize_geometric_matches_cpu_oracle device_trainer_grouped_fitter device_trainer_geometric_ladder packed_training_salt_grouped packed_training_salt_matches packed_training_salt_exact --nocapture --test-threads=1
```

## Check the GPU launch inventory

Profile separately from the timing run. Include graph nodes and omit the
logits dump so the trace covers the greedy workload alone.

```sh
TRITIUM_GEMV_PILOT=rust nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --output="$OUT/graph" "$CARGO_TARGET_DIR/release/examples/gemv_decode" "$MODEL"
nsys stats --report cuda_gpu_kern_sum --format csv "$OUT/graph.nsys-rep" > "$OUT/graph.csv"
python3 benches/oxide-parity/decode/check_trace.py "$IMAGES/decode/ptx/decode.ptx" "$OUT/graph.csv"
```

The inventory catches missing launches and unexpected symbols. Shared kernel
names alone cannot identify the compiler. Also check the pinned PTX digest,
the pilot selection messages and the parity report.

## FP16 head comparison

Use a prior decode bundle and a candidate with the same five-argument ABI.
The driver checks every output bit on finite, seeded inputs at both supported
widths. After four warmup pairs it alternates launch order for 40 pairs of
16 launches per image. Times are microseconds per launch from CUDA events.
Measure generation separately with run.sh.

```sh
"$PARITY" check head "$PRIOR_PTX" "$IMAGES/decode/ptx/decode.ptx" > "$OUT/head.csv"
```

## Fused attention parity

Use the general Rust score and reduce operations as the split reference. Compare the two head widths at sequence
lengths through 4096, including tails and block boundaries. Append `time`
to measure 512 repeated launches per short target length using CUDA events.
These repeated reads are cache-resident and exclude graph replay.

```sh
"${suite[@]}" --only attention --only tiled
"$PARITY" check attention "$CONTROL/general/ptx/general.ptx" "$IMAGES/decode/ptx/decode.ptx" long
cargo test --locked -p tritium-cuda --features cuda --lib -- pack_five_ --test-threads=1
```

## Resident decoder and basis operations

The optional semantic image supplies dense gather, RMSNorm, bias, residual
addition, squared ReLU gating, rotary embedding, Qwen query/gate splitting
and the three signed Hadamard operations. The same image supplies packed
gather, finite checks for weights and activations, scalar and ordered-warp
matmul, two base-three row tiles and grouped matmul. The ordered path
keeps the original column order even for skipped compact tiles.
The image also provides the mixer, convolution, causal attention, attention
gate and SwiGLU. The driver harness checks the original primitives bitwise
and compares the five operations using device transcendental functions
against the CPU and the second image with a 1e-5 absolute bound, including recurrent state.

```sh
"${suite[@]}" --only semantic --tool memcheck
cargo test --locked -p tritium-cuda --features cuda --test semantic_basis --test semantic_dense --test semantic_packed --test semantic_additive -- --nocapture --test-threads=1
```

## Fused target QKV experiment

Set TRITIUM_FUSE_QKV=1 with TRITIUM_GEMV_PILOT=rust to combine input
RMSNorm, activation quantization and the five-trit QKV projection. Each
of 120 blocks normalizes 2560 inputs and uses its shared activation for
32 output rows. This replaces a launch and a global intermediate at the
cost of duplicating the reduction. The drafter keeps its separate launches.
Leave the variable unset for the adaptive attention control.

```sh
"${suite[@]}" --only qkv --only coop --tool memcheck
```
