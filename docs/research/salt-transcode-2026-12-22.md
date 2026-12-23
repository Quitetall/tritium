# SALT expert preparation on the host

The Qwen4 D2 checkpoint stores four trits per byte. The B3 device image
stores five. The original packer expanded each plane of a 256-column tile
to 260 bytes to handle the last partial group. The new version validates
32 codes at once, folds the sign of each G128 scale and keeps 65 bytes
of D2 scratch. Five D2 bytes then give four indices into a 1 KiB table.
The final D2 byte supplies four neutral digits. Checkpoint and device
bytes, plane order, signed zeros and the first malformed code location
must remain unchanged. The separate prepack cache retains its existing ABI.

## Paired CPU experiment

Compare `d1070bb74469505ce3294bb00d3280fd6a40b0d6` with
`56f861eaf971188ab069e8d2d536a3266ac8a6c5`. The same binary contains both
source modules. The host was a shared Intel Core i9-14900K running Linux
x86-64 and Rust 1.98.0. The timed region covers the single-threaded
conversion call. It excludes allocation, disk reads, hashing, comparison,
GPU upload and generation. No GPU work enters the measurement.

Use the P2 Qwen4-35B-A3B Q8 mixers checkpoint. The
[hashes](../experiments/salt/transcode-20261222/identity.json) cover
the header and both planes of each measured input, including scales.
For each layer use the first 8,192 rows of gate/up (width 2,048) and
32,768 rows of down (width 512). Each call reads 8,912,896 bytes and
produces 7,340,032 bytes. For each shape reverse the order on every
pair, discard the first two pairs and retain twelve. Check the payload
and scale arrays on every invocation, including warmups.

| Layer | Projection | First run, median paired speedup | Second run |
|---|---|---:|---:|
| 0 | Gate/up | 3.46× | 5.89× |
| 0 | Down | 5.80× | 5.81× |
| 17 | Gate/up | 5.75× | 5.80× |
| 17 | Down | 4.65× | 5.79× |
| 39 | Gate/up | 5.11× | 5.78× |
| 39 | Down | 5.72× | 5.75× |

All 336 conversions agreed byte for byte. The new path was faster in
143 of 144 warmed pairs with a median ratio of 5.75×. The slowest
ratio was 0.993×. These are exploratory results on a shared machine.
In particular, the first gate/up case varied substantially between runs.
The speedup applies only when creating an image or loading from D2.
An existing B3 cache already bypasses this work.

## Reproduction

Run in a build slot with the repository's host toolchain, both commits
available locally and an empty external output directory.

```sh
study=docs/experiments/salt/transcode-20261222
bash "$study/replay.sh" "$CHECKPOINT" "$OUT"
python3 -B "$study/verify.py"
cargo test --locked --release -p tritium-format --lib -- multiplane_d2
cargo test --locked --release -p tritium-nn --lib -- qwen4_ternary::prepack
```

The [first run](../experiments/salt/transcode-20261222/pack1.csv) and
[second run](../experiments/salt/transcode-20261222/pack2.csv) include
raw nanoseconds, order, sizes and warmups. Variant 0 is the earlier
implementation. The replay wrapper checks the input digests before
running. See [ADR 0197](../adr/0197-qwen4-local-expert-prepack.md) for
the separate whole-checkpoint and device startup checks.

An initial replay failed before benchmarking because the Cargo dependency
used abort on panic while standalone rustc expected unwind. The script
now requests unwind for both. A separate [replay A](../experiments/salt/transcode-20261222/replay1.csv)
and [replay B](../experiments/salt/transcode-20261222/replay2.csv)
matched the six input digests and all output bytes. The 144 warmed paired
ratios had a median of 6.79×. Keep this repeat separate from the first
two runs. The host was shared and clock rates were uncontrolled.

## Whole-checkpoint conformance

The [four runs](../experiments/salt/transcode-20261222/whole.csv) used
the same two commits, the same P2 + Q8 + T2/B3 pilot and the same
pre-existing image. Run variant 1 first, then 0, 0 and 1. The comparison
checked all 80 expert tensors, every B3 byte, every scale and all source
hashes on each pass. No image was rebuilt or modified.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --locked --release -p tritium-nn --example qwen4_prepack
RAYON_NUM_THREADS=6 "$EXAMPLES/qwen4_prepack" compare "$MODEL" "$IMAGE"
```

The SHA-256 of the model manifest was
`442fab5f1eefafce1d9005c89ec7b4483d1ea166df7b3e348917fd82de319e1c`.
The image index had BLAKE3
`a5ded897766134e8500a640594bb90601502d5a0a745388ec8e604d4ccdb335b`.
All four comparisons passed. Source read plus pack was 16.71 and 16.41
seconds with the new converter, and 22.51 and 23.03 seconds with the old
one. Reading and verifying an existing B3 cache was faster in every run
(9.92 to 11.78 seconds). I/O pressure varied and file caches were not
flushed. These observations do not measure a cold start or GPU load time.
The local command and timing records are `packFast1`, `packSlow2`,
`pairLoad3` and `packLoadAudit` under the Tritium evidence directory
`keep/oxide-complete-1222`.
