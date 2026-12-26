# Reuse SALT activations in small matrix products

A 16-row Qwen3.6 verification projection previously unpacked the same
activations separately for each output group. Variable-length loops
over register arrays also reached local memory. The new split kernel
packs signed integer fragments once for reuse across all output rows.
The reader handles eight or sixteen input rows. An eight-row group
shares weights with the next group when present. The consumer reads
3,072 fragment words and 32 scale words per tile, down from reservations
of 4,224 and 64. A block uses a 2 KiB lookup table and no dynamic shared
memory. Only a partial eight-row group needs zero padding.

The Rust consumer selects this path for up to 16 rows in the Ada image.
Explicit int8, f16 and imma2 overrides still work. Other image targets
retain the inline default. The B3 payload, scales, model and checkpoint
wire are unchanged. Keep each producer and consumer in the same PTX
module. The hardware and historical CPU controls use different private
layouts. A new Rust CPU test also checks natural-order signed fragments
against direct group dots for all 16 row counts, independent of the
older permutations and unsigned digit encoding.

## Evidence

On 2026-12-23 UTC the host used an RTX 4090, driver 620.85.02,
CUDA 13.5, an i9-14900K, host Rust 1.98.0 and device Rust 1.99.1 with
CUDA Oxide at `6450374d9b346a46c0de11f283ebd4d8db036622`. The
candidate used Tritium `30f7648aad2c286469cf1c7811fdbe354932dc19`
plus these production changes. SHA-256 of the production diff from
that commit was
`f50421b20f14379811a54333793aea32ade854a460d8812335d495a600ac156e`.
All three images compiled twice identically, assembled for their target
and passed the 420-entry bundle checks.

- [Device comparisons](m4compare.jsonl) cover 14 shapes and 30,368 output
  positions with single, mixed, three-plane and ragged data, partial
  batches and rank boundaries. The integer variants and their previous
  outputs matched bit for bit. The two FP16 implementations also matched.
  Peak relative error versus dense FP64 reached 6.57e-7 or less here.
  [Sanitizer results](sanitizers.csv) cover both tools and all three PTX
  variants on the same GPU. Physical Turing and Ampere runs remain open.
- [Repeated CUDA graphs](m4shape.jsonl) report all 16 larger cases,
  2,850,816 output positions, two launches per graph and six timings
  per implementation, reversing order each round. For N=34,816, K=5,120
  and 16 input rows with 9 of 32 tiles at P2 and the rest P1, the
  previous prepared kernel took a median 20,879.04 µs, the new one
  181.20 µs. These loops can reuse cached inputs. The records contain
  raw FP32 output digests, not the weights. The first line maps
  `salt_mma` to the control and `saltM4` to the candidate.
- [Streaming trials](stream.txt) rotate at least 192 MB of synthetic
  weights for five projection shapes and two plane distributions. Each
  uses five repetitions of 12 launches after warmup. All 50 matched
  the inline integer baseline exactly. The table summarizes the ten
  rounded per-shape ratios at each row count.
- [Hardware observations](hardware.csv) include process peak samples,
  competing compute and host pressure. A zero memory sample on a short
  test can miss the actual allocation. None of the included processes
  had observed competing compute. Host load varied.

| Input rows | Inline time / prepared time, median | Range |
| ---: | ---: | ---: |
| 1 | 1.20 | 1.09–1.36 |
| 2 | 1.24 | 1.14–1.38 |
| 4 | 1.34 | 1.29–1.44 |
| 8 | 1.645 | 1.52–1.68 |
| 16 | 2.97 | 2.72–3.13 |

## Full-model diagnostic

The fixed chat prompt used 26 input tokens and requested 256 outputs
on Qwen3.6-27B compact-v1 (all P3 B3 G128) with the real W4 drafter.
Both executions matched their respective greedy streams. They committed
4.322 tokens per cycle on average. Artifact SHA-256 values follow.

| File | SHA-256 |
| --- | --- |
| compact.tsalt2 | `3ef23b9a1b67abce4f1d4f5d063ad8b471f9f3ac72c2bfa7f0d545cfb9515b67` |
| preserved.safetensors | `a14ab639669fdcfaeb814b186f15d102c40f147cf9b7c76c1d37d1ea5efd40dd` |
| drafter model.safetensors | `e0c050b34798d32728a164d2c3f1681746ff85c11945701b0205b654e2f1fdbe` |

| Execution | Plain ms/token | Speculative ms/token | Draft ms/cycle | Verify + commit ms/cycle |
| --- | ---: | ---: | ---: | ---: |
| [5343eab7](q36NativeB.txt) | 86.61 | 789.56 | 159.54 | 3,252.95 |
| [Prepared fragments](m4dfReal.txt) | 86.46 | 17.61 | 9.58 | 66.50 |

The first run included CPU sampling after the apparent stall. The
intervening commits also repaired W4 tail groups. The real drafter's
widths were aligned. These two observations diagnose the regression.
Use the paired kernel evidence to isolate the arithmetic change. This
single prompt cannot establish a general model speedup or release
quality. The Qwen4 benchmark uses another checkpoint and executor.

## Reproduce

Use a build slot and the [pinned image producer](../../../../crates/tritium-cuda-kernels/README.md).
Build the two complete distributions separately. Set OLD and NEW to
the two trusted salt_mma.ptx paths. The committed probe uses numbered
image labels in command order. All published kernels ran only after
checking device availability. Repeat any run with competing compute.

```bash
export TRITIUM_CUDA_IMAGES="$IMAGES" TRITIUM_OXIDE_TARGET=sm_89
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
probe=benches/oxide-parity/resident/salt_mma.py
python3 -B "$probe" "$OLD" "$NEW" --mode verify --reps 0 --nodes 1
python3 -B "$probe" "$OLD" "$NEW" --mode shapes --reps 6 --nodes 2
for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 42 \
        python3 -B "$probe" "$NEW" --mode verify --reps 0 --nodes 1
done
cargo test --locked --release -p tritium-cuda --features cuda --lib fragment_tests::
cargo test --locked --release -p tritium-cuda --features cuda --test salt_v2_imma_emulation -- --include-ignored
cargo test --locked --release -p tritium-cuda --features cuda --test salt_v2_stream --test salt_v2_g64 --test salt_v2_warp --test salt_v2_ragged_upload --test dflash2_kernels -- --include-ignored --skip imma2_ab_bench --test-threads=1 --nocapture
export TRITIUM_IMMA2_BENCH_LAUNCHES=12 TRITIUM_IMMA2_BENCH_REPEATS=5 TRITIUM_IMMA2_BENCH_STREAM_MB=192
cargo test --locked --release -p tritium-cuda --features cuda --test salt_v2_stream -- --ignored --exact imma2_ab_bench_at_bonsai_shapes --nocapture
export TRITIUM_QWEN36_BUNDLE="$BUNDLE" TRITIUM_QWEN36_PROFILE=compact-v1
export TRITIUM_DFLASH_DIR="$DRAFT" TRITIUM_DFLASH_TOKENS=256 TRITIUM_DFLASH_WEIGHT_BITS=4 RAYON_NUM_THREADS=6
unset TRITIUM_SALT_MMA_SMALL
cargo test --locked --release -p tritium-nn --features cuda,tokenizer --test qwen36_dflash -- --ignored --exact dflash_speculative_decode_matches_greedy --nocapture
```

The local ledger records the rejected first two kernel versions
(saltM1shapes, saltM2runs), the attribute compile failure (saltM2build),
the warning cleanup and final image checks (saltM3build, saltM4build,
saltM4rebuild, m4hw23), and the live tests (saltLive23b and dflashM4real).
The first integration attempt stopped on concurrent Blender activity.
A later host rebuild rejected a stale build-script pin from a different
worktree. The isolated rebuild and byte checks confirmed which PTX was
embedded in all three measurement executables.
