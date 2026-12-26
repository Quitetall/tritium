# Strict SALT reader experiments, December 23, 2026

The packed reader at `983e78cb81464adabd2bd9825ac77e697ef613f3`
validates the same TSALT2 bytes and produces the same semantic identities
as `d004488f0e4d239b4a11ad7454844d00e24046a9`. It checks the length
before allocating decoded B3 storage, expands five trits at once and
stages canonical bytes in an 8 KiB stack buffer. A later packed visit
can check B3 codes and padding directly when all scales are finite,
positive and correctly grouped. Zero, negative and nonfinite scales
still take the full validation path. The reader keeps the existing
mutation checks before and after callbacks.

## In-memory comparison

These measurements cover a 4096 × 4096 B3 projection with 65,536 tiles,
either P3 throughout or one to three planes in rotation. The label
`ragged` refers to plane counts. The final trial used one thread pinned
to logical CPU 10 on a shared i9-14900K running Linux x86-64 and Rust
1.98.0. There were three rotated, mirrored blocks, with one warmup and
three measured calls per shape per invocation. The table gives medians
in milliseconds over 18 calls per shape and build. The combined column
uses the median of sums. Timers exclude fixture creation and listing
tensor names.

| Shape | Build | Strict opening | Packed visit | Final identity check | Combined |
| --- | --- | ---: | ---: | ---: | ---: |
| P3 | Baseline | 133.672 | 63.1475 | 4.327 | 205.6935 |
| P3 | Shared encoder | 69.8275 | 25.119 | 4.5815 | 98.3325 |
| P3 | Packed | 59.1725 | 9.3645 | 4.5005 | 72.703 |
| Mixed | Baseline | 93.344 | 41.254 | 2.9435 | 137.661 |
| Mixed | Shared encoder | 47.1585 | 16.967 | 3.1245 | 66.9655 |
| Mixed | Packed | 41.694 | 6.768 | 3.0415 | 52.633 |

CPU pressure was high and variable. The baseline divided by the packed
time ranged from 1.80 to 2.68 across mirrored P3 blocks and from 2.08 to
2.80 for mixed precision. The two candidate builds have the same strict
opening algorithm. The different strict times illustrate the noise.
These trials say nothing about steady-state GPU throughput.

The [measurements](memory.csv) retain five series including warmups.
The first two used normal scheduling, then all runs used CPU 10.
`lookup` expands B3 directly, `staged` first batched identity updates,
`shared` removed a duplicate encoding implementation, and
`shared_chunks` resolved a Clippy error on fixed-size chunks. The last
variant, `packed`, also avoids decoding complete groups during visits.
See [build identities](builds.csv) and [input identities](identity.csv).
The diagnostic sample combines the first byte and scale of each plane.
The XOR column covers eight bytes from each semantic digest. Both are
sanity checks. The full identity tests compare independent canonical
streams including signed transforms, the frozen digest, scale geometry,
padding, ragged tails and all three codecs.

## Reproduction

Keep this folder available as SRC while building each revision in a
separate checkout with a separate Cargo build directory. Run in a build
slot. The standalone probe uses Rust's release ABI, the same half crate
as the library and no link-time optimization. The checked-in copy is
formatted for reading. The measurement source SHA-256 before formatting
was `2b52a31358d3ae6801f733adfbb3443ecccd1710231dbfd7bc0953032957e3cd`.

```bash
mkdir "$OUT"
bash "$SRC/build.sh" "$OUT"
taskset -c 10 "$OUT/probe" >"$OUT/results"
python3 -B "$SRC/verify.py" "$OUT/results"
cargo clippy --release --locked -p tritium-format --all-targets -- -D warnings
cargo test --release --locked -p tritium-format --lib \
  --test seek_salt_v2_package --test seek_salt_v2_package_memory \
  --test salt_v2_semantic_identity --test salt_v2_q2_0_export --test legacy_salt_v2_import
```

The final source passed 363 checks and Clippy. To reproduce a paired
series, run the three executables in the slot order in [verify.py](verify.py).
It checks the shape, build, trial order and positive timings and can check
fresh measurements against the recorded inputs. Invalid packed bytes
must be rejected before a visitor sees them. A valid same-length
mutation remains detectable at the end of a visit. Preserve the final
`verify_unchanged` step for package consumers.

## Full checkpoint

The Qwen3.6 27B compact-v1 B3 package at model revision
`6a9e13bd6fc8f0983b9b99948120bc37f49c13e9` has SHA-256
`3ef23b9a1b67abce4f1d4f5d063ad8b471f9f3ac72c2bfa7f0d545cfb9515b67`.
The three runs below matched the manifest package ID, 17,954,200,544
bytes, 506 tensors, 320,133,120 visited planes, and both summary fields.
Every run reopened the file, visited the full ordered inventory and
completed the final package verification. The package did not change.

| Visit order | Strict (s) | Packed visit (s) | Recheck (s) | User CPU (s) | System CPU (s) | Max RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Staged | 212.324 | 98.747 | 62.630 | 132.364 | 41.831 | 28,072 |
| Baseline | 297.422 | 110.990 | 46.779 | 253.209 | 34.588 | 28,128 |
| Packed | 148.777 | 68.909 | 32.671 | 110.447 | 27.366 | 27,876 |

These are individual process measurements at different times and host
loads. File-cache residency and I/O contention differed. Even the final
recheck, whose implementation was unchanged, varied substantially.
Use these observations for compatibility and profiling, and the mirrored
fixtures above for relative comparisons. The probe omits CUDA uploads
and preserved tensors. To repeat the disk check, use a storage slot.

```bash
"$OUT/probe" "$BUNDLE/compact.tsalt2" >"$OUT/disk"
python3 -B "$SRC/verify.py" "$OUT/disk"
```
