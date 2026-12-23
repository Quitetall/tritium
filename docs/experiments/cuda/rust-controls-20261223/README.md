# CUDA Rust comparison matrix, December 23, 2026

## Scope

The [27 admitted runs](runs.csv) at
`fbbf055e21992d7dd680c30e6104222c5d19bff3` checked the Rust CPU
references, the historical production arithmetic and the Ada PTX.
All nine groups passed uninstrumented, under Compute Sanitizer memcheck
and under synccheck. The last two reported zero errors. The matrix has
1,902 individual pass records and 240 FP16 head timing pairs across those
three executions. They repeat the same fixtures. The timing pairs check
both outputs after every measurement. Instrumented runtimes are unsuitable
for performance comparisons.

| Group | Per execution | Contract |
| --- | ---: | --- |
| General | 110 | All mutable outputs, including padding and scratch, match the CPU interpreter and second image |
| Semantic | 89 | Bitwise primitives, 1e-5 absolute tolerance for temporal math |
| DeltaNet | 12 | Output and committed or retained state |
| External training | 85 | Packing, projections and gradients |
| Attention | 145 | Ordered attention with boundary lengths |
| Tiled attention | 145 | Transposed keys with canonical values |
| Packed QKV | 16 | Split versus fused computation |
| Cooperative QKV | 32 | Cooperative checks and exact controls |
| FP16 head | 80 pairs | Bitwise output after warmup and each timed pair |

The head check uses two widths and 40 pairs per width. The other eight
groups account for the 634 pass records per execution. QKV has no packed
archive equivalent. The archive workflow compares distinct algorithms
from the packed module. All 110 general fixtures also ran offline with
the independent CPU compositions and mutation checks.

## Comparator provenance and counterexample

The first run against archive `oxide-next-3dbd5223` failed the semantic
RoPE check at element 3. The CPU reference gave bits `c29af168` and the
archive gave `c29af167`. That PTX's SHA-256 was
`801c6f1e9b6b91ea79a54942c8bb29e54013196da59efcd646690aee81165535`.
Its second output uses a fused multiply-add. The original build script
at both `a5a216c2dc2e44a65fd6240c8430943ad5551c51` and
`40c95f5e67550b9574a2fe837844ca7004843539` explicitly selected
`--fmad=false` for the semantic module. The kernel source is identical
between them. The later archive reproduced the discrepancy in all three
modes. These results stay rejected.

The [verified control list](control.sha256) retains the other three
archive entries unchanged. For the semantic module it uses the checked
production image in `verification/workspace-reuse-a5a216c2-20261026`,
whose SHA-256 appears in the original manifest and build proof. Its
multiply and add instructions round independently, just as in Rust.
The rerun changed only the comparison image. It retained the inputs,
CPU oracle, candidate images, arithmetic and rejection thresholds.
The greatest recorded CPU absolute error for temporal operations
was 5.96e-8. The bitwise RoPE check passed.

## Reproduction

The host ran Linux x86-64 on an i9-14900K with an RTX 4090 and driver
620.85.02, host Rust 1.98.0, CUDA 13.5, and Rust 1.99.1 for NVIDIA CUDA
Oxide revision `6450374d9b346a46c0de11f283ebd4d8db036622`. The Rust
driver SHA-256 was
`f4014be3176581706be4acded178cc5c1fa839525c4ca9bdb1d20d276a202dd0`.
Build the [pinned Rust distribution](../../../../crates/tritium-cuda-kernels/README.md)
and unpack it at IMAGES. For this historical differential set ARCHIVE
to a trusted directory containing the four PTX files under ref and a
matching manifest.sha256. No compiler for those controls is needed.
Use a build slot and a free GPU. Resolve the commands from the checkout
root. For ordinary Rust bundle comparisons use the
[control bundle procedure](../../../../benches/oxide-parity/decode/README.md#decode-and-training-comparisons).

```bash
export TRITIUM_CUDA_IMAGES="$IMAGES" TRITIUM_OXIDE_TARGET=sm_89
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=3
cargo build --locked --release -p tritium-cuda --features cuda --example oxide_parity
driver="$CARGO_TARGET_DIR/release/examples/oxide_parity"
probe=benches/oxide-parity/decode
python3 -B "$probe/verify_cpu.py" "$driver"
matrix=(python3 -B "$probe/checks.py" "$driver" "$IMAGES" --target sm_89
    --archive "$ARCHIVE" --control-target sm_75)
"${matrix[@]}" --preflight
for mode in plain memcheck synccheck; do
    extra=()
    if [[ "$mode" != plain ]]; then extra=(--tool "$mode"); fi
    for case in semantic delta external attention tiled qkv coop head general; do
        "${matrix[@]}" --only "$case" "${extra[@]}"
    done
done
```

The hardware log includes per-run output digests, host load, memory
samples and retry identifiers. Admitted runs exclude observed competing
compute. Keep interrupted cases separate. The local ledger records
generalPre23, genArchive23, semanticEvidence23, genProd23 and verifyGen23.
These runs check execution on Ada, with SM 75 PTX as the reference.
Physical Turing and Ampere qualification, full-model comparisons, failure
injection, independent acceptance and release remain separate.
