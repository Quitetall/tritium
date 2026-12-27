# Block barriers duplicated by rustc JumpThreading

Status: **counterexample, fixed in the producer**, 25 December 2026. The
full milestone A rerun on the corrected images is recorded separately.

## Finding

`device.sh` called `cargo rustc` directly and never passed
`-Zmir-enable-passes=-JumpThreading`. The pinned CUDA Oxide backend lists
that flag as required because rustc may otherwise copy a barrier into both
sides of a branch. Several Rust kernels test a thread-dependent condition,
call a helper that reduces across the block, then test the same condition
again. rustc threaded the two tests together and duplicated the helper, so
threads of one block waited at different `bar.sync` instructions. The Rust
sources and the retired CUDA C++ make that call once, outside the branch.

Compute Sanitizer synccheck on the RTX 4090 reported
`Divergent thread(s) in block` at `q4r_hc_down+0x850` for all seven groups
of the 27 small Qwen4 resident tests on each of the SM 75, SM 80 and SM 89
bundles. Each checked group reported at least 4,224 errors. The same tests
pass their numerical assertions without the sanitizer and under memcheck.
No wrong output was observed. PTX requires every thread of a warp to
execute the same `bar.sync`, so those results do not excuse the images.

## Affected kernels

[check_barriers.py](check_barriers.py) screens PTX for barriers behind a
thread-dependent branch. It reports 25 functions before the change and 10
after it, identical across the three targets. The 15 it clears are three
shared helpers and these 12 entries.

| Module | Entries |
| --- | --- |
| qwen4 | q4r_hc_down, q4r_hc_prep_rows, q35_attn_prep, q35_attn_prep_rows |
| qwen4_resident | q4r_hc_down, q4r_hc_prep_rows, q4r_qsa_compress_rows, q4r_qsa_query_rows |
| qwen35_decode | q35_attn_prep, q35_attn_prep_rows, q35_gated_rmsnorm, q35_gated_rmsnorm_rows |

Only `q4r_hc_down` has a sanitizer finding. The others follow from the
static screen. The remaining 10 functions were read individually. DFlash
projection threads outside the output return before the first barrier. The
Hadamard, grouped quantization and top-k loops give every thread the same
trip count.

Divergence also depends on the launch shape. The hyper-connection kernels
split only when 256 threads times 8 lanes exceed the hidden size. The
Qwen4 35B hidden size is 2,048, so all of its threads take one side. The
small test models do not.

## Correction

`device.sh` now passes both flags the backend requires to every crate and
replaces any inherited flags. A host test runs the script with conflicting
caller flags and checks what Cargo receives. `-Zalways-encode-mir` alone
changes no image.

| Build | Images equal to the old pins | Changed kernels |
| --- | ---: | ---: |
| Old script, rebuilt as a control | 51 of 51 | 0 |
| Corrected script | 9 of 51 | 198 of 423 per target |

`imma`, `deltanet` and `qualification` keep their bytes. The other 14
modules have new pins on every target, so execution, sanitizer and timing
evidence recorded for the earlier images does not carry over to them. The
earlier rates for Qwen4 and BitNet also need new measurements.

Register use changes with the code. `semantic_additive_matmul` grows from
64 to 70 registers on Ada, and its 1,024-thread launch no longer fits the
register file. The backend now launches that kernel with 256 threads per
block. Each thread owns one output row, so the result does not depend on
the block size. No other kernel launched with 1,024 threads exceeds 64.

On the corrected SM 89 image the same seven synccheck groups pass with
zero errors.

## Reproduction

Two independent builds per target matched for PTX, assembled images and
the archive under `reproduce.py`. [bundles.csv](bundles.csv) lists all 51
modules.

| PTX target | Archive SHA-256 |
| --- | --- |
| sm_75 | `3ef4c1c1ed5b9ee050a19f91d145f54f789ea240b3537be91d1c759a941ecf3b` |
| sm_80 | `661f248541933ebbedc8540dc15585f1a602e28043fa4fe1d003f12e4d5295f8` |
| sm_89 | `d209c44d7e0293b71e58e418e593e19be275f42e20851c5b674b11b6d54d0396` |

```bash
python3 -B docs/experiments/cuda/barrier-duplication-20261225/check_barriers.py "$IMAGES"/*/ptx/*.ptx
```

Build targets in sequence, or give each its own Cargo build directory. The
isolated device crates share a name, and a concurrent build of another
target can make Cargo skip compilation. The producer then stops because
the PTX file is missing.

The failing logs are in `Tritium/keep/oxide-a-1224` and the corrected runs
in `Tritium/keep/oxide-a-1225` in project artifacts. Physical Turing and
Ampere behavior remains **UNKNOWN**.

A separate memcheck finding came from the same pass. `CudaBackend::new`
sent an absent device ordinal to the driver, which memcheck counts as an
API error. The backend now compares the ordinal with the device count.
