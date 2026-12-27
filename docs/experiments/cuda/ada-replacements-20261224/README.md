# CUDA Rust replacement map, 24 December 2026

This map pairs the [last complete control set](https://github.com/Quitetall/tritium/tree/2462e1abfa71880c58834982d122157662b0d6d7/crates/tritium-cuda/kernels)
with the Rust launch sites at `70341560fd2b262e8c5ae23a54d0f3c18107e312`.
The historical directory has Git tree ID
`870cc7fa5e74786342e8bed0f06bcae6e7eef1a6`. It can be inspected by
object ID without adding it to the build. The [prior differential
results](../rust-controls-20261223/README.md) preserve the rejected
fused RoPE comparison as well as the accepted production reference.

## Check the interface without a historical compiler

[launches.csv](launches.csv) records the exported name and arguments of
each of 334 historical declarations. Two preprocessor branches declare
the same `rmsnorm_quant_i8` entry. The 333 names map to 333 Rust exports.
The remaining Rust entries include specializations and the separate
EAT-O module. The audit reads the original declarations in file order,
strips comments and launch bounds, expands the QTEA geometry and its
unsigned 64-bit alias and keeps both branches. It then groups the rows
by source, module and entry. The 2,793 slots include 1,421 pointers,
1,206 32-bit integers, 35 64-bit integers and 131 single-precision floats.
The comparison keeps pointer slots distinct and uses the driver's unsigned
wire type for each signed integer of the same width.

```sh
python3 -B -m unittest scripts.tests.test_cuda_replacements scripts.tests.test_cuda_launch_abi
```

The first test compares the frozen rows to the current Rust declarations
and detects deleted entries, width changes and pointer substitutions.
The second checks field names, types and order against the reviewed
[launch inventory](../../../../crates/tritium-cuda-kernels/launches.txt).
Reordering two same-width scalar values can leave the wire types
unchanged. Numerical, state and boundary tests remain necessary.

## Coverage by historical file

The final column names the independent checks to use when exercising
the Rust module. A declaration count alone grants no execution credit.

| Historical file | Declarations | Rust module | Reference and paths to exercise |
| --- | ---: | --- | --- |
| decode.cu | 111 | general | CPU interpreter for 110 distinct exports. Include attention, RoPE, paged and split KV, logits, sampling, vocabulary selection, tree verification and residuals. Compare packed decode and graph replay separately. |
| dflash.cu | 13 | dflash | Resident CPU fixtures, grouped W4 tails and W8, attention, convolution, selection and real draft versus greedy tokens |
| qtea.cu | 3 | qtea | CPU packed words, admitted fits, ordered cancellation, gather, SwiGLU, foreign context, workspace and atomic refusal tests |
| qwen35_decode.cu | 17 | qwen35_decode | CPU resident fixtures for basis, sampling, convolution, attention and projection. Exercise the resident chain with DFlash. |
| qwen35_deltanet.cu | 2 | deltanet | Sequential recurrence and batch comparison including retained state |
| qwen4_moe.cu | 3 | qwen4_moe | Router and expert selection, SwiGLU and weighted reduction against host operations |
| qwen4_mtp.cuh | 3 | qwen4 | Draft normalization, residual addition and experts. Compare serial and speculative tokens, graph replay and every rejection continuation. |
| qwen4_resident.cu | 33 | qwen4_resident | Layer and token host references, sparse attention selection, rotated projections, low-rank corrections, grouped experts and batched prefill |
| salt_v2.cu | 13 + 1 | salt, qualification | D2 and B3 host decoding, odd groups, ragged rows, warp, stream and expert paths. Only static ABI, assembly and exclusion checks apply to the isolated fault entry. |
| salt_v2_mma.cu | 8 | salt_mma | Host FP16 and integer references, signed limb emulation, split-K, non-finite refusal, matrix and tail checks |
| semantic_additive.cu | 23 | semantic | CPU primitives and packed references including basis, temporal operations, streamed and direct uploads, cancellation, boundary and refusal cases |
| tq2_0_add.cu | 13 | tq | TQ2, TQ1, TB1 and earlier SALT packing, CPU dense or packed references, BitNet projection output |
| tq2_0_imma.cu | 2 | imma | CPU and tiled reference comparisons for activation quantization, padded K, unaligned shapes and candidate fallback |
| train_grad.cu | 89 | train | External projection and gradient references, CPU tape, portable training vectors, resident and offloaded optimizer steps, checkpoint and restart |

For EAT-O check the two device exports against host trits **and**
signed residuals. The lab finite-loss bank has a different state and
cannot substitute for the public optimizer. The isolated qualification
entry has zero parameters. The audit never loads or calls it.

## Build reproduction

The images below were superseded on 25 December 2026. The producer omitted
a required compiler flag and [duplicated block barriers](../barrier-duplication-20261225/README.md)
in 12 kernels. The replacement map and launch signatures are unchanged.
Use the newer record for current pins and archives.

The [module evidence](bundles.csv) records the PTX, assembler output and
BLAKE3 pin for each of the 17 modules per target. The producer source
was `37fa378f722f0cffaa5b9d8fe772a8922ddd001e` with the exact
`device.sh` change merged in [#234](https://github.com/Quitetall/tritium/pull/234).
The SHA-256 of that Git diff is
`066bf08ee1d52e363b7df0c94aa4c00e343a5eea7cc4155eb76e31bc5ccabf52`.
Use the [two-build instructions](../../../../crates/tritium-cuda-kernels/README.md#build-and-install-a-target-bundle)
with CUDA Oxide `6450374d9b346a46c0de11f283ebd4d8db036622`, Rust
1.99.1 for the device and CUDA 13.5. Each fresh pair matched for PTX,
assembled images and the distribution archive with 423 signatures
checked per build. Both ambient incremental settings were exercised.

| PTX target | Archive SHA-256 |
| --- | --- |
| sm_75 | `4d36fff7f505d5d1fb84777894c571e6adefa2b3617bf84745966b02ac79fb51` |
| sm_80 | `081ad3b351b75a01ef7723041e4e4122de9fadfc7a4d4311ba0648f501c549d8` |
| sm_89 | `64eb7da3f7fd4e3be96cb51218eaf293e91937786126853f1422285d5e9d5907` |

The retained local run directory is `Tritium/keep/oxide-a-1224` in
project artifacts. See aP2bundle24 and aArchive24 for the exact builds,
aMapLegacy24c for extraction, aManifest24 for the CSV projection and
aLaunchMap24b for the three PTX comparisons. These checks establish
build support. Physical Turing and Ampere qualification remain **UNKNOWN**
under [ADR 0205](../../../adr/0205-ada-migration-criteria.md).
