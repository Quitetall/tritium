# Preserve native QTEA tensors in a separate bounded codec and packed CPU path

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0154;
not human acceptance, frontier registration, model qualification or release approval.

Put the exact residual-bearing representation in `tritium-format::qtea`, and its
scalar packed forward in `tritium-cpu::qtea`. The CPU runtime must not depend on
the offline quantizer. Export `TensorFit` through this format instead of routing
affine centers/column-v/FP8 side data through SALT master or CompactV1. Keep QTEA
catalog availability unchanged until the complete frontier/capture/writer and
independently executed conformance obligations are met.

## Wire V1

Use a single tensor file with little-endian integers and raw IEEE float bits.
Magic is the8 bytes `TQTEA1\0\0`, version u32=1, fixed header384 bytes, followed
by derived-size sections and a32-byte BLAKE3 trailer. No optional extensions,
unknown flags, implicit padding, compression or precision conversion in V1.
The checksum is derive-key domain `tritium qtea tensor wire v1` over every byte
before the trailer. Its identity is not a signature, custody or authorization.

Header offsets (end exclusive):

| bytes | field |
|---|---|
|0..8,8..12,12..16|magic, version, header length|
|16..24,24..32,32..40,40..48,48..56|total bytes, rows, columns, group size, salient count (u64)|
|56..64|reserved zero|
|64..72,72..76,76..80,80..84|salient ratio f64, dead-zone coefficient f32, fit/rescale iterations u32|
|84..88,88..96,96..100|damping f32, decay f64, relative pivot floor f32|
|100..104|reserved zero|
|104..136,136..168,168..200|original-weight, input-Gram, numerical-recipe digests|
|200..232,232..264,264..296|source-model, activation-cache, token-stream identities|
|296..304,304..384|derived body length u64, reserved zeros|

Validate the exact ADR0154 numerical recipe and recompute its existing
`qtea.cpu-tensor.f32.v1` digest; do not silently introduce another fitting recipe.
All five input/source identities must be nonzero. Rows/columns<=2^24; rows are
positive multiples of4; group size2..4096 divides columns. Salient count must equal
the recipe's whole-group/ties-to-even selection count, not an arbitrary side channel.

Sections in this exact order, no alignment gaps:

1. Row-major B3 trits, five little-endian radix3 digits per byte, `digit=trit+1`;
   reuse SALT V2's physical primitive, not its zero-point-free tensor semantics.
   Reject bytes>=243 and nonzero-semantic tail digits (tail digits must be1).
2. Original group-major, then row-major alpha/beta pairs, f32 each. Preserve
   exact executable bits. Per-group delta is fitting-only state, not inference
   payload; replay is bound by the original weights/Gram and numerical recipe.
3. Original-order column-v, f32 per column.
4. Actual fitting order, u32 original-column indices; require an exact permutation.
5. Salient records sorted strictly by original column. Each contains u32 column,
   f32 encoding scale multiplier,2-bit little-endian row positions (one per4 rows,
   terminal unused bits zero), then one finite E4M3FN byte per4-row group.
   Records must cover exactly the salient fitting-order prefix as a set.

Do not replace f32 parameters with f16 for a better bpw figure. Reject nonpositive
alpha/v/scales, nonfinite parameters, FP8 NaNs, and any nonfinite
base reconstruction or selected residual reconstruction/addition. Structural
validity does not prove that the supplied original weights/Gram produced the file.
Reject duplicate/missing indices, length disagreement, truncation and trailing bytes
even when the attacker recomputes all digests. Unknown versions stay unsupported.

## Interfaces and resource accounting

Expose checked borrowed views plus an owned encoded tensor. Derive every section
length with checked arithmetic from the fixed header before allocating/reading
the body. Receive byte caps and validation-workspace caps from the caller; validation
uses at most one column-sized flag array, not a dense tensor or decoded trit array.
Owned reading reserves fallibly and rejects retained Vec capacity above its cap.
Borrowed views do not claim ownership of caller storage. ExactSizeIterator claims
from in-process writer providers are checked against actual item counts.

Export directly from native fit arrays and borrowed group/residual iterators;
do not flatten/copy a dense weight matrix or clone all group parameters. A writer
I/O failure is not a successful publication. No model/receipt files are overwritten
or published by this tensor codec.

Report exact header, B3, parameter, column-v, order, residual metadata/positions/FP8,
checksum and total serialized byte components. Retained encoded length/capacity
and caller validation/execution workspace are distinct. These are logical/owned
byte accounts, not allocator/RSS, GPU memory or an empirical compression receipt.
This remains `SalientTernaryResidual`, not pure ternary or multiply-free SALT.

## Packed CPU forward

Accept the checked format view and caller-owned inputs/output/staging scratch.
Scalar V1 visits batch, output row, then original input column in ascending order.
Reconstruct one scalar `(alpha*v)*trit+beta`, add the selected FP8 correction at
that coordinate, multiply by its input and accumulate left-to-right in f32.
Traverse sorted residual records alongside columns; do not allocate/dequantize
an entire tensor or use the quantizer as an inference dependency.

Validate all input shapes/finiteness before mutation. Stage one complete output
in caller scratch so numerical overflow also leaves the output unchanged; scratch
may be dirty on refusal. Batch0 is valid. This path is scalar reference execution,
not SIMD/GPU throughput or a new portable training-manifest operation. Later optimized
kernels need their own reduction/performance conformance; no speedup is assumed.

## Verification and rollback

Use independent format fixtures, exact byte ledger/round trips, borrowed/owned/
stream-reader paths, every truncation, rehashed malformed data, caps before body
reads/allocation, invalid B3/tails/FP8, permutation and source/recipe identity
tampering. Exercise actual native fit → export → cold reopen → CPU batched forward
against the independent semantic dense result, including residual/no-residual,
negative values, empty batch and late overflow. Verify no per-call heap requests
or dense weight buffers in caller-scratch CPU execution.

Retain all original frozen campaign, quality/bytes/runtime/reproduction, independent
and human gates. No model campaign, GPU or paid compute is authorized. Rollback
removes only this optional new codec/export/CPU path; unknown QTEA files remain
explicitly unsupported rather than being interpreted as SALT or another format.
