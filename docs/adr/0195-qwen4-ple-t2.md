# ADR 0195 — File-backed Qwen4 two-plane n-gram embeddings

Status: **PROPOSED**, 2026-12-14. Development candidate for
[plan 0060](../plans/0060-qwen4-benchmarks.md); not a default or a release claim.
[ADR 0193](0193-inference-api-freeze.md) still freezes the user interface.

## Why

The 35B A3B model hashes each token to 16 rows in a 160,003,584 × 128
n-gram table. The file-backed INT8 table takes 130 bytes per row. Its
20.80 GB payload alone is almost as big as the P2 + Q8 checkpoint. A
two-plane fit needs 68 bytes per row (10,880,243,712 bytes). This proposal
changes neither the ordinary token embeddings nor the language head.

## Decision for this experiment

Declare `ple-t2-v1` in the new checkpoint's `tritium-ternary.json`
`extensions` array. Do not edit the parent. The fixed file
`ple-t2.safetensors` must contain exactly one contiguous U8 tensor
`ple_t2_rows` with shape [padded rows, 68]. No filenames from metadata.
Use the source configuration and hash constants for the single PLE at
zero-based layer 1. The row number is the global n-gram id, in numeric
source shard order. Read one record at a time:

- Bytes 0–31, 32–63: two planes of 128 D2 trits. Code = trit + 1, four
  codes per byte, least significant pair first. Code 3 is invalid.
- Bytes 64–65 and 66–67: two finite little-endian binary16 scales.
- Return the sum of the two scaled trits in f32. No full-table expansion.

The artifact inventory, local identity and byte report include this file
instead of source weight shards. Keep the original tokenizer, generation
settings and config. Reject a missing or undeclared table, invalid geometry,
an explicit INT8 override, and invalid records. Shape is checked before
inference; codes and scales are checked on access. Use a separate full hash
check for corruption elsewhere. Old readers rejecting unknown extensions
cannot silently substitute BF16.

## Compatibility and rollback

Pass a new checkpoint path or alias to the existing load, chat or serve
commands. No flags, new public inference methods, or changes to prior
checkpoint semantics. Roll back by selecting the original directory and
the ordinary BF16 or INT8 path. Keep the candidate and parent identities
separate. A reference to the parent files depends on their continued
availability; it is not a standalone distribution.

Require native gather parity, packed generation and timing on the device.
The paired MMLU sample uses dequantized weights, not this runtime. It is
not proof of deployment quality, benchmark superiority or release readiness.
