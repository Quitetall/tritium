# ADR 0198 — Lossless radix-3 storage for Qwen4 T2

Status: **PROPOSED**, 2026-12-14. Development only. Extends
[0195](0195-qwen4-ple-t2.md) and implements the fixed-stride option in
[0061, work order 6](https://github.com/Quitetall/tritium/pull/144).
No change to [the inference interface](0193-inference-api-freeze.md).

## Decision and invariants

A new child uses exactly one `ple-t2-b3-v1` extension **instead of**
`ple-t2-v1`. The existing filename `ple-t2.safetensors` holds exactly one
U8 tensor `ple_t2_b3_rows` of shape [padded rows, 56]. Never guess the codec.
Layer, row numbering, dimensions and computation remain as in ADR 0195.

Each G128 plane independently uses SALT V2 B3: digit = trit + 1, five
least-significant-first radix-3 digits per byte. Reject codes 243–255.
Bytes 0–25 and 26–51 each end with three live digits and two **1** digits
(semantic zeros); terminal bytes must be 108–134. Copy both finite
little-endian binary16 scales verbatim to bytes 52–55. No refit, plane
fusion or truncation. Preserve independent one-record positioned reads.
This uses 8,960,200,704 payload bytes vs 10,880,243,712 for D2 at 160,003,584
rows. This is a disk saving, not a VRAM, throughput or quality claim.

## Build and rollback

Build the release `qwen4_ple_b3` example in tritium-nn. Run
`qwen4_ple_b3 build D2_CHECKPOINT NEW_DIRECTORY` on Linux. Require the
original table SHA-256 from the parent manifest. Write in bounded batches,
sync, then read back and independently check all trits, padding and scale
bits against the parent before writing the child manifest last. Refuse an
existing output. A failed build is not deployable. Recheck with
`qwen4_ple_b3 verify D2_CHECKPOINT NEW_DIRECTORY` before using a moved
artifact. Loading is lazy, not a full content check. Keep both parents:
the child links the 40 original layers and preserved tensors and needs
the original tokenizer/config. Its manifest and local identity differ;
a prepack pin for a different manifest is not automatically valid. Select
the old directory to roll back.

Variable-size entropy blocks might save more but introduce an index,
page amplification and variable decode costs. Compare them separately
against this fixed-stride control. Require independent qualification
before deployment; no score or release decision is implied.
