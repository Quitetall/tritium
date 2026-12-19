# ADR 0197 — A disposable B3 image for Qwen4 routed experts

Status: **PROPOSED**, 2026-12-14. Local development, work order 2 of
[PR #144](https://github.com/Quitetall/tritium/pull/144). Not a new
checkpoint or an amendment to the [inference interface](0193-inference-api-freeze.md).

## Decision

For Linux Qwen4-35B-A3B uniform P2 checkpoints with Q8 shared experts,
persist the two routed stacks per layer in exactly the layout accepted by
`upload_salt_v2_b3_uniform`. A separate offline builder uses the same Rust
D2 → B3 routine as the reference loader. No new quantization, GPU kernels,
code generation or compiler migration. The canonical model remains required:
Q8 mixers/shared experts, router, head, preserved weights, tokenizer,
configuration and the selected PLE stay in their original files. The cache
is not included in the canonical model digest. Charge it separately on disk.

V1 is a single 14,092,861,440-byte data file and a bounded index. Layer order
0..39, gate/up then down, respectively 262144 × 2048 and 524288 × 512,
two planes per 256-column tile, each 52 bytes of radix-3 digits and two
little-endian FP16 scales. For each tensor store all payload then all scales;
all 80 offsets are implied by geometry and aligned to 4096. No pointers,
PTX or architecture-dependent driver objects. Recreate small CUDA allocation
maps as usual. Change the ABI key for any layout or scale convention change.

Build in a private staging directory on the destination filesystem under a
16 GiB payload limit. Sync data and index, read back every record, then
rename the directory. Pin the BLAKE3 of the index in its absolute directory
name. The operator supplies the trusted pin; a model cannot request a cache.
The index binds the packing ABI, manifest/config digests, Linux source layer
device/inode/size/ctime/mtime stamps, and input and packed hashes per tensor.
Check the stamp before use and the packed hash before each upload. Hot opens
intentionally do not rehash D2 payloads: the stamp is a local invalidation
shortcut for immutable files, not authentication. Compare rehashes all source
experts and compares every payload and scale against a fresh pack. Do not use
untrusted cache directories or change source files while a model is open.

## Alternatives, scope and rollback

Use bounded positioned reads, not a whole-file resident copy, an unsafe
mapping of a mutable file, or a second authoritative model. The serial reader
remains the control. For the separate CUDA staging experiment set
`TRITIUM_QWEN4_PREPACK_OVERLAP=1` alongside the pin. One CPU producer reads
and checks the next tensor while the CUDA owner uploads the current one.
A synchronous handoff bounds lookahead to one; dropping the reader disconnects
and joins the producer. No uploads before checksum and ordering checks. Charge
the extra host buffer (up to one 224 MiB stack plus scale scratch), and
compare fresh processes on the same device without changing cache policy.
Unset the variable to roll back. Mapping and pinned memory remain separate. Do not
cache ragged, rotated, corrected or ternary shared stacks as uniform weights.
Ordinary execution without a pin follows the canonical path. A requested
invalid image fails closed; unset the process-local selection to roll back.
No automatic rebuilds or persistent writes during inference.

## Local reproduction

Use a reader supporting the checkpoint extensions. For the T2 candidate,
apply this PR's changes to the reader in [#143](https://github.com/Quitetall/tritium/pull/143).
Build the release `qwen4_prepack` example from tritium-nn and the CUDA
`qwen4_pilot` example from tritium-ai. Use a fresh private cache root with
sufficient free space. Run under local resource limits:

```sh
qwen4_prepack build "$MODEL" "$CACHE_ROOT"
# IMAGE is the exact absolute digest directory printed by build.
qwen4_prepack compare "$MODEL" "$IMAGE"
qwen4_prepack verify "$MODEL" "$IMAGE"
```

The internal selector `TRITIUM_QWEN4_PREPACK` applies to local resident
loads in this process, not to an already-running server. Compare fresh
processes with the selector absent and then set to IMAGE, same binary,
device, checkpoint and prompts. Time startup and first visible response
separately; compare generated text, counts, stop reason and forced logits.
Report cache creation, storage, warm/cold conditions and contention. Host
preparation alone is not CUDA load time or proof of a throughput gain.
No default rollout or release credit follows from this experiment.
