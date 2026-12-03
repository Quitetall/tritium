# ADR0071 — Native packed additive tensors on the shared CUDA interface

Status: PROPOSED (scoped implementation verified, 2026-10-12; not owner-approved release qualification)

Plan0055 P2/P4 prerequisite. Does not qualify whole-model residency or v1.1.

## Decision

Replace the CUDA semantic additive-to-dense expansion with device-owned canonical
D2/B3/S34 plane bytes, exact declared F16/F32 scale bytes and bounded indexing.
Support the currently admitted Uniform/PerTile layouts, free/tied scales and
group/tensor anchors through the same upload_tensor/matmul/embed_rows contract.
Use the canonical format packers and shared view validation; never retain a
decoded dense weight matrix or invent another public tensor format. Private
device headers/indexing are implementation data, included in payload accounting.
Capabilities advertise Native only for the implemented domain; unsupported
laws/groups/codecs stay unsupported rather than silent dense expansion.

CUDA kernels execute direct add/subtract/skip in reference plane/group order,
with fused multiply/add disabled. Tied ratio is evaluated on the host once and
its repeated f32 products preserve the declared relation. Gather decodes only
selected rows, including absent compact tiles and ragged codec boundaries.
The current interface explicitly accepts host activation/output slices and
caller-owned basis scratch. It retains shared core forward/inverse basis
handling; this candidate does not claim device-resident activations, fused
rotation, full graph residency, no host transfer or high-performance kernels.
Dense semantic tensors keep their existing native path.

## Verification

Run frozen uniform and per-tile testkit vectors on the physical CUDA device,
without a self-skip; require exact reference forward/gather values and payload
declaration/allocation equality. Exercise independent ownership, strict native
policy, budgets, malformed inputs, tensor/row/group/ragged/multiplane/zero-tile
cases and source lifetime. Existing dense and legacy SALT CUDA tests remain
applicable. Compile-only checks cannot qualify this capability. Measured whole
artifact/resident compression and throughput, full-model parity and the full
hardware matrix remain separate empirical gates. No SOTA/release approval is
minted by this implementation or its performer.

Rollback restores the explicitly Emulated dense-expanded semantic adapter;
native_only must then reject additive upload again. Immutable model identities
and serialized formats are unchanged. Update payload declarations atomically
with storage changes; existing caller budgets must never count old dense bytes
while retaining different physical payloads.

## Scoped implementation checkpoint — 2026-10-12

Code commit `971ff69fc98ded22968ca3914e0273fa700c5ab3` implements the
private packed adapter and kernel through the existing shared interface.
The previous rejection of nonfinite decoded weights remains: a conservative
scale bound handles ordinary inputs without decoding; overflow-risk inputs use
one reusable row through the shared core, not a full matrix. Cancelling finite
planes remain admissible. No retained decoded shadow is created.

Separately executed frozen-source run
`tritium-native-packed-scoped-20261012.service`, invocation
`94a9389de7684c929578793b35a6f138`, finished with exit 0 at
`2026-10-12T11:22:09Z`. RTX 4090 device
`GPU-1790118a-a6d7-4eaf-fcac-dcacac5f4351`, driver `615.71.09`:

- `cargo clippy --locked -p tritium-cuda --features cuda --all-targets -- -D warnings`
  passed in explicit `TRITIUM_CHECK_ONLY=1` mode (compile evidence only).
- Actual nvcc/device tests, with check-only unset: `semantic_packed`,
  `semantic_dense`, `semantic_additive`, `salt_v2_g64`: 10 passed.
  Packed conformance covers 180 frozen Uniform and 624 candidate PerTile cases,
  including F16/F32, tied/free, three codecs/bases, ragged/pruned tiles,
  exact forward/gather, budget accounting, source lifetime and foreign owner
  rejection. The older evidence replay test now reports Native and counts
  header bytes. Overflow rejection remains tested, not deleted.
- `cargo test --locked -p tritium-nn --features cuda --test qwen35_deltanet_cuda`
  passed (1 test); the log has no skip and the test asserts actual device
  residency, default selection, explicit opt-out and exact host/device values.
- CUDA default library: 10 passed; doctests: 0; total 21 passed, 0 failed,
  0 ignored. Formatting, diff check and source hashes before/after passed.
  Normal staged-tree precommit gate and normal commit hook passed.

The 2x132 D2/F32 fixture allocates/reports exactly 166 payload bytes (60 header,
66 plane, 40 scales), versus 1056 bytes for its dense F32 matrix. This is a
fixture payload-accounting check, **not** a measured whole-model compression or
VRAM receipt. The 2x4 fixture instead occupies 70 bytes versus 32 dense bytes;
small tensors are not falsely advertised as compressed. No throughput claim.

Durable source, controller, logs, hashes, failed initial fixture run and command
record: `/home/brianklam/Projects/Tritium/archive/verification/native-packed-wip-20261012/`.
The frozen source archive SHA-256 is recorded in that directory. Whole-model
residency, fused GPU rotation, optimized warp kernels, model-quality/bytes/
performance, P0-P7 gates and independent release authorization remain open.

## Publication-gate repair

Normal full prepush on `971ff69f` found a real CUDA-feature
`clippy::large_enum_variant` error in the earlier CLI bridge. Code follow-up
`fc6a06afd951dac94448d46267ebafa4246b6163` boxes both private runner variants,
preserving generation dispatch while avoiding embedded backend state. This is
an internal representation correction, not a new serialized/public contract.
Frozen scoped run `tritium-native-packed-cli-fix-20261012.service`, invocation
`b0b81f5c49894dbc8c327f509a243387`, exited 0 at `2026-10-12T11:29:56Z`:
strict CLI nccl-feature Clippy, 8 default generation tests, 8 nccl-feature CPU
generation tests, source hash/format/precommit checks pass. Check-only feature
tests do not establish physical NCCL operation. The failed normal publication
attempt and subsequent normal retry are retained in the same durable archive;
remote publication requires terminal success and exact remote readback.

Normal full prepush retry succeeded and published code tip
`fc6a06afd951dac94448d46267ebafa4246b6163` to
`feat/release-input-admission`; exact remote readback matched at
`2026-10-12T11:33:08Z`. Managed retry unit
`tritium-native-packed-publish2-20261012.service`, invocation
`975967fe737642c48786b12737db09fd`, was terminal inactive/dead, MainPID 0,
Result success, ExecMainStatus 0, controller exit 0. The normal hook checked
the pushed commit tree: format, workspace all-target strict Clippy and all
configured GPU-feature Clippy legs. No fmt-only/no-verify/force bypass.
This is local publication-gate evidence, not hosted CI, full test-matrix or
independent empirical release clearance. The same push also publishes the
preceding local seek/migration/shared-loader/runner/serving/DeltaNet commits;
their own scoped records still define their verification limits.
