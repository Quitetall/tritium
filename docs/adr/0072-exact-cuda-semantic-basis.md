# ADR0072 — Exact device basis for shared CUDA tensors

Status: PROPOSED (implementation candidate, 2026-10-12)

Plan0055 P2/P4 prerequisite; extends ADR0071's private packed adapter without
changing serialized tensors, upload identities or payload budgets.

## Decision

Move the shared CUDA additive tensor's forward activation basis and inverse
embedding basis onto the device. Preserve core normalization bits, butterfly
ordering and SignedRht sign hashing/indexing across the input axis. Forward is
H D; inverse is D H, with signs keyed by the original column, not repeated per
block or changed across batch rows. No new public rotation parameter or format.

Implement each independent butterfly stage as an ordered stream launch over
global device storage. This supports every already-admitted block width without
a shared-memory size cutoff, additional large scratch or silent host fallback.
Identity remains a no-op; normalization uses the core-equivalent exact f32 bits.
The private kernels stay separate from legacy resident decode kernels, which
remain unchanged. This is exact reference-oriented execution, not a claim of
fused, optimal-launch-count, warp-optimized or whole-model resident execution.

The current host-slice matmul contract still returns transformed activation
scratch, so nonidentity matmul requires a scratch download. Gather performs its
inverse transform before its sole result download. Device transforms reuse the
already allocated activation/gather buffer; tensor payload bytes are unchanged.
Future resident graph execution may reuse the same private device operation
without host scratch observation. This candidate does not expose a fake resident
executor, change floating-point gates or enable approximate transforms.

## Verification and rollback

Actual physical tests must match forward scratch, logits and inverse gather
bitwise against the shared core over frozen Uniform and candidate PerTile
vectors. Add wider block/column, multiple batch, signed-zero/subnormal, seed/
domain and inverse-order tests through the public backend tensor interface,
without duplicating an arithmetic oracle. Missing GPU is a hard failure for
these tests. Run dense/SALT/DeltaNet regressions and strict feature checks.
Only separately executed empirical gates may qualify release performance,
whole-model memory/quality or hardware support; this record mints none.

Rollback restores host basis handling in the packed adapter, retaining native
packed weights and all exact semantics/payload declarations. Remaining: fused
rotation/projection, graph ownership/activation residency, KV/batching/MTP,
full model parity/performance/physical bytes and the original v1.1 release scope.

## Scoped checkpoint — 2026-10-12

Code `3beabb2c6b3cbaf508ec0dd8dfd008a74b6e7957`, based on published `fc6a06af`,
implements private sign, butterfly and normalization kernels, actual packed
matmul/gather integration, and public-interface wide-basis tests. Device storage
is transformed in place; Identity avoids extra transform kernels. No retained
dense shadow, new public interface, serialized format or payload-byte change.

Frozen-source run `tritium-semantic-basis-scoped-20261012.service`, invocation
`2f5468ba033d4515a447889e73cecc99`, finished inactive/dead, MainPID 0,
Result success, ExecMainStatus 0, controller exit 0 at `2026-10-12T11:43:26Z`.
Physical RTX 4090 `GPU-1790118a-a6d7-4eaf-fcac-dcacac5f4351`, driver 615.71.09:

- `cargo test --locked -p tritium-cuda --features cuda --test semantic_basis
  --test semantic_packed --test semantic_additive --test semantic_dense
  --test salt_v2_g64 -- --nocapture`: 11 passed, no failures/ignores.
  Includes 180 frozen Uniform combinations, 624 candidate PerTile combinations
  and 387 wider-basis combinations. All compare actual GPU forward scratch,
  matrix outputs and inverse gather against shared core; the wider test compares
  f32 bits, covers block widths 1..4096 (selected powers of two), cols 4..4096,
  three codecs, three activation rows, repeated/ordered gathered rows, seed 7/
  domain 9 and max-u64 seed/domain 0, signed zero/subnormal/large activations.
- `cargo test --locked -p tritium-nn --features cuda --test
  qwen35_deltanet_cuda -- --nocapture`: 1 passed; no skip, actual device residency
  and exact host/device recurrence asserted.
- `cargo test --locked -p tritium-core --lib`: 14 passed;
  `cargo check --locked -p tritium-core --no-default-features` passed.
- Strict CUDA all-target Clippy passed with explicit check-only PTX, not device
  qualification. Formatting, diff/source hash checks, normal staged precommit
  and normal commit hook passed. Total scoped tests: 26 passed, 0 failed/ignored.

Source archive SHA-256
`894b92d07179e13ed3b1ba060ad334a09e1aba7434e2a26ac151edc30f0e60a2`.
Commit-tree source hashes match the frozen tested files. Durable evidence:
`/home/brianklam/Projects/Tritium/archive/verification/semantic-basis-wip-20261012/`.
Manager build/test unit figures: 21.123s CPU, 23.674s wall, 1.4G memory peak;
these are **not** inference throughput, latency or model VRAM measurements.
Normal full prepush/publication is recorded separately. No whole-graph resident,
GPU launch optimization, full model quality/bytes/performance or release verdict.

## Publication and remaining measurement

Normal full prepush succeeded, publishing exact tip
`3beabb2c6b3cbaf508ec0dd8dfd008a74b6e7957` to
`feat/release-input-admission`; remote readback matched at
`2026-10-12T11:47:09Z`. Managed publication unit
`tritium-semantic-basis-publish-20261012.service`, invocation
`5d03eb2f1a134eb795e1e26802ae3745`, finished inactive/dead, MainPID 0,
Result success, ExecMainStatus 0, controller exit 0. The normal hook checked
pushed-tree formatting, workspace all-target strict Clippy and all configured
GPU-feature legs, with no fmt-only/no-verify/force bypass. This is local gate
evidence, not hosted CI or the full physical hardware matrix.

The legacy throughput gate's configured default
`~/.cache/tritium-models/bitnet-2b4t-gguf/ggml-model-i2_s.gguf` is absent on
this machine. No benchmark was launched or skip counted as success. A verified
alternate model path and warm capacity/quiet-box protocol are still needed for
the original performance gate. This does not block further software work and
does not qualify speed from unchanged legacy kernels or operation parity.
