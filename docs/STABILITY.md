# API stability tiers

Tritium assigns separate stability promises to the public contracts,
the inference and training engine, and the backend adapters.

This document assigns every published crate to a tier and states what that tier
promises. It is the answer to a question the codebase previously left implicit:
`scripts/check-semver.sh:12` already excluded `tritium-nn` and `tritium-train`
as "the documented evolving 1.x tier" — a tier that was documented nowhere.

## Status of this document

[ADR 0193](adr/0193-inference-api-freeze.md) adds a v1.1 feature freeze to
the Foundation inference API. The broader tiers below still apply.

Tiers are declared here as of 2026-09-03 and are being applied incrementally.
Until a crate's header states its tier, treat this table as the authority.

The starting surface was measured on 2026-09-03 by walking every `pub enum` and
`pub struct` under `crates/*/src/**` and checking whether `#[non_exhaustive]`
appears in the attribute block immediately preceding it: **130 public enums and
240 public structs with public fields carry no seal.** Treat that as an upper
bound — it counts definitions, and some sit in private modules where they are not
reachable from outside the crate. Sixty of the 130 unsealed enums live in
`tritium-cuda`, `tritium-nn`, `tritium-train` and `tritium-serve` — the four
crates the semver gate has historically excluded, so nothing has been watching
them. The sealing pass runs Tier 1 first.

## The tiers

### Tier 1 — Stable

`tritium-core`, `tritium-format`, `tritium-spec`, `tritium-runtime`,
`tritium-cpu`, `tritium-quantize`, `tritium-testkit`, `tritium-ffi`

The public API is a contract. Every public enum and every public struct with
public fields carries `#[non_exhaustive]`, so adding a variant or a field is not
a breaking change. Breaking changes require a major version and are announced in
`CHANGELOG.md`.

`tritium-ffi` is here for its **C ABI**, which is the real contract; its Rust
surface is incidental to that.

### Tier 2 — Evolving 1.x

`tritium-ai`, `tritium-nn`, `tritium-serve`, `tritium-salt`, `tritium-train`, `tritium-cli`

These crates are the engine, and the engine changes when a measurement says it
should. Public **error enums** and published **configuration types** are sealed,
because those are what callers actually match on and construct. The rest of the
surface may change in a minor release, and such changes are recorded in
`CHANGELOG.md` rather than deferred to a major.

`tritium-cli` is a binary: its contract is the command-line surface — subcommand
names, flags and output formats — not a Rust API.

### Tier 3 — Backend and interop

`tritium-cuda`, `tritium-cuda-kernels`, `tritium-metal`, `tritium-rocm`,
`tritium-wgpu`, `tritium-wasm`,
`tritium-onnx`, `tritium-burn`, `tritium-candle`, `tritium-mcu`,
`tritium-build-info`

**No API stability guarantee.** These crates exist to reach a platform or a
framework, and they follow whatever that platform or framework does. Their public
items are reachable but unsupported: depend on them only if you are willing to
follow the upstream they track. They receive no sealing pass, and a break in one
is expected rather than newsworthy.

### Outside the tiers

- `tritium-py` ships to PyPI, not crates.io. Its compatibility promise is the
  wheel/ABI matrix in [`docs/compatibility.md`](./compatibility.md).
- `tritium-benches` sets `publish = false` and is not part of any public surface.

## How this interacts with the semver gate

`scripts/check-semver.sh` runs `cargo-semver-checks`. During the 1.1.0 release
candidate window it **reports** rather than blocks: the breaking-change list is
recorded against the release-candidate section of `CHANGELOG.md` instead of
failing CI, because deliberate API changes are the point of a release candidate.
It returns to blocking when 1.1.0 ships.

The normal comparison uses a published baseline. The
[semver script](../scripts/check-semver.sh) lists the exact crates and
features it checks. It excludes `tritium-cuda` because the published
RC baseline required NVCC. The current CUDA consumer checks
[prebuilt Rust images](../crates/tritium-cuda-kernels/README.md).
The kernel crate also falls outside the current comparison list.

The check compares default features on both sides. This leaves
opt-in features such as `serve`, `cuda`, `rocm` and `nccl` outside its
coverage. The script rejects a later published baseline until the
feature restriction is revisited. A default-feature result gives no
assurance about a feature-specific API or the CUDA launch contract.

## Adding a crate

State the tier in the crate's `lib.rs` header and add it to the table above in
the same change. A crate with no stated tier is Tier 3 by default, because
promising less than you deliver is recoverable and the reverse is not.
