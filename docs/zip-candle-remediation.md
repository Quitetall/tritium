# ZIP and Candle security remediation

Observed: 2026-10-21. The narrow upstream filename adaptation passes the selected local CPU compatibility tests with ZIP 9.0.3. No published Candle release currently accepts ZIP 9, so Tritium's production security gate remains blocked.

## Published dependency boundary

RustSec currently marks `zip >=9.0.0` patched for [RUSTSEC-2026-0367](https://rustsec.org/advisories/RUSTSEC-2026-0367.html), [0368](https://rustsec.org/advisories/RUSTSEC-2026-0368.html), and [0369](https://rustsec.org/advisories/RUSTSEC-2026-0369.html). These concern extraction permissions and symlink handling. A call-site reachability argument is not a dependency upgrade or clearance of Tritium's frozen advisory gate.

The crates.io APIs report latest `candle-core`, `candle-nn`, and `candle-transformers` as **0.11.0**. Core's published dependency is normal, unconditional `zip ^8.6.0`, `default_features=false`, with no ZIP features requested. All 37 core index records were inspected: their ZIP requirements are only `^0.6.6`, `^1.1.1`, `^7.2.0`, or `^8.6.0`; none admits ZIP 9. There is therefore no published Candle-core ZIP 9 upgrade available in this snapshot. [Core API](https://crates.io/api/v1/crates/candle-core), [dependencies](https://crates.io/api/v1/crates/candle-core/0.11.0/dependencies), [registry index](https://index.crates.io/ca/nd/candle-core), [NN API](https://crates.io/api/v1/crates/candle-nn), [Transformers API](https://crates.io/api/v1/crates/candle-transformers).

`^8.6.0` excludes 9.x; adding a direct ZIP 9 dependency or editing the lockfile cannot make it satisfy Candle's existing requirement. Disabling default features does not remove this non-optional dependency. [Cargo requirements](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#version-requirement-syntax), [published manifest source at release SHA](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-core/Cargo.toml).

The ZIP API reports latest **9.0.5**, Rust **1.88** minimum. Contrary to the wording of Candle issue #4042, the current ZIP 8.6.0 API reports `yanked=false`; advisory status still excludes it from the patched range. [ZIP API](https://crates.io/api/v1/crates/zip), [8.6.0 API](https://crates.io/api/v1/crates/zip/8.6.0).

## Upstream candidate

Candle main at `12bb5d1f6350f4ea9827d9086f213feec1f0af6a` still specifies ZIP 8.6.0; core inherits it unconditionally. [Workspace manifest](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/Cargo.toml#L100), [core manifest](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-core/Cargo.toml#L37).

Relevant upstream work remains open/unmerged: [#4037](https://github.com/huggingface/candle/pull/4037) bumps ZIP to 9.0.1; [#4041](https://github.com/huggingface/candle/pull/4041) adds ZIP 9.0.3 filename compatibility and regressions; [#4044](https://github.com/huggingface/candle/pull/4044) mixes ZIP changes with convolution fixes. [Issue #4042](https://github.com/huggingface/candle/issues/4042) requests a release after #4041. These are proposals, not merged or published fixes; their full reported test matrix was not independently reproduced here.

The narrow candidate is #4041, head `70f72e9cfdbfc570846ca363ead2135394af3e9a`, based on the main SHA above: upgrade ZIP; propagate fallible filename reads in both NPZ readers; collect PTH filenames through `Result`. Its tests cover borrowed UTF-8 names, owned CP437 names, and malformed NPZ/PTH archives. [Pinned NPZ changes](https://github.com/huggingface/candle/blob/70f72e9cfdbfc570846ca363ead2135394af3e9a/candle-core/src/npy.rs#L282-L300), [PTH changes](https://github.com/huggingface/candle/blob/70f72e9cfdbfc570846ca363ead2135394af3e9a/candle-core/src/pickle.rs#L670-L681), [regressions](https://github.com/huggingface/candle/blob/70f72e9cfdbfc570846ca363ead2135394af3e9a/candle-core/tests/serialization_tests.rs#L75).

## Compatibility and distribution constraints

A root `[patch.crates-io]` replacing Candle-core can test a coherent local graph, but consumers must repeat that patch: dependency manifests' patches are ignored. It is not a registry-delivered fix. `path/git + version` uses the registry version after publication; git-only/path-only dependencies cannot be published to crates.io. [Cargo overrides](https://doc.rust-lang.org/cargo/reference/overriding-dependencies.html#working-with-an-unpublished-minor-version), [publication locations](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#multiple-locations).

Tritium's interop API accepts and returns Candle `Tensor`. A renamed registry fork or mixed registry/git core sources must not be assumed interchangeable: package source participates in identity, and different crate instances expose different types. Keep all interacting Candle users on one resolved core and check consumer compilation. [Tritium API at inspected revision](https://github.com/Quitetall/tritium/blob/a9d8abea7afbae7e60dfadb8e97973e9dee4b172/crates/tritium-candle/src/lib.rs#L149-L154), [Cargo package identity](https://doc.rust-lang.org/cargo/reference/pkgid-spec.html), [type hazards](https://doc.rust-lang.org/cargo/reference/resolver.html#version-incompatibility-hazards).

Even the narrow patch needs upstream compatibility judgment: Candle publicly exposes `Error::Zip(zip::result::ZipError)`. A dependency-major bump is not automatically a safe Candle patch release. A git substitution also encounters Tritium's existing `unknown-git="deny"` policy. [Published error source](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-core/src/error.rs#L189), [Tritium source policy](https://github.com/Quitetall/tritium/blob/a9d8abea7afbae7e60dfadb8e97973e9dee4b172/deny.toml#L55-L57).

## Local CPU compatibility experiment

An isolated snapshot of Tritium `a9d8abea` used a private root patch to published Candle-core 0.11.0, retaining its recorded upstream identity `31f35b1`. Changing only ZIP from 8.6.0 to exact 9.0.3 failed compilation with three E0599 errors: two NPZ `strip_suffix` calls and the PTH filename `to_string` call now received `Result<Cow<str>, ZipError>`. Applying only #4041's filename adaptation made all four Tritium Candle tests pass, including the frozen packed-kernel reference comparison.

A private CPU-only workspace harness compiled the upstream serialization and PTH test sources directly, with their tiny published fixtures: seven serialization tests and three PTH tests passed. The serialization source includes #4041's four regressions. This is not the full upstream suite: direct package selection initially failed, and standalone offline resolution lacked optional Metal metadata; both failed attempts remain recorded.

The unchanged `cargo deny --all-features --frozen check advisories` passed on the private graph and failed on unchanged production source with all three ZIP advisories. No advisory ignore, source-policy edit, production dependency replacement, model download, or GPU run was made. These results establish selected local CPU compatibility, not downstream package identity compatibility, a distributable fix, or release clearance. The inputs, patches, locks, commands and logs are retained in the [local verification archive](/mnt/4tb/artifacts/Tritium/keep/verification/zip-candle-probe-a9d8abea-20261021).

## Recommendation

Prefer a reviewed upstream ZIP 9 compatibility change and published Candle release, then update Tritium without removing Candle or ignoring advisories. Until publication, a private root-patch experiment can establish bounded source compatibility only. A maintained registry fork is an owner decision requiring coherent public package identity, consumer migration, and release obligations—not an assumed substitute. Re-run the unchanged all-feature advisory gate and relevant compatibility/package checks on the chosen deliverable; keep unresolved distribution and qualification gates blocked. Human ADR-0053 adoption and opening Tritium's stacked PR remain separate pending actions.
