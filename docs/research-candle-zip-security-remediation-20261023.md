# Candle ZIP security remediation and publication boundary

Research snapshot: 2026-10-23. Primary-source investigation, not an accepted
contract, security qualification, or implementation. Product inspected read-only
at `8d3728406c8526423542c3023ae1f826ec9240a6`, in
`/home/brianklam/.codex/worktrees/calibration-cache-20261010/Tritium`.
No clones, builds, caches, external writes, or temporary files were created.

## Recommendation

The proper interoperable crates.io repair is a published upstream Candle release
containing ZIP 9 support, followed by a Tritium dependency update and complete
verification of the packaged consumer graph. The missing repair is already
proposed upstream: **Candle PR #4041**, commit
`70f72e9cfdbfc570846ca363ead2135394af3e9a`, based directly on current main
`12bb5d1f6350f4ea9827d9086f213feec1f0af6a`. Both it and the simpler Dependabot
PR #4037 were open and unmerged at inspection. A merge is not a registry release.
[Complete compatibility patch](https://github.com/huggingface/candle/commit/70f72e9cfdbfc570846ca363ead2135394af3e9a),
[PR #4041](https://github.com/huggingface/candle/pull/4041),
[PR #4037](https://github.com/huggingface/candle/pull/4037),
[release request #4042](https://github.com/huggingface/candle/issues/4042).

A root-level pinned patch is a reasonable bounded **development/integration
validation** path while waiting. It must not be represented as fixing the
unmodified crates.io artifact for downstream users. A controlled binary/wheel
could technically embed code built from that patched graph, subject to the
project's same-source packaging, licensing, security, and release gates; this
does not establish an automatically interoperable crates.io library release.
No new fork publication, upstream comment, PR, or issue was authorized or made.

## Verified dependency and advisory state

Tritium's root `Cargo.toml:139` declares `candle-core = { version = "0.11",
default-features = false }`. `crates/tritium-candle/Cargo.toml:20,26` enables it
through the supported `candle` feature. Its public implementation accepts and
returns Candle `Tensor` and implements Candle `CustomOp1` (local
`crates/tritium-candle/src/lib.rs:98,149`). This is a public Rust type boundary,
not a private command-line dependency that can be freely replaced.

The live crates.io sparse index's latest Candle core entry is **0.11.0** with a
non-optional `zip ^8.6.0` dependency and ZIP default features disabled. Upstream
main still specifies ZIP 8.6.0. Cargo caret resolution cannot satisfy that
requirement using ZIP 9; adding an independent ZIP 9 dependency does not repair
the ZIP 8 edge. [Candle registry index](https://index.crates.io/ca/nd/candle-core),
[pinned upstream workspace manifest](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/Cargo.toml#L100),
[Cargo version requirements](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#caret-requirements).

All three cited RustSec advisories declare patched versions `>=9.0.0`:

- RUSTSEC-2026-0367 concerns privileged permission bits during extraction.
  [Advisory](https://rustsec.org/advisories/RUSTSEC-2026-0367.html).
- RUSTSEC-2026-0368 concerns symlink targets outside the extraction destination.
  [Advisory](https://rustsec.org/advisories/RUSTSEC-2026-0368.html).
- RUSTSEC-2026-0369 concerns permissions applied through symlinks.
  [Advisory](https://rustsec.org/advisories/RUSTSEC-2026-0369.html).

This research does not prove Tritium's model inputs can exercise those APIs or
that any exploitation occurred. Conversely, absence of demonstrated reachability
does not meet the frozen no-unwaived-advisory release gate. No waiver, target
exclusion, feature suppression, fake version, or security acceptance is proposed.

The current ZIP sparse index ends at **9.0.5**, not the patch's minimum 9.0.3;
both declare Rust 1.88. A `9.0.3` caret requirement can select later 9.x versions.
The exact lockfile resolution must be tested and rescanned against a freshly
fetched advisory database; this note does not assert that the entire new graph
is advisory-free. [ZIP registry index](https://index.crates.io/3/z/zip).

Evidence conflict: upstream issue #4042 states ZIP 8 releases were yanked, but
the live sparse index inspected here reported `yanked:false` for all nine
8.0.0–8.6.0 entries. Treat the issue's yank assertion as unverified/conflicting,
not as a confirmed explanation for resolver behavior. The incompatible patched
version requirement independently establishes the remediation problem.
[Issue #4042](https://github.com/huggingface/candle/issues/4042),
[ZIP index](https://index.crates.io/3/z/zip).

## Exact upstream repair scope

The complete four-file PR #4041 changes:

1. Root ZIP requirement from 8.6.0 to 9.0.3, defaults still disabled.
2. Two NPZ readers in `candle-core/src/npy.rs` use fallible `name()?` and handle
   borrowed/owned `Cow<str>` names correctly when stripping `.npy`.
3. `candle-core/src/pickle.rs` collects fallible ZIP filenames into a `Result`
   before PTH tensor-info processing.
4. Serialization regression tests cover UTF-8 borrowed filenames, CP437 owned
   filenames, malformed NPZ, and malformed PTH.

The PR author reports CPU and Metal checks and 208 CPU tests. Those are
**upstream author claims**, not independently rerun Tritium evidence. PR #4037
only changes the requirement to 9.0.1; it does not contain the required source
adaptation and is not the complete candidate. Use the complete patch as the
starting point, then verify locally rather than copying reported pass counts.
[Pinned patch](https://github.com/huggingface/candle/commit/70f72e9cfdbfc570846ca363ead2135394af3e9a),
[upstream PR description](https://github.com/huggingface/candle/pull/4041).

Candle also exposes `Error::Zip(#[from] zip::result::ZipError)` publicly. A ZIP
major upgrade therefore changes an exposed dependency type even though this
patch otherwise leaves Tensor/CustomOp interfaces unchanged. Upstream must own
its release/versioning decision; Tritium must inspect its own compatibility
contract when upgrading. [Pinned Candle error definition](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-core/src/error.rs#L183-L185).

## Why local patches do not fix ordinary registry consumers

| Candidate | What it honestly accomplishes | Publication/interoperation limit |
| --- | --- | --- |
| Root `[patch.crates-io] candle-core = { git, rev }` or local path | One controlled graph can compile/test the genuine patched source; a root patch can unify compatible Candle users in that graph | Dependency patches are ignored by consumers; the consuming workspace must repeat the patch |
| Direct Git/path dependency with `version = "0.11"` | Locally selects the patched copy and checks its declared version | Packaging uses the registry version instead; currently that means unchanged Candle 0.11.0 and ZIP 8.6 |
| Git/path dependency without a registry version | Controlled source build can use exact patched revision | crates.io disallows non-registry runtime dependencies, including path-only dependencies |
| Renamed published Candle fork | Technically publishable if correctly licensed, named, versioned and authorized | Distinct package/source identity yields distinct Tensor/CustomOp types; not drop-in interoperability with consumers of original registry Candle |
| Backport all ZIP fixes while retaining ZIP 8 package/version | Could create a source-level maintenance branch requiring substantial security validation | Does not satisfy current RustSec patched range; relabeling ZIP 9 code as ZIP 8 or fabricated upstream versions is not acceptable remediation |
| New genuine upstream registry Candle release with ZIP 9 support | Repairs ordinary crates.io consumer resolution and preserves the upstream package identity | Requires upstream publication, compatibility checks, new resolution, security scanning and Tritium qualification |

These conclusions follow from Cargo's documented root-only patch behavior,
registry fallback for multiple-location dependencies, and source-qualified
package identities. The renamed-fork type consequence is an inference applied
to the actual public Tensor/CustomOp boundary inspected above; no compiler
reproduction was run in this read-only research task.
[Overriding dependencies](https://doc.rust-lang.org/cargo/reference/overriding-dependencies.html#the-patch-section),
[multiple locations and publication](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#multiple-locations),
[local paths in published crates](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#local-paths-in-published-crates),
[source-qualified package IDs](https://doc.rust-lang.org/cargo/reference/pkgid-spec.html).

Merely vendoring code into another published crate is not a seamless escape:
embedding or renaming Candle defines another public type universe. Requiring
every consumer to apply the same explicit root override can provide source
workflow interoperability but is a different distribution contract, not a
transparent fix to a normal crates.io installation.

## Actionable next sequence

1. Keep current all-feature security gate red and preserve all supported Candle
   functionality. Record PR #4041 and the missing registry release as the exact
   external dependency, not a generic unknown.
2. If local work proceeds before publication, validate a pinned complete patch
   in isolated scratch with source identity and lockfile captured. Include NPZ
   borrowed/owned names and malformed archive tests, Tritium Candle conformance,
   downstream Tensor/CustomOp interop, all-feature checks, package normalization,
   and an advisory scan. Label any result development-only for registry release.
3. After a genuine upstream release, update the Candle constraint/lockfile to
   that release and remove local overrides. Check the packaged normalized
   manifest and a clean external consumer resolving only registry dependencies;
   confirm the actual graph has no ZIP 8 edge. Run the frozen security gate with
   a fresh database, then the relevant platform and compatibility gates.
4. If publication remains delayed, continue independent release work. An
   authorized upstream contribution or explicit distribution-contract change
   would require separate action; do not silently publish a fork, waive the
   advisory, drop Candle support, or count a patched local wheel as the full
   public Rust package release.

## Evidence and limitations

Primary GitHub REST responses were fetched with `curl --max-time 20` under
`timeout 25s`; source/manifests and sparse indexes were read without writing to
disk. GitHub PR #4041 reported `state:open`, `merged:false`, `mergeable:true`,
head `70f72e9cfdbfc570846ca363ead2135394af3e9a`; its sole parent was current main
`12bb5d1f6350f4ea9827d9086f213feec1f0af6a`. These mutable external facts must be
refreshed before implementation. The crates.io JSON API returned HTTP 403, so
registry claims above use the first-party sparse index instead. No claim about
upstream approval, merge timing, release timing, end-to-end security, ABI
qualification, or independent acceptance is made.
