# Contributing to Tritium

Tritium accepts focused fixes, backend ports, estimator research, documentation,
and reproducible model evidence. Start with an issue for changes that alter a
public contract, artifact schema, conformance vector, benchmark claim, or release
gate. Small bug fixes may go directly to a pull request.

## Before opening a change

- Read [GOVERNANCE.md](GOVERNANCE.md), the
  [public research-record policy](docs/RESEARCH.md), and the
  [release-candidate guide](docs/release-candidate.md). The active planning
  archive is maintainer-only; request a specific decision or work order through
  the [issue tracker](https://github.com/Quitetall/tritium/issues).
- Keep dependencies pointing inward as described in the
  [architecture guide](docs/book/src/architecture.md).
- Do not weaken a frozen conformance, quality, physical-byte, or security gate to
  make a result pass. Propose a versioned contract change instead.
- Do not describe compile-only, emulated, synthetic, or structural evidence as a
  hardware, performance, model-quality, or SOTA result.

## Development workflow

Use a focused `agent/<task>` branch off `yellow` (see Branches) and include tests
that fail before the change. The normal
CPU gate is:

```sh
cargo fmt --check
cargo test --workspace --exclude tritium-py --no-fail-fast
cargo clippy --workspace --all-targets -- -D warnings
PYTHONPATH=crates/tritium-py/python pytest -q crates/tritium-py/tests
npm --prefix packages/tritium-web run check
./scripts/check-semver.sh
git diff --check
```

The API comparison requires the external `cargo-semver-checks` contributor
tool (`cargo install cargo-semver-checks --locked`); it is not a runtime
dependency. Check availability with `cargo semver-checks --version` before
starting the full comparison. A missing checker is an unavailable gate, not
evidence of API compatibility: `check-semver.sh` fails even in report mode.

Run only the applicable subset while iterating, then report every gate you ran,
every skipped optional dependency or hardware lane, and every remaining blocker.
GPU, browser, model, package, and deployment claims require receipts from the
declared physical target; a skipped test is not a pass.

The pre-push hook in `.githooks/` refuses pushes to `green` and `main` and runs
`tools/fast_gate.sh` (`just gate`): `cargo fmt --all --check`, the public API
projection check, clippy on the crates the diff touches and the changed Python
test files, on the **committed tree** in a scratch worktree. The workspace
clippy and the GPU-feature clippy legs run in green's CI and in
`just green-gate`. Enable the hooks once per clone (`just push` passes them
explicitly):

```sh
git config core.hooksPath .githooks
```

The pre-commit hook runs `./scripts/verify-gates.sh precommit` against the
staged tree. It checks staged whitespace, Rust formatting, Python/shell/JSON
syntax, and the web package check when those paths change. It builds an
isolated staged snapshot, and uses an independent temporary repository for web
release checks that require a clean Git tree. It never touches the caller's
index or branch, never inspects unrelated working-tree WIP, and fails closed
when a required checker is unavailable. For explicit local tiers, run
`./scripts/verify-gates.sh prepush`, `ci`, or `release`.

These explicit tiers also run strict workspace Clippy for Windows GNU when the
target and MinGW compiler are installed (excluding the Python extension). This
checks non-Unix code and Windows-specific layout lints without linking or running
Windows executables. Missing prerequisites are explicitly skipped; native Windows
CI still proves the platform test/lint result. A plain cross-target `cargo check`
does not catch those lints.

The fast gate checks the commit being pushed, not your working tree, so
uncommitted work never affects the verdict; `git push --no-verify` bypasses it
(green's CI still runs every gate). The first run compiles into a dedicated
cache under `$XDG_CACHE_HOME/tritium-prepush` (default `~/.cache/tritium-prepush`)
and is slow; later runs are incremental.

Code behind the GPU-toolkit features (`cuda`, `nccl`, `rocm`, `wgpu`) can be
type-checked and linted **without any GPU toolkit installed**.
`TRITIUM_CHECK_ONLY=1` lets the kernel build scripts emit placeholders
for these checks. To build and run the CUDA backend, follow the
[CUDA Rust bundle guide](crates/tritium-cuda-kernels/README.md).

```sh
TRITIUM_CHECK_ONLY=1 cargo clippy -p tritium-rocm --features rocm --all-targets -- -D warnings
```

CI runs this for every gated crate (the `gpu-feature-check` lane), so a change
that breaks a feature combination you cannot build locally is caught at review
time, not on someone's hardware later. Check-only builds can never load a
kernel — they are for compilation evidence only, never for runtime claims.

## Branches

LamQuant, Ranger and Tritium share one branch model, the same `just` recipes
and a byte-identical `tools/promote.sh` (owner decision 2026-12-12).

| Branch | Gets work by | Requirement | Moves by |
| --- | --- | --- | --- |
| `yellow` | a pull request from `agent/<task>`, merged with a merge commit (`gh pr merge --merge --delete-branch`) | the local diff-sized gate (`tools/fast_gate.sh`, run by `.githooks/pre-push` and `just gate`); no required remote CI | the pull request's merge |
| `green` | a pinned pull request `promote/<sha>` into green, opened by `just promote yellow green --apply` | green's required checks, run by the green CI on that exact SHA (`just green-gate` runs the gate locally) | `just promote yellow green --apply --sha SHA`: `tools/promote.sh` fast-forwards the ref |
| `main` | the owner's approval | nothing more: the SHA already passed on green | `just promote green main --apply`, fast-forward only |

- Work: `just start NAME` (a worktree off `origin/yellow` on branch
  `agent/NAME`), `just commit MSG`, `just push` (the pre-push hook runs the
  gate), `just pr TITLE BODY`, merge, `just done NAME`. `just sync` merges
  `origin/yellow` into the branch.
- Never push to `green` or `main`; the pre-push hook refuses. Never squash or
  rebase: the repository allows merge commits only, so yellow's first-parent
  history is one merge per pull request.
- `tools/promote.sh` is a dry run unless given `--apply`. It refuses a
  non-fast-forward or a failed required check (exit 1) and waits on a required
  check that is missing or still running (exit 3).
- A red green run: `just bisect GOOD BAD` runs the green gate over yellow's
  first-parent merges; revert the culprit merge on yellow. Never patch green.
- Branch protection: yellow requires a pull request (no approvals, no checks).
  Green and main require the green checks, admins included, with no pull
  request requirement, no force-push and no deletion. Dependabot targets yellow.

Here green's required checks are `ci-required`, `docs-required`, `capstone-required` and `CodeQL` (`ci.yml`, `docs.yml`, `capstone.yml`, `codeql.yml` on the promotion pull request); `tools/green_gate.sh` is their compile-and-lint core. ADR 0191 records the decision.

## Pull requests

A pull request into `yellow` should contain one coherent change and explain:

1. the user-visible outcome and contract affected;
2. the tests and exact commands run;
3. artifact, model, dataset, device, and source identities for measured claims;
4. compatibility, security, memory, and performance effects;
5. known limitations and follow-up work.

Generated files must be regenerated by their owning script. Do not hand-edit
compatibility tables, release claims, conformance vectors, or evidence receipts.
Never commit model weights, credentials, private vulnerability details, or
licenses you do not have authority to redistribute.

## Design and review

Public API, schema, backend-semantic, governance, and release-gate changes need
an ADR or an amendment to an accepted ADR. Implementations should follow a
reviewed work order. The maintainer-only planning archive is not a contributor
prerequisite; request a relevant record through the
[issue tracker](https://github.com/Quitetall/tritium/issues). Reviewers verify
findings against the source and evidence before requesting changes; automated
review output is not a verdict by itself.

By contributing, you agree that your contribution is licensed under
[Apache-2.0](LICENSE) and that you will follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

Official discussion surfaces and their activation rules are listed in
[COMMUNITY.md](COMMUNITY.md).
