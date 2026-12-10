# ADR 0189 — `tritium-lab`: one home for research code and its results

> **Renumbered 2026-12-09.** Formerly `0108-tritium-lab.md`.
> ADR 0108 stays with the record committed first under that number,
> [`0108-bounded-native-artifact-access.md`](./0108-bounded-native-artifact-access.md).
> See the [renumbering table](./README.md#renumbered-records). Apart from renumbered
> ADR references, the text below is unchanged.

Status: **PROPOSED** (2026-10-16), draft for owner review. Not yet filed in the research mirror.

- **Deciders:** Brian Lam
- **Relates:** 0037 (one training system), 0044 (one schema, one core, thin surfaces), and
  `docs/RESEARCH.md` (the public/private research split).

> **Claim boundary.** This ADR changes where code and results live and how they are run. It
> changes no public API, wire format, numeric behaviour, release gate, or crates.io set. Every
> study keeps its recorded numbers; moving a study must reproduce its anchor (below) before the
> old copy is deleted.

## Context

Research code has no home of its own. It lives wherever the first experiment happened to
need it:

| Kind | Where it lives today | Problem |
|---|---|---|
| SALT / quantization studies | ~40 `#[ignore]` integration tests in `crates/tritium-nn/tests/` (`salt_*_ppl`, `salt_alloc_*`, `salt_gptq*`, `salt_distill_*`, …), interleaved with contract tests, goldens and benches | A reader of `tritium-nn` cannot tell contract tests from studies. Results live only in module docs. Studies run as `cargo test -- --ignored`, so test filters, test threads and `--nocapture` are part of every experiment's command line. |
| First-principles program (H1–H8, Golay, trellis, Kronecker) | more ignored tests on branch `research/first-principles` (`coded_planes.rs`, `quadratic_validity.rs`, `gauge_search.rs`, `metric_validity.rs`, `kronecker_gptq.rs`, `qwen35_*`), a shared `tests/common/golay.rs`, and one `#[doc(hidden)]` hook in `tritium-nn::salt_fit` | Unmerged; it depends on `tests/common`, which contract tests also use. |
| Training studies (EAT-O, carry, capacity, estimator, fused Dust+carry) | examples in `crates/tritium-train/examples/` (`ternary_lab`, `ternary_carry`, `ternary_capacity`, `ternary_estimator`) sharing modules by `#[path]`; results under `docs/experiments/eat-o/`; five `docs/eat-o-*.md` notes at the top of `docs/`; the landscape note `docs/ternary-training-landscape.md` | Examples are the wrong unit for campaigns. Shared code travels by `#[path]`. Results are split from the code that produced them. Branch `research/eat-residual-carry` is unmerged. |
| Plans and ADRs | private mirror `Quitetall/tritium-research` (`docs/RESEARCH.md`) | Works. Out of scope. |

Two recurring defects trace to this layout:
- **Vacuous identity tests.** A shared test model went unnoticed with every ReLU dead, so earlier
  identity tests passed vacuously (`rules-20261016`).
- **Silently failed runs.** A campaign script edit failed silently because the harness was a
  one-off shell loop.

Both are consequences of research code living as ad-hoc tests and examples without a shared
harness.

## Decision

Create **`crates/tritium-lab`**: an unpublished workspace crate that holds every research study,
its shared harness, and its results.

1. **Crate status.**
   - `publish = false`.
   - Excluded from the crates.io set, the semver gate and the release version mirrors.
   - Compiled and unit-tested in CI.
   - No production crate may depend on it; the dependency arrow points only into the production
     crates.
2. **One study = one binary + one folder.**
   - Study code: `crates/tritium-lab/src/bin/<study>.rs`.
   - Study results: `crates/tritium-lab/studies/<study>/`, holding `README.md` (question,
     protocol, results, reading, bounds — the format of today's `results.md`), `run.py` or a
     campaign config, and `runs/` (per-run JSON plus `protocol.json` with the binary hash).
   - Run with `cargo run -p tritium-lab --release --bin <study> -- …`.
   - Studies are never `#[ignore]` tests.
3. **Shared harness** in `tritium-lab::harness`, replacing `tritium-nn/tests/common` for studies,
   `#[path]` sharing in `tritium-train/examples`, and ad-hoc shell loops:
   - corpus and model loading (WikiText-2, MNIST, SmolLM2, the Qwen3.5 shadow config);
   - evaluation (perplexity, antithetic curvature, accuracy);
   - seeded sampling;
   - paired-seed statistics (t intervals, noise-floor flags);
   - the run-record and protocol schema;
   - a campaign runner: tune → select (warns at grid edges) → evaluate, resumable, with the binary
     hash recorded.
4. **Identity discipline is a harness feature, not a convention.**
   - Every study exposes its knobs with an identity value that reproduces its predecessor.
   - Its unit tests assert the identity *and* assert the test inputs are non-vacuous (nonzero
     gradients and transitions).
   - Each study's README names one reproduction anchor (e.g. carry-sgd seed 1 = 0.9200 /
     19,821.73; the H8 ladder T=3 point).
5. **Research hooks in production crates** stay `#[doc(hidden)]` and name their lab consumer in a
   comment (e.g. `salt_fit::fit_tensor_kronecker` → `tritium-lab` `coded_planes`). A hook that a
   shipped feature adopts becomes public API through the normal ADR path.
6. **Classification of `tritium-nn/tests`.**
   - **Contract tests, goldens and conformance tests stay:** `acceptance`, `attention_golden`,
     `rope_golden`, `*_contract`, `qwen35_*` model tests, `tape_*`, `layers`, `kv_cache`,
     `training_*`, `tokenizer_conformance`, `salt_linear`, `salt_v2_model`.
   - **Benches stay where they are** for now (`*_bench`, `bench_cpu_hotpaths`,
     `batched_throughput`); moving benches is a separate decision.
   - **Every study moves:** files whose tests are all `#[ignore]` and whose module doc records a
     measured result.
   - **Mixed files** are split; the contract half stays.
   - The exact file list is P0's first deliverable, reviewed before anything moves.
7. **Docs.** `docs/experiments/eat-o/*`, `docs/eat-o-*.md` and
   `docs/ternary-training-landscape.md` move into their studies. A one-line pointer stays at each
   old top-level `docs/` path for one release cycle. Plans and ADRs stay private per
   `docs/RESEARCH.md`. Study results become public in this repository, as `docs/experiments`
   already is.

## Migration (each phase is one PR, additive first, deletion last)

| Phase | Work | Gate |
|---|---|---|
| P0 | Accept this ADR. Write the per-file classification of `tritium-nn/tests` and `tritium-train/examples`. | Owner review of the list. |
| P1 | Create the crate and the harness (corpus/eval/stats/run-record/campaign runner), with the harness's own tests. | `cargo test -p tritium-lab`; workspace `cargo check`; no production crate depends on the lab. |
| P2 | Move the training studies from `research/eat-residual-carry`: lab model, carry, capacity, estimator, fused noise; their `docs/experiments/eat-o/*` results and the landscape note. Merge the branch through this PR. | Every moved study reproduces its anchor bit-exactly (carry-sgd seed 1; estimator test cosines; fused default). |
| P3 | Move the first-principles studies from `research/first-principles` (H1–H8, Golay/LDLQ/Kronecker/trellis, Qwen transfer). Keep `fit_tensor_kronecker` as a doc-hidden hook. | Anchors: H8 ladder T=3 point; Kronecker G = I equals LDLQ (existing unit test). |
| P4 | Move the SALT studies from `tritium-nn/tests` on main per the P0 list; split mixed files. | Each moved study's unit tests pass; one ppl anchor per family reproduces (allocation, GPTQ, distill). Contract-test count in `tritium-nn` unchanged. |
| P5 | Delete the old copies and the `#[path]` sharing; leave doc pointers; update `docs/RESEARCH.md` and `AGENTS.md` with the lab rule ("studies live in `tritium-lab`; never as ignored tests"). | Workspace gates green; no `#[ignore]` study remains outside the lab. |

**Ownership constraint.** The EAT-O controller (`ternary_lab/engine.rs`, `model.rs`) has
uncommitted changes from another session in the shared checkout. P2 moves those files only after
that session commits, and through a PR that session reviews.

## Consequences

- **Locality:** a study's code, harness, protocol and results sit in one folder; changing a study
  touches one place.
- **Leverage:** the campaign runner, statistics and identity checks are written once. Today each
  campaign re-implements them in shell or Python.
- `tritium-nn`'s test directory becomes a contract surface a reader can trust.
- **Cost:** one more workspace member to compile in CI; the P4 move touches about 40 files.
- **Risk:** a moved study that silently changes numbers. Mitigated by the anchor gate at each phase.

## Rollback

Every phase is a revertible PR. Until P5 deletes the old copies, reverting a phase restores the
previous state exactly. The lab crate is additive and unpublished, so removing it affects no
released artifact.

## Alternatives considered

- **Keep studies as ignored tests, but in a `research/` subfolder per crate.** Smallest change,
  but it keeps tests as the unit of a campaign and keeps the harness duplicated per crate.
- **A separate repository.** Isolates research, but studies call production internals through
  doc-hidden hooks and must move in lockstep with them; a second repository breaks that locality.
- **Studies in the private mirror.** Conflicts with the existing public `docs/experiments`
  practice and hides code that public results cite.
