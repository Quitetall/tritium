# ADR 0191 — One yellow/green/main branch model, shared with LamQuant and Ranger

Status: **ACCEPTED** (2026-12-12)

- **Deciders:** Brian Lam
- **Relates:** `AGENTS.md` and `CONTRIBUTING.md` (Branches), `justfile`,
  `tools/promote.sh`, `tools/fast_gate.sh`, `tools/green_gate.sh`,
  `.githooks/pre-push`, `.github/workflows/{ci,docs,capstone,codeql,wheels}.yml`,
  `.github/dependabot.yml`.

## Context

Until now Tritium had one protected branch, `main`. Every pull request squash-merged
into it after the full CI set (`ci-required`, `docs-required`, `capstone-required`,
CodeQL) ran on that pull request, and the pre-push hook ran workspace clippy and the
GPU-feature clippy legs on every push. Each change paid for the whole matrix, and the
squashed commit that landed was not the commit CI had tested.

LamQuant already ran a three-branch model (yellow takes work after a local gate, green
takes a tested SHA by fast-forward, main takes green's SHA with the owner's approval),
and Ranger ran a variant of it with merge-commit promotions. On 2026-12-12 the owner
adopted LamQuant's model for all three repositories: the same `just` recipe names, a
byte-identical `tools/promote.sh` and pre-push hook, and the same GitHub settings shape.
Only the contents of the two gates and the green CI jobs are repository-specific.

## Decision

| Branch | Gets work by | Requirement | Moves by |
| --- | --- | --- | --- |
| `yellow` | a pull request from `agent/<task>`, merge commit | the local diff-sized gate (`tools/fast_gate.sh`, run by `.githooks/pre-push`); no required remote CI | the pull request's merge |
| `green` | a pinned pull request `promote/<sha>` into green, opened by `just promote yellow green --apply` | `ci-required`, `docs-required`, `capstone-required` and `CodeQL` on that exact SHA | `tools/promote.sh` fast-forwards the ref (`PATCH git/refs`, `force=false`) |
| `main` | the owner's approval | nothing more: the SHA already passed on green | `just promote green main --apply`, fast-forward only |

`tools/promote.sh` judges CI by the target branch's required status checks (classic
protection and rulesets), each of which must be a successful check run or commit status
on the exact SHA; skipped does not count as run. It refuses a non-fast-forward or a red
required check (exit 1), waits on a missing or running one (exit 3), and is a dry run
unless given `--apply`.

The six recommendations adopted with it:

1. **green -> main is a fast-forward of the exact tested SHA**, never a merge or squash.
2. **Merge commits into yellow; squash disabled.** Yellow's first-parent history is one
   merge per pull request.
3. **A fast local gate, slow checks in the green gate.** `tools/fast_gate.sh` runs
   `cargo fmt --all --check`, the public API projection check, clippy on the crates the
   diff touches and the changed Python tests, on the pushed commit's tree. Workspace
   clippy and the GPU-feature clippy legs moved to `tools/green_gate.sh` and green's CI.
4. **Bisect a red green run:** `just bisect GOOD BAD` runs
   `git bisect start --first-parent BAD GOOD && git bisect run bash tools/green_gate.sh`;
   the culprit merge is reverted on yellow. Green is never patched.
5. **Branch protection:** yellow requires a pull request (no approvals, no required
   checks). Green and main require the green check names, enforce admins, have no
   pull-request requirement (the API fast-forward must be allowed), and forbid
   force-push and deletion. Dependabot targets yellow on every ecosystem. CodeQL runs on
   pull requests into green and on push to main.
6. **Repository settings:** merge commits only (squash and rebase off), delete branch on
   merge. The default branch stays `main`.

## Consequences

- CI's pull-request workflows (`ci.yml`, `docs.yml`, `capstone.yml`, `codeql.yml`,
  `wheels.yml`) trigger on pull requests into green, not on pull requests into main or
  on pushes to main (CodeQL keeps its push to main for the default branch's
  code-scanning baseline). The free Metal lane runs on the promotion pull request
  instead of on main pushes. The self-hosted GPU lanes stay dispatch-only.
- The `protected main` ruleset (squash only, one approving review, CodeQL code-scanning
  merge gate, admin bypass) is replaced by classic branch protection on yellow, green and
  main. Its definition is kept, disabled, so it can be restored.
- A change reaches main later than before: after a promotion's CI on green and the
  owner's approval. In exchange each change runs the matrix once per promotion, not once
  per pull request, and the SHA on main is byte-for-byte the SHA CI tested.
- Rollback: re-enable the ruleset, restore the workflows' `push: [main]` and
  `pull_request` triggers and the old pre-push hook from git history; yellow and green
  can then be deleted.
