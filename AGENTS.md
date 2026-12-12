# Working in Tritium

`CLAUDE.md` is a link to this file.

Tritium is governed by receipts, frozen contracts, and explicit release gates.
These rules apply to contributors and coding agents.

## Non-negotiable rules

1. **Do not self-approve empirical claims.** The performer may build and report
   evidence, but independent review or a separately executed verifier must clear
   release, quality, physical-byte, performance, and security obligations.
2. **Unknown is neither failure nor pass.** Missing hardware, credentials,
   models, or hosted evidence stays `UNKNOWN`/blocked; never downgrade it to a
   green result.
3. **Do not edit generated projections.** Change source atoms or the owning
   generator, regenerate, then run the drift checker. Release manifests and
   receipts are immutable evidence, not hand-written status files.
4. **Do not weaken a frozen gate to make it pass.** Change the contract through
   an ADR or accepted amendment, with migration and rollback recorded.
5. **Claims are bounded by evidence.** Compile-only, emulated, synthetic, and
   CPU results cannot be reported as GPU, model-quality, performance, or SOTA
   results. Record model, data, artifact, source revision, machine, device, and
   run identity for measured claims.
6. **Public contract changes need an ADR.** This includes APIs, schemas, wire
   formats, backend semantics, release gates, governance, and compatibility.
   Preserve unrelated work and never commit secrets, private model weights, or
   unauthorized redistributable payloads.

## Required loop

```text
read the applicable ADR/plan
run the narrow test while iterating
run the relevant local gate on the commit tree
run independent review before calling work complete
report exact commands, evidence identities, skips, and blockers
```

The canonical local entrypoint is `scripts/verify-gates.sh`. Hooks inspect the
staged tree or pushed commit; `--no-verify` is an explicit local bypass only,
never a CI or branch-protection bypass. CI remains authoritative.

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

## Release discipline

Release status must remain fail-closed. A passing unit test or package build is
not a qualification receipt. Public activation also requires explicit human
authorization after all independent gates are green.
