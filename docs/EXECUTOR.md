# Executing a Tritium work order

Start with the [roadmap](ROADMAP.md), then read the linked work order and its
latest ADR amendments. Use the phase exit checks and evidence requirements in
the plan. Preserve active work and keep concurrent changes in separate worktrees.

Follow [ADR 0191](adr/0191-yellow-green-main-branch-model.md) and the repository
instructions for branches and gates. Submit focused changes against yellow.
Run numerical and hardware checks at their specified checkpoints. Report
the exact commands, identities, skipped coverage and remaining blockers.
Keep independent review, release activation and compute authorization separate
from implementation. Never change a frozen threshold after seeing results.
