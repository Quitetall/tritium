# Bounded native P/V proposal workspace without a new recipe

Status: **PROPOSED implementation candidate**, 2026-10-23. Amends only the
logical workspace calculation in ADR0129; retains ADR0135–0138 behavior.

Use the existing AdamW element update with an internal mapped-gradient seam,
applying the frozen f64 window weight and f32 narrowing without a full weighted
gradient buffer. Decode present post-P weights directly into the proposal buffer;
after the shared update, decode one row again to compute the same per-code-unit
movement. Keep only K=ceil(fraction*U) ranked units in a fallibly preallocated
bounded heap, with the existing descending squared-movement and ascending logical
index order. Sort the retained heap in place before the unchanged projector.
Every present coordinate still receives its declared code-moment/decay update,
including zero adjoints; empty/pruned owners remain empty. No pruning, approximate selection or numerical recipe change
is authorized. Reject weighted-gradient overflow before applying the optimizer.

With ADR0129's T,I,S,A,U,C notation and R=sizeof(rank entry), the conservative
per-owner numerical workspace becomes 2T+I+20S+12A+RK+4C, summed across owners.
Persistent state, checkpoint sizes, parent/plan identities, journal bytes and
child formats remain unchanged. Older generous caps still work; previously
refused tighter caps may now admit only because fewer payloads are allocated.
Consumer/journal budgets derive from this same ledger. Metadata, allocator slack,
caller gradients, external graphs and separately admitted packed versions remain
excluded. This is a logical allocation bound, not RSS/VRAM or physical evidence.

Freeze a pre-change full-sort golden over complete checkpoints and statistics
across admitted laws, codecs, bases, pruned/mixed/uniform allocations, fractions,
trust caps, weighted windows and decay. Test old-cap/new-cap admission, cumulative
allocation requests on a million-coordinate fixture, exact replay/resume and
staging rollback. Keep scale-only and ordinary AdamW tests. Reject alternatives
of duplicating AdamW math, accumulating f64 norms in a different order, retaining
all U rankings for small K, or changing top-K tie semantics. Rollback restores the
old conservative implementation/ledger without rewriting evidence. Production
paged optimizer state, bounded gradient/graph residency, GPU execution, model
quality, custody and all independent release gates remain open.
