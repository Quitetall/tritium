# Research, ADRs, and campaign plans

Since 2026-12-03 the research record lives in this repository, next to the code it
describes. Before that it was split: a private `Quitetall/tritium-research` repository
held every ADR and plan, and records were to be promoted here one at a time once their
decision shipped. In practice nothing was promoted, the two copies drifted, and some
records existed only as uncommitted files. One tracked copy fixes that.

## Documentation ownership

The README gives the shortest working path. The [book](book/src/SUMMARY.md)
teaches tasks. Keep command defaults in CLI help, language signatures in
Rustdoc and Python reference docs, and executable examples in the examples
tree. Include examples in the book and test them against installed candidates.
The compatibility generator owns the supported matrix. The changelog owns
migrations. Update affected guides in the same PR as behavior changes and
publish versioned guides with releases. Keep future syntax in plans until
it works. Preserve unique work in the former mirror during reconciliation.

## Where things are

| Path | Holds |
|---|---|
| [`docs/ROADMAP.md`](./ROADMAP.md) | the goal, the ordered next steps, current state and open plans |
| [`docs/adr/`](./adr/) | every architecture decision record, including proposed and refuted ones |
| [`docs/plans/`](./plans/) | campaign and work-order plans, with their preregistered gates |
| [`docs/EXECUTOR.md`](./EXECUTOR.md) | how an executor picks up and runs a plan |
| [`docs/OPTIMIZATION-LOG.md`](./OPTIMIZATION-LOG.md) | the running performance log |
| `docs/research-*.md` and the other notes here | background research |
| [`docs/sas/`](./sas/), [`docs/warrants/`](./warrants/) | the proposed architecture specification and its OpenWarrant records (`openwarrant.toml` at the root) |
| [`docs/BENCHMARKS.md`](./BENCHMARKS.md) | the reproducible benchmark ledger |

## How to read the record

Most research does not survive measurement, and the record keeps what failed: a ternary
teacher that turned out redundant, per-group curvature allocation that measured worse
than uniform, a flash drafter deleted after a -2.7% end-to-end result. An ADR or plan
being present here does not mean its decision shipped or its claim holds. Read its
status line, and treat `PROPOSED` and `IN PROGRESS` as exactly that.

Preregistration is load-bearing. Quality campaigns freeze their acceptance thresholds
before any scored run, and a plan is kept with the gate it committed to, pass or fail.
If a record contains a claim later retracted, append a dated amendment rather than
editing it.

## What stays out

Paper drafts and raw benchmark-receipt archives are not tracked here. Research
documents were also tracked in this repository until 2026-07-30 and removed in
`5b0fd3cc`; that history remains readable.
