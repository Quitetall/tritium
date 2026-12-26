# Sparse updates preserve the dense integer trajectory

Research measurements from commit `a9314bfa7bd7adf14c5f033a64827403be861000`
using the [fixed commands and split](protocol.md), [recorded build](environment.json),
[all 78 trials](trials.csv) and [334 evaluations](curve.csv). No test-set or
release claim. Seed 101 denotes tuning, seeds 1 through 5 are paired runs.

| Rule | Shift | Accuracy %, mean ± SD | Mean loss | Changes | Saturations | CPU examples/s |
|---|---:|---:|---:|---:|---:|---:|
| STE carry | 4 | 92.050 ± 0.136 | 19,813 | 2,081,793 | 0 | 6,748 |
| Raw edge, half retention | 4 | 92.020 ± 0.192 | 19,985 | 534,539 | 0 | 1,641 |
| Same update, streamed | 4 | 92.020 ± 0.192 | 19,985 | 534,539 | 0 | 11,164 |
| Packed with trits | 5 | 91.220 ± 0.307 | 20,626 | 324,824 | 5,903,129 | 1,589 |
| Linear i16, 2^9 | 4 | 92.025 ± 0.248 | 19,972 | 533,356 | 1,633,189 | 9,153 |
| Linear i16, 2^11 | 4 | 91.775 ± 0.218 | 20,034 | 543,220 | 4,345,296 | 8,550 |
| Tapered i16, 2^11 | 4 | 91.995 ± 0.134 | 19,916 | 512,689 | 0 | 6,557 |
| Tapered i16, 2^15 | 5 | 91.710 ± 0.203 | 20,119 | 260,886 | 0 | 5,666 |
| Mandatory zero | 5 | 91.660 ± 0.185 | 20,149 | 264,172 | 0 | 9,797 |
| Adaptive shift | 4 | 91.845 ± 0.200 | 20,105 | 466,235 | 0 | 10,983 |

All rows below the STE control use the adjacent, pre-division integer
objective. Streaming and dense evaluation matched all 25 paired evaluation
hashes, losses and correct counts, plus final changes, jumps, reversals,
signal counts, underflows and saturation. The unit test also compares every
i32 value after each of 400 steps. Credit scratch went from 813,056 bytes
to zero with 3,136 bytes of pixel index and value scratch. The same
101,632 execution trits and 101,632 bytes of diagnostic directions remain.
Timing ratios for streamed vs dense training ranged from 5.60× to 8.01×.
These are shared-host measurements with four workers. Sparse MNIST inputs
are unusually favorable. No timing claim transfers to dense networks or GPU.

At 203,264 bytes instead of 406,528, the linear 2^9 bank still saturates.
Its paired accuracy difference against streamed i32 was +0.005 ± 0.242
percentage points (95% half width). Tapered 2^11 avoided saturation but
5,669,909 nonzero attempted changes per run were rounded back to their
old code, in addition to 376,287 step underflows. Its paired difference
was −0.025 ± 0.174 points. Retain both as research candidates. Neither
establishes superiority. The linear and tapered arms store an i16 latent,
whereas the packed control stores a trit and its residual together.

Stopping at zero removed all direct sign jumps and lowered accuracy.
The feedback controller adjusted its shift 2,214 times on average and
also lost accuracy. Reject both policies for adoption on this evidence.

The local archive at `/mnt/4tb/artifacts/Tritium/keep/oxide-complete-1222`
contains `rangeStudy.sh`, `range1/`, `rangeAudit.sh` and `check_range.py`.
The separate verifier recomputed grid selections and paired intervals
and checked all original controls against the first campaign. Both
examples passed 38 tests and scoped Clippy. No public API changed.
