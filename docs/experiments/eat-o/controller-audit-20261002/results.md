# Controller normalization and timing audit

2026-10-02. Read-only analysis of all 20 frozen factorial checkpoints. No new training or optimizer-policy change.

| Variant | Layer | Mature legal directions | Positive fast and slow | Block-noise vetoes | Veto fraction among positive dual evidence |
|---|---|---:|---:|---:|---:|
| sparse_int | input | 649,197 | 26,141 | 25,049 | 95.82% |
| sparse_int | output | 7,911 | 1,046 | 1,029 | 98.37% |
| sparse_frac | input | 650,293 | 46,279 | 45,242 | 97.76% |
| sparse_frac | output | 7,922 | 870 | 843 | 96.90% |
| dense_int | input | 644,215 | 23,434 | 22,360 | 95.42% |
| dense_int | output | 7,888 | 891 | 883 | 99.10% |
| dense_frac | input | 647,092 | 31,513 | 30,777 | 97.66% |
| dense_frac | output | 8,124 | 543 | 516 | 95.03% |

These are **final-snapshot predicates**, not historical rejection rates. Block noise may have changed after the candidate was last visited. Most mature directions do not have positive evidence on both timescales. Positive stored evidence does not establish that an accepted move would help current or held-out loss.

## Confirmed mechanisms

- The noise estimate is one EMA per 128 weights, updated for every legal direction. It mixes coordinates, signal scales, and model drift; it is not a per-weight variance estimate. The two directions at a zero weight also see slightly different noise states because they are processed sequentially.
- Fast and slow evidence have half-lives of 5.191 and 44.014 coordinate observations (before resets/illegal directions). At 4096/101632 coverage these are nominally 128.80 and 1092.10 examples; with full coverage they are 5.191 and 44.014 examples. The shared noise half-life is 44.014 direction updates, about 0.17–0.34 of a full 128-weight block visit, not 44 examples.
- To preserve sparse reference EMA decay per example under dense coverage, denominators would be approximately 186.32 and 1576.06 instead of 8 and 64. This only matches nominal EMA decay; cooldown, minimum observations, reset behavior, illegal directions, and sequential order remain separate.
- Every accepted transition clears all evidence for its coordinate. That is confirmed behavior, but this audit cannot determine whether retaining evidence would help; retaining it can also carry stale credit across changed weights.

## Next controlled test

Keep sparse coverage and whole-unit credit as reference. Instrument actual decision-time gate outcomes by layer, including observation/cooldown, fast/slow agreement, noise, and reversal penalty, plus sampled exact local benefit for accepted and rejected proposals. This establishes whether the snapshot pattern persists during training and whether blocked proposals are useful.
Then compare the existing shared residual threshold against a separately calibrated normalization policy. Keep the signal, coverage, reset, time constants, and tuning budget fixed. Do not simply remove hysteresis: earlier no-hysteresis runs were poor, and that changes multiple protections together. A Bop-inspired normalized single-EMA controller is a separate subsequent comparison, not an isolated normalization ablation.
For timing, use a separate experiment with dense coverage and matched nominal memory in example units; do not mix it into the normalization test. No such training ablation has been executed by this audit.

## Reproduction and verification

`python3 scripts/audit-eat-o-controller.py docs/experiments/eat-o/factorial-20261002 NEW_OUTPUT.json`

Every input checkpoint hash was checked against its earlier evaluation receipt. Packed values were reconstructed and re-encoded exactly. A separately executed byte-slice decoder and direct eligibility conjunction reproduced all 20 eligible counts. Python syntax checks passed. This verifies the audit arithmetic, not a quality improvement.

[Raw per-seed audit](audit.json) · [Protocol](protocol.json) · [Command](command.json) · [Verification](verification.json)

Source: `crates/tritium-train/examples/ternary_lab/engine.rs`, `eligible` and `step`; frozen source and checksums are in the parent factorial campaign.
