# Qwen4 SALT selective third plane and scale regularization

Reuse the [first frontier](salt-frontier-2026-12-22.md) model, CPU
reference, expert panel, inputs and evaluation metrics. Repeat the command
with `--study anchored` and a new report path. Recheck the original P2
and geometric P3 controls before comparing outcomes. Reusing these
held-out sequences after inspecting the first run makes this exploratory.

At the original P2 byte budget solve a regularized least-squares update
to the stored scales. Add a quadratic penalty centered on the original
scales, with coefficient equal to the mean diagonal of the row's normal
matrix times 32, 128, 512 or 2048, divided by its calibration sample count.
Keep the nonnegative FP16-rounded proposal only if calibration error falls
and weight-error energy grows by at most 1% on the row. This restriction
is local to the probe.

For 1, 2, 4, 6 or 7 eighths of the tiles replace stored GPTQ P2 by geometric
P3. This is a complete tile replacement, including both initial planes.
Charge one extra selector bit per tile. Compare three strategies.

- Sort isolated improvements in squared weight error.
- Sort isolated improvements in calibration output error.
- Consider all 256 assignments of eight tiles per row. For each possible
  number of upgrades keep the best full-row assignment. Solve the exact
  allocation across rows with dynamic programming. Test the result against
  exhaustive evaluation on a small matrix.

The whole-row method includes cross terms between tiles. It minimizes
the sampled calibration objective. Assess its generalization separately,
including all per-expert losses and the sparse counterexample. These
measurements do not alter checkpoint formats, schedules or dispatch.
