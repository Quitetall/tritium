# Budgeting SALT planes under nonuniform expert traffic

## Protocol

The earlier [256-expert study](salt-moe-output-2026-12-22.md) selected
experts using calibration gain, but doubling the storage allowance did
not double the number of bytes read. An expert can be popular, expensive,
sensitive or all three. Ask whether limiting traffic and allowing separate
upgrades for down and gate/up makes better use of the third plane.

Repeat the layer zero BF16 input capture, fixed routes, shared Q8 branch
and anchored P2 residual fit from that study. Compute the output after
the nonlinear expert for each of the four possible upgrades. Score the
joint change directly, since upgrading both matrices need not give the
sum of two independent gains. On calibration rows 0, 9, 18 and so on,
sum the reduction in squared individual expert errors after multiplication
by their route weights. Evaluation uses the full mixture, which includes
cross terms missing from this additive selection objective.

Freeze the following choices before the first full run. Use 16 development
sequences at indices 1, 10, 19 and so on, within the calibration file, with
256 tokens per sequence. Verify distinct rows, selection hashes and the
previous calibration routes. These sequences are held out of this
residual fit and assignment. They can have influenced the original P2
checkpoint. They do not constitute an independent model quality test.

Each expert offers P2, down only, gate/up only or P3. Charge 0, 1, 2 or
3 units of 512 by 2048 weights. Count D2 and B3 trits with FP16 scales,
including one int32 slot map for each distinct nonuniform assignment.
The optimization budget applies to plane payload. Charge the actual
maps separately to storage. For each of 32, 64 and 128 whole-expert
equivalents, compare two option sets (whole or matrix) and three policies.

- The static policy limits extra stored payload only.
- The serial policy also limits extra routed payload at calibration
  frequencies. Charge every appearance of each expert.
- The reuse policy limits extra payload under ideal reuse across eight
  consecutive tokens. Charge each distinct expert once per window.

Set each traffic cap to the same fraction of one extra plane over all
experts as the storage cap. With 32 equivalents that is one eighth of
a plane, or 6.25% on top of P2. The caps apply on calibration. Report any
overrun on the separate check rows. Traffic excludes headers, prefetch
waste, memory hierarchy effects and all other layers.

At each nonnegative traffic price, solve the storage problem exactly
by dynamic programming. Test zero first, then bisect the price 32 times
when the zero-price solution exceeds the traffic budget. Keep the best
feasible assignment and the minimum Lagrangian upper bound on the
additive gain. The gap describes selection uncertainty, independent of
the calibration-to-check change in output errors. Compare P2, down-only,
gate/up-only and all P3 controls. Keep per-sequence loss, assignment,
counts, file and routing identities. No reader, device dispatch or
checkpoint change is implied.

Use MODEL, QUANT and DATA from the preceding study, and a new REPORT
path. The diagnostic runs in a CPU build slot.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python3 -B scripts/salt_route_budget.py --model "$MODEL" --ternary "$QUANT" \
  --data "$DATA" --output "$REPORT"
```
