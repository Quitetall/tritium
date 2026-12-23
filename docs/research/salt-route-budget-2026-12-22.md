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

## Results

At commit `8e9b7fb182e08735a0aaf0dd85b709f01a25f7a0` the command above
ran in 284.06 seconds on an i9-14900K, four PyTorch 2.11 threads, peak
RSS 4,855,492 KiB. The host was shared. The reference fallback handled
the causal convolution and gated delta rule. The [22 assignments and all
expert records](../experiments/salt/route-budget-20261222/trials.jsonl)
include the actual file, input, activation and route digests. The separate
routeAudit1 accounting check reproduced scores, byte totals, calibration
constraints and the earlier routes, weights and P2 and P3 errors. See the
[full summary](../experiments/salt/route-budget-20261222/summary.csv).

P2's squared error divided by BF16-source output energy was 0.003869.
P3 reduced it to 0.001660. Recovery is the fraction of that gap closed
on the 16 check sequences. P2 takes 3.500 bits per routed expert weight
in B3 with FP16 scales. Serial and reuse8 extra bytes are relative to
11.010 and 7.950 MB per check token respectively. Static selects with
no traffic cap. The whole and matrix columns compare the two option
sets at identical calibration budgets. The last three columns describe
the matrix assignment.

| Budget | Policy | Whole recovery | Matrix recovery | B3 bits/weight | Extra serial | Extra reuse8 |
|---|---|---:|---:|---:|---:|---:|
| 32 | Static | 54.41% | 54.34% | 3.719 | 12.79% | 12.32% |
| 32 | Serial | 30.26% | 37.71% | 3.639 | 6.65% | 6.79% |
| 32 | Reuse8 | 30.29% | 38.52% | 3.632 | 6.74% | 6.64% |
| 64 | Static | 76.58% | 76.74% | 3.938 | 23.01% | 22.78% |
| 64 | Serial | 53.43% | 58.59% | 3.812 | 13.31% | 13.63% |
| 64 | Reuse8 | 53.07% | 57.59% | 3.794 | 12.76% | 12.83% |
| 128 | Static | 92.73% | 92.70% | 4.375 | 37.51% | 36.90% |
| 128 | Serial | 83.31% | 83.17% | 4.115 | 26.05% | 26.24% |
| 128 | Reuse8 | 82.29% | 83.29% | 4.102 | 26.25% | 26.13% |

Under the tightest serial cap, 47 down-only, one gate/up-only and four
joint upgrades beat 24 joint upgrades on 15 of 16 sequences. The gain
was 7.45 percentage points with 0.054 percentage points more routed
traffic. The gap shrank to 5.16 points at the middle budget. At the
largest serial budget it reversed by 0.13 points. Static storage control
alone gave almost identical recovery for the two option sets. Across
the 18 assignments, the additive calibration upper bound exceeded
the feasible score by at most 1.79% of that score.

**The nominal traffic caps did not transfer.** All twelve constrained
assignments met their calibration limits. Every one exceeded its chosen
limit on the check rows, even after accounting for reuse. The limit
concerns aggregate logical payload under a fixed route distribution.
It cannot guarantee a latency or memory-bandwidth ceiling. Keep these
methods experimental. The next test should reserve part of the fitted
budget and measure the overrun on fresh sequences.

## Follow-up protocol for traffic reserves

Run the same command with `--reserve` at a fresh output path. Retain
the calibration panel, the calibration-only matrix choices, both serial
and reuse8 accounting and all three storage budgets. Re-optimize at
100%, 90% and 80% of the original **additional** payload allowance.
Leave base precision and values fixed. The unreserved assignments must
match the prior panel before comparing results.

Use rows 2, 11, 20 and so on as the first separate check panel, then
3, 12, 21 and so on as the second. Freeze these checks before the run.
Retain 256 tokens per sequence. Compare the full output errors, number
of aggregate overruns of the original limits across the twelve panel
and policy pairs per reserve, and per-sequence overruns using actual
per-sequence routing. Report the cost in recovery and any reversals.
Keep the two panels separate. A reduction in mean traffic cannot
establish a per-request guarantee.

### Reserve results

The [new trial log](../experiments/salt/route-reserve-20261222/reserve.jsonl)
at `fe12a2387dde275c80b7f81b12eda566bbe14422` includes the frequency
of every expert in each sequence. All six zero-reserve assignments and
their calibration results reproduced exactly. reserveAudit1 independently
recomputed the frequency sums, caps, bytes, errors and
[panel summary](../experiments/salt/route-reserve-20261222/summary.csv).
The preceding command with `--reserve` took 781.48 seconds on the shared
CPU and reached 3,889,016 KiB RSS. CPU pressure was high during the run.

| Additional payload reserved | Panel overruns | Sequence overruns | Recovery at 32 | Recovery at 64 | Recovery at 128 |
|---|---:|---:|---:|---:|---:|
| 0% | 12/12 | 124/192 | 39.27% | 61.57% | 85.53% |
| 10% | 0/12 | 72/192 | 36.07% | 58.31% | 81.38% |
| 20% | 0/12 | 17/192 | 32.69% | 54.20% | 77.21% |

Recovery averages the two check panels and both accounting modes at each
budget. Each of the 32 distinct sequences is counted six times, once for
each budget and mode. These are repeated observations, not independent
replications. The smallest tested reserve that met all aggregate caps
was 10%. Its worst individual sequence used 126.95% of its **extra**
allowance. Even 20% left one sequence at 109.64%. Increasing the reserve
decreased recovery in every panel, mode and budget. A static assignment
can control the aggregate here. For a hard cap on each request the
selection must account for the request's own routes or use a tighter
worst-case bound. Silently dropping planes from a fitted model at
inference would change its output.

## Follow-up

[Fixed budgets for every expert](../experiments/salt/expert-cap-20261223/README.md)
bound the extra trit and scale payload under arbitrary routing. The follow-up
measures the quality cost on two new panels and compares the serialized
D2 and B3 sizes using the canonical Rust writer and strict reader.
