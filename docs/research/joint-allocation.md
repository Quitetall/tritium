# Papers I and II · Does joint output error improve SALT?

## Paper II · Method and figure

Continue the [second-item study](qwen-allocation.md) with the third
archived zero-shot item for each of 57 MMLU subjects. Use the same 12
disjoint calibration prompts without labels. The evaluation items come
from a previously used benchmark. This is one panel of paired observations,
not an untouched test set. Keep the first two studies separate.

For a real non-padding P2 hidden row, freeze its eight routes and weights.
Let r be the sum of route-weighted differences between original BF16
expert outputs and current approximations. Let d be one expert's weighted
P3 output minus its weighted P2 output, zero outside its routes. Upgrade
the expert maximizing the reduction in squared error, 2⟨r,d⟩ − ‖d‖².
Subtract d from r, recompute marginal gains and repeat until the budget
is spent. Ties favor smaller IDs. This greedy rule includes interactions
among routed experts. It optimizes the local mixture output at fixed
inputs and routes. It does not directly minimize final logit KL. Evaluate
the resulting plans through the rest of the model with normal routing.

Replace both routed projections with existing three-plane fits for two
of 256 experts at layer 11 and 62 of 256 at layer 23. Extra tensor cost
including slot maps is 53,479,424 bytes. Compare against the existing
weight-error plan (adaptive), the independent output score weighted by
squared routing probability (weighted), and five uniform draws without
replacement at the same layer counts. Random seed for draw j at layer i
is 20261229 + 100j + i, with j from 0 through 4.

| Layer | Initial summed error | After greedy selection | IDs shared with weighted | IDs shared with adaptive |
|---|---:|---:|---:|---:|
| 11 | 130.274 | 77.464 | 2/2 | 0/2 |
| 23 | 2407.963 | 621.895 | 62/62 | 16/62 |

Plot each layer separately against number selected. The joint and
weighted rules picked **identical sets**. Treat them as one effective
allocation. The fall in calibration error does not measure a gain over
weighted selection. A useful next comparison would vary the budget
or calibration prompts and report how often the sets actually differ.

## Paper I · Evaluation contract

All streams use CPU replay (PyTorch 2.11.0+cu130, Transformers
5.27.0.dev0) with reference convolution and gated delta operations.
The integer controls simulate rounding of the same projections in groups
of 64 and compute in BF16. Score the four answer letters by argmax.
The primary endpoint is mean full-vocabulary KL(BF16 || candidate) in
nats at the answer position. Report letter changes separately, with wins
and losses versus uniform P2 and the number of items with lower KL.

## Results · Keep the negative result prominent

| Stream | Correct /57 | Changed vs BF16 | Wins/losses vs P2 | Mean KL | Lower KL than P2 /57 |
|---|---:|---:|---:|---:|---:|
| BF16 | 41 | 0 | 4/10 | ≈0 | 57 |
| Simulated INT8 | 40 | 1 | 4/11 | .13366 | 54 |
| Simulated INT4 | 39 | 8 | 2/10 | .39135 | 35 |
| Uniform P2 | 47 | 15 | 0/0 | .88796 | 0 |
| Adaptive | 44 | 16 | 0/3 | .92234 | 29 |
| Weighted | 44 | 14 | 0/3 | .95357 | 25 |
| Joint | 44 | 14 | 0/3 | .95357 | 25 |
| Random 0 | 45 | 12 | 0/2 | .82810 | 33 |
| Random 1 | 43 | 13 | 0/4 | .87211 | 32 |
| Random 2 | 45 | 15 | 0/2 | .90634 | 29 |
| Random 3 | 44 | 14 | 0/3 | .96829 | 26 |
| Random 4 | 46 | 12 | 1/2 | .86713 | 26 |

**Paper I.** Uniform P2 changed 15 letters relative to BF16. It gained
ten correct answers, lost four and switched between wrong choices once.
The earlier panel went in the opposite direction. Do not infer an
accuracy gain for quantization. BF16 self-KL was −3.48 × 10⁻⁹ from
floating-point rounding. Plot accuracy alongside churn, with this panel
separate from the earlier 57 questions.

**Paper II.** Across five random plans the mean of the mean KL values
was .88839 with sample SD .05258. Joint beat only one draw, increased
mean KL by .06561 against P2 and lost three correct answers without
gaining one. Weighted and joint produced identical recorded logits for
the four choices, predictions, top tokens and KL values. No extra-plane
plan beat P2 on correct count. The random draws quantify allocation
variability on the same examples. They do not provide five independent
replications of task quality. Test downstream sensitivity on independent
calibration text before proposing a production change.

## Reproduction and writing files

Run from 390de11d. The original run began on c7f640c7 with study
changes captured by 9ea3e347. The local evidence directory A is
`/mnt/data/artifacts/Tritium/keep/plasticity-frontier-1228`.
Read quality.sh for the exact input paths, quality.log for source hashes
and fallback warnings, and quality.jsonl for input hashes, cases, all 40
layers, score vectors, selections, two P3 hashes and the per-item results.
The writing kit includes qwen-items.csv and qwen-plans.csv for plotting.

```sh
python scripts/qwen_matched.py "$BF16" "$P2" "$ADAPTIVE" "$DATA" \
  "$INPUTS" "$RECEIPT" --third "$P3" --frontier > "$NEW_RUN/quality.jsonl"
python scripts/frontier_quality.py "$NEW_RUN/quality.jsonl"
```

The verifier checks the panel and batch inventory, calibration separation,
layer order, budgets, random draws, finite scores, argmax and gold counts.
It summarizes recorded KL values. The full vocabulary logits were not
retained for a separate KL recomputation. See [Paper IV](frontier-systems.md)
for the device and service gates.
