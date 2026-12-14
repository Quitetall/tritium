# EAT-O coverage × fractional-credit results

20 runs; five paired seeds; 20,000 examples per run. Independent checkpoint evaluation and artifact checks passed.
Exploratory reused validation, equal data only. Intervals are unadjusted paired t intervals (df=4).

| Variant | Accuracy, mean ± SD | Mean loss | Mean work | Mean training seconds | Mean state bytes |
|---|---:|---:|---:|---:|---:|
| sparse_int | 73.300% ± 4.896 pp | 41007.366 | 3,204,736,267 | 24.72 | 1,031,024 |
| sparse_frac | 73.310% ± 1.328 pp | 40720.501 | 3,202,397,667 | 27.80 | 1,219,056 |
| dense_int | 72.260% ± 4.986 pp | 39769.554 | 30,773,159,400 | 608.28 | 1,037,680 |
| dense_frac | 70.790% ± 4.120 pp | 42137.693 | 30,710,758,683 | 806.04 | 1,219,056 |

| Loss contrast (negative favors first condition) | Mean | 95% interval |
|---|---:|---:|
| fractional_at_sparse | -286.865 | [-3334.705, 2760.975] |
| fractional_at_dense | 2368.139 | [-78.242, 4814.521] |
| dense_at_integer | -1237.812 | [-5256.501, 2780.876] |
| dense_at_fractional | 1417.192 | [-1261.398, 4095.782] |
| interaction | 2655.004 | [-480.834, 5790.842] |

Q11 preserves sensitivity fractions before adaptive-bank rounding. It also changes accumulator growth/coarsening under the common budget.
Dense coverage changes EMA timescales in example units and sequential interactions. Full sweeps start at coordinate zero each example; sparse tiles rotate. These are not isolated by this factorial.
Training times were measured with two concurrent workers on a shared host; they are descriptive, not dedicated performance benchmarks.
Every sparse/integer final model matches the prior backprop control. Official test data was not used.

[Protocol](protocol.json) · [Every run](runs.csv) · [Independent checks](independent-analysis.json) · [Events](events.jsonl)
