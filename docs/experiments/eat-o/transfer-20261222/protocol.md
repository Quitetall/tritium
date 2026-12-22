# Freeze and test the P2 scale comparison

This evaluation is separate from all tuning. Freeze before reading test
results. Use the settings chosen by [validation](../scale-20261222/by_method.json)
at commit `961e799030ab5eeb4be015204ad2e85c94211274`. Use the previously
selected [matched controls](../matched-20261222/results.md) for the float
and int8 baselines. Include the two same-divisor STE controls, with the
shift previously chosen for divisor 6.

| Rule | Divisor | Shift |
|---|---|---:|
| Finite P2 | 6 | 3 |
| FP32-master STE P2 | 12 | 4 |
| i16 STE P2 | Adaptive 6–48 | 5 |
| FP32-master STE P2 | 6 | 4 |
| i16 STE P2 | 6 | 4 |
| FP32 continuous SGD | As in matched study | 6 |
| Int8 shift update | As in matched study | 3 |

Train from scratch under the original 784–128–10 model, seed schedule
and examples 0–54,999. Use one final evaluation after 20,000 examples.
Use seeds 1–5 on both datasets. Require exact end-of-training weight
hashes against prior validation for every MNIST run. Alternate method
order by seed. No teacher, validation selection, early stopping, tuning
or checkpoint selection on the test set.

1. Test the seven frozen configurations on the 10,000 separate
   [MNIST test records](https://github.com/cvdfoundation/mnist).
2. Repeat on the independent [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
   training and test files, with no dataset-specific changes. These
   settings primarily test transfer. Do not infer optimality on clothing
   classification or retune after observing outcomes.

Use the signed logit truncation and raw integer squared error defined in
the earlier studies. Primary comparisons are finite P2 against the two
tuning-selected STE rules. Preserve every run, report the other controls,
seed accuracy, mean loss, transitions, optimizer bytes, and per-example
speed. Descriptive paired 95% t intervals over the five seeds measure
training variability on shared examples. They do not include sampling
uncertainty over new images. A result on either task cannot establish
a general optimizer advantage or a throughput claim on a device.

Place the four raw IDX files for each dataset in `mnist` and `fashion`
directories below one external root. Verify the
[input identities](input.sha256). The source mirrors are
[CVDF](https://github.com/cvdfoundation/mnist) and
[Zalando](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion).
Run the following once on a clean tree in a build slot.

```sh
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-frozen.py "$EXAMPLES/ternary_discrete" "$ROOT" "$OUT" --workers 4
```
