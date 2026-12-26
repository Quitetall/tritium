# Full-coverage integer loss credit

The question is whether loss evaluated only at legal weight values can close
the credit gap without a weight or activation STE. The measurement uses the
existing MNIST 784–128–10 integer network. No official test images are read.

For a fixed input and a single weight, compute the loss with that weight set to
each endpoint. Divide the difference by their distance. Chord uses −1 and +1.
Edge uses the current trit and the adjacent trit at either extreme, and both
neighbors at zero. Both can cross zero in one optimizer step. All coordinates
see the same snapshot. A simultaneous update need not lower the joint loss.

For the first layer, a two-trit displacement changes the preactivation by
at most 510. Truncation by 256 and ReLU limit the hidden change to ±2.
Five output-loss sums per hidden unit cover every pixel. The output layer
only needs the affected class. The raw variant fits the integer logits before
division by eight, with the target scaled by eight and squared difference
divided by 64. Evaluation always uses the original rounded model. All four
variants retain the exact finite slope in units of 2⁻¹¹.

## Frozen experiment

Run from the repository root after setting the paths to the extracted
training IDX files, release example directory and fresh evidence directory.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-discrete.py "$EXAMPLES/ternary_discrete" "$IDX" "$OUT" --workers 4
```

The script pins both IDX hashes, arms, seed order and search ranges.
Sample indices [0, 55000) with replacement in carry campaign order. Tune
on seed 101 for 10,000 examples, using indices [55000, 56000). Minimize
total squared error, then parameter. Fix all selections before evaluating
seeds 1–5 on [56000, 60000) at 20,000 examples. Report the entire search,
including boundary results. Report paired differences and two-sided 95%
Student intervals against shift-4 i32 carry. The small sample, repeated
validation use and multiple comparisons make these descriptive estimates.

The control computes the STE gradient at integer activations. Float master
SGD rounds a real latent to trits each step. Binary Bop uses the same STE
signal with binary initialization, gamma 1/128, a strict flip threshold
2^(parameter−6) and no EMA reset. This is an adaptation to this network.
[Methods and primary sources](../../../eat-o-related-optimizers.md).

Carry stores i32 with 65,536 units per trit and floors the update. The half
rule keeps half the remainder after a change. Packed stores a signed 14-bit
residual and two trit bits in each u16. It has 2048 units per trit, nearest
rounding, half retention and saturation at ±8191 residual units. This is a
combined intervention. Report the actual persistent payload separately from
the unpacked i8 execution copy, i64 credit scratch and reversal instrumentation.
No claim of peak RAM reduction follows from payload size alone.

The example times training excluding validation. Four independent workers
share host resources. Timings are diagnostic. Record trial starts, commands,
outputs, failures, binary and code identity, environment and load in the run
directory. A separate replay checks the carry control and the summary arithmetic.
