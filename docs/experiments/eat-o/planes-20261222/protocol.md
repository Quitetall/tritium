# Independent finite loss credit for SALT planes

Use the [integer credit](../discrete-20261222/protocol.md) and
[range](../range-20261222/protocol.md) splits and example order.
Here the integer weight numerator is 3 times the coarse trit plus the
fine trit. The common denominator is 3. The hidden and output divisors
are 768 and 24. This is a fixed geometric two-plane SALT training probe.
It does not serialize a deployment package.

Both planes receive adjacent finite loss changes against the original
snapshot. The change in each hidden unit is still bounded by one for an
adjacent move. Apply the same pre-division objective, with the additional
division by nine truncated toward zero in the 2⁻¹¹ representation. Each
plane has its own signed i16 bank at 512 units per trit with nearest
steps and half retention. Both trits can change on one example. Track
the planes separately. Keep the unpacked trits and cached weight numerator
in the execution byte count and exclude reversal diagnostic state.

- Compare the original STE carry, linear9 and the one-plane control at
  fixed shift 4. The latter two must have identical accuracy, loss and
  update statistics. Their hashes differ because of the common denominator.
- Train both planes throughout, grow a zero-initialized second plane at
  half the training budget, add it only to the final projection, or
  halve the update to the fine plane. Select shifts 2–6 on seed 101
  by minimum tuning loss, then measure seeds 1–5. Keep all failures.
  Report transitions, reversals and saturations by plane.

```sh
cargo test --locked --release -p tritium-train --example ternary_discrete --example ternary_carry
cargo build --locked --release -p tritium-train --example ternary_discrete
python3 -B scripts/run-eat-discrete.py "$EXAMPLES/ternary_discrete" "$IDX" "$OUT" --workers 4 --study planes
```

This is a reused MNIST validation set, with a contended CPU. Measure the
accuracy, memory and latency trade-off without a release claim.
