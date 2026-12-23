+++
category = "optimizer"
summary = "Accumulate small updates to ternary weights"
status = "experimental"
see_also = ["sgd", "adamw", "salt"]
+++

## Synopsis

```rust
let optimizer = tritium_train::Eat::new(0.125);
```

## Description

The Evidence-Accumulating Ternary Optimizer (EAT-O) applies residual-carry
SGD to trainable weights constrained to -1, 0 or 1. Each step applies the
remaining update from previous steps. Keep the same state across steps, even when the visible weights
have stayed the same.

## Parameters

- `lr` (required, f32) sets the learning rate in trits per gradient unit.
  It must be finite and nonnegative.

## Examples

Two quarter-trit updates reach the rounding boundary.

```rust
use tritium_train::{Eat, Optimizer};

let opt = Eat::new(0.125);
let mut weights = [0.0];
let mut state = opt.init_state(weights.len());
opt.step(1, &mut weights, &[-2.0], &mut state);
assert_eq!(weights, [0.0]);
opt.step(2, &mut weights, &[-2.0], &mut state);
assert_eq!(weights, [1.0]);
```

## Theory

A trit and its signed residual encode a fixed-point weight with 65,536
units per trit. The optimizer subtracts the gradient step rounded down
in those units. It rounds the result to the nearest trit, breaking ties
away from zero, and keeps the residual. Flooring can bias tiny updates
toward increasing the weight. The combined integer value saturates at
±2,147,483,647 units. Overshoot remains in the residual when the
parameter is already at a ternary endpoint.

## Complexity

Each step takes linear time. Each weight uses four bytes for its i32
residual and four for its f32 parameter, excluding gradients.

## Compatibility

Keep the parameter and its signed residual together in a TOPT
checkpoint. Save the completed step as well. Start a new run with
step one and zero residuals. On resume use the original learning rate
and pass the next step number.

The CUDA backend can keep trits and residuals on the device with the
pinned EAT-O image. Upload a checkpoint with
`tritium_cuda::train::ResidentTrits::upload`, borrow the leaves in order
and supply the device gradients in that same order. Use the same
`Eat::new(lr)` optimizer. The checkpoint operation copies both arrays
to the host.

## Errors

Invalid rates, non-ternary weights, non-finite gradients, a step index of
zero or unequal buffer lengths cause a panic on the host. The resident
adapter checks all gradients before updating parameters. A failed
device update can leave a partially written collection. Restore a
known checkpoint before continuing.

## Limitations

The parameter and residual jointly encode a fixed-point master value.
The adapter consumes gradients supplied by the caller. It does not
compute discrete loss differences or require a particular gradient
estimator. Train continuous scales and biases separately.

The two-plane finite-loss experiments use different update rules and
state layouts. Their accuracy and memory measurements apply to those
experiments only.

## References

See ADR 0194 for the optimizer contract and
`docs/eat-o-experiment-log.md` for the separate training studies.
