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

For CUDA, build with the matching Rust image bundle. The device path
uses the same `Eat::new(lr)` optimizer. Upload the checkpoint with
`tritium_cuda::train::ResidentTrits::upload`. Borrow each `parameter(i)`
with `DeviceTape::leaf_device`, request gradients in that order from
`xent_backward_device` and call `step(opt, grads, step)` on the resident
collection. A four-byte status flag returns to the host for validation.
Trits and residuals stay on the device until `checkpoint()` copies
both arrays and the completed step for the TOPT writer.

To resume on the CPU, load those same TOPT bytes, restore the learning
rate and increment the saved step. Never rebuild the residuals from the
trits. Resetting the residual can change the next update even if the visible
parameter has stayed the same.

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

See ADR 0194 for the optimizer contract,
`crates/tritium-cuda-kernels/README.md` for CUDA installation and
`docs/eat-o-experiment-log.md` for the separate training studies.
