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

Use EAT-O residual-carry SGD when a trainable weight must stay at
-1, 0 or 1. Each step adds the part of the update left over from previous
steps. Keep the same state across steps, even when the visible weights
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
toward increasing the weight.

## Complexity

Each step takes linear time. Each weight uses four bytes for its i32
residual and four for its f32 parameter, excluding gradients.

## Errors

Invalid rates, non-ternary weights, non-finite gradients, a step index of
zero or unequal buffer lengths cause a panic.

## Limitations

The Rust adapter uses floating-point buffers and scaling. Train continuous
scales and biases separately. To resume, restore both parameters and
residuals with the same learning rate.
