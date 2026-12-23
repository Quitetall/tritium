+++
category = "optimizer"
summary = "Update weights by plain stochastic gradient descent"
see_also = ["adamw", "muon", "eat"]
+++

## Synopsis

```rust
let optimizer = tritium_train::Sgd::new(0.01);
```

## Description

Use SGD for a simple baseline or when persistent optimizer memory is
limited. Each step subtracts the gradient times the learning rate from
each parameter. This implementation has no momentum or weight decay.

## Parameters

- `lr` (required, f32) multiplies every gradient. A zero rate leaves
  weights unchanged for finite gradients.

## Examples

Apply opposite gradients to two parameters.

```rust
use tritium_train::{Optimizer, Sgd};

let opt = Sgd::new(0.25);
let mut weights = [1.0, -1.0];
let mut state = opt.init_state(weights.len());
opt.step(1, &mut weights, &[2.0, -1.0], &mut state);
assert_eq!(weights, [0.5, -0.75]);
```

## Complexity

Each step takes linear time. The optimizer stores no per-weight state.

## Limitations

Weights can move outside the ternary set. Use EAT-O for weights that
must remain ternary.
