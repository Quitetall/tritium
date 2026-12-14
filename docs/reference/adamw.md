+++
category = "optimizer"
summary = "Adapt gradient steps per weight with decoupled weight decay"
see_also = ["sgd", "muon", "eat"]
+++

## Synopsis

```rust
let optimizer = tritium_train::AdamW::new(0.001);
```

## Description

Use AdamW when gradients vary in scale across parameters. It tracks
moving averages of gradients and squared gradients, corrects their
initial bias and applies weight decay separately. Start counting steps
at one. Restore the step number along with both averages when resuming.

## Parameters

- `lr` (required, f32) sets the base learning rate.
- `beta1` (default 0.9) controls smoothing of gradients.
- `beta2` (default 0.999) controls smoothing of squared gradients.
- `eps` (default 1e-8) stabilizes division near zero.
- `weight_decay` (default 0.01) shrinks weights by a factor of
  `1 - lr * weight_decay` on each step.

## Examples

Disable decay for a bias vector. Keep its state separate from other leaves.

```rust
use tritium_train::{AdamW, Optimizer};

let mut opt = AdamW::new(0.001);
opt.weight_decay = 0.0;
let mut bias = [0.0, 0.0];
let mut state = opt.init_state(bias.len());
opt.step(1, &mut bias, &[0.5, -0.5], &mut state);
assert!(bias[0] < 0.0 && bias[1] > 0.0);
```

## Complexity

Each step takes linear time. Two f32 averages cost eight bytes per
parameter in addition to weights and gradients.
