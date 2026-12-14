+++
category = "optimizer"
summary = "Orthogonalize momentum updates for matrix weights"
see_also = ["adamw", "sgd"]
+++

## Synopsis

```rust
let optimizer = tritium_train::Muon::new(0.02, 128, 256);
```

## Description

Use Muon for dense hidden-layer matrices. It smooths gradients with
momentum and uses Newton–Schulz iterations to approximately orthogonalize
the update. Use one optimizer configuration per matrix shape and a
separate state per matrix.

## Parameters

- `lr` (required, f32) sets the base learning rate. Muon scales the
  update by the square root of the larger dimension internally.
- `rows` and `cols` (required, usize) give output and input dimensions.
- `momentum` (default 0.95) sets the fraction of prior momentum retained.
- `weight_decay` (default 0.01) controls decoupled weight decay.
- `ns_steps` (default 5) sets the Newton–Schulz iteration count.

## Examples

Update a two-by-two matrix stored in row-major order.

```rust
use tritium_train::{Muon, Optimizer};

let opt = Muon::new(0.02, 2, 2);
let mut weights = [0.0; 4];
let mut state = opt.init_state(weights.len());
opt.step(1, &mut weights, &[1.0, 0.0, 0.0, 1.0], &mut state);
assert!(weights[0] < 0.0 && weights[3] < 0.0);
```

## Complexity

The momentum buffer costs four bytes per weight. Orthogonalization
also needs temporary matrices and repeated matrix products.

## Errors

The parameter, gradient and momentum buffers must each have
`rows * cols` elements. A length mismatch causes a panic.

## Limitations

Use AdamW for biases, normalization parameters and embeddings.
