# ADR 0194 — EAT-O residual carry in the Rust training API

Proposed 2026-12-14 for the EAT-O integration on `agent/eat-optimizer`.
Extends [training](0007-v050-training-core.md) and preserves the
[Foundation inference freeze](0193-inference-api-freeze.md).

## Decision

Expose one experimental training choice, `tritium_train::Eat::new(lr)`.
Reuse the existing Optimizer trait, Tape gradients and TOPT leaf checkpoints.
The caller owns the ternary parameter buffer. The optimizer stores a signed
32-bit residual per weight, initialized to zero. Never quantize arbitrary
continuous parameters implicitly. Use another optimizer for those leaves.

The [carry comparison](../experiments/eat-o/carry-20261003/results.md)
motivates the residual SGD rule. The original directional evidence controller
remains in the lab. The public adapter accepts finite f32 gradients, scales
them in f64, and subtracts the floored step in units of 1/65536 trit. The
combined latent saturates symmetrically at ±2147483647 units. Round to the
nearest trit with ties away from zero and clamp to the ternary range.
Carry the remaining units, including overshoot at the extremes. This retains
the reference rule's directional bias for very small updates.

## Compatibility and checks

TOPT retains its existing header. Each leaf writes one little-endian signed
32-bit residual per parameter. As with other optimizers the caller must
provide the matching optimizer and learning rate when resuming. The parameter
and residual form a fixed-point master value. The adapter needs four bytes
each for the parameter and residual before gradients and temporary storage.

Check the matched integer trajectory in `ternary_carry` and the Tape resume
test in `checkpoint_roundtrip`. This change makes no hardware, memory savings
or model quality claim. Rust training alone gains this option. Removing the
adapter would require keeping its reader available for any retained checkpoints.

## Proposed extension for resident CUDA training

With the pinned EAT-O image selected at build time, expose
`tritium_cuda::train::ResidentTrits` as the storage owner for a set of
ternary leaves. Keep `Eat::new(lr)` as the only optimizer configuration.
`Eat::units_per_gradient()` exposes the exact fixed-point multiplier for
backend dispatch. Existing host optimizers, AdamW trainer state, portable
training manifests and inference APIs stay unchanged.

Upload an existing `Checkpoint<Vec<i32>>` or construct step zero with
`Eat::init_state` for each parameter. Borrow parameters with `parameter(i)`
and `DeviceTape::leaf_device`, request the same order from
`xent_backward_device` and pass its result to `step(opt, grads, step)`.
Use `checkpoint()` with the existing TOPT writer. As on the host, the caller
must supply the correct optimizer and learning rate after resume.

Validate all leaf lengths, contexts and step order before mutation. A device
pass rejects nonfinite gradients across all leaves with one status read.
A failed update poisons the collection. Restore a known checkpoint before
continuing. Packed derivatives use the same generation invalidation as
the resident trainer. This path stores f32 trits and i32 residuals, excludes
continuous leaves and does not change the distributed checkpoint format.
To roll back, save TOPT and resume with the host optimizer.
