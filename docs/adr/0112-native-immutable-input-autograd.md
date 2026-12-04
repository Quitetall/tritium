# Native immutable-weight input autograd

Status: **PROPOSED implementation candidate**, 2026-10-21. Continues ADR0110,
ADR0111 and a prerequisite of ADR0109, without adopting its remaining
child-publication contract. ADR0109's single-explicit-level scope was separately
confirmed by the owner; this input-autograd option does not publish children.

Add explicit `input_gradients=True` to native CPU shell loading. The default
remains inference-only and rejects required matmul input gradients as before.
The opt-in enables eager PyTorch input backpropagation through immutable packed
Linear consumers for CPU f16/bf16/f32 activations. Existing assets, packed state,
preserved parameter freezing, tied owner handles and export identities do not
change. This is not ternary weight training: Embedding indices have no input
adjoint, and no scale/code/weight gradient, optimizer update or refined artifact
is produced. Supplying the option to metadata/legacy loading or using a non-bool
fails before file access rather than silently changing another workflow.

Expose Float32 compact CPU DLPack `NativePackedMatrix.input_vjp` over ADR0111's
actual packed operation. Check geometry and the combined f32 output plus one-row
workspace byte bound in Rust before allocations; release the GIL during work.
The Python adapter validates limits before activation normalization. In input
autograd mode, admit both forward and input-adjoint footprints before forward;
otherwise a graph could be accepted despite a known insufficient backward cap.
These are logical native output/workspace bounds, not full Torch conversion,
saved graph or process RSS admission. Float64 remains available only on the
existing inference route, not silently advertised as double-precision training.

Use a paired custom autograd matmul/input-adjoint operation: the input adjoint's
backward is the original immutable matmul. This supports higher-order input
derivatives without a Python dense numerical fallback. Contexts retain only the
exact immutable packed handle used by that forward, not the mutable module or
activation/weight tensors. Rebinding the module handle after forward must not
change that graph's backward. No input tensor is saved by these linear custom
operations; ordinary surrounding Torch operations own their required graph state.
Undefined gradients return undefined without allocating. Existing no-grad
execution and default inference dtypes/behavior remain unchanged.

The alternative of globally replacing inference-only behavior would silently
change a public contract. A first-order-only detached backward is simpler but
unnecessarily loses derivative graphs for an immutable linear operator. A dense
Torch copy would reconnect autograd at the cost of duplicating model weights;
the paired packed operations avoid that persistent shadow. Compile/torch.func,
vmap/JVP, autocast qualification, parameter training, GPU/portable adapters,
physical memory/performance and model-quality/release gates remain separate.

Verify real native conversion/load and actual Rust-backed forward/backward,
including codecs/scales/bases, repeated tied uses, noncanonical strides, dtype
and empty cases, first/second derivatives against a fixture-only dense oracle,
handle lifetime/rebinding, no saved tensor payload, limit refusal before copying,
default inference compatibility and public load dispatch. Keep the native refiner
unavailable until owner/scale/code updates, exact common recovery and immutable
child evidence/publication are implemented and qualified. Rollback removes the
opt-in/functions without rewriting any artifact or changing prior readers.
