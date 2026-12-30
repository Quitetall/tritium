# tritium-cuda

The CUDA backend runs packed integer decode, tensor-core prefill and
device-resident training. CUDA builds use the [native kernel distribution](../tritium-cuda-kernels/README.md).
Install a matching bundle before building with the `cuda` feature. The
default CPU-only build needs no device images.

The consumer embeds one verified PTX target. On Linux a clean checkout
can run `just cuda-source-free` to audit the source tree and `just nvcc-free`
to trace the build. On a free, compatible GPU, `just cuda-runtime` resolves
the production entries and tests numerical results, graph replay and the
resident [EAT-O](../../docs/reference/eat.md) optimizer. See the
[SALT reference](../../docs/reference/salt.md) for the distinction between
the fitted layout and the execution path. Keep the original checkpoint
when rebuilding local execution or tuning caches.

The explicit shared-tensor device SwiGLU region rejects nonfinite input,
intermediates and output atomically; see
[shared-tensor SwiGLU](../../docs/SHARED-TENSOR-SWIGLU.md) for numerical policy,
private scratch exclusions and explicit physical regression commands.

Experimental direct packed QTEA upload, ordered-f32 matmul and selected-row gather
are also available with explicit logical allocation limits and no dense shadow.
See [QTEA-CUDA](../../docs/QTEA-CUDA.md) for API, explicit device tests and evidence
boundaries and explicit host-orchestrated CUDA model profiles. These are not a
fully resident graph, whole-model speed or release qualification claim.

Part of [Tritium](https://github.com/Quitetall/tritium) — Apache-2.0 infrastructure for
quantizing, training, and serving additive-ternary ({-1, 0, +1}) neural networks with
exact byte accounting and receipt-backed benchmarks.

See the [repository README](https://github.com/Quitetall/tritium#readme) and the
[book](https://github.com/Quitetall/tritium/tree/main/docs/book) for usage.

The shared packed additive path retains scalar column/group/plane accumulation
order. Its cross-row B3 kernel stages canonical packed bytes, not dense weights,
using 1,408 bytes of on-chip shared memory per block and no additional retained
tensor payload. Dispatch is deliberately limited to the measured 17,408×5,120,
batch-one, uniform B3/free-F16/group-128, one- or three-plane family. Other
geometry, prefill batches, codecs, laws and compact allocations keep their
existing scalar/ordered-warp paths. This is not a whole-model performance claim.

Physical parity and balanced warm-cache timing diagnostics can be run explicitly:

```sh
cargo test --locked -p tritium-cuda --features cuda --lib b3_rows_ -- \
  --include-ignored --nocapture --test-threads=1
```

These check cancellation/ragged-tail bit parity and actual public view/stream
ingress, including basis transforms and the batch-two fallback. Timing remains
diagnostic: no exclusive-device, clock/cache control, full-graph speed, model
quality, cross-hardware or release qualification is implied.

Packed-kernel diagnostics retain raw per-call nanoseconds alongside summaries,
with host launch/synchronization and CUDA-event samples kept separate. Medians
use the midpoint of the sorted middle pair for even counts, rounded down to a
nanosecond without overflowing. Older upper-middle-only logs remain historical
observations; their missing raw samples cannot be reconstructed or reclassified.

### Opt-in packed low-rank projection

The `value-adapter` feature enables `train::ResidentAdapter` on a CUDA
backend with an extended bundle. See [ADR 0206](../../docs/adr/0206-value-adapter.md).
It is a development API. The default bundle, serving routes and training
optimizer selection do not change. The feature requires the [additional
image build](../tritium-cuda-kernels/README.md#optional-value-module).

Upload one FP32 base in row-major order and two equally shaped packed
factor slots with shape [output width, input width, rank]. Each slot is
B followed by A, four trits per byte, low bits first, codes 0/1/2 for
−1/0/+1. The adapter accepts rank 1–32 when a whole slot ends on a byte
boundary. `forward` and `backward` take device-resident tensors. Pass
slot 0 or 1 to use learned weights, 2 to bypass. Backward returns the
input derivative and a flat [dB, dA] tensor for an external optimizer.
Keep the same input and slot across a forward/backward pair.
