# 0046 — PyTorch dispatcher and zero-copy CPU/CUDA execution

Status: **IN PROGRESS** (2026-07-20)

- **Decision:** [ADR 0033](../adr/0033-v11-full-public-release.md)
- **Parent:** [plan 0044](./0044-v11-full-public-release.md)
- **Dependency:** [plan 0045](./0045-torch-reference-conversion.md) — done

## Goal

Replace Python-list interop on the new ternary-linear path with a first-class
PyTorch dispatcher operator. Success means CPU/CUDA tensors remain resident,
autograd/fake/meta/autocast/`torch.compile` work, and the optimized adapter can
later replace the composite device kernel without changing public behavior.

## Public seams under test

- `tritium.torch.ternary_linear(input, master, bias=None)`
- `tritium.nn.TernaryLinear.forward`

Reference estimator and conversion behavior from 0045 remains the oracle.

## Step 1 — Dispatcher-visible device-resident composite operator

- Register `tritium::ternary_linear` with `torch.library.custom_op` for CPU and
  CUDA.
- Forward performs hard per-row AbsMean projection and linear algebra using
  tensors on the input device/current stream. No list, NumPy, host buffer or
  explicit synchronization is allowed.
- Register custom backward matching the strict Rust STE mask for activation,
  latent master and optional bias.
- Register fake/meta and CPU/CUDA autocast behavior.
- Route built-in `AbsMeanSTE`/single-plane `SaltSTE` modules through the op;
  external estimators retain the validated composite reference adapter.

Gate:

```bash
PYTHONPATH=crates/tritium-py/python pytest -q \
  crates/tritium-py/tests/test_torch_dispatch.py
```

Required tests: literal forward/backward parity, `torch.library.opcheck`,
`torch.compile(fullgraph=True)`, arbitrary leading dimensions, optional bias,
CPU autocast and CUDA residency/autocast when available.

## Step 2 — Native fused adapter

- Add a stream-aware native CPU/CUDA implementation behind the same dispatcher
  schema. DLPack/capsule ownership must be single-owner and lifetime-safe.
- Cache packed ternary weights by parameter version; invalidate before the next
  forward after optimizer mutation.
- Keep composite operator as exact conformance fallback and custom-estimator
  path.

Gate: profiler records zero H2D/D2H copies or global synchronizations after
setup; direct-adapter forward/backward parity passes; wrapper overhead is within
5% of direct Tritium execution at frozen representative Linear shapes.

CPU vertical slice landed:

- compact CPU `float32` inputs and detached masters enter Rust through
  single-consumer DLPack capsules without list, NumPy, or tensor copies;
- TQ2_0 weights and per-row scales are retained in a bounded 4096-entry weak-owner cache
  keyed by parameter identity, mutation version, storage identity, data pointer,
  byte offset, and shape; both ordinary optimizer mutation and storage replacement
  invalidate before the next forward;
- output storage is Rust-owned and transferred to PyTorch through DLPack;
- first-order CPU backward reuses the same packed-cache entry, computes
  activation/projected-weight/bias VJPs in Rust, applies the strict STE mask
  natively through the backend-neutral `mpgemm_projected_vjp` port, and returns
  three Rust-owned gradients through DLPack;
- non-compact upstream gradients are compacted on-device before the native call;
  higher-order-gradient recording retains the composite fallback;
- unsupported dtype/layout/device cases retain the exact composite fallback;
- no persistent dense weight shadow or transposed packed copy is cached; forward
  and the less-common TQ1_0 VJP still use transient unpack scratch.

The CPU cache now also retains the strict clipped-STE mask as one bit per master
weight. Warm backward applies this compact mask directly to the projected-weight
VJP, eliminating the repeated dense-master division and scan. TQ2_0 payload plus
mask is about 3.06 bits/weight before the amortized row scales (more than 10x
smaller than fp32 for representative transformer widths), and mask lifetime and
invalidation are identical to packed trits. Zero-scale rows, strict boundary
values, 64-bit word tails, optimizer mutation, and storage replacement remain
covered by dispatcher parity tests.

TQ2_0 CPU backward now decodes activation-gradient weights directly from packed
bytes. AVX2+FMA widens eight 2-bit codes at a time; the portable scalar path uses
the same block mapping. Projected-weight gradients remain independent of the
weight encoding. Complete payload validation is cached once on immutable buffer
upload, avoiding another `O(N*K)` scan on every warm VJP; a reserved code in
logical data or tail padding still fails before output writes with the same
typed backend error as the canonical unpacker. Ragged `K=257`, reserved codes,
zero inner dimensions, and an explicit no-dense-unpack route assertion are
covered. The CPU crate passes 50 tests with one declared benchmark ignore;
aarch64 GNU and x86_64 musl cross-checks pass. No performance claim is admitted
until the retained qualifier controls threads, warmup, and sampling.

At native CPU-backward landing, the dispatcher suite passed 18 tests; 40
frozen-seed spot checks bounded observed forward/gradient drift to `4.77e-6`;
the full wheel suite passed 241 tests plus 9 subtests with one prerequisite
skip. Warm backward profiles contain no Torch projection or matrix-multiply
operators.

CUDA's backend-neutral packed VJP slice also landed. `CudaBackend` now overrides
`mpgemm_projected_vjp`, consumes the existing resident TQ2_0 allocation, and
launches packed activation-gradient, dense projected-weight-gradient and bias
reduction kernels without materializing a dense CUDA weight. Physical RTX 4090
parity covers packed-block-tail and output-channel-tail shapes; the CUDA library reports
129 passed and six explicitly ignored benchmark/known-capability tests. This
trait method still accepts host slices and therefore performs explicit
activation/upstream uploads and gradient downloads; it is a native packed
backend primitive, not the PyTorch zero-copy CUDA bridge.

The first PyTorch CUDA-native vertical slice now lands behind the same public
dispatcher schema:

- compact CUDA `float32` inputs, masters, bias, outputs, and gradients remain
  PyTorch-owned; the binding validates logical tensor spans, registers every
  allocation with PyTorch's caching allocator on the caller stream, and Tritium
  validates allocation range, alignment, primary context, and stream before an
  explicitly unsafe launch boundary;
- one-thread-per-row projection packs masters directly into resident TQ2_0 with
  PyTorch-computed AbsMean scales, round-to-nearest-even trits, canonical tail
  padding, and no dense projected-weight shadow;
- a bounded weak-owner 4096-entry Python cache keys packed bytes/scales by
  parameter identity, mutation version, storage identity, data pointer, shape,
  scalar dtype, and device; optimizer mutation, storage replacement, or dtype
  reinterpretation repacks before reuse. Producer events order first-pack state
  across streams, and allocator stream records keep evicted entries alive
  through queued reads;
- native forward, packed activation VJP, strict masked master VJP, and bias VJP
  write directly into PyTorch allocations on the caller's current CUDA stream;
  scoped driver guards restore the caller's prior CUDA context;
- adversarial tests use `K=257`, `N=33`, leading dimensions, bias, a
  non-default stream, cross-stream first-pack consumption, owner eviction while
  work is queued, mutation/storage replacement, and non-finite values. Profiler
  resource IDs bind every native kernel to a same-stream sentinel. Warm
  forward/backward emits no projection/matmul Torch operators or H2D/D2H
  transfer.

At the float32 CUDA-slice landing, local iteration on one RTX 4090 passed all 23
dispatcher tests, an installed CUDA-wheel suite (247 tests plus nine subtests;
one prerequisite skip), and compute-sanitizer memcheck on the native adversarial
tests. This was unretained development evidence, not an admitted release receipt
or performance claim.

Native CUDA autocast now preserves the persistent `float32` master and optimizer
gradient while casting only activation-facing input/bias/output to `float16`.
Resident packing remains keyed to the original master, so repeated autocast
forwards reuse TQ2_0 state instead of rebuilding projection tensors. Dedicated
fp16 forward, packed activation VJP, bias VJP, direct-fp16 master VJP, and
mixed-fp16/fp32 master VJP kernels accumulate in fp32 and write framework-owned
outputs on the caller stream. Warm profiler coverage requires all four fp16
kernels, rejects Torch projection/matmul and host transfers, and binds their
resource ID to the non-default-stream sentinel. Tail-shape direct-fp16 and
mixed-master cases pass compute-sanitizer with zero errors. Direct fp16 uses the
fp16 minimum normal for safe-scale projection; smallest-subnormal
forward/backward parity is explicit. Cache identity includes scalar dtype, and
the native binding rejects same-width bfloat/integer reinterpretation before
launch.

Current unretained RTX 4090 development evidence: 26 dispatcher tests pass; the
installed CUDA wheel passes 250 tests plus nine subtests with one prerequisite
skip; the CUDA library passes 130 unit tests with six declared ignores plus four
physical integration tests. These results are not admitted release receipts or
performance claims.

The retained CPU wrapper-overhead gate now has a source-free installed-wheel
runner, canonical qualifier, independent verifier, and release-registry kind
`torch-dispatch-overhead`. Frozen decode, training-microbatch, and prefill
shapes each measure forward and backward. Every case pins one allowed logical
CPU, one Rayon/Torch/OMP/MKL thread, ten AB/BA warmups, 31 alternating paired
samples, exact direct/wrapper parity, exact native cache-hit accounting, and a
deterministic 10,000-resample paired bootstrap. Both median ratio and 95%
bootstrap upper bound must be at most `1.05`. Candidate METADATA, WHEEL, RECORD,
canonical name, release version, payload inventory, and compiled source identity
must match the installed distribution and requested clean revision. Receipt
identity binds wheel, source, runtime, hardware, raw samples, aggregation, and
policy; anonymous-file/no-replace publication prevents clobber.

Clean committed revision `0322b742fd23be7bf6b7828cd5df7d1d05a7a1ad`
now has a retained source-free CPU receipt:
`sha256:1874594bf777ff643c2c445843af32b4138f08cf89010071c90f3d9cdcd80ae7`.
Its exact wheel is
`sha256:fd637c429e9967c2db8c0a9bfe6f0888555df11bcec9beabb82735e8b7f8df1f`;
the retained trace is
`sha256:f8546b7bfa40264239d9b9034bc1d24bf0ab9336be83d5a729e7b53e644fb2f3`.
All six cases pass. Median ratios range from `1.0013` to `1.0214`; paired
bootstrap upper ratios range from `1.0021` to `1.0229`. The exact installed
wheel also passes 256 Python tests plus nine subtests with one prerequisite
skip. This receipt qualifies that revision only; release-registry admission
must bind a newly rerun receipt to the final source-frozen candidate.

The same clean committed revision and wheel now have retained physical RTX 4090
evidence. Installed-wheel CUDA functional qualification passed native CUDA
matmul, QAT forward/backward, optimizer update and exact checkpoint resume,
Hugging Face safetensors save/reload, and tied-weight preservation under receipt
`sha256:767a7bd060ab1b6541f281cd202079d3487b9b2c5a2fdb6d9c6e9beaf044d55e`.
Single-device Accelerate fp16 qualification passed five optimizer steps,
float16 ternary execution with zero observed H2D/D2H transfers, and exact
checkpoint restore under receipt
`sha256:9872f2381d78d47c2ddb906a6eef0481eb7b94bde2e2c7f9785e2842a1a6e18a`.
The exact installed-wheel dispatcher CUDA suite reports seven passes. Physical
compute-sanitizer 2026.2.1 memcheck reports zero errors across both dedicated
fp16/tail adversarial cases; retained log digest is
`sha256:a9d061cee538182f762e132abeea7bac7bddb844338f25751bbbb043f242c425`.
The two JSON receipts are independently verifiable and bind the wheel bytes;
the raw sanitizer log is retained development evidence, not yet a registry
receipt.

Step 2 implementation qualification closes at clean committed revision
`1f24c0c5e22311ed14e8d8d75a06b3322aa66e07`. Its exact CUDA 13 manylinux wheel
is `sha256:300b95e759831616fc123a7dae15412e8a870905a91d6ebfefc15416b40eb762`.
Physical RTX 4090 dispatcher qualification passed all seven frozen CUDA cases;
compute-sanitizer 2026.2.1 passed both fp16/tail adversarial cases with one
zero-error summary. The independently verified receipt is
`sha256:461bb262142c0e77c5932c035e0a73b00f4d3bbd7fda1d17186c6183393a6420`.
Its retained sanitizer log remains
`sha256:a9d061cee538182f762e132abeea7bac7bddb844338f25751bbbb043f242c425`.

The same revision's exact CPU-only local wheel
`sha256:e4226aafadf337b5e72e427f9a8f6c4da54928f1799ec5cef23c808138cfeb5b`
passes all six overhead cases. Median ratios range from `0.9985` to `1.0250`;
paired-bootstrap upper ratios range from `1.0120` to `1.0344`. Its independently
verified receipt is
`sha256:9c37244dee3bb780f7c9406c1f31c82ad547121d7c1799fb8bed670e0661d2a3`.
This development CPU wheel has the local `linux_x86_64` tag and does not replace
the final portable manylinux CPU package-matrix artifact.

Compiled autocast correction `628b734cfbbfb7fe774dd0ab499515d9ecf5dd5a`
and qualification-contract revision
`487080b538800a54d9a628e7555c3bb99ca37fac` now have exact-source physical
RTX 4090 development evidence. The local CUDA wheel is
`sha256:7e6df73eecbff84b04dc195e1fdfe7c87f152f71fb252af9c405441c108dd161`.
All eight frozen CUDA cases pass, including compiled fp16 forward/backward,
fp32 master-cache identity/reuse and native-kernel attribution; both dedicated
tail cases pass compute-sanitizer 2026.2.1 with zero errors. The independently
verified receipt is
`sha256:7a7197bafaea47bb49cb12300ead0328d59f2f7520c558e50c4ae83ed54eef44`.
This local `linux_x86_64` wheel remains development evidence; final candidate
admission still requires an exact portable CUDA package and source-frozen rerun.
The same `487080b` revision's exact CPU-only wheel is
`sha256:856b39bb028f2ad2c5e32270d0873a7cbf63f7352d4f6f603634475376d00067`.
All six frozen overhead cases pass: median wrapper/direct ratios range from
`1.0017` to `1.0247`, and paired-bootstrap 95% upper ratios range from `1.0029`
to `1.0263`, below the binding `1.05` ceiling. Its independently verified
receipt is
`sha256:c77f7ff662115b96179a2643f7d47367256547b0e7d82af5b45afee80971e19d`.
This CPU wheel also uses the local `linux_x86_64` tag and does not replace the
final portable manylinux package-matrix artifact.

A temporary two-wheel candidate and partial registry admitted both dispatcher
receipts plus installed tutorial, Hugging Face lifecycle, hard export/reload,
and offline observability receipts into the `pytorch-hf` gate without
overclaiming release readiness. `distributed-training` is now that gate's only
missing kind. Source-free observability initially exposed pip-generated,
unbound bytecode rows in installed `RECORD`; commit `1f24c0c` fixes the workflow
with `--no-compile` while retaining the strict inventory verifier. Future source
changes still require receipts to be rerun on final source-frozen candidate
bytes; final release assembly also requires the portable CPU wheel.

Exact-source adjacent receipts now admitted by the same partial registry are:
installed QAT tutorial
`sha256:f40530996ae2df362b8228b7984080722c01e6b33783e3e9587542d73bf224c9`,
Hugging Face lifecycle
`sha256:7038a34f4d7d5fe0512e042c56e82d329e7e415d348e415839ce875eb224a599`,
hard export/reload
`sha256:6eff97e826ac893257776bcd8ec2694c4fc78b4afda79dbbfb5e4eadf5a401ad`,
and offline observability
`sha256:644b32feb90c20e1ecf6b17ca97ec465f376f38043eec2687ef45a59f8061003`.
Single-device CUDA fp16 training also passes under
`sha256:eaf7a6b7a2ad1e492e3b2d898e118bdc57ed82b08863a48d9de5049bd7089dc9`,
advancing `native-backends` so only `backend-manifest` and `performance` remain
there. The local host exposes one RTX 4090; the frozen distributed-training
receipt requires exactly two visible physical CUDA devices and cannot be
produced on this machine.
Exploratory earlier release-build timings are not a gate receipt:
pre-mask and post-mask runs show material host variance, so no CPU speedup claim
is permitted until the frozen qualifier controls threads, warmup and sampling.

## Current-source retained refresh — 2026-10-10

Clean source `98489c95560629f4bd43016420d1738f63aa91e1` now has a portable
CUDA 13 manylinux wheel (CPU and CUDA backends), not a local `linux_x86_64`
development tag. The wheel is
`sha256:7d5b84b68d0cca2fe49feb6b7f764f9b7a5f40f1d8428177ba052e8083d2738d`,
2957204 bytes, version `1.1.0rc2`. Its independently verified physical RTX 4090
dispatcher receipt is
`sha256:1672622f5388a33c1dd9fc9e71aa58d009ee9dd4b9f64515e8af45525ac834d7`:
all eight frozen CUDA cases and both dedicated Compute Sanitizer 2026.3.0.0
cases pass with zero errors.

The same exact installed wheel's CPU backend passes all six frozen wrapper
overhead cases on the i9-14900K, in a source-free working directory with one
pinned CPU and one thread. Median ratios range from `0.9960` to `1.0050`;
the largest paired-bootstrap 95% upper ratio is `1.01104135`, below the unchanged
`1.05` ceiling. Its independently verified receipt is
`sha256:19f85170e5e8658709ae6b3ec8c9988369345fa58bad54cba4738dfb2b7c04e7`.
This is adapter-overhead evidence, not whole-model throughput or CPU-health
qualification.

Both manylinux builders now propagate `CARGO_BUILD_JOBS` into Docker (default
two); the former host-only limit did not constrain container compilation.
Actual-shell regression covers both builders and default/one/four jobs with
external tools stubbed. The source commit's CI, wheels, CodeQL, docs and CPU
capstone jobs completed successfully. Detailed commands, identities, results
and claim boundaries are in public
`docs/research/dispatcher-qualification-2026-10-10.md`; retained wheel, receipts,
raw samples, source snapshots and logs are under
`/home/brianklam/Projects/Tritium/archive/verification/cuda-dispatch-98489c95-20261010`.

These receipts qualify their measured source/artifact scopes only. No final
registry was edited or signed candidate published. The final CPU-only portable
package, exact final-source reruns, two-physical-device distributed training and
remaining release gates are still open. Model review remains suspended by the
owner's canonical instructions; separately executed empirical verifiers remain
required and were run for both receipts.

The later packaging/source-admission repair
`c47013b4cd158e9d6451693019566136dec1fcf5` routes both manylinux shell builders
through the existing bounded Git helper. Real Git/shell counterexamples cover
foreign source selection, hidden dirty source, replacement refs and failed
status probes; 147 combined tests pass on the committed tree. Public record:
`docs/research/manylinux-source-context-2026-10-10.md`. This is software
verification only: the retained CPU/CUDA receipts above still qualify `98489c95`,
not this later revision or a final release candidate.

## Verification

```bash
PYTHONPATH=crates/tritium-py/python pytest -q crates/tritium-py/tests
python -m unittest \
  scripts.tests.test_verify_torch_dispatch_overhead_receipt \
  scripts.tests.test_qualify_torch_dispatch_overhead \
  scripts.tests.test_verify_torch_dispatch_cuda_receipt \
  scripts.tests.test_qualify_torch_dispatch_cuda \
  scripts.tests.test_release_evidence_status
python scripts/verify-torch-dispatch-cuda-receipt.py \
  release/v1.1/evidence/torch-dispatch-cuda-1f24c0c/receipt.json \
  --repo /tmp/tritium-release-clean-1f24c0c \
  --source-revision 1f24c0c5e22311ed14e8d8d75a06b3322aa66e07 \
  --release 1.1.0-rc.0 \
  --wheel /tmp/tritium-dist-cuda-1f24c0c/tritium_torch-1.1.0rc0-cp39-abi3-manylinux_2_28_x86_64.whl
python -m compileall -q crates/tritium-py/python/tritium
cargo fmt --check
git diff --check
```

Skipped CUDA/opcheck/compile tests are failures when their prerequisites are
present.

## Review

After each commit, call lamu `review_commit` with this plan as `plan_file` and
verify every finding before applying it.

## Commit

First slice:

```text
feat(torch): register device-resident ternary linear op
```

## Done criterion

Both dispatcher-visible composite and native fused adapters pass their gates.
The public op schema is unchanged between them; plan 0047 may consume it.
