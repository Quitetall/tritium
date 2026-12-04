# ADR0076 — Backend-owned execution over shared decoder weights

Status: PROPOSED (2026-10-13). Implements ADR0044's resident executor seam.

Compile the already admitted shared weights into a borrowed runtime graph view
and request `TernaryBackend::resident_decoder(self: Arc<Self>, graph, limits)`.
This is not a new file format, parser or model configuration authority. Returned
executors own shared tensor handles, uploaded preserved vectors, device caches
and workspace. The common Runner keeps its authoritative immutable architecture;
it chooses the resident executor before allocating host caches and drops unused
host vectors after a successful resident construction. Default dispatch remains
the common host executor.

CUDA selection is explicit with `with_resident_decoder(max_device_payload_bytes)`.
The portable `resident_decoder_requested()` query distinguishes mandatory
selection from default host dispatch; default loading does not compile a second
graph view. The common adapter verifies returned stream limits and an empty
initial cursor before accepting a resident executor.
The context/segment bounds come from the existing common loader's stream policy
(or its compatibility source bounds); no hidden clamp. Enabled CUDA requests
reject unsupported graph/storage and over-budget construction, not silent host
or partial-graph fallback. Other backends may decline the optional factory when
resident mode was not requested; a requested decline is an error. The object-safe
Arc receiver lets CUDA retain its backend resources
without network-crate downcasts or references to a backend crate.

The first implementation compiles standard causal decoder layers, with dense or
native additive shared matrices, bases, tied/untied heads, QKV biases, per-head
QK norms, attention/MLP sub-norms, SwiGLU and ReLU2. Hybrid DeltaNet/full attention,
MoE and MTP must extend the same runtime graph/executor rather than another model
loader. The graph view records actual leaf settings; unsupported variants are
errors when resident mode was requested.

Embedding, activation norms, projections/basis transforms, RoPE, attention/KV,
residuals, MLP and final projection execute on GPU storage. Tokens and position
RoPE metadata may upload; only final logits read back on the ordinary path.
Position-only f64 trig tables retain standard RoPE construction semantics.
Device-f32 sqrt/exp and online attention are explicitly a separate arithmetic
profile, not host bit-exact or a qualified quality claim. Existing host defaults
and frozen legacy numerical/performance gates remain unchanged.

Checked admission counts unique shared matrix payloads, preserved device vectors,
all full-capacity KV arrays and fixed maximum-segment workspace. It excludes
driver/allocator overhead and transient host metadata, so it is not physical
RSS/VRAM proof. No tensor shadows or duplicated tied matrices are allowed.
Every layer stages only its inaccessible KV tail. Global cursor and every layer
cursor publish only after finite final-logit readback and the last cancellation
check; errors/cancellation invalidate all staging and preserve committed prefixes.
Reset retains capacity. New Runner execution-kind/payload diagnostics distinguish
actual selected resident execution from host/default decline, never qualification.

Verify public common-loader dense/additive graphs against the host path, all
standard variation axes, prefix continuation, cancellation/error/retry/reset,
budget rejection and ownership. Tests and compile gates are developer evidence;
real-model quality, physical bytes, five-run performance, hybrid/MTP/batching/tree
coverage and independent release clearance remain mandatory. No public release
activation or expensive/cloud fitting is authorized by this candidate.

## Developer checkpoint — 2026-10-13

Implementation `2e7f37b5e28850a90361c57de6a76a1dcb31cb75` executes actual
public common-loader standard graphs over backend-owned GPU storage, selected
explicitly before host cache construction. Hybrid requests fail closed until
that same executor supports their graph, rather than being labelled resident.
The existing integer BitNet engine/frozen decode kernels remain unchanged; they
cannot directly consume these arbitrary f32 shared graphs without changing
their arithmetic, so no relabelled legacy wrapper is substituted.

Final source-frozen invocation `992a2612267241dea0f59f8c8f18e080` finished
controller exit0 at `2026-10-13T20:59:55Z`:389 tests passed, zero failed/ignored.
This includes160 host comparisons over32 real-loader two-layer toy graphs,
scope-bound CUDA ownership/payload/cancellation/error/retry/reset checks, exact
active-prefix basis/tail checks, and existing default/hybrid/native tests.
Strict default/tokenizer/spec and compile-only CUDA/tokenizer Clippy passed;
physical tests used required RTX4090 with check-only unset. Twenty source files
matched frozen and committed-tree hashes. The new model fixture tolerance is
absolute2e-4 plus relative2e-4, not a perplexity or SOTA qualification bound.

Canonical staged and normal commit hooks passed, followed by full normal prepush
format/workspace/GPU-feature strict Clippy without bypass. Publication invocation
`ea3cd9d813c74e2cb8abc7436f98ae8e` finished controller exit0 at
`2026-10-13T21:04:05Z`; remote code identity was verified. Candidate remains
PROPOSED; no default, frozen numerical/performance gate or public release status
was changed. [The checkpoint](../checkpoints/resident-decoder-20261013.md) records
all remaining scope and source/control/log custody in
`/mnt/4tb/artifacts/Tritium/keep/verification/resident-decoder-20261013/`.
