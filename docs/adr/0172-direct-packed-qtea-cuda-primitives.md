# Execute checked QTEA bytes directly in bounded CUDA primitives

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0171's
runtime follow-up; not full-model GPU integration or empirical release approval.

Expose a format-owned, allocation-free execution layout for an already checked
QTEA V1 view. Upload exactly those immutable canonical bytes once per CUDA handle;
never materialize a dense weight shadow or repack residuals into another carrier.
Keep the wire grammar, numerical recipe identity and existing CPU behavior intact.
The layout is descriptive data, not an execution/qualification grant. CUDA upload
derives it from the checked view, not caller-forged offsets.

Add explicit ordered-f32 matmul and original-row gather primitives, behind the
existing opt-in CUDA feature. Use bytewise little-endian field reads (sections may
be unaligned), direct radix3 decoding and binary search of sorted sparse records.
Keep separate RN multiply/add/divide and preserve subnormals; do not contract or
reassociate the CPU reference's original-column reduction. A warp computes products
and one lane accumulates them sequentially. This is a correctness-first path, not
a tensor-core/fast-kernel alias or an asserted speedup.

Require a positive encoded-residency cap at upload and positive per-call device/
host-staging caps. Validate shapes, kernel ABI, finite inputs, row IDs and limits
before device allocation. Allocate fallible bounded private host output staging;
only copy to caller output after successful synchronized readback and finite checks.
Refusals leave output unchanged. Reject handles from foreign CUDA contexts, even
for empty calls. Lazy kernel caching belongs to a backend context; resident handles
retain their own immutable bytes and module lifetime. No device reset/loss testing,
global routing change or silent CPU/dense fallback is introduced.

Return a logical requested-allocation ledger: exact encoded bytes, per-call input/
index and output bytes, actual host Vec capacity, and zero dense-weight bytes.
This excludes driver/context/module/event metadata, shared memory, allocator
rounding/caching, caller buffers, other handles and process RSS; it is explicitly
not physical-byte qualification, model peak admission or a measured compression
ratio. Limits apply to one handle/call, not the whole process.

Verify frozen V1 bytes/layout, CPU bit-pattern parity on tiny physical-device
cases, all finite FP8 encodings, unaligned sections, residual/permutation/tail
cases, exact cap boundaries and atomic refusal. Physical tests are explicit and
fail if CUDA is unavailable; ordinary/check-only CI never silently counts them
as executed. Record actual source, compiler, flags, device and run identities.
The documentation research in `qtea-cuda-numerics-research-20261024.md` establishes
compiler intent only, not CPU parity or hardware qualification.

Full graph/embedding/serving dispatch, resident activation chaining, GPU fitting,
out-of-core fitting, model quality/MTP, performance and other hardware remain
separate work. No existing profile is promoted. Rollback removes only these
additive accessors/primitives/build wiring; existing stored QTEA files and CPU
execution continue unchanged. Public activation still requires all independent
gates and explicit human authorization.
