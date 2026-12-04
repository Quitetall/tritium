# Native alternating P/V state with compact optimizer coordinates

Status: **PROPOSED implementation candidate**, 2026-10-23. Extends ADR0109,
ADR0114 and ADR0128. Numerical CPU reference only; no release qualification.

Implement a distinct NativePvRefinementSession for the existing AlternatingPv
request. Reuse the scale-only engine's actual continuous AdamW candidate update
and the common-core discrete projector. Never route an alternating request through
a ScaleOnly plan or legacy f16 representation. Freeze layout, actual allocation,
scale law/precision, basis, codec and transport. A call supplies unweighted stored-
scale adjoints and unweighted stored-basis logical-weight adjoints separately in
owner order. Weight adjoints use only present base-plane coefficient order;
pruned tiles have no code moments and cannot be resurrected. These arrays do not
authenticate the objective, data, teacher, basis transform or complete owner uses.

Apply each frozen window's weight in f64 and narrow with finite checks exactly
once to each gradient array. P updates scales using the shared native numerical
rules, including positive zero and exact declared precision. V decodes the post-P
present logical weights transiently, applies common AdamW with separate compact
code moments, ranks active units by squared proposal movement descending with
logical-index tie break, selects ceil(fraction * active units), and invokes the
shared native solver in rank order. Dense units have width1; S34 units width4 and
require row columns divisible by4. Use per-owner relative squared-change budget
ratio^2 * max(post-P decoded norm squared, f32::EPSILON). No global-model budget
or global multi-plane S34 optimum is implied. Reject nonfinite raw/corrected
moments, proposals, decoded values and narrowed scales. Zero-adjoint owners still
receive declared optimizer/decay updates. No latent dense weights survive a step.

Preflight all owners, input lengths/finite values, schedule and logical caps before
candidate work. Stage every owner's hard tensor, both moment sets and cursor;
commit only after all numerical work and optional borrowed read-only staging
callback succeed. Error/unwind preserves old state. External effects and packed
graph resources remain the caller's obligation. Format-owned checked trit
replacement validates lengths and complete canonical per-plane codec structure
without allocating encoded model bytes, and never mutates on failure.

Let T be decoded coefficient bytes, I compact auxiliary bytes, S stored scales,
A present base-plane coordinates, U=A/unit_width and C columns, summed by owner.
State payload is T+I+12S+8A. Conservative logical update workspace is
2T+I+20S+20A+sizeof(rank_entry)*U+4C, excluding metadata/allocator capacity, caller
gradients and external graphs. It includes private candidate codes/index/scales,
both moment candidates, transient decoded/proposal/weighted arrays and row scratch.
This is neither physical memory evidence nor a production out-of-core adapter.
Large models may fail admission until paged/device state exists.

Use distinct TNPV version1 checkpoints: magic4/version1/planID32/exact-parent32/
completed-u64/owner-count-u64; each owner has trit-count-u64 and i8 trits,
scale-count-u64 and exact declared-precision little-endian scales, f32 scale m/v,
code-count-u64 and f32 code m/v. Append BLAKE3 of the body. Parent binding uses
domain `tritium.native-pv.parent.v1\0`, actual AlternatingPv planID and ADR0114's
exact-width per-owner layout/count/code/scale framing. Require actual original
parent tensors and same plan to resume. Check exact bytes/caps/checksum/identity,
cursor/counts, canonical codes/scales and finite/corrected moments.
Variance moments must be nonnegative and must not encode negative zero; both
bias-corrected moment arrays must remain finite at a nonzero cursor. Zero-step
state must equal the exact initial parent and positive-zero moments. Serialization
has its separate exact byte cap. Checkpoint integrity is not numerical replay.

Preserve TNSR/TNSJ/TNSB and legacy TPV1/TPVB1 behavior and existing scale-only
admission. Native alternating journals, numerical replay, evidence lifecycle and
child publication, packed/Python consumer integration, objective/data/teacher
custody, blockwise/paged fitting and independent model/hardware gates remain owed.
Do not let scale-only publication or public Python admission claim this profile.
Test actual native laws/codecs/bases/allocations/transports, uniform legacy parity,
actual code movement, sparse structure, compact/pruned state, exact restart,
caps, corruption, all-owner rollback and staging refusal/unwind. Rollback removes
this additive session/reader; it does not rewrite prior evidence or artifacts.
