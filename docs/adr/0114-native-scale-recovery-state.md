# Native scale recovery state and exact checkpoints

Status: **PROPOSED implementation candidate**, 2026-10-22. Extends ADR0113;
neither algorithm qualification nor release authorization.

Implement a CPU scale-only numerical session in the common Rust PV module over
all explicitly selected owners, in plan order. Consume actual stored-scale
gradients (not logical weight gradients), apply the declared window weight in
f64 then check f32 conversion, and use the existing AdamW implementation. Reject
nonfinite raw and f32 bias-corrected moments, including finite stored variance
whose division by bias correction overflows and silently hides an update. This
native guard does not change legacy PV equations/checkpoints/failure policy. Project
scales to nonnegative values, round once to their declared precision and reject
overflow/invalid derived tied scales. This native profile permits exact positive
zero even on active codes; it does not reinterpret the legacy PV positive-floor
profile or its identities. Commit all owners and the schedule cursor atomically;
failed updates preserve the last good state. Do not duplicate ternary coefficients
or allocate dense/code optimizer masters during an update. Keep layout, counts,
codec, basis, law and transport unchanged. Alternating PV is explicitly rejected
until its native adapter exists; do not route through legacy f16 Free group state.

Use a distinct TNSR version1 scale-only checkpoint: magic4, version1, plan ID32,
exact parent-state binding32, completed-update u64, owner-count u64; in plan order,
each owner has scale-count u64, exact declared-precision little-endian scale bits,
then f32 little-endian first and second Adam moments. Append BLAKE3 of the body.
The plan supplies names, recipe, schedule and all bounds. Resume requires those
same explicit parent tensors, whose codes/counts/geometry remain frozen. Bind
them using BLAKE3 domain `tritium.native-scale.parent.v1\0`, plan ID, and per owner:
exact-width layout fields, plane-count byte, u64-length-framed count bytes
(empty for uniform), u64 trit count and i8 coefficients, u64 scale count and f32
scale bits. Layout encoding in field order is rows/cols u64, tile/group u16,
max-planes u8, allocation Uniform/PerTile tags0/1, codec D2/B3/S34 tags0/1/2,
anchor Group/Row/Tensor/Channel tags0/1/2/3, relation Free tag0 or Tied tag1 with
u32 numerator/denominator, precision F16/Bf16/F32 tags0/1/2, basis Identity tag0
or Hadamard tag1 with u32 block or SignedRht tag2 with u32 block/u64 seed/domain,
and transport Raw tag0 or JointHuffman tag1 with u32 block. Integers are little
endian, tags u8, unknown variants rejected. Do not round u64 seeds through JSON
numbers. This private exact-state binding is not a ModelId, source admission
or quality verdict. Check exact lengths, checksum, identities and limits before
optimizer allocation; reject invalid moments/scales/cursors and mutated zero-step
state. Legacy TPV1/TPVB1 bytes and semantics remain unchanged.

Report logical payload and update-workspace ledgers, excluding metadata,
allocator capacity, caller gradients, graph/activation storage and process RSS.
Checkpoint serialization has its separate explicit byte limit. This session does
not admit parent custody, compute owner adjoints, authenticate objectives, replay
gradients, emit completion evidence or publish a child package. Those integrations
remain required before enabling public native refinement. Rollback rejects TNSR
and removes the additive API; it never rewrites existing checkpoints or evidence.
