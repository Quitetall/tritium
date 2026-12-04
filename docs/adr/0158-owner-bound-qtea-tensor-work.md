# Bind QTEA tensor work to its owner and the complete logical fit/export scope

Status: **PROPOSED implementation candidate**,2026-10-24. Continues ADR0154–0157;
not human acceptance, registered solver availability or qualification.

Place a checked `QteaTensorWorkPlan` in the synthesis crate between the numerical
input plan and a future frontier adapter. It binds campaign source, canonical
tensor owner/name/index and original-storage digest to the already checked actual
weights/full-Gram/recipe identity. This prevents a mathematically identical or
renamed tensor from silently reusing another owner's work record. The campaign
source ID and numerical Gram's source-model digest remain separate identities.
Binding a caller's source assertion does not authenticate it.

## Interface and accounting

The plan owns the borrowed numerical plan and borrows the owner name immutably. Its constructor
validates origin, codec limits/ledger and a caller's combined logical-byte ceiling
before fitting or sink access. It performs no new input scan, tensor copy or fit.
Use the native `required_work_bytes` and format-owned byte planner, not duplicated
fitting/wire-size formulas.

Account original borrowed f32 weights and full f64 Gram values, native fit work,
the encoded buffer's explicit capacity ceiling and column validation bytes.
Native work already includes retained fitted state, so do not count it twice at
export overlap. This deliberately conservative sum is a **logical arrays/work
bound**, not allocator overhead, stack/handle size, caller sink buffers, full-process/model/cache RAM,
physical RSS, runtime staging, GPU fit or machine evidence. Large caller codec
ceilings intentionally increase this bound; callers may choose tighter ceilings.
The native/codec modules retain their own allocation/cap checks.

`fit_to` consumes the exact plan, runs the existing native fitter, exports actual
bytes, verifies metadata and ledger against the plan, drops fitted state, computes
the generic `ContentId` of the complete bytes, then writes. Return a work result
only after successful writer completion. Keep input work ID, full-file ID and
wire-trailer checksum distinct. A partial writer failure returns no result; it may
leave partial unpublished sink bytes. Generic Write success is not durable storage,
independent receiver acceptance, publication or a resumable/refined child.

Operational caps are not mathematical input identity. Changing a source assertion,
owner/index/raw-storage digest, actual weights/Gram/source or recipe changes work
identity; changing only sufficient caps does not. A zero-residual profile retains
the residual-bearing representation/claim boundary.

The input work ID is the existing generic `ContentId` hash of these concatenated
bytes: `tritium qtea tensor work input v1\0`, campaign source32, owner UTF8 length
as little-endian u64, exact owner UTF8, source ordinal as little-endian u32,
original-storage digest32, numerical input-plan digest32. Names are nonempty,
at most4096 UTF8 bytes, contain no control characters and are not normalized.
Canonical ownership/alias resolution and the storage digest's declared semantics
belong to the bound source contract; this interface neither invents that contract
nor verifies original checkpoint bytes from a caller-provided digest alone.

## Integration and verification

Use the same public plan/write path in synthesis tests and a bounded native
conformance example; replay its cold-reader CPU observations through the separate
Python checker. Compare actual bytes and output identities against direct native
fit/export. Test full logical cap boundaries, arithmetic overflow, invalid origin,
codec limits before fitting, changed bindings, safe Debug, numerical failure and
partial/Interrupted writers. The successful result contains actual metadata and
identities, not a self-approved qualification or fabricated machine estimate.

This is useful tensor-work execution below registry admission, analogous to the
already public numerical fitter. It does not implement FrontierSolver, construct
an installable descriptor, register an alternate ID, change the unavailable QTEA
catalog entry or claim that descriptor/stage/machine checks have been supplied.
The later full frontier adapter must validate those checks and complete estimates
before calling this plan. Model capture/loader, quality, physical-byte, security,
performance and release/human gates remain independent.

Rollback removes the additive work-plan/writer interface and its conformance
producer; it changes no QTEA wire bytes, stored inputs, SALT format, existing
numerical recipe, frozen gate or published model. We reject duplicating the
fitter/codec in the synthesis crate and reject enabling a placeholder registry
entry just to make a research writer callable.

The existing local replay runner gains an explicit optional producer selection,
`tritium-cpu` (unchanged default) or `tritium-salt` (the work-plan writer). Unknown
producers refuse instead of falling back. Both emit the same bounded eight-case,
24-observation corpus and use the same separate Python reference protocol; no
shared expected-output implementation is imported into that reference. Replay
each producer independently and compare their actual binary bytes/observations.
