# Bind QTEA tensor execution to an exact experimental frontier admission

Status: **PROPOSED implementation candidate**,2026-10-24. Continues ADR0158; no
human acceptance, builtin availability, Registered/Certified promotion or release.

Add an execution admission seam to the real owner-bound work plan, rather than
duplicating its fitter/writer or pretending that registry shape admission alone
prices exact inputs. It consumes an existing opaque registry plan, portable stage
request and independently supplied expected plan ID, checks them before fitting
or sink access, then retains their immutable content IDs and admitted estimate through the
actual native write. This is useful admitted experimental tensor work; it creates
no solver descriptor, installer or alternate identity. The catalog stays unchanged.

## Admission contract

- Only the existing reserved `qtea-salient-residual.v1` identity, QTEA family,
  current ABI and **Experimental** trust are accepted. Registered/Certified
  claims refuse until the separate complete builtin/capture/conformance work is
  supplied. No `FrontierSolver` implementation or descriptor factory is exposed.
- Require caller's expected ID to equal the opaque plan's complete content ID.
  Preserve existing request/plan validation, then require Fit stage, actual
  numerical shape, exact campaign source and owner-bound numerical input ID.
  Owner/index/raw-storage/numerical/recipe changes cannot reuse admission.
- V1 portable stage requests bind descriptor/request/estimate values, **not**
  machine/evidence IDs. Do not claim otherwise or silently change that wire
  contract. The explicit expected plan ID closes accidental substitution of a
  different machine/evidence admission; it is a caller selection assertion,
  not authenticated authorship. Current registry and V1 schemas remain unchanged.
- Check known required declared scope against the admitted estimate: host bytes
  at least the work plan's total logical array/work bound, transient bytes at
  least native fit + encoded capacity + column flags, artifact bytes at least
  the format-owned serialized ledger. The native bound already includes retained
  fitted state. Refuse underestimate/overflow before execution.
- These are conservative logical-reservation requirements, not physical peaks.
  Do not invent disk use for a generic memory/stream sink, resident model memory,
  VRAM, duration or runtime latency. Those dimensions, allocator/metadata/sink/
  other-model state and machine evidence remain caller scope; existing registry
  budget/completeness checks still apply. No measurement or source custody is
  authenticated by this interface.

## Execution and result

An opaque admitted work value consumes the exact checked work plan and calls its
existing `fit_to`. No new math, fallback, output mutation policy or wire encoding.
Failed admission or fit/export never touches the writer; a partial failed write
may leave unpublished sink bytes but returns no completed result/receipt.
The caller must supply a private unpublished sink; generic Write cannot enforce
sink privacy, durable storage or successful publication.

Return actual work result, request ID, selected plan ID and its machine/evidence
estimate. Keep wire trailer, complete-file tensor ID and admitted stage output ID
separate. The latter is generic `ContentId` over namespace
`tritium frontier admitted qtea tensor output v1\0`, then request ID, plan ID,
machine ID, evidence ID, work input ID and actual full-file tensor ID (32bytes each).
Thus different lawful machine/evidence selections have different stage outputs
even when raw tensor bytes agree.

Completed Fit-stage receipt construction is explicit and accepts caller-observed
resources; it never invents measurements. Require the exact original request and
at least the known raw serialized artifact length, then use existing receipt and
request validators. Measured RAM is not forced above the conservative reservation
bound. A completed Experimental stage is not independent qualification, original
checkpoint authentication, a model artifact, refined child or human approval.

## Verification and rollback

Exercise public work-plan admission/execution through real registry tokens with
clearly synthetic planning-only fixtures (no hardware claims), actual native
fit/write/cold CPU output and separate Python replay. Change descriptors/trust,
stage, shape, source, input, expected admission/machine evidence and each known
resource floor; refuse before writer calls. Exercise failed/partial writers,
receipt mismatch/underreported artifact bytes and exact output-ID framing.
Keep the existing SALT path and unavailable QTEA catalog tests unchanged.

Rollback removes additive admission/result/error interfaces and conformance use;
it migrates no existing V1 request, QTEA/SALT wire bytes, stored work, source IDs,
frozen gate or published model. We reject making the builtin look available just
to obtain a candidate descriptor, and reject treating supplied resource IDs or
an Experimental completed receipt as independently accepted evidence.
