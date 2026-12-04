# Install the real CPU QTEA tensor fitter at Experimental trust only

Status: **PROPOSED implementation candidate**,2026-10-24. Continues ADR0159;
not Registered/Certified promotion, model-runtime support or release acceptance.

The native mathematical fitter, owner-bound bounded writer, exact experimental
admission and separately executed wire/CPU conformance now exist. Add the missing
concrete adapter with explicit caller-owned resource estimation, and exercise that
adapter through the real registry and native writer before updating its catalog
entry. Expose the working tensor fitter at explicit research maturity while
keeping model-runtime support and qualification separate from fitting availability.

## Contract and scope

Use the existing `qtea-salient-residual.v1` identity and ABI1; no alternate ID.
`QteaReferenceAdapter` supplies a fixed **Experimental** descriptor.
`with_resource_estimator` creates a real `FrontierSolver` planning implementation
which delegates complete estimates to its caller. It never probes or invents
hardware, duration or memory measurements. Executing an admitted tensor verifies
the exact adapter descriptor, then delegates to ADR0159's checked admission and
actual native fit/write. Do not re-estimate or silently replan during execution.

The catalog changes this one entry from Unavailable to Available(Experimental),
with an installable descriptor matching the actual adapter. This means **native
CPU tensor planning/fitting/writing**, not full model import, capture, loading,
serving, autograd, GPU execution, checkpoint authenticity, quality or performance.
`SolverRegistry::new` remains empty. Users must explicitly install the adapter and
name its ID in an experimental profile. Existing minimum-Registered and Certified
profiles refuse it; the execution path still rejects higher-trust descriptors.
No stable/certified profile, threshold, frozen release gate or human authorization
is upgraded or bypassed by this availability metadata.

This is the next implementation step beyond ADR0159's deliberately installer-free
research executor, not a retroactive change to that commit's evidence. The earlier
unavailable-catalog assertions are replaced with stronger assertions that the real
factory/descriptor/estimator/execution agree and cannot claim a higher tier. Real
model capture/loader and all physical/model/security gates remain separately open.
The numerical policy is the existing scalar-f32, full-Gram, declared-damping,
SPD-only CPU reference policy, including its explicit refusals. It is not full
author-GPU/LAPACK equivalence. A zero-residual recipe is still residual-bearing.

## Verification, migration and rollback

Use the actual adapter in the bounded conformance producer instead of a synthetic
solver implementation. Retain only a synthetic resource-estimator fixture,
clearly not real machine evidence. Check registry installation, descriptor equality,
minimum-trust refusal, exact estimator forwarding/failure, no estimator call during
fit, native bytes/identities, all ADR0159 refusals and partial writes. Execute both
producers against the separate Python reference and replay full Salt/lint/package
and normal push gates on the exact commit before claiming implementation success.

Consumers matching catalog availability must handle QTEA as Available at the lower
Experimental tier rather than assuming every available builtin is Registered.
No existing schema or stored wire/recipe/input/output ID migrates. Rollback removes
the additive adapter/factory and restores only this catalog entry to Unavailable;
existing standalone numerical/work readers remain usable. Neither forward change
nor rollback activates a public release or authenticates caller evidence.
