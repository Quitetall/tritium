# Run explicit QTEA file campaigns through shared inspect-then-execute orchestration

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0169;
not original-source/capture authentication, physical admission or release acceptance.

Add a bounded decoder for InputGram's existing SIG2/version2 canonical bytes in
the owning curvature module, with caller-selected expected digest and positive
decoded-value capacity. Preserve the existing byte/digest grammar, source IDs,
sample counts and traces exactly; reject noncanonical/truncated/trailing/nonfinite
data, inconsistent dimensions/counts and oversize allocation. Decoding verifies
data identity, not how a Gram was collected, a PSD/SPD proof or source custody.
Do not reconstruct a Gram from synthetic activations or invent sample provenance.

Add one shared Rust file-campaign module above the observed-source model builder.
An explicitly experimental request specifies original-only QuantPlan, model
profile, campaign/run IDs, complete canonical matrix-owner recipes, curvature
inputs, frontier profile, caller-provided machine/estimate IDs and resource vectors,
and positive original/curvature/model/work/output limits. Keep paths outside the
content request; require exact shard/asset/curvature inventories. Reuse existing
regular-file bounded reads and actual calibration-cache replay. Only explicit
native Grams or Full/Matmul/input-only calibration are supported; no embedding
identity fallback, gathered-Fisher relabelling, hidden search or trust promotion.

Inspection reads actual original bytes and one curvature input at a time, uses
the existing owner-work preparation and registry admission checks, and returns
bounded unqualified planning data with request/source/work/selected-plan/request
identities and logical bounds. No fitter, spool/output publication or physical
measurement is produced. Caller resource estimates remain assertions, not verified
inventory or measured peaks. Reject unknown/fallback/automatic solver policy.

Execution requires the selected inspection data as an explicit separate input.
Reobserve originals, reload curvature, rebuild the opaque Experimental admission
through the existing registry and compare request/source/work/plan identities.
Never deserialize an opaque admission token or treat a received planning report
as independent authority. Use the unchanged exact admission, fit and unqualified
candidate-publication transaction; failed private spools are not successful models.
Final source revalidation and actual package checks still precede success.

CLI and Python adapters call this same module, rather than duplicate numerical,
source, budget, identity or filesystem-publication policy. Keep existing SALT
conversion/refinement routes unchanged. New file/text requests and reports are
explicitly versioned, strict and bounded; their scope remains unqualified even
when all software checks pass. No new real-model/cloud campaign is authorized.

Verify native canonical round trips and hostile encodings; actual tiny standard
and hybrid source/cache/Gram inspection-to-fit/publication/cold-load flows; exact
inventory, context, caps and stale-selection refusals; no inspection output writes;
ordinary-file/FIFO and no-overwrite behavior; and CLI/Python equivalence at the
shared seam. Existing work/package IDs must remain stable. Rollback removes only
the additive file orchestration/decoder/frontends; it does not reinterpret existing
carriers, loosen frozen gates or grant qualification to imported curvature.
