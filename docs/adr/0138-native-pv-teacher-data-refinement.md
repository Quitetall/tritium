# P/V through the shared teacher/data refinement facade

Status: **PROPOSED implementation candidate**, 2026-10-23. Continues ADR0126,
ADR0136–0137; not objective authentication, independent quality or release approval.

Extend NativeRefinementConfig and the existing native tritium.torch.refine path
to actual AlternatingPv plans. Select the validator, eager trainer and durable
bundle class from the exact single Rust recipe discriminant; never infer a
profile from filenames or catch a failed P/V admission and fall back to scale.
Keep ScaleOnly and legacy behavior, objective/window IDs and numerical rules.

Reuse one orchestration implementation: actual original teacher/source digest and
parent tuple, immutable config/owner order, typed bounded input snapshots, exact
ordered/disjoint train/validation identities, mutation checks and finite/masked KD.
Do not add an optimizer, dense selected master, synthetic gradient or alternate
P/V algorithm. The existing native P/V trainer performs actual packed backward,
common atomic updates, recording, strict bundle replay and typed child publication.

Resume must use NativePvResumeBundle for AlternatingPv and NativeScaleResumeBundle
for ScaleOnly with the exact frozen plan and a fresh owned journal. Scheduled
saves expose only the actual profile's frozen descriptor. Validate/check skipped
prefix window identities without redoing old updates; compare the final candidate
against the ORIGINAL parent on the same held-out snapshots, not against the
resumed state. Preserve callback failure, saved bundles, source flags/data and
owned-only cleanup semantics. No automatic checkpoint pruning or best-cursor
rollback under a different plan.

Keep the exact existing held-out aggregate non-regression guard: reject nonfinite
values or candidate loss greater than predecessor loss before publication. Do not
weaken it to admit discrete-code updates. A configured code step may legitimately
produce no hard-code change; tests must also demonstrate a declared recipe with
real code movement and observed retention. Returning an alternating-pv child with
unqualified flags is numerical/source consistency, not SOTA, official-source,
objective/data/teacher attestation, physical performance or independent quality.

Verify installed clean-source public refine against the manual P/V trainer, exact
recorded restart/publication, changed codes, multiple/tied owners and tiny HF,
mask/teacher/input/path/cap/wrong-family refusal, held-out rejection and unchanged
scale/legacy suites. Preserve raw validation observations and actual recipe in
the child. Rollback rejects this additional native recipe at the facade without
rewriting prior artifacts, changing old objective IDs or weakening release gates.
