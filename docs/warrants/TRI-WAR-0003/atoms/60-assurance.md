---
schema: oh.war/atom/v1
warrant_uuid: 01a069ab-b607-78e0-a19e-7d08cba05136
role: assurance
jurisdiction: authored
order: 60
classification: internal
---

# Assurance

Assurance level is `controlled`. Structural compilation is necessary but cannot
authorize or resolve this Warrant.

## Acceptance Obligations

### OBL-001 — one SAS and bounded Warrants encode agreed decisions
- **scope:** Tritium SAS, TRI-WAR-0001, TRI-WAR-0002, namespace, requirements,
  objectives, scope boundaries, and current unknowns.
- **evidence:** OpenWarrant structural validation plus semantic comparison against
  the approved architecture plan and existing Tritium ADRs.

### OBL-002 — generated projections reproduce exactly
- **scope:** both WAR Markdown/JSON views and corpus/ADR/Warrant status projections.
- **evidence:** fresh compilation followed by `war check --generated` with zero
  drift errors, plus a planted hand-edit rejected by the same check.

### OBL-003 — record receives independent review
- **scope:** committed authored atoms, generated projections, SAS digest, and
  OpenWarrant configuration.
- **evidence:** reviewer unable to modify subject artifacts reports against exact
  commit and identifies any mismatch between plan, sources, and generated views.

## Gate Adequacy

**Adversarial question:** could structurally valid records still misstate user
decisions, imply acceptance, or hide missing independent evidence?

Yes. Compiler checks syntax and internal references, not semantic fidelity. Record
therefore labels SAS proposed, Warrants draft, independence insufficient, and all
implementation/qualification obligations open. Independent semantic review remains
required.

- **outcome:** counterexample_found, gate_strengthened

**Executed attacks:**

- changed TRI-WAR-0003's generated Markdown heading in isolated copy
  `/tmp/tritium-war-drift.vMMvK3`; `war check --generated` exited 2 with
  `ERROR generated.drift` naming that exact file.

## Residual Risk

- OpenWarrant Preflight is not implemented upstream.
- Bound-atom Source Holder/classification checks remain upstream limitations.
- Local tool invocation uses an OpenWarrant source checkout until `war` is installed.
