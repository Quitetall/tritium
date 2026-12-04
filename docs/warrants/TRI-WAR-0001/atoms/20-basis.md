---
schema: oh.war/atom/v1
warrant_uuid: 01a069a5-130f-7dc3-871d-66123b48dad8
role: basis
jurisdiction: authored
order: 20
classification: internal
---

# Basis

## Governing sources

- `docs/sas/Tritium_Software_Architecture_Specification.md`;
- `adr/0028-salt-v2-additive-ternarization.md`;
- `adr/0033-v11-full-public-release.md`;
- `adr/0035-frontier-methods-integration.md`;
- `adr/0040-august-frontier-intake.md`;
- `plans/0043-salt-v2-sota-campaign.md`;
- `plans/0054-frontier-methods-integration.md`.

## Initial implementation observations

- Tritium source basis: `0aded98c4add63d0e97cb70ce4ee406c426264b6`.
- BLUT committed basis: `b7936f1175f918f5294ddf8668abde1d962e1bfd`.
- OpenWarrant committed basis: `8e827e43de7d763bcae8d6a937ddaceaeae4bfa8`.
- BLUT and OpenWarrant had unrelated uncommitted work when this draft was written;
  only committed bases above govern integration assumptions.
- Existing SALT V2, PyTorch, receipt, format, runtime, and backend seams must be
  reused rather than replaced wholesale.

## Unknowns

- Frontier method winners remain unknown until matched ablation.
- GPU fitting speedup and out-of-core limits remain unknown until physical runs.
- vLLM and llama.cpp integration performance remains unknown.
- Hardware cells without physical receipts remain unknown.
