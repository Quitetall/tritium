# Refuse nonfinite shared device SwiGLU results before publication

Status: **PROPOSED implementation candidate**, 2026-10-26. Hardens ADR0073's
optional shared-tensor region, not numerical-policy default activation or release
qualification. ADR0174's separate packed-QTEA region remains unchanged.

A physical1x1 identity-weight reproduction showed NaN input returning `Ok(true)`
and publishing NaN. Repeated cold calls and explicit synchronization reproduced
it; valid calls before/after were identical. A second physical case showed finite
input overflowing during SiLU multiplication while a pruned down-projection
masked it into finite output. Missing numeric admission/publication checks, not
cache contamination or readback ordering, caused these observations.

Clarify the optional `TensorSwiGlu` success domain: a selected region accepts
finite inputs and must refuse nonfinite computed intermediate/results without
changing caller output. Disabled/unsupported returns false unchanged, as before.
Validate enabled CUDA inputs before workspace allocation/upload. Track invalid
gate/up/activated values on device, and scan basis-transformed inputs/products
before a sparse/pruned projection could mask them. Check private status and final
finite readback before output copy. An error never becomes fallback.

Reuse one private four-byte device flag in the existing geometry-keyed workspace,
reset each call; the host status read is four bytes. Numeric refusals may dirty
private workspace but cannot publish output or persist into a valid retry. A
driver/context failure remains an error, not a promised recovery or device reset.
Scratch diagnostics report geometry/capacities rather than private activation values.
Existing scratch remains outside the weight-only budget, not newly admitted
physical memory. Do not claim full workspace/model admission or bounded process
peak; that separate contract is still owed. No weights or graph state are mutated.

Keep finite arithmetic, existing kernel rounding, basis order, enabled backend
identity and opt-in/default selection unchanged. This changes invalid-domain
behavior from possible successful NaN/Inf propagation to explicit refusal.
Callers using NaN/Inf as probe data must handle errors. It does not qualify ordinary
host fallback or other backend operations as finite-safe. No frozen numerical
tolerance, weight gate, empirical receipt or human authority is weakened/promoted.

Verify both original red reproductions, basis overflow masked by pruned matrices,
finite overflow at activation/output, unchanged sentinel output, default decline,
foreign handles/shape/empty behavior and valid retries after errors. Re-run existing
full physical dense/additive/rotated/compact/mixed fixtures with their unchanged
bounds and actual NN dispatch. Remove temporary diagnostic code, retain red/green
evidence, run normal gates/hooks and preserve source/device/run identities. Rollback
restores prior invalid-domain behavior only and must not be represented as release
clearance. No large/pretrained/cloud campaign, global routing or device reset is
authorized by this change; independent release/security/physical gates remain open.
