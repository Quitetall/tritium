"""Release scope: the backend families and browser engines this release must prove.

This module is the single source of truth for the release scope. The training-backend
and training-performance verifiers, their qualify scripts, the gate policy in
`release-evidence-status.py` and, through it, `qualify-independent-review.py` all read it.

ADR 0178 (decided 2026-11-19) scopes v1.1 to the CPU reference path plus CUDA and
defers ROCm, Metal, native wgpu, WASI/WASM, MCU and browser WebGPU training. Deferred
backends keep their code, CI jobs and verifiers; they stop being release-blocking.

Bringing a deferred backend back (ADR 0178 D4) is one edit here, plus the ADR that
authorizes it: add the family to DECLARED_FAMILIES, or set DECLARED_ENGINES to
BROWSER_ENGINES for the browser lane. Receipts with schema v2 record the scope they
were produced under (`scope_record()`), so a receipt produced under the old scope stops
satisfying the new one, while v1 receipts keep the seven-family meaning their schema
string always had.
"""

from __future__ import annotations

from typing import Any


# The decision that sets this scope. Reports show deferred lanes as
# "deferred (ADR 0178)", and v2 receipts record it.
DECISION = "ADR 0178"

# Every backend family a backend or performance receipt can carry, in frozen receipt
# order. CPU comes first: it is the conformance oracle and the performance reference.
BACKEND_FAMILIES = ("cpu", "cuda", "rocm", "metal", "wgpu", "wasi", "mcu")

# The families this release declares and must prove, in BACKEND_FAMILIES order.
DECLARED_FAMILIES = ("cpu", "cuda")

# Every engine a `browser-conformance` receipt carries, in frozen receipt order.
BROWSER_ENGINES = ("chrome", "firefox", "safari")

# The browser engines this release must prove. Empty: browser WebGPU training is
# deferred, so no gate requires `browser-conformance`. The browser receipt schema has
# no scoped form yet, so the lane returns whole (all three engines) or not at all.
DECLARED_ENGINES: tuple[str, ...] = ()

DEFERRED_FAMILIES = tuple(
    family for family in BACKEND_FAMILIES if family not in DECLARED_FAMILIES
)
DEFERRED_ENGINES = tuple(
    engine for engine in BROWSER_ENGINES if engine not in DECLARED_ENGINES
)


class ReleaseScopeError(ValueError):
    """The declared release scope is malformed."""


def check_scope(
    families: tuple[str, ...] = DECLARED_FAMILIES,
    engines: tuple[str, ...] = DECLARED_ENGINES,
) -> None:
    """Fail closed unless the scope is one the verifiers can enforce."""

    if (
        not families
        or families[0] != "cpu"
        or len(set(families)) != len(families)
        or tuple(family for family in BACKEND_FAMILIES if family in families) != families
    ):
        raise ReleaseScopeError(
            "declared families must be unique, CPU first, in BACKEND_FAMILIES order"
        )
    if engines not in ((), BROWSER_ENGINES):
        raise ReleaseScopeError(
            "browser engines return all together until a scoped browser receipt "
            "schema exists"
        )


check_scope()


def scope_record() -> dict[str, Any]:
    """The `scope` object a v2 backend or performance receipt must carry."""

    return {
        "decision": DECISION,
        "families": list(DECLARED_FAMILIES),
        "deferred_families": list(DEFERRED_FAMILIES),
    }
