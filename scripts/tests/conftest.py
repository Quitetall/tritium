"""Skip script tests that need the compiled ``tritium._tritium`` extension.

The extension-backed jobs (compatibility-matrix, wheels.yml) run these files
through ``unittest`` against a built wheel.  The CPU-only pytest lane has no
extension, so they are ignored there instead of failing.  Set
``TRITIUM_REQUIRE_EXTENSION=1`` to run them (and fail) regardless.
"""

from __future__ import annotations

import importlib.util
import os

NEEDS_EXTENSION = frozenset({
    "test_ptq_parallelism.py",
    "test_qualify_torch_dispatch_overhead.py",
    "test_qualify_stage7_recipe_freeze.py",
})


def _extension_available() -> bool:
    try:
        return importlib.util.find_spec("tritium._tritium") is not None
    except ImportError:
        return False


# Ignored at collection (not collected, so not counted): these import or call
# the extension during import/setup.
collect_ignore = (
    []
    if os.environ.get("TRITIUM_REQUIRE_EXTENSION") == "1" or _extension_available()
    else sorted(NEEDS_EXTENSION)
)
