"""Bind source-tree pytest runs to this checkout's Python package.

The repository also builds and installs ``pytritium`` wheels.  A global
wheel on ``sys.path`` must never make source tests pass against stale Python
modules or a different native extension.
"""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import sys

import pytest


SOURCE_ROOT = (Path(__file__).resolve().parents[1] / "python").resolve()
PACKAGE_ROOT = (SOURCE_ROOT / "tritium").resolve()
INSTALLED_WHEEL_ONLY = frozenset({
    "test_hf_lifecycle_receipt.py",
    "test_hf_candidate_provenance.py",
    "test_tutorial_qat.py",
    "test_tutorial_candidate_provenance.py",
    "test_observability_candidate_provenance.py",
    "test_estimator_candidate_provenance.py",
    "test_hf_distributed_candidate_provenance.py",
})


# Fresh-process import tests whose failure text is truncated by pytest, so the
# runtest hook below cannot recognise the missing extension in them.
NEEDS_EXTENSION = frozenset({"test_package_import.py"})


def _bind_source_package() -> None:
    source = str(SOURCE_ROOT)
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != SOURCE_ROOT]
    sys.path.insert(0, source)


def pytest_sessionstart(session) -> None:  # type: ignore[no-untyped-def]
    del session
    if os.environ.get("TRITIUM_TEST_INSTALLED_WHEEL") == "1":
        if not _installed_distribution_owns_source():
            raise RuntimeError(
                "installed-wheel pytest mode requires tritium to be owned by the "
                "installed pytritium distribution"
            )
        return
    _bind_source_package()
    if not _extension_available():
        # Pure-Python CI lane (no maturin build): extension-dependent modules
        # are skipped at collection, see pytest_make_collect_report below.
        # TRITIUM_REQUIRE_EXTENSION=1 turns this back into a hard error.
        if os.environ.get("TRITIUM_REQUIRE_EXTENSION") == "1":
            raise RuntimeError("TRITIUM_REQUIRE_EXTENSION=1 but tritium._tritium is not importable")
        return
    import tritium

    origin = Path(tritium.__file__).resolve().parent
    try:
        origin.relative_to(PACKAGE_ROOT)
    except ValueError as error:
        raise RuntimeError(
            "source pytest imported a non-checkout tritium package: "
            f"{origin}; expected below {PACKAGE_ROOT}"
        ) from error


def _extension_available() -> bool:
    """Return whether the compiled ``tritium._tritium`` extension imports."""

    try:
        import tritium  # noqa: F401
        import tritium._tritium  # noqa: F401
    except ImportError as error:
        if "tritium" in (getattr(error, "name", None) or "") or "_tritium" in str(error):
            for name in [m for m in sys.modules if m == "tritium" or m.startswith("tritium.")]:
                del sys.modules[name]
            return False
        raise
    return True


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):  # type: ignore[no-untyped-def]
    """Skip (not fail) modules whose import needs the unbuilt extension."""

    outcome = yield
    report = outcome.get_result()
    if not report.failed or os.environ.get("TRITIUM_REQUIRE_EXTENSION") == "1":
        return
    if not isinstance(collector, pytest.Module) or _extension_available():
        return
    text = str(report.longrepr)
    if "tritium" in text and ("ModuleNotFoundError" in text or "ImportError" in text):
        report.outcome = "skipped"
        report.longrepr = (
            str(collector.path),
            0,
            "Skipped: requires the compiled tritium extension (not built in this lane)",
        )


_MISSING_EXTENSION = "No module named 'tritium._tritium'"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):  # type: ignore[no-untyped-def]
    """Skip tests that fail only because the unbuilt extension is missing.

    Covers in-test imports and fresh-process (subprocess) imports whose stderr
    is quoted in the assertion message.
    """

    outcome = yield
    report = outcome.get_result()
    if not report.failed or call.excinfo is None:
        return
    if os.environ.get("TRITIUM_REQUIRE_EXTENSION") == "1":
        return
    if _MISSING_EXTENSION in str(call.excinfo.getrepr()) and not _extension_available():
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.reportinfo()[1] or 0,
            "Skipped: requires the compiled tritium extension (not built in this lane)",
        )


def _installed_distribution_owns_source() -> bool:
    """Return whether pytest is running against an installed wheel.

    Lifecycle and tutorial receipt tests intentionally prove wheel ownership.
    Source-tree pytest must not silently run them against a global/stale wheel,
    but installed-wheel lanes still collect and execute them normally.
    """

    try:
        distribution = importlib.metadata.distribution("pytritium")
        import tritium
    except (importlib.metadata.PackageNotFoundError, ImportError):
        return False
    if distribution.files is None:
        return False
    module = Path(tritium.__file__).resolve(strict=True)
    owned = {distribution.locate_file(item).resolve() for item in distribution.files}
    return module in owned


def pytest_collection_modifyitems(config, items) -> None:  # type: ignore[no-untyped-def]
    del config
    if not _extension_available() and os.environ.get("TRITIUM_REQUIRE_EXTENSION") != "1":
        no_extension = pytest.mark.skip(
            reason="requires the compiled tritium extension (not built in this lane)"
        )
        for item in items:
            if Path(str(item.fspath)).name in NEEDS_EXTENSION:
                item.add_marker(no_extension)
    if _installed_distribution_owns_source():
        return
    skip = pytest.mark.skip(
        reason="requires installed pytritium wheel; run wheel qualification lane"
    )
    for item in items:
        if Path(str(item.fspath)).name in INSTALLED_WHEEL_ONLY:
            item.add_marker(skip)
