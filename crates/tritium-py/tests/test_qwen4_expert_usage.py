"""CPU tests of ``scripts/qwen4-expert-usage.py`` (skew metrics and the third-plane plan)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "qwen4-expert-usage.py"


def _module():
    spec = importlib.util.spec_from_file_location("qwen4_expert_usage_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_skew_metrics():
    usage = _module()
    uniform = usage.skew([10] * 8)
    assert uniform["gini"] == 0 and abs(uniform["normalized_entropy"] - 1) < 1e-12
    assert uniform["max_over_mean"] == 1 and uniform["experts_for_50_percent"] == 4
    hot = usage.skew([93, 1, 1, 1, 1, 1, 1, 1])
    assert hot["experts_for_50_percent"] == 1 and hot["max_over_mean"] == 93 * 8 / 100
    assert hot["gini"] > 0.7 and usage.skew([0, 0])["total"] == 0


def test_plan_takes_the_hottest_pairs_first(tmp_path):
    counts = [[50, 30, 10, 10], [25, 25, 25, 25]]
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps(dict(streams=dict(bf16=dict(counts=counts)))))
    out = tmp_path / "plan.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), "plan", str(usage), "--budget-bytes", "300", "--plane-bytes", "100",
         "--out", str(out)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    plan = json.loads(out.read_text())
    assert plan["experts_with_third_plane"] == 3
    # Shares: 0.25 (0,0), 0.15 (0,1), then four at 0.125 -> the first by (layer, expert) order desc.
    assert plan["chosen"]["0"][:2] == [0, 1]
    assert abs(plan["traffic_weighted_coverage"] - (0.25 + 0.15 + 0.125)) < 1e-12
    assert plan["per_layer_experts"][0] + plan["per_layer_experts"][1] == 3
