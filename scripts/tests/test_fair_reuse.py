import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fair_results import metrics
from fair_reuse import GRID, cells, update
from rank_bank import Bank, layout
from ternary_memory import CAPS


def test_rank_limits():
    for kind, rank in [("rank", 28), ("bf16", 5)]:
        assert layout(208, 3, 2, CAPS[208], kind, rank)[2] <= CAPS[208]
        for larger in range(rank + 1, 33):
            with pytest.raises(ValueError):
                layout(208, 3, 2, CAPS[208], kind, larger)


def test_bf16_rate_and_actual_changes():
    b = Bank(208, 3, 2, CAPS[208], "bf16", 5, 165)
    b.activate(0, 0.006)
    before = [p.detach().clone() for p in b.adapters[0].parameters()]
    other = b.correction(1).detach()
    b.correction(0, True).sum().backward()
    moves = update(b, 0.0015, None)
    assert b.opt.param_groups[0]["lr"] == 0.0015
    assert moves > 0 and moves == sum(
        int((x != p).sum())
        for x, p in zip(before, b.adapters[0].parameters(), strict=True)
    )
    assert torch.equal(b.correction(1), other)
    assert float(b.adapters[0].left[0].detach().abs().max()) == pytest.approx(
        0.0015, rel=0.02
    )


def test_same_tuning_budget_and_schedule_counts():
    rates = {k: v[1] for k, v in GRID.items()}
    for s in (165, 166):
        jobs = list(cells(s))
        assert all(sum(name == k for name, _, _ in jobs) == 3 for k in GRID)
    assert sum(len(list(cells(s, rates))) for s in range(165, 175)) == 88
    with pytest.raises(ValueError):
        list(cells(167, {**rates, "bf4": 0.1}))


def test_retention_uses_last_exposure():
    d = {
        "cycles": [[3.0] * 8] * 3,
        "read": [2.0] * 8,
        "frozen": [4.0] * 8,
        "factors": 10,
        "steps": 16,
        "events": [],
        "used": 10,
        "seconds": 1,
        "probes": 0,
        "stages": [
            {"domain": j, "after": x, "moves": 2} for x in (1.0, 2.5) for j in range(8)
        ],
    }
    m = metrics(d)
    assert m["forget"] == 0.5 and m["pct"] == 20
