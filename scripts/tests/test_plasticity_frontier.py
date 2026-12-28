import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frontier_campaign as campaign
import plasticity_frontier as pf
import qwen_allocation as qa


def test_counts_and_geometry():
    assert pf.allocation(1038336, 1) == 41
    assert pf.allocation(1038336, 100) == 4056
    with pytest.raises(ValueError):
        pf.allocation(1038336, 0)
    for k, n in [("wiki", 54), ("rust", 24), ("scale", 7)]:
        cells = campaign.panel(k)
        assert len(cells) == len(set(cells)) == n


def test_lora_is_zero_at_start_and_learns():
    adapter = pf.LoRA(32, 3, 4)
    assert sum(p.numel() for p in adapter.parameters()) == 3 * 12 * 32 * 4
    x = adapter()
    assert x.shape == (3 * 8 * 32**2,) and not x.any()
    x.sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in adapter.left)
    assert all(not p.grad.any() for p in adapter.right)


def test_turnover():
    old = torch.tensor([0, 2, 5])
    new = torch.tensor([2, 4, 5])
    state = torch.arange(6).view(3, 2)
    assert pf.rotate(state, old, new, False, False).tolist() == [[2, 3], [0, 0], [4, 5]]
    assert pf.rotate(state, old, new, True, False) is state
    assert not pf.rotate(state, old, old, False, True).any()


def test_joint_accounts_for_cross_terms():
    # Two large but redundant deltas and a complementary smaller one.
    residual = torch.tensor([[3.0, 2.0]])
    deltas = [
        (torch.tensor([0]), torch.tensor([[x, y]]))
        for x, y in ((3.0, 0.0), (2.9, 0.0), (0.0, 2.0))
    ]
    chosen, curve = qa.greedy_joint(residual, deltas, 2)
    assert chosen == [0, 2] and curve == [13.0, 4.0, 0.0]


def test_calibration_is_disjoint():
    subjects = [str(i) for i in range(57) for _ in range(50)]
    data = {"subjects": subjects, "shots": 0, "ids": list(range(2850))}
    old, _ = qa.panel(data)
    new, cal = qa.panel(data, True)
    assert len(new) == 57 and not set(new) & (set(old) | set(cal))


def test_compact_budget_pairs():
    import frontier_confirm as c
    from frontier_results import threshold

    assert len(list(c.grid("matched"))) == 21
    assert 117 * 256 == 4 * 12 * 208 * 3
    assert 234 * 256 == 8 * 12 * 208 * 3
    assert 173 * (512 + 8) == 89960
    data = [
        {
            "seed": 42,
            "method": "fixed",
            "size": k,
            "initial": 3.0,
            "final": loss,
            "trainable": 0,
            "adapter_bytes": 0,
            "state": 0,
            "payload": 0,
            "seconds": 1,
            "peak_kib": 1024,
            "wiki_after": None,
        }
        for k, loss in [(1, 2.95), (5, 2.89), (10, 2.88), (100, 2.90)]
    ]
    assert threshold(data)["min_vs_dense"] == 5
    data[-1]["final"] = 3.1
    assert threshold(data)["min_vs_dense"] is None
    assert threshold(data)["min_vs_best"] == 5


def test_compact_subset_update():
    import selective_plasticity as sp

    w = torch.arange(4 * 256).view(-1, 256) % 3 - 1
    ids = torch.tensor([1, 3])
    compact = torch.zeros(2, 256, dtype=torch.int8)
    state = torch.zeros_like(compact)
    dense = torch.zeros_like(w, dtype=torch.int8)
    gen = torch.Generator().manual_seed(2)
    for _ in range(5):
        g = torch.randn(2, 256, generator=gen)
        compact, state = sp.carry(compact, g, state, 8, 256, gen)
        dense[ids] = compact
        x = w.float()
        x[ids] += 0.5 * compact
        assert torch.equal(w.float() + 0.5 * dense, x)


def test_confirmation_inventory_and_fail_closed():
    import frontier_followup as follow
    import frontier_quality as quality
    import frontier_tuned as tuned

    cells = list(
        follow.cells({"lora": 0.003, "fixed": 1024}, {"fixed": 256, "continuous": 64})
    )
    assert len(cells) == len(set(cells)) == 42
    assert sum(map(len, tuned.ARMS.values())) == 15
    with pytest.raises(ValueError, match="item inventory"):
        quality.verify({"cases": ["mmlu/x/1"]}, [], {})
