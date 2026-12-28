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
