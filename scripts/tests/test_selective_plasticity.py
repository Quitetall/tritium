"""Sanity checks for sparse carry, calibration scores and paired splits."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qwen_allocation as qa
import selective_plasticity as sp


def test_block_state_roundtrip():
    ids = torch.tensor([0, 2, 5])
    state = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int8)
    assert sp.transfer(state, ids, torch.tensor([2, 4, 5])).tolist() == [
        [3, 4],
        [0, 0],
        [5, 6],
    ]
    assert sp.transfer(state, ids, torch.tensor([1, 6, 7])).count_nonzero() == 0
    assert sp.active_mask(
        torch.tensor([3.0, 5.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0])
    ).tolist() == [1, 3]


def test_validation_excluded():
    subjects = [str(i) for i in range(57) for _ in range(50)]
    data = {"subjects": subjects, "shots": 0, "ids": list(range(2850))}
    test, cal = qa.panel(data)
    assert not set(test) & set(cal)
    assert len(test) == 57 and len(cal) == 12
    with pytest.raises(ValueError):
        qa.panel(data | {"shots": 1})


def test_scoring_on_fixed_routes():
    x = torch.tensor([[1.0], [2.0]])
    ids = torch.tensor([[0], [1]])
    weights = torch.tensor([[1.0], [0.25]])
    gate = torch.ones(3, 2, 1)
    down = torch.ones(3, 1, 1)
    reference = (gate, down)
    base = (gate, down * 0)
    scores = qa.score((x, ids, weights), reference, base, reference, lambda t: t)
    assert scores.tolist() == [[1.0, 1.0, 1.0], [0.0625, 16.0, 1.0], [0.0, 0.0, 0.0]]
    plan = qa.select(scores, 1, 11)
    assert (
        plan["route"] == [0] and plan["activation"] == [1] and plan["weighted"] == [0]
    )
    assert qa.select(scores, 1, 11) == plan
    assert all(len(v) == 1 for v in plan.values())


def test_large_model_geometry():
    model = sp.Transformer(sp.WIDTH, sp.DEPTH)
    assert sp.N + sum(p.numel() for p in model.parameters()) == 1161312
    assert sp.N % sp.BLOCK == 0
    a = torch.zeros((1, 3), dtype=torch.long)
    b = a.clone()
    b[0, -1] = 3
    w = torch.randn(sp.N)
    torch.testing.assert_close(model(a, w)[:, :2], model(b, w)[:, :2], rtol=0, atol=0)


def test_fixed_and_rotating_masks():
    from mask_controls import choose

    g = torch.Generator().manual_seed(1)
    score = torch.arange(128).float()
    ids = torch.arange(32)
    fixed = choose("fixed-first", score, ids, 1, g)
    assert fixed.tolist() == list(range(96, 128))
    assert choose("fixed-first", -score, fixed, 26, g) is fixed
    rotate = choose("rotate-random", score, ids, 1, g)
    assert choose("rotate-random", score, rotate, 2, g) is rotate
    later = choose("rotate-random", score, rotate, 26, g)
    assert len(later.unique()) == len(rotate) and not torch.equal(later, rotate)


def test_delta_roundtrip_and_malformed():
    import correction_probe as probe

    x = torch.zeros(sp.N, dtype=torch.int8)
    for idx in [0, 255, sp.N - 1]:
        x[idx] = -1 if idx == 0 else 1
    ids, codes = probe.encode(x)
    assert len(ids) == 2 and codes.nbytes == 128
    assert torch.equal(probe.decode(ids, codes), x)
    with pytest.raises(ValueError):
        probe.decode(ids[::-1], codes)
    codes[0] = 255
    with pytest.raises(ValueError):
        probe.decode(ids, codes)
