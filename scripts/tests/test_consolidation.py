import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import consolidation as c
from qwen_allocation import projected_gain


@pytest.mark.parametrize("shape", c.SHAPES)
def test_schedule(shape):
    x = c.schedule(shape, 4056, 20)
    assert x[0] == 4056 and x[-1] == 243 and sorted(x, reverse=True) == x
    assert sum(x) == 42993 if shape == "linear" else sum(x) > 0


def test_packing_and_shrink():
    w = torch.randint(-1, 2, (64, 256), dtype=torch.int8)
    assert torch.equal(c.unpack(c.pack(w)), w)
    ids = torch.tensor([0, 4, 7])
    state = torch.tensor([[-63, 63], [0, 0], [21, -21]], dtype=torch.int8)
    assert c.shrink(ids, state, 1, "low").tolist() == [0]
    assert c.shrink(ids, state, 1, "high").tolist() == [4]


def test_reopen_keeps_incumbents_and_zeroes_new_state():
    ids = torch.tensor([0, 2])
    grad = torch.arange(5.0).view(5, 1)
    new = c.choose_open(ids, grad, 4, False, None)
    assert new.tolist() == [0, 2, 3, 4]
    assert c.sp.transfer(torch.tensor([[7], [9]]), ids, new).flatten().tolist() == [
        7,
        9,
        0,
        0,
    ]


def test_family_priority():
    order = torch.randperm(4056)
    for name in ("attention", "ffn", "first", "last"):
        x = c.family_order(order, 208, 3, name)
        assert torch.equal(x.sort().values, torch.arange(4056))
        if name == "last":
            assert (x[:1352] >= 2704).all()


def test_projected_ignores_orthogonal_changes():
    r = torch.tensor([[2.0, 0.0]])
    rows = torch.tensor([0])
    delta = [(rows, torch.tensor([[1.0, 0.0]])), (rows, torch.tensor([[0.0, 1.0]]))]
    gain = projected_gain(r, delta, torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
    assert gain.tolist() == [6.0, 0.0]


def test_projected_budget_and_nonfinite():
    with pytest.raises(ValueError):
        projected_gain(
            torch.tensor([[float("nan"), 0.0]]),
            [(torch.tensor([0]), torch.ones(1, 2))],
            torch.eye(2),
        )
