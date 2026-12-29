import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_evidence import choose, support
from adaptive_moments import BlockAdam, decode, quantize


def test_effective_support_and_limits():
    x = torch.zeros(100)
    assert support(x) == 1
    x[:10] = 10
    assert support(x) == support(x / 100) == 10
    assert support(torch.ones_like(x)) == 25
    for bad in [float("nan"), -1.0, float("inf")]:
        with pytest.raises(ValueError):
            support(torch.tensor([bad]))


def test_budget_replay():
    x = torch.zeros(100)
    x[32:42] = 1
    order = torch.arange(100)

    def select(k, i=0):
        return choose(k, x, order, i, 500, [10], torch.tensor([42]))

    assert select("adaptive").tolist() == list(range(32, 42))
    assert select("matched").tolist() == list(range(10))
    assert len(select("anneal")) == 100
    assert len(select("anneal", 475)) == 6
    assert len(select("narrow")) == 6
    x[42] = 0.6
    assert 42 in select("sticky")
    assert 42 not in select("ranked")


@pytest.mark.parametrize("signed", [True, False])
def test_quantized_moments(signed):
    x = torch.linspace(-1 if signed else 0, 1, 513)
    x[:256] = 0
    q, s = quantize(x, signed)
    assert s.shape == (3, 1)
    assert (decode(q, s, x) - x).abs().max() < 0.0041


def test_first_step_and_byte_storage():
    x = torch.nn.Parameter(torch.zeros(512))
    opt = BlockAdam([x])
    x.grad = torch.ones_like(x)
    opt.step()
    assert torch.allclose(x, torch.full_like(x, -0.003))
    assert opt.state[x]["m"].dtype == torch.int8
    assert opt.state[x]["v"].dtype == torch.uint8
    opt.step()
    assert torch.allclose(x, torch.full_like(x, -0.006))


def test_feedback_clamps_and_direction():
    from adaptive_evidence import feedback

    assert feedback(100, 1000, 0) == 75
    assert feedback(100, 1000, 6400) == 100
    assert feedback(100, 1000, 64000) == 125
    assert feedback(250, 1000, 64000) == 250
    assert feedback(10, 1000, 0) == 10


def test_rms_improves_resolution_for_small_second_moments():
    v = torch.tensor([1.0, 0.001])
    direct = decode(*quantize(v, False), v)
    rms = decode(*quantize(v.sqrt(), False), v).square()
    assert (rms - v).abs().sum() < (direct - v).abs().sum()


def test_alignment_uses_independent_gradient_and_stable_priority():
    from adaptive_probe import project

    train = torch.ones(100, 4)
    other = -train.clone()
    other[:4] = 1
    order = torch.arange(100)
    score = torch.zeros(100)
    ids, n, _ = project(train, other, score, order, True)
    assert n == 4 and torch.equal(ids, order)
    assert project(train, train, score, order, True)[1] == 10
    assert project(train, train * 0, score, order, True)[1] == 2


def test_equal_work_and_reversal_state():
    from adaptive_freeze import Reversals, schedule

    a = schedule(4056, 20, "anneal")
    assert a == schedule(4056, 20, "reverse")[::-1]
    assert sum(a) == sum(schedule(4056, 20, "equal"))
    ids = torch.arange(3)
    t = Reversals(3)
    z = torch.zeros(3, 256, dtype=torch.int8)
    t.observe(ids, z, z + 1)
    t.observe(ids, z + 1, z + 1)
    t.observe(ids[:1], z[:1] + 1, z[:1])
    assert t.flips.tolist() == [256, 0, 0]
    assert t.select(ids, 2).tolist() == [1, 2]
    assert not t.moves.any()
