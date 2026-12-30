import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_training import carry
from timescale import Panel, cells
from timescale_bank import EvidenceBank, adaptive_step, decode, encode, project


def make(arm, cap=368640):
    return EvidenceBank(64, 2, 2, cap, "rank", 4, 182, arm=arm)


def test_nearest_signed_archive():
    x = torch.arange(-127, 128, dtype=torch.int8)
    x = torch.cat([x, x[:1]])
    y = decode(encode(x))
    levels = torch.tensor([0, 1, 3, 7, 15, 31, 63, 127])
    nearest = levels[(x.int().abs()[:, None] - levels).abs().argmin(1)]
    assert torch.equal(y, x.sign() * nearest)


def test_no_spurious_zero_gradient_transitions():
    h = torch.arange(40, 65).view(-1, 1)
    old = torch.arange(-1, 2).repeat_interleave(255).repeat(len(h), 1)
    state = torch.arange(-127, 128).repeat(len(h), 3)
    stable = project(old, state, h)
    new, res = adaptive_step(
        old, torch.zeros_like(old).float(), stable, h, 128, torch.Generator()
    )
    assert torch.equal(old, new) and torch.equal(stable, res)


def test_canonical_threshold_matches_carry():
    g = torch.Generator().manual_seed(124)
    x = torch.randint(-1, 2, (7, 512), generator=g, dtype=torch.int8)
    grad = torch.randn(x.shape, generator=g) * 0.004
    state = torch.randint(-63, 64, x.shape, generator=g, dtype=torch.int8)
    expected = carry(x, grad, state, 8, 119.2, torch.Generator())
    actual = adaptive_step(
        x, grad, state, torch.full((7, 1), 64), 119.2, torch.Generator()
    )
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


def test_no_stale_restore():
    b = make("packed_decay")
    b.activate(0, 128)
    b.state.fill_(15)
    b.activate(1, 128)
    assert not b.state.any()
    b.state.fill_(31)
    b.activate(0, 128)
    assert b.state.eq(7).all()
    b.reset(1)
    b.activate(1, 128)
    assert not b.state.any()
    b.activate(0, 128)
    assert b.state.eq(3).all()
    b.reset(0)
    b.activate(0, 128)
    assert not b.state.any()


@pytest.mark.parametrize("arm", ["layer", "threshold", "packed", "decay", "joint"])
def test_budget_and_trace(arm):
    b = make(arm)
    b.activate(0, 128)
    for _ in range(2):
        b.correction(0, True)
        b.live.grad = torch.linspace(-0.00004, 0.00004, b.f)
        b.step(128, torch.Generator())
    assert len(b.trace) == 2
    assert all(40 <= h <= 64 for h in b.trace[-1]["threshold"])
    with pytest.raises(ValueError):
        make(arm, b.used - 1)


def test_balanced_tune():
    assert len(list(cells(179))) == 6
    assert len(list(cells(181, {"eat24": 128, "bf4": 0.003}))) == 7
    b = Panel(True, "joint", 800).bank(768, 7, 2, 3145728, "rank", 24, 181)
    assert b.used == 3113488


def test_validate_joint_trace():
    from timescale_results import validate_trace

    b = EvidenceBank(64, 7, 2, 368640, "rank", 4, 181, arm="joint")
    b.activate(0, 128)
    b.correction(0, True)
    b.live.grad = torch.linspace(-0.00003, 0.00003, b.f)
    b.step(128, torch.Generator())
    d = {"activations": b.activations, "factors": b.f, "trace": b.trace}
    validate_trace(d, "joint", 128, [])
    b.trace[0]["threshold"][0] = 3
    with pytest.raises(ValueError, match="threshold"):
        validate_trace(d, "joint", 128, [])
