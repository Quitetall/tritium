import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learned_bank import CODEBOOKS, Memory, PersistentAdam, compress, expand
from learned_memory import Study, hist


@pytest.mark.parametrize("bits", [2, 3])
def test_bit_packing(bits):
    x = torch.arange(-127, 129).clamp_max(127).to(torch.int8)
    y = compress(x, bits)
    assert y.nbytes == x.numel() * bits // 8
    levels = torch.tensor(CODEBOOKS[bits])
    expected = levels[(levels - x.int().abs()[:, None]).abs().argmin(1)] * x.sign()
    assert torch.equal(expand(y, bits), expected)


def test_online_prediction_replacement():
    s = Study(74, "both")
    x = torch.zeros((8, 65), dtype=torch.long)
    s.observe(x, [1.0, 3.0, 2.0], [1, 1])
    assert (s.predictor @ hist(x)).tolist() == [0.25, -0.25]
    s.event({"action": "evict", "slot": 0})
    assert (s.predictor @ hist(x)).tolist() == [0.0, -0.25]


def test_moments_and_reset():
    b = PersistentAdam(64, 2, 2, 368640, "bf16", 4, 186)
    for k in [0, 1, 0, 1, 1]:
        if len(b.trace) == 4:
            b.reset(1)
        b.activate(k, 0.003)
        b.correction(k, True).sum().backward()
        b.step(0.003, None)
    assert [x["age"] for x in b.trace] == [1, 1, 2, 2, 1]


@pytest.mark.parametrize(
    "arm",
    ["two", "three", "packed", "both", "rms", "shuffle", "truncate", "stochastic"],
)
def test_cycle(arm):
    b = Memory(64, 2, 2, 368640, "rank", 4, 186, variant=arm)
    for k in [0, 1, 0]:
        b.activate(k, 128)
        b.correction(k, True)
        b.live.grad = torch.linspace(-0.0002, 0.0002, b.f)
        b.step(128, torch.Generator())
    assert bool(b.moved) == (arm not in ("rms", "truncate", "stochastic"))


def test_stochastic_signed_mean():
    b = Memory(64, 2, 2, 368640, "rank", 4, 186, variant="stochastic")
    b.state.fill_(1)
    b.state[::2].neg_()
    x = b.state.view(2, -1)
    y = b.rescale(x, torch.tensor(40), torch.tensor(64))
    for sign in (1, -1):
        assert abs(y[x == sign].float().mean().item() - sign * 0.625) < 0.05
