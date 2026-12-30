import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scale_probe import ProbeBank
from scale_results import check_trace, inventory


def make(preserve=True):
    return ProbeBank(64, 1, 2, 368640, "rank", 4, 173, preserve=preserve)


def test_preserve_only_same_unchanged_slot():
    b = make()
    b.activate(0, 128)
    b.state.fill_(30)
    b.activate(0, 128)
    assert b.state.eq(30).all()
    b.reset(0)
    b.activate(0, 128)
    assert not b.state.any()
    b.state.fill_(32)
    b.activate(1, 128)
    assert not b.state.any()
    b.state.fill_(2)
    b.activate(0, 128)
    assert not b.state.any()
    assert [a["keep"] for a in b.activations] == [False, True, False, False, False]


@pytest.mark.parametrize("keep", [True, False])
def test_carry_half_trit_and_activation(keep):
    b = make(keep)
    rng = torch.Generator().manual_seed(11)
    for i in range(2):
        b.activate(0, 128)
        b.correction(0, True)
        b.live.grad = torch.zeros_like(b.live)
        b.live.grad[0] = -32 / (128 * 128)
        assert b.step(128, rng) == int(i == 1 and keep)
    row = {"trace": b.trace, "activations": b.activations, "factors": b.f}
    events = [{"step": 1, "slot": 0, "action": "reuse"}]
    check_trace(row, events, 128, keep)
    b.trace[-1]["rate"] = 64
    with pytest.raises(ValueError, match="effective rate"):
        check_trace(row, events, 128, keep)


def test_unique_cells():
    assert len({(s, k) for s, k, *_ in inventory()}) == 34


def test_adam_age_follows_parameters():
    from scale_repeat import AdamProbe

    b = AdamProbe(64, 1, 2, 368640, "bf16", 4, 177, preserve=True)
    for i in range(3):
        if i == 2:
            b.reset(0)
        b.activate(0, 0.003)
        b.correction(0, True).sum().backward()
        b.step(0.003, None)
    assert [x["age"] for x in b.trace] == [1, 2, 1]
    b.activate(1, 0.003)
    assert not b.activations[-1]["keep"]
