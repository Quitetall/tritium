import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blut_admission import classify
from control_bank import ControlBank
from control_router import ControlRouter
from control_study import schedule


def test_service_attribution_fails_closed():
    known = "blut-web.service"
    own = "blut-cmd-run-123-1.service"
    other = "blut-cmd-run-456-1.service"

    def read(_):
        return [1], ["blut-web"], 500

    def stop(_):
        raise OSError

    def busy(_):
        return [1, 2], ["blut-web", "worker"], 501

    def check(fn):
        return classify(
            [own, other, known], own, Path("/"), read=fn, pause=lambda _: None
        )[0]

    assert check(read) == [other]
    assert check(stop) == check(busy) == [other, known]
    values = iter([([1], ["blut-web"], 0), ([1], ["blut-web"], 9999)])
    assert check(lambda _: next(values)) == [other, known]


def test_domain_permutations():
    for mode in ("memory", "transfer"):
        order, lengths = schedule(151, mode)
        assert len(order) == len(lengths) == 24
        assert sorted(order) == sorted(list(range(8)) * 3)
        assert all(order[i] != order[i - 1] for i in range(1, 24))


@pytest.mark.parametrize("arm", ["trial", "joint"])
def test_rollback(arm):
    bank = ControlBank(208, 3, 2, 368640, "base", 30)
    router = ControlRouter(arm, bank)
    router.visits = [1, 1]
    router.values = [0.1, 0.5]
    router.centres[:] = torch.eye(256)[:2]
    saved = bank.payload.clone()
    router.change(40, torch.eye(256)[2], 0.8, bank, 128, lambda: [1.0, 2.0, 3.0])
    assert router.snapshot is not None and bank.reserve + bank.used <= bank.cap
    bank.payload[0].zero_()
    bank.state.fill_(1)
    router.resolve(bank, False)
    assert torch.equal(saved, bank.payload)
    assert router.values == [0.1, 0.5] and router.multiplier == 0
    assert not bank.state.any() and router.snapshot is None


def test_counterfactual_history_values_specialization():
    bank = ControlBank(208, 3, 2, 368640, "base", 30)
    r = ControlRouter("history", bank)
    r.visits = [1, 1]
    r.values = [2.0, 0.01]
    r.last = [1, 200]
    r.change(205, torch.eye(256)[0], 0.9, bank, 128, lambda: [8.0, 2.0, 3.0])
    assert r.current == 1 and r.values == [2.0, 0.0]


@pytest.mark.parametrize(
    "arm", ["pair", "base", "feedback", "grow", "gain", "combined"]
)
def test_zero_start_and_bounds(arm):
    b = ControlBank(208, 3, 3, 368640, arm, 17)
    b.activate(0, 128)
    x = b.correction(0, True)
    assert not x.any()
    x.sum().backward()
    b.step(128, torch.Generator())
    assert b.used <= b.cap and (b.state.long().abs() <= 127).all()
    if b.progressive:
        assert b.active_rank(0) == 4
        b.age[0] = 60
        assert b.active_rank(0) == 24
    if b.learn:
        assert ((b.gains >= 0.125) & (b.gains <= 2)).all()
