import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools

from consolidation import pack
from rank_bank import factors
from rank_study import sequence
from value_bank import ValueBank, compress, effective_merge, normalize
from value_router import ValueRouter


@pytest.mark.parametrize(
    "variant", ["base", "pair", "norm", "both", "scale", "balanced"]
)
def test_factor_start(variant):
    bank = ValueBank(32, 1, 2, 65536, "rank", 4, 133, variant=variant)
    bank.activate(0, 32)
    delta = bank.correction(0, True)
    assert not delta.any()
    delta.sum().backward()
    bank.step(32, torch.Generator().manual_seed(1))
    assert bank.first[0] > 0
    assert (bank.first[1] > 0) == (variant in ("pair", "both", "scale"))
    assert not bank.correction(1).any()


def test_pair_rms():
    g = torch.ones(12 * 32 * 4)
    for b, a in factors(g, 32, 1, 4):
        b.mul_(2)
    result = normalize(g, 32, 1, 4)
    assert torch.allclose(result, torch.full_like(result, 2.5**0.5))
    assert not normalize(g * 0, 32, 1, 4).any()


def test_effective_merge_error():
    bank = ValueBank(32, 1, 2, 65536, "rank", 4, 1)
    x = torch.randint(
        -1, 2, (2, bank.f), generator=torch.Generator().manual_seed(3), dtype=torch.int8
    )
    bank.payload.copy_(pack(x).view_as(bank.payload))
    second = bank.payload[1].clone()
    effective_merge(bank, 0, 1, 0.5)
    before, after = bank.merge_errors[0]
    assert 0 <= after <= before
    assert torch.equal(second, bank.payload[1])
    b, a = compress(torch.ones(2, 2), torch.ones(2, 1), torch.ones(1, 2))
    assert (b @ a == 1).all()


def test_three_vote_and_history_protection():
    b = ValueBank(32, 1, 2, 65536, "rank", 4, 1)
    r = ValueRouter(2, "guard")
    r.visits = [1, 1]
    r.value = [0.8, 0.4]
    h = torch.eye(256)[0]
    r.change(50, h, 0.25, b, 32.0, lambda: [1.0, 3.0, 2.0])
    assert r.current == -1
    r.consider(51, b, 32.0, lambda: [3.0, 1.0, 2.0])
    r.consider(52, b, 32.0, lambda: [1.0, 3.0, 2.0])
    assert r.events[-1]["action"] == "bypass"
    r.change(100, h, 0.25, b, 32.0, lambda: [1.0, 3.0, 2.0])
    for t in (101, 102):
        r.consider(t, b, 32.0, lambda: [1.0, 3.0, 2.0])
    assert r.current == 0 and r.events[-1]["action"] == "admit"


def test_extended():
    for seed in (139, 140, 141):
        order, lens = sequence(seed, "extended")
        assert sum(lens) == 1116 and len(order) == 12
        assert all(a != b for a, b in itertools.pairwise(order))
        assert sorted(order) == sorted(list(range(6)) * 2)


def test_retry_does_not_stall_on_split_vote():
    b = ValueBank(32, 1, 2, 65536, "rank", 4, 1)
    r = ValueRouter(2, "retry")
    r.visits = [2, 1]
    r.last = [10, 20]
    r.value = [0.7, 0.2]
    r.change(50, torch.eye(256)[0], 0.25, b, 32.0, lambda: [1.0, 3.0, 2.0])
    r.consider(51, b, 32.0, lambda: [3.0, 1.0, 2.0])
    r.consider(52, b, 32.0, lambda: [1.0, 3.0, 2.0])
    assert r.current == 1 and r.events[-1]["action"] == "evict"
    assert r.value == [0.7, 0.0]


def test_counterfactual_values_use_best_alternative():
    b = ValueBank(32, 1, 2, 65536, "rank", 4, 1)
    r = ValueRouter(2, "history")
    batch = torch.ones(8, 65, dtype=torch.long)
    r.observe(0, batch, b, 32.0, lambda: [1.0, 0.3, 2.0])
    assert r.value[0] == pytest.approx(0.2)
    r.visits[1] = 1
    r.observe(8, batch, b, 32.0, lambda: [1.0, 1.5, 3.0])
    assert r.value[0] == pytest.approx(0.26)
