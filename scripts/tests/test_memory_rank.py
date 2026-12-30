import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_bank import Bank, layout, product
from rank_campaign import cells
from rank_cuda import expected, inputs
from rank_router import Router


@pytest.mark.parametrize("kind", ["rank", "mixed", "sparse", "bf16"])
def test_initial_correction_and_isolation(kind):
    b = Bank(32, 1, 3, 65536, kind, 4, 1)
    b.activate(0, 0.003 if kind == "bf16" else 64.0)
    delta = b.correction(0, True)
    assert not delta.any()
    delta.sum().backward()
    b.step(0.003 if kind == "bf16" else 64.0, torch.Generator())
    assert b.correction(0).any()
    assert not b.correction(1).any()
    b.activate(1, 0.003)
    if kind != "bf16":
        assert not b.state.any()


def test_product_gradient_and_shape():
    x = torch.ones(12 * 32 * 4, requires_grad=True)
    y = product(x, 32, 1, 4)
    assert y.numel() == 8 * 32**2 and (y == 4).all()
    y.sum().backward()
    assert (x.grad > 0).all()


def test_budget():
    for g in ("small", "large", "labels", "coverage", "stress"):
        for k, r, _, _ in cells(g):
            w, d, c = (768, 7, 3145728) if g == "large" else (208, 3, 368640)
            assert layout(w, d, 2 if g == "stress" else 3, c, k, r)[2] <= c
    with pytest.raises(ValueError):
        layout(208, 3, 3, 100, "rank", 4)


def test_actions():
    _, events = expected(inputs())
    assert [(r["step"], r["action"]) for r in events] == [
        (39, "allocate"),
        (72, "merge"),
        (108, "evict"),
    ]


def test_no_false_steady_switch():
    bank = Bank(32, 1, 2, 65536, "rank", 4, 1)
    router = Router(2, "merge")
    for t in range(80):
        router.observe(t, torch.ones(8, 65, dtype=torch.long), bank, 32)
    assert not router.events


@pytest.mark.parametrize("kind", ["rank", "sparse", "mixed"])
def test_resume_one_update(kind):
    from rank_image import decode, encode

    cap = 368640
    bank = Bank(208, 3, 2, cap, kind, 4, 117)
    r = Router(2, "admit")
    x = torch.ones(8, 65, dtype=torch.long)
    for i in range(10):
        r.observe(i, x, bank, 32.0)
    raw = encode(bank, r, 10, 32.0)
    assert len(raw) == bank.used
    restored, resumed, t, rate = decode(raw, cap)
    assert encode(restored, resumed, t, rate) == raw
    for b, router in [(bank, r), (restored, resumed)]:
        router.observe(t, x, b, rate)
        b.correction(b.active, True).sum().backward()
        b.step(rate, torch.Generator().manual_seed(77))
    assert encode(bank, r, t + 1, rate) == encode(restored, resumed, t + 1, rate)
    with pytest.raises(ValueError):
        decode(raw[:-1], cap)


def test_predictive_admission():
    r = Router(2, "admit")
    b = Bank(32, 1, 2, 65536, "rank", 4, 1)
    r.visits = [1, 1]
    r.change(30, torch.eye(256)[0], 0.3, b, 32.0, lambda: [1.0, 3.0, 2.0])
    assert r.current == 0 and r.events[-1]["action"] == "admit"
    r.change(60, torch.eye(256)[1], 0.3, b, 32.0, lambda: [2.0, 3.0, 1.0])
    assert r.current == 1 and r.events[-1]["action"] == "evict"


def test_protect_declines_destructive_replacement():
    r = Router(2, "protect")
    b = Bank(32, 1, 2, 65536, "rank", 4, 1)
    r.visits = [1, 1]
    original = b.payload.clone()
    r.change(40, torch.eye(256)[0], 0.3, b, 32.0, lambda: [2.0, 3.0, 1.0])
    assert r.current == -1 and r.events[-1]["action"] == "bypass"
    assert torch.equal(b.payload, original)
    assert r.visits == [1, 1]
