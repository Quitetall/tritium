import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_image import decode, encode
from ternary_memory import BASES, Bank, fingerprint


@pytest.mark.parametrize("cap", [92160, 184320, 368640])
def test_packed_resident_bytes_and_restart(cap):
    b = Bank(4056, cap, "auto", 103)
    context = torch.eye(256)[0]
    b.route(0, context, True)
    b.payload[0, 0, 0] = 0
    b.state[0, 0] = -23
    image = encode(b, BASES[208][0], 103)
    assert len(image) == b.bytes() <= cap
    assert cap - b.bytes() < 452
    c = decode(image, BASES[208][0], cap)
    assert encode(c, BASES[208][0], 103) == image
    assert torch.equal(c.state, b.state)
    with pytest.raises(ValueError):
        decode(image[:-1], BASES[208][0], cap)


def test_revisit_and_eviction():
    x = torch.eye(256)
    b = Bank(4056, 92160, "auto", 1, slots=2)
    assert b.route(2, x[0], True)[0] == 0
    b.payload[0].zero_()
    b.state.fill_(3)
    assert b.route(0, x[1], True)[0] == 1
    assert not b.state.any()
    assert b.route(1, x[0], True)[0] == 0
    assert not b.payload[0].any()
    assert b.route(0, x[2], True)[:2] == (1, True)
    assert not b.payload[0].any()
    assert (b.payload[1] == 85).all()
    assert b.visits.tolist() == [2, 1]


def test_router_is_read_only_and_does_not_use_label():
    b = Bank(4056, 92160, "auto", 1)
    x = torch.eye(256)
    for i in range(3):
        b.route(0, x[i], True)
    before = encode(b, BASES[208][0], 1)
    assert b.route(2, x[0])[0] == 0
    assert before == encode(b, BASES[208][0], 1)


def test_fingerprint_does_not_use_next_target():
    x = torch.arange(65).view(1, 65)
    for pairs in (True, False):
        y = x.clone()
        y[:, -1] = 0
        assert torch.equal(fingerprint(x, pairs), fingerprint(y, pairs))


def test_matched_count_and_capacity():
    oracle = Bank(4056, 368640, "oracle", 10)
    matched = Bank(4056, 368640, "matched", 10)
    assert torch.equal(oracle.ids, matched.ids)
    assert matched.bytes() < oracle.bytes()
    with pytest.raises(ValueError):
        Bank(4056, 100, "auto", 1)


def test_code_bank_shares_languages_only():
    b = Bank(4056, 368640, "code", 1)
    assert [b.route(k, torch.eye(256)[k])[0] for k in range(3)] == [0, 1, 1]
    assert b.bytes() <= 368640
