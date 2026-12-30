"""Local little-endian checkpoint for an anonymous packed adapter and its online router."""

import hashlib
import math
import struct
import sys

import torch
from rank_bank import Bank
from rank_router import Router
from ternary_memory import BASES

HEADER = struct.Struct("<4s32sIIIIIIdddiiiii8i8i")
KINDS = ("rank", "mixed", "sparse")
POLICIES = ("lru", "utility", "merge", "admit")


def encode(bank, router, step, rate):
    if (
        sys.byteorder != "little"
        or bank.active != router.current
        or router.current < 0
        or bank.slots != router.slots
    ):
        raise ValueError("inactive or incompatible state")

    def pad8(values):
        return values + [0] * (8 - len(values))

    header = HEADER.pack(
        b"TRA1",
        bytes.fromhex(BASES[bank.width][0]),
        bank.width,
        bank.seed,
        bank.rank,
        bank.slots,
        bank.cap,
        step,
        rate,
        bank.gain,
        bank.sparse_rate or 0.0,
        KINDS.index(bank.kind),
        POLICIES.index(router.policy),
        bank.active,
        len(router.history),
        bank.blocks,
        *pad8(router.visits),
        *pad8(router.last),
    ).ljust(480, b"\0")
    ring = torch.zeros(28, 256, dtype=torch.int16)
    if router.history:
        ring[: len(router.history)] = torch.stack(list(router.history))
    body = b"".join(
        x.numpy().tobytes()
        for x in (ring, router.centres, bank.ids, bank.payload, bank.state)
    )
    raw = header + hashlib.sha256(header + body).digest() + body
    if len(raw) != bank.used or len(raw) > bank.cap:
        raise ValueError("size drift")
    return raw


def decode(raw, cap):
    if (
        sys.byteorder != "little"
        or not 512 <= len(raw) <= cap
        or hashlib.sha256(raw[:480] + raw[512:]).digest() != raw[480:512]
    ):
        raise ValueError("damaged image")
    (
        magic,
        base,
        width,
        seed,
        rank,
        slots,
        budget,
        step,
        rate,
        gain,
        sparse,
        kind,
        policy,
        active,
        length,
        blocks,
        *meta,
    ) = HEADER.unpack_from(raw)
    if (
        magic != b"TRA1"
        or width not in BASES
        or base.hex() != BASES[width][0]
        or budget != cap
        or not 0 <= active < slots <= 8
        or not 0 <= length <= 28
        or not 0 <= kind < len(KINDS)
        or not 0 <= policy < len(POLICIES)
        or not all(math.isfinite(x) for x in (gain, rate, sparse))
        or min(rate, gain) <= 0
        or sparse < 0
    ):
        raise ValueError("metadata")
    bank = Bank(width, BASES[width][2], slots, cap, KINDS[kind], rank, seed)
    if bank.used != len(raw) or blocks != bank.blocks:
        raise ValueError("geometry")
    bank.gain = gain
    bank.sparse_rate = sparse or None
    router = Router(slots, POLICIES[policy])
    bank.active = router.current = active
    router.visits = meta[:slots]
    router.last = meta[8 : 8 + slots]
    ring = torch.zeros(28, 256, dtype=torch.int16)
    offset = 512
    for x in (ring, router.centres, bank.ids, bank.payload, bank.state):
        if x.numel():
            y = torch.frombuffer(
                bytearray(raw[offset : offset + x.nbytes]), dtype=x.dtype
            ).view_as(x)
            if x is bank.ids and not torch.equal(x, y):
                raise ValueError("wrong IDs")
            x.copy_(y)
            offset += x.nbytes
    if (
        any(((bank.payload >> i) & 3 == 3).any() for i in (0, 2, 4, 6))
        or not torch.isfinite(router.centres).all()
        or any(v < 0 for v in router.visits)
        or not router.visits[active]
        or (ring[:length].sum(1) != 512).any()
    ):
        raise ValueError("invalid data")
    router.history.extend(list(ring[:length]))
    return bank, router, step, rate
