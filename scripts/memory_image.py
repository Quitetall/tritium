"""Round-trip a CPU research bank in its declared byte ceiling, including header."""

import argparse
import hashlib
import math
import struct
from pathlib import Path

import torch
from ternary_memory import BASES, HEADER, Bank

# 32-byte base and 32-byte record digest, 24 bytes of slot metadata.
FORMAT = struct.Struct("<4s32sIIIiIdBB6i")
KINDS = ("shared", "matched", "oracle", "auto", "erase", "reset", "code")


def encode(bank, base, seed):
    meta = bank.visits.tolist() + bank.age.tolist()
    header = FORMAT.pack(
        b"TMB1",
        bytes.fromhex(base),
        seed,
        bank.cap,
        len(bank.ids),
        bank.active,
        bank.tick,
        bank.threshold,
        KINDS.index(bank.arm),
        bank.slots,
        *(meta + [0] * (6 - len(meta))),
    ).ljust(HEADER - 32, b"\0")
    body = b"".join(
        x.numpy().tobytes() for x in (bank.ids, bank.centres, bank.payload, bank.state)
    )
    image = header + hashlib.sha256(header + body).digest() + body
    if len(image) != bank.bytes() or len(image) > bank.cap:
        raise ValueError("layout exceeds budget")
    return image


def decode(image, base, cap):
    if not HEADER <= len(image) <= cap:
        raise ValueError("size")
    header = image[: HEADER - 32]
    body = image[HEADER:]
    if hashlib.sha256(header + body).digest() != image[HEADER - 32 : HEADER]:
        raise ValueError("digest")
    magic, h, seed, budget, count, active, tick, threshold, kind, slots, *meta = (
        FORMAT.unpack_from(header)
    )
    if (
        magic != b"TMB1"
        or h.hex() != base
        or cap != budget
        or not 1 <= slots <= 3
        or not 0 <= active < slots
        or kind >= len(KINDS)
        or not math.isfinite(threshold)
        or len(body) != count * (260 + 64 * slots) + 1024 * slots
    ):
        raise ValueError("header")
    width = next(k for k, v in BASES.items() if v[0] == base)
    n = 8 * BASES[width][2] * width**2 // 256
    bank = Bank(
        n, cap, KINDS[kind], seed, 3 if KINDS[kind] == "matched" else slots, threshold
    )
    if bank.slots != slots or len(bank.ids) != count:
        raise ValueError("geometry")
    pos = 0
    for x in (bank.ids, bank.centres, bank.payload, bank.state):
        value = torch.frombuffer(
            bytearray(body[pos : pos + x.nbytes]), dtype=x.dtype
        ).view_as(x)
        if x is bank.ids and not torch.equal(value, x):
            raise ValueError("ids")
        x.copy_(value)
        pos += x.nbytes
    if not torch.isfinite(bank.centres).all() or any(
        ((bank.payload >> i) & 3 == 3).any() for i in range(0, 8, 2)
    ):
        raise ValueError("invalid payload")
    bank.tick = tick
    bank.active = active
    bank.visits.copy_(torch.tensor(meta[:slots]))
    bank.age.copy_(torch.tensor(meta[slots : slots * 2]))
    return bank


def convert(path, out):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    data = obj["bank"]
    base = obj["base"]
    seed = obj["seed"]
    width = next(k for k, v in BASES.items() if v[0] == base)
    n = 8 * BASES[width][2] * width**2 // 256
    bank = Bank(n, data["cap"], data["arm"], seed)
    bank.restore(data)
    image = encode(bank, base, seed)
    with out.open("xb") as f:
        f.write(image)
    restored = decode(out.read_bytes(), base, bank.cap)
    if any(
        not torch.equal(v, vars(restored)[k])
        if torch.is_tensor(v)
        else v != vars(restored)[k]
        for k, v in data.items()
    ):
        raise ValueError("reload drift")
    print(path.name, len(image), bank.cap, hashlib.sha256(image).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    for path in sorted(a.folder.glob("*.pt")):
        convert(path, path.with_suffix(".tmb"))
