"""Fixed-capacity continual adaptation. Three streams share one evidence buffer."""

import argparse
import hashlib
import io
import json
import math
import resource
from pathlib import Path

import selective_plasticity as sp
import torch
from consolidation import pack, unpack
from plasticity_frontier import LoRA, windows

ARMS = (
    "shared",
    "matched",
    "oracle",
    "auto",
    "lora",
    "reset",
    "erase",
    "lora-bank",
    "lora-clear",
    "code",
)
CAPS = {208: 368640, 768: 3145728, 1024: 3145728}
BASES = {
    208: (
        "116de9aa9a7a0631e26c6fe824690746be59184185fa8b5c633dce9295ad1130",
        2.937110365252863,
        3,
        4,
    ),
    768: (
        "9d2b7f2321c8c8995baa93b535e403d9842a89763df319d3c8fffffd41296279",
        2.878686842982235,
        7,
        12,
    ),
}
HEADER = 128


def fingerprint(batch, pairs=False):
    # Unscored context only. Never inspect scored targets.
    x = batch[:, :64]
    if pairs:
        x = (x[:, :-1] * 31 + x[:, 1:]) % 256
    freq = torch.bincount(x.flatten(), minlength=256).float()
    return freq / freq.sum()


class Bank:
    def __init__(self, n, cap, arm, seed, slots=3, threshold=0.20):
        self.arm = arm
        self.threshold = threshold
        self.slots = (
            2 if arm == "code" else slots if arm in ("oracle", "auto", "erase") else 1
        )
        self.cap = cap
        reserve = slots if arm == "matched" else self.slots
        count = min(n, (cap - HEADER - 1024 * reserve) // (260 + 64 * reserve))
        if count < 1:
            raise ValueError("budget too small")
        self.ids = (
            torch.randperm(n, generator=torch.Generator().manual_seed(seed + 1000))[
                :count
            ]
            .sort()
            .values.int()
        )
        self.payload = torch.full((self.slots, count, 64), 85, dtype=torch.uint8)
        self.state = torch.zeros(count, 256, dtype=torch.int8)
        self.centres = torch.zeros(self.slots, 256)
        self.visits = torch.zeros(self.slots, dtype=torch.int32)
        self.age = torch.zeros_like(self.visits)
        self.tick = 0
        self.active = -1
        if self.bytes() > cap or 8 * self.slots + 32 > HEADER:
            raise ValueError("capacity")

    def bytes(self):
        return HEADER + sum(
            t.nbytes for t in (self.ids, self.payload, self.state, self.centres)
        )

    def route(self, domain, context, learn=False):
        dist = (self.centres - context).abs().sum(1) * 0.5
        used = self.visits > 0
        replaced = False
        if self.arm == "auto":
            nearest = int(dist.masked_fill(~used, float("inf")).argmin())
            slot = nearest
            if learn and (not used.any() or dist[nearest] > self.threshold):
                slot = int(self.age.argmin())
                replaced = bool(used[slot])
        else:
            slot = int(domain != 0) if self.arm == "code" else domain % self.slots
        if learn:
            if replaced or self.arm == "erase":
                self.payload[slot].fill_(85)
                self.visits[slot] = 0
            self.state.zero_()
            self.active = slot
            self.tick += 1
            self.age[slot] = self.tick
            self.visits[slot] += 1
            self.centres[slot].lerp_(context, 1 / int(self.visits[slot]))
        return slot, replaced, float(dist[slot])

    def effective(self, slot, w, scale):
        out = w.clone().view(-1, 256)
        out[self.ids.long()] += 0.5 * unpack(self.payload[slot]).float()
        return out.flatten() * scale

    def update(self, grad, scale, lr, rng):
        old = unpack(self.payload[self.active])
        g = grad.view(-1, 256)[self.ids.long()] * scale * 0.5
        new, self.state = sp.carry(old, g, self.state, 8, lr, rng)
        self.payload[self.active] = pack(new)
        return int((new != old).sum())

    def snapshot(self):
        return {k: v for k, v in vars(self).items()}

    def restore(self, data):
        if data.keys() != vars(self).keys():
            raise ValueError("state keys")
        for k, old in vars(self).items():
            v = data[k]
            if isinstance(old, torch.Tensor):
                if old.shape != v.shape or old.dtype != v.dtype:
                    raise ValueError("state layout")
            elif k not in ("active", "tick") and old != v:
                raise ValueError("state identity")
        if (
            not torch.equal(data["ids"], self.ids)
            or not 0 <= data["active"] < self.slots
        ):
            raise ValueError("invalid bank")
        vars(self).update(data)


def streams(root, folder, count, pilot, pairs=False):
    _, text, val, meta = sp.inputs(root)
    train = [text]
    tests = [val]
    for name in ("rust", "python"):

        def load(split, name=name):
            return torch.frombuffer(
                bytearray((folder / name / split).read_bytes()), dtype=torch.uint8
            ).long()

        train.append(load("train"))
        tests.append(windows(load("eval"), 1024))
    if pilot:
        tests = [windows(x[len(x) * 9 // 10 :], 1024) for x in train]
        train = [x[: len(x) * 9 // 10] for x in train]
    contexts = [fingerprint(t[:8], pairs) for t in tests]
    return train, [t[8 : 8 + count] for t in tests], contexts, meta, val


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    src = torch.load(a.base, map_location="cpu", weights_only=True)
    width = src["model"]["pos"].shape[1]
    if a.reference:
        from memory_scale import SHAPES

        ref = json.loads(a.reference.read_bytes())
        target, depth, heads, _ = SHAPES[src["seed"]]
        if (ref["seed"], ref["width"], ref["depth"], ref["heads"], ref["original"]) != (
            src["seed"],
            width,
            depth,
            heads,
            src["bpb"],
        ) or target != width:
            raise ValueError("reference identity")
        digest, expected = ref["base"], ref["serial"]
    else:
        digest, expected, depth, heads = BASES[width]
    if hashlib.sha256(a.base.read_bytes()).hexdigest() != digest:
        raise ValueError("checkpoint identity")
    train, tests, contexts, meta, val = streams(
        a.root,
        a.data,
        64 if width >= 768 or a.pilot or a.short_eval else 512,
        a.pilot,
        a.pairs,
    )
    w = src["trits"].float()
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    scale = 1 / math.sqrt(width)
    if src["meta"] != meta or sp.evaluate(model, w * scale, val) != expected:
        raise ValueError("checkpoint replay")
    cap = a.cap or CAPS[width]
    order = [0, 1, 2, 1, 0] if a.seed % 2 else [0, 2, 1, 2, 0]
    if a.cycles > 1:
        order = order + order[1:] * (a.cycles - 1)
    rng = torch.Generator().manual_seed(a.seed + 800)
    rounding = torch.Generator().manual_seed(a.seed + 900)
    lora = a.arm.startswith("lora")
    split = a.arm == "lora-bank"
    if lora:
        adapters = [
            LoRA(width, depth, a.rank).bfloat16() for _ in range(3 if split else 1)
        ]
        adapter = adapters[0]
        opt = torch.optim.AdamW(adapter.parameters(), lr=a.rate, weight_decay=0.0)
        predicted = HEADER + sum(
            p.nbytes * (len(adapters) + 2) + 4 for p in adapter.parameters()
        )
        if predicted > cap:
            raise ValueError("LoRA cap")
    else:
        bank = Bank(len(w) // 256, cap, a.arm, a.seed, a.slots, a.threshold)

    def effective(slot):
        return (
            w * scale + adapters[slot]().float()
            if lora
            else bank.effective(slot, w, scale)
        )

    @torch.no_grad()
    def evaluate():
        routes = [
            d if split else 0 if lora else bank.route(d, c)[0]
            for d, c in enumerate(contexts)
        ]
        return routes, [
            sp.evaluate(model, effective(k), test)
            for k, test in zip(routes, tests, strict=True)
        ]

    stream = hashlib.sha256()
    stages = []
    initial = evaluate()[1]
    for j, d in enumerate(order):
        if a.lookahead > 1:
            twin = torch.Generator().set_state(rng.get_state())
            preview = torch.cat([sp.batch(train[d], twin) for _ in range(a.lookahead)])
        moves = 0
        for i in range(a.steps):
            batch = sp.batch(train[d], rng)
            stream.update(batch.numpy().tobytes())
            if not i:
                if lora:
                    slot, evicted, distance = d if split else 0, False, 0.0
                    if a.arm != "lora":
                        opt.zero_grad(set_to_none=True)
                        del opt
                        adapter = adapters[slot]
                        opt = torch.optim.AdamW(
                            adapter.parameters(), lr=a.rate, weight_decay=0.0
                        )
                else:
                    if a.arm == "reset":
                        bank.payload.fill_(85)
                    slot, evicted, distance = bank.route(
                        d,
                        fingerprint(preview if a.lookahead > 1 else batch, a.pairs),
                        True,
                    )
                    frozen = [sp.hash_tensor(x) for x in bank.payload]
            if lora:
                opt.zero_grad(set_to_none=True)
            active = effective(slot).requires_grad_()
            loss = sp.loss(model, active, batch)
            if not torch.isfinite(loss):
                raise ValueError("loss")
            loss.backward()
            if lora:
                opt.step()
            else:
                moves += bank.update(active.grad, scale, a.rate, rounding)
        if lora:
            used = (
                HEADER
                + sum(p.nbytes for m in adapters for p in m.parameters())
                + sum(
                    v.nbytes
                    for s in opt.state.values()
                    for v in s.values()
                    if torch.is_tensor(v)
                )
            )
        else:
            used = bank.bytes()
            if any(
                sp.hash_tensor(x) != frozen[k]
                for k, x in enumerate(bank.payload)
                if k != slot
            ):
                raise ValueError("cold slot drift")
            # Exercise cold restoration at each boundary, with no earlier bank available to training.
            buf = io.BytesIO()
            torch.save(bank.snapshot(), buf)
            old = sp.hash_tensor(bank.payload)
            del bank
            bank = Bank(len(w) // 256, cap, a.arm, a.seed, a.slots, a.threshold)
            buf.seek(0)
            bank.restore(torch.load(buf, weights_only=True))
            if sp.hash_tensor(bank.payload) != old:
                raise ValueError("restore")
            buf.close()
        if used > cap:
            raise ValueError("cap exceeded")
        routes, scores = evaluate()
        stages.append(
            {
                "domain": d,
                "slot": slot,
                "evicted": evicted,
                "distance": distance,
                "moves": moves,
                "used": used,
                "routes": routes,
                "scores": scores,
            }
        )
    if any(not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("base drift")
    if a.save and not lora:
        with a.save.open("xb") as f:
            torch.save({"base": digest, "bank": bank.snapshot(), "seed": a.seed}, f)
    return {
        "base": digest,
        "width": width,
        "seed": a.seed,
        "arm": a.arm,
        "lookahead": a.lookahead,
        "pairs": a.pairs,
        "rate": a.rate,
        "steps": a.steps,
        "pilot": a.pilot,
        "rank": a.rank,
        "cap": cap,
        "threshold": a.threshold,
        "blocks": 0 if lora else len(bank.ids),
        "slots": len(adapters) if lora else bank.slots,
        "initial": initial,
        "stages": stages,
        "final": sum(scores) / 3,
        "stream": stream.hexdigest(),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch": torch.__version__,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "data"):
        p.add_argument(arg, type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--cap", type=int)
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--slots", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--short-eval", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--lookahead", type=int, choices=(1, 8), default=1)
    p.add_argument("--pairs", action="store_true")
    a = p.parse_args()
    if min(a.steps, a.cycles, a.rank, a.rate) <= 0:
        p.error("nonpositive parameter")
    print(json.dumps(run(a), allow_nan=False))
