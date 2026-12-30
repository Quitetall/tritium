"""Compare adapters on an identical unlabeled sequence, excluding evaluation from control."""

import argparse
import hashlib
import json
import math
import random
import resource
import time
from pathlib import Path

import selective_plasticity as sp
import torch
from plasticity_frontier import windows
from rank_bank import KINDS, Bank
from rank_router import Router
from ternary_memory import BASES, CAPS


def data(root, folder, domains, pilot):
    _, wiki, valid, meta = sp.inputs(root)
    train = [wiki]
    test = [valid]
    for name in ("rust", "python", "docs", "manual", "headers")[: domains - 1]:

        def read(split, name=name):
            return torch.frombuffer(
                bytearray((folder / name / split).read_bytes()), dtype=torch.uint8
            ).long()

        train.append(read("train"))
        test.append(windows(read("eval"), 1024))
    if pilot:
        test = [windows(x[len(x) * 9 // 10 :], 1024) for x in train]
        train = [x[: len(x) * 9 // 10] for x in train]
    return train, test, meta, valid


def sequence(seed, mode):
    if mode == "extended":
        rng = random.Random(seed)
        first = list(range(6))
        second = first.copy()
        rng.shuffle(first)
        rng.shuffle(second)
        if first[-1] == second[0]:
            second[0], second[1] = second[1], second[0]
        lengths = list(range(60, 127, 6))
        rng.shuffle(lengths)
        return first + second, lengths
    if mode == "stress":
        lengths = [45, 57, 69, 81, 93, 105, 117, 129, 141]
        random.Random(seed).shuffle(lengths)
        return [0, 1, 2, 3, 1, 3, 0, 2, 0], lengths
    length = {"pilot": 30, "small": 80, "large": 24, "long": 100, "smoke": 3}[mode]
    order = [0, 1, 2, 1, 0] if seed % 2 else [0, 2, 1, 2, 0]
    return order, [length] * len(order)


def run(a, bank_type=Bank, router_type=Router, variant=None):
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    src = torch.load(a.base, map_location="cpu", weights_only=True)
    width = src["model"]["pos"].shape[1]
    digest, bpb, depth, heads = BASES[width]
    if hashlib.sha256(a.base.read_bytes()).hexdigest() != digest:
        raise ValueError("wrong base")
    order, lengths = sequence(a.seed, a.mode)
    domains = len(set(order))
    train, tests, meta, valid = data(a.root, a.data, domains, a.mode == "pilot")
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float() * (1 / math.sqrt(width))
    if src["meta"] != meta or sp.evaluate(model, w, valid) != bpb:
        raise ValueError("replay")
    cap = a.cap or CAPS[width]
    bank = bank_type(
        width,
        depth,
        a.slots,
        cap,
        a.kind,
        a.rank,
        a.seed,
        **({} if variant is None else {"variant": variant}),
    )
    bank.sparse_rate = a.sparse_rate
    bank.gain = a.gain
    router = router_type(a.slots, a.policy)
    if a.restrict:
        if a.kind not in ("rank", "bf16") or (
            a.rank != 4 and not (a.kind == "rank" and a.rank == 24)
        ):
            raise ValueError("unsupported coverage control")
        count = 700 if width == 208 else 5700
        allowed = (
            torch.randperm(
                w.numel() // 256, generator=torch.Generator().manual_seed(a.seed + 1000)
            )[:count]
            .sort()
            .values.int()
        )
        bank.used += allowed.nbytes
        if bank.used > cap:
            raise ValueError("mask exceeds cap")

    def correction(slot, training=False):
        x = bank.correction(slot, training)
        if a.restrict:
            y = torch.zeros_like(x).view(-1, 256)
            y[allowed.long()] = x.view(-1, 256)[allowed.long()]
            x = y.flatten()
        return x

    rng, rounding = [torch.Generator().manual_seed(a.seed + i) for i in (800, 900)]
    t = 0
    stream = hashlib.sha256()
    if variant is not None and bank.correction(0).count_nonzero():
        raise ValueError("initial drift")
    start = time.monotonic()
    moves = 0
    bypassed = 0
    for domain, length in zip(order, lengths, strict=True):
        for j in range(length):
            batch = sp.batch(train[domain], rng)
            stream.update(batch.numpy().tobytes())
            if a.policy == "label":
                if not j:
                    bank.activate(domain, a.rate)
            else:

                @torch.no_grad()
                def predict(x=batch):
                    return [
                        float(sp.loss(model, w + correction(i), x))
                        for i in range(a.slots)
                    ] + [float(sp.loss(model, w, x))]

                router.observe(t, batch, bank, a.rate, predict)
            if a.policy in ("protect", "guard", "retry") and router.current < 0:
                bypassed += 1
                t += 1
                continue
            loss = sp.loss(model, w + correction(bank.active, True), batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            moves += bank.step(a.rate, rounding)
            t += 1
    elapsed = time.monotonic() - start
    if a.save:
        from rank_image import decode, encode

        trace = router.events
        raw = encode(bank, router, t, a.rate)
        with a.save.open("xb") as f:
            f.write(raw)
        bank, router, _, _ = decode(a.save.read_bytes(), cap)
        router.events = trace
        if encode(bank, router, t, a.rate) != raw:
            raise ValueError("image drift")
    size = 64 if width == 768 or a.mode in ("smoke", "pilot") else 256
    scores = []
    readouts = []
    routes = []
    coverage = []
    magnitude = []
    with torch.no_grad():
        for d, x in enumerate(tests):
            h = torch.bincount(x[:8, :64].flatten(), minlength=256).float() / 512
            slot = d if a.policy == "label" else router.nearest(h)[1]
            routes.append(slot)
            delta = correction(slot)
            magnitude.append(
                [
                    float((delta.abs() >= threshold).float().mean())
                    for threshold in (1e-4, 1e-3)
                ]
            )
            coverage.append(float((delta != 0).float().mean()))
            scores.append(sp.evaluate(model, w + delta, x[8 : 8 + size]))
            if a.read:
                choices = [i for i, n in enumerate(router.visits) if n] + [-1]
                losses = [
                    float(sp.loss(model, w if i < 0 else w + correction(i), x[:8]))
                    for i in choices
                ]
                chosen = choices[losses.index(min(losses))]
                readouts.append(
                    {
                        "slot": chosen,
                        "losses": losses,
                        "bpb": sp.evaluate(
                            model,
                            w if chosen < 0 else w + correction(chosen),
                            x[8 : 8 + size],
                        ),
                    }
                )
    if any(not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("frozen drift")
    diagnostic = None
    if a.bench:
        from rank_timing import benchmark

        diagnostic = benchmark(model, w, bank, router, tests)
    return {
        "probes": getattr(router, "probes", 0),
        "variant": variant,
        "first": getattr(bank, "first", None),
        "merge_errors": getattr(bank, "merge_errors", []),
        "bench": diagnostic,
        "bypassed": bypassed,
        "readouts": readouts,
        "sparse_rate": a.sparse_rate,
        "gain": a.gain,
        "base": digest,
        "restrict": a.restrict,
        "seed": a.seed,
        "kind": a.kind,
        "policy": a.policy,
        "mode": a.mode,
        "rank": a.rank,
        "rate": a.rate,
        "slots": a.slots,
        "cap": cap,
        "used": bank.used,
        "blocks": bank.blocks,
        "factors": bank.f,
        "events": router.events,
        "stream": stream.hexdigest(),
        "moves": moves,
        "seconds": elapsed,
        "tokens": t * 512,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "order": order,
        "lengths": lengths,
        "scores": scores,
        "final": sum(scores) / domains,
        "routes": routes,
        "coverage": coverage,
        "magnitude": magnitude,
        "torch": torch.__version__,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "data"):
        p.add_argument(arg, type=Path)
    p.add_argument("seed", type=int)
    p.add_argument(
        "mode", choices=("smoke", "pilot", "small", "large", "long", "stress")
    )
    p.add_argument("kind", choices=KINDS)
    p.add_argument("rate", type=float)
    p.add_argument("--cap", type=int)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--slots", type=int, default=3)
    p.add_argument(
        "--policy",
        choices=("lru", "utility", "merge", "label", "admit", "protect"),
        default="lru",
    )
    p.add_argument("--restrict", action="store_true")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--sparse-rate", type=float)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--save", type=Path)
    p.add_argument("--read", action="store_true")
    a = p.parse_args()
    if a.sparse_rate is not None and (a.kind != "mixed" or a.sparse_rate <= 0):
        p.error("split rates require mixed")
    if a.bench and (a.policy == "label" or a.restrict):
        p.error("bench expects unrestricted online routing")
    if (
        a.rate <= 0
        or (a.policy == "label" and a.slots < len(set(sequence(a.seed, a.mode)[0])))
        or (a.policy == "merge" and a.slots < 2)
    ):
        p.error("invalid configuration")
    print(json.dumps(run(a), allow_nan=False))
