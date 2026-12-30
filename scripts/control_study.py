"""One seed per BLUT node. The optimizer never sees evaluation data or boundaries."""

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
from control_bank import VARIANTS, ControlBank
from plasticity_frontier import windows
from rank_study import data
from ternary_memory import BASES, CAPS

POLICIES = ("lru", "history", "continuous", "trial", "future", "joint", "bf16")
ALT = "4a4c2d3ac55342568c2178db3d98e12f16efd9870d0cfd73f697f42c607c6b6a"


def schedule(seed, mode):
    if mode in ("memory", "transfer"):
        rng = random.Random(seed)
        order = []
        for _ in range(3):
            perm = list(range(8))
            rng.shuffle(perm)
            if order and order[-1] == perm[0]:
                perm.reverse()
            order += perm
        lengths = list(range(60, 108, 2)) if mode == "memory" else list(range(28, 52))
        rng.shuffle(lengths)
        return order, lengths
    return ([0, 1, 2, 1, 0] if seed % 2 else [0, 2, 1, 2, 0]), [
        80 if mode == "small" else 24
    ] * 5


def run(root, base, folder, seed, mode, arm, override=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    src = torch.load(base, map_location="cpu", weights_only=True)
    width = src["model"]["pos"].shape[1]
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    primary, bpb, depth, heads = BASES[width]
    if digest == ALT:
        bpb = 2.896652371044136
    elif digest != primary:
        raise ValueError("base")
    stream_seed = 154 if mode == "transfer" else seed
    order, lengths = schedule(stream_seed, mode)
    memory = mode in ("memory", "transfer")
    train, test, meta, val = data(root, folder, 6 if memory else 3, False)
    if memory:
        for name in ("cmake", "vim"):
            for split, seq in [("train", train), ("eval", test)]:
                x = torch.frombuffer(
                    bytearray((folder / name / split).read_bytes()), dtype=torch.uint8
                ).long()
                seq.append(windows(x, 1024) if split == "eval" else x)
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float() * (1 / math.sqrt(width))
    if meta != src["meta"] or sp.evaluate(model, w, val) != bpb:
        raise ValueError("replay mismatch")
    variant = ("bf16" if arm == "bf16" else "base") if memory else arm
    cap = CAPS[width]
    bank = ControlBank(width, depth, 2 if memory else 3, cap, variant, stream_seed)
    if memory:
        from control_router import ControlRouter

        router = ControlRouter("history" if arm == "bf16" else arm, bank)
    else:
        from rank_router import Router

        router = Router(3, "lru")
    if bank.correction(0).count_nonzero():
        raise ValueError("initial drift")
    rate = override or (0.003 if variant == "bf16" else 128)
    rng, rounding = [torch.Generator().manual_seed(stream_seed + x) for x in (800, 900)]
    digest_stream = hashlib.sha256()
    i = moves = 0
    skipped = 0
    started = time.monotonic()
    for domain, length in zip(order, lengths, strict=True):
        for _ in range(length):
            batch = sp.batch(train[domain], rng)
            digest_stream.update(batch.numpy().tobytes())

            @torch.no_grad()
            def predict(x=batch):
                return [
                    float(sp.loss(model, w + bank.correction(k), x))
                    for k in range(bank.slots)
                ] + [float(sp.loss(model, w, x))]

            router.observe(i, batch, bank, rate, predict)
            if memory and router.multiplier == 0:
                skipped += 1
                i += 1
                continue
            loss = sp.loss(model, w + bank.correction(bank.active, True), batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite")
            loss.backward()
            moves += bank.step(rate * (router.multiplier if memory else 1), rounding)
            i += 1
    seconds = time.monotonic() - started
    if memory:
        router.finish(bank)
    scores = []
    coverage = []
    routes = []
    read = []
    size = 128 if width == 208 else 64
    with torch.no_grad():
        for domain, x in enumerate(test):
            h = torch.bincount(x[:8, :64].flatten(), minlength=256).float() / 512
            k = router.nearest(h)[1]
            routes.append(k)
            delta = bank.correction(k)
            coverage.append(
                [float((delta.abs() > eps).float().mean()) for eps in (0.0, 1e-4, 1e-3)]
            )
            scores.append(sp.evaluate(model, w + delta, x[8 : 8 + size]))
            if memory:
                choices = [j for j, n in enumerate(router.visits) if n] + [-1]
                chosen = min(
                    choices,
                    key=lambda j: float(
                        sp.loss(model, w if j < 0 else w + bank.correction(j), x[:8])
                    ),
                )
                read.append(
                    sp.evaluate(
                        model,
                        w if chosen < 0 else w + bank.correction(chosen),
                        x[8 : 8 + size],
                    )
                )
    if bank.used + bank.reserve > cap or any(
        not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()
    ):
        raise ValueError("budget or base")
    return {
        "seed": seed,
        "arm": arm,
        "mode": mode,
        "base": digest,
        "width": width,
        "rank": bank.rank,
        "used": bank.used + bank.reserve,
        "cap": cap,
        "steps": i,
        "moves": moves,
        "skipped": skipped,
        "first": bank.initial_gradient,
        "diagnostics": bank.stats,
        "events": router.events,
        "policy": getattr(router, "details", []),
        "probes": getattr(router, "probes", 0),
        "routes": routes,
        "scores": scores,
        "read": read,
        "coverage": coverage,
        "final": sum(scores) / len(scores),
        "order": order,
        "lengths": lengths,
        "stream": digest_stream.hexdigest(),
        "seconds": seconds,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch": torch.__version__,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("mode", choices=("small", "large", "memory", "transfer"))
    p.add_argument("arms", nargs="*")
    p.add_argument("--rate", type=int, choices=(16, 32, 64))
    a = p.parse_args()
    if a.rate and a.mode != "small":
        p.error("rates are small-panel controls")
    allowed = POLICIES if a.mode in ("memory", "transfer") else VARIANTS
    if a.mode == "memory" and a.seed >= 159:
        allowed = ("lru", "history", "continuous", "slow", "restart", "resume")
    if a.mode == "memory" and a.seed >= 162:
        allowed = ("lru", "history", "continuous", "fixed", "current", "recency")
    elif a.mode == "memory" and a.seed < 159:
        allowed = (*POLICIES, "fixed", "current", "recency")
    if a.mode == "small" and not a.rate:
        allowed = (*VARIANTS, "rounding")
    target = a.folder / (f"rate{a.rate}" if a.rate else a.mode)
    target.mkdir(exist_ok=True)
    for arm in a.arms or allowed:
        if arm not in allowed:
            raise ValueError(arm)
        path = target / f"{a.seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        print("start", a.mode, a.seed, arm, flush=True)
        record = run(a.root, a.base, a.folder / "data", a.seed, a.mode, arm, a.rate)
        with path.open("x") as f:
            json.dump(record, f, allow_nan=False)
        print("done", a.mode, a.seed, arm, record["final"], flush=True)
