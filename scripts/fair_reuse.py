"""Paired frozen-base evaluation. Keep scored windows outside all online decisions."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import mean

import selective_plasticity as sp
import torch
from control_router import ControlRouter
from control_study import schedule
from plasticity_frontier import windows
from rank_bank import Bank
from rank_study import data
from ternary_memory import BASES, CAPS

GRID = {
    **{f"eat{r}": [64, 128, 256] for r in (4, 20, 28)},
    **{f"bf{r}": [0.0015, 0.003, 0.006] for r in (4, 5)},
}
PRIMARY = ("eat20", "bf4")
LARGE = {"eat24": 128, "bf4": 0.003}


def update(bank, rate, rng):
    if bank.kind != "bf16":
        return bank.step(rate, rng)
    for group in bank.opt.param_groups:
        group["lr"] = rate
    params = list(bank.adapters[bank.active].parameters())
    before = [p.detach().clone() for p in params]
    bank.step(rate, rng)
    return sum(int((x != p).sum()) for x, p in zip(before, params, strict=True))


def cells(seed, rates=None):
    if 165 <= seed <= 166:
        for name, grid in GRID.items():
            for rate in grid:
                yield name, rate, "continuous"
    elif 167 <= seed <= 172:
        for name, grid in GRID.items():
            if rates[name] not in grid:
                raise ValueError("rate")
            for policy in (
                ("continuous", "fixed", "lru") if name in PRIMARY else ("continuous",)
            ):
                yield name, rates[name], policy
    elif 173 <= seed <= 174:
        for name, rate in LARGE.items():
            yield name, rate, "continuous"
    else:
        raise ValueError("seed")


def filename(seed, name, rate, policy):
    return f"{seed}-{name}-{rate}-{policy}.json"


def run(root, base, folder, seed, name, rate, policy, *, study=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    width = study.width if study else (768 if seed >= 173 else 208)
    digest, bpb, depth, heads = BASES[width]
    experiment = getattr(study, "experiment", None)
    if experiment:
        digest, bpb = experiment.checkpoint()
    if hashlib.sha256(base.read_bytes()).hexdigest() != digest:
        raise ValueError("base")
    src = torch.load(base, map_location="cpu", weights_only=True)
    if experiment:
        _, _, val, meta = sp.inputs(root)
        train, test = experiment.data(folder)
    else:
        train, test, meta, val = data(root, folder, 6, False)
        for domain in ("cmake", "vim"):
            for split, seq in (("train", train), ("eval", test)):
                x = torch.frombuffer(
                    bytearray((folder / domain / split).read_bytes()), dtype=torch.uint8
                ).long()
                seq.append(windows(x, 1024) if split == "eval" else x)
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    w = src["trits"].float() * (1 / math.sqrt(width))
    if meta != src["meta"] or sp.evaluate(model, w, val) != bpb:
        raise ValueError("base replay")
    kind, rank = (
        ("bf16", int(name[2:])) if name.startswith("bf") else ("rank", int(name[3:]))
    )
    bank_type = study.bank if study else Bank
    bank = bank_type(width, depth, 2, CAPS[width], kind, rank, seed)
    router = ControlRouter(policy, bank)
    if experiment:
        experiment.attach(bank)
    if any(bank.correction(j).count_nonzero() for j in range(2)):
        raise ValueError("nonzero initial product")
    mode = study.mode if study else ("transfer" if width == 768 else "memory")
    order, lengths = schedule(seed, mode)
    start = study.start if study else (0 if seed <= 166 else 256)
    size = 64 if study or width == 768 else 128
    ctx = [z[start : start + 8] for z in test]
    targets = [z[start + 8 : start + 8 + size] for z in test]

    @torch.no_grad()
    def score(j, alternate=False):
        if alternate:
            k = min(
                [-1] + [i for i, n in enumerate(router.visits) if n],
                key=lambda i: float(
                    sp.loss(model, w if i < 0 else w + bank.correction(i), ctx[j])
                ),
            )
        else:
            hist = torch.bincount(ctx[j][:, :64].flatten(), minlength=256).float() / 512
            k = router.nearest(hist)[1]
        return sp.evaluate(model, w if k < 0 else w + bank.correction(k), targets[j])

    with torch.no_grad():
        frozen = [sp.evaluate(model, w, z) for z in targets]
    rng, rounding = [torch.Generator().manual_seed(seed + i) for i in (800, 900)]
    stream = hashlib.sha256()
    per_stage = []
    cycles = []
    elapsed = 0
    t = 0
    for j, n in zip(order, lengths, strict=True):
        moves = 0
        started = time.monotonic()
        for _ in range(n):
            batch = sp.batch(train[j], rng)
            stream.update(batch.numpy().tobytes())

            @torch.no_grad()
            def predict(x=batch):
                scores = [
                    float(sp.loss(model, w + bank.correction(i), x)) for i in range(2)
                ] + [float(sp.loss(model, w, x))]

                if experiment:
                    experiment.observe(x, scores, router.visits)
                return scores

            router.observe(t, batch, bank, rate, predict)
            if experiment and router.events and router.events[-1]["step"] == t:
                experiment.event(router.events[-1])
            loss = sp.loss(model, w + bank.correction(bank.active, True), batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite")
            loss.backward()
            moves += update(bank, rate * router.multiplier, rounding)
            t += 1
        elapsed += time.monotonic() - started
        per_stage.append({"domain": j, "steps": n, "moves": moves, "after": score(j)})
        if len(per_stage) % 8 == 0:
            cycles.append([score(i) for i in range(8)])
    if any(not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("base drift")
    return {
        **(
            experiment.report(model, w, bank, router, ctx, targets)
            if experiment
            else {}
        ),
        **({"trace": bank.trace, "activations": bank.activations} if study else {}),
        "seed": seed,
        "name": name,
        "rate": rate,
        "arm": policy,
        "base": digest,
        "stream": stream.hexdigest(),
        "used": bank.used,
        "factors": bank.f,
        "steps": t,
        "start": start,
        "size": size,
        "frozen": frozen,
        "stages": per_stage,
        "cycles": cycles,
        "read": [score(i, True) for i in range(8)],
        "final": mean(cycles[-1]),
        "probes": router.probes,
        "events": router.events,
        "policy": router.details,
        "seconds": elapsed,
        "torch": torch.__version__,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("names", nargs="*", choices=None)
    a = p.parse_args()
    rates = (
        json.loads((a.folder / "rates.json").read_text())
        if 167 <= a.seed <= 172
        else None
    )
    jobs = list(cells(a.seed, rates))
    if set(a.names) - {k for k, _, _ in jobs}:
        p.error("unknown arm")
    for name, rate, policy in jobs[:: 1 if a.seed % 2 else -1]:
        if a.names and name not in a.names:
            continue
        path = a.folder / "runs" / filename(a.seed, name, rate, policy)
        if path.exists():
            raise FileExistsError(path)
        print("start", path.name, flush=True)
        row = run(a.root, a.base, a.folder / "data", a.seed, name, rate, policy)
        with path.open("x") as f:
            json.dump(row, f, allow_nan=False)
        print("done", path.name, row["final"], flush=True)
