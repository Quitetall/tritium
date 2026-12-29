"""Frozen-base block selection experiments. Validation never drives the policy."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from plasticity_frontier import LoRA, windows

BLOCK = 256
PERIOD = 25
ARMS = (
    "fixed",
    "ranked",
    "adaptive",
    "matched",
    "anneal",
    "reverse",
    "equal",
    "freeze",
    "pressure",
    "pressure_replay",
    "dense",
    "full",
    "lora",
    "bf16",
    "int8",
    "sticky",
    "narrow",
    "feedback",
    "fresh",
    "guided",
    "warm",
    "rms8",
    "probe",
    "replay",
    "static",
    "aligned",
)


def support(scores):
    """Effective number of equally energetic blocks, bounded by deployment budget."""
    x = scores.double()
    if not x.numel() or not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("invalid block energy")
    n = len(x)
    value = float(x.sum().square() / x.square().sum()) if x.any() else 0
    return max(1, round(0.01 * n), min(round(value), round(0.25 * n)))


def feedback(count, n, moves):
    """Grow under high transition pressure, shrink during quiet periods."""
    fraction = moves / (PERIOD * BLOCK * count)
    factor = min(1.25, max(0.75, math.sqrt(fraction / 0.01)))
    return max(round(0.01 * n), min(round(0.25 * n), round(count * factor)))


def choose(arm, score, order, step, steps, plan, old):
    n = len(score)
    count = round(n * 0.06)
    if arm == "full":
        count = n
    elif arm == "anneal":
        count = round(n * (1 - 0.94 * step / max(1, ((steps - 1) // PERIOD) * PERIOD)))
    elif arm in ("matched", "feedback", "guided", "fresh"):
        count = plan[step // PERIOD]
    elif arm in ("adaptive", "sticky", "narrow"):
        count = support(score)
        if arm == "narrow":
            count = min(count, round(n * 0.06))
    if not 0 < count <= n:
        raise ValueError("invalid budget")
    if arm in ("ranked", "adaptive", "sticky", "narrow", "guided", "warm"):
        key = score.clone()
        if arm == "sticky":
            key[old] *= 2
        order = torch.argsort(key, descending=True, stable=True)
    return order[:count].sort().values


def run(a):
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    src = torch.load(a.base, map_location="cpu", weights_only=True)
    w = src["trits"]
    width = src["model"]["pos"].shape[1]
    depth, heads, threads = {208: (3, 4, 1), 768: (7, 12, 4)}[width]
    expected = src["bpb"]
    if a.serial:
        ref = json.loads(a.serial.read_bytes())
        if (
            width != 768
            or ref["base"] != hashlib.sha256(a.base.read_bytes()).hexdigest()
            or ref["original"] != expected
            or ref["threads"] != 1
        ):
            raise ValueError("serial identity")
        expected = ref["serial"]
        threads = 1
    torch.set_num_threads(threads)
    _, text, wiki, meta = sp.inputs(a.root)
    if (
        src["meta"] != meta
        or w.shape != (8 * depth * width**2,)
        or w.dtype != torch.int8
        or w.abs().max() > 1
        or w.min() < -1
    ):
        raise ValueError("base mismatch")
    model = sp.Transformer(width, depth, heads)
    model.load_state_dict(src["model"])
    model.requires_grad_(False)
    scale = 1 / math.sqrt(width)
    base = w.float() * scale
    replay = sp.evaluate(model, base, wiki)
    if replay != expected:
        raise ValueError(("replay mismatch", replay, src["bpb"]))
    probing = a.arm in ("probe", "replay", "static", "aligned")
    objectives = []
    if probing:
        if a.domain:
            raise ValueError("probe expects WikiText")
        cut = len(text) * 9 // 10
        text, held = text[:cut], text[cut:]
        probe_rng = torch.Generator().manual_seed(a.seed + 1200)
    stages = [text]
    tests = [wiki]
    if a.domain:
        stages += [
            torch.frombuffer(
                bytearray((a.domain / "train").read_bytes()), dtype=torch.uint8
            ).long(),
            text,
        ]
        tests.append(
            windows(
                torch.frombuffer(
                    bytearray((a.domain / "eval").read_bytes()), dtype=torch.uint8
                ).long(),
                1024,
            )
        )
    steps = a.steps * len(stages)
    n = w.numel() // BLOCK
    rng, rounding, mask = [
        torch.Generator().manual_seed(a.seed + i) for i in (800, 900, 1000)
    ]
    order = torch.randperm(n, generator=mask)
    score = torch.zeros(n)
    ids = torch.empty(0, dtype=torch.long)
    state = torch.zeros((0, BLOCK), dtype=torch.int8)
    union = torch.zeros(n, dtype=torch.bool)
    correction = torch.zeros_like(w).view(-1, BLOCK)
    digest = hashlib.sha256(a.base.read_bytes()).hexdigest()
    plan = []
    tracker = None
    schedule_arms = ("reverse", "equal", "freeze", "pressure")
    if a.arm in schedule_arms:
        from adaptive_freeze import Reversals, schedule

        if steps % PERIOD:
            raise ValueError("expected whole periods")
        plan = schedule(n, steps // PERIOD, a.arm)
        if a.arm in ("freeze", "pressure"):
            tracker = Reversals(n)
    if a.arm in ("matched", "guided", "fresh", "replay", "pressure_replay"):
        ref = json.loads(a.plan.read_bytes())
        if (ref["arm"], ref["seed"], ref["steps"], ref["base"], ref["domain"]) != (
            "pressure"
            if a.arm == "pressure_replay"
            else "adaptive"
            if a.arm == "matched"
            else "probe"
            if a.arm == "replay"
            else "feedback",
            a.seed,
            steps,
            digest,
            bool(a.domain),
        ):
            raise ValueError("unpaired schedule")
        plan = ref["counts"]
    lora = a.arm in ("lora", "bf16", "int8", "rms8")
    if lora:
        adapter = LoRA(width, depth, 8)
        if a.arm == "bf16":
            adapter.bfloat16()
        if a.arm in ("int8", "rms8"):
            from adaptive_moments import BlockAdam

            optimizer = BlockAdam(list(adapter.parameters()), rms=a.arm == "rms8")
        else:
            optimizer = torch.optim.AdamW(
                adapter.parameters(), lr=0.003, weight_decay=0.0
            )
    device_update = None
    if a.ptx:
        if lora:
            raise ValueError("expected a carry arm")
        from adaptive_cuda import DeviceUpdate

        device_update = DeviceUpdate(a.ptx, w.numel())

    def effective():
        return (
            base + adapter().float()
            if lora
            else (w.float() + 0.5 * correction.flatten()) * scale
        )

    @torch.no_grad()
    def assess():
        return [sp.evaluate(model, effective(), test) for test in tests]

    if not torch.equal(effective(), base):
        raise ValueError("initial adapter")
    counts = []
    changes = []
    masks = []
    curve = [assess()]
    peak = 0
    last_moves = 0
    moves = 0
    for i in range(steps):
        if lora:
            optimizer.zero_grad(set_to_none=True)
        active = effective().requires_grad_()
        loss = sp.loss(model, active, sp.batch(stages[i // a.steps], rng))
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        if lora:
            optimizer.step()
        else:
            grad = active.grad.view(-1, BLOCK)
            if a.arm in ("ranked", "adaptive", "sticky", "narrow", "guided", "warm"):
                score.lerp_(grad.square().mean(1), 0.1)
            if i % PERIOD == 0:
                if a.arm == "feedback":
                    plan.append(
                        feedback(len(ids), n, moves - last_moves)
                        if i
                        else round(0.06 * n)
                    )
                    last_moves = moves
                if a.arm == "fresh" and i:
                    order = torch.randperm(n, generator=mask)
                if a.arm == "probe" or (a.arm == "aligned" and i == 0):
                    from adaptive_probe import project

                    probe_weight = effective().requires_grad_()
                    sp.loss(model, probe_weight, sp.batch(held, probe_rng)).backward()
                    priority, budget, values = project(
                        grad, probe_weight.grad.view_as(grad), score, order, i == 0
                    )
                    objectives.append(values)
                    new = (
                        priority[: budget if a.arm == "probe" else round(0.06 * n)]
                        .sort()
                        .values
                    )
                elif a.arm == "dense":
                    new = order.sort().values
                elif a.arm in schedule_arms:
                    target = plan[i // PERIOD]
                    if tracker and i:
                        new = tracker.select(ids, target if a.arm == "freeze" else None)
                    else:
                        new = order[:target].sort().values
                elif a.arm == "aligned":
                    new = ids
                elif a.arm in ("replay", "pressure_replay"):
                    new = order[: plan[i // PERIOD]].sort().values
                elif a.arm == "warm" and i != PERIOD:
                    new = ids if i else order[: round(0.06 * n)].sort().values
                else:
                    new = choose(a.arm, score, order, i, steps, plan, ids)
                if ids.numel():
                    state = sp.transfer(state, ids, new)
                else:
                    state = torch.zeros((len(new), BLOCK), dtype=torch.int8)
                changes.append(
                    len(new) - int(torch.isin(new, ids, assume_unique=True).sum())
                )
                ids = new
                counts.append(len(ids))
                masks.append(sp.hash_tensor(ids))
                union[ids] = True
                peak = max(
                    peak,
                    state.nbytes
                    + ids.nbytes
                    + (
                        score.nbytes
                        if a.arm
                        in (
                            "probe",
                            "aligned",
                            "ranked",
                            "adaptive",
                            "sticky",
                            "narrow",
                            "guided",
                            "warm",
                        )
                        else 0
                    ),
                )
            rate = 256 if a.arm == "full" else a.rate
            prev = correction[ids]
            g = grad * scale * 0.5
            if device_update:
                twin = torch.Generator().set_state(rounding.get_state())
                draws = torch.rand(state.shape, dtype=torch.float64, generator=twin)
                previous = state
            updated, state = sp.carry(prev, g[ids], state, 8, rate, rounding)
            if device_update:
                updated, state = device_update(
                    ids, g, rate, previous, draws, updated, state, correction
                )
            correction[ids] = updated
            if tracker:
                tracker.observe(ids, prev, updated)
            moves += int((prev != updated).sum())
        if (i + 1) % a.steps == 0:
            curve.append(assess())
    if any(not torch.equal(v, src["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("frozen drift")
    if lora:
        peak = sum(
            v.nbytes
            for s in optimizer.state.values()
            for v in s.values()
            if torch.is_tensor(v)
        )
    if device_update:
        device_update.close()
    return {
        "arm": a.arm,
        "seed": a.seed,
        "base": digest,
        "steps": steps,
        "domain": bool(a.domain),
        "blocks": n,
        "counts": counts,
        "changes": changes,
        "masks": masks,
        "objectives": objectives,
        "union": int(union.sum()),
        "moves": moves,
        "curve": curve,
        "peak_state": peak + (tracker.nbytes if tracker else 0),
        "adapter": sum(p.nbytes for p in adapter.parameters()) if lora else w.nbytes,
        "cuda": bool(a.ptx),
        "final": curve[-1][0],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base"):
        p.add_argument(arg, type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("--rate", type=int, choices=(256, 1024), default=1024)
    p.add_argument("--steps", type=int, default=500)
    for arg in ("plan", "domain", "ptx", "serial"):
        p.add_argument("--" + arg, type=Path)
    a = p.parse_args()
    if a.steps < 1 or (
        a.arm in ("matched", "guided", "fresh", "replay", "pressure_replay")
    ) != (a.plan is not None):
        p.error("invalid steps or missing paired schedule")
    print(json.dumps(run(a), allow_nan=False))
