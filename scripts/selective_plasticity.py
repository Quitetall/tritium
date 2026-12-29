"""Pretrain a ternary WikiText base and compare residual adaptation in fresh processes."""

import argparse
import hashlib
import json
import math
import resource
import time
from pathlib import Path

import torch
from paper_training import carry, loss, pack
from wikitext_carry import CONTEXT, Transformer, corpus

WIDTH = 208
DEPTH = 3
N = DEPTH * 8 * WIDTH**2
BLOCK = 256
BATCH = 8
ARMS = (
    "pretrain",
    "none",
    "shared",
    "ste",
    "carry4",
    "carry8",
    "carry32",
    "sgd",
    "joint",
    "dynamic",
    "random",
    "only8",
    "fixed-random",
)


def hash_tensor(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def inputs(root):
    raw, train = corpus(root, "train")
    val, valid = corpus(root, "validation")
    if (
        train["sha256"]
        != "c58d555a94ada0882d1e8c0b3dc7ba68e1c269da5ad9e7a057300245d130c4e8"
        or valid["sha256"]
        != "714a24a5de7459876f7cfdc64837e551dd7cde2a51f95b763ee083fff273e307"
    ):
        raise ValueError("unexpected WikiText split")
    x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    y = torch.frombuffer(bytearray(val), dtype=torch.uint8).long()
    n = len(y) // (CONTEXT + 1)
    windows = y[: n * (CONTEXT + 1)].view(n, -1)[torch.linspace(0, n - 1, 1024).long()]
    cut = len(x) * 3 // 4
    return (
        x[:cut],
        x[cut:],
        windows,
        {
            "train": train,
            "validation": valid,
            "cut": cut,
            "window_sha": hash_tensor(windows),
        },
    )


@torch.no_grad()
def evaluate(model, w, y):
    return (
        sum(float(loss(model, w, z)) * len(z) for z in y.split(32))
        / len(y)
        / math.log(2)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("--freeze-shared", action="store_true")
    p.add_argument(
        "--save", type=Path, help="new inference checkpoint, verified by reload"
    )
    a = p.parse_args()
    if a.freeze_shared and a.arm in ("none", "pretrain", "shared"):
        p.error("requested arm needs shared parameters or has no updates")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    pre, adapt, y, meta = inputs(a.root)
    model = Transformer(WIDTH, DEPTH)
    w = torch.randint(-1, 2, (N,), dtype=torch.int8)
    if a.arm == "pretrain":
        if a.checkpoint.exists():
            raise FileExistsError(a.checkpoint)
        train_base(model, w, pre, y, meta, a)
    else:
        saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        if (
            saved["meta"] != meta
            or saved["trits"].shape != (N,)
            or saved["trits"].dtype != torch.int8
            or not (saved["trits"].abs() <= 1).all()
        ):
            raise ValueError("checkpoint drift")
        model.load_state_dict(saved["model"])
        if a.arm != "random":
            w = saved["trits"]
        adapt_base(model, w, adapt, y, meta, a, saved["bpb"])


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def batch(text, rng):
    starts = torch.randint(len(text) - CONTEXT, (BATCH,), generator=rng)
    return text[starts[:, None] + torch.arange(CONTEXT + 1)]


def train_base(
    model, w, text, y, meta, a, *, steps=3000, snapshots=(), projection_rate=80
):
    if (
        steps <= 0
        or steps % 500
        or any(i <= 0 or i >= steps or i % 500 for i in snapshots)
    ):
        raise ValueError("invalid checkpoint interval")
    rng = torch.Generator().manual_seed(a.seed + 700)
    master = w.float()
    scale = 1 / math.sqrt(model.width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)
    initial = w.clone()
    start = time.monotonic()
    emit(
        meta=meta,
        arm=a.arm,
        seed=a.seed,
        torch=torch.__version__,
        params=w.numel() + sum(p.numel() for p in model.parameters()),
        initial=evaluate(model, w.float() * scale, y),
    )
    for i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        active = (w.float() * scale).requires_grad_()
        value = loss(model, active, batch(text, rng))
        value.backward()
        opt.step()
        master -= projection_rate * scale * active.grad
        w = master.round().clamp(-1, 1).to(torch.int8)
        if i % 500 == 0:
            bpb = evaluate(model, w.float() * scale, y)
            emit(
                step=i,
                bpb=bpb,
                changed=int((w != initial).sum()),
                seconds=time.monotonic() - start,
            )
            if i in snapshots:
                save_base(
                    a.checkpoint.with_suffix(f".{i}.pt"), model, w, bpb, meta, a.seed
                )
    save_base(a.checkpoint, model, w, bpb, meta, a.seed)


def save_base(path, model, w, bpb, meta, seed):
    with path.open("xb") as f:
        torch.save(
            {
                "model": model.state_dict(),
                "trits": w,
                "bpb": bpb,
                "meta": meta,
                "seed": seed,
            },
            f,
        )
    emit(
        trits=hash_tensor(w),
        checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def active_mask(score):
    # Always revisit dormant blocks. A dropped block loses its residual,
    # while the learned ternary correction itself persists.
    return (
        torch.argsort(score, descending=True, stable=True)[: len(score) // 4]
        .sort()
        .values
    )


def transfer(old, ids, new):
    positions = torch.searchsorted(ids, new).clamp_max(len(ids) - 1)
    return torch.where((ids[positions] == new)[:, None], old[positions], 0)


def adapt_base(model, w, text, y, meta, a, baseline):
    rng = torch.Generator().manual_seed(a.seed + 800)
    rnd = torch.Generator().manual_seed(a.seed + 900)
    train_shared = not a.freeze_shared and a.arm not in ("none", "only8")
    change = a.arm not in ("none", "shared")
    opt = (
        torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0)
        if train_shared
        else None
    )
    model.requires_grad_(train_shared)
    scale = 1 / math.sqrt(model.width)
    initial_hash = hash_tensor(w)
    extra = torch.zeros_like(w) if change else torch.empty(0)
    if a.arm == "sgd":
        extra = extra.float()
    bits = {
        "carry4": 4,
        "carry8": 8,
        "only8": 8,
        "random": 8,
        "joint": 8,
        "dynamic": 8,
        "fixed-random": 8,
    }.get(a.arm, 32)
    state = pack(torch.zeros_like(extra), bits) if change else torch.empty(0)
    if a.arm == "ste":
        state = extra.float()
    if a.arm == "sgd":
        state = torch.empty(0)
    coarse = torch.zeros_like(w) if a.arm == "joint" else torch.empty(0)
    ids = score = torch.empty(0)
    sparse = a.arm in ("dynamic", "fixed-random")
    masks = torch.Generator().manual_seed(a.seed + 1000)
    if sparse:
        score = torch.zeros(N // BLOCK)
        ids = torch.arange(N // BLOCK // 4)
        state = torch.zeros((len(ids), BLOCK), dtype=torch.int8)

    def effective():
        return (w.float() + 0.5 * extra if change else w.float()) * scale

    initial = evaluate(model, effective(), y)
    if a.arm != "random" and baseline != initial:
        raise ValueError("pretrained loss mismatch")
    emit(
        arm=a.arm,
        seed=a.seed,
        base=initial_hash,
        checkpoint=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        initial=initial,
        reference=baseline,
        train_shared=train_shared,
        meta=meta,
    )
    target = baseline - 0.02
    crossed = None
    elapsed = 0.0
    switches = 0
    changes = 0
    coarse_moves = 0
    admitted = set()
    for i in range(1, 501 if a.arm != "none" else 2):
        start = time.monotonic()
        if opt:
            opt.zero_grad(set_to_none=True)
        active = effective().requires_grad_(change)
        data = batch(text, rng)
        if a.arm != "none":
            value = loss(model, active, data)
            value.backward()
            if opt:
                opt.step()
        if change:
            grad = active.grad * scale
            g = grad * 0.5
            if a.arm == "joint":
                old = w
                w, coarse = carry(w, grad, coarse, 8, 16, rnd)
                coarse_moves += int((w != old).sum())
            if sparse:
                gradients = g.view(-1, BLOCK)
                if a.arm == "dynamic":
                    score.lerp_(gradients.square().mean(1), 0.1)
                if i == 1 or (a.arm == "dynamic" and (i - 1) % 25 == 0):
                    new = (
                        active_mask(score)
                        if a.arm == "dynamic"
                        else torch.randperm(len(score), generator=masks)[: len(ids)]
                        .sort()
                        .values
                    )
                    if i != 1:
                        switches += int((~torch.isin(new, ids)).sum())
                    state = transfer(state, ids, new)
                    ids = new
                    admitted.update(ids.tolist())
                matrix = extra.view(-1, BLOCK)
                prev = matrix[ids]
                update, state = carry(prev, gradients[ids], state, 8, 256, rnd)
                matrix[ids] = update
                changes += int((prev != update).sum())
            else:
                prev = extra
                if a.arm == "ste":
                    state -= 256 * g
                    extra = state.round().clamp(-1, 1).to(torch.int8)
                elif a.arm == "sgd":
                    extra = (extra - 256 * g).clamp(-1, 1)
                else:
                    extra, state = carry(extra, g, state, bits, 256, rnd)
                changes += int((prev != extra).sum())
        elapsed += time.monotonic() - start
        if i % 100 == 0 or a.arm == "none":
            bpb = evaluate(model, effective(), y)
            if crossed is None and bpb <= target:
                crossed = {"step": i, "seconds": elapsed}
            emit(step=0 if a.arm == "none" else i, bpb=bpb, seconds=elapsed)
    if a.arm != "joint" and initial_hash != hash_tensor(w):
        raise ValueError("frozen base mutated")
    shared = (
        sum(
            v.nbytes
            for s in opt.state.values()
            for v in s.values()
            if torch.is_tensor(v)
        )
        if opt
        else 0
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    saved_hash = None
    if a.save:
        saved_hash = save_and_verify(a, model, w, extra, y, bpb, train_shared)
    emit(
        arm=a.arm,
        seed=a.seed,
        final=bpb,
        saved_hash=saved_hash,
        base_end=hash_tensor(w),
        extra_end=hash_tensor(extra),
        base_moves=coarse_moves,
        changes=changes,
        switches=switches,
        blocks_seen=len(admitted),
        crossed=crossed,
        target=target,
        projection_state=state.nbytes + coarse.nbytes + score.nbytes + ids.nbytes,
        shared_state=shared,
        projection_bytes=w.nbytes + extra.nbytes,
        elapsed=elapsed,
        peak_kib=peak,
    )


def save_and_verify(a, model, w, extra, y, bpb, train_shared):
    if not train_shared:
        source = torch.load(a.checkpoint, weights_only=True, map_location="cpu")
        if any(
            not torch.equal(t, source["model"][k])
            for k, t in model.state_dict().items()
        ):
            raise ValueError("shared parameter drift")
    with a.save.open("xb") as stream:
        torch.save(
            {
                "arm": a.arm,
                "seed": a.seed,
                "trits": w,
                "correction": extra,
                "model": model.state_dict(),
                "bpb": bpb,
            },
            stream,
        )
    loaded = torch.load(a.save, map_location="cpu", weights_only=True)
    restored = Transformer(WIDTH, DEPTH)
    restored.load_state_dict(loaded["model"])
    projection = loaded["trits"].float()
    if loaded["correction"].numel():
        projection = projection + 0.5 * loaded["correction"]
    if evaluate(restored, projection * (1 / math.sqrt(WIDTH)), y) != bpb:
        raise ValueError("checkpoint replay drift")
    return hashlib.sha256(a.save.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
