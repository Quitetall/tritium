"""Compare sparse correction masks on a matched ternary starting point."""

import argparse
import hashlib
import resource
import time

import selective_plasticity as sp
import torch


def choose(rule, scores, ids, step, rng):
    if step > 1 and (rule.startswith("fixed") or (step - 1) % 25):
        return ids
    if rule.endswith("random"):
        return torch.randperm(len(scores), generator=rng)[: len(ids)].sort().values
    return sp.active_mask(scores)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    _, text, y, meta = sp.inputs(a.root)
    model = sp.Transformer(sp.WIDTH, sp.DEPTH)
    saved = torch.load(a.checkpoint, weights_only=True, map_location="cpu")
    if saved["meta"] != meta:
        raise ValueError("unexpected split")
    model.load_state_dict(saved["model"])
    w = saved["trits"]
    scale = sp.WIDTH**-0.5

    def weights():
        return (w.float() + 0.5 * extra) * scale

    extra = torch.zeros_like(w)
    ids = torch.arange(sp.N // sp.BLOCK // 4)
    state = torch.zeros((len(ids), sp.BLOCK), dtype=torch.int8)
    score = torch.zeros(sp.N // sp.BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0)
    rnd = torch.Generator().manual_seed(a.seed + 900)
    batches = torch.Generator().manual_seed(a.seed + 800)
    masks = torch.Generator().manual_seed(a.seed + 1000)
    initial = sp.evaluate(model, weights(), y)
    if initial != saved["bpb"]:
        raise ValueError("start drift")
    seen = set()
    elapsed = 0.0
    switches = 0
    sp.emit(
        arm=a.arm,
        seed=a.seed,
        initial=initial,
        base=sp.hash_tensor(w),
        checkpoint=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
    )
    for step in range(1, 501):
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        active = weights().requires_grad_()
        value = sp.loss(model, active, sp.batch(text, batches))
        value.backward()
        opt.step()
        grad = (active.grad * scale * 0.5).view(-1, sp.BLOCK)
        if not a.arm.endswith("random"):
            score.lerp_(grad.square().mean(1), 0.1)
        new = choose(a.arm, score, ids, step, masks)
        if new is not ids:
            if step != 1:
                switches += int((~torch.isin(new, ids)).sum())
            state = sp.transfer(state, ids, new)
            ids = new
            seen.update(ids.tolist())
        matrix = extra.view(-1, sp.BLOCK)
        matrix[ids], state = sp.carry(matrix[ids], grad[ids], state, 8, 256, rnd)
        elapsed += time.monotonic() - start
        if step % 100 == 0:
            bpb = sp.evaluate(model, weights(), y)
            sp.emit(step=step, bpb=bpb, seconds=elapsed)
    sp.emit(
        arm=a.arm,
        seed=a.seed,
        final=bpb,
        base_end=sp.hash_tensor(w),
        extra_end=sp.hash_tensor(extra),
        switches=switches,
        blocks_seen=len(seen),
        projection_state=state.nbytes + score.nbytes + ids.nbytes,
        elapsed=elapsed,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "arm", choices=["fixed-random", "fixed-first", "rotate-random", "dynamic"]
    )
    p.add_argument("seed", type=int)
    run(p.parse_args())
