"""Checked SM89 research path. All routing, slot changes and factor updates stay on device."""

import argparse
import ctypes as c
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from adaptive_cuda import check
from rank_bank import Bank, product
from rank_router import Router
from ternary_memory import BASES

IMAGE = "5b2ce4ab94a31b0acc5e4490ebb90fd9917f06eda3fb854b30ca7b5c45d4a4ce"


def inputs():
    # Four synthetic byte distributions exercise similarity merge and eviction.
    batches = []
    for k in range(4):
        batch = torch.full((8, 65), k, dtype=torch.long)
        if k == 1:
            batch[:, 1:52] = 0
        batches.extend([batch] * 36)
    return torch.stack(batches)


def expected(samples):
    router = Router(2, "merge")
    bank = Bank(208, 3, 2, 368640, "rank", 4, 117)
    rows = []
    for i, b in enumerate(samples):
        before = len(router.events)
        router.observe(i, b, bank, 32.0)
        event = router.events[-1] if len(router.events) > before else None
        action = (
            ["", "reuse", "allocate", "merge", "evict"].index(event["action"])
            if event
            else 0
        )
        rows.append([router.current, *router.visits, *router.last, action])
    return rows, router.events


def run(base, path):
    torch.set_num_threads(1)
    torch.manual_seed(117)
    raw = path.read_bytes()
    if hashlib.sha256(
        raw
    ).hexdigest() != IMAGE or torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("unverified image or GPU")
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASES[208][0]:
        raise ValueError("wrong base")
    src = torch.load(base, map_location="cpu", weights_only=True)
    model = sp.Transformer(208, 3, 4)
    model.load_state_dict(src["model"])
    model.requires_grad_(False).cuda()
    w = src["trits"].cuda().float() / math.sqrt(208)
    init = Bank(208, 3, 2, 368640, "rank", 4, 117).payload[0].flatten().cuda()
    n = init.numel()
    slots = init.repeat(2, 1)
    state = torch.zeros(4 * n, dtype=torch.int8, device="cuda")
    words = torch.zeros(10, dtype=torch.int32, device="cuda")
    centres = torch.zeros(2, 256, device="cuda")
    ring = torch.zeros(28, 256, dtype=torch.int16, device="cuda")
    samples = inputs()
    rows, events = expected(samples)
    samples = samples.cuda()
    history = torch.empty(len(samples), 10, dtype=torch.int32, device="cuda")
    errors = torch.zeros((), dtype=torch.bool, device="cuda")
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device="cuda")

    def decode(x):
        return (((x.unsqueeze(-1) >> shifts) & 3).to(torch.int8) - 1).flatten(-2)

    initial = decode(init)
    reference = decode(slots)
    residual = torch.zeros_like(state)
    driver = c.CDLL("libcuda.so.1")
    module = c.c_void_p()
    check(driver.cuModuleLoadData(c.byref(module), c.c_char_p(raw)))
    kernels = {}
    for k in ("route", "prepare", "step"):
        f = c.c_void_p()
        check(driver.cuModuleGetFunction(c.byref(f), module, ("memory_" + k).encode()))
        kernels[k] = f

    def launch(name, *args):
        values = [c.c_void_p(v.data_ptr()) if torch.is_tensor(v) else v for v in args]
        params = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))
        single = name == "route"
        check(
            driver.cuLaunchKernel(
                kernels[name],
                1 if single else (n + 255) // 256,
                1,
                1,
                1 if single else 256,
                1,
                1,
                0,
                c.c_void_p(torch.cuda.current_stream().cuda_stream),
                params,
                None,
            )
        )

    try:
        for i, batch in enumerate(samples):
            counts = batch[:, 1:].contiguous().byte()
            launch("route", counts, ring, centres, words, c.c_uint(i))
            launch("prepare", slots, init, state, words, c.c_uint(n))
            history[i].copy_(words)
            # Independent trace controls only the reference, never the kernel.
            slot, *_, action = rows[i]
            if action:
                residual.zero_()
                if action == 3:
                    reference[1] = (
                        ((reference[0].float() + reference[1].float()) * 0.5)
                        .round()
                        .to(torch.int8)
                    )
                if action >= 2:
                    reference[slot] = initial
            current = slots.index_select(0, words[:1]).flatten()
            x = decode(current).float().requires_grad_()
            delta = product(x, 208, 3, 4) * (0.5 / math.sqrt(208 * 4))
            loss = sp.loss(model, w + delta, batch)
            loss.backward()
            grad = x.grad.contiguous()
            draws = torch.rand(4 * n, device="cuda", dtype=torch.float64)
            launch(
                "step", slots, state, grad, draws, words, c.c_uint(n), c.c_double(4096)
            )
            latent = (
                reference[slot].long() * 128
                + residual.long()
                - (grad.double() * 4096 + draws).floor().long()
            ).clamp(-255, 255)
            new = latent.sign() * (latent.abs() >= 64)
            reference[slot] = new.to(torch.int8)
            residual = (latent - new * 128).to(torch.int8)
            errors.logical_or_(
                (decode(slots) != reference).any()
                | (state != residual).any()
                | (~torch.isfinite(grad)).any()
            )
        actual = history.cpu()[:, [0, 2, 3, 4, 5, 6]].tolist()
        if [r[:3] + r[-1:] for r in actual] != [
            r[:3] + r[-1:] for r in rows
        ] or errors.item():
            raise ValueError("route/update drift")
        return {
            "steps": len(rows),
            "events": events,
            "peak": torch.cuda.max_memory_allocated(),
            "hash": sp.hash_tensor(slots.cpu()),
            "image": IMAGE,
        }
    finally:
        check(driver.cuModuleUnload(module))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("image", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.base, a.image), allow_nan=False))
