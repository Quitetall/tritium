"""Guarded fused training forward, analytical factor gradients, and packed EAT-O."""

import ctypes
import hashlib
import json
import math
from pathlib import Path

import selective_plasticity as sp
import torch
from adaptive_cuda import DeviceUpdate
from rank_bank import DIMS
from ternary_memory import BASES
from torch.nn import functional as F
from value_bank import ValueBank
from value_cuda import Kernels


class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, packed, decision, latent, rank, gain, kernel):
        ctx.save_for_backward(x, w, latent, decision, packed)
        ctx.kernel = kernel
        ctx.rank, ctx.gain = rank, gain
        y = kernel.project(
            x.flatten(0, -2).contiguous(), w, packed, decision, rank, gain
        )
        return y.view(*x.shape[:-1], len(w))

    @staticmethod
    def backward(ctx, dy):
        x, w, latent, decision, packed = ctx.saved_tensors
        if ctx.kernel.native:
            dx, df = ctx.kernel.backward(
                x.flatten(0, -2).contiguous(),
                w,
                packed,
                decision,
                dy.flatten(0, -2).contiguous(),
                ctx.rank,
                ctx.gain,
            )
            return dx.view_as(x), None, None, None, df, None, None, None
        m, n = w.shape
        r = ctx.rank
        b = latent[: m * r].view(m, r)
        a = latent[m * r :].view(r, n)
        x2 = x.reshape(-1, n)
        grad = dy.reshape(-1, m)
        h = x2 @ a.T
        scale = (decision[0] < 2).float() * ctx.gain
        hidden = grad @ b * scale
        db = grad.T @ h * scale
        da = hidden.T @ x2
        dx = (grad @ w + hidden @ a).view_as(x)
        return (
            dx,
            None,
            None,
            None,
            torch.cat([db.flatten(), da.flatten()]),
            None,
            None,
            None,
        )


def transformer(model, tokens, w, payload, decision, latent, rank, kernel):
    width, heads = model.width, model.heads
    b, t = tokens.shape
    x = model.embed(tokens) + model.pos[:t]
    pos = 0
    index = 0

    def linear(x):
        nonlocal pos, index
        m, n = [v * width for v in DIMS[index % 4]]
        end = pos + (m + n) * rank
        weights = w[index]
        index += 1
        out = Fused.apply(
            x,
            weights,
            payload[:, pos // 4 : end // 4].contiguous(),
            decision,
            latent[pos:end],
            rank,
            0.5 / math.sqrt(width * rank),
            kernel,
        )
        pos = end
        return out

    for i in range(model.depth):
        qkv = linear(model.norms[2 * i](x))
        q, k, v = (
            qkv.view(b, t, 3, heads, width // heads).permute(2, 0, 3, 1, 4).unbind()
        )
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(h.transpose(1, 2).reshape(b, t, width))
        x = x + linear(F.gelu(linear(model.norms[2 * i + 1](x))))
    if pos != latent.numel():
        raise ValueError("factor extent")
    return model.head(model.end(x))


def run(base, path, ptx):
    torch.manual_seed(133)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASES[208][0]:
        raise ValueError("base")
    src = torch.load(base, weights_only=True, map_location="cpu")
    model = sp.Transformer(208, 3, 4)
    model.load_state_dict(src["model"])
    model.requires_grad_(False).cuda()
    width = 208
    w = src["trits"].float().cuda() * (1 / math.sqrt(width))
    weights = []
    i = 0
    for m, n in DIMS * 3:
        size = m * n * width**2
        weights.append(w[i : i + size].view(m * width, n * width))
        i += size
    rank = 24
    initial = ValueBank(width, 3, 2, 368640, "rank", rank, 133, variant="pair")
    payload = initial.payload.flatten(1).cuda()
    kernel = Kernels(path)
    updater = DeviceUpdate(ptx, initial.f)
    shifts = torch.tensor([0, 2, 4, 6], device="cuda", dtype=torch.uint8)
    state = initial.state.cuda()
    ids = torch.arange(len(state), dtype=torch.int32, device="cuda")
    history = torch.zeros(2, device="cuda")
    decision = torch.zeros(4, dtype=torch.int32, device="cuda")
    batch = torch.randint(0, 256, (2, 17), device="cuda")
    errors = []
    peak = []
    try:
        for j in range(8):
            # Exercise both physical slots with device-selected synthetic admission scores.
            losses = torch.tensor(
                [1.0, 3.0, 2.0] if j < 4 else [3.0, 1.0, 2.0], device="cuda"
            )
            kernel.launch("admission", 1, losses, history, decision, ctypes.c_uint(2))
            if j == 4:
                state.zero_()
            updater.packed = payload.index_select(0, decision[:1]).flatten()
            x = (
                (((updater.packed[:, None] >> shifts) & 3).float() - 1)
                .flatten()
                .requires_grad_()
            )
            logits = transformer(
                model, batch[:, :-1], weights, payload, decision, x, rank, kernel
            )
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
            loss.backward()
            # Separate dense path only for the validation oracle.
            from rank_bank import product

            ref = x.detach().clone().requires_grad_()
            expected = model(
                batch[:, :-1],
                w + product(ref, width, 3, rank) * (0.5 / math.sqrt(width * rank)),
            )
            F.cross_entropy(expected.flatten(0, 1), batch[:, 1:].flatten()).backward()
            errors.append(
                torch.stack(
                    [
                        (logits - expected).abs().max().detach(),
                        (x.grad - ref.grad).abs().max(),
                    ]
                )
            )
            draws = torch.rand(state.shape, device="cuda", dtype=torch.float64)
            latent = (
                x.detach().long().view_as(state) * 128
                + state.long()
                - (x.grad.double().view_as(state) * 16384 + draws).floor().long()
            ).clamp(-255, 255)
            trit = latent.sign() * (latent.abs() >= 64)
            updater.resident(ids, x.grad.view_as(state), state, draws, 128.0)
            got = (((updater.packed[:, None] >> shifts) & 3).long() - 1).view_as(state)
            peak.append(
                torch.stack([(got != trit).any(), (state != latent - 128 * trit).any()])
            )
            payload.index_copy_(0, decision[:1].long(), updater.packed[None, :])
        diffs = torch.stack(errors).amax(0).tolist()
        if (
            not all(math.isfinite(x) for x in diffs)
            or diffs[0] > 1e-3
            or diffs[1] > 1e-5
            or torch.stack(peak).any()
        ):
            raise ValueError(("training parity", diffs))
        if not (payload != initial.payload.flatten(1).cuda()).any(dim=1).all():
            raise ValueError("no transitions")
        return {
            "steps": len(errors),
            "native_backward": kernel.native,
            "ptx": kernel.digest,
            "max_logit": diffs[0],
            "max_factor_grad": diffs[1],
            "peak": torch.cuda.max_memory_allocated(),
            "changed_bytes": int((payload != initial.payload.flatten(1).cuda()).sum()),
        }
    finally:
        updater.close()
        kernel.close()


if __name__ == "__main__":
    import sys

    print(json.dumps(run(*map(Path, sys.argv[1:])), allow_nan=False))
