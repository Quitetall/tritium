"""Research Adam with per-256-element FP32 scales and byte moments."""

import torch


def quantize(x, signed):
    padded = torch.nn.functional.pad(x.flatten(), (0, -x.numel() % 256)).view(-1, 256)
    maximum = 127 if signed else 255
    scale = padded.abs().amax(dim=1, keepdim=True) / maximum
    codes = (
        (padded / scale.clamp_min(1e-30)).round().clamp(-127 if signed else 0, maximum)
    )
    return codes.to(torch.int8 if signed else torch.uint8), scale


def decode(codes, scale, like):
    return (codes.float() * scale).flatten()[: like.numel()].view_as(like)


class BlockAdam:
    def __init__(self, params, rms=False):
        self.rms = rms
        self.params = params
        self.state = {}

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            s = self.state.setdefault(p, {"step": torch.tensor(0)})
            s["step"] += 1
            t = int(s["step"])
            m = decode(s["m"], s["ms"], p) if t > 1 else torch.zeros_like(p)
            v = decode(s["v"], s["vs"], p) if t > 1 else torch.zeros_like(p)
            if self.rms:
                v.square_()
            m.lerp_(p.grad, 0.1)
            v.mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
            p.addcdiv_(
                m, (v / (1 - 0.999**t)).sqrt().add_(1e-8), value=-0.003 / (1 - 0.9**t)
            )
            s["m"], s["ms"] = quantize(m, True)
            s["v"], s["vs"] = quantize(v.sqrt() if self.rms else v, False)
