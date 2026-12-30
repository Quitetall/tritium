"""Guarded validation of the fixed two-slot CUDA Rust adapter primitives."""

import ctypes as c
import hashlib
import json
import math
from pathlib import Path

import torch
from adaptive_cuda import check
from consolidation import pack

IMAGE = "aeef3a796e18eef9cd86ac0d26165413e4164333ef5d1311ac06d3b64c87fb9b"


GRAD_IMAGE = "c313d82e981d6f05bcea468b1b635709165409586cbd8e3c152fd1bd3e3aa881"


class Kernels:
    def __init__(self, path):
        raw = path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        if self.digest not in (
            IMAGE,
            GRAD_IMAGE,
        ) or torch.cuda.get_device_capability() != (8, 9):
            raise ValueError("wrong PTX or device")
        self.driver = c.CDLL("libcuda.so.1")
        self.module = c.c_void_p()
        self.fns = {}
        check(self.driver.cuModuleLoadData(c.byref(self.module), c.c_char_p(raw)))
        self.native = self.digest == GRAD_IMAGE
        names = ["admission", "project"]
        if self.native:
            names.extend(("hidden", "factors", "input"))
        for k in names:
            fn = c.c_void_p()
            check(
                self.driver.cuModuleGetFunction(
                    c.byref(fn), self.module, ("value_" + k).encode()
                )
            )
            self.fns[k] = fn

    def launch(self, k, batches, *args):
        vals = [c.c_void_p(x.data_ptr()) if torch.is_tensor(x) else x for x in args]
        params = (c.c_void_p * len(vals))(*(c.addressof(v) for v in vals))
        check(
            self.driver.cuLaunchKernel(
                self.fns[k],
                batches,
                1,
                1,
                1 if k == "admission" else 256,
                1,
                1,
                0,
                c.c_void_p(torch.cuda.current_stream().cuda_stream),
                params,
                None,
            )
        )

    def project(self, x, w, bank, decision, rank, gain):
        rows, cols = w.shape
        if (
            x.ndim != 2
            or x.shape[1] != cols
            or not 0 < rank <= 32
            or (rows + cols) * rank % 4
            or bank.shape != (2, (rows + cols) * rank // 4)
            or decision.shape != (4,)
            or any(
                v.dtype != dtype
                or not v.is_contiguous()
                or v.device != torch.device("cuda", torch.cuda.current_device())
                for v, dtype in (
                    (x, torch.float32),
                    (w, torch.float32),
                    (bank, torch.uint8),
                    (decision, torch.int32),
                )
            )
        ):
            raise ValueError("projection ABI")
        y = x.new_empty((len(x), rows))
        self.launch(
            "project",
            len(x),
            x,
            w,
            bank,
            decision,
            y,
            c.c_uint(rows),
            c.c_uint(cols),
            c.c_uint(rank),
            c.c_float(gain),
        )
        return y

    def backward(self, x, w, packed, decision, dy, rank, gain):
        # The same buffers already passed project ABI checks.
        m, n = w.shape
        batch = len(x)
        if (
            dy.shape != (batch, m)
            or dy.dtype != x.dtype
            or dy.device != x.device
            or not dy.is_contiguous()
        ):
            raise ValueError("gradient ABI")
        h = x.new_empty((batch, rank))
        g = torch.empty_like(h)
        dx = torch.empty_like(x)
        df = x.new_empty((m + n) * rank)
        dims = [c.c_uint(i) for i in (m, n, rank, batch)]
        self.launch(
            "hidden",
            (h.numel() + 255) // 256,
            x,
            dy,
            packed,
            decision,
            h,
            g,
            *dims,
            c.c_float(gain),
        )
        self.launch(
            "factors",
            (df.numel() + 255) // 256,
            x,
            dy,
            h,
            g,
            df,
            *dims,
            c.c_float(gain),
        )
        self.launch(
            "input", (dx.numel() + 255) // 256, w, dy, packed, decision, g, dx, *dims
        )
        return dx, df

    def close(self):
        check(self.driver.cuModuleUnload(self.module))


@torch.no_grad()
def probe(path):
    torch.manual_seed(132)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.empty(1, device="cuda")
    kernel = Kernels(path)
    errors = []
    trace = []
    try:
        decision = torch.zeros(4, dtype=torch.int32, device="cuda")
        history = torch.zeros(2, device="cuda")
        cases = [
            (0, [1.0, 3.0, 2.0], 0),
            (1, [3.0, 1.0, 2.0], 1),
            (2, [3.0, 4.0, 2.0], 2),
            (1, [3.0, 4.0, 2.0], 1),
            (2, [1.0, 3.0, 2.0], 0),
        ]
        cases += [(3, [3.0, 1.0, 2.0], s) for s in (2, 2, 1)]
        cases += [
            (3, [1.0, 3.0, 2.0], 2),
            (3, [3.0, 1.0, 2.0], 2),
            (3, [1.0, 3.0, 2.0], 2),
        ]
        cases += [(3, [4.0, 3.0, 2.0], s) for s in (2, 2, 1)]
        for mode, losses, expected in cases:
            loss = torch.tensor(losses, device="cuda")
            kernel.launch("admission", 1, loss, history, decision, c.c_uint(mode))
            trace.append(decision.clone())
        if [int(x[0]) for x in trace] != [x[2] for x in cases] or abs(
            float(history[0]) - 0.2
        ) > 1e-6:
            raise ValueError("decision mismatch")
        for d in (208, 768):
            for m, n in ((3 * d, d), (d, d), (2 * d, d), (d, 2 * d)):
                for rank in (4, 24):
                    x = torch.randn(3, n, device="cuda")
                    w = torch.randn(m, n, device="cuda") / math.sqrt(d)
                    factors = torch.randint(
                        -1, 2, (2, (m + n) * rank), dtype=torch.int8
                    )
                    flat = factors.flatten()
                    padded = torch.nn.functional.pad(flat, (0, -flat.numel() % 256))
                    bank = (
                        pack(padded).flatten()[: flat.numel() // 4].view(2, -1).cuda()
                    )
                    gain = 0.5 / math.sqrt(d * rank)
                    for j in (1, 2, 4):
                        selected = cases[j][2]
                        ref = x @ w.T
                        if selected < 2:
                            f = factors[selected].float().cuda()
                            ref += gain * (
                                (x @ f[m * rank :].view(rank, n).T)
                                @ f[: m * rank].view(m, rank).T
                            )
                        y = kernel.project(x, w, bank, trace[j], rank, gain)
                        torch.testing.assert_close(y, ref, atol=2e-5, rtol=2e-5)
                        errors.append(float((y - ref).abs().max()))
        return {
            "decisions": len(cases),
            "projections": len(errors),
            "max_abs": max(errors),
            "peak": torch.cuda.max_memory_allocated(),
            "ptx": kernel.digest,
        }
    finally:
        kernel.close()


if __name__ == "__main__":
    import sys

    print(json.dumps(probe(Path(sys.argv[1])), allow_nan=False))
