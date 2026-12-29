"""Guarded research bridge to the CUDA Oxide packed update. CPU forward/backward."""

import ctypes as c
import hashlib

import torch

PTX_SHA256 = "77cf45a289b9920eae28be1669c39f28a097b996aba6004b2ef055269f41348b"


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


class DeviceUpdate:
    """Run the pinned SM89 image and verify each update before feeding it back."""

    def __init__(self, path, n):
        image = path.read_bytes()
        if hashlib.sha256(
            image
        ).hexdigest() != PTX_SHA256 or torch.cuda.get_device_capability() != (8, 9):
            raise ValueError("requires pinned SM89 sparse_carry8")
        self.packed = torch.full((n // 4,), 0x55, device="cuda", dtype=torch.uint8)
        self.lib = c.CDLL("libcuda.so.1")
        self.module = c.c_void_p()
        self.kernel = c.c_void_p()
        check(self.lib.cuModuleLoadData(c.byref(self.module), c.c_char_p(image)))
        check(
            self.lib.cuModuleGetFunction(
                c.byref(self.kernel), self.module, b"sparse_carry8"
            )
        )

    def __call__(self, ids, g, rate, previous, draws, expected, residual, correction):
        count = len(ids)
        if (
            not count
            or ids[0] < 0
            or ids[-1] >= len(g)
            or (ids[1:] <= ids[:-1]).any()
            or g.dtype != torch.float32
            or g.shape != correction.shape
            or g.shape[1] != 256
            or g.numel() != self.packed.numel() * 4
            or previous.shape != (count, 256)
            or draws.shape != previous.shape
            or previous.dtype != torch.int8
            or draws.dtype != torch.float64
            or not torch.isfinite(g).all()
        ):
            raise ValueError("invalid update buffers")
        r = previous.contiguous().cuda()
        buffers = [
            self.packed,
            r,
            g.contiguous().cuda(),
            ids.int().contiguous().cuda(),
            draws.contiguous().cuda(),
        ]
        self._launch(buffers, count, rate)
        raw = self.packed.cpu()
        trits = (
            (raw[:, None] >> torch.tensor([0, 2, 4, 6], dtype=torch.uint8)) & 3
        ).to(torch.int8).view_as(correction) - 1
        ref = correction.clone()
        ref[ids] = expected
        result = r.cpu()
        if not torch.equal(ref, trits) or not torch.equal(result, residual):
            raise ValueError("CUDA update mismatch")
        return trits[ids], result

    def _launch(self, buffers, count, rate):
        args = [c.c_void_p(t.data_ptr()) for t in buffers] + [
            c.c_uint(count),
            c.c_double(rate * 128),
        ]
        params = (c.c_void_p * len(args))(*(c.addressof(v) for v in args))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(
            self.lib.cuLaunchKernel(
                self.kernel, (count + 3) // 4, 1, 1, 256, 1, 1, 0, stream, params, None
            )
        )

    def resident(self, ids, gradient, state, draws, rate):
        """Device-resident update with a trusted, prevalidated mask."""
        n = ids.numel()
        arrays = [self.packed, state, gradient, ids, draws]
        if (
            not n
            or ids.shape != (n,)
            or ids.dtype != torch.int32
            or state.shape != (n, 256)
            or state.dtype != torch.int8
            or gradient.shape != (self.packed.numel() // 64, 256)
            or gradient.dtype != torch.float32
            or draws.shape != (n, 256)
            or draws.dtype != torch.float64
            or any(
                x.device != self.packed.device or not x.is_contiguous() for x in arrays
            )
            or torch.cuda.current_device() != self.packed.device.index
        ):
            raise ValueError("resident ABI mismatch")
        self._launch(arrays, n, rate)

    def close(self):
        check(self.lib.cuModuleUnload(self.module))
