"""Small, admitted Ada differential checks. Pass the digest-pinned image root."""

import ctypes as c
import hashlib
from pathlib import Path
import sys

import torch


def check(status):
    if status:
        raise RuntimeError(f"CUDA status {status}")


def module(root, name, digest):
    raw = (root / name / "ptx" / f"{name}.ptx").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"wrong image for {name}")
    driver = c.CDLL("libcuda.so.1")
    handle = c.c_void_p()
    check(driver.cuModuleLoadData(c.byref(handle), c.c_char_p(raw)))

    def launch(symbol, blocks, *args, shared=0, warps=8):
        fn = c.c_void_p()
        check(driver.cuModuleGetFunction(c.byref(fn), handle, symbol.encode()))
        values = [
            c.c_void_p(a.data_ptr()) if torch.is_tensor(a)
            else c.c_uint(a) if isinstance(a, int) else a
            for a in args
        ]
        params = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))
        check(driver.cuLaunchKernel(
            fn, blocks, 1, 1, warps * 32, 1, 1, shared,
            c.c_void_p(torch.cuda.current_stream().cuda_stream), params, None,
        ))
        torch.cuda.synchronize()

    return launch


def screen(old, new):
    n = 4096
    w = torch.randn(n, 2048).bfloat16()
    q = torch.empty_like(w, dtype=torch.int8)
    meta = torch.empty(4 * n + 1028)
    exact, lo, hi = torch.empty(3, n)
    cutoff = torch.empty(1)
    # Include zero, near-tied and identical rows.
    w[0].zero_()
    w[1] = w[2]
    w[3] = w[2]
    w[3, 0] *= 0.9921875
    new("int_pack", n // 8, w, q, meta, n)
    for i in range(32):
        x = torch.randn(2048)
        if i == 0:
            x.zero_()
        elif i == 1:
            x = w[2].float()
        elif i == 2:
            x *= 1e-16
        elif i % 2:
            x[::97] *= 90
        old("q4r_gemv_bf16_warp", n // 8, w, x, exact, n, 2048, 0, 0, c.c_float(1), 0, 0)
        new("int_input", 1, x, meta[4 * n:])
        new("int_bounds", n // 8, q, meta, x, hi, lo, n)
        assert ((lo <= exact) & (exact <= hi)).all(), i
        old("q4s_cutoff", 1, lo, n, cutoff)
        keep = hi >= cutoff
        if i in (0, 2):
            assert keep.all()
        old("q4s_refine", n // 8, w, x, cutoff, hi, n)
        assert torch.equal(hi[keep], exact[keep]) and hi.argmax() == exact.argmax(), i
    print("32 DP4A winners and 131072 interval checks passed")


def delta(old, new):
    x = torch.randn(2048)
    weights = torch.randint(-127, 128, (12288, 2048), dtype=torch.int8)
    scales = torch.rand(12288, 64).half()
    ref, out = torch.empty(2, 12288)
    old("q4r_gemv_q8_warp", 1536, weights, scales, x, ref, 12288, 2048)
    for warps in (2, 4, 8, 16):
        out.fill_(float("nan"))
        new("delta_qkv_z", 12288 // warps, weights, scales, weights[8192:],
            scales[8192:], x, out, out[8192:], 8192, 12288, warps=warps)
        assert torch.equal(ref, out), warps
    print("4 joint QKV/Z geometries matched all 12288 output rows")


def experts(old, new):
    ids = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    for width, rows, stride in [(2048, 1024, 0), (512, 2048, 512)]:
        tiles = 4 * rows * (width // 256)
        codes = torch.randint(0, 243, (tiles, 2, 52), dtype=torch.uint8)
        scales = torch.rand(tiles, 4).half()
        desc = torch.tensor([
            codes.data_ptr(), scales.data_ptr(), 0, 0, tiles << 32, 2 * tiles, 0, 0,
        ], dtype=torch.int64)
        x = torch.randn(4, width)
        ref, out = torch.empty(2, 4 * rows)
        args = (4, rows, 4, 1, stride, width, 0)
        old("salt_v2_stream_f32_experts", 4 * rows // 8, x, desc, ids, ref, *args)
        for warps in (2, 4, 8, 16):
            out.fill_(float("nan"))
            new("p2_stage", 4 * rows // warps, x, desc, ids, out, *args,
                shared=4 * width, warps=warps)
            assert torch.equal(ref, out), (width, warps)
    print("8 P2 configurations matched the original expert kernel")


if __name__ == "__main__":
    if torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("expected Ada")
    torch.set_default_device("cuda")
    torch.manual_seed(307)
    torch.empty(1)
    root = Path(sys.argv[1])
    original = module(root, "qwen4", "0a94b643479bd42ea091694df9ec614622e22f1bebf72131cefb0a022743cb47")
    candidate = module(root, "qsa_half", "8bc95fd6288dfade6bdfc45426aeca90b3f279462238607d402ca48f11cd721a")
    screen(original, candidate)
    delta(original, candidate)
    experts(original, candidate)
