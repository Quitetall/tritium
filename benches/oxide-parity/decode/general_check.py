"""Check each general entry against CPU Rust and an independently supplied device image."""

import argparse
import subprocess
import sys
from ctypes import c_float, c_uint64, c_void_p
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen4"))
from check_abi import entries
from device_checks import Driver


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "crates/tritium-cuda-kernels"))
import launch_abi


def signatures():
    # Preserve the fixture labels and RNG order of the original differential.
    aliases = {"values": "pvals", "indices": "pidx", "_scores": "scores", "_max_ctx": "max_ctx"}
    launch_abi.verify_source()
    return {
        name: [(aliases.get(field, field), kind) for field, kind in args]
        for name, args in launch_abi.signatures("general").items()
    }


def geometry(name, m, heads, width):
    # Match the host grid policies. Include an inactive sequence, a partial
    # page, a partial tile, and a graph bucket with one padding row.
    x, y, threads, shared = 1, 1, 256, 0
    if name.startswith("rmsnorm") or name.startswith("gate_norm"):
        shared = width * 4
        if "batch" in name:
            x = m
        elif "i8" in name:
            threads = 512
    elif name.startswith("act_quant_batch"):
        x = m
    elif name.startswith(("kv_append", "rope_kv_fused")):
        if name.endswith(("_t2", "_q8")):
            if name.startswith("rope"):
                x, shared = 2, 1024
            elif "batch" in name:
                x = m
        else:
            x = 8
    elif name.startswith(("scale_mul", "embedding", "rope_apply", "residual", "relu2")):
        x = 12
    elif name.startswith("lm_head"):
        x = 5
        if "tiled" in name:
            y = (m + 7) // 8
    elif name.startswith("argmax"):
        x = m
        if "partial" in name:
            y = 16
        if "combine" in name:
            threads = 32
    elif name.startswith("gqa"):
        if "split_partial" in name:
            x = (m * heads * 3 + 7) // 8
        elif "fused_nb" in name:
            x = heads * 2
        elif "fused" in name:
            x = m * heads
        elif "scores" in name or "reduce" in name:
            x = heads * (m if "tree" in name else 1)
            if "scores" in name:
                y, threads = 5, 32
            else:
                threads, shared = 128, 544 * 4
        elif "batch_v2" in name:
            x, y, threads = heads, m, 128
        elif "batch_v3" in name:
            x, y = heads, (m + 7) // 8
        elif "warp" in name:
            x, threads, shared = heads, 32, 544 * 4
        elif "decode" not in name:
            x = (m * heads + 7) // 8
    return (x, y, 1), threads, shared


def fixture(name, fields, rng):
    m, heads, width = 8, 4, 256
    meta = dict(n=width, m=m, rows=m, row_len=37, k=width, n_embd=width, vocab=37,
                n_head=heads, n_head_kv=2, head_dim=64, kv_width=128, tok=5,
                ctx=521, max_ctx=544, ctx_max=544, score_stride=544, limit=508,
                causal_offset=513, cache_len=513, prefix_len=513, max_anc=8,
                chunk=192, n_split=3, n_slice=2, tstride=3, step=1, eos=2)
    if "mdecode" in name or "split_partial" in name or "combine_f32" in name:
        meta["n"] = m
    ints = {
        "ctrl": [3, 2, 520], "tree_ctrl": [513, 7, 0],
        "row_ctrl": sum(([513, i if i < 7 else -1, 0] for i in range(m)), []),
        "anc": list(range(513, 521)) * m, "n_anc": list(range(1, 9)),
        "table": [1, 0, 2] * m, "tokens": list(range(m)),
        "positions": list(range(m)) if name.startswith("rope") else [-1, 0, 1, 127, 255, 256, 512, 520],
        "am_out": [7], "halt": [0], "pidx": list(range(16)) * m,
    }
    inputs = {}
    for key, kind in fields:
        if "*" not in kind:
            inputs[key] = c_float(1e-5 if key == "eps" else 0.125) if kind == "f32" else meta[key]
            continue
        if kind.endswith(" i32"):
            inputs[key] = np.array(ints.get(key, [-5] * 128), np.int32)
            continue
        count = 16384
        if key in ("k", "v", "kv_base", "kv_k_base", "kv_v_base"):
            count = 128 * (m * 544 if "mdecode" in name or "split_partial" in name else 768)
        if key == "scores":
            count = 544 * m * heads
        if kind.endswith(" i8"):
            data = rng.integers(-127, 128, count, dtype=np.int8)
        else:
            # Dyadic inputs make the reference atomic T2 sum order independent.
            data = rng.integers(-128, 128, count).astype(np.float32) / 128
            if kind.endswith(" u16"):
                data = data.astype(np.float16)
        inputs[key] = data
    return inputs, geometry(name, m, heads, width)


def reference(binary, name, fields, inputs):
    header = []
    payload = bytearray()
    outputs = []
    for key, kind in fields:
        value = inputs[key]
        if isinstance(value, c_float):
            value = np.array([value.value], dtype="<f4")
        elif isinstance(value, int):
            value = np.array([value], dtype="<i4")
        writable = kind.startswith("*mut ")
        if writable:
            outputs.append(key)
        header.append(f"{key} {kind.split()[-1]} {value.nbytes} {'w' if writable else 'r'}")
        payload.extend(value.tobytes())
    data = ("\n".join(header) + "\n\n").encode("ascii") + payload
    raw = subprocess.run([binary, "general-cpu", name], input=data,
                         stdout=subprocess.PIPE, check=True, timeout=30).stdout
    result = {}
    offset = 0
    for key in outputs:
        value = inputs[key]
        result[key] = np.frombuffer(raw, dtype=value.dtype, count=value.size, offset=offset)
        offset += value.nbytes
    if offset != len(raw) or not result:
        raise ValueError("incomplete Rust reference response")
    return result


def same(name, expected, actual):
    if expected.keys() != actual.keys():
        raise ValueError(f"{name}: missing or extra outputs")
    for key, ref in expected.items():
        got = actual[key]
        if ref.dtype != got.dtype or ref.shape != got.shape:
            raise ValueError(f"{name} {key}: wrong storage")
        if ref.tobytes() != got.tobytes():
            different = (ref.view(np.uint8) != got.view(np.uint8)).reshape(-1, ref.itemsize).any(1)
            idx = np.flatnonzero(different)
            raise ValueError(f"{name} {key} mismatch {len(idx)} at {idx[:4]} {ref[idx[:4]]} {got[idx[:4]]}")


def exercise(driver, modules, name, fields, rng, binary):
    inputs, (grid, threads, shared) = fixture(name, fields, rng)
    expected = reference(binary, name, fields, inputs)
    if driver is None:
        return expected
    results = []
    for module in modules:
        args, buffers = [], {}
        for key, kind in fields:
            value = inputs[key]
            if "*" in kind:
                value = driver.upload(value)
                if kind.startswith("*mut "):
                    buffers[key] = value
            args.append(value)
        driver.launch(module, name, grid, threads, args, shared)
        out = {}
        for key, ptr in buffers.items():
            data = np.empty_like(inputs[key])
            driver.call("cuMemcpyDtoH_v2", c_void_p(data.ctypes.data), ptr, c_uint64(data.nbytes))
            out[key] = data
        driver.clear()
        results.append(out)
    # The original two-image comparison is mandatory, including signed
    # zeros and untouched padding. The CPU result is a third independent leg.
    same(name + " differential", results[0], results[1])
    same(name + " CPU", expected, results[1])
    return expected


def main(ref, rust, binary, cpu_only):
    if ref.read_bytes() == rust.read_bytes():
        raise ValueError("identical differential inputs")
    abi = entries(ref)
    funcs = signatures()
    if len(abi) != 110 or entries(rust) != abi or set(funcs) != set(abi):
        raise ValueError("decode ABI mismatch")
    d = None if cpu_only else Driver()
    rng = np.random.default_rng(170)
    for name, fields in funcs.items():
        exercise(d, (ref, rust), name, fields, rng, binary)
        print(name, "CPU fixture" if cpu_only else "PASS", flush=True)
    if cpu_only:
        return
    for module in d.modules.values():
        d.call("cuModuleUnload", module)
    d.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("ref", type=Path)
    parser.add_argument("rust", type=Path)
    args = parser.parse_args()
    main(args.ref, args.rust, args.oracle.resolve(strict=True), args.cpu_only)
