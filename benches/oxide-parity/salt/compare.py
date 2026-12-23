"""Compare lossless SALT execution layouts against an unpacked Rust CPU oracle."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from ctypes import byref, c_uint32, c_void_p, cast
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen4"))
sys.path.insert(0, str(HERE.parents[2] / "crates/tritium-cuda-kernels"))
from device_checks import Driver
from launch_abi import image_entries


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def pack(codes, name):
    n, t, p, width = codes.shape
    if width != 256 or codes.dtype != np.uint8 or not (1 <= p <= 4) or codes.max() > 2:
        raise ValueError("expected validated ternary digits")
    if name in ("d2", "dot"):
        data = codes.reshape(n, t, p, 64, 4)
        return np.ascontiguousarray(data @ np.array([1, 4, 16, 64], np.uint8))
    padded = np.pad(codes, ((0, 0), (0, 0), (0, 0), (0, 4)), constant_values=1)
    if name == "b9":
        if p != 2:
            raise ValueError("base nine requires two planes")
        digits = padded[:, :, 0, :] + 3 * padded[:, :, 1, :]
        return np.ascontiguousarray(
            digits.reshape(n, t, 52, 5) @ np.array([1, 9, 81, 729, 6561], "<u2"),
            dtype="<u2",
        )
    data = padded.reshape(n, t, p, 52, 5) @ np.array([1, 3, 9, 27, 81], np.uint8)
    if name == "interleaved":
        data = data.reshape(n, t, p, 13, 4).swapaxes(2, 3)
    elif name != "b3":
        raise ValueError("unknown layout")
    return np.ascontiguousarray(data)


def unpack(data, name, planes):
    n, t = data.shape[:2]
    if name in ("dot", "d2"):
        result = np.stack([(data >> (2 * j)) & 3 for j in range(4)], axis=-1).reshape(
            n, t, planes, 256
        )
        if result.max() > 2:
            raise ValueError("invalid D2 code")
        return result
    if name == "b9":
        if planes != 2 or data.max() >= 9**5:
            raise ValueError("invalid base-nine code")
        pairs = np.stack([(data // (9**j)) % 9 for j in range(5)], axis=-1).reshape(
            n, t, 260
        )
        result = np.stack([pairs % 3, pairs // 3], axis=2)
    else:
        if data.max() >= 243:
            raise ValueError("invalid base-three code")
        if name == "interleaved":
            data = data.swapaxes(2, 3).reshape(n, t, planes, 52)
        result = np.stack([(data // (3**j)) % 3 for j in range(5)], axis=-1).reshape(
            n, t, planes, 260
        )
    if not (result[..., 256:] == 1).all():
        raise ValueError("non-neutral tile padding")
    return np.ascontiguousarray(result[..., :256], dtype=np.uint8)


def names(p):
    return ["b3", "d2", "interleaved", *(["b9"] if p == 2 else []), "dot"]


def rows(model, layer, matrix, n):
    """Read only the first n complete rows in each plane of a local Qwen4 tensor."""
    path = model / f"layer-{layer:02d}.safetensors"
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 1 <= size <= 1 << 22:
            raise ValueError("header length")
        header = f.read(size)
        meta = json.loads(header)
        root = f.tell()
        base = f"model.language_model.layers.{layer}.mlp.experts.{matrix}_proj."
        width = {"gate_up": 2048, "down": 512}[matrix]

        def part(tag, dtype, stride):
            field = meta[base + tag]
            shape = field["shape"]
            if (
                field["dtype"] != {"u1": "U8", "<f2": "F16"}[dtype]
                or shape != [2, 256, {"gate_up": 1024, "down": 2048}[matrix], stride]
                or n > shape[2]
            ):
                raise ValueError("wrong P2 input")
            start, end = field["data_offsets"]
            row = stride * np.dtype(dtype).itemsize
            step = row * shape[1] * shape[2]
            if start < 0 or end != start + 2 * step or root + end > path.stat().st_size:
                raise ValueError("bad bounds")
            data = []
            for plane in [0, 1]:
                f.seek(root + start + plane * step)
                data.append(np.frombuffer(f.read(row * n), dtype=dtype).reshape(n, -1))
            return np.stack(data, axis=1)

        weight = part("trits_d2", "u1", width // 4)
        scale = part("scales", "<f2", width // 128)
    payload = weight.tobytes() + scale.tobytes()
    packed = weight.reshape(n, 2, width // 256, 64).swapaxes(1, 2)
    codes = unpack(packed, "d2", 2)
    scale = scale.reshape(n, 2, width // 256, 2).swapaxes(1, 2)
    if not np.isfinite(scale).all():
        raise ValueError("nonfinite source scale")
    by_group = codes.reshape(n, width // 256, 2, 2, 128)
    signs = scale[..., None]
    digits = np.where(signs == 0, 1, np.where(signs < 0, 2 - by_group, by_group))
    return (
        digits.reshape(codes.shape),
        np.ascontiguousarray(abs(scale)),
        {
            "layer": layer,
            "matrix": matrix,
            "header_sha256": digest(header),
            "slice_sha256": digest(payload),
        },
    )


def score(oracle, codes, scale, activations):
    n, t, p, _ = codes.shape
    m, k = activations.shape
    if k != t * 256 or scale.shape != (n, t, p, 2):
        raise ValueError("inconsistent scale or token shape")
    payload = (
        codes.tobytes()
        + scale.astype("<f4").tobytes()
        + activations.astype("<f4").tobytes()
    )
    raw = subprocess.check_output(
        [oracle, str(n), str(k), str(m), str(p)], input=payload, timeout=45
    )
    if len(raw) != 4 * n * m:
        raise ValueError("missing CPU output")
    return np.frombuffer(raw, dtype="<u4")


def cases(model):
    rng = np.random.default_rng(421)
    for p in (1, 2, 3, 4):
        for n, k, m in (
            (1, 256, 1),
            (7, 512, 2),
            (8, 1024, 3),
            (37, 2048, 4),
            (9, 4096, 7),
        ):
            codes = rng.integers(0, 3, (n, k // 256, p, 256), dtype=np.uint8)
            scales = rng.uniform(0.00001, 1, (n, k // 256, p, 2)).astype("<f2")
            scales.reshape(-1)[:2] = [0, np.float16(2**-24)]
            yield codes, scales, m, {"seed": 421}
    if model:
        for layer in [0, 17, 39]:
            for matrix, n in [("gate_up", 1024), ("down", 2048)]:
                inputs, scales, info = rows(model, layer, matrix, n)
                for m in (1, 2, 3, 4, 8):
                    yield inputs, scales, m, info


def measure(driver, name, image, table, reference, x, scale, warps):
    n, _t = table.shape[:2]
    m, k = x.shape
    module = driver.function(image, name)
    nwords = n * m
    output = driver.output(nwords)
    values = [
        driver.upload(x),
        driver.upload(table),
        driver.upload(scale),
        output,
        c_uint32(n),
        c_uint32(k),
        c_uint32(m),
    ]
    args = (c_void_p * len(values))(*(cast(byref(v), c_void_p) for v in values))

    def launch():
        driver.call(
            "cuLaunchKernel",
            module,
            (n + warps - 1) // warps,
            (m + 1) // 2,
            1,
            warps * 32,
            1,
            1,
            0,
            None,
            args,
            None,
        )

    launch()
    driver.call("cuCtxSynchronize")
    observed = driver.read(output, nwords)
    if not np.array_equal(reference, observed):
        diff = np.flatnonzero(reference != observed)
        raise ValueError(
            f"{name} {warps} warps, {len(diff)} mismatched words, first {diff[0]}"
        )
    driver.clear()
    return {"name": name, "warps": warps, "exact_words": nwords}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("oracle", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--image", type=Path)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.image:
        entries = image_entries(args.image.read_text(), "sm_89")
        expected = {
            f"{name}_p{p}": ["ptr"] * 4 + ["u32"] * 3
            for p in range(1, 5)
            for name in names(p)
        }
        if entries != expected:
            raise ValueError("unexpected driver signatures")
    if not args.cpu and not args.image:
        cli.error("supply --image to run CUDA")
    d = Driver() if not args.cpu else None
    rng = np.random.default_rng(821)
    print(
        json.dumps(
            {
                "image": digest(args.image.read_bytes()) if args.image else None,
                "oracle": digest(args.oracle.read_bytes()),
                "device": bool(d),
            }
        ),
        flush=True,
    )
    try:
        for codes, scale, m, info in cases(args.model):
            n, t, p, _ = codes.shape
            x = rng.normal(size=(m, t * 256)).astype("<f4")
            q = rng.integers(-127, 128, x.shape, dtype=np.int8)
            gold = score(args.oracle, codes, scale, x)
            integer = score(args.oracle, codes, scale, q)
            for name in names(p):
                start = time.perf_counter_ns()
                table = pack(codes, name)
                ns = time.perf_counter_ns() - start
                if not np.array_equal(codes, unpack(table, name, p)):
                    raise ValueError("layout roundtrip")
                a = q if name == "dot" else x
                expected = integer if name == "dot" else gold
                record = dict(
                    info,
                    n=n,
                    k=t * 256,
                    m=m,
                    planes=p,
                    layout=name,
                    packed_sha256=digest(table.tobytes()),
                    scale_sha256=digest(scale.tobytes()),
                    activation_sha256=digest(a.tobytes()),
                    expected_sha256=digest(expected.tobytes()),
                    payload=table.nbytes,
                    scales=scale.nbytes,
                    pack_ns=ns,
                )
                if d:
                    record["device"] = [
                        measure(
                            d, f"{name}_p{p}", args.image, table, expected, a, scale, w
                        )
                        for w in (4, 8)
                    ]
                print(json.dumps(record), flush=True)
    finally:
        if d:
            d.clear()
            for module in d.modules.values():
                d.call("cuModuleUnload", module)
            d.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    main()
