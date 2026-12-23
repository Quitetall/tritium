"""Check compact P2 training on a CUDA stream using prebuilt Rust PTX.

The host export is an independent trajectory oracle. Verify dataset hashes
and the manifest before use. Timings cover training kernels and graph replay,
excluding export, transfers, setup and verification.
"""

import argparse
import csv
from ctypes import byref, c_float, c_uint64, c_void_p
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen4"))
from device_checks import Driver

sys.path.insert(0, str(HERE.parents[2] / "crates/tritium-cuda-kernels"))
from launch_abi import image_entries


FROZEN = HERE.parents[2] / "docs/experiments/eat-o/compact-20261222"
IMAGE_DIGEST = "eb3ac3f3f5563b1da06735b070695f5d1fbd990b4461efd2801ae620508b4c84"
WORDS = 101632
GUARDS = np.array([0xAF7C3B10, 0xD41BDFA9] * 4, np.uint32)
SHAPES = {
    "finite_hidden": (128, 256, ("bank", "pixels", "cursor", "raw")),
    "finite_error": (10, 128, ("bank", "labels", "cursor", "raw", "error")),
    "finite_input_update": (128, 256, ("bank", "pixels", "cursor", "raw", "error")),
    "finite_output_update": (10, 128, ("bank", "raw", "error", "cursor")),
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def array(path, count, ty=np.uint32):
    if path.stat().st_size != np.dtype(ty).itemsize * count:
        raise ValueError(f"bad fixture length: {path}")
    return np.fromfile(path, ty)


def check_frozen(folder, report, labels, pixels):
    with (FROZEN / "replay.csv").open() as f:
        matches = [r for r in csv.DictReader(f)
                   if report["model"] == r["model_blake3"]
                   and report["bank"] == r["bank_blake3"]
                   and report["seed"] == int(r["seed"])]
    if len(matches) != 1:
        raise ValueError("unrecognized frozen model")
    record = matches[0]
    h = hashlib.sha256(pixels)
    h.update(labels)
    if h.hexdigest() != record["inputs_sha256"]:
        raise ValueError("changed input order or data")
    prefix = f"{record['dataset']}-{record['seed']}/"
    rows = [line.split() for line in (FROZEN / "snapshots.sha256").read_text().splitlines()]
    manifest = [(file.removeprefix(prefix), sha) for sha, file in rows if file.startswith(prefix)]
    required = {"labels.bin", "pixels.bin"}
    for i in report["checkpoints"]:
        required.add(f"bank-{i}.bin")
        if i:
            required.add(f"raw-{i}.bin")
    if len(manifest) != len(required) or set(dict(manifest)) != required:
        raise ValueError("incomplete frozen manifest")
    for file, sha in manifest:
        if digest(folder / file) != sha:
            raise ValueError(f"wrong frozen digest: {file}")


def validate(image, folder):
    wanted = {key: ["ptr"] * len(entry[2]) for key, entry in SHAPES.items()}
    if image_entries(image.read_text(), "sm_89") != wanted:
        raise ValueError("finite PTX ABI mismatch")
    report = json.loads((folder / "replay.json").read_text())
    n = report["steps"]
    if (type(n) is not int or not 1 <= n <= 20000 or report["state_bytes"] != WORDS * 4
            or report["verified_words"] != n * WORDS or not 1 <= report["seed"] <= 5):
        raise ValueError("wrong replay shape")
    points = [0] + [i for i in range(1, n + 1) if not i & (i-1) or i % 5000 == 0 or i == n]
    if report["checkpoints"] != points:
        raise ValueError("missing checkpoint")
    labels = array(folder / "labels.bin", n, np.uint8)
    if np.any(labels >= 10):
        raise ValueError("bad label")
    pixels = array(folder / "pixels.bin", n * 784, np.uint8)
    for i in points:
        bank = array(folder / f"bank-{i}.bin", WORDS)
        if np.any(bank.view(np.int16) == -32768):
            raise ValueError("reserved bank value")
        if i:
            array(folder / f"raw-{i}.bin", 138)
    if n == 20000:
        check_frozen(folder, report, labels, pixels)
    return report, labels, pixels


def verify(d, ptr, name, expected):
    raw = np.empty(expected.size + len(GUARDS), np.uint32)
    d.call("cuMemcpyDtoH_v2", c_void_p(raw.ctypes.data), ptr, c_uint64(raw.nbytes))
    if not np.array_equal(raw[-len(GUARDS):], GUARDS):
        raise ValueError(f"{name} guard changed")
    diff = np.flatnonzero(raw[:expected.size] != expected)
    if diff.size:
        i = int(diff[0])
        raise ValueError(f"{name}: {len(diff)} differences, first at {i}, "
                         f"{raw[i]:08x} vs {expected[i]:08x}")


def run(image, folder, start, limit):
    report, labels, pixels = validate(image, folder)
    points = report["checkpoints"]
    last = report["steps"] if limit is None else limit
    if start not in points or last not in points or start >= last:
        raise ValueError("invalid replay range")
    if digest(image) != IMAGE_DIGEST or report["steps"] != 20000:
        raise ValueError("device replay requires the pinned PTX and a complete frozen fixture")
    print(json.dumps({"image_sha256": digest(image), "fixture_sha256": digest(folder / "replay.json"),
                      "pixels": digest(folder / "pixels.bin"), "labels": digest(folder / "labels.bin"),
                      "start": start, "end": last, "seed": report["seed"]}), flush=True)
    d = Driver()
    stream = c_void_p()
    d.call("cuStreamCreate", byref(stream), 1)
    begin, end = c_void_p(), c_void_p()
    for event in (begin, end):
        d.call("cuEventCreate", byref(event), 0)
    buffers = {
        "pixels": d.upload(pixels), "labels": d.upload(labels),
        "cursor": d.upload(np.concatenate((np.array([start], np.uint32), GUARDS))),
        "raw": d.upload(np.concatenate((np.zeros(128, np.uint32), GUARDS))),
        "error": d.upload(np.concatenate((np.zeros(10, np.uint32), GUARDS))),
        "bank": d.upload(np.concatenate((array(folder / f"bank-{start}.bin", WORDS), GUARDS))),
    }
    for name in SHAPES:
        d.function(image, name)
    graphs = {}
    device_ms = wall = 0.
    cursor = start
    for step in points:
        if not start < step <= last:
            continue
        left = step - cursor
        while left:
            size = min(64, left)
            if size not in graphs:
                graph, executable = c_void_p(), c_void_p()
                d.call("cuStreamBeginCapture_v2", stream, 1)
                for _ in range(size):
                    for name, (blocks, threads, params) in SHAPES.items():
                        d.launch(image, name, (blocks, 1, 1), threads,
                                 [buffers[key] for key in params], capture=stream)
                d.call("cuStreamEndCapture", stream, byref(graph))
                d.call("cuGraphInstantiateWithFlags", byref(executable), graph, c_uint64(0))
                d.call("cuGraphDestroy", graph)
                graphs[size] = executable
            count = left // size
            since = time.monotonic()
            d.call("cuEventRecord", begin, stream)
            for _ in range(count):
                d.call("cuGraphLaunch", graphs[size], stream)
            d.call("cuEventRecord", end, stream)
            d.call("cuEventSynchronize", end)
            wall += time.monotonic() - since
            elapsed = c_float()
            d.call("cuEventElapsedTime", byref(elapsed), begin, end)
            device_ms += elapsed.value
            left -= count * size
        expected = array(folder / f"raw-{step}.bin", 138)
        verify(d, buffers["cursor"], "cursor", np.array([step], np.uint32))
        verify(d, buffers["raw"], "raw", expected[:128])
        verify(d, buffers["error"], "error", expected[128:])
        verify(d, buffers["bank"], "bank", array(folder / f"bank-{step}.bin", WORDS))
        cursor = step
        print(json.dumps(dict(step=step, device_ms=device_ms, wall_seconds=wall,
                              verified_words=WORDS, mismatches=0)), flush=True)
    for executable in graphs.values():
        d.call("cuGraphExecDestroy", executable)
    for event in (begin, end):
        d.call("cuEventDestroy_v2", event)
    d.call("cuStreamDestroy_v2", stream)
    d.clear()
    for module in d.modules.values():
        d.call("cuModuleUnload", module)
    d.call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--until", type=int)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        info, _, _ = validate(args.image, args.folder)
        print(info["seed"], info["steps"], info["model"], digest(args.image))
    else:
        run(args.image, args.folder, args.resume, args.until)
