"""BLUT GPU reservation around the unchanged sustained performance protocol."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def command(mode, ready, lock, out):
    data = json.loads(ready.read_bytes())
    qwen = mode == "qwen4"
    needs = (
        "cpu=4,ram=22G,gpu=1,vram=22450M" if qwen else "cpu=4,ram=8G,gpu=1,vram=8000M"
    )
    if set(data[mode]) != set(
        (
            "baseline oxide native prepack checkpoint requests reference draft compact trace bf16"
            if qwen
            else "model binary"
        ).split()
    ):
        raise ValueError("unexpected manifest")
    cmd = [
        "blut",
        "run",
        "--project",
        "tritium",
        "--class",
        "batch",
        "--label",
        "tritium-" + mode,
        "--needs",
        needs,
        "--wait",
        "0",
        "--json",
        "--",
        "/usr/bin/env",
        "CUDA_VISIBLE_DEVICES=0",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    cmd.extend(
        f"{k}={os.environ[k]}"
        for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
        if k in os.environ
    )
    cmd.extend(
        [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("ada_performance.py")),
            mode,
            "--blut-development",
            "--lock",
            str(lock),
            "--output",
            str(out),
            "--images",
            data["images"],
        ]
    )
    for k, v in data[mode].items():
        if k in ("binary", "native", "oxide"):
            stamp = json.loads((ready.parent / (Path(v).name + ".json")).read_bytes())
            if hashlib.sha256(Path(v).read_bytes()).hexdigest() != stamp["sha256"]:
                raise ValueError("binary digest mismatch")
        cmd.extend(["--" + k, v])
    return cmd


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("bitnet", "qwen4"))
    for arg in ("ready", "lock", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    cmd = command(a.mode, a.ready, a.lock.absolute(), a.out.resolve())
    if not a.run:
        cmd[cmd.index("--json")] = "--dry-run"
    subprocess.run(cmd, check=True, timeout=36000 if a.run else 30)
