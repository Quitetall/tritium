"""Run one seed panel through the local BLUT queue, preserving standalone replay."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def command(args):
    repo = Path(__file__).resolve().parents[1]
    blut = shutil.which("blut")
    slot = shutil.which(args.slot)
    if not blut or not slot:
        raise ValueError("BLUT and the local resource wrapper are required")
    job = [
        blut,
        "run",
        "--project",
        "tritium",
        "--class",
        "batch",
        "--label",
        f"tritium-{args.group}-{args.seed}",
        "--wait",
        "3h",
        "--needs",
        "cpu=1,ram=4G",
    ]
    job += ["--dry-run"] if args.preview else ["--json"]
    env = [
        "CUDA_VISIBLE_DEVICES=",
        "PYTHONDONTWRITEBYTECODE=1",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
    ]
    for name in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "TMPDIR"):
        if name in os.environ:
            env.append(f"{name}={os.environ[name]}")
    if not os.environ.get("XDG_RUNTIME_DIR"):
        raise ValueError("launch from the user's local session")
    return job + [
        "--",
        "/usr/bin/env",
        *env,
        slot,
        sys.executable,
        "-B",
        str(repo / "scripts/value_campaign.py"),
        str(args.root.resolve()),
        str(args.base.resolve()),
        str(args.folder.resolve()),
        args.group,
        str(args.seed),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("group", choices=("small", "large", "memory"))
    p.add_argument("seed", type=int)
    p.add_argument(
        "--slot", choices=("oneoff", "heavy", "priority-build"), default="oneoff"
    )
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    result = subprocess.run(
        command(a), check=True, timeout=24000, stdout=subprocess.PIPE, text=True
    )
    if a.preview:
        print(result.stdout)
    else:
        receipt = json.loads(result.stdout.splitlines()[-1])
        if receipt.get("state") != "done":
            raise ValueError("incomplete BLUT job")
        print(json.dumps(receipt))
