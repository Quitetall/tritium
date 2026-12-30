"""Emit a local BLUT plan for uncached per-seed Tritium research panels."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PANELS = {
    "small": range(145, 148),
    "large": range(148, 151),
    "memory": range(151, 154),
    "transfer": range(154, 156),
    "fresh": range(156, 159),
    "recovery": range(159, 162),
    "ablation": range(162, 165),
    **{f"rate{r}": range(145, 148) for r in (16, 32, 64)},
}


def plan(corpus, models, folder, group, slot):
    repo = Path(__file__).resolve().parents[1]
    executable = shutil.which(slot)
    if not executable:
        raise FileNotFoundError(slot)
    env = [
        "CUDA_VISIBLE_DEVICES=",
        "PYTHONDONTWRITEBYTECODE=1",
        "OPENBLAS_NUM_THREADS=1",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
    ]
    for k in ("TMPDIR", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
        if k in os.environ:
            env.append(f"{k}={os.environ[k]}")
    nodes = []
    for seed in PANELS[group]:
        base = (
            "base113.pt"
            if seed == 155
            else "mature.pt"
            if group in ("large", "transfer")
            else "base32.pt"
        )
        cmd = [
            "/usr/bin/env",
            *env,
            executable,
            sys.executable,
            "-B",
            str(repo / "scripts/control_study.py"),
            str(corpus.resolve()),
            str((models / base).resolve()),
            str(folder.resolve()),
            str(seed),
            "small"
            if group == "fresh" or group.startswith("rate")
            else "memory"
            if group in ("ablation", "recovery")
            else group,
        ]
        if group == "transfer":
            cmd.extend(["lru", "history", "joint", "continuous"])
        elif group == "fresh":
            cmd.extend(["rounding", "base", "norm", "bf16"])
        elif group.startswith("rate"):
            cmd.extend(["base", "gain", "combined", "feedback", "--rate", group[4:]])
        nodes.append(
            {
                "stage": "command",
                "args": {
                    "argv": cmd,
                    "cwd": str(repo),
                    "node_id": f"seed{seed}",
                    "label": f"tritium-{group}-{seed}",
                },
                "needs": {
                    "cpu_millis": 1000,
                    "ram_bytes": 4 * 1024**3,
                    "gpu": {"count": 0, "min_vram_mib": 0},
                    "io": None,
                    "pools": {},
                },
            }
        )
    return {
        "name": f"tritium-{group}",
        "version": 1,
        "nodes": nodes,
        "edges": [],
        "expansions": [],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "models", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("group", choices=tuple(PANELS))
    p.add_argument(
        "--slot", choices=("heavy", "oneoff", "priority-build"), default="heavy"
    )
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    spec = plan(a.corpus, a.models, a.folder, a.group, a.slot)
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / (a.group + "-plan.json")
    if dest.exists():
        if json.loads(dest.read_text()) != spec:
            raise ValueError("plan drift")
    else:
        with dest.open("x") as f:
            json.dump(spec, f, indent=2)
    command = [
        "blut",
        "plan",
        "run",
        str(dest.resolve()),
        "--class",
        "batch",
        "--wait",
        "3h",
        "--no-cache",
    ]
    if not a.run:
        command.append("--dry-run")
    subprocess.run(command, timeout=36000 if a.run else 30, check=True)


if __name__ == "__main__":
    main()
