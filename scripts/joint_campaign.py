"""Reproduce a full seed panel into a new folder. Run from Tritium's checkout."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from joint_results import DECISION, FRESH, INITIAL, REPLAY


def commands(root, base, domain, dest, seed):
    groups = (
        [("runs", INITIAL), ("window", ("joint",))]
        if seed <= 93
        else [("window", FRESH)]
        if seed <= 96
        else [("decision", DECISION)]
        if seed <= 99
        else [("online", ("joint", "online", "small"))]
    )
    for group, arms in groups:
        for arm in arms:
            path = dest / group / f"{seed}-{arm}.json"
            actual = "joint" if arm in ("always", "wiki", "rust") else arm
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("joint_plasticity.py")),
                str(root),
                str(base),
                str(domain),
                str(seed),
                actual,
            ]
            if group != "runs" and arm not in ("off", "oracle", "flat", "up"):
                cmd += ["--window"]
                if group in ("decision", "online") and arm != "always":
                    cmd += ["--harder"]
            if arm in ("wiki", "rust"):
                cmd += ["--stream", arm]
            if arm in REPLAY:
                cmd += ["--reference", str(path.with_name(f"{seed}-joint.json"))]
            yield path, cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "domain", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("seed", type=int, choices=range(91, 103))
    a = p.parse_args()
    for name, digest in [
        ("train", "6d5065878497546da230c88b4d0c348ddc5920e724dcb446e8d62970e0e2578b"),
        ("eval", "5001f6cdc6d6ad4a1ed035fc24fa1c87cf70fe4c5347da0743705f0d25df8ef5"),
    ]:
        if hashlib.sha256((a.domain / name).read_bytes()).hexdigest() != digest:
            raise ValueError("wrong Rust split")
    for path, cmd in commands(a.root, a.base, a.domain, a.dest, a.seed):
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            raise FileExistsError(path)
        print(json.dumps(cmd), flush=True)
        raw = subprocess.run(cmd, check=False, capture_output=True, timeout=1800)
        if raw.returncode:
            raise RuntimeError(raw.stderr.decode()[-1500:])
        if json.loads(raw.stdout)["seed"] != a.seed:
            raise ValueError("seed")
        with path.open("xb") as f:
            f.write(raw.stdout)


if __name__ == "__main__":
    main()
