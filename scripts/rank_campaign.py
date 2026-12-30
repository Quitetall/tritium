"""Reproduce paired rank, coverage and pressure tests after training-only pilots."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

GRID = {
    ("rank", 4): [4, 16, 32, 64, 128, 256, 1024],
    ("rank", 24): [4, 16, 32, 64, 128, 256, 1024],
    ("mixed", 4): [4, 16, 32, 64, 128, 256, 1024],
    ("mixed", 12): [4, 16, 32, 64, 128, 256, 1024],
    ("sparse", 4): [64, 256, 1024, 2048],
    ("bf16", 4): [0.0003, 0.001, 0.003, 0.01, 0.03],
}


def rates(folder):
    records = [json.loads(p.read_bytes()) for p in (folder / "pilot").glob("*.json")]
    if (
        len(records) != sum(map(len, GRID.values()))
        or len({r["stream"] for r in records}) != 1
    ):
        raise ValueError("pilot inventory")
    out = {}
    for key, grid in GRID.items():
        rows = [r for r in records if (r["kind"], r["rank"]) == key]
        if sorted(r["rate"] for r in rows) != grid or any(
            r["mode"] != "pilot" or r["seed"] != 116 for r in rows
        ):
            raise ValueError("pilot drift")
        out[key] = min(rows, key=lambda r: r["final"])["rate"]
    return out


def cells(group):
    if group in ("small", "large"):
        for k, r in GRID:
            yield k, r, "lru", False
    elif group in ("labels", "biglabels"):
        for k, r in (
            ("rank", 4),
            ("rank", 24),
            ("sparse", 4),
            ("bf16", 4),
            ("mixed", 12),
        ):
            yield k, r, "label", False
    elif group in ("coverage", "bigcoverage"):
        for k in ("sparse", "rank", "bf16"):
            yield k, 4, "lru", True
    elif group == "stress":
        for k in ("rank", "bf16", "sparse"):
            for p in ("lru", "utility", "merge"):
                yield k, 4, p, False
    else:
        raise ValueError(group)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("group")
    p.add_argument("seed", type=int)
    a = p.parse_args()
    selected = rates(a.folder)
    dest = a.folder / a.group
    dest.mkdir(exist_ok=True)
    large = a.group.startswith("big") or a.group == "large"
    mode = "large" if large else "stress" if a.group == "stress" else "small"
    for k, r, policy, mask in cells(a.group):
        path = dest / f"{a.seed}-{k}-{r}-{policy}.json"
        if path.exists():
            raise FileExistsError(path)
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("rank_study.py")),
            str(a.root),
            str(a.base),
            str(a.folder / "data"),
            str(a.seed),
            mode,
            k,
            str(selected[k, r]),
            "--rank",
            str(r),
            "--slots",
            "2" if mode == "stress" else "3",
            "--policy",
            policy,
        ]
        if mask:
            if k == "sparse":
                cmd += ["--cap", str(17920 + 452 * (5700 if large else 700))]
            else:
                cmd += ["--restrict"]
        print(json.dumps(cmd), flush=True)
        raw = subprocess.check_output(cmd, timeout=3600)
        if json.loads(raw)["seed"] != a.seed:
            raise ValueError("wrong seed")
        with path.open("xb") as out:
            out.write(raw)


if __name__ == "__main__":
    main()
