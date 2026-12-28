"""Select a separate rate per arm on the training tail, then use fresh seeds."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ARMS = {
    "fixed": (5, 6, 7, 8, 9, 10, 25, 100),
    "compact": (117, 173, 234, 1382),
    "lora": (1, 4, 8),
}


def options(arm):
    return (0.0003, 0.003, 0.03) if arm == "lora" else (64.0, 256.0, 1024.0)


def trial(a, sub, arm, size, rate, seed):
    path = a.output / sub / f"{seed}-{arm}-{size}-{rate}.json"
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("plasticity_frontier.py")),
        str(a.root),
        str(a.base),
        arm,
        str(size),
        str(rate),
        str(seed),
    ]
    if sub in ("tuning", "low-tune"):
        cmd += ["--pilot", "--steps", "200"]
    print(path.name, flush=True)
    if not path.exists():
        raw = subprocess.check_output(cmd, timeout=1800)
        with path.open("xb") as f:
            f.write(raw)
    record = json.loads(path.read_bytes())
    if (
        record["seed"],
        record["method"],
        record["size"],
        record["rate"],
        record["pilot"],
    ) != (seed, arm, size, rate, sub in ("tuning", "low-tune")):
        raise ValueError("study drift")
    return record


def select(root):
    chosen = {}
    for arm, sizes in ARMS.items():
        for size in sizes:
            rows = [
                json.loads((root / "tuning" / f"60-{arm}-{size}-{r}.json").read_bytes())
                for r in options(arm)
            ]
            if not all(
                (x["method"], x["size"], x["seed"], x["pilot"], x["steps"], x["rate"])
                == (arm, size, 60, True, 200, r)
                for x, r in zip(rows, options(arm), strict=True)
            ):
                raise ValueError("pilot configuration")
            chosen[f"{arm}-{size}"] = min(rows, key=lambda x: x["final"])["rate"]
    return chosen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    for name in ("tuning", "sized"):
        (a.output / name).mkdir(exist_ok=True)
    for arm, sizes in ARMS.items():
        for size in sizes:
            for r in options(arm):
                trial(a, "tuning", arm, size, r, 60)
    chosen = select(a.output)
    (a.output / "size-rates.json").write_text(json.dumps(chosen, indent=2))
    for seed in (62, 63, 64):
        for arm, sizes in ARMS.items():
            for size in sizes:
                trial(a, "sized", arm, size, chosen[f"{arm}-{size}"], seed)
