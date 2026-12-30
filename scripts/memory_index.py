"""Build a paper ledger that distinguishes paired controls, duplicate runs and pilots."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from memory_results import PANELS, PILOTS, load, measures, report
from plasticity_results import check


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_images(root, data):
    seen = set()
    for width, panel, total in [(208, "small", 18), (768, "large", 12)]:
        lines = (root / f"recall{width}.jsonl").read_text().splitlines()
        check(len(lines) == total, "cold replay inventory")
        for line in lines:
            r = json.loads(line)
            path = root / "banks" / r["bank"]
            group, s, arm = path.stem.split("-")
            check(
                group == panel and path not in seen and sha(path) == r["sha256"],
                "image",
            )
            seen.add(path)
            stage = data[panel, arm, int(s)]["stages"][-1]
            check(
                stage["scores"] == r["scores"]
                and stage["used"] == r["bytes"] == path.stat().st_size,
                "cold replay",
            )


def write(root, dest):
    data = load(root)
    verify_images(root, data)
    prior = root.parent / "joint-plasticity-1230" / "all-runs.csv"
    with prior.open() as f:
        reader = csv.DictReader(f)
        old = list(reader)
        fields = reader.fieldnames
    check(len(old) == 730, "history")
    for row in old:
        check(
            sha(root.parent / row["campaign"] / row["source"]) == row["sha256"],
            "historical source",
        )
    current = []
    outcomes = []
    for group in [*PILOTS, *PANELS]:
        for path in sorted((root / group).glob("*.json")):
            r = json.loads(path.read_bytes())
            pilot = r["pilot"]
            label = r["arm"]
            endpoint = (
                "three train tails"
                if pilot
                else "three domains, 64 windows"
                if r["width"] > 208 or group == "bridge"
                else "three domains, 512 windows"
            )
            if pilot:
                label += f"-{r['rate']}"
            current.append(
                [
                    root.name,
                    group,
                    label,
                    r["seed"],
                    r["base"],
                    endpoint,
                    r["final"],
                    str(path.relative_to(root)),
                    sha(path),
                ]
            )
            outcomes.append(
                {
                    "panel": group,
                    "condition": label,
                    "seed": r["seed"],
                    "width": r["width"],
                    "steps_per_stage": r["steps"],
                    "rate": r["rate"],
                    "cap": r["cap"],
                    "blocks": r["blocks"],
                    "slots": r["slots"],
                    "stream": r["stream"],
                    "endpoint": endpoint,
                    **measures(r),
                }
            )
    for seed in (103, 104, 105):
        for arm in ("oracle", "auto"):
            a, b = (data[k, arm, seed] for k in ("small", "budget368640"))
            check(a["stages"] == b["stages"], "repeat mismatch")
    dest.mkdir()
    with (dest / "all-runs.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows([r[k] for k in fields] for r in old)
        w.writerows(current)
    with (dest / "outcomes.csv").open("w") as f:
        table = csv.DictWriter(f, fieldnames=list(outcomes[0]))
        table.writeheader()
        table.writerows(outcomes)
    (dest / "panels.json").write_text(
        json.dumps(report(data), indent=2, allow_nan=False)
    )
    print(len(old), len(current), len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    write(a.root, a.dest)
