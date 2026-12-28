"""Run a fixed panel in separate CPU processes, resuming only verified complete cells."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def panel(name):
    if name == "wiki":
        return (
            [(s, "fixed", p) for s in (51, 52, 53) for p in (1, 2, 5, 10, 25, 50, 100)]
            + [(s, "lora", r) for s in (51, 52, 53) for r in (1, 2, 4, 8, 16, 32)]
            + [
                (s, k, p)
                for s in (51, 52, 53)
                for k, p in (
                    ("continuous", 100),
                    ("continuous", 5),
                    ("reset", 5),
                    ("rotate", 5),
                    ("retain", 5),
                )
            ]
        )
    if name == "rust":
        return [
            (s, k, p)
            for s in (51, 52, 53)
            for k, p in (
                ("fixed", 1),
                ("fixed", 5),
                ("fixed", 25),
                ("fixed", 100),
                ("lora", 1),
                ("lora", 8),
                ("lora", 32),
                ("continuous", 100),
            )
        ]
    if name == "scale":
        return [
            (61, k, p)
            for k, p in (
                ("fixed", 1),
                ("fixed", 5),
                ("fixed", 25),
                ("fixed", 100),
                ("lora", 4),
                ("lora", 16),
                ("continuous", 100),
            )
        ]
    raise ValueError(name)


def rust_data(folder):
    folder.mkdir()
    names = set()
    receipt = {}
    for split, crates in [
        ("train", ["tritium-nn", "tritium-train", "tritium-format"]),
        ("eval", ["tritium-serve"]),
    ]:
        parts = []
        for crate in crates:
            for path in sorted(Path("crates", crate, "src").rglob("*.rs")):
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if not raw or digest in names:
                    continue
                names.add(digest)
                receipt[str(path)] = [split, digest]
                parts.append(raw)
        (folder / split).write_bytes(b"\n".join(parts))
    (folder / "sources.json").write_text(json.dumps(receipt, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["wiki", "rust", "scale"])
    for k in ("root", "base", "output", "rates"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    rates = json.loads(args.rates.read_bytes())
    out = args.output / args.study
    out.mkdir(exist_ok=True)
    domain = args.output / "domain"
    if args.study == "rust" and not domain.exists():
        rust_data(domain)
    for seed, method, size in panel(args.study):
        dst = out / f"{seed}-{method}-{size}.json"
        rate = rates["lora" if method == "lora" else "fixed"]
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("plasticity_frontier.py")),
            str(args.root),
            str(args.base),
            method,
            str(size),
            str(rate),
            str(seed),
        ]
        if args.study == "rust":
            cmd.extend(["--domain", str(domain)])
        print(dst.name, flush=True)
        raw = (
            dst.read_bytes()
            if dst.exists()
            else subprocess.check_output(cmd, timeout=1800)
        )
        result = json.loads(raw)
        if (
            (
                result["method"],
                result["size"],
                result["rate"],
                result["seed"],
                result["steps"],
            )
            != (method, size, rate, seed, 500)
            or result["base"] != hashlib.sha256(args.base.read_bytes()).hexdigest()
            or result["pilot"]
        ):
            raise ValueError("cell drift")
        if not dst.exists():
            with dst.open("xb") as stream:
                stream.write(raw)


if __name__ == "__main__":
    main()
