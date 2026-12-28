"""Complete the low-fraction follow-up without changing prior selections."""

import argparse
import json
from pathlib import Path

from frontier_tuned import options, trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    for name in ("low-tune", "low"):
        (a.output / name).mkdir(exist_ok=True)
    rates = {}
    for size in range(1, 5):
        rows = [
            trial(a, "low-tune", "fixed", size, rate, 60) for rate in options("fixed")
        ]
        rates[size] = min(rows, key=lambda x: x["final"])["rate"]
    (a.output / "low-rates.json").write_text(json.dumps(rates))
    for seed in (62, 63, 64):
        for size, rate in rates.items():
            trial(a, "low", "fixed", size, rate, seed)


if __name__ == "__main__":
    main()
