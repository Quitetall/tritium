"""Check complete SALT reader timing blocks and their pinned input identities."""

from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BUILDS = {
    "abc": ("baseline", "lookup", "staged"),
    "acb": ("baseline", "shared", "staged"),
    "pinned": ("baseline", "shared", "staged"),
    "pinned4": ("baseline", "shared_chunks", "staged"),
    "pinned5": ("baseline", "packed", "shared_chunks"),
}
LAYOUT = (0, 1, 2, 2, 1, 0, 1, 2, 0, 0, 2, 1, 2, 0, 1, 1, 0, 2)


def read(filename):
    with (HERE / filename).open(newline="") as f:
        return list(DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(data):
    require(len(data) == 720, "incomplete series")
    for index, (series, names) in enumerate(BUILDS.items()):
        results = defaultdict(list)
        slots = defaultdict(list)
        for i, row in enumerate(data[index * 144 : (index + 1) * 144]):
            slot = i // 8
            shape = "P3" if i % 8 < 4 else "ragged"
            name = names[LAYOUT[slot]]
            require(
                (
                    row["series"],
                    row["build"],
                    row["shape"],
                    int(row["slot"]),
                    int(row["rep"]),
                )
                == (series, name, shape, slot, i % 4),
                "missing or reordered measurement",
            )
            values = tuple(int(row[f"{k}_us"]) for k in ("strict", "visit", "verify"))
            require(min(values) > 0, "invalid duration")
            if i % 4:
                results[shape, name].append((*values, sum(values)))
                slots[shape, slot].append(sum(values))
        for (shape, name), values in results.items():
            require(len(values) == 18, "wrong sample count")
            print(series, shape, name, *map(median, zip(*values, strict=True)))
        if series == "pinned5":
            for shape in ("P3", "ragged"):
                ratios = []
                for start in (0, 6, 12):
                    pairs = defaultdict(list)
                    for slot in range(start, start + 6):
                        pairs[names[LAYOUT[slot]]].append(median(slots[shape, slot]))
                    ratios.append(sum(pairs["baseline"]) / sum(pairs["packed"]))
                print(
                    shape, "baseline / packed by block", *(round(v, 3) for v in ratios)
                )


def check_identity(file):
    """Read the probe's text output and compare every row with the recorded fields."""
    reference = {r["shape"]: tuple(r.values()) for r in read("identity.csv")}
    lines = Path(file).read_text().splitlines()
    require(len(lines) in (1, 8), "incomplete probe")
    for i, line in enumerate(lines):
        values = line.split()
        shape = "disk" if len(lines) == 1 else ("P3" if i < 4 else "ragged")
        require(
            len(values) == 10 and tuple(values[:7]) == reference[shape],
            "input mismatch",
        )
        require(min(map(int, values[7:])) > 0, "invalid timing")
    print("matched", len(lines), "probe rows")


if __name__ == "__main__":
    import sys

    verify(read("memory.csv"))
    for path in sys.argv[1:]:
        check_identity(path)
