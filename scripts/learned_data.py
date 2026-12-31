"""Build file-disjoint system text streams. Never expose the scoring windows to training."""

import hashlib
import json
import sys
from pathlib import Path

SOURCES = [
    ("bash", "/usr/share/bash-completion/completions", "*"),
    ("zsh", "/usr/share/zsh/functions", "_*"),
    ("linux", "/usr/include/linux", "*.h"),
    ("qt", "/usr/include/qt6", "*.h"),
    ("perl", "/usr/share/perl5/core_perl", "*.pm"),
    ("help", "/usr/share/nvim/runtime/doc", "*.txt"),
    ("desktop", "/usr/share/applications", "*.desktop"),
    ("tex", "/usr/share/texmf-dist/tex/latex", "*.sty"),
]


def build(root):
    seen = set()
    for name, folder, pattern in SOURCES:
        manifest = {}
        splits = {"train": [], "eval": []}
        for p in sorted(Path(folder).rglob(pattern)):
            if p.is_symlink() or not p.is_file() or p.stat().st_size > 1048576:
                continue
            raw = p.read_bytes()
            h = hashlib.sha256(raw).hexdigest()
            if not raw or b"\0" in raw or h in seen:
                continue
            seen.add(h)
            split = "eval" if int(h[:8], 16) % 4 == 0 else "train"
            splits[split].append(raw)
            manifest[str(p)] = [split, h]
            if all(sum(map(len, x)) > 200000 for x in splits.values()):
                break
        dest = root / name
        dest.mkdir(parents=True)
        for key, values in splits.items():
            (dest / key).write_bytes(b"\n".join(values))
        (dest / "sources.json").write_text(json.dumps(manifest, sort_keys=True))
        print(name, *[sum(map(len, x)) for x in splits.values()])


if __name__ == "__main__":
    build(Path(sys.argv[1]))


def select(root):
    """Spread candidate windows across files, reject exact adaptation overlap."""
    import torch

    train = [(root / name / "train").read_bytes() for name, _, _ in SOURCES]
    tests = []
    seen = set()
    for name, _, _ in SOURCES:
        raw = (root / name / "eval").read_bytes()
        n = len(raw) // 65
        rows = []
        for j in range(n):
            i = (j * 997) % n
            z = raw[i * 65 : (i + 1) * 65]
            if z in seen or any(z in t for t in train):
                continue
            seen.add(z)
            rows.append(z)
            if len(rows) == 72:
                break
        if len(rows) != 72:
            raise ValueError("too few windows")
        tests.append(
            torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8)
            .long()
            .view(72, 65)
        )
    return [
        torch.frombuffer(bytearray(x), dtype=torch.uint8).long() for x in train
    ], tests
