"""Two local sources beyond the previous six domains. Pin every source file."""

import hashlib
import json
from pathlib import Path


def build(dest):
    for key, folder, suffix in (
        ("cmake", "/usr/share/cmake/Modules", ".cmake"),
        ("vim", "/usr/share/vim/vim92/syntax", ".vim"),
    ):
        path = dest / key
        path.mkdir()
        manifest = {}
        parts = {"train": [], "eval": []}
        seen = set()
        for p in sorted(Path(folder).rglob("*" + suffix)):
            if p.is_symlink() or not p.is_file():
                continue
            raw = p.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if not raw or digest in seen:
                continue
            seen.add(digest)
            split = "eval" if int(digest[:8], 16) % 4 == 0 else "train"
            parts[split].append(raw)
            manifest[str(p)] = [split, digest]
        for split, values in parts.items():
            text = b"\n".join(values)
            if len(text) < 70000:
                raise ValueError("short corpus")
            (path / split).write_bytes(text)
        (path / "sources.json").write_text(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
