"""Frozen source-file splits for anonymous streams, pinned to the study revision."""

import hashlib
import json
from pathlib import Path

import memory_data


def build(dest):
    memory_data.build(dest)
    folder = dest / "docs"
    folder.mkdir()
    seen = set()
    files = {}
    for name, root in [("train", "docs/adr"), ("eval", "docs/plans")]:
        rows = []
        for p in sorted(Path(root).rglob("*.md")):
            raw = p.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in seen and raw:
                seen.add(digest)
                files[str(p)] = [name, digest]
                rows.append(raw)
        (folder / name).write_bytes(b"\n".join(rows))
    (folder / "sources.json").write_text(json.dumps(files, sort_keys=True))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
