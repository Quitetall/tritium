"""Materialize the fixed code streams for continual memory evaluation."""

import hashlib
import json
from pathlib import Path

from frontier_campaign import rust_data


def build(path):
    path.mkdir()
    rust_data(path / "rust")
    dest = path / "python"
    dest.mkdir()
    seen = set()
    manifest = {}
    for name, root in [
        ("train", "crates/tritium-py/python/tritium"),
        ("eval", "scripts/tests"),
    ]:
        data = []
        for p in sorted(Path(root).rglob("*.py")):
            if p.name.startswith("test_memory") or p.name.startswith(
                "test_ternary_memory"
            ):
                continue
            raw = p.read_bytes()
            h = hashlib.sha256(raw).hexdigest()
            if raw and h not in seen:
                seen.add(h)
                data.append(raw)
                manifest[str(p)] = [name, h]
        (dest / name).write_bytes(b"\n".join(data))
    (dest / "sources.json").write_text(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
