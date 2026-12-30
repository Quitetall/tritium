"""Two additional local domains with disjoint file sets. Keep source bytes local."""

import gzip
import hashlib
import json
from pathlib import Path


def build(root):
    hashes = set()
    for name, train, test in [
        ("manual", "/usr/share/man/man1", "/usr/share/man/man5"),
        ("headers", "/usr/include/glm", "/usr/include/fmt"),
    ]:
        dest = root / name
        dest.mkdir()
        receipt = {}
        for split, folder in [("train", train), ("eval", test)]:
            parts = []
            for path in sorted(Path(folder).rglob("*")):
                if path.is_symlink() or not path.is_file():
                    continue
                if name == "manual":
                    if path.suffix != ".gz":
                        continue
                    raw = gzip.decompress(path.read_bytes())
                else:
                    if path.suffix not in (".h", ".hpp", ".inl"):
                        continue
                    raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest in hashes or not raw:
                    continue
                hashes.add(digest)
                receipt[str(path)] = [split, digest]
                parts.append(raw)
                if sum(map(len, parts)) > 1500000:
                    break
            text = b"\n".join(parts)
            if len(text) < 70000:
                raise ValueError("insufficient text")
            (dest / split).write_bytes(text)
        (dest / "sources.json").write_text(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
