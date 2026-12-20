"""Compare the exported production CUDA entry sets of NVCC and Oxide images."""
import re
import sys
from pathlib import Path

def entries(path):
    names = re.findall(r"\.visible\s+\.entry\s+(\w+)\(", path.read_text())
    if not names or len(names) != len(set(names)):
        raise SystemExit(f"{path} has no entries or has duplicates")
    return set(names)

if __name__ == "__main__":
    reference, images = map(Path, sys.argv[1:])
    for name, source in [
        ("semantic", "semantic_additive"),
        ("tq", "tq2_0_add"),
        ("imma", "tq2_0_imma"),
        ("salt", "salt_v2"),
        ("salt_mma", "salt_v2_mma"),
    ]:
        expected = entries(reference / (source + ".ptx"))
        actual = entries(images / name / "ptx" / (name + ".ptx"))
        if actual != expected:
            raise SystemExit(f"{name} missing {expected-actual}, unexpected {actual-expected}")
        print(f"{name} {len(actual)} matching entry names")
