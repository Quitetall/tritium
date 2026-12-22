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
    if entries(images / "eat/ptx/eat.ptx") != {"eat_validate", "eat_step"}:
        raise SystemExit("EAT kernel inventory mismatch")
    for name, source in [
        ("general", "decode"),
        ("train", "train_grad"),
        ("qtea", "qtea"),
        ("semantic", "semantic_additive"),
        ("tq", "tq2_0_add"),
        ("imma", "tq2_0_imma"),
        ("salt", "salt_v2"),
        ("salt_mma", "salt_v2_mma"),
        ("deltanet", "qwen35_deltanet"),
        ("qwen4_moe", "qwen4_moe"),
        ("qwen35_decode", "qwen35_decode"),
        ("qwen4_resident", "qwen4_resident"),
        ("dflash", "dflash"),
    ]:
        expected = entries(reference / (source + ".ptx"))
        actual = entries(images / name / "ptx" / (name + ".ptx"))
        if name == "qwen4_resident":
            # MTP lives in a separate draft module or the Ada serving overlay.
            draft = {"q4m_norm", "q4m_add", "q4m_experts"}
            if not draft <= expected:
                raise SystemExit(f"incomplete NVCC draft reference: {draft - expected}")
            expected -= draft
        if name == "imma":
            expected.update(
                f"imma_m{m}_n{n}"
                for m, n in [
                    (16, 16),
                    (32, 8),
                    (32, 16),
                    (64, 16),
                    (32, 32),
                    (16, 32),
                    (64, 8),
                ]
            )
        if actual != expected:
            raise SystemExit(
                f"{name} missing {expected - actual}, unexpected {actual - expected}"
            )
        print(f"{name} {len(actual)} matching entry names")
