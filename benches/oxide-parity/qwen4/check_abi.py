"""Compare the Ada Qwen4 launch ABI against the unoptimized Rust device references."""

import argparse
import re
from pathlib import Path


def entries(path):
    source = path.read_text()
    matches = re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(([^)]*)\)", source)
    result = {}
    for name, params in matches:
        kinds = re.findall(r"\.param\s+\.(\w+)", params)
        if name in result or len(kinds) != params.count(".param") or not kinds:
            raise ValueError(f"bad entry: {name}")
        result[name] = tuple(kinds)
    return result


def verify(out):
    wanted = {}
    for module, prefixes in [
        ("qwen4_resident", ("q4m_", "q4r_")),
        (
            "qwen35_decode",
            ("q35_att", "q35_sigmoid_mul", "q35_argmax", "q35_signed_fwht"),
        ),
        ("salt_v2", ("salt_v2_stream_f32_", "salt_v2_stream_rows")),
        ("qwen4_moe", ("q4_",)),
        ("qwen35_deltanet", ("qwen35_",)),
    ]:
        for name, args in entries(out / (module + ".ptx")).items():
            if name.startswith(prefixes) and not name.startswith(
                ("q4r_qsa_", "q4r_lowrank_")
            ):
                wanted[name] = args
    candidate = out / "qwen4_oxide.ptx"
    # Screening entries have a separate exhaustive greedy audit.
    wanted.update(
        {
            "q4s_pack": ("u64",) * 3 + ("u32",),
            "q4s_bounds": ("u64",) * 5 + ("u32",),
            "q4s_cutoff": ("u64", "u32", "u64"),
            "q4s_refine": ("u64",) * 4 + ("u32",),
        }
    )
    actual = entries(candidate)
    if (
        ".target sm_89" not in candidate.read_text()
        or len(wanted) != 49
        or actual != wanted
    ):
        diff = {
            n: (wanted.get(n), actual.get(n))
            for n in sorted(wanted.keys() | actual.keys())
            if wanted.get(n) != actual.get(n)
        }
        raise ValueError(f"wrong target or ABI ({len(wanted)} expected): {diff}")
    print(f"{len(wanted)} matching entry names and parameter types, sm_89")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    verify(parser.parse_args().out)
