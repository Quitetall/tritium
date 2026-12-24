"""Compare the Qwen4 launch ABI against the unoptimized Rust device references."""

import argparse
import re
import runpy
from pathlib import Path


TARGETS = ("sm_75", "sm_80", "sm_89")
ABI = runpy.run_path(
    Path(__file__).resolve().parents[3] / "crates/tritium-cuda-kernels/launch_abi.py"
)


def typed_entries(path, target):
    return ABI["image_entries"](path.read_text(), target)


def include_tile(target, *, check):
    if target not in TARGETS or (not check and target != "sm_89"):
        raise ValueError("Q8 timing requires the complete Ada comparison")
    return target == "sm_89"


def entries(path):
    """Width-only comparison for the separate historical general decode checks."""
    source = path.read_text()
    matches = re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(([^)]*)\)", source)
    result = {}
    for name, params in matches:
        kinds = re.findall(r"\.param\s+\.(\w+)", params)
        if name in result or len(kinds) != params.count(".param") or not kinds:
            raise ValueError(f"bad entry: {name}")
        result[name] = tuple(kinds)
    return result


def verify(out, target="sm_89"):
    if target not in TARGETS:
        raise ValueError("unsupported Qwen4 target")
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
        for name, args in typed_entries(out / (module + ".ptx"), target).items():
            if name.startswith(prefixes) and not name.startswith(
                ("q4r_qsa_", "q4r_lowrank_")
            ):
                if name in wanted:
                    raise ValueError(f"duplicate Qwen4 reference entry {name}")
                wanted[name] = args
    candidate = out / "qwen4_oxide.ptx"
    # Screening entries have a separate exhaustive greedy audit.
    wanted.update(
        {
            "q4s_pack": ["ptr"] * 3 + ["u32"],
            "q4s_bounds": ["ptr"] * 5 + ["u32"],
            "q4s_cutoff": ["ptr", "u32", "ptr"],
            "q4s_refine": ["ptr"] * 4 + ["u32"],
        }
    )
    actual = typed_entries(candidate, target)
    ABI["verify_module"]("qwen4", candidate.read_text(), target)
    if len(wanted) != 49 or actual != wanted:
        diff = {
            n: (wanted.get(n), actual.get(n))
            for n in sorted(wanted.keys() | actual.keys())
            if wanted.get(n) != actual.get(n)
        }
        raise ValueError(f"wrong target or ABI ({len(wanted)} expected): {diff}")
    print(f"{len(wanted)} matching entry names and parameter types, {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--target", choices=TARGETS, default="sm_89")
    verify(**vars(parser.parse_args()))
