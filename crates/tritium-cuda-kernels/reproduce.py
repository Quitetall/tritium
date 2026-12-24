"""Compare two independent CUDA Oxide builds without opening a CUDA context."""

import argparse
import csv
import hashlib
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
abi = runpy.run_path(ROOT / "launch_abi.py")
verify_source = abi["verify_source"]
verify_module = abi["verify_module"]
signatures = abi["signatures"]
package = runpy.run_path(ROOT / "bundle.py")["package"]
TARGETS = ("sm_75", "sm_80", "sm_89")


def blake3_hex(data):
    from blake3 import blake3

    return blake3(data).hexdigest()


def pair(left, right):
    if left.is_symlink() or right.is_symlink() or left.samefile(right):
        raise ValueError(f"reused build input {left} or {right}")
    data = left.read_bytes()
    if not data or data != right.read_bytes():
        raise ValueError(f"empty or different build outputs at {left} and {right}")
    return data


def check_exports(target, expected, header, symbols):
    arch = re.findall(
        r"^64-bit ELF: type=ET_EXEC, .*?\bsm=(\d+),", header, re.MULTILINE
    )
    if arch != [target.removeprefix("sm_")]:
        raise ValueError(f"expected one {target} ELF image")
    actual = re.findall(
        r"^FUNC\s+GLOBAL\s+DEFAULT\s+ENTRY\s+(\S+)\s*$", symbols, re.MULTILINE
    )
    if not actual or sorted(actual) != sorted(expected):
        raise ValueError(f"{target} assembled entries differ from Rust declarations")


def assemble(path, target, expected):
    # cuobjdump reads the file directly. Never load the qualification module.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "image.cubin"
        # The assembler records flags in the cubin. Match the flags used
        # for the reviewed bundle inventory, including the verbose option.
        subprocess.run(
            ["ptxas", "-v", f"-arch={target}", path, "-o", out],
            check=True,
            timeout=90,
        )
        header, symbols = (
            subprocess.check_output(["cuobjdump", option, out], text=True, timeout=60)
            for option in ("-elf", "-symbols")
        )
        check_exports(target, expected, header, symbols)
        return out.read_bytes()


def compare(first, second, target):
    if target not in TARGETS:
        raise ValueError("unsupported target")
    names = [
        line.split()[0] for line in (ROOT / "modules.txt").read_text().splitlines()
    ]
    pins = [line.split() for line in (ROOT / f"{target}.b3").read_text().splitlines()]
    if (
        not names
        or len(names) != len(set(names))
        or any(len(row) != 2 for row in pins)
        or [row[0] for row in pins] != names
    ):
        raise ValueError(f"inconsistent {target} pin inventory")
    declared = verify_source()
    rows = []
    for name, pin in pins:
        if not re.fullmatch("[a-z][a-z0-9_]*", name):
            raise ValueError("invalid module name")
        relative = f"images/{name}/ptx/{name}.ptx"
        a, b = first / relative, second / relative
        data = pair(a, b)
        if blake3_hex(data) != pin:
            raise ValueError(f"{target} {name} does not match source pin")
        count = verify_module(name, data.decode("utf-8"), target)
        exports = signatures(name)
        cubin = assemble(a, target, exports)
        if not cubin or cubin != assemble(b, target, exports):
            raise ValueError(f"{target} {name} assembly is not reproducible")
        rows.append(
            {
                "target": target,
                "module": name,
                "entries": count,
                "ptx_bytes": len(data),
                "cubin_bytes": len(cubin),
                "ptx_sha256": hashlib.sha256(data).hexdigest(),
                "cubin_sha256": hashlib.sha256(cubin).hexdigest(),
                "ptx_blake3": pin,
            }
        )
    if sum(row["entries"] for row in rows) != declared:
        raise ValueError("incomplete launch inventory")
    filename = f"tritium-{target}.tar"
    data = pair(first / filename, second / filename)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / filename
        package(first / "images", fresh, target)
        if fresh.read_bytes() != data:
            raise ValueError(f"{target} archive differs from the verified modules")
    print(target, "archive SHA-256", hashlib.sha256(data).hexdigest(), file=sys.stderr)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--target", choices=TARGETS, required=True)
    args = parser.parse_args()
    try:
        rows = compare(args.first, args.second, args.target)
    except (ValueError, ImportError, OSError, subprocess.SubprocessError) as err:
        raise SystemExit(str(err)) from err
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
