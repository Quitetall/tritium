"""Verify Rust declarations and actual driver parameter types for every launch."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "decode": ("gemv", "compact", "decode", "prefill", "residual"),
    "qwen4": ("qwen4", "deltanet", "qwen4_moe", "qwen4_screen"),
}
SCALARS = {"i32": "u32", "u32": "u32", "f32": "f32", "f64": "f64",
           "i64": "u64", "usize": "u64", "u64": "u64"}


def declarations(text):
    # Oxide exports only plain free functions with pointer or scalar parameters.
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    result = {}
    for name, args in re.findall(r"#\[kernel\]\s+pub unsafe fn (\w+)\(([^()]*)\)", text):
        if name in result:
            raise ValueError(f"duplicate Rust entry {name}")
        fields = {}
        for arg in args.strip().removesuffix(",").split(",") if args.strip() else []:
            match = re.fullmatch(r"\s*(\w+):\s*((?:\*(?:const|mut) )?\w+)\s*", arg)
            if not match or match[1] in fields:
                raise ValueError(f"invalid argument {name}: {arg}")
            key, kind = match.groups()
            if kind not in SCALARS and not re.fullmatch(
                r"\*(?:const|mut) (?:[iu](?:8|16|32|64)|f(?:32|64))", kind
            ):
                raise ValueError(f"unsupported launch type {name}: {kind}")
            fields[key] = kind
        result[name] = list(fields.items())
    if not result or text.count("#[kernel]") != len(result):
        raise ValueError("unparsed Rust kernel")
    return result


def signatures(module):
    fields = {}
    for part in SOURCES.get(module, [module]):
        new = declarations((ROOT / "device" / f"{part}.rs").read_text())
        if new.keys() & fields.keys():
            raise ValueError(f"duplicate export in {part}")
        fields.update(new)
    if module == "decode":
        gemv = fields["gemv"]
        idx = gemv.index(("out", "*mut f32"))
        fields["gemv_add"] = gemv[:idx] + [("residual", "*const f32")] + gemv[idx:]
        fields["gemv_batch"] = gemv
    return fields


def specification():
    rows = []
    for line in (ROOT / "modules.txt").read_text().splitlines():
        name, _ = line.split()
        for function, args in sorted(signatures(name).items()):
            signature = " ".join(f"{field}:{kind.replace(' ', '')}" for field, kind in args)
            rows.append(f"{name} {function} {signature}".rstrip())
    return "\n".join(rows) + "\n"


def verify_source():
    expected = (ROOT / "launches.txt").read_text()
    actual = specification()
    if actual != expected:
        changed = sorted(set(expected.splitlines()) ^ set(actual.splitlines()))
        raise ValueError(f"Rust launch contract drift: {changed[:4]}")
    return len(actual.splitlines())


def image_entries(text, target):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    if (re.findall(r"^\.target\s+(.+)$", text, re.M) != [target]
            or re.findall(r"^\.address_size\s+(\w+)", text, re.M) != ["64"]):
        raise ValueError(f"expected 64-bit {target} PTX")
    result = {}
    for name, args in re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(([^)]*)\)", text):
        if name in result:
            raise ValueError(f"duplicate PTX entry {name}")
        kinds = []
        for arg in args.split(",") if args.strip() else []:
            match = re.fullmatch(
                r"\s*\.param\s+\.(u32|u64|f32|f64)(\s+\.ptr\s+\.align\s+1)?\s+\w+\s*", arg)
            if not match or (match[2] and match[1] != "u64"):
                raise ValueError(f"invalid PTX argument {name}: {arg}")
            kinds.append("ptr" if match[2] else match[1])
        result[name] = kinds
    if not result or len(re.findall(r"\.entry\b", text)) != len(result):
        raise ValueError("unparsed PTX entry")
    return result


def verify_module(module, text, target):
    wanted = {
        name: ["ptr" if kind.startswith("*") else SCALARS[kind] for _, kind in fields]
        for name, fields in signatures(module).items()
    }
    actual = image_entries(text, target)
    if wanted != actual:
        diff = {name: (wanted.get(name), actual.get(name)) for name in wanted.keys() | actual.keys()
                if wanted.get(name) != actual.get(name)}
        raise ValueError(f"{module} driver ABI mismatch: {diff}")
    return len(wanted)


def verify(images, target):
    inventory = verify_source()
    total = 0
    for line in (ROOT / "modules.txt").read_text().splitlines():
        name, _ = line.split()
        text = (images / name / "ptx" / f"{name}.ptx").read_text()
        n = verify_module(name, text, target)
        total += n
        print(name, n)
    if total != inventory:
        raise ValueError("incomplete device inventory")
    print(f"{total} Rust launch signatures verified on {target} PTX")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--target", default="sm_89", choices=["sm_75", "sm_80", "sm_89"])
    verify(**vars(parser.parse_args()))
