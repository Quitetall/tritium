#!/usr/bin/env python3
"""Assemble a local-only Qwen4 T2 child by reference, without rewriting the parent."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assemble(parent, table, out):
    base = parent / "tritium-ternary.json"
    manifest = json.loads(base.read_text())
    meta = json.loads((table / "ple-t2.json").read_text())
    if (manifest["format"] != "tritium.qwen4-ternary-ptq-safetensors-v2"
            or manifest.get("extensions", []) not in ([], ["q8_0-linears"])
            or manifest.get("planes") != 2 or manifest["layers_written"] != 40
            or (parent / "ple-t2.safetensors").exists()):
        raise ValueError("expected an ordinary complete Qwen4 P2 or P2 + Q8 parent")
    source = Path(manifest["source"]).resolve(strict=True)
    if (meta["format"] != "tritium.qwen4-ple-t2-v1" or meta["layer"] != 1
            or meta["row_dim"] != 128 or meta["record_bytes"] != 68
            or meta["rows"] != 160003584
            or meta["index_sha256"] != sha256(source / "model.safetensors.index.json")):
        raise ValueError("table geometry or source mismatch")
    payload = table / "ple-t2.safetensors"
    if sha256(payload) != meta["sha256"]:
        raise ValueError("T2 payload digest mismatch")
    links = [parent / "preserved.safetensors", *(parent / f"layer-{i:02d}.safetensors" for i in range(40)), payload]
    if not all(p.is_file() for p in links):
        raise ValueError("missing checkpoint dependency")
    manifest["extensions"] = [*manifest.get("extensions", []), "ple-t2-v1"]
    manifest["ple_t2_provenance"] = dict(parent_manifest_sha256=sha256(base), table_sha256=meta["sha256"])
    out.mkdir()
    for path in links:
        (out / path.name).symlink_to(path.resolve(strict=True))
    # Publish the model manifest last. A partial child is never selectable.
    temp = out / "manifest.tmp"
    with temp.open("x") as f:
        json.dump(manifest, f, allow_nan=False, indent=1)
    temp.rename(out / "tritium-ternary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.parent, args.table, args.out)
