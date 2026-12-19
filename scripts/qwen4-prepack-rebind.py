"""Pin an existing expert image to the lossless T2/B3 child, without copying it."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import blake3


def pin(path):
    return blake3.blake3(path.read_bytes()).hexdigest()


def rebind(tool, original, child, cache, root):
    if pin(cache / "index.json") != cache.name:
        raise ValueError("expert index pin mismatch")
    parent = original / "tritium-ternary.json"
    manifest = child / "tritium-ternary.json"
    # Require a verified exact transcode and identical, not just similar, layers.
    subprocess.run(
        [tool.with_name("qwen4_ple_b3"), "verify", original, child],
        timeout=600,
        check=True,
    )
    index = json.loads((cache / "index.json").read_bytes())
    if index["source"]["manifest"] != pin(parent):
        raise ValueError("image belongs to another parent")
    provenance = json.loads(manifest.read_bytes())["ple_t2_provenance"]
    if (
        provenance["parent_manifest_sha256"]
        != hashlib.sha256(parent.read_bytes()).hexdigest()
    ):
        raise ValueError("parent changed")
    index["source"]["manifest"] = pin(manifest)
    data = json.dumps(index, separators=(",", ":")).encode()
    digest = blake3.blake3(data).hexdigest()
    destination = root / digest
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / digest
        staging.mkdir()
        with (staging / "index.json").open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(cache / "experts.b3", staging / "experts.b3")
        # Native reader checks current source stamps, hash of every packed
        # payload and scale, and equality against an independent fresh pack.
        subprocess.run([tool, "compare", child, staging], timeout=900, check=True)
        staging.rename(destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tool", "original", "child", "cache", "root"):
        parser.add_argument(arg, type=Path)
    rebind(**vars(parser.parse_args()))
