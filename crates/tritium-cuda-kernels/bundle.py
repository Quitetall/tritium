"""Produce a relocatable, deterministic PTX-only archive."""

import argparse
import hashlib
import io
from pathlib import Path
import re
import tarfile
import tempfile

INVENTORY = Path(__file__).with_name("modules.txt")


def package(images, output, target="sm_89"):
    if target not in ("sm_75", "sm_80", "sm_89"):
        raise ValueError("unsupported bundle target")
    names = [line.split()[0] for line in INVENTORY.read_text().splitlines()]
    if not names or len(names) != len(set(names)):
        raise ValueError("empty or repeated module")
    checksums = []
    with tempfile.NamedTemporaryFile(dir=output.parent) as f:
        with tarfile.open(fileobj=f, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            def add(path, payload):
                entry = tarfile.TarInfo(path)
                entry.size = len(payload)
                archive.addfile(entry, io.BytesIO(payload))

            for name in sorted(names):
                if not re.fullmatch("[a-z][a-z0-9_]*", name):
                    raise ValueError("invalid module name")
                path = f"{name}/ptx/{name}.ptx"
                payload = (images / path).read_bytes()
                if re.findall(rb"^\.target\s+(\S+)", payload, re.M) != [target.encode("ascii")]:
                    raise ValueError(f"{name}: expected {target} PTX")
                add(path, payload)
                checksums.append(f"{hashlib.sha256(payload).hexdigest()}  {path}\n")
            add("SHA256SUMS", "".join(checksums).encode("ascii"))
        f.flush()
        # Publish only a complete archive. Never overwrite an earlier build.
        output.hardlink_to(f.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", default="sm_89", choices=("sm_75", "sm_80", "sm_89"))
    package(**vars(parser.parse_args()))
