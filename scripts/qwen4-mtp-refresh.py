"""Pin Qwen's 1207 BF16 drafter without altering an existing checkpoint."""

import argparse
import concurrent.futures
import hashlib
import json
import struct
import subprocess
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SHARDS = {
    31: (
        "666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3",
        3990681344,
    ),
    32: (
        "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24",
        3983571640,
    ),
    33: (
        "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e",
        1775812056,
    ),
}


def refresh(original, url, path, digest, size):
    # These exact revisions differ only in trailing MTP tensors. Trust
    # neither the inferred offset nor the downloaded ranges until the
    # assembled complete shard has the published LFS SHA-256.
    with original.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 1 << 20:
            raise ValueError("invalid header size")
        header = json.loads(f.read(n))
        start = (
            8
            + n
            + min(
                t["data_offsets"][0] for k, t in header.items() if k.startswith("mtp.")
            )
        )
        if not 0 < start < size or original.stat().st_size != size:
            raise ValueError("unexpected original geometry")
        f.seek(0)
        with path.open("xb") as out:
            left = start
            while left:
                data = f.read(min(8 << 20, left))
                if not data:
                    raise ValueError("short source")
                out.write(data)
                left -= len(data)

    def piece(offset):
        count = min(32 << 20, size - offset)
        part = path.with_suffix(f".part-{offset}")
        if part.is_symlink():
            raise ValueError("unexpected range symlink")
        if not part.is_file() or part.stat().st_size != count:
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "150",
                    "--retry",
                    "2",
                    "--max-filesize",
                    str(count),
                    "--range",
                    f"{offset}-{offset + count - 1}",
                    "-fsSL",
                    url,
                    "-o",
                    str(part),
                ],
                check=True,
                timeout=480,
            )
        if part.stat().st_size != count:
            raise ValueError("invalid range")
        return part

    with concurrent.futures.ThreadPoolExecutor(4) as pool, path.open("ab") as out:
        for part in pool.map(piece, range(start, size, 32 << 20)):
            out.write(part.read_bytes())
    with path.open("rb") as f:
        if (
            path.stat().st_size != size
            or hashlib.file_digest(f, "sha256").hexdigest() != digest
        ):
            raise ValueError(f"invalid {original.name}")
    for offset in range(start, size, 32 << 20):
        path.with_suffix(f".part-{offset}").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        raise FileExistsError(args.destination)
    weights = {}
    if args.scratch.is_dir():
        for i, (digest, size) in SHARDS.items():
            name = f"model-{i:05}-of-00033.safetensors"
            path = args.scratch / name
            url = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}/{name}"
            print("fetching", name, flush=True)
            try:
                refresh(args.original / name, url, path, digest, size)
            except FileExistsError:
                raise
            except Exception:
                path.unlink(missing_ok=True)
                raise
            with safe_open(path, framework="pt", device="cpu") as shard:
                for key in shard.keys():  # noqa: SIM118 - safe_open is not a dict
                    if key.startswith("mtp."):
                        if key in weights:
                            raise ValueError("duplicate MTP tensor")
                        weights[key] = shard.get_tensor(key).clone()
            path.unlink()
            print("verified", name, digest, "total tensors", len(weights), flush=True)
    if len(weights) != 31:
        raise ValueError("incomplete draft")
    args.destination.mkdir()
    out = args.destination / "mtp.safetensors"
    save_file(weights, out, metadata={"revision": REV})
    with out.open("rb") as f:
        print(
            json.dumps(
                {
                    "revision": REV,
                    "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
                }
            )
        )


if __name__ == "__main__":
    main()
