"""Repeat the two-plane Qwen4 row slices and verify every retained input hash."""

import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

identity = json.loads(Path(__file__).with_name("identity.json").read_text())
src, exe, csv = map(Path, sys.argv[1:])
with csv.open("x") as dst:
    print("file,width,rows,rep,order,variant,ns,bytes_in,bytes_out", file=dst)
    for layer in [0, 17, 39]:
        path = src / f"layer-{layer:02d}.safetensors"
        with path.open("rb") as f:
            header = f.read(int.from_bytes(f.read(8), "little"))
            if (
                hashlib.sha256(header).hexdigest()
                != identity[path.name]["header_sha256"]
            ):
                raise ValueError(f"different checkpoint header in {path.name}")
            meta = json.loads(header)
            root = f.tell()
            print(path, "header", hashlib.sha256(header).hexdigest())
            for tag in ["gate_up", "down"]:
                key = f"model.language_model.layers.{layer}.mlp.experts.{tag}_proj."
                item = meta[key + "trits_d2"]
                scale = meta[key + "scales"]
                assert item["shape"][0] == scale["shape"][0] == 2
                assert item["dtype"] == "U8" and scale["dtype"] == "F16"
                width = item["shape"][-1] * 4
                args = [exe, path]
                digest = hashlib.sha256()
                for obj, size in [(item, 2**22), (scale, 2**18)]:
                    begin, end = obj["data_offsets"]
                    diff = (end - begin) // 2
                    assert diff >= size
                    for plane in [0, 1]:
                        f.seek(root + begin + diff * plane)
                        digest.update(f.read(size))
                    args.extend([str(root + begin), str(diff)])
                if digest.hexdigest() != identity[path.name][tag + "_sha256"]:
                    raise ValueError(f"different {tag} slice in {path.name}")
                args.append(str(width))
                print(
                    "input", tag, digest.hexdigest(), list(map(str, args)), flush=True
                )
                log = subprocess.check_output(args, text=True, timeout=85)
                records = []
                for row in log.splitlines():
                    print(path.name, row, sep=",", file=dst)
                    records.append(list(map(int, row.split(","))))
                assert len(records) == 28 and all(
                    r[4] == (r[2] + r[3]) % 2 for r in records
                )
                times = [
                    [r[5] for r in records if r[4] == idx and r[2] >= 2]
                    for idx in (0, 1)
                ]
                print(
                    "median_ms",
                    [statistics.median(t) / 1e6 for t in times],
                    "paired",
                    statistics.median(a / b for a, b in zip(*times)),
                    flush=True,
                )
