"""Inventory file bytes by inode, and optional Linux process memory snapshots."""

import argparse
import collections
import json
import subprocess
from pathlib import Path


def inventory(inputs):
    seen = {}
    groups = {}
    for role, root in inputs:
        if not role or role in groups:
            raise ValueError("empty or duplicate role")
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        files = []
        for path in paths:
            if path.is_dir():
                if path.is_symlink():
                    raise ValueError("list linked directories separately")
                continue
            if not path.is_file():
                raise ValueError(f"unresolved file {path}")
            st = path.stat()
            inode = (st.st_dev, st.st_ino)
            previous = seen.get(inode)
            files.append(
                {
                    "path": str(path),
                    "bytes": st.st_size,
                    "allocated": st.st_blocks * 512,
                    "alias_of": previous,
                }
            )
            seen[inode] = previous or str(path)
        if not files:
            raise ValueError(f"no files in {root}")
        groups[role] = {"files": files, "logical_bytes": sum(r["bytes"] for r in files)}
    unique = [f for g in groups.values() for f in g["files"] if f["alias_of"] is None]
    return {
        "groups": groups,
        "distinct_inode_bytes": sum(f["bytes"] for f in unique),
        "allocated_inode_bytes": sum(f["allocated"] for f in unique),
    }


def process(pid, gpu):
    root = Path("/proc") / str(pid)

    def start():
        return int((root / "stat").read_text().rsplit(")", 1)[1].split()[19])

    ident = start()
    fields = {}
    for file in ("smaps_rollup", "status"):
        for line in (root / file).read_text().splitlines():
            name, _, rest = line.partition(":")
            if name in {
                "Pss",
                "Rss",
                "Pss_Anon",
                "Pss_File",
                "Pss_Shmem",
                "VmHWM",
                "Swap",
            }:
                value, unit = rest.split()
                if unit != "kB":
                    raise ValueError(unit)
                fields[name] = int(value) * 1024
    if not {"Pss", "Rss", "VmHWM"} <= fields.keys():
        raise ValueError("incomplete memory snapshot")
    devices = None
    if gpu:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=10,
            text=True,
        )
        devices = collections.defaultdict(int)
        for line in out.splitlines():
            process_id, uuid, mib = line.split(", ")
            if int(process_id) == pid:
                devices[uuid] += int(mib) * 2**20
        if not devices:
            raise ValueError("no matching compute process")
    if start() != ident:
        raise ValueError("PID changed")
    return {
        "pid": pid,
        "start_ticks": ident,
        "host_bytes": fields,
        "device_bytes": devices,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files", nargs=2, action="append", metavar=("ROLE", "PATH"))
    p.add_argument("--pid", type=int)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    if not (a.files or a.pid) or a.gpu and not a.pid:
        p.error("provide files or PID, GPU requires PID")
    result = inventory([(k, Path(v)) for k, v in a.files or []])
    if a.pid:
        result["process"] = process(a.pid, a.gpu)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
