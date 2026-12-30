"""Development-only service attribution. Never suppress a GPU process."""

import os
import re
import time
from pathlib import Path

CONTROL = {
    "blut-web.service": ("app.slice", ["blut-web"]),
    "gh-runner@lamquant.service": (
        "ci.slice",
        ["Runner.Listener", "run-helper.sh", "run.sh"],
    ),
}


def facts(path):
    if any(p.is_dir() for p in path.iterdir()):
        raise ValueError("nested activity")
    pids = sorted(map(int, (path / "cgroup.procs").read_text().split()))
    if not pids:
        raise ValueError("empty service")
    names = sorted(
        (Path("/proc") / str(pid) / "comm").read_text().strip() for pid in pids
    )
    cpu = int(
        dict(row.split() for row in (path / "cpu.stat").read_text().splitlines())[
            "usage_usec"
        ]
    )
    return pids, names, cpu


def classify(names, own, root, read=facts, pause=time.sleep):
    """Only known process sets below 2 ms CPU over a 100 ms interval are idle."""
    evidence = {}
    candidates = {}
    for name in names:
        if name == own and re.fullmatch(r"blut-cmd-run-[0-9]+-[0-9]+\.service", name):
            evidence[name] = "self"
        elif name in CONTROL:
            path = root / CONTROL[name][0] / name
            try:
                candidates[name] = (path, read(path))
            except (OSError, ValueError, KeyError):
                continue
    if candidates:
        pause(0.1)
    for name, (path, before) in candidates.items():
        try:
            after = read(path)
        except (OSError, ValueError, KeyError):
            continue
        if (
            before[:2] == after[:2]
            and before[1] == CONTROL[name][1]
            and 0 <= after[2] - before[2] <= 2000
        ):
            evidence[name] = {
                "idle_cpu_us": after[2] - before[2],
                "processes": before[1],
            }
    return [name for name in names if name not in evidence], evidence


def development_services(names):
    uid = os.getuid()
    root = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")
    own = None
    try:
        group = Path("/sys/fs/cgroup") / Path(
            "/proc/self/cgroup"
        ).read_text().strip().removeprefix("0::/")
        if group.parent == root / "app.slice" and os.getpid() in map(
            int, (group / "cgroup.procs").read_text().split()
        ):
            own = group.name
    except (OSError, ValueError):
        pass
    return classify(names, own, root)
