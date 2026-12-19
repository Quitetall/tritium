"""Pin one verified native MTP benchmark for local dispatch.

This is an operator tool, not a release receipt. Use only trusted local
files from the same run. The executor rechecks the paired speed gates.
"""
import argparse
import hashlib
import json
import math
import shlex
from pathlib import Path
from statistics import mean

import blake3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return blake3.blake3().update_mmap(path).hexdigest()


def profile(raw, checked, requests, prepack, draft, compact, output, inputs):
    result = json.loads(checked.read_bytes())
    # The operator supplies a trusted record of hashes and actual launch
    # commands. Do not rebind good timings to a different draft or image.
    manifest = json.loads(inputs.read_bytes())
    argv = shlex.split(manifest["commands"][raw.stem])
    check(argv[-1] == "auto" and argv[-2] == "5", "expected five adaptive blocks")
    check(argv[-3] == str(requests) and argv[-6] == str(draft), "wrong inputs")
    check(argv[-5] == (str(compact) if compact else "-"), "wrong draft child")
    check(f"TRITIUM_QWEN4_PREPACK={prepack}" in argv, "wrong prepack pin")
    for path in [draft, requests, prepack / "index.json", Path(argv[-8]), Path(argv[-4]), compact]:
        if path is not None:
            with path.open("rb") as file:
                check(hashlib.file_digest(file, "sha256").hexdigest() == manifest["sha256"][str(path)],
                      "changed input")
    samples = raw.with_suffix(".samples").read_bytes()
    check(samples and hashlib.sha256(samples).hexdigest() == result["telemetry_sha256"],
          "wrong telemetry")
    check(not any(json.loads(s)["other"] for s in samples.splitlines()), "GPU contention")
    log = raw.with_suffix(".log").read_text().splitlines()
    check(log[-1].endswith(f"{raw.stem} status 0"), "incomplete process")
    (device,) = [line.split(",")[0] for line in log if ", GPU-" in line]
    check(hashlib.sha256(raw.read_bytes()).hexdigest() == result["sha256"], "wrong raw log")
    rows = [json.loads(s) for s in raw.read_bytes().splitlines()]
    check(rows[-1] == {"stage": "complete", "requests": 34, "blocks": 5}, "incomplete")
    check(rows[0]["adaptive"] and rows[0]["compact"] == bool(compact), "wrong mode")
    check(result["checked"] == 680 and result["load"] == rows[0], "unverified")
    check(digest(prepack / "index.json") == prepack.name, "wrong prepack")
    check(hashlib.sha256(requests.read_bytes()).hexdigest() ==
          "186762d33ce6f5832204f0127988e945f50d8003601b23ffc58b9c3792fa6f14", "not the frozen pilot")
    prompts = [json.loads(s) for s in requests.read_bytes().splitlines()]
    (costs,) = [r["costs"] for r in rows if r["stage"] == "calibration"]
    measured = [r for r in rows if r["stage"] == "bench"]
    check(len(measured) == 680, "wrong request count")
    for i, r in enumerate(measured):
        ref = measured[i % 34]
        check((r["block"], r["leg"], r["adaptive"], r["id"]) ==
              (i // 136, i // 34 % 4, i // 34 % 4 in (1, 2), prompts[i % 34]["id"]), "order")
        check(all(r[k] == ref[k] for k in ("prompt", "tokens", "position")), "divergence")
        check(math.isfinite(r["seconds"]) and r["seconds"] > 0, "invalid time")
    check(any(s["depth"] for r in measured for s in r["rounds"]), "no speculation")

    def pairs(select):
        def rate(leg):
            group = [r for i, r in enumerate(measured[leg*34:(leg+1)*34]) if select(prompts[i])]
            tokens = sum(len(r["tokens"]) - (r["tokens"][-1] in (248044, 248046)) for r in group)
            return tokens / sum(r["seconds"] for r in group)

        return [[mean([rate(i), rate(i+3)]), mean([rate(i+1), rate(i+2)])]
                for i in range(0, 20, 4)]

    data = dict(version=1, device=device, prepack=prepack.name,
                draft=str(draft.absolute()), draft_hash=digest(draft),
                compact=str(compact.absolute()) if compact else None,
                compact_hash=digest(compact) if compact else None, costs=costs,
                mixed=pairs(lambda q: True),
                chat=pairs(lambda q: q["id"].startswith("chat/")),
                long=pairs(lambda q: q["max_new_tokens"] > 256))
    for name, key in [("mixed", "tps"), ("chat", "chat"), ("long", "gsm8k")]:
        check(data[name] == result["metrics"][key]["pairs"], "inconsistent paired rates")
    payload = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    dest = output / blake3.blake3(payload).hexdigest()
    with dest.open("xb") as f:
        f.write(payload)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "checked", "requests", "prepack", "draft", "output", "inputs"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--compact", type=Path)
    profile(**vars(parser.parse_args()))
