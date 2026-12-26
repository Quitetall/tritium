"""Pin one verified native MTP benchmark for local dispatch.

This is an operator tool, not a release receipt. Use only trusted local
files from the same run. The executor rechecks the paired speed gates.
"""

import argparse
import hashlib
import json
import shlex
from pathlib import Path
from statistics import mean

import blake3
from qwen4_mtp_audit import BF16, REQUESTS, audit, check, pinned, rows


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
    binary, model, trace = Path(argv[-8]), Path(argv[-7]), Path(argv[-4])
    for path in [
        draft,
        requests,
        prepack / "index.json",
        binary,
        trace,
        compact,
        model / "tritium-ternary.json",
    ]:
        if path is not None:
            with path.open("rb") as file:
                check(
                    hashlib.file_digest(file, "sha256").hexdigest()
                    == manifest["sha256"][str(path)],
                    "changed input",
                )
    # The timing log may agree with itself even when every leg generates
    # the same wrong continuation. Replay against the independent serial pin.
    (control,) = [Path(p) for p, h in manifest["sha256"].items() if h == BF16]
    observed = audit(raw, requests, trace, control, binary=binary)
    check(observed == result, "calibration report differs from replay")
    check(observed["load"]["compact"] == bool(compact), "wrong mode")
    check(digest(prepack / "index.json") == prepack.name, "wrong prepack")
    # Retain a separate reduction by budget, independent of the GSM8K label.
    raw_bytes = raw.read_bytes()
    check(
        hashlib.sha256(raw_bytes).hexdigest() == observed["sha256"], "changed raw log"
    )
    measured = [r for r in rows(raw_bytes) if r["stage"] == "bench"]
    prompts = rows(pinned(requests, REQUESTS))
    costs = observed["calibration"][0]["costs"]

    def pairs(select):
        def rate(leg):
            group = [
                r
                for i, r in enumerate(measured[leg * 34 : (leg + 1) * 34])
                if select(prompts[i])
            ]
            tokens = sum(
                len(r["tokens"]) - (r["tokens"][-1] in (248044, 248046)) for r in group
            )
            return tokens / sum(r["seconds"] for r in group)

        return [
            [mean([rate(i), rate(i + 3)]), mean([rate(i + 1), rate(i + 2)])]
            for i in range(0, 20, 4)
        ]

    data = {
        "version": 1,
        "device": "NVIDIA GeForce RTX 4090",
        "prepack": prepack.name,
        "draft": str(draft.absolute()),
        "draft_hash": digest(draft),
        "compact": str(compact.absolute()) if compact else None,
        "compact_hash": digest(compact) if compact else None,
        "costs": costs,
        "mixed": pairs(lambda q: True),
        "chat": pairs(lambda q: q["id"].startswith("chat/")),
        "long": pairs(lambda q: q["max_new_tokens"] > 256),
    }
    for name, key in [("mixed", "tps"), ("chat", "chat"), ("long", "gsm8k")]:
        check(
            data[name] == result["metrics"][key]["pairs"], "inconsistent paired rates"
        )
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
