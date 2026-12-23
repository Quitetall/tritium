"""Check host conformance and agreement with the pre-existing B3 expert image."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def check(records, cache):
    index = (cache / "index.json").read_bytes()
    if (
        hashlib.sha256(index).hexdigest()
        != "62c4abb1ea0f7894aa3005d409f7467f8b8b34e42d30d2050c91a29f813d23a3"
    ):
        raise ValueError("unexpected prepack index")
    tensors = json.loads(index)["records"]
    data = cache / "experts.b3"
    if data.stat().st_size != 14092861440:
        raise ValueError("unexpected B3 cache size")
    groups = defaultdict(dict)
    meta, *logs = [json.loads(s) for s in records.read_text().splitlines()]
    for trial in logs:
        p, n, k, m = map(trial.__getitem__, ("planes", "n", "k", "m"))
        layout = trial["layout"]
        key = trial.get("layer"), trial.get("matrix"), p, n, k, m
        if layout in groups[key]:
            raise ValueError("duplicate case")
        groups[key][layout] = trial
        if trial["scales"] != n * k * p // 64 or trial[
            "payload"
        ] != n * k * p // 256 * (64 if layout in ("dot", "d2") else 52):
            raise ValueError("invalid physical accounting")
        if meta["device"] and [
            (v["warps"], v["exact_words"]) for v in trial["device"]
        ] != [(4, n * m), (8, n * m)]:
            raise ValueError("incomplete GPU coverage")
    expected = {
        (None, None, p, n, k, m)
        for p in range(1, 5)
        for n, k, m in [
            (1, 256, 1),
            (7, 512, 2),
            (8, 1024, 3),
            (37, 2048, 4),
            (9, 4096, 7),
        ]
    }
    expected |= {
        (layer, matrix, 2, n, k, m)
        for layer in (0, 17, 39)
        for matrix, n, k in [("gate_up", 1024, 2048), ("down", 2048, 512)]
        for m in (1, 2, 3, 4, 8)
    }
    if set(groups) != expected:
        raise ValueError("missing or unexpected shapes")
    with data.open("rb") as f:
        checked = 0
        for (layer, matrix, p, n, k, m), views in groups.items():
            layouts = {"dot", "b3", "d2", "interleaved"} | ({"b9"} if p == 2 else set())
            if set(views) != layouts:
                raise ValueError("missing layout")
            if views["d2"]["packed_sha256"] != views["dot"]["packed_sha256"]:
                raise ValueError("integer D2 representation mismatch")
            for name in ("activation_sha256", "scale_sha256", "expected_sha256"):
                if (
                    len(
                        {
                            v[name]
                            for kind, v in views.items()
                            if kind != "dot" or name == "scale_sha256"
                        }
                    )
                    != 1
                ):
                    raise ValueError(f"mismatched layout controls {name}")
            if layer is None:
                continue
            b = views["b3"]
            record = tensors[2 * layer + int(matrix == "down")]
            for field, at, digest in [
                ("payload", record["offset"], "packed_sha256"),
                ("scales", record["offset"] + n * k * 2 * 52, "scale_sha256"),
            ]:
                f.seek(at)
                if hashlib.sha256(f.read(b[field])).hexdigest() != b[digest]:
                    raise ValueError(f"B3 mismatch {layer} {matrix} {field}")
            checked += 1
    print(
        "cases",
        len(logs),
        "families",
        len(groups),
        "real B3 checks",
        checked,
        "GPU",
        meta["device"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    check(**vars(args))
