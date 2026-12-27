"""Separate locked training and scoring for the 16-bit evidence study."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/experiments/eat-o"
STUDY = BASE / "p2-bin-test-20261227"
PREVIOUS = BASE / "p2-bin-credit-20261227/curve.csv"
MANIFEST = BASE / "transfer-20261222/input.sha256"
RATES = {"bin": [6, 7], "probe8": [7, 7], "ste": [1, 1], "carry": [1, 1]}
SETS = ("mnist", "fashion")
N = 101632


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, value):
    with p.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, timeout=20, text=True
    ).strip()


def order():
    methods = list(RATES)
    for ds in SETS:
        for seed in range(1, 16):
            shift = (seed - 1) % len(methods)
            arms = methods[shift:] + methods[:shift]
            if seed % 2 == 0:
                arms.reverse()
            for arm in arms:
                yield ds, arm, seed


def key(job):
    ds, arm, seed = job
    return f"{ds}-{arm}-{seed}"


def identities(root, scoring):
    check(
        sha(MANIFEST)
        == "429b1cb3293f50a4f11ccd4c3a3fdcb3ad6bcbbb9f9e6f2de10a7c15f3d864bd",
        "manifest",
    )
    records = [l.split() for l in MANIFEST.read_text().splitlines()]
    expected = {
        name: digest for digest, name in records if scoring or "/train-" in name
    }
    check(len(expected) == (8 if scoring else 4), "incomplete inventory")
    check(
        all(sha(root / name) == digest for name, digest in expected.items()),
        "dataset changed",
    )
    return expected


def references():
    check(
        sha(PREVIOUS)
        == "11e04177fb989cd4a79728ee6966438a6af7aeac0f1dc8624af186f790c03dd8",
        "validation",
    )
    with PREVIOUS.open() as f:
        rows = {
            (r["dataset"], r["arm"], int(r["seed"])): r
            for r in csv.DictReader(f)
            if r["step"] == "20000"
            and r["arm"] in RATES
            and [int(r["hidden"]), int(r["output"])] == RATES[r["arm"]]
        }
    check(set(rows) == {job for job in order() if job[2] <= 5}, "prior controls")
    return rows


def bank(p, arm):
    import blake3
    import numpy as np

    payload = (p / "bank.bin").read_bytes()
    weights = (p / "weights.bin").read_bytes()
    check(len(payload) == 2 * N and len(weights) == N, "bank size")
    if arm in ("bin", "probe8"):
        raw = np.frombuffer(payload, dtype="<u2")
        values = (raw & 15).astype(np.int32) - 4
        check(
            np.all(values <= 4)
            and not np.any((values == 4) & ((raw & 1008) != 0))
            and not np.any((values == -4) & ((raw >> 10) != 0)),
            "invalid direct bank",
        )
    else:
        raw = np.frombuffer(payload, dtype="<i2").astype(np.int32)
        check(not np.any(raw == -32768), "invalid latent")
        values = np.sign(raw) * np.minimum(4, (np.abs(raw) + 256) // 512)
    check(values.astype("i1").tobytes() == weights, "weight reconstruction")
    h = blake3.blake3(weights + b"\x00" + (6).to_bytes(8, "little")).hexdigest()
    return values, h, blake3.blake3(payload).hexdigest()


def verify_train(job, report, dest, prior):
    ds, arm, seed = job
    check(
        ds in SETS
        and report["arm"] == arm
        and report["seed"] == seed
        and report["shift"] == RATES[arm],
        "training identity",
    )
    check(
        report["state_bytes"] == 2 * N
        and report["steps"] == 20_000
        and report["train_us"] > 0,
        "training scope",
    )
    check(len(bytes.fromhex(report["initial"])) == 32, "initial model")
    _, model, digest = bank(dest, arm)
    check((report["model"], report["bank"]) == (model, digest), "bank digest")
    s = report["stats"]
    check(all(type(x) is int and x >= 0 for x in s.values()), "negative movement")
    check(
        0
        <= report["numerator_reversals"]
        <= s["transitions"]
        == s["minus"] + s["plus"]
        == s["hidden_transitions"] + s["output_transitions"],
        "level changes",
    )
    check(
        s["fine_changes"] + s["coarse_changes"] == s["transitions"] + s["both"],
        "trit changes",
    )
    if arm in ("bin", "probe8"):
        check(
            s["skips"] == s["coarse_jumps"] == s["clamps"] == 0
            and s["distance"] == s["transitions"]
            and s["fine_jumps"] == s["both"] == s["coarse_changes"],
            "non-adjacent transition",
        )
    if seed <= 5:
        fields = s | {k: report[k] for k in ("model", "bank", "numerator_reversals")}
        check(
            all(prior[job][k] == str(value) for k, value in fields.items()),
            "replication drift",
        )


def snapshot(out, prior):
    files = {}
    initial = {}
    for job in order():
        _ds, _arm, seed = job
        path = out / key(job)
        rec = read(out / (key(job) + ".train.json"))
        result = rec["result"]
        verify_train(job, result, path, prior)
        check(
            initial.setdefault(seed, result["initial"]) == result["initial"],
            "inconsistent initialization",
        )
        for p in (
            path / "weights.bin",
            path / "bank.bin",
            out / (key(job) + ".train.json"),
            out / (key(job) + ".train-start.json"),
        ):
            files[str(p.relative_to(out))] = sha(p)
    check(len(files) == 480 and len(set(initial.values())) == 15, "training coverage")
    return {"files": files, "environment": sha(out / "environment.json")}


def scores(data, levels):
    import numpy as np

    pixels, labels = data
    a = levels[: 784 * 128].reshape(128, 784)
    b = levels[784 * 128 :].reshape(10, 128)

    # Integer inputs and exact sums below 2**24 in both products. Use
    # float64 BLAS for independent replay, with explicit checks before casts.
    def product(x, y):
        z = x.astype(np.float64) @ y.astype(np.float64).T
        check(
            np.all(np.abs(z) < 2**24) and np.array_equal(z, z.astype(np.int32)),
            "inexact product",
        )
        return z.astype(np.int32)

    hidden = np.maximum(0, product(pixels, a)) // 768
    raw = product(hidden, b)
    logits = (np.sign(raw) * (np.abs(raw) // 6)).astype(np.int64)
    choices = logits.argmax(axis=1)
    logits[np.arange(len(labels)), labels] -= 256
    return choices.tolist(), int(np.sum(choices == labels)), int((logits**2).sum())


def test_data(root, ds):
    import struct

    import numpy as np

    images = (root / ds / "t10k-images-idx3-ubyte").read_bytes()
    labels = (root / ds / "t10k-labels-idx1-ubyte").read_bytes()
    check(
        struct.unpack(">4I", images[:16]) == (2051, 10000, 28, 28)
        and struct.unpack(">2I", labels[:8]) == (2049, 10000),
        "IDX header",
    )
    result = (
        np.frombuffer(images, dtype="u1", offset=16).reshape(10000, 784),
        np.frombuffer(labels, dtype="u1", offset=8),
    )
    check(len(result[1]) == 10000 and int(result[1].max()) < 10, "labels")
    return result


def verify_score(job, result, path, data, identity):
    _, arm, seed = job
    levels, model, digest = bank(path, arm)
    check((result["arm"], result["seed"]) == (arm, seed), "scoring identity")
    check((model, digest) == (identity["model"], identity["bank"]), "wrong checkpoint")
    predicted, correct, loss = scores(data, levels)
    check(
        len(predicted) == 10000
        and all(type(v) is int for v in result["predictions"])
        and predicted == result["predictions"],
        "prediction mismatch",
    )
    check(
        result["eval"]
        == {
            "model": model,
            "bank": digest,
            "correct": correct,
            "loss_sum": loss,
            "count": 10000,
        },
        "accuracy or loss",
    )
    return hashlib.sha256(bytes(predicted)).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["train", "score"])
    for field in ("executable", "datasets", "output"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = cli.parse_args()
    stage = args.stage
    exe, root, out = [
        v.resolve() for v in (args.executable, args.datasets, args.output)
    ]
    prior = references()
    training = identities(root, False)
    check(not git("status", "--porcelain"), "dirty checkout")
    metadata = {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "runner": sha(Path(__file__)),
        "protocol": sha(STUDY / "protocol.md"),
        "executable": sha(exe),
        "rates": RATES,
        "workers": args.workers,
        "host": platform.platform(),
        "data": training,
        "validation": sha(PREVIOUS),
        "rustc": subprocess.check_output(
            ["rustc", "-Vv"], text=True, timeout=12
        ).strip(),
    }
    if stage == "train":
        out.mkdir()
        save(out / "environment.json", metadata)
        data = {}
    else:
        check(read(out / "environment.json") == metadata, "stale setup")
        check(snapshot(out, prior) == read(out / "locked.json"), "locked model changed")
        check(
            not list(out.glob("*.failed.json")) and not list(out.glob("*.score*.json")),
            "prior attempt exists",
        )
        # Only open the test split after all 120 final banks have passed validation.
        inputs = identities(root, True)
        import blake3
        import numpy as np

        save(
            out / "assessment.json",
            {
                "manifest": sha(out / "locked.json"),
                "data": inputs,
                "numpy": np.__version__,
                "blake3": blake3.__version__,
            },
        )
        data = {ds: test_data(root, ds) for ds in SETS}

    def run(job):
        ds, arm, seed = job
        folder = out / key(job)
        name = key(job) + "." + stage
        cmd = list(
            map(str, (exe, "--locked-levels", root / ds, folder, arm, seed, stage))
        )
        rec = {"command": cmd, "start": time.time(), "load": os.getloadavg()}
        save(out / (name + "-start.json"), rec)
        try:
            raw = subprocess.run(
                cmd, check=True, capture_output=True, text=True, timeout=600
            )
            check(not raw.stderr, "unexpected diagnostics")
            rec.update(
                end=time.time(), end_load=os.getloadavg(), result=json.loads(raw.stdout)
            )
            if stage == "train":
                verify_train(job, rec["result"], folder, prior)
            else:
                original = read(out / (key(job) + ".train.json"))["result"]
                rec["predictions_sha256"] = verify_score(
                    job, rec["result"], folder, data[ds], original
                )
            save(out / (name + ".json"), rec)
        except Exception as exc:
            rec.update(
                error=str(exc),
                failed=time.time(),
                diagnostic=str(getattr(exc, "stderr", None)),
            )
            save(out / (name + ".failed.json"), rec)
            raise
        print("verified", name, flush=True)

    plan = list(order())
    check(len(plan) == len(set(plan)) == 120, "job grid")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, plan))
    check(
        sha(exe) == metadata["executable"]
        and sha(Path(__file__)) == metadata["runner"]
        and git("rev-parse", "HEAD") == metadata["commit"]
        and not git("status", "--porcelain"),
        "source changed",
    )
    check(identities(root, False) == training, "training inputs changed")
    frozen = snapshot(out, prior)
    if stage == "train":
        save(out / "locked.json", frozen)
        print("Frozen training", sha(out / "locked.json"))
    else:
        check(
            identities(root, True) == inputs and read(out / "locked.json") == frozen,
            "assessment drift",
        )
        records = {key(job): sha(out / (key(job) + ".score.json")) for job in plan}
        save(
            out / "completed.json",
            {"files": records, "assessment": sha(out / "assessment.json")},
        )
        print(
            "Checked every model, test prediction and loss", sha(out / "completed.json")
        )


if __name__ == "__main__":
    main()
