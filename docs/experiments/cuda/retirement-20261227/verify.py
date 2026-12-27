"""Verify the recorded Ada coverage and optional raw evidence without GPU access."""

import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("plain", "memcheck", "synccheck")
TARGETS = (75, 80, 89)
# Counts refer to this experiment's pinned test inventory. New production
# tests do not retroactively change the scope of a historical result.
COMPONENTS = {
    "decoder_payload_plan": 4,
    "dflash2_kernels": 4,
    "encoded_head": 3,
    "memory_telemetry": 3,
    "metadata_plans": 3,
    "portable_training": 3,
    "pv_packed": 5,
    "qtea": 8,
    "qwen35_basis": 4,
    "qwen35_deltanet_cuda": 1,
    "qwen4_moe": 8,
    "qwen4_resident": 36,
    "salt_v2_g64": 1,
    "salt_v2_imma_emulation": 6,
    "salt_v2_ragged_upload": 1,
    "salt_v2_stream": 8,
    "salt_v2_warp": 3,
    "semantic_additive": 3,
    "semantic_basis": 1,
    "semantic_dense": 3,
    "semantic_packed": 3,
    "streamed_tensors": 6,
    "target_policy": 3,
    "tritium_cuda": 210,
    "delta_mixer_cuda": 2,
    "qtea_model": 5,
    "qwen35_text_runner": 1,
    "training_adapter": 8,
}
HOST = {
    "decoder_payload_plan",
    "encoded_head",
    "metadata_plans",
    "salt_v2_imma_emulation",
    "target_policy",
}
DIFFERENTIAL = {
    "qwen4": 73,
    "q8check": 1,
    "qwen35_decode": 22,
    "dflash": 49,
    "eat": 13,
    "residual-general": 13,
    "residual-decode": 13,
    "gemv": 15,
    "general": 110,
    "semantic": 89,
    "attention": 145,
    "tiled": 145,
    "qkv": 16,
    "coop": 32,
    "head": 2,
    "delta": 12,
    "external": 85,
}
MODEL = {
    "acceptance": 24,
    "device_eval_parity": 1,
    "device_tape_real_model": 1,
    "packed_device_tape_real_model": 1,
    "tape_gpu_parity": 1,
}
REPORT_SHA256 = "a936d58cd8124e63e0c402c1dd938d83bdf9f5fec0a0a8428cabc73e0e6e30cc"
TABLES = {
    "attempts.csv": "f533c2f17b92617014ebb3802d54dd28ba6226979f684b7c2cc9f1837d8b8780",
    "coverage.csv": "5b1e95d94ad2e9d4b3186509155e9e61318d8701f90897b7f2e8fe21a7859b9a",
    "boundary.csv": "16a2fe6fa09a21910d57b96dc5b8e16e7c93802c30dd6444799ced8740f85cca",
    "controls.csv": "7903eec9cc58b7334e73ff8e86266b4732d35c27003c54fb3f72e2e7a70ee202",
    "rerun.csv": "ea6767b4e1af2a8e1126facdc0d9e244b0be391da07d27446266f0e1652eb58a",
    "comparison.csv": "57a5e71f00ae57162d45b7f569b5b21ce0d73fa6d7d1be4231d370253fdf6d3b",
    "models.csv": "3a4332ad5d50b3ec99bf8c6748ea0de27ab0909ff0e924354639fe3e19a0a190",
    "inputs.csv": "86c66767de7529dfa519bd2231e204ec3872a4a914b23e572dd46742ac3d813d",
    "replacements.csv": "7bfe23d129560b14ddcbe0134e403f699eea2f75e28d8c418c7e89fb1e4f95a4",
}
HARDWARE = "cuda:0:GPU-1790118a-a6d7-4eaf-fcac-dcacac5f4351"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checksums(records):
    # Bind whole receipts, including binary, arguments, stdout and sampler
    # hashes, without distributing host-specific logs in the repository.
    ids = sorted(records)
    require(len(ids) == len(set(ids)) > 0, "duplicate or empty receipt set")
    return hashlib.sha256("".join(k + "\n" for k in ids).encode()).hexdigest()


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def expected():
    for sm in TARGETS:
        for suite, n in COMPONENTS.items():
            yield (sm, "component", suite), (n, 0, 0) if suite in HOST else (n,) * 3
        for suite, n in DIFFERENTIAL.items():
            # The four additional cuTile probes are Ada-specific.
            yield (
                (sm, "differential", suite),
                (n + 4 * (sm == 89 and suite == "qwen4"),) * 3,
            )
        for suite, n in MODEL.items():
            # Native also covers two CPU-only controls, CPU vs CUDA and
            # the forced general graph.
            yield (
                (sm, "model", suite),
                (n + 4 * (sm == 89 and suite == "acceptance"), 0, 0),
            )
        yield (sm, "runtime", "cuda-runtime"), (12, 0, 0)


def validate(rows):
    want = dict(expected())
    totals = collections.defaultdict(collections.Counter)
    receipts = set()
    shared = 0
    for row in rows:
        key = int(row["ptx"]), row["kind"], row["suite"]
        require(key in want, f"unknown or repeated group {key}")
        actual = tuple(int(row[m]) for m in MODES)
        require(actual == want.pop(key), f"missing checks for {key}")
        totals[key[1]].update(dict(zip(MODES, actual, strict=True)))
        n = int(row["shared_checks"])
        require(0 <= n <= sum(actual) and (not n or key[1] == "component"), key)
        shared += n
        require(int(row["samples"]) > 0 and int(row["peak_mib"]) >= 0, key)
        require(0 < int(row["groups"]) <= sum(actual), key)
        require(row["device"] == "sm_89", key)
        digest = row["receipts_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", digest) and digest not in receipts, key)
        receipts.add(digest)
    require(not want, f"missing groups {sorted(want)}")
    return totals, shared


def raw_rows(data, root):
    groups = collections.defaultdict(list)

    def add(r, kind, suite):
        groups[r["sm"], kind, suite].append(r)

    for lane in ("pre", "extra"):
        require(not data[lane]["missing"], f"open {lane} tests")
        for r in data[lane]["records"]:
            add(r, "component", r["program"])
    for r in data["differentials"]:
        add(r, "differential", r["case"])
    for r in data["models"]:
        add(r, "model", r["program"])
    for r in data["traces"]:
        require(r["device"] == HARDWARE and r["resolved"] == 422, "device or ABI")
        add(r, "runtime", "cuda-runtime")
    for (sm, kind, suite), members in sorted(groups.items()):
        counts = collections.Counter()
        samples = peak = shared = 0
        hashes = []
        for r in members:
            name = r["name"]
            require(re.fullmatch("[a-zA-Z0-9_-]+", name), "invalid run directory")
            q = root / name
            check = q / "verified.json"
            digest = sha(check)
            require(digest == r.get("proof", r.get("report_sha256")), name)
            hashes.append(digest)
            proof = json.loads(check.read_bytes())
            require(proof["sm"] == sm and proof["name"] == name, name)
            for k, filename in [
                ("invocation", "invocation.json"),
                ("output", "output.log"),
                ("telemetry", "telemetry.jsonl"),
            ]:
                require(sha(q / filename) == proof[k], f"changed {name}/{filename}")
            require((q / "exit").read_text().strip() == "0", name)
            require(not (q / "held").exists() and not (q / "excluded").exists(), name)
            tool = proof["tool"] or "plain"
            if kind in ("model", "runtime"):
                require(tool == ("model" if kind == "model" else "strace"), name)
                tool = "plain"
            require(tool in MODES, name)
            text = (q / "output.log").read_text()
            if tool != "plain":
                require(
                    re.findall(r"ERROR SUMMARY: (\d+) errors?", text) == ["0"], name
                )
            require(
                "skipping" not in text.lower() and "skip:" not in text.lower(), name
            )
            count = proof["passed"]
            if kind == "differential":
                require(proof["case"] == suite, name)
                lines = [
                    s
                    for s in text.splitlines()
                    if s.endswith((" PASS", " words exact")) or " CUDA max_abs " in s
                ]
                require(len(lines) == count, name)
            else:
                passed = re.findall(
                    r"^test (\S+)(?: - should panic)? \.\.\. ok$", text, re.MULTILINE
                )
                require(
                    sorted(passed) == sorted(proof["cases"]) and len(passed) == count,
                    name,
                )
                require(
                    f"test result: ok. {count} passed; 0 failed; 0 ignored;" in text,
                    name,
                )
            counts[tool] += count
            activity = list(
                map(json.loads, (q / "telemetry.jsonl").read_text().splitlines())
            )
            first = next(i for i, s in enumerate(activity) if s["group"] is not None)
            n = 5 if proof["game_free"] else 3
            require(first >= n, name)
            live = activity[first:]
            samples += len(live)
            latest = activity[first - n :]
            require(
                all(not s["other"] and not s["enc"] and not s["dec"] for s in latest),
                name,
            )
            require(all(s["util"] < 20 and s["power"] < 137 for s in latest[:n]), name)
            concurrent = any(s.get("games") for s in latest)
            if kind != "component" or proof.get("game_free"):
                require(not concurrent, name)
            if concurrent:
                shared += count
            high = max(s["ours"] for s in live)
            require(high == proof["peak"], name)
            peak = max(peak, high)
        yield {
            "ptx": str(sm),
            "device": "sm_89",
            "kind": kind,
            "suite": suite,
            **{key: str(counts[key]) for key in MODES},
            "groups": str(len(members)),
            "shared_checks": str(shared),
            "samples": str(samples),
            "peak_mib": str(peak),
            "receipts_sha256": checksums(hashes),
        }


def check_details(folder):
    """Verify the published measurements and linkage to the attempt inventory."""
    source = {name: table(folder / name) for name in TABLES}
    for name, expected in TABLES.items():
        require(sha(folder / name) == expected, f"changed {name}")
    attempts = source["attempts.csv"]
    proofs = {}
    decisions = collections.Counter()
    for row in attempts:
        run = row["run"]
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", run) and run not in proofs, run)
        proofs[run] = row
        decisions[row["decision"]] += 1
        if row["decision"] in {"accepted", "rerun", "control"}:
            require(row["exit"] == "0" and int(row["samples"]) > 0, run)
            for key in (
                "invocation_sha256",
                "output_sha256",
                "telemetry_sha256",
                "verified_sha256",
            ):
                require(re.fullmatch("[a-f0-9]{64}", row[key]), (run, key))
        else:
            require(
                row["decision"] in {"interference", "held", "failed", "unverified"}, run
            )
            require(not row["verified_sha256"], run)
    require(
        decisions["accepted"] == 832
        and decisions["rerun"] == 9
        and decisions["control"] == 11,
        decisions,
    )
    require(sum(int(r["groups"]) for r in source["coverage.csv"]) == 832, "group count")
    for side, decision in (("controls.csv", "control"), ("rerun.csv", "rerun")):
        key = "receipt_sha256" if decision == "control" else "report_sha256"
        found = [r[key] for r in source[side]]
        required = [r["verified_sha256"] for r in attempts if r["decision"] == decision]
        require(
            len(set(found)) == len(found) and sorted(found) == sorted(required), side
        )
    repeated = source["rerun.csv"]
    require(
        {(int(r["target"]), r["tool"]) for r in repeated}
        == {(t, m) for t in TARGETS for m in MODES},
        "rerun scopes",
    )
    require(
        all(
            r["revision"] == "f06498b9944d1d72d4ca580c970d3d69729366ca"
            and r["tests"] == "8"
            for r in repeated
        ),
        "rerun revision",
    )
    compare = source["comparison.csv"]
    expected = {
        (s, k, m): n + 4 * (s == 89 and k == "qwen4")
        for s in TARGETS
        for k, n in DIFFERENTIAL.items()
        for m in MODES
    }
    for row in compare:
        key = int(row["sm"]), row["case"], row["tool"]
        require(expected.pop(key, None) == int(row["passed"]), key)
    require(not expected, "missing comparisons")
    models = source["models.csv"]
    require(
        len({(r["sm"], r["case"], r["mode"]) for r in models}) == len(models) == 88,
        "model cases",
    )
    for name in ("models.csv", "comparison.csv"):
        for row in source[name]:
            matches = [
                r
                for r in attempts
                if r["invocation_sha256"] == row["command"]
                and r["decision"] == "accepted"
            ]
            require(
                len(matches) == 1
                and matches[0]["output_sha256"] == row["output"]
                and matches[0]["telemetry_sha256"] == row["activity"],
                name,
            )
    greedy = [r for r in models if r["case"] == "cuda_greedy_matches_transformers"]
    require(
        len(greedy) == 4 and all(96 <= int(r["prefix"]) <= 256 for r in greedy),
        "greedy",
    )
    require(
        [(r["sm"], r["pilot"]) for r in greedy if r["mode"] == "fallback"]
        == [("89", "False")],
        "fallback",
    )
    ppl = [r for r in models if r["case"] == "cuda_perplexity_within_1pct"]
    require(
        len(ppl) == 3
        and all(
            abs(float(r["perplexity"]) / float(r["reference"]) - 1) < 0.01 for r in ppl
        ),
        "perplexity",
    )
    controls = {r["name"]: r for r in source["controls.csv"]}
    require(len(controls) == 11, "control names")
    mtp, serial = controls["qwen4-mtp"], controls["qwen4-serial"]
    require(
        mtp["requests"] == serial["requests"] == "68"
        and mtp["token_control"] == serial["token_control"]
        and mtp["token_ids"] == serial["token_ids"] == "identical",
        "Qwen4 tokens",
    )
    require(
        int(mtp["proposed"]) > 0 and 0 <= int(mtp["accepted"]) <= int(mtp["proposed"]),
        "MTP proposals",
    )
    require(
        controls["dflash-w4"]["token_ids"] == "identical"
        and controls["dflash-w4"]["tokens"] == "256",
        "DFlash",
    )
    require(
        controls["bitnet-long"]["decisions"] == "5626"
        and controls["bitnet-audit"]["decisions"] == "1785",
        "BitNet decisions",
    )
    for action in ("cold", "fresh", "hit", "default", "grouped", "broken"):
        row = controls["bitnet-" + action]
        require(
            row["tokens"] == "1792"
            and row["teacher"]
            == "5d30a2ddb3e811e8e8c2687171201fc754ba11b2131b054b15e0df41738e7722",
            action,
        )
    want = collections.Counter(
        (s, m, k, n)
        for s in TARGETS
        for m in MODES
        for k, n in (
            [("smoke", 0), ("imma", 0), ("qsa", 1024), ("qsa", 16384)]
            + [("qsa", 4096)] * 8
        )
    )
    observed = collections.Counter()
    for row in source["boundary.csv"]:
        run = proofs[row["run"]]
        require(
            run["decision"] == "accepted"
            and run["output_sha256"] == row["output_sha256"],
            row["run"],
        )
        kind, value = row["series"], row["value"]
        context = 0
        if kind == "qsa":
            context = int(value.split()[2].strip(":"))
            parts = re.findall(r"greedy (\d+)/(\d+)", value)
            require(len(parts) == 2 and sum(int(b) for _, b in parts) == context, value)
            for (a, b), pct in zip(parts, (99, 97), strict=True):
                require(int(b) * pct <= 100 * int(a) <= 100 * int(b), value)
        if kind == "smoke":
            a, b, steps = re.fullmatch(
                r"([0-9.]+) to ([0-9.]+) over (\d+) steps", value
            ).groups()
            require(steps == "300" and 0 < float(b) < 0.3 * float(a), value)
        observed[(int(row["sm"]), row["tool"], kind, context)] += 1
    require(observed == want, "context, smoke or specialization coverage")
    verify_mapping(source)
    print("Attempt decisions", dict(decisions))


def verify_mapping(source):
    """Bind each module to its own corrected image and comparison roles."""
    folder = HERE.parent
    legacy = folder / "ada-replacements-20261224/launches.csv"
    corrected = folder / "barrier-duplication-20261225/bundles.csv"
    require(
        sha(legacy)
        == "3cb89a6dccaa86bdeadf38b25dc5cc3e4c4ff37c8b7f2999cea113e6093cf79d",
        legacy,
    )
    require(
        sha(corrected)
        == "309f5044f711f01a1a35fec6fcd59bd5ad18a3912d591c480496d6ed368fddca",
        corrected,
    )
    original = table(legacy)
    exports = collections.defaultdict(list)
    for r in original:
        exports[r["source"], r["module"]].append(r["entry"])
    require(len(original) == 334 and len(exports) == 15, "historical declarations")
    exports["", "eat"] = []
    exports["", "decode"] = []
    pins = table(corrected)
    scopes = {(str(sm), file, module) for file, module in exports for sm in TARGETS}
    images = {(r["target"], r["module"]): r for r in pins}
    require(len(images) == len(pins) == len(scopes) == 51, "expected all image pins")
    observed = {(r["ptx"], r["kind"], r["suite"]) for r in source["coverage.csv"]}
    real = {r["name"] for r in source["controls.csv"]}
    linked = set()
    compared = set()
    models = set()
    for row in source["replacements.csv"]:
        sm, file, module = row["ptx"], row["source"], row["module"]
        key = sm, file, module
        require(key in scopes, key)
        scopes.remove(key)
        image = images["sm_" + sm, module]
        require(
            image["ptx_blake3"] == row["pin"]
            and image["entries"] == row["module_entries"],
            key,
        )
        names = exports[file, module]
        require(
            len(names) == int(row["declared"])
            and len(set(names)) == int(row["distinct"]),
            key,
        )
        fields = (
            "component_suites",
            "comparisons",
            "model_tests",
            "controls",
            "representative_cases",
        )
        if module == "qualification":
            require(
                row["dispatch"] == "static only"
                and names == ["tritium_qualification_poison_context"]
                and not any(row[c] for c in fields),
                key,
            )
            continue
        require(row["component_suites"] and row["representative_cases"], key)
        for field in fields:
            words = row[field].split()
            require(len(set(words)) == len(words), (key, field))
        for col, kind in (
            ("component_suites", "component"),
            ("comparisons", "differential"),
            ("model_tests", "model"),
        ):
            require(all((sm, kind, n) in observed for n in row[col].split()), key)
        # Compare by production candidate module. Historical decode.cu maps
        # to general. Packed and fused decode kernels ship in pilot.ptx.
        require(set(row["comparisons"].split()) == ROLE.get(module, set()), key)
        compared.update((sm, n) for n in row["comparisons"].split())
        models.update((sm, n) for n in row["model_tests"].split())
        require(
            set(row["controls"].split()) <= real
            and (sm == "89" or not row["controls"]),
            key,
        )
        linked.update(row["controls"].split())
        (runtime,) = [
            r
            for r in source["coverage.csv"]
            if r["kind"] == "runtime" and r["ptx"] == sm
        ]
        require(checksums([row["dispatch"]]) == runtime["receipts_sha256"], key)
    require(not scopes, "missing module or target")
    require(linked == real and len(linked) == 11, "unlinked controls")
    require(
        compared == {(sm, n) for sm, kind, n in observed if kind == "differential"},
        "unlinked comparison",
    )
    require(
        models == {(sm, n) for sm, kind, n in observed if kind == "model"},
        "unlinked model",
    )
    for sm in TARGETS:
        rows = [r for r in source["replacements.csv"] if int(r["ptx"]) == sm]
        require(
            sum(
                int(r["module_entries"]) for r in rows if r["module"] != "qualification"
            )
            == 422,
            sm,
        )
        require(
            sum(len(r["representative_cases"].split()) for r in rows) == 87,
            (sm, "case links"),
        )


ROLE = {
    "decode": {"attention", "tiled", "qkv", "coop", "head", "residual-decode"},
    "general": {"general", "residual-general"},
    "semantic": {"semantic"},
    "tq": {"gemv"},
    "dflash": {"dflash"},
    "deltanet": {"delta"},
    "qwen35_decode": {"qwen35_decode"},
    "qwen4": {"qwen4", "q8check"},
    "salt": {"qwen4"},
    "train": {"external"},
    "eat": {"eat"},
}


def verify_raw_cases(rows, data, root):
    """Link each named example to its test program, evidence and image."""
    by_test = {}
    for family in ("pre", "extra"):
        for group in data[family]["records"]:
            proof = json.loads((root / group["name"] / "verified.json").read_bytes())
            tool = proof["tool"] or "plain"
            require(
                proof["sm"] == group["sm"]
                and proof["cases"] == group["tests"]
                and tool == group["tool"],
                group["name"],
            )
            for name in proof["cases"]:
                key = group["sm"], name, tool
                require(key not in by_test, ("ambiguous test", key))
                by_test[key] = group
    for row in rows:
        sm, module = int(row["ptx"]), row["module"]
        for test in row["representative_cases"].split():
            host = test == "both_k_permutations_cover_every_column_once"
            for mode in ("plain",) if host else MODES:
                key = sm, test, mode
                require(key in by_test, key)
                record = by_test[key]
                require(record["program"] in row["component_suites"].split(), key)
                if host:
                    require(
                        module == "salt_mma"
                        and record["program"] == "salt_v2_imma_emulation"
                        and not record["modules"],
                        key,
                    )
                else:
                    require(module in record["modules"], key)


def verify_raw_map(rows, data, root):
    verify_raw_cases(rows, data, root)
    model_list = root / "qwen-real.json"
    require(sha(model_list) == data["baseline"]["report"], model_list)
    raw = json.loads(model_list.read_bytes())
    large = {r["name"]: r for r in raw["runs"]}
    require(len(large) == len(raw["runs"]) == 11, "model control count")
    for item in rows:
        sm, module = int(item["ptx"]), item["module"]
        for model in item["model_tests"].split():
            key = "pre" if model == "acceptance" else "extra"
            binary = json.loads((root / f"{key}{sm}-embedded.json").read_bytes())[model]
            wanted = {
                r["sha"]
                for r in data["models"]
                if r["sm"] == sm and r["program"] == model
            }
            require(
                wanted == {binary["sha256"]} and module in binary["embedded"],
                (sm, module, model),
            )
        for name in item["controls"].split():
            require(
                sm == 89 and large[name]["images"][module] == raw["images"][module],
                (module, name),
            )
    for trace in data["traces"]:
        proof = root / trace["name"] / "verified.json"
        require(sha(proof) == trace["proof"], proof)
        image = json.loads(proof.read_bytes())["bundle"]
        sm = trace["sm"]
        expected = {
            (r["module"], r["pin"], int(r["module_entries"]))
            for r in rows
            if r["ptx"] == str(sm) and r["module"] != "qualification"
        }
        require(
            image["target"] == f"sm_{sm}"
            and image["device"] == HARDWARE
            and image["capability"] == [8, 9]
            and image["driver"] == 13050,
            proof,
        )
        require(
            set(map(tuple, image["modules"])) == expected
            and len(image["modules"]) == len(expected) == 16,
            proof,
        )


def verify_attempts(root, rows):
    """Bind excluded launches, separate stdout and diagnostic logs, and test reruns."""
    for row in rows:
        folder = root / row["run"]
        real = folder.name.startswith("real-")
        for field, name in (
            ("invocation_sha256", "invocation.json"),
            ("telemetry_sha256", "telemetry.jsonl"),
            ("verified_sha256", "verified.json"),
            ("output_sha256", "stdout" if real else "output.log"),
            ("diagnostic_sha256", "diag.log"),
        ):
            path = folder / name
            require((sha(path) if path.is_file() else "") == row[field], path)
        rc = folder / "exit"
        require((rc.read_text().strip() if rc.is_file() else "") == row["exit"], folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, help="optional project artifacts keep directory"
    )
    args = parser.parse_args()
    rows = table(HERE / "coverage.csv")
    totals, shared = validate(rows)
    check_details(HERE)
    if args.raw:
        audit = args.raw / "oxide-a-1226" / "independent-final.json"
        require(sha(audit) == REPORT_SHA256, "audit digest changed")
        data = json.loads(audit.read_bytes())
        campaign = args.raw / "oxide-a-1226" / "campaign10"
        require(list(raw_rows(data, campaign)) == rows, "raw evidence differs")
        verify_attempts(campaign, table(HERE / "attempts.csv"))
        verify_raw_map(table(HERE / "replacements.csv"), data, campaign)
        print("Raw receipt hashes, outputs, samples and counts agree.")
    print(f"{len(rows)} coverage records, {shared} shared component checks")
    for kind in sorted(totals):
        row = totals[kind]
        print(kind, *(f"{m}={row[m]}" for m in MODES))


if __name__ == "__main__":
    main()
