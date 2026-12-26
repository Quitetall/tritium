"""Offline checks for the developer-only Qwen4 serving comparison."""

import copy
import hashlib
import importlib.util
import json
import math
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / "benches/oxide-parity/qwen4"


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


paired = module("paired")
abi = module("check_abi")


class TestOxide(unittest.TestCase):
    def test_frozen_inputs_survive_an_alias_but_not_a_stale_index(self):
        try:
            import blake3
        except ModuleNotFoundError:
            self.skipTest("full-model preflight needs the blake3 package")
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ck = root / "checkpoint"
            src = root / "source"
            alias = root / "original"
            ck.mkdir()
            try:
                alias.symlink_to(ck, target_is_directory=True)
            except OSError:
                self.skipTest("directory links unavailable")
            files = {f"source/{n}": src / n for n in paired.SOURCE_FILES}
            files.update({f"checkpoint/{n}": ck / n for n in paired.CHECKPOINT_FILES})
            for key, path in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(key.encode())

            def make(name, data):
                p = root / name
                p.write_bytes(data)
                return p

            def child(name):
                f = make(name, name.encode())
                return str(f), blake3.blake3(f.read_bytes()).hexdigest()

            draft, digest = child("draft")
            compact, small = child("compact")
            # Build an independent Rust-compatible file stamp, using all 48
            # files in canonical path order, including the tokenizer inputs.
            h = blake3.blake3(derive_key_context="tritium local model file stamp v1")
            for f in sorted(files.values()):
                s = f.stat()
                h.update(json.dumps(str(f), ensure_ascii=False).encode())
                h.update(
                    struct.pack(
                        "<QQQQQqq",
                        s.st_size,
                        s.st_mtime_ns,
                        0,
                        s.st_dev,
                        s.st_ino,
                        *divmod(s.st_ctime_ns, 10**9),
                    )
                )
            layers = []
            for n in paired.LAYERS:
                s = (ck / n).stat()
                layers.append(
                    {
                        "bytes": s.st_size,
                        "local": [
                            s.st_dev,
                            s.st_ino,
                            *divmod(s.st_ctime_ns, 10**9),
                            *divmod(s.st_mtime_ns, 10**9),
                        ],
                    }
                )
            index = {
                "abi": "test",
                "source": {"layers": layers},
                "records": [{"len": 1}],
            }
            normalized = copy.deepcopy(index)
            for row in normalized["source"]["layers"]:
                del row["local"]
            raw = json.dumps(index).encode()
            folder = root / blake3.blake3(raw).hexdigest()
            folder.mkdir()
            (folder / "index.json").write_bytes(raw)
            payload = folder / "experts.b3"
            payload.write_bytes(b"example")
            config = {
                "draft": draft,
                "draft_hash": digest,
                "compact": compact,
                "compact_hash": small,
                "version": 1,
                "device": "NVIDIA GeForce RTX 4090",
                "prepack": folder.name,
            }
            encoded = json.dumps(config).encode()
            profile = make(blake3.blake3(encoded).hexdigest(), encoded)
            info = {
                "location": {"path": str(alias), "source": str(src), "ple_int8": None},
                "local_id": "previous",
            }
            reference = {"info": info, "pre_read": None}
            ref = make("reference", json.dumps(reference).encode())
            args = SimpleNamespace(
                checkpoint=ck,
                prepack=folder,
                profile=profile,
                baseline=make("base", b"base"),
                oxide=make("new", b"new"),
                reference=ref,
                requests=make("requests", b"requests"),
            )
            with patch.multiple(
                paired,
                BASELINE=paired.sha(args.baseline),
                DRAFT=digest,
                COMPACT=small,
                MODEL=paired.canonical_hash(
                    {n: paired.sha(p) for n, p in files.items()}
                ),
                LAYOUT=paired.canonical_hash(normalized),
                PACK=paired.sha(payload),
                REQUESTS=paired.sha(args.requests),
                REFERENCE=paired.sha(ref),
            ):
                active, stamps, report = paired.freeze_inputs(args, reference)
                self.assertEqual(report["active_local_id"], h.hexdigest())
                self.assertEqual(report["oracle_local_id"], "previous")
                self.assertEqual(active["location"]["path"], str(ck))
                self.assertEqual(info["location"]["path"], str(alias))
                self.assertEqual(len(stamps), 57)
                for path, error in (
                    (args.baseline, "comparator"),
                    (payload, "payload"),
                    (profile, "profile pin"),
                    (folder / "index.json", "prepack pin"),
                    (Path(compact), "MTP child"),
                ):
                    with self.subTest(path=path.name):
                        initial = path.read_bytes()
                        path.write_bytes(b"modified")
                        with self.assertRaisesRegex(ValueError, error):
                            paired.freeze_inputs(args, reference)
                        path.write_bytes(initial)
                # Byte-identical replacement must still invalidate this local packing.
                layer = ck / paired.LAYERS[0]
                make("other", layer.read_bytes()).replace(layer)
                with self.assertRaisesRegex(ValueError, "stale expert pack"):
                    paired.freeze_inputs(args, reference)

    def test_alias_requires_the_new_pinned_stamp_and_complete_info(self):
        current = {"local_id": "new", "location": {"path": "/current"}, "layers": 40}
        ready = {
            "event": "ready",
            "device": {"Cuda": 0},
            "context": 2048,
            "pre_read": None,
            "info": current,
        }
        paired.verify_ready(ready, current)
        for changes in (
            {"event": "response"},
            {"context": 4096},
            {"device": {"Cuda": 1}},
            {"pre_read": {}},
            {"info": current | {"local_id": "old"}},
            {"info": current | {"layers": 39}},
            {"info": current | {"location": {"path": "/other"}}},
        ):
            with self.assertRaisesRegex(ValueError, "wrong target identity"):
                paired.verify_ready(ready | changes, current)

    def test_frozen_payload_scan_covers_sources_and_detects_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [*paired.CHECKPOINT_FILES, *paired.SOURCE_FILES]
            self.assertEqual(len(set(names)), 48)
            files = {name: root / name for name in names}
            for name, p in files.items():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(name.encode())
            original = paired.canonical_hash(
                {name: paired.sha(p) for name, p in files.items()}
            )
            paired.check_model(files, original)
            for key in (
                "layer-39.safetensors",
                "ple-t2.safetensors",
                "preserved.safetensors",
                "tokenizer-compat/tokenizer.json",
                "generation_config.json",
            ):
                p = files[key]
                before = {p: paired.stamp(p)}
                saved = p.read_bytes()
                substitute = root / "replacement"
                substitute.write_bytes(b"X" * len(saved))
                substitute.replace(p)
                with self.assertRaisesRegex(ValueError, "changed checkpoint"):
                    paired.check_model(files, original)
                with self.assertRaisesRegex(ValueError, "input changed"):
                    paired.verify_unchanged(before)
                p.write_bytes(saved)

    def test_layer_stamps_and_normalized_record_hash_are_both_mandatory(self):
        files = {n: (1, 20, 30, i, 40) for i, n in enumerate(paired.LAYERS)}
        images = [{"bytes": 1, "local": [30, i, 0, 40, 0, 20]} for i in range(40)]
        source = {"config": "c", "manifest": "m", "layers": images}
        index = {"abi": "v1", "source": source, "records": [{"offset": 7}]}
        canonical = index | {"source": source | {"layers": [{"bytes": 1}] * 40}}
        with patch.object(paired, "LAYOUT", paired.canonical_hash(canonical)):
            paired.check_pack(index, files)
            images[-1]["local"][0] = 20
            with self.assertRaisesRegex(ValueError, "stale expert"):
                paired.check_pack(index, files)
            files[paired.LAYERS[-1]] = (1, 20, 20, 39, 40)
            paired.check_pack(index, files)
            for invalid in (
                index | {"abi": "v2"},
                index | {"records": []},
                index | {"source": source | {"config": "x"}},
                index | {"source": source | {"layers": images[:-1]}},
            ):
                with self.assertRaises(ValueError):
                    paired.check_pack(invalid, files)

    def test_identical_but_wrong_token_sequences_are_rejected(self):
        tokens = ["1" * 64] * 68
        with patch.object(
            paired, "TOKENS", hashlib.sha256("".join(tokens).encode()).hexdigest()
        ):
            paired.verify_tokens(tokens)
            with self.assertRaisesRegex(ValueError, "warm token"):
                paired.verify_tokens(tokens[:-1])
            tokens[0] = "2" * 64
            with self.assertRaisesRegex(ValueError, "warm token"):
                paired.verify_tokens(tokens)
            tokens[34] = tokens[0]
            with self.assertRaisesRegex(ValueError, "reference token"):
                paired.verify_tokens(tokens)

    def test_bad_device_image(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mock.ptx"
            entry = ".visible .entry test(.param .u64 ptr, .param .u32 size)"
            path.write_text(entry)
            self.assertEqual(abi.entries(path), {"test": ("u64", "u32")})
            path.write_text(entry * 2)
            with self.assertRaises(ValueError):
                abi.entries(path)

    def test_qwen4_references_must_use_the_requested_target(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.ptx"
            template = ".target {}\n.address_size 64\n.visible .entry k(.param .u64 .ptr .align 1 x)"
            for sm in ("sm_75", "sm_80", "sm_89"):
                path.write_text(template.format(sm))
                self.assertEqual(abi.typed_entries(path, sm), {"k": ["ptr"]})
                with self.assertRaises(ValueError):
                    abi.typed_entries(path, "sm_89" if sm != "sm_89" else "sm_80")
            for extra in [
                "\n.target sm_80",
                "\n.visible .entry k()",
                "\n.entry unparsed",
            ]:
                path.write_text(template.format("sm_89") + extra)
                with self.assertRaises(ValueError):
                    abi.typed_entries(path, "sm_89")

    def test_projection_compatibility_keeps_the_ada_timing_gate(self):
        self.assertTrue(abi.include_tile("sm_89", check=False))
        self.assertTrue(abi.include_tile("sm_89", check=True))
        for sm in ("sm_75", "sm_80"):
            self.assertFalse(abi.include_tile(sm, check=True))
            with self.assertRaises(ValueError):
                abi.include_tile(sm, check=False)
        with self.assertRaises(ValueError):
            abi.include_tile("sm_90", check=True)

    def test_rounds_count_stop_not_visible_length(self):
        line = "Qwen4 rounds=[0, 1, 0, 0] proposed=1 accepted=1 tokens=" + "a" * 64
        rows = [{"result": {"completion_tokens": 2, "finish_reason": "stop"}}]
        self.assertEqual(paired.trace(line, rows)["accepted"], 1)
        rows[0]["result"]["finish_reason"] = "length"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            paired.trace(line, rows)
        with self.assertRaisesRegex(ValueError, "missing"):
            paired.trace("", rows)

    def test_serial_only_fails_closed(self):
        line = "Qwen4 rounds=[1, 0, 0, 0] proposed=0 accepted=0 tokens=" + "b" * 64
        rows = [{"result": {"completion_tokens": 2, "finish_reason": "length"}}]
        with self.assertRaisesRegex(ValueError, "serial-only"):
            paired.trace(line, rows)

    def test_output_drift_or_invalid_timing(self):
        ref = [
            {
                "event": "response",
                "id": f"{('chat', 'count', 'gsm8k')[i % 3]}/{i}",
                "first_visible_seconds": 0.1,
                "result": {
                    "text": "a",
                    "prompt_tokens": 2,
                    "completion_tokens": 4,
                    "finish_reason": "length",
                    "elapsed_seconds": 2,
                },
            }
            for i in range(34)
        ]
        self.assertEqual(paired.metrics(ref, ref)["mixed"], 2)
        for key, value in [
            ("text", "b"),
            ("completion_tokens", 5),
            ("elapsed_seconds", math.nan),
            ("finish_reason", "stop"),
        ]:
            batch = copy.deepcopy(ref)
            batch[-1]["result"][key] = value
            with self.assertRaises(ValueError):
                paired.metrics(batch, ref)

    def test_balanced_blocks_only(self):
        legs = [
            {"warm": dict.fromkeys(("mixed", "chat", "math", "count"), v)}
            for v in [100, 109, 111, 100] * 5
        ]
        with self.assertRaises(ValueError):
            paired.summarize(legs[:-1])
        result = paired.summarize(legs)["mixed"]
        self.assertAlmostEqual(result["change"], 0.1)
        self.assertEqual(result["ci95"], [10, 10])

    def test_contention_is_not_evicted_or_accepted(self):
        busy = {"free": 23000, "util": 0, "other": [["123", "server", "100"]]}
        with (
            patch.object(paired, "sample", return_value=busy),
            patch.object(paired.time, "sleep"),
            self.assertRaisesRegex(RuntimeError, "busy"),
        ):
            paired.admit()


if __name__ == "__main__":
    unittest.main()
