"""Offline fixture, guard, and resume checks for the P2 parity harness."""
import ctypes
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


SOURCE = Path(__file__).resolve().parents[2] / "benches/oxide-parity/eat/finite_replay.py"
if np is not None:
    SPEC = importlib.util.spec_from_file_location("finite_replay", SOURCE)
    probe = importlib.util.module_from_spec(SPEC)
    with patch.object(sys, "path", sys.path.copy()):
        SPEC.loader.exec_module(probe)


class Copy:
    def __init__(self, data):
        self.data = data

    def call(self, name, ptr, _device, size):
        if name != "cuMemcpyDtoH_v2" or size.value != self.data.nbytes:
            raise AssertionError("bad download")
        ctypes.memmove(ptr, self.data.ctypes.data, size.value)


@unittest.skipIf(np is None, "requires numpy")
class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.image = self.base / "finite.ptx"
        source = ".version 7.8\n.target sm_89\n.address_size 64\n"
        for name, (_, _, args) in probe.SHAPES.items():
            params = ", ".join(f".param .u64 .ptr .align 1 {field}" for field in args)
            source += f".visible .entry {name}({params}) {{}}\n"
        self.image.write_text(source)
        self.info = dict(seed=1, steps=4, checkpoints=[0, 1, 2, 4],
                         verified_words=4 * probe.WORDS, state_bytes=4 * probe.WORDS)
        (self.base / "replay.json").write_text(json.dumps(self.info))
        (self.base / "pixels.bin").write_bytes(bytes(784 * 4))
        (self.base / "labels.bin").write_bytes(bytes(range(4)))
        for step in self.info["checkpoints"]:
            (self.base / f"bank-{step}.bin").write_bytes(bytes(4 * probe.WORDS))
            if step:
                (self.base / f"raw-{step}.bin").write_bytes(bytes(138 * 4))

    def test_deformed_geometry_and_absent_snapshot_refused_before_driver_load(self):
        report, labels, pixels = probe.validate(self.image, self.base)
        self.assertEqual(report, self.info)
        self.assertEqual(labels.tolist(), list(range(4)))
        self.assertEqual(pixels.size, 4 * 784)
        with patch.object(probe, "Driver") as driver:
            for start, limit in [(3, 4), (4, 4), (1, 5), (0, 3), (-1, 2), (4, 2)]:
                with self.subTest(start=start, limit=limit), self.assertRaises(ValueError):
                    probe.run(self.image, self.base, start, limit)
            driver.assert_not_called()
        for key, value in [("checkpoints", [0, 4]), ("state_bytes", 1), ("steps", 0),
                           ("seed", 6), ("verified_words", 0)]:
            (self.base / "replay.json").write_text(json.dumps({**self.info, key: value}))
            with self.subTest(field=key), self.assertRaises(ValueError):
                probe.validate(self.image, self.base)

    def test_truncation_reserved_value_bad_label_and_wrong_image(self):
        for name, payload in [("bank-1.bin", b""),
                              ("bank-2.bin", bytes(4 * probe.WORDS - 2) + b"\x00\x80"),
                              ("raw-4.bin", bytes(138 * 4 + 1)),
                              ("labels.bin", bytes([0, 11, 0, 0])),
                              ("finite.ptx", self.image.read_bytes().replace(b"sm_89", b"sm_80"))]:
            path = self.base / name
            original = path.read_bytes()
            path.write_bytes(payload)
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.validate(self.image, self.base)
            path.write_bytes(original)

    def test_wrong_words_and_guard_writes_detected(self):
        expected = np.array([0, 1, 0xffffffff], np.uint32)
        actual = np.concatenate((expected, probe.GUARDS))
        probe.verify(Copy(actual), None, "input", expected)
        for i in range(len(actual)):
            changed = actual.copy()
            changed[i] ^= 1
            with self.subTest(i=i), self.assertRaises(ValueError):
                probe.verify(Copy(changed), None, "input", expected)
