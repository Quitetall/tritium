import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.physical_memory import inventory, process
from scripts.quality_pairs import mmlu, tasks
from scripts.salt_expert_budget import allocate, decode


class Studies(unittest.TestCase):
    def test_shared_storage(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x"
            path.write_bytes(b"abc")
            (path.parent / "y").hardlink_to(path)
            (path.parent / "z").symlink_to(path)
            report = inventory([("model", path.parent)])
            self.assertEqual(report["distinct_inode_bytes"], 3)
            self.assertEqual(report["groups"]["model"]["logical_bytes"], 9)
            path.unlink()
            with self.assertRaises(ValueError):
                inventory([("broken", path.parent)])

    @unittest.skipUnless(Path("/proc/self/smaps_rollup").exists(), "Linux procfs")
    def test_host(self):
        snapshot = process(os.getpid(), False)
        self.assertGreater(snapshot["host_bytes"]["Pss"], 0)
        self.assertIsNone(snapshot["device_bytes"])

    def test_layer_cost(self):
        scores = {1: [8, 7], 3: [9, 1]}
        self.assertEqual(allocate(scores, 17, 10)["payload_bytes"], 0)
        self.assertEqual(allocate(scores, 28, 10)["experts_by_layer"][1], [0, 1])
        self.assertEqual(allocate(scores, 36, 10)["estimated_sse_gain"], 17)
        with self.assertRaises(ValueError):
            allocate({2: [float("nan")]}, 20, 5)

    def test_d2(self):
        codes = np.full((2, 1, 32), 36, dtype=np.uint8)
        scales = np.ones((2, 1, 1))
        self.assertEqual(decode(codes, scales)[0, :4].tolist(), [-2, 0, 2, -2])
        codes[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            decode(codes, scales)

    def test_samples(self):
        row = {"id": "1", "correct": True, "output_text": "foo"}
        bad = row | {"correct": False, "output_text": "bar"}
        self.assertEqual(tasks([row], [bad], 1)["losses"], 1)
        for other in ([], [bad, bad], [bad | {"id": "2"}]):
            with self.assertRaises(ValueError):
                tasks([row], other, 1)

    def test_mmlu(self):
        subjects = list(map(str, range(57)))
        data = {
            "id": [f"mmlu/{s}/0" for s in subjects],
            "subject": subjects,
            "gold": [1] * 57,
            "pred": {"bf16-ref": [1] * 57, "trial": [0] * 57},
        }
        shard = {
            "revision": "a",
            "code_sha256": "b",
            "fit_sha256": "c",
            "shots": 0,
            "deterministic": True,
            "ternary_layers": {},
            "per_item": data,
            "items": 57,
        }
        self.assertEqual(mmlu([shard], 57)["streams"]["trial"]["losses"], 57)
        for second in [shard, shard | {"shots": 1}]:
            with self.assertRaises(ValueError):
                mmlu([shard, second], 114)
