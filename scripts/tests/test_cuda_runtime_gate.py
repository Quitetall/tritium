"""Compiler-free runtime gate, including driver, harness, and link evidence."""

import json
from pathlib import Path
import tempfile
import unittest

from tools import cuda_runtime as gate


class RuntimeGate(unittest.TestCase):
    binary = Path("/run/tritium_cuda")
    start = 'execve("/run/tritium_cuda", ["tritium_cuda"], 0x1) = 0'
    driver = 'openat(AT_FDCWD</run>, "libcuda.so.1", O_RDONLY) = 3</lib/libcuda.so.620.85.02>'
    ok = "\n".join(
        [f"test {name} ... ok" for name in gate.CASES]
        + [f"test result: ok. {len(gate.CASES)} passed; 0 failed; 0 ignored; 0 measured"]
    )

    def test_checks_every_thread_and_uses_the_actual_file_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "syscalls.15").write_text(self.start + "\n", encoding="utf-8")
            (d / "syscalls.22").write_text(self.driver + "\n", encoding="utf-8")
            gate.trace_execution(gate.records(d), self.binary)
            (d / "syscalls.23").write_text(
                'openat2(9</tmp>, "link", {flags=O_RDONLY}, 24) = 8</usr/lib/libnvrtc.so.13>\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "compiler library"):
                gate.trace_execution(gate.records(d), self.binary)

    def test_driver_and_launch_required(self):
        for events in [
            [],
            [self.start],
            [self.start, self.driver, self.start],
            [self.driver],
            [self.driver, self.start.replace(" = 0", " = -1 ENOENT")],
            [self.driver, self.start.replace("/run/", "/other/")],
            [self.start, self.driver.replace("libcuda.so.620.85.02", "libcudart.so.13")],
            [self.start, self.driver.split(" = ")[0] + " = -1 ENOENT"],
        ]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                gate.trace_execution(events, self.binary)

    def test_compilers_and_source_inputs_are_rejected(self):
        for line in [
            'execve("nvcc", ["nvcc"], 0) = -1 ENOENT',
            'execveat(2</bin>, "NvCc.EXE", [], 0, 0) = 0',
            'execveat(7</opt/cuda/bin/nvcc>, "", [], 0, AT_EMPTY_PATH) = 0',
            'open("libnvrtc-builtins.so", O_RDONLY) = 3</usr/lib/dynamic.so>',
            'openat(8</>, "old.cuh", O_RDONLY) = 3</real/data>',
            'open("alias", O_RDONLY) = 3</real/KERNEL.CU>',
            'open("alias", O_RDONLY) = 3</real/kernel.cu (deleted)>',
            'open("compiler", O_RDONLY) = 3</real/nvcc>',
            'open("truncated"..., O_RDONLY) = 4</usr/lib/other>',
            'open("missing", O_RDONLY) = 3',
            'open("x", O_RDONLY <unfinished ...>',
            'unrecognized',
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                gate.trace_execution([self.start, self.driver, line], self.binary)

    def test_missing_library_probe_is_not_a_load(self):
        gate.trace_execution(
            [self.start, self.driver, 'open("libnvrtc.so", O_RDONLY) = -1 ENOENT'],
            self.binary,
        )

    def test_exact_cases_cannot_skip(self):
        gate.tests_passed(self.ok)
        line = self.ok.splitlines()[0]
        for report in [
            "", self.ok + "\nskipping: no device",
            self.ok.replace("0 ignored", "1 ignored"),
            self.ok.replace(line, ""), self.ok.replace(line, line + "\n" + line),
            self.ok.replace("0 failed", "1 failed"),
            self.ok.replace(" ... ok", " ... ignored", 1),
            self.ok + "\ntest result: FAILED.",
        ]:
            with self.subTest(report=report[-70:]), self.assertRaises(ValueError):
                gate.tests_passed(report)

    def test_cargo_artifact_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "binary"
            path.touch()
            row = {
                "reason": "compiler-artifact",
                "target": {"name": "tritium_cuda", "kind": ["lib"]},
                "profile": {"test": True},
                "features": ["cuda"],
                "executable": str(path),
            }
            record = json.dumps(row)
            self.assertEqual(gate.executable([record]), path.resolve())
            for records in [
                [], [record, record],
                [json.dumps({**row, "profile": {"test": False}})],
                [json.dumps({**row, "features": []})],
                [json.dumps({**row, "features": ["cuda", "device-loss-qualification"]})],
            ]:
                with self.subTest(records=records), self.assertRaises(ValueError):
                    gate.executable(records)


if __name__ == "__main__":
    unittest.main()
