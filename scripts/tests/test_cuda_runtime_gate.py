"""Compiler-free runtime gate, including driver, harness, and link evidence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
        gate.tests_passed(self.ok + "; 215 filtered out; finished in 4.48s\n")
        line = self.ok.splitlines()[0]
        for report in [
            "", self.ok + "\nskipping: no device",
            self.ok + "\nSkip: device unavailable",
            self.ok + "\ntest unexpected ... FAILED",
            self.ok + "\ntest unexpected ... ignored",
            self.ok + "\ntest result:FAILED.",
            self.ok.replace("0 ignored;", "0 ignored; 1 failed;"),
            self.ok.replace("0 measured", "1 measured"),
            self.ok.replace("0 measured", "0 measured; extra"),
            self.ok.replace("0 ignored", "1 ignored"),
            self.ok.replace(line, ""), self.ok.replace(line, line + "\n" + line),
            self.ok.replace("0 failed", "1 failed"),
            self.ok.replace(" ... ok", " ... ignored", 1),
            self.ok + "\ntest result: FAILED.",
        ]:
            with self.subTest(report=report[-70:]), self.assertRaises(ValueError):
                gate.tests_passed(report)

    def test_runtime_requires_matching_bundle_and_physical_identity(self):
        device = "cuda:0:GPU-12345678-9abc-def0-1122-334455667788"
        cases = (gate.ROOT / "crates/tritium-cuda-kernels/launches.txt").read_text()
        for sm in (75, 80, 89):
            target = f"sm_{sm}"
            pins = (gate.ROOT / f"crates/tritium-cuda-kernels/{target}.b3").read_text()
            modules = []
            for line in pins.splitlines():
                name, digest = line.split()
                if name != "qualification":
                    entries = sum(
                        row.startswith(name + " ") for row in cases.splitlines()
                    )
                    modules.append([name, digest, entries])
            row = {
                "target": target,
                "capability": [8, 9],
                "device": device,
                "driver": 13050,
                "modules": modules,
            }

            def output(record):
                return self.ok + "\nTRITIUM_IMAGES " + json.dumps(record) + "\n"

            gate.runtime_images(output(row), target)
            gate.runtime_images(output(row), None)
            for change in [
                {"device": "0"},
                {"capability": [7, 0]},
                {"driver": 0},
                {"modules": modules[1:]},
                {"modules": modules + [modules[0]]},
                {"target": "invalid"},
                {"capability": [8, 99]},
                {"modules": [*modules, ["qualification", "a" * 64, 1]]},
                {"modules": [[modules[0][0], "b" * 64, modules[0][2]], *modules[1:]]},
                {"modules": [[*modules[0][:2], 0], *modules[1:]]},
                {"modules": [[*modules[0][:2], float(modules[0][2])], *modules[1:]]},
            ]:
                with (
                    self.subTest(sm=sm, change=next(iter(change))),
                    self.assertRaises(ValueError),
                ):
                    gate.runtime_images(output({**row, **change}), target)
            for bad in [
                self.ok,
                output(row) * 2,
                output(row).replace(target, "../sm_89"),
            ]:
                with self.assertRaises(ValueError):
                    gate.runtime_images(bad, None)
            with self.assertRaises(ValueError):
                gate.runtime_images(output(row), "sm_75" if sm == 89 else "sm_89")

    def build_records(self):
        return [
            'execve("/usr/bin/cargo", ["cargo", "build"], 0x12) = 0',
            f'execve("{self.builder}", [], 0x1) = 0',
        ] + [
            f'openat(AT_FDCWD</a>, "/images/{m}/ptx/{m}.ptx", O_RDONLY|O_CLOEXEC) = 3</cache/{m}>'
            for line in (gate.ROOT / "crates/tritium-cuda-kernels/modules.txt")
            .read_text()
            .splitlines()
            if (m := line.split()[0]) != "qualification"
        ]

    builder = "/a/build/tritium-cuda-12ab34/build-script-build"

    def build_messages(self, filename):
        crate = gate.ROOT / "crates/tritium-cuda"
        return [
            {
                "reason": "compiler-artifact",
                "manifest_path": str(crate / "Cargo.toml"),
                "target": {"kind": ["custom-build"], "src_path": str(crate / "build.rs")},
                "features": ["cuda", "default"],
                "filenames": [filename],
            },
            {"reason": "build-finished", "success": True},
        ]

    def build_trace(self, *traces, messages=None):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            if messages is None:
                messages = self.build_messages(self.builder)
            (directory / "cargo.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in messages), encoding="utf-8"
            )
            for i, lines in enumerate(traces):
                (directory / f"syscalls.{i + 1}").write_text("\n".join(lines) + "\n")
            return gate.trace_build(directory)

    def test_build_follows_the_cargo_reported_executable(self):
        path = "/a/build/tritium-cuda/640be98500d25892/out/build_script_build"
        rows = [line.replace(self.builder, path) for line in self.build_records()]
        messages = self.build_messages(path)
        self.assertEqual(self.build_trace(rows, messages=messages), 16)
        with self.assertRaises(ValueError):
            self.build_trace(rows)
        with self.assertRaises(ValueError):
            self.build_trace(self.build_records(), messages=messages)
        with self.assertRaises(ValueError):
            self.build_trace(rows, rows, messages=messages)
        with self.assertRaises(ValueError):
            self.build_trace(rows[:2], self.build_records(), messages=messages)

    def test_build_requires_one_matching_artifact_and_a_completed_build(self):
        artifact, done = self.build_messages(self.builder)
        for messages in (
            [], [done], [artifact], [artifact, artifact, done], [artifact, done, done],
            [done, artifact], [artifact, {**done, "success": False}],
            [{**artifact, "features": []}, done],
            [{**artifact, "features": "not-cuda"}, done],
            [{**artifact, "features": ["cuda", "device-loss-qualification"]}, done],
            [{**artifact, "manifest_path": "/elsewhere/Cargo.toml"}, done],
            [{**artifact, "target": {**artifact["target"], "kind": ["lib"]}}, done],
            [{**artifact, "target": {**artifact["target"], "src_path": "/elsewhere/build.rs"}}, done],
            [{**artifact, "filenames": []}, done],
            [{**artifact, "filenames": self.builder}, done],
            [{**artifact, "filenames": [self.builder, "/a/other"]}, done],
            [{**artifact, "filenames": ["relative/build-script-build"]}, done],
        ):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                self.build_trace(self.build_records(), messages=messages)

    def test_build_requires_the_consumer_and_its_image_reads(self):
        rows = self.build_records()
        self.assertEqual(self.build_trace(rows), 16)
        for streams in [
            [],
            [rows[1:2], rows[2:]],
            [rows[2:] + rows[:2]],
            [rows, rows],
            [rows[:1] + rows[2:]],
            [rows[:-1]],
            [rows[:1] + [rows[1].replace(" = 0", " = -1 ENOENT")] + rows[2:]],
            [rows[:1] + [rows[1].replace("cuda-", "cuda-kernels-")] + rows[2:]],
            [rows[:-1] + [rows[-1].replace("O_RDONLY", "O_WRONLY")]],
            [rows[:-1] + [rows[-1].replace("O_RDONLY", "O_WRONLY").replace("/cache", "/O_RDONLY")]],
            [rows[:-1] + [rows[-1].split(" = ")[0] + " = -1 ENOENT"]],
            [rows[:-1] + [rows[-1].replace("/ptx/", "/other/")]],
            [rows[:-1] + [rows[-1].replace("/images/", "/other/")]],
            [rows + ['open("qualification/ptx/qualification.ptx", O_RDONLY) = 7</x>']],
            [rows[:5] + rows[:1] + rows[5:]],
        ]:
            with self.subTest(streams=streams), self.assertRaises(ValueError):
                self.build_trace(*streams)

    def test_build_path_checks_apply_to_every_process(self):
        rows = self.build_records()
        self.assertEqual(
            self.build_trace(
                rows,
                [
                    'open("libnvrtc.so", O_RDONLY) = -1 ENOENT',
                    'execve("/usr/local/bin/cc", [], 0x1) = -1 ENOENT',
                ],
            ),
            16,
        )
        for event in [
            'openat(AT_FDCWD, "alias", O_RDONLY) = 3</lib/libnvrtc-builtins.so.13>',
            'openat2(5</mnt>, "other", {flags=O_RDONLY}, 24) = 3</tmp/test.cuh>',
            'open("foo.CU", O_RDONLY) = 3</tmp/file>',
            'execve("/toolkit/bin/nvcc", [], 0x1) = -1 ENOENT',
            'execveat(8</tmp>, "nvcc.exe", [], 0x1, 0) = 0',
            'execveat(8</bin/compiler>, "", [], 0x1, AT_EMPTY_PATH) = 0',
            'open("test"..., O_RDONLY) = 7</tmp/test>',
            'open("test", O_RDONLY) = 7',
            'open("trick) = -1 ENOENT", O_RDONLY) = 7</lib/libnvrtc.so>',
            'open("test", O_RDONLY) = -1 ',
            'open("bad.CU", O_RDONLY) = 7</other>',
            'openat(5</mnt>, "" <unfinished ...>',
        ]:
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.build_trace(rows, [event])

    def test_linked_compiler_is_not_an_allowed_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            alias = Path(tmp) / "compiler"
            alias.symlink_to(Path(tmp) / "nvcc")
            event = f'execve("{alias}", [], 0x1) = 0'
            with self.assertRaisesRegex(ValueError, "compiler"):
                self.build_trace(self.build_records(), [event])

    def test_build_rejects_compiler_frontends_and_cuda_language_flags(self):
        rows = self.build_records()
        for cmd in (
            '"/cuda/bin/ci@cc", ["ci@cc", "input"]',
            '"/cuda/bin/cuda@fe++", ["cuda@fe++", "input"]',
            '"/usr/bin/clang++", ["clang++", "-O3", "-x", "cu@da", "input"]',
            '"/usr/bin/clang-18", ["clang", "-xcu@da", "input"]',
            '"/usr/bin/clang", ["clang", "--cu@da-device-only", "input"]',
            '"/usr/bin/cc", ["cc", "--cu@da-gpu-arch=sm_89", "input"]',
        ):
            event = "execve(" + cmd.replace("@", "") + ", 0x1) = 0"
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, "compiler"):
                self.build_trace(rows, [event])
        host = [
            'execve("/usr/bin/clang++", ["clang++", "-x", "c++", "cuda"], 0x1) = 0',
            'execve("/opt/cuda/bin/ptxas", ["ptxas", "-arch=sm_89", "module.ptx"], 0x1) = 0',
            'execve("/usr/bin/cc", ["cc", "-I/opt/cuda/include"], 0x1) = 0',
        ]
        self.assertEqual(self.build_trace(rows, host), 16)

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

    @staticmethod
    def sanitizer_output(target):
        cases = gate.REGRESSIONS[target]
        passed = "\n".join(f"test {case} ... ok" for case in cases)
        if target == "qwen4_resident":
            passed += "\nQwen4 Oxide resident active\n" + "greedy agreement 20/20\n" * 3
            passed += "batched prefill logits bit-identical to token-by-token"
        summary = f"test result: ok. {len(cases)} passed; 0 failed; 0 ignored; 0 measured"
        return f"========= COMPUTE-SANITIZER\n{passed}\n{summary}\n========= ERROR SUMMARY: 0 errors"

    def test_sanitizer_reports_cannot_skip_or_hide_errors(self):
        for target, cases in gate.REGRESSIONS.items():
            clean = "========= ERROR SUMMARY: 0 errors"
            output = self.sanitizer_output(target)
            gate.sanitizer_passed(target, output)
            if target == "qwen4_resident":
                for marker in ("resident active", "greedy agreement 20/20", "bit-identical"):
                    with self.subTest(marker=marker), self.assertRaises(ValueError):
                        gate.sanitizer_passed(target, output.replace(marker, "", 1))
            for bad in (
                output + "\nskipping: CUDA device unavailable",
                output.replace("0 errors", "4224 errors"),
                output.replace("0 errors", "1 error"),
                output.replace("COMPUTE-SANITIZER", "unknown"),
                output.replace(clean, ""),
                output + "\n" + clean,
                output.replace(cases[0], "other"),
                output.replace(" ... ok", " ... ignored"),
                output.replace(clean, "========= ERROR SUMMARY: 2 errors\n" + clean),
            ):
                with self.subTest(target=target, bad=bad[-90:]), self.assertRaises(ValueError):
                    gate.sanitizer_passed(target, bad)

    def test_regressions_use_release_integration_programs_and_both_tools(self):
        self.assertEqual(set(gate.REGRESSIONS), {"qwen4_resident", "training_adapter"})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            commands = []

            def run(args, **kwargs):
                self.assertGreater(kwargs["timeout"], 0)
                commands.append(args)
                if args[0] == "cargo":
                    self.assertIn("--release", args)
                    self.assertIn("--no-run", args)
                    self.assertIn("tritium-nn", args)
                    target = args[args.index("--test") + 1]
                    binary = directory / target
                    binary.touch()
                    row = {
                        "reason": "compiler-artifact",
                        "target": {"name": target, "kind": ["test"]},
                        "profile": {"test": True},
                        "features": ["cuda"],
                        "executable": str(binary),
                    }
                    kwargs["stdout"].write(json.dumps(row) + "\n")
                    return gate.subprocess.CompletedProcess(args, 0)
                self.assertEqual(args[:4], ["compute-sanitizer", "--target-processes", "all", "--tool"])
                self.assertEqual(args[5:7], ["--error-exitcode", "42"])
                self.assertEqual(kwargs["env"]["TRITIUM_NVCC_FREE"], "rust")
                target = Path(args[7]).name
                cases = gate.REGRESSIONS[target]
                self.assertIn("--exact", args)
                self.assertIn("--show-output", args)
                self.assertEqual(args[-len(cases):], list(cases))
                self.assertEqual(kwargs["env"]["TRITIUM_QWEN4_VERIFY"], "1")
                self.assertEqual(kwargs["env"]["TRITIUM_REQUIRE_CUDA"], "1")
                output = self.sanitizer_output(target)
                return gate.subprocess.CompletedProcess(args, 0, stdout=output)

            with patch.object(gate.subprocess, "run", side_effect=run), patch("builtins.print"):
                gate.sanitizer_regressions({"TRITIUM_NVCC_FREE": "rust"})
            self.assertCountEqual(
                [(Path(c[7]).name, c[4]) for c in commands if c[0] != "cargo"],
                [(test, tool) for test in gate.REGRESSIONS for tool in ("memcheck", "synccheck")],
            )


if __name__ == "__main__":
    unittest.main()
