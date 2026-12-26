"""Fixed guest provenance must not embed workstation/toolchain install paths."""

import importlib.util
import json
import tomllib
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "chat_renderer_record", Path(__file__).resolve().parents[1] / "generate-chat-renderer-record.py"
)
record = importlib.util.module_from_spec(spec)
spec.loader.exec_module(record)


class HostPathTests(unittest.TestCase):
    def test_fixed_guest_tracks_its_own_exact_toolchain(self):
        root = Path(__file__).resolve().parents[2]
        guest = root / "crates/tritium-nn/chat-renderer"
        pin = guest / "rust-toolchain.toml"
        toolchain = tomllib.loads(pin.read_text())["toolchain"]
        build = json.loads((guest.parent / "src/model/chat_renderer.build.json").read_text())
        self.assertRegex(toolchain["channel"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(toolchain["targets"], [build["target"]])
        self.assertEqual(build["inputs"][pin.relative_to(root).as_posix()], record.digest(pin))
        self.assertNotIn("rust-toolchain.toml", build["inputs"])
        for name, digest in build["inputs"].items():
            with self.subTest(name=name):
                self.assertEqual(record.digest(root / name), digest)
        self.assertEqual(build["wasm_sha256"], record.digest(guest.parent / "src/model/chat_renderer.wasm"))

    def test_inlined_sysroot_and_workspace_paths_refuse(self):
        roots = ["/home/person", "/opt/toolchains/rust", "/work/checkout"]
        for root in roots:
            with self.subTest(root=root), self.assertRaisesRegex(RuntimeError, "unmapped host path"):
                record.validate_host_paths(b"wasm\0" + root.encode() + b"/lib/alloc/src/string.rs", roots)

    def test_canonical_mapped_paths_are_not_host_paths(self):
        record.validate_host_paths(b"/rust-toolchain/lib/alloc/src/string.rs /cargo /tritium",
                                   ["/home/person", "/opt/toolchains/rust", "/work/checkout"])


if __name__ == "__main__":
    unittest.main()
