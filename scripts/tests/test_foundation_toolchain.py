"""The mandatory bare-metal target is declared by the repository toolchain file."""

from pathlib import Path
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = "thumbv7em-none-eabihf"


class FoundationToolchainTests(unittest.TestCase):
    def test_required_foundation_target_is_declared_in_the_repository_toolchain_file(self):
        with (ROOT / "rust-toolchain.toml").open("rb") as stream:
            toolchain = tomllib.load(stream)["toolchain"]
        self.assertEqual(toolchain["channel"], "stable")
        self.assertIn(TARGET, toolchain["targets"])
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn(
            "cargo check --locked -p tritium-schema -p tritium-core "
            "--no-default-features --lib --target " + TARGET,
            workflow,
        )


if __name__ == "__main__":
    unittest.main()
