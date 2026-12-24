"""Validate the workspace publication list without opening the network."""

import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class PublishOrder(unittest.TestCase):
    def test_every_retained_dependency_precedes_its_consumer(self):
        script = (ROOT / "scripts/publish-crates.sh").read_text()
        order = re.search(r"^ORDER=\(\n([^)]*)\)", script, re.MULTILINE)[1].split()
        result = subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--offline",
                "--no-deps",
                "--format-version",
                "1",
            ],
            cwd=ROOT,
            text=True,
            timeout=20,
        )
        packages = {
            p["name"]: p for p in json.loads(result)["packages"] if p["publish"] != []
        }
        self.assertCountEqual(order, packages.keys())
        seen = set()
        for name in order:
            for dep in packages[name]["dependencies"]:
                if not dep.get("path") or (dep["kind"] == "dev" and dep["req"] == "*"):
                    continue
                self.assertIn(dep["name"], seen, (name, dep["kind"], dep["name"]))
            seen.add(name)
