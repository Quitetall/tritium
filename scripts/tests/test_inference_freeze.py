"""Run the Foundation declaration guard in the CI unittest lane too."""

import runpy
import unittest
from pathlib import Path

GUARD = runpy.run_path(Path(__file__).resolve().parents[1] / "check-inference-freeze.py")


class InferenceFreezeTests(unittest.TestCase):
    def test_matches_frozen_contract(self):
        self.assertEqual(GUARD["BASELINE"].read_text(), GUARD["snapshot"]())

    def test_rust_body_is_free_but_public_fields_and_signatures_are_not(self):
        def api(text):
            return list(GUARD["rust_api"](text))

        source = (
            "pub struct ResultRow {\n    pub tokens: usize,\n    private: bool,\n}\n"
            "impl Model {\n    pub fn chat(&self) -> usize {\n        123\n    }\n}\n"
        )
        self.assertEqual(api(source), api(source.replace("123", "321").replace("private", "internal")))
        self.assertNotEqual(api(source), api(source.replace("tokens:", "ids:")))
        self.assertNotEqual(api(source), api(source.replace("&self", "&mut self")))

    def test_python_defaults_and_exports(self):
        init = 'from .inference import load\n__all__ = ["load"]'
        signature = 'def load(path, *, device="auto"): pass'
        api = GUARD["python_api"]
        expected = list(api(signature, init))
        self.assertNotEqual(expected, list(api(signature.replace("auto", "cpu"), init)))
        self.assertNotEqual(expected, list(api(signature, init.replace('["load"]', '[]'))))

    def test_cli_flag_and_repl_drift(self):
        base = GUARD["ROOT"] / "crates/tritium-cli/src"
        main = (base / "main.rs").read_text()
        local = (base / "local.rs").read_text()
        cli = GUARD["cli_api"]
        expected = list(cli(main, local))
        self.assertNotEqual(expected, list(cli(main.replace("json: bool", "other: bool"), local)))
        self.assertNotEqual(expected, list(cli(main, local.replace('"/save"', '"/snapshot"'))))

    def test_serve_flag_and_schema_drift(self):
        base = GUARD["ROOT"] / "crates/tritium-serve/src"
        main = (base / "main.rs").read_text()
        identify = (base / "identify.rs").read_text()
        serve = GUARD["serve_api"]
        expected = list(serve(main, identify))
        self.assertNotEqual(expected, list(serve(main.replace("  --identify <path>", "  --whoami <path>"), identify)))
        self.assertNotEqual(expected, list(serve(main.replace("tritium-serve-probe/2", "tritium-serve-probe/3"), identify)))
