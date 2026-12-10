from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCOPE = runpy.run_path(ROOT / "scripts" / "_release_scope.py")
check_scope = SCOPE["check_scope"]
ReleaseScopeError = SCOPE["ReleaseScopeError"]


class ReleaseScopeTests(unittest.TestCase):
    def test_v11_scope_is_cpu_and_cuda_per_adr_0178(self):
        self.assertEqual(SCOPE["DECISION"], "ADR 0178")
        self.assertEqual(SCOPE["DECLARED_FAMILIES"], ("cpu", "cuda"))
        self.assertEqual(
            SCOPE["DEFERRED_FAMILIES"], ("rocm", "metal", "wgpu", "wasi", "mcu")
        )
        self.assertEqual(SCOPE["DECLARED_ENGINES"], ())
        self.assertEqual(SCOPE["DEFERRED_ENGINES"], ("chrome", "firefox", "safari"))

    def test_scope_record_partitions_every_known_family(self):
        record = SCOPE["scope_record"]()
        self.assertEqual(set(record), {"decision", "families", "deferred_families"})
        self.assertEqual(
            sorted(record["families"] + record["deferred_families"]),
            sorted(SCOPE["BACKEND_FAMILIES"]),
        )
        # A fresh object each call: callers cannot mutate the policy.
        record["families"].append("rocm")
        self.assertEqual(SCOPE["scope_record"]()["families"], ["cpu", "cuda"])

    def test_check_scope_accepts_enforceable_scopes(self):
        check_scope(("cpu",), ())
        check_scope(("cpu", "cuda", "wgpu"), ())
        check_scope(SCOPE["BACKEND_FAMILIES"], SCOPE["BROWSER_ENGINES"])

    def test_check_scope_rejects_unenforceable_scopes(self):
        for families, engines in (
            ((), ()),
            (("cuda",), ()),
            (("cuda", "cpu"), ()),
            (("cpu", "wgpu", "cuda"), ()),
            (("cpu", "cuda", "cuda"), ()),
            (("cpu", "tpu"), ()),
            (("cpu", "cuda"), ("chrome", "firefox")),
            (("cpu", "cuda"), ("safari", "chrome", "firefox")),
        ):
            with self.subTest(families=families, engines=engines):
                with self.assertRaises(ReleaseScopeError):
                    check_scope(families, engines)


if __name__ == "__main__":
    unittest.main()
