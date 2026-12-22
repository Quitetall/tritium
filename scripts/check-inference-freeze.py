#!/usr/bin/env python3
"""ADR 0193 declaration guard, not a substitute for wire and device tests.

Rust input is the project's rustfmt layout. Keep private fields, bodies, comments
and unrelated CLI subcommands out of the snapshot. Only update after an ADR.
"""

import argparse
import ast
import difflib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs/generated/inference-api-v1.1.txt"
COMMANDS = "Doctor Ps Stop Add List Remove Show Verify Run Chat Serve Pull".split()


def python_api(source, init):
    def signatures(body, prefix=""):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") and node.name not in ("__init__", "__exit__"):
                    continue
                node.body = [ast.Pass()]
                signature = ast.unparse(node).split(":\n    pass")[0]
                yield signature.replace("def ", "def " + prefix, 1)
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                yield from ("@" + ast.unparse(d) for d in node.decorator_list)
                yield "class " + node.name + "(" + ", ".join(map(ast.unparse, node.bases)) + ")"
                yield from signatures(node.body, node.name + ".")
            elif prefix and isinstance(node, ast.AnnAssign):
                yield prefix + ast.unparse(node)

    module = ast.parse(init)
    exports = next(ast.literal_eval(n.value) for n in module.body
                   if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "__all__")
    for node in module.body:
        if isinstance(node, ast.ImportFrom) and node.module == "inference":
            for name in node.names:
                alias = name.asname or name.name
                yield f"root {name.name} as {alias} exported={alias in exports}"
    yield from signatures(ast.parse(source).body)


def rust_api(source):
    # Match top-level rustfmt blocks. Only fn signatures inside inherent
    # impls are included, not internal struct layout or method bodies.
    source = re.sub(r"(?m)^ *//.*\n", "", source)
    blocks = re.compile(r"(?ms)^((?:#\[[^\n]+\]\n)*)(pub (?:struct|enum) \w+[^\n]*|impl [^\n]+) \{\n(.*?)^\}")
    for attrs, header, body in blocks.findall(source):
        if header.startswith("impl "):
            methods = re.findall(r"(?ms)^    pub (?:async )?fn [^{]+", body)
            if methods:
                yield header
                yield from methods
        elif header.startswith("pub enum"):
            yield attrs + header + " { " + body + " }"
        else:
            fields = re.findall(r"(?m)^(?:    #\[serde.*\]\n)*    pub \w+: .*", body)
            yield attrs + header + " { " + " ".join(fields) + " }"
    yield from re.findall(r"(?ms)^pub (?:type|use|mod|const|static) [^;]+;", source)
    yield from re.findall(r"(?ms)^pub (?:async )?fn [^{]+", source)


def cli_api(main, local):
    main = re.sub(r"(?m)^ *//.*\n", "", main)
    local = re.sub(r"(?m)^ *//.*\n", "", local)
    for name in COMMANDS:
        pattern = rf"(?m)^(?:    #\[.*\]\n)*    {name}(?: \{{[^}}]*\}})?,"
        variant = re.search(pattern, main)
        if variant is None:
            raise ValueError(f"missing or unrecognized frozen CLI command {name}")
        yield variant[0]
    yield from re.findall(r"(?ms)^pub\(crate\) struct (?:Source|Options) \{.*?^\}", local)
    yield "REPL " + " ".join(sorted(set(re.findall(r'"(/[a-z]+)"', local))))


def serve_api(main, identify):
    # ADR 0200 amendment: the tritium-serve engine surface grows in step with
    # each contract PR. Flags come from the --help text; schemas from the code.
    help_text = re.search(r'(?s)const HELP: &str = "\\\n(.*?)";', main)[1]
    yield "flags " + " ".join(sorted(set(re.findall(r"(?m)^  (--[a-z-]+)", help_text))))
    yield from sorted(set(re.findall(r'"(tritium-(?:serve-probe|identify)/\d+)"', main + identify)))


def snapshot(root=ROOT):
    def read(path):
        return (root / "crates" / path).read_text()

    sections = {}
    for module in ("lib", "artifact", "model", "managed"):
        sections["rust/" + module] = rust_api(read(f"tritium-ai/src/{module}.rs"))
    sections["python"] = python_api(read("tritium-py/python/tritium/inference.py"),
                                    read("tritium-py/python/tritium/__init__.py"))
    sections["cli"] = cli_api(read("tritium-cli/src/main.rs"), read("tritium-cli/src/local.rs"))
    sections["http"] = rust_api(read("tritium-serve/src/dto.rs"))
    sections["serve"] = serve_api(read("tritium-serve/src/main.rs"), read("tritium-serve/src/identify.rs"))
    router = read("tritium-serve/src/router.rs")
    sections["routes"] = (
        path + " " + ",".join(sorted(set(re.findall(r"\b(get|post|put|patch|delete)\(", handler))))
        for path, handler in re.findall(r'\.route\(\s*"([^"]+)",(.*?)(?=\n        \.)', router, re.S)
        if path in ("/v1/chat/completions", "/v1/models", "/health", "/healthz", "/readyz", "/metrics")
    )
    lines = []
    for section, items in sections.items():
        lines.append(f"[{section}]")
        lines.extend(" ".join(item.split()) for item in items)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="print candidate for ADR review")
    args = parser.parse_args()
    current = snapshot()
    if args.print:
        print(current, end="")
        return
    expected = BASELINE.read_text()
    if expected != current:
        print("".join(difflib.unified_diff(expected.splitlines(True), current.splitlines(True),
                                           "frozen v1.1", "checkout")))
        raise SystemExit("Foundation API drift: see ADR 0193")


if __name__ == "__main__":
    main()
