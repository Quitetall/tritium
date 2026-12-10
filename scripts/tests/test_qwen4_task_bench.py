"""CPU-only tests for the Qwen4 task benchmark (no GPU, no model weights, no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import qwen4_bench as qb  # noqa: E402

SPEC = importlib.util.spec_from_file_location("qwen4_task_bench", SCRIPTS / "qwen4-task-bench.py")
assert SPEC is not None and SPEC.loader is not None
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)

CHAT_FILE = SCRIPTS / "data" / "qwen4-chat-sanity.jsonl"


# --------------------------------------------------------------------------- sandbox


def test_sandbox_passes_a_good_snippet():
    result = qb.run_sandboxed("assert sum(range(5)) == 10", timeout=10)
    assert result["status"] == "passed", result


def test_sandbox_fails_a_bad_snippet():
    result = qb.run_sandboxed("assert 1 == 2", timeout=10)
    assert result["status"] == "failed" and "AssertionError" in result["stderr_tail"], result


def test_sandbox_kills_a_hanging_snippet():
    result = qb.run_sandboxed("while True:\n    pass", timeout=2)
    assert result["status"] == "timeout", result
    assert result["seconds"] < 6


def test_sandbox_early_exit_does_not_pass():
    result = qb.run_sandboxed("import sys\nsys.exit(0)", timeout=10)
    assert result["status"] == "failed", result


def test_sandbox_memory_limit():
    result = qb.run_sandboxed("x = bytearray(8 << 30)", timeout=10, memory_mb=512)
    assert result["status"] == "failed" and "MemoryError" in result["stderr_tail"], result


def test_sandbox_has_no_network():
    mode = qb.sandbox_mode()
    if mode == "rlimits":
        pytest.skip("no bwrap or unshare here: network is not isolated")
    code = "import socket\ns = socket.socket()\ns.settimeout(3)\ns.connect(('1.1.1.1', 53))"
    result = qb.run_sandboxed(code, timeout=10)
    assert result["status"] == "failed" and result["isolation"] == mode, result
    assert "unreachable" in result["stderr_tail"] or "Errno" in result["stderr_tail"], result


def test_bwrap_hides_the_home_directory():
    if qb.sandbox_mode() != "bwrap":
        pytest.skip("bwrap not available")
    result = qb.run_sandboxed("import os\nassert not os.path.exists('/home')", timeout=10)
    assert result["status"] == "passed", result


# --------------------------------------------------------------------------- scoring


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so 3*4 = 12.\n#### 12", "12"),
        ("#### $1,234.50", "1234.5"),
        ("The total is 18 dollars, so the answer is 18.", "18"),
        ("answer \\boxed{ 7 }", "7"),
        ("no digits here", None),
        ("#### -3", "-3"),
        ("first 5 then #### 9", "9"),
    ],
)
def test_extract_number(text, expected):
    assert qb.extract_number(text) == expected


def test_gsm8k_scoring_and_think_stripping():
    task = dict(id="gsm8k/0", meta=dict(gold="42"))
    assert qb.score_gsm8k(task, dict(output_text="thinking 7 ... </think>work\n#### 42<|im_end|>"))["correct"]
    assert not qb.score_gsm8k(task, dict(output_text="#### 41"))["correct"]
    assert qb.numbers_equal("42.0", "42") and not qb.numbers_equal(None, "1")


HUMANEVAL_TASK = dict(
    id="HumanEval/0",
    meta=dict(
        prompt='import math\n\ndef add(a, b):\n    """Add two numbers."""\n',
        test="def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n",
        entry_point="add",
    ),
)


def test_humaneval_code_extraction_and_scoring():
    good = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    body_only = "```python\nreturn a + b\n```"
    hang = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    assert qb.extract_code(good, "add").startswith("def add")
    assert qb.score_humaneval(HUMANEVAL_TASK, dict(output_text=good))["correct"]
    assert not qb.score_humaneval(HUMANEVAL_TASK, dict(output_text=bad))["correct"]
    assert qb.score_humaneval(HUMANEVAL_TASK, dict(output_text=body_only))["correct"]
    slow = qb.score_humaneval(HUMANEVAL_TASK, dict(output_text=hang), timeout=2)
    assert not slow["correct"] and slow["status"] == "timeout"
    # An unterminated fence (token budget ran out) still extracts the code.
    assert qb.score_humaneval(HUMANEVAL_TASK, dict(output_text="```python\ndef add(a, b):\n    return a + b\n"))["correct"]


def test_humaneval_helper_functions_from_the_prompt_survive():
    task = dict(
        id="HumanEval/x",
        meta=dict(
            prompt='def helper(x):\n    return x + 1\n\n\ndef f(x):\n    """f."""\n',
            test="def check(candidate):\n    assert candidate(1) == 3\n",
            entry_point="f",
        ),
    )
    reply = "```python\ndef f(x):\n    return helper(helper(x))\n```"
    assert qb.score_humaneval(task, dict(output_text=reply))["correct"]


def test_repetition_loop_detection():
    assert qb.repetition_loop("The answer is " + "and so on " * 10)
    assert qb.repetition_loop("word " * 40)
    assert not qb.repetition_loop("Canberra is the capital of Australia. It is not Sydney, which is larger.")
    assert not qb.repetition_loop("very very very good")


def test_chat_scoring():
    task = dict(id="chat/a", meta=dict(checks=dict(contains_all=["Paris"], not_contains=["London"], max_words=10)))
    ok = qb.score_chat(task, dict(output_text="It is Paris.", finish="stop"))
    assert ok["correct"], ok
    cut = qb.score_chat(task, dict(output_text="It is Paris.", finish="length"))
    assert cut["failed"] == ["terminated"]
    loop = qb.score_chat(task, dict(output_text="Paris " * 50, finish="stop"))
    assert "no_loop" in loop["failed"] and "max_words" in loop["failed"]
    assert "contains_all:Paris" in qb.score_chat(task, dict(output_text="Rome", finish="stop"))["failed"]


def test_chat_sanity_file_is_well_formed():
    rows = [json.loads(line) for line in CHAT_FILE.read_text().splitlines() if line.strip()]
    assert len(rows) == 20
    assert len({r["id"] for r in rows}) == 20
    known = {"contains_all", "contains_any", "not_contains", "regex", "min_words", "max_words"}
    assert sum(1 for r in rows if sum(m["role"] == "user" for m in r["messages"]) > 1) >= 3, "multi-turn prompts"
    assert sum(1 for r in rows if sum(len(m["content"]) for m in r["messages"]) > 600) >= 3, "long-ish prompts"
    import re

    for row in rows:
        assert row["messages"][-1]["role"] == "user"
        assert set(row["checks"]) <= known, row["id"]
        for pattern in row["checks"].get("regex", []):
            re.compile(pattern)


# --------------------------------------------------------------------------- MMLU


def write_parquet(path: Path, rows: list) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(path))


def mmlu_fixture(root: Path) -> None:
    def row(subject, i, answer):
        return dict(question=f"Q{i}?", subject=subject, choices=[f"a{i}", f"b{i}", f"c{i}", f"d{i}"], answer=answer)

    test = [row(s, i, i % 4) for s in ("anatomy", "virology") for i in range(6)]
    dev = [row(s, 100 + i, 1) for s in ("anatomy", "virology") for i in range(5)]
    write_parquet(root / "mmlu" / "test.parquet", test)
    write_parquet(root / "mmlu" / "dev.parquet", dev)


def test_mmlu_items_format_cap_and_shots(tmp_path):
    mmlu_fixture(tmp_path)
    items = qb.mmlu_items(tmp_path, per_subject=3)
    assert len(items) == 6 and {i["subject"] for i in items} == {"anatomy", "virology"}
    assert items == qb.mmlu_items(tmp_path, per_subject=3), "the subset is stable"
    first = items[0]["prompt"]
    assert first.startswith("The following are multiple choice questions (with answers) about anatomy.\n\n")
    assert first.endswith("\nA. a%s\nB. b%s\nC. c%s\nD. d%s\nAnswer:" % ((first.split("Q")[1].split("?")[0],) * 4))
    five = qb.mmlu_items(tmp_path, subjects=["virology"], shots=5)
    assert len(five) == 6 and five[0]["prompt"].count("Answer:") == 6 and "Answer: B\n\n" in five[0]["prompt"]
    with pytest.raises(ValueError):
        qb.mmlu_items(tmp_path, subjects=["nope"])


def test_pack_by_length_pads_to_the_longest_and_respects_budgets():
    lengths = [5, 100, 7, 90, 6, 300, 8]
    chunks = qb.pack_by_length(lengths, max_tokens=400, max_sequences=3)
    assert sorted(i for c in chunks for i in c) == list(range(len(lengths)))
    for chunk in chunks:
        assert len(chunk) <= 3
        assert len(chunk) * max(lengths[i] for i in chunk) <= 400 or len(chunk) == 1
    assert chunks[0] == [0, 4, 2], "shortest items first"


def test_answer_metrics_on_cpu():
    import torch

    torch.manual_seed(0)
    ref = torch.randn(5, 50)
    letters = [3, 7, 11, 13]
    same = CLI.answer_metrics(ref, ref.clone(), letters)
    assert float(same["kl"].abs().max()) < 1e-6 and bool(same["top1"].all())
    assert bool((same["pred_ref"] == same["pred_other"]).all())
    other = CLI.answer_metrics(ref, ref + 3 * torch.randn(5, 50), letters)
    assert float(other["kl"].mean()) > 0.1 and float(other["kl_choices"].mean()) > 0
    report = CLI.stream_report([0, 1, 2, 3, 0], ["a"] * 5, [0, 1, 2, 0, 0], other, same["pred_ref"].tolist())
    assert report["accuracy"] == 0.8 and report["by_subject"] == {"a": 0.8}
    assert {"mean_kl_vs_ref", "top1_agreement_vs_ref", "right_to_wrong", "wrong_to_right"} <= set(report)


def test_deterministic_context_restores_the_flag():
    import torch

    assert not torch.are_deterministic_algorithms_enabled()
    with CLI.deterministic(True):
        assert torch.are_deterministic_algorithms_enabled()
    assert not torch.are_deterministic_algorithms_enabled()
    with CLI.deterministic(False):
        assert not torch.are_deterministic_algorithms_enabled()


def test_cublas_workspace_is_set_before_cuda():
    import os

    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG")


# --------------------------------------------------------------------------- generation pipeline


class FakeTokenizer:
    """Maps each distinct prompt text to a one-token prompt id."""

    registry: dict = {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, reasoning_effort):
        assert tokenize is False and add_generation_prompt and reasoning_effort == "off"
        return "\n".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):
        return [self.registry.setdefault(text, len(self.registry))]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"<{i}>" for i in ids)


def generation_fixture(root: Path) -> None:
    write_parquet(root / "gsm8k" / "test.parquet", [
        dict(question="What is 6 times 7?", answer="6*7=<<6*7=42>>42\n#### 42"),
        dict(question="What is 3 plus 4?", answer="3+4=7\n#### 7"),
    ])
    write_parquet(root / "humaneval" / "test.parquet", [
        dict(task_id="HumanEval/0", prompt=HUMANEVAL_TASK["meta"]["prompt"], canonical_solution="    return a + b\n",
             test=HUMANEVAL_TASK["meta"]["test"], entry_point="add"),
        dict(task_id="HumanEval/1", prompt=HUMANEVAL_TASK["meta"]["prompt"].replace("Add two", "Add two more"), canonical_solution="    return a + b\n",
             test=HUMANEVAL_TASK["meta"]["test"], entry_point="add"),
    ])


@pytest.fixture
def fake_llama():
    """A tiny llama-server: /health and /completion, answering by the prompt's one token id."""

    answers: dict = {}
    calls: list = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            text, stop = answers.get(body["prompt"][0], ("done.", "eos"))
            reply = dict(content=text, stop_type=stop, tokens_predicted=len(text.split()), tokens_evaluated=1)
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", answers, calls
    server.shutdown()


def test_run_pipeline_with_the_llama_backend_and_resume(tmp_path, monkeypatch, fake_llama):
    url, answers, calls = fake_llama
    data = tmp_path / "data"
    generation_fixture(data)
    FakeTokenizer.registry = {}
    monkeypatch.setattr(CLI, "load_tokenizer", lambda *a, **k: FakeTokenizer())
    out = tmp_path / "out"
    argv = ["run", "--out", str(out), "--data", str(data), "--backend", "llama", "--llama-url", url,
            "--label-run", "fake", "--tasks", "gsm8k,humaneval,chat", "--score-workers", "2", "--concurrency", "2"]
    # Prepare first: this registers the prompt ids the fake server answers by.
    assert CLI.main(argv + ["--stage", "prepare"]) == 0
    reg = FakeTokenizer.registry
    gsm = [t for t in qb.read_jsonl(out / "tasks" / "gsm8k.tasks.jsonl")]
    answers[reg[gsm[0]["messages"][0]["content"]]] = ("6 times 7 is 42.\n#### 42", "eos")
    answers[reg[gsm[1]["messages"][0]["content"]]] = ("#### 8", "eos")
    he = qb.read_jsonl(out / "tasks" / "humaneval.tasks.jsonl")
    answers[reg[he[0]["messages"][0]["content"]]] = ("```python\ndef add(a, b):\n    return a + b\n```", "eos")
    answers[reg[he[1]["messages"][0]["content"]]] = ("```python\ndef add(a, b):\n    return 0\n```", "limit")
    assert CLI.main(argv + ["--stage", "generate"]) == 0
    first_calls = len(calls)
    assert first_calls == 2 + 2 + 20
    assert all(c["temperature"] == 0.0 and c["top_k"] == 1 for c in calls)
    assert CLI.main(argv + ["--stage", "all"]) == 0
    assert len(calls) == first_calls, "resumable: completed ids are skipped"
    summary = json.loads((out / "fake" / "summary.json").read_text())
    assert summary["tasks"]["gsm8k"]["correct"] == 1 and summary["tasks"]["gsm8k"]["n"] == 2
    assert summary["tasks"]["humaneval"]["correct"] == 1
    assert summary["tasks"]["humaneval"]["finish"] == {"length": 1, "stop": 1}
    assert summary["tasks"]["chat"]["n"] == 20 and summary["tasks"]["chat"]["missing"] == 0
    samples = qb.read_jsonl(out / "fake" / "gsm8k.samples.jsonl")
    assert [s["correct"] for s in samples] == [True, False]


def test_rust_outputs_are_decoded_and_the_stop_token_dropped(tmp_path):
    raw = tmp_path / "raw.jsonl"
    qb.write_jsonl(raw, [dict(id="a", output_ids=[5, 6, 248046], finish="stop", prompt_tokens=3, seconds=0.5)])
    (tmp_path / "torn.jsonl").write_text('{"id": "b", "outp')
    out = tmp_path / "out.jsonl"
    assert qb.decode_rust_outputs(raw, out, FakeTokenizer()) == 1
    row = qb.read_jsonl(out)[0]
    assert row["output_text"] == "<5> <6>" and row["finish"] == "stop" and row["generated_tokens"] == 3
    assert qb.read_jsonl(tmp_path / "torn.jsonl") == []


def test_estimate_seconds():
    est = qb.estimate_seconds([dict(prompt_ids=[0] * 600, max_new_tokens=280)], prefill_tps=600, decode_tps=140)
    assert est["seconds_upper_bound"] == pytest.approx(1.0 + 2.0)


# --------------------------------------------------------------------------- tiny-model MMLU engine (CPU)


def tiny_qwen4(root: Path):
    """A 4-layer random Qwen4 text model in the real checkpoint layout (no PLE layers)."""

    import torch
    from safetensors.torch import save_file

    pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    CLI.qb.use_pure_python_tritium()
    from tritium.torch.qwen4_ptq import LANGUAGE_PREFIX, LAYER_PREFIX, Qwen4LayerSource, SafetensorsCheckpoint

    raw = json.loads((qb.MODEL_DIR / "config.json").read_text()) if (qb.MODEL_DIR / "config.json").exists() else None
    if raw is None:
        pytest.skip("the bf16 model's config.json is needed for the architecture fields")
    text = raw["text_config"]
    text.update(
        hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], ple_layer_ids=[], vocab_size=300,
        hc_lowrank=16, indexer_budget=64, indexer_head_dim=16, indexer_n_heads=2, ple_embed_dim=64,
        mtp_num_hidden_layers=0, mtp=None,
    )
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw))
    from tritium.torch.qwen4_ptq import load_text_config
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    config = load_text_config(root)
    torch.manual_seed(0)
    tensors = {}

    def randomize(module, prefix):
        for name, param in module.named_parameters():
            value = torch.randn(param.shape) * (0.5 if param.ndim == 1 else 0.08)
            tensors[prefix + name] = value.to(torch.bfloat16)

    for index in range(config.num_hidden_layers):
        with torch.device("cpu"):
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

            layer = Qwen4MoeTextDecoderLayer(config, index)
        randomize(layer, LAYER_PREFIX.format(index))
    mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    randomize(mixer, LANGUAGE_PREFIX + "hyper_connection_mixer.")
    tensors[LANGUAGE_PREFIX + "embed_tokens.weight"] = (torch.randn(config.vocab_size, config.hidden_size) * 0.5).to(torch.bfloat16)
    tensors["lm_head.weight"] = (torch.randn(config.vocab_size, config.hidden_size) * 0.2).to(torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    del Qwen4LayerSource, SafetensorsCheckpoint
    return config


def test_mmlu_engine_runs_on_a_tiny_model_and_padding_is_harmless(tmp_path):
    import torch

    model = tmp_path / "tiny"
    config = tiny_qwen4(model)
    torch.manual_seed(1)
    lengths = [5, 9, 9, 17, 12, 6]
    width = max(lengths)
    ids = torch.full((len(lengths), width), qb.PAD_ID % config.vocab_size, dtype=torch.int32)
    for row, n in enumerate(lengths):
        ids[row, :n] = torch.randint(0, config.vocab_size - 10, (n,), dtype=torch.int32)
    torch.save(
        dict(input_ids=ids, lengths=torch.tensor(lengths), gold=[0, 1, 2, 3, 0, 1], subjects=["a", "a", "b", "b", "a", "b"],
             ids=[f"i{n}" for n in range(6)], letter_ids=[290, 291, 292, 293], shots=0),
        tmp_path / "tokens.pt",
    )
    torch.save({}, tmp_path / "rows.pt")
    report = tmp_path / "report.json"
    argv = ["mmlu", "--model", str(model), "--tokens", str(tmp_path / "tokens.pt"), "--ngram-rows", str(tmp_path / "rows.pt"),
            "--report", str(report), "--device", "cpu", "--chunk-tokens", "40", "--chunk-sequences", "3"]
    assert CLI.main(argv) == 0
    out = json.loads(report.read_text())
    streams = out["streams"]
    assert set(streams) == {"bf16-ref", "bf16-nondet"} and out["items"] == 6 and out["deterministic"]
    # On CPU the nondeterministic rerun is identical to the reference: no noise, zero KL.
    assert streams["bf16-nondet"]["mean_kl_vs_ref"] < 1e-9 and streams["bf16-nondet"]["top1_agreement_vs_ref"] == 1.0
    assert len(out["per_item"]["pred"]["bf16-ref"]) == 6

    # Padding after the last real token must not change the answer-position logits: run
    # each item alone, unpadded, and compare predictions and the logits' argmax.
    solo_preds = []
    for row, n in enumerate(lengths):
        solo = tmp_path / f"solo{row}.pt"
        torch.save(
            dict(input_ids=ids[row : row + 1, :n].clone(), lengths=torch.tensor([n]), gold=[0], subjects=["a"],
                 ids=["x"], letter_ids=[290, 291, 292, 293], shots=0),
            solo,
        )
        assert CLI.main(["mmlu", "--model", str(model), "--tokens", str(solo), "--ngram-rows", str(tmp_path / "rows.pt"),
                         "--report", str(tmp_path / "solo.json"), "--device", "cpu", "--no-noise-floor"]) == 0
        solo_preds.append(json.loads((tmp_path / "solo.json").read_text())["per_item"]["pred"]["bf16-ref"][0])
    assert solo_preds == out["per_item"]["pred"]["bf16-ref"]

    # Shard reports merge back to the whole run's numbers.
    halves = []
    for k, part in enumerate((slice(0, 3), slice(3, 6))):
        item = out["per_item"]
        half = dict(out, per_item={
            key: ({lab: vals[part] for lab, vals in value.items()} if isinstance(value, dict) else value[part])
            for key, value in item.items()
        })
        (tmp_path / f"half{k}.json").write_text(json.dumps(half))
        halves.append(str(tmp_path / f"half{k}.json"))
    assert CLI.main(["mmlu-merge", "--reports", *halves, "--out", str(tmp_path / "merged.json")]) == 0
    merged = json.loads((tmp_path / "merged.json").read_text())
    assert merged["shards"] == 2 and merged["items"] == 6
    assert merged["streams"]["bf16-ref"]["accuracy"] == out["streams"]["bf16-ref"]["accuracy"]
    assert merged["streams"]["bf16-nondet"]["mean_kl_vs_ref"] == pytest.approx(out["streams"]["bf16-nondet"]["mean_kl_vs_ref"])


def test_qwen4_ptq_evaluate_reports_noise_floor_and_deterministic_reference(tmp_path):
    """`qwen4-ptq.py evaluate` on the tiny model (CPU, an empty ternary directory, so the
    configured stream equals the reference): the new report keys exist and the old ones stay."""

    import torch

    model = tmp_path / "tiny"
    config = tiny_qwen4(model)
    torch.manual_seed(2)
    ids = torch.randint(0, config.vocab_size, (4, 24), dtype=torch.int32)
    torch.save(dict(input_ids=ids, sources=["wiki", "wiki", "blend", "blend"]), tmp_path / "eval.pt")
    torch.save({}, tmp_path / "rows.pt")
    (tmp_path / "empty-ternary").mkdir()
    spec = importlib.util.spec_from_file_location("qwen4_ptq_cli", SCRIPTS / "qwen4-ptq.py")
    ptq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ptq)
    report = tmp_path / "evaluate.json"
    ptq.main(["evaluate", "--model", str(model), "--tokens", str(tmp_path / "eval.pt"), "--ngram-rows", str(tmp_path / "rows.pt"),
              "--ternary", str(tmp_path / "empty-ternary"), "--label", "same", "--report", str(report), "--device", "cpu",
              "--chunk", "2"])
    out = json.loads(report.read_text())
    assert {"model", "evaluation_tokens", "sequence_length", "configs", "per_layer", "seconds"} <= set(out)
    assert out["deterministic_reference"] is True and out["logits_dtype"] == "float32"
    overall = out["configs"]["same"]["overall"]
    assert {"mean_kl_bf16_to_ternary", "top1_agreement", "perplexity_bf16", "perplexity_ternary"} <= set(overall)
    assert overall["mean_kl_bf16_to_ternary"] < 1e-9
    floor = out["noise_floor"]
    assert floor["label"] == "bf16-nondet" and floor["overall"]["tokens"] == overall["tokens"]
    assert "noise_floor" in out["per_layer"][0]
    # Turning both off restores the old shape.
    ptq.main(["evaluate", "--model", str(model), "--tokens", str(tmp_path / "eval.pt"), "--ngram-rows", str(tmp_path / "rows.pt"),
              "--ternary", str(tmp_path / "empty-ternary"), "--report", str(report), "--device", "cpu", "--chunk", "2",
              "--no-deterministic", "--no-noise-floor"])
    plain = json.loads(report.read_text())
    assert plain["noise_floor"] is None and plain["deterministic_reference"] is False
    assert "noise_floor" not in plain["per_layer"][0]
