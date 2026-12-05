"""Library for the Qwen4-35B-A3B task benchmark (``scripts/qwen4-task-bench.py``).

Everything here is CPU-only and imports no torch: dataset loading and the prompt
builders for MMLU, GSM8K, HumanEval and the chat sanity set, answer extraction and
scoring, the HumanEval sandbox, the llama.cpp ``llama-server`` client, and the
JSONL contract with the resident Rust executor example
(``crates/tritium-nn/examples/qwen4_generate_jsonl.rs``).

Downloaded datasets are untrusted data: they are only read with pyarrow, and the
only code that ever runs from them is the HumanEval candidate plus its tests, inside
:func:`run_sandboxed`.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

DATA_DIR = Path("/mnt/2tb/datasets/qwen4-bench")
MODEL_DIR = Path("/mnt/2tb/models/qwen4-35b-a3b")
TOKENIZER_DIR = MODEL_DIR / "tokenizer-compat"
#: ``<|im_end|>`` and ``<|endoftext|>``: the generation_config eos ids.
STOP_IDS = (248046, 248044)
PAD_ID = 248044

HF = "https://huggingface.co/datasets"
DATASET_FILES = {
    "mmlu/test.parquet": f"{HF}/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet",
    "mmlu/dev.parquet": f"{HF}/cais/mmlu/resolve/main/all/dev-00000-of-00001.parquet",
    "gsm8k/test.parquet": f"{HF}/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
    "humaneval/test.parquet": f"{HF}/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet",
}


# ---------------------------------------------------------------------------
# Environment


def use_pure_python_tritium() -> None:
    """Make ``tritium.torch.*`` importable without the compiled ``tritium._tritium`` extension
    (the venv used for the Qwen4 PTQ work has none): stub the two package modules and point
    them at the source tree, as the error-floor evaluator does. A real install wins."""

    import types

    try:
        import tritium.torch  # noqa: F401
        return
    except ImportError:
        pass
    root = Path(__file__).resolve().parents[1] / "crates" / "tritium-py" / "python" / "tritium"
    for name, path in (("tritium", root), ("tritium.torch", root / "torch")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


# ---------------------------------------------------------------------------
# Datasets


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_datasets(directory: Path = DATA_DIR, timeout: float = 120.0) -> Dict[str, str]:
    """Download the official parquet files (no credentials) and write ``SHA256SUMS``."""

    sums = {}
    for name, url in DATASET_FILES.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_suffix(".partial")
            with urllib.request.urlopen(url, timeout=timeout) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out)
            partial.rename(target)
        sums[name] = sha256_file(target)
    (directory / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())))
    return sums


def verify_datasets(directory: Path = DATA_DIR) -> None:
    manifest = directory / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        digest, name = line.split(None, 1)
        if sha256_file(directory / name.strip()) != digest:
            raise ValueError(f"{name} does not match {manifest}")


def read_parquet(path: Path) -> List[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(str(path)).to_pylist()


# ---------------------------------------------------------------------------
# MMLU (log-likelihood of the answer letter)

LETTERS = "ABCD"


def _mmlu_block(row: dict, answer: bool) -> str:
    text = row["question"].strip() + "\n"
    for letter, choice in zip(LETTERS, row["choices"]):
        text += f"{letter}. {choice}\n"
    text += "Answer:"
    if answer:
        text += f" {LETTERS[int(row['answer'])]}\n\n"
    return text


def mmlu_items(
    data_dir: Path = DATA_DIR,
    *,
    subjects: Optional[Sequence[str]] = None,
    per_subject: Optional[int] = None,
    shots: int = 0,
    seed: int = 0,
) -> List[dict]:
    """``{id, subject, prompt, gold}`` items in the standard MMLU format.

    The prompt ends in ``Answer:`` and the model is scored on the next-token logits of
    `` A`` .. `` D``. ``per_subject`` keeps a seeded random subset of each subject's test
    questions (stable across runs and configs); ``shots`` prepends that many ``dev``
    examples of the same subject (MMLU has 5).
    """

    test = read_parquet(data_dir / "mmlu" / "test.parquet")
    dev = read_parquet(data_dir / "mmlu" / "dev.parquet") if shots else []
    if shots > 5:
        raise ValueError("MMLU has 5 dev examples per subject")
    by_subject: Dict[str, List[dict]] = {}
    for index, row in enumerate(test):
        by_subject.setdefault(row["subject"], []).append(dict(row, index=index))
    unknown = set(subjects or ()) - set(by_subject)
    if unknown:
        raise ValueError(f"unknown MMLU subjects {sorted(unknown)}")
    items = []
    for subject in sorted(by_subject):
        if subjects and subject not in subjects:
            continue
        rows = by_subject[subject]
        if per_subject is not None and len(rows) > per_subject:
            rows = random.Random(f"{seed}/{subject}").sample(rows, per_subject)
            rows.sort(key=lambda r: r["index"])
        header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        shot_text = "".join(_mmlu_block(r, True) for r in [d for d in dev if d["subject"] == subject][:shots])
        for row in rows:
            items.append(
                dict(
                    id=f"mmlu/{subject}/{row['index']}",
                    subject=subject,
                    prompt=header + shot_text + _mmlu_block(row, False),
                    gold=int(row["answer"]),
                )
            )
    return items


def pack_by_length(lengths: Sequence[int], max_tokens: int, max_sequences: int) -> List[List[int]]:
    """Group item indices (sorted by length) into chunks of at most ``max_tokens`` padded
    tokens and ``max_sequences`` sequences; each chunk pads to its longest member."""

    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    chunks: List[List[int]] = []
    current: List[int] = []
    for index in order:
        width = lengths[index]  # sorted ascending: the new item is the longest
        if current and (len(current) + 1 > max_sequences or (len(current) + 1) * width > max_tokens):
            chunks.append(current)
            current = []
        current.append(index)
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# KL and agreement at one position (used by the MMLU stream; torch-free helpers
# live in the CLI, this is the pure-python part)


def choice_accuracy(predictions: Sequence[int], gold: Sequence[int]) -> float:
    return sum(int(p == g) for p, g in zip(predictions, gold)) / max(len(gold), 1)


def standard_error(accuracy: float, n: int) -> float:
    return math.sqrt(accuracy * (1 - accuracy) / n) if n else float("nan")


# ---------------------------------------------------------------------------
# Generation tasks


GSM8K_INSTRUCTION = (
    "\n\nSolve this step by step. After your reasoning, write the final answer on its own last "
    'line in the form "#### <number>" (digits only, no units).'
)
HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function, including its "
    "signature, in a single ```python code block, and nothing else.\n\n```python\n{prompt}```"
)


def gsm8k_tasks(data_dir: Path = DATA_DIR, *, limit: Optional[int] = 250, max_new_tokens: int = 512) -> List[dict]:
    rows = read_parquet(data_dir / "gsm8k" / "test.parquet")
    if limit is not None:
        rows = rows[:limit]
    tasks = []
    for index, row in enumerate(rows):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        tasks.append(
            dict(
                id=f"gsm8k/{index}",
                messages=[dict(role="user", content=row["question"].strip() + GSM8K_INSTRUCTION)],
                max_new_tokens=max_new_tokens,
                meta=dict(gold=gold),
            )
        )
    return tasks


def humaneval_tasks(data_dir: Path = DATA_DIR, *, limit: Optional[int] = None, max_new_tokens: int = 768) -> List[dict]:
    rows = read_parquet(data_dir / "humaneval" / "test.parquet")
    if limit is not None:
        rows = rows[:limit]
    return [
        dict(
            id=row["task_id"],
            messages=[dict(role="user", content=HUMANEVAL_INSTRUCTION.format(prompt=row["prompt"]))],
            max_new_tokens=max_new_tokens,
            meta=dict(prompt=row["prompt"], test=row["test"], entry_point=row["entry_point"]),
        )
        for row in rows
    ]


def chat_tasks(path: Path, *, limit: Optional[int] = None) -> List[dict]:
    tasks = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tasks.append(
            dict(
                id=f"chat/{row['id']}",
                messages=row["messages"],
                max_new_tokens=int(row.get("max_new_tokens", 384)),
                meta=dict(checks=row.get("checks", {})),
            )
        )
    return tasks[:limit] if limit is not None else tasks


def render_prompt_ids(tokenizer, messages: list, reasoning_effort: str = "off") -> List[int]:
    """Chat-template the conversation with the HF tokenizer from the bf16 model directory."""

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
    )
    return list(tokenizer.encode(text, add_special_tokens=False))


def to_generation_requests(tokenizer, tasks: Sequence[dict], reasoning_effort: str = "off") -> List[dict]:
    return [
        dict(
            id=task["id"],
            prompt_ids=render_prompt_ids(tokenizer, task["messages"], reasoning_effort),
            max_new_tokens=task["max_new_tokens"],
            stop_ids=list(STOP_IDS),
        )
        for task in tasks
    ]


# ---------------------------------------------------------------------------
# Output post-processing and scoring

_SPECIAL = re.compile(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>")


def clean_output(text: str) -> str:
    """Drop any reasoning (everything up to the last ``</think>``) and end tokens."""

    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return _SPECIAL.sub("", text.replace("<think>", "")).strip()


_NUMBER = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"


def extract_number(text: str) -> Optional[str]:
    """Final number of a GSM8K answer: after ``####``, else ``\\boxed{}``, else the last number."""

    for pattern in (r"####\s*(" + _NUMBER + ")", r"\\boxed\{\s*(" + _NUMBER + r")\s*\}"):
        found = re.findall(pattern, text)
        if found:
            return _normalize_number(found[-1])
    found = re.findall(_NUMBER, text)
    return _normalize_number(found[-1]) if found else None


def _normalize_number(raw: str) -> Optional[str]:
    cleaned = raw.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return format(value.normalize(), "f")


def numbers_equal(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return False
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False


def score_gsm8k(task: dict, output: dict) -> dict:
    text = clean_output(output.get("output_text", ""))
    predicted = extract_number(text)
    return dict(correct=numbers_equal(predicted, extract_number(task["meta"]["gold"])), predicted=predicted)


_FENCE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.S | re.I)


def extract_code(text: str, entry_point: str) -> str:
    """The candidate function from a chat reply: the code block defining the entry point
    (else the last code block, else the text, which may be an unfenced function body)."""

    text = clean_output(text)
    blocks = _FENCE.findall(text)
    if not blocks and "```" in text:  # unterminated fence (budget ran out)
        blocks = [text.split("```", 1)[1].split("\n", 1)[-1]]
    if not blocks:
        return text
    for block in blocks:
        if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", block):
            return block
    return blocks[-1]


def humaneval_program(task: dict, code: str) -> str:
    """The prompt (imports, helpers, the stub) followed by the candidate, then the tests.

    A candidate that defines the entry point redefines the stub; a bare body is appended
    under the stub (indented if it is not already).
    """

    meta = task["meta"]
    prompt, entry = meta["prompt"], meta["entry_point"]
    if re.search(rf"def\s+{re.escape(entry)}\s*\(", code):
        body = code
    else:
        lines = code.splitlines()
        body = "\n".join(("    " + l if l.strip() and not l.startswith((" ", "\t")) else l) for l in lines)
    return f"{prompt.rstrip()}\n    pass\n\n\n{body}\n\n\n{meta['test']}\n\ncheck({entry})\n"


def score_humaneval(task: dict, output: dict, *, timeout: float = 10.0) -> dict:
    code = extract_code(output.get("output_text", ""), task["meta"]["entry_point"])
    result = run_sandboxed(humaneval_program(task, code), timeout=timeout)
    return dict(correct=result["status"] == "passed", **{k: result[k] for k in ("status", "isolation", "stderr_tail")})


def repetition_loop(text: str) -> bool:
    """True when the reply ends in a repeating block (>= 4 repeats spanning >= 12 words),
    or is extremely compressible (zlib ratio < 0.08 beyond 600 characters)."""

    words = text.split()
    for period in range(1, 61):
        if len(words) < period * 4:
            break
        block = words[-period:]
        repeats = 1
        while len(words) >= period * (repeats + 1) and words[-period * (repeats + 1) : -period * repeats] == block:
            repeats += 1
        if repeats >= 4 and repeats * period >= 12:
            return True
    raw = text.encode()
    return len(raw) > 600 and len(zlib.compress(raw)) / len(raw) < 0.08


def score_chat(task: dict, output: dict) -> dict:
    """Automatic checks: the reply terminated with an end token, is not a repetition loop,
    and satisfies the task's ``checks`` (``contains_all``, ``contains_any``, ``not_contains``,
    ``regex``, ``min_words``, ``max_words``; matching is case-insensitive)."""

    text = clean_output(output.get("output_text", ""))
    low = text.lower()
    checks = task["meta"].get("checks", {})
    failed = []
    if output.get("finish") != "stop":
        failed.append("terminated")
    if repetition_loop(text):
        failed.append("no_loop")
    if not text:
        failed.append("non_empty")
    for needle in checks.get("contains_all", []):
        if needle.lower() not in low:
            failed.append(f"contains_all:{needle}")
    any_of = checks.get("contains_any")
    if any_of and not any(n.lower() in low for n in any_of):
        failed.append("contains_any:" + "|".join(any_of))
    for needle in checks.get("not_contains", []):
        if needle.lower() in low:
            failed.append(f"not_contains:{needle}")
    for pattern in checks.get("regex", []):
        if not re.search(pattern, text, re.I | re.S):
            failed.append(f"regex:{pattern}")
    words = len(text.split())
    if "min_words" in checks and words < checks["min_words"]:
        failed.append("min_words")
    if "max_words" in checks and words > checks["max_words"]:
        failed.append("max_words")
    return dict(correct=not failed, failed=failed, words=words)


SCORERS: Dict[str, Callable[..., dict]] = {"gsm8k": score_gsm8k, "humaneval": score_humaneval, "chat": score_chat}


def summarize_samples(samples: Sequence[dict]) -> dict:
    n = len(samples)
    correct = sum(1 for s in samples if s["correct"])
    accuracy = correct / n if n else float("nan")
    out = dict(
        n=n,
        correct=correct,
        accuracy=accuracy,
        standard_error=standard_error(accuracy, n),
        finish={k: sum(1 for s in samples if s.get("finish") == k) for k in sorted({s.get("finish") for s in samples} - {None})},
        generated_tokens=sum(s.get("generated_tokens", 0) for s in samples),
    )
    return out


# ---------------------------------------------------------------------------
# HumanEval sandbox


def _task_count() -> int:
    """Threads and processes on the machine (``/proc/loadavg``): an upper bound on this
    user's count, which is what ``RLIMIT_NPROC`` compares against (it counts threads)."""

    try:
        return int(Path("/proc/loadavg").read_text().split()[3].split("/")[1])
    except (OSError, ValueError, IndexError):
        return 4096


def sandbox_mode() -> str:
    """The strongest isolation available here: ``bwrap`` (all namespaces, no network, a
    read-only minimal root), ``unshare`` (user+net namespaces: no network, but the
    filesystem is visible), else ``rlimits`` (no network isolation)."""

    forced = os.environ.get("QWEN4_BENCH_SANDBOX")
    if forced:
        return forced
    probes = {
        "bwrap": ["bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                  "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64", "/usr/bin/true"],
        "unshare": ["unshare", "-rn", "true"],
    }
    for mode, command in probes.items():
        if shutil.which(command[0]) is None:
            continue
        try:
            if subprocess.run(command, capture_output=True, timeout=10).returncode == 0:
                return mode
        except (OSError, subprocess.TimeoutExpired):
            continue
    return "rlimits"


def _python_for_sandbox() -> str:
    for candidate in ("/usr/bin/python3", shutil.which("python3"), sys.executable):
        if candidate and os.path.exists(candidate):
            return candidate
    raise RuntimeError("no python interpreter found")


def _read_tail(path: Path, limit: int = 2000) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - limit))
            return handle.read().decode(errors="replace")
    except OSError:
        return ""


def run_sandboxed(
    code: str,
    *,
    timeout: float = 10.0,
    memory_mb: int = 2048,
    file_mb: int = 16,
    extra_processes: int = 128,
    mode: Optional[str] = None,
) -> dict:
    """Run ``code`` with ``python -I`` in a fresh temp directory and report how it ended.

    Limits: wall-clock ``timeout`` (the whole process group is killed), CPU seconds,
    address space ``memory_mb``, written file size ``file_mb``, and ``RLIMIT_NPROC`` set
    to the machine's current task count plus ``extra_processes`` (a fork bomb stops
    there; the limit applies to the candidate's tree only). With ``bwrap`` the candidate
    sees only a read-only ``/usr``, a tmpfs ``/tmp`` and its working directory, in new
    pid, ipc, uts, net and user namespaces, and is killed with its parent.

    A candidate passes when it exits 0 *and* prints a per-run random nonce after the
    last statement (so an early ``sys.exit(0)`` does not count).
    Status is ``passed``, ``failed`` (non-zero exit or missing nonce), ``timeout`` or ``error``.
    """

    mode = mode or sandbox_mode()
    nonce = hashlib.sha256(os.urandom(16)).hexdigest()
    program = code + f"\n\nprint({nonce!r})\n"
    python = _python_for_sandbox()
    cpu_seconds = max(1, int(math.ceil(timeout)) + 1)
    nproc_limit = _task_count() + extra_processes

    def limits() -> None:
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb << 20, file_mb << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc_limit, nproc_limit))

    with tempfile.TemporaryDirectory(prefix="qwen4-sandbox-") as work_name:
        work = Path(work_name)
        (work / "candidate.py").write_text(program)
        if mode == "bwrap":
            interpreter_roots = []
            real = os.path.realpath(python)
            if not real.startswith("/usr/"):
                interpreter_roots = ["--ro-bind", str(Path(real).parents[1]), str(Path(real).parents[1])]
            command = [
                "bwrap", "--unshare-all", "--die-with-parent",
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
                *interpreter_roots,
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--bind", str(work), "/work", "--chdir", "/work",
                "--clearenv", "--setenv", "HOME", "/work", "--setenv", "PATH", "/usr/bin",
                python, "-I", "-B", "/work/candidate.py",
            ]
        elif mode == "unshare":
            command = ["unshare", "-rn", python, "-I", "-B", str(work / "candidate.py")]
        else:
            command = [python, "-I", "-B", str(work / "candidate.py")]
        out_path, err_path = work / "stdout.txt", work / "stderr.txt"
        result = dict(isolation=mode, status="error", returncode=None, stderr_tail="", seconds=0.0)
        started = time.perf_counter()
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            try:
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd=work,
                    preexec_fn=limits, env={"PATH": "/usr/bin", "HOME": str(work)},
                )
            except OSError as error:
                result["stderr_tail"] = f"could not start: {error}"
                return result
            try:
                process.wait(timeout=timeout)
                result["returncode"] = process.returncode
            except subprocess.TimeoutExpired:
                result["status"] = "timeout"
            finally:
                # The session leader's group holds everything it spawned (bwrap's pid
                # namespace dies with it).
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()
        result["seconds"] = round(time.perf_counter() - started, 3)
        result["stderr_tail"] = _read_tail(err_path)
        if result["status"] == "timeout":
            return result
        stdout_tail = _read_tail(out_path, 4096)
        if result["returncode"] == 0 and nonce in stdout_tail:
            result["status"] = "passed"
        else:
            result["status"] = "failed"
        return result


# ---------------------------------------------------------------------------
# JSONL helpers


def read_jsonl(path: Path) -> List[dict]:
    """All complete lines (a torn last line from an interrupted run is ignored)."""

    rows = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def append_jsonl(path: Path, row: dict, lock: Optional[threading.Lock] = None) -> None:
    line = json.dumps(row) + "\n"
    if lock:
        with lock:
            with open(path, "a") as handle:
                handle.write(line)
    else:
        with open(path, "a") as handle:
            handle.write(line)


# ---------------------------------------------------------------------------
# Backends


def decode_rust_outputs(raw: Path, outputs: Path, tokenizer) -> int:
    """Turn the Rust example's ``{id, output_ids, finish}`` lines into ``outputs`` lines with
    ``output_text`` (ids -> text with special tokens kept, so ``clean_output`` can split a
    ``</think>``). Rewritten from scratch each time, so it is idempotent."""

    rows = []
    for row in read_jsonl(raw):
        ids = [i for i in row["output_ids"] if i not in STOP_IDS]
        rows.append(
            dict(
                id=row["id"],
                output_text=tokenizer.decode(ids, skip_special_tokens=False),
                finish=row["finish"],
                generated_tokens=len(row["output_ids"]),
                prompt_tokens=row.get("prompt_tokens"),
                seconds=row.get("seconds"),
                **({"error": row["error"]} if "error" in row else {}),
            )
        )
    write_jsonl(outputs, rows)
    return len(rows)


def run_rust_backend(
    binary: Path,
    checkpoint: Path,
    requests: Path,
    raw: Path,
    *,
    max_context: int,
    ple: str,
    ple_gguf: Optional[Path],
    ple_int8: Optional[Path] = None,
    log: Optional[Path] = None,
    timeout: Optional[float] = None,
) -> int:
    """Run the resident-executor example (resumes from ``raw``). Needs the GPU."""

    command = [str(binary), "--checkpoint", str(checkpoint), "--input", str(requests), "--output", str(raw),
               "--max-context", str(max_context), "--ple", ple]
    if ple_gguf is not None:
        command += ["--ple-gguf", str(ple_gguf)]
    if ple_int8 is not None:
        command += ["--ple-int8", str(ple_int8)]
    with open(log or os.devnull, "ab") as handle:
        return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout).returncode


class LlamaServer:
    """A ``llama-server`` child process (needs the GPU) or a connection to a running one."""

    def __init__(self, url: Optional[str] = None, *, binary: Optional[Path] = None, model: Optional[Path] = None,
                 args: Sequence[str] = (), port: int = 18080, log: Optional[Path] = None,
                 start_timeout: float = 3600.0) -> None:
        self.process: Optional[subprocess.Popen] = None
        self.url = url
        if url is None:
            if binary is None or model is None:
                raise ValueError("give --llama-url, or --llama-server-bin and --gguf")
            self.url = f"http://127.0.0.1:{port}"
            self._log = open(log or os.devnull, "ab")
            self.process = subprocess.Popen(
                [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), *args],
                stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        self.wait_ready(start_timeout)

    def wait_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2)
        raise TimeoutError("llama-server did not become ready")

    def complete(self, request: dict, *, timeout: float = 3600.0) -> dict:
        """Greedy completion of ``request['prompt_ids']`` -> an ``outputs`` line."""

        body = json.dumps(
            dict(prompt=request["prompt_ids"], n_predict=request["max_new_tokens"], temperature=0.0, top_k=1,
                 seed=0, cache_prompt=False, return_tokens=True, stream=False)
        ).encode()
        http = urllib.request.Request(self.url + "/completion", data=body, headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(http, timeout=timeout) as response:
            reply = json.loads(response.read())
        stop_type = reply.get("stop_type")
        tokens = reply.get("tokens")
        generated = reply.get("tokens_predicted", len(tokens) if tokens is not None else None)
        # ``stop_type`` is "eos" (an end-of-generation token), "limit" or "word".
        finish = "stop" if stop_type in ("eos", "word") or (
            reply.get("stopped_eos") and not reply.get("stopped_limit")) else "length"
        return dict(
            id=request["id"],
            output_text=reply.get("content", ""),
            finish=finish,
            generated_tokens=generated,
            prompt_tokens=reply.get("tokens_evaluated", len(request["prompt_ids"])),
            seconds=round(time.perf_counter() - started, 3),
        )

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except OSError:
                    pass


def run_llama_backend(server: LlamaServer, requests: Sequence[dict], outputs: Path, *, concurrency: int = 1,
                      log: Callable[[str], None] = print) -> int:
    """Complete every request whose id is not in ``outputs`` yet; appends as each finishes."""

    done = {row["id"] for row in read_jsonl(outputs)}
    pending = [r for r in requests if r["id"] not in done]
    lock = threading.Lock()
    finished = 0

    def one(request: dict) -> None:
        nonlocal finished
        try:
            row = server.complete(request)
        except Exception as error:  # noqa: BLE001 - recorded per sample, the run goes on
            row = dict(id=request["id"], output_text="", finish="error", generated_tokens=0, error=str(error))
        append_jsonl(outputs, row, lock)
        with lock:
            finished += 1
            log(f"[{finished}/{len(pending)}] {row['id']} {row.get('generated_tokens')} tokens ({row['finish']})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(one, pending))
    return len(pending)


def estimate_seconds(requests: Sequence[dict], *, prefill_tps: float, decode_tps: float, load_seconds: float = 0.0) -> dict:
    """Upper-bound generation time: prefill at ``prefill_tps`` and every request decoding its
    full ``max_new_tokens`` at ``decode_tps`` (most stop earlier)."""

    prompt = sum(len(r["prompt_ids"]) for r in requests)
    new = sum(r["max_new_tokens"] for r in requests)
    return dict(
        requests=len(requests), prompt_tokens=prompt, max_new_tokens=new,
        seconds_upper_bound=load_seconds + prompt / prefill_tps + new / decode_tps,
    )
