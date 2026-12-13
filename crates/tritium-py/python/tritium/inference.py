"""Local text inference without a Torch dependency."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from importlib import metadata
import json
import os
from pathlib import Path
from queue import Full, Queue
from shutil import disk_usage
from threading import Event, Thread

from . import _tritium


@dataclass(frozen=True)
class GenerationResult:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_seconds: float
    first_token_seconds: float | None


@dataclass(frozen=True)
class Chunk:
    text: str
    result: GenerationResult | None = None


def devices():
    """Return backend names compiled into this installation."""
    return _tritium.compiled_backends()


def list_models():
    """List the same local aliases as tritium list."""
    return _tritium._list_models()


def doctor():
    """Inspect installation conflicts without importing optional frameworks."""
    versions = {}
    for name in ("pytritium", "tritium", "tritium-torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    cache = Path(os.environ.get("TRITIUM_MODEL_DIR", os.environ.get(
        "TRITIUM_MODEL_CACHE", "~/.cache/tritium-models"))).expanduser().absolute()
    parent = next(p for p in (cache, *cache.parents) if p.exists())
    return dict(distributions=versions, conflict=len(versions) > 1, cache=str(cache),
                available_bytes=disk_usage(parent).free,
                compiled_backends=devices(), registered_models=list_models())


class Artifact(AbstractContextManager):
    """A local checkpoint inspected without allocating GPU weights."""

    def __init__(self, path):
        self._artifact = _tritium._Artifact(path)

    def info(self):
        return json.loads(self._artifact.info())

    def verify(self, expected=None):
        """Hash all checkpoint assets and optionally compare a trusted digest."""
        return self._artifact.verify(expected)

    def load(self, *, device="auto", context_length=None, execution="auto"):
        """Transfer this handle to an executable model."""
        info = self.info()
        return Model(self._artifact.load(device, context_length, execution), info)

    def close(self):
        self._artifact.close()

    def __exit__(self, *exc):
        self.close()


def open(path):
    """Inspect a local path or registered alias."""
    return Artifact(path)


def load(path, *, device="auto", context_length=None, execution="auto"):
    """Open a local model and its tokenizer, ready for text generation."""
    with open(path) as artifact:
        return artifact.load(device=device, context_length=context_length, execution=execution)


class Model(AbstractContextManager):
    def __init__(self, native, info):
        self._native = native
        self._info = info

    def info(self):
        return self._info.copy()

    def close(self):
        self._native.close()

    def __exit__(self, *exc):
        self.close()

    def chat(self, *, system=None):
        return Session(self, system)

    def generate(self, prompt, *, max_tokens=256):
        return self.chat().send(prompt, max_tokens=max_tokens)

    def stream(self, prompt, *, max_tokens=256):
        """Yield text deltas and a final empty chunk carrying the result."""
        return self.chat().stream(prompt, max_tokens=max_tokens)


class Session:
    def __init__(self, model, system):
        self.model = model
        self._conversation = model._native.session(system)

    def _request(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("expected a non-empty prompt")
        return self._conversation

    def _respond(self, conversation, prompt, max_tokens, publish=None, cancelled=None):
        value, history = conversation.respond(
            self.model._native, prompt, max_tokens, publish, cancelled
        )
        return GenerationResult(**json.loads(value)), history

    def _commit(self, previous, result, history):
        if self._conversation is not previous:
            raise RuntimeError("conversation changed during generation")
        self._conversation = history
        return result

    def send(self, prompt, *, max_tokens=256):
        previous = self._request(prompt)
        return self._commit(previous, *self._respond(previous, prompt, max_tokens))

    def stream(self, prompt, *, max_tokens=256):
        previous = self._request(prompt)
        events = Queue(maxsize=8)
        cancelled = Event()

        def publish(item):
            while not cancelled.is_set():
                try:
                    events.put(item, timeout=0.05)
                    return True
                except Full:
                    continue
            return False

        def produce():
            try:
                publish(self._respond(previous, prompt, max_tokens, publish, cancelled.is_set))
            except BaseException as error:
                publish(error)

        worker = Thread(target=produce, daemon=True)
        worker.start()
        try:
            while True:
                item = events.get()
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, tuple):
                    yield Chunk("", self._commit(previous, *item))
                    return
                yield Chunk(item)
        finally:
            cancelled.set()
            worker.join()
