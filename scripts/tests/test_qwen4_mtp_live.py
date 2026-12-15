"""The optional MTP integration dependencies are not required on CPU-only CI."""

import struct
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_forced_hc_hash_includes_exact_float_bits(monkeypatch):
    torch = pytest.importorskip("torch")
    blake3 = pytest.importorskip("blake3")
    pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import qwen4_mtp_live as live

    row = torch.tensor([1.25, -0.0] * 4096, dtype=torch.float32)
    digest = blake3.blake3(struct.pack("<ff", 1.25, -0.0) * 4096).hexdigest()
    trace = {"tokens": [3, 5], "id": "sample", "hc": [digest], "prompt": 1}
    monkeypatch.setattr(live.ref, "traces", lambda _: [trace])

    class Checked(Exception):
        pass

    class Target:
        def ask(self, op, **kwargs):
            if op == "serial_step":
                raise Checked
            return {"h": [row], "tokens": [5]}

    with pytest.raises(Checked):
        live.check_target(Target(), SimpleNamespace(trace=None))
    row[1] = 0.0
    with pytest.raises(ValueError, match="forced state differs"):
        live.check_target(Target(), SimpleNamespace(trace=None))
