"""Check compact KV kernels against the resident FP32 launch signatures."""

import sys
from pathlib import Path

import launch_abi


def validate(path, target):
    expected = {}
    for module, name in (
        ("qwen4", "q35_attn_prep"),
        ("qwen4", "q35_attn_prep_rows"),
        ("qwen4_resident", "q4r_qsa_attention_rows"),
    ):
        fields = launch_abi.signatures(module)[name]
        expected[name] = [
            (
                key,
                kind.replace("f32", "u16")
                if key in {"kc", "vc", "key_cache", "value_cache"}
                else kind,
            )
            for key, kind in fields
        ]
    if launch_abi.signatures("qsa_half") != expected:
        raise ValueError("QSA KV launch drift")
    return launch_abi.verify_module("qsa_half", path.read_text(), target)


if __name__ == "__main__":
    print(validate(Path(sys.argv[1]), sys.argv[2]), "QSA FP16 launches")
