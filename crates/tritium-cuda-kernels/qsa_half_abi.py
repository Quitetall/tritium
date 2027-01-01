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
    expected["q4r_qsa_stage"] = [
        ("keys", "*const u16"),
        ("values", "*const u16"),
        ("ctrl", "*const i32"),
        ("selected", "*const i32"),
        ("packed_keys", "*mut u16"),
        ("packed_values", "*mut u16"),
        ("width", "i32"),
        ("ratio", "i32"),
        ("budget", "i32"),
        ("stride", "i32"),
    ]
    dense = launch_abi.signatures("qwen4")
    expected["draft_attention"] = dense["q35_attention"]
    expected["draft_prep_rows"] = dense["q35_attn_prep_rows"]
    expected["shared_down_mix"] = [
        ("codes", "*const i8"),
        ("scales", "*const u16"),
        ("act", "*const f32"),
        ("routed", "*const f32"),
        ("weights", "*const f32"),
        ("router", "*const f32"),
        ("out", "*mut f32"),
        ("width", "u32"),
        ("top", "u32"),
        ("experts", "u32"),
    ]
    expected["feedback"] = [
        ("emb", "*const u16"), ("table", "*const u8"), ("meta", "*const i64"),
        ("token", "*const u32"), ("state", "*mut u32"), ("ids", "*mut u32"),
        ("ctrl", "*mut i32"), ("input", "*mut f32"),
    ]
    expected["hc_four"] = dense["q4r_hc_up"]
    screen = launch_abi.signatures("qwen4_screen")
    for name in ("pack", "bounds"):
        expected["tight_" + name] = screen["q4s_" + name]
    expected["tight_norms"] = [("x", "*const f32"), ("norms", "*mut f32")]
    expected["tight_once"] = screen["q4s_bounds"]
    expected["tight_partial"] = screen["q4s_cutoff"]
    expected["delta_pair"] = dense["q4r_gemv_q8_warp"]
    expected["hc_pair"] = dense["q4r_hc_down"]
    expected["int_pack"] = screen["q4s_pack"]
    expected["int_input"] = [("x", "*const f32"), ("stats", "*mut f32")]
    expected["int_bounds"] = [("_x" if k == "x" else k, v) for k, v in screen["q4s_bounds"]]
    expected["delta_qkv_z"] = [
        ("w", "*const i8"), ("s", "*const u16"), ("z", "*const i8"),
        ("t", "*const u16"), ("x", "*const f32"), ("a", "*mut f32"),
        ("b", "*mut f32"), ("split", "u32"), ("total", "u32"),
    ]
    expected["p2_stage"] = dense["salt_v2_stream_f32_experts"]
    if launch_abi.signatures("qsa_half") != expected:
        raise ValueError("QSA KV launch drift")
    return launch_abi.verify_module("qsa_half", path.read_text(), target)


if __name__ == "__main__":
    print(validate(Path(sys.argv[1]), sys.argv[2]), "QSA FP16 launches")
