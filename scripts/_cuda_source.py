"""Detect CUDA C++ in checkout files, crate members and wheel payloads."""

import re
from typing import BinaryIO

# HIP shares device attributes and launch syntax. The two ROCm sources
# can use these, but CUDA headers and compiler calls remain forbidden.
DEVICE_CODE = re.compile(
    rb"__(?:global|device|constant|launch_bounds)__\b"
    rb"|\b__shared__\s+\w+\s+\w+\s*\["
    rb"|<<<[^<>\n]+>>>\s*\("
)
CUDA_ONLY = re.compile(
    rb"\b__(?:CUDACC|CUDA_ARCH)__\b"
    rb"|\b(?:nvrtc(?:Create|Compile)Program|cudaLaunchKernel|(?:compile_ptx|compile_ptx_with_opts))\s*\("
    rb"|\bnvrtcProgram\s+\w+|\bnvrtc\s*::\s*(?:compile_ptx|compile_ptx_with_opts)\b"
    rb"|#\s*include\s*[\"<](?:cuda(?:_\w+)?|cooperative_groups|nvrtc)\.h"
)
# Look for actual compiler invocations and build rules, not historical
# mentions of a tool, presence checks or the driver's Rust Ptx wrapper.
CUDA_BUILD = re.compile(
    rb"""\b(?:Command::new|subprocess\.(?:run|call|Popen|check_call|check_output))\s*\(\s*\[?\s*["'](?:[^"'\n]*/)?nvcc(?:\.exe)?["']"""
    rb"|\.\s*cuda\s*\(\s*true\s*\)"
    rb"|\b(?i:enable_language)\s*\(\s*CUDA\b"
    rb"|\b(?i:project)\s*\(\s*[^\s()]+\s+[^()]*\bCUDA\b"
    rb"""|(?:^|&&|[;|])[ \t]*(?:(?:RUN|exec)[ \t]+)*["']?(?:[^\s;"'|&]*/)?"""
    rb"""(?:nvcc(?:\.exe)?["']?(?=[ \t\r]|$)|clang(?:\+\+)?[ \t]+-x[ \t]+cuda\b)""",
    re.MULTILINE,
)
HIP_KERNELS = {"kernels/tq2_0_add.hip", "kernels/gqa_attention_v3.hip"}


def has_cuda_source(data: bytes, *, markdown: bool = False, hip: bool = False) -> bool:
    if not any(
        tag in data
        for tag in (
            b"__",
            b"cuda",
            b"CUDA",
            b"nvrtc",
            b"compile_ptx",
            b"<<<",
            b"nvcc",
            b"cooperative_groups",
        )
    ):
        return False
    if markdown:
        # Preserve inline historical compiler diagnostics and fragments.
        data = re.sub(
            rb"\x60(?:Invalid __\w+__ read|__\w+__|__\w+__ void \.\.\. \w+\()\x60",
            b"",
            data,
        )
    elif CUDA_BUILD.search(data):
        return True
    if CUDA_ONLY.search(data):
        return True
    return not hip and DEVICE_CODE.search(data) is not None


def crate_has_cuda_source(package: str, relative: str, stream: BinaryIO) -> bool:
    hip = package == "tritium-rocm" and relative in HIP_KERNELS
    tail = b""
    while chunk := stream.read(1024 * 1024):
        if not tail and hip and b"#include <hip/hip_runtime.h>" not in chunk:
            return True
        data = tail + chunk
        if has_cuda_source(data, markdown=relative.lower().endswith(".md"), hip=hip):
            return True
        # Do not split declarations at the read boundary.
        tail = data[-4096:]
    return False
