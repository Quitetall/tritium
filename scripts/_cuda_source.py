"""Detect CUDA C++ in checkout files, crate members and wheel payloads."""

import re
import shlex
from typing import BinaryIO

# HIP shares device attributes and launch syntax. The two ROCm sources
# can use these, but CUDA headers and compiler calls remain forbidden.
DEVICE_CODE = re.compile(
    rb"__(?:global|device|constant|launch_bounds)__\b"
    rb"|\b__shared__\s+\w+\s+\w+\s*\["
    rb"|<<<[^<>]+>>>\s*\("
)
CUDA_ONLY = re.compile(
    rb"\b__(?:CUDACC|CUDA_ARCH)__\b"
    rb"""|\bnvrtc(?:Create|Compile)Program(?=["'\s(,;]|$)"""
    rb"|\b(?:cudaLaunchKernel|compile_ptx|compile_ptx_with_opts)\s*\("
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
    rb"|\b(?i:cuda_add_(?:library|executable))\s*\("
    rb"""|(?:-D|\b)CMAKE_CUDA_COMPILER(?::\w+)?(?:\s*=\s*|\s+)["']?(?:[^\s"']*[/\\])?nvcc(?:\.exe)?(?=["'\s)]|$)"""
    # Explicit runtime compiler dependencies. A cudarc feature or a PTX
    # loader alone does not imply linkage against the compiler library.
    rb"""|(?:\bcargo::?rustc-link-lib=(?:\w+=)?|(?<!\w)-l\s*|\bCUDA::)nvrtc(?:_static)?\b"""
    rb'|#\s*\[\s*link\s*\(\s*name\s*=\s*"nvrtc(?:_static)?"'
    rb"""|\b(?:dlopen|Library::new|CDLL|LoadLibrary[AW]?)\s*\(\s*L?["'](?:[^"'\n]*[/\\])?(?:libnvrtc(?:\.so(?:\.\d+)*|\.dylib)|nvrtc64_[\d_]+\.dll)["']"""
    # Literal Python argv and Rust Command wrappers.
    rb"""|\b(?:subprocess\.\w+\s*\(\s*[\[(]|Command::new\s*\()\s*["'](?:[^"'\n]*/)?(?:env|s?ccache)["']"""
    rb"""(?:\s*,\s*|\s*\)\s*\.arg\s*\(\s*)(?:["'](?:\w+=[^"'\n]*|-i|--|s?ccache)["']\s*,\s*)*"""
    rb"""["'](?:[^"'\n]*/)?(?:nvcc|cicc|cudafe\+\+)(?:\.exe)?["']"""
    rb"""|\b(?i:command)\s+["']?(?:[^\s"']*/)?nvcc(?:\.exe)?(?=["'\s)]|$)"""
    # Clang accepts both -xLANG and separate arguments. Check shell words,
    # argv lists and chained Rust Command::arg calls even after other flags.
    rb"""|(?<!\w)-x(?:\s+|["']\s*,\s*["']|["']\s*\)\s*\.\s*arg\s*\(\s*["'])?cuda\b"""
    rb"|--cuda-(?:device-only|host-only|gpu-arch)\b"
    rb"""|(?:^|&&|[;|])[ \t]*(?:(?:RUN|exec)[ \t]+)*["']?(?:[^\s;"'|&]*/)?"""
    rb"""(?:(?:nvcc|cicc|cudafe\+\+)(?:\.exe)?|\$(?:\(NVCC\)|\{NVCC\}|NVCC))["']?(?=[ \t\r]|$)""",
    re.MULTILINE,
)
HIP_KERNELS = {"kernels/tq2_0_add.hip", "kernels/gqa_attention_v3.hip"}


def _wrapped_compiler(data: bytes) -> bool:
    """Inspect command prefixes only. Arguments of echo and which are data."""
    compilers = (b"nvcc", b"NVCC", b"cicc", b"cudafe++")
    if not any(word in data for word in compilers):
        return False
    for line in data.replace(b"\\\n", b"").splitlines():
        if not any(word in line for word in compilers):
            continue
        for part in re.split(rb"&&|[;|]", line):
            if not re.match(
                rb"""\s*(?:(?:RUN|exec|command)\s+|\w+=|["']?(?:[^\s"']*/)?(?:env|s?ccache)\b)""",
                part,
            ):
                continue
            try:
                words = iter(shlex.split(part.decode("utf-8", "replace")))
            except ValueError:
                continue
            env = False
            for word in words:
                name = word.rsplit("/", 1)[-1].removesuffix(".exe")
                if name == "env":
                    env = True
                elif env and word in ("-u", "--unset", "-C", "--chdir"):
                    next(words, None)
                elif (env and word.startswith("-")) or re.match(
                    r"^[a-zA-Z_]\w*=", word
                ):
                    continue
                elif name in ("RUN", "exec", "ccache", "sccache", "command"):
                    env = False
                elif name in (
                    "nvcc",
                    "cicc",
                    "cudafe++",
                    "$NVCC",
                    "${NVCC}",
                    "$(NVCC)",
                ):
                    return True
                else:
                    break
    return False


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
            b"NVCC",
            b"cicc",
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
    elif CUDA_BUILD.search(data) or _wrapped_compiler(data):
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
