"""Exercise the same compiler and source rules used by checkout, crates and wheels."""

import io
import runpy
import unittest
from pathlib import Path

POLICY = runpy.run_path(Path(__file__).resolve().parents[1] / "_cuda_source.py")


class CudaCommands(unittest.TestCase):
    def test_cuda_compilers_and_build_systems(self):
        # Create negative fixtures in memory, leaving no CUDA inputs on disk.
        for sample in (
            "/opt/cuda/bin/nv@cc -O3 generated",
            '  exec "$CUDA_HOME/bin/nv@cc" --ptx source',
            "RUN nv@cc --ptx source",
            "build && nv@cc --fatbin foo",
            "clang++ -x cu@da source",
            "cmake_minimum_required(VERSION 3.24)\nenable_language(CU@DA)",
            "project(Example LANGUAGES CXX CU@DA)",
            'cc::Build::new().cu@da(true).file(input).compile("example");',
            "subprocess.check_output(['/opt/cuda/bin/nv@cc', src])",
            'std::process::Command::new("nv@cc.exe").arg(path)',
            "let compile = cudarc::nvrtc::compile_@ptx;",
            "sys::nvrtcCompile@Program(prog, 0, ptr);",
            "nvrtc@Program program;",
            "#include <cooperative_@groups.h>",
            "#include <cuda_@pipeline.h>",
            "cudaLaunch@Kernel(handle, grid, block, args, 0, 0);",
        ):
            with self.subTest(sample=sample):
                payload = sample.replace("@", "").encode()
                self.assertTrue(POLICY["has_cuda_source"](payload))
                self.assertTrue(
                    POLICY["crate_has_cuda_source"](
                        "sample", "build.rs", io.BytesIO(payload)
                    )
                )
                self.assertTrue(
                    POLICY["crate_has_cuda_source"](
                        "tritium-rocm",
                        "kernels/gqa_attention_v3.hip",
                        io.BytesIO(b"#include <hip/hip_runtime.h>\n" + payload),
                    )
                )

    def test_preserve_driver_and_rust_builds(self):
        for accepted in (
            b"cargo build --features cuda",
            b"use cudarc::nvrtc::Ptx;",
            b"let x = backend.cuda(false);",
            b"cuLaunchKernel(handle, grid, block, args, 0, 0);",
            b"my-nvcc-helper --check",
            b"compiler = shutil.which('nvcc')",
            b"ptxas -arch=sm_89 -o image.cubin image.ptx",
            b"project(cuda LANGUAGES CXX)",
            b"project(cuda_support LANGUAGES C CXX)",
        ):
            with self.subTest(sample=accepted):
                self.assertFalse(POLICY["has_cuda_source"](accepted))

    def test_constant_data_and_commands_across_archive_boundary(self):
        for text in (
            b"__const" + b"ant__ unsigned int v[3];",
            b"/usr/local/cuda/bin/" + b"nvcc -c generated",
        ):
            with self.subTest(sample=text):
                blob = io.BytesIO(b"x" * (1024 * 1024 - 8) + b"\n" + text)
                self.assertTrue(POLICY["crate_has_cuda_source"]("demo", "file", blob))
