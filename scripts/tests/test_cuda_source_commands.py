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
            "clang++ -O3 -x cu@da generated",
            "clang++ -xcu@da generated",
            "ci@cc --c++17 input",
            "cuda@fe++ input",
            'subprocess.run(["clang++", "-x", "cu@da", "generated"])',
            'Command::new("clang").arg("-x").arg("cu@da")',
            "clang++ --cu@da-device-only generated",
            "clang-18 --cu@da-gpu-arch=sm_89 generated",
            "cu@da_add_library(example generated)",
            "CU@DA_ADD_EXECUTABLE(example generated)",
            'add_custom_command(OUTPUT x COMMAND "${TOOL}/bin/nv@cc" -ptx input)',
            "\t$(NV@CC) -c generated",
            'getattr(lib, "nvrtcCompile@Program")',
            "make = lib.nvrtcCreate@Program",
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
            b"clang++ -x c++ -I/opt/cuda/include source",
            b'Command::new("clang").arg("-x").arg("hip")',
            b'print("clang is installed, cuda is optional")',
            b"command -v nvcc || true",
            b"project(demo LANGUAGES CXX HIP)",
            b"cuda_add_library_path = None",
        ):
            with self.subTest(sample=accepted):
                self.assertFalse(POLICY["has_cuda_source"](accepted))

    def test_constant_data_and_commands_across_archive_boundary(self):
        for text in (
            b"__const" + b"ant__ unsigned int v[3];",
            b"/usr/local/cuda/bin/" + b"nvcc -c generated",
            b"kernel<@<<grid,\n  threads>>>(in, out)".replace(b"@", b""),
        ):
            with self.subTest(sample=text):
                blob = io.BytesIO(b"x" * (1024 * 1024 - 8) + b"\n" + text)
                self.assertTrue(POLICY["crate_has_cuda_source"]("demo", "file", blob))
