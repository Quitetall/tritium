# Direct packed QTEA CUDA semantics

Date: 2026-10-24. Scope: documentation research only, not implementation review,
hardware evidence, performance qualification, or release approval. All normative
links below are NVIDIA CUDA **13.2.0 archive** URLs. The unversioned Math API now
identifies itself as 13.4; it is not the version used for these findings.

## Supported facts

### Arithmetic and compiler options

`__fmul_rn`, `__fadd_rn`, and `__fdiv_rn` perform their respective single-precision
operations using nearest-even rounding. NVIDIA explicitly says the multiply and
add intrinsics are not merged into multiply-add instructions. The division
intrinsic is distinct from approximate `__fdividef`. Exceptional inputs still have
documented NaN/infinity/signed-zero behavior; choosing these intrinsics does not
validate finite model inputs. See the [single-precision intrinsic definitions](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html).

For NVCC, `--fmad=false` disables contraction of multiplies plus adds/subtracts;
the default is true. `--ftz=false` preserves single-precision denormals and is the
default. `--prec-div=true` selects IEEE nearest rounding for single-precision
division/reciprocals. `--use_fast_math` implies the conflicting settings
`--fmad=true`, `--ftz=true`, and `--prec-div=false` (also approximate square root).
See [NVCC floating-point options](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-compiler-driver-nvcc/index.html#options-for-steering-cuda-compilation).

These are not only NVCC spellings: NVRTC 13.2 documents the same options, meanings,
and defaults. Runtime compilation must pass them to NVRTC itself; an NVCC build
flag is not evidence of the options a separate runtime compiler received. See
[NVRTC supported compile options](https://docs.nvidia.com/cuda/archive/13.2.0/nvrtc/index.html#supported-compile-options).

### Warp communication

`__syncwarp(mask)` orders memory among the named participating warp threads.
Each caller must include its own lane; non-exited named lanes must reach the same
program point with the same mask. Exited threads are ignored. A named lane merely
skipping the call while continuing is not equivalent to exiting. Conditional
calls require identical conditions across the non-exited named threads. Violations
can hang or have undefined behavior. This is warp-scoped, not a block barrier.
See [warp synchronization](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-synchronization-function)
and [warp intrinsic constraints](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-sync-intrinsic-constraints).

For older targets, the legacy guide adds an `sm_6x`-or-below requirement: named
threads must execute the same warp barrier in convergence, with mask union equal
to the active mask. Do not generalize newer-target divergence examples to those
targets. See [legacy synchronization rules](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-c-programming-guide/index.html#synchronization-functions).

### Byte reconstruction

NVIDIA documents naturally aligned global accesses for supported word sizes
1/2/4/8/16 bytes; a byte address has no additional natural alignment requirement.
That is not permission to cast an arbitrary packed byte offset to a `float*` or
`u32*`. See [size and alignment requirements](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-c-programming-guide/index.html#device-memory-accesses)
(the archive's **legacy**, frozen-since-13.0 guide).

The 13.2 current-style guide documents NVIDIA GPU little-endian representation.
See [hardware implementation](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#hardware-implementation).
`__uint_as_float` reinterprets the supplied integer's bits rather than numerically
converting the integer. See [type-casting intrinsics](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__CAST.html).

## Implementation inferences and obligations

- A fixed sequential accumulation with explicit multiply/add intrinsics can
  preserve separate-rounding intent. It does **not** prove agreement with a CPU
  oracle unless operation ordering, CPU contraction/denormal behavior, intermediate
  precision, and exceptional cases also match. No bitwise guarantee is inferred.
- A uniform whole-warp bounds return before any communication leaves no surviving
  lane of that warp waiting. A surviving warp using full-mask synchronization must
  still have every required non-exited lane at each call. If shared storage is
  reused, synchronize after producers write **and** after readers finish, before
  producers overwrite it. Separate warps require disjoint storage or appropriate
  wider synchronization. Validate actual launch dimensions and control flow.
- For arbitrary packed offsets, read four bounded `unsigned char` elements, widen
  each to unsigned 32-bit before shifts, combine explicitly in wire little-endian
  order, then use `__uint_as_float` for an F32 field. This avoids source-level
  misaligned typed dereferences. Bounds, integer overflow, buffer lifetime,
  immutable ownership and races remain caller/decoder obligations. The docs do
  not promise a particular generated load sequence; inspect emitted code and test
  genuinely unaligned offsets on hardware before claiming correctness.
- Record actual compiler version, options, target architecture, source/kernel
  identity and test inputs. Documentation alone does not qualify a kernel,
  establish speedup, prove physical byte savings, or establish model quality.

No product files, services, GPU state, or protected artifacts were changed for
this research. The sole new durable artifact is this note; no scratch was created.
