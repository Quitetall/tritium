// CUDA builds embed pinned Rust PTX on Ada. Reference builds use
// nvcc, and CPU-only builds require neither compiler nor images.
// See tritium-cuda-kernels/README.md for installation and selection.
//
// PTX is a *virtual* ISA, so a single `-ptx` build targets one `compute_XX` and
// the driver JIT-recompiles it for the concrete device at load. We target the
// lowest architecture Tritium supports (compute_75) because its PTX runs on every
// newer device (Turing → Ampere → Ada → Hopper → Blackwell), which is what
// `SUPPORTED_SM_ARCHS` documents and what the GPU CI lane (Wave D) exercises.
// (CUDA 13 dropped Maxwell/Pascal/Volta, so compute_70 and below are gone.)

use std::path::{Path, PathBuf};
use std::process::Command;
use tritium_cuda_kernels::embed_image;

/// SM architectures this kernel is validated to run on: Turing, Ampere, Ada,
/// Hopper. The emitted PTX is built for the *first* (lowest) of these; PTX is
/// forward-compatible, so the driver JITs it up to whatever device is present.
/// CUDA 13 removed Volta and earlier, so `compute_75` is the floor.
const SUPPORTED_SM_ARCHS: &[&str] = &["75", "80", "89", "90"];

/// Virtual arch floor for the IMMA kernel. The `mma.m16n8k32` int8 shape it uses
/// is an Ampere-and-later (sm_80+) instruction — it does not exist on the sm_75
/// (Turing) floor the add-only kernel targets — so this kernel gets its OWN PTX
/// target at `compute_80`. PTX is forward-compatible, so this one image JITs up to
/// Ampere/Ada/Hopper/Blackwell (the rest of [`SUPPORTED_SM_ARCHS`]).
const IMMA_MIN_ARCH: &str = "80";

// Paths are relative to the installed image bundle. Explicit PTX lists
// remain isolated so a missing entry in the strict gate cannot be masked.
const IMAGES: &[(&str, &str)] = &[
    ("TRITIUM_SEMANTIC_OXIDE_PTX", "semantic"),
    ("TRITIUM_TQ_OXIDE_PTX", "tq"),
    ("TRITIUM_IMMA_OXIDE_PTX", "imma"),
    ("TRITIUM_SALT_OXIDE_PTX", "salt"),
    ("TRITIUM_SALT_MMA_OXIDE_PTX", "salt_mma"),
    ("TRITIUM_DELTANET_OXIDE_PTX", "deltanet"),
    ("TRITIUM_QWEN4_MOE_OXIDE_PTX", "qwen4_moe"),
    ("TRITIUM_QWEN35_OXIDE_PTX", "qwen35_decode"),
    ("TRITIUM_QWEN4_OXIDE_PTX", "qwen4_resident"),
    ("TRITIUM_DFLASH_OXIDE_PTX", "dflash"),
    ("TRITIUM_EAT_OXIDE_PTX", "eat"),
    ("TRITIUM_TRAIN_OXIDE_PTX", "train"),
    ("TRITIUM_QTEA_OXIDE_PTX", "qtea"),
    ("TRITIUM_GENERAL_OXIDE_PTX", "general"),
    ("TRITIUM_GEMV_PILOT_PTX", "decode"),
    ("TRITIUM_QWEN4_SERVING_PTX", "qwen4"),
    ("TRITIUM_QUALIFICATION_OXIDE_PTX", "qualification"),
];

fn ada_target() -> bool {
    if let Some(cap) = std::env::var_os("CUDA_COMPUTE_CAP") {
        return cap == "89" || cap == "8.9";
    }
    if std::env::var_os("HOST") != std::env::var_os("TARGET")
        || !cfg!(all(target_os = "linux", target_arch = "x86_64"))
    {
        return false;
    }
    // A build with no visible hardware, or a mixed fleet, retains the
    // portable reference path. Cross-builds can set CUDA_COMPUTE_CAP.
    let Ok(out) = Command::new("timeout")
        .args([
            "5",
            "nvidia-smi",
            "--query-gpu=compute_cap",
            "--format=csv,noheader",
        ])
        .output()
    else {
        return false;
    };
    let caps = String::from_utf8_lossy(&out.stdout);
    out.status.success() && !caps.trim().is_empty() && caps.lines().all(|s| s.trim() == "8.9")
}

fn installed_bundle(explicit_mode: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    for key in [
        "TRITIUM_CUDA_BACKEND",
        "TRITIUM_CUDA_IMAGES",
        "CUDA_COMPUTE_CAP",
        "XDG_DATA_HOME",
        "HOME",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    for (key, _) in IMAGES {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let overrides = IMAGES
        .iter()
        .any(|(key, _)| std::env::var_os(key).is_some())
        || std::env::var_os("TRITIUM_DECODE_COMPAT_PTX").is_some();
    match std::env::var("TRITIUM_CUDA_BACKEND").as_deref() {
        Ok("nvcc") => {
            assert!(
                !overrides && explicit_mode.is_none(),
                "nvcc conflicts with explicit PTX or NVCC-free mode"
            );
            return None;
        }
        Ok("rust") => {
            assert!(
                !overrides && explicit_mode.is_none_or(|m| m == "rust"),
                "installed Rust mode conflicts with explicit image overrides"
            );
        }
        Err(std::env::VarError::NotPresent) | Ok("auto") => {
            if overrides
                || explicit_mode.is_some_and(|m| m == "compat")
                || (explicit_mode.is_none() && !ada_target())
            {
                return None;
            }
        }
        _ => panic!("TRITIUM_CUDA_BACKEND expects auto, rust or nvcc"),
    }
    let root = std::env::var_os("TRITIUM_CUDA_IMAGES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var_os("HOME").expect("set TRITIUM_CUDA_IMAGES"))
                        .join(".local/share")
                })
                .join("tritium/sm_89")
        });
    assert!(
        root.is_absolute() && root.is_dir(),
        "missing Ada CUDA Rust images at {}. Run just install-ada or set TRITIUM_CUDA_BACKEND=nvcc",
        root.display()
    );
    println!("cargo:rerun-if-changed={}", root.display());
    println!(
        "cargo:warning=CUDA Rust sm_89 images selected from {}",
        root.display()
    );
    Some(
        root.canonicalize()
            .expect("resolve installed CUDA image bundle"),
    )
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(oxide_imma)");
    println!("cargo:rustc-check-cfg=cfg(oxide_general)");
    println!("cargo:rustc-check-cfg=cfg(oxide_qualification)");
    println!("cargo:rustc-check-cfg=cfg(oxide_eat)");
    for name in [
        "TRITIUM_NVCC_FREE",
        "TRITIUM_NVCC_GATE_RUN",
        "TRITIUM_GENERAL_OXIDE_PTX",
        "TRITIUM_EAT_OXIDE_PTX",
        "TRITIUM_DECODE_COMPAT_PTX",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let mode = std::env::var_os("TRITIUM_NVCC_FREE");
    let strict = match mode.as_deref().map(std::ffi::OsStr::to_str) {
        None | Some(Some("compat")) => false,
        Some(Some("rust")) => true,
        _ => panic!("TRITIUM_NVCC_FREE expects compat or rust"),
    };
    if mode.is_some() {
        assert!(
            std::env::var_os("CARGO_FEATURE_CUDA").is_some() && !check_only(),
            "NVCC-free gate requires real CUDA, no check-only builds"
        );
    }
    println!("cargo:rustc-check-cfg=cfg(oxide_qwen4)");
    println!("cargo:rustc-check-cfg=cfg(oxide_resident)");
    println!("cargo:rerun-if-env-changed=TRITIUM_QWEN4_SERVING_PTX");
    println!("cargo:rerun-if-env-changed=TRITIUM_QWEN4_OXIDE_PTX");
    println!("cargo:rerun-if-changed=kernels/oxide/qwen4.rs");
    println!("cargo:rerun-if-changed=kernels/oxide/qwen4_screen.rs");
    println!("cargo:rustc-check-cfg=cfg(gemv_pilot)");
    println!("cargo:rerun-if-env-changed=TRITIUM_GEMV_PILOT_PTX");
    tritium_build_info::emit_source_identity();
    // Rebuild triggers regardless of feature state: cheap, and correct when the
    // feature is later toggled on.
    println!("cargo:rerun-if-changed=kernels/tq2_0_add.cu");
    // WF-A (v0.30): the IMMA prefill kernel. Its `mma.m16n8k32` int8 shape needs
    // sm_80+, so WF-A emits a SECOND PTX target (compute_80) for it here — it is
    // NOT compiled yet (the placeholder .cu only declares the entry point). The
    // rerun trigger is wired now so toggling it on later rebuilds correctly.
    println!("cargo:rerun-if-changed=kernels/tq2_0_imma.cu");
    // v0.3.1 (ADR 0013): the device-resident M=1 decode kernels (rmsnorm, rope,
    // attention, …) — compiled with `--fmad=false` so they bit-match the host f32
    // ops (multiply-then-add, not a fused `fma`).
    println!("cargo:rerun-if-changed=kernels/decode.cu");
    // v0.50 (ADR 0007): f32 training backward kernels (gA/gW/gs for the ternary
    // matmul). Same `--fmad=false` host-bit-match discipline as the decode kernels.
    println!("cargo:rerun-if-changed=kernels/train_grad.cu");
    // plan 0043 Stage 6: direct D2/B3/S34 SALT V2 scalar reference kernel.
    println!("cargo:rerun-if-changed=kernels/salt_v2.cu");
    // The Gated DeltaNet recurrent step. Same `--fmad=false` host-bit-match
    // discipline as the decode kernels: the host reduction is the reference.
    println!("cargo:rerun-if-changed=kernels/qwen35_deltanet.cu");
    // Qwen3.5/3.6 resident decode kernels (fast tier; see the file header).
    println!("cargo:rerun-if-changed=kernels/qwen35_decode.cu");
    // SALT V2 B3 x f32 GEMM on the f16 tensor cores (prefill, verification).
    println!("cargo:rerun-if-changed=kernels/salt_v2_mma.cu");
    // The DFlash speculative drafter (int8 weights, f16 tensor cores).
    println!("cargo:rerun-if-changed=kernels/dflash.cu");
    println!("cargo:rerun-if-changed=kernels/semantic_additive.cu");
    println!("cargo:rerun-if-changed=kernels/qtea.cu");

    // Qwen4 MoE routing, expert SwiGLU and combine (fast tier).
    println!("cargo:rerun-if-changed=kernels/qwen4_moe.cu");
    println!("cargo:rerun-if-changed=kernels/qwen4_resident.cu");
    println!("cargo:rerun-if-changed=kernels/qwen4_mtp.cuh");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=TRITIUM_CHECK_ONLY");

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        // Default (cpu-only) build: nothing to compile, no toolkit required.
        return;
    }

    // TRITIUM_CHECK_ONLY=1: type-check/lint the cuda-gated Rust without a CUDA
    // toolkit. The `include_str!`s resolve against empty placeholder PTX, so the
    // crate compiles but any attempt to *load* a kernel from such a build fails
    // at runtime. This is what lets a hosted CI runner clippy the cuda feature
    // (see the gpu-feature-check lane) — never ship artifacts from this mode.
    if check_only() {
        assert!(
            std::env::var_os("TRITIUM_QWEN4_OXIDE_PTX").is_none()
                && std::env::var_os("TRITIUM_QWEN4_SERVING_PTX").is_none(),
            "Qwen4 Oxide requires a real CUDA build, not check-only PTX"
        );
        let out_dir = PathBuf::from(
            std::env::var_os("OUT_DIR").expect("OUT_DIR is always set by cargo for build scripts"),
        );
        for ptx in [
            "tq2_0_add.ptx",
            "tq2_0_imma.ptx",
            "decode.ptx",
            "train_grad.ptx",
            "salt_v2.ptx",
            "qwen35_deltanet.ptx",
            "qwen35_decode.ptx",
            "salt_v2_mma.ptx",
            "dflash.ptx",
            "semantic_additive.ptx",
            "qtea.ptx",
            "qwen4_moe.ptx",
            "qwen4_resident.ptx",
        ] {
            std::fs::write(out_dir.join(ptx), "")
                .expect("tritium-cuda: failed to write check-only placeholder PTX");
        }
        return;
    }

    let bundle = installed_bundle(mode.as_deref());
    let image_path = |key: &str| {
        println!("cargo:rerun-if-env-changed={key}");
        if let Some(path) = std::env::var_os(key) {
            return Some(PathBuf::from(path));
        }
        let root = bundle.as_ref()?;
        let name = IMAGES.iter().find(|(k, _)| *k == key)?.1;
        Some(root.join(name).join("ptx").join(format!("{name}.ptx")))
    };
    if mode.is_some() {
        assert!(
            image_path("TRITIUM_EAT_OXIDE_PTX").is_some()
                && image_path("TRITIUM_GEMV_PILOT_PTX").is_some(),
            "NVCC-free gate requires EAT and decode images"
        );
    }
    let oxide_image = |out: &Path, name: &str, key: &str, digest: &str| {
        let Some(path) = image_path(key) else {
            return false;
        };
        // Older ABI-compatible images are for explicit comparisons only.
        let pin = if bundle.is_some() && key == "TRITIUM_QWEN4_SERVING_PTX" {
            digest.split('|').next().expect("image digest")
        } else {
            digest
        };
        embed_image(out, name, &path, pin);
        true
    };
    // Never probe the compiler in a no-NVCC build. All fallback calls
    // pass through compile_ptx, including device-loss qualification.
    let nvcc = if mode.is_none() && bundle.is_none() {
        Some(find_nvcc().expect("CUDA build requires nvcc or TRITIUM_NVCC_FREE"))
    } else {
        None
    };

    let out_dir = PathBuf::from(
        std::env::var_os("OUT_DIR").expect("OUT_DIR is always set by cargo for build scripts"),
    );

    if oxide_image(
        &out_dir,
        "qwen4_oxide",
        "TRITIUM_QWEN4_SERVING_PTX",
        "616ec013bcc92df8beb7014ba75c0f7b0757a8b51a2b3b75ac3c67e02c90ec87|7dbf4bcc1f12c969bf93babc9ede9ab5b2eb413a60fce8e054e88f7f7228aa91|83b330e0ef6102147e4e3f604bcbaf122a608216d756179c4cc96ff261bd8bf9|02e7c4dc963225075d3cce05bb03607ad09c1902a56efde4092bab7d492253a4|d36e9a1468fb519a551bbd774aa1998ee5013b339053c69480489bb0421c0f0c",
    ) {
        println!("cargo:rustc-cfg=oxide_qwen4");
    }
    // The add-only kernel: PTX for the lowest supported virtual arch; the driver
    // JITs it up to the device's actual SM at load time (one PTX covers sm_75..90).
    let add_min_arch = SUPPORTED_SM_ARCHS
        .first()
        .expect("SUPPORTED_SM_ARCHS is never empty");
    if !oxide_image(
        &out_dir,
        "tq2_0_add",
        "TRITIUM_TQ_OXIDE_PTX",
        "935fb2d3a48c9c9ffca8928d237e43ae837db58439e7364bd780bff4699a7f70",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/tq2_0_add.cu"),
            &out_dir.join("tq2_0_add.ptx"),
            add_min_arch,
            &[],
        );
    }

    // The IMMA prefill kernel: its `mma.m16n8k32` int8 shape needs sm_80+, so it
    // gets a SECOND PTX target at compute_80 (the sm_75 floor cannot assemble it).
    // PTX is forward-compatible, so this image still JITs up to Ada/Hopper/etc.
    let imma_digest = "544e102f16a8d89d74869251bcd304d2ee2f4c7f1aafea856366535d293f3931";
    if oxide_image(
        &out_dir,
        "tq2_0_imma",
        "TRITIUM_IMMA_OXIDE_PTX",
        imma_digest,
    ) {
        println!("cargo:rustc-cfg=oxide_imma");
        println!("cargo:rustc-env=TRITIUM_IMMA_IMAGE={imma_digest}");
    } else {
        compile_ptx(
            &nvcc,
            Path::new("kernels/tq2_0_imma.cu"),
            &out_dir.join("tq2_0_imma.ptx"),
            IMMA_MIN_ARCH,
            &[],
        );
    }

    // The device-resident M=1 decode kernels (v0.3.1). `--fmad=false` forbids the
    // compiler from fusing `a*b+c` into one rounded `fma`, so these reproduce the
    // host f32 ops bit-for-bit (the kernels also use `__fmul_rn`/`__fadd_rn`
    // explicitly; the flag is defence-in-depth for future kernels). compute_75 floor.
    let pilot = image_path("TRITIUM_GEMV_PILOT_PTX");
    if let Some(path) = &pilot {
        let path = Path::new(path);
        println!("cargo:rerun-if-changed={}", path.display());
        // The graph launcher assumes the precise pointer ABI of this tested kernel.
        let bytes = std::fs::read(path).expect("read benchmark PTX");
        let digest = blake3::hash(&bytes).to_hex();
        println!("cargo:rustc-env=TRITIUM_DECODE_IMAGE={digest}");
        // Only pinned feedback images accept the extended control block.
        let vector =
            digest.as_str() == "2850b4860953260a1075532f3e1b55750bb9a75de9a51b872fce633e0ee08738";
        assert!(
            bundle.is_none() || vector,
            "outdated installed decode image"
        );
        println!("cargo:rustc-env=TRITIUM_VECTOR_HEAD={}", u8::from(vector));
        let affine = vector
            || digest.as_str()
                == "42ba4c11e2e24de908d296b801714e70ae18490fd62115e79b3fe7b58ade214d";
        println!("cargo:rustc-env=TRITIUM_AFFINE={}", u8::from(affine));
        let trio = affine
            || digest.as_str()
                == "5093e354871004011c750bd6b92b899d2d59a347d943d91dc529092c5a2e25cb";
        println!("cargo:rustc-env=TRITIUM_TRIO={}", u8::from(trio));
        let feedback = trio
            || digest.as_str()
                == "3c3fdf813ecdbb3d0c9a2b0454e6b531bcb9f94a52d3f13d4db7459a1d803cf5";
        println!("cargo:rustc-env=TRITIUM_FEEDBACK={}", u8::from(feedback));
        match digest.as_str() {
            _ if feedback => {
                println!("cargo:rustc-env=TRITIUM_DECODE_BUNDLE=1");
                println!("cargo:rustc-env=TRITIUM_DECODE_TUNABLE=1");
            }
            "401322cdcf19a8a688943d63edaf6259f84971517484c0d63c63e863cc56064c" => {
                println!("cargo:rustc-env=TRITIUM_DECODE_BUNDLE=1");
                println!("cargo:rustc-env=TRITIUM_DECODE_TUNABLE=1");
            }
            "3e7f5207817d32e4404c4ae092dad82f3cc00e3a4b02ce92bf4223b8b322cb0e" => {
                println!("cargo:rustc-env=TRITIUM_DECODE_BUNDLE=0")
            }
            "9ab8ce8ebb14812af97c949e0e59d38da285b961c7973f5c25b8c7775eec378a"
            | "e63fa990796e1bd9a3d411934a0e69186c9534b7aed96966ecbfd78a8125e7c6" => {
                println!("cargo:rustc-env=TRITIUM_DECODE_BUNDLE=1")
            }
            _ => panic!("unrecognized GEMV pilot PTX"),
        }
        std::fs::write(out_dir.join("pilot.ptx"), bytes).expect("write benchmark PTX");
        println!("cargo:rustc-cfg=gemv_pilot");
    }
    if image_path("TRITIUM_GENERAL_OXIDE_PTX").is_some() {
        println!("cargo:rustc-cfg=oxide_general");
        assert!(
            std::env::var_os("TRITIUM_DECODE_COMPAT_PTX").is_none(),
            "conflicting general decode images"
        );
        assert!(oxide_image(
            &out_dir,
            "decode",
            "TRITIUM_GENERAL_OXIDE_PTX",
            "9e6614b4306dddbd7289f2d9a6bbfd00770aa9c576dacfc33d7a3705cda6d286"
        ));
    } else if std::env::var_os("TRITIUM_DECODE_COMPAT_PTX").is_some() {
        assert!(
            !strict,
            "Rust-only gate rejects the C++ decode compatibility image"
        );
        assert!(
            pilot.is_some() && mode.is_some(),
            "compatibility PTX requires the NVCC-free pilot build"
        );
        assert_eq!(
            blake3::hash(&std::fs::read("kernels/decode.cu").expect("read decode source"))
                .to_hex()
                .as_str(),
            "4bebf1944fa2a340d6c73aa4d6af8c377ea67554a81a99a945b29fac7e7b3fc0",
            "compatibility image stale for decode.cu"
        );
        // A previously compiled NVCC image, deliberately separate from
        // Oxide pins. It must never count as Rust kernel coverage.
        assert!(oxide_image(
            &out_dir,
            "decode",
            "TRITIUM_DECODE_COMPAT_PTX",
            "933f8e69045c1beedc5d4238d23d07ddd1cf31def0c74b7fb4691129f612b228"
        ));
    } else {
        compile_ptx(
            &nvcc,
            Path::new("kernels/decode.cu"),
            &out_dir.join("decode.ptx"),
            add_min_arch,
            if pilot.is_some() {
                &["--fmad=false", "-DTRITIUM_GEMV_PILOT"]
            } else {
                &["--fmad=false"]
            },
        );
    }
    if oxide_image(
        &out_dir,
        "eat",
        "TRITIUM_EAT_OXIDE_PTX",
        "0f5d6eebb743f815cf8be08704c15ab0460910ad848fad0ffeff94eb56aa1204",
    ) {
        println!("cargo:rustc-cfg=oxide_eat");
    }

    if oxide_image(
        &out_dir,
        "train_grad",
        "TRITIUM_TRAIN_OXIDE_PTX",
        "889fd4c05a81d7757dd9844e719b77fbc6fe2ab1f14574ca97188d5e099dff55|4cc7940de114c132ca6fdd6419bf2f503aa0b2020f6f88fd456672122fc9241f",
    ) {
        assert_eq!(
            std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
            Ok("linux"),
            "pilot requires LP64 CUDA ABI"
        );
    } else {
        // The v0.50 training backward kernels (f32, ADR 0007). `--fmad=false` so the
        // multiply/add rounding matches the host CPU vjp oracle bit-for-bit; compute_75
        // floor (plain f32, no tensor cores).
        compile_ptx(
            &nvcc,
            Path::new("kernels/train_grad.cu"),
            &out_dir.join("train_grad.ptx"),
            add_min_arch,
            &["--fmad=false"],
        );
    }
    // SALT V2 freezes multiply/add rounding to the scalar CPU reference. The
    // first fast entry point deliberately aliases this exact image.
    let salt_v2_flags: &[&str] =
        if std::env::var_os("CARGO_FEATURE_DEVICE_LOSS_QUALIFICATION").is_some() {
            &["--fmad=false", "-DTRITIUM_DEVICE_LOSS_QUALIFICATION=1"]
        } else {
            &["--fmad=false"]
        };
    let qualification = std::env::var_os("CARGO_FEATURE_DEVICE_LOSS_QUALIFICATION").is_some();
    let rust_fault = qualification
        && oxide_image(
            &out_dir,
            "qualification",
            "TRITIUM_QUALIFICATION_OXIDE_PTX",
            "5a9f7ceac30f27b081835fba1bb52e479c6ac36fd4c94412fef33b94afb6d0d4",
        );
    if rust_fault {
        println!("cargo:rustc-cfg=oxide_qualification");
    }
    if (qualification && !rust_fault)
        || !oxide_image(
            &out_dir,
            "salt_v2",
            "TRITIUM_SALT_OXIDE_PTX",
            "bc11597097ba7b0ec8d2d74dcdd30e098d9ad27fa155a4a3aa4a43bb8a97c791",
        )
    {
        compile_ptx(
            &nvcc,
            Path::new("kernels/salt_v2.cu"),
            &out_dir.join("salt_v2.ptx"),
            add_min_arch,
            salt_v2_flags,
        );
    }

    // The Gated DeltaNet recurrent step, for the same reason: every scalar that
    // needs a transcendental is computed host-side and passed in, so what runs
    // here is multiply/add only and must round exactly as the host does.
    if !oxide_image(
        &out_dir,
        "qwen35_deltanet",
        "TRITIUM_DELTANET_OXIDE_PTX",
        "7fb9d6e6dba1d5a06d01279143e013b3be9258334e03bf72887369e9726009cb",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/qwen35_deltanet.cu"),
            &out_dir.join("qwen35_deltanet.ptx"),
            add_min_arch,
            &["--fmad=false"],
        );
    }

    // The Qwen resident decode kernels are fast-tier by design: gated on relative
    // error and greedy-token identity against the host path, so FMA contraction
    // is allowed.
    if !oxide_image(
        &out_dir,
        "qwen35_decode",
        "TRITIUM_QWEN35_OXIDE_PTX",
        "0c157de4037e0923216b976bf86ab9e9c612bb0208646f9351f6c02959587b47",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/qwen35_decode.cu"),
            &out_dir.join("qwen35_decode.ptx"),
            add_min_arch,
            &[],
        );
    }

    // The tensor-core SALT V2 GEMM uses `mma.m16n8k16` with f32 accumulation and
    // `cp.async`, both sm_80+: it shares the IMMA kernel's compute_80 floor. Fast
    // tier (see the file header), so FMA contraction is allowed.
    if !oxide_image(
        &out_dir,
        "salt_v2_mma",
        "TRITIUM_SALT_MMA_OXIDE_PTX",
        "6550c733f5b3b6499d6e2d4f43089bd7d6d2dbf1a6461c88b53b36300882ba4f",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/salt_v2_mma.cu"),
            &out_dir.join("salt_v2_mma.ptx"),
            IMMA_MIN_ARCH,
            &[],
        );
    }

    // The DFlash drafter: its numerics never reach the output (the target accepts
    // only tokens it would choose itself), so it is free to use int8 weights and
    // f16 tensor cores. compute_80 for `mma.m16n8k16`.
    if !oxide_image(
        &out_dir,
        "dflash",
        "TRITIUM_DFLASH_OXIDE_PTX",
        "c98e2d9423a4951204d9f9be2f29f3aaf11806374f3fffbe9a401a9023534d3d",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/dflash.cu"),
            &out_dir.join("dflash.ptx"),
            IMMA_MIN_ARCH,
            &[],
        );
    }

    if !oxide_image(
        &out_dir,
        "semantic_additive",
        "TRITIUM_SEMANTIC_OXIDE_PTX",
        "0db74d4612220ac1e567c79df2a654306a8b4056f7360b0b61fb7d7b4d5576a7",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/semantic_additive.cu"),
            &out_dir.join("semantic_additive.ptx"),
            add_min_arch,
            &["--fmad=false"],
        );
    }
    if !oxide_image(
        &out_dir,
        "qtea",
        "TRITIUM_QTEA_OXIDE_PTX",
        "05974708eb0c56d6174902ff864f5405153944ee21f1e24e7312550eac41e33e|4c4ebd4727437ce03d011fc45eefa764b71e6a3f697ce272ccbc4739a97dda40",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/qtea.cu"),
            &out_dir.join("qtea.ptx"),
            add_min_arch,
            &["--fmad=false", "--ftz=false", "--prec-div=true"],
        );
    }
    // Qwen4 MoE kernels: fast tier (CUDA `expf`, tree sums), but `--fmad=false`
    // so the combine's multiply-adds round as the host's do.
    if !oxide_image(
        &out_dir,
        "qwen4_moe",
        "TRITIUM_QWEN4_MOE_OXIDE_PTX",
        "d8c5f498e282a0193b1f0388ef9434d887046071981d2632f76e856c0cd32825",
    ) {
        compile_ptx(
            &nvcc,
            Path::new("kernels/qwen4_moe.cu"),
            &out_dir.join("qwen4_moe.ptx"),
            add_min_arch,
            &["--fmad=false"],
        );
    }
    // Qwen4 resident decode kernels (hyper-connections, bf16 GEMVs, PLE): fast
    // tier, gated on relative error and greedy agreement, so FMA contraction is
    // allowed.
    if oxide_image(
        &out_dir,
        "qwen4_resident",
        "TRITIUM_QWEN4_OXIDE_PTX",
        "10fab9003c3d85c240f523daf59af1bbfd693ab1b43b7e1c0bf03e8c24a115fb",
    ) {
        println!("cargo:rustc-cfg=oxide_resident");
        // The resident Rust image predates the optional MTP draft kernels.
        // The serving overlay supplies them directly when enabled.
        if image_path("TRITIUM_QWEN4_SERVING_PTX").is_none() {
            compile_ptx(
                &nvcc,
                Path::new("kernels/qwen4_resident.cu"),
                &out_dir.join("qwen4_draft.ptx"),
                add_min_arch,
                &[],
            );
        }
    } else {
        compile_ptx(
            &nvcc,
            Path::new("kernels/qwen4_resident.cu"),
            &out_dir.join("qwen4_resident.ptx"),
            add_min_arch,
            &[],
        );
    }
}

/// Compile a single `.cu` source to virtual PTX (no SASS) for `arch`, emitting it
/// at `ptx_path`. Panics with an actionable message if nvcc is missing the source,
/// fails, or silently produces nothing.
fn compile_ptx(nvcc: &Option<PathBuf>, src: &Path, ptx_path: &Path, arch: &str, extra: &[&str]) {
    let nvcc = nvcc
        .as_ref()
        .unwrap_or_else(|| panic!("NVCC-free gate blocked by {}", src.display()));
    let mut cmd = Command::new(nvcc);
    cmd.arg("-ptx")
        .arg(src)
        .arg("-o")
        .arg(ptx_path)
        // Virtual-only target: `arch=compute_XX,code=compute_XX` emits PTX (no
        // SASS), which the runtime driver recompiles for the present GPU.
        .arg("-gencode")
        .arg(format!("arch=compute_{arch},code=compute_{arch}"))
        // -O3 keeps the kernel tight; correctness is unaffected.
        .arg("-O3");
    // Per-kernel extra flags (e.g. `--fmad=false` for the bit-matching decode kernels).
    for flag in extra {
        cmd.arg(flag);
    }

    let status = cmd.status().unwrap_or_else(|e| {
        panic!(
            "tritium-cuda: failed to invoke nvcc ({}): {e}",
            nvcc.display()
        )
    });
    assert!(
        status.success(),
        "tritium-cuda: nvcc failed to compile {} (exit {status})",
        src.display()
    );
    assert!(
        ptx_path.exists(),
        "tritium-cuda: nvcc reported success but {} was not produced",
        ptx_path.display()
    );
}

/// Whether this build is a toolkit-free compile check (`TRITIUM_CHECK_ONLY=1`).
/// Any value other than unset/`0` enables it.
fn check_only() -> bool {
    std::env::var_os("TRITIUM_CHECK_ONLY").is_some_and(|v| v != "0")
}

/// Locate the `nvcc` binary: prefer the toolkit pointed at by `CUDA_PATH` /
/// `CUDA_HOME`, then the conventional install prefix, then bare `nvcc` on PATH.
fn find_nvcc() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };

    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let candidate = Path::new(&root).join("bin").join(exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let conventional = Path::new("/usr/local/cuda/bin").join(exe);
    if conventional.is_file() {
        return Some(conventional);
    }

    // Fall back to PATH: trust nvcc to resolve if it is reachable.
    if Command::new(exe).arg("--version").output().is_ok() {
        return Some(PathBuf::from(exe));
    }

    None
}
