//! Consume only digest-bound CUDA Rust images. Never execute a device compiler
//! or load the driver from a build script. The CPU-only build needs no images.
use std::{env, path::PathBuf, process::Command};
use tritium_cuda_kernels::{MODULES, SM75_PINS, SM80_PINS, SM89_PINS, embed_image};

#[path = "target_policy.rs"]
mod target_policy;

fn detect() -> Option<String> {
    if env::var_os("HOST") != env::var_os("TARGET") {
        return None;
    }
    let out = Command::new("timeout")
        .args([
            "5",
            "nvidia-smi",
            "--query-gpu=compute_cap",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8(out.stdout).ok())
        .flatten()
}

fn target() -> &'static str {
    if let Some(name) = env::var_os("TRITIUM_OXIDE_TARGET") {
        return match name.to_str() {
            Some("sm_75") => "sm_75",
            Some("sm_80") => "sm_80",
            Some("sm_89") => "sm_89",
            _ => panic!("TRITIUM_OXIDE_TARGET expects sm_75, sm_80 or sm_89"),
        };
    }
    if let Some(cap) = env::var_os("CUDA_COMPUTE_CAP") {
        return target_policy::for_capabilities(cap.to_str().expect("invalid CUDA_COMPUTE_CAP"))
            .expect("CUDA_COMPUTE_CAP must name a supported compute capability");
    }
    match detect().filter(|s| !s.trim().is_empty()) {
        Some(caps) => target_policy::for_capabilities(&caps)
            .expect("unsupported device capability. Set TRITIUM_OXIDE_TARGET for a cross-build"),
        None => "sm_75",
    }
}

fn images(target: &str) -> PathBuf {
    let root = env::var_os("TRITIUM_CUDA_IMAGES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let data = env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(env::var_os("HOME").expect("set TRITIUM_CUDA_IMAGES"))
                        .join(".local/share")
                });
            data.join("tritium").join(target)
        });
    println!("cargo:rerun-if-changed={}", root.display());
    let path = root.canonicalize().unwrap_or_else(|e| {
        panic!("missing {target} Rust images at {} ({e}). Install the matching bundle or set TRITIUM_CUDA_IMAGES", root.display())
    });
    assert!(path.is_dir(), "CUDA image root must be a directory");
    path
}

fn main() {
    tritium_build_info::emit_source_identity();
    for file in ["build.rs", "target_policy.rs"] {
        println!("cargo:rerun-if-changed={file}");
    }
    for key in [
        "TRITIUM_CUDA_BACKEND",
        "TRITIUM_OXIDE_TARGET",
        "TRITIUM_CUDA_IMAGES",
        "CUDA_COMPUTE_CAP",
        "HOME",
        "XDG_DATA_HOME",
        "TRITIUM_NVCC_FREE",
        "TRITIUM_NVCC_GATE_RUN",
        "TRITIUM_CHECK_ONLY",
        "TRITIUM_DECODE_COMPAT_PTX",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let strict = env::var_os("TRITIUM_NVCC_FREE");
    assert!(
        strict.as_ref().is_none_or(|v| v == "rust"),
        "only the Rust migration gate is supported"
    );
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        assert!(strict.is_none(), "NVCC-free gate requires real CUDA");
        return;
    }
    assert!(
        env::var_os("TRITIUM_CUDA_BACKEND").is_none_or(|v| v == "rust" || v == "auto"),
        "TRITIUM_CUDA_BACKEND expects auto or rust"
    );
    assert!(
        env::var_os("TRITIUM_DECODE_COMPAT_PTX").is_none(),
        "legacy decode image rejected"
    );
    for line in MODULES.lines() {
        let (_, key) = line.split_once(' ').expect("image declaration");
        println!("cargo:rerun-if-env-changed={key}");
        assert!(
            env::var_os(key).is_none(),
            "partial CUDA image override {key} rejected. Use TRITIUM_CUDA_IMAGES"
        );
    }
    let check = env::var_os("TRITIUM_CHECK_ONLY").is_some_and(|x| x != "0");
    assert!(
        !check || strict.is_none(),
        "NVCC-free gate requires real CUDA, no check-only builds"
    );
    assert!(
        check || env::var("CARGO_CFG_TARGET_POINTER_WIDTH").as_deref() == Ok("64"),
        "device pointers require a 64-bit host"
    );
    let target = if check { "sm_75" } else { target() };
    let (floor, pins) = match target {
        "sm_89" => (89, SM89_PINS),
        "sm_80" => (80, SM80_PINS),
        "sm_75" => (75, SM75_PINS),
        _ => unreachable!(),
    };
    println!("cargo:rustc-env=TRITIUM_IMAGE_FLOOR={floor}");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let bundle = (!check).then(|| images(target));
    if let Some(root) = &bundle {
        println!(
            "cargo:warning=CUDA Rust {target} images selected from {}",
            root.display()
        );
    }
    if env::var_os("CARGO_FEATURE_VALUE_ADAPTER").is_some() {
        let digest = match target {
            "sm_75" => "6046a88cebdc42380128921076e380a229d1cb5c2b01d592121b381570aeb073",
            "sm_80" => "cdb7fac97d2f6a616f854757ebc266196095bab9a72908a89aecdb99e0399895",
            "sm_89" => "618d7dae4693968a84139d495f26e945c74126cbe0ab6931e9c786dd44a7e1e7",
            _ => unreachable!(),
        };
        if let Some(root) = &bundle {
            embed_image(&out, "value", &root.join("value/ptx/value.ptx"), digest);
        } else {
            std::fs::write(out.join("value.ptx"), []).expect("write check-only value image");
        }
    }
    if env::var_os("CARGO_FEATURE_QSA_HALF").is_some() {
        let digest = match target {
            "sm_75" => "229c92695e32a7da63b1e0da26c97cef8852466e0997c120e152a3a46403f442",
            "sm_80" => "070e2ad8fcb2dcdba158a7a7cb59a262ec79e56c75def0b9cc11177f6dd423dc",
            "sm_89" => "aa0265eee3410ac8982b0e602ea87cde67dde921387c91d8f975c641361b8e45",
            _ => unreachable!(),
        };
        if let Some(root) = &bundle {
            embed_image(
                &out,
                "qsa_half",
                &root.join("qsa_half/ptx/qsa_half.ptx"),
                digest,
            );
        } else {
            std::fs::write(out.join("qsa_half.ptx"), []).expect("write check-only image");
        }
    }
    assert_eq!(pins.lines().count(), MODULES.lines().count());
    for (row, pin) in MODULES.lines().zip(pins.lines()) {
        let (name, _) = row.split_once(' ').unwrap();
        let (module, digest) = pin.split_once(' ').unwrap();
        assert_eq!(name, module, "image pins out of order");
        if name == "qualification"
            && env::var_os("CARGO_FEATURE_DEVICE_LOSS_QUALIFICATION").is_none()
        {
            continue;
        }
        let dest = target_policy::embedded_name(name);
        if let Some(root) = &bundle {
            let path = root.join(name).join("ptx").join(format!("{name}.ptx"));
            embed_image(&out, dest, &path, digest);
        } else {
            std::fs::write(out.join(format!("{dest}.ptx")), []).expect("write check-only PTX");
        }
        if matches!(name, "imma" | "decode") {
            println!(
                "cargo:rustc-env=TRITIUM_{}_IMAGE={}",
                name.to_ascii_uppercase(),
                if check { "check-only" } else { digest }
            );
        }
    }
}
