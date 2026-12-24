//! Engine contract v1 goldens (ADR 0200 §1, §2, §6): `--identify` and
//! `--probe` outputs for tiny synthetic fixtures, compared with the checked-in
//! files under `docs/serving/contract-v1/`.
//!
//! Fixtures are built here from manifests and minimal container headers (a few
//! KB in all); no model weights are involved. Paths are normalised to
//! `<fixtures>`. Regenerate the goldens with
//! `TRITIUM_BLESS_CONTRACT=1 cargo test -p tritium-serve --features serve --test identify_contract`.
//!
//! Build flavours: `identify-*.json` and `probe-*.json` are what a CPU-only
//! build prints. `identify-*-cuda.json` are what a cuda build prints for the
//! cases where the flavour changes the answer ([`CUDA_IDENTIFY_CASES`]); every
//! other case must identify the same on both, which a test checks. Both sets
//! are compared whatever features the test runs with.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use tritium_format::{GgufValue, TensorOut, write_gguf};
use tritium_serve::identify::{Binary, identify_for};

const FIXTURE_TOKEN: &str = "<fixtures>";

fn goldens() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/serving/contract-v1")
}

struct Fixtures(PathBuf);

impl Drop for Fixtures {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Fixtures {
    fn build(label: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("tritium-identify-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let fixtures = Self(root);
        fixtures.qwen4();
        fixtures.bundle();
        fixtures.ggufs();
        fixtures.trits();
        fixtures.others();
        fixtures
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        let path = self.path(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn json(&self, name: &str, value: &serde_json::Value) {
        self.write(name, &serde_json::to_vec_pretty(value).unwrap());
    }

    /// A header-only Qwen4-35B-A3B checkpoint: the real source `config.json`
    /// (`tritium-nn`'s fixture) and empty safetensors headers.
    fn qwen4(&self) {
        let config = std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tritium-nn/tests/fixtures/qwen4-35b-a3b-config.json"),
        )
        .unwrap();
        self.write("qwen4-source/config.json", &config);
        self.json(
            "qwen4-source/generation_config.json",
            &serde_json::json!({"eos_token_id": [248046, 248044]}),
        );
        self.write("qwen4-source/tokenizer-compat/tokenizer.json", b"{}");
        self.write("qwen4-source/tokenizer-compat/tokenizer_config.json", b"{}");
        self.write(
            "qwen4-source/tokenizer-compat/chat_template.jinja",
            b"{{ messages }}",
        );
        let manifest = serde_json::json!({
            "format": "tritium.qwen4-ternary-ptq-safetensors-v2",
            "source": self.path("qwen4-source"),
            "group_size": 128,
            "scale_dtype": "float16",
            "planes": 2,
            "layers_written": 40,
        });
        // An empty safetensors file: an 8-byte header length and `{}`.
        let mut empty = 2u64.to_le_bytes().to_vec();
        empty.extend_from_slice(b"{}");
        for dir in ["qwen4", "qwen4-incomplete"] {
            self.json(&format!("{dir}/tritium-ternary.json"), &manifest);
        }
        for index in 0..40 {
            self.write(&format!("qwen4/layer-{index:02}.safetensors"), &empty);
        }
        self.write("qwen4/preserved.safetensors", &empty);
    }

    /// A schema-v3 bundle manifest over a small hybrid config.
    fn bundle(&self) {
        self.json(
            "bundle/tritium.json",
            &serde_json::json!({
                "schema_version": 3,
                "artifact_kind": "qwen3.6-language-mtp-salt-v2-hf-bundle",
                "complete_model": false,
                "packing": "b3",
                "admission_id": "tsc1_fixture",
                "source_revision": "fixture",
                "profiles": {
                    "compact-v1": {
                        "file": "compact.tsalt2",
                        "package_id": "trp1_fixture_compact",
                        "resident_bytes": 4096,
                        "serialized_bytes": 4000
                    },
                    "near-lossless-v1": {
                        "file": "near-lossless.tsalt2",
                        "package_id": "trp1_fixture_near",
                        "resident_bytes": 8192,
                        "serialized_bytes": 8000
                    }
                }
            }),
        );
        self.json(
            "bundle/config.json",
            &serde_json::json!({
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4,
                    "max_position_embeddings": 4096
                }
            }),
        );
        let mut package = b"TSLT2PKG".to_vec();
        package.resize(64, 0);
        self.write("bundle/compact.tsalt2", &package);
        self.write("bundle/chat_template.jinja", b"{{ messages }}");
    }

    fn ggufs(&self) {
        let mut bitnet = BTreeMap::new();
        let text = |s: &str| GgufValue::String(s.to_owned());
        bitnet.insert("general.architecture".to_owned(), text("bitnet-b1.58"));
        for (key, value) in [
            ("block_count", 2u32),
            ("embedding_length", 128),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("feed_forward_length", 256),
            ("context_length", 4096),
        ] {
            bitnet.insert(format!("bitnet-b1.58.{key}"), GgufValue::U32(value));
        }
        bitnet.insert(
            "bitnet-b1.58.rope.freq_base".to_owned(),
            GgufValue::F32(500_000.0),
        );
        bitnet.insert(
            "bitnet-b1.58.attention.layer_norm_rms_epsilon".to_owned(),
            GgufValue::F32(1e-5),
        );
        // One 256-weight I2_S tensor: 64 packed bytes + an f32 scale.
        let i2s = [0u8; 68];
        let embedding = [0u8; 128 * 2 * 4];
        let tensors = [
            TensorOut {
                name: "token_embd.weight".to_owned(),
                dims: vec![128, 2],
                ggml_type: 0,
                data: &embedding,
            },
            TensorOut {
                name: "blk.0.attn_q.weight".to_owned(),
                dims: vec![256, 1],
                ggml_type: tritium_format::GGML_TYPE_I2_S,
                data: &i2s,
            },
        ];
        self.write("bitnet.gguf", &write_gguf(3, &bitnet, &tensors).unwrap());
        let only_f32 = &tensors[..1];
        let mut llama = BTreeMap::new();
        llama.insert("general.architecture".to_owned(), text("llama"));
        self.write("llama.gguf", &write_gguf(3, &llama, only_f32).unwrap());
        let mut qwen35 = BTreeMap::new();
        qwen35.insert("general.architecture".to_owned(), text("qwen35"));
        self.write("qwen35.gguf", &write_gguf(3, &qwen35, only_f32).unwrap());
    }

    fn trits(&self) {
        let package = |manifest: ciborium::Value| {
            let mut cbor = Vec::new();
            ciborium::ser::into_writer(&manifest, &mut cbor).unwrap();
            tritium_format::write_trit_package(&cbor, &[]).unwrap()
        };
        let text = |s: &str| ciborium::Value::Text(s.to_owned());
        self.write(
            "calibration-cache.trit",
            &package(ciborium::Value::Array(vec![
                text("tritium.calibration-cache.v1"),
                ciborium::Value::Map(Vec::new()),
            ])),
        );
        self.write(
            "typed.trit",
            &package(ciborium::Value::Map(vec![
                (text("levels"), ciborium::Value::Array(Vec::new())),
                (
                    text("schema"),
                    ciborium::Value::Map(vec![
                        (text("major"), ciborium::Value::Integer(1.into())),
                        (text("minor"), ciborium::Value::Integer(0.into())),
                    ]),
                ),
                (text("architecture"), text("fixture")),
            ])),
        );
    }

    fn others(&self) {
        self.write("random.bin", b"not a model, just some bytes\n");
        let mut package = b"TSLT2PKG".to_vec();
        package.resize(64, 0);
        self.write("salt-v2.tsalt2", &package);
        self.write("converted/model.tslb", b"TSLB");
        self.write("converted/config.json", b"{}");
    }
}

/// The goldens' wording for a missing file. Other platforms word os error 2
/// differently (Windows: "The system cannot find the file specified.").
const NOT_FOUND: &str = "No such file or directory (os error 2)";

/// Replace the fixture root in pretty-printed JSON with `<fixtures>`. JSON
/// escapes `\`, so on Windows the root appears with doubled backslashes; the
/// fixture-relative rest of each path is written with `/`, and the platform's
/// wording of a missing file becomes [`NOT_FOUND`], so one set of goldens
/// holds on every platform.
fn normalise(text: &str, root: &Path) -> String {
    let text = text.replace(&std::io::Error::from_raw_os_error(2).to_string(), NOT_FOUND);
    let escaped = serde_json::to_string(&root.display().to_string()).unwrap();
    let escaped = &escaped[1..escaped.len() - 1];
    let mut parts = text.split(escaped);
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        out.push_str(FIXTURE_TOKEN);
        let end = part.find('"').unwrap_or(part.len());
        out.push_str(&part[..end].replace("\\\\", "/"));
        out.push_str(&part[end..]);
    }
    out
}

#[test]
fn normalise_matches_json_escaped_windows_paths() {
    let windows = Path::new(r"C:\Users\RUNNER~1\AppData\Local\Temp\tritium-identify-probe-1");
    let text = "{\n  \"path\": \"C:\\\\Users\\\\RUNNER~1\\\\AppData\\\\Local\\\\Temp\\\\tritium-identify-probe-1\\\\converted\\\\model.tslb\"\n}\n";
    assert_eq!(
        normalise(text, windows),
        "{\n  \"path\": \"<fixtures>/converted/model.tslb\"\n}\n"
    );
    let unix = Path::new("/tmp/tritium-identify-probe-1");
    assert_eq!(
        normalise(
            "[\"--bundle\", \"/tmp/tritium-identify-probe-1/bundle\"]",
            unix
        ),
        "[\"--bundle\", \"<fixtures>/bundle\"]"
    );
}

fn check(name: &str, actual: &str) {
    let path = goldens().join(name);
    if std::env::var_os("TRITIUM_BLESS_CONTRACT").is_some() {
        std::fs::create_dir_all(goldens()).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (bless with TRITIUM_BLESS_CONTRACT=1)",
            path.display()
        )
    });
    assert_eq!(
        expected, actual,
        "{name} drifted from the contract-v1 golden (bless with TRITIUM_BLESS_CONTRACT=1 after an ADR-allowed change)"
    );
}

const IDENTIFY_CASES: &[(&str, &str)] = &[
    ("qwen4", "identify-qwen4-ternary.json"),
    ("qwen4-incomplete", "identify-refuse-qwen4-incomplete.json"),
    ("bitnet.gguf", "identify-bitnet-gguf.json"),
    ("bundle", "identify-salt-bundle-v3.json"),
    ("qwen35.gguf", "identify-qwen35-gguf.json"),
    ("typed.trit", "identify-typed-trit.json"),
    ("converted", "identify-converted.json"),
    ("salt-v2.tsalt2", "identify-salt-v2-package.json"),
    (
        "calibration-cache.trit",
        "identify-refuse-calibration-cache.json",
    ),
    ("random.bin", "identify-refuse-random-file.json"),
    ("llama.gguf", "identify-refuse-gguf-arch.json"),
];

// The public weight count includes the manifest itself. The synthetic
// source path is encoded in that file. Check actual bytes first and
// normalize only that string's JSON length to the original fixture root.
// A change elsewhere in the manifest still changes the golden comparison.
fn normalise_qwen4_bytes(fixtures: &Fixtures, json: &mut serde_json::Value) {
    let dir = fixtures.path("qwen4");
    let manifest = std::fs::read(dir.join("tritium-ternary.json")).unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
    let source = serde_json::to_vec(&parsed["source"]).unwrap();
    assert_eq!(
        source,
        serde_json::to_vec(&fixtures.path("qwen4-source")).unwrap()
    );
    let original =
        serde_json::to_vec("/tmp/tritium-identify-identify-0000000/qwen4-source").unwrap();
    let actual = json["memory"]["weights_bytes"].as_u64().unwrap();
    // Read all files independently of the engine's metadata walk.
    let on_disk: u64 = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| std::fs::read(entry.unwrap().path()).unwrap().len() as u64)
        .sum();
    assert_eq!(
        actual, on_disk,
        "Qwen4 fixture must charge every physical byte"
    );
    json["memory"]["weights_bytes"] = (actual - source.len() as u64 + original.len() as u64).into();
}

#[test]
fn qwen4_byte_accounting_tracks_real_manifest_edits() {
    let fixtures = Fixtures::build("identify-extra-long-root");
    let path = fixtures.path("qwen4");
    let read = || {
        let mut value = identify_for(&path, Binary { cuda: false })
            .unwrap()
            .to_json();
        let actual = value["memory"]["weights_bytes"].as_u64().unwrap();
        normalise_qwen4_bytes(&fixtures, &mut value);
        (actual, value["memory"]["weights_bytes"].as_u64().unwrap())
    };
    let before = read();
    let manifest = path.join("tritium-ternary.json");
    let mut bytes = std::fs::read(&manifest).unwrap();
    bytes.extend_from_slice(b"   ");
    std::fs::write(manifest, bytes).unwrap();
    assert_eq!(read(), (before.0 + 3, before.1 + 3));
}

/// Goldens are for a CPU-only build, whatever features this test runs with.
#[test]
fn identify_goldens() {
    let fixtures = Fixtures::build("identify");
    for (input, golden) in IDENTIFY_CASES {
        let identity = identify_for(&fixtures.path(input), Binary { cuda: false })
            .unwrap_or_else(|e| panic!("{input}: {e}"));
        let mut value = identity.to_json();
        if *input == "qwen4" {
            normalise_qwen4_bytes(&fixtures, &mut value);
        }
        let json = serde_json::to_string_pretty(&value).unwrap() + "\n";
        check(golden, &normalise(&json, &fixtures.0));
    }
}

/// The cases whose identity depends on the build flavour, with the golden a
/// cuda build prints: it serves Qwen4 (`--source`) and launches the gpu tier.
const CUDA_IDENTIFY_CASES: &[(&str, &str)] = &[
    ("qwen4", "identify-qwen4-ternary-cuda.json"),
    ("bitnet.gguf", "identify-bitnet-gguf-cuda.json"),
    ("bundle", "identify-salt-bundle-v3-cuda.json"),
];

/// Goldens for a cuda build, whatever features this test runs with.
#[test]
fn identify_goldens_for_a_cuda_build() {
    let fixtures = Fixtures::build("identify-cuda");
    let identity = |input: &str, cuda: bool| {
        let mut value = identify_for(&fixtures.path(input), Binary { cuda })
            .unwrap_or_else(|e| panic!("{input}: {e}"))
            .to_json();
        if input == "qwen4" {
            normalise_qwen4_bytes(&fixtures, &mut value);
        }
        normalise(
            &(serde_json::to_string_pretty(&value).unwrap() + "\n"),
            &fixtures.0,
        )
    };
    for (input, _) in IDENTIFY_CASES {
        let (cpu, cuda) = (identity(input, false), identity(input, true));
        match CUDA_IDENTIFY_CASES.iter().find(|(case, _)| case == input) {
            Some((_, golden)) => {
                assert_ne!(
                    cpu, cuda,
                    "{input}: same on both flavours; drop its cuda golden"
                );
                check(golden, &cuda);
            }
            None => assert_eq!(
                cpu, cuda,
                "{input}: depends on the flavour; add a cuda golden"
            ),
        }
    }
}

/// A cuda build serves Qwen4 through `--source`, greedy only, at the served
/// 2,048-token tier; a CPU build refuses it with the reason.
#[test]
fn qwen4_is_served_only_by_a_cuda_build() {
    let fixtures = Fixtures::build("qwen4-flavours");
    let path = fixtures.path("qwen4");
    let cpu = identify_for(&path, Binary { cuda: false })
        .unwrap()
        .to_json();
    assert_eq!(cpu["supported"], false);
    assert!(
        cpu["reason"]
            .as_str()
            .unwrap()
            .contains("needs a cuda build")
    );
    assert_eq!(cpu["launch"], serde_json::json!({}));
    let cuda = identify_for(&path, Binary { cuda: true })
        .unwrap()
        .to_json();
    assert_eq!(cuda["supported"], true);
    assert_eq!(cuda["reason"], serde_json::Value::Null);
    assert_eq!(
        cuda["launch"],
        serde_json::json!({"gpu": ["--source", path, "--backend", "cuda", "--ctx", "2048"]})
    );
    for json in [&cpu, &cuda] {
        assert_eq!(
            json["capabilities"]["sampling"],
            serde_json::json!(["greedy"])
        );
        assert_eq!(json["capabilities"]["tools"], false);
        assert_eq!(json["capabilities"]["logprobs"], false);
        assert_eq!(json["context"]["tiers"][0]["name"], "gpu");
        assert_eq!(json["context"]["tiers"][0]["max_ctx"], 2048);
    }
    // A checkpoint whose source lacks the chat template cannot be served.
    std::fs::remove_file(fixtures.path("qwen4-source/tokenizer-compat/chat_template.jinja"))
        .unwrap();
    let missing = identify_for(&path, Binary { cuda: true })
        .unwrap()
        .to_json();
    assert_eq!(missing["supported"], false);
    assert!(
        missing["reason"]
            .as_str()
            .unwrap()
            .contains("chat_template.jinja"),
        "{missing}"
    );
}

#[test]
fn identify_reports_the_contract_shape() {
    let fixtures = Fixtures::build("shape");
    for (input, cuda) in IDENTIFY_CASES
        .iter()
        .flat_map(|(input, _)| [(*input, false), (*input, true)])
    {
        let json = identify_for(&fixtures.path(input), Binary { cuda })
            .unwrap()
            .to_json();
        assert_eq!(json["schema"], "tritium-identify/1");
        assert_eq!(json["contract_version"], 1);
        for key in [
            "path",
            "supported",
            "reason",
            "format",
            "family",
            "architecture",
            "quant",
            "params_b",
            "level",
            "devices",
            "requires",
            "capabilities",
            "memory",
            "context",
            "launch",
        ] {
            assert!(json.get(key).is_some(), "{input}: missing {key}");
        }
        // An unsupported identity always says why and offers no launch.
        if json["supported"] == false {
            assert!(json["reason"].is_string(), "{input}: no reason");
            assert_eq!(json["launch"], serde_json::json!({}), "{input}");
        } else {
            assert!(json["reason"].is_null(), "{input}");
        }
    }
}

#[test]
fn cuda_binaries_also_launch_the_gpu_tier() {
    let fixtures = Fixtures::build("cuda");
    let json = identify_for(&fixtures.path("bitnet.gguf"), Binary { cuda: true })
        .unwrap()
        .to_json();
    assert_eq!(
        json["launch"]["gpu"],
        serde_json::json!([
            "--model",
            fixtures.path("bitnet.gguf"),
            "--backend",
            "cuda",
            "--ctx",
            "4096"
        ])
    );
}

#[cfg(all(feature = "serve", not(feature = "cuda")))]
mod binary {
    use super::*;
    use std::process::Command;

    fn run(args: &[&std::ffi::OsStr]) -> std::process::Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_tritium-serve"));
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("TRITIUM_") {
                command.env_remove(name);
            }
        }
        command.args(args).output().expect("run tritium-serve")
    }

    /// The version line carries the build's source identity; the goldens do not.
    fn probe_text(output: &std::process::Output, root: &Path) -> String {
        assert!(output.status.success(), "{output:?}");
        let mut json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        json["version"] = "<version>".into();
        json["version_line"] = "<version_line>".into();
        normalise(&(serde_json::to_string_pretty(&json).unwrap() + "\n"), root)
    }

    #[test]
    fn probe_goldens() {
        let fixtures = Fixtures::build("probe");
        let bundle = fixtures.path("bundle");
        let bitnet = fixtures.path("bitnet.gguf");
        let cache = fixtures.path("calibration-cache.trit");
        let qwen4 = fixtures.path("qwen4");
        let cases: [(&str, Vec<&std::ffi::OsStr>); 5] = [
            ("probe-plain.json", vec!["--probe".as_ref()]),
            (
                "probe-bundle.json",
                vec!["--probe".as_ref(), "--bundle".as_ref(), bundle.as_os_str()],
            ),
            (
                "probe-source-bitnet-gguf.json",
                vec!["--probe".as_ref(), "--source".as_ref(), bitnet.as_os_str()],
            ),
            (
                "probe-source-refuse-calibration-cache.json",
                vec!["--probe".as_ref(), "--source".as_ref(), cache.as_os_str()],
            ),
            (
                "probe-source-qwen4-ternary.json",
                vec!["--probe".as_ref(), "--source".as_ref(), qwen4.as_os_str()],
            ),
        ];
        for (golden, args) in cases {
            let mut text = probe_text(&run(&args), &fixtures.0);
            if golden == "probe-source-qwen4-ternary.json" {
                let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
                normalise_qwen4_bytes(&fixtures, &mut json["identify"]);
                text = serde_json::to_string_pretty(&json).unwrap() + "\n";
            }
            check(golden, &text);
        }
    }

    #[test]
    fn identify_flag_matches_the_library_and_exits_zero() {
        let fixtures = Fixtures::build("flag");
        for (input, _) in IDENTIFY_CASES {
            let path = fixtures.path(input);
            let output = run(&["--identify".as_ref(), path.as_os_str()]);
            assert_eq!(output.status.code(), Some(0), "{input}: {output:?}");
            let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            let library = tritium_serve::identify::identify(&path).unwrap().to_json();
            assert_eq!(json, library, "{input}");
        }
    }

    #[test]
    fn identify_flag_fails_only_on_unreadable_paths() {
        let output = run(&["--identify".as_ref(), "/nonexistent/tritium-model".as_ref()]);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let output = run(&["--identify".as_ref()]);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
    }

    fn stderr(output: &std::process::Output) -> String {
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    /// `--source` refuses what this build cannot serve with the `--identify`
    /// reason, before any model or device work: Qwen4 as `backend_unavailable`
    /// (a cuda build serves it), the rest as `model_invalid`.
    #[test]
    fn source_refuses_what_this_build_cannot_serve() {
        let fixtures = Fixtures::build("source");
        for (input, code, needle) in [
            ("qwen4", 3, "fatal[backend_unavailable]: --source"),
            ("qwen4", 3, "Qwen4 needs a cuda build"),
            ("qwen4-incomplete", 5, "fatal[model_invalid]: --source"),
            (
                "qwen35.gguf",
                5,
                "qwen35 GGUF: not yet served by this binary",
            ),
            ("calibration-cache.trit", 5, "calibration cache"),
            ("random.bin", 5, "not a recognised model file"),
            ("converted", 5, "serve it with --converted"),
        ] {
            let path = fixtures.path(input);
            let output = run(&["--source".as_ref(), path.as_os_str()]);
            assert_eq!(output.status.code(), Some(code), "{input}: {output:?}");
            assert!(stderr(&output).contains(needle), "{input}: {output:?}");
        }
        let output = run(&["--source".as_ref(), "/nonexistent/tritium-model".as_ref()]);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
    }

    /// `--source` is one of the exclusive model sources, loopback only, and
    /// serves a BitNet GGUF exactly as `--model` would.
    #[test]
    fn source_dispatches_like_the_matching_flag() {
        let fixtures = Fixtures::build("source-dispatch");
        let bitnet = fixtures.path("bitnet.gguf");
        let output = run(&[
            "--source".as_ref(),
            bitnet.as_os_str(),
            "--model".as_ref(),
            bitnet.as_os_str(),
        ]);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(stderr(&output).contains("provide exactly one of --source <path>"));
        let output = run(&[
            "--source".as_ref(),
            bitnet.as_os_str(),
            "--host".as_ref(),
            "0.0.0.0".as_ref(),
        ]);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(stderr(&output).contains("--source requires loopback --host"));
        // The header-only fixture has no weights, so the `--model` loader
        // refuses it: the same failure `--model` gives, before any listener.
        let by_source = run(&["--source".as_ref(), bitnet.as_os_str()]);
        let by_model = run(&["--model".as_ref(), bitnet.as_os_str()]);
        assert_eq!(by_source.status.code(), Some(5), "{by_source:?}");
        assert_eq!(by_source.status.code(), by_model.status.code());
        assert_eq!(stderr(&by_source), stderr(&by_model));
    }
}

/// A cuda build serves Qwen4 through `--source`. These run the real binary
/// with no device visible: identification and launch validation happen
/// before any device work, so they need no GPU.
#[cfg(feature = "cuda")]
mod cuda_binary {
    use super::*;
    use std::process::Command;

    fn run(args: &[&std::ffi::OsStr]) -> std::process::Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_tritium-serve"));
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("TRITIUM_") {
                command.env_remove(name);
            }
        }
        command.env("CUDA_VISIBLE_DEVICES", "");
        command.args(args).output().expect("run tritium-serve")
    }

    #[test]
    fn identify_flag_reports_qwen4_served() {
        let fixtures = Fixtures::build("cuda-flag");
        let path = fixtures.path("qwen4");
        let output = run(&["--identify".as_ref(), path.as_os_str()]);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(json["supported"], true, "{json}");
        assert_eq!(
            json["launch"]["gpu"],
            serde_json::json!(["--source", path, "--backend", "cuda", "--ctx", "2048"])
        );
        assert_eq!(
            json,
            identify_for(&path, Binary { cuda: true })
                .unwrap()
                .to_json()
        );
    }

    #[test]
    fn qwen4_source_validates_the_launch_before_loading() {
        let fixtures = Fixtures::build("cuda-launch");
        let path = fixtures.path("qwen4");
        for (extra, needle) in [
            (&["--backend", "cpu"][..], "Qwen4 needs --backend cuda"),
            (
                &["--backend", "cuda", "--ctx", "4096"],
                "--ctx must be in 1..=2048",
            ),
            (&["--backend", "cuda", "--spec", "lookup"], "Qwen4 forbids"),
            (
                &["--backend", "cuda", "--batch-slots", "2"],
                "Qwen4 forbids",
            ),
            (
                &["--backend", "cuda", "--host", "0.0.0.0"],
                "--source requires loopback",
            ),
        ] {
            let mut args = vec!["--source".as_ref(), path.as_os_str()];
            args.extend(extra.iter().map(std::ffi::OsStr::new));
            let output = run(&args);
            assert_eq!(output.status.code(), Some(1), "{extra:?}: {output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(needle),
                "{extra:?}: {output:?}"
            );
        }
        // The header-only fixture passes --identify but has no real tokenizer:
        // the shared loader (`qwen4::open`) refuses it before any device work.
        let output = run(&[
            "--source".as_ref(),
            path.as_os_str(),
            "--backend".as_ref(),
            "cuda".as_ref(),
        ]);
        assert_eq!(output.status.code(), Some(5), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("fatal[model_invalid]: --source"),
            "{output:?}"
        );
    }
}
