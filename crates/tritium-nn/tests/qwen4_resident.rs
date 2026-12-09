//! Gate (a) of the resident Qwen4 executor: a synthetic ternary checkpoint in the
//! real on-disk format (format v2, 2 planes, PLE table shards in a bf16 source
//! directory), loaded by `Qwen4TernaryResident` and by a host
//! `Qwen4MoeTextRunner` built from the same checkpoint's dequantized weights.
//!
//! The geometry is the real model's shape family at small width (H = 256, four
//! streams, DeltaNet x3 + attention, 16 experts top-4 plus the shared expert, PLE
//! on layer 1), so every kernel the 35B model runs is exercised. Checks:
//!
//! - per-layer hyper-connection state and per-token logits against the host
//!   reference (relative L2 and greedy agreement);
//! - graph replay bit-identical to eager launches;
//! - `reset` reproducing a sequence;
//! - batched prefill bit-identical to token-by-token feeding;
//!
//! each for the plain checkpoint and for its Q8_0 variant (format extension
//! `q8_0-linears`: mixer projections and the shared expert as int8 with an f16
//! scale per 32 columns, the shared expert outside the expert stack), and for both
//! with online input rotations (format extension `hadamard-rotation`: the stored
//! planes are `W R^T`, the executor feeds them `R x`, the host reference runs the
//! folded `W`).
#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use half::{bf16, f16};
use serde_json::{Value, json};
use tritium_cpu::CpuBackend;
use tritium_nn::{
    DenseLinear, Projection, Qwen4ExpertStore, Qwen4F32Embedding, Qwen4HyperConnection,
    Qwen4InputRotation, Qwen4MoeCheckpointConfig, Qwen4MoeLayer, Qwen4MoeLayerType, Qwen4MoeMixer,
    Qwen4MoeRouter, Qwen4MoeTextConfig, Qwen4Ple, Qwen4PleNgramHasher, Qwen4PleWeights,
    Qwen4ResidentLoadOptions, Qwen4SparseMoe, Qwen4TernaryCheckpoint, Qwen4TernaryResident,
    Qwen35DeltaNet, Qwen35DeltaNetWeights, Qwen35FullAttention, Qwen35FullAttentionWeights,
    SwiGluExpertStore, SwiGluMlp, qwen4_mixer_config,
};
use tritium_spec::TernaryBackend;

const REAL_CONFIG: &str = include_str!("fixtures/qwen4-35b-a3b-config.json");

const H: usize = 256;
const C: usize = 4;
const R: usize = 256;
const VOCAB: usize = 512;
const EOS: u32 = 511;
const EXPERTS: usize = 16;
const TOP_K: usize = 4;
const INTER: usize = 256;
const LAYERS: usize = 4;
const PLANES: usize = 2;
const PLE_SHARDS: usize = 2;

fn tiny_config_json() -> Value {
    let mut value: Value = serde_json::from_str(REAL_CONFIG).expect("config");
    let text = &mut value["text_config"];
    for (key, replacement) in [
        ("num_hidden_layers", json!(LAYERS)),
        ("full_attention_interval", json!(4)),
        (
            "layer_types",
            json!([
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ]),
        ),
        ("hidden_size", json!(H)),
        ("vocab_size", json!(VOCAB)),
        ("eos_token_id", json!(EOS)),
        ("bos_token_id", json!(EOS)),
        ("pad_token_id", json!(EOS)),
        ("hc_count", json!(C)),
        ("hc_lowrank", json!(R)),
        ("linear_num_key_heads", json!(2)),
        ("linear_num_value_heads", json!(4)),
        ("linear_key_head_dim", json!(128)),
        ("linear_value_head_dim", json!(128)),
        ("num_attention_heads", json!(2)),
        ("num_key_value_heads", json!(1)),
        ("head_dim", json!(256)),
        ("num_experts", json!(EXPERTS)),
        ("num_experts_per_tok", json!(TOP_K)),
        ("moe_intermediate_size", json!(INTER)),
        ("shared_expert_intermediate_size", json!(INTER)),
        ("ple_layer_ids", json!([2])),
        ("ple_embed_dim", json!(256)),
        ("ngram_vocab_size_base", json!(97)),
        ("make_ngram_vocab_size_divisible_by", json!(8)),
        ("indexer_budget", json!(64)),
    ] {
        text[key] = replacement;
    }
    value
}

fn tiny_config() -> Qwen4MoeTextConfig {
    Qwen4MoeCheckpointConfig::from_hf_config(&tiny_config_json().to_string())
        .expect("tiny config")
        .text
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// A safetensors file assembled in memory.
#[derive(Default)]
struct Writer {
    tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
}

impl Writer {
    fn add(&mut self, name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.tensors
            .insert(name.to_owned(), (dtype, shape.to_vec(), bytes));
    }

    fn bf16(&mut self, rng: &mut Rng, name: &str, shape: &[usize], scale: f32, offset: f32) {
        let len: usize = shape.iter().product();
        let bytes = (0..len)
            .flat_map(|_| {
                bf16::from_f32(offset + rng.next() * scale)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        self.add(name, "BF16", shape, bytes);
    }

    /// `[rows, cols]` Q8_0 at `<stem>.q8_0` (int8 codes) / `.q8_0_scales` (f16 per
    /// 32 columns), of the ternary tensors' magnitude.
    fn q8(&mut self, rng: &mut Rng, stem: &str, rows: usize, cols: usize) {
        let codes = (0..rows * cols)
            .map(|_| ((rng.below(255) as i32 - 127) as i8).cast_unsigned())
            .collect();
        let scale = 2.0 / (cols as f32).sqrt();
        let scales = (0..rows * cols / 32)
            .flat_map(|_| {
                f16::from_f32(scale * 0.6 * (0.75 + rng.next()) / 127.0)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        self.add(&format!("{stem}.q8_0"), "I8", &[rows, cols], codes);
        self.add(
            &format!("{stem}.q8_0_scales"),
            "F16",
            &[rows, cols / 32],
            scales,
        );
    }

    /// A mixer or shared-expert linear: Q8_0 when `q8`, else ternary.
    fn linear(&mut self, rng: &mut Rng, q8: bool, stem: &str, rows: usize, cols: usize) {
        if q8 {
            self.q8(rng, stem, rows, cols);
        } else {
            self.ternary(rng, stem, &[rows], cols);
        }
    }

    /// `[P, lead.., rows, cols]` ternary planes at `<stem>.trits_d2` / `.scales`.
    fn ternary(&mut self, rng: &mut Rng, stem: &str, lead: &[usize], cols: usize) {
        let rows: usize = lead.iter().product();
        let scale = 2.0 / (cols as f32).sqrt();
        let mut trits = Vec::with_capacity(PLANES * rows * cols / 4);
        for _ in 0..PLANES * rows * cols / 4 {
            let mut byte = 0u8;
            for pair in 0..4 {
                byte |= (rng.below(3) as u8) << (pair * 2);
            }
            trits.push(byte);
        }
        let mut scales = Vec::with_capacity(PLANES * rows * cols / 128 * 2);
        for plane in 0..PLANES {
            for _ in 0..rows * cols / 128 {
                // A large first plane and a small refinement plane, like the fit.
                let magnitude = scale * if plane == 0 { 0.6 } else { 0.25 } * (0.75 + rng.next());
                scales.extend(f16::from_f32(magnitude).to_bits().to_le_bytes());
            }
        }
        let mut trit_shape = vec![PLANES];
        trit_shape.extend_from_slice(lead);
        let mut scale_shape = trit_shape.clone();
        trit_shape.push(cols / 4);
        scale_shape.push(cols / 128);
        self.add(&format!("{stem}.trits_d2"), "U8", &trit_shape, trits);
        self.add(&format!("{stem}.scales"), "F16", &scale_shape, scales);
    }

    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, (dtype, shape, bytes)) in &self.tensors {
            header.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
            );
            offset += bytes.len();
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        for (_, _, bytes) in self.tensors.values() {
            out.extend(bytes);
        }
        fs::write(path, out).unwrap();
    }
}

/// Write a synthetic checkpoint and its bf16 source directory; return both. With
/// `q8` the mixer projections and the shared expert are Q8_0.
fn write_checkpoint(seed: u64, q8: bool) -> (PathBuf, PathBuf) {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "qwen4-resident-{seed}{}",
        if q8 { "-q8" } else { "" }
    ));
    let dir = root.join("ternary");
    let source = root.join("source");
    fs::create_dir_all(&dir).unwrap();
    fs::create_dir_all(&source).unwrap();
    let config = tiny_config();
    fs::write(source.join("config.json"), tiny_config_json().to_string()).unwrap();
    let mut rng = Rng(seed);
    let ch = C * H;
    let dn = &config.delta_net;
    let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
    let value_heads = dn.num_value_heads as usize;
    let value_width = value_heads * dn.value_head_dim as usize;
    let conv_width = 2 * key_width + value_width;
    let fa = &config.full_attention;
    let query_width = (fa.num_heads * fa.head_dim) as usize;
    let kv_width = (fa.num_key_value_heads * fa.head_dim) as usize;
    let ple = config.ple.as_ref().unwrap();
    let embed = ple.embed_dim as usize;

    let hyper = |w: &mut Writer, rng: &mut Rng, prefix: &str, inject: bool| {
        w.bf16(rng, &format!("{prefix}.hc_norm.weight"), &[ch], 0.4, 0.0);
        w.bf16(
            rng,
            &format!("{prefix}.input_mix_weight_down.weight"),
            &[R, ch],
            4.0 / (ch as f32).sqrt(),
            0.0,
        );
        w.bf16(
            rng,
            &format!("{prefix}.input_mix_weight_up.weight"),
            &[ch, R],
            4.0 / (R as f32).sqrt(),
            0.0,
        );
        if inject {
            w.bf16(
                rng,
                &format!("{prefix}.block_inject_weight.weight"),
                &[C, ch],
                4.0 / (ch as f32).sqrt(),
                0.0,
            );
        }
    };
    for (index, kind) in config.layer_types.iter().enumerate() {
        let mut w = Writer::default();
        let p = format!("model.language_model.layers.{index}");
        hyper(
            &mut w,
            &mut rng,
            &format!("{p}.attn_hyper_connection"),
            true,
        );
        hyper(&mut w, &mut rng, &format!("{p}.mlp_hyper_connection"), true);
        match kind {
            Qwen4MoeLayerType::DeltaNet => {
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.linear_attn.in_proj_qkv.weight"),
                    conv_width,
                    H,
                );
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.linear_attn.in_proj_z.weight"),
                    value_width,
                    H,
                );
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.linear_attn.out_proj.weight"),
                    H,
                    value_width,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.linear_attn.in_proj_b.weight"),
                    &[value_heads, H],
                    0.2,
                    0.0,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.linear_attn.in_proj_a.weight"),
                    &[value_heads, H],
                    0.2,
                    0.0,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.linear_attn.conv1d.weight"),
                    &[conv_width, 1, 4],
                    1.0,
                    0.0,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.linear_attn.norm.weight"),
                    &[128],
                    0.5,
                    1.0,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.linear_attn.dt_bias"),
                    &[value_heads],
                    1.0,
                    0.0,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.linear_attn.A_log"),
                    &[value_heads],
                    1.0,
                    0.0,
                );
            }
            Qwen4MoeLayerType::IndexedAttention => {
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.self_attn.q_proj.weight"),
                    2 * query_width,
                    H,
                );
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.self_attn.k_proj.weight"),
                    kv_width,
                    H,
                );
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.self_attn.v_proj.weight"),
                    kv_width,
                    H,
                );
                w.linear(
                    &mut rng,
                    q8,
                    &format!("{p}.self_attn.o_proj.weight"),
                    H,
                    query_width,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.self_attn.q_norm.weight"),
                    &[256],
                    0.4,
                    0.0,
                );
                w.bf16(
                    &mut rng,
                    &format!("{p}.self_attn.k_norm.weight"),
                    &[256],
                    0.4,
                    0.0,
                );
            }
        }
        w.ternary(
            &mut rng,
            &format!("{p}.mlp.experts.gate_up_proj"),
            &[EXPERTS, 2 * INTER],
            H,
        );
        w.ternary(
            &mut rng,
            &format!("{p}.mlp.experts.down_proj"),
            &[EXPERTS, H],
            INTER,
        );
        w.linear(
            &mut rng,
            q8,
            &format!("{p}.mlp.shared_expert.gate_proj.weight"),
            INTER,
            H,
        );
        w.linear(
            &mut rng,
            q8,
            &format!("{p}.mlp.shared_expert.up_proj.weight"),
            INTER,
            H,
        );
        w.linear(
            &mut rng,
            q8,
            &format!("{p}.mlp.shared_expert.down_proj.weight"),
            H,
            INTER,
        );
        w.bf16(
            &mut rng,
            &format!("{p}.mlp.gate.weight"),
            &[EXPERTS, H],
            0.5,
            0.0,
        );
        w.bf16(
            &mut rng,
            &format!("{p}.mlp.shared_expert_gate.weight"),
            &[1, H],
            0.2,
            0.0,
        );
        if ple.ple_index_for_layer(index).is_some() {
            let hasher = Qwen4PleNgramHasher::new(ple, config.vocab_size, 0).unwrap();
            let i64s = |values: &[i64]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.add(
                &format!("{p}.ple.ple_embedding.layer_multipliers"),
                "I64",
                &[3],
                i64s(hasher.multipliers()),
            );
            w.add(
                &format!("{p}.ple.ple_embedding.ngram_heads_vocab_sizes"),
                "I64",
                &[16],
                i64s(hasher.head_vocab_sizes()),
            );
            w.add(
                &format!("{p}.ple.ple_embedding.ngram_heads_offsets"),
                "I64",
                &[16],
                i64s(hasher.head_offsets()),
            );
            w.bf16(
                &mut rng,
                &format!("{p}.ple.key_proj.weight"),
                &[ch, embed],
                2.0 / (embed as f32).sqrt(),
                0.0,
            );
            w.bf16(
                &mut rng,
                &format!("{p}.ple.value_proj.weight"),
                &[H, embed],
                2.0 / (embed as f32).sqrt(),
                0.0,
            );
            w.bf16(
                &mut rng,
                &format!("{p}.ple.norm_key.weight"),
                &[ch],
                0.4,
                0.0,
            );
            w.bf16(
                &mut rng,
                &format!("{p}.ple.norm_query.weight"),
                &[ch],
                0.4,
                0.0,
            );
            w.bf16(
                &mut rng,
                &format!("{p}.ple.norm_conv.weight"),
                &[ch],
                0.4,
                0.0,
            );
            w.bf16(
                &mut rng,
                &format!("{p}.ple.conv1d.weight"),
                &[ch, 1, 4],
                1.0,
                0.0,
            );
            // The table goes to the source directory, split into shards.
            let rows = hasher.padded_rows() as usize;
            let head_dim = ple.head_dim() as usize;
            let mut table = Writer::default();
            for shard in 0..PLE_SHARDS {
                table.bf16(
                    &mut rng,
                    &format!("{p}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"),
                    &[rows / PLE_SHARDS, head_dim],
                    2.0,
                    0.0,
                );
            }
            table.write(&source.join("model-00001-of-00001.safetensors"));
        }
        w.write(&dir.join(format!("layer-{index:02}.safetensors")));
    }
    let mut preserved = Writer::default();
    preserved.bf16(
        &mut rng,
        "model.language_model.embed_tokens.weight",
        &[VOCAB, H],
        2.0,
        0.0,
    );
    preserved.bf16(
        &mut rng,
        "lm_head.weight",
        &[VOCAB, H],
        2.0 / (H as f32).sqrt(),
        0.0,
    );
    hyper(
        &mut preserved,
        &mut rng,
        "model.language_model.hyper_connection_mixer",
        false,
    );
    preserved.write(&dir.join("preserved.safetensors"));
    let mut manifest = json!({
        "format": "tritium.qwen4-ternary-ptq-safetensors-v2",
        "source": source.to_str().unwrap(),
        "group_size": 128,
        "scale_dtype": "float16",
        "planes": PLANES,
    });
    if q8 {
        manifest["extensions"] = json!(["q8_0-linears"]);
    }
    fs::write(dir.join("tritium-ternary.json"), manifest.to_string()).unwrap();
    (dir, source)
}

/// Declare the `hadamard-rotation` extension on a written checkpoint: every
/// ternary linear's stored planes are now `W R^T`, with one rotation per input
/// site (varying blocks across layers), and the host reference folds them back
/// with `input_basis_weights`. The Q8_0 linears of the `q8` variant (mixers and
/// the shared expert) stay unrotated; the routed experts are rotated in both,
/// except that layer 1 leaves `mlp_down` and layer 2 leaves `mlp_in` unrotated.
fn add_rotations(dir: &Path, q8: bool) {
    let path = dir.join("tritium-ternary.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let config = tiny_config();
    let dn = &config.delta_net;
    let value_width = (dn.num_value_heads * dn.value_head_dim) as usize;
    let fa = &config.full_attention;
    let query_width = (fa.num_heads * fa.head_dim) as usize;
    let mut layers = serde_json::Map::new();
    for layer in 0..LAYERS {
        let deltanet = matches!(config.layer_types[layer], Qwen4MoeLayerType::DeltaNet);
        let mixer_in_block = if layer % 2 == 0 { H } else { 128 };
        let down_block = if layer % 2 == 0 { 64 } else { INTER };
        // (stem, rows, width, block, site)
        let mut members: Vec<(&str, usize, usize, usize, u64)> = vec![
            ("mlp.experts.gate_up_proj", EXPERTS * 2 * INTER, H, 128, 2),
            ("mlp.experts.down_proj", EXPERTS * H, INTER, down_block, 3),
        ];
        if !q8 {
            if deltanet {
                members.extend([
                    ("linear_attn.in_proj_qkv.weight", 0, H, mixer_in_block, 0),
                    (
                        "linear_attn.in_proj_z.weight",
                        value_width,
                        H,
                        mixer_in_block,
                        0,
                    ),
                    (
                        "linear_attn.out_proj.weight",
                        H,
                        value_width,
                        value_width,
                        1,
                    ),
                ]);
            } else {
                members.extend([
                    (
                        "self_attn.q_proj.weight",
                        2 * query_width,
                        H,
                        mixer_in_block,
                        0,
                    ),
                    ("self_attn.k_proj.weight", 0, H, mixer_in_block, 0),
                    ("self_attn.v_proj.weight", 0, H, mixer_in_block, 0),
                    ("self_attn.o_proj.weight", H, query_width, 256, 1),
                ]);
            }
            members.extend([
                ("mlp.shared_expert.gate_proj.weight", INTER, H, 128, 2),
                ("mlp.shared_expert.up_proj.weight", INTER, H, 128, 2),
                (
                    "mlp.shared_expert.down_proj.weight",
                    H,
                    INTER,
                    down_block,
                    3,
                ),
            ]);
        }
        // The MLP sites are independent (`--rotation-sites mlp_in` or `mlp_down`):
        // layer 1 rotates only the expert input, layer 2 only the expert down input.
        members.retain(|&(_, _, _, _, site)| !matches!((layer, site), (1, 3) | (2, 2)));
        let mut entries = serde_json::Map::new();
        for (stem, rows, width, block, site) in members {
            let seed = 0x5eed_0000_u64 + 16 * layer as u64 + site;
            let rotation = Qwen4InputRotation::new(width, block, seed).unwrap();
            entries.insert(
                format!("model.language_model.layers.{layer}.{stem}"),
                json!({"shape": [rows, width], "planes": PLANES, "rotation": rotation.record()}),
            );
        }
        layers.insert(layer.to_string(), Value::Object(entries));
    }
    manifest["layers"] = Value::Object(layers);
    let mut extensions: Vec<Value> = manifest["extensions"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    extensions.push(json!("hadamard-rotation"));
    manifest["extensions"] = Value::Array(extensions);
    fs::write(&path, manifest.to_string()).unwrap();
}

fn dense(data: Vec<f32>, n_out: usize, k_in: usize) -> Projection {
    Projection::Dense(DenseLinear::new_exact(data, n_out, k_in).unwrap())
}

/// The host reference model, every weight dequantized from the checkpoint.
struct HostModel {
    config: Qwen4MoeTextConfig,
    embedding: Qwen4F32Embedding,
    layers: Vec<Qwen4MoeLayer>,
    final_mixer: Qwen4HyperConnection,
    lm_head: Projection,
}

fn host_model(checkpoint: &Qwen4TernaryCheckpoint) -> HostModel {
    let config = checkpoint.text().clone();
    let mixer_config = qwen4_mixer_config(&config);
    let ch = C * H;
    let eps = config.rms_norm_eps as f32;
    let dn = &config.delta_net;
    let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
    let value_heads = dn.num_value_heads as usize;
    let value_width = value_heads * dn.value_head_dim as usize;
    let conv_width = 2 * key_width + value_width;
    let fa = &config.full_attention;
    let query_width = (fa.num_heads * fa.head_dim) as usize;
    let kv_width = (fa.num_key_value_heads * fa.head_dim) as usize;
    let ternary = |layer: usize, stem: &str, rows: usize, cols: usize| {
        dense(
            checkpoint
                .input_basis_weights(layer, stem, rows, cols)
                .unwrap(),
            rows,
            cols,
        )
    };
    let f32s = |layer: usize, suffix: &str, shape: &[usize]| {
        checkpoint.layer_f32(layer, suffix, shape).unwrap()
    };
    let hyper = |layer: usize, which: &str| {
        Qwen4HyperConnection::new(
            C,
            H,
            R,
            eps,
            f32s(layer, &format!("{which}.hc_norm.weight"), &[ch]),
            dense(
                f32s(
                    layer,
                    &format!("{which}.input_mix_weight_down.weight"),
                    &[R, ch],
                ),
                R,
                ch,
            ),
            dense(
                f32s(
                    layer,
                    &format!("{which}.input_mix_weight_up.weight"),
                    &[ch, R],
                ),
                ch,
                R,
            ),
            dense(
                f32s(
                    layer,
                    &format!("{which}.block_inject_weight.weight"),
                    &[C, ch],
                ),
                C,
                ch,
            ),
        )
        .unwrap()
    };
    let mut layers = Vec::new();
    for (index, kind) in config.layer_types.iter().enumerate() {
        let mixer = match kind {
            Qwen4MoeLayerType::DeltaNet => Qwen4MoeMixer::DeltaNet(
                Qwen35DeltaNet::new(
                    &mixer_config,
                    Qwen35DeltaNetWeights::new(
                        ternary(index, "linear_attn.in_proj_qkv.weight", conv_width, H),
                        ternary(index, "linear_attn.in_proj_z.weight", value_width, H),
                        dense(
                            f32s(index, "linear_attn.in_proj_b.weight", &[value_heads, H]),
                            value_heads,
                            H,
                        ),
                        dense(
                            f32s(index, "linear_attn.in_proj_a.weight", &[value_heads, H]),
                            value_heads,
                            H,
                        ),
                        ternary(index, "linear_attn.out_proj.weight", H, value_width),
                        f32s(index, "linear_attn.conv1d.weight", &[conv_width, 1, 4]),
                        f32s(index, "linear_attn.norm.weight", &[128]),
                        f32s(index, "linear_attn.dt_bias", &[value_heads]),
                        f32s(index, "linear_attn.A_log", &[value_heads]),
                    ),
                )
                .unwrap(),
            ),
            Qwen4MoeLayerType::IndexedAttention => Qwen4MoeMixer::Attention(
                Qwen35FullAttention::new(
                    &mixer_config,
                    Qwen35FullAttentionWeights::new(
                        ternary(index, "self_attn.q_proj.weight", 2 * query_width, H),
                        ternary(index, "self_attn.k_proj.weight", kv_width, H),
                        ternary(index, "self_attn.v_proj.weight", kv_width, H),
                        ternary(index, "self_attn.o_proj.weight", H, query_width),
                        f32s(index, "self_attn.q_norm.weight", &[256]),
                        f32s(index, "self_attn.k_norm.weight", &[256]),
                    ),
                )
                .unwrap(),
            ),
        };
        let store = SwiGluExpertStore::from_dense_f32(
            &checkpoint
                .input_basis_weights(index, "mlp.experts.gate_up_proj", EXPERTS * 2 * INTER, H)
                .unwrap(),
            &checkpoint
                .input_basis_weights(index, "mlp.experts.down_proj", EXPERTS * H, INTER)
                .unwrap(),
            EXPERTS,
            H,
            INTER,
        )
        .unwrap();
        let store: Qwen4ExpertStore = Box::new(store);
        let moe = Qwen4SparseMoe::new(
            Qwen4MoeRouter::new(
                dense(f32s(index, "mlp.gate.weight", &[EXPERTS, H]), EXPERTS, H),
                TOP_K,
                true,
            )
            .unwrap(),
            store,
            SwiGluMlp::new(
                ternary(index, "mlp.shared_expert.gate_proj.weight", INTER, H),
                ternary(index, "mlp.shared_expert.up_proj.weight", INTER, H),
                ternary(index, "mlp.shared_expert.down_proj.weight", H, INTER),
            )
            .unwrap(),
            dense(f32s(index, "mlp.shared_expert_gate.weight", &[1, H]), 1, H),
        )
        .unwrap();
        let ple = config.ple.as_ref().unwrap();
        let ple = ple.ple_index_for_layer(index).map(|ple_index| {
            let embed = ple.embed_dim as usize;
            Qwen4Ple::new(
                &config,
                index,
                Box::new(checkpoint.ple_table(index, ple_index).unwrap()),
                Qwen4PleWeights::new(
                    dense(f32s(index, "ple.key_proj.weight", &[ch, embed]), ch, embed),
                    dense(f32s(index, "ple.value_proj.weight", &[H, embed]), H, embed),
                    f32s(index, "ple.norm_key.weight", &[ch]),
                    f32s(index, "ple.norm_query.weight", &[ch]),
                    f32s(index, "ple.norm_conv.weight", &[ch]),
                    f32s(index, "ple.conv1d.weight", &[ch, 1, 4]),
                ),
            )
            .unwrap()
        });
        layers.push(Qwen4MoeLayer {
            ple,
            attn_hyper_connection: hyper(index, "attn_hyper_connection"),
            mixer,
            mlp_hyper_connection: hyper(index, "mlp_hyper_connection"),
            moe,
        });
    }
    let preserved = |name: &str, shape: &[usize]| checkpoint.preserved_f32(name, shape).unwrap();
    let mixer = "model.language_model.hyper_connection_mixer";
    HostModel {
        embedding: Qwen4F32Embedding::new(
            preserved("model.language_model.embed_tokens.weight", &[VOCAB, H]),
            VOCAB,
            H,
        )
        .unwrap(),
        layers,
        final_mixer: Qwen4HyperConnection::new_mixer(
            C,
            H,
            R,
            eps,
            preserved(&format!("{mixer}.hc_norm.weight"), &[ch]),
            dense(
                preserved(&format!("{mixer}.input_mix_weight_down.weight"), &[R, ch]),
                R,
                ch,
            ),
            dense(
                preserved(&format!("{mixer}.input_mix_weight_up.weight"), &[ch, R]),
                ch,
                R,
            ),
        )
        .unwrap(),
        lm_head: dense(preserved("lm_head.weight", &[VOCAB, H]), VOCAB, H),
        config,
    }
}

/// Run the host model token by token, mirroring `Qwen4MoeTextRunner::run`, and
/// return each token's logits and the state after every layer.
fn host_forward(model: &HostModel, tokens: &[u32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    use tritium_nn::Qwen4TokenEmbedding;
    let backend = CpuBackend::new();
    let backend: &dyn TernaryBackend = &backend;
    enum Cache {
        DeltaNet(tritium_nn::Qwen35DeltaNetCache),
        Attention(tritium_nn::Qwen35FullAttentionCache),
    }
    let mut caches: Vec<Cache> = model
        .layers
        .iter()
        .map(|layer| match &layer.mixer {
            Qwen4MoeMixer::DeltaNet(mixer) => Cache::DeltaNet(mixer.new_cache().unwrap()),
            Qwen4MoeMixer::Attention(mixer) => Cache::Attention(mixer.new_cache(64).unwrap()),
        })
        .collect();
    let mut ple_caches: Vec<_> = model
        .layers
        .iter()
        .map(|layer| layer.ple.as_ref().map(Qwen4Ple::new_cache))
        .collect();
    let mut logits = Vec::new();
    let mut states = Vec::new();
    for (position, &token) in tokens.iter().enumerate() {
        let mut e = vec![0.0f32; H];
        model.embedding.gather(token, &mut e).unwrap();
        let mut x = vec![0.0f32; C * H];
        Qwen4HyperConnection::init_streams(C, H, &e, 1, &mut x).unwrap();
        let mut u = vec![0.0f32; H];
        let mut y = vec![0.0f32; H];
        let mut inject = vec![0.0f32; C];
        let mut per_layer = Vec::new();
        for ((layer, cache), ple_cache) in model.layers.iter().zip(&mut caches).zip(&mut ple_caches)
        {
            if let (Some(ple), Some(ple_cache)) = (&layer.ple, ple_cache.as_mut()) {
                ple.forward(backend, &[token], &mut x, ple_cache).unwrap();
            }
            layer
                .attn_hyper_connection
                .mix(backend, &x, 1, &mut u, Some(&mut inject))
                .unwrap();
            match (&layer.mixer, cache) {
                (Qwen4MoeMixer::DeltaNet(mixer), Cache::DeltaNet(state)) => {
                    mixer.forward(backend, &u, 1, state, &mut y).unwrap();
                }
                (Qwen4MoeMixer::Attention(mixer), Cache::Attention(state)) => {
                    mixer
                        .forward(backend, &u, &[position], state, &mut y)
                        .unwrap();
                }
                _ => unreachable!(),
            }
            layer
                .attn_hyper_connection
                .inject(&mut x, &y, &inject, 1)
                .unwrap();
            layer
                .mlp_hyper_connection
                .mix(backend, &x, 1, &mut u, Some(&mut inject))
                .unwrap();
            layer.moe.forward(backend, &u, 1, &mut y).unwrap();
            layer
                .mlp_hyper_connection
                .inject(&mut x, &y, &inject, 1)
                .unwrap();
            per_layer.extend_from_slice(&x);
        }
        let mut mixed = vec![0.0f32; H];
        model
            .final_mixer
            .final_mix(backend, &x, 1, &mut mixed)
            .unwrap();
        let mut row = vec![0.0f32; VOCAB];
        model.lm_head.forward(backend, &mixed, 1, &mut row).unwrap();
        logits.push(row);
        states.push(per_layer);
    }
    let _ = &model.config;
    (logits, states)
}

fn relative_l2(got: &[f32], want: &[f32]) -> f64 {
    let num: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| f64::from(g - w).powi(2))
        .sum();
    let den: f64 = want.iter().map(|w| f64::from(*w).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value >= values[best] {
            best = index;
        }
    }
    best
}

/// Includes an EOS mid-stream (resets the PLE n-gram window) and repeats.
const TOKENS: [u32; 20] = [
    5, 17, 42, 5, 17, EOS, 9, 30, 30, 300, 1, 2, 3, 400, 17, 42, 5, 99, 98, 97,
];

#[test]
fn resident_matches_the_host_reference_per_layer_and_per_token() {
    parity(false);
}

#[test]
fn q8_mixers_resident_matches_the_host_reference_per_layer_and_per_token() {
    parity(true);
}

#[test]
fn rotated_resident_matches_the_host_reference_per_layer_and_per_token() {
    parity_with(false, true);
}

#[test]
fn rotated_q8_mixers_resident_matches_the_host_reference_per_layer_and_per_token() {
    parity_with(true, true);
}

fn parity(q8: bool) {
    parity_with(q8, false);
}

fn parity_with(q8: bool, rotate: bool) {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 resident parity: no CUDA device");
        return;
    };
    // Rotated runs write their own directory (tests may run in parallel).
    let (dir, _source) = write_checkpoint(if rotate { 0x0007_5eed } else { 0x5eed }, q8);
    if rotate {
        add_rotations(&dir, q8);
    }
    let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
    assert_eq!(checkpoint.has_rotations(), rotate);
    let host = host_model(&checkpoint);
    let (host_logits, host_states) = host_forward(&host, &TOKENS);

    // Per-layer state, with the capture plan (separate inject launches).
    let options = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: true,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load(&checkpoint, &cuda, None, &options).unwrap();
    let mut worst_layer = 0.0f64;
    let mut worst_logits = 0.0f64;
    let mut agree = 0usize;
    for (position, &token) in TOKENS.iter().enumerate() {
        let logits = resident.step_logits(token).unwrap();
        let states = resident.executor().captured_layers().unwrap();
        for layer in 0..LAYERS {
            let range = layer * C * H..(layer + 1) * C * H;
            let error = relative_l2(&states[range.clone()], &host_states[position][range]);
            worst_layer = worst_layer.max(error);
            assert!(
                error < 1e-3,
                "position {position} layer {layer}: state relative L2 {error:.3e}"
            );
        }
        let error = relative_l2(&logits, &host_logits[position]);
        worst_logits = worst_logits.max(error);
        assert!(
            error < 1e-3,
            "position {position}: logits relative L2 {error:.3e}"
        );
        agree += usize::from(argmax(&logits) == argmax(&host_logits[position]));
    }
    eprintln!(
        "Qwen4 resident (q8 mixers: {q8}, rotated: {rotate}) vs host: worst layer-state rel L2 {worst_layer:.3e}, worst logits rel L2 \
         {worst_logits:.3e}, greedy agreement {agree}/{}",
        TOKENS.len()
    );
    assert_eq!(agree, TOKENS.len(), "greedy disagreement");

    // The fused production plan, graph-replayed and eager, against the same host.
    let options = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: false,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load(&checkpoint, &cuda, None, &options).unwrap();
    let mut graphed = Vec::new();
    for &token in &TOKENS {
        graphed.push(resident.step_logits(token).unwrap());
    }
    resident.reset().unwrap();
    resident.executor_mut().set_graphs(false);
    for (position, &token) in TOKENS.iter().enumerate() {
        let eager = resident.step_logits(token).unwrap();
        assert_eq!(
            eager, graphed[position],
            "position {position}: graph replay differs from eager"
        );
        let error = relative_l2(&eager, &host_logits[position]);
        assert!(
            error < 1e-3,
            "fused plan position {position}: logits relative L2 {error:.3e}"
        );
    }

    // Greedy generation equals the argmax chain of step_logits, and reset replays.
    resident.executor_mut().set_graphs(true);
    let generated = resident.generate(&TOKENS[..6], 8).unwrap();
    let again = resident.generate(&TOKENS[..6], 8).unwrap();
    assert_eq!(generated, again, "reset does not reproduce the sequence");
    resident.reset().unwrap();
    for &token in &TOKENS[..5] {
        resident.feed(token).unwrap();
    }
    let mut next = argmax(&resident.step_logits(TOKENS[5]).unwrap()) as u32;
    for &want in &generated {
        assert_eq!(next, want);
        next = argmax(&resident.step_logits(next).unwrap()) as u32;
    }
}

/// Batched prefill (row-batched chunks) against token-by-token feeding on the
/// same executor: the logits after the prompt and every later decode step must
/// be bit-identical, for several chunk sizes (one chunk, chunk boundaries inside
/// the prompt, single-row chunks).
#[test]
fn batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity(false);
}

#[test]
fn q8_mixers_batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity(true);
}

#[test]
fn rotated_batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity_with(false, true);
}

#[test]
fn rotated_q8_mixers_batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity_with(true, true);
}

fn prefill_parity(q8: bool) {
    prefill_parity_with(q8, false);
}

fn prefill_parity_with(q8: bool, rotate: bool) {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 batched prefill: no CUDA device");
        return;
    };
    let (dir, _source) = write_checkpoint(if rotate { 0x0007_ba7c } else { 0xba7c }, q8);
    if rotate {
        add_rotations(&dir, q8);
    }
    let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
    assert_eq!(checkpoint.has_rotations(), rotate);
    let options = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: false,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load(&checkpoint, &cuda, None, &options).unwrap();
    assert!(
        resident.executor().batched_prefill(),
        "batched prefill unavailable"
    );

    // Reference: one decode step per prompt token, then 8 greedy steps.
    let continuation = |resident: &mut Qwen4TernaryResident, first: &[f32]| {
        let mut logits = vec![first.to_vec()];
        let mut next = argmax(first) as u32;
        for _ in 0..8 {
            let row = resident.step_logits(next).unwrap();
            next = argmax(&row) as u32;
            logits.push(row);
        }
        logits
    };
    resident.reset().unwrap();
    for &token in &TOKENS[..TOKENS.len() - 1] {
        resident.feed(token).unwrap();
    }
    let last = resident.step_logits(TOKENS[TOKENS.len() - 1]).unwrap();
    let want = continuation(&mut resident, &last);

    for chunk in [tritium_cuda::QWEN4_PREFILL_CHUNK, 7, 1, 4] {
        resident.executor_mut().set_prefill_chunk(chunk);
        resident.reset().unwrap();
        let last = resident.prefill_logits(&TOKENS).unwrap();
        let got = continuation(&mut resident, &last);
        for (step, (got, want)) in got.iter().zip(&want).enumerate() {
            let worst = got
                .iter()
                .zip(want)
                .map(|(g, w)| (g - w).abs() / w.abs().max(1e-6))
                .fold(0.0f32, f32::max);
            assert!(
                got == want,
                "chunk {chunk}, step {step}: batched prefill differs from token-by-token \
                 (max rel diff {worst:.3e})"
            );
        }
        eprintln!(
            "chunk {chunk}: batched prefill logits and 8 greedy steps bit-identical to \
             token-by-token"
        );
    }
    // Generation through `prefill` (batched) matches the token-by-token argmax chain.
    resident
        .executor_mut()
        .set_prefill_chunk(tritium_cuda::QWEN4_PREFILL_CHUNK);
    let generated = resident.generate(&TOKENS, 9).unwrap();
    let chain: Vec<u32> = want.iter().map(|row| argmax(row) as u32).collect();
    assert_eq!(generated, chain, "batched generate differs");
}
