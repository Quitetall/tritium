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
//! folded `W`), and the host-reference and batched-prefill checks again for both
//! with low-rank corrections on every projection (format extension
//! `lowrank-correction`; the host reference folds `U V` into the dense weights, the
//! executor runs the two correction launches on the unrotated input).
//!
//! The `expert_extra_planes` tests (ignored by default: they need the GPU and
//! fail without one) repeat the host-reference and batched-prefill gates on a
//! copy with the `expert-extra-planes` extension, selected experts at three
//! planes: `cargo test -p tritium-nn --features cuda --test qwen4_resident --
//! --ignored expert_extra_planes`. Their premise, that the extra planes move the
//! host reference well past the parity tolerance, is checked without a device by
//! `expert_extra_planes_move_the_host_reference`. The `lowrank_expert_extra_planes_*`
//! tests repeat them with low-rank corrections on every projection as well (the
//! routed experts' correction after their extra planes), and the `qsa_*` tests
//! below include both extensions under indexed attention. The `rotated_*` tests
//! with extra planes and low-rank corrections run every weight-borne extension
//! at once (`rotated_expert_extra_planes_with_lowrank_corrections_on_the_host`
//! checks the folding order without a device).
//!
//! The `qsa_*` tests (ignored: run them with `--ignored` on a free GPU) load the
//! same checkpoint with the real indexer budget (2048 tokens, 4-token blocks)
//! through `Qwen4TernaryResident::load_qsa` and check it past the budget: against
//! the host runner with its QSA indexers bound, batched prefill against
//! token-by-token feeding, and the dense regime against the dense executor.
//! Two more drive the selection kernels directly, without a model: the top-k
//! kernel on crafted tied scores and the score kernel on random keys, and the
//! indexer kernels over a chunked sequence, each against the host reference.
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

/// Every projection a low-rank correction can add to in a layer of `kind`:
/// `(stem, stacked experts, rows, cols)`.
fn lowrank_sites(kind: Qwen4MoeLayerType) -> Vec<(&'static str, Option<usize>, usize, usize)> {
    let config = tiny_config();
    let dn = &config.delta_net;
    let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
    let value_width = (dn.num_value_heads * dn.value_head_dim) as usize;
    let fa = &config.full_attention;
    let query_width = (fa.num_heads * fa.head_dim) as usize;
    let kv_width = (fa.num_key_value_heads * fa.head_dim) as usize;
    let mut sites = match kind {
        Qwen4MoeLayerType::DeltaNet => vec![
            (
                "linear_attn.in_proj_qkv.weight",
                None,
                2 * key_width + value_width,
                H,
            ),
            ("linear_attn.in_proj_z.weight", None, value_width, H),
            ("linear_attn.out_proj.weight", None, H, value_width),
        ],
        Qwen4MoeLayerType::IndexedAttention => vec![
            ("self_attn.q_proj.weight", None, 2 * query_width, H),
            ("self_attn.k_proj.weight", None, kv_width, H),
            ("self_attn.v_proj.weight", None, kv_width, H),
            ("self_attn.o_proj.weight", None, H, query_width),
        ],
    };
    sites.extend([
        ("mlp.shared_expert.gate_proj.weight", None, INTER, H),
        ("mlp.shared_expert.up_proj.weight", None, INTER, H),
        ("mlp.shared_expert.down_proj.weight", None, H, INTER),
        ("mlp.experts.gate_up_proj", Some(EXPERTS), 2 * INTER, H),
        ("mlp.experts.down_proj", Some(EXPERTS), H, INTER),
    ]);
    sites
}

/// [`write_checkpoint_with`] without low-rank corrections.
fn write_checkpoint(seed: u64, q8: bool) -> (PathBuf, PathBuf) {
    write_checkpoint_with(seed, q8, 0)
}

/// Write a synthetic checkpoint and its bf16 source directory; return both. With
/// `q8` the mixer projections and the shared expert are Q8_0. With `lowrank > 0`
/// every projection of [`lowrank_sites`] also gets a rank-`lowrank` correction
/// (`U V` about a quarter of the weights' magnitude; the base weights do not
/// depend on `lowrank`).
fn write_checkpoint_with(seed: u64, q8: bool, lowrank: usize) -> (PathBuf, PathBuf) {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "qwen4-resident-{seed}{}{}",
        if q8 { "-q8" } else { "" },
        if lowrank > 0 {
            format!("-lowrank{lowrank}")
        } else {
            String::new()
        }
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
                // The QSA indexer, from its own stream so every other weight is
                // what it was before the indexer was written.
                let mut index_rng = Rng(seed ^ 0x51a_1de0 ^ index as u64);
                let index_dim = config.indexer.head_dim as usize;
                let qk_width = (config.indexer.n_heads as usize + 1) * index_dim;
                w.bf16(
                    &mut index_rng,
                    &format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                    &[qk_width, H],
                    4.0 / (H as f32).sqrt(),
                    0.0,
                );
                for norm in ["q_layernorm", "k_layernorm"] {
                    w.bf16(
                        &mut index_rng,
                        &format!("{p}.self_attn.indexer.{norm}.weight"),
                        &[index_dim],
                        0.4,
                        0.0,
                    );
                }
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
        if lowrank > 0 {
            let mut rng = Rng(seed ^ 0x10_4a2c ^ index as u64);
            let mut bits = |len: usize, scale: f32| -> Vec<u8> {
                (0..len)
                    .flat_map(|_| bf16::from_f32(rng.next() * scale).to_bits().to_le_bytes())
                    .collect()
            };
            for (stem, experts, rows, cols) in lowrank_sites(*kind) {
                let lead: Vec<usize> = experts.into_iter().collect();
                let shape = |tail: [usize; 2]| [lead.as_slice(), &tail[..]].concat();
                let count = experts.unwrap_or(1);
                // Entries uniform in +-a/2: (U V) has std sqrt(r) a_u a_v / 12.
                let target = 0.25 * 2.0 / (cols as f32).sqrt();
                let v_scale = 12.0 * target / (lowrank as f32).sqrt();
                w.add(
                    &format!("{p}.{stem}.lowrank_u"),
                    "BF16",
                    &shape([rows, lowrank]),
                    bits(count * rows * lowrank, 1.0),
                );
                w.add(
                    &format!("{p}.{stem}.lowrank_v"),
                    "BF16",
                    &shape([lowrank, cols]),
                    bits(count * lowrank * cols, v_scale),
                );
            }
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
    if lowrank > 0 {
        let mut extensions = manifest["extensions"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        extensions.push(json!("lowrank-correction"));
        manifest["extensions"] = Value::Array(extensions);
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
    assert_eq!(config.layer_types.len(), LAYERS);
    for (layer, kind) in config.layer_types.iter().enumerate() {
        let deltanet = matches!(kind, Qwen4MoeLayerType::DeltaNet);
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
    // Every projection with its low-rank correction (if any) folded in.
    let ternary = |layer: usize, stem: &str, rows: usize, cols: usize| {
        let mut weight = checkpoint
            .input_basis_weights(layer, stem, rows, cols)
            .unwrap();
        if let Some(correction) = checkpoint.lowrank(layer, stem, rows, cols).unwrap() {
            correction.fold_into(&mut weight).unwrap();
        }
        dense(weight, rows, cols)
    };
    // `input_basis_weights` folds in any expert extra planes and undoes any
    // rotation; the correction (on the unrotated input) comes after both.
    let experts = |layer: usize, stem: &str, rows: usize, cols: usize| {
        let mut weight = checkpoint
            .input_basis_weights(layer, stem, EXPERTS * rows, cols)
            .unwrap();
        if let Some(correction) = checkpoint
            .lowrank_experts(layer, stem, EXPERTS, rows, cols)
            .unwrap()
        {
            correction.fold_into(&mut weight).unwrap();
        }
        weight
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
            &experts(index, "mlp.experts.gate_up_proj", 2 * INTER, H),
            &experts(index, "mlp.experts.down_proj", H, INTER),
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
    parity_with(false, 0, true);
}

#[test]
fn rotated_q8_mixers_resident_matches_the_host_reference_per_layer_and_per_token() {
    parity_with(true, 0, true);
}

#[test]
fn lowrank_resident_matches_the_host_reference_per_layer_and_per_token() {
    parity_with(false, 8, false);
}

#[test]
fn q8_mixers_lowrank_resident_matches_the_host_reference_per_layer_and_per_token() {
    parity_with(true, 8, false);
}

fn parity(q8: bool) {
    parity_with(q8, 0, false);
}

fn parity_with(q8: bool, lowrank: usize, rotate: bool) {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 resident parity: no CUDA device");
        return;
    };
    // Rotated runs write their own directory (tests may run in parallel).
    let (dir, _source) =
        write_checkpoint_with(if rotate { 0x0007_5eed } else { 0x5eed }, q8, lowrank);
    if rotate {
        add_rotations(&dir, q8);
    }
    parity_of(&cuda, &dir, q8);
}

/// [`parity`] on the checkpoint at `dir`.
fn parity_of(cuda: &tritium_cuda::CudaBackend, dir: &Path, q8: bool) {
    let checkpoint = Qwen4TernaryCheckpoint::open(dir, None).unwrap();
    let host = host_model(&checkpoint);
    let (host_logits, host_states) = host_forward(&host, &TOKENS);

    // Per-layer state, with the capture plan (separate inject launches).
    let options = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: true,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load(&checkpoint, cuda, None, &options).unwrap();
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
        "Qwen4 resident (q8 mixers: {q8}, rotated: {}, low-rank: {}, extra planes: {}) vs host: \
         worst layer-state rel L2 {worst_layer:.3e}, worst logits rel L2 {worst_logits:.3e}, greedy \
         agreement {agree}/{}",
        checkpoint.has_rotations(),
        checkpoint.has_lowrank_corrections(),
        (0..LAYERS).any(|layer| !checkpoint.extra_plane_experts(layer).is_empty()),
        TOKENS.len()
    );
    assert_eq!(agree, TOKENS.len(), "greedy disagreement");

    // The fused production plan, graph-replayed and eager, against the same host.
    let options = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: false,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load(&checkpoint, cuda, None, &options).unwrap();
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
    prefill_parity_with(false, 0, true);
}

#[test]
fn rotated_q8_mixers_batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity_with(true, 0, true);
}

#[test]
fn lowrank_batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity_with(false, 8, false);
}

#[test]
fn q8_mixers_lowrank_batched_prefill_is_bit_identical_to_token_by_token() {
    prefill_parity_with(true, 8, false);
}

fn prefill_parity(q8: bool) {
    prefill_parity_with(q8, 0, false);
}

fn prefill_parity_with(q8: bool, lowrank: usize, rotate: bool) {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 batched prefill: no CUDA device");
        return;
    };
    let (dir, _source) =
        write_checkpoint_with(if rotate { 0x0007_ba7c } else { 0xba7c }, q8, lowrank);
    if rotate {
        add_rotations(&dir, q8);
    }
    prefill_parity_of(&cuda, &dir);
}

/// [`prefill_parity`] on the checkpoint at `dir`.
fn prefill_parity_of(cuda: &tritium_cuda::CudaBackend, dir: &Path) {
    let checkpoint = Qwen4TernaryCheckpoint::open(dir, None).unwrap();
    let options = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: false,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load(&checkpoint, cuda, None, &options).unwrap();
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

#[test]
#[ignore = "requires CUDA and TRITIUM_QWEN4_VERIFY=1"]
fn verify_chain_preserves_continuation_on_every_reject() {
    let cuda = tritium_cuda::CudaBackend::new(0).unwrap();
    let (dir, _source) = write_checkpoint(0x1224, true);
    let ck = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
    let opts = Qwen4ResidentLoadOptions {
        max_context: 64,
        capture_layers: false,
        layers: None,
    };
    let mut model = Qwen4TernaryResident::load(&ck, &cuda, None, &opts).unwrap();
    model.executor_mut().prepare_serving_graphs().unwrap();
    assert_eq!(model.position(), 0);
    let mut ids = vec![model.prefill(&TOKENS).unwrap()];
    assert!(model.executor_mut().prepare_serving_graphs().is_err());
    assert_eq!(model.position(), TOKENS.len());
    let mut logits = vec![];
    for i in 0..9 {
        let row = model.step_logits(ids[i]).unwrap();
        ids.push(argmax(&row) as u32);
        logits.push(row);
    }
    for depth in 1..=3 {
        for accepted in 0..=depth {
            model.reset().unwrap();
            let (e, p) = model.gather_rows(&TOKENS[..19]).unwrap();
            let hc = model.executor_mut().feed_hc(&e, &p).unwrap();
            assert_eq!(hc.len(), 19 * C * H);
            assert_eq!(
                model.verify_chain(&TOKENS[19..], false).unwrap().0,
                [ids[0]]
            );
            let mut chain = ids[..=depth].to_vec();
            if accepted < depth {
                chain[accepted + 1] ^= 1;
            }
            let (verified, hidden) = model.verify_chain(&chain, true).unwrap();
            assert_eq!(verified, ids[1..=accepted + 1]);
            assert_eq!(hidden.len(), (accepted + 1) * C * H);
            assert_eq!(model.position(), TOKENS.len() + accepted + 1);
            for i in accepted + 1..9 {
                assert_eq!(
                    model.step_logits(ids[i]).unwrap(),
                    logits[i],
                    "readback depth {depth} hits {accepted} step {i}"
                );
            }
            // The native verifier must commit the exact accepted prefix
            // independently of the configured prompt chunk size.
            model.reset().unwrap();
            model.executor_mut().set_prefill_chunk(1);
            assert_eq!(model.prefill(&TOKENS).unwrap(), ids[0]);
            assert_eq!(model.verify_mtp(&chain).unwrap(), verified);
            model.executor_mut().set_prefill_chunk(64);
            assert_eq!(model.position(), TOKENS.len() + accepted + 1);
            for i in accepted + 1..9 {
                assert_eq!(
                    model.step_logits(ids[i]).unwrap(),
                    logits[i],
                    "depth {depth} hits {accepted} step {i}"
                );
            }
        }
    }
    // A losing calibration must use ordinary serial steps even without
    // a draft attached. No draft KV may be accessed after fallback.
    let mut off = tritium_nn::Qwen4MtpPolicy::calibrated([0.007, 0.016, 0.024, 0.032]);
    model.reset().unwrap();
    assert_eq!(model.prefill(&TOKENS).unwrap(), ids[0]);
    for i in 0..9 {
        let batch = off.advance(&mut model, &ids[i..=i], 9 - i).unwrap();
        assert_eq!(batch.tokens, [ids[i + 1]]);
        assert_eq!(batch.depth, 0);
    }
}

#[test]
fn adaptive_decode_requires_a_repeated_paired_win() {
    use tritium_nn::Qwen4MtpPolicy;
    let costs = [0.007, 0.012, 0.016, 0.019];
    let mut pairs = [[100., 110.]; 5];
    assert!(Qwen4MtpPolicy::admit(costs, pairs).is_some());
    pairs[4] = [100., 86.];
    assert!(Qwen4MtpPolicy::admit(costs, pairs).is_none());
    pairs[4] = [100., f64::NAN];
    assert!(Qwen4MtpPolicy::admit(costs, pairs).is_none());
    assert!(Qwen4MtpPolicy::admit(costs, [[100., 101.]; 5]).is_none());
    let policy = Qwen4MtpPolicy::admit(costs, [[100., 110.]; 5]).unwrap();
    assert!(policy.eligible(false, 128, true, &[248044, 248046]));
    assert!(!policy.eligible(true, 128, true, &[248044, 248046]));
    assert!(!policy.eligible(false, 2, true, &[248044, 248046]));
    assert!(!policy.eligible(false, 128, false, &[248044, 248046]));
    assert!(!policy.eligible(false, 128, true, &[248044, 248046, 10]));
}

#[test]
fn adaptive_decode_survives_one_stalled_round_but_retires_sustained_losses() {
    use tritium_nn::Qwen4MtpPolicy;
    let costs = [0.009, 0.0116, 0.0149, 0.0188];
    let mut policy = Qwen4MtpPolicy::calibrated(costs);
    // An isolated scheduler / page fault delay must not permanently
    // disable speculation when the draft is predicting correctly.
    policy.observe(1, 1, 0.062);
    assert_eq!(policy.depth(128), 1);
    for _ in 0..9 {
        let k = policy.depth(128);
        policy.observe(k, k, costs[k]);
    }
    assert_eq!(policy.depth(128), 3);
    for _ in 0..16 {
        let k = policy.depth(128);
        if k == 0 {
            break;
        }
        policy.observe(k, k, 0.055);
    }
    assert_eq!(policy.depth(128), 0);
}

#[test]
fn adaptive_decode_backs_off_to_serial_after_expensive_misses() {
    use tritium_nn::Qwen4MtpPolicy;
    // Seconds for a serial step and each depth on an independent warmup.
    let mut policy = Qwen4MtpPolicy::calibrated([0.007, 0.012, 0.016, 0.019]);
    assert_eq!(policy.depth(1), 0);
    assert_eq!(policy.depth(2), 1);
    assert_eq!(policy.depth(128), 1);
    for _ in 0..8 {
        let k = policy.depth(128);
        policy.observe(k, k, [0.007, 0.012, 0.016, 0.019][k]);
    }
    assert_eq!(policy.depth(128), 3);
    for _ in 0..5 {
        let k = policy.depth(128);
        if k == 0 {
            break;
        }
        policy.observe(k, 0, 0.024);
    }
    assert_eq!(policy.depth(128), 0);
    assert_eq!(
        Qwen4MtpPolicy::calibrated([0.007, 0.016, 0.024, 0.030]).depth(128),
        0
    );
    assert_eq!(
        Qwen4MtpPolicy::calibrated([f64::NAN, 0.012, 0.016, 0.019]).depth(128),
        0
    );
}

#[test]
fn adaptive_decode_uses_one_bounded_probe_after_a_miss() {
    use tritium_nn::Qwen4MtpPolicy;
    let costs = [0.007, 0.0124, 0.0156, 0.0189];
    let mut p = Qwen4MtpPolicy::calibrated(costs);
    assert_eq!(p.depth(128), 1);
    p.observe(1, 0, costs[1]);
    assert_eq!(p.depth(7), 0);
    assert_eq!(p.depth(8), 1);
    let mut miss = p;
    miss.observe(1, 0, costs[1]);
    assert_eq!(miss.depth(128), 0);
    miss.observe(1, 1, costs[1]);
    assert_eq!(miss.depth(128), 0);
    p.observe(1, 1, costs[1]);
    assert_eq!(p.depth(128), 1);
    for _ in 0..6 {
        let k = p.depth(128);
        assert!(k > 0);
        p.observe(k, k, costs[k]);
    }
    assert_eq!(p.depth(128), 3);
    p.observe(3, 2, costs[3]);
    assert_eq!(p.depth(2), 1);
    assert_eq!(p.depth(128), 2);
    p.observe(2, 3, costs[2]);
    assert_eq!(p.depth(128), 0);
}

// ------------------------------------------------- expert extra planes

/// Experts given one extra plane per layer: a few, none, every one, and two at
/// the stack's ends.
const EXTRA_PLANE_EXPERTS: [&[u32]; LAYERS] = [
    &[1, 5, 6, 11],
    &[],
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    &[0, 15],
];

/// Read back a safetensors file this test wrote.
fn read_writer(path: &Path) -> Writer {
    let bytes = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let data = &bytes[8 + header_len..];
    let mut writer = Writer::default();
    for (name, entry) in header.as_object().unwrap() {
        let dtype = match entry["dtype"].as_str().unwrap() {
            "U8" => "U8",
            "F16" => "F16",
            "BF16" => "BF16",
            "I8" => "I8",
            "I64" => "I64",
            other => panic!("unexpected dtype {other}"),
        };
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|dim| dim.as_u64().unwrap() as usize)
            .collect();
        let offsets = entry["data_offsets"].as_array().unwrap();
        let (begin, end) = (
            offsets[0].as_u64().unwrap() as usize,
            offsets[1].as_u64().unwrap() as usize,
        );
        writer.add(name, dtype, &shape, data[begin..end].to_vec());
    }
    writer
}

/// Copy the checkpoint at `dir` to `<dir>-extra` with one extra plane for the
/// experts of [`EXTRA_PLANE_EXPERTS`] (the `expert-extra-planes` extension): the
/// slot map and, per projection, `[1, n, rows, cols / 4]` codes with scales a
/// third of the stack's second plane, like the fit's refinement plane.
fn add_extra_planes(dir: &Path, seed: u64) -> PathBuf {
    let out = dir.with_file_name(format!(
        "{}-extra",
        dir.file_name().unwrap().to_str().unwrap()
    ));
    fs::create_dir_all(&out).unwrap();
    fs::copy(
        dir.join("preserved.safetensors"),
        out.join("preserved.safetensors"),
    )
    .unwrap();
    let mut rng = Rng(seed);
    for (layer, hot) in EXTRA_PLANE_EXPERTS.iter().enumerate() {
        let name = format!("layer-{layer:02}.safetensors");
        let mut w = read_writer(&dir.join(&name));
        if !hot.is_empty() {
            let p = format!("model.language_model.layers.{layer}.mlp.experts");
            let mut slots = [-1i32; EXPERTS];
            for (slot, &expert) in hot.iter().enumerate() {
                slots[expert as usize] = slot as i32;
            }
            w.add(
                &format!("{p}.extra_plane_slots"),
                "I32",
                &[EXPERTS],
                slots.iter().flat_map(|slot| slot.to_le_bytes()).collect(),
            );
            for (stem, rows, cols) in [("gate_up_proj", 2 * INTER, H), ("down_proj", H, INTER)] {
                let n = hot.len();
                let trits = (0..n * rows * cols / 4)
                    .map(|_| {
                        (0..4).fold(0u8, |byte, pair| {
                            byte | ((rng.below(3) as u8) << (pair * 2))
                        })
                    })
                    .collect();
                let scale = 2.0 / (cols as f32).sqrt();
                let scales = (0..n * rows * cols / 128)
                    .flat_map(|_| {
                        f16::from_f32(scale * 0.08 * (0.75 + rng.next()))
                            .to_bits()
                            .to_le_bytes()
                    })
                    .collect();
                w.add(
                    &format!("{p}.{stem}.extra_plane.trits_d2"),
                    "U8",
                    &[1, n, rows, cols / 4],
                    trits,
                );
                w.add(
                    &format!("{p}.{stem}.extra_plane.scales"),
                    "F16",
                    &[1, n, rows, cols / 128],
                    scales,
                );
            }
        }
        w.write(&out.join(name));
    }
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(dir.join("tritium-ternary.json")).unwrap()).unwrap();
    let mut extensions = manifest["extensions"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    extensions.push(json!("expert-extra-planes"));
    manifest["extensions"] = json!(extensions);
    manifest["expert_extra_planes"] = json!({
        "planes": 1,
        "experts_by_layer": EXTRA_PLANE_EXPERTS,
    });
    fs::write(out.join("tritium-ternary.json"), manifest.to_string()).unwrap();
    out
}

/// The extra planes must matter to the host reference, or the device gates below
/// would pass with them ignored.
fn assert_extra_planes_matter(dir: &Path, extra: &Path) {
    let plain = Qwen4TernaryCheckpoint::open(dir, None).unwrap();
    let with_extra = Qwen4TernaryCheckpoint::open(extra, None).unwrap();
    assert_eq!(with_extra.extra_plane_experts(0), EXTRA_PLANE_EXPERTS[0]);
    let (plain_logits, _) = host_forward(&host_model(&plain), &TOKENS[..6]);
    let (extra_logits, _) = host_forward(&host_model(&with_extra), &TOKENS[..6]);
    let shift = plain_logits
        .iter()
        .zip(&extra_logits)
        .map(|(plain, extra)| relative_l2(plain, extra))
        .fold(0.0f64, f64::max);
    eprintln!("expert extra planes move the host logits by rel L2 {shift:.3e}");
    assert!(
        shift > 1e-2,
        "extra planes barely change the host model ({shift:.3e}): the gate would not see them"
    );
}

/// The premise of the extra-plane device gates, checked on the host alone: it
/// needs no device, so it is not ignored and runs in any `--features cuda` test
/// run. Its own seeds (the device gates write their checkpoints concurrently).
#[test]
fn expert_extra_planes_move_the_host_reference() {
    for q8 in [false, true] {
        let (dir, _source) = write_checkpoint(0xe7a7, q8);
        let extra = add_extra_planes(&dir, 0x3e7c);
        assert_extra_planes_matter(&dir, &extra);
    }
}

/// `expert-extra-planes` with `lowrank-correction` on the host: a copy of a
/// checkpoint whose every projection (routed experts included) carries a
/// correction keeps the corrections, declares both extensions, and its extra
/// planes still move the host reference (folded before `U V`).
#[test]
fn expert_extra_planes_with_lowrank_corrections_on_the_host() {
    let (dir, _source) = write_checkpoint_with(0xe7a8, false, 8);
    let extra = add_extra_planes(&dir, 0x3e7d);
    let checkpoint = Qwen4TernaryCheckpoint::open(&extra, None).unwrap();
    assert!(checkpoint.has_lowrank_corrections());
    for (layer, hot) in EXTRA_PLANE_EXPERTS.iter().enumerate() {
        let corrected: Vec<&str> = checkpoint
            .layer_lowrank(layer)
            .unwrap()
            .into_iter()
            .map(|(stem, _)| stem)
            .collect();
        assert!(
            corrected.contains(&"mlp.experts.gate_up_proj"),
            "layer {layer}"
        );
        assert!(
            corrected.contains(&"mlp.experts.down_proj"),
            "layer {layer}"
        );
        assert_eq!(
            checkpoint.expert_extra_planes(layer).unwrap().is_some(),
            !hot.is_empty(),
            "layer {layer}"
        );
    }
    assert_extra_planes_matter(&dir, &extra);
}

fn extra_planes_parity(q8: bool) {
    extra_planes_parity_with(q8, 0, false);
}

/// The checkpoint the extra-plane gates run: `write_checkpoint_with(seed, q8,
/// lowrank)`, rotated when `rotate` (its own directory), then copied with extra
/// planes. Returns the base and the copy.
fn extra_planes_checkpoint(
    seed: u64,
    q8: bool,
    lowrank: usize,
    rotate: bool,
) -> (PathBuf, PathBuf) {
    let (dir, _source) =
        write_checkpoint_with(if rotate { seed ^ 0x0007_0000 } else { seed }, q8, lowrank);
    if rotate {
        add_rotations(&dir, q8);
    }
    let extra = add_extra_planes(&dir, seed ^ 0x3e7a_0000);
    (dir, extra)
}

fn extra_planes_parity_with(q8: bool, lowrank: usize, rotate: bool) {
    let (dir, extra) = extra_planes_checkpoint(0xe7a5, q8, lowrank, rotate);
    // The host premise first, so a failure of it is not read as a device one.
    assert_extra_planes_matter(&dir, &extra);
    let cuda = tritium_cuda::CudaBackend::new(0).expect("a CUDA device");
    parity_of(&cuda, &extra, q8);
}

fn extra_planes_prefill_parity(q8: bool) {
    extra_planes_prefill_parity_with(q8, 0, false);
}

fn extra_planes_prefill_parity_with(q8: bool, lowrank: usize, rotate: bool) {
    let cuda = tritium_cuda::CudaBackend::new(0).expect("a CUDA device");
    let (_dir, extra) = extra_planes_checkpoint(0xe7a6, q8, lowrank, rotate);
    prefill_parity_of(&cuda, &extra);
}

/// `hadamard-rotation` with `expert-extra-planes` and `lowrank-correction` on the
/// host: the extra planes are planes of their stack's `W R^T` (they take its
/// rotation, `input_basis_weights` folds them before undoing it), the
/// corrections act on the unrotated input, and the extra planes still move the
/// host reference. A rotation record on an extra-plane entry is refused.
#[test]
fn rotated_expert_extra_planes_with_lowrank_corrections_on_the_host() {
    let (dir, extra) = extra_planes_checkpoint(0xe7a9, false, 8, true);
    let checkpoint = Qwen4TernaryCheckpoint::open(&extra, None).unwrap();
    assert!(checkpoint.has_rotations() && checkpoint.has_lowrank_corrections());
    let (layer, hot) = EXTRA_PLANE_EXPERTS
        .iter()
        .enumerate()
        .find(|(layer, hot)| {
            !hot.is_empty()
                && checkpoint
                    .rotation(*layer, "mlp.experts.gate_up_proj")
                    .is_some()
        })
        .expect("a rotated layer with extra planes");
    let rotation = checkpoint
        .rotation(layer, "mlp.experts.gate_up_proj")
        .unwrap();
    let (rows, cols) = (EXPERTS * 2 * INTER, H);
    let mut want = checkpoint
        .dequantize_linear(layer, "mlp.experts.gate_up_proj", rows, cols)
        .unwrap();
    rotation.unrotate_rows(&mut want).unwrap();
    let got = checkpoint
        .input_basis_weights(layer, "mlp.experts.gate_up_proj", rows, cols)
        .unwrap();
    assert_eq!(
        got, want,
        "layer {layer}: extra planes, then the rotation undone"
    );
    let stack_only = Qwen4TernaryCheckpoint::open(&dir, None)
        .unwrap()
        .input_basis_weights(layer, "mlp.experts.gate_up_proj", rows, cols)
        .unwrap();
    let per_expert = rows / EXPERTS;
    for expert in 0..EXPERTS {
        let range = expert * per_expert * cols..(expert + 1) * per_expert * cols;
        assert_eq!(
            got[range.clone()] != stack_only[range],
            hot.contains(&(expert as u32)),
            "layer {layer} expert {expert}"
        );
    }
    assert_extra_planes_matter(&dir, &extra);

    let path = extra.join("tritium-ternary.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let stack = format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj");
    let record = manifest["layers"][layer.to_string()][&stack].clone();
    manifest["layers"][layer.to_string()][format!("{stack}.extra_plane")] = record;
    let refused = extra.with_file_name(format!(
        "{}-refused",
        extra.file_name().unwrap().to_str().unwrap()
    ));
    fs::create_dir_all(&refused).unwrap();
    for entry in fs::read_dir(&extra).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), refused.join(entry.file_name())).unwrap();
    }
    fs::write(refused.join("tritium-ternary.json"), manifest.to_string()).unwrap();
    let error = Qwen4TernaryCheckpoint::open(&refused, None).unwrap_err();
    assert!(error.to_string().contains("extra planes"), "{error}");
}

/// `expert-extra-planes` with `lowrank-correction` on the device (plain and
/// Q8_0 mixers): the routed experts' corrections run after the ragged stacks.
#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn lowrank_expert_extra_planes_resident_matches_the_host_reference() {
    extra_planes_parity_with(false, 8, false);
    extra_planes_parity_with(true, 8, false);
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn lowrank_expert_extra_planes_batched_prefill_is_bit_identical_to_token_by_token() {
    extra_planes_prefill_parity_with(false, 8, false);
    extra_planes_prefill_parity_with(true, 8, false);
}

/// Every weight-borne extension at once on the device: rotated sites,
/// expert extra planes in the rotated ragged stacks, and low-rank corrections
/// on the unrotated inputs (plain and Q8_0 mixers).
#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn rotated_lowrank_expert_extra_planes_resident_matches_the_host_reference() {
    extra_planes_parity_with(false, 8, true);
    extra_planes_parity_with(true, 8, true);
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn rotated_lowrank_expert_extra_planes_batched_prefill_is_bit_identical_to_token_by_token() {
    extra_planes_prefill_parity_with(false, 8, true);
    extra_planes_prefill_parity_with(true, 8, true);
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn expert_extra_planes_resident_matches_the_host_reference() {
    extra_planes_parity(false);
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn q8_mixers_expert_extra_planes_resident_matches_the_host_reference() {
    extra_planes_parity(true);
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn expert_extra_planes_batched_prefill_is_bit_identical_to_token_by_token() {
    extra_planes_prefill_parity(false);
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn q8_mixers_expert_extra_planes_batched_prefill_is_bit_identical_to_token_by_token() {
    extra_planes_prefill_parity(true);
}

// ------------------------------------------------------------------ QSA (GPU)

/// The real indexer budget; the tiny config's 64 keeps the dense tests short.
const QSA_BUDGET: usize = 2048;

/// A checkpoint whose config carries the real indexer budget (`q8`: its Q8_0
/// variant, the `q8_0-linears` extension).
fn write_qsa_checkpoint(seed: u64, q8: bool) -> Qwen4TernaryCheckpoint {
    write_qsa_checkpoint_with(seed, q8, false, 0, false)
}

/// [`write_qsa_checkpoint`], with `extra_planes` the copy that gives the experts
/// of [`EXTRA_PLANE_EXPERTS`] an extra plane (`expert-extra-planes`).
fn write_qsa_checkpoint_with(
    seed: u64,
    q8: bool,
    extra_planes: bool,
    lowrank: usize,
    rotate: bool,
) -> Qwen4TernaryCheckpoint {
    let (dir, source) = write_checkpoint_with(seed, q8, lowrank);
    if rotate {
        add_rotations(&dir, q8);
    }
    let path = source.join("config.json");
    let mut config: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    config["text_config"]["indexer_budget"] = json!(QSA_BUDGET);
    fs::write(&path, config.to_string()).unwrap();
    let dir = if extra_planes {
        let extra = add_extra_planes(&dir, seed ^ 0xe7a_91a5);
        assert_extra_planes_matter(&dir, &extra);
        extra
    } else {
        dir
    };
    let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
    assert_eq!(checkpoint.text().indexer.budget as usize, QSA_BUDGET);
    checkpoint
}

/// The host runner of `checkpoint` with every attention layer's QSA indexer bound.
fn qsa_host_runner(checkpoint: &Qwen4TernaryCheckpoint) -> tritium_nn::Qwen4MoeTextRunner {
    let model = host_model(checkpoint);
    let geometry = tritium_nn::Qwen4QsaGeometry::from_config(&model.config).unwrap();
    let indexers = model
        .layers
        .iter()
        .enumerate()
        .map(|(index, layer)| match layer.mixer {
            Qwen4MoeMixer::DeltaNet(_) => None,
            Qwen4MoeMixer::Attention(_) => {
                let f32s = |suffix: &str, shape: &[usize]| {
                    checkpoint
                        .layer_f32(index, &format!("self_attn.indexer.{suffix}"), shape)
                        .unwrap()
                };
                Some(
                    tritium_nn::Qwen4QsaIndexer::new(
                        geometry,
                        dense(
                            f32s("index_qk_proj.weight", &[geometry.qk_width(), H]),
                            geometry.qk_width(),
                            H,
                        ),
                        f32s("q_layernorm.weight", &[geometry.head_dim]),
                        f32s("k_layernorm.weight", &[geometry.head_dim]),
                    )
                    .unwrap(),
                )
            }
        })
        .collect();
    tritium_nn::Qwen4MoeTextRunner::new(
        &model.config,
        tritium_nn::Qwen4MoeWeights {
            embedding: Box::new(model.embedding),
            layers: model.layers,
            final_mixer: model.final_mixer,
            lm_head: model.lm_head,
        },
        Box::new(CpuBackend::new()),
    )
    .unwrap()
    .with_qsa_indexers(indexers)
    .unwrap()
}

/// `count` synthetic prompt tokens (EOS every 509 tokens resets the PLE window).
fn qsa_tokens(count: usize) -> Vec<u32> {
    (0..count)
        .map(|index| {
            if index % 509 == 508 {
                EOS
            } else {
                ((index * 7919 + index / 13) % (VOCAB - 1)) as u32
            }
        })
        .collect()
}

/// Contexts to test: `TRITIUM_QWEN4_QSA_CONTEXTS` (comma-separated), default
/// 1k (within the dense limit), 4k and 16k.
fn qsa_contexts() -> Vec<usize> {
    std::env::var("TRITIUM_QWEN4_QSA_CONTEXTS").map_or_else(
        |_| vec![1024, 4096, 16384],
        |list| {
            list.split(',')
                .map(|value| value.trim().parse().expect("TRITIUM_QWEN4_QSA_CONTEXTS"))
                .collect()
        },
    )
}

/// The QSA executor against the host runner with indexers, every position of
/// a 1k, 4k and 16k sequence. Within the dense limit (`budget + 3` tokens) the
/// gate is the dense parity gate; past it a near-tie block score can rank
/// differently on the device (hidden states differ by ~1e-4 relative), which
/// swaps a block of the selection, so the gate there is statistical:
/// provisional thresholds, to be tightened from the first GPU run's numbers.
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_resident_matches_the_host_runner_past_the_budget() {
    qsa_parity(0x95a_0001, false, false, 0, false, &qsa_contexts());
}

/// QSA with the `q8_0-linears` extension: the Q8_0 mixers and shared expert
/// feed the indexer and attention exactly as the ternary ones do, so the same
/// gate holds past the budget (one 4k sequence).
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_q8_mixers_resident_matches_the_host_runner_past_the_budget() {
    qsa_parity(0x95a_0004, true, false, 0, false, &[4096]);
}

/// QSA with the `expert-extra-planes` extension (on the Q8_0 variant too): the
/// ragged expert stacks run under indexed attention, against the host runner
/// whose experts fold the same extra planes in.
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_expert_extra_planes_resident_matches_the_host_runner_past_the_budget() {
    qsa_parity(0x95a_0005, false, true, 0, false, &[4096]);
    qsa_parity(0x95a_0006, true, true, 0, false, &[4096]);
}

/// [`qsa_parity`] with `lowrank-correction` on every projection, with and without
/// expert extra planes: the corrections run under indexed attention too.
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_lowrank_resident_matches_the_host_runner_past_the_budget() {
    qsa_parity(0x95a_0007, false, false, 8, false, &[4096]);
    qsa_parity(0x95a_0008, true, true, 8, false, &[4096]);
}

/// [`qsa_parity`] on rotated checkpoints: the online rotations under indexed
/// attention, alone and with expert extra planes and low-rank corrections
/// (`Qwen4ResidentOptions` with both QSA and rotations).
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_rotated_resident_matches_the_host_runner_past_the_budget() {
    qsa_parity(0x95a_0009, false, false, 0, true, &[4096]);
    qsa_parity(0x95a_000a, true, true, 8, true, &[4096]);
}

fn qsa_parity(
    seed: u64,
    q8: bool,
    extra_planes: bool,
    lowrank: usize,
    rotate: bool,
    contexts: &[usize],
) {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 QSA parity: no CUDA device");
        return;
    };
    let checkpoint = write_qsa_checkpoint_with(seed, q8, extra_planes, lowrank, rotate);
    let dense_limit = QSA_BUDGET + 3;
    for &context in contexts {
        let tokens = qsa_tokens(context);
        let runner = qsa_host_runner(&checkpoint);
        let mut cache = runner.new_cache(context).unwrap();
        // DeltaNet only accepts a multi-token input on an empty cache.
        // Compute the entire reference prefill in one pass.
        let host = runner.forward_all(&tokens, &mut cache).unwrap();
        assert_eq!(host.len(), context * VOCAB);
        let options = Qwen4ResidentLoadOptions {
            max_context: context,
            capture_layers: false,
            layers: None,
        };
        let mut resident =
            Qwen4TernaryResident::load_qsa(&checkpoint, &cuda, None, &options).unwrap();
        assert_eq!(resident.executor().max_context(), context);
        let (mut dense_worst, mut dense_agree, mut dense_count) = (0.0f64, 0usize, 0usize);
        let (mut sparse_worst, mut sparse_sum, mut sparse_agree, mut sparse_count) =
            (0.0f64, 0.0f64, 0usize, 0usize);
        for (position, &token) in tokens.iter().enumerate() {
            let logits = resident.step_logits(token).unwrap();
            let want = &host[position * VOCAB..(position + 1) * VOCAB];
            let error = relative_l2(&logits, want);
            let agree = usize::from(argmax(&logits) == argmax(want));
            if position < dense_limit {
                dense_worst = dense_worst.max(error);
                dense_agree += agree;
                dense_count += 1;
                assert!(
                    error < 1e-3,
                    "context {context}, dense position {position}: logits relative L2 {error:.3e}"
                );
            } else {
                sparse_worst = sparse_worst.max(error);
                sparse_sum += error;
                sparse_agree += agree;
                sparse_count += 1;
            }
        }
        let sparse_mean = sparse_sum / sparse_count.max(1) as f64;
        eprintln!(
            "QSA context {context}: dense positions {dense_count} (worst rel L2 {dense_worst:.3e}, \
             greedy {dense_agree}/{dense_count}); sparse positions {sparse_count} (worst rel L2 \
             {sparse_worst:.3e}, mean {sparse_mean:.3e}, greedy {sparse_agree}/{sparse_count})"
        );
        assert!(
            dense_agree * 100 >= dense_count * 99,
            "context {context}: dense greedy agreement {dense_agree}/{dense_count}"
        );
        if sparse_count > 0 {
            assert!(
                sparse_mean < 5e-3 && sparse_worst < 5e-2,
                "context {context}: sparse logits mean rel L2 {sparse_mean:.3e}, worst \
                 {sparse_worst:.3e}"
            );
            assert!(
                sparse_agree * 100 >= sparse_count * 97,
                "context {context}: sparse greedy agreement {sparse_agree}/{sparse_count}"
            );
        }
    }
}

/// The QSA executor's batched prefill against its own token-by-token feeding
/// past the budget: the logits after a 4k prompt and 8 greedy steps must be
/// bit-identical (the selection kernels are deterministic, and a decode step
/// is the one-row chunk of the same kernels), for several chunk sizes; graph
/// replay against eager launches likewise.
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_batched_prefill_is_bit_identical_to_token_by_token() {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 QSA batched prefill: no CUDA device");
        return;
    };
    let checkpoint = write_qsa_checkpoint(0x95a_0002, false);
    let tokens = qsa_tokens(4096);
    let options = Qwen4ResidentLoadOptions {
        max_context: tokens.len() + 16,
        capture_layers: false,
        layers: None,
    };
    let mut resident = Qwen4TernaryResident::load_qsa(&checkpoint, &cuda, None, &options).unwrap();
    assert!(resident.executor().batched_prefill());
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
    let token_by_token = |resident: &mut Qwen4TernaryResident| {
        resident.reset().unwrap();
        for &token in &tokens[..tokens.len() - 1] {
            resident.feed(token).unwrap();
        }
        let last = resident.step_logits(tokens[tokens.len() - 1]).unwrap();
        continuation(resident, &last)
    };
    let want = token_by_token(&mut resident);
    resident.executor_mut().set_graphs(false);
    assert!(
        token_by_token(&mut resident) == want,
        "QSA eager launches differ from graph replay"
    );
    resident.executor_mut().set_graphs(true);
    for chunk in [tritium_cuda::QWEN4_PREFILL_CHUNK, 7, 1] {
        resident.executor_mut().set_prefill_chunk(chunk);
        resident.reset().unwrap();
        let last = resident.prefill_logits(&tokens).unwrap();
        let got = continuation(&mut resident, &last);
        for (step, (got, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                got == want,
                "chunk {chunk}, step {step}: QSA batched prefill differs from token-by-token \
                 (relative L2 {:.3e})",
                relative_l2(got, want)
            );
        }
        eprintln!("QSA chunk {chunk}: 4096-token prefill and 8 greedy steps bit-identical");
    }
}

/// Within the dense limit the QSA executor selects every token: its logits must
/// match the dense executor's (the attention kernel runs `q35_attention`'s
/// arithmetic; the two are compiled in different modules, so the gate allows
/// rounding but reports whether they are bit-identical).
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_resident_within_the_dense_limit_matches_the_dense_executor() {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 QSA dense regime: no CUDA device");
        return;
    };
    let checkpoint = write_qsa_checkpoint(0x95a_0003, false);
    let tokens = qsa_tokens(QSA_BUDGET);
    let options = Qwen4ResidentLoadOptions {
        max_context: QSA_BUDGET,
        capture_layers: false,
        layers: None,
    };
    let mut dense = Qwen4TernaryResident::load(&checkpoint, &cuda, None, &options).unwrap();
    let mut qsa = Qwen4TernaryResident::load_qsa(&checkpoint, &cuda, None, &options).unwrap();
    let (mut worst, mut identical) = (0.0f64, 0usize);
    for (position, &token) in tokens.iter().enumerate() {
        let want = dense.step_logits(token).unwrap();
        let got = qsa.step_logits(token).unwrap();
        identical += usize::from(got == want);
        let error = relative_l2(&got, &want);
        worst = worst.max(error);
        assert!(
            error < 1e-5,
            "position {position}: QSA vs dense executor relative L2 {error:.3e}"
        );
    }
    eprintln!(
        "QSA vs dense executor over {} positions: {identical} bit-identical, worst rel L2 \
         {worst:.3e}",
        tokens.len()
    );
}

/// Crafted block scores for the top-k probe: `complete` scores of `pattern`,
/// then 9.0 up to `n` columns (past the row's complete blocks, never
/// candidates). Every score is `>= 0` or NaN, as the score kernel writes them.
fn qsa_crafted_scores(rng: &mut Rng, pattern: usize, complete: usize, n: usize) -> Vec<f32> {
    let mut row = vec![9.0f32; n];
    for (block, value) in row[..complete].iter_mut().enumerate() {
        *value = match pattern {
            // Every score zero: the lowest blocks win.
            0 => 0.0,
            // Three values: ties at every digit of the radix select.
            1 => [0.0, 0.25, 0.5][rng.below(3) as usize],
            // Positive values over sixty binades.
            2 => (rng.next() + 0.5).max(1e-30) * 2f32.powi(rng.below(60) as i32 - 30),
            // NaN, inf, a few 2.0, then 1.0 and -0.0 beside +0.0.
            3 => match block % 97 {
                5 => f32::NAN,
                11 => f32::INFINITY,
                _ if block % 7 == 3 => 2.0,
                _ if block % 2 == 0 => -0.0,
                _ => 1.0,
            },
            // One binade: keys that differ only in their lowest radix digits.
            _ => f32::from_bits(1.0f32.to_bits() + rng.below(300) as u32),
        };
    }
    row
}

/// The QSA selection kernels alone against the host reference, through the
/// `CudaBackend::qwen4_qsa_*_probe` entry points (the real geometry: 4 heads of
/// 128, budget 2048, 4-token blocks).
///
/// - `q4r_qsa_topk_rows` on crafted scores (all zeros, three-valued rows,
///   positives over sixty binades, NaN / inf / `-0.0` rows, keys that differ only
///   in their lowest bits) over 25 to 40,000 complete blocks: the selection must
///   be `qwen4_qsa_select`'s, token for token, ties included.
/// - `q4r_qsa_scores_rows` on random queries and block keys: within rounding of
///   `qwen4_qsa_block_scores` (the device sums a warp's lanes in another order),
///   rows inside the dense limit untouched; and the top-k kernel over the
///   device's own scores must select what the host rule selects over them.
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_selection_kernels_match_the_host_reference() {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 QSA selection kernels: no CUDA device");
        return;
    };
    let (heads, head_dim, ratio) = (4usize, 128usize, 4usize);
    let geometry = tritium_nn::Qwen4QsaGeometry {
        hidden: H,
        heads,
        head_dim,
        budget: QSA_BUDGET,
        compress_ratio: ratio,
        rotary_dim: 64,
        rope_theta: 1e7,
        rms_norm_eps: 1e-6,
    };
    geometry.validate().unwrap();
    let host_select = |position: usize, row: &[f32]| -> Vec<i32> {
        let complete = (position + 1) / ratio;
        match tritium_nn::qwen4_qsa_select(&geometry, position, &row[..complete]).unwrap() {
            tritium_nn::Qwen4QsaSelection::Dense => Vec::new(),
            tritium_nn::Qwen4QsaSelection::Sparse(tokens) => {
                tokens.into_iter().map(|token| token as i32).collect()
            }
        }
    };

    // Top-k on crafted scores.
    let n = 40_000usize;
    let positions = [
        100usize, 2050, 2051, 2052, 2054, 4097, 6001, 16_383, 65_538, 159_999,
    ];
    let mut rng = Rng(0x95a_0004);
    let mut scores = Vec::with_capacity(positions.len() * n);
    for (row, &position) in positions.iter().enumerate() {
        scores.extend(qsa_crafted_scores(
            &mut rng,
            row % 5,
            (position + 1) / ratio,
            n,
        ));
    }
    let got = cuda
        .qwen4_qsa_topk_probe(&scores, &positions, QSA_BUDGET, ratio)
        .unwrap();
    for (row, &position) in positions.iter().enumerate() {
        let want = host_select(position, &scores[row * n..(row + 1) * n]);
        assert!(
            got[row] == want,
            "top-k row {row} (position {position}, pattern {}): device and host selections \
             differ at {:?}",
            row % 5,
            got[row]
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(got[row].len().min(want.len()))
        );
    }
    eprintln!(
        "QSA top-k kernel: {} crafted rows selected exactly as the host",
        positions.len()
    );

    // Scores on random queries and keys, then top-k over the device's scores.
    let n = 4096usize;
    let positions = [2050usize, 2051, 2054, 8191, 12_002, 16_383];
    let width = heads * head_dim;
    let query: Vec<f32> = (0..positions.len() * width).map(|_| rng.next()).collect();
    let blocks: Vec<f32> = (0..n * head_dim).map(|_| rng.next()).collect();
    let device = cuda
        .qwen4_qsa_scores_probe(
            &query, &blocks, &positions, heads, head_dim, QSA_BUDGET, ratio,
        )
        .unwrap();
    let mut worst = 0.0f32;
    for (row, &position) in positions.iter().enumerate() {
        let got = &device[row * n..(row + 1) * n];
        let complete = (position + 1) / ratio;
        if geometry.is_dense(position) {
            assert!(
                got.iter().all(|&score| score.to_bits() == 0),
                "row {row}: a dense row must be skipped"
            );
            continue;
        }
        let mut want = vec![0.0f32; complete];
        tritium_nn::qwen4_qsa_block_scores(
            &query[row * width..(row + 1) * width],
            &blocks[..complete * head_dim],
            heads,
            head_dim,
            &mut want,
        )
        .unwrap();
        let scale = want.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
        for (block, (&g, &w)) in got[..complete].iter().zip(&want).enumerate() {
            let error = (g - w).abs() / scale;
            worst = worst.max(error);
            assert!(
                error < 1e-5,
                "row {row}, block {block}: device score {g} vs host {w}"
            );
        }
        assert!(
            got[complete..].iter().all(|&score| score.to_bits() == 0),
            "row {row}: columns past the complete blocks must be untouched"
        );
    }
    let selected = cuda
        .qwen4_qsa_topk_probe(&device, &positions, QSA_BUDGET, ratio)
        .unwrap();
    for (row, &position) in positions.iter().enumerate() {
        assert!(
            selected[row] == host_select(position, &device[row * n..(row + 1) * n]),
            "row {row} (position {position}): device top-k over device scores differs from the \
             host rule"
        );
    }
    eprintln!(
        "QSA score kernel: worst relative difference {worst:.3e}; top-k over device scores \
         matches the host rule"
    );
}

/// The indexer kernels after `index_qk_proj` (`q4r_qsa_query_rows`,
/// `q4r_qsa_compress_rows`, `q4r_qsa_tail_rows`, then scores and top-k) against
/// the host `Qwen4QsaIndexer`, through `CudaBackend::qwen4_qsa_indexer_probe`.
/// Both read the same projection output (the host indexer's projection is the
/// identity), 6,144 tokens of the real geometry fed as 256-row prefill chunks,
/// short chunks and single decode steps, so the pooled keys and the unfinished
/// block cross chunk boundaries. Every block score must match the host's within
/// rounding (a key pooled from the wrong tokens or rotated at the wrong position
/// moves its scores by far more), and the device's selection must be the host
/// rule's selection over the device's scores, exactly.
#[test]
#[ignore = "GPU: run with --ignored on a free CUDA device"]
fn qsa_indexer_kernels_match_the_host_indexer() {
    let Ok(cuda) = tritium_cuda::CudaBackend::new(0) else {
        eprintln!("skipping Qwen4 QSA indexer kernels: no CUDA device");
        return;
    };
    let (heads, head_dim, ratio, rotary_dim) = (4usize, 128usize, 4usize, 64usize);
    let (rope_theta, eps) = (1e7f32, 1e-6f32);
    let width = (heads + 1) * head_dim;
    let tokens = 6144usize;
    let geometry = tritium_nn::Qwen4QsaGeometry {
        hidden: width,
        heads,
        head_dim,
        budget: QSA_BUDGET,
        compress_ratio: ratio,
        rotary_dim,
        rope_theta,
        rms_norm_eps: eps,
    };
    let mut rng = Rng(0x95a_0005);
    let qk: Vec<f32> = (0..tokens * width).map(|_| rng.next() * 2.0).collect();
    let q_norm: Vec<f32> = (0..head_dim).map(|_| rng.next() * 0.5).collect();
    let k_norm: Vec<f32> = (0..head_dim).map(|_| rng.next() * 0.5).collect();
    let identity: Vec<f32> = (0..width * width)
        .map(|index| f32::from(u8::from(index / width == index % width)))
        .collect();
    let indexer = tritium_nn::Qwen4QsaIndexer::new(
        geometry,
        dense(identity, width, width),
        q_norm.clone(),
        k_norm.clone(),
    )
    .unwrap();
    let backend = CpuBackend::new();
    let mut cache = indexer.new_cache(tokens).unwrap();
    let positions: Vec<usize> = (0..tokens).collect();
    let (host_selections, host_scores) = indexer
        .forward_scored(&backend, &qk, &positions, &mut cache)
        .unwrap();

    // 256-row chunks to the budget, then short chunks and decode steps that
    // leave blocks unfinished across calls, then 256-row chunks again.
    let mut chunks = vec![tritium_cuda::QWEN4_PREFILL_CHUNK; QSA_BUDGET / 256];
    chunks.extend([3, 1, 1, 1, 7, 1, 2, 5, 1, 1, 1, 1]);
    let mut fed: usize = chunks.iter().sum();
    while fed < tokens {
        let next = (tokens - fed).min(tritium_cuda::QWEN4_PREFILL_CHUNK);
        chunks.push(next);
        fed += next;
    }
    let qsa = tritium_cuda::Qwen4ResidentQsaSpec {
        heads,
        head_dim,
        budget: QSA_BUDGET,
        compress_ratio: ratio,
        indexers: Vec::new(),
    };
    let indexer_spec = tritium_cuda::Qwen4ResidentIndexerSpec {
        qk_proj: &[],
        q_norm: &q_norm,
        k_norm: &k_norm,
    };
    let (device_scores, device_selections) = cuda
        .qwen4_qsa_indexer_probe(
            &qk,
            &qsa,
            &indexer_spec,
            rotary_dim,
            rope_theta,
            eps,
            &chunks,
        )
        .unwrap();
    let blocks = tokens / ratio;
    assert_eq!(device_scores.len(), tokens * blocks);
    assert_eq!(device_selections.len(), tokens);
    let (mut worst, mut sparse, mut same_as_host) = (0.0f32, 0usize, 0usize);
    for token in 0..tokens {
        let got_scores = &device_scores[token * blocks..(token + 1) * blocks];
        let got = &device_selections[token];
        if geometry.is_dense(token) {
            assert!(
                host_selections[token] == tritium_nn::Qwen4QsaSelection::Dense && got.is_empty(),
                "token {token}: within the dense limit both must select every token"
            );
            assert!(got_scores.iter().all(|&score| score.to_bits() == 0));
            continue;
        }
        sparse += 1;
        let complete = (token + 1) / ratio;
        let want_scores = &host_scores[token];
        assert_eq!(want_scores.len(), complete);
        let scale = want_scores
            .iter()
            .fold(0.0f32, |acc, value| acc.max(value.abs()));
        for (block, (&g, &w)) in got_scores[..complete].iter().zip(want_scores).enumerate() {
            let error = (g - w).abs() / scale;
            worst = worst.max(error);
            assert!(
                error < 1e-4,
                "token {token}, block {block}: device score {g} vs host {w}"
            );
        }
        let rule = match tritium_nn::qwen4_qsa_select(&geometry, token, &got_scores[..complete])
            .unwrap()
        {
            tritium_nn::Qwen4QsaSelection::Sparse(selected) => selected,
            tritium_nn::Qwen4QsaSelection::Dense => unreachable!("token {token} is sparse"),
        };
        assert!(
            got.iter()
                .map(|&index| index as u32)
                .eq(rule.iter().copied()),
            "token {token}: device selection differs from the host rule over the device's scores"
        );
        same_as_host += usize::from(host_selections[token].tokens(token) == rule);
    }
    eprintln!(
        "QSA indexer kernels over {tokens} tokens ({} chunks): {sparse} sparse rows, worst score \
         relative difference {worst:.3e}, selection equal to the host's own on \
         {same_as_host}/{sparse}",
        chunks.len()
    );
}
