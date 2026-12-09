//! Qwen4-MoE host runner on synthetic weights: a 2-layer model (DeltaNet with
//! PLE, then gated attention) whose incremental decode must reproduce its
//! whole-sequence forward, and whose dense-attention limit is enforced.

use serde_json::{Value, json};
use tritium_cpu::CpuBackend;
use tritium_nn::{
    DenseLinear, Projection, Qwen4F32Embedding, Qwen4HyperConnection, Qwen4MoeCheckpointConfig,
    Qwen4MoeLayer, Qwen4MoeMixer, Qwen4MoeRouter, Qwen4MoeTextConfig, Qwen4MoeTextRunner,
    Qwen4MoeWeights, Qwen4Ple, Qwen4PleF32Table, Qwen4PleNgramHasher, Qwen4PleWeights,
    Qwen4SparseMoe, Qwen35DeltaNet, Qwen35DeltaNetWeights, Qwen35FullAttention,
    Qwen35FullAttentionWeights, SwiGluExpertStore, SwiGluMlp, qwen4_mixer_config,
};

const REAL_CONFIG: &str = include_str!("fixtures/qwen4-35b-a3b-config.json");

const HIDDEN: usize = 16;
const HC: usize = 2;
const LOWRANK: usize = 4;
const VOCAB: usize = 64;
const EOS: u32 = 63;

fn tiny_config() -> Qwen4MoeTextConfig {
    let mut value: Value = serde_json::from_str(REAL_CONFIG).expect("config");
    let text = &mut value["text_config"];
    for (key, replacement) in [
        ("num_hidden_layers", json!(2)),
        ("full_attention_interval", json!(2)),
        ("layer_types", json!(["linear_attention", "full_attention"])),
        ("hidden_size", json!(HIDDEN)),
        ("vocab_size", json!(VOCAB)),
        ("eos_token_id", json!(EOS)),
        ("bos_token_id", json!(EOS)),
        ("hc_count", json!(HC)),
        ("hc_lowrank", json!(LOWRANK)),
        ("linear_num_key_heads", json!(2)),
        ("linear_num_value_heads", json!(4)),
        ("linear_key_head_dim", json!(4)),
        ("linear_value_head_dim", json!(4)),
        ("num_attention_heads", json!(4)),
        ("num_key_value_heads", json!(2)),
        ("head_dim", json!(16)),
        ("num_experts", json!(4)),
        ("num_experts_per_tok", json!(2)),
        ("moe_intermediate_size", json!(8)),
        ("shared_expert_intermediate_size", json!(8)),
        ("ple_layer_ids", json!([1])),
        ("ple_embed_dim", json!(16)),
        ("heads_per_ngram", json!(2)),
        ("ngram_vocab_size_base", json!(97)),
        ("make_ngram_vocab_size_divisible_by", json!(8)),
        ("indexer_head_dim", json!(8)),
        ("indexer_budget", json!(32)),
    ] {
        text[key] = replacement;
    }
    text["rope_parameters"]["mrope_section"] = json!([1, 1, 0]);
    Qwen4MoeCheckpointConfig::from_hf_config(&value.to_string())
        .expect("tiny config")
        .text
}

/// Deterministic small weights.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next() * scale).collect()
    }

    fn dense(&mut self, n_out: usize, k_in: usize) -> Projection {
        let scale = 2.0 / (k_in as f32).sqrt();
        Projection::Dense(
            DenseLinear::new_exact(self.vec(n_out * k_in, scale), n_out, k_in).unwrap(),
        )
    }
}

fn hyper_connection(rng: &mut Rng, inject: bool) -> Qwen4HyperConnection {
    let width = HC * HIDDEN;
    let norm = rng.vec(width, 0.2);
    let down = rng.dense(LOWRANK, width);
    let up = rng.dense(width, LOWRANK);
    if inject {
        let inject = rng.dense(HC, width);
        Qwen4HyperConnection::new(HC, HIDDEN, LOWRANK, 1e-6, norm, down, up, inject).unwrap()
    } else {
        Qwen4HyperConnection::new_mixer(HC, HIDDEN, LOWRANK, 1e-6, norm, down, up).unwrap()
    }
}

fn moe(rng: &mut Rng, config: &Qwen4MoeTextConfig) -> Qwen4SparseMoe<tritium_nn::Qwen4ExpertStore> {
    let experts = config.moe.num_experts as usize;
    let inter = config.moe.moe_intermediate_size as usize;
    let shared = config.moe.shared_expert_intermediate_size as usize;
    let router = Qwen4MoeRouter::new(
        rng.dense(experts, HIDDEN),
        config.moe.num_experts_per_tok as usize,
        true,
    )
    .unwrap();
    let store = SwiGluExpertStore::from_dense_f32(
        &rng.vec(experts * 2 * inter * HIDDEN, 0.5),
        &rng.vec(experts * HIDDEN * inter, 0.5),
        experts,
        HIDDEN,
        inter,
    )
    .unwrap();
    let shared_mlp = SwiGluMlp::new(
        rng.dense(shared, HIDDEN),
        rng.dense(shared, HIDDEN),
        rng.dense(HIDDEN, shared),
    )
    .unwrap();
    let store: tritium_nn::Qwen4ExpertStore = Box::new(store);
    Qwen4SparseMoe::new(router, store, shared_mlp, rng.dense(1, HIDDEN)).unwrap()
}

fn tiny_runner(seed: u64) -> Qwen4MoeTextRunner {
    let config = tiny_config();
    let mixer_config = qwen4_mixer_config(&config);
    let mut rng = Rng(seed);
    let dn = &config.delta_net;
    let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
    let value_heads = dn.num_value_heads as usize;
    let value_width = value_heads * dn.value_head_dim as usize;
    let conv_width = 2 * key_width + value_width;
    let kernel = dn.conv_kernel_dim as usize;

    let ple_config = config.ple.as_ref().unwrap();
    let hasher = Qwen4PleNgramHasher::new(ple_config, config.vocab_size, 0).unwrap();
    let head_dim = ple_config.head_dim() as usize;
    let rows = hasher.padded_rows();
    let table =
        Qwen4PleF32Table::new(rng.vec(rows as usize * head_dim, 1.0), rows, head_dim).unwrap();
    let width = HC * HIDDEN;
    let embed = ple_config.embed_dim as usize;
    let ple_weights = Qwen4PleWeights::new(
        rng.dense(width, embed),
        rng.dense(HIDDEN, embed),
        rng.vec(width, 0.2),
        rng.vec(width, 0.2),
        rng.vec(width, 0.2),
        rng.vec(width * ple_config.conv_kernel_size as usize, 0.5),
    );
    let ple = Qwen4Ple::new(&config, 0, Box::new(table), ple_weights).unwrap();

    let delta = Qwen35DeltaNet::new(
        &mixer_config,
        Qwen35DeltaNetWeights::new(
            rng.dense(conv_width, HIDDEN),
            rng.dense(value_width, HIDDEN),
            rng.dense(value_heads, HIDDEN),
            rng.dense(value_heads, HIDDEN),
            rng.dense(HIDDEN, value_width),
            rng.vec(conv_width * kernel, 0.5),
            rng.vec(dn.value_head_dim as usize, 0.5)
                .into_iter()
                .map(|w| 1.0 + w)
                .collect(),
            rng.vec(value_heads, 0.5),
            rng.vec(value_heads, 0.5),
        ),
    )
    .unwrap();
    let layer0 = Qwen4MoeLayer {
        ple: Some(ple),
        attn_hyper_connection: hyper_connection(&mut rng, true),
        mixer: Qwen4MoeMixer::DeltaNet(delta),
        mlp_hyper_connection: hyper_connection(&mut rng, true),
        moe: moe(&mut rng, &config),
    };

    let fa = &config.full_attention;
    let fa_head = fa.head_dim as usize;
    let query_width = fa.num_heads as usize * fa_head;
    let kv_width = fa.num_key_value_heads as usize * fa_head;
    let attention = Qwen35FullAttention::new(
        &mixer_config,
        Qwen35FullAttentionWeights::new(
            rng.dense(2 * query_width, HIDDEN),
            rng.dense(kv_width, HIDDEN),
            rng.dense(kv_width, HIDDEN),
            rng.dense(HIDDEN, query_width),
            rng.vec(fa_head, 0.2),
            rng.vec(fa_head, 0.2),
        ),
    )
    .unwrap();
    let layer1 = Qwen4MoeLayer {
        ple: None,
        attn_hyper_connection: hyper_connection(&mut rng, true),
        mixer: Qwen4MoeMixer::Attention(attention),
        mlp_hyper_connection: hyper_connection(&mut rng, true),
        moe: moe(&mut rng, &config),
    };

    let weights = Qwen4MoeWeights {
        embedding: Box::new(
            Qwen4F32Embedding::new(rng.vec(VOCAB * HIDDEN, 2.0), VOCAB, HIDDEN).unwrap(),
        ),
        layers: vec![layer0, layer1],
        final_mixer: hyper_connection(&mut rng, false),
        lm_head: rng.dense(VOCAB, HIDDEN),
    };
    Qwen4MoeTextRunner::new(&config, weights, Box::new(CpuBackend::new())).unwrap()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{what}[{i}] is not finite");
        assert!(
            (g - w).abs() <= 1e-4 * scale,
            "{what}[{i}]: stepwise {g} vs sequence {w} (scale {scale})"
        );
    }
}

/// Includes an EOS mid-stream, which resets the PLE n-gram window.
const TOKENS: [u32; 9] = [5, 17, 42, 5, 17, EOS, 9, 30, 30];

#[test]
fn stepwise_decode_equals_sequence_forward() {
    let runner = tiny_runner(7);
    let mut cache = runner.new_cache(16).unwrap();
    let sequence = runner.forward_all(&TOKENS, &mut cache).unwrap();
    assert_eq!(cache.len(), TOKENS.len());
    assert!(
        sequence.iter().any(|v| v.abs() > 1e-3),
        "logits are degenerate"
    );

    let mut cache = runner.new_cache(16).unwrap();
    for (position, &token) in TOKENS.iter().enumerate() {
        let logits = runner.forward_last(&[token], &mut cache).unwrap();
        assert_close(
            &logits,
            &sequence[position * VOCAB..(position + 1) * VOCAB],
            &format!("position {position}"),
        );
    }
}

#[test]
fn prefill_then_decode_equals_sequence_forward() {
    let runner = tiny_runner(11);
    let mut cache = runner.new_cache(16).unwrap();
    let sequence = runner.forward_all(&TOKENS, &mut cache).unwrap();

    let mut cache = runner.new_cache(16).unwrap();
    let prefill = runner.forward_last(&TOKENS[..4], &mut cache).unwrap();
    assert_close(&prefill, &sequence[3 * VOCAB..4 * VOCAB], "prefill last");
    for (position, &token) in TOKENS.iter().enumerate().skip(4) {
        let logits = runner.forward_last(&[token], &mut cache).unwrap();
        assert_close(
            &logits,
            &sequence[position * VOCAB..(position + 1) * VOCAB],
            &format!("position {position}"),
        );
    }
}

#[test]
fn contexts_past_the_qsa_budget_are_refused() {
    let runner = tiny_runner(3);
    assert_eq!(runner.dense_context_limit(), 32);
    assert!(runner.new_cache(32).is_ok());
    let error = match runner.new_cache(33) {
        Ok(_) => panic!("a cache past the QSA budget must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("indexer budget"), "{error}");

    let mut cache = runner.new_cache(4).unwrap();
    assert!(runner.forward_last(&[1, 2, 3, 4, 5], &mut cache).is_err());
}
