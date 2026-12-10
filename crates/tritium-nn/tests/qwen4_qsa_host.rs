//! Qwen4 QSA (indexed attention) on the host.
//!
//! 1. Against the PyTorch reference: `fixtures/qwen4_qsa_golden.json`, written by
//!    `fixtures/qwen4_qsa_golden.py` from transformers' own `Qwen4MoeTextAttention`
//!    and `Qwen4MoeTextQSAIndexer` (tiny random config, float32, CPU). The same
//!    LCG builds the weights and inputs here; the indexer's block scores, every
//!    query's selection and the attention output must match, for a whole-sequence
//!    prefill and for a cached prefill + chunk + decode run, at a context far past
//!    the selection threshold. The fixture's crafted tie cases check the top-k
//!    rule (ties, `-0.0`, NaN) against the reference's `select_compression_indices`.
//! 2. The host runner with indexers bound: incremental decode reproduces the
//!    whole-sequence forward past the budget, contexts within the dense limit are
//!    bit-identical to the dense runner, and the cache limit follows the indexers.

use serde_json::{Value, json};
use tritium_cpu::CpuBackend;
use tritium_nn::{
    DenseLinear, Projection, Qwen4F32Embedding, Qwen4HyperConnection, Qwen4MoeCheckpointConfig,
    Qwen4MoeLayer, Qwen4MoeMixer, Qwen4MoeRouter, Qwen4MoeTextConfig, Qwen4MoeTextRunner,
    Qwen4MoeWeights, Qwen4QsaGeometry, Qwen4QsaIndexer, Qwen4QsaSelection, Qwen4SparseMoe,
    Qwen35DeltaNet, Qwen35DeltaNetWeights, Qwen35FullAttention, Qwen35FullAttentionWeights,
    SwiGluExpertStore, SwiGluMlp, qwen4_mixer_config, qwen4_qsa_select,
};
use tritium_spec::TernaryBackend;

const GOLDEN: &str = include_str!("fixtures/qwen4_qsa_golden.json");
const REAL_CONFIG: &str = include_str!("fixtures/qwen4-35b-a3b-config.json");

/// The LCG the golden generator mirrors.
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
        dense(self.vec(n_out * k_in, scale), n_out, k_in)
    }
}

fn dense(data: Vec<f32>, n_out: usize, k_in: usize) -> Projection {
    Projection::Dense(DenseLinear::new_exact(data, n_out, k_in).unwrap())
}

fn base64_f32(text: &str) -> Vec<f32> {
    let mut lookup = [255u8; 256];
    for (index, &symbol) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        .iter()
        .enumerate()
    {
        lookup[symbol as usize] = index as u8;
    }
    let mut bytes = Vec::with_capacity(text.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0u32;
    for &symbol in text.as_bytes() {
        if symbol == b'=' {
            break;
        }
        let value = lookup[symbol as usize];
        assert!(value != 255, "bad base64 symbol");
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
        }
    }
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "f32 data must be a multiple of 4 bytes");
    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

fn usize_of(value: &Value) -> usize {
    value.as_u64().expect("integer") as usize
}

/// A Qwen4 text config with every override applied to the real config.
fn config_with(overrides: &[(&str, Value)], theta: f64, mrope: Value) -> Qwen4MoeTextConfig {
    let mut value: Value = serde_json::from_str(REAL_CONFIG).expect("config");
    let text = &mut value["text_config"];
    for (key, replacement) in overrides {
        text[*key] = replacement.clone();
    }
    text["rope_parameters"]["rope_theta"] = json!(theta);
    text["rope_parameters"]["mrope_section"] = mrope;
    Qwen4MoeCheckpointConfig::from_hf_config(&value.to_string())
        .expect("tiny config")
        .text
}

struct Golden {
    value: Value,
    config: Qwen4MoeTextConfig,
    hidden: usize,
    sequence: usize,
}

fn golden() -> Golden {
    let value: Value = serde_json::from_str(GOLDEN).expect("golden json");
    let hidden = usize_of(&value["hidden"]);
    let config = config_with(
        &[
            ("num_hidden_layers", json!(2)),
            ("full_attention_interval", json!(2)),
            ("layer_types", json!(["linear_attention", "full_attention"])),
            ("hidden_size", json!(hidden)),
            ("vocab_size", json!(64)),
            ("eos_token_id", json!(63)),
            ("bos_token_id", json!(63)),
            ("hc_count", json!(2)),
            ("hc_lowrank", json!(4)),
            ("linear_num_key_heads", json!(2)),
            ("linear_num_value_heads", json!(4)),
            ("linear_key_head_dim", json!(4)),
            ("linear_value_head_dim", json!(4)),
            ("num_attention_heads", value["heads"].clone()),
            ("num_key_value_heads", value["kv_heads"].clone()),
            ("head_dim", value["head_dim"].clone()),
            ("num_experts", json!(4)),
            ("num_experts_per_tok", json!(2)),
            ("moe_intermediate_size", json!(8)),
            ("shared_expert_intermediate_size", json!(8)),
            ("ple_layer_ids", json!([1])),
            ("ple_embed_dim", json!(16)),
            ("heads_per_ngram", json!(2)),
            ("ngram_vocab_size_base", json!(97)),
            ("make_ngram_vocab_size_divisible_by", json!(8)),
            ("indexer_n_heads", value["indexer_heads"].clone()),
            ("indexer_head_dim", value["indexer_head_dim"].clone()),
            ("indexer_budget", value["budget"].clone()),
            ("indexer_compress_ratio", value["compress_ratio"].clone()),
            ("rms_norm_eps", value["rms_norm_eps"].clone()),
        ],
        value["rope_theta"].as_f64().unwrap(),
        json!([2, 1, 1]),
    );
    let sequence = usize_of(&value["sequence"]);
    Golden {
        value,
        config,
        hidden,
        sequence,
    }
}

/// The golden layer: its attention, its indexer and the input rows.
fn golden_layer(golden: &Golden) -> (Qwen35FullAttention, Qwen4QsaIndexer, Vec<f32>) {
    let mut rng = Rng(golden.value["seed"].as_u64().unwrap());
    let mut tensors = std::collections::BTreeMap::new();
    for entry in golden.value["weights"].as_array().unwrap() {
        let name = entry[0].as_str().unwrap().to_owned();
        let shape: Vec<usize> = entry[1].as_array().unwrap().iter().map(usize_of).collect();
        let scale = entry[2].as_f64().unwrap() as f32;
        let len = shape.iter().product();
        tensors.insert(name, (shape, rng.vec(len, scale)));
    }
    let rows = rng.vec(
        golden.sequence * golden.hidden,
        golden.value["input_scale"].as_f64().unwrap() as f32,
    );
    let mut take = |name: &str| tensors.remove(name).expect(name);
    let mut projection = |name: &str| {
        let (shape, data) = take(name);
        dense(data, shape[0], shape[1])
    };
    let q = projection("q_proj.weight");
    let k = projection("k_proj.weight");
    let v = projection("v_proj.weight");
    let o = projection("o_proj.weight");
    let index_qk = projection("indexer.index_qk_proj.weight");
    let mut vector = |name: &str| take(name).1;
    let attention = Qwen35FullAttention::new(
        &qwen4_mixer_config(&golden.config),
        Qwen35FullAttentionWeights::new(
            q,
            k,
            v,
            o,
            vector("q_norm.weight"),
            vector("k_norm.weight"),
        ),
    )
    .unwrap();
    let geometry = Qwen4QsaGeometry::from_config(&golden.config).unwrap();
    assert_eq!(geometry.rotary_dim, usize_of(&golden.value["rotary_dim"]));
    let indexer = Qwen4QsaIndexer::new(
        geometry,
        index_qk,
        vector("indexer.q_layernorm.weight"),
        vector("indexer.k_layernorm.weight"),
    )
    .unwrap();
    (attention, indexer, rows)
}

fn max_abs(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()))
}

fn max_diff(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .fold(0.0f32, |acc, (g, w)| acc.max((g - w).abs()))
}

#[test]
fn indexer_and_sparse_attention_match_the_pytorch_reference() {
    let golden = golden();
    let (attention, indexer, rows) = golden_layer(&golden);
    let backend = CpuBackend::new();
    let backend: &dyn TernaryBackend = &backend;
    let geometry = *indexer.geometry();
    let (h, n) = (golden.hidden, golden.sequence);
    let blocks = n / geometry.compress_ratio;
    let positions: Vec<usize> = (0..n).collect();

    // Whole-sequence prefill.
    let mut index_cache = indexer.new_cache(n).unwrap();
    let (selections, scores) = indexer
        .forward_scored(backend, &rows, &positions, &mut index_cache)
        .unwrap();
    let want_scores = base64_f32(golden.value["scores_f32_b64"].as_str().unwrap());
    let score_scale = max_abs(&want_scores).max(1e-30);
    let mut worst_score = 0.0f32;
    let mut sparse = 0usize;
    for (token, (selection, row_scores)) in selections.iter().zip(&scores).enumerate() {
        let want: Vec<u32> = golden.value["selections"][token]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| index.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            selection.tokens(token),
            want,
            "query {token}: selection differs from the reference"
        );
        assert_eq!(
            *selection == Qwen4QsaSelection::Dense,
            geometry.is_dense(token)
        );
        if !row_scores.is_empty() {
            sparse += 1;
            let reference = &want_scores[token * blocks..token * blocks + row_scores.len()];
            worst_score = worst_score.max(max_diff(row_scores, reference) / score_scale);
        }
    }
    assert!(sparse > 64, "the golden must exercise sparse queries");
    assert!(
        worst_score < 1e-5,
        "block scores: worst relative difference {worst_score:.3e}"
    );

    let mut kv_cache = attention.new_cache(n).unwrap();
    let mut prefill = vec![0.0f32; n * h];
    attention
        .forward_selected(
            backend,
            &rows,
            &positions,
            &mut kv_cache,
            &selections,
            &mut prefill,
        )
        .unwrap();
    let want_prefill = base64_f32(golden.value["prefill_output_f32_b64"].as_str().unwrap());
    let scale = max_abs(&want_prefill);
    let prefill_error = max_diff(&prefill, &want_prefill) / scale;
    assert!(
        prefill_error < 1e-5,
        "prefill output: worst relative difference {prefill_error:.3e}"
    );

    // The reference's cached run: prefill, a chunk, single decode steps.
    let mut index_cache = indexer.new_cache(n).unwrap();
    let mut kv_cache = attention.new_cache(n).unwrap();
    let mut cached = Vec::with_capacity(n * h);
    let mut start = 0usize;
    for segment in golden.value["segments"].as_array().unwrap() {
        let length = usize_of(segment);
        let chunk = &rows[start * h..(start + length) * h];
        let chunk_positions: Vec<usize> = (start..start + length).collect();
        let chunk_selections = indexer
            .forward(backend, chunk, &chunk_positions, &mut index_cache)
            .unwrap();
        assert_eq!(chunk_selections, selections[start..start + length]);
        let mut out = vec![0.0f32; length * h];
        attention
            .forward_selected(
                backend,
                chunk,
                &chunk_positions,
                &mut kv_cache,
                &chunk_selections,
                &mut out,
            )
            .unwrap();
        cached.extend(out);
        start += length;
    }
    assert_eq!(start, n);
    assert_eq!(
        index_cache.blocks().len(),
        blocks * geometry.head_dim,
        "one pooled key per complete block"
    );
    let want_cached = base64_f32(golden.value["cached_output_f32_b64"].as_str().unwrap());
    let cached_error = max_diff(&cached, &want_cached) / scale;
    assert!(
        cached_error < 1e-5,
        "cached output: worst relative difference {cached_error:.3e}"
    );
    let self_error = max_diff(&cached, &prefill) / scale;
    assert!(
        self_error < 1e-5,
        "cached vs prefill on the host: {self_error:.3e}"
    );
    eprintln!(
        "QSA vs PyTorch: {n} queries ({sparse} sparse), selections identical, scores {worst_score:.2e}, \
         prefill {prefill_error:.2e}, cached {cached_error:.2e}"
    );
}

/// The selection rule on ties, against the reference's own
/// `select_compression_indices` (`deterministic=True`): crafted score rows tie
/// at the top-k boundary (all zeros, a few positives among zeros, three-valued
/// rows, equal positives, `-0.0` beside `+0.0`, NaN). Columns past a query's
/// complete blocks hold 9.0 in the fixture; the host never sees them.
#[test]
fn selection_ties_match_the_pytorch_reference() {
    let golden = golden();
    let geometry = Qwen4QsaGeometry::from_config(&golden.config).unwrap();
    let cases = &golden.value["tie_cases"];
    let n = golden.sequence;
    let blocks = n / geometry.compress_ratio;
    let scores = base64_f32(cases["scores_f32_b64"].as_str().unwrap());
    assert_eq!(scores.len(), n * blocks);
    let mut sparse = 0usize;
    for token in 0..n {
        let want: Vec<u32> = cases["selections"][token]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| index.as_u64().unwrap() as u32)
            .collect();
        let complete = (token + 1) / geometry.compress_ratio;
        let row = &scores[token * blocks..token * blocks + complete];
        let selection = qwen4_qsa_select(&geometry, token, row).unwrap();
        assert_eq!(
            selection.tokens(token),
            want,
            "tie case {token}: selection differs from the reference"
        );
        sparse += usize::from(selection != Qwen4QsaSelection::Dense);
    }
    let boundary_ties = usize_of(&cases["boundary_ties"]);
    assert!(
        sparse > 64 && boundary_ties > 64,
        "the tie cases must tie at the boundary"
    );
    eprintln!(
        "QSA ties vs PyTorch: {sparse} sparse rows, {boundary_ties} tied at the top-k boundary, \
         selections identical (plain torch.topk differs on {})",
        cases["plain_topk_changes"]
    );
}

// ---------------------------------------------------------------- the runner

const HIDDEN: usize = 16;
const HC: usize = 2;
const LOWRANK: usize = 4;
const VOCAB: usize = 64;
const EOS: u32 = 63;
const BUDGET: usize = 16;
const RATIO: usize = 4;

fn runner_config() -> Qwen4MoeTextConfig {
    config_with(
        &[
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
            ("ple_layer_ids", json!([])),
            ("indexer_head_dim", json!(8)),
            ("indexer_budget", json!(BUDGET)),
            ("indexer_compress_ratio", json!(RATIO)),
            ("max_position_embeddings", json!(4096)),
        ],
        10_000.0,
        json!([1, 1, 0]),
    )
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

/// A 2-layer model (DeltaNet, then QSA attention) and its attention layer's
/// indexer, both from `seed`; `with_indexers` binds the indexer.
fn runner(seed: u64, with_indexers: bool) -> Qwen4MoeTextRunner {
    let config = runner_config();
    let mixer_config = qwen4_mixer_config(&config);
    let mut rng = Rng(seed);
    let dn = &config.delta_net;
    let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
    let value_heads = dn.num_value_heads as usize;
    let value_width = value_heads * dn.value_head_dim as usize;
    let conv_width = 2 * key_width + value_width;
    let kernel = dn.conv_kernel_dim as usize;
    let fa = &config.full_attention;
    let head_dim = fa.head_dim as usize;
    let query_width = fa.num_heads as usize * head_dim;
    let kv_width = fa.num_key_value_heads as usize * head_dim;
    let experts = config.moe.num_experts as usize;
    let inter = config.moe.moe_intermediate_size as usize;

    let mut layers = Vec::new();
    for kind in 0..2 {
        let mixer = if kind == 0 {
            Qwen4MoeMixer::DeltaNet(
                Qwen35DeltaNet::new(
                    &mixer_config,
                    Qwen35DeltaNetWeights::new(
                        rng.dense(conv_width, HIDDEN),
                        rng.dense(value_width, HIDDEN),
                        rng.dense(value_heads, HIDDEN),
                        rng.dense(value_heads, HIDDEN),
                        rng.dense(HIDDEN, value_width),
                        rng.vec(conv_width * kernel, 0.5),
                        rng.vec(dn.value_head_dim as usize, 0.2)
                            .into_iter()
                            .map(|w| 1.0 + w)
                            .collect(),
                        rng.vec(value_heads, 1.0),
                        rng.vec(value_heads, 1.0),
                    ),
                )
                .unwrap(),
            )
        } else {
            Qwen4MoeMixer::Attention(
                Qwen35FullAttention::new(
                    &mixer_config,
                    Qwen35FullAttentionWeights::new(
                        rng.dense(2 * query_width, HIDDEN),
                        rng.dense(kv_width, HIDDEN),
                        rng.dense(kv_width, HIDDEN),
                        rng.dense(HIDDEN, query_width),
                        rng.vec(head_dim, 0.2),
                        rng.vec(head_dim, 0.2),
                    ),
                )
                .unwrap(),
            )
        };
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
        let shared = SwiGluMlp::new(
            rng.dense(inter, HIDDEN),
            rng.dense(inter, HIDDEN),
            rng.dense(HIDDEN, inter),
        )
        .unwrap();
        let moe = Qwen4SparseMoe::new(
            router,
            Box::new(store) as tritium_nn::Qwen4ExpertStore,
            shared,
            rng.dense(1, HIDDEN),
        )
        .unwrap();
        layers.push(Qwen4MoeLayer {
            ple: None,
            attn_hyper_connection: hyper_connection(&mut rng, true),
            mixer,
            mlp_hyper_connection: hyper_connection(&mut rng, true),
            moe,
        });
    }
    let final_mixer = hyper_connection(&mut rng, false);
    let embedding = Qwen4F32Embedding::new(rng.vec(VOCAB * HIDDEN, 2.0), VOCAB, HIDDEN).unwrap();
    let lm_head = rng.dense(VOCAB, HIDDEN);
    let geometry = Qwen4QsaGeometry::from_config(&config).unwrap();
    let indexer = Qwen4QsaIndexer::new(
        geometry,
        rng.dense(geometry.qk_width(), HIDDEN),
        rng.vec(geometry.head_dim, 0.4),
        rng.vec(geometry.head_dim, 0.4),
    )
    .unwrap();
    let runner = Qwen4MoeTextRunner::new(
        &config,
        Qwen4MoeWeights {
            embedding: Box::new(embedding),
            layers,
            final_mixer,
            lm_head,
        },
        Box::new(CpuBackend::new()),
    )
    .unwrap();
    if with_indexers {
        runner.with_qsa_indexers(vec![None, Some(indexer)]).unwrap()
    } else {
        runner
    }
}

fn tokens(count: usize) -> Vec<u32> {
    (0..count)
        .map(|index| ((index * 37 + index / 7) % (VOCAB - 1)) as u32)
        .collect()
}

#[test]
fn runner_decode_past_the_budget_reproduces_the_whole_sequence() {
    let runner = runner(0x05a_0001, true);
    let tokens = tokens(96);
    let mut whole = runner.new_cache(tokens.len()).unwrap();
    let all = runner.forward_all(&tokens, &mut whole).unwrap();
    // Prefill 23 tokens (past the dense limit of 19), then decode. The host
    // DeltaNet continues a cache one token at a time, so the runner takes no
    // multi-token chunk after the prefill; the golden's cached run covers the
    // indexer on a mid-sequence chunk.
    let mut cache = runner.new_cache(tokens.len()).unwrap();
    let mut rows = runner.forward_all(&tokens[..23], &mut cache).unwrap();
    for &token in &tokens[23..] {
        rows.extend(runner.forward_last(&[token], &mut cache).unwrap());
    }
    let scale = max_abs(&all);
    let error = max_diff(&rows, &all) / scale;
    assert!(
        error < 1e-4,
        "incremental vs whole sequence: relative {error:.3e}"
    );
}

#[test]
fn runner_within_the_dense_limit_is_the_dense_runner() {
    let dense = runner(0x05a_0002, false);
    let qsa = runner(0x05a_0002, true);
    let limit = BUDGET + RATIO - 1;
    let tokens = tokens(limit);
    let mut a = dense.new_cache(BUDGET).unwrap();
    let mut b = qsa.new_cache(limit).unwrap();
    let want = dense.forward_all(&tokens[..BUDGET], &mut a).unwrap();
    let got = qsa.forward_all(&tokens[..BUDGET], &mut b).unwrap();
    assert_eq!(got, want, "QSA within the budget differs from dense");
    // Up to the dense limit the selection is still every token.
    let mut c = qsa.new_cache(limit).unwrap();
    let mut d = qsa.new_cache(limit).unwrap();
    let whole = qsa.forward_all(&tokens, &mut c).unwrap();
    let mut stepped = Vec::new();
    for &token in &tokens {
        stepped.extend(qsa.forward_last(&[token], &mut d).unwrap());
    }
    let error = max_diff(&stepped, &whole) / max_abs(&whole);
    assert!(error < 1e-4, "dense-limit stepping: {error:.3e}");
    // The dense runner refuses a cache past the budget; with indexers the limit
    // is `max_position_embeddings`.
    assert!(dense.new_cache(BUDGET + 1).is_err());
    assert!(qsa.new_cache(4096).is_ok());
    assert!(qsa.new_cache(4097).is_err());
}

#[test]
fn indexers_must_sit_on_exactly_the_attention_layers() {
    let config = runner_config();
    let geometry = Qwen4QsaGeometry::from_config(&config).unwrap();
    let mut rng = Rng(7);
    let mut indexer = || {
        Qwen4QsaIndexer::new(
            geometry,
            rng.dense(geometry.qk_width(), HIDDEN),
            vec![0.0; geometry.head_dim],
            vec![0.0; geometry.head_dim],
        )
        .unwrap()
    };
    let base = || runner(0x05a_0003, false);
    assert!(base().with_qsa_indexers(vec![None, None]).is_err());
    assert!(
        base()
            .with_qsa_indexers(vec![Some(indexer()), Some(indexer())])
            .is_err()
    );
    assert!(base().with_qsa_indexers(vec![Some(indexer())]).is_err());
    assert!(
        base()
            .with_qsa_indexers(vec![None, Some(indexer())])
            .is_ok()
    );
}
