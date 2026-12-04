//! Qwen4-MoE PLE against the reference golden produced by
//! `tests/fixtures/qwen4_ple_golden.py` (a verbatim transcription of the
//! transformers 6259c23 `modeling_qwen4_moe.py` hashing, prime and layer code).

use serde_json::{Value, json};
use tritium_cpu::CpuBackend;
use tritium_nn::{
    DenseLinear, Projection, Qwen4MoeCheckpointConfig, Qwen4MoeTextConfig, Qwen4Ple,
    Qwen4PleF32Table, Qwen4PleNgramHasher, Qwen4PleWeights,
};

const GOLDEN: &str = include_str!("fixtures/qwen4_ple_golden.json");
const REAL_CONFIG: &str = include_str!("fixtures/qwen4-35b-a3b-config.json");

fn golden() -> Value {
    serde_json::from_str(GOLDEN).expect("golden json")
}

fn i64s(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_i64().expect("i64"))
        .collect()
}

fn u64s(value: &Value) -> Vec<u64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .flat_map(|v| match v.as_array() {
            Some(row) => row.iter().map(|x| x.as_u64().expect("u64")).collect(),
            None => vec![v.as_u64().expect("u64")],
        })
        .collect()
}

fn f32s(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_f64().expect("f64") as f32)
        .collect()
}

fn real_hasher() -> (Qwen4MoeTextConfig, Qwen4PleNgramHasher) {
    let config = Qwen4MoeTextConfig::from_hf_config(REAL_CONFIG).expect("real config");
    let ple = config.ple.as_ref().expect("checkpoint has PLE");
    // ple_layer_ids = [2] is one-indexed: zero-based decoder layer 1, PLE module 0.
    let index = ple.ple_index_for_layer(1).expect("layer 1 has PLE");
    assert_eq!(index, 0);
    let hasher = Qwen4PleNgramHasher::new(ple, config.vocab_size, index).expect("hasher");
    (config, hasher)
}

#[test]
fn real_checkpoint_table_geometry_matches_reference() {
    let golden = golden();
    let real = &golden["real"];
    let (config, hasher) = real_hasher();
    let ple = config.ple.as_ref().expect("ple");
    assert_eq!(ple.seed, real["seed"].as_u64().expect("seed"));
    assert_eq!(hasher.multipliers(), i64s(&real["multipliers"]));
    assert_eq!(hasher.head_vocab_sizes(), i64s(&real["head_vocab_sizes"]));
    assert_eq!(hasher.head_offsets(), i64s(&real["head_offsets"]));
    assert_eq!(hasher.head_vocab_sizes().len(), 16);

    // The 16 prime head vocabularies sum to 160,003,086 rows; padded up to a
    // multiple of make_ngram_vocab_size_divisible_by = 512 they give the real
    // `per_layer_token_embd` row count, 160,003,584.
    let sum: i64 = hasher.head_vocab_sizes().iter().sum();
    assert_eq!(sum, 160_003_086);
    assert_eq!(hasher.total_vocab_size(), 160_003_086);
    assert_eq!(hasher.padded_rows(), 160_003_584);
    assert_eq!(
        hasher.padded_rows(),
        real["padded_rows"].as_u64().expect("rows")
    );
}

#[test]
fn real_checkpoint_hash_ids_match_reference_exactly() {
    let golden = golden();
    let real = &golden["real"];
    let (_, hasher) = real_hasher();
    let heads = hasher.ngram_heads();
    let eos = hasher.eos_token_id();
    assert_eq!(eos, 248_044);
    let start = vec![eos; hasher.context_len()];

    for case in real["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let tokens = i64s(&case["tokens"]);
        let expected = u64s(&case["ids"]);

        let mut whole = vec![0_u64; tokens.len() * heads];
        hasher
            .hash_tokens(&start, &tokens, &mut whole)
            .expect("hash");
        assert_eq!(whole, expected, "sequence ids for {name}");

        // Token by token with the rolling context the decode cache keeps.
        let mut context = start.clone();
        let mut stepwise = Vec::new();
        for &token in &tokens {
            let mut row = vec![0_u64; heads];
            hasher
                .hash_tokens(&context, &[token], &mut row)
                .expect("step");
            stepwise.extend_from_slice(&row);
            context.remove(0);
            context.push(token);
        }
        assert_eq!(stepwise, expected, "stepwise ids for {name}");
    }

    // Ids far outside any vocabulary: i64 wrapping products, XOR, floor modulo.
    let mut wrap = vec![0_u64; 5 * heads];
    hasher
        .hash_tokens(&start, &i64s(&real["wrap_tokens"]), &mut wrap)
        .expect("wrap");
    assert_eq!(wrap, u64s(&real["wrap_ids"]));
}

/// The tiny reference geometry, expressed as a full checkpoint config.
fn tiny_config(tiny: &Value) -> Qwen4MoeTextConfig {
    let mut value: Value = serde_json::from_str(REAL_CONFIG).expect("config");
    let text = &mut value["text_config"];
    text["num_hidden_layers"] = json!(4);
    text["layer_types"] = json!([
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention"
    ]);
    text["hidden_size"] = tiny["hidden_size"].clone();
    text["hc_count"] = tiny["hc_count"].clone();
    text["vocab_size"] = tiny["vocab_size"].clone();
    text["eos_token_id"] = tiny["eos_token_id"].clone();
    text["bos_token_id"] = tiny["eos_token_id"].clone();
    text["ngram_size"] = tiny["ngram_size"].clone();
    text["heads_per_ngram"] = tiny["heads_per_ngram"].clone();
    text["ngram_vocab_size_base"] = tiny["ngram_vocab_size_base"].clone();
    text["make_ngram_vocab_size_divisible_by"] = tiny["make_ngram_vocab_size_divisible_by"].clone();
    text["seed"] = tiny["seed"].clone();
    text["ple_embed_dim"] = tiny["embed_dim"].clone();
    text["ple_conv_kernel_size"] = tiny["conv_kernel_size"].clone();
    text["rms_norm_eps"] = tiny["rms_norm_eps"].clone();
    // The golden uses ple_layer_index = 1: two PLE modules, the second on
    // one-indexed layer 3 (zero-based 2).
    text["ple_layer_ids"] = json!([1, 3]);
    Qwen4MoeCheckpointConfig::from_hf_config(&value.to_string())
        .expect("tiny config")
        .text
}

#[test]
fn tiny_ple_layer_matches_reference_forward() {
    let golden = golden();
    let tiny = &golden["tiny"];
    let config = tiny_config(tiny);
    let ple = config.ple.as_ref().expect("ple");
    let layer_idx = 2;
    assert_eq!(ple.ple_index_for_layer(layer_idx), Some(1));

    let hasher = Qwen4PleNgramHasher::new(ple, config.vocab_size, 1).expect("hasher");
    assert_eq!(hasher.multipliers(), i64s(&tiny["multipliers"]));
    assert_eq!(hasher.head_vocab_sizes(), i64s(&tiny["head_vocab_sizes"]));
    assert_eq!(
        hasher.padded_rows(),
        tiny["padded_rows"].as_u64().expect("rows")
    );
    let tokens: Vec<u32> = i64s(&tiny["tokens"])
        .into_iter()
        .map(|t| u32::try_from(t).expect("token"))
        .collect();
    let mut ids = vec![0_u64; tokens.len() * hasher.ngram_heads()];
    let token_ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    hasher
        .hash_tokens(
            &vec![hasher.eos_token_id(); hasher.context_len()],
            &token_ids,
            &mut ids,
        )
        .expect("hash");
    assert_eq!(ids, u64s(&tiny["ids"]));

    let hidden = config.hidden_size as usize;
    let width = config.hc_hidden_size() as usize;
    let embed = ple.embed_dim as usize;
    let head_dim = ple.head_dim() as usize;
    let table =
        Qwen4PleF32Table::new(f32s(&tiny["table"]), hasher.padded_rows(), head_dim).expect("table");
    let weights = Qwen4PleWeights::new(
        Projection::Dense(
            DenseLinear::new_exact(f32s(&tiny["key_proj"]), width, embed).expect("key_proj"),
        ),
        Projection::Dense(
            DenseLinear::new_exact(f32s(&tiny["value_proj"]), hidden, embed).expect("value_proj"),
        ),
        f32s(&tiny["norm_key"]),
        f32s(&tiny["norm_query"]),
        f32s(&tiny["norm_conv"]),
        f32s(&tiny["conv1d"]),
    );
    let layer = Qwen4Ple::new(&config, layer_idx, Box::new(table), weights).expect("bind");
    let backend = CpuBackend::new();
    let expected = f32s(&tiny["expected"]);
    let x0 = f32s(&tiny["x"]);

    let mut sequence = x0.clone();
    layer
        .forward_sequence(&backend, &tokens, &mut sequence)
        .expect("sequence");
    let mut stepwise = x0;
    let mut cache = layer.new_cache();
    for (t, &token) in tokens.iter().enumerate() {
        layer
            .decode_step(
                &backend,
                token,
                &mut stepwise[t * width..(t + 1) * width],
                &mut cache,
            )
            .expect("step");
    }
    for (name, actual) in [("sequence", &sequence), ("stepwise", &stepwise)] {
        for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= 2e-5 * (1.0 + e.abs()),
                "{name} index {index}: {a} vs reference {e}"
            );
        }
    }
}
