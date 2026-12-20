//! Time single-sequence BitNet inference with a fixed prompt and a reference trace.
use std::time::Instant;
use tritium_cuda as _;
use tritium_nn::ModelRunner;

fn main() {
    let bytes = std::fs::read(std::env::args().nth(1).expect("GGUF")).unwrap();
    let init = tritium_runtime::BACKENDS
        .iter()
        .find(|e| e.name == "cuda")
        .unwrap()
        .init;
    let file = tritium_format::read_gguf(&bytes).unwrap();
    let mut runner = ModelRunner::load(&file, &bytes, init().unwrap()).unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("../../tools/reference/bitnet_accept.json")).unwrap();
    let ids = |key: &str| -> Vec<u32> { serde_json::from_value(reference[key].clone()).unwrap() };
    let prompt = ids("token_ids");
    let expected = ids("greedy_ids");
    let positions: Vec<_> = (0..prompt.len()).collect();
    // Untimed teacher forcing gives the same input even after an argmax divergence.
    if let Some(dest) = std::env::args().nth(2) {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create_new(dest).unwrap());
        runner.reset();
        let mut logits = runner.forward(&prompt, &positions).unwrap();
        for (i, &id) in expected.iter().enumerate() {
            for value in &logits {
                out.write_all(&value.to_le_bytes()).unwrap();
            }
            if i + 1 < expected.len() {
                logits = runner.forward(&[id], &[prompt.len() + i]).unwrap();
            }
        }
        out.flush().unwrap();
    }
    // A short path through graph capture, replay and teardown for memcheck.
    let smoke = std::env::var_os("TRITIUM_DECODE_SMOKE").is_some();
    let repeats = if smoke { 0 } else { 6 };
    let steps = if smoke { 2 } else { expected.len() - 1 };
    let chain = std::env::var("TRITIUM_GENERATE_CHUNK").map_or(1, |s| s.parse::<usize>().unwrap());
    assert!((1..=64).contains(&chain));
    for rep in 0..=repeats {
        runner.reset();
        let start = Instant::now();
        let logits = runner.forward(&prompt, &positions).unwrap();
        let mut token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let prefill = start.elapsed();
        let mut generated = Vec::with_capacity(expected.len());
        generated.push(token);
        let begin = Instant::now();
        for i in (0..steps).step_by(chain) {
            if chain == 1 {
                token = runner
                    .decode_greedy_step(token, prompt.len() + i)
                    .unwrap()
                    .expect("CUDA graph");
                generated.push(token);
            } else {
                let k = chain.min(steps - i);
                let ids = runner
                    .decode_greedy_chain(token, prompt.len() + i, k, u32::MAX)
                    .unwrap()
                    .expect("CUDA chain");
                assert_eq!(ids.len(), k);
                token = ids[k - 1];
                generated.extend(ids);
            }
        }
        let elapsed = begin.elapsed();
        println!(
            "{}",
            serde_json::json!({"chain":chain,"rep":rep,"prompt":prompt.len(),"tokens":generated,"first_divergence":generated.iter().zip(&expected).position(|(a,b)|a!=b),"prefill_us":prefill.as_micros(),"decode_us":elapsed.as_micros(),"decode_tps":steps as f64/elapsed.as_secs_f64()})
        );
    }
}
