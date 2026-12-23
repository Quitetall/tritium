//! Diagnose BitNet divergence on free generation and two fixed histories.
//! The CUDA path uses the ordinary model forward, separate from graph timing.
use std::time::Instant;
use tritium_cpu as _;
#[cfg(feature = "cuda")]
use tritium_cuda as _;
use tritium_nn::ModelRunner;

fn describe(logits: &[f32], target: usize) -> (usize, usize, f32, f32, f64) {
    assert!(target < logits.len() && logits.len() >= 2);
    assert!(logits.iter().all(|v| v.is_finite()));
    // The external bitnet.cpp comparison chooses the first maximum.
    let mut best = 0;
    let mut second = f32::NEG_INFINITY;
    let mut rank = 1;
    for (i, &v) in logits.iter().enumerate() {
        rank += usize::from(v > logits[target]);
        if v > logits[best] {
            second = logits[best];
            best = i;
        } else if i != best {
            second = second.max(v);
        }
    }
    let high = f64::from(logits[best]);
    let sum: f64 = logits.iter().map(|&v| (f64::from(v) - high).exp()).sum();
    (
        best,
        rank,
        logits[best] - second,
        logits[best] - logits[target],
        sum.ln() + high - f64::from(logits[target]),
    )
}

fn main() {
    let mut args = std::env::args().skip(1);
    let backend = args.next().expect("cpu or cuda");
    let file = args.next().expect("I2_S GGUF");
    assert!(args.next().is_none());
    let start = Instant::now();
    let bytes = std::fs::read(file).unwrap();
    let init = tritium_runtime::BACKENDS
        .iter()
        .find(|e| e.name == backend && matches!(e.name, "cpu" | "cuda"))
        .expect("requested backend is unavailable")
        .init;
    let gguf = tritium_format::read_gguf(&bytes).unwrap();
    let mut runner = ModelRunner::load(&gguf, &bytes, init().unwrap()).unwrap();
    eprintln!("loaded {backend} in {:?}", start.elapsed());
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("../../tools/reference/bitnet_accept.json")).unwrap();
    let ids = |key: &str| -> Vec<u32> { serde_json::from_value(reference[key].clone()).unwrap() };
    let prompt = ids("token_ids");
    let continuation = ids("greedy_ids");
    let eval = ids("eval_ids");
    assert_eq!((prompt.len(), continuation.len()), (6, 256));
    assert_eq!(eval, [prompt.clone(), continuation].concat());
    // 0 = free generation, 1 = same prefill with forced reference tokens,
    // 2 = the acceptance perplexity protocol, scoring the prompt as well.
    for mode in 0..3 {
        let begin = Instant::now();
        let start = if mode == 2 { 1 } else { prompt.len() };
        let positions: Vec<_> = (0..start).collect();
        runner.reset();
        let mut token = 0;
        for pos in start..eval.len() {
            let forward = Instant::now();
            let logits = if pos == start {
                runner.forward(&eval[..start], &positions).unwrap()
            } else {
                let input = if mode == 0 { token } else { eval[pos - 1] };
                runner.forward(&[input], &[pos - 1]).unwrap()
            };
            let micros = forward.elapsed().as_micros();
            assert_eq!(logits.len(), 128_256);
            let target = eval[pos];
            let (winner, rank, margin, gap, nll) = describe(&logits, target as usize);
            token = u32::try_from(winner).unwrap();
            let row = serde_json::json!({
                "mode":mode, "pos":pos, "target":target, "winner":token, "rank":rank,
                "winning_logit":logits[winner], "margin":margin, "gap":gap,
                "nll":nll, "forward_us":micros
            });
            println!("{row}");
        }
        eprintln!("mode {mode} in {:?}", begin.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_and_saturated_probabilities() {
        let (best, rank, margin, gap, nll) = describe(&[2000., 0., 2000.], 2);
        assert_eq!((best, rank, margin, gap), (0, 1, 0., 0.));
        assert!((nll - 2_f64.ln()).abs() < 1e-12);
        let (best, rank, margin, gap, nll) = describe(&[-1000., 1000., -1., 5.], 0);
        assert_eq!((best, rank, margin, gap, nll), (1, 4, 995., 2000., 2000.));
    }

    #[test]
    #[should_panic]
    fn rejects_nonfinite() {
        describe(&[0., f32::NAN], 1);
    }
}
