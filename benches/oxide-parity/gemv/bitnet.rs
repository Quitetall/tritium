//! External CPU-only reference client. The ABI is generated from the pinned
//! Microsoft llama.cpp submodule, using exactly the headers of that build.
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code
)]
mod ffi {
    include!(env!("BITNET_BINDINGS"));
}
use ffi::*;
use std::ffi::CString;
use std::io::Read;
use std::time::Instant;

struct Session {
    model: *mut llama_model,
    ctx: *mut llama_context,
    vocab: usize,
}
impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: only this session owns these two handles, in dependency order.
        unsafe {
            if !self.ctx.is_null() {
                llama_free(self.ctx);
            }
            if !self.model.is_null() {
                llama_model_free(self.model);
            }
            llama_backend_free();
        }
    }
}

impl Session {
    fn open(path: &str) -> Self {
        let file = CString::new(path).unwrap();
        let mut session = Self {
            model: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
            vocab: 0,
        };
        // SAFETY: this process creates a single CPU session. The loader reads
        // the filename synchronously and both handles are checked before use.
        unsafe {
            llama_backend_init();
            let mut p = llama_model_default_params();
            p.n_gpu_layers = 0;
            session.model = llama_model_load_from_file(file.as_ptr(), p);
            assert!(!session.model.is_null(), "model load");
            let vocab = llama_model_get_vocab(session.model);
            assert!(!vocab.is_null());
            let count = llama_vocab_n_tokens(vocab);
            assert_eq!(count, 128256);
            session.vocab = count as usize;
            let mut context = llama_context_default_params();
            context.n_ctx = 512;
            context.n_threads = 14;
            context.n_threads_batch = 14;
            session.ctx = llama_init_from_model(session.model, context);
            assert!(!session.ctx.is_null(), "context");
        }
        session
    }
    fn reset(&mut self) {
        // SAFETY: the live context owns this cache, with no outstanding work.
        unsafe {
            let memory = llama_get_memory(self.ctx);
            assert!(!memory.is_null());
            llama_memory_clear(memory, true);
        }
    }
    fn step(&mut self, input: &mut [i32]) -> &[f32] {
        assert!(!input.is_empty() && input.len() <= 6);
        // SAFETY: the batch borrows input through decode and logits retrieval.
        // The final-logit slice cannot survive another mutable session call.
        unsafe {
            let batch = llama_batch_get_one(input.as_mut_ptr(), input.len() as i32);
            assert_eq!(llama_decode(self.ctx, batch), 0);
            let scores = llama_get_logits_ith(self.ctx, -1);
            assert!(!scores.is_null());
            std::slice::from_raw_parts(scores, self.vocab)
        }
    }
}

fn winner(row: &[f32]) -> usize {
    assert!(!row.is_empty());
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(args.len() == 1 || args.len() == 2 && args[1] == "--conditional");
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let ids = text
        .split_whitespace()
        .map(|s| s.parse::<i32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(ids.len(), 262);
    assert!(ids.iter().all(|x| (0..128256).contains(x)));
    let mut s = Session::open(&args[0]);
    if args.len() == 2 {
        diagnostic(&mut s, &ids);
        return;
    }
    for rep in 0..4 {
        s.reset();
        let mut prompt = ids[..6].to_vec();
        let start = Instant::now();
        let mut token = winner(s.step(&mut prompt)) as i32;
        let mut matches = usize::from(token == ids[6]);
        let begin = Instant::now();
        for &target in &ids[7..] {
            token = winner(s.step(std::slice::from_mut(&mut token))) as i32;
            matches += usize::from(token == target);
        }
        let tps = 255. / begin.elapsed().as_secs_f64();
        let prefill = (begin - start).as_secs_f64() * 1e6;
        println!(
            r#"{{"rep":{rep},"matches":{matches},"prefill_us":{prefill:.1},"decode_tps":{tps:.4}}}"#
        );
    }
}

fn diagnostic(session: &mut Session, ids: &[i32]) {
    for mode in 0..3 {
        session.reset();
        let start = if mode == 2 { 1 } else { 6 };
        let mut prefix = ids[..start].to_vec();
        let mut chosen = -1;
        for pos in start..ids.len() {
            let mut prev = if mode == 0 { chosen } else { ids[pos - 1] };
            let logits = if pos == start {
                session.step(&mut prefix)
            } else {
                session.step(std::slice::from_mut(&mut prev))
            };
            assert!(logits.iter().all(|x| x.is_finite()));
            let id = winner(logits);
            chosen = id as i32;
            let target = ids[pos];
            let best = logits[id];
            let score = logits[target as usize];
            let gap = best - score;
            let rank = 1 + logits.iter().filter(|&&x| x > score).count();
            let second = logits
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != id)
                .map(|(_, x)| *x)
                .fold(f32::NEG_INFINITY, f32::max);
            let margin = best - second;
            let sum = logits
                .iter()
                .map(|&x| (f64::from(x) - f64::from(best)).exp())
                .sum::<f64>();
            let nll = sum.ln() + f64::from(best) - f64::from(score);
            let (best, gap, margin) = (f64::from(best), f64::from(gap), f64::from(margin));
            println!(
                r#"{{"mode":{mode},"pos":{pos},"winner":{chosen},"target":{target},"rank":{rank},"winning_logit":{best},"margin":{margin},"gap":{gap},"nll":{nll}}}"#
            );
        }
    }
}
