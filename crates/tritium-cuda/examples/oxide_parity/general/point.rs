//! Activation, embedding, projection and selection contracts.
use super::*;

fn normalize(name: &str, input: &Inputs, out: &mut Inputs) {
    let width = if name.starts_with("act_") {
        input.scalar("k")
    } else {
        input.scalar("n")
    };
    let rows = if name.contains("batch") {
        input.scalar("m")
    } else {
        1
    };
    for row in 0..rows {
        let start = row * width;
        let mut values = if name.starts_with("gate_") {
            let x = input.get_data("gate_up");
            (0..width)
                .map(|i| x[i].max(0.).powi(2) * x[width + i])
                .collect()
        } else {
            let source = if name.starts_with("act_") { "act" } else { "x" };
            input.get_data(source)[start..start + width].to_vec()
        };
        if !name.starts_with("act_") {
            let mut sum = [0f32; 256];
            for (j, x) in values.iter().enumerate() {
                sum[j % 256] += x * x;
            }
            let inverse = 1. / (tree(&mut sum) / width as f32 + input.get_data("eps")[0]).sqrt();
            for (x, w) in values.iter_mut().zip(input.get_data("w")) {
                *x = *x * inverse * w;
            }
        }
        let mut dst = "out";
        if name.contains("quant") {
            let peak = values.iter().fold(0f32, |mx, x| mx.max(x.abs()));
            let factor = if peak == 0. { 0. } else { 127. / peak };
            for v in &mut values {
                *v = if peak == 0. {
                    0.
                } else {
                    (*v * factor).round_ties_even().clamp(-128., 127.)
                };
            }
            dst = if out.contains_key("q") { "q" } else { "q_out" };
            let scale = if out.contains_key("scale") {
                "scale"
            } else {
                "act_scale"
            };
            out.put(scale, row, &[peak / 127.]);
        }
        out.put(dst, start, &values);
    }
}

fn logits(name: &str, input: &Inputs, out: &mut Inputs) {
    let (n, vocab) = (input.scalar("n_embd"), input.scalar("vocab"));
    let rows = if name.contains("tiled") {
        input.scalar("m")
    } else {
        1
    };
    let em = input.get_data("embd");
    for r in 0..rows {
        let h = &input.get_data("h")[r * n..(r + 1) * n];
        for w in 0..vocab {
            let value = if name == "lm_head_f32" {
                h.iter()
                    .zip(&em[w * n..])
                    .fold(0., |sum, (x, y)| sum + x * y)
            } else {
                let mut sums = [0f32; 32];
                for (i, x) in h.iter().enumerate() {
                    let j = w * n + i;
                    let scale = if name.ends_with("i8") {
                        input.get_data("scales")[j / 64]
                    } else {
                        1.
                    };
                    sums[i % 32] += scale * (x * em[j]);
                }
                tree(&mut sums)
            };
            out.put("logits", r * vocab + w, &[value]);
        }
    }
}

fn maximum(pairs: impl Iterator<Item = (f32, i32)>) -> (f32, i32) {
    pairs.fold((f32::NEG_INFINITY, -1), |winner, candidate| {
        if candidate.0 > winner.0 || (candidate.0 == winner.0 && candidate.1 > winner.1) {
            candidate
        } else {
            winner
        }
    })
}

fn argmax(name: &str, input: &Inputs, out: &mut Inputs) {
    for r in 0..input.scalar("m") {
        if name.contains("combine") {
            let winner = maximum(
                (r * 16..r * 16 + 16)
                    .map(|i| (input.get_data("pvals")[i], input.get_data("pidx")[i] as i32)),
            );
            out.put("out", r, &[winner.1 as f32]);
            continue;
        }
        let n = input.scalar("vocab");
        let partial = name.contains("partial");
        let blocks = if partial { 16 } else { 1 };
        let width = n.div_ceil(blocks);
        for b in 0..blocks {
            let (v, i) = maximum(
                (b * width..n.min((b + 1) * width))
                    .map(|i| (input.get_data("logits")[r * n + i], i as i32)),
            );
            if partial {
                out.put("pvals", r * blocks + b, &[v]);
                out.put("pidx", r * blocks + b, &[i as f32]);
            } else {
                out.put("out", r, &[i as f32]);
            }
        }
    }
}

pub(super) fn reference(name: &str, input: &Inputs, out: &mut Inputs) -> Result<()> {
    if name.starts_with("rmsnorm_")
        || name.starts_with("gate_norm_")
        || name.starts_with("act_quant_")
    {
        normalize(name, input, out);
    } else if name.starts_with("lm_head_") {
        logits(name, input, out);
    } else if name.starts_with("argmax_") {
        argmax(name, input, out);
    } else if name.starts_with("embedding_gather_") {
        let n = input.scalar("n_embd");
        let tokens = if input.contains_key("tokens") {
            input.get_data("tokens").to_vec()
        } else if input.contains_key("tok") {
            vec![input.get_data("tok")[0]]
        } else {
            vec![input.get_data("ctrl")[0]]
        };
        for (r, t) in tokens.iter().enumerate() {
            let index = (*t as usize) * n;
            out.put("out", r * n, &input.get_data("table")[index..index + n]);
        }
    } else if name.starts_with("scale_mul_") {
        let n = input.scalar("n");
        let scales = if name.contains("batch") {
            &input.get_data("act_scale")[..input.scalar("m")]
        } else {
            &input.get_data("s")[..1]
        };
        for (r, s) in scales.iter().enumerate() {
            for x in &mut out.get_mut("out").unwrap().data[r * n..(r + 1) * n] {
                *x *= s;
            }
        }
    } else {
        match name {
            "draft_chain_advance" => {
                let step = input.scalar("step");
                let token = input.get_data("am_out")[0].max(0.);
                if input.scalar("halt") != 0 {
                    out.put("chain_out", step, &[-1.]);
                } else {
                    out.put("chain_out", step, &[token]);
                    if token == input.get_data("eos")[0] {
                        out.put("halt", 0, &[1.]);
                    } else {
                        let ctrl = input.get_data("ctrl");
                        out.put("ctrl", 0, &[token, ctrl[1] + 1., ctrl[2] + 1.]);
                    }
                }
            }
            "softmax_f32" => {
                let (width, rows) = (input.scalar("row_len"), input.scalar("rows"));
                for row in out.get_mut("x").unwrap().data[..width * rows].chunks_exact_mut(width) {
                    softmax(row);
                }
            }
            "relu2_gate_f32" => {
                for (x, v) in out.get_mut("gate").unwrap().data[..input.scalar("n")]
                    .iter_mut()
                    .zip(input.get_data("up"))
                {
                    *x = x.max(0.).powi(2) * v;
                }
            }
            "residual_add_f32" => {
                for (x, y) in out.get_mut("x").unwrap().data[..input.scalar("n")]
                    .iter_mut()
                    .zip(input.get_data("y"))
                {
                    *x += y;
                }
            }
            _ => anyhow::bail!("missing general oracle for {name}"),
        }
    }
    Ok(())
}

#[test]
fn ties_nans_and_empty_argmax_shards() {
    let values = [(1., 3), (f32::NAN, 9), (1., 5), (0., 7)];
    assert_eq!(maximum(values.into_iter()), (1., 5));
    assert_eq!(maximum(std::iter::empty()), (f32::NEG_INFINITY, -1));
}
