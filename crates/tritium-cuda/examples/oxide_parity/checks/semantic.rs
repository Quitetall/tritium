//! Decoder operations and stateful temporal blocks. The mathematical
//! references here operate on host slices, including both final states.
use super::*;
use Arg::{Buffer as P, Wide, Word as W};

const SEED: u64 = 0xf123456789abcdef;
const DOMAIN: u64 = 817;
const EPS: f32 = 1e-5;
const SCALE: f32 = 0.125;
const HEADS: usize = 4;

fn signed(input: &[f32], cols: usize) -> Vec<f32> {
    // A one-element Hadamard block is the identity. Apply the stable host
    // sign schedule per row, resetting the column counter for each row.
    let mut x = input.to_vec();
    for row in x.chunks_exact_mut(cols) {
        tritium_core::apply_basis(
            row,
            tritium_schema::Basis::SignedRht {
                block: 1,
                seed: SEED,
                domain: DOMAIN,
            },
        )
        .unwrap();
    }
    x
}
fn normalize(row: &mut [f32], w: &[f32], centered: bool) {
    let mut sums = [0f32; 256];
    for (i, x) in row.iter().enumerate() {
        sums[i % 256] += x * x;
    }
    let inv = 1. / (tree(&mut sums) / row.len() as f32 + EPS).sqrt();
    for (x, gain) in row.iter_mut().zip(w) {
        *x = (*x * inv) * if centered { 1. + gain } else { *gain };
    }
}

fn dense(d: &Driver, images: &mut [Image; 2], rng: &mut Random, cols: usize) -> Result<()> {
    let count = 5 * cols;
    let mut random = |n: usize, div: f32| {
        (0..n)
            .map(|_| ((rng.next() % 8193) as i32 - 4096) as f32 / div)
            .collect::<Vec<_>>()
    };
    let data = random(2 * count, 357.);
    let initial = &data[..count];
    let weights = random(cols, 705.);
    let ids = [4u32, 1, 0, 3, 1];
    let src = d.stream.clone_htod(&bytes(&data, false))?;
    let weight = d.stream.clone_htod(&bytes(&weights, false))?;
    let idx = d.stream.clone_htod(
        &ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let mut check =
        |name: &str, cfg: LaunchConfig, expected: &[f32], operation: Op| -> Result<()> {
            for (j, image) in images.iter_mut().enumerate() {
                let fill = vec![f32::from_bits(0x7fc00000 + j as u32); count];
                let x = d.stream.clone_htod(&bytes(
                    if matches!(operation, Op::Gather | Op::Query) {
                        &fill
                    } else {
                        initial
                    },
                    false,
                ))?;
                let y = d.stream.clone_htod(&bytes(&fill, false))?;
                let (c, n) = (cols as u32, count as u32);
                let args = match operation {
                    Op::Gather => vec![P(&src), P(&idx), P(&x), W(c), W(n)],
                    Op::Norm(flag) => vec![P(&x), P(&weight), W(c), W(EPS.to_bits()), W(flag)],
                    Op::Finish(flag) => vec![
                        P(&x),
                        W(n),
                        W(c),
                        W(0.5f32.to_bits()),
                        W(flag),
                        Wide(SEED),
                        Wide(DOMAIN),
                    ],
                    Op::Point => vec![P(&x), P(&src), W(n)],
                    Op::Bias => vec![P(&x), P(&weight), W(c), W(n)],
                    Op::Rope(rotary, pairs) => {
                        vec![P(&x), P(&src), W(2), W(c / 2), W(rotary), W(pairs)]
                    }
                    Op::Query => vec![P(&src), P(&x), P(&y), W(c / 2), W(n)],
                    Op::Sign => vec![P(&x), W(n), W(c), Wide(SEED), Wide(DOMAIN)],
                    Op::Butterfly(block, width) => vec![P(&x), W(n / 2), W(c), W(block), W(width)],
                };
                dispatch(d, image, name, cfg, &args)?;
                let mut actual = floats(&download(d, &x)?);
                if matches!(operation, Op::Query) {
                    actual.extend(floats(&download(d, &y)?));
                }
                compare(name, expected, &actual, 0.)?;
            }
            println!("{name} cols={cols} PASS");
            Ok(())
        };
    let gather = ids
        .iter()
        .flat_map(|&r| &initial[r as usize * cols..(r as usize + 1) * cols])
        .copied()
        .collect::<Vec<_>>();
    check(
        "semantic_decoder_dense_gather",
        config(count),
        &gather,
        Op::Gather,
    )?;
    let signs = signed(initial, cols);
    for flag in [0u32, 1] {
        let mut norm = initial.to_vec();
        for row in norm.chunks_exact_mut(cols) {
            normalize(row, &weights, flag != 0);
        }
        check(
            "semantic_decoder_norm",
            grid(5, 1, 256, 0),
            &norm,
            Op::Norm(flag),
        )?;
        let source = if flag != 0 { &signs } else { initial };
        let finish = source.iter().map(|x| x * 0.5).collect::<Vec<_>>();
        check(
            "semantic_basis_finish",
            config(count),
            &finish,
            Op::Finish(flag),
        )?;
    }
    let add = initial.iter().map(|x| x + x).collect::<Vec<_>>();
    check("semantic_decoder_add", config(count), &add, Op::Point)?;
    let bias = initial
        .iter()
        .enumerate()
        .map(|(i, x)| x + weights[i % cols])
        .collect::<Vec<_>>();
    check("semantic_decoder_bias", config(count), &bias, Op::Bias)?;
    let relu = initial
        .iter()
        .map(|&x| x.max(0.) * x.max(0.) * x)
        .collect::<Vec<_>>();
    check("semantic_decoder_relu2", config(count), &relu, Op::Point)?;
    let dim = cols / 2;
    let rotary = if dim > 2 { dim - 2 } else { dim };
    let pairs = 5 * rotary;
    let mut rotated = initial.to_vec();
    for (row, angles) in rotated
        .chunks_exact_mut(cols)
        .zip(data.chunks_exact(rotary))
    {
        for head in row.chunks_exact_mut(dim) {
            for i in 0..rotary / 2 {
                let j = i + rotary / 2;
                let (a, b) = (head[i], head[j]);
                head[i] = a * angles[i] - b * angles[j];
                head[j] = b * angles[i] + a * angles[j];
            }
        }
    }
    check(
        "semantic_decoder_rope",
        config(pairs),
        &rotated,
        Op::Rope(rotary as u32, pairs as u32),
    )?;
    let mut split = vec![];
    for start in [0, dim] {
        for row in data.chunks_exact(cols) {
            split.extend_from_slice(&row[start..start + dim]);
        }
    }
    check("semantic_qwen_query_gate", config(count), &split, Op::Query)?;
    check("semantic_basis_sign", config(count), &signs, Op::Sign)?;
    let block = if cols.is_multiple_of(32) { 32 } else { 4 };
    let mut width = 1;
    while width < block {
        let mut stage = initial.to_vec();
        for chunk in stage.chunks_exact_mut(2 * width) {
            let (left, right) = chunk.split_at_mut(width);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        check(
            "semantic_basis_butterfly",
            config(count / 2),
            &stage,
            Op::Butterfly(block as u32, width as u32),
        )?;
        width *= 2;
    }
    Ok(())
}
#[derive(Clone, Copy)]
enum Op {
    Gather,
    Norm(u32),
    Finish(u32),
    Point,
    Bias,
    Rope(u32, u32),
    Query,
    Sign,
    Butterfly(u32, u32),
}

#[derive(Clone, Copy, Debug)]
enum Temporal {
    Gate,
    Swiglu,
    Conv,
    Attention,
    Mixer,
}
const TEMPORAL: [Temporal; 5] = [
    Temporal::Gate,
    Temporal::Swiglu,
    Temporal::Conv,
    Temporal::Attention,
    Temporal::Mixer,
];
fn silu(z: f32) -> f32 {
    z / (1. + (-z).exp())
}

fn temporal_oracle(op: Temporal, steps: usize, dim: usize, data: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let count = steps * HEADS * dim;
    let mut out = vec![0.; count];
    let mut state = vec![];
    match op {
        Temporal::Gate => {
            for (x, &z) in out.iter_mut().zip(data) {
                *x = z / (1. + (-z).exp());
            }
        }
        Temporal::Swiglu => {
            for (x, &z) in out.iter_mut().zip(data) {
                *x = silu(z) * z;
            }
        }
        Temporal::Conv => {
            state = data[..256 * 4].to_vec();
            out.resize(steps * 256, 0.);
            for (row, src) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<256>().0.iter())
            {
                for (i, hist) in state.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    hist.rotate_left(1);
                    hist[3] = src[i];
                    row[i] = silu(hist.iter().zip(&data[i * 4..]).map(|(x, w)| x * w).sum());
                }
            }
        }
        Temporal::Attention => {
            // Independent two-pass causal softmax, in f64 for a well
            // conditioned reference to the device's running softmax.
            for (i, result) in out.chunks_exact_mut(dim).enumerate() {
                let q = &data[i * dim..(i + 1) * dim];
                let kv = i % HEADS / 2;
                let keys: Vec<_> = data
                    .chunks_exact(2 * dim)
                    .take(3 + i / HEADS)
                    .map(|row| &row[kv * dim..(kv + 1) * dim])
                    .collect();
                let scores: Vec<_> = keys
                    .iter()
                    .map(|k| {
                        q.iter()
                            .zip(*k)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>()
                            * f64::from(SCALE)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probs: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let den = probs.iter().sum::<f64>();
                for (j, x) in result.iter_mut().enumerate() {
                    *x = (keys
                        .iter()
                        .zip(&probs)
                        .map(|(v, w)| f64::from(v[j]) * w)
                        .sum::<f64>()
                        / den) as f32;
                }
            }
        }
        Temporal::Mixer => {
            state = data[..HEADS * dim * dim].to_vec();
            for (t, row) in out.chunks_exact_mut(HEADS * dim).enumerate() {
                let raw = &data[t * 2 * HEADS * dim..];
                let kw = HEADS * dim / 2;
                for (h, matrix) in state.chunks_exact_mut(dim * dim).enumerate() {
                    let start = (h / 2) * dim;
                    let norm = |at: usize, scale: f32| {
                        let x = &raw[at..at + dim];
                        let factor = scale / (x.iter().fold(0f32, |s, &v| s + v * v) + 1e-6).sqrt();
                        x.iter().map(|v| v * factor).collect::<Vec<_>>()
                    };
                    let q = norm(start, SCALE);
                    let k = norm(kw + start, 1.);
                    let j = t * HEADS + h;
                    let beta = 1. / (1. + (-data[j]).exp());
                    let decay = (-data[h].exp() * (data[j] + data[h]).exp().ln_1p()).exp();
                    let dst = &mut row[h * dim..(h + 1) * dim];
                    for (col, x) in dst.iter_mut().enumerate() {
                        let mut predicted = 0.;
                        for (r, v) in matrix[col..].iter_mut().step_by(dim).enumerate() {
                            *v *= decay;
                            predicted += k[r] * *v;
                        }
                        let residual = (raw[2 * kw + h * dim + col] - predicted) * beta;
                        for (r, v) in matrix[col..].iter_mut().step_by(dim).enumerate() {
                            *v += residual * k[r];
                            *x += q[r] * *v;
                        }
                    }
                    let inv =
                        1. / (dst.iter().fold(0f32, |s, &v| s + v * v) / dim as f32 + EPS).sqrt();
                    for (col, x) in dst.iter_mut().enumerate() {
                        *x = *x * inv * data[col] * silu(data[j * dim + col]);
                    }
                }
            }
        }
    }
    (out, state)
}

fn temporal(d: &Driver, images: &mut [Image; 2], rng: &mut Random, steps: usize) -> Result<()> {
    let dim = if steps == 7 { 64usize } else { 32 };
    let count = steps * HEADS * dim;
    let data = (0..32768)
        .map(|_| ((rng.next() % 2049) as i32 - 1024) as f32 / 2048.)
        .collect::<Vec<_>>();
    let upload = |v: &[f32]| d.stream.clone_htod(&bytes(v, false));
    let input = upload(&data)?;
    let weights = upload(&data)?;
    let (n, w, t) = (count as u32, dim as u32, steps as u32);
    for op in TEMPORAL {
        let (expected, history) = temporal_oracle(op, steps, dim, &data);
        let mut first = None;
        let mut worst = 0f32;
        for (j, image) in images.iter_mut().enumerate() {
            let bad = d.stream.alloc_zeros::<u8>(4)?;
            let state = upload(&data)?;
            let fill = vec![f32::from_bits(0x7fc00000 + j as u32); expected.len()];
            let out = upload(if matches!(op, Temporal::Gate | Temporal::Swiglu) {
                &data[..count]
            } else {
                &fill
            })?;
            let (name, cfg, args) = match op {
                Temporal::Gate => (
                    "semantic_qwen_attention_gate",
                    config(count),
                    vec![P(&out), P(&input), W(n)],
                ),
                Temporal::Swiglu => (
                    "semantic_swiglu",
                    config(count),
                    vec![P(&out), P(&input), P(&bad), W(n)],
                ),
                Temporal::Conv => (
                    "semantic_delta_convolution",
                    grid(1, 1, 256, 0),
                    vec![
                        P(&input),
                        P(&weights),
                        P(&state),
                        P(&out),
                        W(256),
                        W(4),
                        W(t),
                    ],
                ),
                Temporal::Attention => (
                    "semantic_causal_attention",
                    grid(steps * HEADS, 1, 256, 259 * 4),
                    vec![
                        P(&input),
                        P(&weights),
                        P(&weights),
                        P(&out),
                        W(4),
                        W(2),
                        W(w),
                        W(2),
                        W(SCALE.to_bits()),
                    ],
                ),
                Temporal::Mixer => (
                    "semantic_delta_mixer",
                    grid(HEADS, 1, 256, (3 * dim + 3) * 4),
                    vec![
                        P(&input),
                        P(&weights),
                        P(&weights),
                        P(&weights),
                        P(&weights),
                        P(&weights),
                        P(&weights),
                        P(&state),
                        P(&out),
                        W(4),
                        W(w),
                        W(w),
                        W(2),
                        W(t),
                        W(SCALE.to_bits()),
                        W(EPS.to_bits()),
                    ],
                ),
            };
            dispatch(d, image, name, cfg, &args)?;
            ensure!(download(d, &bad)? == [0; 4], "{name}: invalid result");
            let mut result = floats(&download(d, &out)?);
            let saved = floats(&download(d, &state)?);
            worst = worst.max(compare(name, &expected, &result, 1e-5)?);
            worst = worst.max(compare(name, &history, &saved[..history.len()], 1e-5)?);
            compare(name, &data[history.len()..], &saved[history.len()..], 0.)?;
            result.extend_from_slice(&saved[..history.len()]);
            if let Some(control) = first.as_deref() {
                let err = compare(name, control, &result, 1e-5)?;
                println!("{name} steps={steps} max_abs={err} cpu_max_abs={worst} PASS");
            } else {
                first = Some(result);
            }
        }
    }
    Ok(())
}

pub(super) fn run(d: &Driver, images: &mut [Image; 2]) -> Result<()> {
    let mut rng = Random::new(700);
    for cols in [4, 32, 260, 512, 4096] {
        dense(d, images, &mut rng, cols)?;
    }
    for steps in [1, 7, 31] {
        temporal(d, images, &mut rng, steps)?;
    }
    Ok(())
}

#[test]
fn independent_temporal_shapes_signs_and_histories() {
    let row = vec![0.25; 260];
    let x = signed(&row, 260);
    assert_eq!(signed(&x, 260), row);
    assert_ne!(x, row);
    for (steps, dim) in [(1, 32), (7, 64), (31, 32)] {
        for op in TEMPORAL {
            let data = vec![0.25; 32768];
            let (out, state) = temporal_oracle(op, steps, dim, &data);
            assert_eq!(
                out.len(),
                steps
                    * if matches!(op, Temporal::Conv) {
                        256
                    } else {
                        HEADS * dim
                    }
            );
            assert!(out.iter().all(|x| x.is_finite()));
            match op {
                Temporal::Attention => assert!(out.iter().all(|&x| x == 0.25)),
                Temporal::Conv => assert_eq!(state, data[..1024]),
                Temporal::Mixer => assert_eq!(state.len(), HEADS * dim * dim),
                _ => assert!(state.is_empty()),
            }
        }
    }
}
