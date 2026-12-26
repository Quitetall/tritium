//! Check fused and tiled attention against both the split kernels and a
//! scalar CPU evaluation. Preserve the event sweep and all stripe overrides.
use super::*;
const LENGTHS: [usize; 29] = [
    1, 7, 8, 9, 31, 32, 33, 39, 40, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512,
    513, 1024, 1025, 2048, 4095, 4096,
];
const CAP: usize = 4096;

fn reference(q: &[f32], k: &[f32], v: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let width = q.len() / 4;
    let mut out = vec![0.; q.len()];
    let scale = 1. / (dim as f32).sqrt();
    for (head, query) in q.chunks_exact(dim).enumerate() {
        let offset = head / 4 * dim;
        let mut weights = k
            .chunks_exact(width)
            .take(n)
            .map(|keys| {
                let mut dot = 0f32;
                for (x, y) in query.iter().zip(&keys[offset..]) {
                    dot += x * y;
                }
                dot * scale
            })
            .collect::<Vec<_>>();
        let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut denominator = 0.;
        for w in &mut weights {
            *w = f64::from(*w - max).exp() as f32;
            denominator += *w;
        }
        let inv = 1. / denominator;
        let result = &mut out[head * dim..(head + 1) * dim];
        for (p, values) in weights.iter().zip(v.chunks_exact(width)) {
            let weight = p * inv;
            for (x, y) in result.iter_mut().zip(&values[offset..]) {
                *x += weight * y;
            }
        }
    }
    out
}

pub(super) fn run(d: &Driver, images: &mut [Image; 2], mode: &str) -> Result<()> {
    let [prior, next] = images;
    let score = prior.function("gqa_attention_scores_g")?.clone();
    let reduce = prior.function("gqa_attention_reduce_g")?;
    let fused = next.function("attention_exact")?.clone();
    let tiled = matches!(mode, "long" | "tiled");
    let transpose = if tiled {
        Some(next.function("attention_tiled")?.clone())
    } else {
        None
    };
    let s = &d.stream;
    let mut rng = Random::new(500);
    let mut sample = |count: usize| {
        (0..count)
            .map(|_| ((rng.next() % 8193) as i32 - 4096) as f32 / 1024.)
            .collect::<Vec<_>>()
    };
    for (dim, kv) in [(64usize, 3usize), (128, 5)] {
        let heads = kv * 4;
        let (q, k, v) = (
            sample(heads * dim),
            sample(CAP * kv * dim),
            sample(CAP * kv * dim),
        );
        let (dq, dk, dv) = (s.clone_htod(&q)?, s.clone_htod(&k)?, s.clone_htod(&v)?);
        let mut scores = s.alloc_zeros::<f32>(CAP * heads)?;
        let projection = s.alloc_zeros::<u8>(2560 * 512)?;
        let gate = s.alloc_zeros::<u8>(13824 * 512)?;
        let use_tile = tiled && dim == 128;
        let mut mirror = s.alloc_zeros::<f32>(if use_tile { k.len() } else { 1 })?;
        if use_tile {
            let refresh = next.function("refresh_keys")?;
            let mut start = 0u32;
            for end in [5u32, 31, 32, 33, 522, CAP as u32] {
                // SAFETY: the six contiguous ranges fit exactly CAP*640 floats.
                unsafe {
                    s.launch_builder(refresh)
                        .arg(&dk)
                        .arg(&mut mirror)
                        .arg(&start)
                        .arg(&end)
                        .launch(config((end - start) as usize * 640))?;
                }
                start = end;
            }
            let actual = download(d, &mirror)?;
            for (tile, src) in actual
                .as_chunks::<{ 640 * 32 }>()
                .0
                .iter()
                .zip(k.as_chunks::<{ 640 * 32 }>().0.iter())
            {
                for (c, stripe) in tile.as_chunks::<32>().0.iter().enumerate() {
                    ensure!(
                        stripe.iter().eq(src[c..].iter().step_by(640)),
                        "key mirror at column {c}"
                    );
                }
            }
        }
        let scale = 1. / (dim as f32).sqrt();
        let (cap, nh, nkv, width) = (CAP as i32, heads as i32, kv as i32, dim as i32);
        for n in LENGTHS {
            let expected = reference(&q, &k, &v, n, dim);
            for columns in [0i32, 32, 64, 128] {
                if dim == 64 && columns != 0 {
                    continue;
                }
                let ctrl = s.clone_htod(&[0, n as i32 - 1, n as i32 - 1, columns])?;
                let mut control = s.clone_htod(&vec![f32::NAN; q.len()])?;
                let mut out = s.clone_htod(&vec![f32::from_bits(0x7fc00001); q.len()])?;
                // SAFETY: the original split launch geometry covers CAP tokens,
                // with one independent score slab and reduction per query head.
                unsafe {
                    s.launch_builder(&score)
                        .arg(&dq)
                        .arg(&dk)
                        .arg(&mut scores)
                        .arg(&ctrl)
                        .arg(&cap)
                        .arg(&nh)
                        .arg(&nkv)
                        .arg(&width)
                        .arg(&scale)
                        .launch(grid(heads, CAP / 32, 32, 0))?;
                    s.launch_builder(reduce)
                        .arg(&dv)
                        .arg(&scores)
                        .arg(&mut control)
                        .arg(&ctrl)
                        .arg(&cap)
                        .arg(&nh)
                        .arg(&nkv)
                        .arg(&width)
                        .launch(grid(heads, 1, 128, CAP * 4))?;
                }
                let split = download(d, &control)?;
                // The device and host may differ on transcendental rounding.
                // The comparison between device implementations stays bit exact.
                let error = compare("attention CPU", &expected, &split, 1e-5)?;
                let cfg = grid(
                    heads * (dim / 32) + if dim == 128 { 64 } else { 0 },
                    1,
                    256,
                    CAP * 4,
                );
                let launch = |tile: bool, dst: &mut CudaSlice<f32>| -> Result<()> {
                    let kernel = if tile {
                        transpose.as_ref().unwrap()
                    } else {
                        &fused
                    };
                    let mut call = s.launch_builder(kernel);
                    call.arg(&dq)
                        .arg(&dk)
                        .arg(&dv)
                        .arg(dst)
                        .arg(&ctrl)
                        .arg(&nkv)
                        .arg(&width)
                        .arg(&scale)
                        .arg(&projection)
                        .arg(&gate);
                    if tile {
                        call.arg(&mirror);
                    }
                    // SAFETY: each CTA owns up to 128 columns. The extra CTAs
                    // only prefetch from the two allocated projection spans.
                    unsafe {
                        call.launch(cfg)?;
                    }
                    Ok(())
                };
                launch(use_tile, &mut out)?;
                compare("attention", &split, &download(d, &out)?, 0.)?;
                if mode == "long" && dim == 128 && n >= 512 && n.is_power_of_two() {
                    for round in 0..6 {
                        for turn in 0..2 {
                            let tile = (round + turn) % 2 == 1;
                            let us = d.time(|| {
                                for _ in 0..128 {
                                    launch(tile, &mut out)?;
                                }
                                Ok(())
                            })? / 128.;
                            compare("long attention", &split, &download(d, &out)?, 0.)?;
                            println!("long {n} {columns} {round} {} {us:.5}", u8::from(tile));
                        }
                    }
                }
                if mode == "time" && columns == 0 && dim == 128 && n <= 257 {
                    let us = d.time(|| {
                        for _ in 0..512 {
                            launch(false, &mut out)?;
                        }
                        Ok(())
                    })? / 512.;
                    compare("timed attention", &split, &download(d, &out)?, 0.)?;
                    println!("time {n} {us:.4} us");
                }
                println!("dim={dim} n={n} columns={columns} cpu_max_abs={error} PASS");
            }
        }
    }
    Ok(())
}
#[test]
fn varying_heads_share_kv_and_exclude_the_tail() {
    for (dim, kv) in [(64, 3), (128, 5)] {
        let width = dim * kv;
        let q = vec![0.; width * 4];
        let k = vec![0.; 3 * width];
        let mut v = (0..3 * width).map(|i| (i / dim) as f32).collect::<Vec<_>>();
        v[2 * width..].fill(f32::NAN);
        let out = reference(&q, &k, &v, 2, dim);
        for (head, row) in out.chunks_exact(dim).enumerate() {
            assert!(row.iter().all(|&x| x == (head / 4) as f32 + kv as f32 / 2.));
        }
    }
    assert_eq!(LENGTHS.last(), Some(&CAP));
}
