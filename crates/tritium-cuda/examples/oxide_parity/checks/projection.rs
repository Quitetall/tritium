use super::*;

fn head_dot(hidden: &[f32], row: &[u16]) -> f32 {
    let mut sums = [0f32; 32];
    for (i, (&x, &h)) in hidden.iter().zip(row).enumerate() {
        sums[i % 32] += x * f16::from_bits(h).to_f32();
    }
    tree(&mut sums)
}

pub(super) fn head(d: &Driver, images: &mut [Image; 2], correctness_only: bool) -> Result<()> {
    const VOCAB: usize = 128256;
    let [prior, next] = images;
    let name = "lm_head_warp_f16";
    let functions = [prior.function(name)?, next.function(name)?];
    let s = &d.stream;
    let mut rng = Random::new(450);
    if !correctness_only {
        println!("width,pair,prior_us,candidate_us");
    }
    for width in [768usize, 2560] {
        let hidden: Vec<_> = (0..width)
            .map(|_| ((rng.next() % 20001) as i32 - 10000) as f32 * 0.0001)
            .collect();
        let h = s.clone_htod(&hidden)?;
        let mut table = s.alloc_zeros::<u16>(width * VOCAB)?;
        let mut block = vec![0u16; width * 256];
        let mut expected = Vec::with_capacity(VOCAB);
        for row in (0..VOCAB).step_by(256) {
            for v in &mut block {
                *v = ((rng.next() & 0x8000) | (rng.next() % 0x4000)) as u16;
            }
            expected.extend(block.chunks_exact(width).map(|r| head_dot(&hidden, r)));
            s.memcpy_htod(
                &block,
                &mut table.slice_mut(row * width..(row + 256) * width),
            )?;
        }
        let mut out = s.alloc_zeros::<f32>(VOCAB)?;
        let (w, n) = (width as i32, VOCAB as i32);
        let launch = |which: usize, dst: &mut CudaSlice<f32>| -> Result<()> {
            // SAFETY: eight full warps per CTA, aligned widths and every
            // launched row backed by the checked embedding allocation.
            unsafe {
                s.launch_builder(functions[which])
                    .arg(&h)
                    .arg(&table)
                    .arg(&w)
                    .arg(&n)
                    .arg(dst)
                    .launch(grid(VOCAB / 8, 1, 256, 0))?;
            }
            Ok(())
        };
        for j in 0..2 {
            s.memcpy_htod(
                &vec![f32::from_bits(0x7fc00000 + j as u32); VOCAB],
                &mut out,
            )?;
            launch(j, &mut out)?;
            compare(name, &expected, &download(d, &out)?, 0.)?;
        }
        if correctness_only {
            println!("{name} width={width} rows={VOCAB} PASS");
            continue;
        }
        for pair in -4i32..40 {
            let mut us = [0.; 2];
            let first = (pair & 1) as usize;
            for j in [first, 1 - first] {
                us[j] = d.time(|| {
                    for _ in 0..16 {
                        launch(j, &mut out)?;
                    }
                    Ok(())
                })? / 16.;
                compare(name, &expected, &download(d, &out)?, 0.)?;
            }
            if pair >= 0 {
                println!("{width},{pair},{:.4},{:.4}", us[0], us[1]);
            }
        }
    }
    Ok(())
}

fn quantize(row: &[f32], gain: &[f32]) -> (Vec<i8>, f32) {
    let mut sums = [0f32; 256];
    for (i, x) in row.iter().enumerate() {
        sums[i % 256] += x * x;
    }
    let inv = 1. / (tree(&mut sums) / row.len() as f32 + 1e-5).sqrt();
    let scaled: Vec<_> = row.iter().zip(gain).map(|(v, w)| v * inv * w).collect();
    let peak = scaled.iter().fold(0f32, |p, x| p.max(x.abs()));
    let multiplier = if peak > 0. { 127. / peak } else { 0. };
    (
        scaled
            .iter()
            .map(|v| (v * multiplier).round_ties_even() as i8)
            .collect(),
        peak / 127.,
    )
}

fn digits() -> [[i8; 5]; 256] {
    // Decode as a single base-three rank, independently of the device's
    // packed byte products and cross-lane differences.
    std::array::from_fn(|b| {
        let rank = b * 243 / 256;
        [81, 27, 9, 3, 1].map(|p| ((rank / p) % 3) as i8 - 1)
    })
}

fn integer_dot(q: &[i8], packed: &[u8], lut: &[[i8; 5]; 256]) -> i32 {
    let mut dot = 0;
    for (stripe, act) in packed
        .as_chunks::<128>()
        .0
        .iter()
        .zip(q.as_chunks::<640>().0.iter())
    {
        for (i, &b) in stripe.iter().enumerate() {
            for (t, &v) in lut[b as usize].iter().enumerate() {
                dot += i32::from(v) * i32::from(act[t * 128 + i]);
            }
        }
    }
    dot
}

pub(super) fn qkv(d: &Driver, images: &mut [Image; 2], coop: bool) -> Result<()> {
    let [prior, next] = images;
    let norm = prior.function("rmsnorm_quant_i8")?.clone();
    let projection = prior.function("packed5_gemv")?;
    let fusion = next.function(if coop {
        "cooperative_projection"
    } else {
        "packed5_norm_qkv"
    })?;
    let (k, m, rb, eps) = (2560i32, 1i32, 512i32, 1e-5f32);
    let s = &d.stream;
    let mut rng = Random::new(700);
    let lut = digits();
    for n in [3840usize, 13824] {
        if n != 3840 && !coop {
            continue;
        }
        let packed = (0..n * 512)
            .map(|_| ((rng.next() % 243) * 256).div_ceil(243) as u8)
            .collect::<Vec<_>>();
        let weights = s.clone_htod(&packed)?;
        let mut q = s.alloc_zeros::<i8>(2560)?;
        let mut act = s.alloc_zeros::<f32>(1)?;
        for test in 0..16 {
            let row = (0..2560)
                .map(|_| {
                    if test == 0 {
                        0.
                    } else {
                        ((rng.next() % 8193) as i32 - 4096) as f32 / 127.
                    }
                })
                .collect::<Vec<_>>();
            let gain = (0..2560)
                .map(|_| ((rng.next() % 1025) as i32 - 512) as f32 / 255.)
                .collect::<Vec<_>>();
            let scales = (0..n)
                .map(|_| (rng.next() % 512) as f32 / 4096.)
                .collect::<Vec<_>>();
            let (codes, factor) = quantize(&row, &gain);
            let expected = packed
                .as_chunks::<512>()
                .0
                .iter()
                .zip(&scales)
                .map(|(r, w)| integer_dot(&codes, r, &lut) as f32 * w * factor)
                .collect::<Vec<_>>();
            let x = s.clone_htod(&row)?;
            let g = s.clone_htod(&gain)?;
            let scale = s.clone_htod(&scales)?;
            let mut control = s.clone_htod(&vec![f32::NAN; n])?;
            let mut out = s.clone_htod(&vec![f32::from_bits(0x7fc00001); n])?;
            let rows = n as i32;
            // SAFETY: the prefetch grid spans fewer than 3840 rows. Each
            // packed row has exactly 512 bytes and four groups of 640 codes.
            unsafe {
                s.launch_builder(&norm)
                    .arg(&x)
                    .arg(&g)
                    .arg(&eps)
                    .arg(&k)
                    .arg(&mut q)
                    .arg(&mut act)
                    .arg(&weights)
                    .launch(grid(49, 1, 256, 0))?;
                s.launch_builder(projection)
                    .arg(&q)
                    .arg(&weights)
                    .arg(&scale)
                    .arg(&act)
                    .arg(&mut control)
                    .arg(&m)
                    .arg(&rows)
                    .arg(&k)
                    .arg(&rb)
                    .launch(grid(n / 8, 1, 256, 0))?;
            }
            compare("split", &expected, &download(d, &control)?, 0.)?;
            ensure!(download(d, &q)? == codes, "normalization mismatch");
            compare("scale", &[factor], &download(d, &act)?, 0.)?;
            if coop {
                s.memcpy_htod(&vec![-1i8; 2560], &mut q)?;
                s.memcpy_htod(&[f32::NAN], &mut act)?;
                let height = n as u32;
                // SAFETY: launch cooperatively so the grid barrier can cover
                // all 120 blocks. Both supported row counts are multiples of 8.
                unsafe {
                    s.launch_builder(fusion)
                        .arg(&x)
                        .arg(&g)
                        .arg(&eps)
                        .arg(&weights)
                        .arg(&scale)
                        .arg(&mut out)
                        .arg(&mut q)
                        .arg(&mut act)
                        .arg(&height)
                        .launch_cooperative(grid(120, 1, 256, 0))?;
                }
                ensure!(
                    download(d, &q)? == codes,
                    "cooperative normalization mismatch"
                );
                compare("coop scale", &[factor], &download(d, &act)?, 0.)?;
            } else {
                // SAFETY: the fused projection writes 32 rows per block
                // and this path is restricted to the 3840-row QKV shape.
                unsafe {
                    s.launch_builder(fusion)
                        .arg(&x)
                        .arg(&g)
                        .arg(&eps)
                        .arg(&weights)
                        .arg(&scale)
                        .arg(&mut out)
                        .launch(grid(n / 32, 1, 256, 0))?;
                }
            }
            compare("fused", &expected, &download(d, &out)?, 0.)?;
            println!("rows={n} test {test} PASS");
        }
    }
    Ok(())
}

#[test]
fn byte_rank_and_stripe_order() {
    let lut = digits();
    for rank in 0..243usize {
        let b = (rank * 256).div_ceil(243);
        let encoded = lut[b].iter().fold(0, |s, &x| 3 * s + (x + 1) as usize);
        assert_eq!(encoded, rank);
    }
    let mut w = [(121usize * 256).div_ceil(243) as u8; 512];
    w[257] = (202usize * 256).div_ceil(243) as u8;
    let mut a = [0; 2560];
    a[1281] = -43;
    assert_eq!(integer_dot(&a, &w, &lut), -43);
    assert_eq!(quantize(&[0.; 2560], &[1.; 2560]), (vec![0; 2560], 0.));
    assert_eq!(head_dot(&[2.; 768], &[0x3800; 768]), 768.);
}
