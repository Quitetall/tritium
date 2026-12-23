//! Scalar CPU reference for the Qwen4 projection fixtures. Compile with rustc.
//! No driver, framework or device code is linked. Inputs are little-endian
//! row-major arrays from the harness. The four modes use separate layouts.
use std::io::{Read, Write};

fn bytes<const N: usize>(input: &mut impl Read, n: usize) -> Vec<[u8; N]> {
    let mut result = vec![[0u8; N]; n];
    input.read_exact(result.as_flattened_mut()).unwrap();
    result
}

fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 0 { 1.0 } else { -1.0 };
    let exponent = (bits >> 10) & 31;
    let fraction = f32::from(bits & 1023);
    match exponent {
        0 => sign * fraction * (1.0 / 16777216.),
        31 => panic!("nonfinite scale"),
        _ => sign * (1024.0 + fraction) * f32::from_bits((u32::from(exponent) + 102) << 23),
    }
}

fn scales(input: &mut impl Read, n: usize) -> Vec<f32> {
    bytes::<2>(input, n)
        .into_iter()
        .map(|v| half(u16::from_le_bytes(v)))
        .collect()
}

fn f32s(input: &mut impl Read, n: usize) -> Vec<f32> {
    bytes::<4>(input, n)
        .into_iter()
        .map(f32::from_le_bytes)
        .collect()
}

fn fold(mut lanes: [f32; 32]) -> f32 {
    // Only the lane-zero result survives a butterfly or down-shuffle tree.
    for stride in [16, 8, 4, 2, 1] {
        for i in 0..stride {
            lanes[i] += lanes[i + stride];
        }
    }
    lanes[0]
}

fn dense(w: &[f32], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len());
    let mut values = [0.; 32];
    for (i, (&weight, &input)) in w.iter().zip(x).enumerate() {
        let acc = &mut values[i / 8 % 32];
        *acc = weight.mul_add(input, *acc);
    }
    fold(values)
}

fn q8(w: &[u8], s: &[f32], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len());
    assert_eq!(w.len(), s.len() * 32);
    let mut values = [0.; 32];
    for (i, (codes, activations)) in w.chunks_exact(16).zip(x.chunks_exact(16)).enumerate() {
        let dot = codes
            .iter()
            .zip(activations)
            .fold(0., |v, (&q, &a)| f32::from(q as i8).mul_add(a, v));
        values[i % 32] = s[i / 2].mul_add(dot, values[i % 32]);
    }
    fold(values)
}

fn d2(bytes: &[u8], i: usize) -> f32 {
    let digit = bytes[i / 4] >> (2 * (i % 4)) & 3;
    assert!(digit != 3);
    f32::from(digit) - 1.
}

fn b3(bytes: &[u8], i: usize) -> f32 {
    let v = bytes[i / 5];
    assert!(v < 243);
    f32::from(v / [1, 3, 9, 27, 81][i % 5] % 3) - 1.
}

// A tile holds two half scales per plane. Split each logical group into
// 8- and 12-trit contributions in the order specified by the stream ABI.
// Decode each digit by scalar division independently of device LUTs.
fn salt(w: &[u8], s: &[f32], x: &[f32], planes: usize) -> f32 {
    assert_eq!(x.len() % 256, 0);
    assert_eq!(w.len(), x.len() / 256 * planes * 52);
    assert_eq!(s.len(), x.len() / 256 * planes * 2);
    let mut values = [0.; 32];
    for (tile, a) in x.as_chunks::<256>().0.iter().enumerate() {
        for plane in 0..planes {
            let p = tile * planes + plane;
            let digits = &w[52 * p..52 * (p + 1)];
            for word in 0..13 {
                let start = word * 20;
                let lane = (p * 13 + word) % 32;
                for (lo, hi) in [(start, start + 8), (start + 8, (start + 20).min(256))] {
                    let partial = (lo..hi).fold(0., |v, i| b3(digits, i).mul_add(a[i], v));
                    values[lane] = s[2 * p + lo / 128].mul_add(partial, values[lane]);
                }
            }
        }
    }
    fold(values)
}

fn compute(args: &[String], input: &mut impl Read) -> Vec<f32> {
    let [kind, rows, k, m, experts, group, planes] = args else {
        panic!("expected kind rows k m experts group planes")
    };
    let [rows, k, m, experts, group, planes] =
        [rows, k, m, experts, group, planes].map(|s| s.parse::<usize>().unwrap());
    assert!((1..=4096).contains(&rows) && (1..=4096).contains(&k) && k % 32 == 0);
    assert!((1..=16).contains(&m) && (1..=4).contains(&experts) && group > 0 && group <= m);
    let x = f32s(input, m.div_ceil(group) * k);
    let ids: Vec<_> = bytes::<4>(input, m)
        .into_iter()
        .map(|v| u32::from_le_bytes(v) as usize)
        .collect();
    assert!(ids.iter().all(|&v| v < experts));
    let n = experts * rows * k;
    let mut outputs = Vec::with_capacity(m * rows);
    let mut emit = |dot: &mut dyn FnMut(usize, &[f32]) -> f32| {
        for (slot, &expert) in ids.iter().enumerate() {
            let offset = slot / group * k;
            for r in 0..rows {
                outputs.push(dot(expert * rows + r, &x[offset..offset + k]));
            }
        }
    };
    match kind.as_str() {
        "q8" => {
            let w = bytes::<1>(input, n).into_flattened();
            let s = scales(input, n / 32);
            emit(&mut |r, a| q8(&w[r * k..(r + 1) * k], &s[r * k / 32..(r + 1) * k / 32], a));
        }
        "dense" => {
            let w: Vec<_> = bytes::<2>(input, n)
                .into_iter()
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes(v)) << 16))
                .collect();
            emit(&mut |r, a| dense(&w[r * k..(r + 1) * k], a));
        }
        "d2" => {
            assert!(k % 128 == 0 && planes == 2);
            let packed = bytes::<1>(input, n / 2).into_flattened();
            let s = scales(input, n / 64);
            let mut weights = vec![0.; k];
            emit(&mut |r, a| {
                let at = (r / rows * 2 * rows + r % rows) * k;
                for (col, w) in weights.iter_mut().enumerate() {
                    let u = at + col;
                    let v = u + rows * k;
                    *w = s[u / 128].mul_add(d2(&packed, u), s[v / 128] * d2(&packed, v));
                }
                dense(&weights, a)
            });
        }
        "b3" => {
            assert!(k % 256 == 0 && (1..=3).contains(&planes));
            let groups = k / 256 * planes;
            let packed = bytes::<1>(input, groups * 52 * rows * experts).into_flattened();
            let s = scales(input, groups * 2 * rows * experts);
            emit(&mut |r, a| {
                salt(
                    &packed[r * groups * 52..(r + 1) * groups * 52],
                    &s[r * groups * 2..(r + 1) * groups * 2],
                    a,
                    planes,
                )
            });
        }
        _ => panic!("unsupported oracle mode"),
    }
    assert_eq!(outputs.len(), m * rows);
    assert!(outputs.iter().all(|x| x.is_finite()));
    let mut tail = [0u8];
    assert_eq!(input.read(&mut tail).unwrap(), 0);
    outputs
}

fn main() {
    let values = compute(
        &std::env::args().skip(1).collect::<Vec<_>>(),
        &mut std::io::stdin().lock(),
    );
    let mut writer = std::io::BufWriter::new(std::io::stdout().lock());
    for x in values {
        writer.write_all(&x.to_le_bytes()).unwrap();
    }
    writer.flush().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_scales_include_subnormal_and_signed_extremes() {
        assert_eq!(half(1), 2f32.powi(-24));
        assert_eq!(half(0x7bff), 65504.);
        assert_eq!(half(0xbc00), -1.);
        assert_eq!(half(0x3800), 0.5);
        assert_eq!(half(0x8000).to_bits(), (-0.0f32).to_bits());
    }
    #[test]
    fn b3_crosses_128_and_padding_uses_neutral_digits() {
        for planes in 1..=3 {
            let w = vec![242; 2 * planes * 52];
            let x: Vec<_> = (0..512)
                .map(|i| if i % 128 == 127 { 4. } else { 1. })
                .collect();
            let s: Vec<_> = (1..=4 * planes).map(|x| x as f32).collect();
            assert_eq!(salt(&w, &s, &x, planes), 131. * s.iter().sum::<f32>());
            assert_eq!(salt(&vec![121; w.len()], &s, &x, planes), 0.);
        }
    }
    #[test]
    fn all_codes_are_offset_little_endian() {
        for v in 0..243 {
            let mut raw = v;
            for k in 0..5 {
                assert_eq!(b3(&[v], k), f32::from(raw % 3) - 1.);
                raw /= 3;
            }
        }
        let d = [0b00100100];
        assert_eq!(
            [d2(&d, 0), d2(&d, 1), d2(&d, 2), d2(&d, 3)],
            [-1., 0., 1., -1.]
        );
    }
    #[test]
    fn q8_and_bf16_match_exact_integer_arithmetic() {
        let w: Vec<_> = (0..768).map(|i| (i * 71) as u8).collect();
        let f: Vec<_> = w.iter().map(|&x| f32::from(x as i8)).collect();
        let a: Vec<_> = (0..768).map(|i| (i % 17) as f32 - 8.).collect();
        let want = f.iter().zip(&a).map(|(&x, &y)| x * y).sum::<f32>();
        assert_eq!(dense(&f, &a), want);
        assert_eq!(q8(&w, &[0.25; 24], &a), want * 0.25);
    }
}
