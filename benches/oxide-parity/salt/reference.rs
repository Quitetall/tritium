//! Independent scalar reference. The input is an unpacked array of trits.
//! This avoids sharing the device lookup tables and indexing shortcuts.
use std::io::{Read, Write};

fn score(x: &[f32], trits: &[u8], scales: &[f32], planes: usize) -> f32 {
    let mut warp = [0.0f32; 32];
    let mut lane = 0usize;
    for (t, block) in x.as_chunks::<256>().0.iter().enumerate() {
        for p in 0..planes {
            let i = t * planes + p;
            let weights = &trits[i * 256..i * 256 + 256];
            for offset in (0..256).step_by(20) {
                for (a, b) in [(offset, offset + 8), (offset + 8, (offset + 20).min(256))] {
                    let mut dot = 0f32;
                    for j in a..b {
                        dot = (weights[j] as f32 - 1.).mul_add(block[j], dot);
                    }
                    warp[lane] = scales[i * 2 + a / 128].mul_add(dot, warp[lane]);
                }
                lane = (lane + 1) % 32;
            }
        }
    }
    for width in [16, 8, 4, 2, 1] {
        for j in 0..width {
            warp[j] += warp[j + width];
        }
    }
    warp[0]
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let [n, k, m, p] = args[..] else {
        panic!("expected rows width tokens planes")
    };
    assert!(
        (1..=4096).contains(&n)
            && matches!(k, 256 | 512 | 1024 | 2048 | 4096)
            && (1..=8).contains(&m)
            && (1..=4).contains(&p)
    );
    let mut input = std::io::stdin().lock();
    let mut codes = vec![0; n * k * p];
    input.read_exact(&mut codes).unwrap();
    assert!(codes.iter().all(|&v| v <= 2));
    let mut read = |count: usize| {
        let mut bytes = vec![[0u8; 4]; count];
        input.read_exact(bytes.as_flattened_mut()).unwrap();
        let values: Vec<_> = bytes.into_iter().map(f32::from_le_bytes).collect();
        assert!(values.iter().all(|v| v.is_finite()));
        values
    };
    let scales = read(n * k * p / 128);
    let acts = read(m * k);
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    let mut out = std::io::stdout().lock();
    for activation in acts.chunks_exact(k) {
        for (w, s) in codes
            .chunks_exact(k * p)
            .zip(scales.chunks_exact(k * p / 128))
        {
            let v = score(activation, w, s, p);
            assert!(v.is_finite());
            out.write_all(&v.to_le_bytes()).unwrap();
        }
    }
}

#[test]
fn impulse_in_each_scale_group_and_lane_boundary() {
    for planes in 1..=4 {
        let mut weights = vec![1; 512 * planes];
        let scales: Vec<_> = (0..planes * 4).map(|p| (p + 1) as f32).collect();
        for col in [0, 7, 8, 127, 128, 239, 240, 255, 256, 383, 384, 511] {
            let mut x = vec![0.; 512];
            x[col] = 2.;
            for p in 0..planes {
                let tile = col / 256 * planes + p;
                let index = tile * 256 + col % 256;
                for digit in 0..3 {
                    weights[index] = digit;
                    let expected = 2. * (digit as f32 - 1.) * scales[tile * 2 + col % 256 / 128];
                    assert_eq!(score(&x, &weights, &scales, planes), expected);
                }
                weights[index] = 1;
            }
        }
    }
}
