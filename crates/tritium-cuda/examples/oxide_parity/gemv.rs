use super::*;

const SHAPES: [(usize, usize); 15] = [
    (1, 4),
    (7, 124),
    (8, 128),
    (9, 252),
    (17, 256),
    (31, 260),
    (33, 508),
    (37, 772),
    (3840, 2560),
    (13824, 2560),
    (2560, 2560),
    (4096, 4096),
    (11008, 4096),
    (4096, 11008),
    (32768, 16384),
];

fn codes() -> [u8; 81] {
    std::array::from_fn(|mut trits| {
        let mut byte = 0;
        for shift in [0, 2, 4, 6] {
            byte |= ((trits % 3) as u8) << shift;
            trits /= 3;
        }
        byte
    })
}

fn dot(row: &[u8], a: &[i8]) -> i32 {
    a.iter()
        .enumerate()
        .map(|(i, &v)| {
            let byte = row[i / 256 * 66 + (i / 128 % 2) * 32 + i % 32];
            let trit = ((byte >> (i / 32 % 4 * 2)) & 3) as i32 - 1;
            trit * i32::from(v)
        })
        .sum()
}

pub(super) fn run(
    d: &Driver,
    reference: &str,
    candidate: &str,
    pairs: usize,
    warps: u32,
    read: &str,
) -> Result<()> {
    ensure!((1..=8).contains(&warps), "expected one through eight warps");
    let f = [
        d.function(reference, "tq2_0_add_mpgemm_tiled_i8_scaled")?,
        d.function(candidate, "gemv")?,
    ];
    let stream_read = d.function(read, "read_stream")?;
    let s = &d.stream;
    let mut rng = Random::new(4090);
    let table = codes();
    println!("n,k,bytes,batch,pair,first,reference_us,oxide_us,read_gbs");
    for (n, k) in SHAPES {
        let rb = k.div_ceil(256) * 66;
        let bytes = n * rb;
        let timed = pairs > 0 && n >= 2560;
        let batch = if timed {
            (1usize << 28).div_ceil(bytes)
        } else {
            1
        };
        let total = bytes * batch;
        let a: Vec<_> = (0..k)
            .map(|_| ((rng.next() % 255) as i32 - 127) as i8)
            .collect();
        let scales: Vec<_> = (0..n)
            .map(|_| (1 + rng.next() % 127) as f32 * 0.0031)
            .collect();
        let act = 0.017f32;
        let mut weights = vec![0u8; total];
        for block in weights.as_chunks_mut::<66>().0 {
            for v in &mut block[..64] {
                *v = table[(rng.next() % 81) as usize];
            }
            block[65] = 60;
        }
        let expected: Vec<_> = weights
            .chunks_exact(rb)
            .zip(&scales)
            .map(|(row, &scale)| dot(row, &a) as f32 * scale * act)
            .collect();
        let da = s.clone_htod(&a)?;
        let dw = s.clone_htod(&weights)?;
        let ds = s.clone_htod(&scales)?;
        let dc = s.clone_htod(&[act])?;
        let guards = vec![f32::from_bits(0xdeadbeef); n + 2];
        let mut out = s.clone_htod(&guards)?;
        s.synchronize()?;
        let (m, rows, cols, stride) = (1i32, n as i32, k as i32, rb as i32);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(warps), 1, 1),
            block_dim: (warps * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let launch =
            |which: usize, index: usize, buf: &mut cudarc::driver::CudaSlice<f32>| -> Result<()> {
                let w = dw.slice(index * bytes..(index + 1) * bytes);
                let mut y = buf.slice_mut(1..=n);
                // SAFETY: one whole warp per padded TQ2 row. Each input has
                // k aligned activations and each output has its own row scale.
                unsafe {
                    s.launch_builder(&f[which])
                        .arg(&da)
                        .arg(&w)
                        .arg(&ds)
                        .arg(&dc)
                        .arg(&mut y)
                        .arg(&m)
                        .arg(&rows)
                        .arg(&cols)
                        .arg(&stride)
                        .launch(cfg)?;
                }
                Ok(())
            };
        for which in 0..2 {
            s.memcpy_htod(&guards, &mut out)?;
            launch(which, 0, &mut out)?;
            let got = s.clone_dtoh(&out)?;
            s.synchronize()?;
            ensure!(
                got[0].to_bits() == 0xdeadbeef && got[n + 1].to_bits() == 0xdeadbeef,
                "overrun"
            );
            for (i, &want) in expected.iter().enumerate() {
                ensure!(
                    got[i + 1].to_bits() == want.to_bits(),
                    "kernel={which} n={n} k={k} row={i} expected={:08x} got={:08x}",
                    want.to_bits(),
                    got[i + 1].to_bits()
                );
            }
        }
        eprintln!("{n}x{k} bitwise PASS");
        if n < 2560 {
            continue;
        }
        let blocks = total / 4096;
        let mut checksum = s.alloc_zeros::<u32>(blocks * 8)?;
        let mut sweep = |which: usize| -> Result<()> {
            if which == 2 {
                // SAFETY: 256 threads read 16B each, one u32 result per warp.
                unsafe {
                    s.launch_builder(&stream_read)
                        .arg(&dw)
                        .arg(&mut checksum)
                        .launch(config(blocks * 256))?;
                }
            } else {
                for index in 0..batch {
                    launch(which, index, &mut out)?;
                }
            }
            Ok(())
        };
        // The zero-pair sanitizer pass still runs the observable read.
        if !timed {
            sweep(2)?;
        }
        for p in 0..if timed { pairs + 3 } else { 0 } {
            let order = |j: usize| ((if p % 2 == 1 { j } else { 2 - j }) + p.div_ceil(2)) % 3;
            let mut times = [0.; 3];
            for j in 0..3 {
                let which = order(j);
                times[which] = d.time(|| sweep(which))?;
            }
            if p >= 3 {
                println!(
                    "{n},{k},{bytes},{batch},{},{},{:.9},{:.9},{:.9}",
                    p - 3,
                    order(0),
                    times[0] / batch as f64,
                    times[1] / batch as f64,
                    (blocks * 4096) as f64 / (times[2] * 1000.)
                );
            }
        }
        let sums = s.clone_dtoh(&checksum)?;
        s.synchronize()?;
        for (i, bytes) in weights
            .as_chunks::<512>()
            .0
            .iter()
            .take(blocks * 8)
            .enumerate()
        {
            let host = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |v, w| v ^ u32::from_le_bytes(*w));
            ensure!(sums[i] == host, "bad read bandwidth checksum warp {i}");
        }
    }
    Ok(())
}

#[test]
fn packed_stripes_partial_blocks_and_padding() {
    for (index, byte) in codes().into_iter().enumerate() {
        let row = vec![byte; 66];
        for count in [4, 124, 128, 252, 256] {
            let mut expected = 0;
            for col in 0..count {
                expected += (index as i32 / 3i32.pow((col / 32 % 4) as u32)) % 3 - 1;
            }
            assert_eq!(dot(&row, &vec![1; count]), expected);
        }
    }
}
