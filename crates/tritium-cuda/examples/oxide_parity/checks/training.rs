//! External-scale TQ2 training. Keep the packed wire oracle in tritium-format
//! and compute derivatives directly from the unpacked, quantized matrix.
use super::*;
use Arg::{Buffer as P, Wide, Word as W};
use tritium_core::Trit;

const M: usize = 5;
const N: usize = 13;
const K: [usize; 5] = [1, 127, 128, 257, 512];
const S: [f32; N] = [0., 1., -1., 0.5, 0.25, 0.1, 1e-7, 2., 1., 1., 1., 1., 1.];

struct Fixture {
    k: usize,
    master: Vec<f32>,
    a: Vec<f32>,
    g: Vec<f32>,
    bias: Vec<f32>,
    autocast: Option<Vec<f32>>,
    trits: Vec<Trit>,
}
fn divisor(s: f32, half: bool) -> f32 {
    s.max(if half {
        f16::MIN_POSITIVE.to_f32()
    } else {
        f32::MIN_POSITIVE
    })
}

impl Fixture {
    fn new(rng: &mut Random, k: usize, half: bool) -> Self {
        let mut sample = |len: usize| -> Vec<f32> {
            // Dyadic inputs are exactly representable in both formats.
            (0..len)
                .map(|_| ((rng.next() % 257) as i32 - 128) as f32 / 64.)
                .collect()
        };
        let master = sample(N * k);
        let trits = master
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let s = S[i / k];
                if s <= 0. {
                    Trit::ZERO
                } else {
                    Trit::from_sign((v / divisor(s, half)).round_ties_even() as i8)
                }
            })
            .collect();
        Self {
            k,
            master,
            a: sample(M * k),
            g: sample(M * N),
            bias: sample(N),
            autocast: half.then(|| sample(N * k)),
            trits,
        }
    }
    fn packed(&self) -> Result<Vec<u8>> {
        let blocks = self.k.div_ceil(256);
        let scales = vec![f16::ONE; blocks];
        let mut packed = vec![0; N * blocks * 66];
        for (row, dst) in self
            .trits
            .chunks_exact(self.k)
            .zip(packed.chunks_exact_mut(blocks * 66))
        {
            tritium_format::pack_tq2_0_row(row, &scales, dst)
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        }
        Ok(packed)
    }
    fn forward(&self, bias: bool) -> Vec<f32> {
        let mut out = Vec::new();
        for a in self.a.chunks_exact(self.k) {
            for (i, row) in self.trits.chunks_exact(self.k).enumerate() {
                let z = a
                    .iter()
                    .zip(row)
                    .fold(0f32, |acc, (&x, &v)| acc + x * f32::from(v.get()));
                let y = z * S[i];
                out.push(if bias { y + self.bias[i] } else { y });
            }
        }
        out
    }
    fn grad_a(&self) -> Vec<f32> {
        let mut grad = vec![0.; M * self.k];
        for (dst, g) in grad
            .chunks_exact_mut(self.k)
            .zip(self.g.as_chunks::<N>().0.iter())
        {
            for (i, row) in self.trits.chunks_exact(self.k).enumerate() {
                let scale = g[i] * S[i];
                for (v, t) in dst.iter_mut().zip(row) {
                    if t.get() != 0 {
                        *v += scale * f32::from(t.get());
                    }
                }
            }
        }
        grad
    }
    fn grad_master(&self, master: &[f32], half: bool) -> Vec<f32> {
        (0..N * self.k)
            .map(|i| {
                let (r, c) = (i / self.k, i % self.k);
                let mut sum = 0.;
                for j in 0..M {
                    sum += self.g[j * N + r] * self.a[j * self.k + c];
                }
                let keep = S[r] > 0. && master[i].abs() < divisor(S[r], half);
                sum * f32::from(u8::from(keep))
            })
            .collect()
    }
    fn grad_bias(&self) -> Vec<f32> {
        (0..N)
            .map(|i| {
                self.g
                    .as_chunks::<N>()
                    .0
                    .iter()
                    .fold(0., |x, row| x + row[i])
            })
            .collect()
    }
}

pub(super) fn run(d: &Driver, images: &mut [Image; 2]) -> Result<()> {
    let mut rng = Random::new(700);
    let upload = |x: &[f32], half: bool| d.stream.clone_htod(&bytes(x, half));
    let scales = upload(&S, false)?;
    for k in K {
        let stride = k.div_ceil(256) * 66;
        let (m, n, cols, rb) = (M as u32, N as u32, k as u32, stride as u32);
        for half in [false, true] {
            let f = Fixture::new(&mut rng, k, half);
            let master = upload(&f.master, half)?;
            let a = upload(&f.a, half)?;
            let g = upload(&f.g, half)?;
            let bias = upload(&f.bias, half)?;
            let suffix = if half { "_f16" } else { "" };
            let packed = d.stream.alloc_zeros::<u8>(N * stride)?;
            let out = d.stream.alloc_zeros::<u8>(4 * (N * k + M * N))?;
            let mut check = |name: &str,
                             dst: &CudaSlice<u8>,
                             expected: &[u8],
                             cfg: LaunchConfig,
                             args: &[Arg<'_>]|
             -> Result<()> {
                ensure!(expected.len() <= dst.len());
                for (j, image) in images.iter_mut().enumerate() {
                    // Reset the entire output and verify unused capacity as a canary.
                    let seed = 0xaa + j as u8;
                    let mut canary = vec![seed; dst.len()];
                    let (ptr, _guard) = dst.device_ptr(&d.stream);
                    // SAFETY: the buffer is a live destination on the same stream,
                    // only device address copies exist in args. No concurrent work.
                    unsafe {
                        sys::cuMemsetD8Async(ptr, seed, dst.len(), d.stream.cu_stream())
                            .result()?;
                    }
                    dispatch(d, image, name, cfg, args)?;
                    canary[..expected.len()].copy_from_slice(expected);
                    compare_bytes(name, &canary, &download(d, dst)?)?;
                }
                println!("{name} k={k} PASS");
                Ok(())
            };
            check(
                &format!("tq2_pack_from_master_scale{suffix}"),
                &packed,
                &f.packed()?,
                config(N),
                &[P(&master), P(&scales), P(&packed), W(n), W(cols), W(rb)],
            )?;
            for with_bias in [true, false] {
                let expected = bytes(&f.forward(with_bias), half);
                let args = [
                    P(&a),
                    P(&packed),
                    P(&scales),
                    if with_bias { P(&bias) } else { Wide(0) },
                    P(&out),
                    W(m),
                    W(n),
                    W(cols),
                    W(rb),
                ];
                check(
                    &format!("tq2_projected_linear_forward{suffix}"),
                    &out,
                    &expected,
                    config(M * N),
                    &args,
                )?;
                check(
                    if half {
                        "tq2_0_add_mpgemm_tiled_f16_bias"
                    } else {
                        "tq2_0_add_mpgemm_tiled_f32_bias"
                    },
                    &out,
                    &expected,
                    grid(N.div_ceil(8), M, 256, k * 4),
                    &args,
                )?;
            }
            check(
                &format!("tq2_projected_grad_a{suffix}"),
                &out,
                &bytes(&f.grad_a(), half),
                config(M * k),
                &[
                    P(&g),
                    P(&packed),
                    P(&scales),
                    P(&out),
                    W(m),
                    W(n),
                    W(cols),
                    W(rb),
                ],
            )?;
            check(
                &format!("linear_grad_master_ste{suffix}"),
                &out,
                &bytes(&f.grad_master(&f.master, half), half),
                config(N * k),
                &[
                    P(&g),
                    P(&a),
                    P(&master),
                    P(&scales),
                    P(&out),
                    W(m),
                    W(n),
                    W(cols),
                ],
            )?;
            if let Some(fp) = &f.autocast {
                let storage = upload(fp, false)?;
                check(
                    "linear_grad_master_ste_autocast",
                    &out,
                    &bytes(&f.grad_master(fp, false), false),
                    config(N * k),
                    &[
                        P(&g),
                        P(&a),
                        P(&storage),
                        P(&scales),
                        P(&out),
                        W(m),
                        W(n),
                        W(cols),
                    ],
                )?;
            }
            check(
                &format!("bias_backward{suffix}"),
                &out,
                &bytes(&f.grad_bias(), half),
                config(N),
                &[P(&g), P(&out), W(m), W(n)],
            )?;
        }
    }
    Ok(())
}

#[test]
fn packed_rows_and_all_derivatives_are_exercised() {
    let mut rng = Random::new(700);
    for k in K {
        for half in [false, true] {
            let f = Fixture::new(&mut rng, k, half);
            let row = k.div_ceil(256) * 66;
            let packed = f.packed().unwrap();
            assert_eq!(packed.len(), row * N);
            for i in [0, 2] {
                for block in packed[i * row..(i + 1) * row].as_chunks::<66>().0 {
                    assert_eq!(&block[..64], &[0x55; 64]);
                    assert_eq!(&block[64..], &[0, 60]);
                }
            }
            assert_eq!(f.forward(false).len(), M * N);
            assert_eq!(f.grad_a().len(), M * k);
            assert_eq!(f.grad_bias().len(), N);
            let grad = f.grad_master(&f.master, half);
            assert!(grad[..k].iter().all(|v| *v == 0.));
            assert_eq!(grad.len(), N * k);
            if let Some(fp) = &f.autocast {
                assert_eq!(f.grad_master(fp, false).len(), N * k);
            }
        }
    }
}
