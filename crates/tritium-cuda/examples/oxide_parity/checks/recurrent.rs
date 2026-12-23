//! Grouped DeltaNet. Evaluate a whole state matrix per head on the CPU,
//! accumulating each column in increasing key order.
use super::*;

#[derive(Clone, Copy, Debug)]
struct Shape {
    kd: usize,
    vd: usize,
    tokens: usize,
    write: bool,
}
const HEADS: usize = 6;
const GROUP: usize = 3;

fn shapes() -> Vec<Shape> {
    let mut all = vec![];
    for kd in [17, 128] {
        for vd in [7, 33, 128] {
            for tokens in [1, 5] {
                for write in [false, true] {
                    if (tokens == 1 && !write) || (tokens > 1 && kd != 128) {
                        continue;
                    }
                    all.push(Shape {
                        kd,
                        vd,
                        tokens,
                        write,
                    });
                }
            }
        }
    }
    all
}

fn fixture(rng: &mut Random, s: Shape) -> [Vec<f32>; 7] {
    let kw = s.kd * HEADS / GROUP;
    let vs = s.vd * HEADS + if s.tokens > 1 { 11 } else { 0 };
    let lengths = [
        HEADS * s.kd * s.vd,
        s.tokens * kw,
        s.tokens * kw,
        s.tokens * vs,
        s.tokens * HEADS,
        s.tokens * HEADS,
        s.tokens * HEADS * s.vd,
    ];
    std::array::from_fn(|i| {
        (0..lengths[i])
            .map(|_| {
                if i == 5 {
                    0.93
                } else {
                    ((rng.next() % 2001) as i32 - 1000) as f32 * 0.0001
                }
            })
            .collect()
    })
}

fn reference(s: Shape, inputs: &[Vec<f32>; 7]) -> (Vec<f32>, Vec<f32>) {
    let [initial, keys, queries, values, beta, decay, _] = inputs;
    let mut state = initial.clone();
    let mut out = vec![0.; s.tokens * HEADS * s.vd];
    let mut delta = vec![0.; s.vd];
    for t in 0..s.tokens {
        for (h, matrix) in state.chunks_exact_mut(s.kd * s.vd).enumerate() {
            let l = t * HEADS + h;
            let k = (l / GROUP) * s.kd;
            let offset = t * (values.len() / s.tokens) + h * s.vd;
            delta.fill(0.);
            for (i, row) in matrix.chunks_exact_mut(s.vd).enumerate() {
                for (d, v) in delta.iter_mut().zip(row) {
                    *v *= decay[l];
                    *d += keys[k + i] * *v;
                }
            }
            for (j, x) in delta.iter_mut().enumerate() {
                *x = beta[l] * (values[offset + j] - *x);
            }
            for (i, row) in matrix.chunks_exact_mut(s.vd).enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x += keys[k + i] * delta[j];
                    out[l * s.vd + j] += queries[k + i] * *x;
                }
            }
        }
    }
    if !s.write {
        state.clone_from(initial);
    }
    (state, out)
}

pub(super) fn run(d: &Driver, images: &mut [Image; 2]) -> Result<()> {
    use Arg::{Buffer as Ptr, Word};
    let mut rng = Random::new(918);
    for shape in shapes() {
        let Shape {
            kd,
            vd,
            tokens,
            write,
        } = shape;
        let scan = tokens > 1;
        let data = fixture(&mut rng, shape);
        let (state, out) = reference(shape, &data);
        let name = if scan {
            "qwen35_deltanet_recurrent_rows128"
        } else {
            "qwen35_deltanet_recurrent_step"
        };
        for image in &mut *images {
            let buffers = data
                .iter()
                .map(|v| d.stream.clone_htod(&bytes(v, false)))
                .collect::<Result<Vec<_>, _>>()?;
            let mut args: Vec<_> = buffers.iter().map(Ptr).collect();
            if !scan {
                args.push(Word(kd as u32));
            }
            args.extend([Word(vd as u32), Word(GROUP as u32)]);
            if scan {
                args.extend(
                    [tokens, 2 * kd, HEADS * vd + 11, HEADS, usize::from(write)]
                        .map(|x| Word(x as u32)),
                );
            }
            dispatch(
                d,
                image,
                name,
                grid(HEADS, vd.div_ceil(32), 32, if scan { 0 } else { kd * 8 }),
                &args,
            )?;
            let actual = floats(&download(d, &buffers[6])?);
            ensure!(actual != data[6], "unchanged output");
            compare(name, &out, &actual, 0.)?;
            compare(name, &state, &floats(&download(d, &buffers[0])?), 0.)?;
        }
        println!(
            "kd={kd} vd={vd} tokens={tokens} write={} PASS",
            u8::from(write)
        );
    }
    Ok(())
}

#[test]
fn padded_speculation_returns_the_same_output_without_committing_state() {
    assert_eq!(shapes().len(), 12);
    let mut rng = Random::new(918);
    for s in shapes() {
        let mut data = fixture(&mut rng, s);
        let (state, out) = reference(s, &data);
        assert!(out.iter().all(|x| x.is_finite()));
        assert_ne!(out, data[6]);
        if s.tokens == 5 {
            let stride = HEADS * s.vd + 11;
            for row in data[3].chunks_exact_mut(stride) {
                row[stride - 11..].fill(f32::NAN);
            }
            let (committed, expected) = reference(Shape { write: true, ..s }, &data);
            assert_eq!(expected, out);
            assert_ne!(committed, data[0]);
            assert_eq!(&state, if s.write { &committed } else { &data[0] });
        }
    }
}
