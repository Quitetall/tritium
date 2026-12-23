//! Rotary embedding and independent logical-to-physical KV reconstruction.
use super::*;

pub(super) fn physical(input: &Inputs, base: usize, pos: usize) -> usize {
    if input.contains_key("table") {
        input.get_data("table")[base + pos / 256] as usize * 256 + pos % 256
    } else {
        base + pos
    }
}

fn rotate(src: &[f32], row: usize, dim: usize, input: &Inputs) -> Vec<f32> {
    let suffix = if input.contains_key("cos_t") {
        "t"
    } else {
        "table"
    };
    let (cos, sin) = (
        input.get_data(&format!("cos_{suffix}")),
        input.get_data(&format!("sin_{suffix}")),
    );
    let mut y = src.to_vec();
    for head in y.chunks_exact_mut(dim) {
        let (a, b) = head.split_at_mut(dim / 2);
        for (j, (x, z)) in a.iter_mut().zip(b).enumerate() {
            let i = row * (dim / 2) + j;
            (*x, *z) = (*x * cos[i] - *z * sin[i], *z * cos[i] + *x * sin[i]);
        }
    }
    y
}

fn packed(values: &[f32], ternary: bool) -> (Vec<f32>, Vec<f32>) {
    let mut codes = vec![];
    let mut scales = vec![];
    for group in values.as_chunks::<64>().0 {
        let high = if ternary {
            group.iter().map(|x| x.abs()).sum::<f32>() * 1.5 / 64.
        } else {
            group.iter().fold(0f32, |p, x| p.max(x.abs()))
        };
        let scale = high / 127.;
        scales.push(scale);
        for &x in group {
            codes.push(if high == 0. {
                0.
            } else if ternary {
                if x.abs() > 0.5 * high {
                    x.signum() * 127.
                } else {
                    0.
                }
            } else {
                (x / scale).round().clamp(-127., 127.)
            });
        }
    }
    (codes, scales)
}

fn store(name: &str, out: &mut Inputs, key: &str, scale: &str, at: usize, values: &[f32]) {
    if name.ends_with("t2") || name.ends_with("q8") {
        let (data, scales) = packed(values, name.ends_with("t2"));
        out.put(key, at, &data);
        out.put(scale, at / 64, &scales);
    } else {
        out.put(key, at, values);
    }
}

pub(super) fn reference(name: &str, input: &Inputs, out: &mut Inputs) -> Result<()> {
    if name.starts_with("rope_") {
        let d = input.scalar("head_dim");
        let n = d * input.scalar("n_head");
        let fused = name.starts_with("rope_kv_fused");
        let key = if fused { "q" } else { "x" };
        let positions = if input.contains_key("positions") {
            input.get_data("positions").to_vec()
        } else if input.contains_key("ctrl") {
            vec![input.get_data("ctrl")[1]]
        } else {
            vec![0.]
        };
        for (row, &pos) in positions.iter().enumerate() {
            let src = &input.get_data(key)[row * n..(row + 1) * n];
            out.put(key, row * n, &rotate(src, pos as usize, d, input));
        }
        if fused {
            let ctrl = input.get_data("ctrl");
            let width = input.scalar("kv_width");
            let offset = ctrl[2] as usize * width;
            let keys = rotate(&input.get_data("k")[..width], ctrl[1] as usize, d, input);
            store(name, out, "kv_k_base", "k_scales", offset, &keys);
            store(
                name,
                out,
                "kv_v_base",
                "v_scales",
                offset,
                &input.get_data("v")[..width],
            );
        }
    } else {
        ensure!(name.starts_with("kv_append_"), "unknown cache operation");
        let width = input.scalar("kv_width");
        let n = if input.contains_key("m") {
            input.scalar("m")
        } else if input.contains_key("n") {
            input.scalar("n")
        } else {
            1
        };
        for row in 0..n {
            let (base, pos) = if input.contains_key("row_ctrl") {
                let c = &input.get_data("row_ctrl")[row * 3..];
                if c[1] < 0. {
                    continue;
                }
                (c[2] as usize, (c[0] + c[1]) as usize)
            } else if input.contains_key("tree_ctrl") {
                let c = input.get_data("tree_ctrl");
                (c[2] as usize, c[0] as usize + row)
            } else if input.contains_key("positions") {
                let pos = input.get_data("positions")[row];
                if pos < 0. {
                    continue;
                }
                (
                    row * input.scalar(if name.contains("paged") {
                        "tstride"
                    } else {
                        "max_ctx"
                    }),
                    pos as usize,
                )
            } else if input.contains_key("cache_len") {
                (0, input.scalar("cache_len") + row)
            } else {
                (0, input.get_data("ctrl")[2] as usize)
            };
            let at = physical(input, base, pos);
            store(
                name,
                out,
                "kv_base",
                "scales",
                at * width,
                &input.get_data("src")[row * width..(row + 1) * width],
            );
        }
    }
    Ok(())
}

#[test]
fn rotated_pairs_and_quantization_boundaries() {
    let mut input = Inputs::new();
    for (key, data) in [
        ("cos_t", vec![0., 1.]),
        ("sin_t", vec![1., 0.]),
        ("table", vec![1., 0., 2.]),
    ] {
        input.insert(
            key.into(),
            Array {
                kind: "f32".into(),
                data,
            },
        );
    }
    assert_eq!(rotate(&[1., 2., 3., 4.], 0, 4, &input), [-3., 2., 1., 4.]);
    assert_eq!(physical(&input, 0, 255), 511);
    assert_eq!(physical(&input, 0, 256), 0);
    let mut data = [0.; 128];
    data[65] = 1.;
    data[66] = -0.75;
    let (q, s) = packed(&data, true);
    assert_eq!(&q[64..67], &[0., 127., -127.]);
    assert_eq!(s[0], 0.);
    assert_eq!(s[1], (1.75 * 1.5) / (127. * 64.));
}
