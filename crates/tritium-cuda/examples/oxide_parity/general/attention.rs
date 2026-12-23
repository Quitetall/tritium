//! A token-list oracle for contiguous, tree, paged, chunked and split
//! attention. CPU execution never sees a CUDA launch configuration.
use super::*;
use cache::physical;

fn exp(v: f32) -> f32 {
    f64::from(v).exp() as f32
}

fn cache_value(input: &Inputs, key: &str, index: usize) -> f32 {
    let v = input.get_data(key)[index];
    if input[key].kind == "i8" {
        let scales = if key == "k" { "k_scales" } else { "v_scales" };
        v * input.get_data(scales)[index / 64]
    } else {
        v
    }
}

struct Head<'a> {
    inputs: &'a Inputs,
    dim: usize,
    qhead: usize,
    kvhead: usize,
    kv_heads: usize,
}

impl Head<'_> {
    fn at(&self, slot: usize, d: usize) -> usize {
        (slot * self.kv_heads + self.kvhead) * self.dim + d
    }
    fn dot(&self, slot: usize, fused: bool, strided: bool) -> f32 {
        let query = &self.inputs.get_data("q")[self.qhead * self.dim..(self.qhead + 1) * self.dim];
        let mut partial = [0f32; 32];
        for (i, &x) in query.iter().enumerate() {
            let p = &mut partial[if strided { i % 32 } else { 0 }];
            let y = cache_value(self.inputs, "k", self.at(slot, i));
            *p = if fused { x.mul_add(y, *p) } else { *p + x * y };
        }
        let value = if strided {
            tree(&mut partial)
        } else {
            partial[0]
        };
        value * self.inputs.get_data("scale")[0]
    }
    fn weighted(&self, slots: &[usize], weights: &[f32]) -> Vec<f32> {
        let mut out = vec![0.; self.dim];
        for (&slot, &w) in slots.iter().zip(weights) {
            if w != 0. {
                for (i, y) in out.iter_mut().enumerate() {
                    *y += w * cache_value(self.inputs, "v", self.at(slot, i));
                }
            }
        }
        out
    }
    fn online(&self, slots: &[usize]) -> Vec<f32> {
        let mut result = vec![0.; self.dim + 2];
        let (mut max, mut sum) = (f32::NEG_INFINITY, 0.);
        for &slot in slots {
            let score = self.dot(slot, false, true);
            let next = max.max(score);
            let (old, new) = (exp(max - next), exp(score - next));
            for (j, x) in result[..self.dim].iter_mut().enumerate() {
                *x = *x * old + new * cache_value(self.inputs, "v", self.at(slot, j));
            }
            sum = sum * old + new;
            max = next;
        }
        result[self.dim] = max;
        result[self.dim + 1] = sum;
        result
    }
    // Group the canonical sequence into ordered intervals of 32 scores.
    // The control and candidate images must still agree bit for bit.
    fn fused(&self, slots: &[usize]) -> Vec<f32> {
        let mut result = vec![0.; self.dim + 2];
        let (mut max, mut sum) = (f32::NEG_INFINITY, 0.);
        for chunk in slots.chunks(32) {
            let mut scores = [0.; 32];
            for (&slot, score) in chunk.iter().zip(&mut scores) {
                *score = self.dot(slot, true, false);
            }
            let next = scores[..chunk.len()].iter().copied().fold(max, f32::max);
            if next > max {
                let correction = exp(max - next);
                sum *= correction;
                for x in &mut result[..self.dim] {
                    *x *= correction;
                }
                max = next;
            }
            for (&slot, score) in chunk.iter().zip(&mut scores) {
                *score = exp(*score - max);
                for (j, x) in result[..self.dim].iter_mut().enumerate() {
                    *x = score.mul_add(cache_value(self.inputs, "v", self.at(slot, j)), *x);
                }
            }
            sum += tree(&mut scores);
        }
        result[self.dim] = max;
        result[self.dim + 1] = sum;
        result
    }
}

fn combine(parts: &[f32], dim: usize, fused: bool) -> Vec<f32> {
    let mut out = vec![0.; dim];
    let rows = parts.chunks_exact(dim + 2);
    let max = rows
        .clone()
        .map(|x| x[dim])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut den = 0.;
    for row in rows {
        if row[dim] == f32::NEG_INFINITY {
            continue;
        }
        let a = exp(row[dim] - max);
        let add = |v: f32, s: f32| if fused { a.mul_add(v, s) } else { s + a * v };
        den = add(row[dim + 1], den);
        for (x, &value) in out.iter_mut().zip(row) {
            *x = add(value, *x);
        }
    }
    let inverse = if den == 0. { 0. } else { 1. / den };
    for x in &mut out {
        *x = if den == 0. { 0. } else { *x * inverse };
    }
    out
}

fn tree_slots(input: &Inputs, row: usize) -> Option<(usize, Vec<usize>)> {
    let (prefix, base) = if input.contains_key("row_ctrl") {
        let ctrl = &input.get_data("row_ctrl")[row * 3..];
        if ctrl[1] < 0. {
            return None;
        }
        (ctrl[0] as usize, ctrl[2] as usize)
    } else if input.contains_key("tree_ctrl") {
        let ctrl = input.get_data("tree_ctrl");
        if row >= ctrl[1] as usize {
            return None;
        }
        (ctrl[0] as usize, ctrl[2] as usize)
    } else {
        (input.scalar("prefix_len"), 0)
    };
    let start = row * input.scalar("max_anc");
    let depth = input.get_data("n_anc")[row] as usize;
    let path = input.get_data("anc")[start..start + depth]
        .iter()
        .map(|&v| v as usize);
    Some((
        prefix,
        (0..prefix)
            .chain(path)
            .map(|pos| physical(input, base, pos))
            .collect(),
    ))
}

fn split(head: &Head<'_>, row: usize, out: &mut Inputs) {
    let input = head.inputs;
    let count = (input.get_data("positions")[row] as i32 + 1) as usize;
    let pitch = input.scalar(if input.contains_key("table") {
        "tstride"
    } else {
        "max_ctx"
    });
    let slots = (0..count)
        .map(|pos| physical(input, row * pitch, pos))
        .collect::<Vec<_>>();
    let parts = input.scalar("n_split");
    let width = input.scalar("chunk");
    for slice in 0..parts {
        let segment = &slots[(slice * width).min(count)..((slice + 1) * width).min(count)];
        let offset = (head.qhead * parts + slice) * (head.dim + 2);
        out.put("partials", offset, &head.online(segment));
    }
}

fn node_parts(head: &Head<'_>, slots: &[usize], prefix: usize, out: &mut Inputs) {
    let slices = head.inputs.scalar("n_slice");
    for part in 0..slices {
        let mut sub = slots[(part * 512).min(prefix)..((part + 1) * 512).min(prefix)].to_vec();
        if part == 0 {
            sub.extend_from_slice(&slots[prefix..]);
        }
        let offset = (head.qhead * slices + part) * (head.dim + 2);
        out.put("partials", offset, &head.fused(&sub));
    }
}

pub(super) fn reference(name: &str, input: &Inputs, out: &mut Inputs) -> Result<()> {
    let dim = input.scalar("head_dim");
    let heads = input.scalar("n_head");
    let rows = if input.contains_key("m") {
        input.scalar("m")
    } else if input.contains_key("n") {
        input.scalar("n")
    } else {
        1
    };
    if name == "gqa_attention_combine_f32" {
        let pitch = (dim + 2) * input.scalar("n_split");
        for (i, group) in input
            .get_data("partials")
            .chunks_exact(pitch)
            .take(heads * rows)
            .enumerate()
        {
            out.put("out", i * dim, &combine(group, dim, false));
        }
        return Ok(());
    }
    let kv_heads = input.scalar("n_head_kv");
    let stride = ["score_stride", "ctx_max", "max_ctx", "ctx"]
        .iter()
        .find(|k| input.contains_key(**k))
        .map_or(0, |k| input.scalar(k));
    for rh in 0..heads * rows {
        let row = rh / heads;
        let head = Head {
            inputs: input,
            qhead: rh,
            kvhead: rh % heads / (heads / kv_heads),
            dim,
            kv_heads,
        };
        if name.contains("split_partial") {
            split(&head, row, out);
            continue;
        }
        let (prefix, slots) = if name.contains("tree_") {
            match tree_slots(input, row) {
                Some(pair) => pair,
                None => {
                    // Node-batched splits publish the empty identity. The
                    // other tree operations must leave inactive rows intact.
                    if name.contains("fused_nb") {
                        node_parts(&head, &[], 0, out);
                    }
                    continue;
                }
            }
        } else {
            let count = if name.contains("batch") {
                input.scalar("causal_offset") + row + 1
            } else if name == "gqa_attention_decode_f32" {
                input.scalar("ctx").min(input.scalar("limit") + 1)
            } else {
                input.get_data("ctrl")[2] as usize + 1
            };
            (count, (0..count).collect())
        };
        if name.contains("fused_nb") {
            node_parts(&head, &slots, prefix, out);
        } else if name.contains("fused") {
            let mut parts = Vec::new();
            for lane in 0..8 {
                let subset = slots
                    .chunks(32)
                    .skip(lane)
                    .step_by(8)
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                parts.extend(head.fused(&subset));
            }
            out.put("out", rh * dim, &combine(&parts, dim, true));
        } else if name.contains("reduce") {
            let mut score =
                input.get_data("scores")[rh * stride..rh * stride + slots.len()].to_vec();
            softmax(&mut score);
            out.put("out", rh * dim, &head.weighted(&slots, &score));
        } else {
            let mut scores = slots
                .iter()
                .map(|&pos| head.dot(pos, false, false))
                .collect::<Vec<_>>();
            if !name.contains("scores") {
                softmax(&mut scores);
                out.put("out", rh * dim, &head.weighted(&slots, &scores));
            }
            if name == "gqa_attention_decode_f32" {
                scores.resize(stride, 0.);
            }
            if out.contains_key("scores") && name != "gqa_attention_decode_warp_g" {
                out.put("scores", rh * stride, &scores);
            }
        }
    }
    Ok(())
}

#[test]
fn inactive_split_and_reweighted_identity() {
    assert_eq!(
        combine(&[0., 0., f32::NEG_INFINITY, 0.], 2, false),
        [0., 0.]
    );
    assert_eq!(
        combine(&[3., 5., 1., 2., 0., 0., f32::NEG_INFINITY, 0.], 2, false),
        [1.5, 2.5]
    );
    assert_eq!(
        combine(&[3., 5., 2., 2., 1., 3., 2., 2.], 2, true),
        [1., 2.]
    );
}
