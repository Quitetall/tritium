#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline(always)]
fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}
#[inline(always)]
fn post(x: f32, row: usize, split: usize, scale: f32) -> f32 {
    if row < split {
        silu(x * scale)
    } else {
        2.0 * sigmoid(x * scale)
    }
}
#[device]
unsafe fn dot(w: *const u16, x: *const f32, k: usize) -> f32 {
    let mut i = thread::threadIdx_x() as usize % 32 * 8;
    let mut sum = 0.0;
    unsafe {
        while i < k {
            for j in 0..8 {
                sum = bf(*w.add(i + j)).mul_add(*x.add(i + j), sum);
            }
            i += 256;
        }
    }
    warp::<false>(sum)
}
#[device]
unsafe fn quant_dot(w: *const u8, s: *const u16, x: *const f32, k: usize) -> f32 {
    let mut i = thread::threadIdx_x() as usize % 32 * 16;
    let mut sum = 0.0;
    unsafe {
        while i < k {
            let mut part = 0.0;
            for j in 0..16 {
                part = (*w.add(i + j) as i8 as f32).mul_add(*x.add(i + j), part);
            }
            let f: f32;
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") f,in("h") *s.add(i/32),options(register_only));
            sum = f.mul_add(part, sum);
            i += 512;
        }
    }
    warp::<false>(sum)
}
#[device]
fn tid() -> usize {
    thread::blockIdx_x() as usize * thread::blockDim_x() as usize + thread::threadIdx_x() as usize
}
#[device]
fn row_tile() -> usize {
    (thread::blockIdx_y() as usize * thread::blockDim_x() as usize + thread::threadIdx_x() as usize)
        / 32
        * 4
}
#[device]
fn col_tile() -> usize {
    thread::blockIdx_x() as usize * 8
}
#[device]
fn lane() -> usize {
    thread::threadIdx_x() as usize % 32
}
#[device]
fn y() -> usize {
    thread::blockIdx_y() as usize
}
#[device]
fn bx() -> usize {
    thread::blockIdx_x() as usize
}
#[device]
fn tx() -> usize {
    thread::threadIdx_x() as usize
}
#[device]
fn threads() -> usize {
    thread::blockDim_x() as usize
}
#[kernel]
pub unsafe fn q4r_init_streams(embedding: *const f32, state: *mut f32, hidden: i32, streams: i32) {
    let hidden = hidden as usize;
    let streams = streams as usize;
    let m = 1;
    let input = embedding;
    let in_stride = hidden;
    let i = tid();
    let width = hidden * streams;
    if i < m * width {
        unsafe {
            *state.add(i) = *input.add(i / width * in_stride + i % hidden);
        }
    }
}
#[kernel]
pub unsafe fn q4r_inject(
    state: *mut f32,
    sublayer_out: *const f32,
    weights: *const f32,
    hidden: i32,
    streams: i32,
) {
    let hidden = hidden as usize;
    let streams = streams as usize;
    let m = 1;
    let w_stride = streams;
    let i = tid();
    let width = hidden * streams;
    if i < m * width {
        unsafe {
            *state.add(i) = (*sublayer_out.add(i / width * hidden + i % hidden)).mul_add(
                *weights.add(i / width * w_stride + i / hidden % streams),
                *state.add(i),
            );
        }
    }
}
#[kernel]
pub unsafe fn q4r_gemv_bf16_warp(
    weight: *const u16,
    input: *const f32,
    output: *mut f32,
    rows: i32,
    k: i32,
    mode: i32,
    split: i32,
    inv_c: f32,
    out_split: i32,
    out_second: i32,
) {
    let rows = rows as usize;
    let k = k as usize;
    let mode = mode as usize;
    let split = split as usize;
    let out_split = out_split as usize;
    let out_second = out_second as usize;
    let first = tid() / 32;
    let start = 0;
    let end = 1;
    let stop = (first + 1).min(rows);
    let in_stride = k;
    unsafe {
        for row in first..stop {
            for r in start..end {
                let x = dot(weight.add(row * k), input.add(r * in_stride), k);
                if lane() == 0 {
                    let i = if row < out_split {
                        r * out_split + row
                    } else {
                        out_second + r * (rows - out_split) + row - out_split
                    };
                    *output.add(i) = if mode == 1 {
                        post(x, row, split, inv_c)
                    } else {
                        x
                    };
                }
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_gemv_q8_warp(
    codes: *const u8,
    scales: *const u16,
    input: *const f32,
    output: *mut f32,
    rows: i32,
    k: i32,
) {
    let rows = rows as usize;
    let k = k as usize;
    let first = tid() / 32;
    let start = 0;
    let end = 1;
    let stop = (first + 1).min(rows);
    let in_stride = k;
    let out_stride = rows;
    unsafe {
        for row in first..stop {
            for r in start..end {
                let x = quant_dot(
                    codes.add(row * k),
                    scales.add(row * (k / 32)),
                    input.add(r * in_stride),
                    k,
                );
                if lane() == 0 {
                    *output.add(r * out_stride + row) = x;
                }
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_moe_combine(
    expert_out: *const f32,
    weights: *const f32,
    gate_logits: *const f32,
    output: *mut f32,
    hidden: i32,
    top_k: i32,
    experts: i32,
) {
    let hidden = hidden as usize;
    let top_k = top_k as usize;
    let experts = experts as usize;
    unsafe {
        let r = 0;
        let gate = *gate_logits.add(experts);
        let i = tid();
        if i >= hidden {
            return;
        }
        let p = expert_out.add(r * (top_k + 1) * hidden + i);
        let mut sum = 0.0;
        for j in 0..top_k {
            sum = (*weights.add(r * top_k + j)).mul_add(*p.add(j * hidden), sum);
        }
        *output.add(r * hidden + i) = sigmoid(gate).mul_add(*p.add(top_k * hidden), sum);
    }
}
#[kernel]
pub unsafe fn q4r_ple_conv(
    state: *mut f32,
    gated: *const f32,
    normed: *const f32,
    conv_state: *mut f32,
    conv_weight: *const f32,
    width: i32,
    taps: i32,
    dilation: i32,
) {
    let width = width as usize;
    let taps = taps as usize;
    let dilation = dilation as usize;
    let m = 1;
    let c = tid();
    if c >= width {
        return;
    }
    let history = (taps - 1) * dilation;
    unsafe {
        for r in 0..m {
            let i = r * width + c;
            let mut sum = 0.0;
            for j in 0..taps {
                let x = if j + 1 == taps {
                    *normed.add(i)
                } else {
                    *conv_state.add(j * dilation * width + c)
                };
                sum = (*conv_weight.add(c * taps + j)).mul_add(x, sum);
            }
            *state.add(i) += *gated.add(i) + silu(sum);
            for j in 1..history {
                *conv_state.add((j - 1) * width + c) = *conv_state.add(j * width + c);
            }
            if history > 0 {
                *conv_state.add((history - 1) * width + c) = *normed.add(i);
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_ple_gate(
    kv: *const f32,
    state: *const f32,
    norm_key: *const f32,
    norm_query: *const f32,
    norm_conv: *const f32,
    gated: *mut f32,
    normed: *mut f32,
    hidden: i32,
    streams: i32,
    eps: f32,
) {
    let hidden = hidden as usize;
    let streams = streams as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let base = bx() * hidden;
    let row = y() * hidden * streams;
    let src = row + y() * hidden;
    unsafe {
        let (mut ks, mut qs, mut cross, mut vs) = (0.0, 0.0, 0.0, 0.0);
        let mut i = tx();
        while i < hidden {
            let k = *kv.add(src + base + i);
            let x = *state.add(row + base + i);
            let v = *kv.add(src + hidden * streams + i);
            ks = k.mul_add(k, ks);
            qs = x.mul_add(x, qs);
            vs = v.mul_add(v, vs);
            cross = (k * x * (1.0 + *norm_key.add(base + i)))
                .mul_add(1.0 + *norm_query.add(base + i), cross);
            i += threads();
        }
        let n = hidden as f32;
        let ki = inv(reduce::<false>(ks, tmp) / n + eps);
        let qi = inv(reduce::<false>(qs, tmp) / n + eps);
        let score = reduce::<false>(cross, tmp) * ki * qi * inv(n);
        let mag = score.abs().max(1e-6).sqrt();
        let gate = sigmoid(if score > 0.0 {
            mag
        } else if score < 0.0 {
            -mag
        } else {
            0.0
        });
        let f = inv(gate * gate * reduce::<false>(vs, tmp) / n + eps);
        i = tx();
        while i < hidden {
            let v = gate * *kv.add(src + hidden * streams + i);
            *gated.add(row + base + i) = v;
            *normed.add(row + base + i) = v * f * (1.0 + *norm_conv.add(base + i));
            i += threads();
        }
    }
}
#[kernel]
pub unsafe fn q4r_init_streams_rows(
    input: *const f32,
    state: *mut f32,
    hidden: i32,
    streams: i32,
    in_stride: i32,
    m: i32,
) {
    let hidden = hidden as usize;
    let streams = streams as usize;
    let in_stride = in_stride as usize;
    let m = m as usize;
    let i = tid();
    let width = hidden * streams;
    if i < m * width {
        unsafe {
            *state.add(i) = *input.add(i / width * in_stride + i % hidden);
        }
    }
}
#[kernel]
pub unsafe fn q4r_inject_rows(
    state: *mut f32,
    sublayer_out: *const f32,
    weights: *const f32,
    hidden: i32,
    streams: i32,
    w_stride: i32,
    m: i32,
) {
    let hidden = hidden as usize;
    let streams = streams as usize;
    let w_stride = w_stride as usize;
    let m = m as usize;
    let i = tid();
    let width = hidden * streams;
    if i < m * width {
        unsafe {
            *state.add(i) = (*sublayer_out.add(i / width * hidden + i % hidden)).mul_add(
                *weights.add(i / width * w_stride + i / hidden % streams),
                *state.add(i),
            );
        }
    }
}
#[kernel]
pub unsafe fn q4r_gemv_bf16_warp_rows(
    weight: *const u16,
    input: *const f32,
    in_stride: i32,
    output: *mut f32,
    rows: i32,
    k: i32,
    mode: i32,
    split: i32,
    inv_c: f32,
    m: i32,
    out_split: i32,
    out_second: i32,
) {
    let in_stride = in_stride as usize;
    let rows = rows as usize;
    let k = k as usize;
    let mode = mode as usize;
    let split = split as usize;
    let m = m as usize;
    let out_split = out_split as usize;
    let out_second = out_second as usize;
    let first = row_tile();
    let start = col_tile();
    let end = (start + 8).min(m);
    let stop = (first + 4).min(rows);
    unsafe {
        for row in first..stop {
            for r in start..end {
                let x = dot(weight.add(row * k), input.add(r * in_stride), k);
                if lane() == 0 {
                    let i = if row < out_split {
                        r * out_split + row
                    } else {
                        out_second + r * (rows - out_split) + row - out_split
                    };
                    *output.add(i) = if mode == 1 {
                        post(x, row, split, inv_c)
                    } else {
                        x
                    };
                }
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_gemv_q8_warp_rows(
    codes: *const u8,
    scales: *const u16,
    input: *const f32,
    in_stride: i32,
    output: *mut f32,
    out_stride: i32,
    rows: i32,
    k: i32,
    m: i32,
) {
    let in_stride = in_stride as usize;
    let out_stride = out_stride as usize;
    let rows = rows as usize;
    let k = k as usize;
    let m = m as usize;
    let first = row_tile();
    let start = col_tile();
    let end = (start + 8).min(m);
    let stop = (first + 4).min(rows);
    unsafe {
        for row in first..stop {
            for r in start..end {
                let x = quant_dot(
                    codes.add(row * k),
                    scales.add(row * (k / 32)),
                    input.add(r * in_stride),
                    k,
                );
                if lane() == 0 {
                    *output.add(r * out_stride + row) = x;
                }
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_moe_combine_rows(
    expert_out: *const f32,
    weights: *const f32,
    shared_gate: *const f32,
    output: *mut f32,
    hidden: i32,
    top_k: i32,
) {
    let hidden = hidden as usize;
    let top_k = top_k as usize;
    unsafe {
        let r = y();
        let gate = *shared_gate.add(r);
        let i = tid();
        if i >= hidden {
            return;
        }
        let p = expert_out.add(r * (top_k + 1) * hidden + i);
        let mut sum = 0.0;
        for j in 0..top_k {
            sum = (*weights.add(r * top_k + j)).mul_add(*p.add(j * hidden), sum);
        }
        *output.add(r * hidden + i) = sigmoid(gate).mul_add(*p.add(top_k * hidden), sum);
    }
}
#[kernel]
pub unsafe fn q4r_ple_conv_rows(
    state: *mut f32,
    gated: *const f32,
    normed: *const f32,
    conv_state: *mut f32,
    conv_weight: *const f32,
    width: i32,
    taps: i32,
    dilation: i32,
    m: i32,
) {
    let width = width as usize;
    let taps = taps as usize;
    let dilation = dilation as usize;
    let m = m as usize;
    let c = tid();
    if c >= width {
        return;
    }
    let history = (taps - 1) * dilation;
    unsafe {
        for r in 0..m {
            let i = r * width + c;
            let mut sum = 0.0;
            for j in 0..taps {
                let x = if j + 1 == taps {
                    *normed.add(i)
                } else {
                    *conv_state.add(j * dilation * width + c)
                };
                sum = (*conv_weight.add(c * taps + j)).mul_add(x, sum);
            }
            *state.add(i) += *gated.add(i) + silu(sum);
            for j in 1..history {
                *conv_state.add((j - 1) * width + c) = *conv_state.add(j * width + c);
            }
            if history > 0 {
                *conv_state.add((history - 1) * width + c) = *normed.add(i);
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_ple_gate_rows(
    kv: *const f32,
    state: *const f32,
    norm_key: *const f32,
    norm_query: *const f32,
    norm_conv: *const f32,
    gated: *mut f32,
    normed: *mut f32,
    hidden: i32,
    streams: i32,
    eps: f32,
) {
    let hidden = hidden as usize;
    let streams = streams as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let base = bx() * hidden;
    let row = y() * hidden * streams;
    let src = row + y() * hidden;
    unsafe {
        let (mut ks, mut qs, mut cross, mut vs) = (0.0, 0.0, 0.0, 0.0);
        let mut i = tx();
        while i < hidden {
            let k = *kv.add(src + base + i);
            let x = *state.add(row + base + i);
            let v = *kv.add(src + hidden * streams + i);
            ks = k.mul_add(k, ks);
            qs = x.mul_add(x, qs);
            vs = v.mul_add(v, vs);
            cross = (k * x * (1.0 + *norm_key.add(base + i)))
                .mul_add(1.0 + *norm_query.add(base + i), cross);
            i += threads();
        }
        let n = hidden as f32;
        let ki = inv(reduce::<false>(ks, tmp) / n + eps);
        let qi = inv(reduce::<false>(qs, tmp) / n + eps);
        let score = reduce::<false>(cross, tmp) * ki * qi * inv(n);
        let mag = score.abs().max(1e-6).sqrt();
        let gate = sigmoid(if score > 0.0 {
            mag
        } else if score < 0.0 {
            -mag
        } else {
            0.0
        });
        let f = inv(gate * gate * reduce::<false>(vs, tmp) / n + eps);
        i = tx();
        while i < hidden {
            let v = gate * *kv.add(src + hidden * streams + i);
            *gated.add(row + base + i) = v;
            *normed.add(row + base + i) = v * f * (1.0 + *norm_conv.add(base + i));
            i += threads();
        }
    }
}

#[device]
unsafe fn hc_prepare(
    x: *const f32,
    branch: *const f32,
    inject: f32,
    add: bool,
    nw: *const f32,
    xn: *mut f32,
    dst: *mut f32,
    normed: *mut f32,
    n: usize,
    eps: f32,
    tmp: *mut f32,
) -> f32 {
    let base = tx() * 8;
    let mut vals = [0.0; 8];
    let mut sum = 0.0;
    unsafe {
        if base < n {
            for j in 0..8 {
                let i = base + j;
                let mut v = *x.add(i);
                if add {
                    v = (*branch.add(i)).mul_add(inject, v);
                }
                vals[j] = v;
                sum = v.mul_add(v, sum);
                *xn.add(i) = v * (1.0 + *nw.add(i));
            }
        }
        let f = inv(reduce::<false>(sum, tmp) / n as f32 + eps);
        if !dst.is_null() && base < n {
            for j in 0..8 {
                let i = base + j;
                *dst.add(i) = vals[j];
                *normed.add(i) = vals[j] * f * (1.0 + *nw.add(i));
            }
        }
        f
    }
}
#[inline(always)]
unsafe fn combine(p: *const f32, streams: usize, i: usize, split: usize, f: f32) -> f32 {
    let mut v = 0.0;
    unsafe {
        for j in 0..streams {
            v += *p.add(i * streams + j);
        }
    }
    post(v, i, split, f)
}
#[device]
unsafe fn up(
    w: *const u16,
    low: *const f32,
    norm: *const f32,
    h: usize,
    streams: usize,
    rank: usize,
    c: usize,
) -> f32 {
    let mut sum = 0.0;
    unsafe {
        for j in 0..streams {
            let i = j * h + c;
            sum = sigmoid(dot(w.add(i * rank), low, rank)).mul_add(*norm.add(i), sum);
        }
    }
    sum / streams as f32
}
#[kernel]
pub unsafe fn q4r_hc_down(
    state_in: *const f32,
    state_out: *mut f32,
    branch: *const f32,
    inject_weights: *const f32,
    mode: i32,
    norm_weight: *const f32,
    weight: *const u16,
    partial: *mut f32,
    normed: *mut f32,
    rows: i32,
    hidden: i32,
    streams: i32,
    eps: f32,
) {
    let mode = mode as usize;
    let rows = rows as usize;
    let hidden = hidden as usize;
    let streams = streams as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let xn = DynamicSharedArray::<f32>::get();
        let offset = y() * hidden;
        let r = tid() / 32;
        let f = hc_prepare(
            state_in.add(if mode == 2 { 0 } else { offset }),
            branch,
            if mode == 1 {
                *inject_weights.add(y())
            } else {
                0.0
            },
            mode == 1,
            norm_weight.add(offset),
            xn,
            if bx() == 0 {
                state_out.add(offset)
            } else {
                core::ptr::null_mut()
            },
            if bx() == 0 {
                normed.add(offset)
            } else {
                core::ptr::null_mut()
            },
            hidden,
            eps,
            tmp,
        );
        thread::sync_threads();
        if r < rows {
            let v = dot(weight.add(r * streams * hidden + offset), xn, hidden);
            if lane() == 0 {
                *partial.add(r * streams + y()) = v * f;
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_up(
    weight_up: *const u16,
    partial: *const f32,
    low_out: *mut f32,
    normed: *const f32,
    mixed: *mut f32,
    rows: i32,
    hidden: i32,
    streams: i32,
    lowrank: i32,
    inv_c: f32,
) {
    let rows = rows as usize;
    let hidden = hidden as usize;
    let streams = streams as usize;
    let lowrank = lowrank as usize;
    unsafe {
        let low = DynamicSharedArray::<f32>::get();
        let mut i = tx();
        while i < rows {
            let v = combine(partial, streams, i, lowrank, inv_c);
            *low.add(i) = v;
            if bx() == 0 {
                *low_out.add(i) = v;
            }
            i += threads();
        }
        thread::sync_threads();
        let c = tid() / 32;
        if c < hidden {
            let v = up(weight_up, low, normed, hidden, streams, lowrank, c);
            if lane() == 0 {
                *mixed.add(c) = v;
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_prep_rows(
    state: *mut f32,
    branch: *const f32,
    inject_weights: *const f32,
    w_stride: i32,
    add: i32,
    norm_weight: *const f32,
    normed: *mut f32,
    xn_out: *mut f32,
    inverse_out: *mut f32,
    hidden: i32,
    streams: i32,
    eps: f32,
) {
    let w_stride = w_stride as usize;
    let add = add as usize;
    let hidden = hidden as usize;
    let streams = streams as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let row = y() * streams + bx();
        let i = row * hidden;
        let f = hc_prepare(
            state.add(i),
            if add != 0 {
                branch.add(y() * hidden)
            } else {
                branch
            },
            if add != 0 {
                *inject_weights.add(y() * w_stride + bx())
            } else {
                0.0
            },
            add != 0,
            norm_weight.add(bx() * hidden),
            xn_out.add(i),
            state.add(i),
            normed.add(i),
            hidden,
            eps,
            tmp,
        );
        if tx() == 0 {
            *inverse_out.add(row) = f;
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_dots_rows(
    weight: *const u16,
    xn: *const f32,
    inverse: *const f32,
    partial: *mut f32,
    rows: i32,
    hidden: i32,
    streams: i32,
    m: i32,
) {
    let rows = rows as usize;
    let hidden = hidden as usize;
    let streams = streams as usize;
    let m = m as usize;
    unsafe {
        let j = thread::blockIdx_z() as usize;
        for r in row_tile()..(row_tile() + 4).min(rows) {
            for a in col_tile()..(col_tile() + 8).min(m) {
                let v = dot(
                    weight.add((r * streams + j) * hidden),
                    xn.add((a * streams + j) * hidden),
                    hidden,
                );
                if lane() == 0 {
                    *partial.add((a * rows + r) * streams + j) = v * *inverse.add(a * streams + j);
                }
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_combine_rows(
    partial: *const f32,
    low: *mut f32,
    low_stride: i32,
    rows: i32,
    streams: i32,
    split: i32,
    inv_c: f32,
    m: i32,
) {
    let low_stride = low_stride as usize;
    let rows = rows as usize;
    let streams = streams as usize;
    let split = split as usize;
    let m = m as usize;
    let i = tid();
    if i < m * rows {
        unsafe {
            *low.add(i / rows * low_stride + i % rows) = combine(
                partial.add(i / rows * rows * streams),
                streams,
                i % rows,
                split,
                inv_c,
            );
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_up_combine_rows(
    weight_up: *const u16,
    low: *const f32,
    low_stride: i32,
    normed: *const f32,
    mixed: *mut f32,
    hidden: i32,
    streams: i32,
    lowrank: i32,
    m: i32,
) {
    let low_stride = low_stride as usize;
    let hidden = hidden as usize;
    let streams = streams as usize;
    let lowrank = lowrank as usize;
    let m = m as usize;
    let c = tid() / 32;
    if c >= hidden {
        return;
    }
    unsafe {
        for a in y() * 8..(y() * 8 + 8).min(m) {
            let v = up(
                weight_up,
                low.add(a * low_stride),
                normed.add(a * hidden * streams),
                hidden,
                streams,
                lowrank,
                c,
            );
            if lane() == 0 {
                *mixed.add(a * hidden + c) = v;
            }
        }
    }
}

#[inline(always)]
unsafe fn ring(
    state: *mut f32,
    w: *const f32,
    x: *const f32,
    ch: usize,
    k: usize,
    pos: usize,
    write: bool,
) -> f32 {
    unsafe {
        let mut sum = 0.0;
        for j in 0..k - 1 {
            sum += *state.add(ch * k + (pos + 1 + j) % k) * *w.add(ch * k + j);
        }
        let raw = *x.add(ch);
        sum += raw * *w.add(ch * k + k - 1);
        if write {
            *state.add(ch * k + pos % k) = raw;
        }
        silu(sum)
    }
}
#[inline(always)]
fn gates(b: f32, a: f32, log: f32, bias: f32) -> (f32, f32) {
    let x = a + bias;
    let soft = if x > 20.0 { x } else { x.exp().ln_1p() };
    (sigmoid(b), (-log.exp() * soft).exp())
}
#[kernel]
pub unsafe fn q4r_deltanet_core(
    qkv: *const f32,
    z: *const f32,
    mixed: *const f32,
    ba_weight: *const u16,
    conv_state: *mut f32,
    conv_weight: *const f32,
    state: *mut f32,
    a_log: *const f32,
    dt_bias: *const f32,
    norm_weight: *const f32,
    gated: *mut f32,
    ctrl: *const i32,
    key_heads: i32,
    value_heads: i32,
    hidden: i32,
    taps: i32,
    query_scale: f32,
    eps: f32,
) {
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let hidden = hidden as usize;
    let taps = taps as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    static mut P: SharedArray<f32, 258> = SharedArray::UNINIT;
    unsafe {
        let p = SharedArray::as_raw_mut_ptr(&raw mut P);
        let head = bx();
        let i = tx();
        let group = value_heads / key_heads;
        let pos = *ctrl as usize;
        if i < 64 {
            let j = i / 32;
            let v = dot(
                ba_weight.add((j * value_heads + head) * hidden),
                mixed,
                hidden,
            );
            if lane() == 0 {
                *p.add(256 + j) = v;
            }
        }
        let ch = head / group * 128 + i;
        let kw = key_heads * 128;
        let q = ring(
            conv_state,
            conv_weight,
            qkv,
            ch,
            taps,
            pos,
            head % group == 0,
        );
        let k = ring(
            conv_state,
            conv_weight,
            qkv,
            kw + ch,
            taps,
            pos,
            head % group == 0,
        );
        let at = head * 128 + i;
        let v = ring(conv_state, conv_weight, qkv, 2 * kw + at, taps, pos, true);
        let qi = inv(reduce::<false>(q * q, tmp) + 1e-6) * query_scale;
        let ki = inv(reduce::<false>(k * k, tmp) + 1e-6);
        *p.add(i) = k * ki;
        *p.add(128 + i) = q * qi;
        thread::sync_threads();
        let (beta, decay) = gates(
            *p.add(256),
            *p.add(257),
            *a_log.add(head),
            *dt_bias.add(head),
        );
        let col = state.add(head * 128 * 128 + i);
        let mut memory = 0.0;
        for j in 0..128 {
            let ptr = col.add(j * 128);
            *ptr *= decay;
            memory += *p.add(j) * *ptr;
        }
        let delta = beta * (v - memory);
        let mut core = 0.0;
        for j in 0..128 {
            let ptr = col.add(j * 128);
            *ptr += *p.add(j) * delta;
            core += *p.add(128 + j) * *ptr;
        }
        let f = inv(reduce::<false>(core * core, tmp) / 128.0 + eps);
        *gated.add(at) = core * f * *norm_weight.add(i) * sigmoid(*z.add(at));
    }
}
#[kernel]
pub unsafe fn q4r_deltanet_conv_rows(
    raw: *const f32,
    conv_state: *mut f32,
    conv_weight: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    width: i32,
    taps: i32,
    m: i32,
) {
    let width = width as usize;
    let taps = taps as usize;
    let m = m as usize;
    let i = tid();
    if i >= width {
        return;
    }
    unsafe {
        for t in 0..m {
            *out.add(t * width + i) = ring(
                conv_state,
                conv_weight,
                raw.add(t * width),
                i,
                taps,
                *ctrl.add(4 * t) as usize,
                true,
            );
        }
    }
}
#[kernel]
pub unsafe fn q4r_deltanet_prep_rows(
    convolved: *const f32,
    ba: *const f32,
    a_offset: i32,
    a_log: *const f32,
    dt_bias: *const f32,
    kk: *mut f32,
    qq: *mut f32,
    beta: *mut f32,
    decay: *mut f32,
    key_heads: i32,
    value_heads: i32,
    conv_width: i32,
    query_scale: f32,
) {
    let a_offset = a_offset as usize;
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let conv_width = conv_width as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        if bx() == key_heads {
            let mut j = tx();
            while j < value_heads {
                let i = y() * value_heads + j;
                let (b, d) = gates(
                    *ba.add(i),
                    *ba.add(a_offset + i),
                    *a_log.add(j),
                    *dt_bias.add(j),
                );
                *beta.add(i) = b;
                *decay.add(i) = d;
                j += threads();
            }
            return;
        }
        let i = bx() * 128 + tx();
        let w = key_heads * 128;
        let q = *convolved.add(y() * conv_width + i);
        let k = *convolved.add(y() * conv_width + w + i);
        let qi = inv(reduce::<false>(q * q, tmp) + 1e-6) * query_scale;
        let ki = inv(reduce::<false>(k * k, tmp) + 1e-6);
        *qq.add(y() * w + i) = q * qi;
        *kk.add(y() * w + i) = k * ki;
    }
}
#[kernel]
pub unsafe fn q4r_gated_rmsnorm_sigmoid_rows(
    core: *const f32,
    z: *const f32,
    weight: *const f32,
    out: *mut f32,
    value_head_dim: i32,
    eps: f32,
) {
    let value_head_dim = value_head_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let i = (y() * thread::gridDim_x() as usize + bx()) * value_head_dim + tx();
        let x = if tx() < value_head_dim {
            *core.add(i)
        } else {
            0.0
        };
        let f = inv(reduce::<false>(x * x, tmp) / value_head_dim as f32 + eps);
        if tx() < value_head_dim {
            *out.add(i) = x * f * *weight.add(tx()) * sigmoid(*z.add(i));
        }
    }
}
#[kernel]
pub unsafe fn q4r_group_experts(
    ids: *const u32,
    m: u32,
    top_k: u32,
    experts: u32,
    stacked_shared: u32,
    group: u32,
    slot_ids: *mut u32,
    items: *mut u32,
    item_count: *mut u32,
) {
    let m = m as usize;
    let top_k = top_k as usize;
    let experts = experts as usize;
    let stacked_shared = stacked_shared as usize;
    let group = group as usize;
    static mut OFF: SharedArray<u32, 2050> = SharedArray::UNINIT;
    unsafe {
        let a = SharedArray::as_raw_mut_ptr(&raw mut OFF);
        let b = a.add(1025);
        let e = tx();
        let mut count = 0usize;
        if e < experts {
            for j in 0..m * top_k {
                count += usize::from(*ids.add(j) as usize == e);
            }
        } else if e == experts && stacked_shared != 0 {
            count = m;
        }
        if e <= experts {
            *a.add(e + 1) = count as u32;
            *b.add(e + 1) = count.div_ceil(group) as u32;
        }
        thread::sync_threads();
        if e == 0 {
            *a = 0;
            *b = 0;
            for j in 1..experts + 2 {
                *a.add(j) += *a.add(j - 1);
                *b.add(j) += *b.add(j - 1);
            }
            *item_count = *b.add(experts + 1);
        }
        thread::sync_threads();
        if e > experts {
            return;
        }
        let start = *a.add(e) as usize;
        let mut dst = start;
        if e < experts {
            for j in 0..m * top_k {
                if *ids.add(j) as usize == e {
                    *slot_ids.add(dst) = (j + j / top_k) as u32;
                    dst += 1;
                }
            }
        } else {
            for j in 0..count {
                *slot_ids.add(start + j) = (j * (top_k + 1) + top_k) as u32;
            }
        }
        for j in 0..count.div_ceil(group) {
            let ptr = items.add((*b.add(e) as usize + j) * 3);
            *ptr = e as u32;
            *ptr.add(1) = (start + j * group) as u32;
            *ptr.add(2) = group.min(count - j * group) as u32;
        }
    }
}
#[kernel]
pub unsafe fn q4r_lowrank_down_rows(
    v: *const u16,
    x: *const f32,
    x_token: i32,
    x_slot: i32,
    ids: *const u32,
    ids_token: i32,
    t: *mut f32,
    rank: i32,
    cols: i32,
    slots: i32,
    m: i32,
) {
    let x_token = x_token as usize;
    let x_slot = x_slot as usize;
    let ids_token = ids_token as usize;
    let rank = rank as usize;
    let cols = cols as usize;
    let slots = slots as usize;
    let m = m as usize;
    let row = tid() / 32;
    let slot = y();
    let token = thread::blockIdx_z() as usize;
    if row >= rank || slot >= slots || token >= m {
        return;
    }
    unsafe {
        let expert = if ids.is_null() {
            0
        } else {
            *ids.add(token * ids_token + slot) as usize
        };
        let mut j = lane();
        let mut acc = 0.0;
        while j < cols {
            acc = bf(*v.add((expert * rank + row) * cols + j))
                .mul_add(*x.add(token * x_token + slot * x_slot + j), acc);
            j += 32;
        }
        let sum = warp::<false>(acc);
        if lane() == 0 {
            *t.add((token * slots + slot) * rank + row) = sum;
        }
    }
}
#[kernel]
pub unsafe fn q4r_lowrank_up_rows(
    u: *const u16,
    t: *const f32,
    ids: *const u32,
    ids_token: i32,
    y: *mut f32,
    y_token: i32,
    y_slot: i32,
    rank: i32,
    rows: i32,
    slots: i32,
    m: i32,
) {
    let ids_token = ids_token as usize;
    let y_token = y_token as usize;
    let y_slot = y_slot as usize;
    let rank = rank as usize;
    let rows = rows as usize;
    let slots = slots as usize;
    let m = m as usize;
    let row = tid();
    let slot = thread::blockIdx_y() as usize;
    let token = thread::blockIdx_z() as usize;
    if row >= rows || slot >= slots || token >= m {
        return;
    }
    unsafe {
        let expert = if ids.is_null() {
            0
        } else {
            *ids.add(token * ids_token + slot) as usize
        };
        let mut sum = 0.0;
        for j in 0..rank {
            sum = bf(*u.add((expert * rows + row) * rank + j))
                .mul_add(*t.add((token * slots + slot) * rank + j), sum);
        }
        *y.add(token * y_token + slot * y_slot + row) += sum;
    }
}
#[kernel]
pub unsafe fn q4r_qsa_query_rows(
    qk: *const f32,
    q_norm: *const f32,
    inv_freq: *const f32,
    query: *mut f32,
    ctrl: *const i32,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: f32,
) {
    let heads = heads as usize;
    let head_dim = head_dim as usize;
    let rotary_dim = rotary_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let i = tx();
        let d = head_dim;
        let w = (heads + 1) * d;
        let lanes = DynamicSharedArray::<f32>::get();

        let x = if i < d {
            *qk.add(y() * w + bx() * d + i)
        } else {
            0.0
        };
        let norm = q_norm;
        let dst = query.add((y() * heads + bx()) * d);
        let angle = *ctrl.add(4 * y()) as usize;

        let f = inv(reduce::<false>(x * x, tmp) / d as f32 + eps);
        if i < d {
            *lanes.add(i) = x * f * (1.0 + *norm.add(i));
        }
        thread::sync_threads();
        if i < d {
            let mut v = *lanes.add(i);
            if i < rotary_dim {
                let half = rotary_dim / 2;
                let j = i % half;
                let theta = angle as f32 * *inv_freq.add(j);
                let a = *lanes.add(j);
                let b = *lanes.add(j + half);
                v = if i < half {
                    a.mul_add(theta.cos(), -b * theta.sin())
                } else {
                    b.mul_add(theta.cos(), a * theta.sin())
                };
            }
            *dst.add(i) = v;
        }
    }
}
#[kernel]
pub unsafe fn q4r_qsa_compress_rows(
    qk: *const f32,
    k_norm: *const f32,
    inv_freq: *const f32,
    tail: *const f32,
    blocks: *mut f32,
    ctrl: *const i32,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    ratio: i32,
    eps: f32,
) {
    let heads = heads as usize;
    let head_dim = head_dim as usize;
    let rotary_dim = rotary_dim as usize;
    let ratio = ratio as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let i = tx();
        let d = head_dim;
        let w = (heads + 1) * d;
        let lanes = DynamicSharedArray::<f32>::get();

        let pos = *ctrl.add(4 * bx()) as usize;
        if (pos + 1) % ratio != 0 {
            return;
        }
        let start = pos + 1 - ratio;
        let first = *ctrl as usize;
        let mut x = 0.0;
        if i < d {
            for j in 0..ratio {
                let token = start + j;
                x += if token >= first {
                    *qk.add((token - first) * w + heads * d + i)
                } else {
                    *tail.add(j * d + i)
                };
            }
        }
        let x = x / ratio as f32;
        let norm = k_norm;
        let dst = blocks.add(pos / ratio * d);
        let angle = start;

        let f = inv(reduce::<false>(x * x, tmp) / d as f32 + eps);
        if i < d {
            *lanes.add(i) = x * f * (1.0 + *norm.add(i));
        }
        thread::sync_threads();
        if i < d {
            let mut v = *lanes.add(i);
            if i < rotary_dim {
                let half = rotary_dim / 2;
                let j = i % half;
                let theta = angle as f32 * *inv_freq.add(j);
                let a = *lanes.add(j);
                let b = *lanes.add(j + half);
                v = if i < half {
                    a.mul_add(theta.cos(), -b * theta.sin())
                } else {
                    b.mul_add(theta.cos(), a * theta.sin())
                };
            }
            *dst.add(i) = v;
        }
    }
}

#[kernel]
pub unsafe fn q4r_qsa_tail_rows(
    qk: *const f32,
    tail: *mut f32,
    ctrl: *const i32,
    m: i32,
    heads: i32,
    head_dim: i32,
    ratio: i32,
) {
    let m = m as usize;
    let heads = heads as usize;
    let head_dim = head_dim as usize;
    let ratio = ratio as usize;
    unsafe {
        let pos = *ctrl.add(4 * bx()) as usize;
        let open = (*ctrl.add(4 * (m - 1)) as usize + 1) / ratio * ratio;
        if pos >= open && tx() < head_dim {
            *tail.add(pos % ratio * head_dim + tx()) =
                *qk.add((bx() * (heads + 1) + heads) * head_dim + tx());
        }
    }
}
#[kernel]
pub unsafe fn q4r_qsa_scores_rows(
    query: *const f32,
    blocks: *const f32,
    scores: *mut f32,
    ctrl: *const i32,
    heads: i32,
    head_dim: i32,
    ratio: i32,
    block_budget: i32,
    score_stride: i32,
    divisor: f32,
) {
    let heads = heads as usize;
    let head_dim = head_dim as usize;
    let ratio = ratio as usize;
    let block_budget = block_budget as usize;
    let score_stride = score_stride as usize;
    unsafe {
        let complete = (*ctrl.add(4 * y()) as usize + 1) / ratio;
        if complete <= block_budget {
            return;
        }
        let mut block = tid() / 32;
        while block < complete {
            let mut total = 0.0;
            for h in 0..heads {
                let mut j = lane();
                let mut acc = 0.0;
                while j < head_dim {
                    acc = (*query.add((y() * heads + h) * head_dim + j))
                        .mul_add(*blocks.add(block * head_dim + j), acc);
                    j += 32;
                }
                let v = warp::<false>(acc);
                if !(v <= 0.0) {
                    total += v;
                }
            }
            if lane() == 0 {
                *scores.add(y() * score_stride + block) = total / divisor;
            }
            block += thread::gridDim_x() as usize * threads() / 32;
        }
    }
}
#[inline(always)]
fn key(v: f32) -> u32 {
    if v.is_nan() {
        u32::MAX
    } else if v > 0.0 {
        v.to_bits()
    } else {
        0
    }
}
#[device]
unsafe fn block_rank(take: bool, counts: *mut u32) -> (u32, u32) {
    let votes = cuda_device::warp::ballot_sync(u32::MAX, take);
    let mut rank = (votes & ((1u32 << lane()) - 1)).count_ones();
    let mut count = 0;
    unsafe {
        if lane() == 0 {
            *counts.add(tx() / 32) = votes.count_ones();
        }
        thread::sync_threads();
        for w in 0..threads() / 32 {
            let v = *counts.add(w);
            if w < tx() / 32 {
                rank += v;
            }
            count += v;
        }
    }
    (rank, count)
}
#[kernel]
pub unsafe fn q4r_qsa_topk_rows(
    scores: *const f32,
    selected: *mut i32,
    ctrl: *const i32,
    ratio: i32,
    block_budget: i32,
    score_stride: i32,
    select_stride: i32,
) {
    let ratio = ratio as usize;
    let block_budget = block_budget as usize;
    let score_stride = score_stride as usize;
    let select_stride = select_stride as usize;
    // Find the cutoff by radix selection, then emit blocks in token order.
    // Equal keys use the earlier block first. Always include the open tail.
    static mut HIST: SharedArray<u32, 258> = SharedArray::UNINIT;
    static mut RANK: SharedArray<u32, 64> = SharedArray::UNINIT;
    unsafe {
        let len = *ctrl.add(4 * bx()) as usize + 1;
        let n = len / ratio;
        if n <= block_budget {
            return;
        }
        let src = scores.add(bx() * score_stride);
        let dst = selected.add(bx() * select_stride);
        let hist = SharedArray::as_raw_mut_ptr(&raw mut HIST);
        let rank = SharedArray::as_raw_mut_ptr(&raw mut RANK);
        let mut prefix = 0u32;
        let mut mask = 0u32;
        let mut need = block_budget as u32;
        for level in 0..4 {
            let shift = 24 - 8 * level;
            if tx() < 256 {
                *hist.add(tx()) = 0;
            }
            thread::sync_threads();
            let mut j = tx();
            while j < n {
                let v = key(*src.add(j));
                if v & mask == prefix {
                    let bin = hist.add(((v >> shift) & 255) as usize);
                    ptx_asm!("red.add.u32 [%0], 1;",in("l") bin);
                }
                j += threads();
            }
            thread::sync_threads();
            if tx() == 0 {
                for j in 0..256 {
                    let k = 255 - j;
                    let num = *hist.add(k);
                    if num >= need {
                        *hist.add(256) = prefix | ((k as u32) << shift);
                        *hist.add(257) = need;
                        break;
                    }
                    need -= num;
                }
            }
            thread::sync_threads();
            prefix = *hist.add(256);
            need = *hist.add(257);
            mask |= 255 << shift;
        }
        // Scan in ascending block order, ranking ties before allocating
        // output slots. Separate per-warp scratch keeps both scans disjoint.
        let mut base = 0;
        let mut ties = 0;
        let mut taken = 0;
        while base < n {
            let j = base + tx();
            // Keep warp collectives converged even on the partial tile.
            // A conditional load lets LLVM duplicate a full-mask ballot
            // into divergent branches. The row has at least one block.
            let v = key(*src.add(j.min(n - 1)));
            let tie = (j < n) & (v == prefix);
            let (before, count) = block_rank(tie, rank);
            let take = (j < n) & ((v > prefix) | (tie & (ties + before < need)));
            ties += count;
            let (offset, num) = block_rank(take, rank.add(32));
            if take {
                for i in 0..ratio {
                    *dst.add((taken + offset) as usize * ratio + i) = (j * ratio + i) as i32;
                }
            }
            taken += num;
            base += threads();
        }
        let mut tail = tx();
        while tail < len % ratio {
            *dst.add(taken as usize * ratio + tail) = (n * ratio + tail) as i32;
            tail += threads();
        }
    }
}
#[kernel]
pub unsafe fn q4r_qsa_attention_rows(
    query: *const f32,
    key_cache: *const f32,
    value_cache: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    selected: *const i32,
    n_head: i32,
    n_kv: i32,
    head_dim: i32,
    scale: f32,
    ratio: i32,
    block_budget: i32,
    select_stride: i32,
) {
    let n_head = n_head as usize;
    let n_kv = n_kv as usize;
    let head_dim = head_dim as usize;
    let ratio = ratio as usize;
    let block_budget = block_budget as usize;
    let select_stride = select_stride as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let len = *ctrl.add(4 * y()) as usize + 1;
        let dense = len / ratio <= block_budget;
        let count = if dense {
            len
        } else {
            block_budget * ratio + len % ratio
        };
        let base = (y() * n_head + bx()) * head_dim;
        let kv = bx() / (n_head / n_kv);
        let scores = DynamicSharedArray::<f32>::get();
        let mut j = tx() / 32;
        while j < count {
            let pos = if dense {
                j
            } else {
                *selected.add(y() * select_stride + j) as usize
            };
            let mut i = lane();
            let mut dot = 0.0;
            while i < head_dim {
                dot = (*query.add(base + i))
                    .mul_add(*key_cache.add((pos * n_kv + kv) * head_dim + i), dot);
                i += 32;
            }
            let v = warp::<false>(dot);
            if lane() == 0 {
                *scores.add(j) = v * scale;
            }
            j += threads() / 32;
        }
        thread::sync_threads();
        let mut peak = f32::NEG_INFINITY;
        j = tx();
        while j < count {
            peak = peak.max(*scores.add(j));
            j += threads();
        }
        let mx = reduce::<true>(peak, tmp);
        let mut sum = 0.0;
        j = tx();
        while j < count {
            let v = (*scores.add(j) - mx).exp();
            *scores.add(j) = v;
            sum += v;
            j += threads();
        }
        let f = 1.0 / reduce::<false>(sum, tmp);
        thread::sync_threads();
        let mut i = tx();
        while i < head_dim {
            let mut v = 0.0;
            for j in 0..count {
                let pos = if dense {
                    j
                } else {
                    *selected.add(y() * select_stride + j) as usize
                };
                v = (*scores.add(j)).mul_add(*value_cache.add((pos * n_kv + kv) * head_dim + i), v);
            }
            *out.add(base + i) = v * f;
            i += threads();
        }
    }
}
