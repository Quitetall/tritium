// Same BitNet geometry as the decode graph. A row is a prompt position.
#[kernel]
pub unsafe fn embedding_gather_batch_f32(
    table: *const f32,
    tokens: *const i32,
    n: i32,
    m: i32,
    out: *mut f32,
) {
    let i = thread::index_1d().get();
    if i < (n * m) as usize {
        unsafe {
            *out.add(i) =
                *table.add(*tokens.add(i / n as usize) as usize * n as usize + i % n as usize);
        }
    }
}

#[kernel]
pub unsafe fn rope_apply_batch_f32(
    x: *mut f32,
    cos: *const f32,
    sin: *const f32,
    positions: *const i32,
    nh: i32,
    dim: i32,
    m: i32,
) {
    let i = thread::index_1d().get();
    let half = dim as usize / 2;
    let head = i / half;
    if head >= (m * nh) as usize {
        return;
    }
    unsafe {
        let pos = *positions.add(head / nh as usize) as usize * half + i % half;
        let pair = x.add(head * dim as usize + i % half);
        let (a, b) = (*pair, *pair.add(half));
        let (c, s) = (*cos.add(pos), *sin.add(pos));
        *pair = a * c - b * s;
        *pair.add(half) = b * c + a * s;
    }
}

#[kernel]
pub unsafe fn kv_append_batch_f32(src: *const f32, dst: *mut f32, offset: i32, width: i32, m: i32) {
    let i = thread::index_1d().get();
    if i < (width * m) as usize {
        unsafe {
            *dst.add(offset as usize * width as usize + i) = *src.add(i);
        }
    }
}

#[kernel]
pub unsafe fn relu2_gate_f32(gate: *mut f32, up: *const f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let r = (*gate.add(i)).max(0.0);
            *gate.add(i) = r * r * *up.add(i);
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_batch_f32(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    _m: i32,
    out: *mut f32,
) {
    static mut S: SharedArray<f32, 256> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    let base = thread::blockIdx_x() as usize * n as usize;
    unsafe {
        normalize(
            x.add(base),
            w,
            eps,
            n as usize,
            false,
            row,
            SharedArray::as_raw_mut_ptr(&raw mut S),
        );
        let mut j = thread::threadIdx_x() as usize;
        while j < n as usize {
            *out.add(base + j) = *row.add(j);
            j += 256;
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_quant_batch_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    _m: i32,
    out: *mut i8,
    scale: *mut f32,
) {
    static mut S: SharedArray<f32, 256> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    let r = thread::blockIdx_x() as usize;
    let base = r * n as usize;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        normalize(x.add(base), w, eps, n as usize, false, row, tmp);
        quant(row, n as usize, tmp, out.add(base), scale.add(r));
    }
}

// One warp per (token, query head). Scratch is row-major, with max_ctx
// entries per head. Softmax and the weighted sum follow ascending KV order.
#[kernel]
pub unsafe fn gqa_attention_batch_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scores: *mut f32,
    max_ctx: i32,
    nh: i32,
    nkv: i32,
    dim: i32,
    scale: f32,
    offset: i32,
    m: i32,
) {
    let warp = (thread::blockIdx_x() * 8 + thread::threadIdx_x() / 32) as usize;
    if warp >= (m * nh) as usize {
        return;
    }
    let lane = thread::threadIdx_x() as usize % 32;
    let limit = offset as usize + warp / nh as usize + 1;
    let kv = warp % nh as usize / (nh / nkv) as usize;
    let width = dim as usize;
    unsafe {
        let sc = scores.add(warp * max_ctx as usize);
        let mut j = lane;
        while j < limit {
            let key = k.add((j * nkv as usize + kv) * width);
            let mut dot = 0.0f32;
            let mut i = 0;
            while i < width {
                dot += *q.add(warp * width + i) * *key.add(i);
                i += 1;
            }
            *sc.add(j) = dot * scale;
            j += 32;
        }
        cuda_device::warp::sync_mask(u32::MAX);
        if lane == 0 {
            let mut mx = f32::NEG_INFINITY;
            j = 0;
            while j < limit {
                mx = mx.max(*sc.add(j));
                j += 1;
            }
            let mut sum = 0.0f32;
            j = 0;
            while j < limit {
                let e = ((*sc.add(j) - mx) as f64).exp() as f32;
                *sc.add(j) = e;
                sum += e;
                j += 1;
            }
            let inv = 1.0 / sum;
            j = 0;
            while j < limit {
                *sc.add(j) *= inv;
                j += 1;
            }
        }
        cuda_device::warp::sync_mask(u32::MAX);
        let mut d = lane;
        while d < width {
            let mut acc = 0.0f32;
            j = 0;
            while j < limit {
                let weight = *sc.add(j);
                if weight != 0.0 {
                    acc += weight * *v.add((j * nkv as usize + kv) * width + d);
                }
                j += 1;
            }
            *out.add(warp * width + d) = acc;
            d += 32;
        }
    }
}
