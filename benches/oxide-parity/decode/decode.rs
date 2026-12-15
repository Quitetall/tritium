// BitNet 2B4T, one-token decode. All buffer sizes, alignments, grid shapes
// and control indices are validated by the host. M=1, KV=f32 and head=f16.
use cuda_device::{DynamicSharedArray, SharedArray, device};

#[kernel]
pub unsafe fn embedding_gather_f32_g(table: *const f32, ctrl: *const i32, n: i32, out: *mut f32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *out.add(i) = *table.add(*ctrl as usize * n as usize + i);
        }
    }
}

#[kernel]
pub unsafe fn rope_kv_fused_g(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    keys: *mut f32,
    values: *mut f32,
    cos: *const f32,
    sin: *const f32,
    ctrl: *const i32,
    nh: i32,
    nkv: i32,
    dim: i32,
    width: i32,
) {
    let i = thread::index_1d().get();
    let half = dim as usize / 2;
    let nq = nh as usize * half;
    let end = nq + nkv as usize * half;
    unsafe {
        let row = *ctrl.add(2) as usize * width as usize;
        if i < end {
            let j = if i < nq { i } else { i - nq };
            let at = j / half * 2 * half + j % half;
            let pos = *ctrl.add(1) as usize * half + j % half;
            let c = *cos.add(pos);
            let s = *sin.add(pos);
            let src = if i < nq { q as *const f32 } else { k };
            let dst = if i < nq { q } else { keys.add(row) };
            let a = *src.add(at);
            let b = *src.add(at + half);
            *dst.add(at) = a * c - b * s;
            *dst.add(at + half) = b * c + a * s;
        } else if i < end + width as usize {
            *values.add(row + i - end) = *v.add(i - end);
        }
    }
}

// Preserve the sequential dot product used by the exact CUDA tier.
#[kernel]
pub unsafe fn gqa_attention_scores_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    _nh: i32,
    nkv: i32,
    dim: i32,
    scale: f32,
) {
    let h = thread::blockIdx_x() as usize;
    // One thread per key. One warp covers 32 keys. The host
    // checks the 4:1 head ratio and width before graph capture.
    let kv = h / 4;
    let j = thread::blockIdx_y() as usize * 32 + thread::threadIdx_x() as usize;
    unsafe {
        if j > *ctrl.add(2) as usize {
            return;
        }
        let mut dot = 0.0f32;
        if dim == 128 {
            let key = k.add((j * nkv as usize + kv) * 128);
            let query = q.add(h * 128);

            let mut i = 0usize;
            #[unroll]
            while i < 32 {
                let (a, b, c, d): (f32, f32, f32, f32);
                let ptr = key.add(i * 4);
                ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
              out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") ptr);
                dot += *query.add(i * 4) * a;
                dot += *query.add(i * 4 + 1) * b;
                dot += *query.add(i * 4 + 2) * c;
                dot += *query.add(i * 4 + 3) * d;
                i += 1;
            }
        } else {
            let key = k.add((j * 3 + kv) * 64);
            let query = q.add(h * 64);
            let mut i = 0;
            #[unroll]
            while i < 64 {
                dot += *query.add(i) * *key.add(i);
                i += 1;
            }
        }
        *scores.add(h * max_ctx as usize + j) = dot * scale;
    }
}

#[kernel]
pub unsafe fn gqa_attention_reduce_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    nh: i32,
    nkv: i32,
    dim: i32,
) {
    let h = thread::blockIdx_x() as usize;
    let kv = h / (nh / nkv) as usize;
    let t = thread::threadIdx_x() as usize;
    let sc = DynamicSharedArray::<f32>::get();
    static mut MAX: SharedArray<f32, 128> = SharedArray::UNINIT;
    unsafe {
        let red = SharedArray::as_raw_mut_ptr(&raw mut MAX);
        let count = *ctrl.add(2) as usize + 1;
        let mut local = f32::NEG_INFINITY;
        let mut j = t;
        while j < count {
            let x = *scores.add(h * max_ctx as usize + j);
            *sc.add(j) = x;
            local = local.max(x);
            j += 128;
        }
        *red.add(t) = local;
        thread::sync_threads();
        let mut step = 64;
        while step > 0 {
            if t < step {
                *red.add(t) = (*red.add(t)).max(*red.add(t + step));
            }
            thread::sync_threads();
            step /= 2;
        }
        let mx = *red;
        j = t;
        while j < count {
            *sc.add(j) = ((*sc.add(j) - mx) as f64).exp() as f32;
            j += 128;
        }
        thread::sync_threads();
        if t == 0 {
            let mut sum = 0.0f32;
            j = 0;
            while j < count {
                sum += *sc.add(j);
                j += 1;
            }
            *red = 1.0 / sum;
        }
        thread::sync_threads();
        let inv = *red;
        j = t;
        while j < count {
            *sc.add(j) *= inv;
            j += 128;
        }
        thread::sync_threads();
        if t >= dim as usize {
            return;
        }
        let mut acc = 0.0f32;
        j = 0;
        while j < count {
            let weight = *sc.add(j);
            if weight != 0.0 {
                acc += weight * *v.add((j * nkv as usize + kv) * dim as usize + t);
            }
            j += 1;
        }
        *out.add(h * dim as usize + t) = acc;
    }
}

#[kernel]
pub unsafe fn lm_head_warp_f16(
    h: *const f32,
    table: *const u16,
    width: i32,
    vocab: i32,
    out: *mut f32,
) {
    let tid = thread::threadIdx_x();
    let row = thread::blockIdx_x() * 8 + tid / 32;
    if row >= vocab as u32 {
        return;
    }
    let lane = tid & 31;
    unsafe {
        let start = table.add(row as usize * width as usize);
        let mut sum = 0.0f32;
        let mut i = lane as usize;
        while i < width as usize {
            let half = *start.add(i);
            let value: f32;
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") value,in("h") half,options(register_only));
            sum += *h.add(i) * value;
            i += 32;
        }
        let mut off = 16u32;
        while off > 0 {
            let other: f32;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") sum,in("r") off);
            sum += other;
            off /= 2;
        }
        if lane == 0 {
            *out.add(row as usize) = sum;
        }
    }
}

// One block stages an entire row in dynamic shared memory. The first 256
// threads follow ADR 0018's canonical reduction, including on 512-thread blocks.
#[device]
unsafe fn normalize(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: usize,
    gate: bool,
    row: *mut f32,
    scratch: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let stride = thread::blockDim_x() as usize;
    unsafe {
        let mut j = t;
        while j < n {
            let mut a = *x.add(j);
            if gate {
                a = a.max(0.0);
                a = a * a * *x.add(n + j);
            }
            *row.add(j) = a;
            j += stride;
        }
        thread::sync_threads();
        if t < 256 {
            let mut sum = 0.0f32;
            j = t;
            while j < n {
                let v = *row.add(j);
                sum += v * v;
                j += 256;
            }
            *scratch.add(t) = sum;
        }
        thread::sync_threads();
        let mut step = 128;
        while step != 0 {
            if t < step {
                *scratch.add(t) += *scratch.add(t + step);
            }
            thread::sync_threads();
            step /= 2;
        }
        let inv = 1.0 / (*scratch / n as f32 + eps).sqrt();
        j = t;
        while j < n {
            *row.add(j) = *row.add(j) * inv * *w.add(j);
            j += stride;
        }
        thread::sync_threads();
    }
}

#[kernel]
pub unsafe fn rmsnorm_shared_f32(x: *const f32, w: *const f32, eps: f32, n: i32, out: *mut f32) {
    static mut S: SharedArray<f32, 256> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    unsafe {
        normalize(
            x,
            w,
            eps,
            n as usize,
            false,
            row,
            SharedArray::as_raw_mut_ptr(&raw mut S),
        );
        let mut j = thread::threadIdx_x() as usize;
        while j < n as usize {
            *out.add(j) = *row.add(j);
            j += 256;
        }
    }
}

#[device]
unsafe fn quant(row: *const f32, n: usize, scratch: *mut f32, out: *mut i8, scale: *mut f32) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        let stride = thread::blockDim_x() as usize;
        let mut mx = 0.0f32;
        let mut i = t;
        while i < n {
            mx = mx.max((*row.add(i)).abs());
            i += stride;
        }
        *scratch.add(t) = mx;
        thread::sync_threads();
        let mut off = stride / 2;
        while off > 0 {
            if t < off {
                *scratch.add(t) = (*scratch.add(t)).max(*scratch.add(t + off));
            }
            thread::sync_threads();
            off /= 2;
        }
        let gamma = *scratch;
        if t == 0 {
            *scale = gamma / 127.0;
        }
        let factor = if gamma == 0.0 { 0.0 } else { 127.0 / gamma };
        i = t;
        while i < n {
            let v = *row.add(i) * factor;
            let rounded: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") rounded,in("f") v,options(register_only));
            *out.add(i) = rounded.clamp(-128, 127) as i8;
            i += stride;
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_quant_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    out: *mut i8,
    scale: *mut f32,
) {
    static mut S: SharedArray<f32, 512> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        normalize(x, w, eps, n as usize, false, row, tmp);
        quant(row, n as usize, tmp, out, scale);
    }
}

#[kernel]
pub unsafe fn gate_norm_quant_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    out: *mut i8,
    scale: *mut f32,
) {
    static mut S: SharedArray<f32, 512> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        normalize(x, w, eps, n as usize, true, row, tmp);
        quant(row, n as usize, tmp, out, scale);
    }
}

// Select the highest index on ties, as in the existing greedy helper.
#[kernel]
pub unsafe fn argmax_rows_partial_f32(
    logits: *const f32,
    vocab: i32,
    m: i32,
    values: *mut f32,
    indices: *mut i32,
) {
    static mut VAL: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut IDX: SharedArray<i32, 256> = SharedArray::UNINIT;
    let row = thread::blockIdx_x() as i32;
    if row >= m {
        return;
    }
    let chunk = thread::blockIdx_y() as i32;
    let t = thread::threadIdx_x() as usize;
    let len = (vocab + 15) / 16;
    unsafe {
        let v = SharedArray::as_raw_mut_ptr(&raw mut VAL);
        let idx = SharedArray::as_raw_mut_ptr(&raw mut IDX);
        let mut best = f32::NEG_INFINITY;
        let mut id = -1;
        let mut j = chunk * len + t as i32;
        while j < ((chunk + 1) * len).min(vocab) {
            let a = *logits.add(row as usize * vocab as usize + j as usize);
            if a >= best {
                best = a;
                id = j;
            }
            j += 256;
        }
        *v.add(t) = best;
        *idx.add(t) = id;
        thread::sync_threads();
        let mut step = 128;
        while step > 0 {
            if t < step {
                let a = *v.add(t + step);
                let b = *idx.add(t + step);
                if a > best || (a == best && b > id) {
                    best = a;
                    id = b;
                }
                *v.add(t) = best;
                *idx.add(t) = id;
            }
            thread::sync_threads();
            step /= 2;
        }
        if t == 0 {
            *values.add((row * 16 + chunk) as usize) = best;
            *indices.add((row * 16 + chunk) as usize) = id;
        }
    }
}

#[kernel]
pub unsafe fn argmax_rows_combine_f32(
    values: *const f32,
    indices: *const i32,
    m: i32,
    out: *mut i32,
) {
    let row = thread::blockIdx_x() as usize;
    if row >= m as usize || thread::threadIdx_x() != 0 {
        return;
    }
    let mut best = f32::NEG_INFINITY;
    let mut id = -1;
    let mut i = row * 16;
    unsafe {
        while i < row * 16 + 16 {
            let a = *values.add(i);
            let b = *indices.add(i);
            if a > best || (a == best && b > id) {
                best = a;
                id = b;
            }
            i += 1;
        }
        *out.add(row) = id;
    }
}
