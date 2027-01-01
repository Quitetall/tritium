//! Qwen4 QSA with device or mapped-host FP16 KV. FP32 arithmetic.
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, ptx_asm, thread};
#[device]
fn warp<const MAX: bool>(mut x: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        let v: f32;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") v,in("f") x,in("r") off);
        }
        x = if MAX { x.max(v) } else { x + v };
        off /= 2;
    }
    x
}
#[device]
unsafe fn reduce<const MAX: bool>(x: f32, p: *mut f32) -> f32 {
    let t = thread::threadIdx_x() as usize;
    let v = warp::<MAX>(x);
    thread::sync_threads();
    unsafe {
        if t % 32 == 0 {
            *p.add(t / 32) = v;
        }
        thread::sync_threads();
        let mut total = if MAX { f32::NEG_INFINITY } else { 0.0 };
        for i in 0..thread::blockDim_x() as usize / 32 {
            let v = *p.add(i);
            total = if MAX { total.max(v) } else { total + v };
        }
        total
    }
}
#[inline(always)]
fn inv(x: f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("rsqrt.approx.f32 %0, %1;",out("=f") v,in("f") x,options(register_only));
    }
    v
}
#[device]
fn fm(a: f32, b: f32, c: f32) -> f32 {
    let x: f32;
    unsafe {
        ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") x,in("f") a,in("f") b,in("f") c,options(register_only));
    }
    x
}
#[device]
fn half(bits: u16) -> f32 {
    let x: f32;
    unsafe {
        ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") x,in("h") bits,options(register_only));
    }
    x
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
#[device]
fn narrow(x: f32) -> u16 {
    let y: u16;
    unsafe {
        ptx_asm!("cvt.rn.f16.f32 %0,%1;",out("=h") y,in("f") x,options(register_only));
    }
    y
}
// A packed row consists of 32 signed bytes followed by an FP16 scale.
// Aligned warp groups are independent. The sign bit of the KV head count
// marks this storage format without changing the launch layout.
#[device]
unsafe fn store_kv(ptr: *mut u16, i: usize, x: f32, packed: bool) {
    unsafe {
        if packed {
            let peak = warp::<true>(x.abs());
            let bits = narrow((peak / 127.0).max(0.000000059604645));
            let base = ptr.add(i / 32 * 17);
            if lane() == 0 {
                *base.add(16) = bits;
            }
            *base.cast::<i8>().add(i % 32) = (x / half(bits)).round().max(-127.).min(127.) as i8;
        } else {
            *ptr.add(i) = narrow(x);
        }
    }
}

#[device]
unsafe fn load_kv(ptr: *const u16, i: usize, packed: bool) -> f32 {
    unsafe {
        if packed {
            let base = ptr.add(i / 32 * 17);
            *base.cast::<i8>().add(i % 32) as f32 * half(*base.add(16))
        } else {
            half(*ptr.add(i))
        }
    }
}

// Normalized 32-point Walsh-Hadamard. Self-inverse within a warp.
#[device]
fn rotate32(mut value: f32) -> f32 {
    let mut step = 1u32;
    while step < 32 {
        let pair: f32;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") pair,in("f") value,in("r") step);
        }
        value = if lane() & step as usize == 0 {
            value + pair
        } else {
            pair - value
        };
        step *= 2;
    }
    value * 0.17677669
}

// One warp packs 32 symmetric value codes and a shared FP16 scale.
// Adjacent lanes exchange their codes, leaving one byte writer per pair.
#[device]
unsafe fn store_v4(ptr: *mut u16, i: usize, x: f32) {
    unsafe {
        let bits = narrow((warp::<true>(x.abs()) / 7.).max(0.000000059604645));
        let base = ptr.add(i / 32 * 9);
        let q = ((x / half(bits)).round().max(-7.).min(7.) as i32 + 7) as u32;
        let other: u32;
        ptx_asm!("shfl.sync.bfly.b32 %0, %1, 1, 31, 0xffffffff;",out("=r") other,in("r") q);
        if lane() == 0 {
            *base.add(8) = bits;
        }
        if lane() % 2 == 0 {
            *base.cast::<u8>().add(i % 32 / 2) = (q | (other << 4)) as u8;
        }
    }
}
#[device]
unsafe fn load_value(ptr: *const u16, i: usize, packed: bool, mixed: bool) -> f32 {
    unsafe {
        if mixed {
            let base = ptr.add(i / 32 * 9);
            let pair = *base.cast::<u8>().add(i % 32 / 2);
            (((pair >> ((i % 2) * 4)) & 15) as f32 - 7.) * half(*base.add(8))
        } else {
            load_kv(ptr, i, packed)
        }
    }
}
#[device]
unsafe fn prep(
    qg: *const f32,
    k: *const f32,
    v: *const f32,
    qn: *const f32,
    kn: *const f32,
    freq: *const f32,
    qout: *mut f32,
    gout: *mut f32,
    kc: *mut u16,
    vc: *mut u16,
    ctrl: *const i32,
    heads: usize,
    kv: usize,
    dim: usize,
    rot: usize,
    eps: f32,
    t: usize,
    tmp: *mut f32,
) {
    let packed = kv & 0x80000000 != 0;
    let mixed = kv & 0x40000000 != 0;
    let local = kv & 0x20000000 != 0;
    let rotated_v = kv & 0x10000000 != 0;
    let kv = kv & 0x0fffffff;
    let lanes = DynamicSharedArray::<f32>::get();
    let j = tx();
    let query = bx() < heads;
    let h = if query { bx() } else { bx() - heads };
    unsafe {
        let pos = *ctrl.add(4 * t) as usize;
        let at = (t * heads + h) * dim + j;
        let kv_at = (t * kv + h) * dim + j;
        let dst = ((if local { t } else { pos }) * kv + h) * dim + j;
        let mut value = 0.;
        if j < dim {
            if query {
                value = *qg.add((t * heads + h) * 2 * dim + j);
                *gout.add(at) = *qg.add((t * heads + h) * 2 * dim + j + dim);
            } else {
                value = *k.add(kv_at);
                if mixed {
                    let value = *v.add(kv_at);
                    store_v4(vc, dst, if rotated_v { rotate32(value) } else { value });
                } else {
                    store_kv(vc, dst, *v.add(kv_at), packed);
                }
            }
        }
        let inv = inv(reduce::<false>(value * value, tmp) / dim as f32 + eps);
        if j < dim {
            let w = if query { *qn.add(j) } else { *kn.add(j) };
            *lanes.add(j) = value * inv * (1. + w);
        }
        thread::sync_threads();
        if j < dim {
            let mut rotated = *lanes.add(j);
            if j < rot {
                let half = rot / 2;
                let n = j % half;
                let theta = pos as f32 * *freq.add(n);
                let a = *lanes.add(n);
                let b = *lanes.add(n + half);
                let sin = theta.sin();
                let cos = theta.cos();
                rotated = if j < half {
                    fm(a, cos, -b * sin)
                } else {
                    fm(b, cos, a * sin)
                };
            }
            if query {
                *qout.add(at) = rotated;
            } else {
                store_kv(kc, dst, rotated, packed);
            }
        }
    }
}
#[kernel]
pub unsafe fn q35_attn_prep(
    qg: *const f32,
    k: *const f32,
    v: *const f32,
    qn: *const f32,
    kn: *const f32,
    freq: *const f32,
    qout: *mut f32,
    gout: *mut f32,
    kc: *mut u16,
    vc: *mut u16,
    ctrl: *const i32,
    heads: u32,
    kv: u32,
    dim: u32,
    rot: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        prep(
            qg,
            k,
            v,
            qn,
            kn,
            freq,
            qout,
            gout,
            kc,
            vc,
            ctrl,
            heads as usize,
            kv as usize,
            dim as usize,
            rot as usize,
            eps,
            0,
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}
#[kernel]
pub unsafe fn q35_attn_prep_rows(
    qg: *const f32,
    k: *const f32,
    v: *const f32,
    qn: *const f32,
    kn: *const f32,
    freq: *const f32,
    qout: *mut f32,
    gout: *mut f32,
    kc: *mut u16,
    vc: *mut u16,
    ctrl: *const i32,
    heads: u32,
    kv: u32,
    dim: u32,
    rot: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        prep(
            qg,
            k,
            v,
            qn,
            kn,
            freq,
            qout,
            gout,
            kc,
            vc,
            ctrl,
            heads as usize,
            kv as usize,
            dim as usize,
            rot as usize,
            eps,
            y(),
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}
#[kernel]
pub unsafe fn q4r_qsa_attention_rows(
    query: *const f32,
    key_cache: *const u16,
    value_cache: *const u16,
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
    let row = y() + (n_head < 0) as usize;
    let n_head = n_head.unsigned_abs() as usize;
    let packed = n_kv < 0;
    let mixed = n_kv.unsigned_abs() & 0x40000000 != 0;
    let rotated_v = n_kv.unsigned_abs() & 0x20000000 != 0;
    let tiled = n_kv.unsigned_abs() & 0x10000000 != 0;
    let n_kv = (n_kv.unsigned_abs() & 0x0fffffff) as usize;
    let head_dim = head_dim as usize;
    let ratio = ratio as usize;
    let block_budget = block_budget as usize;
    // A negative stride selects the compact device staging area.
    let staged = select_stride < 0;
    let select_stride = select_stride.unsigned_abs() as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let len = *ctrl.add(4 * row) as usize + 1;
        let dense = len / ratio <= block_budget;
        let count = if dense {
            len
        } else {
            block_budget * ratio + len % ratio
        };
        let base = (row * n_head + bx()) * head_dim;
        let kv = bx() / (n_head / n_kv);
        let scores = DynamicSharedArray::<f32>::get();
        let mut j = tx() / 32;
        while j < count {
            let pos = if staged {
                row * select_stride + j
            } else if dense {
                j
            } else {
                *selected.add(row * select_stride + j) as usize
            };
            let mut i = lane();
            let mut dot = 0.0;
            while i < head_dim {
                dot = (*query.add(base + i)).mul_add(
                    load_kv(key_cache, (pos * n_kv + kv) * head_dim + i, packed),
                    dot,
                );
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
            let mut j = 0;
            if tiled {
                while j + 4 <= count {
                    let mut vals = [0f32; 4];
                    for k in 0..4 {
                        let pos = if staged {
                            row * select_stride + j + k
                        } else if dense {
                            j + k
                        } else {
                            *selected.add(row * select_stride + j + k) as usize
                        };
                        vals[k] = load_value(
                            value_cache,
                            (pos * n_kv + kv) * head_dim + i,
                            packed,
                            mixed,
                        );
                    }
                    for k in 0..4 {
                        v = (*scores.add(j + k)).mul_add(vals[k], v);
                    }
                    j += 4;
                }
            }
            while j < count {
                let pos = if staged {
                    row * select_stride + j
                } else if dense {
                    j
                } else {
                    *selected.add(row * select_stride + j) as usize
                };
                v = (*scores.add(j)).mul_add(
                    load_value(value_cache, (pos * n_kv + kv) * head_dim + i, packed, mixed),
                    v,
                );
                j += 1;
            }
            *out.add(base + i) = if rotated_v { rotate32(v * f) } else { v * f };
            i += threads();
        }
    }
}

/// Fetch each selected KV row once per query, shared across all GQA heads.
/// Positive stride fills the first query (or all queries for the baseline).
/// Negative stride starts at query one after a same-stream anchor launch.
/// Top-k emits ascending token indices, including the incomplete tail.
#[kernel]
pub unsafe fn q4r_qsa_stage(
    keys: *const u16,
    values: *const u16,
    ctrl: *const i32,
    selected: *const i32,
    packed_keys: *mut u16,
    packed_values: *mut u16,
    width: i32,
    ratio: i32,
    budget: i32,
    stride: i32,
) {
    unsafe {
        let packed = width < 0;
        let mixed = width.unsigned_abs() & 0x40000000 != 0;
        let width = (width.unsigned_abs() & 0x3fffffff) as usize;
        let cached = stride < 0;
        let stride = stride.unsigned_abs() as usize;
        let row = y() + cached as usize;
        let len = *ctrl.add(4 * row) as usize + 1;
        let ratio = ratio as usize;
        let budget = budget as usize;
        let dense = len / ratio <= budget;
        let count = if dense {
            len
        } else {
            budget * ratio + len % ratio
        };
        if bx() >= count {
            return;
        }
        let j = row * stride + bx();
        let pos = if dense {
            bx()
        } else {
            *selected.add(j) as usize
        };
        let mut source_keys = keys;
        let mut source_values = values;
        let mut src_row = pos;
        if cached {
            let first = *ctrl as usize + 1;
            let dense_first = first / ratio <= budget;
            let n = if dense_first {
                first
            } else {
                budget * ratio + first % ratio
            };
            let mut lo = 0;
            let mut hi = n;
            if dense_first {
                lo = pos;
            } else {
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if (*selected.add(mid) as usize) < pos {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            if lo < n && (dense_first || *selected.add(lo) as usize == pos) {
                source_keys = packed_keys;
                source_values = packed_values;
                src_row = lo;
            }
        }
        let mut i = tx();
        while i < width {
            let dst = j * width + i;
            let src = src_row * width + i;
            if packed && source_keys == keys {
                *packed_keys.add(dst) = narrow(load_kv(keys, src, true));
                *packed_values.add(dst) = narrow(load_value(values, src, true, mixed));
            } else {
                *packed_keys.add(dst) = *source_keys.add(src);
                *packed_values.add(dst) = *source_values.add(src);
            }
            i += threads();
        }
    }
}

// Draft ring. Keep absolute position for RoPE and relative length for attention.
#[device]
unsafe fn prep_ring(
    qg: *const f32,
    k: *const f32,
    v: *const f32,
    qn: *const f32,
    kn: *const f32,
    freq: *const f32,
    qout: *mut f32,
    gout: *mut f32,
    kc: *mut f32,
    vc: *mut f32,
    ctrl: *const i32,
    heads: usize,
    kv: usize,
    dim: usize,
    rot: usize,
    eps: f32,
    t: usize,
    tmp: *mut f32,
) {
    let lanes = DynamicSharedArray::<f32>::get();
    let j = tx();
    let query = bx() < heads;
    let h = if query { bx() } else { bx() - heads };
    unsafe {
        let pos = *ctrl.add(4 * t) as usize;
        let at = (t * heads + h) * dim + j;
        let kv_at = (t * kv + h) * dim + j;
        let capacity = *ctrl.add(4 * t + 3) as usize;
        let dst = ((pos % capacity) * kv + h) * dim + j;
        let mut value = 0.;
        if j < dim {
            if query {
                value = *qg.add((t * heads + h) * 2 * dim + j);
                *gout.add(at) = *qg.add((t * heads + h) * 2 * dim + j + dim);
            } else {
                value = *k.add(kv_at);
                *vc.add(dst) = *v.add(kv_at);
            }
        }
        let inv = inv(reduce::<false>(value * value, tmp) / dim as f32 + eps);
        if j < dim {
            let w = if query { *qn.add(j) } else { *kn.add(j) };
            *lanes.add(j) = value * inv * (1. + w);
        }
        thread::sync_threads();
        if j < dim {
            let mut rotated = *lanes.add(j);
            if j < rot {
                let half = rot / 2;
                let n = j % half;
                let theta = pos as f32 * *freq.add(n);
                let a = *lanes.add(n);
                let b = *lanes.add(n + half);
                let sin = theta.sin();
                let cos = theta.cos();
                rotated = if j < half {
                    fm(a, cos, -b * sin)
                } else {
                    fm(b, cos, a * sin)
                };
            }
            if query {
                *qout.add(at) = rotated;
            } else {
                *kc.add(dst) = rotated;
            }
        }
    }
}
#[device]
unsafe fn attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    y: *mut f32,
    ctrl: *const i32,
    heads: usize,
    kv: usize,
    dim: usize,
    scale: f32,
    t: usize,
    tmp: *mut f32,
) {
    let scores = DynamicSharedArray::<f32>::get();
    let stride = kv * dim;
    let base = bx() / (heads / kv) * dim;
    let off = (t * heads + bx()) * dim;
    unsafe {
        let n = *ctrl.add(2) as usize + 1;
        let capacity = *ctrl.add(3) as usize;
        let start = *ctrl as usize + 1 - n;
        let mut i = tx() / 32;
        while i < n {
            let mut dot = 0.;
            let mut j = lane();
            while j < dim {
                dot = fm(
                    *q.add(off + j),
                    *k.add(((start + i) % capacity) * stride + base + j),
                    dot,
                );
                j += 32;
            }
            let s = warp::<false>(dot);
            if lane() == 0 {
                *scores.add(i) = s * scale;
            }
            i += threads() / 32;
        }
        thread::sync_threads();
        i = tx();
        let mut mx = f32::NEG_INFINITY;
        while i < n {
            mx = mx.max(*scores.add(i));
            i += threads();
        }
        let peak = reduce::<true>(mx, tmp);
        i = tx();
        let mut sum = 0.;
        while i < n {
            let x = (*scores.add(i) - peak).exp();
            *scores.add(i) = x;
            sum += x;
            i += threads();
        }
        let inv = 1. / reduce::<false>(sum, tmp);
        thread::sync_threads();
        let mut j = tx();
        while j < dim {
            let mut acc = 0.;
            i = 0;
            while i < n {
                acc = fm(
                    *scores.add(i),
                    *v.add(((start + i) % capacity) * stride + base + j),
                    acc,
                );
                i += 1;
            }
            *y.add(off + j) = acc * inv;
            j += threads();
        }
    }
}

#[kernel]
pub unsafe fn draft_attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    y: *mut f32,
    ctrl: *const i32,
    heads: u32,
    kv: u32,
    dim: u32,
    scale: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        attention(
            q,
            k,
            v,
            y,
            ctrl,
            heads as usize,
            kv as usize,
            dim as usize,
            scale,
            0,
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}

#[kernel]
pub unsafe fn draft_prep_rows(
    qg: *const f32,
    k: *const f32,
    v: *const f32,
    qn: *const f32,
    kn: *const f32,
    freq: *const f32,
    qout: *mut f32,
    gout: *mut f32,
    kc: *mut f32,
    vc: *mut f32,
    ctrl: *const i32,
    heads: u32,
    kv: u32,
    dim: u32,
    rot: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        prep_ring(
            qg,
            k,
            v,
            qn,
            kn,
            freq,
            qout,
            gout,
            kc,
            vc,
            ctrl,
            heads as usize,
            kv as usize,
            dim as usize,
            rot as usize,
            eps,
            y(),
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}

/// Combine a 512-wide shared Q8 down projection with routed experts.
/// Preserve the original 16 products per lane and reduction order.
#[kernel]
pub unsafe fn shared_down_mix(
    codes: *const i8,
    scales: *const u16,
    act: *const f32,
    routed: *const f32,
    weights: *const f32,
    router: *const f32,
    out: *mut f32,
    width: u32,
    top: u32,
    experts: u32,
) {
    let row = bx() * (threads() / 32) + tx() / 32;
    let width = width as usize;
    if row >= width {
        return;
    }
    unsafe {
        let start = row * 512 + lane() * 16;
        let mut dot = 0.;
        let mut j = 0;
        while j < 16 {
            dot = fm(*codes.add(start + j) as f32, *act.add(lane() * 16 + j), dot);
            j += 1;
        }
        let shared = warp::<false>(fm(half(*scales.add(start / 32)), dot, 0.));
        if lane() == 0 {
            let mut sum = 0.;
            for i in 0..top as usize {
                sum = fm(*weights.add(i), *routed.add(i * width + row), sum);
            }
            let gate = 1. / (1. + (-*router.add(experts as usize)).exp());
            *out.add(row) = fm(gate, shared, sum);
        }
    }
}

// One block. Keep the two raw history IDs and absolute cursor between graph
// launches. Each thread owns its error slot, including across bad rows.
#[kernel]
pub unsafe fn feedback(
    emb: *const u16,
    table: *const u8,
    meta: *const i64,
    token: *const u32,
    state: *mut u32,
    ids: *mut u32,
    ctrl: *mut i32,
    input: *mut f32,
) {
    unsafe {
        let t = tx();
        let id = *token;
        let valid = id < 248320;
        let word = if valid { id as usize } else { 0 };
        let prev = *state.add(2) as i64;
        let older = if prev == *meta.add(3) {
            prev
        } else {
            *state.add(1) as i64
        };
        let pair = (word as i64).wrapping_mul(*meta) ^ prev.wrapping_mul(*meta.add(1));
        let mut bad = !valid;
        let mut i = t;
        while i < 2048 {
            *input.add(i) = f32::from_bits((*emb.add(word * 2048 + i) as u32) << 16);
            let h = i / 128;
            let col = i % 128;
            let hash = if h < 8 {
                pair
            } else {
                pair ^ older.wrapping_mul(*meta.add(2))
            };
            let m = *meta.add(4 + h);
            let rem = hash % m;
            let row = (*meta.add(20 + h) + if rem < 0 { rem + m } else { rem }) as usize;
            let rec = table.add(row * 56);
            let a = half(*rec.add(52).cast::<u16>());
            let b = half(*rec.add(54).cast::<u16>());
            let x = *rec.add(col / 5) as u32;
            let y = *rec.add(26 + col / 5) as u32;
            bad |= !a.is_finite()
                || !b.is_finite()
                || x >= 243
                || y >= 243
                || (col >= 125 && (x / 27 != 4 || y / 27 != 4));
            let div = match col % 5 {
                0 => 1,
                1 => 3,
                2 => 9,
                3 => 27,
                _ => 81,
            };
            *input.add(2048 + i) =
                a * ((x / div % 3) as f32 - 1.) + b * ((y / div % 3) as f32 - 1.);
            i += 256;
        }
        if bad {
            *state.add(4 + t) = 1;
        }
        thread::sync_threads();
        if t == 0 {
            *ctrl = *state as i32;
            *ctrl.add(1) = 0;
            *ctrl.add(2) = 0;
            *ctrl.add(3) = 0;
            *ids.add(*state.add(3) as usize) = id;
            *state += 1;
            *state.add(1) = prev as u32;
            *state.add(2) = word as u32;
            *state.add(3) += 1;
        }
    }
}

// Fold four stream partials once per block and reuse each low activation
// for the four up projections. Preserve the eight-column lane grouping.
#[kernel]
pub unsafe fn hc_four(
    w: *const u16,
    p: *const f32,
    out: *mut f32,
    normed: *const f32,
    mixed: *mut f32,
    rows: u32,
    h: u32,
    c: u32,
    k: u32,
    inv: f32,
) {
    let low = DynamicSharedArray::<f32>::get();
    unsafe {
        let mut r = tx();
        while r < rows as usize {
            let a = p.add(r * c as usize);
            let z = (*a + *a.add(1) + *a.add(2) + *a.add(3)) * inv;
            let v = if r < k as usize {
                z / (1. + (-z).exp())
            } else {
                2. * (1. / (1. + (-z).exp()))
            };
            *low.add(r) = v;
            if bx() == 0 {
                *out.add(r) = v;
            }
            r += threads();
        }
        thread::sync_threads();
        let col = bx() * (threads() / 32) + tx() / 32;
        if col < h as usize {
            let base = w.add(col * 256 + lane() * 8);
            let stride = h as usize * 256;
            let mut a = 0.;
            let mut b = 0.;
            let mut d = 0.;
            let mut e = 0.;
            for i in 0..8 {
                let v = *low.add(lane() * 8 + i);
                a = fm(f32::from_bits((*base.add(i) as u32) << 16), v, a);
                b = fm(f32::from_bits((*base.add(stride + i) as u32) << 16), v, b);
                d = fm(
                    f32::from_bits((*base.add(2 * stride + i) as u32) << 16),
                    v,
                    d,
                );
                e = fm(
                    f32::from_bits((*base.add(3 * stride + i) as u32) << 16),
                    v,
                    e,
                );
            }
            let mut acc = 0.;
            for (i, s) in [
                warp::<false>(a),
                warp::<false>(b),
                warp::<false>(d),
                warp::<false>(e),
            ]
            .into_iter()
            .enumerate()
            {
                acc = fm(
                    1. / (1. + (-s).exp()),
                    *normed.add(col + i * h as usize),
                    acc,
                );
            }
            if lane() == 0 {
                *mixed.add(col) = acc / 4.;
            }
        }
    }
}

#[kernel]
pub unsafe fn tight_pack(w: *const u16, codes: *mut i8, meta: *mut f32, n: u32) {
    let r = bx() * 8 + tx() / 32;
    if r >= n as usize {
        return;
    }
    unsafe {
        let mut peak = 0f32;
        let mut col = lane();
        while col < 2048 {
            let a = f32::from_bits((*w.add(2048 * r + col) as u32) << 16).abs();
            peak = if a.is_finite() {
                peak.max(a)
            } else {
                f32::INFINITY
            };
            col += 32;
        }
        peak = warp::<true>(peak);
        let valid = peak == 0. || (peak >= 1e-20 && peak < 1e10);
        let scale = if valid && peak > 0. { peak / 127. } else { 1. };
        col = lane();
        let mut error = 0f32;
        let mut sq = 0f32;
        while col < 2048 {
            let i = r * 2048 + col;
            let a = f32::from_bits((*w.add(i) as u32) << 16);
            let q: i32;
            let x = if valid { a / scale } else { 0. };
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") x,options(register_only));
            let code = q.clamp(-127, 127) as i8;
            *codes.add(i) = code;
            let delta = fm(-(code as f32), scale, a).abs();
            error = error.max(delta);
            sq = fm(delta, delta, sq);
            col += 32;
        }
        error = warp::<true>(error);
        let l2 = warp::<false>(sq).sqrt();
        if lane() == 0 {
            *meta.add(2 * r) = scale;
            *meta.add(2 * n as usize + r) = if valid {
                (l2 + peak * 0.0046) * 1.001
            } else {
                f32::INFINITY
            };
            *meta.add(2 * r + 1) = if valid {
                (error + peak * 0.0001) * 1.001
            } else {
                f32::INFINITY
            };
        }
    }
}

// One warp computes norms in the same order as the per-block path.
#[kernel]
pub unsafe fn tight_norms(x: *const f32, norms: *mut f32) {
    unsafe {
        if tx() < 32 {
            let mut norm = 0f32;
            let mut sq = 0f32;
            let mut i = lane();
            while i < 2048 {
                let v = *x.add(i);
                norm += v.abs();
                sq = fm(v, v, sq);
                i += 32;
            }
            let l1 = warp::<false>(norm);
            let l2 = warp::<false>(sq).sqrt();
            if lane() == 0 {
                *norms = l1;
                *norms.add(1) = l2;
            }
        }
    }
}

#[kernel]
pub unsafe fn tight_bounds(
    codes: *const i8,
    meta: *const f32,
    x: *const f32,
    upper: *mut f32,
    lower: *mut f32,
    n: u32,
) {
    let r = bx() * 8 + tx() / 32;
    if r >= n as usize {
        return;
    }
    unsafe {
        bounds::<false>(codes, meta, x, upper, lower, n, r);
    }
}

#[kernel]
pub unsafe fn tight_once(
    codes: *const i8,
    meta: *const f32,
    x: *const f32,
    upper: *mut f32,
    lower: *mut f32,
    n: u32,
) {
    let r = bx() * 8 + tx() / 32;
    if r >= n as usize {
        return;
    }
    unsafe {
        bounds::<true>(codes, meta, x, upper, lower, n, r);
    }
}

#[device]
unsafe fn bounds<const ONCE: bool>(
    codes: *const i8,
    meta: *const f32,
    x: *const f32,
    upper: *mut f32,
    lower: *mut f32,
    n: u32,
    r: usize,
) {
    unsafe {
        let (l1, l2) = if ONCE {
            (*meta.add(3 * n as usize), *meta.add(3 * n as usize + 1))
        } else {
            static mut NORMS: SharedArray<f32, 2> = SharedArray::UNINIT;
            let norms = SharedArray::as_raw_mut_ptr(&raw mut NORMS);
            if tx() < 32 {
                let mut norm = 0f32;
                let mut sq = 0f32;
                let mut i = lane();
                while i < 2048 {
                    let v = *x.add(i);
                    norm += v.abs();
                    sq = fm(v, v, sq);
                    i += 32;
                }
                let l1 = warp::<false>(norm);
                let l2 = warp::<false>(sq).sqrt();
                if lane() == 0 {
                    *norms = l1;
                    *norms.add(1) = l2;
                }
            }
            thread::sync_threads();
            (*norms, *norms.add(1))
        };
        let mut acc = 0f32;
        let mut i = lane() * 4;
        while i < 2048 {
            let word = *codes.add(r * 2048 + i).cast::<u32>();
            let (a, b, c, d): (f32, f32, f32, f32);
            let ptr = x.add(i);
            ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") ptr);
            acc = fm(word as i8 as f32, a, acc);
            acc = fm((word >> 8) as i8 as f32, b, acc);
            acc = fm((word >> 16) as i8 as f32, c, acc);
            acc = fm((word >> 24) as i8 as f32, d, acc);
            i += 128;
        }
        let sum = warp::<false>(acc);
        if lane() == 0 {
            let center = sum * *meta.add(r * 2);
            let wide = l1 * *meta.add(r * 2 + 1);
            let narrow = l2 * *meta.add(2 * n as usize + r);
            let radius = if l2 >= 1e-15 && l2.is_finite() {
                wide.min(narrow) + 1e-25
            } else {
                wide + 1e-25
            };
            let ok = radius.is_finite() && l1 < 1e20 && center.is_finite();
            *upper.add(r) = if ok { center + radius } else { f32::INFINITY };
            *lower.add(r) = if ok {
                center - radius
            } else {
                f32::NEG_INFINITY
            };
        }
    }
}

// Each warp consumes two Q8 rows and shares each activation load.
// Preserve the sixteen-FMA dot and four/eight scale accumulation order.
#[device]
unsafe fn q8_weights(ptr: *const i8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",out("=r") a,out("=r") b,out("=r") c,out("=r") d,in("l") ptr);
    }
    [a, b, c, d]
}

#[kernel]
pub unsafe fn delta_pair(
    w: *const i8,
    s: *const u16,
    x: *const f32,
    y: *mut f32,
    rows: u32,
    k: u32,
) {
    let row = 2 * (bx() * 8 + tx() / 32);
    if row + 1 >= rows as usize {
        return;
    }
    let width = k as usize;
    let mut a = 0.;
    let mut b = 0.;
    let mut base = lane() * 16;
    unsafe {
        while base < width {
            let off = row * width + base;
            let u = q8_weights(w.add(off));
            let v = q8_weights(w.add(off + width));
            let mut da = 0.;
            let mut db = 0.;
            let mut i = 0;
            #[unroll]
            while i < 4 {
                let ptr = x.add(base + 4 * i);
                let (p, q, r, t): (f32, f32, f32, f32);
                ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") p,out("=f") q,out("=f") r,out("=f") t,in("l") ptr);
                da = fm(u[i] as i8 as f32, p, da);
                db = fm(v[i] as i8 as f32, p, db);
                da = fm((u[i] >> 8) as i8 as f32, q, da);
                db = fm((v[i] >> 8) as i8 as f32, q, db);
                da = fm((u[i] >> 16) as i8 as f32, r, da);
                db = fm((v[i] >> 16) as i8 as f32, r, db);
                da = fm((u[i] >> 24) as i8 as f32, t, da);
                db = fm((v[i] >> 24) as i8 as f32, t, db);
                i += 1;
            }
            a = fm(half(*s.add(off / 32)), da, a);
            b = fm(half(*s.add((off + width) / 32)), db, b);
            base += 512;
        }
        let a = warp::<false>(a);
        let b = warp::<false>(b);
        if lane() == 0 {
            *y.add(row) = a;
            *y.add(row + 1) = b;
        }
    }
}
#[device]
unsafe fn weights8(w: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];",out("=r") a,out("=r") b,out("=r") c,out("=r") d,in("l") w);
    }
    [a, b, c, d]
}
#[device]
unsafe fn mix_stream(
    x: *const f32,
    branch: *const f32,
    gain: f32,
    add: bool,
    norm: *const f32,
    xn: *mut f32,
    state: *mut f32,
    normed: *mut f32,
    write: bool,
    h: usize,
    eps: f32,
    tmp: *mut f32,
) -> f32 {
    unsafe {
        let first = tx() * 8;
        let mut values = [0f32; 8];
        let mut weights = [0f32; 8];
        let mut sum = 0.;
        if first < h {
            let mut j = 0;
            #[unroll]
            while j < 8 {
                let i = first + j;
                let v = if add {
                    fm(*branch.add(i), gain, *x.add(i))
                } else {
                    *x.add(i)
                };
                values[j] = v;
                weights[j] = 1. + *norm.add(i);
                sum = fm(v, v, sum);
                *xn.add(i) = v * weights[j];
                j += 1;
            }
        }
        let inv = inv(reduce::<false>(sum, tmp) / h as f32 + eps);
        if write && first < h {
            let mut j = 0;
            #[unroll]
            while j < 8 {
                *state.add(first + j) = values[j];
                *normed.add(first + j) = values[j] * inv * weights[j];
                j += 1;
            }
        }
        inv
    }
}
#[kernel]
pub unsafe fn hc_pair(
    x: *const f32,
    state: *mut f32,
    branch: *const f32,
    gains: *const f32,
    mode: u32,
    norm: *const f32,
    w: *const u16,
    partial: *mut f32,
    normed: *mut f32,
    rows: u32,
    h: u32,
    c: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    let xn = DynamicSharedArray::<f32>::get();
    let h = h as usize;
    let off = y() * h;
    unsafe {
        let gain = if mode == 1 { *gains.add(y()) } else { 0. };
        let inv = mix_stream(
            if mode == 2 { x } else { x.add(off) },
            branch,
            gain,
            mode == 1,
            norm.add(off),
            xn,
            state.add(off),
            normed.add(off),
            bx() == 0,
            h,
            eps,
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
        thread::sync_threads();
        let r = 2 * (bx() * 8 + tx() / 32);
        if r < rows as usize {
            let stride = h * c as usize;
            let mut a = 0.;
            let mut b = 0.;
            let mut j = lane() * 8;
            while j < h {
                let ptr = w.add(r * stride + off + j);
                let first = weights8(ptr);
                let second = weights8(ptr.add(stride));
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    let v = *xn.add(j + i);
                    a = fm(f32::from_bits((first[i / 2] >> ((i % 2) * 16)) << 16), v, a);
                    b = fm(
                        f32::from_bits((second[i / 2] >> ((i % 2) * 16)) << 16),
                        v,
                        b,
                    );
                    i += 1;
                }
                j += 256;
            }
            let dot = warp::<false>(a);
            let next = warp::<false>(b);
            if lane() == 0 {
                *partial.add(r * c as usize + y()) = dot * inv;
                *partial.add((r + 1) * c as usize + y()) = next * inv;
            }
        }
    }
}

// Reduce the per-row lower bounds in parallel before the final cutoff.
// One block per 1024 rows, including the partially occupied final block.
#[kernel]
pub unsafe fn tight_partial(bounds: *const f32, n: u32, out: *mut f32) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        let mut peak = f32::NEG_INFINITY;
        for i in 0..4 {
            let row = bx() * 1024 + tx() + 256 * i;
            if row < n as usize {
                peak = peak.max(*bounds.add(row));
            }
        }
        let value = reduce::<true>(peak, SharedArray::as_raw_mut_ptr(&raw mut TMP));
        if tx() == 0 {
            *out.add(bx()) = value;
        }
    }
}

// Integer vocabulary screen. Layout following the two residual bounds:
// N code norms, four input statistics and two 2048-byte activation planes.
#[kernel]
pub unsafe fn int_input(x: *const f32, stats: *mut f32) {
    if tx() >= 32 {
        return;
    }
    unsafe {
        let mut peak = 0f32;
        let mut sq = 0f32;
        let mut l1 = 0f32;
        let mut i = lane();
        while i < 2048 {
            let v = *x.add(i);
            peak = if v.is_finite() {
                peak.max(v.abs())
            } else {
                f32::INFINITY
            };
            sq = fm(v, v, sq);
            l1 += v.abs();
            i += 32;
        }
        let peak = warp::<true>(peak);
        let l2 = warp::<false>(sq).sqrt();
        let l1 = warp::<false>(l1);
        let valid = peak == 0. || (peak >= 1e-14 && peak < 1e14);
        let scale = if valid && peak > 0. { peak / 127. } else { 1. };
        let codes = stats.add(4).cast::<i8>();
        let mut err = 0.;
        i = lane();
        while i < 2048 {
            let v = if valid { *x.add(i) } else { 0. };
            let q: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") v/scale,options(register_only));
            let q = q.clamp(-127, 127);
            *codes.add(i) = q as i8;
            let e = fm(-(q as f32), scale, v);
            // Encode the first residual in a second signed byte.
            // The first quantizer leaves at most about half a step.
            let step = scale / 252.;
            let correction: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") correction,in("f") e/step,options(register_only));
            let correction = correction.clamp(-127, 127);
            *codes.add(2048 + i) = correction as i8;
            let tail = fm(-(correction as f32), step, e);
            err = fm(tail, tail, err);
            i += 32;
        }
        let residual = warp::<false>(err).sqrt();
        if lane() == 0 {
            *stats = scale;
            *stats.add(1) = l1;
            *stats.add(2) = l2;
            *stats.add(3) = if valid {
                residual * 1.001
            } else {
                f32::INFINITY
            };
        }
    }
}

#[kernel]
pub unsafe fn int_bounds(
    codes: *const i8,
    meta: *const f32,
    _x: *const f32,
    upper: *mut f32,
    lower: *mut f32,
    n: u32,
) {
    let r = bx() * 8 + tx() / 32;
    let n = n as usize;
    if r >= n {
        return;
    }
    unsafe {
        let stats = meta.add(4 * n);
        let act = stats.add(4).cast::<i8>();
        let mut acc = 0i32;
        let mut residual = 0i32;
        let mut i = lane() * 16;
        while i < 2048 {
            let w = q8_weights(codes.add(r * 2048 + i));
            let v = q8_weights(act.add(i));
            let extra = q8_weights(act.add(2048 + i));
            let mut j = 0;
            #[unroll]
            while j < 4 {
                let next: i32;
                ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;",out("=r") next,in("r") w[j],in("r") v[j],in("r") acc,options(register_only));
                acc = next;
                let tail: i32;
                ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;",out("=r") tail,in("r") w[j],in("r") extra[j],in("r") residual,options(register_only));
                residual = tail;
                j += 1;
            }
            i += 512;
        }
        // 2048 * 127^2 fits signed i32. Reduce before rounding to f32.
        let mut offset = 16u32;
        while offset > 0 {
            let other: i32;
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") other,in("r") acc,in("r") offset);
            acc = acc.wrapping_add(other);
            let more: i32;
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") more,in("r") residual,in("r") offset);
            residual = residual.wrapping_add(more);
            offset /= 2;
        }
        if lane() == 0 {
            let center = fm(residual as f32, *stats / 252., acc as f32 * *stats) * *meta.add(2 * r);
            let wide = *stats.add(1) * *meta.add(2 * r + 1);
            let narrow = *stats.add(2) * *meta.add(2 * n + r);
            let radius = wide.min(narrow) + *stats.add(3) * *meta.add(3 * n + r) + 1e-25;
            let ok = radius.is_finite() && center.is_finite() && (*stats.add(3)).is_finite();
            *upper.add(r) = if ok { center + radius } else { f32::INFINITY };
            *lower.add(r) = if ok {
                center - radius
            } else {
                f32::NEG_INFINITY
            };
        }
    }
}

// Single grid over both Q8 matrices. Each warp retains the original
// sixteen-element dot order and shares the same input vector.
#[kernel]
pub unsafe fn delta_qkv_z(
    w: *const i8,
    s: *const u16,
    z: *const i8,
    t: *const u16,
    x: *const f32,
    a: *mut f32,
    b: *mut f32,
    split: u32,
    total: u32,
) {
    let row = bx() * (threads() / 32) + tx() / 32;
    if row >= total as usize {
        return;
    }
    let (weight, scales, out, r) = if row < split as usize {
        (w, s, a, row)
    } else {
        (z, t, b, row - split as usize)
    };
    let mut sum = 0.;
    unsafe {
        let mut i = lane() * 16;
        while i < 2048 {
            let off = r * 2048 + i;
            let words = q8_weights(weight.add(off));
            let mut dot = 0.;
            let mut j = 0;
            #[unroll]
            while j < 4 {
                let ptr = x.add(i + j * 4);
                let (u, v, p, q): (f32, f32, f32, f32);
                ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") u,out("=f") v,out("=f") p,out("=f") q,in("l") ptr);
                let word = words[j];
                dot = fm(word as i8 as f32, u, dot);
                dot = fm((word >> 8) as i8 as f32, v, dot);
                dot = fm((word >> 16) as i8 as f32, p, dot);
                dot = fm((word >> 24) as i8 as f32, q, dot);
                j += 1;
            }
            sum = fm(half(*scales.add(off / 32)), dot, sum);
            i += 512;
        }
        let value = warp::<false>(sum);
        if lane() == 0 {
            *out.add(r) = value;
        }
    }
}

#[kernel]
pub unsafe fn int_pack(w: *const u16, codes: *mut i8, meta: *mut f32, n: u32) {
    let r = bx() * 8 + tx() / 32;
    if r >= n as usize {
        return;
    }
    unsafe {
        let mut peak = 0f32;
        let mut col = lane();
        while col < 2048 {
            let a = f32::from_bits((*w.add(2048 * r + col) as u32) << 16).abs();
            peak = if a.is_finite() {
                peak.max(a)
            } else {
                f32::INFINITY
            };
            col += 32;
        }
        peak = warp::<true>(peak);
        let valid = peak == 0. || (peak >= 1e-20 && peak < 1e10);
        let scale = if valid && peak > 0. { peak / 127. } else { 1. };
        col = lane();
        let mut code_sq = 0f32;
        let mut error = 0f32;
        let mut sq = 0f32;
        while col < 2048 {
            let i = r * 2048 + col;
            let a = f32::from_bits((*w.add(i) as u32) << 16);
            let q: i32;
            let x = if valid { a / scale } else { 0. };
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") x,options(register_only));
            let code = q.clamp(-127, 127) as i8;
            *codes.add(i) = code;
            code_sq = fm(code as f32, code as f32, code_sq);
            let delta = fm(-(code as f32), scale, a).abs();
            error = error.max(delta);
            sq = fm(delta, delta, sq);
            col += 32;
        }
        let code_norm = warp::<false>(code_sq).sqrt() * scale;
        error = warp::<true>(error);
        let l2 = warp::<false>(sq).sqrt();
        if lane() == 0 {
            *meta.add(2 * r) = scale;
            *meta.add(3 * n as usize + r) = code_norm * 1.001;
            *meta.add(2 * n as usize + r) = if valid {
                (l2 + peak * 0.0046) * 1.001
            } else {
                f32::INFINITY
            };
            *meta.add(2 * r + 1) = if valid {
                (error + peak * 0.0001) * 1.001
            } else {
                f32::INFINITY
            };
        }
    }
}
#[device]
unsafe fn lut(ptr: *mut u32) {
    unsafe {
        let mut i = tx();
        while i < 256 {
            let v = i as u32;
            *ptr.add(i) =
                v % 3 | (v / 3 % 3) << 2 | (v / 9 % 3) << 4 | (v / 27 % 3) << 6 | (v / 81 % 3) << 8;
            i += threads();
        }
        thread::sync_threads();
    }
}
#[kernel]
pub unsafe fn p2_stage(
    x: *const f32,
    d: *const u64,
    ids: *const u32,
    out: *mut f32,
    slots: u32,
    rows: u32,
    experts: u32,
    group: u32,
    stride: u32,
    k: u32,
    _bytes: u32,
) {
    // Host restricts block size to an integral divisor of the expert rows.
    static mut TABLE: SharedArray<u32, 256> = SharedArray::UNINIT;
    let input = DynamicSharedArray::<f32>::get();
    let local_block = bx() * (threads() / 32);
    let slot = local_block / rows as usize;
    if slot >= slots as usize {
        return;
    }
    unsafe {
        let table = SharedArray::as_raw_mut_ptr(&raw mut TABLE);
        let mut j = tx();
        while j < k as usize {
            *input.add(j) = *x.add((slot / group as usize) * stride as usize + j);
            j += threads();
        }
        lut(table);
        let id = *ids.add(slot);
        let local = local_block % rows as usize + tx() / 32;
        if id >= experts {
            if lane() == 0 {
                *out.add(slot * rows as usize + local) = f32::NAN;
            }
            return;
        }
        let row = id as usize * rows as usize + local;
        let tiles = k as usize / 256;
        let w = (*d as *const u32).add(row * tiles * 26);
        let scales = (*d.add(1) as *const u16).add(row * tiles * 4);
        let mut sum = 0.;
        let mut i = lane();
        while i < tiles * 26 {
            let plane = i / 13;
            let word = i % 13;
            let code: u32;
            let ptr = w.add(i);
            ptx_asm!("ld.global.cs.u32 %0, [%1];",out("=r") code,in("l") ptr);
            let offset = (plane / 2) * 256 + word * 20;
            let mut digits = [0u32; 4];
            let mut b = 0;
            #[unroll]
            while b < 4 {
                digits[b] = *table.add(((code >> (8 * b)) & 255) as usize);
                b += 1;
            }
            let mut lo = 0.;
            let mut hi = 0.;
            let mut j = 0;
            #[unroll]
            while j < 20 {
                let digit = (digits[j / 5] >> (2 * (j % 5))) & 3;
                let v = if word == 12 && j >= 16 {
                    0.
                } else {
                    *input.add(offset + j)
                };
                let trit = f32::from_bits(0x4b000000 | digit) - 8388609.;
                if j < 8 {
                    lo = fm(trit, v, lo);
                } else {
                    hi = fm(trit, v, hi);
                }
                j += 1;
            }
            let a = half(*scales.add(plane * 2));
            let b = half(*scales.add(plane * 2 + 1));
            sum = fm(if word <= 6 { a } else { b }, lo, sum);
            sum = fm(if word <= 5 { a } else { b }, hi, sum);
            i += 32;
        }
        let dot = warp::<false>(sum);
        if lane() == 0 {
            *out.add(slot * rows as usize + local) = dot;
        }
    }
}
