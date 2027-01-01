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
    let kv = kv & 0x1fffffff;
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
                    store_v4(vc, dst, *v.add(kv_at));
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
    let n_kv = (n_kv.unsigned_abs() & 0x3fffffff) as usize;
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
            for j in 0..count {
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
            }
            *out.add(base + i) = v * f;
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
