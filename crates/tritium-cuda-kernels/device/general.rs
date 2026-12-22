// General decode ABI. The host validates dimensions, capacities and control
// buffers before capture. All pointer offsets use device-width arithmetic.
// Except for the explicitly fused tree tier, preserve separate FP32 products
// and sums. The numerical reference uses double exp rounded once to float.
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, ptx_asm, thread};

#[device]
fn tid() -> usize {
    thread::threadIdx_x() as usize
}
#[device]
fn block() -> usize {
    thread::blockIdx_x() as usize
}
#[device]
fn threads() -> usize {
    thread::blockDim_x() as usize
}
#[device]
fn index() -> usize {
    block() * threads() + tid()
}
#[device]
fn exp(x: f32) -> f32 {
    (x as f64).exp() as f32
}
#[device]
fn fm(a: f32, b: f32, c: f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") v,in("f") a,in("f") b,in("f") c,options(register_only));
    }
    v
}
#[device]
fn broadcast(x: f32, lane: u32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") v,in("f") x,in("r") lane);
    }
    v
}
#[device]
fn warp_sum(mut x: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        let v: f32;
        unsafe {
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") v,in("f") x,in("r") off);
        }
        x += v;
        off /= 2;
    }
    x
}
#[device]
fn butterfly<const MAX: bool>(mut x: f32) -> f32 {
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

// Storage format is fixed by each exported entry, never by device data.
// 0 = float, 1 = half, 2 = signed codes with 64-element scale groups.
#[device]
unsafe fn load<const FORMAT: u32>(p: *const u8, i: usize, sc: *const f32) -> f32 {
    unsafe {
        if FORMAT == 0 {
            *p.cast::<f32>().add(i)
        } else if FORMAT == 1 {
            let h = *p.cast::<u16>().add(i);
            let v: f32;
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") v,in("h") h,options(register_only));
            v
        } else {
            *p.cast::<i8>().add(i) as f32 * *sc.add(i / 64)
        }
    }
}
#[device]
unsafe fn store<const HALF: bool>(p: *mut u8, i: usize, x: f32) {
    unsafe {
        if HALF {
            let v: u16;
            ptx_asm!("cvt.rn.f16.f32 %0, %1;",out("=h") v,in("f") x,options(register_only));
            *p.cast::<u16>().add(i) = v;
        } else {
            *p.cast::<f32>().add(i) = x;
        }
    }
}

// The 256 partial sums and their tree order are part of the RMS contract.
// A second pass recomputes the normalized values without dynamic shared memory.
#[device]
unsafe fn activation<const GATE: bool>(x: *const f32, n: usize, i: usize) -> f32 {
    unsafe {
        let a = *x.add(i);
        if GATE {
            let r = a.max(0.);
            r * r * *x.add(n + i)
        } else {
            a
        }
    }
}
#[device]
unsafe fn transform<const RMS: bool, const GATE: bool, const QUANT: bool, const BYTE: bool>(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: usize,
    out: *mut u8,
    scale: *mut f32,
) {
    static mut TMP: SharedArray<f32, 1024> = SharedArray::UNINIT;
    unsafe {
        let p = SharedArray::as_raw_mut_ptr(&raw mut TMP);
        let t = tid();
        let mut inv = 1.;
        if RMS {
            if t < 256 {
                let mut sum = 0.;
                let mut i = t;
                while i < n {
                    let a = activation::<GATE>(x, n, i);
                    sum += a * a;
                    i += 256;
                }
                *p.add(t) = sum;
            }
            thread::sync_threads();
            let mut off = 128;
            while off > 0 {
                if t < off {
                    *p.add(t) += *p.add(t + off);
                }
                thread::sync_threads();
                off /= 2;
            }
            inv = 1. / (*p / n as f32 + eps).sqrt();
            thread::sync_threads();
        }
        let mut factor = 1.;
        if QUANT {
            let mut mx = 0.0f32;
            let mut i = t;
            while i < n {
                let mut v = activation::<GATE>(x, n, i);
                if RMS {
                    v = v * inv * *w.add(i);
                }
                mx = mx.max(v.abs());
                i += threads();
            }
            *p.add(t) = mx;
            thread::sync_threads();
            let mut off = threads() / 2;
            while off > 0 {
                if t < off {
                    *p.add(t) = (*p.add(t)).max(*p.add(t + off));
                }
                thread::sync_threads();
                off /= 2;
            }
            if t == 0 {
                *scale = *p / 127.;
            }
            factor = if *p == 0. { 0. } else { 127. / *p };
        }
        let mut i = t;
        while i < n {
            let mut v = activation::<GATE>(x, n, i);
            if RMS {
                v = v * inv * *w.add(i);
            }
            if QUANT {
                let z = v * factor;
                ptx_asm!("cvt.rni.f32.f32 %0, %1;",out("=f") v,in("f") z,options(register_only));
                v = if factor == 0. {
                    0.
                } else {
                    v.max(-128.).min(127.)
                };
            }
            if BYTE {
                *out.cast::<i8>().add(i) = v as i8;
            } else {
                *out.cast::<f32>().add(i) = v;
            }
            i += threads();
        }
    }
}
#[device]
unsafe fn rotate<const HALF: bool>(
    src: *const f32,
    dst: *mut u8,
    cos: *const f32,
    sin: *const f32,
    pos: usize,
    width: usize,
    i: usize,
) {
    unsafe {
        let half = width / 2;
        let j = i % half;
        let a = i / half * width + j;
        let x = *src.add(a);
        let y = *src.add(a + half);
        let c = *cos.add(pos * half + j);
        let s = *sin.add(pos * half + j);
        store::<HALF>(dst, a, x * c - y * s);
        store::<HALF>(dst, a + half, y * c + x * s);
    }
}
#[device]
unsafe fn rope_cache<const HALF: bool>(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    keys: *mut u8,
    values: *mut u8,
    cos: *const f32,
    sin: *const f32,
    ctrl: *const i32,
    nh: usize,
    nkv: usize,
    dim: usize,
    width: usize,
) {
    unsafe {
        let i = index();
        let start = nh * (dim / 2);
        let end = start + nkv * (dim / 2);
        let row = *ctrl.add(2) as usize * width;
        let pos = *ctrl.add(1) as usize;
        if i < start {
            rotate::<false>(q, q.cast(), cos, sin, pos, dim, i);
        } else if i < end {
            rotate::<HALF>(
                k,
                keys.add(row * if HALF { 2 } else { 4 }),
                cos,
                sin,
                pos,
                dim,
                i - start,
            );
        } else if i < end + width {
            store::<HALF>(values, row + i - end, *v.add(i - end));
        }
    }
}
// One thread owns a complete group, including its scale. This removes
// the order dependence of atomic accumulation for ternary cache rows.
#[device]
unsafe fn pack_cache<const TERNARY: bool>(x: *const f32, dst: *mut i8, sc: *mut f32, width: usize) {
    unsafe {
        let mut base = tid() * 64;
        while base < width {
            let mut a = 0.0f32;
            let mut j = 0;
            while j < 64 {
                let v = (*x.add(base + j)).abs();
                a = if TERNARY { a + v } else { a.max(v) };
                j += 1;
            }
            let level = if TERNARY { 1.5 * (a / 64.) } else { a };
            let scale = level / 127.;
            *sc.add(base / 64) = scale;
            j = 0;
            while j < 64 {
                let xj = *x.add(base + j);
                *dst.add(base + j) = if level == 0. {
                    0
                } else if TERNARY {
                    if xj.abs() > level * 0.5 {
                        if xj > 0. { 127 } else { -127 }
                    } else {
                        0
                    }
                } else {
                    (xj / scale).round().max(-127.).min(127.) as i8
                };
                j += 1;
            }
            base += threads() * 64;
        }
    }
}
#[device]
unsafe fn physical(table: *const i32, base: usize, logical: usize) -> usize {
    if table.is_null() {
        base + logical
    } else {
        unsafe { *table.add(base + (logical >> 8)) as usize * 256 + (logical & 255) }
    }
}
#[device]
unsafe fn slot(table: *const i32, base: usize, anc: *const i32, prefix: usize, j: usize) -> usize {
    unsafe {
        physical(
            table,
            base,
            if j < prefix {
                j
            } else {
                *anc.add(j - prefix) as usize
            },
        )
    }
}
#[device]
unsafe fn softmax(row: *mut f32, n: usize) {
    unsafe {
        let mut mx = f32::NEG_INFINITY;
        let mut j = 0;
        while j < n {
            mx = mx.max(*row.add(j));
            j += 1;
        }
        let mut sum = 0.;
        j = 0;
        while j < n {
            let e = exp(*row.add(j) - mx);
            *row.add(j) = e;
            sum += e;
            j += 1;
        }
        let inv = 1. / sum;
        j = 0;
        while j < n {
            *row.add(j) *= inv;
            j += 1;
        }
    }
}
#[device]
unsafe fn dot<const FORMAT: u32, const FUSED: bool>(
    q: *const f32,
    k: *const u8,
    scales: *const f32,
    base: usize,
    dim: usize,
) -> f32 {
    unsafe {
        let mut d = 0;
        let mut sum = 0.;
        while d < dim {
            let x = *q.add(d);
            let y = load::<FORMAT>(k, base + d, scales);
            sum = if FUSED { fm(x, y, sum) } else { sum + x * y };
            d += 1;
        }
        sum
    }
}
#[device]
unsafe fn weighted<const FORMAT: u32>(
    v: *const u8,
    scales: *const f32,
    out: *mut f32,
    scores: *const f32,
    count: usize,
    kv: usize,
    stride: usize,
    dim: usize,
    anc: *const i32,
    prefix: usize,
    table: *const i32,
    base: usize,
    first: usize,
    step: usize,
) {
    unsafe {
        let mut d = first;
        while d < dim {
            let mut sum = 0.;
            let mut j = 0;
            while j < count {
                let prob = *scores.add(j);
                if prob != 0. {
                    let pos = slot(table, base, anc, prefix, j);
                    sum += prob * load::<FORMAT>(v, pos * stride + kv * dim + d, scales);
                }
                j += 1;
            }
            *out.add(d) = sum;
            d += step;
        }
    }
}

// Exact attention uses one ascending multiply/add chain per component.
// A warp or CTA shares scratch; eager launches own a private global row.
#[device]
unsafe fn attention<const FORMAT: u32, const TEAM: u32>(
    q: *const f32,
    k: *const u8,
    v: *const u8,
    out: *mut f32,
    sc: *mut f32,
    ks: *const f32,
    vs: *const f32,
    rh: usize,
    nh: usize,
    nkv: usize,
    dim: usize,
    scale: f32,
    count: usize,
    anc: *const i32,
    prefix: usize,
) {
    unsafe {
        let kv = rh % nh / (nh / nkv);
        let lane = if TEAM == 0 {
            0
        } else if TEAM == 1 {
            tid() % 32
        } else {
            tid()
        };
        let stride = if TEAM == 0 {
            1
        } else if TEAM == 1 {
            32
        } else {
            threads()
        };
        let mut j = lane;
        while j < count {
            let pos = slot(core::ptr::null(), 0, anc, prefix, j);
            *sc.add(j) =
                dot::<FORMAT, false>(q.add(rh * dim), k, ks, (pos * nkv + kv) * dim, dim) * scale;
            j += stride;
        }
        if TEAM == 1 {
            cuda_device::warp::sync_mask(u32::MAX);
        } else if TEAM == 2 {
            thread::sync_threads();
        }
        if lane == 0 {
            softmax(sc, count);
        }
        if TEAM == 1 {
            cuda_device::warp::sync_mask(u32::MAX);
        } else if TEAM == 2 {
            thread::sync_threads();
        }
        weighted::<FORMAT>(
            v,
            vs,
            out.add(rh * dim),
            sc,
            count,
            kv,
            nkv * dim,
            dim,
            anc,
            prefix,
            core::ptr::null(),
            0,
            lane,
            stride,
        );
    }
}

#[device]
unsafe fn score_chunk<const FORMAT: u32>(
    q: *const f32,
    k: *const u8,
    ks: *const f32,
    sc: *mut f32,
    count: usize,
    kv: usize,
    nkv: usize,
    dim: usize,
    scale: f32,
    anc: *const i32,
    prefix: usize,
    table: *const i32,
    base: usize,
) {
    unsafe {
        let start = thread::blockIdx_y() as usize * 128;
        let mut j = start + tid();
        while j < count.min(start + 128) {
            let pos = slot(table, base, anc, prefix, j);
            *sc.add(j) = dot::<FORMAT, false>(q, k, ks, (pos * nkv + kv) * dim, dim) * scale;
            j += threads();
        }
    }
}

#[device]
unsafe fn reduce_scores<const FORMAT: u32>(
    v: *const u8,
    vs: *const f32,
    out: *mut f32,
    scores: *const f32,
    count: usize,
    kv: usize,
    nkv: usize,
    dim: usize,
    anc: *const i32,
    prefix: usize,
    table: *const i32,
    base: usize,
) {
    unsafe {
        let sc = DynamicSharedArray::<f32>::get();
        let mut j = tid();
        while j < count {
            *sc.add(j) = *scores.add(j);
            j += threads();
        }
        thread::sync_threads();
        if tid() == 0 {
            softmax(sc, count);
        }
        thread::sync_threads();
        weighted::<FORMAT>(
            v,
            vs,
            out,
            sc,
            count,
            kv,
            nkv * dim,
            dim,
            anc,
            prefix,
            table,
            base,
            tid(),
            threads(),
        );
    }
}

// One warp per split. Empty chunks (including inactive rows) publish
// the softmax identity and never look up a physical page.
#[device]
unsafe fn partial<const FORMAT: u32>(
    q: *const f32,
    k: *const u8,
    v: *const u8,
    partials: *mut f32,
    positions: *const i32,
    table: *const i32,
    pitch: usize,
    nh: usize,
    nkv: usize,
    dim: usize,
    scale: f32,
    n: usize,
    splits: usize,
    chunk: usize,
) {
    let warp = index() / 32;
    let lane = tid() % 32;
    let rh = warp / splits;
    let row = rh / nh;
    if row >= n {
        return;
    }
    unsafe {
        let limit = (*positions.add(row) + 1) as usize;
        let mut j = warp % splits * chunk;
        let end = (j + chunk).min(limit);
        let kv = rh % nh / (nh / nkv);
        let mut acc = [0.0f32; 8];
        let mut mx = f32::NEG_INFINITY;
        let mut sum = 0.;
        while j < end {
            let pos = physical(table, row * pitch, j);
            let offset = (pos * nkv + kv) * dim;
            let mut d = lane;
            let mut prod = 0.;
            while d < dim {
                prod += *q.add(rh * dim + d) * load::<FORMAT>(k, offset + d, core::ptr::null());
                d += 32;
            }
            let score = broadcast(warp_sum(prod), 0) * scale;
            let next = mx.max(score);
            let corr = exp(mx - next);
            let prob = exp(score - next);
            sum = sum * corr + prob;
            d = lane;
            while d < dim {
                acc[d / 32] =
                    acc[d / 32] * corr + prob * load::<FORMAT>(v, offset + d, core::ptr::null());
                d += 32;
            }
            mx = next;
            j += 1;
        }
        let dst = partials.add(warp * (dim + 2));
        let mut d = lane;
        while d < dim {
            *dst.add(d) = acc[d / 32];
            d += 32;
        }
        if lane == 0 {
            *dst.add(dim) = mx;
            *dst.add(dim + 1) = sum;
        }
    }
}

#[device]
unsafe fn combine(parts: *const f32, out: *mut f32, dim: usize, splits: usize) {
    unsafe {
        let mut mx = f32::NEG_INFINITY;
        let mut s = 0;
        while s < splits {
            mx = mx.max(*parts.add(s * (dim + 2) + dim));
            s += 1;
        }
        let mut sum = 0.;
        s = 0;
        while s < splits {
            let p = parts.add(s * (dim + 2));
            let m = *p.add(dim);
            if m != f32::NEG_INFINITY {
                sum += *p.add(dim + 1) * exp(m - mx);
            }
            s += 1;
        }
        let inv = if sum == 0. { 0. } else { 1. / sum };
        let mut d = tid() % 32;
        while d < dim {
            let mut a = 0.;
            s = 0;
            while s < splits {
                let p = parts.add(s * (dim + 2));
                let m = *p.add(dim);
                if m != f32::NEG_INFINITY {
                    a += exp(m - mx) * *p.add(d);
                }
                s += 1;
            }
            *out.add(d) = if sum == 0. { 0. } else { a * inv };
            d += 32;
        }
    }
}

// Fused tree attention keeps the original eight-warp partition and FMA
// order. In the node-batched case each warp owns a different node and
// writes its 512-token slice for the independent combine launch.
#[device]
unsafe fn flash<const FORMAT: u32, const NODES: bool>(
    q: *const f32,
    k: *const u8,
    v: *const u8,
    out: *mut f32,
    anc: *const i32,
    counts: *const i32,
    ctrl: *const i32,
    table: *const i32,
    nh: usize,
    nkv: usize,
    dim: usize,
    scale: f32,
    max_anc: usize,
    m: usize,
    slices: usize,
) {
    static mut PART: SharedArray<f32, 1040> = SharedArray::UNINIT;
    unsafe {
        let warp = tid() / 32;
        let lane = tid() % 32;
        let row = if NODES { warp } else { block() / nh };
        let head = if NODES {
            block() / slices
        } else {
            block() % nh
        };
        if row >= m {
            return;
        }
        let rh = row * nh + head;
        let kv = head / (nh / nkv);
        let slice = block() % slices;
        let prefix = *ctrl as usize;
        let base = *ctrl.add(2) as usize;
        let mut mx = f32::NEG_INFINITY;
        let mut sum = 0.;
        let mut acc = [0.0f32; 4];
        if !NODES || row < *ctrl.add(1) as usize {
            let path = anc.add(row * max_anc);
            let depth = *counts.add(row) as usize;
            let mut phase = 0;
            while phase < if NODES && slice == 0 { 2 } else { 1 } {
                let mut at = if !NODES {
                    warp * 32
                } else if phase == 0 {
                    slice * 512
                } else {
                    prefix
                };
                let end = if NODES && phase == 0 {
                    prefix.min(at + 512)
                } else {
                    prefix + depth
                };
                while at < end {
                    let len = 32.min(end - at);
                    let score = if lane < len {
                        let pos = slot(table, base, path, prefix, at + lane);
                        dot::<FORMAT, true>(
                            q.add(rh * dim),
                            k,
                            core::ptr::null(),
                            (pos * nkv + kv) * dim,
                            dim,
                        ) * scale
                    } else {
                        f32::NEG_INFINITY
                    };
                    let next = mx.max(butterfly::<true>(score));
                    if next != mx {
                        let c = exp(mx - next);
                        sum *= c;
                        let mut d = 0;
                        while d < 4 {
                            acc[d] *= c;
                            d += 1;
                        }
                        mx = next;
                    }
                    let prob = if lane < len { exp(score - mx) } else { 0. };
                    sum += butterfly::<false>(prob);
                    let mut j = 0;
                    while j < len {
                        let prob = broadcast(prob, j as u32);
                        if lane * 4 < dim {
                            let pos = slot(table, base, path, prefix, at + j);
                            let first = (pos * nkv + kv) * dim + lane * 4;
                            let mut d = 0;
                            while d < 4 {
                                acc[d] = fm(
                                    prob,
                                    load::<FORMAT>(v, first + d, core::ptr::null()),
                                    acc[d],
                                );
                                d += 1;
                            }
                        }
                        j += 1;
                    }
                    at += if NODES { 32 } else { 256 };
                }
                phase += 1;
            }
        }
        let shared = SharedArray::as_raw_mut_ptr(&raw mut PART);
        let dst = if NODES {
            out.add((rh * slices + slice) * (dim + 2))
        } else {
            shared.add(warp * 130)
        };
        if lane * 4 < dim {
            let mut d = 0;
            while d < 4 {
                *dst.add(lane * 4 + d) = acc[d];
                d += 1;
            }
        }
        if lane == 0 {
            *dst.add(dim) = mx;
            *dst.add(dim + 1) = sum;
        }
        if !NODES {
            thread::sync_threads();
            if warp == 0 && lane * 4 < dim {
                let mut peak = f32::NEG_INFINITY;
                let mut i = 0;
                while i < 8 {
                    peak = peak.max(*shared.add(i * 130 + dim));
                    i += 1;
                }
                let mut denom = 0.;
                let mut result = [0.0f32; 4];
                i = 0;
                while i < 8 {
                    let p = shared.add(i * 130);
                    let c = exp(*p.add(dim) - peak);
                    denom = fm(c, *p.add(dim + 1), denom);
                    let mut d = 0;
                    while d < 4 {
                        result[d] = fm(c, *p.add(lane * 4 + d), result[d]);
                        d += 1;
                    }
                    i += 1;
                }
                let inv = 1. / denom;
                let mut d = 0;
                while d < 4 {
                    *out.add(rh * dim + lane * 4 + d) = result[d] * inv;
                    d += 1;
                }
            }
        }
    }
}
// Launch adapters preserve the flat host ABI across storage and addressing variants.
#[kernel]
pub unsafe fn rmsnorm_f32(x: *const f32, w: *const f32, eps: f32, n: i32, out: *mut f32) {
    let n = n as usize;
    unsafe {
        let r = block();
        transform::<true, false, false, false>(
            x.add(r * n),
            w,
            eps,
            n,
            out.add(r * n).cast(),
            core::ptr::null_mut(),
        );
    }
}
#[kernel]
pub unsafe fn rmsnorm_shared_f32(x: *const f32, w: *const f32, eps: f32, n: i32, out: *mut f32) {
    let n = n as usize;
    unsafe {
        let r = block();
        transform::<true, false, false, false>(
            x.add(r * n),
            w,
            eps,
            n,
            out.add(r * n).cast(),
            core::ptr::null_mut(),
        );
    }
}
#[kernel]
pub unsafe fn rmsnorm_quant_f32(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    q_out: *mut f32,
    act_scale: *mut f32,
) {
    let n = n as usize;
    unsafe {
        let r = block();
        transform::<true, false, true, false>(
            x.add(r * n),
            w,
            eps,
            n,
            q_out.add(r * n).cast(),
            act_scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn rope_apply_f32(
    x: *mut f32,
    cos_t: *const f32,
    sin_t: *const f32,
    n_head: i32,
    head_dim: i32,
) {
    let n_head = n_head as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let i = index();
        let per = n_head * (head_dim / 2);
        if i < per * 1 {
            rotate::<false>(x, x.cast(), cos_t, sin_t, 0, head_dim, i);
        }
    }
}
#[kernel]
pub unsafe fn softmax_f32(x: *mut f32, row_len: i32, rows: i32) {
    let row_len = row_len as usize;
    let rows = rows as usize;
    unsafe {
        let i = index();
        if i < rows {
            softmax(x.add(i * row_len), row_len);
        }
    }
}
#[kernel]
pub unsafe fn residual_add_f32(x: *mut f32, y: *const f32, n: i32) {
    let n = n as usize;
    unsafe {
        let i = index();
        if i < n {
            *x.add(i) += *y.add(i);
        }
    }
}
#[kernel]
pub unsafe fn embedding_gather_f32(table: *const f32, tok: i32, n_embd: i32, out: *mut f32) {
    let tok = tok as usize;
    let n_embd = n_embd as usize;
    unsafe {
        let i = index();
        if i < n_embd * 1 {
            *out.add(i) = *table.add((tok) * n_embd + i % n_embd);
        }
    }
}
#[kernel]
pub unsafe fn lm_head_f32(
    h: *const f32,
    embd: *const f32,
    n_embd: i32,
    vocab: i32,
    logits: *mut f32,
) {
    let n_embd = n_embd as usize;
    let vocab = vocab as usize;
    unsafe {
        let i = index();
        if i < vocab {
            *logits.add(i) = dot::<0, false>(h, embd.cast(), core::ptr::null(), i * n_embd, n_embd);
        }
    }
}
#[kernel]
pub unsafe fn gqa_attention_decode_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scores: *mut f32,
    ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    limit: i32,
) {
    let ctx = ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = index();
        if rh >= n_head {
            return;
        }
        let count = ctx.min((limit + 1).max(0) as usize);
        let sc = scores.add(rh * ctx);
        let mut j = count;
        while j < ctx {
            *sc.add(j) = 0.;
            j += 1;
        }
        attention::<0, 0>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn act_quant_tiled_f32(act: *const f32, k: i32, q_out: *mut f32, act_scale: *mut f32) {
    let k = k as usize;
    unsafe {
        let r = block();
        transform::<false, false, true, false>(
            act.add(r * k),
            core::ptr::null(),
            0.,
            k,
            q_out.add(r * k).cast(),
            act_scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn rmsnorm_quant_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    q: *mut i8,
    scale: *mut f32,
) {
    let n = n as usize;
    unsafe {
        let r = block();
        transform::<true, false, true, true>(
            x.add(r * n),
            w,
            eps,
            n,
            q.add(r * n).cast(),
            scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn gate_norm_quant_i8(
    gate_up: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    q: *mut i8,
    scale: *mut f32,
) {
    let n = n as usize;
    unsafe {
        let r = block();
        transform::<true, true, true, true>(
            gate_up.add(r * n),
            w,
            eps,
            n,
            q.add(r * n).cast(),
            scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn act_quant_tiled_i8(act: *const f32, k: i32, q_out: *mut i8, act_scale: *mut f32) {
    let k = k as usize;
    unsafe {
        let r = block();
        transform::<false, false, true, true>(
            act.add(r * k),
            core::ptr::null(),
            0.,
            k,
            q_out.add(r * k).cast(),
            act_scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn act_quant_batch_i8(
    act: *const f32,
    k: i32,
    m: i32,
    q_out: *mut i8,
    act_scale: *mut f32,
) {
    let k = k as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m {
            return;
        }
        transform::<false, false, true, true>(
            act.add(r * k),
            core::ptr::null(),
            0.,
            k,
            q_out.add(r * k).cast(),
            act_scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn scale_mul_f32(out: *mut f32, s: *const f32, n: i32) {
    let n = n as usize;
    unsafe {
        let i = index();
        if i < n {
            *out.add(i) *= *s;
        }
    }
}
#[kernel]
pub unsafe fn relu2_gate_f32(gate: *mut f32, up: *const f32, n: i32) {
    let n = n as usize;
    unsafe {
        let i = index();
        if i < n {
            let a = (*gate.add(i)).max(0.);
            *gate.add(i) = a * a * *up.add(i);
        }
    }
}
#[kernel]
pub unsafe fn embedding_gather_f32_g(
    table: *const f32,
    ctrl: *const i32,
    n_embd: i32,
    out: *mut f32,
) {
    let n_embd = n_embd as usize;
    unsafe {
        let i = index();
        if i < n_embd * 1 {
            *out.add(i) = *table.add((*ctrl as usize) * n_embd + i % n_embd);
        }
    }
}
#[kernel]
pub unsafe fn rope_apply_f32_g(
    x: *mut f32,
    cos_table: *const f32,
    sin_table: *const f32,
    ctrl: *const i32,
    n_head: i32,
    head_dim: i32,
) {
    let n_head = n_head as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let i = index();
        let per = n_head * (head_dim / 2);
        if i < per * 1 {
            rotate::<false>(
                x,
                x.cast(),
                cos_table,
                sin_table,
                *ctrl.add(1) as usize,
                head_dim,
                i,
            );
        }
    }
}
#[kernel]
pub unsafe fn kv_append_f32(src: *const f32, kv_base: *mut f32, ctrl: *const i32, kv_width: i32) {
    let kv_width = kv_width as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= 1 {
            return;
        }
        let dst = *ctrl.add(2) as usize;
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn rope_kv_fused_g(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    kv_k_base: *mut f32,
    kv_v_base: *mut f32,
    cos_table: *const f32,
    sin_table: *const f32,
    ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    kv_width: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let kv_width = kv_width as usize;
    unsafe {
        rope_cache::<false>(
            q,
            k,
            v,
            kv_k_base.cast(),
            kv_v_base.cast(),
            cos_table,
            sin_table,
            ctrl,
            n_head,
            n_head_kv,
            head_dim,
            kv_width,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_decode_f32_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scores: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = index();
        if rh >= n_head {
            return;
        }
        let count = *ctrl.add(2) as usize + 1;
        let sc = scores.add(rh * max_ctx);
        attention::<0, 0>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_decode_warp_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    _scores: *mut f32,
    ctrl: *const i32,
    _max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        if rh >= n_head {
            return;
        }
        let count = *ctrl.add(2) as usize + 1;
        let sc = DynamicSharedArray::<f32>::get();
        attention::<0, 2>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_scores_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r != 0 {
            return;
        }
        let prefix = *ctrl.add(2) as usize + 1;
        let base = 0;
        let path = core::ptr::null();
        let count = prefix;
        let sc = scores.add(rh * max_ctx);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<0>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_reduce_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r != 0 {
            return;
        }
        let prefix = *ctrl.add(2) as usize + 1;
        let base = 0;
        let path = core::ptr::null();
        let count = prefix;
        let sc = scores.add(rh * max_ctx);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<0>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let prefix = prefix_len;
        let base = 0;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * ctx_max);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<0>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let prefix = prefix_len;
        let base = 0;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * ctx_max);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<0>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_tree_g(
    src: *const f32,
    kv_base: *mut f32,
    tree_ctrl: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let dst = physical(
            core::ptr::null(),
            *tree_ctrl.add(2) as usize,
            *tree_ctrl as usize + r,
        );
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_ctrl_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<0>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_ctrl_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<0>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_ctrl_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = tree_ctrl;
        if r >= *ctrl.add(1) as usize {
            return;
        }
        flash::<0, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            core::ptr::null(),
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_nb_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    partials: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
    n_slice: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    let n_slice = n_slice as usize;
    unsafe {
        let ctrl = tree_ctrl;
        flash::<0, true>(
            q,
            k.cast(),
            v.cast(),
            partials,
            anc,
            n_anc,
            ctrl,
            core::ptr::null(),
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            n_slice,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_nb_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    partials: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
    n_slice: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    let n_slice = n_slice as usize;
    unsafe {
        let ctrl = tree_ctrl;
        flash::<1, true>(
            q,
            k.cast(),
            v.cast(),
            partials,
            anc,
            n_anc,
            ctrl,
            core::ptr::null(),
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            n_slice,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_h(src: *const f32, kv_base: *mut u16, ctrl: *const i32, kv_width: i32) {
    let kv_width = kv_width as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= 1 {
            return;
        }
        let dst = *ctrl.add(2) as usize;
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_batch_h(
    src: *const f32,
    kv_base: *mut u16,
    cache_len: i32,
    kv_width: i32,
    m: i32,
) {
    let cache_len = cache_len as usize;
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let dst = cache_len + r;
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn rope_kv_fused_h(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    kv_k_base: *mut u16,
    kv_v_base: *mut u16,
    cos_table: *const f32,
    sin_table: *const f32,
    ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    kv_width: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let kv_width = kv_width as usize;
    unsafe {
        rope_cache::<true>(
            q,
            k,
            v,
            kv_k_base.cast(),
            kv_v_base.cast(),
            cos_table,
            sin_table,
            ctrl,
            n_head,
            n_head_kv,
            head_dim,
            kv_width,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_scores_h(
    q: *const f32,
    k: *const u16,
    scores: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r != 0 {
            return;
        }
        let prefix = *ctrl.add(2) as usize + 1;
        let base = 0;
        let path = core::ptr::null();
        let count = prefix;
        let sc = scores.add(rh * max_ctx);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<1>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_reduce_h(
    v: *const u16,
    scores: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r != 0 {
            return;
        }
        let prefix = *ctrl.add(2) as usize + 1;
        let base = 0;
        let path = core::ptr::null();
        let count = prefix;
        let sc = scores.add(rh * max_ctx);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<1>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    scores: *mut f32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        let rh = index() / 32;
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let sc = scores.add(rh * ctx_max);
        let count = causal_offset + r + 1;
        attention::<1, 1>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_v2_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        static mut ROW: SharedArray<f32, 3584> = SharedArray::UNINIT;
        let r = thread::blockIdx_y() as usize;
        let rh = r * n_head + block();
        if r >= m || block() >= n_head {
            return;
        }
        let sc = SharedArray::as_raw_mut_ptr(&raw mut ROW);
        let count = causal_offset + r + 1;
        attention::<1, 2>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_v3_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    scores: *mut f32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        let r = thread::blockIdx_y() as usize * 8 + tid() / 32;
        if r >= m || block() >= n_head {
            return;
        }
        let rh = r * n_head + block();
        let sc = scores.add(rh * ctx_max);
        let count = causal_offset + r + 1;
        attention::<1, 1>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_h(
    q: *const f32,
    k: *const u16,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let prefix = prefix_len;
        let base = 0;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * ctx_max);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<1>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_h(
    v: *const u16,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let prefix = prefix_len;
        let base = 0;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * ctx_max);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<1>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_tree_h(
    src: *const f32,
    kv_base: *mut u16,
    tree_ctrl: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let dst = physical(
            core::ptr::null(),
            *tree_ctrl.add(2) as usize,
            *tree_ctrl as usize + r,
        );
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_ctrl_h(
    q: *const f32,
    k: *const u16,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<1>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_ctrl_h(
    v: *const u16,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<1>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_ctrl_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = tree_ctrl;
        if r >= *ctrl.add(1) as usize {
            return;
        }
        flash::<1, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            core::ptr::null(),
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_t2(
    src: *const f32,
    kv_base: *mut i8,
    ctrl: *const i32,
    kv_width: i32,
    scales: *mut f32,
) {
    let kv_width = kv_width as usize;
    unsafe {
        let r = 0;
        let pos = *ctrl.add(2) as usize;
        pack_cache::<true>(
            src.add(r * kv_width),
            kv_base.add(pos * kv_width),
            scales.add(pos * kv_width / 64),
            kv_width,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_batch_t2(
    src: *const f32,
    kv_base: *mut i8,
    cache_len: i32,
    kv_width: i32,
    m: i32,
    scales: *mut f32,
) {
    let cache_len = cache_len as usize;
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m {
            return;
        }
        let pos = cache_len + r;
        pack_cache::<true>(
            src.add(r * kv_width),
            kv_base.add(pos * kv_width),
            scales.add(pos * kv_width / 64),
            kv_width,
        );
    }
}
#[kernel]
pub unsafe fn rope_kv_fused_t2(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    kv_k_base: *mut i8,
    kv_v_base: *mut i8,
    cos_table: *const f32,
    sin_table: *const f32,
    ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    kv_width: i32,
    k_scales: *mut f32,
    v_scales: *mut f32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let kv_width = kv_width as usize;
    unsafe {
        let pos = *ctrl.add(1) as usize;
        let mut i = tid();
        if block() == 0 {
            while i < n_head * (head_dim / 2) {
                rotate::<false>(q, q.cast(), cos_table, sin_table, pos, head_dim, i);
                i += threads();
            }
            return;
        }
        let tmp = DynamicSharedArray::<f32>::get();
        while i < n_head_kv * (head_dim / 2) {
            rotate::<false>(k, tmp.cast(), cos_table, sin_table, pos, head_dim, i);
            i += threads();
        }
        thread::sync_threads();
        let off = *ctrl.add(2) as usize * kv_width;
        pack_cache::<true>(tmp, kv_k_base.add(off), k_scales.add(off / 64), kv_width);
        pack_cache::<true>(v, kv_v_base.add(off), v_scales.add(off / 64), kv_width);
    }
}
#[kernel]
pub unsafe fn kv_append_q8(
    src: *const f32,
    kv_base: *mut i8,
    ctrl: *const i32,
    kv_width: i32,
    scales: *mut f32,
) {
    let kv_width = kv_width as usize;
    unsafe {
        let r = 0;
        let pos = *ctrl.add(2) as usize;
        pack_cache::<false>(
            src.add(r * kv_width),
            kv_base.add(pos * kv_width),
            scales.add(pos * kv_width / 64),
            kv_width,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_batch_q8(
    src: *const f32,
    kv_base: *mut i8,
    cache_len: i32,
    kv_width: i32,
    m: i32,
    scales: *mut f32,
) {
    let cache_len = cache_len as usize;
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m {
            return;
        }
        let pos = cache_len + r;
        pack_cache::<false>(
            src.add(r * kv_width),
            kv_base.add(pos * kv_width),
            scales.add(pos * kv_width / 64),
            kv_width,
        );
    }
}
#[kernel]
pub unsafe fn rope_kv_fused_q8(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    kv_k_base: *mut i8,
    kv_v_base: *mut i8,
    cos_table: *const f32,
    sin_table: *const f32,
    ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    kv_width: i32,
    k_scales: *mut f32,
    v_scales: *mut f32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let kv_width = kv_width as usize;
    unsafe {
        let pos = *ctrl.add(1) as usize;
        let mut i = tid();
        if block() == 0 {
            while i < n_head * (head_dim / 2) {
                rotate::<false>(q, q.cast(), cos_table, sin_table, pos, head_dim, i);
                i += threads();
            }
            return;
        }
        let tmp = DynamicSharedArray::<f32>::get();
        while i < n_head_kv * (head_dim / 2) {
            rotate::<false>(k, tmp.cast(), cos_table, sin_table, pos, head_dim, i);
            i += threads();
        }
        thread::sync_threads();
        let off = *ctrl.add(2) as usize * kv_width;
        pack_cache::<false>(tmp, kv_k_base.add(off), k_scales.add(off / 64), kv_width);
        pack_cache::<false>(v, kv_v_base.add(off), v_scales.add(off / 64), kv_width);
    }
}
#[kernel]
pub unsafe fn gqa_attention_scores_q8(
    q: *const f32,
    k: *const i8,
    scores: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    k_scales: *const f32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r != 0 {
            return;
        }
        let prefix = *ctrl.add(2) as usize + 1;
        let base = 0;
        let path = core::ptr::null();
        let count = prefix;
        let sc = scores.add(rh * max_ctx);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<2>(
            q.add(rh * head_dim),
            k.cast(),
            k_scales,
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_reduce_q8(
    v: *const i8,
    scores: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    v_scales: *const f32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r != 0 {
            return;
        }
        let prefix = *ctrl.add(2) as usize + 1;
        let base = 0;
        let path = core::ptr::null();
        let count = prefix;
        let sc = scores.add(rh * max_ctx);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<2>(
            v.cast(),
            v_scales,
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_q8(
    q: *const f32,
    k: *const i8,
    v: *const i8,
    out: *mut f32,
    scores: *mut f32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
    k_scales: *const f32,
    v_scales: *const f32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        let rh = index() / 32;
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let sc = scores.add(rh * ctx_max);
        let count = causal_offset + r + 1;
        attention::<2, 1>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            k_scales,
            v_scales,
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_q8(
    q: *const f32,
    k: *const i8,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
    k_scales: *const f32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let prefix = prefix_len;
        let base = 0;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * ctx_max);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<2>(
            q.add(rh * head_dim),
            k.cast(),
            k_scales,
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_q8(
    v: *const i8,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
    v_scales: *const f32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let prefix = prefix_len;
        let base = 0;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * ctx_max);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<2>(
            v.cast(),
            v_scales,
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn lm_head_warp_f32(
    h: *const f32,
    embd: *const f32,
    n_embd: i32,
    vocab: i32,
    logits: *mut f32,
) {
    let n_embd = n_embd as usize;
    let vocab = vocab as usize;
    unsafe {
        let word = index() / 32;
        if word >= vocab {
            return;
        }
        let lane = tid() % 32;
        let mut r = 0;
        let end = 1;
        while r < end {
            let mut d = lane;
            let mut sum = 0.;
            while d < n_embd {
                let idx = word * n_embd + d;
                sum += *h.add(r * n_embd + d) * load::<0>(embd.cast(), idx, core::ptr::null());
                d += 32;
            }
            let result = warp_sum(sum);
            if lane == 0 {
                *logits.add(r * vocab + word) = result;
            }
            r += 1;
        }
    }
}
#[kernel]
pub unsafe fn lm_head_warp_f16(
    h: *const f32,
    embd: *const u16,
    n_embd: i32,
    vocab: i32,
    logits: *mut f32,
) {
    let n_embd = n_embd as usize;
    let vocab = vocab as usize;
    unsafe {
        let word = index() / 32;
        if word >= vocab {
            return;
        }
        let lane = tid() % 32;
        let mut r = 0;
        let end = 1;
        while r < end {
            let mut d = lane;
            let mut sum = 0.;
            while d < n_embd {
                let idx = word * n_embd + d;
                sum += *h.add(r * n_embd + d) * load::<1>(embd.cast(), idx, core::ptr::null());
                d += 32;
            }
            let result = warp_sum(sum);
            if lane == 0 {
                *logits.add(r * vocab + word) = result;
            }
            r += 1;
        }
    }
}
#[kernel]
pub unsafe fn lm_head_warp_i8(
    h: *const f32,
    embd: *const i8,
    scales: *const f32,
    n_embd: i32,
    vocab: i32,
    logits: *mut f32,
) {
    let n_embd = n_embd as usize;
    let vocab = vocab as usize;
    unsafe {
        let word = index() / 32;
        if word >= vocab {
            return;
        }
        let lane = tid() % 32;
        let mut r = 0;
        let end = 1;
        while r < end {
            let mut d = lane;
            let mut sum = 0.;
            while d < n_embd {
                let idx = word * n_embd + d;
                sum += *scales.add(idx / 64) * (*h.add(r * n_embd + d) * *embd.add(idx) as f32);
                d += 32;
            }
            let result = warp_sum(sum);
            if lane == 0 {
                *logits.add(r * vocab + word) = result;
            }
            r += 1;
        }
    }
}
#[kernel]
pub unsafe fn rmsnorm_batch_f32(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    m: i32,
    out: *mut f32,
) {
    let n = n as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m {
            return;
        }
        transform::<true, false, false, false>(
            x.add(r * n),
            w,
            eps,
            n,
            out.add(r * n).cast(),
            core::ptr::null_mut(),
        );
    }
}
#[kernel]
pub unsafe fn rmsnorm_quant_batch_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    m: i32,
    q_out: *mut i8,
    act_scale: *mut f32,
) {
    let n = n as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m {
            return;
        }
        transform::<true, false, true, true>(
            x.add(r * n),
            w,
            eps,
            n,
            q_out.add(r * n).cast(),
            act_scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn embedding_gather_batch_f32(
    table: *const f32,
    tokens: *const i32,
    n_embd: i32,
    m: i32,
    out: *mut f32,
) {
    let n_embd = n_embd as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        if i < n_embd * m {
            *out.add(i) = *table.add((*tokens.add(i / n_embd) as usize) * n_embd + i % n_embd);
        }
    }
}
#[kernel]
pub unsafe fn rope_apply_batch_f32(
    x: *mut f32,
    cos_table: *const f32,
    sin_table: *const f32,
    positions: *const i32,
    n_head: i32,
    head_dim: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let head_dim = head_dim as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let per = n_head * (head_dim / 2);
        if i < per * m {
            rotate::<false>(
                x,
                x.cast(),
                cos_table,
                sin_table,
                *positions.add(i / per) as usize,
                head_dim,
                i,
            );
        }
    }
}
#[kernel]
pub unsafe fn act_quant_batch_f32(
    act: *const f32,
    k: i32,
    m: i32,
    q_out: *mut f32,
    act_scale: *mut f32,
) {
    let k = k as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m {
            return;
        }
        transform::<false, false, true, false>(
            act.add(r * k),
            core::ptr::null(),
            0.,
            k,
            q_out.add(r * k).cast(),
            act_scale.add(r),
        );
    }
}
#[kernel]
pub unsafe fn scale_mul_batch_f32(out: *mut f32, act_scale: *const f32, n: i32, m: i32) {
    let n = n as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        if i < n * m {
            *out.add(i) *= *act_scale.add(i / n);
        }
    }
}
#[kernel]
pub unsafe fn kv_append_batch_f32(
    src: *const f32,
    kv_base: *mut f32,
    cache_len: i32,
    kv_width: i32,
    m: i32,
) {
    let cache_len = cache_len as usize;
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let dst = cache_len + r;
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scores: *mut f32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        let rh = index() / 32;
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let sc = scores.add(rh * ctx_max);
        let count = causal_offset + r + 1;
        attention::<0, 1>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_v2_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        static mut ROW: SharedArray<f32, 3584> = SharedArray::UNINIT;
        let r = thread::blockIdx_y() as usize;
        let rh = r * n_head + block();
        if r >= m || block() >= n_head {
            return;
        }
        let sc = SharedArray::as_raw_mut_ptr(&raw mut ROW);
        let count = causal_offset + r + 1;
        attention::<0, 2>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_batch_v3_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scores: *mut f32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    causal_offset: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let causal_offset = causal_offset as usize;
    let m = m as usize;
    unsafe {
        let r = thread::blockIdx_y() as usize * 8 + tid() / 32;
        if r >= m || block() >= n_head {
            return;
        }
        let rh = r * n_head + block();
        let sc = scores.add(rh * ctx_max);
        let count = causal_offset + r + 1;
        attention::<0, 1>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            core::ptr::null(),
            count,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    ctx_max: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    prefix_len: i32,
    max_anc: i32,
    m: i32,
) {
    let ctx_max = ctx_max as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let prefix_len = prefix_len as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = index() / 32;
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let sc = scores.add(rh * ctx_max);
        let count = prefix_len + *n_anc.add(r) as usize;
        attention::<0, 1>(
            q,
            k.cast(),
            v.cast(),
            out,
            sc,
            core::ptr::null(),
            core::ptr::null(),
            rh,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            count,
            anc.add(r * max_anc),
            prefix_len,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_mdecode_f32(
    src: *const f32,
    kv_base: *mut f32,
    positions: *const i32,
    max_ctx: i32,
    kv_width: i32,
    n: i32,
) {
    let max_ctx = max_ctx as usize;
    let kv_width = kv_width as usize;
    let n = n as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= n {
            return;
        }
        let pos = *positions.add(r);
        if pos < 0 {
            return;
        }
        let dst = physical(core::ptr::null(), r * max_ctx, pos as usize);
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_mdecode_paged_f32(
    src: *const f32,
    kv_base: *mut f32,
    positions: *const i32,
    table: *const i32,
    tstride: i32,
    kv_width: i32,
    n: i32,
) {
    let tstride = tstride as usize;
    let kv_width = kv_width as usize;
    let n = n as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= n {
            return;
        }
        let pos = *positions.add(r);
        if pos < 0 {
            return;
        }
        let dst = physical(table, r * tstride, pos as usize);
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_mdecode_h(
    src: *const f32,
    kv_base: *mut u16,
    positions: *const i32,
    max_ctx: i32,
    kv_width: i32,
    n: i32,
) {
    let max_ctx = max_ctx as usize;
    let kv_width = kv_width as usize;
    let n = n as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= n {
            return;
        }
        let pos = *positions.add(r);
        if pos < 0 {
            return;
        }
        let dst = physical(core::ptr::null(), r * max_ctx, pos as usize);
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_mdecode_paged_h(
    src: *const f32,
    kv_base: *mut u16,
    positions: *const i32,
    table: *const i32,
    tstride: i32,
    kv_width: i32,
    n: i32,
) {
    let tstride = tstride as usize;
    let kv_width = kv_width as usize;
    let n = n as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= n {
            return;
        }
        let pos = *positions.add(r);
        if pos < 0 {
            return;
        }
        let dst = physical(table, r * tstride, pos as usize);
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_tree_paged_g(
    src: *const f32,
    kv_base: *mut f32,
    tree_ctrl: *const i32,
    table: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let dst = physical(table, *tree_ctrl.add(2) as usize, *tree_ctrl as usize + r);
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_ctrl_paged_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<0>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_ctrl_paged_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<0>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_tree_slots_g(
    src: *const f32,
    kv_base: *mut f32,
    row_ctrl: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        let local = *p.add(1);
        if local < 0 {
            return;
        }
        let dst = physical(
            core::ptr::null(),
            *p.add(2) as usize,
            *p as usize + local as usize,
        );
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_tree_slots_paged_g(
    src: *const f32,
    kv_base: *mut f32,
    row_ctrl: *const i32,
    table: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        let local = *p.add(1);
        if local < 0 {
            return;
        }
        let dst = physical(table, *p.add(2) as usize, *p as usize + local as usize);
        store::<false>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_slots_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<0>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_slots_paged_g(
    q: *const f32,
    k: *const f32,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<0>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_slots_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<0>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_slots_paged_g(
    v: *const f32,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<0>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn kv_append_tree_paged_h(
    src: *const f32,
    kv_base: *mut u16,
    tree_ctrl: *const i32,
    table: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let dst = physical(table, *tree_ctrl.add(2) as usize, *tree_ctrl as usize + r);
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_tree_slots_h(
    src: *const f32,
    kv_base: *mut u16,
    row_ctrl: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        let local = *p.add(1);
        if local < 0 {
            return;
        }
        let dst = physical(
            core::ptr::null(),
            *p.add(2) as usize,
            *p as usize + local as usize,
        );
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn kv_append_tree_slots_paged_h(
    src: *const f32,
    kv_base: *mut u16,
    row_ctrl: *const i32,
    table: *const i32,
    kv_width: i32,
    m: i32,
) {
    let kv_width = kv_width as usize;
    let m = m as usize;
    unsafe {
        let i = index();
        let r = i / kv_width;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        let local = *p.add(1);
        if local < 0 {
            return;
        }
        let dst = physical(table, *p.add(2) as usize, *p as usize + local as usize);
        store::<true>(kv_base.cast(), dst * kv_width + i % kv_width, *src.add(i));
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_ctrl_paged_h(
    q: *const f32,
    k: *const u16,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<1>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_ctrl_paged_h(
    v: *const u16,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = tree_ctrl;
        if r >= *p.add(1) as usize {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<1>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_slots_h(
    q: *const f32,
    k: *const u16,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<1>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_slots_h(
    v: *const u16,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<1>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            core::ptr::null(),
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_scores_slots_paged_h(
    q: *const f32,
    k: *const u16,
    scores: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        score_chunk::<1>(
            q.add(rh * head_dim),
            k.cast(),
            core::ptr::null(),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            scale,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_reduce_slots_paged_h(
    v: *const u16,
    scores: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    table: *const i32,
    score_stride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    max_anc: i32,
    m: i32,
) {
    let score_stride = score_stride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let rh = block();
        let r = rh / n_head;
        if r >= m {
            return;
        }
        let p = row_ctrl.add(3 * r);
        if *p.add(1) < 0 {
            return;
        }
        let prefix = *p as usize;
        let base = *p.add(2) as usize;
        let path = anc.add(r * max_anc);
        let count = prefix + *n_anc.add(r) as usize;
        let sc = scores.add(rh * score_stride);
        let kv = rh % n_head / (n_head / n_head_kv);
        reduce_scores::<1>(
            v.cast(),
            core::ptr::null(),
            out.add(rh * head_dim),
            sc,
            count,
            kv,
            n_head_kv,
            head_dim,
            path,
            prefix,
            table,
            base,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_ctrl_paged_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    table: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = tree_ctrl;
        if r >= *ctrl.add(1) as usize {
            return;
        }
        flash::<0, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            table,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_ctrl_paged_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    tree_ctrl: *const i32,
    table: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = tree_ctrl;
        if r >= *ctrl.add(1) as usize {
            return;
        }
        flash::<1, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            table,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_slots_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = row_ctrl.add(3 * r);
        if *ctrl.add(1) < 0 {
            return;
        }
        flash::<0, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            core::ptr::null(),
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_slots_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = row_ctrl.add(3 * r);
        if *ctrl.add(1) < 0 {
            return;
        }
        flash::<1, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            core::ptr::null(),
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_slots_paged_g(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    table: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = row_ctrl.add(3 * r);
        if *ctrl.add(1) < 0 {
            return;
        }
        flash::<0, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            table,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_tree_fused_slots_paged_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    out: *mut f32,
    anc: *const i32,
    n_anc: *const i32,
    row_ctrl: *const i32,
    table: *const i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    max_anc: i32,
    m: i32,
) {
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let max_anc = max_anc as usize;
    let m = m as usize;
    unsafe {
        let r = block() / n_head;
        if r >= m {
            return;
        }
        let ctrl = row_ctrl.add(3 * r);
        if *ctrl.add(1) < 0 {
            return;
        }
        flash::<1, false>(
            q,
            k.cast(),
            v.cast(),
            out,
            anc,
            n_anc,
            ctrl,
            table,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            max_anc,
            m,
            1,
        );
    }
}
#[kernel]
pub unsafe fn lm_head_tiled_f16(
    h: *const f32,
    embd: *const u16,
    n_embd: i32,
    vocab: i32,
    m: i32,
    logits: *mut f32,
) {
    let n_embd = n_embd as usize;
    let vocab = vocab as usize;
    let m = m as usize;
    unsafe {
        let word = index() / 32;
        if word >= vocab {
            return;
        }
        let lane = tid() % 32;
        let mut r = thread::blockIdx_y() as usize * 8;
        let end = (r + 8).min(m);
        while r < end {
            let mut d = lane;
            let mut sum = 0.;
            while d < n_embd {
                let idx = word * n_embd + d;
                sum += *h.add(r * n_embd + d) * load::<1>(embd.cast(), idx, core::ptr::null());
                d += 32;
            }
            let result = warp_sum(sum);
            if lane == 0 {
                *logits.add(r * vocab + word) = result;
            }
            r += 1;
        }
    }
}
#[kernel]
pub unsafe fn lm_head_tiled_i8(
    h: *const f32,
    embd: *const i8,
    scales: *const f32,
    n_embd: i32,
    vocab: i32,
    m: i32,
    logits: *mut f32,
) {
    let n_embd = n_embd as usize;
    let vocab = vocab as usize;
    let m = m as usize;
    unsafe {
        let word = index() / 32;
        if word >= vocab {
            return;
        }
        let lane = tid() % 32;
        let mut r = thread::blockIdx_y() as usize * 8;
        let end = (r + 8).min(m);
        while r < end {
            let mut d = lane;
            let mut sum = 0.;
            while d < n_embd {
                let idx = word * n_embd + d;
                sum += *scales.add(idx / 64) * (*h.add(r * n_embd + d) * *embd.add(idx) as f32);
                d += 32;
            }
            let result = warp_sum(sum);
            if lane == 0 {
                *logits.add(r * vocab + word) = result;
            }
            r += 1;
        }
    }
}
#[kernel]
pub unsafe fn argmax_rows_f32(logits: *const f32, vocab: i32, m: i32, out: *mut i32) {
    let vocab = vocab as usize;
    let m = m as usize;
    unsafe {
        let r = block();
        if r >= m || tid() != 0 {
            return;
        }
        let mut best = f32::NEG_INFINITY;
        let mut id = -1;
        let mut j = 0;
        while j < vocab {
            let x = *logits.add(r * vocab + j);
            if x >= best {
                best = x;
                id = j as i32;
            }
            j += 1;
        }
        *out.add(r) = id;
    }
}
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
#[kernel]
pub unsafe fn gqa_attention_split_partial_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    partials: *mut f32,
    positions: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    n: i32,
    n_split: i32,
    chunk: i32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let n = n as usize;
    let n_split = n_split as usize;
    let chunk = chunk as usize;
    unsafe {
        partial::<0>(
            q,
            k.cast(),
            v.cast(),
            partials,
            positions,
            core::ptr::null(),
            max_ctx,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            n,
            n_split,
            chunk,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_split_partial_paged_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    partials: *mut f32,
    positions: *const i32,
    table: *const i32,
    tstride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    n: i32,
    n_split: i32,
    chunk: i32,
) {
    let tstride = tstride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let n = n as usize;
    let n_split = n_split as usize;
    let chunk = chunk as usize;
    unsafe {
        partial::<0>(
            q,
            k.cast(),
            v.cast(),
            partials,
            positions,
            table,
            tstride,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            n,
            n_split,
            chunk,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_split_partial_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    partials: *mut f32,
    positions: *const i32,
    max_ctx: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    n: i32,
    n_split: i32,
    chunk: i32,
) {
    let max_ctx = max_ctx as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let n = n as usize;
    let n_split = n_split as usize;
    let chunk = chunk as usize;
    unsafe {
        partial::<1>(
            q,
            k.cast(),
            v.cast(),
            partials,
            positions,
            core::ptr::null(),
            max_ctx,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            n,
            n_split,
            chunk,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_split_partial_paged_h(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    partials: *mut f32,
    positions: *const i32,
    table: *const i32,
    tstride: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    scale: f32,
    n: i32,
    n_split: i32,
    chunk: i32,
) {
    let tstride = tstride as usize;
    let n_head = n_head as usize;
    let n_head_kv = n_head_kv as usize;
    let head_dim = head_dim as usize;
    let n = n as usize;
    let n_split = n_split as usize;
    let chunk = chunk as usize;
    unsafe {
        partial::<1>(
            q,
            k.cast(),
            v.cast(),
            partials,
            positions,
            table,
            tstride,
            n_head,
            n_head_kv,
            head_dim,
            scale,
            n,
            n_split,
            chunk,
        );
    }
}
#[kernel]
pub unsafe fn gqa_attention_combine_f32(
    partials: *const f32,
    out: *mut f32,
    n_head: i32,
    head_dim: i32,
    n: i32,
    n_split: i32,
) {
    let n_head = n_head as usize;
    let head_dim = head_dim as usize;
    let n = n as usize;
    let n_split = n_split as usize;
    unsafe {
        let rh = index() / 32;
        if rh < n_head * n {
            combine(
                partials.add(rh * n_split * (head_dim + 2)),
                out.add(rh * head_dim),
                head_dim,
                n_split,
            );
        }
    }
}
#[kernel]
pub unsafe fn draft_chain_advance(
    ctrl: *mut i32,
    am_out: *const i32,
    chain_out: *mut i32,
    halt: *mut i32,
    step: i32,
    eos: i32,
) {
    let step = step as usize;
    unsafe {
        if index() != 0 {
            return;
        }
        if *halt != 0 {
            *chain_out.add(step) = -1;
            return;
        }
        let token = (*am_out).max(0);
        *chain_out.add(step) = token;
        if token == eos {
            *halt = 1;
        } else {
            *ctrl = token;
            *ctrl.add(1) += 1;
            *ctrl.add(2) += 1;
        }
    }
}
