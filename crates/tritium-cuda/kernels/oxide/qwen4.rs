//! CUDA Oxide, Qwen4 short-context resident graph on Ada. The host owns
//! and validates geometry, device pointers, table layouts and launch sizes.
//! Build with CUDA_OXIDE_NO_FMA=1. Only explicit fm() calls may contract.
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, ptx_asm, thread};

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
fn bf(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
#[device]
fn rsq(x: f32) -> f32 {
    let y: f32;
    unsafe {
        ptx_asm!("rsqrt.approx.f32 %0, %1;",out("=f") y,in("f") x,options(register_only));
    }
    y
}
#[device]
fn tid() -> usize {
    thread::threadIdx_x() as usize
}
#[device]
fn bx() -> usize {
    thread::blockIdx_x() as usize
}
#[device]
fn by() -> usize {
    thread::blockIdx_y() as usize
}
#[device]
fn size() -> usize {
    thread::blockDim_x() as usize
}
#[device]
fn idx() -> usize {
    bx() * size() + tid()
}
#[device]
fn lane() -> usize {
    tid() % 32
}
#[device]
fn warp() -> usize {
    idx() / 32
}
#[device]
fn reduce<const MAX: bool>(mut value: f32) -> f32 {
    let mut j = 0u32;
    #[unroll]
    while j < 5 {
        let other: f32;
        let offset = 16u32 >> j;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") value,in("r") offset);
        }
        value = if MAX { value.max(other) } else { value + other };
        j += 1;
    }
    value
}
#[device]
unsafe fn block<const MAX: bool>(x: f32, scratch: *mut f32) -> f32 {
    unsafe {
        let sum = reduce::<MAX>(x);
        thread::sync_threads();
        if lane() == 0 {
            *scratch.add(tid() / 32) = sum;
        }
        thread::sync_threads();
        let mut result = if MAX { f32::NEG_INFINITY } else { 0. };
        let mut j = 0;
        while j < size() / 32 {
            let part = *scratch.add(j);
            result = if MAX { result.max(part) } else { result + part };
            j += 1;
        }
        result
    }
}
#[device]
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
#[device]
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

#[kernel]
pub unsafe fn q4r_init_streams(input: *const f32, out: *mut f32, h: u32, c: u32) {
    let i = idx();
    if i < (h * c) as usize {
        unsafe {
            *out.add(i) = *input.add(i % h as usize);
        }
    }
}
#[kernel]
pub unsafe fn q4r_init_streams_rows(
    input: *const f32,
    out: *mut f32,
    h: u32,
    c: u32,
    stride: u32,
    m: u32,
) {
    let i = idx();
    let w = h as usize * c as usize;
    if i < w * m as usize {
        unsafe {
            *out.add(i) = *input.add(i / w * stride as usize + i % h as usize);
        }
    }
}
#[device]
unsafe fn inject(
    x: *mut f32,
    y: *const f32,
    weights: *const f32,
    h: usize,
    c: usize,
    stride: usize,
    m: usize,
) {
    let i = idx();
    let t = i / (h * c);
    if t < m {
        unsafe {
            *x.add(i) = fm(
                *y.add(t * h + i % h),
                *weights.add(t * stride + i / h % c),
                *x.add(i),
            );
        }
    }
}
#[kernel]
pub unsafe fn q4r_inject(x: *mut f32, y: *const f32, w: *const f32, h: u32, c: u32) {
    unsafe { inject(x, y, w, h as usize, c as usize, 0, 1) }
}
#[kernel]
pub unsafe fn q4r_inject_rows(
    x: *mut f32,
    y: *const f32,
    w: *const f32,
    h: u32,
    c: u32,
    stride: u32,
    m: u32,
) {
    unsafe { inject(x, y, w, h as usize, c as usize, stride as usize, m as usize) }
}

// Warp per output row. Preserve the reference lane grouping and round only
// at the same boundaries (16 int8 values per dot, two dots per half scale).
// Aligned BF16 rows stream 16 bytes per lane. Keep the eight ordered
// FMAs inside each chunk, including the last partial activation tile.
#[device]
unsafe fn weights8(w: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];",out("=r") a,out("=r") b,out("=r") c,out("=r") d,in("l") w);
    }
    [a, b, c, d]
}
#[device]
unsafe fn dot8(w: [u32; 4], x: *const f32, mut acc: f32) -> f32 {
    let mut i = 0;
    #[unroll]
    while i < 2 {
        let (a, b, c, d): (f32, f32, f32, f32);
        unsafe {
            let ptr = x.add(i * 4);
            ptx_asm!("ld.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") ptr);
        }
        let u = w[i * 2];
        let v = w[i * 2 + 1];
        acc = fm(bf(u as u16), a, acc);
        acc = fm(bf((u >> 16) as u16), b, acc);
        acc = fm(bf(v as u16), c, acc);
        acc = fm(bf((v >> 16) as u16), d, acc);
        i += 1;
    }
    acc
}
#[device]
unsafe fn dense(w: *const u16, x: *const f32, k: usize) -> f32 {
    let mut j = lane() * 8;
    let mut acc = 0.;
    unsafe {
        if k == 2048 && (w as usize | x as usize) & 15 == 0 {
            let mut i = 0;
            #[unroll]
            while i < 8 {
                acc = dot8(weights8(w.add(j)), x.add(j), acc);
                j += 256;
                i += 1;
            }
        } else {
            while j < k {
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    acc = fm(bf(*w.add(j + i)), *x.add(j + i), acc);
                    i += 1;
                }
                j += 256;
            }
        }
    }
    reduce::<false>(acc)
}
#[device]
unsafe fn q8_weights(ptr: *const i8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",out("=r") a,out("=r") b,out("=r") c,out("=r") d,in("l") ptr);
    }
    [a, b, c, d]
}
#[device]
unsafe fn q8_dot(words: [u32; 4], x: *const f32) -> f32 {
    let mut dot = 0.;
    let mut i = 0;
    #[unroll]
    while i < 4 {
        let (u, v, y, z): (f32, f32, f32, f32);
        unsafe {
            let src = x.add(4 * i);
            ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") u,out("=f") v,out("=f") y,out("=f") z,in("l") src);
        }
        let word = words[i];
        dot = fm(word as i8 as f32, u, dot);
        dot = fm((word >> 8) as i8 as f32, v, dot);
        dot = fm((word >> 16) as i8 as f32, y, dot);
        dot = fm((word >> 24) as i8 as f32, z, dot);
        i += 1;
    }
    dot
}
// One 16-value chunk per lane. Keep the dot and scaled-accumulator
// chains in exactly the reference order, including for verification.
#[device]
unsafe fn q8(w: *const i8, s: *const u16, x: *const f32, k: usize) -> f32 {
    if k % 512 == 0 && (x as usize | w as usize) & 15 == 0 {
        let mut acc = 0.;
        let mut base = lane() * 16;
        if k == 2048 {
            let mut chunk = 0;
            #[unroll]
            while chunk < 4 {
                unsafe {
                    let dot = q8_dot(q8_weights(w.add(base)), x.add(base));
                    acc = fm(half(*s.add(base / 32)), dot, acc);
                }
                chunk += 1;
                base += 512;
            }
            return reduce::<false>(acc);
        }
        while base < k {
            unsafe {
                let dot = q8_dot(q8_weights(w.add(base)), x.add(base));
                acc = fm(half(*s.add(base / 32)), dot, acc);
            }
            base += 512;
        }
        return reduce::<false>(acc);
    }

    let mut base = lane() * 16;
    let mut acc = 0.;
    while base < k {
        let mut dot = 0.;
        let mut j = 0;
        #[unroll]
        while j < 16 {
            unsafe {
                dot = fm(*w.add(base + j) as f32, *x.add(base + j), dot);
            }
            j += 1;
        }
        unsafe {
            acc = fm(half(*s.add(base / 32)), dot, acc);
        }
        base += 512;
    }
    reduce::<false>(acc)
}
#[device]
fn finish(v: f32, mode: u32, r: usize, split: u32, inv: f32) -> f32 {
    if mode != 1 {
        v
    } else if r < split as usize {
        silu(v * inv)
    } else {
        2. * sigmoid(v * inv)
    }
}
#[kernel]
pub unsafe fn q4r_gemv_bf16_warp(
    w: *const u16,
    x: *const f32,
    y: *mut f32,
    rows: u32,
    k: u32,
    mode: u32,
    split: u32,
    inv: f32,
    cut: u32,
    second: u32,
) {
    let r = warp();
    if r >= rows as usize {
        return;
    }
    unsafe {
        let v = dense(w.add(r * k as usize), x, k as usize);
        let dst = if r < cut as usize {
            r
        } else {
            second as usize + r - cut as usize
        };
        if lane() == 0 {
            *y.add(dst) = finish(v, mode, r, split, inv);
        }
    }
}
#[kernel]
pub unsafe fn q4r_gemv_q8_warp(
    w: *const i8,
    s: *const u16,
    x: *const f32,
    y: *mut f32,
    rows: u32,
    k: u32,
) {
    let r = warp();
    if r >= rows as usize {
        return;
    }
    let base = r * k as usize;
    unsafe {
        let v = q8(w.add(base), s.add(base / 32), x, k as usize);
        if lane() == 0 {
            *y.add(r) = v;
        }
    }
}
#[kernel]
pub unsafe fn q4r_gemv_q8_warp_rows(
    w: *const i8,
    s: *const u16,
    x: *const f32,
    stride: u32,
    y: *mut f32,
    pitch: u32,
    rows: u32,
    k: u32,
    m: u32,
) {
    // The grid assigns four output rows and eight prompt tokens per
    // warp. Keep four independent dots live so each activation vector
    // only has to be fetched once. Unpack each weight once outside
    // the activation loop. Tail warps use the general path.
    let first = (by() * size() + tid()) / 32 * 4;
    let start = bx() * 8;
    if first + 4 <= rows as usize
        && k % 512 == 0
        && (x as usize | w as usize | (stride as usize * 4)) & 15 == 0
    {
        unsafe {
            let mut sums = [[0.0f32; 8]; 4];
            let mut j = lane() * 16;
            while j < k as usize {
                let mut weights = [[0u32; 4]; 4];
                let mut scale = [0.0f32; 4];
                let mut r = 0;
                #[unroll]
                while r < 4 {
                    let off = (first + r) * k as usize + j;
                    weights[r] = q8_weights(w.add(off));
                    scale[r] = half(*s.add(off / 32));
                    r += 1;
                }
                let mut decoded = [[0f32; 16]; 4];
                let mut r = 0;
                #[unroll]
                while r < 4 {
                    let mut q = 0;
                    #[unroll]
                    while q < 4 {
                        let word = weights[r][q];
                        decoded[r][4 * q] = word as i8 as f32;
                        decoded[r][4 * q + 1] = (word >> 8) as i8 as f32;
                        decoded[r][4 * q + 2] = (word >> 16) as i8 as f32;
                        decoded[r][4 * q + 3] = (word >> 24) as i8 as f32;
                        q += 1;
                    }
                    r += 1;
                }
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    if start + i < m as usize {
                        let ptr = x.add((start + i) * stride as usize + j);
                        let mut dots = [0.0f32; 4];
                        let mut q = 0;
                        #[unroll]
                        while q < 4 {
                            let (a, b, c, d): (f32, f32, f32, f32);
                            let src = ptr.add(4 * q);
                            ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") src);
                            let mut r = 0;
                            #[unroll]
                            while r < 4 {
                                let v = fm(decoded[r][4 * q], a, dots[r]);
                                let v = fm(decoded[r][4 * q + 1], b, v);
                                let v = fm(decoded[r][4 * q + 2], c, v);
                                dots[r] = fm(decoded[r][4 * q + 3], d, v);
                                r += 1;
                            }
                            q += 1;
                        }
                        let mut r = 0;
                        #[unroll]
                        while r < 4 {
                            sums[r][i] = fm(scale[r], dots[r], sums[r][i]);
                            r += 1;
                        }
                    }
                    i += 1;
                }
                j += 512;
            }
            let mut i = 0;
            #[unroll]
            while i < 8 {
                if start + i < m as usize {
                    let mut r = 0;
                    #[unroll]
                    while r < 4 {
                        let v = reduce::<false>(sums[r][i]);
                        if lane() == 0 {
                            *y.add((start + i) * pitch as usize + first + r) = v;
                        }
                        r += 1;
                    }
                }
                i += 1;
            }
        }
        return;
    }
    let mut r = first;
    while r < (first + 4).min(rows as usize) {
        let base = r * k as usize;
        let mut a = bx() * 8;
        while a < (bx() * 8 + 8).min(m as usize) {
            unsafe {
                let v = q8(
                    w.add(base),
                    s.add(base / 32),
                    x.add(a * stride as usize),
                    k as usize,
                );
                if lane() == 0 {
                    *y.add(a * pitch as usize + r) = v;
                }
            }
            a += 1;
        }
        r += 1;
    }
}
#[kernel]
pub unsafe fn q4r_gemv_bf16_warp_rows(
    w: *const u16,
    x: *const f32,
    stride: u32,
    y: *mut f32,
    rows: u32,
    k: u32,
    mode: u32,
    split: u32,
    inv: f32,
    m: u32,
    cut: u32,
    second: u32,
) {
    // MTP verification and prefill share eight activation rows. Read
    // each vocabulary row once per tile instead of once per proposal.
    if k == 2048 && (w as usize | x as usize | (stride as usize * 4)) & 15 == 0 {
        let first = (by() * size() + tid()) / 32 * 4;
        let start = bx() * 8;
        let mut r = first;
        while r < (first + 4).min(rows as usize) {
            let mut sums = [0.0f32; 8];
            let mut j = lane() * 8;
            while j < 2048 {
                let weights = unsafe { weights8(w.add(r * 2048 + j)) };
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    if start + i < m as usize {
                        sums[i] = unsafe {
                            dot8(weights, x.add((start + i) * stride as usize + j), sums[i])
                        };
                    }
                    i += 1;
                }
                j += 256;
            }
            let mut i = 0;
            while i < 8 && start + i < m as usize {
                let v = reduce::<false>(sums[i]);
                let dst = if r < cut as usize {
                    (start + i) * cut as usize + r
                } else {
                    second as usize + (start + i) * (rows - cut) as usize + r - cut as usize
                };
                if lane() == 0 {
                    unsafe {
                        *y.add(dst) = finish(v, mode, r, split, inv);
                    }
                }
                i += 1;
            }
            r += 1;
        }
        return;
    }
    let first = (by() * size() + tid()) / 32 * 4;
    let mut r = first;
    while r < (first + 4).min(rows as usize) {
        let mut a = bx() * 8;
        while a < (bx() * 8 + 8).min(m as usize) {
            unsafe {
                let v = dense(
                    w.add(r * k as usize),
                    x.add(a * stride as usize),
                    k as usize,
                );
                let dst = if r < cut as usize {
                    a * cut as usize + r
                } else {
                    second as usize + a * (rows - cut) as usize + r - cut as usize
                };
                if lane() == 0 {
                    *y.add(dst) = finish(v, mode, r, split, inv);
                }
            }
            a += 1;
        }
        r += 1;
    }
}

#[kernel]
pub unsafe fn q4m_norm(
    hc: *const f32,
    table: *const u16,
    ctrl: *const i32,
    hn: *const f32,
    en: *const f32,
    hx: *mut f32,
    ex: *mut f32,
) {
    static mut SUM: SharedArray<f32, 32> = SharedArray::UNINIT;
    let t = bx();
    let state = by() == 0;
    let width = if state { 8192 } else { 2048 };
    unsafe {
        let id = *ctrl.add(t * 4 + 1) as usize;
        let mut sum = 0.;
        let mut j = tid();
        while j < width {
            let v = if state {
                *hc.add(t * width + j)
            } else {
                bf(*table.add(id * width + j))
            };
            sum = fm(v, v, sum);
            j += 256;
        }
        let inv = rsq(
            block::<false>(sum, SharedArray::as_raw_mut_ptr(&raw mut SUM)) / width as f32 + 1e-6,
        );
        j = tid();
        while j < width {
            if state {
                *hx.add(t * width + j) = *hc.add(t * width + j) * inv * (1. + *hn.add(j));
            } else {
                *ex.add(t * width + j) = bf(*table.add(id * width + j)) * inv * (1. + *en.add(j));
            }
            j += 256;
        }
    }
}

// Greedy tie-breaking matches the host: later index wins; ignore NaNs.
#[kernel]
pub unsafe fn q35_argmax_partial(x: *const f32, n: u32, v: *mut f32, id: *mut i32) {
    static mut VALUES: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut IDS: SharedArray<i32, 1024> = SharedArray::UNINIT;
    let mut best = f32::NEG_INFINITY;
    let mut winner = -1;
    let blocks = thread::gridDim_x() as usize;
    let mut i = idx();
    unsafe {
        while i < n as usize {
            let value = *x.add(by() * n as usize + i);
            if value >= best {
                best = value;
                winner = i as i32;
            }
            i += blocks * size();
        }
        let vals = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
        let ids = SharedArray::as_raw_mut_ptr(&raw mut IDS);
        *vals.add(tid()) = best;
        *ids.add(tid()) = winner;
        thread::sync_threads();
        let mut stride = size() / 2;
        while stride > 0 {
            if tid() < stride {
                let other = tid() + stride;
                let a = *vals.add(other);
                let b = *ids.add(other);
                if a > best || (a == best && b > winner) {
                    best = a;
                    winner = b;
                    *vals.add(tid()) = a;
                    *ids.add(tid()) = b;
                }
            }
            thread::sync_threads();
            stride /= 2;
        }
        if tid() == 0 {
            *v.add(by() * blocks + bx()) = best;
            *id.add(by() * blocks + bx()) = winner;
        }
    }
}
#[kernel]
pub unsafe fn q35_argmax_final(v: *const f32, id: *const i32, n: u32, out: *mut u32) {
    if tid() != 0 {
        return;
    }
    let mut best = f32::NEG_INFINITY;
    let mut winner = -1;
    let mut i = 0;
    unsafe {
        while i < n as usize {
            let j = bx() * n as usize + i;
            let a = *v.add(j);
            let b = *id.add(j);
            if b >= 0 && (a > best || (a == best && b > winner)) {
                best = a;
                winner = b;
            }
            i += 1;
        }
        *out.add(bx()) = winner.max(0) as u32;
    }
}
#[kernel]
pub unsafe fn q35_signed_fwht_rows(
    x: *const f32,
    y: *mut f32,
    signs: *const f32,
    width: u32,
    n: u32,
    scale: f32,
    inverse: u32,
) {
    let s = DynamicSharedArray::<f32>::get();
    let n = n as usize;
    let first = bx() * n;
    let base = by() * width as usize + first;
    let mut i = tid();
    unsafe {
        while i < n {
            let v = *x.add(base + i);
            *s.add(i) = if inverse == 0 && *signs.add(first + i) < 0. {
                -v
            } else {
                v
            };
            i += size();
        }
        thread::sync_threads();
        let mut h = 1;
        while h < n {
            i = tid();
            while i < n / 2 {
                let low = (i / h) * 2 * h + i % h;
                let a = *s.add(low);
                let b = *s.add(low + h);
                *s.add(low) = a + b;
                *s.add(low + h) = a - b;
                i += size();
            }
            thread::sync_threads();
            h *= 2;
        }
        i = tid();
        while i < n {
            let v = *s.add(i) * scale;
            *y.add(base + i) = if inverse != 0 && *signs.add(first + i) < 0. {
                -v
            } else {
                v
            };
            i += size();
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
    let j = tid();
    let query = bx() < heads;
    let h = if query { bx() } else { bx() - heads };
    unsafe {
        let pos = *ctrl.add(4 * t) as usize;
        let at = (t * heads + h) * dim + j;
        let kv_at = (t * kv + h) * dim + j;
        let dst = (pos * kv + h) * dim + j;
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
        let inv = rsq(block::<false>(value * value, tmp) / dim as f32 + eps);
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
        let n = *ctrl.add(4 * t) as usize + 1;
        let mut i = tid() / 32;
        while i < n {
            let mut dot = 0.;
            let mut j = lane();
            while j < dim {
                dot = fm(*q.add(off + j), *k.add(i * stride + base + j), dot);
                j += 32;
            }
            let s = reduce::<false>(dot);
            if lane() == 0 {
                *scores.add(i) = s * scale;
            }
            i += size() / 32;
        }
        thread::sync_threads();
        i = tid();
        let mut mx = f32::NEG_INFINITY;
        while i < n {
            mx = mx.max(*scores.add(i));
            i += size();
        }
        let peak = block::<true>(mx, tmp);
        i = tid();
        let mut sum = 0.;
        while i < n {
            let x = (*scores.add(i) - peak).exp();
            *scores.add(i) = x;
            sum += x;
            i += size();
        }
        let inv = 1. / block::<false>(sum, tmp);
        thread::sync_threads();
        let mut j = tid();
        while j < dim {
            let mut acc = 0.;
            i = 0;
            while i < n {
                acc = fm(*scores.add(i), *v.add(i * stride + base + j), acc);
                i += 1;
            }
            *y.add(off + j) = acc * inv;
            j += size();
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
pub unsafe fn q35_attention(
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
pub unsafe fn q35_attn_prep_rows(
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
            by(),
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}
#[kernel]
pub unsafe fn q35_attention_rows(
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
            by(),
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}
#[kernel]
pub unsafe fn q35_sigmoid_mul(x: *mut f32, g: *const f32, n: u32) {
    let i = idx();
    if i < n as usize {
        unsafe {
            *x.add(i) *= sigmoid(*g.add(i));
        }
    }
}

#[device]
unsafe fn ring(x: f32, history: *mut f32, w: *const f32, pos: usize, k: usize, write: bool) -> f32 {
    unsafe {
        let mut sum = 0.;
        let mut j = 0;
        while j < k - 1 {
            sum += *history.add((pos + 1 + j) % k) * *w.add(j);
            j += 1;
        }
        sum += x * *w.add(k - 1);
        if write {
            *history.add(pos % k) = x;
        }
        silu(sum)
    }
}
#[device]
fn decay(a: f32, bias: f32, log: f32) -> f32 {
    let x = a + bias;
    let soft = if x > 20. { x } else { x.exp().ln_1p() };
    (-log.exp() * soft).exp()
}
#[kernel]
pub unsafe fn q4r_deltanet_conv_rows(
    raw: *const f32,
    state: *mut f32,
    w: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    width: u32,
    k: u32,
    m: u32,
) {
    let ch = idx();
    if ch >= width as usize {
        return;
    }
    let off = ch * k as usize;
    let mut t = 0;
    while t < m as usize {
        let i = t * width as usize + ch;
        unsafe {
            *out.add(i) = ring(
                *raw.add(i),
                state.add(off),
                w.add(off),
                *ctrl.add(t * 4) as usize,
                k as usize,
                true,
            );
        }
        t += 1;
    }
}
#[kernel]
pub unsafe fn q4r_deltanet_prep_rows(
    conv: *const f32,
    ba: *const f32,
    a_offset: u32,
    log: *const f32,
    bias: *const f32,
    kk: *mut f32,
    qq: *mut f32,
    beta: *mut f32,
    dec: *mut f32,
    kh: u32,
    vh: u32,
    width: u32,
    scale: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        if bx() == kh as usize {
            let mut j = tid();
            while j < vh as usize {
                let i = by() * vh as usize + j;
                *beta.add(i) = sigmoid(*ba.add(i));
                *dec.add(i) = decay(*ba.add(a_offset as usize + i), *bias.add(j), *log.add(j));
                j += size();
            }
            return;
        }
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut TMP);
        let n = kh as usize * 128;
        let i = bx() * 128 + tid();
        let input = conv.add(by() * width as usize + i);
        let q = *input;
        let k = *input.add(n);
        let qi = rsq(block::<false>(q * q, tmp) + 1e-6) * scale;
        let ki = rsq(block::<false>(k * k, tmp) + 1e-6);
        *qq.add(by() * n + i) = q * qi;
        *kk.add(by() * n + i) = k * ki;
    }
}
#[kernel]
pub unsafe fn q4r_gated_rmsnorm_sigmoid_rows(
    core: *const f32,
    z: *const f32,
    w: *const f32,
    out: *mut f32,
    dim: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    let i = (by() * thread::gridDim_x() as usize + bx()) * dim as usize + tid();
    unsafe {
        let x = if tid() < dim as usize {
            *core.add(i)
        } else {
            0.
        };
        let inv = rsq(
            block::<false>(x * x, SharedArray::as_raw_mut_ptr(&raw mut TMP)) / dim as f32 + eps,
        );
        if tid() < dim as usize {
            *out.add(i) = x * inv * *w.add(tid()) * sigmoid(*z.add(i));
        }
    }
}

#[kernel]
pub unsafe fn q4r_deltanet_core(
    x: *const f32,
    z: *const f32,
    mixed: *const f32,
    weights: *const u16,
    history: *mut f32,
    filter: *const f32,
    state: *mut f32,
    log: *const f32,
    bias: *const f32,
    norm: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    kh: u32,
    vh: u32,
    h: u32,
    k: u32,
    scale: f32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut P: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut BA: SharedArray<f32, 2> = SharedArray::UNINIT;
    let group = (vh / kh) as usize;
    let qi = bx() / group * 128 + tid();
    let ki = kh as usize * 128 + qi;
    let vi = kh as usize * 256 + bx() * 128 + tid();
    let k = k as usize;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut TMP);
        let p = SharedArray::as_raw_mut_ptr(&raw mut P);
        let ba = SharedArray::as_raw_mut_ptr(&raw mut BA);
        let warp = tid() / 32;
        if warp < 2 {
            let r = bx() + warp * vh as usize;
            let v = dense(weights.add(r * h as usize), mixed, h as usize);
            if lane() == 0 {
                *ba.add(warp) = v;
            }
        }
        let pos = *ctrl as usize;
        let writer = bx() % group == 0;
        let q = ring(
            *x.add(qi),
            history.add(qi * k),
            filter.add(qi * k),
            pos,
            k,
            writer,
        );
        let key = ring(
            *x.add(ki),
            history.add(ki * k),
            filter.add(ki * k),
            pos,
            k,
            writer,
        );
        let value = ring(
            *x.add(vi),
            history.add(vi * k),
            filter.add(vi * k),
            pos,
            k,
            true,
        );
        let qinv = rsq(block::<false>(q * q, tmp) + 1e-6) * scale;
        let kinv = rsq(block::<false>(key * key, tmp) + 1e-6);
        *p.add(tid()) = key * kinv;
        *p.add(tid() + 128) = q * qinv;
        thread::sync_threads();
        let factor = decay(*ba.add(1), *bias.add(bx()), *log.add(bx()));
        let beta = sigmoid(*ba);
        let col = state.add(bx() * 128 * 128 + tid());
        let mut column = [0f32; 128];
        let mut mem = 0.;
        let mut j = 0;
        #[unroll]
        while j < 128 {
            column[j] = *col.add(j * 128) * factor;
            mem += *p.add(j) * column[j];
            j += 1;
        }
        // Finish reading K before issuing Q loads. Otherwise the compiler
        // keeps both projected columns live along with all 128 state values.
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        let delta = beta * (value - mem);
        let mut core = 0.;
        j = 0;
        #[unroll]
        while j < 128 {
            let v = column[j] + *p.add(j) * delta;
            *col.add(j * 128) = v;
            core += *p.add(128 + j) * v;
            j += 1;
        }
        let inv = rsq(block::<false>(core * core, tmp) / 128. + eps);
        let i = bx() * 128 + tid();
        *out.add(i) = core * inv * *norm.add(tid()) * sigmoid(*z.add(i));
    }
}

#[device]
unsafe fn route(x: *const f32, w: *const f32, gate: f32, y: *mut f32, h: usize, top: usize) {
    let i = idx();
    if i >= h {
        return;
    }
    unsafe {
        let mut j = 0;
        let mut v = 0.;
        while j < top {
            v = fm(*w.add(j), *x.add(j * h + i), v);
            j += 1;
        }
        *y.add(i) = fm(sigmoid(gate), *x.add(top * h + i), v);
    }
}
#[kernel]
pub unsafe fn q4r_moe_combine(
    x: *const f32,
    w: *const f32,
    g: *const f32,
    y: *mut f32,
    h: u32,
    top: u32,
    experts: u32,
) {
    unsafe {
        route(x, w, *g.add(experts as usize), y, h as usize, top as usize);
    }
}
#[kernel]
pub unsafe fn q4r_moe_combine_rows(
    x: *const f32,
    w: *const f32,
    g: *const f32,
    y: *mut f32,
    h: u32,
    top: u32,
) {
    let t = by();
    let h = h as usize;
    let top = top as usize;
    unsafe {
        route(
            x.add(t * (top + 1) * h),
            w.add(t * top),
            *g.add(t),
            y.add(t * h),
            h,
            top,
        );
    }
}

#[kernel]
pub unsafe fn q4r_group_experts(
    ids: *const u32,
    m: u32,
    top: u32,
    experts: u32,
    shared: u32,
    group: u32,
    slots: *mut u32,
    items: *mut u32,
    total: *mut u32,
) {
    static mut OFF: SharedArray<u32, 1025> = SharedArray::UNINIT;
    static mut ITEM: SharedArray<u32, 1025> = SharedArray::UNINIT;
    let staged = DynamicSharedArray::<u32>::get();
    let e = tid();
    let n = (m * top) as usize;
    let experts = experts as usize;
    unsafe {
        let off = SharedArray::as_raw_mut_ptr(&raw mut OFF);
        let item = SharedArray::as_raw_mut_ptr(&raw mut ITEM);
        let mut i = e;
        while i < n {
            *staged.add(i) = *ids.add(i);
            i += size();
        }
        thread::sync_threads();
        let mut count = 0;
        if e < experts {
            i = 0;
            while i < n {
                count += (*staged.add(i) == e as u32) as u32;
                i += 1;
            }
        } else if e == experts && shared != 0 {
            count = m;
        }
        let own = (count + group - 1) / group;
        if e <= experts {
            *off.add(e + 1) = count;
            *item.add(e + 1) = own;
        }
        thread::sync_threads();
        if e == 0 {
            *off = 0;
            *item = 0;
            i = 1;
            while i <= experts + 1 {
                *off.add(i) += *off.add(i - 1);
                *item.add(i) += *item.add(i - 1);
                i += 1;
            }
            *total = *item.add(experts + 1);
        }
        thread::sync_threads();
        if e > experts {
            return;
        }
        let start = *off.add(e);
        let mut next = start as usize;
        i = 0;
        if e < experts {
            while i < n {
                if *staged.add(i) == e as u32 {
                    *slots.add(next) = i as u32 + i as u32 / top;
                    next += 1;
                }
                i += 1;
            }
        } else {
            while i < count as usize {
                *slots.add(next + i) = i as u32 * (top + 1) + top;
                i += 1;
            }
        }
        let mut j = 0;
        while j < own {
            let dst = items.add(3 * (*item.add(e) + j) as usize);
            *dst = e as u32;
            *dst.add(1) = start + j * group;
            *dst.add(2) = group.min(count - j * group);
            j += 1;
        }
    }
}

#[device]
unsafe fn ple_gate(
    kv: *const f32,
    x: *const f32,
    nk: *const f32,
    nq: *const f32,
    nc: *const f32,
    gated: *mut f32,
    out: *mut f32,
    h: usize,
    c: usize,
    eps: f32,
    tmp: *mut f32,
) {
    unsafe {
        let base = bx() * h;
        let value = kv.add(c * h);
        let mut k2 = 0.;
        let mut q2 = 0.;
        let mut cross = 0.;
        let mut v2 = 0.;
        let mut j = tid();
        while j < h {
            let i = base + j;
            let k = *kv.add(i);
            let q = *x.add(i);
            let v = *value.add(j);
            k2 = fm(k, k, k2);
            q2 = fm(q, q, q2);
            cross = fm(k * q * (1. + *nk.add(i)), 1. + *nq.add(i), cross);
            v2 = fm(v, v, v2);
            j += size();
        }
        let n = h as f32;
        let ki = rsq(block::<false>(k2, tmp) / n + eps);
        let qi = rsq(block::<false>(q2, tmp) / n + eps);
        let dot = block::<false>(cross, tmp) * ki * qi * rsq(n);
        let mag = dot.abs().max(1e-6).sqrt();
        let g = sigmoid(if dot > 0. {
            mag
        } else if dot < 0. {
            -mag
        } else {
            0.
        });
        let inv = rsq(g * g * block::<false>(v2, tmp) / n + eps);
        j = tid();
        while j < h {
            let v = g * *value.add(j);
            *gated.add(base + j) = v;
            *out.add(base + j) = v * inv * (1. + *nc.add(base + j));
            j += size();
        }
    }
}
#[device]
unsafe fn ple_conv(
    x: *mut f32,
    gated: *const f32,
    normed: *const f32,
    state: *mut f32,
    w: *const f32,
    width: usize,
    k: usize,
    d: usize,
    m: usize,
) {
    let i = idx();
    if i >= width {
        return;
    }
    let history = (k - 1) * d;
    let mut t = 0;
    unsafe {
        while t < m {
            let off = t * width + i;
            let mut acc = 0.;
            let mut j = 0;
            while j < k - 1 {
                acc = fm(*w.add(i * k + j), *state.add(j * d * width + i), acc);
                j += 1;
            }
            let v = *normed.add(off);
            acc = fm(*w.add(i * k + k - 1), v, acc);
            *x.add(off) += *gated.add(off) + silu(acc);
            j = 1;
            while j < history {
                *state.add((j - 1) * width + i) = *state.add(j * width + i);
                j += 1;
            }
            if history > 0 {
                *state.add((history - 1) * width + i) = v;
            }
            t += 1;
        }
    }
}

#[kernel]
pub unsafe fn q4r_ple_gate(
    kv: *const f32,
    x: *const f32,
    nk: *const f32,
    nq: *const f32,
    nc: *const f32,
    gated: *mut f32,
    out: *mut f32,
    h: u32,
    c: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    let t = 0usize;
    let off = t * h as usize * c as usize;
    unsafe {
        ple_gate(
            kv.add(off + t * h as usize),
            x.add(off),
            nk,
            nq,
            nc,
            gated.add(off),
            out.add(off),
            h as usize,
            c as usize,
            eps,
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}
#[kernel]
pub unsafe fn q4r_ple_conv(
    x: *mut f32,
    gated: *const f32,
    normed: *const f32,
    state: *mut f32,
    w: *const f32,
    width: u32,
    k: u32,
    d: u32,
) {
    unsafe {
        ple_conv(
            x,
            gated,
            normed,
            state,
            w,
            width as usize,
            k as usize,
            d as usize,
            1,
        );
    }
}

#[kernel]
pub unsafe fn q4r_ple_gate_rows(
    kv: *const f32,
    x: *const f32,
    nk: *const f32,
    nq: *const f32,
    nc: *const f32,
    gated: *mut f32,
    out: *mut f32,
    h: u32,
    c: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    let t = by();
    let off = t * h as usize * c as usize;
    unsafe {
        ple_gate(
            kv.add(off + t * h as usize),
            x.add(off),
            nk,
            nq,
            nc,
            gated.add(off),
            out.add(off),
            h as usize,
            c as usize,
            eps,
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
    }
}
#[kernel]
pub unsafe fn q4r_ple_conv_rows(
    x: *mut f32,
    gated: *const f32,
    normed: *const f32,
    state: *mut f32,
    w: *const f32,
    width: u32,
    k: u32,
    d: u32,
    m: u32,
) {
    unsafe {
        ple_conv(
            x,
            gated,
            normed,
            state,
            w,
            width as usize,
            k as usize,
            d as usize,
            m as usize,
        );
    }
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
        let first = tid() * 8;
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
        let inv = rsq(block::<false>(sum, tmp) / h as f32 + eps);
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
pub unsafe fn q4r_hc_down(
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
    let off = by() * h;
    unsafe {
        let gain = if mode == 1 { *gains.add(by()) } else { 0. };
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
        let r = warp();
        if r < rows as usize {
            let dot = dense(w.add(r * h * c as usize + off), xn, h);
            if lane() == 0 {
                *partial.add(r * c as usize + by()) = dot * inv;
            }
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_prep_rows(
    state: *mut f32,
    branch: *const f32,
    gains: *const f32,
    stride: u32,
    add: u32,
    norm: *const f32,
    normed: *mut f32,
    xn: *mut f32,
    inverse: *mut f32,
    h: u32,
    c: u32,
    eps: f32,
) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    let h = h as usize;
    let row = by() * c as usize + bx();
    let off = row * h;
    unsafe {
        let gain = if add != 0 {
            *gains.add(by() * stride as usize + bx())
        } else {
            0.
        };
        let inv = mix_stream(
            state.add(off),
            branch.add(by() * h),
            gain,
            add != 0,
            norm.add(bx() * h),
            xn.add(off),
            state.add(off),
            normed.add(off),
            true,
            h,
            eps,
            SharedArray::as_raw_mut_ptr(&raw mut TMP),
        );
        if tid() == 0 {
            *inverse.add(row) = inv;
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_dots_rows(
    w: *const u16,
    xn: *const f32,
    inv: *const f32,
    out: *mut f32,
    rows: u32,
    h: u32,
    c: u32,
    m: u32,
) {
    let first = (by() * size() + tid()) / 32 * 4;
    let stream = thread::blockIdx_z() as usize;
    let h = h as usize;
    let c = c as usize;
    // Sharing weights pays for its register cost on four or more tokens.
    // Use the actual tile length, including a short final prefill tile.
    if h == 2048 && c == 4 && bx() * 8 + 4 <= m as usize && (w as usize | xn as usize) & 15 == 0 {
        let start = bx() * 8;
        let mut r = first;
        while r < (first + 4).min(rows as usize) {
            let mut sums = [0.0f32; 8];
            let mut j = lane() * 8;
            while j < 2048 {
                let weights = unsafe { weights8(w.add((r * 4 + stream) * 2048 + j)) };
                let mut a = 0;
                #[unroll]
                while a < 8 {
                    let t = start + a;
                    if t < m as usize {
                        sums[a] =
                            unsafe { dot8(weights, xn.add((t * 4 + stream) * 2048 + j), sums[a]) };
                    }
                    a += 1;
                }
                j += 256;
            }
            let mut a = 0;
            #[unroll]
            while a < 8 {
                let t = start + a;
                if t < m as usize {
                    let dot = reduce::<false>(sums[a]);
                    if lane() == 0 {
                        unsafe {
                            *out.add((t * rows as usize + r) * 4 + stream) =
                                dot * *inv.add(t * 4 + stream);
                        }
                    }
                }
                a += 1;
            }
            r += 1;
        }
        return;
    }
    let mut r = first;
    while r < (first + 4).min(rows as usize) {
        let mut t = bx() * 8;
        while t < (bx() * 8 + 8).min(m as usize) {
            unsafe {
                let dot = dense(w.add((r * c + stream) * h), xn.add((t * c + stream) * h), h);
                if lane() == 0 {
                    *out.add((t * rows as usize + r) * c + stream) = dot * *inv.add(t * c + stream);
                }
            }
            t += 1;
        }
        r += 1;
    }
}
#[device]
unsafe fn combine(p: *const f32, c: usize, r: usize, split: u32, inv: f32) -> f32 {
    let mut val = 0.;
    let mut j = 0;
    while j < c {
        unsafe {
            val += *p.add(j);
        }
        j += 1;
    }
    finish(val, 1, r, split, inv)
}
#[kernel]
pub unsafe fn q4r_hc_combine_rows(
    partial: *const f32,
    low: *mut f32,
    stride: u32,
    rows: u32,
    c: u32,
    split: u32,
    inv: f32,
    m: u32,
) {
    let i = idx();
    let r = i % rows as usize;
    let t = i / rows as usize;
    if t < m as usize {
        unsafe {
            *low.add(t * stride as usize + r) =
                combine(partial.add(i * c as usize), c as usize, r, split, inv);
        }
    }
}
#[device]
unsafe fn up(
    w: *const u16,
    low: *const f32,
    normed: *const f32,
    mixed: *mut f32,
    h: usize,
    c: usize,
    k: usize,
) {
    let i = warp();
    if i >= h {
        return;
    }
    unsafe {
        let mut acc = 0.;
        let mut j = 0;
        while j < c {
            let r = j * h + i;
            let v = dense(w.add(r * k), low, k);
            acc = fm(sigmoid(v), *normed.add(r), acc);
            j += 1;
        }
        if lane() == 0 {
            *mixed.add(i) = acc / c as f32;
        }
    }
}
#[kernel]
pub unsafe fn q4r_hc_up(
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
        let mut r = tid();
        while r < rows as usize {
            let v = combine(p.add(r * c as usize), c as usize, r, k, inv);
            *low.add(r) = v;
            if bx() == 0 {
                *out.add(r) = v;
            }
            r += size();
        }
        thread::sync_threads();
        up(w, low, normed, mixed, h as usize, c as usize, k as usize);
    }
}
#[kernel]
pub unsafe fn q4r_hc_up_combine_rows(
    w: *const u16,
    low: *const f32,
    stride: u32,
    normed: *const f32,
    mixed: *mut f32,
    h: u32,
    c: u32,
    k: u32,
    m: u32,
) {
    // The four-stream verifier repeatedly reads the same 256-column
    // up projection. One warp lane owns eight weights for each stream.
    let i = warp();
    if i >= h as usize {
        return;
    }
    if k == 256 && c == 4 && (w as usize | low as usize | (stride as usize * 4)) & 15 == 0 {
        unsafe {
            let mut weights = [[0u32; 4]; 4];
            let mut s = 0;
            #[unroll]
            while s < 4 {
                weights[s] = weights8(w.add((s * h as usize + i) * 256 + lane() * 8));
                s += 1;
            }
            let mut t = by() * 8;
            while t < (by() * 8 + 8).min(m as usize) {
                let mut acc = 0.;
                let mut s = 0;
                #[unroll]
                while s < 4 {
                    let v = dot8(weights[s], low.add(t * stride as usize + lane() * 8), 0.);
                    let gate = sigmoid(reduce::<false>(v));
                    acc = fm(gate, *normed.add((t * 4 + s) * h as usize + i), acc);
                    s += 1;
                }
                if lane() == 0 {
                    *mixed.add(t * h as usize + i) = acc * 0.25;
                }
                t += 1;
            }
        }
        return;
    }
    let mut t = by() * 8;
    while t < (by() * 8 + 8).min(m as usize) {
        unsafe {
            up(
                w,
                low.add(t * stride as usize),
                normed.add(t * h as usize * c as usize),
                mixed.add(t * h as usize),
                h as usize,
                c as usize,
                k as usize,
            );
        }
        t += 1;
    }
}
#[kernel]
pub unsafe fn q4m_add(hc: *mut f32, embedding: *const f32) {
    let i = idx();
    unsafe {
        *hc.add(i) += *embedding.add(i / 8192 * 2048 + i % 2048);
    }
}
#[kernel]
pub unsafe fn q4m_experts(
    w: *const u16,
    d2: *const u16,
    scales: *const u16,
    ids: *const u32,
    x: *const f32,
    out: *mut f32,
    rows: u32,
    k: u32,
    stride: u32,
    packed: u32,
) {
    let slot = by();
    let r = warp();
    let k = k as usize;
    let rows = rows as usize;
    unsafe {
        let expert = *ids.add(slot) as usize;
        let input = x.add(slot * stride as usize);
        let value = if packed == 0 {
            dense(w.add((expert * rows + r) * k), input, k)
        } else {
            let plane = rows * (k / 8);
            let mut chunk = lane();
            let mut sum = 0.;
            while chunk < k / 8 {
                let p = (2 * expert * rows + r) * (k / 8) + chunk;
                let a = *d2.add(p) as u32;
                let b = *d2.add(p + plane) as u32;
                let lo = half(*scales.add(p / 16));
                let hi = half(*scales.add((p + plane) / 16));
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    let u = ((a >> (2 * i)) & 3) as f32 - 1.;
                    let v = ((b >> (2 * i)) & 3) as f32 - 1.;
                    sum = fm(fm(lo, u, hi * v), *input.add(chunk * 8 + i), sum);
                    i += 1;
                }
                chunk += 32;
            }
            reduce::<false>(sum)
        };
        if lane() == 0 {
            *out.add(slot * rows + r) = value;
        }
    }
}

// B3 descriptors: four device addresses then eight u32 fields. Fast path
// only for host-verified uniform maps, 256 columns/tile and G128 scales.
#[device]
unsafe fn lut(ptr: *mut u32) {
    unsafe {
        let mut i = tid();
        while i < 256 {
            let v = i as u32;
            *ptr.add(i) =
                v % 3 | (v / 3 % 3) << 2 | (v / 9 % 3) << 4 | (v / 27 % 3) << 6 | (v / 81 % 3) << 8;
            i += size();
        }
        thread::sync_threads();
    }
}
#[device]
unsafe fn salt(x: *const f32, d: *const u64, row: usize, k: usize, table: *const u32) -> f32 {
    unsafe {
        let tiles = (*d.add(4) >> 32) as usize;
        let planes = (*d.add(5) as u32) as usize / tiles;
        let per_row = k / 256 * planes;
        let first = row * per_row;
        let w = (*d as *const u32).add(first * 13);
        let s = (*d.add(1) as *const u16).add(first * 2);
        let mut sum = 0.;
        let mut i = lane();
        while i < per_row * 13 {
            let pt = i / 13;
            let word = i % 13;
            let codes = *w.add(i);
            let a = x.add((pt / planes) * 256 + word * 20);
            let mut low = 0.;
            let mut high = 0.;
            let mut byte = 0;
            #[unroll]
            while byte < 4 {
                let digits = *table.add(((codes >> (8 * byte)) & 255) as usize);
                let mut j = 0;
                #[unroll]
                while j < 5 {
                    let index = byte * 5 + j;
                    let trit = f32::from_bits(0x4b000000 | ((digits >> (2 * j)) & 3)) - 8388609.;
                    let value = if index >= 16 && word == 12 {
                        0.
                    } else {
                        *a.add(index)
                    };
                    if index < 8 {
                        low = fm(trit, value, low);
                    } else {
                        high = fm(trit, value, high);
                    }
                    j += 1;
                }
                byte += 1;
            }
            let l = half(*s.add(2 * pt));
            let h = half(*s.add(2 * pt + 1));
            sum = fm(if word <= 6 { l } else { h }, low, sum);
            sum = fm(if word <= 5 { l } else { h }, high, sum);
            i += 32;
        }
        reduce::<false>(sum)
    }
}
#[device]
unsafe fn fused(
    x: *const f32,
    tensors: *const u64,
    count: u32,
    rows: u32,
    k: u32,
    m: u32,
    table: *mut u32,
) {
    unsafe {
        lut(table);
        let r = warp();
        if r >= rows as usize {
            return;
        }
        let mut i = 0;
        while i + 1 < count as usize && r >= *tensors.add(8 * i + 15) as u32 as usize {
            i += 1;
        }
        let d = tensors.add(8 * i);
        let local = r - *d.add(7) as u32 as usize;
        let out = *d.add(3) as *mut f32;
        let pitch = *d.add(4) as u32 as usize;
        let mut t = by() * 8;
        while t < (by() * 8 + 8).min(m as usize) {
            let dot = salt(x.add(t * k as usize), d, local, k as usize, table);
            if lane() == 0 {
                *out.add(t * pitch + local) = dot;
            }
            t += 1;
        }
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_f32_multi(
    x: *const f32,
    tensors: *const u64,
    count: u32,
    rows: u32,
    k: u32,
    _bytes: u32,
) {
    static mut TABLE: SharedArray<u32, 256> = SharedArray::UNINIT;
    unsafe {
        fused(
            x,
            tensors,
            count,
            rows,
            k,
            1,
            SharedArray::as_raw_mut_ptr(&raw mut TABLE),
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_rows_f32(
    x: *const f32,
    tensors: *const u64,
    count: u32,
    rows: u32,
    k: u32,
    _bytes: u32,
    m: u32,
) {
    static mut TABLE: SharedArray<u32, 256> = SharedArray::UNINIT;
    unsafe {
        fused(
            x,
            tensors,
            count,
            rows,
            k,
            m,
            SharedArray::as_raw_mut_ptr(&raw mut TABLE),
        );
    }
}
#[device]
unsafe fn is_p2(d: *const u64, k: u32) -> bool {
    unsafe {
        let tiles = *d.add(4) >> 32;
        (k == 512 || k == 2048) && *d.add(5) as u32 as u64 == tiles * 2
    }
}

// The two G128 scales change inside word 6. Each tile is a single
// 26-word stream (two planes) with the same lane order as salt().
// Decode a word once for all active slots. Do not round a per-plane
// subtotal or materialize the reconstructed weights.
#[device]
unsafe fn p2_expert<const N: usize>(
    x: *const f32,
    d: *const u64,
    out: *mut f32,
    slots: [u32; N],
    n: usize,
    row: usize,
    local: usize,
    rows: u32,
    group: u32,
    stride: u32,
    k: u32,
    table: *const u32,
) {
    unsafe {
        let mut offsets = [0usize; N];
        let mut r = 0;
        #[unroll]
        while r < N {
            offsets[r] = (slots[r] / group) as usize * stride as usize;
            r += 1;
        }
        let tiles = k as usize / 256;
        let first = row * tiles;
        let w = (*d as *const u32).add(first * 26);
        let s = (*d.add(1) as *const u16).add(first * 4);
        let mut sums = [0.0f32; N];
        let mut i = lane();
        while i < tiles * 26 {
            let plane = i / 13;
            let word = i % 13;
            let code = *w.add(i);
            let offset = (plane / 2) * 256 + word * 20;
            let mut digits = [0u32; 4];
            let mut b = 0;
            #[unroll]
            while b < 4 {
                digits[b] = *table.add(((code >> (b * 8)) & 255) as usize);
                b += 1;
            }
            let l = half(*s.add(plane * 2));
            let h = half(*s.add(plane * 2 + 1));
            // Two slots share the unpacked digits. Vectorize full quads
            // only. The padded tail of word 12 has no activation storage.
            let mut low = [0.0f32; N];
            let mut high = [0.0f32; N];
            let mut q = 0;
            #[unroll]
            while q < 5 {
                let mut trits = [0.0; 4];
                let mut z = 0;
                #[unroll]
                while z < 4 {
                    let j = q * 4 + z;
                    let digit = (digits[j / 5] >> (2 * (j % 5))) & 3;
                    trits[z] = f32::from_bits(0x4b000000 | digit) - 8388609.;
                    z += 1;
                }
                let mut r = 0;
                #[unroll]
                while r < N {
                    if r < n {
                        let values = if word == 12 && q == 4 {
                            [0.; 4]
                        } else {
                            let ptr = x.add(offsets[r] + offset + q * 4);
                            let (a, b, c, d): (f32, f32, f32, f32);
                            ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") ptr);
                            [a, b, c, d]
                        };
                        let mut z = 0;
                        #[unroll]
                        while z < 4 {
                            if q < 2 {
                                low[r] = fm(trits[z], values[z], low[r]);
                            } else {
                                high[r] = fm(trits[z], values[z], high[r]);
                            }
                            z += 1;
                        }
                    }
                    r += 1;
                }
                q += 1;
            }
            let mut r = 0;
            #[unroll]
            while r < N {
                sums[r] = fm(if word <= 6 { l } else { h }, low[r], sums[r]);
                sums[r] = fm(if word <= 5 { l } else { h }, high[r], sums[r]);
                r += 1;
            }
            i += 32;
        }
        let mut i = 0;
        #[unroll]
        while i < N {
            if i < n {
                let dot = reduce::<false>(sums[i]);
                if lane() == 0 {
                    *out.add(slots[i] as usize * rows as usize + local) = dot;
                }
            }
            i += 1;
        }
    }
}
#[device]
unsafe fn expert(
    x: *const f32,
    d: *const u64,
    out: *mut f32,
    slot: u32,
    id: u32,
    local: usize,
    rows: u32,
    experts: u32,
    group: u32,
    stride: u32,
    k: u32,
    table: *const u32,
) {
    unsafe {
        if id < experts && stride % 4 == 0 && (x as usize) % 16 == 0 && is_p2(d, k) {
            p2_expert(
                x,
                d,
                out,
                [slot],
                1,
                id as usize * rows as usize + local,
                local,
                rows,
                group,
                stride,
                k,
                table,
            );
            return;
        }
        let value = if id >= experts {
            f32::NAN
        } else {
            salt(
                x.add((slot / group) as usize * stride as usize),
                d,
                id as usize * rows as usize + local,
                k as usize,
                table,
            )
        };
        if lane() == 0 {
            *out.add(slot as usize * rows as usize + local) = value;
        }
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_f32_experts(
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
    static mut TABLE: SharedArray<u32, 256> = SharedArray::UNINIT;
    unsafe {
        let table = SharedArray::as_raw_mut_ptr(&raw mut TABLE);
        lut(table);
        let slot = warp() / rows as usize;
        if slot < slots as usize {
            expert(
                x,
                d,
                out,
                slot as u32,
                *ids.add(slot),
                warp() % rows as usize,
                rows,
                experts,
                group,
                stride,
                k,
                table,
            );
        }
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_rows_experts(
    x: *const f32,
    d: *const u64,
    items: *const u32,
    count: *const u32,
    ids: *const u32,
    out: *mut f32,
    rows: u32,
    experts: u32,
    group: u32,
    stride: u32,
    k: u32,
    _bytes: u32,
) {
    static mut TABLE: SharedArray<u32, 256> = SharedArray::UNINIT;
    unsafe {
        if by() >= *count as usize {
            return;
        }
        let table = SharedArray::as_raw_mut_ptr(&raw mut TABLE);
        lut(table);
        if warp() >= rows as usize {
            return;
        }
        let item = items.add(3 * by());
        let mut j = 0;
        let count = (*item.add(2)).min(8);
        if count > 1 && *item < experts && stride % 4 == 0 && (x as usize) % 16 == 0 && is_p2(d, k)
        {
            while j < count {
                let n = (count - j).min(2);
                let start = (*item.add(1) + j) as usize;
                let slots = [*ids.add(start), *ids.add(start + (n - 1) as usize)];
                p2_expert(
                    x,
                    d,
                    out,
                    slots,
                    n as usize,
                    *item as usize * rows as usize + warp(),
                    warp(),
                    rows,
                    group,
                    stride,
                    k,
                    table,
                );
                j += n;
            }
            return;
        }
        while j < count {
            let slot = *ids.add((*item.add(1) + j) as usize);
            expert(
                x,
                d,
                out,
                slot,
                *item,
                warp(),
                rows,
                experts,
                group,
                stride,
                k,
                table,
            );
            j += 1;
        }
    }
}
