// TQ2 rows contain two 128-trit stripes and a binary16 scale per block.
// Tiled launches use X for columns and Y for activation rows.
use cuda_device::{device, kernel, ptx_asm, thread};

#[inline(always)]
unsafe fn trit(w: *const u8, i: usize) -> i32 {
    unsafe {
        ((*w.add(i / 256 * 66 + i / 128 % 2 * 32 + i % 32) >> (2 * (i / 32 % 4))) & 3) as i32 - 1
    }
}
#[inline(always)]
unsafe fn tq1(w: *const u8, i: usize) -> i32 {
    let e = i % 256;
    let (b, s) = if e < 160 {
        (e % 32, e / 32)
    } else if e < 240 {
        (32 + e % 16, (e - 160) / 16)
    } else {
        (48 + e % 4, (e - 240) / 4)
    };
    let mul = match s {
        0 => 1,
        1 => 3,
        2 => 9,
        3 => 27,
        _ => 81,
    };
    unsafe { ((*w.add(i / 256 * 54 + b) as i32 * mul & 255) * 3 >> 8) - 1 }
}
#[inline(always)]
unsafe fn skip(bitmap: *const u32, words: i32, col: usize, i: usize) -> bool {
    unsafe {
        !bitmap.is_null()
            && (*bitmap.add(col * words as usize + i / 8192) & (1 << (i / 256 % 32))) != 0
    }
}
#[device]
fn coords() -> (usize, usize, usize) {
    let t = thread::threadIdx_x() as usize;
    (
        thread::blockIdx_y() as usize,
        (thread::blockIdx_x() as usize * thread::blockDim_x() as usize + t) / 32,
        t % 32,
    )
}
#[device]
fn warp32(mut v: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        let x: f32;
        unsafe {
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") x,in("f") v,in("r") off);
        }
        v += x;
        off /= 2;
    }
    v
}
#[device]
fn warp64(mut v: f64) -> f64 {
    let mut off = 16u32;
    while off > 0 {
        let bits = v.to_bits();
        let (lo, hi): (u32, u32);
        unsafe {
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") lo,in("r") bits as u32,in("r") off);
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") hi,in("r") (bits>>32) as u32,in("r") off);
        }
        v += f64::from_bits((hi as u64) << 32 | lo as u64);
        off /= 2;
    }
    v
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm(
    a: *const f32,
    w: *const u8,
    s: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= m as usize * n {
        return;
    }
    unsafe {
        let mut sum = 0.0;
        let row = w.add(i % n * rb as usize);
        for j in 0..k {
            let v = *a.add(i / n * k + j);
            match trit(row, j) {
                1 => sum += v,
                -1 => sum -= v,
                _ => {}
            }
        }
        *out.add(i) = sum * *s.add(i % n);
    }
}
#[device]
unsafe fn float_tile<const DOUBLE: bool>(
    a: *const f32,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    bm: *const u32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
    words: i32,
) {
    let (r, c, l) = coords();
    let (n, k) = (n as usize, k as usize);
    if r >= m as usize || c >= n {
        return;
    }
    unsafe {
        let row = w.add(c * rb as usize);
        let mut wide = 0.0f64;
        let mut fast = 0.0f32;
        let mut j = l;
        while j < k {
            if !skip(bm, words, c, j) {
                let v = *a.add(r * k + j);
                let d = trit(row, j);
                if DOUBLE {
                    match d {
                        1 => wide += v as f64,
                        -1 => wide -= v as f64,
                        _ => {}
                    }
                } else {
                    fast += v * d as f32;
                }
            }
            j += 32;
        }
        let mut result = if DOUBLE {
            (warp64(wide) * *s.add(c) as f64) as f32
        } else {
            warp32(fast) * *s.add(c)
        };
        if !sa.is_null() {
            result *= *sa.add(r);
        }
        if l == 0 {
            *out.add(r * n + c) = result;
        }
    }
}

#[kernel]
pub unsafe fn salt_mpgemm_tiled_f32(
    a: *const f32,
    w: *const u8,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
    planes: i32,
    stride: i64,
) {
    let (r, c, l) = coords();
    let (n, k) = (n as usize, k as usize);
    if r >= m as usize || c >= n {
        return;
    }
    unsafe {
        let mut sum = 0.0f32;
        for plane in 0..planes as usize {
            let row = w.add(plane * stride as usize + c * rb as usize);
            let mut j = l;
            while j < k {
                let p = row.add(j / 256 * 66 + 64);
                let bits = *p as u16 | ((*p.add(1) as u16) << 8);
                let scale: f32;
                ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") scale,in("h") bits,options(register_only));
                sum += *a.add(r * k + j) * trit(row, j) as f32 * scale;
                j += 32;
            }
        }
        let result = warp32(sum);
        if l == 0 {
            *out.add(r * n + c) = result;
        }
    }
}

#[device]
unsafe fn int_tile<const TQ1: bool>(
    a: *const i8,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    bm: *const u32,
    res: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
    words: i32,
) {
    let (r, c, l) = coords();
    let (n, k) = (n as usize, k as usize);
    if r >= m as usize || c >= n {
        return;
    }
    unsafe {
        let row = w.add(c * rb as usize);
        let mut sum = 0i32;
        let mut j = 0;
        while j < k / 256 {
            if !skip(bm, words, c, j * 256) {
                let mut half = 0;
                #[unroll]
                while half < 2 {
                    let i = j * 256 + half * 128 + l * 4;
                    let mut word = 0u32;
                    let mut b = 0;
                    #[unroll]
                    while b < 4 {
                        let d = if TQ1 {
                            tq1(row, i + b)
                        } else {
                            trit(row, i + b)
                        };
                        word |= (d as u8 as u32) << (8 * b);
                        b += 1;
                    }
                    let v = *a.add(r * k + i).cast::<u32>();
                    let next: i32;
                    ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;",out("=r") next,in("r") word,in("r") v,in("r") sum,options(register_only));
                    sum = next;
                    half += 1;
                }
            }
            j += 1;
        }
        let mut i = k / 256 * 256 + l;
        while i < k {
            if !skip(bm, words, c, i) {
                let d = if TQ1 { tq1(row, i) } else { trit(row, i) };
                sum += d * *a.add(r * k + i) as i32;
            }
            i += 32;
        }
        finish(sum, s, sa, res, out, r, c, n, l);
    }
}
#[device]
unsafe fn finish(
    mut sum: i32,
    s: *const f32,
    sa: *const f32,
    res: *const f32,
    out: *mut f32,
    r: usize,
    c: usize,
    n: usize,
    l: usize,
) {
    unsafe {
        let mut off = 16u32;
        while off > 0 {
            let x: i32;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") x,in("r") sum,in("r") off);
            sum += x;
            off /= 2;
        }
        if l == 0 {
            let i = r * n + c;
            let v = sum as f32 * *s.add(c) * *sa.add(r);
            *out.add(i) = if res.is_null() { v } else { *res.add(i) + v };
        }
    }
}
#[device]
unsafe fn binary(
    a: *const i8,
    w: *const u8,
    offsets: *const u32,
    s: *const f32,
    sa: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    let (r, c, l) = coords();
    let (n, k) = (n as usize, k as usize);
    if r >= m as usize || c >= n {
        return;
    }
    unsafe {
        let row = w.add(*offsets.add(c) as usize);
        let signs = row.add(k / 8);
        let mut base = 0usize;
        let mut sum = 0i32;
        for block in 0..k / 256 {
            let mask = *row.add(block * 32 + l);
            let count = mask.count_ones();
            let mut prefix = count;
            let mut delta = 1u32;
            while delta < 32 {
                let other: u32;
                ptx_asm!("shfl.sync.up.b32 %0, %1, %2, 0, 0xffffffff;",out("=r") other,in("r") prefix,in("r") delta);
                if l >= delta as usize {
                    prefix += other;
                }
                delta *= 2;
            }
            let mut bit = base + (prefix - count) as usize;
            for j in 0..8 {
                if mask & (1 << j) != 0 {
                    let x = *a.add(r * k + block * 256 + l * 8 + j) as i32;
                    sum += if *signs.add(bit / 8) & (1 << (bit % 8)) != 0 {
                        x
                    } else {
                        -x
                    };
                    bit += 1;
                }
            }
            let total: u32;
            ptx_asm!("shfl.sync.idx.b32 %0, %1, 31, 31, 0xffffffff;",out("=r") total,in("r") prefix);
            base += total as usize;
        }
        finish(sum, s, sa, core::ptr::null(), out, r, c, n, l);
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled(
    a: *const f32,
    w: *const u8,
    s: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        float_tile::<true>(
            a,
            w,
            s,
            core::ptr::null(),
            core::ptr::null(),
            out,
            m,
            n,
            k,
            rb,
            0,
        );
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_scaled(
    a: *const f32,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        float_tile::<true>(a, w, s, sa, core::ptr::null(), out, m, n, k, rb, 0);
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_f32(
    a: *const f32,
    w: *const u8,
    s: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        float_tile::<false>(
            a,
            w,
            s,
            core::ptr::null(),
            core::ptr::null(),
            out,
            m,
            n,
            k,
            rb,
            0,
        );
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_f32_sparse(
    a: *const f32,
    w: *const u8,
    s: *const f32,
    bm: *const u32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
    words: i32,
) {
    unsafe {
        float_tile::<false>(a, w, s, core::ptr::null(), bm, out, m, n, k, rb, words);
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_i8_scaled(
    a: *const i8,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        int_tile::<false>(
            a,
            w,
            s,
            sa,
            core::ptr::null(),
            core::ptr::null(),
            out,
            m,
            n,
            k,
            rb,
            0,
        );
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_i8_scaled_sparse(
    a: *const i8,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    bm: *const u32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
    words: i32,
) {
    unsafe {
        int_tile::<false>(a, w, s, sa, bm, core::ptr::null(), out, m, n, k, rb, words);
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_i8_scaled_residual(
    a: *const i8,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    res: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        int_tile::<false>(a, w, s, sa, core::ptr::null(), res, out, m, n, k, rb, 0);
    }
}
#[kernel]
pub unsafe fn tq1_0_add_mpgemm_tiled_i8_scaled(
    a: *const i8,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        int_tile::<true>(
            a,
            w,
            s,
            sa,
            core::ptr::null(),
            core::ptr::null(),
            out,
            m,
            n,
            k,
            rb,
            0,
        );
    }
}
#[kernel]
pub unsafe fn tq1_0_add_mpgemm_tiled_i8_scaled_residual(
    a: *const i8,
    w: *const u8,
    s: *const f32,
    sa: *const f32,
    res: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    rb: i32,
) {
    unsafe {
        int_tile::<true>(a, w, s, sa, core::ptr::null(), res, out, m, n, k, rb, 0);
    }
}
#[kernel]
pub unsafe fn tb1_mpgemm_tiled_i8_scaled(
    a: *const i8,
    w: *const u8,
    offsets: *const u32,
    s: *const f32,
    sa: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    unsafe {
        binary(a, w, offsets, s, sa, out, m, n, k);
    }
}
#[kernel]
pub unsafe fn tb1_mpgemm_lut_i8_scaled(
    a: *const i8,
    w: *const u8,
    offsets: *const u32,
    s: *const f32,
    sa: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    unsafe {
        binary(a, w, offsets, s, sa, out, m, n, k);
    }
}
