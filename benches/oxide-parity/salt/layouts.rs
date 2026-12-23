//! Standalone execution-layout probes. The checkpoint always stays D2.
//! One warp owns a row and two adjacent tokens. The CPU launcher validates
//! whole 256-column tiles, short token tails and natural alignment.
use cuda_device::{device, kernel, ptx_asm, thread};

#[device]
fn scale(x: u16) -> f32 {
    let f: f32;
    unsafe {
        ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") f,in("h") x,options(register_only));
    }
    f
}

#[device]
fn fma(x: f32, y: f32, z: f32) -> f32 {
    let f: f32;
    unsafe {
        ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") f,in("f") x,in("f") y,in("f") z,options(register_only));
    }
    f
}

#[device]
fn sum(mut v: f32) -> f32 {
    let mut i = 0u32;
    #[unroll]
    while i < 5 {
        let other: f32;
        let off = 16u32 >> i;
        unsafe {
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") v,in("r") off);
        }
        v += other;
        i += 1;
    }
    v
}

#[device]
unsafe fn window<const P: usize, const L: usize>(
    w: *const u8,
    tile: usize,
    plane: usize,
    word: usize,
) -> u64 {
    unsafe {
        if L == 0 {
            *w.cast::<u32>().add((tile * P + plane) * 13 + word) as u64
        } else if L == 1 {
            *w.cast::<u32>().add((tile * 13 + word) * P + plane) as u64
        } else if L == 2 {
            // A 20-trit window spans at most two aligned loads. The last
            // window has only 16 trits and ends at the allocation boundary.
            let ptr = w
                .cast::<u32>()
                .add((tile * P + plane) * 16 + (word * 5) / 4);
            let low = *ptr as u64;
            let high = if word == 12 { 0 } else { *ptr.add(1) as u64 };
            (low | high << 32) >> ((word % 4) * 8)
        } else {
            // Four u16 words, each holding five pairs of ternary digits.
            *w.cast::<u64>().add(tile * 13 + word)
        }
    }
}

#[inline(always)]
fn digit<const L: usize>(bits: u64, plane: usize, col: usize) -> u32 {
    if L == 2 {
        return (bits >> (col * 2)) as u32 & 3;
    }
    if L == 3 {
        let code = (bits >> (col / 5 * 16)) as u16 as u32;
        let pair = code / [1, 9, 81, 729, 6561][col % 5] % 9;
        return if plane == 0 { pair % 3 } else { pair / 3 };
    }
    let code = (bits >> (col / 5 * 8)) as u8 as u32;
    code / [1, 3, 9, 27, 81][col % 5] % 3
}

#[inline(always)]
unsafe fn dp4(acc: i32, a: u32, b: u32) -> i32 {
    let v: i32;
    unsafe {
        ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;",out("=r") v,in("r") a,in("r") b,in("r") acc,options(register_only));
    }
    v
}

#[device]
unsafe fn rows<const P: usize, const L: usize, const INT: bool>(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    let t = thread::threadIdx_x() as usize;
    let row = (thread::blockIdx_x() as usize * thread::blockDim_x() as usize + t) / 32;
    let first = thread::blockIdx_y() as usize * 2;
    if row >= n as usize || first >= m as usize {
        return;
    }
    let tiles = k as usize / 256;
    let mut acc = [0.0f32; 2];
    let mut i = t % 32;
    unsafe {
        while i < tiles * P * 13 {
            let segment = i / 13;
            let word = i % 13;
            let tile = segment / P;
            let plane = segment % P;
            let at = row * tiles + tile;
            let code = window::<P, L>(w, at, plane, word);
            let low = scale(*scales.add((at * P + plane) * 2 + usize::from(word > 6)));
            let high = scale(*scales.add((at * P + plane) * 2 + usize::from(word > 5)));
            let mut partial = [[0.0; 2]; 2];
            let mut integer = [[0i32; 2]; 2];
            let mut q = 0;
            #[unroll]
            while q < 5 {
                if word != 12 || q != 4 {
                    let mut trits = [0.0f32; 4];
                    let mut signed = 0u32;
                    let mut j = 0;
                    #[unroll]
                    while j < 4 {
                        let digits = digit::<L>(code, plane, q * 4 + j);
                        trits[j] = f32::from_bits(0x4b000000 | digits) - 8388609.;
                        signed |= ((digits.wrapping_sub(1)) & 255) << (8 * j);
                        j += 1;
                    }
                    let mut r = 0;
                    #[unroll]
                    while r < 2 {
                        if first + r < m as usize {
                            let offset = (first + r) * k as usize + tile * 256 + word * 20 + q * 4;
                            let g = usize::from(q >= 2);
                            if INT {
                                integer[r][g] =
                                    dp4(integer[r][g], signed, *x.add(offset).cast::<u32>());
                            } else {
                                let ptr = x.cast::<f32>().add(offset);
                                let (a, b, c, d): (f32, f32, f32, f32);
                                ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") ptr);
                                let v = fma(trits[0], a, partial[r][g]);
                                let v = fma(trits[1], b, v);
                                let v = fma(trits[2], c, v);
                                partial[r][g] = fma(trits[3], d, v);
                            }
                        }
                        r += 1;
                    }
                }
                q += 1;
            }
            let mut r = 0;
            #[unroll]
            while r < 2 {
                let a = if INT {
                    integer[r][0] as f32
                } else {
                    partial[r][0]
                };
                let b = if INT {
                    integer[r][1] as f32
                } else {
                    partial[r][1]
                };
                acc[r] = fma(low, a, acc[r]);
                acc[r] = fma(high, b, acc[r]);
                r += 1;
            }
            i += 32;
        }
        let mut r = 0;
        #[unroll]
        while r < 2 {
            if first + r < m as usize {
                let result = sum(acc[r]);
                if t % 32 == 0 {
                    *y.add((first + r) * n as usize + row) = result;
                }
            }
            r += 1;
        }
    }
}

#[kernel]
pub unsafe fn b3_p1(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<1, 0, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn interleaved_p1(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<1, 1, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn d2_p1(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<1, 2, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn dot_p1(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<1, 2, true>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn b3_p2(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<2, 0, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn interleaved_p2(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<2, 1, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn d2_p2(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<2, 2, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn b9_p2(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<2, 3, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn dot_p2(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<2, 2, true>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn b3_p3(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<3, 0, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn interleaved_p3(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<3, 1, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn d2_p3(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<3, 2, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn dot_p3(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<3, 2, true>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn b3_p4(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<4, 0, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn interleaved_p4(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<4, 1, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn d2_p4(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<4, 2, false>(x, w, scales, y, n, k, m);
    }
}

#[kernel]
pub unsafe fn dot_p4(
    x: *const u8,
    w: *const u8,
    scales: *const u16,
    y: *mut f32,
    n: u32,
    k: u32,
    m: u32,
) {
    unsafe {
        rows::<4, 2, true>(x, w, scales, y, n, k, m);
    }
}
