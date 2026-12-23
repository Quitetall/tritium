// Fast-tier B3 tensor cores. One warp owns 16 weight rows, iterating over
// groups of eight activations. Both split layouts are private to this module.
// All paths respect the host's 64-byte descriptor and split-K output layout.
use cuda_device::{SharedArray, device, kernel, ptx_asm, thread};

#[inline(always)]
fn to_half(x: f32) -> u16 {
    let h: u16;
    unsafe {
        ptx_asm!("cvt.rn.f16.f32 %0, %1;",out("=h") h,in("f") x,options(register_only));
    }
    h
}
#[inline(always)]
fn from_half(h: u16) -> f32 {
    let x: f32;
    unsafe {
        ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") x,in("h") h,options(register_only));
    }
    x
}
#[inline(always)]
fn pair(a: u16, b: u16) -> u32 {
    a as u32 | ((b as u32) << 16)
}
#[inline(always)]
unsafe fn field(d: *const u64, i: usize) -> usize {
    unsafe { *d.cast::<u32>().add(8 + i) as usize }
}
#[inline(always)]
unsafe fn tensor(d: *const u64, count: u32, row: usize) -> *const u64 {
    let mut p = d;
    unsafe {
        for _ in 1..count {
            if row < field(p.add(8), 6) {
                break;
            }
            p = p.add(8);
        }
    }
    p
}
#[inline(always)]
unsafe fn planes(d: *const u64, tile: usize) -> usize {
    unsafe {
        let b = if tile / 4 < field(d, 3) {
            *(*d.add(2) as *const u8).add(tile / 4) as usize
        } else {
            field(d, 5)
        };
        (((b >> (tile % 4 * 2)) & 3) + 1) % 4
    }
}
#[inline(always)]
unsafe fn rank(d: *const u64, tile: usize) -> usize {
    let chunk = tile / 256;
    let mut sum = 0;
    unsafe {
        if chunk != 0 {
            let ptr = (*d.add(2) as *const u8).add(field(d, 3) + (chunk - 1) * 4);
            for j in 0..4 {
                sum |= (*ptr.add(j) as usize) << (8 * j);
            }
        }
        for i in chunk * 256..tile {
            sum += planes(d, i);
        }
    }
    sum
}
#[inline(always)]
unsafe fn trit(p: *const u8, i: usize) -> i32 {
    let div = match i % 5 {
        0 => 1,
        1 => 3,
        2 => 9,
        3 => 27,
        _ => 81,
    };
    (unsafe { *p.add(i / 5) } as i32 / div) % 3 - 1
}

#[kernel]
pub unsafe fn salt_v2_mma_split_act(
    a: *const f32,
    hi: *mut u16,
    lo: *mut u16,
    scale: *mut f32,
    m: u32,
    k: u32,
) {
    let row = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let k = k as usize;
    static mut PEAK: SharedArray<f32, 256> = SharedArray::UNINIT;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut PEAK);
        let mut peak = 0.0f32;
        if row < m as usize {
            let mut i = lane;
            while i < k {
                peak = peak.max((*a.add(row * k + i)).abs());
                i += 256;
            }
        }
        *tmp.add(lane) = peak;
        thread::sync_threads();
        let mut step = 128;
        while step > 0 {
            if lane < step {
                *tmp.add(lane) = (*tmp.add(lane)).max(*tmp.add(lane + step));
            }
            thread::sync_threads();
            step /= 2;
        }
        let e = ((*tmp).to_bits() >> 23).saturating_sub(140).min(126);
        let down = f32::from_bits((127 - e) << 23);
        if lane == 0 && thread::blockIdx_y() == 0 {
            *scale.add(row) = f32::from_bits((127 + e) << 23);
        }
        let mut tile = thread::blockIdx_y() as usize;
        while tile < k / 256 {
            let i = row * k + tile * 256 + lane;
            let x = if row < m as usize {
                *a.add(i) * down
            } else {
                0.0
            };
            let h = to_half(x);
            *hi.add(i) = h;
            *lo.add(i) = to_half(x - from_half(h));
            tile += thread::gridDim_y() as usize;
        }
    }
}

// Quantize each 128-wide group to signed 23-bit precision. The centered
// radix-256 decomposition keeps each signed digit in [-128,127].
#[device]
unsafe fn group_scale(a: *const f32) -> (f32, f32) {
    let lane = thread::threadIdx_x() as usize % 32;
    let mut peak = 0u32;
    unsafe {
        for j in 0..4 {
            peak = peak.max((*a.add(lane * 4 + j)).to_bits() & 0x7fffffff);
        }
        let bits: u32;
        #[cfg(tritium_sm75)]
        {
            bits = turing_reduce::<false>(peak);
        }
        #[cfg(not(tritium_sm75))]
        ptx_asm!("redux.sync.max.u32 %0, %1, 0xffffffff;",out("=r") bits,in("r") peak);
        let e = (148 - (bits >> 23) as i32).min(126);
        (
            f32::from_bits(((127 + e) as u32) << 23),
            if bits >= 0x7f800000 {
                f32::NAN
            } else {
                f32::from_bits(((127 - e) as u32) << 23)
            },
        )
    }
}
#[inline(always)]
fn quant(x: f32, up: f32) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let q: i32;
    unsafe {
        ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") (x*up),options(register_only));
    }
    q
}
#[kernel]
pub unsafe fn salt_v2_imma2_split_act(
    a: *const f32,
    frags: *mut i32,
    meta: *mut f32,
    m: u32,
    k: u32,
) {
    let t = thread::threadIdx_x() as usize;
    let r = thread::blockIdx_y() as usize * 8 + t / 32;
    if r >= m as usize {
        return;
    }
    let tile = thread::blockIdx_x() as usize;
    unsafe {
        for group in 0..2 {
            let src = a.add(r * k as usize + tile * 256 + group * 128);
            let (up, down) = group_scale(src);
            let at = (tile * 16 + r) * 256 + group * 128;
            if t % 32 == 0 {
                *meta.add((tile * 16 + r) * 4 + group) = down;
            }
            for j in 0..4 {
                let i = t % 32 * 4 + j;
                *frags.add(at + i) = quant(*src.add(i), up);
            }
        }
    }
}
#[cfg(not(tritium_sm75))]
#[inline(always)]
fn mma_i(a: [u32; 4], b: [u32; 2], c: [i32; 4]) -> [i32; 4] {
    let (x, y, z, w): (i32, i32, i32, i32);
    unsafe {
        ptx_asm!("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};",
 out("=r") x,out("=r") y,out("=r") z,out("=r") w,in("r") a[0],in("r") a[1],in("r") a[2],in("r") a[3],in("r") b[0],in("r") b[1],in("r") c[0],in("r") c[1],in("r") c[2],in("r") c[3]);
    }
    [x, y, z, w]
}
#[cfg(tritium_sm75)]
#[inline(always)]
fn mma_i(a: [u32; 4], b: [u32; 2], c: [i32; 4]) -> [i32; 4] {
    turing_i8(a, b, c)
}
#[cfg(not(tritium_sm75))]
#[inline(always)]
fn mma_h(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let (x, y, z, w): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};",
 out("=f") x,out("=f") y,out("=f") z,out("=f") w,in("r") a[0],in("r") a[1],in("r") a[2],in("r") a[3],in("r") b[0],in("r") b[1],in("r") c[0],in("r") c[1],in("r") c[2],in("r") c[3]);
    }
    [x, y, z, w]
}
#[cfg(tritium_sm75)]
#[inline(always)]
fn mma_h(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    turing_half(a, b, c)
}

// Pack the activation fragments in register order. The v2 path uses the
// same quantized integers as the inline path but shares them across CTAs.
#[inline(always)]
unsafe fn limbs<const SPLIT: bool>(
    a: *const f32,
    frags: *const i32,
    row: usize,
    k: usize,
    tile: usize,
    col: usize,
    up: f32,
) -> [u32; 3] {
    let mut words = [0u32; 3];
    for i in 0..4 {
        let x = unsafe {
            if SPLIT {
                *frags.add((tile * 16 + row) * 256 + col + i)
            } else {
                quant(*a.add(row * k + tile * 256 + col + i), up)
            }
        };
        let mid = (x + 128) >> 8;
        let top = (mid + 128) >> 8;
        for (j, v) in [top, mid, x].into_iter().enumerate() {
            words[j] |= (v as u8 as u32) << (i * 8);
        }
    }
    words
}

#[device]
unsafe fn rows<const HALF: bool, const SPLIT: bool>(
    a: *const f32,
    hi: *const u16,
    lo: *const u16,
    scales: *const f32,
    frags: *const i32,
    meta: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    let lane = thread::threadIdx_x() as usize % 32;
    let g = lane / 4;
    let c = lane % 4;
    let first = (thread::blockIdx_x() as usize * 8 + thread::threadIdx_x() as usize / 32) * 16;
    let (m, k, total) = (m as usize, k as usize, total as usize);
    if first >= total {
        return;
    }
    let split = thread::blockIdx_y() as usize;
    let splits = thread::gridDim_y() as usize;
    let tiles = k / 256;
    let start = tiles * split / splits;
    let end = tiles * (split + 1) / splits;
    unsafe {
        let d = tensor(ds, count, first);
        let row = first - field(d, 6) + g;

        let payload = *d as *const u8;
        let weights = *d.add(1) as *const u16;
        let mut batch = 0;
        while batch < m {
            let mut sums = [0.0f32; 4];
            let mut ranks = [
                rank(d, row * tiles + start),
                rank(d, (row + 8) * tiles + start),
            ];
            for tile in start..end {
                let counts = [
                    planes(d, row * tiles + tile),
                    planes(d, (row + 8) * tiles + tile),
                ];
                for group in 0..2 {
                    let col = group * 128;
                    let mut up = [0.0f32; 8];
                    let mut down = [0.0f32; 8];
                    if !HALF {
                        for b in 0..8 {
                            if batch + b < m {
                                if SPLIT {
                                    down[b] = *meta.add((tile * 16 + batch + b) * 4 + group);
                                } else {
                                    (up[b], down[b]) =
                                        group_scale(a.add((batch + b) * k + tile * 256 + col));
                                }
                            }
                        }
                    }
                    // A quad supplies two output rows. Different quads can have
                    // different plane counts, so inactive fragments must be zeroed.
                    for plane in 0..3 {
                        let mut part = [0.0f32; 4];
                        if HALF {
                            for step in 0..8 {
                                let mut aw = [0u32; 4];
                                let mut bh = [0u32; 2];
                                let mut bl = [0u32; 2];
                                for h in 0..2 {
                                    let j = col + step * 16 + h * 8 + c * 2;
                                    for r in 0..2 {
                                        if plane < counts[r] {
                                            let p = payload.add((ranks[r] + plane) * 52);
                                            aw[h * 2 + r] = pair(
                                                to_half(trit(p, j) as f32),
                                                to_half(trit(p, j + 1) as f32),
                                            );
                                        }
                                    }
                                    if batch + g < m {
                                        let pos = (batch + g) * k + tile * 256 + j;
                                        bh[h] = pair(*hi.add(pos), *hi.add(pos + 1));
                                        bl[h] = pair(*lo.add(pos), *lo.add(pos + 1));
                                    }
                                }
                                part = mma_h(aw, bh, part);
                                part = mma_h(aw, bl, part);
                            }
                        } else {
                            let mut dots = [[0i32; 4]; 3];
                            for step in 0..4 {
                                let mut aw = [0u32; 4];
                                let mut b = [[0u32; 2]; 3];
                                for h in 0..2 {
                                    let j = col + step * 32 + h * 16 + c * 4;
                                    for r in 0..2 {
                                        if plane < counts[r] {
                                            let p = payload.add((ranks[r] + plane) * 52);
                                            for i in 0..4 {
                                                aw[h * 2 + r] |=
                                                    (trit(p, j + i) as u8 as u32) << (8 * i);
                                            }
                                        }
                                    }
                                    if batch + g < m {
                                        let words =
                                            limbs::<SPLIT>(a, frags, batch + g, k, tile, j, up[g]);
                                        for l in 0..3 {
                                            b[l][h] = words[l];
                                        }
                                    }
                                }
                                for l in 0..3 {
                                    dots[l] = mma_i(aw, b[l], dots[l]);
                                }
                            }
                            for i in 0..4 {
                                let value = (dots[0][i] * 256 + dots[1][i]) * 256 + dots[2][i];
                                part[i] = value as f32 * down[2 * c + i % 2];
                            }
                        }
                        for i in 0..4 {
                            let r = i / 2;
                            if plane < counts[r] {
                                sums[i] += part[i]
                                    * from_half(*weights.add((ranks[r] + plane) * 2 + group));
                            }
                        }
                    }
                }
                ranks[0] += counts[0];
                ranks[1] += counts[1];
            }
            for i in 0..4 {
                let r = row + i / 2 * 8;
                let b = batch + 2 * c + i % 2;
                if b < m {
                    let result = if HALF {
                        sums[i] * *scales.add(b)
                    } else {
                        sums[i]
                    };
                    if splits == 1 {
                        *(*d.add(3) as *mut f32).add(b * field(d, 0) + r) = result;
                    } else {
                        *partial.add((split * m + b) * total + field(d, 6) + r) = result;
                    }
                }
            }
            batch += 8;
        }
    }
}

#[kernel]
pub unsafe fn salt_v2_mma_reduce(
    partial: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    m: u32,
    splits: u32,
) {
    let i = thread::index_1d().get();
    let total = total as usize;
    if i >= m as usize * total {
        return;
    }
    unsafe {
        let mut sum = 0.0;
        for s in 0..splits as usize {
            sum += *partial.add(s * m as usize * total + i);
        }
        let d = tensor(ds, count, i % total);
        *(*d.add(3) as *mut f32).add(i / total * field(d, 0) + i % total - field(d, 6)) = sum;
    }
}
#[kernel]
pub unsafe fn salt_v2_mma_rows16_f32(
    hi: *const u16,
    lo: *const u16,
    scales: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    unsafe {
        rows::<true, false>(
            core::ptr::null(),
            hi,
            lo,
            scales,
            core::ptr::null(),
            core::ptr::null(),
            ds,
            count,
            total,
            k,
            m,
            partial,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_mma_rows64_f32(
    hi: *const u16,
    lo: *const u16,
    scales: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    unsafe {
        rows::<true, false>(
            core::ptr::null(),
            hi,
            lo,
            scales,
            core::ptr::null(),
            core::ptr::null(),
            ds,
            count,
            total,
            k,
            m,
            partial,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_imma_rows16_f32(
    a: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    unsafe {
        rows::<false, false>(
            a,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            ds,
            count,
            total,
            k,
            m,
            partial,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_imma2_rows8_f32(
    frags: *const i32,
    meta: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    unsafe {
        rows::<false, true>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            frags,
            meta,
            ds,
            count,
            total,
            k,
            m,
            partial,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_imma2_rows16_f32(
    frags: *const i32,
    meta: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    unsafe {
        rows::<false, true>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            frags,
            meta,
            ds,
            count,
            total,
            k,
            m,
            partial,
        );
    }
}
