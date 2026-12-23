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
    // Four lanes share the rank of a row. Each map byte encodes four
    // counts as (count - 1) mod 4. Adding one per two-bit field flips
    // its low bit and xors the old low bit into the high one.
    let c = thread::threadIdx_x() as usize % 4;
    let chunk = tile / 256;
    let mut n = 0u32;
    unsafe {
        let map = *d.add(2) as *const u8;
        let mut b = chunk * 64 + c;
        while b < tile / 4 {
            let v = *map.add(b) as u32;
            let encoded = v ^ 0x55 ^ ((v & 0x55) << 1);
            n += (encoded & 0x55).count_ones() + 2 * (encoded & 0xaa).count_ones();
            b += 4;
        }
        let last = tile / 4 * 4 + c;
        if last < tile {
            n += planes(d, last) as u32;
        }
        for delta in [1u32, 2] {
            let peer: u32;
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") peer,in("r") n,in("r") delta);
            n += peer;
        }
        if chunk != 0 {
            let ptr = map.add(field(d, 3) + (chunk - 1) * 4);
            for j in 0..4 {
                n += (*ptr.add(j) as u32) << (8 * j);
            }
        }
    }
    n as usize
}

// A B3 byte contains five trits. Decode all possible bytes once per CTA.
// Store the fifth trit separately for quartets that cross byte boundaries.
#[inline(always)]
unsafe fn init_trits(table: *mut u32) {
    let i = thread::threadIdx_x() as usize;
    let mut v = i as u32;
    let mut first = 0;
    for j in 0..4 {
        first |= ((v % 3).wrapping_sub(1) & 255) << (8 * j);
        v /= 3;
    }
    unsafe {
        *table.add(i) = first;
        *table.add(i + 256) = (v % 3).wrapping_sub(1) & 255;
    }
    thread::sync_threads();
}

#[inline(always)]
unsafe fn four(table: *const u32, p: *const u8, i: usize) -> u32 {
    let idx = i as u32 / 5;
    let shift = ((i as u32) - 5 * idx) * 8;
    unsafe {
        let code = *p.add(idx as usize) as usize;
        let lo = *table.add(code);
        // i is the first column of a complete quartet, at most 252.
        let next = *p.add(idx as usize + 1) as usize;
        let hi = *table.add(code + 256) | (*table.add(next) << 8);
        let result: u32;
        ptx_asm!("shf.r.clamp.b32 %0, %1, %2, %3;",out("=r") result,in("r") lo,in("r") hi,in("r") shift, options(register_only));
        result
    }
}

#[inline(always)]
fn most(x: u32) -> usize {
    let n: u32;
    #[cfg(tritium_sm75)]
    {
        n = turing_reduce::<false>(x);
    }
    #[cfg(not(tritium_sm75))]
    unsafe {
        ptx_asm!("redux.sync.max.u32 %0, %1, 0xffffffff;",out("=r") n,in("r") x);
    }
    n as usize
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
        ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") x*up,options(register_only));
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
    let batch = thread::blockIdx_y() as usize;
    let r = batch * 8 + t / 32;
    let tile = thread::blockIdx_x() as usize;
    let lane = t % 32;
    let pair = (t / 32 * 4 + lane % 4) * 2;
    let step = lane / 8;
    let half = (lane / 4) % 2;
    unsafe {
        for group in 0..2 {
            let mut words = [0; 3];
            let mut down = 0.;
            if r < m as usize {
                let group_ptr = a.add(r * k as usize + tile * 256 + group * 128);
                let (scale, inv) = group_scale(group_ptr);
                down = inv;
                words = limbs(group_ptr.add(lane * 4), scale);
            }
            if lane == 0 {
                *meta.add((tile * 16 + r) * 2 + group) = down;
            }
            // Pack two 32-bit B operands per lane, then all three signed
            // limbs of a k32 step. Reserve exactly 3,072 words per tile.
            let at = tile * 3072 + (2 * batch + group) * 768 + step * 192 + pair + half;
            *frags.add(at) = words[0] as i32;
            *frags.add(at + 64) = words[1] as i32;
            *frags.add(at + 128) = words[2] as i32;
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
#[device]
unsafe fn limbs(a: *const f32, up: f32) -> [u32; 3] {
    let mut words = [0u32; 3];
    let mut i = 0;
    #[unroll]
    while i < 4 {
        let x = unsafe { quant(*a.add(i), up) };
        let mid = (x + 128) >> 8;
        let top = (mid + 128) >> 8;
        words[0] |= ((top as u32) & 255) << (i * 8);
        words[1] |= ((mid as u32) & 255) << (i * 8);
        words[2] |= ((x as u32) & 255) << (i * 8);
        i += 1;
    }
    words
}

#[device]
unsafe fn rows<const HALF: bool>(
    a: *const f32,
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
    let lane = thread::threadIdx_x() as usize % 32;
    let g = lane / 4;
    let c = lane % 4;
    let first = (thread::blockIdx_x() as usize * 8 + thread::threadIdx_x() as usize / 32) * 16;
    let (m, k, total) = (m as usize, k as usize, total as usize);
    static mut LOOKUP: SharedArray<u32, 512> = SharedArray::UNINIT;
    let table = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LOOKUP) };
    unsafe { init_trits(table) };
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
        let initial = [
            rank(d, row * tiles + start),
            rank(d, (row + 8) * tiles + start),
        ];
        let mut batch = 0;
        while batch < m {
            let mut sums = [0.0f32; 4];
            let mut ranks = initial;
            for tile in start..end {
                let counts = [
                    planes(d, row * tiles + tile),
                    planes(d, (row + 8) * tiles + tile),
                ];
                let max_planes = most(counts[0].max(counts[1]) as u32);
                for group in 0..2 {
                    let col = group * 128;
                    let mut up = 0.0;
                    let mut down = [0.0; 2];
                    if !HALF {
                        for b in 0..8 {
                            if batch + b < m {
                                let (u, v) = group_scale(a.add((batch + b) * k + tile * 256 + col));
                                if b == g {
                                    up = u;
                                }
                                if b == 2 * c {
                                    down[0] = v;
                                }
                                if b == 2 * c + 1 {
                                    down[1] = v;
                                }
                            }
                        }
                    }
                    // A quad supplies two output rows. Different quads can have
                    // different plane counts, so inactive fragments must be zeroed.
                    for plane in 0..max_planes {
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
                                            let bytes = four(table, p, j & !3) >> (8 * (j & 2));
                                            aw[h * 2 + r] = pair(
                                                to_half(bytes as i8 as f32),
                                                to_half((bytes >> 8) as i8 as f32),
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
                            let mut step = 0;
                            #[unroll]
                            while step < 4 {
                                let mut aw = [0u32; 4];
                                let mut b = [[0u32; 2]; 3];
                                let mut h = 0;
                                #[unroll]
                                while h < 2 {
                                    let j = col + step * 32 + h * 16 + c * 4;
                                    let mut r = 0;
                                    #[unroll]
                                    while r < 2 {
                                        if plane < counts[r] {
                                            let p = payload.add((ranks[r] + plane) * 52);
                                            aw[h * 2 + r] = four(table, p, j);
                                        }
                                        r += 1;
                                    }
                                    if batch + g < m {
                                        let words =
                                            limbs(a.add((batch + g) * k + tile * 256 + j), up);
                                        let mut l = 0;
                                        #[unroll]
                                        while l < 3 {
                                            b[l][h] = words[l];
                                            l += 1;
                                        }
                                    }
                                    h += 1;
                                }
                                let mut l = 0;
                                #[unroll]
                                while l < 3 {
                                    dots[l] = mma_i(aw, b[l], dots[l]);
                                    l += 1;
                                }
                                step += 1;
                            }
                            let mut i = 0;
                            #[unroll]
                            while i < 4 {
                                let value = (dots[0][i] * 256 + dots[1][i]) * 256 + dots[2][i];
                                part[i] = value as f32 * down[i % 2];
                                i += 1;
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
        rows::<true>(
            core::ptr::null(),
            hi,
            lo,
            scales,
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
        rows::<true>(
            core::ptr::null(),
            hi,
            lo,
            scales,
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
        rows::<false>(
            a,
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
// Both halves of a 16-row group use the same A operands. The caller
// zero-pads the last eight-row group in the split kernel. Every lane
// participates in every matrix product regardless of its row's plane count.
#[device]
unsafe fn prepared_dot<const BATCHES: usize>(
    left: *const u8,
    right: *const u8,
    table: *const u32,
    c: usize,
    lane: usize,
    group: usize,
    base: *const i32,
) -> [[i32; 4]; BATCHES] {
    let mut dots = [[[0; 4]; 3]; BATCHES];
    unsafe {
        let mut step = 0;
        #[unroll]
        while step < 4 {
            let col = group * 128 + step * 32 + c * 4;
            let weights = [
                four(table, left, col),
                four(table, right, col),
                four(table, left, col + 16),
                four(table, right, col + 16),
            ];
            let mut b = 0;
            #[unroll]
            while b < BATCHES {
                let mut limb = 0;
                #[unroll]
                while limb < 3 {
                    let p = base.add(b * 1536 + step * 192 + limb * 64 + lane * 2);
                    let x: u32;
                    let y: u32;
                    ptx_asm!("ld.global.v2.u32 {%0,%1}, [%2];",out("=r") x,out("=r") y,in("l") p);
                    dots[b][limb] = mma_i(weights, [x, y], dots[b][limb]);
                    limb += 1;
                }
                b += 1;
            }
            step += 1;
        }
    }
    let mut out = [[0; 4]; BATCHES];
    let mut b = 0;
    #[unroll]
    while b < BATCHES {
        for i in 0..4 {
            out[b][i] = (dots[b][0][i] * 256 + dots[b][1][i]) * 256 + dots[b][2][i];
        }
        b += 1;
    }
    out
}

#[device]
unsafe fn prepared_rows<const BATCHES: usize>(
    frags: *const i32,
    meta: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    m: u32,
    partial: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let lane = t % 32;
    let c = lane % 4;
    let first = (thread::blockIdx_x() as usize * 8 + t / 32) * 16;
    let (m, k, total) = (m as usize, k as usize, total as usize);
    static mut LOOKUP: SharedArray<u32, 512> = SharedArray::UNINIT;
    let table = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LOOKUP) };
    unsafe { init_trits(table) };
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
        let row = first - field(d, 6) + lane / 4;
        let payload = *d as *const u8;
        let weights = *d.add(1) as *const u16;
        let mut l = rank(d, row * tiles + start);
        let mut h = rank(d, (row + 8) * tiles + start);
        let mut sums = [[0.0f32; 4]; BATCHES];
        for tile in start..end {
            let lo = planes(d, row * tiles + tile);
            let hi = planes(d, (row + 8) * tiles + tile);
            let n = most(lo.max(hi) as u32);
            for group in 0..2 {
                let base = frags.add(tile * 3072 + group * 768);
                let mut down = [[0.0f32; 2]; BATCHES];
                let mut b = 0;
                #[unroll]
                while b < BATCHES {
                    let p = meta.add((tile * 16 + b * 8 + 2 * c) * 2 + group);
                    down[b] = [*p, *p.add(2)];
                    b += 1;
                }
                for plane in 0..n {
                    // No out-of-bounds weight read for a masked plane.
                    // The warp needs the tile's products even if this
                    // quad's contribution is discarded at the fold.
                    let a = if plane < lo { l + plane } else { 0 };
                    let z = if plane < hi { h + plane } else { 0 };
                    let dots = prepared_dot::<BATCHES>(
                        payload.add(a * 52),
                        payload.add(z * 52),
                        table,
                        c,
                        lane,
                        group,
                        base,
                    );
                    let ls = from_half(*weights.add(a * 2 + group));
                    let hs = from_half(*weights.add(z * 2 + group));
                    let mut b = 0;
                    #[unroll]
                    while b < BATCHES {
                        for j in 0..2 {
                            if plane < lo {
                                sums[b][j] += (dots[b][j] as f32 * down[b][j]) * ls;
                            }
                            if plane < hi {
                                sums[b][j + 2] += (dots[b][j + 2] as f32 * down[b][j]) * hs;
                            }
                        }
                        b += 1;
                    }
                }
            }
            l += lo;
            h += hi;
        }
        let mut block = 0;
        #[unroll]
        while block < BATCHES {
            for i in 0..4 {
                let r = row + i / 2 * 8;
                let b = block * 8 + 2 * c + i % 2;
                if b < m {
                    if splits == 1 {
                        *(*d.add(3) as *mut f32).add(b * field(d, 0) + r) = sums[block][i];
                    } else {
                        *partial.add((split * m + b) * total + field(d, 6) + r) = sums[block][i];
                    }
                }
            }
            block += 1;
        }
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
        prepared_rows::<1>(frags, meta, ds, count, total, k, m, partial);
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
        prepared_rows::<2>(frags, meta, ds, count, total, k, m, partial);
    }
}
