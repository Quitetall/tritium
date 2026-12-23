// One 16x8 output tile per warp. Build the fragments directly from I2sInt8
// tiles. The host pads the tile storage but never pads activation rows.
use cuda_device::{SharedArray, device, kernel, ptx_asm, thread};

#[kernel]
pub unsafe fn act_quant_int8_per_token(a: *const f32, q: *mut i8, scale: *mut f32, m: i32, k: i32) {
    let row = thread::blockIdx_x() as usize;
    if row >= m as usize {
        return;
    }
    let lane = thread::threadIdx_x() as usize;
    let k = k as usize;
    static mut S: SharedArray<f32, 256> = SharedArray::UNINIT;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        let mut peak = 0f32;
        let mut i = lane;
        while i < k {
            peak = peak.max((*a.add(row * k + i)).abs());
            i += 256;
        }
        *tmp.add(lane) = peak;
        thread::sync_threads();
        let mut off = 128;
        while off > 0 {
            if lane < off {
                *tmp.add(lane) = (*tmp.add(lane)).max(*tmp.add(lane + off));
            }
            thread::sync_threads();
            off /= 2;
        }
        let peak = *tmp;
        if lane == 0 {
            *scale.add(row) = peak / 127.0;
        }
        let factor = if peak == 0.0 { 0.0 } else { 127.0 / peak };
        i = lane;
        while i < k {
            let v = (*a.add(row * k + i) * factor).max(-128.0).min(127.0);
            let n: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") n,in("f") v,options(register_only));
            *q.add(row * k + i) = n as i8;
            i += 256;
        }
    }
}

#[inline(always)]
fn unpack(b: u8) -> u32 {
    let mut word = 0;
    let mut j = 0;
    while j < 4 {
        word |= ((((b as u32 >> (j * 2)) & 3).wrapping_sub(1)) & 255) << (8 * j);
        j += 1;
    }
    word
}

#[device]
unsafe fn tile<const WM: usize, const WN: usize>(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    // A warp owns one 16 by 8 output tile. The grid pads edge tiles.
    let warp = tid / 32;
    let g = lane / 4;
    let l = lane % 4;
    let nt = thread::blockIdx_x() as usize * WN + warp % WN;
    if nt >= n.div_ceil(8) {
        return;
    }
    let r = (thread::blockIdx_y() as usize * WM + warp / WN) * 16 + g;
    let mut c = [0i32; 4];
    unsafe {
        for tile in 0..tiles as usize {
            let mut x = [0u32; 4];
            let mut i = 0;
            #[unroll]
            while i < 4 {
                let row = r + (i % 2) * 8;
                let col = tile * 32 + 4 * l + (i / 2) * 16;
                let mut j = 0;
                #[unroll]
                while j < 4 {
                    if row < m && col + j < k {
                        x[i] |= (*a.add(row * k + col + j) as u8 as u32) << (8 * j);
                    }
                    j += 1;
                }
                i += 1;
            }
            let ptr = w.add((nt * tiles as usize + tile) * 64 + g * 8 + l);
            let b0 = unpack(*ptr);
            let b1 = unpack(*ptr.add(4));
            #[cfg(tritium_sm75)]
            {
                c = turing_i8(x, [b0, b1], c);
            }
            #[cfg(not(tritium_sm75))]
            {
                let (d0, d1, d2, d3): (i32, i32, i32, i32);
                ptx_asm!("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};",
 out("=r") d0,out("=r") d1,out("=r") d2,out("=r") d3,in("r") x[0],in("r") x[1],in("r") x[2],in("r") x[3],in("r") b0,in("r") b1,in("r") c[0],in("r") c[1],in("r") c[2],in("r") c[3]);
                c = [d0, d1, d2, d3];
            }
        }
        let mut i = 0;
        #[unroll]
        while i < 4 {
            let row = r + i / 2 * 8;
            let col = nt * 8 + l * 2 + i % 2;
            if row < m && col < n {
                *out.add(row * n + col) = c[i] as f32 * *sw.add(col) * *sa.add(row);
            }
            i += 1;
        }
    }
}
#[kernel]
pub unsafe fn tq2_0_imma_mpgemm(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<1, 1>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m16_n16(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<1, 2>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m32_n8(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<2, 1>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m32_n16(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<2, 2>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m64_n16(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<4, 2>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m32_n32(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<2, 4>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m16_n32(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<1, 4>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
#[kernel]
pub unsafe fn imma_m64_n8(
    a: *const i8,
    w: *const u8,
    sa: *const f32,
    sw: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    tiles: i32,
) {
    unsafe {
        tile::<4, 1>(a, w, sa, sw, out, m, n, k, tiles);
    }
}
