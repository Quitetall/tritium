use cuda_device::{kernel, ptx_asm, thread};

/// # Safety
/// Launch one 32-lane warp per row in 1D blocks of 1 to 8 whole warps, m=1.
/// The caller provides disjoint TQ2_0 rows (66 bytes per padded block),
/// i8 activations aligned to four bytes, per-row and activation scales,
/// and n output floats. k is a multiple of four up to 65536.
#[kernel]
pub unsafe fn gemv(
    a: *const i8,
    w: *const u8,
    scale: *const f32,
    act: *const f32,
    out: *mut f32,
    _m: i32,
    n: i32,
    k: i32,
    stride: i32,
) {
    let tid = thread::threadIdx_x();
    let row = thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32;
    if row >= n as u32 {
        return;
    }
    let lane = tid & 31;
    let k = k as u32;
    let slot = lane >> 3;
    let j = (lane & 7) * 4;
    unsafe {
        let base = w.add(row as usize * stride as usize);
        let mut sum = 0i32;
        let mut b = 0u32;
        while b < k / 256 {
            let p = base.add((b * 66 + j) as usize) as *const u16;
            let x = a.add((b * 256 + slot * 32 + j) as usize) as *const i32;
            let mut half = 0;
            while half < 2 {
                let q = p.add(half * 16);
                let word = *q as u32 | ((*q.add(1) as u32) << 16);
                let codes = (word >> (2 * slot)) & 0x03030303;
                // Each byte has its own borrow guard. Reinterpret 255 as -1.
                let trits = ((codes | 0x80808080) - 0x01010101) ^ 0x80808080;
                let v = *x.add(half * 32);
                let next: i32;
                ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;", out("=r") next,
                         in("r") trits, in("r") v, in("r") sum, options(register_only));
                sum = next;
                half += 1;
            }
            b += 1;
        }
        let mut i = (k & !255) + lane;
        while i < k {
            let index = (i / 256) * 66 + ((i >> 7) & 1) * 32 + lane;
            let code = (*base.add(index as usize) >> ((i >> 4) & 6)) & 3;
            sum += (code as i32 - 1) * *a.add(i as usize) as i32;
            i += 32;
        }
        let mut off = 16u32;
        while off != 0 {
            let other: i32;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",
                     out("=r") other, in("r") sum, in("r") off);
            sum += other;
            off >>= 1;
        }
        if lane == 0 {
            *out.add(row as usize) = sum as f32 * *scale.add(row as usize) * *act;
        }
    }
}
