// SM 75 equivalents of the full-warp operations used on Ampere.
// The 16x8 accumulator layout is unchanged. Split K in two, and for
// integer fragments split M as well. A[0,1] own the two row groups of
// the lower K half, A[2,3] the same rows of the upper K half.
#[allow(dead_code)]
#[inline(always)]
fn turing_i8_tile(a: u32, b: u32, c: [i32; 2]) -> [i32; 2] {
    unsafe { cuda_device::wmma::mma_m8n8k16_s32_s8(c, a, b) }
}

#[allow(dead_code)]
#[inline(always)]
fn turing_i8(a: [u32; 4], b: [u32; 2], c: [i32; 4]) -> [i32; 4] {
    let p = turing_i8_tile(a[0], b[0], [c[0], c[1]]);
    let q = turing_i8_tile(a[1], b[0], [c[2], c[3]]);
    let p = turing_i8_tile(a[2], b[1], p);
    let q = turing_i8_tile(a[3], b[1], q);
    [p[0], p[1], q[0], q[1]]
}

#[allow(dead_code)]
#[inline(always)]
fn turing_half_tile(a: [u32; 2], b: u32, c: [f32; 4]) -> [f32; 4] {
    unsafe { cuda_device::wmma::mma_m16n8k8_f32_f16(c, a, b) }
}

#[allow(dead_code)]
#[inline(always)]
fn turing_half(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let d = turing_half_tile([a[0], a[1]], b[0], c);
    turing_half_tile([a[2], a[3]], b[1], d)
}

#[allow(dead_code)]
#[inline(always)]
fn turing_reduce<const ADD: bool>(mut word: u32) -> u32 {
    let mut distance = 16u32;
    while distance != 0 {
        let peer: u32;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") peer,in("r") word,in("r") distance);
        }
        word = if ADD {
            word.wrapping_add(peer)
        } else {
            word.max(peer)
        };
        distance /= 2;
    }
    word
}
