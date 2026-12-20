// Two independent 16-bit lanes per register isolate carries. Each
// multiply by three emits one trit per byte and leaves the next state.
#[device]
unsafe fn five_dot<const GROUPS: usize, const STEPS: usize>(
    a: *const i8,
    base: *const u8,
    lane: u32,
) -> i32 {
    unsafe {
        let mut sum = 0i32;
        let mut i = 0usize;
        #[unroll]
        while i < GROUPS {
            let data = *base.cast::<u32>().add(i * 32 + lane as usize);
            let mut lo = data & 0x00ff00ff;
            let mut hi = (data >> 8) & 0x00ff00ff;
            let mut j = 0usize;
            #[unroll]
            while j < 5 {
                let a3 = lo * 3;
                let b3 = hi * 3;
                let codes = ((a3 >> 8) & 0x00ff00ff) | (b3 & 0xff00ff00);
                let trits = codes.wrapping_add(0x7f7f7f7f) ^ 0x80808080;
                let x = if i * 5 + j < STEPS {
                    *a.cast::<i32>().add(i * 160 + j * 32 + lane as usize)
                } else {
                    0
                };
                let next: i32;
                ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;",out("=r") next,in("r") trits,in("r") x,in("r") sum,options(register_only));
                sum = next;
                lo = a3 & 0x00ff00ff;
                hi = b3 & 0x00ff00ff;
                j += 1;
            }
            i += 1;
        }
        let mut j = 0;
        #[unroll]
        while j < 5 {
            let other: i32;
            let off = 16u32 >> j;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") other,in("r") sum,in("r") off);
            sum += other;
            j += 1;
        }
        sum
    }
}
#[kernel]
pub unsafe fn packed5_gemv(
    a: *const i8,
    w: *const u8,
    scale: *const f32,
    act: *const f32,
    out: *mut f32,
    _m: i32,
    n: i32,
    _k: i32,
    _stride: i32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) as usize;
    if row >= n as usize {
        return;
    }
    unsafe {
        let base = w.add(row * 512);

        let sum = five_dot::<4, 20>(a, base, lane);
        if lane == 0 {
            *out.add(row) = sum as f32 * *scale.add(row) * *act;
        }
    }
}

#[kernel]
pub unsafe fn packed5_add(
    a: *const i8,
    w: *const u8,
    scale: *const f32,
    act: *const f32,
    residual: *const f32,
    out: *mut f32,
    _m: i32,
    n: i32,
    k: i32,
    stride: i32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) as usize;
    if row >= n as usize {
        return;
    }
    unsafe {
        let base = w.add(row * stride as usize);
        let sum = if k == 2560 {
            five_dot::<4, 20>(a, base, lane)
        } else {
            five_dot::<11, 54>(a, base, lane)
        };
        if lane == 0 {
            *out.add(row) = *residual.add(row) + (sum as f32 * *scale.add(row) * *act);
        }
    }
}
