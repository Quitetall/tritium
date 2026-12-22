// Two independent 16-bit lanes per register isolate the products.
// 255 * 243 fits in 16 bits. Subtracting three times the previous
// high byte cannot borrow because floor(3x) >= 3 floor(x).
#[device]
unsafe fn five_dot<const GROUPS: usize, const STEPS: usize>(
    a: *const i8,
    base: *const u8,
    lane: u32,
) -> i32 {
    unsafe {
        let mut sums = [0i32; 4];
        let mut i = 0usize;
        #[unroll]
        while i < GROUPS {
            let data = *base.cast::<u32>().add(i * 32 + lane as usize);
            let lo = data & 0x00ff00ff;
            let hi = (data >> 8) & 0x00ff00ff;
            let mut prev = 0u32;
            let mut j = 0usize;
            #[unroll]
            while j < 5 {
                // Select the four high bytes in original column order.
                // Differences are in 0..=2. Adding 127 never carries and
                // toggling the sign bit maps them to signed -1, 0, 1.
                let power = [3, 9, 27, 81, 243][j];
                let a3 = lo * power;
                let b3 = hi * power;
                let codes: u32;
                ptx_asm!("prmt.b32 %0, %1, %2, 0x7351;",out("=r") codes,in("r") a3,in("r") b3,options(register_only));
                let trits = (codes.wrapping_sub(prev * 3).wrapping_add(0x7f7f7f7f)) ^ 0x80808080;
                prev = codes;
                let x = if i * 5 + j < STEPS {
                    *a.cast::<i32>().add(i * 160 + j * 32 + lane as usize)
                } else {
                    0
                };
                let next: i32;
                ptx_asm!("dp4a.s32.s32 %0, %1, %2, %3;",out("=r") next,in("r") trits,in("r") x,in("r") sums[(i*5+j)%4],options(register_only));
                sums[(i * 5 + j) % 4] = next;

                j += 1;
            }
            i += 1;
        }
        // Each lane has at most 216 signed products. The exact warp
        // sum fits i32, so the hardware integer reduction is order independent.
        let sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        let total: i32;
        #[cfg(tritium_sm75)]
        {
            total = turing_reduce::<true>(sum as u32) as i32;
        }
        #[cfg(not(tritium_sm75))]
        ptx_asm!("redux.sync.add.s32 %0, %1, 0xffffffff;",out("=r") total,in("r") sum);
        total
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
