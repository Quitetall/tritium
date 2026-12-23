// Compile after the shared integer arithmetic in ternary_discrete/bank.rs.
// The fixed 784 x 128 x 10 fixture has 101632 disjoint evidence pairs.
// All four kernels use the same stream. All logits must be computed before
// changing any parameters and all hidden credit before output mutation.
use cuda_device::{SharedArray, device, kernel, thread};

#[device]
unsafe fn sum_block<const N: usize>(v: i32, p: *mut i32) -> i32 {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        *p.add(t) = v;
        thread::sync_threads();
        let mut stride = N / 2;
        while stride != 0 {
            if t < stride {
                *p.add(t) += *p.add(t + stride);
            }
            thread::sync_threads();
            stride /= 2;
        }
        *p
    }
}

// One CTA per hidden unit. |raw| <= 784*4*255 = 799680.
#[kernel]
pub unsafe fn finite_hidden(
    bank: *const u32,
    pixels: *const u8,
    cursor: *const u32,
    raw: *mut i32,
) {
    static mut SUM: SharedArray<i32, 256> = SharedArray::UNINIT;
    let j = thread::blockIdx_x() as usize;
    let mut i = thread::threadIdx_x() as usize;
    unsafe {
        let x = pixels.add(*cursor as usize * INPUTS);
        let mut sum = 0i32;
        while i < INPUTS {
            sum += weight(*bank.add(j * INPUTS + i)) * *x.add(i) as i32;
            i += 256;
        }
        let value = sum_block::<256>(sum, SharedArray::as_raw_mut_ptr(&raw mut SUM));
        if thread::threadIdx_x() == 0 {
            *raw.add(j) = value;
        }
    }
}

#[kernel]
pub unsafe fn finite_error(
    bank: *const u32,
    labels: *const u8,
    cursor: *const u32,
    raw: *const i32,
    err: *mut i32,
) {
    static mut SUM: SharedArray<i32, 128> = SharedArray::UNINIT;
    let k = thread::blockIdx_x() as usize;
    let j = thread::threadIdx_x() as usize;
    unsafe {
        let v = activation(*raw.add(j)) * weight(*bank.add(SPLIT + k * HIDDEN + j));
        let y = sum_block::<128>(v, SharedArray::as_raw_mut_ptr(&raw mut SUM));
        if j == 0 {
            let label = *labels.add(*cursor as usize) as usize;
            *err.add(k) = y - if label == k { 1536 } else { 0 };
        }
    }
}

#[kernel]
pub unsafe fn finite_input_update(
    bank: *mut u32,
    pixels: *const u8,
    cursor: *const u32,
    raw: *const i32,
    err: *const i32,
) {
    let j = thread::blockIdx_x() as usize;
    let mut i = thread::threadIdx_x() as usize;
    unsafe {
        let a = *raw.add(j);
        if a < 3 {
            return;
        }
        let mut linear = 0;
        let mut square = 0;
        // Each visible unit reads the same ten output pairs for its
        // hidden unit. They are read-only until the next kernel.
        for k in 0..OUTPUTS {
            let w = weight(*bank.add(SPLIT + k * HIDDEN + j));
            linear += 2 * *err.add(k) * w;
            square += w * w;
        }
        let x = pixels.add(*cursor as usize * INPUTS);
        while i < INPUTS {
            let v = *x.add(i);
            if v != 0 {
                let slot = bank.add(j * INPUTS + i);
                *slot = hidden(*slot, v, a, linear, square);
            }
            i += 256;
        }
    }
}

#[kernel]
pub unsafe fn finite_output_update(
    bank: *mut u32,
    raw: *const i32,
    err: *const i32,
    cursor: *mut u32,
) {
    let k = thread::blockIdx_x() as usize;
    let j = thread::threadIdx_x() as usize;
    unsafe {
        let slot = bank.add(SPLIT + k * HIDDEN + j);
        *slot = output(*slot, *raw.add(j), *err.add(k));
        if j == 0 && k == 0 {
            *cursor += 1;
        }
    }
}
