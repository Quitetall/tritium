use cuda_device::{kernel, thread};

/// # Safety
/// x and y point to disjoint arrays of n floats. Use a 1D grid and block,
/// with all linear indices in 0..=i32::MAX and n nonnegative.
#[kernel]
pub unsafe fn residual_add_f32(x: *mut f32, y: *const f32, n: i32) {
    let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as i32;
    if i < n {
        let i = i as usize;
        unsafe { *x.add(i) += *y.add(i) };
    }
}
