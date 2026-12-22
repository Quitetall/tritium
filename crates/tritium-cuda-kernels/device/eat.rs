use cuda_device::{kernel, ptx_asm, thread};

/// # Safety
/// Use a 1D launch with signed 32-bit indices, nonnegative n, three disjoint
/// arrays of n elements, ternary weights, finite gradients and finite lr >= 0.
/// units is the host's exact f64 product lr * 65536.
#[kernel]
pub unsafe fn eat_step(w: *mut f32, g: *const f32, r: *mut i32, n: i32, units: f64) {
    let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as i32;
    if i >= n {
        return;
    }
    let i = i as usize;
    unsafe {
        // Ternary inputs are exactly representable as integers.
        let old = (*w.add(i)).to_int_unchecked::<i64>() * 65536 + *r.add(i) as i64;
        // Match NVCC's round-down conversion. Beyond 2^33 the update
        // saturates even starting at the opposite extreme.
        let scaled = (*g.add(i) as f64) * units;
        let step: i64;
        ptx_asm!(
            "{ .reg .f64 v; max.f64 v, %1, %2; min.f64 v, v, %3; cvt.rmi.s64.f64 %0, v; }",
            out("=l") step,
            in("d") scaled,
            in("d") -8589934592.0f64,
            in("d") 8589934592.0f64,
            options(register_only),
        );
        let latent = (old - step).clamp(-2147483647, 2147483647);
        let trit = (latent >= 32768) as i32 - (latent <= -32768) as i32;
        *r.add(i) = latent as i32 - trit * 65536;
        *w.add(i) = trit as f32;
    }
}

/// # Safety
/// The gradient covers n elements and invalid points at a zeroed device u32.
/// Run all validation launches before any parameter mutation.
#[kernel]
pub unsafe fn eat_validate(g: *const f32, n: i32, invalid: *mut u32) {
    let i = thread::index_1d().get();
    unsafe {
        if i < n as usize && !(*g.add(i)).is_finite() {
            ptx_asm!("atom.global.or.b32 _, [%0], 1;", in("l") invalid, clobber("memory"));
        }
    }
}
