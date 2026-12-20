use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, ptx_asm, thread};
#[device]
fn warp<const MAX: bool>(mut x: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        let v: f32;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") v,in("f") x,in("r") off);
        }
        x = if MAX { x.max(v) } else { x + v };
        off /= 2;
    }
    x
}
#[device]
unsafe fn reduce<const MAX: bool>(x: f32, p: *mut f32) -> f32 {
    let t = thread::threadIdx_x() as usize;
    let v = warp::<MAX>(x);
    thread::sync_threads();
    unsafe {
        if t % 32 == 0 {
            *p.add(t / 32) = v;
        }
        thread::sync_threads();
        let mut total = if MAX { f32::NEG_INFINITY } else { 0.0 };
        for i in 0..thread::blockDim_x() as usize / 32 {
            let v = *p.add(i);
            total = if MAX { total.max(v) } else { total + v };
        }
        total
    }
}
#[inline(always)]
fn inv(x: f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("rsqrt.approx.f32 %0, %1;",out("=f") v,in("f") x,options(register_only));
    }
    v
}
#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
