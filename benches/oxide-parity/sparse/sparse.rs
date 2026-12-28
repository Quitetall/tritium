//! Research-only signed 8-bit evidence on compact active blocks.
//! The host supplies uniform draws in [0,1) in active-coordinate order.
use cuda_device::{kernel, ptx_asm, thread};

/// # Safety
/// One thread owns four corrections. Each unique block ID addresses a full
/// 256-element block in the gradient and packed D2 model. State and draws
/// contain 256 values per active block. All arrays are disjoint. The host
/// validates finite scaled gradients, valid codes and a finite positive rate.
#[kernel]
pub unsafe fn sparse_carry8(
    packed: *mut u8,
    state: *mut i8,
    gradient: *const f32,
    blocks: *const u32,
    draws: *const f64,
    count: u32,
    units: f64,
) {
    let lane = thread::index_1d().get();
    if lane >= count as usize * 64 {
        return;
    }
    unsafe {
        let dst = *blocks.add(lane / 64) as usize * 64 + lane % 64;
        let byte = *packed.add(dst);
        let mut updated = 0u32;
        for j in 0..4usize {
            let k = lane * 4 + j;
            let old = ((byte as u32 >> (2 * j)) & 3) as i32 - 1;
            let scaled =
                (*gradient.add(dst * 4 + j) as f64 * units + *draws.add(k)).clamp(-1024., 1024.);
            let step: i32;
            ptx_asm!("cvt.rmi.s32.f64 %0, %1;",out("=r") step,in("d") scaled,options(register_only));
            let latent = (old * 128 + *state.add(k) as i32 - step).clamp(-255, 255);
            let trit = (latent >= 64) as i32 - (latent <= -64) as i32;
            *state.add(k) = (latent - trit * 128) as i8;
            updated |= ((trit + 1) as u32) << (2 * j);
        }
        *packed.add(dst) = updated as u8;
    }
}
