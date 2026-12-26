//! Straight-line reference for the validated EAT-O launch. The host
//! compares both devices independently with tritium_train::Eat.
use cuda_device::{kernel, thread};

#[kernel]
pub unsafe fn eat_step(w: *mut f32, g: *const f32, r: *mut i32, n: i32, units: f64) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let old = *w.add(i) as f64 * 65536.0 + *r.add(i) as f64;
            let update = (*g.add(i) as f64 * units).floor();
            // The bound and both thresholds are exact integers in binary64.
            let value = (old - update).max(-2147483647.0).min(2147483647.0);
            let weight = if value < -32767.0 {
                -1.0
            } else if value > 32767.0 {
                1.0
            } else {
                0.0
            };
            *w.add(i) = weight as f32;
            *r.add(i) = (value - weight * 65536.0) as i32;
        }
    }
}
