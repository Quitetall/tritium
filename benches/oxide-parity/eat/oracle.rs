use tritium_train::{Eat, Optimizer};

/// # Safety
/// The harness passes disjoint host arrays of len initialized elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cpu_eat(
    w: *mut f32,
    g: *const f32,
    r: *mut i32,
    len: usize,
    lr: f32,
    t: u64,
) {
    unsafe {
        let weights = std::slice::from_raw_parts_mut(w, len);
        let gradients = std::slice::from_raw_parts(g, len);
        let residuals = std::slice::from_raw_parts_mut(r, len);
        let mut state = residuals.to_vec();
        Eat::new(lr).step(t, weights, gradients, &mut state);
        residuals.copy_from_slice(&state);
    }
}
