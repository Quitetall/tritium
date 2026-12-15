// One independent state column per thread. Preserve the sequential key
// reduction and use the host's precomputed decay and L2 normalization.
use cuda_device::{kernel, thread};

#[kernel]
pub unsafe fn qwen35_deltanet_recurrent_step(
    state: *mut f32,
    kk: *const f32,
    qq: *const f32,
    value: *const f32,
    beta: *const f32,
    decay: *const f32,
    core: *mut f32,
    kd: u32,
    vd: u32,
    group: u32,
) {
    let head = thread::blockIdx_x() as usize;
    let lane = (thread::blockIdx_y() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
    if lane >= vd as usize {
        return;
    }
    unsafe {
        let key = (head / group as usize) * kd as usize;
        let col = state.add(head * kd as usize * vd as usize + lane);
        let factor = *decay.add(head);
        let mut mem = 0.0f32;
        let mut j = 0;
        while j < kd as usize {
            let x = *col.add(j * vd as usize) * factor;
            mem += *kk.add(key + j) * x;
            j += 1;
        }
        let index = head * vd as usize + lane;
        let delta = *beta.add(head) * (*value.add(index) - mem);
        let mut mixed = 0.0f32;
        j = 0;
        while j < kd as usize {
            let p = col.add(j * vd as usize);
            let updated = *p * factor + *kk.add(key + j) * delta;
            *p = updated;
            mixed += *qq.add(key + j) * updated;
            j += 1;
        }
        *core.add(index) = mixed;
    }
}

#[kernel]
pub unsafe fn qwen35_deltanet_recurrent_rows128(
    state: *mut f32,
    kk: *const f32,
    qq: *const f32,
    value: *const f32,
    beta: *const f32,
    decay: *const f32,
    core: *mut f32,
    vd: u32,
    group: u32,
    tokens: u32,
    key_width: u32,
    value_stride: u32,
    heads: u32,
    write_state: u32,
) {
    let head = thread::blockIdx_x() as usize;
    let lane = (thread::blockIdx_y() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
    if lane >= vd as usize {
        return;
    }
    unsafe {
        let col = state.add(head * 128 * vd as usize + lane);
        let mut data = [0.0f32; 128];
        let mut j = 0;
        while j < 128 {
            data[j] = *col.add(j * vd as usize);
            j += 1;
        }
        let mut t = 0;
        while t < tokens as usize {
            let key = t * key_width as usize + (head / group as usize) * 128;
            let i = t * heads as usize + head;
            let factor = *decay.add(i);
            let mut mem = 0.0f32;
            j = 0;
            while j < 128 {
                data[j] *= factor;
                mem += *kk.add(key + j) * data[j];
                j += 1;
            }
            let delta = *beta.add(i)
                * (*value.add(t * value_stride as usize + head * vd as usize + lane) - mem);
            let mut mixed = 0.0f32;
            j = 0;
            while j < 128 {
                data[j] += *kk.add(key + j) * delta;
                mixed += *qq.add(key + j) * data[j];
                j += 1;
            }
            *core.add(i * vd as usize + lane) = mixed;
            t += 1;
        }
        if write_state != 0 {
            j = 0;
            while j < 128 {
                *col.add(j * vd as usize) = data[j];
                j += 1;
            }
        }
    }
}
