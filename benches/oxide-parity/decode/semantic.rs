// Resident decoder and signed Hadamard operations from semantic_additive.cu.
// The existing host validates geometry and owns the buffers.
use cuda_device::{SharedArray, kernel, thread};

#[kernel]
pub unsafe fn semantic_decoder_dense_gather(
    table: *const f32,
    ids: *const u32,
    output: *mut f32,
    cols: u32,
    count: u32,
) {
    let i = thread::index_1d().get();
    let cols = cols as usize;
    if i < count as usize {
        unsafe {
            *output.add(i) = *table.add(*ids.add(i / cols) as usize * cols + i % cols);
        }
    }
}

#[kernel]
pub unsafe fn semantic_decoder_norm(
    x: *mut f32,
    w: *const f32,
    cols: u32,
    eps: f32,
    zero_centered: u32,
) {
    static mut SUM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let lane = thread::threadIdx_x() as usize;
    let cols = cols as usize;
    unsafe {
        let row = x.add(thread::blockIdx_x() as usize * cols);
        let sums = SharedArray::as_raw_mut_ptr(&raw mut SUM);
        let mut sum = 0.0;
        let mut i = lane;
        while i < cols {
            let v = *row.add(i);
            sum += v * v;
            i += 256;
        }
        *sums.add(lane) = sum;
        thread::sync_threads();
        let mut width = 128;
        while width > 0 {
            if lane < width {
                *sums.add(lane) += *sums.add(lane + width);
            }
            thread::sync_threads();
            width >>= 1;
        }
        let inv = 1.0 / (*sums / cols as f32 + eps).sqrt();
        i = lane;
        while i < cols {
            let weight = if zero_centered != 0 {
                1.0 + *w.add(i)
            } else {
                *w.add(i)
            };
            *row.add(i) = (*row.add(i) * inv) * weight;
            i += 256;
        }
    }
}

#[kernel]
pub unsafe fn semantic_decoder_bias(x: *mut f32, bias: *const f32, cols: u32, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            *x.add(i) += *bias.add(i % cols as usize);
        }
    }
}
#[kernel]
pub unsafe fn semantic_decoder_add(x: *mut f32, delta: *const f32, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            *x.add(i) += *delta.add(i);
        }
    }
}
#[kernel]
pub unsafe fn semantic_decoder_relu2(gate: *mut f32, up: *const f32, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            let v = (*gate.add(i)).max(0.0);
            *gate.add(i) = v * v * *up.add(i);
        }
    }
}
#[kernel]
pub unsafe fn semantic_decoder_rope(
    x: *mut f32,
    table: *const f32,
    heads: u32,
    dim: u32,
    rotary: u32,
    pairs: u32,
) {
    let i = thread::index_1d().get();
    if i >= pairs as usize {
        return;
    }
    let half = rotary as usize / 2;
    let at = i / half * dim as usize + i % half;
    let pos = i / half / heads as usize * rotary as usize + i % half;
    unsafe {
        let a = *x.add(at);
        let b = *x.add(at + half);
        let c = *table.add(pos);
        let s = *table.add(pos + half);
        *x.add(at) = a * c - b * s;
        *x.add(at + half) = b * c + a * s;
    }
}
#[kernel]
pub unsafe fn semantic_qwen_query_gate(
    fused: *const f32,
    query: *mut f32,
    gate: *mut f32,
    dim: u32,
    count: u32,
) {
    let i = thread::index_1d().get();
    let d = dim as usize;
    if i < count as usize {
        unsafe {
            let src = i / d * 2 * d + i % d;
            *query.add(i) = *fused.add(src);
            *gate.add(i) = *fused.add(src + d);
        }
    }
}

// Keep the host's SplitMix sign schedule, including wrapping multiplication.
#[inline(always)]
fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
#[inline(always)]
fn negative(seed: u64, domain: u64, col: usize) -> bool {
    let keyed = mix(mix(seed ^ 0x5452495449554d31) ^ domain);
    mix(keyed ^ (col as u64).wrapping_mul(0x9e3779b97f4a7c15)) & 1 != 0
}
#[kernel]
pub unsafe fn semantic_basis_sign(values: *mut f32, count: u32, cols: u32, seed: u64, domain: u64) {
    let i = thread::index_1d().get();
    if i < count as usize && negative(seed, domain, i % cols as usize) {
        unsafe {
            *values.add(i) = -*values.add(i);
        }
    }
}
#[kernel]
pub unsafe fn semantic_basis_butterfly(
    values: *mut f32,
    pairs: u32,
    cols: u32,
    block: u32,
    width: u32,
) {
    let i = thread::index_1d().get();
    if i >= pairs as usize {
        return;
    }
    let (cols, block, width) = (cols as usize, block as usize, width as usize);
    let pair = i % (cols / 2);
    let local = pair % (block / 2);
    let left = i / (cols / 2) * cols
        + pair / (block / 2) * block
        + local / width * 2 * width
        + local % width;
    unsafe {
        let a = *values.add(left);
        let b = *values.add(left + width);
        *values.add(left) = a + b;
        *values.add(left + width) = a - b;
    }
}
#[kernel]
pub unsafe fn semantic_basis_finish(
    values: *mut f32,
    count: u32,
    cols: u32,
    normalization: f32,
    inverse_sign: u32,
    seed: u64,
    domain: u64,
) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            let v = *values.add(i) * normalization;
            *values.add(i) = if inverse_sign != 0 && negative(seed, domain, i % cols as usize) {
                -v
            } else {
                v
            };
        }
    }
}
