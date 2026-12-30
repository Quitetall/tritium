//! Research-only fixed two-slot decision and packed low-rank projection.
use cuda_device::{device, kernel, thread, SharedArray};

#[device]
unsafe fn trit(p: *const u8, i: usize) -> f32 {
    unsafe { (((*p.add(i / 4) >> (2 * (i % 4))) & 3) as i32 - 1) as f32 }
}

/// # Safety
/// Launch 256 threads per input vector. The host checks dimensions and
/// disjoint buffers. Slot is 0, 1 or 2 (frozen fallback). Rank <= 32.
/// Per-slot packed factors are consecutive row-major [B, A] with no padding.
#[kernel]
pub unsafe fn value_project(
    x: *const f32,
    w: *const f32,
    bank: *const u8,
    slot: *const u32,
    y: *mut f32,
    rows: u32,
    cols: u32,
    rank: u32,
    gain: f32,
) {
    static mut H: SharedArray<f32, 32> = SharedArray::UNINIT;
    let t = thread::threadIdx_x() as usize;
    let batch = thread::blockIdx_x() as usize;
    let m = rows as usize;
    let n = cols as usize;
    let r = rank as usize;
    unsafe {
        let k = *slot as usize;
        let data = bank.add(k.min(1) * (m + n) * r / 4);
        let input = x.add(batch * n);
        let hidden = SharedArray::as_raw_mut_ptr(&raw mut H);
        if t < r {
            let mut z = 0f32;
            if k < 2 {
                for i in 0..n {
                    z += *input.add(i) * trit(data, m * r + t * n + i);
                }
            }
            *hidden.add(t) = z;
        }
        thread::sync_threads();
        let mut row = t;
        while row < m {
            let mut base = 0f32;
            for i in 0..n {
                base += *input.add(i) * *w.add(row * n + i);
            }
            let mut delta = 0f32;
            if k < 2 {
                for i in 0..r {
                    delta += trit(data, row * r + i) * *hidden.add(i);
                }
            }
            *y.add(batch * m + row) = base + gain * delta;
            row += 256;
        }
    }
}

/// # Safety
/// Launch one thread. Losses are two slots then frozen base. Caller
/// supplies finite inputs, two saved values and four decision words:
/// selected slot, count, pending candidate, all-three-rejected flag.
/// Mode 0 updates historical savings. Mode 1 predictive, 2 protected,
/// 3 three-vote protection. A returned 2 reads base and skips updates.
#[kernel]
pub unsafe fn value_admission(loss: *const f32, history: *mut f32, decision: *mut u32, mode: u32) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        let a = *loss;
        let b = *loss.add(1);
        let base = *loss.add(2);
        if mode == 0 {
            let slot = *decision as usize;
            if slot < 2 {
                let v = history.add(slot);
                *v = 0.8 * *v + 0.2 * (base.min(*loss.add(1 - slot)) - *loss.add(slot)).max(0.);
            }
            return;
        }
        let best = if a <= b { 0u32 } else { 1u32 };
        let candidate = if a.min(b) <= base - 0.1 { best } else { 2 };
        if mode == 1 {
            *decision = if candidate < 2 {
                candidate
            } else if a >= b {
                0
            } else {
                1
            };
        } else if mode == 2 {
            *decision = candidate;
        } else {
            let count = *decision.add(1);
            if count == 0 {
                *decision.add(2) = candidate;
                *decision.add(3) = 1;
            }
            if candidate != *decision.add(2) {
                *decision.add(2) = 2;
            }
            if a.min(b) < base {
                *decision.add(3) = 0;
            }
            *decision = 2;
            *decision.add(1) = count + 1;
            if count == 2 {
                *decision = *decision.add(2);
                if *decision == 2 && *decision.add(3) != 0 {
                    let victim = if *history <= *history.add(1) {
                        0usize
                    } else {
                        1usize
                    };
                    if *history.add(victim) < 0.05 {
                        *decision = victim as u32;
                    }
                }
                *decision.add(1) = 0;
            }
        }
    }
}

/// # Safety
/// Packed geometry as in value_project. Each thread owns one (batch, rank)
/// index. The output buffers each have batch * rank elements. Input tensors
/// and gradients are contiguous and nonaliasing.
#[kernel]
pub unsafe fn value_hidden(
    x: *const f32,
    dy: *const f32,
    bank: *const u8,
    slot: *const u32,
    hidden: *mut f32,
    credit: *mut f32,
    rows: u32,
    cols: u32,
    rank: u32,
    batch: u32,
    gain: f32,
) {
    let i = thread::index_1d().get();
    let r = rank as usize;
    if i >= batch as usize * r {
        return;
    }
    let m = rows as usize;
    let n = cols as usize;
    let t = i / r;
    let j = i % r;
    unsafe {
        let k = *slot as usize;
        let mut h = 0f32;
        let mut g = 0f32;
        if k < 2 {
            let data = bank.add(k * (m + n) * r / 4);
            for v in 0..n {
                h += *x.add(t * n + v) * trit(data, m * r + j * n + v);
            }
            for v in 0..m {
                g += *dy.add(t * m + v) * trit(data, v * r + j);
            }
        }
        *hidden.add(i) = h;
        *credit.add(i) = g * gain;
    }
}

/// # Safety
/// Same dimensions as value_hidden. Output contains exactly (rows+cols)*rank
/// disjoint FP32 gradients for the active packed factor block.
#[kernel]
pub unsafe fn value_factors(
    x: *const f32,
    dy: *const f32,
    h: *const f32,
    g: *const f32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    rank: u32,
    batch: u32,
    gain: f32,
) {
    let i = thread::index_1d().get();
    let m = rows as usize;
    let n = cols as usize;
    let r = rank as usize;
    if i >= (m + n) * r {
        return;
    }
    unsafe {
        let mut z = 0f32;
        if i < m * r {
            for t in 0..batch as usize {
                z += *dy.add(t * m + i / r) * *h.add(t * r + i % r);
            }
            z *= gain;
        } else {
            let j = i - m * r;
            for t in 0..batch as usize {
                z += *g.add(t * r + j / n) * *x.add(t * n + j % n);
            }
        }
        *out.add(i) = z;
    }
}

/// # Safety
/// Same row-major inputs and slot contract as the forward kernel. Output
/// extent is batch * cols. No input may alias the output.
#[kernel]
pub unsafe fn value_input(
    w: *const f32,
    dy: *const f32,
    bank: *const u8,
    slot: *const u32,
    g: *const f32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    rank: u32,
    batch: u32,
) {
    let i = thread::index_1d().get();
    let m = rows as usize;
    let n = cols as usize;
    let r = rank as usize;
    if i >= batch as usize * n {
        return;
    }
    let t = i / n;
    let v = i % n;
    unsafe {
        let mut z = 0f32;
        for j in 0..m {
            z += *dy.add(t * m + j) * *w.add(j * n + v);
        }
        let k = *slot as usize;
        if k < 2 {
            let data = bank.add(k * (m + n) * r / 4);
            for j in 0..r {
                z += *g.add(t * r + j) * trit(data, m * r + j * n + v);
            }
        }
        *out.add(i) = z;
    }
}
