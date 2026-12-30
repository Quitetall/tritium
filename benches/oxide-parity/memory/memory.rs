//! Isolated two-slot continual-training probe. One stream orders route, prepare and update.
use cuda_device::{kernel, ptx_asm, thread};

/// # Safety
/// Launch a single thread. Samples hold 512 bytes. Zero-initialized independent
/// arrays hold a 28x256 histogram ring, 2x256 centroids and 10 control words.
/// words: active, history count, visits[2], last[2], action, reset evidence.
#[kernel]
pub unsafe fn memory_route(
    samples: *const u8,
    ring: *mut u16,
    centres: *mut f32,
    words: *mut u32,
    step: u32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        let count = *words.add(1) as usize;
        let row = ring.add((count % 28) * 256);
        for j in 0..256usize {
            *row.add(j) = 0;
        }
        for j in 0..512usize {
            *row.add(*samples.add(j) as usize) += 1;
        }
        *words.add(6) = 0;
        *words.add(7) = 0;
        *words.add(1) = count as u32 + 1;
        if step == 0 {
            *words = 0;
            *words.add(2) = 1;
            *words.add(7) = 1;
            for j in 0..256usize {
                *centres.add(j) = *row.add(j) as f32 / 512.;
            }
            return;
        }
        if count == 7 {
            let slot = *words as usize;
            for j in 0..256usize {
                let mut v = 0u32;
                for b in 0..8usize {
                    v += *ring.add(b * 256 + j) as u32;
                }
                let c = centres.add(slot * 256 + j);
                *c += (v as f32 / 4096. - *c) / *words.add(2 + slot) as f32;
            }
        }
        if count < 27 {
            return;
        }
        let mut shift = 0f32;
        let mut d0 = 0f32;
        let mut d1 = 0f32;
        let mut cross = 0f32;
        for j in 0..256usize {
            let mut recent = 0u32;
            let mut prior = 0u32;
            for b in 0..28usize {
                let x = *ring.add(((count + 28 - b) % 28) * 256 + j) as u32;
                if b < 4 {
                    recent += x;
                } else {
                    prior += x;
                }
            }
            let v = recent as f32 / 2048.;
            shift += (v - prior as f32 / 12288.).abs();
            d0 += (v - *centres.add(j)).abs();
            d1 += (v - *centres.add(j + 256)).abs();
            cross += (*centres.add(j) - *centres.add(j + 256)).abs();
        }
        if shift <= 0.32 {
            return;
        }
        let mut slot = if *words.add(3) > 0 && d1 < d0 {
            1usize
        } else {
            0usize
        };
        *words.add(6) = 1;
        if (if slot == 0 { d0 } else { d1 }) > 0.23 {
            if *words.add(3) == 0 {
                slot = 1;
                *words.add(6) = 2;
            } else if cross < 0.44 {
                // Merge 0 into 1. Save old visit counts for memory_prepare.
                slot = 0;
                *words.add(6) = 3;
            } else {
                let a = *words.add(2) as f32 / (100 + step - *words.add(4)) as f32;
                let b = *words.add(3) as f32 / (100 + step - *words.add(5)) as f32;
                slot = if a <= b { 0 } else { 1 };
                *words.add(6) = 4;
            }
        }
        let merge = *words.add(6) == 3;
        let v0 = *words.add(2);
        let v1 = *words.add(3);
        // Record merge weight as exact integer visit counts in extra control words.
        if merge {
            *words.add(8) = v0;
            *words.add(9) = v1;
            *words.add(3) = v0 + v1;
            *words.add(5) = (*words.add(4)).max(*words.add(5));
        }
        if *words.add(6) >= 2 {
            *words.add(2 + slot) = 0;
        }
        *words.add(2 + slot) += 1;
        *words.add(4 + slot) = step;
        *words = slot as u32;
        *words.add(1) = 0;
        *words.add(7) = 1;
        for j in 0..256usize {
            if merge {
                let c = centres.add(256 + j);
                *c += (*centres.add(j) - *c) * v0 as f32 / (v0 + v1) as f32;
            }
            let mut recent = 0u32;
            for b in 0..4usize {
                recent += *ring.add(((count + 28 - b) % 28) * 256 + j) as u32;
            }
            let c = centres.add(slot * 256 + j);
            *c += (recent as f32 / 2048. - *c) / *words.add(2 + slot) as f32;
        }
    }
}

/// # Safety
/// Two disjoint packed slots, one initial packed factor buffer of len bytes,
/// four signed residuals per byte and the ten-word memory_route output.
#[kernel]
pub unsafe fn memory_prepare(
    bank: *mut u8,
    init: *const u8,
    state: *mut i8,
    words: *const u32,
    len: u32,
) {
    let i = thread::index_1d().get();
    if i >= len as usize {
        return;
    }
    unsafe {
        if *words.add(7) == 0 {
            return;
        }
        for j in 0..4usize {
            *state.add(i * 4 + j) = 0;
        }
        let action = *words.add(6);
        if action == 3 {
            let a = *bank.add(i);
            let b = *bank.add(len as usize + i);
            let x = *words.add(8) as i32;
            let y = *words.add(9) as i32;
            let mut out = 0u8;
            for j in 0..4usize {
                let num =
                    (((a >> (2 * j)) & 3) as i32 - 1) * x + (((b >> (2 * j)) & 3) as i32 - 1) * y;
                let digit = if num * 2 > x + y {
                    2u8
                } else if num * 2 < -(x + y) {
                    0u8
                } else {
                    1u8
                };
                out |= digit << (2 * j);
            }
            *bank.add(len as usize + i) = out;
        }
        if action >= 2 {
            *bank.add(*words as usize * len as usize + i) = *init.add(i);
        }
    }
}

/// # Safety
/// Two packed slots, ten valid control words and disjoint state, finite
/// gradients and uniform draws with four elements per packed byte.
#[kernel]
pub unsafe fn memory_step(
    bank: *mut u8,
    state: *mut i8,
    grad: *const f32,
    draws: *const f64,
    words: *const u32,
    len: u32,
    units: f64,
) {
    let i = thread::index_1d().get();
    if i >= len as usize {
        return;
    }
    unsafe {
        let ptr = bank.add(*words as usize * len as usize + i);
        let old = *ptr;
        let mut out = 0u8;
        for j in 0..4usize {
            let k = i * 4 + j;
            let t = ((old >> (2 * j)) & 3) as i32 - 1;
            let x = (*grad.add(k) as f64 * units + *draws.add(k)).clamp(-1024., 1024.);
            let g: i32;
            ptx_asm!("cvt.rmi.s32.f64 %0, %1;",out("=r") g,in("d") x,options(register_only));
            let latent = (t * 128 + *state.add(k) as i32 - g).clamp(-255, 255);
            let new = (latent >= 64) as i32 - (latent <= -64) as i32;
            *state.add(k) = (latent - new * 128) as i8;
            out |= ((new + 1) as u8) << (j * 2);
        }
        *ptr = out;
    }
}
