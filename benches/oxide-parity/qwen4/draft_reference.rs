// Independent draft arithmetic for the device comparison. Appended to the
// scalar resident source in the external test build only.
#[kernel]
pub unsafe fn q4m_add(hc: *mut f32, embedding: *const f32) {
    let offset = tid();
    let elem = 2048 * (offset / 8192) + offset % 2048;
    unsafe {
        *hc.add(offset) += *embedding.add(elem);
    }
}

// Reduce all 256 thread contributions in shared memory, with the same
// order as the specified per-warp butterfly and ascending warp fold.
#[kernel]
pub unsafe fn q4m_norm(
    hc: *const f32,
    table: *const u16,
    ctrl: *const i32,
    hn: *const f32,
    en: *const f32,
    hx: *mut f32,
    ex: *mut f32,
) {
    static mut CACHE: SharedArray<f32, 256> = SharedArray::UNINIT;
    let width = if y() == 0 { 8192 } else { 2048 };
    let i = bx() * width;
    unsafe {
        let cache = SharedArray::as_raw_mut_ptr(&raw mut CACHE);
        let token = *ctrl.add(bx() * 4 + 1) as usize;
        let (gain, dst) = if y() == 0 { (hn, hx) } else { (en, ex) };
        let mut acc = 0.0f32;
        for col in (tx()..width).step_by(256) {
            let value = if y() == 0 {
                *hc.add(i + col)
            } else {
                bf(*table.add(2048 * token + col))
            };
            acc = value.mul_add(value, acc);
        }
        *cache.add(tx()) = acc;
        thread::sync_threads();
        let mut stride = 16;
        while stride > 0 {
            if lane() < stride {
                *cache.add(tx()) += *cache.add(tx() + stride);
            }
            thread::sync_threads();
            stride /= 2;
        }
        let mut total = 0.0;
        for j in 0..8 {
            total += *cache.add(j * 32);
        }
        let inv_rms = inv(total / width as f32 + 1e-6);
        for col in (tx()..width).step_by(256) {
            let value = if y() == 0 {
                *hc.add(i + col)
            } else {
                bf(*table.add(2048 * token + col))
            };
            *dst.add(i + col) = (value * inv_rms) * (1.0 + *gain.add(col));
        }
    }
}

#[inline(always)]
unsafe fn d2_value(ptr: *const u16, idx: usize) -> f32 {
    let digit = unsafe { (*ptr.add(idx / 8) >> (2 * (idx % 8))) & 3 };
    digit as f32 - 1.0
}

#[inline(always)]
unsafe fn scale(ptr: *const u16, idx: usize) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") v,in("h") *ptr.add(idx/128),options(register_only));
    }
    v
}

#[kernel]
pub unsafe fn q4m_experts(
    w: *const u16,
    d2: *const u16,
    scales: *const u16,
    ids: *const u32,
    x: *const f32,
    out: *mut f32,
    rows: u32,
    k: u32,
    stride: u32,
    packed: u32,
) {
    let (width, height) = (k as usize, rows as usize);
    let r = tid() / 32;
    if r >= height {
        return;
    }
    unsafe {
        let expert = *ids.add(y()) as usize;
        let col = x.add(y() * stride as usize);
        let mut sum = 0.;
        let mut start = lane() * 8;
        while start < width {
            for j in start..start + 8 {
                let at = (expert * height + r) * width + j;
                let v = if packed == 0 {
                    bf(*w.add(at))
                } else {
                    let base = at + expert * height * width;
                    let end = base + height * width;
                    let fine = scale(scales, end) * d2_value(d2, end);
                    scale(scales, base).mul_add(d2_value(d2, base), fine)
                };
                sum = v.mul_add(*col.add(j), sum);
            }
            start += 256;
        }
        let result = warp::<false>(sum);
        if lane() == 0 {
            *out.add(y() * height + r) = result;
        }
    }
}
