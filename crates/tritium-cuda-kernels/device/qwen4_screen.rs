//! Optional greedy-only BF16 vocabulary screen (2048 columns). Standalone
//! trial, not used by full-logit or verification callers. Append to qwen4.rs.
//! Only refine survivors with the original eight-wide BF16 lane chains.
#[kernel]
pub unsafe fn q4s_pack(w: *const u16, codes: *mut i8, meta: *mut f32, n: u32) {
    let r = warp();
    if r >= n as usize {
        return;
    }
    unsafe {
        let mut peak = 0f32;
        let mut col = lane();
        while col < 2048 {
            let a = bf(*w.add(2048 * r + col)).abs();
            peak = if a.is_finite() {
                peak.max(a)
            } else {
                f32::INFINITY
            };
            col += 32;
        }
        peak = reduce::<true>(peak);
        let valid = peak == 0. || (peak >= 1e-20 && peak < 1e10);
        let scale = if valid && peak > 0. { peak / 127. } else { 1. };
        col = lane();
        let mut error = 0f32;
        while col < 2048 {
            let i = r * 2048 + col;
            let a = bf(*w.add(i));
            let q: i32;
            let x = if valid { a / scale } else { 0. };
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") x,options(register_only));
            let code = q.clamp(-127, 127) as i8;
            *codes.add(i) = code;
            error = error.max(fm(-(code as f32), scale, a).abs());
            col += 32;
        }
        error = reduce::<true>(error);
        if lane() == 0 {
            *meta.add(2 * r) = scale;
            *meta.add(2 * r + 1) = if valid {
                (error + peak * 0.0001) * 1.001
            } else {
                f32::INFINITY
            };
        }
    }
}

#[kernel]
pub unsafe fn q4s_bounds(
    codes: *const i8,
    meta: *const f32,
    x: *const f32,
    upper: *mut f32,
    lower: *mut f32,
    n: u32,
) {
    let r = warp();
    if r >= n as usize {
        return;
    }
    unsafe {
        let mut acc = 0f32;
        let mut norm = 0f32;
        let mut i = lane();
        while i < 2048 {
            let v = *x.add(i);
            acc = fm(*codes.add(r * 2048 + i) as f32, v, acc);
            norm += v.abs();
            i += 32;
        }
        let sum = reduce::<false>(acc);
        let l1 = reduce::<false>(norm);
        if lane() == 0 {
            let center = sum * *meta.add(r * 2);
            let radius = l1 * *meta.add(r * 2 + 1) + 1e-25;
            let ok = radius.is_finite() && l1 < 1e20 && center.is_finite();
            *upper.add(r) = if ok { center + radius } else { f32::INFINITY };
            *lower.add(r) = if ok {
                center - radius
            } else {
                f32::NEG_INFINITY
            };
        }
    }
}
#[kernel]
pub unsafe fn q4s_cutoff(bounds: *const f32, n: u32, out: *mut f32) {
    static mut TMP: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        let mut peak = f32::NEG_INFINITY;
        let mut j = tid();
        while j < n as usize {
            peak = peak.max(*bounds.add(j));
            j += size();
        }
        let v = block::<true>(peak, SharedArray::as_raw_mut_ptr(&raw mut TMP));
        if tid() == 0 {
            *out = v;
        }
    }
}
#[kernel]
pub unsafe fn q4s_refine(w: *const u16, x: *const f32, cutoff: *const f32, y: *mut f32, n: u32) {
    let r = warp();
    if r >= n as usize {
        return;
    }
    unsafe {
        let keep = if lane() == 0 && *y.add(r) >= *cutoff {
            1u32
        } else {
            0u32
        };
        let take: u32;
        ptx_asm!("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;",out("=r") take,in("r") keep);
        let value = if take == 1 {
            dense(w.add(r * 2048), x, 2048)
        } else {
            f32::NEG_INFINITY
        };
        if lane() == 0 {
            *y.add(r) = value;
        }
    }
}
