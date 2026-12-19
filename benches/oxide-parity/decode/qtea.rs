// ABI and preconditions are provided by the host's checked QTEA layout.
// Wire offsets need not be word aligned. Read little-endian fields bytewise.
use cuda_device::{SharedArray, device, kernel, thread, warp};

#[device]
unsafe fn word(p: *const u8) -> u32 {
    unsafe {
        *p as u32
            | ((*p.add(1) as u32) << 8)
            | ((*p.add(2) as u32) << 16)
            | ((*p.add(3) as u32) << 24)
    }
}

#[device]
fn fp8(code: u8) -> f32 {
    let e = ((code & 127) >> 3) as u32;
    let f = (code & 7) as u32;
    let mag = if e == 0 {
        f as f32 * 0.001953125
    } else {
        (8 + f) as f32 * f32::from_bits((e + 117) << 23)
    };
    f32::from_bits(mag.to_bits() ^ (((code & 128) as u32) << 24))
}

#[device]
unsafe fn weight(
    w: *const u8,
    row: u32,
    col: u32,
    rows: u32,
    cols: u32,
    group: u32,
    count: u32,
    trits: usize,
    params: usize,
    multipliers: usize,
    residuals: usize,
    record: usize,
    positions: usize,
) -> f32 {
    unsafe {
        let flat = row as usize * cols as usize + col as usize;
        let pow = match flat % 5 {
            0 => 1,
            1 => 3,
            2 => 9,
            3 => 27,
            _ => 81,
        };
        let trit = (*w.add(trits + flat / 5) / pow % 3) as i32 - 1;
        let pair = w.add(params + ((col / group) as usize * rows as usize + row as usize) * 8);
        let multiplier = f32::from_bits(word(w.add(multipliers + col as usize * 4)));
        let mut result = f32::from_bits(word(pair)) * multiplier * trit as f32
            + f32::from_bits(word(pair.add(4)));
        let mut lo = 0;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if word(w.add(residuals + mid as usize * record)) < col {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < count {
            let p = w.add(residuals + lo as usize * record);
            if word(p) == col {
                let q = row as usize / 4;
                let idx = (*p.add(8 + q / 4) >> ((q % 4) * 2)) & 3;
                if idx as u32 == row % 4 {
                    result += fp8(*p.add(8 + positions + q)) / f32::from_bits(word(p.add(4)));
                }
            }
        }
        result
    }
}

#[kernel]
pub unsafe fn qtea_matmul_ordered(
    w: *const u8,
    x: *const f32,
    out: *mut f32,
    n: u32,
    rows: u32,
    cols: u32,
    group: u32,
    count: u32,
    trits: usize,
    params: usize,
    multipliers: usize,
    residuals: usize,
    record: usize,
    positions: usize,
) {
    static mut PRODUCTS: SharedArray<f32, 128> = SharedArray::UNINIT;
    let t = thread::threadIdx_x();
    let lane = t % 32;
    let item = thread::blockIdx_x() * 4 + t / 32;
    if item >= n {
        return;
    }
    unsafe {
        let buf = SharedArray::as_raw_mut_ptr(&raw mut PRODUCTS).add((t - lane) as usize);
        let input = x.add((item / rows) as usize * cols as usize);
        let mut start = 0usize;
        let mut acc = 0.0f32;
        while start < cols as usize {
            let col = start + lane as usize;
            if col < cols as usize {
                *buf.add(lane as usize) = *input.add(col)
                    * weight(
                        w,
                        item % rows,
                        col as u32,
                        rows,
                        cols,
                        group,
                        count,
                        trits,
                        params,
                        multipliers,
                        residuals,
                        record,
                        positions,
                    );
            }
            warp::sync_mask(u32::MAX);
            if lane == 0 {
                let mut i = 0;
                while i < 32 && start + i < cols as usize {
                    acc += *buf.add(i);
                    i += 1;
                }
            }
            warp::sync_mask(u32::MAX);
            start += 32;
        }
        if lane == 0 {
            *out.add(item as usize) = acc;
        }
    }
}

#[kernel]
pub unsafe fn qtea_gather(
    w: *const u8,
    ids: *const u32,
    out: *mut f32,
    n: u32,
    rows: u32,
    cols: u32,
    group: u32,
    count: u32,
    trits: usize,
    params: usize,
    multipliers: usize,
    residuals: usize,
    record: usize,
    positions: usize,
) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *out.add(i) = weight(
                w,
                *ids.add(i / cols as usize),
                i as u32 % cols,
                rows,
                cols,
                group,
                count,
                trits,
                params,
                multipliers,
                residuals,
                record,
                positions,
            );
        }
    }
}

#[kernel]
pub unsafe fn qtea_swiglu_device(g: *mut f32, u: *const f32, status: *mut u32, n: u32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let z = *g.add(i);
            let up = *u.add(i);
            let value = z / (1.0 + (-z).exp()) * up;
            if !z.is_finite() || !up.is_finite() || !value.is_finite() {
                cuda_device::ptx_asm!("atom.global.or.b32 _, [%0], 1;", in("l") status, clobber("memory"));
            }
            *g.add(i) = value;
        }
    }
}
