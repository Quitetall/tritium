#[inline(always)]
fn to_half(x: f32) -> u16 {
    let h: u16;
    unsafe {
        ptx_asm!("cvt.rn.f16.f32 %0, %1;",out("=h") h,in("f") x,options(register_only));
    }
    h
}
#[inline(always)]
fn from_half(h: u16) -> f32 {
    let x: f32;
    unsafe {
        ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") x,in("h") h,options(register_only));
    }
    x
}
#[inline(always)]
fn pair(a: u16, b: u16) -> u32 {
    a as u32 | ((b as u32) << 16)
}
#[cfg(not(tritium_sm75))]
#[inline(always)]
fn mma_h(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let (x, y, z, w): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};",
 out("=f") x,out("=f") y,out("=f") z,out("=f") w,in("r") a[0],in("r") a[1],in("r") a[2],in("r") a[3],in("r") b[0],in("r") b[1],in("r") c[0],in("r") c[1],in("r") c[2],in("r") c[3]);
    }
    [x, y, z, w]
}
#[cfg(tritium_sm75)]
#[inline(always)]
fn mma_h(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    turing_half(a, b, c)
}

#[kernel]
pub unsafe fn dflash_split_act(x: *const f32, out: *mut u16, m: u32, k: u32) {
    let m = m as usize;
    let k = k as usize;
    let row = thread::blockIdx_x() as usize;
    let mut i = thread::threadIdx_x() as usize;
    unsafe {
        while i < k {
            let col = i / 64 * 64 + (i % 16 / 4) * 16 + (i % 64 / 16) * 4 + i % 4;
            *out.add(row * k + i) = if row < m {
                to_half(*x.add(row * k + col))
            } else {
                0
            };
            i += thread::blockDim_x() as usize;
        }
    }
}
#[inline(always)]
unsafe fn weight_pair<const FOUR: bool>(
    w: *const u8,
    s: *const u16,
    row: usize,
    k: usize,
    col: usize,
) -> u32 {
    unsafe {
        if FOUR {
            let base = row * (k / 2) + col / 16 * 8;
            let j = col % 16;
            let b = *w.add(base + j / 2);
            let f = from_half(*s.add(row * (k / 64) + col / 64));
            let shift = j % 2 * 4;
            let a = ((b >> shift) & 15) as f32 - 8.0;
            let y = ((*w.add(base + j / 2 + 2) >> shift) & 15) as f32 - 8.0;
            pair(to_half(a * f), to_half(y * f))
        } else {
            let p = w.add(row * k + col).cast::<i8>();
            pair(to_half(*p as f32), to_half(*p.add(1) as f32))
        }
    }
}
// The activation split interleaves 4x4 elements inside each 64-column chunk.
// Four W8 warps split K. W4 uses one warp per tile and the host's split-K ABI.
#[device]
unsafe fn project<const FOUR: bool>(
    weight: *const u8,
    scale: *const u8,
    act: *const u16,
    out: *mut f32,
    partial: *mut f32,
    n: usize,
    k: usize,
    m: usize,
    stride: usize,
) {
    let t = thread::threadIdx_x() as usize;
    let warp = t / 32;
    let lane = t % 32;
    let g = lane / 4;
    let c = lane % 4;
    let tile = thread::blockIdx_x() as usize;
    let r = if FOUR {
        (tile * 8 + warp) * 16 + g
    } else {
        tile * 16 + g
    };
    if r >= n {
        return;
    }
    let split = thread::blockIdx_y() as usize;
    let splits = thread::gridDim_y() as usize;
    static mut S: SharedArray<f32, 512> = SharedArray::UNINIT;
    unsafe {
        let scratch = SharedArray::as_raw_mut_ptr(&raw mut S);
        let mut batch = 0;
        while batch < m {
            let mut acc = [0.0f32; 4];
            let mut chunk = if FOUR {
                k / 256 * split / splits * 4
            } else {
                warp
            };
            // The packer accepts multiples of 64. Keep every prior split
            // boundary for complete 256-column groups, then assign the
            // remaining one to three scale blocks to the final split.
            let end = if FOUR && split + 1 < splits {
                k / 256 * (split + 1) / splits * 4
            } else {
                k / 64
            };
            while chunk < end {
                for step in 0..4 {
                    let mut a = [0u32; 4];
                    for h in 0..2 {
                        for row in 0..2 {
                            let col = chunk * 64
                                + c * 16
                                + if FOUR {
                                    step / 2 * 8 + (step % 2) * 2 + h
                                } else {
                                    step * 4 + h * 2
                                };
                            a[h * 2 + row] =
                                weight_pair::<FOUR>(weight, scale.cast(), r + 8 * row, k, col);
                        }
                    }
                    let p = act.add((batch + g) * k + chunk * 64 + step * 16 + c * 4);
                    acc = mma_h(a, [pair(*p, *p.add(1)), pair(*p.add(2), *p.add(3))], acc);
                }
                chunk += if FOUR { 1 } else { 4 };
            }
            if !FOUR {
                for j in 0..4 {
                    *scratch.add(t * 4 + j) = acc[j];
                }
                thread::sync_threads();
            }
            if FOUR || warp == 0 {
                for j in 0..4 {
                    let token = batch + c * 2 + j % 2;
                    let row = r + j / 2 * 8;
                    if token < m {
                        let mut v = acc[j];
                        if !FOUR {
                            v = 0.0;
                            for w in 0..4 {
                                v += *scratch.add((w * 32 + lane) * 4 + j);
                            }
                            v *= *scale.cast::<f32>().add(row);
                        }
                        if splits == 1 {
                            *out.add(token * stride + row) = v;
                        } else {
                            *partial.add((split * m + token) * n + row) = v;
                        }
                    }
                }
            }
            if !FOUR {
                thread::sync_threads();
            }
            batch += 8;
        }
    }
}
#[kernel]
pub unsafe fn dflash_w8_rows16(
    weight: *const i8,
    scale: *const f32,
    act: *const u16,
    out: *mut f32,
    n: u32,
    k: u32,
    m: u32,
    out_stride: u32,
) {
    let n = n as usize;
    let k = k as usize;
    let m = m as usize;
    let out_stride = out_stride as usize;
    unsafe {
        project::<false>(
            weight.cast(),
            scale.cast(),
            act,
            out,
            core::ptr::null_mut(),
            n,
            k,
            m,
            out_stride,
        );
    }
}
#[kernel]
pub unsafe fn dflash_w4_block16(
    weight: *const u8,
    scale: *const u16,
    act: *const u16,
    out: *mut f32,
    partial: *mut f32,
    n: u32,
    k: u32,
    m: u32,
    out_stride: u32,
) {
    let n = n as usize;
    let k = k as usize;
    let m = m as usize;
    let out_stride = out_stride as usize;
    unsafe {
        project::<true>(weight, scale.cast(), act, out, partial, n, k, m, out_stride);
    }
}
#[kernel]
pub unsafe fn dflash_w8_rows64(
    weight: *const i8,
    scale: *const f32,
    act: *const u16,
    out: *mut f32,
    n: u32,
    k: u32,
    m: u32,
    out_stride: u32,
) {
    let n = n as usize;
    let k = k as usize;
    let m = m as usize;
    let out_stride = out_stride as usize;
    unsafe {
        project::<false>(
            weight.cast(),
            scale.cast(),
            act,
            out,
            core::ptr::null_mut(),
            n,
            k,
            m,
            out_stride,
        );
    }
}
#[kernel]
pub unsafe fn dflash_w4_block64(
    weight: *const u8,
    scale: *const u16,
    act: *const u16,
    out: *mut f32,
    partial: *mut f32,
    n: u32,
    k: u32,
    m: u32,
    out_stride: u32,
) {
    let n = n as usize;
    let k = k as usize;
    let m = m as usize;
    let out_stride = out_stride as usize;
    unsafe {
        project::<true>(weight, scale.cast(), act, out, partial, n, k, m, out_stride);
    }
}

#[kernel]
pub unsafe fn dflash_concat_features(
    features: *const f32,
    out: *mut f32,
    layers: u32,
    rows: u32,
    hidden: u32,
    stride: u32,
) {
    let layers = layers as usize;
    let rows = rows as usize;
    let hidden = hidden as usize;
    let stride = stride as usize;
    let i = thread::index_1d().get();
    if i < layers * rows * hidden {
        unsafe {
            let col = i % hidden;
            let r = i / hidden % rows;
            let l = i / hidden / rows;
            *out.add((r * layers + l) * hidden + col) =
                *features.add((l * stride + r) * hidden + col);
        }
    }
}
#[kernel]
pub unsafe fn dflash_norm_rope(
    input_src: *const f32,
    in_stride: u32,
    in_offset: u32,
    norm: *const f32,
    inv_freq: *const f32,
    out: *mut f32,
    out_stride: u32,
    position0: i32,
    eps: f32,
    value_cache: *mut f32,
    value_offset: u32,
) {
    let in_stride = in_stride as usize;
    let in_offset = in_offset as usize;
    let out_stride = out_stride as usize;
    let position0 = position0 as usize;
    let value_offset = value_offset as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut V: SharedArray<f32, 128> = SharedArray::UNINIT;
    let t = thread::threadIdx_x() as usize;
    let h = thread::blockIdx_x() as usize;
    let r = thread::blockIdx_y() as usize;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        let v = SharedArray::as_raw_mut_ptr(&raw mut V);
        let x = *input_src.add(r * in_stride + in_offset + h * 128 + t);
        let f = inv(reduce::<false>(x * x, tmp) / 128.0 + eps);
        *v.add(t) = x * f * *norm.add(t);
        thread::sync_threads();
        let j = t % 64;
        let theta = (position0 + r) as f32 * *inv_freq.add(j);
        let a = *v.add(j);
        let b = *v.add(j + 64);
        let dst = r * out_stride + h * 128 + t;
        *out.add(dst) = if t < 64 {
            a.mul_add(theta.cos(), -b * theta.sin())
        } else {
            b.mul_add(theta.cos(), a * theta.sin())
        };
        if !value_cache.is_null() {
            *value_cache.add(dst) = *input_src.add(r * in_stride + value_offset + h * 128 + t);
        }
    }
}
#[kernel]
pub unsafe fn dflash_attention(
    query: *const f32,
    key_cache: *const f32,
    value_cache: *const f32,
    out: *mut f32,
    position0: i32,
    block_rows: i32,
    causal: i32,
    window: i32,
    heads: i32,
    kv_heads: i32,
    scale: f32,
) {
    let position0 = position0 as usize;
    let block_rows = block_rows as usize;
    let causal = causal as usize;
    let window = window as usize;
    let heads = heads as usize;
    let kv_heads = kv_heads as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let h = thread::blockIdx_x() as usize;
    let r = thread::blockIdx_y() as usize;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        let first = if window > 0 {
            (position0 + r + 1).saturating_sub(window)
        } else {
            0
        };
        let end = position0 + if causal != 0 { r + 1 } else { block_rows };
        let base = (r * heads + h) * 128;
        let kv = h / (heads / kv_heads);
        let scores = DynamicSharedArray::<f32>::get();
        let mut j = t / 32;
        while j < end - first {
            let mut dot = 0.0;
            let mut i = t % 32;
            while i < 128 {
                dot = (*query.add(base + i))
                    .mul_add(*key_cache.add(((first + j) * kv_heads + kv) * 128 + i), dot);
                i += 32;
            }
            let v = warp::<false>(dot);
            if t % 32 == 0 {
                *scores.add(j) = v * scale;
            }
            j += step / 32;
        }
        thread::sync_threads();
        let mut peak = f32::NEG_INFINITY;
        j = t;
        while j < end - first {
            peak = peak.max(*scores.add(j));
            j += step;
        }
        let mx = reduce::<true>(peak, tmp);
        let mut sum = 0.0;
        j = t;
        while j < end - first {
            let v = (*scores.add(j) - mx).exp();
            *scores.add(j) = v;
            sum += v;
            j += step;
        }
        let f = 1.0 / reduce::<false>(sum, tmp);
        thread::sync_threads();
        let mut i = t;
        while i < 128 {
            let mut v = 0.0;
            for j in 0..end - first {
                v = (*scores.add(j))
                    .mul_add(*value_cache.add(((first + j) * kv_heads + kv) * 128 + i), v);
            }
            *out.add(base + i) = v * f;
            i += step;
        }
    }
}
#[kernel]
pub unsafe fn dflash_swiglu_fused(gate_up: *const f32, out: *mut f32, width: u32, rows: u32) {
    let width = width as usize;
    let rows = rows as usize;
    let i = thread::index_1d().get();
    if i < rows * width {
        let j = i / width * 2 * width + i % width;
        unsafe {
            *out.add(i) = silu(*gate_up.add(j)) * *gate_up.add(j + width);
        }
    }
}
#[kernel]
pub unsafe fn dflash_reduce(
    partial: *const f32,
    out: *mut f32,
    n: u32,
    m: u32,
    splits: u32,
    out_stride: u32,
) {
    let n = n as usize;
    let m = m as usize;
    let splits = splits as usize;
    let out_stride = out_stride as usize;
    let i = thread::index_1d().get();
    if i < m * n {
        unsafe {
            let mut v = 0.0;
            for j in 0..splits {
                v += *partial.add(j * m * n + i);
            }
            *out.add(i / n * out_stride + i % n) = v;
        }
    }
}
#[kernel]
pub unsafe fn dflash_grouped_conv(
    x: *const f32,
    dynamic: *const f32,
    dynamic_stride: u32,
    dynamic_offset: u32,
    base: *const f32,
    out: *mut f32,
    rows: u32,
    hidden: u32,
    group_size: u32,
    taps: u32,
) {
    let dynamic_stride = dynamic_stride as usize;
    let dynamic_offset = dynamic_offset as usize;
    let rows = rows as usize;
    let hidden = hidden as usize;
    let group_size = group_size as usize;
    let taps = taps as usize;
    let i = thread::index_1d().get();
    if i >= rows * hidden {
        return;
    }
    let t = i / hidden;
    let c = i % hidden;
    let mut sum = 0.0;
    unsafe {
        for j in 0..taps.min(t + 1) {
            let v = *x.add(i - j * hidden);
            sum = (*base.add(j * hidden + c)).mul_add(v, sum);
            sum = (*dynamic.add(
                t * dynamic_stride + dynamic_offset + j * (hidden / group_size) + c / group_size,
            ))
            .mul_add(v, sum);
        }
        *out.add(i) = sum;
    }
}
#[kernel]
pub unsafe fn dflash_topk(
    values: *const f32,
    indices: *const u32,
    len: u32,
    row_stride: u32,
    chunk_len: u32,
    k: u32,
    out_value: *mut f32,
    out_index: *mut u32,
) {
    let len = len as usize;
    let row_stride = row_stride as usize;
    let chunk_len = chunk_len as usize;
    let k = k as usize;
    let row = thread::blockIdx_y() as usize;
    let chunk = thread::blockIdx_x() as usize;
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    static mut S: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut I: SharedArray<u32, 256> = SharedArray::UNINIT;
    unsafe {
        let v = SharedArray::as_raw_mut_ptr(&raw mut S);
        let ids = SharedArray::as_raw_mut_ptr(&raw mut I);
        let mut bound = f32::INFINITY;
        let mut prev = 0u32;
        for j in 0..k {
            let mut best = f32::NEG_INFINITY;
            let mut id = u32::MAX;
            let mut col = chunk * chunk_len + t;
            while col < len.min((chunk + 1) * chunk_len) {
                let i = row * row_stride + col;
                let x = *values.add(i);
                let u = if indices.is_null() {
                    col as u32
                } else {
                    *indices.add(i)
                };
                if (j == 0 || x < bound || (x == bound && u > prev))
                    && u != u32::MAX
                    && (x > best || (x == best && u < id))
                {
                    best = x;
                    id = u;
                }
                col += step;
            }
            *v.add(t) = best;
            *ids.add(t) = id;
            thread::sync_threads();
            let mut delta = step / 2;
            while delta != 0 {
                if t < delta {
                    let x = *v.add(t + delta);
                    let u = *ids.add(t + delta);
                    if x > *v.add(t) || (x == *v.add(t) && u < *ids.add(t)) {
                        *v.add(t) = x;
                        *ids.add(t) = u;
                    }
                }
                thread::sync_threads();
                delta /= 2;
            }
            bound = *v;
            prev = *ids;
            if t == 0 {
                let at = (row * thread::gridDim_x() as usize + chunk) * k + j;
                *out_value.add(at) = bound;
                *out_index.add(at) = prev;
            }
            thread::sync_threads();
        }
    }
}
#[kernel]
pub unsafe fn dflash_select_path(
    unary: *const f32,
    candidates: *const u32,
    hidden: *const f32,
    hidden_stride: u32,
    predecessor_codebook: *const u16,
    successor_codebook: *const u16,
    anchor: u32,
    tokens: *mut u32,
    rows: u32,
    k: u32,
    rank: u32,
) {
    let hidden_stride = hidden_stride as usize;
    let anchor = anchor as usize;
    let rows = rows as usize;
    let k = k as usize;
    let rank = rank as usize;
    let t = thread::threadIdx_x() as usize;
    let w = t / 32;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    unsafe {
        let scores = SharedArray::as_raw_mut_ptr(&raw mut S);
        let mut prev = anchor;
        for p in 0..rows {
            if w < k {
                let id = *candidates.add(p * k + w);
                let mut dot = 0.0;
                if id != u32::MAX {
                    let mut r = t % 32;
                    while r < rank {
                        let a = f32::from_bits(
                            (*predecessor_codebook.add(prev * rank + r) as u32) << 16,
                        );
                        let b = f32::from_bits(
                            (*successor_codebook.add(id as usize * rank + r) as u32) << 16,
                        );
                        dot = (a * *hidden.add(p * hidden_stride + r)).mul_add(b, dot);
                        r += 32;
                    }
                }
                let score = warp::<false>(dot);
                if t % 32 == 0 {
                    *scores.add(w) = if id == u32::MAX {
                        f32::NEG_INFINITY
                    } else {
                        *unary.add(p * k + w) + score
                    };
                }
            }
            thread::sync_threads();
            if t == 0 {
                let mut best = 0;
                for j in 1..k {
                    if *scores.add(j) > *scores.add(best) {
                        best = j;
                    }
                }
                *tokens.add(p) = *candidates.add(p * k + best);
            }
            thread::sync_threads();
            prev = *tokens.add(p) as usize;
        }
    }
}
