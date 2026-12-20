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

// Packed additive ABI. Upload validates the header and all metadata spans.
// Bytewise loads allow unaligned planes and scale tables.
use cuda_device::{device, ptx_asm};
#[inline(always)]
unsafe fn word(p: *const u8) -> usize {
    unsafe {
        (*p as usize)
            | ((*p.add(1) as usize) << 8)
            | ((*p.add(2) as usize) << 16)
            | ((*p.add(3) as usize) << 24)
    }
}
#[inline(always)]
unsafe fn h(p: *const u8, i: usize) -> usize {
    unsafe { word(p.add(i * 4)) }
}
#[inline(always)]
unsafe fn digit(data: *const u8, codec: usize, i: usize) -> i32 {
    unsafe {
        if codec == 0 {
            return ((*data.add(i / 4) >> (2 * (i % 4))) & 3) as i32 - 1;
        }
        if codec == 1 {
            let mut code = *data.add(i / 5);
            for _ in 0..i % 5 {
                code /= 3;
            }
            return (code % 3) as i32 - 1;
        }
        let bit = i / 4 * 5;
        let ptr = data.add(bit / 8);
        let mut packed = *ptr as u32;
        if bit % 8 > 3 {
            packed |= (*ptr.add(1) as u32) << 8;
        }
        let code = packed >> (bit % 8);
        let zero = (code & 3) as usize;
        let lane = i % 4;
        if lane == zero {
            return 0;
        }
        let sign = lane - usize::from(lane > zero);
        if code & (4 << sign) != 0 { 1 } else { -1 }
    }
}
#[inline(always)]
unsafe fn plane_data(p: *const u8, plane: usize) -> *const u8 {
    unsafe {
        p.add(if h(p, 13) != 0 {
            h(p.add(h(p, 10)), plane)
        } else {
            60 + plane * h(p, 12)
        })
    }
}
#[inline(always)]
unsafe fn row_start(p: *const u8, plane: usize, row: usize, scales: bool) -> usize {
    unsafe {
        let planes = h(p, 2);
        h(
            p.add(h(p, 10)),
            planes + (plane + if scales { planes } else { 0 }) * (h(p, 0) + 1) + row,
        )
    }
}
#[inline(always)]
unsafe fn plane_scale(p: *const u8, plane: usize, index: usize) -> f32 {
    unsafe {
        let width = h(p, 5);
        let ptr = p.add(h(p, 9) + index * width);
        let mut value = if width == 2 {
            let bits = *ptr as u16 | ((*ptr.add(1) as u16) << 8);
            let v: f32;
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") v,in("h") bits,options(register_only));
            v
        } else {
            f32::from_bits(word(ptr) as u32)
        };
        if h(p, 6) == 0 {
            let ratio = f32::from_bits(h(p, 8) as u32);
            for _ in 0..plane {
                value *= ratio;
            }
        }
        value
    }
}
#[inline(always)]
unsafe fn stored(p: *const u8, row: usize, col: usize) -> f32 {
    unsafe {
        let cols = h(p, 1);
        let tensor = h(p, 7) != 0;
        let group = h(p, 3);
        let independent = h(p, 6) != 0;
        let mut sum = 0.0;
        for plane in 0..h(p, 2) {
            let (coeff, index) = if h(p, 13) == 0 {
                let unit = if tensor {
                    0
                } else {
                    row * cols.div_ceil(group) + col / group
                };
                (
                    row * cols + col,
                    if independent {
                        plane * h(p, 14) + unit
                    } else {
                        unit
                    },
                )
            } else {
                let width = h(p, 12);
                let counts = p.add(h(p, 11) + row * cols.div_ceil(width));
                let tile = col / width;
                if *counts.add(tile) as usize <= plane {
                    continue;
                }
                let mut coeff = row_start(p, plane, row, false);
                let mut index = row_start(p, plane, row, true);
                for j in 0..tile {
                    let count = *counts.add(j) as usize;
                    if count > plane {
                        coeff += width;
                    }
                    if !tensor && count > if independent { plane } else { 0 } {
                        index += width.div_ceil(group);
                    }
                }
                (
                    coeff + col % width,
                    if tensor {
                        plane
                    } else {
                        index + (col % width) / group
                    },
                )
            };
            sum +=
                digit(plane_data(p, plane), h(p, 4), coeff) as f32 * plane_scale(p, plane, index);
        }
        sum
    }
}
#[kernel]
pub unsafe fn semantic_additive_gather(
    p: *const u8,
    ids: *const u32,
    out: *mut f32,
    selected: u32,
) {
    let i = thread::index_1d().get();
    unsafe {
        let cols = h(p, 1);
        if i < selected as usize * cols {
            *out.add(i) = stored(p, *ids.add(i / cols) as usize, i % cols);
        }
    }
}
#[kernel]
pub unsafe fn semantic_additive_validate_finite(p: *const u8, invalid: *mut u32) {
    let mut i = thread::index_1d().get();
    let stride = thread::gridDim_x() as usize * thread::blockDim_x() as usize;
    unsafe {
        let cols = h(p, 1);
        while i < h(p, 0) * cols {
            if !stored(p, i / cols, i % cols).is_finite() {
                ptx_asm!("atom.global.exch.b32 _, [%0], 1;",in("l") invalid,clobber("memory"));
            }
            i += stride;
        }
    }
}
#[kernel]
pub unsafe fn semantic_activation_check_finite(values: *const f32, invalid: *mut u32, count: u32) {
    let i = thread::index_1d().get();
    unsafe {
        if i < count as usize && !(*values.add(i)).is_finite() {
            ptx_asm!("atom.global.or.b32 _, [%0], 1;",in("l") invalid,clobber("memory"));
        }
    }
}

#[inline(always)]
fn fold(sum: f32, x: f32, d: i32) -> f32 {
    match d {
        1 => sum + x,
        -1 => sum - x,
        _ => sum,
    }
}

// Cooperative loads preserve the scalar fold, including signed zero and
// skipped digits. Only lane zero commits the accumulated result.
#[device]
unsafe fn ordered<const WARP: bool>(
    mut acc: f32,
    a: *const f32,
    data: *const u8,
    codec: usize,
    base: usize,
    len: usize,
) -> f32 {
    unsafe {
        if !WARP {
            for j in 0..len {
                acc = fold(acc, *a.add(j), digit(data, codec, base + j));
            }
            return acc;
        }
        let lane = thread::threadIdx_x() as usize % 32;
        let mut start = 0;
        while start < len {
            let i = start + lane;
            let v = if i < len { *a.add(i) } else { 0.0 };
            let d = if i < len {
                digit(data, codec, base + i)
            } else {
                0
            };
            for src in 0..(len - start).min(32) {
                let x: f32;
                let code: i32;
                ptx_asm!("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") x,in("f") v,in("r") src as u32);
                ptx_asm!("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") code,in("r") d,in("r") src as u32);
                if lane == 0 {
                    acc = fold(acc, x, code);
                }
            }
            start += 32;
        }
        acc
    }
}

#[device]
unsafe fn matmul<const WARP: bool>(p: *const u8, act: *const f32, out: *mut f32, batch: u32) {
    let at = thread::index_1d().get() / if WARP { 32 } else { 1 };
    unsafe {
        let rows = h(p, 0);
        if at >= rows * batch as usize {
            return;
        }
        let (row, cols) = (at % rows, h(p, 1));
        let a = act.add(at / rows * cols);
        let (compact, tensor, independent) = (h(p, 13) != 0, h(p, 7) != 0, h(p, 6) != 0);
        let group = if tensor { cols } else { h(p, 3) };
        let width = if compact { h(p, 12) } else { cols };
        let tiles = cols.div_ceil(width);
        let mut sum = 0.0;
        for plane in 0..h(p, 2) {
            let data = plane_data(p, plane);
            let mut coeff = if compact {
                row_start(p, plane, row, false)
            } else {
                row * cols
            };
            let mut si = if compact {
                row_start(p, plane, row, true)
            } else {
                let unit = if tensor {
                    0
                } else {
                    row * cols.div_ceil(group)
                };
                if independent {
                    plane * h(p, 14) + unit
                } else {
                    unit
                }
            };
            let mut part = 0.0;
            for tile in 0..tiles {
                let col = tile * width;
                let len = width.min(cols - col);
                if compact {
                    let count = *p.add(h(p, 11) + row * tiles + tile) as usize;
                    if count <= plane {
                        if !tensor && !independent && count > 0 {
                            si += len.div_ceil(group);
                        }
                        continue;
                    }
                }
                let mut j = 0;
                while j < len {
                    part = ordered::<WARP>(
                        part,
                        a.add(col + j),
                        data,
                        h(p, 4),
                        coeff + j,
                        group.min(len - j),
                    );
                    if !tensor {
                        sum += part * plane_scale(p, plane, si);
                        si += 1;
                        part = 0.0;
                    }
                    j += group;
                }
                coeff += len;
            }
            if tensor {
                sum += part * plane_scale(p, plane, if compact { plane } else { si });
            }
        }
        if !WARP || thread::threadIdx_x() % 32 == 0 {
            *out.add(at) = sum;
        }
    }
}
#[kernel]
pub unsafe fn semantic_additive_matmul(p: *const u8, act: *const f32, out: *mut f32, batch: u32) {
    unsafe {
        matmul::<false>(p, act, out, batch);
    }
}
#[kernel]
pub unsafe fn semantic_additive_matmul_ordered_warp(
    p: *const u8,
    act: *const f32,
    out: *mut f32,
    batch: u32,
) {
    unsafe {
        matmul::<true>(p, act, out, batch);
    }
}

#[inline(always)]
unsafe fn b3_layout(p: *const u8) -> bool {
    unsafe {
        h(p, 13) == 0
            && h(p, 4) == 1
            && h(p, 3) == 128
            && h(p, 5) == 2
            && h(p, 6) == 1
            && h(p, 7) == 0
    }
}

// One lane owns each output row. Cooperatively stage a group of 128
// activations and up to 28 packed bytes per row, including its start phase.
#[device]
unsafe fn b3_rows<const TILE: usize>(p: *const u8, act: *const f32, out: *mut f32, batch: u32) {
    let b = thread::blockIdx_y() as usize;
    let lane = thread::threadIdx_x() as usize;
    let first = thread::blockIdx_x() as usize * TILE;
    let row = first + lane;
    unsafe {
        if b >= batch as usize || !b3_layout(p) {
            return;
        }
        let values = cuda_device::DynamicSharedArray::<f32>::get();
        let codes = values.add(128).cast::<u8>();
        let (rows, cols) = (h(p, 0), h(p, 1));
        let groups = cols.div_ceil(128);
        let mut sum = 0.0;
        for plane in 0..h(p, 2) {
            let data = plane_data(p, plane);
            for group in 0..groups {
                let start = group * 128;
                let len = 128.min(cols - start);
                *values.add(lane) = if lane < len {
                    *act.add(b * cols + start + lane)
                } else {
                    0.0
                };
                let mut i = lane;
                while i < TILE * 28 {
                    let r = first + i / 28;
                    let coeff = r * cols + start;
                    *codes.add(i) = if r < rows && i % 28 < (coeff % 5 + len).div_ceil(5) {
                        *data.add(coeff / 5 + i % 28)
                    } else {
                        0
                    };
                    i += 128;
                }
                thread::sync_threads();
                if lane < TILE && row < rows {
                    let part = ordered::<false>(
                        0.0,
                        values,
                        codes.add(lane * 28),
                        1,
                        (row * cols + start) % 5,
                        len,
                    );
                    sum += part * plane_scale(p, plane, plane * h(p, 14) + row * groups + group);
                }
                thread::sync_threads();
            }
        }
        if lane < TILE && row < rows {
            *out.add(b * rows + row) = sum;
        }
    }
}
#[kernel]
pub unsafe fn semantic_additive_matmul_b3_rows_8(
    p: *const u8,
    act: *const f32,
    out: *mut f32,
    batch: u32,
) {
    unsafe {
        b3_rows::<8>(p, act, out, batch);
    }
}
#[kernel]
pub unsafe fn semantic_additive_matmul_b3_rows_32(
    p: *const u8,
    act: *const f32,
    out: *mut f32,
    batch: u32,
) {
    unsafe {
        b3_rows::<32>(p, act, out, batch);
    }
}
#[kernel]
pub unsafe fn semantic_additive_matmul_b3_groups(
    p: *const u8,
    act: *const f32,
    out: *mut f32,
    batch: u32,
) {
    let row = thread::blockIdx_x() as usize;
    let b = thread::blockIdx_y() as usize;
    let lane = thread::threadIdx_x() as usize;
    unsafe {
        let (rows, cols, planes) = (h(p, 0), h(p, 1), h(p, 2));
        if b >= batch as usize
            || row >= rows
            || thread::blockDim_x() != 128
            || cols == 0
            || cols > 17408
            || planes == 0
            || planes > 3
            || !b3_layout(p)
        {
            return;
        }
        let scratch = cuda_device::DynamicSharedArray::<f32>::get();
        let groups = cols.div_ceil(128);
        let mut i = lane;
        while i < groups * planes {
            let start = i % groups * 128;
            *scratch.add(i) = ordered::<false>(
                0.0,
                act.add(b * cols + start),
                plane_data(p, i / groups),
                1,
                row * cols + start,
                128.min(cols - start),
            );
            i += 128;
        }
        thread::sync_threads();
        if lane == 0 {
            let mut sum = 0.0;
            for plane in 0..planes {
                for group in 0..groups {
                    sum += *scratch.add(plane * groups + group)
                        * plane_scale(p, plane, plane * h(p, 14) + row * groups + group);
                }
            }
            *out.add(b * rows + row) = sum;
        }
    }
}

#[inline(always)]
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}
#[kernel]
pub unsafe fn semantic_qwen_attention_gate(attention: *mut f32, gate: *const f32, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            *attention.add(i) *= 1.0 / (1.0 + (-*gate.add(i)).exp());
        }
    }
}
#[kernel]
pub unsafe fn semantic_swiglu(gate: *mut f32, up: *const f32, invalid: *mut u32, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            let z = *gate.add(i);
            let u = *up.add(i);
            let y = silu(z) * u;
            if !z.is_finite() || !u.is_finite() || !y.is_finite() {
                ptx_asm!("atom.global.or.b32 _, [%0], 1;",in("l") invalid,clobber("memory"));
            }
            *gate.add(i) = y;
        }
    }
}
#[kernel]
pub unsafe fn semantic_delta_convolution(
    raw: *const f32,
    weights: *const f32,
    history: *mut f32,
    output: *mut f32,
    width: u32,
    taps: u32,
    tokens: u32,
) {
    let c = thread::index_1d().get();
    if c >= width as usize {
        return;
    }
    unsafe {
        let k = taps as usize;
        let hist = history.add(c * k);
        for t in 0..tokens as usize {
            for i in 1..k {
                *hist.add(i - 1) = *hist.add(i);
            }
            let at = t * width as usize + c;
            *hist.add(k - 1) = *raw.add(at);
            let mut sum = 0.0;
            for i in 0..k {
                sum += *hist.add(i) * *weights.add(c * k + i);
            }
            *output.add(at) = silu(sum);
        }
    }
}

#[kernel]
pub unsafe fn semantic_causal_attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    heads: u32,
    kv: u32,
    dim: u32,
    offset: u32,
    scale: f32,
) {
    let id = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let n = thread::blockDim_x() as usize;
    let d = dim as usize;
    let h = id % heads as usize / (heads / kv) as usize;
    unsafe {
        let s = cuda_device::DynamicSharedArray::<f32>::get();
        let query = if lane < d { *q.add(id * d + lane) } else { 0.0 };
        let (mut peak, mut den, mut acc) = (f32::NEG_INFINITY, 0.0, 0.0);
        for t in 0..(offset as usize + id / heads as usize + 1) {
            let at = (t * kv as usize + h) * d + lane;
            *s.add(lane) = if lane < d { query * *k.add(at) } else { 0.0 };
            thread::sync_threads();
            let mut step = n / 2;
            while step > 0 {
                if lane < step {
                    *s.add(lane) += *s.add(lane + step);
                }
                thread::sync_threads();
                step /= 2;
            }
            if lane == 0 {
                let score = *s * scale;
                let next = peak.max(score);
                let alpha = (peak - next).exp();
                let weight = (score - next).exp();
                den = den * alpha + weight;
                peak = next;
                *s.add(n) = alpha;
                *s.add(n + 1) = weight;
                *s.add(n + 2) = den;
            }
            thread::sync_threads();
            if lane < d {
                acc = acc * *s.add(n) + *s.add(n + 1) * *v.add(at);
            }
            thread::sync_threads();
        }
        if lane < d {
            *out.add(id * d + lane) = acc / *s.add(n + 2);
        }
    }
}

#[kernel]
pub unsafe fn semantic_delta_mixer(
    qkv: *const f32,
    z: *const f32,
    beta: *const f32,
    decay: *const f32,
    logs: *const f32,
    bias: *const f32,
    norm: *const f32,
    state: *mut f32,
    out: *mut f32,
    heads: u32,
    dk: u32,
    dv: u32,
    group: u32,
    tokens: u32,
    scale: f32,
    eps: f32,
) {
    let head = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    // One warp advances the recurrent state. Explicit warp barriers keep
    // the ordered normalization and lane-strided updates converged.
    if lane >= 32 {
        return;
    }
    let (dk, dv, heads, group) = (dk as usize, dv as usize, heads as usize, group as usize);
    let kw = heads / group * dk;
    let vw = heads * dv;
    unsafe {
        let k = cuda_device::DynamicSharedArray::<f32>::get();
        let q = k.add(dk);
        let core = q.add(dk);
        let s = core.add(dv);
        for t in 0..tokens as usize {
            let base = t * (2 * kw + vw);
            if lane == 0 {
                let src = qkv.add(base + head / group * dk);
                let (mut qs, mut ks) = (0.0, 0.0);
                for i in 0..dk {
                    let a = *src.add(i);
                    let b = *src.add(kw + i);
                    qs += a * a;
                    ks += b * b;
                }
                let qi = (1.0 / (qs + 1e-6).sqrt()) * scale;
                let ki = 1.0 / (ks + 1e-6).sqrt();
                for i in 0..dk {
                    *q.add(i) = *src.add(i) * qi;
                    *k.add(i) = *src.add(kw + i) * ki;
                }
                let j = t * heads + head;
                *s = 1.0 / (1.0 + (-*beta.add(j)).exp());
                let step = *decay.add(j) + *bias.add(head);
                let soft = if step > 20.0 {
                    step
                } else {
                    step.exp().ln_1p()
                };
                *s.add(1) = (-(*logs.add(head)).exp() * soft).exp();
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let mut channel = lane;
            while channel < dv {
                let v = head * dv + channel;
                let row = state.add(head * dk * dv + channel);
                let mut mem = 0.0;
                for i in 0..dk {
                    *row.add(i * dv) *= *s.add(1);
                    mem += *k.add(i) * *row.add(i * dv);
                }
                let delta = *s * (*qkv.add(base + 2 * kw + v) - mem);
                let mut mix = 0.0;
                for i in 0..dk {
                    *row.add(i * dv) += *k.add(i) * delta;
                    mix += *q.add(i) * *row.add(i * dv);
                }
                *core.add(channel) = mix;
                channel += 32;
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            if lane == 0 {
                let mut var = 0.0;
                for i in 0..dv {
                    let x = *core.add(i);
                    var += x * x;
                }
                *s.add(2) = 1.0 / (var / dv as f32 + eps).sqrt();
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let mut channel = lane;
            while channel < dv {
                let v = head * dv + channel;
                let i = t * vw + v;
                *out.add(i) = *core.add(channel) * *s.add(2) * *norm.add(channel) * silu(*z.add(i));
                channel += 32;
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
    }
}
