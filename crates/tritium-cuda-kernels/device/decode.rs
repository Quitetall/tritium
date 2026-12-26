// BitNet 2B4T, one-token decode. All buffer sizes, alignments, grid shapes
// and control indices are validated by the host. M=1, KV=f32 and head=f16.
use cuda_device::{DynamicSharedArray, SharedArray, device};

#[kernel]
pub unsafe fn embedding_gather_f32_g(table: *const f32, ctrl: *const i32, n: i32, out: *mut f32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *out.add(i) = *table.add(*ctrl as usize * n as usize + i);
        }
    }
}

#[kernel]
pub unsafe fn rope_kv_fused_g(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    keys: *mut f32,
    values: *mut f32,
    cos: *const f32,
    sin: *const f32,
    ctrl: *const i32,
    nh: i32,
    nkv: i32,
    dim: i32,
    width: i32,
) {
    unsafe {
        rope_kv_fused_g_body::<false>(
            q,
            k,
            v,
            keys,
            values,
            cos,
            sin,
            ctrl,
            nh,
            nkv,
            dim,
            width,
            0 as *mut f32,
        );
    }
}

#[kernel]
pub unsafe fn rope_tiled(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    keys: *mut f32,
    values: *mut f32,
    cos: *const f32,
    sin: *const f32,
    ctrl: *const i32,
    nh: i32,
    nkv: i32,
    dim: i32,
    width: i32,
    mirror: *mut f32,
) {
    unsafe {
        rope_kv_fused_g_body::<true>(
            q, k, v, keys, values, cos, sin, ctrl, nh, nkv, dim, width, mirror,
        );
    }
}

#[device]
unsafe fn rope_kv_fused_g_body<const TILED: bool>(
    q: *mut f32,
    k: *const f32,
    v: *const f32,
    keys: *mut f32,
    values: *mut f32,
    cos: *const f32,
    sin: *const f32,
    ctrl: *const i32,
    nh: i32,
    nkv: i32,
    dim: i32,
    width: i32,
    mirror: *mut f32,
) {
    let i = thread::index_1d().get();
    let half = dim as usize / 2;
    let nq = nh as usize * half;
    let end = nq + nkv as usize * half;
    unsafe {
        let row = *ctrl.add(2) as usize * width as usize;
        // Hint only for committed rows, never the in-flight K/V writes.
        if i >= 2304 && dim == 128 {
            let line = i - 2304;
            if line * 32 < row {
                let ptr = if TILED {
                    mirror.add(line * 32) as *const f32
                } else {
                    keys.add(line * 32)
                };
                let val = values.add(line * 32);
                ptx_asm!("prefetch.global.L2 [%0];",in("l") ptr);
                ptx_asm!("prefetch.global.L2 [%0];",in("l") val);
            }
            return;
        }
        if i < end {
            let j = if i < nq { i } else { i - nq };
            let at = j / half * 2 * half + j % half;
            let pos = *ctrl.add(1) as usize * half + j % half;
            let c = *cos.add(pos);
            let s = *sin.add(pos);
            let src = if i < nq { q as *const f32 } else { k };
            let dst = if i < nq { q } else { keys.add(row) };
            let a = *src.add(at);
            let b = *src.add(at + half);
            let left = a * c - b * s;
            let right = b * c + a * s;
            *dst.add(at) = left;
            *dst.add(at + half) = right;
            if TILED && i >= nq {
                let pos = *ctrl.add(2) as usize;
                *mirror.add(key_index(pos, at)) = left;
                *mirror.add(key_index(pos, at + half)) = right;
            }
        } else if i < end + width as usize {
            *values.add(row + i - end) = *v.add(i - end);
        }
    }
}

// The graph grid is fixed at capture. Select the active stripe count from
// the live KV length and leave prefetch blocks at a fixed offset.
#[kernel]
pub unsafe fn attention_exact(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    nkv: i32,
    dim: i32,
    scale: f32,
    proj: *const u8,
    gate: *const u8,
) {
    unsafe {
        attention_exact_body::<false>(
            q,
            k,
            v,
            out,
            ctrl,
            nkv,
            dim,
            scale,
            proj,
            gate,
            0 as *mut f32,
        );
    }
}

#[kernel]
pub unsafe fn attention_tiled(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    nkv: i32,
    dim: i32,
    scale: f32,
    proj: *const u8,
    gate: *const u8,
    mirror: *mut f32,
) {
    unsafe {
        attention_exact_body::<true>(q, k, v, out, ctrl, nkv, dim, scale, proj, gate, mirror);
    }
}

#[device]
unsafe fn attention_exact_body<const TILED: bool>(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    nkv: i32,
    dim: i32,
    scale: f32,
    proj: *const u8,
    gate: *const u8,
    mirror: *mut f32,
) {
    let block = thread::blockIdx_x() as usize;
    let heads = nkv as usize * 4;
    let max_blocks = heads * (dim as usize / 32);
    if block >= max_blocks {
        // One line per thread per iteration. Limit extra CTAs so
        // attention can occupy the SM while the fetches are pending.
        // Four adjacent spans per CTA so reduced grids retain the
        // entire output projection before shrinking gate/up coverage.
        let lane = (block - max_blocks) * 1024 + thread::threadIdx_x() as usize;
        unsafe {
            let mut j = 0;
            #[unroll]
            while j < 4 {
                let i = lane + j * 256;
                let ptr = if i < 10240 {
                    proj.add(i * 128)
                } else {
                    gate.add((i - 10240) * 128)
                };
                ptx_asm!("prefetch.global.L2 [%0];",in("l") ptr);
                j += 1;
            }
        }
        return;
    }
    let count = unsafe { *ctrl.add(2) as usize + 1 };
    // ctrl[3] is zero for the original adaptive policy. The host may
    // choose a stripe width per context bucket without recapturing.
    let requested = unsafe { *ctrl.add(3) };
    let columns = if dim == 128 && matches!(requested, 32 | 64 | 128) {
        requested as usize
    } else if count <= 64 {
        32
    } else if count < 256 {
        64
    } else {
        dim as usize
    };
    let stripes = dim as usize / columns;
    if block >= heads * stripes {
        return;
    }
    let h = block / stripes;
    let kv = h / 4;
    let t = thread::threadIdx_x() as usize;
    let sc = DynamicSharedArray::<f32>::get();
    static mut MAX: SharedArray<f32, 256> = SharedArray::UNINIT;
    unsafe {
        let red = SharedArray::as_raw_mut_ptr(&raw mut MAX);
        let mut local = f32::NEG_INFINITY;
        let mut j = t;
        while j < count {
            let mut dot = 0.0f32;
            if TILED {
                // A warp spans adjacent tokens for every component, preserving
                // the exact sequential dot order within each lane.
                let key = mirror.add(key_index(j, kv * 128));
                let query = q.add(h * 128);
                let mut i = 0;
                #[unroll]
                while i < 128 {
                    dot += *query.add(i) * *key.add(i * 32);
                    i += 1;
                }
            } else if dim == 128 {
                let key = k.add((j * nkv as usize + kv) * 128);
                let query = q.add(h * 128);

                let mut i = 0usize;
                #[unroll]
                while i < 32 {
                    let (a, b, c, d): (f32, f32, f32, f32);
                    let ptr = key.add(i * 4);
                    ptx_asm!("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
              out("=f") a,out("=f") b,out("=f") c,out("=f") d,in("l") ptr);
                    dot += *query.add(i * 4) * a;
                    dot += *query.add(i * 4 + 1) * b;
                    dot += *query.add(i * 4 + 2) * c;
                    dot += *query.add(i * 4 + 3) * d;
                    i += 1;
                }
            } else {
                let key = k.add((j * 3 + kv) * 64);
                let query = q.add(h * 64);
                let mut i = 0;
                #[unroll]
                while i < 64 {
                    dot += *query.add(i) * *key.add(i);
                    i += 1;
                }
            }
            let x = dot * scale;
            *sc.add(j) = x;
            local = local.max(x);
            j += 256;
        }
        let stride = nkv as usize * dim as usize;
        let mut first = [0.0f32; 128];
        let col = block % stripes * columns + (t & (columns - 1));
        if t >= 256 - columns && count >= 128 {
            let column = v.add(kv * dim as usize + col);
            let mut i = 0;
            #[unroll]
            while i < 128 {
                let val: f32;
                let ptr = column.add(i * stride);
                ptx_asm!("ld.global.f32 %0, [%1];",out("=f") val,in("l") ptr);
                first[i] = val;
                i += 1;
            }
        }
        *red.add(t) = local;
        thread::sync_threads();
        if t < 128 {
            *red.add(t) = (*red.add(t)).max(*red.add(t + 128));
        }
        thread::sync_threads();
        if t < 64 {
            *red.add(t) = (*red.add(t)).max(*red.add(t + 64));
        }
        thread::sync_threads();
        if t < 32 {
            let mut peak = (*red.add(t)).max(*red.add(t + 32));
            let mut level = 0;
            #[unroll]
            while level < 5 {
                let off = 16u32 >> level;
                let other: f32;
                ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") peak,in("r") off);
                peak = peak.max(other);
                level += 1;
            }
            if t == 0 {
                *red = peak;
            }
        }
        thread::sync_threads();
        let mx = *red;
        j = t;
        while j < count {
            *sc.add(j) = ((*sc.add(j) - mx) as f64).exp() as f32;
            j += 256;
        }
        thread::sync_threads();
        if t >= 256 - columns {
            let mut sum = 0.0f32;
            j = 0;
            // Unroll shared loads without changing the ordered denominator.
            while j + 32 <= count {
                let mut i = 0;
                #[unroll]
                while i < 32 {
                    sum += *sc.add(j + i);
                    i += 1;
                }
                j += 32;
            }
            while j + 8 <= count {
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    sum += *sc.add(j + i);
                    i += 1;
                }
                j += 8;
            }
            while j < count {
                sum += *sc.add(j);
                j += 1;
            }
            let inv = 1.0 / sum;

            let mut acc = 0.0;
            let column = v.add(kv * dim as usize + col);
            j = 0;
            if count >= 128 {
                let mut i = 0;
                #[unroll]
                while i < 128 {
                    let weight = *sc.add(i) * inv;
                    acc += if weight != 0.0 {
                        weight * first[i]
                    } else {
                        0.0
                    };
                    i += 1;
                }
                j = 128;
            }
            while j + 32 <= count {
                let mut i = 0;
                #[unroll]
                while i < 32 {
                    let weight = *sc.add(j + i) * inv;
                    let value = *column.add((j + i) * stride);
                    acc += if weight != 0.0 { weight * value } else { 0.0 };
                    i += 1;
                }
                j += 32;
            }
            while j + 8 <= count {
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    let weight = *sc.add(j + i) * inv;
                    let value = *column.add((j + i) * stride);
                    acc += if weight != 0.0 { weight * value } else { 0.0 };
                    i += 1;
                }
                j += 8;
            }
            if j < count {
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    let r = (j + i).min(count - 1);
                    let weight = *sc.add(r) * inv;
                    let value = *column.add(r * stride);
                    if j + i < count && weight != 0.0 {
                        acc += weight * value;
                    }
                    i += 1;
                }
            }
            *out.add(h * dim as usize + col) = acc;
        }
    }
}

#[device]
unsafe fn head_dot(h: *const f32, table: *const u16, width: i32, row: u32, lane: u32) -> f32 {
    unsafe {
        let start = table.add(row as usize * width as usize);
        let mut sum = 0.0f32;
        // Both admitted widths are multiples of 256. Issue eight
        // coalesced half loads per lane while retaining the exact
        // lane-strided f32 summation and the original warp reduction.
        let mut base = 0usize;
        while base < width as usize {
            let mut j = 0usize;
            #[unroll]
            while j < 8 {
                let i = base + lane as usize + 32 * j;
                let half = *start.add(i);
                let value: f32;
                ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") value,in("h") half,options(register_only));
                sum += *h.add(i) * value;
                j += 1;
            }
            base += 256;
        }
        let mut level = 0u32;
        #[unroll]
        while level < 5 {
            let off = 16u32 >> level;
            let other: f32;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") sum,in("r") off);
            sum += other;
            level += 1;
        }
        sum
    }
}

#[kernel]
pub unsafe fn lm_head_warp_f16(
    h: *const f32,
    table: *const u16,
    width: i32,
    vocab: i32,
    out: *mut f32,
) {
    let tid = thread::threadIdx_x();
    let row = thread::blockIdx_x() * 8 + tid / 32;
    if row >= vocab as u32 {
        return;
    }
    let lane = tid & 31;
    unsafe {
        let sum = head_dot(h, table, width, row, lane);
        if lane == 0 {
            *out.add(row as usize) = sum;
        }
    }
}

#[device]
unsafe fn rms_inverse(t: usize, scratch: *mut f32, n: usize, eps: f32) -> f32 {
    unsafe {
        thread::sync_threads();
        // Gather all eight slots per lane in the first warp. Preserve
        // the 128,64,32 tree without intermediate shared-memory writes.
        if t < 32 {
            let a = *scratch.add(t) + *scratch.add(t + 128);
            let b = *scratch.add(t + 64) + *scratch.add(t + 192);
            let c = *scratch.add(t + 32) + *scratch.add(t + 160);
            let d = *scratch.add(t + 96) + *scratch.add(t + 224);
            let mut sum = (a + b) + (c + d);
            let mut level = 0u32;
            #[unroll]
            while level < 5 {
                let off = 16u32 >> level;
                let other: f32;
                ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") sum,in("r") off);
                sum += other;
                level += 1;
            }
            if t == 0 {
                *scratch = sum;
            }
        }
        thread::sync_threads();
        1.0 / (*scratch / n as f32 + eps).sqrt()
    }
}

// One block stages an entire row in dynamic shared memory. The first 256
// threads follow ADR 0018's canonical reduction, including on 512-thread blocks.
#[device]
unsafe fn normalize(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: usize,
    gate: bool,
    row: *mut f32,
    scratch: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let stride = thread::blockDim_x() as usize;
    unsafe {
        let mut j = t;
        while j < n {
            let mut a = *x.add(j);
            if gate {
                a = a.max(0.0);
                a = a * a * *x.add(n + j);
            }
            *row.add(j) = a;
            j += stride;
        }
        thread::sync_threads();
        if t < 256 {
            let mut sum = 0.0f32;
            j = t;
            while j < n {
                let v = *row.add(j);
                sum += v * v;
                j += 256;
            }
            *scratch.add(t) = sum;
        }
        let inv = rms_inverse(t, scratch, n, eps);
        j = t;
        while j < n {
            *row.add(j) = *row.add(j) * inv * *w.add(j);
            j += stride;
        }
        thread::sync_threads();
    }
}

#[kernel]
pub unsafe fn rmsnorm_shared_f32(x: *const f32, w: *const f32, eps: f32, n: i32, out: *mut f32) {
    static mut S: SharedArray<f32, 256> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    unsafe {
        normalize(
            x,
            w,
            eps,
            n as usize,
            false,
            row,
            SharedArray::as_raw_mut_ptr(&raw mut S),
        );
        let mut j = thread::threadIdx_x() as usize;
        while j < n as usize {
            *out.add(j) = *row.add(j);
            j += 256;
        }
    }
}

#[device]
unsafe fn quant_factor(
    t: usize,
    stride: usize,
    scratch: *mut f32,
    scale: *mut f32,
    mut mx: f32,
) -> f32 {
    unsafe {
        // Each warp contributes one maximum. All warps are full.
        // Absolute values have the same order as unsigned IEEE bits.
        let bits: u32;
        #[cfg(tritium_sm75)]
        {
            bits = turing_reduce::<false>(mx.to_bits());
        }
        #[cfg(not(tritium_sm75))]
        ptx_asm!("redux.sync.max.u32 %0, %1, 0xffffffff;",out("=r") bits,in("r") mx.to_bits());
        mx = f32::from_bits(bits);
        if t % 32 == 0 {
            *scratch.add(t / 32) = mx;
        }
        thread::sync_threads();
        if t < 32 {
            let mut peak = if t < stride / 32 {
                *scratch.add(t)
            } else {
                0.0
            };
            let bits: u32;
            #[cfg(tritium_sm75)]
            {
                bits = turing_reduce::<false>(peak.to_bits());
            }
            #[cfg(not(tritium_sm75))]
            ptx_asm!("redux.sync.max.u32 %0, %1, 0xffffffff;",out("=r") bits,in("r") peak.to_bits());
            peak = f32::from_bits(bits);
            if t == 0 {
                *scratch = peak;
            }
        }
        thread::sync_threads();
        let gamma = *scratch;
        if t == 0 {
            *scale = gamma / 127.0;
        }
        if gamma == 0.0 { 0.0 } else { 127.0 / gamma }
    }
}

// A 256-thread block owns one canonical reduction slot per thread.
// Hold the target's values per slot across both reductions. Use
// separate scratch for the maxima so late readers still see the RMS sum.
#[device]
unsafe fn norm_registers<const SLOTS: usize>(
    gate: bool,
    x: *const f32,
    w: *const f32,
    eps: f32,
    out: *mut i8,
    scale: *mut f32,
    tmp: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        let mut values = [0.0f32; SLOTS];
        let mut weights = [0.0f32; SLOTS];
        let mut sum = 0.0;
        let mut i = 0;
        #[unroll]
        while i < SLOTS {
            let idx = t + i * 256;
            let wt: f32;
            let ptr = w.add(idx);
            ptx_asm!("ld.global.f32 %0, [%1];",out("=f") wt,in("l") ptr);
            weights[i] = wt;
            let mut a = *x.add(idx);
            if gate {
                a = a.max(0.0);
                a = a * a * *x.add(SLOTS * 256 + idx);
            }
            values[i] = a;
            sum += a * a;
            i += 1;
        }
        *tmp.add(t) = sum;
        let inv = rms_inverse(t, tmp, SLOTS * 256, eps);
        let mut peak = 0.0f32;
        let mut j = 0;
        #[unroll]
        while j < SLOTS {
            let v = values[j] * inv * weights[j];
            values[j] = v;
            peak = peak.max(v.abs());
            j += 1;
        }
        let factor = quant_factor(t, 256, tmp.add(256), scale, peak);
        let mut k = 0;
        #[unroll]
        while k < SLOTS {
            let v = values[k] * factor;
            let rounded: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") rounded,in("f") v,options(register_only));
            *out.add(t + k * 256) = rounded.clamp(-128, 127) as i8;
            k += 1;
        }
    }
}

#[device]
unsafe fn quant(row: *const f32, n: usize, scratch: *mut f32, out: *mut i8, scale: *mut f32) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        let stride = thread::blockDim_x() as usize;
        let mut mx = 0.0f32;
        let mut i = t;
        while i < n {
            mx = mx.max((*row.add(i)).abs());
            i += stride;
        }
        let factor = quant_factor(t, stride, scratch, scale, mx);
        i = t;
        while i < n {
            let v = *row.add(i) * factor;
            let rounded: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") rounded,in("f") v,options(register_only));
            *out.add(i) = rounded.clamp(-128, 127) as i8;
            i += stride;
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_quant_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    out: *mut i8,
    scale: *mut f32,
    next_weights: *const u8,
) {
    if thread::blockIdx_x() != 0 {
        let line = (thread::blockIdx_x() as usize - 1) * 256 + thread::threadIdx_x() as usize;
        unsafe {
            let ptr = next_weights.add(line * 128);
            ptx_asm!("prefetch.global.L2 [%0];",in("l") ptr);
        }
        return;
    }

    static mut S: SharedArray<f32, 512> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        if n == 2560 && thread::blockDim_x() == 256 {
            norm_registers::<10>(false, x, w, eps, out, scale, tmp);
            return;
        }
        normalize(x, w, eps, n as usize, false, row, tmp);
        quant(row, n as usize, tmp, out, scale);
    }
}

#[kernel]
pub unsafe fn gate_norm_quant_i8(
    x: *const f32,
    w: *const f32,
    eps: f32,
    n: i32,
    out: *mut i8,
    scale: *mut f32,
    next_weights: *const u8,
) {
    if thread::blockIdx_x() != 0 {
        let line = (thread::blockIdx_x() as usize - 1) * 256 + thread::threadIdx_x() as usize;
        unsafe {
            let ptr = next_weights.add(line * 128);
            ptx_asm!("prefetch.global.L2 [%0];",in("l") ptr);
        }
        return;
    }

    static mut S: SharedArray<f32, 512> = SharedArray::UNINIT;
    let row = DynamicSharedArray::<f32>::get();
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        if n == 6912 && thread::blockDim_x() == 256 {
            norm_registers::<27>(true, x, w, eps, out, scale, tmp);
            return;
        }
        normalize(x, w, eps, n as usize, true, row, tmp);
        quant(row, n as usize, tmp, out, scale);
    }
}

// Select the highest index on ties, as in the existing greedy helper.
#[kernel]
pub unsafe fn argmax_rows_partial_f32(
    logits: *const f32,
    vocab: i32,
    m: i32,
    values: *mut f32,
    indices: *mut i32,
) {
    static mut VAL: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut IDX: SharedArray<i32, 256> = SharedArray::UNINIT;
    let row = thread::blockIdx_x() as i32;
    if row >= m {
        return;
    }
    let chunk = thread::blockIdx_y() as i32;
    let t = thread::threadIdx_x() as usize;
    let len = (vocab + 15) / 16;
    unsafe {
        let v = SharedArray::as_raw_mut_ptr(&raw mut VAL);
        let idx = SharedArray::as_raw_mut_ptr(&raw mut IDX);
        let mut best = f32::NEG_INFINITY;
        let mut id = -1;
        let mut j = chunk * len + t as i32;
        while j < ((chunk + 1) * len).min(vocab) {
            let a = *logits.add(row as usize * vocab as usize + j as usize);
            if a >= best {
                best = a;
                id = j;
            }
            j += 256;
        }
        *v.add(t) = best;
        *idx.add(t) = id;
        thread::sync_threads();
        let mut step = 128;
        while step > 0 {
            if t < step {
                let a = *v.add(t + step);
                let b = *idx.add(t + step);
                if a > best || (a == best && b > id) {
                    best = a;
                    id = b;
                }
                *v.add(t) = best;
                *idx.add(t) = id;
            }
            thread::sync_threads();
            step /= 2;
        }
        if t == 0 {
            *values.add((row * 16 + chunk) as usize) = best;
            *indices.add((row * 16 + chunk) as usize) = id;
        }
    }
}

// The screened graph owns one row. Finish greedy selection and feed
// the next replay without a separate kernel, CPU transfer or graph update.
#[kernel]
pub unsafe fn greedy_feedback(
    values: *const f32,
    indices: *const i32,
    out: *mut i32,
    ctrl: *mut i32,
) {
    if thread::threadIdx_x() != 0 {
        return;
    }
    unsafe {
        let mut best = f32::NEG_INFINITY;
        let mut id = -1;
        let mut i = 0;
        #[unroll]
        while i < 16 {
            let a = *values.add(i);
            let b = *indices.add(i);
            if a > best || (a == best && b > id) {
                best = a;
                id = b;
            }
            i += 1;
        }
        *out = id;
        let step = *ctrl.add(4);
        if !(0..64).contains(&step) {
            return;
        }
        let dst = ctrl.add(11 + step as usize);
        *ctrl.add(4) = step + 1;
        if *ctrl.add(6) != 0 {
            *dst = -1;
            return;
        }
        let token = id.max(0);
        *dst = token;
        if token == *ctrl.add(5) {
            *ctrl.add(6) = 1;
            return;
        }
        *ctrl = token;
        let pos = *ctrl.add(2) + 1;
        *ctrl.add(1) = pos;
        *ctrl.add(2) = pos;
        let bucket = if pos < 64 {
            0
        } else if pos < 127 {
            1
        } else if pos < 255 {
            2
        } else {
            3
        };
        *ctrl.add(3) = *ctrl.add(7 + bucket);
    }
}

#[kernel]
pub unsafe fn argmax_rows_combine_f32(
    values: *const f32,
    indices: *const i32,
    m: i32,
    out: *mut i32,
) {
    let row = thread::blockIdx_x() as usize;
    if row >= m as usize || thread::threadIdx_x() != 0 {
        return;
    }
    let mut best = f32::NEG_INFINITY;
    let mut id = -1;
    let mut i = row * 16;
    unsafe {
        while i < row * 16 + 16 {
            let a = *values.add(i);
            let b = *indices.add(i);
            if a > best || (a == best && b > id) {
                best = a;
                id = b;
            }
            i += 1;
        }
        *out.add(row) = id;
    }
}

// Greedy only. A warp computes an interval for one logit. Quantized
// weights are interleaved so all 32 lanes read one contiguous 128-byte tile.
#[kernel]
pub unsafe fn head_bounds(
    h: *const f32,
    bytes: *const i8,
    meta: *const f32,
    estimates: *mut f32,
    upper: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * 8 + t / 32;
    let lane = t % 32;
    unsafe {
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        let mut i = 0;
        #[unroll]
        while i < 5 {
            let ptr = bytes.cast::<u16>().add(row * 800 + i * 160 + lane);
            let mut words = [0u32; 5];
            let mut j = 0;
            #[unroll]
            while j < 5 {
                words[j] = *ptr.add(j * 32) as u32;
                j += 1;
            }
            j = 0;
            #[unroll]
            while j < 16 {
                let bit = j * 5;
                let mut word = words[bit / 16] >> (bit % 16);
                if bit % 16 > 11 {
                    word |= words[bit / 16 + 1] << (16 - bit % 16);
                }
                let q = (word & 31) as i32 - 15;
                let x = *h.add(i * 512 + j * 32 + lane);
                sum += x * q as f32;
                norm += x.abs();
                j += 1;
            }
            i += 1;
        }
        let mut level = 0;
        #[unroll]
        while level < 5 {
            let off = 16u32 >> level;
            let (dot, other): (f32, f32);
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") dot,in("f") sum,in("r") off);
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") norm,in("r") off);
            sum += dot;
            norm += other;
            level += 1;
        }
        if lane == 0 {
            let scale = *meta.add(row);
            let center = sum * scale;
            // Nearest five-bit rounding costs <= 0.50002 scale per weight.
            // Each ordered dot has at most 87 roundings on a path, so
            // both f32 errors and norm/endpoint rounding cost < 0.002
            // scale per unit L1. Include an absolute underflow margin.
            let radius = norm * (0.505 * scale) + 1.0e-25;
            let valid = norm < 1.0e28 && scale.is_finite();
            *estimates.add(row) = if valid { center } else { f32::NEG_INFINITY };
            *upper.add(row) = if valid {
                center + radius
            } else {
                f32::INFINITY
            };
        }
    }
}

#[kernel]
pub unsafe fn head_threshold(estimates: *mut f32, h: *const f32, table: *const u16) {
    let t = thread::threadIdx_x() as usize;
    let lane = t % 32;
    let warp = t / 32;
    static mut VALUES: SharedArray<f32, 16> = SharedArray::UNINIT;
    unsafe {
        let v = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
        let mut peak = f32::NEG_INFINITY;
        let mut id = 0u32;
        let mut j = t;
        while j < 128256 {
            let mut i = 0;
            #[unroll]
            while i < 16 {
                let row = j + i * 512;
                if row < 128256 {
                    let val = *estimates.add(row);
                    let take = val > peak;
                    id = if take { row as u32 } else { id };
                    peak = peak.max(val);
                }
                i += 1;
            }
            j += 8192;
        }
        let mut level = 0;
        #[unroll]
        while level < 5 {
            let off = 16u32 >> level;
            let other: f32;
            let index: u32;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") peak,in("r") off);
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") index,in("r") id,in("r") off);
            if other > peak {
                id = index;
            }
            peak = peak.max(other);
            level += 1;
        }
        let winner: u32;
        ptx_asm!("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;",out("=r") winner,in("r") id);
        let value = head_dot(h, table, 2560, winner, lane as u32);
        if lane == 0 {
            *v.add(warp) = if value.is_finite() {
                value
            } else {
                f32::NEG_INFINITY
            };
        }
        thread::sync_threads();
        if t == 0 {
            let mut best = f32::NEG_INFINITY;
            let mut i = 0;
            #[unroll]
            while i < 16 {
                best = best.max(*v.add(i));
                i += 1;
            }
            *estimates = best;
        }
    }
}

#[kernel]
pub unsafe fn head_refine(
    h: *const f32,
    table: *const u16,
    estimates: *const f32,
    upper: *mut f32,
) {
    let tid = thread::threadIdx_x();
    let row = thread::blockIdx_x() * 8 + tid / 32;
    let lane = tid % 32;
    unsafe {
        let ptr = upper.add(row as usize);
        // Only the writer reads this slot. Broadcast the decision so
        // independent thread scheduling cannot race a skipped-row store.
        let take = if lane == 0 && *ptr >= *estimates {
            1u32
        } else {
            0u32
        };
        let keep: u32;
        ptx_asm!("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;",out("=r") keep,in("r") take);
        let score = if keep != 0 {
            head_dot(h, table, 2560, row, lane)
        } else {
            f32::NEG_INFINITY
        };
        if lane == 0 {
            *ptr = score;
        }
    }
}

// Experimental target QKV: each CTA normalizes the original activation
// independently. Never alias the input with the projected output.
#[kernel]
pub unsafe fn packed5_norm_qkv(
    x: *const f32,
    gain: *const f32,
    eps: f32,
    w: *const u8,
    scales: *const f32,
    out: *mut f32,
) {
    static mut S: SharedArray<f32, 1153> = SharedArray::UNINIT;
    let t = thread::threadIdx_x() as usize;
    let block = thread::blockIdx_x() as usize;
    unsafe {
        let tmp = SharedArray::as_raw_mut_ptr(&raw mut S);
        let a = tmp.add(512).cast::<i8>();
        let scale = tmp.add(1152);
        // Each of 120 blocks processes 32 rows. Issue hints before the reductions.
        let line = block * 128 + t;
        if t < 128 {
            let ptr = w.add(line * 128);
            ptx_asm!("prefetch.global.L2 [%0];",in("l") ptr);
        }
        norm_registers::<10>(false, x, gain, eps, a, scale, tmp);
        thread::sync_threads();
        let mut i = 0;
        #[unroll]
        while i < 4 {
            let row = block * 32 + t / 32 + i * 8;
            let sum = five_dot::<4, 20>(a, w.add(row * 512), (t % 32) as u32);
            if t % 32 == 0 {
                *out.add(row) = sum as f32 * *scales.add(row) * *scale;
            }
            i += 1;
        }
    }
}

// Target-only shadow layout [token tile, KV head, component, token lane].
// The original cache remains authoritative for all other execution paths.
#[inline(always)]
fn key_index(pos: usize, component: usize) -> usize {
    (pos / 32 * 640 + component) * 32 + pos % 32
}

#[kernel]
pub unsafe fn refresh_keys(src: *const f32, mirror: *mut f32, start: u32, end: u32) {
    let i = thread::index_1d().get();
    let pos = start as usize + i / 640;
    if pos < end as usize {
        let col = i % 640;
        unsafe {
            *mirror.add(key_index(pos, col)) = *src.add(pos * 640 + col);
        }
    }
}

// Cooperative launch only: block zero performs the canonical normalization
// exactly once. The rest of the grid issues weight requests during reduction.
#[kernel]
pub unsafe fn cooperative_projection(
    x: *const f32,
    gain: *const f32,
    eps: f32,
    w: *const u8,
    scales: *const f32,
    out: *mut f32,
    a: *mut i8,
    scale: *mut f32,
    rows: u32,
) {
    static mut S: SharedArray<f32, 512> = SharedArray::UNINIT;
    let t = thread::threadIdx_x() as usize;
    let block = thread::blockIdx_x() as usize;
    let blocks = thread::gridDim_x() as usize;
    unsafe {
        if block == 0 {
            norm_registers::<10>(
                false,
                x,
                gain,
                eps,
                a,
                scale,
                SharedArray::as_raw_mut_ptr(&raw mut S),
            );
        } else {
            let mut line = (block - 1) * 256 + t;
            while line < rows as usize * 4 {
                let ptr = w.add(line * 128);
                ptx_asm!("prefetch.global.L2 [%0];",in("l") ptr);
                line += (blocks - 1) * 256;
            }
        }
        cuda_device::grid::sync();
        let mut row = block * 8 + t / 32;
        while row < rows as usize {
            let sum = five_dot::<4, 20>(a, w.add(row * 512), (t % 32) as u32);
            if t % 32 == 0 {
                *out.add(row) = sum as f32 * *scales.add(row) * *scale;
            }
            row += blocks * 8;
        }
    }
}
#[kernel]
pub unsafe fn head_bounds4(
    h: *const f32,
    bytes: *const i8,
    meta: *const u32,
    estimates: *mut f32,
    upper: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * 8 + t / 32;
    let lane = t % 32;
    unsafe {
        // Two columns per lane and two FP16 endpoints per group. Accumulate
        // the weighted L1 bound without a second pass over the hidden row.
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        let mut magnitude = 0.0f32;
        let mut i = 0;
        let mut packed = 0u32;
        #[unroll]
        while i < 40 {
            if i % 4 == 0 {
                packed = *bytes.cast::<u32>().add(row * 320 + i / 4 * 32 + lane);
            }
            let q = (packed >> (8 * (i % 4))) as u8;
            let limits = *meta.add(row * 40 + i);
            let (lo, hi): (f32, f32);
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") lo,in("h") limits as u16,options(register_only));
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") hi,in("h") (limits >> 16) as u16,options(register_only));
            // A correctly rounded division per group dominates screening.
            // The rounded reciprocal costs less than 2^-23 relative error,
            // covered by the magnitude slack below.
            let s = (hi - lo) * (1.0f32 / 15.0);
            let x = *h.add(i * 64 + lane);
            let y = *h.add(i * 64 + lane + 32);
            // FMA is local to this approximate interval center. The exact
            // FP16 recheck keeps its original rounding and reduction order.
            let (a, b, partial): (f32, f32, f32);
            ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") a,in("f") (q & 15) as f32,in("f") s,in("f") lo,options(register_only));
            ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") b,in("f") (q >> 4) as f32,in("f") s,in("f") lo,options(register_only));
            ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") partial,in("f") x,in("f") a,in("f") sum,options(register_only));
            ptx_asm!("fma.rn.f32 %0, %1, %2, %3;",out("=f") sum,in("f") y,in("f") b,in("f") partial,options(register_only));
            let l1 = x.abs() + y.abs();
            // Even constant groups need rounding slack relative to
            // their absolute magnitude, independent of the interval width.
            norm += l1 * (0.501 * s + 0.00005 * lo.abs().max(hi.abs()));
            magnitude += l1;
            i += 1;
        }
        let mut level = 0;
        #[unroll]
        while level < 5 {
            let off = 16u32 >> level;
            let (dot, other): (f32, f32);
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") dot,in("f") sum,in("r") off);
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") norm,in("r") off);
            let mag: f32;
            ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") mag,in("f") magnitude,in("r") off);
            magnitude += mag;
            sum += dot;
            norm += other;
            level += 1;
        }
        if lane == 0 {
            let center = sum;
            let radius = norm + 1.0e-25;
            let valid = magnitude < 1.0e28 && norm.is_finite() && center.is_finite();
            *estimates.add(row) = if valid { center } else { f32::NEG_INFINITY };
            *upper.add(row) = if valid {
                center + radius
            } else {
                f32::INFINITY
            };
        }
    }
}

// Three-bit group fit followed by a conditional sign correction. Each
// lane owns 80 strided columns. Keep the FP16 table and refinement exact.
#[device]
unsafe fn head_group4(
    h: *const f32,
    primary: *const i8,
    meta: *const u32,
    group: usize,
    pair: usize,
    lane: usize,
    norm: &mut f32,
) -> f32 {
    let mut packed = 0u32;
    let mut acc = 0.0;
    let mut g = 0;
    unsafe {
        #[unroll]
        while g < 4 {
            let shift = (g * 12) % 16;
            let slot = g * 12 / 16;
            let b = primary.cast::<u16>().add((pair * 3 + slot) * 32 + lane);
            if shift == 0 {
                packed = *b as u32;
            }
            if shift > 4 {
                let next = *b.add(32) as u32;
                packed |= next << 16;
            }
            let word = packed >> shift;
            if shift > 4 {
                packed >>= 16;
            }
            let mut subtotal = 0.0;
            let mut j = 0;
            #[unroll]
            while j < 4 {
                let x = *h.add((group + g) * 128 + j * 32 + lane);
                let q = (((word >> (j * 3)) & 7) as i32 - 4) as f32 + 0.5;
                ptx_asm!("fma.rn.f32 %0,%1,%2,%3;",out("=f") subtotal,in("f") x,in("f") q,in("f") subtotal,options(register_only));
                let old = *norm;
                let new: f32;
                ptx_asm!("fma.rn.f32 %0,%1,%1,%2;",out("=f") new,in("f") x,in("f") old,options(register_only));
                *norm = new;
                j += 1;
            }
            let scale: f32;
            let bits = *meta.cast::<u16>().add(group + g);
            ptx_asm!("cvt.f32.f16 %0,%1;",out("=f") scale,in("h") bits,options(register_only));
            ptx_asm!("fma.rn.f32 %0,%1,%2,%3;",out("=f") acc,in("f") subtotal,in("f") scale,in("f") acc,options(register_only));
            g += 1;
        }
    }
    acc
}
#[device]
fn head_pair_sum(mut a: f32, mut b: f32) -> (f32, f32) {
    let mut i = 0;
    #[unroll]
    while i < 5 {
        let offset = 16u32 >> i;
        let x: f32;
        let y: f32;
        unsafe {
            ptx_asm!("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;",out("=f") x,in("f") a,in("r") offset);
            ptx_asm!("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;",out("=f") y,in("f") b,in("r") offset);
        }
        a += x;
        b += y;
        i += 1;
    }
    (a, b)
}
#[kernel]
pub unsafe fn head_bounds3(
    h: *const f32,
    bytes: *const i8,
    meta: *const u32,
    estimates: *mut f32,
    upper: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * 8 + t / 32;
    let lane = t % 32;
    unsafe {
        let src = bytes.add(row * 1280);
        let m = meta.add(row * 13);
        let mut norm = 0.0;
        let mut dot = 0.0;
        let mut i = 0;
        #[unroll]
        while i < 5 {
            dot += head_group4(h, src, m, i * 4, i, lane, &mut norm);
            i += 1;
        }
        let (center, n2) = head_pair_sum(dot, norm);
        if lane == 0 {
            let bound = f32::from_bits(*m.add(10));
            let radius = n2.sqrt() * bound + 1e-25;
            let valid = n2 >= 1e-24 && n2 < 1e36 && center.is_finite() && radius.is_finite();
            *estimates.add(row) = if valid { center } else { f32::NEG_INFINITY };
            *upper.add(row) = if valid {
                center + radius
            } else {
                f32::INFINITY
            };
        }
    }
}
#[kernel]
pub unsafe fn head_sign1_refine(
    h: *const f32,
    bytes: *const i8,
    meta: *const u32,
    estimates: *const f32,
    table: *const u16,
    upper: *mut f32,
) {
    let t = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * 8 + t / 32;
    let lane = t % 32;
    unsafe {
        let p = upper.add(row);
        // Only lane zero touches the slot. A uniform warp skips (0),
        // checks the residual (1), or goes straight to exact scoring (2).
        // Row zero lost its estimate to the cutoff and keeps its first bound.
        let route = if lane == 0 {
            let bound = *p;
            if bound < *estimates {
                0u32
            } else if row == 0 || !bound.is_finite() {
                2u32
            } else {
                1u32
            }
        } else {
            0u32
        };
        let choice: u32;
        ptx_asm!("shfl.sync.idx.b32 %0,%1,0,31,0xffffffff;",out("=r") choice,in("r") route);
        let mut keep = choice != 0;
        if choice == 1 {
            let m = meta.add(row * 13);
            let src = bytes.add(row * 1280 + 960).cast::<u16>();
            let mut dot = 0.0;
            let mut norm = 0.0;
            let mut i = 0;
            #[unroll]
            while i < 5 {
                let mask = *src.add(i * 32 + lane) as u32;
                let mut j = 0;
                #[unroll]
                while j < 16 {
                    let x = *h.add(i * 512 + j * 32 + lane);
                    let signed = f32::from_bits(x.to_bits() ^ (((mask >> j) & 1) << 31));
                    dot += signed;
                    ptx_asm!("fma.rn.f32 %0,%1,%1,%2;",out("=f") norm,in("f") x,in("f") norm,options(register_only));
                    j += 1;
                }
                i += 1;
            }
            let (change, n2) = head_pair_sum(dot, norm);
            let take = if lane == 0 {
                let center = *estimates.add(row) + change * f32::from_bits(*m.add(11));
                let radius = n2.sqrt() * f32::from_bits(*m.add(12)) + 1e-25;
                let valid = n2 >= 1e-24 && n2 < 1e36 && center.is_finite() && radius.is_finite();
                u32::from(!valid || center + radius >= *estimates)
            } else {
                0
            };
            let again: u32;
            ptx_asm!("shfl.sync.idx.b32 %0,%1,0,31,0xffffffff;",out("=r") again,in("r") take);
            keep = again != 0;
        }
        let score = if keep {
            head_dot(h, table, 2560, row as u32, lane as u32)
        } else {
            f32::NEG_INFINITY
        };
        if lane == 0 {
            *p = score;
        }
    }
}

// Build the row-local screen once from the already-resident FP16 table.
// Five warps cover five 512-column stripes. Each warp owns four complete
// groups, and a lane owns one 48-bit list of predictions and 16 signs.
#[device]
fn screen_reduce<const MAX: bool>(mut x: f32) -> f32 {
    let mut i = 0;
    #[unroll]
    while i < 5 {
        let other: f32;
        let off = 16u32 >> i;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;",out("=f") other,in("f") x,in("r") off);
        }
        x = if MAX { x.max(other) } else { x + other };
        i += 1;
    }
    x
}

#[device]
fn screen_half(x: f32) -> u16 {
    let y: u16;
    unsafe {
        ptx_asm!("cvt.rn.f16.f32 %0,%1;",out("=h") y,in("f") x,options(register_only));
    }
    y
}

#[device]
fn screen_float(x: u16) -> f32 {
    let y: f32;
    unsafe {
        ptx_asm!("cvt.f32.f16 %0,%1;",out("=f") y,in("h") x,options(register_only));
    }
    y
}

#[kernel]
pub unsafe fn head_pack3(table: *const u16, bytes: *mut i8, meta: *mut f32) {
    let row = thread::blockIdx_x() as usize;
    let t = thread::threadIdx_x() as usize;
    let stripe = t / 32;
    let lane = t % 32;
    static mut TERMS: SharedArray<f32, 21> = SharedArray::UNINIT;
    unsafe {
        let sums = SharedArray::as_raw_mut_ptr(&raw mut TERMS);
        let packed = bytes.add(row * 1280).cast::<u16>();
        let m = meta.add(row * 13);
        let mut digits = 0u64;
        let mut signs = 0u16;
        let mut residual = [0.0f32; 16];
        let mut exact_sq = 0.0;
        let mut pred_sq = 0.0;
        let mut diff_sq = 0.0;
        let mut l1 = 0.0;
        let mut group = 0;
        #[unroll]
        while group < 4 {
            let base = row * 2560 + stripe * 512 + group * 128;
            let mut w = [0.0f32; 4];
            let mut peak = 0.0f32;
            let mut ss = 0.0;
            let mut j = 0;
            #[unroll]
            while j < 4 {
                let x = screen_float(*table.add(base + j * 32 + lane));
                // Keep barriers uniform even on non-finite weights. Mark
                // the entire row for exact scoring via its infinite norm.
                w[j] = if x.is_finite() { x } else { 0.0 };
                if !x.is_finite() {
                    exact_sq = f32::INFINITY;
                }
                peak = peak.max(w[j].abs());
                ss += w[j] * w[j];
                j += 1;
            }
            exact_sq += ss;
            let rms = (screen_reduce::<false>(ss) * (1. / 128.)).sqrt();
            let mut scale = (screen_reduce::<true>(peak) / 3.5).min((2.5 / 3.5) * rms);
            let mut code = [0i32; 4];
            let mut it = 0;
            while it < 5 {
                scale = screen_float(screen_half(scale.min(65504.0)));
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                let mut numerator = 0.0;
                let mut denominator = 0.0;
                let mut k = 0;
                #[unroll]
                while k < 4 {
                    let q: i32;
                    let r = w[k] * inv - 0.5;
                    ptx_asm!("cvt.rni.s32.f32 %0,%1;",out("=r") q,in("f") r,options(register_only));
                    code[k] = q.clamp(-4, 3);
                    let a = code[k] as f32 + 0.5;
                    numerator += w[k] * a;
                    denominator += a * a;
                    k += 1;
                }
                if it != 4 && scale != 0.0 {
                    scale = screen_reduce::<false>(numerator) / screen_reduce::<false>(denominator);
                }
                it += 1;
            }
            if lane == 0 {
                *m.cast::<u16>().add(stripe * 4 + group) = screen_half(scale);
            }
            let mut j = 0;
            #[unroll]
            while j < 4 {
                let idx = group * 4 + j;
                let y = (code[j] as f32 + 0.5) * scale;
                let d = w[j] - y;
                digits |= ((code[j] + 4) as u64) << (3 * idx);
                signs |= u16::from(d < 0.) << idx;
                residual[idx] = d.abs();
                l1 += d.abs();
                pred_sq += y * y;
                diff_sq += d * d;
                j += 1;
            }
            group += 1;
        }
        let dst = packed.add(stripe * 96 + lane);
        *dst = digits as u16;
        *dst.add(32) = (digits >> 16) as u16;
        *dst.add(64) = (digits >> 32) as u16;
        *packed.add(480 + stripe * 32 + lane) = signs;
        let abs = screen_reduce::<false>(l1);
        let exact = screen_reduce::<false>(exact_sq);
        let pred = screen_reduce::<false>(pred_sq);
        let diff = screen_reduce::<false>(diff_sq);
        if lane == 0 {
            *sums.add(stripe) = abs;
            *sums.add(5 + stripe) = exact;
            *sums.add(10 + stripe) = pred;
            *sums.add(15 + stripe) = diff;
        }
        thread::sync_threads();
        if t == 0 {
            let mut total = 0.0;
            for i in 0..5 {
                total += *sums.add(i);
            }
            *sums.add(20) = screen_float(screen_half((total / 2560.).min(65504.0)));
        }
        thread::sync_threads();
        let correction = *sums.add(20);
        let mut corrected = 0.0;
        let mut j = 0;
        #[unroll]
        while j < 16 {
            let e = residual[j] - correction;
            corrected += e * e;
            j += 1;
        }
        let after = screen_reduce::<false>(corrected);
        if lane == 0 {
            *sums.add(stripe) = after;
        }
        thread::sync_threads();
        if t == 0 {
            let (mut exact, mut pred, mut before, mut after) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for i in 0..5 {
                exact += *sums.add(5 + i);
                pred += *sums.add(10 + i);
                before += *sums.add(15 + i);
                after += *sums.add(i);
            }
            let pad = 0.00008 * (exact.sqrt() + pred.sqrt());
            *m.add(10) = before.sqrt() + pad;
            *m.add(11) = correction;
            *m.add(12) = after.sqrt() + pad + 0.00008 * 51.0 * correction;
        }
    }
}
