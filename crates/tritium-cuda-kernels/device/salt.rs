// Native SALT V2. Each rank prefix covers 256 allocation tiles. Only the
// final tile can have a short payload or a partial scale group.
use cuda_device::{device, kernel, ptx_asm, thread};

#[inline(always)]
unsafe fn half(p: *const u16) -> f32 {
    unsafe {
        let v: f32;
        ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") v,in("h") *p,options(register_only));
        v
    }
}
#[inline(always)]
unsafe fn planes(p: *const u8, bytes: usize, terminal: u32, tile: usize) -> usize {
    let b = if tile / 4 < bytes {
        unsafe { *p.add(tile / 4) as u32 }
    } else {
        terminal
    };
    (((b >> (tile % 4 * 2)) & 3) as usize + 1) % 4
}
#[inline(always)]
unsafe fn rank(p: *const u8, bytes: usize, terminal: u32, prefixes: u32, tile: usize) -> usize {
    let chunk = tile / 256;
    if chunk > prefixes as usize {
        return u32::MAX as usize;
    }
    unsafe {
        let mut sum = 0;
        if chunk > 0 {
            let ptr = p.add(bytes + 4 * (chunk - 1));
            for j in 0..4 {
                sum |= (*ptr.add(j) as usize) << (8 * j);
            }
        }
        for i in chunk * 256..tile {
            sum += planes(p, bytes, terminal, i);
        }
        sum
    }
}
#[inline(always)]
fn size(codec: u32, n: usize) -> usize {
    match codec {
        0 => n.div_ceil(4),
        1 => n.div_ceil(5),
        _ => (n.div_ceil(4) * 5).div_ceil(8),
    }
}
#[inline(always)]
unsafe fn digit(data: *const u8, codec: u32, i: usize) -> i32 {
    unsafe {
        if codec == 0 {
            let d = (*data.add(i / 4) >> (i % 4 * 2)) & 3;
            return if d == 3 { 0 } else { d as i32 - 1 };
        }
        if codec == 1 {
            let v = *data.add(i / 5) as i32;
            let factor = match i % 5 {
                0 => 1,
                1 => 3,
                2 => 9,
                3 => 27,
                _ => 81,
            };
            return (v / factor) % 3 - 1;
        }
        let bit = i / 4 * 5;
        let p = data.add(bit / 8);
        let mut v = *p as u32;
        if bit % 8 > 3 {
            v |= (*p.add(1) as u32) << 8;
        }
        let code = v >> (bit % 8);
        let zero = (code & 3) as usize;
        let lane = i % 4;
        if lane == zero {
            return 0;
        }
        if code & (4 << (lane - usize::from(lane > zero))) != 0 {
            1
        } else {
            -1
        }
    }
}

// Dot and gather share the rank/scale traversal. Each segment is folded
// in ascending column order, then scaled and added in plane order.
#[inline(always)]
unsafe fn segment(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    row: usize,
    n: usize,
    k: usize,
    codec: u32,
    g: usize,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
    start: usize,
    end: usize,
) -> f32 {
    let mut pos = row * k + start;
    let mut sum = 0.0;
    unsafe {
        while pos < row * k + end {
            let tile = pos / 256;
            let local = pos % 256;
            if tile >= tiles as usize {
                break;
            }
            let first = rank(index, bytes as usize, terminal, prefixes, tile);
            let count = planes(index, bytes as usize, terminal, tile);
            if count == 0 || first + count > np as usize {
                break;
            }
            let len = 256.min(n * k - tile * 256);
            let run = (g - local % g).min(len - local).min(row * k + end - pos);
            for plane in 0..count {
                let base = first * size(codec, 256) + plane * size(codec, len);
                let si = first * 256usize.div_ceil(g) + plane * len.div_ceil(g) + local / g;
                if si >= ns as usize || base + size(codec, len) > nb as usize {
                    continue;
                }
                let mut partial = 0.0;
                for j in 0..run {
                    let d = digit(p.add(base), codec, local + j);
                    let v = if a.is_null() {
                        1.0
                    } else {
                        *a.add(pos - row * k + j)
                    };
                    if d == 1 {
                        partial += v;
                    } else if d == -1 {
                        partial -= v;
                    }
                }
                sum += partial * half(s.add(si));
            }
            pos += run;
        }
    }
    sum
}
#[device]
unsafe fn forward<const MODE: u32>(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    codec: u32,
    g: u32,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
    groups: u32,
) {
    let (n, k, g) = (n as usize, k as usize, g as usize);
    let t = thread::threadIdx_x() as usize;
    let id = thread::blockIdx_x() as usize * thread::blockDim_x() as usize + t;
    let i = match MODE {
        0 => id,
        1 => {
            if id >= n {
                return;
            }
            thread::blockIdx_y() as usize * n + id
        }
        _ => id / 32,
    };
    if i >= m as usize * n {
        return;
    }
    unsafe {
        let a = a.add(i / n * k);
        if MODE < 2 {
            *out.add(i) = segment(
                a,
                p,
                s,
                index,
                i % n,
                n,
                k,
                codec,
                g,
                tiles,
                np,
                nb,
                ns,
                bytes,
                prefixes,
                terminal,
                0,
                k,
            );
            return;
        }
        // One contribution per group and plane in the canonical reduction order.
        let lane = t % 32;
        let slots = if MODE == 2 {
            cuda_device::DynamicSharedArray::<f32>::get().add(128 + t / 32 * groups as usize * 3)
        } else {
            core::ptr::null_mut()
        };
        let mut fast = 0.0f32;
        let mut group = lane;
        while group < groups as usize {
            let start = group * g;
            let pos = i % n * k + start;
            let tile = pos / 256;
            let local = pos % 256;
            let first = rank(index, bytes as usize, terminal, prefixes, tile);
            let count = planes(index, bytes as usize, terminal, tile);
            let len = 256.min(n * k - tile * 256);
            for j in 0..3 {
                let mut value = 0.0;
                if j < count && first + count <= np as usize {
                    let base = first * size(codec, 256) + j * size(codec, len);
                    let si = first * 256usize.div_ceil(g) + j * len.div_ceil(g) + local / g;
                    if si < ns as usize && base + size(codec, len) <= nb as usize {
                        let mut part = 0.0;
                        for b in 0..g.min(k - start).min(len - local) {
                            let d = digit(p.add(base), codec, local + b);
                            let x = *a.add(start + b);
                            if d == 1 {
                                part += x;
                            } else if d == -1 {
                                part -= x;
                            }
                        }
                        value = part * half(s.add(si));
                    }
                }
                if MODE == 2 {
                    *slots.add(group * 3 + j) = value;
                } else {
                    fast += value;
                }
            }
            group += 32;
        }
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        if MODE == 2 {
            if lane == 0 {
                let mut sum = 0.0;
                for j in 0..groups as usize * 3 {
                    sum += *slots.add(j);
                }
                *out.add(i) = sum;
            }
        } else {
            let mut delta = 16u32;
            while delta != 0 {
                let x: f32;
                ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") x,in("f") fast,in("r") delta);
                fast += x;
                delta /= 2;
            }
            if lane == 0 {
                *out.add(i) = fast;
            }
        }
    }
}
#[device]
fn warp_sum(mut v: f32) -> f32 {
    let mut delta = 16u32;
    while delta != 0 {
        let x: f32;
        unsafe {
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") x,in("f") v,in("r") delta);
        }
        v += x;
        delta /= 2;
    }
    v
}
#[kernel]
pub unsafe fn salt_v2_forward_exact(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    codec: u32,
    g: u32,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
) {
    unsafe {
        forward::<0>(
            a, p, s, index, out, m, n, k, codec, g, tiles, np, nb, ns, bytes, prefixes, terminal, 0,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_forward_tiled(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    codec: u32,
    g: u32,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
) {
    unsafe {
        forward::<1>(
            a, p, s, index, out, m, n, k, codec, g, tiles, np, nb, ns, bytes, prefixes, terminal, 0,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_forward_warp(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    codec: u32,
    g: u32,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
    groups: u32,
) {
    unsafe {
        forward::<2>(
            a, p, s, index, out, m, n, k, codec, g, tiles, np, nb, ns, bytes, prefixes, terminal,
            groups,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_forward_warp_fast(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    codec: u32,
    g: u32,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
    groups: u32,
) {
    unsafe {
        forward::<3>(
            a, p, s, index, out, m, n, k, codec, g, tiles, np, nb, ns, bytes, prefixes, terminal,
            groups,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_gather_rows(
    p: *const u8,
    s: *const u16,
    index: *const u8,
    rows: *const u32,
    out: *mut f32,
    selected: u32,
    n: u32,
    k: u32,
    codec: u32,
    g: u32,
    tiles: u32,
    np: u32,
    nb: u64,
    ns: u64,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
) {
    let i = thread::index_1d().get();
    let k = k as usize;
    if i >= selected as usize * k {
        return;
    }
    unsafe {
        let row = *rows.add(i / k) as usize;
        if row < n as usize {
            *out.add(i) = segment(
                core::ptr::null(),
                p,
                s,
                index,
                row,
                n as usize,
                k,
                codec,
                g as usize,
                tiles,
                np,
                nb,
                ns,
                bytes,
                prefixes,
                terminal,
                i % k,
                i % k + 1,
            );
        }
    }
}

// Descriptor stride is 64 bytes. Keep the four device addresses as u64
// until access so the entry ABI matches SaltStreamTensor exactly.
#[inline(always)]
unsafe fn descriptor(p: *const u64, count: u32, row: usize) -> *const u64 {
    let mut d = p;
    unsafe {
        for _ in 1..count {
            if row < *d.add(15).cast::<u32>() as usize {
                break;
            }
            d = d.add(8);
        }
    }
    d
}
#[inline(always)]
unsafe fn field(d: *const u64, i: usize) -> usize {
    unsafe { *d.cast::<u32>().add(8 + i) as usize }
}

#[device]
fn warp_id() -> usize {
    (thread::blockIdx_x() as usize * thread::blockDim_x() as usize + thread::threadIdx_x() as usize)
        / 32
}

#[kernel]
pub unsafe fn salt_v2_quant_act_g128(a: *const f32, out: *mut i8, scales: *mut f32, groups: u32) {
    let g = warp_id();
    if g >= groups as usize {
        return;
    }
    let l = thread::threadIdx_x() as usize % 32;
    let at = g * 128 + l * 4;
    unsafe {
        let mut peak = 0.0f32;
        for j in 0..4 {
            peak = peak.max((*a.add(at + j)).abs());
        }
        let mut off = 16u32;
        while off > 0 {
            let v: f32;
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") v,in("f") peak,in("r") off);
            peak = peak.max(v);
            off /= 2;
        }
        let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
        for j in 0..4 {
            let v = *a.add(at + j) * inv;
            let q: i32;
            ptx_asm!("cvt.rni.s32.f32 %0, %1;",out("=r") q,in("f") v,options(register_only));
            *out.add(at + j) = q as i8;
        }
        if l == 0 {
            *scales.add(g) = peak / 127.0;
        }
    }
}

// Assign packed 20-trit words to lanes in plane-tile order. Word six
// straddles the two scales after eight trits. The last word has 16 trits.
#[device]
unsafe fn stream<const INT: bool>(
    a: *const u8,
    sa: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    row: usize,
    k: usize,
    tiles: usize,
    np: usize,
    bytes: usize,
    prefixes: u32,
    terminal: u32,
    table: u32,
) {
    let lane = thread::threadIdx_x() as usize % 32;
    let start = row * (k / 256);
    unsafe {
        let first = rank(index, bytes, terminal, prefixes, start);
        let mut plane = first;
        let mut word_id = lane;
        let mut sum = 0.0f32;
        if start + k / 256 > tiles || first > np {
            if lane == 0 {
                *out = f32::NAN;
            }
            return;
        }
        for tile in 0..k / 256 {
            let count = planes(index, bytes, terminal, start + tile);
            if count == 0 || plane + count > np || plane + count - first > table as usize {
                if lane == 0 {
                    *out = f32::NAN;
                }
                return;
            }
            while word_id < count * 13 {
                let at = plane + word_id / 13;
                let word = word_id % 13;
                let data = p.add(at * 52 + word * 4);
                let base = tile * 256 + word * 20;
                let mut lo = 0.0f32;
                let mut hi = 0.0f32;
                let mut j = 0;
                #[unroll]
                while j < 20 {
                    let x = if word == 12 && j >= 16 {
                        0.0
                    } else if INT {
                        *a.cast::<i8>().add(base + j) as f32
                    } else {
                        *a.cast::<f32>().add(base + j)
                    };
                    let d = digit(data, 1, j) as f32;
                    if j < 8 {
                        lo = d.mul_add(x, lo);
                    } else {
                        hi = d.mul_add(x, hi);
                    }
                    j += 1;
                }
                let left = usize::from(word > 6);
                let right = usize::from(word > 5);
                let mut ls = half(s.add(at * 2 + left));
                let mut rs = half(s.add(at * 2 + right));
                if INT {
                    ls *= *sa.add(tile * 2 + left);
                    rs *= *sa.add(tile * 2 + right);
                }
                sum = ls.mul_add(lo, sum);
                sum = rs.mul_add(hi, sum);
                word_id += 32;
            }
            word_id -= count * 13;
            plane += count;
        }
        let result = warp_sum(sum);
        if lane == 0 {
            *out = result;
        }
    }
}
#[device]
unsafe fn from_desc<const INT: bool>(
    a: *const u8,
    sa: *const f32,
    d: *const u64,
    out: *mut f32,
    row: usize,
    k: u32,
    table: u32,
) {
    unsafe {
        stream::<INT>(
            a,
            sa,
            *d as *const u8,
            *d.add(1) as *const u16,
            *d.add(2) as *const u8,
            out,
            row,
            k as usize,
            field(d, 1),
            field(d, 2),
            field(d, 3),
            field(d, 4) as u32,
            field(d, 5) as u32,
            table,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_f32(
    a: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    tiles: u32,
    np: u32,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
    table: u32,
) {
    let i = warp_id();
    let n = n as usize;
    if i < m as usize * n {
        unsafe {
            stream::<false>(
                a.add(i / n * k as usize).cast(),
                core::ptr::null(),
                p,
                s,
                index,
                out.add(i),
                i % n,
                k as usize,
                tiles as usize,
                np as usize,
                bytes as usize,
                prefixes,
                terminal,
                table,
            );
        }
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_i8(
    a: *const i8,
    sa: *const f32,
    p: *const u8,
    s: *const u16,
    index: *const u8,
    out: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    tiles: u32,
    np: u32,
    bytes: u32,
    prefixes: u32,
    terminal: u32,
    table: u32,
) {
    let i = warp_id();
    let n = n as usize;
    if i < m as usize * n {
        unsafe {
            stream::<true>(
                a.add(i / n * k as usize).cast(),
                sa.add(i / n * (k as usize / 128)),
                p,
                s,
                index,
                out.add(i),
                i % n,
                k as usize,
                tiles as usize,
                np as usize,
                bytes as usize,
                prefixes,
                terminal,
                table,
            );
        }
    }
}
#[device]
unsafe fn multi<const INT: bool>(
    a: *const u8,
    sa: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    table: u32,
    first: usize,
    end: usize,
) {
    let i = warp_id();
    if i >= total as usize {
        return;
    }
    unsafe {
        let d = descriptor(ds, count, i);
        let row = i - field(d, 6);
        for r in first..end {
            let out = (*d.add(3) as *mut f32).add(r * field(d, 0) + row);
            from_desc::<INT>(
                a.add(r * k as usize * if INT { 1 } else { 4 }),
                sa,
                d,
                out,
                row,
                k,
                table,
            );
        }
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_f32_multi(
    a: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    table: u32,
) {
    unsafe {
        multi::<false>(
            a.cast(),
            core::ptr::null(),
            ds,
            count,
            total,
            k,
            table,
            0,
            1,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_i8_multi(
    a: *const i8,
    sa: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    table: u32,
) {
    unsafe {
        multi::<true>(a.cast(), sa, ds, count, total, k, table, 0, 1);
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_rows_f32(
    a: *const f32,
    ds: *const u64,
    count: u32,
    total: u32,
    k: u32,
    table: u32,
    m: u32,
) {
    let first = thread::blockIdx_y() as usize * 8;
    unsafe {
        multi::<false>(
            a.cast(),
            core::ptr::null(),
            ds,
            count,
            total,
            k,
            table,
            first,
            (first + 8).min(m as usize),
        );
    }
}
#[device]
unsafe fn expert(
    a: *const f32,
    d: *const u64,
    out: *mut f32,
    slot: usize,
    expert: u32,
    local: usize,
    rows: u32,
    experts: u32,
    group: u32,
    stride: u32,
    k: u32,
    table: u32,
) {
    unsafe {
        let dst = out.add(slot * rows as usize + local);
        if expert >= experts {
            if thread::threadIdx_x() % 32 == 0 {
                *dst = f32::NAN;
            }
            return;
        }
        let x = a.add(slot / group as usize * stride as usize);
        from_desc::<false>(
            x.cast(),
            core::ptr::null(),
            d,
            dst,
            expert as usize * rows as usize + local,
            k,
            table,
        );
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_f32_experts(
    a: *const f32,
    d: *const u64,
    ids: *const u32,
    out: *mut f32,
    slots: u32,
    rows: u32,
    experts: u32,
    group: u32,
    stride: u32,
    k: u32,
    table: u32,
) {
    let i = warp_id();
    let slot = i / rows as usize;
    if slot < slots as usize {
        unsafe {
            expert(
                a,
                d,
                out,
                slot,
                *ids.add(slot),
                i % rows as usize,
                rows,
                experts,
                group,
                stride,
                k,
                table,
            );
        }
    }
}
#[kernel]
pub unsafe fn salt_v2_stream_rows_experts(
    a: *const f32,
    d: *const u64,
    items: *const u32,
    count: *const u32,
    ids: *const u32,
    out: *mut f32,
    rows: u32,
    experts: u32,
    group: u32,
    stride: u32,
    k: u32,
    table: u32,
) {
    let i = warp_id();
    let item = thread::blockIdx_y();
    unsafe {
        if item >= *count || i >= rows as usize {
            return;
        }
        let p = items.add(item as usize * 3);
        for j in 0..(*p.add(2)).min(8) {
            let slot = *ids.add((*p.add(1) + j) as usize);
            expert(
                a,
                d,
                out,
                slot as usize,
                *p,
                i,
                rows,
                experts,
                group,
                stride,
                k,
                table,
            );
        }
    }
}
