// Qwen4 MoE. Host bounds: 1..=512 experts, top_k <= min(32, experts).
use cuda_device::{kernel, ptx_asm, thread};

#[kernel]
pub unsafe fn q4_expert_swiglu(input: *const f32, out: *mut f32, slots: u32, width: u32) {
    let i = thread::index_1d().get();
    let width = width as usize;
    if i < slots as usize * width {
        let j = i + i / width * width;
        unsafe {
            let g = *input.add(j);
            *out.add(i) = g / (1.0 + (-g).exp()) * *input.add(j + width);
        }
    }
}

#[kernel]
pub unsafe fn q4_moe_combine(
    experts: *const f32,
    weights: *const f32,
    gate: *const f32,
    shared: *const f32,
    out: *mut f32,
    m: u32,
    top: u32,
    width: u32,
) {
    let c = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let row = thread::blockIdx_y();
    if c >= width || row >= m {
        return;
    }
    let start = row as usize * top as usize;
    let i = row as usize * width as usize + c as usize;
    unsafe {
        let mut sum = 0.0f32;
        let mut j = start;
        while j < start + top as usize {
            sum += *weights.add(j) * *experts.add(j * width as usize + c as usize);
            j += 1;
        }
        let factor = 1.0 / (1.0 + (-*gate.add(row as usize)).exp());
        *out.add(i) = sum + factor * *shared.add(i);
    }
}

// One warp per token. Preserve the lower expert index on ties (including
// signed zero). Keep rank order when normalizing selected probabilities.
#[kernel]
pub unsafe fn q4_router_topk(
    logits: *const f32,
    ids: *mut u32,
    weights: *mut f32,
    m: u32,
    experts: u32,
    top: u32,
) {
    let lane = thread::threadIdx_x() % 32;
    let row = thread::blockIdx_x() * 4 + thread::threadIdx_x() / 32;
    if row >= m {
        return;
    }
    unsafe {
        let input = logits.add(row as usize * experts as usize);
        let slots = (experts + 31) / 32;
        let mut mx = f32::NEG_INFINITY;
        let mut nan = 0u32;
        let mut j = 0;
        while j < slots {
            let e = 32 * j + lane;
            if e < experts {
                let a = *input.add(e as usize);
                nan |= a.is_nan() as u32;
                mx = mx.max(a);
            }
            j += 1;
        }
        let mut off = 16u32;
        while off > 0 {
            let other: f32;
            let flag: u32;
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") mx,in("r") off);
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") flag,in("r") nan,in("r") off);
            mx = mx.max(other);
            nan |= flag;
            off /= 2;
        }
        let mut denom = 0.0f32;
        j = 0;
        while j < slots {
            if 32 * j + lane < experts {
                denom += (*input.add((32 * j + lane) as usize) - mx).exp();
            }
            j += 1;
        }
        off = 16;
        while off > 0 {
            let other: f32;
            ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") denom,in("r") off);
            denom += other;
            off /= 2;
        }
        let mut selected = 0;
        let mut taken = 0u32;
        let mut rank = 0;
        while rank < top {
            let mut best = 0u32;
            let mut id = u32::MAX;
            j = 0;
            while j < slots {
                let e = 32 * j + lane;
                let v = *input.add(e.min(experts - 1) as usize);
                let bits = if v == 0.0 { 0 } else { v.to_bits() };
                let key = if bits >> 31 == 1 {
                    !bits
                } else {
                    bits | 0x80000000
                };
                if e < experts && (taken & (1 << j)) == 0 && (key > best || (key == best && e < id))
                {
                    best = key;
                    id = e;
                }
                j += 1;
            }
            off = 16;
            while off > 0 {
                let key: u32;
                let e: u32;
                ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") key,in("r") best,in("r") off);
                ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",out("=r") e,in("r") id,in("r") off);
                if key > best || (key == best && e < id) {
                    best = key;
                    id = e;
                }
                off /= 2;
            }
            if id % 32 == lane {
                taken |= 1 << (id / 32);
            }
            if lane == rank {
                selected = id;
            }
            rank += 1;
        }
        let prob = (*input.add(selected as usize) - mx).exp() / denom;
        let mut total = 0.0f32;
        rank = 0;
        while rank < top {
            let other: f32;
            ptx_asm!("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") prob,in("r") rank);
            total += other;
            rank += 1;
        }
        if lane < top {
            let i = row as usize * top as usize + lane as usize;
            *ids.add(i) = selected;
            *weights.add(i) = if nan != 0 { f32::NAN } else { prob / total };
        }
    }
}
