#[kernel]
pub unsafe fn q35_add_rmsnorm(
    residual: *mut f32,
    branch: *const f32,
    weight: *const f32,
    out: *mut f32,
    n: i32,
    eps: f32,
    add: i32,
    one_plus: i32,
) {
    let n = n as usize;
    let add = add as usize;
    let one_plus = one_plus as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    unsafe {
        let mut i = t;
        let mut sq = 0.0;
        while i < n {
            let j = b * n + i;
            let mut x = *residual.add(j);
            if add != 0 {
                x += *branch.add(j);
                *residual.add(j) = x;
            }
            sq = x.mul_add(x, sq);
            i += step;
        }
        let factor = inv(reduce::<false>(sq, tmp) / n as f32 + eps);
        i = t;
        while i < n {
            let j = b * n + i;
            let w = *weight.add(i);
            *out.add(j) = *residual.add(j) * factor * if one_plus != 0 { 1.0 + w } else { w };
            i += step;
        }
    }
}
#[kernel]
pub unsafe fn q35_sigmoid_mul(x: *mut f32, gate: *const f32, n: i32) {
    let n = n as usize;
    let i = thread::index_1d().get();
    if i < n {
        unsafe {
            *x.add(i) *= 1.0 / (1.0 + (-*gate.add(i)).exp());
        }
    }
}
#[kernel]
pub unsafe fn q35_swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: i32) {
    let n = n as usize;
    let i = thread::index_1d().get();
    if i < n {
        unsafe {
            *out.add(i) = silu(*gate.add(i)) * *up.add(i);
        }
    }
}
#[kernel]
pub unsafe fn q35_attn_prep(
    fused: *const f32,
    key_in: *const f32,
    value_in: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    inv_freq: *const f32,
    query_out: *mut f32,
    gate_out: *mut f32,
    key_cache: *mut f32,
    value_cache: *mut f32,
    ctrl: *const i32,
    n_head: i32,
    n_kv: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: f32,
) {
    let n_head = n_head as usize;
    let n_kv = n_kv as usize;
    let head_dim = head_dim as usize;
    let rotary_dim = rotary_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = 0usize;
    unsafe {
        let pos = *ctrl.add(4 * r) as usize;
        let d = head_dim;
        let q = b < n_head;
        let head = if q { b } else { b - n_head };
        let qi = (r * n_head + head) * d;
        let ki = (r * n_kv + head) * d;
        let dst = (pos * n_kv + head) * d;
        let mut x = 0.0f32;
        if t < d {
            if q {
                x = *fused.add(qi * 2 + t);
                *gate_out.add(qi + t) = *fused.add(qi * 2 + d + t);
            } else {
                x = *key_in.add(ki + t);
                *value_cache.add(dst + t) = *value_in.add(ki + t);
            }
        }
        let f = inv(reduce::<false>(x * x, tmp) / d as f32 + eps);
        let vals = DynamicSharedArray::<f32>::get();
        if t < d {
            *vals.add(t) = x * f * (1.0 + *(if q { q_norm } else { k_norm }).add(t));
        }
        thread::sync_threads();
        if t < d {
            let mut v = *vals.add(t);
            if t < rotary_dim {
                let half = rotary_dim / 2;
                let j = t % half;
                let theta = pos as f32 * *inv_freq.add(j);
                let a = *vals.add(j);
                let y = *vals.add(j + half);
                v = if t < half {
                    a.mul_add(theta.cos(), -y * theta.sin())
                } else {
                    y.mul_add(theta.cos(), a * theta.sin())
                };
            }
            if q {
                *query_out.add(qi + t) = v;
            } else {
                *key_cache.add(dst + t) = v;
            }
        }
    }
}
#[kernel]
pub unsafe fn q35_attention(
    query: *const f32,
    key_cache: *const f32,
    value_cache: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    n_head: i32,
    n_kv: i32,
    head_dim: i32,
    scale: f32,
) {
    let n_head = n_head as usize;
    let n_kv = n_kv as usize;
    let head_dim = head_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = 0usize;
    unsafe {
        let len = *ctrl.add(r * 4) as usize + 1;
        let d = head_dim;
        let base = (r * n_head + b) * d;
        let kv = b / (n_head / n_kv);
        let scores = DynamicSharedArray::<f32>::get();
        let mut j = t / 32;
        while j < len {
            let mut dot = 0.0;
            let mut i = t % 32;
            while i < d {
                dot = (*query.add(base + i)).mul_add(*key_cache.add((j * n_kv + kv) * d + i), dot);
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
        while j < len {
            peak = peak.max(*scores.add(j));
            j += step;
        }
        let mx = reduce::<true>(peak, tmp);
        let mut sum = 0.0;
        j = t;
        while j < len {
            let v = (*scores.add(j) - mx).exp();
            *scores.add(j) = v;
            sum += v;
            j += step;
        }
        let f = 1.0 / reduce::<false>(sum, tmp);
        thread::sync_threads();
        let mut i = t;
        while i < d {
            let mut v = 0.0;
            for j in 0..len {
                v = (*scores.add(j)).mul_add(*value_cache.add((j * n_kv + kv) * d + i), v);
            }
            *out.add(base + i) = v * f;
            i += step;
        }
    }
}
#[kernel]
pub unsafe fn q35_deltanet_conv(
    raw: *const f32,
    conv_state: *mut f32,
    conv_weight: *const f32,
    out: *mut f32,
    width: i32,
    taps: i32,
) {
    let width = width as usize;
    let taps = taps as usize;
    let tokens = 1usize;
    let commit = 1;
    let c = thread::index_1d().get();
    if c >= width {
        return;
    }
    unsafe {
        let stored = conv_state.add(c * taps);
        let mut local = [0.0f32; 8];
        let state = if commit == 0 {
            for i in 0..taps {
                local[i] = *stored.add(i);
            }
            local.as_mut_ptr()
        } else {
            stored
        };
        for t in 0..tokens {
            let mut v = 0.0;
            for i in 0..taps {
                let x = if i + 1 < taps {
                    *state.add(i + 1)
                } else {
                    *raw.add(t * width + c)
                };
                *state.add(i) = x;
                v = x.mul_add(*conv_weight.add(c * taps + i), v);
            }
            *out.add(t * width + c) = silu(v);
        }
    }
}
#[kernel]
pub unsafe fn q35_deltanet_prep(
    convolved: *const f32,
    b_logits: *const f32,
    a_logits: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    kk: *mut f32,
    qq: *mut f32,
    beta: *mut f32,
    decay: *mut f32,
    key_heads: i32,
    value_heads: i32,
    key_head_dim: i32,
    query_scale: f32,
    l2_epsilon: f32,
) {
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let key_head_dim = key_head_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = 0usize;
    let conv_width = 0usize;
    unsafe {
        if b == key_heads {
            let mut j = t;
            while j < value_heads {
                let i = r * value_heads + j;
                *beta.add(i) = 1.0 / (1.0 + (-*b_logits.add(i)).exp());
                let x = *a_logits.add(i) + *dt_bias.add(j);
                let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                *decay.add(i) = (-(*a_log.add(j)).exp() * sp).exp();
                j += step;
            }
            return;
        }
        let width = key_heads * key_head_dim;
        let j = b * key_head_dim + t;
        let (a, k) = if t < key_head_dim {
            (
                *convolved.add(r * conv_width + j),
                *convolved.add(r * conv_width + width + j),
            )
        } else {
            (0.0, 0.0)
        };
        let qi = inv(reduce::<false>(a * a, tmp) + l2_epsilon) * query_scale;
        let ki = inv(reduce::<false>(k * k, tmp) + l2_epsilon);
        if t < key_head_dim {
            *qq.add(r * width + j) = a * qi;
            *kk.add(r * width + j) = k * ki;
        }
    }
}
#[kernel]
pub unsafe fn q35_gated_rmsnorm(
    core: *const f32,
    z: *const f32,
    weight: *const f32,
    out: *mut f32,
    value_head_dim: i32,
    eps: f32,
) {
    let value_head_dim = value_head_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = 0usize;
    unsafe {
        let d = value_head_dim;
        let j = (r * thread::gridDim_x() as usize + b) * d + t;
        let x = if t < d { *core.add(j) } else { 0.0 };
        let f = inv(reduce::<false>(x * x, tmp) / d as f32 + eps);
        if t < d {
            *out.add(j) = x * f * *weight.add(t) * silu(*z.add(j));
        }
    }
}
#[kernel]
pub unsafe fn q35_attn_prep_rows(
    fused: *const f32,
    key_in: *const f32,
    value_in: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    inv_freq: *const f32,
    query_out: *mut f32,
    gate_out: *mut f32,
    key_cache: *mut f32,
    value_cache: *mut f32,
    ctrl: *const i32,
    n_head: i32,
    n_kv: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: f32,
) {
    let n_head = n_head as usize;
    let n_kv = n_kv as usize;
    let head_dim = head_dim as usize;
    let rotary_dim = rotary_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = thread::blockIdx_y() as usize;
    unsafe {
        let pos = *ctrl.add(4 * r) as usize;
        let d = head_dim;
        let q = b < n_head;
        let head = if q { b } else { b - n_head };
        let qi = (r * n_head + head) * d;
        let ki = (r * n_kv + head) * d;
        let dst = (pos * n_kv + head) * d;
        let mut x = 0.0f32;
        if t < d {
            if q {
                x = *fused.add(qi * 2 + t);
                *gate_out.add(qi + t) = *fused.add(qi * 2 + d + t);
            } else {
                x = *key_in.add(ki + t);
                *value_cache.add(dst + t) = *value_in.add(ki + t);
            }
        }
        let f = inv(reduce::<false>(x * x, tmp) / d as f32 + eps);
        let vals = DynamicSharedArray::<f32>::get();
        if t < d {
            *vals.add(t) = x * f * (1.0 + *(if q { q_norm } else { k_norm }).add(t));
        }
        thread::sync_threads();
        if t < d {
            let mut v = *vals.add(t);
            if t < rotary_dim {
                let half = rotary_dim / 2;
                let j = t % half;
                let theta = pos as f32 * *inv_freq.add(j);
                let a = *vals.add(j);
                let y = *vals.add(j + half);
                v = if t < half {
                    a.mul_add(theta.cos(), -y * theta.sin())
                } else {
                    y.mul_add(theta.cos(), a * theta.sin())
                };
            }
            if q {
                *query_out.add(qi + t) = v;
            } else {
                *key_cache.add(dst + t) = v;
            }
        }
    }
}
#[kernel]
pub unsafe fn q35_attention_rows(
    query: *const f32,
    key_cache: *const f32,
    value_cache: *const f32,
    out: *mut f32,
    ctrl: *const i32,
    n_head: i32,
    n_kv: i32,
    head_dim: i32,
    scale: f32,
) {
    let n_head = n_head as usize;
    let n_kv = n_kv as usize;
    let head_dim = head_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = thread::blockIdx_y() as usize;
    unsafe {
        let len = *ctrl.add(r * 4) as usize + 1;
        let d = head_dim;
        let base = (r * n_head + b) * d;
        let kv = b / (n_head / n_kv);
        let scores = DynamicSharedArray::<f32>::get();
        let mut j = t / 32;
        while j < len {
            let mut dot = 0.0;
            let mut i = t % 32;
            while i < d {
                dot = (*query.add(base + i)).mul_add(*key_cache.add((j * n_kv + kv) * d + i), dot);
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
        while j < len {
            peak = peak.max(*scores.add(j));
            j += step;
        }
        let mx = reduce::<true>(peak, tmp);
        let mut sum = 0.0;
        j = t;
        while j < len {
            let v = (*scores.add(j) - mx).exp();
            *scores.add(j) = v;
            sum += v;
            j += step;
        }
        let f = 1.0 / reduce::<false>(sum, tmp);
        thread::sync_threads();
        let mut i = t;
        while i < d {
            let mut v = 0.0;
            for j in 0..len {
                v = (*scores.add(j)).mul_add(*value_cache.add((j * n_kv + kv) * d + i), v);
            }
            *out.add(base + i) = v * f;
            i += step;
        }
    }
}
#[kernel]
pub unsafe fn q35_deltanet_conv_rows(
    raw: *const f32,
    conv_state: *mut f32,
    conv_weight: *const f32,
    out: *mut f32,
    width: i32,
    taps: i32,
    tokens: i32,
    commit: i32,
) {
    let width = width as usize;
    let taps = taps as usize;
    let tokens = tokens as usize;
    let commit = commit as usize;
    let c = thread::index_1d().get();
    if c >= width {
        return;
    }
    unsafe {
        let stored = conv_state.add(c * taps);
        let mut local = [0.0f32; 8];
        let state = if commit == 0 {
            for i in 0..taps {
                local[i] = *stored.add(i);
            }
            local.as_mut_ptr()
        } else {
            stored
        };
        for t in 0..tokens {
            let mut v = 0.0;
            for i in 0..taps {
                let x = if i + 1 < taps {
                    *state.add(i + 1)
                } else {
                    *raw.add(t * width + c)
                };
                *state.add(i) = x;
                v = x.mul_add(*conv_weight.add(c * taps + i), v);
            }
            *out.add(t * width + c) = silu(v);
        }
    }
}
#[kernel]
pub unsafe fn q35_deltanet_prep_rows(
    convolved: *const f32,
    b_logits: *const f32,
    a_logits: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    kk: *mut f32,
    qq: *mut f32,
    beta: *mut f32,
    decay: *mut f32,
    key_heads: i32,
    value_heads: i32,
    key_head_dim: i32,
    query_scale: f32,
    l2_epsilon: f32,
    conv_width: i32,
) {
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let key_head_dim = key_head_dim as usize;
    let conv_width = conv_width as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = thread::blockIdx_y() as usize;
    unsafe {
        if b == key_heads {
            let mut j = t;
            while j < value_heads {
                let i = r * value_heads + j;
                *beta.add(i) = 1.0 / (1.0 + (-*b_logits.add(i)).exp());
                let x = *a_logits.add(i) + *dt_bias.add(j);
                let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                *decay.add(i) = (-(*a_log.add(j)).exp() * sp).exp();
                j += step;
            }
            return;
        }
        let width = key_heads * key_head_dim;
        let j = b * key_head_dim + t;
        let (a, k) = if t < key_head_dim {
            (
                *convolved.add(r * conv_width + j),
                *convolved.add(r * conv_width + width + j),
            )
        } else {
            (0.0, 0.0)
        };
        let qi = inv(reduce::<false>(a * a, tmp) + l2_epsilon) * query_scale;
        let ki = inv(reduce::<false>(k * k, tmp) + l2_epsilon);
        if t < key_head_dim {
            *qq.add(r * width + j) = a * qi;
            *kk.add(r * width + j) = k * ki;
        }
    }
}
#[kernel]
pub unsafe fn q35_gated_rmsnorm_rows(
    core: *const f32,
    z: *const f32,
    weight: *const f32,
    out: *mut f32,
    value_head_dim: i32,
    eps: f32,
) {
    let value_head_dim = value_head_dim as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let t = thread::threadIdx_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let r = thread::blockIdx_y() as usize;
    unsafe {
        let d = value_head_dim;
        let j = (r * thread::gridDim_x() as usize + b) * d + t;
        let x = if t < d { *core.add(j) } else { 0.0 };
        let f = inv(reduce::<false>(x * x, tmp) / d as f32 + eps);
        if t < d {
            *out.add(j) = x * f * *weight.add(t) * silu(*z.add(j));
        }
    }
}
#[kernel]
pub unsafe fn q35_argmax_partial(
    logits: *const f32,
    n: i32,
    partial_value: *mut f32,
    partial_index: *mut i32,
) {
    let n = n as usize;
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    static mut S: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut I: SharedArray<i32, 1024> = SharedArray::UNINIT;
    unsafe {
        let v = SharedArray::as_raw_mut_ptr(&raw mut S);
        let ids = SharedArray::as_raw_mut_ptr(&raw mut I);
        let r = thread::blockIdx_y() as usize;
        let grid = thread::gridDim_x() as usize;
        let mut best = f32::NEG_INFINITY;
        let mut id = -1i32;
        let mut i = b * step + t;
        while i < n {
            let x = *logits.add(r * n + i);
            if !x.is_nan() && x >= best {
                best = x;
                id = i as i32;
            }
            i += step * grid;
        }
        *v.add(t) = best;
        *ids.add(t) = id;
        thread::sync_threads();
        let mut off = step / 2;
        while off > 0 {
            if t < off {
                let a = *v.add(t + off);
                let u = *ids.add(t + off);
                if u >= 0 && (a > *v.add(t) || (a == *v.add(t) && u > *ids.add(t))) {
                    *v.add(t) = a;
                    *ids.add(t) = u;
                }
            }
            thread::sync_threads();
            off /= 2;
        }
        if t == 0 {
            *partial_value.add(r * grid + b) = *v;
            *partial_index.add(r * grid + b) = *ids;
        }
    }
}
#[kernel]
pub unsafe fn q35_argmax_final(
    partial_value: *const f32,
    partial_index: *const i32,
    partials: i32,
    token: *mut u32,
) {
    let partials = partials as usize;
    if thread::threadIdx_x() != 0 {
        return;
    }
    unsafe {
        let b = thread::blockIdx_x() as usize;
        let mut best = f32::NEG_INFINITY;
        let mut id = -1;
        for j in 0..partials {
            let i = b * partials + j;
            let x = *partial_value.add(i);
            let u = *partial_index.add(i);
            if u >= 0 && (x > best || (x == best && u > id)) {
                best = x;
                id = u;
            }
        }
        *token.add(b) = id.max(0) as u32;
    }
}
#[kernel]
pub unsafe fn q35_signed_fwht_rows(
    input_src: *const f32,
    out: *mut f32,
    signs: *const f32,
    width: i32,
    block: i32,
    scale: f32,
    inverse: i32,
) {
    let width = width as usize;
    let block = block as usize;
    let inverse = inverse as usize;
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    unsafe {
        let p = DynamicSharedArray::<f32>::get();
        let base = thread::blockIdx_y() as usize * width + b * block;
        let mut i = t;
        while i < block {
            let x = *input_src.add(base + i);
            *p.add(i) = if inverse == 0 && *signs.add(b * block + i) < 0.0 {
                -x
            } else {
                x
            };
            i += step;
        }
        thread::sync_threads();
        let mut half = 1;
        while half < block {
            let mut j = t;
            while j < block / 2 {
                let l = j / half * 2 * half + j % half;
                let a = *p.add(l);
                let y = *p.add(l + half);
                *p.add(l) = a + y;
                *p.add(l + half) = a - y;
                j += step;
            }
            thread::sync_threads();
            half *= 2;
        }
        i = t;
        while i < block {
            let x = *p.add(i) * scale;
            *out.add(base + i) = if inverse != 0 && *signs.add(b * block + i) < 0.0 {
                -x
            } else {
                x
            };
            i += step;
        }
    }
}
#[kernel]
pub unsafe fn q35_dense_gemv_rows(
    weight: *const f32,
    input: *const f32,
    output: *mut f32,
    rows: i32,
    k: i32,
) {
    let rows = rows as usize;
    let k = k as usize;
    let t = thread::threadIdx_x() as usize;
    let step = thread::blockDim_x() as usize;
    let b = thread::blockIdx_x() as usize;
    static mut S: SharedArray<f32, 32> = SharedArray::UNINIT;
    let tmp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    unsafe {
        let r = thread::blockIdx_y() as usize;
        let mut sum = 0.0;
        let mut j = t;
        while j < k {
            sum = (*weight.add(b * k + j)).mul_add(*input.add(r * k + j), sum);
            j += step;
        }
        sum = warp::<false>(sum);
        if t % 32 == 0 {
            *tmp.add(t / 32) = sum;
        }
        thread::sync_threads();
        if t < 32 {
            let total = warp::<false>(if t < step / 32 { *tmp.add(t) } else { 0.0 });
            if t == 0 {
                *output.add(r * rows + b) = total;
            }
        }
    }
}
