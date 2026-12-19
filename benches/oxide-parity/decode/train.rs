// CUDA training ABI. The existing host validates lengths and owns the buffers.
// Scalar launches use 1D indexing. Tiled SALT uses 2D blocks. The Linux long arguments in train_grad.cu have width 64.
use cuda_device::{SharedArray, device, kernel, ptx_asm, thread};

#[kernel]
pub unsafe fn sgd_step(x: *const f32, g: *const f32, y: *mut f32, lr: f32, n: i64) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *y.add(i) = *x.add(i) - lr * *g.add(i);
        }
    }
}

#[kernel]
pub unsafe fn adamw_step(
    x: *mut f32,
    g: *const f32,
    m: *mut f32,
    v: *mut f32,
    n: i32,
    lr: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    c1: f32,
    c2: f32,
    eps: f32,
    shrink: f32,
) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let grad = *g.add(i);
            let mean = b1 * *m.add(i) + a1 * grad;
            let second = b2 * *v.add(i) + a2 * grad * grad;
            *m.add(i) = mean;
            *v.add(i) = second;
            *x.add(i) = *x.add(i) * shrink - lr * (mean / c1 / ((second / c2).sqrt() + eps));
        }
    }
}

#[kernel]
pub unsafe fn cautious_adamw_prepare(
    g: *const f32,
    m: *mut f32,
    v: *mut f32,
    u: *mut f32,
    aligned: *mut u32,
    n: i32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    c1: f32,
    c2: f32,
    eps: f32,
) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let grad = *g.add(i);
            let mean = b1 * *m.add(i) + a1 * grad;
            let second = b2 * *v.add(i) + a2 * grad * grad;
            *m.add(i) = mean;
            *v.add(i) = second;
            let update = mean / c1 / ((second / c2).sqrt() + eps);
            if update * grad > 0.0 {
                *u.add(i) = update;
                ptx_asm!("atom.global.add.u32 _, [%0], 1;",in("l") aligned,clobber("memory"));
            } else {
                *u.add(i) = 0.0;
            }
        }
    }
}

#[kernel]
pub unsafe fn cautious_adamw_apply(
    x: *mut f32,
    u: *const f32,
    aligned: *const u32,
    n: i32,
    lr: f32,
    shrink: f32,
) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let factor = n as f32 / (*aligned as f32 + 1.0);
            *x.add(i) = *x.add(i) * shrink - lr * *u.add(i) * factor;
        }
    }
}

#[kernel]
pub unsafe fn ternary_matmul_forward(
    a: *const f32,
    w: *const f32,
    s: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    let i = thread::index_1d().get();
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if i >= m * n {
        return;
    }
    unsafe {
        let mut j = 0;
        let mut sum = 0.0;
        while j < k {
            sum += *a.add(i / n * k + j) * *w.add(i % n * k + j);
            j += 1;
        }
        *y.add(i) = sum * *s.add(i % n);
    }
}

#[kernel]
pub unsafe fn ternary_matmul_grad_a(
    g: *const f32,
    w: *const f32,
    s: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    let i = thread::index_1d().get();
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if i >= m * k {
        return;
    }
    unsafe {
        let mut j = 0;
        let mut sum = 0.0;
        while j < n {
            sum += *g.add(i / k * n + j) * *s.add(j) * *w.add(j * k + i % k);
            j += 1;
        }
        *y.add(i) = sum;
    }
}

#[kernel]
pub unsafe fn ternary_matmul_grad_w(
    g: *const f32,
    a: *const f32,
    s: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    let i = thread::index_1d().get();
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if i >= n * k {
        return;
    }
    unsafe {
        let mut j = 0;
        let mut sum = 0.0;
        while j < m {
            sum += *g.add(j * n + i / k) * *s.add(i / k) * *a.add(j * k + i % k);
            j += 1;
        }
        *y.add(i) = sum;
    }
}

#[kernel]
pub unsafe fn ternary_matmul_grad_s(
    g: *const f32,
    a: *const f32,
    w: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    let i = thread::index_1d().get();
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if i >= n {
        return;
    }
    unsafe {
        let mut j = 0;
        let mut sum = 0.0;
        while j < m {
            let mut dot = 0.0;
            let mut c = 0;
            while c < k {
                dot += *a.add(j * k + c) * *w.add(i * k + c);
                c += 1;
            }
            sum += *g.add(j * n + i) * dot;
            j += 1;
        }
        *y.add(i) = sum;
    }
}

#[kernel]
pub unsafe fn muon_step(
    p: *mut f32,
    g: *const f32,
    m: *mut f32,
    x: *mut f32,
    xt: *mut f32,
    bx: *mut f32,
    gram: *mut f32,
    gram2: *mut f32,
    b: *mut f32,
    rows: i32,
    cols: i32,
    steps: i32,
    decay: f32,
    scale: f32,
    shrink: f32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let rows = rows as usize;
    let cols = cols as usize;
    let n = rows * cols;
    let r = rows.min(cols);
    let c = rows.max(cols);
    unsafe {
        let mut sq = 0.0f32;
        for i in 0..n {
            let a = decay * *m.add(i) + *g.add(i);
            *m.add(i) = a;
            sq += a * a;
        }
        let norm = sq.sqrt() + 1e-7;
        for i in 0..n {
            let source = if rows > cols { i % c * cols + i / c } else { i };
            *x.add(i) = *m.add(source) / norm;
        }
        for _ in 0..steps {
            for pass in 0..2 {
                let (src, dst, width) = if pass == 0 {
                    (x, gram, c)
                } else {
                    (gram, gram2, r)
                };
                for i in 0..r * r {
                    let mut sum = 0.0;
                    for j in 0..width {
                        sum += *src.add(i / r * width + j) * *src.add(i % r * width + j);
                    }
                    *dst.add(i) = sum;
                }
            }
            for i in 0..r * r {
                *b.add(i) = -4.775 * *gram.add(i) + 2.0315 * *gram2.add(i);
            }
            for i in 0..n {
                *xt.add(i % c * r + i / c) = *x.add(i);
            }
            for i in 0..n {
                let mut sum = 0.0;
                for j in 0..r {
                    sum += *b.add(i / c * r + j) * *xt.add(i % c * r + j);
                }
                *bx.add(i) = sum;
            }
            for i in 0..n {
                *x.add(i) = 3.4445 * *x.add(i) + *bx.add(i);
            }
        }
        for i in 0..n {
            let j = if rows > cols {
                i % cols * c + i / cols
            } else {
                i
            };
            *p.add(i) = *p.add(i) * shrink - scale * *x.add(j);
        }
    }
}

#[kernel]
pub unsafe fn silu_forward(x: *const f32, y: *mut f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let v = *x.add(i);
            *y.add(i) = v * (1.0 / (1.0 + (-v).exp()));
        }
    }
}

#[kernel]
pub unsafe fn silu_backward(x: *const f32, gy: *const f32, gx: *mut f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let v = *x.add(i);
            let s = 1.0 / (1.0 + (-v).exp());
            *gx.add(i) = *gy.add(i) * (s + v * s * (1.0 - s));
        }
    }
}

#[kernel]
pub unsafe fn ew_mul_forward(x: *const f32, b: *const f32, y: *mut f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *y.add(i) = *x.add(i) * *b.add(i);
        }
    }
}

#[kernel]
pub unsafe fn ew_mul_backward(g: *const f32, b: *const f32, y: *mut f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *y.add(i) = *g.add(i) * *b.add(i);
        }
    }
}

#[kernel]
pub unsafe fn ew_add_forward(x: *const f32, b: *const f32, y: *mut f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *y.add(i) = *x.add(i) + *b.add(i);
        }
    }
}

#[kernel]
pub unsafe fn accumulate(dst: *mut f32, src: *const f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *dst.add(i) += *src.add(i);
        }
    }
}

#[kernel]
pub unsafe fn scale_const(x: *const f32, y: *mut f32, factor: f32, n: i32) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *y.add(i) = *x.add(i) * factor;
        }
    }
}

#[kernel]
pub unsafe fn relu2_forward(x: *const f32, y: *mut f32, n: i64) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let v = *x.add(i);
            *y.add(i) = if v > 0.0 { v * v } else { 0.0 };
        }
    }
}

#[kernel]
pub unsafe fn relu2_backward(x: *const f32, gy: *const f32, gx: *mut f32, n: i64) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let v = *x.add(i);
            *gx.add(i) = if v > 0.0 { *gy.add(i) * (2.0 * v) } else { 0.0 };
        }
    }
}

#[kernel]
pub unsafe fn mse_forward(p: *const f32, target: *const f32, loss: *mut f32, n: i64) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        let mut sum = 0.0;
        for i in 0..n as usize {
            let d = *p.add(i) - *target.add(i);
            sum += d * d;
        }
        *loss = sum / n as f32;
    }
}

#[kernel]
pub unsafe fn mse_backward(p: *const f32, target: *const f32, g: *const f32, dx: *mut f32, n: i64) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            *dx.add(i) = *g * 2.0 * (*p.add(i) - *target.add(i)) / n as f32;
        }
    }
}

#[kernel]
pub unsafe fn bias_forward(x: *const f32, b: *const f32, y: *mut f32, rows: i32, cols: i32) {
    let i = thread::index_1d().get();
    if i < rows as usize * cols as usize {
        unsafe {
            *y.add(i) = *x.add(i) + *b.add(i % cols as usize);
        }
    }
}

#[kernel]
pub unsafe fn bias_backward(gy: *const f32, gb: *mut f32, rows: i32, cols: i32) {
    let i = thread::index_1d().get();
    if i < cols as usize {
        unsafe {
            let mut sum = 0.0;
            for r in 0..rows as usize {
                sum += *gy.add(r * cols as usize + i);
            }
            *gb.add(i) = sum;
        }
    }
}

#[kernel]
pub unsafe fn transpose_forward(x: *const f32, y: *mut f32, rows: i32, cols: i32) {
    let i = thread::index_1d().get();
    if i < rows as usize * cols as usize {
        unsafe {
            *y.add(i % cols as usize * rows as usize + i / cols as usize) = *x.add(i);
        }
    }
}

#[kernel]
pub unsafe fn slice_cols_forward(
    x: *const f32,
    y: *mut f32,
    rows: i32,
    cols: i32,
    start: i32,
    len: i32,
) {
    let i = thread::index_1d().get();
    if i < rows as usize * len as usize {
        unsafe {
            *y.add(i) =
                *x.add(i / len as usize * cols as usize + start as usize + i % len as usize);
        }
    }
}

#[kernel]
pub unsafe fn copy_into_cols(
    x: *const f32,
    y: *mut f32,
    rows: i32,
    cols: i32,
    start: i32,
    len: i32,
) {
    let i = thread::index_1d().get();
    if i < rows as usize * len as usize {
        unsafe {
            *y.add(i / len as usize * cols as usize + start as usize + i % len as usize) =
                *x.add(i);
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_train_forward(
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    rows: i32,
    cols: i32,
    eps: f32,
) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let n = cols as usize;
    unsafe {
        let mut sum = 0.0;
        for i in 0..n {
            let a = *x.add(r * n + i);
            sum += a * a;
        }
        let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
        for i in 0..n {
            *y.add(r * n + i) = *x.add(r * n + i) * inv * *w.add(i);
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_train_inv(x: *const f32, inv: *mut f32, rows: i32, cols: i32, eps: f32) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let n = cols as usize;
    unsafe {
        let mut sum = 0.0;
        for i in 0..n {
            let a = *x.add(r * n + i);
            sum += a * a;
        }
        *inv.add(r) = 1.0 / (sum / cols as f32 + eps).sqrt();
    }
}

#[kernel]
pub unsafe fn rmsnorm_train_grad_x(
    x: *const f32,
    w: *const f32,
    g: *const f32,
    inv: *const f32,
    dx: *mut f32,
    rows: i32,
    cols: i32,
) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let n = cols as usize;
    unsafe {
        let a = *inv.add(r);
        let mut dot = 0.0;
        for i in 0..n {
            dot += *g.add(r * n + i) * *w.add(i) * *x.add(r * n + i);
        }
        let factor = a * a * a * dot / cols as f32;
        for i in 0..n {
            *dx.add(r * n + i) = a * *g.add(r * n + i) * *w.add(i) - factor * *x.add(r * n + i);
        }
    }
}

#[kernel]
pub unsafe fn rmsnorm_train_grad_w(
    x: *const f32,
    g: *const f32,
    inv: *const f32,
    dw: *mut f32,
    rows: i32,
    cols: i32,
) {
    let i = thread::index_1d().get();
    if i >= cols as usize {
        return;
    }
    unsafe {
        let mut sum = 0.0;
        for r in 0..rows as usize {
            let j = r * cols as usize + i;
            sum += *g.add(j) * *x.add(j) * *inv.add(r);
        }
        *dw.add(i) = sum;
    }
}

#[kernel]
pub unsafe fn softmax_forward(x: *const f32, y: *mut f32, rows: i32, cols: i32) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let n = cols as usize;
    unsafe {
        let mut mx = f32::NEG_INFINITY;
        for i in 0..n {
            mx = mx.max(*x.add(r * n + i));
        }
        let mut sum = 0.0;
        for i in 0..n {
            let e = (*x.add(r * n + i) - mx).exp();
            *y.add(r * n + i) = e;
            sum += e;
        }
        for i in 0..n {
            *y.add(r * n + i) /= sum;
        }
    }
}

#[kernel]
pub unsafe fn softmax_backward(x: *const f32, g: *const f32, dx: *mut f32, rows: i32, cols: i32) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let n = cols as usize;
    unsafe {
        let mut dot = 0.0;
        for i in 0..n {
            dot += *x.add(r * n + i) * *g.add(r * n + i);
        }
        for i in 0..n {
            *dx.add(r * n + i) = *x.add(r * n + i) * (*g.add(r * n + i) - dot);
        }
    }
}

#[kernel]
pub unsafe fn causal_mask_forward(x: *const f32, y: *mut f32, rows: i32, cols: i32) {
    let i = thread::index_1d().get();
    let n = cols as usize;
    if i < rows as usize * n {
        unsafe {
            *y.add(i) = if i % n <= i / n { *x.add(i) } else { -1e30 };
        }
    }
}

#[kernel]
pub unsafe fn causal_mask_backward(x: *const f32, y: *mut f32, rows: i32, cols: i32) {
    let i = thread::index_1d().get();
    let n = cols as usize;
    if i < rows as usize * n {
        unsafe {
            *y.add(i) = if i % n <= i / n { *x.add(i) } else { 0.0 };
        }
    }
}

#[kernel]
pub unsafe fn embed_gather_forward(
    w: *const f32,
    ids: *const i32,
    y: *mut f32,
    seq: i32,
    dim: i32,
) {
    let i = thread::index_1d().get();
    let d = dim as usize;
    if i < seq as usize * d {
        unsafe {
            *y.add(i) = *w.add(*ids.add(i / d) as usize * d + i % d);
        }
    }
}

#[kernel]
pub unsafe fn embed_gather_backward(
    g: *const f32,
    ids: *const i32,
    dw: *mut f32,
    seq: i32,
    dim: i32,
    vocab: i32,
) {
    let i = thread::index_1d().get();
    let d = dim as usize;
    if i < vocab as usize * d {
        unsafe {
            let mut sum = 0.0;
            for t in 0..seq as usize {
                if *ids.add(t) as usize == i / d {
                    sum += *g.add(t * d + i % d);
                }
            }
            *dw.add(i) = sum;
        }
    }
}

#[kernel]
pub unsafe fn embed_gather_backward_segmented(
    g: *const f32,
    meta: *const i32,
    dw: *mut f32,
    rows: i32,
    dim: i32,
) {
    let i = thread::index_1d().get();
    let d = dim as usize;
    if i < rows as usize * d {
        unsafe {
            let offsets = meta.add(rows as usize);
            let pos = offsets.add(rows as usize + 1);
            let mut sum = 0.0;
            let mut j = *offsets.add(i / d) as usize;
            while j < *offsets.add(i / d + 1) as usize {
                sum += *g.add(*pos.add(j) as usize * d + i % d);
                j += 1;
            }
            *dw.add(*meta.add(i / d) as usize * d + i % d) = sum;
        }
    }
}

// Keep the forward loss reduction in the reference row/column order.
// Dense targets use their column number. Sparse targets can repeat indices.
#[inline(always)]
unsafe fn distribution(x: *const f32, n: usize) -> (f32, f32) {
    unsafe {
        let mut mx = f32::NEG_INFINITY;
        for i in 0..n {
            mx = mx.max(*x.add(i));
        }
        let mut sum = 0.0;
        for i in 0..n {
            sum += (*x.add(i) - mx).exp();
        }
        (mx, sum)
    }
}

#[inline(always)]
unsafe fn cross_entropy(
    x: *const f32,
    idx: *const u32,
    t: *const f32,
    out: *mut f32,
    rows: usize,
    n: usize,
    k: usize,
) {
    unsafe {
        let mut total = 0.0;
        for r in 0..rows {
            let row = x.add(r * n);
            let (mx, sum) = distribution(row, n);
            for j in 0..k {
                let c = if idx.is_null() {
                    j
                } else {
                    *idx.add(r * k + j) as usize
                };
                let p = (*row.add(c) - mx).exp() / sum;
                total -= *t.add(r * k + j) * p.max(f32::MIN_POSITIVE).ln();
            }
        }
        *out = total / rows as f32;
    }
}

#[kernel]
pub unsafe fn softmax_xent_forward(x: *const f32, t: *const f32, out: *mut f32, rows: i32, n: i32) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        cross_entropy(
            x,
            core::ptr::null(),
            t,
            out,
            rows as usize,
            n as usize,
            n as usize,
        );
    }
}
#[kernel]
pub unsafe fn topk_kd_forward(
    x: *const f32,
    idx: *const u32,
    t: *const f32,
    out: *mut f32,
    rows: i32,
    n: i32,
    k: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        cross_entropy(x, idx, t, out, rows as usize, n as usize, k as usize);
    }
}

#[kernel]
pub unsafe fn softmax_xent_backward(
    x: *const f32,
    t: *const f32,
    g: *mut f32,
    rows: i32,
    n: i32,
    scale: f32,
) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let n = n as usize;
    unsafe {
        let (mx, sum) = distribution(x.add(r * n), n);
        let mut mass = 0.0;
        for j in 0..n {
            mass += *t.add(r * n + j);
        }
        for j in 0..n {
            let i = r * n + j;
            let p = (*x.add(i) - mx).exp() / sum;
            *g.add(i) = scale * (p * mass - *t.add(i));
        }
    }
}

#[kernel]
pub unsafe fn topk_kd_backward(
    x: *const f32,
    idx: *const u32,
    t: *const f32,
    g: *mut f32,
    rows: i32,
    n: i32,
    k: i32,
    scale: f32,
) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    let (n, k) = (n as usize, k as usize);
    unsafe {
        let (mx, sum) = distribution(x.add(r * n), n);
        let mut mass = 0.0;
        for j in 0..k {
            mass += *t.add(r * k + j);
        }
        for j in 0..n {
            let i = r * n + j;
            let p = (*x.add(i) - mx).exp() / sum;
            *g.add(i) = scale * p * mass;
        }
        for j in 0..k {
            *g.add(r * n + *idx.add(r * k + j) as usize) -= scale * *t.add(r * k + j);
        }
    }
}

#[kernel]
pub unsafe fn ste_surrogate_forward(w: *const f32, s: *const f32, y: *mut f32, rows: i32, n: i32) {
    let i = thread::index_1d().get();
    if i < rows as usize * n as usize {
        unsafe {
            let a = *s.add(i / n as usize);
            *y.add(i) = if a == 0.0 {
                0.0
            } else {
                (*w.add(i) / a).max(-1.0).min(1.0)
            };
        }
    }
}
#[kernel]
pub unsafe fn ste_surrogate_backward(
    w: *const f32,
    s: *const f32,
    g: *const f32,
    dw: *mut f32,
    rows: i32,
    n: i32,
) {
    let i = thread::index_1d().get();
    if i < rows as usize * n as usize {
        unsafe {
            let a = *s.add(i / n as usize);
            *dw.add(i) = if a != 0.0 && (*w.add(i) / a).abs() < 1.0 {
                *g.add(i) / a
            } else {
                0.0
            };
        }
    }
}
#[kernel]
pub unsafe fn lsq_forward(w: *const f32, s: *const f32, y: *mut f32, rows: i32, n: i32) {
    let i = thread::index_1d().get();
    if i < rows as usize * n as usize {
        unsafe {
            let a = *s.add(i / n as usize);
            *y.add(i) = if a > 0.0 {
                (*w.add(i) / a).round().max(-1.0).min(1.0) * a
            } else {
                0.0
            };
        }
    }
}
#[kernel]
pub unsafe fn lsq_backward_weight(
    w: *const f32,
    s: *const f32,
    g: *const f32,
    dw: *mut f32,
    rows: i32,
    n: i32,
) {
    let i = thread::index_1d().get();
    if i < rows as usize * n as usize {
        unsafe {
            let a = *s.add(i / n as usize);
            *dw.add(i) = if a > 0.0 && (*w.add(i) / a).abs() < 1.0 {
                *g.add(i)
            } else {
                0.0
            };
        }
    }
}
#[kernel]
pub unsafe fn lsq_backward_alpha(
    w: *const f32,
    s: *const f32,
    g: *const f32,
    ds: *mut f32,
    rows: i32,
    n: i32,
) {
    let r = thread::index_1d().get();
    if r >= rows as usize {
        return;
    }
    unsafe {
        let a = *s.add(r);
        let mut sum = 0.0;
        if a > 0.0 {
            for j in 0..n as usize {
                let i = r * n as usize + j;
                let x = *w.add(i) / a;
                let local = if x.abs() < 1.0 {
                    x.round() - x
                } else {
                    1.0f32.copysign(x)
                };
                sum += *g.add(i) * local;
            }
            sum *= 1.0 / (n as f32).sqrt();
        }
        *ds.add(r) = sum;
    }
}

// A bounded launch reuses one scratch row. The parallel launch gives each
// row private scratch and may blend the untouched master back in.
#[inline(always)]
unsafe fn salt_row(
    master: *const f32,
    residual: *mut f32,
    q: *mut f32,
    n: usize,
    planes: i32,
    alpha: f32,
) {
    unsafe {
        for j in 0..n {
            *residual.add(j) = *master.add(j);
            *q.add(j) = 0.0;
        }
        for _ in 0..planes {
            let mut sum = 0.0;
            for j in 0..n {
                sum += (*residual.add(j)).abs();
            }
            let scale = sum / n as f32;
            if scale == 0.0 {
                continue;
            }
            for j in 0..n {
                let trit = (*residual.add(j) / scale).round().max(-1.0).min(1.0);
                let delta = scale * trit;
                *q.add(j) += delta;
                *residual.add(j) -= delta;
            }
        }
        if alpha != 0.0 {
            for j in 0..n {
                *q.add(j) += alpha * (*master.add(j) - *q.add(j));
            }
        }
    }
}

#[kernel]
pub unsafe fn salt_quantize_forward(
    master: *const f32,
    residual: *mut f32,
    q: *mut f32,
    rows: i32,
    cols: i32,
    planes: i32,
    alpha: f32,
) {
    let r = thread::index_1d().get();
    if r < rows as usize {
        let start = r * cols as usize;
        unsafe {
            salt_row(
                master.add(start),
                residual.add(start),
                q.add(start),
                cols as usize,
                planes,
                alpha,
            );
        }
    }
}

#[kernel]
pub unsafe fn salt_quantize_forward_bounded(
    master: *const f32,
    residual: *mut f32,
    q: *mut f32,
    rows: i32,
    cols: i32,
    planes: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    for r in 0..rows as usize {
        let start = r * cols as usize;
        unsafe {
            salt_row(
                master.add(start),
                residual,
                q.add(start),
                cols as usize,
                planes,
                0.0,
            );
        }
    }
}

#[kernel]
pub unsafe fn linear_grad_projected_weight(
    gy: *const f32,
    a: *const f32,
    gp: *mut f32,
    m: i32,
    n: i32,
    k: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= n * k {
        return;
    }
    let mut acc = 0.0;
    unsafe {
        for r in 0..m as usize {
            acc += *gy.add(r * n + i / k) * *a.add(r * k + i % k);
        }
        *gp.add(i) = acc;
    }
}

#[kernel]
pub unsafe fn rope_apply(
    x: *const f32,
    y: *mut f32,
    positions: *const u32,
    heads: i32,
    dim: i32,
    theta: f32,
    tokens: i32,
    sign: f32,
) {
    let i = thread::index_1d().get();
    let half = dim as usize / 2;
    if i >= tokens as usize * heads as usize * half {
        return;
    }
    let token = i / (heads as usize * half);
    let j = i % half;
    let base = (i / half) * dim as usize + j;
    unsafe {
        let inv = (theta as f64).powf(-2.0 * j as f64 / dim as f64);
        let angle = *positions.add(token) as f64 * inv;
        let c = angle.cos() as f32;
        let s = sign * angle.sin() as f32;
        let a = *x.add(base);
        let b = *x.add(base + half);
        *y.add(base) = a * c - b * s;
        *y.add(base + half) = b * c + a * s;
    }
}

// Match the per-element xorshift stream in the training reference.
#[inline(always)]
fn random_word(seed: u64, index: usize) -> u64 {
    let mut state = (seed ^ (index as u64).wrapping_mul(0x9E3779B97F4A7C15)) | 1;
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
}

#[inline(always)]
fn fsq_uniform(seed: u64, index: usize) -> f32 {
    (random_word(seed, index) % 1_000_000) as f32 / 1_000_000.0
}

#[inline(always)]
fn fsq_bound(v: f32, bound: i32) -> f32 {
    if bound == 0 {
        v.max(-1.0).min(1.0)
    } else {
        v.tanh()
    }
}

#[kernel]
pub unsafe fn fsq_forward(
    x: *const f32,
    levels: *const u32,
    out: *mut f32,
    channels: i32,
    len: i32,
    bound: i32,
    estimator: i32,
    seed: u64,
) {
    let i = thread::index_1d().get();
    if i >= channels as usize * len as usize {
        return;
    }
    unsafe {
        let max = (*levels.add(i / len as usize) - 1) as f32;
        let pos = (fsq_bound(*x.add(i), bound) + 1.0) * 0.5 * max;
        let code = if estimator == 2 {
            let pos = pos.max(0.0).min(max);
            let base = pos.floor();
            base + if fsq_uniform(seed, i) < pos - base {
                1.0
            } else {
                0.0
            }
        } else {
            (pos + 0.5).floor()
        };
        *out.add(i) = code.max(0.0).min(max) / max * 2.0 - 1.0;
    }
}

#[kernel]
pub unsafe fn fsq_backward(
    x: *const f32,
    levels: *const u32,
    g: *const f32,
    dx: *mut f32,
    channels: i32,
    len: i32,
    bound: i32,
    estimator: i32,
    alpha: f32,
) {
    let i = thread::index_1d().get();
    if i >= channels as usize * len as usize {
        return;
    }
    unsafe {
        let v = *x.add(i);
        let bounded = fsq_bound(v, bound);
        let mut grad = if bound != 0 {
            1.0 - bounded * bounded
        } else if v.abs() < 1.0 {
            1.0
        } else {
            0.0
        };
        if estimator == 1 {
            let max = (*levels.add(i / len as usize) - 1) as f32;
            let pos = (bounded + 1.0) * 0.5 * max;
            grad *= 1.0 - alpha * (core::f32::consts::TAU * pos).cos();
        }
        *dx.add(i) = *g.add(i) * grad;
    }
}

// ADR 0027 compact SALT. Within a 256-trit block four groups of
// 32 columns share the same bytes. The scale lives outside the block.
#[inline(always)]
fn salt_offset(col: usize) -> usize {
    col / 128 * 32 + col % 32
}

#[inline(always)]
unsafe fn salt_accumulate(acc: f32, codes: *const u8, col: usize, v: f32) -> f32 {
    let code = (unsafe { *codes.add(salt_offset(col)) } >> ((col / 32 % 4) * 2)) & 3;
    if code == 2 {
        acc + v
    } else if code == 0 {
        acc - v
    } else {
        acc
    }
}

#[kernel]
pub unsafe fn salt_pack_training(
    master: *const f32,
    residual: *mut f32,
    codes: *mut u8,
    scales: *mut f32,
    rows: i32,
    cols: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    let row = thread::index_1d().get();
    if row >= rows as usize {
        return;
    }
    let (cols, group) = (cols as usize, group as usize);
    unsafe {
        let scratch = residual.add(row * cols);
        for c in 0..cols {
            *scratch.add(c) = *master.add(row * cols + c);
        }
        for p in 0..planes as usize {
            let pr = p * rows as usize + row;
            let dst = codes.add(pr * bytes as usize);
            // Zero trits in unused columns, including a partial final group.
            for b in 0..bytes as usize {
                *dst.add(b) = 0x55;
            }
            for g in 0..groups as usize {
                let start = g * group;
                let end = (start + group).min(cols);
                let mut sum = 0.0;
                for c in start..end {
                    sum += (*scratch.add(c)).abs();
                }
                let scale = sum / (end - start) as f32;
                *scales.add(pr * groups as usize + g) = scale;
                if scale == 0.0 {
                    continue;
                }
                for c in start..end {
                    let trit = (*scratch.add(c) / scale).round().max(-1.0).min(1.0);
                    *scratch.add(c) -= scale * trit;
                    let shift = (c / 32 % 4) * 2;
                    let byte = dst.add(salt_offset(c));
                    *byte = (*byte & !(3u8 << shift)) | (((trit as i32 + 1) as u8) << shift);
                }
            }
        }
    }
}

// Reconstruct before multiplying in the exact tier. The fast tier below
// instead folds scaling into the group or gradient accumulation.
#[inline(always)]
unsafe fn salt_weight(
    codes: *const u8,
    scales: *const f32,
    row: usize,
    col: usize,
    rows: usize,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) -> f32 {
    let mut w = 0.0;
    unsafe {
        for p in 0..planes as usize {
            let pr = p * rows + row;
            let scale = *scales.add(pr * groups as usize + col / group as usize);
            w = salt_accumulate(w, codes.add(pr * bytes as usize), col, scale);
        }
    }
    w
}

#[kernel]
pub unsafe fn salt_training_embed_gather(
    codes: *const u8,
    scales: *const f32,
    tokens: *const i32,
    out: *mut f32,
    seq: i32,
    vocab: i32,
    dim: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    let i = thread::index_1d().get();
    if i >= seq as usize * dim as usize {
        return;
    }
    unsafe {
        let row = *tokens.add(i / dim as usize);
        *out.add(i) = if row < 0 || row >= vocab {
            0.0
        } else {
            salt_weight(
                codes,
                scales,
                row as usize,
                i % dim as usize,
                vocab as usize,
                planes,
                bytes,
                group,
                groups,
            )
        };
    }
}

#[kernel]
pub unsafe fn salt_training_forward_exact(
    a: *const f32,
    codes: *const u8,
    scales: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= m as usize * n {
        return;
    }
    unsafe {
        let mut acc = 0.0;
        for col in 0..k {
            let w = salt_weight(codes, scales, i % n, col, n, planes, bytes, group, groups);
            acc += *a.add(i / n * k + col) * w;
        }
        *y.add(i) = acc;
    }
}

#[kernel]
pub unsafe fn salt_training_grad_a_exact(
    gy: *const f32,
    codes: *const u8,
    scales: *const f32,
    ga: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= m as usize * k {
        return;
    }
    unsafe {
        let mut acc = 0.0;
        for row in 0..n {
            let w = salt_weight(codes, scales, row, i % k, n, planes, bytes, group, groups);
            acc += *gy.add(i / k * n + row) * w;
        }
        *ga.add(i) = acc;
    }
}

#[kernel]
pub unsafe fn salt_training_forward(
    a: *const f32,
    codes: *const u8,
    scales: *const f32,
    y: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    let i = thread::index_1d().get();
    let (n, k, group) = (n as usize, k as usize, group as usize);
    if i >= m as usize * n {
        return;
    }
    unsafe {
        let mut out = 0.0;
        for p in 0..planes as usize {
            let pr = p * n + i % n;
            for g in 0..groups as usize {
                let mut acc = 0.0;
                for c in g * group..((g + 1) * group).min(k) {
                    acc = salt_accumulate(
                        acc,
                        codes.add(pr * bytes as usize),
                        c,
                        *a.add(i / n * k + c),
                    );
                }
                out += acc * *scales.add(pr * groups as usize + g);
            }
        }
        *y.add(i) = out;
    }
}

#[kernel]
pub unsafe fn salt_training_grad_a(
    gy: *const f32,
    codes: *const u8,
    scales: *const f32,
    ga: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= m as usize * k {
        return;
    }
    unsafe {
        let mut acc = 0.0;
        for row in 0..n {
            let grad = *gy.add(i / k * n + row);
            for p in 0..planes as usize {
                let pr = p * n + row;
                let scale = *scales.add(pr * groups as usize + (i % k) / group as usize);
                acc = salt_accumulate(acc, codes.add(pr * bytes as usize), i % k, grad * scale);
            }
        }
        *ga.add(i) = acc;
    }
}

// A 32 x 16 CTA owns a tile of outputs. Each reconstructed weight
// is reused by sixteen rows. Pad the shared transpose by one column.
// All threads participate in both barriers, including partial edge tiles.
#[device]
unsafe fn exact_tile(
    a: *const f32,
    codes: *const u8,
    scales: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
    grad: bool,
    tile: *mut f32,
) {
    let x = thread::threadIdx_x() as usize;
    let y = thread::threadIdx_y() as usize;
    let lane = y * 32 + x;
    let start = thread::blockIdx_x() as usize * 32;
    let batch = thread::blockIdx_y() as usize * 16;
    let (width, depth) = if grad { (k, n) } else { (n, k) };
    let mut acc = 0.0;
    unsafe {
        let weights = tile.add(16 * 64);
        let mut base = 0;
        while base < depth {
            let count = (depth - base).min(64);
            let mut i = lane;
            while i < 16 * 64 {
                let row = batch + i / 64;
                let d = i % 64;
                *tile.add(i) = if row < m && d < count {
                    *a.add(row * depth + base + d)
                } else {
                    0.0
                };
                i += 512;
            }
            i = lane;
            while i < 32 * 64 {
                let (col, d) = if grad {
                    (i % 32, i / 32)
                } else {
                    (i / 64, i % 64)
                };
                let (r, c) = if grad {
                    (base + d, start + col)
                } else {
                    (start + col, base + d)
                };
                *weights.add(d * 33 + col) = if r < n && c < k {
                    salt_weight(codes, scales, r, c, n, planes, bytes, group, groups)
                } else {
                    0.0
                };
                i += 512;
            }
            thread::sync_threads();
            if batch + y < m && start + x < width {
                for d in 0..count {
                    acc += *tile.add(y * 64 + d) * *weights.add(d * 33 + x);
                }
            }
            thread::sync_threads();
            base += 64;
        }
        if batch + y < m && start + x < width {
            *out.add((batch + y) * width + start + x) = acc;
        }
    }
}

#[kernel]
pub unsafe fn salt_training_forward_exact_tiled(
    a: *const f32,
    codes: *const u8,
    scales: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    static mut TILE: SharedArray<f32, 3136> = SharedArray::UNINIT;
    unsafe {
        exact_tile(
            a,
            codes,
            scales,
            out,
            m as usize,
            n as usize,
            k as usize,
            planes,
            bytes,
            group,
            groups,
            false,
            SharedArray::as_raw_mut_ptr(&raw mut TILE),
        );
    }
}

#[kernel]
pub unsafe fn salt_training_grad_a_exact_tiled(
    gy: *const f32,
    codes: *const u8,
    scales: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    static mut TILE: SharedArray<f32, 3136> = SharedArray::UNINIT;
    unsafe {
        exact_tile(
            gy,
            codes,
            scales,
            out,
            m as usize,
            n as usize,
            k as usize,
            planes,
            bytes,
            group,
            groups,
            true,
            SharedArray::as_raw_mut_ptr(&raw mut TILE),
        );
    }
}

// Fast 32 x 4 tiles. Stage gy once for all planes, and scale in the
// original row-then-plane order to preserve the fast-tier rounding.
#[kernel]
pub unsafe fn salt_training_grad_a_tiled(
    gy: *const f32,
    codes: *const u8,
    scales: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    static mut GY: SharedArray<f32, 256> = SharedArray::UNINIT;
    let x = thread::threadIdx_x() as usize;
    let y = thread::threadIdx_y() as usize;
    let batch = thread::blockIdx_y() as usize * 4;
    let col = thread::blockIdx_x() as usize * 32 + x;
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let mut acc = 0.0;
    unsafe {
        let tile = SharedArray::as_raw_mut_ptr(&raw mut GY);
        let mut base = 0;
        while base < n {
            let count = (n - base).min(64);
            let mut i = y * 32 + x;
            while i < 256 {
                let row = batch + i / 64;
                let d = i % 64;
                *tile.add(i) = if row < m && d < count {
                    *gy.add(row * n + base + d)
                } else {
                    0.0
                };
                i += 128;
            }
            thread::sync_threads();
            if batch + y < m && col < k {
                for d in 0..count {
                    let g = *tile.add(y * 64 + d);
                    for p in 0..planes as usize {
                        let pr = p * n + base + d;
                        let scale = *scales.add(pr * groups as usize + col / group as usize);
                        acc = salt_accumulate(acc, codes.add(pr * bytes as usize), col, g * scale);
                    }
                }
            }
            thread::sync_threads();
            base += 64;
        }
        if batch + y < m && col < k {
            *out.add((batch + y) * k + col) = acc;
        }
    }
}

// Keep each plane's partial sum alive across 256-column tile boundaries.
// The fast tiled reference folds groups first, then planes within a group.
#[kernel]
pub unsafe fn salt_training_forward_tiled(
    a: *const f32,
    codes: *const u8,
    scales: *const f32,
    out: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    planes: i32,
    bytes: i32,
    group: i32,
    groups: i32,
) {
    static mut ACT: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut PACK: SharedArray<u8, 6336> = SharedArray::UNINIT;
    let x = thread::threadIdx_x() as usize;
    let y = thread::threadIdx_y() as usize;
    let lane = y * 32 + x;
    let batch = thread::blockIdx_y() as usize * 4;
    let start = thread::blockIdx_x() as usize * 32;
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let mut partial = [0.0f32; 3];
    let mut sum = 0.0;
    unsafe {
        let tile = SharedArray::as_raw_mut_ptr(&raw mut ACT);
        let packed = SharedArray::as_raw_mut_ptr(&raw mut PACK);
        let mut base = 0;
        while base < k {
            let count = (k - base).min(256);
            let mut i = lane;
            while i < 1024 {
                let row = batch + i / 256;
                let d = i % 256;
                *tile.add(i) = if row < m && d < count {
                    *a.add(row * k + base + d)
                } else {
                    0.0
                };
                i += 128;
            }
            i = lane;
            while i < planes as usize * 2048 {
                let p = i / 2048;
                let col = i / 64 % 32;
                let byte = i % 64;
                *packed.add((p * 64 + byte) * 33 + col) = if start + col < n {
                    *codes.add((p * n + start + col) * bytes as usize + base / 4 + byte)
                } else {
                    0x55
                };
                i += 128;
            }
            thread::sync_threads();
            if batch + y < m && start + x < n {
                for d in 0..count {
                    let value = *tile.add(y * 256 + d);
                    let end = base + d + 1;
                    let finish = end == k || end % group as usize == 0;
                    for p in 0..planes as usize {
                        let bits = *packed.add((p * 64 + salt_offset(d)) * 33 + x);
                        let code = (bits >> (d / 32 % 4 * 2)) & 3;
                        if code == 2 {
                            partial[p] += value;
                        } else if code == 0 {
                            partial[p] -= value;
                        }
                        if finish {
                            let scale = *scales.add(
                                (p * n + start + x) * groups as usize + (end - 1) / group as usize,
                            );
                            sum += partial[p] * scale;
                            partial[p] = 0.0;
                        }
                    }
                }
            }
            thread::sync_threads();
            base += 256;
        }
        if batch + y < m && start + x < n {
            *out.add((batch + y) * n + start + x) = sum;
        }
    }
}

// One 128-thread block per group, two strided values per lane at most.
// Read the block result before any thread can reuse the reduction scratch.
#[device]
unsafe fn group_reduce(red: *mut f32, x: f32, peak: bool) -> f32 {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        *red.add(t) = x;
        thread::sync_threads();
        let mut half = 64;
        while half > 0 {
            if t < half {
                let a = *red.add(t);
                let b = *red.add(t + half);
                *red.add(t) = if peak { a.max(b) } else { a + b };
            }
            thread::sync_threads();
            half /= 2;
        }
        let value = *red;
        thread::sync_threads();
        value
    }
}

#[device]
unsafe fn hadamard(sh: *mut f32, n: usize, geometric: bool) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        let mut len = 1;
        while len < n {
            if t < n / 2 {
                let i = t / len * 2 * len + t % len;
                let a = *sh.add(i);
                let b = *sh.add(i + len);
                *sh.add(i) = a + b;
                *sh.add(i + len) = a - b;
            }
            thread::sync_threads();
            len *= 2;
        }
        let scale = if geometric {
            1.0 / (n as f32).sqrt()
        } else {
            let factor: f32;
            ptx_asm!("rsqrt.approx.f32 %0, %1;",out("=f") factor,in("f") n as f32,options(register_only));
            factor
        };
        let mut i = t;
        while i < n {
            *sh.add(i) *= scale;
            i += 128;
        }
        thread::sync_threads();
    }
}

#[inline(always)]
fn nearest(v: f32, scale: f32, bound: f32) -> f32 {
    (v / scale).round().max(-bound).min(bound)
}

// Iterative ternary fitting. Missing lanes contribute zero to every
// reduction. All convergence decisions use the same block-wide sums.
#[device]
unsafe fn fit_group(sh: *mut f32, n: usize, planes: i32, iters: i32) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        let red = sh.add(256);
        let mut a = if t < n { *sh.add(t) } else { 0.0 };
        let mut b = if t + 128 < n { *sh.add(t + 128) } else { 0.0 };
        let (mut qa, mut qb) = (0.0, 0.0);
        for _ in 0..planes {
            let mut scale = group_reduce(red, a.abs() + b.abs(), false) / n as f32;
            if scale > 0.0 && scale.is_finite() {
                let mut ta = nearest(a, scale, 1.0);
                let mut tb = nearest(b, scale, 1.0);
                let da = a - scale * ta;
                let db = b - scale * tb;
                let mut best = group_reduce(red, da * da + db * db, false);
                for _ in 0..iters {
                    let num = group_reduce(red, a * ta + b * tb, false);
                    let den = group_reduce(red, ta * ta + tb * tb, false);
                    if den <= 0.0 {
                        break;
                    }
                    let candidate = num / den;
                    if candidate <= 0.0 || !candidate.is_finite() {
                        break;
                    }
                    let ca = nearest(a, candidate, 1.0);
                    let cb = nearest(b, candidate, 1.0);
                    let da = a - candidate * ca;
                    let db = b - candidate * cb;
                    let error = group_reduce(red, da * da + db * db, false);
                    if error >= best {
                        break;
                    }
                    best = error;
                    scale = candidate;
                    ta = ca;
                    tb = cb;
                }
                qa += scale * ta;
                qb += scale * tb;
                a -= scale * ta;
                b -= scale * tb;
            }
        }
        if t < n {
            *sh.add(t) = qa;
        }
        if t + 128 < n {
            *sh.add(t + 128) = qb;
        }
    }
}

// Balanced ternary. Keep the host's rounded quarter-octave constants,
// strict tie handling and ascending plane reconstruction.
#[device]
unsafe fn fit_ladder(sh: *mut f32, n: usize, planes: i32, grid: i32) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        let red = sh.add(256);
        let mut power = 1;
        for _ in 0..planes {
            power *= 3;
        }
        let limit = ((power - 1) / 2) as f32;
        let mut peak = 0.0f32;
        let mut i = t;
        while i < n {
            peak = peak.max((*sh.add(i)).abs());
            i += 128;
        }
        peak = group_reduce(red, peak, true);
        if peak <= 0.0 || !peak.is_finite() {
            let mut i = t;
            while i < n {
                *sh.add(i) = 0.0;
                i += 128;
            }
            return;
        }
        let initial = peak / limit;
        let mut delta = initial;
        let mut best = 0.0;
        for j in 0..grid.max(1) {
            let mut factor = match j & 3 {
                0 => 1.0f32,
                1 => 0.8408964,
                2 => 0.70710678,
                _ => 0.59460356,
            };
            for _ in 0..(j >> 2) {
                factor *= 0.5;
            }
            let step = initial * factor;
            let mut err = 0.0;
            let mut i = t;
            while i < n {
                let w = *sh.add(i);
                let code = if step > 0.0 && step.is_finite() {
                    nearest(w, step, limit)
                } else {
                    0.0
                };
                let diff = w - code * step;
                err += diff * diff;
                i += 128;
            }
            let sse = group_reduce(red, err, false);
            if j == 0 || sse < best {
                best = sse;
                delta = step;
            }
        }
        let s0 = delta * (power / 3) as f32;
        let mut i = t;
        while i < n {
            let mut code = nearest(*sh.add(i), delta, limit) as i32;
            let mut digits = [0i32; 9];
            let mut p = planes;
            while p > 0 {
                p -= 1;
                let digit = ((code + 1) % 3 + 3) % 3 - 1;
                digits[p as usize] = digit;
                code = (code - digit) / 3;
            }
            let mut acc = 0.0;
            let mut pow = 1.0;
            for p in 0..planes as usize {
                acc += (s0 / pow) * digits[p] as f32;
                pow *= 3.0;
            }
            *sh.add(i) = acc;
            i += 128;
        }
    }
}

#[device]
unsafe fn grouped(
    master: *const f32,
    out: *mut f32,
    mask: *const u8,
    rows: i32,
    cols: i32,
    planes: i32,
    group: i32,
    steps: i32,
    geometric: bool,
    sh: *mut f32,
) {
    let gid = thread::blockIdx_x() as usize;
    let t = thread::threadIdx_x() as usize;
    let (cols, group) = (cols as usize, group as usize);
    let per_row = (cols + group - 1) / group;
    if gid >= rows as usize * per_row {
        return;
    }
    let start = gid % per_row * group;
    let n = group.min(cols - start);
    let base = gid / per_row * cols + start;
    unsafe {
        let rotate = n > 1 && n & (n - 1) == 0 && !mask.is_null() && *mask.add(gid) != 0;
        let mut i = t;
        while i < n {
            *sh.add(i) = *master.add(base + i);
            i += 128;
        }
        thread::sync_threads();
        if rotate {
            hadamard(sh, n, geometric);
        }
        if geometric {
            fit_ladder(sh, n, planes, steps);
        } else {
            fit_group(sh, n, planes, steps);
        }
        thread::sync_threads();
        if rotate {
            hadamard(sh, n, geometric);
        }
        let mut i = t;
        while i < n {
            *out.add(base + i) = *sh.add(i);
            i += 128;
        }
    }
}

#[kernel]
pub unsafe fn salt_quantize_forward_grouped(
    master: *const f32,
    out: *mut f32,
    mask: *const u8,
    rows: i32,
    cols: i32,
    planes: i32,
    group: i32,
    iters: i32,
) {
    let sh = cuda_device::DynamicSharedArray::<f32>::get();
    unsafe {
        grouped(
            master, out, mask, rows, cols, planes, group, iters, false, sh,
        );
    }
}

#[kernel]
pub unsafe fn salt_quantize_forward_grouped_geometric(
    master: *const f32,
    out: *mut f32,
    mask: *const u8,
    rows: i32,
    cols: i32,
    planes: i32,
    group: i32,
    grid: i32,
) {
    let sh = cuda_device::DynamicSharedArray::<f32>::get();
    unsafe {
        grouped(master, out, mask, rows, cols, planes, group, grid, true, sh);
    }
}

// HESTIA uses a three-way softmax over squared distances to the trits.
// 2^-63 is the smallest accepted temperature, so tau^2 stays normal.
const TAU_FLOOR: f32 = f32::from_bits(64 << 23);

#[inline(always)]
fn trit_probabilities(z: f32, tau: f32) -> (f32, f32, f32) {
    let a = -((z + 1.0) * (z + 1.0)) / tau;
    let b = -(z * z) / tau;
    let c = -((z - 1.0) * (z - 1.0)) / tau;
    let peak = a.max(b).max(c);
    let (m, zero, p) = ((a - peak).exp(), (b - peak).exp(), (c - peak).exp());
    let sum = (m + p) + zero;
    (m / sum, zero / sum, p / sum)
}

#[kernel]
pub unsafe fn hestia_relax_forward(
    w: *const f32,
    scale: *const f32,
    tau: *const f32,
    out: *mut f32,
    rows: i32,
    cols: i32,
) {
    let i = thread::index_1d().get();
    if i >= rows as usize * cols as usize {
        return;
    }
    unsafe {
        let s = *scale.add(i / cols as usize);
        *out.add(i) = if *tau >= TAU_FLOOR && s != 0.0 {
            let (m, _, p) = trit_probabilities(*w.add(i) / s, *tau);
            s * (p - m)
        } else {
            0.0
        };
    }
}

#[kernel]
pub unsafe fn hestia_relax_backward_w(
    w: *const f32,
    scale: *const f32,
    tau: *const f32,
    g: *const f32,
    dw: *mut f32,
    rows: i32,
    cols: i32,
) {
    let i = thread::index_1d().get();
    if i >= rows as usize * cols as usize {
        return;
    }
    unsafe {
        let s = *scale.add(i / cols as usize);
        *dw.add(i) = if *tau >= TAU_FLOOR && s != 0.0 {
            let (m, zero, p) = trit_probabilities(*w.add(i) / s, *tau);
            let deriv = (2.0 / *tau) * ((m * zero + zero * p) + 4.0 * (m * p));
            *g.add(i) * deriv
        } else {
            0.0
        };
    }
}

#[inline(always)]
unsafe fn tau_term(
    w: *const f32,
    scale: *const f32,
    tau: f32,
    g: *const f32,
    i: usize,
    cols: usize,
) -> f32 {
    unsafe {
        let s = *scale.add(i / cols);
        if !(tau >= TAU_FLOOR) || s == 0.0 {
            return 0.0;
        }
        let z = *w.add(i) / s;
        let (m, zero, p) = trit_probabilities(z, tau);
        let (mz, zp, mp) = (m * zero, zero * p, m * p);
        let a = if mz == 0.0 {
            0.0
        } else {
            -mz * (2.0 * z + 1.0)
        };
        let b = if zp == 0.0 {
            0.0
        } else {
            -zp * (2.0 * z - 1.0)
        };
        let c = if mp == 0.0 { 0.0 } else { -8.0 * mp * z };
        *g.add(i) * s * (((a + b) + c) / (tau * tau))
    }
}

#[kernel]
pub unsafe fn hestia_relax_backward_tau(
    w: *const f32,
    scale: *const f32,
    tau: *const f32,
    g: *const f32,
    out: *mut f32,
    rows: i32,
    cols: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        let mut sum = 0.0;
        for i in 0..rows as usize * cols as usize {
            sum += tau_term(w, scale, *tau, g, i, cols as usize);
        }
        *out = sum;
    }
}

// Mirror the reference tree, including zero lanes in the last block.
#[device]
unsafe fn tau_reduce(scratch: *mut f32, local: f32, out: *mut f32) {
    let t = thread::threadIdx_x() as usize;
    unsafe {
        *scratch.add(t) = local;
        thread::sync_threads();
        let mut stride = 128;
        while stride > 0 {
            if t < stride {
                *scratch.add(t) += *scratch.add(t + stride);
            }
            thread::sync_threads();
            stride /= 2;
        }
        if t == 0 {
            *out = *scratch;
        }
    }
}

#[kernel]
pub unsafe fn hestia_relax_backward_tau_partial(
    w: *const f32,
    scale: *const f32,
    tau: *const f32,
    g: *const f32,
    out: *mut f32,
    rows: i32,
    cols: i32,
) {
    static mut SUM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let block = thread::blockIdx_x() as usize;
    let start = block * 2048 + thread::threadIdx_x() as usize;
    unsafe {
        let mut sum = 0.0;
        for item in 0..8 {
            let i = start + item * 256;
            if i < rows as usize * cols as usize {
                sum += tau_term(w, scale, *tau, g, i, cols as usize);
            }
        }
        tau_reduce(
            SharedArray::as_raw_mut_ptr(&raw mut SUM),
            sum,
            out.add(block),
        );
    }
}

#[kernel]
pub unsafe fn hestia_relax_backward_tau_finalize(parts: *const f32, out: *mut f32, count: i32) {
    static mut SUM: SharedArray<f32, 256> = SharedArray::UNINIT;
    unsafe {
        let mut sum = 0.0;
        let mut i = thread::threadIdx_x() as usize;
        while i < count as usize {
            sum += *parts.add(i);
            i += 256;
        }
        tau_reduce(SharedArray::as_raw_mut_ptr(&raw mut SUM), sum, out);
    }
}

#[inline(always)]
fn stochastic_bf16(value: f32, seed: u64, i: usize) -> u16 {
    let bits = value.to_bits();
    if !value.is_finite() {
        let high = (bits >> 16) as u16;
        return if value.is_nan() { high | 0x40 } else { high };
    }
    let dither = (random_word(seed, i) >> 32) as u16;
    (bits.wrapping_add(dither as u32) >> 16) as u16
}

#[kernel]
pub unsafe fn sr_round_to_bf16grid(buf: *mut f32, n: i32, seed: u64) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let rounded = stochastic_bf16(*buf.add(i), seed, i);
            *buf.add(i) = f32::from_bits((rounded as u32) << 16);
        }
    }
}

#[kernel]
pub unsafe fn adamw_step_bf16_master(
    master: *mut u16,
    grad: *const f32,
    m: *mut f32,
    v: *mut f32,
    n: i32,
    seed: u64,
    lr: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    c1: f32,
    c2: f32,
    eps: f32,
    shrink: f32,
) {
    let i = thread::index_1d().get();
    if i < n as usize {
        unsafe {
            let w = f32::from_bits((*master.add(i) as u32) << 16);
            let g = *grad.add(i);
            let mean = b1 * *m.add(i) + a1 * g;
            let second = b2 * *v.add(i) + a2 * g * g;
            *m.add(i) = mean;
            *v.add(i) = second;
            let updated = w * shrink - lr * (mean / c1 / ((second / c2).sqrt() + eps));
            *master.add(i) = stochastic_bf16(updated, seed, i);
        }
    }
}

// One CTA per optimizer block. Inactive lanes must reach each barrier.
// The second moment is stored in square-root space.
#[kernel]
pub unsafe fn adamw_step_8bit(
    param: *mut f32,
    grad: *const f32,
    mq: *mut i8,
    vq: *mut u8,
    ms: *mut f32,
    vs: *mut f32,
    n: i32,
    lr: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    c1: f32,
    c2: f32,
    eps: f32,
    shrink: f32,
) {
    static mut PEAKS: SharedArray<f32, 512> = SharedArray::UNINIT;
    let block = thread::blockIdx_x() as usize;
    let t = thread::threadIdx_x() as usize;
    let i = block * 256 + t;
    let mut mean = 0.0f32;
    let mut root = 0.0f32;
    unsafe {
        if i < n as usize {
            let g = *grad.add(i);
            let m = *mq.add(i) as f32 * *ms.add(block);
            let r = *vq.add(i) as f32 * *vs.add(block);
            mean = b1 * m + a1 * g;
            let second = b2 * (r * r) + a2 * g * g;
            *param.add(i) =
                *param.add(i) * shrink - lr * (mean / c1 / ((second / c2).sqrt() + eps));
            root = second.sqrt();
        }
        let a = SharedArray::as_raw_mut_ptr(&raw mut PEAKS);
        let b = a.add(256);
        *a.add(t) = mean.abs();
        *b.add(t) = root;
        thread::sync_threads();
        let mut stride = 128;
        while stride > 0 {
            if t < stride {
                *a.add(t) = (*a.add(t)).max(*a.add(t + stride));
                *b.add(t) = (*b.add(t)).max(*b.add(t + stride));
            }
            thread::sync_threads();
            stride /= 2;
        }
        if t == 0 {
            *a = if *a > 0.0 { *a / 127.0 } else { 0.0 };
            *b = if *b > 0.0 { *b / 255.0 } else { 0.0 };
            *ms.add(block) = *a;
            *vs.add(block) = *b;
        }
        thread::sync_threads();
        if i < n as usize {
            *mq.add(i) = if *a > 0.0 {
                (mean / *a).round().max(-127.0).min(127.0) as i8
            } else {
                0
            };
            // A positive root must survive the next quiet step.
            *vq.add(i) = if *b > 0.0 && root > 0.0 {
                (root / *b).round().max(1.0).min(255.0) as u8
            } else {
                0
            };
        }
    }
}

#[kernel]
pub unsafe fn tq2_projected_grad_a(
    gy: *const f32,
    weights: *const u8,
    scales: *const f32,
    ga: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= m as usize * k {
        return;
    }
    let c = i % k;
    let offset = c / 256 * 66 + (c / 128 % 2) * 32 + c % 32;
    let shift = 2 * (c / 32 % 4);
    unsafe {
        let mut acc = 0.0;
        for row in 0..n {
            let g = *gy.add(i / k * n + row);
            let scale = *scales.add(row);
            if !g.is_finite() || !scale.is_finite() {
                acc = f32::NAN;
                break;
            }
            let code = (*weights.add(row * bytes as usize + offset) >> shift) & 3;
            if code == 2 {
                acc += g * scale;
            } else if code == 0 {
                acc -= g * scale;
            }
        }
        *ga.add(i) = acc;
    }
}

// The portable kernels use a single thread and the host-provided scratch
// spans. Preserve the reference contraction order for shared KV heads.
#[inline(always)]
unsafe fn attention_probs(
    q: *const f32,
    k: *const f32,
    p: *mut f32,
    seq: usize,
    heads: usize,
    kv: usize,
    d: usize,
    causal: i32,
    h: usize,
    scale: f32,
) {
    let vh = h / (heads / kv);
    unsafe {
        for r in 0..seq {
            let row = p.add(r * seq);
            let mut peak = f32::NEG_INFINITY;
            for c in 0..seq {
                let mut dot = 0.0;
                for j in 0..d {
                    dot += *q.add((r * heads + h) * d + j) * *k.add((c * kv + vh) * d + j);
                }
                let score = if causal != 0 && c > r {
                    f32::NEG_INFINITY
                } else {
                    dot * scale
                };
                *row.add(c) = score;
                peak = peak.max(score);
            }
            let mut total = 0.0;
            for c in 0..seq {
                let ex = if causal != 0 && c > r {
                    0.0
                } else {
                    (*row.add(c) - peak).exp()
                };
                *row.add(c) = ex;
                total += ex;
            }
            for c in 0..seq {
                *row.add(c) /= total;
            }
        }
    }
}

#[kernel]
pub unsafe fn attention_forward_portable(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    p: *mut f32,
    seq: i32,
    heads: i32,
    kv: i32,
    d: i32,
    causal: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let (seq, heads, kv, d) = (seq as usize, heads as usize, kv as usize, d as usize);
    let scale = 1.0 / (d as f32).sqrt();
    unsafe {
        for h in 0..heads {
            let vh = h / (heads / kv);
            attention_probs(q, k, p, seq, heads, kv, d, causal, h, scale);
            for r in 0..seq {
                for j in 0..d {
                    let mut acc = 0.0;
                    for c in 0..seq {
                        acc += *p.add(r * seq + c) * *v.add((c * kv + vh) * d + j);
                    }
                    *out.add((r * heads + h) * d + j) = acc;
                }
            }
        }
    }
}

#[kernel]
pub unsafe fn attention_backward_portable(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    gy: *const f32,
    gq: *mut f32,
    gk: *mut f32,
    gv: *mut f32,
    p: *mut f32,
    gp: *mut f32,
    seq: i32,
    heads: i32,
    kv: i32,
    d: i32,
    causal: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    let (seq, heads, kv, d) = (seq as usize, heads as usize, kv as usize, d as usize);
    let scale = 1.0 / (d as f32).sqrt();
    unsafe {
        let mut h = heads;
        while h > 0 {
            h -= 1;
            let vh = h / (heads / kv);
            attention_probs(q, k, p, seq, heads, kv, d, causal, h, scale);
            for r in 0..seq {
                let row = r * seq;
                for c in 0..seq {
                    *gp.add(row + c) = 0.0;
                }
                for j in 0..d {
                    let g = *gy.add((r * heads + h) * d + j);
                    for c in 0..seq {
                        let vi = (c * kv + vh) * d + j;
                        *gp.add(row + c) += g * *v.add(vi);
                        *gv.add(vi) += g * *p.add(row + c);
                    }
                }
                let mut dot = 0.0;
                for c in 0..seq {
                    dot += *p.add(row + c) * *gp.add(row + c);
                }
                for c in 0..seq {
                    let g = if causal != 0 && c > r {
                        0.0
                    } else {
                        *p.add(row + c) * (*gp.add(row + c) - dot) * scale
                    };
                    *gp.add(row + c) = g;
                    for j in 0..d {
                        let qi = (r * heads + h) * d + j;
                        let ki = (c * kv + vh) * d + j;
                        *gq.add(qi) += g * *k.add(ki);
                        *gk.add(ki) += g * *q.add(qi);
                    }
                }
            }
        }
    }
}

// Use height one for 1D. Flatten patches in channel, height, width
// order. The host validates all dimensions and owns the scratch spans.
#[inline(always)]
fn patch_index(
    row: usize,
    col: usize,
    b: usize,
    g: usize,
    ci: usize,
    groups: usize,
    ih: usize,
    iw: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    top: usize,
    left: usize,
    ow: usize,
) -> usize {
    let y = row / ow * sh + (col / kw % kh) * dh;
    let x = row % ow * sw + (col % kw) * dw;
    if y < top || x < left || y - top >= ih || x - left >= iw {
        return usize::MAX;
    }
    let channel = g * (ci / groups) + col / (kw * kh);
    ((b * ci + channel) * ih + (y - top)) * iw + (x - left)
}

#[inline(always)]
unsafe fn conv_forward(
    x: *const f32,
    w: *const f32,
    s: *const f32,
    y: *mut f32,
    batch: usize,
    ci: usize,
    co: usize,
    ih: usize,
    iw: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    top: usize,
    left: usize,
    groups: usize,
    oh: usize,
    ow: usize,
) {
    let rows = oh * ow;
    let cols = ci / groups * kh * kw;
    let channels = co / groups;
    unsafe {
        for b in 0..batch {
            for g in 0..groups {
                for r in 0..rows {
                    for n in 0..channels {
                        let out = g * channels + n;
                        let mut sum = 0.0;
                        for c in 0..cols {
                            let idx = patch_index(
                                r, c, b, g, ci, groups, ih, iw, kh, kw, sh, sw, dh, dw, top, left,
                                ow,
                            );
                            let value = if idx == usize::MAX { 0.0 } else { *x.add(idx) };
                            sum += value * *w.add(out * cols + c);
                        }
                        *y.add((b * co + out) * rows + r) = *s.add(out) * sum;
                    }
                }
            }
        }
    }
}

// Match the host reduction boundaries. 1D accumulates a complete group
// before scattering. 2D uses a 32-row scratch tile including the final tail.
#[inline(always)]
unsafe fn conv_backward(
    x: *const f32,
    w: *const f32,
    s: *const f32,
    gy: *const f32,
    gx: *mut f32,
    gw: *mut f32,
    gs: *mut f32,
    patch: *mut f32,
    go: *mut f32,
    gpatch: *mut f32,
    local_w: *mut f32,
    local_s: *mut f32,
    batch: usize,
    ci: usize,
    co: usize,
    ih: usize,
    iw: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    top: usize,
    left: usize,
    groups: usize,
    oh: usize,
    ow: usize,
    tile: usize,
) {
    let rows = oh * ow;
    let cols = ci / groups * kh * kw;
    let channels = co / groups;
    unsafe {
        for b in 0..batch {
            for g in 0..groups {
                let mut start = 0;
                while start < rows {
                    let count = (rows - start).min(tile);
                    for r in 0..count {
                        for c in 0..cols {
                            let idx = patch_index(
                                start + r,
                                c,
                                b,
                                g,
                                ci,
                                groups,
                                ih,
                                iw,
                                kh,
                                kw,
                                sh,
                                sw,
                                dh,
                                dw,
                                top,
                                left,
                                ow,
                            );
                            *patch.add(r * cols + c) =
                                if idx == usize::MAX { 0.0 } else { *x.add(idx) };
                            *gpatch.add(r * cols + c) = 0.0;
                        }
                        for n in 0..channels {
                            *go.add(r * channels + n) =
                                *gy.add((b * co + g * channels + n) * rows + start + r);
                        }
                    }
                    for i in 0..channels * cols {
                        *local_w.add(i) = 0.0;
                    }
                    for n in 0..channels {
                        *local_s.add(n) = 0.0;
                    }
                    for r in 0..count {
                        for n in 0..channels {
                            let out = g * channels + n;
                            let grad = *go.add(r * channels + n);
                            let scaled = grad * *s.add(out);
                            let mut dot = 0.0;
                            for c in 0..cols {
                                let value = *patch.add(r * cols + c);
                                let weight = *w.add(out * cols + c);
                                dot += value * weight;
                                *gpatch.add(r * cols + c) += scaled * weight;
                                *local_w.add(n * cols + c) += scaled * value;
                            }
                            *local_s.add(n) += grad * dot;
                        }
                    }
                    for n in 0..channels {
                        let out = g * channels + n;
                        *gs.add(out) += *local_s.add(n);
                        for c in 0..cols {
                            *gw.add(out * cols + c) += *local_w.add(n * cols + c);
                        }
                    }
                    for r in 0..count {
                        for c in 0..cols {
                            let idx = patch_index(
                                start + r,
                                c,
                                b,
                                g,
                                ci,
                                groups,
                                ih,
                                iw,
                                kh,
                                kw,
                                sh,
                                sw,
                                dh,
                                dw,
                                top,
                                left,
                                ow,
                            );
                            if idx != usize::MAX {
                                *gx.add(idx) += *gpatch.add(r * cols + c);
                            }
                        }
                    }
                    start += count;
                }
            }
        }
    }
}

#[kernel]
pub unsafe fn conv1d_forward_portable(
    x: *const f32,
    w: *const f32,
    s: *const f32,
    y: *mut f32,
    batch: i32,
    ci: i32,
    co: i32,
    iw: i32,
    kw: i32,
    sw: i32,
    dw: i32,
    left: i32,
    groups: i32,
    ow: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        conv_forward(
            x,
            w,
            s,
            y,
            batch as usize,
            ci as usize,
            co as usize,
            1,
            iw as usize,
            1,
            kw as usize,
            1,
            sw as usize,
            1,
            dw as usize,
            0,
            left as usize,
            groups as usize,
            1,
            ow as usize,
        );
    }
}

#[kernel]
pub unsafe fn conv1d_backward_portable(
    x: *const f32,
    w: *const f32,
    s: *const f32,
    gy: *const f32,
    gx: *mut f32,
    gw: *mut f32,
    gs: *mut f32,
    patch: *mut f32,
    go: *mut f32,
    gpatch: *mut f32,
    local_w: *mut f32,
    local_s: *mut f32,
    batch: i32,
    ci: i32,
    co: i32,
    iw: i32,
    kw: i32,
    sw: i32,
    dw: i32,
    left: i32,
    groups: i32,
    ow: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        conv_backward(
            x,
            w,
            s,
            gy,
            gx,
            gw,
            gs,
            patch,
            go,
            gpatch,
            local_w,
            local_s,
            batch as usize,
            ci as usize,
            co as usize,
            1,
            iw as usize,
            1,
            kw as usize,
            1,
            sw as usize,
            1,
            dw as usize,
            0,
            left as usize,
            groups as usize,
            1,
            ow as usize,
            ow as usize,
        );
    }
}

#[kernel]
pub unsafe fn conv2d_forward_portable(
    x: *const f32,
    w: *const f32,
    s: *const f32,
    y: *mut f32,
    batch: i32,
    ci: i32,
    co: i32,
    ih: i32,
    iw: i32,
    kh: i32,
    kw: i32,
    sh: i32,
    sw: i32,
    dh: i32,
    dw: i32,
    top: i32,
    left: i32,
    groups: i32,
    oh: i32,
    ow: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        conv_forward(
            x,
            w,
            s,
            y,
            batch as usize,
            ci as usize,
            co as usize,
            ih as usize,
            iw as usize,
            kh as usize,
            kw as usize,
            sh as usize,
            sw as usize,
            dh as usize,
            dw as usize,
            top as usize,
            left as usize,
            groups as usize,
            oh as usize,
            ow as usize,
        );
    }
}

#[kernel]
pub unsafe fn conv2d_backward_portable(
    x: *const f32,
    w: *const f32,
    s: *const f32,
    gy: *const f32,
    gx: *mut f32,
    gw: *mut f32,
    gs: *mut f32,
    patch: *mut f32,
    go: *mut f32,
    gpatch: *mut f32,
    local_w: *mut f32,
    local_s: *mut f32,
    batch: i32,
    ci: i32,
    co: i32,
    ih: i32,
    iw: i32,
    kh: i32,
    kw: i32,
    sh: i32,
    sw: i32,
    dh: i32,
    dw: i32,
    top: i32,
    left: i32,
    groups: i32,
    oh: i32,
    ow: i32,
) {
    if thread::index_1d().get() != 0 {
        return;
    }
    unsafe {
        conv_backward(
            x,
            w,
            s,
            gy,
            gx,
            gw,
            gs,
            patch,
            go,
            gpatch,
            local_w,
            local_s,
            batch as usize,
            ci as usize,
            co as usize,
            ih as usize,
            iw as usize,
            kh as usize,
            kw as usize,
            sh as usize,
            sw as usize,
            dh as usize,
            dw as usize,
            top as usize,
            left as usize,
            groups as usize,
            oh as usize,
            ow as usize,
            32,
        );
    }
}

// External Linear ABI. Half inputs accumulate in binary32. Autocast keeps
// the master and its gradient in binary32 even with binary16 activations.
#[inline(always)]
unsafe fn linear_load<const HALF: bool>(p: *const u8, i: usize) -> f32 {
    unsafe {
        if HALF {
            let x = *p.cast::<u16>().add(i);
            let y: f32;
            ptx_asm!("cvt.f32.f16 %0, %1;",out("=f") y,in("h") x,options(register_only));
            y
        } else {
            *p.cast::<f32>().add(i)
        }
    }
}
#[inline(always)]
unsafe fn linear_store<const HALF: bool>(p: *mut u8, i: usize, x: f32) {
    unsafe {
        if HALF {
            let y: u16;
            ptx_asm!("cvt.rn.f16.f32 %0, %1;",out("=h") y,in("f") x,options(register_only));
            *p.cast::<u16>().add(i) = y;
        } else {
            *p.cast::<f32>().add(i) = x;
        }
    }
}

#[inline(always)]
fn linear_offset(i: usize) -> usize {
    i / 256 * 66 + (i / 128 % 2) * 32 + i % 32
}

#[device]
unsafe fn linear_pack<const HALF: bool>(
    master: *const u8,
    scales: *const f32,
    w: *mut u8,
    n: i32,
    k: i32,
    bytes: i32,
) {
    let r = thread::index_1d().get();
    if r >= n as usize {
        return;
    }
    unsafe {
        let row = w.add(r * bytes as usize);
        let scale = *scales.add(r);
        let denom = scale.max(if HALF {
            0.00006103515625
        } else {
            f32::MIN_POSITIVE
        });
        for block in 0..(k as usize).div_ceil(256) {
            let ptr = row.add(block * 66);
            for i in 0..64 {
                *ptr.add(i) = 0x55;
            }
            *ptr.add(64) = 0;
            *ptr.add(65) = 0x3c;
        }
        if scale <= 0.0 || !scale.is_finite() {
            return;
        }
        for c in 0..k as usize {
            let q = linear_load::<HALF>(master, r * k as usize + c) / denom;
            // Round to nearest even then clip. fmaxf(-1,NaN) returns -1.
            let code = if q.is_nan() || q < -0.5 {
                0u8
            } else if q > 0.5 {
                2
            } else {
                1
            };
            let ptr = row.add(linear_offset(c));
            let shift = 2 * (c / 32 % 4);
            *ptr = (*ptr & !(3 << shift)) | (code << shift);
        }
    }
}

#[device]
unsafe fn linear_forward<const HALF: bool, const TILED: bool>(
    a: *const u8,
    w: *const u8,
    scales: *const f32,
    bias: *const u8,
    out: *mut u8,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    let (n, k) = (n as usize, k as usize);
    let t = thread::threadIdx_x() as usize;
    // The tiled grid uses Y for batch rows. index_1d rejects such grids.
    let idx = thread::blockIdx_x() as usize * thread::blockDim_x() as usize + t;
    let (r, c, lane, step) = if TILED {
        (thread::blockIdx_y() as usize, idx / 32, t % 32, 32)
    } else {
        (idx / n, idx % n, 0, 1)
    };
    if r >= m as usize {
        return;
    }
    unsafe {
        let shared = cuda_device::DynamicSharedArray::<f32>::get();
        if TILED {
            let mut i = t;
            while i < k {
                let v = linear_load::<HALF>(a, r * k + i);
                *shared.add(i) = if v.is_finite() { v } else { f32::NAN };
                i += thread::blockDim_x() as usize;
            }
            thread::sync_threads();
        }
        if c >= n {
            return;
        }
        let scale = *scales.add(c);
        let mut acc = if scale.is_finite() { 0.0 } else { f32::NAN };
        let row = w.add(c * bytes as usize);
        let mut i = lane;
        while i < k {
            let code = (*row.add(linear_offset(i)) >> (2 * (i / 32 % 4))) & 3;
            if TILED {
                // NaNs also propagate through zero weights, as required by the ABI.
                acc += *shared.add(i) * (code as i32 - 1) as f32;
            } else {
                let v = linear_load::<HALF>(a, r * k + i);
                if !v.is_finite() {
                    acc = f32::NAN;
                    break;
                }
                if code == 2 {
                    acc += v;
                } else if code == 0 {
                    acc -= v;
                }
            }
            i += step;
        }
        if TILED {
            let mut off = 16u32;
            while off > 0 {
                let other: f32;
                ptx_asm!("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;",out("=f") other,in("f") acc,in("r") off);
                acc += other;
                off >>= 1;
            }
        }
        if lane == 0 {
            let mut y = acc * scale;
            if !bias.is_null() {
                y += linear_load::<HALF>(bias, c);
            }
            linear_store::<HALF>(out, r * n + c, y);
        }
    }
}

#[device]
unsafe fn linear_ste<const HALF: bool, const MASTER_HALF: bool>(
    gy: *const u8,
    a: *const u8,
    master: *const u8,
    scales: *const f32,
    gm: *mut u8,
    m: i32,
    n: i32,
    k: i32,
) {
    let idx = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if idx >= n * k {
        return;
    }
    unsafe {
        let scale = *scales.add(idx / k);
        let denom = scale.max(if MASTER_HALF {
            0.00006103515625
        } else {
            f32::MIN_POSITIVE
        });
        let mask = if scale > 0.0 && (linear_load::<MASTER_HALF>(master, idx) / denom).abs() < 1.0 {
            1.0
        } else {
            0.0
        };
        let mut acc = 0.0;
        for i in 0..m as usize {
            acc +=
                linear_load::<HALF>(gy, i * n + idx / k) * linear_load::<HALF>(a, i * k + idx % k);
        }
        linear_store::<MASTER_HALF>(gm, idx, acc * mask);
    }
}
#[kernel]
pub unsafe fn tq2_projected_grad_a_f16(
    gy: *const u8,
    weights: *const u8,
    scales: *const f32,
    ga: *mut u8,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    let i = thread::index_1d().get();
    let (n, k) = (n as usize, k as usize);
    if i >= m as usize * k {
        return;
    }
    let c = i % k;
    let offset = c / 256 * 66 + (c / 128 % 2) * 32 + c % 32;
    let shift = 2 * (c / 32 % 4);
    unsafe {
        let mut acc = 0.0;
        for row in 0..n {
            let g = linear_load::<true>(gy, i / k * n + row);
            let scale = *scales.add(row);
            if !g.is_finite() || !scale.is_finite() {
                acc = f32::NAN;
                break;
            }
            let code = (*weights.add(row * bytes as usize + offset) >> shift) & 3;
            if code == 2 {
                acc += g * scale;
            } else if code == 0 {
                acc -= g * scale;
            }
        }
        linear_store::<true>(ga, i, acc);
    }
}

#[kernel]
pub unsafe fn bias_backward_f16(gy: *const u8, gb: *mut u8, rows: i32, cols: i32) {
    let i = thread::index_1d().get();
    if i < cols as usize {
        unsafe {
            let mut sum = 0.0;
            for r in 0..rows as usize {
                sum += linear_load::<true>(gy, r * cols as usize + i);
            }
            linear_store::<true>(gb, i, sum);
        }
    }
}

#[kernel]
pub unsafe fn tq2_pack_from_master_scale(
    master: *const u8,
    scales: *const f32,
    w: *mut u8,
    n: i32,
    k: i32,
    bytes: i32,
) {
    unsafe {
        linear_pack::<false>(master, scales, w, n, k, bytes);
    }
}
#[kernel]
pub unsafe fn tq2_projected_linear_forward(
    a: *const u8,
    w: *const u8,
    scales: *const f32,
    bias: *const u8,
    out: *mut u8,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    unsafe {
        linear_forward::<false, false>(a, w, scales, bias, out, m, n, k, bytes);
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_f32_bias(
    a: *const u8,
    w: *const u8,
    scales: *const f32,
    bias: *const u8,
    out: *mut u8,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    unsafe {
        linear_forward::<false, true>(a, w, scales, bias, out, m, n, k, bytes);
    }
}
#[kernel]
pub unsafe fn tq2_pack_from_master_scale_f16(
    master: *const u8,
    scales: *const f32,
    w: *mut u8,
    n: i32,
    k: i32,
    bytes: i32,
) {
    unsafe {
        linear_pack::<true>(master, scales, w, n, k, bytes);
    }
}
#[kernel]
pub unsafe fn tq2_projected_linear_forward_f16(
    a: *const u8,
    w: *const u8,
    scales: *const f32,
    bias: *const u8,
    out: *mut u8,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    unsafe {
        linear_forward::<true, false>(a, w, scales, bias, out, m, n, k, bytes);
    }
}
#[kernel]
pub unsafe fn tq2_0_add_mpgemm_tiled_f16_bias(
    a: *const u8,
    w: *const u8,
    scales: *const f32,
    bias: *const u8,
    out: *mut u8,
    m: i32,
    n: i32,
    k: i32,
    bytes: i32,
) {
    unsafe {
        linear_forward::<true, true>(a, w, scales, bias, out, m, n, k, bytes);
    }
}
#[kernel]
pub unsafe fn linear_grad_master_ste(
    gy: *const u8,
    a: *const u8,
    master: *const u8,
    scales: *const f32,
    gm: *mut u8,
    m: i32,
    n: i32,
    k: i32,
) {
    unsafe {
        linear_ste::<false, false>(gy, a, master, scales, gm, m, n, k);
    }
}
#[kernel]
pub unsafe fn linear_grad_master_ste_f16(
    gy: *const u8,
    a: *const u8,
    master: *const u8,
    scales: *const f32,
    gm: *mut u8,
    m: i32,
    n: i32,
    k: i32,
) {
    unsafe {
        linear_ste::<true, true>(gy, a, master, scales, gm, m, n, k);
    }
}
#[kernel]
pub unsafe fn linear_grad_master_ste_autocast(
    gy: *const u8,
    a: *const u8,
    master: *const u8,
    scales: *const f32,
    gm: *mut u8,
    m: i32,
    n: i32,
    k: i32,
) {
    unsafe {
        linear_ste::<true, false>(gy, a, master, scales, gm, m, n, k);
    }
}
