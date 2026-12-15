// CUDA training ABI. The existing host validates lengths and owns the buffers.
// Indexing is 1D. The Linux long arguments in train_grad.cu have width 64.
use cuda_device::{kernel, ptx_asm, thread};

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
