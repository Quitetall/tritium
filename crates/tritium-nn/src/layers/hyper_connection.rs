//! Qwen4 hyper-connections ("gated residual"): a `hc_count`-stream residual
//! state, a low-rank input mixer that produces each sublayer's input, and a
//! per-stream inject weight for the sublayer's output.
//!
//! # Reference
//!
//! `transformers` commit 6259c23, `models/qwen4_moe/modeling_qwen4_moe.py`
//! (generated from `qwen4_exp/modular_qwen4_exp.py`; the classes are
//! byte-identical up to their prefix):
//!
//! - `Qwen4MoeTextGatedResidual.forward` (one instance per sublayer:
//!   `attn_hyper_connection`, `mlp_hyper_connection`; plus the final
//!   `hyper_connection_mixer` built with `use_combine=False`);
//! - `Qwen4MoeTextDecoderLayer.forward` (the residual update);
//! - `Qwen4MoeTextModel.forward` (stream initialisation and the final mixer).
//!
//! With `C = hc_count`, `H = hidden`, `r = lowrank` and the state
//! `x ∈ R^{C·H}` laid out stream-major (stream `j` is `x[j·H .. (j+1)·H]`):
//!
//! ```text
//! n = hc_norm(x)                      // (1 + w) RMSNorm per H-wide group
//! m = sigmoid(W_up · silu((W_down · n) / C))      // W_down: r×CH, W_up: CH×r
//! u = (1/C) · Σ_j m_j ⊙ n_j            // sublayer input, length H
//! w = 2 · sigmoid((W_inj · n) / C)     // W_inj: C×CH, one weight per stream
//! x_j ← x_j + w_j · sublayer(u)        // residual on the UN-normalised x
//! ```
//!
//! Resolved design-note CONFIRM items (all from the reference source above):
//!
//! - **Stream initialisation.** `Qwen4MoeTextModel.forward` does
//!   `hidden_states = hidden_states.repeat(1, 1, self.config.hc_count)` on the
//!   token embedding, i.e. every stream starts as an exact copy of the embedding
//!   (concatenated along the last dim, so stream-major). No scaling, no learned
//!   init. See [`Qwen4HyperConnection::init_streams`].
//! - **Placement of `/C`.** `Qwen4MoeTextGatedResidual.forward` divides the
//!   *output* of `input_mix_weight_down` by `hc_count` before `F.silu`, and the
//!   *output* of `block_inject_weight` by `hc_count` before `torch.sigmoid`
//!   (then multiplies by 2). The up projection output is not divided. The
//!   stream reduction is `.mean(dim=-2)`, i.e. a further `1/C`.
//! - **Residual input.** The forward returns `(mixed_input, hyper_input,
//!   injection_weights)` where `hyper_input` is its *un-normalised* argument;
//!   `Qwen4MoeTextDecoderLayer.forward` then does
//!   `hidden_states = hyper_input + (out.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)`.
//!   So the residual is the raw state (including any PLE contribution added
//!   before `attn_hyper_connection`), and stream `j` receives `w_j · out`.
//! - **Inject weights are computed before the sublayer** from the same `n`, so
//!   they never see the sublayer's output.
//! - **Final mixer.** `hyper_connection_mixer = Qwen4MoeTextGatedResidual(config,
//!   use_combine=False)` returns only `mixed_input` (`u`), and
//!   `Qwen4MoeForCausalLM.forward` feeds it directly to `lm_head`: the text
//!   model has no other final norm.
//! - **Norm.** `hc_norm = Qwen4MoeTextRMSNorm(C·H, group_size=H,
//!   eps=rms_norm_eps)`: per-group `x · rsqrt(mean(x²) + eps) · (1 + weight)`,
//!   weight zero-initialised (identity), computed in fp32.
//!
//! Checkpoint tensors per instance: `hc_norm.weight` `[C·H]`,
//! `input_mix_weight_down.weight` `[r, C·H]`, `input_mix_weight_up.weight`
//! `[C·H, r]`, and (sublayer instances only) `block_inject_weight.weight`
//! `[C, C·H]`; all bias-free.

use tritium_spec::TernaryBackend;

use crate::error::NnError;
use crate::layers::Projection;
use crate::ops::rmsnorm_zero_centered;

/// One Qwen4 gated-residual (hyper-connection) instance.
///
/// Built with [`Qwen4HyperConnection::new`] for a sublayer (attention or MoE),
/// which carries the block-inject projection, or with
/// [`Qwen4HyperConnection::new_mixer`] for the final mixer before `lm_head`
/// (`use_combine=False` in the reference), which does not.
///
/// The three projections are [`Projection`]s, so a dense fp32
/// ([`Projection::Dense`]) weight can later be swapped for a quantized variant
/// without changing this layer.
#[allow(missing_debug_implementations)] // `Projection` is not `Debug`
pub struct Qwen4HyperConnection {
    hc_count: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
    /// `hc_norm.weight`, length `C·H`, zero-centred (`1 + w` scale).
    hc_norm: Vec<f32>,
    /// `input_mix_weight_down`: `C·H → r`.
    input_mix_down: Projection,
    /// `input_mix_weight_up`: `r → C·H`.
    input_mix_up: Projection,
    /// `block_inject_weight`: `C·H → C`; `None` for the final mixer.
    block_inject: Option<Projection>,
}

impl Qwen4HyperConnection {
    /// Build a sublayer hyper-connection (with block-inject weights).
    ///
    /// # Errors
    /// [`NnError::Shape`] when a dimension is zero, `hc_count < 2` (the
    /// reference rejects `hc_count <= 1`), or a weight disagrees with
    /// `(hc_count, hidden, lowrank)`; [`NnError::Backend`] on a non-finite norm
    /// weight or `eps`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        hc_norm: Vec<f32>,
        input_mix_down: Projection,
        input_mix_up: Projection,
        block_inject: Projection,
    ) -> Result<Self, NnError> {
        Self::build(
            hc_count,
            hidden,
            lowrank,
            eps,
            hc_norm,
            input_mix_down,
            input_mix_up,
            Some(block_inject),
        )
    }

    /// Build the final mixer (`hyper_connection_mixer`): no block-inject weights.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_mixer(
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        hc_norm: Vec<f32>,
        input_mix_down: Projection,
        input_mix_up: Projection,
    ) -> Result<Self, NnError> {
        Self::build(
            hc_count,
            hidden,
            lowrank,
            eps,
            hc_norm,
            input_mix_down,
            input_mix_up,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        hc_norm: Vec<f32>,
        input_mix_down: Projection,
        input_mix_up: Projection,
        block_inject: Option<Projection>,
    ) -> Result<Self, NnError> {
        if hc_count < 2 {
            return Err(NnError::Shape {
                expected: 2,
                got: hc_count,
            });
        }
        if hidden == 0 || lowrank == 0 {
            return Err(NnError::Shape {
                expected: 1,
                got: 0,
            });
        }
        let width = hc_count.checked_mul(hidden).ok_or(NnError::Shape {
            expected: usize::MAX,
            got: hc_count,
        })?;
        if hc_norm.len() != width {
            return Err(NnError::Shape {
                expected: width,
                got: hc_norm.len(),
            });
        }
        if !eps.is_finite() || eps < 0.0 || hc_norm.iter().any(|w| !w.is_finite()) {
            return Err(NnError::Backend(
                "hyper-connection hc_norm weight and eps must be finite".into(),
            ));
        }
        check_projection(&input_mix_down, lowrank, width)?;
        check_projection(&input_mix_up, width, lowrank)?;
        if let Some(inject) = &block_inject {
            check_projection(inject, hc_count, width)?;
        }
        Ok(Self {
            hc_count,
            hidden,
            lowrank,
            eps,
            hc_norm,
            input_mix_down,
            input_mix_up,
            block_inject,
        })
    }

    /// Number of residual streams `C`.
    #[must_use]
    pub const fn hc_count(&self) -> usize {
        self.hc_count
    }

    /// Per-stream hidden width `H`.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Low rank `r` of the input mixer.
    #[must_use]
    pub const fn lowrank(&self) -> usize {
        self.lowrank
    }

    /// State width `C·H`.
    #[must_use]
    pub const fn state_width(&self) -> usize {
        self.hc_count * self.hidden
    }

    /// Whether this instance carries block-inject weights (sublayer) or is the
    /// final mixer.
    #[must_use]
    pub const fn has_inject(&self) -> bool {
        self.block_inject.is_some()
    }

    /// Initialise the `hc_count`-stream state from token embeddings:
    /// `state[t] = [e_t, e_t, …, e_t]` (`embedding.repeat(1, 1, hc_count)` in
    /// `Qwen4MoeTextModel.forward`).
    ///
    /// `embedding` is `[m, hidden]`; `state` is `[m, hc_count·hidden]`, overwritten.
    ///
    /// # Errors
    /// [`NnError::Shape`] on a buffer-length mismatch or zero dimension.
    pub fn init_streams(
        hc_count: usize,
        hidden: usize,
        embedding: &[f32],
        m: usize,
        state: &mut [f32],
    ) -> Result<(), NnError> {
        if hc_count == 0 || hidden == 0 {
            return Err(NnError::Shape {
                expected: 1,
                got: 0,
            });
        }
        check_len(embedding.len(), m, hidden)?;
        check_len(state.len(), m, hc_count * hidden)?;
        for (src, dst) in embedding
            .chunks_exact(hidden)
            .zip(state.chunks_exact_mut(hc_count * hidden))
        {
            for stream in dst.chunks_exact_mut(hidden) {
                stream.copy_from_slice(src);
            }
        }
        Ok(())
    }

    /// The input mixer: from state `x` (`[m, C·H]`) write the sublayer input
    /// `u` (`[m, H]`) and, when `inject` is given, the per-stream inject weights
    /// `w` (`[m, C]`). `x` is not modified.
    ///
    /// # Errors
    /// [`NnError::Shape`] on a buffer mismatch, [`NnError::MissingConfig`] if
    /// `inject` is requested from the final mixer, or a projection error.
    pub fn mix(
        &self,
        backend: &dyn TernaryBackend,
        x: &[f32],
        m: usize,
        u: &mut [f32],
        inject: Option<&mut [f32]>,
    ) -> Result<(), NnError> {
        let (c, h, r) = (self.hc_count, self.hidden, self.lowrank);
        let width = c * h;
        check_len(x.len(), m, width)?;
        check_len(u.len(), m, h)?;

        // n = hc_norm(x), per H-wide group.
        let mut normed = vec![0.0f32; m * width];
        for (row_x, row_n) in x.chunks_exact(width).zip(normed.chunks_exact_mut(width)) {
            for ((gx, gn), gw) in row_x
                .chunks_exact(h)
                .zip(row_n.chunks_exact_mut(h))
                .zip(self.hc_norm.chunks_exact(h))
            {
                rmsnorm_zero_centered(gx, gw, self.eps, gn)?;
            }
        }

        // m = sigmoid(W_up · silu((W_down · n) / C)).
        let inv_c = 1.0 / c as f32;
        let mut low = vec![0.0f32; m * r];
        self.input_mix_down.forward(backend, &normed, m, &mut low)?;
        for v in &mut low {
            *v = silu(*v * inv_c);
        }
        let mut mix = vec![0.0f32; m * width];
        self.input_mix_up.forward(backend, &low, m, &mut mix)?;

        // u = mean_j(sigmoid(mix_j) ⊙ n_j).
        for ((row_mix, row_n), row_u) in mix
            .chunks_exact(width)
            .zip(normed.chunks_exact(width))
            .zip(u.chunks_exact_mut(h))
        {
            row_u.fill(0.0);
            for (g_mix, g_n) in row_mix.chunks_exact(h).zip(row_n.chunks_exact(h)) {
                for ((acc, &a), &b) in row_u.iter_mut().zip(g_mix).zip(g_n) {
                    *acc += sigmoid(a) * b;
                }
            }
            for acc in row_u.iter_mut() {
                *acc *= inv_c;
            }
        }

        if let Some(inject) = inject {
            let projection = self.block_inject.as_ref().ok_or_else(|| {
                NnError::MissingConfig(
                    "the final hyper-connection mixer has no block-inject weights".into(),
                )
            })?;
            check_len(inject.len(), m, c)?;
            // w = 2 · sigmoid((W_inj · n) / C).
            projection.forward(backend, &normed, m, inject)?;
            for v in inject.iter_mut() {
                *v = 2.0 * sigmoid(*v * inv_c);
            }
        }
        Ok(())
    }

    /// Residual update `x_j ← x_j + w_j · y` for every stream `j`, where `y`
    /// (`[m, H]`) is the sublayer output and `w` (`[m, C]`) the inject weights
    /// from [`Self::mix`].
    ///
    /// # Errors
    /// [`NnError::Shape`] on a buffer mismatch.
    pub fn inject(
        &self,
        x: &mut [f32],
        sublayer_out: &[f32],
        weights: &[f32],
        m: usize,
    ) -> Result<(), NnError> {
        let (c, h) = (self.hc_count, self.hidden);
        check_len(x.len(), m, c * h)?;
        check_len(sublayer_out.len(), m, h)?;
        check_len(weights.len(), m, c)?;
        for ((row_x, row_y), row_w) in x
            .chunks_exact_mut(c * h)
            .zip(sublayer_out.chunks_exact(h))
            .zip(weights.chunks_exact(c))
        {
            for (stream, &w) in row_x.chunks_exact_mut(h).zip(row_w) {
                for (xv, &yv) in stream.iter_mut().zip(row_y) {
                    *xv += yv * w;
                }
            }
        }
        Ok(())
    }

    /// One full sublayer step: mix `x` into `u`, run `sublayer(u, y)` (`[m, H]`
    /// in and out), then inject `y` back into every stream of `x`.
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] on the final mixer; otherwise propagates
    /// [`Self::mix`], the sublayer's and [`Self::inject`]'s errors.
    pub fn forward_sublayer<F>(
        &self,
        backend: &dyn TernaryBackend,
        x: &mut [f32],
        m: usize,
        sublayer: F,
    ) -> Result<(), NnError>
    where
        F: FnOnce(&[f32], &mut [f32]) -> Result<(), NnError>,
    {
        let mut u = vec![0.0f32; m * self.hidden];
        let mut w = vec![0.0f32; m * self.hc_count];
        self.mix(backend, x, m, &mut u, Some(&mut w))?;
        let mut y = vec![0.0f32; m * self.hidden];
        sublayer(&u, &mut y)?;
        self.inject(x, &y, &w, m)
    }

    /// The final mixer: collapse the state `x` (`[m, C·H]`) to the `lm_head`
    /// input `out` (`[m, H]`). No inject, no further norm.
    ///
    /// # Errors
    /// Propagates [`Self::mix`].
    pub fn final_mix(
        &self,
        backend: &dyn TernaryBackend,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), NnError> {
        self.mix(backend, x, m, out, None)
    }
}

#[inline]
fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

#[inline]
fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

fn check_len(got: usize, rows: usize, width: usize) -> Result<(), NnError> {
    let expected = rows.checked_mul(width).ok_or(NnError::Shape {
        expected: usize::MAX,
        got,
    })?;
    if got != expected {
        return Err(NnError::Shape { expected, got });
    }
    Ok(())
}

fn check_projection(projection: &Projection, n_out: usize, k_in: usize) -> Result<(), NnError> {
    if projection.n_out() != n_out {
        return Err(NnError::Shape {
            expected: n_out,
            got: projection.n_out(),
        });
    }
    if projection.k_in() != k_in {
        return Err(NnError::Shape {
            expected: k_in,
            got: projection.k_in(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tritium_cpu::CpuBackend;

    use super::Qwen4HyperConnection;
    use crate::layers::{DenseLinear, Projection};

    const C: usize = 4;
    const H: usize = 8;
    const R: usize = 6;
    const EPS: f32 = 1e-6;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
            // splitmix64 → uniform in [-1, 1).
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    struct Weights {
        norm: Vec<f32>,
        down: Vec<f32>,
        up: Vec<f32>,
        inject: Vec<f32>,
    }

    fn weights(rng: &mut Rng) -> Weights {
        Weights {
            norm: rng.vec(C * H, 0.5),
            down: rng.vec(R * C * H, 0.6),
            up: rng.vec(C * H * R, 0.8),
            inject: rng.vec(C * C * H, 0.6),
        }
    }

    fn dense(w: &[f32], n_out: usize, k_in: usize) -> Projection {
        Projection::Dense(DenseLinear::new_exact(w.to_vec(), n_out, k_in).unwrap())
    }

    fn layer(w: &Weights, inject: bool) -> Qwen4HyperConnection {
        let down = dense(&w.down, R, C * H);
        let up = dense(&w.up, C * H, R);
        if inject {
            Qwen4HyperConnection::new(
                C,
                H,
                R,
                EPS,
                w.norm.clone(),
                down,
                up,
                dense(&w.inject, C, C * H),
            )
            .unwrap()
        } else {
            Qwen4HyperConnection::new_mixer(C, H, R, EPS, w.norm.clone(), down, up).unwrap()
        }
    }

    fn matvec(w: &[f32], n_out: usize, k_in: usize, x: &[f64]) -> Vec<f64> {
        (0..n_out)
            .map(|n| (0..k_in).map(|k| f64::from(w[n * k_in + k]) * x[k]).sum())
            .collect()
    }

    fn sigmoid(z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    /// Naive f64 `Qwen4MoeTextGatedResidual.forward` for one token:
    /// returns `(u, inject_weights)`.
    fn naive_mix(w: &Weights, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let mut n = vec![0.0f64; C * H];
        for j in 0..C {
            let g = &x[j * H..(j + 1) * H];
            let ms = g.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / H as f64;
            let inv = 1.0 / (ms + f64::from(EPS)).sqrt();
            for i in 0..H {
                n[j * H + i] = f64::from(g[i]) * inv * (1.0 + f64::from(w.norm[j * H + i]));
            }
        }
        let low: Vec<f64> = matvec(&w.down, R, C * H, &n)
            .into_iter()
            .map(|v| {
                let z = v / C as f64;
                z * sigmoid(z)
            })
            .collect();
        let mix: Vec<f64> = matvec(&w.up, C * H, R, &low)
            .into_iter()
            .map(sigmoid)
            .collect();
        let mut u = vec![0.0f64; H];
        for j in 0..C {
            for i in 0..H {
                u[i] += mix[j * H + i] * n[j * H + i];
            }
        }
        for v in &mut u {
            *v /= C as f64;
        }
        let inj = matvec(&w.inject, C, C * H, &n)
            .into_iter()
            .map(|v| 2.0 * sigmoid(v / C as f64))
            .collect();
        (u, inj)
    }

    fn rel_err(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let num: f64 = got
            .iter()
            .zip(want)
            .map(|(&a, &b)| (f64::from(a) - b).powi(2))
            .sum();
        let den: f64 = want.iter().map(|b| b * b).sum();
        (num / den).sqrt()
    }

    #[test]
    fn stream_init_repeats_embedding_into_every_stream() {
        let mut rng = Rng(7);
        let m = 3;
        let emb = rng.vec(m * H, 1.0);
        let mut state = vec![f32::NAN; m * C * H];
        Qwen4HyperConnection::init_streams(C, H, &emb, m, &mut state).unwrap();
        for t in 0..m {
            for j in 0..C {
                let start = t * C * H + j * H;
                assert_eq!(&state[start..start + H], &emb[t * H..(t + 1) * H]);
            }
        }
        let mut short = vec![0.0; m * C * H - 1];
        assert!(Qwen4HyperConnection::init_streams(C, H, &emb, m, &mut short).is_err());
    }

    #[test]
    fn sublayer_update_matches_naive_f64() {
        let mut rng = Rng(11);
        let w = weights(&mut rng);
        let hc = layer(&w, true);
        let m = 3;
        // Streams deliberately differ so the mix is not a trivial average.
        let x0 = rng.vec(m * C * H, 1.5);
        let sub_w = rng.vec(H * H, 0.4);
        let sub = DenseLinear::new_exact(sub_w.clone(), H, H).unwrap();
        let backend = CpuBackend::new();

        // u and w alone.
        let mut u = vec![0.0f32; m * H];
        let mut inj = vec![0.0f32; m * C];
        hc.mix(&backend, &x0, m, &mut u, Some(&mut inj)).unwrap();

        let mut x = x0.clone();
        hc.forward_sublayer(&backend, &mut x, m, |input, out| sub.forward(input, m, out))
            .unwrap();

        for t in 0..m {
            let xt = &x0[t * C * H..(t + 1) * C * H];
            let (nu, nw) = naive_mix(&w, xt);
            assert!(rel_err(&u[t * H..(t + 1) * H], &nu) <= 1e-6);
            assert!(rel_err(&inj[t * C..(t + 1) * C], &nw) <= 1e-6);
            // x_j + w_j · sublayer(u), with the residual on the raw state.
            let y = matvec(&sub_w, H, H, &nu);
            let want: Vec<f64> = (0..C * H)
                .map(|idx| f64::from(xt[idx]) + nw[idx / H] * y[idx % H])
                .collect();
            assert!(rel_err(&x[t * C * H..(t + 1) * C * H], &want) <= 1e-6);
            // The update is a real change, not a no-op.
            assert!(rel_err(xt, &want) > 1e-3);
        }
    }

    #[test]
    fn final_mixer_matches_naive_f64_and_has_no_inject() {
        let mut rng = Rng(23);
        let w = weights(&mut rng);
        let mixer = layer(&w, false);
        assert!(!mixer.has_inject());
        let m = 2;
        let x = rng.vec(m * C * H, 2.0);
        let backend = CpuBackend::new();
        let mut out = vec![0.0f32; m * H];
        mixer.final_mix(&backend, &x, m, &mut out).unwrap();
        for t in 0..m {
            let (nu, _) = naive_mix(&w, &x[t * C * H..(t + 1) * C * H]);
            assert!(rel_err(&out[t * H..(t + 1) * H], &nu) <= 1e-6);
        }
        let mut inj = vec![0.0f32; m * C];
        assert!(
            mixer
                .mix(&backend, &x, m, &mut out, Some(&mut inj))
                .is_err()
        );
        let mut state = x.clone();
        assert!(
            mixer
                .forward_sublayer(&backend, &mut state, m, |_, _| Ok(()))
                .is_err()
        );
    }

    #[test]
    fn constructor_rejects_bad_geometry() {
        let mut rng = Rng(3);
        let w = weights(&mut rng);
        let ok = |c, h, r| {
            Qwen4HyperConnection::new_mixer(
                c,
                h,
                r,
                EPS,
                w.norm.clone(),
                dense(&w.down, R, C * H),
                dense(&w.up, C * H, R),
            )
            .is_ok()
        };
        assert!(ok(C, H, R));
        assert!(!ok(1, C * H, R));
        assert!(!ok(C, H, R + 1));
        // Same C·H product but different stream split is accepted by shape alone;
        // the norm groups simply follow the declared hidden width.
        assert!(ok(2, 2 * H, R));
        assert!(!ok(C, H + 1, R));
    }
}
