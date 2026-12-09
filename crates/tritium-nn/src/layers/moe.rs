//! Qwen4 sparse MoE block: softmax router, top-k routed SwiGLU experts, and a
//! sigmoid-gated shared expert.
//!
//! # Reference
//!
//! `transformers` commit 6259c23, `models/qwen4_moe/modeling_qwen4_moe.py`:
//! `Qwen4MoeTextTopKRouter`, `Qwen4MoeTextExperts`, `Qwen4MoeTextMLP`,
//! `Qwen4MoeTextSparseMoeBlock`. For each token `x` (length `H`):
//!
//! ```text
//! logits = W_router · x                         // W_router: E×H (`mlp.gate.weight`)
//! p      = softmax(logits) in fp32 over all E experts
//! (v, e) = topk(p, k)                           // by probability, descending
//! v      = v / Σ v                              // iff norm_topk_prob
//! out    = Σ_k v_k · down_{e_k}(silu(gate_{e_k} x) ⊙ up_{e_k} x)
//!        + sigmoid(w_sg · x) · shared(x)        // w_sg: 1×H (`mlp.shared_expert_gate.weight`)
//! ```
//!
//! `norm_topk_prob`: `Qwen4MoeTextConfig.norm_topk_prob` defaults to `True`
//! (`configuration_qwen4_moe.py`) and the checkpoint `config.json` does not
//! override it, so the effective value is `true`.
//!
//! Expert storage (`Qwen4MoeTextExperts`): `gate_up_proj` is `(E, 2·I, H)` and
//! is split with `.chunk(2, dim=-1)` *after* the projection, so output rows
//! `0..I` are the gate and rows `I..2·I` the up projection; `down_proj` is
//! `(E, H, I)`. Both are applied as `F.linear` (row-major `[out, in]`), the same
//! orientation as [`DenseLinear`].
//!
//! Precision note: the reference computes the router linear in the model dtype,
//! softmax/top-k/renormalisation in fp32, then casts the routing weights back
//! to the model dtype (bf16 for the checkpoint) before the weighted sum. This
//! implementation keeps logits, probabilities and weights in f32 throughout.
//!
//! Accumulation order: the reference loops over hit experts in ascending index
//! order and `index_add_`s each expert's weighted output into the result; the
//! shared expert is added last. [`Qwen4SparseMoe::forward`] uses the same order.

use tritium_spec::TernaryBackend;

use crate::error::NnError;
use crate::layers::{DenseLinear, Projection, SwiGluMlp};

/// Storage for a layer's routed experts.
///
/// The MoE block only asks a store to run one expert over a gathered batch of
/// token rows, so an implementation can keep experts in any encoding (dense
/// f32, mmap'd Q8_0, SALT V2 bytes, device-resident) and touch only the experts
/// that were actually selected.
pub trait ExpertStore {
    /// Number of routed experts `E`.
    fn num_experts(&self) -> usize;
    /// Model hidden width `H` (expert input and output width).
    fn hidden(&self) -> usize;
    /// Expert intermediate width `I` (`moe_intermediate_size`).
    fn intermediate(&self) -> usize;
    /// Run expert `expert` on `m` token rows: `out = down(silu(gate x) ⊙ up x)`.
    /// `x` and `out` are `[m, H]`; `out` is overwritten.
    ///
    /// # Errors
    /// [`NnError::Shape`] for an out-of-range expert or mismatched buffers, or
    /// the underlying projection's error.
    fn run_expert(
        &self,
        backend: &dyn TernaryBackend,
        expert: usize,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), NnError>;
}

impl<T: ExpertStore + ?Sized> ExpertStore for Box<T> {
    fn num_experts(&self) -> usize {
        (**self).num_experts()
    }

    fn hidden(&self) -> usize {
        (**self).hidden()
    }

    fn intermediate(&self) -> usize {
        (**self).intermediate()
    }

    fn run_expert(
        &self,
        backend: &dyn TernaryBackend,
        expert: usize,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), NnError> {
        (**self).run_expert(backend, expert, x, m, out)
    }
}

/// Routed experts held as one [`SwiGluMlp`] per expert, each built from
/// [`Projection`]s (dense f32 today via [`Self::from_dense_f32`]).
#[allow(missing_debug_implementations)] // `SwiGluMlp` is not `Debug`
pub struct SwiGluExpertStore {
    hidden: usize,
    intermediate: usize,
    experts: Vec<SwiGluMlp>,
}

impl SwiGluExpertStore {
    /// Bind already-built experts. All must share one `H → I → H` geometry.
    ///
    /// # Errors
    /// [`NnError::Shape`] for an empty list or mismatched expert geometry.
    pub fn new(experts: Vec<SwiGluMlp>) -> Result<Self, NnError> {
        let first = experts.first().ok_or(NnError::Shape {
            expected: 1,
            got: 0,
        })?;
        let hidden = first.gate.k_in();
        let intermediate = first.gate.n_out();
        for expert in &experts {
            expert.activation_mode()?;
            if expert.gate.k_in() != hidden {
                return Err(NnError::Shape {
                    expected: hidden,
                    got: expert.gate.k_in(),
                });
            }
            if expert.gate.n_out() != intermediate {
                return Err(NnError::Shape {
                    expected: intermediate,
                    got: expert.gate.n_out(),
                });
            }
        }
        Ok(Self {
            hidden,
            intermediate,
            experts,
        })
    }

    /// Build exact-f32 experts from the checkpoint layout:
    /// `gate_up` is `(E, 2·I, H)` row-major with gate rows `0..I` then up rows
    /// `I..2·I` per expert (`Qwen4MoeTextExperts`' `.chunk(2, dim=-1)`), and
    /// `down` is `(E, H, I)` row-major.
    ///
    /// # Errors
    /// [`NnError::Shape`] on a zero dimension or a buffer-length mismatch;
    /// [`NnError::Backend`] on non-finite weights.
    pub fn from_dense_f32(
        gate_up: &[f32],
        down: &[f32],
        num_experts: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self, NnError> {
        if num_experts == 0 || hidden == 0 || intermediate == 0 {
            return Err(NnError::Shape {
                expected: 1,
                got: 0,
            });
        }
        let block = checked_mul(intermediate, hidden, gate_up.len())?;
        check_len(gate_up.len(), num_experts, 2 * block)?;
        check_len(down.len(), num_experts, block)?;
        let mut experts = Vec::with_capacity(num_experts);
        for (gu, d) in gate_up
            .chunks_exact(2 * block)
            .zip(down.chunks_exact(block))
        {
            let (gate, up) = gu.split_at(block);
            let dense = |w: &[f32], n_out, k_in| {
                DenseLinear::new_exact(w.to_vec(), n_out, k_in).map(Projection::Dense)
            };
            experts.push(SwiGluMlp::new(
                dense(gate, intermediate, hidden)?,
                dense(up, intermediate, hidden)?,
                dense(d, hidden, intermediate)?,
            )?);
        }
        Self::new(experts)
    }

    /// One expert's projections, for inspection or re-encoding.
    #[must_use]
    pub fn expert(&self, expert: usize) -> Option<&SwiGluMlp> {
        self.experts.get(expert)
    }
}

impl ExpertStore for SwiGluExpertStore {
    fn num_experts(&self) -> usize {
        self.experts.len()
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn intermediate(&self) -> usize {
        self.intermediate
    }

    fn run_expert(
        &self,
        backend: &dyn TernaryBackend,
        expert: usize,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), NnError> {
        let mlp = self.experts.get(expert).ok_or(NnError::Shape {
            expected: self.experts.len(),
            got: expert,
        })?;
        mlp.forward(backend, x, m, out)
    }
}

/// Per-token routing decision: `top_k` `(expert, weight)` pairs per token,
/// in descending-probability order.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRouting {
    /// Experts selected per token, `[m, top_k]`.
    pub experts: Vec<usize>,
    /// Routing weights matching [`Self::experts`], `[m, top_k]`.
    pub weights: Vec<f32>,
    /// Experts per token `k`.
    pub top_k: usize,
}

/// The Qwen4 top-k softmax router (`Qwen4MoeTextTopKRouter`).
#[allow(missing_debug_implementations)] // `Projection` is not `Debug`
pub struct Qwen4MoeRouter {
    weight: Projection,
    top_k: usize,
    norm_topk_prob: bool,
}

impl Qwen4MoeRouter {
    /// Bind the router weight (`mlp.gate.weight`, `E × H`).
    ///
    /// # Errors
    /// [`NnError::Shape`] when `top_k` is zero or exceeds the expert count.
    pub fn new(weight: Projection, top_k: usize, norm_topk_prob: bool) -> Result<Self, NnError> {
        if top_k == 0 || top_k > weight.n_out() || weight.k_in() == 0 {
            return Err(NnError::Shape {
                expected: weight.n_out(),
                got: top_k,
            });
        }
        Ok(Self {
            weight,
            top_k,
            norm_topk_prob,
        })
    }

    /// Number of experts `E`.
    #[must_use]
    pub fn num_experts(&self) -> usize {
        self.weight.n_out()
    }

    /// Hidden width `H`.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.weight.k_in()
    }

    /// Experts per token `k`.
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    /// Route `m` tokens (`x` is `[m, H]`).
    ///
    /// Selection is `torch.topk(softmax(logits, dtype=float), k)`: experts are
    /// ranked by f32 probability, descending. **Tie-breaking:** equal
    /// probabilities are ordered by ascending expert index. `torch.topk` does
    /// not document an order among equal values (CPU and CUDA kernels differ);
    /// lowest-index-first is what a stable sort yields and is deterministic.
    /// An exact tie needs bit-identical probabilities, and tied experts receive
    /// identical weights, so the choice only changes the result when a tie
    /// straddles the k-th position.
    ///
    /// # Errors
    /// [`NnError::Shape`] on a buffer mismatch; [`NnError::Backend`] when a
    /// router logit is non-finite (the reference would propagate NaN).
    pub fn route(
        &self,
        backend: &dyn TernaryBackend,
        x: &[f32],
        m: usize,
    ) -> Result<MoeRouting, NnError> {
        let e = self.num_experts();
        let k = self.top_k;
        check_len(x.len(), m, self.hidden())?;
        let mut logits = vec![0.0f32; checked_mul(m, e, x.len())?];
        self.weight.forward(backend, x, m, &mut logits)?;

        let mut experts = Vec::with_capacity(m * k);
        let mut weights = Vec::with_capacity(m * k);
        let mut order: Vec<usize> = Vec::with_capacity(e);
        for row in logits.chunks_exact_mut(e) {
            if row.iter().any(|v| !v.is_finite()) {
                return Err(NnError::Backend("non-finite MoE router logit".into()));
            }
            // softmax in f32 (max-subtracted).
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            for v in row.iter_mut() {
                *v /= sum;
            }

            order.clear();
            order.extend(0..e);
            // Descending probability, ascending index on ties (stable sort).
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let chosen = &order[..k];
            let norm = if self.norm_topk_prob {
                chosen.iter().map(|&i| row[i]).sum::<f32>()
            } else {
                1.0
            };
            for &i in chosen {
                experts.push(i);
                weights.push(row[i] / norm);
            }
        }
        Ok(MoeRouting {
            experts,
            weights,
            top_k: k,
        })
    }
}

/// The Qwen4 sparse MoE block (`Qwen4MoeTextSparseMoeBlock`).
#[allow(missing_debug_implementations)] // projections are not `Debug`
pub struct Qwen4SparseMoe<S: ExpertStore = SwiGluExpertStore> {
    router: Qwen4MoeRouter,
    experts: S,
    shared_expert: SwiGluMlp,
    shared_expert_gate: Projection,
}

impl<S: ExpertStore> Qwen4SparseMoe<S> {
    /// Bind the router, routed experts, shared expert
    /// (`mlp.shared_expert.{gate,up,down}_proj`) and its gate
    /// (`mlp.shared_expert_gate.weight`, `1 × H`).
    ///
    /// # Errors
    /// [`NnError::Shape`] when the parts disagree on `H` or `E`.
    pub fn new(
        router: Qwen4MoeRouter,
        experts: S,
        shared_expert: SwiGluMlp,
        shared_expert_gate: Projection,
    ) -> Result<Self, NnError> {
        let hidden = router.hidden();
        shared_expert.activation_mode()?;
        for got in [
            experts.hidden(),
            shared_expert.gate.k_in(),
            shared_expert_gate.k_in(),
        ] {
            if got != hidden {
                return Err(NnError::Shape {
                    expected: hidden,
                    got,
                });
            }
        }
        if experts.num_experts() != router.num_experts() {
            return Err(NnError::Shape {
                expected: router.num_experts(),
                got: experts.num_experts(),
            });
        }
        if shared_expert_gate.n_out() != 1 {
            return Err(NnError::Shape {
                expected: 1,
                got: shared_expert_gate.n_out(),
            });
        }
        Ok(Self {
            router,
            experts,
            shared_expert,
            shared_expert_gate,
        })
    }

    /// The router.
    #[must_use]
    pub const fn router(&self) -> &Qwen4MoeRouter {
        &self.router
    }

    /// The routed-expert store.
    #[must_use]
    pub const fn experts(&self) -> &S {
        &self.experts
    }

    /// Forward over `m` tokens; `x` and `out` are `[m, H]`, `out` overwritten.
    /// Only the experts selected by at least one token are run.
    ///
    /// # Errors
    /// [`NnError::Shape`] on a buffer mismatch, or a router/expert error.
    pub fn forward(
        &self,
        backend: &dyn TernaryBackend,
        x: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), NnError> {
        let h = self.router.hidden();
        check_len(x.len(), m, h)?;
        check_len(out.len(), m, h)?;
        let routing = self.router.route(backend, x, m)?;
        let k = routing.top_k;
        out.fill(0.0);

        // Group (token, weight) by expert; visit experts in ascending order.
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.experts.num_experts()];
        for (slot, (&expert, &weight)) in routing.experts.iter().zip(&routing.weights).enumerate() {
            by_expert[expert].push((slot / k, weight));
        }
        let mut gathered = Vec::new();
        let mut expert_out = Vec::new();
        for (expert, tokens) in by_expert.iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            gathered.clear();
            for &(token, _) in tokens {
                gathered.extend_from_slice(&x[token * h..(token + 1) * h]);
            }
            expert_out.clear();
            expert_out.resize(tokens.len() * h, 0.0);
            self.experts
                .run_expert(backend, expert, &gathered, tokens.len(), &mut expert_out)?;
            for (&(token, weight), row) in tokens.iter().zip(expert_out.chunks_exact(h)) {
                for (o, &v) in out[token * h..(token + 1) * h].iter_mut().zip(row) {
                    *o += v * weight;
                }
            }
        }

        // + sigmoid(shared_expert_gate(x)) · shared_expert(x).
        let mut shared = vec![0.0f32; m * h];
        self.shared_expert.forward(backend, x, m, &mut shared)?;
        let mut gate = vec![0.0f32; m];
        self.shared_expert_gate.forward(backend, x, m, &mut gate)?;
        for ((row_out, row_shared), &g) in out
            .chunks_exact_mut(h)
            .zip(shared.chunks_exact(h))
            .zip(&gate)
        {
            let s = 1.0 / (1.0 + (-g).exp());
            for (o, &v) in row_out.iter_mut().zip(row_shared) {
                *o += s * v;
            }
        }
        Ok(())
    }
}

fn checked_mul(a: usize, b: usize, got: usize) -> Result<usize, NnError> {
    a.checked_mul(b).ok_or(NnError::Shape {
        expected: usize::MAX,
        got,
    })
}

fn check_len(got: usize, rows: usize, width: usize) -> Result<(), NnError> {
    let expected = checked_mul(rows, width, got)?;
    if got != expected {
        return Err(NnError::Shape { expected, got });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tritium_cpu::CpuBackend;

    use super::{ExpertStore, Qwen4MoeRouter, Qwen4SparseMoe, SwiGluExpertStore};
    use crate::layers::{DenseLinear, Projection, SwiGluMlp};

    const E: usize = 8;
    const H: usize = 6;
    const I: usize = 5;
    const S: usize = 4;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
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

    fn dense(w: &[f32], n_out: usize, k_in: usize) -> Projection {
        Projection::Dense(DenseLinear::new_exact(w.to_vec(), n_out, k_in).unwrap())
    }

    fn matvec(w: &[f32], n_out: usize, k_in: usize, x: &[f64]) -> Vec<f64> {
        (0..n_out)
            .map(|n| (0..k_in).map(|k| f64::from(w[n * k_in + k]) * x[k]).sum())
            .collect()
    }

    fn sigmoid(z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    /// Naive f64 SwiGLU: `down(silu(gate x) ⊙ up x)`.
    fn naive_swiglu(gate: &[f32], up: &[f32], down: &[f32], i: usize, x: &[f64]) -> Vec<f64> {
        let g = matvec(gate, i, H, x);
        let u = matvec(up, i, H, x);
        let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g * sigmoid(*g) * u).collect();
        matvec(down, H, i, &a)
    }

    /// Naive f64 router: `(experts, weights)` per token.
    fn naive_route(router: &[f32], k: usize, norm: bool, x: &[f64]) -> (Vec<usize>, Vec<f64>) {
        let logits = matvec(router, E, H, x);
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|e| e / sum).collect();
        let mut order: Vec<usize> = (0..E).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
        let chosen = order[..k].to_vec();
        let denom = if norm {
            chosen.iter().map(|&e| probs[e]).sum()
        } else {
            1.0
        };
        let weights = chosen.iter().map(|&e| probs[e] / denom).collect();
        (chosen, weights)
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

    fn to_f64(x: &[f32]) -> Vec<f64> {
        x.iter().map(|&v| f64::from(v)).collect()
    }

    struct Weights {
        router: Vec<f32>,
        gate_up: Vec<f32>,
        down: Vec<f32>,
        shared_gate: Vec<f32>,
        shared_up: Vec<f32>,
        shared_down: Vec<f32>,
        shared_expert_gate: Vec<f32>,
    }

    fn weights(rng: &mut Rng) -> Weights {
        Weights {
            router: rng.vec(E * H, 2.0),
            gate_up: rng.vec(E * 2 * I * H, 0.7),
            down: rng.vec(E * H * I, 0.7),
            shared_gate: rng.vec(S * H, 0.7),
            shared_up: rng.vec(S * H, 0.7),
            shared_down: rng.vec(H * S, 0.7),
            shared_expert_gate: rng.vec(H, 1.0),
        }
    }

    fn block(w: &Weights, k: usize, norm: bool) -> Qwen4SparseMoe {
        let router = Qwen4MoeRouter::new(dense(&w.router, E, H), k, norm).unwrap();
        let experts = SwiGluExpertStore::from_dense_f32(&w.gate_up, &w.down, E, H, I).unwrap();
        let shared = SwiGluMlp::new(
            dense(&w.shared_gate, S, H),
            dense(&w.shared_up, S, H),
            dense(&w.shared_down, H, S),
        )
        .unwrap();
        Qwen4SparseMoe::new(router, experts, shared, dense(&w.shared_expert_gate, 1, H)).unwrap()
    }

    /// Naive f64 routed-expert sum (no shared expert) for one token.
    fn naive_routed(w: &Weights, k: usize, norm: bool, x: &[f64]) -> Vec<f64> {
        let (experts, weights) = naive_route(&w.router, k, norm, x);
        let mut out = vec![0.0f64; H];
        for (&e, &rw) in experts.iter().zip(&weights) {
            let gu = &w.gate_up[e * 2 * I * H..(e + 1) * 2 * I * H];
            let (gate, up) = gu.split_at(I * H);
            let d = &w.down[e * H * I..(e + 1) * H * I];
            for (o, v) in out.iter_mut().zip(naive_swiglu(gate, up, d, I, x)) {
                *o += rw * v;
            }
        }
        out
    }

    /// Naive f64 `Qwen4MoeTextSparseMoeBlock.forward` for one token.
    fn naive_block(w: &Weights, k: usize, norm: bool, x: &[f64]) -> Vec<f64> {
        let mut out = naive_routed(w, k, norm, x);
        let shared = naive_swiglu(&w.shared_gate, &w.shared_up, &w.shared_down, S, x);
        let s = sigmoid(matvec(&w.shared_expert_gate, 1, H, x)[0]);
        for (o, v) in out.iter_mut().zip(shared) {
            *o += s * v;
        }
        out
    }

    #[test]
    fn router_top_k_and_renormalisation_match_naive_f64() {
        let mut rng = Rng(5);
        let router_w = rng.vec(E * H, 2.0);
        let m = 4;
        let x = rng.vec(m * H, 1.0);
        let backend = CpuBackend::new();
        for norm in [true, false] {
            let router = Qwen4MoeRouter::new(dense(&router_w, E, H), 3, norm).unwrap();
            let routing = router.route(&backend, &x, m).unwrap();
            assert_eq!(routing.top_k, 3);
            for t in 0..m {
                let (ne, nw) = naive_route(&router_w, 3, norm, &to_f64(&x[t * H..(t + 1) * H]));
                assert_eq!(&routing.experts[t * 3..(t + 1) * 3], ne.as_slice());
                let got = &routing.weights[t * 3..(t + 1) * 3];
                assert!(rel_err(got, &nw) <= 1e-6);
                // Descending order.
                assert!(got[0] >= got[1] && got[1] >= got[2]);
                let sum: f32 = got.iter().sum();
                if norm {
                    assert!((sum - 1.0).abs() <= 1e-6);
                } else {
                    assert!(sum < 1.0);
                }
            }
        }
    }

    #[test]
    fn router_breaks_exact_ties_by_lowest_expert_index() {
        // Experts 5 and 2 have identical rows (the largest logit); 0 is next.
        let mut router_w = vec![0.0f32; 6 * 2];
        router_w[5 * 2] = 3.0;
        router_w[2 * 2] = 3.0;
        router_w[0] = 1.0;
        let x = [1.0f32, 0.0];
        let backend = CpuBackend::new();
        let route = |k| {
            Qwen4MoeRouter::new(dense(&router_w, 6, 2), k, true)
                .unwrap()
                .route(&backend, &x, 1)
                .unwrap()
        };
        assert_eq!(route(1).experts, vec![2]);
        let r2 = route(2);
        assert_eq!(r2.experts, vec![2, 5]);
        assert_eq!(r2.weights[0], r2.weights[1]);
        assert_eq!(route(3).experts, vec![2, 5, 0]);
        // Experts 1, 3, 4 tie at logit 0: ascending index again.
        assert_eq!(route(6).experts, vec![2, 5, 0, 1, 3, 4]);
    }

    #[test]
    fn router_rejects_non_finite_logits_and_bad_k() {
        let backend = CpuBackend::new();
        let router = Qwen4MoeRouter::new(dense(&[1.0, 0.0, 0.0, 1.0], 2, 2), 1, true).unwrap();
        assert!(router.route(&backend, &[f32::NAN, 0.0], 1).is_err());
        assert!(Qwen4MoeRouter::new(dense(&[1.0, 0.0, 0.0, 1.0], 2, 2), 3, true).is_err());
        assert!(Qwen4MoeRouter::new(dense(&[1.0, 0.0, 0.0, 1.0], 2, 2), 0, true).is_err());
    }

    #[test]
    fn gate_up_split_is_gate_rows_first_then_up_rows() {
        let mut rng = Rng(17);
        let w = weights(&mut rng);
        let store = SwiGluExpertStore::from_dense_f32(&w.gate_up, &w.down, E, H, I).unwrap();
        assert_eq!(
            (store.num_experts(), store.hidden(), store.intermediate()),
            (E, H, I)
        );
        let backend = CpuBackend::new();
        let m = 2;
        let x = rng.vec(m * H, 1.0);
        for e in [0, 3, E - 1] {
            let mut out = vec![0.0f32; m * H];
            store.run_expert(&backend, e, &x, m, &mut out).unwrap();
            let gu = &w.gate_up[e * 2 * I * H..(e + 1) * 2 * I * H];
            let d = &w.down[e * H * I..(e + 1) * H * I];
            for t in 0..m {
                let xt = to_f64(&x[t * H..(t + 1) * H]);
                let right = naive_swiglu(&gu[..I * H], &gu[I * H..], d, I, &xt);
                let swapped = naive_swiglu(&gu[I * H..], &gu[..I * H], d, I, &xt);
                let got = &out[t * H..(t + 1) * H];
                assert!(rel_err(got, &right) <= 1e-6);
                assert!(rel_err(got, &swapped) > 1e-2);
            }
        }
        let mut out = vec![0.0f32; m * H];
        assert!(store.run_expert(&backend, E, &x, m, &mut out).is_err());
        assert!(SwiGluExpertStore::from_dense_f32(&w.gate_up[1..], &w.down, E, H, I).is_err());
    }

    #[test]
    fn shared_expert_is_sigmoid_gated() {
        let mut rng = Rng(29);
        let mut w = weights(&mut rng);
        let m = 2;
        let x = rng.vec(m * H, 1.0);
        let backend = CpuBackend::new();

        // Zero gate weight → sigmoid(0) = 0.5 exactly on the shared branch.
        w.shared_expert_gate = vec![0.0; H];
        let with_shared = block(&w, 2, true);
        let mut out_half = vec![0.0f32; m * H];
        with_shared.forward(&backend, &x, m, &mut out_half).unwrap();
        // Very negative gate → shared branch suppressed to ~0.
        w.shared_expert_gate = vec![0.0; H];
        w.shared_expert_gate[0] = -1.0e4;
        let x_pos: Vec<f32> = x.iter().map(|v| v.abs() + 0.1).collect();
        let mut out_off = vec![0.0f32; m * H];
        block(&w, 2, true)
            .forward(&backend, &x_pos, m, &mut out_off)
            .unwrap();

        for t in 0..m {
            let xt = to_f64(&x[t * H..(t + 1) * H]);
            let routed = naive_routed(&w, 2, true, &xt);
            let shared = naive_swiglu(&w.shared_gate, &w.shared_up, &w.shared_down, S, &xt);
            assert!(shared.iter().any(|v| v.abs() > 1e-3));
            let want: Vec<f64> = routed
                .iter()
                .zip(&shared)
                .map(|(r, s)| r + 0.5 * s)
                .collect();
            assert!(rel_err(&out_half[t * H..(t + 1) * H], &want) <= 1e-6);

            // sigmoid(-1e4 · x₀) underflows to 0: only the routed experts remain.
            let xp = to_f64(&x_pos[t * H..(t + 1) * H]);
            let routed_only = naive_routed(&w, 2, true, &xp);
            assert!(rel_err(&out_off[t * H..(t + 1) * H], &routed_only) <= 1e-6);
            assert!(rel_err(&out_off[t * H..(t + 1) * H], &naive_block(&w, 2, true, &xp)) <= 1e-6);
        }
    }

    #[test]
    fn batch_routed_to_different_experts_matches_naive_f64() {
        let mut rng = Rng(41);
        let w = weights(&mut rng);
        let m = 7;
        let k = 2;
        let x = rng.vec(m * H, 1.0);
        let backend = CpuBackend::new();
        let moe = block(&w, k, true);
        let mut out = vec![0.0f32; m * H];
        moe.forward(&backend, &x, m, &mut out).unwrap();

        let routing = moe.router().route(&backend, &x, m).unwrap();
        let mut used: Vec<usize> = routing.experts.clone();
        used.sort_unstable();
        used.dedup();
        assert!(
            used.len() > k + 1,
            "tokens should spread over experts: {used:?}"
        );
        let firsts: Vec<usize> = routing.experts.chunks(k).map(|c| c[0]).collect();
        assert!(firsts.iter().any(|&e| e != firsts[0]));

        for t in 0..m {
            let want = naive_block(&w, k, true, &to_f64(&x[t * H..(t + 1) * H]));
            assert!(rel_err(&out[t * H..(t + 1) * H], &want) <= 1e-6);
        }

        // Per-token results do not depend on batch composition.
        let mut single = vec![0.0f32; H];
        moe.forward(&backend, &x[3 * H..4 * H], 1, &mut single)
            .unwrap();
        assert!(rel_err(&single, &to_f64(&out[3 * H..4 * H])) <= 1e-6);

        // norm_topk_prob = false path through the whole block.
        let raw = block(&w, k, false);
        raw.forward(&backend, &x, m, &mut out).unwrap();
        for t in 0..m {
            let want = naive_block(&w, k, false, &to_f64(&x[t * H..(t + 1) * H]));
            assert!(rel_err(&out[t * H..(t + 1) * H], &want) <= 1e-6);
        }
    }
}
