//! Qwen4 QSA (`indexed_attention`) token indexer: the host reference.
//!
//! The checkpoint's `full_attention` layers are QSA layers
//! (`Qwen4MoeTextQSAIndexer` in transformers commit 6259c23). For every query the
//! indexer picks which cached tokens the gated attention may read; the attention
//! itself is the ordinary softmax over those tokens
//! ([`Qwen35FullAttention::forward_selected`](super::Qwen35FullAttention::forward_selected)).
//!
//! ```text
//! qk          = index_qk_proj(u)                   // [(heads + 1) * d], bias-free
//! q_h         = rope(rmsnorm_1p(q_h, q_layernorm), position)       per head h
//! k_t         = the last d lanes of qk                              (raw, not normed)
//! block b     = tokens [b r, b r + r)              // r = compress_ratio
//! key_b       = rope(rmsnorm_1p(mean_t k_t, k_layernorm), position of token b r)
//! score(q, b) = sum_h relu(q_h . key_b) / sqrt(d)
//! ```
//!
//! Query token `n` (0-based) sees the `c = (n + 1) / r` blocks that are complete
//! at `n`. It keeps the `K = budget / r` highest-scoring of them, every token of
//! each, plus the tokens `c r ..= n` of its own unfinished block (outside the
//! budget). RoPE uses the attention's partial NeoX rotation over the first
//! `rotary_dim` lanes of each indexer head; text-only input makes M-RoPE plain
//! RoPE.
//!
//! Ranking follows the reference's `select_topk_indices(deterministic=True)`, a
//! stable descending sort: equal scores keep the lower block index, `-0.0`
//! equals `+0.0`, and a NaN score (a NaN head dot passes the ReLU, as in
//! `torch.relu`) ranks above every number. The scores are ReLU sums, so exact
//! zeros do tie. The model's default path calls plain `torch.topk`
//! (`deterministic=False`), whose order among tied scores is unspecified: when
//! blocks tie at the top-k boundary, that path may keep different ones. The
//! crafted tie cases in `tests/fixtures/qwen4_qsa_golden.json` check this rule
//! against the reference function.
//!
//! When `c <= K` every complete block is selected and the selection is every
//! token `0..=n`: dense causal attention is then exactly QSA. That holds for every
//! query of a context of at most [`Qwen4QsaGeometry::dense_limit`]
//! (`budget + r - 1`) tokens.
//!
//! The cache keeps the raw keys of the unfinished block by slot and the pooled
//! keys of every complete block. A prefill, a chunk or a single decode step
//! produce the same blocks and selections: a block is pooled once, when its last
//! token arrives, exactly as the reference recomputes it from its cached tail.

use std::cmp::Ordering;
use std::sync::Arc;

use tritium_spec::TernaryBackend;

use crate::error::NnError;
use crate::layers::Projection;
use crate::ops::{rmsnorm_zero_centered, rope_apply_partial_neox};
use crate::qwen4_moe_config::Qwen4MoeTextConfig;

/// Geometry of a Qwen4 QSA indexer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4QsaGeometry {
    /// Model width `H` (the indexer projection's input).
    pub hidden: usize,
    /// Indexer query heads.
    pub heads: usize,
    /// Width `d` of every indexer query and key head.
    pub head_dim: usize,
    /// Tokens selected from complete blocks per query.
    pub budget: usize,
    /// Tokens `r` pooled into one block.
    pub compress_ratio: usize,
    /// Rotated prefix of each indexer head (the attention's rotary width).
    pub rotary_dim: usize,
    /// RoPE base.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
}

impl Qwen4QsaGeometry {
    /// The indexer of a Qwen4 text config.
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] for an inconsistent indexer geometry.
    pub fn from_config(config: &Qwen4MoeTextConfig) -> Result<Self, NnError> {
        let geometry = Self {
            hidden: config.hidden_size as usize,
            heads: config.indexer.n_heads as usize,
            head_dim: config.indexer.head_dim as usize,
            budget: config.indexer.budget as usize,
            compress_ratio: config.indexer.compress_ratio as usize,
            rotary_dim: config.rope.rotary_dim as usize,
            rope_theta: config.rope.theta as f32,
            rms_norm_eps: config.rms_norm_eps as f32,
        };
        geometry.validate()?;
        Ok(geometry)
    }

    /// Reject a geometry the indexer cannot run.
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] naming the inconsistency.
    pub fn validate(&self) -> Result<(), NnError> {
        let invalid = |reason: &str| Err(NnError::MissingConfig(format!("Qwen4 QSA: {reason}")));
        if self.hidden == 0 || self.heads == 0 || self.head_dim == 0 {
            return invalid("hidden, heads and head_dim must be non-zero");
        }
        if self.compress_ratio == 0
            || self.budget == 0
            || !self.budget.is_multiple_of(self.compress_ratio)
        {
            return invalid("the budget must be a non-zero multiple of the compress ratio");
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || !self.head_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
        {
            return invalid("the rotary width must be even, non-zero and fit the indexer head");
        }
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return invalid("RoPE theta and RMSNorm epsilon must be finite and positive");
        }
        Ok(())
    }

    /// Blocks a query keeps: `budget / compress_ratio`.
    #[must_use]
    pub const fn block_budget(&self) -> usize {
        self.budget / self.compress_ratio
    }

    /// Longest context whose every query selects every earlier token
    /// (`budget + compress_ratio - 1`): up to it, dense causal attention is QSA.
    #[must_use]
    pub const fn dense_limit(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }

    /// Most tokens one query attends to (`budget + compress_ratio - 1`).
    #[must_use]
    pub const fn max_selected(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }

    /// Rows of `index_qk_proj`: `(heads + 1) * head_dim`.
    #[must_use]
    pub const fn qk_width(&self) -> usize {
        (self.heads + 1) * self.head_dim
    }

    /// Whether query token `token` (0-based) selects every token up to itself.
    #[must_use]
    pub const fn is_dense(&self, token: usize) -> bool {
        (token + 1) / self.compress_ratio <= self.block_budget()
    }
}

/// The cached tokens one query attends to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4QsaSelection {
    /// Every token up to and including the query.
    Dense,
    /// These token indices, ascending: the selected blocks' tokens, then the
    /// query's own unfinished block.
    Sparse(Vec<u32>),
}

impl Qwen4QsaSelection {
    /// The token indices query token `token` attends to.
    #[must_use]
    pub fn tokens(&self, token: usize) -> Vec<u32> {
        match self {
            Self::Dense => (0..=token as u32).collect(),
            Self::Sparse(tokens) => tokens.clone(),
        }
    }
}

/// `score(q, b)` for every block in `blocks` (`[n, d]`) against one query
/// (`[heads, d]`, normed and rotated): `sum_h relu(q_h . key_b) / sqrt(d)`. The
/// ReLU makes a non-positive dot `+0.0` and passes a NaN, as `torch.relu` does,
/// so a NaN head dot makes the block's score NaN.
///
/// # Errors
/// [`NnError::Shape`] when the buffers disagree with `heads` and `head_dim`.
pub fn qwen4_qsa_block_scores(
    query: &[f32],
    blocks: &[f32],
    heads: usize,
    head_dim: usize,
    out: &mut [f32],
) -> Result<(), NnError> {
    if head_dim == 0 || query.len() != heads * head_dim || !blocks.len().is_multiple_of(head_dim) {
        return Err(NnError::Shape {
            expected: heads * head_dim,
            got: query.len(),
        });
    }
    if out.len() != blocks.len() / head_dim {
        return Err(NnError::Shape {
            expected: blocks.len() / head_dim,
            got: out.len(),
        });
    }
    let divisor = (head_dim as f32).sqrt();
    for (score, key) in out.iter_mut().zip(blocks.chunks_exact(head_dim)) {
        let mut total = 0.0f32;
        for q in query.chunks_exact(head_dim) {
            let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
            // `dot <= 0.0` is false for a NaN, which passes through.
            total += if dot <= 0.0 { 0.0 } else { dot };
        }
        *score = total / divisor;
    }
    Ok(())
}

/// The `keep` highest `scores`, as ascending block indices, ranked as the
/// reference's deterministic top-k (a stable descending sort) ranks them: a NaN
/// above every number, `-0.0` equal to `+0.0`, and equal scores to the lower
/// index. All of them when there are at most `keep`.
#[must_use]
pub fn qwen4_qsa_top_blocks(scores: &[f32], keep: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    if keep < scores.len() {
        let rank = |a: &u32, b: &u32| {
            let (x, y) = (scores[*a as usize], scores[*b as usize]);
            let by_score = match (x.is_nan(), y.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                // Neither is NaN, so the comparison exists; `-0.0 == +0.0`.
                (false, false) => y.partial_cmp(&x).unwrap_or(Ordering::Equal),
            };
            by_score.then(a.cmp(b))
        };
        if keep > 0 {
            order.select_nth_unstable_by(keep - 1, rank);
        }
        order.truncate(keep);
    }
    order.sort_unstable();
    order
}

/// The selection of query token `token` from the scores of its complete blocks
/// (`scores.len() == (token + 1) / compress_ratio`).
///
/// # Errors
/// [`NnError::Shape`] when `scores` has the wrong length.
pub fn qwen4_qsa_select(
    geometry: &Qwen4QsaGeometry,
    token: usize,
    scores: &[f32],
) -> Result<Qwen4QsaSelection, NnError> {
    let ratio = geometry.compress_ratio;
    let complete = (token + 1) / ratio;
    if scores.len() != complete {
        return Err(NnError::Shape {
            expected: complete,
            got: scores.len(),
        });
    }
    if geometry.is_dense(token) {
        return Ok(Qwen4QsaSelection::Dense);
    }
    let blocks = qwen4_qsa_top_blocks(scores, geometry.block_budget());
    let mut tokens = Vec::with_capacity(geometry.max_selected());
    for block in blocks {
        let first = block * ratio as u32;
        tokens.extend(first..first + ratio as u32);
    }
    tokens.extend((complete * ratio) as u32..=token as u32);
    Ok(Qwen4QsaSelection::Sparse(tokens))
}

#[derive(Debug)]
struct IndexerIdentity;

/// Per-sequence state of one [`Qwen4QsaIndexer`].
#[derive(Debug)]
pub struct Qwen4QsaIndexerCache {
    geometry: Qwen4QsaGeometry,
    identity: Arc<IndexerIdentity>,
    /// Raw keys of the unfinished block, `[ratio, d]`, by slot `token % ratio`.
    tail: Vec<f32>,
    /// RoPE position of each tail slot.
    tail_positions: Vec<usize>,
    /// Pooled, normed and rotated keys of every complete block, `[blocks, d]`.
    blocks: Vec<f32>,
    len: usize,
    max_context: usize,
}

impl Qwen4QsaIndexerCache {
    /// Tokens consumed.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been consumed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Most tokens this cache accepts.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// The keys of every complete block, `[blocks, head_dim]`.
    #[must_use]
    pub fn blocks(&self) -> &[f32] {
        &self.blocks
    }

    /// Start a new sequence.
    pub fn reset(&mut self) {
        self.tail.fill(0.0);
        self.tail_positions.fill(0);
        self.blocks.clear();
        self.len = 0;
    }
}

/// One layer's QSA token indexer.
#[allow(missing_debug_implementations)]
pub struct Qwen4QsaIndexer {
    geometry: Qwen4QsaGeometry,
    identity: Arc<IndexerIdentity>,
    qk_proj: Projection,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

impl Qwen4QsaIndexer {
    /// Bind `index_qk_proj` (`[(heads + 1) * d, H]`: the query heads' rows, then
    /// the key's) and the zero-centred `q_layernorm` / `k_layernorm` (`[d]`).
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] for a bad geometry, [`NnError::Shape`] for a
    /// projection or norm of the wrong size, [`NnError::Backend`] for a
    /// non-finite norm weight.
    pub fn new(
        geometry: Qwen4QsaGeometry,
        qk_proj: Projection,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    ) -> Result<Self, NnError> {
        geometry.validate()?;
        if qk_proj.n_out() != geometry.qk_width() || qk_proj.k_in() != geometry.hidden {
            return Err(NnError::Shape {
                expected: geometry.qk_width() * geometry.hidden,
                got: qk_proj.n_out() * qk_proj.k_in(),
            });
        }
        for norm in [&q_norm, &k_norm] {
            if norm.len() != geometry.head_dim {
                return Err(NnError::Shape {
                    expected: geometry.head_dim,
                    got: norm.len(),
                });
            }
            if norm.iter().any(|value| !value.is_finite()) {
                return Err(NnError::Backend(
                    "Qwen4 QSA norm weights contain a non-finite value".into(),
                ));
            }
        }
        Ok(Self {
            geometry,
            identity: Arc::new(IndexerIdentity),
            qk_proj,
            q_norm,
            k_norm,
        })
    }

    /// The bound geometry.
    #[must_use]
    pub const fn geometry(&self) -> &Qwen4QsaGeometry {
        &self.geometry
    }

    /// A fresh cache for up to `max_context` tokens.
    ///
    /// # Errors
    /// [`NnError::Shape`] for a zero context.
    pub fn new_cache(&self, max_context: usize) -> Result<Qwen4QsaIndexerCache, NnError> {
        if max_context == 0 {
            return Err(NnError::Shape {
                expected: 1,
                got: 0,
            });
        }
        let ratio = self.geometry.compress_ratio;
        Ok(Qwen4QsaIndexerCache {
            geometry: self.geometry,
            identity: Arc::clone(&self.identity),
            tail: vec![0.0; ratio * self.geometry.head_dim],
            tail_positions: vec![0; ratio],
            blocks: Vec::new(),
            len: 0,
            max_context,
        })
    }

    /// Consume `normalized` (`[m, H]`, the attention's input rows at token
    /// indices `cache.len()..` and RoPE `positions`) and return each row's
    /// selection.
    ///
    /// # Errors
    /// [`NnError::Shape`] for malformed inputs or a full cache,
    /// [`NnError::Backend`] for a cache of another indexer; projection errors.
    pub fn forward(
        &self,
        backend: &dyn TernaryBackend,
        normalized: &[f32],
        positions: &[usize],
        cache: &mut Qwen4QsaIndexerCache,
    ) -> Result<Vec<Qwen4QsaSelection>, NnError> {
        self.run(backend, normalized, positions, cache, None)
    }

    /// [`Self::forward`] that also returns each row's block scores (empty for a
    /// dense row): a diagnostic for parity tests.
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_scored(
        &self,
        backend: &dyn TernaryBackend,
        normalized: &[f32],
        positions: &[usize],
        cache: &mut Qwen4QsaIndexerCache,
    ) -> Result<(Vec<Qwen4QsaSelection>, Vec<Vec<f32>>), NnError> {
        let mut scores = Vec::with_capacity(positions.len());
        let selections = self.run(backend, normalized, positions, cache, Some(&mut scores))?;
        Ok((selections, scores))
    }

    /// The normed, rotated indexer queries of `normalized` (`[m, heads * d]`).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn queries(
        &self,
        backend: &dyn TernaryBackend,
        normalized: &[f32],
        positions: &[usize],
    ) -> Result<Vec<f32>, NnError> {
        let qk = self.project(backend, normalized, positions.len())?;
        self.queries_from(&qk, positions)
    }

    fn project(
        &self,
        backend: &dyn TernaryBackend,
        normalized: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, NnError> {
        let g = &self.geometry;
        if m == 0 || normalized.len() != m * g.hidden {
            return Err(NnError::Shape {
                expected: m.max(1) * g.hidden,
                got: normalized.len(),
            });
        }
        let mut qk = vec![0.0f32; m * g.qk_width()];
        self.qk_proj.forward(backend, normalized, m, &mut qk)?;
        Ok(qk)
    }

    fn queries_from(&self, qk: &[f32], positions: &[usize]) -> Result<Vec<f32>, NnError> {
        let g = &self.geometry;
        let (d, heads) = (g.head_dim, g.heads);
        let mut queries = vec![0.0f32; positions.len() * heads * d];
        for (row, out) in qk
            .chunks_exact(g.qk_width())
            .zip(queries.chunks_exact_mut(heads * d))
        {
            for (head, normed) in row[..heads * d]
                .chunks_exact(d)
                .zip(out.chunks_exact_mut(d))
            {
                rmsnorm_zero_centered(head, &self.q_norm, g.rms_norm_eps, normed)?;
            }
        }
        rope_apply_partial_neox(
            &mut queries,
            positions,
            heads,
            d,
            g.rotary_dim,
            g.rope_theta,
        )?;
        Ok(queries)
    }

    fn run(
        &self,
        backend: &dyn TernaryBackend,
        normalized: &[f32],
        positions: &[usize],
        cache: &mut Qwen4QsaIndexerCache,
        mut scores_out: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<Qwen4QsaSelection>, NnError> {
        if !Arc::ptr_eq(&cache.identity, &self.identity) || cache.geometry != self.geometry {
            return Err(NnError::Backend(
                "Qwen4 QSA cache belongs to another indexer".into(),
            ));
        }
        let g = self.geometry;
        let (d, heads, ratio) = (g.head_dim, g.heads, g.compress_ratio);
        let m = positions.len();
        let end = cache.len.checked_add(m).ok_or(NnError::Shape {
            expected: cache.max_context,
            got: usize::MAX,
        })?;
        if end > cache.max_context {
            return Err(NnError::Shape {
                expected: cache.max_context,
                got: end,
            });
        }
        let qk = self.project(backend, normalized, m)?;
        let queries = self.queries_from(&qk, positions)?;

        let mut selections = Vec::with_capacity(m);
        let mut pooled = vec![0.0f32; d];
        let mut normed = vec![0.0f32; d];
        let mut scores = Vec::new();
        for (row, (&position, query)) in positions
            .iter()
            .zip(queries.chunks_exact(heads * d))
            .enumerate()
        {
            let token = cache.len;
            let slot = token % ratio;
            let key = &qk[row * g.qk_width() + heads * d..(row + 1) * g.qk_width()];
            cache.tail[slot * d..(slot + 1) * d].copy_from_slice(key);
            cache.tail_positions[slot] = position;
            if slot == ratio - 1 {
                // The block is complete: mean, norm, rotate at its first token.
                pooled.fill(0.0);
                for raw in cache.tail.chunks_exact(d) {
                    for (sum, value) in pooled.iter_mut().zip(raw) {
                        *sum += value;
                    }
                }
                for value in &mut pooled {
                    *value /= ratio as f32;
                }
                rmsnorm_zero_centered(&pooled, &self.k_norm, g.rms_norm_eps, &mut normed)?;
                rope_apply_partial_neox(
                    &mut normed,
                    &[cache.tail_positions[0]],
                    1,
                    d,
                    g.rotary_dim,
                    g.rope_theta,
                )?;
                cache.blocks.extend_from_slice(&normed);
            }
            cache.len += 1;

            let complete = (token + 1) / ratio;
            if g.is_dense(token) {
                selections.push(Qwen4QsaSelection::Dense);
                if let Some(out) = scores_out.as_deref_mut() {
                    out.push(Vec::new());
                }
                continue;
            }
            scores.resize(complete, 0.0);
            qwen4_qsa_block_scores(query, &cache.blocks[..complete * d], heads, d, &mut scores)?;
            selections.push(qwen4_qsa_select(&g, token, &scores)?);
            if let Some(out) = scores_out.as_deref_mut() {
                out.push(scores.clone());
            }
        }
        Ok(selections)
    }
}

/// Causal GQA attention of `rows` query rows (token indices `first_token..`)
/// over cached `keys` / `values` (`[ctx, kv_heads, d]`), each row restricted to
/// its selection: `softmax(scale * q . k_j)` over the selected `j`, then the
/// weighted sum of their values.
///
/// # Errors
/// [`NnError::Shape`] when the buffers, selections or token indices disagree.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_qsa_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    selections: &[Qwen4QsaSelection],
    first_token: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<(), NnError> {
    let rows = selections.len();
    let kv_width = kv_heads * head_dim;
    let query_width = heads * head_dim;
    if kv_heads == 0
        || head_dim == 0
        || !heads.is_multiple_of(kv_heads)
        || query.len() != rows * query_width
        || out.len() != rows * query_width
        || !keys.len().is_multiple_of(kv_width)
        || values.len() != keys.len()
    {
        return Err(NnError::Shape {
            expected: rows * query_width,
            got: query.len(),
        });
    }
    let context = keys.len() / kv_width;
    if first_token + rows > context {
        return Err(NnError::Shape {
            expected: context,
            got: first_token + rows,
        });
    }
    let group = heads / kv_heads;
    let mut weights = Vec::new();
    for (row, selection) in selections.iter().enumerate() {
        let token = first_token + row;
        let tokens = selection.tokens(token);
        if tokens.iter().any(|&index| index as usize > token) {
            return Err(NnError::Shape {
                expected: token,
                got: tokens.iter().copied().max().unwrap_or(0) as usize,
            });
        }
        for head in 0..heads {
            let kv = head / group;
            let q = &query[row * query_width + head * head_dim..][..head_dim];
            weights.clear();
            let mut peak = f32::NEG_INFINITY;
            for &index in &tokens {
                let k = &keys[index as usize * kv_width + kv * head_dim..][..head_dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                let score = dot * scale;
                peak = peak.max(score);
                weights.push(score);
            }
            let mut total = 0.0f32;
            for weight in &mut weights {
                *weight = (*weight - peak).exp();
                total += *weight;
            }
            let o = &mut out[row * query_width + head * head_dim..][..head_dim];
            o.fill(0.0);
            for (&index, &weight) in tokens.iter().zip(&weights) {
                let v = &values[index as usize * kv_width + kv * head_dim..][..head_dim];
                for (acc, value) in o.iter_mut().zip(v) {
                    *acc += weight * value;
                }
            }
            for value in o.iter_mut() {
                *value /= total;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(budget: usize, ratio: usize) -> Qwen4QsaGeometry {
        Qwen4QsaGeometry {
            hidden: 8,
            heads: 2,
            head_dim: 4,
            budget,
            compress_ratio: ratio,
            rotary_dim: 2,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    #[test]
    fn dense_limit_is_the_last_context_with_every_block_selected() {
        let g = geometry(2048, 4);
        assert_eq!(g.block_budget(), 512);
        assert_eq!(g.dense_limit(), 2051);
        assert!(g.is_dense(2050));
        assert!(!g.is_dense(2051));
    }

    #[test]
    fn top_blocks_break_ties_toward_the_lower_index() {
        let scores = [0.5, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0];
        assert_eq!(qwen4_qsa_top_blocks(&scores, 3), vec![2, 5, 6]);
        assert_eq!(qwen4_qsa_top_blocks(&scores, 5), vec![0, 1, 2, 5, 6]);
        assert_eq!(qwen4_qsa_top_blocks(&scores, 6), vec![0, 1, 2, 3, 5, 6]);
        assert_eq!(qwen4_qsa_top_blocks(&scores, 9), (0..7).collect::<Vec<_>>());
    }

    #[test]
    fn top_blocks_rank_nan_first_and_negative_zero_as_zero() {
        // torch's stable descending sort: NaN above +inf, -0.0 tied with +0.0.
        let scores = [0.0, -0.0, f32::NAN, 0.0, f32::INFINITY, -0.0, f32::NAN, 1.0];
        assert_eq!(qwen4_qsa_top_blocks(&scores, 2), vec![2, 6]);
        assert_eq!(qwen4_qsa_top_blocks(&scores, 4), vec![2, 4, 6, 7]);
        assert_eq!(qwen4_qsa_top_blocks(&scores, 6), vec![0, 1, 2, 4, 6, 7]);
    }

    #[test]
    fn block_scores_pass_a_nan_dot_through_the_relu() {
        let query = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        // Three block keys of width 4: (2, 0, 0, 0), (NaN, 0, 0, 0), (-3, 0, 0, 0).
        let mut blocks = [0.0f32; 12];
        blocks[0] = 2.0;
        blocks[4] = f32::NAN;
        blocks[8] = -3.0;
        let mut out = [0.0f32; 3];
        qwen4_qsa_block_scores(&query, &blocks, 2, 4, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert!(out[1].is_nan());
        assert_eq!(out[2].to_bits(), 1.5f32.to_bits());
    }

    #[test]
    fn selection_expands_blocks_and_appends_the_unfinished_block() {
        let g = geometry(8, 4);
        // Token 13: blocks 0..3 are complete, two are kept, the tail is 12..=13.
        let selection = qwen4_qsa_select(&g, 13, &[0.1, 0.9, 0.0]).unwrap();
        assert_eq!(
            selection,
            Qwen4QsaSelection::Sparse(vec![0, 1, 2, 3, 4, 5, 6, 7, 12, 13])
        );
        // Token 15 completes block 3 and has no tail.
        let selection = qwen4_qsa_select(&g, 15, &[0.1, 0.9, 0.0, 0.8]).unwrap();
        assert_eq!(
            selection,
            Qwen4QsaSelection::Sparse(vec![4, 5, 6, 7, 12, 13, 14, 15])
        );
        assert_eq!(
            qwen4_qsa_select(&g, 10, &[0.0, 0.0]).unwrap(),
            Qwen4QsaSelection::Dense
        );
        assert!(qwen4_qsa_select(&g, 13, &[0.0; 4]).is_err());
    }
}
