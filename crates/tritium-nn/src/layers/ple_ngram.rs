//! Qwen4-MoE per-layer n-gram embedding (PLE).
//!
//! One decoder layer of Qwen4-35B-A3B (one-indexed `ple_layer_ids = [2]`, i.e.
//! zero-based layer 1) adds hashed token-n-gram features to every
//! hyper-connection stream *before* its attention hyper-connection:
//!
//! ```text
//! x <- x + PLE(x, token_ids)            (Qwen4MoeTextDecoderLayer.forward)
//! ```
//!
//! Reference: transformers commit 6259c23, `models/qwen4_moe/modeling_qwen4_moe.py`
//! (`_splitmix64`, `_build_layer_multipliers`, `_is_prime`, `_find_nth_prime_after`,
//! `Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`, `causal_conv1d_fn`,
//! `Qwen4MoeTextRMSNorm`); `qwen4_exp/modeling_qwen4_exp.py` is identical.
//!
//! Per token `t`, with `H = hidden_size`, `C = hc_count`, `E = ple_embed_dim`:
//!
//! 1. Hash ids. For each order `n in 2..=ngram_size` and each of its
//!    `heads_per_ngram` heads `h`:
//!    `id = rem_euclid(XOR_{j<n} tok[t-j] * mult[j], P_h) + offset_h`, with i64
//!    wrapping multiplication. `tok[t-j]` is EOS once the walk back crosses an EOS
//!    token or the start of the stream (`_shift_right_ignore_eos`).
//! 2. `e = concat_h table[id_h]` (`E` wide; head-major, order-2 heads first).
//! 3. `k = norm_key(key_proj e)` (`C*H`), `v = value_proj e` (`H`),
//!    `q = norm_query(x_t)` (`C*H`); the three norms are `(1 + w)` RMSNorms over
//!    each `H`-wide stream group.
//! 4. `g_c = <k_c, q_c> / sqrt(H)`; `g_c = sign(g_c) sqrt(max(|g_c|, 1e-6))`;
//!    `u_c = sigmoid(g_c) v`.
//! 5. `x_t += u + silu(depthwise_causal_conv(norm_conv(u)))`, kernel
//!    `ple_conv_kernel_size`, dilation `ngram_size`, no bias.
//!
//! Decode state ([`Qwen4PleCache`]): the last `ngram_size - 1` raw token ids
//! (initially EOS) and the last `(kernel - 1) * dilation` conv inputs (initially
//! zero), matching the reference cache's `state_idx = 2` and `state_idx = 1`
//! conv states.
//!
//! Not modelled: the packed-sequence `seq_idx` segment starts and the padding
//! `conv_mask` (which replaces padded ids with EOS and zeroes padded conv inputs);
//! single-stream decode passes neither.

use tritium_spec::TernaryBackend;

use crate::NnError;
use crate::layers::Projection;
use crate::ops::rmsnorm_zero_centered;
use crate::qwen4_moe_config::{Qwen4MoePleConfig, Qwen4MoeTextConfig};

const MASK_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
/// `_PRIME_1`: per-PLE-module seed stride.
const PRIME_1: u64 = 10_007;
/// `gate.abs().clamp_min(1e-6)` in `Qwen4MoeTextPLELayer.forward`.
const GATE_ABS_FLOOR: f32 = 1e-6;

/// `_splitmix64` (all arithmetic modulo 2^64).
#[must_use]
pub(crate) fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(MASK_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// `_build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed)`.
///
/// Python evaluates `seed + _PRIME_1 * ple_layer_index` on unbounded integers
/// and masks the sum to 64 bits, so wrapping `u64` arithmetic is exact. Every
/// multiplier is odd and at most `i64::MAX / vocab_size`, so `token * multiplier`
/// cannot overflow for an in-vocabulary token.
#[must_use]
pub(crate) fn build_layer_multipliers(
    unigram_vocab_size: u64,
    ngram_size: usize,
    ple_layer_index: u64,
    seed: u64,
) -> Vec<i64> {
    let max_long = i64::MAX.unsigned_abs();
    let multiplier_max = max_long / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size as u64)
        .map(|index| {
            let value = base_seed.wrapping_add(MASK_GAMMA.wrapping_mul(index + 1));
            // half_bound <= 2^62, so 2 * (x % half_bound) + 1 <= i64::MAX.
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

/// `_is_prime`: trial division.
#[must_use]
pub(crate) fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor.saturating_mul(divisor) <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// `_find_nth_prime_after(start, count)`: the `count`-th prime strictly greater
/// than `start`.
#[must_use]
pub(crate) fn find_nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// The hashing half of `Qwen4MoeTextNGramEmbedding`: per-head prime
/// vocabularies, offsets, multipliers and the n-gram id computation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4PleNgramHasher {
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: i64,
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    total_vocab_size: u64,
    padded_rows: u64,
}

impl Qwen4PleNgramHasher {
    /// Build the hasher of PLE module number `ple_layer_index` (its position in
    /// the sorted `ple_layer_ids`, NOT the decoder layer index).
    ///
    /// Head `h` of module `i` uses the `(i * ngram_heads + h + 1)`-th prime
    /// `>= ngram_vocab_size_base` (`_find_nth_prime_after(base - 1, global + 1)`
    /// in `Qwen4MoeTextNGramEmbedding.__init__`), so different PLE modules never
    /// share a head vocabulary. Offsets are the running sum, and the table row
    /// count is the sum padded up to `make_ngram_vocab_size_divisible_by`
    /// (`math.ceil(total / divisor) * divisor`).
    ///
    /// # Errors
    ///
    /// [`NnError::MissingConfig`] when the geometry overflows.
    pub fn new(
        ple: &Qwen4MoePleConfig,
        vocab_size: u32,
        ple_layer_index: usize,
    ) -> Result<Self, NnError> {
        let ngram_size = ple.ngram_size as usize;
        let heads_per_ngram = ple.heads_per_ngram as usize;
        let ngram_heads = ple.ngram_heads() as usize;
        if ngram_size < 2 || heads_per_ngram == 0 || ple.make_ngram_vocab_size_divisible_by == 0 {
            return Err(invalid("PLE n-gram geometry must be non-empty"));
        }
        let first_global = (ple_layer_index as u64)
            .checked_mul(ngram_heads as u64)
            .ok_or_else(|| invalid("PLE global head index overflow"))?;
        // Walk consecutive primes once instead of restarting per head; the
        // sequence is identical to calling `find_nth_prime_after` per head.
        let mut prime =
            find_nth_prime_after(u64::from(ple.ngram_vocab_size_base) - 1, first_global + 1);
        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total: u64 = 0;
        for head in 0..ngram_heads {
            if head > 0 {
                prime = find_nth_prime_after(prime, 1);
            }
            head_offsets.push(i64::try_from(total).map_err(|_| invalid("PLE offset overflow"))?);
            head_vocab_sizes.push(i64::try_from(prime).map_err(|_| invalid("PLE prime overflow"))?);
            total = total
                .checked_add(prime)
                .ok_or_else(|| invalid("PLE table size overflow"))?;
        }
        let divisor = u64::from(ple.make_ngram_vocab_size_divisible_by);
        let padded_rows = total
            .div_ceil(divisor)
            .checked_mul(divisor)
            .ok_or_else(|| invalid("PLE padded table size overflow"))?;
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            eos_token_id: i64::from(ple.eos_token_id),
            multipliers: build_layer_multipliers(
                u64::from(vocab_size),
                ngram_size,
                ple_layer_index as u64,
                ple.seed,
            ),
            head_vocab_sizes,
            head_offsets,
            total_vocab_size: total,
            padded_rows,
        })
    }

    /// Raw-token history carried between calls: `ngram_size - 1`.
    #[must_use]
    pub const fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Hash heads per token: `(ngram_size - 1) * heads_per_ngram`.
    #[must_use]
    pub const fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// The EOS id used for history padding and segment boundaries.
    #[must_use]
    pub const fn eos_token_id(&self) -> i64 {
        self.eos_token_id
    }

    /// `layer_multipliers`, one per position within an n-gram.
    #[must_use]
    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }

    /// `ngram_heads_vocab_sizes`: the prime modulus of each head.
    #[must_use]
    pub fn head_vocab_sizes(&self) -> &[i64] {
        &self.head_vocab_sizes
    }

    /// `ngram_heads_offsets`: first table row of each head.
    #[must_use]
    pub fn head_offsets(&self) -> &[i64] {
        &self.head_offsets
    }

    /// Sum of the head vocabularies (unpadded).
    #[must_use]
    pub const fn total_vocab_size(&self) -> u64 {
        self.total_vocab_size
    }

    /// Row count of the combined embedding table (`padded_vocab_size`).
    #[must_use]
    pub const fn padded_rows(&self) -> u64 {
        self.padded_rows
    }

    /// Compute the table rows of `tokens`, preceded by `context` (the previous
    /// `context_len()` raw ids, oldest first; EOS at the stream start).
    ///
    /// `out` receives `tokens.len() * ngram_heads()` rows, token-major, heads in
    /// reference order (order 2 heads, then order 3, ...). Token ids are hashed as
    /// signed 64-bit integers with wrapping multiplication, XOR and floor modulo
    /// (`torch.remainder`), exactly as the reference does on `torch.long`.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] when `context` or `out` has the wrong length.
    pub fn hash_tokens(
        &self,
        context: &[i64],
        tokens: &[i64],
        out: &mut [u64],
    ) -> Result<(), NnError> {
        let ctx = self.context_len();
        if context.len() != ctx {
            return Err(NnError::Shape {
                expected: ctx,
                got: context.len(),
            });
        }
        let heads = self.ngram_heads();
        let expected = tokens.len().checked_mul(heads).ok_or(NnError::Shape {
            expected: usize::MAX,
            got: out.len(),
        })?;
        if out.len() != expected {
            return Err(NnError::Shape {
                expected,
                got: out.len(),
            });
        }
        let mut history = Vec::with_capacity(ctx + tokens.len());
        history.extend_from_slice(context);
        history.extend_from_slice(tokens);
        let mut shifted = vec![0_i64; self.ngram_size];
        for (t, row) in out.chunks_exact_mut(heads).enumerate() {
            let position = ctx + t;
            self.shifted_tokens(&history, position, &mut shifted);
            for order in 2..=self.ngram_size {
                let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
                for (token, multiplier) in shifted[1..order].iter().zip(&self.multipliers[1..order])
                {
                    mixed ^= token.wrapping_mul(*multiplier);
                }
                let heads = (order - 2) * self.heads_per_ngram..(order - 1) * self.heads_per_ngram;
                for ((slot, &size), &offset) in row[heads.clone()]
                    .iter_mut()
                    .zip(&self.head_vocab_sizes[heads.clone()])
                    .zip(&self.head_offsets[heads])
                {
                    // rem_euclid of a positive modulus is non-negative.
                    *slot = (mixed.rem_euclid(size) + offset) as u64;
                }
            }
        }
        Ok(())
    }

    /// `_shift_right_ignore_eos` for one position: `shifted[s]` is the token `s`
    /// steps back, or EOS when that walk leaves the history or passes an EOS. The
    /// reference marks a source valid iff it lies after the last EOS strictly
    /// before `position`; an EOS source is itself replaced by EOS, which is the
    /// same id.
    fn shifted_tokens(&self, history: &[i64], position: usize, shifted: &mut [i64]) {
        shifted[0] = history[position];
        let mut blocked = false;
        for (shift, slot) in shifted.iter_mut().enumerate().skip(1) {
            if !blocked {
                match position.checked_sub(shift) {
                    Some(source) if history[source] != self.eos_token_id => {
                        *slot = history[source];
                        continue;
                    }
                    _ => blocked = true,
                }
            }
            *slot = self.eos_token_id;
        }
    }
}

/// Row storage of a PLE embedding table (`ngram_embedding.weight`).
///
/// The real table is 160,003,584 x 128 (about 82 GB in f32, 41 GB in bf16), so
/// production implementations will be memory-mapped, quantized or host-pinned;
/// [`Qwen4PleF32Table`] is the in-memory reference.
pub trait Qwen4PleEmbeddingTable: Send + Sync {
    /// Copy an immutable B3 snapshot for mapped device reads.
    #[cfg(feature = "qwen4-feedback")]
    #[doc(hidden)]
    fn copy_b3(&self, _dst: &mut [u8]) -> Result<(), NnError> {
        Err(NnError::Backend("feedback requires B3 storage".into()))
    }

    /// Number of rows (the padded n-gram vocabulary).
    fn rows(&self) -> u64;
    /// Width of one row (`ple_embed_dim / ngram_heads`).
    fn row_dim(&self) -> usize;
    /// Write `rows[i]` into `out[i * row_dim()..(i + 1) * row_dim()]` as f32.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for a wrong `out` length or an out-of-range row, or an
    /// implementation-specific storage error.
    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), NnError>;
}

/// Dense row-major in-memory f32 PLE table.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4PleF32Table {
    rows: u64,
    row_dim: usize,
    data: Vec<f32>,
}

impl Qwen4PleF32Table {
    /// Wrap row-major `[rows, row_dim]` data.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] when `data.len() != rows * row_dim` or `row_dim == 0`.
    pub fn new(data: Vec<f32>, rows: u64, row_dim: usize) -> Result<Self, NnError> {
        let expected = usize::try_from(rows)
            .ok()
            .and_then(|rows| rows.checked_mul(row_dim))
            .filter(|_| row_dim > 0)
            .ok_or(NnError::Shape {
                expected: usize::MAX,
                got: data.len(),
            })?;
        if data.len() != expected {
            return Err(NnError::Shape {
                expected,
                got: data.len(),
            });
        }
        Ok(Self {
            rows,
            row_dim,
            data,
        })
    }
}

impl Qwen4PleEmbeddingTable for Qwen4PleF32Table {
    fn rows(&self) -> u64 {
        self.rows
    }

    fn row_dim(&self) -> usize {
        self.row_dim
    }

    fn gather_rows(&self, rows: &[u64], out: &mut [f32]) -> Result<(), NnError> {
        let dim = self.row_dim;
        if out.len() != rows.len() * dim {
            return Err(NnError::Shape {
                expected: rows.len() * dim,
                got: out.len(),
            });
        }
        for (&row, slot) in rows.iter().zip(out.chunks_exact_mut(dim)) {
            if row >= self.rows {
                return Err(NnError::Shape {
                    expected: usize::try_from(self.rows).unwrap_or(usize::MAX),
                    got: usize::try_from(row).unwrap_or(usize::MAX),
                });
            }
            let start = row as usize * dim;
            slot.copy_from_slice(&self.data[start..start + dim]);
        }
        Ok(())
    }
}

/// Dense parameters of one `Qwen4MoeTextPLELayer` (the table is separate).
///
/// Norm weights are stored as in the checkpoint (zero-centred, applied as
/// `1 + w`). `conv_weight` is `conv1d.weight` `[C*H, 1, K]` flattened to
/// `[C*H, K]`; tap `K - 1` multiplies the current token.
#[allow(missing_debug_implementations)]
pub struct Qwen4PleWeights {
    key_proj: Projection,
    value_proj: Projection,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv_weight: Vec<f32>,
}

impl Qwen4PleWeights {
    /// Collect an unbound PLE weight set: `key_proj` (`E -> C*H`), `value_proj`
    /// (`E -> H`), the three `C*H` norm weights, and the `[C*H, K]` conv weight.
    #[must_use]
    pub fn new(
        key_proj: Projection,
        value_proj: Projection,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv_weight: Vec<f32>,
    ) -> Self {
        Self {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PleSpec {
    vocab_size: u32,
    hidden_size: usize,
    hc_count: usize,
    width: usize,
    embed_dim: usize,
    ngram_heads: usize,
    head_dim: usize,
    kernel: usize,
    dilation: usize,
    conv_state_len: usize,
    rms_norm_eps_bits: u32,
}

/// Decode state of one PLE layer for one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4PleCache {
    spec: PleSpec,
    len: usize,
    token_context: Vec<i64>,
    conv_state: Vec<f32>,
}

impl Qwen4PleCache {
    /// Tokens consumed so far.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been consumed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The last `ngram_size - 1` raw token ids, oldest first (EOS-padded).
    #[must_use]
    pub fn token_context(&self) -> &[i64] {
        &self.token_context
    }

    /// The last `(kernel - 1) * dilation` normalised conv inputs, time-major
    /// (oldest first), each `C*H` wide; zero before the stream start.
    #[must_use]
    pub fn conv_state(&self) -> &[f32] {
        &self.conv_state
    }
}

/// One bound Qwen4 PLE layer.
pub struct Qwen4Ple {
    spec: PleSpec,
    hasher: Qwen4PleNgramHasher,
    table: Box<dyn Qwen4PleEmbeddingTable>,
    weights: Qwen4PleWeights,
}

impl core::fmt::Debug for Qwen4Ple {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Qwen4Ple")
            .field("spec", &self.spec)
            .field("hasher", &self.hasher)
            .field("table_rows", &self.table.rows())
            .finish_non_exhaustive()
    }
}

impl Qwen4Ple {
    /// Bind the PLE module on zero-based decoder layer `layer_idx`.
    ///
    /// # Errors
    ///
    /// [`NnError::MissingConfig`] when the config has no PLE on `layer_idx`;
    /// [`NnError::Shape`] when the table or any weight disagrees with the config
    /// (the table must have exactly the reference's padded row count).
    pub fn new(
        config: &Qwen4MoeTextConfig,
        layer_idx: usize,
        table: Box<dyn Qwen4PleEmbeddingTable>,
        weights: Qwen4PleWeights,
    ) -> Result<Self, NnError> {
        let ple = config
            .ple
            .as_ref()
            .ok_or_else(|| invalid("config has no PLE layers"))?;
        let ple_layer_index = ple
            .ple_index_for_layer(layer_idx)
            .ok_or_else(|| invalid(format!("decoder layer {layer_idx} has no PLE module")))?;
        let hasher = Qwen4PleNgramHasher::new(ple, config.vocab_size, ple_layer_index)?;
        let hidden_size = config.hidden_size as usize;
        let hc_count = config.hyper_connection.hc_count as usize;
        let kernel = ple.conv_kernel_size as usize;
        let dilation = ple.conv_dilation() as usize;
        let rms_norm_eps = config.rms_norm_eps as f32;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(invalid("PLE RMSNorm epsilon must be a positive f32"));
        }
        let spec = PleSpec {
            vocab_size: config.vocab_size,
            hidden_size,
            hc_count,
            width: hidden_size * hc_count,
            embed_dim: ple.embed_dim as usize,
            ngram_heads: hasher.ngram_heads(),
            head_dim: ple.head_dim() as usize,
            kernel,
            dilation,
            conv_state_len: (kernel - 1) * dilation,
            rms_norm_eps_bits: rms_norm_eps.to_bits(),
        };
        check_len(
            "PLE table rows",
            hasher.padded_rows() as usize,
            table.rows() as usize,
        )?;
        check_len("PLE table row width", spec.head_dim, table.row_dim())?;
        check_len(
            "PLE key_proj inputs",
            spec.embed_dim,
            weights.key_proj.k_in(),
        )?;
        check_len("PLE key_proj outputs", spec.width, weights.key_proj.n_out())?;
        check_len(
            "PLE value_proj inputs",
            spec.embed_dim,
            weights.value_proj.k_in(),
        )?;
        check_len(
            "PLE value_proj outputs",
            hidden_size,
            weights.value_proj.n_out(),
        )?;
        check_len("PLE norm_key", spec.width, weights.norm_key.len())?;
        check_len("PLE norm_query", spec.width, weights.norm_query.len())?;
        check_len("PLE norm_conv", spec.width, weights.norm_conv.len())?;
        check_len("PLE conv1d", spec.width * kernel, weights.conv_weight.len())?;
        Ok(Self {
            spec,
            hasher,
            table,
            weights,
        })
    }

    /// The n-gram hasher of this module.
    #[must_use]
    pub const fn hasher(&self) -> &Qwen4PleNgramHasher {
        &self.hasher
    }

    /// Width of the hyper-connection state this layer updates (`C*H`).
    #[must_use]
    pub const fn state_width(&self) -> usize {
        self.spec.width
    }

    /// Fresh decode state: EOS token context, zero conv state.
    #[must_use]
    pub fn new_cache(&self) -> Qwen4PleCache {
        Qwen4PleCache {
            spec: self.spec,
            len: 0,
            token_context: vec![self.hasher.eos_token_id(); self.hasher.context_len()],
            conv_state: vec![0.0; self.spec.conv_state_len * self.spec.width],
        }
    }

    /// Whole-sequence forward from the stream start: `x += PLE(x, tokens)`.
    ///
    /// `x` is `tokens.len()` rows of the `C*H` hyper-connection state.
    ///
    /// # Errors
    ///
    /// See [`Qwen4Ple::forward`].
    pub fn forward_sequence(
        &self,
        backend: &dyn TernaryBackend,
        tokens: &[u32],
        x: &mut [f32],
    ) -> Result<(), NnError> {
        let mut cache = self.new_cache();
        self.forward(backend, tokens, x, &mut cache)
    }

    /// One incremental decode step: `x += PLE(x, token)` for a single `C*H` row.
    ///
    /// # Errors
    ///
    /// See [`Qwen4Ple::forward`].
    pub fn decode_step(
        &self,
        backend: &dyn TernaryBackend,
        token: u32,
        x: &mut [f32],
        cache: &mut Qwen4PleCache,
    ) -> Result<(), NnError> {
        self.forward(backend, &[token], x, cache)
    }

    /// Continue the stream held by `cache` with `tokens` (prefill or decode):
    /// `x += PLE(x, tokens)`, then advance `cache`.
    ///
    /// On error neither `x` nor `cache` is modified.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for a wrong `x` length, an out-of-vocabulary token or a
    /// cache from a different geometry; errors from the table or projections.
    pub fn forward(
        &self,
        backend: &dyn TernaryBackend,
        tokens: &[u32],
        x: &mut [f32],
        cache: &mut Qwen4PleCache,
    ) -> Result<(), NnError> {
        let spec = &self.spec;
        let steps = tokens.len();
        if cache.spec != *spec {
            return Err(invalid("PLE cache belongs to a different layer geometry"));
        }
        check_len("PLE state rows", steps * spec.width, x.len())?;
        if steps == 0 {
            return Ok(());
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= spec.vocab_size) {
            return Err(NnError::Shape {
                expected: spec.vocab_size as usize,
                got: token as usize,
            });
        }

        // 1-2. Hash and gather `e` (steps x E).
        let token_ids: Vec<i64> = tokens.iter().map(|&token| i64::from(token)).collect();
        let mut rows = vec![0_u64; steps * spec.ngram_heads];
        self.hasher
            .hash_tokens(&cache.token_context, &token_ids, &mut rows)?;
        let mut embeddings = vec![0.0_f32; steps * spec.embed_dim];
        self.table.gather_rows(&rows, &mut embeddings)?;

        // 3. Projections over all steps at once.
        let mut keys = vec![0.0_f32; steps * spec.width];
        self.weights
            .key_proj
            .forward(backend, &embeddings, steps, &mut keys)?;
        let mut values = vec![0.0_f32; steps * spec.hidden_size];
        self.weights
            .value_proj
            .forward(backend, &embeddings, steps, &mut values)?;

        // 3-4. Gate per stream; `gated` is u, `normed` is norm_conv(u).
        let h = spec.hidden_size;
        let inv_sqrt_h = 1.0 / (h as f32).sqrt();
        let mut gated = vec![0.0_f32; steps * spec.width];
        let mut normed = vec![0.0_f32; steps * spec.width];
        let mut key_normed = vec![0.0_f32; spec.width];
        let mut query_normed = vec![0.0_f32; spec.width];
        for t in 0..steps {
            let row = t * spec.width..(t + 1) * spec.width;
            grouped_norm(
                &keys[row.clone()],
                &self.weights.norm_key,
                h,
                f32::from_bits(spec.rms_norm_eps_bits),
                &mut key_normed,
            )?;
            grouped_norm(
                &x[row.clone()],
                &self.weights.norm_query,
                h,
                f32::from_bits(spec.rms_norm_eps_bits),
                &mut query_normed,
            )?;
            let value = &values[t * h..(t + 1) * h];
            let gated_row = &mut gated[row.clone()];
            for stream in 0..spec.hc_count {
                let group = stream * h..(stream + 1) * h;
                let dot: f32 = key_normed[group.clone()]
                    .iter()
                    .zip(&query_normed[group.clone()])
                    .map(|(k, q)| k * q)
                    .sum();
                let gate = sigmoid(signed_sqrt(dot * inv_sqrt_h));
                for (out, &v) in gated_row[group].iter_mut().zip(value) {
                    *out = gate * v;
                }
            }
            grouped_norm(
                &gated[row.clone()],
                &self.weights.norm_conv,
                h,
                f32::from_bits(spec.rms_norm_eps_bits),
                &mut normed[row],
            )?;
        }

        // 5. Dilated depthwise causal conv over [conv_state ++ normed], silu.
        let state_rows = spec.conv_state_len;
        let mut extended = Vec::with_capacity((state_rows + steps) * spec.width);
        extended.extend_from_slice(&cache.conv_state);
        extended.extend_from_slice(&normed);
        let kernel = spec.kernel;
        for t in 0..steps {
            let out_row = &mut x[t * spec.width..(t + 1) * spec.width];
            for (channel, out) in out_row.iter_mut().enumerate() {
                let taps = &self.weights.conv_weight[channel * kernel..(channel + 1) * kernel];
                let mut acc = 0.0_f32;
                for (tap, &weight) in taps.iter().enumerate() {
                    let back = (kernel - 1 - tap) * spec.dilation;
                    acc += weight * extended[(state_rows + t - back) * spec.width + channel];
                }
                *out += gated[t * spec.width + channel] + silu(acc);
            }
        }

        // Commit the decode state.
        let keep_from = extended.len() - state_rows * spec.width;
        cache.conv_state.copy_from_slice(&extended[keep_from..]);
        let ctx = cache.token_context.len();
        let mut history = core::mem::take(&mut cache.token_context);
        history.extend_from_slice(&token_ids);
        cache.token_context = history.split_off(history.len() - ctx);
        cache.len += steps;
        Ok(())
    }
}

/// `Qwen4MoeTextRMSNorm(width, group_size=H)`: `(1 + w)` RMSNorm per `H` group.
fn grouped_norm(
    x: &[f32],
    weight: &[f32],
    group: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), NnError> {
    for ((x, w), out) in x
        .chunks_exact(group)
        .zip(weight.chunks_exact(group))
        .zip(out.chunks_exact_mut(group))
    {
        rmsnorm_zero_centered(x, w, eps, out)?;
    }
    Ok(())
}

/// `gate.abs().clamp_min(1e-6).sqrt() * gate.sign()` (`torch.sign(0) == 0`).
fn signed_sqrt(gate: f32) -> f32 {
    if gate == 0.0 {
        0.0
    } else {
        gate.abs().max(GATE_ABS_FLOOR).sqrt().copysign(gate)
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn check_len(_what: &str, expected: usize, got: usize) -> Result<(), NnError> {
    if expected == got {
        Ok(())
    } else {
        Err(NnError::Shape { expected, got })
    }
}

fn invalid(message: impl Into<String>) -> NnError {
    NnError::MissingConfig(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::DenseLinear;
    use crate::qwen4_moe_config::Qwen4MoeCheckpointConfig;
    use serde_json::json;
    use tritium_cpu::CpuBackend;

    /// A small config on the real schema: 4 layers, PLE on the given one-indexed ids.
    fn tiny_config(ple_layer_ids: &[u32]) -> Qwen4MoeTextConfig {
        let mut value: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4-35b-a3b-config.json"
        ))
        .expect("fixture");
        let text = &mut value["text_config"];
        text["num_hidden_layers"] = json!(4);
        text["layer_types"] = json!([
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
        ]);
        text["hidden_size"] = json!(8);
        text["vocab_size"] = json!(40);
        text["eos_token_id"] = json!(39);
        text["bos_token_id"] = json!(39);
        text["ple_layer_ids"] = json!(ple_layer_ids);
        text["ple_embed_dim"] = json!(12);
        text["heads_per_ngram"] = json!(3);
        text["ngram_vocab_size_base"] = json!(30);
        text["make_ngram_vocab_size_divisible_by"] = json!(8);
        Qwen4MoeCheckpointConfig::from_hf_config(&value.to_string())
            .expect("tiny config")
            .text
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next() * scale).collect()
        }
    }

    fn build(config: &Qwen4MoeTextConfig, layer_idx: usize, seed: u64) -> Qwen4Ple {
        let ple = config.ple.as_ref().expect("ple");
        let index = ple.ple_index_for_layer(layer_idx).expect("ple layer");
        let hasher = Qwen4PleNgramHasher::new(ple, config.vocab_size, index).expect("hasher");
        let mut rng = Lcg(seed);
        let head_dim = ple.head_dim() as usize;
        let embed = ple.embed_dim as usize;
        let width = config.hc_hidden_size() as usize;
        let hidden = config.hidden_size as usize;
        let kernel = ple.conv_kernel_size as usize;
        let rows = hasher.padded_rows();
        let table = Qwen4PleF32Table::new(rng.vec(rows as usize * head_dim, 1.0), rows, head_dim)
            .expect("table");
        let weights = Qwen4PleWeights::new(
            Projection::Dense(
                DenseLinear::new_exact(rng.vec(width * embed, 0.5), width, embed).expect("key"),
            ),
            Projection::Dense(
                DenseLinear::new_exact(rng.vec(hidden * embed, 0.5), hidden, embed).expect("value"),
            ),
            rng.vec(width, 0.2),
            rng.vec(width, 0.2),
            rng.vec(width, 0.2),
            rng.vec(width * kernel, 0.5),
        );
        Qwen4Ple::new(config, layer_idx, Box::new(table), weights).expect("bind PLE")
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance * (1.0 + e.abs()),
                "index {index}: {a} vs {e}"
            );
        }
    }

    const TOKENS: [u32; 17] = [3, 17, 17, 39, 4, 9, 30, 0, 39, 39, 12, 5, 6, 7, 1, 2, 38];

    #[test]
    fn stepwise_and_chunked_decode_equal_sequence_forward() {
        let config = tiny_config(&[2]);
        let layer = build(&config, 1, 7);
        let backend = CpuBackend::new();
        let width = layer.state_width();
        let x0 = Lcg(99).vec(TOKENS.len() * width, 1.0);

        let mut sequence = x0.clone();
        layer
            .forward_sequence(&backend, &TOKENS, &mut sequence)
            .expect("sequence");
        assert_ne!(sequence, x0, "PLE must change the state");

        let mut cache = layer.new_cache();
        let mut stepwise = x0.clone();
        for (t, &token) in TOKENS.iter().enumerate() {
            layer
                .decode_step(
                    &backend,
                    token,
                    &mut stepwise[t * width..(t + 1) * width],
                    &mut cache,
                )
                .expect("step");
        }
        assert_eq!(cache.len(), TOKENS.len());
        assert_close(&stepwise, &sequence, 1e-5);

        for split in [1, 2, 5, 11] {
            let mut cache = layer.new_cache();
            let mut chunked = x0.clone();
            let (head, tail) = chunked.split_at_mut(split * width);
            layer
                .forward(&backend, &TOKENS[..split], head, &mut cache)
                .expect("prefill");
            layer
                .forward(&backend, &TOKENS[split..], tail, &mut cache)
                .expect("continue");
            assert_close(&chunked, &sequence, 1e-5);
            assert_eq!(cache.token_context(), [2, 38]);
        }
    }

    #[test]
    fn hash_is_reset_by_eos_and_padded_with_eos() {
        let config = tiny_config(&[2]);
        let ple = config.ple.as_ref().expect("ple");
        let hasher = Qwen4PleNgramHasher::new(ple, config.vocab_size, 0).expect("hasher");
        let eos = hasher.eos_token_id();
        let heads = hasher.ngram_heads();
        let hash = |context: &[i64], tokens: &[i64]| {
            let mut out = vec![0_u64; tokens.len() * heads];
            hasher.hash_tokens(context, tokens, &mut out).expect("hash");
            out
        };
        // After an EOS, earlier tokens are invisible: [a, EOS, b] hashes b like
        // a stream that starts at b.
        let after_eos = hash(&[eos, eos], &[5, eos, 7]);
        let fresh = hash(&[eos, eos], &[7]);
        assert_eq!(after_eos[2 * heads..], fresh[..]);
        // The walk back stops at the first EOS: context [3, EOS] hides the 3.
        let a = hash(&[3, eos], &[8]);
        let b = hash(&[eos, eos], &[8]);
        assert_eq!(a, b);
        // Without an EOS the second-previous token matters for order-3 heads only.
        let c = hash(&[3, 4], &[8]);
        let d = hash(&[5, 4], &[8]);
        let order2 = ple.heads_per_ngram as usize;
        assert_eq!(c[..order2], d[..order2]);
        assert_ne!(c[order2..], d[order2..]);
        for &row in &c {
            assert!(row < hasher.padded_rows());
        }
    }

    #[test]
    fn construction_and_inputs_are_validated() {
        let config = tiny_config(&[2]);
        let layer = build(&config, 1, 3);
        let backend = CpuBackend::new();
        let width = layer.state_width();
        let mut cache = layer.new_cache();
        let mut x = vec![0.5_f32; width];
        let before = (x.clone(), cache.clone());
        assert!(layer.decode_step(&backend, 40, &mut x, &mut cache).is_err());
        assert!(
            layer
                .forward(&backend, &[1, 2], &mut x, &mut cache)
                .is_err()
        );
        assert_eq!((x, cache), before, "failed calls must not mutate state");

        // Wrong table size is rejected; layer without PLE is rejected.
        let ple = config.ple.as_ref().expect("ple");
        let head_dim = ple.head_dim() as usize;
        let small = Qwen4PleF32Table::new(vec![0.0; 8 * head_dim], 8, head_dim).expect("table");
        let embed = ple.embed_dim as usize;
        let weights = || {
            Qwen4PleWeights::new(
                Projection::Dense(
                    DenseLinear::new_exact(vec![0.0; width * embed], width, embed).expect("k"),
                ),
                Projection::Dense(
                    DenseLinear::new_exact(vec![0.0; 8 * embed], 8, embed).expect("v"),
                ),
                vec![0.0; width],
                vec![0.0; width],
                vec![0.0; width],
                vec![0.0; width * 4],
            )
        };
        assert!(Qwen4Ple::new(&config, 1, Box::new(small.clone()), weights()).is_err());
        assert!(Qwen4Ple::new(&config, 0, Box::new(small), weights()).is_err());
    }

    #[test]
    fn primes_and_multipliers_match_reference_definitions() {
        assert!(!is_prime(1));
        assert!(is_prime(2));
        assert!(is_prime(10_000_019));
        assert!(!is_prime(10_000_001));
        assert_eq!(find_nth_prime_after(9_999_999, 1), 10_000_019);
        assert_eq!(find_nth_prime_after(49, 5), 71);
        let multipliers = build_layer_multipliers(248_320, 3, 0, 1_234);
        let bound = i64::MAX / 248_320;
        for m in multipliers {
            assert_eq!(m % 2, 1);
            assert!(m > 0 && m <= bound);
        }
        assert_eq!(signed_sqrt(0.0), 0.0);
        assert_eq!(signed_sqrt(-4.0), -2.0);
        assert_eq!(signed_sqrt(1e-9), 1e-3);
    }
}
