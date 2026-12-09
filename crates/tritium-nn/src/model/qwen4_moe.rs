//! Host runner for the Qwen4-MoE text model (Qwen4-35B-A3B).
//!
//! Composes the Qwen4 layers in the order of `Qwen4MoeTextModel.forward` and
//! `Qwen4MoeTextDecoderLayer.forward` (transformers commit 6259c23, generated from
//! `qwen4_exp/modular_qwen4_exp.py`):
//!
//! ```text
//! x = [e, e, …, e]                                   // hc_count copies of the embedding
//! for each layer:
//!     x += PLE(x, tokens)                            // only on the PLE layer(s)
//!     u, w = attn_hyper_connection.mix(x)
//!     x_j += w_j · mixer(u)                          // DeltaNet or gated attention
//!     u, w = mlp_hyper_connection.mix(x)
//!     x_j += w_j · moe(u)
//! logits = lm_head(hyper_connection_mixer(x))        // no other final norm
//! ```
//!
//! **Attention.** The checkpoint's `full_attention` layers are QSA
//! `indexed_attention` layers: a token indexer picks at most `indexer_budget`
//! tokens (from whole compressed blocks, plus the incomplete tail) for each query.
//! While the whole context fits in that budget every token is selected, so dense
//! causal attention is the same function. Without indexers this runner implements
//! only that regime and refuses a cache longer than the budget (2048 tokens for the
//! checkpoint); [`Qwen4MoeTextRunner::with_qsa_indexers`] binds each attention
//! layer's [`Qwen4QsaIndexer`] and lifts that limit: the indexer selects the tokens
//! and the attention runs over them, falling back to the dense path itself for
//! every chunk in which each query still selects every earlier token.
//!
//! **Positions.** Text-only input gives the temporal, height and width M-RoPE axes
//! the same position, which makes interleaved M-RoPE identical to plain partial
//! NeoX RoPE; the attention layer applies it from scalar positions.

use std::sync::Arc;

use tritium_spec::TernaryBackend;

use crate::error::NnError;
use crate::layers::{
    ExpertStore, HostQ8Linear, Projection, Qwen4HyperConnection, Qwen4Ple, Qwen4PleCache,
    Qwen4QsaIndexer, Qwen4QsaIndexerCache, Qwen4SparseMoe, Qwen35DeltaNet, Qwen35DeltaNetCache,
    Qwen35FullAttention, Qwen35FullAttentionCache,
};
use crate::qwen4_moe_config::{Qwen4MoeLayerType, Qwen4MoeTextConfig};
use crate::qwen35_config::{Qwen35LayerType, Qwen35TextConfig};

/// Routed experts of one layer, in whatever storage the source chose.
pub type Qwen4ExpertStore = Box<dyn ExpertStore + Send + Sync>;

/// Token embedding rows (`embed_tokens.weight`).
pub trait Qwen4TokenEmbedding: Send + Sync {
    /// Vocabulary size.
    fn vocab_size(&self) -> usize;
    /// Row width (`hidden_size`).
    fn hidden(&self) -> usize;
    /// Write the embedding of `token` into `out` (`hidden` values).
    ///
    /// # Errors
    /// [`NnError::Shape`] for an out-of-vocabulary token or a wrong `out` length.
    fn gather(&self, token: u32, out: &mut [f32]) -> Result<(), NnError>;
}

/// Row-major `[vocab, hidden]` fp32 embedding table.
#[derive(Debug, Clone)]
pub struct Qwen4F32Embedding {
    vocab: usize,
    hidden: usize,
    data: Vec<f32>,
}

impl Qwen4F32Embedding {
    /// Wrap `[vocab, hidden]` row-major data.
    ///
    /// # Errors
    /// [`NnError::Shape`] when the length disagrees with the geometry.
    pub fn new(data: Vec<f32>, vocab: usize, hidden: usize) -> Result<Self, NnError> {
        if hidden == 0 || vocab == 0 || data.len() != vocab * hidden {
            return Err(NnError::Shape {
                expected: vocab * hidden,
                got: data.len(),
            });
        }
        Ok(Self {
            vocab,
            hidden,
            data,
        })
    }
}

impl Qwen4TokenEmbedding for Qwen4F32Embedding {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn gather(&self, token: u32, out: &mut [f32]) -> Result<(), NnError> {
        let token = token as usize;
        if token >= self.vocab || out.len() != self.hidden {
            return Err(NnError::Shape {
                expected: self.vocab,
                got: token,
            });
        }
        out.copy_from_slice(&self.data[token * self.hidden..(token + 1) * self.hidden]);
        Ok(())
    }
}

/// A Q8_0 embedding table kept in its blocks, dequantised one row per lookup.
#[derive(Debug, Clone)]
pub struct Qwen4Q8Embedding(HostQ8Linear);

impl Qwen4Q8Embedding {
    /// Wrap a `[vocab, hidden]` Q8_0 table.
    #[must_use]
    pub const fn new(table: HostQ8Linear) -> Self {
        Self(table)
    }
}

impl Qwen4TokenEmbedding for Qwen4Q8Embedding {
    fn vocab_size(&self) -> usize {
        self.0.n_out()
    }

    fn hidden(&self) -> usize {
        self.0.k_in()
    }

    fn gather(&self, token: u32, out: &mut [f32]) -> Result<(), NnError> {
        self.0.dequantize_row(token as usize, out)
    }
}

/// The token mixer of one decoder layer.
#[allow(missing_debug_implementations)]
pub enum Qwen4MoeMixer {
    /// Gated DeltaNet (`linear_attention`).
    DeltaNet(Qwen35DeltaNet),
    /// Gated attention with q/k norms and partial rotary (`indexed_attention`,
    /// computed densely; see the module docs).
    Attention(Qwen35FullAttention),
}

/// One bound decoder layer.
#[allow(missing_debug_implementations)]
pub struct Qwen4MoeLayer {
    /// Per-layer n-gram embedding, on the PLE layers only.
    pub ple: Option<Qwen4Ple>,
    /// Hyper-connection around the mixer.
    pub attn_hyper_connection: Qwen4HyperConnection,
    /// The token mixer.
    pub mixer: Qwen4MoeMixer,
    /// Hyper-connection around the MoE block.
    pub mlp_hyper_connection: Qwen4HyperConnection,
    /// The sparse MoE block.
    pub moe: Qwen4SparseMoe<Qwen4ExpertStore>,
}

/// Everything a [`Qwen4MoeTextRunner`] is built from.
#[allow(missing_debug_implementations)]
pub struct Qwen4MoeWeights {
    /// Token embedding.
    pub embedding: Box<dyn Qwen4TokenEmbedding>,
    /// Decoder layers, in order.
    pub layers: Vec<Qwen4MoeLayer>,
    /// `hyper_connection_mixer` (no inject weights).
    pub final_mixer: Qwen4HyperConnection,
    /// Untied `lm_head` (`[vocab, hidden]`).
    pub lm_head: Projection,
}

/// The Qwen3.5 mixer geometry the DeltaNet and attention layers bind to, derived
/// from a Qwen4 text config. Only the fields those layers read carry meaning; the
/// dense-MLP width (absent in Qwen4) is set to the routed-expert width.
#[must_use]
pub fn qwen4_mixer_config(config: &Qwen4MoeTextConfig) -> Qwen35TextConfig {
    Qwen35TextConfig {
        model_type: config.model_type.clone(),
        num_hidden_layers: config.num_hidden_layers,
        hidden_size: config.hidden_size,
        intermediate_size: config.moe.moe_intermediate_size,
        vocab_size: config.vocab_size,
        max_position_embeddings: config.max_position_embeddings,
        full_attention_interval: config.full_attention_interval,
        layer_types: config
            .layer_types
            .iter()
            .map(|kind| match kind {
                Qwen4MoeLayerType::DeltaNet => Qwen35LayerType::DeltaNet,
                Qwen4MoeLayerType::IndexedAttention => Qwen35LayerType::FullAttention,
            })
            .collect(),
        full_attention: config.full_attention.clone(),
        delta_net: config.delta_net.clone(),
        rope: config.rope.clone(),
        rms_norm_eps: config.rms_norm_eps,
        source_dtype: config.source_dtype,
        use_cache: config.use_cache,
        tied_embeddings: config.tied_embeddings,
        mtp: config.mtp.clone(),
    }
}

enum LayerCache {
    DeltaNet(Qwen35DeltaNetCache),
    Attention(Qwen35FullAttentionCache),
}

#[derive(Debug)]
struct RunnerIdentity;

/// Decode state of one stream: every mixer's cache, the PLE caches, and the
/// committed length.
#[allow(missing_debug_implementations)]
pub struct Qwen4MoeCache {
    identity: Arc<RunnerIdentity>,
    layers: Vec<LayerCache>,
    ple: Vec<Option<Qwen4PleCache>>,
    /// Each attention layer's QSA indexer state (empty without indexers).
    indexers: Vec<Option<Qwen4QsaIndexerCache>>,
    len: usize,
    max_context: usize,
    poisoned: bool,
}

impl Qwen4MoeCache {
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

    /// Maximum context this cache accepts.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }
}

/// Host Qwen4-MoE language model: prefill and incremental decode.
#[allow(missing_debug_implementations)]
pub struct Qwen4MoeTextRunner {
    config: Qwen4MoeTextConfig,
    weights: Qwen4MoeWeights,
    backend: Box<dyn TernaryBackend>,
    identity: Arc<RunnerIdentity>,
    dense_context_limit: usize,
    /// Each attention layer's QSA indexer (empty: dense attention only).
    indexers: Vec<Option<Qwen4QsaIndexer>>,
}

impl Qwen4MoeTextRunner {
    /// Bind `weights` to `config`.
    ///
    /// # Errors
    /// [`NnError::Shape`] / [`NnError::MissingConfig`] when the layer count, layer
    /// kinds, PLE placement or any width disagrees with `config`.
    pub fn new(
        config: &Qwen4MoeTextConfig,
        weights: Qwen4MoeWeights,
        backend: Box<dyn TernaryBackend>,
    ) -> Result<Self, NnError> {
        let hidden = config.hidden_size as usize;
        let hc = config.hyper_connection.hc_count as usize;
        let vocab = config.vocab_size as usize;
        if weights.layers.len() != config.layer_types.len() {
            return Err(NnError::Shape {
                expected: config.layer_types.len(),
                got: weights.layers.len(),
            });
        }
        if weights.embedding.hidden() != hidden || weights.embedding.vocab_size() != vocab {
            return Err(NnError::Shape {
                expected: vocab * hidden,
                got: weights.embedding.vocab_size() * weights.embedding.hidden(),
            });
        }
        if weights.lm_head.n_out() != vocab || weights.lm_head.k_in() != hidden {
            return Err(NnError::Shape {
                expected: vocab * hidden,
                got: weights.lm_head.n_out() * weights.lm_head.k_in(),
            });
        }
        if weights.final_mixer.has_inject()
            || weights.final_mixer.hc_count() != hc
            || weights.final_mixer.hidden() != hidden
        {
            return Err(NnError::MissingConfig(
                "the final hyper-connection mixer must have no inject weights and match the model width"
                    .into(),
            ));
        }
        for (index, (layer, kind)) in weights.layers.iter().zip(&config.layer_types).enumerate() {
            let kind_ok = matches!(
                (&layer.mixer, kind),
                (Qwen4MoeMixer::DeltaNet(_), Qwen4MoeLayerType::DeltaNet)
                    | (
                        Qwen4MoeMixer::Attention(_),
                        Qwen4MoeLayerType::IndexedAttention
                    )
            );
            let wants_ple = config
                .ple
                .as_ref()
                .is_some_and(|ple| ple.ple_index_for_layer(index).is_some());
            if !kind_ok || wants_ple != layer.ple.is_some() {
                return Err(NnError::MissingConfig(format!(
                    "decoder layer {index} disagrees with the config's layer kind or PLE placement"
                )));
            }
            for connection in [&layer.attn_hyper_connection, &layer.mlp_hyper_connection] {
                if !connection.has_inject()
                    || connection.hc_count() != hc
                    || connection.hidden() != hidden
                {
                    return Err(NnError::MissingConfig(format!(
                        "decoder layer {index} has a hyper-connection of the wrong geometry"
                    )));
                }
            }
            if layer.moe.router().hidden() != hidden {
                return Err(NnError::Shape {
                    expected: hidden,
                    got: layer.moe.router().hidden(),
                });
            }
        }
        Ok(Self {
            config: config.clone(),
            weights,
            backend,
            identity: Arc::new(RunnerIdentity),
            dense_context_limit: config.indexer.budget as usize,
            indexers: Vec::new(),
        })
    }

    /// Bind one QSA indexer per decoder layer: `Some` on exactly the attention
    /// layers, each of the config's indexer geometry. Caches made afterwards may
    /// exceed the indexer budget, up to `max_position_embeddings`.
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] when the list does not match the layer kinds or
    /// an indexer's geometry disagrees with the config.
    pub fn with_qsa_indexers(
        mut self,
        indexers: Vec<Option<Qwen4QsaIndexer>>,
    ) -> Result<Self, NnError> {
        let geometry = crate::layers::Qwen4QsaGeometry::from_config(&self.config)?;
        if indexers.len() != self.weights.layers.len() {
            return Err(NnError::MissingConfig(format!(
                "{} QSA indexers for {} decoder layers",
                indexers.len(),
                self.weights.layers.len()
            )));
        }
        for (index, (indexer, layer)) in indexers.iter().zip(&self.weights.layers).enumerate() {
            let attention = matches!(layer.mixer, Qwen4MoeMixer::Attention(_));
            match indexer {
                Some(indexer) if attention && *indexer.geometry() == geometry => {}
                None if !attention => {}
                _ => {
                    return Err(NnError::MissingConfig(format!(
                        "decoder layer {index}: a QSA indexer of the config's geometry is \
                         required on every attention layer and only there"
                    )));
                }
            }
        }
        self.indexers = indexers;
        Ok(self)
    }

    /// Whether QSA indexers are bound (contexts past the budget are allowed).
    #[must_use]
    pub fn has_qsa_indexers(&self) -> bool {
        !self.indexers.is_empty()
    }

    /// The bound config.
    #[must_use]
    pub const fn config(&self) -> &Qwen4MoeTextConfig {
        &self.config
    }

    /// Longest context for which dense attention equals QSA (`indexer_budget`).
    #[must_use]
    pub const fn dense_context_limit(&self) -> usize {
        self.dense_context_limit
    }

    /// A fresh cache for up to `max_context` tokens.
    ///
    /// # Errors
    /// [`NnError::MissingConfig`] when `max_context` exceeds the QSA budget and
    /// no indexers are bound (past it the indexer selects a subset of tokens), or
    /// exceeds `max_position_embeddings`. Propagates cache allocation errors.
    pub fn new_cache(&self, max_context: usize) -> Result<Qwen4MoeCache, NnError> {
        if self.has_qsa_indexers() {
            let limit = self.config.max_position_embeddings as usize;
            if max_context == 0 || max_context > limit {
                return Err(NnError::MissingConfig(format!(
                    "Qwen4 QSA cache of {max_context} tokens must be in 1..={limit}"
                )));
            }
        } else if max_context == 0 || max_context > self.dense_context_limit {
            return Err(NnError::MissingConfig(format!(
                "Qwen4 indexed attention is implemented densely, which equals QSA only while the \
                 context fits the indexer budget of {} tokens; requested a {max_context}-token cache",
                self.dense_context_limit
            )));
        }
        let mut layers = Vec::with_capacity(self.weights.layers.len());
        let mut ple = Vec::with_capacity(self.weights.layers.len());
        for layer in &self.weights.layers {
            layers.push(match &layer.mixer {
                Qwen4MoeMixer::DeltaNet(mixer) => LayerCache::DeltaNet(mixer.new_cache()?),
                Qwen4MoeMixer::Attention(mixer) => {
                    LayerCache::Attention(mixer.new_cache(max_context)?)
                }
            });
            ple.push(layer.ple.as_ref().map(Qwen4Ple::new_cache));
        }
        let indexers = self
            .indexers
            .iter()
            .map(|indexer| {
                indexer
                    .as_ref()
                    .map(|indexer| indexer.new_cache(max_context))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Qwen4MoeCache {
            identity: Arc::clone(&self.identity),
            layers,
            ple,
            indexers,
            len: 0,
            max_context,
            poisoned: false,
        })
    }

    /// Consume `tokens` (a prefill, or one decode step) and return the logits of
    /// the last one (`vocab` values).
    ///
    /// # Errors
    /// See [`Self::forward_all`].
    pub fn forward_last(
        &self,
        tokens: &[u32],
        cache: &mut Qwen4MoeCache,
    ) -> Result<Vec<f32>, NnError> {
        self.forward(tokens, cache, false)
    }

    /// Consume `tokens` and return every position's logits, `[tokens, vocab]`.
    ///
    /// # Errors
    /// [`NnError::Shape`] for an empty input or one that overruns the cache,
    /// [`NnError::Backend`] for a cache of another runner or one poisoned by an
    /// earlier failure; layer errors. A failure poisons the cache.
    pub fn forward_all(
        &self,
        tokens: &[u32],
        cache: &mut Qwen4MoeCache,
    ) -> Result<Vec<f32>, NnError> {
        self.forward(tokens, cache, true)
    }

    fn forward(
        &self,
        tokens: &[u32],
        cache: &mut Qwen4MoeCache,
        all_logits: bool,
    ) -> Result<Vec<f32>, NnError> {
        if !Arc::ptr_eq(&cache.identity, &self.identity) {
            return Err(NnError::Backend(
                "Qwen4 cache belongs to another runner".into(),
            ));
        }
        if cache.poisoned {
            return Err(NnError::Backend(
                "Qwen4 cache was poisoned by an earlier failed forward".into(),
            ));
        }
        let m = tokens.len();
        if m == 0 {
            return Err(NnError::Shape {
                expected: 1,
                got: 0,
            });
        }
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
        let result = self.run(tokens, cache, all_logits);
        match result {
            Ok(logits) => {
                cache.len = end;
                Ok(logits)
            }
            Err(error) => {
                cache.poisoned = true;
                Err(error)
            }
        }
    }

    fn run(
        &self,
        tokens: &[u32],
        cache: &mut Qwen4MoeCache,
        all_logits: bool,
    ) -> Result<Vec<f32>, NnError> {
        let backend = self.backend.as_ref();
        let m = tokens.len();
        let hidden = self.config.hidden_size as usize;
        let hc = self.config.hyper_connection.hc_count as usize;
        let vocab = self.config.vocab_size as usize;
        let positions: Vec<usize> = (cache.len..cache.len + m).collect();

        let mut embedded = vec![0.0f32; m * hidden];
        for (&token, row) in tokens.iter().zip(embedded.chunks_exact_mut(hidden)) {
            self.weights.embedding.gather(token, row)?;
        }
        let mut x = vec![0.0f32; m * hc * hidden];
        Qwen4HyperConnection::init_streams(hc, hidden, &embedded, m, &mut x)?;
        drop(embedded);

        let mut u = vec![0.0f32; m * hidden];
        let mut y = vec![0.0f32; m * hidden];
        let mut inject = vec![0.0f32; m * hc];
        for (index, ((layer, layer_cache), ple_cache)) in self
            .weights
            .layers
            .iter()
            .zip(cache.layers.iter_mut())
            .zip(cache.ple.iter_mut())
            .enumerate()
        {
            if let (Some(ple), Some(ple_cache)) = (&layer.ple, ple_cache.as_mut()) {
                ple.forward(backend, tokens, &mut x, ple_cache)?;
            }

            layer
                .attn_hyper_connection
                .mix(backend, &x, m, &mut u, Some(&mut inject))?;
            match (&layer.mixer, layer_cache) {
                (Qwen4MoeMixer::DeltaNet(mixer), LayerCache::DeltaNet(state)) => {
                    mixer.forward(backend, &u, m, state, &mut y)?;
                }
                (Qwen4MoeMixer::Attention(mixer), LayerCache::Attention(state)) => {
                    match (
                        self.indexers.get(index).and_then(Option::as_ref),
                        cache.indexers.get_mut(index).and_then(Option::as_mut),
                    ) {
                        (Some(indexer), Some(indexer_cache)) => {
                            let selections =
                                indexer.forward(backend, &u, &positions, indexer_cache)?;
                            mixer.forward_selected(
                                backend,
                                &u,
                                &positions,
                                state,
                                &selections,
                                &mut y,
                            )?;
                        }
                        _ => mixer.forward(backend, &u, &positions, state, &mut y)?,
                    }
                }
                _ => {
                    return Err(NnError::Backend(
                        "Qwen4 cache layer kind disagrees with the runner".into(),
                    ));
                }
            }
            layer.attn_hyper_connection.inject(&mut x, &y, &inject, m)?;

            layer
                .mlp_hyper_connection
                .mix(backend, &x, m, &mut u, Some(&mut inject))?;
            layer.moe.forward(backend, &u, m, &mut y)?;
            layer.mlp_hyper_connection.inject(&mut x, &y, &inject, m)?;
        }

        let (rows, state) = if all_logits {
            (m, &x[..])
        } else {
            (1, &x[(m - 1) * hc * hidden..])
        };
        let mut mixed = vec![0.0f32; rows * hidden];
        self.weights
            .final_mixer
            .final_mix(backend, state, rows, &mut mixed)?;
        let mut logits = vec![0.0f32; rows * vocab];
        self.weights
            .lm_head
            .forward(backend, &mixed, rows, &mut logits)?;
        Ok(logits)
    }
}
