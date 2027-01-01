//! Device bytes of a resident ternary decoder on the CUDA backend.
//!
//! Plain arithmetic, built without the `cuda` feature, so `tritium-serve
//! --identify` can size the `gpu` tier on any build. It mirrors the
//! allocations of `CudaBackend::build_decode_model`, the first decode-graph
//! capture and `CudaDecodeModel::prefill`; a change to any of them changes
//! this count. The CUDA context, loaded modules and allocator rounding are not
//! included.
//!
//! The count assumes the default settings: TQ2_0 weights (`TRITIUM_WEIGHTS`),
//! f32 KV (`TRITIUM_KV`), the f16 output head (`TRITIUM_LM_HEAD`) and no key
//! mirror (`TRITIUM_DECODE_EXPERIMENTS`). Where the card decides what is kept,
//! it takes the larger side.

/// TQ2_0 bytes per 256 trits: 64 packed bytes and an f16 block scale.
pub(crate) const TQ2_0_BLOCK_BYTES: u64 = 66;
/// Widest input the tiled decode GEMM accepts; caps the int8 activation buffer.
pub(crate) const TILED_K_MAX: u64 = 8_192;
/// `i32` control words the decode graph reads.
pub(crate) const CTRL_WORDS: u64 = 75;
/// One IMMA weight tile covers 8 rows and 32 columns in 64 bytes.
pub(crate) const IMMA_TILE: (u64, u64, u64) = (8, 32, 64);
/// The vocabulary the packed graph and its compressed head are built for.
const PACKED_VOCAB: u32 = 128_256;

/// The shape of a decoder as `CudaBackend::build_decode_model` receives it.
///
/// `u32` like the GGUF metadata it comes from, so every per-layer term fits in
/// `u128`; only the products over layers and the totals saturate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderShape {
    /// Transformer blocks.
    pub layers: u32,
    /// Hidden width.
    pub n_embd: u32,
    /// Query heads.
    pub n_head: u32,
    /// Key/value heads.
    pub n_head_kv: u32,
    /// Width of one head.
    pub head_dim: u32,
    /// Feed-forward width.
    pub n_ff: u32,
    /// Vocabulary rows.
    pub vocab: u32,
    /// KV positions the decoder is built for.
    pub max_ctx: u32,
}

/// Device bytes a decoder of some [`DecoderShape`] needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderBytes {
    /// Held from load to unload.
    pub resident: u64,
    /// Held while one prompt of `max_ctx` tokens is read, then freed.
    pub prompt: u64,
}

impl DecoderBytes {
    /// Most bytes held at once: resident plus one full-length prompt.
    #[must_use]
    pub const fn peak(&self) -> u64 {
        self.resident.saturating_add(self.prompt)
    }
}

impl DecoderShape {
    /// Device bytes of this decoder.
    #[must_use]
    pub fn device_bytes(&self) -> DecoderBytes {
        let [l, e, h, hkv, hd, f, v, c] = [
            self.layers,
            self.n_embd,
            self.n_head,
            self.n_head_kv,
            self.head_dim,
            self.n_ff,
            self.vocab,
            self.max_ctx,
        ]
        .map(u128::from);
        let (q, kv) = (h * hd, hkv * hd);
        let tq2 = |n: u128, k: u128| n * k.div_ceil(256) * u128::from(TQ2_0_BLOCK_BYTES);
        let scales = |n: u128| n * 4;
        // One bit per 256-trit block, rows padded to whole u32 words.
        let bitmap = |n: u128, k: u128| n * k.div_ceil(256).div_ceil(32) * 4;
        let (tile_n, tile_k, tile_bytes) = IMMA_TILE;
        let imma = |n: u128, k: u128| {
            n.div_ceil(tile_n.into()) * k.div_ceil(tile_k.into()) * u128::from(tile_bytes)
        };
        // q, k, v, o, gate, up, down as (rows, columns).
        let projections = [(q, e), (kv, e), (kv, e), (e, q), (f, e), (f, e), (e, f)];
        // The decode graph's own copies of q‖k‖v and gate‖up.
        let fused = [(q + 2 * kv, e), (2 * f, e)];

        let layer = projections
            .iter()
            .map(|&(n, k)| tq2(n, k) + scales(n))
            .sum::<u128>()
            + fused
                .iter()
                .map(|&(n, k)| tq2(n, k) + scales(n) + bitmap(n, k))
                .sum::<u128>()
            // attention, attention-sub, feed-forward and feed-forward-sub norms
            + (2 * e + q + f) * 4
            // f32 K and V for every position
            + 2 * c * kv * 4;
        // The f32 table and the f16 copy the output head reads.
        let embedding = v * e * (4 + 2);
        let output_norm = e * 4;
        let rope = 2 * c * (hd / 2) * 4;
        let decode = (3 * e + 3 * q + (q + 2 * kv) + 2 * f + 2 * kv + 3 * f + h * c + v + 1) * 4
            + u128::from(TILED_K_MAX).min(f.max(q).max(e))
            + u128::from(CTRL_WORDS) * 4;
        // Each graph mode keeps its own extras, and the card picks the mode:
        // IMMA twins of the seven projections for prompts, or five-trit
        // decode rows and the compressed output head.
        let twins = l.saturating_mul(projections.iter().map(|&(n, k)| imma(n, k)).sum::<u128>());
        let packed = if self.packed_graph() && self.n_embd == 2560 {
            // Five-trit rows: 512 bytes for 2,560 columns, 1,408 for 6,912.
            let five = l * ((q + 2 * kv + 2 * f + e) * 512 + e * 1408);
            // The largest head layout (1,600 code bytes and an f32 scale per
            // row), plus an f32 bound per row.
            let head = v * (1600 + 4 + 4);
            five + head
        } else {
            0
        };
        let resident = [
            l.saturating_mul(layer),
            embedding,
            output_norm,
            rope,
            decode,
            twins.max(packed),
        ]
        .into_iter()
        .fold(0u128, u128::saturating_add);

        // A prompt as long as the context, read in one pass.
        let m = c;
        let prompt = (m * (2 * e + 2 * q + 2 * kv + 2 * f) // x, q, k, v, attention, projection, gate, up
            + m // activation scales
            + m * h * c // attention scores
            + v // logits
            + 2 * e) // last row and its norm
            * 4
            + m * f // int8 activations
            + 2 * m * 4; // token ids and positions
        let clamp = |bytes: u128| u64::try_from(bytes).unwrap_or(u64::MAX);
        DecoderBytes {
            resident: clamp(resident),
            prompt: clamp(prompt),
        }
    }

    /// Whether a card may build the packed decode graph for this shape
    /// (`experiments::graph_mode`; the card and settings decide the rest).
    fn packed_graph(&self) -> bool {
        let target = (
            self.n_embd,
            self.n_ff,
            self.n_head,
            self.n_head_kv,
            self.head_dim,
            self.layers,
        );
        self.vocab == PACKED_VOCAB
            && self.max_ctx <= 4096
            && matches!(
                target,
                (2560, 6912, 20, 5, 128, 30) | (768, 2048, 12, 3, 64, 8)
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BITNET_2B4T: DecoderShape = DecoderShape {
        layers: 30,
        n_embd: 2560,
        n_head: 20,
        n_head_kv: 5,
        head_dim: 128,
        n_ff: 6912,
        vocab: 128_256,
        max_ctx: 4096,
    };

    // Summed by hand from each allocation (docs/serving/engine-contract.md).
    #[test]
    fn bitnet_2b4t_matches_the_hand_count() {
        let bytes = BITNET_2B4T.device_bytes();
        let resident = 1_313_341_440 // f32 embedding
            + 656_670_720 // f16 embedding
            + 206_235_648 // five-bit head filter
            + 537_292_800 // TQ2_0 projections
            + 349_747_200 // fused qkv and gate/up
            + 418_775_040 // five-trit decode rows
            + 629_145_600 // f32 KV
            + 2_097_152 // RoPE tables
            + 1_761_280 // norms
            + 4_853_760 // per-channel scales
            + 2_119_680 // zero-block bitmaps
            + 1_068_080; // decode buffers
        assert_eq!(bytes.resident, resident);
        assert_eq!(bytes.prompt, 1_786_307_584);
        assert_eq!(bytes.peak(), resident + 1_786_307_584);
    }

    // Past 4,096 positions the packed graph is off on every card, so the IMMA
    // twins (0.25 bytes per weight) are counted instead.
    #[test]
    fn longer_contexts_count_the_imma_twins() {
        let shape = DecoderShape {
            max_ctx: 8192,
            ..BITNET_2B4T
        };
        let bytes = shape.device_bytes();
        assert_eq!(bytes.resident, 4_650_679_344);
        assert_eq!(bytes.prompt, 6_256_436_224);
    }

    #[test]
    fn absurd_metadata_saturates() {
        let shape = DecoderShape {
            layers: u32::MAX,
            n_embd: u32::MAX,
            n_head: u32::MAX,
            n_head_kv: u32::MAX,
            head_dim: u32::MAX,
            n_ff: u32::MAX,
            vocab: u32::MAX,
            max_ctx: u32::MAX,
        };
        let bytes = shape.device_bytes();
        assert_eq!(bytes.resident, u64::MAX);
        assert_eq!(bytes.peak(), u64::MAX);
    }
}
