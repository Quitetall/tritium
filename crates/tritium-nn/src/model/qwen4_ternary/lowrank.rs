//! The `lowrank-correction` checkpoint extension: a rank-`r` correction `U V`
//! beside a quantized linear, `y = W_hat x + U (V x)`.
//!
//! Written by `scripts/qwen4-ptq.py calibrate --lowrank-rank R`
//! (`tritium.torch.qwen4_corrections`): `U` and `V` are the activation-weighted
//! truncated SVD of `W - W_hat` (EoRA with the full input second moment for the
//! mixers and the shared expert, LQER with the diagonal for the routed experts).
//! A corrected linear `<stem>` (for example
//! `linear_attn.in_proj_qkv.weight`) keeps its planes (or Q8_0 codes) and gains
//!
//! * `<stem>.lowrank_u`: BF16 `[rows, r]`;
//! * `<stem>.lowrank_v`: BF16 `[r, cols]`;
//!
//! and a stacked expert tensor (`mlp.experts.gate_up_proj`) gains
//! `[E, rows, r]` / `[E, r, cols]`. The manifest lists
//! [`QWEN4_LOWRANK_EXTENSION`] in `extensions`; a layer file holding corrections
//! the manifest does not declare is refused, and an older reader refuses the
//! extension, so a correction is never silently dropped.
//!
//! [`Qwen4LowRankCorrection::apply`] is the host reference (`t = V x`, then
//! `y += U t`, f32); the resident executor runs the same two small GEMVs after
//! the projection.

use super::{NnError, Qwen4TernaryCheckpoint, missing};

/// The manifest extension for low-rank corrections.
pub const QWEN4_LOWRANK_EXTENSION: &str = "lowrank-correction";

/// Largest correction rank a reader accepts.
pub const QWEN4_LOWRANK_MAX_RANK: usize = 256;

/// Suffix of the `U` factor.
const U_SUFFIX: &str = ".lowrank_u";
/// Suffix of the `V` factor.
const V_SUFFIX: &str = ".lowrank_v";

/// A rank-`rank` correction of one linear, or of each expert of a stacked expert
/// tensor: expert `e` adds `U_e (V_e x)` to its output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4LowRankCorrection {
    /// Experts (1 for a plain linear).
    pub experts: usize,
    /// Output rows per expert.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
    /// The rank.
    pub rank: usize,
    /// bf16 bits `[experts, rows, rank]`.
    pub u: Vec<u16>,
    /// bf16 bits `[experts, rank, cols]`.
    pub v: Vec<u16>,
}

fn widen(bits: u16) -> f32 {
    half::bf16::from_bits(bits).to_f32()
}

impl Qwen4LowRankCorrection {
    /// A correction from its factors.
    ///
    /// # Errors
    /// A rank outside `1..=`[`QWEN4_LOWRANK_MAX_RANK`] or factors of the wrong length.
    pub fn new(
        experts: usize,
        rows: usize,
        cols: usize,
        rank: usize,
        u: Vec<u16>,
        v: Vec<u16>,
    ) -> Result<Self, NnError> {
        if experts == 0
            || rows == 0
            || cols == 0
            || !(1..=QWEN4_LOWRANK_MAX_RANK).contains(&rank)
            || u.len() != experts * rows * rank
            || v.len() != experts * rank * cols
        {
            return Err(NnError::MissingTensor(format!(
                "low-rank correction {experts}x{rows}x{cols} rank {rank}: {} U / {} V values",
                u.len(),
                v.len()
            )));
        }
        Ok(Self {
            experts,
            rows,
            cols,
            rank,
            u,
            v,
        })
    }

    /// Host reference of expert `expert`'s correction: `y += U (V x)` with
    /// `x [cols]`, `y [rows]`. `t_j = sum_c V[j, c] x[c]` and then
    /// `y_r += sum_j U[r, j] t_j`, each accumulated in f32 in index order.
    ///
    /// # Errors
    /// An expert out of range or buffers of the wrong length.
    pub fn apply(&self, expert: usize, x: &[f32], y: &mut [f32]) -> Result<(), NnError> {
        if expert >= self.experts || x.len() != self.cols || y.len() != self.rows {
            return Err(NnError::Shape {
                expected: self.cols,
                got: x.len(),
            });
        }
        let v = &self.v[expert * self.rank * self.cols..][..self.rank * self.cols];
        let u = &self.u[expert * self.rows * self.rank..][..self.rows * self.rank];
        let t: Vec<f32> = v
            .chunks_exact(self.cols)
            .map(|row| {
                row.iter()
                    .zip(x)
                    .fold(0.0f32, |acc, (&w, &x)| widen(w).mul_add(x, acc))
            })
            .collect();
        for (out, row) in y.iter_mut().zip(u.chunks_exact(self.rank)) {
            *out += row
                .iter()
                .zip(&t)
                .fold(0.0f32, |acc, (&w, &t)| widen(w).mul_add(t, acc));
        }
        Ok(())
    }

    /// Add the dense `U V` of every expert into `dense [experts * rows, cols]`
    /// (the folded form: `W_hat + U V`), f32.
    ///
    /// # Errors
    /// A buffer of the wrong length.
    pub fn fold_into(&self, dense: &mut [f32]) -> Result<(), NnError> {
        if dense.len() != self.experts * self.rows * self.cols {
            return Err(NnError::Shape {
                expected: self.experts * self.rows * self.cols,
                got: dense.len(),
            });
        }
        for expert in 0..self.experts {
            let v = &self.v[expert * self.rank * self.cols..][..self.rank * self.cols];
            let u = &self.u[expert * self.rows * self.rank..][..self.rows * self.rank];
            let block = &mut dense[expert * self.rows * self.cols..][..self.rows * self.cols];
            for (out_row, u_row) in block
                .chunks_exact_mut(self.cols)
                .zip(u.chunks_exact(self.rank))
            {
                for (&weight, v_row) in u_row.iter().zip(v.chunks_exact(self.cols)) {
                    let weight = widen(weight);
                    for (out, &value) in out_row.iter_mut().zip(v_row) {
                        *out = weight.mul_add(widen(value), *out);
                    }
                }
            }
        }
        Ok(())
    }

    /// Stored (and device) bytes: both bf16 factors.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        2 * (self.u.len() + self.v.len())
    }
}

impl Qwen4TernaryCheckpoint {
    /// Whether the manifest declares [`QWEN4_LOWRANK_EXTENSION`].
    #[must_use]
    pub const fn has_lowrank_corrections(&self) -> bool {
        self.lowrank
    }

    /// The correction of linear `stem` of layer `layer` (`<stem>.lowrank_u` /
    /// `.lowrank_v`, `[rows, r]` / `[r, cols]`), or `None` if it has none.
    ///
    /// # Errors
    /// Corrections the manifest does not declare, or factors of the wrong dtype or
    /// geometry.
    pub fn lowrank(
        &self,
        layer: usize,
        stem: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Qwen4LowRankCorrection>, NnError> {
        self.lowrank_stacked(layer, stem, None, rows, cols)
    }

    /// The per-expert correction of stacked expert tensor `stem`
    /// (`[experts, rows, r]` / `[experts, r, cols]`), or `None`.
    ///
    /// # Errors
    /// As [`Self::lowrank`].
    pub fn lowrank_experts(
        &self,
        layer: usize,
        stem: &str,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Qwen4LowRankCorrection>, NnError> {
        self.lowrank_stacked(layer, stem, Some(experts), rows, cols)
    }

    fn lowrank_stacked(
        &self,
        layer: usize,
        stem: &str,
        experts: Option<usize>,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Qwen4LowRankCorrection>, NnError> {
        let file = self.layer(layer)?;
        let name = format!("model.language_model.layers.{layer}.{stem}");
        let u_name = format!("{name}{U_SUFFIX}");
        let v_name = format!("{name}{V_SUFFIX}");
        let (Some(u_entry), v_entry) = (file.entries.get(&u_name), file.entries.get(&v_name))
        else {
            if file.entries.contains_key(&v_name) {
                return Err(missing(&u_name));
            }
            return Ok(None);
        };
        if !self.lowrank {
            return Err(NnError::MissingConfig(format!(
                "{name} carries a low-rank correction but the manifest does not declare \
                 the {QWEN4_LOWRANK_EXTENSION} extension"
            )));
        }
        v_entry.ok_or_else(|| missing(&v_name))?;
        let rank = *u_entry.shape.last().ok_or_else(|| missing(&u_name))?;
        let lead: Vec<usize> = experts.into_iter().collect();
        let shape = |tail: [usize; 2]| [lead.as_slice(), &tail[..]].concat();
        let u = file.u16s(&u_name, "BF16", &shape([rows, rank]))?;
        let v = file.u16s(&v_name, "BF16", &shape([rank, cols]))?;
        Qwen4LowRankCorrection::new(experts.unwrap_or(1), rows, cols, rank, u, v).map(Some)
    }
}

/// Upload every correction of decoder layer `layer` for the resident executor
/// (none unless the manifest declares [`QWEN4_LOWRANK_EXTENSION`]).
///
/// # Errors
/// A malformed correction or a device error.
#[cfg(feature = "cuda")]
pub(super) fn resident_corrections(
    checkpoint: &Qwen4TernaryCheckpoint,
    cuda: &tritium_cuda::CudaBackend,
    layer: usize,
) -> Result<Vec<tritium_cuda::Qwen4ResidentCorrection>, NnError> {
    use crate::qwen4_moe_config::Qwen4MoeLayerType;
    use std::sync::Arc;
    use tritium_cuda::{Qwen4LowRankTarget as Target, Qwen4ResidentCorrection};

    if !checkpoint.lowrank {
        return Ok(Vec::new());
    }
    let text = checkpoint.text();
    let h = text.hidden_size as usize;
    let experts = text.moe.num_experts as usize;
    let inter = text.moe.moe_intermediate_size as usize;
    let dn = &text.delta_net;
    let key_width = (dn.num_key_heads * dn.key_head_dim) as usize;
    let value_width = (dn.num_value_heads * dn.value_head_dim) as usize;
    let fa = &text.full_attention;
    let query_width = (fa.num_heads * fa.head_dim) as usize;
    let kv_width = (fa.num_key_value_heads * fa.head_dim) as usize;
    // (target, stem, stacked experts, rows, cols)
    let mut sites: Vec<(Target, &str, Option<usize>, usize, usize)> = if matches!(
        text.layer_types.get(layer),
        Some(Qwen4MoeLayerType::DeltaNet)
    ) {
        vec![
            (
                Target::DeltaNetQkv,
                "linear_attn.in_proj_qkv.weight",
                None,
                2 * key_width + value_width,
                h,
            ),
            (
                Target::DeltaNetZ,
                "linear_attn.in_proj_z.weight",
                None,
                value_width,
                h,
            ),
            (
                Target::DeltaNetOut,
                "linear_attn.out_proj.weight",
                None,
                h,
                value_width,
            ),
        ]
    } else {
        vec![
            (
                Target::AttentionQ,
                "self_attn.q_proj.weight",
                None,
                2 * query_width,
                h,
            ),
            (
                Target::AttentionK,
                "self_attn.k_proj.weight",
                None,
                kv_width,
                h,
            ),
            (
                Target::AttentionV,
                "self_attn.v_proj.weight",
                None,
                kv_width,
                h,
            ),
            (
                Target::AttentionO,
                "self_attn.o_proj.weight",
                None,
                h,
                query_width,
            ),
        ]
    };
    sites.extend([
        (
            Target::SharedGate,
            "mlp.shared_expert.gate_proj.weight",
            None,
            inter,
            h,
        ),
        (
            Target::SharedUp,
            "mlp.shared_expert.up_proj.weight",
            None,
            inter,
            h,
        ),
        (
            Target::SharedDown,
            "mlp.shared_expert.down_proj.weight",
            None,
            h,
            inter,
        ),
        (
            Target::ExpertsGateUp,
            "mlp.experts.gate_up_proj",
            Some(experts),
            2 * inter,
            h,
        ),
        (
            Target::ExpertsDown,
            "mlp.experts.down_proj",
            Some(experts),
            h,
            inter,
        ),
    ]);
    let mut out = Vec::new();
    for (target, stem, stacked, rows, cols) in sites {
        let correction = match stacked {
            None => checkpoint.lowrank(layer, stem, rows, cols)?,
            Some(experts) => checkpoint.lowrank_experts(layer, stem, experts, rows, cols)?,
        };
        if let Some(correction) = correction {
            let tensor = cuda
                .upload_qwen4_lowrank(
                    correction.experts,
                    rows,
                    cols,
                    correction.rank,
                    &correction.u,
                    &correction.v,
                )
                .map_err(|error| NnError::Backend(error.to_string()))?;
            out.push(Qwen4ResidentCorrection {
                target,
                tensor: Arc::new(tensor),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{QWEN4_Q8_EXTENSION, QWEN4_TERNARY_FORMAT};
    use super::*;
    use serde_json::{Value, json};
    use std::path::Path;

    const CONFIG: &str = include_str!("../../../tests/fixtures/qwen4-35b-a3b-config.json");
    const ROWS: usize = 6;
    const COLS: usize = 256;
    const RANK: usize = 3;
    const EXPERTS: usize = 2;

    fn safetensors(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
            );
            offset += bytes.len();
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        for (_, _, _, bytes) in tensors {
            out.extend(bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    fn bf16_bits(count: usize, seed: u32) -> Vec<u16> {
        (0..count)
            .map(|i| {
                let value = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 20)
                    as f32
                    / 4096.0
                    - 0.5;
                half::bf16::from_f32(value * 0.1).to_bits()
            })
            .collect()
    }

    fn le(bits: &[u16]) -> Vec<u8> {
        bits.iter().flat_map(|bits| bits.to_le_bytes()).collect()
    }

    /// One DeltaNet layer: `out_proj` (1-plane ternary) with a rank-3 correction,
    /// and rank-3 corrections of the two stacked routed-expert tensors.
    fn write(dir: &Path, extensions: &Value, corrections: bool) {
        let source = dir.join("source");
        std::fs::create_dir_all(&source).unwrap();
        let mut config: Value = serde_json::from_str(CONFIG).unwrap();
        config["text_config"]["num_hidden_layers"] = json!(1);
        config["text_config"]["layer_types"] = json!(["linear_attention"]);
        config["text_config"]["ple_layer_ids"] = json!([]);
        std::fs::write(source.join("config.json"), config.to_string()).unwrap();
        let p = "model.language_model.layers.0";
        let mut tensors = vec![
            (
                format!("{p}.linear_attn.out_proj.weight.trits_d2"),
                "U8",
                vec![1, ROWS, COLS / 4],
                vec![0b0110_0110; ROWS * COLS / 4],
            ),
            (
                format!("{p}.linear_attn.out_proj.weight.scales"),
                "F16",
                vec![1, ROWS, COLS / 128],
                half::f16::from_f32(0.5)
                    .to_le_bytes()
                    .repeat(ROWS * COLS / 128),
            ),
        ];
        if corrections {
            tensors.extend([
                (
                    format!("{p}.linear_attn.out_proj.weight.lowrank_u"),
                    "BF16",
                    vec![ROWS, RANK],
                    le(&bf16_bits(ROWS * RANK, 1)),
                ),
                (
                    format!("{p}.linear_attn.out_proj.weight.lowrank_v"),
                    "BF16",
                    vec![RANK, COLS],
                    le(&bf16_bits(RANK * COLS, 2)),
                ),
                (
                    format!("{p}.mlp.experts.down_proj.lowrank_u"),
                    "BF16",
                    vec![EXPERTS, ROWS, RANK],
                    le(&bf16_bits(EXPERTS * ROWS * RANK, 3)),
                ),
                (
                    format!("{p}.mlp.experts.down_proj.lowrank_v"),
                    "BF16",
                    vec![EXPERTS, RANK, COLS],
                    le(&bf16_bits(EXPERTS * RANK * COLS, 4)),
                ),
            ]);
        }
        safetensors(&dir.join("layer-00.safetensors"), &tensors);
        safetensors(&dir.join("preserved.safetensors"), &[]);
        std::fs::write(
            dir.join("tritium-ternary.json"),
            json!({
                "format": QWEN4_TERNARY_FORMAT,
                "source": source.to_str().unwrap(),
                "group_size": 128,
                "scale_dtype": "float16",
                "planes": 1,
                "extensions": extensions,
            })
            .to_string(),
        )
        .unwrap();
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen4-lowrank-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn corrections_read_and_apply_like_the_folded_dense_weight() {
        let dir = scratch("read");
        write(&dir, &json!([QWEN4_LOWRANK_EXTENSION]), true);
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert!(checkpoint.has_lowrank_corrections());
        let stem = "linear_attn.out_proj.weight";
        let correction = checkpoint.lowrank(0, stem, ROWS, COLS).unwrap().unwrap();
        assert_eq!((correction.experts, correction.rank), (1, RANK));
        assert_eq!(correction.u, bf16_bits(ROWS * RANK, 1));
        assert_eq!(correction.bytes(), 2 * RANK * (ROWS + COLS));

        // W_hat x + U (V x) (two small GEMVs) == (W_hat + U V) x (folded).
        let base = checkpoint
            .linear(0, stem, ROWS, COLS)
            .unwrap()
            .dequantize()
            .unwrap();
        let x: Vec<f32> = (0..COLS)
            .map(|i| ((i * 37) % 23) as f32 / 23.0 - 0.4)
            .collect();
        let gemv = |w: &[f32]| -> Vec<f32> {
            w.as_chunks::<COLS>()
                .0
                .iter()
                .map(|row| row.iter().zip(&x).map(|(w, x)| w * x).sum())
                .collect()
        };
        let mut two_gemvs = gemv(&base);
        correction.apply(0, &x, &mut two_gemvs).unwrap();
        let mut folded = base.clone();
        correction.fold_into(&mut folded).unwrap();
        let folded = gemv(&folded);
        for (a, b) in two_gemvs.iter().zip(&folded) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
        }
        assert_ne!(two_gemvs, gemv(&base), "the correction changed nothing");

        // Stacked experts: expert e's slice of the fold is expert e's apply.
        let experts = checkpoint
            .lowrank_experts(0, "mlp.experts.down_proj", EXPERTS, ROWS, COLS)
            .unwrap()
            .unwrap();
        let mut dense = vec![0.0f32; EXPERTS * ROWS * COLS];
        experts.fold_into(&mut dense).unwrap();
        for expert in 0..EXPERTS {
            let mut y = vec![0.0f32; ROWS];
            experts.apply(expert, &x, &mut y).unwrap();
            let want = gemv(&dense[expert * ROWS * COLS..][..ROWS * COLS]);
            for (a, b) in y.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
            }
        }
        // Uncorrected tensors have none; the wrong geometry is refused.
        assert!(
            checkpoint
                .lowrank(0, "linear_attn.in_proj_z.weight", ROWS, COLS)
                .unwrap()
                .is_none()
        );
        assert!(checkpoint.lowrank(0, stem, ROWS, COLS / 2).is_err());
        assert!(
            checkpoint
                .lowrank_experts(0, "mlp.experts.down_proj", 3, ROWS, COLS)
                .is_err()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn undeclared_corrections_and_unknown_extensions_are_refused() {
        // Corrections in the layer file but no extension in the manifest.
        let dir = scratch("undeclared");
        write(&dir, &json!([]), true);
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert!(!checkpoint.has_lowrank_corrections());
        assert!(
            checkpoint
                .lowrank(0, "linear_attn.out_proj.weight", ROWS, COLS)
                .is_err()
        );
        std::fs::remove_dir_all(&dir).unwrap();

        // Both known extensions together open; an unknown one beside them does not.
        let dir = scratch("known");
        write(
            &dir,
            &json!([QWEN4_Q8_EXTENSION, QWEN4_LOWRANK_EXTENSION]),
            false,
        );
        let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
        assert!(
            checkpoint
                .lowrank(0, "linear_attn.out_proj.weight", ROWS, COLS)
                .unwrap()
                .is_none()
        );
        std::fs::remove_dir_all(&dir).unwrap();
        let dir = scratch("unknown");
        write(
            &dir,
            &json!([QWEN4_LOWRANK_EXTENSION, "lowrank-correction-v2"]),
            true,
        );
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn malformed_corrections_are_refused() {
        assert!(Qwen4LowRankCorrection::new(1, 2, 4, 0, vec![], vec![]).is_err());
        assert!(
            Qwen4LowRankCorrection::new(
                1,
                2,
                4,
                QWEN4_LOWRANK_MAX_RANK + 1,
                vec![0; 2 * (QWEN4_LOWRANK_MAX_RANK + 1)],
                vec![0; 4 * (QWEN4_LOWRANK_MAX_RANK + 1)]
            )
            .is_err()
        );
        assert!(Qwen4LowRankCorrection::new(1, 2, 4, 1, vec![0; 2], vec![0; 3]).is_err());
        let correction = Qwen4LowRankCorrection::new(1, 2, 4, 1, vec![0; 2], vec![0; 4]).unwrap();
        assert!(correction.apply(1, &[0.0; 4], &mut [0.0; 2]).is_err());
        assert!(correction.apply(0, &[0.0; 3], &mut [0.0; 2]).is_err());
        assert!(correction.fold_into(&mut [0.0; 7]).is_err());
    }
}
