//! The `hadamard-rotation` extension of the Qwen4 ternary PTQ checkpoint
//! (`docs/research/qwen4-rotation-2026-12-09.md`, written by
//! `tritium.torch.qwen4_rotation`).
//!
//! A rotated linear `y = W x` stores the planes of `W R^T` and is run as
//! `(W R^T)(R x)`, with `R = H_block D` orthogonal:
//!
//! * `D` is a +/-1 diagonal over the `width` input columns: column `i` gets the
//!   sign of the top bit of the `i`-th SplitMix64 output of the recorded `seed`
//!   (generator `splitmix64-msb`: `state += 0x9E3779B97F4A7C15`, then the
//!   SplitMix64 mix; `-1` if the top bit is set);
//! * `H_block` is the normalized Sylvester-Walsh-Hadamard transform applied to
//!   every `block`-wide slice (`block` a power of two dividing `width`).
//!
//! `R x` is [`SignedBlockHadamard::rotate`] (signs, then the butterfly) and the
//! input-basis weight row is `R^T w' = D (H w')`, [`SignedBlockHadamard::unrotate`].
//! The manifest lists the extension and gives each rotated tensor's entry a
//! `rotation` record `{kind: "hadamard", block, seed, sign_generator, width}`.
//! Tensor names and bytes are those of the base format. A reader that does not
//! know the extension must refuse the checkpoint (the planes are not `W`).

use std::collections::HashMap;

use serde_json::{Value, json};
use tritium_format::expert_extra_planes::EXTRA_PLANE_SUFFIX;

use crate::error::NnError;
use crate::layers::SignedBlockHadamard;

/// The manifest extension of rotated checkpoints.
pub const QWEN4_ROTATION_EXTENSION: &str = "hadamard-rotation";
/// The rotation kind this reader knows: signed block Walsh-Hadamard.
pub const QWEN4_ROTATION_KIND: &str = "hadamard";
/// The sign generator this reader knows.
pub const QWEN4_ROTATION_SIGN_GENERATOR: &str = "splitmix64-msb";

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The `width` signs of `D` for `seed` (generator `splitmix64-msb`).
#[must_use]
pub fn qwen4_rotation_signs(seed: u64, width: usize) -> Vec<f32> {
    let mut state = seed;
    (0..width)
        .map(|_| {
            state = state.wrapping_add(GOLDEN);
            if splitmix64_mix(state) >> 63 == 1 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

/// One input rotation `R = H_block D` of a rotated linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Qwen4InputRotation {
    width: usize,
    block: usize,
    seed: u64,
}

impl Qwen4InputRotation {
    /// `R` over `width` columns in `block`-wide Walsh-Hadamard slices.
    ///
    /// # Errors
    /// `block` is not a power of two dividing a positive `width`.
    pub fn new(width: usize, block: usize, seed: u64) -> Result<Self, NnError> {
        if width == 0 || !block.is_power_of_two() || !width.is_multiple_of(block) {
            return Err(NnError::MissingConfig(format!(
                "a rotation block of {block} over {width} columns is not a power of two dividing \
                 the width"
            )));
        }
        Ok(Self { width, block, seed })
    }

    /// Parse a manifest `rotation` record of a tensor with `width` input columns.
    ///
    /// # Errors
    /// An unknown kind or sign generator, a missing field, or a recorded width
    /// other than `width`.
    pub fn from_record(record: &Value, width: usize) -> Result<Self, NnError> {
        if record["kind"].as_str() != Some(QWEN4_ROTATION_KIND) {
            return Err(NnError::MissingConfig(format!(
                "unsupported rotation kind {}",
                record["kind"]
            )));
        }
        if record["sign_generator"].as_str() != Some(QWEN4_ROTATION_SIGN_GENERATOR) {
            return Err(NnError::MissingConfig(format!(
                "unsupported rotation sign generator {}",
                record["sign_generator"]
            )));
        }
        if let Some(recorded) = record.get("width")
            && recorded.as_u64() != u64::try_from(width).ok()
        {
            return Err(NnError::MissingConfig(format!(
                "rotation width {recorded} does not match the tensor's {width} columns"
            )));
        }
        let block = record["block"]
            .as_u64()
            .and_then(|block| usize::try_from(block).ok())
            .ok_or_else(|| NnError::MissingConfig("rotation record has no block".into()))?;
        let seed = record["seed"]
            .as_u64()
            .ok_or_else(|| NnError::MissingConfig("rotation record has no u64 seed".into()))?;
        Self::new(width, block, seed)
    }

    /// The manifest record.
    #[must_use]
    pub fn record(&self) -> Value {
        json!({
            "kind": QWEN4_ROTATION_KIND,
            "block": self.block,
            "seed": self.seed,
            "sign_generator": QWEN4_ROTATION_SIGN_GENERATOR,
            "width": self.width,
        })
    }

    /// Input width.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Walsh-Hadamard block.
    #[must_use]
    pub const fn block(&self) -> usize {
        self.block
    }

    /// Sign seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// The diagonal of `D`.
    #[must_use]
    pub fn signs(&self) -> Vec<f32> {
        qwen4_rotation_signs(self.seed, self.width)
    }

    /// `R` as the host transform.
    ///
    /// # Errors
    /// Never for a rotation built by [`Self::new`].
    pub fn hadamard(&self) -> Result<SignedBlockHadamard, NnError> {
        SignedBlockHadamard::new(self.block, self.signs())
    }

    /// `x <- R x` for every `width`-long row of `rows` (the online activation
    /// transform, bit-identical to the device's `q35_signed_fwht_rows`).
    ///
    /// # Errors
    /// `rows` is not a whole number of rows.
    pub fn rotate_rows(&self, rows: &mut [f32]) -> Result<(), NnError> {
        let hadamard = self.hadamard()?;
        self.for_rows(rows, |row| hadamard.rotate(row))
    }

    /// `w' <- R^T w'` for every row of a stored `[rows, width]` weight: the
    /// weight in the input basis (`W = (W R^T) R`).
    ///
    /// # Errors
    /// `rows` is not a whole number of rows.
    pub fn unrotate_rows(&self, rows: &mut [f32]) -> Result<(), NnError> {
        let hadamard = self.hadamard()?;
        self.for_rows(rows, |row| hadamard.unrotate(row))
    }

    fn for_rows(
        &self,
        rows: &mut [f32],
        mut each: impl FnMut(&mut [f32]) -> Result<(), NnError>,
    ) -> Result<(), NnError> {
        if !rows.len().is_multiple_of(self.width) {
            return Err(NnError::Shape {
                expected: rows.len().next_multiple_of(self.width),
                got: rows.len(),
            });
        }
        rows.chunks_exact_mut(self.width).try_for_each(&mut each)
    }
}

/// Per-layer `{layer-relative tensor name: rotation}` of a manifest. Empty maps
/// when the manifest has no rotation records.
///
/// # Errors
/// Records without the extension declared, a malformed record, a record on a
/// Q8_0 linear, or a layer index past `layer_count`.
pub(crate) fn manifest_rotations(
    manifest: &Value,
    layer_count: usize,
) -> Result<Vec<HashMap<String, Qwen4InputRotation>>, NnError> {
    let declared = manifest["extensions"].as_array().is_some_and(|list| {
        list.iter()
            .any(|extension| extension.as_str() == Some(QWEN4_ROTATION_EXTENSION))
    });
    let mut out = vec![HashMap::new(); layer_count];
    let Some(layers) = manifest["layers"].as_object() else {
        return Ok(out);
    };
    for (index, entries) in layers {
        let Some(entries) = entries.as_object() else {
            continue;
        };
        for (name, entry) in entries {
            let Some(record) = entry.get("rotation") else {
                continue;
            };
            if !declared {
                return Err(NnError::MissingConfig(format!(
                    "{name} has a rotation record but the manifest does not declare \
                     {QWEN4_ROTATION_EXTENSION}"
                )));
            }
            if entry["format"].as_str() == Some("q8_0") {
                return Err(NnError::MissingConfig(format!(
                    "{name}: a Q8_0 linear carries a rotation record"
                )));
            }
            if name.ends_with(EXTRA_PLANE_SUFFIX) {
                // Expert extra planes are planes of their stack's `W R^T`: they
                // take the stack's rotation. One of their own is not defined.
                return Err(NnError::MissingConfig(format!(
                    "{name}: expert extra planes carry a rotation record (they take their \
                     stack's rotation)"
                )));
            }
            let layer: usize = index
                .parse()
                .ok()
                .filter(|&layer| layer < layer_count)
                .ok_or_else(|| {
                    NnError::MissingConfig(format!("rotation records for unknown layer {index}"))
                })?;
            let width = entry["shape"]
                .as_array()
                .and_then(|shape| shape.last())
                .and_then(Value::as_u64)
                .and_then(|width| usize::try_from(width).ok())
                .ok_or_else(|| NnError::MissingConfig(format!("{name}: no shape")))?;
            let prefix = format!("model.language_model.layers.{layer}.");
            let stem = name.strip_prefix(&prefix).ok_or_else(|| {
                NnError::MissingConfig(format!("{name} is not a layer {layer} tensor"))
            })?;
            let rotation = Qwen4InputRotation::from_record(record, width)
                .map_err(|error| NnError::MissingConfig(format!("{name}: {error}")))?;
            out[layer].insert(stem.to_owned(), rotation);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first 16 signs of two seeds, as `tritium.torch.qwen4_rotation` pins them.
    const SEED0: [f32; 16] = [
        -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    ];
    const SEED_0123: [f32; 16] = [
        1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
    ];

    #[test]
    fn signs_match_the_python_writer() {
        assert_eq!(qwen4_rotation_signs(0, 16), SEED0);
        assert_eq!(qwen4_rotation_signs(0x0123_4567_89AB_CDEF, 16), SEED_0123);
        assert_eq!(
            qwen4_rotation_signs(7, 4096)[..100],
            qwen4_rotation_signs(7, 100)[..]
        );
    }

    fn sylvester(n: usize) -> Vec<f64> {
        let scale = 1.0 / (n as f64).sqrt();
        (0..n * n)
            .map(|index| {
                let (i, j) = (index / n, index % n);
                if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                }
            })
            .collect()
    }

    /// `R` as an explicit f64 `[width, width]` matrix.
    fn matrix(rotation: &Qwen4InputRotation) -> Vec<f64> {
        let (n, b) = (rotation.width(), rotation.block());
        let h = sylvester(b);
        let signs = rotation.signs();
        let mut r = vec![0.0f64; n * n];
        for (i, row) in r.chunks_exact_mut(n).enumerate() {
            let first = (i / b) * b;
            for (j, sign) in signs.iter().enumerate().skip(first).take(b) {
                row[j] = h[(i % b) * b + (j % b)] * f64::from(*sign);
            }
        }
        r
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn rotation_is_orthogonal_and_matches_the_host_transform() {
        for (width, block) in [(256, 256), (512, 128), (64, 8), (2048, 2048)] {
            let rotation = Qwen4InputRotation::new(width, block, 0xABCD + width as u64).unwrap();
            let r = matrix(&rotation);
            for i in (0..width).step_by(width / 16) {
                for j in 0..width {
                    let dot: f64 = (0..width)
                        .map(|k| r[i * width + k] * r[j * width + k])
                        .sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - expected).abs() < 1e-12, "{width}/{block} ({i},{j})");
                }
            }
            let mut state = width as u64;
            let x: Vec<f32> = (0..width).map(|_| lcg(&mut state) as f32).collect();
            let mut rotated = x.clone();
            rotation.rotate_rows(&mut rotated).unwrap();
            for (i, value) in rotated.iter().enumerate() {
                let reference: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(k, v)| r[i * width + k] * f64::from(*v))
                    .sum();
                assert!((f64::from(*value) - reference).abs() < 1e-5);
            }
            let mut back = rotated;
            rotation.unrotate_rows(&mut back).unwrap();
            for (a, b) in back.iter().zip(&x) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }

    /// `y = (W R^T)(R x)` equals `W x` in f64: the stored planes times the rotated
    /// activation are the original product.
    #[test]
    fn rotated_product_is_exact_in_f64() {
        let (rows, width) = (24usize, 512usize);
        let rotation = Qwen4InputRotation::new(width, 128, 99).unwrap();
        let r = matrix(&rotation);
        let mut state = 5u64;
        let mut w: Vec<f64> = (0..rows * width).map(|_| lcg(&mut state)).collect();
        for row in 0..rows {
            w[row * width + 17] *= 40.0; // an outlier column
        }
        let x: Vec<f64> = (0..width).map(|_| lcg(&mut state)).collect();
        // W R^T and R x.
        let stored: Vec<f64> = (0..rows * width)
            .map(|index| {
                let (row, j) = (index / width, index % width);
                (0..width)
                    .map(|k| w[row * width + k] * r[j * width + k])
                    .sum()
            })
            .collect();
        let rx: Vec<f64> = (0..width)
            .map(|i| (0..width).map(|k| r[i * width + k] * x[k]).sum())
            .collect();
        for row in 0..rows {
            let y: f64 = (0..width).map(|k| w[row * width + k] * x[k]).sum();
            let rotated: f64 = (0..width).map(|k| stored[row * width + k] * rx[k]).sum();
            assert!(
                (y - rotated).abs() <= 1e-11 * y.abs().max(1.0),
                "{row}: {y} vs {rotated}"
            );
        }
        // The host fold recovers W from the stored rows (f32 transform).
        let mut folded: Vec<f32> = stored.iter().map(|&value| value as f32).collect();
        rotation.unrotate_rows(&mut folded).unwrap();
        for (a, b) in folded.iter().zip(&w) {
            assert!((f64::from(*a) - b).abs() < 1e-4 * b.abs().max(1.0));
        }
    }

    #[test]
    fn records_round_trip_and_unknown_ones_are_refused() {
        let rotation = Qwen4InputRotation::new(4096, 4096, u64::MAX).unwrap();
        let record = rotation.record();
        assert_eq!(
            Qwen4InputRotation::from_record(&record, 4096).unwrap(),
            rotation
        );
        let mut other = record.clone();
        other["kind"] = json!("givens");
        assert!(Qwen4InputRotation::from_record(&other, 4096).is_err());
        let mut other = record.clone();
        other["sign_generator"] = json!("pcg32");
        assert!(Qwen4InputRotation::from_record(&other, 4096).is_err());
        assert!(Qwen4InputRotation::from_record(&record, 2048).is_err());
        let mut other = record;
        other["block"] = json!(96);
        assert!(Qwen4InputRotation::from_record(&other, 4096).is_err());
        assert!(Qwen4InputRotation::new(0, 1, 0).is_err());
        assert!(Qwen4InputRotation::new(384, 256, 0).is_err());
        let mut rows = vec![0.0f32; 100];
        assert!(
            Qwen4InputRotation::new(64, 64, 0)
                .unwrap()
                .rotate_rows(&mut rows)
                .is_err()
        );
    }

    /// A one-layer checkpoint whose `out_proj` (1 plane, 4x256) is stored rotated.
    fn write_rotated_checkpoint(dir: &std::path::Path, extensions: &Value, rotation: &Value) {
        use crate::model::QWEN4_TERNARY_FORMAT;
        let source = dir.join("source");
        std::fs::create_dir_all(&source).unwrap();
        let mut config: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4-35b-a3b-config.json"
        ))
        .unwrap();
        config["text_config"]["num_hidden_layers"] = json!(1);
        config["text_config"]["layer_types"] = json!(["linear_attention"]);
        config["text_config"]["ple_layer_ids"] = json!([]);
        std::fs::write(source.join("config.json"), config.to_string()).unwrap();
        let name = "model.language_model.layers.0.linear_attn.out_proj.weight";
        // Codes cycle -1, 0, +1 (D2 code = trit + 1, LSB first); scales vary per group.
        let trits: Vec<u8> = (0..4 * 256 / 4)
            .map(|i| {
                (0..4).fold(0u8, |byte, slot| {
                    byte | (u8::try_from((i * 4 + slot) % 3).unwrap() << (2 * slot))
                })
            })
            .collect();
        let scales: Vec<u8> = (0..4 * 2)
            .flat_map(|i| half::f16::from_f32(0.25 + 0.125 * i as f32).to_le_bytes())
            .collect();
        let entries = [
            (format!("{name}.trits_d2"), "U8", vec![1usize, 4, 64], trits),
            (format!("{name}.scales"), "F16", vec![1usize, 4, 2], scales),
        ];
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (tensor, dtype, shape, bytes) in &entries {
            header.insert(
                tensor.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
            );
            offset += bytes.len();
        }
        let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        for (_, _, _, bytes) in &entries {
            file.extend(bytes);
        }
        std::fs::write(dir.join("layer-00.safetensors"), file).unwrap();
        let mut empty = b"{}      ".to_vec();
        let mut preserved = (empty.len() as u64).to_le_bytes().to_vec();
        preserved.append(&mut empty);
        std::fs::write(dir.join("preserved.safetensors"), preserved).unwrap();
        std::fs::write(
            dir.join("tritium-ternary.json"),
            json!({
                "format": QWEN4_TERNARY_FORMAT,
                "source": source.to_str().unwrap(),
                "group_size": 128,
                "scale_dtype": "float16",
                "planes": 1,
                "extensions": extensions,
                "layers": {"0": {name: {"shape": [4, 256], "planes": 1, "rotation": rotation}}},
            })
            .to_string(),
        )
        .unwrap();
    }

    #[test]
    fn rotated_checkpoints_open_and_fold_to_the_input_basis() {
        use crate::model::{QWEN4_Q8_EXTENSION, Qwen4TernaryCheckpoint};
        let dir = std::env::temp_dir().join(format!("qwen4-rotation-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rotation = Qwen4InputRotation::new(256, 128, 0x5151).unwrap();
        let stem = "linear_attn.out_proj.weight";
        for extensions in [
            json!([QWEN4_ROTATION_EXTENSION]),
            json!([QWEN4_Q8_EXTENSION, QWEN4_ROTATION_EXTENSION]),
        ] {
            write_rotated_checkpoint(&dir, &extensions, &rotation.record());
            let checkpoint = Qwen4TernaryCheckpoint::open(&dir, None).unwrap();
            assert!(checkpoint.has_rotations());
            assert_eq!(checkpoint.rotation(0, stem), Some(rotation));
            assert_eq!(checkpoint.rotation(0, "linear_attn.in_proj_z.weight"), None);
            let stored = checkpoint
                .linear(0, stem, 4, 256)
                .unwrap()
                .dequantize()
                .unwrap();
            let folded = checkpoint.input_basis_weights(0, stem, 4, 256).unwrap();
            let mut expected = stored.clone();
            rotation.unrotate_rows(&mut expected).unwrap();
            assert_eq!(folded, expected);
            // The online transform: stored rows times R x equal folded rows times x.
            let mut state = 11u64;
            let x: Vec<f32> = (0..256).map(|_| lcg(&mut state) as f32).collect();
            let mut rx = x.clone();
            rotation.rotate_rows(&mut rx).unwrap();
            for row in 0..4 {
                let range = row * 256..(row + 1) * 256;
                let online: f64 = stored[range.clone()]
                    .iter()
                    .zip(&rx)
                    .map(|(w, v)| f64::from(*w) * f64::from(*v))
                    .sum();
                let reference: f64 = folded[range]
                    .iter()
                    .zip(&x)
                    .map(|(w, v)| f64::from(*w) * f64::from(*v))
                    .sum();
                assert!(
                    (online - reference).abs() < 1e-4,
                    "{row}: {online} vs {reference}"
                );
            }
        }
        // Undeclared records, unknown extensions and unknown kinds are refused.
        write_rotated_checkpoint(&dir, &json!([]), &rotation.record());
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        write_rotated_checkpoint(
            &dir,
            &json!([QWEN4_ROTATION_EXTENSION, "rotation-v9"]),
            &rotation.record(),
        );
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        let mut givens = rotation.record();
        givens["kind"] = json!("givens");
        write_rotated_checkpoint(&dir, &json!([QWEN4_ROTATION_EXTENSION]), &givens);
        assert!(Qwen4TernaryCheckpoint::open(&dir, None).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn manifest_records_are_parsed_per_layer() {
        let rotation = Qwen4InputRotation::new(256, 128, 3).unwrap();
        let entry = json!({"shape": [4, 256], "planes": 1, "rotation": rotation.record()});
        let manifest = json!({
            "extensions": [QWEN4_ROTATION_EXTENSION],
            "layers": {"1": {
                "model.language_model.layers.1.linear_attn.out_proj.weight": entry,
                "model.language_model.layers.1.linear_attn.in_proj_z.weight": {"shape": [4, 256]},
            }},
        });
        let parsed = manifest_rotations(&manifest, 2).unwrap();
        assert!(parsed[0].is_empty());
        assert_eq!(parsed[1].len(), 1);
        assert_eq!(parsed[1]["linear_attn.out_proj.weight"], rotation);
        // Records without the extension, past the layers, or on Q8_0 are refused.
        let mut undeclared = manifest.clone();
        undeclared["extensions"] = json!([]);
        assert!(manifest_rotations(&undeclared, 2).is_err());
        assert!(manifest_rotations(&manifest, 1).is_err());
        let mut q8 = manifest.clone();
        q8["layers"]["1"]["model.language_model.layers.1.linear_attn.out_proj.weight"]["format"] =
            json!("q8_0");
        assert!(manifest_rotations(&q8, 2).is_err());
        // Expert extra planes take their stack's rotation; a record of their own is refused.
        let mut extra = manifest;
        extra["layers"]["1"]["model.language_model.layers.1.mlp.experts.down_proj.extra_plane"] =
            entry;
        let error = manifest_rotations(&extra, 2).unwrap_err();
        assert!(error.to_string().contains("extra planes"), "{error}");
    }
}
