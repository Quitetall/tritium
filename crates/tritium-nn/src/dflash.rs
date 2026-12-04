//! Load a DFlash drafter (`z-lab/*-DFlash` or `*-DFlash2` layout: `config.json`
//! and one `model.safetensors`) onto a resident Qwen executor.
//!
//! `DFlash2DraftModel` adds grouped dynamic causal convolutions around each
//! layer's attention and MLP and a candidate selector over the language head's
//! top-k; its config carries their shape in `dflash_config`.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use tritium_cuda::{DFlash2Config, DFlashConfig, Qwen35Resident};
use tritium_format::SafeTensorsReader;
use tritium_spec::BackendError;

use crate::NnError;

fn config_error(message: impl Into<String>) -> NnError {
    NnError::InvalidArtifact(message.into())
}

/// Read a DFlash drafter's `config.json` into the executor's [`DFlashConfig`].
///
/// # Errors
/// Rejects a missing or malformed config.
pub fn dflash_config(dir: &Path) -> Result<DFlashConfig, NnError> {
    let text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|error| config_error(format!("read drafter config: {error}")))?;
    parse_dflash_config(&text)
}

fn parse_dflash_config(text: &str) -> Result<DFlashConfig, NnError> {
    let json: serde_json::Value = serde_json::from_str(text)
        .map_err(|error| config_error(format!("parse drafter config: {error}")))?;
    let usize_of = |key: &str| {
        json[key]
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| config_error(format!("drafter config lacks {key}")))
    };
    let head_dim = usize_of("head_dim")?;
    if head_dim != 128 {
        return Err(config_error("drafter head_dim must be 128"));
    }
    let dflash = &json["dflash_config"];
    // The reference's `_draft_value`: `dflash_config` first, then the top level.
    let draft_value = |key: &str| {
        let value = &dflash[key];
        if value.is_null() { &json[key] } else { value }
    };
    let draft_usize = |key: &str| {
        draft_value(key)
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| config_error(format!("drafter config lacks {key}")))
    };
    let target_layers = draft_value("target_layer_ids")
        .as_array()
        .ok_or_else(|| config_error("drafter config lacks dflash_config.target_layer_ids"))?
        .iter()
        .map(|id| id.as_u64().map(|id| id as usize))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| config_error("bad target_layer_ids"))?;
    let sliding: Vec<bool> = json["layer_types"]
        .as_array()
        .ok_or_else(|| config_error("drafter config lacks layer_types"))?
        .iter()
        .map(|kind| kind.as_str() == Some("sliding_attention"))
        .collect();
    // `Qwen3DFlashAttention`: an explicit `is_causal` applies to every layer;
    // without one, exactly the sliding layers are causal.
    let causal = match json["is_causal"].as_bool() {
        Some(causal) => vec![causal; sliding.len()],
        None => sliding.clone(),
    };
    let v2 = json["architectures"].as_array().is_some_and(|names| {
        names
            .iter()
            .any(|name| name.as_str() == Some("DFlash2DraftModel"))
    });
    let v2 = if v2 {
        Some(DFlash2Config {
            conv_kernel: draft_usize("conv_kernel_size")?,
            conv_group: draft_usize("conv_group_size")?,
            selector_rank: draft_usize("selector_rank")?,
            selector_top_k: draft_usize("selector_top_k")?,
        })
    } else {
        None
    };
    // Transformers 5 moves `rope_theta` into `rope_parameters`.
    let rope_theta = json["rope_theta"]
        .as_f64()
        .or_else(|| json["rope_parameters"]["rope_theta"].as_f64())
        .unwrap_or(10_000.0) as f32;
    if let Some(kind) = json["rope_parameters"]["rope_type"].as_str()
        && kind != "default"
    {
        return Err(config_error(format!(
            "drafter RoPE type {kind} is not served"
        )));
    }
    Ok(DFlashConfig {
        hidden: usize_of("hidden_size")?,
        heads: usize_of("num_attention_heads")?,
        kv_heads: usize_of("num_key_value_heads")?,
        intermediate: usize_of("intermediate_size")?,
        target_layers,
        block_size: draft_usize("block_size")?,
        mask_token: draft_value("mask_token_id")
            .as_u64()
            .ok_or_else(|| config_error("drafter config lacks mask_token_id"))?
            as u32,
        rope_theta,
        rms_eps: json["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        sliding_window: json["sliding_window"].as_u64().unwrap_or(0) as usize,
        sliding,
        causal,
        v2,
        // 4-bit by default (half the VRAM of int8); TRITIUM_DFLASH_WEIGHT_BITS=8
        // keeps int8.
        weight_bits: match std::env::var("TRITIUM_DFLASH_WEIGHT_BITS").as_deref() {
            Ok("8") => 8,
            _ => 4,
        },
    })
}

/// Load the drafter in `dir` onto `executor` (see
/// [`Qwen35Resident::attach_dflash`]), optionally with a smaller verify block.
///
/// # Errors
/// Rejects a malformed drafter or returns the executor's error.
pub fn attach_dflash_drafter(
    executor: &mut Qwen35Resident,
    dir: &Path,
    block_size: Option<usize>,
) -> Result<(), NnError> {
    let mut config = dflash_config(dir)?;
    if let Some(block) = block_size {
        config.block_size = block;
    }
    let file = File::open(dir.join("model.safetensors"))
        .map_err(|error| config_error(format!("open drafter weights: {error}")))?;
    let mut reader = SafeTensorsReader::new(BufReader::new(file))
        .map_err(|error| config_error(format!("read drafter weights: {error}")))?;
    let mut fetch = |name: &str| -> Result<(Vec<f32>, Vec<usize>), BackendError> {
        let shape = reader
            .shape(name)
            .ok_or_else(|| BackendError::InvalidInput(format!("drafter lacks tensor {name}")))?
            .to_vec();
        let values = reader
            .tensor_f32(name)
            .map_err(|error| BackendError::InvalidInput(format!("read drafter {name}: {error}")))?;
        Ok((values, shape))
    };
    executor.attach_dflash(config, &mut fetch)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `z-lab/Qwen3.6-27B-DFlash`'s config, abridged.
    const V1: &str = r#"{
        "architectures": ["DFlashDraftModel"], "block_size": 16,
        "dflash_config": {"mask_token_id": 248070, "target_layer_ids": [1, 16, 31, 46, 61]},
        "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "full_attention"],
        "num_attention_heads": 32, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
        "sliding_window": 2048, "rope_theta": 10000000, "rope_scaling": null
    }"#;

    /// `z-lab/Qwen3.8-27B-DFlash2`'s config, abridged.
    const V2: &str = r#"{
        "architectures": ["DFlash2DraftModel"], "is_causal": false,
        "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                          "mask_token_id": 248070, "selector_rank": 256, "selector_top_k": 16,
                          "target_layer_ids": [5, 19, 33, 47, 61]},
        "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "num_attention_heads": 32, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 2048
    }"#;

    #[test]
    fn a_v1_config_keeps_its_causal_sliding_layers() {
        let config = parse_dflash_config(V1).unwrap();
        assert_eq!(config.block_size, 16);
        assert_eq!(config.target_layers, [1, 16, 31, 46, 61]);
        assert_eq!(config.sliding, [true, true, true, true, false]);
        assert_eq!(config.causal, config.sliding);
        assert!((config.rope_theta - 1e7).abs() < 1.0);
        assert!(config.v2.is_none());
    }

    #[test]
    fn a_v2_config_reads_its_additions() {
        let config = parse_dflash_config(V2).unwrap();
        assert_eq!(config.block_size, 8);
        assert_eq!(config.mask_token, 248_070);
        assert_eq!(config.target_layers, [5, 19, 33, 47, 61]);
        assert_eq!(config.sliding, [true; 5]);
        assert_eq!(config.causal, [false; 5]);
        assert!((config.rope_theta - 1e7).abs() < 1.0);
        assert_eq!(
            config.v2,
            Some(DFlash2Config {
                conv_kernel: 2,
                conv_group: 16,
                selector_rank: 256,
                selector_top_k: 16,
            })
        );
    }

    #[test]
    fn a_v2_config_missing_its_additions_is_refused() {
        let broken = V2.replace("\"selector_top_k\": 16,", "");
        assert!(parse_dflash_config(&broken).is_err());
        let scaled = V2.replace("\"default\"", "\"yarn\"");
        assert!(parse_dflash_config(&scaled).is_err());
    }
}
