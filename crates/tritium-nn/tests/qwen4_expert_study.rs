//! Read the adaptive research checkpoint independently of the serving allowlist.
use std::path::Path;
use tritium_nn::Qwen4TernaryCheckpoint;

#[test]
#[ignore = "requires the Qwen4 64-expert study checkpoint"]
fn adaptive_expert_inventory() {
    let root = std::env::var("TRITIUM_ADAPTIVE_STUDY").unwrap();
    let checkpoint = Qwen4TernaryCheckpoint::open(Path::new(&root), None).unwrap();
    let mut bytes = 0;
    for layer in 0..40 {
        let expected = match layer {
            11 => 2,
            23 => 62,
            _ => 0,
        };
        assert_eq!(checkpoint.layer_planes(layer), 2);
        assert_eq!(checkpoint.extra_plane_experts(layer).len(), expected);
        let Some(extra) = checkpoint.expert_extra_planes(layer).unwrap() else {
            assert_eq!(expected, 0);
            continue;
        };
        assert_eq!(extra.slots.experts(), checkpoint.extra_plane_experts(layer));
        bytes += extra.slots.expert_count() * 4;
        for (stem, rows, cols) in [
            ("mlp.experts.down_proj", 2048, 512),
            ("mlp.experts.gate_up_proj", 1024, 2048),
        ] {
            let base = checkpoint.ternary(layer, stem, 256 * rows, cols).unwrap();
            assert_eq!(base.trits_d2.len(), 2 * 256 * rows * cols / 4);
            let projection = extra.projection(stem).unwrap();
            assert_eq!(projection.trits_d2.len(), expected * rows * cols / 4);
            assert_eq!(projection.scales.len(), expected * rows * cols / 128);
            bytes += projection.trits_d2.len() + 2 * projection.scales.len();
        }
    }
    assert_eq!(bytes, 51 * 1024 * 1024 + 2 * 256 * 4);
}
