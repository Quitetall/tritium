//! Gate for `CudaBackend::upload_salt_v2_b3_row_planes`, the upload of a routed
//! expert stack whose experts carry different plane counts (the Qwen4
//! `expert-extra-planes` extension: selected experts at stack planes + 1).
//!
//! The ragged upload from packed bytes must give the tensor `upload_salt_v2`
//! builds from the same tiles: the same allocation receipt, and the grouped
//! expert GEMV over it bit-identical slot by slot. Every tensor is synthetic and
//! small. Needs a CUDA device, so the test is ignored by default:
//!
//! `cargo test -p tritium-cuda --features cuda --test salt_v2_ragged_upload -- --ignored`
#![cfg(feature = "cuda")]

use half::f16;
use tritium_cuda::CudaBackend;
use tritium_format::salt_v2::SaltV2Codec;
use tritium_format::salt_v2_package::{
    SaltV2Plane, SaltV2Tensor, SaltV2Tile, SaltV2Transform, pack_salt_v2_plane,
};

const SCALE_GROUP: usize = 128;
const TILE: usize = 256;

/// Tile `tile` of row `row` of expert `expert`, with `planes` planes.
fn expert_tile(expert: usize, row: usize, tile: usize, planes: usize) -> SaltV2Tile {
    let seed = expert * 1_000_003 + row * 31 + tile;
    let planes = (0..planes)
        .map(|plane| {
            let trits = (0..TILE)
                .map(|index| match (index * 7 + seed * 13 + plane * 5) % 9 {
                    0..=2 => 1,
                    3..=5 => -1,
                    _ => 0,
                })
                .collect();
            let scales = (0..TILE / SCALE_GROUP)
                .map(|group| {
                    let step = (seed * 5 + group * 3 + plane) % 17;
                    // Later planes refine: smaller scales, as the fit produces.
                    f16::from_f32((0.03125 + step as f32 / 64.0) / (plane + 1) as f32)
                })
                .collect();
            SaltV2Plane::new_with_scale_group_size(trits, scales, SCALE_GROUP).unwrap()
        })
        .collect();
    SaltV2Tile::new(planes).unwrap()
}

fn activation(len: usize, phase: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let x = (index + phase * 977) as f32;
            (x * 0.37).sin() * 0.8 + ((index % 13) as f32 - 6.0) / 50.0
        })
        .collect()
}

fn assert_bits(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label} output {index}: {g:e} vs {w:e}"
        );
    }
}

/// One geometry: `experts` stacked experts of `rows x columns`, `hot` at three
/// planes, the rest at two.
fn check(cuda: &CudaBackend, experts: usize, rows: usize, columns: usize, hot: &[usize]) {
    let label = format!("{experts} experts of {rows}x{columns}, hot {hot:?}");
    let planes_of = |expert: usize| if hot.contains(&expert) { 3 } else { 2 };
    let mut tiles = Vec::new();
    let mut row_planes = Vec::new();
    for expert in 0..experts {
        for row in 0..rows {
            row_planes.push(planes_of(expert) as u8);
            for tile in 0..columns / TILE {
                tiles.push(expert_tile(expert, row, tile, planes_of(expert)));
            }
        }
    }
    // The resident bytes as the format packer writes them: per tile, per plane,
    // 52 B3 bytes and two f16 scales.
    let mut payload = Vec::new();
    let mut scales = Vec::new();
    for tile in &tiles {
        for plane in tile.planes() {
            payload.extend(pack_salt_v2_plane(SaltV2Codec::B3, plane.trits()).unwrap());
            scales.extend(plane.scales().iter().map(|scale| scale.to_bits()));
        }
    }
    let tensor = SaltV2Tensor::new_with_layout(
        "experts.weight",
        vec![(experts * rows) as u64, columns as u64],
        SaltV2Transform::None,
        SCALE_GROUP,
        tiles,
    )
    .unwrap();
    let reference = cuda.upload_salt_v2(&tensor, SaltV2Codec::B3).unwrap();
    let ragged = cuda
        .upload_salt_v2_b3_row_planes(columns, &row_planes, &payload, &scales)
        .unwrap();
    assert_eq!(
        (ragged.rows(), ragged.columns()),
        (reference.rows(), reference.columns()),
        "{label}: shape"
    );
    assert_eq!(
        ragged.allocation_receipt(),
        reference.allocation_receipt(),
        "{label}: allocation receipt"
    );

    // Decode (every slot reads one token) and per-slot inputs (down), with hot and
    // cold experts mixed in one launch, unsorted and repeated.
    let ids: Vec<u32> = (0..8)
        .map(|slot| ((slot * 5 + 3) % experts) as u32)
        .collect();
    for (slot_group, stride) in [(ids.len(), 0), (1, columns)] {
        let inputs = (ids.len() - 1) / slot_group + 1;
        let act = activation(inputs * columns.max(stride), rows + columns);
        let want = cuda
            .qwen4_experts_stream(&reference, rows, &ids, slot_group, stride, &act)
            .unwrap();
        let got = cuda
            .qwen4_experts_stream(&ragged, rows, &ids, slot_group, stride, &act)
            .unwrap();
        assert_bits(&got, &want, &format!("{label} slot group {slot_group}"));
    }

    // Buffers that disagree with the row plane counts are refused.
    assert!(
        cuda.upload_salt_v2_b3_row_planes(columns, &row_planes, &payload[52..], &scales)
            .is_err()
    );
    let mut wrong = row_planes.clone();
    wrong[0] = 4;
    assert!(
        cuda.upload_salt_v2_b3_row_planes(columns, &wrong, &payload, &scales)
            .is_err()
    );
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored"]
fn ragged_expert_upload_matches_the_tile_upload() {
    let cuda = CudaBackend::new(0).expect("a CUDA device");
    // 231 tiles: a terminal map byte, no rank prefix.
    check(&cuda, 7, 33, 256, &[1, 4, 6]);
    // 2048 tiles: seven rank prefixes, hot experts on both sides of each.
    check(&cuda, 16, 64, 512, &[0, 3, 7, 12, 15]);
    // Every expert hot, and none hot (the uniform cases).
    check(&cuda, 4, 64, 256, &[0, 1, 2, 3]);
    check(&cuda, 4, 64, 256, &[]);
}
