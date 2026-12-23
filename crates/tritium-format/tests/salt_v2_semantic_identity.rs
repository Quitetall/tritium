use std::io::Cursor;

use half::f16;
use tritium_format::salt_v2::SaltV2Codec;
use tritium_format::salt_v2_package::{
    SaltV2Package, SaltV2PackageError, SaltV2PackageReader, SaltV2Plane, SaltV2ScaleUpdate,
    SaltV2SemanticTensorStream, SaltV2Tensor, SaltV2Tile, SaltV2Transform, write_salt_v2_package,
};

fn plane(len: usize, phase: usize, scale_bits: u16) -> SaltV2Plane {
    let trits = (0..len)
        .map(|index| match (index + phase) % 4 {
            0 => 0,
            1 => -1,
            2 | 3 => 1,
            _ => unreachable!(),
        })
        .collect();
    let scales = (0..len.div_ceil(128))
        .map(|group| f16::from_bits(scale_bits + group as u16))
        .collect();
    SaltV2Plane::new(trits, scales).unwrap()
}

fn semantic_tensor(name: &str, transform: SaltV2Transform) -> SaltV2Tensor {
    SaltV2Tensor::new_with_transform(
        name,
        vec![65, 4],
        transform,
        vec![
            SaltV2Tile::new(vec![plane(256, 0, 0x3800), plane(256, 1, 0x3a00)]).unwrap(),
            SaltV2Tile::new(vec![plane(4, 2, 0x3c00)]).unwrap(),
        ],
    )
    .unwrap()
}

fn seek_identity(package: &SaltV2Package, name: &str) -> tritium_format::SemanticTensor {
    let encoded = write_salt_v2_package(package).unwrap();
    let reader = SaltV2PackageReader::new_strict(Cursor::new(encoded.bytes)).unwrap();
    reader.semantic_tensor(name).unwrap()
}

#[test]
fn scale_updates_change_only_named_f16_scales_and_round_trip() {
    let mut refined = SaltV2Package::new(
        SaltV2Codec::D2,
        vec![semantic_tensor("layer.weight", SaltV2Transform::None)],
    )
    .unwrap();
    let original_trits = refined.tensors()[0].tiles()[0].planes()[0].trits().to_vec();
    let update =
        SaltV2ScaleUpdate::new(0, 0, 0, vec![f16::from_f32(2.0), f16::from_f32(3.0)]).unwrap();

    refined.apply_scale_updates(&[update]).unwrap();
    let refined_plane = &refined.tensors()[0].tiles()[0].planes()[0];
    assert_eq!(refined_plane.trits(), original_trits);
    assert_eq!(
        refined_plane.scales(),
        &[f16::from_f32(2.0), f16::from_f32(3.0)]
    );

    let encoded = write_salt_v2_package(&refined).unwrap();
    let reopened = SaltV2PackageReader::new_strict(Cursor::new(encoded.bytes)).unwrap();
    let semantic = reopened.semantic_tensor("layer.weight").unwrap();
    assert_eq!(semantic, refined.tensors()[0].semantic_tensor());
}

#[test]
fn scale_update_set_rejects_duplicates_and_invalid_values_without_partial_changes() {
    let mut package = SaltV2Package::new(
        SaltV2Codec::D2,
        vec![semantic_tensor("layer.weight", SaltV2Transform::None)],
    )
    .unwrap();
    let original_scales = package.tensors()[0].tiles()[0].planes()[0]
        .scales()
        .to_vec();
    let valid =
        SaltV2ScaleUpdate::new(0, 0, 0, vec![f16::from_f32(2.0), f16::from_f32(3.0)]).unwrap();
    let invalid = SaltV2ScaleUpdate::new(0, 0, 1, vec![f16::ZERO, f16::ZERO]).unwrap();
    assert_eq!(
        package.apply_scale_updates(&[valid.clone(), invalid]),
        Err(SaltV2PackageError::ZeroScaleForNonzeroGroup { group_index: 0 })
    );
    assert_eq!(
        package.tensors()[0].tiles()[0].planes()[0].scales(),
        original_scales
    );

    assert_eq!(
        package.apply_scale_updates(&[valid.clone(), valid]),
        Err(SaltV2PackageError::DuplicateScaleUpdate)
    );

    let later = SaltV2ScaleUpdate::new(0, 1, 0, vec![f16::from_f32(2.0)]).unwrap();
    let earlier =
        SaltV2ScaleUpdate::new(0, 0, 0, vec![f16::from_f32(2.0), f16::from_f32(3.0)]).unwrap();
    assert_eq!(
        package.apply_scale_updates(&[later, earlier]),
        Err(SaltV2PackageError::NonCanonicalScaleUpdateOrder)
    );
}

#[test]
fn eager_and_seek_semantics_are_codec_independent() {
    let tensor = semantic_tensor(
        "layer.weight",
        SaltV2Transform::SignedRht {
            seed: 0x1234_5678_9abc_def0,
            domain: 0x5341_4c54_5f52_4854,
        },
    );
    let expected = tensor.semantic_tensor();
    let golden_v1 = [
        0x01, 0x6f, 0xeb, 0x23, 0x12, 0xc5, 0x18, 0x7a, 0x66, 0x00, 0x70, 0xc6, 0xd7, 0x64, 0xeb,
        0xfe, 0x54, 0x80, 0xa1, 0x1f, 0x88, 0xce, 0x0a, 0xf6, 0xcc, 0x91, 0x52, 0xcf, 0x44, 0x11,
        0x26, 0x76,
    ];
    assert_eq!(*expected.content_digest(), golden_v1);

    for codec in [SaltV2Codec::D2, SaltV2Codec::B3, SaltV2Codec::S34] {
        let package = SaltV2Package::new(codec, vec![tensor.clone()]).unwrap();
        let actual = seek_identity(&package, tensor.name());
        assert_eq!(actual, expected, "codec {codec:?}");
        assert_eq!(*actual.content_digest(), golden_v1, "codec {codec:?}");
    }
}

#[test]
fn checked_stream_matches_owned_and_seek_semantics_without_tensor_materialization() {
    let transform = SaltV2Transform::SignedRht {
        seed: 0x1234_5678_9abc_def0,
        domain: 0x5341_4c54_5f52_4854,
    };
    let tensor = semantic_tensor("layer.weight", transform);
    let mut stream =
        SaltV2SemanticTensorStream::new(tensor.name(), tensor.dims().to_vec(), transform).unwrap();
    for tile in tensor.tiles() {
        stream.push_tile(tile.planes()).unwrap();
    }

    let streamed = stream.finish().unwrap();
    assert_eq!(streamed, tensor.semantic_tensor());
    for codec in [SaltV2Codec::D2, SaltV2Codec::B3, SaltV2Codec::S34] {
        let package = SaltV2Package::new(codec, vec![tensor.clone()]).unwrap();
        assert_eq!(streamed, seek_identity(&package, tensor.name()));
    }
}

#[test]
fn checked_stream_rejects_incomplete_extra_and_misshaped_tiles() {
    let tensor = semantic_tensor("layer.weight", SaltV2Transform::None);
    let stream = SaltV2SemanticTensorStream::new(
        tensor.name(),
        tensor.dims().to_vec(),
        SaltV2Transform::None,
    )
    .unwrap();
    assert_eq!(
        stream.finish(),
        Err(SaltV2PackageError::WrongTileCount {
            expected: 2,
            got: 0,
        })
    );

    let mut stream = SaltV2SemanticTensorStream::new(
        tensor.name(),
        tensor.dims().to_vec(),
        SaltV2Transform::None,
    )
    .unwrap();
    assert_eq!(
        stream.push_tile(&[]),
        Err(SaltV2PackageError::InvalidPlaneCount { got: 0 })
    );
    let short = plane(4, 0, 0x3800);
    assert_eq!(
        stream.push_tile(&[short]),
        Err(SaltV2PackageError::WrongTileLength {
            tile_index: 0,
            expected: 256,
            got: 4,
        })
    );
    for tile in tensor.tiles() {
        stream.push_tile(tile.planes()).unwrap();
    }
    assert_eq!(
        stream.push_tile(tensor.tiles()[1].planes()),
        Err(SaltV2PackageError::WrongTileCount {
            expected: 2,
            got: 3,
        })
    );
}

#[test]
fn package_record_order_does_not_change_tensor_semantics() {
    let left = semantic_tensor("left", SaltV2Transform::None);
    let right = semantic_tensor(
        "right",
        SaltV2Transform::SignedRht {
            seed: 7,
            domain: 11,
        },
    );
    let forward = SaltV2Package::new(SaltV2Codec::B3, vec![left.clone(), right.clone()]).unwrap();
    let reverse = SaltV2Package::new(SaltV2Codec::B3, vec![right, left]).unwrap();

    for name in ["left", "right"] {
        assert_eq!(
            seek_identity(&forward, name),
            seek_identity(&reverse, name),
            "tensor {name}"
        );
    }
}

#[test]
fn semantic_digest_binds_values_scales_transform_geometry_and_plane_structure() {
    fn digest(tensor: &SaltV2Tensor) -> [u8; 32] {
        *tensor.semantic_tensor().content_digest()
    }

    let base = semantic_tensor("layer.weight", SaltV2Transform::None);
    let base_digest = digest(&base);

    let changed_trit = SaltV2Tensor::new(
        "layer.weight",
        vec![65, 4],
        vec![
            SaltV2Tile::new(vec![
                {
                    let mut trits = base.tiles()[0].planes()[0]
                        .trits()
                        .iter()
                        .map(|trit| trit.get())
                        .collect::<Vec<_>>();
                    trits[0] = 1;
                    SaltV2Plane::new(trits, base.tiles()[0].planes()[0].scales().to_vec()).unwrap()
                },
                base.tiles()[0].planes()[1].clone(),
            ])
            .unwrap(),
            base.tiles()[1].clone(),
        ],
    )
    .unwrap();

    let changed_scale = SaltV2Tensor::new(
        "layer.weight",
        vec![65, 4],
        vec![
            SaltV2Tile::new(vec![
                SaltV2Plane::new(
                    base.tiles()[0].planes()[0]
                        .trits()
                        .iter()
                        .map(|trit| trit.get())
                        .collect(),
                    vec![f16::from_bits(0x3801), f16::from_bits(0x3801)],
                )
                .unwrap(),
                base.tiles()[0].planes()[1].clone(),
            ])
            .unwrap(),
            base.tiles()[1].clone(),
        ],
    )
    .unwrap();

    let changed_transform = semantic_tensor(
        "layer.weight",
        SaltV2Transform::SignedRht { seed: 1, domain: 2 },
    );
    let changed_transform_seed = semantic_tensor(
        "layer.weight",
        SaltV2Transform::SignedRht { seed: 2, domain: 2 },
    );
    let changed_transform_domain = semantic_tensor(
        "layer.weight",
        SaltV2Transform::SignedRht { seed: 1, domain: 3 },
    );
    let transform_digest = digest(&changed_transform);
    assert_ne!(digest(&changed_transform_seed), transform_digest);
    assert_ne!(digest(&changed_transform_domain), transform_digest);
    let changed_geometry = SaltV2Tensor::new_with_transform(
        "layer.weight",
        vec![130, 2],
        SaltV2Transform::None,
        base.tiles().to_vec(),
    );

    let fewer_planes = SaltV2Tensor::new(
        "layer.weight",
        vec![65, 4],
        vec![
            SaltV2Tile::new(vec![base.tiles()[0].planes()[0].clone()]).unwrap(),
            base.tiles()[1].clone(),
        ],
    )
    .unwrap();
    let reversed_planes = SaltV2Tensor::new(
        "layer.weight",
        vec![65, 4],
        vec![
            SaltV2Tile::new(vec![
                base.tiles()[0].planes()[1].clone(),
                base.tiles()[0].planes()[0].clone(),
            ])
            .unwrap(),
            base.tiles()[1].clone(),
        ],
    )
    .unwrap();

    for (label, changed) in [
        ("trit", digest(&changed_trit)),
        ("scale", digest(&changed_scale)),
        ("transform", digest(&changed_transform)),
        ("transform seed", digest(&changed_transform_seed)),
        ("transform domain", digest(&changed_transform_domain)),
        ("geometry", digest(&changed_geometry.unwrap())),
        ("plane count", digest(&fewer_planes)),
        ("plane order", digest(&reversed_planes)),
    ] {
        assert_ne!(changed, base_digest, "{label} must affect semantic digest");
    }
}

#[test]
fn seek_hash_crosses_multiple_staging_and_tile_boundaries() {
    let n = 1103;
    for group in [64usize, 128, 256] {
        // More than one descriptor batch, partial rank chunks, ragged
        // final tile and a different number of scales in its last plane.
        let tiles = (0..n)
            .map(|i| {
                let len = if i + 1 == n { 131usize } else { 256 };
                SaltV2Tile::new(
                    (0..=i % 3)
                        .map(|j| {
                            let digits = (0..len)
                                .map(|col| match (i + j + col) % 4 {
                                    0 => 0,
                                    1 => -1,
                                    _ => 1,
                                })
                                .collect();
                            let scales = (0..len.div_ceil(group))
                                .map(|k| {
                                    f16::from_bits(0x2100 + ((i + 3 * j + 11 * k) % 251) as u16)
                                })
                                .collect();
                            SaltV2Plane::new_with_scale_group_size(digits, scales, group).unwrap()
                        })
                        .collect(),
                )
                .unwrap()
            })
            .collect();
        let tensor = SaltV2Tensor::new_with_layout(
            "probe",
            vec![((n - 1) * 256 + 131) as u64],
            SaltV2Transform::None,
            group,
            tiles,
        )
        .unwrap();
        // Construct a complete canonical stream without the production
        // encoder, so a common defect cannot agree across all three paths.
        let mut bytes = b"tritium.salt-v2.semantic-tensor.v1\0\0".to_vec();
        if group != 128 {
            bytes.push(2);
            bytes.extend((group as u64).to_le_bytes());
        }
        let logical = tensor.dims()[0];
        for field in [1, logical, logical, n as u64] {
            bytes.extend(field.to_le_bytes());
        }
        let mut stream = SaltV2SemanticTensorStream::new_with_layout(
            "probe",
            tensor.dims().to_vec(),
            SaltV2Transform::None,
            group,
        )
        .unwrap();
        for (i, tile) in tensor.tiles().iter().enumerate() {
            stream.push_tile(tile.planes()).unwrap();
            for field in [i, tile.logical_len(), tile.planes().len()] {
                bytes.extend((field as u64).to_le_bytes());
            }
            for (j, plane) in tile.planes().iter().enumerate() {
                bytes.extend((j as u64).to_le_bytes());
                bytes.extend((plane.trits().len() as u64).to_le_bytes());
                bytes.extend(plane.trits().iter().map(|trit| (trit.get() + 1) as u8));
                bytes.extend((plane.scales().len() as u64).to_le_bytes());
                for scale in plane.scales() {
                    bytes.extend(scale.to_bits().to_le_bytes());
                }
            }
        }
        let expected = tritium_format::SemanticTensor::new("probe", vec![logical], &bytes).unwrap();
        assert_eq!(tensor.semantic_tensor(), expected);
        assert_eq!(stream.finish().unwrap(), expected);
        for codec in [SaltV2Codec::B3, SaltV2Codec::D2, SaltV2Codec::S34] {
            let package = SaltV2Package::new(codec, vec![tensor.clone()]).unwrap();
            assert_eq!(
                seek_identity(&package, "probe"),
                expected,
                "{codec:?} group={group}"
            );
        }
    }
}
