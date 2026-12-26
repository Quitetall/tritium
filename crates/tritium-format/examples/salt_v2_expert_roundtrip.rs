//! Round-trip the development Qwen4 P2 plus selected third planes through
//! the canonical codecs. Staging is private, fixed-size benchmark input.
//! The two serialized buffers and decoded planes live only in this process.
use half::f16;
use serde_json::{Value, json};
use std::{
    error::Error,
    fs::File,
    io::{self, Cursor, Read},
    path::Path,
    time::Instant,
};
use tritium_format::salt_v2::{SaltV2Codec, unpack_d2};
use tritium_format::salt_v2_package::{
    SaltV2PackageReader, SaltV2PackageStreamPlan, SaltV2PackageStreamWriter, SaltV2Plane,
    SaltV2StreamTensorSpec, SaltV2Transform, SaltV2UniformRateModel, unpack_salt_v2_plane_into,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const EXPERTS: usize = 256;
const TILES: usize = 12_288;
const PLANES: usize = TILES * 2 + TILES / 4;
const SOURCE_BYTES: usize = EXPERTS * (TILES + PLANES * 68);

fn check(condition: bool, reason: &'static str) -> Result<()> {
    if !condition {
        return Err(io::Error::new(io::ErrorKind::InvalidData, reason).into());
    }
    Ok(())
}

struct Matrix<'a> {
    spec: SaltV2StreamTensorSpec,
    depths: &'a [u8],
    codes: &'a [u8],
    scales: &'a [u8],
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (bytes, tail) = rest
        .split_at_checked(n)
        .ok_or_else(|| io::Error::other("truncated matrix"))?;
    *rest = tail;
    Ok(bytes)
}

impl<'a> Matrix<'a> {
    fn read(rest: &mut &'a [u8], name: String, rows: usize, width: usize) -> Result<Self> {
        let tiles = rows * width / 256;
        let depths = take(rest, tiles)?;
        check(
            depths.iter().all(|&v| v == 2 || v == 3),
            "missing base or invalid depth",
        )?;
        check(
            depths
                .chunks_exact(width / 256)
                .all(|row| row.iter().all(|d| *d == row[0])),
            "partial row",
        )?;
        let n = depths.iter().map(|&v| usize::from(v)).sum::<usize>();
        let codes = take(rest, 64 * n)?;
        let scales = take(rest, 4 * n)?;
        let spec = SaltV2StreamTensorSpec::new(
            name,
            vec![rows as u64, width as u64],
            SaltV2Transform::None,
        )?;
        Ok(Self {
            spec,
            depths,
            codes,
            scales,
        })
    }

    fn planes(&self) -> usize {
        self.codes.len() / 64
    }

    fn plane(&self, i: usize) -> Result<SaltV2Plane> {
        let codes = unpack_d2(&self.codes[i * 64..][..64], 256)?;
        let scales = self.scales[i * 4..][..4]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes(*b))
            .collect();
        Ok(SaltV2Plane::new(
            codes.into_iter().map(|t| t.get()).collect(),
            scales,
        )?)
    }
}

fn matrices(mut bytes: &[u8], n: usize) -> Result<Vec<Matrix<'_>>> {
    let mut items = Vec::with_capacity(n * 2);
    for i in 0..n {
        let prefix = format!("model.language_model.layers.0.mlp.experts.{i}");
        let up = Matrix::read(&mut bytes, format!("{prefix}.gate_up_proj"), 1024, 2048)?;
        let down = Matrix::read(&mut bytes, format!("{prefix}.down_proj"), 2048, 512)?;
        let (gate, expand) = up.depths.split_at(TILES / 3);
        check(gate == expand, "unpaired gate and up rows")?;
        check(up.planes() + down.planes() == PLANES, "expert cap mismatch")?;
        items.push(up);
        items.push(down);
    }
    check(bytes.is_empty(), "trailing expert data")?;
    Ok(items)
}

fn compare_one(
    reader: &mut SaltV2PackageReader<Cursor<&[u8]>>,
    item: &Matrix<'_>,
) -> Result<[u8; 32]> {
    let name = item.spec.name();
    let info = reader
        .tensor_info(name)
        .ok_or_else(|| io::Error::other("missing tensor"))?;
    check(
        info.dims() == item.spec.dims()
            && info.scale_group_size() == 128
            && info.transform() == SaltV2Transform::None,
        "wrong tensor metadata",
    )?;
    let codec = reader.codec();
    let mut next = 0;
    let mut tile = 0;
    let mut which = 0;
    let mut exact = true;
    let mut decoded = Vec::with_capacity(256);
    let mut repacked = [0u8; 64];
    reader.visit_packed_tensor(name, |p| {
        if !exact || tile >= item.depths.len() || next >= item.planes() {
            exact = false;
            return;
        }
        let expected = usize::from(item.depths[tile]);
        exact = p.tile_index() == tile
            && p.plane_index() == which
            && p.plane_count() == expected
            && p.logical_len() == 256
            && p.scales().len() == 2
            && unpack_salt_v2_plane_into(codec, p.packed_bytes(), 256, &mut decoded).is_ok()
            && SaltV2Codec::D2.pack_into(&decoded, &mut repacked).is_ok()
            && repacked == item.codes[next * 64..][..64]
            && p.scales()[0].to_le_bytes() == item.scales[next * 4..][..2]
            && p.scales()[1].to_le_bytes() == item.scales[next * 4 + 2..][..2];
        next += 1;
        which += 1;
        if which == expected {
            which = 0;
            tile += 1;
        }
    })?;
    check(
        exact && next == item.planes() && tile == item.depths.len() && which == 0,
        "packed plane mismatch",
    )?;
    Ok(*reader
        .semantic_tensor(name)
        .ok_or_else(|| io::Error::other("missing semantic identity"))?
        .content_digest())
}

fn roundtrip(items: &[Matrix<'_>], codec: SaltV2Codec) -> Result<(Value, Vec<[u8; 32]>)> {
    let started = Instant::now();
    let specs: Vec<_> = items.iter().map(|item| item.spec.clone()).collect();
    let rates = SaltV2UniformRateModel::new(codec, &specs)?;
    let count = items.iter().map(Matrix::planes).sum::<usize>() as u64;
    let predicted = rates
        .physical_bytes(count)
        .ok_or_else(|| io::Error::other("bad plane count"))?;
    let plan = SaltV2PackageStreamPlan::new(
        codec,
        specs,
        items.iter().flat_map(|m| m.depths.iter().copied()),
    )?;
    check(
        plan.ledger().total_bytes == predicted.serialized,
        "plan size",
    )?;
    let mut writer = SaltV2PackageStreamWriter::new(
        Cursor::new(Vec::with_capacity(usize::try_from(predicted.serialized)?)),
        plan,
    )?;
    let mut planes = Vec::with_capacity(3);
    for item in items {
        let mut i = 0;
        for depth in item.depths {
            planes.clear();
            for _ in 0..*depth {
                planes.push(item.plane(i)?);
                i += 1;
            }
            writer.push_planes(&planes)?;
        }
        check(i == item.planes(), "wrong plane count")?;
    }
    let (output, ledger) = writer.finish()?;
    let bytes = output.into_inner();
    let write = started.elapsed();
    check(
        ledger.total_bytes == bytes.len() as u64 && ledger.total_bytes == predicted.serialized,
        "writer size",
    )?;
    let mut reader = SaltV2PackageReader::new_strict(Cursor::new(bytes.as_slice()))?;
    check(
        reader.ledger() == ledger && reader.codec() == codec && reader.len() == items.len(),
        "strict reader disagrees",
    )?;
    let runtime = reader.indexed_runtime_ledger()?;
    check(
        runtime.steady_resident_bytes() == predicted.resident && runtime.dense_shadow_bytes() == 0,
        "indexed size",
    )?;
    let mut identities = Vec::with_capacity(items.len());
    let mut semantic = blake3::Hasher::new();
    for item in items {
        let id = compare_one(&mut reader, item)?;
        identities.push(id);
        semantic.update(&id);
    }
    reader.verify_unchanged()?;
    let read = started.elapsed() - write;
    let row = json!({"codec":format!("{codec:?}"),"package_id":reader.package_id().to_string(),
     "tensors":items.len(),"present_planes":count,"tiles":ledger.allocation_tiles,
     "serialized":ledger.total_bytes,"resident":runtime.steady_resident_bytes(),
     "payload":ledger.payload_bytes,"scales":ledger.scales_bytes,"map":ledger.maps_bytes,
     "headers":ledger.headers_bytes,"transform":ledger.transform_bytes,"padding":ledger.padding_bytes,
     "rank":runtime.rank_prefix_bytes(),"digest":semantic.finalize().to_hex().to_string(),
     "encode_us":write.as_micros(),"read_compare_us":read.as_micros()});
    Ok((row, identities))
}

fn run(path: &Path) -> Result<Value> {
    let file = File::open(path)?;
    check(
        file.metadata()?.len() == SOURCE_BYTES as u64,
        "expected fixed 64-expert-equivalent staging length",
    )?;
    let mut data = Vec::with_capacity(SOURCE_BYTES);
    file.take((SOURCE_BYTES + 1) as u64)
        .read_to_end(&mut data)?;
    check(data.len() == SOURCE_BYTES, "input length changed")?;
    let items = matrices(&data, EXPERTS)?;
    let (d2, a) = roundtrip(&items, SaltV2Codec::D2)?;
    let (b3, b) = roundtrip(&items, SaltV2Codec::B3)?;
    check(a == b, "different semantic digests")?;
    Ok(json!({"d2":d2,"b3":b3,"staging_blake3":blake3::hash(&data).to_hex().to_string()}))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let file = args
        .next()
        .ok_or_else(|| io::Error::other("expected private staging file"))?;
    check(args.next().is_none(), "unexpected argument")?;
    println!("{}", run(Path::new(&file))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Vec<u8> {
        let mut bytes = vec![2; 8192];
        bytes.extend(vec![0x19; 8192 * 2 * 64]);
        bytes.extend([0u8, 60, 0, 64].repeat(8192 * 2));
        bytes.extend(vec![3; 3072]);
        bytes.extend(vec![2; 1024]);
        let n = 4096 * 2 + 3072;
        bytes.extend(vec![0x86; n * 64]);
        bytes.extend([0u8, 64, 0, 60].repeat(n));
        bytes
    }
    #[test]
    fn actual_ragged_bytes_and_canonical_ids() -> Result<()> {
        let input = fixture();
        let items = matrices(&input, 1)?;
        let (d, a) = roundtrip(&items, SaltV2Codec::D2)?;
        let (b, c) = roundtrip(&items, SaltV2Codec::B3)?;
        assert_eq!(a, c);
        assert_eq!(
            d["resident"].as_u64().unwrap() - b["resident"].as_u64().unwrap(),
            12 * PLANES as u64
        );
        assert_eq!(d["map"], 3072);
        assert_eq!(d["rank"], 184);
        Ok(())
    }
    #[test]
    fn reject_invalid_staging_before_comparison() {
        let mut input = fixture();
        assert!(matrices(&input[1..], 1).is_err());
        input.push(0);
        assert!(matrices(&input, 1).is_err());
        input.pop();
        input[8192] = 0xff;
        assert!(matrices(&input, 1).unwrap()[0].plane(0).is_err());
        input[8192] = 0x55;
        input[8192 + 8192 * 2 * 64 + 1] = 0x7c;
        assert!(matrices(&input, 1).unwrap()[0].plane(0).is_err());
        input[0] = 1;
        assert!(matrices(&input, 1).is_err());
        input[0] = 3;
        assert!(matrices(&input, 1).is_err());
    }
    #[test]
    fn same_shape_code_change_alters_semantic_digest() -> Result<()> {
        let mut input = fixture();
        let items = matrices(&input, 1)?;
        let (_, a) = roundtrip(&items, SaltV2Codec::D2)?;
        input[8192] ^= 1;
        let items = matrices(&input, 1)?;
        let (_, b) = roundtrip(&items, SaltV2Codec::B3)?;
        assert_ne!(a, b);
        Ok(())
    }
}
