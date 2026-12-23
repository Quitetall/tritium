use half::f16;
use std::{
    fs::File,
    io::{Cursor, Read, Seek},
    path::Path,
    time::Instant,
};
use tritium_format::salt_v2::SaltV2Codec;
use tritium_format::salt_v2_package::{
    SaltV2Package, SaltV2PackageReader, SaltV2Plane, SaltV2Tensor, SaltV2Tile,
    write_salt_v2_package,
};
fn probe<R: Read + Seek>(file: R, name: &str) {
    let begin = Instant::now();
    let mut reader = SaltV2PackageReader::new_strict(file).unwrap();
    let strict = begin.elapsed().as_micros();
    let names: Vec<_> = reader
        .tensor_names_encoded_order()
        .map(String::from)
        .collect();
    let now = Instant::now();
    let mut sample = 0u64;
    let mut planes = 0;
    let mut semantic = 0u64;
    for key in &names {
        semantic ^= u64::from_le_bytes(
            reader.semantic_tensor(key).unwrap().content_digest()[..8]
                .try_into()
                .unwrap(),
        );
        reader
            .visit_packed_tensor(key, |p| {
                sample = sample.wrapping_add(
                    u64::from(p.packed_bytes()[0]) + u64::from(p.scales()[0].to_bits()),
                );
                planes += 1;
            })
            .unwrap();
    }
    let visit = now.elapsed().as_micros();
    let now = Instant::now();
    reader.verify_unchanged().unwrap();
    let stable = now.elapsed().as_micros();
    println!(
        "{name} {} {} {} {} {} {} {} {} {}",
        reader.package_id(),
        reader.ledger().total_bytes,
        names.len(),
        planes,
        sample,
        semantic,
        strict,
        visit,
        stable
    );
}
fn main() {
    let arg: Vec<_> = std::env::args_os().collect();
    if arg.len() == 2 {
        probe(File::open(Path::new(&arg[1])).unwrap(), "disk");
        return;
    }
    for mixed in [false, true] {
        let w: Vec<_> = (0..768)
            .map(|i| {
                let digits = (0..256)
                    .map(|j| ((i * 7 + j * 31 + j / 7 + i / 3) % 3) as i8 - 1)
                    .collect();
                SaltV2Plane::new(digits, vec![f16::ONE, f16::from_f32(0.375)]).unwrap()
            })
            .collect();
        let chunks = 65536;
        let tiles: Vec<_> = (0..chunks)
            .map(|i| {
                let n = if mixed { 1 + i % 3 } else { 3 };
                SaltV2Tile::new((0..n).map(|j| w[(i + j * 256) % w.len()].clone()).collect())
                    .unwrap()
            })
            .collect();
        let tensor = SaltV2Tensor::new("projection", vec![4096, 4096], tiles).unwrap();
        let pack = SaltV2Package::new(SaltV2Codec::B3, vec![tensor]).unwrap();
        let data = write_salt_v2_package(&pack).unwrap().bytes;
        drop(pack);
        for _ in 0..4 {
            probe(Cursor::new(&data), if mixed { "ragged" } else { "P3" });
        }
    }
}
