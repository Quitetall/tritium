//! Transcode an existing local Qwen4 T2 checkpoint, never refit.
//! Usage: qwen4_ple_b3 build|verify D2_CHECKPOINT B3_CHILD
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::Path,
};
use tritium_nn::{
    QWEN4_PLE_T2_B3_EXTENSION, QWEN4_PLE_T2_EXTENSION, Qwen4PleEmbeddingTable,
    Qwen4TernaryCheckpoint,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TABLE: &str = "ple-t2.safetensors";
const MANIFEST: &str = "tritium-ternary.json";
const BATCH: usize = 131072;
const ROWS: usize = 160003584;

fn pack(src: &[u8; 68], dst: &mut [u8; 56]) -> bool {
    for (d, s) in dst[..52]
        .as_chunks_mut::<26>()
        .0
        .iter_mut()
        .zip(src[..64].as_chunks::<32>().0)
    {
        let mut digits = [1u8; 130];
        for (chunk, &v) in digits.as_chunks_mut::<4>().0.iter_mut().zip(s) {
            if v & (v >> 1) & 0x55 != 0 {
                return false;
            }
            chunk.copy_from_slice(&[v & 3, (v >> 2) & 3, (v >> 4) & 3, v >> 6]);
        }
        for (byte, t) in d.iter_mut().zip(digits.as_chunks::<5>().0) {
            *byte = t[0] + 3 * t[1] + 9 * t[2] + 27 * t[3] + 81 * t[4];
        }
    }
    dst[52..].copy_from_slice(&src[64..]);
    [65, 67].iter().all(|&i| src[i] & 0x7c != 0x7c)
}

// Independent inverse comparison: consume every physical digit and scale bit,
// including signed zero. Never reduce to a comparison of dequantized sums.
fn equal(src: &[u8; 68], dst: &[u8; 56]) -> bool {
    if src[64..] != dst[52..] || [65, 67].iter().any(|&i| src[i] & 0x7c == 0x7c) {
        return false;
    }
    for p in 0..2 {
        for j in 0..26 {
            let mut byte = dst[26 * p + j];
            for k in 0..5 {
                let n = j * 5 + k;
                let want = if n < 128 {
                    (src[32 * p + n / 4] >> (2 * (n % 4))) & 3
                } else {
                    1
                };
                if byte % 3 != want {
                    return false;
                }
                byte /= 3;
            }
            if byte != 0 {
                return false;
            }
        }
    }
    true
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(result, "{b:02x}").unwrap();
    }
    result
}

fn header() -> Vec<u8> {
    let payload = ROWS * 56;
    let mut json = serde_json::to_vec(
        &json!({"ple_t2_b3_rows":{"dtype":"U8","shape":[ROWS,56],"data_offsets":[0,payload]}}),
    )
    .unwrap();
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend(json);
    bytes
}

fn stream(src: &Path, dst: &Path, writing: bool, expected: &str) -> Result<String> {
    let mut input = File::open(src.join(TABLE))?;
    let mut size = [0; 8];
    input.read_exact(&mut size)?;
    let len = usize::try_from(u64::from_le_bytes(size))?;
    if len > 1 << 20 || input.metadata()?.len() != (8 + len + ROWS * 68) as u64 {
        return Err("invalid D2 length".into());
    }
    let mut old_header = vec![0; len];
    input.read_exact(&mut old_header)?;
    let mut digest = Sha256::new();
    digest.update(size);
    digest.update(old_header);
    let path = dst.join(TABLE);
    let mut file = if writing {
        File::create_new(&path)?
    } else {
        File::open(&path)?
    };
    let head = header();
    if writing {
        file.write_all(&head)?;
    } else {
        let mut check = vec![0; head.len()];
        file.read_exact(&mut check)?;
        if check != head || file.metadata()?.len() != (head.len() + ROWS * 56) as u64 {
            return Err("invalid B3 header or length".into());
        }
    }
    let mut child = Sha256::new();
    child.update(head);
    let mut a = vec![0; BATCH * 68];
    let mut b = vec![0; BATCH * 56];
    for start in (0..ROWS).step_by(BATCH) {
        let count = BATCH.min(ROWS - start);
        let (a, b) = (&mut a[..count * 68], &mut b[..count * 56]);
        input.read_exact(a)?;
        if !writing {
            file.read_exact(b)?;
        }
        let ((), valid) = rayon::join(
            || digest.update(&*a),
            || {
                a.as_chunks::<68>()
                    .0
                    .par_iter()
                    .zip(b.as_chunks_mut::<56>().0.par_iter_mut())
                    .all(|(s, d)| if writing { pack(s, d) } else { equal(s, d) })
            },
        );
        if !valid {
            return Err(
                format!("invalid or mismatched record in batch starting at {start}").into(),
            );
        }
        child.update(&*b);
        if writing {
            file.write_all(b)?;
        }
        if start % (BATCH * 128) == 0 {
            eprintln!(
                "{} {}/{}",
                if writing { "build" } else { "verify" },
                start + count,
                ROWS
            );
        }
    }
    if writing {
        file.sync_all()?;
    }
    if hex(&digest.finalize()) != expected {
        return Err("D2 digest mismatch".into());
    }
    Ok(hex(&child.finalize()))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 || (args[0] != "build" && args[0] != "verify") {
        return Err("expected build|verify D2_CHECKPOINT B3_CHILD".into());
    }
    let src = Path::new(&args[1]).canonicalize()?;
    let dst = Path::new(&args[2]);
    let ck = Qwen4TernaryCheckpoint::open(&src, None)?;
    if ck.ple_table(1, 0)?.rows() != ROWS as u64 || ck.text().num_hidden_layers != 40 {
        return Err("expected 40-layer T2".into());
    }
    let raw = fs::read(src.join(MANIFEST))?;
    let mut manifest: Value = serde_json::from_slice(&raw)?;
    let tag = manifest["extensions"]
        .as_array_mut()
        .and_then(|v| v.iter_mut().find(|x| **x == QWEN4_PLE_T2_EXTENSION))
        .ok_or("expected a D2 T2 parent")?;
    *tag = json!(QWEN4_PLE_T2_B3_EXTENSION);
    let expected = manifest["ple_t2_provenance"]["table_sha256"]
        .as_str()
        .ok_or("missing D2 digest")?
        .to_owned();
    let build = args[0] == "build";
    #[cfg(not(unix))]
    if build {
        return Err("local linked builds require Unix".into());
    }
    let written = if build {
        fs::create_dir(dst)?;
        Some(stream(&src, dst, true, &expected)?)
    } else {
        None
    };
    let hash = stream(&src, dst, false, &expected)?;
    if written.is_some_and(|w| w != hash) {
        return Err("B3 digest changed during verification".into());
    }
    manifest["ple_t2_provenance"] = json!({"parent_manifest_sha256":hex(&Sha256::digest(&raw)),"parent_table_sha256":expected,"table_sha256":hash});
    for name in (0..40)
        .map(|i| format!("layer-{i:02}.safetensors"))
        .chain(["preserved.safetensors".into()])
    {
        let parent = src.join(&name);
        let child = dst.join(name);
        #[cfg(unix)]
        if build {
            std::os::unix::fs::symlink(&parent, &child)?;
        }
        if child.canonicalize()? != parent.canonicalize()? {
            return Err("shared weight does not match parent".into());
        }
    }
    if build {
        let mut file = File::create_new(dst.join(MANIFEST))?;
        file.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
        file.sync_all()?;
    }
    let child = Qwen4TernaryCheckpoint::open(dst, None)?;
    if child.ple_table(1, 0)?.rows() != ROWS as u64
        || serde_json::from_slice::<Value>(&fs::read(dst.join(MANIFEST))?)? != manifest
    {
        return Err("B3 child mismatch".into());
    }
    println!(
        "{}",
        json!({"rows":ROWS,"source_sha256":expected,"sha256":hash,"bytes":dst.join(TABLE).metadata()?.len(),"saved_payload_bytes":12*ROWS})
    );
    Ok(())
}

#[test]
fn canonical_planes_scales_and_padding() {
    use tritium_format::salt_v2::{pack_b3, unpack_d2};
    let mut d = [0x55; 68];
    d[64..].copy_from_slice(&[0, 128, 0, 60]);
    for n in 0..243 {
        let mut v = n;
        for i in 0..5 {
            d[i * 4] = v % 3;
            v /= 3;
        }
        let mut b = [0; 56];
        assert!(pack(&d, &mut b));
        for (p, plane) in d[..64].as_chunks::<32>().0.iter().enumerate() {
            assert_eq!(
                pack_b3(&unpack_d2(plane, 128).unwrap()).unwrap(),
                b[p * 26..(p + 1) * 26]
            );
        }
        assert!(equal(&d, &b));
        for i in [0, 25, 26, 51, 52, 55] {
            let mut bad = b;
            bad[i] ^= 1;
            assert!(!equal(&d, &bad));
        }
    }
    for (i, x) in [(0, 3), (63, 0xc0), (65, 0x7c), (67, 0xfc)] {
        let mut bad = d;
        bad[i] = x;
        assert!(!pack(&bad, &mut [0; 56]));
    }
}
