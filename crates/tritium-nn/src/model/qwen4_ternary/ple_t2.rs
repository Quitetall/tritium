//! ADR 0195: two independently scaled ternary planes per hashed PLE row.
use super::{
    NnError, Path, PleStorage, Qwen4PleShardTable, SafetensorsFile, io_error, read_exact_at,
};

/// Qwen4 checkpoint extension: a file-backed, two-plane G128 n-gram table.
pub const QWEN4_PLE_T2_EXTENSION: &str = "ple-t2-v1";
/// Two SALT B3 planes per G128 row, with the same two FP16 scales as T2.
pub const QWEN4_PLE_T2_B3_EXTENSION: &str = "ple-t2-b3-v1";
pub(super) const FILE: &str = "ple-t2.safetensors";
const DIM: usize = 128;
const WIDTH: usize = 68;
const B3_WIDTH: usize = 56;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Codec {
    D2,
    B3,
}

impl Codec {
    fn layout(self) -> (&'static str, usize) {
        match self {
            Self::D2 => ("ple_t2_rows", WIDTH),
            Self::B3 => ("ple_t2_b3_rows", B3_WIDTH),
        }
    }
}

#[derive(Debug)]
pub(super) struct PackedRows {
    file: SafetensorsFile,
    codec: Codec,
}

impl Qwen4PleShardTable {
    pub(super) fn open_t2(dir: &Path, rows: u64, codec: Codec) -> Result<Self, NnError> {
        let path = dir.join(FILE);
        let file = SafetensorsFile::open(&path)?;
        let (name, width) = codec.layout();
        let entry = file.entry(name)?;
        let actual = file.file.metadata().map_err(|e| io_error(&path, e))?.len();
        if file.entries.len() != 1
            || rows == 0
            || entry.dtype != "U8"
            || entry.shape
                != [
                    usize::try_from(rows).map_err(|e| io_error(&path, e))?,
                    width,
                ]
            || entry.start != file.data_start
            || rows.checked_mul(width as u64) != Some(entry.len)
            || entry.start.checked_add(entry.len) != Some(actual)
        {
            return Err(io_error(
                &path,
                format!("expected one U8 {name} tensor with {width} bytes per row"),
            ));
        }
        Ok(Self {
            rows,
            row_dim: DIM,
            storage: PleStorage::T2(PackedRows { file, codec }),
        })
    }
}

impl PackedRows {
    pub(super) fn gather(&self, rows: &[u64], out: &mut [f32], count: u64) -> Result<(), NnError> {
        let file = &self.file;
        let mut record = [0u8; WIDTH];
        let (_, width) = self.codec.layout();
        for (&row, values) in rows.iter().zip(out.as_chunks_mut::<DIM>().0) {
            if row >= count {
                return Err(io_error(
                    &file.path,
                    format!("PLE row {row} outside 0..{count}"),
                ));
            }
            // The entire span was checked at open. No heap allocation per token.
            read_exact_at(
                &file.file,
                &mut record[..width],
                file.data_start + row * width as u64,
            )
            .map_err(|e| io_error(&file.path, e))?;
            match self.codec {
                Codec::D2 => decode(&record, values),
                Codec::B3 => decode_b3(record.first_chunk().unwrap(), values),
            }
            .map_err(|e| io_error(&file.path, format!("row {row}: {e}")))?;
        }
        Ok(())
    }
}

fn decode(record: &[u8; WIDTH], out: &mut [f32; DIM]) -> Result<(), &'static str> {
    let scale = |i: usize| half::f16::from_le_bytes([record[i], record[i + 1]]).to_f32();
    let (a, b) = (scale(64), scale(66));
    if !a.is_finite() || !b.is_finite() {
        return Err("nonfinite PLE scale");
    }
    for (i, chunk) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (mut x, mut y) = (record[i], record[32 + i]);
        for v in chunk {
            let (u, w) = (x & 3, y & 3);
            if u == 3 || w == 3 {
                return Err("reserved D2 code");
            }
            *v = a * (f32::from(u) - 1.0) + b * (f32::from(w) - 1.0);
            x >>= 2;
            y >>= 2;
        }
    }
    Ok(())
}

fn decode_b3(record: &[u8; B3_WIDTH], out: &mut [f32; DIM]) -> Result<(), &'static str> {
    let scale = |i: usize| half::f16::from_le_bytes([record[i], record[i + 1]]).to_f32();
    let (a, b) = (scale(52), scale(54));
    if !a.is_finite() || !b.is_finite() {
        return Err("nonfinite PLE scale");
    }
    for (i, chunk) in out.chunks_mut(5).enumerate() {
        let (mut x, mut y) = (record[i], record[26 + i]);
        if x >= 243 || y >= 243 {
            return Err("reserved B3 code");
        }
        for v in chunk {
            *v = a * (f32::from(x % 3) - 1.) + b * (f32::from(y % 3) - 1.);
            x /= 3;
            y /= 3;
        }
        // SALT pads the last two slots of each plane with semantic zero.
        if i == 25 && (x != 4 || y != 4) {
            return Err("noncanonical B3 padding");
        }
    }
    Ok(())
}
