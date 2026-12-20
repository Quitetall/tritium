//! ADR 0195: two independently scaled ternary planes per hashed PLE row.
use super::{
    NnError, Path, PleStorage, Qwen4PleShardTable, SafetensorsFile, io_error, prepack,
    read_exact_at,
};
use rayon::prelude::*;
use std::sync::Mutex;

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
    stamp: prepack::Stamp,
    cache: Mutex<Vec<Record>>,
}

// Fixed resident budget, not proportional to the 160M-row vocabulary.
// The tag must match in full. Store the original bytes, never expanded f32.
#[derive(Debug, Clone, Copy)]
struct Record {
    tag: u64,
    data: [u8; WIDTH],
}
const EMPTY: Record = Record {
    tag: u64::MAX,
    data: [0; WIDTH],
};
const CACHE_ROWS: usize = 1 << 17;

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
        let stamp = prepack::stamp(&file.file)?;
        let slots = if cfg!(target_os = "linux") {
            rows.min(CACHE_ROWS as u64) as usize
        } else {
            0
        };
        Ok(Self {
            rows,
            row_dim: DIM,
            storage: PleStorage::T2(PackedRows {
                file,
                codec,
                stamp,
                cache: Mutex::new(vec![EMPTY; slots]),
            }),
        })
    }
}

impl PackedRows {
    pub(super) fn gather(&self, rows: &[u64], out: &mut [f32], count: u64) -> Result<(), NnError> {
        let file = &self.file;
        if prepack::stamp(&file.file)? != self.stamp {
            return Err(io_error(&file.path, "PLE table changed after open"));
        }
        if let Some(row) = rows.iter().find(|&&r| r >= count) {
            return Err(io_error(
                &file.path,
                format!("PLE row {row} outside 0..{count}"),
            ));
        }
        // Bound scratch even for a long prefill. One token normally has 16 heads.
        for (ids, dst) in rows.chunks(512).zip(out.chunks_mut(512 * DIM)) {
            let mut small = [EMPTY; 16];
            let mut large;
            let records = if ids.len() <= small.len() {
                &mut small[..ids.len()]
            } else {
                large = vec![EMPTY; ids.len()];
                &mut large[..]
            };
            self.read_batch(ids, records, dst)?;
        }
        Ok(())
    }

    fn read_batch(
        &self,
        rows: &[u64],
        records: &mut [Record],
        out: &mut [f32],
    ) -> Result<(), NnError> {
        let file = &self.file;
        let (_, width) = self.codec.layout();
        let cache = || {
            self.cache
                .lock()
                .map_err(|_| io_error(&file.path, "PLE cache poisoned"))
        };
        let mut misses = 0;
        {
            let slots = cache()?;
            for (&id, record) in rows.iter().zip(records.iter_mut()) {
                if !slots.is_empty() && slots[id as usize % slots.len()].tag == id {
                    *record = slots[id as usize % slots.len()];
                } else {
                    misses += 1;
                }
            }
        }
        let read = |(&id, record): (&u64, &mut Record)| -> Result<(), NnError> {
            if record.tag != id {
                read_exact_at(
                    &file.file,
                    &mut record.data[..width],
                    file.data_start + id * width as u64,
                )
                .map_err(|e| io_error(&file.path, e))?;
                record.tag = id;
            }
            Ok(())
        };
        // Never hold the cache mutex across I/O. Preserve the file format's
        // independent positioned reads, with at most eight chunks in flight.
        if misses >= 8 {
            let n = rows.len().div_ceil(8);
            rows.par_chunks(n)
                .zip(records.par_chunks_mut(n))
                .try_for_each(|(r, b)| r.iter().zip(b).try_for_each(read))?;
        } else if misses != 0 {
            rows.iter().zip(records.iter_mut()).try_for_each(read)?;
        }
        for (entry, values) in records.iter().zip(out.as_chunks_mut::<DIM>().0) {
            let record = &entry.data;
            match self.codec {
                Codec::D2 => decode(record, values),
                Codec::B3 => decode_b3(record.first_chunk().unwrap(), values),
            }
            .map_err(|e| io_error(&file.path, format!("row {}: {e}", entry.tag)))?;
        }
        if misses != 0 {
            let mut slots = cache()?;
            let len = slots.len();
            if len != 0 {
                for record in records {
                    slots[record.tag as usize % len] = *record;
                }
            }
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
