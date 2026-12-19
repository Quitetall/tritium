//! Check the native gather against an independent stream of reference rows.
//! Input records: little-endian u64 global row id, then 128 little-endian f32s.
//! Usage: qwen4_ple_check CHECKPOINT COUNT < rows.bin
use std::io::{self, Read};
use std::path::Path;
use tritium_nn::{Qwen4PleEmbeddingTable, Qwen4TernaryCheckpoint};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected checkpoint path")?;
    let count = args
        .next()
        .and_then(|n| n.to_str()?.parse::<usize>().ok())
        .filter(|&n| n != 0)
        .ok_or("expected positive row count")?;
    if args.next().is_some() {
        return Err("unexpected arguments".into());
    }
    let checkpoint = Qwen4TernaryCheckpoint::open(Path::new(&path), None)?;
    let table = checkpoint.ple_table(1, 0)?;
    if table.row_dim() != 128 {
        return Err("expected G128".into());
    }
    let mut input = io::stdin().lock();
    let mut reference = vec![0; 520 * 1024];
    let mut output = vec![0.0f32; 128 * 1024];
    let mut previous = None;
    for start in (0..count).step_by(1024) {
        let n = (count - start).min(1024);
        let batch = &mut reference[..n * 520];
        input.read_exact(batch)?;
        let mut ids = Vec::with_capacity(n);
        for row in batch.as_chunks::<520>().0 {
            let id = u64::from_le_bytes(row[..8].try_into()?);
            if previous.is_some_and(|p| id <= p) {
                return Err("reference ids must be strictly increasing".into());
            }
            previous = Some(id);
            ids.push(id);
        }
        table.gather_rows(&ids, &mut output[..128 * n])?;
        for ((id, values), row) in ids
            .iter()
            .zip(output.as_chunks::<128>().0)
            .zip(batch.as_chunks::<520>().0)
        {
            for (col, (&got, &expected)) in
                values.iter().zip(row[8..].as_chunks::<4>().0).enumerate()
            {
                let expected = f32::from_le_bytes(expected);
                if !expected.is_finite() || got != expected {
                    return Err(format!(
                        "row {id}, column {col}: native {got}, reference {expected}"
                    )
                    .into());
                }
            }
        }
    }
    if input.read(&mut [0])? != 0 {
        return Err("trailing input".into());
    }
    println!(
        "matched {count} distinct rows, {} values, table rows {}",
        count * 128,
        table.rows()
    );
    Ok(())
}
