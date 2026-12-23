//! Host arithmetic for the general decode differential. Consume only the
//! fixture inputs supplied by the launcher. No CUDA context or PTX is used.
use anyhow::{Result, ensure};
use half::f16;
use std::collections::BTreeMap;
use std::io::{Read, Write};

mod attention;
mod cache;
mod point;

#[derive(Clone)]
struct Array {
    kind: String,
    data: Vec<f32>,
}
type Inputs = BTreeMap<String, Array>;

impl Array {
    fn new(kind: &str, bytes: &[u8]) -> Result<Self> {
        let width = match kind {
            "i8" => 1,
            "u16" => 2,
            "i32" | "f32" => 4,
            _ => anyhow::bail!("bad element type"),
        };
        ensure!(
            !bytes.is_empty() && bytes.len().is_multiple_of(width),
            "bad element length"
        );
        let data = bytes
            .chunks_exact(width)
            .map(|v| match kind {
                "i8" => v[0] as i8 as f32,
                "u16" => f16::from_le_bytes(v.try_into().unwrap()).to_f32(),
                "i32" => i32::from_le_bytes(v.try_into().unwrap()) as f32,
                _ => f32::from_le_bytes(v.try_into().unwrap()),
            })
            .collect();
        Ok(Self {
            kind: kind.into(),
            data,
        })
    }
    fn emit(&self, out: &mut impl Write) -> Result<()> {
        let mut result = Vec::with_capacity(self.data.len() * 4);
        for &x in &self.data {
            match self.kind.as_str() {
                "i8" => result.push(x as i8 as u8),
                "u16" => result.extend(f16::from_f32(x).to_le_bytes()),
                "i32" => result.extend((x as i32).to_le_bytes()),
                _ => result.extend(x.to_le_bytes()),
            }
        }
        out.write_all(&result)?;
        Ok(())
    }
}

trait Fields {
    fn get_data(&self, key: &str) -> &[f32];
    fn scalar(&self, key: &str) -> usize;
    fn put(&mut self, key: &str, start: usize, row: &[f32]);
}
impl Fields for Inputs {
    fn get_data(&self, key: &str) -> &[f32] {
        &self[key].data
    }
    fn scalar(&self, key: &str) -> usize {
        self.get_data(key)[0] as usize
    }
    fn put(&mut self, key: &str, start: usize, row: &[f32]) {
        self.get_mut(key).expect("missing fixture output").data[start..start + row.len()]
            .copy_from_slice(row);
    }
}

fn softmax(values: &mut [f32]) {
    let mx = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in &mut *values {
        *v = f64::from(*v - mx).exp() as f32;
        sum += *v;
    }
    let inv = 1. / sum;
    for v in values {
        *v *= inv;
    }
}

fn tree(values: &mut [f32]) -> f32 {
    assert!(values.len().is_power_of_two());
    let mut n = values.len() / 2;
    while n > 0 {
        let (low, rest) = values.split_at_mut(n);
        for (x, b) in low.iter_mut().zip(rest) {
            *x += *b;
        }
        n /= 2;
    }
    values[0]
}

// Each line of the ASCII header describes one named scalar or array.
// The payload follows in field order. Only mutable buffers are returned,
// including untouched padding, in the same order as the launch.
fn evaluate(name: &str, raw: &[u8], output: &mut impl Write) -> Result<()> {
    let end = raw
        .windows(2)
        .position(|b| b == b"\n\n")
        .ok_or_else(|| anyhow::anyhow!("missing header"))?;
    ensure!(end <= 4096, "oversized header");
    let mut payload = &raw[end + 2..];
    let mut inputs = Inputs::new();
    let mut outputs = vec![];
    for line in std::str::from_utf8(&raw[..end])?.lines() {
        let parts = line.split_whitespace().collect::<Vec<_>>();
        let [key, kind, len, mode] = parts.as_slice() else {
            anyhow::bail!("invalid fixture field");
        };
        let size = len.parse::<usize>()?;
        ensure!(
            size <= payload.len() && matches!(*mode, "r" | "w"),
            "invalid buffer"
        );
        ensure!(
            inputs
                .insert((*key).into(), Array::new(kind, &payload[..size])?)
                .is_none(),
            "duplicate field"
        );
        if *mode == "w" {
            outputs.push(*key);
        }
        payload = &payload[size..];
    }
    ensure!(
        payload.is_empty() && !outputs.is_empty(),
        "trailing bytes or missing outputs"
    );
    let mut result = Inputs::new();
    for &key in &outputs {
        result.insert(key.to_string(), inputs[key].clone());
    }
    if name.starts_with("gqa_attention_") {
        attention::reference(name, &inputs, &mut result)?;
    } else if name.starts_with("kv_append_") || name.starts_with("rope_") {
        cache::reference(name, &inputs, &mut result)?;
    } else {
        point::reference(name, &inputs, &mut result)?;
    }
    for key in outputs {
        result[key].emit(output)?;
    }
    Ok(())
}

pub(super) fn run(name: &str) -> Result<()> {
    let mut raw = vec![];
    std::io::stdin()
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut raw)?;
    ensure!(raw.len() <= 16 * 1024 * 1024, "oversized fixture");
    evaluate(name, &raw, &mut std::io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_damaged_arrays_and_unknown_names() {
        for bad in [
            b"x f32 4 w\n\n".as_slice(),
            b"t i32 1 r\n\n1",
            b"x f32 4 w\nx i32 4 r\n\n12345678",
            b"x i8 1 w\n\n12",
            b"x f32 4 w\n\n1234",
        ] {
            assert!(evaluate("unregistered", bad, &mut vec![]).is_err());
        }
    }
    #[test]
    fn exact_identity_and_unmodified_tail() {
        let mut raw = b"x f32 12 w\ny f32 8 r\nn i32 4 r\n\n".to_vec();
        for x in [1f32, -2., 42., 3., 4.] {
            raw.extend(x.to_le_bytes());
        }
        raw.extend(2i32.to_le_bytes());
        let mut result = vec![];
        evaluate("residual_add_f32", &raw, &mut result).unwrap();
        assert_eq!(Array::new("f32", &result).unwrap().data, [4., 2., 42.]);
    }
}
