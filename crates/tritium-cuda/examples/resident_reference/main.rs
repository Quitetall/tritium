//! Independent CPU model for the resident image probes. The fixture producer
//! passes the grid and typed buffers. This executable never loads a driver.
use anyhow::{Result, bail, ensure};
use half::{bf16, f16};
use std::io::{Read, Write};

mod draft;
mod target;

struct Case {
    x: usize,
    y: usize,
    threads: usize,
    fields: Vec<Vec<f64>>,
    outputs: Vec<(usize, String)>,
}

impl Case {
    fn data(&self, index: usize) -> &[f64] {
        &self.fields[index]
    }
    fn n(&self, index: usize) -> usize {
        assert_eq!(self.data(index).len(), 1);
        self.fields[index][0] as usize
    }
    fn f(&self, index: usize) -> f64 {
        assert_eq!(self.data(index).len(), 1);
        self.fields[index][0]
    }

    fn read(bytes: &[u8]) -> Result<Self> {
        let end = bytes
            .windows(2)
            .position(|x| x == b"\n\n")
            .ok_or_else(|| anyhow::anyhow!("missing fixture header"))?;
        ensure!(end <= 1024, "oversized header");
        let mut lines = std::str::from_utf8(&bytes[..end])?.lines();
        let grid = lines
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            grid.len() == 3 && grid.iter().all(|&x| (1..=65535).contains(&x)),
            "bad grid"
        );
        let mut fields = Vec::new();
        let mut outputs = Vec::new();
        let mut data = &bytes[end + 2..];
        for line in lines {
            let spec = line.split_whitespace().collect::<Vec<_>>();
            let [kind, count, mode] = spec.as_slice() else {
                bail!("bad field")
            };
            let width = match *kind {
                "i8" | "u8" => 1,
                "f16" | "bf16" => 2,
                "i32" | "u32" | "f32" => 4,
                _ => bail!("unknown wire type"),
            };
            let n = count.parse::<usize>()?;
            ensure!(
                n <= data.len() / width && matches!(*mode, "in" | "out"),
                "bad field length or mode"
            );
            let (raw, rest) = data.split_at(n * width);
            if *mode == "out" {
                ensure!(n > 0, "empty output");
                outputs.push((fields.len(), (*kind).to_owned()));
            }
            fields.push(
                raw.chunks_exact(width)
                    .map(|b| match *kind {
                        "u8" => f64::from(b[0]),
                        "i8" => f64::from(b[0] as i8),
                        "i32" => f64::from(i32::from_le_bytes(b.try_into().unwrap())),
                        "u32" => f64::from(u32::from_le_bytes(b.try_into().unwrap())),
                        "f16" => f16::from_le_bytes(b.try_into().unwrap()).to_f64(),
                        "bf16" => bf16::from_le_bytes(b.try_into().unwrap()).to_f64(),
                        _ => f64::from(f32::from_le_bytes(b.try_into().unwrap())),
                    })
                    .collect(),
            );
            data = rest;
        }
        ensure!(
            data.is_empty() && !outputs.is_empty(),
            "trailing bytes or no outputs"
        );
        Ok(Self {
            x: grid[0],
            y: grid[1],
            threads: grid[2],
            fields,
            outputs,
        })
    }

    fn write(&self, mut dest: impl Write) -> Result<()> {
        for (index, kind) in &self.outputs {
            let mut bytes = Vec::new();
            for &v in self.data(*index) {
                ensure!(v.is_finite(), "unwritten output {index}");
                match kind.as_str() {
                    "f16" => bytes.extend(f16::from_f64(v).to_le_bytes()),
                    "f32" => bytes.extend((v as f32).to_le_bytes()),
                    "i32" => bytes.extend((v as i32).to_le_bytes()),
                    "u32" => bytes.extend((v as u32).to_le_bytes()),
                    _ => bail!("unknown output type"),
                }
            }
            dest.write_all(&bytes)?;
        }
        Ok(())
    }
}

fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn norm(x: &[f64], eps: f64) -> f64 {
    (x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64 + eps).sqrt()
}
fn rope(row: &mut [f64], freq: &[f64], pos: usize) {
    let (left, right) = row.split_at_mut(freq.len());
    for ((a, b), &angle) in left.iter_mut().zip(right).zip(freq) {
        let (s, c) = ((angle as f32 * pos as f32) as f64).sin_cos();
        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
    }
}

// The first four buffers have the same meaning in both attention families.
fn attention(c: &mut Case, dim: usize, kv: usize, scale: f64, spans: &[std::ops::Range<usize>]) {
    let mut result = Vec::with_capacity(c.x * c.y * dim);
    for (row, span) in spans.iter().enumerate() {
        for head in 0..c.x {
            let first = (row * c.x + head) * dim;
            let query = &c.data(0)[first..first + dim];
            let index = |j: usize| (j * kv + head * kv / c.x) * dim;
            let scores = span
                .clone()
                .map(|j| {
                    let offset = index(j);
                    query
                        .iter()
                        .zip(&c.data(1)[offset..offset + dim])
                        .map(|(q, k)| q * k)
                        .sum::<f64>()
                        * scale
                })
                .collect::<Vec<_>>();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            for i in 0..dim {
                result.push(
                    span.clone()
                        .zip(&weights)
                        .map(|(j, w)| w * c.data(2)[index(j) + i])
                        .sum::<f64>()
                        / sum,
                );
            }
        }
    }
    c.fields[3].copy_from_slice(&result);
}

fn main() -> Result<()> {
    let name = std::env::args().nth(1).expect("kernel name");
    let mut raw = Vec::new();
    std::io::stdin().take(64 << 20).read_to_end(&mut raw)?;
    let mut case = Case::read(&raw)?;
    if let Some(op) = name.strip_prefix("q35_") {
        target::evaluate(&mut case, op)?;
    } else if let Some(op) = name.strip_prefix("dflash_") {
        draft::evaluate(&mut case, op)?;
    } else {
        bail!("unknown module")
    }
    case.write(std::io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_output_are_checked() {
        let mut valid = b"1 1 256\nf32 1 out\n\n".to_vec();
        valid.extend(2_f32.to_le_bytes());
        let mut case = Case::read(&valid).unwrap();
        let mut output = Vec::new();
        case.write(&mut output).unwrap();
        assert_eq!(output, 2_f32.to_le_bytes());
        case.fields[0][0] = f64::NAN;
        assert!(case.write(Vec::new()).is_err());
        assert!(Case::read(&valid[..valid.len() - 1]).is_err());
        valid.push(0);
        assert!(Case::read(&valid).is_err());
        assert!(Case::read(b"1 1 256\nf32 0 in\n\n").is_err());
    }
    #[test]
    fn split_half_rope_rotates_only_a_prefix() {
        let mut x = [3., 4., 5., 6., 7., 8.];
        rope(&mut x, &[std::f64::consts::FRAC_PI_2, 0.], 1);
        assert!((x[0] + 5.).abs() < 1e-6);
        assert!((x[2] - 3.).abs() < 1e-6);
        assert_eq!((x[1], x[3], x[4], x[5]), (4., 6., 7., 8.));
    }
}
