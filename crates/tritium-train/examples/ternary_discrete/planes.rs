//! Independent credit for a coarse and a fine trit. Numerators stay in
//! integer units of 1/3. A zero-initialized fine plane preserves every logit.
use super::{
    Example, Model, Stats,
    signal::{Activation, Signal, threshold},
};
use serde_json::{Value, json};

#[derive(Debug, Clone)]
struct Plane {
    trits: Vec<i8>,
    evidence: Vec<i16>,
    master: Vec<f32>,
    scale: i64,
    cost: u32,
    stats: Stats,
    delayed: u64,
}

impl Plane {
    fn new(trits: Vec<i8>, scale: i64, cost: u32) -> Self {
        let stats = Stats::new(trits.len());
        let evidence = trits.iter().map(|&w| i16::from(w) * 512).collect();
        Self {
            trits,
            scale,
            cost,
            evidence,
            master: Vec::new(),
            stats,
            delayed: 0,
        }
    }

    fn use_master(&mut self) {
        self.master = self.trits.iter().map(|&t| f32::from(t)).collect();
        self.evidence = Vec::new();
    }

    fn master_step(&mut self, i: usize, g: f32, shift: u32) -> i8 {
        if g == 0. {
            return 0;
        }
        self.stats.nonzero += 1;
        let old = self.trits[i];
        let value = self.master[i] - g * 2f32.powi(-5 - (shift + self.cost) as i32);
        assert!(value.is_finite());
        self.stats.underflow += u64::from(value == self.master[i]);
        self.master[i] = value;
        let t = value.round().clamp(-1., 1.) as i8;
        self.stats.change(i, &mut self.trits[i], t);
        (t - old) * self.scale as i8
    }

    fn apply(&mut self, i: usize, credit: i64, shift: u32, margin: i64) -> i8 {
        if credit == 0 {
            return 0;
        }
        self.stats.nonzero += 1;
        let old = self.trits[i];
        // 2^-11 credit, 512 units/trit. Nearest step, half retention.
        let bits = shift + 7 + self.cost;
        let step = (credit + (1_i64 << (bits - 1))) >> bits;
        self.stats.underflow += u64::from(step == 0);
        let v = i64::from(self.evidence[i]) - step;
        let amount = v.clamp(-32767, 32767);
        self.stats.saturated += u64::from(v != amount);
        let t = threshold(amount, old, margin);
        if margin > 0 && t != threshold(amount, old, 0) {
            self.delayed += 1;
        }
        let center = 512 * i64::from(t);
        let value = if old == t {
            amount
        } else {
            center + (amount - center) / 2
        };
        self.evidence[i] = value as i16;
        self.stats.change(i, &mut self.trits[i], t);
        (t - old) * self.scale as i8
    }
}

#[derive(Debug, Clone)]
pub(super) struct Planes {
    net: Model,
    layers: Vec<Plane>,
    grow: Option<u64>,
    shift: u32,
    cost: u32,
    output_only: bool,
    ste: bool,
    master: bool,
    split: usize,
    signal: Signal,
}

fn slope(trit: i8, plus: i64, minus: i64) -> i64 {
    match trit {
        -1 => plus,
        0 => (plus + minus) / 2,
        1 => minus,
        _ => unreachable!(),
    }
}

impl Planes {
    pub(super) fn new(m: Model, arm: &str, shift: u32, steps: u64) -> Self {
        let split = m.inputs * m.hidden;
        let mut value = Self {
            layers: vec![Plane::new(m.trits.clone(), 3, 0)],
            net: m,
            shift,
            cost: u32::from(matches!(
                arm,
                "salt/cost"
                    | "salt/ste16"
                    | "salt/master"
                    | "salt/hints"
                    | "salt/a8"
                    | "salt/a4"
                    | "salt/e8"
                    | "salt/e4"
                    | "salt/a8e8"
                    | "salt/a4e4"
                    | "salt/scale"
                    | "salt/scale8"
                    | "salt/hyst"
                    | "salt/hyst8"
            )),
            ste: matches!(arm, "salt/ste16" | "salt/master" | "salt/master-output"),
            master: matches!(arm, "salt/master" | "salt/master-output"),
            grow: match arm {
                "salt/one" => None,
                "salt/grow" => Some(steps / 2),
                "salt/two" | "salt/output" | "salt/cost" | "salt/ste16" | "salt/master"
                | "salt/master-output" | "salt/hints" | "salt/a8" | "salt/a4" | "salt/e8"
                | "salt/e4" | "salt/a8e8" | "salt/a4e4" | "salt/scale" | "salt/scale8"
                | "salt/hyst" | "salt/hyst8" => Some(0),
                _ => unreachable!(),
            },
            output_only: matches!(arm, "salt/output" | "salt/master-output"),
            split,
            signal: Signal::new(arm),
        };
        for t in &mut value.net.trits {
            *t *= 3;
        }
        if value.grow == Some(0) {
            value.add_plane();
        }
        if value.master {
            for layer in &mut value.layers {
                layer.use_master();
            }
        }
        value
    }

    // Snapshot the independent, uncompressed oracle. Check both the
    // explicit trits and the deployed numerator before encoding an edge.
    pub(super) fn write_pairs(&self, dst: &mut [u32]) -> Result<(), String> {
        let [a, b] = self.layers.as_slice() else {
            return Err("expected two planes".into());
        };
        if [a.evidence.len(), b.evidence.len(), self.net.trits.len()] != [dst.len(); 3] {
            return Err("incompatible evidence lengths".into());
        }
        for (i, pair) in dst.iter_mut().enumerate() {
            let x = a.evidence[i];
            let y = b.evidence[i];
            if super::state::trit(i64::from(x), 512) != a.trits[i]
                || super::state::trit(i64::from(y), 512) != b.trits[i]
                || 3 * a.trits[i] + b.trits[i] != self.net.trits[i]
            {
                return Err(format!("evidence cannot recover edge {i}"));
            }
            *pair = u32::from(x as u16) | (u32::from(y as u16) << 16);
        }
        Ok(())
    }
    pub(super) fn pairs(&self) -> Result<Vec<u32>, String> {
        let mut pairs = vec![0; self.net.trits.len()];
        self.write_pairs(&mut pairs)?;
        Ok(pairs)
    }

    pub(super) fn set_scale(&mut self, scale: super::signal::Scale) {
        assert_eq!(self.net.version, 0);
        self.signal.set_scale(scale);
    }

    fn add_plane(&mut self) {
        assert_eq!(self.layers.len(), 1);
        let offset = if self.output_only { self.split } else { 0 };
        self.layers.push(Plane::new(
            vec![0; self.net.trits.len() - offset],
            1,
            self.cost,
        ));
        self.grow = None;
    }

    fn forward(&self, x: &Example) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
        let m = &self.net;
        let raw: Vec<_> = m.trits[..self.split]
            .chunks_exact(m.inputs)
            .map(|r| {
                r.iter()
                    .zip(&x.pixels)
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum::<i64>()
            })
            .collect();
        let hidden: Vec<_> = raw.iter().map(|&v| self.signal.activation.at(v)).collect();
        let output = m.trits[self.split..]
            .chunks_exact(m.hidden)
            .map(|r| {
                r.iter()
                    .zip(&hidden)
                    .map(|(&a, &b)| i64::from(a) * b)
                    .sum::<i64>()
            })
            .collect();
        (raw, hidden, output)
    }

    #[cfg(test)]
    pub(super) fn step(&mut self, x: &Example, step: u64) {
        self.step_with_hint(x, step, None);
    }

    pub(super) fn step_with_hint(&mut self, x: &Example, step: u64, hint: Option<&[i64]>) {
        if self.grow == Some(step) {
            self.add_plane();
        }
        let (raw, h, mut err) = self.forward(x);
        self.signal.observe(&raw, &h, &err, x.label);
        if let Some(hint) = hint {
            assert_eq!(hint.len(), err.len());
            for (e, &t) in err.iter_mut().zip(hint) {
                *e -= t;
            }
        } else {
            err[x.label] -= 256 * self.signal.denom;
        }
        self.signal.errors(&mut err);
        let pixels: Vec<_> = x
            .pixels
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .collect();
        let m = &mut self.net;
        for j in 0..m.hidden {
            let rem = raw[j] - h[j] * 768;
            if h[j] == 0 && (self.ste || self.signal.activation.at(raw[j] + 765) == 0) {
                continue;
            }
            let mut linear = 0;
            let mut square = 0;
            for (k, &e) in err.iter().enumerate() {
                let w = i64::from(m.trits[self.split + k * m.hidden + j]);
                linear += 2 * e * w;
                square += w * w;
            }
            for &(col, &v) in &pixels {
                let i = j * m.inputs + col;
                for (p, b) in self.layers.iter_mut().enumerate() {
                    if self.output_only && p > 0 {
                        break;
                    }
                    let d = b.scale * i64::from(v);
                    if self.ste {
                        // Linear extension of hidden truncation. Use the same
                        // raw loss and trit spacing as the finite-credit arms.
                        m.trits[i] += if self.master {
                            b.master_step(i, (linear * d) as f32 / (216. * 2048.), self.shift)
                        } else {
                            b.apply(i, linear * d / 216, self.shift, self.signal.margin)
                        };
                        continue;
                    }
                    let (up, down) = if self.signal.activation == Activation::Original {
                        let up = if rem + d >= 768 { linear + square } else { 0 };
                        let down = if h[j] > 0 && rem < d {
                            linear - square
                        } else {
                            0
                        };
                        (up, down)
                    } else {
                        self.signal
                            .activation
                            .differences(raw[j], h[j], d, linear, square)
                    };
                    // Both legal trials see the original frozen forward pass.
                    let g = slope(b.trits[i], up * 32, down * 32) / 9;
                    m.trits[i] += b.apply(i, g, self.shift, self.signal.margin);
                }
            }
        }
        for (k, &e) in err.iter().enumerate() {
            for (j, &hidden) in h.iter().enumerate() {
                if hidden == 0 {
                    continue;
                }
                let i = self.split + k * m.hidden + j;
                for (p, b) in self.layers.iter_mut().enumerate() {
                    let pos = if p > 0 && self.output_only {
                        i - self.split
                    } else {
                        i
                    };
                    let v = b.scale * hidden;
                    if self.master {
                        m.trits[i] += b.master_step(pos, (2 * e * v) as f32 / 576., self.shift);
                        continue;
                    }
                    let g = if self.ste {
                        2 * e * v * 32 / 9
                    } else {
                        (2 * e - i64::from(b.trits[pos]) * v) * v * 32 / 9
                    };
                    m.trits[i] += b.apply(pos, g, self.shift, self.signal.margin);
                }
            }
        }
        m.version += 1;
        self.signal.finish(step);
    }

    pub(super) fn evaluate(&self, eval: &[Example]) -> Value {
        let mut loss = 0i64;
        let mut correct = 0;
        for x in eval {
            let (_, _, out) = self.forward(x);
            let mut best = 0;
            for (k, &raw) in out.iter().enumerate() {
                let logit = raw / self.signal.denom;
                if logit > out[best] / self.signal.denom {
                    best = k;
                }
                let e = logit - if k == x.label { 256 } else { 0 };
                loss += e * e;
            }
            correct += usize::from(best == x.label);
        }
        let mut identity = blake3::Hasher::new();
        identity.update(&self.net.trits.iter().map(|&v| v as u8).collect::<Vec<_>>());
        // Preserve control hashes. Activation and learned scale change the
        // deployed model even when all ternary weight bytes agree.
        if self.signal.activation != Activation::Original
            || self.signal.extra() > 0
            || self.signal.denom != 24
        {
            identity.update(&[match self.signal.activation {
                Activation::Original => 0,
                Activation::Eight => 8,
                Activation::Four => 4,
            }]);
            identity.update(&self.signal.denom.to_le_bytes());
        }
        let hash = identity.finalize();
        json!({"count":eval.len(),"correct":correct,"loss_sum":loss,"model":hash.to_hex().to_string()})
    }

    pub(super) fn stats(&self) -> Value {
        let records:Vec<_>=self.layers.iter().map(|p|json!({
            "scale_numerator":p.scale,"delayed":p.delayed,"cost_bits":p.cost,"changes":p.stats.changes,
            "reversals":p.stats.reversals,"jumps":p.stats.jumps,
            "underflow":p.stats.underflow,"saturated":p.stats.saturated,"nonzero":p.stats.nonzero,
            "state_bytes":p.evidence.len()*2+p.master.len()*4,"trit_bytes":p.trits.len(),
            "nonzero_weights":p.trits.iter().filter(|&&x|x!=0).count()
        })).collect();
        let sum = |key: &str| {
            records
                .iter()
                .map(|v| v[key].as_u64().unwrap())
                .sum::<u64>()
        };
        json!({"planes":records,"changes":sum("changes"),"reversals":sum("reversals"),
            "jumps":sum("jumps"),"underflow":sum("underflow"),"saturated":sum("saturated"),
            "nonzero":sum("nonzero"),"state_bytes":sum("state_bytes")+self.signal.extra() as u64,
            "delayed":sum("delayed"),"precision":self.signal.report(),
            "execution_bytes":sum("trit_bytes")+self.net.trits.len() as u64,
            "instrumentation_bytes":sum("trit_bytes")})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Rng, stream::Stream};

    #[test]
    fn zero_fine_plane_preserves_logits_and_p1_matches_linear9() {
        let mut rng = Rng(345);
        let mut m = Model::new(48, 11, 5, &mut rng);
        let mut p = Planes::new(m.clone(), "salt/one", 4, 500);
        let mut s = Stream::new("linear9", 4, &m).unwrap();
        let mut stats = Stats::new(m.trits.len());
        for _ in 0..200 {
            let x = Example {
                pixels: (0..48).map(|_| rng.below(256) as u8).collect(),
                label: rng.below(5) as usize,
            };
            let a = m.forward(&x);
            let (_, h, y) = p.forward(&x);
            assert_eq!(h, a.hidden);
            assert_eq!(y.iter().map(|x| x / 24).collect::<Vec<_>>(), a.output);
            let mut grown = p.clone();
            grown.add_plane();
            assert_eq!(p.forward(&x), grown.forward(&x));
            p.step(&x, 0);
            s.step(&mut m, &x, &mut stats);
            assert_eq!(p.layers[0].trits, m.trits);
            assert_eq!(p.layers[0].stats, stats);
        }
        assert!(stats.nonzero > 0 && stats.changes > 0);
    }

    #[test]
    fn matched_controls_use_the_same_forward_and_different_banks() {
        let mut rng = Rng(339);
        let m = Model::new(128, 16, 4, &mut rng);
        let mut controls = ["salt/cost", "salt/master", "salt/ste16"]
            .map(|arm| Planes::new(m.clone(), arm, 4, 20));
        let x = Example {
            pixels: vec![255; 128],
            label: 0,
        };
        assert_eq!(controls[0].forward(&x), controls[1].forward(&x));
        assert_eq!(controls[0].forward(&x), controls[2].forward(&x));
        let count = m.trits.len();
        for (i, c) in controls.iter_mut().enumerate() {
            assert_eq!(
                c.stats()["state_bytes"],
                if i == 1 { count * 8 } else { count * 4 }
            );
            for j in 0..10 {
                c.step(&x, j);
            }
            assert!(c.layers[0].stats.nonzero > 0 && c.layers[1].stats.nonzero > 0);
        }
    }

    #[test]
    fn distinct_plane_state_preserves_balanced_digits() {
        for name in ["salt/two", "salt/grow", "salt/output", "salt/cost"] {
            let mut rng = Rng(1972);
            let m = Model::new(64, 15, 3, &mut rng);
            let mut p = Planes::new(m, name, 3, 80);
            for i in 0..80 {
                let x = Example {
                    pixels: (0..64).map(|_| rng.below(256) as u8).collect(),
                    label: rng.below(3) as usize,
                };
                p.step(&x, i);
                for (i, &v) in p.net.trits.iter().enumerate() {
                    let base = 3 * p.layers[0].trits[i];
                    let fine = if p.layers.len() == 1 || (p.output_only && i < p.split) {
                        0
                    } else {
                        p.layers[1].trits[if p.output_only { i - p.split } else { i }]
                    };
                    assert_eq!(base + fine, v);
                    assert!((-4..=4).contains(&v));
                }
            }
            assert_eq!(p.layers.len(), 2);
            assert!(p.layers[1].stats.changes > 0);
        }
    }
}
