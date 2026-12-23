//! Experimental state encodings. One frozen credit vector, then a simultaneous update.
use super::{Credit, Model, Rng};

#[derive(Debug, Default, PartialEq, Eq, Clone)]
pub(super) struct Stats {
    pub(super) last: Vec<i8>,
    pub(super) changes: u64,
    pub(super) reversals: u64,
    pub(super) jumps: u64,
    pub(super) lost_tail: u64,
    pub(super) nonzero: u64,
    pub(super) underflow: u64,
    pub(super) saturated: u64,
}

impl Stats {
    pub(super) fn new(n: usize) -> Self {
        Self {
            last: vec![0; n],
            ..Self::default()
        }
    }

    pub(super) fn change(&mut self, i: usize, old: &mut i8, next: i8) {
        if next != *old {
            let dir = (next - *old).signum();
            self.changes += 1;
            self.jumps += u64::from((next - *old).abs() == 2);
            self.reversals += u64::from(self.last[i] == -dir);
            self.last[i] = dir;
            *old = next;
        }
    }
}

#[derive(Debug)]
pub(super) enum Optimizer {
    Stream(super::stream::Stream),
    Carry {
        bank: Vec<i32>,
        shift: u32,
        half: bool,
    },
    // Payload is a signed 14-bit residual plus a two-bit deployed trit.
    Packed {
        bank: Vec<u16>,
        shift: u32,
    },
    Binary {
        ema: Vec<f32>,
        tau: f32,
    },
    Master {
        latent: Vec<f32>,
        lr: f32,
    },
}

fn pack(t: i8, residual: i64) -> u16 {
    debug_assert!((-1..=1).contains(&t) && (-8192..8192).contains(&residual));
    ((residual as u16) << 2) | (t + 1) as u16
}

fn unpack(code: u16) -> (i8, i64) {
    let t = (code & 3) as i8 - 1;
    assert_ne!(t, 2);
    (t, i64::from((code as i16) >> 2))
}

pub(super) fn trit(v: i64, s: i64) -> i8 {
    i8::from(v >= s / 2) - i8::from(v <= -s / 2)
}

fn bop(w: i8, ema: &mut f32, g: f32, tau: f32) -> i8 {
    *ema += (g - *ema) * (1.0 / 128.0);
    if *ema * f32::from(w) > tau { -w } else { w }
}

impl Optimizer {
    pub(super) fn new(
        arm: &str,
        param: u32,
        m: &mut Model,
        seed: u64,
    ) -> Result<(Credit, Self), String> {
        if param > 16 {
            return Err("parameter out of range".into());
        }
        let n = m.trits.len();
        let (name, kind) = arm.split_once('/').ok_or("expected SIGNAL/RULE")?;
        let signal = match name {
            "ste" => Credit::Ste,
            "chord" => Credit::Chord,
            "edge" => Credit::Edge,
            "raw-chord" => Credit::RawChord,
            "raw-edge" => Credit::RawEdge,
            _ => return Err(format!("unknown signal {name}")),
        };
        if signal == Credit::RawEdge
            && let Some(s) = super::stream::Stream::new(kind, param, m)
        {
            return Ok((signal, Self::Stream(s)));
        }
        let opt = match kind {
            "carry" | "half" => Self::Carry {
                bank: m.trits.iter().map(|&w| i32::from(w) << 16).collect(),
                shift: param,
                half: kind == "half",
            },
            "packed" => Self::Packed {
                bank: m.trits.iter().map(|&w| pack(w, 0)).collect(),
                shift: param + 5,
            },
            "bop" if signal == Credit::Ste => {
                let mut rng = Rng(seed);
                for t in &mut m.trits {
                    *t = if rng.below(2) == 0 { -1 } else { 1 };
                }
                Self::Binary {
                    ema: vec![0.; n],
                    tau: 2f32.powi(param as i32 - 6),
                }
            }
            "fp32" if signal == Credit::Ste => Self::Master {
                latent: m.trits.iter().map(|&t| f32::from(t)).collect(),
                lr: 2f32.powi(-5 - param as i32),
            },
            _ => return Err(format!("unknown or incompatible rule {kind}")),
        };
        Ok((signal, opt))
    }
    pub(super) fn bytes(&self) -> usize {
        match self {
            Self::Stream(s) => s.bytes(),
            Self::Carry { bank, .. } => bank.len() * 4,
            Self::Packed { bank, .. } => bank.len() * 2,
            Self::Binary { ema, .. } => ema.len() * 4,
            Self::Master { latent, .. } => latent.len() * 4,
        }
    }
    pub(super) fn update(&mut self, m: &mut Model, g: &[i64], stats: &mut Stats) {
        assert_eq!(g.len(), m.trits.len());
        for (i, (w, &grad)) in m.trits.iter_mut().zip(g).enumerate() {
            if grad == 0 && !matches!(self, Self::Binary { .. }) {
                continue;
            }
            stats.nonzero += u64::from(grad != 0);
            let next = match self {
                Self::Stream(_) => unreachable!(),
                Self::Carry { bank, shift, half } => {
                    let step = grad >> *shift;
                    stats.underflow += u64::from(step == 0);
                    let raw = i64::from(bank[i]) - step;
                    let b = i64::from(i32::MAX);
                    let mut v = raw.clamp(-b, b);
                    stats.saturated += u64::from(v != raw);
                    let t = trit(v, 65536);
                    if *half && t != *w {
                        let center = i64::from(t) * 65536;
                        v = center + (v - center) / 2;
                    }
                    bank[i] = v as i32;
                    t
                }
                Self::Packed { bank, shift } => {
                    let (prev, r) = unpack(bank[i]);
                    debug_assert_eq!(prev, *w);
                    let step = (grad + (1i64 << (*shift - 1))) >> *shift;
                    stats.underflow += u64::from(step == 0);
                    let v = i64::from(prev) * 2048 + r - step;
                    let t = trit(v, 2048);
                    let mut r = v - i64::from(t) * 2048;
                    if t != prev {
                        r /= 2;
                    }
                    let clipped = r.clamp(-8191, 8191);
                    stats.saturated += u64::from(r != clipped);
                    bank[i] = pack(t, clipped);
                    t
                }
                Self::Binary { ema, tau } => bop(*w, &mut ema[i], grad as f32 / 2048., *tau),
                Self::Master { latent, lr } => {
                    latent[i] -= *lr * (grad as f32 / 2048.);
                    latent[i].round().clamp(-1., 1.) as i8
                }
            };
            stats.change(i, w, next);
        }
        m.version += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_roundtrip() {
        for t in -1..=1 {
            for r in -8192..8192 {
                assert_eq!(unpack(pack(t, r)), (t, r));
            }
        }
    }

    #[test]
    fn bop_strict_threshold_keeps_moment_after_flip() {
        let mut ema = 0.;
        assert_eq!(bop(1, &mut ema, 128., 1.), 1);
        assert_eq!(bop(1, &mut ema, 129., 1.), -1);
        assert!(ema > 1.);
        assert_eq!(bop(-1, &mut ema, 0., 1.), -1);
    }

    #[test]
    fn packed_can_reconstruct_deployed_weights_and_resume() {
        let mut m = Model::new(2, 3, 2, &mut Rng(7));
        let (_, mut o) = Optimizer::new("raw-edge/packed", 4, &mut m, 7).unwrap();
        let mut stats = Stats::new(m.trits.len());
        for g in [1_000_001, -1_000_002, 33_000_003, -33_000_004] {
            let credit = vec![g; m.trits.len()];
            o.update(&mut m, &credit, &mut stats);
            let Optimizer::Packed { bank, .. } = &o else {
                unreachable!()
            };
            assert_eq!(
                m.trits,
                bank.iter().map(|&v| unpack(v).0).collect::<Vec<_>>()
            );
            assert_eq!(o.bytes(), 2 * m.trits.len());
        }
        assert!(stats.saturated > 0 && stats.reversals > 0);
    }
}
