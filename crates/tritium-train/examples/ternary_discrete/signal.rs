//! Quantize the activation or the signed output error independently.
//! Keep objective arithmetic wide. The learned divisor uses training data only.
use serde_json::{Value, json};
use std::mem::size_of;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Activation {
    #[default]
    Original,
    Eight,
    Four,
}

impl Activation {
    pub(super) fn at(self, raw: i64) -> i64 {
        let h = (raw / 768).max(0);
        match self {
            Self::Original => h,
            Self::Eight => h.min(255),
            Self::Four => ((h + 2) / 4).min(15) * 4,
        }
    }

    pub(super) fn differences(
        self,
        raw: i64,
        current: i64,
        delta: i64,
        linear: i64,
        square: i64,
    ) -> (i64, i64) {
        let up = self.at(raw + delta) - current;
        let down = current - self.at(raw - delta);
        (up * (linear + up * square), down * (linear - down * square))
    }
}

#[derive(Clone, Debug, Default)]
struct OutputScale {
    square: i64,
    cross: i64,
}

impl OutputScale {
    fn update(&mut self, prediction: &[i64], label: usize) {
        self.square += prediction.iter().map(|&v| v * v).sum::<i64>();
        self.cross += prediction[label] * 256;
    }
    fn choose(&mut self, current: i64, floor: i64) -> i64 {
        // Drop the target-only term and compare (sum(y²)-2*d*sum(y*t))/d².
        let numerator =
            |d: i64| i128::from(self.square) - 2 * i128::from(self.cross) * i128::from(d);
        let mut best = current;
        for d in [(current - 1).max(floor), (current + 1).min(48)] {
            if numerator(d) * i128::from(best * best) < numerator(best) * i128::from(d * d) {
                best = d;
            }
        }
        *self = Self::default();
        best
    }
}

#[derive(Clone, Debug)]
pub(super) struct Signal {
    pub(super) activation: Activation,
    pub(super) denom: i64,
    pub(super) margin: i64,
    floor: i64,
    error_limit: i64,
    scale: Option<Box<OutputScale>>,
    changed_hidden: u64,
    changed_error: u64,
    zeroed_error: u64,
    scale_steps: u64,
    max_shift: u32,
}

fn quantized(v: i64, shift: u32) -> i64 {
    if shift == 0 {
        return v;
    }
    v.signum() * (((v.abs() + (1 << (shift - 1))) >> shift) << shift)
}

fn error_shift(err: &[i64], limit: i64) -> u32 {
    let peak = err.iter().map(|v| v.abs()).max().unwrap_or(0);
    let mut shift = 0;
    while quantized(peak, shift) >> shift > limit {
        shift += 1;
    }
    shift
}

pub(super) fn threshold(amount: i64, old: i8, margin: i64) -> i8 {
    let proposed = super::state::trit(amount, 512);
    if proposed > old && amount < 512 * i64::from(old) + 256 + margin
        || proposed < old && amount > 512 * i64::from(old) - 256 - margin
    {
        old
    } else {
        proposed
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Scale {
    Fixed(i64),
    Adaptive(i64),
}

impl Scale {
    pub(super) fn parse(tag: &str) -> Result<Self, String> {
        match tag {
            "6" | "9" | "12" | "18" | "24" => Ok(Self::Fixed(tag.parse().unwrap())),
            "adaptive" => Ok(Self::Adaptive(12)),
            "wide" => Ok(Self::Adaptive(6)),
            _ => Err("unknown scale setting".into()),
        }
    }
}

impl Signal {
    pub(super) fn set_scale(&mut self, scale: Scale) {
        match scale {
            Scale::Fixed(d) => {
                self.denom = d;
                self.scale = None;
            }
            Scale::Adaptive(floor) => {
                self.denom = 24;
                self.floor = floor;
                self.scale = Some(Box::default());
            }
        }
    }

    pub(super) fn new(arm: &str) -> Self {
        let activation = match arm {
            "salt/a8" | "salt/a8e8" | "salt/scale8" | "salt/hyst8" => Activation::Eight,
            "salt/a4" | "salt/a4e4" => Activation::Four,
            _ => Activation::Original,
        };
        let error_limit = match arm {
            "salt/e8" | "salt/a8e8" | "salt/scale8" | "salt/hyst8" => 127,
            "salt/e4" | "salt/a4e4" => 7,
            _ => 0,
        };
        Self {
            activation,
            error_limit,
            denom: 24,
            floor: 12,
            margin: if matches!(arm, "salt/hyst" | "salt/hyst8") {
                64
            } else {
                0
            },
            scale: matches!(arm, "salt/scale" | "salt/scale8").then(Box::default),
            changed_hidden: 0,
            changed_error: 0,
            zeroed_error: 0,
            scale_steps: 0,
            max_shift: 0,
        }
    }

    pub(super) fn observe(&mut self, raw: &[i64], hidden: &[i64], out: &[i64], label: usize) {
        if self.activation != Activation::Original {
            self.changed_hidden += raw
                .iter()
                .zip(hidden)
                .filter(|(v, h)| Activation::Original.at(**v) != **h)
                .count() as u64;
        }
        if let Some(adapt) = &mut self.scale {
            adapt.update(out, label);
        }
    }

    pub(super) fn errors(&mut self, err: &mut [i64]) {
        if self.error_limit == 0 {
            return;
        }
        let shift = error_shift(err, self.error_limit);
        self.max_shift = self.max_shift.max(shift);
        for v in err {
            let q = quantized(*v, shift);
            self.changed_error += u64::from(*v != q);
            self.zeroed_error += u64::from(*v != 0 && q == 0);
            *v = q;
        }
    }

    pub(super) fn finish(&mut self, step: u64) {
        if (step + 1).is_multiple_of(256)
            && let Some(scale) = &mut self.scale
        {
            let next = scale.choose(self.denom, self.floor);
            self.scale_steps += u64::from(next != self.denom);
            self.denom = next;
        }
    }

    pub(super) fn extra(&self) -> usize {
        if self.scale.is_some() {
            size_of::<OutputScale>() + size_of::<i64>()
        } else {
            0
        }
    }
    pub(super) fn report(&self) -> Value {
        json!({"changed_hidden":self.changed_hidden,"changed_error":self.changed_error,
            "zeroed_error":self.zeroed_error,"max_shift":self.max_shift,
            "scale_steps":self.scale_steps,"divisor":self.denom,"scale_bytes":self.extra(),
            "hysteresis":self.margin,"error_limit":self.error_limit})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_losses_match_brute_force_across_quantization_boundaries() {
        for activation in [Activation::Original, Activation::Eight, Activation::Four] {
            for raw in [
                -1, 0, 767, 768, 1535, 1536, 65536, 195839, 195840, 196608, 800000,
            ] {
                let current = activation.at(raw);
                let loss = |v| {
                    let diff = activation.at(v) - current;
                    (9_i64 - 3 * diff).pow(2) + (-4_i64 + 2 * diff).pow(2)
                };
                for delta in [0, 1, 49, 127, 255, 765] {
                    let (plus, minus) = activation.differences(raw, current, delta, -70, 13);
                    assert_eq!(
                        (plus, minus),
                        (loss(raw + delta) - loss(raw), loss(raw) - loss(raw - delta))
                    );
                }
            }
        }
    }

    #[test]
    fn shared_error_shift_is_minimal_and_ties_are_symmetric() {
        assert_eq!(quantized(-6, 2), -8);
        assert_eq!(quantized(6, 2), 8);
        for peak in [0, 1, 7, 8, 127, 128, 255, 256, 4095, 998765] {
            for limit in [7, 127] {
                let shift = error_shift(&[1, -peak, peak], limit);
                assert!(quantized(peak, shift) >> shift <= limit);
                if shift > 0 {
                    assert!(quantized(peak, shift - 1) >> (shift - 1) > limit);
                }
                assert_eq!(quantized(peak, shift), -quantized(-peak, shift));
            }
        }
    }

    #[test]
    fn denominator_updates_only_after_complete_training_window() {
        let mut q = Signal::new("salt/scale");
        for step in 0..256 {
            assert_eq!(q.denom, 24);
            q.observe(&[0], &[0], &[256 * 36, 0], 0);
            q.finish(step);
        }
        assert_eq!(q.denom, 25);
        assert_eq!(q.extra(), 24);
        assert_eq!(q.scale.as_ref().unwrap().square, 0);
        assert_eq!(q.scale.as_mut().unwrap().choose(25, 12), 25);
        for _ in 0..256 {
            q.observe(&[0], &[0], &[256 * 20, 0], 0);
        }
        q.finish(511);
        assert_eq!(q.denom, 24);
    }

    #[test]
    fn matched_scale_options_are_bounded() {
        assert!(Scale::parse("0").is_err());
        assert!(Scale::parse("unbounded").is_err());
        for (tag, expected) in [("adaptive", 12), ("wide", 6), ("18", 18)] {
            let mut q = Signal::new("salt/cost");
            q.set_scale(Scale::parse(tag).unwrap());
            for step in 0..10240 {
                q.observe(&[0], &[0], &[256, 0], 0);
                q.finish(step);
            }
            assert_eq!(q.denom, expected);
        }
    }

    #[test]
    fn margin_delays_departure_only() {
        for old in [-1, 0, 1] {
            for v in -1024..=1024 {
                assert_eq!(threshold(v, old, 0), super::super::state::trit(v, 512));
            }
        }
        assert_eq!(threshold(319, 0, 64), 0);
        assert_eq!(threshold(320, 0, 64), 1);
        assert_eq!(threshold(193, 1, 64), 1);
        assert_eq!(threshold(192, 1, 64), 0);
        assert_eq!(threshold(-193, -1, 64), -1);
        assert_eq!(threshold(-192, -1, 64), 0);
    }
}
