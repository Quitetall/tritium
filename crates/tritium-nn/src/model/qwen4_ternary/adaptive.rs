//! Request-local greedy MTP. No prompt identifiers, cross-request learning
//! or oracle tokens. Once we switch to ordinary decode, draft KV is stale.
use super::{NnError, Qwen4TernaryResident};
use std::time::Instant;

#[derive(Debug)]
pub struct Batch {
    pub tokens: Vec<u32>,
    pub depth: usize,
    pub proposed: usize,
    pub draft_seconds: f64,
    pub seconds: f64,
}
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4MtpPolicy {
    cost: [f64; 4],
    recent: [[f64; 2]; 4],
    acceptance: f64,
    // Depth is earned by verified draft tokens. Keep one bounded, short
    // recovery attempt before abandoning an otherwise viable draft.
    streak: usize,
    recovery: bool,
    off: bool,
}

impl Qwen4MtpPolicy {
    /// The draft never proposes either canonical stop. Other stop sets
    /// could end in the middle of a batch and invalidate the prefix.
    pub fn eligible(&self, reuse: bool, cap: usize, stop_eos: bool, stops: &[u32]) -> bool {
        !reuse
            && stop_eos
            && matches!(stops, [248044, 248046] | [248046, 248044])
            && self.depth(cap.saturating_sub(1)) > 0
    }

    /// Require a positive lower bound of the paired two-sided 95% interval
    /// and a 2.5% mean improvement in five independent ABBA blocks.
    pub fn admit(cost: [f64; 4], pairs: [[f64; 2]; 5]) -> Option<Self> {
        if pairs.iter().flatten().any(|&x| !x.is_finite() || x <= 0.) {
            return None;
        }
        let serial = pairs.iter().map(|p| p[0]).sum::<f64>() / 5.;
        let delta = pairs.map(|[a, b]| b - a);
        let gain = delta.iter().sum::<f64>() / 5.;
        let se = (delta.iter().map(|d| (d - gain).powi(2)).sum::<f64>() / 20.).sqrt();
        let policy = Self::calibrated(cost);
        (gain > 2.776445 * se && gain > 0.025 * serial && policy.depth(4) > 0).then_some(policy)
    }

    /// Advance from the last batch of target decisions. The last token is
    /// the only unconsumed input. An ordinary step permanently retires KV.
    pub fn advance(
        &mut self,
        model: &mut Qwen4TernaryResident,
        pending: &[u32],
        remaining: usize,
    ) -> Result<Batch, NnError> {
        let current = *pending
            .last()
            .ok_or_else(|| NnError::Backend("empty MTP input".into()))?;
        if remaining == 0 {
            return Err(NnError::Backend("no MTP output capacity".into()));
        }
        let depth = self.depth(remaining);
        let start = Instant::now();
        if depth == 0 {
            self.off = true;
            return Ok(Batch {
                tokens: vec![model.step(current)?],
                depth,
                proposed: 0,
                draft_seconds: 0.,
                seconds: start.elapsed().as_secs_f64(),
            });
        }
        let guesses = model
            .executor_mut()
            .mtp_propose(pending, depth)
            .map_err(|e| NnError::Backend(e.to_string()))?;
        let draft_seconds = start.elapsed().as_secs_f64();
        let proposed = guesses.len();
        let mut input = [current; 4];
        input[1..1 + proposed].copy_from_slice(&guesses);
        let tokens = model.verify_mtp(&input[..1 + proposed])?;
        let seconds = start.elapsed().as_secs_f64();
        self.observe(depth, tokens.len() - 1, seconds);
        Ok(Batch {
            tokens,
            depth,
            proposed,
            draft_seconds,
            seconds,
        })
    }

    /// Seconds per serial step, then seconds per round at depths 1, 2, 3.
    pub fn calibrated(cost: [f64; 4]) -> Self {
        Self {
            cost,
            recent: cost.map(|v| [v; 2]),
            acceptance: 0.90,
            streak: 0,
            recovery: false,
            off: cost.iter().any(|&x| !x.is_finite() || x <= 0.0),
        }
    }

    /// Compare expected committed tokens per second against a serial step.
    /// Leave one slot for the verifier's bonus or correction.
    pub fn depth(&self, remaining: usize) -> usize {
        if self.off || remaining < 2 {
            return 0;
        }
        let limit = match self.streak {
            0..=1 => 1,
            2..=4 => 2,
            _ => 3,
        };
        let mut best = 0;
        let mut seconds = self.cost[0] / 1.025;
        let mut decisions = 1.0;
        let mut survival = 1.0;
        for k in 1..=limit.min(remaining - 1) {
            survival *= self.acceptance;
            decisions += survival;
            let per_token = self.cost[k] / decisions;
            if per_token < seconds {
                seconds = per_token;
                best = k;
            }
        }
        if best == 0 && self.recovery && remaining >= 8 {
            1
        } else {
            best
        }
    }

    /// Count a draft stop as lost capacity. Only verified tokens count.
    pub fn observe(&mut self, depth: usize, accepted: usize, seconds: f64) {
        if !(1..=3).contains(&depth) || accepted > depth || !seconds.is_finite() || seconds <= 0.0 {
            self.off = true;
            return;
        }
        // A single page fault / deschedule cannot be distinguished from
        // a slow kernel. Retiring the draft is irreversible for this request.
        // Median-filter each depth separately; actual misses count immediately.
        let [a, b] = self.recent[depth];
        self.recent[depth] = [b, seconds];
        let typical = seconds.clamp(a.min(b), a.max(b));
        self.cost[depth] = 0.8 * self.cost[depth] + 0.2 * typical;
        let retry = self.recovery;
        self.recovery = false;
        // Only the first mismatch was observed. Later guesses were
        // conditional on a rejected prefix and say nothing about the draft
        // after the target's correction. Charge the full measured cost.
        for _ in 0..accepted {
            self.acceptance += (1.0 - self.acceptance) * 0.10;
        }
        self.streak = if accepted == depth {
            self.streak.saturating_add(accepted)
        } else {
            self.acceptance *= 0.90;
            accepted
        };
        if self.depth(4) == 0 {
            // The first miss can temporarily drop expected throughput just
            // below break-even. Try once at depth one, only if its calibrated
            // price is viable at the prior acceptance and within 10% now.
            self.recovery = !self.off
                && !retry
                && accepted < depth
                && self.cost[1] < 1.90 * self.cost[0] / 1.025
                && self.cost[1] / (1.0 + self.acceptance) < self.cost[0] * 1.10;
            self.off |= !self.recovery;
        }
    }
}
