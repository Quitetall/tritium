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
    acceptance: f64,
    streak: usize,
    off: bool,
}

impl Qwen4MtpPolicy {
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
            acceptance: 0.90,
            streak: 0,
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
            0..=2 => 1,
            3..=5 => 2,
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
        best
    }

    /// Count a draft stop as lost capacity. Only verified tokens count.
    pub fn observe(&mut self, depth: usize, accepted: usize, seconds: f64) {
        if !(1..=3).contains(&depth) || accepted > depth || !seconds.is_finite() || seconds <= 0.0 {
            self.off = true;
            return;
        }
        self.cost[depth] = 0.8 * self.cost[depth] + 0.2 * seconds;
        self.streak = if accepted == depth {
            self.streak.saturating_add(1)
        } else {
            0
        };
        self.acceptance = 0.8 * self.acceptance + 0.2 * accepted as f64 / depth as f64;
        self.off |= self.depth(4) == 0;
    }
}
