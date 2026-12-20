//! Correctness-only speculative verifier: actual CUDA target, recorded
//! proposals. Deliberately serial; no batched speedup or online drafter claim.
//! qwen4_mtp_verify CHECKPOINT TARGET.jsonl DRAFT.json
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("requires cuda");
    std::process::exit(2);
}

#[cfg(any(feature = "cuda", test))]
fn stop(token: u32) -> bool {
    matches!(token, 248044 | 248046)
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, PartialEq)]
struct Round {
    // All of these may be shown; the last one is not consumed.
    delivered: Vec<u32>,
    accepted: usize,
    terminal: bool,
    end: Option<u32>,
}

// Verify the pending token first. Stop on the first miss *before* feeding
// the rejected candidate. Thus KV, PLE and recurrent state never need to
// roll back. A batched implementation must match this state, not just text.
#[cfg(any(feature = "cuda", test))]
fn verify<E>(
    pending: u32,
    draft: &[u32],
    remaining: usize,
    mut step: impl FnMut(u32) -> Result<u32, E>,
    cancelled: impl Fn() -> bool,
) -> Result<Option<Round>, E> {
    assert!(remaining > 0 && !stop(pending));
    let mut delivered = Vec::new();
    let mut accepted = 0;
    let mut input = pending;
    for i in 0..=draft.len() {
        if cancelled() {
            return Ok(None);
        }
        let next = step(input)?;
        if cancelled() {
            return Ok(None);
        }
        let matched = draft.get(i) == Some(&next);
        accepted += usize::from(matched);
        if !stop(next) {
            delivered.push(next);
        }
        let terminal = stop(next) || delivered.len() == remaining;
        if terminal || !matched {
            return Ok(Some(Round {
                delivered,
                accepted,
                terminal,
                end: stop(next).then_some(next),
            }));
        }
        input = next;
    }
    unreachable!()
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde::Deserialize;
    use std::{fs, path::Path};
    use tritium_nn::{Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint, Qwen4TernaryResident};
    #[derive(Deserialize)]
    struct Trace {
        id: String,
        prompt: usize,
        tokens: Vec<u32>,
        stop: bool,
    }
    #[derive(Deserialize)]
    struct Draft {
        id: String,
        chains: Vec<Vec<u32>>,
    }
    #[derive(Deserialize)]
    struct File {
        protocol: String,
        depth: usize,
        trace_sha256: String,
        results: Vec<Draft>,
    }
    use sha2::{Digest, Sha256};
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("expected CHECKPOINT TARGET.jsonl DRAFT.json".into());
    }
    let raw = fs::read_to_string(&args[1])?;
    let d: File = serde_json::from_slice(&fs::read(&args[2])?)?;
    let rows = raw
        .lines()
        .map(serde_json::from_str::<Trace>)
        .collect::<Result<Vec<_>, _>>()?;
    let sha = Sha256::digest(raw.as_bytes())
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .concat();
    if d.protocol != "qwen4-mtp-prefix-bf16-v3"
        || !matches!(d.depth, 1 | 2 | 3 | 4 | 8)
        || d.trace_sha256 != sha
        || rows.is_empty()
        || d.results.len() != rows.len()
    {
        return Err("draft/trace mismatch".into());
    }
    let ck = Qwen4TernaryCheckpoint::open(Path::new(&args[0]), None)?;
    let cuda = tritium_cuda::CudaBackend::new(0)?;
    let options = Qwen4ResidentLoadOptions {
        max_context: 2048,
        capture_layers: false,
        layers: None,
    };
    let mut model = Qwen4TernaryResident::load(&ck, &cuda, None, &options)?;
    for (t, proposal) in rows.iter().zip(&d.results) {
        if t.id != proposal.id
            || t.prompt == 0
            || t.prompt >= t.tokens.len()
            || t.tokens.len() > 2048
            || t.tokens.len() - t.prompt - 1 != proposal.chains.len()
            || proposal.chains.iter().any(|chain| {
                chain.is_empty()
                    || chain.len() > d.depth
                    || chain[..chain.len() - 1].iter().any(|&x| stop(x))
            })
            || t.tokens
                .iter()
                .chain(proposal.chains.iter().flatten())
                .any(|&x| x >= 248320)
            || stop(*t.tokens.last().unwrap()) != t.stop
        {
            return Err("invalid trace".into());
        }
        let (prompt, expected) = t.tokens.split_at(t.prompt);
        for depth in [1, 2, 3, 4, 8].into_iter().filter(|&k| k <= d.depth) {
            model.reset()?;
            let first = model.prefill(prompt)?;
            if first != expected[0] {
                return Err(format!("{}: first target differs", t.id).into());
            }
            let mut delivered = vec![first];
            let mut rounds = 0;
            let mut accepted = 0;
            let mut position = t.prompt;
            let mut ended = stop(first);
            let mut eos = ended.then_some(first);
            let mut by_position = vec![0usize; depth];
            let mut proposed = 0;
            let mut rejects = 0;
            while !ended && delivered.len() < expected.len() {
                let start = delivered.len() - 1;
                let chain = &proposal.chains[start];
                let draft = &chain[..depth.min(chain.len()).min(2048 - position)];
                let pending = delivered[start];
                let remaining = if t.stop {
                    2048 - position
                } else {
                    expected.len() - delivered.len()
                };
                let round = verify(pending, draft, remaining, |x| model.step(x), || false)?
                    .ok_or("cancelled")?;
                rounds += 1;
                accepted += round.accepted;
                proposed += draft.len();
                for accepted in &mut by_position[..round.accepted] {
                    *accepted += 1;
                }
                if round.accepted < draft.len()
                    && round.delivered.len() + usize::from(round.end.is_some()) > round.accepted
                {
                    rejects += 1;
                }
                eos = round.end;
                delivered.extend(round.delivered);
                position = model.position();
                if !expected.starts_with(&delivered) {
                    return Err(format!("{}: target mismatch on round {rounds}", t.id).into());
                }
                ended = round.terminal;
            }
            let count = expected.len() - usize::from(t.stop);
            if count == 0 && stop(first) {
                delivered.clear();
            }
            if delivered != expected[..count]
                || position != t.tokens.len() - 1
                || !ended
                || eos != t.stop.then(|| *expected.last().unwrap())
            {
                return Err(format!("{}: divergent consumed prefix or usage", t.id).into());
            }
            println!(
                "{}",
                serde_json::json!({"id":t.id,"depth":depth,"proposed":proposed,"rejections":rejects,"accepted":accepted,"by_position":by_position,"rounds":rounds,"target_steps":position-t.prompt,"completion":count,"finish":if t.stop{"stop"}else{"length"}})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_rejection_depth_and_bonus_preserve_the_serial_watermark() {
        for k in [1, 2, 4, 8] {
            for hits in 0..=k {
                let mut draft: Vec<_> = (2..=k + 1).collect();
                if hits < k {
                    draft[hits as usize] = 90;
                }
                let mut seen = vec![];
                let r = verify(
                    1,
                    &draft,
                    12,
                    |x| {
                        seen.push(x);
                        Ok::<_, ()>(x + 1)
                    },
                    || false,
                )
                .unwrap()
                .unwrap();
                assert_eq!(seen, (1..=hits + 1).collect::<Vec<_>>());
                assert_eq!(r.delivered, (2..=hits + 2).collect::<Vec<_>>());
                assert_eq!(r.accepted, hits as usize);
                assert!(!r.terminal);
            }
        }
    }
    #[test]
    fn stop_length_cancel_and_error_never_publish_a_draft() {
        for eos in [248044, 248046] {
            for last in [3, eos] {
                let r = verify(
                    1,
                    &[2, last],
                    4,
                    |x| Ok::<_, ()>(if x == 1 { 2 } else { eos }),
                    || false,
                )
                .unwrap()
                .unwrap();
                assert_eq!(r.delivered, [2]);
                assert!(r.terminal);
            }
        }
        let r = verify(1, &[2, 3], 1, |x| Ok::<_, ()>(x + 1), || false)
            .unwrap()
            .unwrap();
        assert_eq!(r.delivered, [2]);
        assert!(r.terminal);
        let interrupted = std::cell::Cell::new(false);
        assert_eq!(
            verify(
                1,
                &[2, 3],
                8,
                |x| {
                    interrupted.set(x == 2);
                    Ok::<_, ()>(x + 1)
                },
                || interrupted.get()
            ),
            Ok(None)
        );
        assert_eq!(
            verify(1, &[2], 2, |_| Err("failed"), || false),
            Err("failed")
        );
    }
}
