use std::sync::Arc;
use std::sync::mpsc::{self, SyncSender};
use std::time::Duration;
use tritium_nn::{
    Qwen4PleEmbeddingTable, Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint, Qwen4TernaryResident,
};
use tritium_serve::{FinishReason, GenError, GenRequest, Generator, Sampling, Step};

// One resident state: KV, DeltaNet/conv, PLE history and position move
// together. Never splice, truncate or transfer any subset to another model.
struct Prefix {
    owner: Arc<()>,
    consumed: Vec<u32>,
}

impl Prefix {
    fn reusable(&self, session: &Arc<()>, position: usize, prompt: &[u32]) -> bool {
        Arc::ptr_eq(&self.owner, session)
            && position == self.consumed.len()
            && position < prompt.len()
            && prompt.starts_with(&self.consumed)
    }
}

struct Decoder {
    prefix: Option<Prefix>,
    model: Qwen4TernaryResident,
    pub context: usize,
    pub vocab: usize,
    pub end: Vec<u32>,
    pub eos: u32,
}

impl Decoder {
    fn run(
        &mut self,
        req: &GenRequest,
        session: Option<Arc<()>>,
        emit: &mut dyn FnMut(Step) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), GenError> {
        let previous = self.prefix.take();
        if !matches!(req.sampling, Sampling::Greedy) || req.logprobs.is_some() {
            return Err(GenError::Backend(
                "Qwen4 requires greedy decoding without logprobs".into(),
            ));
        }
        if req.prompt_tokens.is_empty()
            || req.prompt_tokens.len().saturating_add(req.max_new) > self.context
        {
            return Err(GenError::ContextOverflow);
        }
        if req
            .prompt_tokens
            .iter()
            .any(|&id| id as usize >= self.vocab)
        {
            return Err(GenError::Backend("prompt outside Qwen4 vocabulary".into()));
        }
        if req.max_new == 0 || cancelled() {
            return Ok(());
        }
        let err = |e: tritium_nn::NnError| GenError::Backend(e.to_string());
        let position = self.model.position();
        let reuse = previous
            .as_ref()
            .zip(session.as_ref())
            .is_some_and(|(prefix, owner)| prefix.reusable(owner, position, &req.prompt_tokens));
        let start = if reuse {
            position
        } else {
            self.model.reset().map_err(err)?;
            0
        };
        let mut token = self
            .model
            .prefill(&req.prompt_tokens[start..])
            .map_err(err)?;
        let mut next = session.map(|owner| Prefix {
            owner,
            consumed: req.prompt_tokens.clone(),
        });
        for i in 1..=req.max_new {
            if cancelled() {
                break;
            }
            let stop = req.stop_eos && self.end.contains(&token);
            let finish_reason = if stop {
                Some(FinishReason::Stop)
            } else if i == req.max_new {
                Some(FinishReason::Length)
            } else {
                None
            };
            // The existing serving worker consumes one canonical end sentinel.
            if !emit(Step {
                token: if stop { self.eos } else { token },
                finished: finish_reason.is_some(),
                finish_reason,
                logprobs: None,
            }) || cancelled()
            {
                break;
            }
            if finish_reason.is_some() {
                // The terminal sample (including a length cap) wasn't fed.
                self.prefix = next;
                break;
            }
            let input = token;
            token = self.model.step(input).map_err(err)?;
            if let Some(prefix) = &mut next {
                prefix.consumed.push(input);
            }
        }
        Ok(())
    }
}

// CUDA graph handles are thread-affine. Construct, run and destroy them on
// one owning thread. Only token requests and bounded replies cross threads.
struct Job {
    req: GenRequest,
    session: Option<Arc<()>>,
    reply: SyncSender<Result<Step, GenError>>,
}
pub(super) struct Qwen {
    jobs: Option<SyncSender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    context: usize,
    vocab: usize,
}
impl Qwen {
    pub(super) fn load(
        ckpt: Box<Qwen4TernaryCheckpoint>,
        table: Box<dyn Qwen4PleEmbeddingTable>,
        ordinal: usize,
        context: usize,
        end: Vec<u32>,
        eos: u32,
    ) -> crate::Result<Self> {
        let vocab = ckpt.text().vocab_size as usize;
        let (jobs, rx) = mpsc::sync_channel::<Job>(1);
        let (ready, wait) = mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("qwen4-resident".into())
            .spawn(move || {
                let setup = (|| -> crate::Result<_> {
                    let cuda = tritium_cuda::CudaBackend::new(ordinal)
                        .map_err(|e| crate::Error::invalid(e.to_string()))?;
                    // The two supported 40-layer profiles allocate up to 16.51 GiB
                    // at 2048 tokens (scripts/qwen4-resident-budget.py). Allow for
                    // transient uploads and other users of the display device.
                    let free = cuda.start_memory_telemetry()
                        .and_then(|(_, telemetry)| telemetry.sample_synchronized())
                        .map_err(|e| crate::Error::invalid(e.to_string()))?.device_free_bytes;
                    if free < 18 << 30 {
                        return Err(crate::Error::invalid(format!(
                            "Qwen4 needs at least 18 GiB free VRAM for this profile; {} MiB available on cuda:{ordinal}", free >> 20
                        )));
                    }
                    let options = Qwen4ResidentLoadOptions {
                        max_context: context,
                        capture_layers: false,
                        layers: None,
                    };
                    let model = Qwen4TernaryResident::load(&ckpt, &cuda, Some(table), &options)?;
                    Ok((
                        cuda,
                        Decoder {
                            model,
                            prefix: None,
                            context,
                            vocab,
                            end,
                            eos,
                        },
                    ))
                })();
                let (_cuda, mut decoder) = match setup {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                for Job {req, reply, session} in rx {
                    if let Err(e) =
                        decoder.run(&req, session, &mut |step| reply.send(Ok(step)).is_ok(), &|| false)
                    {
                        let _ = reply.send(Err(e));
                    }
                }
            })?;
        wait.recv()
            .map_err(|_| crate::Error::invalid("Qwen4 worker exited during load"))??;
        Ok(Self {
            jobs: Some(jobs),
            thread: Some(thread),
            context,
            vocab,
        })
    }
}
impl Drop for Qwen {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
impl Generator for Qwen {
    fn n_ctx(&self) -> usize {
        self.context
    }
    fn vocab(&self) -> usize {
        self.vocab
    }
    fn generate(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        self.generate_cancellable(req, emit, &|| false)
    }
    fn generate_cancellable(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(Step) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), GenError> {
        self.run(req, emit, cancelled, None)
    }
}

impl Qwen {
    pub(super) fn run(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(Step) -> bool,
        cancelled: &dyn Fn() -> bool,
        session: Option<Arc<()>>,
    ) -> Result<(), GenError> {
        if cancelled() || req.max_new == 0 {
            return Ok(());
        }
        let offline = || GenError::Backend("Qwen4 worker exited".into());
        let (tx, rx) = mpsc::sync_channel(1);
        self.jobs
            .as_ref()
            .ok_or_else(offline)?
            .send(Job {
                req: req.clone(),
                reply: tx,
                session,
            })
            .map_err(|_| offline())?;
        while !cancelled() {
            match rx.recv_timeout(Duration::from_millis(25)) {
                Ok(result) => {
                    let step = result?;
                    let done = step.finished;
                    if cancelled() || !emit(step) || done {
                        return Ok(());
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => return Err(offline()),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_owner_can_extend_the_exact_consumed_prefix() {
        let owner = Arc::new(());
        let prefix = Prefix {
            owner: owner.clone(),
            consumed: vec![7, 3, 1],
        };
        let prompt = [7, 3, 1, 4];
        assert!(prefix.reusable(&owner, 3, &prompt));
        assert!(!prefix.reusable(&Arc::new(()), 3, &prompt));
        assert!(!prefix.reusable(&owner, 2, &prompt));
        assert!(!prefix.reusable(&owner, 3, &prompt[..3]));
        assert!(!prefix.reusable(&owner, 3, &prompt[..2]));
        assert!(!prefix.reusable(&owner, 3, &[7, 3, 2, 4]));
    }
}
