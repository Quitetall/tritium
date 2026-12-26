use crate::{Artifact, Error, ModelInfo, Result, artifact::Data};
use serde::Serialize;
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};
use tritium_nn::{ChatRenderOptions, Tokenizer};
pub use tritium_serve::dto::ChatMessage;
use tritium_serve::{ChatTemplate, GenRequest, Generator, RunnerGenerator, Sampling};

pub type TextTokenizer = Arc<dyn Tokenizer + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Device {
    #[default]
    Auto,
    Cpu,
    Cuda(usize),
}
impl std::str::FromStr for Device {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            _ => s
                .strip_prefix("cuda:")
                .and_then(|v| v.parse().ok())
                .map(Self::Cuda)
                .ok_or_else(|| Error::invalid("expected auto, cpu, cuda or cuda:N")),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Execution {
    #[default]
    Auto,
    Direct,
    Connect,
}
#[derive(Debug, Default, Clone, Copy)]
pub struct Runtime {
    device: Device,
    context: Option<usize>,
    execution: Execution,
}
impl Runtime {
    pub fn execution(mut self, policy: Execution) -> Self {
        self.execution = policy;
        self
    }
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    pub fn context_length(mut self, n: usize) -> Self {
        self.context = Some(n);
        self
    }
    pub fn load(self, input: impl AsRef<Path>) -> Result<Model> {
        self.open(Artifact::open(input)?)
    }
    pub fn open(self, artifact: Artifact) -> Result<Model> {
        let context = self.context.unwrap_or(artifact.info.context_limit);
        if context == 0 || context > artifact.info.context_limit {
            return Err(Error::invalid(format!(
                "context must be in 1..={}",
                artifact.info.context_limit
            )));
        }
        if self.execution != Execution::Direct {
            #[cfg(target_os = "linux")]
            if let Some((remote, device)) =
                crate::managed::connect(&artifact.info, self.device, context)?
            {
                let (tokenizer, template): (TextTokenizer, ChatTemplate) = match artifact.data {
                    Data::BitNet(_, tok) => (Arc::new(tok), ChatTemplate::RoleEot),
                    Data::Qwen(_, tok, _) => (Arc::new(tok), ChatTemplate::Concat),
                };
                return Ok(Model {
                    info: artifact.info,
                    context,
                    device,
                    tokenizer,
                    template,
                    generator: Mutex::new(Engine::Standard(remote)),
                });
            }
            if self.execution == Execution::Connect {
                return Err(Error::invalid("no matching managed instance"));
            }
        }
        let info = artifact.info;
        let mut device = self.device;
        #[cfg(feature = "cuda")]
        let cuda = if device == Device::Cpu || info.cuda_required {
            None
        } else {
            let ordinal = if let Device::Cuda(id) = device { id } else { 0 };
            match tritium_cuda::CudaBackend::new(ordinal) {
                Ok(backend) => {
                    device = Device::Cuda(ordinal);
                    Some(backend)
                }
                Err(_) if device == Device::Auto && !info.cuda_required => None,
                Err(e) => return Err(Error::invalid(format!("CUDA initialization failed: {e}"))),
            }
        };
        #[cfg(not(feature = "cuda"))]
        if matches!(device, Device::Cuda(_)) || info.cuda_required {
            return Err(Error::invalid(
                "CUDA backend unavailable. Install the CUDA build for Qwen4 or select BitNet on CPU",
            ));
        }
        if device == Device::Auto {
            device = if info.cuda_required {
                Device::Cuda(0)
            } else {
                Device::Cpu
            }
        }
        let (generator, tokenizer, template): (Engine, TextTokenizer, ChatTemplate) =
            match artifact.data {
                Data::BitNet(header, tokenizer) => {
                    let bytes = crate::artifact::read(&info.location.path, info.checkpoint_bytes)?;
                    if bytes.len() as u64 != info.checkpoint_bytes
                        || tritium_format::read_gguf(&bytes)
                            .map_err(|e| Error::invalid(e.to_string()))?
                            != *header
                    {
                        return Err(Error::invalid("GGUF changed during load"));
                    }
                    let cpu = || {
                        Box::new(tritium_cpu::CpuBackend::new())
                            as Box<dyn tritium_spec::TernaryBackend>
                    };
                    #[cfg(feature = "cuda")]
                    let backend = match cuda {
                        Some(backend) => Box::new(backend) as Box<dyn tritium_spec::TernaryBackend>,
                        None => cpu(),
                    };
                    #[cfg(not(feature = "cuda"))]
                    let backend = cpu();
                    let runner = tritium_nn::ModelRunner::load(&header, &bytes, backend)?;
                    (
                        Engine::Standard(Box::new(RunnerGenerator::new(runner, tokenizer.eos()))),
                        Arc::new(tokenizer),
                        ChatTemplate::RoleEot,
                    )
                }
                Data::Qwen(checkpoint, tokenizer, table) => {
                    #[cfg(not(feature = "cuda"))]
                    {
                        drop((checkpoint, tokenizer, table));
                        return Err(Error::invalid("Qwen4 requires CUDA"));
                    }
                    #[cfg(feature = "cuda")]
                    {
                        let Device::Cuda(ordinal) = device else {
                            return Err(Error::invalid("Qwen4 requires CUDA"));
                        };
                        let model = tritium_serve::qwen4::Qwen4Resident::load(
                            checkpoint,
                            table,
                            ordinal,
                            context,
                            info.stop_ids.clone(),
                            tokenizer.eos(),
                        )?;
                        (
                            Engine::Qwen(model),
                            Arc::new(tokenizer),
                            ChatTemplate::Concat,
                        )
                    }
                }
            };
        Ok(Model {
            info,
            context,
            device,
            tokenizer,
            template,
            generator: Mutex::new(generator),
        })
    }
}

// Only direct Qwen chat has an identity for the lifetime of a conversation.
// The public Generator interface (including managed and HTTP) stays stateless.
enum Engine {
    Standard(Box<dyn Generator>),
    #[cfg(feature = "cuda")]
    Qwen(tritium_serve::qwen4::Qwen4Resident),
}

impl Engine {
    fn into_generator(self) -> Box<dyn Generator> {
        match self {
            Self::Standard(generator) => generator,
            #[cfg(feature = "cuda")]
            Self::Qwen(qwen) => Box::new(qwen),
        }
    }

    fn run(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(tritium_serve::Step) -> bool,
        cancelled: &dyn Fn() -> bool,
        #[cfg(feature = "cuda")] session: Option<Arc<()>>,
    ) -> std::result::Result<(), tritium_serve::GenError> {
        match self {
            Self::Standard(generator) => generator.generate_cancellable(req, emit, cancelled),
            #[cfg(feature = "cuda")]
            Self::Qwen(qwen) => qwen.generate_in_session(req, emit, cancelled, session),
        }
    }
}

/// One loaded model. Conversations own their history.
pub struct Model {
    info: ModelInfo,
    context: usize,
    device: Device,
    tokenizer: TextTokenizer,
    template: ChatTemplate,
    generator: Mutex<Engine>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("info", &self.info)
            .field("device", &self.device)
            .field("context", &self.context)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Serialize)]
pub struct GenerationResult {
    pub text: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub elapsed_seconds: f64,
    pub first_token_seconds: Option<f64>,
}

impl Model {
    pub fn builder() -> Runtime {
        Runtime::default()
    }
    pub fn load(input: impl AsRef<Path>) -> Result<Self> {
        Self::builder().load(input)
    }
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
    pub fn device(&self) -> Device {
        self.device
    }
    pub fn context_length(&self) -> usize {
        self.context
    }
    pub fn generate(&self, prompt: &str) -> Result<GenerationResult> {
        self.stream(prompt, 256, |_| true)
    }
    /// Stop delivery by returning false. A cancelled turn does not enter history.
    pub fn stream(
        &self,
        prompt: &str,
        max_tokens: usize,
        emit: impl FnMut(&str) -> bool,
    ) -> Result<GenerationResult> {
        self.chat().stream(prompt, max_tokens, emit, &|| false)
    }
    pub fn chat(&self) -> Session<'_> {
        Session {
            model: self,
            messages: Vec::new(),
            #[cfg(feature = "cuda")]
            identity: Arc::new(()),
        }
    }
    pub fn into_parts(self) -> Result<(Box<dyn Generator>, TextTokenizer, ChatTemplate)> {
        Ok((
            self.generator
                .into_inner()
                .map_err(|_| Error::invalid("generation worker failed"))?
                .into_generator(),
            self.tokenizer,
            self.template,
        ))
    }

    fn encode(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        if messages.is_empty()
            || messages.len() > 128
            || messages
                .iter()
                .try_fold(0usize, |n, m| {
                    n.checked_add(m.role.len())?.checked_add(m.content.len())
                })
                .is_none_or(|n| n > 1 << 20)
        {
            return Err(Error::invalid("expected 1–128 chat messages within 1 MiB"));
        }
        let refs = messages
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_str()))
            .collect::<Vec<_>>();
        let options = if self.info.cuda_required {
            ChatRenderOptions::default().with_thinking(false)
        } else {
            ChatRenderOptions::default()
        };
        let text = self
            .tokenizer
            .render_chat_prompt_with_options(&refs, options, 1 << 20)?
            .unwrap_or_else(|| self.template.render(refs.into_iter()));
        if text.len() > 1 << 20 {
            return Err(Error::invalid("chat prompt exceeds 1 MiB"));
        }
        Ok(self.tokenizer.encode(&text)?)
    }

    pub fn respond(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        mut emit: impl FnMut(&str) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GenerationResult> {
        self.respond_inner(
            messages,
            max_tokens,
            &mut emit,
            cancelled,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    fn respond_inner(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        mut emit: impl FnMut(&str) -> bool,
        cancelled: &dyn Fn() -> bool,
        #[cfg(feature = "cuda")] session: Option<Arc<()>>,
    ) -> Result<GenerationResult> {
        let started = Instant::now();
        let prompt_tokens = self.encode(messages)?;
        let n = prompt_tokens.len();
        if n == 0
            || max_tokens == 0
            || max_tokens > 4096
            || n.saturating_add(max_tokens) > self.context
        {
            return Err(Error::invalid(format!(
                "{n} prompt + {max_tokens} requested tokens must fit {}. Reduce --max-tokens or clear history",
                self.context
            )));
        }
        let req = GenRequest {
            prompt_tokens,
            max_new: max_tokens,
            sampling: Sampling::Greedy,
            stop_eos: true,
            logprobs: None,
        };
        let mut result = GenerationResult {
            text: String::new(),
            finish_reason: String::new(),
            prompt_tokens: n,
            completion_tokens: 0,
            first_token_seconds: None,
            elapsed_seconds: 0.0,
        };
        let mut decoder = tritium_serve::TextDecoder::new(self.tokenizer.clone());
        let mut failure = None;
        let mut generator = self
            .generator
            .try_lock()
            .map_err(|_| Error::invalid("model busy or unavailable"))?;
        generator.run(
            &req,
            &mut |step| {
                if !self.info.stop_ids.contains(&step.token) {
                    result
                        .first_token_seconds
                        .get_or_insert_with(|| started.elapsed().as_secs_f64());
                    result.completion_tokens += 1;
                }
                match decoder.push(step.token, step.finished) {
                    Ok(part) => {
                        if !part.is_empty() && !emit(&part) {
                            failure = Some(Error::Cancelled);
                            return false;
                        }
                        result.text.push_str(&part)
                    }
                    Err(e) => {
                        failure = Some(e.into());
                        return false;
                    }
                }
                if let Some(reason) = step.finish_reason {
                    result.finish_reason = reason.as_str().into()
                }
                true
            },
            cancelled,
            #[cfg(feature = "cuda")]
            session,
        )?;
        if let Some(e) = failure {
            return Err(e);
        }
        if cancelled() || result.finish_reason.is_empty() {
            return Err(Error::Cancelled);
        }
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        Ok(result)
    }
}

#[derive(Debug)]
pub struct Session<'a> {
    model: &'a Model,
    messages: Vec<ChatMessage>,
    #[cfg(feature = "cuda")]
    identity: Arc<()>,
}
impl Session<'_> {
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }
    pub fn clear(&mut self) {
        self.messages.clear();
        #[cfg(feature = "cuda")]
        {
            self.identity = Arc::new(());
        }
    }
    pub fn tokens(&self) -> Result<usize> {
        if self.messages.is_empty() {
            Ok(0)
        } else {
            Ok(self.model.encode(&self.messages)?.len())
        }
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        let data = serde_json::to_vec(&(&self.model.info, self.model.context, &self.messages))?;
        if data.len() > 4 << 20 {
            return Err(Error::invalid("conversation exceeds 4 MiB"));
        }
        let mut options = std::fs::OpenOptions::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options
            .write(true)
            .create_new(true)
            .open(path)?
            .write_all(&data)?;
        Ok(())
    }
    pub fn restore(&mut self, path: &Path) -> Result<()> {
        let (info, ctx, messages): (serde_json::Value, usize, Vec<ChatMessage>) =
            serde_json::from_slice(&crate::artifact::read(path, 4 << 20)?)?;
        if info != serde_json::to_value(&self.model.info)? || ctx != self.model.context {
            return Err(Error::invalid("conversation model or context differs"));
        }
        let start = usize::from(messages.first().is_some_and(|m| m.role == "system"));
        let turns = &messages[start..];
        if messages.len() > 128
            || !turns.len().is_multiple_of(2)
            || turns
                .iter()
                .enumerate()
                .any(|(i, m)| m.role != if i % 2 == 0 { "user" } else { "assistant" })
        {
            return Err(Error::invalid("invalid conversation roles"));
        }
        if !turns.is_empty() && self.model.encode(&messages)?.len() > ctx {
            return Err(Error::invalid("conversation exceeds context"));
        }
        self.clear();
        self.messages = messages;
        Ok(())
    }
    pub fn retry(
        &mut self,
        limit: usize,
        emit: impl FnMut(&str) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GenerationResult> {
        let (previous, turn) = self
            .messages
            .split_at(self.messages.len().saturating_sub(2));
        if turn.len() != 2 {
            return Err(Error::invalid("no completed turn to retry"));
        }
        let mut staged = self.model.chat();
        staged.messages = previous.to_vec();
        let result = staged.stream(&turn[0].content, limit, emit, cancelled)?;
        *self = staged;
        Ok(result)
    }
    pub fn set_system(&mut self, text: &str) {
        self.clear();
        self.messages.push(ChatMessage {
            role: "system".into(),
            content: text.into(),
        });
    }
    pub fn send(&mut self, prompt: &str) -> Result<GenerationResult> {
        self.stream(prompt, 256, |_| true, &|| false)
    }
    pub fn stream(
        &mut self,
        prompt: &str,
        limit: usize,
        emit: impl FnMut(&str) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GenerationResult> {
        if prompt.trim().is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        let mut messages = self.messages.clone();
        messages.push(ChatMessage {
            role: "user".into(),
            content: prompt.into(),
        });
        // Return the identity to this session only after successful delivery.
        // The worker can finish ahead of a cancelled or failed callback.
        #[cfg(feature = "cuda")]
        let identity = std::mem::take(&mut self.identity);
        let result = self.model.respond_inner(
            &messages,
            limit,
            emit,
            cancelled,
            #[cfg(feature = "cuda")]
            Some(identity.clone()),
        )?;
        #[cfg(feature = "cuda")]
        {
            self.identity = identity;
        }
        messages.push(ChatMessage {
            role: "assistant".into(),
            content: result.text.clone(),
        });
        self.messages = messages;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tritium_serve::{IdPassthroughTokenizer, MockGenerator};

    fn model() -> Model {
        Model {
            info: ModelInfo {
                location: crate::Location {
                    path: "fixture".into(),
                    source: None,
                    ple_int8: None,
                },
                local_id: "fixture".into(),
                architecture: "test".into(),
                format: "test".into(),
                layers: 1,
                context_limit: 8,
                checkpoint_bytes: 0,
                embedding_bytes: 0,
                stop_ids: vec![128001],
                cuda_required: false,
                greedy_only: false,
            },
            device: Device::Cpu,
            context: 8,
            tokenizer: Arc::new(IdPassthroughTokenizer::default()),
            template: ChatTemplate::Concat,
            generator: Mutex::new(Engine::Standard(Box::new(MockGenerator::new(vec![
                11, 12, 13,
            ])))),
        }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn only_successful_continuations_keep_the_worker_identity() {
        let model = model();
        let mut session = model.chat();
        let key = session.identity.clone();
        assert!(!Arc::ptr_eq(&key, &model.chat().identity));
        session.stream("1", 1, |_| true, &|| false).unwrap();
        assert!(Arc::ptr_eq(&key, &session.identity));
        session.retry(1, |_| true, &|| false).unwrap();
        assert!(!Arc::ptr_eq(&key, &session.identity));
        let key = session.identity.clone();
        assert!(matches!(
            session.stream("2", 1, |_| false, &|| false),
            Err(Error::Cancelled)
        ));
        assert!(!Arc::ptr_eq(&key, &session.identity));
        let key = session.identity.clone();
        session.clear();
        assert!(!Arc::ptr_eq(&key, &session.identity));
        let key = session.identity.clone();
        session.set_system("3");
        assert!(!Arc::ptr_eq(&key, &session.identity));
    }

    #[test]
    fn incomplete_turns_never_advance_history() {
        let model = model();
        let mut session = model.chat();
        assert!(matches!(
            session.stream("1", 2, |_| false, &|| false),
            Err(Error::Cancelled)
        ));
        assert!(session.messages().is_empty());
        let result = session.stream("1", 2, |_| true, &|| false).unwrap();
        assert_eq!(result.text, "11 12");
        assert_eq!((result.prompt_tokens, result.completion_tokens), (1, 2));
        assert!(session.stream("2", 6, |_| true, &|| false).is_err());
        assert!(session.retry(2, |_| false, &|| false).is_err());
        assert_eq!(session.messages().len(), 2);
        assert_eq!(session.messages()[1].content, result.text);
        assert!(model.chat().messages().is_empty());
    }

    #[test]
    fn transcript_is_exclusive_and_bound_to_files_and_context() {
        let path =
            std::env::temp_dir().join(format!("tritium-transcript-{}.json", std::process::id()));
        let mut model = model();
        let mut first = model.chat();
        first.stream("1", 2, |_| true, &|| false).unwrap();
        first.save(&path).unwrap();
        assert!(first.save(&path).is_err());
        let mut restored = model.chat();
        #[cfg(feature = "cuda")]
        let before_restore = restored.identity.clone();
        restored.restore(&path).unwrap();
        #[cfg(feature = "cuda")]
        assert!(!Arc::ptr_eq(&before_restore, &restored.identity));
        assert_eq!(restored.messages()[1].content, "11 12");
        model.context = 7;
        assert!(model.chat().restore(&path).is_err());
        model.context = 8;
        model.info.local_id = "changed".into();
        assert!(model.chat().restore(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
