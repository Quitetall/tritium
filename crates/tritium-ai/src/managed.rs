//! Linux user-private control channel. A single serialized generator serves
//! the loopback HTTP worker and local clients. No shared secret files.
use crate::{Artifact, Device, Error, Execution, ModelInfo, Result, Runtime};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Read, Write},
    os::unix::{
        fs::{DirBuilderExt, FileTypeExt, MetadataExt},
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tritium_serve::{FinishReason, GenError, GenRequest, Generator, Sampling, Step};

fn root() -> Result<PathBuf> {
    let uid = rustix::process::geteuid().as_raw();
    let dir = PathBuf::from(format!("/run/user/{uid}/tritium"));
    let meta = fs::symlink_metadata(&dir)?;
    if !meta.is_dir() || meta.uid() != uid || meta.mode() & 0o077 != 0 {
        return Err(Error::invalid(
            "expected a user-owned, private runtime directory",
        ));
    }
    Ok(dir)
}
fn socket(info: &ModelInfo) -> String {
    format!(
        "{}.sock",
        &blake3::hash(info.location.path.as_os_str().as_encoded_bytes()).to_hex()[..32]
    )
}
fn authorize(s: &UnixStream) -> Result<()> {
    let peer = rustix::net::sockopt::socket_peercred(s).map_err(io::Error::from)?;
    if peer.uid != rustix::process::geteuid() {
        return Err(Error::invalid(
            "managed peer does not belong to current user",
        ));
    }
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    s.set_write_timeout(Some(Duration::from_secs(10)))?;
    Ok(())
}

#[derive(Serialize, Deserialize, PartialEq, Clone, Debug)]
struct Descriptor {
    version: String,
    cuda_visible_devices: Option<String>,
    info: ModelInfo,
    device: Device,
    context: usize,
    vocab: usize,
    port: u16,
    name: String,
}
#[derive(Serialize, Deserialize)]
enum Command {
    Stop,
    Generate(Vec<u32>, usize),
}
#[derive(Serialize, Deserialize)]
enum Event {
    Token(u32, Option<String>),
    Failed(String),
    Stopping,
}

fn send(s: &mut UnixStream, v: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(v)?;
    if bytes.len() > 1 << 20 {
        return Err(Error::invalid("control message too large"));
    }
    s.write_all(&(bytes.len() as u32).to_le_bytes())?;
    s.write_all(&bytes)?;
    Ok(())
}
fn receive<T: serde::de::DeserializeOwned>(s: &mut UnixStream) -> Result<T> {
    let mut size = [0; 4];
    s.read_exact(&mut size)?;
    let n = u32::from_le_bytes(size) as usize;
    if n > 1 << 20 {
        return Err(Error::invalid("control message too large"));
    }
    let mut buf = vec![0; n];
    s.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

fn handshake(path: &std::path::Path) -> Result<(UnixStream, Descriptor, bool)> {
    read_descriptor(UnixStream::connect(path)?)
}

fn read_descriptor(mut stream: UnixStream) -> Result<(UnixStream, Descriptor, bool)> {
    authorize(&stream)?;
    let (desc, loaded): (Descriptor, bool) = receive(&mut stream)?;
    if desc.version != env!("CARGO_PKG_VERSION") {
        return Err(Error::invalid("managed instance version mismatch"));
    }
    Ok((stream, desc, loaded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framed_controls_check_peer_and_reject_oversize_input() {
        let (mut client, mut server) = UnixStream::pair().unwrap();
        authorize(&server).unwrap();
        send(&mut client, &Command::Generate(vec![3, 4], 2)).unwrap();
        assert!(matches!(receive(&mut server).unwrap(),Command::Generate(ids,2) if ids == [3,4]));
        client.write_all(&u32::MAX.to_le_bytes()).unwrap();
        assert!(matches!(
            receive::<Command>(&mut server),
            Err(Error::Invalid(_))
        ));
    }
}

struct Client {
    desc: Descriptor,
    path: PathBuf,
}

// Only recover a refused endpoint while holding the same lease as startup.
// Recheck after locking: a server may have replaced the socket since connect.
fn clear_stale_socket(path: &std::path::Path) -> Result<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    if !meta.file_type().is_socket() || meta.uid() != rustix::process::geteuid().as_raw() {
        return Err(Error::invalid("unexpected managed socket path"));
    }
    match UnixStream::connect(path) {
        Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => fs::remove_file(path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
        Ok(_) => return Err(Error::invalid("managed socket is active")),
    }
    Ok(())
}

fn discover(path: &std::path::Path) -> Result<Option<Descriptor>> {
    match UnixStream::connect(path) {
        Ok(stream) => return Ok(Some(read_descriptor(stream)?.1)),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) => {}
        Err(e) => return Err(e.into()),
    }
    let lock = match fs::File::open(path.with_extension("lock")) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound && !path.try_exists()? => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    lock.try_lock()
        .map_err(|_| Error::invalid("managed model starting, retry after loading"))?;
    clear_stale_socket(path)?;
    Ok(None)
}

pub(crate) fn connect(
    info: &ModelInfo,
    device: Device,
    context: usize,
) -> Result<Option<(Box<dyn Generator>, Device)>> {
    let absent = |e: &Error| matches!(e,Error::Io(i) if i.kind()==io::ErrorKind::NotFound);
    let dir = match root() {
        Ok(dir) => dir,
        Err(e) if absent(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let path = dir.join(socket(info));
    let Some(desc) = discover(&path)? else {
        return Ok(None);
    };
    if desc.info != *info
        || desc.context != context
        || (matches!(desc.device, Device::Cuda(_))
            && desc.cuda_visible_devices != std::env::var("CUDA_VISIBLE_DEVICES").ok())
        || (device != Device::Auto && device != desc.device)
    {
        return Err(Error::invalid(
            "managed model configuration differs. Choose matching options or direct execution",
        ));
    }
    let device = desc.device;
    Ok(Some((Box::new(Client { desc, path }), device)))
}

impl Generator for Client {
    fn n_ctx(&self) -> usize {
        self.desc.context
    }
    fn vocab(&self) -> usize {
        self.desc.vocab
    }
    fn generate(
        &mut self,
        r: &GenRequest,
        f: &mut dyn FnMut(Step) -> bool,
    ) -> std::result::Result<(), GenError> {
        self.generate_cancellable(r, f, &|| false)
    }
    fn generate_cancellable(
        &mut self,
        r: &GenRequest,
        f: &mut dyn FnMut(Step) -> bool,
        cancel: &dyn Fn() -> bool,
    ) -> std::result::Result<(), GenError> {
        let mut run = || -> Result<()> {
            if cancel() {
                return Ok(());
            }
            let (mut s, desc, _) = handshake(&self.path)?;
            if desc != self.desc {
                return Err(Error::invalid("managed instance changed"));
            }
            let start = Instant::now();
            send(
                &mut s,
                &Command::Generate(r.prompt_tokens.clone(), r.max_new),
            )?;
            loop {
                use rustix::event::{PollFd, PollFlags, Timespec, poll};
                if cancel() {
                    return Ok(());
                }
                if start.elapsed() >= Duration::from_secs(600) {
                    return Err(Error::invalid("managed request timed out"));
                }
                match poll(
                    &mut [PollFd::new(&s, PollFlags::IN)],
                    Some(&Timespec {
                        tv_sec: 0,
                        tv_nsec: 50_000_000,
                    }),
                ) {
                    Ok(0) | Err(rustix::io::Errno::INTR) => continue,
                    Err(e) => return Err(io::Error::from(e).into()),
                    Ok(_) => {}
                }
                match receive(&mut s)? {
                    Event::Token(token, finish) => {
                        let finish_reason = match finish.as_deref() {
                            None => None,
                            Some("stop") => Some(FinishReason::Stop),
                            Some("length") => Some(FinishReason::Length),
                            _ => return Err(Error::invalid("invalid managed finish reason")),
                        };
                        if cancel()
                            || !f(Step {
                                token,
                                finished: finish_reason.is_some(),
                                finish_reason,
                                logprobs: None,
                            })
                            || finish_reason.is_some()
                        {
                            break;
                        }
                    }
                    Event::Failed(msg) => return Err(Error::invalid(msg)),
                    Event::Stopping => return Err(Error::invalid("managed server stopping")),
                }
            }
            Ok(())
        };
        run().map_err(|e| GenError::Backend(e.to_string()))
    }
}

pub fn instances() -> Result<Vec<String>> {
    let dir = match root() {
        Ok(p) => p,
        Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut lines = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|v| v == "sock")
            && let Ok((_, desc, warm)) = handshake(&path)
        {
            lines.push(format!(
                "{}  {:?}  {}  127.0.0.1:{}",
                desc.name,
                desc.device,
                if warm { "loaded" } else { "idle" },
                desc.port
            ));
        }
    }
    lines.sort();
    Ok(lines)
}

pub fn stop(name: &str) -> Result<()> {
    let mut found = None;
    for entry in fs::read_dir(root()?)? {
        let path = entry?.path();
        if path.extension().is_some_and(|v| v == "sock")
            && let Ok((stream, desc, _)) = handshake(&path)
            && desc.name == name
        {
            if found.is_some() {
                return Err(Error::invalid("ambiguous server name"));
            }
            found = Some(stream);
        }
    }
    let mut s = found.ok_or_else(|| Error::invalid("no such managed instance"))?;
    send(&mut s, &Command::Stop)?;
    if !matches!(receive(&mut s)?, Event::Stopping) {
        return Err(Error::invalid("shutdown not acknowledged"));
    }
    Ok(())
}

struct Slot {
    generator: Option<Box<dyn Generator>>,
    last: Instant,
}
#[derive(Clone)]
struct Shared {
    desc: Descriptor,
    slot: Arc<Mutex<Slot>>,
    loaded: Arc<AtomicBool>,
}
impl Generator for Shared {
    fn vocab(&self) -> usize {
        self.desc.vocab
    }
    fn n_ctx(&self) -> usize {
        self.desc.context
    }
    fn generate(
        &mut self,
        r: &GenRequest,
        f: &mut dyn FnMut(Step) -> bool,
    ) -> std::result::Result<(), GenError> {
        self.generate_cancellable(r, f, &|| false)
    }
    fn generate_cancellable(
        &mut self,
        r: &GenRequest,
        f: &mut dyn FnMut(Step) -> bool,
        cancel: &dyn Fn() -> bool,
    ) -> std::result::Result<(), GenError> {
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| GenError::Backend("managed worker failed".into()))?;
        if cancel() {
            return Ok(());
        }
        if slot.generator.is_none() {
            let reload = || -> Result<_> {
                let loc = &self.desc.info.location;
                let artifact =
                    Artifact::local(&loc.path, loc.source.as_deref(), loc.ple_int8.as_deref())?;
                if artifact.info() != &self.desc.info {
                    return Err(Error::invalid("model files changed during eviction"));
                }
                let model = Runtime::default()
                    .device(self.desc.device)
                    .execution(Execution::Direct)
                    .context_length(self.desc.context)
                    .open(artifact)?;
                Ok(model.into_parts()?.0)
            };
            slot.generator = Some(reload().map_err(|e| GenError::Backend(e.to_string()))?);
            self.loaded.store(true, Ordering::Release);
        }
        let result = slot
            .generator
            .as_mut()
            .unwrap()
            .generate_cancellable(r, f, cancel);
        slot.last = Instant::now();
        result
    }
}

/// Hold across initialization and the lifetime of the endpoint.
#[derive(Debug)]
pub struct Lease {
    lock: fs::File,
    path: PathBuf,
    control: Option<(Arc<AtomicBool>, std::thread::JoinHandle<()>)>,
}
impl Lease {
    pub fn acquire(info: &ModelInfo) -> Result<Self> {
        let uid = rustix::process::geteuid().as_raw();
        let dir = PathBuf::from(format!("/run/user/{uid}/tritium"));
        match fs::DirBuilder::new().mode(0o700).create(dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        let path = root()?.join(socket(info));
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.with_extension("lock"))?;
        lock.try_lock()
            .map_err(|_| Error::invalid("managed instance already running or starting"))?;
        clear_stale_socket(&path)?;
        Ok(Self {
            lock,
            path,
            control: None,
        })
    }

    pub fn start(
        &mut self,
        model: crate::Model,
        name: String,
        port: u16,
        ttl: Option<Duration>,
        stop: Arc<AtomicBool>,
    ) -> Result<(
        Box<dyn Generator>,
        crate::TextTokenizer,
        tritium_serve::ChatTemplate,
    )> {
        let info = model.info().clone();
        if self.control.is_some()
            || self.path.file_name() != Some(std::ffi::OsStr::new(&socket(&info)))
        {
            return Err(Error::invalid(
                "lease must match the model and can only be started once",
            ));
        }
        let device = model.device();
        let context = model.context_length();
        let (generator, tok, template) = model.into_parts()?;
        let desc = Descriptor {
            cuda_visible_devices: std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            info,
            device,
            context,
            vocab: generator.vocab(),
            name,
            port,
            version: env!("CARGO_PKG_VERSION").into(),
        };
        let shared = Shared {
            desc,
            slot: Arc::new(Mutex::new(Slot {
                generator: Some(generator),
                last: Instant::now(),
            })),
            loaded: Arc::new(AtomicBool::new(true)),
        };
        let server = shared.clone();
        let listener = UnixListener::bind(&self.path)?;
        listener.set_nonblocking(true)?;
        let signal = stop.clone();
        let control = std::thread::Builder::new()
            .name("tritium-control".into())
            .spawn(move || {
                let mut active: Vec<std::thread::JoinHandle<()>> = Vec::new();
                while !stop.load(Ordering::Acquire) {
                    active.retain(|worker| !worker.is_finished());
                    if let Some(limit) = ttl
                        && let Ok(mut slot) = server.slot.try_lock()
                        && slot.generator.is_some()
                        && slot.last.elapsed() >= limit
                    {
                        slot.generator.take();
                        server.loaded.store(false, Ordering::Release);
                    }
                    match listener.accept() {
                        Ok((mut stream, _)) if active.len() < 16 => {
                            let mut handler = server.clone();
                            let stop = stop.clone();
                            if let Ok(worker) = std::thread::Builder::new().spawn(move || {
                                let _ = handler.handle(&mut stream, &stop);
                            }) {
                                active.push(worker);
                            }
                        }
                        Ok(_) => {}
                        Err(_) => std::thread::sleep(Duration::from_millis(25)),
                    }
                }
                // Keep the lease until admitted local requests have drained.
                for worker in active {
                    let _ = worker.join();
                }
            })?;
        self.control = Some((signal, control));
        Ok((Box::new(shared), tok, template))
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some((stop, control)) = self.control.take() {
            stop.store(true, Ordering::Release);
            let _ = control.join();
        }
        let _ = fs::remove_file(&self.path);
        let _ = self.lock.unlock();
    }
}
impl Shared {
    fn handle(&mut self, s: &mut UnixStream, stop: &AtomicBool) -> Result<()> {
        authorize(s)?;
        send(s, &(&self.desc, self.loaded.load(Ordering::Acquire)))?;
        match receive(s)? {
            Command::Stop => {
                stop.store(true, Ordering::Release);
                send(s, &Event::Stopping)
            }
            Command::Generate(ids, max_new) => {
                if stop.load(Ordering::Acquire) {
                    return send(s, &Event::Failed("managed server stopping".into()));
                }
                if ids.is_empty()
                    || max_new == 0
                    || max_new > 4096
                    || ids.len().saturating_add(max_new) > self.n_ctx()
                    || ids.iter().any(|&t| t as usize >= self.vocab())
                {
                    return send(
                        s,
                        &Event::Failed("invalid managed generation request".into()),
                    );
                }
                let req = GenRequest {
                    prompt_tokens: ids,
                    max_new,
                    sampling: Sampling::Greedy,
                    stop_eos: true,
                    logprobs: None,
                };
                let peer = s.try_clone()?;
                if let Err(e) = self.generate_cancellable(
                    &req,
                    &mut |step| {
                        send(
                            s,
                            &Event::Token(
                                step.token,
                                step.finish_reason.map(|r| r.as_str().to_owned()),
                            ),
                        )
                        .is_ok()
                    },
                    &|| {
                        use rustix::event::{PollFd, PollFlags, Timespec, poll};
                        !matches!(
                            poll(
                                &mut [PollFd::new(&peer, PollFlags::IN)],
                                Some(&Timespec {
                                    tv_sec: 0,
                                    tv_nsec: 0
                                })
                            ),
                            Ok(0)
                        )
                    },
                ) {
                    send(s, &Event::Failed(e.to_string()))?;
                }
                Ok(())
            }
        }
    }
}
