//! Shared local inference for applications and the Tritium CLI.
//! Tier 2 — evolving 1.x (docs/STABILITY.md). See ADR 0192 for scope.
mod artifact;
#[cfg(target_os = "linux")]
pub mod managed;
mod model;
pub use artifact::{Artifact, Location, ModelInfo, list_models, remove};
pub use model::{
    ChatMessage, Device, Execution, GenerationResult, Model, Runtime, Session, TextTokenizer,
};
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Invalid(String),
    Io(std::io::Error),
    Json(serde_json::Error),
    Model(tritium_nn::NnError),
    Generation(tritium_serve::GenError),
    Cancelled,
}
impl Error {
    fn invalid(reason: impl Into<String>) -> Self {
        Self::Invalid(reason.into())
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Model(e) => e.fmt(f),
            Self::Generation(e) => e.fmt(f),
            Self::Invalid(e) => e.fmt(f),
            Self::Cancelled => f.write_str("generation interrupted"),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl From<tritium_nn::NnError> for Error {
    fn from(e: tritium_nn::NnError) -> Self {
        Self::Model(e)
    }
}
impl From<tritium_serve::GenError> for Error {
    fn from(e: tritium_serve::GenError) -> Self {
        Self::Generation(e)
    }
}
// The Qwen4 loader is the engine's (`tritium_serve::qwen4`). Keep this facade's
// error classes as they were before it moved there.
impl From<tritium_serve::qwen4::Qwen4Error> for Error {
    fn from(e: tritium_serve::qwen4::Qwen4Error) -> Self {
        use tritium_serve::qwen4::Qwen4Error as E;
        match e {
            E::Io(e) => Self::Io(e),
            E::Json(e) => Self::Json(e),
            E::Model(e) => Self::Model(e),
            E::Invalid(e) | E::BackendInit(e) | E::InsufficientMemory(e) => Self::Invalid(e),
            other => Self::Invalid(other.to_string()),
        }
    }
}
