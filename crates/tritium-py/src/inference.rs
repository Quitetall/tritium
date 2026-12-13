//! Python adapter for the same local model and chat implementation as the CLI.
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{cell::OnceCell, path::PathBuf, sync::Arc};
use tritium_ai::{Artifact, ChatMessage, Device, Model};
fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyfunction]
fn _list_models() -> PyResult<Vec<String>> {
    tritium_ai::list_models().map_err(error)
}

#[pyclass(module = "tritium._tritium")]
struct _Artifact {
    artifact: Option<Artifact>,
}
#[pymethods]
impl _Artifact {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(move || Artifact::open(path))
            .map(|a| Self { artifact: Some(a) })
            .map_err(error)
    }
    fn info(&self) -> PyResult<String> {
        serde_json::to_string(
            self.artifact
                .as_ref()
                .ok_or_else(|| error("closed artifact"))?
                .info(),
        )
        .map_err(error)
    }
    fn close(&mut self) {
        self.artifact = None
    }
    fn verify(&self, py: Python<'_>, expected: Option<String>) -> PyResult<String> {
        let artifact = self
            .artifact
            .as_ref()
            .ok_or_else(|| error("closed artifact"))?;
        py.detach(|| artifact.verify(expected.as_deref()))
            .map_err(error)
    }
    fn load(
        &mut self,
        py: Python<'_>,
        device: &str,
        context: Option<usize>,
        execution: &str,
    ) -> PyResult<_TextModel> {
        let mut runtime = Model::builder().device(device.parse::<Device>().map_err(error)?);
        runtime = runtime.execution(match execution {
            "auto" => tritium_ai::Execution::Auto,
            "direct" => tritium_ai::Execution::Direct,
            "connect" => tritium_ai::Execution::Connect,
            _ => return Err(error("execution must be auto, direct or connect")),
        });
        if let Some(ctx) = context {
            runtime = runtime.context_length(ctx)
        }
        let artifact = self
            .artifact
            .take()
            .ok_or_else(|| error("artifact already consumed"))?;
        let model = py.detach(move || runtime.open(artifact)).map_err(error)?;
        Ok(_TextModel {
            model: Some(Arc::new(model)),
        })
    }
}

#[pyclass(module = "tritium._tritium")]
struct _TextModel {
    model: Option<Arc<Model>>,
}
#[pymethods]
impl _TextModel {
    fn close(&mut self, py: Python<'_>) {
        let model = self.model.take();
        py.detach(|| drop(model))
    }
    fn session(&self, system: Option<String>) -> _Conversation {
        _Conversation {
            messages: system
                .map(|content| ChatMessage {
                    role: "system".into(),
                    content,
                })
                .into_iter()
                .collect(),
        }
    }
}

// Own messages, never the model: closing the Python handle can release weights
// even while conversations survive. A response produces a candidate history.
// Python installs it only when the caller receives the terminal result.
#[pyclass(module = "tritium._tritium", frozen)]
struct _Conversation {
    messages: Vec<ChatMessage>,
}

#[pymethods]
impl _Conversation {
    fn respond(
        &self,
        py: Python<'_>,
        owner: &_TextModel,
        prompt: String,
        limit: usize,
        callback: Option<Py<PyAny>>,
        cancelled: Option<Py<PyAny>>,
    ) -> PyResult<(String, Self)> {
        let model = owner
            .model
            .clone()
            .ok_or_else(|| error("model is closed"))?;
        let mut messages = self.messages.clone();
        messages.push(ChatMessage {
            role: "user".into(),
            content: prompt,
        });
        py.detach(move || {
            let failure = OnceCell::new();
            let response = model.respond(
                &messages,
                limit,
                |chunk| {
                    let Some(cb) = &callback else { return true };
                    match Python::attach(|py| cb.call1(py, (chunk,))?.is_truthy(py)) {
                        Ok(keep) => keep,
                        Err(e) => {
                            let _ = failure.set(e);
                            false
                        }
                    }
                },
                &|| {
                    if failure.get().is_some() {
                        return true;
                    }
                    match Python::attach(|py| {
                        py.check_signals()?;
                        match &cancelled {
                            Some(check) => check.call0(py)?.is_truthy(py),
                            None => Ok(false),
                        }
                    }) {
                        Ok(stop) => stop,
                        Err(e) => {
                            let _ = failure.set(e);
                            true
                        }
                    }
                },
            );
            if let Some(e) = failure.into_inner() {
                return Err(e);
            }
            Python::attach(|py| py.check_signals())?;
            let result = response.map_err(error)?;
            let value = serde_json::to_string(&result).map_err(error)?;
            messages.push(ChatMessage {
                role: "assistant".into(),
                content: result.text,
            });
            Ok((value, Self { messages }))
        })
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<_Artifact>()?;
    module.add_class::<_TextModel>()?;
    module.add_class::<_Conversation>()?;
    module.add_function(wrap_pyfunction!(_list_models, module)?)?;
    Ok(())
}
