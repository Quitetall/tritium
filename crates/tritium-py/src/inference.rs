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
    fn respond(
        &self,
        py: Python<'_>,
        messages: Vec<(String, String)>,
        limit: usize,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        let model = self.model.clone().ok_or_else(|| error("model is closed"))?;
        let messages = messages
            .into_iter()
            .map(|(role, content)| ChatMessage { role, content })
            .collect::<Vec<_>>();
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
                    if let Err(e) = Python::attach(|py| py.check_signals()) {
                        let _ = failure.set(e);
                        return true;
                    }
                    false
                },
            );
            if let Some(e) = failure.into_inner() {
                return Err(e);
            }
            Python::attach(|py| py.check_signals())?;
            serde_json::to_string(&response.map_err(error)?).map_err(error)
        })
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<_Artifact>()?;
    module.add_class::<_TextModel>()?;
    module.add_function(wrap_pyfunction!(_list_models, module)?)?;
    Ok(())
}
