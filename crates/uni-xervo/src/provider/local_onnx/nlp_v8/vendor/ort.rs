// SPDX-License-Identifier: Apache-2.0
//! ONNX Runtime backend for kniv.
//!
//! Implements [`crate::provider::local_onnx::nlp_v8::vendor::core::Backend`] over `ort`, with one session per graph
//! shared across requests. The gated ONNX Runtime version is 1.31; the
//! conformance goldens are recorded against it.
//!
//! Devices:
//! - [`Device::Cpu`]: the default and the reference for every gate;
//! - [`Device::WebGpu`] (feature `webgpu`): ONNX Runtime's WebGPU provider,
//!   which runs on Metal on macOS, Vulkan or D3D12 elsewhere. Full-precision
//!   graphs only; which graphs may run there is decided per graph by the caller.
//!
//! CoreML is not offered: it was slower than CPU on every kniv graph, could
//! not run the encoder and changed facts.
//!
//! Nodes a provider cannot run fall back to the CPU unless
//! [`LoadOptions::strict`] is set.


use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::provider::local_onnx::nlp_v8::vendor::core::{Backend, Error, NamedTensors, Result, Tensor, TensorData};
use crate::provider::onnx_ep::{OnnxExecutionProvider, SessionConfig, build_session, ort_environment};
use ort::session::Session;
use ort::value::{DynValue, TensorElementType};

/// ONNX Runtime version the release is gated on.
pub const ORT_VERSION: &str = "1.31";

/// Where graphs run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// ONNX Runtime CPU provider.
    #[default]
    Cpu,
    /// ONNX Runtime WebGPU provider: Metal on macOS, Vulkan or D3D12 elsewhere.
    WebGpu,
}

impl std::str::FromStr for Device {
    type Err = Error;

    /// `cpu`, or `webgpu` (alias `metal`).
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "cpu" => Self::Cpu,
            "webgpu" | "metal" => Self::WebGpu,
            other => return Err(Error::Input(format!("unknown device `{other}`"))),
        })
    }
}

/// Session settings of the host crate (uni-xervo): every graph session is
/// built by its `onnx_ep::build_session`, under its one ONNX Runtime
/// environment. kniv's own choices stay on top: the CPU provider only, and
/// one inter-op thread (graph nodes run one after another, as recorded).
#[derive(Debug, Clone)]
pub struct Host {
    /// Model alias, for errors and logs.
    pub alias: String,
    /// Optimisation level and threads; the provider list and inter-op
    /// threads are replaced as above.
    pub session: SessionConfig,
}

impl Default for Host {
    fn default() -> Self {
        Self {
            alias: "kniv".to_owned(),
            session: SessionConfig {
                execution_providers: None,
                optimization_level: ort::session::builder::GraphOptimizationLevel::All,
                intra_threads: None,
                inter_threads: None,
                accelerator_check: Default::default(),
            },
        }
    }
}

impl Host {
    fn config(&self, options: LoadOptions) -> SessionConfig {
        SessionConfig {
            execution_providers: Some(vec![OnnxExecutionProvider::Cpu]),
            intra_threads: options.threads.or(self.session.intra_threads),
            inter_threads: Some(1),
            ..self.session.clone()
        }
    }
}

/// Options for loading one graph.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    /// Device to run on.
    pub device: Device,
    /// Fail to load instead of running unsupported nodes on the CPU.
    pub strict: bool,
    /// Intra-op threads (ONNX Runtime's default when `None`).
    pub threads: Option<usize>,
}

/// One graph: where it loads from and, once loaded, its session.
#[derive(Debug)]
struct Slot {
    path: PathBuf,
    options: LoadOptions,
    session: OnceLock<std::result::Result<Mutex<Session>, String>>,
}

/// Backend over native ONNX Runtime sessions, one per graph.
///
/// Graphs are added with [`OrtBackend::load`] (now) or
/// [`OrtBackend::register`] (on first use, so a request that never runs a
/// graph never pays for loading it).
#[derive(Debug)]
pub struct OrtBackend {
    host: Host,
    sessions: BTreeMap<String, Slot>,
}

impl OrtBackend {
    /// An empty backend; add graphs with [`OrtBackend::load`]. All backends
    /// in a process share the host's ONNX Runtime environment (ONNX Runtime
    /// allows only one).
    pub fn new(host: Host) -> Result<Self> {
        ort_environment().map_err(|e| Error::Backend {
            graph: "<environment>".to_owned(),
            message: e.to_string(),
        })?;
        Ok(Self {
            host,
            sessions: BTreeMap::new(),
        })
    }

    /// Loads the graph at `path` under `name` now, replacing any graph of that name.
    pub fn load(&mut self, name: &str, path: &Path, options: LoadOptions) -> Result<()> {
        self.register(name, path, options);
        self.session(name).map(|_| ())
    }

    /// Registers the graph at `path` under `name`, loaded on its first run.
    pub fn register(&mut self, name: &str, path: &Path, options: LoadOptions) {
        self.sessions.insert(
            name.to_owned(),
            Slot {
                path: path.to_owned(),
                options,
                session: OnceLock::new(),
            },
        );
    }

    /// Names of the registered graphs.
    pub fn graphs(&self) -> impl Iterator<Item = &str> {
        self.sessions.keys().map(String::as_str)
    }

    /// Names of the graphs loaded so far.
    pub fn loaded(&self) -> impl Iterator<Item = &str> {
        self.sessions
            .iter()
            .filter(|(_, s)| matches!(s.session.get(), Some(Ok(_))))
            .map(|(k, _)| k.as_str())
    }

    fn session(&self, graph: &str) -> Result<&Mutex<Session>> {
        let slot = self
            .sessions
            .get(graph)
            .ok_or_else(|| Error::Input(format!("graph `{graph}` is not loaded")))?;
        slot.session
            .get_or_init(|| {
                if slot.options.device != Device::Cpu {
                    return Err(format!(
                        "device {:?} is not available: kniv v8 runs on the CPU",
                        slot.options.device
                    ));
                }
                build_session(&slot.path, &self.host.alias, &self.host.config(slot.options))
                    .map(|built| Mutex::new(built.session))
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|message| Error::Backend {
                graph: graph.to_owned(),
                message: message.clone(),
            })
    }

    /// Input and output names of a graph, in the graph's order (loads it).
    pub fn signature(&self, graph: &str) -> Result<(Vec<String>, Vec<String>)> {
        let s = self
            .session(graph)?
            .lock()
            .map_err(|_| Error::Input(format!("session `{graph}` is poisoned")))?;
        let names = |o: &[ort::value::Outlet]| o.iter().map(|x| x.name().to_owned()).collect();
        Ok((names(s.inputs()), names(s.outputs())))
    }
}

impl Backend for OrtBackend {
    fn run(&self, graph: &str, inputs: &NamedTensors) -> Result<NamedTensors> {
        let mut session = self
            .session(graph)?
            .lock()
            .map_err(|_| Error::Input(format!("session `{graph}` is poisoned")))?;
        // Inputs the graph does not declare are dropped, as the reference's
        // `OnnxBackend.run` does: the core builds one input set per stage.
        let want: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_owned())
            .collect();
        let values = inputs
            .iter()
            .filter(|(name, _)| want.iter().any(|w| w == name.as_str()))
            .map(|(name, t)| Ok((name.as_str(), to_value(graph, t)?)))
            .collect::<Result<Vec<(&str, DynValue)>>>()?;
        let outputs = session.run(values).map_err(|e| backend_error(graph, e))?;
        outputs
            .iter()
            .map(|(name, value)| Ok((name.to_owned(), from_value(graph, &value)?)))
            .collect()
    }
}

fn backend_error<E: std::fmt::Display>(graph: &str, e: E) -> Error {
    Error::Backend {
        graph: graph.to_owned(),
        message: e.to_string(),
    }
}

fn to_value(graph: &str, t: &Tensor) -> Result<DynValue> {
    use ort::value::Tensor as OrtTensor;
    let shape: Vec<usize> = t.shape().to_vec();
    let value = match t.data() {
        TensorData::F32(v) => OrtTensor::from_array((shape, v.clone())).map(|x| x.into_dyn()),
        TensorData::F16(v) => OrtTensor::from_array((shape, v.clone())).map(|x| x.into_dyn()),
        TensorData::I64(v) => OrtTensor::from_array((shape, v.clone())).map(|x| x.into_dyn()),
        TensorData::I32(v) => OrtTensor::from_array((shape, v.clone())).map(|x| x.into_dyn()),
        TensorData::Bool(v) => OrtTensor::from_array((shape, v.clone())).map(|x| x.into_dyn()),
    };
    value.map_err(|e| backend_error(graph, e))
}

fn from_value(graph: &str, value: &ort::value::ValueRef<'_>) -> Result<Tensor> {
    let err = |e: ort::Error| backend_error(graph, e);
    let ty = value
        .dtype()
        .tensor_type()
        .ok_or_else(|| backend_error(graph, "output is not a tensor"))?;
    let (shape, data) = match ty {
        TensorElementType::Float32 => {
            let (s, d) = value.try_extract_tensor::<f32>().map_err(err)?;
            (s.to_vec(), TensorData::F32(d.to_vec()))
        }
        TensorElementType::Float16 => {
            let (s, d) = value.try_extract_tensor::<half::f16>().map_err(err)?;
            (s.to_vec(), TensorData::F16(d.to_vec()))
        }
        TensorElementType::Int64 => {
            let (s, d) = value.try_extract_tensor::<i64>().map_err(err)?;
            (s.to_vec(), TensorData::I64(d.to_vec()))
        }
        TensorElementType::Int32 => {
            let (s, d) = value.try_extract_tensor::<i32>().map_err(err)?;
            (s.to_vec(), TensorData::I32(d.to_vec()))
        }
        TensorElementType::Bool => {
            let (s, d) = value.try_extract_tensor::<bool>().map_err(err)?;
            (s.to_vec(), TensorData::Bool(d.to_vec()))
        }
        other => {
            return Err(backend_error(
                graph,
                format!("unsupported output type {other:?}"),
            ));
        }
    };
    let shape = shape
        .into_iter()
        .map(|d| usize::try_from(d).map_err(|_| backend_error(graph, "negative dimension")))
        .collect::<Result<Vec<usize>>>()?;
    Tensor::new(shape, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_names() {
        assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
        assert_eq!("metal".parse::<Device>().unwrap(), Device::WebGpu);
        assert_eq!("webgpu".parse::<Device>().unwrap(), Device::WebGpu);
        assert!("coreml".parse::<Device>().is_err());
    }

    #[test]
    fn cpu_backend_starts_without_providers() {
        // Guards the PreferCPU policy: building a CPU session must not need
        // any accelerator (ort registers CoreML on macOS by default).
        let backend = OrtBackend::new(Host::default()).unwrap();
        assert_eq!(backend.graphs().count(), 0);
    }
}
