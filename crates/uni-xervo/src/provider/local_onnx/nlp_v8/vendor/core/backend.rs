// SPDX-License-Identifier: Apache-2.0
//! The backend trait: how the core runs a model graph.
//!
//! Native bindings implement it over ONNX Runtime (`kniv-ort`); tests use a
//! fake that replays recorded tensors. The browser does not implement it: it
//! drives [`crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::Driver`] directly and awaits each call.

use crate::provider::local_onnx::nlp_v8::vendor::core::error::Result;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::NamedTensors;

/// Runs model graphs by name.
///
/// Graphs exported with a batch dimension take several windows per call; the
/// core plans batched calls only when the manifest says a graph supports it,
/// and otherwise issues one call per window.
pub trait Backend: Send + Sync {
    /// Runs one graph and returns its outputs by name.
    fn run(&self, graph: &str, inputs: &NamedTensors) -> Result<NamedTensors>;

    /// Runs independent calls. The default runs them one by one; a backend
    /// may run them concurrently. Results are in the order of `calls`.
    fn run_many(&self, calls: &[(&str, &NamedTensors)]) -> Vec<Result<NamedTensors>> {
        calls
            .iter()
            .map(|(graph, inputs)| self.run(graph, inputs))
            .collect()
    }
}
