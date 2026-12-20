// SPDX-License-Identifier: Apache-2.0
//! Error type shared by every module of the core.

use crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::CallId;

/// Result alias used throughout `kniv-core`.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Everything that can go wrong in the core.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A graph run failed in the backend.
    #[error("graph `{graph}` failed: {message}")]
    Backend {
        /// Graph name, as in the manifest.
        graph: String,
        /// Backend error message.
        message: String,
    },
    /// The manifest is missing, malformed or does not meet the contract.
    #[error("manifest: {0}")]
    Manifest(String),
    /// A tensor has the wrong dtype, shape or element count.
    #[error("tensor: {0}")]
    Tensor(String),
    /// The caller passed invalid input (text, schema, options).
    #[error("invalid input: {0}")]
    Input(String),
    /// A result was supplied for a graph call the pipeline is not waiting on.
    #[error("no pending graph call with id {0:?}")]
    UnknownCall(CallId),
    /// The pipeline is waiting but has issued no graph call; a bug in the core.
    #[error("pipeline stalled with no pending graph call")]
    Stalled,
    /// The pipeline was polled after it finished.
    #[error("pipeline already finished")]
    Finished,
    /// A domain pack was refused.
    #[error("pack: {0}")]
    Pack(#[from] crate::provider::local_onnx::nlp_v8::vendor::core::pack::PackError),
}
