//! Provider implementations for local and remote model backends.
//!
//! Each sub-module is gated behind a Cargo feature flag (e.g. `provider-candle`,
//! `provider-openai`). Only providers whose features are enabled will be compiled.
//!
//! ## Local providers
//!
//! | Module | Feature | Engine |
//! |--------|---------|--------|
//! | `candle` | `provider-candle` | [Candle](https://github.com/huggingface/candle) |
//! | `local_onnx` | `provider-onnx` | [ONNX Runtime](https://onnxruntime.ai/) — embeddings, cross-encoder rerank, and raw tensor execution |
//!
//! ## Remote providers
//!
//! | Module | Feature | API |
//! |--------|---------|-----|
//! | `openai` | `provider-openai` | OpenAI |
//! | `gemini` | `provider-gemini` | Google Gemini |
//! | `vertexai` | `provider-vertexai` | Google Vertex AI |
//! | `mistral` | `provider-mistral` | Mistral AI |
//! | `anthropic` | `provider-anthropic` | Anthropic |
//! | `voyageai` | `provider-voyageai` | Voyage AI |
//! | `cohere` | `provider-cohere` | Cohere |
//! | `azure_openai` | `provider-azure-openai` | Azure OpenAI |
//! | `llamacpp` | `provider-llamacpp` | llama.cpp `llama-server` (embeddings, multimodal embeddings, generation, rerank, document extraction) |

#[cfg(feature = "provider-candle")]
pub mod candle;

#[cfg(any(
    feature = "provider-openai",
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-mistral",
    feature = "provider-anthropic",
    feature = "provider-voyageai",
    feature = "provider-cohere",
    feature = "provider-azure-openai",
    feature = "provider-llamacpp",
))]
pub(crate) mod remote_common;

// The stub serves `verify_tests`, which needs every remote provider.
#[cfg(all(
    test,
    feature = "provider-openai",
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-mistral",
    feature = "provider-anthropic",
    feature = "provider-voyageai",
    feature = "provider-cohere",
    feature = "provider-azure-openai",
    feature = "provider-llamacpp",
))]
pub(crate) mod stub_http;

#[cfg(all(
    test,
    feature = "provider-openai",
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-mistral",
    feature = "provider-anthropic",
    feature = "provider-voyageai",
    feature = "provider-cohere",
    feature = "provider-azure-openai",
    feature = "provider-llamacpp",
))]
mod verify_tests;

#[cfg(feature = "provider-openai")]
pub mod openai;

#[cfg(feature = "provider-gemini")]
pub mod gemini;

#[cfg(feature = "provider-vertexai")]
pub mod vertexai;

#[cfg(any(feature = "provider-onnx", feature = "provider-onnx-dynamic"))]
pub(crate) mod onnx_ep;

#[cfg(any(feature = "provider-onnx", feature = "provider-onnx-dynamic"))]
pub mod local_onnx;

#[cfg(feature = "provider-mistral")]
pub mod mistral;

#[cfg(feature = "provider-anthropic")]
pub mod anthropic;

#[cfg(feature = "provider-voyageai")]
pub mod voyageai;

#[cfg(feature = "provider-cohere")]
pub mod cohere;

#[cfg(feature = "provider-azure-openai")]
pub mod azure_openai;

#[cfg(feature = "provider-llamacpp")]
pub mod llamacpp;

#[cfg(feature = "provider-whisper-cpp")]
pub mod local_whisper_cpp;

// Re-exports (same order as module declarations above).
#[cfg(feature = "provider-candle")]
pub use candle::LocalCandleProvider;

#[cfg(feature = "provider-openai")]
pub use openai::RemoteOpenAIProvider;

#[cfg(feature = "provider-gemini")]
pub use gemini::RemoteGeminiProvider;

#[cfg(feature = "provider-vertexai")]
pub use vertexai::RemoteVertexAIProvider;

#[cfg(any(feature = "provider-onnx", feature = "provider-onnx-dynamic"))]
pub use local_onnx::LocalOnnxProvider;

#[cfg(feature = "provider-mistral")]
pub use mistral::RemoteMistralProvider;

#[cfg(feature = "provider-anthropic")]
pub use anthropic::RemoteAnthropicProvider;

#[cfg(feature = "provider-voyageai")]
pub use voyageai::RemoteVoyageAIProvider;

#[cfg(feature = "provider-cohere")]
pub use cohere::RemoteCohereProvider;

#[cfg(feature = "provider-azure-openai")]
pub use azure_openai::RemoteAzureOpenAIProvider;

#[cfg(feature = "provider-llamacpp")]
pub use llamacpp::RemoteLlamaCppProvider;

#[cfg(feature = "provider-whisper-cpp")]
pub use local_whisper_cpp::LocalWhisperCppProvider;
