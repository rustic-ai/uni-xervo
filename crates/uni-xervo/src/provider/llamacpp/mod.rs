//! Remote provider for a llama.cpp [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server).
//!
//! `llama-server` speaks a near-complete OpenAI-compatible API over one loaded
//! model, plus a handful of native endpoints of its own. This module is the
//! provider shell: the option plumbing every task shares, the HTTP seam, and
//! the error classifier. Each task lives in its own sibling module:
//!
//! | task | module | endpoint |
//! |------|--------|----------|
//! | [`ModelTask::Embed`] | [`embed`] | `POST /v1/embeddings` + native `/tokenize` |
//! | [`ModelTask::EmbedMultimodal`] | [`embed_multimodal`] | `POST /v1/embeddings` with typed content parts |
//! | [`ModelTask::Generate`] | [`chat`] | `POST /v1/chat/completions` |
//! | [`ModelTask::Rerank`] | [`rerank`] | `POST /v1/rerank` |
//! | [`ModelTask::DocumentExtract`] | [`docs`] | `POST /v1/chat/completions` |
//!
//! # Shared options
//!
//! | key | type | required | meaning |
//! |-----|------|----------|---------|
//! | `base_url` | string | yes | OpenAI-compatible root including `/v1`, e.g. `http://127.0.0.1:8080/v1` |
//! | `api_key_env` | string | no | env var holding a bearer token; omit when the server runs without `--api-key` |
//! | `request_timeout_secs` | integer > 0 | no | per-HTTP-request timeout, default 60 |
//!
//! Per-task options are documented on the module that reads them.
//!
//! # Input length
//!
//! `llama-server` never silently truncates. A prompt that does not fit the
//! physical batch (`--ubatch-size`) or one slot's share of the context window
//! (`--ctx-size` divided by `--parallel`) is rejected with an HTTP error, which
//! [`map_llamacpp_status`] turns into a non-retryable
//! [`RuntimeError::InferenceError`] naming the remedy.
//!
//! # Errors, retries and the circuit breaker
//!
//! Every task follows one rule, applied by [`call_through_breaker`]: an error
//! counts against the circuit breaker exactly when it is retryable.
//!
//! | outcome | error | retried | counted |
//! |---------|-------|---------|---------|
//! | timeout, HTTP 408 | [`RuntimeError::Timeout`] | yes | yes |
//! | connection refused or reset | [`RuntimeError::Unavailable`] | yes | yes |
//! | HTTP 429 | [`RuntimeError::RateLimited`] | yes | yes |
//! | other 5xx | [`RuntimeError::Unavailable`] | yes | yes |
//! | input too long, media the server cannot use (any status, matched by message) | [`RuntimeError::InferenceError`] with the server's message | no | no |
//! | HTTP 401, 403 | [`RuntimeError::Unauthorized`] | no | no |
//! | any other 4xx, including 413 | [`RuntimeError::ApiError`] with the server's message | no | no |
//!
//! The deterministic 5xx bodies are "too large to process", "is not
//! supported" (media sent to a server without `--mmproj`, or an endpoint the
//! server was not started for), "Failed to load image or audio file" and
//! "Failed to download image" (a media URL that answers 404, image or video).
//! The same request fails the same way every time, so retrying them, or
//! letting them open the breaker for valid requests, would only hide the
//! cause.

mod chat;
mod docs;
mod embed;
mod embed_multimodal;
mod rerank;

pub use chat::LlamaCppGeneratorModel;
pub use docs::LlamaCppDocumentExtractor;
pub use embed::LlamaCppEmbeddingModel;
pub use embed_multimodal::LlamaCppMultimodalEmbeddingModel;
pub use rerank::LlamaCppRerankerModel;

use crate::api::{ModelAliasSpec, ModelTask};
use crate::error::{Result, RuntimeError};
use crate::provider::remote_common::RemoteProviderBase;
use crate::traits::{
    DocumentExtractionModel, EmbeddingModel, GeneratorModel, LoadedModelHandle, ModelProvider,
    MultimodalEmbeddingModel, ProviderCapabilities, ProviderHealth, RerankerModel,
};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

/// Provider id used in [`ModelAliasSpec::provider_id`].
pub const PROVIDER_ID: &str = "remote/llamacpp";

/// Default per-request HTTP timeout when `request_timeout_secs` is unset.
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 60;

/// Smallest meaningful `max_input_tokens`: two special tokens plus one
/// content token.
pub const MIN_MAX_INPUT_TOKENS: usize = 3;

/// Remote provider for a llama.cpp `llama-server`.
pub struct RemoteLlamaCppProvider {
    base: RemoteProviderBase,
}

impl Default for RemoteLlamaCppProvider {
    fn default() -> Self {
        Self {
            base: RemoteProviderBase::new(),
        }
    }
}

impl RemoteLlamaCppProvider {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn insert_test_breaker(&self, key: crate::api::ModelRuntimeKey, age: Duration) {
        self.base.insert_test_breaker(key, age);
    }

    #[cfg(test)]
    fn breaker_count(&self) -> usize {
        self.base.breaker_count()
    }

    #[cfg(test)]
    fn force_cleanup_now_for_test(&self) {
        self.base.force_cleanup_now_for_test();
    }
}

#[async_trait]
impl ModelProvider for RemoteLlamaCppProvider {
    fn provider_id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            supported_tasks: vec![
                ModelTask::Embed,
                ModelTask::Generate,
                ModelTask::Rerank,
                ModelTask::DocumentExtract,
                ModelTask::EmbedMultimodal,
            ],
        }
    }

    async fn load(&self, spec: &ModelAliasSpec) -> Result<LoadedModelHandle> {
        match spec.task {
            ModelTask::Embed => {
                let model = embed::LlamaCppEmbeddingModel::new(
                    self.base.client.clone(),
                    self.base.circuit_breaker_for(spec),
                    spec.model_id.clone(),
                    embed::EmbedConfig::from_options(&spec.options)?,
                );
                let handle: Arc<dyn EmbeddingModel> = Arc::new(model);
                Ok(Arc::new(handle) as LoadedModelHandle)
            }
            ModelTask::EmbedMultimodal => {
                let model = embed_multimodal::LlamaCppMultimodalEmbeddingModel::new(
                    self.base.client.clone(),
                    self.base.circuit_breaker_for(spec),
                    spec.model_id.clone(),
                    spec.alias.clone(),
                    embed_multimodal::EmbedMultimodalConfig::from_options(&spec.options)?,
                );
                let handle: Arc<dyn MultimodalEmbeddingModel> = Arc::new(model);
                Ok(Arc::new(handle) as LoadedModelHandle)
            }
            ModelTask::Generate => {
                let model = chat::LlamaCppGeneratorModel::new(
                    self.base.client.clone(),
                    self.base.circuit_breaker_for(spec),
                    spec.model_id.clone(),
                    chat::ChatConfig::from_options(&spec.options)?,
                );
                let handle: Arc<dyn GeneratorModel> = Arc::new(model);
                Ok(Arc::new(handle) as LoadedModelHandle)
            }
            ModelTask::Rerank => {
                let model = rerank::LlamaCppRerankerModel::new(
                    self.base.client.clone(),
                    self.base.circuit_breaker_for(spec),
                    spec.model_id.clone(),
                    rerank::RerankConfig::from_options(&spec.options)?,
                );
                let handle: Arc<dyn RerankerModel> = Arc::new(model);
                Ok(Arc::new(handle) as LoadedModelHandle)
            }
            ModelTask::DocumentExtract => {
                let model = docs::LlamaCppDocumentExtractor::new(
                    self.base.client.clone(),
                    self.base.circuit_breaker_for(spec),
                    spec.model_id.clone(),
                    docs::DocsConfig::from_options(&spec.options)?,
                );
                let handle: Arc<dyn DocumentExtractionModel> = Arc::new(model);
                Ok(Arc::new(handle) as LoadedModelHandle)
            }
            other => Err(RuntimeError::CapabilityMismatch(format!(
                "llama.cpp provider does not support task {:?}",
                other
            ))),
        }
    }

    async fn health(&self) -> ProviderHealth {
        ProviderHealth::Healthy
    }

    async fn verify(
        &self,
        spec: &ModelAliasSpec,
    ) -> std::result::Result<crate::inspect::VerifyOutcome, crate::inspect::VerifyFailure> {
        use crate::inspect::{VerifyErrorKind, VerifyFailure};
        use crate::provider::remote_common::{missing_credential, verify_send};
        let Some(base) = spec
            .options
            .get("base_url")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
        else {
            return Err(VerifyFailure::new(
                VerifyErrorKind::Config,
                "option 'base_url' is not set",
            ));
        };
        // `/health` is unauthenticated and answers 503 until the model has
        // loaded, so it says whether the server can serve.
        let health = format!("{}/health", resolve_tokenizer_base_url(base));
        verify_send(
            self.base.client.get(&health),
            &crate::inspect::redact_url(&health),
        )
        .await
        .map_err(|f| match f.kind {
            VerifyErrorKind::Unavailable => VerifyFailure::new(
                VerifyErrorKind::Unavailable,
                format!("{} (llama-server may still be loading its model)", f.detail),
            ),
            _ => f,
        })?;
        // The key is checked only when the alias has one: llama-server runs
        // without --api-key by default.
        let Some(env) = spec.options.get("api_key_env").and_then(|v| v.as_str()) else {
            return Ok(crate::inspect::VerifyOutcome::Verified);
        };
        let key = std::env::var(env).map_err(|_| missing_credential(env))?;
        // Recent llama-server exempts `/models` and `/health` from
        // --api-key, so check the key on `/tokenize`, which it guards; an
        // empty string tokenizes to nothing.
        let tokenize = format!("{}/tokenize", resolve_tokenizer_base_url(base));
        verify_send(
            self.base
                .client
                .post(&tokenize)
                .bearer_auth(key)
                .json(&serde_json::json!({ "content": "" })),
            &crate::inspect::redact_url(&tokenize),
        )
        .await
    }

    fn describe(&self, spec: &ModelAliasSpec) -> crate::inspect::ProviderDescription {
        let mut description = crate::inspect::ProviderDescription::new();
        if let Some(base) = spec.options.get("base_url").and_then(|v| v.as_str()) {
            description = description.with_endpoint(base.trim().trim_end_matches('/'));
        }
        // llama-server takes a key only when started with --api-key.
        if let Some(env) = spec.options.get("api_key_env").and_then(|v| v.as_str()) {
            description = description.with_credential_env(env);
        }
        description
    }
}

// ---------------------------------------------------------------------------
// Shared configuration
// ---------------------------------------------------------------------------

/// The part of an alias's `options` that every task reads.
#[derive(Debug, Clone)]
pub(crate) struct LlamaCppCommon {
    /// OpenAI-compatible root including `/v1`, no trailing slash.
    pub base_url: String,
    /// Bearer token, if `api_key_env` was configured.
    pub api_key: Option<String>,
    /// Per-HTTP-request timeout.
    pub request_timeout: Duration,
}

/// Build the "option is required" error for `key`.
pub(crate) fn required_option(key: &str) -> RuntimeError {
    RuntimeError::Config(format!(
        "Option '{}' for provider '{}' is required",
        key, PROVIDER_ID
    ))
}

impl LlamaCppCommon {
    /// Parse the options every task shares. The catalog validator already
    /// enforces the same rules, but `ModelProvider::load` is public, so this
    /// is defensive.
    pub(crate) fn from_options(options: &Value) -> Result<Self> {
        let base_url = options
            .get("base_url")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| required_option("base_url"))?;

        let api_key = match options.get("api_key_env").and_then(|v| v.as_str()) {
            None => None,
            Some(env_name) => Some(
                std::env::var(env_name)
                    .map_err(|_| RuntimeError::Config(format!("{} env var not set", env_name)))?,
            ),
        };

        let request_timeout = Duration::from_secs(
            options
                .get("request_timeout_secs")
                .and_then(|v| v.as_u64())
                .filter(|s| *s > 0)
                .unwrap_or(DEFAULT_REQUEST_TIMEOUT_SECS),
        );

        Ok(Self {
            base_url,
            api_key,
            request_timeout,
        })
    }
}

/// Derive the server root for native (non-`/v1`) endpoints from an
/// OpenAI-style `base_url`: strip trailing slashes, then exactly one trailing
/// `/v1` path segment.
///
/// ```text
/// http://h:8080/v1      -> http://h:8080
/// http://h:8080/v1/     -> http://h:8080
/// http://h:8080/api/v1  -> http://h:8080/api
/// http://h:8080         -> http://h:8080   (unchanged)
/// http://h:8080/v10     -> http://h:8080/v10 (unchanged)
/// ```
pub(crate) fn resolve_tokenizer_base_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    match trimmed.strip_suffix("/v1") {
        Some(root) if !root.is_empty() => root.to_string(),
        _ => trimmed.to_string(),
    }
}

// ---------------------------------------------------------------------------
// HTTP seam
// ---------------------------------------------------------------------------

/// Attach the bearer token when one is configured.
fn apply_auth(common: &LlamaCppCommon, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    match &common.api_key {
        Some(key) => req.header("Authorization", format!("Bearer {}", key)),
        None => req,
    }
}

/// POST JSON to `url`, apply timeout and auth, and map non-2xx responses.
///
/// `token_budget` is the alias's configured input budget when the task has one
/// (embedding's `max_input_tokens`); it only shapes the advice in an
/// input-too-long error. Tasks with no such option pass `None`.
pub(crate) async fn post_json(
    client: &Client,
    common: &LlamaCppCommon,
    url: String,
    payload: &Value,
    token_budget: Option<usize>,
) -> Result<Value> {
    let response = apply_auth(common, client.post(url))
        .timeout(common.request_timeout)
        .json(payload)
        .send()
        .await
        .map_err(map_reqwest_error)?;

    let status = response.status().as_u16();
    let text = response.text().await.map_err(map_reqwest_error)?;
    if !(200..300).contains(&status) {
        return Err(map_llamacpp_status(status, &text, token_budget));
    }
    serde_json::from_str(&text)
        .map_err(|e| RuntimeError::ApiError(format!("llama.cpp returned malformed JSON: {}", e)))
}

// ---------------------------------------------------------------------------
// Error mapping (pure)
// ---------------------------------------------------------------------------

/// Classification of a llama.cpp error body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LlamaCppErrorKind {
    /// Prompt longer than the physical batch (`--ubatch-size`); HTTP 500
    /// "input (N tokens) is too large to process" on build 13368.
    InputTooLarge,
    /// Prompt longer than one slot's context (`--ctx-size` / `--parallel`);
    /// HTTP 400 `exceed_context_size_error` "input (N tokens) is larger than
    /// the max context size (M tokens)" on build 13368. Older builds used the
    /// type `exceed_context_size` and the text "exceeds the available context
    /// size".
    ExceedsContext,
    /// The endpoint exists but this server process was not started with the
    /// flag that enables it — `/rerank` without `--reranking`, for instance.
    /// HTTP 501 in current builds. Also an image, audio or video part sent to
    /// a server started without `--mmproj`, which current builds answer with
    /// HTTP 500 "image input is not supported".
    NotSupported,
    /// A media part the server could not load: bytes it cannot decode (HTTP
    /// 500 "Failed to load image or audio file") or a media URL it could not
    /// download (HTTP 500 "Failed to download image", for images and video
    /// alike). The same input fails every time.
    MediaRejected,
    /// Anything else.
    Other,
}

const ERROR_SNIPPET_MAX_CHARS: usize = 200;

/// Parse `{"error":{"code","message","type"}}` leniently and classify it.
/// Returns the kind plus a human-readable message (or a truncated raw snippet
/// when the body is not that shape).
pub(crate) fn classify_error_body(body: &str) -> (LlamaCppErrorKind, String) {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let err_obj = parsed.as_ref().and_then(|v| v.get("error"));
    let message = err_obj
        .and_then(|e| e.get("message"))
        .and_then(|m| m.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| body.chars().take(ERROR_SNIPPET_MAX_CHARS).collect());
    let err_type = err_obj
        .and_then(|e| e.get("type"))
        .and_then(|t| t.as_str())
        .unwrap_or("");

    let lower = message.to_ascii_lowercase();
    let kind = if lower.contains("too large to process") {
        LlamaCppErrorKind::InputTooLarge
    } else if err_type.starts_with("exceed_context_size")
        || lower.contains("larger than the max context size")
        || lower.contains("exceeds the available context size")
    {
        LlamaCppErrorKind::ExceedsContext
    } else if err_type == "not_supported_error"
        || lower.contains("does not support")
        || lower.contains("is not supported")
    {
        LlamaCppErrorKind::NotSupported
    } else if lower.contains("failed to load image or audio")
        || lower.contains("failed to download")
    {
        LlamaCppErrorKind::MediaRejected
    } else {
        LlamaCppErrorKind::Other
    };
    (kind, message)
}

/// Map a non-2xx llama.cpp response to a [`RuntimeError`].
///
/// Deterministic rejections become [`RuntimeError::InferenceError`] carrying
/// the server's message, whatever HTTP status the server chose — not
/// retryable and not counted against the circuit breaker:
///
/// - **Input size**: the input is longer than `--ubatch-size` or than one
///   slot's context (`--ctx-size` / `--parallel`). `token_budget` names the
///   offending option when the task has one; without it the advice can only
///   point at the server's own flags.
/// - **Not supported**: the route exists but the process was started without
///   the flag that activates it, or a media part reached a server without
///   `--mmproj`. The message already names the flag, so it is kept verbatim.
/// - **Media rejected**: media bytes the server cannot decode, or a media URL
///   it could not download.
///
/// Everything else maps by status: 408 → [`RuntimeError::Timeout`], 429 →
/// [`RuntimeError::RateLimited`], 401/403 → [`RuntimeError::Unauthorized`],
/// other 5xx → [`RuntimeError::Unavailable`], and any other 4xx →
/// [`RuntimeError::ApiError`] with the server's message. A 413 names the
/// remedies, since llama-server itself sets no body-size limit.
pub(crate) fn map_llamacpp_status(
    status: u16,
    body: &str,
    token_budget: Option<usize>,
) -> RuntimeError {
    let (kind, message) = classify_error_body(body);
    match kind {
        LlamaCppErrorKind::InputTooLarge | LlamaCppErrorKind::ExceedsContext => {
            match token_budget {
                Some(max_input_tokens) => RuntimeError::InferenceError(format!(
                    "llama.cpp server rejected the input length ({}); max_input_tokens={} is \
                     larger than the server allows — lower max_input_tokens, or start \
                     llama-server so that both --ubatch-size and --ctx-size divided by \
                     --parallel are at least that many tokens",
                    message, max_input_tokens
                )),
                None => RuntimeError::InferenceError(format!(
                    "llama.cpp server rejected the input length ({}); the request does not fit \
                     the server's limits — send less input, or start llama-server with a larger \
                     --ubatch-size and a larger --ctx-size per slot (--ctx-size divided by \
                     --parallel)",
                    message
                )),
            }
        }
        LlamaCppErrorKind::NotSupported => RuntimeError::InferenceError(format!(
            "llama.cpp server rejected the request: {}",
            message
        )),
        LlamaCppErrorKind::MediaRejected => RuntimeError::InferenceError(format!(
            "llama.cpp server could not load a media input: {}",
            message
        )),
        LlamaCppErrorKind::Other => match status {
            408 => RuntimeError::Timeout,
            429 => RuntimeError::RateLimited,
            401 | 403 => RuntimeError::Unauthorized,
            413 => RuntimeError::ApiError(format!(
                "llama.cpp request body too large (HTTP 413: {}); lower max_batch_inputs or \
                 send smaller media, or raise the body-size limit of the proxy in front of \
                 llama-server",
                message
            )),
            500..=599 => RuntimeError::Unavailable,
            _ => RuntimeError::ApiError(format!("llama.cpp API error: {}: {}", status, message)),
        },
    }
}

/// Map a reqwest transport error. A timeout stays [`RuntimeError::Timeout`];
/// a refused, reset or dropped connection is [`RuntimeError::Unavailable`] —
/// the server is down or restarting, which a retry can outlast. Anything else
/// (a malformed URL, for instance) is a non-retryable
/// [`RuntimeError::ApiError`].
fn map_reqwest_error(e: reqwest::Error) -> RuntimeError {
    if e.is_timeout() {
        RuntimeError::Timeout
    } else if e.is_connect() || e.is_request() {
        RuntimeError::Unavailable
    } else {
        RuntimeError::ApiError(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Breaker and retry rule (shared by every task)
// ---------------------------------------------------------------------------

/// `true` when `e` counts against the circuit breaker: exactly the retryable
/// errors ([`RuntimeError::Timeout`], [`RuntimeError::Unavailable`],
/// [`RuntimeError::RateLimited`]). Deterministic rejections — every other
/// 4xx, recognised deterministic 5xx bodies, malformed responses — say
/// nothing about the server's health, so they must not open the breaker for
/// the valid requests that follow.
pub(crate) fn counts_against_breaker(e: &RuntimeError) -> bool {
    matches!(
        e,
        RuntimeError::Timeout | RuntimeError::Unavailable | RuntimeError::RateLimited
    )
}

/// Run one unit of work through `cb` under the shared rule
/// ([`counts_against_breaker`]). An error that does not count is returned
/// from the breaker closure as `Ok(Err(..))`, so the breaker records a
/// success, and is flattened here.
pub(crate) async fn call_through_breaker<F, Fut, T>(
    cb: &crate::reliability::CircuitBreakerWrapper,
    f: F,
) -> Result<T>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    cb.call(move || async move {
        match f().await {
            Err(e) if !counts_against_breaker(&e) => Ok(Err(e)),
            other => other.map(Ok),
        }
    })
    .await?
}

/// Add which inputs a failing chunk covered to an error that carries a
/// message: "inputs `start`..`end` of `total`" (zero-based, end exclusive).
/// Errors without a message (`Timeout`, `Unavailable`, …) are returned
/// unchanged, so their kind and retryability never change.
pub(crate) fn with_chunk_context(
    e: RuntimeError,
    start: usize,
    end: usize,
    total: usize,
) -> RuntimeError {
    let context = |m: String| format!("{} (inputs {}..{} of {})", m, start, end, total);
    match e {
        RuntimeError::ApiError(m) => RuntimeError::ApiError(context(m)),
        RuntimeError::InferenceError(m) => RuntimeError::InferenceError(context(m)),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Tests (no HTTP)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ModelRuntimeKey;
    use serde_json::json;

    static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn options() -> Value {
        json!({
            "base_url": "http://127.0.0.1:8080/v1",
            "max_input_tokens": 512,
            "embedding_dimensions": 384
        })
    }

    fn spec(alias: &str, task: ModelTask, model_id: &str, options: Value) -> ModelAliasSpec {
        ModelAliasSpec {
            alias: alias.to_string(),
            task,
            provider_id: PROVIDER_ID.to_string(),
            model_id: model_id.to_string(),
            revision: None,
            warmup: crate::api::WarmupPolicy::Lazy,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options,
        }
    }

    // --- provider / breaker -------------------------------------------------

    #[tokio::test]
    async fn provider_id_and_capabilities() {
        let p = RemoteLlamaCppProvider::new();
        assert_eq!(p.provider_id(), "remote/llamacpp");
        assert_eq!(
            p.capabilities().supported_tasks,
            vec![
                ModelTask::Embed,
                ModelTask::Generate,
                ModelTask::Rerank,
                ModelTask::DocumentExtract,
                ModelTask::EmbedMultimodal
            ]
        );
        assert!(matches!(p.health().await, ProviderHealth::Healthy));
    }

    #[tokio::test]
    async fn load_rejects_unsupported_tasks() {
        let p = RemoteLlamaCppProvider::new();
        for task in [ModelTask::Raw, ModelTask::EmbedImage] {
            let err = p
                .load(&spec("x/y", task, "bge", options()))
                .await
                .expect_err("must fail");
            assert!(
                matches!(err, RuntimeError::CapabilityMismatch(_)),
                "{err:?}"
            );
        }
    }

    #[tokio::test]
    async fn load_exposes_configured_dimensions_and_model_id() {
        let p = RemoteLlamaCppProvider::new();
        let handle = p
            .load(&spec("embed/a", ModelTask::Embed, "bge-small", options()))
            .await
            .unwrap();
        let model = handle.downcast_ref::<Arc<dyn EmbeddingModel>>().unwrap();
        assert_eq!(model.dimensions(), 384);
        assert_eq!(model.model_id(), "bge-small");
    }

    #[tokio::test]
    async fn load_generate_yields_a_generator_handle() {
        let p = RemoteLlamaCppProvider::new();
        // Generation needs no embed-only options.
        let handle = p
            .load(&spec(
                "gen/a",
                ModelTask::Generate,
                "smolvlm",
                json!({ "base_url": "http://127.0.0.1:8080/v1" }),
            ))
            .await
            .unwrap();
        let model = handle.downcast_ref::<Arc<dyn GeneratorModel>>().unwrap();
        assert_eq!(model.model_id(), "smolvlm");
    }

    #[tokio::test]
    async fn load_embed_multimodal_yields_a_multimodal_embedder_handle() {
        use crate::traits::Modality;
        let p = RemoteLlamaCppProvider::new();
        let handle = p
            .load(&spec(
                "embed-mm/eg2",
                ModelTask::EmbedMultimodal,
                "embeddinggemma-2",
                json!({
                    "base_url": "http://127.0.0.1:8081/v1",
                    "embedding_dimensions": 768,
                    "output_dimensions": 256,
                    "modalities": ["text", "image"]
                }),
            ))
            .await
            .unwrap();
        let model = handle
            .downcast_ref::<Arc<dyn MultimodalEmbeddingModel>>()
            .unwrap();
        assert_eq!(model.model_id(), "embeddinggemma-2");
        assert_eq!(model.dimensions(), 256);
        assert_eq!(
            model.supported_modalities(),
            &[Modality::Text, Modality::Image]
        );

        // Missing width fails at load too.
        let err = p
            .load(&spec(
                "embed-mm/eg2",
                ModelTask::EmbedMultimodal,
                "embeddinggemma-2",
                json!({ "base_url": "http://127.0.0.1:8081/v1" }),
            ))
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("embedding_dimensions"), "{err}");
    }

    #[tokio::test]
    async fn load_rerank_yields_a_reranker_handle() {
        let p = RemoteLlamaCppProvider::new();
        // Reranking needs no embed-only options either.
        let handle = p
            .load(&spec(
                "rerank/a",
                ModelTask::Rerank,
                "jina-reranker-v1-tiny-en",
                json!({ "base_url": "http://127.0.0.1:8080/v1" }),
            ))
            .await
            .unwrap();
        let model = handle.downcast_ref::<Arc<dyn RerankerModel>>().unwrap();
        assert_eq!(model.model_id(), "jina-reranker-v1-tiny-en");
    }

    #[tokio::test]
    async fn load_document_extract_yields_an_extractor_handle() {
        let p = RemoteLlamaCppProvider::new();
        let handle = p
            .load(&spec(
                "docs/a",
                ModelTask::DocumentExtract,
                "olmocr-2",
                json!({ "base_url": "http://127.0.0.1:8080/v1", "style": "olmocr" }),
            ))
            .await
            .unwrap();
        let model = handle
            .downcast_ref::<Arc<dyn DocumentExtractionModel>>()
            .unwrap();
        assert_eq!(model.model_id(), "olmocr-2");
    }

    #[tokio::test]
    async fn breaker_reused_for_same_runtime_key() {
        let p = RemoteLlamaCppProvider::new();
        let _ = p
            .load(&spec("embed/a", ModelTask::Embed, "bge", options()))
            .await
            .unwrap();
        let _ = p
            .load(&spec("embed/b", ModelTask::Embed, "bge", options()))
            .await
            .unwrap();
        assert_eq!(p.breaker_count(), 1);
    }

    #[tokio::test]
    async fn breaker_isolated_by_model() {
        let p = RemoteLlamaCppProvider::new();
        let _ = p
            .load(&spec("embed/a", ModelTask::Embed, "bge", options()))
            .await
            .unwrap();
        let _ = p
            .load(&spec("embed/b", ModelTask::Embed, "nomic", options()))
            .await
            .unwrap();
        assert_eq!(p.breaker_count(), 2);
    }

    #[tokio::test]
    async fn breaker_cleanup_evicts_stale_entries() {
        let p = RemoteLlamaCppProvider::new();
        let stale = spec("embed/stale", ModelTask::Embed, "old", options());
        let fresh = spec("embed/fresh", ModelTask::Embed, "new", options());
        p.insert_test_breaker(
            ModelRuntimeKey::new(&stale),
            RemoteProviderBase::BREAKER_TTL + Duration::from_secs(5),
        );
        p.insert_test_breaker(ModelRuntimeKey::new(&fresh), Duration::from_secs(1));
        assert_eq!(p.breaker_count(), 2);
        p.force_cleanup_now_for_test();
        let _ = p.load(&fresh).await.unwrap();
        assert_eq!(p.breaker_count(), 1);
    }

    // --- shared config ------------------------------------------------------

    #[test]
    fn common_config_happy_path_and_defaults() {
        let cfg = LlamaCppCommon::from_options(&options()).unwrap();
        assert_eq!(cfg.base_url, "http://127.0.0.1:8080/v1");
        assert!(cfg.api_key.is_none());
        assert_eq!(
            cfg.request_timeout,
            Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS)
        );
    }

    #[test]
    fn common_config_strips_trailing_slash_and_honours_timeout() {
        let cfg = LlamaCppCommon::from_options(&json!({
            "base_url": "http://h:1/v1/",
            "request_timeout_secs": 7
        }))
        .unwrap();
        assert_eq!(cfg.base_url, "http://h:1/v1");
        assert_eq!(cfg.request_timeout, Duration::from_secs(7));
    }

    #[test]
    fn common_config_requires_base_url() {
        let err = LlamaCppCommon::from_options(&json!({})).expect_err("must fail");
        match err {
            RuntimeError::Config(msg) => assert!(msg.contains("base_url"), "{msg}"),
            other => panic!("expected Config, got {other:?}"),
        }
        assert!(LlamaCppCommon::from_options(&Value::Null).is_err());

        // A blank or whitespace-only value is as absent as a missing key.
        for blank in ["", "   "] {
            assert!(
                LlamaCppCommon::from_options(&json!({ "base_url": blank })).is_err(),
                "{blank:?} should be rejected"
            );
        }
    }

    #[test]
    fn common_config_ignores_a_zero_timeout_and_falls_back_to_the_default() {
        let cfg = LlamaCppCommon::from_options(&json!({
            "base_url": "http://h:1/v1",
            "request_timeout_secs": 0
        }))
        .unwrap();
        assert_eq!(
            cfg.request_timeout,
            Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS)
        );
    }

    #[tokio::test]
    async fn common_config_api_key_env_present_and_missing() {
        let _lock = ENV_LOCK.lock().await;
        let mut o = options();
        o["api_key_env"] = json!("UNI_XERVO_LLAMACPP_TEST_KEY");

        // SAFETY: protected by ENV_LOCK
        unsafe { std::env::remove_var("UNI_XERVO_LLAMACPP_TEST_KEY") };
        let err = LlamaCppCommon::from_options(&o).err().unwrap();
        assert!(
            err.to_string().contains("UNI_XERVO_LLAMACPP_TEST_KEY"),
            "{err}"
        );

        // SAFETY: protected by ENV_LOCK
        unsafe { std::env::set_var("UNI_XERVO_LLAMACPP_TEST_KEY", "sekrit") };
        let cfg = LlamaCppCommon::from_options(&o).unwrap();
        assert_eq!(cfg.api_key.as_deref(), Some("sekrit"));
        // SAFETY: protected by ENV_LOCK
        unsafe { std::env::remove_var("UNI_XERVO_LLAMACPP_TEST_KEY") };
    }

    #[test]
    fn tokenizer_base_url_derivation() {
        assert_eq!(
            resolve_tokenizer_base_url("http://h:8080/v1"),
            "http://h:8080"
        );
        assert_eq!(
            resolve_tokenizer_base_url("http://h:8080/v1/"),
            "http://h:8080"
        );
        assert_eq!(
            resolve_tokenizer_base_url("http://h:8080/api/v1"),
            "http://h:8080/api"
        );
        assert_eq!(resolve_tokenizer_base_url("http://h:8080"), "http://h:8080");
        assert_eq!(
            resolve_tokenizer_base_url("http://h:8080/v10"),
            "http://h:8080/v10"
        );
        assert_eq!(resolve_tokenizer_base_url("/v1"), "/v1");
    }

    // --- error mapping ------------------------------------------------------

    // Bodies recorded from llama-server build 13368 (Homebrew, macOS arm64)
    // with EmbeddingGemma 2 Q8_0.
    const CTX_OVERFLOW_B13368: &str = r#"{"error":{"code":400,"message":"input (1702 tokens) is larger than the max context size (512 tokens). skipping","type":"exceed_context_size_error","n_prompt_tokens":1702,"n_ctx":512}}"#;
    const TOO_LARGE_B13368: &str = r#"{"error":{"code":500,"message":"input (3002 tokens) is too large to process. increase the physical batch size (current batch size: 2048)","type":"server_error"}}"#;
    const DOWNLOAD_FAILED_B13368: &str =
        r#"{"error":{"code":500,"message":"Failed to download image","type":"server_error"}}"#;
    const PRIVATE_HOST_B13368: &str = r#"{"error":{"code":400,"message":"host is not a public address: 127.0.0.1","type":"invalid_request_error"}}"#;
    const UNRESOLVABLE_B13368: &str = r#"{"error":{"code":400,"message":"cannot resolve host: nonexistent-host.invalid","type":"invalid_request_error"}}"#;
    const UNSUPPORTED_PART_B13368: &str = r#"{"error":{"code":400,"message":"unsupported content[].type","type":"invalid_request_error"}}"#;

    #[test]
    fn classify_error_bodies() {
        let too_large = TOO_LARGE_B13368;
        let (k, m) = classify_error_body(too_large);
        assert_eq!(k, LlamaCppErrorKind::InputTooLarge);
        assert!(m.starts_with("input (3002 tokens) is too large"), "{m}");

        // Recorded from llama-server build 13368 (`-c 1024 --parallel 2`, so
        // 512 tokens per slot).
        let (k, m) = classify_error_body(CTX_OVERFLOW_B13368);
        assert_eq!(k, LlamaCppErrorKind::ExceedsContext);
        assert!(m.contains("larger than the max context size"), "{m}");
        // The message alone is enough, whatever the type says.
        let ctx_msg_only = r#"{"error":{"code":400,"message":"input (1702 tokens) is larger than the max context size (512 tokens). skipping","type":"invalid_request_error"}}"#;
        assert_eq!(
            classify_error_body(ctx_msg_only).0,
            LlamaCppErrorKind::ExceedsContext
        );
        // Older builds: type `exceed_context_size`, text "exceeds the
        // available context size".
        let legacy_type =
            r#"{"error":{"code":400,"message":"whatever","type":"exceed_context_size"}}"#;
        assert_eq!(
            classify_error_body(legacy_type).0,
            LlamaCppErrorKind::ExceedsContext
        );
        let legacy_msg = r#"{"error":{"message":"prompt exceeds the available context size. increase context size"}}"#;
        assert_eq!(
            classify_error_body(legacy_msg).0,
            LlamaCppErrorKind::ExceedsContext
        );

        let (k, m) = classify_error_body("<html>502 bad gateway</html>");
        assert_eq!(k, LlamaCppErrorKind::Other);
        assert_eq!(m, "<html>502 bad gateway</html>");

        let long = "x".repeat(1000);
        assert_eq!(
            classify_error_body(&long).1.chars().count(),
            ERROR_SNIPPET_MAX_CHARS
        );
    }

    #[test]
    fn status_mapping() {
        let too_large = r#"{"error":{"message":"input is too large to process. increase the physical batch size"}}"#;
        let e = map_llamacpp_status(500, too_large, Some(512));
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable());
        assert!(e.to_string().contains("max_input_tokens=512"), "{e}");

        let e = map_llamacpp_status(400, CTX_OVERFLOW_B13368, Some(512));
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable());
        assert!(!counts_against_breaker(&e));
        let msg = e.to_string();
        assert!(msg.contains("max_input_tokens=512"), "{msg}");
        assert!(msg.contains("--parallel"), "{msg}");
        assert!(msg.contains("1702 tokens"), "{msg}");
        let e = map_llamacpp_status(
            400,
            r#"{"error":{"type":"exceed_context_size","message":"x"}}"#,
            Some(512),
        );
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");

        assert!(matches!(
            map_llamacpp_status(408, "", Some(512)),
            RuntimeError::Timeout
        ));

        assert!(matches!(
            map_llamacpp_status(500, "boom", Some(512)),
            RuntimeError::Unavailable
        ));
        assert!(matches!(
            map_llamacpp_status(503, "", Some(512)),
            RuntimeError::Unavailable
        ));
        assert!(matches!(
            map_llamacpp_status(429, "", Some(512)),
            RuntimeError::RateLimited
        ));
        assert!(matches!(
            map_llamacpp_status(401, "", Some(512)),
            RuntimeError::Unauthorized
        ));
        assert!(matches!(
            map_llamacpp_status(403, "", Some(512)),
            RuntimeError::Unauthorized
        ));
        match map_llamacpp_status(404, r#"{"error":{"message":"no route"}}"#, Some(512)) {
            RuntimeError::ApiError(m) => {
                assert!(m.contains("404") && m.contains("no route"), "{m}")
            }
            other => panic!("{other:?}"),
        }
    }

    /// A 501 from an endpoint the server was not started for is permanent:
    /// `Unavailable` would have it retried and would trip the breaker.
    #[test]
    fn an_endpoint_that_is_not_enabled_is_not_retryable() {
        let body = r#"{"error":{"code":501,"message":"This server does not support reranking. Start it with `--reranking`","type":"not_supported_error"}}"#;
        assert_eq!(classify_error_body(body).0, LlamaCppErrorKind::NotSupported);

        let e = map_llamacpp_status(501, body, None);
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable(), "{e:?}");
        // The server's own advice is the useful part, so keep it.
        assert!(e.to_string().contains("--reranking"), "{e}");
    }

    /// Bodies recorded from llama-server build 13368: media sent to a server
    /// without `--mmproj`, and media it cannot decode. Both are permanent, so
    /// neither may be retried or count against the breaker.
    #[test]
    fn media_rejections_are_not_retryable() {
        let no_mmproj = r#"{"error":{"code":500,"message":"image input is not supported - hint: if this is unexpected, you may need to provide the mmproj","type":"server_error"}}"#;
        assert_eq!(
            classify_error_body(no_mmproj).0,
            LlamaCppErrorKind::NotSupported
        );
        let e = map_llamacpp_status(500, no_mmproj, None);
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable(), "{e:?}");
        assert!(e.to_string().contains("mmproj"), "{e}");

        let undecodable = r#"{"error":{"code":500,"message":"Failed to load image or audio file","type":"server_error"}}"#;
        assert_eq!(
            classify_error_body(undecodable).0,
            LlamaCppErrorKind::MediaRejected
        );
        let e = map_llamacpp_status(500, undecodable, None);
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable(), "{e:?}");
    }

    /// A media URL that does not download is a plain 500 on build 13368, for
    /// images and video alike; the server's message must survive.
    #[test]
    fn a_media_download_failure_keeps_the_message_and_is_not_retryable() {
        assert_eq!(
            classify_error_body(DOWNLOAD_FAILED_B13368).0,
            LlamaCppErrorKind::MediaRejected
        );
        let e = map_llamacpp_status(500, DOWNLOAD_FAILED_B13368, None);
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable());
        assert!(!counts_against_breaker(&e));
        assert!(e.to_string().contains("Failed to download image"), "{e}");
    }

    #[test]
    fn invalid_requests_keep_the_message_and_are_not_retryable() {
        for (body, needle) in [
            (PRIVATE_HOST_B13368, "host is not a public address"),
            (UNRESOLVABLE_B13368, "cannot resolve host"),
            (UNSUPPORTED_PART_B13368, "unsupported content[].type"),
        ] {
            let e = map_llamacpp_status(400, body, None);
            assert!(matches!(e, RuntimeError::ApiError(_)), "{e:?}");
            assert!(!e.is_retryable());
            assert!(!counts_against_breaker(&e));
            assert!(e.to_string().contains(needle), "{e}");
        }
    }

    #[test]
    fn a_413_names_max_batch_inputs_and_the_proxy_limit() {
        let e = map_llamacpp_status(413, "<html>413 Request Entity Too Large</html>", None);
        assert!(matches!(e, RuntimeError::ApiError(_)), "{e:?}");
        assert!(!e.is_retryable());
        assert!(!counts_against_breaker(&e));
        let msg = e.to_string();
        assert!(msg.contains("max_batch_inputs"), "{msg}");
        assert!(msg.contains("proxy"), "{msg}");
    }

    #[test]
    fn the_breaker_counts_exactly_the_retryable_errors() {
        for e in [
            RuntimeError::Timeout,
            RuntimeError::Unavailable,
            RuntimeError::RateLimited,
        ] {
            assert!(counts_against_breaker(&e), "{e:?}");
            assert!(e.is_retryable(), "{e:?}");
        }
        for e in [
            RuntimeError::InferenceError("x".into()),
            RuntimeError::ApiError("x".into()),
            RuntimeError::Unauthorized,
            RuntimeError::Config("x".into()),
        ] {
            assert!(!counts_against_breaker(&e), "{e:?}");
            assert!(!e.is_retryable(), "{e:?}");
        }
    }

    #[test]
    fn chunk_context_names_the_inputs_and_keeps_the_kind() {
        let e = with_chunk_context(RuntimeError::InferenceError("boom".into()), 8, 16, 20);
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(e.to_string().contains("boom (inputs 8..16 of 20)"), "{e}");
        let e = with_chunk_context(RuntimeError::ApiError("bad".into()), 0, 8, 9);
        assert!(e.to_string().contains("inputs 0..8 of 9"), "{e}");
        assert!(matches!(
            with_chunk_context(RuntimeError::Unavailable, 0, 8, 9),
            RuntimeError::Unavailable
        ));
    }

    #[tokio::test]
    async fn a_refused_connection_is_unavailable_and_a_bad_url_is_not() {
        // Bind and drop a listener so the port is very likely closed.
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let common = LlamaCppCommon::from_options(&json!({
            "base_url": format!("http://127.0.0.1:{port}/v1"),
            "request_timeout_secs": 5
        }))
        .unwrap();
        let client = Client::new();
        let e = post_json(
            &client,
            &common,
            format!("http://127.0.0.1:{port}/v1/embeddings"),
            &json!({}),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(e, RuntimeError::Unavailable), "{e:?}");
        assert!(counts_against_breaker(&e));

        let e = post_json(&client, &common, "not a url".into(), &json!({}), None)
            .await
            .unwrap_err();
        assert!(matches!(e, RuntimeError::ApiError(_)), "{e:?}");
    }

    #[test]
    fn status_mapping_without_a_token_budget_advises_server_flags_instead() {
        let too_large = r#"{"error":{"message":"input is too large to process. increase the physical batch size"}}"#;
        let e = map_llamacpp_status(500, too_large, None);
        assert!(matches!(e, RuntimeError::InferenceError(_)), "{e:?}");
        assert!(!e.is_retryable());

        let msg = e.to_string();
        assert!(!msg.contains("max_input_tokens"), "{msg}");
        assert!(msg.contains("--ctx-size"), "{msg}");

        // Classification of everything else is unaffected by the budget.
        assert!(matches!(
            map_llamacpp_status(429, "", None),
            RuntimeError::RateLimited
        ));
    }
}
