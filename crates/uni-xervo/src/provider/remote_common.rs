//! Shared utilities for all remote (HTTP API) providers: HTTP status mapping,
//! API key resolution, circuit breaker management, and Google-style payload
//! construction.

use crate::api::{ModelAliasSpec, ModelRuntimeKey};
use crate::error::{Result, RuntimeError};
use crate::inspect::{VerifyErrorKind, VerifyFailure, VerifyOutcome};
use crate::reliability::{CircuitBreakerConfig, CircuitBreakerWrapper};
use crate::traits::{EmbedResult, TokenUsage};
use reqwest::Client;
#[cfg(any(
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-openai",
    feature = "provider-azure-openai",
    feature = "provider-llamacpp",
))]
use serde_json::json;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Map an HTTP response status to a `RuntimeError` for non-success codes.
/// Returns `Ok(response)` when the status is 2xx.
#[cfg(any(
    feature = "provider-openai",
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-mistral",
    feature = "provider-anthropic",
    feature = "provider-voyageai",
    feature = "provider-cohere",
    feature = "provider-azure-openai",
))]
pub(crate) fn check_http_status(
    provider_name: &str,
    response: reqwest::Response,
) -> std::result::Result<reqwest::Response, RuntimeError> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    Err(match status.as_u16() {
        429 => RuntimeError::RateLimited,
        401 | 403 => RuntimeError::Unauthorized,
        500..=599 => RuntimeError::Unavailable,
        _ => RuntimeError::ApiError(format!("{} API error: {}", provider_name, status)),
    })
}

/// Resolve an API key from the spec's options JSON.
///
/// Looks for `options[option_key]` to get a custom env var name; falls back to
/// `default_env` if unset. Then reads the value from the environment.
#[cfg(any(
    feature = "provider-openai",
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-mistral",
    feature = "provider-anthropic",
    feature = "provider-voyageai",
    feature = "provider-cohere",
    feature = "provider-azure-openai",
))]
pub(crate) fn resolve_api_key(
    options: &serde_json::Value,
    option_key: &str,
    default_env: &str,
) -> Result<String> {
    let env_var_name = options
        .get(option_key)
        .and_then(|v| v.as_str())
        .unwrap_or(default_env);

    std::env::var(env_var_name)
        .map_err(|_| RuntimeError::Config(format!("{} env var not set", env_var_name)))
}

/// The name of the environment variable an alias reads its credential from:
/// `options[option_key]`, or `default_env`. Reads the name only, never the
/// variable, so it is safe for [`ModelProvider::describe`](crate::traits::ModelProvider::describe).
#[cfg(any(
    feature = "provider-openai",
    feature = "provider-gemini",
    feature = "provider-vertexai",
    feature = "provider-mistral",
    feature = "provider-anthropic",
    feature = "provider-voyageai",
    feature = "provider-cohere",
    feature = "provider-azure-openai",
))]
pub(crate) fn credential_env_name(
    options: &serde_json::Value,
    option_key: &str,
    default_env: &str,
) -> String {
    options
        .get(option_key)
        .and_then(|v| v.as_str())
        .unwrap_or(default_env)
        .to_string()
}

/// A string option, or `default` when it is unset or not a string.
#[cfg(any(feature = "provider-gemini", feature = "provider-vertexai"))]
pub(crate) fn option_or<'a>(
    options: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> &'a str {
    options.get(key).and_then(|v| v.as_str()).unwrap_or(default)
}

/// Decode an OpenAI-format `/embeddings` response body into an [`EmbedResult`].
///
/// Two modes:
///
/// * `expected_len == None` — **lenient**, the historical `remote/openai`
///   behaviour: items without an `embedding` array are skipped, non-numeric
///   elements are dropped, and vectors come back in `data` order.
/// * `expected_len == Some(n)` — **strict**: `data` must be an array of exactly
///   `n` items, every item must carry a numeric `embedding` array, and when
///   every item has an integer `index` the vectors are placed by that index
///   (duplicate or out-of-range indexes are an error). Otherwise placement is
///   positional.
///
/// Malformed responses surface as [`RuntimeError::ApiError`] tagged with
/// `provider_name`. The `usage` object (`prompt_tokens`, `total_tokens`) is
/// mapped the same way in both modes; `completion_tokens` is always `0`.
pub(crate) fn parse_openai_embeddings_response(
    provider_name: &str,
    body: &serde_json::Value,
    expected_len: Option<usize>,
) -> Result<EmbedResult> {
    let usage = body.get("usage").map(|u| {
        let prompt = u["prompt_tokens"].as_u64().unwrap_or(0) as usize;
        let total = u["total_tokens"].as_u64().unwrap_or(prompt as u64) as usize;
        TokenUsage {
            prompt_tokens: prompt,
            completion_tokens: 0,
            total_tokens: total,
        }
    });

    let Some(expected) = expected_len else {
        let mut vectors = Vec::new();
        if let Some(data) = body.get("data").and_then(|d| d.as_array()) {
            for item in data {
                if let Some(embedding) = item.get("embedding").and_then(|e| e.as_array()) {
                    let vec: Vec<f32> = embedding
                        .iter()
                        .filter_map(|v| v.as_f64().map(|f| f as f32))
                        .collect();
                    vectors.push(vec);
                }
            }
        }
        return Ok(EmbedResult { vectors, usage });
    };

    let malformed = |detail: String| {
        RuntimeError::ApiError(format!(
            "{} embeddings response malformed: {}",
            provider_name, detail
        ))
    };

    let data = body
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| malformed("missing 'data' array".to_string()))?;
    if data.len() != expected {
        return Err(malformed(format!(
            "expected {} embeddings, got {}",
            expected,
            data.len()
        )));
    }

    let mut decoded: Vec<(Option<usize>, Vec<f32>)> = Vec::with_capacity(expected);
    for (pos, item) in data.iter().enumerate() {
        let embedding = item
            .get("embedding")
            .and_then(|e| e.as_array())
            .ok_or_else(|| malformed(format!("item {} has no 'embedding' array", pos)))?;
        let mut vec = Vec::with_capacity(embedding.len());
        for (j, v) in embedding.iter().enumerate() {
            let f = v
                .as_f64()
                .ok_or_else(|| malformed(format!("item {} element {} is not a number", pos, j)))?;
            vec.push(f as f32);
        }
        let index = match item.get("index") {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .map(|i| i as usize)
                    .ok_or_else(|| malformed(format!("item {} has a non-integer 'index'", pos)))?,
            ),
        };
        decoded.push((index, vec));
    }

    let all_indexed = decoded.iter().all(|(i, _)| i.is_some());
    let vectors = if all_indexed {
        let mut slots: Vec<Option<Vec<f32>>> = (0..expected).map(|_| None).collect();
        for (index, vec) in decoded {
            let i = index.expect("checked all_indexed");
            if i >= expected {
                return Err(malformed(format!(
                    "index {} out of range for {} inputs",
                    i, expected
                )));
            }
            if slots[i].is_some() {
                return Err(malformed(format!("duplicate index {}", i)));
            }
            slots[i] = Some(vec);
        }
        slots
            .into_iter()
            .map(|s| s.expect("every slot filled: len == expected and no duplicates"))
            .collect()
    } else {
        decoded.into_iter().map(|(_, v)| v).collect()
    };

    Ok(EmbedResult { vectors, usage })
}

struct BreakerEntry {
    breaker: CircuitBreakerWrapper,
    last_access: Instant,
}

/// Send a provider's verification request and classify the answer.
///
/// `display_url` is the request URL as it may be shown: redacted, and never
/// carrying a credential. Neither request headers nor the response body are
/// read into the result, and a transport error drops its URL
/// (`reqwest::Error`'s message includes it, which would leak a key sent in
/// the query string).
#[allow(dead_code)] // Unused only in builds with no remote provider but llama.cpp.
pub(crate) async fn verify_send(
    request: reqwest::RequestBuilder,
    display_url: &str,
) -> std::result::Result<VerifyOutcome, VerifyFailure> {
    verify_send_with(request, display_url, On400::Fail).await
}

/// What an HTTP 400 means for one provider's verification request.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) enum On400 {
    /// An ordinary failure.
    Fail,
    /// The credential was rejected: Gemini answers a bad key with 400
    /// `API_KEY_INVALID`.
    Unauthorized,
    /// The request got through: an empty body was posted to a real
    /// endpoint, and the server checks the credential (and for Azure, that
    /// the deployment exists) before the body. `unsupported` lists error
    /// codes meaning the endpoint exists but cannot serve this alias's task
    /// (Azure's `OperationNotSupported`); only the code is read from the
    /// body, never shown in full.
    Verified {
        unsupported: &'static [&'static str],
    },
}

/// Longest one verification request may take when a provider's `verify` is
/// called directly; the runtime applies the alias's own, shorter bound.
const VERIFY_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// [`verify_send`], with what an HTTP 400 means for this request.
#[allow(dead_code)]
pub(crate) async fn verify_send_with(
    request: reqwest::RequestBuilder,
    display_url: &str,
    on_400: On400,
) -> std::result::Result<VerifyOutcome, VerifyFailure> {
    use VerifyErrorKind as K;
    let response = request
        .timeout(VERIFY_REQUEST_TIMEOUT)
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                VerifyFailure::new(K::Timeout, format!("no answer from {display_url}"))
            } else if e.is_connect() {
                VerifyFailure::new(K::Unreachable, format!("cannot connect to {display_url}"))
            } else {
                VerifyFailure::new(K::Other, e.without_url().to_string())
            }
        })?;
    let status = response.status();
    let code = status.as_u16();
    if status.is_success() {
        return Ok(VerifyOutcome::Verified);
    }
    match (code, on_400) {
        (400, On400::Unauthorized) => {
            return Err(VerifyFailure::new(
                K::Unauthorized,
                "credential rejected (HTTP 400)",
            ));
        }
        (400 | 422, On400::Verified { unsupported }) => {
            let error_code = response
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|body| body["error"]["code"].as_str().map(str::to_string));
            return match error_code {
                Some(c) if unsupported.contains(&c.as_str()) => Err(VerifyFailure::new(
                    K::Config,
                    format!("{display_url} cannot serve this alias's task ({c})"),
                )),
                _ => Ok(VerifyOutcome::Verified),
            };
        }
        _ => {}
    }
    Err(match code {
        401 | 403 => VerifyFailure::new(
            K::Unauthorized,
            format!("credential rejected (HTTP {code})"),
        ),
        404 => VerifyFailure::new(
            K::NotFound,
            format!("not found at {display_url} (HTTP 404)"),
        ),
        429 => VerifyFailure::new(K::RateLimited, "rate limited (HTTP 429)"),
        500..=599 => VerifyFailure::new(K::Unavailable, format!("server error (HTTP {code})")),
        _ => VerifyFailure::new(
            K::Other,
            format!("unexpected HTTP {code} from {display_url}"),
        ),
    })
}

/// A missing credential, as a verification failure naming the variable.
#[allow(dead_code)]
pub(crate) fn missing_credential(env_var: &str) -> VerifyFailure {
    VerifyFailure::new(
        VerifyErrorKind::Config,
        format!("{env_var} env var not set"),
    )
}

/// Shared circuit-breaker management for all remote providers.
pub(crate) struct RemoteProviderBase {
    pub(crate) client: Client,
    breakers: Mutex<HashMap<ModelRuntimeKey, BreakerEntry>>,
    last_cleanup: Mutex<Instant>,
    /// Test-only: send verification requests here instead of the provider's
    /// real host, so they can run against a local stub server.
    #[cfg(test)]
    endpoint_override: Mutex<Option<String>>,
}

impl RemoteProviderBase {
    pub(crate) const BREAKER_TTL: Duration = Duration::from_secs(30 * 60);
    const CLEANUP_INTERVAL: Duration = Duration::from_secs(5 * 60);

    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            client: Client::new(),
            breakers: Mutex::new(HashMap::new()),
            last_cleanup: Mutex::new(now),
            #[cfg(test)]
            endpoint_override: Mutex::new(None),
        }
    }

    /// The scheme and host verification requests go to: `default` (e.g.
    /// `https://api.anthropic.com`), or a test stub's address.
    #[allow(dead_code)] // Used by the providers whose host is fixed.
    pub(crate) fn root(&self, default: &str) -> String {
        #[cfg(test)]
        if let Some(url) = self.endpoint_override.lock().unwrap().clone() {
            return url;
        }
        default.to_string()
    }

    /// Point verification requests at `url` (a local stub) in tests.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn set_endpoint_override(&self, url: impl Into<String>) {
        *self.endpoint_override.lock().unwrap() = Some(url.into());
    }

    pub(crate) fn circuit_breaker_for(&self, spec: &ModelAliasSpec) -> CircuitBreakerWrapper {
        let key = ModelRuntimeKey::new(spec);
        let now = Instant::now();
        self.maybe_cleanup(now);

        let mut breakers = self.breakers.lock().unwrap();
        let entry = breakers.entry(key).or_insert_with(|| BreakerEntry {
            breaker: CircuitBreakerWrapper::new(CircuitBreakerConfig::default()),
            last_access: now,
        });
        entry.last_access = now;
        entry.breaker.clone()
    }

    fn maybe_cleanup(&self, now: Instant) {
        let should_cleanup = {
            let mut last = self.last_cleanup.lock().unwrap();
            if now.duration_since(*last) >= Self::CLEANUP_INTERVAL {
                *last = now;
                true
            } else {
                false
            }
        };
        if !should_cleanup {
            return;
        }

        let mut breakers = self.breakers.lock().unwrap();
        breakers.retain(|_, entry| now.duration_since(entry.last_access) < Self::BREAKER_TTL);
    }

    #[cfg(test)]
    pub(crate) fn insert_test_breaker(&self, key: ModelRuntimeKey, age: Duration) {
        let now = Instant::now();
        let mut breakers = self.breakers.lock().unwrap();
        breakers.insert(
            key,
            BreakerEntry {
                breaker: CircuitBreakerWrapper::new(CircuitBreakerConfig::default()),
                last_access: now.checked_sub(age).unwrap_or(now),
            },
        );
    }

    #[cfg(test)]
    pub(crate) fn breaker_count(&self) -> usize {
        let breakers = self.breakers.lock().unwrap();
        breakers.len()
    }

    #[cfg(test)]
    pub(crate) fn force_cleanup_now_for_test(&self) {
        let mut last = self.last_cleanup.lock().unwrap();
        *last = Instant::now()
            .checked_sub(Self::CLEANUP_INTERVAL + Duration::from_secs(1))
            .unwrap_or(Instant::now());
    }
}

/// Build an OpenAI-style `messages` array, preserving image blocks.
///
/// A message whose blocks are all [`ContentBlock::Text`] serializes to the
/// plain-string `content` form, which is what every OpenAI-compatible server
/// has always accepted. A message carrying an image serializes to the content
/// *parts* array instead, in block order, so the image survives the trip:
///
/// ```text
/// [{"type": "text", "text": "..."},
///  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]
/// ```
///
/// Byte images become `data:` URIs; [`ImageInput::Url`] is passed through
/// verbatim, since the OpenAI schema and `llama-server` both accept a remote
/// URL there.
///
/// Flattening with [`Message::text`](crate::traits::Message::text) instead would
/// silently drop every image block, which is the bug this helper exists to fix.
#[cfg(any(
    feature = "provider-openai",
    feature = "provider-azure-openai",
    feature = "provider-llamacpp",
))]
pub(crate) fn build_openai_chat_messages(
    messages: &[crate::traits::Message],
) -> Vec<serde_json::Value> {
    use crate::traits::{ContentBlock, ImageInput, MessageRole};
    use base64::Engine;

    messages
        .iter()
        .map(|message| {
            let role = match message.role {
                MessageRole::System => "system",
                MessageRole::User => "user",
                MessageRole::Assistant => "assistant",
            };

            let has_image = message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::Image(_)));

            if !has_image {
                return json!({ "role": role, "content": message.text() });
            }

            let parts: Vec<serde_json::Value> = message
                .content
                .iter()
                .map(|block| match block {
                    ContentBlock::Text(text) => json!({ "type": "text", "text": text }),
                    ContentBlock::Image(ImageInput::Url(url)) => json!({
                        "type": "image_url",
                        "image_url": { "url": url },
                    }),
                    ContentBlock::Image(ImageInput::Bytes { data, media_type }) => {
                        let encoded = base64::engine::general_purpose::STANDARD.encode(data);
                        json!({
                            "type": "image_url",
                            "image_url": { "url": format!("data:{media_type};base64,{encoded}") },
                        })
                    }
                })
                .collect();

            json!({ "role": role, "content": parts })
        })
        .collect()
}

/// Build a Google-style generateContent payload used by Gemini and Vertex AI.
#[cfg(any(feature = "provider-gemini", feature = "provider-vertexai"))]
pub(crate) fn build_google_generate_payload(
    messages: &[crate::traits::Message],
    options: &crate::traits::GenerationOptions,
) -> serde_json::Value {
    use crate::traits::MessageRole;

    // Collect system messages into a separate system_instruction field
    let system_parts: Vec<String> = messages
        .iter()
        .filter(|m| m.role == MessageRole::System)
        .map(|m| m.text())
        .collect();

    let contents: Vec<_> = messages
        .iter()
        .filter(|m| m.role != MessageRole::System)
        .map(|message| {
            let role = match message.role {
                MessageRole::User => "user",
                MessageRole::Assistant => "model",
                MessageRole::System => unreachable!("system messages filtered above"),
            };
            json!({
                "role": role,
                "parts": [{ "text": message.text() }]
            })
        })
        .collect();

    let mut payload = serde_json::Map::new();
    payload.insert("contents".to_string(), json!(contents));

    if !system_parts.is_empty() {
        let combined = system_parts.join("\n");
        payload.insert(
            "system_instruction".to_string(),
            json!({ "parts": [{ "text": combined }] }),
        );
    }

    let mut generation_config = serde_json::Map::new();
    if let Some(temperature) = options.temperature {
        generation_config.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = options.top_p {
        generation_config.insert("topP".to_string(), json!(top_p));
    }
    if let Some(max_tokens) = options.max_tokens {
        generation_config.insert("maxOutputTokens".to_string(), json!(max_tokens));
    }
    if !generation_config.is_empty() {
        payload.insert(
            "generationConfig".to_string(),
            serde_json::Value::Object(generation_config),
        );
    }

    serde_json::Value::Object(payload)
}

/// Encode interleaved f32 PCM samples into a 16-bit mono WAV byte buffer.
///
/// Embedding APIs take one self-describing audio container, so
/// [`AudioInput::Pcm`](crate::traits::AudioInput::Pcm) is wrapped here. With
/// `channels > 1` each frame's samples are averaged to one mono sample; a
/// trailing partial frame is dropped. `channels == 0` is treated as mono.
/// Samples are clamped to `[-1.0, 1.0]` before conversion.
#[cfg(any(feature = "provider-gemini", feature = "provider-llamacpp"))]
pub(crate) fn encode_pcm_to_wav(sample_rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
    let channels_in = channels.max(1) as usize;
    let mono: Vec<f32> = if channels_in == 1 {
        samples.to_vec()
    } else {
        samples
            .chunks_exact(channels_in)
            .map(|frame| frame.iter().sum::<f32>() / channels_in as f32)
            .collect()
    };

    let bits_per_sample: u16 = 16;
    let out_channels: u16 = 1;
    let byte_rate = sample_rate * (bits_per_sample as u32) * (out_channels as u32) / 8;
    let block_align = out_channels * bits_per_sample / 8;
    let data_size = (mono.len() as u32) * (bits_per_sample as u32) * (out_channels as u32) / 8;

    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_size).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    buf.extend_from_slice(&out_channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    for sample in mono {
        let clamped = sample.clamp(-1.0, 1.0);
        let s = (clamped * i16::MAX as f32) as i16;
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

#[cfg(test)]
mod embeddings_decoder_tests {
    use super::parse_openai_embeddings_response;
    use crate::error::RuntimeError;
    use serde_json::json;

    fn body(items: serde_json::Value) -> serde_json::Value {
        json!({ "object": "list", "data": items, "usage": { "prompt_tokens": 7, "total_tokens": 7 } })
    }

    #[test]
    fn lenient_skips_items_without_embedding_and_non_numeric_elements() {
        let b = body(json!([
            { "index": 0, "embedding": [1.0, "x", 2.0] },
            { "index": 1 },
        ]));
        let r = parse_openai_embeddings_response("T", &b, None).unwrap();
        assert_eq!(r.vectors, vec![vec![1.0, 2.0]]);
        let usage = r.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 7);
        assert_eq!(usage.total_tokens, 7);
        assert_eq!(usage.completion_tokens, 0);
    }

    #[test]
    fn lenient_missing_data_yields_empty() {
        let r = parse_openai_embeddings_response("T", &json!({}), None).unwrap();
        assert!(r.vectors.is_empty());
        assert!(r.usage.is_none());
    }

    #[test]
    fn strict_places_by_index_when_out_of_order() {
        let b = body(json!([
            { "index": 1, "embedding": [1.0] },
            { "index": 0, "embedding": [0.0] },
        ]));
        let r = parse_openai_embeddings_response("T", &b, Some(2)).unwrap();
        assert_eq!(r.vectors, vec![vec![0.0], vec![1.0]]);
    }

    #[test]
    fn strict_positional_when_index_missing() {
        let b = body(json!([{ "embedding": [1.0] }, { "embedding": [2.0] }]));
        let r = parse_openai_embeddings_response("T", &b, Some(2)).unwrap();
        assert_eq!(r.vectors, vec![vec![1.0], vec![2.0]]);
    }

    fn assert_api_error(r: crate::error::Result<crate::traits::EmbedResult>, needle: &str) {
        match r {
            Err(RuntimeError::ApiError(msg)) => {
                assert!(msg.contains(needle), "message {msg:?} lacks {needle:?}")
            }
            other => panic!("expected ApiError containing {needle:?}, got {other:?}"),
        }
    }

    #[test]
    fn strict_rejects_missing_data() {
        assert_api_error(
            parse_openai_embeddings_response("T", &json!({}), Some(1)),
            "missing 'data'",
        );
    }

    #[test]
    fn strict_rejects_count_mismatch() {
        let b = body(json!([{ "index": 0, "embedding": [1.0] }]));
        assert_api_error(
            parse_openai_embeddings_response("T", &b, Some(2)),
            "expected 2 embeddings, got 1",
        );
    }

    #[test]
    fn strict_rejects_non_numeric_element() {
        let b = body(json!([{ "index": 0, "embedding": [1.0, "x"] }]));
        assert_api_error(
            parse_openai_embeddings_response("T", &b, Some(1)),
            "is not a number",
        );
    }

    #[test]
    fn strict_rejects_item_without_embedding() {
        let b = body(json!([{ "index": 0 }]));
        assert_api_error(
            parse_openai_embeddings_response("T", &b, Some(1)),
            "no 'embedding' array",
        );
    }

    #[test]
    fn strict_rejects_duplicate_and_out_of_range_index() {
        let dup = body(json!([
            { "index": 0, "embedding": [1.0] },
            { "index": 0, "embedding": [2.0] },
        ]));
        assert_api_error(
            parse_openai_embeddings_response("T", &dup, Some(2)),
            "duplicate index 0",
        );
        let oob = body(json!([
            { "index": 0, "embedding": [1.0] },
            { "index": 5, "embedding": [2.0] },
        ]));
        assert_api_error(
            parse_openai_embeddings_response("T", &oob, Some(2)),
            "index 5 out of range",
        );
    }
}

#[cfg(all(
    test,
    any(
        feature = "provider-openai",
        feature = "provider-azure-openai",
        feature = "provider-llamacpp",
    )
))]
mod openai_chat_message_tests {
    use super::build_openai_chat_messages;
    use crate::traits::{ContentBlock, ImageInput, Message, MessageRole};

    fn png(bytes: &[u8]) -> ContentBlock {
        ContentBlock::Image(ImageInput::Bytes {
            data: bytes.to_vec(),
            media_type: "image/png".to_string(),
        })
    }

    #[test]
    fn text_only_messages_use_the_plain_string_form() {
        let built = build_openai_chat_messages(&[
            Message::system("be brief"),
            Message::user("hello"),
            Message::assistant("hi"),
        ]);

        assert_eq!(built.len(), 3);
        assert_eq!(built[0]["role"], "system");
        assert_eq!(built[0]["content"], "be brief");
        assert_eq!(built[1]["role"], "user");
        assert_eq!(built[1]["content"], "hello");
        assert_eq!(built[2]["role"], "assistant");
        assert_eq!(built[2]["content"], "hi");
    }

    #[test]
    fn multiple_text_blocks_still_collapse_to_one_string() {
        let message = Message {
            role: MessageRole::User,
            content: vec![
                ContentBlock::Text("first".to_string()),
                ContentBlock::Text("second".to_string()),
            ],
        };

        let built = build_openai_chat_messages(&[message]);
        assert_eq!(built[0]["content"], "first second");
    }

    #[test]
    fn byte_images_become_data_uris_in_block_order() {
        // 0x01 0x02 0x03 is "AQID" in standard base64.
        let message = Message {
            role: MessageRole::User,
            content: vec![
                ContentBlock::Text("describe this".to_string()),
                png(&[1, 2, 3]),
            ],
        };

        let built = build_openai_chat_messages(&[message]);
        let parts = built[0]["content"].as_array().expect("parts array");

        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "describe this");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,AQID");
    }

    #[test]
    fn image_before_text_keeps_that_order() {
        let message = Message {
            role: MessageRole::User,
            content: vec![
                png(&[1, 2, 3]),
                ContentBlock::Text("what is it".to_string()),
            ],
        };

        let built = build_openai_chat_messages(&[message]);
        let parts = built[0]["content"].as_array().expect("parts array");

        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(parts[1]["type"], "text");
    }

    #[test]
    fn url_images_pass_through_verbatim() {
        let message = Message {
            role: MessageRole::User,
            content: vec![ContentBlock::Image(ImageInput::Url(
                "https://example.test/page.png".to_string(),
            ))],
        };

        let built = build_openai_chat_messages(&[message]);
        let parts = built[0]["content"].as_array().expect("parts array");

        assert_eq!(parts.len(), 1);
        assert_eq!(
            parts[0]["image_url"]["url"],
            "https://example.test/page.png"
        );
    }

    #[test]
    fn an_image_in_one_message_does_not_change_the_others() {
        let with_image = Message {
            role: MessageRole::User,
            content: vec![png(&[1, 2, 3])],
        };

        let built = build_openai_chat_messages(&[Message::system("be brief"), with_image]);

        assert!(built[0]["content"].is_string());
        assert!(built[1]["content"].is_array());
    }

    #[test]
    fn images_are_never_silently_dropped() {
        // The regression this helper exists for: `Message::text()` filters out
        // image blocks, so flattening a vision request produced a text-only
        // payload and the server never saw the picture.
        let message = Message {
            role: MessageRole::User,
            content: vec![ContentBlock::Text("describe".to_string()), png(&[9])],
        };

        assert_eq!(message.text(), "describe");

        let built = build_openai_chat_messages(&[message]);
        let rendered = built[0]["content"].to_string();
        assert!(rendered.contains("image_url"), "image lost: {rendered}");
    }
}

#[cfg(all(test, any(feature = "provider-gemini", feature = "provider-llamacpp")))]
mod pcm_wav_tests {
    use super::encode_pcm_to_wav;

    fn u16_at(b: &[u8], i: usize) -> u16 {
        u16::from_le_bytes([b[i], b[i + 1]])
    }
    fn u32_at(b: &[u8], i: usize) -> u32 {
        u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
    }
    fn samples(b: &[u8]) -> Vec<i16> {
        b[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn header_fields_describe_16_bit_mono_pcm() {
        let wav = encode_pcm_to_wav(16_000, 1, &[0.0; 10]);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32_at(&wav, 4), 36 + 20);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32_at(&wav, 16), 16);
        assert_eq!(u16_at(&wav, 20), 1); // PCM
        assert_eq!(u16_at(&wav, 22), 1); // mono
        assert_eq!(u32_at(&wav, 24), 16_000);
        assert_eq!(u32_at(&wav, 28), 32_000); // byte rate
        assert_eq!(u16_at(&wav, 32), 2); // block align
        assert_eq!(u16_at(&wav, 34), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32_at(&wav, 40), 20);
        assert_eq!(wav.len(), 44 + 20);
    }

    #[test]
    fn mono_samples_pass_through() {
        let wav = encode_pcm_to_wav(8_000, 1, &[0.0, 0.5, -0.5]);
        assert_eq!(samples(&wav), vec![0, 16383, -16383]);
    }

    #[test]
    fn stereo_is_averaged_to_mono_at_the_right_length() {
        // Two frames: (1.0, 0.0) and (-0.5, -0.5).
        let wav = encode_pcm_to_wav(8_000, 2, &[1.0, 0.0, -0.5, -0.5]);
        assert_eq!(u16_at(&wav, 22), 1, "output is mono");
        assert_eq!(u32_at(&wav, 40), 4, "two frames, two bytes each");
        assert_eq!(samples(&wav), vec![16383, -16383]);
    }

    #[test]
    fn a_trailing_partial_frame_is_dropped() {
        let wav = encode_pcm_to_wav(8_000, 2, &[0.0, 0.0, 1.0]);
        assert_eq!(samples(&wav).len(), 1);
    }

    #[test]
    fn samples_are_clamped_and_zero_channels_is_mono() {
        let wav = encode_pcm_to_wav(8_000, 0, &[2.0, -3.0]);
        assert_eq!(samples(&wav), vec![i16::MAX, -i16::MAX]);
    }
}
