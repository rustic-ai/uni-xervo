//! [`ModelTask::Embed`](crate::api::ModelTask::Embed) on `POST /v1/embeddings`.
//!
//! `llama-server` exposes an OpenAI-compatible embeddings endpoint, but it
//! differs from hosted embedding APIs in one way that matters for production
//! ingestion: **it never truncates embedding input**. Embedding models are
//! non-causal, so each input has to fit in a single physical batch
//! (`--ubatch-size`) and inside one slot's context (`--ctx-size` divided by
//! `--parallel`); anything longer is rejected with an HTTP error instead of
//! being cut to size.
//!
//! This module therefore runs a deterministic, tokenizer-aware pre-pass before
//! every embedding call:
//!
//! 1. Every text is sent to the server's native `POST /tokenize` endpoint
//!    with `add_special: true`, which returns the exact id sequence the server
//!    would embed, special tokens included. No character or byte count is a
//!    safe shortcut for every tokenizer: SentencePiece byte fallback turns one
//!    character into several tokens (Gemma tokenizes 10 Egyptian hieroglyphs
//!    into 42 tokens). The call is cheap next to the embedding itself
//!    (0.3–1.4 ms against 8–234 ms measured on build 13368).
//! 2. A text whose sequence fits `max_input_tokens` is sent as the original
//!    string.
//! 3. A longer text is tokenized once more with `add_special: false`. The
//!    difference between the two sequences tells which trailing ids are
//!    special tokens (`[SEP]` for BERT, `<eos>` for Gemma; none for a model
//!    that adds only a leading token). The pre-pass keeps the leading ids,
//!    re-appends those trailing special ids, and sends the **token array**
//!    (not text) to `/v1/embeddings`, at most `max_input_tokens` long.
//!    llama.cpp passes integer arrays through verbatim, so the server embeds
//!    exactly the bounded sequence — no lossy detokenize round trip.
//!
//! Batches preserve input order and produce exactly one vector per input.
//!
//! # Batching
//!
//! The server limits each *input*, not the request: every input must fit
//! `min(--ubatch-size, --ctx-size / --parallel)` tokens, but a request may
//! carry any number of them (256 inputs totalling 453k tokens went through
//! one request on `-c 2048 -ub 2048 --parallel 1`). What grows with the
//! request is the time it takes, and `request_timeout_secs` bounds each HTTP
//! request. Inputs are therefore split into chunks of `max_batch_inputs`, so
//! each request finishes inside `request_timeout_secs`. Size it so that
//!
//! ```text
//! max_batch_inputs × longest input (tokens) ÷ server tokens per second < request_timeout_secs
//! ```
//!
//! On a 4-thread CPU, 8 inputs of about 2,000 tokens took 52 s against the
//! default 60 s timeout. The alias-level `timeout` is different: it wraps the
//! whole multi-chunk call, so it must allow for every chunk.
//!
//! Chunks are sent **in order, one at a time**: with `--parallel 1`
//! concurrent requests only queue on the server and make timeouts more
//! likely. Each chunk (its `/tokenize` calls plus its `/v1/embeddings` call)
//! goes through the circuit breaker separately, so one slow chunk does not
//! hold the breaker for the whole batch. An error from a chunk names the
//! inputs it covered ("inputs 8..16 of 20"); the chunk is not retried input
//! by input. Usage counts are summed across chunks.
//!
//! # Matryoshka sizes
//!
//! Models trained with Matryoshka representation learning (EmbeddingGemma,
//! EmbeddingGemma 2) can be cut to a shorter prefix. `llama-server` has no
//! request field for this, so when `output_dimensions` is set every vector
//! is checked against `embedding_dimensions`, cut to its first
//! `output_dimensions` values and L2-normalized again.
//! [`dimensions`](crate::traits::EmbeddingModel::dimensions) then reports
//! `output_dimensions`, so it always equals the length of the returned
//! vectors.
//!
//! # Options
//!
//! Beyond the shared keys documented on the [parent module](super):
//!
//! | key | type | required | meaning |
//! |-----|------|----------|---------|
//! | `tokenizer_base_url` | string | no | server root for `/tokenize`; defaults to `base_url` with a trailing `/v1` removed |
//! | `max_input_tokens` | integer ≥ 3 | yes | total token budget **including** special tokens (512 for BGE) |
//! | `embedding_dimensions` | integer > 0 | yes | vector width the server returns (384 for BGE Small, 768 for EmbeddingGemma 2) |
//! | `output_dimensions` | integer > 0, ≤ `embedding_dimensions` | no | Matryoshka size: vectors are cut to this length and normalized again |
//! | `max_batch_inputs` | integer > 0 | no | most inputs per HTTP request, default 8; keeps each request inside `request_timeout_secs` |
//!
//! `max_input_tokens` must not exceed the server's `--ubatch-size` or
//! `--ctx-size` divided by `--parallel` (each slot gets an equal share of the
//! context); if it does, the server's rejection surfaces as
//! [`RuntimeError::InferenceError`] naming the option.

use super::{
    LlamaCppCommon, MIN_MAX_INPUT_TOKENS, PROVIDER_ID, call_through_breaker, post_json,
    required_option, resolve_tokenizer_base_url, with_chunk_context,
};
use crate::error::{Result, RuntimeError};
use crate::provider::remote_common::parse_openai_embeddings_response;
use crate::traits::{EmbedResult, EmbeddingModel, TokenUsage};
use async_trait::async_trait;
use futures::future::try_join_all;
use reqwest::Client;
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Resolved, validated embedding configuration for one alias.
#[derive(Debug, Clone)]
pub(crate) struct EmbedConfig {
    /// Options shared with every other task.
    pub common: LlamaCppCommon,
    /// Server root for `/tokenize`, no trailing slash.
    pub tokenizer_base_url: String,
    /// Total token budget including special tokens.
    pub max_input_tokens: usize,
    /// Width the server returns.
    pub dimensions: u32,
    /// Matryoshka size the vectors are cut to, if set.
    pub output_dimensions: Option<u32>,
    /// Most inputs per HTTP request.
    pub max_batch_inputs: usize,
}

impl EmbedConfig {
    /// Parse the alias `options`. The catalog validator already enforces the
    /// same rules, but `ModelProvider::load` is public, so this is defensive.
    pub(crate) fn from_options(options: &Value) -> Result<Self> {
        let common = LlamaCppCommon::from_options(options)?;

        let tokenizer_base_url = match options.get("tokenizer_base_url").and_then(|v| v.as_str()) {
            Some(raw) if !raw.trim().is_empty() => raw.trim().trim_end_matches('/').to_string(),
            _ => resolve_tokenizer_base_url(&common.base_url),
        };

        let max_input_tokens = options
            .get("max_input_tokens")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| required_option("max_input_tokens"))?
            as usize;
        if max_input_tokens < MIN_MAX_INPUT_TOKENS {
            return Err(RuntimeError::Config(format!(
                "Option 'max_input_tokens' for provider '{}' must be at least {} \
                 (two special tokens plus one content token)",
                PROVIDER_ID, MIN_MAX_INPUT_TOKENS
            )));
        }

        let dimensions = parse_embedding_dimensions(options)?;
        let output_dimensions = parse_output_dimensions(options, dimensions)?;
        let max_batch_inputs = parse_max_batch_inputs(options)?;

        Ok(Self {
            common,
            tokenizer_base_url,
            max_input_tokens,
            dimensions,
            output_dimensions,
            max_batch_inputs,
        })
    }
}

// ---------------------------------------------------------------------------
// Options and vector post-processing shared with `embed_multimodal`
// ---------------------------------------------------------------------------

/// Default for `max_batch_inputs`: small enough that a chunk of long inputs
/// still finishes inside the default 60 s `request_timeout_secs` on a CPU
/// server (8 inputs of about 2,000 tokens took 52 s on 4 threads).
pub(crate) const DEFAULT_MAX_BATCH_INPUTS: usize = 8;

/// Read the required `embedding_dimensions`: the width the server returns.
pub(crate) fn parse_embedding_dimensions(options: &Value) -> Result<u32> {
    options
        .get("embedding_dimensions")
        .and_then(|v| v.as_u64())
        .filter(|d| *d > 0 && *d <= u32::MAX as u64)
        .map(|d| d as u32)
        .ok_or_else(|| required_option("embedding_dimensions"))
}

/// Read the optional `output_dimensions` and check it against the server
/// width.
pub(crate) fn parse_output_dimensions(options: &Value, dimensions: u32) -> Result<Option<u32>> {
    let Some(raw) = options.get("output_dimensions") else {
        return Ok(None);
    };
    let n = raw
        .as_u64()
        .filter(|d| *d > 0 && *d <= u32::MAX as u64)
        .ok_or_else(|| {
            RuntimeError::Config(format!(
                "Option 'output_dimensions' for provider '{}' must be a positive integer",
                PROVIDER_ID
            ))
        })? as u32;
    if n > dimensions {
        return Err(RuntimeError::Config(format!(
            "Option 'output_dimensions' ({}) for provider '{}' must not exceed \
             embedding_dimensions ({})",
            n, PROVIDER_ID, dimensions
        )));
    }
    Ok(Some(n))
}

/// Read the optional `max_batch_inputs`, defaulting to
/// [`DEFAULT_MAX_BATCH_INPUTS`].
pub(crate) fn parse_max_batch_inputs(options: &Value) -> Result<usize> {
    let Some(raw) = options.get("max_batch_inputs") else {
        return Ok(DEFAULT_MAX_BATCH_INPUTS);
    };
    raw.as_u64()
        .filter(|n| *n > 0 && *n <= usize::MAX as u64)
        .map(|n| n as usize)
        .ok_or_else(|| {
            RuntimeError::Config(format!(
                "Option 'max_batch_inputs' for provider '{}' must be a positive integer",
                PROVIDER_ID
            ))
        })
}

/// Cut `v` to its first `n` values and L2-normalize the result. A zero
/// vector is left as zeros rather than divided by zero.
pub(crate) fn truncate_and_normalize(v: &mut Vec<f32>, n: usize) {
    v.truncate(n);
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

/// Check every vector has the server width, then apply the Matryoshka cut
/// when `output_dimensions` is set. `offset` is the index of the first
/// vector within the whole call, so an error names the caller's index rather
/// than the index within one chunk.
pub(crate) fn finish_vectors(
    mut vectors: Vec<Vec<f32>>,
    dimensions: u32,
    output_dimensions: Option<u32>,
    offset: usize,
) -> Result<Vec<Vec<f32>>> {
    validate_dimensions(&vectors, dimensions, offset)?;
    if let Some(n) = output_dimensions
        && n < dimensions
    {
        for v in &mut vectors {
            truncate_and_normalize(v, n as usize);
        }
    }
    Ok(vectors)
}

/// Sum the usage of two chunks; `None` only when neither reported any.
pub(crate) fn merge_usage(a: Option<TokenUsage>, b: Option<TokenUsage>) -> Option<TokenUsage> {
    match (a, b) {
        (None, None) => None,
        (a, b) => {
            let a = a.unwrap_or(TokenUsage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            });
            let b = b.unwrap_or(TokenUsage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            });
            Some(TokenUsage {
                prompt_tokens: a.prompt_tokens + b.prompt_tokens,
                completion_tokens: a.completion_tokens + b.completion_tokens,
                total_tokens: a.total_tokens + b.total_tokens,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Input planning (pure)
// ---------------------------------------------------------------------------

/// Wire form of one element of the `/v1/embeddings` `input` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EmbedInput {
    /// Send the original text; the server adds special tokens itself.
    Text(String),
    /// Send a pre-bounded token id sequence; the server embeds it verbatim.
    Tokens(Vec<u32>),
}

impl EmbedInput {
    pub(crate) fn to_json(&self) -> Value {
        match self {
            EmbedInput::Text(t) => Value::String(t.clone()),
            EmbedInput::Tokens(ids) => json!(ids),
        }
    }
}

/// How many ids at the end of `with_special` (the `add_special: true`
/// sequence) are special tokens the server appends, found by comparing it
/// with `content` (the `add_special: false` sequence of the same text).
///
/// The content ids normally sit unchanged between the leading and trailing
/// specials, so the content is located inside `with_special` and whatever
/// follows it is the trailing part. If the two sequences do not line up that
/// way, the last id counts as special only when it differs from the last
/// content id, so a content token is never moved to the end.
pub(crate) fn trailing_special_count(with_special: &[u32], content: &[u32]) -> usize {
    let Some(extra) = with_special.len().checked_sub(content.len()) else {
        return 0;
    };
    if content.is_empty() {
        return 0;
    }
    if let Some(lead) = (0..=extra).find(|&p| &with_special[p..p + content.len()] == content) {
        return extra - lead;
    }
    match (with_special.last(), content.last()) {
        (Some(a), Some(b)) if a != b => 1,
        _ => 0,
    }
}

/// Decide the wire form for `text` given its full `add_special: true` token
/// sequence and how many of its trailing ids are special tokens. Fits → the
/// original text. Too long → the leading ids plus the trailing special ids,
/// `max_input_tokens` in all.
pub(crate) fn plan_input(
    text: &str,
    tokens: &[u32],
    trailing_special: usize,
    max_input_tokens: usize,
) -> EmbedInput {
    if tokens.is_empty() || tokens.len() <= max_input_tokens {
        return EmbedInput::Text(text.to_string());
    }
    // Always keep at least one leading id.
    let trailing = trailing_special.min(max_input_tokens.saturating_sub(1));
    let keep = max_input_tokens - trailing;
    let mut bounded: Vec<u32> = tokens[..keep].to_vec();
    bounded.extend_from_slice(&tokens[tokens.len() - trailing..]);
    EmbedInput::Tokens(bounded)
}

/// Check every vector has the configured width. `offset` is the index of
/// the first vector within the whole call.
pub(crate) fn validate_dimensions(
    vectors: &[Vec<f32>],
    expected: u32,
    offset: usize,
) -> Result<()> {
    for (i, v) in vectors.iter().enumerate() {
        if v.len() != expected as usize {
            return Err(RuntimeError::ApiError(format!(
                "llama.cpp returned a {}-dimensional vector at index {}, expected {} \
                 (check the embedding_dimensions option)",
                v.len(),
                offset + i,
                expected
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Embedding model
// ---------------------------------------------------------------------------

/// Embedding model backed by a llama.cpp server.
pub struct LlamaCppEmbeddingModel {
    client: Client,
    cb: crate::reliability::CircuitBreakerWrapper,
    model_id: String,
    cfg: EmbedConfig,
}

impl LlamaCppEmbeddingModel {
    pub(crate) fn new(
        client: Client,
        cb: crate::reliability::CircuitBreakerWrapper,
        model_id: String,
        cfg: EmbedConfig,
    ) -> Self {
        Self {
            client,
            cb,
            model_id,
            cfg,
        }
    }

    /// POST JSON, naming `max_input_tokens` in any input-too-long error.
    async fn post_json(&self, url: String, payload: &Value) -> Result<Value> {
        post_json(
            &self.client,
            &self.cfg.common,
            url,
            payload,
            Some(self.cfg.max_input_tokens),
        )
        .await
    }

    /// Call `/tokenize`. With `add_special` the ids match what the server
    /// would embed for the plain string; without it they are the content
    /// alone.
    async fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let body = self
            .post_json(
                format!("{}/tokenize", self.cfg.tokenizer_base_url),
                &json!({
                    // `model` is required in router mode so the request reaches
                    // the tokenizer of the model that will do the embedding;
                    // single-model servers ignore it.
                    "model": self.model_id,
                    "content": text,
                    "add_special": add_special,
                    "parse_special": false,
                }),
            )
            .await?;
        let tokens = body
            .get("tokens")
            .and_then(|t| t.as_array())
            .ok_or_else(|| {
                RuntimeError::ApiError(
                    "llama.cpp /tokenize response malformed: missing 'tokens' array".to_string(),
                )
            })?;
        tokens
            .iter()
            .enumerate()
            .map(|(i, t)| {
                t.as_u64()
                    .filter(|v| *v <= u32::MAX as u64)
                    .map(|v| v as u32)
                    .ok_or_else(|| {
                        RuntimeError::ApiError(format!(
                            "llama.cpp /tokenize response malformed: token {} is not an integer id",
                            i
                        ))
                    })
            })
            .collect()
    }

    /// Decide the wire form of every input. Every text is tokenized; an
    /// overlong one is tokenized again without special tokens to find its
    /// trailing special ids. `try_join_all` preserves input order.
    async fn plan_inputs(&self, texts: &[String]) -> Result<Vec<EmbedInput>> {
        let max = self.cfg.max_input_tokens;
        try_join_all(texts.iter().map(|text| async move {
            let tokens = self.tokenize(text, true).await?;
            if tokens.len() <= max {
                return Ok(EmbedInput::Text(text.clone()));
            }
            let content = self.tokenize(text, false).await?;
            let trailing = trailing_special_count(&tokens, &content);
            Ok(plan_input(text, &tokens, trailing, max))
        }))
        .await
    }

    async fn post_embeddings(&self, inputs: &[EmbedInput]) -> Result<Value> {
        let input: Vec<Value> = inputs.iter().map(EmbedInput::to_json).collect();
        self.post_json(
            format!("{}/embeddings", self.cfg.common.base_url),
            &json!({ "model": self.model_id, "input": input }),
        )
        .await
    }

    /// Tokenize-plan and embed one chunk; checks the width and applies the
    /// Matryoshka cut. `offset` is the index of the chunk's first input
    /// within the whole call.
    async fn embed_pipeline(&self, texts: &[String], offset: usize) -> Result<EmbedResult> {
        let inputs = self.plan_inputs(texts).await?;
        let body = self.post_embeddings(&inputs).await?;
        let result = parse_openai_embeddings_response("llama.cpp", &body, Some(texts.len()))?;
        let vectors = finish_vectors(
            result.vectors,
            self.cfg.dimensions,
            self.cfg.output_dimensions,
            offset,
        )?;
        Ok(EmbedResult {
            vectors,
            usage: result.usage,
        })
    }
}

#[async_trait]
impl EmbeddingModel for LlamaCppEmbeddingModel {
    async fn embed(&self, texts: &[&str]) -> Result<EmbedResult> {
        if texts.is_empty() {
            return Ok(EmbedResult {
                vectors: Vec::new(),
                usage: None,
            });
        }
        let total = texts.len();
        let mut vectors = Vec::with_capacity(total);
        let mut usage = None;
        // Chunks go one at a time, in order (see "Batching" above). One
        // breaker call covers a chunk's tokenize + embed, under the rule
        // every llama.cpp task shares (`call_through_breaker`).
        for (n, chunk) in texts.chunks(self.cfg.max_batch_inputs).enumerate() {
            let start = n * self.cfg.max_batch_inputs;
            let end = start + chunk.len();
            let chunk: Vec<String> = chunk.iter().map(|s| s.to_string()).collect();
            let result = call_through_breaker(&self.cb, || self.embed_pipeline(&chunk, start))
                .await
                .map_err(|e| with_chunk_context(e, start, end, total))?;
            vectors.extend(result.vectors);
            usage = merge_usage(usage, result.usage);
        }
        Ok(EmbedResult { vectors, usage })
    }

    fn dimensions(&self) -> u32 {
        self.cfg.output_dimensions.unwrap_or(self.cfg.dimensions)
    }
}

impl crate::traits::ModelInfo for LlamaCppEmbeddingModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }
}

// ---------------------------------------------------------------------------
// Tests (no HTTP)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::llamacpp::DEFAULT_REQUEST_TIMEOUT_SECS;
    use std::time::Duration;

    fn options() -> Value {
        json!({
            "base_url": "http://127.0.0.1:8080/v1",
            "max_input_tokens": 512,
            "embedding_dimensions": 384
        })
    }

    // --- config -------------------------------------------------------------

    #[test]
    fn config_happy_path_and_defaults() {
        let cfg = EmbedConfig::from_options(&options()).unwrap();
        assert_eq!(cfg.common.base_url, "http://127.0.0.1:8080/v1");
        assert_eq!(cfg.tokenizer_base_url, "http://127.0.0.1:8080");
        assert_eq!(cfg.max_input_tokens, 512);
        assert_eq!(cfg.dimensions, 384);
        assert!(cfg.common.api_key.is_none());
        assert_eq!(
            cfg.common.request_timeout,
            Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS)
        );
    }

    #[test]
    fn config_strips_trailing_slash_and_honours_explicit_tokenizer_url_and_timeout() {
        let cfg = EmbedConfig::from_options(&json!({
            "base_url": "http://h:1/v1/",
            "tokenizer_base_url": "http://tok:2/",
            "max_input_tokens": 3,
            "embedding_dimensions": 4,
            "request_timeout_secs": 7
        }))
        .unwrap();
        assert_eq!(cfg.common.base_url, "http://h:1/v1");
        assert_eq!(cfg.tokenizer_base_url, "http://tok:2");
        assert_eq!(cfg.common.request_timeout, Duration::from_secs(7));
    }

    #[test]
    fn config_requires_base_url_max_tokens_and_dimensions() {
        for missing in ["base_url", "max_input_tokens", "embedding_dimensions"] {
            let mut o = options();
            o.as_object_mut().unwrap().remove(missing);
            let err = EmbedConfig::from_options(&o).expect_err("must fail");
            match err {
                RuntimeError::Config(msg) => assert!(msg.contains(missing), "{msg}"),
                other => panic!("expected Config, got {other:?}"),
            }
        }
        assert!(EmbedConfig::from_options(&Value::Null).is_err());
    }

    #[test]
    fn config_rejects_tiny_max_input_tokens() {
        let mut o = options();
        o["max_input_tokens"] = json!(2);
        let err = EmbedConfig::from_options(&o).err().unwrap();
        assert!(err.to_string().contains("at least 3"), "{err}");
    }

    #[test]
    fn config_rejects_zero_dimensions() {
        let mut o = options();
        o["embedding_dimensions"] = json!(0);
        assert!(EmbedConfig::from_options(&o).is_err());
    }

    // --- input planning -----------------------------------------------------

    #[test]
    fn plan_input_fits_sends_text() {
        let tokens: Vec<u32> = (0..10).collect();
        assert_eq!(
            plan_input("t", &tokens, 1, 10),
            EmbedInput::Text("t".to_string())
        );
        assert_eq!(
            plan_input("t", &[], 1, 10),
            EmbedInput::Text("t".to_string())
        );
    }

    #[test]
    fn plan_input_truncates_keeping_leading_ids_and_trailing_special() {
        // [CLS]=101, content 1..=9, [SEP]=102 → 11 tokens, budget 10.
        let mut tokens = vec![101u32];
        tokens.extend(1..=9);
        tokens.push(102);
        match plan_input("t", &tokens, 1, 10) {
            EmbedInput::Tokens(ids) => {
                assert_eq!(ids.len(), 10);
                assert_eq!(ids[0], 101);
                assert_eq!(&ids[1..9], &[1, 2, 3, 4, 5, 6, 7, 8]);
                assert_eq!(*ids.last().unwrap(), 102);
            }
            other => panic!("expected Tokens, got {other:?}"),
        }
    }

    #[test]
    fn plan_input_without_a_trailing_special_keeps_only_leading_ids() {
        // A tokenizer that adds only <bos>=2: the last id is content and must
        // not be moved to the end.
        let mut tokens = vec![2u32];
        tokens.extend(10..=20);
        match plan_input("t", &tokens, 0, 5) {
            EmbedInput::Tokens(ids) => assert_eq!(ids, vec![2, 10, 11, 12, 13]),
            other => panic!("expected Tokens, got {other:?}"),
        }
    }

    #[test]
    fn plan_input_never_drops_every_leading_id() {
        let tokens: Vec<u32> = (0..10).collect();
        match plan_input("t", &tokens, 5, 3) {
            EmbedInput::Tokens(ids) => assert_eq!(ids, vec![0, 8, 9]),
            other => panic!("expected Tokens, got {other:?}"),
        }
    }

    #[test]
    fn trailing_special_count_compares_the_two_sequences() {
        // BERT: [CLS] content [SEP].
        assert_eq!(trailing_special_count(&[101, 5, 6, 102], &[5, 6]), 1);
        // Gemma, as tokenized by build 13368: <bos> content <eos>.
        assert_eq!(
            trailing_special_count(&[2, 23391, 1902, 1], &[23391, 1902]),
            1
        );
        // Only a leading <bos>.
        assert_eq!(trailing_special_count(&[2, 7, 8, 9], &[7, 8, 9]), 0);
        // No specials at all.
        assert_eq!(trailing_special_count(&[7, 8, 9], &[7, 8, 9]), 0);
        // Two trailing specials.
        assert_eq!(trailing_special_count(&[2, 7, 8, 1, 1], &[7, 8]), 2);
        // Sequences that do not line up: the last id is special only when it
        // differs from the last content id.
        assert_eq!(trailing_special_count(&[2, 70, 80, 1], &[7, 8]), 1);
        assert_eq!(trailing_special_count(&[2, 70, 8], &[7, 8]), 0);
        // Degenerate inputs never panic.
        assert_eq!(trailing_special_count(&[1], &[1, 2]), 0);
        assert_eq!(trailing_special_count(&[2, 1], &[]), 0);
    }

    #[test]
    fn embed_input_json_shapes() {
        assert_eq!(
            EmbedInput::Text("hi".into()).to_json(),
            Value::String("hi".into())
        );
        assert_eq!(EmbedInput::Tokens(vec![1, 2]).to_json(), json!([1, 2]));
    }

    // --- batching and Matryoshka options -------------------------------------

    #[test]
    fn config_defaults_batching_and_leaves_output_dimensions_unset() {
        let cfg = EmbedConfig::from_options(&options()).unwrap();
        assert_eq!(cfg.max_batch_inputs, DEFAULT_MAX_BATCH_INPUTS);
        assert_eq!(cfg.output_dimensions, None);
    }

    #[test]
    fn config_reads_output_dimensions_and_max_batch_inputs() {
        let mut o = options();
        o["output_dimensions"] = json!(128);
        o["max_batch_inputs"] = json!(3);
        let cfg = EmbedConfig::from_options(&o).unwrap();
        assert_eq!(cfg.output_dimensions, Some(128));
        assert_eq!(cfg.max_batch_inputs, 3);
        // Equal to the server width is allowed (a no-op cut).
        o["output_dimensions"] = json!(384);
        assert_eq!(
            EmbedConfig::from_options(&o).unwrap().output_dimensions,
            Some(384)
        );
    }

    #[test]
    fn config_rejects_bad_output_dimensions_and_max_batch_inputs() {
        for (key, value, needle) in [
            ("output_dimensions", json!(385), "must not exceed"),
            ("output_dimensions", json!(0), "positive integer"),
            ("output_dimensions", json!("128"), "positive integer"),
            ("max_batch_inputs", json!(0), "positive integer"),
            ("max_batch_inputs", json!(-1), "positive integer"),
        ] {
            let mut o = options();
            o[key] = value;
            let err = EmbedConfig::from_options(&o).expect_err("must fail");
            match err {
                RuntimeError::Config(msg) => {
                    assert!(msg.contains(key) && msg.contains(needle), "{msg}")
                }
                other => panic!("expected Config, got {other:?}"),
            }
        }
    }

    #[test]
    fn truncate_and_normalize_cuts_and_renormalizes() {
        let mut v = vec![3.0, 4.0, 12.0];
        truncate_and_normalize(&mut v, 2);
        assert_eq!(v.len(), 2);
        assert!(
            (v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6,
            "{v:?}"
        );
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);

        let mut zeros = vec![0.0; 4];
        truncate_and_normalize(&mut zeros, 2);
        assert_eq!(zeros, vec![0.0, 0.0]);
    }

    #[test]
    fn finish_vectors_checks_the_server_width_before_cutting() {
        let out = finish_vectors(vec![vec![1.0, 1.0, 1.0, 1.0]], 4, Some(2), 0).unwrap();
        assert_eq!(out[0].len(), 2);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        assert!((out[0][0] - s).abs() < 1e-6);

        // No cut when unset or equal to the server width; values untouched.
        let raw = vec![vec![1.0, 2.0, 3.0, 4.0]];
        assert_eq!(finish_vectors(raw.clone(), 4, None, 0).unwrap(), raw);
        assert_eq!(finish_vectors(raw.clone(), 4, Some(4), 0).unwrap(), raw);

        // A wrong server width is an error even when a cut would hide it.
        let err = finish_vectors(vec![vec![1.0; 3]], 4, Some(2), 0).unwrap_err();
        assert!(err.to_string().contains("embedding_dimensions"), "{err}");
    }

    #[test]
    fn merge_usage_sums_and_keeps_none_only_when_both_are_none() {
        let u = |p, t| TokenUsage {
            prompt_tokens: p,
            completion_tokens: 0,
            total_tokens: t,
        };
        assert!(merge_usage(None, None).is_none());
        let m = merge_usage(Some(u(2, 3)), None).unwrap();
        assert_eq!((m.prompt_tokens, m.total_tokens), (2, 3));
        let m = merge_usage(Some(u(2, 3)), Some(u(5, 7))).unwrap();
        assert_eq!((m.prompt_tokens, m.total_tokens), (7, 10));
    }

    // --- dimension validation -----------------------------------------------

    #[test]
    fn dimension_validation() {
        assert!(validate_dimensions(&[vec![0.0; 4], vec![1.0; 4]], 4, 0).is_ok());
        let err = validate_dimensions(&[vec![0.0; 4], vec![1.0; 3]], 4, 0)
            .err()
            .unwrap();
        let msg = err.to_string();
        assert!(
            msg.contains("3-dimensional") && msg.contains("index 1"),
            "{msg}"
        );
        assert!(msg.contains("embedding_dimensions"), "{msg}");

        // Within a later chunk the index is the caller's, not the chunk's.
        let err = validate_dimensions(&[vec![0.0; 4], vec![1.0; 3]], 4, 16)
            .err()
            .unwrap();
        assert!(err.to_string().contains("index 17"), "{err}");
    }
}
