//! Mock-server tests for the `remote/llamacpp` provider.
//!
//! Every test spins up an in-process fake `llama-server` (see
//! `common::mock_http`) and drives the provider through a real `ModelRuntime`,
//! so catalog validation, loading, and the tokenize → embed pipeline are all
//! exercised over HTTP. Budgets are kept tiny (`max_input_tokens = 10`,
//! 4 dimensions) so boundaries are cheap to spell out.

#![cfg(feature = "provider-llamacpp")]

mod common;

use common::mock_http::{
    CLS, EXCEED_CONTEXT_BODY, LEGACY_EXCEED_CONTEXT_MESSAGE, MEDIA_DOWNLOAD_FAILED_BODY,
    MEDIA_UNDECODABLE_BODY, MockLlamaServer, NO_MMPROJ_BODY, NOT_SUPPORTED_MESSAGE,
    PRIVATE_HOST_BODY, RouteResponse, SEP, TOO_LARGE_BODY, TOO_LARGE_MESSAGE,
    UNSUPPORTED_PART_BODY, char_token, chat_completion, chat_echo, embeddings_echo, jina_rerank,
    llama_error, rerank_by_position, tei_rerank, tokenize_by_chars,
};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};
use uni_xervo::api::{ModelAliasSpec, ModelTask, WarmupPolicy};
use uni_xervo::error::RuntimeError;
use uni_xervo::provider::RemoteLlamaCppProvider;
use uni_xervo::runtime::ModelRuntime;
use uni_xervo::traits::{
    AudioInput, ContentBlock, DocBlockKind, DocExtractOptions, DocOutputFormat,
    DocumentExtractionModel, EmbedResult, EmbeddingModel, GenerationOptions, GeneratorModel,
    ImageInput, Message, MessageRole, Modality, MultimodalBlock, MultimodalEmbeddingModel,
    MultimodalInput, RerankerModel, VideoInput,
};

const MAX_TOKENS: u64 = 10;
const DIMS: u64 = 4;
const MODEL_ID: &str = "bge-small-en-v1.5";

static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn spec(task: ModelTask, options: Value) -> ModelAliasSpec {
    ModelAliasSpec {
        alias: "embed/llamacpp".to_string(),
        task,
        provider_id: "remote/llamacpp".to_string(),
        model_id: MODEL_ID.to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options,
    }
}

fn base_options(server: &MockLlamaServer) -> Value {
    json!({
        "base_url": server.base_url(),
        "max_input_tokens": MAX_TOKENS,
        "embedding_dimensions": DIMS,
    })
}

async fn embedder_with(options: Value) -> Arc<dyn EmbeddingModel> {
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec(ModelTask::Embed, options)])
        .build()
        .await
        .expect("runtime builds");
    runtime
        .embedding("embed/llamacpp")
        .await
        .expect("model loads")
}

async fn embedder(server: &MockLlamaServer) -> Arc<dyn EmbeddingModel> {
    embedder_with(base_options(server)).await
}

fn embeddings_input(server: &MockLlamaServer) -> Vec<Value> {
    let reqs = server.requests_to("/v1/embeddings");
    assert_eq!(reqs.len(), 1, "expected exactly one embeddings request");
    reqs[0].body["input"]
        .as_array()
        .expect("input is an array")
        .clone()
}

fn ok(result: uni_xervo::error::Result<EmbedResult>) -> EmbedResult {
    match result {
        Ok(r) => r,
        Err(e) => panic!("expected Ok, got {e:?}"),
    }
}

// ---------------------------------------------------------------------------
// Input planning
// ---------------------------------------------------------------------------

#[tokio::test]
async fn short_text_is_tokenized_and_sent_as_string() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;

    let r = ok(model.embed(&["hello"]).await);
    assert_eq!(r.vectors.len(), 1);
    assert_eq!(r.vectors[0].len(), DIMS as usize);

    // Every text is tokenized, however short; a fitting one needs one call.
    let tok = server.requests_to("/tokenize");
    assert_eq!(tok.len(), 1);
    assert_eq!(tok[0].body["add_special"], json!(true));
    assert_eq!(embeddings_input(&server), vec![json!("hello")]);
}

/// `/tokenize` handler imitating SentencePiece byte fallback: every
/// character becomes four byte tokens, wrapped in `<bos>`=2 … `<eos>`=1 when
/// special tokens are asked for, as Gemma does on build 13368.
fn tokenize_byte_fallback(req: &Value) -> RouteResponse {
    let content = req["content"].as_str().unwrap_or("");
    let add_special = req["add_special"].as_bool().unwrap_or(false);
    let mut tokens: Vec<u32> = Vec::new();
    if add_special {
        tokens.push(2);
    }
    for (i, _) in content.chars().enumerate() {
        tokens.extend((0..4).map(|b| 300 + (i * 4 + b) as u32));
    }
    if add_special {
        tokens.push(1);
    }
    RouteResponse::Json {
        status: 200,
        body: json!({ "tokens": tokens }),
    }
}

/// Three characters can be fourteen tokens, so no character count may skip
/// the tokenizer: the text is truncated instead of being rejected later.
#[tokio::test]
async fn few_characters_with_many_tokens_are_still_truncated() {
    let server = MockLlamaServer::start().await;
    server.on_tokenize(tokenize_byte_fallback);
    let model = embedder(&server).await;

    ok(model.embed(&["𓀀𓀁𓀂"]).await);

    let tok = server.requests_to("/tokenize");
    assert_eq!(tok.len(), 2, "with and without special tokens");
    assert_eq!(tok[0].body["add_special"], json!(true));
    assert_eq!(tok[1].body["add_special"], json!(false));
    let ids: Vec<u32> = serde_json::from_value(embeddings_input(&server)[0].clone()).unwrap();
    // <bos>, eight content ids, <eos>.
    assert_eq!(ids, vec![2, 300, 301, 302, 303, 304, 305, 306, 307, 1]);
}

#[tokio::test]
async fn max_minus_one_chars_tokenizes_and_truncates_to_token_array() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;
    let text = "123456789"; // 9 chars → 11 tokens with specials > 10

    ok(model.embed(&[text]).await);

    let tok = server.requests_to("/tokenize");
    assert_eq!(tok.len(), 2);
    assert_eq!(tok[0].body["content"], json!(text));
    assert_eq!(tok[0].body["add_special"], json!(true));
    assert_eq!(tok[0].body["parse_special"], json!(false));
    // Router mode dispatches /tokenize by model name.
    assert_eq!(tok[0].body["model"], json!(MODEL_ID));
    assert_eq!(tok[1].body["content"], json!(text));
    assert_eq!(tok[1].body["add_special"], json!(false));

    let input = embeddings_input(&server);
    let ids: Vec<u32> = serde_json::from_value(input[0].clone()).expect("token array");
    assert_eq!(ids.len(), MAX_TOKENS as usize);
    assert_eq!(ids[0], CLS);
    assert_eq!(*ids.last().unwrap(), SEP);
    let expected_content: Vec<u32> = (0..8).map(char_token).collect();
    assert_eq!(&ids[1..9], expected_content.as_slice());
}

#[tokio::test]
async fn text_that_fits_after_tokenizing_is_sent_as_string() {
    let server = MockLlamaServer::start().await;
    // Tokenizer says: exactly 10 tokens (fits) regardless of input.
    server.on_tokenize(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "tokens": (0..10).collect::<Vec<u32>>() }),
    });
    let model = embedder(&server).await;
    let text = "123456789";

    ok(model.embed(&[text]).await);
    assert_eq!(server.requests_to("/tokenize").len(), 1);
    assert_eq!(embeddings_input(&server), vec![json!(text)]);
}

#[tokio::test]
async fn exactly_max_plus_one_tokens_truncates() {
    let server = MockLlamaServer::start().await;
    // 11 ids with specials (0 … 10), 9 content ids (1 … 9) without.
    server.on_tokenize(|req| {
        let tokens: Vec<u32> = if req["add_special"] == json!(true) {
            (0..11).collect()
        } else {
            (1..10).collect()
        };
        RouteResponse::Json {
            status: 200,
            body: json!({ "tokens": tokens }),
        }
    });
    let model = embedder(&server).await;

    ok(model.embed(&["123456789"]).await);
    let input = embeddings_input(&server);
    assert_eq!(input[0], json!([0, 1, 2, 3, 4, 5, 6, 7, 8, 10]));
}

/// A tokenizer that adds only a leading special token: the last id is
/// content, so truncation keeps the leading ids and moves nothing to the end.
#[tokio::test]
async fn without_a_trailing_special_token_only_leading_ids_are_kept() {
    let server = MockLlamaServer::start().await;
    server.on_tokenize(|req| {
        let content = req["content"].as_str().unwrap_or("");
        let mut tokens: Vec<u32> = Vec::new();
        if req["add_special"] == json!(true) {
            tokens.push(2);
        }
        tokens.extend((0..content.chars().count()).map(char_token));
        RouteResponse::Json {
            status: 200,
            body: json!({ "tokens": tokens }),
        }
    });
    let model = embedder(&server).await;

    ok(model.embed(&["abcdefghijkl"]).await);
    let ids: Vec<u32> = serde_json::from_value(embeddings_input(&server)[0].clone()).unwrap();
    let mut expected = vec![2];
    expected.extend((0..9).map(char_token));
    assert_eq!(ids, expected);
}

#[tokio::test]
async fn empty_string_is_tokenized_and_sent_as_string() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;

    let r = ok(model.embed(&[""]).await);
    assert_eq!(r.vectors.len(), 1);
    assert_eq!(server.requests_to("/tokenize").len(), 1);
    assert_eq!(embeddings_input(&server), vec![json!("")]);
}

#[tokio::test]
async fn empty_slice_makes_no_requests() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;

    let r = ok(model.embed(&[]).await);
    assert!(r.vectors.is_empty());
    assert!(r.usage.is_none());
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn batch_preserves_order_with_mixed_short_and_long_inputs() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;
    let long_a = "a".repeat(40);
    let long_b = "b".repeat(30);

    let r = ok(model.embed(&["short", &long_a, "mid", &long_b]).await);

    // Wire shape: [string, array, string, array].
    let input = embeddings_input(&server);
    assert_eq!(input.len(), 4);
    assert_eq!(input[0], json!("short"));
    assert!(input[1].is_array());
    assert_eq!(input[2], json!("mid"));
    assert!(input[3].is_array());
    // Four tokenize calls with specials, two more without for the long ones.
    assert_eq!(server.requests_to("/tokenize").len(), 6);

    // Echo handler encodes the position into each vector.
    assert_eq!(r.vectors.len(), 4);
    for (i, v) in r.vectors.iter().enumerate() {
        assert!(v.iter().all(|x| *x == i as f32), "vector {i} = {v:?}");
    }
    let usage = r.usage.expect("usage propagated");
    assert_eq!(usage.prompt_tokens, 12);
    assert_eq!(usage.total_tokens, 12);
    assert_eq!(usage.completion_tokens, 0);
}

#[tokio::test]
async fn request_body_carries_model_id() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;
    ok(model.embed(&["x"]).await);
    let reqs = server.requests_to("/v1/embeddings");
    assert_eq!(reqs[0].body["model"], json!(MODEL_ID));
    assert_eq!(reqs[0].header("content-type"), Some("application/json"));
}

// ---------------------------------------------------------------------------
// Batching and Matryoshka sizes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn large_batches_are_split_into_ordered_sequential_chunks() {
    let server = MockLlamaServer::start().await;
    let mut options = base_options(&server);
    options["max_batch_inputs"] = json!(2);
    let model = embedder_with(options).await;
    let long = "x".repeat(40);

    let texts = ["a", "b", long.as_str(), "d", "e"];
    let r = ok(model.embed(&texts).await);

    // 5 inputs at 2 per request: chunks of 2, 2 and 1, in order.
    let reqs = server.requests_to("/v1/embeddings");
    let sizes: Vec<usize> = reqs
        .iter()
        .map(|r| r.body["input"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, vec![2, 2, 1]);
    assert_eq!(reqs[0].body["input"], json!(["a", "b"]));
    assert!(reqs[1].body["input"][0].is_array(), "long text truncated");
    assert_eq!(reqs[1].body["input"][1], json!("d"));
    assert_eq!(reqs[2].body["input"], json!(["e"]));
    // Each chunk's tokenize calls happen before its own embeddings call;
    // the long text is tokenized a second time without special tokens.
    let paths: Vec<String> = server.requests().into_iter().map(|r| r.path).collect();
    assert_eq!(
        paths,
        vec![
            "/tokenize",
            "/tokenize",
            "/v1/embeddings",
            "/tokenize",
            "/tokenize",
            "/tokenize",
            "/v1/embeddings",
            "/tokenize",
            "/v1/embeddings"
        ]
    );

    // One vector per input; the echo handler numbers vectors per request.
    assert_eq!(r.vectors.len(), 5);
    let firsts: Vec<f32> = r.vectors.iter().map(|v| v[0]).collect();
    assert_eq!(firsts, vec![0.0, 1.0, 0.0, 1.0, 0.0]);
    // Usage is summed over the three requests (3 tokens per input).
    let usage = r.usage.expect("usage");
    assert_eq!(usage.prompt_tokens, 15);
    assert_eq!(usage.total_tokens, 15);
}

#[tokio::test]
async fn the_default_batch_is_eight_inputs() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;
    let texts: Vec<String> = (0..9).map(|i| format!("t{i}")).collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let r = ok(model.embed(&refs).await);
    assert_eq!(r.vectors.len(), 9);
    let sizes: Vec<usize> = server
        .requests_to("/v1/embeddings")
        .iter()
        .map(|r| r.body["input"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, vec![8, 1]);
}

#[tokio::test]
async fn a_failing_chunk_stops_the_batch() {
    let server = MockLlamaServer::start().await;
    let mut calls = 0;
    server.on_embeddings(move |req| {
        calls += 1;
        if calls == 2 {
            RouteResponse::Json {
                status: 500,
                body: llama_error(500, TOO_LARGE_MESSAGE, "server_error"),
            }
        } else {
            (embeddings_echo(DIMS as usize))(req)
        }
    });
    let mut options = base_options(&server);
    options["max_batch_inputs"] = json!(1);
    let model = embedder_with(options).await;

    let err = model.embed(&["a", "b", "c"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    // The error names the inputs the failing chunk covered.
    assert!(err.to_string().contains("inputs 1..2 of 3"), "{err}");
    assert_eq!(server.requests_to("/v1/embeddings").len(), 2);
}

/// A wrong width in a later chunk names the caller's index, not the index
/// within the chunk.
#[tokio::test]
async fn a_wrong_width_in_a_later_chunk_names_the_callers_index() {
    let server = MockLlamaServer::start().await;
    let mut calls = 0;
    server.on_embeddings(move |req| {
        calls += 1;
        let n = req["input"].as_array().unwrap().len();
        let width = if calls == 2 { 3 } else { DIMS as usize };
        RouteResponse::Json {
            status: 200,
            body: json!({
                "data": (0..n).map(|i| json!({ "index": i, "embedding": vec![0.5; width] })).collect::<Vec<_>>()
            }),
        }
    });
    let mut options = base_options(&server);
    options["max_batch_inputs"] = json!(2);
    let model = embedder_with(options).await;

    let err = model
        .embed(&["a", "b", "c", "d", "e"])
        .await
        .expect_err("must fail");
    let msg = err.to_string();
    assert!(msg.contains("index 2"), "{msg}");
    assert!(msg.contains("inputs 2..4 of 5"), "{msg}");
}

/// Matryoshka: vectors are cut to `output_dimensions`, renormalized, and
/// `dimensions()` reports the cut width.
#[tokio::test]
async fn output_dimensions_cuts_and_renormalizes() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 200,
        body: json!({
            "data": [{ "index": 0, "embedding": [3.0, 4.0, 100.0, 100.0] }],
        }),
    });
    let mut options = base_options(&server);
    options["output_dimensions"] = json!(2);
    let model = embedder_with(options).await;
    assert_eq!(model.dimensions(), 2);

    let r = ok(model.embed(&["x"]).await);
    assert_eq!(r.vectors.len(), 1);
    let v = &r.vectors[0];
    assert_eq!(v.len(), 2);
    assert!(
        (v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6,
        "{v:?}"
    );
}

#[tokio::test]
async fn output_dimensions_still_checks_the_server_width() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(embeddings_echo(3)); // server says 3, alias says 4
    let mut options = base_options(&server);
    options["output_dimensions"] = json!(2);
    let model = embedder_with(options).await;
    let err = model.embed(&["x"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::ApiError(_)), "{err:?}");
    assert!(err.to_string().contains("embedding_dimensions"), "{err}");
}

#[tokio::test]
async fn without_output_dimensions_vectors_are_returned_unchanged() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;
    assert_eq!(model.dimensions(), DIMS as u32);
    let r = ok(model.embed(&["a", "b"]).await);
    assert_eq!(r.vectors[1], vec![1.0; DIMS as usize]);
}

// ---------------------------------------------------------------------------
// Response decoding
// ---------------------------------------------------------------------------

#[tokio::test]
async fn out_of_order_index_is_honoured() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "data": [
            { "index": 1, "embedding": [1.0, 1.0, 1.0, 1.0] },
            { "index": 0, "embedding": [0.0, 0.0, 0.0, 0.0] },
        ]}),
    });
    let model = embedder(&server).await;
    let r = ok(model.embed(&["a", "b"]).await);
    assert_eq!(r.vectors[0], vec![0.0; 4]);
    assert_eq!(r.vectors[1], vec![1.0; 4]);
}

#[tokio::test]
async fn missing_index_falls_back_to_positional() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "data": [
            { "embedding": [5.0, 5.0, 5.0, 5.0] },
            { "embedding": [6.0, 6.0, 6.0, 6.0] },
        ]}),
    });
    let model = embedder(&server).await;
    let r = ok(model.embed(&["a", "b"]).await);
    assert_eq!(r.vectors[0], vec![5.0; 4]);
    assert_eq!(r.vectors[1], vec![6.0; 4]);
    assert!(r.usage.is_none());
}

#[tokio::test]
async fn wrong_dimension_is_an_error_naming_the_option() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "data": [{ "index": 0, "embedding": [1.0, 2.0, 3.0] }] }),
    });
    let model = embedder(&server).await;
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::ApiError(_)), "{err:?}");
    let msg = err.to_string();
    assert!(
        msg.contains("3-dimensional") && msg.contains("expected 4"),
        "{msg}"
    );
    assert!(msg.contains("embedding_dimensions"), "{msg}");
}

#[tokio::test]
async fn missing_data_count_mismatch_and_non_numeric_are_api_errors() {
    let cases: Vec<(Value, &str)> = vec![
        (json!({ "object": "list" }), "missing 'data'"),
        (
            json!({ "data": [{ "index": 0, "embedding": [1.0, 1.0, 1.0, 1.0] }] }),
            "expected 2 embeddings, got 1",
        ),
        (
            json!({ "data": [
                { "index": 0, "embedding": [1.0, "x", 1.0, 1.0] },
                { "index": 1, "embedding": [1.0, 1.0, 1.0, 1.0] },
            ]}),
            "is not a number",
        ),
    ];
    for (body, needle) in cases {
        let server = MockLlamaServer::start().await;
        let b = body.clone();
        server.on_embeddings(move |_| RouteResponse::Json {
            status: 200,
            body: b.clone(),
        });
        let model = embedder(&server).await;
        let err = model.embed(&["a", "b"]).await.expect_err("must fail");
        assert!(matches!(err, RuntimeError::ApiError(_)), "{err:?}");
        assert!(err.to_string().contains(needle), "{err} lacks {needle}");
    }
}

#[tokio::test]
async fn malformed_json_body_is_an_api_error() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Raw {
        status: 200,
        body: "{not json".to_string(),
    });
    let model = embedder(&server).await;
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::ApiError(_)), "{err:?}");
    assert!(err.to_string().contains("malformed JSON"), "{err}");
}

#[tokio::test]
async fn tokenize_response_without_tokens_array_is_an_api_error() {
    let server = MockLlamaServer::start().await;
    server.on_tokenize(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "tokens": [1, "two", 3] }),
    });
    let model = embedder(&server).await;
    let err = model.embed(&["123456789"]).await.expect_err("must fail");
    assert!(err.to_string().contains("/tokenize"), "{err}");
}

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

#[tokio::test]
async fn http_500_too_large_maps_to_inference_error_not_retryable() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Raw {
        status: 500,
        body: TOO_LARGE_BODY.to_string(),
    });
    let model = embedder(&server).await;
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    assert!(!err.is_retryable());
    let msg = err.to_string();
    assert!(msg.contains("max_input_tokens=10"), "{msg}");
    assert!(msg.contains("too large to process"), "{msg}");
}

#[tokio::test]
async fn http_400_exceed_context_maps_to_inference_error() {
    // The body build 13368 sends when an input exceeds one slot's context.
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Raw {
        status: 400,
        body: EXCEED_CONTEXT_BODY.to_string(),
    });
    let model = embedder(&server).await;
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    assert!(!err.is_retryable());
    let msg = err.to_string();
    assert!(msg.contains("larger than the max context size"), "{msg}");
    assert!(msg.contains("max_input_tokens=10"), "{msg}");
    assert!(msg.contains("--parallel"), "{msg}");

    // The legacy body is still recognised.
    server.on_embeddings(|_| RouteResponse::Json {
        status: 400,
        body: llama_error(400, LEGACY_EXCEED_CONTEXT_MESSAGE, "exceed_context_size"),
    });
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
}

/// Predicate checking that an error has the expected variant.
type ErrorCheck = fn(&RuntimeError) -> bool;

#[tokio::test]
async fn other_http_errors_map_like_remote_providers() {
    let cases: Vec<(u16, Value, ErrorCheck)> = vec![
        (500, llama_error(500, "boom", "server_error"), |e| {
            matches!(e, RuntimeError::Unavailable)
        }),
        (503, json!({}), |e| matches!(e, RuntimeError::Unavailable)),
        (
            401,
            llama_error(401, "Invalid API Key", "authentication_error"),
            |e| matches!(e, RuntimeError::Unauthorized),
        ),
        (429, json!({}), |e| matches!(e, RuntimeError::RateLimited)),
        (408, json!({}), |e| matches!(e, RuntimeError::Timeout)),
        (
            404,
            llama_error(404, "no route", "not_found_error"),
            |e| matches!(e, RuntimeError::ApiError(m) if m.contains("404") && m.contains("no route")),
        ),
    ];
    for (status, body, check) in cases {
        let server = MockLlamaServer::start().await;
        let b = body.clone();
        server.on_embeddings(move |_| RouteResponse::Json {
            status,
            body: b.clone(),
        });
        let model = embedder(&server).await;
        let err = model.embed(&["a"]).await.expect_err("must fail");
        assert!(check(&err), "status {status}: {err:?}");
    }
}

#[tokio::test]
async fn tokenize_route_failures_are_mapped_too() {
    let server = MockLlamaServer::start().await;
    server.on_tokenize(|_| RouteResponse::Json {
        status: 500,
        body: llama_error(500, TOO_LARGE_MESSAGE, "server_error"),
    });
    let model = embedder(&server).await;
    let err = model.embed(&["123456789"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    assert!(server.requests_to("/v1/embeddings").is_empty());

    server.on_tokenize(|_| RouteResponse::Json {
        status: 401,
        body: json!({}),
    });
    let err = model.embed(&["123456789"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Unauthorized), "{err:?}");
}

#[tokio::test]
async fn hanging_embeddings_route_times_out() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Hang);
    let mut options = base_options(&server);
    options["request_timeout_secs"] = json!(1);
    let model = embedder_with(options).await;

    let started = Instant::now();
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Timeout), "{err:?}");
    assert!(err.is_retryable());
    let elapsed = started.elapsed();
    assert!(elapsed >= Duration::from_millis(900), "{elapsed:?}");
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
}

#[tokio::test]
async fn hanging_tokenize_route_times_out() {
    let server = MockLlamaServer::start().await;
    server.on_tokenize(|_| RouteResponse::Hang);
    let mut options = base_options(&server);
    options["request_timeout_secs"] = json!(1);
    let model = embedder_with(options).await;

    let err = model.embed(&["123456789"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Timeout), "{err:?}");
    assert!(server.requests_to("/v1/embeddings").is_empty());
}

#[tokio::test]
async fn input_size_rejections_do_not_trip_the_circuit_breaker() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Raw {
        status: 500,
        body: TOO_LARGE_BODY.to_string(),
    });
    let model = embedder(&server).await;

    for _ in 0..6 {
        let err = model.embed(&["a"]).await.expect_err("must fail");
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    }
    // Every call reached the server: the breaker stayed closed.
    assert_eq!(server.requests_to("/v1/embeddings").len(), 6);
}

#[tokio::test]
async fn plain_server_errors_do_trip_the_circuit_breaker() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 500,
        body: llama_error(500, "boom", "server_error"),
    });
    let model = embedder(&server).await;

    for _ in 0..5 {
        let err = model.embed(&["a"]).await.expect_err("must fail");
        assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    }
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    // Sixth call was short-circuited without touching the server.
    assert_eq!(server.requests_to("/v1/embeddings").len(), 5);
}

/// Every deterministic rejection, sent more times than the breaker's
/// threshold (5): none is retryable, and every call still reaches the server.
#[tokio::test]
async fn deterministic_rejections_keep_the_breaker_closed() {
    let cases: Vec<(u16, &str, ErrorCheck, &str)> = vec![
        (
            400,
            EXCEED_CONTEXT_BODY,
            |e| matches!(e, RuntimeError::InferenceError(_)),
            "larger than the max context size",
        ),
        (
            500,
            TOO_LARGE_BODY,
            |e| matches!(e, RuntimeError::InferenceError(_)),
            "too large to process",
        ),
        (
            400,
            PRIVATE_HOST_BODY,
            |e| matches!(e, RuntimeError::ApiError(_)),
            "host is not a public address",
        ),
        (
            413,
            "<html><body>413 Request Entity Too Large</body></html>",
            |e| matches!(e, RuntimeError::ApiError(_)),
            "max_batch_inputs",
        ),
    ];
    for (status, body, check, needle) in cases {
        let server = MockLlamaServer::start().await;
        let body = body.to_string();
        server.on_embeddings(move |_| RouteResponse::Raw {
            status,
            body: body.clone(),
        });
        let model = embedder(&server).await;
        for _ in 0..7 {
            let err = model.embed(&["a"]).await.expect_err("must fail");
            assert!(check(&err), "status {status}: {err:?}");
            assert!(!err.is_retryable(), "status {status}: {err:?}");
            assert!(err.to_string().contains(needle), "status {status}: {err}");
        }
        assert_eq!(
            server.requests_to("/v1/embeddings").len(),
            7,
            "status {status}: the breaker opened"
        );
    }
}

/// Several chunks in one call: each chunk is its own breaker call, so five
/// failing chunks open the breaker and later calls are short-circuited, while
/// deterministic chunk failures never do.
#[tokio::test]
async fn the_breaker_counts_each_chunk_of_one_call() {
    let server = MockLlamaServer::start().await;
    let mut calls = 0;
    // The first chunk succeeds, the second fails with a plain 500.
    server.on_embeddings(move |req| {
        calls += 1;
        if calls % 2 == 0 {
            RouteResponse::Json {
                status: 500,
                body: llama_error(500, "boom", "server_error"),
            }
        } else {
            (embeddings_echo(DIMS as usize))(req)
        }
    });
    let mut options = base_options(&server);
    options["max_batch_inputs"] = json!(2);
    let model = embedder_with(options).await;

    // Each call: chunk 1 succeeds (resetting the count), chunk 2 fails.
    for _ in 0..6 {
        let err = model
            .embed(&["a", "b", "c", "d", "e"])
            .await
            .expect_err("must fail");
        assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    }
    // Two chunks reached the server per call, and the third never ran.
    assert_eq!(server.requests_to("/v1/embeddings").len(), 12);

    // Now every chunk fails: five failing chunks open the breaker.
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 503,
        body: json!({}),
    });
    let mut options = base_options(&server);
    options["max_batch_inputs"] = json!(1);
    let model = embedder_with(options).await;
    for _ in 0..5 {
        let _ = model.embed(&["a", "b"]).await.expect_err("must fail");
    }
    let err = model.embed(&["a", "b"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    assert_eq!(server.requests_to("/v1/embeddings").len(), 5);

    // Deterministic chunk failures over many chunks leave it closed.
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Raw {
        status: 400,
        body: EXCEED_CONTEXT_BODY.to_string(),
    });
    let mut options = base_options(&server);
    options["max_batch_inputs"] = json!(1);
    let model = embedder_with(options).await;
    for i in 0..7 {
        let err = model.embed(&["a", "b"]).await.expect_err("must fail");
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
        assert!(
            err.to_string().contains("inputs 0..1 of 2"),
            "call {i}: {err}"
        );
    }
    assert_eq!(server.requests_to("/v1/embeddings").len(), 7);
}

/// A refused connection is the server being down: retryable, and counted.
#[tokio::test]
async fn a_refused_connection_is_unavailable_and_counts_against_the_breaker() {
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let model = embedder_with(json!({
        "base_url": format!("http://127.0.0.1:{port}/v1"),
        "max_input_tokens": MAX_TOKENS,
        "embedding_dimensions": DIMS,
    }))
    .await;
    for _ in 0..5 {
        let err = model.embed(&["a"]).await.expect_err("must fail");
        assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
        assert!(err.is_retryable());
    }
    // Now a server appears on that port, but the breaker is open.
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await;
    let started = Instant::now();
    let err = model.embed(&["a"]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    assert!(started.elapsed() < Duration::from_millis(500));
    drop(listener);
}

// ---------------------------------------------------------------------------
// Auth and URLs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn no_api_key_env_means_no_authorization_header() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await;
    ok(model.embed(&["short", "123456789"]).await);
    for req in server.requests() {
        assert!(req.header("authorization").is_none(), "{req:?}");
    }
}

#[tokio::test]
async fn api_key_env_sends_bearer_on_both_routes() {
    let _lock = ENV_LOCK.lock().await;
    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::set_var("LLAMACPP_TEST_API_KEY", "sekrit") };

    let server = MockLlamaServer::start().await;
    let mut options = base_options(&server);
    options["api_key_env"] = json!("LLAMACPP_TEST_API_KEY");
    let model = embedder_with(options).await;
    ok(model.embed(&["short", "123456789"]).await);

    let tok = server.requests_to("/tokenize");
    let emb = server.requests_to("/v1/embeddings");
    // Both texts with special tokens, the long one again without.
    assert_eq!(tok.len(), 3);
    assert_eq!(emb.len(), 1);
    for req in &tok {
        assert_eq!(req.header("authorization"), Some("Bearer sekrit"));
    }
    assert_eq!(emb[0].header("authorization"), Some("Bearer sekrit"));

    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::remove_var("LLAMACPP_TEST_API_KEY") };
}

#[tokio::test]
async fn api_key_env_missing_fails_at_load() {
    let _lock = ENV_LOCK.lock().await;
    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::remove_var("LLAMACPP_TEST_MISSING_KEY") };

    let server = MockLlamaServer::start().await;
    let mut options = base_options(&server);
    options["api_key_env"] = json!("LLAMACPP_TEST_MISSING_KEY");
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec(ModelTask::Embed, options)])
        .build()
        .await
        .expect("validation passes; env is checked at load");
    let err = match runtime.embedding("embed/llamacpp").await {
        Ok(_) => panic!("load must fail"),
        Err(e) => e,
    };
    assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
    assert!(
        err.to_string().contains("LLAMACPP_TEST_MISSING_KEY"),
        "{err}"
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn tokenizer_base_url_defaults_to_base_url_without_v1() {
    let server = MockLlamaServer::start().await;
    let model = embedder(&server).await; // base_url = {root}/v1, no tokenizer_base_url
    ok(model.embed(&["123456789"]).await);
    assert_eq!(server.requests_to("/tokenize").len(), 2);
    assert_eq!(server.requests_to("/v1/embeddings").len(), 1);
}

#[tokio::test]
async fn explicit_tokenizer_base_url_routes_tokenize_elsewhere() {
    let embed_server = MockLlamaServer::start().await;
    let tok_server = MockLlamaServer::start().await;
    tok_server.on_tokenize(tokenize_by_chars());
    embed_server.on_embeddings(embeddings_echo(DIMS as usize));

    let mut options = base_options(&embed_server);
    options["tokenizer_base_url"] = json!(tok_server.root_url());
    let model = embedder_with(options).await;
    ok(model.embed(&["123456789"]).await);

    assert_eq!(tok_server.requests_to("/tokenize").len(), 2);
    assert!(tok_server.requests_to("/v1/embeddings").is_empty());
    assert!(embed_server.requests_to("/tokenize").is_empty());
    assert_eq!(embed_server.requests_to("/v1/embeddings").len(), 1);
}

// ---------------------------------------------------------------------------
// Capability
// ---------------------------------------------------------------------------

#[tokio::test]
async fn an_unsupported_task_is_rejected_at_catalog_validation() {
    let server = MockLlamaServer::start().await;
    let result = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec(ModelTask::Raw, base_options(&server))])
        .build()
        .await;
    let err = match result {
        Ok(_) => panic!("must fail"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains(
            "supports 'embed', 'generate', 'rerank', 'document_extract', 'embed_multimodal'"
        ),
        "{err}"
    );
}

/// What the error for an embed-only key names: `embedding_dimensions` is
/// shared by both embed tasks, the rest belong to `embed` alone.
fn embed_only_needle(key: &str) -> &'static str {
    if key == "embedding_dimensions" {
        "applies only to tasks 'embed', 'embed_multimodal'"
    } else {
        "applies only to task 'embed'"
    }
}

// ---------------------------------------------------------------------------
// Generation — /v1/chat/completions
// ---------------------------------------------------------------------------

const GEN_ALIAS: &str = "gen/llamacpp";
const GEN_MODEL_ID: &str = "SmolVLM-500M-Instruct";

/// A generation alias. Note the absence of `max_input_tokens` and
/// `embedding_dimensions`: they are embed-only, and the validator rejects them
/// here (see `generate_alias_rejects_embed_only_options`).
fn gen_spec(server: &MockLlamaServer) -> ModelAliasSpec {
    ModelAliasSpec {
        alias: GEN_ALIAS.to_string(),
        task: ModelTask::Generate,
        provider_id: "remote/llamacpp".to_string(),
        model_id: GEN_MODEL_ID.to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: json!({ "base_url": server.base_url() }),
    }
}

async fn generator(server: &MockLlamaServer) -> Arc<dyn GeneratorModel> {
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![gen_spec(server)])
        .build()
        .await
        .expect("runtime builds");
    runtime.generator(GEN_ALIAS).await.expect("generator loads")
}

#[tokio::test]
async fn generation_posts_to_chat_completions_and_maps_text_and_usage() {
    let server = MockLlamaServer::start().await;
    server.on_chat(|_| RouteResponse::Json {
        status: 200,
        body: chat_completion("the whole earth", 41, 4),
    });

    let model = generator(&server).await;
    let result = model
        .generate(
            &[Message::user("describe it")],
            GenerationOptions::default(),
        )
        .await
        .expect("generates");

    assert_eq!(result.text, "the whole earth");
    assert!(result.images.is_empty());
    assert!(result.audio.is_none());
    let usage = result.usage.expect("usage reported");
    assert_eq!(
        (
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens
        ),
        (41, 4, 45)
    );

    let requests = server.requests_to("/v1/chat/completions");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].body["model"], json!(GEN_MODEL_ID));
    assert_eq!(requests[0].body["stream"], json!(false));
}

#[tokio::test]
async fn generation_sends_only_the_sampling_options_that_are_set() {
    let server = MockLlamaServer::start().await;
    server.on_chat(chat_echo());
    let model = generator(&server).await;

    model
        .generate(&[Message::user("hi")], GenerationOptions::default())
        .await
        .expect("generates");
    let body = &server.requests_to("/v1/chat/completions")[0].body;
    for key in ["max_tokens", "temperature", "top_p"] {
        assert!(body.get(key).is_none(), "{key} should be absent: {body}");
    }

    model
        .generate(
            &[Message::user("hi")],
            GenerationOptions {
                max_tokens: Some(32),
                temperature: Some(0.5),
                top_p: Some(0.75),
                width: Some(512),
                height: Some(512),
            },
        )
        .await
        .expect("generates");
    let body = &server.requests_to("/v1/chat/completions")[1].body;
    assert_eq!(body["max_tokens"], json!(32));
    assert_eq!(body["temperature"], json!(0.5));
    assert_eq!(body["top_p"], json!(0.75));
    // Diffusion-only knobs must not reach a chat server.
    assert!(body.get("width").is_none(), "{body}");
    assert!(body.get("height").is_none(), "{body}");
}

#[tokio::test]
async fn text_only_messages_reach_the_server_as_plain_strings() {
    let server = MockLlamaServer::start().await;
    server.on_chat(chat_echo());
    let model = generator(&server).await;

    model
        .generate(
            &[Message::system("be terse"), Message::user("hi")],
            GenerationOptions::default(),
        )
        .await
        .expect("generates");

    let messages = server.requests_to("/v1/chat/completions")[0].body["messages"].clone();
    assert_eq!(
        messages,
        json!([
            { "role": "system", "content": "be terse" },
            { "role": "user", "content": "hi" },
        ])
    );
}

#[tokio::test]
async fn an_image_block_reaches_the_server_as_a_data_uri_content_part() {
    let server = MockLlamaServer::start().await;
    server.on_chat(chat_echo());
    let model = generator(&server).await;

    // The echo handler reports what it received, so a dropped image — the bug
    // this provider was built around — would come back as "describe" alone.
    let result = model
        .generate(
            &[Message {
                role: MessageRole::User,
                content: vec![
                    ContentBlock::Text("describe".into()),
                    ContentBlock::Image(ImageInput::Bytes {
                        data: vec![0xDE, 0xAD, 0xBE, 0xEF],
                        media_type: "image/jpeg".into(),
                    }),
                ],
            }],
            GenerationOptions::default(),
        )
        .await
        .expect("generates");
    assert_eq!(result.text, "describe <image>");

    let parts = server.requests_to("/v1/chat/completions")[0].body["messages"][0]["content"]
        .as_array()
        .expect("content is a parts array")
        .clone();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0], json!({ "type": "text", "text": "describe" }));
    assert_eq!(
        parts[1],
        json!({
            "type": "image_url",
            "image_url": { "url": "data:image/jpeg;base64,3q2+7w==" },
        })
    );
}

#[tokio::test]
async fn an_image_url_is_passed_through_verbatim() {
    let server = MockLlamaServer::start().await;
    server.on_chat(chat_echo());
    let model = generator(&server).await;

    model
        .generate(
            &[Message {
                role: MessageRole::User,
                content: vec![ContentBlock::Image(ImageInput::Url(
                    "https://example.invalid/earthrise.jpg".into(),
                ))],
            }],
            GenerationOptions::default(),
        )
        .await
        .expect("generates");

    let parts =
        server.requests_to("/v1/chat/completions")[0].body["messages"][0]["content"].clone();
    assert_eq!(
        parts[0]["image_url"]["url"],
        json!("https://example.invalid/earthrise.jpg")
    );
}

#[tokio::test]
async fn generation_sends_the_bearer_token_when_configured() {
    let _lock = ENV_LOCK.lock().await;
    let server = MockLlamaServer::start().await;
    server.on_chat(chat_echo());

    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::set_var("UNI_XERVO_LLAMACPP_CHAT_KEY", "sekrit") };
    let mut spec = gen_spec(&server);
    spec.options["api_key_env"] = json!("UNI_XERVO_LLAMACPP_CHAT_KEY");
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec])
        .build()
        .await
        .expect("runtime builds");
    let model = runtime.generator(GEN_ALIAS).await.expect("loads");
    model
        .generate(&[Message::user("hi")], GenerationOptions::default())
        .await
        .expect("generates");
    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::remove_var("UNI_XERVO_LLAMACPP_CHAT_KEY") };

    assert_eq!(
        server.requests_to("/v1/chat/completions")[0].header("authorization"),
        Some("Bearer sekrit")
    );
}

/// Generation shares the classifier and the breaker rule: an image sent to a
/// server without `--mmproj` is a permanent `InferenceError`, and repeating
/// it past the breaker's threshold never opens the breaker.
#[tokio::test]
async fn an_image_sent_to_a_text_only_chat_server_is_not_retryable() {
    let server = MockLlamaServer::start().await;
    server.on_chat(|_| RouteResponse::Raw {
        status: 500,
        body: NO_MMPROJ_BODY.to_string(),
    });
    let model = generator(&server).await;
    for _ in 0..7 {
        let err = model
            .generate(&[Message::user("hi")], GenerationOptions::default())
            .await
            .expect_err("must fail");
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
        assert!(!err.is_retryable(), "{err:?}");
        assert!(err.to_string().contains("mmproj"), "{err}");
    }
    assert_eq!(server.requests_to("/v1/chat/completions").len(), 7);
}

#[tokio::test]
async fn a_context_overflow_during_generation_is_not_retryable() {
    let server = MockLlamaServer::start().await;
    server.on_chat(|_| RouteResponse::Raw {
        status: 400,
        body: EXCEED_CONTEXT_BODY.to_string(),
    });
    let model = generator(&server).await;

    let err = model
        .generate(&[Message::user("hi")], GenerationOptions::default())
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    assert!(!err.is_retryable(), "{err:?}");
    // Generation has no `max_input_tokens`, so the advice names server flags.
    let msg = err.to_string();
    assert!(!msg.contains("max_input_tokens"), "{msg}");
    assert!(msg.contains("--ctx-size"), "{msg}");
}

#[tokio::test]
async fn a_generation_response_without_choices_is_an_api_error() {
    let server = MockLlamaServer::start().await;
    server.on_chat(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "object": "chat.completion" }),
    });
    let model = generator(&server).await;

    let err = model
        .generate(&[Message::user("hi")], GenerationOptions::default())
        .await
        .expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::ApiError(ref m) if m.contains("choices")),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_hung_chat_request_times_out_at_the_configured_timeout() {
    let server = MockLlamaServer::start().await;
    server.on_chat(|_| RouteResponse::Hang);

    let mut spec = gen_spec(&server);
    spec.options["request_timeout_secs"] = json!(1);
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec])
        .build()
        .await
        .expect("runtime builds");
    let model = runtime.generator(GEN_ALIAS).await.expect("loads");

    let started = Instant::now();
    let err = model
        .generate(&[Message::user("hi")], GenerationOptions::default())
        .await
        .expect_err("must time out");
    assert!(matches!(err, RuntimeError::Timeout), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(10), "took too long");
}

#[tokio::test]
async fn generate_alias_rejects_embed_only_options() {
    let server = MockLlamaServer::start().await;
    for key in [
        "max_input_tokens",
        "embedding_dimensions",
        "tokenizer_base_url",
    ] {
        let mut spec = gen_spec(&server);
        spec.options[key] = json!(512);
        let result = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![spec])
            .build()
            .await;
        let err = match result {
            Ok(_) => panic!("{key} must be rejected for generate"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains(embed_only_needle(key)),
            "{key}: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// Rerank — /v1/rerank
// ---------------------------------------------------------------------------

const RERANK_ALIAS: &str = "rerank/llamacpp";
const RERANK_MODEL_ID: &str = "jina-reranker-v1-tiny-en";

fn rerank_spec(server: &MockLlamaServer) -> ModelAliasSpec {
    ModelAliasSpec {
        alias: RERANK_ALIAS.to_string(),
        task: ModelTask::Rerank,
        provider_id: "remote/llamacpp".to_string(),
        model_id: RERANK_MODEL_ID.to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: json!({ "base_url": server.base_url() }),
    }
}

async fn reranker_from(spec: ModelAliasSpec) -> Arc<dyn RerankerModel> {
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec])
        .build()
        .await
        .expect("runtime builds");
    runtime
        .reranker(RERANK_ALIAS)
        .await
        .expect("reranker loads")
}

async fn reranker(server: &MockLlamaServer) -> Arc<dyn RerankerModel> {
    reranker_from(rerank_spec(server)).await
}

#[tokio::test]
async fn rerank_posts_the_documents_form_and_omits_top_n() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(rerank_by_position());
    let model = reranker(&server).await;

    let scored = model
        .rerank(
            "what is the capital of France?",
            &["alpha", "beta", "gamma"],
        )
        .await
        .expect("reranks");
    assert_eq!(scored.len(), 3);

    let requests = server.requests_to("/v1/rerank");
    assert_eq!(requests.len(), 1);
    let body = &requests[0].body;
    assert_eq!(body["model"], json!(RERANK_MODEL_ID));
    assert_eq!(body["query"], json!("what is the capital of France?"));
    assert_eq!(body["documents"], json!(["alpha", "beta", "gamma"]));
    // `top_n` would truncate; the trait contracts to score every document.
    assert!(body.get("top_n").is_none(), "{body}");
    // We always send `documents`, never `texts` — that choice is what fixes
    // the response shape.
    assert!(body.get("texts").is_none(), "{body}");
}

#[tokio::test]
async fn rerank_maps_indices_back_to_the_original_order() {
    let server = MockLlamaServer::start().await;
    // Deliberately shuffled, with the middle document the best match.
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: jina_rerank(vec![
            json!({ "index": 1, "relevance_score": 0.91 }),
            json!({ "index": 2, "relevance_score": 0.42 }),
            json!({ "index": 0, "relevance_score": 0.03 }),
        ]),
    });
    let model = reranker(&server).await;

    let scored = model
        .rerank("q", &["irrelevant", "the answer", "related"])
        .await
        .expect("reranks");
    assert_eq!(
        scored.iter().map(|d| d.index).collect::<Vec<_>>(),
        [1, 2, 0]
    );
    assert!((scored[0].score - 0.91).abs() < 1e-6);
    // `text` is never populated: the caller already holds the originals.
    assert!(scored.iter().all(|d| d.text.is_none()));
}

#[tokio::test]
async fn rerank_accepts_the_bare_array_tei_shape_too() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: tei_rerank(vec![
            json!({ "index": 1, "score": 0.8 }),
            json!({ "index": 0, "score": 0.2 }),
        ]),
    });
    let model = reranker(&server).await;

    let scored = model.rerank("q", &["a", "b"]).await.expect("reranks");
    assert_eq!(scored.iter().map(|d| d.index).collect::<Vec<_>>(), [1, 0]);
}

#[tokio::test]
async fn rerank_sorts_descending_even_when_the_server_does_not() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: jina_rerank(vec![
            json!({ "index": 0, "relevance_score": 0.1 }),
            json!({ "index": 1, "relevance_score": 0.9 }),
        ]),
    });
    let model = reranker(&server).await;

    let scored = model.rerank("q", &["a", "b"]).await.expect("reranks");
    assert_eq!(scored[0].index, 1);
    assert!(scored[0].score > scored[1].score);
}

#[tokio::test]
async fn reranking_no_documents_never_reaches_the_server() {
    let server = MockLlamaServer::start().await;
    let model = reranker(&server).await;

    // A real llama-server answers an empty `documents` array with HTTP 400.
    let scored = model.rerank("q", &[]).await.expect("reranks");
    assert!(scored.is_empty());
    assert!(server.requests_to("/v1/rerank").is_empty());
}

#[tokio::test]
async fn an_out_of_range_rerank_index_is_rejected() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: jina_rerank(vec![
            json!({ "index": 0, "relevance_score": 0.5 }),
            json!({ "index": 9, "relevance_score": 0.4 }),
        ]),
    });
    let model = reranker(&server).await;

    let err = model.rerank("q", &["a", "b"]).await.expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::ApiError(ref m) if m.contains("index 9")),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_duplicate_rerank_index_is_rejected() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: jina_rerank(vec![
            json!({ "index": 0, "relevance_score": 0.5 }),
            json!({ "index": 0, "relevance_score": 0.4 }),
        ]),
    });
    let model = reranker(&server).await;

    let err = model.rerank("q", &["a", "b"]).await.expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::ApiError(ref m) if m.contains("more than once")),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_dropped_rerank_result_is_rejected_rather_than_scored_zero() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: jina_rerank(vec![json!({ "index": 0, "relevance_score": 0.5 })]),
    });
    let model = reranker(&server).await;

    let err = model
        .rerank("q", &["a", "b", "c"])
        .await
        .expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::ApiError(ref m) if m.contains("for 3 documents")),
        "{err:?}"
    );
}

/// A server started without `--reranking` answers 501 for every request. That
/// is a permanent misconfiguration: retrying cannot fix it, and it must not
/// count against the breaker either.
#[tokio::test]
async fn reranking_on_a_server_without_the_flag_is_not_retryable() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 501,
        body: llama_error(501, NOT_SUPPORTED_MESSAGE, "not_supported_error"),
    });
    let model = reranker(&server).await;

    // Well past the breaker's failure threshold: every call must still reach
    // the server rather than being short-circuited.
    for _ in 0..8 {
        let err = model.rerank("q", &["a"]).await.expect_err("must fail");
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
        assert!(!err.is_retryable(), "{err:?}");
        assert!(err.to_string().contains("--reranking"), "{err}");
    }
    assert_eq!(server.requests_to("/v1/rerank").len(), 8);
}

#[tokio::test]
async fn a_malformed_rerank_response_is_an_api_error() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "object": "list" }),
    });
    let model = reranker(&server).await;

    let err = model.rerank("q", &["a"]).await.expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::ApiError(ref m) if m.contains("results")),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_hung_rerank_request_times_out() {
    let server = MockLlamaServer::start().await;
    server.on_rerank(|_| RouteResponse::Hang);

    let mut spec = rerank_spec(&server);
    spec.options["request_timeout_secs"] = json!(1);
    let model = reranker_from(spec).await;

    let started = Instant::now();
    let err = model.rerank("q", &["a"]).await.expect_err("must time out");
    assert!(matches!(err, RuntimeError::Timeout), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(10), "took too long");
}

#[tokio::test]
async fn rerank_alias_rejects_embed_only_options() {
    let server = MockLlamaServer::start().await;
    for key in [
        "max_input_tokens",
        "embedding_dimensions",
        "tokenizer_base_url",
    ] {
        let mut spec = rerank_spec(&server);
        spec.options[key] = json!(512);
        let result = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![spec])
            .build()
            .await;
        let err = match result {
            Ok(_) => panic!("{key} must be rejected for rerank"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains(embed_only_needle(key)),
            "{key}: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// Document extraction — /v1/chat/completions with a fixed prompt
// ---------------------------------------------------------------------------

const DOCS_ALIAS: &str = "docext/llamacpp";
const DOCS_MODEL_ID: &str = "olmOCR-2-7B";

fn docs_spec(server: &MockLlamaServer) -> ModelAliasSpec {
    ModelAliasSpec {
        alias: DOCS_ALIAS.to_string(),
        task: ModelTask::DocumentExtract,
        provider_id: "remote/llamacpp".to_string(),
        model_id: DOCS_MODEL_ID.to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: json!({ "base_url": server.base_url() }),
    }
}

async fn extractor_from(spec: ModelAliasSpec) -> Arc<dyn DocumentExtractionModel> {
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec])
        .build()
        .await
        .expect("runtime builds");
    runtime
        .document_extractor(DOCS_ALIAS)
        .await
        .expect("extractor loads")
}

async fn extractor(server: &MockLlamaServer) -> Arc<dyn DocumentExtractionModel> {
    extractor_from(docs_spec(server)).await
}

/// Build a runtime expecting catalog validation to reject the spec.
/// `ModelRuntime` is not `Debug`, so `expect_err` is unavailable.
async fn catalog_error(spec: ModelAliasSpec) -> RuntimeError {
    match ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![spec])
        .build()
        .await
    {
        Ok(_) => panic!("catalog validation must reject this spec"),
        Err(e) => e,
    }
}

fn doc_options() -> DocExtractOptions {
    DocExtractOptions {
        output: DocOutputFormat::Markdown,
        include_tables: true,
        include_formulas: true,
        include_bboxes: false,
    }
}

fn page(byte: u8) -> ImageInput {
    ImageInput::Bytes {
        data: vec![byte, byte, byte],
        media_type: "image/png".to_string(),
    }
}

/// The olmOCR prompt and the page travel together, text part first, and the
/// result comes back parsed rather than raw.
#[tokio::test]
async fn extraction_sends_the_prompt_and_the_page_and_parses_the_markdown() {
    let server = MockLlamaServer::start().await;
    server.on_chat(|_| RouteResponse::Json {
        status: 200,
        body: chat_completion("# Title\n\nSome body text.\n", 150, 12),
    });

    let model = extractor(&server).await;
    let pages = model
        .extract(vec![page(0xab)], doc_options())
        .await
        .expect("extracts");

    assert_eq!(pages.len(), 1);
    assert!(pages[0].plain_markdown.contains("Some body text"));
    let kinds: Vec<DocBlockKind> = pages[0].blocks.iter().map(|b| b.kind).collect();
    assert!(
        kinds.contains(&DocBlockKind::Heading) && kinds.contains(&DocBlockKind::Text),
        "{kinds:?}"
    );

    let reqs = server.requests_to("/v1/chat/completions");
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].body["model"], json!(DOCS_MODEL_ID));
    let parts = reqs[0].body["messages"][0]["content"]
        .as_array()
        .expect("a parts array, since the page is an image");
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["type"], json!("text"));
    assert!(
        parts[0]["text"]
            .as_str()
            .unwrap()
            .starts_with("Attached is one page of a document"),
        "{:?}",
        parts[0]["text"]
    );
    assert_eq!(parts[1]["type"], json!("image_url"));
    assert_eq!(
        parts[1]["image_url"]["url"],
        json!("data:image/png;base64,q6ur")
    );
}

/// olmOCR's sampling policy is part of the contract: near-greedy, with the
/// reference per-page cap.
#[tokio::test]
async fn extraction_pins_the_olmocr_sampling_policy() {
    let server = MockLlamaServer::start().await;
    server.on_chat(chat_echo());
    let model = extractor(&server).await;
    let _ = model.extract(vec![page(1)], doc_options()).await.unwrap();

    let body = &server.requests_to("/v1/chat/completions")[0].body;
    assert_eq!(body["max_tokens"], json!(8000));
    // Compared as f32: 0.1 is not representable, so the JSON number is the
    // widened f32 rather than the f64 literal.
    assert_eq!(body["temperature"].as_f64().unwrap() as f32, 0.1_f32);
    assert!(body.get("top_p").is_none(), "{body}");
}

/// One request per page, in input order — not one batched multi-image call.
#[tokio::test]
async fn each_page_is_its_own_request_and_order_is_preserved() {
    let server = MockLlamaServer::start().await;
    let mut n = 0;
    server.on_chat(move |_| {
        n += 1;
        RouteResponse::Json {
            status: 200,
            body: chat_completion(&format!("page {n} body"), 10, 3),
        }
    });

    let model = extractor(&server).await;
    let pages = model
        .extract(vec![page(1), page(2), page(3)], doc_options())
        .await
        .expect("extracts");

    assert_eq!(pages.len(), 3);
    for (i, p) in pages.iter().enumerate() {
        assert!(
            p.plain_markdown.contains(&format!("page {} body", i + 1)),
            "page {i}: {:?}",
            p.plain_markdown
        );
    }
    assert_eq!(server.requests_to("/v1/chat/completions").len(), 3);
}

/// Nothing to extract costs no request, and is not an error.
#[tokio::test]
async fn an_empty_page_list_makes_no_request() {
    let server = MockLlamaServer::start().await;
    let model = extractor(&server).await;

    let pages = model
        .extract(vec![], doc_options())
        .await
        .expect("extracts");
    assert!(pages.is_empty());
    assert!(server.requests_to("/v1/chat/completions").is_empty());
}

/// A page that fails fails the document: a transcript silently missing a page
/// is worse than an error.
#[tokio::test]
async fn a_failing_page_fails_the_whole_document() {
    let server = MockLlamaServer::start().await;
    let mut n = 0;
    server.on_chat(move |_| {
        n += 1;
        if n == 2 {
            RouteResponse::Raw {
                status: 400,
                body: EXCEED_CONTEXT_BODY.to_string(),
            }
        } else {
            RouteResponse::Json {
                status: 200,
                body: chat_completion("fine", 10, 2),
            }
        }
    });

    let model = extractor(&server).await;
    let err = model
        .extract(vec![page(1), page(2), page(3)], doc_options())
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    assert!(!err.is_retryable(), "{err:?}");
    // The third page is never attempted.
    assert_eq!(server.requests_to("/v1/chat/completions").len(), 2);
}

/// `style` picks the parser. The same text parses differently under olmOCR's
/// Markdown rules and Granite-Docling's DocTags.
#[tokio::test]
async fn style_selects_the_parser() {
    let doctags = "<heading>Quarterly report</heading><text>Revenue rose.</text>";
    let server = MockLlamaServer::start().await;
    server.on_chat(move |_| RouteResponse::Json {
        status: 200,
        body: chat_completion(doctags, 20, 9),
    });

    // Under the default olmOCR style the tags are not understood, so the raw
    // text survives into the Markdown view.
    let default_pages = extractor(&server)
        .await
        .extract(vec![page(1)], doc_options())
        .await
        .expect("extracts");
    assert!(
        default_pages[0].plain_markdown.contains("<heading>"),
        "{:?}",
        default_pages[0].plain_markdown
    );

    let mut spec = docs_spec(&server);
    spec.options["style"] = json!("granite-docling");
    let docling_pages = extractor_from(spec)
        .await
        .extract(vec![page(1)], doc_options())
        .await
        .expect("extracts");
    assert_eq!(
        docling_pages[0].blocks[0].kind,
        DocBlockKind::Heading,
        "{:?}",
        docling_pages[0].blocks
    );
    assert_eq!(docling_pages[0].blocks[0].content, "Quarterly report");
}

#[tokio::test]
async fn an_unknown_style_is_rejected_at_catalog_validation() {
    let server = MockLlamaServer::start().await;
    let mut spec = docs_spec(&server);
    spec.options["style"] = json!("docling");

    let err = catalog_error(spec).await;
    assert!(err.to_string().contains("granite-docling"), "{err}");
}

/// `style` belongs to this task alone — it would be silently ignored by the
/// others, which is exactly what the validator exists to prevent.
#[tokio::test]
async fn style_is_rejected_on_the_other_tasks() {
    let server = MockLlamaServer::start().await;
    let mut spec = gen_spec(&server);
    spec.options["style"] = json!("olmocr");

    let err = catalog_error(spec).await;
    assert!(
        err.to_string()
            .contains("applies only to task 'document_extract'"),
        "{err}"
    );
}

#[tokio::test]
async fn extraction_alias_rejects_embed_only_options() {
    let server = MockLlamaServer::start().await;
    for key in [
        "max_input_tokens",
        "embedding_dimensions",
        "tokenizer_base_url",
    ] {
        let mut spec = docs_spec(&server);
        spec.options[key] = json!(512);
        let err = catalog_error(spec).await;
        assert!(
            err.to_string().contains(embed_only_needle(key)),
            "{key}: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// Multimodal embedding — /v1/embeddings with typed content parts
// ---------------------------------------------------------------------------

const MM_ALIAS: &str = "embed-mm/eg2";

fn mm_spec(options: Value) -> ModelAliasSpec {
    ModelAliasSpec {
        alias: MM_ALIAS.to_string(),
        task: ModelTask::EmbedMultimodal,
        provider_id: "remote/llamacpp".to_string(),
        model_id: "embeddinggemma-2".to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options,
    }
}

fn mm_options(server: &MockLlamaServer) -> Value {
    json!({ "base_url": server.base_url(), "embedding_dimensions": DIMS })
}

async fn mm_embedder_with(options: Value) -> Arc<dyn MultimodalEmbeddingModel> {
    let runtime = ModelRuntime::builder()
        .register_provider(RemoteLlamaCppProvider::new())
        .catalog(vec![mm_spec(options)])
        .build()
        .await
        .expect("runtime builds");
    runtime
        .multimodal_embedder(MM_ALIAS)
        .await
        .expect("model loads")
}

async fn mm_embedder(server: &MockLlamaServer) -> Arc<dyn MultimodalEmbeddingModel> {
    mm_embedder_with(mm_options(server)).await
}

fn mm(blocks: Vec<MultimodalBlock>) -> MultimodalInput {
    MultimodalInput { blocks }
}

fn text_block(s: &str) -> MultimodalBlock {
    MultimodalBlock::Text(s.to_string())
}

fn png() -> MultimodalBlock {
    MultimodalBlock::Image(ImageInput::Bytes {
        data: vec![1, 2, 3],
        media_type: "image/png".into(),
    })
}

fn wav() -> MultimodalBlock {
    MultimodalBlock::Audio(AudioInput::Bytes {
        data: vec![4, 5, 6],
        media_type: "audio/wav".into(),
    })
}

#[tokio::test]
async fn multimodal_inputs_become_content_objects_one_vector_each() {
    let server = MockLlamaServer::start().await;
    let model = mm_embedder(&server).await;
    assert_eq!(model.dimensions(), DIMS as u32);
    assert_eq!(
        model.supported_modalities(),
        &[Modality::Text, Modality::Image, Modality::Audio]
    );

    let r = ok(model
        .embed(vec![
            mm(vec![text_block("a cat")]),
            mm(vec![text_block("caption"), png()]),
            mm(vec![wav()]),
        ])
        .await);
    assert_eq!(r.vectors.len(), 3);
    for (i, v) in r.vectors.iter().enumerate() {
        assert_eq!(v, &vec![i as f32; DIMS as usize]);
    }
    assert_eq!(r.usage.expect("usage").prompt_tokens, 9);

    // No /tokenize pre-pass on this task.
    assert!(server.requests_to("/tokenize").is_empty());
    let reqs = server.requests_to("/v1/embeddings");
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0].body,
        json!({
            "model": "embeddinggemma-2",
            "encoding_format": "float",
            "input": [
                { "content": [{ "type": "text", "text": "a cat" }] },
                { "content": [
                    { "type": "text", "text": "caption" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AQID" } },
                ] },
                { "content": [
                    { "type": "input_audio", "input_audio": { "data": "BAUG", "format": "wav" } },
                ] },
            ],
        })
    );
}

#[tokio::test]
async fn multimodal_batches_are_split_in_order_with_expected_len_per_chunk() {
    let server = MockLlamaServer::start().await;
    let mut options = mm_options(&server);
    options["max_batch_inputs"] = json!(2);
    let model = mm_embedder_with(options).await;

    let inputs: Vec<MultimodalInput> = (0..5)
        .map(|i| mm(vec![text_block(&format!("t{i}"))]))
        .collect();
    let r = ok(model.embed(inputs).await);
    assert_eq!(r.vectors.len(), 5);

    let reqs = server.requests_to("/v1/embeddings");
    let texts: Vec<Vec<String>> = reqs
        .iter()
        .map(|r| {
            r.body["input"]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| i["content"][0]["text"].as_str().unwrap().to_string())
                .collect()
        })
        .collect();
    assert_eq!(texts, vec![vec!["t0", "t1"], vec!["t2", "t3"], vec!["t4"]]);
    assert_eq!(r.usage.expect("usage").prompt_tokens, 15);
}

#[tokio::test]
async fn a_chunk_answering_with_the_wrong_count_is_an_api_error() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "data": [{ "index": 0, "embedding": [0.0, 0.0, 0.0, 0.0] }] }),
    });
    let model = mm_embedder(&server).await;
    let err = model
        .embed(vec![mm(vec![text_block("a")]), mm(vec![text_block("b")])])
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::ApiError(_)), "{err:?}");
    assert!(err.to_string().contains("expected 2 embeddings"), "{err}");
}

#[tokio::test]
async fn multimodal_output_dimensions_cuts_and_renormalizes() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 200,
        body: json!({ "data": [{ "index": 0, "embedding": [0.0, 5.0, 9.0, 9.0] }] }),
    });
    let mut options = mm_options(&server);
    options["output_dimensions"] = json!(2);
    let model = mm_embedder_with(options).await;
    assert_eq!(model.dimensions(), 2);
    let r = ok(model.embed(vec![mm(vec![png()])]).await);
    assert_eq!(r.vectors[0], vec![0.0, 1.0]);
}

#[tokio::test]
async fn a_wrong_server_width_names_embedding_dimensions() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(embeddings_echo(8));
    let model = mm_embedder(&server).await;
    let err = model
        .embed(vec![mm(vec![text_block("a")])])
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::ApiError(_)), "{err:?}");
    assert!(err.to_string().contains("embedding_dimensions"), "{err}");
}

#[tokio::test]
async fn a_modality_outside_the_alias_list_is_rejected_before_any_request() {
    let server = MockLlamaServer::start().await;
    let mut options = mm_options(&server);
    options["modalities"] = json!(["text"]);
    let model = mm_embedder_with(options).await;
    assert_eq!(model.supported_modalities(), &[Modality::Text]);

    // The bad block is in the second input: nothing at all may be sent.
    let err = model
        .embed(vec![
            mm(vec![text_block("ok")]),
            mm(vec![text_block("caption"), png()]),
        ])
        .await
        .expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::CapabilityMismatch(_)),
        "{err:?}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains(MM_ALIAS) && msg.contains("image") && msg.contains("[text]"),
        "{msg}"
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn video_is_not_accepted_by_default_but_is_sent_when_listed() {
    let server = MockLlamaServer::start().await;
    let video = || {
        mm(vec![MultimodalBlock::Video(VideoInput::Url(
            "https://x.test/v.mp4".into(),
        ))])
    };

    let model = mm_embedder(&server).await;
    let err = model.embed(vec![video()]).await.expect_err("must fail");
    assert!(
        matches!(err, RuntimeError::CapabilityMismatch(_)),
        "{err:?}"
    );
    assert!(server.requests().is_empty());

    let mut options = mm_options(&server);
    options["modalities"] = json!(["text", "video"]);
    let model = mm_embedder_with(options).await;
    ok(model.embed(vec![video()]).await);
    let reqs = server.requests_to("/v1/embeddings");
    assert_eq!(
        reqs[0].body["input"][0]["content"][0],
        json!({ "type": "input_video", "input_video": { "url": "https://x.test/v.mp4" } })
    );
}

#[tokio::test]
async fn an_empty_input_or_unmapped_audio_type_is_a_config_error_with_no_request() {
    let server = MockLlamaServer::start().await;
    let model = mm_embedder(&server).await;

    let err = model.embed(vec![mm(vec![])]).await.expect_err("must fail");
    assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");

    let ogg = MultimodalBlock::Audio(AudioInput::Bytes {
        data: vec![0],
        media_type: "audio/ogg".into(),
    });
    let err = model
        .embed(vec![mm(vec![text_block("a")]), mm(vec![ogg])])
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("audio/ogg"), "{err}");

    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn no_multimodal_inputs_makes_no_request() {
    let server = MockLlamaServer::start().await;
    let model = mm_embedder(&server).await;
    let r = ok(model.embed(vec![]).await);
    assert!(r.vectors.is_empty() && r.usage.is_none());
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn an_overlong_multimodal_request_is_not_retryable_and_names_the_server_flags() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Raw {
        status: 400,
        body: EXCEED_CONTEXT_BODY.to_string(),
    });
    let model = mm_embedder(&server).await;
    for _ in 0..6 {
        let err = model
            .embed(vec![mm(vec![png()])])
            .await
            .expect_err("must fail");
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("--ctx-size") && msg.contains("--ubatch-size"),
            "{msg}"
        );
    }
    // Deterministic rejections do not trip the breaker.
    assert_eq!(server.requests_to("/v1/embeddings").len(), 6);
}

/// Every media rejection build 13368 sends, more times than the breaker's
/// threshold (5): none is retryable, each keeps the server's message, and
/// every call still reaches the server.
#[tokio::test]
async fn media_rejections_are_not_retryable_and_keep_the_breaker_closed() {
    let cases: Vec<(u16, &str, ErrorCheck, &str)> = vec![
        // Image part sent to a server without `--mmproj`.
        (
            500,
            NO_MMPROJ_BODY,
            |e| matches!(e, RuntimeError::InferenceError(_)),
            "mmproj",
        ),
        // Bytes the server cannot decode.
        (
            500,
            MEDIA_UNDECODABLE_BODY,
            |e| matches!(e, RuntimeError::InferenceError(_)),
            "Failed to load image or audio file",
        ),
        // A media URL that answers 404 (image or video).
        (
            500,
            MEDIA_DOWNLOAD_FAILED_BODY,
            |e| matches!(e, RuntimeError::InferenceError(_)),
            "Failed to download image",
        ),
        // A media URL on a private address.
        (
            400,
            PRIVATE_HOST_BODY,
            |e| matches!(e, RuntimeError::ApiError(_)),
            "host is not a public address",
        ),
        // An unknown content part type.
        (
            400,
            UNSUPPORTED_PART_BODY,
            |e| matches!(e, RuntimeError::ApiError(_)),
            "unsupported content[].type",
        ),
        // A proxy's body-size limit.
        (
            413,
            "<html><body>413 Request Entity Too Large</body></html>",
            |e| matches!(e, RuntimeError::ApiError(_)),
            "max_batch_inputs",
        ),
    ];
    for (status, body, check, needle) in cases {
        let server = MockLlamaServer::start().await;
        let body = body.to_string();
        server.on_embeddings(move |_| RouteResponse::Raw {
            status,
            body: body.clone(),
        });
        let model = mm_embedder(&server).await;
        for _ in 0..7 {
            let err = model
                .embed(vec![mm(vec![png()])])
                .await
                .expect_err("must fail");
            assert!(check(&err), "{needle}: {err:?}");
            assert!(!err.is_retryable(), "{needle}: {err:?}");
            assert!(err.to_string().contains(needle), "{err}");
        }
        assert_eq!(
            server.requests_to("/v1/embeddings").len(),
            7,
            "{needle}: the breaker opened"
        );
    }
}

/// A multi-chunk call that fails in its second chunk names that chunk's
/// inputs; the media of later chunks is never sent.
#[tokio::test]
async fn a_failing_multimodal_chunk_names_its_inputs() {
    let server = MockLlamaServer::start().await;
    let mut calls = 0;
    server.on_embeddings(move |req| {
        calls += 1;
        if calls == 2 {
            RouteResponse::Raw {
                status: 500,
                body: MEDIA_UNDECODABLE_BODY.to_string(),
            }
        } else {
            (embeddings_echo(DIMS as usize))(req)
        }
    });
    let mut options = mm_options(&server);
    options["max_batch_inputs"] = json!(2);
    let model = mm_embedder_with(options).await;
    let err = model
        .embed((0..5).map(|_| mm(vec![png()])).collect())
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
    assert!(err.to_string().contains("inputs 2..4 of 5"), "{err}");
    assert_eq!(server.requests_to("/v1/embeddings").len(), 2);
}

#[tokio::test]
async fn plain_server_errors_trip_the_breaker_per_chunk() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Json {
        status: 500,
        body: llama_error(500, "boom", "server_error"),
    });
    let model = mm_embedder(&server).await;
    for _ in 0..5 {
        let err = model
            .embed(vec![mm(vec![text_block("a")])])
            .await
            .expect_err("must fail");
        assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    }
    let err = model
        .embed(vec![mm(vec![text_block("a")])])
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::Unavailable), "{err:?}");
    assert_eq!(server.requests_to("/v1/embeddings").len(), 5);
}

#[tokio::test]
async fn multimodal_requests_carry_the_bearer_token() {
    let _lock = ENV_LOCK.lock().await;
    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::set_var("LLAMACPP_TEST_MM_KEY", "mm-sekrit") };
    let server = MockLlamaServer::start().await;
    let mut options = mm_options(&server);
    options["api_key_env"] = json!("LLAMACPP_TEST_MM_KEY");
    let model = mm_embedder_with(options).await;
    ok(model.embed(vec![mm(vec![text_block("a")])]).await);
    let reqs = server.requests_to("/v1/embeddings");
    assert_eq!(reqs[0].header("authorization"), Some("Bearer mm-sekrit"));
    // SAFETY: protected by ENV_LOCK
    unsafe { std::env::remove_var("LLAMACPP_TEST_MM_KEY") };
}

#[tokio::test]
async fn a_hung_multimodal_request_times_out() {
    let server = MockLlamaServer::start().await;
    server.on_embeddings(|_| RouteResponse::Hang);
    let mut options = mm_options(&server);
    options["request_timeout_secs"] = json!(1);
    let model = mm_embedder_with(options).await;
    let started = Instant::now();
    let err = model
        .embed(vec![mm(vec![text_block("a")])])
        .await
        .expect_err("must fail");
    assert!(matches!(err, RuntimeError::Timeout), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(10));
}
