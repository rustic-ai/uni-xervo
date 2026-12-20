//! Integration tests for real providers
//!
//! These tests require actual model downloads and/or API keys.
//! Run with: EXPENSIVE_TESTS=1 cargo test -p uni-xervo --test real_providers_test -- --ignored
//!
//! Environment variables needed for remote providers:
//! - OPENAI_API_KEY: For OpenAI tests
//! - GEMINI_API_KEY: For Gemini tests
//! - VERTEX_AI_TOKEN: OAuth bearer token for Vertex AI tests
//! - VERTEX_AI_PROJECT: GCP project ID for Vertex AI tests
//! - MISTRAL_API_KEY: For Mistral tests
//! - ANTHROPIC_API_KEY: For Anthropic tests
//! - VOYAGE_API_KEY: For Voyage AI tests
//! - CO_API_KEY: For Cohere tests
//! - AZURE_OPENAI_API_KEY: For Azure OpenAI tests
//! - LLAMACPP_BASE_URL: OpenAI-compatible root of a running llama-server (e.g.
//!   http://127.0.0.1:8080/v1) serving an embedding model; LLAMACPP_EMBED_MODEL
//!   (default "bge-small-en-v1.5") must match the server's model / preset name.
//!   Optional LLAMACPP_API_KEY_ENV names an env var holding a bearer token;
//!   LLAMACPP_EMBED_DIMENSIONS (default 384) and LLAMACPP_MAX_INPUT_TOKENS
//!   (default 512) let the test run against other embedding models.
//! - LLAMACPP_MM_BASE_URL: root of a llama-server serving EmbeddingGemma 2
//!   with `--mmproj`; LLAMACPP_MM_MODEL (default "embeddinggemma-2") and
//!   LLAMACPP_MM_DIMENSIONS (default 768) are optional.

#![allow(unused_imports)]
#![allow(unused_variables)]
#![allow(unused_mut)]

use std::env;
use uni_xervo::api::{ModelAliasSpec, ModelTask, WarmupPolicy};
use uni_xervo::runtime::ModelRuntime;
use uni_xervo::traits::{GenerationOptions, Message, ModelInfo};

/// Helper to check if expensive tests should run
fn should_run_expensive_tests() -> bool {
    env::var("EXPENSIVE_TESTS").is_ok()
}

/// Helper to skip test if EXPENSIVE_TESTS is not set
macro_rules! require_expensive_tests {
    () => {
        if !should_run_expensive_tests() {
            eprintln!("Skipping test - set EXPENSIVE_TESTS=1 to run");
            return;
        }
    };
}

/// Helper to check if API key is available
fn has_api_key(env_var: &str) -> bool {
    env::var(env_var).is_ok()
}

// =============================================================================
// LOCAL EMBEDDING TESTS
// =============================================================================

/// CUDA-EP variant of the native `local/onnx` embedding path. Forces
/// `execution_providers: ["cuda", "cpu"]` so the CUDA EP is exercised
/// when the binary was built with `gpu-cuda`.
///
/// On a build without `gpu-cuda`, `cuda` is dropped from that explicit list
/// and the model runs on the `cpu` entry — the list is honored as written,
/// minus what this binary cannot construct. (It does *not* go through the
/// feature-aware default; an explicit list never consults it.)
///
/// Asserts the same invariants as `test_local_onnx_bge_small_embedding`
/// plus that `active_execution_providers()` includes `"cuda"` when
/// CUDA is requested — which, post-filtering, is exactly when the build
/// actually has `gpu-cuda`.
#[tokio::test]
#[ignore]
async fn test_local_onnx_bge_small_embedding_cuda() {
    require_expensive_tests!();

    #[cfg(feature = "provider-onnx")]
    {
        use uni_xervo::provider::LocalOnnxProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(LocalOnnxProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/onnx-bge-cuda".to_string(),
                task: ModelTask::Embed,
                provider_id: "local/onnx".to_string(),
                model_id: "BGESmallENV15".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({
                    "execution_providers": ["cuda", "cpu"],
                }),
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/onnx-bge-cuda")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["GPU embedding smoke test"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 1);
        assert_eq!(embeddings.vectors[0].len(), 384, "BGE-small is 384-dim");

        let norm: f32 = embeddings.vectors[0]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 0.01,
            "Embedding should be L2-normalized, got norm={norm}"
        );

        println!("✓ local/onnx BGE-small CUDA embedding test passed");
    }

    #[cfg(not(feature = "provider-onnx"))]
    {
        eprintln!("Skipping - provider-onnx feature not enabled");
    }
}

/// End-to-end test for the native `local/onnx` embedding path on
/// `BAAI/bge-small-en-v1.5` via the `OnnxEmbedder` adapter.
///
/// Asserts:
///   - one embedding per input
///   - 384-dimensional output (BGE-small)
///   - L2 norm ≈ 1.0 (normalize=true is the preset default)
///   - cache dir created at `.uni_cache/onnx-embed/...`
#[tokio::test]
#[ignore]
async fn test_local_onnx_bge_small_embedding() {
    require_expensive_tests!();

    #[cfg(feature = "provider-onnx")]
    {
        use uni_xervo::provider::LocalOnnxProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(LocalOnnxProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/onnx-bge".to_string(),
                task: ModelTask::Embed,
                provider_id: "local/onnx".to_string(),
                model_id: "BAAI/bge-small-en-v1.5".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/onnx-bge")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Rust is amazing", "Machine learning"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 3);
        assert_eq!(embeddings.vectors[0].len(), 384, "BGE-small is 384-dim");

        for (i, emb) in embeddings.vectors.iter().enumerate() {
            let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 0.01,
                "Embedding {i} should be L2-normalized, got norm={norm}"
            );
        }

        // Reasonably distinct inputs should yield distinct vectors.
        let cos = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>()
        };
        let sim_01 = cos(&embeddings.vectors[0], &embeddings.vectors[1]);
        let sim_02 = cos(&embeddings.vectors[0], &embeddings.vectors[2]);
        assert!(
            sim_01 < 0.99 && sim_02 < 0.99,
            "Distinct inputs produced near-identical vectors (sim01={sim_01}, sim02={sim_02})"
        );

        let cache_dir = std::path::Path::new(".uni_cache/onnx-embed");
        assert!(
            cache_dir.exists(),
            "Cache dir should exist at {:?}",
            cache_dir
        );

        println!("✓ local/onnx BGE-small-en-v1.5 embedding test passed");
    }

    #[cfg(not(feature = "provider-onnx"))]
    {
        eprintln!("Skipping - provider-onnx feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_candle_local_embedding() {
    require_expensive_tests!();

    #[cfg(feature = "provider-candle")]
    {
        use uni_xervo::provider::candle::LocalCandleProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(LocalCandleProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/candle".to_string(),
                task: ModelTask::Embed,
                provider_id: "local/candle".to_string(),
                model_id: "all-MiniLM-L6-v2".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/candle")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Rust is great"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert_eq!(embeddings.vectors[0].len(), 384);

        // Verify cache dir was created under .uni_cache/candle/
        let cache_dir =
            std::path::Path::new(".uni_cache/candle/sentence-transformers--all-MiniLM-L6-v2");
        assert!(
            cache_dir.exists(),
            "Cache dir should exist at {:?}",
            cache_dir
        );

        println!("✓ Candle local embedding test passed");
    }

    #[cfg(not(feature = "provider-candle"))]
    {
        eprintln!("Skipping - provider-candle feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_candle_bge_small_embedding() {
    require_expensive_tests!();

    #[cfg(feature = "provider-candle")]
    {
        use uni_xervo::provider::candle::LocalCandleProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(LocalCandleProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/candle-bge".to_string(),
                task: ModelTask::Embed,
                provider_id: "local/candle".to_string(),
                model_id: "bge-small-en-v1.5".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/candle-bge")
            .await
            .expect("Failed to resolve embedding model");

        let embeddings = model
            .embed(&["Hello world"])
            .await
            .expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 1);
        assert_eq!(embeddings.vectors[0].len(), 384); // bge-small-en-v1.5 is 384-dim

        println!("✓ Candle bge-small-en-v1.5 embedding test passed");
    }

    #[cfg(not(feature = "provider-candle"))]
    {
        eprintln!("Skipping - provider-candle feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_candle_bge_base_embedding() {
    require_expensive_tests!();

    #[cfg(feature = "provider-candle")]
    {
        use uni_xervo::provider::candle::LocalCandleProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(LocalCandleProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/candle-bge-base".to_string(),
                task: ModelTask::Embed,
                provider_id: "local/candle".to_string(),
                model_id: "bge-base-en-v1.5".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/candle-bge-base")
            .await
            .expect("Failed to resolve embedding model");

        let embeddings = model
            .embed(&["Hello world"])
            .await
            .expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 1);
        assert_eq!(embeddings.vectors[0].len(), 768); // bge-base-en-v1.5 is 768-dim

        println!("✓ Candle bge-base-en-v1.5 embedding test passed");
    }

    #[cfg(not(feature = "provider-candle"))]
    {
        eprintln!("Skipping - provider-candle feature not enabled");
    }
}

// =============================================================================
// REMOTE EMBEDDING TESTS
// =============================================================================

/// OpenAI does not support Rerank — verify it is rejected without a network call.
#[tokio::test]
#[cfg(feature = "provider-openai")]
async fn test_openai_rerank_capability_mismatch() {
    use uni_xervo::provider::openai::RemoteOpenAIProvider;
    use uni_xervo::traits::ModelProvider;

    let provider = RemoteOpenAIProvider::new();
    let spec = ModelAliasSpec {
        alias: "rerank/openai".to_string(),
        task: ModelTask::Rerank,
        provider_id: "remote/openai".to_string(),
        model_id: "gpt-4o-mini".to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: serde_json::Value::Null,
    };
    let result = provider.load(&spec).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("does not support task")
    );
}

#[tokio::test]
#[ignore]
async fn test_openai_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("OPENAI_API_KEY") {
        eprintln!("Skipping - OPENAI_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-openai")]
    {
        use uni_xervo::provider::openai::RemoteOpenAIProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteOpenAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/openai".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/openai".to_string(),
                model_id: "text-embedding-3-small".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/openai")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "AI is transforming technology"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert_eq!(embeddings.vectors[0].len(), 1536); // text-embedding-3-small is 1536-dim

        println!("✓ OpenAI remote embedding test passed");
    }

    #[cfg(not(feature = "provider-openai"))]
    {
        eprintln!("Skipping - provider-openai feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_openai_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("OPENAI_API_KEY") {
        eprintln!("Skipping - OPENAI_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-openai")]
    {
        use uni_xervo::provider::openai::RemoteOpenAIProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteOpenAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/openai".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/openai".to_string(),
                model_id: "gpt-4o-mini".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/openai")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user("Say 'Hello from OpenAI' and nothing else.")];
        let options = GenerationOptions {
            max_tokens: Some(20),
            temperature: Some(0.0),
            top_p: None,
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        assert!(result.usage.is_some(), "Usage stats should be present");
        let usage = result.usage.unwrap();
        assert!(usage.total_tokens > 0);

        println!("✓ OpenAI remote generation test passed");
        println!("  Generated: {}", result.text);
        println!(
            "  Tokens: {} prompt + {} completion = {} total",
            usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
        );
    }

    #[cfg(not(feature = "provider-openai"))]
    {
        eprintln!("Skipping - provider-openai feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_gemini_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("GEMINI_API_KEY") {
        eprintln!("Skipping - GEMINI_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-gemini")]
    {
        use uni_xervo::provider::gemini::RemoteGeminiProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteGeminiProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/gemini".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/gemini".to_string(),
                model_id: "embedding-001".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/gemini")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Google Gemini AI"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert_eq!(embeddings.vectors[0].len(), 768); // embedding-001 is 768-dim

        println!("✓ Gemini remote embedding test passed");
    }

    #[cfg(not(feature = "provider-gemini"))]
    {
        eprintln!("Skipping - provider-gemini feature not enabled");
    }
}

/// Vertex AI does not support Rerank — verify it is rejected without a network call.
#[tokio::test]
#[cfg(feature = "provider-vertexai")]
async fn test_vertexai_rerank_capability_mismatch() {
    use uni_xervo::provider::vertexai::RemoteVertexAIProvider;
    use uni_xervo::traits::ModelProvider;

    // SAFETY: test-scoped env setup
    unsafe {
        std::env::set_var("VERTEX_AI_TOKEN", "test-token");
        std::env::set_var("VERTEX_AI_PROJECT", "test-project");
    }

    let provider = RemoteVertexAIProvider::new();
    let spec = ModelAliasSpec {
        alias: "rerank/vertex".to_string(),
        task: ModelTask::Rerank,
        provider_id: "remote/vertexai".to_string(),
        model_id: "gemini-1.5-flash".to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: serde_json::Value::Null,
    };
    let result = provider.load(&spec).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("does not support task")
    );

    // SAFETY: test-scoped env cleanup
    unsafe {
        std::env::remove_var("VERTEX_AI_TOKEN");
        std::env::remove_var("VERTEX_AI_PROJECT");
    }
}

#[tokio::test]
#[ignore]
async fn test_vertexai_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("VERTEX_AI_TOKEN") || !has_api_key("VERTEX_AI_PROJECT") {
        eprintln!("Skipping - VERTEX_AI_TOKEN or VERTEX_AI_PROJECT not set");
        return;
    }

    #[cfg(feature = "provider-vertexai")]
    {
        use uni_xervo::provider::vertexai::RemoteVertexAIProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteVertexAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/vertex".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/vertexai".to_string(),
                model_id: "text-embedding-005".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({
                    "project_id": std::env::var("VERTEX_AI_PROJECT").unwrap(),
                    "location": "us-central1"
                }),
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/vertex")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Vertex AI embedding"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert!(!embeddings.vectors[0].is_empty());

        println!("✓ Vertex AI remote embedding test passed");
    }

    #[cfg(not(feature = "provider-vertexai"))]
    {
        eprintln!("Skipping - provider-vertexai feature not enabled");
    }
}

// =============================================================================
// REMOTE GENERATION TESTS
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_gemini_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("GEMINI_API_KEY") {
        eprintln!("Skipping - GEMINI_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-gemini")]
    {
        use uni_xervo::provider::gemini::RemoteGeminiProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteGeminiProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/gemini".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/gemini".to_string(),
                model_id: "gemini-pro".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/gemini")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user("Say 'Hello from Gemini' and nothing else.")];
        let options = GenerationOptions {
            max_tokens: Some(20),
            temperature: Some(0.1),
            top_p: Some(0.9),
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        println!("✓ Gemini remote generation test passed");
        println!("  Generated: {}", result.text);
    }

    #[cfg(not(feature = "provider-gemini"))]
    {
        eprintln!("Skipping - provider-gemini feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_vertexai_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("VERTEX_AI_TOKEN") || !has_api_key("VERTEX_AI_PROJECT") {
        eprintln!("Skipping - VERTEX_AI_TOKEN or VERTEX_AI_PROJECT not set");
        return;
    }

    #[cfg(feature = "provider-vertexai")]
    {
        use uni_xervo::provider::vertexai::RemoteVertexAIProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteVertexAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/vertex".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/vertexai".to_string(),
                model_id: "gemini-2.5-flash".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({
                    "project_id": std::env::var("VERTEX_AI_PROJECT").unwrap(),
                    "location": "us-central1"
                }),
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/vertex")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user(
            "Say 'Hello from Vertex AI' and nothing else.",
        )];
        let options = GenerationOptions {
            max_tokens: Some(256),
            temperature: Some(0.1),
            top_p: Some(0.9),
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        println!("✓ Vertex AI remote generation test passed");
        println!("  Generated: {}", result.text);
    }

    #[cfg(not(feature = "provider-vertexai"))]
    {
        eprintln!("Skipping - provider-vertexai feature not enabled");
    }
}

// =============================================================================
// MULTI-PROVIDER INTEGRATION TEST
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_multi_provider_integration() {
    require_expensive_tests!();

    println!("\n=== Multi-Provider Integration Test ===");

    // This test combines local and remote providers in one runtime
    let mut builder = ModelRuntime::builder();
    let mut catalog: Vec<ModelAliasSpec> = Vec::new();

    // Add local/onnx for local embedding (BGE-small via the native adapter
    // that replaced provider-fastembed).
    #[cfg(feature = "provider-onnx")]
    {
        use uni_xervo::provider::LocalOnnxProvider;
        builder = builder.register_provider(LocalOnnxProvider::new());
        catalog.push(ModelAliasSpec {
            alias: "embed/local".to_string(),
            task: ModelTask::Embed,
            provider_id: "local/onnx".to_string(),
            model_id: "BGESmallENV15".to_string(),
            revision: None,
            warmup: WarmupPolicy::Background,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::Value::Null,
        });
        println!("✓ Added local/onnx local embedding");
    }

    // Add OpenAI for remote embedding (if API key available)
    #[cfg(feature = "provider-openai")]
    if has_api_key("OPENAI_API_KEY") {
        use uni_xervo::provider::openai::RemoteOpenAIProvider;
        builder = builder.register_provider(RemoteOpenAIProvider::new());
        catalog.push(ModelAliasSpec {
            alias: "embed/remote".to_string(),
            task: ModelTask::Embed,
            provider_id: "remote/openai".to_string(),
            model_id: "text-embedding-3-small".to_string(),
            revision: None,
            warmup: WarmupPolicy::Lazy,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::Value::Null,
        });
        println!("✓ Added OpenAI remote embedding");
    }

    // Add Gemini for remote generation (if API key available)
    #[cfg(feature = "provider-gemini")]
    if has_api_key("GEMINI_API_KEY") {
        use uni_xervo::provider::gemini::RemoteGeminiProvider;
        builder = builder.register_provider(RemoteGeminiProvider::new());
        catalog.push(ModelAliasSpec {
            alias: "generate/remote".to_string(),
            task: ModelTask::Generate,
            provider_id: "remote/gemini".to_string(),
            model_id: "gemini-pro".to_string(),
            revision: None,
            warmup: WarmupPolicy::Lazy,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::Value::Null,
        });
        println!("✓ Added Gemini remote generation");
    }

    if catalog.is_empty() {
        eprintln!("No providers available - skipping multi-provider test");
        return;
    }

    let runtime = builder
        .catalog(catalog)
        .build()
        .await
        .expect("Failed to build multi-provider runtime");

    // Test embedding if available
    #[cfg(feature = "provider-onnx")]
    {
        let embed_model = runtime.embedding("embed/local").await;
        if let Ok(model) = embed_model {
            let texts = vec!["Multi-provider test", "Integration test"];
            let embeddings = model.embed(&texts).await.expect("Embedding failed");
            assert_eq!(embeddings.vectors.len(), 2);
            println!(
                "✓ Local embedding successful: {} vectors",
                embeddings.vectors.len()
            );
        }
    }

    // Test remote embedding if available
    #[cfg(feature = "provider-openai")]
    if has_api_key("OPENAI_API_KEY") {
        let embed_model = runtime.embedding("embed/remote").await;
        if let Ok(model) = embed_model {
            let texts = vec!["Remote embedding test"];
            let embeddings = model.embed(&texts).await.expect("Remote embedding failed");
            assert_eq!(embeddings.vectors.len(), 1);
            println!(
                "✓ Remote embedding successful: {} vectors",
                embeddings.vectors.len()
            );
        }
    }

    // Test generation if available
    #[cfg(feature = "provider-gemini")]
    if has_api_key("GEMINI_API_KEY") {
        let gen_model = runtime.generator("generate/remote").await;
        if let Ok(model) = gen_model {
            let messages = vec![Message::user("Say hello.")];
            let result = model
                .generate(&messages, GenerationOptions::default())
                .await
                .expect("Generation failed");
            assert!(!result.text.is_empty());
            println!("✓ Remote generation successful: {}", result.text);
        }
    }

    println!("\n✓ Multi-provider integration test passed!");
}

// =============================================================================
// RAG-STYLE WORKFLOW TEST
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_rag_workflow() {
    require_expensive_tests!();

    if !has_api_key("GEMINI_API_KEY") {
        eprintln!("Skipping RAG test - GEMINI_API_KEY not set");
        return;
    }

    println!("\n=== RAG Workflow Test ===");

    let mut builder = ModelRuntime::builder();
    let mut catalog: Vec<ModelAliasSpec> = Vec::new();

    // Use local embedding for document indexing (BGE-small via local/onnx,
    // the native ONNX adapter that replaced provider-fastembed).
    #[cfg(feature = "provider-onnx")]
    {
        use uni_xervo::provider::LocalOnnxProvider;
        builder = builder.register_provider(LocalOnnxProvider::new());
        catalog.push(ModelAliasSpec {
            alias: "embed/documents".to_string(),
            task: ModelTask::Embed,
            provider_id: "local/onnx".to_string(),
            model_id: "BGESmallENV15".to_string(),
            revision: None,
            warmup: WarmupPolicy::Eager,
            required: true,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::Value::Null,
        });
    }

    // Use remote LLM for answer generation
    #[cfg(feature = "provider-gemini")]
    {
        use uni_xervo::provider::gemini::RemoteGeminiProvider;
        builder = builder.register_provider(RemoteGeminiProvider::new());
        catalog.push(ModelAliasSpec {
            alias: "generate/answer".to_string(),
            task: ModelTask::Generate,
            provider_id: "remote/gemini".to_string(),
            model_id: "gemini-pro".to_string(),
            revision: None,
            warmup: WarmupPolicy::Lazy,
            required: true,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::Value::Null,
        });
    }

    let _runtime = builder
        .catalog(catalog)
        .build()
        .await
        .expect("Failed to build RAG runtime");

    // Step 1: Embed documents
    #[cfg(feature = "provider-onnx")]
    {
        let embed_model = _runtime
            .embedding("embed/documents")
            .await
            .expect("Failed to get embedding model");

        let documents = vec![
            "The Rust programming language is designed for performance and safety.",
            "Rust has a strong type system and ownership model.",
            "WebAssembly allows running code in the browser at near-native speed.",
        ];

        let doc_embeddings = embed_model
            .embed(&documents)
            .await
            .expect("Failed to embed documents");

        println!("✓ Embedded {} documents", doc_embeddings.vectors.len());

        // Step 2: Embed query
        let query = "What are Rust's key features?";
        let query_embedding = embed_model
            .embed(&[query])
            .await
            .expect("Failed to embed query");

        // Step 3: Simple cosine similarity to find relevant doc
        let mut similarities = Vec::new();
        for (idx, doc_emb) in doc_embeddings.vectors.iter().enumerate() {
            let similarity: f32 = query_embedding.vectors[0]
                .iter()
                .zip(doc_emb.iter())
                .map(|(a, b)| a * b)
                .sum();
            similarities.push((idx, similarity));
        }
        similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let most_relevant_idx = similarities[0].0;
        let most_relevant_doc = documents[most_relevant_idx];

        println!(
            "✓ Found most relevant document (similarity: {:.3})",
            similarities[0].1
        );

        // Step 4: Generate answer using retrieved context
        #[cfg(feature = "provider-gemini")]
        {
            let gen_model = _runtime
                .generator("generate/answer")
                .await
                .expect("Failed to get generator model");

            let prompt = format!(
                "Based on this context: '{}'\n\nAnswer this question: {}",
                most_relevant_doc, query
            );

            let result = gen_model
                .generate(&[Message::user(&prompt)], GenerationOptions::default())
                .await
                .expect("Failed to generate answer");

            println!("✓ Generated answer: {}", result.text);
            assert!(!result.text.is_empty());
        }

        println!("\n✓ RAG workflow test passed!");
    }

    #[cfg(not(feature = "provider-onnx"))]
    {
        eprintln!("Skipping RAG test - provider-onnx feature not enabled");
    }
}

// =============================================================================
// MISTRAL REMOTE TESTS
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_mistral_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("MISTRAL_API_KEY") {
        eprintln!("Skipping - MISTRAL_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-mistral")]
    {
        use uni_xervo::provider::mistral::RemoteMistralProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteMistralProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/mistral".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/mistral".to_string(),
                model_id: "mistral-embed".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/mistral")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Mistral AI"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert!(!embeddings.vectors[0].is_empty());

        println!("Mistral remote embedding test passed");
    }

    #[cfg(not(feature = "provider-mistral"))]
    {
        eprintln!("Skipping - provider-mistral feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_mistral_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("MISTRAL_API_KEY") {
        eprintln!("Skipping - MISTRAL_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-mistral")]
    {
        use uni_xervo::provider::mistral::RemoteMistralProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteMistralProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/mistral".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/mistral".to_string(),
                model_id: "mistral-small-latest".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/mistral")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user("Say 'Hello from Mistral' and nothing else.")];
        let options = GenerationOptions {
            max_tokens: Some(20),
            temperature: Some(0.0),
            top_p: None,
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        println!("Mistral remote generation test passed: {}", result.text);
    }

    #[cfg(not(feature = "provider-mistral"))]
    {
        eprintln!("Skipping - provider-mistral feature not enabled");
    }
}

/// Mistral does not support Rerank — verify it is rejected without a network call.
#[tokio::test]
#[cfg(feature = "provider-mistral")]
async fn test_mistral_rerank_capability_mismatch() {
    use uni_xervo::provider::mistral::RemoteMistralProvider;
    use uni_xervo::traits::ModelProvider;

    // SAFETY: test-scoped env setup
    unsafe { std::env::set_var("MISTRAL_API_KEY", "test-key") };

    let provider = RemoteMistralProvider::new();
    let spec = ModelAliasSpec {
        alias: "rerank/mistral".to_string(),
        task: ModelTask::Rerank,
        provider_id: "remote/mistral".to_string(),
        model_id: "mistral-embed".to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: serde_json::Value::Null,
    };
    let result = provider.load(&spec).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("does not support task")
    );

    // SAFETY: test-scoped env cleanup
    unsafe { std::env::remove_var("MISTRAL_API_KEY") };
}

// =============================================================================
// ANTHROPIC REMOTE TESTS
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_anthropic_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("ANTHROPIC_API_KEY") {
        eprintln!("Skipping - ANTHROPIC_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-anthropic")]
    {
        use uni_xervo::provider::anthropic::RemoteAnthropicProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteAnthropicProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/anthropic".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/anthropic".to_string(),
                model_id: "claude-sonnet-4-5-20250929".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/anthropic")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user(
            "Say 'Hello from Anthropic' and nothing else.",
        )];
        let options = GenerationOptions {
            // Claude Sonnet 4.5 has extended thinking enabled by default;
            // keep enough room for the think tokens plus a short reply.
            max_tokens: Some(256),
            temperature: Some(0.0),
            top_p: None,
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        assert!(result.usage.is_some(), "Usage stats should be present");
        println!("Anthropic remote generation test passed: {}", result.text);
    }

    #[cfg(not(feature = "provider-anthropic"))]
    {
        eprintln!("Skipping - provider-anthropic feature not enabled");
    }
}

/// Anthropic does not support Embed — verify it is rejected without a network call.
#[tokio::test]
#[cfg(feature = "provider-anthropic")]
async fn test_anthropic_embed_capability_mismatch() {
    use uni_xervo::provider::anthropic::RemoteAnthropicProvider;
    use uni_xervo::traits::ModelProvider;

    // SAFETY: test-scoped env setup
    unsafe { std::env::set_var("ANTHROPIC_API_KEY", "test-key") };

    let provider = RemoteAnthropicProvider::new();
    let spec = ModelAliasSpec {
        alias: "embed/anthropic".to_string(),
        task: ModelTask::Embed,
        provider_id: "remote/anthropic".to_string(),
        model_id: "claude-sonnet-4-5-20250929".to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: serde_json::Value::Null,
    };
    let result = provider.load(&spec).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("does not support task")
    );

    // SAFETY: test-scoped env cleanup
    unsafe { std::env::remove_var("ANTHROPIC_API_KEY") };
}

// =============================================================================
// VOYAGE AI REMOTE TESTS
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_voyageai_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("VOYAGE_API_KEY") {
        eprintln!("Skipping - VOYAGE_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-voyageai")]
    {
        use uni_xervo::provider::voyageai::RemoteVoyageAIProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteVoyageAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/voyageai".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/voyageai".to_string(),
                model_id: "voyage-3".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/voyageai")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Voyage AI embeddings"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert!(!embeddings.vectors[0].is_empty());

        println!("Voyage AI remote embedding test passed");
    }

    #[cfg(not(feature = "provider-voyageai"))]
    {
        eprintln!("Skipping - provider-voyageai feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_voyageai_remote_rerank() {
    require_expensive_tests!();

    if !has_api_key("VOYAGE_API_KEY") {
        eprintln!("Skipping - VOYAGE_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-voyageai")]
    {
        use uni_xervo::provider::voyageai::RemoteVoyageAIProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteVoyageAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "rerank/voyageai".to_string(),
                task: ModelTask::Rerank,
                provider_id: "remote/voyageai".to_string(),
                model_id: "rerank-2".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .reranker("rerank/voyageai")
            .await
            .expect("Failed to resolve reranker model");

        let docs = vec![
            "The cat sat on the mat",
            "Machine learning is a subset of AI",
            "Rust is a systems programming language",
        ];
        let results = model
            .rerank("programming language", &docs)
            .await
            .expect("Rerank failed");

        assert!(!results.is_empty());
        println!("Voyage AI remote rerank test passed");
        for r in &results {
            println!("  index={}, score={:.4}", r.index, r.score);
        }
    }

    #[cfg(not(feature = "provider-voyageai"))]
    {
        eprintln!("Skipping - provider-voyageai feature not enabled");
    }
}

// =============================================================================
// COHERE REMOTE TESTS
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_cohere_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("CO_API_KEY") {
        eprintln!("Skipping - CO_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-cohere")]
    {
        use uni_xervo::provider::cohere::RemoteCohereProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteCohereProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/cohere".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/cohere".to_string(),
                model_id: "embed-english-v3.0".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({"input_type": "search_document"}),
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/cohere")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Cohere embeddings"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert_eq!(embeddings.vectors[0].len(), 1024);

        println!("Cohere remote embedding test passed");
    }

    #[cfg(not(feature = "provider-cohere"))]
    {
        eprintln!("Skipping - provider-cohere feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_cohere_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("CO_API_KEY") {
        eprintln!("Skipping - CO_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-cohere")]
    {
        use uni_xervo::provider::cohere::RemoteCohereProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteCohereProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/cohere".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/cohere".to_string(),
                model_id: "command-r-plus".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/cohere")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user("Say 'Hello from Cohere' and nothing else.")];
        let options = GenerationOptions {
            max_tokens: Some(20),
            temperature: Some(0.0),
            top_p: None,
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        println!("Cohere remote generation test passed: {}", result.text);
    }

    #[cfg(not(feature = "provider-cohere"))]
    {
        eprintln!("Skipping - provider-cohere feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_cohere_remote_rerank() {
    require_expensive_tests!();

    if !has_api_key("CO_API_KEY") {
        eprintln!("Skipping - CO_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-cohere")]
    {
        use uni_xervo::provider::cohere::RemoteCohereProvider;

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteCohereProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "rerank/cohere".to_string(),
                task: ModelTask::Rerank,
                provider_id: "remote/cohere".to_string(),
                model_id: "rerank-english-v3.0".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::Value::Null,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .reranker("rerank/cohere")
            .await
            .expect("Failed to resolve reranker model");

        let docs = vec![
            "The cat sat on the mat",
            "Machine learning is a subset of AI",
            "Rust is a systems programming language",
        ];
        let results = model
            .rerank("programming language", &docs)
            .await
            .expect("Rerank failed");

        assert!(!results.is_empty());
        println!("Cohere remote rerank test passed");
        for r in &results {
            println!("  index={}, score={:.4}", r.index, r.score);
        }
    }

    #[cfg(not(feature = "provider-cohere"))]
    {
        eprintln!("Skipping - provider-cohere feature not enabled");
    }
}

// =============================================================================
// AZURE OPENAI REMOTE TESTS
// =============================================================================

#[tokio::test]
#[ignore]
async fn test_azure_openai_remote_embedding() {
    require_expensive_tests!();

    if !has_api_key("AZURE_OPENAI_API_KEY") {
        eprintln!("Skipping - AZURE_OPENAI_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-azure-openai")]
    {
        use uni_xervo::provider::azure_openai::RemoteAzureOpenAIProvider;

        let resource_name =
            env::var("AZURE_OPENAI_RESOURCE").unwrap_or_else(|_| "my-resource".to_string());

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteAzureOpenAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/azure".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/azure-openai".to_string(),
                model_id: "text-embedding-ada-002".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({
                    "resource_name": resource_name
                }),
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/azure")
            .await
            .expect("Failed to resolve embedding model");

        let texts = vec!["Hello world", "Azure OpenAI"];
        let embeddings = model.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.vectors.len(), 2);
        assert!(!embeddings.vectors[0].is_empty());

        println!("Azure OpenAI remote embedding test passed");
    }

    #[cfg(not(feature = "provider-azure-openai"))]
    {
        eprintln!("Skipping - provider-azure-openai feature not enabled");
    }
}

#[tokio::test]
#[ignore]
async fn test_azure_openai_remote_generation() {
    require_expensive_tests!();

    if !has_api_key("AZURE_OPENAI_API_KEY") {
        eprintln!("Skipping - AZURE_OPENAI_API_KEY not set");
        return;
    }

    #[cfg(feature = "provider-azure-openai")]
    {
        use uni_xervo::provider::azure_openai::RemoteAzureOpenAIProvider;

        let resource_name =
            env::var("AZURE_OPENAI_RESOURCE").unwrap_or_else(|_| "my-resource".to_string());

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteAzureOpenAIProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/azure".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/azure-openai".to_string(),
                model_id: "gpt-4o".to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({
                    "resource_name": resource_name
                }),
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/azure")
            .await
            .expect("Failed to resolve generator model");

        let messages = vec![Message::user("Say 'Hello from Azure' and nothing else.")];
        let options = GenerationOptions {
            max_tokens: Some(20),
            temperature: Some(0.0),
            top_p: None,
            ..Default::default()
        };

        let result = model
            .generate(&messages, options)
            .await
            .expect("Generation failed");

        assert!(!result.text.is_empty());
        println!(
            "Azure OpenAI remote generation test passed: {}",
            result.text
        );
    }

    #[cfg(not(feature = "provider-azure-openai"))]
    {
        eprintln!("Skipping - provider-azure-openai feature not enabled");
    }
}

/// Azure OpenAI does not support Rerank — verify it is rejected without a network call.
#[tokio::test]
#[cfg(feature = "provider-azure-openai")]
async fn test_azure_openai_rerank_capability_mismatch() {
    use uni_xervo::provider::azure_openai::RemoteAzureOpenAIProvider;
    use uni_xervo::traits::ModelProvider;

    // SAFETY: test-scoped env setup
    unsafe { std::env::set_var("AZURE_OPENAI_API_KEY", "test-key") };

    let provider = RemoteAzureOpenAIProvider::new();
    let spec = ModelAliasSpec {
        alias: "rerank/azure".to_string(),
        task: ModelTask::Rerank,
        provider_id: "remote/azure-openai".to_string(),
        model_id: "gpt-4o".to_string(),
        revision: None,
        warmup: WarmupPolicy::Lazy,
        required: false,
        timeout: None,
        load_timeout: None,
        retry: None,
        options: serde_json::json!({"resource_name": "test-resource"}),
    };
    let result = provider.load(&spec).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("does not support task")
    );

    // SAFETY: test-scoped env cleanup
    unsafe { std::env::remove_var("AZURE_OPENAI_API_KEY") };
}

// =============================================================================
// LLAMA.CPP REMOTE TESTS
// =============================================================================

/// Non-network: a task the provider does not serve is refused at load.
///
/// `embed`, `generate`, `rerank` and `document_extract` are supported; `raw`
/// is not, and never will be — `llama-server` exposes no tensor-level
/// endpoint.
#[tokio::test]
async fn test_llamacpp_unsupported_task_capability_mismatch() {
    #[cfg(feature = "provider-llamacpp")]
    {
        use uni_xervo::provider::llamacpp::RemoteLlamaCppProvider;
        use uni_xervo::traits::ModelProvider;

        let provider = RemoteLlamaCppProvider::new();
        let spec = ModelAliasSpec {
            alias: "raw/llamacpp".to_string(),
            task: ModelTask::Raw,
            provider_id: "remote/llamacpp".to_string(),
            model_id: "bge-small-en-v1.5".to_string(),
            revision: None,
            warmup: WarmupPolicy::Lazy,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::json!({
                "base_url": "http://127.0.0.1:8080/v1",
                "max_input_tokens": 512,
                "embedding_dimensions": 384
            }),
        };
        let err = provider
            .load(&spec)
            .await
            .expect_err("raw must not load on remote/llamacpp");
        assert!(
            err.to_string().contains("does not support task"),
            "unexpected error: {err}"
        );
    }
    #[cfg(not(feature = "provider-llamacpp"))]
    {
        eprintln!("Skipping - provider-llamacpp feature not enabled");
    }
}

/// Real request against a running llama-server with the BGE Small GGUF.
///
/// Exercises the full pipeline against the actual server: short texts go as
/// strings, a ~3000-word text is tokenized, truncated to 512 ids, and sent as
/// a token array in the same `input` batch (mixed string / int-array input),
/// and the result must be 384-dimensional unit vectors in input order.
///
/// Start the server with, e.g.:
/// `llama-server -m bge-small-en-v1.5-q8_0.gguf --embedding -c 512 -ub 512 --port 8080`
/// then `EXPENSIVE_TESTS=1 LLAMACPP_BASE_URL=http://127.0.0.1:8080/v1 cargo test
/// -p uni-xervo --test real_providers_test test_llamacpp -- --ignored`.
#[tokio::test]
#[ignore]
async fn test_llamacpp_remote_embedding() {
    require_expensive_tests!();
    let Ok(base_url) = env::var("LLAMACPP_BASE_URL") else {
        eprintln!("Skipping - LLAMACPP_BASE_URL not set");
        return;
    };

    #[cfg(feature = "provider-llamacpp")]
    {
        use uni_xervo::provider::llamacpp::RemoteLlamaCppProvider;

        let model_id =
            env::var("LLAMACPP_EMBED_MODEL").unwrap_or_else(|_| "bge-small-en-v1.5".to_string());
        let dims: usize = env::var("LLAMACPP_EMBED_DIMENSIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(384);
        let max_input_tokens: u64 = env::var("LLAMACPP_MAX_INPUT_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let mut options = serde_json::json!({
            "base_url": base_url,
            "max_input_tokens": max_input_tokens,
            "embedding_dimensions": dims,
            "request_timeout_secs": 120
        });
        if let Ok(key_env) = env::var("LLAMACPP_API_KEY_ENV") {
            options["api_key_env"] = serde_json::json!(key_env);
        }

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "embed/llamacpp".to_string(),
                task: ModelTask::Embed,
                provider_id: "remote/llamacpp".to_string(),
                model_id,
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .embedding("embed/llamacpp")
            .await
            .expect("Failed to resolve embedding model");

        // ~3000 words, far beyond BGE's 512-token window.
        let long_text: String = (0..3000)
            .map(|i| format!("passage{} retrieval memory benchmark", i % 97))
            .collect::<Vec<_>>()
            .join(" ");

        let batch = model
            .embed(&["Hello world", long_text.as_str(), "short"])
            .await
            .expect("Batch embedding failed");
        assert_eq!(batch.vectors.len(), 3);
        for (i, v) in batch.vectors.iter().enumerate() {
            assert_eq!(v.len(), dims, "vector {i} has wrong width");
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "vector {i} norm = {norm}");
        }

        // Order preservation: the long text embedded alone must match its
        // slot in the batch.
        let alone = model
            .embed(&[long_text.as_str()])
            .await
            .expect("Single embedding failed");
        let cosine: f32 = alone.vectors[0]
            .iter()
            .zip(&batch.vectors[1])
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            cosine > 0.999,
            "long text moved within the batch: cosine={cosine}"
        );

        // And it must differ from the short texts (sanity that truncation
        // produced a real embedding rather than an empty/degenerate one).
        let cos_short: f32 = batch.vectors[0]
            .iter()
            .zip(&batch.vectors[1])
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            cos_short < 0.99,
            "long and short embeddings identical: {cos_short}"
        );

        // Few characters, many tokens: under SentencePiece byte fallback
        // (Gemma) each Egyptian hieroglyph is several tokens, so a text of
        // fewer than `max_input_tokens` characters can still be too long. It
        // must be truncated, not rejected: two such texts sharing their first
        // `max_input_tokens` tokens then embed identically.
        let glyphs = |n: usize| -> String {
            (0..n)
                .map(|i| char::from_u32(0x13000 + (i % 1000) as u32).unwrap())
                .collect()
        };
        let n = (max_input_tokens as usize / 2).max(1);
        let (shorter, longer) = (glyphs(n), glyphs(n + 64));
        let root = base_url.trim_end_matches('/').trim_end_matches("/v1");
        let mut tokenize = reqwest::Client::new()
            .post(format!("{root}/tokenize"))
            .json(&serde_json::json!({ "content": shorter, "add_special": true }));
        if let Ok(key_env) = env::var("LLAMACPP_API_KEY_ENV")
            && let Ok(key) = env::var(key_env)
        {
            tokenize = tokenize.bearer_auth(key);
        }
        let token_count = tokenize
            .send()
            .await
            .expect("tokenize request")
            .json::<serde_json::Value>()
            .await
            .expect("tokenize JSON")["tokens"]
            .as_array()
            .map(|t| t.len())
            .unwrap_or(0);
        if token_count > max_input_tokens as usize {
            let glyph_vectors = model
                .embed(&[shorter.as_str(), longer.as_str()])
                .await
                .expect("an overlong hieroglyph text must be truncated, not rejected");
            let c: f32 = glyph_vectors.vectors[0]
                .iter()
                .zip(&glyph_vectors.vectors[1])
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                c > 0.9999,
                "{n} hieroglyphs ({token_count} tokens) were not truncated to \
                 {max_input_tokens}: cosine {c}"
            );
        } else {
            eprintln!(
                "Skipping hieroglyph truncation - {n} hieroglyphs are only {token_count} \
                 tokens for this model"
            );
        }

        println!("✓ llama.cpp remote embedding test passed");
    }
    #[cfg(not(feature = "provider-llamacpp"))]
    {
        let _ = base_url;
        eprintln!("Skipping - provider-llamacpp feature not enabled");
    }
}

/// Real text and vision generation against a running llama-server.
///
/// Both halves hit the same alias: whether images are accepted depends on the
/// server having been started with `--mmproj`, not on any option, so one
/// catalog entry covers text-only and vision servers alike. The vision half is
/// skipped (not failed) when the server has no projector loaded, which it
/// reports as an error naming multimodal support.
///
/// Start the server with, e.g.:
/// `llama-server -m gemma-4-E2B_q4_0-it.gguf --mmproj gemma-4-E2B-it-mmproj.gguf -c 4096 --port 8099`
/// then `EXPENSIVE_TESTS=1 LLAMACPP_CHAT_BASE_URL=http://127.0.0.1:8099/v1 cargo test
/// -p uni-xervo --test real_providers_test test_llamacpp_generation -- --ignored`.
#[tokio::test]
#[ignore]
async fn test_llamacpp_generation() {
    require_expensive_tests!();
    let Ok(base_url) = env::var("LLAMACPP_CHAT_BASE_URL") else {
        eprintln!("Skipping - LLAMACPP_CHAT_BASE_URL not set");
        return;
    };

    #[cfg(feature = "provider-llamacpp")]
    {
        use uni_xervo::provider::llamacpp::RemoteLlamaCppProvider;
        use uni_xervo::traits::{ContentBlock, ImageInput, MessageRole};

        let model_id = env::var("LLAMACPP_CHAT_MODEL").unwrap_or_else(|_| "local".to_string());
        let mut options = serde_json::json!({
            "base_url": base_url,
            "request_timeout_secs": 180
        });
        if let Ok(key_env) = env::var("LLAMACPP_API_KEY_ENV") {
            options["api_key_env"] = serde_json::json!(key_env);
        }

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "generate/llamacpp".to_string(),
                task: ModelTask::Generate,
                provider_id: "remote/llamacpp".to_string(),
                model_id,
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .generator("generate/llamacpp")
            .await
            .expect("Failed to resolve generator model");

        // --- text ---------------------------------------------------------
        let text = model
            .generate(
                &[
                    Message::system("Answer in one short sentence."),
                    Message::user("What colour is a clear midday sky on Earth?"),
                ],
                GenerationOptions {
                    max_tokens: Some(512),
                    temperature: Some(0.0),
                    ..Default::default()
                },
            )
            .await
            .expect("Text generation failed");

        // A generous budget on purpose: on a reasoning model the thinking phase
        // consumes `max_tokens` before `content` is reached, and a short
        // budget yields a legitimately empty answer rather than a failure.
        assert!(
            !text.text.trim().is_empty(),
            "no text generated (on a reasoning model, raise max_tokens)"
        );
        assert!(
            text.text.to_lowercase().contains("blue"),
            "unexpected answer: {:?}",
            text.text
        );
        let usage = text.usage.expect("llama-server always reports usage");
        assert!(usage.prompt_tokens > 0, "prompt_tokens = 0");
        assert!(usage.completion_tokens > 0, "completion_tokens = 0");
        assert_eq!(
            usage.total_tokens,
            usage.prompt_tokens + usage.completion_tokens
        );
        // Text-only generation never populates the diffusion / speech fields.
        assert!(text.images.is_empty());
        assert!(text.audio.is_none());

        // --- vision -------------------------------------------------------
        let fixture = format!(
            "{}/tests/fixtures/vision/earthrise.jpg",
            env!("CARGO_MANIFEST_DIR")
        );
        let image = std::fs::read(&fixture).expect("read vision fixture");

        let vision = model
            .generate(
                &[Message {
                    role: MessageRole::User,
                    content: vec![
                        ContentBlock::Text(
                            "What large round object is in this photograph? Answer in one word."
                                .to_string(),
                        ),
                        ContentBlock::Image(ImageInput::Bytes {
                            data: image,
                            media_type: "image/jpeg".to_string(),
                        }),
                    ],
                }],
                GenerationOptions {
                    max_tokens: Some(512),
                    temperature: Some(0.0),
                    ..Default::default()
                },
            )
            .await;

        match vision {
            Ok(result) => {
                assert!(!result.text.trim().is_empty(), "no vision text generated");
                let lower = result.text.to_lowercase();
                assert!(
                    lower.contains("earth") || lower.contains("planet") || lower.contains("moon"),
                    "vision model did not describe the image: {:?}",
                    result.text
                );
                assert!(
                    result
                        .usage
                        .as_ref()
                        .is_some_and(|u| u.prompt_tokens > usage.prompt_tokens),
                    "image tokens should widen the prompt beyond the text-only call"
                );
            }
            Err(e) => {
                let msg = e.to_string().to_lowercase();
                assert!(
                    msg.contains("multimodal") || msg.contains("image"),
                    "vision failed for a reason other than a missing projector: {e}"
                );
                eprintln!("Skipping vision half - server has no --mmproj loaded: {e}");
            }
        }
    }
    #[cfg(not(feature = "provider-llamacpp"))]
    {
        eprintln!("Skipping - provider-llamacpp feature not enabled");
    }
}

/// Real multimodal embedding against a running llama-server serving
/// EmbeddingGemma 2 with its projector.
///
/// Checks, against the actual server:
/// - text parity: the same texts through `embed` (string + token pre-pass)
///   and through `embed_multimodal` (`text` parts) must agree, cosine
///   ≥ 0.9999, or cross-modal search drifts with no error;
/// - cross-modal ranking: each image ranks its own caption first;
/// - audio: WAV bytes and PCM are accepted, the WAV bytes give the same
///   vector as the PCM they encode, and stereo PCM gives the same vector as
///   its mono mixdown;
/// - Matryoshka: `output_dimensions` vectors are unit length and the size
///   `dimensions()` reports;
/// - an overlong input is a non-retryable `InferenceError`.
///
/// Start the server with, e.g.:
/// `llama-server -m embeddinggemma-2-Q8_0.gguf --mmproj mmproj-BF16.gguf
/// --embeddings --pooling mean -c 8192 -b 8192 -ub 8192 --parallel 1 --port 8081`
/// (both files from `unsloth/embeddinggemma-2-GGUF`)
/// then `EXPENSIVE_TESTS=1 LLAMACPP_MM_BASE_URL=http://127.0.0.1:8081/v1 cargo test
/// -p uni-xervo --test real_providers_test test_llamacpp_remote_multimodal -- --ignored`.
/// `LLAMACPP_MM_MODEL` (default "embeddinggemma-2") and
/// `LLAMACPP_MM_DIMENSIONS` (default 768) are optional.
///
/// Video is checked too, through an alias that opts in with `modalities`.
/// The server decodes it with `ffprobe` and `ffmpeg`, so both must be on the
/// server's `PATH` (`apt install ffmpeg` on Linux; the official Windows
/// llama.cpp builds do not include them), or the video case fails with
/// "Failed to load image or audio file".
/// Set `LLAMACPP_MM_TEXT_ONLY_BASE_URL` to a second server running the same
/// model without `--mmproj` to check that it rejects an image permanently
/// rather than as an outage.
#[tokio::test]
#[ignore]
async fn test_llamacpp_remote_multimodal_embedding() {
    require_expensive_tests!();
    let Ok(base_url) = env::var("LLAMACPP_MM_BASE_URL") else {
        eprintln!("Skipping - LLAMACPP_MM_BASE_URL not set");
        return;
    };

    #[cfg(feature = "provider-llamacpp")]
    {
        use uni_xervo::error::RuntimeError;
        use uni_xervo::provider::llamacpp::RemoteLlamaCppProvider;
        use uni_xervo::traits::{
            AudioInput, ImageInput, MultimodalBlock, MultimodalInput, VideoInput,
        };

        let model_id =
            env::var("LLAMACPP_MM_MODEL").unwrap_or_else(|_| "embeddinggemma-2".to_string());
        let dims: u64 = env::var("LLAMACPP_MM_DIMENSIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(768);
        let mut shared = serde_json::json!({
            "base_url": base_url,
            "embedding_dimensions": dims,
            "request_timeout_secs": 300
        });
        if let Ok(key_env) = env::var("LLAMACPP_API_KEY_ENV") {
            shared["api_key_env"] = serde_json::json!(key_env);
        }
        let spec = |alias: &str, task: ModelTask, options: serde_json::Value| ModelAliasSpec {
            alias: alias.to_string(),
            task,
            provider_id: "remote/llamacpp".to_string(),
            model_id: model_id.clone(),
            revision: None,
            warmup: WarmupPolicy::Lazy,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options,
        };
        let mut text_opts = shared.clone();
        text_opts["max_input_tokens"] = serde_json::json!(8192);
        let mut small_opts = shared.clone();
        small_opts["output_dimensions"] = serde_json::json!(256);
        let mut video_opts = shared.clone();
        video_opts["modalities"] = serde_json::json!(["text", "image", "audio", "video"]);
        let text_only_url = env::var("LLAMACPP_MM_TEXT_ONLY_BASE_URL").ok();

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![
                spec("embed/eg2", ModelTask::Embed, text_opts),
                spec("embed-mm/eg2", ModelTask::EmbedMultimodal, shared.clone()),
                spec("embed-mm/eg2-256", ModelTask::EmbedMultimodal, small_opts),
                spec("embed-mm/eg2-video", ModelTask::EmbedMultimodal, video_opts),
                spec(
                    "embed-mm/text-only",
                    ModelTask::EmbedMultimodal,
                    serde_json::json!({
                        "base_url": text_only_url
                            .clone()
                            .unwrap_or_else(|| "http://127.0.0.1:9".to_string()),
                        "embedding_dimensions": dims,
                        "request_timeout_secs": 300
                    }),
                ),
            ])
            .build()
            .await
            .expect("Failed to build runtime");
        let text_model = runtime.embedding("embed/eg2").await.expect("embed alias");
        let mm_model = runtime
            .multimodal_embedder("embed-mm/eg2")
            .await
            .expect("embed_multimodal alias");
        let small = runtime
            .multimodal_embedder("embed-mm/eg2-256")
            .await
            .expect("256 alias");

        let cosine = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let unit = |v: &[f32]| -> f32 { v.iter().map(|x| x * x).sum::<f32>().sqrt() };
        let text = |s: &str| MultimodalBlock::Text(s.to_string());
        let one = |b: MultimodalBlock| MultimodalInput { blocks: vec![b] };

        // --- text parity --------------------------------------------------
        let texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Photosynthesis turns light into chemical energy.",
            "A short query",
        ];
        let via_embed = text_model.embed(&texts).await.expect("embed");
        let via_mm = mm_model
            .embed(texts.iter().map(|t| one(text(t))).collect())
            .await
            .expect("embed_multimodal text");
        for (i, (a, b)) in via_embed.vectors.iter().zip(&via_mm.vectors).enumerate() {
            assert_eq!(a.len(), dims as usize);
            let c = cosine(a, b);
            assert!(
                c >= 0.9999,
                "text {i}: embed vs embed_multimodal cosine {c}"
            );
        }

        // --- cross-modal ranking -------------------------------------------
        let fixture = format!(
            "{}/tests/fixtures/vision/earthrise.jpg",
            env!("CARGO_MANIFEST_DIR")
        );
        let earth = std::fs::read(&fixture).expect("read vision fixture");
        let red = solid_bmp(64, 64, [220, 20, 20]);
        let images = mm_model
            .embed(vec![
                one(MultimodalBlock::Image(ImageInput::Bytes {
                    data: earth,
                    media_type: "image/jpeg".into(),
                })),
                one(MultimodalBlock::Image(ImageInput::Bytes {
                    data: red,
                    media_type: "image/bmp".into(),
                })),
            ])
            .await
            .expect("image embedding");
        let captions = mm_model
            .embed(vec![
                one(text(
                    "a photograph of the Earth rising over the surface of the Moon",
                )),
                one(text("a plain square filled with solid red colour")),
            ])
            .await
            .expect("caption embedding");
        for (i, img) in images.vectors.iter().enumerate() {
            let own = cosine(img, &captions.vectors[i]);
            let other = cosine(img, &captions.vectors[1 - i]);
            assert!(own > other, "image {i}: own caption {own} <= other {other}");
        }

        // --- audio ----------------------------------------------------------
        let sr = 16_000u32;
        let mono: Vec<f32> = (0..sr)
            .map(|n| (2.0 * std::f32::consts::PI * 440.0 * n as f32 / sr as f32).sin() * 0.5)
            .collect();
        let stereo: Vec<f32> = mono.iter().flat_map(|s| [*s, *s]).collect();
        let wav = mono_wav_16bit(sr, &mono);
        let audio = mm_model
            .embed(vec![
                one(MultimodalBlock::Audio(AudioInput::Pcm {
                    sample_rate: sr,
                    channels: 1,
                    samples: mono,
                })),
                one(MultimodalBlock::Audio(AudioInput::Pcm {
                    sample_rate: sr,
                    channels: 2,
                    samples: stereo,
                })),
                one(MultimodalBlock::Audio(AudioInput::Bytes {
                    data: wav,
                    media_type: "audio/wav".into(),
                })),
            ])
            .await
            .expect("audio embedding");
        for v in &audio.vectors {
            assert!((unit(v) - 1.0).abs() < 1e-3);
        }
        let c = cosine(&audio.vectors[0], &audio.vectors[1]);
        assert!(c > 0.999, "stereo PCM drifted from its mono mixdown: {c}");
        let c = cosine(&audio.vectors[0], &audio.vectors[2]);
        assert!(c > 0.999, "WAV bytes drifted from the PCM they encode: {c}");

        // --- Matryoshka -----------------------------------------------------
        assert_eq!(small.dimensions(), 256);
        let cut = small
            .embed(vec![one(text(texts[0]))])
            .await
            .expect("256 embedding");
        assert_eq!(cut.vectors[0].len(), 256);
        assert!((unit(&cut.vectors[0]) - 1.0).abs() < 1e-4);

        // --- video ----------------------------------------------------------
        let video_model = runtime
            .multimodal_embedder("embed-mm/eg2-video")
            .await
            .expect("video alias");
        let clip = std::fs::read(format!(
            "{}/tests/fixtures/video/testsrc-2s.mp4",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("read video fixture");
        let video = video_model
            .embed(vec![one(MultimodalBlock::Video(VideoInput::Bytes {
                data: clip,
                media_type: "video/mp4".into(),
            }))])
            .await
            .expect("video embedding");
        assert_eq!(video.vectors[0].len(), dims as usize);
        assert!((unit(&video.vectors[0]) - 1.0).abs() < 1e-3);

        // --- server without --mmproj ----------------------------------------
        if text_only_url.is_some() {
            let text_only = runtime
                .multimodal_embedder("embed-mm/text-only")
                .await
                .expect("text-only alias");
            let red = solid_bmp(16, 16, [220, 20, 20]);
            let err = text_only
                .embed(vec![one(MultimodalBlock::Image(ImageInput::Bytes {
                    data: red,
                    media_type: "image/bmp".into(),
                }))])
                .await
                .expect_err("a server without --mmproj must reject an image");
            assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");
            assert!(!err.is_retryable(), "{err:?}");
        } else {
            eprintln!("Skipping no-mmproj check - LLAMACPP_MM_TEXT_ONLY_BASE_URL not set");
        }

        // --- overlong input -------------------------------------------------
        let long: String = (0..40_000)
            .map(|i| format!("word{}", i % 113))
            .collect::<Vec<_>>()
            .join(" ");
        let err = mm_model
            .embed(vec![one(text(&long))])
            .await
            .expect_err("overlong input must be rejected");
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err:?}");

        println!("✓ llama.cpp remote multimodal embedding test passed");
    }
    #[cfg(not(feature = "provider-llamacpp"))]
    {
        let _ = base_url;
        eprintln!("Skipping - provider-llamacpp feature not enabled");
    }
}

/// A 16-bit PCM mono WAV file holding `samples` (each in -1.0..=1.0).
#[allow(dead_code)]
fn mono_wav_16bit(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// A `w`×`h` 24-bit BMP of one colour, for image fixtures that need no
/// image codec dependency.
#[allow(dead_code)]
fn solid_bmp(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let row = (w * 3).div_ceil(4) * 4;
    let size = 54 + row * h;
    let mut b = Vec::with_capacity(size as usize);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&size.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0u8; 24]);
    for _ in 0..h {
        for _ in 0..w {
            b.extend_from_slice(&[rgb[2], rgb[1], rgb[0]]);
        }
        b.resize(b.len() + (row - w * 3) as usize, 0);
    }
    b
}

/// Real rerank against a running llama-server with a cross-encoder reranker.
///
/// The server must have been started with `--reranking`; without it every
/// request answers HTTP 501, which the provider surfaces as a non-retryable
/// error naming the flag.
///
/// Start the server with, e.g.:
/// `llama-server -m jina-reranker-v1-tiny-en-Q8_0.gguf --reranking -c 2048 --port 8098`
/// then `EXPENSIVE_TESTS=1 LLAMACPP_RERANK_BASE_URL=http://127.0.0.1:8098/v1 cargo test
/// -p uni-xervo --test real_providers_test test_llamacpp_rerank -- --ignored`.
#[tokio::test]
#[ignore]
async fn test_llamacpp_rerank() {
    require_expensive_tests!();
    let Ok(base_url) = env::var("LLAMACPP_RERANK_BASE_URL") else {
        eprintln!("Skipping - LLAMACPP_RERANK_BASE_URL not set");
        return;
    };

    #[cfg(feature = "provider-llamacpp")]
    {
        use uni_xervo::provider::llamacpp::RemoteLlamaCppProvider;

        let model_id = env::var("LLAMACPP_RERANK_MODEL").unwrap_or_else(|_| "local".to_string());
        let mut options = serde_json::json!({
            "base_url": base_url,
            "request_timeout_secs": 120
        });
        if let Ok(key_env) = env::var("LLAMACPP_API_KEY_ENV") {
            options["api_key_env"] = serde_json::json!(key_env);
        }

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "rerank/llamacpp".to_string(),
                task: ModelTask::Rerank,
                provider_id: "remote/llamacpp".to_string(),
                model_id,
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .reranker("rerank/llamacpp")
            .await
            .expect("Failed to resolve reranker model");

        // The answer is deliberately in the middle, so a provider that lost
        // the index mapping would rank the wrong document first.
        let docs = [
            "Bananas are a tropical fruit grown in warm climates.",
            "Paris is the capital and most populous city of France.",
            "Berlin is the capital of Germany.",
            "The Pacific Ocean is the largest ocean on Earth.",
        ];
        let scored = model
            .rerank("What is the capital of France?", &docs)
            .await
            .expect("Rerank failed");

        // One score per document, nothing dropped.
        assert_eq!(scored.len(), docs.len());
        let mut indices: Vec<usize> = scored.iter().map(|d| d.index).collect();
        indices.sort_unstable();
        assert_eq!(indices, (0..docs.len()).collect::<Vec<_>>());

        // Descending, and the right document on top.
        for pair in scored.windows(2) {
            assert!(
                pair[0].score >= pair[1].score,
                "not sorted descending: {scored:?}"
            );
        }
        assert_eq!(
            scored[0].index, 1,
            "expected the Paris document first, got {scored:?}"
        );

        // llama-server returns a sigmoid of the cross-encoder logit, so every
        // score is bounded — unlike `local/onnx`, which returns raw logits.
        for d in &scored {
            assert!(
                (0.0..=1.0).contains(&d.score),
                "score {} outside [0, 1]: {d:?}",
                d.score
            );
        }

        // Nothing to rank must not become a request the server would reject.
        assert!(
            model
                .rerank("anything", &[])
                .await
                .expect("empty rerank")
                .is_empty()
        );
    }
    #[cfg(not(feature = "provider-llamacpp"))]
    {
        eprintln!("Skipping - provider-llamacpp feature not enabled");
    }
}

/// Real document extraction against a running llama-server with a document VLM.
///
/// The server must have been started with `--mmproj`, since a page arrives as
/// an image; without a projector the call fails the same way vision generation
/// does. `style` must match the model's output dialect — `olmocr` for an
/// olmOCR-2 build, `granite-docling` for Granite-Docling, `mineru` for
/// MinerU 2.5 — and defaults to `olmocr`.
///
/// Start the server with, e.g.:
/// `llama-server -m olmOCR-2-7B-Q4_K_M.gguf --mmproj olmOCR-2-mmproj.gguf -c 8192 --port 8099`
/// then `EXPENSIVE_TESTS=1 LLAMACPP_DOCS_BASE_URL=http://127.0.0.1:8099/v1 cargo test
/// -p uni-xervo --test real_providers_test test_llamacpp_document_extract -- --ignored`.
///
/// Output is generative and non-deterministic, so the assertions are a smoke
/// test: non-empty Markdown that mentions the fixture's own words.
#[tokio::test]
#[ignore]
async fn test_llamacpp_document_extract() {
    require_expensive_tests!();
    let Ok(base_url) = env::var("LLAMACPP_DOCS_BASE_URL") else {
        eprintln!("Skipping - LLAMACPP_DOCS_BASE_URL not set");
        return;
    };

    #[cfg(feature = "provider-llamacpp")]
    {
        use uni_xervo::provider::llamacpp::RemoteLlamaCppProvider;
        use uni_xervo::traits::{DocExtractOptions, DocOutputFormat, ImageInput};

        let model_id = env::var("LLAMACPP_DOCS_MODEL").unwrap_or_else(|_| "local".to_string());
        let style = env::var("LLAMACPP_DOCS_STYLE").unwrap_or_else(|_| "olmocr".to_string());
        let options = serde_json::json!({
            "base_url": base_url,
            "style": style,
            // A page of transcription is slower than a chat turn, and the
            // per-page cap is 8000 tokens.
            "request_timeout_secs": 600
        });

        let runtime = ModelRuntime::builder()
            .register_provider(RemoteLlamaCppProvider::new())
            .catalog(vec![ModelAliasSpec {
                alias: "docext/llamacpp".to_string(),
                task: ModelTask::DocumentExtract,
                provider_id: "remote/llamacpp".to_string(),
                model_id,
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options,
            }])
            .build()
            .await
            .expect("Failed to build runtime");

        let model = runtime
            .document_extractor("docext/llamacpp")
            .await
            .expect("Failed to resolve document extractor");

        let fixture = format!(
            "{}/tests/fixtures/ocr/text_lines.png",
            env!("CARGO_MANIFEST_DIR")
        );
        let page = std::fs::read(&fixture).expect("read ocr fixture");

        let doc_options = DocExtractOptions {
            output: DocOutputFormat::Markdown,
            include_tables: true,
            include_formulas: true,
            include_bboxes: false,
        };

        let result = model
            .extract(
                vec![ImageInput::Bytes {
                    data: page.clone(),
                    media_type: "image/png".to_string(),
                }],
                doc_options.clone(),
            )
            .await;

        match result {
            Ok(pages) => {
                assert_eq!(pages.len(), 1, "one page in, one page out");
                let markdown = &pages[0].plain_markdown;
                assert!(
                    !markdown.trim().is_empty(),
                    "no markdown produced (on a reasoning-style VLM the per-page \
                     token budget may be exhausted before the transcription)"
                );
                // The fixture is rendered text; a working VLM reads some of it.
                let lower = markdown.to_lowercase();
                assert!(
                    lower.contains("hello") || lower.contains("world") || lower.len() > 20,
                    "transcription does not look like the fixture: {markdown:?}"
                );
                assert!(
                    !pages[0].blocks.is_empty(),
                    "markdown parsed to no blocks: {markdown:?}"
                );

                // Two pages means two requests and two results, in order.
                let two = model
                    .extract(
                        vec![
                            ImageInput::Bytes {
                                data: page.clone(),
                                media_type: "image/png".to_string(),
                            },
                            ImageInput::Bytes {
                                data: page,
                                media_type: "image/png".to_string(),
                            },
                        ],
                        doc_options,
                    )
                    .await
                    .expect("multi-page extraction failed");
                assert_eq!(two.len(), 2);
            }
            Err(e) => {
                let msg = e.to_string().to_lowercase();
                assert!(
                    msg.contains("multimodal") || msg.contains("image"),
                    "extraction failed for a reason other than a missing projector: {e}"
                );
                eprintln!("Skipping - server has no --mmproj loaded: {e}");
            }
        }
    }
    #[cfg(not(feature = "provider-llamacpp"))]
    {
        eprintln!("Skipping - provider-llamacpp feature not enabled");
    }
}

/// `ModelRuntime::verify` against the real services (rustic-ai/uni-xervo#66):
/// for each provider whose key is set, its real key verifies and a bogus key
/// is reported as Unauthorized without being echoed. Providers whose key is
/// unset are skipped.
#[tokio::test]
#[ignore]
#[allow(clippy::vec_init_then_push)] // Each push is feature-gated.
async fn test_verify_against_real_providers() {
    require_expensive_tests!();
    use uni_xervo::error::RuntimeError;
    use uni_xervo::inspect::{VerifyErrorKind, VerifyOutcome};

    const BOGUS: &str = "uni-xervo-bogus-key-0123456789";
    // SAFETY: this test is the only reader of this variable.
    unsafe { env::set_var("UNI_XERVO_BOGUS_KEY", BOGUS) };

    // (provider id, key env, task, model)
    let mut cases: Vec<(&str, &str, ModelTask, &str)> = Vec::new();
    #[cfg(feature = "provider-openai")]
    cases.push((
        "remote/openai",
        "OPENAI_API_KEY",
        ModelTask::Generate,
        "gpt-4o-mini",
    ));
    #[cfg(feature = "provider-anthropic")]
    cases.push((
        "remote/anthropic",
        "ANTHROPIC_API_KEY",
        ModelTask::Generate,
        "claude-3-5-haiku-latest",
    ));
    #[cfg(feature = "provider-mistral")]
    cases.push((
        "remote/mistral",
        "MISTRAL_API_KEY",
        ModelTask::Generate,
        "mistral-small-latest",
    ));
    #[cfg(feature = "provider-gemini")]
    cases.push((
        "remote/gemini",
        "GEMINI_API_KEY",
        ModelTask::Embed,
        "text-embedding-004",
    ));
    #[cfg(feature = "provider-cohere")]
    cases.push((
        "remote/cohere",
        "CO_API_KEY",
        ModelTask::Embed,
        "embed-english-v3.0",
    ));
    #[cfg(feature = "provider-voyageai")]
    cases.push((
        "remote/voyageai",
        "VOYAGE_API_KEY",
        ModelTask::Embed,
        "voyage-3",
    ));

    let mut builder = ModelRuntime::builder();
    #[cfg(feature = "provider-openai")]
    {
        builder = builder.register_provider(uni_xervo::provider::RemoteOpenAIProvider::new());
    }
    #[cfg(feature = "provider-anthropic")]
    {
        builder = builder.register_provider(uni_xervo::provider::RemoteAnthropicProvider::new());
    }
    #[cfg(feature = "provider-mistral")]
    {
        builder = builder.register_provider(uni_xervo::provider::RemoteMistralProvider::new());
    }
    #[cfg(feature = "provider-gemini")]
    {
        builder = builder.register_provider(uni_xervo::provider::RemoteGeminiProvider::new());
    }
    #[cfg(feature = "provider-cohere")]
    {
        builder = builder.register_provider(uni_xervo::provider::RemoteCohereProvider::new());
    }
    #[cfg(feature = "provider-voyageai")]
    {
        builder = builder.register_provider(uni_xervo::provider::RemoteVoyageAIProvider::new());
    }

    let mut catalog = Vec::new();
    let mut checked = Vec::new();
    for (provider, key_env, task, model) in &cases {
        if !has_api_key(key_env) {
            eprintln!("Skipping {provider} - {key_env} not set");
            continue;
        }
        let name = provider.trim_start_matches("remote/");
        for (suffix, env_name) in [("real", *key_env), ("bogus", "UNI_XERVO_BOGUS_KEY")] {
            catalog.push(ModelAliasSpec {
                alias: format!("verify/{name}-{suffix}"),
                task: *task,
                provider_id: provider.to_string(),
                model_id: model.to_string(),
                revision: None,
                warmup: WarmupPolicy::Lazy,
                required: false,
                timeout: None,
                load_timeout: None,
                retry: None,
                options: serde_json::json!({ "api_key_env": env_name }),
            });
        }
        checked.push(name.to_string());
    }
    if checked.is_empty() {
        eprintln!("Skipping - no provider keys set");
        return;
    }
    let runtime = builder
        .catalog(catalog)
        .build()
        .await
        .expect("build runtime");
    for (alias, result) in runtime.verify_all().await {
        if alias.ends_with("-real") {
            assert_eq!(result.unwrap(), VerifyOutcome::Verified, "{alias}");
        } else {
            let err = result.expect_err(&alias);
            assert!(
                matches!(
                    err,
                    RuntimeError::Verification {
                        kind: VerifyErrorKind::Unauthorized,
                        ..
                    }
                ),
                "{alias}: {err}"
            );
            assert!(
                !err.to_string().contains(BOGUS),
                "{alias} echoes the key: {err}"
            );
        }
    }
    eprintln!("verified: {checked:?}");
}
