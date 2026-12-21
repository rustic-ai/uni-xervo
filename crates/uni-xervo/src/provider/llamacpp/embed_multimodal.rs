//! [`ModelTask::EmbedMultimodal`](crate::api::ModelTask::EmbedMultimodal) on
//! `POST /v1/embeddings` with typed content parts.
//!
//! A `llama-server` built with typed content input on `/v1/embeddings`
//! (llama.cpp PR #29556) and started with `--mmproj` embeds text, images and
//! audio into one space, for models such as EmbeddingGemma 2
//! (`gemma-embedding2`, llama.cpp PR #30054). Each [`MultimodalInput`] becomes
//! one `{"content": [parts]}` element of the `input` array and yields one
//! vector:
//!
//! | block | part |
//! |-------|------|
//! | `Text(s)` | `{"type": "text", "text": s}` |
//! | `Image(Bytes)` | `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,<data>"}}` |
//! | `Image(Url)` | `{"type": "image_url", "image_url": {"url": u}}`, passed through |
//! | `Audio(Bytes)` | `{"type": "input_audio", "input_audio": {"data": <base64>, "format": "wav" \| "mp3" \| "flac"}}` |
//! | `Audio(Pcm)` | encoded to 16-bit mono WAV, then as above |
//! | `Video(Bytes)` | `{"type": "input_video", "input_video": {"url": "data:<mime>;base64,<data>"}}` |
//! | `Video(Url)` | `{"type": "input_video", "input_video": {"url": u}}` |
//!
//! The audio format comes from the MIME type: `audio/wav`, `audio/x-wav`,
//! `audio/wave`, `audio/vnd.wave` → `wav`; `audio/mpeg`, `audio/mp3`,
//! `audio/x-mp3`, `audio/mpeg3` → `mp3`; `audio/flac`, `audio/x-flac` →
//! `flac`. Any other type is rejected before sending.
//!
//! Every part shape above, video included, was confirmed against
//! `llama-server` build 13368 (an H.264 MP4 clip embeds as one vector).
//! Video is still opt-in: it is not in the default `modalities`, because a
//! clip expands into hundreds of tokens (669 for a 2 s 160×120 clip), so a
//! server has to be sized for it.
//!
//! An image or video URL is fetched by the server, which reaches only public
//! addresses unless it was started with `--media-allow-private-urls`. A
//! private or unresolvable host is rejected with HTTP 400, and a URL that
//! does not download with HTTP 500 "Failed to download image"; both surface
//! with the server's message and are neither retried nor counted against the
//! circuit breaker.
//!
//! # Checks before sending
//!
//! Before any request, every block's modality must be in `modalities`
//! ([`RuntimeError::CapabilityMismatch`] naming the alias otherwise), no input
//! may be empty, and audio bytes must have a mapped MIME type (both
//! [`RuntimeError::Config`]). What a server accepts depends on how it was
//! started, so `modalities` is per alias. Media is base64-encoded chunk by
//! chunk afterwards, so a large call never holds every encoded input at once.
//!
//! # Input length
//!
//! There is no token pre-pass: `/tokenize` sees only text, and the tokens an
//! image or clip expands into come from the projector. An overlong request
//! is rejected by the server and surfaces as a non-retryable
//! [`RuntimeError::InferenceError`] naming `--ubatch-size` and `--ctx-size`,
//! kept off the circuit breaker as every deterministic rejection is (see the
//! [parent module](super)).
//!
//! Batching and Matryoshka sizes work as in [`super::embed`]:
//! `max_batch_inputs` keeps each request inside `request_timeout_secs`, and
//! an image or clip counts as many tokens as the projector makes of it when
//! sizing a chunk. An error from a chunk names the inputs it covered.
//!
//! # Options
//!
//! Beyond the shared keys documented on the [parent module](super):
//!
//! | key | type | required | meaning |
//! |-----|------|----------|---------|
//! | `embedding_dimensions` | integer > 0 | yes | vector width the server returns (768 for EmbeddingGemma 2) |
//! | `output_dimensions` | integer > 0, ≤ `embedding_dimensions` | no | Matryoshka size: vectors are cut to this length and normalized again |
//! | `modalities` | array of `"text"`, `"image"`, `"audio"`, `"video"` | no | what this server accepts, default `["text", "image", "audio"]` |
//! | `max_batch_inputs` | integer > 0 | no | most inputs per HTTP request, default 8; keeps each request inside `request_timeout_secs` |
//!
//! An `embed` alias and an `embed_multimodal` alias on the same server must
//! use the same `output_dimensions`, or their vectors cannot be compared.

use super::embed::{
    finish_vectors, merge_usage, parse_embedding_dimensions, parse_max_batch_inputs,
    parse_output_dimensions,
};
use super::{LlamaCppCommon, PROVIDER_ID, call_through_breaker, post_json, with_chunk_context};
use crate::error::{Result, RuntimeError};
use crate::provider::remote_common::{encode_pcm_to_wav, parse_openai_embeddings_response};
use crate::traits::{
    AudioInput, EmbedResult, ImageInput, Modality, MultimodalBlock, MultimodalEmbeddingModel,
    MultimodalInput, VideoInput,
};
use async_trait::async_trait;
use base64::Engine;
use reqwest::Client;
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Modalities assumed when `modalities` is unset. Video works on
/// `llama-server` build 13368 but is opt-in, since a clip expands into
/// hundreds of tokens and the server has to be sized for it.
pub(crate) const DEFAULT_MODALITIES: [Modality; 3] =
    [Modality::Text, Modality::Image, Modality::Audio];

/// Wire name of a modality in the `modalities` option and in messages.
pub(crate) fn modality_name(m: Modality) -> &'static str {
    match m {
        Modality::Text => "text",
        Modality::Image => "image",
        Modality::Audio => "audio",
        Modality::Video => "video",
    }
}

fn modality_from_name(name: &str) -> Option<Modality> {
    match name {
        "text" => Some(Modality::Text),
        "image" => Some(Modality::Image),
        "audio" => Some(Modality::Audio),
        "video" => Some(Modality::Video),
        _ => None,
    }
}

/// Resolved, validated multimodal embedding configuration for one alias.
#[derive(Debug, Clone)]
pub(crate) struct EmbedMultimodalConfig {
    /// Options shared with every other task.
    pub common: LlamaCppCommon,
    /// Width the server returns.
    pub dimensions: u32,
    /// Matryoshka size the vectors are cut to, if set.
    pub output_dimensions: Option<u32>,
    /// What the server accepts.
    pub modalities: Vec<Modality>,
    /// Most inputs per HTTP request.
    pub max_batch_inputs: usize,
}

impl EmbedMultimodalConfig {
    /// Parse the alias `options`. The catalog validator already enforces the
    /// same rules, but `ModelProvider::load` is public, so this is defensive.
    pub(crate) fn from_options(options: &Value) -> Result<Self> {
        let common = LlamaCppCommon::from_options(options)?;
        let dimensions = parse_embedding_dimensions(options)?;
        let output_dimensions = parse_output_dimensions(options, dimensions)?;
        let max_batch_inputs = parse_max_batch_inputs(options)?;
        let modalities = parse_modalities(options)?;
        Ok(Self {
            common,
            dimensions,
            output_dimensions,
            modalities,
            max_batch_inputs,
        })
    }
}

fn parse_modalities(options: &Value) -> Result<Vec<Modality>> {
    let Some(raw) = options.get("modalities") else {
        return Ok(DEFAULT_MODALITIES.to_vec());
    };
    let bad = |detail: String| {
        RuntimeError::Config(format!(
            "Option 'modalities' for provider '{}' {}",
            PROVIDER_ID, detail
        ))
    };
    let items = raw
        .as_array()
        .ok_or_else(|| bad("must be an array of strings".to_string()))?;
    if items.is_empty() {
        return Err(bad("must not be empty".to_string()));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let name = item
            .as_str()
            .ok_or_else(|| bad("must be an array of strings".to_string()))?;
        let m = modality_from_name(name).ok_or_else(|| {
            bad(format!(
                "has unknown value '{}'; expected text, image, audio or video",
                name
            ))
        })?;
        if out.contains(&m) {
            return Err(bad(format!("lists '{}' more than once", name)));
        }
        out.push(m);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Wire mapping (pure)
// ---------------------------------------------------------------------------

/// `input_audio.format` for an audio MIME type, or `None` when the server
/// has no matching decoder. Parameters (`; codecs=…`) and case are ignored.
pub(crate) fn audio_format(media_type: &str) -> Option<&'static str> {
    let base = media_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" | "audio/x-mp3" | "audio/mpeg3" => Some("mp3"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        _ => None,
    }
}

fn b64(data: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(data)
}

fn data_uri(media_type: &str, data: &[u8]) -> String {
    format!("data:{};base64,{}", media_type, b64(data))
}

/// The error for audio bytes whose MIME type has no server decoder.
fn unmapped_audio_type(media_type: &str) -> RuntimeError {
    RuntimeError::Config(format!(
        "llama.cpp cannot embed audio of type '{}'; use WAV, MP3 or FLAC \
         (audio/wav, audio/mpeg, audio/flac) or AudioInput::Pcm",
        media_type
    ))
}

/// Map one block to its content part. Fails only on an unmapped audio MIME
/// type, which [`check_input`] already rejects before any request.
pub(crate) fn block_to_part(block: &MultimodalBlock) -> Result<Value> {
    Ok(match block {
        MultimodalBlock::Text(text) => json!({ "type": "text", "text": text }),
        MultimodalBlock::Image(ImageInput::Url(url)) => {
            json!({ "type": "image_url", "image_url": { "url": url } })
        }
        MultimodalBlock::Image(ImageInput::Bytes { data, media_type }) => json!({
            "type": "image_url",
            "image_url": { "url": data_uri(media_type, data) }
        }),
        MultimodalBlock::Audio(AudioInput::Bytes { data, media_type }) => {
            let format = audio_format(media_type).ok_or_else(|| unmapped_audio_type(media_type))?;
            json!({
                "type": "input_audio",
                "input_audio": { "data": b64(data), "format": format }
            })
        }
        MultimodalBlock::Audio(AudioInput::Pcm {
            sample_rate,
            channels,
            samples,
        }) => {
            let wav = encode_pcm_to_wav(*sample_rate, *channels, samples);
            json!({
                "type": "input_audio",
                "input_audio": { "data": b64(&wav), "format": "wav" }
            })
        }
        MultimodalBlock::Video(VideoInput::Bytes { data, media_type }) => json!({
            "type": "input_video",
            "input_video": { "url": data_uri(media_type, data) }
        }),
        MultimodalBlock::Video(VideoInput::Url(url)) => {
            json!({ "type": "input_video", "input_video": { "url": url } })
        }
    })
}

/// Check one input before anything is sent: it has blocks, every block's
/// modality is in the alias's `modalities`, and audio bytes have a MIME type
/// the server can decode.
pub(crate) fn check_input(
    alias: &str,
    modalities: &[Modality],
    index: usize,
    input: &MultimodalInput,
) -> Result<()> {
    if input.blocks.is_empty() {
        return Err(RuntimeError::Config(format!(
            "llama.cpp alias '{}': input {} has no blocks; every multimodal input \
             needs at least one",
            alias, index
        )));
    }
    for block in &input.blocks {
        let m = block.modality();
        if !modalities.contains(&m) {
            let configured: Vec<&str> = modalities.iter().map(|m| modality_name(*m)).collect();
            return Err(RuntimeError::CapabilityMismatch(format!(
                "llama.cpp alias '{}' does not accept {} input (input {}); its modalities \
                 are [{}]. Add '{}' to the alias's 'modalities' option if the server \
                 supports it (images, audio and video need --mmproj)",
                alias,
                modality_name(m),
                index,
                configured.join(", "),
                modality_name(m)
            )));
        }
        if let MultimodalBlock::Audio(AudioInput::Bytes { media_type, .. }) = block
            && audio_format(media_type).is_none()
        {
            return Err(unmapped_audio_type(media_type));
        }
    }
    Ok(())
}

/// One element of the `input` array: `{"content": [parts]}`.
pub(crate) fn input_to_json(input: &MultimodalInput) -> Result<Value> {
    let parts = input
        .blocks
        .iter()
        .map(block_to_part)
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({ "content": parts }))
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Multimodal embedding model backed by a llama.cpp server.
pub struct LlamaCppMultimodalEmbeddingModel {
    client: Client,
    cb: crate::reliability::CircuitBreakerWrapper,
    model_id: String,
    alias: String,
    cfg: EmbedMultimodalConfig,
}

impl LlamaCppMultimodalEmbeddingModel {
    pub(crate) fn new(
        client: Client,
        cb: crate::reliability::CircuitBreakerWrapper,
        model_id: String,
        alias: String,
        cfg: EmbedMultimodalConfig,
    ) -> Self {
        Self {
            client,
            cb,
            model_id,
            alias,
            cfg,
        }
    }

    /// Encode, send and decode one chunk. `offset` is the index of the
    /// chunk's first input within the whole call.
    async fn embed_chunk(&self, chunk: &[MultimodalInput], offset: usize) -> Result<EmbedResult> {
        let inputs = chunk
            .iter()
            .map(input_to_json)
            .collect::<Result<Vec<_>>>()?;
        let body = post_json(
            &self.client,
            &self.cfg.common,
            format!("{}/embeddings", self.cfg.common.base_url),
            &json!({
                "model": self.model_id,
                "input": inputs,
                "encoding_format": "float",
            }),
            None,
        )
        .await?;
        let result = parse_openai_embeddings_response("llama.cpp", &body, Some(inputs.len()))?;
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
impl MultimodalEmbeddingModel for LlamaCppMultimodalEmbeddingModel {
    async fn embed(&self, inputs: Vec<MultimodalInput>) -> Result<EmbedResult> {
        if inputs.is_empty() {
            return Ok(EmbedResult {
                vectors: Vec::new(),
                usage: None,
            });
        }
        // Every check runs before the first request; media is encoded chunk
        // by chunk afterwards.
        for (i, input) in inputs.iter().enumerate() {
            check_input(&self.alias, &self.cfg.modalities, i, input)?;
        }

        let total = inputs.len();
        let mut vectors = Vec::with_capacity(total);
        let mut usage = None;
        for (n, chunk) in inputs.chunks(self.cfg.max_batch_inputs).enumerate() {
            let start = n * self.cfg.max_batch_inputs;
            let end = start + chunk.len();
            let result = call_through_breaker(&self.cb, || self.embed_chunk(chunk, start))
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

    fn supported_modalities(&self) -> &[Modality] {
        &self.cfg.modalities
    }
}

impl crate::traits::ModelInfo for LlamaCppMultimodalEmbeddingModel {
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

    fn options() -> Value {
        json!({
            "base_url": "http://127.0.0.1:8081/v1",
            "embedding_dimensions": 768
        })
    }

    fn text(s: &str) -> MultimodalBlock {
        MultimodalBlock::Text(s.to_string())
    }

    // --- config -------------------------------------------------------------

    #[test]
    fn config_defaults() {
        let cfg = EmbedMultimodalConfig::from_options(&options()).unwrap();
        assert_eq!(cfg.dimensions, 768);
        assert_eq!(cfg.output_dimensions, None);
        assert_eq!(cfg.modalities, DEFAULT_MODALITIES.to_vec());
        assert_eq!(cfg.max_batch_inputs, 8);
    }

    #[test]
    fn config_reads_every_key() {
        let mut o = options();
        o["output_dimensions"] = json!(256);
        o["modalities"] = json!(["text", "video"]);
        o["max_batch_inputs"] = json!(2);
        let cfg = EmbedMultimodalConfig::from_options(&o).unwrap();
        assert_eq!(cfg.output_dimensions, Some(256));
        assert_eq!(cfg.modalities, vec![Modality::Text, Modality::Video]);
        assert_eq!(cfg.max_batch_inputs, 2);
    }

    #[test]
    fn config_requires_base_url_and_dimensions() {
        for missing in ["base_url", "embedding_dimensions"] {
            let mut o = options();
            o.as_object_mut().unwrap().remove(missing);
            let err = EmbedMultimodalConfig::from_options(&o).unwrap_err();
            assert!(err.to_string().contains(missing), "{err}");
        }
    }

    #[test]
    fn config_rejects_bad_modalities() {
        for (value, needle) in [
            (json!([]), "must not be empty"),
            (json!("text"), "array of strings"),
            (json!([1]), "array of strings"),
            (json!(["text", "smell"]), "unknown value 'smell'"),
            (json!(["text", "text"]), "more than once"),
        ] {
            let mut o = options();
            o["modalities"] = value;
            let err = EmbedMultimodalConfig::from_options(&o).unwrap_err();
            assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
            assert!(err.to_string().contains(needle), "{err}");
        }
    }

    #[test]
    fn config_rejects_output_dimensions_above_the_server_width() {
        let mut o = options();
        o["output_dimensions"] = json!(1024);
        let err = EmbedMultimodalConfig::from_options(&o).unwrap_err();
        assert!(err.to_string().contains("must not exceed"), "{err}");
    }

    // --- wire mapping -------------------------------------------------------

    #[test]
    fn audio_mime_types_map_to_server_formats() {
        for (mime, f) in [
            ("audio/wav", "wav"),
            ("audio/x-wav", "wav"),
            ("audio/wave", "wav"),
            ("audio/vnd.wave", "wav"),
            ("audio/mpeg", "mp3"),
            ("audio/mp3", "mp3"),
            ("audio/x-mp3", "mp3"),
            ("audio/mpeg3", "mp3"),
            ("audio/flac", "flac"),
            ("audio/x-flac", "flac"),
            ("Audio/WAV; codecs=1", "wav"),
        ] {
            assert_eq!(audio_format(mime), Some(f), "{mime}");
        }
        for mime in ["audio/ogg", "audio/aac", "video/mp4", ""] {
            assert_eq!(audio_format(mime), None, "{mime}");
        }
    }

    #[test]
    fn golden_parts_for_every_block_kind() {
        let cases: Vec<(MultimodalBlock, Value)> = vec![
            (text("hi"), json!({ "type": "text", "text": "hi" })),
            (
                MultimodalBlock::Image(ImageInput::Url("https://x.test/a.png".into())),
                json!({ "type": "image_url", "image_url": { "url": "https://x.test/a.png" } }),
            ),
            (
                MultimodalBlock::Image(ImageInput::Bytes {
                    data: vec![1, 2, 3],
                    media_type: "image/png".into(),
                }),
                json!({ "type": "image_url", "image_url": { "url": "data:image/png;base64,AQID" } }),
            ),
            (
                MultimodalBlock::Audio(AudioInput::Bytes {
                    data: vec![1, 2, 3],
                    media_type: "audio/mpeg".into(),
                }),
                json!({ "type": "input_audio", "input_audio": { "data": "AQID", "format": "mp3" } }),
            ),
            (
                MultimodalBlock::Audio(AudioInput::Bytes {
                    data: vec![1, 2, 3],
                    media_type: "audio/flac".into(),
                }),
                json!({ "type": "input_audio", "input_audio": { "data": "AQID", "format": "flac" } }),
            ),
            (
                MultimodalBlock::Video(VideoInput::Bytes {
                    data: vec![1, 2, 3],
                    media_type: "video/mp4".into(),
                }),
                json!({ "type": "input_video", "input_video": { "url": "data:video/mp4;base64,AQID" } }),
            ),
            (
                MultimodalBlock::Video(VideoInput::Url("https://x.test/v.mp4".into())),
                json!({ "type": "input_video", "input_video": { "url": "https://x.test/v.mp4" } }),
            ),
        ];
        for (block, expected) in cases {
            assert_eq!(block_to_part(&block).unwrap(), expected, "{block:?}");
        }
    }

    #[test]
    fn pcm_audio_is_sent_as_a_mono_wav() {
        let part = block_to_part(&MultimodalBlock::Audio(AudioInput::Pcm {
            sample_rate: 16_000,
            channels: 2,
            samples: vec![0.25, 0.75, -1.0, 1.0],
        }))
        .unwrap();
        assert_eq!(part["type"], json!("input_audio"));
        assert_eq!(part["input_audio"]["format"], json!("wav"));
        let wav = base64::engine::general_purpose::STANDARD
            .decode(part["input_audio"]["data"].as_str().unwrap())
            .unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 4, "two frames averaged to two mono samples");
    }

    #[test]
    fn an_unmapped_audio_type_is_a_config_error() {
        let err = block_to_part(&MultimodalBlock::Audio(AudioInput::Bytes {
            data: vec![0],
            media_type: "audio/ogg".into(),
        }))
        .unwrap_err();
        assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
        assert!(err.to_string().contains("audio/ogg"), "{err}");
    }

    #[test]
    fn an_input_is_wrapped_in_content() {
        let input = MultimodalInput {
            blocks: vec![
                text("caption"),
                MultimodalBlock::Image(ImageInput::Url("https://x.test/a.png".into())),
            ],
        };
        assert_eq!(
            input_to_json(&input).unwrap(),
            json!({ "content": [
                { "type": "text", "text": "caption" },
                { "type": "image_url", "image_url": { "url": "https://x.test/a.png" } },
            ] })
        );
    }

    // --- modality checks ----------------------------------------------------

    #[test]
    fn check_input_names_the_alias_the_modality_and_the_configured_list() {
        let input = MultimodalInput {
            blocks: vec![
                text("t"),
                MultimodalBlock::Video(VideoInput::Url("https://x.test/v.mp4".into())),
            ],
        };
        let err = check_input("embed-mm/eg2", &DEFAULT_MODALITIES, 3, &input).unwrap_err();
        assert!(
            matches!(err, RuntimeError::CapabilityMismatch(_)),
            "{err:?}"
        );
        let msg = err.to_string();
        for needle in [
            "embed-mm/eg2",
            "video input",
            "input 3",
            "[text, image, audio]",
        ] {
            assert!(msg.contains(needle), "{msg} lacks {needle}");
        }

        let image = MultimodalInput {
            blocks: vec![MultimodalBlock::Image(ImageInput::Url("u".into()))],
        };
        let err = check_input("a/b", &[Modality::Text], 0, &image).unwrap_err();
        assert!(err.to_string().contains("image input"), "{err}");
        assert!(err.to_string().contains("[text]"), "{err}");

        assert!(check_input("a/b", &DEFAULT_MODALITIES, 0, &image).is_ok());
    }

    #[test]
    fn check_input_rejects_an_empty_input() {
        let err = check_input(
            "a/b",
            &DEFAULT_MODALITIES,
            1,
            &MultimodalInput { blocks: vec![] },
        )
        .unwrap_err();
        assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
        assert!(err.to_string().contains("input 1"), "{err}");
    }

    #[test]
    fn check_input_rejects_an_unmapped_audio_type() {
        let input = MultimodalInput {
            blocks: vec![MultimodalBlock::Audio(AudioInput::Bytes {
                data: vec![0],
                media_type: "audio/ogg".into(),
            })],
        };
        let err = check_input("a/b", &DEFAULT_MODALITIES, 0, &input).unwrap_err();
        assert!(matches!(err, RuntimeError::Config(_)), "{err:?}");
        assert!(err.to_string().contains("audio/ogg"), "{err}");
    }
}
