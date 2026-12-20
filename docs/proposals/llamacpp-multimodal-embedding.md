# Multimodal Embedding and EmbeddingGemma 2 on `remote/llamacpp`

**Status:** Draft, for review
**Created:** 2026-12-19
**Author:** xervo team
**Target release:** `0.21.0` (minor: one public enum changes, see §6)
**Consumers:** uniko (default embedder moving to EmbeddingGemma 2), any caller of
`ModelRuntime::multimodal_embedder`

---

## 1. Summary

Add `ModelTask::EmbedMultimodal` to `remote/llamacpp`, so one alias can embed
text, images and audio through a running `llama-server` (and, if §9 checks out,
through gmlx). Add two options to the existing text `Embed` task so EmbeddingGemma
2 works fully there too. Add a `Video` block to `MultimodalBlock` so video can be
expressed at all.

No new provider. The server already speaks the OpenAI-style API this provider is
built on; what is missing is one task module, three options and one input type.

## 2. Motivation

- Gemma 4 E4B, our default generation model, runs fastest on MLX, and the same
  servers (llama-server, gmlx) can serve EmbeddingGemma 2. One provider covering
  both keeps the catalog to one provider id and one set of server options.
- EmbeddingGemma 2 is a 740M, Apache-2.0 model that embeds text, images, audio
  and video into one 768-dimensional space, with Matryoshka sizes of 512, 256 and
  128. Today xervo can reach multimodal embedding only through Cohere and Gemini,
  both remote and paid. There is no local path.
- The existing `remote/llamacpp` text `Embed` already runs EmbeddingGemma 2 text,
  but cannot produce the smaller sizes and sends every input in one request,
  which fails on large batches (§5.4).

## 3. Goals and non-goals

### Goals

- `EmbedMultimodal` on `remote/llamacpp`: text, image and audio blocks, one vector
  per `MultimodalInput`.
- Matryoshka sizes on both `Embed` and `EmbedMultimodal`, with `dimensions()`
  always equal to the length of the returned vectors.
- Inputs checked against the server's modalities before any request is sent.
- Batches split so a large ingest does not overflow the server's shared context.
- Video expressible in `MultimodalBlock`, sent where the server supports it.

### Non-goals

- Task prefixes (`task: search result | query: …`). The traits carry no
  query-versus-document distinction, and uniko already prepends prefixes for
  EmbeddingGemma 1. See open decision O3.
- Managing the server process. As with the rest of this provider, the server is
  started and configured outside xervo.
- Local (in-process) MLX. That is a separate design.
- Fixing the same dimension-size bug in `remote/gemini` and `remote/cohere`
  (their `embedding_dimensions` is never sent). Tracked separately.

## 4. Background: what llama-server supports

Verified against the llama.cpp sources and model pages listed in §12. Items marked
*unverified* come from secondary summaries and must be confirmed in phase 0.

| Fact | Detail |
|---|---|
| EmbeddingGemma 2 architecture | `gemma-embedding2`, PR #30054, merged 2026-10-06; text, vision and audio. Older builds fail with `unknown model architecture: 'gemma-embedding2'`. Build b11457 is reported working. |
| Mixed input on `/v1/embeddings` | PR #29556, merged 2026-09-28. Each input is `{"content": [parts]}` and yields one vector. Parts sent bare, without the `content` wrapper, are rejected with HTTP 400. |
| Part types | `text`; `image_url` with a `data:` URI or a public http(s) URL; `input_audio` as `{"data": <base64>, "format": "wav"}`; `input_video` as `{"url": <data: URI or URL>}` (confirmed on b13368; `{"data", "format"}` and `video_url` are accepted too). |
| Batch shape | `{"input": [{"content": [...]}, {"content": [...]}]}`. Plain strings may sit beside content objects in the same array (confirmed on b13368). |
| Server flags | `--embeddings --pooling mean`; `--mmproj <file>` for image, audio and video (not needed for text); `-ub` at least as long as the longest input. BF16 or Q8 weights only: FP16 gives NaN or degraded vectors. |
| Normalization | Done by the server (`--embd-normalize`, default 2, Euclidean). |
| Matryoshka | No request field. The client keeps the first N values and normalizes again. |
| Task prefixes | No server option. The client prepends them. |
| Context | 8,192 tokens shared across every input in one request. The model guides recommend `--parallel 1`. |
| Formats | Images: jpeg, png, gif, bmp, tga, pnm; webp needs ffmpeg. Audio: mp3, wav, flac. Video: an H.264 MP4 decodes on b13368; other containers not tested. |
| Audio | Works (a 17-second speech clip ranked correctly against captions), but the server logs it as experimental. |
| Video | Supported by the model; **untested** through llama-server by anyone we found. |
| One model per process | `--embeddings` makes a process embedding-only. Chat needs a second process, or router mode (`--models-preset`); whether router mode can mix an embedding-only and a chat preset is *unverified*. |
| Legacy route | `POST /embedding` with `image_data` returns 200 and a text-only vector, silently dropping the image. This design never uses that route. |

## 5. Design

### 5.1 Task wiring

- `RemoteLlamaCppProvider::capabilities()` adds `ModelTask::EmbedMultimodal`.
- `load()` gains an `EmbedMultimodal` arm returning
  `Arc<dyn MultimodalEmbeddingModel>`, built from a new module
  `provider/llamacpp/embed_multimodal.rs`, following the layout of `embed.rs`.
- `options_validation.rs` registers the task and its keys under
  `remote/llamacpp` (§5.3).
- The runtime side (`multimodal_embedder`, the instrumented wrapper, the handle
  cache slot, the mock) already exists and needs no change.

### 5.2 Wire mapping

Each `MultimodalInput` becomes one `{"content": [parts]}` element of `input`:

| `MultimodalBlock` | Part |
|---|---|
| `Text(s)` | `{"type": "text", "text": s}` |
| `Image(ImageInput::Bytes { data, media_type })` | `{"type": "image_url", "image_url": {"url": "data:<media_type>;base64,<data>"}}` |
| `Image(ImageInput::Url(u))` | `{"type": "image_url", "image_url": {"url": u}}`, passed through; the server fetches only public addresses unless started with `--media-allow-private-urls` |
| `Audio(AudioInput::Bytes { data, media_type })` | `{"type": "input_audio", "input_audio": {"data": <base64>, "format": f}}`, with `f` from the MIME type: `audio/wav`, `audio/x-wav`, `audio/wave` → `wav`; `audio/mpeg`, `audio/mp3` → `mp3`; `audio/flac`, `audio/x-flac` → `flac`. Any other type is rejected before sending. |
| `Audio(AudioInput::Pcm { .. })` | Encoded to 16-bit WAV, then as above |
| `Video(VideoInput::Bytes { .. })` (new, §6) | `{"type": "input_video", …}`, exact shape fixed in phase 0 |
| `Video(VideoInput::Url(u))` (new, §6) | as above, by URL |

The request body is `{"model": <model_id>, "input": [...], "encoding_format": "float"}`.
The response is parsed with the existing `parse_openai_embeddings_response`, with
`expected_len` set to the number of inputs in the request.

**Shared audio helper.** `encode_pcm_to_wav` moves from `gemini.rs` to
`remote_common.rs` (or a new `provider/audio.rs`) and is fixed to handle
`channels > 1`: interleaved samples are averaged to mono before encoding. Today it
ignores `channels` and writes stereo samples as mono at the wrong length. Gemini
picks up the fix.

### 5.3 Options

`EmbedMultimodal` takes the shared keys (`base_url`, `api_key_env`,
`request_timeout_secs`) plus:

| Key | Type | Required | Meaning |
|---|---|---|---|
| `embedding_dimensions` | integer > 0 | yes | Width the server returns (768 for EmbeddingGemma 2). Every vector is checked against it. |
| `output_dimensions` | integer > 0, ≤ `embedding_dimensions` | no | Matryoshka size. Vectors are cut to this length and normalized again. `dimensions()` returns it when set. |
| `modalities` | array of `"text"`, `"image"`, `"audio"`, `"video"` | no, default `["text", "image", "audio"]` | What this server accepts. Reported by `supported_modalities()`. |
| `max_batch_inputs` | integer > 0 | no, default 8 | Most inputs per HTTP request (§5.4). |

`Embed` gains `output_dimensions` and `max_batch_inputs` with the same meaning.
The existing keys and their behavior do not change. In particular,
`embedding_dimensions` keeps meaning "width the server returns".

`modalities` is per alias because, as with chat vision, what a server accepts
depends on how it was started (`--mmproj`), not on the model id. Video is not in
the default because nobody has tested it through llama-server.

Validation adds: `output_dimensions ≤ embedding_dimensions`; `modalities`
non-empty, known values, no duplicates; `max_batch_inputs > 0`.

### 5.4 Batching

The server's context is shared across every input in one request, and the model
guides recommend `--parallel 1`. Sending a thousand inputs at once fails. Both
`Embed` and `EmbedMultimodal` therefore split their input into chunks of
`max_batch_inputs`, send them **in order, one at a time**, and concatenate the
vectors. Sequential rather than concurrent, because with `--parallel 1`
concurrency only queues on the server and makes timeouts more likely.

The circuit breaker wraps each chunk's request separately, so one slow chunk does
not hold the breaker for the whole batch.

The default of 8 is a starting point. Phase 2 measures it against an image-heavy
batch and adjusts.

### 5.5 Input checks before sending

Before any request:

1. Every block's modality must be in `modalities`, otherwise
   `RuntimeError::CapabilityMismatch` naming the alias, the block's modality and
   the configured list.
2. An input with no blocks is rejected with `RuntimeError::Config`.
3. Audio bytes with an unmapped MIME type are rejected (§5.2).

This is the check the instrumented wrapper does not do today. It stays in the
provider rather than the wrapper, so other providers can be brought in line
separately.

### 5.6 Input length

There is no token pre-pass on `EmbedMultimodal`. `/tokenize` sees only text; the
tokens an image or audio clip expands into come from the projector and cannot be
counted ahead of time. That is the same reason the chat module has none.

An overlong request is rejected by the server, and `map_llamacpp_status` already
turns that into a non-retryable `RuntimeError::InferenceError` that names
`--ubatch-size` and `--ctx-size`. As in `embed.rs`, these deterministic errors are
returned from inside the breaker closure as `Ok(Err(..))`, so they do not trip it.

The text `Embed` path keeps its `/tokenize` pre-pass unchanged.

### 5.7 Text through both tasks must agree

The same text can reach the server two ways: as a string through `Embed`, after
the token pre-pass, or as a `text` part through `EmbedMultimodal`. If the two give
different vectors, cross-modal search drifts with no error. Phase 2 includes a
live test that embeds the same texts both ways and requires cosine ≥ 0.9999. If
they differ, the fix lands before release, not as a note in the docs.

### 5.8 Errors

| Situation | Error | Breaker |
|---|---|---|
| Block modality not in `modalities` | `CapabilityMismatch` | not called |
| Unmapped audio MIME type, empty input | `Config` | not called |
| Server rejects length | `InferenceError` naming `-ub` and `--ctx-size` | not counted |
| Server rejects the media (no `--mmproj`: HTTP 500 "image input is not supported - hint: … provide the mmproj"; undecodable bytes: HTTP 500 "Failed to load image or audio file", both on b13368) | `InferenceError`, matched by message since the status is a plain 500 | not counted |
| Wrong vector width | `ApiError` naming `embedding_dimensions` (existing `validate_dimensions`) | counted |
| 5xx, timeout, connection | `Unavailable`, `Timeout` (existing mapping) | counted |

## 6. Public API change: video input

`Modality::Video` exists, and Gemini advertises it, but `MultimodalBlock` has no
way to carry video. This RFC adds:

```rust
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum MultimodalBlock {
    Text(String),
    Image(ImageInput),
    Audio(AudioInput),
    Video(VideoInput),
}

/// A video input to a multimodal embedding model. As with images and audio,
/// providers do no file I/O: the caller loads the bytes.
#[derive(Debug, Clone)]
pub enum VideoInput {
    /// Raw container bytes (for example MP4) with a MIME type such as `"video/mp4"`.
    Bytes { data: Vec<u8>, media_type: String },
    /// A URL the provider passes to the server.
    Url(String),
}
```

- **Breaking.** `MultimodalBlock` is not `#[non_exhaustive]` today, so any caller
  that matches on it exhaustively stops compiling. Adding `#[non_exhaustive]` in
  the same release means the next variant will not break anyone. Per the release
  policy this is a minor bump, `0.21.0`, with an "Upgrading from 0.20" note in
  the changelog, matching how 0.20.0 handled `RuntimeError`.
- **Gemini** sends `Video` as `inline_data` (bytes) or `file_data` (URL), the
  same part shapes it uses for images and audio. Its `supported_modalities()`
  already claims video; a live test in phase 1 confirms the embed endpoint
  accepts it.
- **Cohere** rejects `Video` the way it rejects `Audio` today.
- **Mock** accepts it.

If reviewers prefer, §6 can ship alone, first, so the breaking change is not tied
to a server-dependent feature. See O1.

## 7. Server setup (documented, not managed)

The module docs carry tested commands. Starting points, from the Unsloth and
AtomicChat guides, to be confirmed in phase 0:

```text
# Text only
llama-server -m embeddinggemma-2-Q8_0.gguf --embeddings --pooling mean \
  -c 8192 -b 8192 -ub 8192 --parallel 1 --port 8081

# Text, image and audio
llama-server -m embeddinggemma-2-Q8_0.gguf --mmproj mmproj-embeddinggemma-2-Q8_0.gguf \
  --embeddings --pooling mean -c 8192 -b 8192 -ub 8192 --parallel 1 -ngl 99 --port 8081
```

Example catalog entries:

```json
{
  "alias": "embed/eg2",
  "task": "embed",
  "provider_id": "remote/llamacpp",
  "model_id": "embeddinggemma-2",
  "options": {
    "base_url": "http://127.0.0.1:8081/v1",
    "max_input_tokens": 8192,
    "embedding_dimensions": 768,
    "output_dimensions": 256
  }
}
```

```json
{
  "alias": "embed-mm/eg2",
  "task": "embed_multimodal",
  "provider_id": "remote/llamacpp",
  "model_id": "embeddinggemma-2",
  "options": {
    "base_url": "http://127.0.0.1:8081/v1",
    "embedding_dimensions": 768,
    "output_dimensions": 256,
    "modalities": ["text", "image", "audio"]
  }
}
```

Both aliases point at the same server. They must use the same
`output_dimensions`, or their vectors cannot be compared; the docs say so and
O4 asks whether the catalog should enforce it.

The minimum llama.cpp build (the first containing PR #30054) is stated in the
docs. The provider cannot detect the server version, so an older server fails
on the first request rather than at load.

## 8. Testing

### Unit (no server)

- Wire mapping for every block kind, including base64 and `data:` URI forms, and
  each audio MIME mapping. Golden JSON per case.
- PCM to WAV: header fields, mono passthrough, stereo averaged to mono, sample
  clamping.
- Matryoshka: cut length, unit norm after renormalizing, `dimensions()` value.
- Batching: chunk sizes, order kept across chunks, one vector per input,
  `expected_len` per chunk.
- Modality check: each rejected case names the right modality and alias.
- Options validation for every new key and its rejection messages, in
  `options_validation_llamacpp_test.rs` and `option_schemas_test.rs`.
- Error mapping and breaker behavior against `tests/common/mock_http.rs`.
- `Video` on Gemini, Cohere and the mock.

### Live (running server, opt-in, in `real_providers_test.rs`)

New environment variables beside the existing `LLAMACPP_*` set:
`LLAMACPP_MM_BASE_URL`, `LLAMACPP_MM_MODEL`, `LLAMACPP_MM_DIMENSIONS`.

- Text parity between `Embed` and `EmbedMultimodal` (§5.7).
- Reference match: vectors for fixed text, image and audio fixtures compared with
  vectors from the official sentence-transformers EmbeddingGemma 2, cosine ≥ 0.99
  (threshold set in phase 2 from Q8 against BF16).
- Cross-modal ranking: a small fixed set of image/caption and audio/caption pairs
  must rank correctly.
- Rejections: image against a server without `--mmproj`, an overlong input.

### Acceptance matrix

Add EmbeddingGemma 2 rows to `docs/TEST_MATRIX.md` for macOS and Linux CPU
servers.

## 9. gmlx

gmlx also serves `/v1/embeddings` with `image_url`, `input_audio` and
`input_video` parts, and handles `dimensions` and `prompt_name` on the server.
This design does not need either server-side feature: Matryoshka is done in the
client and prefixes are out of scope. What is unknown is whether gmlx accepts the
`{"content": [...]}` wrapper. If it does, this provider works against gmlx with
no extra code. If it does not, the one change is an option choosing the input
shape, decided in phase 0 rather than designed for now.

## 9a. Phase 0 results (2026-12-20)

Recorded against `llama-server` build 13368 (Homebrew, macOS arm64) with
EmbeddingGemma 2 Q8_0 and `mmproj-BF16.gguf` from `unsloth/embeddinggemma-2-GGUF`,
on one server with `--mmproj` and one without. gmlx was not tested.

| Request | Result |
|---|---|
| Plain string; `{"content": [{"type": "text"}]}` | 200, 768 dimensions, same token count |
| Plain string beside an image content object in one `input` array | 200, two vectors |
| Image on the server without `--mmproj` | HTTP 500, `server_error`, "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj" |
| `input_video` with `{"url": data:video/mp4;base64,…}`, a 2 s 160×120 H.264 clip | 200, 768 dimensions, 669 prompt tokens |
| Same clip as `input_video {"data", "format": "mp4"}` and as `video_url` | 200, identical token count |
| Media bytes the server cannot decode | HTTP 500, `server_error`, "Failed to load image or audio file" |
| Unknown part type | HTTP 400, `invalid_request_error`, "unsupported content[].type" |
| 40 000-word input with `-ub 2048` | HTTP 500, `server_error`, "input (121062 tokens) is too large to process. increase the physical batch size (current batch size: 2048)" |

Both media rejections are plain 500s that the first implementation mapped to
`Unavailable`, so they were retried and counted against the breaker. They are
now classified by message as permanent `InferenceError`s. Router mode and gmlx
remain unverified.

## 10. Phasing

| Phase | Work | Exit |
|---|---|---|
| 0. Confirm | Run llama-server (b11457 or later) and gmlx with EmbeddingGemma 2; record exact request and response bodies for text, image, audio and video, mixed batches, plain strings beside content objects, the no-mmproj error and the overlong error. | Every *unverified* item in §4 and §9 settled; §5.2 and §5.8 updated. |
| 1. Input type | §6: `Video`, `VideoInput`, `#[non_exhaustive]`, Gemini, Cohere, mock; shared PCM helper with the stereo fix. | Unit tests green; changelog upgrade note written. |
| 2. Provider | §5: module, options, batching, checks, errors; `output_dimensions` and `max_batch_inputs` on `Embed`. | Unit and live tests green; `max_batch_inputs` default measured. |
| 3. Docs and release | Module docs, user guide, test matrix rows, version bump to `0.21.0` everywhere it appears. | Local CI green (full suite, lint, types). |

## 11. Open decisions

- **O1. Ship §6 first, alone?** It is a breaking change that does not depend on
  any server. Shipping it separately keeps the provider work non-breaking.
  Recommendation: yes, if `0.21.0` is not already close.
- **O2. Text-only inputs in `EmbedMultimodal`.** Send them as `text` parts (simple,
  one code path) or as plain strings through the token pre-pass (same path as
  `Embed`, so parity is automatic, but two code paths and it depends on mixing
  strings with content objects, which is unverified). Recommendation: `text`
  parts, and rely on the §5.7 parity test.
- **O3. Task prefixes in xervo.** Leave them to callers (current state), or add a
  per-alias `prefix` option, with query and document as two aliases on the same
  server, as Cohere's `input_type` does. Recommendation: leave to callers until a
  second consumer needs it.
- **O4. Enforce matching `output_dimensions`** across aliases that point at the
  same model? It prevents a silent mismatch, but the catalog has no notion of
  "same model" today. Recommendation: document only.
- **O5. Video default.** Keep `video` out of the default `modalities` until a live
  test passes on llama-server. Recommendation: yes.

## 12. References

- llama.cpp PR #29556, typed content input on `/v1/embeddings`:
  https://github.com/ggml-org/llama.cpp/pull/29556
- llama.cpp issue #30082, EmbeddingGemma 2 request shape:
  https://github.com/ggml-org/llama.cpp/issues/30082
- llama-server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Unsloth, EmbeddingGemma 2 local setup: https://unsloth.ai/docs/models/embeddinggemma-2
- AtomicChat EmbeddingGemma 2 GGUF: https://huggingface.co/AtomicChat/embeddinggemma-2-GGUF
- EmbeddingGemma 2 launch post:
  https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2
- gmlx: https://github.com/asher/gmlx and https://asher.github.io/gmlx/api.html
- Existing code: `crates/uni-xervo/src/provider/llamacpp/embed.rs`,
  `crates/uni-xervo/src/provider/llamacpp/chat.rs`,
  `crates/uni-xervo/src/traits/multimodal.rs`,
  `crates/uni-xervo/src/provider/gemini.rs` (`encode_pcm_to_wav`)
