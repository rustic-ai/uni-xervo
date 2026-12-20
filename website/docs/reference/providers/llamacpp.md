# remote/llamacpp

## Uni-Xervo support

- Provider ID: `remote/llamacpp`
- Feature flag: `provider-llamacpp`
- Capabilities: `embed`, `embed_multimodal`, `generate`, `rerank`, `document_extract`

Targets a llama.cpp [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server).
Use `remote/openai` for generic OpenAI-compatible servers; use this provider when
the server is llama.cpp — for bounded embedding input, for text or vision
generation, for reranking against a locally served model, for text, image,
audio and video embedding with EmbeddingGemma 2, and for document extraction
with a GGUF document VLM.

One `llama-server` process serves one model, so aliases for different tasks
point at different servers (different `base_url`s).

## Why a dedicated provider

### `embed`

`llama-server` **never truncates embedding input**. Embedding models are
non-causal, so each input must fit in one physical batch (`--ubatch-size`) and
inside one slot's context (`--ctx-size` divided by `--parallel`); a longer
input is rejected with an HTTP error (`input (N tokens) is too large to
process` / `input (N tokens) is larger than the max context size`).

This provider bounds every input deterministically before embedding:

1. Every text is sent to the server's native `POST /tokenize` with
   `add_special: true`, which returns the exact ids the server would embed,
   special tokens included. No character count is a safe shortcut:
   SentencePiece byte fallback turns one character into several tokens
   (Gemma tokenizes 10 Egyptian hieroglyphs into 42 tokens). The call takes
   0.3–1.4 ms against 8–234 ms for the embedding.
2. A text that fits `max_input_tokens` is sent as the original string.
3. A longer text is tokenized again with `add_special: false`; comparing the
   two tells which trailing ids are special tokens (`[SEP]` for BERT, `<eos>`
   for Gemma). The leading ids plus those trailing special ids,
   `max_input_tokens` in all, are sent to `/v1/embeddings` as a **token
   array**. llama.cpp embeds integer arrays verbatim, so there is no lossy
   detokenize round trip.

Batches keep input order and return exactly one vector per input. Server-side
input-size rejections surface as `RuntimeError::InferenceError` naming
`max_input_tokens`; they are not retried and do not trip the circuit breaker.

A large call is split into chunks of `max_batch_inputs` (default 8), sent one
at a time and in order. The server limits each input, not the request — 256
inputs totalling 453k tokens went through one request on
`-c 2048 -ub 2048 --parallel 1` — so the reason to split is time:
`request_timeout_secs` bounds each request, and a chunk has to finish inside
it. Size the batch so that

```text
max_batch_inputs × longest input (tokens) ÷ server tokens per second < request_timeout_secs
```

On a 4-thread CPU, 8 inputs of about 2,000 tokens took 52 s against the
default 60 s. The alias-level `timeout` wraps the whole multi-chunk call, so
it has to allow for every chunk. Each chunk goes through the circuit breaker
on its own, an error names the inputs the failing chunk covered
(`inputs 8..16 of 20`), and usage is summed.

For Matryoshka models such as EmbeddingGemma 2, `output_dimensions` cuts every
vector to its first N values and normalizes it again (the server has no
request field for this). `dimensions()` reports `output_dimensions`, so it
always equals the returned vector length; `embedding_dimensions` keeps meaning
the width the server returns, and every vector is checked against it first.

### `embed_multimodal`

A `llama-server` with typed content input on `/v1/embeddings` (llama.cpp PR
#29556), started with `--mmproj`, embeds text, images, audio and video into one
space.
EmbeddingGemma 2 (architecture `gemma-embedding2`, llama.cpp PR #30054) is the
model this is built for. Each `MultimodalInput` becomes one
`{"content": [parts]}` element of `input` and yields one vector:

| Block | Part sent |
| --- | --- |
| `Text(s)` | `{"type": "text", "text": s}` |
| `Image(Bytes)` | `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,…"}}` |
| `Image(Url)` | `{"type": "image_url", "image_url": {"url": u}}`; the server fetches only public addresses unless started with `--media-allow-private-urls` |
| `Audio(Bytes)` | `{"type": "input_audio", "input_audio": {"data": <base64>, "format": f}}`, `f` from the MIME type: `audio/wav`, `audio/x-wav`, `audio/wave`, `audio/vnd.wave` → `wav`; `audio/mpeg`, `audio/mp3`, `audio/x-mp3`, `audio/mpeg3` → `mp3`; `audio/flac`, `audio/x-flac` → `flac` |
| `Audio(Pcm)` | encoded to 16-bit mono WAV (channels averaged), then as above |
| `Video(Bytes)` / `Video(Url)` | `{"type": "input_video", "input_video": {"url": …}}`; tested with an H.264 MP4 on `llama-server` build 13368 |

Before any request is sent, every block's modality must be in the alias's
`modalities` (otherwise `CapabilityMismatch` naming the alias), no input may be
empty, and audio must have one of the MIME types above (both `Config`). What a
server accepts depends on how it was started, so `modalities` is set per alias.
`video` works (tested on `llama-server` build 13368 with an H.264 MP4) but is
not in the default, because a clip expands into hundreds of tokens (669 for a
2 s 160×120 clip): add it to `modalities` once the server is sized for it.
The server decodes video with `ffprobe` and `ffmpeg`, which must be on its
`PATH`; without them every clip is rejected as undecodable while images and
audio still work. A
server started without `--mmproj` rejects any media part, and media bytes it
cannot decode or a media URL it cannot download are rejected too; each comes
back as a non-retryable `InferenceError` with the server's message that does
not count against the circuit breaker. A media URL on a private or
unresolvable host is an HTTP 400, a non-retryable `ApiError`.

There is no token pre-pass, for the same reason as for `generate`: the tokens
an image or clip expands into come from the projector. An overlong request
becomes a non-retryable `InferenceError` naming `--ubatch-size` and
`--ctx-size`. Batching and `output_dimensions` work as for `embed`.

An `embed` alias and an `embed_multimodal` alias on the same server must use
the same `output_dimensions`, or their vectors cannot be compared. Text sent
through either should give the same vector; the live test checks this.

### `generate`

Generation posts to `/v1/chat/completions`, including the multimodal `content`
parts array, so **the same alias does text and vision**. There is no option to
switch between them: whether images are accepted depends on the server having
been started with `--mmproj`, which is a property of the server process rather
than something the catalog can know. `ImageInput::Bytes` becomes a
`data:` URI and `ImageInput::Url` is passed through verbatim.

`max_tokens`, `temperature` and `top_p` from `GenerationOptions` are forwarded
when set and omitted otherwise, so the server's own defaults apply. `width` and
`height` are ignored — `llama-server` has no image-generation endpoint — and
`GenerationResult.images` / `.audio` are always empty.

There is **no** truncation pre-pass for generation. The embedding pre-pass works
by having the server count a prompt exactly, but `/tokenize` only sees text: the
tokens an image expands into are produced inside the multimodal projector and
are invisible to it. Context overflow is therefore left to the server, whose
rejection becomes a non-retryable `InferenceError` naming `--ctx-size`.

### `rerank`

Reranking posts to the server's own `/v1/rerank` with the `documents` request
key. The server must have been started with `--reranking` (or `--embedding
--pooling rank`) and a cross-encoder reranker such as
`gpustack/jina-reranker-v1-tiny-en-GGUF` or `bge-reranker-v2-m3`. A server
started without the flag answers HTTP 501 for every request; because that is a
permanent misconfiguration rather than an outage, it surfaces as a
non-retryable `InferenceError` carrying the server's own advice, and does not
count against the circuit breaker.

`top_n` is deliberately not sent: `RerankerModel::rerank` contracts to return a
score for **every** input document, and the server truncates when asked.
Truncate the returned slice instead — it is already sorted descending. Indices
are mapped back to the original `docs` positions and checked: an index past
the end, a repeat, or a missing result is an error rather than a score silently
attributed to the wrong document. `ScoredDoc.text` is always `None`, since the
caller already holds the originals.

An empty `docs` slice returns an empty result without a request, because
`llama-server` rejects an empty `documents` array with HTTP 400.

### `document_extract`

Document extraction is a vision generation call with a fixed prompt: a
rendered page image goes in, the model's transcription comes out, and the
shared `doc_parse` module turns that text into typed blocks. It therefore
posts to the same `/v1/chat/completions` endpoint as `generate`, and needs the
same `--mmproj` projector plus a document VLM — olmOCR-2, MinerU 2.5 or
Granite-Docling.

The `style` option names the loaded model's output dialect so the right parser
is applied. It selects the parser, not the model: it has to match whatever the
server actually loaded, because the three families emit different syntax for
the same page. The value is checked at catalog registration rather than at
load, so a typo fails when the catalog is read instead of on the first
extraction.

Pages are sent **one request each**, in order. That is what olmOCR-2 expects
— it is single-image — and it keeps a long document from being capped by one
shared `--ctx-size`. A page that fails fails the whole call: a partially
transcribed document silently missing page 7 is worse than an error. An empty
page list returns an empty result without a request. The whole document is one
circuit-breaker call, not one per page, so a half-open probe is a document.

The prompt and sampling policy follow olmOCR's reference pipeline:
`max_tokens` 8000 per page and `temperature` 0.1. They are not configurable —
they are part of what makes the output parseable.

`DocExtractOptions` is ignored, matching the provider this replaced. A
generative backend cannot be asked for trustworthy bounding boxes (it would
invent plausible ones) and the output format follows from the model's own
dialect, which `style` already names. Blocks carry whatever positions the
model emitted — Granite-Docling's DocTags do include `loc` attributes — and
`None` otherwise.

!!! warning "Rerank scores are not comparable with `local/onnx`"

    `llama-server` returns a **sigmoid** of the cross-encoder logit, bounded to
    `[0, 1]` and in practice small even for a strong match — 0.13 for an exact
    answer is typical. `local/onnx`'s cross-encoder returns the **raw logit**,
    unbounded in both directions. Rankings from the two agree; absolute scores
    do not, so a threshold tuned against one provider will not transfer.
    Neither score is rescaled, deliberately: a provider that quietly normalised
    would make the difference harder to notice.

!!! note "Reasoning models return the answer separately from the thinking"

    On a model with a thinking phase, `llama-server` puts the chain of thought
    in `reasoning_content` and the answer in `content`. Only `content` becomes
    `GenerationResult.text`. If `max_tokens` runs out *during* thinking, the
    call succeeds with non-zero token usage but **empty text** — the budget
    never reached the answer. Raise `max_tokens`.

## Authentication

None by default. `llama-server` started without `--api-key` ignores the
`Authorization` header. If the server does use `--api-key`, set `api_key_env`
to the environment variable holding the token.

## Uni-Xervo provider options

Shared by every task:

| Option | Type | Required | Description |
| --- | --- | --- | --- |
| `base_url` | string | yes | OpenAI-compatible root including `/v1`, e.g. `http://127.0.0.1:8080/v1` |
| `api_key_env` | string | no | Env var holding a bearer token |
| `request_timeout_secs` | integer > 0 | no | Per-HTTP-request timeout, default `60` |

`embed` only — these are **rejected** on any other task rather than ignored:

| Option | Type | Required | Description |
| --- | --- | --- | --- |
| `tokenizer_base_url` | string | no | Server root for `/tokenize` (outside `/v1`). Defaults to `base_url` with a trailing `/v1` removed |
| `max_input_tokens` | integer ≥ 3 | yes | Total token budget **including** special tokens. `512` for BGE / BERT models |

`embed` and `embed_multimodal`:

| Option | Type | Required | Description |
| --- | --- | --- | --- |
| `embedding_dimensions` | integer > 0 | yes | Vector width the server returns (`384` for `bge-small-en-v1.5`, `768` for EmbeddingGemma 2) |
| `output_dimensions` | integer > 0, ≤ `embedding_dimensions` | no | Matryoshka size: vectors are cut to this length and normalized again |
| `max_batch_inputs` | integer > 0 | no | Most inputs per HTTP request, default `8` |

`embed_multimodal` only:

| Option | Type | Required | Description |
| --- | --- | --- | --- |
| `modalities` | array of `text`, `image`, `audio`, `video` | no | What this server accepts, default `["text", "image", "audio"]`. Non-empty, no duplicates |

`document_extract` only — **rejected** on any other task rather than ignored:

| Option | Type | Required | Description |
| --- | --- | --- | --- |
| `style` | `granite-docling` \| `mineru` \| `olmocr` | no | Output dialect of the document VLM the server loaded, which selects the parser. Default `olmocr` |

`generate` and `rerank` take no options of their own. In particular there is no
option for vision, and none for the rerank response shape: the first depends on
whether the server was started with `--mmproj`, and the second follows from the
request key this crate sends (see below).

Authoritative Uni-Xervo option schema:

- <https://github.com/rustic-ai/uni-xervo/blob/main/crates/uni-xervo/schemas/provider-options/llamacpp.schema.json>

## Model ID

`model_id` is sent as the `model` field of `/tokenize`, `/v1/embeddings`,
`/v1/chat/completions` (both `generate` and `document_extract`) and
`/v1/rerank`. When `llama-server` runs in router mode (`--models-dir` /
`--models-preset`) it must equal the preset section name exactly; a
single-model server accepts any value.

## Server sizing

### Embedding

`max_input_tokens` must not exceed the server's `--ubatch-size`, nor
`--ctx-size` divided by `--parallel`: each slot gets an equal share of the
context, so `-c 8192 --parallel 4` allows 2,048 tokens per input. For BGE
Small, start the server with the model's real limit so
misconfiguration fails loudly instead of silently indexing past the model's
position table:

```bash
llama-server -m bge-small-en-v1.5-q8_0.gguf --embedding -c 512 -ub 512 --port 8080
```

If the provider returns an `InferenceError` mentioning `too large to process`
or `larger than the max context size`, the server's batch or per-slot context
is smaller than `max_input_tokens`.

### EmbeddingGemma 2

Needs a llama.cpp build with the `gemma-embedding2` architecture (llama.cpp PR
#30054; build b11457 is reported working). An older server fails on the first
request with `unknown model architecture`; the provider cannot detect the
server version at load. Use BF16 or Q8 weights: FP16 gives NaN or degraded
vectors. The model's context is 8,192 tokens per input, and its guides
recommend `--parallel 1`, which gives one slot the whole `--ctx-size`.

```bash
# Text only
llama-server -m embeddinggemma-2-Q8_0.gguf --embeddings --pooling mean \
  -c 8192 -b 8192 -ub 8192 --parallel 1 --port 8081

# Text, image, audio and video
llama-server -m embeddinggemma-2-Q8_0.gguf --mmproj mmproj-BF16.gguf \
  --embeddings --pooling mean -c 8192 -b 8192 -ub 8192 --parallel 1 --port 8081
```

Both files come from
[`unsloth/embeddinggemma-2-GGUF`](https://huggingface.co/unsloth/embeddinggemma-2-GGUF).
These commands were run against this provider on `llama-server` build 13368
(macOS arm64).

For video, `ffprobe` and `ffmpeg` must be on the server's `PATH`. On Linux
install them from the distribution (`apt install ffmpeg`). The official
Windows builds of llama.cpp do not include them: install a build linked from
[ffmpeg.org's download page](https://ffmpeg.org/download.html) and add its
`bin` directory to `PATH` before starting `llama-server`.

Task prefixes (`task: search result | query: …`) are not added by the
provider; callers prepend them.

### Generation

Size `--ctx-size` for the prompt plus the generation, and pass `--mmproj` for
vision. A projector costs context: the image tokens are added to the prompt, so
a vision server wants noticeably more context than the same model serving text.

```bash
llama-server -m model-q4_0.gguf -c 4096 --port 8081
```

```bash
llama-server -m model-q4_0.gguf --mmproj model-mmproj.gguf -c 8192 --port 8081
```

### Reranking

`--reranking` is required. Size `--ctx-size` for the longest
query-plus-document pair, since the cross-encoder sees both at once:

```bash
llama-server -m jina-reranker-v1-tiny-en-Q8_0.gguf --reranking -c 2048 --port 8098
```

### Document extraction

`--mmproj` is required, as for vision generation, and `--ctx-size` has to hold
the page's image tokens plus up to 8000 generated tokens:

```bash
llama-server -m olmOCR-2-7B-Q4_K_M.gguf --mmproj olmOCR-2-mmproj.gguf \
    -c 8192 --port 8099
```

Set `request_timeout_secs` generously — it bounds one page, and a full page of
transcription is far slower than a chat turn.

## Authoritative model and config docs

- llama-server README (endpoints, router mode, presets): <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
- BGE Small EN v1.5 GGUF: <https://huggingface.co/ggml-org/bge-small-en-v1.5-Q8_0-GGUF>
- Jina Reranker v1 Tiny EN GGUF (35 MB, enough to try reranking): <https://huggingface.co/gpustack/jina-reranker-v1-tiny-en-GGUF>
- EmbeddingGemma 2 GGUF: <https://huggingface.co/AtomicChat/embeddinggemma-2-GGUF>
- Typed content input on `/v1/embeddings`: <https://github.com/ggml-org/llama.cpp/pull/29556>

## Example catalog entry

```json
{
  "alias": "embed/default",
  "task": "embed",
  "provider_id": "remote/llamacpp",
  "model_id": "bge-small-en-v1.5",
  "options": {
    "base_url": "http://127.0.0.1:8080/v1",
    "max_input_tokens": 512,
    "embedding_dimensions": 384
  }
}
```

With a separately reachable tokenizer endpoint and an API key:

```json
{
  "alias": "embed/default",
  "task": "embed",
  "provider_id": "remote/llamacpp",
  "model_id": "rustic/bge-small-en-v1.5",
  "options": {
    "base_url": "http://127.0.0.1:8080/v1",
    "tokenizer_base_url": "http://127.0.0.1:8080",
    "max_input_tokens": 512,
    "embedding_dimensions": 384,
    "api_key_env": "LOCAL_LLM_API_KEY",
    "request_timeout_secs": 30
  }
}
```

EmbeddingGemma 2 for text at 256 dimensions, and a multimodal alias on the same
server with the same `output_dimensions`:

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

A generation alias — note that it carries none of the embedding keys:

```json
{
  "alias": "generate/local",
  "task": "generate",
  "provider_id": "remote/llamacpp",
  "model_id": "local",
  "options": {
    "base_url": "http://127.0.0.1:8081/v1",
    "request_timeout_secs": 180
  }
}
```

A rerank alias:

```json
{
  "alias": "rerank/local",
  "task": "rerank",
  "provider_id": "remote/llamacpp",
  "model_id": "jina-reranker-v1-tiny-en",
  "options": {
    "base_url": "http://127.0.0.1:8098/v1"
  }
}
```

A document-extraction alias:

```json
{
  "alias": "docext/olmocr",
  "task": "document_extract",
  "provider_id": "remote/llamacpp",
  "model_id": "local",
  "options": {
    "base_url": "http://127.0.0.1:8099/v1",
    "style": "olmocr",
    "request_timeout_secs": 600
  }
}
```

### Response shape

The server picks its response shape from the *request* key. `documents`, which
this provider always sends, returns the Jina form:

```json
{
  "model": "jina",
  "object": "list",
  "usage": { "prompt_tokens": 59, "total_tokens": 59 },
  "results": [
    { "index": 0, "relevance_score": 0.12988508 },
    { "index": 2, "relevance_score": 0.03485725 },
    { "index": 1, "relevance_score": 0.00940749 }
  ]
}
```

`texts` would instead return a bare array of `{"index", "score"}` (the TEI
form). The provider accepts both, in case a gateway in front of the server
normalises one into the other.
