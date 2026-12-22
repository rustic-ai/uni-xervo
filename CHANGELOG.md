# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [0.21.0] - 2026-12-20

### Upgrading from 0.20

`MultimodalBlock` has a new `Video(VideoInput)` variant and is now
`#[non_exhaustive]`, so a `match` on it outside this crate needs a wildcard
arm. Adding the next modality will then not break anyone. `VideoInput` is
exported from `uni_xervo::traits` and the prelude.

`ImageInput`, `AudioInput` and the new `VideoInput` are `#[non_exhaustive]`
too, so a `match` on them outside this crate also needs a wildcard arm.
Constructing their variants is unchanged.

A `remote/llamacpp` `embed` call is now split into `ceil(n / 8)` HTTP
requests (`max_batch_inputs`, default 8), sent one after another. A call
that used to be one request is now several, each bounded by
`request_timeout_secs`; the alias-level `timeout` covers all of them, so
raise it if it was sized for one request.

`remote/llamacpp` now tokenizes every `embed` input through `/tokenize`,
not only those longer than `max_input_tokens - 2` characters: one extra
request per input, under 2 ms each on build 13368.

`remote/llamacpp` `generate` and `document_extract` share the embedding
tasks' error classifier. An image sent to a server started without
`--mmproj`, media the server cannot decode or download, and a context
overflow are now non-retryable `InferenceError`s carrying the server's
message, where they used to be retryable `Unavailable`.

`remote/llamacpp` has one retry and circuit-breaker rule for every task: an
error counts against the breaker exactly when it is retryable (`Timeout`,
`Unavailable`, `RateLimited`). A refused or dropped connection is now a
retryable `Unavailable` instead of a non-retryable `ApiError`; HTTP 408 is
`Timeout`; every other 4xx (including 413) is a non-retryable error that no
longer counts against the breaker.

`AudioInput::Pcm` with `channels > 1` sent to `remote/gemini` is now averaged
to mono before it is wrapped in WAV. Before, stereo samples were written as
mono at twice the length, so callers that worked around it by mixing down
themselves can stop.

The kniv v8 additions to `NlpRequest`, `NlpResult` and
`NlpCalibrationOverrides` are new optional fields; those types were already
`#[non_exhaustive]`, so nothing outside the crate breaks. No catalog that
built under 0.20 fails to build under 0.21, and no existing option changes
meaning. One error message changed: a misplaced
`embedding_dimensions` on a `remote/llamacpp` alias now names both
`'embed', 'embed_multimodal'`.

### Added

- **kniv v8 support on `local/onnx`, through a vendored copy of the kniv
  runtime, to be replaced by the kniv crate.** The
  `dragonscale-ai/kniv-v8-{tiny,small,medium,large,xlarge-u,xlarge-d}-en`
  releases, revisions `v8.0`, `v8.1`, `v8.1.1` and `main`, load as an
  `NlpModel`. A release with `kniv.json` or `kniv_v8/__init__.py` is v8, or
  set `"generation": "v8"`. The runtime is kniv's own, copied into
  `provider/local_onnx/nlp_v8/vendor` by `scripts/vendor-kniv.sh` at a pinned
  commit (see its `VENDORED.md` and `NOTICE`; Apache-2.0), on uni-xervo's
  shared ONNX Runtime environment. v1 and v7 keep their own code paths.
- v8 results fill every field a v7 result fills. kniv's full output (schema
  1.0: open facts, verifier probabilities and verdicts, evidence, typed
  values, warnings) is in the new `NlpResult::document`, as JSON, when a
  request sets `NlpRequest::with_document(true)`; `with_reference_date`
  resolves relative times in typed values.
- `NlpCalibrationOverrides` gains the v8 settings `verifier`
  (`NlpVerifierOverride`), `drop_proforms`, `span_boost`, `trim_articles` and
  `open_facts`. v1 and v7 reject them with a `Config` error.
  `NlpVerifierOverride::Patch` holds an `NlpVerifierPatch`, which is
  `#[non_exhaustive]` and built with `NlpVerifierPatch::default().with_*`
  (`with_threshold`, `with_floor`, `with_veto`, `with_open_threshold`) and
  `NlpVerifierOverride::patch`, so kniv's further verifier settings can be
  added later without a break. `with_speakers` (`NlpVerifierSpeakers`) and
  `with_scope` (`NlpVerifierScope`) set how facts about a conversation's
  speakers are decided and which relations the verifier decides.
- `NlpFact::source` (`NlpFactSource`): `Schema` for the relation heads,
  `Route` for kniv v8's route, which decides relations the model was neither
  trained nor calibrated for. v7 facts are `Schema`.
- `NlpCalibration` gains `verifier` (`NlpVerifierSettings`),
  `drop_proforms`, `span_boost` and `trim_articles`, so a v8 model's
  `calibration()` gives the defaults of every setting a request can
  override. They are `None` on v7, and `with_overrides` applies them.
- `NlpModel::known_relations()` (the release's label bank: names with their
  descriptions) and `NlpModel::limits()` (`NlpLimits`: `max_input_bytes`,
  `max_relations`), filled for v8, empty and `None` elsewhere.
- New `local/onnx` NLP options for v8: `batch_windows`, `verify_files`,
  `max_concurrent` (requests at once per loaded model, default the CPU count
  capped at 4) and `label_cache_entries`. `variant` defaults to
  `"q8e,int8,fp16"` for v8. v8 runs on the CPU only; `execution_providers`
  naming anything else is a `Config` error.
- Goldens for `kniv-v8-tiny-en` `v8.1.1` at `q8e` and `fp32`, from the
  upstream `kniv` CLI (`scripts/gen-kniv-v8-goldens.py`), and the
  `nlp-kniv-v8*` acceptance suites.
- **Multimodal embedding on `remote/llamacpp`.** `embed_multimodal` embeds
  text, image, audio and video blocks through a `llama-server` with typed
  content input on `/v1/embeddings`, for EmbeddingGemma 2 served with
  `--mmproj`. One `{"content": [parts]}` element per input, one vector each.
  - Options: `embedding_dimensions` (required), `output_dimensions`,
    `modalities` (default `["text", "image", "audio"]`) and
    `max_batch_inputs`.
  - Every block is checked against `modalities` before anything is sent
    (`CapabilityMismatch` naming the alias), as are empty inputs and audio
    MIME types other than WAV, MP3 and FLAC (`Config`).
  - Overlong requests, media sent to a server without `--mmproj`, media
    bytes the server cannot decode, and media URLs it cannot download are
    non-retryable `InferenceError`s and do not trip the circuit breaker.
    llama-server reports the media cases as a plain HTTP 500, so they are
    recognised by message.
  - Video works on `llama-server` build 13368 (tested with an H.264 MP4) but
    stays out of the default `modalities`, because a clip expands into
    hundreds of tokens; add `"video"` to opt in.
  - Audio MIME types `audio/vnd.wave`, `audio/x-mp3` and `audio/mpeg3` map
    to WAV and MP3 as well. Media is base64-encoded chunk by chunk, after
    every input has been checked.
- **Matryoshka sizes and batching on `remote/llamacpp` `embed`.**
  `output_dimensions` cuts vectors to a shorter prefix and normalizes them
  again; `dimensions()` reports the cut width. `max_batch_inputs` (default
  8) splits a large call into chunks sent one at a time, in order, each
  through the circuit breaker on its own, so that each request finishes
  inside `request_timeout_secs`. The server limits each input to
  `min(--ubatch-size, --ctx-size / --parallel)` tokens, not the request:
  256 inputs totalling 453k tokens went through one request on
  `-c 2048 -ub 2048 --parallel 1`. Size it so that inputs per batch ×
  longest input ÷ server tokens per second stays under
  `request_timeout_secs` (on a 4-thread CPU, 8 inputs of about 2,000 tokens
  took 52 s against the default 60 s). An error from a chunk names the
  inputs it covered, and a wrong vector width names the caller's index.
  Both apply to `embed_multimodal` too.
- **`MultimodalBlock::Video` and `VideoInput`** (bytes or URL), with
  `MultimodalBlock::modality()`. `remote/gemini` sends video as `inline_data`
  or `file_data`; `remote/cohere` rejects it, as it does audio.
- A live test, `test_llamacpp_remote_multimodal_embedding`, gated on
  `LLAMACPP_MM_BASE_URL`: text parity between `embed` and `embed_multimodal`
  (cosine at least 0.9999), cross-modal ranking, audio, video, Matryoshka
  sizes and an overlong input, plus a no-`--mmproj` rejection check when
  `LLAMACPP_MM_TEXT_ONLY_BASE_URL` is set.

### Changed

- The `sha2` dev-dependency moves to 0.11, the version the vendored runtime
  uses. `provider-onnx` and `provider-onnx-dynamic` now pull in `half`,
  `schemars`, `sha1` and `sha2`.
- kniv v8: `ModelInfo` gains `revision()` and `precision()`, with default
  bodies returning `None`, so no implementation breaks. v8 reports the commit
  its release was loaded from and its precision chain.
- kniv v8: a request's schema is sent only where it is read. Relations go to
  kniv only when facts are asked for (`FACTS`, `with_document(true)` or the
  `open_facts` override), entity types only when entities are (`ENTITIES`,
  which `FACTS` implies, the document or `open_facts`), so a request for
  linguistic layers runs no relation graph. Requested output is unchanged.
- kniv v8: a `reference_date` that is not an ISO date (`YYYY-MM-DD`) is
  refused before inference, whether or not the document is asked for.
- kniv v8: `inter_op_num_threads` on a v8 alias logs a warning (v8 always
  runs one inter-op thread), as does `verify_files` on a v8.0 release, which
  has no `kniv.json` to hold hashes and is not verified.
- kniv detection: an option only v1 or v7 reads (`onnx_path`,
  `label_maps_path`, `max_seq_len`, `calibration_path`, `label_bank_path`)
  skips a repo's v8 probe, so v1 and v7 Hub loads make no extra listing
  request. A listing that neither the Hub nor the cache answers is now an
  error instead of a silent fallback to v7 or v1.
- The v8 goldens test fails when the default release's goldens are missing,
  counts facts as a multiset, and allows no differing decision on
  darwin-arm64 with the bundled ONNX Runtime (where they were recorded) and
  0.5% (at least one) elsewhere, down from 3%.

### Fixed

- The runtime's NLP wrapper now forwards `NlpModel::calibration()`; through
  `ModelRuntime::nlp_model` it returned `None` even for kniv v7 (since 0.20.0).
- `ModelRuntime::verify` and `verify_all` now return a future that is `Send`
  for every lifetime, so they can be called inside `tokio::spawn`,
  `pyo3_async_runtimes::tokio::future_into_py` and other code that requires
  a `Send` future. In 0.20.0 such callers failed to compile with
  "implementation of `FnOnce` is not general enough" (#73). New compile-time
  tests check every public async method of `ModelRuntime` and of the PDF
  extractor.
- **`remote/llamacpp` context overflow opened the circuit breaker.**
  llama-server build 13368 reports an input longer than one slot's context
  (`--ctx-size` divided by `--parallel`) as HTTP 400
  `exceed_context_size_error` "input (N tokens) is larger than the max
  context size (M tokens)". It was not recognised, so it became an
  `ApiError` that counted against the breaker, and after five such calls
  valid requests got `Unavailable`. It is now a non-retryable
  `InferenceError` naming `max_input_tokens`, `--ubatch-size`, `--ctx-size`
  and `--parallel`, and the older message is still recognised.
- **`remote/llamacpp` errors kept off the breaker inconsistently.** Only
  `InferenceError` was kept off the circuit breaker, so a 400
  `invalid_request_error` (a private or unresolvable media host, an unknown
  content part type) or a 401 counted against it. One shared helper now
  applies the same rule to `embed`, `embed_multimodal`, `rerank`,
  `generate` and `document_extract`: only retryable errors count.
- **`remote/llamacpp` "Failed to download image" lost its message.** A media
  URL that answers 404 (image or video) is an HTTP 500 that became a
  message-less, retryable `Unavailable`. It is now a non-retryable
  `InferenceError` with the server's message.
- **`remote/llamacpp` connection errors.** A refused connection was a
  non-retryable `ApiError`; it is now a retryable `Unavailable` that counts
  against the breaker, as a down server should. Timeouts stay `Timeout`.
- **`remote/llamacpp` HTTP 413** names `max_batch_inputs` and the body-size
  limit of a proxy in front of llama-server.
- **`remote/llamacpp` `embed` skipped `/tokenize` for short texts.** A text of
  at most `max_input_tokens - 2` characters was assumed to fit, which is
  false under SentencePiece byte fallback (Gemma turns 10 Egyptian
  hieroglyphs into 42 tokens), so it was rejected instead of truncated and
  the error blamed `max_input_tokens`. Every text is now tokenized.
- **`remote/llamacpp` `embed` truncation assumed a trailing special token.**
  It always moved the last id to the end of the truncated sequence. The
  trailing special tokens are now found by comparing `/tokenize` with and
  without `add_special`, so a model that adds only a leading token keeps
  its leading ids alone.
- **Stereo PCM sent to Gemini.** The WAV encoder, now shared by
  `remote/gemini` and `remote/llamacpp`, averages interleaved channels to
  mono instead of writing them as mono samples at the wrong length.
- **kniv v8 `max_concurrent` leak on cancellation.** A request's concurrency
  permit was held by the async caller, so a request cancelled by a timeout
  (which is retried) or by a failed sibling freed its slot while its work
  ran on. The permit now moves into the blocking task, and a dropped request
  stops at its next graph call through a forwarding backend that checks a
  cancellation flag. The forwarding is exact: the goldens still match with
  0 differences.
- **kniv v8 offline loading.** A cached v8 release could not load without
  the Hub, and a failed listing fell back to the v7 or v1 rules. Following
  upstream kniv's cache layout, a complete download now records
  `refs/<revision>` and `kniv-complete/<commit>/<chain>`; `HF_HUB_OFFLINE`
  is honoured; a commit with a complete marker skips the listing; a transient
  listing failure (connection, timeout, 5xx, 429) falls back to the cache,
  while 401, 403 and 404 stay errors; and a partial cached snapshot fails
  naming the missing files. Listing failures are logged at `warn`.
- **The v7 loader refuses kniv v8 releases.** A v8.0 release ships a
  v7-shaped `onnx/onnx_meta.json` and every v7 graph name; with
  `"generation": "v7"` it is now a `Config` error instead of a v7 load.
- **The packaged crate carries its LICENSE**, copied into
  `crates/uni-xervo/`. `NOTICE` points at kniv's actual repository,
  `milliondreams/Kniv` at commit `71f3c1e`.

### Documentation

- `remote/llamacpp` reference: `embed_multimodal`, the new options,
  EmbeddingGemma 2 server setup and example aliases. The multimodal traits
  guide, the Gemini and Cohere references, `TESTING.md` and
  `docs/TEST_MATRIX.md` (EmbeddingGemma 2, with a macOS run recorded) are updated.
- The design is in `docs/proposals/llamacpp-multimodal-embedding.md`.
- `remote/llamacpp` batching docs (module docs, option schema, reference page
  and RFC) no longer claim the server's context is shared by every input in
  a request; they give the per-input limit `min(--ubatch-size,
  --ctx-size / --parallel)`, the `max_batch_inputs` sizing rule against
  `request_timeout_secs`, and the measurements behind it. The EmbeddingGemma
  2 server commands name the real `unsloth` files and were run on build
  13368. The RFC's open decisions are marked resolved.
- The kniv v8 design is in `docs/proposals/kniv-v8-support.md`; the NLP guide
  and the `local/onnx` reference cover v8.
- kniv v8 docs: the NLP guide no longer lists `offset` and `rel_top` as
  per-request overrides (they are not); `verify_files` is documented as v8.1
  and later; the reference covers offline loading. The v8 goldens were
  recorded with ONNX Runtime 1.31 (`ort` 2.0.0-rc.15, bundled by
  `provider-onnx`); with `provider-onnx-dynamic` on an older ONNX Runtime, v8
  is untested. The RFC records the accepted deviations: no `api-31` bump,
  projection from per-window output, the vendor check run by hand rather than
  in CI, and the offline design.

## [0.20.0] - 2026-11-19

### Upgrading from 0.19

Catalog validation is stricter, so a catalog that built under 0.19 can now
fail when the runtime is built. Each of these was a misconfiguration that
0.19 accepted and then failed on, or got wrong, later:

- a task the bundled provider does not support (`remote/anthropic` with
  `embed`), which used to fail on first use;
- a value that used to go unchecked: `local/onnx` rerank `max_seq_len`, the
  `embed_hybrid` keys, OCR `det_*` keys without `det_onnx_path`, and an OCR
  `blank_class` that is not a non-negative integer;
- an OCR recognizer whose class count does not match its dictionary, which
  used to decode silently to the wrong text, now fails at load;
- a model `revision` that is a path (`../x`).

`RuntimeError`, `ProviderHealth` and `WarmupPolicy` are now
`#[non_exhaustive]`, so a `match` on them outside this crate needs a wildcard
arm. Error messages for an unsupported task, for a key that belongs to another
task, and for a duplicate alias in a catalog (which now names the alias) have
new wording. `graph_optimization_level` and the thread-count options
now take effect for every `local/onnx` task, so an alias that set them and was
silently ignored will now run with them. No function signature changed.

On `gpu-cuda` and `gpu-metal` builds, each accelerated `local/onnx` session
is now checked against CPU at load (`accelerator_check`, below). A model
whose accelerator output disagrees now loads on CPU and reports `["cpu"]`
instead of returning wrong results; one with no `cpu` in its
`execution_providers` fails to load instead. Loading an accelerated
session costs one extra CPU session build and one forward pass. Set
`"accelerator_check": "probe"` on an alias to get 0.19's behaviour back.

### Added

- **A reproducible acceptance matrix for the local backends (#63).**
  `scripts/acceptance.sh cpu|coreml|cuda` runs every opt-in real-model suite
  for one platform target:
  - ONNX embedding, reranking, sparse, multi-vector, the BGE-M3 hybrid (its
    widths pinned), kniv NLP v1 and v7, OCR, PDF to OCR, execution-provider
    reporting and skips, whisper.cpp, and the GPU inference tests.
  - It writes `target/acceptance/<target>/report.md`: each suite's result,
    test counts, time, peak memory and exact command, plus the model
    revisions the run used.
  - A manual GitHub Actions workflow (Acceptance) runs the CPU target.
  - `docs/TEST_MATRIX.md` holds the first results (macOS arm64, CPU and
    CoreML), which found two CoreML defects: PP-OCR recognition reads text
    wrong without error, and ModernBERT ColBERT models fail at inference.
    The accelerator check below handles both.
  - `scripts/test-integration.sh` no longer passes `--all-features`, which
    needed a CUDA toolchain to build. It runs the remote-provider tests and
    points to the matrix for the local ones.
  - On `cuda` and `coreml`, every model a suite loads must report that
    accelerator first, so a model that fell back to CPU fails its suite
    instead of passing unmeasured (the models CoreML moves to CPU by design
    are allowed: the OCR recognizer, the ModernBERT ColBERT models, and
    Qwen3 0.6B, whose empty past-key-values input CoreML rejects). Tests run one at a time there: in parallel, the models
    loading at once exhausted an 8 GB GPU and fell back. A suite that fails
    to build now fails the run; one whose tool is missing (cmake for
    whisper) is skipped.
  - The kniv v7 suites run the golden comparisons on both xlarge releases,
    from Hugging Face at the goldens' pinned revision, instead of only the
    model-agnostic tests on the tiny release. The goldens are regenerated
    for v7.1.2 with their provenance recorded. The comparison is exact on
    the goldens' own ONNX Runtime library (`nlp-kniv-v7-exact`, through
    `provider-onnx-dynamic`) and allows 2% of decisions to differ on other
    builds, which round some INT8 shapes differently. INT8 kernels also
    differ by CPU architecture, so macOS on Apple Silicon has its own golden
    set (`<tag>/darwin-arm64/`), which the test picks on that platform:
    against the linux-x86_64 goldens 2.65% of UltraBERT's decisions differed
    there; against its own, none do, in tolerant or exact mode.
  - The report's model list includes revision-pinned downloads (the kniv v7
    xlarge releases), which have a snapshot but no ref and were left out.

- **`local/onnx` checks an accelerator's output against CPU at load.** When
  a session attaches CUDA, CoreML or DirectML, the load runs a fixed probe
  input through it and through a CPU session of the same model, and keeps
  the accelerator only if the outputs agree (relative L2 error at most 0.2
  per output). A session that disagrees falls back to CPU with a `warn`
  giving the error, or fails to load when its `execution_providers` has no
  `cpu`. This replaces the per-model advice for the CoreML defects the
  matrix found: PP-OCR's recognizer now moves to CPU on its own while the
  detector stays on CoreML (correct text, about 2.7x faster than CPU alone),
  and the ModernBERT ColBERT models fall back to CPU instead of failing at
  inference. Models that run correctly stay accelerated; when CoreML or ONNX
  Runtime fixes a defect, the model moves back with no configuration change.
  - The new `accelerator_check` option (`"compare"`, the default; `"probe"`,
    which only checks the probe runs, as before; `"off"`) controls it per
    alias. CPU-only sessions never run it.
  - It covers dense, sparse, multi-vector and hybrid embedding, both
    rerankers and both OCR stages, each OCR stage checked separately.
  - Encoder probes now use a two-input batch of different lengths, which
    exercises padding.
  - The cost is one extra CPU session build and one forward pass per
    accelerated session at load.

- **`ModelRuntime` can be inspected without loading anything.** A readiness
  report or capability listing no longer needs its own copy of the catalog
  (#61):
  - `aliases()` and `alias(name)` return an `AliasSnapshot` per alias: task,
    provider, model, revision, warmup policy, whether it is required, its
    `LoadState` (`Registered`, `Loading`, `Loaded`, or `Failed` with the
    error and when), the execution providers once loaded, and, for remote
    aliases, the endpoint with credentials and query stripped and the name
    of the environment variable holding its credential. `options` are never
    exposed.
  - `providers()` lists the registered providers and the tasks each supports.
  - `prefetch_report(&[alias])` and `prefetch_all_report()` load aliases one
    at a time like `prefetch`, but carry on past failures and return every
    alias's result.
  - Load failures, including timeouts, model-warmup errors and background
    warmup, are now recorded per model until a later load succeeds; before,
    they were only logged. A model-warmup error is now also logged.
  - `ModelProvider::describe(&spec)` (defaulted) is how a provider fills in
    the endpoint and credential name; every bundled remote provider
    implements it.
- **Remote aliases can be checked for reachability and a valid key, on
  request (#66).** `ModelRuntime::verify(&[alias])` and `verify_all()` make
  one cheap authenticated request per remote alias, at most eight at a time:
  a models or model lookup for OpenAI, Anthropic, Cohere, Gemini and Mistral,
  `/health` (then `/tokenize` with a key) for llama.cpp, and an empty body
  posted to the alias's own endpoint for Azure OpenAI, Voyage AI and Vertex
  AI (a 400 proves the key, and for Vertex the project, without generating
  anything; Azure's `OperationNotSupported` is reported as a misconfigured
  alias). Nothing else
  contacts a remote provider: building, prefetching and `health()` are
  unchanged.
  - A failure is the new `RuntimeError::Verification { alias, provider_id,
    kind, detail }`, classed as `Unauthorized`, `NotFound`, `Unreachable`,
    `Timeout`, `RateLimited`, `Unavailable` or `Config`; its message never
    contains a key. Each check waits at most the alias's `load_timeout`,
    capped at 30 seconds.
  - Results show up as each alias's `verification` in `aliases()`, and
    `provider_health(id)` folds them in (`Degraded` when some verified
    aliases failed, `Unhealthy` when all did, never better than the
    provider's own `health()`), returning `health()` itself until one is
    verified.
  - `ModelProvider::verify(&spec)` is defaulted to `NotApplicable`, so
    third-party providers keep compiling.
  - `remote/gemini` no longer puts its API key into error messages: a
    transport error's text included the request URL, which carries the key.
  - See the new Startup Readiness guide.

- **`uni_xervo::schemas` publishes the catalog rules for configuration
  tools.** `MODEL_CATALOG` and `provider_options_schema(id)` return the JSON
  Schemas this crate version validates against; `bundled_providers()`,
  `supported_tasks(id)` and `option_keys(id, task)` return the table the
  runtime checks; `validate_options(id, task, options)` runs the runtime's own
  check on one alias. None of it needs a provider feature, a runtime or a model
  load. (#62)

### Changed

- **OCR rejects a recognizer whose class count does not match its
  dictionary.** A model must output blank + dictionary classes, or blank +
  dictionary + a space class; any other count is now a configuration error at
  load, or on the first run when the graph leaves the count dynamic, where
  before the unmatched classes were silently dropped from the text. A
  `blank_class` that is not a non-negative integer is now rejected when the
  catalog is built instead of being read as 0. (#68)
- **A catalog entry naming a task its bundled provider does not support is
  rejected when the catalog is built.** Before, only the multimodal tasks were
  checked there; `remote/anthropic` with `embed`, say, was accepted and failed
  on first use. The error lists the tasks the provider does support.
- **A key that belongs to another task is named as such for every bundled
  provider:** `Option 'embedding_dimensions' for provider 'remote/cohere'
  applies only to task 'embed' (got 'rerank')`. This replaces "only valid for
  embed tasks" on the remote providers, and "Unknown option" for, say, an
  ONNX OCR key on an embed alias.
- **Integer options written as whole-number floats are read as integers.**
  `"max_seq_len": 128.0`, as Python's `json` writes it, used to be rejected as
  "must be a positive integer"; the runtime now reads it as `128` everywhere,
  matching the schemas, where JSON Schema's `integer` accepts it.
- **`local/onnx` checks values it used to pass through:** `max_seq_len` on
  rerank, the `embed_hybrid` keys (`tokenizer_path`, `max_seq_len`, `top_k`,
  `token_type_ids`), and the OCR `det_*` keys even when `det_onnx_path` is not
  set.

### Documentation

- **The GPU setup guide names CUDA 13.** Since 0.19.0 the bundled ONNX
  Runtime (`ort` rc.15, ONNX Runtime 1.31) ships only a CUDA 13 build, but
  the guide still described CUDA 12: following it left the CUDA provider
  unable to register, and models ran on CPU. The guide now lists the CUDA 13
  libraries, recipes (including a pip snippet that works with the
  namespace-package wheels), the R580 driver minimum, and what a missing
  cuDNN or exhausted GPU memory looks like. Its account of
  `active_execution_providers()` now matches the fix below.

- **One BGE-M3 alias serves every head (#60).** The multi-vector guide now
  shows that `embedding`, `sparse_embedder` and `multi_vector_embedder` all
  accept an `embed_hybrid` alias and share its one loaded model, so a
  service needs one BGE-M3 load rather than one per task. It also warns
  against mixing vectors from the BAAI `BGEM3` export and the
  `aapot/bge-m3-onnx` hybrid in one index.

### Fixed

- **A rooted model path without a drive letter is read as local on
  Windows.** `local/onnx` treated `/models/x.onnx` as a Hugging Face repo id
  there, because Windows does not count a path without a drive as absolute.

- **`active_execution_providers()` reports the providers a session
  attached, not the ones requested.** A provider that was compiled in but
  failed to register (its library or driver missing) was still reported, so
  a `gpu-cuda` build on a host without a usable GPU said `["cuda", "cpu"]`
  while running on CPU. Sessions now register providers one at a time and
  report only those that registered, logging each one skipped. Nothing
  listed after `cpu` is reported either, since ORT's CPU provider claims every
  node before a provider listed after it: `["cpu", "coreml"]` reports
  `["cpu"]`. A session that registers an accelerator but then fails to build
  on it, with `cpu` in the list, is rebuilt on CPU and reports `["cpu"]`, with
  a warning; before, that was a load error. If the model fails on CPU too
  (a corrupt file, a missing sidecar), the load fails with the first
  attempt's error and no fallback is logged. A CPU-free list whose
  accelerator fails is still a load error. OCR with a detector and kniv v7's lazily built graphs report
  only the providers every session attached. (#64)

- **Loading two aliases of a repo with an external-data sidecar at once no
  longer fails with "External data path escapes model directory".** A cached
  download through `hf-hub` recreates the file's snapshot links, and ONNX
  Runtime resolving `model.onnx.data` through one of them at that moment saw
  a path outside the model's directory. BGE-M3's dense, sparse and hybrid
  aliases loading together hit it about one time in three. A file resolved
  once is now reused for the rest of the process without asking `hf-hub`
  again, so loads in one process no longer relink each other's files; and
  building a session holds a shared lock on the repository, which downloads
  take exclusively, so a download in another process waits for it. That wait
  is capped at 60 seconds, after which the session builds unlocked.
- **Every `local/onnx` model reports its execution providers.**
  `active_execution_providers()` returned an empty list for NLP (kniv v1 and
  v7), OCR, image embedding, and the sparse, multi-vector and hybrid
  embedders, so a caller who asked for CUDA could not see what those sessions
  were built with. All seven session builders are now one, which returns the
  list it built with, and every model reports it. A kniv v7 model now builds
  its `plain` graph at load, rather than on the first request, so a session
  that fails to build fails `nlp_model()` instead of the first `analyze`.
  `local/onnx` document extraction still reports none: it runs no session
  yet. (#65)
- **`graph_optimization_level`, `intra_op_num_threads` and
  `inter_op_num_threads` take effect for every `local/onnx` task.** They were
  accepted for all tasks but read only by `raw` and kniv v7: embedding,
  reranking, kniv v1, OCR, image embedding and the sparse, multi-vector and
  hybrid embedders ignored them. Unset, each task keeps the level it used
  before. kniv v7 also read `"all"` as ORT's layout level; it now means
  `All`, as it already did for `raw`.
- **The shipped JSON Schemas match runtime validation again (#62).** The
  catalog schema accepted only 4 of the 14 tasks, so any sparse, hybrid, NLP,
  OCR, transcription or document-extraction catalog failed it. The ONNX schema
  set `additionalProperties: false` while missing most of the keys the runtime
  accepts (every per-task key, `cache_dir`, all OCR keys), so it rejected valid
  configs; it also required a non-empty `execution_providers`, which the
  runtime does not. There was no `local/whisper-cpp` schema. Each provider file
  now has one schema per task under `$defs/<task>`, the catalog schema routes
  every `(provider_id, task)` pair to it and rejects unsupported tasks, every
  document has a `$id`, and URL keys check for an `http(s)://` prefix as the
  runtime does instead of using `format: uri`. A new test fails when a schema,
  the runtime's key table, or a provider's `capabilities()` disagree, and runs
  over 500 generated accept/reject cases through both the schema and the
  runtime validator.

- **Loading the same cached model from several processes no longer fails at
  random.** `hf-hub` 1.0 rewrites `refs/main` on every cached download with a
  truncate-then-write, so a process reading it at the wrong moment got an
  empty commit hash and a path such as `snapshots/tokenizer.json` that does
  not exist. That call also wrote the empty ref back, and later loads kept
  returning the bad path. It showed up when several processes share one cache,
  as `cargo nextest` runs do. Downloads now hold a per-repository lock file
  under `<cache>/.locks/`, a ref holding no commit hash is removed before
  downloading so the revision is resolved afresh, and a path outside
  `snapshots/<commit>/` is retried once and then reported as an error. A
  cache already left in that state recovers on its next load. The wait for
  another process's lock is capped at 60 seconds, after which the download
  goes ahead unlocked, and a cache where the lock cannot be taken (read-only,
  or a filesystem without file locks) is used unlocked with a warning; a
  pinned commit whose file is already cached is read without locking, so
  read-only caches baked into images keep working. A revision that is a path
  (`../x`, `/abs`) is rejected. (#67)

- **OCR keeps the spaces between words.** PaddleOCR recognizers trained with
  `use_space_char=True` output blank + dictionary + space classes, with the
  space past the end of the dictionary file. The decoder found no dictionary
  entry for that last class and dropped it, so `Pump Station Maintenance Log`
  came back as `PumpStationMaintenanceLog`. The space class is now detected
  from the model's class count, or set with the new `use_space_char` option.
  A class count that fits neither layout is now a configuration error naming
  both counts, instead of silently decoding the wrong characters. A
  `blank_class` other than 0 now maps the classes on either side of it
  correctly. (#68)
- **OCR reads long lines in full.** Every text line was stretched to a fixed
  `image_height` × `image_width` (48 × 320), so a long line had fewer CTC time
  steps than characters: `The north pump was replaced on March 12.` came back
  as `Thenoa.`. Lines now keep their aspect ratio and are right-padded, as
  PaddleOCR does, up to the new `max_image_width` option (default 3200);
  `image_width` becomes the narrowest a batch is. Lines are recognized six at
  a time, grouped by aspect ratio, instead of one session run per line. A
  recognizer whose graph fixes its batch (paddle2onnx's `[1, 3, 48, 320]` is
  common) gets exactly that many lines per run, one whose graph fixes its
  input width gets lines fitted to that width, and one whose fixed height
  differs from `image_height` fails at load. (#69)

## [0.19.2] - 2026-11-13

### Fixed

- **The kniv v7 sentence splitter no longer cuts names at titles and
  initials.** `split_sentences` ended a sentence at any `.` followed by
  whitespace and a capital, digit or quote, so `Sen. Robert F. Kennedy spoke
  today.` became three sentences and the entity step returned `Robert F .` and
  `Kennedy` as two entities. Porting kniv v7.1.2's guard, a break is now
  suppressed after a title or month (`Mr`, `Dr`, `Sen`, `Lt`, `St`, `Jan` …
  `Dec`, `No`, `vs`, …), after a single capital initial (`F.`), and after a
  dotted acronym (`U.S.`); the tokenizer keeps `U.S.`, `F.`, `Dec.` and `Inc.`
  whole with their period, as the Penn Treebank and CoNLL conventions do. On
  CoNLL04 from raw text the fix is worth 1.1 to 3.8 points of end-to-end
  relation F1 across the six v7 models. One trade-off comes with the guard: a
  sentence that really does end in a single capital (`I met Mr. T. He was
  tall.`) is not split, because `T.` reads as an initial.
- **kniv generation detection reads `onnx/onnx_meta.json`, not just its
  name.** The probe behind an `Nlp` alias with no explicit `generation` option
  treated any repo serving that path as v7. The v1 cascade release
  `dragonscale-ai/kniv-deberta-nlp-base-en-xsmall` ships a v1-shaped file of
  that name, so it was routed to the v7 loader, which rejected `onnx_path` and
  the other v1 option keys — a config error naming the caller's own option
  rather than a detection error. Detection now requires the file to carry a v7
  key (`graphs` or `word_pool`), which costs no extra request since the file is
  already fetched and cached, and the v1-only-option error points at
  `"generation": "v1"` for the case where detection is still wrong. Only a file
  that parses and carries neither key routes a repo to v1; one that cannot be
  read or parsed stays on the v7 path as before, so a broken v7 release still
  reports a metadata error naming the file.

## [0.19.1] - 2026-11-05

### Fixed

- **ONNX Runtime no longer picks execution providers on its own.** ort's
  `Session::builder` sets the auto-device policy to `MaxEfficiency`, which on
  macOS registers the CoreML EP whenever the linked ONNX Runtime carries it.
  From ort 2.0.0-rc.15 (ORT 1.31, adopted in 0.19.0) the prebuilt
  `aarch64-apple-darwin` binary always does, with or without `gpu-metal`, so
  CoreML took nodes on CPU-only builds that no alias had asked for — and an
  explicit `execution_providers: ["cpu"]` did not keep it out. Decoder exports
  fed a zero-length KV cache then failed on the first call, among them
  Qwen3-Reranker and Qwen3-Embedding: `Input (past_key_values.0.key) has a
  dynamic shape … but the runtime shape … has zero elements. This is not
  supported by the CoreML EP.` Every session is now built with
  `AutoDevicePolicy::PreferCPU`, so the per-alias list is again the only thing
  that decides placement; `gpu-cuda` and `gpu-metal` builds still put the GPU
  first.

### Changed

- **Accelerated ONNX models are probed at load and fall back to CPU.** ORT's
  own fallback happens once, at session creation: each node goes to the first
  EP that *claims* it, and an EP that accepts a node and then fails to execute
  it is never retried on CPU. So on a `gpu-metal` build, where CoreML heads the
  default list, the Qwen3 models above still failed on every query. Loaders now
  run one small real inference right after building the session:

  - a CPU-only list is not probed, so default builds pay nothing;
  - if the probe passes, the accelerator is kept;
  - if it fails and the list contains `cpu`, a CPU-only session replaces it, is
    probed again, and a `warn` names the EPs that failed and why;
  - if it fails and the list has **no** `cpu`, the load fails with that cause —
    the same strict contract `error_on_failure()` already gives a CPU-free list
    — rather than the first query.

  This covers the cross-encoder and generative (`style: "generative"`)
  rerankers, the dense embedder, and the sparse, multi-vector and hybrid
  embedders. `active_execution_providers()` reports the list the model runs on
  after any fallback, and the dense embedder now reports one at all. The raw
  tensor, image-embedding, OCR and NLP paths are unchanged, since a probe needs
  a model-specific input. A model that passes the probe can still fail on an
  input shape the probe did not cover. When a probe fails, ONNX Runtime logs
  its own error to stderr before the fallback takes over.

## [0.19.0] - 2026-11-02

### Added

- **`remote/llamacpp` now serves `generate`, `rerank` and `document_extract`
  as well as `embed`.** One `llama-server` process serves one model, so each
  task is an alias pointing at its own `base_url`.

  `generate` posts to `/v1/chat/completions` including the multimodal content
  parts array, so **the same alias does text and vision**. There is
  deliberately no option to switch between them: whether images are accepted
  depends on the server having been started with `--mmproj`, which is a
  property of the server process rather than something the catalog can know.
  `ImageInput::Bytes` becomes a `data:` URI and `ImageInput::Url` is passed
  through verbatim. On a reasoning model the chain of thought arrives in
  `reasoning_content` and only `content` becomes `GenerationResult.text`, so a
  `max_tokens` exhausted during thinking returns non-zero usage with empty
  text — raise the budget.

  `rerank` posts to the native `/v1/rerank` with the `documents` key. `top_n`
  is deliberately not sent, since `RerankerModel::rerank` contracts to score
  every input document; truncate the returned slice, which is already sorted
  descending. Indices are mapped back to the original positions and checked —
  an index past the end, a repeat, or a missing result is an error rather than
  a score silently attributed to the wrong document. Scores are a **sigmoid**
  of the cross-encoder logit, bounded to `[0, 1]`, where `local/onnx` returns
  the raw unbounded logit: rankings agree, absolute thresholds do not
  transfer, and neither is rescaled.

  `document_extract` runs a GGUF document VLM — olmOCR-2, MinerU 2.5 or
  Granite-Docling — over the same chat endpoint with olmOCR's reference prompt
  and sampling policy, and parses the output with the shared `doc_parse`
  module. Pages are sent one request each, in order, so a long document is not
  capped by one `--ctx-size`. The new `style` option names the model's output
  dialect and is value-checked at catalog registration, so a typo fails when
  the catalog is read rather than on the first extraction.

  Options are now task-keyed: `base_url` is required everywhere,
  `max_input_tokens` / `embedding_dimensions` / `tokenizer_base_url` are
  embed-only, `style` is document-extract-only, and a key used on the wrong
  task is **rejected** with a message naming the task it belongs to rather
  than silently ignored.

- **kniv v7 structured NLP on `local/onnx`.** The `nlp` task now serves
  `dragonscale-ai/kniv-v7-xlarge-u-en` (UltraBERT-380M) and
  `kniv-v7-xlarge-d-en` (DeBERTa-v3-large) alongside the v1 cascade. v7 is a
  different model rather than a bigger one: eight graphs instead of one,
  windows of up to 512 whole-sentence words instead of 128 subwords, and —
  beyond POS / NER / DEP / SRL / dialogue acts — morphology, lemmas,
  sentiment, coreference clusters, typed entities and entity-to-entity facts
  carrying polarity, modality, holder and time. Entity types and relations are
  supplied **per request** by name and description and scored across the
  window, so a schema the model has never seen needs no fine-tuning.

  The generation is inferred from the model repo (`onnx/onnx_meta.json` means
  v7) and can be pinned with `"generation"`. The v1 code path is untouched and
  still selected for v1 repos.

  Most of a v7 model's behaviour is host code, not graph weights: BIO Viterbi
  under proper transition constraints, one Chu-Liu-Edmonds tree per sentence
  with a forced single root, predicate-aware SRL that pins `V` to its
  predicate, greedy flat span decoding, union-find coreference clusters with
  learned boundaries, and calibrated per-relation margins. All of it is a port
  of the model's Python reference runtime, and
  `local_onnx_nlp_v7_golden_expensive_test` replays the reference's own output
  on committed fixtures for both encoders: every tag, head, span, entity, fact
  and attribute matches exactly, with margins inside 2e-3 (the reference
  rounds them to three decimals, and the INT8 graphs reduce in whatever order
  each runtime's thread partitioning picks).
  `scripts/gen-kniv-v7-goldens.py` regenerates those fixtures.

  New option keys: `variant` — a precision *fallback chain*, so `"int8,fp16"`
  resolves per graph to `plain-int8`, `marker-int8` and `label-fp16`, the label
  graph publishing no INT8 file because it runs once per schema and is cached
  — plus `calibration_path`, `label_bank_path` and `generation`. Only the files
  a variant needs are downloaded. The v1-only keys (`onnx_path`,
  `label_maps_path`, `max_seq_len`) are rejected for a v7 model at catalog
  registration, before a multi-gigabyte download rather than after; v7 reads
  its graph set and window size from `onnx_meta.json`.

  `NlpRequest` gains `turns` (a conversation, where each speaker becomes an
  entity in its own right, so a first-person statement can be stored about the
  speaker), `schema` and `calibration`. `NlpResult` gains `windows`, and the
  v1-shaped fields are filled as a flattened projection of them so existing
  callers keep working. `NlpTasks` gains `MORPH`, `LEMMA`, `SENTIMENT`,
  `COREF`, `ENTITIES` and `FACTS`, with `CASCADE` and `LINGUISTIC` as
  convenience sets; requesting a narrow set skips the graph calls behind the
  heads nothing asked for. `NlpModel::calibration()` exposes the release's
  dev-tuned decoding thresholds, which `NlpRequest::calibration` overrides per
  request.

  Unlike the v1 path, the v7 path honours the `graph_optimization_level`,
  `intra_op_num_threads` and `inter_op_num_threads` options it validates.

### Removed

- **`local/mistralrs` and the `provider-mistralrs` feature are gone.** The
  published `mistralrs` crate was frozen at 0.8.1 (2026-04-02) while upstream
  moved to 0.9.x, and that release could not run its own vision pipeline:
  SmolVLM/Idefics3 panicked in the forward pass and Qwen2-VL failed with an
  out-of-bounds index-select, so the `generate` (vision) and
  `document_extract` paths it nominally owned did not work. It also pulled 247
  of the 565 crates in the default dependency tree — an AV1 encoder, the
  `symphonia` audio family, `html5ever` — and made `tokenizers` compile three
  times over. The default tree is now 318 crates.

  **Replacements**: local text and vision `generate` and `document_extract`
  move to `remote/llamacpp` against a `llama-server` (see Added). Local
  `embed` is served by `local/candle` and `local/onnx`.

  **No replacement**: image generation (`pipeline: "diffusion"`) and speech
  synthesis (`pipeline: "speech"`) lose their only provider.
  `llama-server` has no image-generation endpoint, and its `POST /tts` is
  absent from current builds. `GenerationResult.images`, `.audio` and
  `GenerationOptions.width` / `height` remain public API but are now populated
  and read by no bundled provider, so a provider can be added later without an
  API break.

  This changes the behaviour of a default `cargo build`: generation and
  document extraction no longer work out of the box without a running
  `llama-server`. Hence the minor bump rather than a patch.

  Also removed with it: `schemas/provider-options/mistralrs.schema.json`, its
  `model-catalog.schema.json` branch, the `mistralrs?/cuda` and
  `mistralrs?/metal` forwards in `gpu-cuda` / `gpu-metal`, the provider's
  `prefetch` arm, and the `force_cpu` option — `execution_providers` on
  `local/onnx` is now the crate's only per-spec device control.

### Changed

- **`remote/openai` no longer discards image blocks.** Every message was built
  as `{"role": …, "content": msg.text()}`, and `Message::text()` keeps only
  `ContentBlock::Text`, so an image passed to an OpenAI-compatible endpoint
  vanished with no error. Messages are now built by a shared
  `build_openai_chat_messages` helper: all-text messages still emit a plain
  string `content`, and a message containing an image emits a content-parts
  array in block order. `remote/mistral` and `remote/cohere` have the same bug
  with different vendor part shapes, and are left for a change testable
  against their live APIs.

- **Dependencies refreshed to their latest compatible releases.** Every
  semver-compatible update was taken (`cargo update`: tokio 1.54.1, serde
  1.0.229, serde_json 1.0.154, thiserror 2.0.21, anyhow 1.0.104, async-trait
  0.1.92, tracing 0.1.44, bitflags 2.13.2, futures 0.3.34, indexmap 2.14.2,
  ndarray 0.17.2, dashmap 6.2.1, image 0.25.10, reqwest 0.13.5, mistralrs
  0.8.1, tokenizers 0.23.2, criterion 0.8.2, metrics 0.24.6, metrics-util
  0.20.4, tempfile 3.27.0 and their transitive closure), plus three manifest
  bumps past the declared range: `base64` 0.22 → 0.23, `lopdf` 0.36 → 0.46 and
  `hayro` 0.7 → 0.8.

  `hayro` 0.8 moved the output-buffer settings (scale, background colour) out
  of `RenderSettings` into a new `PixmapSettings`, and dropped the unused
  `width` / `height` overrides, so `uni-xervo-pdf`'s rasterizer was adapted
  and the settings hoisted out of the per-page loop. Nothing else needed a
  source change.

  Because `tokenizers` moved, the kniv v7 golden conformance suite was re-run
  against both released encoders: subword alignment, and every tag, head,
  span, entity and fact downstream of it, still match the reference.

  The four dependencies this entry originally held back have since moved too —
  see **Every dependency is now at its latest release** below.

- **Every dependency is now at its latest release.** The remaining
  semver-compatible moves were taken (`regex` 1.13.1 — the cap `mistralrs`
  imposed through `Inflector → variantly → serde-saphyr`, now lifted — plus
  `aes` 0.9.4, `cc` 1.11.0, `ureq` 3.5.1 and the `hayro` sub-crates), along
  with four manifest bumps that each needed source changes or a feature
  review.

  **`candle` 0.10 → 0.11.1.** No source change at all, and it collapses a
  duplicate: candle 0.10 pinned `tokenizers` 0.22 while this crate declares
  0.23, so the default tree compiled `tokenizers` twice. It now builds once.

  **`hayro` 0.8 → 0.9.0** in `uni-xervo-pdf`. No source change; the
  rasterizer's own tests render a generated PDF and still pass.

  **`ort` `=2.0.0-rc.12` → `=2.0.0-rc.15`.** `Session::builder` now takes an
  explicit `&Environment` instead of reaching for a hidden global, so there is
  a process-global `Environment` behind `onnx_ep::ort_environment()` that all
  seven session sites borrow. Execution providers deliberately stay on the
  session builder rather than moving to the environment, because EP selection
  is per alias here. `ort::execution_providers` moved to `ort::ep`, and the
  vendor EP types (`ROCm`, `DirectML`, `OpenVINO`, `QNN`, `TensorRT`,
  `WebGPU`) became feature-gated in `ort`, so `provider-onnx-dynamic` now
  forwards those six `ort` features — they only switch on the registration
  API, since the kernels come from the library supplied via `ORT_DYLIB_PATH`.

  rc.15 also fixes the re-entrant `OnceLock` deadlock
  ([pykeio/ort#560](https://github.com/pykeio/ort/issues/560)) that
  `preflight_ort_dylib` was written to work around: a missing dylib now
  panics instead of hanging. The preflight stays — a panic from inside a
  library is still worse than a `Config` error naming the alias and the path
  — but it is documented as a fast-fail rather than a workaround.

  **`hf-hub` 0.5 → 1.0.0.** A rewrite: `HFClient` / `HFClientBuilder` /
  `HFRepository` replace `Api` / `ApiBuilder` / `Repo`, repositories are named
  by separate owner and name rather than one `owner/name` string, the revision
  is passed per download call rather than baked into the repo handle, and the
  `tokio` feature is gone (async is the default; `blocking` is now the opt-in).
  The ten download sites across `local/candle`, `local/onnx` and
  `local/whisper-cpp` now share one `crate::hf::HfModelRepo` wrapper, which
  holds the alias's revision so a single repository cannot be read at two
  revisions by accident.

  `local/onnx`'s `raw` task changed shape rather than just its calls: it used
  to list a repo, download each file, then reconstruct the snapshot directory
  from `Cache::pointer_path`. 1.0's `snapshot_download` returns that directory
  itself, so the reconstruction is gone, and `select_onnx_artifact` now takes
  the file names instead of the hub's info type — which is what lets it be
  tested without building a full API response.

  **Existing caches are preserved.** Verified by populating a cache with 0.5,
  then reading it with 1.0: the blobs were reused byte-for-byte, same inodes,
  no re-download. Verified too against a cold cache, which re-downloads and
  rebuilds the same layout.

  hf-hub 1.0 is the one bump here that costs rather than saves: it depends on
  the Xet stack (`hf-xet`, `xet-client`, `xet-runtime`, `xet-data`,
  `xet-core-structures`, `reqwest-middleware`) unconditionally, with no feature
  to opt out, which takes the default tree from 318 crates to 397. Part of that
  is bought back by dropping `tokenizers`' `http` feature, which exists for
  `Tokenizer::from_pretrained` — a call this crate never makes, since tokenizers
  are always loaded from a path a provider downloaded itself — and was quietly
  pulling a second, older major of `hf-hub` into the graph beside the one in
  use.

- **The declared MSRV is now 1.95, up from 1.88.** The old figure was not a
  policy this release abandoned — it was already wrong. `hayro` has required
  1.92 since 0.7, which 0.18.1 shipped with, so the published `rust-version`
  has understated the real floor for a release already. CI builds on `stable`
  and so never noticed.

  1.95 is the true floor for the default feature set, set by `sysinfo` 0.39.6
  by way of `hf-hub` 1.0 → `hf-xet` → `xet-runtime`. `ort` and the `hayro`
  family account for the 1.92 step below it. The figure in `Cargo.toml`,
  `CONTRIBUTING.md`, `DEVELOPMENT.md` and the getting-started page now agree
  with what cargo will actually enforce.
- **Documentation version snippets and backend counts updated for 0.19.**
  `uni-xervo = "0.18"` would not resolve a 0.19 release, and the default build
  no longer has "three local backends" now that `local/mistralrs` is gone — it
  has two, plus nine remote providers. `docs/USER_GUIDE.md` was further behind
  than the rest: its install snippets still said `"0.9"`, unchanged since the
  0.9.0 feature-surface rework.

- **`NlpRequest` is now `#[non_exhaustive]`** and has three more fields, so
  struct literals no longer compile. Build one with `NlpRequest::new(text,
  tasks)` or `NlpRequest::from_turns(turns, tasks)` and chain `with_schema` /
  `with_turns` / `with_calibration`. This is the last change of its kind:
  further request inputs can now be added without breaking callers.
- **`NlpTasks::ALL` now includes the v7 heads.** Code that means exactly the
  five cascade heads should say `NlpTasks::CASCADE`, which is also what a v1
  model now reports from `supported_tasks()` instead of claiming `ALL`.

## [0.18.1] - 2026-09-20

### Fixed

- **An `embed_hybrid` alias can now serve the single-head accessors**
  ([#49](https://github.com/milliondreams/uni-xervo/issues/49)). A hybrid model
  exposes dense, sparse and multi-vector heads from one graph, but the runtime
  stores it as `Arc<dyn HybridEmbeddingModel>`, so `sparse_embedder(..)` and
  `multi_vector_embedder(..)` missed the downcast and returned
  `ProviderCapabilityMissing` — a query-time failure, while ingest wrote the
  columns normally via its own fallback. `embedding(..)` had the same gap for
  the dense head, which the report did not cover. Each accessor now falls back
  to a single-head view over the hybrid handle, requesting only its own head, so
  one alias serves all three channels instead of needing three aliases for the
  same weights. A hybrid model whose graph lacks the head, or which cannot
  report the head's width, still fails — but says which of the two applies
  instead of claiming the provider has no such capability.

  `HybridEmbeddingModel` gains `head_width(HeadSet) -> Option<u32>` (defaulted
  to `None`, so external implementations keep compiling) because the single-head
  traits must answer `vocab_size()` / `dimensions()`, which the hybrid trait
  previously had no way to express.

- **`local/mistralrs` rejected the `style` option it documents.** `MistralRsOptions`
  is `#[serde(deny_unknown_fields)]` but had no `style` field, while the catalog
  validator accepted the key and `load_document_extractor` read it. Because the
  options are deserialized once in `load()` before the task dispatch, *any* alias
  carrying `style` failed with `Invalid mistralrs options: unknown field \`style\``
  — for every task, not just `document_extract` — which made the documented
  `granite-docling` / `mineru` / `olmocr` parser selection unreachable. The field
  now exists and `load_document_extractor` reads it from the typed options rather
  than re-reading the raw JSON, so the struct and the accepted schema can no
  longer drift apart. Only the `EXPENSIVE_TESTS` suite exercised this path; a
  unit test now covers it in ordinary CI.
- **ONNX execution-provider lists now degrade instead of failing.** A list with an
  explicit fallback — `{"execution_providers": ["cuda", "cpu"]}` — aborted the
  whole load on a build without `gpu-cuda`, because the per-EP feature error
  short-circuited before the viable `cpu` entry was reached. Unavailable entries
  are now dropped with a `WARN` naming them, and the session is built from what
  remains. The same applies to `coreml` without `gpu-metal` and to the vendor EPs
  without `provider-onnx-dynamic`.

  **Behaviour change.** A CPU-free list whose accelerators are all unavailable
  (`["cuda"]`, `["rocm"]`) still fails with the same `RuntimeError::Config` as
  before — requesting one specific accelerator and silently getting CPU would
  defeat the point. If you relied on the old hard error as a build-misconfiguration
  canary for a *mixed* list, request the accelerator on its own instead.

  `active_execution_providers()` now reports the surviving list rather than the
  raw request, so `["cuda", "cpu"]` reads back as `["cpu"]` on a build without
  `gpu-cuda` — which is what the GPU setup guide already described it as being
  good for. It remains a report of what the session was *built* with, not what
  ORT finally attached at runtime.

### Added

- `tests/gpu_metal_inference_test.rs` — the Apple counterpart to
  `gpu_cuda_inference_test.rs`, covering the CoreML execution path for the
  `local/onnx` embed and rerank tasks. Gated on `gpu-metal` + `EXPENSIVE_TESTS`,
  so it compiles out of a default build.

## [0.18.0] - 2026-09-05

### Added

- **`remote/llamacpp` embedding provider** (`provider-llamacpp`, default-on) —
  targets a llama.cpp `llama-server`. `llama-server` never truncates embedding
  input and rejects prompts longer than its physical batch / context, so the
  provider bounds every input deterministically before calling
  `/v1/embeddings`: texts that provably fit (≤ `max_input_tokens - 2` chars)
  go straight through as strings; longer texts are tokenized via the server's
  native `/tokenize` (`add_special: true`) and, when over budget, truncated to
  the first `max_input_tokens - 1` ids plus the trailing special token and sent
  as a token array (no lossy detokenize round trip). Batches keep input order;
  responses are strictly decoded (count, `index`, width). Required options:
  `base_url`, `max_input_tokens`, `embedding_dimensions`; optional
  `tokenizer_base_url`, `api_key_env` (no key by default), and
  `request_timeout_secs`. Server input-size rejections map to a non-retryable
  `InferenceError` that does not trip the circuit breaker. Ships with an
  in-process mock `llama-server` test harness (`tests/common/mock_http.rs`) and
  an `EXPENSIVE_TESTS` smoke test against a real server.

### Changed

- **Internal:** the OpenAI-format embeddings response decoder is shared via
  `remote_common::parse_openai_embeddings_response`; `remote/openai` behaviour
  is unchanged (lenient mode), `remote/llamacpp` uses strict mode.

## [0.17.0] - 2026-06-23

### Added

- **Single-pass hybrid embeddings** — `HybridEmbeddingModel` /
  `ModelTask::EmbedHybrid`, resolved via `runtime.hybrid_embedder(..)`. One ONNX
  forward pass on a multi-output graph yields the dense, learned-sparse, and
  multi-vector (ColBERT) heads together; a `HeadSet` bitflag selects which to
  materialize and `HybridEmbedResult` carries each as an `Option`. The
  `BGEM3Hybrid` preset wires all three BGE-M3 heads of `aapot/bge-m3-onnx`, so a
  hybrid retrieval pipeline pays one weight load and one pass instead of three.
  Validated end-to-end against the live repo for parity with the per-task
  `embed` / `embed_sparse` / `embed_multi_vector` paths. See
  `examples/embed_hybrid.rs`.
- **`BGEM3Dense` dense embedding preset** — BGE-M3 dense vectors from the
  multilingual community multi-output export `aapot/bge-m3-onnx` (the same graph
  that already serves the sparse and ColBERT tasks), as an alternative to the
  official `BAAI/bge-m3` dense preset. The bare `aapot/bge-m3-onnx` id now
  resolves to the dense head for the `embed` task (the task disambiguates one
  repo serving all three heads). `EmbeddingPreset` gains an `output_name` field
  so a dense preset can pin a specific head on a multi-output graph.

## [0.16.0] - 2026-06-23

### Added

- **Learned-sparse text embeddings** — `SparseEmbeddingModel` / `ModelTask::EmbedSparse`,
  resolved via `runtime.sparse_embedder(..)`. Two recipes (`sparse_method`):
  SPLADE-style MLM logits (`mlm`, term expansion) and the BGE-M3 lexical head
  (`lexical`). Output is a `Vec<(term_id, weight)>` per input.
- **Multi-vector / ColBERT late-interaction embeddings** — `MultiVectorEmbeddingModel`
  / `ModelTask::EmbedMultiVector`, via `runtime.multi_vector_embedder(..)`. Emits
  per-token vectors (ragged, padding stripped, optionally L2-normalized) for MaxSim.
- **Host-side scoring helpers** — `score::{max_sim, colbert_rerank, sparse_dot}` so
  the sparse/multi-vector outputs are usable for in-process reranking without an index.
- **`local/onnx` presets** (all validated end-to-end against their live HF repos):
  SPLADE++ v1/v2 and the BGE-M3 sparse head; `answerai-colbert-small-v1`,
  `GTE-ModernColBERT-v1`, `mxbai-edge-colbert-v0` (17M/32M), and the BGE-M3 ColBERT head.
- **`ModelInfo` base trait** — `model_id()` + `active_execution_providers()`, the
  supertrait of every task trait. `RerankerModel`, `GeneratorModel`, and
  `RawTensorModel` gain `model_id()`.
- **`uni_xervo::prelude`** — `use uni_xervo::prelude::*` re-exports the runtime,
  catalog/config types, every task trait, the common I/O & result types, and the
  scoring helpers.
- **`ModelRuntime::embedder(..)`** — agent-noun alias for `embedding(..)`.
- **`examples/encode_corpus_multivec.rs`** — a ColBERT multi-vector producer that
  encodes a JSONL corpus into an `MVEC` binary for a downstream recall benchmark.

### Changed

- **BREAKING — `EmbeddingModel::embed` now returns `EmbedResult { vectors, usage }`**
  (was `Vec<Vec<f32>>`), matching the other embedders. The seven remote embedders
  (OpenAI / Cohere / Gemini / Mistral / Voyage / Azure / Vertex) now report the
  per-call token usage they previously discarded.
- **BREAKING — text embedders take `&[&str]`** (was `Vec<&str>`) on
  `EmbeddingModel`, `SparseEmbeddingModel`, and `MultiVectorEmbeddingModel`,
  matching `RerankerModel::rerank`.
- **BREAKING — `model_id()` moved to the `ModelInfo` supertrait** (no longer
  declared per task trait); `active_execution_providers()` likewise unified onto
  `ModelInfo`.
- **BREAKING — `TranscriptionModel` is now batch-primary**: `transcribe(Vec<AudioInput>)
  -> Vec<TranscribeResult>` with a defaulted `transcribe_one` convenience (the old
  single-`transcribe` / `transcribe_many` pair is gone).
- **BREAKING — dropped the unused `: Any` supertrait** from the embedding / NLP /
  document / OCR / ASR traits (downcasting was always on the outer `Arc<dyn Any>`
  handle, never the trait object).

## [0.15.0] - 2026-06-16

### Added

- **`local/onnx` × `OcrModel` — optional DBNet detection stage.** OCR can now
  run full-page detect → crop → recognize → reading-order when `det_onnx_path`
  is set; without it, behavior is unchanged (single-stage recognition). New
  `det_*` options (`det_onnx_path`, `det_model_id`, `det_limit_side`,
  `det_bin_threshold`, `det_box_score_threshold`, `det_unclip_ratio`,
  `det_min_box_size`, `det_input_name`, `det_output_name`). The accuracy-
  sensitive postprocessing (binarize → iterative 4-connectivity flood fill →
  mean-prob score → axis-aligned unclip → TB-YX reading order) is pure-Rust
  with no new dependency, unit-tested on synthetic probability maps, and
  verified end-to-end against PP-OCRv5 (`monkt/paddleocr-onnx`).
- **`local/mistralrs` × `document_extract` — olmOCR-2.** Revived
  `DocumentExtractionModel` on the mistral.rs vision pipeline: olmOCR-2
  (`allenai/olmOCR-2-7B-1025`, a Qwen2.5-VL fine-tune), one page per request,
  the image-only no-anchor prompt, low-temperature first pass, parsed via the
  shared `doc_parse` module. New `style` option.
- **Shared `doc_parse` module** — the DocTags / MinerU / olmOCR output parsers
  were hoisted out of `local_onnx` so both `local/onnx` and `local/mistralrs`
  reuse them.
- **`image::preprocess_batch_hw`** (non-square `(h, w)` preprocessing) and
  `preprocess_det` (resize to a multiple of 32 + scale factors).
- **New companion crate `uni-xervo-pdf`** (optional workspace member) — tiered
  PDF document extraction that escalates per page across `Native` → `Ocr` →
  `Vlm`, composing the core OCR/VLM models by alias. Family-aligned via the
  `PdfExt` extension trait (`runtime.pdf_extractor(..)`), pure-Rust `hayro`
  rasterization (no FFI) and `lopdf` native text behind features, with
  provenance-bearing results and cross-tier numeric verification.

### Fixed

- **OCR recognition confidence** — recognizers whose ONNX output is an
  already-softmaxed distribution (e.g. PP-OCR) were double-softmaxed, collapsing
  confidence toward `1/n_classes`. `class_confidence` now detects a normalized
  row and reads the probability directly; logit outputs still get a softmax.
  (Text/argmax was always correct; this fixes the trust signal.)

### Documentation

- New `guides/pdf-extraction.md` for the `uni-xervo-pdf` companion; the
  `local/onnx` and `local/mistralrs` provider references, the multimodal
  trait-surface capability matrix, and the feature-flags table were updated for
  the OCR detection stage and the olmOCR-2 document-extraction path.

## [0.14.0] - 2026-06-14

### Changed (breaking)

- **`local/onnx` × `NlpModel`** — all structured-NLP result structs
  (`NlpResult`, `NlpToken`, `NlpSentence`, `DepLink`, `SrlFrame`, `SrlRole`,
  `SpeechAct`) are now `#[non_exhaustive]` and derive `Default`. Construct them
  via `Default` (e.g. `NlpResult::default()` plus field assignment) rather than
  struct literals; future heads can then be added without breaking callers.
- **`DepLink::head`** is now `Option<usize>` (was `usize`). `Some(i)` is a
  0-based **global** index into `NlpResult::tokens`; `None` marks the sentence
  root. This also fixes a latent correctness bug: the old `usize` head was a
  chunk-local index into the model's tokenized sequence (special tokens
  included), which did not align with the special-token-free `tokens` array,
  and roots — encoded by the cascade as a self-loop — were not represented at
  all.

### Added

- **`SpeechAct::scores`** — the full per-class dialog-act softmax, parallel to
  `NlpLabelMaps::cls`; `confidence` equals `scores[argmax]`. Lets consumers do
  thresholded multi-label gating instead of relying only on the top-1 label.
- **`NlpResult::entities`** (`Vec<NerEntity>`) — merged, BIO-collapsed
  named-entity spans (inclusive token span + half-open byte char span),
  alongside the retained per-token `NlpToken::ner` BIO tags.
- **`NlpToken::word_index`** — dense, monotonic subword→word grouping sourced
  from the tokenizer's word ids (with a byte-gap fallback), so consumers
  regroup subwords into words without parsing metaspace markers.
- **`NlpModel::label_maps()`** → `Option<&NlpLabelMaps>` (default `None`) —
  exposes the model's per-head label vocabularies (`pos` / `ner` / `deprel` /
  `srl` / `cls`). The ONNX cascade returns them; remote/mock models return
  `None`. The instrumentation wrapper forwards the method.
- SRL span/label contract is now documented on `SrlFrame` / `SrlRole`
  (inclusive `[first, last]` global token spans; predicate excluded from roles).
- Decode-path unit tests for the new helpers (`softmax_full`, `remap_dep_head`
  including self-loop / special-token roots and cross-chunk globality,
  `merge_ner_spans`, `is_word_boundary`, `label_maps_from_value` failure paths)
  and wrapper-forwarding tests; the end-to-end cascade test gained subset-task
  and richer-output assertions.

### Documentation

- New `guides/nlp.md` consolidating the `NlpModel` surface with a worked
  `analyze()` example and a 0.14.0 migration section; the provider reference
  and multimodal trait-surface pages cross-link it, and doc dependency pins
  were bumped to 0.14.0.

## [0.13.1] - 2026-06-08

### Fixed

- **`local/onnx` × `NlpModel`** — `OnnxNlpModel::analyze` failed
  unconditionally with `argmax_axis only supports axis=1, got 2`. The
  dependency-parse head decode called `argmax_axis(&arc_scores, 2)` on a
  2-D `[seq, seq]` score matrix, where the correct per-token decode is a
  per-row argmax (`axis=1`). Because the heads were decoded eagerly,
  upstream of the per-task `NlpTasks::DEP` gate, every `analyze()` call
  errored regardless of which tasks were requested. The head decode now
  calls `argmax_last_axis` directly, and the dead-`axis` `argmax_axis`
  wrapper (only `axis=1` was ever valid) is removed.

### Added

- No-model decode-path unit tests for the `OnnxNlpModel` tensor-shape
  helpers (per-row head argmax, `[token, head, class]` relation indexing,
  the seq-mismatch guard, 1-D CLS argmax, softmax confidence, SRL BIO span
  collapsing). These run on every `provider-onnx` build, unlike the
  existing `#[ignore]`d, model-gated end-to-end cascade test.

## [0.13.0] - 2026-05-26

### Added (deferred follow-ups)

- **`local/whisper-cpp` × `TranscriptionModel`** — promoted from scaffold
  to real `whisper-rs` integration. `transcribe()` now downloads the
  ggml `.bin` weights from HuggingFace, decodes the input audio to
  16 kHz mono f32 PCM, and runs `whisper_rs::WhisperContext::full(...)`
  on a blocking thread via `tokio::task::spawn_blocking`. Word
  timestamps populate `TranscribeSegment::words` when
  `TranscribeOptions::word_timestamps = true`. Sampling is greedy
  (`SamplingStrategy::Greedy { best_of: 1 }`); beam search is a
  follow-up.
- Audio decode (v1): `AudioInput::Pcm` at 16 kHz, mono or stereo
  (stereo collapsed to mono). `AudioInput::Bytes` decoded only when
  `media_type == "audio/wav"` (16-bit PCM mono/stereo, in-tree decoder,
  no `symphonia` dep). Other formats / sample rates rejected with a
  clear error pointing at the supported shape.
- `provider-whisper-cpp` feature now activates `whisper-rs` 0.13. Builds
  whisper.cpp's C/C++ source via CMake; toolchain requirement (cmake +
  cc) documented in the Cargo.toml feature comment. Still opt-in, NOT
  in default features.
- Whisper diarization is not surfaced (whisper.cpp doesn't natively
  diarize); `TranscribeSegment::speaker` is always `None`. A
  pyannote-style segmenter would land as a separate concern.
- **Reusable greedy autoregressive decoder helper**
  (`src/provider/local_onnx/autoreg.rs`) — `greedy_decode(&AutoregConfig, |running_tokens| logits)`.
  The callback owns all model state (ONNX session, KV cache, image
  embeddings, attention masks, …); the helper only handles the
  decoder-loop logic (argmax → append → stop on EOS / max-new-tokens).
  9 unit tests cover the loop semantics with scripted-logits callbacks.
  Reserved for downstream VLM / decoder-LM provider impls; not wired
  into any task yet.
- **`local/onnx` × `DocumentExtractionModel`** — `extract()` still
  returns `Unavailable` (no canonical ONNX export of Granite-Docling /
  MinerU / olmOCR-2 exists yet — see the function's doc comment for the
  expected schema). The error message and tracing event are improved to
  point at the autoregressive decoder helper, the shipping output
  parsers, and the precise blockers per model family.

### Added

- **`local/onnx` × `NlpModel`** (PR-3) — first concrete provider implementation
  on top of the PR-1 trait surface. Targets the kniv-deberta cascade family
  (canonical default `dragonscale-ai/kniv-deberta-nlp-base-en-xsmall`),
  producing POS / NER / DEP / SRL / dialog-act CLS from one DeBERTa-v3
  encoder pass. SRL multi-pass orchestration (one forward per detected verb
  via `predicate_idx`), chunking for inputs longer than `max_seq_len`, and
  label decoding from the repo's `label_maps.json` are all handled
  provider-side; callers just see populated `NlpResult` heads. New option
  keys on `local/onnx` when `task = nlp`: `onnx_path` (default
  `onnx/cascade.onnx`), `tokenizer_path` (default `tokenizer.json`),
  `label_maps_path` (default `label_maps.json`), `max_seq_len` (default
  128).
- `LocalOnnxProvider::capabilities` now advertises `ModelTask::Nlp`.
- `validate_provider_options` accepts `(local/onnx, nlp)`; the multimodal-
  task-rejection gate now carries a small allow-list of pairs that have
  shipped impls.
- Expensive integration test `kniv_deberta_nlp_cascade_end_to_end` in
  `tests/onnx_models_expensive_test.rs`, gated on `EXPENSIVE_TESTS=1`.
- **`remote/cohere` × `MultimodalEmbeddingModel`** (PR-6) — wires Cohere
  Embed v4 via the existing `v2/embed` endpoint with multimodal `inputs`
  (text + image; audio rejected with a clear error per Cohere v4's spec).
  Images can be supplied as URL or raw bytes — the latter are base64-encoded
  into a data URL.
- **`remote/gemini` × `MultimodalEmbeddingModel`** (PR-6) — wires Gemini
  Embedding 2 via `batchEmbedContents` with multimodal `parts` (text +
  image + audio + video). PCM audio is encoded to 16-bit mono WAV inline
  before upload; container-form `AudioInput::Bytes` is forwarded as-is.
- Both `remote/cohere` and `remote/gemini` add `base64` as a feature dep.
- **`local/onnx` × `ImageEmbeddingModel`** (PR-2a) — wires ViT-style image
  embedders (SigLIP / SigLIP-2 / CLIP / OpenCLIP) on the `local/onnx`
  provider. New option keys when `task = embed_image`: `onnx_path`,
  `image_size`, `dimensions`, `normalization` (`siglip` or `imagenet`),
  `pool` (`none` for pre-pooled `[batch, dim]` outputs, `mean` for
  `[batch, tokens, dim]` patch sequences), `normalize` (L2-norm),
  `output_name`.
- New shared image-preprocessing helper at
  `src/provider/local_onnx/image.rs` (decode → resize-square → normalize →
  NCHW float tensor). Will be reused by PR-2b (OCR) and PR-5 (document
  extraction).
- `image` crate is now a feature dep of `provider-onnx` and
  `provider-onnx-dynamic` (previously only pulled in by `provider-mistralrs`).
- **`local/onnx` × `OcrModel`** (PR-2b) — CRNN + CTC-style recognition
  targeting the PaddleOCR-rec / EasyOCR family of ONNX-exported OCR
  models. The impl:
  - Loads a `[batch, time, n_classes]` model output.
  - Greedy-decodes via CTC: per-step argmax → collapse consecutive
    duplicates → drop the blank class.
  - Maps remaining indices through a character dictionary file
    (one entry per line).
  - Returns one `OcrBlock` per image with normalized full-image bbox and
    average softmax confidence over emitted characters.
  - New option keys when `task = ocr`: `onnx_path` (required),
    `char_dict_path` (required), `image_height` (default 48),
    `image_width` (default 320), `normalization` (`siglip` | `imagenet`,
    default `imagenet`), `blank_class` (default 0), `output_name`.
  - Two-stage detection + recognition is deferred; callers pre-crop their
    regions and pass one image per region.
- **`local/whisper-cpp` × `TranscriptionModel`** (PR-4) — new provider
  driver scaffold for speech-to-text. v1 ships the catalog wiring,
  capability advertising, options validation, and the registered
  resolver. The actual ggml-model load + `whisper-rs` inference path
  lands in a follow-up to keep the default `cargo build` toolchain
  requirement at "just Rust" (whisper.cpp compiles C/C++ source).
  Until then `transcribe()` returns `RuntimeError::Unavailable` with a
  clear message. New `provider-whisper-cpp` feature flag (opt-in, not
  default). Options: `model_path` (default `ggml-base.bin`),
  `default_language`, `cache_dir`.
- **`local/onnx` × `DocumentExtractionModel`** (PR-5) — provider scaffold
  for VLM-based document parsing. Three output styles selected via the
  `style` option:
  - `style: "granite-docling"` (default, reference) — Granite-Docling's
    DocTags output. Typed tags (`<heading>`, `<table>`, `<formula>`, …)
    with optional `loc="x0,y0,x1,y1"` bboxes.
  - `style: "mineru"` — MinerU 2.5's structured Markdown with
    `$$..$$`-delimited LaTeX. Heuristic block detection (heading / list /
    table / figure / formula / text).
  - `style: "olmocr"` — olmOCR-2's Markdown with `$..$` inline LaTeX
    (reuses the MinerU block-level heuristics; inline math stays in text
    blocks verbatim).
  - The three style-specific output parsers (`parse_doctags`,
    `parse_mineru_markdown`, `parse_olmocr_markdown`) are
    production-ready and fully unit-tested. The VLM inference loop
    (vision encoder + LLM decoder generation) is deferred to a follow-up
    that picks concrete ONNX-exported variants; until then `extract()`
    returns `RuntimeError::Unavailable`. Options: `style`, `onnx_path`,
    `tokenizer_path`, `max_seq_len`.

### Added

- **Multimodal trait surface.** Seven new model traits for image / audio /
  mixed-modality embedding, structured NLP, document extraction, speech
  transcription, and OCR. Each sits alongside the existing
  `EmbeddingModel` / `RerankerModel` / `GeneratorModel` traits and follows
  the same one-business-method-per-trait, `Send + Sync`, `async_trait`
  shape:
  - `ImageEmbeddingModel::embed(Vec<ImageInput>) -> EmbedResult`
  - `AudioEmbeddingModel::embed(Vec<AudioInput>) -> EmbedResult`
  - `MultimodalEmbeddingModel::embed(Vec<MultimodalInput>) -> EmbedResult`
  - `NlpModel::analyze(Vec<NlpRequest>) -> Vec<NlpResult>`
  - `DocumentExtractionModel::extract(Vec<ImageInput>, DocExtractOptions) -> Vec<DocExtractResult>`
  - `TranscriptionModel::transcribe(AudioInput, TranscribeOptions) -> TranscribeResult`
    plus a default-fan-out `transcribe_many` for ingest batching that
    providers can override for genuine internal batching.
  - `OcrModel::recognize(Vec<ImageInput>) -> Vec<OcrResult>`
- **`ModelTask` extension.** Seven new variants on `ModelTask`:
  `EmbedImage`, `EmbedAudio`, `EmbedMultimodal`, `Nlp`, `DocumentExtract`,
  `Transcribe`, `Ocr`. The enum is now `#[non_exhaustive]` to make future
  variants non-breaking. Downstream pattern matches without a wildcard
  arm will not compile against 0.13.0 — add `_ => { ... }` to fix.
- **`ModelRuntime` resolvers.** Seven new methods returning instrumented
  trait handles: `image_embedder`, `audio_embedder`, `multimodal_embedder`,
  `nlp_model`, `document_extractor`, `transcriber`, `ocr_model`. Each
  cache-hits per alias, downcast-checks the underlying provider handle, and
  returns `RuntimeError::ProviderCapabilityMissing` on mismatch.
- **`EmbedResult { vectors, usage }`.** The new embed traits return a
  wrapped result that can carry per-call `TokenUsage`. The existing
  `EmbeddingModel::embed` signature is unchanged.
- **Shared types.** `AudioInput` (Bytes / Pcm), `MultimodalBlock`,
  `MultimodalInput`, `Modality`, `NlpTasks` (bitflag — POS/NER/DEP/SRL/CLS),
  `NlpRequest<'a>`, `NlpResult`, `NlpToken`, `NlpSentence`, `DepLink`,
  `SrlFrame`, `SrlRole`, `SpeechAct`, `DocExtractOptions`, `DocOutputFormat`,
  `DocExtractResult`, `DocBlock`, `DocBlockKind`, `OcrResult`, `OcrBlock`,
  `TranscribeOptions`, `TranscribeResult`, `TranscribeSegment`,
  `TranscribeWord`. All re-exported from `uni_xervo::traits::*`.
- **Instrumentation.** Each new trait gains an `Instrumented*Model`
  wrapper applying timeout (`spec.timeout`) + retry-with-backoff
  (`spec.retry`) + metrics (`model_inference.duration_seconds` and
  `model_inference.total` keyed on `alias` / `task` / `provider`). The
  `transcribe_many` batched method shares the same timeout envelope —
  operators tuning `timeout` for batched ingest should budget for the
  full batch, not a per-item slice.

### Changed

- **`ModelTask` is now `#[non_exhaustive]`** (see Added). Downstream
  match sites without a wildcard arm must add one.
- **`validate_provider_options`** rejects every (bundled-provider × new-task)
  pair with a clear `Config` error. No bundled provider implements any of
  the new traits in this release; impls land in follow-up PRs and will
  flip their entries to the "supported" branch as they ship.

### Preserved

- **`RawTensorModel` and `ModelTask::Raw` are unchanged.** They remain
  first-class public API for customers running custom ONNX graphs through
  the escape hatch. The new managed traits are siblings, not replacements.
  Existing `runtime.raw_tensor_model(alias)` call sites require no code
  changes.

### Reference models

The canonical default for `NlpModel` is
[`dragonscale-ai/kniv-deberta-nlp-base-en-xsmall`](https://huggingface.co/dragonscale-ai/kniv-deberta-nlp-base-en-xsmall),
a DeBERTa-v3-xsmall multi-head cascade producing POS / NER / DEP / SRL / CLS
in a single forward pass. It will be wired up as the `nlp/default` catalog
alias once the `local/onnx` provider gains an `NlpModel` implementation
in a follow-up release. No catalog entry ships in this release.

### Dependencies

- New direct dependencies: `bitflags = "2"` (for `NlpTasks`), `futures = "0.3"`
  (for `TranscriptionModel::transcribe_many`'s default fan-out via
  `try_join_all`).

## [0.12.0] - 2026-05-15

### Added

- `remote/vertexai`: `location: "global"` now routes through Vertex AI's [global endpoint](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/locations#global-endpoint) (`aiplatform.googleapis.com`) instead of the regional `{location}-aiplatform.googleapis.com` host. The URL path keeps `locations/global/...` as Vertex AI expects. Any other `location` value continues to use the regional host (unchanged default: `us-central1`).

### Docs

- `reference/providers/vertexai.md` and `reference/configuration.md`: document the new `location: "global"` value and link to Google's global-endpoint docs.

## [0.11.0] - 2026-05-01

### Added

- `local/onnx`: `pooling: "last-token"` for decoder-style LLM embedders (Qwen3-Embedding, NV-Embed) — takes the rightmost non-pad hidden state as the sentence representation. The existing `cls`, `mean`, and `max` modes remain available.
- `local/onnx`: built-in preset `Qwen3Embedding06B` → `onnx-community/Qwen3-Embedding-0.6B-ONNX` (1024-dim, last-token pool, external-data sidecar handled by the existing `additional_files` download path).
- `local/onnx`: generative-style reranker behind `style: "generative"` for Qwen3-Reranker-style decoder-LM rerankers that score by emitting `yes`/`no` token logits rather than a single relevance logit. Default artifact `onnx/model_q4.onnx` (Qwen3-Reranker-0.6B-ONNX publishes only quantized variants); customize the prompt's task description via the new `instruction` option. Score is `softmax([yes, no])[0]` — a probability in `[0, 1]`. The existing `style: "cross-encoder"` (default) path is unchanged.
- `local/onnx`: decoder-LM session inputs (`position_ids`, `past_key_values.*`) are now auto-detected from `session.inputs()` and fed transparently for both embedders and the generative reranker. Encoder-style models (BGE, MiniLM, MPNet, ModernBERT) are unaffected. The new internal `decoder_inputs` module centralises input classification, dim resolution via dim symbols + positional fallback, and zero-tensor KV allocation.
- `tests/onnx_models_expensive_test.rs`: `EXPENSIVE_TESTS=1`-gated end-to-end suite covering BGE-small-en-v1.5, BGE-large-en-v1.5, BGE-reranker-base, Qwen3-Embedding-0.6B, and Qwen3-Reranker-0.6B against real HuggingFace weights through the public `EmbeddingModel` and `RerankerModel` APIs. Run with `EXPENSIVE_TESTS=1 cargo nextest run --features provider-onnx --test onnx_models_expensive_test --run-ignored all`.
- `scripts/test-integration.sh`: now also runs `onnx_models_expensive_test` alongside `real_providers_test`, so a single integration run exercises both remote APIs and local ONNX models.

### Fixed

- `local/onnx` cross-encoder reranker: `token_type_ids` is now auto-detected from `session.inputs()` instead of hardcoded. Models that don't declare it (e.g. `BAAI/bge-reranker-base`, XLM-R-based cross-encoders) no longer fail with `"Invalid input name: token_type_ids"` at the first rerank call. Models that do declare it (e.g. `cross-encoder/ms-marco-MiniLM-L6-v2`) continue to receive it.
- `remote/openai`: `base_url` validation now rejects empty, whitespace-only, and relative URLs at `ModelRuntimeBuilder::build` time instead of failing later inside `reqwest` with a less actionable error. Requires the value to start with `http://` or `https://`.
- `require_positive_u64` validator: also rejects values exceeding `usize::MAX`. Options that downcast into `usize` fields (`max_seq_len`, `max_batch_size`, `max_num_images`, `embedding_dimensions`, `max_num_seqs`, ONNX thread/batch knobs, etc.) now fail validation with a clear message on 32-bit targets rather than panicking later in `serde_json::from_value`. No-op on 64-bit (`usize::MAX as u64 == u64::MAX`).

### Docs

- New "Mixing GPU and CPU placement in one catalog" section in `guides/onnx.md` with a Rust catalog example showing one ONNX embedder pinned to CPU and one reranker on `["cuda", "cpu"]` in the same `ModelRuntime`.
- New "Device placement" section in `reference/providers/mistralrs.md` covering `force_cpu` defaults and the (build feature × `force_cpu`) result matrix. Includes a per-spec mixing example and a cross-provider note that `local/mistralrs` does not accept `execution_providers` (it's candle-backed, not ORT-backed).
- `reference/providers/onnx.md` option lists updated for the new `pooling: "last-token"`, rerank `style`, and rerank `instruction` keys, plus a cross-reference to the new mixing-placement guide.

## [0.10.0] - 2026-05-01

### Added

- `remote/openai` now accepts a `base_url` option to target OpenAI-compatible servers (OpenRouter, vLLM, LM Studio, Ollama, internal proxies). Default remains `https://api.openai.com/v1`.
- `local/mistralrs` exposes `max_seq_len`, `max_batch_size`, `max_image_shape`, and `max_num_images` to override the auto-device-mapper's planning reservation. Lowering these lets layers fit on small GPUs where the bf16-sized default reservation otherwise places zero layers on-device.
- `local/mistralrs` accepts a `uqff_files` option for loading pre-quantized UQFF models (mistralrs's native format). Loads quantized weights directly, bypassing the bf16-then-quantize flow that forces the full unquantized footprint into VRAM at load time. Required for fitting larger multimodal models (e.g. Gemma 4 E2B) on small (8 GB) GPUs. Mutually exclusive with `gguf_files` and `isq`.

## [0.9.0] - 2026-04-27

Feature-flag surface collapsed from a per-EP matrix to a small capability surface: CPU is always on, `gpu-cuda` and `gpu-metal` are the two opt-in GPU knobs, and ROCm / DirectML / OpenVINO / QNN / TensorRT / WebGPU support is reachable via `provider-onnx-dynamic` + a vendor-supplied ORT build. The Microsoft tarball-fetcher pipeline is gone, build.rs is now a ~30-line validator, and `gpu-metal` finally activates the CoreML execution provider so ORT actually reaches Apple GPU/ANE.

### Breaking

- **Default features expanded** to include all local backends *and* all remote providers: `provider-candle`, `provider-mistralrs`, `provider-onnx`, `provider-openai`, `provider-gemini`, `provider-vertexai`, `provider-mistral`, `provider-anthropic`, `provider-voyageai`, `provider-cohere`, `provider-azure-openai`. Build time and binary size grow accordingly; users who want a leaner build should use `default-features = false` and select explicitly.
- **Removed Cargo features**: `gpu-tensorrt`, `gpu-coreml`, `gpu-wgpu`, `gpu-directml`, `gpu-qnn`, `gpu-rocm`, `gpu-openvino`, and the internal `_ort-fetched-base`.
- **`gpu-metal` redefined**: now also activates `ort?/coreml` so the CoreML EP is registered when ORT is in the build. Previously `gpu-metal` only flipped Metal kernels for candle/mistralrs and ORT silently stayed on CPU.
- **`OnnxExecutionProvider` enum**: `Cpu`, `Cuda`, `CoreMl` are always available; `Rocm`, `DirectMl`, `OpenVino`, `Qnn`, `TensorRt`, `WebGpu` are accepted by the parser unconditionally and dispatched only under `provider-onnx-dynamic` (a `RuntimeError::Config` is returned otherwise pointing the user at the right feature). The legacy aliases `"nvrtx"` and `"wgpu"` are no longer accepted — use `"tensorrt"` and `"webgpu"`.
- **`execution_providers` strings**: vendor strings (`"rocm"`, `"directml"`, `"openvino"`, `"qnn"`, `"tensorrt"`, `"webgpu"`) require `provider-onnx-dynamic` plus `ORT_DYLIB_PATH` pointing at a vendor-supplied ORT library that contains the requested EP. Under the bundled `provider-onnx`, requesting them fails fast with a clear `Config` error.
- **build.rs simplification**: the Microsoft tarball fetcher (`build/ort_vendor.rs`) is deleted. Build-deps `ureq`, `flate2`, `tar`, `zip`, `sha2`, `hex` are dropped. The `UNI_XERVO_ORT_DIST_DIR` build-time override is gone.

### Migration

| Old feature | New path |
|---|---|
| `gpu-coreml` | `gpu-metal` (now bundles CoreML EP automatically) |
| `gpu-tensorrt` | use `gpu-cuda` (covers NVIDIA via the CUDA EP) |
| `gpu-directml` | `provider-onnx-dynamic` + Microsoft Windows GPU tarball, `ORT_DYLIB_PATH` |
| `gpu-rocm` | `provider-onnx-dynamic` + AMD `onnxruntime-rocm` package |
| `gpu-openvino` | `provider-onnx-dynamic` + Intel `openvino-onnxruntime` package |
| `gpu-qnn` | `provider-onnx-dynamic` + Microsoft Windows ARM64x tarball |
| `gpu-wgpu` | no replacement — file an issue if you need it |

If you were combining `provider-onnx` with `gpu-coreml` on macOS, just switch to `gpu-metal` — it now covers both candle/mistralrs Metal kernels *and* the ORT CoreML EP in one feature.

### Removed

- `build/ort_vendor.rs` and the entire Microsoft tarball-fetching pipeline.
- `_ort-fetched-base` internal scaffolding feature.
- Six `gpu-*` features and their accompanying `OnnxExecutionProvider` variants.

## [0.8.0] - 2026-04-27

Native ONNX embedding lane: `local/onnx` now serves `ModelTask::Embed` directly, and `provider-fastembed` is removed. The new path is a thin tokenize → ORT → pool → L2-normalize adapter on top of `RawTensorModel`, with a built-in preset table for the 25 text-embedding models that `fastembed-rs` previously surfaced.

Parity vs. `fastembed-rs` v5.13 was verified end-to-end across all 25 presets: 22 hit cosine ≈ 1.000 (numerical-noise match), 3 dynamic-quantized variants land at ≈ 0.99 (quant scales are input-dependent and amplify minor tokenizer-setup differences).

### Breaking

- **Removed `provider-fastembed` feature, `LocalFastEmbedProvider` type, and `local/fastembed` provider id.** Catalog migration: change `provider_id: "local/fastembed"` to `provider_id: "local/onnx"` and keep `task: "Embed"`. **All 35 FastEmbed alias strings** (`"BGESmallENV15"`, `"all-MiniLM-L6-v2"`, `"NomicEmbedTextV15"`, etc.) are preserved by the new preset table — no `model_id` changes required for catalog entries that used FastEmbed-style names.
- **Removed `fastembed/cuda` and `fastembed/metal` activations** from `gpu-cuda` / `gpu-tensorrt` / `gpu-metal`. ORT EPs alone now drive embedding-model GPU execution.
- **Removed `fastembed?/ort-…` conditional activations** from `provider-onnx`, `provider-onnx-dynamic`, and the internal `_ort-fetched-base`. The ORT linking-mode story is now single-source-of-truth — no more "FastEmbed needs an ORT mode" build.rs check.
- **Schema:** `schemas/provider-options/fastembed.schema.json` deleted. `schemas/model-catalog.schema.json` no longer routes `local/fastembed` to a sibling schema.

### Added

- **Preset registry for embedding models** (`src/provider/local_onnx/presets.rs`): aliases → `(hf_repo, onnx_path, tokenizer_path, additional_files, dimensions, pooling, normalize, max_seq_len, token_type_ids)`. Pass-through is supported for any model_id not in the table — supply the same fields via `options`.
- **Per-task ONNX option validation** (`local/onnx` + `Embed`): `pooling` (`"cls" | "mean" | "max"`), `normalize`, `dimensions`, `max_seq_len`, `token_type_ids`, `output_name`, `tokenizer_path` join the existing `artifact` / `max_batch_size` / `execution_providers` / `graph_optimization_level` / thread-count keys.
- **External-data ONNX support**: presets carry `additional_files` for models that ship their weights in a `.onnx_data` sidecar (BGE-M3, multilingual-E5-large), so ORT can resolve the relative external-data references at session creation.
- **Two new expensive-tests**: `test_local_onnx_bge_small_embedding` (native) and `test_local_onnx_vs_fastembed_parity_full` (parameterized parity sweep across all 25 presets, gated on both `provider-onnx` and `provider-fastembed`). The parity test is gone now that fastembed is gone, but it lived long enough to validate the migration.

### Migration

- **Catalog YAML/JSON**: `provider_id: local/fastembed` → `provider_id: local/onnx`. Alias strings unchanged.
- **Code**: `LocalFastEmbedProvider::new()` → `LocalOnnxProvider::new()`. Same `EmbeddingModel` trait, same return type.
- **Cargo.toml**: drop `provider-fastembed` from your feature list. If you only had it for embedding, `provider-onnx` (or `provider-onnx-dynamic`) is now the single source.
- **Cache directory**: embeddings now cache under `.uni_cache/onnx-embed/<sanitized-repo>/` instead of `.uni_cache/fastembed/<alias>/`. Old cache entries are ignored (won't be reused, but won't break anything either).

## [0.7.0] - 2026-04-26

Provider unification: `local/onnx-reranker` is folded into `local/onnx`. Aligns ONNX with the rest of the provider matrix (one provider per backend, multiple tasks per provider — same shape as `cohere`, `mistralrs`).

### Breaking

- **Removed `LocalOnnxRerankerProvider` (the type) and the `local/onnx-reranker` provider id.** The cross-encoder rerank task is now served by the existing `LocalOnnxProvider`, which declares both `ModelTask::Raw` and `ModelTask::Rerank` in its capabilities and dispatches in `load()`.
- **Migration:** wherever you registered `LocalOnnxRerankerProvider`, register `LocalOnnxProvider::new()` instead (or omit the second registration entirely if `LocalOnnxProvider` is already registered for `Raw`). In catalog specs, change `provider_id: "local/onnx-reranker"` to `provider_id: "local/onnx"`; the `task: "Rerank"` field already routes to the correct backend.
- **File layout:** `src/provider/local_onnx.rs` is now the unified provider entry; raw and rerank task implementations moved to private `src/provider/local_onnx/raw.rs` and `src/provider/local_onnx/rerank.rs` submodules. No effect on the public API beyond the removal above.
- **Renamed `OnnxRunner` → `RawTensorModel`.** The other three task traits (`EmbeddingModel`, `RerankerModel`, `GeneratorModel`) name semantic capabilities; `OnnxRunner` named the transport mechanism (ONNX) instead. The new name aligns with the `*Model` suffix and describes what the trait is — raw tensor I/O. The trait shape (`run`, `run_batch`, `input_signature`, `output_signature`, `max_batch_size`, `active_execution_providers`) is unchanged. Rename also applies to:
    - `runtime.onnx_runner(alias)` → `runtime.raw_tensor_model(alias)`
    - `reliability::InstrumentedOnnxRunner` → `InstrumentedRawTensorModel`
    - `mock::MockOnnxRunner` → `MockRawTensorModel`
    - `src/traits/onnx_runner.rs` → `src/traits/raw_tensor_model.rs`
    - `tests/onnx_runner_test.rs` → `tests/raw_tensor_model_test.rs`
  `ModelTask::Raw` (the task variant in catalog specs) is unchanged.

See [`docs/migrations/0.7.0-onnx-provider-unification.md`](docs/migrations/0.7.0-onnx-provider-unification.md) for the full migration guide.

## [0.6.1] - 2026-04-26

Follow-up review pass on `0.6.0` (PR #22 review feedback):

### Fixed
- `provider-fastembed` now requires an ORT linking mode (`provider-onnx` / `provider-onnx-dynamic` / a `gpu-*`). Previously it pulled `dep:ort` without selecting a linking strategy, producing a confusing ort-internal build error. `build.rs` now emits a clear configuration error.
- `OnnxExecutionProvider::from_str` returns `Option<Self>` and surfaces unknown EP names (e.g. typos) as `RuntimeError::Config` instead of silently selecting CPU. Added enum variants for `Rocm`, `OpenVino`, `Qnn`, `TensorRt`, and `WebGpu` so users on those targets actually get the requested provider.
- `LocalOnnxProvider::load` now validates the requested EP list **before** the load-dynamic preflight. Misconfigurations (e.g. requesting `cuda` without `gpu-cuda`) report the precise feature-mismatch error, matching `LocalOnnxRerankerProvider`.
- `parse_execution_providers_option` treats an empty array as `None` (fall back to feature-aware default) and returns `RuntimeError::Config` for entries with the wrong shape.
- Aligned `libloading` direct dep to `0.9` to match `ort 2.0.0-rc.12`'s transitive version (was `0.8`, would have pulled two majors into the graph).
- `preflight_dylib_test` second case bumped from a 1s to a 60s timeout. The legitimate slow path is a real HuggingFace model download; the failure mode we're guarding against (the ort `OnceLock` deadlock) is *forever*, so any finite bound detects it.
- Updated stale `docs/migrations/0.5.4-load-dynamic.md` reference in `preflight_ort_dylib`'s error message and test assertion to `0.6.0-final-feature-surface.md`.
- Packaging fix: added `/build/**` to `[package].include` so `cargo publish`'s verify step finds `build/ort_vendor.rs`.

## [0.6.0] - 2026-04-26

This is the **final, settled** ONNX/GPU feature surface. The 0.5.x series went through three iterations (0.5.4 / 0.5.5 / 0.5.6) trying to get the deployment story right; 0.6.0 closes it. After this release, the canonical migration doc is `docs/migrations/0.6.0-final-feature-surface.md` — the per-version migration trail (`0.5.4-load-dynamic.md`, `0.5.6-bundled-cpu-default.md`) has been deleted.

### Breaking

- **Every `gpu-*` feature now bundles its ONNX Runtime automatically at build time.** No `ORT_DYLIB_PATH` setup at runtime for any vendor that has a prebuilt distribution. Users who previously had to manage tarballs at deploy time should remove that setup from their deploy scripts. Specifically:
    - `gpu-cuda`, `gpu-tensorrt`, `gpu-coreml`: pyke fetches the right artifact at build via `ort/download-binaries`. EP sidecars (`libonnxruntime_providers_cuda.so` etc.) are staged into `target/<profile>/` automatically by `ort/copy-dylibs`.
    - `gpu-directml`, `gpu-qnn`: a new `build/ort_vendor.rs` fetcher downloads Microsoft's prebuilt at build time, stages the dylibs into `OUT_DIR`, and embeds an absolute rpath into the binary.
    - `gpu-rocm`, `gpu-openvino`: there's no central prebuilt for these (AMD and Intel ship their own packages). build.rs emits a `cargo:warning=` explaining the deployment requirement; users supply the vendor's runtime via `ORT_DYLIB_PATH`. Internally these activate the same load-dynamic base as `provider-onnx-dynamic`.
- **Mutual exclusion**: only one of `provider-onnx` (Mode A), Mode B (`gpu-cuda` / `gpu-tensorrt` / `gpu-coreml` / `gpu-wgpu`), Mode C (`gpu-directml` / `gpu-qnn` / `gpu-rocm` / `gpu-openvino`), or `provider-onnx-dynamic` (Mode E) may be active at a time. `build.rs` panics with a clear message naming the conflict.

### Added

- **`gpu-tensorrt`** — pyke's NVIDIA TensorRT-RTX bundle. NVIDIA only.
- **`gpu-wgpu`** — vendor-neutral GPU via WebGPU. Single binary works across NVIDIA/AMD/Intel on Linux + Windows. Lower per-vendor performance than native EPs but covers any GPU.
- **`build/ort_vendor.rs`** module — fetches Microsoft's prebuilt ONNX Runtime tarballs at build time for vendors pyke doesn't ship. Includes SHA256-pinned vendor specs, idempotent caching at `~/.cache/uni-xervo/ort/<ORT_VERSION>/`, and a `UNI_XERVO_ORT_DIST_DIR` bypass for sandboxed builds.
- **`docs/migrations/0.6.0-final-feature-surface.md`** — single canonical migration guide covering all paths from 0.5.x.
- **Cross-platform support matrix** in `docs/proposals/gpu-runtime-architecture.md`.

### Changed

- ORT pinned version updated to **1.25.0** (was 1.24.x via api-24 in earlier 0.5.x). pyke ships `cu13` by default; override with `ORT_CUDA_VERSION=12` if needed.
- `provider-onnx-dynamic` semantics unchanged from 0.5.6: power-user escape, BYO tarball.
- `preflight_ort_dylib` and `libloading` are now compiled in only under load-dynamic modes (which now includes `_ort-fetched-base` for the Mode-C and Mode-D features).

### Removed

- `docs/migrations/0.5.4-load-dynamic.md` — described an obsolete intermediate state.
- `docs/migrations/0.5.6-bundled-cpu-default.md` — same.

### Migration cheatsheet

| Were on `0.5.x` with… | Switch to `0.6.0`'s | Action |
|---|---|---|
| `provider-onnx` (had to set `ORT_DYLIB_PATH`) | `provider-onnx` | Now bundles. Remove `ORT_DYLIB_PATH` from deploy. |
| `provider-onnx` (already bundled in 0.5.6) | `provider-onnx` | No change. |
| `gpu-cuda` | `gpu-cuda` | Now bundles. Remove `ORT_DYLIB_PATH`. cuDNN still a host requirement. |
| `gpu-coreml` | `gpu-coreml` | Now bundles via pyke macOS. |
| `gpu-directml` | `gpu-directml` | Now bundles via build.rs MS fetch. |
| `gpu-rocm` / `gpu-openvino` | same + `provider-onnx-dynamic` (or activate alone — implies dynamic internally) | These remain BYO; no change in deployment, just bundled cargo features. |
| `provider-onnx-dynamic` | `provider-onnx-dynamic` | No change — power-user escape preserved. |

## [0.5.6] - 2026-04-26

### Breaking

- **`provider-onnx` semantics flip from load-dynamic back to bundled CPU.** Restores the pre-`0.5.4` zero-config user experience: `cargo build --features provider-onnx` produces a self-contained binary with `libonnxruntime.a` statically linked in (~70 MB extra after dead-code elimination). No `ORT_DYLIB_PATH`, no separate runtime tarball, no env-var setup.
- Users who relied on `ORT_DYLIB_PATH` and the load-dynamic deployment model in `0.5.4` / `0.5.5` must switch their feature flag from `provider-onnx` to `provider-onnx-dynamic`. No source-code changes needed; the API surface is identical. See `docs/migrations/0.5.6-bundled-cpu-default.md` for step-by-step guidance.

### Added

- **`provider-onnx-dynamic` feature** for the load-dynamic deployment model. Tiny binary, requires `ORT_DYLIB_PATH` at runtime, supports any vendor EP (CUDA / ROCm / CoreML / DirectML / OpenVINO / QNN) that's in the runtime tarball.
- **GPU features auto-imply `provider-onnx-dynamic`** — `gpu-cuda`, `gpu-rocm`, `gpu-coreml`, `gpu-directml`, `gpu-openvino`, `gpu-qnn` all activate the load-dynamic path automatically. (pyke's bundled CPU lib has no GPU EPs, so combining `gpu-*` with bundled `provider-onnx` is a configuration error.)
- **Build-time mutual-exclusion guard**: `build.rs` panics with a clear message if both `provider-onnx` and `provider-onnx-dynamic` are activated simultaneously. Catches a common feature-unification mistake before the inevitable ort link error.
- New migration guide at `docs/migrations/0.5.6-bundled-cpu-default.md`.

### Changed

- `dep:libloading` is now activated only by `provider-onnx-dynamic` (it's used by the deadlock preflight, which is meaningless in the bundled-CPU mode where there's no dlopen).
- `preflight_ort_dylib` and `default_dylib_name` in `provider::onnx_ep` are now `#[cfg(feature = "provider-onnx-dynamic")]`. Compiled out of bundled-CPU builds entirely.
- The order of validation in `OnnxCrossEncoder::load` and `LocalOnnxProvider::load` is now: EP-list validation → preflight → HF download → ort session. EP-feature mismatches (e.g. requesting `cuda` without `gpu-cuda`) now surface a precise "feature not enabled" error rather than being masked by a missing-dylib error.
- `fastembed`'s `ort` linking-mode is now selected through `fastembed?/ort-download-binaries` (under `provider-onnx`) and `fastembed?/ort-load-dynamic` (under `provider-onnx-dynamic`) feature-conditional activation. Its `Cargo.toml` dep no longer hard-codes a linking mode.

### Migration cheatsheet

| Were on `0.5.5`'s | Switch to `0.5.6`'s |
|---|---|
| `provider-onnx` (had to set `ORT_DYLIB_PATH`) | `provider-onnx-dynamic` (env var still set) |
| `provider-onnx` + want bundled CPU | `provider-onnx` (now bundles; remove `ORT_DYLIB_PATH` from deploy) |
| `gpu-cuda` (had to set `ORT_DYLIB_PATH`) | `gpu-cuda` (no source change; `provider-onnx-dynamic` implied) |
| `gpu-rocm`, `gpu-coreml`, `gpu-directml`, `gpu-openvino`, `gpu-qnn` | same — each now implies `provider-onnx-dynamic` |

## [0.5.5] - 2026-04-25

### Fixed

- **`provider-onnx` no longer hangs indefinitely when the ONNX Runtime dynamic library is missing.** Previously, a misconfigured `ORT_DYLIB_PATH` (or its absence on a host without system ORT) would cause any ORT-backed session creation to block forever in `futex_wait`. Root cause: an upstream re-entrant `OnceLock` deadlock in `ort` 2.0.0-rc.12's load-dynamic error path ([pykeio/ort#560](https://github.com/pykeio/ort/issues/560), fixed upstream in [`17ed7277`](https://github.com/pykeio/ort/commit/17ed7277) but **not yet released** as of `=2.0.0-rc.12`).
- New pre-flight check `provider::onnx_ep::preflight_ort_dylib` runs before any ORT API call in `LocalOnnxProvider::load` and `OnnxCrossEncoder::load`. It attempts `libloading::Library::new` against `ORT_DYLIB_PATH` (or the platform default) and converts a load failure into a clear `RuntimeError::Config` in milliseconds, with a pointer to `docs/migrations/0.5.4-load-dynamic.md`.
- New regression test `tests/preflight_dylib_test.rs` — guards against re-introducing the hang. Both tests complete in <10ms.

### Added

- `libloading = "0.8"` as an optional dep gated by `provider-onnx`. Already present transitively via ort's `load-dynamic`; we now expose it directly so the preflight can use it.

## [0.5.4] - 2026-04-25

### Breaking

- The `ort` crate is now compiled with `load-dynamic` instead of `download-binaries`. The CPU-only ONNX Runtime binary that previously shipped with the Rust crate is no longer bundled. Consumers must download Microsoft's official ONNX Runtime release tarball matching their target hardware and set `ORT_DYLIB_PATH` (or rely on system library paths) before any ORT-backed provider session is created. See `docs/migrations/0.5.4-load-dynamic.md` for step-by-step instructions and `docs/proposals/gpu-runtime-architecture.md` for the rationale.
- `fastembed` similarly switched from `ort-download-binaries` to `ort-load-dynamic`. Same deployment requirement.
- The previous "build with `gpu-cuda`, get CUDA at runtime" promise was already broken (the bundled ORT had no CUDA EP); load-dynamic makes the contract honest. Existing `LocalOnnxProvider` / `LocalOnnxRerankerProvider` users on CPU-only hosts must now point `ORT_DYLIB_PATH` at the CPU tarball before tests/binaries run.

### Added

- **Runtime-selectable execution providers via ORT load-dynamic.** A single uni-xervo binary can now run on NVIDIA / AMD / Apple / DirectML / Intel hardware by swapping the ORT tarball at deploy time — no rebuild required. Per-spec EP selection through `options.execution_providers` (already supported) is now the canonical knob.
- New cargo features as **default-EP-list hints** (additive over the universal load-dynamic base):
  - `gpu-rocm = ["ort/rocm"]` — Linux only.
  - `gpu-openvino = ["ort/openvino"]` — Linux + Windows.
  - `gpu-qnn = ["ort/qnn"]` — Windows ARM64 (Snapdragon Hexagon NPU).
- `gpu-metal` is no longer commented out — declaring the feature is safe on all platforms; the `build.rs` guard fails fast if you try to *activate* it on a non-Apple target.
- `RawTensorModel::active_execution_providers()` and `RerankerModel::active_execution_providers()` — return the requested EP list as stable string ids (e.g. `["cuda", "cpu"]`). Default impls return empty for non-ORT runners. Documents the "requested vs. attached" distinction (the ORT 2.0 Rust binding doesn't yet expose `Session::providers()`).
- Build script (`build.rs`) now guards `gpu-metal`, `gpu-coreml`, `gpu-directml`, `gpu-rocm`, `gpu-qnn` to their respective target operating systems with copy-pasteable error messages.
- New tests: `tests/onnx_ep_resolution_test.rs` (3 tests, no I/O) verifies feature-gated EP validation runs *before* any HF download — wrong EP requests fail fast with a clear `Config` error.
- Inline `active_execution_providers()` assertion added to the existing reranker e2e test.

### Changed

- `gpu-cuda` is now an opt-in *hint* rather than a load-bearing build flag for the ORT path. The CUDA EP is available at runtime to any load-dynamic binary whose ORT tarball includes it. The candle/mistralrs CUDA paths still require `gpu-cuda` (and `nvcc` at build time) — that's a structural property of those upstream crates.
- `OnnxCrossEncoder::load` now validates the requested execution-provider list **before** downloading any HF assets. A misconfigured spec (e.g. CUDA requested without `gpu-cuda` enabled) errors out instantly instead of after a multi-megabyte download.
- The `Cargo.toml` GPU feature block is reorganized into "Tier 1" (runtime-selectable through ORT) and "Tier 2" (build-locked through candle/mistralrs) groups with inline rationale.

## [0.5.3] - 2026-04-25

### Added
- Execution-provider selection for `LocalOnnxRerankerProvider`. Specify `"execution_providers": ["cuda"]` (or `["cuda", "cpu"]`, etc.) in the catalog spec options to run reranking on CUDA / CoreML / DirectML, mirroring the knob already on `LocalOnnxProvider`. Without the option, defaults to `[Cuda, Cpu]` when `gpu-cuda` is enabled, `[Cpu]` otherwise.
- New `gpu_cuda_inference_test` module with `EXPENSIVE_TESTS=1`-gated tests that exercise reranker, embed, and mistralrs generate on CUDA. Includes inline doc on host-side requirements (ORT-CUDA shared libs, candle-cuda PTX-toolchain match).

### Changed
- Extracted shared ONNX execution-provider selection (`OnnxExecutionProvider` enum, `build_execution_providers`, `default_execution_providers`, `parse_execution_providers_option`) into a new `provider::onnx_ep` module. Both `LocalOnnxProvider` and `LocalOnnxRerankerProvider` import from it; the duplicated copy that previously lived in `local_onnx.rs` is gone.
- `LocalOnnxOptions` (used by `LocalOnnxProvider`) now accepts `execution_providers` as either a JSON array (`["cuda", "cpu"]`) or a single string (`"cuda"`); previously only the array form parsed.

## [0.5.2] - 2026-04-25

### Added
- `LocalOnnxRerankerProvider` (`local/onnx-reranker`) — local ONNX cross-encoder reranker (BERT-style models such as `cross-encoder/ms-marco-MiniLM-L6-v2`). Handles HF download, WordPiece tokenization, and batched ORT inference. Returns raw logits as `ScoredDoc`s sorted descending; the caller is responsible for any normalization (sigmoid, etc.). Hoisted from uni-db so all uni-xervo consumers get local rerank without re-implementing it. Gated by the existing `provider-onnx` feature.
- Deferred-followups proposal at `docs/proposals/onnx-reranker-followups.md` capturing four enhancements considered during the hoist (score-normalization API, shared HF download helper, BERT-pair tokenizer extraction, ORT session pool).

### Changed
- `provider-onnx` feature now also pulls `tokenizers` (previously only gated by `provider-candle`), required by the new reranker provider.

## [0.4.0] - 2026-04-15

### Added
- Configurable `embedding_dimensions` option for all remote embedding providers (OpenAI, Gemini, Cohere, Mistral, Azure OpenAI, Voyage AI). Overrides the default dimensions reported by the model handle, enabling immediate adoption of new upstream models without a crate release.
- Configurable `api_version` option for the Gemini provider (default: `v1beta`), allowing users to switch API versions as Google promotes endpoints to stable.

### Fixed
- Corrected default embedding dimensions for newer upstream models: `gemini-embedding-001` (3072), Cohere `embed-v4.0` (1536), Mistral `codestral-embed` (1536), Voyage AI `voyage-3-lite` (512).

## [0.3.0] - 2026-04-13

### Breaking Changes
- Updated all dependencies to latest versions and migrated to mistralrs 0.8 API.

### Changed
- Upgraded `mistralrs` from 0.4 to 0.8.
- Upgraded `candle-core`, `candle-nn`, `candle-transformers` to 0.10.
- Upgraded `tokenizers` to 0.22.
- Upgraded `fastembed` to 5.9.0.
- Upgraded `reqwest` to 0.13.
- Upgraded `thiserror` to 2.
- Upgraded `criterion` (dev) to 0.8.

## [0.2.0] - 2026-03-12

### Breaking Changes
- `GeneratorModel::generate()` signature changed: `messages: &[String]` → `messages: &[Message]`.
- `GenerationResult` now has two additional required fields: `images: Vec<GeneratedImage>`, `audio: Option<AudioOutput>`.
- All provider implementations updated accordingly.
- Migration: replace `&["text".to_string()]` with `&[Message::user("text")]`.

### Added
- **Multimodal message types**: `Message`, `MessageRole`, `ContentBlock`, `ImageInput` for structured conversation input.
- **Vision generation**: Process images + text via mistralrs vision pipeline (`"pipeline": "vision"`).
- **Image generation**: Diffusion pipeline (FLUX) via mistralrs (`"pipeline": "diffusion"`).
- **Speech synthesis**: Audio generation (Dia) via mistralrs (`"pipeline": "speech"`).
- **GGUF model support**: Load quantized GGUF models in mistralrs text pipeline.
- **dtype control**: Configure model precision (`f32`, `f16`, `bf16`, `auto`) for mistralrs pipelines.
- **ISQ quantization**: In-situ quantization support for text and vision pipelines.
- **Embedding validation**: NaN/Inf detection in embedding outputs.
- **Explicit message roles**: `System`, `User`, `Assistant` roles replace index-based role inference.
- `GenerationOptions` gains `width` and `height` fields for diffusion image sizing.

## [0.1.1] - 2026-02-23

### Changed
- Upgraded `thiserror` from 1.0 to 2, aligning with the transitive dependency ecosystem.
- Upgraded `reqwest` from 0.11 to 0.12, replacing the legacy `hyper` 0.14 / `http` 0.2 HTTP stack with the modern `hyper` 1.x stack and eliminating several duplicate transitive dependencies.

## [0.1.0] - 2026-02-19

### Added
- Provider options schema files and runtime validation for provider-specific options.
- Dedicated public API and error taxonomy improvements with clearer error variants.
- Minimal GitHub Actions workflows for CI and crates.io publishing.
- Expanded website documentation content aligned with Uni-Xervo branding.

### Changed
- Improved runtime load timeout handling and reliability behavior.
- Refined packaging metadata and include list for cleaner crates.io distribution.

### Fixed
- Correct provider capability declarations for Gemini embedding support.
- Gated mock module export for test/testing builds only.
