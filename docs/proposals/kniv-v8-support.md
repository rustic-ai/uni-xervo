# RFC: kniv v8 support on `local/onnx`

**Status:** Draft, for review
**Created:** 2026-12-20
**Author:** xervo team
**Target release:** `0.21.0` (minor: a new model generation; every public API change is additive)
**Consumers:** uniko (kniv extraction, and later `nlp/default`), any caller of
`ModelRuntime::nlp_model`
**Supersedes:** the earlier draft `kniv-v8-vendored.md`

---

## 1. Summary

Run kniv v8 releases behind the existing `NlpModel` trait on the `local/onnx`
provider:

- repos `dragonscale-ai/kniv-v8-{tiny,small,medium,large,xlarge-u,xlarge-d}-en`;
- revisions `v8.0`, `v8.1`, `v8.1.1` and `main` (which is v8.1.x).

The kniv team maintains a Rust runtime for v8 in `milliondreams/Kniv`. It is
not released. Until it is, uni-xervo carries a pinned copy of the parts it
needs, inside the `uni-xervo` crate, changed only by a script that rewrites
import paths. A thin wrapper implements `NlpModel` on top of it. When kniv is
published on crates.io the copy is deleted and the wrapper depends on the
`kniv` crate. No public uni-xervo type changes at that swap.

v1 and v7 keep their current code paths, unchanged.

Decisions already taken, recorded here so review does not reopen them:

- Copying unreleased kniv code into public uni-xervo, and publishing it on
  crates.io as part of uni-xervo, is acceptable.
- The copy lives inside the `uni-xervo` crate, not as separate crates.
- Drift between the copy and upstream kniv is an accepted risk, tracked
  outside this RFC.

## 2. Motivation

- v8 is the current kniv generation. Over v7 it adds a fact verifier, open
  (schema-free) facts, entity typing on the smaller tiers, route graphs for
  never-seen relations, domain packs, typed values, batch-capable graphs
  (v8.1) and a `q8e` precision.
- v8 does not load on the v7 path. The graphs, their inputs and the decoding
  differ, and v8.1 splits the relation graph in two.
- The kniv runtime is about 24k lines of code checked against the Python
  reference to the bit. Porting it a second time into uni-xervo's style would
  duplicate that work and drift from it. Vendoring keeps one implementation.
- kniv's own `docs/migration.md` §2 is written for uni-xervo `nlp_v7` users
  moving to the `kniv` crate. This RFC follows that mapping.

## 3. Goals and non-goals

### Goals

1. `local/onnx` loads any v8.0 or v8.1 release, from the Hub or a local
   directory, as an `NlpModel`.
2. Existing `NlpResult` readers work unchanged on v8 output.
3. Callers can read kniv's complete output (schema 1.0), including what
   `NlpResult` has no field for.
4. Requests run concurrently on one loaded model, and never block the async
   runtime.
5. Replacing the copy with the published `kniv` crate is a dependency and
   import change, with no public API change and the same tests passing.

### Non-goals

- v7 or v1 on the kniv runtime. kniv treats v7 as best effort and does not
  load v1; uni-xervo keeps its own paths for both.
- `kniv-tasks` (`read`, `mask`, `check`, `ask`, `compare`, `link`, `diff`).
  Callers can depend on kniv for these once it is released.
- Domain packs (`Kniv::with_pack`). §14, O4.
- WebGPU / Metal. §14, O5.
- Document-level merge of entities across windows (`kniv_core::merge`). The
  output stays per window, as kniv's own does. §14, O6.
- Editing the copied code. Fixes go upstream, then the copy is refreshed.

## 4. Background

### 4.1 The kniv runtime

What the copy brings, in the order a request runs. Paths are in the kniv repo.

1. **Windows** (`kniv-core/src/window.rs`, `text/`). Prose is split into
   paragraphs at `"\n\n"`, or a conversation into turns. Each is split into
   sentences and words (abbreviation and initial rules, clitics split off).
   Sentences are packed into windows of at most 512 words that never cross a
   paragraph or turn. No Unicode normalisation; offsets are bytes into the
   input.
2. **Subwords** (`tok.rs`). The release's `tokenizer.json` through the
   `tokenizers` crate; each word maps to its first subword. Words beyond the
   subword budget are reported but not analysed.
3. **`plain` graph**, once per window. The encoder plus every per-word head
   (POS, morphology, lemma, dependency arcs, NER, entity tags, coreference
   scores, sentence classification and sentiment) in one call.
4. **Coreference**, every window: antecedents, union-find clusters, then
   `coref_spans` for chain boundaries.
5. **Linguistic layers**, for `analyse` or open facts: `dep_rel` for
   dependency labels, `srl_roles` plus a constrained Viterbi for semantic
   roles.
6. **Entities.** Without requested types, a BIO Viterbi over the entity head.
   With types, every span of up to 12 words is scored by the `span` graph
   against embeddings of the type texts (`type_label` graph, or `label` where
   a release has no `type_label`); spans are then picked greedily without
   overlap. Mentions are grouped through coreference and name matching
   (equal names, subsets, acronyms). Pro-form-only entities are dropped.
7. **Relations.** Every ordered entity pair is scored against embeddings of
   the requested relation texts by `marker` (v8.0) or
   `marker_encoder` + `relation_head` (v8.1). The margin is the relation
   logit minus the no-relation logit and a zero-shot offset, plus a
   per-relation offset. Three outcomes:
   - the **verifier** graph decides (relations it was trained on, and every
     relation in conversations): kept if `logit(p) - logit(threshold) > 0`;
   - the verifier may **veto** a calibrated relation kept on margin;
   - otherwise the **margin** decides.
   Never-seen relations can go to the **route** graphs instead. The `attr`
   graph then sets polarity, modality, holder and time; the verifier's
   verdict can override polarity and modality.
8. **Open facts** (optional). From semantic roles, copulas and appositions,
   pronouns resolved through coreference, filtered by the verifier, each
   matched to its nearest relation text.
9. **Assembly** (`assemble.rs`, `output.rs`). Windows are numbered into
   document ids (`e1`, `f1`, `o1`, `c1`), offsets converted to the requested
   unit, evidence spans attached; output schema 1.0.
10. **Typed values** (`values.rs`). A hand-written scanner, no regexes and
    no model, reads number, money, percent, date, period and duration values
    from number and time entities.

How it is driven (`pipeline/mod.rs`): the orchestration is `async fn` code
that awaits graph calls, stepped by a hand-written `Driver` with a no-op
waker. No async runtime and no threads. Calls that are pending together are
handed out together, which is how v8.1 batches windows (`batch.rs`). The
core does no I/O and starts no threads.

Python parity: `pystr` (Python 3.13 / Unicode 15.1 string semantics,
generated tables) and `npy` (numpy argmax, NaN handling, pairwise sums, NEP
50 promotion) exist so outputs match the reference to the bit.

Concurrency in the `kniv` crate (`kniv/src/model.rs`, `kniv-ort`):

- `Kniv::run` / `run_raw` lock one model-wide `Mutex<Session>` (the label
  embedding cache) for the whole request. One loaded model therefore serves
  one such request at a time.
- `run_raw_with(req, overrides, &mut Session)` takes the caller's session
  and takes no model-wide lock. `extract` / `analyse` with a
  `PreparedSchema` use it, but always with default overrides.
- Each graph's ORT session is behind its own `Mutex`, so two requests cannot
  run the same graph at the same moment; different graphs overlap.
- `analyse_batch` / `run_batch` use `std::thread::scope` workers.

### 4.2 Releases

Checked on Hugging Face for `tiny`, `small` and `xlarge-d`:

| Revision | `kniv.json` | Relation graph | `kniv_v8/` | Notes |
|---|---|---|---|---|
| `v8.0` | no | `marker.onnx` | yes | manifest synthesised by the runtime |
| `v8.1`, `v8.1.1`, `main` | yes (contract 2.0) | `marker_encoder.onnx` + `relation_head.onnx` | yes | batch-capable graphs |

All revisions carry `plain`, `dep_rel`, `srl_roles`, `coref_spans`, `label`,
`span`, `attr`, `verifier` (with `onnx/verifier_meta.json`), and on most
tiers `type_label`. `xlarge-d` has no `type_label` at either revision. Most
graphs keep weights in `.onnx.data` sidecars. Precision variants sit beside
each graph as `<graph>-<variant>.onnx` (`q8e`, `int8`, `fp16`).

Releases also contain files the Rust runtime never reads: `model.pt`,
`heads/*.safetensors`, `config.json`, and the Python reference runtime under
`kniv_v8/` (whose `__init__.py` is read for a v8.0 release's version).

## 5. Design

### 5.1 Module layout

```
crates/uni-xervo/src/provider/local_onnx/
  nlp_v8.rs                    wrapper: load, NlpModel impl
  nlp_v8/
    fetch.rs                   Hub file selection and download (§5.4)
    request.rs                 NlpRequest -> kniv request (§5.8)
    project.rs                 kniv Output -> NlpResult (§5.9)
    vendor/
      VENDORED.md              upstream repo, commit, file list, refresh steps
      NOTICE                   kniv's NOTICE, as shipped
      core/                    kniv-core/src
      ort.rs                   kniv-ort/src/lib.rs
      kniv/                    kniv/src/{model.rs, release.rs}
scripts/vendor-kniv.sh         the copy and rewrite (§5.2)
```

`nlp_v8` and everything under it are `pub(crate)` and built only with
`provider-onnx` or `provider-onnx-dynamic`. No vendored type appears in a
public signature, in a public error, or in a re-export.

### 5.2 Vendoring

**What is copied**

| Upstream | Size | Copied |
|---|---|---|
| `crates/kniv-core/src` | ~21.8k lines, 36 files | yes, except `testing.rs` |
| `crates/kniv-ort/src/lib.rs` | 320 lines | yes |
| `crates/kniv/src/model.rs`, `release.rs` | ~2k lines | yes |
| `crates/kniv/src/pack.rs`, `hub.rs` | — | no (packs are a non-goal; download is ours, §5.4) |
| `crates/kniv-tasks` | ~13.6k lines | no |

**The script.** `scripts/vendor-kniv.sh <kniv-checkout> <commit>`:

1. Checks out `<commit>` and refuses a dirty tree.
2. Copies the files above into `vendor/`.
3. Rewrites paths: `kniv_core::` → `crate::provider::local_onnx::nlp_v8::vendor::core::`,
   `kniv_ort::` → `…::vendor::ort::`, `crate::` inside kniv-core files →
   `…::vendor::core::`.
4. Removes crate-level attributes that are invalid in a module
   (`#![forbid(unsafe_code)]` moves to the `vendor` module itself), the
   `hub`/`pack` module declarations and their re-exports, and the
   `#[cfg(feature = "testing")]` module.
5. Applies `scripts/vendor-kniv.patch`, the only hand-maintained diff (§5.5
   ORT integration). The script fails if the patch does not apply cleanly.
6. Writes `VENDORED.md` with the commit, the date, the file list and each
   file's SHA-256 before rewriting.

Nobody edits files under `vendor/` by hand. `scripts/vendor-kniv.sh --check
<checkout> <commit>` checks that running the script on the recorded commit
reproduces the tree byte for byte. It is run by hand, not in CI (§15, D3).

**Code rules.**

- Each file keeps its SPDX header. kniv's NOTICE entries go into uni-xervo's
  NOTICE, and `vendor/NOTICE` keeps the original.
- `#[allow(clippy::all, clippy::pedantic, missing_docs)]` on the `vendor`
  module; rustc warnings are still errors under our CI.
- `cargo deny` must pass with the new dependencies.
- kniv's own unit tests inside the copied files are kept and run.

**New dependencies.** `schemars` (with `derive`, default features off),
`sha1`, `sha2`, `half`, all optional under the ONNX features. Already
present: `serde`, `serde_json`, `thiserror`, `regex`, `tokenizers` 0.23,
`ort =2.0.0-rc.15`. kniv-core enables `tokenizers/unstable_wasm`; we do not,
since our `onig` build is what the v7 path already uses. Whether the regex
engine changes any tokenisation is checked by the goldens (§10).

### 5.3 Generation detection

`detect_generation` in `nlp_v7.rs` gains `Generation::V8`. Order:

1. The `generation` option: `"v1"`, `"v7"` or `"v8"`.
2. `kniv.json` at the release root → `V8`.
3. `kniv_v8/__init__.py` in the release → `V8`. v7 releases ship `kniv_v7/`.
4. The existing v7 / v1 rules.

For a Hub repo, steps 2 and 3 read the revision's file listing (one cached
API request), not the files, or the cached snapshot when the Hub cannot be
reached (§5.4, §15 D4). A listing neither can answer is an error: a network
failure never makes a release v7 or v1. A repo is not probed when an option
only v1 or v7 reads is set (`onnx_path`, `label_maps_path`, `max_seq_len`,
`calibration_path`, `label_bank_path`); `variant` does not count, as v8
reads it too. For a local directory they are `is_file` checks.

A v8.0 release ships a v7-shaped `onnx/onnx_meta.json` and every v7 graph
name, so the v7 loader refuses a release with either v8 marker.

The wrapper only needs "v8 or not". v8.0 against v8.1 is decided inside the
runtime (`v81::is_v81`: the manifest has a `marker_encoder` graph).

`V7_ONLY_KEYS` (`variant`, `calibration_path`, `label_bank_path`) currently
force v7. `variant` becomes shared by v7 and v8: it no longer implies v7 when
step 1, 2 or 3 matched. `calibration_path` and `label_bank_path` stay
v7-only; given with a v8 release they are a `Config` error.

### 5.4 Download

uni-xervo's `HfModelRepo` (`hf-hub`) does the download, into the same cache
as every other `local/onnx` model (`UNI_CACHE_DIR`, `cache_dir` option).

1. Resolve the alias's `revision` (tag, branch or commit; default `main`) to
   a commit through the repo listing, so the cache path names the commit.
2. Fetch the small files that exist in the listing: `kniv.json`,
   `calibration.json`, `tokenizer.json`, `label_bank.json`,
   `onnx/onnx_meta.json`, `onnx/verifier_meta.json`, `kniv_v8/__init__.py`.
3. For each graph, choose the file with kniv's rule: the first variant in the
   precision chain that exists as `onnx/<graph>-<variant>.onnx`, else
   `onnx/<graph>.onnx`. The graph set comes from `kniv.json` when present,
   else from `onnx_meta.json`'s `graphs` plus `verifier`.
4. Read each chosen graph's external-data references with the copied
   `manifest::onnx_info::describe` and fetch those sidecars. Names are not
   guessed.
5. Hand the snapshot directory to `Kniv::from_dir`.

Everything else in the repo is skipped (`model.pt`, `heads/`, the Python
package except `__init__.py`, docs). For `small` that is the difference
between the release's few hundred MB of ONNX files at one precision and the
whole repository.

Local directories skip steps 1–4.

**Offline** (§15, D4). After a complete download the wrapper writes
`refs/<revision>` (temporary file and rename) and upstream kniv's completion
marker, `kniv-complete/<commit>/<chain>`, listing every file. The listing is
skipped when `HF_HUB_OFFLINE` is set or the revision is a commit with a
complete marker, and a listing that fails transiently (connection, timeout,
5xx, 429) falls back to the cache; 401, 403 and 404 stand. From the cache,
every file the chain needs must be in the snapshot (the marker's list, else
`kniv.json`'s `files`, else v8.0's core metadata), or the load fails naming
what is missing.

### 5.5 Loading and ONNX Runtime

**Load.** `Kniv::from_dir(dir, &Options)` with options from §5.6. It reads
the manifest (synthesised for v8.0), builds the tokenizer, the verifier
packing and the settings, and registers each graph with the backend. Graph
sessions are built on first use.

**Manifest check.** kniv checks `kniv.json` but not a synthesised v8.0
manifest. The wrapper runs the copied `manifest::check` on the synthesised
one too, and turns its errors into `Config` errors. If the release has no
readable version (`kniv_v8/__init__.py` missing), the wrapper sets
`Options::name` and reports the version as unknown, not an error.

**ORT API level.** Not raised in the implementation (§15, D1). uni-xervo builds `ort` with `api-24`. `kniv-ort` uses
`SessionBuilder::with_auto_device`, which needs a newer level. rc.15 ships
ORT 1.31, which is also what kniv's goldens are recorded on. Proposal: raise
uni-xervo to `api-31`. Effect: users of `provider-onnx-dynamic` must supply
ORT 1.31 or newer through `ORT_DYLIB_PATH` (release note). If phase 0 finds
`api-31` breaks another provider, the fallback is a patch line that drops
`with_auto_device` and sets the CPU provider explicitly.

**One environment.** `kniv-ort` creates its own global ORT environment
(`environment()`). uni-xervo's `onnx_ep` keeps one too. The patch
(`vendor-kniv.patch`) replaces kniv's `environment()` with ours and routes
session creation through `onnx_ep::build_session`, so there is one
environment per process, `ORT_DYLIB_PATH` preflight applies, and our
graph-optimisation and thread options apply. kniv's builder choices are kept
as overrides on top: `inter_op_num_threads = 1` (sequential nodes, as the
goldens were recorded) and no automatic device selection (on macOS, ORT
otherwise adds CoreML on its own).

**Execution providers.** CPU only. `execution_providers` naming anything
else for a v8 alias is a `Config` error. kniv found CoreML slower than CPU on
every graph and that it changed facts, so `gpu-metal` builds must not route
v8 to CoreML. `active_execution_providers()` returns `["cpu"]`.

### 5.6 Options

v8 aliases accept:

| Option | Type | Default | Effect |
|---|---|---|---|
| `generation` | string | detected | `"v8"` forces this path |
| `variant` | string | `"q8e,int8,fp16"` | precision chain (`Options::variant`); `"fp32"` for full precision |
| `intra_op_num_threads` | int | ORT default | threads per graph (`Options::threads`) |
| `batch_windows` | bool | `false` | batch a document's windows per graph call (v8.1 only, `Options::batch`); output equal up to float reordering |
| `verify_files` | bool | `false` | SHA-256 every file at load (`Options::verify`) |
| `max_concurrent` | int | number of CPUs, capped at 4 | requests run at once per loaded model (§5.7) |
| `label_cache_entries` | int | 256 | label embedding cache size (§5.7) |
| `cache_dir` | string | shared cache | as other `local/onnx` models |

`options_validation.rs` lists the new keys under `ModelTask::Nlp` and
validates types. v1-only keys (`onnx_path`, `label_maps_path`,
`max_seq_len`) and v7-only keys (`calibration_path`, `label_bank_path`) with
a v8 release are `Config` errors naming the alias.

### 5.7 Concurrency and execution

- `analyze` runs each request on the blocking pool with
  `tokio::task::spawn_blocking`. The runtime is synchronous and CPU-bound;
  it must not run on async worker threads. (The v7 path currently runs on
  the async thread; that is out of scope here and noted in §13.)
- A `Semaphore` with `max_concurrent` permits bounds requests per model.
- Requests go through `run_raw_with(req, overrides, &mut Session)` and then
  `assemble`, not `run` or `extract`. That avoids the model-wide lock and
  still applies per-request overrides, which `extract`/`analyse` cannot.
- The label embedding cache is shared: the wrapper keeps a
  `Mutex<LabelCache>`. Each request clones it into its own `Session`
  (an `Arc` clone per tensor), runs unlocked, then merges new entries back
  (`LabelCache::absorb`). The lock is held only for the clone and the merge.
  This is what kniv's own `run_raw_group` does. The cache clears whole when
  it reaches `label_cache_entries`, as kniv's does. Caches change which
  calls are made, never the output.
- Requests in one `analyze` call run concurrently up to the permit count, and
  results keep input order.
- Graph sessions are per graph behind a `Mutex`, so throughput beyond about
  one request per graph at a time needs a second loaded model. That is a
  catalog choice (two aliases), not something the wrapper does.

### 5.8 Requests

A kniv `Request` is built from each `NlpRequest`:

| `NlpRequest` | kniv `Request` |
|---|---|
| `text` | `text` |
| `turns` | `turns` as `(speaker, text)` pairs; speakers become entities |
| `schema.relations` | `relations` (`Label { name, description }`) |
| `schema.entity_types` | `entity_types`; `None` uses the default entity head |
| `schema.top_per_pair` | `top` (0: the release's `rel_top`) |
| `tasks` | `linguistic = tasks ∩ (POS NER DEP SRL MORPH LEMMA SENTIMENT CLS COREF) ≠ ∅` |
| none | `open_facts = false` by default; `true` with the `open_facts` override (below) |

kniv returns every layer from one graph call, so `tasks` saves work through
the `linguistic` switch and the schema: relations are sent only when facts
are read (`FACTS`, the document, or `open_facts`), entity types only when
entities are (`ENTITIES`, which `FACTS` implies, the document, or
`open_facts`). Flags are read `expanded()`, as the projection reads them.
Layers that were computed but not requested are left out of the projected
fields (§5.9), matching v7's behaviour. Entities are always computed;
`FACTS` needs relations in the schema.

Calibration overrides (`NlpCalibrationOverrides` → kniv `Overrides`):

| Field | v8 |
|---|---|
| `unseen_offset`, `span_offset`, `coref_link_bias` | passed through |
| `entity_coref` (`"all"`, `"compatible"`, `"none"`) | passed through |
| `rel_offsets` | not overridable per request in v8; a non-empty map is a `Config` error |
| `ent_o_bias` | not overridable in v8; `Some` is a `Config` error |

New optional fields on `NlpCalibrationOverrides` (it is `#[non_exhaustive]`):

| Field | Type | kniv |
|---|---|---|
| `verifier` | `Option<NlpVerifierOverride>`: `Off`, or `Patch(NlpVerifierPatch)` (`threshold`, `floor`, `veto`, `open_threshold`; `#[non_exhaustive]`, built with `NlpVerifierPatch::default().with_*`) | `Overrides::verifier` |
| `drop_proforms` | `Option<String>`: `"off"`, `"all"`, `"spatial"` | `Overrides::drop_proforms` |
| `span_boost` | `Option<Option<f32>>`: `Some(None)` turns it off | `Overrides::span_boost` |
| `trim_articles` | `Option<bool>` | `Overrides::trim_articles` |
| `open_facts` | `Option<bool>` | `Request::open_facts` |

v1 and v7 reject these with a `Config` error, as they cannot apply them.

A label name repeated with a different description is refused by kniv, and
comes back as an `Inference` error with kniv's message. Empty text with no
turns, input over `max_input_bytes` and more than `max_relations` are the
wrapper's own checks (kniv-core enforces none of them; upstream returns an
empty output for empty input), also `Inference` errors. A `reference_date`
that is not an ISO date is refused before inference, whether or not the
document is asked for.

### 5.9 Results: the projected `NlpResult`

Every v8 result fills the same fields a v7 result fills. The implementation
projects from kniv's per-window output (`run_raw_with`'s `RawWindow`s, with
the windows kniv built for the same input), not from the assembled `Output`
(§15, D2); the tables below name the `Output` fields the projection agrees
with.

**Document-level fields**

| `NlpResult` | from kniv `Output` |
|---|---|
| `tokens[i].text`, `start`, `end` | `tokens[i].text`, `span.start`, `span.end` (bytes; per turn for conversations) |
| `tokens[i].pos` | `pos` (if POS requested) |
| `tokens[i].ner` | `ner` BIO tag (if NER requested) |
| `tokens[i].dep` | `head` (0 = root) and `deprel`, as `DepLink` (if DEP requested) |
| `tokens[i].word_index` | `i` within its window |
| `sentences[j]` | `sentences[j]`: `token_range` from `words`, `start`/`end` from `span` |
| `frames` | `srl` (if SRL requested): predicate token, roles from `args` |
| `speech_acts` | each sentence's `cls` (if CLS requested); `confidence` and `scores` are empty: v8 output keeps labels, not scores |
| `entities` (merged NER spans) | BIO spans rebuilt from `tokens[].ner`, as v7 does |

Tokens are numbered across windows in document order, as v7's `flatten` does.

**`windows`**, one `NlpWindow` per `Output.windows` entry, rebuilt from the
`window` index kniv puts on every sentence, token, frame, chain and mention:

| `NlpWindow` | from kniv |
|---|---|
| `tokens` | the window's `tokens[].text` |
| `analysed_words` | `windows[w].analysed_words` |
| `sentences` | sentences with `window == w`: word range, `speaker`, `cls`, `sentiment`, `whole` |
| `words` | `pos`, `morph`, `lemma`, `head`, `deprel` per token |
| `ner` | BIO spans of the window's tokens |
| `srl` | frames with `window == w` |
| `coref` | chains with `window == w`, word ranges (inclusive end converted to v7's convention) |
| `entities` | entities whose mentions are in window `w` (`ty` = `type`, `text`, `speaker`, mention texts and word spans) |
| `facts` | facts whose `evidence.window == w`; `head`/`tail`/`holder`/`time` converted from entity ids (`e12`) to the window-local entity index; `margin`, `polarity`, `modality` |

kniv's assembly does not merge entities across windows, so each entity
belongs to exactly one window and the id-to-index conversion is exact. If a
future kniv version links entities across windows, `project.rs` fails its
tests rather than guessing.

`FactPolarity` and `FactModality` have the same variants as kniv's
`Polarity` and `Modality` (`asserted`, `hypothetical`, `planned`, `desired`,
`questioned`, `reported`), mapped one to one.

### 5.10 Results: the full output

A new field, `NlpResult::document: Option<serde_json::Value>`, carries kniv's
`Output` serialised as JSON, schema 1.0 (`schemas/kniv-output-1.0.json`
upstream). It holds what the projection cannot:

- open facts (`open_facts`), with their nearest relation;
- per-fact verifier probability and verdict, evidence spans and sentences,
  and `source` (schema or route);
- typed values on entities (`value`);
- `warnings` (`unanalysed_words`, `sentence_truncated`);
- model identity (`model.name`, `version`, `precision`) and `doc_id`.

It is `None` for v1 and v7.

JSON rather than a typed copy, because the schema is versioned by kniv and
stays the same whether the runtime is copied or a dependency. A typed mirror
in uni-xervo would be a third copy of kniv's output types. Callers who want
types deserialize with the `kniv` crate once it is released. The field is
filled only when asked (`NlpRequest::document`, new, default `false`), to
avoid serialising large outputs nobody reads.

Typed values need a reference date for relative expressions ("last
quarter"). `NlpRequest::reference_date: Option<&str>` (ISO date, new) is
passed to `ValueOptions::reference_date`; without it relative values are
marked `relative` and left unresolved, as kniv does.

### 5.11 Other `NlpModel` methods

- `supported_tasks()` → `NlpTasks::ALL`.
- `label_maps()` → `Some`, from `kniv.json`'s `labels` (or the synthesised
  manifest): `pos`, `morph`, `lemma`, `dep` → `deprel`, `ner`, `cls`,
  `sentiment`, `srl`, `ent_type`. Entity types and relations requested per
  call are not part of it; they come from the request's schema.
- `calibration()` → `Some`, the release calibration mapped to
  `NlpCalibration` (`rel_offsets` expanded from `rel_offset` over the label
  bank's calibrated relations, `unseen_offset`, `offset`, `rel_top`,
  `span_offset`, `coref_link_bias`, `ent_o_bias`, `entity_coref`).
- `warmup()` → one short `analyse` with linguistic layers and a one-relation
  schema, so `plain`, `dep_rel`, `srl_roles`, `coref_spans`, `label`,
  `marker` (or its split) and `attr` sessions are built and the label cache
  holds the warmup relation.
- `ModelInfo` → `model_id()`, plus two methods added to the trait with
  default bodies (non-breaking): `revision()`, the commit the revision
  resolved to (`None` for a local directory), and `precision()`, the
  precision chain (such as `"q8e,int8,fp16"`). Which file each graph took is
  logged at debug level at load.

### 5.12 Errors

| Situation | Error |
|---|---|
| A graph file the precision chain needs is missing | `OnnxModelNotFound { alias, path }` |
| `kniv.json` or a synthesised manifest fails `check` | `Config` naming the alias and the check |
| `verify_files` hash mismatch | `Config` naming the file |
| Unsupported option for v8, or non-CPU provider | `Config` naming the alias and option |
| `rel_offsets` / `ent_o_bias` override on v8; v8-only override on v1/v7 | `Config` |
| kniv input error, or a wrapper input check | `Inference` |
| Revision not in the cache offline, or a partial cached snapshot | `OnnxDownloadFailure` naming what is missing |
| ORT failure | as other `local/onnx` models |
| Blocking task panicked or was cancelled | `Inference("kniv request failed: …")` |

A request whose caller drops its future (a timeout, a failed sibling in
`try_join_all`) stops at its next graph call: it runs on a forwarding backend
that checks a flag the future's drop guard raises. The concurrency permit is
held by the blocking closure, so it is freed only once the work stops.

kniv's `Error` never crosses the wrapper boundary.

### 5.13 Observability

kniv counts the branches each request took (`Counts`: `window.subword_cut`,
`route`, `verifier.decides`, `verifier.veto`, `trim_articles`,
`drop_proforms.*`, `conversation`). The wrapper emits them as one
`tracing::debug!` event per request with the alias, window count and wall
time. Load emits kniv's `warnings()` at `warn`.

## 6. Public API changes

All additive; no existing signature changes.

- `NlpResult::document: Option<serde_json::Value>`.
- `NlpRequest::document: bool`, `NlpRequest::reference_date: Option<&str>`,
  with builder methods. (`NlpRequest` construction goes through `new` and
  builders; it gains fields the same way it gained `turns` and `schema`.)
- `NlpCalibrationOverrides`: `verifier`, `drop_proforms`, `span_boost`,
  `trim_articles`, `open_facts`.
- `NlpVerifierOverride` (new enum) and `NlpVerifierPatch` (its patch,
  `#[non_exhaustive]` with a builder).
- `ModelInfo::revision()` and `ModelInfo::precision()`, with default bodies.
- `generation` option accepts `"v8"`; new options in §5.6.
- Catalog: `nlp/default` unchanged in this release (O2).

## 7. Hosted and distributed use

uni-xervo runs inside hosted, distributed Forge as well as on desktops.

- **No new process-wide state.** The ORT environment is uni-xervo's (§5.5).
  The label cache is per loaded model. Nothing is written outside the model
  cache.
- **Cache.** Snapshots are keyed by repo and commit in the shared cache, so
  replicas sharing a volume download once. Concurrent first loads on one
  host are serialised by `hf-hub`'s file locks.
- **Memory.** One loaded model holds every graph it has run. Rough sizes at
  the default chain must be measured in phase 3 and recorded in the docs, so
  operators can size workers.
- **Threads.** `max_concurrent × intra_op_num_threads` bounds CPU use per
  model. Defaults are conservative; hosted deployments set both.
- **Determinism.** Same release, precision and platform give the same output
  across replicas. `batch_windows` trades exact equality for throughput and
  is off by default.

## 8. Removing the copy

When kniv publishes the `kniv` crate:

1. Add `kniv = { version = "…", default-features = false, features = ["ort"] }`
   under the ONNX features.
2. Delete `nlp_v8/vendor/`, `scripts/vendor-kniv.sh` and the patch; change
   the wrapper's imports.
3. If kniv has not adopted a way to share the host's ORT environment, carry
   that as an upstream request first; until then the swap waits (§5.5).
4. Optionally use kniv's `hub` feature instead of §5.4, if its cache layout
   fits the shared cache.
5. Run the §10 tests: they must pass unchanged.

No public API change, so this can ship in a patch release.

## 9. Upstream requests

To raise with the kniv team, so the copy can shrink and the swap is clean:

1. A way to pass an existing ORT environment and session builder into
   `kniv-ort` (removes `vendor-kniv.patch`).
2. Overrides on the `PreparedSchema` path (`extract_with`), so callers do not
   need `run_raw_with` plus their own label cache.
3. Run `manifest::check` on synthesised manifests too.
4. A published release date for the `kniv` crate.

## 10. Testing

**Unit (no network)**

- Detection: all four rules, local and Hub listings, v7/v1 regressions, the
  `V7_ONLY_KEYS` change.
- Options: accepted keys, rejected keys per generation, type errors.
- Requests: `tasks` → `linguistic`, every override row in §5.8, both error
  cases.
- Projection: a fixed `Output` JSON fixture (one prose and one conversation
  document, two windows each) → expected `NlpResult`, field by field,
  including the id-to-index conversion and requested-layer filtering.
- Download selection: a listing fixture per revision shape → exact file set.
- The copied kniv unit tests.

**Goldens**

kniv's own goldens are about 17.9 GB of recorded graph calls, all
darwin-arm64, kept outside git. uni-xervo does not copy them. Instead:

- A fixture set under `tests/fixtures/kniv-v8/`, like `kniv-v7/` (which is
  196 KB): for `tiny` and `xlarge-u` at `v8.1.1`, `q8e` and `fp32`, about 20
  documents from kniv's corpus and their `Output` JSON as produced by the
  upstream `kniv` CLI at the vendored commit.
- The test loads each release through the wrapper and compares
  **decisions**: entities by type and span, facts by head, relation, tail,
  polarity and modality, facts as a multiset. Margins within 0.05. On the
  recording platform (darwin-arm64, bundled ORT 1.31) every decision must
  match; elsewhere 0.5% of decisions, at least one, may flip. Missing goldens
  for the default release fail the test.
- Runs in the acceptance suite (network on first run), not in the per-PR
  unit run.

**Acceptance matrix**

New rows in `TESTING.md`'s matrix for Linux, macOS and Windows, CPU:
`tiny` and `xlarge-u`, `v8.1.1`, `q8e` and `fp32`; one `v8.0` row on `tiny`
to keep the synthesised-manifest path covered.

**Concurrency**

A test runs 16 requests on one model through `analyze` with
`max_concurrent = 4` and checks results equal the same requests run one by
one.

## 11. Phasing

0. **Confirm** (no code in the crate):
   - the §4.2 markers on `medium`, `large`, `xlarge-u`;
   - the copied backend builds at `api-31`, and `api-31` builds every other
     provider and passes their tests;
   - the patch for one ORT environment is small enough to keep as a patch;
   - `onig` vs `unstable_wasm` tokenisation gives the same goldens.
1. **Vendor:** script, patch, `VENDORED.md`, NOTICE, the module building
   under both ONNX features, copied unit tests passing, reproducibility check
   in CI.
2. **Wrapper:** detection, download, loading, options, requests, projection,
   `document`, concurrency, errors; unit tests.
3. **Goldens, matrix, docs, release:** fixture set and decision comparison,
   acceptance rows, memory figures, docs page, CHANGELOG ("kniv v8 support,
   through a vendored copy of the kniv runtime, to be replaced by the kniv
   crate"), version bump in every version location.

## 12. Risks

| Risk | Mitigation |
|---|---|
| The copy falls behind kniv (accepted) | the script makes a refresh one command plus the goldens |
| A v8.1.x release needs a newer runtime | goldens pinned to a revision; refresh the copy before moving the pin |
| `api-31` raises the minimum ORT for dynamic builds | release note; fallback patch line (§5.5) |
| The ORT-environment patch grows with upstream changes | upstream request §9.1; the patch must apply cleanly or the script fails |
| Different regex engine in `tokenizers` changes tokens | phase 0 check; goldens |
| Large memory per loaded model in hosted workers | measured and documented in phase 3 |

## 13. Out of scope, noted

- The v7 path runs requests on the async thread. Moving it to the blocking
  pool is a separate fix.
- `NlpResult` remains window-shaped; a document-level view (merged entities)
  is O6.

## 14. Open decisions

- **O1. `document` as JSON** (§5.10). Recommended: JSON, filled on request.
- **O2. Default model.** Keep `nlp/default` on v1 xsmall now; move to a v8
  tier in a later release, after uniko compares outputs on its own
  documents. Recommended.
- **O3. ORT API level.** Raise to `api-31` (§5.5). Recommended, pending
  phase 0.
- **O4. Domain packs.** Follow-up, when a consumer needs one. They need a
  v8.1 base, a second directory per alias and hash checks; the copied core
  already has the merge logic, only `kniv/src/pack.rs` would be added.
- **O5. WebGPU / Metal.** Follow-up with its own matrix rows. Full-precision
  graphs only, per kniv. Never CoreML.
- **O6. Document-level merge.** Expose `kniv_core::merge` as an option that
  adds merged entities and facts to `document`. Follow-up; it is the first
  thing `kniv-tasks` builds on.
- **O7. `speech_acts` scores.** v8 output keeps classification labels, not
  scores, so `confidence` and `scores` are empty for v8. Accept, or ask
  upstream for scores in the output. Recommended: accept and document.

## 15. Accepted deviations

Where the implementation differs from the design above, accepted in review:

- **D1. No `api-31` bump.** `ort` stays at the crate's existing API level.
  The ORT-environment patch drops `with_auto_device` and sets the CPU
  provider explicitly (the §5.5 fallback), so nothing needed the newer level.
  The goldens were recorded with ONNX Runtime 1.31 (`ort` 2.0.0-rc.15, which
  `provider-onnx` bundles); `provider-onnx-dynamic` with an older ORT is
  untested, as the release notes say.
- **D2. Projection from per-window output.** §5.9 maps the assembled
  `Output`; the projection reads kniv's per-window `RawWindow`s instead. Its
  indices are already window-local (no id conversion), and it carries every
  word and entity, a conversation's speakers included, which have no mention
  in the assembled output. `document`, when asked for, is still the assembled
  `Output`.
- **D3. Vendor check not in CI.** `scripts/vendor-kniv.sh --check` needs a
  kniv checkout at the vendored commit, which CI does not have. It is run
  by hand on every refresh and before a release.
- **D4. Offline loading.** §5.4 had the listing as the only way to resolve a
  revision. The implementation follows upstream kniv's `hub.rs`: it records
  `refs/<revision>` and a completion marker after a download, honours
  `HF_HUB_OFFLINE`, skips the listing for a commit whose marker is complete,
  falls back to the cache on transient listing failures (tried once, without
  hf-hub's retries, when a complete snapshot is there), decides v8 from the
  cached snapshot, and refuses a partial one naming what is missing.

## 16. References

- `milliondreams/Kniv` at the vendored commit: `README.md`,
  `docs/migration.md` §2, `docs/output.md`, `docs/values.md`,
  `docs/merge.md`, `docs/packs.md`, `schemas/kniv-contract-2.json`,
  `schemas/kniv-output-1.0.json`, `conformance/README.md`.
- kniv code: `kniv-core/src/{pipeline/mod.rs, pipeline/run.rs, plan.rs,
  relations.rs, entities.rs, verifier.rs, assemble.rs, output.rs, v81.rs,
  manifest/}`, `kniv-ort/src/lib.rs`, `kniv/src/{model.rs, release.rs,
  hub.rs}`.
- uni-xervo: `src/traits/nlp.rs`, `src/provider/local_onnx.rs`,
  `src/provider/local_onnx/nlp_v7.rs`, `src/provider/onnx_ep.rs`,
  `src/options_validation.rs`, `TESTING.md`,
  `tests/fixtures/kniv-v7/README.md`.
- Hugging Face: `dragonscale-ai/kniv-v8-*-en`, tags `v8.0`, `v8.1`,
  `v8.1.1`.
