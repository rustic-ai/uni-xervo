// SPDX-License-Identifier: Apache-2.0
// Copyright 2024-2026 Dragonscale Team

//! kniv v8 structured NLP for `local/onnx`.
//!
//! Runs the kniv v8 releases (`dragonscale-ai/kniv-v8-{tiny,small,medium,
//! large,xlarge-u,xlarge-d}-en`, revisions `v8.0`, `v8.1`, `v8.1.1` and
//! `main`) behind [`NlpModel`]. The v1 cascade ([`super::nlp`]) and v7
//! ([`super::nlp_v7`]) keep their own paths.
//!
//! The runtime is kniv's own, vendored under [`vendor`] by
//! `scripts/vendor-kniv.sh` until kniv is published; this module is the thin
//! layer around it:
//!
//! | module | does |
//! |---|---|
//! | [`fetch`] | picks and downloads the release's files |
//! | [`request`] | [`NlpRequest`] to a kniv request and overrides |
//! | [`project`] | kniv's windows to [`NlpResult`] |
//!
//! No vendored type appears in a public signature or error.
//!
//! # Execution
//!
//! Requests run on the blocking pool, at most `max_concurrent` at a time per
//! loaded model. A request whose caller goes away (a timeout, a failed
//! sibling) stops at its next graph call, and its slot is free only once it
//! has stopped ([`cancel`]). Each takes a copy of the model's label-embedding cache (the
//! tensors are shared, not copied), runs without any model-wide lock, and
//! merges what it added back. Graph sessions are per graph behind their own
//! lock, so two requests overlap on different graphs but not on one.

mod cancel;
mod fetch;
mod project;
mod request;
#[rustfmt::skip]
pub(super) mod vendor;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};

use crate::api::ModelAliasSpec;
use crate::error::{Result, RuntimeError};
#[cfg(feature = "provider-onnx-dynamic")]
use crate::provider::onnx_ep::preflight_ort_dylib;
use crate::provider::onnx_ep::{OnnxExecutionProvider, SessionConfig};
use crate::traits::{
    LabelSpec, NlpCalibration, NlpLabelMaps, NlpLimits, NlpModel, NlpRequest, NlpResult, NlpTasks,
    NlpVerifierScope, NlpVerifierSettings, NlpVerifierSpeakers,
};
use ort::session::builder::GraphOptimizationLevel;

use vendor::core::manifest::{DropProforms, EntityCoref, Manifest, SpeakerMode, VerifierScope};
use vendor::core::output::{OffsetUnit, RawWindow};
use vendor::core::pipeline::run::{Request, Session};
use vendor::core::schema::LabelCache;
use vendor::core::settings::{Overrides, Settings};
use vendor::core::values::{ValueOptions, ValueTypes};
use vendor::core::window::{Input, windows};
use vendor::kniv::{DEFAULT_VARIANT, Kniv, Options, OutputOptions};
use vendor::ort::Host;

/// Option keys only the v1 cascade reads.
const V1_ONLY_KEYS: [&str; 3] = ["onnx_path", "label_maps_path", "max_seq_len"];
/// Option keys only v7 reads (`variant` is shared with v8).
const V7_ONLY_KEYS: [&str; 2] = ["calibration_path", "label_bank_path"];
/// Requests per loaded model at once, when `max_concurrent` is unset: the
/// CPU count, capped here.
const MAX_CONCURRENT_CAP: usize = 4;
/// Label-embedding cache entries, as kniv's own default.
const LABEL_CACHE_ENTRIES: usize = vendor::core::schema::LABEL_CACHE_CAPACITY;

/// Entry point from [`LocalOnnxProvider::load`](super::LocalOnnxProvider::load)
/// for a v8 release.
pub(super) async fn load_nlp_v8(spec: &ModelAliasSpec) -> Result<Arc<dyn NlpModel>> {
    Ok(Arc::new(KnivV8Model::load(spec).await?) as Arc<dyn NlpModel>)
}

/// A local release directory, if `model_id` names one (as for v7).
fn local_release_dir(model_id: &str) -> Option<PathBuf> {
    let path = PathBuf::from(model_id);
    path.is_dir().then_some(path)
}

/// Whether `spec` names a kniv v8 release, by its files alone (§5.3, rules
/// 2 and 3): `kniv.json` at the root, or the `kniv_v8` Python package.
///
/// For a repository this reads the revision's file listing (one API
/// request, cached for the process), or the cached snapshot when the Hub is
/// unreachable or `HF_HUB_OFFLINE` is set ([`fetch`]). A listing that can be
/// neither fetched nor read from the cache is an error: a network failure
/// never decides that a release is v7 or v1.
pub(super) async fn is_v8_release(spec: &ModelAliasSpec) -> Result<bool> {
    if let Some(dir) = local_release_dir(&spec.model_id) {
        return Ok(fetch::is_v8_dir(&dir));
    }
    Ok(fetch::listing(spec).await?.is_v8())
}

/// The v8 marker `spec`'s release carries, if any, for the v7 loader to
/// refuse it: a v8.0 release ships a v7-shaped `onnx/onnx_meta.json` and
/// every v7 graph name, so the v7 loader could otherwise load one.
///
/// A local directory is checked on disk. A repo is answered by this
/// process's listing when detection fetched one, else by asking for the two
/// marker files (a missing file is a cheap, cached 404). A marker that
/// cannot be fetched counts as absent: the v7 loader then reports its own
/// download errors.
pub(super) async fn v8_marker(spec: &ModelAliasSpec) -> Option<&'static str> {
    let present = |dir: &Path| {
        [fetch::V8_PACKAGE, fetch::MANIFEST]
            .into_iter()
            .find(|m| dir.join(m).is_file())
    };
    if let Some(dir) = local_release_dir(&spec.model_id) {
        return present(&dir);
    }
    if let Some(listing) = fetch::known_listing(spec) {
        return match &listing.snapshot {
            Some(dir) => present(dir),
            None => [fetch::V8_PACKAGE, fetch::MANIFEST]
                .into_iter()
                .find(|m| listing.files.contains(*m)),
        };
    }
    let dir = fetch::cache_dir(spec);
    let repo = crate::hf::HfModelRepo::open(&dir, &spec.model_id, spec.revision.as_deref()).ok()?;
    for m in [fetch::V8_PACKAGE, fetch::MANIFEST] {
        match repo.get(m).await {
            Ok(_) => return Some(m),
            Err(e) => debug!(alias = %spec.alias, file = m, cause = %e, "no kniv v8 marker"),
        }
    }
    None
}

/// The options a v8 alias reads, checked.
#[derive(Debug, Clone)]
struct V8Options {
    variant: String,
    threads: Option<usize>,
    batch: bool,
    verify: bool,
    max_concurrent: usize,
    label_cache_entries: usize,
    session: SessionConfig,
}

impl V8Options {
    fn from_spec(spec: &ModelAliasSpec) -> Result<Self> {
        let opts = &spec.options;
        for key in V1_ONLY_KEYS {
            if opts.get(key).is_some() {
                return Err(RuntimeError::Config(format!(
                    "Option '{key}' does not apply to the kniv v8 model '{}' on alias '{}'; it is \
                     a kniv v1 cascade option. If this repo is a v1 cascade release, pin it with \
                     the option \"generation\": \"v1\"",
                    spec.model_id, spec.alias
                )));
            }
        }
        for key in V7_ONLY_KEYS {
            if opts.get(key).is_some() {
                return Err(RuntimeError::Config(format!(
                    "Option '{key}' does not apply to the kniv v8 model '{}' on alias '{}'; v8 \
                     reads its calibration and label bank from the release itself",
                    spec.model_id, spec.alias
                )));
            }
        }
        let session = SessionConfig::from_options(opts, GraphOptimizationLevel::All)?;
        if let Some(eps) = &session.execution_providers
            && let Some(other) = eps.iter().find(|ep| **ep != OnnxExecutionProvider::Cpu)
        {
            return Err(RuntimeError::Config(format!(
                "Option 'execution_providers' for alias '{}' names '{}'; kniv v8 runs on the CPU \
                 only (accelerators were slower and changed facts)",
                spec.alias,
                other.as_str()
            )));
        }
        let positive = |key: &str| -> Result<Option<usize>> {
            match opts.get(key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .filter(|n| *n > 0)
                    .and_then(|n| usize::try_from(n).ok())
                    .map(Some)
                    .ok_or_else(|| {
                        RuntimeError::Config(format!(
                            "Option '{key}' for alias '{}' must be a positive integer",
                            spec.alias
                        ))
                    }),
            }
        };
        let flag = |key: &str| -> Result<bool> {
            match opts.get(key) {
                None => Ok(false),
                Some(v) => v.as_bool().ok_or_else(|| {
                    RuntimeError::Config(format!(
                        "Option '{key}' for alias '{}' must be a boolean",
                        spec.alias
                    ))
                }),
            }
        };
        let variant = match opts.get("variant") {
            None => DEFAULT_VARIANT.to_string(),
            Some(Value::String(v)) if !v.trim().is_empty() => v.trim().to_string(),
            Some(_) => {
                return Err(RuntimeError::Config(format!(
                    "Option 'variant' for alias '{}' must be a precision or a comma-separated \
                     chain of them, such as \"q8e,int8,fp16\" or \"fp32\"",
                    spec.alias
                )));
            }
        };
        if let Some(n) = session.inter_threads {
            warn!(
                alias = %spec.alias,
                inter_op_num_threads = n,
                "Option 'inter_op_num_threads' is ignored for kniv v8: its graphs run with one \
                 inter-op thread, as its goldens were recorded"
            );
        }
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        Ok(Self {
            variant,
            threads: session.intra_threads,
            batch: flag("batch_windows")?,
            verify: flag("verify_files")?,
            max_concurrent: positive("max_concurrent")?.unwrap_or(cpus.min(MAX_CONCURRENT_CAP)),
            label_cache_entries: positive("label_cache_entries")?.unwrap_or(LABEL_CACHE_ENTRIES),
            session,
        })
    }
}

/// A loaded kniv v8 release.
struct KnivV8Model {
    inner: Arc<Inner>,
    permits: Arc<Semaphore>,
    labels: NlpLabelMaps,
    calibration: NlpCalibration,
    known_relations: Vec<LabelSpec>,
    limits: NlpLimits,
    model_id: String,
    /// The commit the revision resolved to; `None` for a local directory.
    revision: Option<String>,
    /// The precision chain the graphs were chosen with.
    precision: String,
}

/// What a request on the blocking pool needs.
struct Inner {
    kniv: Kniv,
    alias: String,
    /// The label-embedding and relation-matrix caches every request starts
    /// from and merges back into.
    cache: Mutex<Session>,
    cache_entries: usize,
}

/// One request, owned, ready for the blocking pool.
struct Job {
    request: Request,
    overrides: Overrides,
    tasks: NlpTasks,
    document: bool,
    reference_date: Option<String>,
}

impl KnivV8Model {
    async fn load(spec: &ModelAliasSpec) -> Result<Self> {
        let options = V8Options::from_spec(spec)?;
        #[cfg(feature = "provider-onnx-dynamic")]
        preflight_ort_dylib(&spec.alias, "local/onnx")?;

        let (dir, revision, name) = match local_release_dir(&spec.model_id) {
            Some(dir) => (dir, None, None),
            None => {
                let (dir, commit) = fetch::download(spec, &options.variant).await?;
                let name = spec.model_id.rsplit('/').next().map(str::to_string);
                (dir, Some(commit), name)
            }
        };

        // A v8.0 release has no kniv.json: its manifest is synthesised and
        // names no hashes, so there is nothing to verify.
        let nothing_to_verify = options.verify && !dir.join(fetch::MANIFEST).is_file();
        if nothing_to_verify {
            warn!(
                alias = %spec.alias,
                model_id = %spec.model_id,
                "Option 'verify_files' checks nothing on this kniv v8 release: it has no \
                 kniv.json (v8.0) to hold file hashes; v8.1 and later releases are verified"
            );
        }
        let verify = options.verify && !nothing_to_verify;
        let kniv_options = Options {
            variant: options.variant.clone(),
            threads: options.threads,
            verify,
            name,
            batch: options.batch,
            host: Host {
                alias: spec.alias.clone(),
                session: options.session.clone(),
            },
            ..Options::default()
        };
        let alias = spec.alias.clone();
        let load_dir = dir.clone();
        // Reading the release (and hashing it, with `verify_files`) is file
        // I/O and CPU work: off the async workers.
        let kniv = tokio::task::spawn_blocking(move || Kniv::from_dir(&load_dir, &kniv_options))
            .await
            .map_err(|e| RuntimeError::Load(format!("kniv v8 load failed: {e}")))?
            .map_err(|e| load_error(&alias, &dir, e))?;

        let manifest = kniv.manifest();
        check_synthesised(manifest, &spec.alias)?;
        check_graph_files(manifest, &dir, &options.variant, &spec.alias)?;
        for warning in kniv.warnings() {
            warn!(alias = %spec.alias, "{warning}");
        }

        for name in manifest.graphs.keys() {
            if let Some(file) = manifest
                .graph_files(name, &options.variant)
                .and_then(<[String]>::first)
            {
                debug!(alias = %spec.alias, graph = %name, file = %file, "kniv v8 graph file");
            }
        }

        let calibrated = read_calibrated(&dir)?;
        let calibration = calibration(manifest, &calibrated);
        let labels = label_maps(manifest);
        let known_relations = kniv
            .relations()
            .iter()
            .map(|l| LabelSpec {
                name: l.name.clone(),
                description: l.description.clone(),
            })
            .collect();
        let limits = NlpLimits {
            max_input_bytes: manifest.limits.max_input_bytes,
            max_relations: usize::try_from(manifest.limits.max_relations).unwrap_or(usize::MAX),
        };
        info!(
            alias = %spec.alias,
            model_id = %spec.model_id,
            release = %manifest.model.name,
            version = %manifest.model.version,
            revision = revision.as_deref().unwrap_or("local"),
            precision = %options.variant,
            max_concurrent = options.max_concurrent,
            "Loaded kniv v8 NLP model"
        );

        Ok(Self {
            inner: Arc::new(Inner {
                kniv,
                alias: spec.alias.clone(),
                cache: Mutex::new(Session {
                    labels: LabelCache::with_capacity(options.label_cache_entries),
                    ..Session::default()
                }),
                cache_entries: options.label_cache_entries,
            }),
            permits: Arc::new(Semaphore::new(options.max_concurrent)),
            labels,
            calibration,
            known_relations,
            limits,
            model_id: spec.model_id.clone(),
            revision,
            precision: options.variant,
        })
    }

    fn job(&self, request: &NlpRequest<'_>) -> Result<Job> {
        check_reference_date(request.reference_date)?;
        Ok(Job {
            request: request::build(request, &self.inner.kniv.manifest().limits)?,
            overrides: request::overrides(request.calibration, &self.inner.alias)?,
            tasks: request.tasks,
            document: request.document,
            reference_date: request.reference_date.map(str::to_string),
        })
    }

    async fn run(&self, job: Job) -> Result<NlpResult> {
        let inner = Arc::clone(&self.inner);
        cancel::run_blocking(&self.permits, move |cancelled| inner.run(job, cancelled)).await
    }
}

impl Inner {
    /// Run one request to its projected result.
    ///
    /// Graphs run on the model's backend until `cancelled` is raised; after
    /// that the next graph call fails and the request ends there.
    fn run(&self, job: Job, cancelled: &AtomicBool) -> Result<NlpResult> {
        let started = Instant::now();
        let mut session = match self.cache.lock() {
            Ok(shared) => shared.clone(),
            Err(_) => Session::default(),
        };
        let backend = cancel::Cancellable {
            inner: self.kniv.backend(),
            cancelled,
        };
        let (raw, counts) = self
            .kniv
            .run_raw_on(&backend, &job.request, &job.overrides, &mut session)
            .map_err(|e| run_error(&self.alias, e))?;
        self.merge_cache(&session);

        let input = match &job.request.turns {
            Some(turns) => Input::Turns(turns),
            None => Input::Text(&job.request.text),
        };
        let ws = windows(input);
        if ws.windows.len() != raw.len() {
            return Err(RuntimeError::InferenceError(format!(
                "kniv returned {} windows for {} in the input (alias '{}')",
                raw.len(),
                ws.windows.len(),
                self.alias
            )));
        }
        let mut result = project::project(input, &ws, &raw, job.tasks);
        if job.document {
            result.document = Some(self.document(&job, raw)?);
        }
        debug!(
            alias = %self.alias,
            windows = ws.windows.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            counts = ?counts.0,
            "kniv v8 request"
        );
        Ok(result)
    }

    /// kniv's assembled output (schema 1.0) as JSON, with typed values.
    fn document(&self, job: &Job, raw: Vec<RawWindow>) -> Result<Value> {
        let options = OutputOptions {
            unit: OffsetUnit::Utf8,
            keep_raw: false,
            doc_id: None,
            values: ValueOptions {
                values: ValueTypes::All(true),
                reference_date: job.reference_date.clone(),
            },
        };
        let output = self
            .kniv
            .assemble(&job.request, raw, &options)
            .map_err(|e| run_error(&self.alias, e))?;
        serde_json::to_value(output).map_err(|e| {
            RuntimeError::InferenceError(format!("kniv output could not be serialised: {e}"))
        })
    }

    /// Merge what a request added to its caches into the shared ones. Both
    /// clear whole when full, as kniv's do: caches change which graph calls
    /// are made, never the output.
    fn merge_cache(&self, session: &Session) {
        let Ok(mut shared) = self.cache.lock() else {
            return;
        };
        shared.labels.absorb(&session.labels);
        for (texts, matrix) in &session.matrices {
            if shared.matrices.contains_key(texts) {
                continue;
            }
            if shared.matrices.len() >= self.cache_entries {
                shared.matrices.clear();
            }
            shared.matrices.insert(texts.clone(), Arc::clone(matrix));
        }
    }
}

/// A request's `reference_date` must be an ISO date (`2026-12-20`), as
/// kniv's typed values read it. Checked whether or not the document is
/// asked for, so a bad date fails before any inference.
fn check_reference_date(date: Option<&str>) -> Result<()> {
    match date {
        Some(d) if vendor::core::values::parse_iso(d).is_none() => {
            Err(RuntimeError::InferenceError(format!(
                "invalid input: reference_date '{d}' is not an ISO date (YYYY-MM-DD)"
            )))
        }
        _ => Ok(()),
    }
}

/// A kniv error from a request.
fn run_error(alias: &str, e: vendor::core::Error) -> RuntimeError {
    match e {
        vendor::core::Error::Backend { graph, message } => RuntimeError::OnnxInvocationFailure {
            alias: alias.to_string(),
            cause: format!("graph `{graph}` failed: {message}"),
        },
        other => RuntimeError::InferenceError(other.to_string()),
    }
}

/// A kniv error from loading the release in `dir`.
fn load_error(alias: &str, dir: &Path, e: vendor::core::Error) -> RuntimeError {
    match e {
        vendor::core::Error::Manifest(message) => RuntimeError::Config(format!(
            "kniv v8 release at '{}' on alias '{alias}' fails its manifest check: {message}",
            dir.display()
        )),
        other => RuntimeError::OnnxLoadFailure {
            alias: alias.to_string(),
            path: dir.to_path_buf(),
            cause: other.to_string(),
        },
    }
}

/// kniv checks a `kniv.json` against the runtime but not a manifest it
/// synthesised for a v8.0 release; check that one too. A release with no
/// readable version (no `kniv_v8/__init__.py`) is checked as v8.0 and
/// reports its version as unknown.
fn check_synthesised(manifest: &Manifest, alias: &str) -> Result<()> {
    if manifest.synthesised_from.is_none() {
        return Ok(());
    }
    let mut checked = manifest.clone();
    if checked.model.version == "unknown" {
        warn!(alias = %alias, "The kniv v8 release names no version; it is checked as v8.0");
        checked.model.version = "8.0".to_string();
    }
    let warnings = vendor::core::manifest::check(&checked, vendor::core::manifest::RUNTIME_VERSION)
        .map_err(|e| {
            RuntimeError::Config(format!(
                "kniv v8 release '{}' on alias '{alias}' fails the manifest check: {e}",
                manifest.model.name
            ))
        })?;
    for w in warnings {
        warn!(alias = %alias, warning = ?w, "kniv manifest check");
    }
    Ok(())
}

/// Every graph's file at the precision `variant` must be in `dir`: graphs
/// load on first use, so a missing one would otherwise fail mid-request.
fn check_graph_files(manifest: &Manifest, dir: &Path, variant: &str, alias: &str) -> Result<()> {
    for name in manifest.graphs.keys() {
        let Some(file) = manifest
            .graph_files(name, variant)
            .and_then(<[String]>::first)
        else {
            continue;
        };
        let path = dir.join(file);
        if !path.is_file() {
            return Err(RuntimeError::OnnxModelNotFound {
                alias: alias.to_string(),
                path,
            });
        }
    }
    Ok(())
}

/// The label bank's relations marked `calibrated`.
fn read_calibrated(dir: &Path) -> Result<Vec<String>> {
    let path = dir.join("label_bank.json");
    let bytes = match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(RuntimeError::Load(format!(
                "Could not read '{}': {e}",
                path.display()
            )));
        }
    };
    vendor::core::model::label_bank(bytes.as_deref())
        .map(|(_, calibrated)| calibrated)
        .map_err(|e| RuntimeError::Config(format!("{}: {e}", path.display())))
}

/// The release calibration as [`NlpCalibration`] (§5.11): kniv's own
/// resolution, `rel_offset` expanded over the calibrated relations.
fn calibration(manifest: &Manifest, calibrated: &[String]) -> NlpCalibration {
    let s = Settings::new(manifest, calibrated);
    let rel_offsets: HashMap<String, f32> = s
        .rel_offsets
        .iter()
        .map(|(k, v)| (k.clone(), *v as f32))
        .collect();
    NlpCalibration {
        rel_offsets,
        unseen_offset: s.unseen_offset as f32,
        offset: s.zs_offset as f32,
        rel_top: s.top as usize,
        span_offset: s.span_offset as f32,
        coref_link_bias: s.coref_bias as f32,
        ent_o_bias: s.ent_o_bias as f32,
        entity_coref: match s.entity_coref {
            EntityCoref::All => "all",
            EntityCoref::Compatible => "compatible",
            EntityCoref::None => "none",
        }
        .to_string(),
        verifier: s.verifier().map(|v| NlpVerifierSettings {
            threshold: v.threshold as f32,
            floor: v.floor as f32,
            veto: v.veto as f32,
            open_threshold: v.open_threshold as f32,
            speakers: match v.speakers {
                SpeakerMode::Margin => NlpVerifierSpeakers::Margin,
                SpeakerMode::Verifier => NlpVerifierSpeakers::Verifier,
            },
            scope: match v.scope {
                VerifierScope::Trained => NlpVerifierScope::Trained,
                VerifierScope::Conversation => NlpVerifierScope::Conversation,
                VerifierScope::All => NlpVerifierScope::All,
            },
        }),
        // the names the per-request override takes
        drop_proforms: Some(
            match s.drop_proforms {
                DropProforms::Off => "off",
                DropProforms::All => "all",
                DropProforms::Spatial => "spatial",
            }
            .to_string(),
        ),
        span_boost: s.span_boost.map(|b| b as f32),
        trim_articles: Some(s.trim_articles),
    }
}

/// The release's label vocabularies (§5.11).
fn label_maps(manifest: &Manifest) -> NlpLabelMaps {
    let l = &manifest.labels;
    NlpLabelMaps {
        pos: l.pos.clone(),
        ner: l.ner.clone(),
        deprel: l.dep.clone(),
        srl: l.srl.clone(),
        cls: l.cls.clone(),
        morph: l.morph.clone(),
        lemma: l.lemma.clone(),
        sentiment: l.sentiment.clone(),
        ent_type: l.ent_type.clone(),
    }
}

impl crate::traits::ModelInfo for KnivV8Model {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Always `["cpu"]`: kniv v8 runs on the CPU provider only.
    fn active_execution_providers(&self) -> Vec<String> {
        vec![OnnxExecutionProvider::Cpu.as_str().to_string()]
    }

    /// The commit the alias's revision resolved to (`None` for a local
    /// release directory).
    fn revision(&self) -> Option<String> {
        self.revision.clone()
    }

    /// The precision chain, such as `"q8e,int8,fp16"`; which file each graph
    /// took is logged at debug level when the model loads.
    fn precision(&self) -> Option<String> {
        Some(self.precision.clone())
    }
}

#[async_trait]
impl NlpModel for KnivV8Model {
    async fn analyze(&self, requests: Vec<NlpRequest<'_>>) -> Result<Vec<NlpResult>> {
        // Requests are checked and made owned first, so a bad one fails the
        // call before any work starts; then they run concurrently up to the
        // permit count, and results keep input order.
        let jobs = requests
            .iter()
            .map(|r| self.job(r))
            .collect::<Result<Vec<_>>>()?;
        futures::future::try_join_all(jobs.into_iter().map(|job| self.run(job))).await
    }

    fn supported_tasks(&self) -> NlpTasks {
        NlpTasks::ALL
    }

    fn label_maps(&self) -> Option<&NlpLabelMaps> {
        Some(&self.labels)
    }

    fn calibration(&self) -> Option<&NlpCalibration> {
        Some(&self.calibration)
    }

    fn known_relations(&self) -> &[LabelSpec] {
        &self.known_relations
    }

    fn limits(&self) -> Option<&NlpLimits> {
        Some(&self.limits)
    }

    async fn warmup(&self) -> Result<()> {
        // One short pass with every layer and a one-relation schema builds
        // the sessions most requests use and caches the relation's label
        // embedding.
        let schema = crate::traits::ExtractionSchema {
            relations: vec![crate::traits::LabelSpec::described(
                "born in",
                "the place where the head was born",
            )],
            ..Default::default()
        };
        let request = NlpRequest::new("Ada Lovelace was born in London in 1815.", NlpTasks::ALL)
            .with_schema(&schema);
        self.analyze(vec![request]).await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn spec(model_id: &str, options: Value) -> ModelAliasSpec {
        ModelAliasSpec {
            alias: "nlp/v8".to_string(),
            task: crate::api::ModelTask::Nlp,
            provider_id: "local/onnx".to_string(),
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

    /// Which file each graph loads at `variant`.
    fn chosen_files(manifest: &Manifest, variant: &str) -> BTreeMap<String, String> {
        manifest
            .graphs
            .keys()
            .filter_map(|g| {
                manifest
                    .graph_files(g, variant)
                    .and_then(<[String]>::first)
                    .map(|f| (g.clone(), f.clone()))
            })
            .collect()
    }

    #[test]
    fn defaults() {
        let o = V8Options::from_spec(&spec("x/y", serde_json::json!({}))).unwrap();
        assert_eq!(o.variant, "q8e,int8,fp16");
        assert!(!o.batch && !o.verify);
        assert!((1..=MAX_CONCURRENT_CAP).contains(&o.max_concurrent));
        assert_eq!(o.label_cache_entries, 256);
        assert_eq!(o.threads, None);
        assert_eq!(o.session.optimization_level, GraphOptimizationLevel::All);
    }

    #[test]
    fn accepted_options() {
        let o = V8Options::from_spec(&spec(
            "x/y",
            serde_json::json!({
                "generation": "v8",
                "variant": "fp32",
                "intra_op_num_threads": 2,
                "batch_windows": true,
                "verify_files": true,
                "max_concurrent": 3,
                "label_cache_entries": 16,
                "execution_providers": ["cpu"],
                "cache_dir": "/tmp/x"
            }),
        ))
        .unwrap();
        assert_eq!(o.variant, "fp32");
        assert_eq!(o.threads, Some(2));
        assert!(o.batch && o.verify);
        assert_eq!(o.max_concurrent, 3);
        assert_eq!(o.label_cache_entries, 16);
    }

    #[test]
    fn rejected_options_name_the_alias_and_the_key() {
        for (key, value) in [
            ("onnx_path", Value::from("x.onnx")),
            ("label_maps_path", Value::from("x.json")),
            ("max_seq_len", Value::from(128)),
            ("calibration_path", Value::from("c.json")),
            ("label_bank_path", Value::from("b.json")),
            ("execution_providers", serde_json::json!(["coreml", "cpu"])),
            ("max_concurrent", Value::from(0)),
            ("label_cache_entries", Value::from("many")),
            ("batch_windows", Value::from("yes")),
            ("verify_files", Value::from(1)),
            ("variant", Value::from("")),
        ] {
            let err = match V8Options::from_spec(&spec("x/y", serde_json::json!({ key: value }))) {
                Ok(_) => panic!("{key} accepted"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("nlp/v8"), "{key}: {err}");
            assert!(err.contains(key), "{key}: {err}");
        }
    }

    /// The manifest of `dragonscale-ai/kniv-v8-tiny-en` at `v8.1.1`.
    fn tiny_manifest() -> Manifest {
        let bytes = include_bytes!("../../../tests/fixtures/kniv-v8/tiny-v8.1.1/kniv.json");
        vendor::core::model::parse_manifest(bytes).expect("kniv.json parses and checks")
    }

    #[test]
    fn manifest_maps_onto_labels_and_calibration() {
        let m = tiny_manifest();
        let labels = label_maps(&m);
        assert_eq!(labels.deprel, m.labels.dep);
        assert!(!labels.pos.is_empty() && !labels.srl.is_empty());
        let c = calibration(&m, &["employer".to_string()]);
        assert_eq!(c.rel_top, m.calibration.rel_top as usize);
        assert_eq!(c.unseen_offset, m.calibration.unseen_offset as f32);
        assert_eq!(c.offset, m.calibration.offset as f32);
        let expected = m
            .calibration
            .rel_offsets
            .get("employer")
            .copied()
            .or(m.calibration.rel_offset);
        assert_eq!(
            c.rel_offsets.get("employer").copied(),
            expected.map(|o| o as f32)
        );
        assert!(["all", "compatible", "none"].contains(&c.entity_coref.as_str()));

        // the settings a request can override are read back as kniv
        // resolves them
        let s = Settings::new(&m, &["employer".to_string()]);
        match (s.verifier(), &c.verifier) {
            (Some(v), Some(cv)) => {
                assert_eq!(cv.threshold, v.threshold as f32);
                assert_eq!(cv.floor, v.floor as f32);
                assert_eq!(cv.veto, v.veto as f32);
                assert_eq!(cv.open_threshold, v.open_threshold as f32);
            }
            (None, None) => {}
            (v, cv) => panic!("verifier {v:?} read back as {cv:?}"),
        }
        assert!(
            ["off", "all", "spatial"].contains(&c.drop_proforms.as_deref().unwrap()),
            "{:?}",
            c.drop_proforms
        );
        assert_eq!(c.span_boost, s.span_boost.map(|b| b as f32));
        assert_eq!(c.trim_articles, Some(s.trim_articles));
    }

    #[test]
    fn manifest_selects_one_file_set_per_graph() {
        let m = tiny_manifest();
        let q8e = chosen_files(&m, "q8e,int8,fp16");
        assert_eq!(q8e["plain"], "onnx/plain-q8e.onnx");
        assert_eq!(q8e["marker_encoder"], "onnx/marker_encoder-q8e.onnx");
        let fp32 = chosen_files(&m, "fp32");
        assert!(fp32.values().all(|f| !f.contains('-')), "{fp32:?}");

        // the download takes the manifest's files, sidecars included
        let listing: std::collections::BTreeSet<String> = m.files.keys().cloned().collect();
        let files =
            fetch::graph_files(&fetch::GraphSource::Manifest(&m), "q8e,int8,fp16", &listing)
                .unwrap();
        assert!(files.contains("onnx/plain-q8e.onnx"));
        assert!(files.contains("onnx/plain-q8e.onnx.data"));
        assert!(!files.contains("onnx/plain.onnx"));
        assert_eq!(
            files.iter().filter(|f| f.ends_with(".onnx")).count(),
            m.graphs.len()
        );
    }

    #[test]
    fn a_missing_graph_file_is_named_at_load() {
        let m = tiny_manifest();
        let dir = tempfile::tempdir().unwrap();
        let err = check_graph_files(&m, dir.path(), "q8e,int8,fp16", "nlp/v8").unwrap_err();
        assert!(
            matches!(err, RuntimeError::OnnxModelNotFound { ref alias, .. } if alias == "nlp/v8"),
            "{err}"
        );
    }

    #[test]
    fn a_synthesised_manifest_is_checked_and_an_unknown_version_is_not_an_error() {
        let mut m = tiny_manifest();
        assert!(
            check_synthesised(&m, "nlp/v8").is_ok(),
            "kniv.json: kniv checked it"
        );
        m.synthesised_from = Some("v8.0".into());
        m.model.version = "unknown".into();
        assert!(check_synthesised(&m, "nlp/v8").is_ok());
        m.model.version = "6.0".into();
        let err = check_synthesised(&m, "nlp/v8").unwrap_err();
        assert!(
            matches!(err, RuntimeError::Config(ref s) if s.contains("nlp/v8")),
            "{err}"
        );
    }

    #[test]
    fn reference_dates_are_iso_dates() {
        assert!(check_reference_date(None).is_ok());
        assert!(check_reference_date(Some("2026-12-20")).is_ok());
        assert!(check_reference_date(Some("2024-02-29")).is_ok());
        for bad in [
            "2026-13-01",
            "2025-02-29",
            "20 Dec 2026",
            "",
            "2026-12-20T00:00",
        ] {
            let err = check_reference_date(Some(bad)).unwrap_err();
            assert!(
                matches!(err, RuntimeError::InferenceError(ref m) if m.contains("reference_date")),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn kniv_errors_map_onto_this_crates() {
        let e = run_error(
            "nlp/v8",
            vendor::core::Error::Backend {
                graph: "plain".into(),
                message: "boom".into(),
            },
        );
        assert!(
            matches!(e, RuntimeError::OnnxInvocationFailure { .. }),
            "{e}"
        );
        let e = run_error("nlp/v8", vendor::core::Error::Input("bad".into()));
        assert!(matches!(e, RuntimeError::InferenceError(ref m) if m.contains("bad")));
        let e = load_error(
            "nlp/v8",
            Path::new("/r"),
            vendor::core::Error::Manifest("kniv.json: SHA-256 does not match".into()),
        );
        assert!(
            matches!(e, RuntimeError::Config(ref m) if m.contains("SHA-256")),
            "{e}"
        );
    }

    #[tokio::test]
    async fn a_local_directory_is_detected_by_its_files() {
        let dir = tempfile::tempdir().unwrap();
        let s = spec(&dir.path().display().to_string(), serde_json::json!({}));
        assert!(!is_v8_release(&s).await.unwrap());
        std::fs::write(dir.path().join("kniv.json"), "{}").unwrap();
        assert!(is_v8_release(&s).await.unwrap());
    }

    #[tokio::test]
    async fn loading_a_directory_without_a_release_fails_with_a_load_error() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("kniv_v8")).unwrap();
        std::fs::write(
            dir.path().join("kniv_v8/__init__.py"),
            "__version__ = '8.0.1'\n",
        )
        .unwrap();
        let s = spec(&dir.path().display().to_string(), serde_json::json!({}));
        let err = match KnivV8Model::load(&s).await {
            Ok(_) => panic!("an empty release loaded"),
            Err(e) => e,
        };
        assert!(
            matches!(
                err,
                RuntimeError::OnnxLoadFailure { .. } | RuntimeError::Config(_)
            ),
            "{err}"
        );
    }
}
