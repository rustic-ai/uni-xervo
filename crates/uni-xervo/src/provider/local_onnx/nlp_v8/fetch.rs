// SPDX-License-Identifier: Apache-2.0
// Copyright 2024-2026 Dragonscale Team

//! Which files of a kniv v8 release to download, and downloading them.
//!
//! A release repository holds far more than the runtime reads: `model.pt`,
//! training heads, the Python reference runtime, and every graph at three or
//! four precisions. Only the small metadata files and one file per graph (the
//! first precision of the chain that exists), plus that file's external-data
//! sidecars, are fetched. Sidecars are read from the graph itself, never
//! guessed from names.
//!
//! The revision is resolved to a commit first, from the repository listing,
//! so every file lands in one `snapshots/<commit>/` directory of the shared
//! cache and that directory is the release directory kniv loads.
//!
//! # Offline
//!
//! The cache follows upstream kniv's layout (`crates/kniv/src/hub.rs`), so a
//! release downloaded by either loads offline in both:
//!
//! - after a complete download, `refs/<revision>` holds the commit (written
//!   to a temporary file and renamed), and `kniv-complete/<commit>/<chain>`
//!   lists every file the precision chain needed;
//! - the listing is skipped, and the revision resolved from the cache, when
//!   `HF_HUB_OFFLINE` is set, or when the revision is a commit whose marker
//!   is complete (a commit never changes);
//! - a listing that fails transiently (no connection, a timeout, a 5xx or a
//!   429) falls back to the cache; a 401, 403 or 404 is an error. With a
//!   complete snapshot to fall back on, the listing is tried once, without
//!   hf-hub's retries;
//! - from the cache, whether the release is v8 is read from the snapshot
//!   itself, and every file the chain needs must be there: the marker's
//!   list, else the release's own (`kniv.json`'s `files`, or v8.0's core
//!   metadata), each graph's external data included. A partial snapshot is
//!   refused, naming what is missing.
//!
//! A network failure never makes a release v7 or v1: it is an error unless
//! the cache answers.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use hf_hub::HFError;
use tracing::{debug, info, warn};

use super::vendor::core::manifest::onnx_info;
use super::vendor::kniv::DEFAULT_VARIANT;
use crate::api::ModelAliasSpec;
use crate::cache::resolve_cache_dir;
use crate::error::{Result, RuntimeError};
use crate::hf::HfModelRepo;

/// The release's small files, fetched when the listing has them.
pub(super) const METADATA: [&str; 7] = [
    "kniv.json",
    "calibration.json",
    "tokenizer.json",
    "label_bank.json",
    "onnx/onnx_meta.json",
    "onnx/verifier_meta.json",
    "kniv_v8/__init__.py",
];

/// The contract manifest of v8.1 and later releases.
pub(super) const MANIFEST: &str = "kniv.json";
/// The Python reference package's version file; v7 releases ship `kniv_v7/`.
pub(super) const V8_PACKAGE: &str = "kniv_v8/__init__.py";

/// One revision of a repository: the commit it resolved to and its files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Listing {
    pub(super) commit: String,
    pub(super) files: BTreeSet<String>,
    /// Read from the cache rather than the Hub: `files` is the snapshot's
    /// list (see [`cached_listing`]) and nothing may be downloaded.
    pub(super) snapshot: Option<PathBuf>,
}

impl Listing {
    /// Whether the listing is a kniv v8 release (§5.3, rules 2 and 3).
    pub(super) fn is_v8(&self) -> bool {
        match &self.snapshot {
            Some(dir) => is_v8_dir(dir),
            None => self.files.contains(MANIFEST) || self.files.contains(V8_PACKAGE),
        }
    }
}

/// Cache directory of the alias: the one every `local/onnx` NLP model uses.
pub(super) fn cache_dir(spec: &ModelAliasSpec) -> PathBuf {
    resolve_cache_dir("onnx-nlp", &spec.model_id, &spec.options)
}

/// The repository's folder in the cache, `<cache_dir>/models--<owner>--<name>`,
/// as hf-hub and upstream kniv lay it out.
pub(super) fn repo_dir(cache_dir: &Path, model_id: &str) -> PathBuf {
    cache_dir.join(format!("models--{}", model_id.replace('/', "--")))
}

/// The precision chain an alias asks for, as the loader reads it.
pub(super) fn chain_of(spec: &ModelAliasSpec) -> String {
    spec.options
        .get("variant")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .unwrap_or(DEFAULT_VARIANT)
        .to_string()
}

/// Whether `HF_HUB_OFFLINE` asks for the cache only, as `huggingface_hub`
/// reads it (`1`, `true`, `yes` or `on`).
pub(super) fn hub_offline() -> bool {
    std::env::var("HF_HUB_OFFLINE").is_ok_and(|v| is_truthy(&v))
}

fn is_truthy(v: &str) -> bool {
    matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// A full 40-character hex commit id.
fn is_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A relative, `/`-separated path with no `..`, `.` or empty component,
/// safe to join to a snapshot directory (upstream's rule).
fn safe_rel(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('/')
        && !p.contains(['\\', ':', '\0'])
        && p.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

/// The completion marker of `commit` at the precision `chain`, as upstream
/// kniv names it: `kniv-complete/<commit>/<chain>`, the chain's characters
/// other than letters, digits and `-` replaced by `_`.
pub(super) fn marker(repo_dir: &Path, commit: &str, chain: &str) -> PathBuf {
    let key: String = chain
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    repo_dir
        .join("kniv-complete")
        .join(commit)
        .join(if key.is_empty() { "_".into() } else { key })
}

/// The files a marker lists, if it can be read.
fn marker_files(repo_dir: &Path, commit: &str, chain: &str) -> Option<BTreeSet<String>> {
    let text = std::fs::read_to_string(marker(repo_dir, commit, chain)).ok()?;
    Some(
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

/// Whether `commit` has a marker for `chain` and every file it lists is in
/// the snapshot.
pub(super) fn marker_complete(repo_dir: &Path, commit: &str, chain: &str) -> bool {
    let snapshot = repo_dir.join("snapshots").join(commit);
    marker_files(repo_dir, commit, chain).is_some_and(|files| {
        !files.is_empty()
            && files
                .iter()
                .all(|f| safe_rel(f) && snapshot.join(f).is_file())
    })
}

/// The commit `revision` names in the cache: itself for a commit, else what
/// `refs/<revision>` holds, if that is a commit.
pub(super) fn cached_commit(repo_dir: &Path, revision: &str) -> Option<String> {
    if is_commit(revision) {
        return Some(revision.to_ascii_lowercase());
    }
    if !safe_rel(revision) {
        return None;
    }
    let held = std::fs::read_to_string(repo_dir.join("refs").join(revision)).ok()?;
    let held = held.trim();
    is_commit(held).then(|| held.to_string())
}

/// Every file under `dir`, relative and `/`-separated (links followed).
fn files_under(dir: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file()
                && let Ok(rel) = path.strip_prefix(dir)
            {
                let rel: Vec<String> = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect();
                out.insert(rel.join("/"));
            }
        }
    }
    out
}

/// The listing of `commit` from the cache, or `None` when it has no
/// snapshot. Its files are what the release must hold, so a download from
/// it names whatever the snapshot lacks: the marker's list for `chain`,
/// else `kniv.json`'s `files` (v8.1 and later), else v8.0's core metadata
/// (`calibration.json`, `tokenizer.json`, `onnx/onnx_meta.json`) and every
/// file the snapshot has.
pub(super) fn cached_listing(repo_dir: &Path, commit: &str, chain: &str) -> Option<Listing> {
    let snapshot = repo_dir.join("snapshots").join(commit);
    if !snapshot.is_dir() {
        return None;
    }
    let files = if let Some(listed) = marker_files(repo_dir, commit, chain) {
        listed.into_iter().filter(|f| safe_rel(f)).collect()
    } else if let Some(listed) = std::fs::read(snapshot.join(MANIFEST))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|m| m.get("files")?.as_object().cloned())
    {
        listed
            .keys()
            .filter(|f| safe_rel(f))
            .cloned()
            .chain(std::iter::once(MANIFEST.to_string()))
            .collect()
    } else {
        let mut files = files_under(&snapshot);
        files.extend(
            ["calibration.json", "tokenizer.json", "onnx/onnx_meta.json"].map(str::to_string),
        );
        files
    };
    Some(Listing {
        commit: commit.to_string(),
        files,
        snapshot: Some(snapshot),
    })
}

/// Whether a listing failure may be answered from the cache: no
/// connection, a timeout, a server error, or rate limiting. A 401, 403 or
/// 404, and anything else, is an answer from the Hub and stands.
pub(super) fn is_transient(e: &HFError) -> bool {
    match e {
        HFError::Request { source, .. } => {
            source.is_connect() || source.is_timeout() || source.is_request()
        }
        HFError::Http { context } => {
            context.status.is_server_error() || context.status.as_u16() == 408
        }
        HFError::RateLimited { .. } => true,
        _ => false,
    }
}

type ListingKey = (PathBuf, String, Option<String>);

/// Listings fetched by this process, so detection and download share one
/// API request per repository and revision.
fn listings() -> &'static Mutex<HashMap<ListingKey, Listing>> {
    static LISTINGS: OnceLock<Mutex<HashMap<ListingKey, Listing>>> = OnceLock::new();
    LISTINGS.get_or_init(Default::default)
}

/// The listing this process already holds for the alias, if any: no
/// request is made.
pub(super) fn known_listing(spec: &ModelAliasSpec) -> Option<Listing> {
    let key = (
        cache_dir(spec),
        spec.model_id.clone(),
        spec.revision.clone(),
    );
    listings().lock().ok()?.get(&key).cloned()
}

/// The listing of the alias's repository at its revision (default `main`):
/// from the Hub, or from the cache as the module documentation describes.
pub(super) async fn listing(spec: &ModelAliasSpec) -> Result<Listing> {
    listing_with(spec, hub_offline()).await
}

/// [`listing`], with `offline` standing for `HF_HUB_OFFLINE`.
async fn listing_with(spec: &ModelAliasSpec, offline: bool) -> Result<Listing> {
    let dir = cache_dir(spec);
    let key = (dir.clone(), spec.model_id.clone(), spec.revision.clone());
    if let Some(found) = listings()
        .lock()
        .ok()
        .and_then(|cached| cached.get(&key).cloned())
    {
        return Ok(found);
    }
    let download_err = |cause: String| RuntimeError::OnnxDownloadFailure {
        alias: spec.alias.clone(),
        cause,
    };
    let revision = spec.revision.as_deref().unwrap_or("main");
    let repo_dir = repo_dir(&dir, &spec.model_id);
    let chain = chain_of(spec);
    let commit = cached_commit(&repo_dir, revision);
    let complete = commit
        .as_deref()
        .is_some_and(|c| marker_complete(&repo_dir, c, &chain));
    let from_cache = |why: &str| -> Result<Listing> {
        let found = commit
            .as_deref()
            .and_then(|c| cached_listing(&repo_dir, c, &chain))
            .ok_or_else(|| {
                download_err(format!(
                    "revision '{revision}' of '{}' is not in the cache at '{}' ({why}); load it \
                     once online",
                    spec.model_id,
                    dir.display()
                ))
            })?;
        info!(
            alias = %spec.alias,
            model_id = %spec.model_id,
            revision,
            commit = %found.commit,
            "kniv release resolved from the cache ({why})"
        );
        Ok(found)
    };

    let found = if offline {
        from_cache("HF_HUB_OFFLINE is set")?
    } else if is_commit(revision) && complete {
        from_cache("a complete snapshot of the commit")?
    } else {
        let open = if complete {
            HfModelRepo::open_without_retries
        } else {
            HfModelRepo::open
        };
        let repo = open(&dir, &spec.model_id, spec.revision.as_deref())
            .map_err(|e| download_err(e.to_string()))?;
        match repo.info().await {
            Ok(info) => {
                let commit = info.sha.ok_or_else(|| {
                    download_err("The repository listing names no commit".to_string())
                })?;
                let files = info
                    .siblings
                    .ok_or_else(|| download_err("The repository listing has no files".to_string()))?
                    .into_iter()
                    .map(|s| s.rfilename)
                    .collect();
                Listing {
                    commit,
                    files,
                    snapshot: None,
                }
            }
            Err(e) if is_transient(&e) => {
                warn!(
                    alias = %spec.alias,
                    model_id = %spec.model_id,
                    revision,
                    cause = %e,
                    "Could not list the repository; trying the cache"
                );
                from_cache(&format!("the Hub could not be reached: {e}"))?
            }
            Err(e) => {
                warn!(
                    alias = %spec.alias,
                    model_id = %spec.model_id,
                    revision,
                    cause = %e,
                    "Could not list the repository"
                );
                return Err(download_err(format!("Could not list the repository: {e}")));
            }
        }
    };
    if let Ok(mut cached) = listings().lock() {
        cached.insert(key, found.clone());
    }
    Ok(found)
}

/// Write `contents` to `path` through a temporary file and a rename, so a
/// reader sees the old file or the new one, never a partial one.
fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.{}.incomplete", std::process::id()));
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Record a complete download of `commit` for `chain`: `refs/<revision>`
/// (for a branch or tag) and the completion marker listing `files`. A cache
/// that cannot be written is logged and otherwise ignored: the load itself
/// has what it needs.
pub(super) fn record_complete(
    repo_dir: &Path,
    revision: &str,
    commit: &str,
    chain: &str,
    files: &BTreeSet<String>,
) {
    let mut writes = Vec::new();
    if revision != commit && safe_rel(revision) {
        writes.push((repo_dir.join("refs").join(revision), commit.to_string()));
    }
    let list: String = files.iter().map(|f| format!("{f}\n")).collect();
    writes.push((marker(repo_dir, commit, chain), list));
    for (path, contents) in writes {
        if let Err(e) = write_atomic(&path, &contents) {
            warn!(
                path = %path.display(),
                error = %e,
                "Could not record the kniv release in the cache; it will not load offline"
            );
        }
    }
}

/// Whether the local release directory `dir` is a kniv v8 release.
pub(super) fn is_v8_dir(dir: &Path) -> bool {
    dir.join(MANIFEST).is_file() || dir.join(V8_PACKAGE).is_file()
}

/// Graph names of a v8.0 release's `onnx/onnx_meta.json`: its `graphs`, plus
/// `verifier`, which it describes in `onnx/verifier_meta.json` instead.
pub(super) fn meta_graphs(meta: &serde_json::Value, has_verifier: bool) -> BTreeSet<String> {
    let mut graphs: BTreeSet<String> = meta
        .get("graphs")
        .and_then(serde_json::Value::as_object)
        .map(|g| g.keys().cloned().collect())
        .unwrap_or_default();
    if has_verifier {
        graphs.insert("verifier".to_string());
    }
    graphs
}

/// Graph names the listing publishes a base file for (`onnx/<graph>.onnx`,
/// no variant suffix), as kniv's own Hub loader finds them.
pub(super) fn listed_graphs(files: &BTreeSet<String>) -> BTreeSet<String> {
    files
        .iter()
        .filter_map(|f| f.strip_prefix("onnx/")?.strip_suffix(".onnx"))
        .filter(|g| !g.contains('-') && !g.contains('.') && !g.contains('/'))
        .map(str::to_string)
        .collect()
}

/// The file kniv loads for `graph` under the precision `chain`: the first
/// listed variant that exists as `onnx/<graph>-<variant>.onnx`, else the
/// full-precision `onnx/<graph>.onnx`. `None` when neither exists.
pub(super) fn choose_graph_file(
    graph: &str,
    chain: &str,
    files: &BTreeSet<String>,
) -> Option<String> {
    chain
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| format!("onnx/{graph}-{v}.onnx"))
        .find(|f| files.contains(f))
        .or_else(|| Some(format!("onnx/{graph}.onnx")).filter(|f| files.contains(f)))
}

/// Where a release's graph files come from: a v8.1 manifest names them per
/// precision, a v8.0 release by its file names.
pub(super) enum GraphSource<'a> {
    /// The parsed `kniv.json`.
    Manifest(&'a super::vendor::core::manifest::Manifest),
    /// The graph names of `onnx_meta.json` (with the verifier).
    Names(&'a BTreeSet<String>),
}

/// The graph files to fetch, before sidecars: `Err` names a graph whose
/// file the chain needs and the listing lacks.
pub(super) fn graph_files(
    source: &GraphSource<'_>,
    chain: &str,
    files: &BTreeSet<String>,
) -> std::result::Result<BTreeSet<String>, String> {
    let mut out = BTreeSet::new();
    match source {
        GraphSource::Manifest(m) => {
            for name in m.graphs.keys() {
                let chosen = m.graph_files(name, chain).unwrap_or_default();
                if chosen.is_empty() {
                    return Err(format!("onnx/{name}.onnx"));
                }
                for f in chosen {
                    if !files.contains(f) {
                        return Err(f.clone());
                    }
                    out.insert(f.clone());
                }
            }
        }
        GraphSource::Names(names) => {
            // kniv's own loader takes every graph the listing publishes; the
            // metadata's names are required, the rest are fetched if there.
            for name in names.iter() {
                out.insert(
                    choose_graph_file(name, chain, files)
                        .ok_or_else(|| format!("onnx/{name}.onnx"))?,
                );
            }
            for name in listed_graphs(files).difference(names) {
                if let Some(f) = choose_graph_file(name, chain, files) {
                    out.insert(f);
                }
            }
        }
    }
    Ok(out)
}

/// Where [`download`] reads a release's files from.
enum Files<'a> {
    /// The Hub, pinned to the listing's commit.
    Hub(HfModelRepo),
    /// A cached snapshot; what it lacks is collected, not fetched.
    Cache {
        snapshot: &'a Path,
        missing: BTreeSet<String>,
    },
}

impl Files<'_> {
    /// The local path of `path`, downloading it from the Hub; `None` when
    /// the cached snapshot lacks it (recorded as missing).
    async fn get(&mut self, spec: &ModelAliasSpec, path: &str) -> Result<Option<PathBuf>> {
        match self {
            Self::Hub(repo) => {
                repo.get(path)
                    .await
                    .map(Some)
                    .map_err(|e| RuntimeError::OnnxDownloadFailure {
                        alias: spec.alias.clone(),
                        cause: format!("Could not download '{path}': {e}"),
                    })
            }
            Self::Cache { snapshot, missing } => {
                let local = snapshot.join(path);
                if local.is_file() {
                    Ok(Some(local))
                } else {
                    missing.insert(path.to_string());
                    Ok(None)
                }
            }
        }
    }
}

/// The error for a cached snapshot that lacks `missing`.
fn incomplete(spec: &ModelAliasSpec, commit: &str, missing: &BTreeSet<String>) -> RuntimeError {
    let names: Vec<&str> = missing.iter().map(String::as_str).collect();
    RuntimeError::OnnxDownloadFailure {
        alias: spec.alias.clone(),
        cause: format!(
            "kniv release '{}' at revision '{}' (commit {commit}) is not complete in the cache \
             (offline); load it once online. Missing: {}",
            spec.model_id,
            spec.revision.as_deref().unwrap_or("main"),
            names.join(", ")
        ),
    }
}

/// Download what the release needs at the precision `chain` and return the
/// snapshot directory holding it, plus the commit it is at. From the cache
/// (see the module documentation), nothing is downloaded and every file
/// must be there.
pub(super) async fn download(spec: &ModelAliasSpec, chain: &str) -> Result<(PathBuf, String)> {
    download_with(spec, chain, hub_offline()).await
}

/// [`download`], with `offline` standing for `HF_HUB_OFFLINE`.
async fn download_with(
    spec: &ModelAliasSpec,
    chain: &str,
    offline: bool,
) -> Result<(PathBuf, String)> {
    let listing = listing_with(spec, offline).await?;
    let dir = cache_dir(spec);
    let download_err = |cause: String| RuntimeError::OnnxDownloadFailure {
        alias: spec.alias.clone(),
        cause,
    };
    let mut files = match &listing.snapshot {
        Some(snapshot) => Files::Cache {
            snapshot,
            missing: BTreeSet::new(),
        },
        // Pinned to the commit, so every file lands in one snapshot
        // directory.
        None => Files::Hub(
            HfModelRepo::open(&dir, &spec.model_id, Some(&listing.commit))
                .map_err(|e| download_err(e.to_string()))?,
        ),
    };

    let mut fetched: BTreeMap<String, PathBuf> = BTreeMap::new();
    for name in METADATA {
        if listing.files.contains(name)
            && let Some(local) = files.get(spec, name).await?
        {
            fetched.insert(name.to_string(), local);
        }
    }
    if let Files::Cache { missing, .. } = &files
        && !missing.is_empty()
    {
        return Err(incomplete(spec, &listing.commit, missing));
    }
    let Some(tokenizer) = fetched.get("tokenizer.json") else {
        return Err(RuntimeError::OnnxModelNotFound {
            alias: spec.alias.clone(),
            path: PathBuf::from("tokenizer.json"),
        });
    };
    let snapshot = tokenizer
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| download_err("The snapshot has no directory".to_string()))?;

    let manifest;
    let names;
    let source = if let Some(path) = fetched.get(MANIFEST) {
        let bytes = std::fs::read(path).map_err(|e| download_err(e.to_string()))?;
        manifest = super::vendor::core::model::parse_manifest(&bytes).map_err(|e| {
            RuntimeError::Config(format!(
                "kniv v8 release '{}' on alias '{}' fails its manifest check: {e}",
                spec.model_id, spec.alias
            ))
        })?;
        GraphSource::Manifest(&manifest)
    } else {
        let path =
            fetched
                .get("onnx/onnx_meta.json")
                .ok_or_else(|| RuntimeError::OnnxModelNotFound {
                    alias: spec.alias.clone(),
                    path: snapshot.join("onnx/onnx_meta.json"),
                })?;
        let meta: serde_json::Value = std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .ok_or_else(|| {
                RuntimeError::Config(format!(
                    "kniv v8 release '{}' on alias '{}' has an unreadable onnx/onnx_meta.json",
                    spec.model_id, spec.alias
                ))
            })?;
        names = meta_graphs(&meta, listing.files.contains("onnx/verifier_meta.json"));
        GraphSource::Names(&names)
    };
    let mut want: Vec<String> = match graph_files(&source, chain, &listing.files) {
        Ok(want) => want.into_iter().collect(),
        Err(missing) if listing.snapshot.is_some() => {
            return Err(incomplete(
                spec,
                &listing.commit,
                &BTreeSet::from([missing]),
            ));
        }
        Err(missing) => {
            return Err(RuntimeError::OnnxModelNotFound {
                alias: spec.alias.clone(),
                path: snapshot.join(missing),
            });
        }
    };

    // Graphs first, then whatever external data each one names.
    let mut done: BTreeSet<String> = fetched.keys().cloned().collect();
    while let Some(path) = want.pop() {
        if !done.insert(path.clone()) {
            continue;
        }
        if listing.snapshot.is_none() && !listing.files.contains(&path) {
            return Err(RuntimeError::OnnxModelNotFound {
                alias: spec.alias.clone(),
                path: snapshot.join(&path),
            });
        }
        let Some(local) = files.get(spec, &path).await? else {
            continue;
        };
        if path.ends_with(".onnx") {
            let bytes = std::fs::read(&local).map_err(|e| download_err(e.to_string()))?;
            let info =
                onnx_info::describe(&bytes, "onnx").map_err(|e| RuntimeError::OnnxLoadFailure {
                    alias: spec.alias.clone(),
                    path: local.clone(),
                    cause: e.to_string(),
                })?;
            want.extend(info.external);
        }
    }
    match &files {
        Files::Cache { missing, .. } if !missing.is_empty() => {
            return Err(incomplete(spec, &listing.commit, missing));
        }
        Files::Cache { .. } => {}
        Files::Hub(_) => record_complete(
            &repo_dir(&dir, &spec.model_id),
            spec.revision.as_deref().unwrap_or("main"),
            &listing.commit,
            chain,
            &done,
        ),
    }
    debug!(
        alias = %spec.alias,
        commit = %listing.commit,
        files = done.len(),
        cached = listing.snapshot.is_some(),
        "kniv v8 release files resolved"
    );
    Ok((snapshot, listing.commit))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(files: &[&str]) -> BTreeSet<String> {
        files.iter().map(|s| (*s).to_string()).collect()
    }

    /// The graph files of `dragonscale-ai/kniv-v8-tiny-en` at `v8.1.1`, as
    /// its listing shows them (sidecars and the int8 report included).
    fn v81_listing() -> BTreeSet<String> {
        set(&[
            "kniv.json",
            "calibration.json",
            "label_bank.json",
            "tokenizer.json",
            "kniv_v8/__init__.py",
            "kniv_v8/runtime.py",
            "model.pt",
            "heads/span.safetensors",
            "onnx/onnx_meta.json",
            "onnx/verifier_meta.json",
            "onnx/int8_eval.json",
            "onnx/attr-int8.onnx",
            "onnx/attr.onnx",
            "onnx/coref_spans-int8.onnx",
            "onnx/coref_spans.onnx",
            "onnx/dep_rel-int8.onnx",
            "onnx/dep_rel.onnx",
            "onnx/label-fp16.onnx",
            "onnx/label-q8e.onnx",
            "onnx/label-q8e.onnx.data",
            "onnx/label.onnx",
            "onnx/label.onnx.data",
            "onnx/marker_encoder-q8e.onnx",
            "onnx/marker_encoder-q8e.onnx.data",
            "onnx/marker_encoder.onnx",
            "onnx/marker_encoder.onnx.data",
            "onnx/plain-q8e.onnx",
            "onnx/plain-q8e.onnx.data",
            "onnx/plain.onnx",
            "onnx/plain.onnx.data",
            "onnx/relation_head-q8e.onnx",
            "onnx/relation_head.onnx",
            "onnx/span-int8.onnx",
            "onnx/span.onnx",
            "onnx/srl_roles-int8.onnx",
            "onnx/srl_roles.onnx",
            "onnx/type_label-fp16.onnx",
            "onnx/type_label-q8e.onnx",
            "onnx/type_label-q8e.onnx.data",
            "onnx/type_label.onnx",
            "onnx/type_label.onnx.data",
            "onnx/verifier-q8e.onnx",
            "onnx/verifier-q8e.onnx.data",
            "onnx/verifier.onnx",
            "onnx/verifier.onnx.data",
        ])
    }

    /// A v8.0 listing: no `kniv.json`, one fused `marker` graph, and no
    /// `type_label` (as on `xlarge-d`).
    fn v80_listing() -> BTreeSet<String> {
        set(&[
            "calibration.json",
            "label_bank.json",
            "tokenizer.json",
            "kniv_v8/__init__.py",
            "onnx/onnx_meta.json",
            "onnx/verifier_meta.json",
            "onnx/attr.onnx",
            "onnx/attr-int8.onnx",
            "onnx/coref_spans.onnx",
            "onnx/dep_rel.onnx",
            "onnx/label.onnx",
            "onnx/label-q8e.onnx",
            "onnx/marker.onnx",
            "onnx/marker.onnx.data",
            "onnx/marker-q8e.onnx",
            "onnx/plain.onnx",
            "onnx/plain-q8e.onnx",
            "onnx/span.onnx",
            "onnx/srl_roles.onnx",
            "onnx/verifier.onnx",
        ])
    }

    #[test]
    fn v8_is_told_by_its_manifest_or_its_python_package() {
        let mut l = Listing {
            commit: "c".into(),
            files: v81_listing(),
            snapshot: None,
        };
        assert!(l.is_v8());
        l.files.remove(MANIFEST);
        assert!(l.is_v8(), "the kniv_v8 package alone marks v8.0");
        l.files.remove(V8_PACKAGE);
        l.files.insert("kniv_v7/__init__.py".into());
        assert!(!l.is_v8(), "a v7 release");
    }

    #[test]
    fn a_local_directory_is_v8_by_the_same_two_files() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_v8_dir(dir.path()));
        std::fs::create_dir_all(dir.path().join("kniv_v8")).unwrap();
        std::fs::write(dir.path().join(V8_PACKAGE), "__version__ = '8.0.1'\n").unwrap();
        assert!(is_v8_dir(dir.path()));
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(MANIFEST), "{}").unwrap();
        assert!(is_v8_dir(dir.path()));
    }

    #[test]
    fn the_chain_picks_the_first_published_variant_per_graph() {
        let files = v81_listing();
        let pick = |g| choose_graph_file(g, "q8e,int8,fp16", &files);
        assert_eq!(pick("plain").as_deref(), Some("onnx/plain-q8e.onnx"));
        assert_eq!(pick("attr").as_deref(), Some("onnx/attr-int8.onnx"));
        assert_eq!(pick("label").as_deref(), Some("onnx/label-q8e.onnx"));
        assert_eq!(pick("missing"), None);
        // fp32 is no variant: the full-precision file
        assert_eq!(
            choose_graph_file("plain", "fp32", &files).as_deref(),
            Some("onnx/plain.onnx")
        );
    }

    #[test]
    fn v80_selection_is_the_metadata_graphs_plus_the_listing() {
        let files = v80_listing();
        let meta = serde_json::json!({"graphs": {
            "plain": {}, "dep_rel": {}, "srl_roles": {}, "coref_spans": {},
            "label": {}, "span": {}, "marker": {}, "attr": {}
        }});
        let names = meta_graphs(&meta, true);
        assert!(names.contains("verifier"));
        let got = graph_files(&GraphSource::Names(&names), "q8e,int8,fp16", &files).unwrap();
        assert_eq!(
            got,
            set(&[
                "onnx/attr-int8.onnx",
                "onnx/coref_spans.onnx",
                "onnx/dep_rel.onnx",
                "onnx/label-q8e.onnx",
                "onnx/marker-q8e.onnx",
                "onnx/plain-q8e.onnx",
                "onnx/span.onnx",
                "onnx/srl_roles.onnx",
                "onnx/verifier.onnx",
            ])
        );
        let got = graph_files(&GraphSource::Names(&names), "fp32", &files).unwrap();
        assert!(got.contains("onnx/marker.onnx"));
        assert!(
            !got.iter()
                .any(|f| f.contains("-q8e") || f.contains("-int8"))
        );
    }

    #[test]
    fn a_graph_the_chain_needs_and_the_listing_lacks_is_named() {
        let mut files = v80_listing();
        files.remove("onnx/span.onnx");
        let names = set(&["plain", "span"]);
        let err = graph_files(&GraphSource::Names(&names), "q8e", &files).unwrap_err();
        assert_eq!(err, "onnx/span.onnx");
    }

    #[test]
    fn listed_graphs_skip_variants_and_sidecars() {
        let got = listed_graphs(&v81_listing());
        assert_eq!(
            got,
            set(&[
                "attr",
                "coref_spans",
                "dep_rel",
                "label",
                "marker_encoder",
                "plain",
                "relation_head",
                "span",
                "srl_roles",
                "type_label",
                "verifier",
            ])
        );
    }

    // --- the cache, offline ------------------------------------------------

    const HASH: &str = "0123456789abcdef0123456789abcdef01234567";
    const CHAIN: &str = "q8e,int8,fp16";

    fn spec(cache: &Path, model_id: &str, revision: &str) -> ModelAliasSpec {
        ModelAliasSpec {
            alias: "nlp/v8".to_string(),
            task: crate::api::ModelTask::Nlp,
            provider_id: "local/onnx".to_string(),
            model_id: model_id.to_string(),
            revision: Some(revision.to_string()),
            warmup: crate::api::WarmupPolicy::Lazy,
            required: false,
            timeout: None,
            load_timeout: None,
            retry: None,
            options: serde_json::json!({ "cache_dir": cache.display().to_string() }),
        }
    }

    fn write(path: &Path, contents: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
    }

    /// A cached v8.0-shaped snapshot of `owner/name` at [`HASH`], with
    /// `graphs` as its `onnx_meta.json` graphs, and `refs/v8.0` naming it.
    fn cached_v80(cache: &Path, graphs: serde_json::Value) -> PathBuf {
        let repo = repo_dir(cache, "owner/name");
        let snap = repo.join("snapshots").join(HASH);
        write(&snap.join(V8_PACKAGE), "__version__ = '8.0.1'\n");
        write(&snap.join("tokenizer.json"), "{}");
        write(&snap.join("calibration.json"), "{}");
        write(
            &snap.join("onnx/onnx_meta.json"),
            &serde_json::json!({ "graphs": graphs }).to_string(),
        );
        write(&repo.join("refs/v8.0"), HASH);
        snap
    }

    #[test]
    fn the_cache_layout_is_upstreams() {
        let cache = Path::new("/c");
        let repo = repo_dir(cache, "dragonscale-ai/kniv-v8-tiny-en");
        assert_eq!(repo, cache.join("models--dragonscale-ai--kniv-v8-tiny-en"));
        assert_eq!(
            marker(&repo, HASH, CHAIN),
            repo.join("kniv-complete").join(HASH).join("q8e_int8_fp16")
        );
        assert_eq!(
            marker(&repo, HASH, "fp32"),
            repo.join("kniv-complete").join(HASH).join("fp32")
        );
    }

    #[test]
    fn a_revision_resolves_from_its_ref_or_as_a_commit() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        assert_eq!(cached_commit(&repo, HASH).as_deref(), Some(HASH));
        assert_eq!(cached_commit(&repo, "v8.1.1"), None);
        write(&repo.join("refs/v8.1.1"), &format!("{HASH}\n"));
        assert_eq!(cached_commit(&repo, "v8.1.1").as_deref(), Some(HASH));
        write(&repo.join("refs/main"), "");
        assert_eq!(cached_commit(&repo, "main"), None, "a truncated ref");
        assert_eq!(cached_commit(&repo, "../escape"), None);
    }

    #[test]
    fn a_complete_download_is_recorded_and_checked() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        let snap = repo.join("snapshots").join(HASH);
        let files: BTreeSet<String> = set(&["kniv.json", "onnx/plain-q8e.onnx"]);
        for f in &files {
            write(&snap.join(f), "x");
        }
        assert!(!marker_complete(&repo, HASH, CHAIN));
        record_complete(&repo, "v8.1.1", HASH, CHAIN, &files);
        assert_eq!(
            std::fs::read_to_string(repo.join("refs/v8.1.1")).unwrap(),
            HASH
        );
        assert_eq!(
            std::fs::read_to_string(marker(&repo, HASH, CHAIN)).unwrap(),
            "kniv.json\nonnx/plain-q8e.onnx\n"
        );
        assert!(marker_complete(&repo, HASH, CHAIN));
        assert!(!marker_complete(&repo, HASH, "fp32"), "per chain");
        // no temporary file is left behind
        let refs: Vec<_> = std::fs::read_dir(repo.join("refs")).unwrap().collect();
        assert_eq!(refs.len(), 1);
        // a commit revision writes no ref
        record_complete(&repo, HASH, HASH, "fp32", &files);
        assert!(!repo.join("refs").join(HASH).exists());

        std::fs::remove_file(snap.join("onnx/plain-q8e.onnx")).unwrap();
        assert!(!marker_complete(&repo, HASH, CHAIN), "a file went missing");
    }

    #[test]
    fn a_cached_listing_is_the_releases_own_list() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--o--n");
        assert_eq!(cached_listing(&repo, HASH, CHAIN), None, "no snapshot");
        let snap = cached_v80(dir.path(), serde_json::json!({"plain": {}}));
        let repo = repo_dir(dir.path(), "owner/name");

        // v8.0: what is there, and the core metadata whether or not it is
        std::fs::remove_file(snap.join("calibration.json")).unwrap();
        let l = cached_listing(&repo, HASH, CHAIN).unwrap();
        assert!(l.is_v8());
        assert_eq!(l.snapshot.as_deref(), Some(snap.as_path()));
        for f in [
            "calibration.json",
            "tokenizer.json",
            "onnx/onnx_meta.json",
            V8_PACKAGE,
        ] {
            assert!(l.files.contains(f), "{f}");
        }

        // v8.1: kniv.json's files
        write(
            &snap.join(MANIFEST),
            r#"{"files": {"tokenizer.json": {}, "onnx/plain.onnx": {}}}"#,
        );
        let l = cached_listing(&repo, HASH, CHAIN).unwrap();
        assert_eq!(
            l.files,
            set(&["kniv.json", "onnx/plain.onnx", "tokenizer.json"])
        );

        // the marker's list first
        write(&marker(&repo, HASH, CHAIN), "tokenizer.json\n");
        let l = cached_listing(&repo, HASH, CHAIN).unwrap();
        assert_eq!(l.files, set(&["tokenizer.json"]));
    }

    #[tokio::test]
    async fn offline_a_cached_release_loads_from_its_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let snap = cached_v80(dir.path(), serde_json::json!({}));
        let s = spec(dir.path(), "owner/name", "v8.0");
        let l = listing_with(&s, true).await.unwrap();
        assert_eq!(l.commit, HASH);
        assert!(l.is_v8(), "decided from the snapshot");
        let (got, commit) = download_with(&s, CHAIN, true).await.unwrap();
        assert_eq!((got, commit.as_str()), (snap, HASH));
    }

    #[tokio::test]
    async fn offline_a_partial_snapshot_is_refused_naming_what_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let snap = cached_v80(dir.path(), serde_json::json!({"plain": {}}));
        std::fs::remove_file(snap.join("calibration.json")).unwrap();
        let s = spec(dir.path(), "owner/name", "v8.0");
        let err = download_with(&s, CHAIN, true)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("not complete in the cache (offline)"), "{err}");
        assert!(err.contains("load it once online"), "{err}");
        assert!(err.contains("calibration.json"), "{err}");

        // the metadata back, the graph still missing
        let dir = tempfile::tempdir().unwrap();
        cached_v80(dir.path(), serde_json::json!({"plain": {}}));
        let s = spec(dir.path(), "owner/name", "v8.0");
        let err = download_with(&s, CHAIN, true)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("onnx/plain.onnx"), "{err}");
    }

    #[tokio::test]
    async fn offline_an_uncached_revision_is_an_error_not_another_generation() {
        let dir = tempfile::tempdir().unwrap();
        let s = spec(dir.path(), "owner/name", "v8.1.1");
        let err = listing_with(&s, true).await.unwrap_err().to_string();
        assert!(err.contains("not in the cache"), "{err}");
        assert!(err.contains("HF_HUB_OFFLINE"), "{err}");
    }

    /// A commit never changes: with its marker complete, the listing is not
    /// asked for (this repo does not exist, so asking would fail).
    #[tokio::test]
    async fn a_commit_with_a_complete_marker_needs_no_listing() {
        let dir = tempfile::tempdir().unwrap();
        let repo = repo_dir(dir.path(), "owner/uni-xervo-no-such-repo");
        let snap = repo.join("snapshots").join(HASH);
        let files = set(&["tokenizer.json", V8_PACKAGE]);
        for f in &files {
            write(&snap.join(f), "x");
        }
        record_complete(&repo, HASH, HASH, CHAIN, &files);
        let s = spec(dir.path(), "owner/uni-xervo-no-such-repo", HASH);
        let l = listing_with(&s, false).await.unwrap();
        assert_eq!(l.snapshot.as_deref(), Some(snap.as_path()));
        assert!(l.is_v8());
    }

    #[tokio::test]
    async fn only_transient_listing_failures_reach_the_cache() {
        let refused = reqwest::get("http://127.0.0.1:9/").await.unwrap_err();
        assert!(is_transient(&HFError::Request {
            source: refused,
            url: None
        }));
        for answer in [
            HFError::RepoNotFound {
                repo_id: "o/n".into(),
                context: None,
            },
            HFError::RevisionNotFound {
                repo_id: "o/n".into(),
                revision: "v9".into(),
                context: None,
            },
            HFError::Other("boom".into()),
        ] {
            assert!(!is_transient(&answer), "{answer}");
        }
    }

    #[test]
    fn hub_offline_reads_the_usual_values() {
        // the value only; the variable itself is process-wide
        for (v, want) in [
            ("1", true),
            ("true", true),
            ("ON", true),
            ("0", false),
            ("", false),
        ] {
            assert_eq!(is_truthy(v), want, "{v}");
        }
    }

    #[test]
    fn metadata_skips_everything_the_runtime_never_reads() {
        for unread in ["model.pt", "heads/span.safetensors", "kniv_v8/runtime.py"] {
            assert!(!METADATA.contains(&unread), "{unread}");
        }
    }
}
