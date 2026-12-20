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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use tracing::debug;

use super::vendor::core::manifest::onnx_info;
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
}

impl Listing {
    /// Whether the listing is a kniv v8 release (§5.3, rules 2 and 3).
    pub(super) fn is_v8(&self) -> bool {
        self.files.contains(MANIFEST) || self.files.contains(V8_PACKAGE)
    }
}

/// Cache directory of the alias: the one every `local/onnx` NLP model uses.
pub(super) fn cache_dir(spec: &ModelAliasSpec) -> PathBuf {
    resolve_cache_dir("onnx-nlp", &spec.model_id, &spec.options)
}

type ListingKey = (PathBuf, String, Option<String>);

/// Listings fetched by this process, so detection and download share one
/// API request per repository and revision.
fn listings() -> &'static Mutex<HashMap<ListingKey, Listing>> {
    static LISTINGS: OnceLock<Mutex<HashMap<ListingKey, Listing>>> = OnceLock::new();
    LISTINGS.get_or_init(Default::default)
}

/// The listing of the alias's repository at its revision (default `main`).
pub(super) async fn listing(spec: &ModelAliasSpec) -> Result<Listing> {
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
    let repo = HfModelRepo::open(&dir, &spec.model_id, spec.revision.as_deref())
        .map_err(|e| download_err(e.to_string()))?;
    let info = repo
        .info()
        .await
        .map_err(|e| download_err(format!("Could not list the repository: {e}")))?;
    let commit = info
        .sha
        .ok_or_else(|| download_err("The repository listing names no commit".to_string()))?;
    let files = info
        .siblings
        .ok_or_else(|| download_err("The repository listing has no files".to_string()))?
        .into_iter()
        .map(|s| s.rfilename)
        .collect();
    let found = Listing { commit, files };
    if let Ok(mut cached) = listings().lock() {
        cached.insert(key, found.clone());
    }
    Ok(found)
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

/// Download what the release needs at the precision `chain` and return the
/// snapshot directory holding it, plus the commit it is at.
pub(super) async fn download(spec: &ModelAliasSpec, chain: &str) -> Result<(PathBuf, String)> {
    let listing = listing(spec).await?;
    let dir = cache_dir(spec);
    let download_err = |cause: String| RuntimeError::OnnxDownloadFailure {
        alias: spec.alias.clone(),
        cause,
    };
    // Pinned to the commit, so every file lands in one snapshot directory.
    let repo = HfModelRepo::open(&dir, &spec.model_id, Some(&listing.commit))
        .map_err(|e| download_err(e.to_string()))?;
    let get = |path: String| {
        let repo = &repo;
        async move {
            repo.get(&path)
                .await
                .map_err(|e| download_err(format!("Could not download '{path}': {e}")))
        }
    };

    let mut fetched: BTreeMap<String, PathBuf> = BTreeMap::new();
    for name in METADATA {
        if listing.files.contains(name) {
            fetched.insert(name.to_string(), get(name.to_string()).await?);
        }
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
    let mut want: Vec<String> = graph_files(&source, chain, &listing.files)
        .map_err(|missing| RuntimeError::OnnxModelNotFound {
            alias: spec.alias.clone(),
            path: snapshot.join(missing),
        })?
        .into_iter()
        .collect();

    // Graphs first, then whatever external data each one names.
    let mut done = BTreeSet::new();
    while let Some(path) = want.pop() {
        if !done.insert(path.clone()) {
            continue;
        }
        if !listing.files.contains(&path) {
            return Err(RuntimeError::OnnxModelNotFound {
                alias: spec.alias.clone(),
                path: snapshot.join(&path),
            });
        }
        let local = get(path.clone()).await?;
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
    debug!(
        alias = %spec.alias,
        commit = %listing.commit,
        files = done.len(),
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

    #[test]
    fn metadata_skips_everything_the_runtime_never_reads() {
        for unread in ["model.pt", "heads/span.safetensors", "kniv_v8/runtime.py"] {
            assert!(!METADATA.contains(&unread), "{unread}");
        }
    }
}
