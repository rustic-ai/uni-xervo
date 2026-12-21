// SPDX-License-Identifier: Apache-2.0
//! Domain packs (`kniv-pack-1`, design 5.2): tuned heads over a pinned base.
//!
//! Packs are third-party files. [`check_pack`] applies the rules that need
//! only the pack and its base manifest; the binding also checks file hashes,
//! graph signatures and operators when it loads the graphs.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::{FileEntry, Manifest};

/// Prefix of pack files in a merged manifest's file list (pack paths never
/// contain `:`).
pub const PACK_PREFIX: &str = "pack:";

/// Pack format major version this core reads.
pub const PACK_VERSION: &str = "1.0";

/// `pack.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Pack {
    /// Pack format version.
    pub pack: String,
    /// The base release the pack was built on.
    pub base: PackBase,
    /// Graphs the pack replaces: graph name to file in the pack.
    pub graphs: BTreeMap<String, String>,
    /// Every pack file with its SHA-256.
    pub files: BTreeMap<String, String>,
    /// Calibration merged over the base (absent keys keep the base value).
    #[serde(default)]
    pub calibration: PackCalibration,
    /// Default schema when a request passes none.
    #[serde(default)]
    pub schema: PackSchema,
    /// Scores the pack reached when it was built.
    #[serde(default)]
    pub scores: serde_json::Value,
    /// How it was built.
    #[serde(default)]
    pub tune: serde_json::Value,
}

/// The pinned base release.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PackBase {
    /// Hub repo of the base.
    pub repo: String,
    /// Revision (tag) of the base.
    pub revision: String,
    /// SHA-256 of base files the pack depends on.
    #[serde(default)]
    pub sha256: BTreeMap<String, String>,
}

/// Calibration a pack may set.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct PackCalibration {
    /// Per-relation offsets, merged over the base's.
    #[serde(default)]
    pub rel_offsets: BTreeMap<String, f64>,
    /// Entity span offset (absent: the base value).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_offset: Option<f64>,
    /// Relations the verifier never decides, added to the base's: the
    /// margin rule keeps them with their offsets, whatever the verifier's
    /// scope (a domain pack's relations, which the verifier never saw).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub unverified: BTreeSet<String>,
}

/// A named label with an optional description.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NamedLabel {
    /// Label name.
    pub name: String,
    /// What it means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// A label list in any A7.1 form: an array of names, label objects or one-key
/// `{name: description}` objects, or a map from name to description (null
/// for none).
fn label_form_schema(g: &mut schemars::SchemaGenerator) -> schemars::Schema {
    let item = g.subschema_for::<NamedLabel>();
    schemars::json_schema!({
        "anyOf": [
            {"type": "array", "items": {"anyOf": [
                {"type": "string"},
                item,
                {"type": "object", "minProperties": 1, "maxProperties": 1, "additionalProperties": {"type": ["string", "null"]}}
            ]}},
            {"type": "object", "additionalProperties": {"type": ["string", "null"]}}
        ],
        "default": []
    })
}

/// The pack's default schema.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct PackSchema {
    /// Entity types (any A7.1 label form).
    #[serde(default, deserialize_with = "named_labels")]
    #[schemars(schema_with = "label_form_schema")]
    pub entity_types: Vec<NamedLabel>,
    /// Relations (any A7.1 label form).
    #[serde(default, deserialize_with = "named_labels")]
    #[schemars(schema_with = "label_form_schema")]
    pub relations: Vec<NamedLabel>,
}

fn named_labels<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<NamedLabel>, D::Error> {
    crate::provider::local_onnx::nlp_v8::vendor::core::schema::deserialize_label_items(d)?
        .into_iter()
        .map(|v| serde_json::from_value(v).map_err(serde::de::Error::custom))
        .collect()
}

/// Why a pack is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PackError {
    /// The pack format major is not one this core reads.
    #[error("pack format {0} is not supported (this runtime reads {PACK_VERSION})")]
    UnknownVersion(String),
    /// The base is not the release it was built on.
    #[error("pack built on {expected}, loaded on {actual}")]
    WrongBase {
        /// Base named by the pack.
        expected: String,
        /// Release it is being loaded on.
        actual: String,
    },
    /// The pack replaces a graph the base does not let packs replace.
    #[error("graph `{0}` is not replaceable in this base")]
    NotReplaceable(String),
    /// The base has no split relation graph (packs need v8.1 or later).
    #[error("the base has no `relation_head` graph; packs need a v8.1 base")]
    NoSplit,
    /// A pack file has no hash.
    #[error("pack file `{0}` has no sha256")]
    MissingHash(String),
    /// A path escapes the pack directory.
    #[error("path `{0}` leaves the pack directory")]
    PathEscapes(String),
    /// A base file the pack depends on is missing or has another hash.
    #[error("base file `{0}` does not match the pack's hash")]
    BaseFileMismatch(String),
    /// `pack.json` does not parse.
    #[error("pack.json: {0}")]
    Malformed(String),
    /// A file, `pack.json` or the whole pack is over its size cap.
    #[error("{0} is over the size cap")]
    TooLarge(String),
    /// A pack file's bytes do not match its SHA-256.
    #[error("pack file `{0}` does not match its sha256")]
    HashMismatch(String),
    /// A listed pack file is missing or is not a regular file.
    #[error("pack file `{0}` is missing or not a regular file")]
    MissingFile(String),
    /// The pack ships tokenizer files.
    #[error("pack file `{0}`: a pack may not replace the tokenizer")]
    Tokenizer(String),
    /// A replaced graph uses an operator its base graph does not.
    #[error("graph `{graph}`: operator `{op}` is not allowed")]
    Operator {
        /// Graph name.
        graph: String,
        /// The operator, `domain.Op`.
        op: String,
    },
    /// A replaced graph's inputs or outputs differ from the base graph's.
    #[error("graph `{0}`: inputs or outputs differ from the base graph's")]
    Signature(String),
}

/// Cap on `pack.json`.
pub const MAX_PACK_JSON: u64 = 1 << 20;
/// Cap on one pack file.
pub const MAX_PACK_FILE: u64 = 256 << 20;
/// Cap on all pack files together.
pub const MAX_PACK_TOTAL: u64 = 512 << 20;
/// File names a pack may not ship.
pub const TOKENIZER_FILES: [&str; 5] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "spm.model",
    "special_tokens_map.json",
];

/// Checks a replaced graph, scanned from its bytes, against the base graph
/// it replaces: external data only from files of the pack (paths that stay
/// inside it), no local functions, operators from the default domain or the
/// base graph's own, and the base graph's inputs and outputs (names and
/// element types, in order).
pub fn check_graph(
    name: &str,
    file: &str,
    scan: &crate::provider::local_onnx::nlp_v8::vendor::core::manifest::onnx_info::Scan,
    base: &crate::provider::local_onnx::nlp_v8::vendor::core::manifest::Graph,
    pack: &Pack,
) -> Result<(), PackError> {
    let dir = file.rsplit_once('/').map_or("", |(d, _)| d);
    for loc in &scan.external {
        let p = if dir.is_empty() {
            loc.clone()
        } else {
            format!("{dir}/{loc}")
        };
        if !safe_path(loc) || !pack.files.contains_key(&p) {
            return Err(PackError::PathEscapes(loc.clone()));
        }
    }
    if scan.functions > 0 {
        return Err(PackError::Operator {
            graph: name.into(),
            op: "local function".into(),
        });
    }
    if let Some(op) = scan.operators.iter().find(|o| !base.operators.contains(o)) {
        return Err(PackError::Operator {
            graph: name.into(),
            op: op.clone(),
        });
    }
    let same = |a: &[crate::provider::local_onnx::nlp_v8::vendor::core::manifest::TensorSpec], b: &[crate::provider::local_onnx::nlp_v8::vendor::core::manifest::TensorSpec]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.name == y.name && x.dtype == y.dtype)
    };
    if !same(&scan.inputs, &base.inputs) || !same(&scan.outputs, &base.outputs) {
        return Err(PackError::Signature(name.into()));
    }
    Ok(())
}

/// Parses `pack.json`.
pub fn parse_pack(bytes: &[u8]) -> Result<Pack, PackError> {
    serde_json::from_slice(bytes).map_err(|e| PackError::Malformed(e.to_string()))
}

fn safe_path(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('/')
        && !p.starts_with('\\')
        && !p.contains(':')
        && p.split(['/', '\\']).all(|c| !c.is_empty() && c != "..")
}

/// Checks `pack` against the base release `base` it is loaded on, whose Hub
/// repo and revision the binding passes as `base_repo` and `base_revision`.
pub fn check_pack(
    pack: &Pack,
    base: &Manifest,
    base_repo: &str,
    base_revision: &str,
) -> Result<(), PackError> {
    let major = pack.pack.split('.').next().unwrap_or("");
    if major != PACK_VERSION.split('.').next().unwrap_or("1") {
        return Err(PackError::UnknownVersion(pack.pack.clone()));
    }
    if pack.base.repo != base_repo || pack.base.revision != base_revision {
        return Err(PackError::WrongBase {
            expected: format!("{}@{}", pack.base.repo, pack.base.revision),
            actual: format!("{base_repo}@{base_revision}"),
        });
    }
    for (file, hash) in &pack.base.sha256 {
        if base.files.get(file).and_then(|f| f.sha256.as_deref()) != Some(hash.as_str()) {
            return Err(PackError::BaseFileMismatch(file.clone()));
        }
    }
    if !base.graphs.contains_key("relation_head") {
        return Err(PackError::NoSplit);
    }
    for (graph, file) in &pack.graphs {
        if !base.graphs.get(graph).is_some_and(|g| g.replaceable) {
            return Err(PackError::NotReplaceable(graph.clone()));
        }
        if !safe_path(file) {
            return Err(PackError::PathEscapes(file.clone()));
        }
        if !pack.files.contains_key(file) {
            return Err(PackError::MissingHash(file.clone()));
        }
    }
    for (file, hash) in &pack.files {
        if !safe_path(file) {
            return Err(PackError::PathEscapes(file.clone()));
        }
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(PackError::MissingHash(file.clone()));
        }
        let base_name = file.rsplit(['/', '\\']).next().unwrap_or(file);
        if TOKENIZER_FILES.contains(&base_name) {
            return Err(PackError::Tokenizer(file.clone()));
        }
    }
    Ok(())
}

/// A base manifest with a pack merged over it.
#[derive(Debug, Clone, PartialEq)]
pub struct Merged {
    /// The base manifest with the pack's graphs and calibration. A replaced
    /// graph runs from its pack file only (the base's precision variants of
    /// it are dropped); pack files are listed under [`PACK_PREFIX`]`<path>`,
    /// with the pack's hash and size 0 (the binding checks both on load).
    pub manifest: Manifest,
    /// The pack's default schema, used when a request passes none.
    pub schema: PackSchema,
}

/// Checks `pack` (as [`check_pack`]) and merges it over `base`: replaced
/// graphs, `rel_offsets` over the base's, `span_offset` where the pack
/// sets one.
pub fn merge_pack(
    pack: &Pack,
    base: &Manifest,
    base_repo: &str,
    base_revision: &str,
) -> Result<Merged, PackError> {
    check_pack(pack, base, base_repo, base_revision)?;
    let mut m = base.clone();
    for (file, hash) in &pack.files {
        m.files.insert(
            format!("{PACK_PREFIX}{file}"),
            FileEntry {
                size: 0,
                sha256: Some(hash.clone()),
            },
        );
    }
    for (graph, file) in &pack.graphs {
        if let Some(g) = m.graphs.get_mut(graph) {
            g.files = vec![format!("{PACK_PREFIX}{file}")];
            g.variants.clear();
        }
    }
    m.calibration.rel_offsets.extend(
        pack.calibration
            .rel_offsets
            .iter()
            .map(|(k, v)| (k.clone(), *v)),
    );
    if let Some(o) = pack.calibration.span_offset {
        m.calibration.span_offset = o;
    }
    m.calibration
        .unverified
        .extend(pack.calibration.unverified.iter().cloned());
    Ok(Merged {
        manifest: m,
        schema: pack.schema.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::safe_path;

    #[test]
    fn paths() {
        assert!(safe_path("span.onnx"));
        assert!(safe_path("heads/relation_head.onnx"));
        assert!(!safe_path("../x.onnx"));
        assert!(!safe_path("/etc/passwd"));
        assert!(!safe_path("a//b"));
        assert!(!safe_path("C:x"));
    }
}
