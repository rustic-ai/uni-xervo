// SPDX-License-Identifier: Apache-2.0
//! Building a [`Model`] from the bytes of a release's small files.
//!
//! The bindings read the files (from a directory, the Hub, or a browser
//! cache) and the core builds the model from their bytes, so every binding
//! builds it the same way. Graph files never come here: they go straight to
//! the binding's ONNX Runtime.

use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::{self, Manifest};
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{ModelRef, OffsetUnit, Output, RawWindow};
use crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::run::{Model, Request};
use crate::provider::local_onnx::nlp_v8::vendor::core::schema::Label;
use crate::provider::local_onnx::nlp_v8::vendor::core::settings::Settings;
use crate::provider::local_onnx::nlp_v8::vendor::core::tok::Tok;
use crate::provider::local_onnx::nlp_v8::vendor::core::verifier::{Verifier, VerifierMeta};
use crate::provider::local_onnx::nlp_v8::vendor::core::window;
use crate::provider::local_onnx::nlp_v8::vendor::core::{Error, Result};

/// The small files of a release, as bytes.
#[derive(Debug, Clone, Copy)]
pub struct ModelParts<'a> {
    /// `tokenizer.json`.
    pub tokenizer: &'a [u8],
    /// `onnx/verifier_meta.json`, where the release has a verifier.
    pub verifier_meta: Option<&'a [u8]>,
    /// `label_bank.json`, where the release has one.
    pub label_bank: Option<&'a [u8]>,
}

/// A release's `kniv.json` (v8.1 and later), parsed and checked against this
/// runtime.
pub fn parse_manifest(bytes: &[u8]) -> Result<Manifest> {
    let m: Manifest =
        serde_json::from_slice(bytes).map_err(|e| Error::Manifest(format!("kniv.json: {e}")))?;
    manifest::check(&m, manifest::RUNTIME_VERSION)
        .map_err(|e| Error::Manifest(format!("kniv.json: {e}")))?;
    if usize::try_from(m.limits.marker_max_subwords).ok()
        != Some(crate::provider::local_onnx::nlp_v8::vendor::core::relations::MARKER_MAX_SUBWORDS)
    {
        return Err(Error::Manifest(format!(
            "kniv.json: marker_max_subwords {} is not supported",
            m.limits.marker_max_subwords
        )));
    }
    Ok(m)
}

/// The label bank's relations and the names marked `calibrated` (an absent
/// bank has neither).
pub fn label_bank(bytes: Option<&[u8]>) -> Result<(Vec<Label>, Vec<String>)> {
    let Some(bytes) = bytes else {
        return Ok((Vec::new(), Vec::new()));
    };
    let v: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| Error::Manifest(format!("label_bank.json: {e}")))?;
    let calibrated = v["relations"]
        .as_array()
        .map(|rs| {
            rs.iter()
                .filter(|r| r["calibrated"].as_bool().unwrap_or(false))
                .filter_map(|r| r["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let bank: Vec<Label> = serde_json::from_value(v["relations"].clone())
        .map_err(|e| Error::Manifest(format!("label_bank.json: {e}")))?;
    Ok((bank, calibrated))
}

/// The model of `manifest` from its small files, with its base settings and
/// the label bank's calibrated relation names.
pub fn build(manifest: Manifest, parts: &ModelParts<'_>) -> Result<(Model, Settings, Vec<String>)> {
    let (bank, calibrated) = label_bank(parts.label_bank)?;
    let base = Settings::new(&manifest, &calibrated);
    let tok = Tok::from_bytes(
        parts.tokenizer,
        i64::from(manifest.tokens.pad),
        i64::from(manifest.tokens.sep),
    )?;
    let max_subwords = usize::try_from(manifest.limits.max_subwords)
        .map_err(|_| Error::Manifest("max_subwords".into()))?;
    let verifier = match manifest.components.verifier.as_ref() {
        Some(v) => {
            let meta = parts.verifier_meta.ok_or_else(|| {
                Error::Manifest("the release has a verifier but no verifier_meta.json".into())
            })?;
            Some(Verifier::new(
                v.budget,
                v.cap,
                v.max_pass,
                VerifierMeta::parse(meta)?,
            ))
        }
        None => None,
    };
    Ok((
        Model {
            manifest,
            tok,
            max_subwords,
            verifier,
            bank,
        },
        base,
        calibrated,
    ))
}

/// Relation or entity-type labels from JSON, in any A7.1 form: a list of
/// names, `{"name", "description"}` objects or one-key
/// `{name: description}` objects, or one object of name: description.
/// From a parsed value an object's keys come sorted; [`labels_from_str`]
/// keeps them as written.
pub fn labels_from_json(v: &serde_json::Value) -> Result<Vec<Label>> {
    let ls = crate::provider::local_onnx::nlp_v8::vendor::core::schema::deserialize_labels(v).map_err(|e| Error::Input(e.to_string()))?;
    crate::provider::local_onnx::nlp_v8::vendor::core::schema::check_labels(&ls)?;
    Ok(ls)
}

/// [`labels_from_json`] from JSON text, keeping an object's key order.
pub fn labels_from_str(s: &str) -> Result<Vec<Label>> {
    let mut d = serde_json::Deserializer::from_str(s);
    let ls = crate::provider::local_onnx::nlp_v8::vendor::core::schema::deserialize_labels(&mut d).map_err(|e| Error::Input(e.to_string()))?;
    d.end().map_err(|e| Error::Input(e.to_string()))?;
    crate::provider::local_onnx::nlp_v8::vendor::core::schema::check_labels(&ls)?;
    Ok(ls)
}

/// `req` with a domain pack's schema where it names no relations or entity
/// types (`None`: `req` is used as it is).
pub fn with_pack_schema(pack: Option<&crate::provider::local_onnx::nlp_v8::vendor::core::pack::PackSchema>, req: &Request) -> Option<Request> {
    let p = pack?;
    if !req.relations.is_empty() && !req.entity_types.is_empty() {
        return None;
    }
    let label = |l: &crate::provider::local_onnx::nlp_v8::vendor::core::pack::NamedLabel| Label {
        name: l.name.clone(),
        description: l.description.clone(),
    };
    let mut r = req.clone();
    if r.relations.is_empty() {
        r.relations = p.relations.iter().map(label).collect();
    }
    if r.entity_types.is_empty() {
        r.entity_types = p.entity_types.iter().map(label).collect();
    }
    Some(r)
}

/// Assembles the raw windows of `req` into the schema 1.0 output.
/// `precision`: the variant the model was loaded with.
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    m: &Model,
    precision: &str,
    req: &Request,
    raw: Vec<RawWindow>,
    unit: OffsetUnit,
    keep_raw: bool,
    doc_id: Option<&str>,
    values: &crate::provider::local_onnx::nlp_v8::vendor::core::values::ValueOptions,
) -> Result<Output> {
    let input = match &req.turns {
        Some(t) => window::Input::Turns(t),
        None => window::Input::Text(&req.text),
    };
    let windows = window::windows(input);
    let a = crate::provider::local_onnx::nlp_v8::vendor::core::assemble::Assembly {
        input,
        windows: &windows,
        unit,
        doc_id,
        model: ModelRef {
            name: m.manifest.model.name.clone(),
            version: m.manifest.model.version.clone(),
            precision: precision.to_string(),
        },
        linguistic: req.linguistic,
        open_facts: req.open_facts,
        keep_raw,
    };
    let mut out = crate::provider::local_onnx::nlp_v8::vendor::core::assemble::assemble(&a, raw)?;
    crate::provider::local_onnx::nlp_v8::vendor::core::values::annotate(&mut out, input, values)?;
    Ok(out)
}
