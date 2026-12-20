// SPDX-License-Identifier: Apache-2.0
//! Manifests for releases that predate `kniv.json` (v7, v8.0).
//!
//! The binding reads the release's metadata files and describes its ONNX
//! files (sizes, hashes, opset, operators, external-data files, input and
//! output types) into a [`SynthInput`]; [`synthesise`] turns that into a
//! [`Manifest`] with the reference runtime's defaults filled in. No I/O here.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    Calibration, Components, DropProforms, EntityCoref, FileEntry, Graph, GraphRef, LabelBankRef,
    Labels, Limits, Manifest, ModelInfo, OpenFactsComponent, Precision, RouteComponent,
    RuntimeInfo, SpeakerMode, Targets, TensorSpec, Tokens, VerifierComponent, VerifierScope,
    WordPool,
};
use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};

/// What the binding knows about one ONNX file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxFileInfo {
    /// ONNX opset of the default domain.
    pub opset: u32,
    /// Operators outside the default domain, as `domain.Op`.
    #[serde(default)]
    pub operators: Vec<String>,
    /// External-data files the graph reads, relative to the release root.
    #[serde(default)]
    pub external: Vec<String>,
    /// Inputs in graph order.
    pub inputs: Vec<TensorSpec>,
    /// Outputs in graph order.
    pub outputs: Vec<TensorSpec>,
}

/// Everything [`synthesise`] needs, gathered by the binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthInput {
    /// Release name (`kniv-v8-tiny-en`).
    pub name: String,
    /// Release version (`8.0.1`).
    pub version: String,
    /// `onnx/onnx_meta.json`.
    pub onnx_meta: Value,
    /// `calibration.json` (absent: an empty object).
    #[serde(default)]
    pub calibration: Value,
    /// `onnx/verifier_meta.json`, without its long `trained` and `descriptions` lists.
    #[serde(default)]
    pub verifier_meta: Option<Value>,
    /// Every file of the release.
    pub files: BTreeMap<String, FileEntry>,
    /// Per ONNX file (path relative to the release root).
    pub onnx: BTreeMap<String, OnnxFileInfo>,
}

const DEFAULT_CHAIN: [&str; 3] = ["q8e", "int8", "fp16"];
const ROUTE_GRAPHS: [&str; 3] = ["route_label", "route_marker", "route_attr"];

fn f(v: &Value, k: &str, default: f64) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(default)
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn graph_for(name: &str, input: &SynthInput) -> Option<Graph> {
    let full = format!("onnx/{name}.onnx");
    // A partial release (a Hub download of one precision) may lack the
    // full-precision file: the graph is then described from, and runs from,
    // the first variant it has.
    let base = if input.onnx.contains_key(&full) {
        full
    } else {
        input
            .onnx
            .keys()
            .find(|p| {
                p.strip_prefix(&format!("onnx/{name}-"))
                    .and_then(|r| r.strip_suffix(".onnx"))
                    .is_some_and(|r| !r.contains('-') && !r.contains('.'))
            })?
            .clone()
    };
    let info = input.onnx.get(&base)?;
    let files_of = |path: &str, info: &OnnxFileInfo| {
        let mut v = vec![path.to_string()];
        v.extend(info.external.iter().cloned());
        v
    };
    let mut variants = BTreeMap::new();
    let mut operators: Vec<String> = info.operators.clone();
    for (path, vi) in &input.onnx {
        let Some(rest) = path
            .strip_prefix(&format!("onnx/{name}-"))
            .and_then(|r| r.strip_suffix(".onnx"))
        else {
            continue;
        };
        if rest.contains('-') || rest.contains('.') {
            continue;
        }
        variants.insert(rest.to_string(), files_of(path, vi));
        for op in &vi.operators {
            if !operators.contains(op) {
                operators.push(op.clone());
            }
        }
    }
    operators.sort();
    Some(Graph {
        files: files_of(&base, info),
        inputs: info.inputs.clone(),
        outputs: info.outputs.clone(),
        opset: info.opset,
        operators,
        variants,
        batch: false,
        replaceable: false,
        lazy: ROUTE_GRAPHS.contains(&name),
        gpu: None,
    })
}

/// Builds the manifest of a v7 or v8.0 release.
pub fn synthesise(input: &SynthInput) -> Result<Manifest> {
    let meta = &input.onnx_meta;
    let cal = if input.calibration.is_object() {
        input.calibration.clone()
    } else {
        Value::Object(Default::default())
    };
    let need = |k: &str| {
        meta.get(k)
            .ok_or_else(|| Error::Manifest(format!("onnx_meta.json has no `{k}`")))
    };
    let u = |v: &Value, k: &str| -> Result<u32> {
        v.get(k)
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| Error::Manifest(format!("`{k}` is not a 32-bit count")))
    };
    let labels_v = need("labels")?;
    let lab = |k: &str| strs(labels_v.get(k).unwrap_or(&Value::Null));
    let labels = Labels {
        pos: lab("pos"),
        morph: lab("morph"),
        lemma: lab("lemma"),
        dep: lab("dep"),
        ner: lab("ner"),
        cls: lab("cls"),
        sentiment: lab("sentiment"),
        srl: lab("srl"),
        ent_type: lab("ent_type"),
    };
    let word_pool = match meta.get("word_pool").and_then(Value::as_str) {
        Some("mean") => WordPool::Mean,
        _ => WordPool::First,
    };
    let mut graphs = BTreeMap::new();
    let names: Vec<String> = need("graphs")?
        .as_object()
        .map(|o| o.keys().cloned().collect())
        .unwrap_or_default();
    for name in names.iter().map(String::as_str).chain(["verifier"]) {
        if let Some(g) = graph_for(name, input) {
            graphs.insert(name.to_string(), g);
        } else if name != "verifier" {
            return Err(Error::Manifest(format!(
                "graph `{name}` has no onnx/{name}.onnx"
            )));
        }
    }
    for (name, g) in &graphs {
        for file in g.files.iter().chain(g.variants.values().flatten()) {
            if !input.files.contains_key(file) {
                return Err(Error::Manifest(format!(
                    "graph `{name}` needs missing file `{file}`"
                )));
            }
        }
    }

    let vc = cal.get("verifier").cloned().unwrap_or(Value::Null);
    let verifier = match (&input.verifier_meta, graphs.contains_key("verifier")) {
        (Some(vm), true) => Some(VerifierComponent {
            form: vm
                .get("form")
                .and_then(Value::as_str)
                .unwrap_or("v3")
                .to_string(),
            graph: "verifier".into(),
            threshold: f(&vc, "threshold", 0.6),
            floor: f(&vc, "floor", 3.0),
            veto: f(&vc, "veto", 0.05),
            open_threshold: f(&vc, "open_threshold", 0.2),
            speakers: match vc.get("speakers").and_then(Value::as_str) {
                Some("margin") => SpeakerMode::Margin,
                _ => SpeakerMode::Verifier,
            },
            scope: match vc.get("scope").and_then(Value::as_str) {
                Some("all") => VerifierScope::All,
                Some("conversation") => VerifierScope::Conversation,
                _ => VerifierScope::Trained,
            },
            budget: u(vm, "budget")?,
            cap: u(vm, "cap")?,
            max_pass: u(vm, "max_pass")?,
            verdicts: strs(vm.get("verdicts").unwrap_or(&Value::Null)),
            meta_file: "onnx/verifier_meta.json".into(),
        }),
        _ => None,
    };
    let route = match cal.get("route") {
        Some(r) if !r.is_null() && ROUTE_GRAPHS.iter().all(|g| graphs.contains_key(*g)) => {
            Some(RouteComponent {
                label: "route_label".into(),
                marker: "route_marker".into(),
                attr: "route_attr".into(),
                offset: f(r, "offset", 0.0),
                unseen_offset: f(r, "unseen_offset", 0.0),
            })
        }
        _ => None,
    };
    let drop_proforms = match cal.get("drop_proforms") {
        Some(Value::Bool(true)) => DropProforms::All,
        Some(Value::String(s)) if s == "all" => DropProforms::All,
        Some(Value::String(s)) if s == "spatial" => DropProforms::Spatial,
        _ => DropProforms::Off,
    };
    let components = Components {
        open_facts: Some(OpenFactsComponent {
            filter: if verifier.is_some() {
                "verifier"
            } else {
                "none"
            }
            .into(),
        }),
        type_relabel: graphs.contains_key("type_relabel").then(|| GraphRef {
            graph: "type_relabel".into(),
        }),
        trim_articles: cal
            .get("trim_articles")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        drop_proforms,
        verifier,
        route,
    };
    let rel_offsets = cal
        .get("rel_offsets")
        .and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), x)))
                .collect()
        })
        .unwrap_or_default();
    let calibration = Calibration {
        span_offset: f(&cal, "span_offset", 0.0),
        span_boost: cal.get("span_boost").and_then(Value::as_f64),
        rel_offset: cal.get("rel_offset").and_then(Value::as_f64),
        rel_offsets,
        unverified: cal
            .get("unverified")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        unseen_offset: f(&cal, "unseen_offset", 0.0),
        offset: f(&cal, "offset", 0.0),
        rel_top: match cal.get("rel_top") {
            Some(_) => u(&cal, "rel_top")?,
            None => 4,
        },
        ent_o_bias: f(&cal, "ent_o_bias", 0.0),
        coref_link_bias: f(&cal, "coref_link_bias", 0.0),
        entity_coref: match cal.get("entity_coref").and_then(Value::as_str) {
            Some("none") => EntityCoref::None,
            Some("compatible") => EntityCoref::Compatible,
            _ => EntityCoref::All,
        },
    };
    let mut requires = Vec::new();
    let mut optional = vec!["open_facts/1".to_string()];
    if components.verifier.is_some() {
        requires.push("verifier/v3".into());
    }
    if components.route.is_some() {
        optional.push("route/1".into());
    }
    if components.type_relabel.is_some() {
        requires.push("type_relabel/1".into());
    }
    // A tier fits the browser when its default-chain download is small.
    let chain_bytes: u64 = graphs
        .values()
        .filter(|g| !g.lazy)
        .map(|g| {
            let files = DEFAULT_CHAIN
                .iter()
                .find_map(|v| g.variants.get(*v))
                .unwrap_or(&g.files);
            files
                .iter()
                .map(|p| input.files.get(p).map_or(0, |e| e.size))
                .sum::<u64>()
        })
        .sum();
    Ok(Manifest {
        contract: super::CONTRACT_VERSION.into(),
        model: ModelInfo {
            name: input.name.clone(),
            version: input.version.clone(),
            run: need("run")?.as_str().unwrap_or_default().to_string(),
            encoder: need("encoder")?.as_str().unwrap_or_default().to_string(),
            languages: vec!["en".into()],
        },
        runtime: RuntimeInfo {
            min_version: "0.1.0".into(),
            ort_version: "1.31".into(),
            ort_build: "pyke".into(),
        },
        tokens: Tokens {
            pad: u(meta, "pad_token_id")?,
            sep: u(meta, "sep_token_id")?,
        },
        limits: Limits {
            max_subwords: u(meta, "max_subwords")?,
            max_words: 512,
            word_pool,
            coref_k: u(meta, "coref_k")?,
            label_max_subwords: 48,
            marker_max_subwords: 1024,
            span_max_width: 12,
            label_chunk: 64,
            verifier_truncation: [96, 192],
            max_input_bytes: 1_000_000,
            max_relations: 256,
            max_pairs: 16_384,
        },
        labels,
        files: input.files.clone(),
        graphs,
        precision: Precision {
            default_chain: DEFAULT_CHAIN.iter().map(|s| (*s).to_string()).collect(),
        },
        components,
        calibration,
        label_bank: LabelBankRef {
            file: "label_bank.json".into(),
            deprecated_marker: "DEPRECATED".into(),
        },
        requires,
        optional,
        targets: Targets {
            native: true,
            web: chain_bytes <= 256 * 1024 * 1024,
        },
        synthesised_from: Some("onnx_meta.json, calibration.json, verifier_meta.json".into()),
    })
}
