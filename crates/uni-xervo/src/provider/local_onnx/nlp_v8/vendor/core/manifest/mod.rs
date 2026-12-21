// SPDX-License-Identifier: Apache-2.0
//! The model manifest: artifact contract v2 (`kniv.json`).
//!
//! A release describes itself: its graphs and every file they need, labels,
//! constants, optional components and calibration. The runtime reads nothing
//! per model version from code. For v7 and v8.0 releases, which predate
//! `kniv.json`, [`synthesise`] builds the manifest from their metadata files,
//! and [`check`] applies the compatibility rules before a model is used.
//!
//! Types here are the source of `schemas/kniv-contract-2.json` (generated
//! with `schemars`; see `tests/schemas.rs`). Unknown fields are accepted and
//! ignored, so a newer minor contract still loads.

mod check;
pub mod onnx_info;
mod synth;

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use check::{ContractError, RUNTIME_VERSION, Warning, check};
pub use synth::{OnnxFileInfo, SynthInput, synthesise};

/// Artifact contract version this core reads (major.minor).
pub const CONTRACT_VERSION: &str = "2.0";

/// `kniv.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Manifest {
    /// Contract version, `major.minor` (semver; the runtime refuses an unknown major).
    pub contract: String,
    /// What the model is.
    pub model: ModelInfo,
    /// Runtime requirements and the ONNX Runtime the quality gates ran on.
    pub runtime: RuntimeInfo,
    /// Special token ids.
    pub tokens: Tokens,
    /// Sizes and constants the pipeline needs.
    pub limits: Limits,
    /// Label lists, by layer.
    pub labels: Labels,
    /// Every file of the release, by path relative to the release root.
    pub files: BTreeMap<String, FileEntry>,
    /// Graphs by name (`plain`, `marker`, `label`, ...).
    pub graphs: BTreeMap<String, Graph>,
    /// Precision variants: the default fallback chain, tried per graph in order.
    pub precision: Precision,
    /// Optional parts of the pipeline.
    #[serde(default)]
    pub components: Components,
    /// Every calibration value the runtime reads.
    pub calibration: Calibration,
    /// The training label bank: relation and entity-type names and descriptions.
    pub label_bank: LabelBankRef,
    /// Components or capabilities a runtime must support (refused when unknown).
    #[serde(default)]
    pub requires: Vec<String>,
    /// Components a runtime may skip with a warning when it does not know them.
    #[serde(default)]
    pub optional: Vec<String>,
    /// Where this release may run.
    #[serde(default)]
    pub targets: Targets,
    /// Present when the manifest was built from older metadata files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesised_from: Option<String>,
}

/// Model identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelInfo {
    /// Release name, for example `kniv-v8-tiny-en`.
    pub name: String,
    /// Release version, for example `8.0.1`.
    pub version: String,
    /// Training run the weights come from.
    pub run: String,
    /// Base encoder (Hugging Face id).
    pub encoder: String,
    /// Languages the model was trained for.
    #[serde(default)]
    pub languages: Vec<String>,
}

/// Runtime requirements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeInfo {
    /// Lowest `kniv` runtime version that can load this release.
    pub min_version: String,
    /// ONNX Runtime version the quality gates ran on.
    pub ort_version: String,
    /// ONNX Runtime build the gates ran on (for example `pyke`).
    pub ort_build: String,
}

/// Special token ids of the tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Tokens {
    /// Padding id.
    pub pad: u32,
    /// Separator (end of sequence) id.
    pub sep: u32,
}

/// How a word's vector is pooled from its subwords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WordPool {
    /// The word's first subword.
    First,
    /// The mean over the word's subwords (needs `word_end`).
    Mean,
}

/// Sizes and constants (the reference hard-codes these; the manifest names them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Limits {
    /// Subwords per window the encoder takes.
    pub max_subwords: u32,
    /// Words per window.
    pub max_words: u32,
    /// Word pooling.
    pub word_pool: WordPool,
    /// Coreference candidates per word.
    pub coref_k: u32,
    /// Subwords kept per label text (`LABEL_MAX_SUBWORDS`).
    pub label_max_subwords: u32,
    /// Subwords of the marker text (`MARKER_MAX_SUBWORDS`).
    pub marker_max_subwords: u32,
    /// Widest entity span in words (`SPAN_MAX_WIDTH`).
    pub span_max_width: u32,
    /// Label texts per `label` call.
    pub label_chunk: u32,
    /// Verifier truncations in subwords (context, pair segment).
    pub verifier_truncation: [u32; 2],
    /// Largest input accepted, in bytes of UTF-8.
    pub max_input_bytes: u64,
    /// Most relations per request.
    pub max_relations: u32,
    /// Most entity pairs scored per window.
    pub max_pairs: u32,
}

/// Label lists by layer, in model output order.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Labels {
    /// Universal POS tags.
    pub pos: Vec<String>,
    /// Morphological feature strings.
    pub morph: Vec<String>,
    /// Lemma edit scripts.
    pub lemma: Vec<String>,
    /// Dependency relations.
    pub dep: Vec<String>,
    /// NER BIO tags.
    pub ner: Vec<String>,
    /// Sentence classes.
    pub cls: Vec<String>,
    /// Sentence sentiment.
    pub sentiment: Vec<String>,
    /// SRL BIO tags.
    pub srl: Vec<String>,
    /// Entity-type head labels, where the model has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ent_type: Vec<String>,
}

/// A file of the release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FileEntry {
    /// Size in bytes.
    pub size: u64,
    /// Lowercase hex SHA-256, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Element type of a graph input or output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ElementType {
    /// 32-bit float.
    Float32,
    /// 16-bit float.
    Float16,
    /// 64-bit integer.
    Int64,
    /// 32-bit integer.
    Int32,
    /// Boolean.
    Bool,
}

/// One input or output of a graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TensorSpec {
    /// Name in the graph.
    pub name: String,
    /// Element type, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<ElementType>,
    /// Dimensions: numbers, or symbols such as `B`, `T`, `W`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shape: Vec<Dim>,
}

/// A dimension: fixed or symbolic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Dim {
    /// A fixed size.
    Fixed(u64),
    /// A named dynamic size.
    Symbol(String),
}

/// A model graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Graph {
    /// Files of the full-precision graph: the `.onnx` first, then every
    /// external-data file it reads (including another graph's sidecar).
    pub files: Vec<String>,
    /// Inputs, in graph order.
    pub inputs: Vec<TensorSpec>,
    /// Outputs, in graph order (the reference zips `plain`'s outputs by position).
    pub outputs: Vec<TensorSpec>,
    /// ONNX opset.
    pub opset: u32,
    /// Operators beyond the default domain the graph needs (for example `com.microsoft.MatMulNBits`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operators: Vec<String>,
    /// Precision variants: name (`q8e`, `int8`, `fp16`) to their files.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub variants: BTreeMap<String, Vec<String>>,
    /// Takes a leading batch of windows (v8.1 graphs).
    #[serde(default)]
    pub batch: bool,
    /// A domain pack may replace this graph.
    #[serde(default)]
    pub replaceable: bool,
    /// Loaded only when a request needs it (the route).
    #[serde(default)]
    pub lazy: bool,
    /// May run on a GPU device (`metal`/`webgpu`); absent: the runtime's
    /// built-in placement table decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<bool>,
}

/// Precision settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Precision {
    /// Variants tried per graph in order; a graph without any falls back to full precision.
    pub default_chain: Vec<String>,
}

/// Optional components (v8).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Components {
    /// The fact verifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<VerifierComponent>,
    /// The route for never-trained relations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<RouteComponent>,
    /// Schema-free facts from the linguistic layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_facts: Option<OpenFactsComponent>,
    /// Entity types relabelled through their own label path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub type_relabel: Option<GraphRef>,
    /// Drop a leading article from reported mentions of two words or more.
    #[serde(default)]
    pub trim_articles: bool,
    /// Drop entities made only of pro-form words.
    #[serde(default)]
    pub drop_proforms: DropProforms,
}

/// A reference to one graph by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphRef {
    /// Graph name.
    pub graph: String,
}

/// Which pro-form entities are dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DropProforms {
    /// Keep them.
    #[default]
    Off,
    /// Every pro-form word ("it", "there", ...).
    All,
    /// Spatial pro-forms only ("there", "here").
    Spatial,
}

/// Which candidates with a speaker argument the verifier decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerMode {
    /// They keep the margin rule.
    Margin,
    /// The verifier decides them like any other.
    Verifier,
}

/// Which relations the verifier decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerifierScope {
    /// The relations it was trained on.
    Trained,
    /// Every relation in a conversation; the trained ones elsewhere.
    Conversation,
    /// Every relation everywhere.
    All,
}

/// The fact verifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VerifierComponent {
    /// Input form (`v3`).
    pub form: String,
    /// Graph name.
    pub graph: String,
    /// Keep a fact at P >= threshold.
    pub threshold: f64,
    /// Candidates with a margin below `-floor` are not verified.
    pub floor: f64,
    /// Veto Re-DocRED relations in prose below this P (0: off).
    pub veto: f64,
    /// Keep open facts at P >= this.
    pub open_threshold: f64,
    /// Candidates with a speaker argument.
    pub speakers: SpeakerMode,
    /// Which relations it decides.
    pub scope: VerifierScope,
    /// Subword budget per pass.
    pub budget: u32,
    /// Largest chunk in subwords; a longer chunk is read as the whole window.
    pub cap: u32,
    /// Largest pass in subwords before it is split.
    pub max_pass: u32,
    /// Verdict labels, in output order.
    pub verdicts: Vec<String>,
    /// File holding the trained relation names and their descriptions.
    pub meta_file: String,
}

/// The route for relations the verifier does not decide and that have no offset of their own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteComponent {
    /// The route's label graph.
    pub label: String,
    /// The route's marker graph.
    pub marker: String,
    /// The route's attribute graph.
    pub attr: String,
    /// Zero-shot offset of the route.
    pub offset: f64,
    /// Unseen-relation offset of the route (moves with request overrides of `unseen_offset`).
    pub unseen_offset: f64,
}

/// Open facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OpenFactsComponent {
    /// What filters them (`verifier`).
    pub filter: String,
}

/// How coreference chains group entity mentions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EntityCoref {
    /// Every chain, split by type.
    All,
    /// Within a chain, only mentions whose names are compatible.
    Compatible,
    /// Chains are not used.
    None,
}

/// Every calibration value the runtime reads, with the reference's defaults filled in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Calibration {
    /// Entity span threshold offset.
    pub span_offset: f64,
    /// Margin boost for spans the mention head proposed (absent: the span head alone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_boost: Option<f64>,
    /// Offset for every calibrated relation without its own (absent: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rel_offset: Option<f64>,
    /// Per-relation offsets.
    #[serde(default)]
    pub rel_offsets: BTreeMap<String, f64>,
    /// Relations the verifier never decides, whatever its scope (a domain
    /// pack's): the margin rule keeps them.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub unverified: BTreeSet<String>,
    /// Offset of relations neither calibrated nor in `rel_offsets` (subtracted).
    pub unseen_offset: f64,
    /// Zero-shot threshold offset.
    pub offset: f64,
    /// Relations kept per pair.
    pub rel_top: u32,
    /// Bias on the NER `O` class.
    pub ent_o_bias: f64,
    /// Bias on the coreference "no link" column.
    pub coref_link_bias: f64,
    /// How coreference groups entity mentions.
    pub entity_coref: EntityCoref,
}

/// The label bank file and how to read it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LabelBankRef {
    /// Path of `label_bank.json`.
    pub file: String,
    /// Relations flagged `calibrated` get `rel_offset`; names containing this marker are dropped.
    pub deprecated_marker: String,
}

/// Where the release may run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Targets {
    /// Native CPU.
    pub native: bool,
    /// Browser (only tiers under the wasm memory ceiling).
    pub web: bool,
}

impl Default for Targets {
    fn default() -> Self {
        Self {
            native: true,
            web: false,
        }
    }
}

/// The v8.1 split of the relation graph: `marker_encoder` feeds
/// `relation_head`, which a domain pack may replace. Inputs and outputs in
/// order; `B` windows of `T` subwords, `M` mentions, `E` entities, `P` pairs,
/// `K` relations.
pub fn relation_split_io() -> [(&'static str, Vec<TensorSpec>, Vec<TensorSpec>); 2] {
    use ElementType::{Float32 as F, Int64 as I};
    let t = |n: &str, d: ElementType, s: &[&str]| TensorSpec {
        name: n.into(),
        dtype: Some(d),
        shape: s.iter().map(|x| Dim::Symbol((*x).into())).collect(),
    };
    [
        (
            "marker_encoder",
            vec![
                t("rm_input_ids", I, &["B", "T"]),
                t("rm_attention_mask", I, &["B", "T"]),
            ],
            vec![
                t("hidden", F, &["B", "T", "H"]),
                t("attn_last", F, &["B", "A", "T", "T"]),
            ],
        ),
        (
            "relation_head",
            vec![
                t("hidden", F, &["B", "T", "H"]),
                t("attn_last", F, &["B", "A", "T", "T"]),
                t("rm_attention_mask", I, &["B", "T"]),
                t("men_pos", I, &["M"]),
                t("men_ent", I, &["M"]),
                t("ent_ids", I, &["E"]),
                t("pair_h", I, &["P"]),
                t("pair_t", I, &["P"]),
                t("pair_win", I, &["P"]),
                t("label_emb", F, &["K", "L"]),
            ],
            vec![
                t("logits", F, &["P", "K1"]),
                t("pair", F, &["P", "D"]),
                t("labels", F, &["B", "K", "D"]),
                t("ent", F, &["E", "H"]),
            ],
        ),
    ]
}

impl Manifest {
    /// The files a graph runs from under a precision `variant`: a suffix or
    /// a fallback chain (`"q8e,int8,fp16"`), the first variant the graph has,
    /// else its full-precision files (`OnnxBackend._session`). The first
    /// file is the graph; the rest is its external data. `None`: no such graph.
    pub fn graph_files(&self, graph: &str, variant: &str) -> Option<&[String]> {
        let g = self.graphs.get(graph)?;
        let files = variant
            .split(',')
            .filter(|v| !v.is_empty())
            .find_map(|v| g.variants.get(v))
            .unwrap_or(&g.files);
        Some(files)
    }
}
