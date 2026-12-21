// SPDX-License-Identifier: Apache-2.0
//! The output schema 1.0: the public API of every binding (design 6).
//!
//! Document level: windows, sentences, tokens, SRL, coreference, entities,
//! facts with attributes and verification, open facts and warnings. Offsets
//! are in the binding's native string unit, named once in `offsets`. The
//! reference's per-window output is available unchanged under `raw`
//! ([`RawWindow`]), which is the conformance hook and outside the schema's
//! semver. Types here generate `schemas/kniv-output-1.0.json`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Output schema version produced by this core.
pub const OUTPUT_SCHEMA_VERSION: &str = "1.0";

/// The unit of every character offset in an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OffsetUnit {
    /// UTF-8 bytes (Rust).
    Utf8,
    /// Unicode code points (Python, the CLI).
    Codepoint,
    /// UTF-16 code units (JavaScript).
    Utf16,
}

/// A character range in the original input; `turn` is set in conversations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Span {
    /// Turn index, in conversations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<u32>,
    /// Start offset.
    pub start: u64,
    /// End offset (exclusive).
    pub end: u64,
    /// Turn of `end`, when the range ends in a later turn than it starts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_turn: Option<u32>,
}

/// A range of word indices within a window, `[start, end)`.
pub type WordSpan = [u32; 2];

/// Polarity of a fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    /// Asserted as true.
    Positive,
    /// Negated.
    Negative,
}

/// Modality of a fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// Stated.
    Asserted,
    /// Possible, conditional.
    Hypothetical,
    /// Intended.
    Planned,
    /// Wished for.
    Desired,
    /// Asked about.
    Questioned,
    /// Attributed to someone.
    Reported,
}

/// Where a fact came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FactSource {
    /// A relation of the request's schema.
    Schema,
    /// The route for never-trained relations.
    Route,
    /// Open (schema-free) extraction.
    Open,
}

/// Input kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    /// Plain text, paragraphs separated by blank lines.
    Text,
    /// Speaker turns.
    Conversation,
}

/// The output of one request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Output {
    /// Always `"1.0"` for this schema.
    pub schema_version: String,
    /// Version of the runtime that produced it.
    pub runtime_version: String,
    /// Unit of every character offset.
    pub offsets: OffsetUnit,
    /// The model and precision used.
    pub model: ModelRef,
    /// What was analysed.
    pub input: InputInfo,
    /// Speakers, in order of first turn (conversations).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speakers: Vec<String>,
    /// Windows the input was split into.
    pub windows: Vec<WindowInfo>,
    /// Sentences, in input order.
    pub sentences: Vec<Sentence>,
    /// Words with linguistic layers (`linguistic` requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<Token>>,
    /// Semantic role frames (`linguistic` requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub srl: Option<Vec<Frame>>,
    /// Coreference chains (`linguistic` requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coref: Option<Vec<CorefChain>>,
    /// Entities, per window (`merge` links them across windows).
    pub entities: Vec<Entity>,
    /// Facts between entities.
    pub facts: Vec<Fact>,
    /// Schema-free facts (when requested).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_facts: Option<Vec<OpenFact>>,
    /// Anything the caller should know: truncation, limits, unanalysed text.
    #[serde(default)]
    pub warnings: Vec<OutputWarning>,
    /// The reference's per-window output, unchanged (`raw` requests; unstable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<Vec<RawWindow>>,
}

/// Model identity in an output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelRef {
    /// Release name.
    pub name: String,
    /// Release version.
    pub version: String,
    /// Precision chain used (`fp32`, `q8e,int8,fp16`).
    pub precision: String,
}

/// What was analysed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InputInfo {
    /// Text or conversation.
    pub kind: InputKind,
    /// Length in the output's offset unit (summed over turns).
    pub length: u64,
    /// Document id: the caller's, or a hash of the input.
    pub doc_id: String,
}

/// One window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WindowInfo {
    /// Window index in the document.
    pub index: u32,
    /// Its id: `doc_id` plus the index.
    pub id: String,
    /// Range of the input it covers.
    pub span: Span,
    /// Number of words.
    pub words: u32,
    /// Words the encoder saw (fewer when the window exceeds `max_subwords`).
    pub analysed_words: u32,
}

/// One sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Sentence {
    /// Sentence index in the document.
    pub index: u32,
    /// Window it belongs to.
    pub window: u32,
    /// Its range of the input.
    pub span: Span,
    /// Its words, within the window.
    pub words: WordSpan,
    /// Speaker, in conversations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    /// Sentence classes (dialogue acts and similar).
    #[serde(default)]
    pub cls: Vec<String>,
    /// Sentiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sentiment: Option<String>,
    /// False when the sentence extends past the analysed words.
    pub whole: bool,
}

/// One word with its linguistic layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Token {
    /// Window.
    pub window: u32,
    /// Word index within the window.
    pub i: u32,
    /// Surface form.
    pub text: String,
    /// Its range of the input.
    pub span: Span,
    /// Universal POS tag.
    pub pos: String,
    /// Lemma.
    pub lemma: String,
    /// Morphological features.
    pub morph: String,
    /// Head word index within the window (0: root; else index + 1).
    pub head: u32,
    /// Dependency relation.
    pub deprel: String,
    /// NER BIO tag.
    pub ner: String,
}

/// A semantic role frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Frame {
    /// Window.
    pub window: u32,
    /// Predicate word within the window.
    pub predicate: u32,
    /// Its arguments.
    pub args: Vec<RoleArg>,
}

/// An argument of a frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RoleArg {
    /// Role label (`ARG0`, `ARGM-TMP`, ...).
    pub role: String,
    /// Its words within the window.
    pub words: WordSpan,
    /// Its range of the input.
    pub span: Span,
}

/// A coreference chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CorefChain {
    /// Chain id (`c0`, ...).
    pub id: String,
    /// Window.
    pub window: u32,
    /// Mentions, as word spans within the window and input ranges.
    pub mentions: Vec<Mention>,
}

/// A mention of an entity or chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Mention {
    /// Window.
    pub window: u32,
    /// Words within the window.
    pub words: WordSpan,
    /// Range of the input.
    pub span: Span,
    /// Surface text.
    pub text: String,
}

/// An entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Entity {
    /// Stable id within the output (`e0`, ...).
    pub id: String,
    /// Entity type.
    #[serde(rename = "type")]
    pub kind: String,
    /// Its name: the first mention's text.
    pub text: String,
    /// A conversation participant.
    #[serde(default)]
    pub speaker: bool,
    /// Its mentions (none for a speaker).
    #[serde(default)]
    pub mentions: Vec<Mention>,
    /// Its typed value (`values` requests; `docs/values.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

/// Kind of a typed value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValueKind {
    /// A plain number (with a unit or none).
    Number,
    /// An amount of money.
    Money,
    /// A percent (`v` 0.2 for 20%) or percentage points (unit `pp`).
    Percent,
    /// A calendar date or range at a grain.
    Date,
    /// A period: a date range, a fiscal period, or a time with no date.
    Period,
    /// A length of time in a calendar unit.
    Duration,
}

/// A bound on a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Bound {
    /// Less than.
    Lt,
    /// At most.
    Le,
    /// More than.
    Gt,
    /// At least.
    Ge,
}

/// Grain of a date.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Grain {
    /// A day.
    Day,
    /// A month.
    Month,
    /// A quarter.
    Quarter,
    /// A half year.
    Half,
    /// A year.
    Year,
    /// A decade.
    Decade,
}

/// An inclusive calendar range (ISO 8601 dates).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DateRange {
    /// First day.
    pub start: String,
    /// Last day.
    pub end: String,
    /// Grain.
    pub grain: Grain,
}

/// A fiscal period (no calendar dates: fiscal years start in different months).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Fiscal {
    /// Fiscal year.
    pub year: i32,
    /// Half (1 or 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half: Option<u8>,
    /// Quarter (1 to 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quarter: Option<u8>,
}

/// A typed value parsed from an entity's text (`docs/values.md`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Value {
    /// Kind.
    pub kind: ValueKind,
    /// The value: number, money, percent (a fraction), duration (in `unit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v: Option<f64>,
    /// A range, low and high, instead of `v`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[f64; 2]>,
    /// ISO 4217 code (money), unit symbol (number), `pp`, calendar unit (duration), `x`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// Scale word as written ("million", "M", "bn").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_word: Option<String>,
    /// Calendar range (date, period).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<DateRange>,
    /// Fiscal period.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fiscal: Option<Fiscal>,
    /// Approximate ("about", "nearly").
    pub approx: bool,
    /// A bound ("more than", "up to").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
    /// Resolved against `reference_date`.
    pub relative: bool,
    /// A reading was chosen among several.
    pub ambiguous: bool,
    /// The characters the value came from.
    pub span: Span,
}

// Values compare by their bits where they are floats; outputs are compared
// for identity, never for numeric closeness.
impl Eq for Value {}

/// The verifier's judgement of a fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Verification {
    /// Probability the fact is supported.
    pub p: f64,
    /// Most probable verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
}

/// Where a fact is stated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Evidence {
    /// Window.
    pub window: u32,
    /// Sentence indices (document level).
    pub sentences: Vec<u32>,
    /// Range of the input covering the evidence.
    pub span: Span,
}

/// A fact between two entities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Fact {
    /// Stable id (`f0`, ...).
    pub id: String,
    /// Head entity id.
    pub head: String,
    /// Relation name.
    pub relation: String,
    /// Tail entity id.
    pub tail: String,
    /// Margin over the relation's threshold (rounded as the reference rounds it).
    pub margin: f64,
    /// Polarity.
    pub polarity: Polarity,
    /// Modality.
    pub modality: Modality,
    /// Entity holding the belief or statement, when not the author.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holder: Option<String>,
    /// Entity giving the time, when one is stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<String>,
    /// Where it is stated.
    pub evidence: Evidence,
    /// The verifier's judgement, when it decided the fact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<Verification>,
    /// Schema, route or open.
    pub source: FactSource,
}

/// An argument of an open fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OpenArgument {
    /// Surface text.
    pub text: String,
    /// Words within the window.
    pub words: WordSpan,
    /// Range of the input.
    pub span: Span,
    /// Entity id, when the argument is a known entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
}

/// The predicate of an open fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OpenPredicate {
    /// Surface text.
    pub text: String,
    /// Lemmatised form.
    pub lemma: String,
    /// Its words within the window.
    pub words: Vec<u32>,
}

/// The closest schema relation to an open fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NearestRelation {
    /// Relation name.
    pub name: String,
    /// Label-embedding similarity (rounded as the reference rounds it).
    pub similarity: f64,
}

/// A schema-free fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OpenFact {
    /// Stable id (`o0`, ...).
    pub id: String,
    /// Window.
    pub window: u32,
    /// Subject.
    pub subject: OpenArgument,
    /// Predicate.
    pub predicate: OpenPredicate,
    /// Object.
    pub object: OpenArgument,
    /// Polarity.
    pub polarity: Polarity,
    /// The modal word, when there is one (`may`, `will`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<String>,
    /// A time word attached to the predicate (`never`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<String>,
    /// Who holds the statement or belief, by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holder: Option<String>,
    /// Hedged by the context (absent when the verifier could not place it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hedged: Option<bool>,
    /// Which frame produced it (`srl:ARGM-LOC`, ...).
    pub source: String,
    /// Verifier probability, when verified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<f64>,
    /// Closest schema relation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_relation: Option<NearestRelation>,
}

/// Warning codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WarningCode {
    /// Words past `max_subwords` were not analysed.
    UnanalysedWords,
    /// A sentence longer than a window was cut.
    SentenceTruncated,
    /// A request limit was reached.
    LimitReached,
}

/// A warning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OutputWarning {
    /// What happened.
    pub code: WarningCode,
    /// Window, when it applies to one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    /// Range of the input affected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<Span>,
    /// Detail for people.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub message: String,
}

// ---------------------------------------------------------------------------
// The reference's per-window output (`kniv_v8.Kniv.analyse`), field for field.

/// One window of the reference's output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawWindow {
    /// The window's words.
    pub tokens: Vec<String>,
    /// Words the encoder saw.
    pub analysed_words: u32,
    /// Sentences as word ranges, with the speaker in conversations.
    pub sentences: Vec<RawSentence>,
    /// Per analysed word: POS, morph, lemma, head, deprel (linguistic requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<RawWord>>,
    /// NER spans of the window as `[type, start, end]` (words, end exclusive; linguistic requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ner: Option<Vec<(String, u32, u32)>>,
    /// SRL frames (linguistic requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub srl: Option<Vec<RawFrame>>,
    /// Sentence classes and sentiment (linguistic requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sentence_layers: Option<Vec<RawSentenceLayer>>,
    /// Coreference clusters of inclusive word spans (linguistic requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coref: Option<Vec<Vec<[u32; 2]>>>,
    /// Entities, speakers first in a conversation.
    pub entities: Vec<RawEntity>,
    /// Facts, entities by index.
    pub facts: Vec<RawFact>,
    /// Open facts (when requested).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_facts: Option<Vec<RawOpenFact>>,
}

/// A sentence of a raw window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawSentence {
    /// First word.
    pub start: u32,
    /// End word (exclusive).
    pub end: u32,
    /// Speaker, in conversations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// A word's linguistic layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawWord {
    /// POS.
    pub pos: String,
    /// Morphology.
    pub morph: String,
    /// Lemma.
    pub lemma: String,
    /// Head (0: root).
    pub head: u32,
    /// Dependency relation.
    pub deprel: String,
}

/// An SRL frame: predicate word and `[role, start, end]` arguments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawFrame {
    /// Predicate word.
    pub predicate: u32,
    /// Arguments as `[role, start, end]` (word range, end exclusive).
    pub args: Vec<(String, u32, u32)>,
}

/// Sentence classes and sentiment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawSentenceLayer {
    /// Classes over the threshold.
    pub cls: Vec<String>,
    /// Sentiment.
    pub sentiment: String,
    /// The whole sentence was analysed.
    pub whole: bool,
}

/// An entity of a raw window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawEntity {
    /// Type (`speaker` for a participant).
    #[serde(rename = "type")]
    pub kind: String,
    /// Name.
    pub text: String,
    /// Mention texts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mentions: Option<Vec<String>>,
    /// Mention word ranges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spans: Option<Vec<[u32; 2]>>,
    /// A participant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<bool>,
}

/// A fact of a raw window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawFact {
    /// Head entity index.
    pub head: u32,
    /// Relation name.
    pub relation: String,
    /// Tail entity index.
    pub tail: u32,
    /// Margin (3 decimals).
    pub margin: f64,
    /// Verifier probability (4 decimals), when it decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<f64>,
    /// Most probable verdict, when the verifier decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    /// Polarity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
    /// Modality.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<Modality>,
    /// Holder entity index.
    #[serde(default)]
    pub holder: Option<u32>,
    /// Time entity index.
    #[serde(default)]
    pub time: Option<u32>,
    /// Route or schema, when not the schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// An argument of a raw open fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawOpenArgument {
    /// Text.
    pub text: String,
    /// Word range.
    pub span: [u32; 2],
    /// Head word.
    pub head: u32,
    /// Normalised names used for matching.
    pub names: Vec<String>,
}

/// The predicate of a raw open fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawOpenPredicate {
    /// Text.
    pub text: String,
    /// Lemma.
    pub lemma: String,
    /// Word indices.
    pub words: Vec<u32>,
    /// A copula's or an apposition's phrase, as the label encoder reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phrase: Option<String>,
}

/// A raw open fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RawOpenFact {
    /// Subject.
    pub subject: RawOpenArgument,
    /// Object.
    pub object: RawOpenArgument,
    /// Predicate.
    pub predicate: RawOpenPredicate,
    /// Polarity.
    pub polarity: Polarity,
    /// The modal word, when there is one (`may`, `will`, ...).
    pub modality: Option<String>,
    /// A time word attached to the predicate (`never`, ...).
    pub time: Option<String>,
    /// Who holds the statement or belief, by name.
    pub holder: Option<String>,
    /// Frame that produced it.
    pub source: String,
    /// Verifier probability (absent without a verifier).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<f64>,
    /// Hedged (absent when the verifier could not place the fact).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hedged: Option<bool>,
    /// Closest schema relation (absent with no relations to compare).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_relation: Option<NearestRelation>,
}
