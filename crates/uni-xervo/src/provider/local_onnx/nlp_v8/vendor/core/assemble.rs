// SPDX-License-Identifier: Apache-2.0
//! The schema 1.0 output, assembled from the raw per-window output.
//!
//! Implements `docs/output.md`: word ranges become input ranges through each
//! word's source, converted once into the caller's offset unit; ids are
//! numbered across windows in window order; facts get their evidence from
//! the closest pair of head and tail mentions; truncation and unanalysed
//! words become warnings. The raw windows are kept under `raw` on request.

use sha1::{Digest, Sha1};

use crate::provider::local_onnx::nlp_v8::vendor::core::error::Result;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{
    CorefChain, Entity, Evidence, Fact, FactSource, Frame, InputInfo, InputKind, Mention, Modality,
    ModelRef, OUTPUT_SCHEMA_VERSION, OffsetUnit, OpenArgument, OpenFact, OpenPredicate, Output,
    OutputWarning, Polarity, RawOpenArgument, RawWindow, RoleArg, Sentence, Span, Token,
    Verification, WarningCode, WindowInfo, WordSpan,
};
use crate::provider::local_onnx::nlp_v8::vendor::core::text::offsets::{OffsetMap, Unit};
use crate::provider::local_onnx::nlp_v8::vendor::core::window::{Input, MAX_WORDS, Window, Windows};

/// Everything the assembly needs besides the raw windows.
#[derive(Debug, Clone)]
pub struct Assembly<'a> {
    /// The input as analysed.
    pub input: Input<'a>,
    /// Its windows (with each word's source).
    pub windows: &'a Windows,
    /// The unit of every offset in the output.
    pub unit: OffsetUnit,
    /// The caller's document id; else a hash of the input.
    pub doc_id: Option<&'a str>,
    /// Model identity.
    pub model: ModelRef,
    /// Whether the request asked for the linguistic layers.
    pub linguistic: bool,
    /// Whether the request asked for open facts.
    pub open_facts: bool,
    /// Keep the raw windows under `raw`.
    pub keep_raw: bool,
}

/// The document id of an input: the first 16 hex digits of the SHA-1 of
/// its text, or of `speaker U+001F text U+001E` per turn.
pub fn doc_id(input: Input<'_>) -> String {
    let mut h = Sha1::new();
    match input {
        Input::Text(t) => h.update(t.as_bytes()),
        Input::Turns(ts) => {
            for (s, t) in ts {
                h.update(s.as_bytes());
                h.update("\u{1f}".as_bytes());
                h.update(t.as_bytes());
                h.update("\u{1e}".as_bytes());
            }
        }
    }
    h.finalize()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn u32_of(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(u32::MAX)
}

/// Byte offsets to the output unit, one map per turn.
struct Offsets {
    maps: Vec<OffsetMap>,
    unit: Unit,
    turns: bool,
}

impl Offsets {
    fn new(input: Input<'_>, unit: OffsetUnit) -> Self {
        let (maps, turns) = match input {
            Input::Text(t) => (vec![OffsetMap::new(t)], false),
            Input::Turns(ts) => (ts.iter().map(|(_, t)| OffsetMap::new(t)).collect(), true),
        };
        let unit = match unit {
            OffsetUnit::Utf8 => Unit::Byte,
            OffsetUnit::Codepoint => Unit::CodePoint,
            OffsetUnit::Utf16 => Unit::Utf16,
        };
        Self { maps, unit, turns }
    }

    fn at(&self, turn: usize, byte: usize) -> Result<u64> {
        let m = &self.maps[turn];
        Ok(m.convert(byte, Unit::Byte, self.unit)? as u64)
    }

    fn len(&self) -> u64 {
        self.maps.iter().map(|m| m.len(self.unit) as u64).sum()
    }

    fn span(&self, (t0, a): (usize, usize), (t1, b): (usize, usize)) -> Result<Span> {
        Ok(Span {
            turn: self.turns.then(|| u32_of(t0)),
            start: self.at(t0, a)?,
            end: self.at(t1, b)?,
            end_turn: (self.turns && t1 != t0).then(|| u32_of(t1)),
        })
    }

    /// The input range of words `[a, b)` of `w`; an empty range sits at the
    /// start of word `a` (or the end of the last word).
    fn words(&self, w: &Window, a: usize, b: usize) -> Result<Span> {
        let src = &w.sources;
        if src.is_empty() {
            return self.span((0, 0), (0, 0));
        }
        if b <= a {
            let p = src.get(a).map_or_else(
                || (src[src.len() - 1].turn, src[src.len() - 1].end),
                |s| (s.turn, s.start),
            );
            return self.span(p, p);
        }
        let (s, e) = (&src[a], &src[(b - 1).min(src.len() - 1)]);
        self.span((s.turn, s.start), (e.turn, e.end))
    }
}

fn ws(a: usize, b: usize) -> WordSpan {
    [u32_of(a), u32_of(b)]
}

/// The pair of `[a, b)` ranges, one from each list, closest together
/// (ties: the earliest), as one covering range.
fn closest(hs: &[[u32; 2]], ts: &[[u32; 2]]) -> Option<(usize, usize)> {
    let mut best: Option<(u32, [u32; 2], [u32; 2])> = None;
    for &h in hs {
        for &t in ts {
            let gap = t[0].saturating_sub(h[1]).max(h[0].saturating_sub(t[1]));
            let k = (gap, [h[0], t[0]], [h[1], t[1]]);
            if best.is_none_or(|b| k < b) {
                best = Some(k);
            }
        }
    }
    best.map(|(_, s, e)| (s[0].min(s[1]) as usize, e[0].max(e[1]) as usize))
}

/// Assembles the schema 1.0 output.
pub fn assemble(a: &Assembly<'_>, raw: Vec<RawWindow>) -> Result<Output> {
    let off = Offsets::new(a.input, a.unit);
    let doc = a.doc_id.map_or_else(|| doc_id(a.input), str::to_string);
    let (kind, speakers) = match a.input {
        Input::Text(_) => (InputKind::Text, Vec::new()),
        Input::Turns(ts) => {
            let mut sp: Vec<String> = Vec::new();
            for (s, _) in ts {
                if !sp.contains(s) {
                    sp.push(s.clone());
                }
            }
            (InputKind::Conversation, sp)
        }
    };
    let mut out = Output {
        schema_version: OUTPUT_SCHEMA_VERSION.to_string(),
        runtime_version: "0.1.0".to_string(),
        offsets: a.unit,
        model: a.model.clone(),
        input: InputInfo {
            kind,
            length: off.len(),
            doc_id: doc.clone(),
        },
        speakers,
        windows: Vec::with_capacity(raw.len()),
        sentences: Vec::new(),
        tokens: a.linguistic.then(Vec::new),
        srl: a.linguistic.then(Vec::new),
        coref: a.linguistic.then(Vec::new),
        entities: Vec::new(),
        facts: Vec::new(),
        open_facts: a.open_facts.then(Vec::new),
        warnings: Vec::new(),
        raw: None,
    };

    for (wi, (w, r)) in a.windows.windows.iter().zip(&raw).enumerate() {
        let wn = u32_of(wi);
        let n = w.tokens.len();
        let analysed = (r.analysed_words as usize).min(n);
        out.windows.push(WindowInfo {
            index: wn,
            id: format!("{doc}:{wi}"),
            span: off.words(w, 0, n)?,
            words: u32_of(n),
            analysed_words: u32_of(analysed),
        });

        // sentences, with their document indices
        let first_sentence = out.sentences.len();
        for (si, rs) in r.sentences.iter().enumerate() {
            let (s, e) = (rs.start as usize, rs.end as usize);
            let layer = r.sentence_layers.as_ref().and_then(|l| l.get(si));
            out.sentences.push(Sentence {
                index: u32_of(out.sentences.len()),
                window: wn,
                span: off.words(w, s, e)?,
                words: ws(s, e),
                speaker: rs.speaker.clone(),
                cls: layer.map(|l| l.cls.clone()).unwrap_or_default(),
                sentiment: layer.map(|l| l.sentiment.clone()),
                whole: layer.map_or(e <= analysed, |l| l.whole),
            });
        }
        let sentences_of = |a: usize, b: usize| -> Vec<u32> {
            r.sentences
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    let (s0, s1) = (s.start as usize, s.end as usize);
                    s0 < b.max(a + 1) && a < s1
                })
                .map(|(i, _)| u32_of(first_sentence + i))
                .collect()
        };

        // words and their layers
        if let (Some(tokens), Some(words)) = (out.tokens.as_mut(), r.words.as_ref()) {
            let mut ner = vec![String::from("O"); words.len()];
            for (t, s, e) in r.ner.iter().flatten() {
                for (k, i) in (*s as usize..(*e as usize).min(words.len())).enumerate() {
                    ner[i] = format!("{}-{t}", if k == 0 { "B" } else { "I" });
                }
            }
            for (i, (x, tag)) in words.iter().zip(ner).enumerate() {
                tokens.push(Token {
                    window: wn,
                    i: u32_of(i),
                    text: w.tokens[i].clone(),
                    span: off.words(w, i, i + 1)?,
                    pos: x.pos.clone(),
                    lemma: x.lemma.clone(),
                    morph: x.morph.clone(),
                    head: x.head,
                    deprel: x.deprel.clone(),
                    ner: tag,
                });
            }
        }
        if let (Some(srl), Some(frames)) = (out.srl.as_mut(), r.srl.as_ref()) {
            for f in frames {
                let mut args = Vec::with_capacity(f.args.len());
                for (role, s, e) in &f.args {
                    args.push(RoleArg {
                        role: role.clone(),
                        words: [*s, *e],
                        span: off.words(w, *s as usize, *e as usize)?,
                    });
                }
                srl.push(Frame {
                    window: wn,
                    predicate: f.predicate,
                    args,
                });
            }
        }
        if let (Some(coref), Some(chains)) = (out.coref.as_mut(), r.coref.as_ref()) {
            for c in chains {
                let mut mentions = Vec::with_capacity(c.len());
                for [s, e] in c {
                    let (s, e) = (*s as usize, *e as usize + 1);
                    mentions.push(Mention {
                        window: wn,
                        words: ws(s, e),
                        span: off.words(w, s, e)?,
                        text: w.tokens[s..e.min(n)].join(" "),
                    });
                }
                coref.push(CorefChain {
                    id: format!("c{}", coref.len()),
                    window: wn,
                    mentions,
                });
            }
        }

        // entities, numbered across windows
        let first_entity = out.entities.len();
        for e in &r.entities {
            let mut mentions = Vec::new();
            if let Some(spans) = &e.spans {
                for (k, [s, t]) in spans.iter().enumerate() {
                    let (s, t) = (*s as usize, *t as usize);
                    mentions.push(Mention {
                        window: wn,
                        words: ws(s, t),
                        span: off.words(w, s, t)?,
                        text: e
                            .mentions
                            .as_ref()
                            .and_then(|m| m.get(k).cloned())
                            .unwrap_or_else(|| w.tokens[s..t.min(n)].join(" ")),
                    });
                }
            }
            out.entities.push(Entity {
                id: format!("e{}", out.entities.len()),
                kind: e.kind.clone(),
                text: e.text.clone(),
                speaker: e.speaker.unwrap_or(false),
                mentions,
                value: None,
            });
        }
        let eid = |i: u32| format!("e{}", first_entity + i as usize);
        let spans_of = |i: u32| -> &[[u32; 2]] {
            r.entities
                .get(i as usize)
                .and_then(|e| e.spans.as_deref())
                .unwrap_or(&[])
        };

        for f in &r.facts {
            let (hs, ts) = (spans_of(f.head), spans_of(f.tail));
            let (s, e) = closest(hs, ts)
                .or_else(|| {
                    hs.first()
                        .or(ts.first())
                        .map(|x| (x[0] as usize, x[1] as usize))
                })
                .unwrap_or((0, n));
            out.facts.push(Fact {
                id: format!("f{}", out.facts.len()),
                head: eid(f.head),
                relation: f.relation.clone(),
                tail: eid(f.tail),
                margin: f.margin,
                polarity: f.polarity.unwrap_or(Polarity::Positive),
                modality: f.modality.unwrap_or(Modality::Asserted),
                holder: f.holder.map(eid),
                time: f.time.map(eid),
                evidence: Evidence {
                    window: wn,
                    sentences: sentences_of(s, e),
                    span: off.words(w, s, e)?,
                },
                verifier: f.verifier.map(|p| Verification {
                    p,
                    verdict: f.verdict.clone(),
                }),
                source: if f.source.as_deref() == Some("route") {
                    FactSource::Route
                } else {
                    FactSource::Schema
                },
            });
        }

        if let (Some(opens), Some(facts)) = (out.open_facts.as_mut(), r.open_facts.as_ref()) {
            let arg = |x: &RawOpenArgument| -> Result<OpenArgument> {
                let (s, e) = (x.span[0] as usize, x.span[1] as usize);
                let entity = r
                    .entities
                    .iter()
                    .position(|en| en.spans.iter().flatten().any(|m| *m == x.span))
                    .map(|i| eid(u32_of(i)));
                Ok(OpenArgument {
                    text: x.text.clone(),
                    words: x.span,
                    span: off.words(w, s, e)?,
                    entity,
                })
            };
            for f in facts {
                opens.push(OpenFact {
                    id: format!("o{}", opens.len()),
                    window: wn,
                    subject: arg(&f.subject)?,
                    predicate: OpenPredicate {
                        text: f.predicate.text.clone(),
                        lemma: f.predicate.lemma.clone(),
                        words: f.predicate.words.clone(),
                    },
                    object: arg(&f.object)?,
                    polarity: f.polarity,
                    modality: f.modality.clone(),
                    time: f.time.clone(),
                    holder: f.holder.clone(),
                    hedged: f.hedged,
                    source: f.source.clone(),
                    verifier: f.verifier,
                    nearest_relation: f.nearest_relation.clone(),
                });
            }
        }

        if analysed < n {
            out.warnings.push(OutputWarning {
                code: WarningCode::UnanalysedWords,
                window: Some(wn),
                span: Some(off.words(w, analysed, n)?),
                message: format!(
                    "{} of the window's {n} words are past the encoder's limit and were not analysed",
                    n - analysed
                ),
            });
        }
    }

    for t in &a.windows.truncated {
        let (s, e) = t.dropped;
        out.warnings.push(OutputWarning {
            code: WarningCode::SentenceTruncated,
            window: Some(u32_of(t.window_idx)),
            span: Some(off.span((t.turn, s), (t.turn, e))?),
            message: format!(
                "a sentence of {} words was cut to {MAX_WORDS}; the rest was not analysed",
                t.words
            ),
        });
    }
    out.warnings
        .sort_by_key(|x| (x.span.map(|s| (s.turn, s.start)), x.window));
    if a.keep_raw {
        out.raw = Some(raw);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn raw_of(w: &Window, analysed: usize) -> RawWindow {
        serde_json::from_value(json!({
            "tokens": w.tokens,
            "analysed_words": analysed,
            "sentences": w.sentence_spans.iter().map(|s| json!({"start": s[0], "end": s[1]})).collect::<Vec<_>>(),
            "entities": [],
            "facts": [],
        }))
        .unwrap()
    }

    fn run(input: Input<'_>, unit: OffsetUnit, analysed: usize) -> Output {
        let windows = crate::provider::local_onnx::nlp_v8::vendor::core::window::windows(input);
        let raw = windows
            .windows
            .iter()
            .map(|w| raw_of(w, analysed.min(w.tokens.len())))
            .collect();
        let a = Assembly {
            input,
            windows: &windows,
            unit,
            doc_id: None,
            model: ModelRef {
                name: "t".into(),
                version: "0".into(),
                precision: "fp32".into(),
            },
            linguistic: false,
            open_facts: false,
            keep_raw: false,
        };
        assemble(&a, raw).unwrap()
    }

    #[test]
    fn long_sentence_warns_over_the_dropped_words() {
        let text = format!("héllo {}.", vec!["w"; 600].join(" "));
        let out = run(Input::Text(&text), OffsetUnit::Codepoint, usize::MAX);
        let w: Vec<_> = out
            .warnings
            .iter()
            .filter(|w| w.code == WarningCode::SentenceTruncated)
            .collect();
        assert_eq!(w.len(), 1);
        let s = w[0].span.unwrap();
        assert_eq!(s.end, text.chars().count() as u64);
        assert!(s.start > 0 && s.start < s.end);
        assert_eq!(out.input.length, text.chars().count() as u64);
    }

    #[test]
    fn unanalysed_words_warn() {
        let out = run(Input::Text("one two three four."), OffsetUnit::Utf8, 2);
        let w = &out.warnings[0];
        assert_eq!(w.code, WarningCode::UnanalysedWords);
        assert_eq!(w.span.unwrap().start, 8);
        assert!(!out.sentences[0].whole);
    }

    #[test]
    fn conversation_windows_carry_turns() {
        let turns = vec![
            ("Ann".to_string(), "Hi there.".to_string()),
            (
                "Bob".to_string(),
                "Hello, Ann. 😀 Good to see you.".to_string(),
            ),
            ("Ann".to_string(), "Same.".to_string()),
        ];
        let out = run(Input::Turns(&turns), OffsetUnit::Utf16, usize::MAX);
        assert_eq!(out.speakers, ["Ann", "Bob"]);
        assert_eq!(out.input.kind, InputKind::Conversation);
        let ws = out.windows[0].span;
        assert_eq!((ws.turn, ws.end_turn), (Some(0), Some(2)));
        assert_eq!(ws.end, 5);
        for s in &out.sentences {
            assert!(s.span.turn.is_some() && s.span.end_turn.is_none());
        }
        // "Hello, Ann. 😀 Good to see you.": the emoji is two UTF-16 units
        let t1 = out
            .sentences
            .iter()
            .find(|s| s.span.turn == Some(1))
            .unwrap();
        assert_eq!((t1.span.start, t1.span.end), (0, 31));
        assert_eq!(out.input.length, 9 + 31 + 5);
    }

    #[test]
    fn doc_id_is_stable_and_input_specific() {
        assert_eq!(doc_id(Input::Text("a")), doc_id(Input::Text("a")));
        assert_ne!(doc_id(Input::Text("a")), doc_id(Input::Text("b")));
        assert_eq!(doc_id(Input::Text("a")).len(), 16);
    }

    #[test]
    fn closest_mentions() {
        assert_eq!(closest(&[[0, 1], [10, 12]], &[[13, 14]]), Some((10, 14)));
        assert_eq!(closest(&[[5, 6]], &[[0, 1], [8, 9]]), Some((5, 9)));
        assert_eq!(closest(&[], &[[0, 1]]), None);
    }
}
