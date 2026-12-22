// SPDX-License-Identifier: Apache-2.0
// Copyright 2024-2026 Dragonscale Team

//! kniv's per-window output to [`NlpResult`] (§5.9).
//!
//! Every v8 result fills the fields a v7 result fills, so readers of
//! `tokens`, `sentences`, `frames`, `speech_acts`, `entities` and `windows`
//! work unchanged. The source is kniv's per-window form (what
//! `Kniv::run_raw_with` returns, and what `Output::raw` keeps), read with
//! the windows kniv built for the same input:
//!
//! - its indices are window-local, as [`NlpWindow`]'s are, so a fact's
//!   head, tail, holder and time are entity indices as they stand, with no
//!   id conversion;
//! - every word is there, analysed or not, and every entity, including a
//!   conversation's speakers, which have no mention to carry a window in
//!   the assembled output.
//!
//! Byte offsets come from the windows: into the text for prose, into the
//! word's turn for a conversation.
//!
//! Layers kniv computed but the request did not ask for are left out, as
//! the v7 path leaves them out.

use super::vendor::core::output::{Modality, Polarity, RawWindow};
use super::vendor::core::window::{Input, Window, Windows};
use crate::traits::{
    DepLink, FactModality, FactPolarity, NerEntity, NlpEntity, NlpFact, NlpFactSource, NlpResult,
    NlpSentence, NlpTasks, NlpToken, NlpWindow, SpeechAct, SrlFrame, SrlRole, WindowFrame,
    WindowSentence, WordAnalysis, WordSpan,
};

/// Project kniv's windows of `input` onto an [`NlpResult`] for `tasks`.
///
/// `raw` holds one entry per window of `windows`, in order.
pub(super) fn project(
    input: Input<'_>,
    windows: &Windows,
    raw: &[RawWindow],
    tasks: NlpTasks,
) -> NlpResult {
    let tasks = tasks.expanded();
    let mut out = NlpResult::default();
    let mut token_base = 0usize;
    for (win, r) in windows.windows.iter().zip(raw) {
        let analysed = window(win, r, tasks);
        flatten(input, win, r, &analysed, tasks, token_base, &mut out);
        token_base += win.tokens.len();
        out.windows.push(analysed);
    }
    out
}

fn polarity(p: Option<Polarity>) -> FactPolarity {
    match p {
        Some(Polarity::Negative) => FactPolarity::Negative,
        Some(Polarity::Positive) | None => FactPolarity::Positive,
    }
}

fn modality(m: Option<Modality>) -> FactModality {
    match m {
        Some(Modality::Asserted) | None => FactModality::Asserted,
        Some(Modality::Hypothetical) => FactModality::Hypothetical,
        Some(Modality::Planned) => FactModality::Planned,
        Some(Modality::Desired) => FactModality::Desired,
        Some(Modality::Questioned) => FactModality::Questioned,
        Some(Modality::Reported) => FactModality::Reported,
    }
}

fn idx(v: u32) -> usize {
    v as usize
}

/// One [`NlpWindow`] from kniv's window `r`.
fn window(win: &Window, r: &RawWindow, tasks: NlpTasks) -> NlpWindow {
    let analysed_words = idx(r.analysed_words).min(win.tokens.len());
    let sentences = r
        .sentences
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let layer = r.sentence_layers.as_ref().and_then(|l| l.get(i));
            WindowSentence {
                start: idx(s.start),
                end: idx(s.end),
                unit: win.sentence_units.get(i).copied().unwrap_or(0),
                speaker: s.speaker.clone(),
                cls: if tasks.contains(NlpTasks::CLS) {
                    layer.map(|l| l.cls.clone()).unwrap_or_default()
                } else {
                    Vec::new()
                },
                // v8 output keeps the labels, not the scores
                cls_scores: Vec::new(),
                sentiment: layer
                    .filter(|_| tasks.contains(NlpTasks::SENTIMENT))
                    .map(|l| l.sentiment.clone()),
                whole: layer.map_or(idx(s.end) <= analysed_words, |l| l.whole),
            }
        })
        .collect();
    let words = r
        .words
        .iter()
        .flatten()
        .map(|w| WordAnalysis {
            pos: tasks.contains(NlpTasks::POS).then(|| w.pos.clone()),
            morph: tasks.contains(NlpTasks::MORPH).then(|| w.morph.clone()),
            lemma: tasks.contains(NlpTasks::LEMMA).then(|| w.lemma.clone()),
            head: tasks.contains(NlpTasks::DEP).then_some(idx(w.head)),
            deprel: tasks.contains(NlpTasks::DEP).then(|| w.deprel.clone()),
        })
        .collect();
    let ner = if tasks.contains(NlpTasks::NER) {
        r.ner
            .iter()
            .flatten()
            .map(|(label, s, e)| WordSpan {
                label: label.clone(),
                start: idx(*s),
                end: idx(*e),
            })
            .collect()
    } else {
        Vec::new()
    };
    let srl = if tasks.contains(NlpTasks::SRL) {
        r.srl
            .iter()
            .flatten()
            .map(|f| WindowFrame {
                predicate: idx(f.predicate),
                args: f
                    .args
                    .iter()
                    .map(|(label, s, e)| WordSpan {
                        label: label.clone(),
                        start: idx(*s),
                        end: idx(*e),
                    })
                    .collect(),
            })
            .collect()
    } else {
        Vec::new()
    };
    // kniv's chains are inclusive word spans, as NlpWindow::coref is
    let coref = if tasks.contains(NlpTasks::COREF) {
        r.coref
            .iter()
            .flatten()
            .map(|c| c.iter().map(|[s, e]| (idx(*s), idx(*e))).collect())
            .collect()
    } else {
        Vec::new()
    };
    let entities = if tasks.contains(NlpTasks::ENTITIES) {
        r.entities
            .iter()
            .map(|e| NlpEntity {
                ty: e.kind.clone(),
                text: e.text.clone(),
                speaker: e.speaker.unwrap_or(false),
                mentions: e.mentions.clone().unwrap_or_default(),
                spans: e
                    .spans
                    .iter()
                    .flatten()
                    .map(|[s, t]| (idx(*s), idx(*t)))
                    .collect(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let facts = if tasks.contains(NlpTasks::FACTS) {
        r.facts
            .iter()
            .map(|f| NlpFact {
                head: idx(f.head),
                tail: idx(f.tail),
                relation: f.relation.clone(),
                margin: f.margin as f32,
                polarity: polarity(f.polarity),
                modality: modality(f.modality),
                holder: f.holder.map(idx),
                time: f.time.map(idx),
                // kniv marks route facts; the rest come from the schema,
                // as its assembled output reads them
                source: if f.source.as_deref() == Some("route") {
                    NlpFactSource::Route
                } else {
                    NlpFactSource::Schema
                },
            })
            .collect()
    } else {
        Vec::new()
    };
    NlpWindow {
        tokens: win.tokens.clone(),
        analysed_words,
        sentences,
        words,
        ner,
        srl,
        coref,
        entities,
        facts,
    }
}

/// The input's own bytes for words `[s, e)` of `win`, falling back to the
/// words joined with spaces when they cannot be sliced.
fn surface(input: Input<'_>, win: &Window, s: usize, e: usize) -> String {
    let (Some(first), Some(last)) = (
        win.sources.get(s),
        e.checked_sub(1).and_then(|l| win.sources.get(l)),
    ) else {
        return String::new();
    };
    let text = match input {
        Input::Text(t) => Some(t),
        Input::Turns(ts) if first.turn == last.turn => ts.get(first.turn).map(|(_, t)| t.as_str()),
        Input::Turns(_) => None,
    };
    if let Some(slice) = text.and_then(|t| t.get(first.start..last.end)) {
        return slice.to_string();
    }
    win.tokens[s..e.min(win.tokens.len())].join(" ")
}

/// Append window `win`'s part of the v1-shaped fields to `out`.
fn flatten(
    input: Input<'_>,
    win: &Window,
    r: &RawWindow,
    analysed: &NlpWindow,
    tasks: NlpTasks,
    token_base: usize,
    out: &mut NlpResult,
) {
    // Per-word BIO tags from the window's NER spans, as v7 rebuilds them.
    let mut ner_tags: Vec<Option<String>> = vec![None; win.tokens.len()];
    for span in &analysed.ner {
        for i in span.start..span.end.min(ner_tags.len()) {
            let prefix = if i == span.start { "B" } else { "I" };
            ner_tags[i] = Some(format!("{prefix}-{}", span.label));
        }
    }
    let words = r.words.as_deref().unwrap_or_default();
    for (i, text) in win.tokens.iter().enumerate() {
        let source = win.sources.get(i);
        let word = words.get(i);
        out.tokens.push(NlpToken {
            text: text.clone(),
            start: source.map_or(0, |s| s.start),
            end: source.map_or(0, |s| s.end),
            pos: word
                .filter(|_| tasks.contains(NlpTasks::POS))
                .map(|w| w.pos.clone()),
            ner: ner_tags[i].clone(),
            dep: word
                .filter(|_| tasks.contains(NlpTasks::DEP))
                .map(|w| DepLink {
                    // kniv: 0 is the root, otherwise a 1-based word of the window
                    head: (w.head > 0).then(|| token_base + idx(w.head) - 1),
                    relation: w.deprel.clone(),
                }),
            word_index: token_base + i,
        });
    }

    for sentence in &analysed.sentences {
        if sentence.end <= sentence.start {
            continue;
        }
        let (first, last) = (
            win.sources.get(sentence.start),
            win.sources.get(sentence.end - 1),
        );
        out.sentences.push(NlpSentence {
            token_range: (token_base + sentence.start, token_base + sentence.end - 1),
            start: first.map_or(0, |s| s.start),
            end: last.map_or(0, |s| s.end),
        });
        // Labels only: v8 output keeps no dialogue-act scores (O7).
        if tasks.contains(NlpTasks::CLS) && r.sentence_layers.is_some() {
            out.speech_acts.push(SpeechAct {
                sentence_index: out.sentences.len() - 1,
                label: sentence
                    .cls
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "NONE".to_string()),
                confidence: 0.0,
                scores: Vec::new(),
            });
        }
    }

    for frame in &analysed.srl {
        out.frames.push(SrlFrame {
            predicate_token: token_base + frame.predicate,
            predicate_sense: None,
            roles: frame
                .args
                .iter()
                .filter(|a| a.end > a.start)
                .map(|a| SrlRole {
                    span: (token_base + a.start, token_base + a.end - 1),
                    label: a.label.clone(),
                })
                .collect(),
        });
    }

    for span in &analysed.ner {
        if span.end <= span.start {
            continue;
        }
        let end = span.end.min(win.tokens.len());
        out.entities.push(NerEntity {
            text: surface(input, win, span.start, end),
            label: span.label.clone(),
            token_span: (token_base + span.start, token_base + end - 1),
            char_span: (
                win.sources.get(span.start).map_or(0, |s| s.start),
                win.sources.get(end - 1).map_or(0, |s| s.end),
            ),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::vendor::core::output::{
        RawEntity, RawFact, RawFrame, RawSentenceLayer, RawWord,
    };
    use super::super::vendor::core::window::windows;
    use super::*;

    const PROSE: &str = "Ada Lovelace lives in London.\n\nShe wrote notes in 1843.";

    /// kniv's windows of `input`, cut so that each sentence has a window of
    /// its own, as a long input would be cut at 512 words.
    fn one_window_per_sentence(input: Input<'_>) -> Windows {
        let mut out = Windows::default();
        for win in windows(input).windows {
            for (i, span) in win.sentence_spans.iter().enumerate() {
                let [s, e] = *span;
                let idx = out.windows.len();
                out.windows.push(Window {
                    window_idx: idx,
                    n_tokens: e - s,
                    tokens: win.tokens[s..e].to_vec(),
                    sentence_spans: vec![[0, e - s]],
                    unit_idx: vec![win.sentence_units[i]],
                    sentence_units: vec![win.sentence_units[i]],
                    sentence_speakers: vec![win.sentence_speakers[i].clone()],
                    sources: win.sources[s..e].to_vec(),
                    ..win.clone()
                });
            }
        }
        out
    }

    fn words_of(win: &Window, heads: &[u32]) -> Vec<RawWord> {
        win.tokens
            .iter()
            .zip(heads)
            .map(|(t, h)| RawWord {
                pos: if t == "." { "PUNCT" } else { "X" }.to_string(),
                morph: "_".to_string(),
                lemma: t.to_lowercase(),
                head: *h,
                deprel: if *h == 0 { "root" } else { "dep" }.to_string(),
            })
            .collect()
    }

    fn sentences_of(win: &Window) -> Vec<super::super::vendor::core::output::RawSentence> {
        win.sentence_spans
            .iter()
            .zip(&win.sentence_speakers)
            .map(|(s, sp)| super::super::vendor::core::output::RawSentence {
                start: s[0] as u32,
                end: s[1] as u32,
                speaker: sp.clone(),
            })
            .collect()
    }

    fn layers(n: usize, cls: &str) -> Option<Vec<RawSentenceLayer>> {
        Some(
            (0..n)
                .map(|_| RawSentenceLayer {
                    cls: vec![cls.to_string()],
                    sentiment: "neutral".to_string(),
                    whole: true,
                })
                .collect(),
        )
    }

    /// kniv's per-window output for [`PROSE`], with every layer.
    fn prose() -> (Windows, Vec<RawWindow>) {
        let ws = one_window_per_sentence(Input::Text(PROSE));
        assert_eq!(ws.windows.len(), 2);
        let w0 = &ws.windows[0];
        let w1 = &ws.windows[1];
        assert_eq!(w0.tokens, ["Ada", "Lovelace", "lives", "in", "London", "."]);
        assert_eq!(w1.tokens, ["She", "wrote", "notes", "in", "1843", "."]);
        let raw = vec![
            RawWindow {
                tokens: w0.tokens.clone(),
                analysed_words: 6,
                sentences: sentences_of(w0),
                words: Some(words_of(w0, &[2, 3, 0, 5, 3, 3])),
                ner: Some(vec![("PERSON".into(), 0, 2), ("GPE".into(), 4, 5)]),
                srl: Some(vec![RawFrame {
                    predicate: 2,
                    args: vec![("ARG0".into(), 0, 2), ("ARGM-LOC".into(), 3, 5)],
                }]),
                sentence_layers: layers(1, "Inform"),
                coref: Some(vec![vec![[0, 1]]]),
                entities: vec![
                    RawEntity {
                        kind: "person".into(),
                        text: "Ada Lovelace".into(),
                        mentions: Some(vec!["Ada Lovelace".into()]),
                        spans: Some(vec![[0, 2]]),
                        speaker: None,
                    },
                    RawEntity {
                        kind: "location".into(),
                        text: "London".into(),
                        mentions: Some(vec!["London".into()]),
                        spans: Some(vec![[4, 5]]),
                        speaker: None,
                    },
                ],
                facts: vec![RawFact {
                    head: 0,
                    relation: "lives in".into(),
                    tail: 1,
                    margin: 2.5,
                    verifier: Some(0.9),
                    verdict: None,
                    polarity: Some(Polarity::Positive),
                    modality: Some(Modality::Asserted),
                    holder: None,
                    time: None,
                    source: None,
                }],
                open_facts: None,
            },
            RawWindow {
                tokens: w1.tokens.clone(),
                analysed_words: 6,
                sentences: sentences_of(w1),
                words: Some(words_of(w1, &[2, 0, 2, 5, 2, 2])),
                ner: Some(vec![("DATE".into(), 4, 5)]),
                srl: Some(Vec::new()),
                sentence_layers: layers(1, "Inform"),
                coref: Some(Vec::new()),
                entities: vec![
                    RawEntity {
                        kind: "person".into(),
                        text: "She".into(),
                        mentions: Some(vec!["She".into()]),
                        spans: Some(vec![[0, 1]]),
                        speaker: None,
                    },
                    RawEntity {
                        kind: "work".into(),
                        text: "notes".into(),
                        mentions: Some(vec!["notes".into()]),
                        spans: Some(vec![[2, 3]]),
                        speaker: None,
                    },
                    RawEntity {
                        kind: "date".into(),
                        text: "1843".into(),
                        mentions: Some(vec!["1843".into()]),
                        spans: Some(vec![[4, 5]]),
                        speaker: None,
                    },
                ],
                facts: vec![RawFact {
                    head: 0,
                    relation: "author of".into(),
                    tail: 1,
                    margin: 1.25,
                    verifier: None,
                    verdict: None,
                    polarity: Some(Polarity::Negative),
                    modality: Some(Modality::Reported),
                    holder: Some(0),
                    time: Some(2),
                    source: Some("route".into()),
                }],
                open_facts: None,
            },
        ];
        (ws, raw)
    }

    #[test]
    fn tokens_are_numbered_across_windows_with_byte_offsets() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::ALL);
        let texts: Vec<&str> = r.tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "Ada", "Lovelace", "lives", "in", "London", ".", "She", "wrote", "notes", "in",
                "1843", "."
            ]
        );
        assert_eq!(
            r.tokens.iter().map(|t| t.word_index).collect::<Vec<_>>(),
            (0..12).collect::<Vec<_>>()
        );
        for t in &r.tokens {
            assert_eq!(PROSE.get(t.start..t.end), Some(t.text.as_str()), "{t:?}");
        }
        assert_eq!(r.sentences.len(), 2);
        assert_eq!(r.sentences[1].token_range, (6, 11));
        assert_eq!(
            PROSE.get(r.sentences[1].start..r.sentences[1].end),
            Some("She wrote notes in 1843.")
        );
        assert_eq!(r.windows.len(), 2);
    }

    #[test]
    fn heads_become_global_token_indices() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::ALL);
        assert_eq!(r.tokens[2].dep.as_ref().unwrap().head, None, "root");
        assert_eq!(r.tokens[0].dep.as_ref().unwrap().head, Some(1));
        // window 2, word 0: head 2 (1-based) is that window's word 1, token 7
        assert_eq!(r.tokens[6].dep.as_ref().unwrap().head, Some(7));
        assert_eq!(r.tokens[6].dep.as_ref().unwrap().relation, "dep");
        // the window keeps kniv's own convention
        assert_eq!(r.windows[1].words[0].head, Some(2));
    }

    #[test]
    fn ner_spans_become_bio_tags_and_merged_entities() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::ALL);
        assert_eq!(r.tokens[0].ner.as_deref(), Some("B-PERSON"));
        assert_eq!(r.tokens[1].ner.as_deref(), Some("I-PERSON"));
        assert_eq!(r.tokens[2].ner, None);
        assert_eq!(r.tokens[10].ner.as_deref(), Some("B-DATE"));
        let ents: Vec<(&str, &str, (usize, usize))> = r
            .entities
            .iter()
            .map(|e| (e.text.as_str(), e.label.as_str(), e.token_span))
            .collect();
        assert_eq!(
            ents,
            [
                ("Ada Lovelace", "PERSON", (0, 1)),
                ("London", "GPE", (4, 4)),
                ("1843", "DATE", (10, 10))
            ]
        );
        assert_eq!(r.entities[0].char_span, (0, 12));
    }

    #[test]
    fn frames_and_speech_acts() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::ALL);
        assert_eq!(r.frames.len(), 1);
        assert_eq!(r.frames[0].predicate_token, 2);
        assert_eq!(r.frames[0].roles[0].span, (0, 1));
        assert_eq!(r.frames[0].roles[1].span, (3, 4));
        assert_eq!(r.frames[0].roles[1].label, "ARGM-LOC");
        assert_eq!(r.speech_acts.len(), 2);
        assert_eq!(r.speech_acts[1].sentence_index, 1);
        assert_eq!(r.speech_acts[1].label, "Inform");
        assert!(r.speech_acts[1].scores.is_empty(), "v8 keeps no scores");
    }

    #[test]
    fn facts_keep_window_local_entity_indices_and_attributes() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::ALL);
        let w0 = &r.windows[0];
        assert_eq!(w0.entities.len(), 2);
        assert_eq!(w0.facts.len(), 1);
        let f = &w0.facts[0];
        assert_eq!((f.head, f.tail), (0, 1));
        assert_eq!(w0.entities[f.tail].text, "London");
        assert!((f.margin - 2.5).abs() < 1e-6);
        assert_eq!(f.source, NlpFactSource::Schema);

        let w1 = &r.windows[1];
        let f = &w1.facts[0];
        assert_eq!(w1.entities[f.head].text, "She");
        assert_eq!(w1.entities[f.tail].text, "notes");
        assert_eq!(f.polarity, FactPolarity::Negative);
        assert_eq!(f.modality, FactModality::Reported);
        assert_eq!(f.holder, Some(0));
        assert_eq!(f.time.map(|t| w1.entities[t].text.as_str()), Some("1843"));
        assert_eq!(f.source, NlpFactSource::Route);
        assert_eq!(w1.entities[2].spans, [(4, 5)]);
    }

    #[test]
    fn coref_chains_stay_inclusive() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::ALL);
        assert_eq!(r.windows[0].coref, [vec![(0, 1)]]);
    }

    #[test]
    fn unrequested_layers_are_left_out() {
        let (ws, raw) = prose();
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::NER);
        assert!(r.tokens.iter().all(|t| t.pos.is_none() && t.dep.is_none()));
        assert_eq!(r.tokens[0].ner.as_deref(), Some("B-PERSON"));
        assert!(r.frames.is_empty());
        assert!(r.speech_acts.is_empty());
        let w = &r.windows[0];
        assert!(w.words.iter().all(|x| x.pos.is_none() && x.head.is_none()));
        assert!(w.srl.is_empty() && w.coref.is_empty());
        assert!(w.entities.is_empty() && w.facts.is_empty());
        assert!(
            w.sentences
                .iter()
                .all(|s| s.cls.is_empty() && s.sentiment.is_none())
        );

        // FACTS implies ENTITIES
        let r = project(Input::Text(PROSE), &ws, &raw, NlpTasks::FACTS);
        assert_eq!(r.windows[0].entities.len(), 2);
        assert_eq!(r.windows[0].facts.len(), 1);
        assert!(r.entities.is_empty(), "no NER spans without NER");
        // tokens are there even without any linguistic layer
        assert_eq!(r.tokens.len(), 12);
    }

    #[test]
    fn a_conversation_has_turn_relative_offsets_and_speakers() {
        let turns = vec![
            ("ann".to_string(), "I live in Lisbon.".to_string()),
            ("bo".to_string(), "I moved to Porto.".to_string()),
        ];
        let input = Input::Turns(&turns);
        let ws = one_window_per_sentence(input);
        assert_eq!(ws.windows.len(), 2);
        let raw: Vec<RawWindow> = ws
            .windows
            .iter()
            .enumerate()
            .map(|(wi, w)| RawWindow {
                tokens: w.tokens.clone(),
                analysed_words: w.tokens.len() as u32,
                sentences: sentences_of(w),
                words: None,
                ner: Some(vec![("GPE".into(), 3, 4)]),
                srl: None,
                sentence_layers: None,
                coref: None,
                // the speakers come first, in order of first appearance
                entities: vec![
                    RawEntity {
                        kind: "speaker".into(),
                        text: "ann".into(),
                        mentions: None,
                        spans: None,
                        speaker: Some(true),
                    },
                    RawEntity {
                        kind: "speaker".into(),
                        text: "bo".into(),
                        mentions: None,
                        spans: None,
                        speaker: Some(true),
                    },
                    RawEntity {
                        kind: "location".into(),
                        text: w.tokens[3].clone(),
                        mentions: Some(vec![w.tokens[3].clone()]),
                        spans: Some(vec![[3, 4]]),
                        speaker: None,
                    },
                ],
                facts: vec![RawFact {
                    head: wi as u32,
                    relation: "lives in".into(),
                    tail: 2,
                    margin: 1.0,
                    verifier: None,
                    verdict: None,
                    polarity: None,
                    modality: None,
                    holder: Some(wi as u32),
                    time: None,
                    source: None,
                }],
                open_facts: None,
            })
            .collect();
        let r = project(input, &ws, &raw, NlpTasks::NER | NlpTasks::FACTS);
        // offsets are into each word's own turn
        assert_eq!((r.tokens[3].start, r.tokens[3].end), (10, 16));
        assert_eq!((r.tokens[8].start, r.tokens[8].end), (11, 16));
        assert_eq!(r.entities[1].text, "Porto");
        assert_eq!(r.windows[0].sentences[0].speaker.as_deref(), Some("ann"));
        assert_eq!(r.windows[1].sentences[0].speaker.as_deref(), Some("bo"));
        assert_eq!(r.windows[1].sentences[0].unit, 1);
        let w1 = &r.windows[1];
        assert!(w1.entities[1].speaker);
        assert_eq!(w1.entities[w1.facts[0].head].text, "bo");
        assert_eq!(w1.facts[0].holder, Some(1));
        assert_eq!(w1.facts[0].polarity, FactPolarity::Positive);
        assert_eq!(w1.facts[0].modality, FactModality::Asserted);
    }

    #[test]
    fn every_kniv_modality_maps_one_to_one() {
        for (k, ours) in [
            (Modality::Asserted, FactModality::Asserted),
            (Modality::Hypothetical, FactModality::Hypothetical),
            (Modality::Planned, FactModality::Planned),
            (Modality::Desired, FactModality::Desired),
            (Modality::Questioned, FactModality::Questioned),
            (Modality::Reported, FactModality::Reported),
        ] {
            assert_eq!(modality(Some(k)), ours);
            // the names are kniv's, too
            assert_eq!(
                serde_json::to_value(k).unwrap(),
                serde_json::Value::from(ours.as_str())
            );
        }
        for (k, ours) in [
            (Polarity::Positive, FactPolarity::Positive),
            (Polarity::Negative, FactPolarity::Negative),
        ] {
            assert_eq!(polarity(Some(k)), ours);
            assert_eq!(
                serde_json::to_value(k).unwrap(),
                serde_json::Value::from(ours.as_str())
            );
        }
    }
}
