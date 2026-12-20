// SPDX-License-Identifier: Apache-2.0
//! Windows over a document: turns, speakers and paragraph breaks.
//!
//! Port of `windows.build_windows`, `runtime.windows` and `Document`:
//! - prose is split into paragraphs at `"\n\n"` (not CRLF pairs), a
//!   conversation into turns; blank units are dropped;
//! - each unit is split into sentences and words, and sentences are packed
//!   into windows of at most [`MAX_WORDS`] words without crossing a unit
//!   boundary inside a sentence;
//! - a sentence longer than a window keeps its first [`MAX_WORDS`] words and
//!   is reported as truncated.
//!
//! Every word keeps its source: the unit (paragraph or turn as given) and
//! its byte range in that unit's text.

use sha1::{Digest, Sha1};

use crate::provider::local_onnx::nlp_v8::vendor::core::{pystr, text};

/// Words per window (the reference's `max_tokens`).
pub const MAX_WORDS: usize = 512;

/// The input of an analysis.
#[derive(Debug, Clone, Copy)]
pub enum Input<'a> {
    /// Prose; paragraphs at blank lines.
    Text(&'a str),
    /// A conversation as `(speaker, text)` turns.
    Turns(&'a [(String, String)]),
}

/// Where a word came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Source {
    /// Index of the turn as given, or 0 for prose.
    pub turn: usize,
    /// Byte offset of the word in the text (prose) or in its turn's text.
    pub start: usize,
    /// Byte offset after the word.
    pub end: usize,
}

/// A window, field for field as the reference's window dict, plus word sources.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Window {
    /// `sha1("<doc_id>:<window_idx>")`, first 16 hex digits.
    pub window_id: String,
    /// Document id (`"doc"` for a single analysis).
    pub doc_id: String,
    /// `"text"` or `"conversation"`.
    pub domain: String,
    /// `"infer"`.
    pub source: String,
    /// Position of the window in the document.
    pub window_idx: usize,
    /// The words.
    pub tokens: Vec<String>,
    /// Sentences as `[start, end)` word ranges.
    pub sentence_spans: Vec<[usize; 2]>,
    /// The units the window's sentences come from, sorted, distinct.
    pub unit_idx: Vec<usize>,
    /// Per sentence: its unit (index among the kept, non-blank units).
    pub sentence_units: Vec<usize>,
    /// Per sentence: the speaker of its unit (conversations).
    pub sentence_speakers: Vec<Option<String>>,
    /// Number of words.
    pub n_tokens: usize,
    /// Per word: where it came from. Not part of the reference's dict.
    #[serde(skip)]
    pub sources: Vec<Source>,
}

/// A sentence cut to [`MAX_WORDS`] words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Truncation {
    /// The window holding the kept words.
    pub window_idx: usize,
    /// Turn index as given (0 for prose).
    pub turn: usize,
    /// Byte range of the dropped words in the text or turn.
    pub dropped: (usize, usize),
    /// Words in the sentence.
    pub words: usize,
}

/// The windows of a document and the sentences that had to be cut.
#[derive(Debug, Clone, Default)]
pub struct Windows {
    /// Windows in order.
    pub windows: Vec<Window>,
    /// Truncated sentences.
    pub truncated: Vec<Truncation>,
}

struct Unit<'a> {
    text: &'a str,
    /// Byte offset of `text` in the prose, or 0 in a turn.
    base: usize,
    turn: usize,
    speaker: Option<String>,
}

fn window_id(doc_id: &str, idx: usize) -> String {
    let digest = Sha1::digest(format!("{doc_id}:{idx}").as_bytes());
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// `runtime.windows`: `build_windows(doc, tokenize, max_tokens=512, min_tokens=1)`.
pub fn windows(input: Input<'_>) -> Windows {
    let (domain, units): (&str, Vec<Unit<'_>>) = match input {
        Input::Text(t) => {
            let mut base = 0usize;
            let mut units = Vec::new();
            for p in t.split("\n\n") {
                if !pystr::strip(p).is_empty() {
                    units.push(Unit {
                        text: p,
                        base,
                        turn: 0,
                        speaker: None,
                    });
                }
                base += p.len() + 2;
            }
            ("text", units)
        }
        Input::Turns(turns) => (
            "conversation",
            turns
                .iter()
                .enumerate()
                .filter(|(_, (_, u))| !pystr::strip(u).is_empty())
                .map(|(i, (s, u))| Unit {
                    text: u,
                    base: 0,
                    turn: i,
                    speaker: Some(s.clone()),
                })
                .collect(),
        ),
    };
    let doc_id = "doc";
    let mut out = Windows::default();
    let mut cur = Cur::default();
    for (ui, unit) in units.iter().enumerate() {
        for (soff, sent) in text::split_sentences(unit.text) {
            let mut toks = text::tokenize(sent);
            if toks.is_empty() {
                continue;
            }
            let mut cut = None;
            if toks.len() > MAX_WORDS {
                let at = unit.base + soff;
                let n = toks.len();
                cut = Some(((at + toks[MAX_WORDS].start, at + toks[n - 1].end), n));
                toks.truncate(MAX_WORDS);
            }
            if cur.tokens.len() + toks.len() > MAX_WORDS {
                cur.flush(doc_id, domain, &mut out.windows);
            }
            if let Some((dropped, words)) = cut {
                // the kept words go to the window now open
                out.truncated.push(Truncation {
                    window_idx: out.windows.len(),
                    turn: unit.turn,
                    dropped,
                    words,
                });
            }
            let start = cur.tokens.len();
            for t in toks {
                cur.sources.push(Source {
                    turn: unit.turn,
                    start: unit.base + soff + t.start,
                    end: unit.base + soff + t.end,
                });
                cur.tokens.push(t.text);
            }
            cur.spans.push([start, cur.tokens.len()]);
            cur.units.push(ui);
            cur.speakers.push(unit.speaker.clone());
        }
    }
    cur.flush(doc_id, domain, &mut out.windows);
    out
}

#[derive(Default)]
struct Cur {
    tokens: Vec<String>,
    sources: Vec<Source>,
    spans: Vec<[usize; 2]>,
    units: Vec<usize>,
    speakers: Vec<Option<String>>,
}

impl Cur {
    fn flush(&mut self, doc_id: &str, domain: &str, out: &mut Vec<Window>) {
        if !self.tokens.is_empty() {
            let idx = out.len();
            let mut unit_idx = self.units.clone();
            unit_idx.sort_unstable();
            unit_idx.dedup();
            out.push(Window {
                window_id: window_id(doc_id, idx),
                doc_id: doc_id.to_string(),
                domain: domain.to_string(),
                source: "infer".to_string(),
                window_idx: idx,
                n_tokens: self.tokens.len(),
                tokens: std::mem::take(&mut self.tokens),
                sentence_spans: std::mem::take(&mut self.spans),
                unit_idx,
                sentence_units: std::mem::take(&mut self.units),
                sentence_speakers: std::mem::take(&mut self.speakers),
                sources: std::mem::take(&mut self.sources),
            });
        }
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paragraphs_and_sources() {
        let t = "First one. Second one.\n\n\n\nAnd a third.";
        let w = windows(Input::Text(t));
        assert_eq!(w.windows.len(), 1);
        let win = &w.windows[0];
        assert_eq!(win.window_id, "f97f40c80839c105");
        assert_eq!(win.sentence_spans, [[0, 3], [3, 6], [6, 10]]);
        assert_eq!(win.sentence_units, [0, 0, 1]);
        for (tok, s) in win.tokens.iter().zip(&win.sources) {
            assert_eq!(&t[s.start..s.end], tok);
        }
    }

    #[test]
    fn long_sentence_is_cut() {
        let t = "word ".repeat(MAX_WORDS + 10);
        let w = windows(Input::Text(&t));
        assert_eq!(w.windows[0].n_tokens, MAX_WORDS);
        assert_eq!(w.truncated.len(), 1);
        assert_eq!(w.truncated[0].words, MAX_WORDS + 10);
    }
}
