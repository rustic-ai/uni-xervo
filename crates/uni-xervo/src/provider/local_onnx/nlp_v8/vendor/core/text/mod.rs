// SPDX-License-Identifier: Apache-2.0
//! Word tokenisation and sentence splitting.
//!
//! Port of `windows.tokenize`, `split_sentences`, `_no_split_after` and the
//! abbreviation list. Python `\w`, `\s`, `\d`, `str.split()`, `strip()` and
//! `isupper` semantics come from [`crate::provider::local_onnx::nlp_v8::vendor::core::pystr`]'s tables; `(?i)` clitic
//! matching uses Python's case folds. Every token and sentence keeps its
//! byte offset in the text it came from.

pub mod offsets;

use std::sync::LazyLock;

use regex::Regex;

use crate::provider::local_onnx::nlp_v8::vendor::core::pystr;

const CLITICS: [&str; 7] = ["n't", "'s", "'re", "'ve", "'ll", "'d", "'m"];

/// Abbreviations a sentence does not end after (`windows._NO_SPLIT`).
const NO_SPLIT: [&str; 45] = [
    "Mr", "Mrs", "Ms", "Dr", "Prof", "Gen", "Col", "Lt", "Sgt", "Capt", "Cmdr", "Adm", "Maj",
    "Rep", "Sen", "Gov", "Pres", "Rev", "Hon", "St", "Mt", "Ft", "Sr", "Jr", "Jan", "Feb", "Mar",
    "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec", "No", "Nos", "vs", "Fig",
    "approx", "Vol", "pp", "Ave", "Blvd",
];

/// Abbreviations kept whole with their period besides `NO_SPLIT` (`_ABBREV`).
const ABBREV_EXTRA: [&str; 39] = [
    "Inc", "Corp", "Co", "Ltd", "Bros", "etc", "Ala", "Ariz", "Ark", "Calif", "Colo", "Conn",
    "Del", "Fla", "Ga", "Ill", "Ind", "Kan", "Ky", "La", "Md", "Mass", "Mich", "Minn", "Miss",
    "Mo", "Mont", "Neb", "Nev", "Okla", "Ore", "Pa", "Tenn", "Tex", "Va", "Vt", "Wash", "Wis",
    "Wyo",
];

struct Classes {
    urlish: Regex,
    token: Regex,
    acronym_token: Regex,
    acronym_word: Regex,
    abbrev_by_len: Vec<&'static str>,
}

static RE: LazyLock<Classes> = LazyLock::new(|| {
    let (w, s, d) = pystr::re_classes();
    let mut abbrev_by_len: Vec<&'static str> = NO_SPLIT
        .iter()
        .chain(ABBREV_EXTRA.iter())
        .copied()
        .collect();
    // the reference's alternation: longest first (two of one length cannot both match)
    abbrev_by_len.sort_by_key(|a| std::cmp::Reverse(a.len()));
    let re = |p: &str| Regex::new(p).unwrap_or_else(|e| panic!("text regex {p}: {e}"));
    Classes {
        urlish: re(&format!(
            r"^(?:(?:https?://|www\.)[^{s}]+|[^{s}]+@[^{s}]+\.[{w}]+)$"
        )),
        token: re(&format!(
            r"^(?:[{d}]+(?:[.,][{d}]+)*(?:%|st|nd|rd|th)?|[{w}]+(?:[-'][{w}]+)*|\.\.\.|[^{w}{s}])"
        )),
        acronym_token: re(r"^(?:[A-Za-z]\.){2,}"),
        acronym_word: re(r"^(?:[A-Za-z]\.)+[A-Za-z]$"),
        abbrev_by_len,
    }
});

/// `(?i)` equality of `tail` with a clitic, as Python's `re` matches it.
fn clitic_eq(tail: &str, clitic: &str) -> bool {
    let mut a = tail.chars();
    let mut b = clitic.chars();
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) => {
                let ok = if y.is_ascii_alphabetic() {
                    pystr::fold_eq(x, y)
                } else {
                    x == y
                };
                if !ok {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// `_CLITIC`: the shortest non-empty head whose tail is a clitic.
fn split_clitic(tok: &str) -> Option<usize> {
    tok.char_indices()
        .skip(1)
        .map(|(cut, _)| cut)
        .find(|&cut| CLITICS.iter().any(|c| clitic_eq(&tok[cut..], c)))
}

/// Length of `_TOKEN`'s match at the start of `rest`, alternatives in order.
fn next_token(rest: &str) -> Option<usize> {
    let re = &*RE;
    if let Some(m) = re.acronym_token.find(rest) {
        return Some(m.end());
    }
    for abbrev in &re.abbrev_by_len {
        let Some(after) = rest.strip_prefix(*abbrev).and_then(|t| t.strip_prefix('.')) else {
            continue;
        };
        if after
            .chars()
            .next()
            .is_none_or(|c| pystr::is_space(c) || matches!(c, ',' | ';' | ':' | ')'))
        {
            return Some(abbrev.len() + 1);
        }
    }
    let mut initial = rest.chars();
    if let (Some(c), Some('.')) = (initial.next(), initial.next())
        && c.is_ascii_uppercase()
        && initial.next().is_none_or(pystr::is_space)
    {
        return Some(2);
    }
    re.token.find(rest).map(|m| m.end())
}

/// A word with its byte range in the text it was tokenised from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// The word as the reference produces it (a substring of the text).
    pub text: String,
    /// Byte offset of the first byte.
    pub start: usize,
    /// Byte offset after the last byte.
    pub end: usize,
}

/// `windows.tokenize`, with byte offsets into `text`.
pub fn tokenize(text: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let mut push = |a: usize, b: usize| {
        out.push(Token {
            text: text[a..b].to_string(),
            start: a,
            end: b,
        });
    };
    for (base, chunk) in pystr::split_ws(text) {
        if RE.urlish.is_match(chunk) {
            push(base, base + chunk.len());
            continue;
        }
        let mut pos = 0usize;
        while pos < chunk.len() {
            let Some(n) = next_token(&chunk[pos..]).filter(|n| *n > 0) else {
                pos += chunk[pos..].chars().next().map_or(1, char::len_utf8);
                continue;
            };
            let (a, b) = (base + pos, base + pos + n);
            match split_clitic(&chunk[pos..pos + n]) {
                Some(cut) => {
                    push(a, a + cut);
                    push(a + cut, b);
                }
                None => push(a, b),
            }
            pos += n;
        }
    }
    out
}

fn opens_sentence(c: char) -> bool {
    c.is_ascii_uppercase() || c.is_ascii_digit() || matches!(c, '"' | '\'' | '(' | '[')
}

/// `_no_split_after`.
fn no_split_after(part: &str) -> bool {
    let part = part.trim_end_matches(['"', '\'', ')', ']']);
    let Some(stem) = part.strip_suffix('.') else {
        return false;
    };
    // `(\S+)\.$`: the run of non-space characters before the final period
    let word = match stem.char_indices().rev().find(|&(_, c)| pystr::is_space(c)) {
        Some((i, c)) => &stem[i + c.len_utf8()..],
        None => stem,
    };
    if word.is_empty() {
        return false;
    }
    let w = word.trim_start_matches(['"', '\'', '(', '[']);
    NO_SPLIT.contains(&w)
        || (pystr::len(w) == 1 && pystr::str_isupper(w))
        || RE.acronym_word.is_match(w)
}

/// `split_sentences`: each sentence (stripped) with its byte offset in `text`.
///
/// As in the reference, the quotes and whitespace between two sentences are
/// dropped (a closing quote after the period belongs to neither).
pub fn split_sentences(text: &str) -> Vec<(usize, &str)> {
    let stripped = |a: usize, b: usize| -> (usize, &str) {
        let s = &text[a..b];
        let lead = s.len() - s.trim_start_matches(pystr::is_space).len();
        (a + lead, pystr::strip(s))
    };
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out: Vec<(usize, &str)> = Vec::new();
    // `cur` in the reference is always the contiguous text[cur_start..]
    let mut cur_start = 0usize;
    let mut i = 1usize;
    while i < chars.len() {
        if !matches!(chars[i - 1].1, '.' | '!' | '?') {
            i += 1;
            continue;
        }
        // `_SENT_END`: (?<=[.!?])["')\]]*\s+(?=[A-Z0-9"'(\[])
        let mut q = i;
        while q < chars.len() && matches!(chars[q].1, '"' | '\'' | ')' | ']') {
            q += 1;
        }
        let mut ws_end = q;
        while ws_end < chars.len() && pystr::is_space(chars[ws_end].1) {
            ws_end += 1;
        }
        if ws_end > q && ws_end < chars.len() && opens_sentence(chars[ws_end].1) {
            let (m_start, m_end) = (chars[i].0, chars[ws_end].0);
            if !no_split_after(&text[cur_start..m_start]) {
                out.push(stripped(cur_start, m_start));
                cur_start = m_end;
            }
            i = ws_end + 1;
        } else {
            i += 1;
        }
    }
    out.push(stripped(cur_start, text.len()));
    out.retain(|(_, s)| !s.is_empty());
    if out.is_empty() && !pystr::strip(text).is_empty() {
        out.push(stripped(0, text.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(t: &str) -> Vec<String> {
        tokenize(t).into_iter().map(|w| w.text).collect()
    }

    #[test]
    fn tokens_and_offsets() {
        let t = "Dr. Smith can't go to the U.S. Navy at 3.5% www.x.org.";
        assert_eq!(
            words(t),
            [
                "Dr.",
                "Smith",
                "ca",
                "n't",
                "go",
                "to",
                "the",
                "U.S.",
                "Navy",
                "at",
                "3.5%",
                "www.x.org."
            ]
        );
        for w in tokenize(t) {
            assert_eq!(&t[w.start..w.end], w.text);
        }
    }

    #[test]
    fn sentences() {
        let t = " Michael D. Papagiannis spoke. It rained!  \"Yes.\" ";
        let s: Vec<&str> = split_sentences(t).into_iter().map(|(_, s)| s).collect();
        assert_eq!(
            s,
            ["Michael D. Papagiannis spoke.", "It rained!", "\"Yes.\""]
        );
        for (o, s) in split_sentences(t) {
            assert_eq!(&t[o..o + s.len()], s);
        }
    }
}
