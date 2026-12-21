// SPDX-License-Identifier: Apache-2.0
//! Subword tokenisation and word alignment.
//!
//! Port of `Tok`, `align`, `word_ends` and `labels` (`LABEL_MAX_SUBWORDS` 48).
//! The tokenizer itself comes in from the binding as `tokenizer.json` bytes.
//!
//! The reference's Python `tokenizers` bindings report offsets in characters
//! (code points), and `align` measures word starts the same way, so this
//! port encodes with character offsets too.

use tokenizers::Tokenizer;

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};

/// Subword ids and their `(start, end)` character offsets.
pub type Encoded = (Vec<i64>, Vec<(usize, usize)>);

/// Subwords per label text, the final special token kept.
pub const LABEL_MAX_SUBWORDS: usize = 48;

/// The encoder's tokenizer, as the training code called it: special tokens
/// added, no padding, no truncation.
#[derive(Debug, Clone)]
pub struct Tok {
    t: Tokenizer,
    /// Padding id (`pad_token_id` of the model).
    pub pad: i64,
    /// Separator id (`sep_token_id` of the model).
    pub sep: i64,
}

impl Tok {
    /// A tokenizer from `tokenizer.json` bytes.
    pub fn from_bytes(tokenizer_json: &[u8], pad: i64, sep: i64) -> Result<Self> {
        let mut t = Tokenizer::from_bytes(tokenizer_json)
            .map_err(|e| Error::Manifest(format!("tokenizer.json: {e}")))?;
        t.with_padding(None);
        t.with_truncation(None)
            .map_err(|e| Error::Manifest(format!("tokenizer.json: {e}")))?;
        Ok(Self { t, pad, sep })
    }

    /// Ids and character offsets of `text`, special tokens added.
    pub fn encode(&self, text: &str) -> Result<Encoded> {
        let e = self
            .t
            .encode_char_offsets(text, true)
            .map_err(|e| Error::Input(format!("tokenizer: {e}")))?;
        Ok((
            e.get_ids().iter().map(|&i| i64::from(i)).collect(),
            e.get_offsets().to_vec(),
        ))
    }

    /// Ids of `text` without special tokens (`encode(...,
    /// add_special_tokens=False).ids`).
    pub fn plain(&self, text: &str) -> Result<Vec<i64>> {
        let e = self
            .t
            .encode_char_offsets(text, false)
            .map_err(|e| Error::Input(format!("tokenizer: {e}")))?;
        Ok(e.get_ids().iter().map(|&i| i64::from(i)).collect())
    }

    /// `Tok.labels`: each text cut to [`LABEL_MAX_SUBWORDS`] subwords (the
    /// final special token kept), padded with `pad`. Returns row-major
    /// `(ids, mask)` of shape `[texts.len(), width]` and the width.
    pub fn labels<S: AsRef<str>>(&self, texts: &[S]) -> Result<(Vec<i64>, Vec<i64>, usize)> {
        let mut rows = Vec::with_capacity(texts.len());
        for t in texts {
            let (mut ids, _) = self.encode(t.as_ref())?;
            if ids.len() > LABEL_MAX_SUBWORDS {
                let last = ids[ids.len() - 1];
                ids.truncate(LABEL_MAX_SUBWORDS - 1);
                ids.push(last);
            }
            rows.push(ids);
        }
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let mut ids = vec![self.pad; rows.len() * width];
        let mut mask = vec![0i64; rows.len() * width];
        for (i, r) in rows.iter().enumerate() {
            ids[i * width..i * width + r.len()].copy_from_slice(r);
            mask[i * width..i * width + r.len()].fill(1);
        }
        Ok((ids, mask, width))
    }
}

/// A window's words aligned to subwords (`align`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alignment {
    /// Subword ids of the words joined by spaces, cut to `max_subwords`
    /// (the separator kept last).
    pub ids: Vec<i64>,
    /// Per analysed word: its first subword, or -1 when it has none.
    pub first: Vec<i64>,
    /// How many leading words fit (the analysed words).
    pub limit: usize,
}

/// `align`: each word's first subword and how many leading words fit in
/// `max_subwords`.
pub fn align<S: AsRef<str>>(words: &[S], tok: &Tok, max_subwords: usize) -> Result<Alignment> {
    let mut starts = Vec::with_capacity(words.len());
    let mut pos = 0usize;
    for w in words {
        starts.push(pos);
        pos += w.as_ref().chars().count() + 1;
    }
    let joined = words
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<&str>>()
        .join(" ");
    let (mut ids, offs) = tok.encode(&joined)?;
    let mut first = vec![-1i64; words.len()];
    for (ti, &(s, e)) in offs.iter().enumerate() {
        if e <= s {
            continue;
        }
        // bisect_right(starts, e - 1) - 1; e >= 1 here, so the word exists
        let wi = starts.partition_point(|&x| x < e).saturating_sub(1);
        if first[wi] < 0 {
            first[wi] = i64::try_from(ti).map_err(|_| Error::Input("too many subwords".into()))?;
        }
    }
    let mut limit = words.len();
    if ids.len() > max_subwords {
        let cut = max_subwords - 1;
        ids.truncate(cut);
        ids.push(tok.sep);
        let cut = i64::try_from(cut).unwrap_or(i64::MAX);
        if let Some(i) = first.iter().position(|&f| f >= cut) {
            limit = i;
        }
    }
    first.truncate(limit);
    Ok(Alignment { ids, first, limit })
}

/// `word_ends`: per word, the subword after its last one, given the first
/// subwords and the number of subwords `n`.
pub fn word_ends(first: &[i64], n: usize) -> Vec<i64> {
    let n = i64::try_from(n).unwrap_or(i64::MAX);
    let mut end = vec![1i64; first.len()];
    let mut nxt = n - 1;
    for i in (0..first.len()).rev() {
        let f = first[i];
        if 0 <= f && f < nxt {
            end[i] = nxt;
            nxt = f;
        } else {
            end[i] = (f.max(0) + 1).min(n);
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_ends_follow_the_reference() {
        // words at subwords 1, 2, 4 of 6 (cls ... sep)
        assert_eq!(word_ends(&[1, 2, 4], 6), [2, 4, 5]);
        // a word without subwords keeps the reference's fallback
        assert_eq!(word_ends(&[1, -1, 3], 5), [3, 1, 4]);
    }
}
