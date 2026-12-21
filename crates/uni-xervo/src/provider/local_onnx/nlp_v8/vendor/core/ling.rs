// SPDX-License-Identifier: Apache-2.0
//! Linguistic layers: POS, morphology, lemmas, dependencies, NER, SRL,
//! sentence classes and sentiment.
//!
//! Port of `Kniv.linguistic`, `Kniv.srl` and `apply_script`, with the
//! decoders of [`crate::provider::local_onnx::nlp_v8::vendor::core::npy`]. Each graph step is split into building the
//! graph's inputs and decoding its outputs, so a stage can be checked
//! against recorded calls on its own.

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::Labels;
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{RawFrame, RawSentenceLayer, RawWord};
use crate::provider::local_onnx::nlp_v8::vendor::core::pystr;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};

/// Outputs of the `plain` graph, in the order every release declares them.
pub const PLAIN_OUTPUTS: [&str; 16] = [
    "pos",
    "morph",
    "lemma",
    "ner",
    "arc",
    "rel_dep",
    "rel_head",
    "srl_pred",
    "srl_words",
    "cls",
    "sentiment",
    "coref_words",
    "coref_scores",
    "coref_cand",
    "ent",
    "span_words",
];

/// `NEG`: the score of roles outside a frame's sentence.
const NEG: f32 = -1e4;

/// The `plain` graph's outputs, read by position.
#[derive(Debug, Clone)]
pub struct Plain(Vec<Tensor>);

impl Plain {
    /// From the graph's outputs in declared order (names are not used:
    /// exported graphs may name them `out0`...).
    pub fn new(outputs: NamedTensors) -> Result<Self> {
        if outputs.len() != PLAIN_OUTPUTS.len() {
            return Err(Error::Tensor(format!(
                "plain: {} outputs, expected {}",
                outputs.len(),
                PLAIN_OUTPUTS.len()
            )));
        }
        Ok(Self(outputs.into_iter().map(|(_, t)| t).collect()))
    }

    /// One output by its reference name.
    pub fn get(&self, name: &str) -> &Tensor {
        let i = PLAIN_OUTPUTS
            .iter()
            .position(|n| *n == name)
            .unwrap_or_else(|| unreachable!("unknown plain output {name}"));
        &self.0[i]
    }
}

/// A window as the decoders see it.
#[derive(Debug, Clone)]
pub struct WindowView<'a> {
    /// The window's words.
    pub tokens: &'a [String],
    /// Sentences as word ranges.
    pub sp: &'a [(usize, usize)],
    /// Analysed words.
    pub w: usize,
    /// Sentence of each analysed word (-1: none).
    pub sent: Vec<i64>,
    /// Analysed words with a subword.
    pub wm: Vec<bool>,
}

impl<'a> WindowView<'a> {
    /// The view of a window whose analysed words start at subwords `first`.
    pub fn new(tokens: &'a [String], sp: &'a [(usize, usize)], first: &[i64]) -> Self {
        let w = first.len();
        let mut sent = vec![-1i64; w];
        for (j, &(s, e)) in sp.iter().enumerate() {
            for x in sent.iter_mut().take(e.min(w)).skip(s) {
                *x = i64::try_from(j).unwrap_or(i64::MAX);
            }
        }
        Self {
            tokens,
            sp,
            w,
            sent,
            wm: first.iter().map(|&f| f >= 0).collect(),
        }
    }
}

fn idx(x: usize) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

pub(crate) fn u32_of(x: usize) -> Result<u32> {
    u32::try_from(x).map_err(|_| Error::Input("index past u32".into()))
}

fn label<'l>(labels: &'l [String], k: usize, layer: &str) -> Result<&'l str> {
    labels
        .get(k)
        .map(String::as_str)
        .ok_or_else(|| Error::Tensor(format!("{layer}: class {k} has no label")))
}

/// Per-row argmax of a `[.., rows, cols]` tensor.
pub(crate) fn row_argmax(t: &Tensor) -> Result<Vec<usize>> {
    let c = t.last_dim();
    Ok(t.f32s()?.chunks(c.max(1)).map(npy::argmax).collect())
}

/// `apply_script`: a lemma script `case|strip|append` applied to `word`.
pub fn apply_script(word: &str, script: &str) -> Result<String> {
    let mut parts = script.splitn(3, '|');
    let (Some(case), Some(strip), Some(append)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(Error::Manifest(format!("lemma script `{script}`")));
    };
    let w = if case.is_empty() {
        word.to_string()
    } else {
        pystr::lower(word)
    };
    let strip: i64 = strip
        .trim()
        .parse()
        .map_err(|_| Error::Manifest(format!("lemma script `{script}`")))?;
    let n = idx(pystr::len(&w));
    Ok(format!(
        "{}{append}",
        pystr::slice(&w, None, Some(n - strip))
    ))
}

/// Dependency heads (`decode_trees` over `arc`).
pub fn heads(o: &Plain, v: &WindowView<'_>) -> Result<Vec<i64>> {
    let arc = o.get("arc");
    Ok(npy::decode_trees(&arc.f32s()?, v.w, &v.sent, &v.wm))
}

/// Inputs of the `dep_rel` graph.
pub fn dep_rel_inputs(o: &Plain, heads: &[i64]) -> Result<NamedTensors> {
    Ok(vec![
        ("rel_dep".into(), o.get("rel_dep").clone()),
        ("rel_head".into(), o.get("rel_head").clone()),
        (
            "head".into(),
            Tensor::i64(vec![1, heads.len()], heads.to_vec())?,
        ),
    ])
}

/// Per-word layers, given the heads and `dep_rel`'s output.
pub fn words(
    o: &Plain,
    v: &WindowView<'_>,
    heads: &[i64],
    dep_rel: &Tensor,
    labels: &Labels,
) -> Result<Vec<RawWord>> {
    let pos = row_argmax(o.get("pos"))?;
    let morph = row_argmax(o.get("morph"))?;
    let lemma = row_argmax(o.get("lemma"))?;
    let rel = row_argmax(dep_rel)?;
    (0..v.w)
        .map(|i| {
            Ok(RawWord {
                pos: label(&labels.pos, pos[i], "pos")?.into(),
                morph: label(&labels.morph, morph[i], "morph")?.into(),
                lemma: apply_script(&v.tokens[i], label(&labels.lemma, lemma[i], "lemma")?)?,
                head: u32::try_from(heads[i]).map_err(|_| Error::Tensor("head".into()))?,
                deprel: label(&labels.dep, rel[i], "dep")?.into(),
            })
        })
        .collect()
}

/// NER spans `(type, start, end)` over the analysed words.
pub fn ner(o: &Plain, v: &WindowView<'_>, labels: &Labels) -> Result<Vec<(String, u32, u32)>> {
    let t = o.get("ner");
    let c = t.last_dim();
    let x = t.f32s()?;
    let (al, st) = npy::bio_constraints(&labels.ner);
    let mut out = Vec::new();
    for &(s, e) in v.sp {
        if s >= v.w {
            continue;
        }
        let rows = &x[s * c..e.min(v.w) * c];
        let path = npy::viterbi(&npy::log_softmax(rows, c), c, &al, &st, None);
        let tags: Vec<&str> = path
            .iter()
            .map(|&k| label(&labels.ner, k, "ner"))
            .collect::<Result<_>>()?;
        for (ty, a, b) in npy::bio_spans(&tags) {
            out.push((ty, u32_of(s + a)?, u32_of(s + b)?));
        }
    }
    Ok(out)
}

/// Sentence classes (sigmoid over 0.5) and sentiment, per sentence.
pub fn sentence_layers(
    o: &Plain,
    v: &WindowView<'_>,
    labels: &Labels,
) -> Result<Vec<RawSentenceLayer>> {
    let cls_t = o.get("cls");
    let nc = cls_t.last_dim();
    let cls = cls_t.f32s()?;
    let senti = row_argmax(o.get("sentiment"))?;
    v.sp.iter()
        .enumerate()
        .map(|(j, &(_, e))| {
            let row = &cls[j * nc..(j + 1) * nc];
            let mut names = Vec::new();
            for (k, &x) in row.iter().enumerate() {
                let p = 1.0 / (1.0 + (-f64::from(x)).exp());
                if p > 0.5 {
                    names.push(label(&labels.cls, k, "cls")?.to_string());
                }
            }
            Ok(RawSentenceLayer {
                cls: names,
                sentiment: label(&labels.sentiment, senti[j], "sentiment")?.into(),
                whole: e <= v.w,
            })
        })
        .collect()
}

/// The SRL frames to decode: their predicates and sentence ranges.
#[derive(Debug, Clone, PartialEq)]
pub struct SrlFrames {
    preds: Vec<usize>,
    start: Vec<usize>,
    n: Vec<usize>,
    same: Vec<Vec<bool>>,
    width: usize,
}

/// Predicates of the window and the `srl_roles` inputs for them (`None`:
/// no predicate, no call).
pub fn srl_inputs(o: &Plain, v: &WindowView<'_>) -> Result<Option<(SrlFrames, NamedTensors)>> {
    let pred = row_argmax(o.get("srl_pred"))?;
    let preds: Vec<usize> = (0..v.w).filter(|&i| pred[i] == 1 && v.wm[i]).collect();
    if preds.is_empty() {
        return Ok(None);
    }
    let words = o.get("srl_words");
    let d = words.last_dim();
    let s = words.f32s()?;
    let same: Vec<Vec<bool>> = preds
        .iter()
        .map(|&p| {
            (0..v.w)
                .map(|i| v.sent[i] == v.sent[p] && v.wm[i] && v.sent[p] >= 0)
                .collect()
        })
        .collect();
    let start: Vec<usize> = same.iter().map(|m| npy::argmax_bool(m)).collect();
    let end: Vec<usize> = same
        .iter()
        .map(|m| {
            let r: Vec<bool> = m.iter().rev().copied().collect();
            m.len() - 1 - npy::argmax_bool(&r)
        })
        .collect();
    let n: Vec<usize> = start.iter().zip(&end).map(|(a, e)| e - a + 1).collect();
    let width = n.iter().copied().max().unwrap_or(0);
    let f = preds.len();
    let mut wv = vec![0.0f32; f * width * d];
    let mut mask = vec![false; f * width];
    for (k, (&a, &len)) in start.iter().zip(&n).enumerate() {
        wv[k * width * d..(k * width + len) * d].copy_from_slice(&s[a * d..(a + len) * d]);
        mask[k * width..k * width + len].fill(true);
    }
    let rel: Vec<i64> = preds
        .iter()
        .zip(&start)
        .map(|(&p, &a)| idx(p - a))
        .collect();
    let inputs = vec![
        ("words".into(), Tensor::f32(vec![f, width, d], wv)?),
        ("pred".into(), Tensor::i64(vec![f], rel)?),
        ("mask".into(), Tensor::bool(vec![f, width], mask)?),
    ];
    Ok(Some((
        SrlFrames {
            preds,
            start,
            n,
            same,
            width,
        },
        inputs,
    )))
}

/// Frames from `srl_roles`' output.
pub fn srl_decode(
    fr: &SrlFrames,
    roles: &Tensor,
    v: &WindowView<'_>,
    tags: &[String],
) -> Result<Vec<RawFrame>> {
    let c = tags.len();
    let lg = roles.f32s()?;
    if roles.last_dim() != c {
        return Err(Error::Tensor("srl_roles: label count".into()));
    }
    let (al, st) = npy::bio_constraints(tags);
    let vi = tags
        .iter()
        .position(|t| t == "V")
        .ok_or_else(|| Error::Manifest("srl labels have no `V`".into()))?;
    // a row of NEG (outside the frame or the predicate's sentence) has the
    // same log-softmax everywhere: computed once
    let neg_row = npy::log_softmax_row(&vec![NEG; c]);
    let vit = npy::Viterbi::new(c, &al, &st);
    let mut frames = Vec::with_capacity(fr.preds.len());
    for (f, &p) in fr.preds.iter().enumerate() {
        let mut lp = Vec::with_capacity(v.w * c);
        for i in 0..v.w {
            let r = i.wrapping_sub(fr.start[f]);
            if r < fr.n[f] && fr.same[f].get(i).copied().unwrap_or(true) {
                let src = (f * fr.width + r) * c;
                lp.extend(npy::log_softmax_row(&lg[src..src + c]));
            } else {
                lp.extend_from_slice(&neg_row);
            }
        }
        let mut keep = vec![true; v.w * c];
        for i in 0..v.w {
            keep[i * c + vi] = false;
        }
        keep[p * c..(p + 1) * c].fill(false);
        keep[p * c + vi] = true;
        let path: Vec<&str> = vit
            .run(&lp, Some(&keep))
            .into_iter()
            .map(|k| tags[k].as_str())
            .collect();
        let args = npy::bio_spans(&path)
            .into_iter()
            .filter(|(t, _, _)| t != "V")
            .map(|(t, a, b)| Ok((t, u32_of(a)?, u32_of(b)?)))
            .collect::<Result<_>>()?;
        frames.push(RawFrame {
            predicate: u32_of(p)?,
            args,
        });
    }
    Ok(frames)
}

/// The `plain` graph's inputs for a window: subword ids, each analysed
/// word's first subword (0 for none) and end, the word mask, each word's
/// sentence and the sentence ids.
pub fn plain_inputs(a: &crate::provider::local_onnx::nlp_v8::vendor::core::tok::Alignment, v: &WindowView<'_>) -> Result<NamedTensors> {
    let l = a.ids.len();
    let w = a.first.len();
    let n_sent = v.sp.len();
    Ok(vec![
        ("input_ids".into(), Tensor::i64(vec![1, l], a.ids.clone())?),
        (
            "attention_mask".into(),
            Tensor::i64(vec![1, l], vec![1; l])?,
        ),
        (
            "first_subword".into(),
            Tensor::i64(vec![1, w], a.first.iter().map(|&f| f.max(0)).collect())?,
        ),
        (
            "word_end".into(),
            Tensor::i64(vec![1, w], crate::provider::local_onnx::nlp_v8::vendor::core::tok::word_ends(&a.first, l))?,
        ),
        (
            "word_mask".into(),
            Tensor::bool(vec![1, w], a.first.iter().map(|&f| f >= 0).collect())?,
        ),
        (
            "sent_of_word".into(),
            Tensor::i64(vec![1, w], v.sent.clone())?,
        ),
        (
            "sent_ids".into(),
            Tensor::i64(
                vec![n_sent],
                (0..n_sent)
                    .map(|i| i64::try_from(i).unwrap_or(i64::MAX))
                    .collect(),
            )?,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lemma_scripts() {
        assert_eq!(apply_script("Walked", "1|2|").unwrap(), "walk");
        assert_eq!(apply_script("went", "|4|go").unwrap(), "go");
        // the reference's slice wraps when strip exceeds the word
        assert_eq!(apply_script("ab", "|5|x").unwrap(), "x");
        assert_eq!(apply_script("ΟΔΟΣ", "1|0|").unwrap(), "οδος");
        assert!(apply_script("a", "1|2").is_err());
    }
}
