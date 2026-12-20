// SPDX-License-Identifier: Apache-2.0
//! Open (schema-free) facts.
//!
//! Port of `open_facts.decode` and its helpers, and of the open-fact steps
//! of `Kniv`: `verify_open` (the facts through the verifier) and
//! `nearest_relations` (each fact's nearest relation by the label encoder).
//!
//! Facts come from role frames (subject ARG0, else ARG1; objects ARG1-ARG4,
//! ARGM-LOC and ARGM-DIR), copulas ("X is Y") and appositions ("X, Y");
//! arguments are cut to their noun phrase, pronouns become their
//! coreference cluster's name or drop the fact.

use std::collections::{BTreeMap, BTreeSet};

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{
    NearestRelation, Polarity, RawOpenArgument, RawOpenFact, RawOpenPredicate, RawWindow,
};
use crate::provider::local_onnx::nlp_v8::vendor::core::pystr;
use crate::provider::local_onnx::nlp_v8::vendor::core::schema::Label;
use crate::provider::local_onnx::nlp_v8::vendor::core::verifier::Cand;

const NOT_THING: [&str; 12] = [
    "VERB", "ADJ", "ADV", "AUX", "ADP", "SCONJ", "CCONJ", "PART", "INTJ", "DET", "PUNCT", "SYM",
];
const NOMINAL: [&str; 5] = ["NOUN", "PROPN", "NUM", "SYM", "PRON"];
/// Dependents cut from a noun phrase.
const CUT: [&str; 21] = [
    "acl",
    "acl:relcl",
    "advcl",
    "advmod",
    "parataxis",
    "appos",
    "dep",
    "discourse",
    "vocative",
    "mark",
    "cop",
    "nsubj",
    "nsubj:pass",
    "csubj",
    "aux",
    "aux:pass",
    "expl",
    "reparandum",
    "list",
    "orphan",
    "dislocated",
];
/// Cut only below a nominal head.
const CUT_NOMINAL: [&str; 2] = ["conj", "cc"];
const OBJECT_ROLES: [&str; 6] = ["ARG1", "ARG2", "ARG3", "ARG4", "ARGM-LOC", "ARGM-DIR"];
const URLISH: [&str; 6] = ["http", "www", "://", ".com", " / /", "\\"];
const FIRST_PERSON: [&str; 5] = ["i", "me", "my", "myself", "mine"];
const SPEECH: [&str; 39] = [
    "say",
    "tell",
    "report",
    "claim",
    "state",
    "announce",
    "believe",
    "think",
    "argue",
    "add",
    "note",
    "warn",
    "write",
    "explain",
    "suggest",
    "insist",
    "deny",
    "confirm",
    "expect",
    "allege",
    "estimate",
    "predict",
    "assert",
    "admit",
    "acknowledge",
    "reveal",
    "disclose",
    "testify",
    "mention",
    "promise",
    "according",
    "indicate",
    "conclude",
    "speculate",
    "fear",
    "hope",
    "doubt",
    "assume",
    "recall",
];
const NEGATORS: [&str; 4] = ["not", "n't", "never", "no"];

fn u32_of(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(u32::MAX)
}

/// An argument: its text, span `[s, e)`, head and lowered names.
#[derive(Debug, Clone)]
struct Arg {
    text: String,
    s: usize,
    e: usize,
    h: usize,
    names: Vec<String>,
}

impl Arg {
    fn raw(&self) -> RawOpenArgument {
        RawOpenArgument {
            text: self.text.clone(),
            span: [u32_of(self.s), u32_of(self.e)],
            head: u32_of(self.h),
            names: self.names.clone(),
        }
    }
}

/// `_Window`: one analysed window's trees.
struct Win<'a> {
    tokens: &'a [String],
    w: usize,
    /// Head index, `None` at a root.
    head: Vec<Option<usize>>,
    rel: Vec<&'a str>,
    pos: Vec<&'a str>,
    lemma: Vec<&'a str>,
    kids: Vec<Vec<usize>>,
    clusters: Vec<Vec<(usize, usize)>>,
    speaker: Vec<Option<&'a str>>,
}

impl<'a> Win<'a> {
    fn new(a: &'a RawWindow, words: &'a [crate::provider::local_onnx::nlp_v8::vendor::core::output::RawWord]) -> Self {
        let w = words.len();
        // `head - 1`, -1 at the root; an index past the window has no kids
        let head: Vec<Option<usize>> = words
            .iter()
            .map(|x| (x.head as usize).checked_sub(1))
            .collect();
        let mut kids = vec![Vec::new(); w];
        for (i, h) in head.iter().enumerate() {
            if let Some(h) = *h
                && h < w
            {
                kids[h].push(i);
            }
        }
        let clusters = a
            .coref
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|c| {
                c.iter()
                    .map(|m| (m[0] as usize, m[1] as usize + 1))
                    .collect()
            })
            .collect();
        let mut speaker = vec![None; w];
        for d in &a.sentences {
            for s in speaker
                .iter_mut()
                .take((d.end as usize).min(w))
                .skip(d.start as usize)
            {
                *s = d.speaker.as_deref();
            }
        }
        Self {
            tokens: &a.tokens,
            w,
            head,
            rel: words.iter().map(|x| x.deprel.as_str()).collect(),
            pos: words.iter().map(|x| x.pos.as_str()).collect(),
            lemma: words.iter().map(|x| x.lemma.as_str()).collect(),
            kids,
            clusters,
            speaker,
        }
    }

    fn text(&self, a: usize, b: usize) -> String {
        self.tokens
            .get(a..b.min(self.tokens.len()))
            .unwrap_or_default()
            .join(" ")
    }

    fn head_in(&self, i: usize, a: usize, b: usize) -> bool {
        self.head[i].is_some_and(|h| a <= h && h < b)
    }

    fn span_head(&self, a: usize, b: usize) -> Option<usize> {
        (a..b.min(self.w)).find(|&i| !self.head_in(i, a, b))
    }

    /// `noun_phrase`: `[a, b)` cut to its head's noun phrase.
    fn noun_phrase(&self, mut a: usize, b: usize, run: bool) -> Option<(usize, usize)> {
        let b = b.min(self.w);
        while a < b
            && (matches!(self.pos[a], "ADP" | "PUNCT" | "CCONJ")
                || matches!(self.rel[a], "case" | "cc:preconj" | "mark"))
        {
            a += 1;
        }
        let h = self.span_head(a, b)?;
        let mut keep = BTreeSet::new();
        let mut todo = vec![h];
        while let Some(i) = todo.pop() {
            keep.insert(i);
            for &k in &self.kids[i] {
                if !(a <= k && k < b) {
                    continue;
                }
                let r = self.rel[k];
                if CUT.contains(&r) || (CUT_NOMINAL.contains(&r) && NOMINAL.contains(&self.pos[i]))
                {
                    continue;
                }
                if matches!(r, "nmod" | "obl") && i != h {
                    continue;
                }
                todo.push(k);
            }
        }
        let (s, e) = if run {
            self.run(h, &keep, a, b)
        } else {
            (*keep.first()?, *keep.last()?)
        };
        // `s <= e` with Python ints: `e` may step below `s`
        let (mut si, mut ei) = (s as isize, e as isize);
        while si <= ei && self.pos[si as usize] == "PUNCT" {
            si += 1;
        }
        while ei >= si && (self.pos[ei as usize] == "PUNCT" || self.rel[ei as usize] == "case") {
            ei -= 1;
        }
        if si > ei {
            return None;
        }
        Some((si as usize, ei as usize + 1))
    }

    /// `_run`: the contiguous run of kept words around the head, bracketed
    /// groups between kept words included.
    fn run(&self, h: usize, keep: &BTreeSet<usize>, a: usize, b: usize) -> (usize, usize) {
        let (mut s, mut e) = (h, h);
        loop {
            if e + 1 < b && keep.contains(&(e + 1)) {
                e += 1;
            } else if e + 1 < b && self.tokens[e + 1] == "(" {
                let c = (e + 2..b).find(|&j| self.tokens[j] == ")");
                match c {
                    Some(c) if keep.contains(&(c + 1)) => e = c + 1,
                    _ => break,
                }
            } else {
                break;
            }
        }
        loop {
            if s > a && keep.contains(&(s - 1)) {
                s -= 1;
            } else if s > a && self.tokens[s - 1] == ")" {
                let c = (a..s.saturating_sub(1))
                    .rev()
                    .find(|&j| self.tokens[j] == "(");
                match c {
                    Some(c) if c >= 1 && keep.contains(&(c - 1)) => s = c - 1,
                    _ => break,
                }
            } else {
                break;
            }
        }
        (s, e)
    }

    fn cluster_names(&self, h: usize) -> Vec<String> {
        let mut out = Vec::new();
        for c in &self.clusters {
            if c.iter().any(|&(s, e)| s <= h && h < e) {
                for &(s, e) in c {
                    if let Some(hh) = self.span_head(s, e)
                        && self.pos[hh] != "PRON"
                    {
                        out.push(self.text(s, e));
                    }
                }
            }
        }
        out
    }

    /// `argument`: the noun phrase of `[a, b)` as an argument, or `None`.
    fn argument(&self, a: usize, b: usize, run: bool) -> Option<Arg> {
        let (s, e) = self.noun_phrase(a, b, run)?;
        let h = self.span_head(s, e)?;
        let mut names = self.cluster_names(h);
        let text;
        if self.pos[h] == "PRON"
            && FIRST_PERSON.contains(&pystr::lower(&self.tokens[h]).as_str())
            && self.speaker[h].is_some_and(|x| !x.is_empty())
            && e - s == 1
        {
            text = self.speaker[h].unwrap_or_default().to_string();
            names = vec![text.clone()];
        } else if self.pos[h] == "PRON" {
            text = names.first()?.clone();
        } else if NOT_THING.contains(&self.pos[h]) {
            return None;
        } else {
            text = self.text(s, e);
        }
        let low = pystr::lower(&text);
        if text.chars().filter(|&c| pystr::is_alpha(c)).count() < 2
            || URLISH.iter().any(|u| low.contains(u))
        {
            return None;
        }
        let mut lows: Vec<String> = Vec::new();
        for n in std::iter::once(&text).chain(&names) {
            let l = pystr::lower(n);
            if !lows.contains(&l) {
                lows.push(l);
            }
        }
        Some(Arg {
            text,
            s,
            e,
            h,
            names: lows,
        })
    }

    /// `_subtree`: the contiguous run of `h`'s subtree around it.
    fn subtree(&self, h: usize, skip: Option<usize>) -> (usize, usize) {
        let mut seen = BTreeSet::from([h]);
        let mut todo = vec![h];
        while let Some(i) = todo.pop() {
            for &k in &self.kids[i] {
                if Some(k) != skip && seen.insert(k) {
                    todo.push(k);
                }
            }
        }
        let (mut lo, mut hi) = (h, h);
        while lo >= 1 && seen.contains(&(lo - 1)) {
            lo -= 1;
        }
        while seen.contains(&(hi + 1)) {
            hi += 1;
        }
        (lo, hi + 1)
    }

    /// `_phrase`: the copula, the object up to its head and the head's next
    /// preposition.
    fn phrase(&self, cop: &str, o: &Arg) -> String {
        let mut words: Vec<&str> = vec![cop];
        words.extend(
            self.tokens
                .get(o.s..=o.h)
                .unwrap_or_default()
                .iter()
                .map(String::as_str),
        );
        if o.h + 1 < o.e && self.pos[o.h + 1] == "ADP" {
            words.push(&self.tokens[o.h + 1]);
        }
        words.join(" ")
    }

    /// `_fact`.
    #[allow(clippy::too_many_arguments)]
    fn fact(
        &self,
        s: &Arg,
        pred: &[usize],
        o: &Arg,
        source: String,
        neg: bool,
        modal: Option<String>,
        time: Option<String>,
    ) -> RawOpenFact {
        let words: Vec<&str> = pred.iter().map(|&i| self.tokens[i].as_str()).collect();
        let lem: Vec<String> = pred
            .iter()
            .map(|&i| {
                if i < self.w && matches!(self.pos[i], "VERB" | "AUX" | "NOUN") {
                    self.lemma[i].to_string()
                } else {
                    pystr::lower(&self.tokens[i])
                }
            })
            .collect();
        RawOpenFact {
            subject: s.raw(),
            object: o.raw(),
            predicate: RawOpenPredicate {
                text: words.join(" "),
                lemma: pystr::lower(&lem.join(" ")),
                words: pred.iter().map(|&i| u32_of(i)).collect(),
                phrase: None,
            },
            polarity: if neg {
                Polarity::Negative
            } else {
                Polarity::Positive
            },
            modality: modal,
            time,
            holder: None,
            source,
            verifier: None,
            hedged: None,
            nearest_relation: None,
        }
    }
}

/// `_overlap`.
fn overlap(x: &RawOpenArgument, y: &RawOpenArgument) -> bool {
    let ([a, b], [c, d]) = (x.span, y.span);
    (a < d && c < b) || pystr::lower(&x.text) == pystr::lower(&y.text)
}

/// `decode`: the open facts of one analysed window.
pub fn decode(a: &RawWindow) -> Vec<RawOpenFact> {
    let words = match a.words.as_deref() {
        Some(w) if !w.is_empty() => w,
        _ => return Vec::new(),
    };
    let w = Win::new(a, words);
    let frames = a.srl.as_deref().unwrap_or_default();
    let args_of = |fr: &'_ crate::provider::local_onnx::nlp_v8::vendor::core::output::RawFrame| -> Vec<(String, usize, usize)> {
        fr.args
            .iter()
            .map(|(r, s, e)| (r.clone(), *s as usize, *e as usize))
            .collect()
    };
    // speech and belief frames: who asserts what their ARG1 (or ARG2) holds
    let mut said: Vec<(usize, usize, String)> = Vec::new();
    for fr in frames {
        let q = fr.predicate as usize;
        if q < w.w && SPEECH.contains(&pystr::lower(w.lemma[q]).as_str()) {
            let args = args_of(fr);
            let who = args
                .iter()
                .filter(|(r, _, _)| r == "ARG0")
                .find_map(|(_, s, e)| w.argument(*s, *e, false));
            if let Some(who) = who {
                for (r, s, e) in &args {
                    if r == "ARG1" || r == "ARG2" {
                        said.push((*s, *e, who.text.clone()));
                    }
                }
            }
        }
    }
    let holder = |i: usize| -> Option<String> {
        let mut best: Option<&(usize, usize, String)> = None;
        for x in said.iter().filter(|x| x.0 <= i && i < x.1) {
            if best.is_none_or(|b| x.1 - x.0 < b.1 - b.0) {
                best = Some(x);
            }
        }
        match best {
            Some(b) => Some(b.2.clone()),
            None if i < w.w => w.speaker[i].map(str::to_string),
            None => None,
        }
    };
    let mut out: Vec<RawOpenFact> = Vec::new();
    let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut add = |mut f: RawOpenFact| {
        let anchor = f.predicate.words.first().map_or(f.subject.head, |&x| x) as usize;
        f.holder = holder(anchor);
        let key = (
            pystr::lower(&f.subject.text),
            pystr::lower(&f.predicate.text),
            pystr::lower(&f.object.text),
        );
        if !seen.contains(&key) && !overlap(&f.subject, &f.object) {
            seen.insert(key);
            out.push(f);
        }
    };

    for fr in frames {
        let p = fr.predicate as usize;
        if p >= w.w || w.pos[p] == "AUX" || w.rel[p] == "cop" {
            continue;
        }
        let args = args_of(fr);
        let neg = args.iter().any(|(r, _, _)| r == "ARGM-NEG");
        let modal = args
            .iter()
            .find(|(r, _, _)| r == "ARGM-MOD")
            .map(|(_, s, e)| w.text(*s, *e));
        let time = args
            .iter()
            .find(|(r, _, _)| r == "ARGM-TMP")
            .map(|(_, s, e)| w.text(*s, *e));
        let prt: Vec<usize> = w.kids[p]
            .iter()
            .copied()
            .filter(|&k| w.rel[k] == "compound:prt")
            .collect();
        let first = |role: &str| {
            args.iter()
                .filter(|(r, _, _)| r == role)
                .find_map(|(_, s, e)| w.argument(*s, *e, false))
        };
        let (a0, a1) = (first("ARG0"), first("ARG1"));
        for (r, s, e) in &args {
            if !OBJECT_ROLES.contains(&r.as_str()) {
                continue;
            }
            let subj = match (&a0, &a1) {
                (Some(x), _) => x,
                (None, Some(x)) if r != "ARG1" => x,
                _ => continue,
            };
            let Some(o) = w.argument(*s, *e, false) else {
                continue;
            };
            if [subj, &o].iter().any(|x| x.s <= p && p < x.e) {
                continue;
            }
            let prep: Vec<usize> = (*s..o.s)
                .filter(|&i| w.pos[i] == "ADP" || w.rel[i] == "case")
                .take(1)
                .collect();
            let mut pred = vec![p];
            pred.extend(&prt);
            pred.extend(prep);
            add(w.fact(
                subj,
                &pred,
                &o,
                format!("srl:{r}"),
                neg,
                modal.clone(),
                time.clone(),
            ));
        }
    }

    for i in 0..w.w {
        let hd = w.head[i].filter(|&h| h < w.w);
        if w.rel[i] == "cop"
            && let Some(n) = hd
        {
            if !matches!(w.pos[n], "NOUN" | "PROPN") {
                continue;
            }
            let Some(&sub) = w.kids[n]
                .iter()
                .find(|&&k| matches!(w.rel[k], "nsubj" | "nsubj:pass"))
            else {
                continue;
            };
            let (lo, hi) = w.subtree(sub, None);
            let s = w.argument(lo, hi, true);
            let (lo, hi) = w.subtree(n, Some(sub));
            let o = w.argument(lo.max(i + 1), hi, true);
            let (Some(s), Some(o)) = (s, o) else {
                continue;
            };
            let neg = w.kids[n].iter().any(|&k| {
                w.rel[k] == "advmod" && NEGATORS.contains(&pystr::lower(&w.tokens[k]).as_str())
            });
            let mut f = w.fact(&s, &[i], &o, "cop".into(), neg, None, None);
            f.predicate.phrase = Some(w.phrase(&w.tokens[i], &o));
            add(f);
        }
        if w.rel[i] == "appos"
            && let Some(n) = hd
        {
            let (lo, hi) = w.subtree(i, None);
            let (n_lo, _) = w.subtree(n, Some(i));
            let s = if n < lo {
                w.argument(n_lo, lo, true)
            } else {
                None
            };
            let o = w.argument(lo, hi, true);
            let (Some(s), Some(o)) = (s, o) else {
                continue;
            };
            if o.s as isize - s.e as isize > 3 {
                continue;
            }
            let mut f = w.fact(&s, &[], &o, "appos".into(), false, None, None);
            f.predicate = RawOpenPredicate {
                text: "is".into(),
                lemma: "be".into(),
                words: Vec::new(),
                phrase: Some(w.phrase("is", &o)),
            };
            add(f);
        }
    }
    out
}

/// The verifier's view of a window's open facts (`verify_open` up to the
/// verifier call): nodes found by their words, names, the candidates and
/// the fact each candidate belongs to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenCands {
    /// Mention spans per node.
    pub entities: Vec<Vec<(usize, usize)>>,
    /// Node names (the longest of each node's names).
    pub names: Vec<String>,
    /// Candidates over the nodes.
    pub cands: Vec<Cand>,
    /// The fact of each candidate.
    pub at: Vec<usize>,
}

/// Nodes and candidates of `facts` over the window `tokens`.
pub fn open_cands(tokens: &[String], facts: &[RawOpenFact]) -> OpenCands {
    let low: Vec<String> = tokens.iter().map(|x| pystr::lower(x)).collect();
    let mut idx: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    let mut oc = OpenCands::default();
    let mut ent = |ms: &[String], oc: &mut OpenCands| -> Option<usize> {
        let mut key: Vec<String> = ms.to_vec();
        key.sort();
        if let Some(&k) = idx.get(&key) {
            return Some(k);
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for m in ms {
            let lm = pystr::lower(m);
            let mt: Vec<&str> = pystr::split_ws(&lm).into_iter().map(|x| x.1).collect();
            if low.len() + 1 < mt.len() + 1 {
                continue;
            }
            for a in 0..=(low.len() - mt.len()) {
                if low[a..a + mt.len()].iter().zip(&mt).all(|(x, y)| x == y) {
                    spans.push((a, a + mt.len()));
                }
            }
        }
        if spans.is_empty() {
            return None;
        }
        spans.sort_unstable();
        spans.dedup();
        // max(ms, key=len): the first longest, by characters
        let mut name = &ms[0];
        for m in ms {
            if m.chars().count() > name.chars().count() {
                name = m;
            }
        }
        let k = oc.entities.len();
        idx.insert(key, k);
        oc.entities.push(spans);
        oc.names.push(name.clone());
        Some(k)
    };
    let names_of = |x: &RawOpenArgument| -> Vec<String> {
        if x.names.is_empty() {
            vec![x.text.clone()]
        } else {
            x.names.clone()
        }
    };
    for (j, f) in facts.iter().enumerate() {
        let h = ent(&names_of(&f.subject), &mut oc);
        let t = ent(&names_of(&f.object), &mut oc);
        if let (Some(h), Some(t)) = (h, t)
            && h != t
        {
            oc.cands.push(Cand {
                h,
                t,
                rel: f.predicate.text.clone(),
            });
            oc.at.push(j);
        }
    }
    oc
}

/// `verify_open` after the verifier call: each fact's `verifier` (None:
/// did not fit), negative polarity and `hedged` from the verdict; the facts
/// at or above `threshold`.
pub fn verify_open(
    mut facts: Vec<RawOpenFact>,
    at: &[usize],
    probs: &[Option<Vec<f64>>],
    threshold: f64,
) -> Result<Vec<RawOpenFact>> {
    if at.len() != probs.len() {
        return Err(Error::Tensor("verifier: one verdict per candidate".into()));
    }
    for (&j, v) in at.iter().zip(probs) {
        let Some(v) = v else { continue };
        if v.len() < 3 {
            return Err(Error::Tensor("verifier: verdict".into()));
        }
        let hedged = pystr::sum_floats(v[3..].iter().copied());
        let f = &mut facts[j];
        f.verifier = Some(pystr::round(1.0 - v[1], 4));
        if v[2] > v[0] && v[2] >= hedged {
            f.polarity = Polarity::Negative;
        }
        f.hedged = Some(hedged > v[0] && hedged > v[2]);
    }
    Ok(facts
        .into_iter()
        .filter(|f| f.verifier.is_some_and(|p| p >= threshold))
        .collect())
}

/// `_predicate_text`: the predicate as the label encoder reads it.
pub fn predicate_text(f: &RawOpenFact) -> String {
    pystr::lower(f.predicate.phrase.as_deref().unwrap_or(&f.predicate.text))
}

/// The label texts of `nearest_relations` for `facts`.
pub fn predicate_texts(facts: &[RawOpenFact]) -> Vec<String> {
    facts
        .iter()
        .map(|f| format!("relation: {}", predicate_text(f)))
        .collect()
}

/// The relations `nearest_relations` compares with: the request's, else
/// the label bank's without names holding the deprecated marker.
pub fn nearest_candidates(request: &[Label], bank: &[Label], deprecated: &str) -> Vec<Label> {
    if request.is_empty() {
        bank.iter()
            .filter(|r| !r.name.contains(deprecated))
            .cloned()
            .collect()
    } else {
        request.to_vec()
    }
}

/// `nearest_relations` from the unit relation matrix `r` (`rels.len()` rows
/// of width `d`, from [`npy::unit_rows`]) and the predicates' label
/// embeddings `p`. Similarities are float32 dot products; the reference's
/// BLAS product may differ in the last bits.
pub fn nearest(
    facts: &mut [RawOpenFact],
    rels: &[Label],
    r: &[f32],
    p: &[f32],
    d: usize,
) -> Result<()> {
    if facts.is_empty() || rels.is_empty() {
        return Ok(());
    }
    if d == 0 || r.len() != rels.len() * d || p.len() != facts.len() * d {
        return Err(Error::Tensor("nearest relations: shapes".into()));
    }
    let pu = npy::unit_rows(p, d);
    for (f, prow) in facts.iter_mut().zip(pu.chunks(d)) {
        let row: Vec<f32> = r.chunks(d).map(|rrow| dot(prow, rrow)).collect();
        let j = npy::argmax(&row);
        f.nearest_relation = Some(NearestRelation {
            name: rels[j].name.clone(),
            similarity: pystr::round(f64::from(row[j]), 4),
        });
    }
    Ok(())
}

/// A float32 dot product, accumulated in float64 and rounded once.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    let x = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32;
    x
}
