// SPDX-License-Identifier: Apache-2.0
//! The fact verifier.
//!
//! Port of `verifier.Verifier` (the V3 list form): candidates grouped by
//! chunk or window, packed into passes of `budget` subwords, a pass longer
//! than `max_pass` halved, and the verdict probabilities of each pass's
//! output. `verdict_attributes` lives with the relations
//! ([`crate::provider::local_onnx::nlp_v8::vendor::core::relations::verdict_attributes`]).
//!
//! A candidate is read in the chunk of sentences holding a mention of both
//! arguments only when the window has neither participants nor sentence
//! speakers. The reference hands over the window's `sentence_speakers`,
//! which holds one entry per sentence (`None` in prose), so in practice
//! every window with a sentence is read whole; the chunk path is kept for
//! parity with the reference.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::relations::marker_input;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};
use crate::provider::local_onnx::nlp_v8::vendor::core::tok::Tok;

/// A single candidate's text is cut to this many subwords.
pub const SINGLE_MAX_SUBWORDS: usize = 96;
/// A list's legend is cut to this many subwords.
pub const LEGEND_MAX_SUBWORDS: usize = 192;

/// `onnx/verifier_meta.json`: the trained relations and their descriptions.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct VerifierMeta {
    /// Relations the verifier was trained on.
    #[serde(default)]
    pub trained: BTreeSet<String>,
    /// Legend descriptions by relation name.
    #[serde(default)]
    pub descriptions: BTreeMap<String, String>,
}

impl VerifierMeta {
    /// Parse `verifier_meta.json` bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes)
            .map_err(|e| Error::Manifest(format!("verifier_meta.json: {e}")))
    }
}

/// The verifier's packing parameters and texts.
#[derive(Debug, Clone)]
pub struct Verifier {
    /// Subwords of candidates per pass.
    pub budget: usize,
    /// Largest chunk in subwords; a longer one is read as the whole window.
    pub cap: usize,
    /// Largest pass in subwords; a longer list is halved.
    pub max_pass: usize,
    /// Trained relations and descriptions.
    pub meta: VerifierMeta,
}

/// What the verifier reads a window as (the reference's `rec`).
#[derive(Debug, Clone, Copy)]
pub struct Rec<'a> {
    /// The window's words.
    pub tokens: &'a [String],
    /// Sentence spans over `tokens`.
    pub sp: &'a [(usize, usize)],
    /// The window's sentence speakers (any entry, even `None`, makes the
    /// window the unit).
    pub speakers: &'a [Option<String>],
    /// Participants with a node, in node order.
    pub participants: &'a [String],
    /// Speaker turns `(first word, participant)`.
    pub turns: &'a [(usize, usize)],
    /// Mention spans per node (participants first).
    pub entities: &'a [Vec<(usize, usize)>],
    /// Node names.
    pub names: &'a [String],
}

/// A candidate fact: head and tail nodes, relation name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cand {
    /// Head node.
    pub h: usize,
    /// Tail node.
    pub t: usize,
    /// Relation (or predicate) text.
    pub rel: String,
}

/// Per candidate in a pass: head, tail, segment start and end, candidate index.
pub type Slot = (usize, usize, usize, usize, usize);

/// One verifier call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pass {
    /// Subword ids.
    pub ids: Vec<i64>,
    /// Mention positions, `-1` for a node without one.
    pub men_pos: Vec<i64>,
    /// The node of each mention position.
    pub men_ent: Vec<i64>,
    /// Number of nodes.
    pub e: usize,
    /// The pass's candidates.
    pub slots: Vec<Slot>,
}

fn i64_of(x: usize) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

impl Pass {
    /// The verifier graph's inputs.
    pub fn inputs(&self) -> Result<NamedTensors> {
        let l = self.ids.len();
        let n = self.slots.len();
        let col = |f: fn(&Slot) -> usize| -> Vec<i64> {
            self.slots.iter().map(|s| i64_of(f(s))).collect()
        };
        Ok(vec![
            ("ids".into(), Tensor::i64(vec![1, l], self.ids.clone())?),
            ("mask".into(), Tensor::i64(vec![1, l], vec![1; l])?),
            (
                "men_pos".into(),
                Tensor::i64(vec![self.men_pos.len()], self.men_pos.clone())?,
            ),
            (
                "men_ent".into(),
                Tensor::i64(vec![self.men_ent.len()], self.men_ent.clone())?,
            ),
            (
                "ent_ids".into(),
                Tensor::i64(vec![self.e], (0..self.e).map(i64_of).collect())?,
            ),
            ("pair_h".into(), Tensor::i64(vec![n], col(|s| s.0))?),
            ("pair_t".into(), Tensor::i64(vec![n], col(|s| s.1))?),
            ("seg_a".into(), Tensor::i64(vec![n], col(|s| s.2))?),
            ("seg_b".into(), Tensor::i64(vec![n], col(|s| s.3))?),
        ])
    }
}

/// A chunk's or the window's marker text: ids and mention positions.
type Markers = (Vec<i64>, Vec<Vec<i64>>);

/// A chunk: its own nodes and names, and where the window's nodes went.
struct Chunk {
    entities: Vec<Vec<(usize, usize)>>,
    names: Vec<String>,
    ix: BTreeMap<usize, usize>,
    markers: Markers,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Group {
    Window,
    Chunk(usize, usize),
}

/// A candidate in a group: candidate index, head and tail in the group's
/// node numbering.
type Member = (usize, usize, usize);

/// `_chunk`: the shortest run of sentences holding a mention of each.
fn chunk_of(rec: &Rec<'_>, h: usize, t: usize) -> Result<(usize, usize)> {
    let mut so: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, &(a, b)) in rec.sp.iter().enumerate() {
        for i in a..b {
            so.insert(i, k);
        }
    }
    let first = rec
        .sp
        .first()
        .ok_or_else(|| Error::Input("verifier: a chunk needs a sentence".into()))?
        .0;
    let last = rec.sp.len() - 1;
    let at = |x: usize| {
        so.get(&x)
            .copied()
            .unwrap_or(if x < first { 0 } else { last })
    };
    let node = |k: usize| {
        rec.entities
            .get(k)
            .ok_or_else(|| Error::Input("verifier: unknown node".into()))
    };
    let mut best: Option<(usize, usize)> = None;
    for &(a0, a1) in node(h)? {
        for &(b0, b1) in node(t)? {
            let ks = [
                at(a0),
                at(a1.wrapping_sub(1)),
                at(b0),
                at(b1.wrapping_sub(1)),
            ];
            let s = (
                ks.iter().copied().min().unwrap_or(0),
                ks.iter().copied().max().unwrap_or(0),
            );
            if best.is_none_or(|b| s.1 - s.0 < b.1 - b.0) {
                best = Some(s);
            }
        }
    }
    best.ok_or_else(|| Error::Input("verifier: a candidate without mentions".into()))
}

impl Verifier {
    /// From the manifest's component values and the parsed meta file.
    pub fn new(budget: u32, cap: u32, max_pass: u32, meta: VerifierMeta) -> Self {
        let u = |x: u32| usize::try_from(x).unwrap_or(usize::MAX);
        Self {
            budget: u(budget),
            cap: u(cap),
            max_pass: u(max_pass),
            meta,
        }
    }

    /// `_desc`: the legend's description, else the caller's.
    fn desc<'a>(&'a self, rel: &str, extra: &'a BTreeMap<String, String>) -> &'a str {
        match self.meta.descriptions.get(rel) {
            Some(d) if !d.is_empty() => d,
            _ => extra.get(rel).map_or("", String::as_str),
        }
    }

    /// `_chunk_rec` and its markers.
    fn chunk(&self, rec: &Rec<'_>, tok: &Tok, p: usize, a: usize, b: usize) -> Result<Chunk> {
        let (s0, e0) = (rec.sp[a].0, rec.sp[b].1);
        let mut entities = Vec::new();
        let mut names = Vec::new();
        let mut ix = BTreeMap::new();
        for (k, ms) in rec.entities.iter().enumerate().skip(p) {
            let inside: Vec<(usize, usize)> = ms
                .iter()
                .filter(|m| m.0 >= s0 && m.1 <= e0)
                .map(|m| (m.0 - s0, m.1 - s0))
                .collect();
            if !inside.is_empty() {
                ix.insert(k, entities.len());
                entities.push(inside);
                names.push(rec.names[k].clone());
            }
        }
        let tokens = rec.tokens.get(s0..e0).unwrap_or_default();
        let markers = marker_input(tokens, &entities, tok, &[], &[])?;
        Ok(Chunk {
            entities,
            names,
            ix,
            markers,
        })
    }

    /// `passes`: the verifier calls for `cands` over `rec`'s nodes.
    /// `extra` holds the caller's descriptions, for relations the legend has
    /// none for.
    pub fn passes(
        &self,
        tok: &Tok,
        rec: &Rec<'_>,
        cands: &[Cand],
        extra: &BTreeMap<String, String>,
    ) -> Result<Vec<Pass>> {
        let p = rec.participants.len();
        // groups in order of first appearance
        let mut order: Vec<Group> = Vec::new();
        let mut groups: BTreeMap<Group, Vec<usize>> = BTreeMap::new();
        for (j, c) in cands.iter().enumerate() {
            let g = if p > 0 || !rec.speakers.is_empty() {
                Group::Window
            } else {
                let (a, b) = chunk_of(rec, c.h, c.t)?;
                Group::Chunk(a, b)
            };
            if !groups.contains_key(&g) {
                order.push(g);
            }
            groups.entry(g).or_default().push(j);
        }
        let mut chunks: BTreeMap<Group, Option<Chunk>> = BTreeMap::new();
        let mut window: Option<Markers> = None;
        let mut out = Vec::new();
        for g in order {
            let js = &groups[&g];
            if let Group::Chunk(a, b) = g
                && !chunks.contains_key(&g)
            {
                let ch = self.chunk(rec, tok, p, a, b)?;
                let fits = ch.markers.0.len() <= self.cap;
                chunks.insert(g, fits.then_some(ch));
            }
            if let Some(Some(ch)) = chunks.get(&g) {
                let cs = js
                    .iter()
                    .map(|&j| {
                        let c = &cands[j];
                        match (ch.ix.get(&c.h), ch.ix.get(&c.t)) {
                            (Some(&h), Some(&t)) => Ok((j, h, t)),
                            _ => Err(Error::Input("verifier: argument outside its chunk".into())),
                        }
                    })
                    .collect::<Result<Vec<Member>>>()?;
                self.group(
                    tok,
                    cs,
                    cands,
                    &ch.names,
                    &ch.entities,
                    &ch.markers,
                    extra,
                    &mut out,
                )?;
            } else {
                if window.is_none() {
                    window = Some(marker_input(
                        rec.tokens,
                        rec.entities.get(p..).unwrap_or_default(),
                        tok,
                        rec.turns,
                        rec.participants,
                    )?);
                }
                let cs = js.iter().map(|&j| (j, cands[j].h, cands[j].t)).collect();
                let w = window
                    .as_ref()
                    .ok_or_else(|| Error::Input("verifier: window markers".into()))?;
                self.group(tok, cs, cands, rec.names, rec.entities, w, extra, &mut out)?;
            }
        }
        Ok(out)
    }

    /// One group: drop candidates with an argument past the subword budget,
    /// sort, pack.
    #[allow(clippy::too_many_arguments)]
    fn group(
        &self,
        tok: &Tok,
        cs: Vec<Member>,
        cands: &[Cand],
        names: &[String],
        ents: &[Vec<(usize, usize)>],
        markers: &Markers,
        extra: &BTreeMap<String, String>,
        out: &mut Vec<Pass>,
    ) -> Result<()> {
        let men = &markers.1;
        let has = |k: usize| {
            men.get(k)
                .is_some_and(|m| m.iter().max().is_some_and(|&x| x >= 0))
        };
        let mut cs: Vec<Member> = cs
            .into_iter()
            .filter(|&(_, h, t)| has(h) && has(t))
            .collect();
        if cs.is_empty() {
            return Ok(());
        }
        let first = |k: usize| ents.get(k).and_then(|e| e.iter().min()).map_or(0, |m| m.0);
        cs.sort_by(|x, y| {
            (first(x.1), first(x.2), cands[x.0].rel.as_str(), x.1, x.2).cmp(&(
                first(y.1),
                first(y.2),
                cands[y.0].rel.as_str(),
                y.1,
                y.2,
            ))
        });
        self.pack(tok, &cs, cands, names, markers, extra, out)
    }

    /// `_pack`.
    #[allow(clippy::too_many_arguments)]
    fn pack(
        &self,
        tok: &Tok,
        cs: &[Member],
        cands: &[Cand],
        names: &[String],
        markers: &Markers,
        extra: &BTreeMap<String, String>,
        out: &mut Vec<Pass>,
    ) -> Result<()> {
        let (base, men) = markers;
        let sep = tok.sep;
        let mut packs: Vec<Vec<(Member, Vec<i64>)>> = Vec::new();
        let mut cur = Vec::new();
        let mut n = 0usize;
        for &c in cs {
            let s = tok.plain(&format!(
                "{} | {} | {}",
                names[c.1], cands[c.0].rel, names[c.2]
            ))?;
            if !cur.is_empty() && n + s.len() + 1 > self.budget {
                packs.push(std::mem::take(&mut cur));
                n = 0;
            }
            n += s.len() + 1;
            cur.push((c, s));
        }
        if !cur.is_empty() {
            packs.push(cur);
        }
        for pk in packs {
            let mut ids = base.clone();
            let mut slots = Vec::new();
            if let [(c, _)] = pk.as_slice() {
                let rel = &cands[c.0].rel;
                let mut seg = tok.plain(&format!(
                    "{} | {} | {} | {}",
                    names[c.1],
                    rel,
                    names[c.2],
                    self.desc(rel, extra)
                ))?;
                seg.truncate(SINGLE_MAX_SUBWORDS);
                ids.extend(seg);
                ids.push(sep);
                slots.push((base.len(), ids.len() - 1));
            } else {
                for (_, s) in &pk {
                    let a = ids.len();
                    ids.extend_from_slice(s);
                    ids.push(sep);
                    slots.push((a, ids.len()));
                }
                let rels: BTreeSet<&str> =
                    pk.iter().map(|(c, _)| cands[c.0].rel.as_str()).collect();
                let legend: Vec<String> = rels
                    .iter()
                    .map(|r| format!("{r}: {}", self.desc(r, extra)))
                    .collect();
                let mut l = tok.plain(&legend.join(" ; "))?;
                l.truncate(LEGEND_MAX_SUBWORDS);
                ids.extend(l);
                ids.push(sep);
            }
            if ids.len() > self.max_pass {
                if pk.len() == 1 {
                    continue;
                }
                let half = pk.len() / 2;
                let sub: Vec<Member> = pk.iter().map(|(c, _)| *c).collect();
                self.pack(tok, &sub[..half], cands, names, markers, extra, out)?;
                self.pack(tok, &sub[half..], cands, names, markers, extra, out)?;
                continue;
            }
            let mut men_ent = Vec::new();
            let mut men_pos = Vec::new();
            for (k, pos) in men.iter().enumerate() {
                if pos.is_empty() {
                    men_ent.push(i64_of(k));
                    men_pos.push(-1);
                }
                for &q in pos {
                    men_ent.push(i64_of(k));
                    men_pos.push(q);
                }
            }
            out.push(Pass {
                ids,
                men_pos,
                men_ent,
                e: men.len(),
                slots: pk
                    .iter()
                    .zip(&slots)
                    .map(|((c, _), &(a, b))| (c.1, c.2, a, b, c.0))
                    .collect(),
            });
        }
        Ok(())
    }
}

/// `_softmax` of a pass's logits in f64, one row per slot.
pub fn probs(logits: &Tensor) -> Result<Vec<Vec<f64>>> {
    let d = logits.last_dim();
    if d == 0 {
        return Err(Error::Tensor("verifier: empty logits".into()));
    }
    let x: Vec<f64> = logits.f32s()?.iter().map(|&v| f64::from(v)).collect();
    Ok(x.chunks(d)
        .map(|row| {
            let m = npy::max(row);
            let e: Vec<f64> = row.iter().map(|&v| (v - m).exp()).collect();
            let s = npy::sum(&e);
            e.iter().map(|&v| v / s).collect()
        })
        .collect())
}

/// Put each pass's verdicts at its candidates (`score`): `None` where a
/// candidate did not fit.
pub fn assign(n: usize, passes: &[Pass], logits: &[&Tensor]) -> Result<Vec<Option<Vec<f64>>>> {
    if passes.len() != logits.len() {
        return Err(Error::Tensor("verifier: one output per pass".into()));
    }
    let mut out = vec![None; n];
    for (p, lg) in passes.iter().zip(logits) {
        let rows = probs(lg)?;
        if rows.len() != p.slots.len() {
            return Err(Error::Tensor("verifier: one row per slot".into()));
        }
        for (s, r) in p.slots.iter().zip(rows) {
            *out.get_mut(s.4)
                .ok_or_else(|| Error::Tensor("verifier slot".into()))? = Some(r);
        }
    }
    Ok(out)
}
