// SPDX-License-Identifier: Apache-2.0
//! Relations between entity pairs, with attributes.
//!
//! Port of `Kniv.relations`, `marker_input`, `speaker_turns` and
//! `Kniv._route`. Numbers follow numpy's promotion rules (NEP 50):
//!
//! - the marker margin `row[1:] - (row[0] + zs) + off` is float32 up to the
//!   offsets, which are a float64 array, so the margin is float64;
//! - the route margin `row[1:] - (row[0] + zs) - bar` has only Python
//!   floats beside the float32 row, so it stays float32.

use std::collections::{BTreeMap, BTreeSet};

use crate::provider::local_onnx::nlp_v8::vendor::core::counts::Counts;
use crate::provider::local_onnx::nlp_v8::vendor::core::entities::Entity;
use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::SpeakerMode;
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{Modality, Polarity, RawEntity, RawFact};
use crate::provider::local_onnx::nlp_v8::vendor::core::pystr;
use crate::provider::local_onnx::nlp_v8::vendor::core::schema::Label;
use crate::provider::local_onnx::nlp_v8::vendor::core::settings::{Settings, VerifierSettings};
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};
use crate::provider::local_onnx::nlp_v8::vendor::core::tok::{self, Tok};

/// Marks mentions and turns in the marker text.
pub const MARKER: &str = "*";

/// Subword budget of the marker text.
pub const MARKER_MAX_SUBWORDS: usize = 1024;

/// Verdict labels, in the verifier's output order.
pub const VERDICTS: [&str; 8] = [
    "supported",
    "not_supported",
    "negated",
    "hypothetical",
    "planned",
    "desired",
    "questioned",
    "reported",
];

const POLARITIES: [Polarity; 2] = [Polarity::Positive, Polarity::Negative];
const MODALITIES: [Modality; 6] = [
    Modality::Asserted,
    Modality::Hypothetical,
    Modality::Planned,
    Modality::Desired,
    Modality::Questioned,
    Modality::Reported,
];

fn i64_of(x: usize) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

fn u32_of(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(u32::MAX)
}

/// `speaker_turns`: `(first word, participant)` where the speaker changes.
pub fn speaker_turns(
    sp: &[(usize, usize)],
    speakers: &[Option<String>],
    participants: &[String],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut last: Option<&str> = None;
    for (j, &(s, _)) in sp.iter().enumerate() {
        let who = speakers.get(j).and_then(|w| w.as_deref());
        if let Some(w) = who.filter(|w| !w.is_empty())
            && Some(w) != last
            && let Some(p) = participants.iter().position(|x| x == w)
        {
            out.push((s, p));
        }
        last = who;
    }
    out
}

/// `marker_input`: the marker text's subword ids and each node's mention
/// positions (speakers' turns first, then the entities'; -1 past the
/// budget).
pub fn marker_input(
    tokens: &[String],
    entities: &[Vec<(usize, usize)>],
    tok: &Tok,
    turns: &[(usize, usize)],
    participants: &[String],
) -> Result<(Vec<i64>, Vec<Vec<i64>>)> {
    let mut starts = BTreeSet::new();
    let mut ends = BTreeSet::new();
    for ms in entities {
        for &(a, b) in ms {
            starts.insert(a);
            ends.insert(b.wrapping_sub(1));
        }
    }
    // dict(turns): the last turn at a word wins
    let turn_at: BTreeMap<usize, usize> = turns.iter().copied().collect();
    let mut words: Vec<&str> = Vec::new();
    let mut marker_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut spk_word: Vec<Vec<usize>> = vec![Vec::new(); participants.len()];
    for (i, w) in tokens.iter().enumerate() {
        if let Some(&p) = turn_at.get(&i) {
            let who = participants
                .get(p)
                .ok_or_else(|| Error::Input("turn of an unknown participant".into()))?;
            spk_word[p].push(words.len());
            words.extend([MARKER, who.as_str(), MARKER, ":"]);
        }
        if starts.contains(&i) {
            marker_of.insert(i, words.len());
            words.push(MARKER);
        }
        words.push(w);
        if ends.contains(&i) {
            words.push(MARKER);
        }
    }
    let a = tok::align(&words, tok, MARKER_MAX_SUBWORDS)?;
    let at = |w: usize| if w < a.limit { a.first[w] } else { -1 };
    let mut men: Vec<Vec<i64>> = spk_word
        .iter()
        .map(|ws| ws.iter().map(|&w| at(w)).collect())
        .collect();
    for ms in entities {
        men.push(ms.iter().map(|&(s, _)| at(marker_of[&s])).collect());
    }
    Ok((a.ids, men))
}

/// A window's nodes and everything the relation and verifier passes read.
#[derive(Debug, Clone, PartialEq)]
pub struct Nodes {
    /// Speakers (with turns in the analysed words) first, then entities
    /// with a mention there.
    pub nodes: Vec<RawEntity>,
    /// Each node's mentions (a speaker's: its turns' first words).
    pub spans: Vec<Vec<(usize, usize)>>,
    /// Speaker nodes.
    pub n_part: usize,
    /// Every named speaker of the window: the `n_part` with a speaker node
    /// first, in node order, then those without a turn in the analysed
    /// words (each group in order of appearance).
    pub parts: Vec<String>,
    /// Turns of the speaker nodes, `(first word, index into parts)`.
    pub part_turns: Vec<(usize, usize)>,
    /// Per entity node (after the speakers): its index in the entities given.
    pub entity_of: Vec<usize>,
}

/// The nodes of a window (`Kniv.relations` up to the pairs).
pub fn nodes(
    tokens: &[String],
    sp: &[(usize, usize)],
    speakers: &[Option<String>],
    ents: &[Entity],
    tok: &Tok,
    max_subwords: usize,
) -> Result<Nodes> {
    let a = tok::align(tokens, tok, max_subwords)?;
    let ok: Vec<bool> = a.first.iter().map(|&f| f >= 0).collect();
    let w = a.limit;
    let mut parts: Vec<String> = Vec::new();
    for s in speakers.iter().flatten() {
        if !s.is_empty() && !parts.contains(s) {
            parts.push(s.clone());
        }
    }
    let turns: Vec<(usize, usize)> = speaker_turns(sp, speakers, &parts)
        .into_iter()
        .filter(|&(s, _)| s < w && ok[s])
        .collect();
    let mut nodes = Vec::new();
    let mut spans = Vec::new();
    // speakers with a node first, so node k is parts[k] and a turn's
    // participant is its node (the order is unchanged unless an earlier
    // speaker has no turn in the analysed words)
    let mut node_of: Vec<Option<usize>> = vec![None; parts.len()];
    let mut order: Vec<usize> = Vec::with_capacity(parts.len());
    for (p, who) in parts.iter().enumerate() {
        let ms: Vec<(usize, usize)> = turns
            .iter()
            .filter(|&&(_, q)| q == p)
            .map(|&(s, _)| (s, s + 1))
            .collect();
        if !ms.is_empty() {
            node_of[p] = Some(nodes.len());
            order.push(p);
            nodes.push(RawEntity {
                kind: "speaker".into(),
                text: who.clone(),
                mentions: None,
                spans: None,
                speaker: Some(true),
            });
            spans.push(ms);
        }
    }
    let n_part = nodes.len();
    order.extend((0..parts.len()).filter(|&p| node_of[p].is_none()));
    let parts: Vec<String> = order.iter().map(|&p| parts[p].clone()).collect();
    let part_turns: Vec<(usize, usize)> = turns
        .iter()
        .filter_map(|&(s, p)| node_of[p].map(|k| (s, k)))
        .collect();
    let mut entity_of = Vec::new();
    for (k, e) in ents.iter().enumerate() {
        let ms: Vec<(usize, usize)> = e
            .mentions
            .iter()
            .copied()
            .filter(|&(a, b)| b <= w && ok[a])
            .collect();
        if let Some(&(a0, b0)) = ms.first() {
            nodes.push(RawEntity {
                kind: e.kind.clone(),
                text: tokens[a0..b0].join(" "),
                mentions: Some(ms.iter().map(|&(a, b)| tokens[a..b].join(" ")).collect()),
                spans: Some(ms.iter().map(|&(a, b)| [u32_of(a), u32_of(b)]).collect()),
                speaker: None,
            });
            spans.push(ms);
            entity_of.push(k);
        }
    }
    Ok(Nodes {
        nodes,
        spans,
        n_part,
        parts,
        part_turns,
        entity_of,
    })
}

/// The relation pass's inputs before the label embeddings.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerIn {
    /// Ordered pairs `(head, tail)` of distinct nodes.
    pub pairs: Vec<(usize, usize)>,
    /// `rm_input_ids` ... `pair_t`.
    pub inputs: NamedTensors,
}

/// The marker graph's inputs for a window's nodes.
pub fn marker_in(tokens: &[String], n: &Nodes, tok: &Tok) -> Result<MarkerIn> {
    let (ids, men_pos) = marker_input(
        tokens,
        &n.spans[n.n_part..],
        tok,
        &n.part_turns,
        &n.parts[..n.n_part],
    )?;
    let men_ent: Vec<i64> = n
        .spans
        .iter()
        .enumerate()
        .flat_map(|(k, ms)| std::iter::repeat_n(i64_of(k), ms.len()))
        .collect();
    let pos: Vec<i64> = (0..n.spans.len())
        .flat_map(|k| men_pos.get(k).cloned().unwrap_or_default())
        .collect();
    let e = n.spans.len();
    let pairs: Vec<(usize, usize)> = (0..e)
        .flat_map(|h| (0..e).filter(move |&t| t != h).map(move |t| (h, t)))
        .collect();
    let l = ids.len();
    let inputs = vec![
        ("rm_input_ids".into(), Tensor::i64(vec![1, l], ids)?),
        (
            "rm_attention_mask".into(),
            Tensor::i64(vec![1, l], vec![1; l])?,
        ),
        ("men_pos".into(), Tensor::i64(vec![pos.len()], pos)?),
        ("men_ent".into(), Tensor::i64(vec![men_ent.len()], men_ent)?),
        (
            "ent_ids".into(),
            Tensor::i64(vec![e], (0..e).map(i64_of).collect())?,
        ),
        (
            "pair_h".into(),
            Tensor::i64(
                vec![pairs.len()],
                pairs.iter().map(|p| i64_of(p.0)).collect(),
            )?,
        ),
        (
            "pair_t".into(),
            Tensor::i64(
                vec![pairs.len()],
                pairs.iter().map(|p| i64_of(p.1)).collect(),
            )?,
        ),
    ];
    Ok(MarkerIn { pairs, inputs })
}

/// A marker or route call's inputs: `marker_in` plus label embeddings.
pub fn with_labels(m: &MarkerIn, label_emb: &Tensor) -> NamedTensors {
    let mut v = m.inputs.clone();
    v.push(("label_emb".into(), label_emb.clone()));
    v
}

/// The schema split between the verifier, the margin rule and the route.
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    /// The verifier decides every relation (`scope` `all`, or
    /// `conversation` in a window with speakers).
    pub wide: bool,
    /// Relations the marker pass scores.
    pub relations: Vec<Label>,
    /// Relations sent to the route.
    pub routed: Vec<Label>,
}

/// Which relations go where in a window with participants `has_parts`.
pub fn split(
    relations: &[Label],
    s: &Settings,
    trained: &BTreeSet<String>,
    has_parts: bool,
    counts: &mut Counts,
) -> Split {
    use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::VerifierScope as Sc;
    let wide = s
        .verifier()
        .is_some_and(|v| v.scope == Sc::All || (v.scope == Sc::Conversation && has_parts));
    if let (true, Some(v)) = (wide, s.verifier()) {
        let name = match v.scope {
            Sc::All => "all",
            Sc::Conversation => "conversation",
            Sc::Trained => "trained",
        };
        counts.add(format!("verifier.scope.{name}"));
    }
    let mut routed = Vec::new();
    let mut rels = relations.to_vec();
    if s.route.is_some() && s.verifier_on && !wide {
        routed = relations
            .iter()
            .filter(|r| !trained.contains(&r.name) && !s.rel_offsets.contains_key(&r.name))
            .cloned()
            .collect();
        if !routed.is_empty() {
            let names: BTreeSet<&str> = routed.iter().map(|r| r.name.as_str()).collect();
            rels.retain(|r| !names.contains(r.name.as_str()));
        }
    }
    Split {
        wide,
        relations: rels,
        routed,
    }
}

/// A candidate the verifier decides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Pair index.
    pub pair: usize,
    /// Relation index.
    pub rel: usize,
    /// Its margin.
    pub margin: f64,
    /// A veto candidate (a fact the margin keeps unless the verifier vetoes it).
    pub veto: bool,
}

/// Facts of one pass before attributes, with what the attribute graph reads.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Decided {
    /// Facts in output order.
    pub facts: Vec<RawFact>,
    /// `(pair, relation)` of each fact, for the attribute graph.
    pub keep: Vec<(usize, usize)>,
    /// Verdicts of verified facts by fact index.
    pub verdicts: BTreeMap<usize, Vec<f64>>,
}

/// The margin pass: facts the margin rule keeps, the verifier's
/// candidates and every pair's margins (`[P, K]`, the `relation_margins`
/// event).
#[derive(Debug, Clone, PartialEq)]
pub struct Margins {
    /// What the margin rule kept.
    pub decided: Decided,
    /// Candidates for the verifier, in pair order.
    pub candidates: Vec<Candidate>,
    /// Margins per pair and relation, row-major.
    pub margins: Vec<f64>,
}

fn fact(h: usize, rel: &str, t: usize, margin: f64) -> RawFact {
    RawFact {
        head: u32_of(h),
        relation: rel.to_string(),
        tail: u32_of(t),
        margin: pystr::round(margin, 3),
        verifier: None,
        verdict: None,
        polarity: None,
        modality: None,
        holder: None,
        time: None,
        source: None,
    }
}

fn argsort_desc_f64(m: &[f64]) -> Vec<usize> {
    let neg: Vec<f64> = m.iter().map(|x| -x).collect();
    let mut order: Vec<usize> = (0..m.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (neg[a], neg[b]);
        match (x.is_nan(), y.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
        }
    });
    order
}

/// Inputs to the margin rule beyond the logits.
#[derive(Debug, Clone, Copy)]
pub struct MarginRule<'a> {
    /// Settings of the request.
    pub settings: &'a Settings,
    /// Relations the verifier was trained on.
    pub trained: &'a BTreeSet<String>,
    /// The verifier decides every relation.
    pub wide: bool,
    /// The window has named speakers.
    pub has_parts: bool,
    /// Relations kept per pair.
    pub top: usize,
}

/// The margin rule over the marker graph's logits (`[P, K + 1]`).
pub fn margins(
    logits: &Tensor,
    pairs: &[(usize, usize)],
    nodes: &[RawEntity],
    relations: &[Label],
    r: MarginRule<'_>,
    counts: &mut Counts,
) -> Result<Margins> {
    let s = r.settings;
    let k1 = logits.last_dim();
    let lg = logits.f32s()?;
    let k = relations.len();
    if k1 != k + 1 || lg.len() != pairs.len() * k1 {
        return Err(Error::Tensor("marker: logits shape".into()));
    }
    let names: Vec<&str> = relations.iter().map(|x| x.name.as_str()).collect();
    let off: Vec<f64> = names
        .iter()
        .map(|n| s.rel_offsets.get(*n).copied().unwrap_or(-s.unseen_offset))
        .collect();
    let ver: Option<&VerifierSettings> = s.verifier();
    let veto_rd = !r.has_parts;
    let veto_on = veto_rd && ver.is_some_and(|v| v.veto > 0.0);
    let decide: Vec<bool> = names
        .iter()
        .map(|n| {
            ver.is_some()
                && (r.wide || r.trained.contains(*n))
                && !(veto_rd && s.calibrated.contains(*n))
                && !s.unverified.contains(*n)
        })
        .collect();
    let vetoable: Vec<bool> = names
        .iter()
        .map(|n| {
            ver.is_some()
                && veto_on
                && s.calibrated.contains(*n)
                && r.trained.contains(*n)
                && !s.unverified.contains(*n)
        })
        .collect();
    #[allow(clippy::cast_possible_truncation)]
    let zs = s.zs_offset as f32;
    let mut out = Margins {
        decided: Decided::default(),
        candidates: Vec::new(),
        margins: Vec::with_capacity(pairs.len() * k),
    };
    for (pi, (&(h, t), row)) in pairs.iter().zip(lg.chunks(k1)).enumerate() {
        // float32 up to the offsets (np.float32 + Python float stays float32)
        let base = row[0] + zs;
        let m: Vec<f64> = row[1..]
            .iter()
            .zip(&off)
            .map(|(&x, &o)| f64::from(x - base) + o)
            .collect();
        out.margins.extend_from_slice(&m);
        let mut order = argsort_desc_f64(&m);
        let speaker = |i: usize| nodes[i].speaker == Some(true);
        let spk = s.ver.speakers == SpeakerMode::Margin && (speaker(h) || speaker(t));
        if spk {
            counts.add("verifier.speaker_margin");
        }
        if let (Some(v), false) = (ver, spk) {
            for &kk in order.iter().filter(|&&kk| decide[kk]).take(r.top) {
                if m[kk] > -v.floor {
                    out.candidates.push(Candidate {
                        pair: pi,
                        rel: kk,
                        margin: m[kk],
                        veto: false,
                    });
                }
            }
            for &kk in order.iter().take(r.top) {
                if vetoable[kk] && m[kk] > 0.0 {
                    out.candidates.push(Candidate {
                        pair: pi,
                        rel: kk,
                        margin: m[kk],
                        veto: true,
                    });
                }
            }
            order.retain(|&kk| !decide[kk] && !vetoable[kk]);
        }
        for &kk in order.iter().take(r.top) {
            if m[kk] > 0.0 {
                out.decided.facts.push(fact(h, names[kk], t, m[kk]));
                out.decided.keep.push((pi, kk));
            }
        }
    }
    Ok(out)
}

/// Facts the verifier keeps, appended in candidate order: the margin of a
/// decided candidate becomes the verifier's log-odds over the threshold; a
/// veto candidate keeps the smaller of its margin and the log-odds over the
/// veto bar.
pub fn verified(
    m: &mut Margins,
    probs: &[Option<Vec<f64>>],
    pairs: &[(usize, usize)],
    relations: &[Label],
    v: &VerifierSettings,
) -> Result<()> {
    if probs.len() != m.candidates.len() {
        return Err(Error::Tensor("verifier: one verdict per candidate".into()));
    }
    let lt = v.threshold.ln() - (-v.threshold).ln_1p();
    let lv = if v.veto > 0.0 {
        v.veto.ln() - (-v.veto).ln_1p()
    } else {
        0.0
    };
    for (c, pv) in m.candidates.iter().zip(probs) {
        let mut margin = c.margin;
        let mut p = None;
        if let Some(pv) = pv {
            let pr = 1.0
                - pv.get(1)
                    .copied()
                    .ok_or_else(|| Error::Tensor("verdict".into()))?;
            let q = pr.clamp(1e-6, 1.0 - 1e-6);
            let lo = q.ln() - (-q).ln_1p();
            margin = if c.veto {
                let b = lo - lv;
                if b < margin { b } else { margin }
            } else {
                lo - lt
            };
            p = Some(pr);
        }
        if margin > 0.0 {
            let (h, t) = pairs[c.pair];
            let mut f = fact(h, &relations[c.rel].name, t, margin);
            if let (Some(pr), Some(pv)) = (p, pv) {
                f.verifier = Some(pystr::round(pr, 4));
                m.decided.verdicts.insert(m.decided.facts.len(), pv.clone());
            }
            m.decided.facts.push(f);
            m.decided.keep.push((c.pair, c.rel));
        }
    }
    Ok(())
}

fn gather(t: &Tensor, rows: &[usize]) -> Result<Tensor> {
    let d = t.last_dim();
    let x = t.f32s()?;
    let mut v = Vec::with_capacity(rows.len() * d);
    for &r in rows {
        v.extend_from_slice(
            x.get(r * d..(r + 1) * d)
                .ok_or_else(|| Error::Tensor("attribute row".into()))?,
        );
    }
    Tensor::f32(vec![rows.len(), d], v)
}

/// The attribute graph's inputs for the kept facts (`pair`, `labels` and
/// `ent` from the marker graph's outputs).
pub fn attr_inputs(
    keep: &[(usize, usize)],
    pair: &Tensor,
    labels: &Tensor,
    ent: &Tensor,
) -> Result<NamedTensors> {
    let p: Vec<usize> = keep.iter().map(|k| k.0).collect();
    let l: Vec<usize> = keep.iter().map(|k| k.1).collect();
    Ok(vec![
        ("pair".into(), gather(pair, &p)?),
        ("labels".into(), gather(labels, &l)?),
        ("ent".into(), ent.clone()),
    ])
}

/// `verdict_attributes`: polarity and modality from a verdict (one
/// probability per [`VERDICTS`] label).
pub fn verdict_attributes(v: &[f64]) -> Result<(Polarity, Modality)> {
    if v.len() != VERDICTS.len() {
        return Err(Error::Tensor("verifier: verdict".into()));
    }
    let hedge = &v[3..];
    let hedged = pystr::sum_floats(hedge.iter().copied());
    let k = npy::argmax(&[v[0], v[2], hedged]);
    Ok(match k {
        1 => (Polarity::Negative, Modality::Asserted),
        0 => (Polarity::Positive, Modality::Asserted),
        _ => {
            let s = pystr::sum_floats(hedge.iter().copied());
            let s = if s == 0.0 { 1.0 } else { s };
            let mut m = vec![0.0];
            m.extend(hedge.iter().map(|x| x / s));
            (Polarity::Positive, MODALITIES[npy::argmax(&m)])
        }
    })
}

/// Sets each fact's attributes from the attribute graph's outputs, then a
/// verified fact's polarity, modality and verdict from its verdict.
pub fn apply_attributes(d: &mut Decided, outputs: &NamedTensors) -> Result<()> {
    if outputs.len() != 4 {
        return Err(Error::Tensor("attr: four outputs".into()));
    }
    let am = |t: &Tensor| crate::provider::local_onnx::nlp_v8::vendor::core::ling::row_argmax(t);
    let (pol, moda, hold, tim) = (
        am(&outputs[0].1)?,
        am(&outputs[1].1)?,
        am(&outputs[2].1)?,
        am(&outputs[3].1)?,
    );
    if [&pol, &moda, &hold, &tim]
        .iter()
        .any(|x| x.len() < d.facts.len())
    {
        return Err(Error::Tensor("attr: one row per fact".into()));
    }
    for (i, f) in d.facts.iter_mut().enumerate() {
        f.polarity = Some(POLARITIES[pol[i].min(1)]);
        f.modality = Some(MODALITIES[moda[i].min(5)]);
        f.holder = (hold[i] > 0).then(|| u32_of(hold[i] - 1));
        f.time = (tim[i] > 0).then(|| u32_of(tim[i] - 1));
    }
    for (&j, v) in &d.verdicts {
        let (p, m) = verdict_attributes(v)?;
        let f = d
            .facts
            .get_mut(j)
            .ok_or_else(|| Error::Tensor("verdict of an unknown fact".into()))?;
        f.polarity = Some(p);
        f.modality = Some(m);
        f.verdict = Some(VERDICTS[npy::argmax(v)].to_string());
    }
    Ok(())
}

/// The route's margin rule (float32) over `route_marker`'s logits.
pub fn route_margins(
    logits: &Tensor,
    pairs: &[(usize, usize)],
    relations: &[Label],
    bar: f64,
    zs: f64,
    top: usize,
) -> Result<Decided> {
    let k1 = logits.last_dim();
    let lg = logits.f32s()?;
    if k1 != relations.len() + 1 || lg.len() != pairs.len() * k1 {
        return Err(Error::Tensor("route_marker: logits shape".into()));
    }
    #[allow(clippy::cast_possible_truncation)]
    let (bar, zs) = (bar as f32, zs as f32);
    let mut d = Decided::default();
    for (pi, (&(h, t), row)) in pairs.iter().zip(lg.chunks(k1)).enumerate() {
        let base = row[0] + zs;
        let m: Vec<f32> = row[1..].iter().map(|&x| (x - base) - bar).collect();
        let neg: Vec<f32> = m.iter().map(|x| -x).collect();
        for kk in crate::provider::local_onnx::nlp_v8::vendor::core::entities::argsort_stable(&neg).into_iter().take(top) {
            if m[kk] > 0.0 {
                d.facts
                    .push(fact(h, &relations[kk].name, t, f64::from(m[kk])));
                d.keep.push((pi, kk));
            }
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A word-level tokenizer that drops `~`, so a word `~` has no subword.
    fn tok() -> Tok {
        let json = r#"{
          "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
          "normalizer": {"type": "Replace", "pattern": {"String": "~"}, "content": ""},
          "pre_tokenizer": {"type": "WhitespaceSplit"},
          "post_processor": {"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {
              "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
              "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}}},
          "decoder": null,
          "model": {"type": "WordLevel", "unk_token": "[UNK]",
            "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "*": 4, ":": 5,
                      "Ann": 6, "Bob": 7, "hi": 8, "Paris": 9, "here": 10}}
        }"#;
        Tok::from_bytes(json.as_bytes(), 3, 2).unwrap()
    }

    fn words(s: &str) -> Vec<String> {
        s.split(' ').map(str::to_string).collect()
    }

    fn men_shapes(m: &MarkerIn) -> (Vec<i64>, Vec<i64>) {
        let get = |n: &str| {
            m.inputs
                .iter()
                .find(|(k, _)| k == n)
                .unwrap()
                .1
                .i64s()
                .unwrap()
                .to_vec()
        };
        (get("men_pos"), get("men_ent"))
    }

    #[test]
    fn speaker_without_an_analysed_turn_keeps_later_speakers_aligned() {
        // Ann's only turn starts on `~` (no subword): Bob's node comes first
        let t = tok();
        let tokens = words("~ hi Bob Paris here");
        let sp = [(0, 2), (2, 5)];
        let speakers = [Some("Ann".to_string()), Some("Bob".to_string())];
        let ents = [Entity {
            kind: "location".into(),
            mentions: vec![(3, 4)],
        }];
        let n = nodes(&tokens, &sp, &speakers, &ents, &t, 512).unwrap();
        assert_eq!(n.n_part, 1);
        assert_eq!(n.nodes[0].text, "Bob");
        assert_eq!(n.parts, ["Bob", "Ann"]);
        assert_eq!(n.part_turns, [(2, 0)]);
        let m = marker_in(&tokens, &n, &t).unwrap();
        let (pos, ent) = men_shapes(&m);
        assert_eq!(ent, [0, 1]);
        assert_eq!(pos.len(), ent.len());
        // Bob's turn marker `* Bob * :` precedes word 2: [CLS] hi * Bob * : ...
        assert_eq!(pos[0], 2);
        let ids = m.inputs[0].1.i64s().unwrap();
        assert_eq!(&ids[2..6], [4, 7, 4, 5]);
    }

    #[test]
    fn speakers_with_nodes_keep_their_order() {
        let t = tok();
        let tokens = words("hi Ann Bob here ~ Paris");
        let sp = [(0, 2), (2, 4), (4, 6)];
        let speakers = [
            Some("Ann".to_string()),
            Some("Bob".to_string()),
            Some("Cy".to_string()),
        ];
        let n = nodes(&tokens, &sp, &speakers, &[], &t, 512).unwrap();
        // the trailing speaker without an analysed turn stays last
        assert_eq!(n.n_part, 2);
        assert_eq!(n.parts, ["Ann", "Bob", "Cy"]);
        assert_eq!(n.part_turns, [(0, 0), (2, 1)]);
    }

    #[test]
    fn verdicts_of_the_wrong_length_are_errors() {
        assert!(verdict_attributes(&[0.5, 0.5]).is_err());
        assert!(verdict_attributes(&[0.1; 9]).is_err());
        let mut v = vec![0.0; VERDICTS.len()];
        v[2] = 1.0;
        assert_eq!(
            verdict_attributes(&v).unwrap(),
            (Polarity::Negative, Modality::Asserted)
        );
        let mut d = Decided {
            facts: vec![fact(0, "r", 1, 1.0)],
            keep: vec![(0, 0)],
            verdicts: BTreeMap::from([(0, vec![0.9, 0.1])]),
        };
        let row = |c: usize| Tensor::f32(vec![1, c], vec![0.0; c]).unwrap();
        let outs: NamedTensors = vec![
            ("polarity".into(), row(2)),
            ("modality".into(), row(6)),
            ("holder".into(), row(3)),
            ("time".into(), row(3)),
        ];
        assert!(matches!(
            apply_attributes(&mut d, &outs),
            Err(Error::Tensor(_))
        ));
    }
}
