// SPDX-License-Identifier: Apache-2.0
//! Entity spans, types and mentions.
//!
//! Port of `Kniv.entities`, `span_candidates`, `decode_spans`,
//! `entities.build_entities`, `names_compatible`, `drop_proforms` and
//! `trim_articles` (`SPAN_MAX_WIDTH` 12). Only the paths the runtime takes
//! are ported: `build_entities` with `min_entities=1`, no partial names and
//! no linker.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::ling::{Plain, WindowView};
use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::DropProforms;
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::RawEntity;
use crate::provider::local_onnx::nlp_v8::vendor::core::pystr;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};

/// Longest candidate span in words.
pub const SPAN_MAX_WIDTH: usize = 12;

/// The entity head's tags: `O`, then `B-`/`I-` of the six coarse types.
pub const ENT_TAGS: [&str; 13] = [
    "O", "B-LOC", "I-LOC", "B-MISC", "I-MISC", "B-NUM", "I-NUM", "B-ORG", "I-ORG", "B-PER",
    "I-PER", "B-TIME", "I-TIME",
];

const COARSE_TYPES: [&str; 6] = ["LOC", "MISC", "NUM", "ORG", "PER", "TIME"];
const MERGEABLE: [&str; 4] = ["PER", "ORG", "LOC", "MISC"];
const DROP_TYPES: [&str; 2] = ["CARDINAL", "ORDINAL"];
const FUNCTION: [&str; 25] = [
    "the",
    "a",
    "an",
    "of",
    "and",
    "&",
    "'s",
    "\u{2019}s",
    ",",
    ".",
    "-",
    "inc",
    "inc.",
    "ltd",
    "ltd.",
    "co",
    "co.",
    "corp",
    "corp.",
    "mr",
    "mr.",
    "mrs",
    "mrs.",
    "dr",
    "dr.",
];
const PROFORMS: [&str; 28] = [
    "there", "here", "it", "its", "this", "that", "these", "those", "they", "them", "their", "he",
    "him", "his", "she", "her", "hers", "we", "us", "our", "you", "your", "i", "me", "my", "which",
    "who", "what",
];
const SPATIAL_PROFORMS: [&str; 2] = ["there", "here"];
const ARTICLES: [&str; 3] = ["the", "a", "an"];

/// Fine NER types to the six coarse ones (`TYPE_MAP`; anything else is MISC).
fn coarse(ty: &str) -> &str {
    if COARSE_TYPES.contains(&ty) {
        return ty;
    }
    match ty {
        "PERSON" => "PER",
        "ORG" => "ORG",
        "GPE" | "LOC" | "FAC" => "LOC",
        "DATE" | "TIME" => "TIME",
        "PERCENT" | "MONEY" | "QUANTITY" | "ORDINAL" | "CARDINAL" => "NUM",
        _ => "MISC",
    }
}

/// An entity of a window before pro-forms are dropped: its type and its
/// mentions as sorted word ranges (the `entities` event).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Entity {
    /// Type: the caller's type name, or a coarse type.
    #[serde(rename = "type")]
    pub kind: String,
    /// Mentions, `(start, end)` words, end exclusive, sorted.
    pub mentions: Vec<(usize, usize)>,
}

/// `span_candidates`: every span of up to 12 analysed words inside one
/// sentence, starting and ending on words with a subword.
pub fn span_candidates(v: &WindowView<'_>) -> Vec<(usize, usize)> {
    let (sent, ok) = (&v.sent, &v.wm);
    let n = sent.len();
    let mut out = Vec::new();
    for s in 0..n {
        if !ok[s] || sent[s] < 0 {
            continue;
        }
        for e in s + 1..=(s + SPAN_MAX_WIDTH).min(n) {
            if sent[e - 1] != sent[s] {
                break;
            }
            if ok[e - 1] {
                out.push((s, e));
            }
        }
    }
    out
}

/// Inputs of the `span` graph for `spans` under type embeddings `type_emb`.
pub fn span_inputs(o: &Plain, spans: &[(usize, usize)], type_emb: &Tensor) -> Result<NamedTensors> {
    let i = |x: usize| i64::try_from(x).unwrap_or(i64::MAX);
    Ok(vec![
        ("span_words".into(), o.get("span_words").clone()),
        (
            "start".into(),
            Tensor::i64(vec![spans.len()], spans.iter().map(|s| i(s.0)).collect())?,
        ),
        (
            "end".into(),
            Tensor::i64(vec![spans.len()], spans.iter().map(|s| i(s.1)).collect())?,
        ),
        ("type_emb".into(), type_emb.clone()),
    ])
}

/// The entity-mention head's spans (`span_boost` proposals): BIO over the
/// analysed words, no `O` bias.
pub fn proposals(o: &Plain, w: usize) -> Result<BTreeSet<(usize, usize)>> {
    let ent = o.get("ent");
    let c = ent.last_dim();
    let x = ent.f32s()?;
    let lp = npy::log_softmax(&x[..w.min(x.len() / c.max(1)) * c], c);
    let (al, st) = npy::bio_constraints(&ENT_TAGS);
    let tags: Vec<&str> = npy::viterbi(&lp, c, &al, &st, None)
        .into_iter()
        .map(|k| ENT_TAGS[k])
        .collect();
    Ok(npy::bio_spans(&tags)
        .into_iter()
        .map(|(_, a, b)| (a, b))
        .collect())
}

/// Stable ascending order of `keys` with NaN last (`np.argsort(kind="stable")`).
pub(crate) fn argsort_stable(keys: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (keys[a], keys[b]);
        match (x.is_nan(), y.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
        }
    });
    order
}

/// `decode_spans`: greedy flat decoding of `span` logits (`[N, K + 1]`,
/// column 0 "no entity"): `(start, end, type)` sorted.
pub fn decode_spans(
    logits: &Tensor,
    spans: &[(usize, usize)],
    offset: f64,
    proposals: Option<&BTreeSet<(usize, usize)>>,
    boost: f64,
) -> Result<Vec<(usize, usize, usize)>> {
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let k1 = logits.last_dim();
    let lg = logits.f32s()?;
    if lg.len() != spans.len() * k1 || k1 < 2 {
        return Err(Error::Tensor("span: logits shape".into()));
    }
    #[allow(clippy::cast_possible_truncation)]
    let (off, bst) = (offset as f32, boost as f32);
    let mut best = Vec::with_capacity(spans.len());
    let mut jj = Vec::with_capacity(spans.len());
    for row in lg.chunks(k1) {
        // float32 throughout: the Python offset is a weak scalar
        let margin: Vec<f32> = row[1..].iter().map(|&x| (x - row[0]) - off).collect();
        let j = npy::argmax(&margin);
        best.push(margin[j]);
        jj.push(j);
    }
    if let Some(p) = proposals.filter(|p| !p.is_empty())
        && boost != 0.0
    {
        for (b, sp) in best.iter_mut().zip(spans) {
            let hit = if p.contains(sp) { 1.0f32 } else { 0.0 };
            *b += bst * hit;
        }
    }
    let width = spans.iter().map(|s| s.1).max().unwrap_or(0) + 1;
    let mut taken = vec![false; width];
    let mut out = Vec::new();
    let neg: Vec<f32> = best.iter().map(|&b| -b).collect();
    for i in argsort_stable(&neg) {
        // NaN margins sort last and are never kept
        if best[i].is_nan() || best[i] <= 0.0 {
            break;
        }
        let (s, e) = spans[i];
        if taken[s..e].iter().any(|&t| t) {
            continue;
        }
        taken[s..e].fill(true);
        out.push((s, e, jj[i]));
    }
    out.sort_unstable();
    Ok(out)
}

/// `relabel` pass: each kept span's type from a second `span` call.
pub fn relabel(
    pred: &[(usize, usize, usize)],
    logits: &Tensor,
) -> Result<Vec<(usize, usize, usize)>> {
    let k1 = logits.last_dim();
    let lg = logits.f32s()?;
    if lg.len() != pred.len() * k1 || k1 < 2 {
        return Err(Error::Tensor("span (relabel): logits shape".into()));
    }
    Ok(pred
        .iter()
        .zip(lg.chunks(k1))
        .map(|(&(s, e, _), row)| (s, e, npy::argmax(&row[1..])))
        .collect())
}

/// Per sentence, NER tags of the window (`None` past the analysed words).
pub type SentenceTags = Vec<Option<Vec<String>>>;

/// Each kept span's caller type name.
pub type SpanTypes = BTreeMap<(usize, usize), String>;

/// Grouped mentions: per vertex, its first mention's coarse type and its
/// mentions as sorted word ranges.
pub type Vertices = Vec<(String, Vec<(usize, usize)>)>;

/// The typed path's tags (`B-MISC`/`I-MISC` per kept span) and each span's
/// type name.
pub fn typed_tags<S: AsRef<str>>(
    pred: &[(usize, usize, usize)],
    v: &WindowView<'_>,
    names: &[S],
) -> Result<(SentenceTags, SpanTypes)> {
    let mut span_type = BTreeMap::new();
    let mut ner = Vec::with_capacity(v.sp.len());
    for &(s, e) in v.sp {
        let mut tags = vec!["O".to_string(); e.saturating_sub(s)];
        for &(a, b, t) in pred {
            if s <= a && b <= e {
                let name = names
                    .get(t)
                    .ok_or_else(|| Error::Tensor(format!("span type {t}")))?;
                span_type.insert((a, b), name.as_ref().to_string());
                tags[a - s] = "B-MISC".into();
                for x in &mut tags[a + 1 - s..b - s] {
                    *x = "I-MISC".into();
                }
            }
        }
        ner.push((s < v.w).then_some(tags));
    }
    Ok((ner, span_type))
}

/// The default path's tags: the entity head with `ent_o_bias` on `O`.
pub fn default_tags(o: &Plain, v: &WindowView<'_>, ent_o_bias: f64) -> Result<SentenceTags> {
    let ent = o.get("ent");
    let c = ent.last_dim();
    let mut lp = npy::log_softmax(&ent.f32s()?, c);
    #[allow(clippy::cast_possible_truncation)]
    let bias = ent_o_bias as f32;
    for row in lp.chunks_mut(c.max(1)) {
        row[0] += bias;
    }
    let (al, st) = npy::bio_constraints(&ENT_TAGS);
    Ok(v.sp
        .iter()
        .map(|&(s, e)| {
            (s < v.w).then(|| {
                npy::viterbi(&lp[s * c..e.min(v.w) * c], c, &al, &st, None)
                    .into_iter()
                    .map(|k| ENT_TAGS[k].to_string())
                    .collect()
            })
        })
        .collect())
}

fn is_function(lower: &str) -> bool {
    FUNCTION.contains(&lower)
}

/// `_function_like`: an article, title, suffix or punctuation, with no name
/// in it.
fn function_like(t: &str) -> bool {
    let lower = pystr::lower(t);
    is_function(&lower)
        || lower == "ms"
        || lower == "ms."
        || !t.chars().any(|c| c != '_' && pystr::is_word(c))
}

/// `_initials`: capital letters, each followed by a dot ("A.", "S.D.").
fn initials(t: &str) -> bool {
    let c: Vec<char> = t.chars().collect();
    c.len() >= 2
        && c.len().is_multiple_of(2)
        && c.chunks(2).all(|p| pystr::is_upper(p[0]) && p[1] == '.')
}

/// Words a name may be joined to: articles and titles (`_JOINABLE`).
const JOINABLE: [&str; 11] = [
    "the", "a", "an", "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "dr", "dr.",
];

/// `_joinable`: words that join the name after them: articles, titles and
/// initials. Initials of more than one letter ("U.S.", "D.C.") join only
/// after a title ("Ms S.D. Smith"); alone they are a name themselves.
fn joinable(words: &[String]) -> bool {
    let titled = words.iter().any(|w| {
        let lw = pystr::lower(w);
        JOINABLE.contains(&lw.as_str()) && !ARTICLES.contains(&lw.as_str())
    });
    words.iter().all(|w| {
        JOINABLE.contains(&pystr::lower(w).as_str())
            || (initials(w) && (w.chars().count() == 2 || titled))
    })
}

/// `join_function_spans`: one sentence's typed spans, in order (the sentence
/// starts at word `start`), without the spans that hold no name. A span made
/// only of function words or of those and initials is joined to the next span
/// when it is only articles, titles and initials and that span starts right
/// after it with the same type ("The" + "Hague", "Mr" + "E. Kanar", "Ms A." +
/// "Bozdoğan"). Otherwise a span of function words only (a quote mark, "and",
/// "of", a lone article) is dropped, and one with initials kept. Articles
/// alone are joined only where `trim_articles` keeps them (capitalised, not
/// at the sentence start), so "the" + "Red Cross" stays "Red Cross" and merges
/// with the other mentions by surface form. On long legal and contract text
/// the entity head tags such words on their own (about 10% of entities);
/// having no name, they all grouped together through coreference into one
/// entity of "the" mentions.
pub fn join_function_spans(
    tokens: &[String],
    spans: Vec<(String, usize, usize)>,
    start: usize,
) -> Vec<(String, usize, usize)> {
    let mut out = Vec::with_capacity(spans.len());
    let mut pending: Option<(String, usize, usize, bool)> = None;
    for (ty, mut a, b) in spans {
        if let Some((pty, pa, pb, pfunc)) = pending.take() {
            let mut joined = false;
            let joinable = joinable(&tokens[pa..pb]);
            if joinable && pty == ty && pb == a {
                let articles = tokens[pa..a]
                    .iter()
                    .all(|w| ARTICLES.contains(&pystr::lower(w).as_str()));
                if !articles || (pa != start && !ARTICLES.contains(&tokens[pa].as_str())) {
                    a = pa;
                    joined = true;
                }
            }
            if !joined && !pfunc {
                out.push((pty, pa, pb));
            }
        }
        let words = &tokens[a..b];
        if words.iter().all(|w| function_like(w) || initials(w)) {
            let func = words.iter().all(|w| function_like(w));
            pending = Some((ty, a, b, func));
            continue;
        }
        out.push((ty, a, b));
    }
    if let Some((pty, pa, pb, false)) = pending {
        out.push((pty, pa, pb));
    }
    out
}

fn name_tokens(tokens: &[String], a: usize, b: usize) -> Vec<String> {
    tokens[a..b]
        .iter()
        .map(|t| pystr::lower(t))
        .filter(|t| !is_function(t))
        .collect()
}

fn first_char(s: &str) -> &str {
    s.char_indices().nth(1).map_or(s, |(i, _)| &s[..i])
}

fn acronym(raw_short: &[String], long_raw: &[String]) -> bool {
    let s: String = raw_short.concat().replace('.', "");
    let caps: Vec<&String> = long_raw
        .iter()
        .filter(|t| pystr::str_isupper(first_char(t)) && !is_function(&pystr::lower(t)))
        .collect();
    let initials: String = caps.iter().map(|t| first_char(t)).collect();
    pystr::len(&s) >= 2 && pystr::str_isupper(&s) && caps.len() >= 2 && s == initials
}

/// `names_compatible`: equal names, one name's content words inside the
/// other's, or an acronym of it.
pub fn names_compatible(tokens: &[String], m1: (usize, usize), m2: (usize, usize)) -> bool {
    let (n1, n2) = (
        name_tokens(tokens, m1.0, m1.1),
        name_tokens(tokens, m2.0, m2.1),
    );
    if n1.is_empty() || n2.is_empty() {
        return false;
    }
    if n1 == n2 {
        return true;
    }
    let (short, long, rs, rl) = if n1.len() <= n2.len() {
        (&n1, &n2, m1, m2)
    } else {
        (&n2, &n1, m2, m1)
    };
    let ls: BTreeSet<&String> = long.iter().collect();
    if short.iter().all(|x| ls.contains(x)) {
        return true;
    }
    acronym(&tokens[rs.0..rs.1], &tokens[rl.0..rl.1])
}

/// How coreference chains group entity mentions (`coref` of `build_entities`).
pub use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::EntityCoref;

/// `build_entities` (with `min_entities=1`, no partial names, no linker),
/// then each vertex as the runtime reads it: mentions as sorted window
/// word ranges, and the first mention's type. `None`: no entity.
pub fn build_entities(
    tokens: &[String],
    sp: &[(usize, usize)],
    ner: &SentenceTags,
    chains: &[Vec<[u32; 2]>],
    mode: EntityCoref,
) -> Option<Vertices> {
    let mut spans: Vec<(String, usize, usize)> = Vec::new();
    for (si, &(s, _)) in sp.iter().enumerate() {
        let Some(Some(tags)) = ner.get(si) else {
            continue;
        };
        if tags.is_empty() {
            continue;
        }
        let mut sent_spans = Vec::new();
        for (ty, a, b) in npy::bio_spans(tags) {
            if DROP_TYPES.contains(&ty.as_str()) {
                continue;
            }
            sent_spans.push((coarse(&ty).to_string(), s + a, s + b));
        }
        spans.extend(join_function_spans(tokens, sent_spans, s));
    }
    if spans.is_empty() {
        return None;
    }
    let mut used = vec![false; spans.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let chains: &[Vec<[u32; 2]>] = if mode == EntityCoref::None {
        &[]
    } else {
        chains
    };
    for chain in chains {
        let mut members = Vec::new();
        for &[cs, ce] in chain {
            let (cs, ce) = (cs as usize, ce as usize);
            for (i, (_, a, b)) in spans.iter().enumerate() {
                if !used[i] && *a <= ce && cs < *b {
                    members.push(i);
                    used[i] = true;
                }
            }
        }
        // by type, in order of first appearance
        let mut bytype: Vec<(String, Vec<usize>)> = Vec::new();
        for &i in &members {
            match bytype.iter_mut().find(|(t, _)| *t == spans[i].0) {
                Some((_, v)) => v.push(i),
                None => bytype.push((spans[i].0.clone(), vec![i])),
            }
        }
        if mode == EntityCoref::Compatible {
            for (_, ms) in &bytype {
                let mut parent: BTreeMap<usize, usize> = ms.iter().map(|&i| (i, i)).collect();
                fn find(p: &mut BTreeMap<usize, usize>, mut i: usize) -> usize {
                    while p[&i] != i {
                        let gp = p[&p[&i]];
                        p.insert(i, gp);
                        i = gp;
                    }
                    i
                }
                for x in 0..ms.len() {
                    for y in x + 1..ms.len() {
                        let (sx, sy) = (&spans[ms[x]], &spans[ms[y]]);
                        if names_compatible(tokens, (sx.1, sx.2), (sy.1, sy.2)) {
                            let ry = find(&mut parent, ms[y]);
                            let rx = find(&mut parent, ms[x]);
                            parent.insert(rx, ry);
                        }
                    }
                }
                let mut comp: Vec<(usize, Vec<usize>)> = Vec::new();
                for &i in ms {
                    let r = find(&mut parent, i);
                    match comp.iter_mut().find(|(k, _)| *k == r) {
                        Some((_, v)) => v.push(i),
                        None => comp.push((r, vec![i])),
                    }
                }
                groups.extend(comp.into_iter().map(|(_, v)| v));
            }
        } else {
            groups.extend(bytype.into_iter().map(|(_, v)| v));
        }
    }
    for (i, u) in used.iter().enumerate() {
        if !u {
            groups.push(vec![i]);
        }
    }
    let mut by_name: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut merged: Vec<Vec<usize>> = Vec::new();
    for g in groups {
        let (ty, a, b) = &spans[g[0]];
        let key = (ty.clone(), pystr::lower(&tokens[*a..*b].join(" ")));
        let mergeable = MERGEABLE.contains(&ty.as_str());
        match by_name.get(&key) {
            Some(&k) if mergeable && pystr::len(&key.1) > 2 => merged[k].extend(g),
            _ => {
                if mergeable {
                    by_name.insert(key, merged.len());
                }
                merged.push(g);
            }
        }
    }
    let sent_of = |pos: usize| sp.iter().rposition(|&(o, _)| o <= pos);
    let mut vertex = Vec::new();
    for g in merged {
        let mut first_type: Option<String> = None;
        let mut ms: BTreeSet<(usize, usize)> = BTreeSet::new();
        for i in g {
            let (ty, a, b) = &spans[i];
            let Some(si) = sent_of(*a) else { continue };
            let (o, e) = sp[si];
            let sent_len = e.min(tokens.len()).saturating_sub(o);
            if b - o > sent_len {
                continue; // mention crosses a sentence
            }
            first_type.get_or_insert_with(|| ty.clone());
            ms.insert((*a, *b));
        }
        if let Some(t) = first_type {
            vertex.push((t, ms.into_iter().collect()));
        }
    }
    (!vertex.is_empty()).then_some(vertex)
}

/// `joined_type`: the caller type of a mention joined from a title or
/// article and a name (`join_function_spans`): the typed span inside it with
/// the same end, the longest.
fn joined_type(span_type: &BTreeMap<(usize, usize), String>, m: (usize, usize)) -> Option<&String> {
    span_type
        .iter()
        .filter(|((a, b), _)| *b == m.1 && m.0 < *a)
        .min_by_key(|((a, _), _)| *a)
        .map(|(_, t)| t)
}

/// The window's entities: each vertex typed by its mentions' most common
/// caller type (first in mention order on a tie), else its coarse type. A
/// joined mention takes its name's type (`joined_type`).
pub fn entities(
    vertex: Option<Vertices>,
    span_type: &BTreeMap<(usize, usize), String>,
) -> Vec<Entity> {
    vertex
        .unwrap_or_default()
        .into_iter()
        .map(|(coarse_type, mentions)| {
            let ty: Vec<&String> = mentions
                .iter()
                .filter_map(|m| span_type.get(m).or_else(|| joined_type(span_type, *m)))
                .collect();
            let mut uniq: Vec<&String> = Vec::new();
            for t in &ty {
                if !uniq.contains(t) {
                    uniq.push(t);
                }
            }
            let mut best: Option<(&String, usize)> = None;
            for u in uniq {
                let n = ty.iter().filter(|t| **t == u).count();
                if best.is_none_or(|(_, bn)| n > bn) {
                    best = Some((u, n));
                }
            }
            Entity {
                kind: best.map_or(coarse_type, |(t, _)| t.clone()),
                mentions,
            }
        })
        .collect()
}

/// `drop_proforms`: entities whose every mention is a single pro-form word.
pub fn drop_proforms(tokens: &[String], ents: Vec<Entity>, mode: DropProforms) -> Vec<Entity> {
    let words: &[&str] = match mode {
        DropProforms::Off => return ents,
        DropProforms::Spatial => &SPATIAL_PROFORMS,
        DropProforms::All => &PROFORMS,
    };
    ents.into_iter()
        .filter(|e| {
            !e.mentions
                .iter()
                .all(|&(a, b)| b - a == 1 && words.contains(&pystr::lower(&tokens[a]).as_str()))
        })
        .collect()
}

/// `trim_articles`: reported mentions of two words or more lose a leading
/// article (lower case anywhere, capitalised at a sentence start).
pub fn trim_articles(
    tokens: &[String],
    sp: &[(usize, usize)],
    nodes: Vec<RawEntity>,
) -> Vec<RawEntity> {
    let starts: BTreeSet<usize> = sp.iter().map(|s| s.0).collect();
    let cut = |a: usize, b: usize| {
        let t = tokens[a].as_str();
        if b - a > 1
            && (ARTICLES.contains(&t)
                || (starts.contains(&a) && ARTICLES.contains(&pystr::lower(t).as_str())))
        {
            (a + 1, b)
        } else {
            (a, b)
        }
    };
    nodes
        .into_iter()
        .map(|n| {
            let Some(spans) = n
                .spans
                .as_ref()
                .filter(|s| !s.is_empty() && n.speaker != Some(true))
            else {
                return n;
            };
            let ms: Vec<(usize, usize)> = spans
                .iter()
                .map(|&[a, b]| cut(a as usize, b as usize))
                .collect();
            let join = |(a, b): (usize, usize)| tokens[a..b].join(" ");
            RawEntity {
                text: join(ms[0]),
                mentions: Some(ms.iter().map(|&m| join(m)).collect()),
                spans: Some(
                    ms.iter()
                        .map(|&(a, b)| {
                            [
                                u32::try_from(a).unwrap_or(u32::MAX),
                                u32::try_from(b).unwrap_or(u32::MAX),
                            ]
                        })
                        .collect(),
                ),
                ..n
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<String> {
        s.split(' ').map(str::to_string).collect()
    }

    #[test]
    fn function_spans() {
        let t = toks("officials in The Hague and Mr E. Kanar , the \u{201c} a");
        let s = |ty: &str, a, b| (ty.to_string(), a, b);
        assert_eq!(
            join_function_spans(
                &t,
                vec![
                    s("LOC", 2, 3),
                    s("LOC", 3, 4),
                    s("PER", 5, 6),
                    s("PER", 6, 8),
                    s("ORG", 9, 10),
                    s("PER", 10, 11),
                    s("PER", 11, 12),
                ],
                0
            ),
            vec![s("LOC", 2, 4), s("PER", 5, 8)]
        );
        assert_eq!(
            join_function_spans(&t, vec![s("ORG", 2, 3), s("LOC", 3, 4)], 0),
            vec![s("LOC", 3, 4)],
            "a different type is not joined"
        );
        let r = toks("The Red Cross met the Republic of Turkey");
        assert_eq!(
            join_function_spans(
                &r,
                vec![
                    s("ORG", 0, 1),
                    s("ORG", 1, 3),
                    s("LOC", 4, 5),
                    s("LOC", 5, 8)
                ],
                0
            ),
            vec![s("ORG", 1, 3), s("LOC", 5, 8)],
            "articles that trim_articles would cut are dropped, not joined"
        );
        let i = toks("by Ms A. Bozdoğan , judge J. .");
        assert_eq!(
            join_function_spans(&i, vec![s("PER", 1, 3), s("PER", 3, 4), s("PER", 6, 7)], 0),
            vec![s("PER", 1, 4), s("PER", 6, 7)],
            "initials join the name after them, and stay when alone"
        );
        let q = toks("\" Alphabet , and investment");
        assert_eq!(
            join_function_spans(
                &q,
                vec![s("M", 0, 1), s("M", 1, 2), s("M", 3, 4), s("M", 4, 5)],
                0
            ),
            vec![s("M", 1, 2), s("M", 4, 5)],
            "quote marks and conjunctions are dropped, never joined"
        );
        let u = toks("the U.S. Supreme Court");
        assert_eq!(
            join_function_spans(&u, vec![s("M", 1, 2), s("M", 2, 4)], 0),
            vec![s("M", 1, 2), s("M", 2, 4)],
            "abbreviations are names, not initials"
        );
        let d = toks("by Ms S.D. Smith");
        assert_eq!(
            join_function_spans(&d, vec![s("P", 1, 3), s("P", 3, 4)], 0),
            vec![s("P", 1, 4)],
            "initials after a title join"
        );
        let mut st = BTreeMap::new();
        st.insert((5, 6), "location".to_string());
        assert_eq!(
            joined_type(&st, (4, 6)).map(String::as_str),
            Some("location"),
            "a joined mention takes its name's type"
        );
    }

    #[test]
    fn names() {
        let t = toks("Barack Obama met Obama of the United Nations and the UN");
        assert!(names_compatible(&t, (0, 2), (3, 4)));
        assert!(names_compatible(&t, (6, 8), (10, 11)), "acronym");
        assert!(!names_compatible(&t, (0, 2), (6, 8)));
    }

    #[test]
    fn nan_margins_are_never_kept() {
        // spans (0,1) and (2,3): a positive margin and a NaN one
        let lg = Tensor::f32(vec![2, 2], vec![0.0, 1.0, 0.0, f32::NAN]).unwrap();
        let got = decode_spans(&lg, &[(0, 1), (2, 3)], 0.0, None, 0.0).unwrap();
        assert_eq!(got, [(0, 1, 0)]);
    }

    #[test]
    fn stable_argsort_puts_nan_last() {
        assert_eq!(argsort_stable(&[2.0, f32::NAN, -1.0, 2.0]), [2, 0, 3, 1]);
    }
}
