// SPDX-License-Identifier: Apache-2.0
//! Batched graph calls on v8.1 releases (design 12.5, spike S9).
//!
//! The pipeline issues one call per window. When several windows' calls are
//! pending together, [`Batcher::run`] packs the calls to one batch-capable
//! graph into a single call and unpacks each window's outputs: the
//! per-window tensors are right-padded and stacked on the batch axis, and
//! the flat index inputs (mentions, pairs, spans, facts) get global
//! positions and window ids. The rules are the reference's
//! `kniv_v8.v81.pack` / `unpack`, applied per graph of the split relation
//! graph.
//!
//! Calls to short windows (under [`SHORT`] in their sequence axis) are
//! batched; longer windows run alone, where padding would cost more than
//! batching saves. The label, SRL-role and attribute graphs are batched at
//! any length. Identical calls (same graph and inputs) run once.
//!
//! Batched outputs equal batch-1 outputs up to float reordering (the
//! fragile rule); the batch-1 path stays the one the goldens record.

use std::collections::BTreeSet;
use std::ops::Range;

use crate::provider::local_onnx::nlp_v8::vendor::core::backend::Backend;
use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::Manifest;
use crate::provider::local_onnx::nlp_v8::vendor::core::{Error, NamedTensors, Result, Tensor, TensorData};

/// Windows shorter than this, in their call's sequence axis, are batched.
pub const SHORT: usize = 64;

/// Graphs batched at any length.
pub const ALWAYS: [&str; 7] = [
    "label",
    "type_label",
    "route_label",
    "type_relabel",
    "srl_roles",
    "attr",
    "route_attr",
];

/// Inputs every call of a batch shares (equal across the batch).
const SHARED: [&str; 2] = ["label_emb", "type_emb"];

fn get<'a>(x: &'a NamedTensors, name: &str) -> Result<&'a Tensor> {
    x.iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t)
        .ok_or_else(|| Error::Tensor(format!("batch: no input `{name}`")))
}

fn dim(t: &Tensor, k: usize) -> usize {
    t.shape().get(k).copied().unwrap_or(0)
}

fn i64_of(x: usize) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

/// The padding value of an input.
fn fill(name: &str, pad: i64) -> i64 {
    match name {
        "input_ids" | "ids" | "rm_input_ids" => pad,
        "sent_of_word" => -1,
        "word_end" => 1,
        _ => 0,
    }
}

/// Tensors padded to the largest size on every axis but the first, then
/// joined on the first.
fn stack(ts: &[&Tensor], fill: i64) -> Result<Tensor> {
    let first = ts
        .first()
        .ok_or_else(|| Error::Tensor("batch: nothing to stack".into()))?;
    let mut max = first.shape().to_vec();
    for t in ts {
        if t.shape().len() != max.len() {
            return Err(Error::Tensor(
                "batch: stacking tensors of unlike rank".into(),
            ));
        }
        for (m, &n) in max.iter_mut().zip(t.shape()).skip(1) {
            *m = (*m).max(n);
        }
    }
    let parts = ts
        .iter()
        .map(|t| {
            let mut s = max.clone();
            if let Some(f) = s.first_mut() {
                *f = dim(t, 0);
            }
            t.embed(&s, fill)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::concat_rows(&parts)
}

/// `t + by` (int64), or only where `t >= 0`.
fn offset(t: &Tensor, by: i64, nonneg_only: bool) -> Result<Tensor> {
    let v: Vec<i64> = t
        .i64s()?
        .iter()
        .map(|&x| if nonneg_only && x < 0 { x } else { x + by })
        .collect();
    Tensor::i64(t.shape().to_vec(), v)
}

fn cat(parts: Vec<Tensor>) -> Result<Tensor> {
    if parts.is_empty() {
        return Tensor::i64(vec![0], Vec::new());
    }
    Tensor::concat_rows(&parts)
}

/// Window ids: `b` repeated for each row of window `b`'s `name`.
fn windows(xs: &[&NamedTensors], name: &str) -> Result<Tensor> {
    let mut v = Vec::new();
    for (b, x) in xs.iter().enumerate() {
        v.extend(std::iter::repeat_n(i64_of(b), dim(get(x, name)?, 0)));
    }
    Tensor::i64(vec![v.len()], v)
}

/// The packed input `name` of `graph` for windows `xs`.
fn pack_input(graph: &str, name: &str, xs: &[&NamedTensors], pad: i64) -> Result<Tensor> {
    let col = || xs.iter().map(|x| get(x, name)).collect::<Result<Vec<_>>>();
    if SHARED.contains(&name) {
        let c = col()?;
        if c.iter().any(|t| t != &c[0]) {
            return Err(Error::Tensor(format!(
                "batch: `{name}` differs between windows"
            )));
        }
        return Ok(c[0].clone());
    }
    // the sequence length a window's flat positions are offset by
    let width = |of: &str| -> Result<i64> {
        let mut w = 0;
        for x in xs {
            w = w.max(dim(get(x, of)?, 1));
        }
        Ok(i64_of(w))
    };
    // entity offsets: the entities of the windows before
    let ent0 = || -> Result<Vec<i64>> {
        let mut e0 = Vec::with_capacity(xs.len());
        let mut n = 0;
        for x in xs {
            e0.push(i64_of(n));
            n += dim(get(x, "ent_ids")?, 0);
        }
        Ok(e0)
    };
    let shifted = |by: &dyn Fn(usize) -> i64, nonneg: bool| -> Result<Tensor> {
        let c = col()?;
        cat(c
            .iter()
            .enumerate()
            .map(|(b, t)| offset(t, by(b), nonneg))
            .collect::<Result<Vec<_>>>()?)
    };
    match (graph, name) {
        ("plain", "sent_ids") => {
            let s = width("sent_ids")?;
            let row: Vec<i64> = (0..s).collect();
            let v: Vec<i64> = row
                .iter()
                .copied()
                .cycle()
                .take(row.len() * xs.len())
                .collect();
            Tensor::i64(vec![xs.len(), row.len()], v)
        }
        ("coref_spans", "heads") => {
            let w = width("coref_words")?;
            shifted(&|b| i64_of(b) * w, false)
        }
        ("span", "start" | "end") => cat(col()?.into_iter().cloned().collect()),
        ("span", "span_win") => windows(xs, "start"),
        ("relation_head" | "route_relation_head" | "verifier", _) => {
            let t = if graph == "verifier" {
                width("ids")?
            } else {
                width("hidden")?
            };
            match name {
                "men_pos" => shifted(&|b| i64_of(b) * t, true),
                "seg_a" | "seg_b" => shifted(&|b| i64_of(b) * t, false),
                "men_ent" | "ent_ids" | "pair_h" | "pair_t" => {
                    let e0 = ent0()?;
                    shifted(&|b| e0[b], false)
                }
                "pair_win" => windows(xs, "pair_h"),
                _ => stack(&col()?, fill(name, pad)),
            }
        }
        ("attr" | "route_attr", "fact_win") => windows(xs, "pair"),
        ("attr" | "route_attr", "ent_win") => windows(xs, "ent"),
        ("attr" | "route_attr", _) => cat(col()?.into_iter().cloned().collect()),
        _ => stack(&col()?, fill(name, pad)),
    }
}

/// The inputs of one call of `graph` for the windows `xs`, each given as
/// that window's batch-1 v8.1 inputs.
pub fn pack(graph: &str, xs: &[&NamedTensors], pad: i64) -> Result<NamedTensors> {
    let first = xs
        .first()
        .ok_or_else(|| Error::Tensor("batch: no calls".into()))?;
    first
        .iter()
        .map(|(n, _)| Ok((n.clone(), pack_input(graph, n, xs, pad)?)))
        .collect()
}

/// `t[rows]` with the columns of the last axis at `keep`.
fn take_cols(t: &Tensor, keep: &[usize]) -> Result<Tensor> {
    let w = t.last_dim();
    let rows = t.data().len() / w.max(1);
    macro_rules! pick {
        ($v:expr) => {{
            let mut out = Vec::with_capacity(rows * keep.len());
            for r in 0..rows {
                for &c in keep {
                    out.push($v[r * w + c]);
                }
            }
            out
        }};
    }
    let data = match t.data() {
        TensorData::F32(v) => TensorData::F32(pick!(v)),
        TensorData::F16(v) => TensorData::F16(pick!(v)),
        TensorData::I64(v) => TensorData::I64(pick!(v)),
        TensorData::I32(v) => TensorData::I32(pick!(v)),
        TensorData::Bool(v) => TensorData::Bool(pick!(v)),
    };
    let mut shape = t.shape().to_vec();
    if let Some(l) = shape.last_mut() {
        *l = keep.len();
    }
    Tensor::new(shape, data)
}

/// Window `b`'s ranges of a flat axis: `start..start + len`, per window.
fn spans(xs: &[&NamedTensors], name: &str) -> Result<Vec<Range<usize>>> {
    let mut out = Vec::with_capacity(xs.len());
    let mut a = 0;
    for x in xs {
        let n = dim(get(x, name)?, 0);
        out.push(a..a + n);
        a += n;
    }
    Ok(out)
}

/// Each window's outputs of `graph` at batch 1, from the outputs `out` of
/// the call [`pack`] made for `xs`.
pub fn unpack(graph: &str, xs: &[&NamedTensors], out: &NamedTensors) -> Result<Vec<NamedTensors>> {
    let per = |f: &dyn Fn(usize, &str, &Tensor) -> Result<Tensor>| -> Result<Vec<NamedTensors>> {
        (0..xs.len())
            .map(|b| {
                out.iter()
                    .map(|(n, t)| Ok((n.clone(), f(b, n, t)?)))
                    .collect()
            })
            .collect()
    };
    let row = |b: usize| b..b + 1;
    match graph {
        "plain" => per(&|b, n, t| {
            let w = dim(get(xs[b], "first_subword")?, 1);
            let s = dim(get(xs[b], "sent_ids")?, 1);
            match n {
                "arc" => t.slice(&[row(b), 0..w, 0..w + 1]),
                "rel_head" => t.slice(&[row(b), 0..w + 1]),
                "cls" | "sentiment" => t.slice(&[row(b), 0..s]),
                _ => t.slice(&[row(b), 0..w]),
            }
        }),
        "dep_rel" => per(&|b, _, t| t.slice(&[row(b), 0..dim(get(xs[b], "head")?, 1)])),
        "marker_encoder" | "route_marker_encoder" => per(&|b, n, t| {
            let l = dim(get(xs[b], "rm_input_ids")?, 1);
            if n == "attn_last" {
                t.slice(&[row(b), 0..dim(t, 1), 0..l, 0..l])
            } else {
                t.slice(&[row(b), 0..l])
            }
        }),
        "coref_spans" => {
            let m = spans(xs, "heads")?;
            per(&|b, _, t| t.slice(&[m[b].clone()]))
        }
        "span" => {
            let n = spans(xs, "start")?;
            per(&|b, _, t| t.slice(&[n[b].clone()]))
        }
        "verifier" => {
            let p = spans(xs, "pair_h")?;
            per(&|b, _, t| t.slice(&[p[b].clone()]))
        }
        "relation_head" | "route_relation_head" => {
            let (p, e) = (spans(xs, "pair_h")?, spans(xs, "ent_ids")?);
            per(&|b, n, t| match n {
                "labels" => t.slice(&[row(b)]),
                "ent" => t.slice(&[e[b].clone()]),
                _ => t.slice(&[p[b].clone()]),
            })
        }
        "attr" | "route_attr" => {
            let (a, e) = (spans(xs, "pair")?, spans(xs, "ent")?);
            per(&|b, n, t| {
                let rows = t.slice(&[a[b].clone()])?;
                if matches!(n, "holder" | "time") {
                    let keep: Vec<usize> = std::iter::once(0)
                        .chain(e[b].clone().map(|c| c + 1))
                        .collect();
                    take_cols(&rows, &keep)
                } else {
                    Ok(rows)
                }
            })
        }
        // leading-axis graphs (the label graphs, srl_roles): rows in order,
        // the second axis cut back to the window's own length
        _ => {
            let mut r = Vec::with_capacity(xs.len());
            let mut l = Vec::with_capacity(xs.len());
            let mut a = 0;
            for x in xs {
                let (_, t) = x
                    .first()
                    .ok_or_else(|| Error::Tensor(format!("{graph}: no inputs")))?;
                r.push(a..a + dim(t, 0));
                l.push(dim(t, 1));
                a += dim(t, 0);
            }
            per(&|b, _, t| {
                if t.shape().len() >= 3 {
                    t.slice(&[r[b].clone(), 0..l[b]])
                } else {
                    t.slice(&[r[b].clone()])
                }
            })
        }
    }
}

/// Plans and runs batched calls for one release.
#[derive(Debug, Clone)]
pub struct Batcher {
    /// The tokenizer's padding id.
    pub pad: i64,
    /// Graphs the release exports with a batch axis.
    pub graphs: BTreeSet<String>,
    /// Windows shorter than this are batched ([`SHORT`]).
    pub short: usize,
}

impl Batcher {
    /// The batcher for `m`; `None` for releases without batch-capable
    /// graphs (v8.0).
    pub fn new(m: &Manifest) -> Option<Self> {
        if !crate::provider::local_onnx::nlp_v8::vendor::core::v81::is_v81(m) {
            return None;
        }
        let graphs: BTreeSet<String> = m
            .graphs
            .iter()
            .filter(|(_, g)| g.batch)
            .map(|(n, _)| n.clone())
            .collect();
        (!graphs.is_empty()).then(|| Self {
            pad: i64::from(m.tokens.pad),
            graphs,
            short: SHORT,
        })
    }

    fn batchable(&self, graph: &str, x: &NamedTensors) -> bool {
        if !self.graphs.contains(graph) {
            return false;
        }
        ALWAYS.contains(&graph) || x.first().is_some_and(|(_, t)| dim(t, 1) < self.short)
    }

    /// Groups of `calls` (by index) that run as one call each, in the
    /// order of their first call. Identical calls share a group as
    /// duplicates (second element: the index each call takes its result
    /// from).
    pub fn plan(&self, calls: &[(&str, &NamedTensors)]) -> (Vec<Vec<usize>>, Vec<usize>) {
        let mut same: Vec<usize> = (0..calls.len()).collect();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (i, (g, x)) in calls.iter().enumerate() {
            if let Some(j) = (0..i).find(|&j| same[j] == j && calls[j].0 == *g && calls[j].1 == *x)
            {
                same[i] = j;
                continue;
            }
            let joins = self.batchable(g, x).then(|| {
                groups.iter().position(|grp| {
                    let (h, y) = calls[grp[0]];
                    h == *g
                        && self.batchable(h, y)
                        && SHARED.iter().all(|s| get(x, s).ok() == get(y, s).ok())
                })
            });
            match joins.flatten() {
                Some(k) => groups[k].push(i),
                None => groups.push(vec![i]),
            }
        }
        (groups, same)
    }

    /// Runs `calls` on `backend`, batched where [`Batcher::plan`] says;
    /// results in the order of `calls`, each as its batch-1 call's.
    pub fn run(
        &self,
        backend: &dyn Backend,
        calls: &[(&str, &NamedTensors)],
    ) -> Vec<Result<NamedTensors>> {
        let packed = self.pack_calls(calls);
        let runs = packed.runs(calls);
        let run: Vec<(&str, &NamedTensors)> = runs.iter().map(|&(_, g, x)| (g, x)).collect();
        let mut outs: Vec<Option<Result<NamedTensors>>> = packed.slots();
        for ((k, _, _), r) in runs.iter().zip(backend.run_many(&run)) {
            outs[*k] = Some(r);
        }
        packed.finish(calls, outs)
    }

    /// The batched calls for `calls` ([`Batcher::plan`]), to run on a
    /// backend that answers later ([`Packed::runs`], [`Packed::finish`]).
    pub fn pack_calls(&self, calls: &[(&str, &NamedTensors)]) -> Packed {
        let (groups, same) = self.plan(calls);
        let packed = groups
            .iter()
            .map(|grp| {
                if grp.len() == 1 {
                    return Ok(calls[grp[0]].1.clone());
                }
                let xs: Vec<&NamedTensors> = grp.iter().map(|&i| calls[i].1).collect();
                pack(calls[grp[0]].0, &xs, self.pad)
            })
            .collect();
        Packed {
            groups,
            same,
            packed,
        }
    }
}

/// Calls packed into batched calls by [`Batcher::pack_calls`].
#[derive(Debug)]
pub struct Packed {
    groups: Vec<Vec<usize>>,
    same: Vec<usize>,
    packed: Vec<Result<NamedTensors>>,
}

impl Packed {
    /// The calls to run: (slot, graph, inputs) for every group that packed.
    pub fn runs<'c>(
        &'c self,
        calls: &[(&'c str, &NamedTensors)],
    ) -> Vec<(usize, &'c str, &'c NamedTensors)> {
        self.packed
            .iter()
            .enumerate()
            .filter_map(|(k, p)| p.as_ref().ok().map(|x| (k, calls[self.groups[k][0]].0, x)))
            .collect()
    }

    /// One empty result slot per group, to fill by [`Packed::runs`]' slot.
    pub fn slots(&self) -> Vec<Option<Result<NamedTensors>>> {
        (0..self.groups.len()).map(|_| None).collect()
    }

    /// The results of `calls` (in their order, each as its batch-1 call's)
    /// from the results of the runs, by slot.
    pub fn finish(
        self,
        calls: &[(&str, &NamedTensors)],
        mut outs: Vec<Option<Result<NamedTensors>>>,
    ) -> Vec<Result<NamedTensors>> {
        let Self {
            groups,
            same,
            packed,
        } = self;
        let mut results: Vec<Option<Result<NamedTensors>>> =
            (0..calls.len()).map(|_| None).collect();
        let copy = |e: &Error, g: &str| Error::Backend {
            graph: g.to_string(),
            message: e.to_string(),
        };
        for (k, grp) in groups.iter().enumerate() {
            let g = calls[grp[0]].0;
            let res = match (&packed[k], outs[k].take()) {
                (Err(e), _) => Err(copy(e, g)),
                (Ok(_), None) => Err(Error::Stalled),
                (Ok(_), Some(r)) => r,
            };
            match res {
                Err(e) => {
                    for &i in grp {
                        results[i] = Some(Err(copy(&e, g)));
                    }
                }
                Ok(o) if grp.len() == 1 => results[grp[0]] = Some(Ok(o)),
                Ok(o) => {
                    let xs: Vec<&NamedTensors> = grp.iter().map(|&i| calls[i].1).collect();
                    match unpack(g, &xs, &o) {
                        Ok(per) => {
                            for (&i, r) in grp.iter().zip(per) {
                                results[i] = Some(Ok(r));
                            }
                        }
                        Err(e) => {
                            for &i in grp {
                                results[i] = Some(Err(copy(&e, g)));
                            }
                        }
                    }
                }
            }
        }
        (0..calls.len())
            .map(|i| {
                let j = same[i];
                match &results[j] {
                    Some(Ok(o)) => Ok(o.clone()),
                    Some(Err(e)) => Err(copy(e, calls[i].0)),
                    None => Err(Error::Stalled),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(shape: Vec<usize>, v: Vec<i64>) -> Tensor {
        Tensor::i64(shape, v).unwrap()
    }

    #[test]
    fn verifier_offsets_follow_the_reference() {
        let w = |n: usize, e: usize, p: usize| -> NamedTensors {
            vec![
                ("ids".into(), t(vec![1, n], vec![5; n])),
                ("mask".into(), t(vec![1, n], vec![1; n])),
                ("men_pos".into(), t(vec![2], vec![0, -1])),
                ("men_ent".into(), t(vec![2], vec![0, 0])),
                ("ent_ids".into(), t(vec![e], (0..i64_of(e)).collect())),
                ("pair_h".into(), t(vec![p], vec![0; p])),
                ("pair_t".into(), t(vec![p], vec![1; p])),
                ("pair_win".into(), t(vec![p], vec![0; p])),
                ("seg_a".into(), t(vec![p], vec![1; p])),
                ("seg_b".into(), t(vec![p], vec![2; p])),
            ]
        };
        let (a, b) = (w(3, 2, 1), w(4, 3, 2));
        let x = pack("verifier", &[&a, &b], 9).unwrap();
        let g = |n: &str| get(&x, n).unwrap().i64s().unwrap().to_vec();
        assert_eq!(get(&x, "ids").unwrap().shape(), &[2, 4]);
        assert_eq!(g("ids"), vec![5, 5, 5, 9, 5, 5, 5, 5]);
        assert_eq!(g("men_pos"), vec![0, -1, 4, -1]);
        assert_eq!(g("ent_ids"), vec![0, 1, 2, 3, 4]);
        assert_eq!(g("pair_h"), vec![0, 2, 2]);
        assert_eq!(g("pair_win"), vec![0, 1, 1]);
        assert_eq!(g("seg_b"), vec![2, 6, 6]);
        let out = vec![(
            "logits".to_string(),
            Tensor::f32(vec![3, 1], vec![1.0, 2.0, 3.0]).unwrap(),
        )];
        let per = unpack("verifier", &[&a, &b], &out).unwrap();
        assert_eq!(per[1][0].1.f32s().unwrap().as_ref(), &[2.0, 3.0]);
    }

    #[test]
    fn identical_calls_run_once_and_short_calls_batch() {
        let b = Batcher {
            pad: 0,
            graphs: ["label", "plain"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            short: 4,
        };
        let lab = |v: i64| -> NamedTensors {
            vec![
                ("label_ids".into(), t(vec![1, 2], vec![v, v])),
                ("label_mask".into(), t(vec![1, 2], vec![1, 1])),
            ]
        };
        let long: NamedTensors = vec![("input_ids".into(), t(vec![1, 5], vec![1; 5]))];
        let (l1, l2) = (lab(1), lab(2));
        let calls = [
            ("label", &l1),
            ("label", &l1),
            ("label", &l2),
            ("plain", &long),
            ("plain", &long),
        ];
        let (groups, same) = b.plan(&calls);
        assert_eq!(same, vec![0, 0, 2, 3, 3]);
        assert_eq!(groups, vec![vec![0, 2], vec![3]]);
    }
}
