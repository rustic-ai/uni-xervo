// SPDX-License-Identifier: Apache-2.0
//! Coreference clusters.
//!
//! Port of `Kniv.coref` and `link_clusters`: each word's best antecedent
//! (with the "no link" column biased), chains by union-find, then each
//! chain head's span from the `coref_spans` graph.

use std::collections::BTreeMap;

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::ling::{Plain, WindowView, u32_of};
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};

/// Each analysed word's antecedent, in word order, with `bias` added to
/// the "no link" column (float32, as the reference adds a Python float to
/// its float32 copy).
pub fn antecedents(o: &Plain, w: usize, bias: f64) -> Result<Vec<(usize, usize)>> {
    let sc_t = o.get("coref_scores");
    let k1 = sc_t.last_dim();
    let mut sc = sc_t.f32s()?.into_owned();
    #[allow(clippy::cast_possible_truncation)]
    let b = bias as f32;
    for row in sc.chunks_mut(k1.max(1)) {
        row[0] += b;
    }
    let cand_t = o.get("coref_cand");
    let k = cand_t.last_dim();
    let cand = cand_t.i64s()?;
    let mut ante = Vec::new();
    for (wi, row) in sc.chunks(k1.max(1)).take(w).enumerate() {
        let best = npy::argmax(row);
        if best > 0 {
            let a = cand[wi * k + best - 1];
            let a = usize::try_from(a).map_err(|_| Error::Tensor("coref_cand".into()))?;
            ante.push((wi, a));
        }
    }
    Ok(ante)
}

/// `link_clusters`: chains of two words or more, each sorted, in sorted
/// order.
pub fn link_clusters(antecedent: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut parent: BTreeMap<usize, usize> = BTreeMap::new();
    fn find(parent: &mut BTreeMap<usize, usize>, mut x: usize) -> usize {
        parent.entry(x).or_insert(x);
        while parent[&x] != x {
            let gp = parent[&parent[&x]];
            parent.insert(x, gp);
            x = gp;
        }
        x
    }
    for &(w, a) in antecedent {
        // Python evaluates the right-hand side first
        let ra = find(&mut parent, a);
        let rw = find(&mut parent, w);
        parent.insert(rw, ra);
    }
    let keys: Vec<usize> = parent.keys().copied().collect();
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for w in keys {
        let r = find(&mut parent, w);
        groups.entry(r).or_default().push(w);
    }
    let mut out: Vec<Vec<usize>> = groups
        .into_values()
        .filter(|g| g.len() > 1)
        .map(|mut g| {
            g.sort_unstable();
            g
        })
        .collect();
    out.sort();
    out
}

/// Inputs of the `coref_spans` graph for the chains' words (`None`: no
/// chain, no call).
pub fn spans_inputs(
    o: &Plain,
    v: &WindowView<'_>,
    clusters: &[Vec<usize>],
) -> Result<Option<NamedTensors>> {
    let heads: Vec<i64> = clusters
        .iter()
        .flatten()
        .map(|&w| i64::try_from(w).unwrap_or(i64::MAX))
        .collect();
    if heads.is_empty() {
        return Ok(None);
    }
    Ok(Some(vec![
        ("coref_words".into(), o.get("coref_words").clone()),
        ("heads".into(), Tensor::i64(vec![heads.len()], heads)?),
        (
            "sent_of_word".into(),
            Tensor::i64(vec![1, v.sent.len()], v.sent.clone())?,
        ),
    ]))
}

/// Clusters of inclusive word spans from `coref_spans`' outputs.
pub fn spans_decode(
    clusters: &[Vec<usize>],
    span_logits: &Tensor,
    span_pos: &Tensor,
) -> Result<Vec<Vec<[u32; 2]>>> {
    let heads: Vec<usize> = clusters.iter().flatten().copied().collect();
    let lg = span_logits.f32s()?;
    let pos = span_pos.i64s()?;
    let p = span_pos.last_dim();
    if heads.len() * p != pos.len() || lg.len() != pos.len() * 2 {
        return Err(Error::Tensor("coref_spans: shapes".into()));
    }
    #[allow(clippy::cast_possible_truncation)]
    let neg = -1e9f64 as f32;
    let mut span: BTreeMap<usize, [u32; 2]> = BTreeMap::new();
    for (i, &w) in heads.iter().enumerate() {
        let h = i64::try_from(w).unwrap_or(i64::MAX);
        let row = &pos[i * p..(i + 1) * p];
        let st: Vec<f32> = (0..p)
            .map(|j| if row[j] > h { neg } else { lg[(i * p + j) * 2] })
            .collect();
        let en: Vec<f32> = (0..p)
            .map(|j| {
                if row[j] < h {
                    neg
                } else {
                    lg[(i * p + j) * 2 + 1]
                }
            })
            .collect();
        let at = |x: i64| usize::try_from(x).map_err(|_| Error::Tensor("span_pos".into()));
        span.insert(
            w,
            [
                u32_of(at(row[npy::argmax(&st)])?)?,
                u32_of(at(row[npy::argmax(&en)])?)?,
            ],
        );
    }
    Ok(clusters
        .iter()
        .map(|c| c.iter().map(|w| span[w]).collect())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_by_union_find() {
        // 3 -> 1, 5 -> 3, 7 -> 6: {1, 3, 5} and {6, 7}
        assert_eq!(
            link_clusters(&[(3, 1), (5, 3), (7, 6)]),
            vec![vec![1, 3, 5], vec![6, 7]]
        );
        assert!(link_clusters(&[]).is_empty());
    }
}
