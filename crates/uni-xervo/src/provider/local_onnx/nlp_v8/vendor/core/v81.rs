// SPDX-License-Identifier: Apache-2.0
//! v8.1 graphs from v8.0-shaped calls, one window at a time.
//!
//! A v8.1 release (its manifest lists `marker_encoder`) splits the relation
//! graph into `marker_encoder` and `relation_head` (the route's likewise) and
//! gives every graph a leading batch of windows: flat index inputs carry
//! global positions (`b * T + t`) and window ids (`*_win`). The pipeline
//! issues the same per-window calls as for v8.0; [`inputs`] adds what a
//! batch of one needs and [`outputs`] gives back v8.0's outputs. As the
//! reference's `kniv_v8.v81` with one window.

use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::Manifest;
use crate::provider::local_onnx::nlp_v8::vendor::core::{Error, NamedTensors, Result, Tensor};

/// Whether `m` describes a v8.1 release.
pub fn is_v81(m: &Manifest) -> bool {
    m.graphs.contains_key("marker_encoder")
}

/// The two halves of a split relation graph.
pub fn split(graph: &str) -> Option<(&'static str, &'static str)> {
    match graph {
        "marker" => Some(("marker_encoder", "relation_head")),
        "route_marker" => Some(("route_marker_encoder", "route_relation_head")),
        _ => None,
    }
}

fn get<'a>(x: &'a NamedTensors, name: &str) -> Result<&'a Tensor> {
    x.iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t)
        .ok_or_else(|| Error::Tensor(format!("no input `{name}`")))
}

fn rows(x: &NamedTensors, name: &str) -> Result<usize> {
    Ok(get(x, name)?.shape().first().copied().unwrap_or(0))
}

fn zeros(n: usize) -> Result<Tensor> {
    Tensor::i64(vec![n], vec![0; n])
}

/// The v8.1 inputs of `graph` (a v8.1 graph name; a split relation graph's
/// head) for one window, from the v8.0 inputs `x`.
pub fn inputs(graph: &str, mut x: NamedTensors) -> Result<NamedTensors> {
    match graph {
        "plain" => {
            for (n, t) in &mut x {
                if n == "sent_ids" {
                    let s = t.shape().first().copied().unwrap_or(0);
                    *t = Tensor::new(vec![1, s], t.clone().into_data())?;
                }
            }
        }
        "span" => {
            let n = rows(&x, "start")?;
            x.push(("span_win".into(), zeros(n)?));
        }
        "relation_head" | "route_relation_head" | "verifier" => {
            let n = rows(&x, "pair_h")?;
            x.push(("pair_win".into(), zeros(n)?));
        }
        "attr" | "route_attr" => {
            let (a, e) = (rows(&x, "pair")?, rows(&x, "ent")?);
            x.push(("fact_win".into(), zeros(a)?));
            x.push(("ent_win".into(), zeros(e)?));
        }
        _ => {}
    }
    Ok(x)
}

/// v8.0's outputs of `graph` from the v8.1 outputs of one window: the
/// relation head's `labels [1,K,D]` become `[K,D]`.
pub fn outputs(graph: &str, mut out: NamedTensors) -> Result<NamedTensors> {
    if matches!(graph, "relation_head" | "route_relation_head") {
        let (_, t) = out
            .get_mut(2)
            .ok_or_else(|| Error::Tensor(format!("{graph}: no labels output")))?;
        let s = t.shape().to_vec();
        if s.len() == 3 && s[0] == 1 {
            *t = Tensor::new(s[1..].to_vec(), t.clone().into_data())?;
        }
    }
    Ok(out)
}

/// A relation head's per-pair inputs.
const PAIR_INPUTS: [&str; 3] = ["pair_h", "pair_t", "pair_win"];

/// The head inputs `x` cut into calls of at most `max` pairs each (the
/// design's limits: past `max_pairs` the split relation graph is called in chunks; each
/// pair's scores depend on that pair alone). One call when `x` has at most
/// `max` pairs, or no pairs.
pub fn chunk_pairs(x: NamedTensors, max: usize) -> Result<Vec<NamedTensors>> {
    let n = rows(&x, "pair_h")?;
    if max == 0 || n <= max {
        return Ok(vec![x]);
    }
    (0..n)
        .step_by(max)
        .map(|a| {
            let b = (a + max).min(n);
            x.iter()
                .map(|(name, t)| {
                    let t = if PAIR_INPUTS.contains(&name.as_str()) {
                        t.rows(a, b)?
                    } else {
                        t.clone()
                    };
                    Ok((name.clone(), t))
                })
                .collect()
        })
        .collect()
}

/// The outputs of chunked head calls as one call's: `logits` and `pair`
/// (outputs 0 and 1, per pair) joined in order; `labels` and `ent` from the
/// first call (they do not depend on the pairs).
pub fn join_pairs(mut outs: Vec<NamedTensors>) -> Result<NamedTensors> {
    if outs.len() <= 1 {
        return outs
            .pop()
            .ok_or_else(|| Error::Tensor("no relation head call".into()));
    }
    let mut first = outs.remove(0);
    for (i, (_, t)) in first.iter_mut().enumerate().take(2) {
        let mut parts = vec![t.clone()];
        for o in &outs {
            parts.push(
                o.get(i)
                    .ok_or_else(|| Error::Tensor("relation head: missing output".into()))?
                    .1
                    .clone(),
            );
        }
        *t = Tensor::concat_rows(&parts)?;
    }
    Ok(first)
}

/// The inputs of a split relation graph's encoder half.
pub fn encoder_inputs(x: &NamedTensors) -> Result<NamedTensors> {
    ["rm_input_ids", "rm_attention_mask"]
        .iter()
        .map(|n| Ok(((*n).to_string(), get(x, n)?.clone())))
        .collect()
}

/// The encoder half's outputs as the head's inputs: `hidden` and
/// `attn_last`, by position (a backend may name outputs by position).
pub fn encoder_outputs(mut out: NamedTensors) -> Result<NamedTensors> {
    if out.len() != 2 {
        return Err(Error::Tensor(format!(
            "relation encoder: {} outputs, expected 2",
            out.len()
        )));
    }
    for ((n, _), want) in out.iter_mut().zip(["hidden", "attn_last"]) {
        *n = want.to_string();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_gets_window_ids() {
        let x = vec![
            (
                "start".to_string(),
                Tensor::i64(vec![3], vec![0, 1, 2]).unwrap(),
            ),
            (
                "end".to_string(),
                Tensor::i64(vec![3], vec![0, 1, 2]).unwrap(),
            ),
        ];
        let y = inputs("span", x).unwrap();
        assert_eq!(y[2].0, "span_win");
        assert_eq!(y[2].1.shape(), &[3]);
    }

    #[test]
    fn labels_lose_the_batch_axis() {
        let t = |s: Vec<usize>| Tensor::f32(s.clone(), vec![0.0; s.iter().product()]).unwrap();
        let out = vec![
            ("logits".to_string(), t(vec![2, 3])),
            ("pair".to_string(), t(vec![2, 4])),
            ("labels".to_string(), t(vec![1, 2, 4])),
            ("ent".to_string(), t(vec![2, 5])),
        ];
        let o = outputs("relation_head", out).unwrap();
        assert_eq!(o[2].1.shape(), &[2, 4]);
    }

    #[test]
    fn pairs_chunk_and_join() {
        let x = vec![
            (
                "hidden".to_string(),
                Tensor::f32(vec![1, 2], vec![0.0; 2]).unwrap(),
            ),
            (
                "pair_h".to_string(),
                Tensor::i64(vec![5], vec![0, 1, 2, 3, 4]).unwrap(),
            ),
            (
                "pair_t".to_string(),
                Tensor::i64(vec![5], vec![5, 6, 7, 8, 9]).unwrap(),
            ),
            ("pair_win".to_string(), zeros(5).unwrap()),
        ];
        let c = chunk_pairs(x.clone(), 2).unwrap();
        assert_eq!(c.len(), 3);
        assert_eq!(c[2][1].1.i64s().unwrap().as_ref(), &[4]);
        assert_eq!(c[1][0].1.shape(), &[1, 2]);
        assert_eq!(chunk_pairs(x, 5).unwrap().len(), 1);
        let out = |p: Vec<f32>| {
            let n = p.len();
            vec![
                (
                    "logits".to_string(),
                    Tensor::f32(vec![n, 1], p.clone()).unwrap(),
                ),
                ("pair".to_string(), Tensor::f32(vec![n, 1], p).unwrap()),
                (
                    "labels".to_string(),
                    Tensor::f32(vec![1, 1, 1], vec![7.0]).unwrap(),
                ),
                (
                    "ent".to_string(),
                    Tensor::f32(vec![1, 1], vec![8.0]).unwrap(),
                ),
            ]
        };
        let j = join_pairs(vec![out(vec![1.0, 2.0]), out(vec![3.0])]).unwrap();
        assert_eq!(j[0].1.f32s().unwrap().as_ref(), &[1.0, 2.0, 3.0]);
        assert_eq!(j[2].1.shape(), &[1, 1, 1]);
    }

    #[test]
    fn sent_ids_get_a_batch_axis() {
        let x = vec![(
            "sent_ids".to_string(),
            Tensor::i64(vec![2], vec![0, 1]).unwrap(),
        )];
        assert_eq!(inputs("plain", x).unwrap()[0].1.shape(), &[1, 2]);
    }
}
