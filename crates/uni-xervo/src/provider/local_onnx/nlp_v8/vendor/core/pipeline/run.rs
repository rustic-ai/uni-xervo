// SPDX-License-Identifier: Apache-2.0
//! The orchestration: `Kniv.analyse` and `Kniv.window` as `async fn`s over
//! [`Graphs`].
//!
//! Each graph call is awaited in the reference's order, so the calls of one
//! graph reach the backend in the order the reference made them. The state
//! the reference keeps on its `Kniv` object between calls (the label cache,
//! the relation matrices) lives in a [`Session`]; a binding keeps one per
//! model. The verifier's caller descriptions, which the reference keeps
//! there too, are per request ([`analyse`] carries them window to window).
//!
//! [`analyse_together`] runs a document's windows concurrently instead, so
//! their calls reach the driver together and can be batched
//! ([`crate::provider::local_onnx::nlp_v8::vendor::core::batch`]); its outputs are the sequential run's.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;

use crate::provider::local_onnx::nlp_v8::vendor::core::coref;
use crate::provider::local_onnx::nlp_v8::vendor::core::counts::Counts;
use crate::provider::local_onnx::nlp_v8::vendor::core::entities::{self, Entity};
use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::ling::{self, Plain, WindowView};
use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::{DropProforms, Manifest};
use crate::provider::local_onnx::nlp_v8::vendor::core::npy;
use crate::provider::local_onnx::nlp_v8::vendor::core::open_facts;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{RawEntity, RawFact, RawSentence, RawWindow};
use crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::{Graphs, join_all};
use crate::provider::local_onnx::nlp_v8::vendor::core::relations::{self, MarginRule};
use crate::provider::local_onnx::nlp_v8::vendor::core::schema::{self, Label, LabelCache};
use crate::provider::local_onnx::nlp_v8::vendor::core::settings::Settings;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};
use crate::provider::local_onnx::nlp_v8::vendor::core::tok::{self, Tok};
use crate::provider::local_onnx::nlp_v8::vendor::core::verifier::{self, Cand, Rec, Verifier};
use crate::provider::local_onnx::nlp_v8::vendor::core::window::{self, Input, Window};

/// A loaded model: what the orchestration reads besides the settings.
#[derive(Debug, Clone)]
pub struct Model {
    /// The release manifest.
    pub manifest: Manifest,
    /// The encoder's tokenizer.
    pub tok: Tok,
    /// Subwords per window (`max_subwords`).
    pub max_subwords: usize,
    /// The verifier's packing and texts, where the release has one.
    pub verifier: Option<Verifier>,
    /// The label bank's relations.
    pub bank: Vec<Label>,
}

/// One request (`Kniv.analyse` / `Kniv.extract`).
#[derive(Debug, Clone, Default)]
pub struct Request {
    /// Prose, paragraphs at blank lines (ignored with `turns`).
    pub text: String,
    /// A conversation as `(speaker, text)` turns.
    pub turns: Option<Vec<(String, String)>>,
    /// Relations to extract.
    pub relations: Vec<Label>,
    /// Entity types; empty: the default entity head.
    pub entity_types: Vec<Label>,
    /// Linguistic layers in the output.
    pub linguistic: bool,
    /// Schema-free facts.
    pub open_facts: bool,
    /// Facts per pair (0: the calibrated `rel_top`).
    pub top: usize,
}

/// What the reference keeps on its model object between windows and
/// requests. Cloning shares the cached tensors.
#[derive(Debug, Default, Clone)]
pub struct Session {
    /// Label embeddings by graph and texts.
    pub labels: LabelCache,
    /// Relation matrices for nearest relations by label texts (raw rows),
    /// cleared whole when it reaches [`schema::LABEL_CACHE_CAPACITY`]
    /// entries, as the label cache is ([`Session::put_matrix`]).
    pub matrices: BTreeMap<Vec<String>, std::sync::Arc<Vec<f32>>>,
}

impl Session {
    /// Stores a relation matrix, clearing the matrices first when they hold
    /// [`schema::LABEL_CACHE_CAPACITY`] entries. Changes which calls are
    /// made, never the output.
    pub fn put_matrix(&mut self, texts: Vec<String>, rm: std::sync::Arc<Vec<f32>>) {
        if self.matrices.len() >= schema::LABEL_CACHE_CAPACITY {
            self.matrices.clear();
        }
        self.matrices.insert(texts, rm);
    }
}

fn first_output(out: NamedTensors, graph: &str) -> Result<Tensor> {
    out.into_iter()
        .next()
        .map(|(_, t)| t)
        .ok_or_else(|| Error::Tensor(format!("{graph}: no output")))
}

/// One run of the orchestration.
struct Run<'a> {
    g: &'a Graphs,
    m: &'a Model,
    s: &'a Settings,
    st: &'a RefCell<Session>,
    counts: &'a mut Counts,
    /// The verifier's caller descriptions from the request's last relation
    /// pass that had candidates (`None`: none yet). The reference keeps
    /// them on the verifier across requests; they are cleared per request.
    extra: Option<BTreeMap<String, String>>,
}

impl Run<'_> {
    async fn call(&self, graph: &str, inputs: NamedTensors) -> Result<NamedTensors> {
        if !crate::provider::local_onnx::nlp_v8::vendor::core::v81::is_v81(&self.m.manifest) {
            return self.g.run(graph, inputs).await;
        }
        // v8.1: the same call as one window of the batch-capable graphs; the
        // relation graph as its encoder, then its head
        if let Some((enc, head)) = crate::provider::local_onnx::nlp_v8::vendor::core::v81::split(graph) {
            let mut x = crate::provider::local_onnx::nlp_v8::vendor::core::v81::encoder_outputs(
                self.g
                    .run(enc, crate::provider::local_onnx::nlp_v8::vendor::core::v81::encoder_inputs(&inputs)?)
                    .await?,
            )?;
            x.extend(inputs.into_iter().filter(|(n, _)| n != "rm_input_ids"));
            let max = self.m.manifest.limits.max_pairs as usize;
            let mut outs = Vec::new();
            for c in crate::provider::local_onnx::nlp_v8::vendor::core::v81::chunk_pairs(crate::provider::local_onnx::nlp_v8::vendor::core::v81::inputs(head, x)?, max)? {
                outs.push(self.g.run(head, c).await?);
            }
            return crate::provider::local_onnx::nlp_v8::vendor::core::v81::outputs(head, crate::provider::local_onnx::nlp_v8::vendor::core::v81::join_pairs(outs)?);
        }
        self.g.run(graph, crate::provider::local_onnx::nlp_v8::vendor::core::v81::inputs(graph, inputs)?).await
    }

    /// `label_emb`.
    async fn label_emb(&mut self, texts: &[String], graph: &str) -> Result<Tensor> {
        if let Some(t) = self.st.borrow().labels.get(graph, texts) {
            return Ok(t.clone());
        }
        let out = self
            .call(graph, schema::label_inputs(&self.m.tok, texts)?)
            .await?;
        let t = first_output(out, graph)?;
        self.st.borrow_mut().labels.put(graph, texts, t.clone());
        Ok(t)
    }

    /// `Kniv.window`.
    async fn window(
        &mut self,
        w: &Window,
        rels: &[Label],
        types: &[Label],
        linguistic: bool,
        top: usize,
    ) -> Result<RawWindow> {
        let tokens = &w.tokens;
        let sp: Vec<(usize, usize)> = w.sentence_spans.iter().map(|x| (x[0], x[1])).collect();
        let a = tok::align(tokens, &self.m.tok, self.m.max_subwords)?;
        if a.limit < tokens.len() {
            self.counts.add("window.subword_cut");
        }
        let v = WindowView::new(tokens, &sp, &a.first);
        let o = Plain::new(self.call("plain", ling::plain_inputs(&a, &v)?).await?)?;
        let mut sentences: Vec<RawSentence> = sp
            .iter()
            .map(|&(s, e)| RawSentence {
                start: u32_of(s),
                end: u32_of(e),
                speaker: None,
            })
            .collect();
        let named = w
            .sentence_speakers
            .iter()
            .any(|x| x.as_deref().is_some_and(|y| !y.is_empty()));
        if named {
            for (d, who) in sentences.iter_mut().zip(&w.sentence_speakers) {
                d.speaker.clone_from(who);
            }
        }
        // coreference runs on every window
        let ante = coref::antecedents(&o, v.w, self.s.coref_bias)?;
        let clusters = coref::link_clusters(&ante);
        let chains = match coref::spans_inputs(&o, &v, &clusters)? {
            None => Vec::new(),
            Some(inp) => {
                let out = self.call("coref_spans", inp).await?;
                let (lg, pos) = match out.as_slice() {
                    [a, b, ..] => (&a.1, &b.1),
                    _ => return Err(Error::Tensor("coref_spans outputs".into())),
                };
                coref::spans_decode(&clusters, lg, pos)?
            }
        };
        let mut r = RawWindow {
            tokens: tokens.clone(),
            analysed_words: u32_of(v.w),
            sentences,
            words: None,
            ner: None,
            srl: None,
            sentence_layers: None,
            coref: None,
            entities: Vec::new(),
            facts: Vec::new(),
            open_facts: None,
        };
        if linguistic {
            let labels = &self.m.manifest.labels;
            let heads = ling::heads(&o, &v)?;
            let dr = self
                .call("dep_rel", ling::dep_rel_inputs(&o, &heads)?)
                .await?;
            let dr = first_output(dr, "dep_rel")?;
            r.words = Some(ling::words(&o, &v, &heads, &dr, labels)?);
            r.ner = Some(ling::ner(&o, &v, labels)?);
            r.srl = Some(match ling::srl_inputs(&o, &v)? {
                None => Vec::new(),
                Some((fr, inp)) => {
                    let lg = first_output(self.call("srl_roles", inp).await?, "srl_roles")?;
                    ling::srl_decode(&fr, &lg, &v, &labels.srl)?
                }
            });
            r.sentence_layers = Some(ling::sentence_layers(&o, &v, labels)?);
            r.coref = Some(chains.clone());
        }
        let ents = self.entities(&o, &v, &chains, types).await?;
        let speakers = &w.sentence_speakers;
        let (nodes, facts) = self
            .relations(tokens, &sp, speakers, ents, rels, top)
            .await?;
        r.entities = nodes;
        r.facts = facts;
        if self.s.trim_articles {
            self.counts.add("trim_articles");
            r.entities = entities::trim_articles(tokens, &sp, std::mem::take(&mut r.entities));
        }
        Ok(r)
    }

    /// `Kniv.entities`.
    async fn entities(
        &mut self,
        o: &Plain,
        v: &WindowView<'_>,
        chains: &[Vec<[u32; 2]>],
        types: &[Label],
    ) -> Result<Vec<Entity>> {
        let s = self.s;
        let (ner, span_type) = if types.is_empty() {
            (entities::default_tags(o, v, s.ent_o_bias)?, BTreeMap::new())
        } else {
            let names: Vec<&str> = types.iter().map(|t| t.name.as_str()).collect();
            let texts: Vec<String> = types.iter().map(schema::type_text).collect();
            let cands = entities::span_candidates(v);
            let mut pred = Vec::new();
            if !cands.is_empty() {
                let temb = self.label_emb(&texts, &s.type_graph).await?;
                let lg = first_output(
                    self.call("span", entities::span_inputs(o, &cands, &temb)?)
                        .await?,
                    "span",
                )?;
                let boost = s.span_boost.filter(|&b| b != 0.0);
                let props = match boost {
                    Some(_) => Some(entities::proposals(o, v.w)?),
                    None => None,
                };
                pred = entities::decode_spans(
                    &lg,
                    &cands,
                    s.span_offset,
                    props.as_ref(),
                    s.span_boost.unwrap_or(0.0),
                )?;
                if boost.is_some() {
                    self.counts.add("span_boost");
                }
                if let (false, Some(rg)) = (pred.is_empty(), s.relabel_graph.as_deref()) {
                    let temb2 = self.label_emb(&texts, rg).await?;
                    let spans: Vec<(usize, usize)> = pred.iter().map(|p| (p.0, p.1)).collect();
                    let lg2 = first_output(
                        self.call("span", entities::span_inputs(o, &spans, &temb2)?)
                            .await?,
                        "span",
                    )?;
                    pred = entities::relabel(&pred, &lg2)?;
                }
            }
            entities::typed_tags(&pred, v, &names)?
        };
        let vertex = entities::build_entities(v.tokens, v.sp, &ner, chains, s.entity_coref);
        let ents = entities::entities(vertex, &span_type);
        if s.drop_proforms == DropProforms::Off {
            return Ok(ents);
        }
        self.counts
            .add(format!("drop_proforms.{}", s.drop_proforms_name));
        Ok(entities::drop_proforms(v.tokens, ents, s.drop_proforms))
    }

    /// `Kniv.relations`: nodes (speakers first) and facts.
    async fn relations(
        &mut self,
        tokens: &[String],
        sp: &[(usize, usize)],
        speakers: &[Option<String>],
        ents: Vec<Entity>,
        rels: &[Label],
        top: usize,
    ) -> Result<(Vec<RawEntity>, Vec<RawFact>)> {
        let s = self.s;
        let m = self.m;
        let n = relations::nodes(tokens, sp, speakers, &ents, &m.tok, m.max_subwords)?;
        if n.spans.len() < 2 || rels.is_empty() {
            return Ok((n.nodes, Vec::new()));
        }
        let mi = relations::marker_in(tokens, &n, &m.tok)?;
        let trained = m
            .verifier
            .as_ref()
            .map(|v| v.meta.trained.clone())
            .unwrap_or_default();
        let split = relations::split(rels, s, &trained, !n.parts.is_empty(), self.counts);
        let mut route_facts = Vec::new();
        if !split.routed.is_empty() {
            self.counts.add("route");
            let route = s
                .route
                .as_ref()
                .ok_or(Error::Input("route without a route".into()))?;
            let texts: Vec<String> = split.routed.iter().map(schema::label_text).collect();
            let temb = self.label_emb(&texts, &route.label).await?;
            let out = self
                .call(&route.marker, relations::with_labels(&mi, &temb))
                .await?;
            let lg = out
                .first()
                .ok_or(Error::Tensor("route_marker outputs".into()))?;
            let mut d = relations::route_margins(
                &lg.1,
                &mi.pairs,
                &split.routed,
                s.route_bar().unwrap_or(0.0),
                route.offset,
                top,
            )?;
            self.attributes(&mut d, &route.attr, &out).await?;
            route_facts = d.facts;
        }
        if split.relations.is_empty() {
            return Ok((n.nodes, route_facts));
        }
        let texts: Vec<String> = split.relations.iter().map(schema::label_text).collect();
        let temb = self.label_emb(&texts, "label").await?;
        let out = self
            .call("marker", relations::with_labels(&mi, &temb))
            .await?;
        let lg = out.first().ok_or(Error::Tensor("marker outputs".into()))?;
        let rule = MarginRule {
            settings: s,
            trained: &trained,
            wide: split.wide,
            has_parts: !n.parts.is_empty(),
            top,
        };
        let mut mg = relations::margins(
            &lg.1,
            &mi.pairs,
            &n.nodes,
            &split.relations,
            rule,
            self.counts,
        )?;
        if !mg.candidates.is_empty() {
            let ver = m.verifier.as_ref().ok_or(Error::Input(
                "verifier candidates without a verifier".into(),
            ))?;
            self.extra = Some(if split.wide {
                split
                    .relations
                    .iter()
                    .map(|r| (r.name.clone(), r.description.clone().unwrap_or_default()))
                    .collect()
            } else {
                BTreeMap::new()
            });
            let names: Vec<String> = n.nodes.iter().map(|x| x.text.clone()).collect();
            let rec = Rec {
                tokens,
                sp,
                speakers,
                participants: &n.parts[..n.n_part],
                turns: &n.part_turns,
                entities: &n.spans,
                names: &names,
            };
            let cands: Vec<Cand> = mg
                .candidates
                .iter()
                .map(|c| {
                    let (h, t) = mi.pairs[c.pair];
                    Cand {
                        h,
                        t,
                        rel: split.relations[c.rel].name.clone(),
                    }
                })
                .collect();
            let probs = self.score(ver, &rec, &cands).await?;
            self.counts.add("verifier.decides");
            if mg.candidates.iter().any(|c| c.veto) {
                self.counts.add("verifier.veto");
            }
            relations::verified(&mut mg, &probs, &mi.pairs, &split.relations, &s.ver)?;
        }
        self.attributes(&mut mg.decided, "attr", &out).await?;
        let mut facts = mg.decided.facts;
        facts.extend(route_facts);
        Ok((n.nodes, facts))
    }

    /// The attribute graph over the kept facts.
    async fn attributes(
        &mut self,
        d: &mut relations::Decided,
        graph: &str,
        marker_out: &NamedTensors,
    ) -> Result<()> {
        if d.facts.is_empty() {
            return Ok(());
        }
        let [_, pair, labels, ent, ..] = marker_out.as_slice() else {
            return Err(Error::Tensor("marker outputs".into()));
        };
        let inputs = relations::attr_inputs(&d.keep, &pair.1, &labels.1, &ent.1)?;
        let out = self.call(graph, inputs).await?;
        relations::apply_attributes(d, &out)
    }

    /// `Verifier.score`: one call per pass, in order.
    async fn score(
        &mut self,
        ver: &Verifier,
        rec: &Rec<'_>,
        cands: &[Cand],
    ) -> Result<Vec<Option<Vec<f64>>>> {
        let none = BTreeMap::new();
        let extra = self.extra.as_ref().unwrap_or(&none);
        let passes = ver.passes(&self.m.tok, rec, cands, extra)?;
        let mut outs = Vec::with_capacity(passes.len());
        for p in &passes {
            outs.push(first_output(
                self.call("verifier", p.inputs()?).await?,
                "verifier",
            )?);
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        verifier::assign(cands.len(), &passes, &refs)
    }
}

fn u32_of(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(u32::MAX)
}

/// Unit-length embeddings of short phrases by the `label` graph, each read
/// as a relation label (`relation: <text>`): the optional `embed` hook of
/// kniv-tasks. Cached in `st` like schema labels.
pub async fn embed_labels(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    texts: &[String],
    st: &mut Session,
) -> Result<Vec<Vec<f32>>> {
    let labels: Vec<String> = texts
        .iter()
        .map(|t| {
            schema::label_text(&Label {
                name: t.clone(),
                description: None,
            })
        })
        .collect();
    embed_texts(g, m, s, &labels, st).await
}

/// Unit-length embeddings of texts as written by the `label` graph (no
/// `relation:` prefix; known entries use `entity type: {type}. {name}.
/// {description}`). Cached like schema labels.
pub async fn embed_texts(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    labels: &[String],
    st: &mut Session,
) -> Result<Vec<Vec<f32>>> {
    let texts = labels;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let labels = labels.to_vec();
    let cell = RefCell::new(std::mem::take(st));
    let mut counts = Counts::default();
    let out = {
        let mut run = Run {
            g,
            m,
            s,
            st: &cell,
            counts: &mut counts,
            extra: None,
        };
        run.label_emb(&labels, "label").await
    };
    *st = cell.into_inner();
    let t = out?;
    let flat = t.f32s()?;
    let n = texts.len();
    if n == 0 || flat.len() % n != 0 {
        return Err(Error::Tensor(format!(
            "label: {} values for {n} texts",
            flat.len()
        )));
    }
    let d = flat.len() / n;
    Ok(flat
        .chunks(d)
        .map(|row| {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter()
                .map(|x| if norm > 0.0 { x / norm } else { 0.0 })
                .collect()
        })
        .collect())
}

/// Schema work hoisted out of documents: the label embeddings a request
/// with `rels` and `types` asks for (`type_label`, its relabel graph, the
/// relation `label` texts and the routed ones, for prose and for
/// conversations), stored in `st`. Later runs with the same schema find
/// them cached; outputs are the same with or without this step.
pub async fn prepare(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    rels: &[Label],
    types: &[Label],
    st: &mut Session,
) -> Result<()> {
    let cell = RefCell::new(std::mem::take(st));
    let out = prepare_in(g, m, s, rels, types, &cell).await;
    *st = cell.into_inner();
    out
}

async fn prepare_in(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    rels: &[Label],
    types: &[Label],
    st: &RefCell<Session>,
) -> Result<()> {
    let mut counts = Counts::default();
    let mut run = Run {
        g,
        m,
        s,
        st,
        counts: &mut counts,
        extra: None,
    };
    if !types.is_empty() {
        let texts: Vec<String> = types.iter().map(schema::type_text).collect();
        run.label_emb(&texts, &s.type_graph).await?;
        if let Some(rg) = s.relabel_graph.as_deref() {
            run.label_emb(&texts, rg).await?;
        }
    }
    if rels.is_empty() {
        return Ok(());
    }
    let trained = m
        .verifier
        .as_ref()
        .map(|v| v.meta.trained.clone())
        .unwrap_or_default();
    let mut c = Counts::default();
    for has_parts in [false, true] {
        let split = relations::split(rels, s, &trained, has_parts, &mut c);
        if !split.relations.is_empty() {
            let texts: Vec<String> = split.relations.iter().map(schema::label_text).collect();
            run.label_emb(&texts, "label").await?;
        }
        if let (false, Some(route)) = (split.routed.is_empty(), s.route.as_ref()) {
            let texts: Vec<String> = split.routed.iter().map(schema::label_text).collect();
            run.label_emb(&texts, &route.label).await?;
        }
    }
    Ok(())
}

/// A schema's label embeddings as the pipeline feeds them to the heads,
/// for training heads outside the runtime (experimental, tied to the model
/// generation): `type_emb` from the type graph over `type_text`,
/// `relabel_emb` from the relabel graph over the same texts (models with a
/// `type_relabel` component: the span head re-scores the kept spans with
/// them and each takes its best type, see [`entities::relabel`]), and
/// `label_emb` from `label` over `label_text` for every relation, in schema
/// order (those the base would route included: a pack's relations carry
/// offsets, so the marker pass scores them).
#[derive(Debug, Clone, Default)]
pub struct SchemaEmbeddings {
    /// `[K, L]` for the entity types, in schema order; none without types.
    pub type_emb: Option<Tensor>,
    /// The graph that made `type_emb`.
    pub type_graph: String,
    /// `[K, L]` for the entity types from the relabel graph, in schema
    /// order; none without types or without a relabel graph.
    pub relabel_emb: Option<Tensor>,
    /// The relabel graph, when the model has one.
    pub relabel_graph: Option<String>,
    /// The relations `label_emb` rows follow.
    pub relations: Vec<String>,
    /// `[K, L]` for `relations`; none without relations.
    pub label_emb: Option<Tensor>,
}

/// [`SchemaEmbeddings`] of `rels` and `types`.
pub async fn schema_embeddings(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    rels: &[Label],
    types: &[Label],
) -> Result<SchemaEmbeddings> {
    let st = RefCell::new(Session::default());
    let mut counts = Counts::default();
    let mut run = Run {
        g,
        m,
        s,
        st: &st,
        counts: &mut counts,
        extra: None,
    };
    let mut out = SchemaEmbeddings {
        type_graph: s.type_graph.clone(),
        relabel_graph: s.relabel_graph.clone(),
        ..Default::default()
    };
    if !types.is_empty() {
        let texts: Vec<String> = types.iter().map(schema::type_text).collect();
        out.type_emb = Some(run.label_emb(&texts, &s.type_graph).await?);
        if let Some(rg) = s.relabel_graph.as_deref() {
            out.relabel_emb = Some(run.label_emb(&texts, rg).await?);
        }
    }
    if !rels.is_empty() {
        // every relation, routed or not: a pack gives its relations offsets,
        // so the relation head scores them all
        let texts: Vec<String> = rels.iter().map(schema::label_text).collect();
        out.label_emb = Some(run.label_emb(&texts, "label").await?);
        out.relations = rels.iter().map(|r| r.name.clone()).collect();
    }
    Ok(out)
}

/// `Kniv.analyse`: one raw window per window of the input, the windows one
/// after another (the reference's order of calls).
pub async fn analyse(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    req: &Request,
    st: &mut Session,
    counts: &mut Counts,
) -> Result<Vec<RawWindow>> {
    let cell = RefCell::new(std::mem::take(st));
    let out = request(g, m, s, req, &cell, counts, false).await;
    *st = cell.into_inner();
    out
}

/// [`analyse`] with the document's windows run concurrently: their graph
/// calls reach the driver together, for batching. Open facts still run in
/// window order (each reads the verifier descriptions of the last relation
/// pass before it). Outputs and counts are [`analyse`]'s; the order of
/// calls is not, and a label cache miss two windows share may be issued
/// twice (identical calls, which the batcher runs once).
pub async fn analyse_together(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    req: &Request,
    st: &mut Session,
    counts: &mut Counts,
) -> Result<Vec<RawWindow>> {
    let cell = RefCell::new(std::mem::take(st));
    let out = request(g, m, s, req, &cell, counts, true).await;
    *st = cell.into_inner();
    out
}

type WindowPass<'f> = Pin<
    Box<dyn Future<Output = Result<(RawWindow, Counts, Option<BTreeMap<String, String>>)>> + 'f>,
>;

async fn request(
    g: &Graphs,
    m: &Model,
    s: &Settings,
    req: &Request,
    st: &RefCell<Session>,
    counts: &mut Counts,
    together: bool,
) -> Result<Vec<RawWindow>> {
    let input = match &req.turns {
        Some(t) => Input::Turns(t),
        None => Input::Text(&req.text),
    };
    let ws = window::windows(input);
    if req.turns.is_some() {
        counts.add("conversation");
    }
    let top = if req.top == 0 {
        s.top as usize
    } else {
        req.top
    };
    let layers = req.linguistic || req.open_facts;
    let mut out = Vec::with_capacity(ws.windows.len());
    if !together {
        let mut run = Run {
            g,
            m,
            s,
            st,
            counts,
            extra: None,
        };
        for w in &ws.windows {
            let r = run
                .window(w, &req.relations, &req.entity_types, layers, top)
                .await?;
            out.push(run.finish(w, r, req).await?);
        }
        return Ok(out);
    }
    let passes: Vec<WindowPass<'_>> = ws
        .windows
        .iter()
        .map(|w| {
            Box::pin(async move {
                let mut c = Counts::default();
                let mut run = Run {
                    g,
                    m,
                    s,
                    st,
                    counts: &mut c,
                    extra: None,
                };
                let r = run
                    .window(w, &req.relations, &req.entity_types, layers, top)
                    .await?;
                let extra = run.extra.take();
                Ok((r, c, extra))
            }) as WindowPass<'_>
        })
        .collect();
    let done = join_all(passes).await;
    let mut run = Run {
        g,
        m,
        s,
        st,
        counts,
        extra: None,
    };
    for (w, d) in ws.windows.iter().zip(done) {
        let (r, c, extra) = d?;
        run.counts.merge(&c);
        if extra.is_some() {
            run.extra = extra;
        }
        out.push(run.finish(w, r, req).await?);
    }
    Ok(out)
}

impl Run<'_> {
    /// The open facts of a window, where the request asks for them.
    async fn finish(&mut self, w: &Window, mut r: RawWindow, req: &Request) -> Result<RawWindow> {
        if req.open_facts {
            let facts = self.open(w, &r, &req.relations).await?;
            r.open_facts = Some(facts);
            self.counts.add("open_facts");
            if !req.linguistic {
                r.words = None;
                r.ner = None;
                r.srl = None;
                r.sentence_layers = None;
                r.coref = None;
            }
        }
        Ok(r)
    }

    /// `decode`, `verify_open` and `nearest_relations` for one window.
    async fn open(
        &mut self,
        w: &Window,
        r: &RawWindow,
        rels: &[Label],
    ) -> Result<Vec<crate::provider::local_onnx::nlp_v8::vendor::core::output::RawOpenFact>> {
        let m = self.m;
        let mut facts = open_facts::decode(r);
        if let (Some(ver), Some(vs)) = (m.verifier.as_ref(), self.s.verifier()) {
            let oc = open_facts::open_cands(&w.tokens, &facts);
            let mut probs = Vec::new();
            if !oc.cands.is_empty() {
                let sp: Vec<(usize, usize)> =
                    w.sentence_spans.iter().map(|x| (x[0], x[1])).collect();
                let rec = Rec {
                    tokens: &w.tokens,
                    sp: &sp,
                    speakers: &w.sentence_speakers,
                    participants: &[],
                    turns: &[],
                    entities: &oc.entities,
                    names: &oc.names,
                };
                probs = self.score(ver, &rec, &oc.cands).await?;
            }
            facts = open_facts::verify_open(facts, &oc.at, &probs, vs.open_threshold)?;
        }
        if facts.is_empty() {
            return Ok(facts);
        }
        let cand =
            open_facts::nearest_candidates(rels, &m.bank, &m.manifest.label_bank.deprecated_marker);
        if cand.is_empty() {
            return Ok(facts);
        }
        let texts: Vec<String> = cand.iter().map(schema::label_text).collect();
        let cached = self.st.borrow().matrices.get(&texts).cloned();
        let rm = if let Some(rm) = cached {
            rm
        } else {
            if texts.len() > schema::LABEL_CHUNK {
                self.counts.add("label.chunked");
            }
            let mut rm: Vec<f32> = Vec::new();
            for ch in texts.chunks(schema::LABEL_CHUNK) {
                let out = self
                    .call("label", schema::label_inputs(&m.tok, ch)?)
                    .await?;
                rm.extend(first_output(out, "label")?.f32s()?.iter());
            }
            let rm = std::sync::Arc::new(rm);
            self.st.borrow_mut().put_matrix(texts, rm.clone());
            rm
        };
        let d = rm.len() / cand.len();
        let ru = npy::unit_rows(&rm, d);
        let ptexts = open_facts::predicate_texts(&facts);
        let p = self.label_emb(&ptexts, "label").await?;
        open_facts::nearest(&mut facts, &cand, &ru, &p.f32s()?, d)?;
        Ok(facts)
    }
}

/// One window's encoder features, for training heads outside the runtime
/// (`Kniv.features`): the `plain` graph's inputs and outputs as the pipeline
/// builds and reads them, and the span candidates the entity head scores.
#[derive(Debug, Clone)]
pub struct WindowFeatures {
    /// The window's words.
    pub tokens: Vec<String>,
    /// Sentences as `[start, end)` word ranges.
    pub sentence_spans: Vec<[usize; 2]>,
    /// Words that fit the subword limit (the graphs see only these).
    pub analysed: usize,
    /// The `plain` graph's inputs, as given to the release's graph (v8.1:
    /// `sent_ids` with its batch axis).
    pub inputs: NamedTensors,
    /// The `plain` graph's outputs.
    pub outputs: NamedTensors,
    /// Span candidates as `[start, end)` word ranges, in the order the
    /// entity head's `span_words` rows follow.
    pub candidates: Vec<(usize, usize)>,
}

/// Runs the `plain` graph on every window of `input` and returns its
/// features. No other graph runs.
pub async fn features(g: &Graphs, m: &Model, input: Input<'_>) -> Result<Vec<WindowFeatures>> {
    let ws = window::windows(input);
    let mut out = Vec::with_capacity(ws.windows.len());
    for w in &ws.windows {
        let sp: Vec<(usize, usize)> = w.sentence_spans.iter().map(|x| (x[0], x[1])).collect();
        let a = tok::align(&w.tokens, &m.tok, m.max_subwords)?;
        let v = WindowView::new(&w.tokens, &sp, &a.first);
        let mut inputs = ling::plain_inputs(&a, &v)?;
        if crate::provider::local_onnx::nlp_v8::vendor::core::v81::is_v81(&m.manifest) {
            inputs = crate::provider::local_onnx::nlp_v8::vendor::core::v81::inputs("plain", inputs)?;
        }
        let outputs = g.run("plain", inputs.clone()).await?;
        out.push(WindowFeatures {
            tokens: w.tokens.clone(),
            sentence_spans: w.sentence_spans.clone(),
            analysed: a.first.len(),
            inputs,
            outputs,
            candidates: entities::span_candidates(&v),
        });
    }
    Ok(out)
}

/// One window's relation-head inputs for entities the caller gives, for
/// training heads outside the runtime (experimental: tied to the model
/// generation). The nodes are built as the pipeline builds them (speakers
/// first, then entities with a mention in the analysed words).
#[derive(Debug, Clone)]
pub struct RelationFeatures {
    /// The window's nodes, speakers first.
    pub nodes: Vec<RawEntity>,
    /// Number of speaker nodes.
    pub n_speakers: usize,
    /// Per entity node: its index among the window's entities given.
    pub entity_of: Vec<usize>,
    /// `(head, tail)` node pairs, in the order of the `pair_*` rows.
    pub pairs: Vec<(usize, usize)>,
    /// The `relation_head` inputs but `label_emb` and `pair_win`: `hidden`,
    /// `attn_last` (the `marker_encoder` outputs), `rm_attention_mask`,
    /// `men_pos`, `men_ent`, `ent_ids`, `pair_h`, `pair_t`. Empty with
    /// fewer than two nodes (the pipeline makes no relation call).
    pub inputs: NamedTensors,
}

/// Runs `marker_encoder` on every window of `input` with `entities[i]`
/// (each entity a list of `[start, end)` word mentions of window `i`) and
/// returns the relation head's inputs. Needs a v8.1 release.
pub async fn relation_features(
    g: &Graphs,
    m: &Model,
    input: Input<'_>,
    entities: &[Vec<Vec<(usize, usize)>>],
) -> Result<Vec<RelationFeatures>> {
    if !crate::provider::local_onnx::nlp_v8::vendor::core::v81::is_v81(&m.manifest) {
        return Err(Error::Input(
            "relation features need a release with marker_encoder (v8.1)".into(),
        ));
    }
    let ws = window::windows(input);
    if entities.len() > ws.windows.len() {
        return Err(Error::Input(format!(
            "relation features: entities for {} windows, the input has {}",
            entities.len(),
            ws.windows.len()
        )));
    }
    let mut out = Vec::with_capacity(ws.windows.len());
    for (i, w) in ws.windows.iter().enumerate() {
        let sp: Vec<(usize, usize)> = w.sentence_spans.iter().map(|x| (x[0], x[1])).collect();
        let mut ents = Vec::new();
        for ms in entities.get(i).map(Vec::as_slice).unwrap_or_default() {
            let mut ms = ms.clone();
            if ms.iter().any(|&(a, b)| a >= b || b > w.tokens.len()) {
                return Err(Error::Input(format!(
                    "relation features: window {i}: a mention outside its {} words",
                    w.tokens.len()
                )));
            }
            ms.sort_unstable();
            ms.dedup();
            ents.push(Entity {
                kind: String::new(),
                mentions: ms,
            });
        }
        let n = relations::nodes(
            &w.tokens,
            &sp,
            &w.sentence_speakers,
            &ents,
            &m.tok,
            m.max_subwords,
        )?;
        let (mut inputs, mut pairs) = (Vec::new(), Vec::new());
        if n.spans.len() >= 2 {
            let mi = relations::marker_in(&w.tokens, &n, &m.tok)?;
            inputs = crate::provider::local_onnx::nlp_v8::vendor::core::v81::encoder_outputs(
                g.run("marker_encoder", crate::provider::local_onnx::nlp_v8::vendor::core::v81::encoder_inputs(&mi.inputs)?)
                    .await?,
            )?;
            inputs.extend(mi.inputs.into_iter().filter(|(x, _)| x != "rm_input_ids"));
            pairs = mi.pairs;
        }
        out.push(RelationFeatures {
            nodes: n.nodes,
            n_speakers: n.n_part,
            entity_of: n.entity_of,
            pairs,
            inputs,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relation_matrices_are_bounded_like_the_label_cache() {
        let mut st = Session::default();
        let cap = schema::LABEL_CACHE_CAPACITY;
        for i in 0..cap {
            st.put_matrix(vec![i.to_string()], std::sync::Arc::new(vec![0.0]));
        }
        assert_eq!(st.matrices.len(), cap);
        st.put_matrix(vec!["next".into()], std::sync::Arc::new(vec![1.0]));
        assert_eq!(st.matrices.len(), 1);
        assert_eq!(*st.matrices[&vec!["next".to_string()]], [1.0]);
    }
}
