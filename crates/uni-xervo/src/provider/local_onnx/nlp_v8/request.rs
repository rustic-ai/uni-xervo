// SPDX-License-Identifier: Apache-2.0
// Copyright 2024-2026 Dragonscale Team

//! [`NlpRequest`] to a kniv request and its calibration overrides (§5.8).
//!
//! kniv returns every linguistic layer from one graph call, so the task
//! flags decide only whether the layers are decoded at all
//! (`Request::linguistic`); which of them reach [`NlpResult`] is filtered in
//! the projection. Entities are always computed. Work nothing requested
//! reads is skipped (the flags are read [`expanded`](NlpTasks::expanded), as
//! the projection reads them):
//!
//! - the schema's relations are kept only when facts are asked for: the
//!   `FACTS` flag, the document (its `facts`), or open facts (which start
//!   from them). Without them no relation graph runs;
//! - its entity types are kept only when entities are asked for (`ENTITIES`,
//!   which `FACTS` implies), the document, or open facts. They change the
//!   entities themselves, so they stay whenever entities are read.
//!
//! [`NlpResult`]: crate::traits::NlpResult

use super::vendor::core::manifest::{EntityCoref, Limits, SpeakerMode, VerifierScope};
use super::vendor::core::pipeline::run::Request;
use super::vendor::core::schema::{Label, check_labels};
use super::vendor::core::settings::{Overrides, ProformSetting, VerifierOverride, VerifierPatch};
use crate::error::{Result, RuntimeError};
use crate::traits::{
    LabelSpec, NlpCalibrationOverrides, NlpRequest, NlpTasks, NlpVerifierOverride,
    NlpVerifierScope, NlpVerifierSpeakers,
};

/// Task flags whose layers come from kniv's linguistic pass.
pub(super) const LINGUISTIC_TASKS: NlpTasks = NlpTasks::POS
    .union(NlpTasks::NER)
    .union(NlpTasks::DEP)
    .union(NlpTasks::SRL)
    .union(NlpTasks::MORPH)
    .union(NlpTasks::LEMMA)
    .union(NlpTasks::SENTIMENT)
    .union(NlpTasks::CLS)
    .union(NlpTasks::COREF);

fn label(spec: &LabelSpec) -> Label {
    Label {
        name: spec.name.clone(),
        description: spec.description.clone(),
    }
}

/// The kniv request for `request`, checked against the release's limits.
///
/// Refusals are [`RuntimeError::InferenceError`]s. A label name repeated
/// with a different description is kniv's own check, in its wording. The
/// rest are this wrapper's checks, which kniv-core does not make: empty
/// input, and more input bytes or more relations than the release's
/// `limits` allow. Upstream kniv returns an empty output for empty input;
/// this wrapper refuses it.
pub(super) fn build(request: &NlpRequest<'_>, limits: &Limits) -> Result<Request> {
    let input_err = |message: String| RuntimeError::InferenceError(message);
    let turns: Option<Vec<(String, String)>> = request.turns.map(|turns| {
        turns
            .iter()
            .map(|t| (t.speaker.to_string(), t.text.to_string()))
            .collect()
    });
    let (empty, bytes) = match &turns {
        Some(ts) => (
            ts.iter().all(|(_, t)| t.trim().is_empty()),
            ts.iter().map(|(s, t)| s.len() + t.len()).sum::<usize>(),
        ),
        None => (request.text.trim().is_empty(), request.text.len()),
    };
    if empty {
        return Err(input_err(
            "invalid input: the request has no text and no turns".to_string(),
        ));
    }
    if u64::try_from(bytes).unwrap_or(u64::MAX) > limits.max_input_bytes {
        return Err(input_err(format!(
            "invalid input: the input is {bytes} bytes, over the release's limit of {}",
            limits.max_input_bytes
        )));
    }

    let tasks = request.tasks.expanded();
    let open_facts = request
        .calibration
        .and_then(|c| c.open_facts)
        .unwrap_or(false);
    let wants_facts = tasks.contains(NlpTasks::FACTS) || request.document || open_facts;
    let wants_entities = tasks.contains(NlpTasks::ENTITIES) || request.document || open_facts;

    let (relations, entity_types, top) = match request.schema {
        Some(schema) => (
            schema.relations.iter().map(label).collect::<Vec<_>>(),
            schema
                .entity_types
                .as_ref()
                .map(|t| t.iter().map(label).collect())
                .unwrap_or_default(),
            schema.top_per_pair.unwrap_or(0),
        ),
        None => (Vec::new(), Vec::new(), 0),
    };
    let to_inference = |e: super::vendor::core::Error| input_err(e.to_string());
    check_labels(&relations).map_err(to_inference)?;
    check_labels(&entity_types).map_err(to_inference)?;
    if u32::try_from(relations.len()).unwrap_or(u32::MAX) > limits.max_relations {
        return Err(input_err(format!(
            "invalid input: {} relations, over the release's limit of {}",
            relations.len(),
            limits.max_relations
        )));
    }
    // Checked as given, then dropped where nothing reads them.
    let relations = if wants_facts { relations } else { Vec::new() };
    let entity_types = if wants_entities {
        entity_types
    } else {
        Vec::new()
    };

    Ok(Request {
        text: if turns.is_some() {
            String::new()
        } else {
            request.text.to_string()
        },
        turns,
        relations,
        entity_types,
        linguistic: tasks.intersects(LINGUISTIC_TASKS),
        open_facts,
        top,
    })
}

/// kniv's overrides for `overrides`; `alias` names the model in errors.
///
/// `rel_offsets` and `ent_o_bias` have no per-request form in v8 and are
/// refused rather than ignored.
pub(super) fn overrides(
    overrides: Option<&NlpCalibrationOverrides>,
    alias: &str,
) -> Result<Overrides> {
    let Some(o) = overrides else {
        return Ok(Overrides::default());
    };
    let refuse = |what: &str| {
        RuntimeError::Config(format!(
            "Calibration override '{what}' cannot be set per request on the kniv v8 model on alias \
             '{alias}'"
        ))
    };
    if !o.rel_offsets.is_empty() {
        return Err(refuse("rel_offsets"));
    }
    if o.ent_o_bias.is_some() {
        return Err(refuse("ent_o_bias"));
    }
    let entity_coref = match o.entity_coref.as_deref() {
        None => None,
        Some("all") => Some(EntityCoref::All),
        Some("compatible") => Some(EntityCoref::Compatible),
        Some("none") => Some(EntityCoref::None),
        Some(other) => {
            return Err(RuntimeError::Config(format!(
                "Calibration override 'entity_coref' must be 'all', 'compatible' or 'none', got \
                 '{other}' (alias '{alias}')"
            )));
        }
    };
    let drop_proforms = match o.drop_proforms.as_deref() {
        None => None,
        Some("off") => Some(ProformSetting::Flag(false)),
        Some(mode @ ("all" | "spatial")) => Some(ProformSetting::Mode(mode.to_string())),
        Some(other) => {
            return Err(RuntimeError::Config(format!(
                "Calibration override 'drop_proforms' must be 'off', 'all' or 'spatial', got \
                 '{other}' (alias '{alias}')"
            )));
        }
    };
    let verifier = o.verifier.as_ref().map(|v| match v {
        NlpVerifierOverride::Off => VerifierOverride::Enabled(false),
        NlpVerifierOverride::Patch(p) => VerifierOverride::Set(VerifierPatch {
            threshold: p.threshold.map(f64::from),
            floor: p.floor.map(f64::from),
            veto: p.veto.map(f64::from),
            open_threshold: p.open_threshold.map(f64::from),
            speakers: p.speakers.map(|m| match m {
                NlpVerifierSpeakers::Margin => SpeakerMode::Margin,
                NlpVerifierSpeakers::Verifier => SpeakerMode::Verifier,
            }),
            scope: p.scope.map(|m| match m {
                NlpVerifierScope::Trained => VerifierScope::Trained,
                NlpVerifierScope::Conversation => VerifierScope::Conversation,
                NlpVerifierScope::All => VerifierScope::All,
            }),
        }),
    });
    Ok(Overrides {
        verifier,
        drop_proforms,
        entity_coref,
        span_boost: o.span_boost.map(|b| b.map(f64::from)),
        trim_articles: o.trim_articles,
        unseen_offset: o.unseen_offset.map(f64::from),
        span_offset: o.span_offset.map(f64::from),
        coref_link_bias: o.coref_link_bias.map(f64::from),
    })
}

#[cfg(test)]
mod tests {
    use super::super::vendor::core::manifest::WordPool;
    use super::*;
    use crate::traits::{ExtractionSchema, NlpVerifierPatch, Turn};

    fn limits() -> Limits {
        Limits {
            max_subwords: 512,
            max_words: 512,
            word_pool: WordPool::First,
            coref_k: 20,
            label_max_subwords: 32,
            marker_max_subwords: 512,
            span_max_width: 12,
            label_chunk: 64,
            verifier_truncation: [256, 64],
            max_input_bytes: 64,
            max_relations: 2,
            max_pairs: 4096,
        }
    }

    #[test]
    fn linguistic_follows_any_layer_flag() {
        for flag in [
            NlpTasks::POS,
            NlpTasks::NER,
            NlpTasks::DEP,
            NlpTasks::SRL,
            NlpTasks::MORPH,
            NlpTasks::LEMMA,
            NlpTasks::SENTIMENT,
            NlpTasks::CLS,
            NlpTasks::COREF,
        ] {
            let r = build(&NlpRequest::new("Ada sat.", flag), &limits()).unwrap();
            assert!(r.linguistic, "{flag:?}");
        }
        for flags in [NlpTasks::ENTITIES, NlpTasks::FACTS, NlpTasks::empty()] {
            let r = build(&NlpRequest::new("Ada sat.", flags), &limits()).unwrap();
            assert!(!r.linguistic, "{flags:?}");
        }
    }

    #[test]
    fn schema_maps_onto_the_request() {
        let schema = ExtractionSchema {
            relations: vec![LabelSpec::described("lives in", "the place the head lives")],
            entity_types: Some(vec![LabelSpec::name("person")]),
            top_per_pair: Some(2),
        };
        let r = build(
            &NlpRequest::new("Ada sat.", NlpTasks::FACTS).with_schema(&schema),
            &limits(),
        )
        .unwrap();
        assert_eq!(r.relations.len(), 1);
        assert_eq!(r.relations[0].name, "lives in");
        assert_eq!(
            r.relations[0].description.as_deref(),
            Some("the place the head lives")
        );
        assert_eq!(r.entity_types[0].name, "person");
        assert_eq!(r.top, 2);
        assert!(!r.open_facts);

        // no types: the default entity head; no top: the release's rel_top
        let schema = ExtractionSchema::default();
        let r = build(
            &NlpRequest::new("Ada sat.", NlpTasks::FACTS).with_schema(&schema),
            &limits(),
        )
        .unwrap();
        assert!(r.entity_types.is_empty());
        assert_eq!(r.top, 0);
    }

    /// Relations reach kniv only when facts are read, entity types only
    /// when entities are.
    #[test]
    fn unrequested_schema_parts_are_dropped() {
        let schema = ExtractionSchema {
            relations: vec![LabelSpec::name("employer")],
            entity_types: Some(vec![LabelSpec::name("person")]),
            top_per_pair: None,
        };
        let open = NlpCalibrationOverrides {
            open_facts: Some(true),
            ..Default::default()
        };
        let kept = |req: NlpRequest<'_>| {
            let r = build(&req.with_schema(&schema), &limits()).unwrap();
            (!r.relations.is_empty(), !r.entity_types.is_empty())
        };
        let text = "Ada sat.";
        // (relations, entity types)
        assert_eq!(kept(NlpRequest::new(text, NlpTasks::FACTS)), (true, true));
        assert_eq!(kept(NlpRequest::new(text, NlpTasks::ALL)), (true, true));
        assert_eq!(
            kept(NlpRequest::new(text, NlpTasks::ENTITIES)),
            (false, true)
        );
        assert_eq!(
            kept(NlpRequest::new(text, NlpTasks::POS | NlpTasks::NER)),
            (false, false)
        );
        assert_eq!(
            kept(NlpRequest::new(text, NlpTasks::empty())),
            (false, false)
        );
        assert_eq!(
            kept(NlpRequest::new(text, NlpTasks::POS).with_document(true)),
            (true, true)
        );
        assert_eq!(
            kept(NlpRequest::new(text, NlpTasks::POS).with_calibration(&open)),
            (true, true)
        );
    }

    /// A dropped part is still checked: a bad schema fails whatever the
    /// tasks.
    #[test]
    fn dropped_schema_parts_are_still_checked() {
        let schema = ExtractionSchema {
            relations: vec![
                LabelSpec::described("employer", "a"),
                LabelSpec::described("employer", "b"),
            ],
            ..Default::default()
        };
        let err = build(
            &NlpRequest::new("Ada sat.", NlpTasks::POS).with_schema(&schema),
            &limits(),
        )
        .unwrap_err();
        assert!(matches!(err, RuntimeError::InferenceError(_)), "{err}");
    }

    #[test]
    fn turns_replace_the_text() {
        let turns = [
            Turn::new("ann", "I live in Lisbon."),
            Turn::new("bo", "Nice."),
        ];
        let r = build(&NlpRequest::from_turns(&turns, NlpTasks::ALL), &limits()).unwrap();
        assert_eq!(r.text, "");
        assert_eq!(
            r.turns.unwrap(),
            [
                ("ann".to_string(), "I live in Lisbon.".to_string()),
                ("bo".to_string(), "Nice.".to_string())
            ]
        );
    }

    #[test]
    fn open_facts_come_from_the_override() {
        let o = NlpCalibrationOverrides {
            open_facts: Some(true),
            ..Default::default()
        };
        let r = build(
            &NlpRequest::new("Ada sat.", NlpTasks::FACTS).with_calibration(&o),
            &limits(),
        )
        .unwrap();
        assert!(r.open_facts);
    }

    #[test]
    fn refused_inputs_are_inference_errors() {
        let empty = build(&NlpRequest::new("  ", NlpTasks::ALL), &limits()).unwrap_err();
        assert!(matches!(empty, RuntimeError::InferenceError(_)), "{empty}");

        let long = "word ".repeat(20);
        let err = build(&NlpRequest::new(&long, NlpTasks::ALL), &limits()).unwrap_err();
        assert!(matches!(err, RuntimeError::InferenceError(ref m) if m.contains("limit")));

        let schema = ExtractionSchema {
            relations: vec![
                LabelSpec::described("employer", "a"),
                LabelSpec::described("employer", "b"),
            ],
            ..Default::default()
        };
        let err = build(
            &NlpRequest::new("Ada sat.", NlpTasks::FACTS).with_schema(&schema),
            &limits(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeError::InferenceError(ref m) if m.contains("duplicate label")),
            "{err}"
        );

        let schema = ExtractionSchema {
            relations: vec![
                LabelSpec::name("a"),
                LabelSpec::name("b"),
                LabelSpec::name("c"),
            ],
            ..Default::default()
        };
        let err = build(
            &NlpRequest::new("Ada sat.", NlpTasks::FACTS).with_schema(&schema),
            &limits(),
        )
        .unwrap_err();
        assert!(matches!(err, RuntimeError::InferenceError(ref m) if m.contains("relations")));
    }

    #[test]
    fn passed_through_overrides() {
        let o = NlpCalibrationOverrides {
            unseen_offset: Some(-1.0),
            span_offset: Some(0.5),
            coref_link_bias: Some(0.25),
            entity_coref: Some("compatible".into()),
            ..Default::default()
        };
        let k = overrides(Some(&o), "nlp/v8").unwrap();
        assert_eq!(k.unseen_offset, Some(-1.0));
        assert_eq!(k.span_offset, Some(0.5));
        assert_eq!(k.coref_link_bias, Some(0.25));
        assert_eq!(k.entity_coref, Some(EntityCoref::Compatible));
        assert_eq!(overrides(None, "nlp/v8").unwrap(), Overrides::default());
    }

    #[test]
    fn v8_overrides() {
        let o = NlpCalibrationOverrides {
            verifier: Some(NlpVerifierOverride::Off),
            drop_proforms: Some("spatial".into()),
            span_boost: Some(None),
            trim_articles: Some(false),
            ..Default::default()
        };
        let k = overrides(Some(&o), "nlp/v8").unwrap();
        assert_eq!(k.verifier, Some(VerifierOverride::Enabled(false)));
        assert_eq!(
            k.drop_proforms,
            Some(ProformSetting::Mode("spatial".into()))
        );
        assert_eq!(k.span_boost, Some(None));
        assert_eq!(k.trim_articles, Some(false));

        let o = NlpCalibrationOverrides {
            verifier: Some(NlpVerifierOverride::patch(
                NlpVerifierPatch::default()
                    .with_threshold(0.5)
                    .with_veto(0.0)
                    .with_speakers(NlpVerifierSpeakers::Verifier)
                    .with_scope(NlpVerifierScope::Conversation),
            )),
            drop_proforms: Some("off".into()),
            span_boost: Some(Some(1.5)),
            ..Default::default()
        };
        let k = overrides(Some(&o), "nlp/v8").unwrap();
        assert_eq!(
            k.verifier,
            Some(VerifierOverride::Set(VerifierPatch {
                threshold: Some(0.5),
                veto: Some(0.0),
                speakers: Some(SpeakerMode::Verifier),
                scope: Some(VerifierScope::Conversation),
                ..Default::default()
            }))
        );
        assert_eq!(k.drop_proforms, Some(ProformSetting::Flag(false)));
        assert_eq!(k.span_boost, Some(Some(1.5)));
    }

    #[test]
    fn overrides_v8_cannot_apply_are_refused() {
        let o = NlpCalibrationOverrides {
            rel_offsets: [("employer".to_string(), 1.0)].into(),
            ..Default::default()
        };
        let err = overrides(Some(&o), "nlp/v8").unwrap_err();
        assert!(matches!(err, RuntimeError::Config(ref m) if m.contains("rel_offsets")));
        let o = NlpCalibrationOverrides {
            ent_o_bias: Some(0.1),
            ..Default::default()
        };
        let err = overrides(Some(&o), "nlp/v8").unwrap_err();
        assert!(matches!(err, RuntimeError::Config(ref m) if m.contains("ent_o_bias")));
        for (field, value) in [("entity_coref", "most"), ("drop_proforms", "some")] {
            let mut o = NlpCalibrationOverrides::default();
            match field {
                "entity_coref" => o.entity_coref = Some(value.into()),
                _ => o.drop_proforms = Some(value.into()),
            }
            let err = overrides(Some(&o), "nlp/v8").unwrap_err();
            assert!(
                matches!(err, RuntimeError::Config(ref m) if m.contains(field)),
                "{err}"
            );
        }
    }
}
