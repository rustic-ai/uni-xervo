// SPDX-License-Identifier: Apache-2.0
//! The settings one request runs with: the manifest's calibration and
//! components resolved the way `Kniv.__init__` resolves `calibration.json`,
//! with the request's calibration overrides applied on top (the reference
//! recorder's `apply_overrides`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::{
    DropProforms, EntityCoref, Manifest, RouteComponent, SpeakerMode, VerifierScope,
};

/// The verifier's decision settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifierSettings {
    /// Keep a fact at P >= threshold.
    pub threshold: f64,
    /// Candidates with a margin below `-floor` are not verified.
    pub floor: f64,
    /// Veto Re-DocRED relations in prose below this P (0: off).
    pub veto: f64,
    /// Keep open facts at P >= this.
    pub open_threshold: f64,
    /// Candidates with a speaker argument.
    pub speakers: SpeakerMode,
    /// Which relations it decides.
    pub scope: VerifierScope,
}

/// Resolved settings (`Kniv`'s attributes after `__init__` and overrides).
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Per-relation offsets: `rel_offset` for each calibrated label-bank
    /// relation, then `rel_offsets` over it.
    pub rel_offsets: BTreeMap<String, f64>,
    /// Label-bank relations flagged `calibrated` (`_rd`).
    pub calibrated: BTreeSet<String>,
    /// Relations the verifier never decides (a domain pack's).
    pub unverified: BTreeSet<String>,
    /// Offset of relations without their own (after overrides).
    pub unseen_offset: f64,
    /// `unseen_offset` before overrides (`_unseen0`): the route's bar moves
    /// by the difference.
    pub unseen0: f64,
    /// Zero-shot offset.
    pub zs_offset: f64,
    /// Relations kept per pair.
    pub top: u32,
    /// Bias on the NER `O` class.
    pub ent_o_bias: f64,
    /// Bias on the coreference "no link" column.
    pub coref_bias: f64,
    /// How coreference groups entity mentions.
    pub entity_coref: EntityCoref,
    /// Entity span threshold offset.
    pub span_offset: f64,
    /// Margin boost for proposed spans (absent: the span head alone).
    pub span_boost: Option<f64>,
    /// Graph naming entity types: `type_label` where the release has it.
    pub type_graph: String,
    /// Second type path, where the release has one.
    pub relabel_graph: Option<String>,
    /// The verifier runs: the release has one and the request did not turn
    /// it off.
    pub verifier_on: bool,
    /// The verifier's settings (`ver_*` in the reference: they stay set,
    /// and `speakers` still applies, when the verifier is off).
    pub ver: VerifierSettings,
    /// The route for never-trained relations, where the release has one.
    pub route: Option<RouteComponent>,
    /// Drop a leading article from reported mentions.
    pub trim_articles: bool,
    /// Which pro-form entities are dropped.
    pub drop_proforms: DropProforms,
    /// How the reference spells the mode in its `drop_proforms.<mode>`
    /// counter (Python's `str()` of the setting: `True`, `all`, `spatial`).
    pub drop_proforms_name: String,
}

/// `drop_proforms` as calibration and overrides write it: a flag or a mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProformSetting {
    /// `true` (every pro-form) or `false` (off).
    Flag(bool),
    /// `"all"` or `"spatial"`; any other non-empty string acts as `"all"`,
    /// an empty one as off.
    Mode(String),
}

impl ProformSetting {
    fn resolve(&self) -> (DropProforms, String) {
        match self {
            Self::Flag(false) => (DropProforms::Off, "False".into()),
            Self::Flag(true) => (DropProforms::All, "True".into()),
            Self::Mode(s) if s.is_empty() => (DropProforms::Off, String::new()),
            Self::Mode(s) if s == "spatial" => (DropProforms::Spatial, s.clone()),
            Self::Mode(s) => (DropProforms::All, s.clone()),
        }
    }
}

/// Verifier overrides: `false` turns it off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VerifierOverride {
    /// `false`: no verifier for this request (`true` changes nothing).
    Enabled(bool),
    /// Settings replaced one by one.
    Set(VerifierPatch),
}

/// Verifier settings a request may replace.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierPatch {
    /// See [`VerifierSettings::threshold`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// See [`VerifierSettings::floor`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor: Option<f64>,
    /// See [`VerifierSettings::veto`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub veto: Option<f64>,
    /// See [`VerifierSettings::open_threshold`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_threshold: Option<f64>,
    /// See [`VerifierSettings::speakers`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speakers: Option<SpeakerMode>,
    /// See [`VerifierSettings::scope`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<VerifierScope>,
}

/// Calibration overrides of one request.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overrides {
    /// Verifier settings, or `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<VerifierOverride>,
    /// Pro-form dropping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_proforms: Option<ProformSetting>,
    /// Coreference grouping of entity mentions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_coref: Option<EntityCoref>,
    /// Span boost; `null` turns it off.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_with_null"
    )]
    pub span_boost: Option<Option<f64>>,
    /// Leading-article trimming.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim_articles: Option<bool>,
    /// Unseen-relation offset (the route's bar moves with it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_offset: Option<f64>,
    /// Entity span threshold offset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_offset: Option<f64>,
    /// Coreference "no link" bias.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coref_link_bias: Option<f64>,
}

/// `Option<Option<T>>` with an explicit `null` kept apart from absence.
mod serde_with_null {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer, T: Serialize>(
        v: &Option<Option<T>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match v {
            Some(x) => x.serialize(s),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        d: D,
    ) -> Result<Option<Option<T>>, D::Error> {
        Option::<T>::deserialize(d).map(Some)
    }
}

impl Settings {
    /// The settings `Kniv.__init__` resolves, given the label bank's
    /// `calibrated` relation names.
    pub fn new<S: AsRef<str>>(m: &Manifest, calibrated: &[S]) -> Self {
        let cal = &m.calibration;
        let calibrated: BTreeSet<String> =
            calibrated.iter().map(|s| s.as_ref().to_string()).collect();
        let mut rel_offsets: BTreeMap<String, f64> = match cal.rel_offset {
            Some(o) => calibrated.iter().map(|n| (n.clone(), o)).collect(),
            None => BTreeMap::new(),
        };
        rel_offsets.extend(cal.rel_offsets.iter().map(|(k, v)| (k.clone(), *v)));
        let c = &m.components;
        let has = |g: &str| m.graphs.contains_key(g);
        Self {
            rel_offsets,
            unverified: cal.unverified.clone(),
            calibrated,
            unseen_offset: cal.unseen_offset,
            unseen0: cal.unseen_offset,
            zs_offset: cal.offset,
            top: cal.rel_top,
            ent_o_bias: cal.ent_o_bias,
            coref_bias: cal.coref_link_bias,
            entity_coref: cal.entity_coref,
            span_offset: cal.span_offset,
            span_boost: cal.span_boost,
            type_graph: if has("type_label") {
                "type_label"
            } else {
                "label"
            }
            .into(),
            relabel_graph: c.type_relabel.as_ref().map(|r| r.graph.clone()),
            verifier_on: c.verifier.is_some(),
            ver: c.verifier.as_ref().map_or(
                VerifierSettings {
                    threshold: 0.6,
                    floor: 3.0,
                    veto: 0.05,
                    open_threshold: 0.2,
                    speakers: SpeakerMode::Verifier,
                    scope: VerifierScope::Trained,
                },
                |v| VerifierSettings {
                    threshold: v.threshold,
                    floor: v.floor,
                    veto: v.veto,
                    open_threshold: v.open_threshold,
                    speakers: v.speakers,
                    scope: v.scope,
                },
            ),
            route: c.route.clone(),
            trim_articles: c.trim_articles,
            drop_proforms: c.drop_proforms,
            // v8 calibration files write `true`; the manifest keeps the mode only
            drop_proforms_name: match c.drop_proforms {
                DropProforms::Off => "False",
                DropProforms::All => "True",
                DropProforms::Spatial => "spatial",
            }
            .into(),
        }
    }

    /// These settings with a request's overrides applied.
    pub fn with(&self, o: &Overrides) -> Self {
        let mut s = self.clone();
        match &o.verifier {
            Some(VerifierOverride::Enabled(false)) => s.verifier_on = false,
            Some(VerifierOverride::Set(p)) => {
                let v = &mut s.ver;
                v.threshold = p.threshold.unwrap_or(v.threshold);
                v.floor = p.floor.unwrap_or(v.floor);
                v.veto = p.veto.unwrap_or(v.veto);
                v.open_threshold = p.open_threshold.unwrap_or(v.open_threshold);
                v.speakers = p.speakers.unwrap_or(v.speakers);
                v.scope = p.scope.unwrap_or(v.scope);
            }
            _ => {}
        }
        if let Some(d) = &o.drop_proforms {
            (s.drop_proforms, s.drop_proforms_name) = d.resolve();
        }
        s.entity_coref = o.entity_coref.unwrap_or(s.entity_coref);
        if let Some(b) = o.span_boost {
            s.span_boost = b;
        }
        s.trim_articles = o.trim_articles.unwrap_or(s.trim_articles);
        s.unseen_offset = o.unseen_offset.unwrap_or(s.unseen_offset);
        s.span_offset = o.span_offset.unwrap_or(s.span_offset);
        s.coref_bias = o.coref_link_bias.unwrap_or(s.coref_bias);
        s
    }

    /// The verifier's settings when it runs.
    pub fn verifier(&self) -> Option<&VerifierSettings> {
        self.verifier_on.then_some(&self.ver)
    }

    /// The route's bar: its own unseen offset, moved as far as this
    /// request moved `unseen_offset`.
    pub fn route_bar(&self) -> Option<f64> {
        self.route
            .as_ref()
            .map(|r| r.unseen_offset - (self.unseen0 - self.unseen_offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrides_parse_like_the_corpus_writes_them() {
        let o: Overrides = serde_json::from_str(
            r#"{"verifier": {"scope": "trained"}, "drop_proforms": "spatial", "span_boost": null}"#,
        )
        .unwrap();
        assert_eq!(
            o.verifier,
            Some(VerifierOverride::Set(VerifierPatch {
                scope: Some(VerifierScope::Trained),
                ..Default::default()
            }))
        );
        assert_eq!(o.span_boost, Some(None));
        let o: Overrides = serde_json::from_str(r#"{"verifier": false}"#).unwrap();
        assert_eq!(o.verifier, Some(VerifierOverride::Enabled(false)));
        assert!(serde_json::from_str::<Overrides>(r#"{"rel_top": 3}"#).is_err());
    }

    #[test]
    fn proform_names_follow_python_str() {
        for (v, mode, name) in [
            (ProformSetting::Flag(true), DropProforms::All, "True"),
            (ProformSetting::Flag(false), DropProforms::Off, "False"),
            (ProformSetting::Mode("all".into()), DropProforms::All, "all"),
            (
                ProformSetting::Mode("spatial".into()),
                DropProforms::Spatial,
                "spatial",
            ),
        ] {
            assert_eq!(v.resolve(), (mode, name.to_string()));
        }
    }
}
