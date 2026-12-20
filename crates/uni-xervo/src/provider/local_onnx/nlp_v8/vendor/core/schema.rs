// SPDX-License-Identifier: Apache-2.0
//! Relation and entity-type schemas and their label embeddings.
//!
//! Port of `label_text`, `type_text`, `label_emb` (the per-model label
//! cache) and the input side of `_relation_matrix`.

use std::collections::BTreeMap;

use crate::provider::local_onnx::nlp_v8::vendor::core::error::Result;
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{NamedTensors, Tensor};
use crate::provider::local_onnx::nlp_v8::vendor::core::tok::Tok;

/// Label texts per label-graph call when a whole bank is embedded.
pub const LABEL_CHUNK: usize = 64;

/// Entries the label cache holds before it is cleared.
pub const LABEL_CACHE_CAPACITY: usize = 256;

/// A relation or entity type of a schema.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct Label {
    /// Name.
    pub name: String,
    /// What it means (empty or absent: the name alone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// One label item in any of the A7.1 forms, as a `{name, description?, …}`
/// object: a name; an object with `name`; or a one-key object
/// `{name: description}`.
pub fn label_item(v: serde_json::Value) -> std::result::Result<serde_json::Value, String> {
    use serde_json::{Map, Value};
    match v {
        Value::String(s) => {
            let mut m = Map::new();
            m.insert("name".into(), Value::String(s));
            Ok(Value::Object(m))
        }
        Value::Object(o) if o.contains_key("name") => Ok(Value::Object(o)),
        Value::Object(o) if o.len() == 1 => {
            let Some((k, d)) = o.into_iter().next() else {
                return Err("label: empty object".into());
            };
            pair_item(k, d)
        }
        Value::Object(_) => Err("label: an object needs `name` or exactly one key".into()),
        other => Err(format!("label: expected a name or an object, got {other}")),
    }
}

fn pair_item(
    name: String,
    description: serde_json::Value,
) -> std::result::Result<serde_json::Value, String> {
    use serde_json::{Map, Value};
    let mut m = Map::new();
    m.insert("name".into(), Value::String(name));
    match description {
        Value::Null => {}
        Value::String(d) => {
            m.insert("description".into(), Value::String(d));
        }
        other => return Err(format!("label description: expected a string, got {other}")),
    }
    Ok(Value::Object(m))
}

/// A list of labels in any of the A7.1 forms, as `{name, …}` objects in
/// the order written: a list of items ([`label_item`]), or one object
/// mapping names to descriptions (its keys in document order when read
/// from text). `null` is an empty list.
pub fn deserialize_label_items<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<serde_json::Value>, D::Error> {
    struct V;
    impl<'de> serde::de::Visitor<'de> for V {
        type Value = Vec<serde_json::Value>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a list of labels or an object of name: description")
        }
        fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
            Ok(Vec::new())
        }
        fn visit_none<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
            Ok(Vec::new())
        }
        fn visit_some<D: serde::Deserializer<'de>>(
            self,
            d: D,
        ) -> std::result::Result<Self::Value, D::Error> {
            d.deserialize_any(self)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut a: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(v) = a.next_element::<serde_json::Value>()? {
                out.push(label_item(v).map_err(serde::de::Error::custom)?);
            }
            Ok(out)
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut a: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some((k, v)) = a.next_entry::<String, serde_json::Value>()? {
                out.push(pair_item(k, v).map_err(serde::de::Error::custom)?);
            }
            Ok(out)
        }
    }
    d.deserialize_any(V)
}

/// [`deserialize_label_items`] into labels (`#[serde(deserialize_with)]`).
pub fn deserialize_labels<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<Label>, D::Error> {
    deserialize_label_items(d)?
        .into_iter()
        .map(|v| serde_json::from_value(v).map_err(serde::de::Error::custom))
        .collect()
}

/// Two labels with one name and different descriptions are an error
/// (`duplicate label "revenue"`).
pub fn check_labels(labels: &[Label]) -> Result<()> {
    let mut seen: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for l in labels {
        let d = l.description.as_deref().filter(|d| !d.is_empty());
        if let Some(prev) = seen.insert(&l.name, d)
            && prev != d
        {
            return Err(crate::provider::local_onnx::nlp_v8::vendor::core::error::Error::Input(format!(
                "duplicate label \"{}\"",
                l.name
            )));
        }
    }
    Ok(())
}

fn with_description(prefix: &str, l: &Label) -> String {
    match l.description.as_deref().filter(|d| !d.is_empty()) {
        Some(d) => format!("{prefix}: {}. {d}", l.name),
        None => format!("{prefix}: {}", l.name),
    }
}

/// `label_text`: what the label graph reads for a relation.
pub fn label_text(rel: &Label) -> String {
    with_description("relation", rel)
}

/// `type_text`: what the label graph reads for an entity type.
pub fn type_text(t: &Label) -> String {
    with_description("entity type", t)
}

/// Inputs of a label graph (`label`, `type_label`, `route_label`,
/// `type_relabel`) for `texts`.
pub fn label_inputs<S: AsRef<str>>(tok: &Tok, texts: &[S]) -> Result<NamedTensors> {
    let (ids, mask, width) = tok.labels(texts)?;
    let n = texts.len();
    Ok(vec![
        ("label_ids".into(), Tensor::i64(vec![n, width], ids)?),
        ("label_mask".into(), Tensor::i64(vec![n, width], mask)?),
    ])
}

/// `Kniv._label_cache`: label embeddings by graph and ordered texts, cleared
/// whole when it reaches its capacity ([`LABEL_CACHE_CAPACITY`] entries by
/// default). The capacity changes which calls are made, never the output.
#[derive(Debug, Clone)]
pub struct LabelCache {
    map: BTreeMap<(String, Vec<String>), std::sync::Arc<Tensor>>,
    capacity: usize,
}

impl Default for LabelCache {
    fn default() -> Self {
        Self::with_capacity(LABEL_CACHE_CAPACITY)
    }
}

impl LabelCache {
    /// An empty cache holding at most `capacity` entries (at least 1).
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            map: BTreeMap::new(),
            capacity: capacity.max(1),
        }
    }

    /// The cached embeddings of `texts` through `graph`.
    pub fn get(&self, graph: &str, texts: &[String]) -> Option<&Tensor> {
        self.map
            .get(&(graph.to_string(), texts.to_vec()))
            .map(|t| &**t)
    }

    /// Stores embeddings, clearing the cache first when it is full.
    pub fn put(&mut self, graph: &str, texts: &[String], emb: Tensor) {
        if self.map.len() >= self.capacity {
            self.map.clear();
        }
        self.map.insert(
            (graph.to_string(), texts.to_vec()),
            std::sync::Arc::new(emb),
        );
    }

    /// Adds the entries of `other` this cache lacks (shared, not copied),
    /// clearing first when full as [`LabelCache::put`] does.
    pub fn absorb(&mut self, other: &LabelCache) {
        for (k, v) in &other.map {
            if !self.map.contains_key(k) {
                if self.map.len() >= self.capacity {
                    self.map.clear();
                }
                self.map.insert(k.clone(), v.clone());
            }
        }
    }

    /// Entries held.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts() {
        let l = |n: &str, d: Option<&str>| Label {
            name: n.into(),
            description: d.map(str::to_string),
        };
        assert_eq!(label_text(&l("employer", None)), "relation: employer");
        assert_eq!(label_text(&l("employer", Some(""))), "relation: employer");
        assert_eq!(
            type_text(&l("person", Some("a human"))),
            "entity type: person. a human"
        );
    }
}

#[cfg(test)]
mod label_form_tests {
    use super::*;
    use crate::provider::local_onnx::nlp_v8::vendor::core::model::{labels_from_json, labels_from_str};

    fn l(n: &str, d: Option<&str>) -> Label {
        Label {
            name: n.into(),
            description: d.map(String::from),
        }
    }

    #[test]
    fn forms_parse_to_the_same_labels() {
        let want = vec![
            l("employer", None),
            l("revenue", Some("money a company takes in")),
            l("net income", Some("profit after costs and taxes")),
        ];
        let list = r#"["employer",
            {"name": "revenue", "description": "money a company takes in"},
            {"net income": "profit after costs and taxes"}]"#;
        assert_eq!(labels_from_str(list).unwrap(), want);
        let map = r#"{"employer": null, "revenue": "money a company takes in",
            "net income": "profit after costs and taxes"}"#;
        // a map keeps its key order from text
        assert_eq!(labels_from_str(map).unwrap(), want);
        let v: serde_json::Value = serde_json::from_str(list).unwrap();
        assert_eq!(labels_from_json(&v).unwrap(), want);
    }

    #[test]
    fn duplicates_with_other_descriptions_are_refused() {
        let e = labels_from_str(r#"[{"revenue": "a"}, {"revenue": "b"}]"#).unwrap_err();
        assert_eq!(e.to_string(), "invalid input: duplicate label \"revenue\"");
        assert!(labels_from_str(r#"["revenue", "revenue"]"#).is_ok());
        assert!(labels_from_str(r#"[{"a": 1}]"#).is_err());
        assert!(labels_from_str(r#"[{"a": "x", "b": "y"}]"#).is_err());
    }
}
