// SPDX-License-Identifier: Apache-2.0
//! Document-level entities and facts, merged across windows.
//!
//! Implements `docs/merge.md`: window entities link by speaker name, by
//! normalised name and type, or as an acronym of a same-typed name; window
//! facts merge when their document head, relation, tail, polarity, modality
//! and holder are equal. The merged view is a second view over an output;
//! it is opt-in and does not change the per-window output.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::provider::local_onnx::nlp_v8::vendor::core::output::{
    Entity, Evidence, Fact, FactSource, Mention, Modality, Output, Polarity, Verification,
};
use crate::provider::local_onnx::nlp_v8::vendor::core::pystr;

/// An entity linked across windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocEntity {
    /// Id (`d0`, ...).
    pub id: String,
    /// Type.
    #[serde(rename = "type")]
    pub kind: String,
    /// The text of its earliest mention (a speaker: its name).
    pub text: String,
    /// A conversation participant.
    pub speaker: bool,
    /// Every member's mentions, each once, in input order.
    pub mentions: Vec<Mention>,
    /// Ids of the window entities it merges.
    pub members: Vec<String>,
}

/// A fact merged across windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocFact {
    /// Id (`df0`, ...).
    pub id: String,
    /// Head document entity.
    pub head: String,
    /// Relation name.
    pub relation: String,
    /// Tail document entity.
    pub tail: String,
    /// Polarity.
    pub polarity: Polarity,
    /// Modality.
    pub modality: Modality,
    /// Holder document entity.
    pub holder: Option<String>,
    /// The largest member margin.
    pub margin: f64,
    /// The member verification with the largest probability.
    pub verifier: Option<Verification>,
    /// Every member's evidence, in input order.
    pub evidence: Vec<Evidence>,
    /// Schema, or route when every member came from the route.
    pub source: FactSource,
    /// Ids of the window facts it merges.
    pub members: Vec<String>,
}

/// The merged view of one output.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Merged {
    /// Document entities.
    pub entities: Vec<DocEntity>,
    /// Document facts.
    pub facts: Vec<DocFact>,
}

/// Input position of a mention: turn, start, end, window, words.
type Pos = (u32, u64, u64, u32, [u32; 2]);

fn pos(m: &Mention) -> Pos {
    (
        m.span.turn.unwrap_or(0),
        m.span.start,
        m.span.end,
        m.window,
        m.words,
    )
}

fn ev_pos(e: &Evidence) -> (u32, u64, u64, u32, Vec<u32>) {
    (
        e.span.turn.unwrap_or(0),
        e.span.start,
        e.span.end,
        e.window,
        e.sentences.clone(),
    )
}

/// Input order of mentions, the text breaking ties.
fn by_pos(a: &Mention, b: &Mention) -> std::cmp::Ordering {
    pos(a).cmp(&pos(b)).then_with(|| a.text.cmp(&b.text))
}

const ARTICLES: [&str; 3] = ["the", "a", "an"];
const POSSESSIVES: [&str; 2] = ["'s", "'"];

/// The normalised name: lowered, leading article and trailing possessive
/// removed, whitespace collapsed.
pub fn normalise(name: &str) -> String {
    let low = pystr::lower(name);
    let mut w: Vec<&str> = pystr::split_ws(&low).into_iter().map(|x| x.1).collect();
    if w.len() > 1 && ARTICLES.contains(&w[0]) {
        w.remove(0);
    }
    if w.len() > 1 && w.last().is_some_and(|x| POSSESSIVES.contains(x)) {
        w.pop();
    }
    let mut s = w.join(" ");
    for p in POSSESSIVES {
        if s.len() > p.len() && s.ends_with(p) {
            s.truncate(s.len() - p.len());
            break;
        }
    }
    s
}

/// `a` is an acronym of `b`: one all-caps word of two or more letters equal
/// to the initials of `b`'s capitalised words (at least two).
pub fn acronym_of(a: &str, b: &str) -> bool {
    let a = a.trim();
    let n = a.chars().count();
    if n < 2
        || a.contains(char::is_whitespace)
        || !a.chars().all(|c| c.is_alphabetic() && c.is_uppercase())
    {
        return false;
    }
    let initials: String = pystr::split_ws(b)
        .into_iter()
        .filter_map(|(_, w)| w.chars().next())
        .filter(|c| c.is_uppercase())
        .collect();
    initials.chars().count() >= 2 && initials == a
}

fn links(a: &Entity, b: &Entity) -> bool {
    if a.speaker || b.speaker {
        return a.speaker && b.speaker && a.text == b.text;
    }
    a.kind == b.kind
        && (normalise(&a.text) == normalise(&b.text)
            || acronym_of(&a.text, &b.text)
            || acronym_of(&b.text, &a.text))
}

fn find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// Merges the per-window entities and facts of `out`.
pub fn merge(out: &Output) -> Merged {
    merge_parts(&out.speakers, &out.entities, &out.facts)
}

/// [`merge`] over an output's speakers (in order of first turn), entities
/// and facts.
pub fn merge_parts(speakers: &[String], entities_in: &[Entity], facts_in: &[Fact]) -> Merged {
    merge_linked(speakers, entities_in, facts_in, &[])
}

/// [`merge_parts`], with extra links between window entities (by id) on
/// top of the merge rules: the library's coreference and partial-name
/// links (kniv-tasks `read`). Order and ids follow the same rules.
pub fn merge_linked(
    speakers: &[String],
    entities_in: &[Entity],
    facts_in: &[Fact],
    extra: &[(String, String)],
) -> Merged {
    let extra: std::collections::BTreeSet<(&str, &str)> = extra
        .iter()
        .flat_map(|(a, b)| [(a.as_str(), b.as_str()), (b.as_str(), a.as_str())])
        .collect();
    // window entities in a canonical order: speakers by first turn, then by
    // earliest mention, then id
    let spk_rank = |e: &Entity| {
        if e.speaker {
            speakers
                .iter()
                .position(|s| s == &e.text)
                .unwrap_or(usize::MAX)
        } else {
            usize::MAX
        }
    };
    let key = |e: &Entity| {
        (
            !e.speaker,
            spk_rank(e),
            e.mentions.iter().map(pos).min(),
            e.id.clone(),
        )
    };
    let mut ents: Vec<&Entity> = entities_in.iter().collect();
    ents.sort_by_key(|e| key(e));
    let n = ents.len();
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in i + 1..n {
            if links(ents[i], ents[j])
                || extra.contains(&(ents[i].id.as_str(), ents[j].id.as_str()))
            {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                if a != b {
                    // the earlier member is the root
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    // groups by their root, the root being the earliest member: canonical order
    let mut doc_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut entities = Vec::with_capacity(groups.len());
    for (d, members) in groups.values().enumerate() {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for &i in members {
            *counts.entry(ents[i].kind.as_str()).or_default() += 1;
        }
        let best = counts.values().copied().max().unwrap_or(0);
        let kind = counts
            .iter()
            .find(|&(_, &c)| c == best)
            .map_or(String::new(), |(k, _)| (*k).to_string());
        let mut mentions: Vec<Mention> = members
            .iter()
            .flat_map(|&i| ents[i].mentions.iter().cloned())
            .collect();
        mentions.sort_by(by_pos);
        mentions.dedup();
        let first = &ents[members[0]];
        let text = mentions
            .first()
            .map_or_else(|| first.text.clone(), |m| m.text.clone());
        for &i in members {
            doc_of.insert(ents[i].id.clone(), d);
        }
        entities.push(DocEntity {
            id: format!("d{d}"),
            kind,
            text,
            speaker: first.speaker,
            mentions,
            members: members.iter().map(|&i| ents[i].id.clone()).collect(),
        });
    }

    // facts
    type FKey = (usize, String, usize, String, String, Option<usize>);
    let doc = |id: &str| doc_of.get(id).copied().unwrap_or(usize::MAX);
    let fkey = |f: &Fact| -> FKey {
        (
            doc(&f.head),
            f.relation.clone(),
            doc(&f.tail),
            format!("{:?}", f.polarity),
            format!("{:?}", f.modality),
            f.holder.as_deref().map(doc),
        )
    };
    let mut by: BTreeMap<FKey, Vec<&Fact>> = BTreeMap::new();
    for f in facts_in {
        by.entry(fkey(f)).or_default().push(f);
    }
    let did = |d: usize| format!("d{d}");
    let mut facts = Vec::with_capacity(by.len());
    for (k, mut fs) in by {
        fs.sort_by(|a, b| {
            ev_pos(&a.evidence)
                .cmp(&ev_pos(&b.evidence))
                .then_with(|| a.id.cmp(&b.id))
        });
        let margin = fs
            .iter()
            .map(|f| f.margin)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut verifier: Option<Verification> = None;
        for f in &fs {
            if let Some(v) = &f.verifier
                && verifier.as_ref().is_none_or(|b| v.p > b.p)
            {
                verifier = Some(v.clone());
            }
        }
        let source = if fs.iter().all(|f| f.source == FactSource::Route) {
            FactSource::Route
        } else {
            FactSource::Schema
        };
        let f0 = fs[0];
        facts.push(DocFact {
            id: format!("df{}", facts.len()),
            head: did(k.0),
            relation: k.1.clone(),
            tail: did(k.2),
            polarity: f0.polarity,
            modality: f0.modality,
            holder: k.5.map(did),
            margin,
            verifier,
            evidence: fs.iter().map(|f| f.evidence.clone()).collect(),
            source,
            members: fs.iter().map(|f| f.id.clone()).collect(),
        });
    }
    Merged { entities, facts }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::local_onnx::nlp_v8::vendor::core::output::Span;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % (n as u64)).unwrap_or(0)
        }
    }

    const NAMES: [(&str, &str); 8] = [
        ("Acme Corp", "ORG"),
        ("the Acme Corp", "ORG"),
        ("AC", "ORG"),
        ("Paris", "LOC"),
        ("Paris", "PER"),
        ("John Smith", "PER"),
        ("john smith 's", "PER"),
        ("Bob", "PER"),
    ];

    fn mention(window: u32, at: u64, text: &str) -> Mention {
        Mention {
            window,
            words: [
                u32::try_from(at % 50).unwrap_or(0),
                u32::try_from(at % 50).unwrap_or(0) + 1,
            ],
            span: Span {
                turn: None,
                start: u64::from(window) * 1000 + at,
                end: u64::from(window) * 1000 + at + 3,
                end_turn: None,
            },
            text: text.to_string(),
        }
    }

    /// A random document: windows of entities (some speakers) and facts.
    fn doc(rng: &mut Rng) -> (Vec<String>, Vec<Entity>, Vec<Fact>) {
        let speakers = vec!["Ann".to_string(), "Bob".to_string()];
        let mut ents = Vec::new();
        let mut facts = Vec::new();
        let windows = 1 + rng.below(4);
        for w in 0..windows {
            let w32 = u32::try_from(w).unwrap_or(0);
            let first = ents.len();
            for _ in 0..1 + rng.below(5) {
                let id = format!("e{}", ents.len());
                if rng.below(5) == 0 {
                    let who = &speakers[rng.below(2)];
                    ents.push(Entity {
                        id,
                        kind: "speaker".into(),
                        text: who.clone(),
                        speaker: true,
                        mentions: Vec::new(),
                        value: None,
                    });
                } else {
                    let (name, kind) = NAMES[rng.below(NAMES.len())];
                    let ms = (0..1 + rng.below(3))
                        .map(|_| mention(w32, u64::try_from(rng.below(900)).unwrap_or(0), name))
                        .collect();
                    ents.push(Entity {
                        id,
                        kind: kind.into(),
                        text: name.into(),
                        speaker: false,
                        mentions: ms,
                        value: None,
                    });
                }
            }
            let n = ents.len() - first;
            for _ in 0..rng.below(6) {
                let h = first + rng.below(n);
                let t = first + rng.below(n);
                let holder = (rng.below(3) == 0).then(|| ents[first + rng.below(n)].id.clone());
                let at = u64::try_from(rng.below(900)).unwrap_or(0);
                facts.push(Fact {
                    id: format!("f{}", facts.len()),
                    head: ents[h].id.clone(),
                    relation: ["employer", "residence"][rng.below(2)].into(),
                    tail: ents[t].id.clone(),
                    margin: f64::from(u32::try_from(rng.below(1000)).unwrap_or(0)) / 100.0,
                    polarity: if rng.below(4) == 0 {
                        Polarity::Negative
                    } else {
                        Polarity::Positive
                    },
                    modality: Modality::Asserted,
                    holder,
                    time: None,
                    evidence: Evidence {
                        window: w32,
                        sentences: vec![u32::try_from(rng.below(5)).unwrap_or(0)],
                        span: Span {
                            turn: None,
                            start: u64::from(w32) * 1000 + at,
                            end: u64::from(w32) * 1000 + at + 9,
                            end_turn: None,
                        },
                    },
                    verifier: (rng.below(2) == 0).then(|| Verification {
                        p: f64::from(u32::try_from(rng.below(100)).unwrap_or(0)) / 100.0,
                        verdict: Some("supported".into()),
                    }),
                    source: if rng.below(3) == 0 {
                        FactSource::Route
                    } else {
                        FactSource::Schema
                    },
                });
            }
        }
        (speakers, ents, facts)
    }

    #[test]
    fn properties_hold_on_random_documents() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for _ in 0..2000 {
            let (spk, ents, facts) = doc(&mut rng);
            let m = merge_parts(&spk, &ents, &facts);
            // 1 and 2: every window entity / fact in exactly one, none empty
            let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
            for d in &m.entities {
                assert!(!d.members.is_empty());
                for id in &d.members {
                    *seen.entry(id).or_default() += 1;
                }
                // 3: mentions are the union of the members'
                let mut want: Vec<Mention> = ents
                    .iter()
                    .filter(|e| d.members.contains(&e.id))
                    .flat_map(|e| e.mentions.iter().cloned())
                    .collect();
                want.sort_by(by_pos);
                want.dedup();
                assert_eq!(d.mentions, want);
            }
            assert_eq!(seen.len(), ents.len());
            assert!(seen.values().all(|&c| c == 1));
            let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
            for d in &m.facts {
                assert!(!d.members.is_empty());
                for id in &d.members {
                    *seen.entry(id).or_default() += 1;
                }
                // 4: evidence is the members'
                let mut want: Vec<(u32, u64, u64, u32, Vec<u32>)> = facts
                    .iter()
                    .filter(|f| d.members.contains(&f.id))
                    .map(|f| ev_pos(&f.evidence))
                    .collect();
                want.sort();
                let got: Vec<_> = d.evidence.iter().map(ev_pos).collect();
                let mut sorted = got.clone();
                sorted.sort();
                assert_eq!(sorted, want);
                assert_eq!(got, sorted, "evidence in input order");
            }
            assert_eq!(seen.len(), facts.len());
            assert!(seen.values().all(|&c| c == 1));
            // 5: independent of the order of the input
            let (mut e2, mut f2) = (ents.clone(), facts.clone());
            for i in (1..e2.len()).rev() {
                e2.swap(i, rng.below(i + 1));
            }
            for i in (1..f2.len()).rev() {
                f2.swap(i, rng.below(i + 1));
            }
            assert_eq!(merge_parts(&spk, &e2, &f2), m);
        }
    }

    fn ent(id: &str, kind: &str, text: &str, window: u32, speaker: bool) -> Entity {
        Entity {
            id: id.into(),
            kind: kind.into(),
            text: text.into(),
            speaker,
            mentions: if speaker {
                Vec::new()
            } else {
                vec![mention(window, 5, text)]
            },
            value: None,
        }
    }

    #[test]
    fn linking_rules() {
        assert_eq!(normalise("The  Acme Corp 's"), "acme corp");
        assert_eq!(normalise("Acme's"), "acme");
        assert_eq!(normalise("the"), "the");
        assert!(acronym_of("IBM", "International Business Machines"));
        assert!(!acronym_of("IBM", "international business machines"));
        assert!(!acronym_of("I", "Ivan"));
        let ents = vec![
            ent("e0", "ORG", "International Business Machines", 0, false),
            ent("e1", "ORG", "IBM", 1, false),
            ent("e2", "LOC", "IBM", 1, false),
            ent("e3", "speaker", "Ann", 0, true),
            ent("e4", "speaker", "Ann", 2, true),
            ent("e5", "PER", "Ann", 2, false),
        ];
        let m = merge_parts(&["Ann".into()], &ents, &[]);
        let groups: Vec<Vec<&str>> = m
            .entities
            .iter()
            .map(|d| d.members.iter().map(String::as_str).collect())
            .collect();
        assert_eq!(
            groups,
            vec![vec!["e3", "e4"], vec!["e0", "e1"], vec!["e2"], vec!["e5"]]
        );
        assert_eq!(m.entities[1].text, "International Business Machines");
    }

    #[test]
    fn holders_keep_facts_apart() {
        let ents = vec![
            ent("e0", "PER", "Ann Lee", 0, false),
            ent("e1", "ORG", "Acme", 0, false),
            ent("e2", "PER", "Ann Lee", 1, false),
            ent("e3", "ORG", "Acme", 1, false),
            ent("e4", "speaker", "Bob", 0, true),
        ];
        let fact = |id: &str, h: &str, t: &str, w: u32, holder: Option<&str>, margin: f64| Fact {
            id: id.into(),
            head: h.into(),
            relation: "employer".into(),
            tail: t.into(),
            margin,
            polarity: Polarity::Positive,
            modality: Modality::Asserted,
            holder: holder.map(str::to_string),
            time: None,
            evidence: Evidence {
                window: w,
                sentences: vec![w],
                span: Span {
                    turn: None,
                    start: u64::from(w) * 100,
                    end: u64::from(w) * 100 + 5,
                    end_turn: None,
                },
            },
            verifier: None,
            source: FactSource::Schema,
        };
        let facts = vec![
            fact("f0", "e0", "e1", 0, None, 1.5),
            fact("f1", "e2", "e3", 1, None, 2.5),
            fact("f2", "e2", "e3", 1, Some("e4"), 0.5),
        ];
        let m = merge_parts(&["Bob".into()], &ents, &facts);
        assert_eq!(m.facts.len(), 2);
        assert_eq!(m.facts[0].members, vec!["f0", "f1"]);
        assert_eq!(m.facts[0].margin, 2.5);
        assert_eq!(m.facts[0].evidence.len(), 2);
        assert_eq!(m.facts[1].members, vec!["f2"]);
    }
}
