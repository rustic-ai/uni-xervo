#![cfg(any(feature = "provider-onnx", feature = "provider-onnx-dynamic"))]

//! kniv v8 on real releases: loading, the projection, the full output,
//! concurrency and, where fixtures exist, kniv's own decisions.
//!
//! The release is `dragonscale-ai/kniv-v8-tiny-en` at `v8.1.1` (about 30 MB
//! at `q8e`, cached after the first run) unless `KNIV_V8_MODEL` names
//! another repo or a local release directory, and `KNIV_V8_REVISION`
//! another revision.
//!
//! ```text
//! EXPENSIVE_TESTS=1 cargo test --features provider-onnx \
//!   --test local_onnx_nlp_v8_expensive_test
//!
//! # full precision
//! EXPENSIVE_TESTS=1 KNIV_V8_VARIANT=fp32 cargo test --features provider-onnx \
//!   --test local_onnx_nlp_v8_expensive_test
//!
//! # the synthesised-manifest path
//! EXPENSIVE_TESTS=1 KNIV_V8_REVISION=v8.0 cargo test --features provider-onnx \
//!   --test local_onnx_nlp_v8_expensive_test
//! ```
//!
//! # Goldens
//!
//! `tests/fixtures/kniv-v8/<release>/<variant>/` holds documents from kniv's
//! conformance corpus and the `Output` the upstream `kniv` CLI produced for
//! each at the vendored commit (see that directory's README). The golden
//! test loads the same release through this crate and compares decisions:
//! entities by type and span, facts (as a multiset) by head, relation, tail,
//! polarity and modality. Margins are compared within [`MARGIN_EPS`]. On the
//! platform the goldens were recorded on every decision must match; elsewhere
//! [`mismatch_budget`] allows a decision or so to flip near a threshold,
//! since the CPU's kernels move scores. The default release must have
//! goldens: the test fails without them, and skips only for a release named
//! by `KNIV_V8_MODEL` or `KNIV_V8_REVISION` that has none.
//!
//! # Offline
//!
//! `a_cached_release_loads_offline` loads the release once online (which
//! records it in the cache), then again in a child process with
//! `HF_HUB_OFFLINE=1` and `HF_ENDPOINT` pointing at a closed port.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use uni_xervo::api::{ModelAliasSpec, ModelTask, WarmupPolicy};
use uni_xervo::provider::LocalOnnxProvider;
use uni_xervo::runtime::ModelRuntime;
use uni_xervo::traits::{
    ExtractionSchema, LabelSpec, NlpCalibrationOverrides, NlpModel, NlpRequest, NlpResult,
    NlpTasks, Turn,
};

const DEFAULT_MODEL: &str = "dragonscale-ai/kniv-v8-tiny-en";
const DEFAULT_REVISION: &str = "v8.1.1";
/// Margin difference allowed between this crate and the upstream CLI.
const MARGIN_EPS: f64 = 0.05;

/// Whether this is the platform and runtime the goldens were recorded on:
/// darwin-arm64 (`provenance.json`) with the bundled ONNX Runtime 1.31
/// (`ort` 2.0.0-rc.15). A dynamically loaded runtime may be another version.
const RECORDING_PLATFORM: bool = cfg!(all(
    target_os = "macos",
    target_arch = "aarch64",
    not(feature = "provider-onnx-dynamic")
));

/// Decisions allowed to differ out of `compared`.
///
/// On the recording platform none: both golden sets match exactly there
/// (0 of 249 at `q8e`, 0 of 253 at `fp32`, facts counted as a multiset), and the runtime is kniv's own,
/// so any difference is a bug in this crate's wrapper. Elsewhere, another
/// CPU's kernels can move a score near a threshold and flip one decision,
/// which also moves the facts that depend on it, so allow 0.5% of the
/// decisions, at least one: one decision for these sets. That is still
/// far below what a real defect changes (a wrong window, offset or override
/// moves tens of decisions).
fn mismatch_budget(compared: usize) -> usize {
    if RECORDING_PLATFORM {
        0
    } else {
        (compared / 200).max(1)
    }
}

fn should_run() -> bool {
    env::var("EXPENSIVE_TESTS").is_ok()
}

macro_rules! require_expensive {
    () => {
        if !should_run() {
            eprintln!("Skipping test - set EXPENSIVE_TESTS=1 to run");
            return;
        }
    };
}

fn model_id() -> String {
    env::var("KNIV_V8_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string())
}

fn revision() -> Option<String> {
    if Path::new(&model_id()).is_dir() {
        return None;
    }
    Some(env::var("KNIV_V8_REVISION").unwrap_or_else(|_| DEFAULT_REVISION.to_string()))
}

fn variant() -> String {
    env::var("KNIV_V8_VARIANT").unwrap_or_else(|_| "q8e,int8,fp16".to_string())
}

async fn load(options: Value) -> Arc<dyn NlpModel> {
    try_load(options).await.expect("v8 loads")
}

async fn try_load(options: Value) -> uni_xervo::error::Result<Arc<dyn NlpModel>> {
    let mut opts = serde_json::json!({ "generation": "v8", "variant": variant() });
    if let (Some(o), Value::Object(extra)) = (opts.as_object_mut(), options) {
        o.extend(extra);
    }
    let spec = ModelAliasSpec {
        alias: "nlp/kniv-v8".to_string(),
        task: ModelTask::Nlp,
        provider_id: "local/onnx".to_string(),
        model_id: model_id(),
        revision: revision(),
        warmup: WarmupPolicy::Lazy,
        required: true,
        timeout: None,
        load_timeout: Some(1800),
        retry: None,
        options: opts,
    };
    let runtime = ModelRuntime::builder()
        .register_provider(LocalOnnxProvider::new())
        .catalog(vec![spec])
        .build()
        .await
        .expect("runtime builds");
    runtime.nlp_model("nlp/kniv-v8").await
}

const PROSE: &str = "Marie Curie was born in Warsaw in 1867. She moved to Paris, where she \
                     worked at the University of Paris.\n\nPierre Curie married her in 1895.";

fn schema() -> ExtractionSchema {
    ExtractionSchema {
        relations: vec![
            LabelSpec::described("born in", "the place where the head was born"),
            LabelSpec::described("employer", "the organisation the head works for"),
            LabelSpec::described("spouse", "the person the head is married to"),
        ],
        ..Default::default()
    }
}

fn token_texts(r: &NlpResult) -> Vec<&str> {
    r.tokens.iter().map(|t| t.text.as_str()).collect()
}

#[tokio::test]
async fn prose_projects_onto_every_layer() {
    require_expensive!();
    let model = load(serde_json::json!({})).await;
    assert_eq!(model.active_execution_providers(), ["cpu"]);
    assert_eq!(model.precision().as_deref(), Some(variant().as_str()));
    match revision() {
        Some(_) => {
            let commit = model.revision().expect("a repo's commit");
            assert!(
                commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()),
                "{commit}"
            );
        }
        None => assert_eq!(model.revision(), None, "a local directory"),
    }
    let schema = schema();
    let r = model
        .analyze(vec![
            NlpRequest::new(PROSE, NlpTasks::ALL)
                .with_schema(&schema)
                .with_document(true),
        ])
        .await
        .expect("analyze")
        .remove(0);

    // tokens carry byte offsets into the text
    assert!(token_texts(&r).starts_with(&["Marie", "Curie", "was", "born"]));
    for t in &r.tokens {
        assert_eq!(PROSE.get(t.start..t.end), Some(t.text.as_str()), "{t:?}");
        assert!(t.pos.is_some() && t.dep.is_some(), "{t:?}");
    }
    assert_eq!(r.sentences.len(), 3);
    assert_eq!(r.speech_acts.len(), 3);
    assert!(!r.frames.is_empty(), "SRL frames");
    assert!(
        r.entities.iter().any(|e| e.text == "Warsaw"),
        "{:?}",
        r.entities
    );

    // windows: indices are window-local, facts point into the entity list
    assert!(!r.windows.is_empty());
    for w in &r.windows {
        for f in &w.facts {
            assert!(f.head < w.entities.len() && f.tail < w.entities.len());
        }
    }
    let facts: Vec<String> = r
        .windows
        .iter()
        .flat_map(|w| {
            w.facts.iter().map(|f| {
                format!(
                    "{} {} {}",
                    w.entities[f.head].text, f.relation, w.entities[f.tail].text
                )
            })
        })
        .collect();
    eprintln!("facts: {facts:#?}");

    // the full output agrees with the projection on what both carry
    let doc = r.document.as_ref().expect("document");
    assert_eq!(doc["schema_version"], "1.0", "{doc:#}");
    let doc_facts = doc["facts"].as_array().map_or(0, Vec::len);
    let projected: usize = r.windows.iter().map(|w| w.facts.len()).sum();
    assert!(
        doc_facts <= projected,
        "facts merge across windows: {doc_facts} vs {projected}"
    );
    assert!(doc["model"]["precision"].is_string(), "{doc:#}");
}

#[tokio::test]
async fn a_conversation_keeps_its_speakers() {
    require_expensive!();
    let model = load(serde_json::json!({})).await;
    let turns = vec![
        Turn::new("Ana", "I started at Siemens last week."),
        Turn::new("Ben", "Nice, I still work for Bosch in Stuttgart."),
    ];
    let schema = schema();
    let r = model
        .analyze(vec![
            NlpRequest::from_turns(&turns, NlpTasks::ALL)
                .with_schema(&schema)
                .with_document(true),
        ])
        .await
        .expect("analyze")
        .remove(0);
    let speakers: BTreeSet<&str> = r
        .windows
        .iter()
        .flat_map(|w| w.sentences.iter().filter_map(|s| s.speaker.as_deref()))
        .collect();
    assert_eq!(speakers, BTreeSet::from(["Ana", "Ben"]));
    assert!(
        r.windows
            .iter()
            .flat_map(|w| &w.entities)
            .any(|e| e.speaker && e.text == "Ana")
    );
    for t in &r.tokens {
        assert!(t.end > t.start);
    }
    assert!(r.document.is_some());
}

#[tokio::test]
async fn unrequested_layers_stay_empty_and_document_is_opt_in() {
    require_expensive!();
    let model = load(serde_json::json!({})).await;
    let r = model
        .analyze(vec![NlpRequest::new(PROSE, NlpTasks::NER)])
        .await
        .expect("analyze")
        .remove(0);
    assert!(r.document.is_none());
    assert!(r.tokens.iter().all(|t| t.pos.is_none() && t.dep.is_none()));
    assert!(r.frames.is_empty() && r.speech_acts.is_empty());
    assert!(r.windows.iter().all(|w| w.facts.is_empty()));
}

#[tokio::test]
async fn bad_requests_fail_before_any_work() {
    require_expensive!();
    let model = load(serde_json::json!({})).await;
    let err = model
        .analyze(vec![NlpRequest::new("", NlpTasks::ALL)])
        .await
        .expect_err("empty input");
    assert!(err.to_string().contains("no text"), "{err}");
    // checked even when the document, which reads it, is not asked for
    let err = model
        .analyze(vec![
            NlpRequest::new(PROSE, NlpTasks::ALL).with_reference_date("20 December 2026"),
        ])
        .await
        .expect_err("a bad reference date");
    assert!(err.to_string().contains("reference_date"), "{err}");
}

/// The v7 loader refuses a v8 release rather than load its v7-shaped
/// metadata.
#[tokio::test]
async fn a_v8_release_pinned_to_v7_is_refused() {
    require_expensive!();
    let err = match try_load(serde_json::json!({ "generation": "v7" })).await {
        Ok(_) => panic!("a v8 release loaded as v7"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("kniv v8 release"), "{err}");
}

/// Relations are sent only when facts are read and entity types only when
/// entities are; what a request reads is the same as when both are sent.
#[tokio::test]
async fn skipping_unread_schema_parts_keeps_requested_output() {
    require_expensive!();
    let model = load(serde_json::json!({})).await;
    let mut schema = schema();
    schema.entity_types = Some(vec![
        LabelSpec::described("person", "a human being"),
        LabelSpec::described("city", "a town or city"),
        LabelSpec::described("organisation", "a company, university or other body"),
    ]);
    let run = |tasks: NlpTasks| {
        let model = Arc::clone(&model);
        let schema = schema.clone();
        async move {
            model
                .analyze(vec![NlpRequest::new(PROSE, tasks).with_schema(&schema)])
                .await
                .expect("analyze")
                .remove(0)
        }
    };

    // entities: relations dropped, then sent
    let alone = run(NlpTasks::ENTITIES).await;
    let with_facts = run(NlpTasks::ENTITIES | NlpTasks::FACTS).await;
    assert!(alone.windows.iter().any(|w| !w.entities.is_empty()));
    assert!(with_facts.windows.iter().any(|w| !w.facts.is_empty()));
    assert_eq!(alone.windows.len(), with_facts.windows.len());
    for (a, b) in alone.windows.iter().zip(&with_facts.windows) {
        assert_eq!(format!("{:?}", a.entities), format!("{:?}", b.entities));
    }

    // linguistic layers: relations and entity types dropped, then sent
    let layers = NlpTasks::POS
        | NlpTasks::DEP
        | NlpTasks::NER
        | NlpTasks::SRL
        | NlpTasks::LEMMA
        | NlpTasks::MORPH;
    let alone = run(layers).await;
    let with_facts = run(layers | NlpTasks::FACTS).await;
    assert!(alone.tokens.iter().all(|t| t.pos.is_some()));
    assert_eq!(
        format!("{:?}", alone.tokens),
        format!("{:?}", with_facts.tokens)
    );
    assert_eq!(
        format!("{:?}", alone.frames),
        format!("{:?}", with_facts.frames)
    );
}

/// Loaded once online (which records the release in the cache), the release
/// loads again with no Hub: with `HF_HUB_OFFLINE=1`, and with the Hub
/// merely unreachable. Each offline load runs in a child process, since the
/// environment is process-wide.
#[tokio::test]
async fn a_cached_release_loads_offline() {
    require_expensive!();
    const CHILD: &str = "KNIV_V8_OFFLINE_CHILD";
    if env::var_os(CHILD).is_some() {
        let model = load(serde_json::json!({})).await;
        let r = model
            .analyze(vec![NlpRequest::new(
                "Ada Lovelace was born in London.",
                NlpTasks::ALL,
            )])
            .await
            .expect("analyze offline")
            .remove(0);
        assert!(!r.tokens.is_empty());
        assert!(model.revision().is_some());
        return;
    }
    if revision().is_none() {
        eprintln!("A local release directory needs no Hub; skipping");
        return;
    }
    let _ = load(serde_json::json!({})).await;
    let exe = env::current_exe().expect("test binary");
    for offline in [true, false] {
        let mut child = std::process::Command::new(&exe);
        child
            .args(["--exact", "a_cached_release_loads_offline", "--nocapture"])
            .env(CHILD, "1")
            .env("HF_ENDPOINT", "http://127.0.0.1:9");
        if offline {
            child.env("HF_HUB_OFFLINE", "1");
        } else {
            child.env_remove("HF_HUB_OFFLINE");
        }
        let started = std::time::Instant::now();
        let status = child.status().expect("child runs");
        eprintln!(
            "offline load (HF_HUB_OFFLINE={offline}) took {:?}",
            started.elapsed()
        );
        assert!(status.success(), "HF_HUB_OFFLINE={offline}: {status}");
    }
}

/// Requests run at once give what they give one at a time (§10).
#[tokio::test]
async fn concurrent_requests_equal_sequential_ones() {
    require_expensive!();
    let model = load(serde_json::json!({ "max_concurrent": 4 })).await;
    let schema = schema();
    let texts: Vec<String> = (0..16)
        .map(|i| match i % 4 {
            0 => format!("Ada Lovelace was born in London in 18{i:02}."),
            1 => format!("Company {i} hired Grace Hopper in Arlington."),
            2 => PROSE.to_string(),
            _ => format!("Alan Turing worked at Bletchley Park in 19{i:02}."),
        })
        .collect();
    fn request<'a>(t: &'a str, schema: &'a ExtractionSchema) -> NlpRequest<'a> {
        NlpRequest::new(t, NlpTasks::ALL)
            .with_schema(schema)
            .with_document(true)
    }
    let together = model
        .analyze(texts.iter().map(|t| request(t, &schema)).collect())
        .await
        .expect("together");
    let mut alone = Vec::new();
    for t in &texts {
        alone.push(
            model
                .analyze(vec![request(t, &schema)])
                .await
                .expect("alone")
                .remove(0),
        );
    }
    assert_eq!(together.len(), alone.len());
    for (i, (a, b)) in together.iter().zip(&alone).enumerate() {
        // Debug output covers every field, floats to the last bit.
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "request {i}");
    }
}

// --- goldens ------------------------------------------------------------------

fn golden_dir() -> PathBuf {
    let release = model_id()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .trim_start_matches("kniv-v8-")
        .trim_end_matches("-en")
        .to_string();
    let precision = match variant().as_str() {
        "fp32" => "fp32",
        _ => "q8e",
    };
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/kniv-v8")
        .join(format!("{release}-{}", revision().unwrap_or_default()))
        .join(precision)
}

/// A fact's decision, by entity text rather than id: ids depend on order.
fn fact_keys(doc: &Value) -> Vec<(String, f64)> {
    let entities = doc["entities"].as_array().cloned().unwrap_or_default();
    let name = |id: &Value| {
        entities
            .iter()
            .find(|e| e["id"] == *id)
            .map(|e| format!("{}:{}", e["type"].as_str().unwrap_or(""), e["text"]))
            .unwrap_or_default()
    };
    doc["facts"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|f| {
            (
                format!(
                    "{} | {} | {} | {} | {}",
                    name(&f["head"]),
                    f["relation"],
                    name(&f["tail"]),
                    f["polarity"],
                    f["modality"]
                ),
                f["margin"].as_f64().unwrap_or_default(),
            )
        })
        .collect()
}

fn entity_keys(doc: &Value) -> BTreeSet<String> {
    doc["entities"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|e| {
            let ty = e["type"].as_str().unwrap_or("").to_string();
            e["mentions"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |m| format!("{ty} {} {}", m["span"], m["window"]))
        })
        .collect()
}

/// Facts as a multiset: how many times each decision key occurs.
fn fact_counts(facts: &[(String, f64)]) -> BTreeMap<&str, usize> {
    let mut counts = BTreeMap::new();
    for (k, _) in facts {
        *counts.entry(k.as_str()).or_insert(0) += 1;
    }
    counts
}

#[tokio::test]
async fn decisions_match_the_upstream_cli() {
    require_expensive!();
    let dir = golden_dir();
    let cases = dir.join("cases.jsonl");
    if !cases.is_file() {
        // The default release ships goldens: missing ones are a broken
        // checkout, not a reason to pass. Only a release picked by the
        // environment may have none.
        let other_release =
            env::var_os("KNIV_V8_MODEL").is_some() || env::var_os("KNIV_V8_REVISION").is_some();
        assert!(
            other_release,
            "no goldens at {} for the default release",
            dir.display()
        );
        eprintln!("No goldens at {}; skipping", dir.display());
        return;
    }
    // the goldens ran on one intra-op thread
    let model = load(serde_json::json!({ "intra_op_num_threads": 1 })).await;
    let mut compared = 0usize;
    let mut differ = 0usize;
    let text = std::fs::read_to_string(&cases).expect("read cases");
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let case: Value = serde_json::from_str(line).expect("case");
        let id = case["id"].as_str().expect("id");
        let want: Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{id}.json"))).expect("golden"))
                .expect("golden json");
        let relations: Vec<LabelSpec> = case["relations"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|r| {
                LabelSpec::described(
                    r["name"].as_str().unwrap_or_default(),
                    r["description"].as_str().unwrap_or_default(),
                )
            })
            .collect();
        let entity_types: Option<Vec<LabelSpec>> = case["entity_types"].as_array().map(|ts| {
            ts.iter()
                .map(|t| match t["description"].as_str() {
                    Some(d) => LabelSpec::described(t["name"].as_str().unwrap_or_default(), d),
                    None => LabelSpec::name(t["name"].as_str().unwrap_or_default()),
                })
                .collect()
        });
        let schema = ExtractionSchema {
            relations,
            entity_types,
            ..Default::default()
        };
        let mut overrides = NlpCalibrationOverrides::default();
        overrides.open_facts = Some(case["open_facts"].as_bool().unwrap_or(false));
        let turns: Option<Vec<Turn>> = case["turns"].as_array().map(|ts| {
            ts.iter()
                .map(|t| {
                    Turn::new(
                        t[0].as_str().unwrap_or_default(),
                        t[1].as_str().unwrap_or_default(),
                    )
                })
                .collect()
        });
        let req = match &turns {
            Some(turns) => NlpRequest::from_turns(turns, NlpTasks::ALL),
            None => NlpRequest::new(case["text"].as_str().unwrap_or_default(), NlpTasks::ALL),
        };
        let req = req.with_schema(&schema).with_calibration(&overrides);
        let got = model
            .analyze(vec![req.with_document(true)])
            .await
            .expect("analyze")
            .remove(0)
            .document
            .expect("document");

        let (we, ge) = (entity_keys(&want), entity_keys(&got));
        let ediff = we.symmetric_difference(&ge).count();
        compared += we.union(&ge).count();
        differ += ediff;
        if ediff > 0 {
            eprintln!(
                "{id}: entities differ: {:?}",
                we.symmetric_difference(&ge).collect::<Vec<_>>()
            );
        }

        // A long document can state the same fact more than once (equal
        // entity texts, different entities), so facts are counted, not just
        // collected: one copy too few or too many is a difference.
        let wf = fact_keys(&want);
        let gf = fact_keys(&got);
        let (wc, gc) = (fact_counts(&wf), fact_counts(&gf));
        let keys: BTreeSet<&str> = wc.keys().chain(gc.keys()).copied().collect();
        let mut fdiff = 0usize;
        for k in &keys {
            let (w, g) = (
                wc.get(k).copied().unwrap_or(0),
                gc.get(k).copied().unwrap_or(0),
            );
            compared += w.max(g);
            fdiff += w.abs_diff(g);
            if w != g {
                eprintln!("{id}: fact {k}: {w} in the golden, {g} here");
            }
        }
        differ += fdiff;
        // Pair the margins of repeated facts in sorted order.
        let margins = |facts: &[(String, f64)], key: &str| {
            let mut m: Vec<f64> = facts
                .iter()
                .filter(|(k, _)| k == key)
                .map(|(_, m)| *m)
                .collect();
            m.sort_by(f64::total_cmp);
            m
        };
        for k in keys
            .iter()
            .filter(|k| wc.contains_key(*k) && gc.contains_key(*k))
        {
            for (w, g) in margins(&wf, k).iter().zip(margins(&gf, k)) {
                if (w - g).abs() > MARGIN_EPS {
                    eprintln!("{id}: margin of {k}: {w} vs {g}");
                    differ += 1;
                }
            }
        }
    }
    let budget = mismatch_budget(compared);
    eprintln!("compared {compared} decisions, {differ} differ (budget {budget})");
    assert!(compared > 0, "no decisions compared");
    assert!(
        differ <= budget,
        "{differ} of {compared} decisions differ (budget {budget}, recording platform: \
         {RECORDING_PLATFORM})"
    );
}
