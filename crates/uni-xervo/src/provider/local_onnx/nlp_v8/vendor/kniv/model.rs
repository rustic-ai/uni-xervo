// SPDX-License-Identifier: Apache-2.0
//! [`Kniv`]: a loaded model on native ONNX Runtime.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::provider::local_onnx::nlp_v8::vendor::core::counts::Counts;
use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::Manifest;
use crate::provider::local_onnx::nlp_v8::vendor::core::output::{OffsetUnit, Output, RawWindow};
use crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::run::{self, Model, Session};
use crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::{Driver, join_all, run_sync, run_sync_with};
use crate::provider::local_onnx::nlp_v8::vendor::core::schema::{Label, LabelCache};
use crate::provider::local_onnx::nlp_v8::vendor::core::settings::{Overrides, Settings};
use crate::provider::local_onnx::nlp_v8::vendor::core::window::Input;
use crate::provider::local_onnx::nlp_v8::vendor::core::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::ort::{Device, Host, LoadOptions, OrtBackend};
use serde_json::Value;

pub use crate::provider::local_onnx::nlp_v8::vendor::core::pipeline::run::Request;

use crate::provider::local_onnx::nlp_v8::vendor::kniv::release::{manifest, read};

/// The precision chain used when none is given: the release default.
pub const DEFAULT_VARIANT: &str = "q8e,int8,fp16";

/// Graphs that run on a GPU device unless the manifest says otherwise: the
/// heavy heads that were faster on Metal with identical output (v8.0:
/// `marker`; v8.1: its split `marker_encoder` and `relation_head`, measured
/// per graph on the batched graphs). `plain` (2-5x slower on Metal),
/// `dep_rel` (crashes ONNX Runtime 1.31's WebGPU provider) and `attr` stay
/// on the CPU.
pub const GPU_GRAPHS: &[&str] = &[
    "marker",
    "marker_encoder",
    "relation_head",
    "verifier",
    "coref_spans",
    "srl_roles",
];

/// Smallest full-precision `plain` graph that gets GPU placement: below it
/// (tiny, small, medium) the GPU was no faster than the CPU.
const GPU_MIN_ENCODER_BYTES: u64 = 400_000_000;

/// How to load a model.
#[derive(Debug, Clone)]
pub struct Options {
    /// Precision: a variant (`fp32`, `q8e`) or a fallback chain
    /// (`q8e,int8,fp16`). A graph without any listed variant runs in full
    /// precision.
    pub variant: String,
    /// ONNX Runtime intra-op threads per graph (its default when `None`).
    pub threads: Option<usize>,
    /// Device.
    pub device: Device,
    /// Hash every file of the release (SHA-256) into the manifest.
    pub verify: bool,
    /// Release name, when the directory does not identify itself.
    pub name: Option<String>,
    /// Batch calls across a document's windows (v8.1 releases; design
    /// 12.5). Outputs equal the unbatched run's up to float reordering in
    /// batched graphs; off, calls are made one window at a time, as the
    /// reference makes them.
    pub batch: bool,
    /// Session settings of the host crate.
    pub host: Host,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            variant: DEFAULT_VARIANT.to_string(),
            threads: None,
            device: Device::Cpu,
            verify: false,
            name: None,
            batch: false,
            host: Host::default(),
        }
    }
}

/// How to shape the output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputOptions {
    /// Offset unit of every span.
    pub unit: OffsetUnit,
    /// Keep the reference-shaped per-window output under `raw`.
    pub keep_raw: bool,
    /// Document id (default: derived from the text).
    pub doc_id: Option<String>,
    /// Typed values of number and time entities (`docs/values.md`).
    pub values: crate::provider::local_onnx::nlp_v8::vendor::core::values::ValueOptions,
}

impl Default for OutputOptions {
    fn default() -> Self {
        Self {
            unit: OffsetUnit::Utf8,
            keep_raw: false,
            doc_id: None,
            values: crate::provider::local_onnx::nlp_v8::vendor::core::values::ValueOptions::default(),
        }
    }
}

/// A loaded model.
#[derive(Debug)]
pub struct Kniv {
    root: PathBuf,
    model: Model,
    base: Settings,
    backend: OrtBackend,
    variant: String,
    session: Mutex<Session>,
    warnings: Vec<String>,
    gpu_graphs: Vec<String>,
    calibrated: Vec<String>,
    threads: Option<usize>,
    /// The options the release was loaded with (to reload the pristine
    /// base when a second pack replaces the first).
    options: Options,
    pack: Option<crate::provider::local_onnx::nlp_v8::vendor::core::pack::PackSchema>,
    batcher: Option<crate::provider::local_onnx::nlp_v8::vendor::core::batch::Batcher>,
}

/// Requests run together in one batched run ([`Options::batch`]).
pub const BATCH_DOCS: usize = 16;

/// One graph call made by a run: graph, inputs as the graph received them,
/// outputs in graph order.
#[derive(Debug, Clone)]
pub struct Call {
    /// Graph name.
    pub graph: String,
    /// Inputs (only the graph's declared ones).
    pub inputs: crate::provider::local_onnx::nlp_v8::vendor::core::NamedTensors,
    /// Outputs, in graph order.
    pub outputs: crate::provider::local_onnx::nlp_v8::vendor::core::NamedTensors,
}

struct Recorder<'a> {
    inner: &'a OrtBackend,
    calls: Mutex<Vec<Call>>,
}

impl crate::provider::local_onnx::nlp_v8::vendor::core::Backend for Recorder<'_> {
    fn run(
        &self,
        graph: &str,
        inputs: &crate::provider::local_onnx::nlp_v8::vendor::core::NamedTensors,
    ) -> Result<crate::provider::local_onnx::nlp_v8::vendor::core::NamedTensors> {
        let outputs = self.inner.run(graph, inputs)?;
        let declared = self.inner.signature(graph)?.0;
        let inputs = declared
            .iter()
            .filter_map(|n| inputs.iter().find(|(m, _)| m == n).cloned())
            .collect();
        if let Ok(mut c) = self.calls.lock() {
            c.push(Call {
                graph: graph.to_string(),
                inputs,
                outputs: outputs.clone(),
            });
        }
        Ok(outputs)
    }
}

/// A request schema: the relations to extract and, optionally, entity types
/// (the default entity head when none) and facts per pair.
///
/// ```ignore
/// let schema = kniv::Schema::new()
///     .relation("lives in", Some("the place where the head resides"))
///     .relation("employer", None)
///     .entity_type("person", None);
/// assert_eq!(schema.relations.len(), 2);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Schema {
    /// Relations to extract (none: no schema facts).
    pub relations: Vec<Label>,
    /// Entity types (none: the model's default entity head).
    pub entity_types: Vec<Label>,
    /// Facts per entity pair (0: the calibrated default).
    pub top: usize,
}

fn label(name: &str, description: Option<&str>) -> Label {
    Label {
        name: name.to_string(),
        description: description.map(str::to_string),
    }
}

impl Schema {
    /// An empty schema.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a relation, with an optional description the model reads.
    #[must_use]
    pub fn relation(mut self, name: &str, description: Option<&str>) -> Self {
        self.relations.push(label(name, description));
        self
    }

    /// Adds an entity type, with an optional description.
    #[must_use]
    pub fn entity_type(mut self, name: &str, description: Option<&str>) -> Self {
        self.entity_types.push(label(name, description));
        self
    }

    /// Facts per entity pair (0: the calibrated default).
    #[must_use]
    pub fn top(mut self, top: usize) -> Self {
        self.top = top;
        self
    }

    fn request(
        &self,
        text: &str,
        turns: Option<Vec<(String, String)>>,
        linguistic: bool,
    ) -> Request {
        Request {
            text: text.to_string(),
            turns,
            relations: self.relations.clone(),
            entity_types: self.entity_types.clone(),
            linguistic,
            open_facts: false,
            top: self.top,
        }
    }
}

/// A schema whose label embeddings have been computed ([`Kniv::prepare`]).
#[derive(Debug, Clone)]
pub struct PreparedSchema {
    schema: Schema,
    labels: LabelCache,
}

impl PreparedSchema {
    /// The schema.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
}

impl Kniv {
    /// Loads the release in `dir` (a v8.0, v8.0.1 or v8.1 release directory).
    /// Graphs load on first use.
    pub fn from_dir(dir: impl AsRef<Path>, options: &Options) -> Result<Self> {
        let root = dir.as_ref().to_path_buf();
        let manifest: Manifest = manifest(&root, options.name.as_deref(), options.verify)?;
        let bank = root.join("label_bank.json");
        let bank = if bank.exists() {
            Some(read(&bank)?)
        } else {
            None
        };
        let tokenizer = read(&root.join("tokenizer.json"))?;
        let verifier_meta = if manifest.components.verifier.is_some() {
            Some(read(&root.join("onnx/verifier_meta.json"))?)
        } else {
            None
        };
        let parts = crate::provider::local_onnx::nlp_v8::vendor::core::model::ModelParts {
            tokenizer: &tokenizer,
            verifier_meta: verifier_meta.as_deref(),
            label_bank: bank.as_deref(),
        };
        let (model, base, calibrated) = crate::provider::local_onnx::nlp_v8::vendor::core::model::build(manifest, &parts)?;
        let manifest = &model.manifest;
        let mut backend = OrtBackend::new(options.host.clone())?;
        let cpu = LoadOptions {
            device: Device::Cpu,
            strict: false,
            threads: options.threads,
        };
        let mut warnings = Vec::new();
        let gpu = options.device != Device::Cpu && {
            let encoder: u64 = manifest
                .graphs
                .get("plain")
                .map(|g| {
                    g.files
                        .iter()
                        .filter_map(|f| std::fs::metadata(root.join(f)).ok())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0);
            if encoder < GPU_MIN_ENCODER_BYTES {
                warnings.push(
                    "device: this tier is no faster on the GPU; every graph runs on the CPU"
                        .to_string(),
                );
                false
            } else {
                true
            }
        };
        let mut on_gpu = Vec::new();
        for (name, g) in &manifest.graphs {
            let placed = gpu && g.gpu.unwrap_or(GPU_GRAPHS.contains(&name.as_str()));
            if placed {
                // GPU graphs run at full precision: 8-bit graphs changed facts there
                backend.register(
                    name,
                    &root.join(&g.files[0]),
                    LoadOptions {
                        device: options.device,
                        ..cpu
                    },
                );
                on_gpu.push(name.clone());
            } else if let Some(files) = manifest.graph_files(name, &options.variant) {
                backend.register(name, &root.join(&files[0]), cpu);
            }
        }
        if !on_gpu.is_empty() && options.variant != "fp32" {
            warnings.push(format!(
                "device: {} run at full precision on the GPU; the other graphs use `{}`",
                on_gpu.join(", "),
                options.variant
            ));
        }
        Ok(Self {
            root,
            model,
            base,
            backend,
            variant: options.variant.clone(),
            session: Mutex::new(Session::default()),
            warnings,
            gpu_graphs: on_gpu,
            calibrated,
            threads: options.threads,
            options: options.clone(),
            pack: None,
            batcher: None,
        })
        .map(|mut k| {
            if options.batch {
                k.batcher = crate::provider::local_onnx::nlp_v8::vendor::core::batch::Batcher::new(&k.model.manifest);
            }
            k
        })
    }

    /// Notes from loading (for example a device request that fell back to
    /// the CPU).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Graphs placed on the GPU device (empty on the CPU).
    pub fn gpu_graphs(&self) -> &[String] {
        &self.gpu_graphs
    }

    /// The release directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The model's manifest (synthesised for v8.0 releases).
    pub fn manifest(&self) -> &Manifest {
        &self.model.manifest
    }

    /// The relations of the model's label bank (open facts' nearest
    /// relations come from it when a request names none).
    pub fn relations(&self) -> &[Label] {
        &self.model.bank
    }

    /// The ONNX Runtime backend (graphs loaded so far, signatures).
    pub fn backend(&self) -> &OrtBackend {
        &self.backend
    }

    /// Runs `req` and returns the reference-shaped windows, with the branch
    /// counters, using the caller's caches.
    pub fn run_raw_with(
        &self,
        req: &Request,
        overrides: &Overrides,
        st: &mut Session,
    ) -> Result<(Vec<RawWindow>, Counts)> {
        self.run_raw_on(&self.backend, req, overrides, st)
    }

    /// Runs `req` like [`Kniv::run_raw_with`], and returns every graph call
    /// made: graph, the inputs the graph received (its declared inputs) and
    /// its outputs, in call order. This is the binding side of dual replay
    /// (design 12.2, L2a) and the input to the drift check (L2b).
    pub fn record(
        &self,
        req: &Request,
        overrides: &Overrides,
        st: &mut Session,
    ) -> Result<(Vec<RawWindow>, Counts, Vec<Call>)> {
        let rec = Recorder {
            inner: &self.backend,
            calls: Mutex::new(Vec::new()),
        };
        let (out, counts) = self.run_raw_on(&rec, req, overrides, st)?;
        let calls = rec
            .calls
            .into_inner()
            .map_err(|_| Error::Input("recorder poisoned".into()))?;
        Ok((out, counts, calls))
    }

    /// Runs `req` like [`Kniv::run_raw_with`] on a caller's backend, which
    /// usually wraps [`Kniv::backend`] (timing, recording, a device of its
    /// own).
    pub fn run_raw_on(
        &self,
        backend: &dyn crate::provider::local_onnx::nlp_v8::vendor::core::Backend,
        req: &Request,
        overrides: &Overrides,
        st: &mut Session,
    ) -> Result<(Vec<RawWindow>, Counts)> {
        let s = self.base.with(overrides);
        let mut counts = Counts::default();
        let m = &self.model;
        let req = &*self.with_pack_schema(req);
        let together = self.batcher.is_some();
        let driver = Driver::new(|graphs| {
            let (s, st, counts) = (&s, &mut *st, &mut counts);
            async move {
                if together {
                    run::analyse_together(&graphs, m, s, req, st, counts).await
                } else {
                    run::analyse(&graphs, m, s, req, st, counts).await
                }
            }
        });
        let out = run_sync_with(driver, backend, self.batcher.as_ref())?;
        Ok((out, counts))
    }

    /// `req` with the pack's schema where it names no relations or entity
    /// types.
    fn with_pack_schema<'r>(&self, req: &'r Request) -> std::borrow::Cow<'r, Request> {
        match crate::provider::local_onnx::nlp_v8::vendor::core::model::with_pack_schema(self.pack.as_ref(), req) {
            Some(r) => std::borrow::Cow::Owned(r),
            None => std::borrow::Cow::Borrowed(req),
        }
    }

    /// Several requests in one run, their windows' calls batched together
    /// (with [`Options::batch`]); each with its own caches (`labels` to
    /// start from) and counts. One result per request, in order.
    fn run_raw_group(
        &self,
        reqs: &[&Request],
        overrides: &Overrides,
        labels: Option<&LabelCache>,
    ) -> Vec<Result<Vec<RawWindow>>> {
        type Doc<'f> = std::pin::Pin<Box<dyn Future<Output = Result<Vec<RawWindow>>> + 'f>>;
        let s = self.base.with(overrides);
        let m = &self.model;
        let reqs: Vec<std::borrow::Cow<'_, Request>> =
            reqs.iter().map(|r| self.with_pack_schema(r)).collect();
        // each request starts from the model's caches, as a single run
        // does (caches change which calls are made, never the output)
        let shared = self.session.lock().map(|st| st.clone()).unwrap_or_default();
        let mut sts: Vec<Session> = reqs
            .iter()
            .map(|_| Session {
                labels: labels.cloned().unwrap_or_else(|| shared.labels.clone()),
                matrices: shared.matrices.clone(),
            })
            .collect();
        let mut cs: Vec<Counts> = reqs.iter().map(|_| Counts::default()).collect();
        let driver = Driver::new(|graphs| {
            let (s, reqs, sts, cs) = (&s, &reqs, &mut sts, &mut cs);
            async move {
                let docs: Vec<Doc<'_>> = reqs
                    .iter()
                    .zip(sts.iter_mut())
                    .zip(cs.iter_mut())
                    .map(|((r, st), c)| {
                        Box::pin(run::analyse_together(&graphs, m, s, r, st, c)) as Doc<'_>
                    })
                    .collect();
                Ok(join_all(docs).await)
            }
        });
        let out = run_sync_with(driver, &self.backend, self.batcher.as_ref());
        if let Ok(mut st) = self.session.lock() {
            for x in &sts {
                if labels.is_none() {
                    st.labels.absorb(&x.labels);
                }
                for (k, v) in &x.matrices {
                    st.matrices.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }
        match out {
            Ok(r) => r,
            Err(e) => reqs
                .iter()
                .map(|_| Err(Error::Input(format!("batched run: {e}"))))
                .collect(),
        }
    }

    /// Runs `req` and returns the reference-shaped windows.
    pub fn run_raw(&self, req: &Request, overrides: &Overrides) -> Result<Vec<RawWindow>> {
        let mut st = self
            .session
            .lock()
            .map_err(|_| Error::Input("model session is poisoned".into()))?;
        Ok(self.run_raw_with(req, overrides, &mut st)?.0)
    }

    /// Encoder features of every window of `req`'s text or turns, for
    /// training heads: the `plain` graph's inputs and outputs and the span
    /// candidates. Only `plain` runs; the other request fields are ignored.
    pub fn features(&self, req: &Request) -> Result<Vec<run::WindowFeatures>> {
        let input = match &req.turns {
            Some(t) => Input::Turns(t),
            None => Input::Text(&req.text),
        };
        let m = &self.model;
        let driver = Driver::new(|graphs| async move { run::features(&graphs, m, input).await });
        run_sync(driver, &self.backend)
    }

    /// The relation head's inputs for entities the caller gives
    /// (`entities[i]`: window `i`'s entities, each a list of `[start, end)`
    /// word mentions), for training heads (experimental): see
    /// [`run::RelationFeatures`]. Only `marker_encoder` runs.
    pub fn relation_features(
        &self,
        req: &Request,
        entities: &[Vec<Vec<(usize, usize)>>],
    ) -> Result<Vec<run::RelationFeatures>> {
        let input = match &req.turns {
            Some(t) => Input::Turns(t),
            None => Input::Text(&req.text),
        };
        let m = &self.model;
        let driver = Driver::new(|graphs| async move {
            run::relation_features(&graphs, m, input, entities).await
        });
        run_sync(driver, &self.backend)
    }

    /// The schema's label embeddings as the heads receive them, for
    /// training heads (experimental): see [`run::SchemaEmbeddings`].
    pub fn schema_embeddings(&self, schema: &Schema) -> Result<run::SchemaEmbeddings> {
        let s = self.base.with(&Overrides::default());
        let m = &self.model;
        let driver = Driver::new(|graphs| {
            let s = &s;
            async move {
                run::schema_embeddings(&graphs, m, s, &schema.relations, &schema.entity_types).await
            }
        });
        run_sync(driver, &self.backend)
    }

    /// Runs `req` and assembles the schema 1.0 output.
    pub fn run(&self, req: &Request, overrides: &Overrides, out: &OutputOptions) -> Result<Output> {
        let raw = self.run_raw(req, overrides)?;
        self.assemble(req, raw, out)
    }

    /// Assembles raw windows of `req` into the schema 1.0 output.
    pub fn assemble(
        &self,
        req: &Request,
        raw: Vec<RawWindow>,
        out: &OutputOptions,
    ) -> Result<Output> {
        crate::provider::local_onnx::nlp_v8::vendor::core::model::assemble(
            &self.model,
            &self.variant,
            req,
            raw,
            out.unit,
            out.keep_raw,
            out.doc_id.as_deref(),
            &out.values,
        )
    }

    /// Computes the label embeddings of `schema` once, so documents run
    /// with it skip that work. Outputs equal those of an unprepared schema.
    pub fn prepare(&self, schema: &Schema) -> Result<PreparedSchema> {
        let s = self.base.with(&Overrides::default());
        let m = &self.model;
        let mut st = Session::default();
        {
            let st = &mut st;
            let driver = Driver::new(|graphs| {
                let s = &s;
                async move {
                    run::prepare(&graphs, m, s, &schema.relations, &schema.entity_types, st).await
                }
            });
            run_sync(driver, &self.backend)?;
        }
        if let Ok(mut shared) = self.session.lock() {
            shared.labels = st.labels.clone();
        }
        Ok(PreparedSchema {
            schema: schema.clone(),
            labels: st.labels,
        })
    }

    /// Unit-length embeddings of short phrases by the release's `label`
    /// graph: the `embed` hook of `kniv::tasks` (relation names and
    /// predicates matched by similarity). Cached like schema labels.
    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_with(texts, false)
    }

    /// Unit-length embeddings of texts as written, with no `relation:`
    /// prefix (known entries and mentions for `link`'s embedding layer).
    pub fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_with(texts, true)
    }

    fn embed_with(&self, texts: &[String], raw: bool) -> Result<Vec<Vec<f32>>> {
        let s = self.base.with(&Overrides::default());
        let m = &self.model;
        let mut st = self.session.lock().map(|x| x.clone()).unwrap_or_default();
        let out;
        {
            let st = &mut st;
            let driver = Driver::new(|graphs| {
                let s = &s;
                async move {
                    if raw {
                        run::embed_texts(&graphs, m, s, texts, st).await
                    } else {
                        run::embed_labels(&graphs, m, s, texts, st).await
                    }
                }
            });
            out = run_sync(driver, &self.backend)?;
        }
        if let Ok(mut shared) = self.session.lock() {
            shared.labels = st.labels;
        }
        Ok(out)
    }

    fn run_schema(
        &self,
        req: &Request,
        schema: &PreparedSchema,
        out: &OutputOptions,
    ) -> Result<Output> {
        let mut st = Session {
            labels: schema.labels.clone(),
            ..Session::default()
        };
        let (raw, _) = self.run_raw_with(req, &Overrides::default(), &mut st)?;
        self.assemble(req, raw, out)
    }

    /// Entities and facts of a text for `schema`. With no relations in the
    /// schema there are no schema facts.
    pub fn extract(&self, text: &str, schema: &PreparedSchema) -> Result<Output> {
        let req = schema.schema.request(text, None, false);
        self.run_schema(&req, schema, &OutputOptions::default())
    }

    /// Entities and facts of a conversation: `(speaker, text)` turns.
    pub fn extract_turns(
        &self,
        turns: &[(String, String)],
        schema: &PreparedSchema,
    ) -> Result<Output> {
        let req = schema.schema.request("", Some(turns.to_vec()), false);
        self.run_schema(&req, schema, &OutputOptions::default())
    }

    /// Full analysis of a text, linguistic layers included.
    pub fn analyse(&self, text: &str, schema: &PreparedSchema) -> Result<Output> {
        let req = schema.schema.request(text, None, true);
        self.run_schema(&req, schema, &OutputOptions::default())
    }

    /// Full analysis of a conversation: `(speaker, text)` turns.
    pub fn analyse_turns(
        &self,
        turns: &[(String, String)],
        schema: &PreparedSchema,
    ) -> Result<Output> {
        let req = schema.schema.request("", Some(turns.to_vec()), true);
        self.run_schema(&req, schema, &OutputOptions::default())
    }

    /// [`Kniv::analyse`] over many texts on `workers` threads; outputs are
    /// in input order and equal single runs.
    pub fn analyse_batch(
        &self,
        texts: &[&str],
        schema: &PreparedSchema,
        workers: usize,
    ) -> Vec<Result<Output>> {
        let items: Vec<(Request, OutputOptions)> = texts
            .iter()
            .map(|t| {
                (
                    schema.schema.request(t, None, true),
                    OutputOptions::default(),
                )
            })
            .collect();
        self.batch(&items, &Overrides::default(), workers, Some(&schema.labels))
    }

    /// Runs several requests on `workers` threads, each with its own caches.
    /// Outputs are in the order of `items` and equal single runs.
    pub fn run_batch(
        &self,
        items: &[(Request, OutputOptions)],
        overrides: &Overrides,
        workers: usize,
    ) -> Vec<Result<Output>> {
        self.batch(items, overrides, workers, None)
    }

    /// [`Kniv::batch`] with batching: each worker runs [`BATCH_DOCS`]
    /// requests at a time in one run, their calls batched together.
    fn batch_grouped(
        &self,
        items: &[(Request, OutputOptions)],
        overrides: &Overrides,
        workers: usize,
        labels: Option<&LabelCache>,
    ) -> Vec<Result<Output>> {
        let groups: Vec<&[(Request, OutputOptions)]> = items.chunks(BATCH_DOCS).collect();
        let workers = workers.clamp(1, groups.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Vec<Result<Output>>>>> =
            groups.iter().map(|_| Mutex::new(None)).collect();
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(group) = groups.get(i) else { break };
                        let reqs: Vec<&Request> = group.iter().map(|(r, _)| r).collect();
                        let raws = self.run_raw_group(&reqs, overrides, labels);
                        let outs = group
                            .iter()
                            .zip(raws)
                            .map(|((req, out), raw)| {
                                raw.and_then(|raw| self.assemble(req, raw, out))
                            })
                            .collect();
                        if let Ok(mut slot) = results[i].lock() {
                            *slot = Some(outs);
                        }
                    }
                });
            }
        });
        results
            .into_iter()
            .zip(&groups)
            .flat_map(|(m, g)| {
                m.into_inner().ok().flatten().unwrap_or_else(|| {
                    g.iter()
                        .map(|_| Err(Error::Input("worker failed".into())))
                        .collect()
                })
            })
            .collect()
    }

    fn batch(
        &self,
        items: &[(Request, OutputOptions)],
        overrides: &Overrides,
        workers: usize,
        labels: Option<&LabelCache>,
    ) -> Vec<Result<Output>> {
        let reqs = items;
        if self.batcher.is_some() {
            return self.batch_grouped(items, overrides, workers, labels);
        }
        let workers = workers.clamp(1, reqs.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Result<Output>>>> =
            reqs.iter().map(|_| Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut st = Session {
                        labels: labels.cloned().unwrap_or_default(),
                        ..Session::default()
                    };
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((req, out)) = reqs.get(i) else { break };
                        let r = self
                            .run_raw_with(req, overrides, &mut st)
                            .and_then(|(raw, _)| self.assemble(req, raw, out));
                        if let Ok(mut slot) = results[i].lock() {
                            *slot = Some(r);
                        }
                    }
                });
            }
        });
        results
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| Err(Error::Input("worker failed".into())))
            })
            .collect()
    }
}

/// Parses labels from JSON in any A7.1 form (`docs/labels.md`).
pub fn labels_from_json(v: &Value) -> Result<Vec<Label>> {
    crate::provider::local_onnx::nlp_v8::vendor::core::model::labels_from_json(v)
}

/// [`labels_from_json`] from JSON text, keeping an object's key order.
pub fn labels_from_str(s: &str) -> Result<Vec<Label>> {
    crate::provider::local_onnx::nlp_v8::vendor::core::model::labels_from_str(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `schema_embeddings` gives the relabel embeddings the runtime uses:
    /// those `prepare` caches for the relabel graph (the path `entities`
    /// reads). Needs a release with `type_relabel` in
    /// `KNIV_TEST_RELABEL_MODEL` (xlarge-d); skipped without it.
    #[test]
    #[allow(clippy::print_stderr)]
    fn schema_embeddings_relabel_equal_runtime() {
        let Ok(model) = std::env::var("KNIV_TEST_RELABEL_MODEL") else {
            eprintln!("relabel test skipped: set KNIV_TEST_RELABEL_MODEL");
            return;
        };
        if !Path::new(&model).join("kniv.json").exists() {
            eprintln!("relabel test skipped: no release at {model}");
            return;
        }
        let k = Kniv::from_dir(
            &model,
            &Options {
                threads: Some(2),
                ..Options::default()
            },
        )
        .unwrap();
        let schema = Schema::new()
            .entity_type("person", None)
            .entity_type("organization", Some("a company or institution"))
            .entity_type("location", None);
        let e = k.schema_embeddings(&schema).unwrap();
        let rg = e
            .relabel_graph
            .clone()
            .expect("release has no type_relabel");
        let relabel = e.relabel_emb.as_ref().expect("no relabel embeddings");
        let temb = e.type_emb.as_ref().unwrap();
        assert_eq!(relabel.shape()[0], 3);
        assert_ne!(relabel, temb);
        let texts: Vec<String> = schema
            .entity_types
            .iter()
            .map(crate::provider::local_onnx::nlp_v8::vendor::core::schema::type_text)
            .collect();
        let p = k.prepare(&schema).unwrap();
        assert_eq!(p.labels.get(&rg, &texts), Some(relabel));
        assert_eq!(p.labels.get(&e.type_graph, &texts), Some(temb));
        // without types, no relabel embeddings
        let none = k
            .schema_embeddings(&Schema::new().relation("employer", None))
            .unwrap();
        assert!(none.relabel_emb.is_none());
        assert_eq!(none.relabel_graph.as_deref(), Some(rg.as_str()));
    }
}
