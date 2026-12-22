# Design note: kniv v8 cross-document batching and an open-facts task

**Status:** Draft, for review
**Created:** 2026-12-21
**Author:** xervo team
**Target release:** after `0.21.0`
**Builds on:** [kniv-v8-support.md](kniv-v8-support.md)

Two follow-ups from the review of the kniv v8 path: requests that run one
document at a time when kniv can batch several, and open facts that are
asked for through a calibration override instead of a task. Each part
stands alone and can be accepted or declined separately.

---

## Part A. Batch several documents in one run

### A1. Today

- `NlpModel::analyze(requests)` runs each request on its own. Each takes a
  permit (`max_concurrent`), moves to the blocking pool, and calls
  `Kniv::run_raw_on` with a backend that stops at the next graph call once
  the caller drops the future.
- `batch_windows` turns on kniv's batcher, which batches the graph calls of
  **one document's windows**. A short document has one window, so its calls
  run one at a time whether or not the option is set.
- kniv itself can batch across documents: `Kniv::run_batch` and
  `analyse_batch` group up to `BATCH_DOCS` (16) requests into one run and
  batch their windows' calls together, through the private
  `Kniv::run_raw_group`.

Ingest is many short documents, so this is where batching would help most,
and where we get none of it.

### A2. Why `run_batch` can't be used as it is

`run_batch` is public, but it doesn't fit how requests run here:

- **No cancellation.** It runs on `Kniv::backend`, so a dropped request
  keeps going until the whole group ends.
- **It spawns its own threads.** `std::thread::scope` workers sit outside
  the blocking pool and the permit count, so `max_concurrent` would no longer
  bound the work.
- **It doesn't share the label cache.** It merges the label embeddings it
  computes into kniv's own session, not our shared cache, and returns no
  call counts for us to log.
- **It assembles the output.** It returns kniv's assembled `Output`. We need
  raw windows, which we project, and assemble only when `document` is asked
  for.

### A3. What kniv needs to expose

One public method, next to `run_raw_on`:

```rust
/// Runs `reqs` in one batched run on a caller's backend, each with its own
/// caches started from `st`; one result per request, in order, and the
/// caches the run built, to merge back.
pub fn run_raw_group_on(
    &self,
    backend: &dyn Backend,
    reqs: &[&Request],
    overrides: &Overrides,
    st: &Session,
) -> (Vec<Result<(Vec<RawWindow>, Counts)>>, Session);
```

This goes upstream, not into `scripts/vendor-kniv.patch`. The RFC keeps
edits to the copied code out (non-goal: "fixes go upstream, then the copy is
refreshed"), and swapping the copy for the published crate must stay a
dependency change. If kniv can't take it soon, carrying it as a patch is a
decision for review, not a default.

### A4. How `analyze` would use it

With `batch_windows` on and more than one request:

1. Check and build every request first, as today, so a bad request fails the
   call before any work.
2. Group requests whose `Overrides` are equal: kniv's group run takes one
   set of overrides. `Overrides` already implements `PartialEq`.
3. Split each group into chunks of at most `BATCH_DOCS`.
4. Each chunk takes **one** permit and runs in one blocking task, with one
   cancel flag. `max_concurrent` then counts runs, not documents. That is
   what bounds the CPU, because a batched run already spreads each graph
   call over the intra-op threads.
5. Merge each chunk's caches into the shared cache, project each request's
   raw windows, and return the results in input order.
6. A failure inside a chunk fails only that request: the group run returns
   one result per request. A cancelled call cancels every chunk, because all
   chunks belong to the same `analyze` call.

With `batch_windows` off, nothing changes: kniv makes its calls one window
at a time, as its reference does.

### A5. Output equality and tests

kniv says batched outputs equal unbatched ones up to float reordering in the
batched graphs, so batching can move a margin by a rounding step.

- Today no test compares `batch_windows` output against the goldens. That
  check is missing even without this change. Add one: the golden documents
  through `analyze` with batching on, in the tolerant mode (the same 0.5
  margin epsilon and 0.5% budget the cross-platform goldens use).
- The exact-mode golden test keeps batching off.
- A unit test with a fake backend checks grouping by overrides, chunking at
  16, input order, and that one failing request leaves the others intact.

### A6. Measure first

Run a benchmark before writing the code: 200 one-window documents through
`analyze`, `tiny` and `small` at `q8e`, batching on and off, wall time and
peak memory. Go ahead only if batching is clearly faster, say by a third or
more, on at least one tier. If it isn't, close this part as "not worth it".

### A7. Open questions

- **A-Q1.** Should the batch size be an option (`batch_docs`, default 16),
  or stay kniv's constant? Recommended: kniv's constant, until the benchmark
  shows a reason to change it.
- **A-Q2.** Should batching across documents get its own option instead of
  riding on `batch_windows`? Recommended: keep the one option and reword its
  docs, since kniv's batcher does both.

---

## Part B. Ask for open facts as a task

### B1. Today

- Open facts are switched on with
  `NlpCalibrationOverrides { open_facts: Some(true), .. }`. They aren't a
  calibration setting, and callers don't think to look there.
- They come back only in the `document` JSON (`open_facts`). A caller who
  asks for them but not for `document` does the work and gets nothing typed
  back.

### B2. Proposal

1. **A task flag, `NlpTasks::OPEN_FACTS`.** `supported_tasks()` includes it
   for v8 only. v1 and v7 refuse a request that sets it, as they refuse any
   task they don't support.
2. **`NlpTasks::ALL` stays as it is.** Adding the flag to `ALL` would make
   every v7 caller who asks for `ALL` fail. `ALL`'s docs change from "all
   currently-defined heads" to "every head kniv v7 and v8 share", and open
   facts are asked for by name.
3. **A typed result, `NlpWindow::open_facts: Vec<NlpOpenFact>`**, filled
   when the flag is set (`#[non_exhaustive]`):

   | Field | Type | From kniv's `OpenFact` |
   |---|---|---|
   | `subject`, `object` | `NlpOpenArgument` (`text`, word span, `entity: Option<usize>` into `NlpWindow::entities`) | `subject`, `object` |
   | `predicate` | `String` | `predicate.text` |
   | `predicate_lemma` | `String` | `predicate.lemma` |
   | `polarity` | `FactPolarity` | `polarity` |
   | `modality` | `Option<String>` (the modal word) | `modality` |
   | `time` | `Option<String>` | `time` |
   | `holder` | `Option<String>` | `holder` |
   | `hedged` | `Option<bool>` | `hedged` |
   | `frame` | `String` (`srl:ARGM-LOC`, ...) | `source` |
   | `verifier` | `Option<f32>` | `verifier` |
   | `nearest_relation` | `Option<(String, f32)>` | `nearest_relation` |

   `modality` stays a string because kniv's open facts carry the modal word,
   not the `FactModality` class.
4. **The override stays for one release**, marked `#[deprecated]`, and
   means the same as setting the flag; either one turns open facts on. It is
   removed in the next minor release.
5. The schema rule doesn't change: open facts still need the linguistic
   layers and the schema's entity types, as they do today.

### B3. Compatibility

The change only adds API: a new flag, a new field on a `#[non_exhaustive]`
struct, and a deprecation. Removing the override later is a breaking change
and waits for a minor release.

### B4. Tests

- Projection unit tests with raw open facts, taken from the open-fact golden
  documents (`c-open-*`):
  argument entity indices, predicate and lemma, verifier probability,
  nearest relation.
- The expensive test checks that `NlpWindow::open_facts` matches the
  document's `open_facts` one for one, at `q8e` and `fp32`.
- v7 refuses `OPEN_FACTS` with the unsupported-task error.

### B5. Open questions

- **B-Q1.** Should `NlpOpenFact` carry evidence spans (sentence and byte
  range), as the document does? Recommended: not in the first version; the
  argument word spans locate the fact.

---

## Not in this note

- The other review items: verifier `speakers` and `scope`,
  `NlpFact::source`, calibration defaults, `known_relations()`, `limits()`
  and the stale docs. They are additive and are made directly, in the change
  that adds this note.
- Typed fields for entity values, evidence and verifier probabilities on
  schema facts. They stay in `document`, as open decision O1 settled.
