# kniv v8 fixtures

What `tests/local_onnx_nlp_v8_expensive_test.rs` and the `nlp_v8` unit
tests compare against.

The v8 path runs a vendored copy of kniv's own runtime
(`src/provider/local_onnx/nlp_v8/vendor`, see its `VENDORED.md`), so the
reference is kniv itself: the upstream `kniv analyse` command, built from the
vendored commit.

## Layout

| path | contents |
| --- | --- |
| `tiny-v8.1.1/kniv.json` | the manifest of `dragonscale-ai/kniv-v8-tiny-en` at `v8.1.1` (commit `bb6e588`), for the unit tests |
| `tiny-v8.1.1/q8e/` | goldens at the default precision chain, `q8e,int8,fp16` |
| `tiny-v8.1.1/fp32/` | goldens at full precision |

Each golden directory holds:

- `cases.jsonl`: the inputs, one per line, with their relations, entity
  types and whether open facts were asked for. They are 23 documents of kniv's
  conformance corpus (`conformance/corpus/v2.jsonl`, Apache-2.0, self-written):
  prose, typed entities, a long log, a conversation, attributes and open
  facts.
- `<id>.json`: the CLI's `Output` (schema 1.0, UTF-8 offsets, typed values
  on) for that case, without the per-word `tokens`, which are most of the
  bytes and are not compared.
- `provenance.json`: the CLI version, model, revision, precision chain,
  platform and thread count.

## Comparison

The test loads the same release through this crate, on one intra-op thread
as the goldens were made, and compares decisions: entity mentions by type,
span and window; facts, counted as a multiset, by head, relation, tail,
polarity and modality, with margins within 0.05. On darwin-arm64, with the
bundled ONNX Runtime 1.31, where the goldens were recorded, every decision
must match (both sets do). Elsewhere 0.5% of decisions, at least one, may
differ, for kernels that move a score across a threshold. Missing goldens for
the default release fail the test.

## Regenerating

```bash
scripts/gen-kniv-v8-goldens.py --help
```

The script's docstring has the full procedure: build `kniv-cli` at the
vendored commit, then run it once per precision. Regenerate after every
refresh of the vendored copy.

`xlarge-u` goldens are not included yet: that release is about 0.9 GB at
`q8e` and 3.2 GB at `fp32`, downloaded once for the CLI and once for this
crate. The script makes them the same way. Point the test at it
with `KNIV_V8_MODEL=dragonscale-ai/kniv-v8-xlarge-u-en` to run the
non-golden checks.
