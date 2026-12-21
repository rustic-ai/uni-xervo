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
| `tiny-v8.1.1/q8e/` | goldens at the default precision chain, `q8e,int8,fp16`, recorded on darwin-arm64 |
| `tiny-v8.1.1/q8e/linux-x86_64/` | the same at `q8e`, recorded on linux-x86_64 on a CPU with AMX (Xeon 6973P-C) |
| `tiny-v8.1.1/fp32/` | goldens at full precision, recorded on darwin-arm64 |

INT8 kernels differ by CPU, so a precision directory holds the darwin-arm64
goldens and a subdirectory per other platform holds that platform's own.
`fp32` has none: the linux-x86_64 run of the CLI gave byte-identical
outputs, so one set serves both.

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
  platform and thread count, and on x86_64 `cpu_class`, the instruction-set
  class ONNX Runtime's INT8 kernels ran on (`amx`, `avx512vnni`, `avx512`,
  `avxvnni`, `avx2` or `x86_64`; see `tests/common/cpu_class.rs`).

## Comparison

The test loads the same release through this crate, on one intra-op thread
as the goldens were made, and compares decisions: entity mentions by type,
span and window; facts, counted as a multiset, by head, relation, tail,
polarity and modality, and fact margins. Missing goldens for the default
release fail the test.

It picks the set recorded on a CPU like this one, from the precision
directory and its subdirectories, by `provenance.json`:

1. The same architecture (`platform` after the dash, with `arm64` read as
   `aarch64` and `AMD64` as `x86_64`) and the same `cpu_class` (none off
   x86_64; an x86_64 set without one matches no CPU). The OS does not
   matter: the runtime is kniv's own on every OS, and Windows on the
   recording CPU matches the linux-x86_64 set exactly (0 of 248).
   With the bundled ONNX Runtime 1.31 the comparison is **exact**: every
   decision must match and margins must agree within 0.05. Measured: 0 of
   249 (`q8e`) and 0 of 253 (`fp32`) on darwin-arm64, 0 of 248 (`q8e`) on
   linux-x86_64 with AMX.
2. Otherwise the darwin-arm64 set, **tolerant**: margins within 0.5 and 0.5%
   of decisions, at least one, may differ, for kernels that move a score
   across a threshold. Measured on an x86_64 CPU with AMX against the
   darwin-arm64 `q8e` set: 10 margins beyond 0.05 (at most 0.38) and one
   fact near its threshold, so 1 of 249 counted. `fp32` matches exactly
   there.

`fp32` on x86_64 therefore runs tolerant against the darwin-arm64 set; it
measured 0 of 253 there. On `provider-onnx-dynamic` the runtime may be
another ONNX Runtime build, so this CPU's own set, if any, is compared
tolerantly. Every margin beyond 0.05 is printed in both modes.

## Regenerating

```bash
scripts/gen-kniv-v8-goldens.py --help
```

The script's docstring has the full procedure: build `kniv-cli` at the
vendored commit, then run it once per precision. Regenerate after every
refresh of the vendored copy, on darwin-arm64 into the precision directories
and on each recorded platform into its subdirectory.

### Recording a new platform

When this crate's `q8e` results on a CPU differ from every set beyond what
the tolerant comparison allows, or to make that CPU's comparison exact:

1. On that machine, build `kniv-cli` at the vendored commit and run the
   script with `--out <release>/q8e/<platform>`, where `<platform>` is the
   `platform` the script writes to `provenance.json` (`linux-x86_64`,
   `linux-aarch64`, `win32-AMD64`). It records `cpu_class` there itself on
   x86_64 Linux; on x86_64 elsewhere it cannot, and the set then matches no
   CPU, so record x86_64 sets on Linux. Sets of two x86_64 classes need two
   directories; name the second for its class (`linux-x86_64-avx2`).
2. Run the script with `--variant fp32` too, and add an `fp32` set only if
   its outputs differ from the existing one.
3. Run the test there and check it compares exactly against the new set:
   `golden comparison: exact against the <platform> <class> set` and
   `0 differ`.
4. Read the diff against the darwin-arm64 set before committing it: every
   difference should be a margin or a decision near its threshold.

`xlarge-u` goldens are not included yet: that release is about 0.9 GB at
`q8e` and 3.2 GB at `fp32`, downloaded once for the CLI and once for this
crate. The script makes them the same way. Point the test at it
with `KNIV_V8_MODEL=dragonscale-ai/kniv-v8-xlarge-u-en` to run the
non-golden checks.
