#!/usr/bin/env python3
"""Regenerate the kniv v8 golden fixtures with the upstream kniv CLI.

The v8 path runs a vendored copy of kniv's own runtime
(`provider/local_onnx/nlp_v8/vendor`), so the reference is kniv itself: its
`kniv analyse` command, built from the commit `VENDORED.md` names. The
fixtures are documents from kniv's conformance corpus
(`conformance/corpus/v2.jsonl`, Apache-2.0) and the `Output` JSON the CLI
produced for each; `tests/local_onnx_nlp_v8_expensive_test.rs` runs the same
documents through this crate and compares the decisions.

Usage:

    # build the CLI at the vendored commit, outside the checkout
    git -C ../kniv worktree add /tmp/kniv-71f3c1e 71f3c1e
    CARGO_TARGET_DIR=/tmp/kniv-target cargo build --locked --release \\
        --manifest-path /tmp/kniv-71f3c1e/Cargo.toml -p kniv-cli
    python3 scripts/gen-kniv-v8-goldens.py \\
        --kniv /tmp/kniv-target/release/kniv \\
        --corpus /tmp/kniv-71f3c1e/conformance/corpus/v2.jsonl \\
        --model dragonscale-ai/kniv-v8-tiny-en --revision v8.1.1 \\
        --variant q8e,int8,fp16 \\
        --out crates/uni-xervo/tests/fixtures/kniv-v8/tiny-v8.1.1/q8e

`--out` gets `cases.jsonl` (the inputs, one per line), one `<id>.json` per
case without its per-word `tokens` (not compared, and most of the bytes),
and `provenance.json` (CLI version, model, revision, precision, platform
and, on x86_64 Linux, the CPU's instruction-set class `cpu_class`).
Documents with the same schema go to the CLI in one run, since the CLI
takes its schema from files.

The precision directory itself holds the darwin-arm64 goldens. Goldens for
another platform go in a subdirectory named for it, for example on an
x86_64 Linux machine:

    python3 scripts/gen-kniv-v8-goldens.py ... --variant q8e,int8,fp16 \\
        --out crates/uni-xervo/tests/fixtures/kniv-v8/tiny-v8.1.1/q8e/linux-x86_64

The test picks a set by the architecture and `cpu_class` in its
`provenance.json` (see the fixtures README).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

# Documents with an explicit schema and no settings overrides: prose,
# entity types, a long log, a conversation, attributes and open facts.
CASES = [
    "w-00", "w-typed-00", "w-01", "w-02", "w-03", "w-typed-03", "w-04",
    "w-05", "w-batch-log", "w-open", "w-conversation",
    "p-request-0", "p-request-1", "p-request-2", "p-types-0", "p-types-2",
    "r-attr-0", "r-attr-1", "r-attr-2", "r-attr-3",
    "c-open-0", "c-open-1", "c-open-mixed",
]


def cpu_class() -> str | None:
    """The x86_64 class ONNX Runtime's INT8 kernels run on, or None.

    The same names as `tests/common/cpu_class.rs`: `amx`, `avx512vnni`,
    `avx512`, `avxvnni`, `avx2` or `x86_64`. Read from `/proc/cpuinfo`, so
    only on Linux; None on other architectures, and on x86_64 elsewhere,
    where the golden test then does not compare exactly.
    """
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        print("warning: no /proc/cpuinfo; provenance gets no cpu_class", file=sys.stderr)
        return None
    flags: set[str] = set()
    for line in text.splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break
    if "amx_int8" in flags and "avx512_vnni" in flags:
        return "amx"
    for flag, name in (
        ("avx512_vnni", "avx512vnni"),
        ("avx512bw", "avx512"),
        ("avx_vnni", "avxvnni"),
        ("avx2", "avx2"),
    ):
        if flag in flags:
            return name
    return "x86_64"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kniv", required=True, help="the kniv CLI binary")
    ap.add_argument("--corpus", required=True, help="conformance/corpus/v2.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    corpus = {}
    for line in Path(args.corpus).read_text().splitlines():
        if line.strip():
            doc = json.loads(line)
            corpus[doc["id"]] = doc
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = []
    groups: dict[str, list[dict]] = {}
    for cid in CASES:
        doc = corpus[cid]
        req = doc["request"]
        case = {
            "id": cid,
            "relations": req.get("relations", []),
            "entity_types": req.get("entity_types"),
            "open_facts": bool(req.get("open_facts")),
        }
        if "turns" in doc:
            case["turns"] = doc["turns"]
        else:
            case["text"] = doc["text"]
        cases.append(case)
        key = json.dumps(
            [case["relations"], case["entity_types"], case["open_facts"]], sort_keys=True
        )
        groups.setdefault(key, []).append(case)

    with tempfile.TemporaryDirectory() as tmp:
        for gi, group in enumerate(groups.values()):
            first = group[0]
            rel = Path(tmp, f"relations-{gi}.json")
            rel.write_text(json.dumps(first["relations"]))
            cmd = [
                args.kniv, "analyse",
                "--model", args.model, "--revision", args.revision,
                "--variant", args.variant, "--offsets", "utf8",
                "--values", "--relations", str(rel), "--threads", "1",
            ]
            if first["entity_types"]:
                et = Path(tmp, f"entity-types-{gi}.json")
                et.write_text(json.dumps(first["entity_types"]))
                cmd += ["--entity-types", str(et)]
            if first["open_facts"]:
                cmd.append("--open-facts")
            lines = []
            for c in group:
                line = {"id": c["id"]}
                if "turns" in c:
                    line["turns"] = c["turns"]
                else:
                    line["text"] = c["text"]
                lines.append(json.dumps(line))
            res = subprocess.run(
                cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, check=True
            )
            outputs = [json.loads(l) for l in res.stdout.splitlines() if l.strip()]
            if len(outputs) != len(group):
                sys.exit(f"expected {len(group)} outputs, got {len(outputs)}: {res.stderr}")
            for c, o in zip(group, outputs):
                if "error" in o:
                    sys.exit(f"{c['id']}: {o['error']}")
                # The per-word layer is most of the bytes and is not compared.
                o.pop("tokens", None)
                (out / f"{c['id']}.json").write_text(json.dumps(o, sort_keys=True) + "\n")

    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c, sort_keys=True) + "\n")
    version = subprocess.run(
        [args.kniv, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    prov = {
        "generator": "scripts/gen-kniv-v8-goldens.py",
        "kniv_cli": version,
        "repo": args.model,
        "revision": args.revision,
        "variant": args.variant,
        "platform": f"{sys.platform}-{platform.machine()}",
        "intra_op_threads": 1,
    }
    cls = cpu_class()
    if cls:
        prov["cpu_class"] = cls
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(cases)} cases to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
