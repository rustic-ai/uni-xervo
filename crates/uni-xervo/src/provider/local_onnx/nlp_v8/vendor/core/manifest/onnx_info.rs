// SPDX-License-Identifier: Apache-2.0
//! Describes an ONNX file from its bytes, for manifest synthesis: the opset
//! of the default domain, operators outside it, external-data files and the
//! typed inputs and outputs. The same fields as `conformance/tools/synth_inputs.py`
//! reads with the `onnx` package, from a minimal protobuf reader (no schema,
//! no allocation of initializer data). No I/O: the binding passes the bytes.

use std::collections::BTreeSet;

use super::synth::OnnxFileInfo;
use super::{Dim, ElementType, TensorSpec};
use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};

/// One protobuf field: number and payload.
#[derive(Debug, Clone, Copy)]
enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

fn bad(what: &str) -> Error {
    Error::Manifest(format!("onnx: malformed protobuf ({what})"))
}

fn varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut x = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*pos).ok_or_else(|| bad("truncated varint"))?;
        *pos += 1;
        x |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(x);
        }
    }
    Err(bad("varint too long"))
}

/// Iterates the fields of one message.
fn fields(b: &[u8]) -> impl Iterator<Item = Result<(u32, Field<'_>)>> {
    let mut pos = 0usize;
    let mut failed = false;
    std::iter::from_fn(move || {
        if failed || pos >= b.len() {
            return None;
        }
        let r = (|| {
            let key = varint(b, &mut pos)?;
            let num = u32::try_from(key >> 3).map_err(|_| bad("field number"))?;
            let f = match key & 7 {
                0 => Field::Varint(varint(b, &mut pos)?),
                1 => {
                    pos = pos
                        .checked_add(8)
                        .filter(|&p| p <= b.len())
                        .ok_or_else(|| bad("fixed64"))?;
                    Field::Fixed
                }
                2 => {
                    let n = usize::try_from(varint(b, &mut pos)?).map_err(|_| bad("length"))?;
                    let end = pos
                        .checked_add(n)
                        .filter(|&e| e <= b.len())
                        .ok_or_else(|| bad("length"))?;
                    let s = &b[pos..end];
                    pos = end;
                    Field::Bytes(s)
                }
                5 => {
                    pos = pos
                        .checked_add(4)
                        .filter(|&p| p <= b.len())
                        .ok_or_else(|| bad("fixed32"))?;
                    Field::Fixed
                }
                _ => return Err(bad("wire type")),
            };
            Ok((num, f))
        })();
        failed = r.is_err();
        Some(r)
    })
}

fn text(b: &[u8]) -> Result<String> {
    String::from_utf8(b.to_vec()).map_err(|_| bad("string"))
}

fn dtype(code: u64) -> Option<ElementType> {
    Some(match code {
        1 => ElementType::Float32,
        10 => ElementType::Float16,
        7 => ElementType::Int64,
        6 => ElementType::Int32,
        9 => ElementType::Bool,
        _ => return None,
    })
}

/// ValueInfoProto -> TensorSpec.
fn value_info(b: &[u8]) -> Result<TensorSpec> {
    let mut spec = TensorSpec {
        name: String::new(),
        dtype: None,
        shape: Vec::new(),
    };
    for f in fields(b) {
        match f? {
            (1, Field::Bytes(s)) => spec.name = text(s)?,
            (2, Field::Bytes(ty)) => {
                for f in fields(ty) {
                    // TypeProto.tensor_type
                    if let (1, Field::Bytes(tt)) = f? {
                        for f in fields(tt) {
                            match f? {
                                (1, Field::Varint(c)) => spec.dtype = dtype(c),
                                (2, Field::Bytes(shape)) => {
                                    for f in fields(shape) {
                                        if let (1, Field::Bytes(dim)) = f? {
                                            let mut d = Dim::Symbol(String::new());
                                            for f in fields(dim) {
                                                match f? {
                                                    (1, Field::Varint(v)) => d = Dim::Fixed(v),
                                                    (2, Field::Bytes(p)) => {
                                                        d = Dim::Symbol(text(p)?)
                                                    }
                                                    _ => {}
                                                }
                                            }
                                            spec.shape.push(d);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(spec)
}

/// TensorProto: (name, every external location it names). The locations
/// count when any `data_location` field says EXTERNAL (protobuf keeps the
/// last, so this over-reports, never under-reports).
fn tensor(b: &[u8]) -> Result<(String, Vec<String>)> {
    let (mut name, mut external, mut locs) = (String::new(), false, Vec::new());
    for f in fields(b) {
        match f? {
            (8, Field::Bytes(s)) => name = text(s)?,
            (14, Field::Varint(1)) => external = true,
            (13, Field::Bytes(kv)) => {
                let (mut k, mut v) = (String::new(), String::new());
                for f in fields(kv) {
                    match f? {
                        (1, Field::Bytes(s)) => k = text(s)?,
                        (2, Field::Bytes(s)) => v = text(s)?,
                        _ => {}
                    }
                }
                if k == "location" {
                    locs.push(v);
                }
            }
            _ => {}
        }
    }
    Ok((name, if external { locs } else { Vec::new() }))
}

/// TensorProto: (name, external location if any).
fn initializer(b: &[u8]) -> Result<(String, Option<String>)> {
    let (name, mut locs) = tensor(b)?;
    Ok((name, locs.pop()))
}

/// Refuses a second occurrence of a singular embedded message: protobuf
/// merges the occurrences, so a reader that keeps one would miss content
/// the runtime sees.
fn once<'a>(slot: &mut Option<&'a [u8]>, b: &'a [u8], what: &str) -> Result<()> {
    if slot.replace(b).is_some() {
        return Err(Error::Manifest(format!(
            "onnx: `{what}` appears more than once"
        )));
    }
    Ok(())
}

/// Joins `dir` (the graph's directory, relative to the release root) and a
/// relative location, resolving `..` as `Path::relative_to` would.
fn join(dir: &str, loc: &str) -> String {
    let mut parts: Vec<&str> = dir
        .split('/')
        .filter(|p| !p.is_empty() && *p != ".")
        .collect();
    for p in loc.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

/// Describes the ONNX model in `bytes`; `dir` is the directory of the file
/// relative to the release root (`onnx`), for external-data paths.
pub fn describe(bytes: &[u8], dir: &str) -> Result<OnnxFileInfo> {
    let mut opset = 0u32;
    let mut graph = None;
    for f in fields(bytes) {
        match f? {
            (8, Field::Bytes(o)) => {
                let (mut domain, mut version) = (String::new(), 0u64);
                for f in fields(o) {
                    match f? {
                        (1, Field::Bytes(s)) => domain = text(s)?,
                        (2, Field::Varint(v)) => version = v,
                        _ => {}
                    }
                }
                if domain.is_empty() || domain == "ai.onnx" {
                    opset = u32::try_from(version).map_err(|_| bad("opset"))?;
                }
            }
            (7, Field::Bytes(g)) => once(&mut graph, g, "ModelProto.graph")?,
            _ => {}
        }
    }
    let g = graph.ok_or_else(|| Error::Manifest("onnx: no graph".into()))?;
    let (mut ops, mut ext, mut inits) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    for f in fields(g) {
        match f? {
            (1, Field::Bytes(node)) => {
                let (mut op, mut domain) = (String::new(), String::new());
                for f in fields(node) {
                    match f? {
                        (4, Field::Bytes(s)) => op = text(s)?,
                        (7, Field::Bytes(s)) => domain = text(s)?,
                        _ => {}
                    }
                }
                if !domain.is_empty() && domain != "ai.onnx" {
                    ops.insert(format!("{domain}.{op}"));
                }
            }
            (5, Field::Bytes(t)) => {
                let (name, loc) = initializer(t)?;
                if let Some(loc) = loc {
                    ext.insert(join(dir, &loc));
                }
                inits.insert(name);
            }
            (11, Field::Bytes(v)) => inputs.push(value_info(v)?),
            (12, Field::Bytes(v)) => outputs.push(value_info(v)?),
            _ => {}
        }
    }
    inputs.retain(|i| !inits.contains(&i.name));
    Ok(OnnxFileInfo {
        opset,
        operators: ops.into_iter().collect(),
        external: ext.into_iter().collect(),
        inputs,
        outputs,
    })
}

/// What a domain pack's graph is checked against before it loads: every
/// operator outside the default domain, in subgraphs too; the number of
/// model-local functions; every external-data location as written (not
/// resolved, so a `..` stays visible), from initializers, sparse
/// initializers and tensor and sparse-tensor attributes at any depth; and
/// the typed inputs and outputs. A singular embedded message that appears
/// more than once (the top-level graph, an attribute's `t`, `g` or
/// `sparse_tensor`, a sparse tensor's `values` or `indices`) is refused:
/// protobuf merges such occurrences, so checking them one at a time could
/// miss what the runtime sees.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Scan {
    /// Operators outside the default domain, as `domain.Op`.
    pub operators: BTreeSet<String>,
    /// Model-local functions.
    pub functions: usize,
    /// External-data locations, as written in the file.
    pub external: BTreeSet<String>,
    /// Inputs in graph order (initializers excluded).
    pub inputs: Vec<TensorSpec>,
    /// Outputs in graph order.
    pub outputs: Vec<TensorSpec>,
}

const MAX_DEPTH: usize = 32;

fn scan_tensor(t: &[u8], s: &mut Scan) -> Result<()> {
    s.external.extend(tensor(t)?.1);
    Ok(())
}

/// SparseTensorProto: its `values` (1) and `indices` (2) tensors, each
/// singular.
fn scan_sparse(sparse: &[u8], s: &mut Scan) -> Result<()> {
    let (mut values, mut indices) = (None, None);
    for f in fields(sparse) {
        match f? {
            (1, Field::Bytes(t)) => once(&mut values, t, "SparseTensorProto.values")?,
            (2, Field::Bytes(t)) => once(&mut indices, t, "SparseTensorProto.indices")?,
            _ => {}
        }
    }
    for t in values.into_iter().chain(indices) {
        scan_tensor(t, s)?;
    }
    Ok(())
}

/// AttributeProto: tensors (`t` 5, `tensors` 10), sparse tensors
/// (`sparse_tensor` 22, `sparse_tensors` 23) and subgraphs (`g` 6,
/// `graphs` 11). The singular ones may appear once.
fn scan_attribute(attr: &[u8], s: &mut Scan, depth: usize) -> Result<()> {
    let (mut t1, mut g1, mut st1) = (None, None, None);
    for f in fields(attr) {
        match f? {
            (5, Field::Bytes(t)) => once(&mut t1, t, "AttributeProto.t")?,
            (6, Field::Bytes(g)) => once(&mut g1, g, "AttributeProto.g")?,
            (22, Field::Bytes(t)) => once(&mut st1, t, "AttributeProto.sparse_tensor")?,
            (10, Field::Bytes(t)) => scan_tensor(t, s)?,
            (11, Field::Bytes(g)) => scan_graph(g, s, depth + 1, false)?,
            (23, Field::Bytes(t)) => scan_sparse(t, s)?,
            _ => {}
        }
    }
    if let Some(t) = t1 {
        scan_tensor(t, s)?;
    }
    if let Some(g) = g1 {
        scan_graph(g, s, depth + 1, false)?;
    }
    if let Some(t) = st1 {
        scan_sparse(t, s)?;
    }
    Ok(())
}

fn scan_graph(g: &[u8], s: &mut Scan, depth: usize, top: bool) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(bad("subgraphs nested too deep"));
    }
    let mut inits = BTreeSet::new();
    for f in fields(g) {
        match f? {
            (1, Field::Bytes(node)) => {
                let (mut op, mut domain) = (String::new(), String::new());
                for f in fields(node) {
                    match f? {
                        (4, Field::Bytes(x)) => op = text(x)?,
                        (7, Field::Bytes(x)) => domain = text(x)?,
                        (5, Field::Bytes(attr)) => scan_attribute(attr, s, depth)?,
                        _ => {}
                    }
                }
                if !domain.is_empty() && domain != "ai.onnx" {
                    s.operators.insert(format!("{domain}.{op}"));
                }
            }
            (5, Field::Bytes(t)) => {
                scan_tensor(t, s)?;
                if top {
                    inits.insert(initializer(t)?.0);
                }
            }
            (15, Field::Bytes(sparse)) => scan_sparse(sparse, s)?,
            (11, Field::Bytes(v)) if top => s.inputs.push(value_info(v)?),
            (12, Field::Bytes(v)) if top => s.outputs.push(value_info(v)?),
            _ => {}
        }
    }
    if top {
        s.inputs.retain(|i| !inits.contains(&i.name));
    }
    Ok(())
}

/// Scans the ONNX model in `bytes` for the pack checks ([`Scan`]).
pub fn scan(bytes: &[u8]) -> Result<Scan> {
    let mut s = Scan::default();
    let mut graph = None;
    for f in fields(bytes) {
        match f? {
            (7, Field::Bytes(g)) => once(&mut graph, g, "ModelProto.graph")?,
            (25, Field::Bytes(_)) => s.functions += 1,
            _ => {}
        }
    }
    scan_graph(
        graph.ok_or_else(|| Error::Manifest("onnx: no graph".into()))?,
        &mut s,
        0,
        true,
    )?;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(num: u32, wire: u64) -> Vec<u8> {
        enc(u64::from(num) << 3 | wire)
    }
    fn enc(mut x: u64) -> Vec<u8> {
        let mut v = Vec::new();
        loop {
            let b = (x & 0x7f) as u8;
            x >>= 7;
            if x == 0 {
                v.push(b);
                return v;
            }
            v.push(b | 0x80);
        }
    }
    fn bytes(num: u32, b: &[u8]) -> Vec<u8> {
        [key(num, 2), enc(b.len() as u64), b.to_vec()].concat()
    }
    fn var(num: u32, x: u64) -> Vec<u8> {
        [key(num, 0), enc(x)].concat()
    }

    #[test]
    fn reads_a_small_model() {
        let dim = |d: Vec<u8>| bytes(1, &d);
        let shape = bytes(2, &[dim(bytes(2, b"B")), dim(var(1, 768))].concat());
        let tensor = bytes(1, &[var(1, 1), shape].concat());
        let vi = |n: &[u8]| bytes(11, &[bytes(1, n), bytes(2, &tensor)].concat());
        let ext_init = bytes(
            5,
            &[
                bytes(8, b"w"),
                bytes(
                    13,
                    &[bytes(1, b"location"), bytes(2, b"../shared/plain.data")].concat(),
                ),
                var(14, 1),
            ]
            .concat(),
        );
        let node = bytes(
            1,
            &[bytes(4, b"MatMulNBits"), bytes(7, b"com.microsoft")].concat(),
        );
        let node2 = bytes(1, &bytes(4, b"Add"));
        let out = bytes(12, &[bytes(1, b"y"), bytes(2, &tensor)].concat());
        let graph = bytes(
            7,
            &[node, node2, ext_init, vi(b"x"), vi(b"w"), out].concat(),
        );
        let opset = bytes(8, &[bytes(1, b""), var(2, 17)].concat());
        let model = [var(1, 9), opset, graph].concat();
        let info = describe(&model, "onnx").unwrap();
        assert_eq!(info.opset, 17);
        assert_eq!(info.operators, vec!["com.microsoft.MatMulNBits"]);
        assert_eq!(info.external, vec!["shared/plain.data"]);
        assert_eq!(info.inputs.len(), 1);
        assert_eq!(info.inputs[0].name, "x");
        assert_eq!(info.inputs[0].dtype, Some(ElementType::Float32));
        assert_eq!(
            info.inputs[0].shape,
            vec![Dim::Symbol("B".into()), Dim::Fixed(768)]
        );
        assert_eq!(info.outputs[0].name, "y");
    }

    fn ext_tensor(loc: &[u8]) -> Vec<u8> {
        [
            bytes(8, b"w"),
            bytes(13, &[bytes(1, b"location"), bytes(2, loc)].concat()),
            var(14, 1),
        ]
        .concat()
    }

    #[test]
    fn a_split_graph_is_refused() {
        let g1 = bytes(7, &bytes(1, &bytes(4, b"Add")));
        let g2 = bytes(7, &bytes(5, &ext_tensor(b"../x.data")));
        let model = [g1, g2].concat();
        let e = scan(&model).unwrap_err().to_string();
        assert!(e.contains("more than once"), "{e}");
        assert!(describe(&model, "onnx").is_err());
    }

    #[test]
    fn a_split_attribute_tensor_is_refused() {
        // `t` in two pieces: the flag in one, the location in the other
        let attr = [
            bytes(5, &var(14, 1)),
            bytes(
                5,
                &bytes(13, &[bytes(1, b"location"), bytes(2, b"x")].concat()),
            ),
        ]
        .concat();
        let model = bytes(7, &bytes(1, &bytes(5, &attr)));
        assert!(scan(&model).is_err());
    }

    #[test]
    fn sparse_tensor_attributes_are_scanned() {
        let sparse = |loc: &[u8]| {
            [
                bytes(1, &ext_tensor(loc)),
                bytes(2, &ext_tensor(b"idx.data")),
            ]
            .concat()
        };
        let attr = [
            bytes(22, &sparse(b"../a.data")),
            bytes(23, &sparse(b"../b.data")),
        ]
        .concat();
        let model = bytes(7, &bytes(1, &bytes(5, &attr)));
        let s = scan(&model).unwrap();
        let want: BTreeSet<String> = ["../a.data", "../b.data", "idx.data"]
            .iter()
            .map(|x| (*x).to_string())
            .collect();
        assert_eq!(s.external, want);
        // a sparse tensor's `values` twice is refused
        let twice = bytes(
            22,
            &[bytes(1, &ext_tensor(b"a")), bytes(1, &ext_tensor(b"b"))].concat(),
        );
        assert!(scan(&bytes(7, &bytes(1, &bytes(5, &twice)))).is_err());
    }

    #[test]
    fn truncated_input_is_an_error() {
        assert!(describe(&[0x3a, 0x05, 0x01], "onnx").is_err());
    }
}
