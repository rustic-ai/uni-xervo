// SPDX-License-Identifier: Apache-2.0
//! Reads a release directory into what the core needs: the synthesis input
//! for its manifest (v7 and v8.0 releases have no `kniv.json`), and the
//! metadata files the pipeline reads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::{FileEntry, Manifest, OnnxFileInfo, SynthInput, onnx_info, synthesise};
use crate::provider::local_onnx::nlp_v8::vendor::core::{Error, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Release names by encoder, for directories that do not name themselves.
const NAMES: [(&str, &str); 6] = [
    ("jhu-clsp/ettin-encoder-17m", "kniv-v8-tiny-en"),
    ("jhu-clsp/ettin-encoder-32m", "kniv-v8-small-en"),
    ("jhu-clsp/ettin-encoder-68m", "kniv-v8-medium-en"),
    ("answerdotai/ModernBERT-base", "kniv-v8-large-en"),
    ("dmis-lab/UltraBERT-380M", "kniv-v8-xlarge-u-en"),
    ("microsoft/deberta-v3-large", "kniv-v8-xlarge-d-en"),
];

pub(crate) fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Input(format!("{}: {e}", path.display()))
}

pub(crate) fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| io(path, e))
}

pub(crate) fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&read(path)?)
        .map_err(|e| Error::Manifest(format!("{}: {e}", path.display())))
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| io(dir, e))?
        .collect::<std::io::Result<_>>()
        .map_err(|e| io(dir, e))?;
    entries.sort_by_key(std::fs::DirEntry::path);
    for e in entries {
        let p = e.path();
        let name = e.file_name();
        let name = name.to_string_lossy();
        // As `synth_inputs.py`: hidden entries skipped at the top level only,
        // `__pycache__` and `.DS_Store` anywhere.
        let top = dir == root;
        if (top && name.starts_with('.')) || name == "__pycache__" || name == ".DS_Store" {
            continue;
        }
        if p.is_dir() {
            walk(root, &p, out)?;
        } else {
            out.push(p);
        }
    }
    Ok(())
}

fn sha256(path: &Path) -> Result<String> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 22];
    loop {
        let n = f.read(&mut buf).map_err(|e| io(path, e))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn rel(root: &Path, p: &Path) -> String {
    p.strip_prefix(root)
        .unwrap_or(p)
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// The `__version__` of the release's bundled `kniv_v8`, if any.
fn bundled_version(root: &Path) -> Option<String> {
    let text = std::fs::read_to_string(root.join("kniv_v8/__init__.py")).ok()?;
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("__version__"))?;
    let v = line
        .split('=')
        .nth(1)?
        .trim()
        .trim_matches(|c| c == '"' || c == '\'');
    Some(v.to_string())
}

/// The manifest of the release at `root`: its `kniv.json` (v8.1 and later),
/// checked against this runtime, else synthesised from the v7 / v8.0
/// metadata files. `verify`: every file present is hashed and must match.
pub fn manifest(root: &Path, name: Option<&str>, verify: bool) -> Result<Manifest> {
    let path = root.join("kniv.json");
    if !path.exists() {
        return synthesise(&synth_input(root, name, verify)?);
    }
    let m = crate::provider::local_onnx::nlp_v8::vendor::core::model::parse_manifest(&read(&path)?)
        .map_err(|e| Error::Manifest(format!("{}: {e}", path.display())))?;
    if verify {
        for (f, e) in &m.files {
            let p = root.join(f);
            if !p.exists() {
                continue;
            }
            if let Some(want) = &e.sha256
                && sha256(&p)? != *want
            {
                return Err(Error::Manifest(format!(
                    "{f}: SHA-256 does not match kniv.json"
                )));
            }
        }
    }
    Ok(m)
}

/// Describes the release at `root` for manifest synthesis. `hash`: compute
/// every file's SHA-256 (slow on the larger tiers; sizes are always read).
pub fn synth_input(root: &Path, name: Option<&str>, hash: bool) -> Result<SynthInput> {
    let mut paths = Vec::new();
    walk(root, root, &mut paths)?;
    let mut files = BTreeMap::new();
    let mut onnx = BTreeMap::new();
    for p in &paths {
        let r = rel(root, p);
        let size = std::fs::metadata(p).map_err(|e| io(p, e))?.len();
        let sha256 = if hash { Some(sha256(p)?) } else { None };
        if r.starts_with("onnx/") && r.ends_with(".onnx") {
            let info: OnnxFileInfo = onnx_info::describe(&read(p)?, "onnx")
                .map_err(|e| Error::Manifest(format!("{r}: {e}")))?;
            onnx.insert(r.clone(), info);
        }
        files.insert(r, FileEntry { size, sha256 });
    }
    let mut onnx_meta = read_json(&root.join("onnx/onnx_meta.json"))?;
    if let Some(m) = onnx_meta.as_object_mut() {
        m.remove("parity_max_abs_diff");
    }
    let cal = root.join("calibration.json");
    let calibration = if cal.exists() {
        read_json(&cal)?
    } else {
        Value::Object(serde_json::Map::new())
    };
    let vp = root.join("onnx/verifier_meta.json");
    let verifier_meta = if vp.exists() {
        let mut v = read_json(&vp)?;
        if let Some(m) = v.as_object_mut() {
            for k in ["trained", "descriptions", "parity"] {
                m.remove(k);
            }
        }
        Some(v)
    } else {
        None
    };
    let encoder = onnx_meta["encoder"].as_str().unwrap_or_default();
    let name = name
        .map(str::to_string)
        .or_else(|| {
            NAMES
                .iter()
                .find(|(e, _)| *e == encoder)
                .map(|(_, n)| (*n).to_string())
        })
        .unwrap_or_else(|| "kniv-local".to_string());
    Ok(SynthInput {
        name,
        version: bundled_version(root).unwrap_or_else(|| "unknown".to_string()),
        onnx_meta,
        calibration,
        verifier_meta,
        files,
        onnx,
    })
}
