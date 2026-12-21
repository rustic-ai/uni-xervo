// SPDX-License-Identifier: Apache-2.0
//! Compatibility rules (design 5.1): what a runtime refuses and what it
//! loads with a warning.

use super::Manifest;

/// This runtime's version.
pub const RUNTIME_VERSION: &str = "0.1.0";

/// Required components and capabilities this runtime implements.
pub const KNOWN_REQUIRED: &[&str] = &["verifier/v3", "type_relabel/1", "route/1", "open_facts/1"];

/// Optional components this runtime implements.
pub const KNOWN_OPTIONAL: &[&str] = &["route/1", "open_facts/1"];

/// Operators outside the default ONNX domain this runtime can run.
pub const KNOWN_OPERATORS: &[&str] = &["com.microsoft.MatMulNBits"];

/// Release major versions this runtime supports, and whether support is best effort.
pub const SUPPORTED_RELEASES: &[(u64, Support)] = &[(7, Support::BestEffort), (8, Support::Full)];

/// How well a release line is supported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Tested by the conformance suite.
    Full,
    /// Loads, untested.
    BestEffort,
}

/// Why a manifest is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ContractError {
    /// A version string is not `major.minor[.patch]`.
    #[error("malformed version `{0}`")]
    MalformedVersion(String),
    /// The contract's major version is not one this runtime reads.
    #[error("contract {found} is not supported (this runtime reads {supported}.x)")]
    UnknownMajor {
        /// Contract in the manifest.
        found: String,
        /// Major this runtime reads.
        supported: u64,
    },
    /// The release needs a newer runtime.
    #[error("the model needs kniv {needs} or later (this is {have})")]
    RuntimeTooOld {
        /// Minimum version from the manifest.
        needs: String,
        /// This runtime.
        have: String,
    },
    /// A required component or capability is unknown to this runtime.
    #[error("required component `{0}` is not supported by this runtime")]
    UnknownRequired(String),
    /// A graph uses an operator this runtime cannot run.
    #[error("graph `{graph}` needs operator `{op}`, which this runtime does not run")]
    UnknownOperator {
        /// Graph name.
        graph: String,
        /// Operator as `domain.Op`.
        op: String,
    },
    /// A graph lists a file the manifest does not describe.
    #[error("graph `{graph}` needs `{file}`, which is not in the file table")]
    MissingFile {
        /// Graph name.
        graph: String,
        /// File path.
        file: String,
    },
    /// A component names a graph that does not exist.
    #[error("component `{component}` names missing graph `{graph}`")]
    MissingGraph {
        /// Component name.
        component: String,
        /// Graph name.
        graph: String,
    },
    /// The release line is outside this runtime's support window.
    #[error("release {version} is outside this runtime's support window")]
    UnsupportedRelease {
        /// Release version.
        version: String,
    },
}

/// Something worth telling the caller about a manifest that still loads.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Warning {
    /// An optional component this runtime does not know; it is skipped.
    UnknownOptional(String),
    /// The contract is a newer minor version; fields this runtime does not know are ignored.
    NewerMinor(String),
    /// The release line is supported on a best-effort basis (untested).
    BestEffort(String),
}

fn parse(v: &str) -> Result<(u64, u64, u64), ContractError> {
    let bad = || ContractError::MalformedVersion(v.to_string());
    let mut it = v.split('.');
    let mut next = |required: bool| -> Result<u64, ContractError> {
        match it.next() {
            Some(x) => x.parse().map_err(|_| bad()),
            None if required => Err(bad()),
            None => Ok(0),
        }
    };
    let out = (next(true)?, next(true)?, next(false)?);
    if it.next().is_some() {
        return Err(bad());
    }
    Ok(out)
}

/// Applies the compatibility rules to `m` for a runtime of version `runtime`.
pub fn check(m: &Manifest, runtime: &str) -> Result<Vec<Warning>, ContractError> {
    let mut warnings = Vec::new();
    let (major, minor, _) = parse(&m.contract)?;
    let (our_major, our_minor, _) = parse(super::CONTRACT_VERSION)?;
    if major != our_major {
        return Err(ContractError::UnknownMajor {
            found: m.contract.clone(),
            supported: our_major,
        });
    }
    if minor > our_minor {
        warnings.push(Warning::NewerMinor(m.contract.clone()));
    }
    if parse(&m.runtime.min_version)? > parse(runtime)? {
        return Err(ContractError::RuntimeTooOld {
            needs: m.runtime.min_version.clone(),
            have: runtime.to_string(),
        });
    }
    let (release_major, _, _) = parse(&m.model.version)?;
    match SUPPORTED_RELEASES.iter().find(|(v, _)| *v == release_major) {
        None => {
            return Err(ContractError::UnsupportedRelease {
                version: m.model.version.clone(),
            });
        }
        Some((_, Support::BestEffort)) => {
            warnings.push(Warning::BestEffort(m.model.version.clone()))
        }
        Some((_, Support::Full)) => {}
    }
    for r in &m.requires {
        if !KNOWN_REQUIRED.contains(&r.as_str()) {
            return Err(ContractError::UnknownRequired(r.clone()));
        }
    }
    for o in &m.optional {
        if !KNOWN_OPTIONAL.contains(&o.as_str()) {
            warnings.push(Warning::UnknownOptional(o.clone()));
        }
    }
    for (name, g) in &m.graphs {
        for op in &g.operators {
            if !KNOWN_OPERATORS.contains(&op.as_str()) {
                return Err(ContractError::UnknownOperator {
                    graph: name.clone(),
                    op: op.clone(),
                });
            }
        }
        for file in g.files.iter().chain(g.variants.values().flatten()) {
            if !m.files.contains_key(file) {
                return Err(ContractError::MissingFile {
                    graph: name.clone(),
                    file: file.clone(),
                });
            }
        }
    }
    let c = &m.components;
    let named = [
        c.verifier.as_ref().map(|v| ("verifier", v.graph.as_str())),
        c.type_relabel
            .as_ref()
            .map(|t| ("type_relabel", t.graph.as_str())),
        c.route.as_ref().map(|r| ("route", r.label.as_str())),
        c.route.as_ref().map(|r| ("route", r.marker.as_str())),
        c.route.as_ref().map(|r| ("route", r.attr.as_str())),
    ];
    for (component, graph) in named.into_iter().flatten() {
        // a split relation graph (v8.1) is named by its fused name
        let split = crate::provider::local_onnx::nlp_v8::vendor::core::v81::split(graph)
            .is_some_and(|(a, b)| m.graphs.contains_key(a) && m.graphs.contains_key(b));
        if !m.graphs.contains_key(graph) && !split {
            return Err(ContractError::MissingGraph {
                component: component.into(),
                graph: graph.into(),
            });
        }
    }
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn versions() {
        assert_eq!(parse("2.0").unwrap(), (2, 0, 0));
        assert_eq!(parse("8.0.1").unwrap(), (8, 0, 1));
        assert!(parse("2").is_err());
        assert!(parse("2.x").is_err());
        assert!(parse("1.2.3.4").is_err());
    }
}
