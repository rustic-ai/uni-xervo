// SPDX-License-Identifier: Apache-2.0
//! Branch counters, named as the reference's recorder names them
//! (`verifier.scope.all`, `drop_proforms.True`, ...). The chained
//! conformance run compares them with the recording; a binding can ignore
//! them.

use std::collections::BTreeMap;

/// Counts per branch name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counts(pub BTreeMap<String, u64>);

impl Counts {
    /// Counts one pass through `branch`.
    pub fn add(&mut self, branch: impl Into<String>) {
        *self.0.entry(branch.into()).or_insert(0) += 1;
    }

    /// How often `branch` was passed.
    pub fn get(&self, branch: &str) -> u64 {
        self.0.get(branch).copied().unwrap_or(0)
    }

    /// Adds every count of `other`.
    pub fn merge(&mut self, other: &Counts) {
        for (k, v) in &other.0 {
            *self.0.entry(k.clone()).or_insert(0) += v;
        }
    }
}
