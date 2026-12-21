// SPDX-License-Identifier: Apache-2.0
//! Which graphs a request needs, and which steps run.
//!
//! Port of the branches of `Kniv.analyse`, `Kniv.window` and
//! `Kniv.relations` that depend on the request and the settings only. Some
//! calls also depend on the window (`coref_spans` runs only when there are
//! chains, `srl_roles` only with predicates, `span` only with candidates);
//! the plan lists every graph a request may call, so a binding can load
//! them before the first window and skip the rest.

use std::collections::BTreeSet;

use crate::provider::local_onnx::nlp_v8::vendor::core::manifest::VerifierScope;
use crate::provider::local_onnx::nlp_v8::vendor::core::settings::Settings;

/// What a request asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Request {
    /// Linguistic layers in the output (`analyse`; `extract` sets false).
    pub linguistic: bool,
    /// Schema-free facts.
    pub open_facts: bool,
    /// The request names at least one relation.
    pub relations: bool,
    /// The request names entity types (else the default entity head).
    pub entity_types: bool,
    /// Input as speaker turns.
    pub conversation: bool,
}

/// The steps and graphs of one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The linguistic layers are decoded (asked for, or open facts need them).
    pub decode_linguistic: bool,
    /// Relations neither trained for the verifier nor with an offset of
    /// their own may go to the route. Whether they do is decided per window:
    /// under `scope` `conversation` a window with named speakers sends every
    /// relation to the verifier, one without them does not.
    pub route: bool,
    /// Every graph the request may call.
    pub graphs: BTreeSet<String>,
}

/// The plan of `req` under settings `s`.
pub fn plan(s: &Settings, req: &Request) -> Plan {
    let mut g: BTreeSet<String> = BTreeSet::new();
    let mut add = |n: &str| {
        g.insert(n.to_string());
    };
    // `plain` and `coref` run on every window, whatever was asked
    add("plain");
    add("coref_spans");
    let decode_linguistic = req.linguistic || req.open_facts;
    if decode_linguistic {
        add("dep_rel");
        add("srl_roles");
    }
    if req.entity_types {
        add(&s.type_graph);
        add("span");
        if let Some(r) = &s.relabel_graph {
            add(r);
        }
    }
    let ver = s.verifier();
    let route = req.relations
        && s.route.is_some()
        // `conversation` too: turns whose speakers are all unnamed leave a
        // window without participants, and such a window can route
        && ver.is_some_and(|v| v.scope != VerifierScope::All);
    if req.relations {
        add("label");
        add("marker");
        add("attr");
        if ver.is_some() {
            add("verifier");
        }
    }
    if route {
        add("route_label");
        add("route_marker");
        add("route_attr");
    }
    if req.open_facts {
        // nearest relations through the label encoder; the verifier filters
        add("label");
        if ver.is_some() {
            add("verifier");
        }
    }
    Plan {
        decode_linguistic,
        route,
        graphs: g,
    }
}
