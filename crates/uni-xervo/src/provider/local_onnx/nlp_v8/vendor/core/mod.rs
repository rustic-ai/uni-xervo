// SPDX-License-Identifier: Apache-2.0
//! The kniv pipeline core.
//!
//! `kniv-core` turns text into windows, plans which model graphs to run,
//! decodes their outputs and assembles the output schema. It is a port of the
//! Python reference runtime (`kniv_v8`) and is checked against it stage by
//! stage by the conformance suite.
//!
//! The crate is pure:
//! - it does no I/O, starts no threads and reads no clock (enforced by this
//!   crate's `clippy.toml`);
//! - graphs run through a [`Backend`] supplied by the binding;
//! - it builds for `wasm32-unknown-unknown`.
//!
//! The orchestration is written as `async fn`s over a [`pipeline::Graphs`]
//! handle and stepped by hand with [`pipeline::Driver`]: native bindings run a
//! synchronous loop ([`pipeline::run_sync`]), the browser awaits each batch of
//! graph calls in JavaScript. No async runtime is involved.


pub mod backend;
pub mod batch;
pub mod error;
pub mod pipeline;
pub mod tensor;

// Ports of the reference runtime, one module per stage (design section 7).
pub mod assemble;
pub mod coref;
pub mod counts;
pub mod entities;
pub mod ling;
pub mod manifest;
pub mod merge;
pub mod model;
pub mod npy;
pub mod open_facts;
pub mod output;
pub mod pack;
pub mod plan;
pub mod pystr;
pub mod relations;
pub mod schema;
pub mod settings;
pub mod text;
pub mod tok;
pub mod v81;
pub mod values;
pub mod verifier;
pub mod window;

pub use backend::Backend;
pub use error::{Error, Result};
pub use tensor::{DType, NamedTensors, Tensor, TensorData};
