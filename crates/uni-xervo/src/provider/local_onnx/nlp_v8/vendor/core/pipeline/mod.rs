// SPDX-License-Identifier: Apache-2.0
//! Stepping the orchestration by hand.
//!
//! The number and order of graph calls depend on the input (optional
//! linguistic graphs, the route, verifier passes, label chunks), so the
//! orchestration is written as ordinary `async fn`s that `await`
//! [`Graphs::run`]. [`Driver`] polls that future with a no-op waker:
//!
//! - every `Graphs::run` that is not yet answered shows up in
//!   [`Step::Pending`], so independent calls issued together arrive together;
//! - the caller runs them however it likes (a native backend, a JavaScript
//!   `await`, a recording) and hands each result back with [`Driver::resume`];
//! - polling again continues the orchestration until [`Step::Done`].
//!
//! No executor, no threads, and the same code runs natively and in wasm32.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use crate::provider::local_onnx::nlp_v8::vendor::core::backend::Backend;
use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};
use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::NamedTensors;

pub mod run;

/// Identifies one graph call within a pipeline run, in issue order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallId(pub u64);

/// A graph call the pipeline is waiting on.
#[derive(Debug, Clone)]
pub struct GraphCall {
    /// Issue order; results are matched back by this id.
    pub id: CallId,
    /// Graph name, as in the manifest.
    pub graph: String,
    /// Inputs by name.
    pub inputs: NamedTensors,
}

/// What a poll of the pipeline produced.
#[derive(Debug)]
pub enum Step<T> {
    /// Graph calls to run before polling again.
    Pending(Vec<GraphCall>),
    /// The pipeline finished.
    Done(Result<T>),
}

#[derive(Debug, Default)]
struct Calls {
    next_id: u64,
    /// Issued but not yet handed to the caller.
    issued: Vec<GraphCall>,
    /// Handed to the caller, waiting for a result.
    waiting: BTreeSet<CallId>,
    /// Results not yet taken by their future.
    results: BTreeMap<CallId, Result<NamedTensors>>,
}

/// Handle the orchestration uses to run graphs. Cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct Graphs {
    calls: Rc<RefCell<Calls>>,
}

impl Graphs {
    /// Runs a graph. The returned future resolves once the driver's caller
    /// supplies the result.
    pub fn run(&self, graph: impl Into<String>, inputs: NamedTensors) -> GraphFuture {
        GraphFuture {
            calls: Rc::clone(&self.calls),
            request: Some((graph.into(), inputs)),
            id: None,
        }
    }
}

/// Future returned by [`Graphs::run`].
#[derive(Debug)]
#[must_use = "a graph call does nothing unless awaited"]
pub struct GraphFuture {
    calls: Rc<RefCell<Calls>>,
    request: Option<(String, NamedTensors)>,
    id: Option<CallId>,
}

impl Future for GraphFuture {
    type Output = Result<NamedTensors>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let mut calls = this.calls.borrow_mut();
        match this.id {
            None => {
                let (graph, inputs) = this.request.take().ok_or(Error::Stalled)?;
                let id = CallId(calls.next_id);
                calls.next_id += 1;
                calls.issued.push(GraphCall { id, graph, inputs });
                this.id = Some(id);
                Poll::Pending
            }
            Some(id) => match calls.results.remove(&id) {
                Some(result) => Poll::Ready(result),
                None => Poll::Pending,
            },
        }
    }
}

/// Awaits several futures together, so every graph call they issue reaches
/// the caller in the same [`Step::Pending`]. Results keep the input order.
pub async fn join_all<F: Future + Unpin>(futures: Vec<F>) -> Vec<F::Output> {
    JoinAll {
        futures: futures.into_iter().map(Some).collect(),
        done: Vec::new(),
    }
    .await
}

struct JoinAll<F: Future> {
    futures: Vec<Option<F>>,
    done: Vec<Option<F::Output>>,
}

// Outputs are stored by value and never pinned; the futures are Unpin.
impl<F: Future + Unpin> Unpin for JoinAll<F> {}

impl<F: Future + Unpin> Future for JoinAll<F> {
    type Output = Vec<F::Output>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        if this.done.is_empty() {
            this.done = (0..this.futures.len()).map(|_| None).collect();
        }
        let mut pending = false;
        for (slot, out) in this.futures.iter_mut().zip(this.done.iter_mut()) {
            if let Some(f) = slot {
                match Pin::new(f).poll(cx) {
                    Poll::Ready(v) => {
                        *out = Some(v);
                        *slot = None;
                    }
                    Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            Poll::Pending
        } else {
            Poll::Ready(
                this.done
                    .iter_mut()
                    .map(|o| o.take().expect("joined output"))
                    .collect(),
            )
        }
    }
}

/// Steps an orchestration future by hand.
///
/// A driver is single-threaded (it is not `Send`); run one per request.
pub struct Driver<'a, T> {
    graphs: Graphs,
    future: Option<Pin<Box<dyn Future<Output = Result<T>> + 'a>>>,
}

impl<T> std::fmt::Debug for Driver<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Driver")
            .field("finished", &self.future.is_none())
            .finish_non_exhaustive()
    }
}

impl<'a, T> Driver<'a, T> {
    /// Starts an orchestration. `start` receives the [`Graphs`] handle and
    /// returns the future to step.
    pub fn new<F, Fut>(start: F) -> Self
    where
        F: FnOnce(Graphs) -> Fut,
        Fut: Future<Output = Result<T>> + 'a,
    {
        let graphs = Graphs::default();
        let future = Box::pin(start(graphs.clone()));
        Self {
            graphs,
            future: Some(future),
        }
    }

    /// Advances the orchestration as far as it can go without new results.
    pub fn poll(&mut self) -> Step<T> {
        let Some(future) = self.future.as_mut() else {
            return Step::Done(Err(Error::Finished));
        };
        let mut cx = Context::from_waker(Waker::noop());
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => {
                self.future = None;
                Step::Done(output)
            }
            Poll::Pending => {
                let mut calls = self.graphs.calls.borrow_mut();
                let issued = std::mem::take(&mut calls.issued);
                for call in &issued {
                    calls.waiting.insert(call.id);
                }
                if issued.is_empty() && calls.waiting.is_empty() {
                    drop(calls);
                    self.future = None;
                    return Step::Done(Err(Error::Stalled));
                }
                Step::Pending(issued)
            }
        }
    }

    /// Supplies the result of a graph call returned by [`Driver::poll`].
    pub fn resume(&mut self, id: CallId, result: Result<NamedTensors>) -> Result<()> {
        let mut calls = self.graphs.calls.borrow_mut();
        if !calls.waiting.remove(&id) {
            return Err(Error::UnknownCall(id));
        }
        calls.results.insert(id, result);
        Ok(())
    }
}

/// Runs an orchestration to completion on a synchronous backend.
pub fn run_sync<T>(driver: Driver<'_, T>, backend: &dyn Backend) -> Result<T> {
    run_sync_with(driver, backend, None)
}

/// [`run_sync`], packing the calls pending together into batched calls
/// where `batcher` says ([`crate::provider::local_onnx::nlp_v8::vendor::core::batch`]).
pub fn run_sync_with<T>(
    driver: Driver<'_, T>,
    backend: &dyn Backend,
    batcher: Option<&crate::provider::local_onnx::nlp_v8::vendor::core::batch::Batcher>,
) -> Result<T> {
    let mut stepper = Stepper::new(driver, batcher.cloned());
    loop {
        match stepper.poll() {
            Ask::Done(output) => return output,
            Ask::Need(runs) => {
                let batch: Vec<(&str, &NamedTensors)> =
                    runs.iter().map(|r| (r.graph.as_str(), &r.inputs)).collect();
                for (r, result) in runs.iter().zip(backend.run_many(&batch)) {
                    stepper.supply(r.slot, result)?;
                }
            }
        }
    }
}

/// One call a [`Stepper`] asks its host to run: a slot to answer, the
/// graph, and its inputs (a batched call where the batcher packed several).
#[derive(Debug, Clone)]
pub struct Run {
    /// The slot to answer with [`Stepper::supply`].
    pub slot: usize,
    /// Graph name.
    pub graph: String,
    /// Inputs.
    pub inputs: NamedTensors,
}

/// What a [`Stepper`] needs next.
#[derive(Debug)]
pub enum Ask<T> {
    /// Graph calls to run; supply every slot, in any order, then poll.
    Need(Vec<Run>),
    /// The orchestration has finished.
    Done(Result<T>),
}

struct Frontier {
    calls: Vec<GraphCall>,
    packed: Option<crate::provider::local_onnx::nlp_v8::vendor::core::batch::Packed>,
    outs: Vec<Option<Result<NamedTensors>>>,
}

/// A [`Driver`] for hosts that answer graph calls later (JavaScript): the
/// calls pending together are packed by the batcher as [`run_sync_with`]
/// packs them, the host runs them and supplies each result, and the next
/// poll resumes the orchestration.
pub struct Stepper<'a, T> {
    driver: Driver<'a, T>,
    batcher: Option<crate::provider::local_onnx::nlp_v8::vendor::core::batch::Batcher>,
    frontier: Option<Frontier>,
}

impl<T> std::fmt::Debug for Stepper<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stepper")
            .field("driver", &self.driver)
            .field("waiting", &self.frontier.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a, T> Stepper<'a, T> {
    /// Steps `driver`, batching with `batcher` where given.
    pub fn new(driver: Driver<'a, T>, batcher: Option<crate::provider::local_onnx::nlp_v8::vendor::core::batch::Batcher>) -> Self {
        Self {
            driver,
            batcher,
            frontier: None,
        }
    }

    /// Resumes the orchestration with the supplied results (all slots of
    /// the last [`Ask::Need`] must be filled) and returns what it needs
    /// next.
    pub fn poll(&mut self) -> Ask<T> {
        if let Some(f) = self.frontier.take() {
            if f.outs.iter().any(Option::is_none) {
                let missing = f.outs.iter().filter(|o| o.is_none()).count();
                self.frontier = Some(f);
                return Ask::Done(Err(Error::Input(format!(
                    "{missing} graph calls were not supplied"
                ))));
            }
            let results: Vec<Result<NamedTensors>> = match f.packed {
                Some(p) => {
                    let calls: Vec<(&str, &NamedTensors)> = f
                        .calls
                        .iter()
                        .map(|c| (c.graph.as_str(), &c.inputs))
                        .collect();
                    p.finish(&calls, f.outs)
                }
                None => f
                    .outs
                    .into_iter()
                    .map(|o| o.unwrap_or(Err(Error::Stalled)))
                    .collect(),
            };
            for (call, r) in f.calls.iter().zip(results) {
                if let Err(e) = self.driver.resume(call.id, r) {
                    return Ask::Done(Err(e));
                }
            }
        }
        match self.driver.poll() {
            Step::Done(out) => Ask::Done(out),
            Step::Pending(calls) => {
                let (runs, packed, n) = match &self.batcher {
                    Some(b) => {
                        let view: Vec<(&str, &NamedTensors)> = calls
                            .iter()
                            .map(|c| (c.graph.as_str(), &c.inputs))
                            .collect();
                        let p = b.pack_calls(&view);
                        let runs: Vec<Run> = p
                            .runs(&view)
                            .into_iter()
                            .map(|(slot, g, x)| Run {
                                slot,
                                graph: g.to_string(),
                                inputs: x.clone(),
                            })
                            .collect();
                        let n = p.slots().len();
                        (runs, Some(p), n)
                    }
                    None => (
                        calls
                            .iter()
                            .enumerate()
                            .map(|(slot, c)| Run {
                                slot,
                                graph: c.graph.clone(),
                                inputs: c.inputs.clone(),
                            })
                            .collect(),
                        None,
                        calls.len(),
                    ),
                };
                let mut outs: Vec<Option<Result<NamedTensors>>> = (0..n).map(|_| None).collect();
                // groups that failed to pack never run: their slots are
                // answered by `finish` from the packing error
                if packed.is_some() {
                    let ran: BTreeSet<usize> = runs.iter().map(|r| r.slot).collect();
                    for (k, o) in outs.iter_mut().enumerate() {
                        if !ran.contains(&k) {
                            *o = Some(Err(Error::Stalled));
                        }
                    }
                }
                self.frontier = Some(Frontier {
                    calls,
                    packed,
                    outs,
                });
                Ask::Need(runs)
            }
        }
    }

    /// Supplies the result of the run in `slot`.
    pub fn supply(&mut self, slot: usize, result: Result<NamedTensors>) -> Result<()> {
        let f = self.frontier.as_mut().ok_or(Error::Finished)?;
        match f.outs.get_mut(slot) {
            Some(o @ None) => {
                *o = Some(result);
                Ok(())
            }
            _ => Err(Error::Input(format!("slot {slot} is not waiting"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::provider::local_onnx::nlp_v8::vendor::core::tensor::{Tensor, TensorData};

    fn scalar(x: i64) -> NamedTensors {
        vec![(
            "x".into(),
            Tensor::new(vec![], TensorData::I64(vec![x])).unwrap(),
        )]
    }

    fn value(t: &NamedTensors) -> i64 {
        match t[0].1.data() {
            TensorData::I64(v) => v[0],
            other => panic!("unexpected {other:?}"),
        }
    }

    /// Doubles its input and records the order of calls.
    #[derive(Debug, Default)]
    struct Doubler {
        log: Mutex<Vec<String>>,
    }

    impl Backend for Doubler {
        fn run(&self, graph: &str, inputs: &NamedTensors) -> Result<NamedTensors> {
            self.log.lock().unwrap().push(graph.to_owned());
            Ok(scalar(2 * value(inputs)))
        }
    }

    async fn two_steps(graphs: Graphs, x: i64) -> Result<i64> {
        let a = graphs.run("first", scalar(x)).await?;
        // The second call depends on the first result, as label calls depend
        // on the entities found.
        let b = graphs.run("second", scalar(value(&a) + 1)).await?;
        Ok(value(&b))
    }

    #[test]
    fn sequential_calls_run_in_order() {
        let backend = Doubler::default();
        let out = run_sync(Driver::new(|g| two_steps(g, 3)), &backend).unwrap();
        assert_eq!(out, 14);
        assert_eq!(*backend.log.lock().unwrap(), ["first", "second"]);
    }

    #[test]
    fn manual_stepping_matches_backend_loop() {
        let mut driver = Driver::new(|g| two_steps(g, 3));
        let Step::Pending(calls) = driver.poll() else {
            panic!("expected a call")
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].graph, "first");
        driver.resume(calls[0].id, Ok(scalar(6))).unwrap();
        let Step::Pending(calls) = driver.poll() else {
            panic!("expected a call")
        };
        assert_eq!(calls[0].graph, "second");
        assert!(driver.resume(CallId(99), Ok(scalar(0))).is_err());
        driver.resume(calls[0].id, Ok(scalar(14))).unwrap();
        assert!(matches!(driver.poll(), Step::Done(Ok(14))));
        assert!(matches!(driver.poll(), Step::Done(Err(Error::Finished))));
    }

    #[test]
    fn joined_calls_arrive_in_one_step() {
        let mut driver = Driver::new(|g: Graphs| async move {
            let calls = ["a", "b", "c"]
                .map(|n| g.run(n, scalar(1)))
                .into_iter()
                .collect();
            let outs = join_all(calls).await;
            Ok(outs.into_iter().map(|o| value(&o.unwrap())).sum::<i64>())
        });
        let Step::Pending(calls) = driver.poll() else {
            panic!("expected calls")
        };
        assert_eq!(
            calls.iter().map(|c| c.graph.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        // Answer out of order.
        for (c, v) in calls.iter().rev().zip([3, 2, 1]) {
            driver.resume(c.id, Ok(scalar(v))).unwrap();
        }
        assert!(matches!(driver.poll(), Step::Done(Ok(6))));
    }

    #[test]
    fn dropping_mid_flight_is_safe() {
        let mut driver = Driver::new(|g| two_steps(g, 3));
        let Step::Pending(_) = driver.poll() else {
            panic!("expected a call")
        };
        drop(driver);
    }

    #[test]
    fn backend_errors_reach_the_orchestration() {
        let mut driver = Driver::new(|g| two_steps(g, 1));
        let Step::Pending(calls) = driver.poll() else {
            panic!("expected a call")
        };
        let failure = Error::Backend {
            graph: "first".into(),
            message: "boom".into(),
        };
        driver.resume(calls[0].id, Err(failure)).unwrap();
        assert!(matches!(
            driver.poll(),
            Step::Done(Err(Error::Backend { .. }))
        ));
    }

    #[test]
    fn stepper_answers_out_of_order_and_needs_every_slot() {
        let mut st = Stepper::new(
            Driver::new(|g: Graphs| async move {
                let calls = ["a", "b"]
                    .map(|n| g.run(n, scalar(1)))
                    .into_iter()
                    .collect();
                let outs = join_all(calls).await;
                let s: i64 = outs.into_iter().map(|o| value(&o.unwrap())).sum();
                two_steps(g, s).await
            }),
            None,
        );
        let Ask::Need(runs) = st.poll() else {
            panic!("expected calls")
        };
        assert_eq!(runs.len(), 2);
        st.supply(runs[1].slot, Ok(scalar(2))).unwrap();
        assert!(st.supply(runs[1].slot, Ok(scalar(2))).is_err());
        assert!(matches!(st.poll(), Ask::Done(Err(Error::Input(_)))));
        st.supply(runs[0].slot, Ok(scalar(2))).unwrap();
        let backend = Doubler::default();
        let out = loop {
            match st.poll() {
                Ask::Done(r) => break r.unwrap(),
                Ask::Need(runs) => {
                    for r in runs {
                        st.supply(r.slot, backend.run(&r.graph, &r.inputs)).unwrap();
                    }
                }
            }
        };
        // a + b = 4, then (4*2 + 1) * 2
        assert_eq!(out, 18);
    }
}
