// SPDX-License-Identifier: Apache-2.0
// Copyright 2024-2026 Dragonscale Team

//! Cancelling a v8 request whose caller has gone away.
//!
//! A request runs on the blocking pool, which tokio cannot stop. When the
//! caller's future is dropped (a timeout in `reliability`, or a sibling of
//! a `try_join_all` failing), the work would run on with nobody waiting for
//! it. So:
//!
//! - the concurrency permit is moved into the blocking closure, and is
//!   freed when the work stops, not when the caller leaves. `max_concurrent`
//!   then counts work actually running;
//! - the future owns a [`CancelOnDrop`] guard that raises a flag when it is
//!   dropped, and the request runs on a [`Cancellable`] backend that checks
//!   the flag before each graph call, so the work stops at the next graph.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::Semaphore;

use super::vendor::core::{Backend, Error, NamedTensors, Result as KnivResult};
use crate::error::{Result, RuntimeError};

/// Raises its flag when dropped: owned by the caller's future, so the flag
/// is up once the caller has gone (or has its answer).
pub(super) struct CancelOnDrop(pub(super) Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// A backend that forwards to `inner` until `cancelled` is raised, then
/// refuses every graph call.
///
/// It forwards exactly what the ONNX Runtime backend implements, `run`;
/// `run_many` keeps the trait's default (one `run` after another), which is
/// also what that backend uses, so the calls `inner` sees are the same, in
/// the same order, as without the wrapper.
pub(super) struct Cancellable<'a> {
    pub(super) inner: &'a dyn Backend,
    pub(super) cancelled: &'a AtomicBool,
}

impl Backend for Cancellable<'_> {
    fn run(&self, graph: &str, inputs: &NamedTensors) -> KnivResult<NamedTensors> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::Input(format!(
                "the request was cancelled before graph `{graph}`"
            )));
        }
        self.inner.run(graph, inputs)
    }
}

/// Run `work` on the blocking pool under one of `permits`.
///
/// The permit is held by the blocking closure, so it is released when
/// `work` returns, whether or not anyone still awaits it. `work` gets the
/// flag the returned future raises when it is dropped.
pub(super) async fn run_blocking<T, F>(permits: &Arc<Semaphore>, work: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce(&AtomicBool) -> Result<T> + Send + 'static,
{
    let permit = Arc::clone(permits)
        .acquire_owned()
        .await
        .map_err(|e| RuntimeError::InferenceError(format!("kniv request failed: {e}")))?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let _guard = CancelOnDrop(Arc::clone(&cancelled));
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work(&cancelled)
    })
    .await
    .map_err(|e| RuntimeError::InferenceError(format!("kniv request failed: {e}")))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::local_onnx::nlp_v8::vendor::core::Tensor;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Records the graphs it ran.
    #[derive(Default)]
    struct Fake {
        ran: Mutex<Vec<String>>,
    }

    impl Backend for Fake {
        fn run(&self, graph: &str, inputs: &NamedTensors) -> KnivResult<NamedTensors> {
            self.ran.lock().unwrap().push(graph.to_string());
            Ok(inputs.clone())
        }
    }

    fn inputs() -> NamedTensors {
        vec![(
            "x".to_string(),
            Tensor::f32(vec![2], vec![1.0, 2.0]).unwrap(),
        )]
    }

    #[test]
    fn the_wrapper_forwards_until_cancelled() {
        let fake = Fake::default();
        let flag = AtomicBool::new(false);
        let b = Cancellable {
            inner: &fake,
            cancelled: &flag,
        };
        let x = inputs();
        let out = b.run("plain", &x).unwrap();
        assert_eq!(out[0].0, "x");
        let many = b.run_many(&[("span", &x), ("label", &x)]);
        assert!(many.iter().all(std::result::Result::is_ok));
        flag.store(true, Ordering::Release);
        let err = b.run("verifier", &x).unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
        assert!(b.run_many(&[("attr", &x)])[0].is_err());
        assert_eq!(*fake.ran.lock().unwrap(), ["plain", "span", "label"]);
    }

    #[test]
    fn the_guard_raises_its_flag_when_dropped() {
        let flag = Arc::new(AtomicBool::new(false));
        let guard = CancelOnDrop(Arc::clone(&flag));
        assert!(!flag.load(Ordering::Acquire));
        drop(guard);
        assert!(flag.load(Ordering::Acquire));
    }

    /// A dropped request keeps its permit until its work stops, then frees
    /// it; the work sees the flag and stops.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_request_frees_its_permit_only_when_its_work_stops() {
        let permits = Arc::new(Semaphore::new(1));
        let started = Arc::new(AtomicBool::new(false));
        let stopped = Arc::new(AtomicBool::new(false));
        let (s, t) = (Arc::clone(&started), Arc::clone(&stopped));
        let request = run_blocking(&permits, move |cancelled: &AtomicBool| {
            s.store(true, Ordering::Release);
            // a graph call at a time, each checking the flag first
            while !cancelled.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            // the graph in flight finishes before the work returns
            std::thread::sleep(Duration::from_millis(300));
            t.store(true, Ordering::Release);
            Ok(())
        });
        // the caller gives up while the work runs
        let wait_started = async {
            while !started.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        tokio::select! {
            _ = request => panic!("the work never ends on its own"),
            () = wait_started => {}
        }
        // dropped: the work is still finishing its graph, holding the permit
        assert!(!stopped.load(Ordering::Acquire));
        assert_eq!(
            permits.available_permits(),
            0,
            "freed before the work stopped"
        );

        let deadline = Instant::now() + Duration::from_secs(10);
        while permits.available_permits() == 0 {
            assert!(Instant::now() < deadline, "the work never stopped");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            stopped.load(Ordering::Acquire),
            "the permit came back before the work stopped"
        );
    }

    #[tokio::test]
    async fn a_finished_request_returns_its_permit_and_result() {
        let permits = Arc::new(Semaphore::new(1));
        let got = run_blocking(&permits, |cancelled: &AtomicBool| {
            Ok(cancelled.load(Ordering::Acquire))
        })
        .await
        .unwrap();
        assert!(!got, "not cancelled while awaited");
        assert_eq!(permits.available_permits(), 1);
    }
}
