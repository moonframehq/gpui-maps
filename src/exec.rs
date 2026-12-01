//! The async runtime the engine runs its fetches and off-thread work on.
//!
//! [`RuntimeHandle`] is what [`crate::map_view::MapView::new`] takes.
//!
//! - **Native:** it is `tokio::runtime::Handle`, unchanged. A consumer passes
//!   its own runtime's handle as before.
//! - **wasm32 (inside a gpui web app):** a browser page has no thread to run
//!   a tokio runtime on, and nothing would drive one. The handle here runs
//!   each future on the page's event loop (`wasm_bindgen_futures::spawn_local`),
//!   and runs `spawn_blocking` work in a later task on that same thread. The
//!   futures need not be `Send`: the browser's `fetch` futures are not.
//!   The blocking work runs from a queue in time slices, so a burst of it
//!   does not hold off the page's paint (`web::blocking`).
//!
//! Both sides answer the same calls (`spawn`, `spawn_blocking`) with a join
//! handle whose `.await` gives `Result<T, JoinError>`, so call sites read the
//! same on both targets.

#[cfg(not(target_arch = "wasm32"))]
pub use tokio::runtime::Handle as RuntimeHandle;

/// The clock types every module a browser runs uses: `std::time`'s
/// natively, web-time's on wasm32 (the same API; `std::time::Instant::now`
/// and `SystemTime::now` panic in a browser).
#[cfg(not(target_arch = "wasm32"))]
pub use std::time::{Instant, SystemTime, UNIX_EPOCH};
#[cfg(target_arch = "wasm32")]
pub use web_time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(target_arch = "wasm32")]
pub use web::{JoinError, JoinHandle, RuntimeHandle};

/// Blocking work from inside an async task: tokio's blocking pool natively;
/// on wasm32 the page's blocking queue, which runs it in a `setTimeout`
/// slice of at most 8 ms between frames, as `RuntimeHandle::spawn_blocking`
/// does. Run inline, a tile decode would land in the microtask burst before
/// the next paint. Awaits to `Result<R, JoinError>` on both.
#[cfg(not(target_arch = "wasm32"))]
pub use tokio::task::spawn_blocking;

#[cfg(target_arch = "wasm32")]
pub fn spawn_blocking<F, R>(f: F) -> JoinHandle<R>
where
    F: FnOnce() -> R + 'static,
    R: 'static,
{
    RuntimeHandle.spawn_blocking(f)
}

/// Waits `ms` milliseconds on the page's event loop (a `setTimeout`
/// macrotask, so the browser paints and handles input in between, which a
/// microtask does not allow). Resolves at once when there is no `window`.
#[cfg(target_arch = "wasm32")]
pub(crate) async fn sleep_ms(ms: i32) {
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let scheduled = web_sys::window()
            .and_then(|window| window.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms).ok())
            .is_some();
        if !scheduled {
            let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

/// A diagnostic the engine prints when it keeps going: stderr natively, the
/// browser console on wasm32 (where stderr goes nowhere).
pub(crate) fn warn(message: &str) {
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{message}");
    #[cfg(target_arch = "wasm32")]
    web_sys::console::warn_1(&message.into());
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use tokio::sync::oneshot;

    /// The browser's stand-in for `tokio::runtime::Handle`: a unit value,
    /// since the page's event loop is the only executor there is.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct RuntimeHandle;

    /// The task ended without a result: it panicked (a panic aborts a wasm
    /// module, so in practice this is only reached if the sender was
    /// dropped some other way).
    #[derive(Debug)]
    pub struct JoinError;

    impl std::fmt::Display for JoinError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("task ended without a result")
        }
    }

    impl std::error::Error for JoinError {}

    /// Resolves to the task's output, as tokio's `JoinHandle` does. Dropping
    /// it detaches the task; the task still runs.
    pub struct JoinHandle<T> {
        rx: oneshot::Receiver<T>,
    }

    impl<T> JoinHandle<T> {
        /// tokio's `abort` is a request; on the page a started task always
        /// runs to its end, so this only detaches.
        pub fn abort(&self) {}
    }

    impl<T> Future for JoinHandle<T> {
        type Output = Result<T, JoinError>;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            Pin::new(&mut self.rx).poll(cx).map(|r| r.map_err(|_| JoinError))
        }
    }

    impl RuntimeHandle {
        /// Runs `future` on the page's event loop.
        pub fn spawn<F>(&self, future: F) -> JoinHandle<F::Output>
        where
            F: Future + 'static,
            F::Output: 'static,
        {
            let (tx, rx) = oneshot::channel();
            wasm_bindgen_futures::spawn_local(async move {
                let _ = tx.send(future.await);
            });
            JoinHandle { rx }
        }

        /// Runs `f` later on the page's thread, from [`blocking`]'s queue:
        /// in a macrotask of its own, with at most [`blocking::SLICE_MS`]
        /// of such work per task, so the browser paints in between. It
        /// still blocks the thread while it runs, but not inside the
        /// caller's frame, and a burst of jobs does not become one long
        /// frame.
        pub fn spawn_blocking<F, R>(&self, f: F) -> JoinHandle<R>
        where
            F: FnOnce() -> R + 'static,
            R: 'static,
        {
            let (tx, rx) = oneshot::channel();
            blocking::push(Box::new(move || {
                let _ = tx.send(f());
            }));
            JoinHandle { rx }
        }
    }

    /// The page's queue of blocking jobs.
    ///
    /// Each job used to run in its own `spawn_local` task. Those are
    /// microtasks: they all run in the macrotask that queued them, before
    /// the browser may paint. A zoom crossing queues a rebake for every
    /// visible tile (`MapView::spawn_queued_rebakes`), then a paint
    /// rewrite and GPU split for each (`spawn_queued_finishes`), so the
    /// whole crossing ran as one long frame on the page. Here the jobs run
    /// in FIFO order from `setTimeout` macrotasks, each running jobs until
    /// [`SLICE_MS`] have passed. A job is never split, so one longer job
    /// still takes its own time.
    pub(super) mod blocking {
        use std::cell::{Cell, RefCell};
        use std::collections::VecDeque;

        /// The blocking work one macrotask runs, at most (plus the one job
        /// that crosses it). Half a 60 Hz frame, leaving the rest for the
        /// frame itself.
        pub(crate) const SLICE_MS: f64 = 8.0;

        type Job = Box<dyn FnOnce()>;

        thread_local! {
            static QUEUE: RefCell<VecDeque<Job>> = const { RefCell::new(VecDeque::new()) };
            static SCHEDULED: Cell<bool> = const { Cell::new(false) };
        }

        pub(crate) fn push(job: Job) {
            QUEUE.with_borrow_mut(|queue| queue.push_back(job));
            schedule();
        }

        fn schedule() {
            if SCHEDULED.replace(true) {
                return;
            }
            wasm_bindgen_futures::spawn_local(async {
                super::super::sleep_ms(0).await;
                run_slice();
            });
        }

        fn run_slice() {
            SCHEDULED.set(false);
            let start = crate::exec::Instant::now();
            // Popped in its own statement: a job may queue another.
            while let Some(job) = QUEUE.with_borrow_mut(VecDeque::pop_front) {
                job();
                if start.elapsed().as_secs_f64() * 1e3 >= SLICE_MS {
                    break;
                }
            }
            if QUEUE.with_borrow(|queue| !queue.is_empty()) {
                schedule();
            }
        }
    }
}
