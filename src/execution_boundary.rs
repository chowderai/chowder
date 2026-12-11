//! Demand-driven isolation for execution regions that can block during a poll.
//!
//! A worker performs one poll, never waits for an asynchronous input to become
//! ready, and never owns an idle reader. Input wakeups are distinct from task
//! completion: a Pending input is polled again only after its own wakeup.

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{ready, Context, Poll};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::{exec_datafusion_err, Result};
use datafusion::physical_plan::{RecordBatchStream, SendableRecordBatchStream};
use futures::task::{waker, ArcWake, AtomicWaker};
use futures::{Future, Stream, TryStreamExt};

mod plan;
pub(crate) use plan::{nonblocking_expr, root_needs_worker, NonblockingExecutionRule};

/// An execution error carrying the panic's message, when its payload is a string.
pub(crate) fn panic_error(
    payload: &(dyn std::any::Any + Send),
) -> datafusion::error::DataFusionError {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload");
    exec_datafusion_err!("query execution panicked with message \"{message}\"")
}

/// Prepares a query's root stream for the thread that waits on it. With `isolate_root`, the stream
/// is polled on a blocking worker, one demanded poll at a time, so a long inline poll never holds
/// that thread. A panic inside such a poll returns from the worker as an execution error ("task N
/// panicked ..."); one that reaches this thread, such as a DataFusion task panic re-raised by a
/// partition merge, becomes the stream's final error. Cancelling drops the stream; a poll already
/// running stops when it next pulls a join input, or else runs to its end on the worker.
pub(crate) fn drive_root(
    input: SendableRecordBatchStream,
    cancellation: Arc<crate::query_cancel::QueryCancellation>,
    isolate_root: bool,
) -> SendableRecordBatchStream {
    use futures::StreamExt;

    let schema = input.schema();
    let input = if isolate_root {
        isolate(Arc::clone(&schema), move || Ok(input), Some(cancellation))
    } else {
        input
    };
    let caught = std::panic::AssertUnwindSafe(input)
        .catch_unwind()
        .map(|item| item.unwrap_or_else(|payload| Err(panic_error(payload.as_ref()))));
    Box::pin(datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(schema, caught))
}

/// Async plan tasks may run on a different thread from the Python query bridge.
/// Recover their authority from TaskContext and install it only while polling.
pub(crate) fn scope_stream(
    mut input: SendableRecordBatchStream,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    Box::pin(
        datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
            schema,
            futures::stream::poll_fn(move |cx| match &cancellation {
                Some(token) => {
                    crate::query_cancel::with_current(token, || input.as_mut().poll_next(cx))
                }
                None => input.as_mut().poll_next(cx),
            }),
        ),
    )
}

/// Preserve the existing query authority across polls of a spawned async task;
/// never leave thread-local query state installed while that task is suspended.
pub(crate) fn scope_current<F: Future>(future: F) -> impl Future<Output = F::Output> {
    scope_with(future, crate::query_cancel::current())
}

pub(crate) async fn scope_with<F: Future>(
    future: F,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
) -> F::Output {
    futures::pin_mut!(future);
    futures::future::poll_fn(|cx| match &cancellation {
        Some(token) => crate::query_cancel::with_current(token, || future.as_mut().poll(cx)),
        None => future.as_mut().poll(cx),
    })
    .await
}

/// The one-shot form of the same blocking boundary, for synchronous expression
/// evaluation reached from async AI tasks rather than an ExecutionPlan stream.
pub(crate) async fn run<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    let cancellation = crate::query_cancel::current();
    let activity = crate::pipeline_rt::PythonActivity::register(cancellation.clone())
        .map_err(|error| exec_datafusion_err!("{error}"))?;
    run_registered(work, activity).await
}

/// A long-lived serving owner can reuse one registered activity and explicitly
/// seal/wait it during shutdown. The permit still follows actual blocking work,
/// not the lifetime of an async wrapper that cancellation may abandon.
pub(crate) async fn run_registered<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
    activity: Arc<crate::pipeline_rt::PythonActivity>,
) -> Result<T> {
    let cancellation = crate::query_cancel::current();
    let permit = activity
        .enter()
        .map_err(|error| exec_datafusion_err!("{error}"))?;
    let handle = tokio::runtime::Handle::current();
    SpawnedTask::spawn_blocking(move || {
        let _permit = permit;
        let _entered = handle.enter();
        match &cancellation {
            Some(token) => crate::query_cancel::with_current(token, || {
                let cancelled =
                    || exec_datafusion_err!("{}", crate::query_cancel::CANCELLED_MARKER);
                if token.is_cancelled() {
                    return Err(cancelled());
                }
                let result = work();
                if token.is_cancelled() {
                    // In particular, a late native pin must not escape to an
                    // abandoned query. Drop its result on this owning worker.
                    Err(cancelled())
                } else {
                    result
                }
            }),
            None => work(),
        }
    })
    .await
    .map_err(|error| exec_datafusion_err!("blocking execution failed: {error}"))?
}

type Start = Box<dyn FnOnce() -> Result<SendableRecordBatchStream> + Send>;

/// A synchronous setup hook for an otherwise nonblocking stream. Unlike isolate,
/// this dispatches only creation; subsequent polls go straight to the async input.
pub(crate) fn start(
    schema: SchemaRef,
    factory: impl FnOnce() -> Result<SendableRecordBatchStream> + Send + 'static,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
) -> SendableRecordBatchStream {
    scope_stream(
        Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                schema,
                futures::stream::once(run(factory)).try_flatten(),
            ),
        ),
        cancellation,
    )
}

enum Step {
    Pending(SendableRecordBatchStream),
    Batch(RecordBatch, SendableRecordBatchStream),
    Finished,
}

#[derive(Default)]
struct InputWake {
    notified: AtomicBool,
    parent: AtomicWaker,
}

impl ArcWake for InputWake {
    fn wake_by_ref(this: &Arc<Self>) {
        this.notified.store(true, Ordering::Release);
        this.parent.wake();
    }
}

pub(crate) fn isolate(
    schema: SchemaRef,
    start: impl FnOnce() -> Result<SendableRecordBatchStream> + Send + 'static,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
) -> SendableRecordBatchStream {
    Box::pin(Boundary {
        schema,
        start: Some(Box::new(start)),
        input: None,
        task: None,
        wake: Arc::new(InputWake {
            notified: AtomicBool::new(true),
            ..Default::default()
        }),
        stopped: Arc::new(AtomicBool::new(false)),
        cancellation,
        finished: false,
        activity: None,
    })
}

struct Boundary {
    schema: SchemaRef,
    start: Option<Start>,
    input: Option<SendableRecordBatchStream>,
    task: Option<SpawnedTask<Result<Step>>>,
    wake: Arc<InputWake>,
    stopped: Arc<AtomicBool>,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
    finished: bool,
    activity: Option<Arc<crate::pipeline_rt::PythonActivity>>,
}

impl Stream for Boundary {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        self.wake.parent.register(cx.waker());
        loop {
            if self.task.is_none() {
                if !self.wake.notified.swap(false, Ordering::AcqRel) {
                    return Poll::Pending;
                }
                let start = self.start.take();
                let input = self.input.take();
                let stopped = self.stopped.clone();
                let wake = waker(self.wake.clone());
                let cancellation = self.cancellation.clone();
                let handle = tokio::runtime::Handle::current();
                let permit = (|| {
                    if self.activity.is_none() {
                        self.activity = Some(crate::pipeline_rt::PythonActivity::register(
                            cancellation.clone(),
                        )?);
                    }
                    self.activity.as_ref().expect("registered region").enter()
                })();
                let permit = match permit {
                    Ok(permit) => permit,
                    Err(error) => {
                        self.finished = true;
                        return Poll::Ready(Some(Err(exec_datafusion_err!("{error}"))));
                    }
                };
                self.task = Some(SpawnedTask::spawn_blocking(move || {
                    let _permit = permit;
                    let poll = || {
                        let _entered = handle.enter();
                        if stopped.load(Ordering::Acquire) {
                            return Ok(Step::Finished);
                        }
                        let mut input = match input {
                            Some(input) => input,
                            None => start.expect("boundary has one input owner")()?,
                        };
                        if stopped.load(Ordering::Acquire) {
                            return Ok(Step::Finished);
                        }
                        match input.as_mut().poll_next(&mut Context::from_waker(&wake)) {
                            Poll::Pending => Ok(Step::Pending(input)),
                            Poll::Ready(Some(Ok(batch))) => Ok(Step::Batch(batch, input)),
                            // Drop input before publishing terminal state, including
                            // deferred Python/native ownership retirement.
                            Poll::Ready(Some(Err(error))) => Err(error),
                            Poll::Ready(None) => Ok(Step::Finished),
                        }
                    };
                    match &cancellation {
                        Some(token) => crate::query_cancel::with_current(token, poll),
                        None => poll(),
                    }
                }));
            }
            let result = ready!(Pin::new(self.task.as_mut().expect("poll scheduled")).poll(cx));
            self.task.take();
            match result.unwrap_or_else(|error| {
                Err(exec_datafusion_err!(
                    "blocking execution poll failed: {error}"
                ))
            }) {
                Ok(Step::Pending(input)) => self.input = Some(input),
                Ok(Step::Batch(batch, input)) => {
                    self.input = Some(input);
                    // A ready item permits the next demanded pull, not read-ahead.
                    self.wake.notified.store(true, Ordering::Release);
                    return Poll::Ready(Some(Ok(batch)));
                }
                Ok(Step::Finished) => {
                    self.finished = true;
                    return Poll::Ready(None);
                }
                Err(error) => {
                    self.finished = true;
                    return Poll::Ready(Some(Err(error)));
                }
            }
        }
    }
}

impl RecordBatchStream for Boundary {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl Drop for Boundary {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use datafusion::arrow::array::Int32Array;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;

    fn bridge(input: SendableRecordBatchStream) -> SendableRecordBatchStream {
        isolate(input.schema(), move || Ok(input), None)
    }

    fn batch() -> RecordBatch {
        RecordBatch::try_from_iter(vec![("n", Arc::new(Int32Array::from(vec![1])) as _)]).unwrap()
    }

    #[tokio::test]
    async fn root_stream_panic_becomes_a_final_execution_error() {
        let polls = Arc::new(AtomicUsize::new(0));
        let counted = polls.clone();
        let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            futures::stream::poll_fn(move |_| {
                if counted.fetch_add(1, Ordering::SeqCst) == 0 {
                    std::task::Poll::Ready(Some(Ok(batch())))
                } else {
                    panic!("list array")
                }
            }),
        ));
        let cancellation = Arc::new(crate::query_cancel::QueryCancellation::new(false));
        let mut stream = drive_root(input, cancellation, false);
        assert_eq!(stream.next().await.unwrap().unwrap().num_rows(), 1);
        let error = stream.next().await.unwrap().unwrap_err().to_string();
        assert!(
            error.contains(r#"query execution panicked with message "list array""#),
            "{error}"
        );
        assert!(stream.next().await.is_none());
        assert_eq!(polls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn isolated_root_panic_becomes_a_final_execution_error() {
        let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            futures::stream::poll_fn(|_| -> std::task::Poll<Option<Result<RecordBatch>>> {
                panic!("list array")
            }),
        ));
        let cancellation = Arc::new(crate::query_cancel::QueryCancellation::new(false));
        let mut stream = drive_root(input, cancellation, true);
        let error = stream.next().await.unwrap().unwrap_err().to_string();
        assert!(
            error.contains("panicked") && error.contains("list array"),
            "{error}"
        );
        assert!(stream.next().await.is_none());
    }

    #[test]
    fn pending_inputs_do_not_occupy_blocking_pool_threads() {
        // One blocking worker must serve arbitrarily nested async waits without
        // an outer worker waiting for an inner worker from the same pool.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let schema = batch().schema();
            let source = futures::stream::once(async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                Ok(batch())
            });
            let mut input: SendableRecordBatchStream =
                Box::pin(RecordBatchStreamAdapter::new(schema, source));
            for _ in 0..32 {
                input = bridge(input);
            }
            let result = tokio::time::timeout(Duration::from_secs(2), input.next())
                .await
                .expect("nested boundaries starved the single blocking worker");
            assert_eq!(result.unwrap().unwrap().num_rows(), 1);
            assert!(input.next().await.is_none());
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_and_blocking_work_keep_query_context_without_leaking_it() {
        let cancellation = Arc::new(crate::query_cancel::QueryCancellation::default());
        let expected = cancellation.clone();
        let work = crate::query_cancel::with_current(&cancellation, || {
            scope_current(async move {
                for _ in 0..3 {
                    tokio::task::yield_now().await;
                    assert!(Arc::ptr_eq(
                        &crate::query_cancel::current().unwrap(),
                        &expected
                    ));
                }
                let expected = expected.clone();
                run(move || {
                    assert!(Arc::ptr_eq(
                        &crate::query_cancel::current().unwrap(),
                        &expected
                    ));
                    Ok(())
                })
                .await
                .unwrap();
            })
        });
        assert!(crate::query_cancel::current().is_none());
        tokio::spawn(work).await.unwrap();
        assert!(crate::query_cancel::current().is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_setup_never_publishes_a_late_owner() {
        struct Owner(Arc<AtomicUsize>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        for cancel_before_start in [true, false] {
            let token = Arc::new(crate::query_cancel::QueryCancellation::default());
            let entered = Arc::new(AtomicUsize::new(0));
            let dropped = Arc::new(AtomicUsize::new(0));
            let cancellation = token.clone();
            let calls = entered.clone();
            let owners = dropped.clone();
            if cancel_before_start {
                token.cancel();
            }
            let result = scope_with(
                run(move || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let owner = Owner(owners);
                    // Simulate cancellation while synchronous setup owns a
                    // resource. The helper must destroy it before returning.
                    cancellation.cancel();
                    Ok(owner)
                }),
                Some(token),
            )
            .await;
            assert!(
                matches!(result, Err(error) if error.to_string().contains(crate::query_cancel::CANCELLED_MARKER))
            );
            let expected = usize::from(!cancel_before_start);
            assert_eq!(entered.load(Ordering::SeqCst), expected);
            assert_eq!(dropped.load(Ordering::SeqCst), expected);
        }
    }

    #[tokio::test]
    async fn task_completion_does_not_repoll_an_unwoken_input() {
        let calls = Arc::new(AtomicUsize::new(0));
        let polls = calls.clone();
        let source = futures::stream::poll_fn(move |_| {
            polls.fetch_add(1, Ordering::SeqCst);
            Poll::Pending::<Option<Result<RecordBatch>>>
        });
        let mut input = bridge(Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            source,
        )));
        assert!(
            tokio::time::timeout(Duration::from_millis(50), input.next())
                .await
                .is_err()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), input.next())
                .await
                .is_err()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn construction_and_unconsumed_drop_do_not_execute_factory() {
        let calls = Arc::new(AtomicUsize::new(0));
        let invoked = calls.clone();
        let input = isolate(
            batch().schema(),
            move || {
                invoked.fetch_add(1, Ordering::SeqCst);
                unreachable!("unconsumed factory must stay dormant")
            },
            None,
        );
        drop(input);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn pulls_only_on_demand_and_fuses_eof() {
        let count = Arc::new(AtomicUsize::new(0));
        let reads = count.clone();
        let batch = batch();
        let schema = batch.schema();
        let source = futures::stream::iter([batch.clone(), batch]).map(move |b| {
            reads.fetch_add(1, Ordering::Relaxed);
            Ok(b)
        });
        let mut input = bridge(Box::pin(RecordBatchStreamAdapter::new(schema, source)));
        assert_eq!(count.load(Ordering::Relaxed), 0);
        assert_eq!(input.next().await.unwrap().unwrap().num_rows(), 1);
        tokio::task::yield_now().await;
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert_eq!(input.next().await.unwrap().unwrap().num_rows(), 1);
        assert_eq!(count.load(Ordering::Relaxed), 2);
        assert!(input.next().await.is_none());
        assert!(input.next().await.is_none());
    }

    #[tokio::test]
    async fn blocking_poll_does_not_block_consumer_and_drop_does_not_read_ahead() {
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let (dropped, released) = tokio::sync::oneshot::channel();
        let batch = batch();
        let schema = batch.schema();
        let source = futures::stream::once(async move {
            let _ = entered.send(());
            wait.recv_timeout(Duration::from_secs(5)).unwrap();
            let _ = dropped.send(());
            Ok(batch)
        });
        let mut input = bridge(Box::pin(RecordBatchStreamAdapter::new(schema, source)));
        assert!(futures::poll!(input.next()).is_pending());
        tokio::time::timeout(Duration::from_secs(2), started)
            .await
            .unwrap()
            .unwrap();
        drop(input);
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), released)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn source_panic_becomes_an_error_not_a_hang() {
        let source = futures::stream::once(async { panic!("source pull test panic") });
        let mut input = bridge(Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            source,
        )));
        let result = tokio::time::timeout(Duration::from_secs(2), input.next())
            .await
            .unwrap()
            .unwrap();
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("blocking execution poll failed"));
        assert!(input.next().await.is_none());
    }

    #[tokio::test]
    async fn drop_cancels_an_async_source_wait() {
        struct Dropped(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                let _ = self.0.take().unwrap().send(());
            }
        }
        let (entered, started) = tokio::sync::oneshot::channel();
        let (ended, dropped) = tokio::sync::oneshot::channel();
        let owner = Dropped(Some(ended));
        let source = futures::stream::once(async move {
            let _owner = owner;
            let _ = entered.send(());
            futures::future::pending::<Result<RecordBatch>>().await
        });
        let mut input = bridge(Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            source,
        )));
        assert!(futures::poll!(input.next()).is_pending());
        tokio::time::timeout(Duration::from_secs(2), started)
            .await
            .unwrap()
            .unwrap();
        drop(input);
        tokio::time::timeout(Duration::from_secs(2), dropped)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn terminal_result_is_observed_after_source_teardown() {
        struct Terminal {
            schema: SchemaRef,
            dropped: Arc<AtomicUsize>,
            mode: usize,
        }
        impl Stream for Terminal {
            type Item = Result<RecordBatch>;
            fn poll_next(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
                match self.mode {
                    0 => Poll::Ready(None),
                    1 => Poll::Ready(Some(Err(exec_datafusion_err!("source failed")))),
                    _ => panic!("source panic"),
                }
            }
        }
        impl RecordBatchStream for Terminal {
            fn schema(&self) -> SchemaRef {
                self.schema.clone()
            }
        }
        impl Drop for Terminal {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        for mode in 0..3 {
            let dropped = Arc::new(AtomicUsize::new(0));
            let mut input = bridge(Box::pin(Terminal {
                schema: batch().schema(),
                dropped: dropped.clone(),
                mode,
            }));
            let result = tokio::time::timeout(Duration::from_secs(2), input.next())
                .await
                .unwrap();
            if mode == 0 {
                assert!(result.is_none());
            } else {
                assert!(result.unwrap().is_err());
            }
            assert_eq!(dropped.load(Ordering::SeqCst), 1);
            assert!(input.next().await.is_none());
        }
    }

    #[tokio::test]
    async fn drop_releases_idle_input_without_another_source_pull() {
        struct Dropped(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                let _ = self.0.take().unwrap().send(());
            }
        }
        let (ended, dropped) = tokio::sync::oneshot::channel();
        let source = futures::stream::unfold(Dropped(Some(ended)), |owner| async move {
            Some((Ok(batch()), owner))
        });
        let mut input = bridge(Box::pin(RecordBatchStreamAdapter::new(
            batch().schema(),
            source,
        )));
        input.next().await.unwrap().unwrap();
        drop(input);
        tokio::time::timeout(Duration::from_secs(2), dropped)
            .await
            .unwrap()
            .unwrap();
    }
}
