//! Whole-source admission for the existing MCAP partition tasks.
//!
//! This queue contains planned descriptors, not payloads or spawned jobs. It does
//! not change the number of DataFusion tasks or split indexed chunk runs again.

use super::plan::{time_ordered_work, McapTimeOrder};
use super::*;
use tokio::sync::Notify;

#[derive(Debug)]
pub(super) struct McapSourceWindow {
    width: usize,
    ordered: bool,
    state: Mutex<WindowState>,
    changed: Notify,
}

#[derive(Debug)]
struct WindowState {
    pending: VecDeque<Vec<(usize, McapWork)>>,
    ready: VecDeque<VecDeque<(usize, McapWork)>>,
    remaining: HashMap<String, usize>,
    closed: bool,
}

impl McapSourceWindow {
    pub(super) fn new(
        partitions: &[Vec<McapWork>],
        width: usize,
        time_order: Option<McapTimeOrder>,
    ) -> Arc<Self> {
        assert!(width > 0);
        let work = partitions.iter().flatten().cloned().collect();
        let work = match time_order {
            Some(order) => time_ordered_work(work, order),
            None => work,
        };
        let mut groups: Vec<Vec<(usize, McapWork)>> = Vec::new();
        let mut index = HashMap::new();
        for (rank, work) in work.into_iter().enumerate() {
            let next = groups.len();
            let group = *index.entry(work.object().source.clone()).or_insert(next);
            if group == next {
                groups.push(Vec::new());
            }
            groups[group].push((rank, work));
        }
        Arc::new(Self {
            width,
            ordered: time_order.is_some(),
            state: Mutex::new(WindowState {
                pending: groups.into(),
                ready: VecDeque::new(),
                remaining: HashMap::new(),
                closed: false,
            }),
            changed: Notify::new(),
        })
    }

    pub(super) async fn next(&self) -> Option<McapWork> {
        loop {
            // Register before inspecting state: a completion between the mutex
            // check and awaiting must not strand an idle partition task.
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().unwrap();
                if state.closed {
                    return None;
                }
                while state.remaining.len() < self.width {
                    let Some(group) = state.pending.pop_front() else {
                        break;
                    };
                    state
                        .remaining
                        .insert(group[0].1.object().source.clone(), group.len());
                    state.ready.push_back(group.into());
                }
                // Keep the existing time-order hint among admitted sources. W bounds whole
                // sources, so a later source cannot jump an unfinished source's ownership.
                // SortExec still owns SQL ordering: this remains an inexact I/O priority hint.
                let next = if self.ordered {
                    state
                        .ready
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, group)| group[0].0)
                        .map(|(index, _)| index)
                } else {
                    (!state.ready.is_empty()).then_some(0)
                };
                if let Some(mut group) = next.and_then(|index| state.ready.remove(index)) {
                    let (_, work) = group.pop_front().expect("nonempty admitted source");
                    if !group.is_empty() {
                        state.ready.push_back(group);
                    }
                    return Some(work);
                }
                if state.pending.is_empty() {
                    return None;
                }
            }
            changed.await;
        }
    }

    pub(super) fn complete(&self, source: &str) {
        let mut state = self.state.lock().unwrap();
        if let Some(remaining) = state.remaining.get_mut(source) {
            *remaining -= 1;
            if *remaining == 0 {
                state.remaining.remove(source);
                drop(state);
                self.changed.notify_waiters();
            }
        }
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        state.pending.clear();
        state.ready.clear();
        drop(state);
        self.changed.notify_waiters();
    }

    pub(super) fn worker(self: &Arc<Self>) -> McapSourceWorker {
        McapSourceWorker {
            window: self.clone(),
            finished: false,
        }
    }
}

/// Aborting/failing any scan task stops admission for this invocation. Running
/// scanners still own their work until cancellation unwinds them; closing this
/// queue never creates replacement capacity in a partially cancelled scan.
pub(super) struct McapSourceWorker {
    window: Arc<McapSourceWindow>,
    finished: bool,
}

impl McapSourceWorker {
    pub(super) fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for McapSourceWorker {
    fn drop(&mut self) {
        if !self.finished {
            self.window.close();
        }
    }
}
