//! Execution-owned deduplication for a row conveyor. No server cache or durable
//! identity is involved: equal inputs to one expression share work in this run.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arrow::array::ArrayRef;
use datafusion::common::DataFusionError;
use quick_cache::sync::{Cache, DefaultLifecycle};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};

use super::memo::MemoKey;

type Work = Arc<tokio::sync::Mutex<Option<Result<ArrayRef, Arc<DataFusionError>>>>>;

#[derive(Clone)]
struct EnvelopeWeight(u64);

impl Weighter<MemoKey, ArrayRef> for EnvelopeWeight {
    fn weight(&self, _: &MemoKey, value: &ArrayRef) -> u64 {
        (value.get_array_memory_size() as u64 + 128).max(self.0)
    }
}

pub(crate) struct RowWork {
    // Active entries cannot be evicted. Their callers are bounded by the row
    // conveyor; cancellation releases the mutex so a remaining caller can lead.
    pending: Mutex<HashMap<MemoKey, Work>>,
    completed: Cache<MemoKey, ArrayRef, EnvelopeWeight>,
}

impl RowWork {
    pub(crate) fn new(window: usize) -> Self {
        const BYTES: u64 = 8 * 1024 * 1024;
        let entries = window.saturating_mul(8).clamp(8, 4096);
        let options = OptionsBuilder::new()
            .estimated_items_capacity(entries)
            .weight_capacity(BYTES)
            .shards(1)
            .build()
            .expect("valid execution work cache");
        Self {
            pending: Mutex::new(HashMap::new()),
            completed: Cache::with_options(
                options,
                EnvelopeWeight(BYTES.div_ceil(entries as u64)),
                DefaultHashBuilder::default(),
                DefaultLifecycle::default(),
            ),
        }
    }

    pub(crate) fn entry(&self, key: MemoKey) -> Work {
        let mut pending = self.pending.lock().expect("row work lock");
        if let Some(value) = self.completed.get(&key) {
            return Arc::new(tokio::sync::Mutex::new(Some(Ok(value))));
        }
        pending.entry(key).or_default().clone()
    }

    pub(crate) fn complete(&self, key: MemoKey, value: ArrayRef) {
        let mut pending = self.pending.lock().expect("row work lock");
        self.completed.insert(key, value);
        pending.remove(&key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, StringArray};

    #[tokio::test]
    async fn concurrent_duplicates_share_work_and_completion_retires_pending_entry() {
        let work = RowWork::new(4);
        let key = [7; 32];
        let first = work.entry(key);
        assert!(Arc::ptr_eq(&first, &work.entry(key)));
        let result: ArrayRef = Arc::new(Int32Array::from(vec![42]));
        work.complete(key, result.clone());
        assert!(work.pending.lock().unwrap().is_empty());
        let replay = work.entry(key);
        let replay = replay.lock().await;
        assert!(Arc::ptr_eq(
            replay.as_ref().unwrap().as_ref().unwrap(),
            &result
        ));
        assert!(work.pending.lock().unwrap().is_empty());
    }

    #[test]
    fn oversized_completed_envelope_is_not_retained() {
        let work = RowWork::new(4);
        let key = [9; 32];
        let result: ArrayRef = Arc::new(StringArray::from(vec!["x".repeat(9 * 1024 * 1024)]));
        let _active = work.entry(key);
        work.complete(key, result);
        assert!(work.pending.lock().unwrap().is_empty());
        assert!(work.completed.get(&key).is_none());
    }
}
