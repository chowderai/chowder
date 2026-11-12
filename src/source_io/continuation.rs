//! Demand-driven continuation of validated object responses: no spawned task,
//! disk spool, or retained whole-source cache.

use super::{get_pinned_range, invalid_range};
use bytes::{Bytes, BytesMut};
use futures::{stream::BoxStream, StreamExt};
use object_store::{GetResultPayload, ObjectMeta, ObjectStore};
use std::ops::Range;
use std::time::{Duration, Instant};

const RESPONSE_SPAN: u64 = 64 * 1024 * 1024;
const RETAINED_RESPONSES: usize = 2;
// Reuse is an optimization, not a reason to inherit an expired HTTP/retry
// deadline after a paused consumer resumes. Reopen with the same pinned identity
// and exact demanded offset. No timer, background task, or extra retry loop.
const RESPONSE_MAX_AGE: Duration = Duration::from_secs(30);

struct Response {
    position: u64,
    end: u64,
    body: BoxStream<'static, object_store::Result<Bytes>>,
    pending: Bytes,
    opened: Instant,
}

#[derive(Default)]
pub(super) struct Continuation {
    responses: Vec<Response>,
}

impl Continuation {
    pub(super) async fn read(
        &mut self,
        store: &dyn ObjectStore,
        meta: &ObjectMeta,
        range: Range<u64>,
    ) -> object_store::Result<Bytes> {
        let length = usize::try_from(range.end - range.start)
            .map_err(|_| invalid_range("source range exceeds addressable memory"))?;
        let mut output = BytesMut::with_capacity(length);
        self.responses
            .retain(|response| response.opened.elapsed() < RESPONSE_MAX_AGE);
        while output.len() < length {
            let position = range.start + output.len() as u64;
            // Remove ownership before awaiting: a cancelled read must drop its
            // partially consumed body rather than reinsert ambiguous state.
            let mut response = if let Some(index) = self
                .responses
                .iter()
                .position(|response| response.position == position)
            {
                self.responses.remove(index)
            } else {
                if self.responses.len() == RETAINED_RESPONSES {
                    self.responses.remove(0);
                }
                let end = meta.size.min(position.saturating_add(RESPONSE_SPAN));
                let mut pinned = get_pinned_range(store, meta, position..end).await?;
                if matches!(&pinned.0.payload, GetResultPayload::File(..)) {
                    // Preserve ObjectStore's bounded file collector and its
                    // truncation checks; do not use its 8 KiB file stream.
                    pinned.0.range.end = range.end.min(end);
                    output.extend_from_slice(&pinned.bytes().await?);
                    continue;
                }
                Response {
                    position,
                    end,
                    body: pinned.0.into_stream(),
                    pending: Bytes::new(),
                    opened: Instant::now(),
                }
            };
            let wanted = (range.end.min(response.end) - position) as usize;
            let stop_at = output.len() + wanted;
            while output.len() < stop_at {
                if response.pending.is_empty() {
                    response.pending = response
                        .body
                        .next()
                        .await
                        .transpose()?
                        .ok_or_else(|| invalid_range("source continuation ended early"))?;
                }
                let take = (stop_at - output.len()).min(response.pending.len());
                output.extend_from_slice(&response.pending.split_to(take));
                response.position += take as u64;
            }
            if response.position == response.end {
                // Complete range ownership includes its trailer/EOF validation.
                // Earlier delivered prefixes remain provisional streaming data.
                if !response.pending.is_empty() || response.body.next().await.transpose()?.is_some()
                {
                    return Err(invalid_range(
                        "source continuation exceeds requested length",
                    ));
                }
            } else {
                self.responses.push(response);
            }
        }
        Ok(output.freeze())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::{stream, FutureExt};
    use object_store::{memory::InMemory, path::Path, ObjectStoreExt};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    fn response_reader(
        body: BoxStream<'static, object_store::Result<Bytes>>,
    ) -> (Continuation, ObjectMeta) {
        let meta = ObjectMeta {
            location: Path::from("source"),
            size: 8,
            e_tag: Some("v1".into()),
            version: None,
            last_modified: std::time::UNIX_EPOCH.into(),
        };
        let result = super::super::validated_range_result(
            object_store::GetResult {
                payload: GetResultPayload::Stream(body),
                meta: meta.clone(),
                range: 0..8,
                attributes: Default::default(),
            },
            &meta,
            0..8,
        )
        .unwrap();
        (
            Continuation {
                responses: vec![Response {
                    position: 0,
                    end: 8,
                    body: result.into_stream(),
                    pending: Bytes::new(),
                    opened: Instant::now(),
                }],
            },
            meta,
        )
    }

    #[tokio::test]
    async fn prefixes_stream_but_terminal_errors_never_complete_a_range() {
        for chunks in [
            vec![
                Ok(Bytes::from_static(b"abcd")),
                Err(invalid_range("failed body")),
            ],
            vec![
                Ok(Bytes::from_static(b"abcd")),
                Ok(Bytes::from_static(b"efgh")),
                Err(invalid_range("failed trailer")),
            ],
            vec![
                Ok(Bytes::from_static(b"abcd")),
                Ok(Bytes::from_static(b"efg")),
            ],
            vec![
                Ok(Bytes::from_static(b"abcd")),
                Ok(Bytes::from_static(b"efghi")),
            ],
        ] {
            let (mut reader, meta) = response_reader(stream::iter(chunks).boxed());
            assert_eq!(
                reader.read(&InMemory::new(), &meta, 0..4).await.unwrap(),
                &b"abcd"[..]
            );
            assert!(reader.read(&InMemory::new(), &meta, 4..8).await.is_err());
            assert!(reader.responses.is_empty(), "failed response was retained");
        }
    }

    #[tokio::test]
    async fn old_response_is_dropped_before_polling_its_expired_body() {
        let (mut reader, _) = response_reader(stream::pending().boxed());
        reader.responses[0].opened = Instant::now() - RESPONSE_MAX_AGE;
        let store = InMemory::new();
        let path = Path::from("source");
        store
            .put(&path, Bytes::from_static(b"original").into())
            .await
            .unwrap();
        let meta = store.head(&path).await.unwrap();
        assert_eq!(
            reader.read(&store, &meta, 0..4).await.unwrap(),
            &b"orig"[..]
        );
        assert_eq!(reader.responses.len(), 1);
        assert!(reader.responses[0].opened.elapsed() < RESPONSE_MAX_AGE);
    }

    #[tokio::test]
    async fn paused_consumers_do_not_poll_ahead_and_pending_bytes_are_reused() {
        let polls = Arc::new(AtomicUsize::new(0));
        let count = polls.clone();
        let chunks = [Bytes::from_static(b"abcd"), Bytes::from_static(b"efgh")];
        let mut chunks = chunks.into_iter();
        let body = stream::poll_fn(move |_| {
            count.fetch_add(1, Ordering::SeqCst);
            std::task::Poll::Ready(chunks.next().map(Ok))
        })
        .boxed();
        let (mut reader, meta) = response_reader(body);
        assert_eq!(
            reader.read(&InMemory::new(), &meta, 0..2).await.unwrap(),
            &b"ab"[..]
        );
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert_eq!(
            reader.read(&InMemory::new(), &meta, 2..4).await.unwrap(),
            &b"cd"[..]
        );
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert_eq!(
            reader.read(&InMemory::new(), &meta, 4..8).await.unwrap(),
            &b"efgh"[..]
        );
        assert_eq!(polls.load(Ordering::SeqCst), 3); // two chunks and validated EOF
        assert!(reader.responses.is_empty());
    }

    #[test]
    fn cancelling_a_pending_read_drops_its_response_without_reinserting_it() {
        struct Dropped(Arc<AtomicUsize>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let guard = Dropped(drops.clone());
        let body = stream::poll_fn(move |_| {
            let _keep = &guard;
            std::task::Poll::Pending
        })
        .boxed();
        let (mut reader, meta) = response_reader(body);
        assert!(reader
            .read(&InMemory::new(), &meta, 0..4)
            .now_or_never()
            .is_none());
        assert!(reader.responses.is_empty());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn two_interleaved_forward_positions_reuse_bounded_response_owners() {
        let store = InMemory::new();
        let path = Path::from("source");
        let data: Bytes = (0..=255).collect::<Vec<u8>>().into();
        store.put(&path, data.clone().into()).await.unwrap();
        let meta = store.head(&path).await.unwrap();
        let mut reader = Continuation::default();
        for range in [0..8, 128..136, 8..16, 136..144, 32..40] {
            assert_eq!(
                reader.read(&store, &meta, range.clone()).await.unwrap(),
                data.slice(range.start as usize..range.end as usize)
            );
            assert!(reader.responses.len() <= RETAINED_RESPONSES);
        }
        assert_eq!(reader.responses[0].position, 144);
        assert_eq!(reader.responses[1].position, 40);
        assert_eq!(
            reader.read(&store, &meta, 250..256).await.unwrap(),
            data.slice(250..)
        );
    }

    #[tokio::test]
    async fn opening_a_new_position_rejects_replaced_source() {
        let store = InMemory::new();
        let path = Path::from("source");
        store
            .put(&path, Bytes::from_static(b"original").into())
            .await
            .unwrap();
        let meta = store.head(&path).await.unwrap();
        let mut reader = Continuation::default();
        assert_eq!(reader.read(&store, &meta, 0..2).await.unwrap(), &b"or"[..]);
        store
            .put(&path, Bytes::from_static(b"replaced").into())
            .await
            .unwrap();
        assert!(reader.read(&store, &meta, 5..7).await.is_err());
    }
}
