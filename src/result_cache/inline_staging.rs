//! Private, execution-owned inline-result journal. It has no catalog descriptors,
//! so neither another query nor another process can observe provisional results.
//! Reuse the cache staging directory and admission budget. Replay holds a bounded
//! publication batch (128 entries / 1 MiB, or one larger value), the next record,
//! and fixed-size I/O buffers. Dropping the journal removes its file.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

use crate::content_hash::sha256_context;
use tokio_util::sync::CancellationToken;

use super::*;

pub(crate) struct InlineStaging {
    cache: Arc<ResultCacheCore>,
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    bytes: u64,
    limit: u64,
    max_value: usize,
}

impl ResultCacheCore {
    pub(crate) fn stage_inline(self: &Arc<Self>) -> Option<InlineStaging> {
        let handle = self.handle.as_ref()?;
        let result = (|| -> Result<InlineStaging, String> {
            let txn = handle.env.read_txn().map_err(|e| e.to_string())?;
            let limit = budget_in_txn(handle, &txn)?.unwrap_or(u64::MAX);
            drop(txn);
            let path = self
                .new_staging_path()
                .ok_or("cache staging unavailable")?
                .with_extension("memo");
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| e.to_string())?;
            Ok(InlineStaging {
                cache: Arc::clone(self),
                path,
                writer: Some(BufWriter::with_capacity(64 * 1024, file)),
                bytes: 0,
                limit,
                max_value: 0,
            })
        })();
        match result {
            Ok(staging) => Some(staging),
            Err(error) => {
                self.record_error(format!("stage inline cache results: {error}"));
                None
            }
        }
    }
}

impl InlineStaging {
    /// Best-effort admission, like the durable cache. Never block inference on
    /// budget exhaustion, and never exceed the captured cache budget on disk.
    pub(crate) fn append(&mut self, codec: &str, entries: Vec<(EntryKey, Vec<u8>)>) -> bool {
        let result = (|| -> io::Result<()> {
            let codec_len =
                u16::try_from(codec.len()).map_err(|_| io::Error::other("cache codec too long"))?;
            for (key, value) in entries {
                // codec length + key + value length + record checksum.
                let size = 2 + 32 + 8 + 32 + u64::from(codec_len) + value.len() as u64;
                if size > self.limit.saturating_sub(self.bytes) {
                    continue;
                }
                let length = (value.len() as u64).to_le_bytes();
                let mut checksum = sha256_context();
                checksum.update(codec.as_bytes());
                checksum.update(&key);
                checksum.update(&length);
                checksum.update(&value);
                let writer = self.writer.as_mut().expect("open inline journal");
                writer.write_all(&codec_len.to_le_bytes())?;
                writer.write_all(&key)?;
                writer.write_all(&length)?;
                writer.write_all(checksum.finish().as_ref())?;
                writer.write_all(codec.as_bytes())?;
                writer.write_all(&value)?;
                self.bytes += size;
                self.max_value = self.max_value.max(value.len());
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.cache
                .record_error(format!("write inline cache staging: {error}"));
            return false;
        }
        true
    }

    /// Called only AFTER transport validation. Cancelled publication stops at
    /// the next record; already admitted records belong to a validated exchange.
    pub(crate) fn publish(mut self, stopped: &CancellationToken) {
        let result = (|| -> io::Result<()> {
            let writer = self.writer.as_mut().expect("open inline journal");
            writer.flush()?;
            let file = writer.get_mut();
            file.seek(SeekFrom::Start(0))?;
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            let mut remaining = self.bytes;
            let mut batch_codec = String::new();
            let mut batch = Vec::<(EntryKey, Vec<u8>)>::new();
            let mut batch_bytes = 0usize;
            let flush = |codec: &str, batch: &mut Vec<(EntryKey, Vec<u8>)>| {
                let refs: Vec<_> = batch
                    .iter()
                    .map(|(key, value)| (key, value.as_slice()))
                    .collect();
                self.cache.put_many_inline(codec, &refs);
                batch.clear();
            };
            while remaining > 0 && !stopped.is_cancelled() {
                let mut codec_len = [0; 2];
                let mut key = [0; 32];
                let mut length = [0; 8];
                let mut checksum = [0; 32];
                reader.read_exact(&mut codec_len)?;
                reader.read_exact(&mut key)?;
                reader.read_exact(&mut length)?;
                reader.read_exact(&mut checksum)?;
                let codec_len = usize::from(u16::from_le_bytes(codec_len));
                let value_len = usize::try_from(u64::from_le_bytes(length))
                    .map_err(|_| io::Error::other("invalid inline staging length"))?;
                let size = 74_u64 + codec_len as u64 + value_len as u64;
                if value_len > self.max_value || size > remaining {
                    return Err(io::Error::other("invalid inline staging record"));
                }
                let mut codec = vec![0; codec_len];
                let mut value = vec![0; value_len];
                reader.read_exact(&mut codec)?;
                reader.read_exact(&mut value)?;
                let mut hash = sha256_context();
                hash.update(&codec);
                hash.update(&key);
                hash.update(&length);
                hash.update(&value);
                if hash.finish().as_ref() != checksum {
                    return Err(io::Error::other("inline staging checksum mismatch"));
                }
                let codec = std::str::from_utf8(&codec)
                    .map_err(|_| io::Error::other("invalid inline staging codec"))?;
                if codec != batch_codec
                    || batch.len() >= 128
                    || batch_bytes.saturating_add(value.len()) > 1024 * 1024
                {
                    flush(&batch_codec, &mut batch);
                    batch_bytes = 0;
                    batch_codec = codec.to_owned();
                }
                batch_bytes += value.len();
                batch.push((key, value));
                remaining -= size;
            }
            if !stopped.is_cancelled() {
                flush(&batch_codec, &mut batch);
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.cache
                .record_error(format!("publish inline cache staging: {error}"));
        }
    }
}

impl Drop for InlineStaging {
    fn drop(&mut self) {
        // Close before unlinking, including on Windows. A partial write is never
        // admitted; stale-file cleanup handles a process crash before Drop.
        self.writer.take();
        if let Err(error) = fs::remove_file(&self.path) {
            if error.kind() != io::ErrorKind::NotFound {
                self.cache
                    .record_error(format!("remove inline cache staging: {error}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_staging_is_not_published_or_allowed_to_replace_valid_cache_entries() {
        for offset in [2, 34, 42, 74, 78] {
            let cache = super::super::tests::cache(&format!("corrupt-staging-{offset}"), None);
            let key = framed_key(b"staging-test", &[b"key"]);
            cache.put_inline("test", &key, b"previously validated");
            let mut staging = cache.stage_inline().unwrap();
            assert!(staging.append("test", vec![(key, b"fresh value".to_vec())]));
            staging.writer.as_mut().unwrap().flush().unwrap();
            // Corrupt key, length, checksum, codec and payload independently.
            let mut file = OpenOptions::new().write(true).open(&staging.path).unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.write_all(&[255]).unwrap();
            drop(file);
            staging.publish(&CancellationToken::new());
            assert_eq!(
                cache.get_inline("test", &key),
                Some(b"previously validated".to_vec())
            );
            assert!(cache
                .last_error
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .contains("staging"));
            assert_eq!(fs::read_dir(cache.root.join("staging")).unwrap().count(), 0);
        }
    }
}
