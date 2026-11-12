//! `BatchSpill` — spill `RecordBatch`es to a temp Arrow IPC file and re-read them, any number of times.
//!
//! The out-of-core kNN path (`operators::knn::run_spilled`) writes its input ONCE during the index
//! build, then re-reads the spill for the probe + emit passes — WITHOUT re-executing the plan (a
//! `RepartitionExec` in a file/remote scan is one-shot: re-`execute`ing it panics; see
//! `datafusion-inputs-not-re-executable`). The spill file is OURS, so re-reading it is safe and cheap,
//! and only the index (+ one batch) stays resident — the input lives on disk.
//!
//! Two deliberate choices:
//! - **DataFusion's `DiskManager`** owns the temp file (`create_tmp_file`), not a raw `temp_dir()` path:
//!   it honours a configured spill directory (so "out-of-core" can target a real disk, not a RAM-backed
//!   tmpfs), gives unique naming, and RAII-deletes on drop (no manual `remove_file`, safe off-GIL).
//! - **IPC STREAM format** (`StreamWriter`/`StreamReader`), not the FILE format: a `Dictionary`-encoded
//!   input column whose per-batch dictionaries differ round-trips here — `FileWriter` hard-errors on
//!   "dictionary replacement" (a `run_held` vs `run_spilled` asymmetry), `StreamWriter` allows it. We
//!   re-read sequentially every pass, so the stream format's lack of random seek costs nothing.

use std::fs::File;
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::Arc;

use datafusion::arrow::alloc::Allocation;
use datafusion::arrow::array::{ArrayRef, RecordBatch};
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::ipc::reader::{StreamDecoder, StreamReader};
use datafusion::arrow::ipc::writer::StreamWriter;
use datafusion::common::{DataFusionError, Result as DFResult};
use datafusion::execution::disk_manager::RefCountedTempFile;
use datafusion::execution::TaskContext;
use futures::Stream;
use memmap2::Mmap;

/// A sealed temp Arrow IPC stream file of spilled batches — re-readable per pass. The `RefCountedTempFile`
/// (from the session's `DiskManager`) deletes the file when this drops.
pub(crate) struct BatchSpill {
    temp: RefCountedTempFile,
}

impl BatchSpill {
    /// Start spilling: a writer streaming batches to a fresh DiskManager temp file (`schema` = the
    /// spilled batches' schema). Errors if the `DiskManager` is disabled.
    pub(crate) fn create(schema: &SchemaRef, ctx: &Arc<TaskContext>) -> DFResult<SpillWriter> {
        let temp = ctx
            .runtime_env()
            .disk_manager
            .create_tmp_file("kNN out-of-core spill")?;
        let file = File::create(temp.path()).map_err(|e| {
            DataFusionError::Execution(format!("kNN spill create {}: {e}", temp.path().display()))
        })?;
        let writer = StreamWriter::try_new(file, schema)?;
        Ok(SpillWriter {
            spill: BatchSpill { temp },
            writer,
        })
    }

    /// The spill file's path (for error messages).
    fn path(&self) -> &std::path::Path {
        self.temp.path()
    }

    /// Open the sealed temp file for a fresh read handle (each pass — probe, emit, mmap — gets its own).
    fn open_file(&self) -> DFResult<File> {
        File::open(self.temp.path()).map_err(|e| {
            DataFusionError::Execution(format!(
                "kNN spill open {}: {e}",
                self.temp.path().display()
            ))
        })
    }

    /// A fresh sequential reader over the spilled batches — one per pass (probe, emit).
    fn open_reader(&self) -> DFResult<StreamReader<File>> {
        StreamReader::try_new(self.open_file()?, None).map_err(DataFusionError::from)
    }

    /// Re-read the spill as a synchronous iterator of batches (for the in-line probe pass).
    pub(crate) fn read(&self) -> DFResult<impl Iterator<Item = DFResult<RecordBatch>>> {
        Ok(self
            .open_reader()?
            .map(|r| r.map_err(DataFusionError::from)))
    }
}

/// The write side: append batches, then `finish()` to seal the file and get the re-readable `BatchSpill`.
pub(crate) struct SpillWriter {
    spill: BatchSpill,
    writer: StreamWriter<File>,
}

impl SpillWriter {
    pub(crate) fn write(&mut self, batch: &RecordBatch) -> DFResult<()> {
        self.writer.write(batch).map_err(DataFusionError::from)
    }
    pub(crate) fn finish(mut self) -> DFResult<BatchSpill> {
        self.writer.finish().map_err(DataFusionError::from)?;
        Ok(self.spill)
    }
}

/// Re-read the spill as an async `Stream` (for the emit pass), holding the `Arc<BatchSpill>` in the
/// stream state so the temp file outlives the reader (deleted only when the stream drops). Reads are
/// synchronous file I/O: the owning kNN plan is isolated by NonblockingExecutionRule,
/// not declared an async/nonblocking source. Buffered reads use the OS page cache.
pub(crate) fn spill_stream(
    spill: Arc<BatchSpill>,
) -> DFResult<impl Stream<Item = DFResult<RecordBatch>> + Send> {
    let reader = spill.open_reader()?;
    Ok(futures::stream::unfold(
        (reader, spill),
        |(mut reader, spill)| async move {
            reader
                .next()
                .map(|r| (r.map_err(DataFusionError::from), (reader, spill)))
        },
    ))
}

/// Keeps a memory-map AND the temp file it maps alive for exactly as long as any Arrow `Buffer` sliced
/// from it is referenced — so the carried arrays are zero-copy VIEWS into the mmap'd pages, not heap
/// copies. Field order is load-bearing: `_mmap` drops FIRST (unmap), THEN `_spill` (which may delete the
/// file) — the only order valid on Windows, where a file backing an active mapping can't be deleted.
/// `Allocation` (arrow's custom-buffer-backer marker) has a blanket impl for every
/// `RefUnwindSafe + Send + Sync` type; `RefCountedTempFile` isn't `RefUnwindSafe` (interior mutability in
/// its temp-dir bookkeeping), so we wrap it in `AssertUnwindSafe` — sound here, as the mapping + file are
/// read-only with no invariant a caught panic could corrupt.
struct MmapHold {
    _mmap: Mmap,
    _spill: AssertUnwindSafe<Arc<BatchSpill>>,
}

/// Re-read a sealed carried spill as **mmap-backed, zero-copy** per-batch columns: memory-map the IPC
/// stream file and decode it with arrow's zero-copy [`StreamDecoder`], so the returned arrays reference
/// the mapped pages (file-backed, OS-evictable) instead of committed heap. Dictionaries round-trip
/// natively (stream format), so carried column TYPES are preserved end-to-end. This is what lets the
/// out-of-core `neighbors` gather hold the WHOLE relation's carried columns without re-materializing them
/// — the OS pages them in on the random `interleave` access and evicts them under pressure.
pub(crate) fn read_carried_mmap(spill: Arc<BatchSpill>) -> DFResult<Vec<Vec<ArrayRef>>> {
    Ok(map_and_decode(spill)?.0)
}

/// The mmap + decode, also returning the mapped region `(base_ptr_as_usize, len)` so a test can assert
/// every decoded buffer points INSIDE it (i.e. is genuinely a zero-copy view, not a heap copy).
fn map_and_decode(spill: Arc<BatchSpill>) -> DFResult<(Vec<Vec<ArrayRef>>, usize, usize)> {
    let spill_label = spill.path().display().to_string();
    let file = spill.open_file()?;
    // SAFETY: the spill file is OUR sealed, immutable temp file; `MmapHold` keeps both the mapping and
    // the file (`_spill`) alive for the lifetime of every buffer sliced from it.
    let mmap = unsafe { Mmap::map(&file) }
        .map_err(|e| DataFusionError::Execution(format!("carried mmap map: {e}")))?;
    let (base, len) = (mmap.as_ptr() as usize, mmap.len());
    if len == 0 {
        return Ok((Vec::new(), base, len));
    }
    // The owner keeps BOTH the mapping and the temp file alive for the buffers' lifetime (drop order:
    // unmap, then delete), so this is correct on Windows as well as Unix.
    let owner: Arc<dyn Allocation> = Arc::new(MmapHold {
        _mmap: mmap,
        _spill: AssertUnwindSafe(spill),
    });
    // SAFETY: `base`/`len` come from the live mmap now owned by `owner`, valid for `len` bytes as long as
    // `owner` (held by the resulting buffers) lives.
    let mut buf = unsafe {
        Buffer::from_custom_allocation(NonNull::new_unchecked(base as *mut u8), len, owner)
    };

    let mut decoder = StreamDecoder::new();
    let mut out: Vec<Vec<ArrayRef>> = Vec::new();
    while let Some(batch) = decoder.decode(&mut buf)? {
        out.push(batch.columns().to_vec());
    }
    // Call finish to reject partial IPC messages: decode returns None for both clean
    // EOF and truncated input, which would otherwise yield silently fewer batches.
    decoder.finish().map_err(|e| {
        DataFusionError::Execution(format!(
            "truncated/corrupt kNN spill file {spill_label}: {e}"
        ))
    })?;
    Ok((out, base, len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Array, Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};

    /// (b) The carried gather is MMAP-BACKED and zero-copy: every decoded buffer points INSIDE the mapped
    /// region (not a heap copy), and the values round-trip — including across a batch boundary.
    #[test]
    fn carried_spill_is_mmap_backed_zero_copy() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("t", DataType::Utf8, true),
        ]));
        let b0 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "bb"])) as ArrayRef,
            ],
        )
        .unwrap();
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![3])) as ArrayRef,
                Arc::new(StringArray::from(vec!["ccc"])) as ArrayRef,
            ],
        )
        .unwrap();

        let ctx = Arc::new(TaskContext::default());
        let mut w = BatchSpill::create(&schema, &ctx).unwrap();
        w.write(&b0).unwrap();
        w.write(&b1).unwrap();
        let spill = Arc::new(w.finish().unwrap());

        let (cols, base, len) = map_and_decode(spill).unwrap();

        assert_eq!(cols.len(), 2);
        let id0 = cols[0][0].as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(id0.values(), &[1, 2]);
        let t1 = cols[1][1].as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(t1.value(0), "ccc");

        // (b) zero-copy: every value buffer of every decoded array lives INSIDE the mmap region.
        let mut checked = 0usize;
        for batch in &cols {
            for arr in batch {
                for b in arr.to_data().buffers() {
                    let p = b.as_ptr() as usize;
                    assert!(
                        p >= base && p < base + len,
                        "buffer {p:#x} is OUTSIDE the mmap [{base:#x}, {:#x}) — a heap copy, not zero-copy",
                        base + len
                    );
                    checked += 1;
                }
            }
        }
        assert!(
            checked >= 3,
            "expected to check several buffers, got {checked}"
        );
    }
}
