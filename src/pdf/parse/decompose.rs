//! Chunked, pull-driven PDF decomposition into page WorkUnits.
//!
//! Extract under the pdfium lock, release it before yielding, and retain only one chunk.
//! Holding the lock across downstream backpressure can deadlock other pdfium stages.
//! Large documents use synthetic shard parents; a single shard keeps parent_id == unit_id.
//!
//! Claim static quota up front so every child carries known truncation. Growable budgets
//! claim per chunk and wait for grants without truncating the document. On extraction
//! failure, refund unproduced claims and emit page-level errors for missing pages so the
//! reducer preserves total page count with placeholders.
//!
//! Read chunk size, patience and extraction callbacks freshly from Python: tests patch
//! these seams, and caching copies would bypass their failure/budget coverage.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::pdf::parse::parse_types::{
    new_unit_id, DetachedException, ErrorEnvelope, Page, WorkUnit,
};
use crate::pdf::parse::source_window::release_source;
use crate::pipeline_rt::{NativeStage, Routed};

/// Metadata keys — `chowder.pipeline.budget` and the decompose module's own.
const ROW_BUDGET_KEY: &str = "row_budget";
const EXPLODE_TRUNCATED_KEY: &str = "explode_truncated";
const EXPLODE_CEILING_KEY: &str = "explode_ceiling";
const DOC_PAGES_TOTAL_KEY: &str = "doc_pages_total";
const SHARD_PAGE_OFFSET_KEY: &str = "shard_page_offset";
const DOC_UNIT_ID_KEY: &str = "doc_unit_id";
const SHARD_INDEX_KEY: &str = "shard_index";
const DOC_SHARDS_KEY: &str = "doc_shards";
const SHARD_KEY_SEP: &str = "#s";

/// True if `err` is pypdfium2's `PdfiumError` — a file pdfium can't handle, i.e. a per-item data
/// failure. Deliberately narrow (bug #36): an `AttributeError` from pdfium API drift must propagate
/// loudly instead of being enveloped as "this document is bad".
pub(crate) fn is_pdfium_error(py: Python<'_>, err: &PyErr) -> bool {
    py.import("pypdfium2._helpers.misc")
        .and_then(|m| m.getattr("PdfiumError"))
        .map(|cls| err.is_instance(py, &cls))
        .unwrap_or(false)
}

/// A fresh `pypdfium2.PdfiumError(message)` as a `Py<PyAny>` — the exception an `ErrorEnvelope`
/// carries when the probe reports a file as unloadable by RETURN VALUE (`None`) rather than by
/// raising. The stages' error contract is written against this exact class (see `is_pdfium_error`),
/// so a per-item envelope must carry it, not a bare `RuntimeError`.
fn pdfium_error(py: Python<'_>, message: &str) -> PyResult<Py<PyAny>> {
    let cls = py
        .import("pypdfium2._helpers.misc")?
        .getattr("PdfiumError")?;
    Ok(cls.call1((message,))?.unbind())
}

/// Read an `i64` module constant fresh (see the module docs on why these are not cached).
fn module_int(py: Python<'_>, name: &str) -> PyResult<i64> {
    py.import(crate::python_bridge::decompose::MODULE)?
        .getattr(name)?
        .extract()
}

fn module_float(py: Python<'_>, name: &str) -> PyResult<f64> {
    py.import(crate::python_bridge::decompose::MODULE)?
        .getattr(name)?
        .extract()
}

/// Claim exactly `n` rows from a growable budget, BLOCKING until the grantor tops it up — a dynamic
/// budget paces the explode, it never truncates it. `false` means the run was cancelled mid-wait
/// (the partial claim is refunded and the caller abandons the parent).
///
/// The poll rides the pipeline's cancel-poll cadence; a wait that outlives `_PACED_PATIENCE_S` with
/// no grant self-funds the remainder. That valve is what keeps the explode live when the grantor is
/// itself waiting on rows only this claim can produce.
fn claim_paced(py: Python<'_>, budget: &Bound<'_, PyAny>, n: i64) -> PyResult<bool> {
    let patience = module_float(py, crate::python_bridge::decompose::PACED_PATIENCE_S)?;
    let cancel_mod = py.import(crate::python_bridge::cancel::MODULE)?;
    let poll: f64 = cancel_mod
        .getattr(crate::python_bridge::cancel::POLL_SECONDS)?
        .extract()?;

    let mut claimed: i64 = 0;
    let mut waited: f64 = 0.0;
    loop {
        let got: i64 = budget.call_method1("take", (n - claimed,))?.extract()?;
        claimed += got;
        if claimed >= n {
            return Ok(true);
        }
        if got > 0 {
            waited = 0.0;
        }
        if cancel_mod
            .call_method0(crate::python_bridge::cancel::IS_CANCELLED)?
            .extract::<bool>()?
        {
            budget.call_method1("refund", (claimed,))?;
            return Ok(false);
        }
        if waited >= patience {
            budget.call_method1("grant", (n - claimed,))?;
            continue;
        }
        let available: bool = budget
            .call_method1("wait_until_available", (poll,))?
            .extract()?;
        if !available {
            waited += poll;
        }
    }
}

/// Where an in-progress explode is in its life.
enum Phase {
    /// Producing pages, chunk by chunk.
    Running,
    /// A chunk extraction raised: emit an anchored page-level envelope for each unproduced page.
    Backfill {
        exception: Py<PyAny>,
        next: i64,
    },
    Done,
}

/// One document's in-progress explode. Holds only the CURRENT chunk's pages — never the document's.
struct Explode {
    payload: Py<PyAny>,
    budget: Option<Py<PyAny>>,
    paced: bool,
    stage_name: String,
    /// Pages to explode after the budget claim and the page cap.
    take: i64,
    n_shards: i64,
    shard_pages: i64,
    parent_unit_id: String,
    /// Inherited metadata every child gets a copy of; the shard keys are stamped onto it as
    /// shard boundaries are crossed.
    child_meta: Py<PyDict>,

    // Shard bookkeeping, recomputed only at boundaries — a doc this exists for can have 100k pages.
    cur_shard: i64,
    parent_key: String,
    shard_start: i64,
    fence: i64,

    /// The current chunk's pages, `(global index, single-page PDF bytes)`, not yet handed out.
    chunk: std::collections::VecDeque<(i64, Py<PyBytes>)>,
    next_chunk_start: i64,
    /// The in-flight chunk's paced claim, refunded if its extraction fails.
    pending_claim: i64,
    emitted: i64,
    phase: Phase,
}

impl Explode {
    /// Walk the shard bookkeeping to global page `i` — shared by the success path and the failure
    /// backfill, so the two cannot drift on shard identity.
    fn advance_shard(&mut self, py: Python<'_>, i: i64) -> PyResult<()> {
        let shard_idx = i / self.shard_pages;
        if shard_idx == self.cur_shard {
            return Ok(());
        }
        self.cur_shard = shard_idx;
        self.shard_start = shard_idx * self.shard_pages;
        self.fence = self.shard_pages.min(self.take - self.shard_start);
        if self.n_shards > 1 {
            self.parent_key = format!("{}{SHARD_KEY_SEP}{shard_idx}", self.parent_unit_id);
            // Typed shard identity for everything past the fence: consumers read these, never the key.
            let meta = self.child_meta.bind(py);
            meta.set_item(DOC_UNIT_ID_KEY, &self.parent_unit_id)?;
            meta.set_item(SHARD_INDEX_KEY, shard_idx)?;
        }
        Ok(())
    }

    /// One page child, fully anchored (parent key, sequence, fence, page_number) — the ONE
    /// construction the reducer's accounting depends on.
    fn child(&mut self, py: Python<'_>, i: i64, pdf_bytes: Py<PyBytes>) -> PyResult<Py<PyAny>> {
        self.advance_shard(py, i)?;
        let meta = self.child_meta.bind(py).copy()?;
        // 1-indexed and GLOBAL, on metadata so it survives the page->region->page grain round-trip
        // (a WorkUnit's `sequence` is re-set by every re-emit along the way).
        meta.set_item("page_number", i + 1)?;
        meta.set_item(SHARD_PAGE_OFFSET_KEY, self.shard_start)?;
        Ok(Py::new(
            py,
            WorkUnit {
                payload: Py::new(py, Page { pdf_bytes })?.into_any(),
                parent_id: self.parent_key.clone(),
                sequence: i - self.shard_start,
                total_in_parent: self.fence,
                metadata: meta.unbind(),
                unit_id: new_unit_id(py)?,
            },
        )?
        .into_any())
    }

    /// Extract the next chunk into `self.chunk`. Returns false once the document is exhausted.
    fn fetch_chunk(&mut self, py: Python<'_>) -> PyResult<bool> {
        if self.next_chunk_start >= self.take {
            return Ok(false);
        }
        let chunk_pages =
            module_int(py, crate::python_bridge::decompose::EXPLODE_CHUNK_PAGES)?.max(1);
        let start = self.next_chunk_start;
        let end = (start + chunk_pages).min(self.take);

        if self.paced {
            let budget = self.budget.as_ref().expect("paced implies a budget");
            if !claim_paced(py, budget.bind(py), end - start)? {
                self.phase = Phase::Done;
                return Ok(false);
            }
            self.pending_claim = end - start;
        }

        // The lock is held only for this call; pages are handed out after it returns.
        let extracted = py
            .import(crate::python_bridge::decompose::MODULE)?
            .call_method1(
                crate::python_bridge::decompose::EXTRACT_CHUNK_LOCKED,
                (self.payload.bind(py), start, end),
            );
        let pages: Vec<Py<PyBytes>> = match extracted {
            Ok(v) => v.extract()?,
            Err(err) if is_pdfium_error(py, &err) => {
                // Pages already handed out stay (the reducer's incomplete flush salvages them); the
                // unproduced claim is refunded so it funds the next parent.
                if let Some(budget) = &self.budget {
                    let refund = if self.paced {
                        self.pending_claim
                    } else {
                        self.take - self.emitted
                    };
                    budget.bind(py).call_method1("refund", (refund,))?;
                }
                self.phase = Phase::Backfill {
                    exception: err.value(py).clone().unbind().into_any(),
                    next: self.emitted,
                };
                return Ok(false);
            }
            Err(err) => return Err(err),
        };
        for (k, b) in pages.into_iter().enumerate() {
            self.chunk.push_back((start + k as i64, b));
        }
        self.next_chunk_start = end;
        Ok(true)
    }

    /// The next carrier this document produces, or `None` when it is finished.
    fn next(&mut self, py: Python<'_>) -> PyResult<Option<Routed>> {
        loop {
            match &mut self.phase {
                Phase::Done => return Ok(None),
                Phase::Backfill { exception, next } => {
                    if *next >= self.take {
                        self.phase = Phase::Done;
                        return Ok(None);
                    }
                    let i = *next;
                    *next += 1;
                    let exception = DetachedException::new(exception.bind(py).clone())?;
                    let empty = PyBytes::new(py, b"").unbind();
                    let item = self.child(py, i, empty)?;
                    let env = Py::new(
                        py,
                        ErrorEnvelope {
                            item,
                            exception,
                            stage_name: self.stage_name.clone(),
                        },
                    )?;
                    return Ok(Some((None, env.into_any())));
                }
                Phase::Running => {
                    if let Some((i, pdf_bytes)) = self.chunk.pop_front() {
                        let child = self.child(py, i, pdf_bytes)?;
                        self.emitted += 1;
                        return Ok(Some((None, child)));
                    }
                    if !self.fetch_chunk(py)? {
                        // Exhaustion ends the stream; cancellation/backfill re-dispatch through their phases.
                        if matches!(self.phase, Phase::Running) {
                            self.phase = Phase::Done;
                        }
                    }
                }
            }
        }
    }
}

/// Splits each input PDF into per-page `Page`s — streaming (chunked), sharded, budget-aware.
pub(crate) struct DecomposeStage {
    stage_name: String,
    /// `CHOWDER_SHARD_PAGES`, resolved once on first use (the Python `run()` read it once per run).
    shard_pages: Option<i64>,
    explode: Option<Explode>,
    /// A doc-level failure or an immediately-terminal parent produces at most one carrier.
    pending: Option<Routed>,
}

impl DecomposeStage {
    pub(crate) fn new(stage_name: String) -> Self {
        DecomposeStage {
            stage_name,
            shard_pages: None,
            explode: None,
            pending: None,
        }
    }

    /// Set up the explode for `parent`, or produce the one carrier a terminal outcome yields.
    fn begin(&mut self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<()> {
        let unit = item.cast::<WorkUnit>()?;
        let (payload, parent_unit_id, metadata) = {
            let u = unit.get();
            (
                u.payload.clone_ref(py),
                u.unit_id.clone(),
                u.metadata.bind(py).clone(),
            )
        };

        let budget = metadata.get_item(ROW_BUDGET_KEY)?;
        if let Some(b) = &budget {
            if b.getattr("spent")?.extract::<bool>()? {
                // Static quota spent forever — don't even open the parent. It produces nothing.
                return release_source(&metadata);
            }
        }

        // Probe xrefs cheaply. None means an unloadable file: reserve one failure row and
        // emit a fresh per-item PdfiumError without carrying a third-party exception across FFI.
        let probed = py
            .import(crate::python_bridge::pdfium::MODULE)?
            .call_method1(
                crate::python_bridge::pdfium::PAGE_COUNT,
                (payload.bind(py),),
            )?;
        let Some(total) = probed.extract::<Option<i64>>()? else {
            // The document failure occupies one result row even though no page count is known.
            if let Some(b) = &budget {
                let claimed = if b.getattr("growable")?.extract::<bool>()? {
                    claim_paced(py, b, 1)?
                } else {
                    b.call_method1("take", (1,))?.extract::<i64>()? != 0
                };
                if !claimed {
                    return release_source(&metadata);
                }
            }
            let exc = pdfium_error(py, "pdfium: could not open the document")?;
            let env = Py::new(
                py,
                ErrorEnvelope {
                    item: item.clone().unbind(),
                    exception: DetachedException::new(exc.into_bound(py))?,
                    stage_name: self.stage_name.clone(),
                },
            )?;
            self.pending = Some((None, env.into_any()));
            return Ok(());
        };

        let paced = match &budget {
            Some(b) => b.getattr("growable")?.extract::<bool>()?,
            None => false,
        };
        // A pushed structural predicate on the page_number column (`WHERE page_number <= k`) caps THIS document's
        // explode independently of the row budget. We keep the LEADING pages so the reducer's
        // cross-page boilerplate detection sees an unbroken prefix.
        let capped = match metadata.get_item(EXPLODE_CEILING_KEY)? {
            Some(c) => total.min(c.extract::<i64>()?).max(0),
            None => total,
        };
        let take = match (&budget, paced) {
            (Some(b), false) => b.call_method1("take", (capped,))?.extract::<i64>()?,
            _ => capped,
        };
        if take == 0 {
            // A zero-page or fully capped source has no pages and so no reducer output.
            return release_source(&metadata);
        }

        let shard_pages = match self.shard_pages {
            Some(n) => n,
            None => {
                let n: i64 = py
                    .import(crate::python_bridge::decompose::MODULE)?
                    .call_method0(crate::python_bridge::decompose::SHARD_PAGES)?
                    .extract()?;
                self.shard_pages = Some(n);
                n
            }
        };
        let n_shards = (take + shard_pages - 1) / shard_pages;
        if n_shards > 1 {
            py.import(crate::python_bridge::decompose::MODULE)?
                .getattr(crate::python_bridge::decompose::LOG)?
                .call_method1(
                "info",
                (
                    "chowder.pdf: sharding %d-page document into %d shards of \u{2264}%d pages \
                     (CHOWDER_SHARD_PAGES; doc-level completeness = count(*) vs pages_total)",
                    take,
                    n_shards,
                    shard_pages,
                ),
            )?;
        }

        // The budget + page-cap handles are stream plumbing, not page provenance — strip them so
        // the children (and the reducer) never carry them.
        let child_meta = metadata.copy()?;
        for key in [ROW_BUDGET_KEY, EXPLODE_CEILING_KEY] {
            if child_meta.contains(key)? {
                child_meta.del_item(key)?;
            }
        }
        if take < total {
            // Budget- or page-cap-truncated: mark EVERY child, since any page may be the one that
            // completes the reducer's buffer. The doc then emits `incomplete` and stays uncached.
            child_meta.set_item(EXPLODE_TRUNCATED_KEY, true)?;
        }
        child_meta.set_item(DOC_PAGES_TOTAL_KEY, total)?;
        child_meta.set_item(DOC_SHARDS_KEY, n_shards)?;

        self.explode = Some(Explode {
            payload,
            budget: budget.map(|b| b.unbind()),
            paced,
            stage_name: self.stage_name.clone(),
            take,
            n_shards,
            shard_pages,
            parent_key: parent_unit_id.clone(),
            parent_unit_id,
            child_meta: child_meta.unbind(),
            cur_shard: -1,
            shard_start: 0,
            fence: take,
            chunk: std::collections::VecDeque::new(),
            next_chunk_start: 0,
            pending_claim: 0,
            emitted: 0,
            phase: Phase::Running,
        });
        Ok(())
    }
}

impl NativeStage for DecomposeStage {
    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        self.begin(py, item)
    }

    fn poll(&mut self, py: Python<'_>) -> PyResult<Option<Routed>> {
        if let Some(routed) = self.pending.take() {
            return Ok(Some(routed));
        }
        let Some(explode) = self.explode.as_mut() else {
            return Ok(None);
        };
        match explode.next(py)? {
            Some(routed) => Ok(Some(routed)),
            None => {
                self.explode = None;
                Ok(None)
            }
        }
    }
}
