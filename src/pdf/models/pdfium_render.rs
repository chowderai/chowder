//! Pdfium rendering, text extraction and page operations using the library bundled
//! by pypdfium2, so both language bindings share the same geometry implementation.
//!
//! The process-global binding is never dropped, which would invalidate pypdfium2's
//! shared library. Native calls release the GIL while acquiring the shared re-entrant
//! `PDFIUM_LOCK` and retain that lock through pdfium-owned object teardown.

use std::sync::{Mutex, OnceLock};

use pdfium_render::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The process-global pdfium binding. Bound once from pypdfium2's libpdfium path and kept forever —
/// never dropped (its `Drop` would `FPDF_DestroyLibrary` the library pypdfium2 is still using).
static PDFIUM: OnceLock<(String, Pdfium)> = OnceLock::new();
/// Serializes every pdfium call AND every pdfium TEARDOWN (pdfium is not thread-safe, and
/// pdfium-render's `thread_safe` feature is a `Send`/`Sync` marker that locks nothing — so this is
/// the only serialization there is). Also serializes the one-time bind, so `PDFIUM.set` never races.
///
/// **Teardown counts.** A `PdfDocument`/`PdfPage` drop IS a pdfium call (`FPDF_CloseDocument` /
/// `FPDF_ClosePage`) and releases refcounts on globally-shared stock colorspaces, whose `RetainPtr`
/// counters are not atomic. So a leaf must let this guard drop LAST (declare it first; never release
/// it explicitly) — doing otherwise caused a use-after-free in pdfium's shared colorspaces.
///
/// **Waited for without the GIL.** The leaf functions, `PageTextSession`'s `new` / `close` / query
/// methods, and `PdfiumLockGuard::__enter__` run inside `py.detach`, so a thread blocked on this
/// lock never stalls the interpreter. (A Python `with pdfium_lock():` block does run Python, and so
/// holds the GIL, while it holds this lock — that is fine, because no waiter holds the GIL.) The
/// exception is `PageTextSession`'s `Drop` backstop, which has no `Python` token; production closes
/// explicitly. Nothing here acquires the GIL while waiting for this lock; keep it that way.
static PDFIUM_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    /// Re-entrancy depth of `PDFIUM_LOCK` on this thread. The Python-facing `PdfiumLockGuard`
    /// holds the lock across a `with` block that then makes native calls which lock internally;
    /// those re-enter instead of deadlocking, and the lock releases when the outermost guard drops.
    static PDFIUM_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Debug check that this thread holds no `PDFIUM_LOCK`. Long-lived pipeline workers run it before
/// each job: a job that leaked a guard would otherwise make every later job on that thread re-enter
/// a lock it never took.
pub(crate) fn debug_assert_unlocked() {
    debug_assert_eq!(
        PDFIUM_DEPTH.with(|d| d.get()),
        0,
        "a pipeline worker started a job while holding PDFIUM_LOCK"
    );
}

/// A held `PDFIUM_LOCK`, re-entrant per thread (see `PDFIUM_DEPTH`). Every pdfium call and teardown
/// in this module takes one; the Python `pdfium_lock()` context manager takes one through
/// `PdfiumLockGuard`, so Python-side pypdfium2 use and the native bridge serialize on ONE lock. (The
/// previous design had two — a Python `threading.Lock` around every native call site plus this
/// mutex inside — and stages queued on both: on a 552-page corpus the Python lock alone waited
/// 131 s against 44 s for this one.)
struct PdfiumGuard {
    /// The real guard, held by the outermost acquisition on this thread only (see `lock_pdfium`).
    _inner: Option<std::sync::MutexGuard<'static, ()>>,
}

// SAFETY: a `PdfiumGuard` never changes threads. The leaf functions create and drop one inline;
// `PdfiumLockGuard` is `unsendable` and drops its guard in `__exit__` on the thread that took it.
// The bound exists only because `Python::detach` requires its closure's return value to be `Send`,
// and that closure runs synchronously on the calling thread.
unsafe impl Send for PdfiumGuard {}

impl Drop for PdfiumGuard {
    fn drop(&mut self) {
        PDFIUM_DEPTH.with(|d| d.set(d.get() - 1));
        // `_inner` (the real guard, outermost only) drops after the depth update.
    }
}

fn lock_pdfium() -> PdfiumGuard {
    let depth = PDFIUM_DEPTH.with(|d| d.get());
    let inner = if depth == 0 {
        Some(PDFIUM_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        None
    };
    PDFIUM_DEPTH.with(|d| d.set(depth + 1));
    PdfiumGuard { _inner: inner }
}

/// The Python `pdfium_lock()` context manager's peer: holds `PDFIUM_LOCK` for a `with` block.
/// `unsendable` because a mutex guard must be released on the thread that took it, which a `with`
/// block guarantees. `__enter__` waits with the GIL released, so a blocked thread never stalls the
/// interpreter; the native calls made inside the block re-enter the lock on the same thread.
#[pyclass(unsendable)]
pub(crate) struct PdfiumLockGuard {
    guard: Option<PdfiumGuard>,
}

#[pymethods]
impl PdfiumLockGuard {
    #[new]
    fn new() -> Self {
        Self { guard: None }
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>, py: Python<'_>) -> PyResult<()> {
        if slf.guard.is_some() {
            return Err(PyRuntimeError::new_err(
                "PdfiumLockGuard is not re-enterable",
            ));
        }
        let guard = py.detach(lock_pdfium);
        slf.guard = Some(guard);
        Ok(())
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.guard = None;
        false
    }
}

/// Bind `pdfium-render` to the libpdfium at `lib_path` (pypdfium2's bundled `.dylib`) on first use.
/// The caller MUST hold `PDFIUM_LOCK`, so the `OnceLock::set` is race-free and single-bind.
fn get_or_bind(lib_path: &str) -> Result<&'static Pdfium, String> {
    if let Some((bound_path, pdfium)) = PDFIUM.get() {
        if bound_path != lib_path {
            return Err(format!(
                "PDFium is already bound to {bound_path:?}; cannot switch to {lib_path:?} in this process"
            ));
        }
        return Ok(pdfium);
    }
    let bindings = Pdfium::bind_to_library(lib_path)
        .map_err(|e| format!("pdfium: bind_to_library {lib_path}: {e:?}"))?;
    // pypdfium2 has already called FPDF_InitLibrary; pdfium's init is safe to enter again for our
    // read-only use, and we never DestroyLibrary (the process owns the lib for its lifetime).
    let _ = PDFIUM.set((lib_path.to_owned(), Pdfium::new(bindings)));
    Ok(&PDFIUM.get().expect("just set PDFIUM").1)
}

/// Render page 0 of a single-page PDF to an RGB bitmap at `scale` (= dpi/72; 2.0 at 144 DPI),
/// matching pypdfium2's `page.render(scale=scale).to_pil().convert("RGB")`. Returns
/// `(width_px, height_px, row-major RGB bytes)`.
fn render(lib_path: &str, bytes: &[u8], scale: f64) -> Result<(u32, u32, Vec<u8>), String> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path)?;
    let doc = pdfium
        .load_pdf_from_byte_slice(bytes, None)
        .map_err(|e| format!("pdfium: load: {e:?}"))?;
    let pages = doc.pages();
    let n = pages.len();
    if n != 1 {
        // Same single-page contract as rendering.py — DecomposeStage upstream has already split.
        return Err(format!("render expects single-page PDFs; got {n} pages"));
    }
    let page = pages.get(0).map_err(|e| format!("pdfium: page 0: {e:?}"))?;
    // Keep the guard until page/document Drop completes. Declaring it first gives
    // the required reverse-drop order; early unlock races pdfium’s non-atomic
    // shared resources and caused a CPDF_ColorSpace use-after-free.
    render_of(&page, scale)
}

/// `render` over an already-loaded page. The caller MUST hold `PDFIUM_LOCK`.
fn render_of(page: &PdfPage<'_>, scale: f64) -> Result<(u32, u32, Vec<u8>), String> {
    // Match pypdfium2's exact bitmap size: src = ceil(page_pt * scale) per axis (page.py:460-461),
    // swapped for a 90°/270° `/Rotate` (page.py:463). `scale_page_by_factor` rounds differently
    // (off-by-one), so pin the target dims explicitly. pdfium applies the page's own `/Rotate` at
    // render regardless, so no extra rotation in the config. (No render-time crop insets — those are
    // pypdfium2's optional `crop=`, unused by chowder's render path.)
    let w_pt = page.width().value as f64;
    let h_pt = page.height().value as f64;
    let mut tw = (w_pt * scale).ceil() as Pixels;
    let mut th = (h_pt * scale).ceil() as Pixels;
    let rotated = matches!(
        page.rotation()
            .map_err(|error| format!("pdfium: page rotation: {error:?}"))?,
        PdfPageRenderRotation::Degrees90 | PdfPageRenderRotation::Degrees270
    );
    if rotated {
        std::mem::swap(&mut tw, &mut th);
    }
    let config = PdfRenderConfig::new()
        .set_target_width(tw)
        .set_target_height(th)
        // pypdfium2's default render format is BGR (3-channel); pdfium-render defaults to BGRA. On a
        // page with transparency, BGRA keeps the alpha and `into_rgb8()` drops it WITHOUT compositing,
        // whereas BGR composites over the (opaque white) fill during render — the source of a 1-LSB
        // diff on such pages. Matching BGR makes the render bit-identical to pypdfium2.
        .set_format(PdfBitmapFormat::BGR);
    let bitmap = page
        .render_with_config(&config)
        .map_err(|e| format!("pdfium: render: {e:?}"))?;
    // FPDF_REVERSE_BYTE_ORDER already gives RGB bytes. Strip only stride padding;
    // converting through RGBA would make two unnecessary full-image passes under the lock.
    let (w, h) = (bitmap.width() as u32, bitmap.height() as u32);
    let raw = bitmap.as_raw_bytes();
    let row = w as usize * 3;
    let stride = if h == 0 { row } else { raw.len() / h as usize };
    if stride < row {
        return Err(format!(
            "pdfium: bitmap buffer too small: {} bytes for {w}x{h} RGB",
            raw.len()
        ));
    }
    let rgb = if stride == row {
        raw
    } else {
        let mut out = Vec::with_capacity(row * h as usize);
        for y in 0..h as usize {
            out.extend_from_slice(&raw[y * stride..y * stride + row]);
        }
        out
    };
    Ok((w, h, rgb))
}

/// A PDF affine matrix `(a, b, c, d, e, f)`: `x' = a·x + c·y + e`, `y' = b·x + d·y + f`.
type Mat6 = [f64; 6];
const IDENTITY: Mat6 = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// `inner` THEN `outer` (PDF row-vector `p·inner·outer`) — pushes a form's placement matrix onto its
/// children's accumulated transform. Byte-for-byte the `_compose` in `_pageobjects.py`.
fn compose(inner: Mat6, outer: Mat6) -> Mat6 {
    let [a1, b1, c1, d1, e1, f1] = inner;
    let [a2, b2, c2, d2, e2, f2] = outer;
    [
        a2 * a1 + c2 * b1,
        b2 * a1 + d2 * b1,
        a2 * c1 + c2 * d1,
        b2 * c1 + d2 * d1,
        a2 * e1 + c2 * f1 + e2,
        b2 * e1 + d2 * f1 + f2,
    ]
}

/// Axis-aligned bbox of `(l, b, r, t)` after `m` (all four corners transformed, so scale/rotate/skew
/// are handled). Identity short-circuits — matches `_transform_bounds`.
fn transform_bounds(m: Mat6, l: f64, b: f64, r: f64, t: f64) -> (f64, f64, f64, f64) {
    if m == IDENTITY {
        return (l, b, r, t);
    }
    let [a, mb, c, d, e, f] = m;
    let xs = [
        a * l + c * b + e,
        a * r + c * b + e,
        a * r + c * t + e,
        a * l + c * t + e,
    ];
    let ys = [
        mb * l + d * b + f,
        mb * r + d * b + f,
        mb * r + d * t + f,
        mb * l + d * t + f,
    ];
    let fold = |arr: [f64; 4], init: f64, f: fn(f64, f64) -> f64| arr.iter().copied().fold(init, f);
    (
        fold(xs, f64::INFINITY, f64::min),
        fold(ys, f64::INFINITY, f64::min),
        fold(xs, f64::NEG_INFINITY, f64::max),
        fold(ys, f64::NEG_INFINITY, f64::max),
    )
}

fn obj_matrix(obj: &PdfPageObject) -> Result<Mat6, String> {
    let m = obj
        .matrix()
        .map_err(|error| format!("pdfium: object matrix: {error:?}"))?;
    Ok([
        m.a() as f64,
        m.b() as f64,
        m.c() as f64,
        m.d() as f64,
        m.e() as f64,
        m.f() as f64,
    ])
}

/// Missing geometry is an API failure; a successfully read zero-area image is
/// valid but contributes neither an OCR region nor page coverage.
fn image_bounds(obj: &PdfPageObject, acc: Mat6) -> Result<Option<(f64, f64, f64, f64)>, String> {
    let q = obj
        .bounds()
        .map_err(|error| format!("pdfium: image bounds: {error:?}"))?;
    let bounds @ (l, b, r, t) = transform_bounds(
        acc,
        q.left().value as f64,
        q.bottom().value as f64,
        q.right().value as f64,
        q.top().value as f64,
    );
    Ok((r > l && t > b).then_some(bounds))
}

/// Recurse over `objs` (a page's or a form's object list) accumulating the ancestor-form matrix,
/// pushing every IMAGE object's page-space `(l, b, r, t)` bounds into `out`. Iteration is REVERSED to
/// reproduce `_pageobjects.py`'s LIFO-stack visit order exactly (so the emitted rect list is
/// list-identical, not just set-identical). Recursion (not an explicit stack) keeps each form alive
/// while its borrowed children are walked.
fn walk_image_rects<'a>(
    objs: impl Iterator<Item = PdfPageObject<'a>>,
    acc: Mat6,
    out: &mut Vec<(f64, f64, f64, f64)>,
) -> Result<(), String> {
    let mut items: Vec<PdfPageObject<'a>> = objs.collect();
    items.reverse();
    for obj in &items {
        match obj.object_type() {
            PdfPageObjectType::XObjectForm => {
                let child_acc = compose(obj_matrix(obj)?, acc);
                if let Some(form) = obj.as_x_object_form_object() {
                    walk_image_rects(form.iter(), child_acc, out)?;
                }
            }
            PdfPageObjectType::Image => {
                if let Some(bounds) = image_bounds(obj, acc)? {
                    out.push(bounds);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Page-space point bounds `(l, b, r, t)` of every embedded IMAGE object on page 0, form-placement
/// matrices composed — the pdfium half of `bitmap_rects.py::_extract_bitmap_rects` (Python keeps the
/// pt→px / CropBox conversion). Single-page contract, like render.
fn image_rects(lib_path: &str, bytes: &[u8]) -> Result<Vec<(f64, f64, f64, f64)>, String> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path)?;
    let doc = pdfium
        .load_pdf_from_byte_slice(bytes, None)
        .map_err(|e| format!("pdfium: load: {e:?}"))?;
    let pages = doc.pages();
    let n = pages.len();
    if n != 1 {
        return Err(format!(
            "image_rects expects single-page PDFs; got {n} pages"
        ));
    }
    let page = pages.get(0).map_err(|e| format!("pdfium: page 0: {e:?}"))?;
    // Teardown stays under the lock — see `render`. `page`/`doc` are live until return.
    image_rects_of(&page)
}

/// `image_rects` over an already-loaded page. The caller MUST hold `PDFIUM_LOCK`.
fn image_rects_of(page: &PdfPage<'_>) -> Result<Vec<(f64, f64, f64, f64)>, String> {
    let mut out = Vec::new();
    walk_image_rects(page.objects().iter(), IDENTITY, &mut out)?;
    Ok(out)
}

/// Python entry. `lib_path` = pypdfium2's bundled libpdfium;
/// `pdf_bytes` = the single-page PDF; `scale` = dpi/72. Returns `(w, h, rgb_bytes)`. Runs under
/// `py.detach` (GIL released) over owned copies, so nothing Python-borrowed crosses the boundary.
#[pyfunction]
pub(crate) fn pdfium_render_page<'py>(
    py: Python<'py>,
    lib_path: &str,
    pdf_bytes: &[u8],
    scale: f64,
) -> PyResult<(u32, u32, Bound<'py, PyBytes>)> {
    let bytes = pdf_bytes.to_vec();
    let lib_path = lib_path.to_string();
    let (w, h, rgb) = py
        .detach(move || render(&lib_path, &bytes, scale))
        .map_err(PyRuntimeError::new_err)?;
    Ok((w, h, PyBytes::new(py, &rgb)))
}

/// Python entry: page-space point bounds `(l, b, r, t)` of
/// every embedded image object on page 0, form matrices composed. GIL released over owned copies.
#[pyfunction]
pub(crate) fn pdfium_image_rects(
    py: Python<'_>,
    lib_path: &str,
    pdf_bytes: &[u8],
) -> PyResult<Vec<(f64, f64, f64, f64)>> {
    let bytes = pdf_bytes.to_vec();
    let lib_path = lib_path.to_string();
    py.detach(move || image_rects(&lib_path, &bytes))
        .map_err(PyRuntimeError::new_err)
}

/// The six pre-check signals `triage.py::_classify_from_stats` reads. Same object walk as
/// `image_rects` (form recursion, matrix-composed page-space bounds) but ACCUMULATING counts and the
/// image-area sum instead of collecting rects — counts/sums are order-independent, so no reverse.
#[derive(Default)]
struct PageStats {
    text_count: i64,
    image_count: i64,
    image_area_sum: f64,
    graphic_count: i64,
}

/// Walk `objs` (a page's or a form's list), recursing through forms with the accumulated matrix,
/// tallying object types and summing IMAGE areas in page space. Mirrors `_walk_page` +
/// `object_page_bounds`: a degenerate image bbox (after the transform) is dropped, like the Python.
fn walk_page_stats<'a>(
    objs: impl Iterator<Item = PdfPageObject<'a>>,
    acc: Mat6,
    s: &mut PageStats,
) -> Result<(), String> {
    for obj in objs {
        match obj.object_type() {
            PdfPageObjectType::XObjectForm => {
                let child_acc = compose(obj_matrix(&obj)?, acc);
                if let Some(form) = obj.as_x_object_form_object() {
                    walk_page_stats(form.iter(), child_acc, s)?;
                }
            }
            PdfPageObjectType::Text => s.text_count += 1,
            PdfPageObjectType::Image => {
                s.image_count += 1;
                if let Some((l, b, r, t)) = image_bounds(&obj, acc)? {
                    s.image_area_sum += (r - l) * (t - b);
                }
            }
            PdfPageObjectType::Path | PdfPageObjectType::Shading => s.graphic_count += 1,
            _ => {}
        }
    }
    Ok(())
}

/// `(text_count, image_count, image_area_sum, page_area, char_count, graphic_count, w_pt, h_pt)`
/// for page 0, one pdfium open. `page_area` is `w_pt × h_pt` (rotation-invariant, so no `/Rotate`
/// handling); `w_pt`/`h_pt` are the raw page size — the triage thumbnail's render scale is
/// `image_size / max(w_pt, h_pt)`, so Python needs them to render on the CNN path without re-reading
/// the page size itself. `char_count` is the textpage char count.
type PageStatsOut = (i64, i64, f64, f64, i64, i64, f64, f64);

/// Pre-check signals over an already-loaded page and textpage; caller holds `PDFIUM_LOCK`.
fn stats_of(page: &PdfPage<'_>, text: &PdfPageText<'_>) -> Result<PageStatsOut, String> {
    let w_pt = page.width().value as f64;
    let h_pt = page.height().value as f64;
    let mut s = PageStats::default();
    walk_page_stats(page.objects().iter(), IDENTITY, &mut s)?;
    let char_count = text.chars().len() as i64;
    Ok((
        s.text_count,
        s.image_count,
        s.image_area_sum,
        w_pt * h_pt,
        char_count,
        s.graphic_count,
        w_pt,
        h_pt,
    ))
}

// Keep the self-referential document/page pair loaded across region queries.
// Repeated FPDF_LoadPage reparses the content stream; the historical 200-PDF concurrent bench
// hit CPDF_Color::GetColorRef crashes on that full-pipeline path; the direct-entrypoint
// stress harness alone did not reproduce it.
// The document owns its bytes and borrows only process-global Pdfium.
self_cell::self_cell!(
    struct PageCell {
        owner: PdfDocument<'static>,
        #[covariant]
        dependent: HeldPage,
    }
);
type HeldPage<'a> = PdfPage<'a>;

/// The textpage cached across region queries. `PdfPageText<'a>` borrows the held `PdfPage`, which
/// lives at a stable heap address inside `PageCell` (self_cell boxes the owner/dependent pair), so
/// the borrow is sound for as long as the cell is alive and the text is dropped first. The `'static`
/// is a lie told only to store it beside the cell; see `region_text` and the drop order below.
struct CachedText(PdfPageText<'static>);

/// pdfium's per-char inputs to `CPDF_TextPage::GetTextByRect`: `m_Unicode`, `m_CharBox`, and the
/// origin's y, kept as the `f32` pdfium keeps them (`FPDFText_GetUnicode`, `FPDFText_GetCharBox`,
/// and `FPDFText_GetCharOrigin` return exactly these). One record per `FPDFText_CountChars` index
/// — generated line-break chars (point-sized boxes) included, because the algorithm below walks
/// every one of them.
#[derive(Clone, Copy)]
struct CharCell {
    unicode: u32,
    l: f32,
    b: f32,
    r: f32,
    t: f32,
    origin_y: f32,
}

/// A held-open page with lazily cached characters for repeated region-text queries.
/// Loading/indexing text for every region costs about 5 ms per query at roughly
/// 80 queries per page, so `PageCell` loads the page once and caches its characters.
///
/// Cache population and all pdfium calls take `PDFIUM_LOCK`. Later bounded-text
/// queries use cached characters without that lock, allowing assembly to run ONNX
/// between queries without holding the pdfium lock.
///
/// Do not mark the pyclass `unsendable`: Python GC can release it on a different
/// thread, which would make PyO3 abort. `PdfDocument` and `PdfPage` have `Send + Sync`
/// under pdfium-render's `thread_safe`
/// feature, but that feature adds no locking in 0.9.3. `PDFIUM_LOCK` is the only
/// serialization layer. Every pdfium call and page/document teardown, including
/// `close()` and `Drop`, must hold it to avoid races inside pdfium.

#[pyclass]
pub(crate) struct PageTextSession {
    // Declared BEFORE `cell`: struct fields drop in declaration order, so the textpage (which
    // borrows the page) is always released before the page it borrows. `close()`/`Drop` also do
    // this explicitly, under `PDFIUM_LOCK`, since `FPDFText_ClosePage` is a pdfium teardown.
    text: OnceLock<CachedText>,
    /// The page's char list, read once under the lock on the first region query; every query after
    /// that is answered from it without pdfium (see `bounded_text`).
    chars: OnceLock<Vec<CharCell>>,
    cell: Option<PageCell>,
}

#[pymethods]
impl PageTextSession {
    #[new]
    fn new(py: Python<'_>, lib_path: &str, pdf_bytes: Vec<u8>) -> PyResult<Self> {
        // Under `py.detach`, like the leaf functions: the document load waits for `PDFIUM_LOCK`
        // behind whichever stage holds it, and doing that with the GIL held stalled every Python
        // thread for the wait (measurable once triage and bitmap rects opened sessions too).
        let lib_path = lib_path.to_string();
        let cell = py
            .detach(move || -> Result<PageCell, String> {
                let _guard = lock_pdfium();
                let pdfium = get_or_bind(&lib_path)?;
                let doc = pdfium
                    .load_pdf_from_byte_vec(pdf_bytes, None)
                    .map_err(|e| format!("pdfium: load: {e:?}"))?;
                let n = doc.pages().len();
                if n != 1 {
                    return Err(format!(
                        "PageTextSession expects single-page PDFs; got {n} pages"
                    ));
                }
                // Load page 0 ONCE (still under the lock). `try_new` runs the closure synchronously.
                // The guard drops after the cell is built (reverse-drop order). Uniform with the leaf
                // functions: nothing pdfium-owned is torn down outside the lock.
                PageCell::try_new(doc, |doc| {
                    doc.pages()
                        .get(0)
                        .map_err(|e| format!("pdfium: page 0: {e:?}"))
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            text: OnceLock::new(),
            chars: OnceLock::new(),
            cell: Some(cell),
        })
    }

    /// Clean text inside `(l, b, r, t)` (pdfium POINT coords — the caller has already run
    /// `px_to_pt`): what `FPDFText_GetBoundedText` returns for that rectangle, computed from the
    /// page's char list with pdfium's own `GetTextByRect` rules (`bounded_text`). The char list is
    /// read once per session under `PDFIUM_LOCK`; no query after that touches pdfium or the lock,
    /// which is the point — assembly and table_grid issue ~9 queries per page, each a whole-page
    /// char walk inside pdfium (~4 ms on a 2 GHz Xeon, 9 ms under contention), and at eight pages
    /// in flight those walks serialized on the lock for ~17s of a 552-page corpus run. The caller
    /// does the control-char strip / symbol-font remap in Python. Closed sessions raise.
    fn region_text(&self, py: Python<'_>, l: f64, b: f64, r: f64, t: f64) -> PyResult<String> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        let chars = self.cached_chars(py, cell)?;
        Ok(bounded_text(chars, l, b, r, t))
    }

    /// `region_text` for many rectangles in one call. Same strings as calling `region_text` per
    /// rectangle, by construction. Closed sessions raise.
    fn region_texts(
        &self,
        py: Python<'_>,
        rects: Vec<(f64, f64, f64, f64)>,
    ) -> PyResult<Vec<String>> {
        self.region_texts_of(py, &rects)
    }

    /// Page 0's `(cropbox, rotation)` from the held page — the inputs `PageCoords` is built from —
    /// without a second document load.
    fn frame(&self, py: Python<'_>) -> PyResult<PageFrame> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        py.detach(|| {
            let _guard = lock_pdfium();
            frame_of(cell.borrow_dependent()).map_err(PyRuntimeError::new_err)
        })
    }

    /// The triage pre-check signals + raw page size from the held page. Builds
    /// and caches the textpage, so a later `region_text` on the same session reuses it.
    fn stats(&self, py: Python<'_>) -> PyResult<PageStatsOut> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        py.detach(|| {
            let _guard = lock_pdfium();
            let text = self.cached_text(cell)?;
            stats_of(cell.borrow_dependent(), text).map_err(PyRuntimeError::new_err)
        })
    }

    /// `pdfium_render_page` from the held page: `(w, h, rgb_bytes)` at `scale` = dpi/72.
    fn render<'py>(
        &self,
        py: Python<'py>,
        scale: f64,
    ) -> PyResult<(u32, u32, Bound<'py, PyBytes>)> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        let (w, h, rgb) = py
            .detach(|| {
                let _guard = lock_pdfium();
                render_of(cell.borrow_dependent(), scale)
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok((w, h, PyBytes::new(py, &rgb)))
    }

    /// `pdfium_image_rects` from the held page.
    fn image_rects(&self, py: Python<'_>) -> PyResult<Vec<(f64, f64, f64, f64)>> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        py.detach(|| {
            let _guard = lock_pdfium();
            image_rects_of(cell.borrow_dependent())
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// `pdfium_text_tokens` from the held page: geometry-bearing glyphs in render pixels at `dpi`
    /// plus the rendered page size, through the same `tokens_from` projection.
    fn text_tokens(
        &self,
        py: Python<'_>,
        dpi: f64,
    ) -> PyResult<(Vec<crate::pdf::parse::parse_types::TextToken>, i64, i64)> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        let (frame, recs) = py
            .detach(|| {
                let _guard = lock_pdfium();
                let page = cell.borrow_dependent();
                Ok::<_, String>((frame_of(page)?, chars_of(page)?))
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(tokens_from(frame, recs, dpi))
    }

    /// Explicit release (the Python `finally`'s peer): drop the textpage, then the page + document,
    /// all under the lock so `FPDFText_ClosePage`/`FPDF_ClosePage`/`FPDF_CloseDocument` serialize
    /// with any concurrent pdfium call. Idempotent.
    fn close(&mut self, py: Python<'_>) {
        if let Some(cell) = self.cell.take() {
            let text = self.text.take();
            // Detached like `new`: the teardown waits for the lock, and must not hold the GIL
            // while it does. Nothing Python is touched under the lock.
            py.detach(move || {
                let _guard = lock_pdfium();
                drop(text); // the textpage borrows the page: it goes first
                drop(cell); // drops the page then the document, both under the lock
            });
        }
    }
}

impl PageTextSession {
    /// Text of each `(l, b, r, t)` PDF-point rect from the cached char list, `GetTextByRect`'s own
    /// rules; the native grid orchestration calls this directly. A closed session raises.
    pub(crate) fn region_texts_of(
        &self,
        py: Python<'_>,
        rects: &[(f64, f64, f64, f64)],
    ) -> PyResult<Vec<String>> {
        let Some(cell) = self.cell.as_ref() else {
            return Err(PyRuntimeError::new_err("PageTextSession is closed"));
        };
        let chars = self.cached_chars(py, cell)?;
        Ok(py.detach(|| {
            rects
                .iter()
                .map(|&(l, b, r, t)| bounded_text(chars, l, b, r, t))
                .collect()
        }))
    }

    /// The session's textpage, built on first use. The caller MUST hold `PDFIUM_LOCK`: the build is
    /// a pdfium call, and holding the lock is what makes the `OnceLock::set` race-free.
    fn cached_text(&self, cell: &PageCell) -> PyResult<&PdfPageText<'static>> {
        if let Some(cached) = self.text.get() {
            return Ok(&cached.0);
        }
        let page = cell.borrow_dependent();
        let text = page
            .text()
            .map_err(|e| PyRuntimeError::new_err(format!("pdfium: textpage: {e:?}")))?;
        // SAFETY: `text` borrows `page`, which lives in `PageCell`'s heap allocation and is neither
        // moved nor dropped while `self.cell` is `Some`. `close()` and `Drop` release `self.text`
        // before the cell, under the lock, so the borrow never outlives the page. The lifetime
        // extension exists only to store the value.
        let text: PdfPageText<'static> =
            unsafe { std::mem::transmute::<PdfPageText<'_>, PdfPageText<'static>>(text) };
        let _ = self.text.set(CachedText(text));
        Ok(&self.text.get().expect("textpage was just cached").0)
    }

    /// The session's char list, read once: the textpage is built (or reused) and walked under the
    /// lock with the GIL released; later calls return the cached list without either.
    fn cached_chars(&self, py: Python<'_>, cell: &PageCell) -> PyResult<&[CharCell]> {
        if let Some(chars) = self.chars.get() {
            return Ok(chars);
        }
        let built = py.detach(|| {
            let _guard = lock_pdfium();
            let text = self.cached_text(cell)?;
            read_chars(text).map_err(PyRuntimeError::new_err)
        })?;
        let _ = self.chars.set(built);
        Ok(self.chars.get().expect("char list was just cached"))
    }
}

/// Every char's `m_Unicode` and `m_CharBox`, in `FPDFText_CountChars` order.
/// Successful empty boxes are valid; failed native reads must not become empty glyphs.
fn read_chars(text: &PdfPageText<'_>) -> Result<Vec<CharCell>, String> {
    text.chars()
        .iter()
        .map(|ch| {
            let (l, b, r, t) = ch
                .tight_bounds()
                .map(|rect| {
                    (
                        rect.left().value,
                        rect.bottom().value,
                        rect.right().value,
                        rect.top().value,
                    )
                })
                .map_err(|e| format!("pdfium: char {} tight bounds: {e:?}", ch.index()))?;
            Ok(CharCell {
                unicode: ch.unicode_value(),
                l,
                b,
                r,
                t,
                origin_y: ch
                    .origin_y()
                    .map_err(|e| format!("pdfium: char {} origin: {e:?}", ch.index()))?
                    .value,
            })
        })
        .collect()
}

/// `CFX_FloatRect::Normalize`: swap the edges so left <= right and bottom <= top.
fn normalized(l: f32, b: f32, r: f32, t: f32) -> (f32, f32, f32, f32) {
    (l.min(r), b.min(t), l.max(r), b.max(t))
}

/// `FPDFText_GetBoundedText` from the char list, step for step (`CPDF_TextPage::GetTextByRect`
/// over `GetTextByPredicate`):
///
/// - a char is taken when the (float) query rect and its normalized `m_CharBox` intersect with
///   positive area (`left < right && bottom < top`, so touching edges and the point-sized boxes of
///   generated line breaks do not count);
/// - a taken char appends its unicode; before it, `\r\n` is appended when the previous char was
///   untaken and not a space, the text so far is non-empty, and the char's origin y differs from
///   the y recorded at the last line feed (`posy`, initially 0 and updated only then);
/// - an untaken space directly after a taken char appends one space; any other untaken char arms
///   the line feed;
/// - the C API sizes the caller's buffer in code points and fills it with UTF-16LE, and
///   pdfium-render decodes that strictly (a lone surrogate makes the whole string empty) and trims
///   trailing NULs.
///
/// `tests/pdf/test_region_text_parity.py` and a corpus-wide check hold this to
/// the upstream PDFium API (the historical comparison agreed on 91,887 queries over 552 pages).
/// Non-BMP code points are the one place the two could differ (pdfium versions disagree on how
/// `ToUTF16LE` encodes them); none occur in the gate corpus.
fn bounded_text(chars: &[CharCell], l: f64, b: f64, r: f64, t: f64) -> String {
    let (rl, rb, rr, rt) = normalized(l as f32, b as f32, r as f32, t as f32);
    let mut code_points: Vec<u32> = Vec::new();
    let mut posy: f32 = 0.0;
    let mut contains_previous = false;
    let mut add_line_feed = false;
    for c in chars {
        let (cl, cb, cr, ct) = normalized(c.l, c.b, c.r, c.t);
        let (il, ib, ir, it) = (rl.max(cl), rb.max(cb), rr.min(cr), rt.min(ct));
        if il < ir && ib < it {
            if (posy - c.origin_y).abs() > 0.0 && !contains_previous && add_line_feed {
                posy = c.origin_y;
                if !code_points.is_empty() {
                    code_points.push(u32::from('\r'));
                    code_points.push(u32::from('\n'));
                }
            }
            contains_previous = true;
            add_line_feed = false;
            code_points.push(c.unicode);
        } else if c.unicode == u32::from(' ') {
            if contains_previous {
                code_points.push(u32::from(' '));
                contains_previous = false;
                add_line_feed = false;
            }
        } else {
            contains_previous = false;
            add_line_feed = true;
        }
    }
    if code_points.is_empty() {
        return String::new();
    }
    let mut units: Vec<u16> = Vec::with_capacity(code_points.len());
    for cp in &code_points {
        match char::from_u32(*cp) {
            Some(ch) if *cp > 0xFFFF => {
                let mut pair = [0u16; 2];
                units.extend_from_slice(ch.encode_utf16(&mut pair));
            }
            _ => units.push(*cp as u16),
        }
    }
    units.truncate(code_points.len());
    String::from_utf16(&units)
        .map(|text| text.trim_end_matches('\0').to_owned())
        .unwrap_or_default()
}

impl Drop for PageTextSession {
    fn drop(&mut self) {
        // If `close()` already ran, `cell` is None and this is a no-op. Otherwise close under the
        // lock so the page/document teardown can't race another pdfium call. No Python is touched
        // here, so Drop is safe off-GIL.
        if let Some(cell) = self.cell.take() {
            let _guard = lock_pdfium();
            drop(self.text.take());
            drop(cell);
        }
    }
}

/// One geometry-bearing glyph before pt→px projection: sanitized text, tight and loose PDF-point
/// boxes, font/style signals, angle, and render mode. Empty text is intentional for an undecodable
/// glyph whose geometry must survive sanitization.
type CharRec = (
    String,
    (f64, f64, f64, f64),
    (f64, f64, f64, f64),
    Option<i32>,
    String,
    f64,
    Option<i32>,
    bool,
);

/// Shared control/noncharacter policy for PDF glyphs, region text, and OCR output.
///
/// TAB/LF/CR are deliberately preserved by the sanitizer. Glyph normalization separately omits
/// every whitespace-only source record; keeping those policies distinct lets a non-whitespace
/// undecodable glyph retain its geometry even when its sanitized text becomes empty.
fn is_unsafe_pdf_text_char(c: char) -> bool {
    let cp = c as u32;
    (c.is_control() && !matches!(c, '\t' | '\n' | '\r'))
        || (0xFDD0..=0xFDEF).contains(&cp)
        || cp & 0xFFFE == 0xFFFE
}

fn sanitize_pdf_text(text: &mut String) {
    text.retain(|c| !is_unsafe_pdf_text_char(c));
}

/// Apply the token text policy once, before a glyph record crosses the native boundary.
///
/// Source-empty and whitespace-only records carry no segmentation signal under the established
/// token contract, so they are omitted. Any other record survives even when sanitization removes
/// all of its text: its geometry can still join the surrounding visible glyphs into the right word
/// or line. Clearing a whitespace-only sanitized remainder prevents mixed unsafe/whitespace source
/// text from creating an output-visible whitespace token.
fn normalize_pdf_glyph_text(mut text: String) -> Option<(String, bool)> {
    // `all()` deliberately handles the empty source too (vacuous truth).
    if text.chars().all(char::is_whitespace) {
        return None;
    }
    sanitize_pdf_text(&mut text);
    if text.chars().all(char::is_whitespace) {
        text.clear();
    }
    let sanitized = text.is_empty();
    Some((text, sanitized))
}

/// Sanitize region/OCR text with the same policy used by native glyph extraction. Python
/// re-exports this as `strip_control_nonchars`; the former regex remains only as a test oracle.
#[pyfunction]
pub(crate) fn pdfium_sanitize_text(mut text: String) -> String {
    sanitize_pdf_text(&mut text);
    text
}

/// Recover the RAW `FPDFText_GetFontWeight` int the Python path stores (pdfium-render wraps it in an
/// enum). The named 100–900 variants map to their value; `Custom(n)` carries any other; `-1`→`None`
/// (`from_pdfium` already dropped it), matching text.py's "weight `< 0` → None".
fn font_weight_raw(w: Option<PdfFontWeight>) -> Option<i32> {
    w.map(|w| match w {
        PdfFontWeight::Weight100 => 100,
        PdfFontWeight::Weight200 => 200,
        PdfFontWeight::Weight300 => 300,
        PdfFontWeight::Weight400Normal => 400,
        PdfFontWeight::Weight500 => 500,
        PdfFontWeight::Weight600 => 600,
        PdfFontWeight::Weight700Bold => 700,
        PdfFontWeight::Weight800 => 800,
        PdfFontWeight::Weight900 => 900,
        PdfFontWeight::Custom(n) => n as i32,
    })
}

fn rect_ltrb(r: &PdfRect) -> (f64, f64, f64, f64) {
    (
        r.left().value as f64,
        r.bottom().value as f64,
        r.right().value as f64,
        r.top().value as f64,
    )
}

fn rect_has_positive_area((l, b, r, t): (f64, f64, f64, f64)) -> bool {
    r > l && t > b
}

/// Return the geometry-bearing char records from an already-open page.
///
/// Text resolution matches `text.py` exactly on ALIGNED pages — the whole-page `FPDFText_GetText`
/// string sliced by the char's UTF-16 index, with `String::from_utf16` on a lone surrogate yielding
/// `""` (pdfium-render's `errors="ignore"` peer), so a non-BMP char's surrogate halves both drop out.
/// A page is "aligned" when the whole-page UTF-16 length equals `FPDFText_CountChars` (true on every
/// one of the 752 corpus pages). On the never-observed UNALIGNED page, per-char `unicode_string()`
/// (`GetUnicode`) is used instead — which can differ from `GetText` on noncharacters; a documented,
/// divergence unobserved in the measured corpus that replaced the old pypdfium2 per-char `get_text_range(i, 1)` walk. A
/// failed charbox read is an error. Source-empty and whitespace-only records
/// are also omitted. Any other glyph is retained even when unsafe text sanitizes to empty: its
/// geometry still carries word/line segmentation information even though its undecodable text must
/// never escape.
fn chars_of(page: &PdfPage<'_>) -> Result<Vec<CharRec>, String> {
    let text = page
        .text()
        .map_err(|e| format!("pdfium: textpage: {e:?}"))?;
    let utf16: Vec<u16> = text.all().encode_utf16().collect();
    let chars = text.chars();
    let aligned = utf16.len() == chars.len();
    let mut out = Vec::new();
    for ch in chars.iter() {
        let tight = ch
            .tight_bounds()
            .map_err(|e| format!("pdfium: char {} tight bounds: {e:?}", ch.index()))?;
        let loose = ch
            .loose_bounds()
            .map_err(|e| format!("pdfium: char {} loose bounds: {e:?}", ch.index()))?;
        let tight = rect_ltrb(&tight);
        let loose = rect_ltrb(&loose);
        if !rect_has_positive_area(tight) || !rect_has_positive_area(loose) {
            continue;
        }
        let raw_text = if aligned {
            utf16
                .get(ch.index())
                .and_then(|&u| String::from_utf16(&[u]).ok())
                .unwrap_or_default()
        } else {
            ch.unicode_string().unwrap_or_default()
        };
        let Some((text_s, sanitized)) = normalize_pdf_glyph_text(raw_text) else {
            continue;
        };
        out.push((
            text_s,
            tight,
            loose,
            font_weight_raw(ch.font_weight()),
            ch.font_name(),
            ch.angle_radians()
                .map_err(|e| format!("pdfium: char {} angle: {e:?}", ch.index()))?
                as f64,
            ch.render_mode().ok().map(|m| m as i32),
            sanitized,
        ));
    }
    Ok(out)
}

/// Split a range/list of page indices into standalone single-page PDF payloads, parsing
/// the parent once. Native create/copy/save preserves page content, though serialized
/// container bytes can differ.
///
/// The range — not one page per call — is the unit on purpose: the explode streams pages in chunks
/// of `EXPLODE_CHUNK_PAGES`, and the Python implementation opens the parent once per chunk. A
/// per-page entry point re-parses the whole parent for every page, which is invisible on the bench
/// (small documents) and quadratic on the 11k-page forms the streaming explode exists for.
fn split_pages(
    lib_path: &str,
    src_bytes: &[u8],
    page_indices: &[i32],
) -> Result<Vec<Vec<u8>>, String> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path)?;
    let src = pdfium
        .load_pdf_from_byte_slice(src_bytes, None)
        .map_err(|e| format!("pdfium: split load: {e:?}"))?;
    let mut out = Vec::with_capacity(page_indices.len());
    for &page_index in page_indices {
        let mut dest = pdfium
            .create_new_pdf()
            .map_err(|e| format!("pdfium: create: {e:?}"))?;
        dest.pages_mut()
            .copy_page_from_document(&src, page_index, 0)
            .map_err(|e| format!("pdfium: copy page {page_index}: {e:?}"))?;
        out.push(
            dest.save_to_bytes()
                .map_err(|e| format!("pdfium: save: {e:?}"))?,
        );
    }
    // Teardown stays under the lock — see `render`. `src` is live until return.
    Ok(out)
}

/// Python entry: pages `page_indices` of `pdf_bytes` as standalone single-page PDF bytes, parsing
/// the parent once. GIL released over owned copies.
#[pyfunction]
pub(crate) fn pdfium_split_pages<'py>(
    py: Python<'py>,
    lib_path: &str,
    pdf_bytes: &[u8],
    page_indices: Vec<i32>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let bytes = pdf_bytes.to_vec();
    let lib_path = lib_path.to_string();
    let out = py
        .detach(move || split_pages(&lib_path, &bytes, &page_indices))
        .map_err(PyRuntimeError::new_err)?;
    Ok(out.iter().map(|b| PyBytes::new(py, b)).collect())
}

/// CropBox `(l, b, r, t)` in PDF points + the page's normalized `/Rotate`, for page 0.
///
/// CropBox, not MediaBox: it is what pdfium's renderer actually rasterizes
/// (`CPDF_Page::UpdateDimensions` intersects the two), and pypdfium2's
/// `get_cropbox(fallback_ok=True)` returns MediaBox when no CropBox is defined — pdfium-render's
/// `frame_of` explicitly falls back after a `boundaries().crop()` error;
/// the fallback is owned by our helper rather than that accessor.
///
/// This is what let the sensor stages stop opening pypdfium2 just to read a coord frame: with it,
/// text extraction and the bitmap-rect walk are one native call each.
/// A page's coordinate frame: its CropBox `(l, b, r, t)` in PDF points and its normalized
/// `/Rotate` — the two reads `PageCoords` is built from.
type PageFrame = ((f64, f64, f64, f64), i32);

fn page_coords(lib_path: &str, src_bytes: &[u8]) -> Result<PageFrame, String> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path)?;
    let doc = pdfium
        .load_pdf_from_byte_slice(src_bytes, None)
        .map_err(|e| format!("pdfium: coords load: {e:?}"))?;
    let page = doc
        .pages()
        .get(0)
        .map_err(|e| format!("pdfium: coords page 0: {e:?}"))?;
    frame_of(&page)
}

/// Read the page frame without opening another document, so text-token extraction can obtain its
/// frame and char walk under one pdfium lifetime.
fn frame_of(page: &PdfPage<'_>) -> Result<PageFrame, String> {
    // pypdfium2's `get_cropbox(fallback_ok=True)`: pdfium returns false when no /CropBox is
    // defined, and the renderer then rasterizes the MediaBox. pdfium-render surfaces that as an
    // error rather than falling back, so the fallback is explicit here — without it every page
    // without an explicit CropBox (the common case) fails.
    let boundaries = page.boundaries();
    let b = match boundaries.crop() {
        Ok(c) => c.bounds,
        Err(_) => {
            boundaries
                .media()
                .map_err(|e| format!("pdfium: cropbox/mediabox: {e:?}"))?
                .bounds
        }
    };
    let rotation = match page
        .rotation()
        .map_err(|error| format!("pdfium: page rotation: {error:?}"))?
    {
        PdfPageRenderRotation::Degrees90 => 90,
        PdfPageRenderRotation::Degrees180 => 180,
        PdfPageRenderRotation::Degrees270 => 270,
        PdfPageRenderRotation::None => 0,
    };
    Ok((
        (
            b.left().value as f64,
            b.bottom().value as f64,
            b.right().value as f64,
            b.top().value as f64,
        ),
        rotation,
    ))
}

/// Page 0's frame and geometry-bearing chars from one pdfium open.
fn page_frame_and_chars(
    lib_path: &str,
    src_bytes: &[u8],
) -> Result<(PageFrame, Vec<CharRec>), String> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path)?;
    let doc = pdfium
        .load_pdf_from_byte_slice(src_bytes, None)
        .map_err(|e| format!("pdfium: load: {e:?}"))?;
    let pages = doc.pages();
    let n = pages.len();
    if n != 1 {
        return Err(format!(
            "page_frame_and_chars expects single-page PDFs; got {n} pages"
        ));
    }
    let page = pages.get(0).map_err(|e| format!("pdfium: page 0: {e:?}"))?;
    Ok((frame_of(&page)?, chars_of(&page)?))
}

/// Python entry: page 0's `(cropbox, rotation)` — the inputs `PageCoords` is built from.
#[pyfunction]
pub(crate) fn pdfium_page_coords(
    py: Python<'_>,
    lib_path: &str,
    pdf_bytes: &[u8],
) -> PyResult<PageFrame> {
    let bytes = pdf_bytes.to_vec();
    let lib_path = lib_path.to_string();
    py.detach(move || page_coords(&lib_path, &bytes))
        .map_err(PyRuntimeError::new_err)
}

/// Every geometry-bearing glyph on page 0 as a `TextToken`, projected into render pixels.
///
/// The sensor is one native call — coord frame, char walk, sanitization, whitespace policy and
/// projection — rather than a native walk wrapped in a second Python extraction implementation.
///
/// Per-char text is resolved and sanitized inside `chars_of` (aligned UTF-16 slice / unaligned
/// `unicode_string`). Non-whitespace unsafe text can become empty without dropping the record,
/// preserving the glyph's geometry for word and line segmentation; whitespace-only records remain
/// omitted.
#[pyfunction]
pub(crate) fn pdfium_text_tokens(
    py: Python<'_>,
    lib_path: &str,
    pdf_bytes: &[u8],
    dpi: f64,
) -> PyResult<(Vec<crate::pdf::parse::parse_types::TextToken>, i64, i64)> {
    let (frame, recs) = {
        let bytes = pdf_bytes.to_vec();
        let lib = lib_path.to_string();
        py.detach(move || page_frame_and_chars(&lib, &bytes))
            .map_err(PyRuntimeError::new_err)?
    };
    Ok(tokens_from(frame, recs, dpi))
}

/// The pt→px projection shared by every text-token entry point (bytes or held page): one
/// implementation of the coordinate frame, so FAST and HYBRID can never drift apart.
fn tokens_from(
    frame: PageFrame,
    recs: Vec<CharRec>,
    dpi: f64,
) -> (Vec<crate::pdf::parse::parse_types::TextToken>, i64, i64) {
    let ((crop_l, crop_b, crop_r, crop_t), rotation) = frame;
    let (cw, ch) = (crop_r - crop_l, crop_t - crop_b);
    let (a1, b1, c1, a2, b2, c2) = match rotation {
        90 => (0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
        180 => (-1.0, 0.0, cw, 0.0, 1.0, 0.0),
        270 => (0.0, -1.0, ch, -1.0, 0.0, cw),
        _ => (1.0, 0.0, 0.0, 0.0, -1.0, ch),
    };
    let scale = dpi / 72.0;
    let px = |l: f64, b: f64, r: f64, t: f64| -> (f64, f64, f64, f64) {
        let (u_l, u_r) = (l - crop_l, r - crop_l);
        let (v_b, v_t) = (b - crop_b, t - crop_b);
        let x0 = (a1 * u_l + b1 * v_b + c1) * scale;
        let x1 = (a1 * u_r + b1 * v_t + c1) * scale;
        let y0 = (a2 * u_l + b2 * v_b + c2) * scale;
        let y1 = (a2 * u_r + b2 * v_t + c2) * scale;
        (x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))
    };

    let mut out = Vec::with_capacity(recs.len());
    for (text, tight, loose, font_weight, font_name, angle, render_mode, sanitized) in recs {
        out.push(crate::pdf::parse::parse_types::TextToken {
            bbox: px(tight.0, tight.1, tight.2, tight.3),
            text,
            bbox_loose: Some(px(loose.0, loose.1, loose.2, loose.3)),
            font_weight: font_weight.map(|w| w as i64),
            // pdfium-render returns "" for both an empty name and no font info, and text.py's raw
            // FPDFText_GetFontInfo yields "" for an empty name too — so "" stays "", never None.
            font_name: Some(font_name),
            angle,
            text_render_mode: render_mode.map(|m| m as i64),
            sanitized,
        });
    }
    // The rendered frame's size in pixels, from the same CropBox the tokens were projected through.
    let (rw, rh) = if rotation == 90 || rotation == 270 {
        (ch, cw)
    } else {
        (cw, ch)
    };
    (
        out,
        (rw * scale).round() as i64,
        (rh * scale).round() as i64,
    )
}

enum PageCountPathError {
    Bind(String),
    Read(std::io::Error),
}

/// Probe the page count without reading the entire PDF into memory.
/// A readable malformed PDF returns None. Source-open errors remain distinct so
/// metadata scans can apply the same skip policy as the full parse feed.
fn page_count_path(
    lib_path: &str,
    path: &str,
    stop: tokio_util::sync::CancellationToken,
) -> Result<Option<usize>, PageCountPathError> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path).map_err(PageCountPathError::Bind)?;
    let reader = match crate::source_io::open_file_seekable(path, move || stop.is_cancelled()) {
        Ok(reader) => reader,
        Err(error) => return Err(PageCountPathError::Read(error)),
    };
    let out = match pdfium.load_pdf_from_reader(PdfBlockReader(reader), None) {
        Ok(doc) => Some(doc.pages().len() as usize),
        Err(_) => None,
    };
    Ok(out)
}

/// Python entry: page count of the PDF at `path`, or `None` if pdfium can't load it.
#[pyfunction]
pub(crate) fn pdfium_page_count_path(
    py: Python<'_>,
    lib_path: &str,
    path: &str,
) -> PyResult<Option<usize>> {
    let lib_path = lib_path.to_string();
    let path = path.to_string();
    crate::source_stop::detach_stoppable(py, move |stop| {
        page_count_path(&lib_path, &path, stop.clone())
    })?
    .map_err(|error| match error {
        PageCountPathError::Bind(message) => PyRuntimeError::new_err(message),
        PageCountPathError::Read(error) => error.into(),
    })
}

/// Pdfium's callback uses a boolean success contract, not Rust's short-read
/// contract. Reject premature EOF rather than claim a partial block is complete.
struct PdfBlockReader<R>(R);

impl<R: std::io::Read> std::io::Read for PdfBlockReader<R> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        self.0.read_exact(output)?;
        Ok(output.len())
    }
}

impl<R: std::io::Seek> std::io::Seek for PdfBlockReader<R> {
    fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
        self.0.seek(position)
    }
}

/// Page count of a PDF held in memory as BYTES — the decompose probe, which already has the parent
/// payload in hand (no path). Same `None`-means-unloadable contract as the path variant.
fn page_count_bytes(lib_path: &str, bytes: &[u8]) -> Result<Option<usize>, String> {
    let _guard = lock_pdfium();
    let pdfium = get_or_bind(lib_path)?;
    let out = match pdfium.load_pdf_from_byte_slice(bytes, None) {
        Ok(doc) => Some(doc.pages().len() as usize),
        Err(_) => None,
    };
    Ok(out)
}

/// Python entry: page count of a PDF from its bytes, or `None` if pdfium can't load it.
#[pyfunction]
pub(crate) fn pdfium_page_count_bytes(
    py: Python<'_>,
    lib_path: &str,
    pdf_bytes: &[u8],
) -> PyResult<Option<usize>> {
    let lib_path = lib_path.to_string();
    let bytes = pdf_bytes.to_vec();
    py.detach(move || page_count_bytes(&lib_path, &bytes))
        .map_err(PyRuntimeError::new_err)
}

#[cfg(test)]
mod tests {
    use super::{
        compose, normalize_pdf_glyph_text, rect_has_positive_area, sanitize_pdf_text,
        transform_bounds, IDENTITY,
    };

    #[test]
    fn pdf_block_callback_never_reports_a_partial_block_as_success() {
        use std::io::{Cursor, Read, Seek, SeekFrom};
        let mut reader = super::PdfBlockReader(Cursor::new(b"abc"));
        let mut output = [0; 4];
        assert_eq!(
            reader.read(&mut output).unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        reader.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(reader.read(&mut output[..3]).unwrap(), 3);
        assert_eq!(&output[..3], b"abc");
    }

    #[test]
    fn sanitizer_removes_unsafe_text_but_preserves_allowed_controls_and_scalars() {
        let mut text =
            String::from("\0\t\n\r\u{1f}\u{7f}\u{9f}\u{fdd0}\u{fffe}\u{1fffe}🙂\u{10fffd}");
        sanitize_pdf_text(&mut text);
        assert_eq!(text, "\t\n\r🙂\u{10fffd}");
    }

    #[test]
    fn glyph_text_policy_omits_source_empty_and_all_whitespace_records() {
        for raw in ["", " \t\n\r\u{a0}", "\u{b}", "\u{c}", "\u{85}"] {
            assert_eq!(normalize_pdf_glyph_text(raw.to_string()), None);
        }
    }

    #[test]
    fn glyph_text_policy_retains_non_whitespace_unsafe_geometry() {
        for raw in ["\0", "\u{2}", "\u{1f}", "\u{7f}", "\u{fdd0}", "\u{fffe}"] {
            assert_eq!(
                normalize_pdf_glyph_text(raw.to_string()),
                Some((String::new(), true))
            );
        }
        assert_eq!(
            normalize_pdf_glyph_text(" \u{2}\t".to_string()),
            Some((String::new(), true))
        );
        assert_eq!(
            normalize_pdf_glyph_text("A".to_string()),
            Some(("A".to_string(), false))
        );
    }

    #[test]
    fn glyph_geometry_requires_positive_finite_area() {
        assert!(rect_has_positive_area((0.0, 0.0, 1.0, 1.0)));
        assert!(!rect_has_positive_area((0.0, 0.0, 0.0, 1.0)));
        assert!(!rect_has_positive_area((0.0, 0.0, 1.0, 0.0)));
        assert!(!rect_has_positive_area((0.0, 0.0, f64::NAN, 1.0)));
    }

    #[test]
    fn compose_applies_inner_then_outer() {
        // Scaling the inner translation +(10, 20) by the outer ×2 gives (20, 40).
        let inner = [1.0, 0.0, 0.0, 1.0, 10.0, 20.0];
        let outer = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let [a, b, c, d, e, f] = compose(inner, outer);
        assert_eq!([a, b, c, d], [2.0, 0.0, 0.0, 2.0]);
        assert_eq!([e, f], [20.0, 40.0]);
    }

    #[test]
    fn transform_bounds_identity_is_passthrough() {
        assert_eq!(
            transform_bounds(IDENTITY, 1.0, 2.0, 3.0, 4.0),
            (1.0, 2.0, 3.0, 4.0)
        );
    }

    #[test]
    fn transform_bounds_scale_and_translate() {
        // The real form-matrix shape: scale (5.51, 2.72), translate (86.55, 289.15), applied to the
        // form-local image bounds (0, -5, 73, 72) → the page region (the nested-form-image case).
        let m = [5.51, 0.0, 0.0, 2.72, 86.55, 289.15];
        let (l, b, r, t) = transform_bounds(m, 0.0, -5.0, 73.0, 72.0);
        assert_eq!(
            [l.round(), b.round(), r.round(), t.round()],
            [87.0, 276.0, 489.0, 485.0]
        );
    }
}
