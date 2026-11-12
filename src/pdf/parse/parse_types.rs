//! Native parse data types exposed to Python as `#[pyclass]` structs.
//!
//! Python stages use attribute access; native stages and batch assembly read the same
//! structs without marshalling. Derived values and sequence/mapping views are immutable.
//! Constructors snapshot collections; `.replace(...)` creates updated values.
//! `WorkUnit.metadata` is the mutable exception.
//!
//! [`parse_type!`] derives constructors, getters, equality, hashing and repr from one
//! field list, keeping those operations consistent as fields are added.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAnyMethods, PyTuple};
use pyo3::{Borrowed, IntoPyObjectExt};

/// A bbox as Python sees it: a four-edge tuple: BBoxPx uses `(l, t, r, b)`, BBoxPt `(l, b, r, t)`.
/// (`BBoxPx`/`BBoxPt` are `NewType`s over a tuple,
/// erased at runtime), stored unboxed in Rust so native consumers read it without touching Python.
type BBox = (f64, f64, f64, f64);

/// How a natively-stored field is handed to Python.
///
/// Every Python-facing view of a field — the getter, `__eq__`, `__hash__`, `__repr__` — goes through
/// this ONE conversion, so a type can never expose a field one way and compare it another.
pub(crate) trait PyField {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;

    fn to_pickle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_py(py)
    }
}

macro_rules! impl_py_field_copy {
    ($($t:ty),* $(,)?) => { $(
        impl PyField for $t {
            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                (*self).into_bound_py_any(py)
            }
        }
    )* };
}

impl_py_field_copy!(bool, i64, f64, BBox);

impl PyField for String {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_str().into_bound_py_any(py)
    }
}

impl<T: PyField> PyField for Option<T> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Some(v) => v.to_py(py),
            None => Ok(py.None().into_bound(py)),
        }
    }
}

/// An opaque Python value (a `PageClass`/`LayoutLabel` enum member, a PIL image) — held as-is, so
/// the dataclass's exact identity, repr, and equality carry over untouched. Types that stay Python
/// for now sit behind this; each becomes a real Rust representation as its stage goes native.
impl PyField for Py<PyAny> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.bind(py).clone())
    }
}

/// An `ErrorEnvelope`'s exception, held without the tracebacks that would pin its stack.
///
/// A traceback's frames link to their callers (`f_back`), so an exception that kept one keeps
/// every frame of the failing call's stack alive, locals included. When one of those callers holds
/// the envelope in a local (assembly collecting a nested `TableStage.run` into a list), envelope,
/// exception, traceback and frame form a cycle through this pyclass, which the cycle collector
/// cannot traverse, so nothing ever frees it. The frame's carriers then keep their source
/// admission credits for the life of the process, and a parse stalls once every credit is held.
///
/// Downstream reads only the exception's type and message ([`ErrorEnvelope::failure_message`],
/// the TATR warning's repr, the producer's log line), so the tracebacks are dropped where the
/// envelope is built. Each exception's own frames are kept first as a note on it, so a developer
/// who prints it (or a fatal re-raise from `DrivePipeline`) still sees where it came from; notes
/// appear in neither `str` nor `repr`.
///
/// This mutates the exception in place, and every exception reachable from it: its
/// `__cause__`/`__context__` ancestors and an exception group's members. They are the objects
/// that hold the frames, and the envelope's `exception` must stay the caller's own object
/// (`envelope.exception is exc`). Detaching is best effort: an exception that refuses an attribute
/// keeps it, rather than turning a page error into a fatal one.
pub(crate) struct DetachedException(Py<PyAny>);

impl DetachedException {
    pub(crate) fn new(exception: Bound<'_, PyAny>) -> PyResult<Self> {
        let py = exception.py();
        let mut pending = vec![exception.clone()];
        let mut seen = std::collections::HashSet::new();
        while let Some(current) = pending.pop() {
            if current.is_none()
                || !seen.insert(current.as_ptr())
                || !current.is_instance_of::<pyo3::exceptions::PyBaseException>()
            {
                continue;
            }
            Self::note_traceback(&current);
            let _ = current.setattr(pyo3::intern!(py, "__traceback__"), py.None());
            for linked in ["__cause__", "__context__"] {
                if let Ok(next) = current.getattr(linked) {
                    pending.push(next);
                }
            }
            if current.is_instance_of::<pyo3::exceptions::PyBaseExceptionGroup>() {
                if let Ok(members) = current
                    .getattr(pyo3::intern!(py, "exceptions"))
                    .and_then(|members| members.try_iter()?.collect::<PyResult<Vec<_>>>())
                {
                    pending.extend(members);
                }
            }
        }
        Ok(Self(exception.unbind()))
    }

    /// Keep an exception's own frames as a note before they go. Every reachable exception is
    /// noted separately (an unraised group has no traceback while its members do), with only its
    /// own frames, so printing the outermost one shows each exactly once. Only an exception that
    /// still has a traceback gets a note, so one shared by several envelopes is noted once.
    fn note_traceback(exception: &Bound<'_, PyAny>) {
        let py = exception.py();
        let Ok(traceback) = exception.getattr(pyo3::intern!(py, "__traceback__")) else {
            return;
        };
        if traceback.is_none() {
            return;
        }
        let text = py
            .import("traceback")
            .and_then(|module| module.call_method1("format_tb", (traceback,)))
            .and_then(|lines| lines.extract::<Vec<String>>());
        if let Ok(lines) = text {
            let _ = exception.call_method1(
                pyo3::intern!(py, "add_note"),
                (format!(
                    "Traceback when the page failed:\n{}",
                    lines.concat().trim_end()
                ),),
            );
        }
    }

    pub(crate) fn bind<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        self.0.bind(py)
    }

    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Py<PyAny> {
        self.0.clone_ref(py)
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for DetachedException {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Self::new(obj.to_owned())
    }
}

impl PyField for DetachedException {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.0.bind(py).clone())
    }
}

/// Retain the Python bytes object without copying the single-page PDF.
impl PyField for Py<pyo3::types::PyBytes> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.bind(py).clone().into_any())
    }
}

/// A natively-stored sequence field, exposed as an immutable Python tuple.
///
/// The view is built once and memoized. That is not a micro-optimization: a plain rebuild-per-get
/// turns what was a dataclass slot read into an O(n) allocation, and these fields hold whole pages of
/// data. MEASURED on `TextLine.chars` before this existed — 510ns at n=10, 4.9µs at n=100, 49µs at
/// n=1000, against a flat ~16ns for the dataclass. (Contrast `TextToken`, where a per-instance
/// `PyOnceLock` was tried and reverted: there the payload is one 4-tuple and the cell costs more than
/// it saves. The rule that falls out: memoize sequences, rebuild scalars.) The immutable view
/// cannot diverge from the native items; callers update the enclosing value through `.replace`.
///
/// Native consumers bypass Python entirely — `Seq<T>` derefs to `&[T]`.
pub(crate) struct Seq<T> {
    items: Vec<T>,
    view: PyOnceLock<Py<PyAny>>,
}

impl<T> Seq<T> {
    pub(crate) fn new(items: Vec<T>) -> Self {
        Seq {
            items,
            view: PyOnceLock::new(),
        }
    }

    /// The `field(default_factory=list)` / empty-tuple default of the dataclasses.
    pub(crate) fn empty() -> Self {
        Seq::new(Vec::new())
    }
}

impl<T> std::ops::Deref for Seq<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items
    }
}

impl<'a, 'py, T> FromPyObject<'a, 'py> for Seq<T>
where
    Vec<T>: FromPyObject<'a, 'py>,
{
    type Error = <Vec<T> as FromPyObject<'a, 'py>>::Error;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Vec::<T>::extract(obj).map(Seq::new)
    }
}

impl<T: PyField> PyField for Seq<T> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let view = self.view.get_or_try_init(py, || {
            let items: Vec<Bound<'py, PyAny>> = self
                .items
                .iter()
                .map(|v| v.to_py(py))
                .collect::<PyResult<_>>()?;
            Ok::<_, PyErr>(PyTuple::new(py, items)?.into_any().unbind())
        })?;
        Ok(view.bind(py).clone())
    }
}

/// A MUTABLE Python dict held as-is — `WorkUnit.metadata`, which stages write to. Distinct from
/// [`Map`]: that one owns its entries natively and memoizes a read-only view, which is right for
/// derived data and wrong for a bag the pipeline annotates in flight.
impl PyField for Py<pyo3::types::PyDict> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.bind(py).clone().into_any())
    }
}

/// A natively-stored mapping field, exposed as a memoized read-only mapping — the `Seq` story for the
/// `cell_text` maps, including the insertion-order preservation a `HashMap` would lose (Python dicts
/// are ordered, and that order reaches `repr` and any iteration).
pub(crate) struct Map<K, V> {
    entries: Vec<(K, V)>,
    view: PyOnceLock<Py<pyo3::types::PyMappingProxy>>,
}

impl<K, V> Map<K, V> {
    pub(crate) fn new(entries: Vec<(K, V)>) -> Self {
        Map {
            entries,
            view: PyOnceLock::new(),
        }
    }
}

impl<K, V> std::ops::Deref for Map<K, V> {
    type Target = [(K, V)];
    fn deref(&self) -> &[(K, V)] {
        &self.entries
    }
}

impl<'a, 'py, K, V> FromPyObject<'a, 'py> for Map<K, V>
where
    K: for<'b> FromPyObject<'b, 'py, Error = PyErr>,
    V: for<'b> FromPyObject<'b, 'py, Error = PyErr>,
{
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        use pyo3::types::PyMappingMethods;
        let mapping = obj.cast::<pyo3::types::PyMapping>()?;
        Ok(Map::new(mapping.items()?.extract()?))
    }
}

impl<K: PyField, V: PyField> PyField for Map<K, V> {
    fn to_pickle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // The constructor snapshots mappings; serialize a plain copy, never expose the
        // proxy's backing dictionary as mutable public state.
        self.to_py(py)?.call_method0("copy")
    }

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let view = self.view.get_or_try_init(py, || {
            let dict = pyo3::types::PyDict::new(py);
            for (k, v) in &self.entries {
                dict.set_item(k.to_py(py)?, v.to_py(py)?)?;
            }
            Ok::<_, PyErr>(pyo3::types::PyMappingProxy::new(py, dict.as_mapping()).unbind())
        })?;
        Ok(view.bind(py).clone().into_any())
    }
}

impl<K: PyField, V: PyField> PyField for (K, V) {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyTuple::new(py, [self.0.to_py(py)?, self.1.to_py(py)?])?.into_any())
    }
}

/// Derive a frozen-dataclass-equivalent `#[pyclass]` from one field list.
///
/// Fields are `name: RustType` with an optional `= default` (a Rust expression, which pyo3 renders
/// into the Python signature — `None` / `false` / `0.0` print as the dataclass's own defaults). The
/// field ORDER is the dataclass's: it drives the positional constructor, the `repr`, and the hash.
///
/// `name: Type; factory` is the `field(default_factory=...)` form: the Python-visible default is
/// `None` and `factory(py)` runs per instance. Needed because a fresh `metadata` dict and a fresh
/// `unit_id` UUID must not be shared between units — a shared default here is the classic
/// mutable-default bug, and dataclasses reject it for exactly that reason.
macro_rules! parse_type {
    // A factory field's Python-visible default is None; its ctor arg is Option<T>, materialized
    // per instance by the factory.
    // (`;` rather than a nicer marker: macro_rules only allows `=>`, `,` or `;` after a `ty` or
    // `expr` fragment.)
    (@none $factory:path) => { None };
    (@arg $ty:ty, $factory:path) => { Option<$ty> };
    (@arg $ty:ty) => { $ty };
    (@val $py:ident, $field:ident, $factory:path) => {
        match $field { Some(value) => value, None => $factory($py)? }
    };
    (@val $py:ident, $field:ident) => { $field };
    (
        $(#[$meta:meta])*
        $name:ident {
            $(
                $(#[$fmeta:meta])*
                $field:ident : $ty:ty $(= $default:expr)? $(; $factory:path)?
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[pyclass(frozen, module = "chowder._native", skip_from_py_object)]
        pub(crate) struct $name {
            $($(#[$fmeta])* pub(crate) $field: $ty,)*
        }

        impl $name {
            /// The field tuple, exactly as the dataclass's own `__eq__`/`__hash__`/`__repr__` see it.
            fn fields_tuple<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                let items: Vec<Bound<'py, PyAny>> = vec![$(PyField::to_py(&self.$field, py)?),*];
                Ok(PyTuple::new(py, items)?.into_any())
            }
        }

        /// Nesting: a parse type held by another one is shared by reference, so a `TableGrid` with
        /// 500 cells doesn't deep-copy them and Python gets back the objects it passed in.
        impl PyField for Py<$name> {
            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                Ok(self.bind(py).clone().into_any())
            }
        }

        #[pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = ($($field $(= $default)? $(= parse_type!(@none $factory))?),*))]
            // The arity IS the dataclass's field count — a builder would break the drop-in contract.
            #[allow(clippy::too_many_arguments, unused_variables)]
            fn new(
                py: Python<'_>,
                $($field: parse_type!(@arg $ty $(, $factory)?)),*
            ) -> PyResult<Self> {
                Ok(Self { $($field: parse_type!(@val py, $field $(, $factory)?)),* })
            }

            $(
                #[getter]
                fn $field<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                    PyField::to_py(&self.$field, py)
                }
            )*

            /// Dataclass-style replacement for a pyclass, with named fields overridden.
            ///
            /// The stdlib helper requires `__dataclass_fields__`; these native classes instead
            /// accept keyword overrides here. Unknown fields raise `TypeError` in the constructor.
            #[pyo3(signature = (**changes))]
            fn replace<'py>(
                slf: &Bound<'py, Self>,
                changes: Option<&Bound<'py, pyo3::types::PyDict>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let py = slf.py();
                let this = slf.get();
                let kwargs = pyo3::types::PyDict::new(py);
                $( kwargs.set_item(stringify!($field), PyField::to_py(&this.$field, py)?)?; )*
                if let Some(changes) = changes {
                    kwargs.update(changes.as_mapping())?;
                }
                slf.get_type().call((), Some(&kwargs))
            }

            /// Field-based equality, matching the frozen dataclass. A non-`Self` compares unequal
            /// (unlike dataclass NotImplemented, which can invoke the other operand's equality).
            fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
                match other.cast::<$name>() {
                    Ok(o) => self.fields_tuple(py)?.eq(o.get().fields_tuple(py)?),
                    Err(_) => Ok(false),
                }
            }

            /// `Cls[T]` at RUNTIME. Most modules have `from __future__ import annotations`, so
            /// annotations are strings and never evaluated — but a type ALIAS is
            /// (`PageUnit = WorkUnit[Page]`), and a dataclass supports the subscript for free via
            /// `Generic`. Returns the original class as an intentional compatibility shortcut;
            /// Generic.__class_getitem__ instead creates a parameterized typing alias.
            ///
            /// Derived for every type here rather than opted into per type: pyo3 admits ONE
            /// `#[pymethods]` block, so a per-type opt-in would mean a second macro arm carrying a
            /// copy of the whole body — a worse trade than a subscript being accepted on a type
            /// nobody subscripts.
            #[classmethod]
            fn __class_getitem__(cls: &Bound<'_, pyo3::types::PyType>, _item: &Bound<'_, PyAny>) -> Py<PyAny> {
                cls.clone().into_any().unbind()
            }

            /// Pickle and copy support. Constructor snapshots reconstruct positionally;
            /// read-only mapping views serialize as ordinary mapping data, not mutable aliases.
            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
                let py = slf.py();
                let this = slf.get();
                let fields = vec![$(PyField::to_pickle(&this.$field, py)?),*];
                Ok((slf.get_type().into_any(), PyTuple::new(py, fields)?.into_any()))
            }

            /// Field-based hash, matching the frozen dataclass — hashing the field tuple through
            /// Python makes the value identical to the dataclass's and consistent with `__eq__` by
            /// construction. (A type with an unhashable field raises `TypeError`, as it should.)
            fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
                self.fields_tuple(py)?.hash()
            }

            /// Use Python's repr for dataclass-compatible float and string formatting.
            fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
                let mut parts: Vec<String> = Vec::new();
                $(
                    parts.push(format!(
                        concat!(stringify!($field), "={}"),
                        PyField::to_py(&self.$field, py)?.repr()?.extract::<String>()?,
                    ));
                )*
                Ok(format!("{}({})", stringify!($name), parts.join(", ")))
            }
        }
    };
}

parse_type! {
    /// A pdfium text fragment with a bounding box in page-image coordinates.
    ///
    /// There can be one token per character. In a 200k-iteration comparison with a
    /// `slots` dataclass, construction was about 4x faster and bbox access 3.5x slower
    /// because the getter rebuilds the tuple. A measured `PyOnceLock` tuple cache
    /// regressed both construction and access; retain the uncached getter.
    TextToken {
        bbox: BBox,
        text: String,
        bbox_loose: Option<BBox> = None,
        font_weight: Option<i64> = None,
        font_name: Option<String> = None,
        angle: f64 = 0.0,
        text_render_mode: Option<i64> = None,
        /// True only when a non-whitespace source glyph was retained for geometry after its
        /// unsafe text sanitized to empty. OCR consumers must not treat these placeholders as
        /// readable pdfium text.
        sanitized: bool = false,
    }
}

parse_type! {
    /// `chowder.pdf.types.TextLine` — one visible text line in a table region (chars clustered by
    /// baseline), carrying the union bbox, the per-char bboxes, and the originating tokens.
    ///
    /// The `tokens` refs are load-bearing, not redundant with `chars`: stream-order row merging looks
    /// a char's owning line up through them rather than re-deriving membership from ambiguous
    /// tight-bbox y-overlap. See the design notes in `chowder.pdf.types`.
    TextLine {
        bbox: BBox,
        chars: Seq<BBox>,
        tokens: Seq<Py<TextToken>>,
    }
}

parse_type! {
    /// `chowder.pdf.types.TableCell` — one cell of a derived `TableGrid`.
    ///
    /// For a base (non-spanning) cell, `row_end == row_start + 1` and `col_end == col_start + 1`;
    /// spanning cells cover larger ranges. The `*_end` indices are exclusive.
    TableCell {
        row_start: i64,
        row_end: i64,
        col_start: i64,
        col_end: i64,
        bbox: BBox,
        is_column_header: bool = false,
        is_section_header: bool = false,
        is_spanning: bool = false,
    }
}

parse_type! {
    /// `chowder.pdf.types.TableGrid` — the table-grid algorithm's final output: an `n_rows × n_cols`
    /// non-overlapping cell grid with role flags and optional spanning cells.
    ///
    /// The separator tuples have `n_rows + 1` / `n_cols + 1` values (first and last are the table
    /// bbox edges). See `src/pdf/table/mod.rs` for the construction algorithm.
    TableGrid {
        n_rows: i64,
        n_cols: i64,
        row_separators: Seq<f64>,
        col_separators: Seq<f64>,
        cells: Seq<Py<TableCell>>,
        table_bbox: BBox,
        image_width: i64,
        image_height: i64,
    }
}

// Sensor outputs retain Python enum members to preserve identity, value and repr.

parse_type! {
    /// `chowder.pdf.types.TriageDecision` — `TriageStage`'s output; lands on `WorkUnit.metadata`.
    ///
    /// `routing_prob`/`threshold`/`model_version` are populated only when the CNN actually ran; the
    /// cheap pdfium pre-check leaves them `None`.
    TriageDecision {
        label: Py<PyAny>,
        source: String,
        routing_prob: Option<f64> = None,
        threshold: Option<f64> = None,
        model_version: Option<String> = None,
    }
}

parse_type! {
    /// `chowder.pdf.types.ImagePayload` — a single image for image-consuming stages.
    ///
    /// Deliberately just the pixels (a PIL image); provenance lives on `WorkUnit.metadata` so stages
    /// that don't care about it stay decoupled from stages that do.
    ImagePayload {
        data: Py<PyAny>,
    }
}

parse_type! {
    /// `chowder.pdf.types.LayoutDetection` — one raw detection from the layout model, un-post-processed
    /// (duplicates and overlaps are expected). `bbox` is render-pixel, top-left origin.
    LayoutDetection {
        label: Py<PyAny>,
        bbox: BBox,
        confidence: f64,
    }
}

parse_type! {
    /// `chowder.pdf.types.LayoutResult` — `LayoutStage`'s output: the raw detections plus the source
    /// image's dimensions, so the pixel-coord bboxes are interpretable without the image bytes.
    LayoutResult {
        detections: Seq<Py<LayoutDetection>>,
        image_width: i64,
        image_height: i64,
    }
}

parse_type! {
    /// `chowder.pdf.types.TextExtractResult` — `TextExtractStage`'s output: one `TextToken` per
    /// retained geometry-bearing pdfium glyph, plus the page-render coord frame those bboxes live
    /// in. Sanitized empty-text placeholders carry geometry but are not readable text coverage.
    ///
    /// This is the biggest sequence in the parse (one entry per char on the page), which is exactly
    /// why `Seq` memoizes its tuple view.
    TextExtractResult {
        chars: Seq<Py<TextToken>>,
        page_width_px: i64,
        page_height_px: i64,
        render_dpi: f64,
    }
}

parse_type! {
    /// `chowder.pdf.types.BitmapRect` — one image XObject bbox on the page (recursive through form
    /// XObjects), in both coord systems. A rect covered by no layout region is an OCR candidate.
    BitmapRect {
        bbox_pt: BBox,
        bbox_px: BBox,
    }
}

parse_type! {
    /// `chowder.pdf.types.BitmapRects` — `BitmapRectsStage`'s output. Bbox-only; the page-render
    /// dimensions are the coord-frame anchor for each rect's `bbox_px`.
    BitmapRects {
        rects: Seq<Py<BitmapRect>>,
        page_width_px: i64,
        page_height_px: i64,
        render_dpi: f64,
    }
}

parse_type! {
    /// `chowder.pdf.types.OCRTarget` — one region the OCR-targeting rule selected, plus the reason tag
    /// that fired (kept for audit and per-rule threshold tuning).
    OCRTarget {
        bbox_px: BBox,
        reason: String,
    }
}

parse_type! {
    /// `chowder.pdf.types.OCRSpan` — one recognized text span. `bbox` is the axis-aligned envelope of
    /// the engine's 4-point detection polygon, in render-pixel coords.
    OCRSpan {
        text: String,
        bbox: BBox,
        confidence: f64,
    }
}

parse_type! {
    /// `chowder.pdf.types.OCRResult` — `OCRStage`'s output: a flat tuple of spans in whatever order the
    /// engine returned, plus the source image's dimensions.
    OCRResult {
        spans: Seq<Py<OCRSpan>>,
        image_width: i64,
        image_height: i64,
    }
}

parse_type! {
    /// `chowder.pdf.types.TableDetection` — one raw TATR detection (score-thresholded only). `bbox` is
    /// in the coords of the input table CROP, not the page.
    TableDetection {
        label: Py<PyAny>,
        bbox: BBox,
        confidence: f64,
    }
}

parse_type! {
    /// `chowder.pdf.types.TableStructureResult` — `TableStage`'s output: all detections across the six
    /// TATR classes plus the crop's dimensions. The N×M cell grid is `table_grid`'s concern.
    TableStructureResult {
        detections: Seq<Py<TableDetection>>,
        image_width: i64,
        image_height: i64,
    }
}

parse_type! {
    /// `chowder.pdf.types.Page` — one page of a PDF as a standalone single-page PDF.
    ///
    /// Self-contained by design: the bytes open independently with pdfium on any process or node,
    /// which is what makes a page serializable across a queue boundary.
    Page {
        pdf_bytes: Py<pyo3::types::PyBytes>,
    }
}

parse_type! {
    /// `chowder.pdf.types.TokenAssignment` — the result of assigning pdfium chars to a `TableGrid`'s
    /// cells. `cell_text` is keyed by the owning cell's `(row_start, col_start)`, one key per cell
    /// including spanning ones. `unassigned` holds tokens inside the assignment bounds whose centroids
    /// match no cell within tolerance, including incomplete/empty grids or inconsistent geometry.
    /// Invariant: `n_chars_in_table == n_chars_in_cells + len(unassigned)`.
    TokenAssignment {
        cell_text: Map<(i64, i64), String>,
        unassigned: Seq<Py<TextToken>>,
        n_chars_in_table: i64,
        n_chars_in_cells: i64,
    }
}

parse_type! {
    /// `chowder.pdf.types.TableContent` — the structured table carried alongside the linearized text on
    /// a `ContentBlock(kind='table')`. The markdown rendering is produced at export from
    /// `grid` + `cell_text`; consumers wanting span-aware or column-typed access read them directly.
    TableContent {
        grid: Py<TableGrid>,
        cell_text: Map<(i64, i64), String>,
        n_chars_in_cells: i64,
        n_chars_unassigned: i64,
    }
}

parse_type! {
    /// `chowder.pdf.types.ContentBlock` — one piece of extracted page content, from `AssemblyStage`
    /// (HYBRID, including region splits and recovered orphan blocks) or `FastParseStage` (FAST, one per coarse paragraph).
    ///
    /// `text` is EMPTY for grid-backed kinds (`table`/`document_index`) — their content lives in
    /// `table` and is rendered at export. `bbox` is the user-facing PDF-point bbox; `bbox_px` is the
    /// same region in assembly pixel coords, carried so pixel-space consumers needn't re-derive it.
    /// `repeated_boilerplate` is a downstream-filterable signal, NOT a suppression flag — markdown
    /// export renders flagged blocks faithfully.
    ContentBlock {
        kind: String,
        text: String,
        bbox: BBox,
        bbox_px: BBox,
        source: String = "none".to_string(),
        confidence: Option<f64> = None,
        table: Option<Py<TableContent>> = None,
        repeated_boilerplate: bool = false,
    }
}

parse_type! {
    /// `chowder.pdf.types.PageResult` — per-page extraction output, from whichever worker processed the
    /// page. Both parsed routes populate the page-render frame and character counters;
    /// HYBRID alone populates the remaining assembly-only diagnostics.
    ///
    /// `content` is exposed through Seq as an immutable tuple of ContentBlocks.
    PageResult {
        content: Seq<Py<ContentBlock>> = Seq::empty(),
        worker_id: String = String::new(),
        elapsed_s: f64 = 0.0,
        page_width_px: i64 = 0,
        page_height_px: i64 = 0,
        render_dpi: f64 = 0.0,
        n_chars_in_page: i64 = 0,
        n_chars_assigned: i64 = 0,
        n_chars_unassigned: i64 = 0,
        /// The code path that produced this page: `FAST`, `HYBRID`, `EMPTY`, or `FAILED`.
        /// Published verbatim as `metadata['routing']`; consumers must not reconstruct it from
        /// observability or geometry fields such as `worker_id` or `render_dpi`.
        /// Kept last so adding it does not shift the existing positional constructor arguments.
        /// The empty construction default is deliberately not a valid published route;
        /// `PageBatchIter` rejects it so a producer omission cannot masquerade as HYBRID.
        route: String = String::new(),
        /// Why this page is a `FAILED` placeholder: the recorded exception message, or a fixed
        /// description when the page was dropped without one. Published verbatim as
        /// `metadata['error']`; `None` on every page that was actually produced.
        error: Option<String> = None,
    }
}

/// Format an exception-backed `metadata.error` as
/// `"<step>: <ExceptionType>: <message>"`. `err`'s `Display` is pyo3's
/// `<qualname>: <str()>`.
pub(crate) fn failure_message(step: &str, err: &PyErr) -> String {
    format!("{step}: {err}")
}

impl PageResult {
    /// The flagged placeholder for a page that was not produced: `FAILED` route, empty content,
    /// zero counters, and `error` set. Every placeholder — a render failure, a reducer backfill, or
    /// a whole document that could not render — is this one shape.
    pub(crate) fn failed(worker_id: &str, error: String) -> Self {
        PageResult {
            content: Seq::empty(),
            worker_id: worker_id.to_string(),
            elapsed_s: 0.0,
            page_width_px: 0,
            page_height_px: 0,
            render_dpi: 0.0,
            n_chars_in_page: 0,
            n_chars_assigned: 0,
            n_chars_unassigned: 0,
            route: "FAILED".to_string(),
            error: Some(error),
        }
    }
}

impl ContentBlock {
    /// Whether any of this block's text came from OCR — the one derivation from the `source`
    /// provenance enum that the Arrow schema publishes, as `blocks.has_ocr` and, OR-ed over the
    /// page, as the page `has_ocr`.
    pub(crate) fn has_ocr(&self) -> bool {
        matches!(self.source.as_str(), "ocr" | "mixed")
    }
}

parse_type! {
    /// `chowder.pdf.types.DocumentEnvelope` — the final per-document output, assembled from per-page
    /// results.
    ///
    /// For a document past the shard size, `DecomposeStage` splits the explode and the reducer emits
    /// one envelope per shard: `pages`/`page_count` are the shard's, while `page_offset` and
    /// `pages_total` anchor it in the document. `source_unit_id`/`shard_index` are typed shard
    /// identity, so consumers never parse `doc_id`.
    DocumentEnvelope {
        doc_id: String,
        page_count: i64,
        pages: Seq<Py<PageResult>> = Seq::empty(),
        incomplete: bool = false,
        page_offset: i64 = 0,
        pages_total: Option<i64> = None,
        source_unit_id: Option<String> = None,
        shard_index: Option<i64> = None,
    }
}

// Domain-neutral pipeline carriers share the native data-model macro here.

/// A fresh per-unit metadata dict. `field(default_factory=dict)` — sharing one dict between units
/// is the classic mutable-default bug, and stages DO write to it.
fn new_metadata(py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
    Ok(pyo3::types::PyDict::new(py).unbind())
}

/// A fresh unit id. `field(default_factory=lambda: str(uuid.uuid4()))` — matching Python's
/// `uuid.uuid4()` string form exactly, since ids appear in cache keys and log lines.
pub(crate) fn new_unit_id(py: Python<'_>) -> PyResult<String> {
    py.import("uuid")
        .and_then(|m| m.call_method0("uuid4"))
        .and_then(|u| u.str())
        .and_then(|s| s.extract::<String>())
}

parse_type! {
    /// `chowder.pipeline.WorkUnit` — the generic carrier through the streaming pipeline.
    ///
    /// Stages, queues, pipelines and reducers all operate on this; they don't know what the payload
    /// is. Immutable while in flight (that is the discipline rule, and why the dataclass was
    /// `frozen`), with ONE deliberate exception: `metadata` is a real mutable dict, because stages
    /// annotate it. Mutating it after the unit has been yielded is a bug — the next stage may
    /// already be reading it. Treat it as write-once-per-stage.
    WorkUnit {
        /// The content. Parameterized in Python (`WorkUnit[Page]`); opaque here.
        payload: Py<PyAny>,
        /// What the reducer groups by. For PDF pages this is the doc id.
        parent_id: String,
        /// Ordering within the parent; the reducer emits in this order.
        sequence: i64 = 0,
        /// The reducer's fence: a parent is complete once this many units are buffered for it.
        total_in_parent: i64 = 1,
        /// Per-unit annotations — gate class, timing, provenance.
        metadata: Py<pyo3::types::PyDict>; new_metadata,
        /// Globally unique; a child's `parent_id` is typically its parent's `unit_id`.
        unit_id: String; new_unit_id,
    }
}

parse_type! {
    /// `chowder.pipeline.ErrorEnvelope` — a failed item wrapped with its exception, flowing downstream
    /// transparently.
    ///
    /// A stage that meets one passes it through unchanged rather than processing it; the reducer
    /// recognizes envelopes and emits a partial output annotated with the error. This is the only
    /// error contract the runtime implements — there is no per-stage policy knob.
    ErrorEnvelope {
        item: Py<PyAny>,
        exception: DetachedException,
        /// The stage that originated the error — for debugging and downstream routing.
        stage_name: String,
    }
}

impl ErrorEnvelope {
    /// The `metadata['error']` text for the page this envelope wraps.
    pub(crate) fn failure_message(&self, py: Python<'_>) -> String {
        failure_message(
            &self.stage_name,
            &PyErr::from_value(self.exception.bind(py).clone()),
        )
    }
}
