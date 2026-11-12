//! The layout-label sets the assembly branches on, keyed by `LayoutLabel.value`. Labels reach
//! Rust as the Python enum members themselves (see `parse_types.rs`); reading `.value` once per
//! detection preserves the public enum while sharing one native classification set.

use pyo3::prelude::*;

/// Regions whose content is text built from chars or OCR rows.
pub(crate) const TEXT_LABEL_KINDS: [&str; 14] = [
    "text",
    "title",
    "section_header",
    "caption",
    "list_item",
    "page_header",
    "page_footer",
    "footnote",
    "code",
    "formula",
    "key_value_region",
    "form",
    "checkbox_selected",
    "checkbox_unselected",
];

/// `LayoutLabel.value` / `TableLabel.value` of an enum member held as `Py<PyAny>`.
pub(crate) fn label_value(py: Python<'_>, label: &Py<PyAny>) -> PyResult<String> {
    label.bind(py).getattr("value")?.extract()
}
