//! Pdfium rendering and native model inference.
//!
//! The layer that touches a model or the PDF binary format: pdfium page rendering, text sessions
//! and geometry ([`pdfium_render`]); the triage CNN ([`triage`]), heron layout ([`heron`]), TATR
//! table structure ([`tatr`]), and RapidOCR detection/recognition ([`det`], [`rec`], [`ocr_det`],
//! [`ocr_page`]); plus the shared image preprocessing they feed ([`pil_resize`]).
//!
//! ONNX sessions reuse the bounded `crate::model_cache`; Apple-Silicon OCR uses
//! the native MNN adapter. Backend-specific session ownership belongs here, not
//! in the shared pipeline scheduler.

pub(crate) mod det;
pub(crate) mod heron;
pub(crate) mod mnn_ocr;
pub(crate) mod ocr_det;
pub(crate) mod ocr_page;
pub(crate) mod pdfium_render;
pub(crate) mod pil_resize;
pub(crate) mod rec;
pub(crate) mod tatr;
pub(crate) mod triage;
