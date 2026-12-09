"""In-scope object → native scan-spec helpers for :class:`chowder.engine._engine.Engine`.

Given an object captured from the caller's scope (a pyarrow ``Dataset`` / ``Scanner``, an
Arrow-C frame, a pandas DataFrame, …), decide whether DataFusion can scan it **natively** — a
``ListingTable`` with projection/predicate pushdown, partition pruning, and streaming — and produce
the file-spec for it, else convert through the object's own Arrow interface. Pure functions (no
``Engine`` state); :meth:`Engine._autocapture_scope` and :meth:`Engine._register_dataset` are the
consumers. Module-level imports stay light (the heavy pyarrow/os bits load lazily inside each
function); see ``python/chowder/engine/_engine.py``.
"""

from __future__ import annotations

import logging
import operator
import sys
from collections.abc import Iterator
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chowder._native import PyGenProvider, ScanHints


_log = logging.getLogger(__name__)


def _to_arrow_table(obj: Any) -> Any:
    """Best-effort convert an in-scope object to a re-scannable ``pa.Table`` for SQL, or ``None`` if
    it isn't table-like. The eager fallback for inputs :meth:`_autocapture_scope` doesn't route to a
    lazy scan: a single ``__arrow_c_array__`` chunk, or a pre-capsule pandas DataFrame (< 2.2). The
    lazy/streaming paths are preferred and handled upstream:

    - a ``__arrow_c_stream__`` frame (polars, pandas-3, duckdb, …) → :meth:`_register_capsule`
      (re-exported per scan, never snapshotted);
    - a ``pa.RecordBatchReader`` → :meth:`_register_reader` (one-shot, ``LIMIT`` short-circuits);
    - a pyarrow file ``Dataset`` → :meth:`_register_dataset` (native pushdown).

    The pandas conversion is required by our supported pandas>=2.0 dependency range, not an old
    Chowder execution mode. Materialization is not necessarily small; streaming-capable inputs
    must be handled by the paths above before reaching this helper."""
    import pyarrow as pa

    if isinstance(obj, pa.Table):
        return obj
    if isinstance(obj, pa.RecordBatchReader):
        return None
    if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__arrow_c_array__"):
        try:
            return pa.table(obj)
        except Exception:
            return None
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(obj, pd.DataFrame):
        return pa.Table.from_pandas(obj, preserve_index=False)
    return None


def _is_pyarrow_dataset(obj: Any) -> bool:
    """True if ``obj`` is a pyarrow ``Dataset`` / ``Scanner``."""
    ds = sys.modules.get("pyarrow.dataset")
    return ds is not None and isinstance(obj, (ds.Dataset, ds.Scanner))


@cache
def _warn_unknown_arrow_scan_options() -> None:
    _log.warning(
        "PyArrow Dataset._scan_options is missing or has an unexpected type. "
        "Streaming these datasets through PyArrow to preserve any dataset filters."
    )


def _dataset_has_scan_options(dataset: Any) -> bool:
    ds = sys.modules.get("pyarrow.dataset")
    if ds is None or not isinstance(dataset, ds.Dataset):
        return False
    # PyArrow stores Dataset.filter() here. Only a known empty value is safe
    # to replace with a native scan over the files.
    options = getattr(dataset, "_scan_options", None)
    if isinstance(options, dict):
        return bool(options)
    _warn_unknown_arrow_scan_options()
    return True


_ARROW_COMPARISONS = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _dataset_partition_filter_columns(dataset: Any) -> set[str]:
    """Find typed partition constants that can be compared without reading file schemas."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    if not isinstance(dataset, ds.FileSystemDataset) or dataset.partitioning is None:
        return set()
    schema = dataset.schema
    columns = {
        field.name
        for field in dataset.partitioning.schema
        if (index := schema.get_field_index(field.name)) >= 0
        and schema.field(index).type == field.type
    }
    if not columns:
        return columns

    # The public get_fragments() rejects filtered datasets. Inspect only their
    # stored partition expressions, which do not open files or read footers.
    try:
        for fragment in dataset._get_fragments(None):
            columns.intersection_update(ds.get_partition_keys(fragment.partition_expression))
            if not columns:
                break
    except (AttributeError, NotImplementedError, TypeError, ValueError, pa.ArrowException):
        return set()
    return columns


def _pyarrow_dataset_provider(dataset: Any) -> PyGenProvider:
    """Stream the original Dataset to preserve its filters and, for remote inputs, its filesystem
    and credentials. Pass projections and verified partition predicates to PyArrow."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from chowder._native import PyGenProvider

    # A declared data field can have a different physical type in a file.
    # Leave those comparisons to DataFusion after PyArrow applies schema casts.
    partition_columns = _dataset_partition_filter_columns(dataset)
    columns: dict[str, tuple[Any, type]] = {}
    for field in dataset.schema:
        if field.name not in partition_columns:
            continue
        dtype = field.type
        if pa.types.is_integer(dtype):
            columns[field.name] = (dtype, int)
        elif pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            columns[field.name] = (dtype, str)
        elif pa.types.is_boolean(dtype):
            columns[field.name] = (dtype, bool)

    def scan(hints: ScanHints) -> Iterator[Any]:
        predicate = None
        for name, op, value in hints.filters or ():
            dtype, expected = columns[name]
            if type(value) is not expected:
                continue
            try:
                literal = pa.scalar(value, type=dtype)
            except (pa.ArrowException, OverflowError):
                continue
            condition = _ARROW_COMPARISONS[op](ds.field(name), literal)
            predicate = condition if predicate is None else predicate & condition
        # Dataset.scanner combines this predicate with any existing Dataset.filter().
        # A fresh scanner for each scan keeps the input reusable, including in self-joins.
        yield from dataset.scanner(columns=hints.columns, filter=predicate).to_batches()

    return PyGenProvider(dataset.schema, scan, pushdown_cols=list(columns))


def _exports_zero_copy(obj: Any) -> bool:
    """Does obj's arrow-c-stream export ALIAS its own buffers (zero-copy) or COPY?

    An Arrow-native frame (polars, arro3) shares its buffers, so it's a resident
    in-memory table we register as a zero-copy MemTable (held + index-cached). A
    copying producer (pandas) or a lazy one (a DuckDB relation) does not, so it stays
    a re-exporting streaming provider. Exporter-owned conversion can still be eager.
    Merely HAVING the stream isn't enough (pandas has
    it but copies), so we test the property empirically -- generic, no type list:
    export the first batch twice (both alive) and check they share every buffer
    address. Cheap for the zero-copy case (views); a copying exporter may materialize the complete
    source on each call, so this probe does not establish bounded conversion memory.
    """
    import pyarrow as pa

    try:
        first = pa.RecordBatchReader.from_stream(obj).read_next_batch()
        second = pa.RecordBatchReader.from_stream(obj).read_next_batch()
    except Exception:
        return False  # empty stream, one-shot, or not re-exportable → not a zero-copy table
    if first.num_rows == 0:
        return False
    addrs = [b.address if b else 0 for col in first.columns for b in col.buffers()]
    other = [b.address if b else 0 for col in second.columns for b in col.buffers()]
    return addrs == other


# pyarrow ``FileSystem.type_name`` → object-store URL scheme. pyarrow names the GCS
# backend ``gcs`` and the Azure backend ``abfs``; object_store registers them under
# ``gs``/``az``. A backend absent here (or ``local``) isn't routed natively → materialize.
_REMOTE_SCHEMES = {"s3": "s3", "gcs": "gs", "abfs": "az"}


def _remote_scheme(dataset: Any) -> str | None:
    """The object-store URL scheme (``s3``/``gs``/``az``) for a remote-backed pyarrow
    dataset, or ``None`` if it's on the local filesystem (routed via local paths) or a
    remote backend chowder can't push down to (materialized via pyarrow)."""
    type_name = getattr(getattr(dataset, "filesystem", None), "type_name", None)
    if not isinstance(type_name, str) or type_name == "local":
        return None
    return _REMOTE_SCHEMES.get(type_name)


def _fs_isfile(filesystem: Any, path: str) -> bool:
    """Is ``path`` a regular file? Over the local FS (``filesystem is None``) or a
    pyarrow remote ``filesystem``."""
    if filesystem is None:
        import os.path

        return os.path.isfile(path)
    import pyarrow.fs as pafs

    return bool(filesystem.get_file_info(path).type == pafs.FileType.File)


def _fs_isdir(filesystem: Any, path: str) -> bool:
    """Is ``path`` a directory? (local FS or pyarrow remote ``filesystem``)."""
    if filesystem is None:
        import os.path

        return os.path.isdir(path)
    import pyarrow.fs as pafs

    return bool(filesystem.get_file_info(path).type == pafs.FileType.Directory)


def _partition_base(files: list[str], n_levels: int, filesystem: Any, pathmod: Any) -> str | None:
    """The hive-partitioned root: strip ``n_levels`` partition dirs + the filename off each
    file path; ``None`` if the files don't share one consistent root directory."""
    bases = set()
    for f in files:
        b = f
        for _ in range(n_levels + 1):
            b = pathmod.dirname(b)
        bases.add(b)
    if len(bases) == 1:
        base = bases.pop()
        return base if _fs_isdir(filesystem, base) else None
    return None


def _csv_is_native_safe(fmt: Any) -> bool:
    """True only if a pyarrow ``CsvFileFormat`` parses IDENTICALLY to DataFusion's
    ``CsvReadOptions::default()`` — comma delimiter, ``"`` quote, no escape, and the
    first row is the header. The native reader has no way to honor anything else, so a
    non-default CSV (a TSV/semicolon/pipe file, a headerless one, custom column names,
    skipped rows) taking the native path would be SILENTLY mis-parsed — wrong values,
    no error. For those we return False so the dataset materializes via pyarrow, which
    does honor the options. Conservative: any uncertainty (option-shape drift) → False
    (materialize), the existing 'when in doubt, materialize' policy."""
    try:
        po = fmt.parse_options
        if po.delimiter != "," or po.quote_char != '"' or po.escape_char not in (False, None):
            return False
        scan = fmt.default_fragment_scan_options
        if scan is not None:
            ro = scan.read_options
            # A header row is required (DataFusion default has_header=true); explicit
            # column names or autogenerated ones mean there is none. Skipped rows shift
            # the header DataFusion would otherwise read.
            if ro.autogenerate_column_names or list(ro.column_names):
                return False
            if ro.skip_rows or ro.skip_rows_after_names:
                return False
        return True
    except AttributeError:
        return False  # pyarrow option-shape drift → be safe, materialize


def _dataset_format(dataset: Any) -> str | None:
    """The native-reader name for a pyarrow FileSystemDataset's format
    (``parquet`` / ``csv`` / ``json`` / ``arrow``), or ``None`` if DataFusion has no native
    reader for it (e.g. ORC) — those materialize. A CSV whose parse/read options differ
    from DataFusion's defaults also returns ``None`` (materialize), so it isn't silently
    mis-parsed by the comma+header native reader."""
    ds = sys.modules.get("pyarrow.dataset")
    if ds is None or not isinstance(dataset, ds.FileSystemDataset):
        return None
    fmt = dataset.format
    if isinstance(fmt, ds.ParquetFileFormat):
        return "parquet"
    if isinstance(fmt, ds.CsvFileFormat):
        return "csv" if _csv_is_native_safe(fmt) else None
    if isinstance(fmt, getattr(ds, "JsonFileFormat", ())):
        return "json"
    if isinstance(fmt, (ds.IpcFileFormat, getattr(ds, "FeatherFileFormat", ds.IpcFileFormat))):
        return "arrow"
    return None


def _native_file_spec(
    dataset: Any,
) -> tuple[list[str], str | None, str, str, Any, Any] | None:
    """``(paths, scheme, format, file_extension, file_schema, partition_schema)`` for
    DataFusion's NATIVE ``ListingTable`` reader (projection + predicate pushdown, partition
    pruning, streaming), or ``None`` if the dataset should be materialized instead (no native
    reader / in-memory / a pre-built Scanner). ``paths`` is always a LIST: the explicit files
    for a non-partitioned set (one file, a whole directory, or a curated subset), or a single
    ``[directory]`` for a hive-partitioned root. ``scheme`` is ``None`` for local, or the
    object-store scheme (``s3``/``gs``/``az``) for a remote one — in which case ``paths`` are
    bare (scheme-less) object keys the caller turns into URLs after registering the store.
    ``file_extension`` is ``""`` for an explicit file list (the URLs are files, nothing to
    filter) and the files' extension for a partitioned directory scan. Local and remote share
    one code path; only the filesystem-touching ops (exists / list) differ, abstracted over
    ``filesystem`` + ``pathmod``."""
    import os.path
    import posixpath

    import pyarrow as pa

    fmt = _dataset_format(dataset)
    if fmt is None:
        return None
    files = [str(f) for f in dataset.files]
    if not files:
        return None
    scheme = _remote_scheme(dataset)
    # local → use os.path against the real FS; remote → posix path ops + the pyarrow
    # filesystem (object keys are always '/'-separated). An unroutable backend (remote
    # but absent from _REMOTE_SCHEMES) falls through as local and fails the isfile check.
    filesystem = dataset.filesystem if scheme is not None else None
    pathmod = posixpath if scheme is not None else os.path
    if not _fs_isfile(filesystem, files[0]):
        return None
    ext = pathmod.splitext(files[0])[1] or f".{fmt}"

    full = dataset.schema
    # Partition columns are path-derived (from ``dataset.partitioning``), not in the files;
    # the rest are the physical file schema. Format-agnostic — no per-format file read.
    part = getattr(dataset, "partitioning", None)
    part_names = list(part.schema.names) if part is not None and part.schema is not None else []
    file_schema = pa.schema([full.field(n) for n in full.names if n not in part_names])
    partition_schema = pa.schema([full.field(n) for n in part_names])

    # Register explicit non-partitioned file lists for pushdown and LIMIT short-circuit.
    # Disable extension filtering so curated sets and Feather names remain readable.
    # The caller adds schemes and registers remote stores.
    if not part_names:
        return list(files), scheme, fmt, "", file_schema, partition_schema

    # Hive-partitioned → register the directory root so DataFusion discovers the partition
    # values + prunes; ``ext`` filters the directory scan. ListingTable honors ``ext`` for
    # every format (incl. Arrow/Feather), so no extension special-casing is needed.
    base = _partition_base(files, len(part_names), filesystem, pathmod)
    return ([base], scheme, fmt, ext, file_schema, partition_schema) if base is not None else None
