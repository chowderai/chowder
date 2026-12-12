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


def _pyarrow_batches(scanner: Any, columns: list[str] | None = None) -> Iterator[Any]:
    from chowder._cancel import raise_if_cancelled

    for batch in scanner.to_batches():
        # A blocked read can outlive the consumer. Release Arrow before suspending again.
        raise_if_cancelled()
        yield batch if columns is None else batch.select(columns)


def _pyarrow_dataset_provider(dataset: Any) -> PyGenProvider:
    """Scan the selected fragments with the original schema, filesystem and filter."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from chowder._cancel import raise_if_cancelled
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

    options = getattr(dataset, "_scan_options", None)
    parts: list[Any] = []
    dataset_filter = None
    if isinstance(options, dict) and options.keys() <= {"filter"}:
        dataset_filter = options.get("filter")
        if type(dataset) is ds.FileSystemDataset and hasattr(dataset, "_get_fragments"):
            parts = list(dataset._get_fragments(None))
        elif type(dataset) is ds.UnionDataset:
            parts = dataset.children

    def files(fragments: list[Any]) -> Any:
        return ds.FileSystemDataset(
            fragments, dataset.schema, dataset.format, root_partition=dataset.partition_expression
        )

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
        if not parts or (hints.partition_count == 1 and type(dataset) is ds.UnionDataset):
            readahead = (
                {"fragment_readahead": 1, "batch_readahead": 0}
                if hints.limit is not None and parts
                else {}
            )
            scanner = dataset.scanner(columns=hints.columns, filter=predicate, **readahead)
            yield from _pyarrow_batches(scanner)
            return

        if dataset_filter is not None:
            predicate = dataset_filter if predicate is None else dataset_filter & predicate
        group = parts[hints.partition :: hints.partition_count]
        if type(dataset) is ds.FileSystemDataset:
            # Prune the group before creating a scanner for each surviving fragment.
            fragments = (
                files(group).get_fragments(filter=predicate) if predicate is not None else group
            )
            subsets: Iterator[Any] = (files([fragment]) for fragment in fragments)
        else:
            subsets = iter(group)

        # Share Arrow's default four-fragment, 128K-row batch budget across scans.
        for subset in subsets:
            raise_if_cancelled()
            scanner = subset.scanner(
                columns=hints.columns,
                filter=predicate,
                fragment_readahead=1,
                batch_readahead=0,
                batch_size=32_768,
            )
            yield from _pyarrow_batches(scanner)

    return PyGenProvider(
        dataset.schema, scan, pushdown_cols=list(columns), max_partitions=max(1, min(4, len(parts)))
    )


def _pyarrow_scanner_provider(name: str, scanner: Any) -> PyGenProvider:
    import pyarrow as pa

    from chowder._native import PyGenProvider

    def scan(hints: ScanHints) -> Iterator[pa.RecordBatch]:
        try:
            yield from _pyarrow_batches(scanner, hints.columns)
        except pa.ArrowInvalid as error:
            if "OneShotFragment was already scanned" not in str(error):
                raise
            raise RuntimeError(
                f"in-scope table {name!r} uses a one-shot PyArrow Scanner that was already "
                "scanned. Create a fresh scanner to run the query again."
            ) from error

    return PyGenProvider(scanner.projected_schema, scan)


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
# ``gs``/``az``. Other remote backends use the original PyArrow filesystem.
_REMOTE_SCHEMES = {"s3": "s3", "gcs": "gs", "abfs": "az"}


def _remote_scheme(dataset: Any) -> str | None:
    """The object-store URL scheme (``s3``/``gs``/``az``) for a remote-backed pyarrow
    dataset, or ``None`` if it's on the local filesystem (routed via local paths) or a
    remote backend Chowder scans through PyArrow."""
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


def _csv_is_native_safe(fmt: Any) -> bool:
    """True only if a pyarrow ``CsvFileFormat`` parses IDENTICALLY to DataFusion's
    ``CsvReadOptions::default()`` — comma delimiter, ``"`` quote, no escape, and the
    first row is the header. The native reader has no way to honor anything else, so a
    non-default CSV (a TSV/semicolon/pipe file, a headerless one, custom column names,
    skipped rows) taking the native path would be SILENTLY mis-parsed — wrong values,
    no error. Return False for custom options or unfamiliar option layouts so the
    original PyArrow dataset handles parsing."""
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
        return False  # PyArrow option layout changed.


def _dataset_format(dataset: Any) -> str | None:
    """The native-reader name for a pyarrow FileSystemDataset's format
    (``parquet`` / ``csv`` / ``json`` / ``arrow``), or ``None`` if DataFusion has no native
    reader for it (e.g. ORC). A CSV whose parse/read options differ from DataFusion's
    defaults also returns ``None`` so PyArrow can honor the dataset's options."""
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
) -> tuple[list[str], str | None, str, Any, Any] | None:
    """Return paths, scheme, format, file schema, and optional partition values.

    Native scans use the dataset's explicit files. Remote paths are bare object keys
    until the caller adds the scheme and registers the object store.
    """

    import pyarrow as pa

    fmt = _dataset_format(dataset)
    if fmt is None:
        return None
    files = [str(f) for f in dataset.files]
    # Reading dataset.filesystem can segfault for Arrow’s "<Buffer>" fragments.
    if not files or "<Buffer>" in files:
        return None
    scheme = _remote_scheme(dataset)
    if scheme is None and dataset.filesystem.type_name != "local":
        return None

    partitioning = dataset.partitioning
    if partitioning is None or not len(partitioning.schema):
        filesystem = dataset.filesystem if scheme is not None else None
        if not _fs_isfile(filesystem, files[0]):
            return None
        return files, scheme, fmt, dataset.schema, None

    import pyarrow.dataset as ds

    if not isinstance(partitioning, ds.HivePartitioning):
        return None
    if scheme is not None and len({path.split("/", 1)[0] for path in files}) != 1:
        return None
    # Use Arrow's interpretation of Hive values (including escaping and nulls) and
    # keep each value attached to its exact fragment. No directory is reopened.
    partition_names = partitioning.schema.names
    file_field_count = len(dataset.schema) - len(partition_names)
    if dataset.schema.names[file_field_count:] != partition_names:
        return None
    fragments = list(dataset.get_fragments())
    if [fragment.path for fragment in fragments] != files:
        return None
    keys = [ds.get_partition_keys(fragment.partition_expression) for fragment in fragments]
    expected_keys = set(partition_names)
    if any(key.keys() != expected_keys for key in keys):
        return None
    partition_fields = list(dataset.schema)[file_field_count:]
    try:
        values = pa.RecordBatch.from_arrays(
            [
                pa.array([key[field.name] for key in keys], type=field.type)
                for field in partition_fields
            ],
            schema=pa.schema(partition_fields),
        )
    except (pa.ArrowException, TypeError, ValueError):
        return None
    file_schema = pa.schema(
        list(dataset.schema)[:file_field_count], metadata=dataset.schema.metadata
    )
    return files, scheme, fmt, file_schema, values
