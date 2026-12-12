"""Bridge caller-owned datasets, scanners and Arrow exporters to DataFusion."""

from __future__ import annotations

import logging
import operator
import sys
from collections.abc import Callable, Iterator
from copy import copy
from functools import cache
from itertools import batched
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
    - a pyarrow file ``Dataset`` → :meth:`_register_dataset` (streaming projection).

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
    # to materialize as an unfiltered in-memory table.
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


def _dataset_partition_filter_columns(dataset: Any, parts: list[Any]) -> set[str]:
    """Find typed partition constants that can be compared without reading file schemas."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    if not parts or dataset.partitioning is None:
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

    # Reuse the selected fragments without opening files or reading footers.
    try:
        for fragment in parts:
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
    from chowder._native import PyGenProvider

    batches, columns, partitions = _dataset_scan(dataset)

    def scan(hints: ScanHints) -> Iterator[Any]:
        return batches(hints, hints.partition, hints.partition_count)

    return PyGenProvider(
        dataset.schema, scan, pushdown_cols=columns, max_partitions=min(4, max(1, partitions))
    )


def _dataset_scan(
    dataset: Any,
) -> tuple[Callable[[ScanHints, int, int], Iterator[Any]], list[str], int]:
    """Build a replayable batch factory, supported filter columns and partition bound."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from chowder._cancel import raise_if_cancelled

    options = getattr(dataset, "_scan_options", None)
    parts: list[Any] = []
    dataset_filter = None
    if isinstance(options, dict) and options.keys() <= {"filter"}:
        dataset_filter = options.get("filter")
        if type(dataset) is ds.FileSystemDataset and hasattr(dataset, "_get_fragments"):
            parts = list(dataset._get_fragments(None))
        elif type(dataset) is ds.UnionDataset:
            children = dataset.children
            if children and all(child.schema.equals(dataset.schema) for child in children):
                # Arrow has unified the schemas. Apply the union filter once to
                # each child, and partition children only at this level.
                if dataset_filter is not None:
                    children = [child.filter(dataset_filter) for child in children]
                if len(children) == 1:
                    return _dataset_scan(children[0])
                scans = [_dataset_scan(child)[0] for child in children]

                def union(hints: ScanHints, partition: int, count: int) -> Iterator[Any]:
                    for child_scan in scans[partition::count]:
                        raise_if_cancelled()
                        yield from child_scan(hints, 0, 1)

                return union, [], len(scans)

    # Scanning a Parquet fragment populates its row-group selection. Reusing it
    # after file replacement can silently drop new groups, even with cache_metadata=False.
    # Isolate discovery-created fragments per scan. A manually assembled dataset has
    # no partitioning object and may carry explicit (even empty) row-group subsets.
    parquet = (
        type(dataset) is ds.FileSystemDataset
        and bool(parts)
        and isinstance(dataset.format, ds.ParquetFileFormat)
    )
    refresh = parquet and dataset.partitioning is not None

    templates: dict[Any, Any] = {}

    def selected_fragment(part: Any) -> Any:
        # replace_schema(), union children and manual fragments have no
        # partitioning. Capture Arrow's selection BEFORE loading its footer
        # turns an unspecified selection into a fixed list of row groups.
        raise_if_cancelled()
        if part.buffer is not None:
            return part
        if part not in templates:
            templates.setdefault(part, copy(part))
        # Arrow copies an explicit [] as "all". Never widen that selection.
        if part.num_row_groups == 0:
            return part
        return copy(templates[part])

    # For plain Parquet, only pass SQL comparisons to Arrow after verifying
    # physical types at execution. Other datasets keep partition-only pruning.
    check_schema = (
        parquet
        and not options
        and (
            not len(dataset.partitioning.schema)
            if refresh
            else dataset.partition_expression.equals(ds.scalar(True))
        )
    )
    partition_columns = _dataset_partition_filter_columns(dataset, parts)
    columns: dict[str, tuple[Any, type]] = {}
    for field in dataset.schema:
        if not check_schema and field.name not in partition_columns:
            continue
        dtype = field.type
        if pa.types.is_integer(dtype):
            columns[field.name] = (dtype, int)
        elif pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            columns[field.name] = (dtype, str)
        elif pa.types.is_boolean(dtype):
            columns[field.name] = (dtype, bool)

    def files(fragments: list[Any]) -> Any:
        return ds.FileSystemDataset(
            fragments, dataset.schema, dataset.format, root_partition=dataset.partition_expression
        )

    def scan(hints: ScanHints, partition: int, count: int) -> Iterator[Any]:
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
        if not parts:
            scanner = dataset.scanner(columns=hints.columns, filter=predicate)
            yield from _pyarrow_batches(scanner)
            return

        if dataset_filter is not None:
            predicate = dataset_filter if predicate is None else dataset_filter & predicate
        group = parts[partition::count]
        # Partition pruning must happen before opening any fragment. A data
        # predicate cannot be used here because Arrow can cast columns on read.
        fragments = iter(group)
        if predicate is not None and not check_schema:
            if parquet and not refresh:
                # Keep the original identity for the saved selection.
                fragments = (
                    part for part in group if any(files([part]).get_fragments(filter=predicate))
                )
            else:
                fragments = files(group).get_fragments(filter=predicate)

        # Reopen discovered paths lazily. A copy can inherit stale row groups.
        if refresh:
            fragments = (
                part.format.make_fragment(
                    part.path,
                    filesystem=part.filesystem,
                    partition_expression=part.partition_expression,
                )
                for part in fragments
            )
        elif parquet:
            fragments = map(selected_fragment, fragments)

        # Direct streams and LIMIT stay serial. Amortize scanner setup only
        # for parallel file scans without per-fragment filter decisions.
        width = 32 if count > 1 and predicate is None else 1
        batch_size = 32_768
        for chunk in batched(fragments, width):
            raise_if_cancelled()
            if parquet and predicate is None and hints.columns == [] and hints.limit is None:
                rows = 0
                for part in chunk:
                    raise_if_cancelled()
                    # Fragment.count_rows() can return the whole file for a subset.
                    # Recheck coverage on every execution, including replay.
                    footer = part.metadata
                    if refresh or part.num_row_groups == footer.num_row_groups:
                        rows += footer.num_rows
                    else:
                        rows += sum(group.num_rows for group in part.row_groups)
                for start in range(0, rows, batch_size):
                    raise_if_cancelled()
                    size = min(batch_size, rows - start)
                    empty = pa.Array.from_buffers(pa.struct([]), size, [None])
                    yield pa.RecordBatch.from_struct_array(empty)
                continue

            scan_filter = predicate
            if check_schema and predicate is not None:
                fragment = chunk[0]
                # Union children can lose their partitioning descriptor.
                # Never infer physical column semantics for virtual constants.
                plain = refresh or fragment.partition_expression.equals(ds.scalar(True))
                compatible = plain and fragment.physical_schema.equals(dataset.schema)
                raise_if_cancelled()
                if not compatible:
                    scan_filter = None
                elif fragment.subset(filter=predicate).num_row_groups == 0:
                    # Arrow already has the footer. Avoid starting a scanner
                    # when its statistics rule out every row group.
                    continue
            subset = files(list(chunk))
            scanner = subset.scanner(
                columns=hints.columns,
                filter=scan_filter,
                # Parallel scans already have a worker per partition. A
                # second pool can decode the whole chunk while paused.
                use_threads=width == 1,
                fragment_readahead=1,
                batch_readahead=0,
                batch_size=batch_size,
            )
            yield from _pyarrow_batches(scanner)

    return scan, list(columns), len(parts)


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
