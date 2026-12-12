"""Bridge caller-owned datasets, scanners and Arrow exporters to DataFusion."""

from __future__ import annotations

import logging
import operator
import sys
from collections.abc import Callable, Iterator
from functools import cache
from itertools import batched, islice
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


def _dataset_partition_filter_columns(dataset: Any) -> set[str]:
    """Only offer constants present on every fragment. Arrow binds and prunes."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from chowder._cancel import raise_if_cancelled

    schema = dataset.schema
    # Union children can retain partition expressions without a descriptor.
    columns = set(schema.names)
    if dataset.partitioning is not None:
        columns = {
            field.name
            for field in dataset.partitioning.schema
            if (index := schema.get_field_index(field.name)) >= 0
            and schema.field(index).type == field.type
        }
    if columns:
        try:
            for fragment in dataset._get_fragments(None):
                raise_if_cancelled()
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


def _reopen_parquet(part: Any, discovered: bool) -> Any:
    """Refresh the file without widening an explicit row-group selection."""
    from chowder._cancel import raise_if_cancelled

    if part.buffer is not None:
        return part
    groups = None
    if not discovered:
        # Arrow populates IDs on first metadata access. Never infer intent
        # from whether an alias has already loaded the same fragment.
        original = part.metadata.num_row_groups
        if part.num_row_groups != original:
            groups = [group.id for group in part.row_groups]
        raise_if_cancelled()
    fresh = part.format.make_fragment(
        part.path,
        filesystem=part.filesystem,
        partition_expression=part.partition_expression,
        row_groups=groups,
    )
    if not discovered and groups is None and fresh.metadata.num_row_groups != original:
        # A full selection may be explicit, even when both counts were zero.
        raise ValueError(
            "Parquet row-group layout changed and the selection is ambiguous. "
            "Recreate the PyArrow dataset and rebind the query."
        )
    return fresh


def _parquet_cardinality(parts: Iterator[Any], discovered: bool, parallel: bool) -> Iterator[Any]:
    """Combine only footer counts for exhaustive scans. Never group data scanners."""
    import pyarrow as pa

    from chowder._cancel import raise_if_cancelled

    for chunk in batched(parts, 32 if parallel else 1):
        rows = 0
        for original in chunk:
            raise_if_cancelled()
            part = _reopen_parquet(original, discovered)
            footer = part.metadata
            if discovered or part.num_row_groups == footer.num_row_groups:
                rows += footer.num_rows
            else:
                rows += sum(group.num_rows for group in part.row_groups)
        for start in range(0, rows, 32_768):
            raise_if_cancelled()
            size = min(32_768, rows - start)
            empty = pa.Array.from_buffers(pa.struct([]), size, [None])
            yield pa.RecordBatch.from_struct_array(empty)


def _dataset_scan(
    dataset: Any,
) -> tuple[Callable[[ScanHints, int, int], Iterator[Any]], list[str], int]:
    """Build a replayable batch factory, supported filter columns and partition bound."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from chowder._cancel import raise_if_cancelled

    options = getattr(dataset, "_scan_options", None)
    partitions = 0
    dataset_filter = None
    if isinstance(options, dict) and options.keys() <= {"filter"}:
        dataset_filter = options.get("filter")
        if type(dataset) is ds.FileSystemDataset and hasattr(dataset, "_get_fragments"):
            partitions = sum(1 for _ in islice(dataset._get_fragments(None), 4))
        elif type(dataset) is ds.UnionDataset:
            children = dataset.children
            if children and all(child.schema.equals(dataset.schema) for child in children):
                # Arrow has unified the schemas. Apply the union filter once to
                # each child, and partition children only at this level.
                if dataset_filter is not None:
                    children = [child.filter(dataset_filter) for child in children]
                if len(children) == 1:
                    return _dataset_scan(children[0])
                scans = [_dataset_scan(child) for child in children]
                common = set.intersection(*(set(names) for _, names, _ in scans))

                def union(hints: ScanHints, partition: int, count: int) -> Iterator[Any]:
                    for child_scan, _, _ in islice(scans, partition, None, count):
                        raise_if_cancelled()
                        yield from child_scan(hints, 0, 1)

                return union, sorted(common), len(scans)

    # Scanning a Parquet fragment populates its row-group selection. Reusing it
    # after file replacement can silently drop new groups, even with cache_metadata=False.
    # Isolate discovery-created fragments per scan. A manually assembled dataset has
    # no partitioning object and may carry explicit (even empty) row-group subsets.
    parquet = (
        type(dataset) is ds.FileSystemDataset
        and bool(partitions)
        and isinstance(dataset.format, ds.ParquetFileFormat)
    )
    refresh = parquet and dataset.partitioning is not None

    # For plain Parquet, only pass SQL comparisons to Arrow after verifying
    # physical types at execution. Other datasets keep partition-only pruning.
    partition_columns = _dataset_partition_filter_columns(dataset) if partitions else set()
    check_schema = (
        not partition_columns
        and parquet
        and not options
        and (
            not len(dataset.partitioning.schema)
            if refresh
            else dataset.partition_expression.equals(ds.scalar(True))
        )
    )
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
        if not partitions:
            scanner = dataset.scanner(columns=hints.columns, filter=predicate)
            yield from _pyarrow_batches(scanner)
            return

        if dataset_filter is not None:
            predicate = dataset_filter if predicate is None else dataset_filter & predicate
        parts = islice(dataset._get_fragments(None), partition, None, count)
        if parquet and predicate is None and hints.columns == [] and hints.limit is None:
            yield from _parquet_cardinality(parts, refresh, hints.partition_count > 1)
            return

        for part in parts:
            raise_if_cancelled()
            # Let Arrow prune virtual partitions before requesting any footer.
            if (
                predicate is not None
                and not check_schema
                and not any(files([part]).get_fragments(filter=predicate))
            ):
                continue
            if parquet:
                part = _reopen_parquet(part, refresh)
                raise_if_cancelled()

            scan_filter = predicate
            if check_schema and predicate is not None:
                # Union children can lose their partitioning descriptor.
                # Never infer physical column semantics for virtual constants.
                plain = refresh or part.partition_expression.equals(ds.scalar(True))
                compatible = plain and part.physical_schema.equals(dataset.schema)
                raise_if_cancelled()
                if not compatible:
                    scan_filter = None
                elif part.subset(filter=predicate).num_row_groups == 0:
                    # Arrow already has the footer. Avoid starting a scanner
                    # when its statistics rule out every row group.
                    continue
            # Serial Arrow iterators can drain unfinished input on destruction.
            scanner = files([part]).scanner(
                columns=hints.columns,
                filter=scan_filter,
                use_threads=True,
                fragment_readahead=1,
                batch_readahead=0,
                batch_size=32_768,
            )
            yield from _pyarrow_batches(scanner)

    return scan, list(columns), partitions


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
