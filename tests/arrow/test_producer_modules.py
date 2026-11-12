"""Architecture pins for the internal producer package."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import pickle
from pathlib import Path

from chowder.arrow._producer import document, image, media, shared, text
from chowder.arrow._producer.media import _audio, _video


def test_modality_producers_live_in_their_owning_modules() -> None:
    assert document.iter_document_batches.__module__ == document.__name__
    assert image.iter_image_batches.__module__ == image.__name__
    assert _video.iter_video_batches.__module__ == _video.__name__
    assert _audio.iter_audio_batches.__module__ == _audio.__name__
    assert text.iter_text_batches.__module__ == text.__name__

    implementations = {
        "count_video_frames": media._decode.count_video_frames,
        "iter_video_batches": _video.iter_video_batches,
        "iter_video_batches_from_blobs": _video.iter_video_batches_from_blobs,
        "count_audio_windows": _audio.count_audio_windows,
        "iter_audio_batches": _audio.iter_audio_batches,
        "iter_audio_batches_from_blobs": _audio.iter_audio_batches_from_blobs,
    }
    for name, implementation in implementations.items():
        facade = getattr(media, name)
        assert facade is implementation
        assert not hasattr(facade, "__wrapped__")


def test_media_facade_functions_remain_pickleable() -> None:
    for name in media.__all__:
        value = getattr(media, name)
        if callable(value):
            assert pickle.loads(pickle.dumps(value)) is value


def test_media_iterators_remain_generator_functions() -> None:
    for name in (
        "iter_video_batches",
        "iter_video_batches_from_blobs",
        "iter_audio_batches",
        "iter_audio_batches_from_blobs",
    ):
        assert inspect.isgeneratorfunction(getattr(media, name))


def test_shared_mechanisms_have_one_definition() -> None:
    """The named common concurrency/blob/budget/progress helper definitions stay in shared.py."""
    mechanisms = {
        "BlobSource",
        "_ObjectStoreReader",
        "_as_blob_source",
        "_max_file_bytes",
        "_concurrent_map",
        "_parallel_source_stream",
        "_pushed_upper_ceiling",
        "_skip_oversize",
        "_temporal_window_column",
        "_threaded_batch_stream",
        "_zero_column_batch",
    }
    package = Path(shared.__file__).parent
    owners: dict[str, list[str]] = {name: [] for name in mechanisms}
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name in owners
            ):
                owners[node.name].append(path.name)

    assert owners == {name: ["shared.py"] for name in mechanisms}


def test_obsolete_producer_facade_is_absent() -> None:
    assert importlib.util.find_spec("chowder.arrow.producer") is None
