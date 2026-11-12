"""Pure source policy requests: no scheduling, hardware probing or model load."""

from dataclasses import FrozenInstanceError

import pytest
from chowder.reader_config import ReaderConfig, normalize_reader_config


def test_reader_request_has_a_fixed_conservative_default():
    assert normalize_reader_config(None).requested() == {"source_concurrency": 4}


def test_blob_readers_have_only_one_source_concurrency_request():
    import inspect

    from chowder.arrow._producer import document, image, media, media_stream

    for reader in (
        document.iter_document_batches_from_blobs,
        image.iter_image_batches_from_blobs,
        media.iter_audio_batches_from_blobs,
        media.iter_video_batches_from_blobs,
        media_stream.iter_sources,
    ):
        parameters = inspect.signature(reader).parameters
        assert "_reader_config" in parameters
        assert "prefetch" not in parameters


@pytest.mark.parametrize("window", [1, 2, 4, 8, 100])
def test_reader_request_accepts_explicit_positive_windows(window):
    config = normalize_reader_config({"source_concurrency": window})
    assert config == ReaderConfig(source_concurrency=window)
    assert normalize_reader_config(config) is config
    assert config.requested() == {"source_concurrency": window}


@pytest.mark.parametrize("window", [None, True, False, 0, -1, 1.0, "4", [], {}])
def test_reader_request_rejects_non_positive_integer_values(window):
    with pytest.raises(ValueError, match=r"reader\.source_concurrency must be a positive integer"):
        normalize_reader_config({"source_concurrency": window})


@pytest.mark.parametrize("value", [4, "4", [], object()])
def test_reader_request_requires_a_typed_config_or_mapping(value):
    with pytest.raises(TypeError, match="reader_config must be a ReaderConfig or mapping"):
        normalize_reader_config(value)


def test_reader_request_rejects_alternative_names_and_model_knobs():
    for key in ("window", "batch_size", "threads", "concurrency", "model"):
        with pytest.raises(ValueError, match="invalid reader_config"):
            normalize_reader_config({key: 4})


def test_reader_request_is_immutable_and_does_not_retain_the_callers_mapping():
    request = {"source_concurrency": 2}
    config = normalize_reader_config(request)
    request["source_concurrency"] = 8
    assert config.source_concurrency == 2
    with pytest.raises(FrozenInstanceError):
        config.source_concurrency = 8


def test_reader_request_does_not_inspect_hardware_or_environment(monkeypatch):
    import os

    def forbidden():
        pytest.fail("source request normalization must not inspect CPU availability")

    monkeypatch.setattr(os, "cpu_count", forbidden)
    monkeypatch.setenv("CHOWDER_REMOTE_PREFETCH", "17")
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "32")
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "64")
    assert normalize_reader_config(None).source_concurrency == 4
