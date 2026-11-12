"""``read_mcap('glob')`` — Rust-native, message-grain MCAP scans.

The tiny encoder below writes a standards-conformant unchunked/indexless MCAP.  Keeping that fixture
independent from chowder's Rust dependency proves the mandatory linear compatibility path. Indexed
zstd/LZ4 behavior and summary-only counts use the official writer in Rust unit tests.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pytest
from chowder import Engine

from tests._media_guards import forbid_pyav


@pytest.fixture(autouse=True)
def native_media_only(monkeypatch):
    forbid_pyav(monkeypatch)


_MAGIC = b"\x89MCAP0\r\n"
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# One complete H.264 Annex-B access unit (SPS, PPS, SEI, IDR) for a 64x48 picture. Checked in so
# the media path exercises real FFmpeg decoding with only a decoder present, never an encoder.
_ANNEX_B_H264 = _DATA_DIR / "annexb_h264_64x48.h264"
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGMAAQAABQABDQotsAAAAABJRU5ErkJggg=="
)
_HF_E2E_URI = (
    "hf://buckets/chowderai/test-mcaps/labelbox/robotics-datasets/"
    "data/bimanual/xarm6/fold_tshirt/recording_0001.mcap"
)
_HF_ROBOTIS_ROS2_E2E_URI = (
    "hf://buckets/chowderai/test-mcaps/robotisai/evButtonPush-260615-0-MCAP/7/7_0.mcap"
)
_HF_TREESCOPE_ROS2_E2E_URI = (
    "hf://buckets/chowderai/test-mcaps/voxel51/"
    "treescope-vat0723-multimodal/data/VAT-0723U-01_episode.mcap"
)
_HF_FOXGLOVE_ROS1_E2E_URI = (
    "hf://buckets/chowderai/test-mcaps/foxglove/mcap/testdata/mcap/demo.mcap"
)
_requires_hf_mcap_e2e = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_MCAP_HF_E2E") != "1",
    reason="set CHOWDER_TEST_MCAP_HF_E2E=1 to run the private Hugging Face MCAP range-read test",
)


def _require_hf_mcap_token() -> None:
    if not os.environ.get("HF_TOKEN"):
        pytest.fail("CHOWDER_TEST_MCAP_HF_E2E=1 requires HF_TOKEN for the private test bucket")


def _string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<I", len(data)) + data


def _record(opcode: int, body: bytes) -> bytes:
    return bytes([opcode]) + struct.pack("<Q", len(body)) + body


def _string_map(values: dict[str, str]) -> bytes:
    body = b"".join(_string(key) + _string(value) for key, value in values.items())
    return struct.pack("<I", len(body)) + body


def write_mcap(
    path: Path,
    *,
    time_offset: int = 0,
    json_messages: tuple[bytes, bytes] = (b'{"x":1}', b'{"x":2}'),
) -> None:
    """Write four messages across a schema'd camera channel and a schema-less IMU channel."""
    header = _record(0x01, _string("ros2") + _string("chowder-python-fixture"))
    schema_data = b"uint8[] data"
    schema = _record(
        0x03,
        struct.pack("<H", 1)
        + _string("sensor_msgs/msg/CompressedImage")
        + _string("ros2msg")
        + struct.pack("<I", len(schema_data))
        + schema_data,
    )
    camera = _record(
        0x04,
        struct.pack("<HH", 1, 1)
        + _string("/camera/front/compressed")
        + _string("cdr")
        + _string_map({"frame_id": "front"}),
    )
    imu = _record(
        0x04,
        struct.pack("<HH", 2, 0) + _string("/imu") + _string("json") + _string_map({}),
    )
    messages = []
    for channel, sequence, log_time, payload in [
        (1, 1, 100, b"camera-a"),
        (2, 2, 110, json_messages[0]),
        (1, 3, 200, b"camera-b"),
        (2, 4, 210, json_messages[1]),
    ]:
        log_time += time_offset
        messages.append(
            _record(
                0x05,
                struct.pack("<HIQQ", channel, sequence, log_time, log_time + 5) + payload,
            )
        )
    metadata = _record(
        0x0C,
        _string("session-metadata")
        + _string_map(
            {
                "start-time-unix": "1700000000.125",
                "task-id": "fold_tshirt",
            }
        ),
    )
    data_end = _record(0x0F, struct.pack("<I", 0))
    footer = _record(0x02, struct.pack("<QQI", 0, 0, 0))
    path.write_bytes(
        _MAGIC
        + header
        + schema
        + camera
        + imu
        + b"".join(messages)
        + metadata
        + data_end
        + footer
        + _MAGIC
    )


def write_ros_mcap(path: Path) -> None:
    """Write independent ROS 1 and ROS 2 wire goldens plus one malformed CDR row."""
    header = _record(0x01, _string("mixed-ros-test") + _string("python-golden"))
    ros_schema_data = b"uint32 id\nstring format\nuint8[] data\n"
    schemas = b"".join(
        [
            _record(
                0x03,
                struct.pack("<H", 1)
                + _string("example_msgs/Frame")
                + _string("ros1msg")
                + struct.pack("<I", len(ros_schema_data))
                + ros_schema_data,
            ),
            _record(
                0x03,
                struct.pack("<H", 2)
                + _string("example_msgs/msg/Frame")
                + _string("ros2msg")
                + struct.pack("<I", len(ros_schema_data))
                + ros_schema_data,
            ),
        ]
    )
    channels = b"".join(
        [
            _record(
                0x04,
                struct.pack("<HH", 1, 1)
                + _string("/ros1/frame")
                + _string("ros1")
                + _string_map({}),
            ),
            _record(
                0x04,
                struct.pack("<HH", 2, 2)
                + _string("/ros2/frame")
                + _string("cdr")
                + _string_map({}),
            ),
        ]
    )
    ros1_payload = b"\xff\xd8\xff"
    ros1 = (
        struct.pack("<I", 7) + _string("jpeg") + struct.pack("<I", len(ros1_payload)) + ros1_payload
    )
    ros2_payload = b"\x00\x00\x00\x01\x65"
    ros2_body = struct.pack("<I", 8) + struct.pack("<I", 5) + b"h264\0"
    ros2_body += b"\0" * ((-len(ros2_body)) % 4)
    ros2 = b"\x00\x01\x00\x00" + ros2_body
    ros2 += struct.pack("<I", len(ros2_payload)) + ros2_payload
    messages = b"".join(
        _record(0x05, struct.pack("<HIQQ", channel, sequence, sequence, sequence) + data)
        for channel, sequence, data in [
            (1, 1, ros1),
            (2, 2, ros2),
            (2, 3, b"\x00\x03\x00\x00"),
        ]
    )
    path.write_bytes(
        _MAGIC
        + header
        + schemas
        + channels
        + messages
        + _record(0x0F, struct.pack("<I", 0))
        + _record(0x02, struct.pack("<QQI", 0, 0, 0))
        + _MAGIC
    )


def _annex_b_packets() -> tuple[bytes, bytes]:
    """Split the checked-in access unit into configuration and IDR-only MCAP packets."""
    access_unit = _ANNEX_B_H264.read_bytes()
    position, idr_start = 0, None
    while position < len(access_unit) - 3:
        for prefix in (b"\x00\x00\x00\x01", b"\x00\x00\x01"):
            if access_unit[position : position + len(prefix)] == prefix:
                if access_unit[position + len(prefix)] & 0x1F == 5:
                    idr_start = position
                position += len(prefix)
                break
        else:
            position += 1
        if idr_start is not None:
            break
    assert idr_start is not None, "fixture has no coded slice NAL"
    return access_unit[:idr_start], access_unit[idr_start:]


def write_video_mcap(path: Path) -> None:
    """Write a ROS 1 ``foxglove_msgs/CompressedVideo`` channel carrying real H.264 packets."""
    parameters_only, idr_only = _annex_b_packets()
    header = _record(0x01, _string("") + _string("chowder-video-fixture"))
    schema_data = b"time timestamp\nstring frame_id\nuint8[] data\nstring format\n"
    schema = _record(
        0x03,
        struct.pack("<H", 1)
        + _string("foxglove_msgs/CompressedVideo")
        + _string("ros1msg")
        + struct.pack("<I", len(schema_data))
        + schema_data,
    )
    channel = _record(
        0x04,
        struct.pack("<HH", 1, 1) + _string("/camera/video") + _string("ros1") + _string_map({}),
    )

    def _message(sequence: int, packet: bytes) -> bytes:
        body = struct.pack("<II", 0, sequence)
        body += _string("camera_optical_frame")
        body += struct.pack("<I", len(packet)) + packet
        body += _string("h264")
        return _record(
            0x05,
            struct.pack("<HIQQ", 1, sequence, sequence, sequence) + body,
        )

    path.write_bytes(
        _MAGIC
        + header
        + schema
        + channel
        + _message(1, parameters_only)
        + _message(2, idr_only)
        + _record(0x0F, struct.pack("<I", 0))
        + _record(0x02, struct.pack("<QQI", 0, 0, 0))
        + _MAGIC
    )


def write_json_media_mcap(path: Path, schema_name: str, messages: list[dict[str, object]]) -> None:
    """Write official Foxglove JSON media messages without involving Chowder's decoders."""
    header = _record(0x01, _string("") + _string("chowder-json-media-fixture"))
    schema_data = b'{"type":"object"}'
    schema = _record(
        0x03,
        struct.pack("<H", 1)
        + _string(schema_name)
        + _string("jsonschema")
        + struct.pack("<I", len(schema_data))
        + schema_data,
    )
    channel = _record(
        0x04,
        struct.pack("<HH", 1, 1) + _string("/camera/json") + _string("json") + _string_map({}),
    )
    records = []
    for sequence, message in enumerate(messages, start=1):
        data = json.dumps(message, separators=(",", ":")).encode()
        records.append(
            _record(
                0x05,
                struct.pack("<HIQQ", 1, sequence, sequence, sequence) + data,
            )
        )
    path.write_bytes(
        _MAGIC
        + header
        + schema
        + channel
        + b"".join(records)
        + _record(0x0F, struct.pack("<I", 0))
        + _record(0x02, struct.pack("<QQI", 0, 0, 0))
        + _MAGIC
    )


def test_read_mcap_decodes_h264_video_to_inference_ready_images(tmp_path: Path) -> None:
    path = tmp_path / "video.mcap"
    write_video_mcap(path)

    with Engine() as engine:
        table = engine.sql(
            "SELECT sequence, payload_type, payload, image, format, width, height, "
            f"size_bytes, image_error FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()

    rows = table.to_pylist()
    assert [row["sequence"] for row in rows] == [1, 2]
    assert [row["payload_type"] for row in rows] == ["h264", "h264"]

    # A parameter-only packet is still a real MCAP message row, so it is retained with a
    # diagnostic rather than dropped or silently null.
    assert rows[0]["payload"] is not None
    assert rows[0]["image"] is None
    assert rows[0]["image_error"] == "video packet contains codec configuration but no image"

    # The second packet deliberately contains only the IDR slice, proving the first message primed
    # the persistent channel decoder with the parameter sets it needs. The original H.264 packet
    # stays untouched on the same row while the decoded picture is re-encoded as JPEG.
    assert rows[1]["payload"] == _annex_b_packets()[1]
    assert rows[1]["image"][:3] == b"\xff\xd8\xff"
    assert rows[1]["format"] == "jpeg"
    assert (rows[1]["width"], rows[1]["height"]) == (64, 48)
    assert rows[1]["size_bytes"] == len(rows[1]["image"])
    assert rows[1]["image_error"] is None


def test_native_source_window_preserves_h264_dependencies_across_multiple_files(
    tmp_path, monkeypatch
):
    for index in range(9):
        write_video_mcap(tmp_path / f"video-{index}.mcap")
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "16")
    results = []
    for width in [1, 4]:
        with Engine(
            cache_dir=str(tmp_path / f"cache-{width}"),
            progress=False,
            reader_config={"source_concurrency": width},
        ) as engine:
            rows = (
                engine.sql(
                    "SELECT source, sequence, image, width, height, image_error "
                    f"FROM read_mcap('{tmp_path}/*.mcap')"
                )
                .to_arrow_table()
                .to_pylist()
            )
        rows.sort(key=lambda row: (row["source"], row["sequence"]))
        assert len(rows) == 18
        for configuration, picture in zip(rows[::2], rows[1::2], strict=True):
            assert configuration["source"] == picture["source"]
            assert (configuration["sequence"], picture["sequence"]) == (1, 2)
            assert configuration["image"] is None
            assert (
                configuration["image_error"]
                == "video packet contains codec configuration but no image"
            )
            assert picture["image_error"] is None
            assert picture["image"][:3] == b"\xff\xd8\xff"
            assert (picture["width"], picture["height"]) == (64, 48)
        results.append(rows)
    assert results[0] == results[1]


def test_read_mcap_video_projection_gating_skips_pixel_decoding(tmp_path: Path) -> None:
    path = tmp_path / "video.mcap"
    write_video_mcap(path)

    with Engine() as engine:
        counted = engine.sql(
            f"SELECT count(*) AS messages FROM read_mcap('{path}')"
        ).to_arrow_table()
        metadata_only = engine.sql(
            f"SELECT sequence, width, height FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()

    assert counted["messages"].to_pylist() == [2]
    # A metadata-only visual projection still decodes pixels; the JPEG encode it skips is asserted
    # against the codec leaf in tests/arrow/test_mcap_media.py.
    assert metadata_only["width"].to_pylist() == [None, 64]
    assert metadata_only["height"].to_pylist() == [None, 48]


def test_read_mcap_decodes_foxglove_json_images_and_rejects_invalid_bytes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "json-images.mcap"
    invalid_image = b"this is not a jpeg"
    valid_base64 = base64.b64encode(_PNG_1X1).decode()
    invalid_image_base64 = base64.b64encode(invalid_image).decode()
    write_json_media_mcap(
        path,
        "foxglove.CompressedImage",
        [
            # The declared format is intentionally wrong: the derived visual format comes from
            # the validated bytes, while payload_type preserves the producer declaration.
            {"data": valid_base64, "format": "jpeg"},
            {"data": invalid_image_base64, "format": "jpeg"},
            {"data": "%%%", "format": "png"},
        ],
    )

    with Engine() as engine:
        rows = engine.sql(
            "SELECT sequence, decoded, payload, payload_type, decode_error, image, format, "
            f"width, height, size_bytes, image_error FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()
        payload_only = engine.sql(
            "SELECT sequence, payload, payload_type, decode_error "
            f"FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()
        usable = engine.sql(
            f"SELECT count(*) AS images FROM read_mcap('{path}') "
            "WHERE image IS NOT NULL AND image_error IS NULL"
        ).to_arrow_table()
        nonnull = engine.sql(
            f"SELECT count(*) AS images FROM read_mcap('{path}') WHERE image IS NOT NULL"
        ).to_arrow_table()

    valid, malformed, invalid_base64 = rows.to_pylist()
    assert json.loads(valid["decoded"])["data"] == valid_base64
    assert valid["payload"] == _PNG_1X1
    assert valid["payload_type"] == "jpeg"
    assert valid["decode_error"] is None
    assert valid["image"] == _PNG_1X1
    assert valid["format"] == "png"
    assert (valid["width"], valid["height"]) == (1, 1)
    assert valid["size_bytes"] == len(_PNG_1X1)
    assert valid["image_error"] is None

    assert malformed["payload"] == invalid_image
    assert malformed["payload_type"] == "jpeg"
    assert malformed["decode_error"] is None
    assert malformed["image"] is None
    assert malformed["format"] is None
    assert malformed["width"] is None
    assert malformed["height"] is None
    assert malformed["size_bytes"] is None
    assert malformed["image_error"] is not None

    assert invalid_base64["decoded"] is not None
    assert invalid_base64["payload"] is None
    assert invalid_base64["payload_type"] is None
    assert "invalid base64 data" in invalid_base64["decode_error"]
    assert invalid_base64["image"] is None
    assert "invalid base64 data" in invalid_base64["image_error"]
    assert payload_only.to_pylist() == [
        {
            "sequence": 1,
            "payload": _PNG_1X1,
            "payload_type": "jpeg",
            "decode_error": None,
        },
        {
            "sequence": 2,
            "payload": invalid_image,
            "payload_type": "jpeg",
            "decode_error": None,
        },
        {
            "sequence": 3,
            "payload": None,
            "payload_type": None,
            "decode_error": invalid_base64["decode_error"],
        },
    ]
    assert usable["images"].to_pylist() == [1]
    assert nonnull["images"].to_pylist() == [1]


def test_read_mcap_decodes_stateful_foxglove_json_video(tmp_path: Path) -> None:
    path = tmp_path / "json-video.mcap"
    parameters_only, idr_only = _annex_b_packets()
    write_json_media_mcap(
        path,
        "foxglove.CompressedVideo",
        [
            {"data": base64.b64encode(parameters_only).decode(), "format": "h264"},
            {"data": base64.b64encode(idr_only).decode(), "format": "h264"},
        ],
    )

    with Engine() as engine:
        table = engine.sql(
            "SELECT sequence, payload, payload_type, image, format, width, height, image_error "
            f"FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()

    configuration, picture = table.to_pylist()
    assert configuration["payload"] == parameters_only
    assert configuration["image"] is None
    assert configuration["image_error"] == (
        "video packet contains codec configuration but no image"
    )
    assert picture["payload"] == idr_only
    assert picture["payload_type"] == "h264"
    assert picture["image"][:3] == b"\xff\xd8\xff"
    assert picture["format"] == "jpeg"
    assert (picture["width"], picture["height"]) == (64, 48)
    assert picture["image_error"] is None


def test_read_mcap_message_schema_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path, time_offset=1_700_000_000_000_000_000)

    with Engine() as engine:
        table = engine.sql(f"SELECT * FROM read_mcap('{path}')").to_arrow_table()

    assert table.num_rows == 4
    assert table.column_names == [
        "source",
        "profile",
        "library",
        "topic",
        "channel_id",
        "sequence",
        "log_time",
        "publish_time",
        "log_time_ns",
        "publish_time_ns",
        "message_encoding",
        "channel_metadata",
        "file_metadata",
        "schema_id",
        "schema_name",
        "schema_encoding",
        "schema_data",
        "data",
        "decoded",
        "payload",
        "payload_type",
        "decode_error",
        "image",
        "format",
        "width",
        "height",
        "size_bytes",
        "image_error",
    ]
    assert table.schema.field("log_time").type == pa.timestamp("ns", tz="UTC")
    for name in [
        "source",
        "profile",
        "library",
        "topic",
        "message_encoding",
        "schema_name",
        "schema_encoding",
        "payload_type",
        "decode_error",
        "format",
        "image_error",
    ]:
        assert table.schema.field(name).type == pa.string_view()
    assert table.schema.field("data").type == pa.binary_view()
    assert table.schema.field("schema_data").type == pa.binary_view()
    assert table.schema.field("decoded").type == pa.large_string()
    assert table.schema.field("payload").type == pa.binary_view()
    assert table.schema.field("image").type == pa.binary_view()
    assert table.schema.field("width").type == pa.int32()
    assert table.schema.field("height").type == pa.int32()
    assert table.schema.field("size_bytes").type == pa.int64()
    assert table.schema.field("channel_metadata").type == pa.list_(
        pa.field(
            "item",
            pa.struct(
                [
                    pa.field("key", pa.string(), nullable=False),
                    pa.field("value", pa.string(), nullable=False),
                ]
            ),
            nullable=False,
        )
    )
    assert table.schema.field("file_metadata").type == pa.string_view()
    assert table["source"].to_pylist() == [str(path)] * 4
    assert table["profile"].to_pylist() == ["ros2"] * 4
    assert table["topic"].to_pylist() == [
        "/camera/front/compressed",
        "/imu",
        "/camera/front/compressed",
        "/imu",
    ]
    assert table["schema_name"].to_pylist() == [
        "sensor_msgs/msg/CompressedImage",
        None,
        "sensor_msgs/msg/CompressedImage",
        None,
    ]
    assert table["schema_data"].to_pylist()[0] == b"uint8[] data"
    assert table["channel_metadata"].to_pylist() == [
        [{"key": "frame_id", "value": "front"}],
        [],
        [{"key": "frame_id", "value": "front"}],
        [],
    ]
    expected_file_metadata = (
        '[{"name":"session-metadata","metadata":'
        '{"start-time-unix":"1700000000.125","task-id":"fold_tshirt"}}]'
    )
    assert table["file_metadata"].to_pylist() == [expected_file_metadata] * 4
    assert table["data"].to_pylist() == [b"camera-a", b'{"x":1}', b"camera-b", b'{"x":2}']
    assert table["decoded"].to_pylist() == [None, '{"x":1}', None, '{"x":2}']
    assert table["payload"].to_pylist() == [None] * 4
    assert table["payload_type"].to_pylist() == [None] * 4
    errors = table["decode_error"].to_pylist()
    assert errors[0] == (
        "invalid cdr message for channel 1: unsupported CDR representation identifier 0x6361"
    )
    assert errors[1] is None
    assert errors[2] == errors[0]
    assert errors[3] is None
    assert table["image"].to_pylist() == [None] * 4
    assert table["format"].to_pylist() == [None] * 4
    assert table["width"].to_pylist() == [None] * 4
    assert table["height"].to_pylist() == [None] * 4
    assert table["size_bytes"].to_pylist() == [None] * 4
    assert table["image_error"].to_pylist() == [errors[0], None, errors[0], None]


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_native_session_routes_source_window_independently_of_partition_count(
    tmp_path, monkeypatch, width
):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "16")
    for index in range(9):
        write_mcap(tmp_path / f"{index}.mcap", time_offset=index * 1_000)
    with Engine(
        cache_dir=str(tmp_path / "cache"),
        progress=False,
        reader_config={"source_concurrency": width},
    ) as engine:
        assert engine._session.target_partitions() == 16
        result = engine.sql(f"SELECT source, sequence FROM read_mcap('{tmp_path}/*.mcap')")
        assert f"requested_source_window={width}" in result.explain()
        first = result.to_arrow_table()
        second = result.to_arrow_table()
        assert first.num_rows == second.num_rows == 36
        assert first.column_names == ["source", "sequence"]
        assert first.schema.equals(second.schema)

        # PyArrow's sort kernel does not support every view type used by the
        # native reader. Compare this small fixture's complete row multiset.
        def rows(table):
            return sorted(
                zip(table["source"].to_pylist(), table["sequence"].to_pylist(), strict=True)
            )

        assert rows(first) == rows(second)


def test_native_session_rejects_zero_source_window(tmp_path):
    from chowder import _native

    with pytest.raises(ValueError, match=r"reader\.source_concurrency must be positive"):
        _native.ChowderSession(
            source_registry=None,
            ai_functions=[],
            budget_factory=None,
            result_cache=_native.ResultCache(tmp_path, None),
            source_concurrency=0,
        )


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("limit", [None, 0, 3, 17])
def test_source_window_preserves_sql_order_limit_and_offset(tmp_path, descending, limit):
    expected = []
    for index in range(9):
        path = tmp_path / f"{index}.mcap"
        write_mcap(path, time_offset=index * 1_000)
        for sequence, timestamp in enumerate([100, 110, 200, 210], start=1):
            expected.append(
                {
                    "source": str(path),
                    "sequence": sequence,
                    "log_time_ns": timestamp + index * 1_000,
                }
            )
    expected.sort(key=lambda row: row["log_time_ns"], reverse=descending)
    expected = expected[2:] if limit is None else expected[2 : 2 + limit]
    query = (
        "SELECT source, sequence, log_time_ns "
        f"FROM read_mcap('{tmp_path}/*.mcap') "
        f"ORDER BY log_time_ns {'DESC' if descending else 'ASC'} "
        + ("" if limit is None else f"LIMIT {limit} ")
        + "OFFSET 2"
    )
    for width in [1, 4, 8]:
        with Engine(
            cache_dir=str(tmp_path / f"cache-{width}"),
            progress=False,
            reader_config={"source_concurrency": width},
        ) as engine:
            relation = engine.sql(query)
            assert relation.to_arrow_table().to_pylist() == expected
            assert relation.to_arrow_table().to_pylist() == expected


def test_read_mcap_progress_counts_files_with_messages_as_secondary_work(
    tmp_path: Path, capsys
) -> None:
    write_mcap(tmp_path / "a.mcap")
    write_mcap(tmp_path / "b.mcap", time_offset=1_000)

    with Engine(progress="json") as engine:
        result = engine.sql(f"SELECT sequence FROM read_mcap('{tmp_path}/*.mcap')")
        assert result._used_native_source
        # Display is inert. The explicit consume below owns the only native counter handle.
        assert "An executable query plan." in repr(result)
        assert result.to_arrow_table().num_rows == 8

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    phase = [event for event in events if event.get("phase_id") == "source.read.mcap"]
    assert phase
    final = phase[-1]
    assert final["event"] == "finished" and final["status"] == "success"
    assert final["kind"] == "read" and final["label"] == "Read MCAP"
    assert final["unit"] == "mcap"
    assert final["completed"] == final["total"] == 2
    assert final["metrics"]["messages"] == 8
    assert final["metrics"]["rows_read"] == 8


@pytest.mark.parametrize("file_count", [1, 2])
def test_read_mcap_progress_marks_a_pushed_limit(tmp_path: Path, capsys, file_count: int) -> None:
    for index in range(file_count):
        write_mcap(tmp_path / f"{index}.mcap", time_offset=index * 1_000)

    with Engine(progress="json") as engine:
        table = engine.sql(
            f"SELECT sequence FROM read_mcap('{tmp_path}/*.mcap') LIMIT 1"
        ).to_arrow_table()
        assert table.num_rows == 1

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    final = [
        event
        for event in events
        if event.get("phase_id") == "source.read.mcap" and event["event"] == "finished"
    ][-1]
    assert final["metrics"]["messages"] == 1
    assert final["termination_reason"] == "limit_reached"


def test_read_mcap_progress_keeps_fetch_boundary_at_exact_limit(tmp_path: Path, capsys) -> None:
    write_mcap(tmp_path / "a.mcap")

    with Engine(progress="json") as engine:
        table = engine.sql(
            f"SELECT sequence FROM read_mcap('{tmp_path}/*.mcap') LIMIT 4"
        ).to_arrow_table()
        assert table.num_rows == 4

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    final = [
        event
        for event in events
        if event.get("phase_id") == "source.read.mcap" and event["event"] == "finished"
    ][-1]
    assert final["completed"] == final["total"] == 1
    assert final["metrics"]["messages"] == 4
    assert final["termination_reason"] == "limit_reached"


def test_read_mcap_recursive_reset_registers_fresh_limit_state(tmp_path: Path, capsys) -> None:
    path = tmp_path / "recursive.mcap"
    write_mcap(path)

    with Engine(progress="json") as engine:
        table = engine.sql(
            f"""
            WITH RECURSIVE nums AS (
                SELECT 1
                UNION ALL
                SELECT nums."Int64(1)" + 1
                FROM nums
                CROSS JOIN (SELECT sequence FROM read_mcap('{path}') LIMIT 1) source
                WHERE nums."Int64(1)" < 2
            )
            SELECT * FROM nums ORDER BY 1
            """
        ).to_arrow_table()
        assert table.column(0).to_pylist() == [1, 2]

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finished = [
        event
        for event in events
        if event.get("phase_id") == "source.read.mcap" and event["event"] == "finished"
    ]
    assert finished
    assert finished[-1]["metrics"]["messages"] == 1
    assert finished[-1]["termination_reason"] == "limit_reached"


def test_read_mcap_count_query_keeps_file_progress(tmp_path: Path, capsys) -> None:
    write_mcap(tmp_path / "a.mcap")
    write_mcap(tmp_path / "b.mcap", time_offset=1_000)

    with Engine(progress="json") as engine:
        result = engine.sql(f"SELECT count(*) AS n FROM read_mcap('{tmp_path}/*.mcap')")
        assert result.to_arrow_table()["n"].to_pylist() == [8]

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    final = [
        event
        for event in events
        if event.get("phase_id") == "source.read.mcap" and event["event"] == "finished"
    ][-1]
    assert final["completed"] == final["total"] == 2
    assert final["metrics"]["messages"] == 8


def test_read_mcap_file_metadata_is_polars_compatible(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)

    with Engine() as engine:
        frame = engine.sql(f"SELECT file_metadata FROM read_mcap('{path}') LIMIT 1").to_polars()
        grouped = engine.sql(
            f"SELECT file_metadata, count(*) AS messages FROM read_mcap('{path}') "
            "GROUP BY file_metadata"
        ).to_polars()

    assert frame.item() == (
        '[{"name":"session-metadata","metadata":'
        '{"start-time-unix":"1700000000.125","task-id":"fold_tshirt"}}]'
    )
    assert grouped["file_metadata"].item() == frame.item()
    assert grouped["messages"].item() == 4


def test_read_mcap_binary_and_string_views_are_polars_compatible(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)

    with Engine() as engine:
        frame = engine.sql(
            f"SELECT source, topic, data, payload, payload_type, decode_error "
            f"FROM read_mcap('{path}') ORDER BY sequence"
        ).to_polars()

    assert frame["source"].to_list() == [str(path)] * 4
    assert frame["topic"].to_list() == [
        "/camera/front/compressed",
        "/imu",
        "/camera/front/compressed",
        "/imu",
    ]
    assert frame["data"].to_list() == [b"camera-a", b'{"x":1}', b"camera-b", b'{"x":2}']
    assert frame["payload"].to_list() == [None] * 4
    assert frame["payload_type"].to_list() == [None] * 4
    assert frame["decode_error"].to_list() == [
        "invalid cdr message for channel 1: unsupported CDR representation identifier 0x6361",
        None,
        "invalid cdr message for channel 1: unsupported CDR representation identifier 0x6361",
        None,
    ]


def test_read_mcap_is_the_only_public_mcap_table_function() -> None:
    unauthorized = (
        "read_mcap_info",
        "read_mcap_channels",
        "read_mcap_schemas",
        "read_mcap_attachments",
    )
    with Engine() as engine:
        for name in unauthorized:
            assert not hasattr(engine, name)
            with pytest.raises(Exception, match=name):
                engine.sql(f"SELECT * FROM {name}('missing.mcap')").to_arrow_table()


def test_read_mcap_header_and_message_header_pushdowns(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)
    query = (
        f"SELECT sequence FROM read_mcap('{path}') "
        "WHERE profile = 'ros2' AND library = 'chowder-python-fixture' "
        "AND sequence > 1 AND publish_time_ns < 210 ORDER BY sequence"
    )

    with Engine() as engine:
        plan = engine._session.physical_plan_string(query)
        table = engine.sql(query).to_arrow_table()

    assert "profiles" in plan
    assert "libraries" in plan
    assert "sequence_start: 2" in plan
    assert "publish_end: 210" in plan
    assert table["sequence"].to_pylist() == [2, 3]


def test_read_mcap_distinct_and_calendar_grouping_sql_semantics(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)

    with Engine() as engine:
        distinct = engine.sql(
            f"SELECT count(DISTINCT topic) AS topics FROM read_mcap('{path}')"
        ).to_arrow_table()
        by_date = engine.sql(
            f"SELECT CAST(log_time AS DATE) AS day, count(*) AS messages "
            f"FROM read_mcap('{path}') GROUP BY ALL"
        ).to_arrow_table()
        by_day = engine.sql(
            f"SELECT date_trunc('day', log_time) AS day, count(*) AS messages "
            f"FROM read_mcap('{path}') GROUP BY ALL"
        ).to_arrow_table()

    assert distinct["topics"].to_pylist() == [2]
    assert by_date.to_pydict() == {"day": [date(1970, 1, 1)], "messages": [4]}
    assert by_day.to_pydict() == {
        "day": [datetime(1970, 1, 1, tzinfo=UTC)],
        "messages": [4],
    }


def test_read_mcap_explain_analyze_reports_actual_io_metrics(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)

    with Engine() as engine:
        explained = engine.sql(
            f"EXPLAIN ANALYZE SELECT sequence FROM read_mcap('{path}')"
        ).to_arrow_table()

    text = "\n".join(str(value) for row in explained.to_pylist() for value in row.values())
    assert "mcap_range_requests=" in text
    assert "mcap_range_bytes_requested=" in text
    assert "mcap_bytes_read=" in text
    assert "mcap_range_elapsed_time=" in text
    assert "mcap_chunk_decode_time=" in text
    assert "mcap_projected_decode_time=" in text
    assert "mcap_arrow_build_time=" in text
    assert "output_rows=4" in text


def test_read_mcap_decoding_is_row_total_and_sql_composable(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)
    path.write_bytes(path.read_bytes().replace(b'{"x":2}', b"notjson"))

    with Engine() as engine:
        table = engine.sql(
            f"SELECT sequence, data, decoded, decode_error FROM read_mcap('{path}') "
            "ORDER BY sequence"
        ).to_arrow_table()

    assert table["sequence"].to_pylist() == [1, 2, 3, 4]
    assert table["decoded"].to_pylist() == [None, '{"x":1}', None, None]
    assert table["data"].to_pylist()[3] == b"notjson"
    assert "invalid JSON message" in table["decode_error"].to_pylist()[3]


def test_read_mcap_invalid_utf8_json_is_a_row_local_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid-utf8.mcap"
    write_mcap(path, json_messages=(b'{"x":1}', b'{"x":"caf\xff"}'))

    with Engine() as engine:
        table = engine.sql(
            f"SELECT sequence, decoded, decode_error FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()

    rows = {row["sequence"]: row for row in table.to_pylist()}
    assert set(rows) == {1, 2, 3, 4}
    assert rows[2] == {"sequence": 2, "decoded": '{"x":1}', "decode_error": None}
    assert rows[4]["decoded"] is None
    assert "invalid JSON message: invalid UTF-8" in rows[4]["decode_error"]


def test_read_mcap_decodes_ros1_and_ros2_through_sql(tmp_path: Path) -> None:
    path = tmp_path / "ros.mcap"
    write_ros_mcap(path)

    with Engine() as engine:
        table = engine.sql(
            f"SELECT sequence, decoded, payload, payload_type, decode_error "
            f"FROM read_mcap('{path}') ORDER BY sequence"
        ).to_arrow_table()

    rows = table.to_pylist()
    assert json.loads(rows[0]["decoded"]) == {
        "id": 7,
        "format": "jpeg",
        "data": {"$payload": True, "byteLength": 3},
    }
    assert rows[0]["payload"] == b"\xff\xd8\xff"
    assert rows[0]["payload_type"] == "jpeg"
    assert rows[0]["decode_error"] is None
    assert json.loads(rows[1]["decoded"]) == {
        "id": 8,
        "format": "h264",
        "data": {"$payload": True, "byteLength": 5},
    }
    assert rows[1]["payload"] == b"\x00\x00\x00\x01\x65"
    assert rows[1]["payload_type"] == "h264"
    assert rows[1]["decode_error"] is None
    assert rows[2]["decoded"] is None
    assert rows[2]["payload"] is None
    assert "parameter-list XCDR1" in rows[2]["decode_error"]


def test_read_mcap_channel_metadata_composes_in_group_by_and_distinct(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)

    with Engine() as engine:
        grouped = engine.sql(
            f"SELECT channel_metadata, count(*) AS n FROM read_mcap('{path}') "
            "GROUP BY channel_metadata"
        ).to_arrow_table()
        distinct = engine.sql(
            f"SELECT DISTINCT channel_metadata FROM read_mcap('{path}')"
        ).to_arrow_table()

    grouped_rows = {
        tuple((entry["key"], entry["value"]) for entry in row["channel_metadata"]): row["n"]
        for row in grouped.to_pylist()
    }
    distinct_values = {
        tuple((entry["key"], entry["value"]) for entry in value)
        for value in distinct["channel_metadata"].to_pylist()
    }
    assert grouped_rows == {(("frame_id", "front"),): 2, (): 2}
    assert distinct_values == {(("frame_id", "front"),), ()}


def test_read_mcap_schema_data_binary_view_composes_in_group_by(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)

    with Engine() as engine:
        grouped = engine.sql(
            f"SELECT schema_data, count(*) AS n FROM read_mcap('{path}') "
            "GROUP BY schema_data ORDER BY schema_data IS NULL"
        ).to_arrow_table()

    assert grouped["schema_data"].to_pylist() == [b"uint8[] data", None]
    assert grouped["n"].to_pylist() == [2, 2]


def test_read_mcap_projection_topic_time_pushdown_and_limit(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path, time_offset=1_700_000_000_000_000_000)
    with Engine() as engine:
        query = (
            "SELECT topic, log_time_ns, data "
            f"FROM read_mcap('{path}') "
            "WHERE topic = '/camera/front/compressed' "
            "AND log_time >= TIMESTAMP '2023-11-14 22:13:20.000000150 UTC' "
            "LIMIT 1"
        )
        plan = engine._session.physical_plan_string(query)
        table = engine.sql(query).to_arrow_table()
    assert "McapExec" in plan
    assert 'topics: Some({"/camera/front/compressed"})' in plan
    assert "start: 1700000000000000150" in plan
    assert "limit=Some(1)" in plan
    assert "decoded" not in plan
    assert table.to_pydict() == {
        "topic": ["/camera/front/compressed"],
        "log_time_ns": [1_700_000_000_000_000_200],
        "data": [b"camera-b"],
    }


@pytest.mark.parametrize(
    ("predicate", "expected_sequences"),
    [
        ("topic = '/imu' OR sequence = 1", [1, 2, 4]),
        ("topic NOT IN ('/imu')", [1, 3]),
    ],
)
def test_read_mcap_retains_filter_for_non_pushable_predicates(
    tmp_path: Path, predicate: str, expected_sequences: list[int]
) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)
    query = f"SELECT sequence FROM read_mcap('{path}') WHERE {predicate} ORDER BY sequence"

    with Engine() as engine:
        plan = engine._session.physical_plan_string(query)
        table = engine.sql(query).to_arrow_table()

    assert "FilterExec" in plan
    assert table["sequence"].to_pylist() == expected_sequences


def test_read_mcap_glob_count_group_by_and_bare_path(tmp_path: Path) -> None:
    write_mcap(tmp_path / "a.mcap")
    write_mcap(tmp_path / "b.mcap", time_offset=1_000)
    glob = f"{tmp_path}/*.mcap"
    with Engine() as engine:
        # Exercise GROUP BY ALL and the accepted trailing-comma spelling on the linear fallback;
        # the indexed real-file test below also verifies its metadata-only physical plan.
        grouped_result = engine.sql(
            f"SELECT topic, count(*) AS n, FROM read_mcap('{glob}') GROUP BY ALL ORDER BY topic"
        )
        grouped = grouped_result.to_arrow_table()
        explicit = engine.sql(f"SELECT count(*) AS n FROM read_mcap('{glob}')").to_arrow_table()
        bare = engine.sql(f'SELECT count(*) AS n FROM "{glob}"').to_arrow_table()
    assert grouped.to_pydict() == {
        "topic": ["/camera/front/compressed", "/imu"],
        "n": [4, 4],
    }
    assert explicit["n"].to_pylist() == [8]
    assert bare.equals(explicit)


def test_engine_read_mcap_and_no_match_fixed_schema(tmp_path: Path) -> None:
    path = tmp_path / "run.mcap"
    write_mcap(path)
    with Engine() as engine:
        table = engine.read_mcap(path).to_arrow_table()
        empty = engine.read_mcap(tmp_path / "missing*.mcap").to_arrow_table()
    assert table.num_rows == 4
    assert empty.num_rows == 0
    assert empty.schema == table.schema


def test_read_mcap_explicit_path_does_not_require_extension(tmp_path: Path) -> None:
    path = tmp_path / "robot-log"
    write_mcap(path)
    with Engine() as engine:
        table = engine.read_mcap(path).to_arrow_table()
    assert table.num_rows == 4


def test_read_mcap_timestamp_filter_excludes_unrepresentable_values(tmp_path: Path) -> None:
    path = tmp_path / "future.mcap"
    offset = 2**63 + 1_000
    write_mcap(path, time_offset=offset)
    with Engine() as engine:
        timestamp_count = engine.sql(
            f"SELECT count(*) AS n FROM read_mcap('{path}') "
            "WHERE log_time >= TIMESTAMP '1970-01-01 00:00:00 UTC'"
        ).to_arrow_table()
        raw_count = engine.sql(
            f"SELECT count(*) AS n FROM read_mcap('{path}') WHERE log_time_ns >= {offset}"
        ).to_arrow_table()
    assert timestamp_count["n"].to_pylist() == [0]
    assert raw_count["n"].to_pylist() == [4]


def test_engine_read_mcap_checks_closed_state(tmp_path: Path) -> None:
    engine = Engine()
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.read_mcap(tmp_path / "run.mcap")


def test_read_mcap_corrupt_file_fails_with_source_context(tmp_path: Path) -> None:
    path = tmp_path / "bad.mcap"
    path.write_bytes(b"not an mcap")
    with Engine() as engine, pytest.raises(Exception, match=r"read_mcap.*bad\.mcap"):
        engine.read_mcap(path).to_arrow_table()


def test_read_mcap_s3_glob_and_explicit_object(tmp_path: Path, moto_s3) -> None:
    """The native provider serves both globbed and explicit S3 objects."""
    local = tmp_path / "seed.mcap"
    write_mcap(local)
    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="robot/run.mcap", Body=local.read_bytes())
    uri = "s3://docs/robot/run.mcap"
    with Engine() as engine:
        rows = engine.sql(
            "SELECT topic, sequence FROM read_mcap('s3://docs/robot/*.mcap') "
            "WHERE topic = '/imu' ORDER BY sequence"
        ).to_arrow_table()
        bare_count = engine.sql(f'SELECT count(*) AS n FROM "{uri}"').to_arrow_table()
    assert rows.to_pydict() == {"topic": ["/imu", "/imu"], "sequence": [2, 4]}
    assert bare_count["n"].to_pylist() == [4]


@_requires_hf_mcap_e2e
def test_read_mcap_hugging_face_real_world_e2e() -> None:
    """Read a private 10.2 GiB robotics log without materializing it.

    ``count(*)`` exercises the footer/summary metadata path, while ``LIMIT 1`` proves that an
    indexed message chunk, its protobuf Channel, and its embedded Schema are readable. The bucket
    README records the pinned Labelbox source revision, CC-BY-4.0 attribution, and content hashes.
    """
    _require_hf_mcap_token()

    with Engine(progress=False) as engine:
        count = engine.sql(
            f"SELECT count(*) AS messages FROM read_mcap('{_HF_E2E_URI}')"
        ).to_arrow_table()
        grouped_result = engine.sql(
            f"SELECT topic, count(*) AS messages, FROM read_mcap('{_HF_E2E_URI}') GROUP BY ALL"
        )
        grouped_plan = grouped_result.explain()
        grouped = grouped_result.to_arrow_table()
        filtered_count_result = engine.sql(
            "SELECT count(*) AS messages "
            f"FROM read_mcap('{_HF_E2E_URI}') WHERE topic = '/left-arm-proprio'"
        )
        filtered_count_plan = filtered_count_result.explain()
        filtered_count = filtered_count_result.to_arrow_table()
        bounds_result = engine.sql(
            "SELECT min(log_time_ns) AS start_ns, max(log_time_ns) AS end_ns "
            f"FROM read_mcap('{_HF_E2E_URI}')"
        )
        bounds_plan = bounds_result.explain()
        bounds = bounds_result.to_arrow_table()
        first_second_result = engine.sql(
            "SELECT count(*) AS messages "
            f"FROM read_mcap('{_HF_E2E_URI}') WHERE log_time_ns < 1000000000"
        )
        first_second_plan = first_second_result.explain()
        first_second = first_second_result.to_arrow_table()
        earliest_result = engine.sql(
            f"SELECT log_time_ns FROM read_mcap('{_HF_E2E_URI}') ORDER BY log_time_ns LIMIT 1"
        )
        earliest_plan = earliest_result.explain()
        earliest = earliest_result.to_arrow_table()
        latest_result = engine.sql(
            f"SELECT log_time_ns FROM read_mcap('{_HF_E2E_URI}') ORDER BY log_time_ns DESC LIMIT 1"
        )
        latest_plan = latest_result.explain()
        latest = latest_result.to_arrow_table()
        first = engine.sql(
            "SELECT topic, message_encoding, schema_name, sequence, log_time_ns, "
            "decoded, payload, payload_type, decode_error "
            f"FROM read_mcap('{_HF_E2E_URI}') LIMIT 1"
        ).to_arrow_table()
        first_video_rows = engine.sql(
            "SELECT log_time_ns, payload, image, format, width, height, size_bytes, image_error "
            f"FROM read_mcap('{_HF_E2E_URI}') "
            "WHERE topic = '/left-wrist-camera/image-raw' LIMIT 3"
        ).to_arrow_table()

    assert count["messages"].to_pylist() == [244_665]
    assert "McapSummaryAggregateExec" in grouped_plan
    assert "chunks=0" in grouped_plan
    assert grouped.num_rows == 20
    assert sum(grouped["messages"].to_pylist()) == 244_665
    assert "McapSummaryAggregateExec" in filtered_count_plan
    assert filtered_count["messages"].to_pylist() == [44_825]
    assert "McapSummaryAggregateExec" in bounds_plan
    assert bounds.to_pydict() == {"start_ns": [0], "end_ns": [179_312_692_676]}
    assert "McapMessageIndexAggregateExec" in first_second_plan
    assert first_second["messages"].to_pylist() == [1_290]
    assert "time_order=Some(Ascending)" in earliest_plan
    assert "dynamic_time_filter=true" in earliest_plan
    assert earliest["log_time_ns"].to_pylist() == [0]
    assert "time_order=Some(Descending)" in latest_plan
    assert "dynamic_time_filter=true" in latest_plan
    assert latest["log_time_ns"].to_pylist() == [179_312_692_676]
    row = first.to_pylist()[0]
    payload = row.pop("payload")
    decoded = json.loads(row.pop("decoded"))
    assert row == {
        "topic": "/left-wrist-camera/image-raw",
        "message_encoding": "protobuf",
        "schema_name": "foxglove.CompressedVideo",
        "sequence": 0,
        "log_time_ns": 214_556_676,
        "payload_type": "h265",
        "decode_error": None,
    }
    assert payload is not None
    assert len(payload) == decoded["data"]["byteLength"] == 113
    assert decoded["data"]["$payload"] is True
    assert decoded["format"] == "h265"
    assert decoded["frameId"] == "L_zed_left_camera_optical_frame"
    video_rows = first_video_rows.to_pylist()
    assert [row["log_time_ns"] for row in video_rows] == [214_556_676, 231_308_676, 248_061_676]
    assert video_rows[0]["image"] is None
    assert video_rows[0]["image_error"] == (
        "video packet contains codec configuration but no image"
    )
    for row in video_rows[1:]:
        assert row["payload"] is not None
        assert row["image"][:3] == b"\xff\xd8\xff"
        assert row["format"] == "jpeg"
        assert (row["width"], row["height"]) == (1920, 1080)
        assert row["size_bytes"] == len(row["image"])
        assert row["image_error"] is None


@_requires_hf_mcap_e2e
def test_read_mcap_hugging_face_ros2_real_world_e2e() -> None:
    """Exercise standard and custom ROS 2 CDR schemas in controlled remote fixtures."""
    _require_hf_mcap_token()

    with Engine(progress=False) as engine:
        robotis_summary = engine.sql(
            "SELECT profile, message_encoding, schema_encoding, count(*) AS messages "
            f"FROM read_mcap('{_HF_ROBOTIS_ROS2_E2E_URI}') GROUP BY ALL"
        ).to_arrow_table()
        robotis_joint_state = engine.sql(
            "SELECT schema_name, decoded, decode_error "
            f"FROM read_mcap('{_HF_ROBOTIS_ROS2_E2E_URI}') "
            "WHERE topic = '/joint_states' LIMIT 1"
        ).to_arrow_table()
        robotis_image = engine.sql(
            "SELECT payload, image, format, width, height, size_bytes, image_error "
            f"FROM read_mcap('{_HF_ROBOTIS_ROS2_E2E_URI}') "
            "WHERE schema_name = 'sensor_msgs/msg/CompressedImage' LIMIT 1"
        ).to_arrow_table()

        treescope_summary = engine.sql(
            "SELECT profile, message_encoding, schema_encoding, count(*) AS messages "
            f"FROM read_mcap('{_HF_TREESCOPE_ROS2_E2E_URI}') GROUP BY ALL"
        ).to_arrow_table()
        treescope_tf = engine.sql(
            "SELECT schema_name, decoded, decode_error "
            f"FROM read_mcap('{_HF_TREESCOPE_ROS2_E2E_URI}') "
            "WHERE topic = '/refined/tf' LIMIT 1"
        ).to_arrow_table()
        treescope_custom = engine.sql(
            "SELECT schema_name, decode_error "
            f"FROM read_mcap('{_HF_TREESCOPE_ROS2_E2E_URI}') "
            "WHERE topic = '/os_node/lidar_packets' LIMIT 1"
        ).to_arrow_table()

    assert robotis_summary.to_pydict() == {
        "profile": ["ros2"],
        "message_encoding": ["cdr"],
        "schema_encoding": ["ros2msg"],
        "messages": [7_281],
    }
    robotis_row = robotis_joint_state.to_pylist()[0]
    assert robotis_row["schema_name"] == "sensor_msgs/msg/JointState"
    assert robotis_row["decode_error"] is None
    assert set(json.loads(robotis_row["decoded"])) == {
        "header",
        "name",
        "position",
        "velocity",
        "effort",
    }
    image_row = robotis_image.to_pylist()[0]
    assert image_row["payload"] == image_row["image"]
    assert image_row["image"][:3] == b"\xff\xd8\xff"
    assert image_row["format"] == "jpeg"
    assert (image_row["width"], image_row["height"]) == (640, 480)
    assert image_row["size_bytes"] == len(image_row["image"])
    assert image_row["image_error"] is None

    assert treescope_summary.to_pydict() == {
        "profile": ["ros2"],
        "message_encoding": ["cdr"],
        "schema_encoding": ["ros2msg"],
        "messages": [18_680],
    }
    tf_row = treescope_tf.to_pylist()[0]
    assert tf_row["schema_name"] == "tf2_msgs/msg/TFMessage"
    assert tf_row["decode_error"] is None
    assert json.loads(tf_row["decoded"])["transforms"]
    assert treescope_custom.to_pylist() == [
        {"schema_name": "ouster_ros/msg/PacketMsg", "decode_error": None}
    ]


@_requires_hf_mcap_e2e
def test_read_mcap_hugging_face_ros1_official_e2e() -> None:
    """Decode the official MCAP repository's genuine ROS 1 fixture remotely."""
    _require_hf_mcap_token()

    with Engine(progress=False) as engine:
        summary = engine.sql(
            "SELECT profile, message_encoding, schema_encoding, count(*) AS messages "
            f"FROM read_mcap('{_HF_FOXGLOVE_ROS1_E2E_URI}') GROUP BY ALL"
        ).to_arrow_table()
        messages = engine.sql(
            "SELECT topic, schema_name, decoded, decode_error "
            f"FROM read_mcap('{_HF_FOXGLOVE_ROS1_E2E_URI}') "
            "ORDER BY topic, sequence"
        ).to_arrow_table()

    assert summary.to_pydict() == {
        "profile": ["ros1"],
        "message_encoding": ["ros1"],
        "schema_encoding": ["ros1msg"],
        "messages": [3],
    }
    rows = messages.to_pylist()
    for row in rows:
        row["decoded"] = json.loads(row["decoded"])
    assert rows == [
        {
            "topic": "/chatter",
            "schema_name": "std_msgs/String",
            "decoded": {"data": "hello world"},
            "decode_error": None,
        },
        {
            "topic": "/chatter",
            "schema_name": "std_msgs/String",
            "decoded": {"data": "hello again"},
            "decode_error": None,
        },
        {
            "topic": "/diagnostics",
            "schema_name": "std_msgs/String",
            "decoded": {"data": "diagnostics"},
            "decode_error": None,
        },
    ]
