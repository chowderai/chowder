use super::*;
use arrow::array::{
    Array, BinaryViewArray, Date32Array, Int32Array, Int64Array, LargeStringArray, StringViewArray,
    TimestampNanosecondArray, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::compute::SortOptions;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion::functions_aggregate::count::count_udaf;
use datafusion::functions_aggregate::min_max::{max_udaf, min_udaf};
use datafusion::logical_expr::{
    AccumulatorFactoryFunction, AggregateUDF, SimpleAggregateUDF, Volatility,
};
use datafusion::physical_expr::aggregate::AggregateExprBuilder;
use datafusion::physical_expr::expressions::{col, lit};
use futures::stream::BoxStream;
use mcap::records::MessageHeader;
use mcap::{Attachment, Compression, WriteOptions};
use object_store::memory::InMemory;
use object_store::{
    CopyOptions, Error as ObjectStoreError, GetOptions, GetResult, GetResultPayload, ListResult,
    MultipartUpload, ObjectMeta, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as ObjectStoreResult,
};
use prost::Message as _;
use prost_reflect::prost_types::field_descriptor_proto::{Label, Type};
use prost_reflect::prost_types::{
    DescriptorProto, FieldDescriptorProto, FileDescriptorProto, FileDescriptorSet,
};
use serde_json::Value as JsonValue;
use std::borrow::Cow;
use std::fmt::{Display, Formatter};
use std::io::Cursor;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Debug)]
enum RangeResponseFault {
    ChangedIdentity,
    WrongRange,
    ShortBody,
    ExcessBody,
    LateFailure,
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<InMemory>,
    object_size: u64,
    bytes_read: AtomicU64,
    range_requests: AtomicUsize,
    full_read: AtomicBool,
    range_delay: Duration,
    body_failures_remaining: AtomicUsize,
    response_fault: Mutex<Option<RangeResponseFault>>,
    ranges_in_flight: AtomicUsize,
    max_ranges_in_flight: AtomicUsize,
    ranges: Mutex<Vec<Range<u64>>>,
    range_gate: Mutex<Option<Arc<tokio::sync::Semaphore>>>,
    range_started: tokio::sync::Notify,
}

struct CountedRange<'a>(&'a CountingStore);

impl Drop for CountedRange<'_> {
    fn drop(&mut self) {
        self.0.ranges_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Display for CountingStore {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("CountingStore")
    }
}

impl CountingStore {
    fn record_range(&self, range: Range<u64>) {
        self.range_requests.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(range.end - range.start, Ordering::Relaxed);
        self.ranges
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(range);
        self.range_started.notify_one();
    }

    fn reset_concurrency(&self) {
        assert_eq!(self.ranges_in_flight.load(Ordering::Relaxed), 0);
        self.max_ranges_in_flight.store(0, Ordering::Relaxed);
    }

    async fn wait_for_read(&self) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while self.range_requests.load(Ordering::Relaxed) == 0 {
                self.range_started.notified().await;
            }
        })
        .await
        .expect("source was not admitted");
    }

    async fn delay_range(&self) -> CountedRange<'_> {
        let active = self.ranges_in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        let owned = CountedRange(self);
        self.max_ranges_in_flight
            .fetch_max(active, Ordering::Relaxed);
        let gate = self.range_gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            let _permit = gate.acquire().await.expect("test range gate stays open");
        }
        if !self.range_delay.is_zero() {
            tokio::time::sleep(self.range_delay).await;
        }
        owned
    }

    fn maybe_fail_body(&self, mut result: GetResult) -> GetResult {
        if self
            .body_failures_remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                remaining.checked_sub(1)
            })
            .is_ok()
        {
            let error = ObjectStoreError::Generic {
                store: "flaky-test",
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::ConnectionReset,
                    "injected response body reset",
                )),
            };
            result.payload =
                GetResultPayload::Stream(futures::stream::once(async move { Err(error) }).boxed());
        }
        if let Some(fault) = self.response_fault.lock().unwrap().as_ref() {
            match fault {
                RangeResponseFault::ChangedIdentity | RangeResponseFault::WrongRange => {
                    match fault {
                        RangeResponseFault::ChangedIdentity => {
                            result.meta.e_tag = Some("changed-object".into());
                        }
                        _ => result.range = 0..result.meta.size,
                    }
                    result.payload = GetResultPayload::Stream(
                        futures::stream::poll_fn(|_| {
                            panic!("invalid range headers must be rejected before body polling")
                        })
                        .boxed(),
                    );
                }
                RangeResponseFault::ShortBody => {
                    result.payload = GetResultPayload::Stream(
                        futures::stream::iter([Ok(Bytes::from_static(b"abc"))]).boxed(),
                    );
                }
                RangeResponseFault::ExcessBody => {
                    result.payload = GetResultPayload::Stream(
                        futures::stream::iter([Ok(Bytes::from_static(b"0123456789"))]).boxed(),
                    );
                }
                RangeResponseFault::LateFailure => {
                    result.payload = GetResultPayload::Stream(
                        futures::stream::iter([
                            Ok(Bytes::from_static(b"01234567")),
                            Err(ObjectStoreError::Generic {
                                store: "flaky-test",
                                source: std::io::Error::new(
                                    std::io::ErrorKind::ConnectionReset,
                                    "failure after all requested bytes",
                                )
                                .into(),
                            }),
                        ])
                        .boxed(),
                    );
                }
            }
        }
        result
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        options: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        options: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        if let Some(requested) = &options.range {
            self.record_range(
                requested
                    .as_range(self.object_size)
                    .expect("valid test range"),
            );
            let _range = self.delay_range().await;
            let result = self
                .inner
                .get_opts(location, options)
                .await
                .map(|result| self.maybe_fail_body(result));
            return result;
        } else {
            self.full_read.store(true, Ordering::Relaxed);
            self.bytes_read
                .fetch_add(self.object_size, Ordering::Relaxed);
        }
        self.inner
            .get_opts(location, options)
            .await
            .map(|result| self.maybe_fail_body(result))
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> ObjectStoreResult<Vec<Bytes>> {
        for range in ranges {
            self.record_range(range.clone());
        }
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjectPath>,
        offset: &ObjectPath,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> ObjectStoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: RenameOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

fn fixture(options: WriteOptions) -> Vec<u8> {
    fixture_with_metadata(options, &[])
}

fn fixture_with_metadata(options: WriteOptions, metadata: &[Metadata]) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = options
            .profile("ros2")
            .library("chowder-test")
            .create(cursor)
            .unwrap();
        let schema = writer
            .add_schema(
                "sensor_msgs/msg/CompressedImage",
                "ros2msg",
                b"uint8[] data",
            )
            .unwrap();
        let camera = writer
            .add_channel(
                schema,
                "/camera/front/compressed",
                "cdr",
                &BTreeMap::from([("frame_id".to_string(), "front".to_string())]),
            )
            .unwrap();
        let imu = writer
            .add_channel(0, "/imu", "json", &BTreeMap::new())
            .unwrap();
        for (channel_id, sequence, log_time, data) in [
            (camera, 1, 100, b"camera-a".as_slice()),
            (imu, 2, 110, b"{\"x\":1}".as_slice()),
            (camera, 3, 200, b"camera-b".as_slice()),
            (imu, 4, 210, b"{\"x\":2}".as_slice()),
        ] {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id,
                        sequence,
                        log_time,
                        publish_time: log_time + 5,
                    },
                    data,
                )
                .unwrap();
        }
        for record in metadata {
            writer.write_metadata(record).unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn first_record_offset(bytes: &[u8], wanted: u8) -> usize {
    let mut position = mcap::MAGIC.len();
    while position < bytes.len() {
        let (opcode, body) = next_record_range(bytes, position, "test fixture").unwrap();
        if opcode == wanted {
            return position;
        }
        position = body.end;
    }
    panic!("fixture has no record with opcode {wanted:#04x}");
}

fn first_chunk_offset(bytes: &[u8]) -> usize {
    first_record_offset(bytes, op::CHUNK)
}

fn first_record_bytes(bytes: &[u8], wanted: u8) -> Vec<u8> {
    let start = first_record_offset(bytes, wanted);
    let (_, body) = next_record_range(bytes, start, "test fixture").unwrap();
    bytes[start..body.end].to_vec()
}

fn patch_chunk_uncompressed_size(bytes: &mut [u8], chunk_start: usize, value: u64) {
    let start = chunk_start + MCAP_RECORD_HEADER_LEN + MCAP_CHUNK_UNCOMPRESSED_SIZE_OFFSET;
    bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
}

fn patch_chunk_compression_name_size(bytes: &mut [u8], chunk_start: usize, value: u32) {
    let start = chunk_start + MCAP_RECORD_HEADER_LEN + MCAP_CHUNK_COMPRESSION_LENGTH_OFFSET;
    bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
}

fn patch_chunk_index_compression_name_size(bytes: &mut [u8], chunk_index_start: usize, value: u32) {
    let body_start = chunk_index_start + MCAP_RECORD_HEADER_LEN;
    let map_length_offset = body_start + MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN - 4;
    let map_length = u32::from_le_bytes(
        bytes[map_length_offset..map_length_offset + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let compression_length_offset = body_start
        + MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN
        + map_length
        + MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN
        - 4;
    bytes[compression_length_offset..compression_length_offset + 4]
        .copy_from_slice(&value.to_le_bytes());
}

fn patch_chunk_index_map_size(bytes: &mut [u8], chunk_index_start: usize, value: u32) {
    let offset = chunk_index_start + MCAP_RECORD_HEADER_LEN + MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN - 4;
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn zstd_compression_bomb_fixture(emit_summary: bool) -> Vec<u8> {
    let mut options = WriteOptions::new()
        .compression(Some(Compression::Zstd))
        .compression_threads(0)
        .chunk_size(None);
    if !emit_summary {
        options = options
            .emit_summary_records(false)
            .emit_summary_offsets(false);
    }
    let mut bytes = Vec::new();
    {
        let mut writer = options.create(Cursor::new(&mut bytes)).unwrap();
        let channel = writer
            .add_channel(0, "/repetitive", "binary", &BTreeMap::new())
            .unwrap();
        let payload = vec![0_u8; MCAP_COMPRESSION_RATIO_ALLOWANCE_BYTES as usize + 2 * 1024 * 1024];
        writer
            .write_to_known_channel(
                &MessageHeader {
                    channel_id: channel,
                    sequence: 1,
                    log_time: 1,
                    publish_time: 1,
                },
                &payload,
            )
            .unwrap();
        writer.finish().unwrap();
    }
    assert!(
        bytes.len() < 128 * 1024,
        "the adversarial fixture should remain tiny on disk"
    );
    bytes
}

fn post_data_end_bomb_fixture(summary: bool) -> Vec<u8> {
    let bomb = first_record_bytes(&zstd_compression_bomb_fixture(false), op::CHUNK);
    let mut bytes = fixture(if summary {
        WriteOptions::new()
    } else {
        WriteOptions::new()
            .emit_summary_records(false)
            .emit_summary_offsets(false)
    });
    let insertion = if summary {
        let footer = first_record_offset(&bytes, op::FOOTER);
        usize::try_from(u64::from_le_bytes(
            bytes[footer + MCAP_RECORD_HEADER_LEN..footer + MCAP_RECORD_HEADER_LEN + 8]
                .try_into()
                .unwrap(),
        ))
        .unwrap()
    } else {
        first_record_offset(&bytes, op::FOOTER)
    };
    bytes.splice(insertion..insertion, bomb);
    bytes
}

fn pre_header_bomb_fixture() -> Vec<u8> {
    let bomb = first_record_bytes(&zstd_compression_bomb_fixture(false), op::CHUNK);
    let mut bytes = fixture(
        WriteOptions::new()
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    );
    bytes.splice(mcap::MAGIC.len()..mcap::MAGIC.len(), bomb);
    bytes
}

fn unsigned_time_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .chunk_size(Some(1024))
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/future", "binary", &BTreeMap::new())
            .unwrap();
        for (sequence, log_time) in [i64::MAX as u64, i64::MAX as u64 + 1]
            .into_iter()
            .enumerate()
        {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence: sequence as u32,
                        log_time,
                        publish_time: log_time,
                    },
                    &[sequence as u8],
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn unrepresentable_time_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .chunk_size(Some(1024))
            .emit_message_indexes(false)
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/future", "binary", &BTreeMap::new())
            .unwrap();
        for (sequence, log_time) in [i64::MAX as u64 + 1, i64::MAX as u64 + 2]
            .into_iter()
            .enumerate()
        {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence: sequence as u32,
                        log_time,
                        publish_time: log_time,
                    },
                    &[sequence as u8],
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn protobuf_field(name: &str, number: i32, field_type: Type) -> FieldDescriptorProto {
    FieldDescriptorProto {
        name: Some(name.to_string()),
        number: Some(number),
        label: Some(Label::Optional as i32),
        r#type: Some(field_type as i32),
        ..Default::default()
    }
}

fn compressed_video_descriptor_set() -> Vec<u8> {
    FileDescriptorSet {
        file: vec![FileDescriptorProto {
            name: Some("foxglove/compressed_video.proto".to_string()),
            package: Some("foxglove".to_string()),
            syntax: Some("proto3".to_string()),
            message_type: vec![DescriptorProto {
                name: Some("CompressedVideo".to_string()),
                field: vec![
                    protobuf_field("frame_id", 1, Type::String),
                    protobuf_field("data", 2, Type::Bytes),
                    protobuf_field("format", 3, Type::String),
                    protobuf_field("sample_count", 4, Type::Uint64),
                    protobuf_field("temperature", 5, Type::Float),
                ],
                ..Default::default()
            }],
            ..Default::default()
        }],
    }
    .encode_to_vec()
}

#[derive(Clone, PartialEq, prost::Message)]
struct CompressedVideoFixture {
    #[prost(string, tag = "1")]
    frame_id: String,
    #[prost(bytes = "vec", tag = "2")]
    data: Vec<u8>,
    #[prost(string, tag = "3")]
    format: String,
    #[prost(uint64, tag = "4")]
    sample_count: u64,
    #[prost(float, tag = "5")]
    temperature: f32,
}

fn protobuf_fixture() -> (Vec<u8>, Vec<u8>) {
    let video_bytes = vec![0, 0, 0, 1, 0x65, 0x88, 0x84];
    let message = CompressedVideoFixture {
        frame_id: "left_wrist_camera".to_string(),
        data: video_bytes.clone(),
        format: "h264".to_string(),
        sample_count: 150,
        temperature: 0.1,
    }
    .encode_to_vec();
    let empty_message = CompressedVideoFixture {
        frame_id: "empty_frame".to_string(),
        data: Vec::new(),
        format: "h264".to_string(),
        sample_count: 151,
        temperature: 0.0,
    }
    .encode_to_vec();

    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .profile("foxglove")
            .library("chowder-protobuf-test")
            .create(cursor)
            .unwrap();
        let schema = writer
            .add_schema(
                "foxglove.CompressedVideo",
                "protobuf",
                &compressed_video_descriptor_set(),
            )
            .unwrap();
        let channel = writer
            .add_channel(
                schema,
                "/left-wrist-camera/image-raw",
                "protobuf",
                &BTreeMap::new(),
            )
            .unwrap();
        writer
            .write_to_known_channel(
                &MessageHeader {
                    channel_id: channel,
                    sequence: 7,
                    log_time: 123,
                    publish_time: 124,
                },
                &message,
            )
            .unwrap();
        writer
            .write_to_known_channel(
                &MessageHeader {
                    channel_id: channel,
                    sequence: 8,
                    log_time: 125,
                    publish_time: 126,
                },
                &empty_message,
            )
            .unwrap();
        writer.finish().unwrap();
    }
    (bytes, video_bytes)
}

fn ros_fixture() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let ros1_payload = vec![0xff; 16];
    let mut ros1_message = Vec::new();
    ros1_message.extend_from_slice(&7_u32.to_le_bytes());
    ros1_message.extend_from_slice(&4_u32.to_le_bytes());
    ros1_message.extend_from_slice(b"jpeg");
    ros1_message.extend_from_slice(&(ros1_payload.len() as u32).to_le_bytes());
    ros1_message.extend_from_slice(&ros1_payload);

    let ros2_payload = (0_u8..32).collect::<Vec<_>>();
    let mut ros2_message = vec![0, 1, 0, 0];
    ros2_message.extend_from_slice(&8_u32.to_le_bytes());
    ros2_message.extend_from_slice(&5_u32.to_le_bytes());
    ros2_message.extend_from_slice(b"h264\0");
    while (ros2_message.len() - 4) % 4 != 0 {
        ros2_message.push(0);
    }
    ros2_message.extend_from_slice(&(ros2_payload.len() as u32).to_le_bytes());
    ros2_message.extend_from_slice(&ros2_payload);

    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .profile("mixed-ros-test")
            .library("chowder-ros-test")
            .create(cursor)
            .unwrap();
        let ros1_schema = writer
            .add_schema(
                "example_msgs/Frame",
                "ros1msg",
                b"uint32 id\nstring format\nuint8[] data\n",
            )
            .unwrap();
        let ros2_schema = writer
            .add_schema(
                "example_msgs/msg/Frame",
                "ros2msg",
                b"uint32 id\nstring format\nuint8[] data\n",
            )
            .unwrap();
        let ros1_channel = writer
            .add_channel(ros1_schema, "/ros1/frame", "ros1", &BTreeMap::new())
            .unwrap();
        let ros2_channel = writer
            .add_channel(ros2_schema, "/ros2/frame", "cdr", &BTreeMap::new())
            .unwrap();
        for (channel_id, sequence, message) in [
            (ros1_channel, 1, ros1_message.as_slice()),
            (ros2_channel, 2, ros2_message.as_slice()),
            (ros2_channel, 3, &[0, 3, 0, 0][..]),
        ] {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id,
                        sequence,
                        log_time: u64::from(sequence),
                        publish_time: u64::from(sequence),
                    },
                    message,
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    (bytes, ros1_payload, ros2_payload)
}

fn ros1_compressed_image_fixture() -> (Vec<u8>, Vec<u8>) {
    // Header-valid 1x1 RGBA PNG. The media path probes dimensions without pixel decoding and
    // retains this exact encoded payload as the inference-ready `image` value.
    let image = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    let mut message = Vec::new();
    message.extend_from_slice(&3_u32.to_le_bytes());
    message.extend_from_slice(b"png");
    message.extend_from_slice(&(image.len() as u32).to_le_bytes());
    message.extend_from_slice(&image);

    let mut bytes = Vec::new();
    {
        let mut writer = WriteOptions::new()
            .chunk_size(Some(1024))
            .create(Cursor::new(&mut bytes))
            .unwrap();
        let schema = writer
            .add_schema(
                "sensor_msgs/CompressedImage",
                "ros1msg",
                b"string format\nuint8[] data\n",
            )
            .unwrap();
        let channel = writer
            .add_channel(schema, "/camera/compressed", "ros1", &BTreeMap::new())
            .unwrap();
        writer
            .write_to_known_channel(
                &MessageHeader {
                    channel_id: channel,
                    sequence: 1,
                    log_time: 10,
                    publish_time: 10,
                },
                &message,
            )
            .unwrap();
        writer.finish().unwrap();
    }
    (bytes, image)
}

fn large_indexed_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(64 * 1024))
            .profile("ros2")
            .library("chowder-range-test")
            .create(cursor)
            .unwrap();
        let camera = writer
            .add_channel(0, "/camera", "binary", &BTreeMap::new())
            .unwrap();
        let imu = writer
            .add_channel(0, "/imu", "binary", &BTreeMap::new())
            .unwrap();
        let payload = vec![7; 256 * 1024];
        for sequence in 0..8 {
            let channel_id = if sequence % 2 == 0 { camera } else { imu };
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id,
                        sequence,
                        log_time: u64::from(sequence),
                        publish_time: u64::from(sequence),
                    },
                    &payload,
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn sparse_fixture(compression: Option<Compression>, calculate_chunk_crcs: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(compression)
            .chunk_size(None)
            .calculate_chunk_crcs(calculate_chunk_crcs)
            .create(cursor)
            .unwrap();
        let bulk = writer
            .add_channel(0, "/bulk", "binary", &BTreeMap::new())
            .unwrap();
        let target = writer
            .add_channel(0, "/target", "binary", &BTreeMap::new())
            .unwrap();
        let payload = vec![7; 64 * 1024];
        for sequence in 0..100 {
            let channel_id = if matches!(sequence, 50 | 51) {
                target
            } else {
                bulk
            };
            // Deliberately reverse the target channel's timestamp order. Chowder sorts cached
            // Message Index timestamps for binary search, then must restore physical order
            // before row emission.
            let log_time = match sequence {
                50 => 900,
                51 => 100,
                _ => u64::from(sequence),
            };
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id,
                        sequence,
                        log_time,
                        publish_time: log_time,
                    },
                    &payload,
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn sparse_limit_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(None)
            .calculate_chunk_crcs(false)
            .create(cursor)
            .unwrap();
        let target = writer
            .add_channel(0, "/target", "binary", &BTreeMap::new())
            .unwrap();
        let bulk = writer
            .add_channel(0, "/bulk", "binary", &BTreeMap::new())
            .unwrap();
        let bulk_payload = vec![7; 128 * 1024];
        for pair in 0..64_u32 {
            let target_sequence = pair * 2;
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: target,
                        sequence: target_sequence,
                        log_time: u64::from(target_sequence),
                        publish_time: u64::from(target_sequence),
                    },
                    &[pair as u8],
                )
                .unwrap();
            let bulk_sequence = target_sequence + 1;
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: bulk,
                        sequence: bulk_sequence,
                        log_time: u64::from(bulk_sequence),
                        publish_time: u64::from(bulk_sequence),
                    },
                    &bulk_payload,
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn many_indexed_chunks_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(32 * 1024))
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/events", "binary", &BTreeMap::new())
            .unwrap();
        let payload = vec![1; 64 * 1024];
        for sequence in 0..40 {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence,
                        log_time: u64::from(sequence),
                        publish_time: u64::from(sequence),
                    },
                    &payload,
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn unsorted_message_index_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(1024))
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/events", "binary", &BTreeMap::new())
            .unwrap();
        for (sequence, log_time) in [30_u64, 10, 20].into_iter().enumerate() {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence: sequence as u32,
                        log_time,
                        publish_time: log_time,
                    },
                    &[sequence as u8],
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn calendar_message_index_fixture(emit_message_indexes: bool) -> Vec<u8> {
    const HOUR_NS: u64 = 60 * 60 * 1_000_000_000;
    const DAY_NS: u64 = 24 * HOUR_NS;

    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(1024))
            .emit_message_indexes(emit_message_indexes)
            .create(cursor)
            .unwrap();
        let camera = writer
            .add_channel(0, "/camera", "binary", &BTreeMap::new())
            .unwrap();
        let imu = writer
            .add_channel(0, "/imu", "binary", &BTreeMap::new())
            .unwrap();
        for (sequence, channel_id, log_time) in [
            (0, camera, HOUR_NS),
            (1, imu, 2 * HOUR_NS),
            (2, camera, DAY_NS + HOUR_NS),
            (3, imu, DAY_NS + HOUR_NS),
        ] {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id,
                        sequence,
                        log_time,
                        publish_time: log_time,
                    },
                    &[sequence as u8],
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn large_linear_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false)
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/events", "binary", &BTreeMap::new())
            .unwrap();
        let payload = vec![1; 64 * 1024];
        for sequence in 0..100 {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence,
                        log_time: u64::from(sequence),
                        publish_time: u64::from(sequence),
                    },
                    &payload,
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

fn large_summary_fixture() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(1))
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/events", "binary", &BTreeMap::new())
            .unwrap();
        for sequence in 0..2_000 {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence,
                        log_time: u64::from(sequence),
                        publish_time: u64::from(sequence),
                    },
                    &[sequence as u8],
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }
    bytes
}

async fn scan(
    bytes: Vec<u8>,
    schema: SchemaRef,
    filter: McapFilter,
    limit: Option<usize>,
    batch_size: usize,
) -> DFResult<Vec<RecordBatch>> {
    let object = object(bytes).await;
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let produce = async move { scan_object(object, schema, filter, limit, batch_size, &tx).await };
    let consume = async move {
        let mut batches = Vec::new();
        while let Some(batch) = rx.recv().await {
            batches.push(batch?);
        }
        Ok::<_, DataFusionError>(batches)
    };
    let (_, batches) = tokio::try_join!(produce, consume)?;
    Ok(batches)
}

#[tokio::test]
async fn scan_helper_drains_more_batches_than_channel_capacity() {
    let batches = tokio::time::timeout(
        Duration::from_secs(2),
        scan(
            large_linear_fixture(),
            projected(&["topic"]),
            McapFilter::default(),
            None,
            1,
        ),
    )
    .await
    .expect("producer must not wait for a consumer that has not started")
    .unwrap();
    assert_eq!(batches.len(), 100);
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        100
    );
}

async fn object(bytes: Vec<u8>) -> McapObject {
    let store = Arc::new(InMemory::new());
    let location = ObjectPath::from("fixture.mcap");
    store.put(&location, bytes.into()).await.unwrap();
    let object_meta = store.head(&location).await.unwrap();
    McapObject {
        source: "memory://fixture.mcap".to_string(),
        store,
        object_meta,
    }
}

async fn counted_object(bytes: Vec<u8>) -> (McapObject, Arc<CountingStore>) {
    let inner = Arc::new(InMemory::new());
    let location = ObjectPath::from("fixture.mcap");
    let size = bytes.len() as u64;
    inner.put(&location, bytes.into()).await.unwrap();
    let object_meta = inner.head(&location).await.unwrap();
    let store = Arc::new(CountingStore {
        inner,
        object_size: size,
        bytes_read: AtomicU64::new(0),
        range_requests: AtomicUsize::new(0),
        full_read: AtomicBool::new(false),
        range_delay: Duration::ZERO,
        body_failures_remaining: AtomicUsize::new(0),
        response_fault: Mutex::new(None),
        ranges_in_flight: AtomicUsize::new(0),
        max_ranges_in_flight: AtomicUsize::new(0),
        ranges: Mutex::new(Vec::new()),
        range_gate: Mutex::new(None),
        range_started: tokio::sync::Notify::new(),
    });
    let object = McapObject {
        source: "memory://fixture.mcap".to_string(),
        store: store.clone(),
        object_meta,
    };
    (object, store)
}

#[tokio::test]
async fn ordered_preparation_propagates_failure_without_waiting_for_stalled_peer() {
    preparation_failure_without_stalled_peer(true).await;
}

#[tokio::test]
async fn scan_preparation_propagates_failure_without_waiting_for_stalled_peer() {
    preparation_failure_without_stalled_peer(false).await;
}

async fn preparation_failure_without_stalled_peer(ordered: bool) {
    let (blocked, blocked_store) = counted_object(fixture(WriteOptions::new())).await;
    let (failed, failed_store) = counted_object(fixture(WriteOptions::new())).await;
    let blocked_gate = Arc::new(tokio::sync::Semaphore::new(0));
    let failed_gate = Arc::new(tokio::sync::Semaphore::new(0));
    *blocked_store.range_gate.lock().unwrap() = Some(blocked_gate);
    *failed_store.range_gate.lock().unwrap() = Some(failed_gate.clone());
    *failed_store.response_fault.lock().unwrap() = Some(RangeResponseFault::ChangedIdentity);

    let metrics = McapScanMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let preparation = async {
        let objects = vec![blocked, failed];
        let schema = projected(&["topic"]);
        let filter = McapFilter::default();
        if ordered {
            plan::prepare_time_ordered_work(
                objects
                    .into_iter()
                    .map(|object| McapWork::Deferred { object })
                    .collect(),
                schema,
                filter,
                plan::McapTimeOrder::Ascending,
                2,
                &metrics,
            )
            .await
        } else {
            plan_work(objects, &schema, &filter, None, 2).await
        }
    };
    let release_failure = async {
        blocked_store.wait_for_read().await;
        failed_store.wait_for_read().await;
        failed_gate.add_permits(1);
    };
    let (result, ()) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(2), preparation),
        release_failure,
    );
    assert!(result
        .expect("failed preparation waited for stalled peer")
        .is_err());
    assert_eq!(blocked_store.ranges_in_flight.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn summary_cache_weight_accounts_for_attachment_indexes_and_statistics() {
    let key = object(fixture(WriteOptions::new()))
        .await
        .summary_cache_key()
        .unwrap();
    let weight = |summary| {
        McapSummaryWeigher.weight(
            &key,
            &Arc::new(CachedMcapMetadata {
                summary: Some(Arc::new(summary)),
            }),
        )
    };
    let baseline = weight(Summary::default());
    let mut summary = Summary::default();
    summary
        .attachment_indexes
        .push(mcap::records::AttachmentIndex {
            offset: 0,
            length: 0,
            log_time: 0,
            create_time: 0,
            data_size: 0,
            name: "n".repeat(4096),
            media_type: "m".repeat(1024),
        });
    let with_attachment = weight(summary.clone());
    assert!(
        with_attachment
            >= baseline + 5120 + std::mem::size_of::<mcap::records::AttachmentIndex>() as u64
    );
    summary.stats = Some(mcap::records::Statistics {
        channel_message_counts: (0..100).map(|channel| (channel, 1)).collect(),
        ..Default::default()
    });
    assert!(weight(summary) >= with_attachment + 100 * std::mem::size_of::<(u16, u64)>() as u64);
}

async fn delayed_counted_object(
    bytes: Vec<u8>,
    range_delay: Duration,
) -> (McapObject, Arc<CountingStore>) {
    let (mut object, store) = counted_object(bytes).await;
    let inner = Arc::clone(&store.inner);
    let delayed = Arc::new(CountingStore {
        inner,
        object_size: store.object_size,
        bytes_read: AtomicU64::new(0),
        range_requests: AtomicUsize::new(0),
        full_read: AtomicBool::new(false),
        range_delay,
        body_failures_remaining: AtomicUsize::new(0),
        response_fault: Mutex::new(None),
        ranges_in_flight: AtomicUsize::new(0),
        max_ranges_in_flight: AtomicUsize::new(0),
        ranges: Mutex::new(Vec::new()),
        range_gate: Mutex::new(None),
        range_started: tokio::sync::Notify::new(),
    });
    object.store = delayed.clone();
    (object, delayed)
}

fn projected(names: &[&str]) -> SchemaRef {
    let indices = names
        .iter()
        .map(|name| MCAP_SCHEMA.index_of(name).unwrap())
        .collect::<Vec<_>>();
    Arc::new(MCAP_SCHEMA.project(&indices).unwrap())
}

fn topic_count_spec() -> SummaryAggregateSpec {
    SummaryAggregateSpec {
        groups: vec![SummaryGroupExpr::Column(SummaryGroupColumn::Topic)],
        aggregates: vec![SummaryAggregate::Count],
    }
}

type CountExpr = Arc<datafusion::physical_expr::aggregate::AggregateFunctionExpr>;
type GroupBy = datafusion::physical_plan::aggregates::PhysicalGroupBy;

fn topic_groups(schema: &SchemaRef) -> Vec<(Arc<dyn PhysicalExpr>, String)> {
    vec![(col("topic", schema).unwrap(), "topic".to_string())]
}

/// The `count(*)` Partial half every aggregate-rewrite test shares. Each test then supplies the
/// distribution and final mode whose plan shape it is actually exercising.
fn partial_count_plan(
    scan: Arc<McapExec>,
    schema: &SchemaRef,
    groups: Vec<(Arc<dyn PhysicalExpr>, String)>,
) -> (GroupBy, CountExpr, Arc<dyn ExecutionPlan>) {
    let group_by = GroupBy::new_single(groups);
    let count = count_star_expr(schema);
    let partial = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            vec![Arc::clone(&count)],
            vec![None],
            scan,
            schema.clone(),
        )
        .unwrap(),
    );
    (group_by, count, partial)
}

fn count_star_expr(schema: &SchemaRef) -> CountExpr {
    Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![lit(1_i64)])
            .schema(schema.clone())
            .alias("COUNT(1)")
            .build()
            .unwrap(),
    )
}

fn final_count_plan(
    mode: AggregateMode,
    group_by: GroupBy,
    count: CountExpr,
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
) -> Arc<dyn ExecutionPlan> {
    let group_by = match mode {
        AggregateMode::Final | AggregateMode::FinalPartitioned => group_by.as_final(),
        _ => group_by,
    };
    Arc::new(
        AggregateExec::try_new(mode, group_by, vec![count], vec![None], input, schema).unwrap(),
    )
}

fn hash_repartition(input: Arc<dyn ExecutionPlan>, partitions: usize) -> Arc<dyn ExecutionPlan> {
    let schema = input.schema();
    Arc::new(
        RepartitionExec::try_new(
            input,
            Partitioning::Hash(vec![col("topic", &schema).unwrap()], partitions),
        )
        .unwrap(),
    )
}

fn topic_count_plan(scan: Arc<McapExec>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
    let (group_by, count, partial) = partial_count_plan(scan, &schema, topic_groups(&schema));
    let coalesce = Arc::new(CoalescePartitionsExec::new(partial));
    final_count_plan(AggregateMode::Final, group_by, count, coalesce, schema)
}

#[test]
fn summary_aggregate_rejects_non_builtin_same_named_udaf() {
    let schema = projected(&["log_time"]);
    let scan = McapExec::new(
        Arc::clone(&schema),
        Vec::new(),
        McapFilter::default(),
        None,
        1,
        0,
    );
    let accumulator: AccumulatorFactoryFunction = Arc::new(|_| {
        Err(DataFusionError::NotImplemented(
            "same-named test aggregate is never executed".to_string(),
        ))
    });
    let function = Arc::new(AggregateUDF::from(SimpleAggregateUDF::new(
        "count",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Immutable,
        accumulator,
        vec![Arc::new(Field::new("count_state", DataType::Int64, false))],
    )));
    let aggregate = Arc::new(
        AggregateExprBuilder::new(function, vec![lit(1_i64)])
            .schema(schema)
            .alias("COUNT(1)")
            .build()
            .unwrap(),
    );

    assert!(SummaryAggregate::from_expr(&aggregate, &scan).is_none());
}

fn grouped_count_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
    groups: Vec<(Arc<dyn PhysicalExpr>, String)>,
) -> Arc<dyn ExecutionPlan> {
    let (group_by, count, partial) = partial_count_plan(scan, &schema, groups);
    let coalesce = Arc::new(CoalescePartitionsExec::new(partial));
    final_count_plan(
        AggregateMode::FinalPartitioned,
        group_by,
        count,
        coalesce,
        schema,
    )
}

fn final_partitioned_topic_count_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
    partitions: usize,
) -> Arc<dyn ExecutionPlan> {
    let (group_by, count, partial) = partial_count_plan(scan, &schema, topic_groups(&schema));
    let repartition = hash_repartition(partial, partitions);
    final_count_plan(
        AggregateMode::FinalPartitioned,
        group_by,
        count,
        repartition,
        schema,
    )
}

fn single_partitioned_topic_count_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
    partitions: usize,
) -> Arc<dyn ExecutionPlan> {
    let group_by = GroupBy::new_single(topic_groups(&schema));
    let count = count_star_expr(&schema);
    let repartition = hash_repartition(scan, partitions);
    final_count_plan(
        AggregateMode::SinglePartitioned,
        group_by,
        count,
        repartition,
        schema,
    )
}

async fn malformed_index_scan(schema: SchemaRef, filter: McapFilter) -> Arc<McapExec> {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let object = object(bytes).await;
    let mut work = prepare_object(object, &schema, &filter).await.unwrap();
    let McapWork::Indexed {
        summary, chunks, ..
    } = &mut work[0]
    else {
        panic!("fixture should have indexed work")
    };
    let first_chunk = chunks[0];
    let summary = Arc::make_mut(summary);
    let first_offset = summary.chunk_indexes[first_chunk]
        .message_index_offsets
        .values_mut()
        .next()
        .unwrap();
    *first_offset += 1;
    Arc::new(McapExec::new(schema, work, filter, None, 1, 1))
}

fn count_distinct_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
    column_name: &str,
) -> Arc<dyn ExecutionPlan> {
    count_distinct_expr_plan(
        scan,
        schema.clone(),
        col(column_name, &schema).unwrap(),
        column_name,
    )
}

fn count_distinct_expr_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
    expression: Arc<dyn PhysicalExpr>,
    alias: &str,
) -> Arc<dyn ExecutionPlan> {
    // This is DataFusion's native physical lowering of COUNT(DISTINCT column): a group-only
    // aggregate that produces distinct values, followed by an ordinary nullable count.
    let distinct_group =
        datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(vec![(
            expression,
            alias.to_string(),
        )]);
    let distinct_partial = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            distinct_group.clone(),
            vec![],
            vec![],
            scan,
            schema.clone(),
        )
        .unwrap(),
    );
    let distinct: Arc<dyn ExecutionPlan> = Arc::new(
        AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            distinct_group.as_final(),
            vec![],
            vec![],
            Arc::new(CoalescePartitionsExec::new(distinct_partial)),
            schema,
        )
        .unwrap(),
    );
    let distinct_schema = distinct.schema();
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![col(alias, &distinct_schema).unwrap()])
            .schema(distinct_schema.clone())
            .alias(format!("COUNT({alias})"))
            .build()
            .unwrap(),
    );
    let scalar = datafusion::physical_plan::aggregates::PhysicalGroupBy::default();
    let partial = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            scalar.clone(),
            vec![count.clone()],
            vec![None],
            distinct,
            distinct_schema.clone(),
        )
        .unwrap(),
    );
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            scalar.as_final(),
            vec![count],
            vec![None],
            Arc::new(CoalescePartitionsExec::new(partial)),
            distinct_schema,
        )
        .unwrap(),
    )
}

fn plan_contains<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<T>().is_some()
        || plan
            .children()
            .into_iter()
            .any(|child| plan_contains::<T>(&Arc::clone(child)))
}

fn log_time_date_expr(schema: &SchemaRef) -> Arc<dyn PhysicalExpr> {
    Arc::new(CastExpr::new(
        col("log_time", schema).unwrap(),
        DataType::Date32,
        None,
    ))
}

fn log_time_trunc_expr(schema: &SchemaRef, granularity: &str) -> Arc<dyn PhysicalExpr> {
    Arc::new(
        ScalarFunctionExpr::try_new(
            datafusion::functions::datetime::date_trunc(),
            vec![lit(granularity), col("log_time", schema).unwrap()],
            schema,
            Arc::new(ConfigOptions::new()),
        )
        .unwrap(),
    )
}

fn distinct_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
    columns: &[&str],
) -> Arc<dyn ExecutionPlan> {
    let group_by = datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(
        columns
            .iter()
            .map(|name| (col(name, &schema).unwrap(), (*name).to_string()))
            .collect(),
    );
    let partial = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            vec![],
            vec![],
            scan,
            schema.clone(),
        )
        .unwrap(),
    );
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            vec![],
            vec![],
            Arc::new(CoalescePartitionsExec::new(partial)),
            schema,
        )
        .unwrap(),
    )
}

fn topic_distinct_plan(scan: Arc<McapExec>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
    distinct_plan(scan, schema, &["topic"])
}

fn topic_time_stats_plan(scan: Arc<McapExec>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
    let group_by = datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(vec![(
        col("topic", &schema).unwrap(),
        "topic".to_string(),
    )]);
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![lit(1_i64)])
            .schema(schema.clone())
            .alias("COUNT(1)")
            .build()
            .unwrap(),
    );
    let min = Arc::new(
        AggregateExprBuilder::new(min_udaf(), vec![col("log_time_ns", &schema).unwrap()])
            .schema(schema.clone())
            .alias("MIN(log_time_ns)")
            .build()
            .unwrap(),
    );
    let max = Arc::new(
        AggregateExprBuilder::new(max_udaf(), vec![col("log_time_ns", &schema).unwrap()])
            .schema(schema.clone())
            .alias("MAX(log_time_ns)")
            .build()
            .unwrap(),
    );
    let aggregates = vec![count, min, max];
    let partial = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            aggregates.clone(),
            vec![None; aggregates.len()],
            scan,
            schema.clone(),
        )
        .unwrap(),
    );
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            aggregates.clone(),
            vec![None; aggregates.len()],
            Arc::new(CoalescePartitionsExec::new(partial)),
            schema,
        )
        .unwrap(),
    )
}

fn scalar_count_plan(scan: Arc<McapExec>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
    let (group_by, count, partial) = partial_count_plan(scan, &schema, Vec::new());
    let coalesce = Arc::new(CoalescePartitionsExec::new(partial));
    final_count_plan(AggregateMode::Final, group_by, count, coalesce, schema)
}

fn scalar_count_single_partitioned_plan(
    scan: Arc<McapExec>,
    schema: SchemaRef,
) -> Arc<dyn ExecutionPlan> {
    let count = count_star_expr(&schema);
    final_count_plan(
        AggregateMode::SinglePartitioned,
        GroupBy::default(),
        count,
        scan,
        schema,
    )
}

fn scalar_time_bounds_plan(scan: Arc<McapExec>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
    let group_by = datafusion::physical_plan::aggregates::PhysicalGroupBy::default();
    let min = Arc::new(
        AggregateExprBuilder::new(min_udaf(), vec![col("log_time_ns", &schema).unwrap()])
            .schema(schema.clone())
            .alias("MIN(log_time_ns)")
            .build()
            .unwrap(),
    );
    let max = Arc::new(
        AggregateExprBuilder::new(max_udaf(), vec![col("log_time_ns", &schema).unwrap()])
            .schema(schema.clone())
            .alias("MAX(log_time_ns)")
            .build()
            .unwrap(),
    );
    let partial = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            vec![min.clone(), max.clone()],
            vec![None, None],
            scan,
            schema.clone(),
        )
        .unwrap(),
    );
    let coalesce = Arc::new(CoalescePartitionsExec::new(partial));
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            vec![min, max],
            vec![None, None],
            coalesce,
            schema,
        )
        .unwrap(),
    )
}

#[test]
fn timestamp_schema_marks_the_producer_defined_epoch_and_raw_columns() {
    for (timestamp, raw) in [
        ("log_time", "log_time_ns"),
        ("publish_time", "publish_time_ns"),
    ] {
        let metadata = MCAP_SCHEMA.field_with_name(timestamp).unwrap().metadata();
        assert_eq!(
            metadata.get("mcap.time_origin").map(String::as_str),
            Some("producer-defined")
        );
        assert_eq!(
            metadata.get("mcap.raw_column").map(String::as_str),
            Some(raw)
        );
    }
}

fn test_file_metadata() -> Vec<Metadata> {
    vec![
        Metadata {
            name: "session-metadata".to_string(),
            metadata: BTreeMap::from([
                ("start-time-unix".to_string(), "1712345678.125".to_string()),
                ("task-id".to_string(), "fold_tshirt".to_string()),
            ]),
        },
        Metadata {
            name: "session-metadata".to_string(),
            metadata: BTreeMap::from([("end-time-unix".to_string(), "1712345857.438".to_string())]),
        },
    ]
}

fn expected_file_metadata_json() -> &'static str {
    r#"[{"name":"session-metadata","metadata":{"start-time-unix":"1712345678.125","task-id":"fold_tshirt"}},{"name":"session-metadata","metadata":{"end-time-unix":"1712345857.438"}}]"#
}

#[tokio::test]
async fn indexed_file_metadata_is_projection_gated_cached_and_shared() {
    let bytes = fixture_with_metadata(
        WriteOptions::new().chunk_size(Some(48)),
        &test_file_metadata(),
    );
    let (object, store) = counted_object(bytes).await;
    let filter = McapFilter::default();

    // Warm the validated Summary, then prove an unrelated projection performs no additional
    // metadata-record reads.
    prepare_object(object.clone(), &projected(&["topic"]), &filter)
        .await
        .unwrap();
    store.range_requests.store(0, Ordering::Relaxed);
    prepare_object(object.clone(), &projected(&["topic"]), &filter)
        .await
        .unwrap();
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);

    let count_work = prepare_object(object.clone(), &projected(&[]), &filter)
        .await
        .unwrap();
    assert!(matches!(count_work.as_slice(), [McapWork::Metadata { .. }]));
    assert_eq!(
        store.range_requests.load(Ordering::Relaxed),
        0,
        "count(*) must not fetch file Metadata records"
    );

    let schema = projected(&[FILE_METADATA_COLUMN]);
    let work = prepare_object(object.clone(), &schema, &filter)
        .await
        .unwrap();
    assert_eq!(
        store.range_requests.load(Ordering::Relaxed),
        2,
        "complete MetadataIndexes should fetch exactly the two Metadata records"
    );
    assert!(matches!(
        work.as_slice(),
        [McapWork::Indexed {
            file_metadata: Some(value),
            ..
        }] if value.as_ref() == expected_file_metadata_json()
    ));

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    scan_prepared_work(
        work.into_iter().next().unwrap(),
        schema,
        filter.clone(),
        None,
        None,
        1024,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();
    let values = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(values.len(), 4);
    assert!(values
        .iter()
        .all(|value| value == Some(expected_file_metadata_json())));
    assert_eq!(
        values.data_buffers().iter().map(Buffer::len).sum::<usize>(),
        expected_file_metadata_json().len(),
        "Utf8View should store the file-level JSON once per batch"
    );

    store.range_requests.store(0, Ordering::Relaxed);
    prepare_object(object, &projected(&[FILE_METADATA_COLUMN]), &filter)
        .await
        .unwrap();
    assert_eq!(
        store.range_requests.load(Ordering::Relaxed),
        0,
        "a repeated plan should reuse version-keyed file metadata"
    );
}

#[tokio::test]
async fn distinct_source_file_metadata_uses_one_file_grain_summary_row() {
    let bytes = fixture_with_metadata(
        WriteOptions::new().chunk_size(Some(48)),
        &test_file_metadata(),
    );
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["source", FILE_METADATA_COLUMN]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 4, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            distinct_plan(scan, schema, &["source", FILE_METADATA_COLUMN]),
            &ConfigOptions::new(),
        )
        .unwrap();

    assert!(optimized
        .downcast_ref::<McapSummaryAggregateExec>()
        .is_some());
    assert!(!plan_contains::<McapExec>(&optimized));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 1);
    let sources = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let metadata = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(sources.value(0), "memory://fixture.mcap");
    assert_eq!(metadata.value(0), expected_file_metadata_json());
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn file_metadata_falls_back_without_summary_indexes() {
    for options in [
        WriteOptions::new()
            .chunk_size(Some(48))
            .emit_metadata_indexes(false),
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    ] {
        let batches = scan(
            fixture_with_metadata(options, &test_file_metadata()),
            projected(&[FILE_METADATA_COLUMN]),
            McapFilter::default(),
            None,
            1024,
        )
        .await
        .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
        for batch in batches {
            let values = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            assert!(values
                .iter()
                .all(|value| value == Some(expected_file_metadata_json())));
        }
    }
}

#[tokio::test]
async fn malformed_metadata_index_falls_back_to_framing_scan() {
    let bytes = fixture_with_metadata(
        WriteOptions::new().chunk_size(Some(48)),
        &test_file_metadata(),
    );
    let mut summary = Summary::read(&bytes).unwrap().unwrap();
    summary.metadata_indexes[0].name = "wrong-name".to_string();
    let object = object(bytes).await;

    let metadata = read_file_metadata_with_metrics(&object, Some(&summary), None)
        .await
        .unwrap();

    assert_eq!(metadata.as_ref(), expected_file_metadata_json());
}

#[tokio::test]
async fn linear_file_metadata_uses_read_ahead_for_unchunked_records() {
    let bytes = fixture_with_metadata(
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
        &test_file_metadata(),
    );
    let (object, store) = counted_object(bytes).await;

    let records = read_linear_file_metadata(&object, None, None)
        .await
        .unwrap();

    assert_eq!(records, test_file_metadata());
    assert_eq!(
        store.range_requests.load(Ordering::Relaxed),
        1,
        "small top-level records should share one adaptive read-ahead range"
    );
}

#[tokio::test]
async fn linear_file_metadata_validates_summary_chunks_concurrently() {
    let bytes = fixture_with_metadata(
        WriteOptions::new().chunk_size(Some(48)),
        &test_file_metadata(),
    );
    let summary = Summary::read(&bytes).unwrap().unwrap();
    assert!(summary.chunk_indexes.len() > 1);
    let (mut object, store) = delayed_counted_object(bytes, Duration::from_millis(5)).await;
    object.source = "https://example.test/metadata-fallback.mcap".to_owned();
    store.reset_concurrency();

    let records = read_linear_file_metadata(&object, Some(&summary), None)
        .await
        .unwrap();

    assert_eq!(records, test_file_metadata());
    assert!(store.max_ranges_in_flight.load(Ordering::Relaxed) > 1);
    assert!(store.max_ranges_in_flight.load(Ordering::Relaxed) <= 16);
}

#[tokio::test]
async fn linear_file_metadata_read_ahead_skips_indexed_large_record_bodies() {
    let mut bytes = Vec::new();
    {
        let cursor = Cursor::new(&mut bytes);
        let mut writer = WriteOptions::new()
            .compression(None)
            .chunk_size(Some(256 * 1024))
            .emit_metadata_indexes(false)
            .create(cursor)
            .unwrap();
        let channel = writer
            .add_channel(0, "/events", "binary", &BTreeMap::new())
            .unwrap();
        let payload = vec![1_u8; 256 * 1024];
        for sequence in 0..32 {
            writer
                .write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence,
                        log_time: u64::from(sequence),
                        publish_time: u64::from(sequence),
                    },
                    &payload,
                )
                .unwrap();
        }
        let attachment_data = vec![2_u8; 4 * 1024 * 1024];
        writer
            .attach(&Attachment {
                log_time: 32,
                create_time: 32,
                name: "large.bin".to_owned(),
                media_type: "application/octet-stream".to_owned(),
                data: Cow::Borrowed(&attachment_data),
            })
            .unwrap();
        for metadata in test_file_metadata() {
            writer.write_metadata(&metadata).unwrap();
        }
        writer.finish().unwrap();
    }
    let summary = Summary::read(&bytes).unwrap().unwrap();
    assert!(summary.chunk_indexes.len() > 1);
    assert_eq!(summary.attachment_indexes.len(), 1);
    let attachment = &summary.attachment_indexes[0];
    let attachment_body =
        attachment.offset + MCAP_RECORD_HEADER_LEN as u64..attachment.offset + attachment.length;
    let file_size = bytes.len() as u64;
    let (mut object, store) = counted_object(bytes).await;
    object.source = "https://example.test/large-records.mcap".to_owned();

    let records = read_linear_file_metadata(&object, Some(&summary), None)
        .await
        .unwrap();

    assert_eq!(records, test_file_metadata());
    let bytes_read = store.bytes_read.load(Ordering::Relaxed);
    assert!(
        bytes_read < file_size / 10,
        "metadata prepass read {bytes_read} of {file_size} bytes"
    );
    let ranges = store
        .ranges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(ranges
        .iter()
        .all(|range| { range.end <= attachment_body.start || range.start >= attachment_body.end }));
}

#[tokio::test]
async fn remote_metadata_index_reads_are_globally_bounded() {
    let metadata = (0..32)
        .map(|index| Metadata {
            name: format!("record-{index:02}"),
            metadata: BTreeMap::from([("value".to_string(), index.to_string())]),
        })
        .collect::<Vec<_>>();
    let bytes = fixture_with_metadata(WriteOptions::new(), &metadata);
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let (mut object, store) = delayed_counted_object(bytes, Duration::from_millis(5)).await;
    object.source = "https://example.test/metadata.mcap".to_string();
    store.reset_concurrency();

    let records = read_indexed_file_metadata(&object, &summary.metadata_indexes, None)
        .await
        .unwrap()
        .unwrap();

    assert_eq!(records.len(), 32);
    assert_eq!(records[0].name, "record-00");
    assert_eq!(records[31].name, "record-31");
    assert!(store.max_ranges_in_flight.load(Ordering::Relaxed) > 1);
    assert!(store.max_ranges_in_flight.load(Ordering::Relaxed) <= 16);
}

#[tokio::test]
async fn indexed_zstd_scan_preserves_message_and_schema_metadata() {
    let bytes = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Zstd))
            .compression_threads(0)
            .chunk_size(Some(48)),
    );
    let schema = projected(&[
        "profile",
        "library",
        "topic",
        "log_time_ns",
        "schema_name",
        "schema_data",
        "data",
    ]);
    let batches = scan(bytes, schema, McapFilter::default(), None, 2)
        .await
        .unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
    let topics = batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(topics.value(0), "/camera/front/compressed");
    let schema_name = batches[0]
        .column(4)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(schema_name.value(0), "sensor_msgs/msg/CompressedImage");
    let schema_data = batches[0]
        .column(5)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    assert_eq!(schema_data.value(0), b"uint8[] data");
}

#[test]
fn indexed_chunk_rejects_an_oversized_declaration_before_allocation() {
    let mut bytes = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Zstd))
            .compression_threads(0),
    );
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let mut chunk = summary.chunk_indexes[0].clone();
    let chunk_start = usize::try_from(chunk.chunk_start_offset).unwrap();
    let declared = MCAP_MAX_UNCOMPRESSED_CHUNK_BYTES as u64 + 1;
    patch_chunk_uncompressed_size(&mut bytes, chunk_start, declared);
    chunk.uncompressed_size = declared;
    let chunk_end = chunk_start + usize::try_from(chunk.chunk_length).unwrap();

    let error = indexed_chunk_records(
        Bytes::copy_from_slice(&bytes[chunk_start..chunk_end]),
        &chunk,
        "memory://oversized.mcap",
    )
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("oversized.mcap"), "{message}");
    assert!(
        message.contains("exceeding the 268435456-byte safety limit"),
        "{message}"
    );
}

#[test]
fn indexed_chunk_rejects_an_oversized_raw_compression_name_before_parsing() {
    let mut bytes = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Zstd))
            .compression_threads(0),
    );
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let chunk = &summary.chunk_indexes[0];
    let chunk_start = usize::try_from(chunk.chunk_start_offset).unwrap();
    patch_chunk_compression_name_size(&mut bytes, chunk_start, u32::MAX);
    let chunk_end = chunk_start + usize::try_from(chunk.chunk_length).unwrap();

    let error = indexed_chunk_records(
        Bytes::copy_from_slice(&bytes[chunk_start..chunk_end]),
        chunk,
        "memory://raw-name.mcap",
    )
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("raw-name.mcap"), "{message}");
    assert!(
        message.contains("compression name") && message.contains("64-byte safety limit"),
        "{message}"
    );
}

#[test]
fn summary_chunk_index_validation_is_independent_of_input_fragmentation() {
    let bytes = fixture(WriteOptions::new().compression(Some(Compression::Lz4)));
    let summary_start = first_record_offset(&bytes, op::CHUNK_INDEX);
    let mut validator = McapRecordLimitValidator::from_summary_start();

    for byte in bytes[summary_start..].chunks(1) {
        validator.observe(byte, "memory://fragmented.mcap").unwrap();
    }
    assert!(validator.is_finished());
}

#[tokio::test]
async fn summary_reader_rejects_a_partial_chunk_index_map_entry() {
    let mut bytes = fixture(WriteOptions::new());
    let chunk_index = first_record_offset(&bytes, op::CHUNK_INDEX);
    patch_chunk_index_map_size(&mut bytes, chunk_index, 5);
    let object = object(bytes).await;
    let error = read_summary(&object).await.unwrap_err();
    let message = error.to_string();
    assert!(message.contains("not a multiple"), "{message}");
}

#[test]
fn compression_ratio_allowance_admits_large_constant_sensor_frames() {
    let frame_size = 32 * 1024 * 1024;
    assert!(validate_chunk_decompression_limits(
        frame_size,
        1024,
        true,
        "memory://blank-frame.mcap"
    )
    .is_ok());
}

async fn assert_indexed_chunk_index_rejected_before_range<F>(mutate: F, expected: &str)
where
    F: FnOnce(&mut ChunkIndex),
{
    let bytes = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Zstd))
            .compression_threads(0),
    );
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["sequence"]);
    let filter = McapFilter::default();
    let mut work = prepare_object(object, &schema, &filter).await.unwrap();
    let [McapWork::Indexed {
        summary, chunks, ..
    }] = work.as_mut_slice()
    else {
        panic!("the fixture should prepare one indexed work item");
    };
    mutate(&mut Arc::make_mut(summary).chunk_indexes[chunks[0]]);
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let (tx, _rx) = tokio::sync::mpsc::channel(1);

    let error = scan_prepared_work(work.pop().unwrap(), schema, filter, None, None, 1024, &tx)
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains(expected), "{message}");
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn indexed_scan_rejects_oversized_stored_data_before_range_read() {
    assert_indexed_chunk_index_rejected_before_range(
        |chunk| chunk.compressed_size = MCAP_MAX_STORED_CHUNK_BYTES + 1,
        "stored bytes",
    )
    .await;
}

#[tokio::test]
async fn indexed_scan_rejects_oversized_chunk_record_before_range_read() {
    assert_indexed_chunk_index_rejected_before_range(
        |chunk| chunk.chunk_length = MCAP_MAX_CHUNK_RECORD_BYTES + 1,
        "stored record",
    )
    .await;
}

#[tokio::test]
async fn message_index_rejects_an_oversized_range_before_reading_it() {
    let bytes = fixture(WriteOptions::new());
    let mut summary = Summary::read(&bytes).unwrap().unwrap();
    let (object, store) = counted_object(bytes).await;
    let chunk = &mut summary.chunk_indexes[0];
    assert!(!chunk.message_index_offsets.is_empty());
    chunk.message_index_length = MCAP_MAX_MESSAGE_INDEX_BYTES + 1;
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let error = read_chunk_message_index(&object, chunk, None)
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("message-index bytes"), "{message}");
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn out_of_object_message_index_falls_back_without_a_read() {
    let bytes = fixture(WriteOptions::new());
    let mut summary = Summary::read(&bytes).unwrap().unwrap();
    let (object, store) = counted_object(bytes).await;
    let chunk = &mut summary.chunk_indexes[0];
    chunk.message_index_length = object.object_meta.size;
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    assert!(read_chunk_message_index(&object, chunk, None)
        .await
        .unwrap()
        .is_none());
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
}

#[test]
fn message_index_extent_validation_does_not_apply_decompression_policy() {
    let bytes = fixture(WriteOptions::new());
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let mut chunk = summary.chunk_indexes[0].clone();
    chunk.uncompressed_size = MCAP_MAX_UNCOMPRESSED_CHUNK_BYTES as u64 + 1;

    assert!(
        validate_message_index_for_fetch(&chunk, bytes.len() as u64, "memory://index.mcap")
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn indexed_scan_rejects_a_tiny_compressed_bomb_before_reading_the_chunk() {
    let (object, store) = counted_object(zstd_compression_bomb_fixture(true)).await;
    let schema = projected(&["sequence"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    assert!(matches!(work.as_slice(), [McapWork::Indexed { .. }]));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let (tx, _rx) = tokio::sync::mpsc::channel(1);

    let error = scan_prepared_work(
        work.into_iter().next().unwrap(),
        schema,
        filter,
        None,
        None,
        1024,
        &tx,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("compression-ratio safety limit"),
        "{message}"
    );
    assert_eq!(
        store.bytes_read.load(Ordering::Relaxed),
        0,
        "hostile ChunkIndex metadata must be rejected before its range is fetched"
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn linear_scan_rejects_an_oversized_chunk_declaration() {
    let mut bytes = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Zstd))
            .compression_threads(0)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    );
    let chunk_start = first_chunk_offset(&bytes);
    patch_chunk_uncompressed_size(
        &mut bytes,
        chunk_start,
        MCAP_MAX_UNCOMPRESSED_CHUNK_BYTES as u64 + 1,
    );

    let error = scan(
        bytes,
        projected(&["sequence"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("exceeding the 268435456-byte safety limit"),
        "{message}"
    );
}

#[tokio::test]
async fn linear_scan_rejects_an_oversized_compression_name_before_header_read() {
    let mut bytes = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Zstd))
            .compression_threads(0)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    );
    let chunk_start = first_chunk_offset(&bytes);
    patch_chunk_compression_name_size(&mut bytes, chunk_start, u32::MAX);

    let error = scan(
        bytes,
        projected(&["sequence"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("compression name") && message.contains("64-byte safety limit"),
        "{message}"
    );
}

#[tokio::test]
async fn linear_scan_rejects_a_tiny_compressed_bomb() {
    let error = scan(
        zstd_compression_bomb_fixture(false),
        projected(&["sequence"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("compression-ratio safety limit"),
        "{message}"
    );
}

#[tokio::test]
async fn linear_scan_rejects_compressed_output_larger_than_its_declaration() {
    let mut bytes = zstd_compression_bomb_fixture(false);
    let chunk_start = first_chunk_offset(&bytes);
    patch_chunk_uncompressed_size(&mut bytes, chunk_start, 100);

    let error = scan(
        bytes,
        projected(&["sequence"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("exceeds its declared uncompressed size"),
        "{message}"
    );
}

#[tokio::test]
async fn linear_scan_rejects_a_post_data_end_compressed_bomb() {
    let error = scan(
        post_data_end_bomb_fixture(false),
        projected(&["sequence"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("compression-ratio safety limit"),
        "{message}"
    );
}

#[tokio::test]
async fn summary_reader_rejects_a_post_data_end_compressed_bomb() {
    let object = object(post_data_end_bomb_fixture(true)).await;
    let error = read_summary(&object).await.unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("not valid in the summary section"),
        "{message}"
    );
}

#[tokio::test]
async fn header_reader_rejects_a_pre_header_chunk_without_decompression() {
    let object = object(pre_header_bomb_fixture()).await;
    let error = read_header_with_metrics(&object, None).await.unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("does not begin with a Header record"),
        "{message}"
    );
}

#[tokio::test]
async fn header_reader_rejects_a_string_length_larger_than_its_record() {
    let mut bytes = fixture(
        WriteOptions::new()
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    );
    let header = first_record_offset(&bytes, op::HEADER);
    let profile_length = header + MCAP_RECORD_HEADER_LEN;
    bytes[profile_length..profile_length + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let object = object(bytes).await;

    let error = read_header_with_metrics(&object, None).await.unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("Header profile length exceeds its record"),
        "{message}"
    );
}

#[tokio::test]
async fn summary_reader_rejects_an_oversized_chunk_index_compression_name() {
    let mut bytes = fixture(WriteOptions::new());
    let chunk_index = first_record_offset(&bytes, op::CHUNK_INDEX);
    patch_chunk_index_compression_name_size(&mut bytes, chunk_index, u32::MAX);
    let object = object(bytes).await;

    let error = read_summary(&object).await.unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(
        message.contains("ChunkIndex compression name") && message.contains("64-byte safety limit"),
        "{message}"
    );
}

#[tokio::test]
async fn json_and_unsupported_rows_are_isolated_in_decoded_columns() {
    let schema = projected(&["topic", "data", "decoded", "payload", "decode_error"]);
    let batches = scan(
        fixture(WriteOptions::new()),
        schema,
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    let batch = &batches[0];
    let decoded = batch
        .column(2)
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .unwrap();
    let payload = batch
        .column(3)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    let errors = batch
        .column(4)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();

    assert!(decoded.is_null(0));
    assert_eq!(decoded.value(1), r#"{"x":1}"#);
    assert!(decoded.is_null(2));
    assert_eq!(decoded.value(3), r#"{"x":2}"#);
    assert!(payload.iter().all(|value| value.is_none()));
    assert!(errors.value(0).contains("invalid cdr message"));
    assert!(errors.is_null(1));
    assert!(errors.value(2).contains("invalid cdr message"));
    assert!(errors.is_null(3));
}

#[tokio::test]
async fn ros1_and_ros2_decoding_are_projection_gated_and_row_local() {
    let (bytes, ros1_payload, ros2_payload) = ros_fixture();
    let batches = scan(
        bytes,
        projected(&[
            "topic",
            "decoded",
            "payload",
            "payload_type",
            "decode_error",
        ]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    let batch = &batches[0];
    let topics = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let decoded = batch
        .column(1)
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .unwrap();
    let payloads = batch
        .column(2)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    let payload_types = batch
        .column(3)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let errors = batch
        .column(4)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();

    assert_eq!(topics.value(0), "/ros1/frame");
    assert_eq!(topics.value(1), "/ros2/frame");
    assert_eq!(topics.value(2), "/ros2/frame");
    assert_eq!(
        decoded.value(0),
        r#"{"id":7,"format":"jpeg","data":{"$payload":true,"byteLength":16}}"#
    );
    assert_eq!(
        decoded.value(1),
        r#"{"id":8,"format":"h264","data":{"$payload":true,"byteLength":32}}"#
    );
    assert!(decoded.is_null(2));
    assert_eq!(payloads.value(0), ros1_payload);
    assert_eq!(payloads.value(1), ros2_payload);
    assert!(payloads.is_null(2));
    assert_eq!(payloads.data_buffers().len(), 1);
    assert!(payloads.data_buffers()[0].len() > ros1_payload.len() + ros2_payload.len());
    assert_eq!(payload_types.value(0), "jpeg");
    assert_eq!(payload_types.value(1), "h264");
    assert!(payload_types.is_null(2));
    assert!(errors.is_null(0));
    assert!(errors.is_null(1));
    assert!(errors.value(2).contains("parameter-list XCDR1"));
}

#[tokio::test]
async fn compressed_image_projection_retains_inference_ready_bytes_and_metadata() {
    let (bytes, expected) = ros1_compressed_image_fixture();
    let batches = scan(
        bytes,
        projected(&[
            IMAGE_COLUMN,
            FORMAT_COLUMN,
            WIDTH_COLUMN,
            HEIGHT_COLUMN,
            SIZE_BYTES_COLUMN,
            IMAGE_ERROR_COLUMN,
        ]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    let batch = &batches[0];
    let images = batch
        .column(0)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    let formats = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let widths = batch
        .column(2)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let heights = batch
        .column(3)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let sizes = batch
        .column(4)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let errors = batch
        .column(5)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();

    assert_eq!(images.value(0), expected);
    assert_eq!(formats.value(0), "png");
    assert_eq!(widths.value(0), 1);
    assert_eq!(heights.value(0), 1);
    assert_eq!(sizes.value(0), expected.len() as i64);
    assert!(errors.is_null(0));
    assert_eq!(images.data_buffers().len(), 1);
}

#[tokio::test]
async fn indexed_still_images_keep_time_planning_while_unproven_media_stays_ordered() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["log_time_ns", IMAGE_COLUMN]);
    let filter = McapFilter::default();
    let work = prepare_object(object.clone(), &schema, &filter)
        .await
        .unwrap();
    let still = McapExec::new(schema.clone(), work, filter.clone(), None, 4, 1);
    assert!(!still.requires_ordered_media);

    let unproven = McapExec::new(
        schema,
        vec![McapWork::Deferred { object }],
        filter,
        Some(1),
        4,
        1,
    );
    assert!(unproven.requires_ordered_media);
    let sort = PhysicalSortExpr {
        expr: Arc::new(PhysicalColumn::new("log_time_ns", 0)),
        options: SortOptions::default(),
    };
    assert!(!matches!(
        still
            .try_pushdown_sort(std::slice::from_ref(&sort))
            .unwrap(),
        SortOrderPushdownResult::Unsupported
    ));
    assert!(matches!(
        unproven.try_pushdown_sort(&[sort]).unwrap(),
        SortOrderPushdownResult::Unsupported
    ));
}

#[test]
fn media_prerequisites_broaden_only_message_ranges() {
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/camera".to_owned()])),
        sequences: Some(BTreeSet::from([7])),
        sequence_start: 7,
        sequence_end: 8,
        start: 100,
        end: 101,
        publish_start: 200,
        publish_end: 201,
        ..Default::default()
    };
    let prerequisite = filter.media_prerequisites();
    assert_eq!(prerequisite.topics, filter.topics);
    assert!(prerequisite.sequences.is_none());
    assert_eq!(prerequisite.sequence_start, 0);
    assert_eq!(prerequisite.sequence_end, u32::MAX as u128 + 1);
    assert_eq!(prerequisite.start, 0);
    assert_eq!(prerequisite.end, u64::MAX as u128 + 1);
    assert_eq!(prerequisite.publish_start, 0);
    assert_eq!(prerequisite.publish_end, u64::MAX as u128 + 1);
}

#[tokio::test]
async fn protobuf_decoding_hoists_primary_binary_payload() {
    let (bytes, expected_payload) = protobuf_fixture();
    let schema = projected(&["decoded", "payload", "payload_type", "decode_error"]);
    let batches = scan(bytes, schema, McapFilter::default(), None, 1024)
        .await
        .unwrap();
    let batch = &batches[0];
    let decoded = batch
        .column(0)
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .unwrap();
    let payload = batch
        .column(1)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    let payload_type = batch
        .column(2)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let errors = batch
        .column(3)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();

    let json: JsonValue = serde_json::from_str(decoded.value(0)).unwrap();
    assert_eq!(json["frameId"], "left_wrist_camera");
    assert_eq!(json["format"], "h264");
    assert_eq!(json["sampleCount"], "150");
    assert_eq!(json["temperature"], JsonValue::from(0.1));
    assert_eq!(json["data"]["$payload"], true);
    assert_eq!(
        json["data"]["byteLength"],
        JsonValue::from(expected_payload.len() as u64)
    );
    assert_eq!(payload.value(0), expected_payload);
    assert_eq!(payload_type.value(0), "h264");
    assert!(errors.is_null(0));
    let empty_json: JsonValue = serde_json::from_str(decoded.value(1)).unwrap();
    assert_eq!(empty_json["data"]["$payload"], true);
    assert_eq!(empty_json["data"]["byteLength"], 0);
    assert!(!payload.is_null(1));
    assert!(payload.value(1).is_empty());
    assert_eq!(payload_type.value(1), "h264");
    assert!(errors.is_null(1));
}

#[tokio::test]
async fn schema_data_reuses_one_binary_view_buffer_per_schema() {
    let (bytes, _) = protobuf_fixture();
    let descriptor = compressed_video_descriptor_set();
    let batches = scan(
        bytes,
        projected(&["schema_data"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    let schemas = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();

    assert_eq!(schemas.len(), 2);
    assert_eq!(schemas.value(0), descriptor);
    assert_eq!(schemas.value(1), descriptor);
    assert_eq!(schemas.data_buffers().len(), 1);
    assert_eq!(schemas.data_buffers()[0].len(), descriptor.len());
}

#[tokio::test]
async fn repeated_mcap_strings_are_interned_once_per_batch() {
    let batches = scan(
        fixture(WriteOptions::new()),
        projected(&["source", "topic"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    let sources = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let topics = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();

    assert_eq!(sources.len(), 4);
    assert_eq!(sources.data_buffers().len(), 1);
    assert_eq!(sources.data_buffers()[0].len(), sources.value(0).len());
    assert_eq!(topics.data_buffers().len(), 1);
    assert_eq!(topics.value(0), topics.value(2));
    assert_eq!(topics.value(1), topics.value(3));
}

#[test]
fn file_metadata_builder_reuses_one_view_and_checks_the_file_invariant() {
    let first = "a metadata document large enough for an Arrow backing buffer".to_owned();
    let equivalent = first.clone();
    let mut builder = FileMetadataBuilder::new();

    assert_eq!(builder.additional_buffer_size(Some(&first)), first.len());
    builder.append(Some(&first)).unwrap();
    assert_eq!(builder.additional_buffer_size(Some(&first)), 0);
    builder.append(Some(&first)).unwrap();
    // Equivalent content from another allocation is legal and becomes the new O(1) identity.
    builder.append(Some(&equivalent)).unwrap();
    builder.append(Some(&equivalent)).unwrap();
    let error = builder
        .append(Some("different metadata in the same scan batch"))
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("file metadata changed within one scan batch"));

    let array = builder.finish();
    let array = array.as_any().downcast_ref::<StringViewArray>().unwrap();
    assert_eq!(array.len(), 4);
    assert!(array.iter().all(|value| value == Some(first.as_str())));
    assert_eq!(array.data_buffers().len(), 1);
    assert_eq!(array.data_buffers()[0].len(), first.len());
}

#[test]
fn decoded_payload_binary_view_retains_the_bytes_allocation() {
    let payload = Bytes::from(vec![9_u8; 4096]);
    let allocation = payload.as_ptr();
    let mut builder = SharedBinaryViewBuilder::new();
    builder.append_option_bytes(Some(&payload)).unwrap();
    builder.append_option_bytes(Some(&payload)).unwrap();
    let array = builder.finish();
    let array = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();

    assert_eq!(array.data_buffers().len(), 1);
    assert_eq!(array.data_buffers()[0].as_ptr(), allocation);
    assert_eq!(array.value(0), payload);
    assert_eq!(array.value(1), payload);
}

#[test]
fn arrow_view_length_rejects_the_builder_block_boundary() {
    assert_eq!(arrow_view_len(u32::MAX as usize - 1), Some(u32::MAX - 1));
    assert_eq!(arrow_view_len(u32::MAX as usize), None);
    assert_eq!(arrow_view_len(u32::MAX as usize + 1), None);
}

#[test]
fn view_builders_reregister_backing_buffers_after_batch_flush() {
    let bytes = Bytes::from(vec![3_u8; 128]);
    let buffer = Buffer::from(bytes.clone());
    let view = BinaryBufferView {
        buffer: buffer.clone(),
        offset: 16,
        len: 32,
    };
    let mut binary = SharedBinaryViewBuilder::new();
    let mut strings = SharedStringViewBuilder::new();

    binary.append(&bytes[16..48], Some(&view)).unwrap();
    strings.append("a repeated string value").unwrap();
    let first_binary = binary.finish();
    let first_strings = strings.finish();
    binary.append(&bytes[16..48], Some(&view)).unwrap();
    strings.append("a repeated string value").unwrap();
    let second_binary = binary.finish();
    let second_strings = strings.finish();

    for array in [first_binary, second_binary] {
        let array = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
        assert_eq!(array.value(0), &bytes[16..48]);
        assert_eq!(array.data_buffers().len(), 1);
    }
    for array in [first_strings, second_strings] {
        let array = array.as_any().downcast_ref::<StringViewArray>().unwrap();
        assert_eq!(array.value(0), "a repeated string value");
        assert_eq!(array.data_buffers().len(), 1);
    }
}

#[test]
fn json_decoding_preserves_arbitrary_precision_numbers() {
    let channel = Channel {
        id: 1,
        topic: "/json".to_string(),
        schema: None,
        message_encoding: "json".to_string(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: channel.id,
        sequence: 0,
        log_time: 0,
        publish_time: 0,
    };
    let mut registry = DecoderRegistry::new(&projected(&["decoded", "decode_error"]));
    let decoded = registry.decode(&McapRow {
        source: "memory://numbers.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel: &channel,
        message: &message,
        data: br#"{ "integer": 123456789012345678901234567890, "exponent": 1e400 }"#,
        data_view: None,
    });

    assert_eq!(
        decoded.decoded.as_deref(),
        Some(r#"{"integer":123456789012345678901234567890,"exponent":1e400}"#)
    );
    assert!(decoded.decode_error.is_none());

    let compacted = registry.decode(&McapRow {
        source: "memory://strings.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel: &channel,
        message: &message,
        data: br#"{ "text": "a b", "quote": "a\" b", "array": [ 1, 2 ] }"#,
        data_view: None,
    });
    assert_eq!(
        compacted.decoded.as_deref(),
        Some(r#"{"text":"a b","quote":"a\" b","array":[1,2]}"#)
    );

    let mut validation_only = DecoderRegistry::new(&projected(&["decode_error"]));
    let invalid = validation_only.decode(&McapRow {
        source: "memory://invalid.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel: &channel,
        message: &message,
        data: b"{",
        data_view: None,
    });
    assert!(invalid.decoded.is_none());
    assert!(invalid
        .decode_error
        .as_deref()
        .is_some_and(|error| { error.contains("invalid JSON message") }));
}

#[tokio::test]
async fn decoder_registry_is_projection_gated() {
    let schema_data = McapSchema {
        id: 1,
        name: "broken.Message".to_string(),
        encoding: "protobuf".to_string(),
        data: std::borrow::Cow::Borrowed(b"not a descriptor set"),
    };
    let channel = Channel {
        id: 1,
        topic: "/broken".to_string(),
        schema: Some(Arc::new(schema_data)),
        message_encoding: "protobuf".to_string(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: 1,
        sequence: 0,
        log_time: 0,
        publish_time: 0,
    };
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    let mut sink = McapBatchSink::new(projected(&["topic", "data"]), 1024, None, &tx).unwrap();
    sink.append(McapRow {
        source: "memory://broken.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel: &channel,
        message: &message,
        data: b"broken",
        data_view: None,
    })
    .await
    .unwrap();
    assert_eq!(sink.builder.decoders.cached_channel_count(), 0);
    assert_eq!(sink.builder.decoders.cached_protobuf_schema_count(), 0);
}

#[tokio::test]
async fn batch_sink_flushes_accumulated_compute_metrics() {
    let channel = Channel {
        id: 1,
        topic: "/telemetry".to_string(),
        schema: None,
        message_encoding: "binary".to_string(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: channel.id,
        sequence: 7,
        log_time: 0,
        publish_time: 0,
    };
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metric_set, 0);
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut sink = McapBatchSink::new_with_metrics(
        projected(&["sequence", "decoded"]),
        1024,
        None,
        &tx,
        &metrics,
    )
    .unwrap();

    assert!(sink
        .append(McapRow {
            source: "memory://metrics.mcap",
            profile: "",
            library: "",
            file_metadata: None,
            channel: &channel,
            message: &message,
            data: b"payload",
            data_view: None,
        })
        .await
        .unwrap());
    assert_eq!(metrics.projected_decode_time.value(), 0);
    assert_eq!(metrics.arrow_build_time.value(), 0);

    sink.finish().await.unwrap();

    assert!(metrics.projected_decode_time.value() > 0);
    assert!(metrics.arrow_build_time.value() > 0);
    assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 1);
}

#[tokio::test]
async fn batch_sink_skips_per_row_timers_for_raw_projections() {
    let channel = Channel {
        id: 1,
        topic: "/telemetry".to_string(),
        schema: None,
        message_encoding: "binary".to_string(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: channel.id,
        sequence: 7,
        log_time: 0,
        publish_time: 0,
    };
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metric_set, 0);
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut sink =
        McapBatchSink::new_with_metrics(projected(&["sequence"]), 1024, None, &tx, &metrics)
            .unwrap();

    assert!(sink
        .append(McapRow {
            source: "memory://raw-metrics.mcap",
            profile: "",
            library: "",
            file_metadata: None,
            channel: &channel,
            message: &message,
            data: b"payload",
            data_view: None,
        })
        .await
        .unwrap());
    sink.finish().await.unwrap();

    assert_eq!(metrics.projected_decode_time.value(), 0);
    assert_eq!(metrics.arrow_build_time.value(), 0);
    assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 1);
}

#[test]
fn media_projection_does_not_decode_unrelated_message_channels() {
    let channel = Channel {
        id: 1,
        topic: "/telemetry".to_owned(),
        schema: None,
        message_encoding: "json".to_owned(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: channel.id,
        sequence: 0,
        log_time: 0,
        publish_time: 0,
    };
    let mut builder = McapBatchBuilder::new(
        projected(&[IMAGE_COLUMN, IMAGE_ERROR_COLUMN]),
        Arc::new(DecoderCache::default()),
    )
    .unwrap();
    let (decoded, media) = builder.decode(
        &McapRow {
            source: "memory://telemetry.mcap",
            profile: "",
            library: "",
            file_metadata: None,
            channel: &channel,
            message: &message,
            data: b"not-json",
            data_view: None,
        },
        true,
    );

    assert!(decoded.decode_error.is_none());
    assert!(matches!(media, MediaDecode::Ready(_)));
    assert_eq!(builder.decoders.cached_channel_count(), 0);
}

#[test]
fn pending_media_limits_are_independent_of_codec_channel_progress() {
    assert!(!pending_media_over_limit(
        MCAP_PENDING_MEDIA_ROW_LIMIT,
        MCAP_PENDING_MEDIA_BYTE_LIMIT
    ));
    assert!(pending_media_over_limit(
        MCAP_PENDING_MEDIA_ROW_LIMIT + 1,
        0
    ));
    assert!(pending_media_over_limit(
        1,
        MCAP_PENDING_MEDIA_BYTE_LIMIT + 1
    ));
}

#[test]
fn pending_media_charges_a_shared_chunk_buffer_once() {
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    let mut sink = McapBatchSink::new(projected(&[IMAGE_COLUMN]), 1024, None, &tx).unwrap();
    let shared = (123usize, 64 * 1024 * 1024);

    sink.retain_pending_bytes(7, Some(shared));
    sink.retain_pending_bytes(11, Some(shared));
    assert_eq!(sink.pending_bytes, shared.1 + 18);
    sink.release_pending_bytes(7, Some(shared));
    assert_eq!(sink.pending_bytes, shared.1 + 11);
    sink.release_pending_bytes(11, Some(shared));
    assert_eq!(sink.pending_bytes, 0);
    assert!(sink.pending_buffers.is_empty());
}

#[test]
fn pending_row_strings_are_interned_by_value() {
    let mut owner = PendingRowOwner::default();
    let first = owner.string("camera");
    let repeated = owner.string(&String::from("camera"));
    let other = owner.string("lidar!");

    assert!(Arc::ptr_eq(&first, &repeated));
    assert_eq!(&*other, "lidar!");
    assert!(!Arc::ptr_eq(&first, &other));
}

#[tokio::test]
async fn ordered_media_queuing_starts_at_the_first_deferred_picture() {
    let (tx, _rx) = tokio::sync::mpsc::channel(8);
    let mut sink =
        McapBatchSink::new(projected(&["sequence", IMAGE_COLUMN]), 1024, None, &tx).unwrap();
    // Planning cannot prove an indexless file has no video channel, so the sink is allowed to
    // order. Rows that resolve in place must still bypass the owned-row queue entirely.
    assert!(sink.requires_ordered_media());
    let telemetry = Channel {
        id: 1,
        topic: "/imu".to_owned(),
        schema: None,
        message_encoding: "json".to_owned(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: telemetry.id,
        sequence: 1,
        log_time: 1,
        publish_time: 1,
    };

    assert!(sink
        .append(McapRow {
            source: "memory://telemetry.mcap",
            profile: "",
            library: "",
            file_metadata: None,
            channel: &telemetry,
            message: &message,
            data: b"{}",
            data_view: None,
        })
        .await
        .unwrap());

    assert!(!sink.ordered_media_active);
    assert!(sink.pending.is_empty());
    assert_eq!(sink.pending_bytes, 0);
    assert_eq!(sink.emitted, 1);
}

#[tokio::test]
async fn pending_media_pressure_becomes_a_row_local_error() {
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    let mut sink = McapBatchSink::new(
        projected(&["sequence", IMAGE_ERROR_COLUMN]),
        1024,
        None,
        &tx,
    )
    .unwrap();
    let key = VideoKey {
        channel_id: 1,
        token: 0,
    };
    sink.pending.push_back(PendingMcapRow {
        row: OwnedMcapRow {
            source: "memory://bounded-video.mcap".into(),
            profile: "".into(),
            library: "".into(),
            file_metadata: None,
            channel: Arc::new(Channel {
                id: 1,
                topic: "/camera".to_owned(),
                schema: None,
                message_encoding: "protobuf".to_owned(),
                metadata: BTreeMap::new(),
            }),
            message: MessageHeader {
                channel_id: 1,
                sequence: 7,
                log_time: 0,
                publish_time: 0,
            },
            data: OwnedMessageData::Bytes(Bytes::new()),
        },
        decoded: DecodedRow::default(),
        media: PendingMedia::Video(key),
        retained_bytes: MCAP_PENDING_MEDIA_BYTE_LIMIT + 1,
        retained_buffer: None,
    });
    sink.pending_bytes = MCAP_PENDING_MEDIA_BYTE_LIMIT + 1;

    assert!(sink.enforce_pending_bounds().await.unwrap());
    assert!(sink.pending.is_empty());
    assert_eq!(sink.pending_bytes, 0);
    let batch = sink.builder.finish().unwrap();
    let errors = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(errors.value(0), MCAP_PENDING_MEDIA_LIMIT_ERROR);
}

#[test]
fn indexed_message_data_retention_is_projection_gated() {
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    for (columns, expected) in [
        (&["topic"][..], false),
        (&[DECODED_COLUMN][..], false),
        (&["data"][..], true),
        (&[PAYLOAD_COLUMN][..], true),
    ] {
        let sink = McapBatchSink::new(projected(columns), 1024, None, &tx).unwrap();
        assert_eq!(sink.retains_message_data(), expected, "{columns:?}");
    }
}

#[test]
fn unsupported_decoder_diagnostic_is_shared_across_rows() {
    let channel = Channel {
        id: 1,
        topic: "/cdr".to_string(),
        schema: None,
        message_encoding: "cdr".to_string(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: channel.id,
        sequence: 0,
        log_time: 0,
        publish_time: 0,
    };
    let row = McapRow {
        source: "memory://cdr.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel: &channel,
        message: &message,
        data: b"cdr",
        data_view: None,
    };
    let mut registry = DecoderRegistry::new(&projected(&["decode_error"]));
    let first = registry.decode(&row);
    let second = registry.decode(&row);

    assert!(Arc::ptr_eq(
        first.decode_error.as_ref().unwrap(),
        second.decode_error.as_ref().unwrap()
    ));
}

#[test]
fn protobuf_descriptor_is_compiled_once_per_schema() {
    let schema = Arc::new(McapSchema {
        id: 7,
        name: "foxglove.CompressedVideo".to_string(),
        encoding: "protobuf".to_string(),
        data: std::borrow::Cow::Owned(compressed_video_descriptor_set()),
    });
    let channel = |id| Channel {
        id,
        topic: format!("/camera/{id}"),
        schema: Some(schema.clone()),
        message_encoding: "protobuf".to_string(),
        metadata: BTreeMap::new(),
    };
    let first = channel(1);
    let second = channel(2);
    let message = |channel_id| MessageHeader {
        channel_id,
        sequence: 0,
        log_time: 0,
        publish_time: 0,
    };
    let first_header = message(first.id);
    let second_header = message(second.id);
    let encoded = CompressedVideoFixture {
        frame_id: String::new(),
        data: Vec::new(),
        format: "h264".to_string(),
        sample_count: 0,
        temperature: 0.0,
    }
    .encode_to_vec();
    let projection = projected(&["decoded"]);
    let shared = Arc::new(DecoderCache::default());
    let mut registry = DecoderRegistry::with_cache(&projection, Arc::clone(&shared));

    for (channel, header) in [(&first, &first_header), (&second, &second_header)] {
        let decoded = registry.decode(&McapRow {
            source: "memory://two-channels.mcap",
            profile: "",
            library: "",
            file_metadata: None,
            channel,
            message: header,
            data: &encoded,
            data_view: None,
        });
        assert!(decoded.decode_error.is_none());
        assert!(decoded.decoded.is_some());
    }
    assert_eq!(registry.cached_channel_count(), 2);
    assert_eq!(registry.cached_protobuf_schema_count(), 1);

    // A second registry models another DataFusion chunk partition for the same file. It gets
    // its own lock-free Channel cache but reuses the file-level compiled descriptor plan.
    let mut other_partition = DecoderRegistry::with_cache(&projection, shared);
    let decoded = other_partition.decode(&McapRow {
        source: "memory://two-channels.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel: &first,
        message: &first_header,
        data: &encoded,
        data_view: None,
    });
    assert!(decoded.decoded.is_some());
    assert_eq!(other_partition.cached_channel_count(), 1);
    assert_eq!(other_partition.cached_protobuf_schema_count(), 1);
}

#[test]
fn ros_schema_plan_is_compiled_once_and_shared_across_partitions() {
    let schema = Arc::new(McapSchema {
        id: 9,
        name: "example_msgs/Value".to_string(),
        encoding: "ros1msg".to_string(),
        data: std::borrow::Cow::Borrowed(b"uint32 value\n"),
    });
    let channel = |id| Channel {
        id,
        topic: format!("/value/{id}"),
        schema: Some(Arc::clone(&schema)),
        message_encoding: "ros1".to_string(),
        metadata: BTreeMap::new(),
    };
    let first = channel(1);
    let second = channel(2);
    let header = |channel_id| MessageHeader {
        channel_id,
        sequence: 0,
        log_time: 0,
        publish_time: 0,
    };
    let first_header = header(first.id);
    let second_header = header(second.id);
    let wire = 42_u32.to_le_bytes();
    let projection = projected(&["decoded"]);
    let shared = Arc::new(DecoderCache::default());
    let mut registry = DecoderRegistry::with_cache(&projection, Arc::clone(&shared));

    for (channel, message) in [(&first, &first_header), (&second, &second_header)] {
        let decoded = registry.decode(&McapRow {
            source: "memory://two-ros-channels.mcap",
            profile: "ros1",
            library: "test",
            file_metadata: None,
            channel,
            message,
            data: &wire,
            data_view: None,
        });
        assert_eq!(decoded.decoded.as_deref(), Some(r#"{"value":42}"#));
    }
    assert_eq!(registry.cached_channel_count(), 2);
    assert_eq!(registry.cached_ros_schema_counts(), (1, 0));

    let mut other_partition = DecoderRegistry::with_cache(&projection, shared);
    let decoded = other_partition.decode(&McapRow {
        source: "memory://two-ros-channels.mcap",
        profile: "ros1",
        library: "test",
        file_metadata: None,
        channel: &first,
        message: &first_header,
        data: &wire,
        data_view: None,
    });
    assert_eq!(decoded.decoded.as_deref(), Some(r#"{"value":42}"#));
    assert_eq!(other_partition.cached_ros_schema_counts(), (1, 0));
}

#[tokio::test]
async fn indexed_topic_time_and_limit_filter_messages() {
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/camera/front/compressed".to_string()])),
        start: 150,
        ..Default::default()
    };
    let schema = projected(&["topic", "log_time_ns", "data"]);
    let batches = scan(
        fixture(WriteOptions::new().chunk_size(Some(48))),
        schema,
        filter,
        Some(1),
        1024,
    )
    .await
    .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 1);
    let time = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(time.value(0), 200);
    let data = batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    assert_eq!(data.value(0), b"camera-b");
}

#[tokio::test]
async fn indexed_limit_uses_file_order_when_summary_chunk_indexes_are_reordered() {
    let bytes = large_indexed_fixture();
    let object = object(bytes.clone()).await;
    let mut summary = Summary::read(&bytes).unwrap().unwrap();
    assert!(summary.chunk_indexes.len() > 1);
    summary.chunk_indexes.reverse();

    let indexes = selected_chunk_indexes(&summary, &McapFilter::default());
    let selected = summary_for_chunks(&summary, &indexes);
    assert!(selected
        .chunk_indexes
        .windows(2)
        .all(|pair| pair[0].chunk_start_offset < pair[1].chunk_start_offset));

    let (tx, mut rx) = tokio::sync::mpsc::channel(2);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(1), &tx).unwrap();
    scan_indexed(
        McapIndexedFile {
            object: &object,
            header: None,
            file_metadata: None,
        },
        &McapFilter::default(),
        None,
        &selected,
        &mut sink,
        None,
    )
    .await
    .unwrap();
    sink.finish().await.unwrap();
    drop(sink);
    drop(tx);

    let batch = rx.recv().await.unwrap().unwrap();
    let sequences = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    assert_eq!(sequences.values(), &[0]);
}

#[tokio::test]
async fn time_sort_pushdown_orders_single_chunk_work_conservatively() {
    let indexed_object = object(large_indexed_fixture()).await;
    let schema = projected(&["log_time_ns"]);
    let filter = McapFilter::default();
    let work = prepare_object(indexed_object, &schema, &filter)
        .await
        .unwrap();
    let exec = McapExec::new(schema.clone(), work, filter, None, 4, 1);

    for (descending, expected_order) in [
        (false, McapTimeOrder::Ascending),
        (true, McapTimeOrder::Descending),
    ] {
        let sort = PhysicalSortExpr::new(
            col("log_time_ns", &schema).unwrap(),
            SortOptions {
                descending,
                nulls_first: false,
            },
        );
        let SortOrderPushdownResult::Inexact { inner } = exec.try_pushdown_sort(&[sort]).unwrap()
        else {
            panic!("log_time_ns ordering should be pushed as an inexact scan hint");
        };
        let ordered = inner.downcast_ref::<McapExec>().unwrap();
        assert_eq!(ordered.time_order, Some(expected_order));
        let mut chunk_count = 0;
        for partition in ordered.partitions.iter() {
            let times = partition
                .iter()
                .map(|work| {
                    let McapWork::Indexed {
                        summary, chunks, ..
                    } = work
                    else {
                        panic!("ordered work must stay indexed");
                    };
                    assert_eq!(chunks.len(), 1);
                    chunk_count += 1;
                    let chunk = &summary.chunk_indexes[chunks[0]];
                    if descending {
                        chunk.message_end_time
                    } else {
                        chunk.message_start_time
                    }
                })
                .collect::<Vec<_>>();
            assert!(times.windows(2).all(|pair| if descending {
                pair[0] >= pair[1]
            } else {
                pair[0] <= pair[1]
            }));
        }
        assert_eq!(chunk_count, 8);
    }

    let unsupported = PhysicalSortExpr::new_default(lit(1_i64));
    assert!(matches!(
        exec.try_pushdown_sort(&[unsupported]).unwrap(),
        SortOrderPushdownResult::Unsupported
    ));

    let deferred = McapExec::new(
        schema.clone(),
        vec![McapWork::Deferred {
            object: object(large_indexed_fixture()).await,
        }],
        McapFilter::default(),
        Some(1),
        4,
        1,
    );
    let pushed = deferred
        .try_pushdown_sort(&[PhysicalSortExpr::new_default(
            col("log_time_ns", &schema).unwrap(),
        )])
        .unwrap();
    let SortOrderPushdownResult::Inexact { inner } = pushed else {
        panic!("a deferred limited scan must retain the later time-order hint");
    };
    let ordered = inner.downcast_ref::<McapExec>().unwrap();
    assert_eq!(ordered.time_order, Some(McapTimeOrder::Ascending));
    assert_eq!(ordered.partitions.len(), 1);
    assert!(matches!(
        ordered.partitions[0].as_slice(),
        [McapWork::Deferred { .. }]
    ));

    let mut stateful = ordered.clone();
    stateful.dynamic_time_filter = Some(Arc::new(DynamicFilterPhysicalExpr::new(
        vec![col("log_time_ns", &schema).unwrap()],
        lit(true),
    )));
    let reset = Arc::new(stateful).reset_state().unwrap();
    let reset = reset.downcast_ref::<McapExec>().unwrap();
    assert_eq!(reset.time_order, Some(McapTimeOrder::Ascending));
    assert!(reset.dynamic_time_filter.is_none());
}

#[tokio::test]
async fn dynamic_time_filter_skips_disjoint_chunk_ranges() {
    let bytes = large_indexed_fixture();
    let object_size = bytes.len() as u64;
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let (mut object, store) =
        delayed_counted_object(bytes.clone(), Duration::from_millis(10)).await;
    object.source = "https://example.test/dynamic-filter.mcap".to_string();
    let schema = projected(&["log_time_ns"]);
    let column = col("log_time_ns", &schema).unwrap();
    let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&column)],
        Arc::new(PhysicalBinaryExpr::new(column, Operator::Lt, lit(2_u64))),
    )) as Arc<dyn PhysicalExpr>;
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let metric_set = ExecutionPlanMetricsSet::new();
    let scan_metrics = McapScanMetrics::new(&metric_set, 0);
    let mut sink = McapBatchSink::new_with_metrics(schema, 1024, None, &tx, &scan_metrics).unwrap();

    scan_indexed(
        McapIndexedFile {
            object: &object,
            header: None,
            file_metadata: None,
        },
        &McapFilter::default(),
        Some(&dynamic),
        &summary,
        &mut sink,
        Some(&scan_metrics),
    )
    .await
    .unwrap();
    sink.finish().await.unwrap();
    drop(sink);
    drop(tx);

    let mut values = Vec::new();
    while let Some(batch) = rx.recv().await {
        let batch = batch.unwrap();
        values.extend_from_slice(
            batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values(),
        );
    }
    assert_eq!(values, [0, 1]);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 2);
    assert!(store.bytes_read.load(Ordering::Relaxed) < object_size / 2);
    let metrics = metric_set.clone_inner();
    assert_eq!(metrics.output_rows(), Some(2));
    assert_eq!(
        metrics
            .sum_by_name("mcap_range_requests")
            .unwrap()
            .as_usize(),
        2
    );
    assert_eq!(
        metrics.sum_by_name("mcap_bytes_read").unwrap().as_usize(),
        store.bytes_read.load(Ordering::Relaxed) as usize
    );
    assert_eq!(
        metrics.sum_by_name("mcap_chunks_read").unwrap().as_usize(),
        2
    );
    assert_eq!(
        metrics
            .sum_by_name("mcap_chunks_pruned_dynamic")
            .unwrap()
            .as_usize(),
        6
    );

    // DESC defaults to NULLS FIRST, so DataFusion expresses its threshold as
    // `log_time_ns IS NULL OR log_time_ns > value`. The raw column is non-nullable; simplify
    // that boolean shape against chunk bounds instead of conservatively scanning everything.
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time_ns"]);
    let column = col("log_time_ns", &schema).unwrap();
    let predicate = Arc::new(PhysicalBinaryExpr::new(
        Arc::new(IsNullExpr::new(Arc::clone(&column))),
        Operator::Or,
        Arc::new(PhysicalBinaryExpr::new(
            column.clone(),
            Operator::Gt,
            lit(6_u64),
        )),
    ));
    let dynamic =
        Arc::new(DynamicFilterPhysicalExpr::new(vec![column], predicate)) as Arc<dyn PhysicalExpr>;
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(schema, 1024, None, &tx).unwrap();
    scan_indexed(
        McapIndexedFile {
            object: &object,
            header: None,
            file_metadata: None,
        },
        &McapFilter::default(),
        Some(&dynamic),
        &summary,
        &mut sink,
        None,
    )
    .await
    .unwrap();
    sink.finish().await.unwrap();
    drop(sink);
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();
    assert_eq!(
        batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values(),
        &[7]
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn indexed_topic_filter_reads_only_selected_object_ranges() {
    let bytes = large_indexed_fixture();
    let object_size = bytes.len() as u64;
    let (object, store) = counted_object(bytes).await;
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/camera".to_string()])),
        ..Default::default()
    };
    let schema = projected(&["topic", "sequence"]);
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);

    let emitted = scan_object(object, schema, filter, None, 1024, &tx)
        .await
        .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();

    assert_eq!(emitted.emitted, 4);
    assert_eq!(batch.num_rows(), 4);
    assert!(!store.full_read.load(Ordering::Relaxed));
    let bytes_read = store.bytes_read.load(Ordering::Relaxed);
    assert!(
        bytes_read < object_size * 3 / 4,
        "topic-pruned scan read {bytes_read} of {object_size} bytes"
    );
}

#[tokio::test]
async fn sparse_uncompressed_scan_reads_only_selected_message_ranges() {
    let bytes = sparse_fixture(None, false);
    let object_size = bytes.len() as u64;
    let (mut object, store) = counted_object(bytes).await;
    object.source = "https://example.invalid/sparse.mcap".to_string();
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/target".to_string()])),
        ..Default::default()
    };
    let schema = projected(&["topic", "sequence", "data"]);
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metric_set, 0);

    let emitted = scan_prepared_work_with_metrics(
        work.into_iter().next().unwrap(),
        schema,
        filter,
        None,
        None,
        1024,
        McapScanOutput {
            tx: &tx,
            metrics: &metrics,
            settlement: None,
        },
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();
    let data = batch
        .column(2)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    let sequence = batch
        .column(1)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();

    assert_eq!(emitted.emitted, 2);
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(sequence.values(), &[50, 51]);
    assert_eq!(data.value(0), vec![7; 64 * 1024]);
    assert_eq!(data.value(1), vec![7; 64 * 1024]);
    assert_eq!(data.data_buffers().len(), 1);
    let bytes_read = store.bytes_read.load(Ordering::Relaxed);
    assert!(
        bytes_read < object_size / 4,
        "sparse scan read {bytes_read} of {object_size} bytes"
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 3);
    let metrics = metric_set.clone_inner();
    assert_eq!(
        metrics
            .sum_by_name("mcap_sparse_index_chunks")
            .unwrap()
            .as_usize(),
        1
    );
    assert_eq!(
        metrics
            .sum_by_name("mcap_sparse_message_ranges")
            .unwrap()
            .as_usize(),
        1
    );
    assert_eq!(
        metrics.sum_by_name("mcap_chunks_read").unwrap().as_usize(),
        0
    );
}

#[tokio::test]
async fn sparse_scan_limit_stops_before_fetching_later_candidate_ranges() {
    let (mut object, store) = counted_object(sparse_limit_fixture()).await;
    object.source = "https://example.invalid/sparse-limit.mcap".to_string();
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/target".to_string()])),
        ..Default::default()
    };
    let schema = projected(&["sequence"]);
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    store.reset_concurrency();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metric_set, 0);

    let emitted = scan_prepared_work_with_metrics(
        work.into_iter().next().unwrap(),
        schema,
        filter,
        None,
        Some(1),
        1024,
        McapScanOutput {
            tx: &tx,
            metrics: &metrics,
            settlement: None,
        },
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();
    let sequence = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();

    assert_eq!(emitted.emitted, 1);
    assert_eq!(sequence.values(), &[0]);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 3);
    assert_eq!(store.max_ranges_in_flight.load(Ordering::Relaxed), 1);
    let metrics = metric_set.clone_inner();
    assert_eq!(
        metrics
            .sum_by_name("mcap_sparse_message_ranges")
            .unwrap()
            .as_usize(),
        1
    );
    assert_eq!(
        metrics
            .sum_by_name("mcap_sparse_index_messages")
            .unwrap()
            .as_usize(),
        1
    );
}

#[tokio::test]
async fn sparse_scan_preserves_chunk_crc_validation_by_reading_the_complete_chunk() {
    let bytes = sparse_fixture(None, true);
    let object_size = bytes.len() as u64;
    let (object, store) = counted_object(bytes).await;
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/target".to_string()])),
        ..Default::default()
    };
    let schema = projected(&["sequence", "data"]);
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metric_set, 0);
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);

    let emitted = scan_prepared_work_with_metrics(
        work.into_iter().next().unwrap(),
        schema,
        filter,
        None,
        None,
        1024,
        McapScanOutput {
            tx: &tx,
            metrics: &metrics,
            settlement: None,
        },
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();
    let data = batch
        .column(1)
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();

    assert_eq!(emitted.emitted, 2);
    assert_eq!(data.data_buffers().len(), 1);
    assert!(
        store.bytes_read.load(Ordering::Relaxed) > object_size * 3 / 4,
        "a nonzero Chunk CRC must retain complete-chunk validation"
    );
    assert_eq!(
        metric_set
            .clone_inner()
            .sum_by_name("mcap_chunks_read")
            .unwrap()
            .as_usize(),
        1
    );
}

#[tokio::test]
async fn sparse_index_candidates_still_apply_nonindexed_message_filters() {
    let mut filter = McapFilter {
        topics: Some(BTreeSet::from(["/target".to_string()])),
        ..Default::default()
    };
    filter.apply_comparison("sequence", Operator::Gt, &ScalarValue::UInt32(Some(50)));
    filter.apply_comparison(
        "publish_time_ns",
        Operator::Lt,
        &ScalarValue::UInt64(Some(500)),
    );

    let batches = scan(
        sparse_fixture(None, false),
        projected(&["sequence", "publish_time_ns"]),
        filter,
        None,
        1024,
    )
    .await
    .unwrap();
    let sequence = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    let publish_time = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();

    assert_eq!(sequence.values(), &[51]);
    assert_eq!(publish_time.values(), &[100]);
}

#[tokio::test]
async fn sparse_compressed_scans_select_messages_after_one_chunk_decompression() {
    for compression in [Compression::Zstd, Compression::Lz4] {
        let batches = scan(
            sparse_fixture(Some(compression), true),
            projected(&["sequence", "data"]),
            McapFilter {
                topics: Some(BTreeSet::from(["/target".to_string()])),
                ..Default::default()
            },
            None,
            1024,
        )
        .await
        .unwrap();
        let sequence = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let data = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        assert_eq!(sequence.values(), &[50, 51]);
        assert_eq!(data.data_buffers().len(), 1);
    }
}

#[tokio::test]
async fn invalid_sparse_message_index_falls_back_without_duplicate_rows() {
    let mut bytes = sparse_fixture(None, false);
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let chunk = &summary.chunk_indexes[0];
    let index_offset = usize::try_from(
        *chunk
            .message_index_offsets
            .get(&2)
            .expect("target channel Message Index"),
    )
    .unwrap();
    assert_eq!(bytes[index_offset], op::MESSAGE_INDEX);
    let first_entry_offset = index_offset + MCAP_RECORD_HEADER_LEN + 2 + 4 + 8;
    bytes[first_entry_offset..first_entry_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());

    let (object, _) = counted_object(bytes).await;
    let filter = McapFilter {
        topics: Some(BTreeSet::from(["/target".to_string()])),
        ..Default::default()
    };
    let schema = projected(&["sequence"]);
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metric_set, 0);

    let emitted = scan_prepared_work_with_metrics(
        work.into_iter().next().unwrap(),
        schema,
        filter,
        None,
        None,
        1024,
        McapScanOutput {
            tx: &tx,
            metrics: &metrics,
            settlement: None,
        },
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();
    let sequence = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();

    assert_eq!(emitted.emitted, 2);
    assert_eq!(sequence.values(), &[50, 51]);
    assert_eq!(
        metric_set
            .clone_inner()
            .sum_by_name("mcap_message_index_fallbacks")
            .unwrap()
            .as_usize(),
        1
    );
}

#[tokio::test]
async fn channel_dimension_filter_prunes_chunks_before_the_row_scan() {
    let bytes = large_indexed_fixture();
    let (object, store) = counted_object(bytes).await;
    let filter = McapFilter {
        channel_ids: Some(BTreeSet::from([1])),
        message_encodings: Some(BTreeSet::from(["binary".to_string()])),
        ..Default::default()
    };
    let schema = projected(&["channel_id", "sequence"]);
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let selected_chunks = work.iter().map(McapWork::chunk_count).sum::<usize>();
    assert_eq!(selected_chunks, 4);
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);

    let emitted = scan_prepared_work(
        work.into_iter().next().unwrap(),
        schema,
        filter,
        None,
        None,
        1024,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();

    assert_eq!(emitted.emitted, 4);
    assert_eq!(
        batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap()
            .values(),
        &[0, 2, 4, 6]
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 4);
}

#[tokio::test]
async fn source_filter_rejects_an_object_before_any_range_read() {
    let (object, store) = counted_object(fixture(WriteOptions::new())).await;
    let filter = McapFilter {
        sources: Some(BTreeSet::from(["memory://other.mcap".to_string()])),
        ..Default::default()
    };

    let work = prepare_object(object, &projected(&["topic"]), &filter)
        .await
        .unwrap();

    assert!(work.is_empty());
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn select_star_with_limit_never_reads_the_whole_indexed_object() {
    let bytes = large_indexed_fixture();
    let object_size = bytes.len() as u64;
    let (object, store) = counted_object(bytes).await;
    let (tx, mut rx) = tokio::sync::mpsc::channel(2);

    let emitted = scan_object(
        object,
        MCAP_SCHEMA.clone(),
        McapFilter::default(),
        Some(1),
        1024,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();

    assert_eq!(emitted.emitted, 1);
    assert_eq!(batch.num_rows(), 1);
    assert!(!store.full_read.load(Ordering::Relaxed));
    assert!(store.bytes_read.load(Ordering::Relaxed) < object_size);
}

#[tokio::test]
async fn source_window_counts_files_not_chunk_groups() {
    use super::source_window::McapSourceWindow;

    let (object, _) = counted_object(fixture(WriteOptions::new())).await;
    let mut second = object.clone();
    second.source = "memory://second.mcap".into();
    let first = McapWork::Metadata { object, count: 1 };
    let second = McapWork::Metadata {
        object: second,
        count: 1,
    };
    let window = McapSourceWindow::new(&[vec![first.clone(), second], vec![first]], 1, None);
    let a = window.next().await.unwrap();
    let b = window.next().await.unwrap();
    assert_eq!(a.object().source, b.object().source);
    window.complete(&a.object().source);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), window.next())
            .await
            .is_err()
    );
    window.complete(&b.object().source);
    let second = window.next().await.unwrap();
    assert_eq!(second.object().source, "memory://second.mcap");
    window.complete(&second.object().source);
    assert!(window.next().await.is_none());
}

#[tokio::test]
async fn source_window_replenishes_after_any_source_not_a_group_barrier() {
    use super::source_window::McapSourceWindow;

    let (object, _) = counted_object(fixture(WriteOptions::new())).await;
    let work = (0..4)
        .map(|index| {
            let mut object = object.clone();
            object.source = format!("memory://{index}.mcap");
            McapWork::Metadata { object, count: 1 }
        })
        .collect::<Vec<_>>();
    let window = McapSourceWindow::new(&[work], 2, None);
    let slow = window.next().await.unwrap();
    let fast = window.next().await.unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(10), window.next())
            .await
            .is_err()
    );
    window.complete(&fast.object().source);
    let next = window.next().await.unwrap();
    assert_eq!(next.object().source, "memory://2.mcap");
    window.complete(&next.object().source);
    let last = window.next().await.unwrap();
    assert_eq!(last.object().source, "memory://3.mcap");
    window.complete(&last.object().source);
    window.complete(&slow.object().source);
    assert!(window.next().await.is_none());
}

#[tokio::test]
async fn source_window_worker_abort_wakes_waiters_and_stops_admission() {
    use super::source_window::McapSourceWindow;

    let (object, _) = counted_object(fixture(WriteOptions::new())).await;
    let mut second = object.clone();
    second.source = "memory://second.mcap".into();
    let window = McapSourceWindow::new(
        &[vec![
            McapWork::Metadata { object, count: 1 },
            McapWork::Metadata {
                object: second,
                count: 1,
            },
        ]],
        1,
        None,
    );
    let worker = window.worker();
    let held = window.next().await.unwrap();
    let pending = window.next();
    tokio::pin!(pending);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), &mut pending)
            .await
            .is_err()
    );
    drop(worker);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut pending)
            .await
            .unwrap()
            .is_none()
    );
    window.complete(&held.object().source);
    assert!(window.next().await.is_none());
}

#[tokio::test]
async fn ordered_source_window_preserves_chunk_priority_and_whole_file_ownership() {
    use super::source_window::McapSourceWindow;

    let mut work = Vec::new();
    for index in 0..3 {
        let mut object = object(large_indexed_fixture()).await;
        object.source = format!("memory://ordered-{index}.mcap");
        work.extend(
            prepare_object(object, &projected(&["sequence"]), &McapFilter::default())
                .await
                .unwrap(),
        );
    }
    let identity = |work: &McapWork| {
        let McapWork::Indexed { chunks, .. } = work else {
            panic!("fixture must retain indexed chunks");
        };
        (work.object().source.clone(), chunks.as_ref().clone())
    };
    for order in [McapTimeOrder::Ascending, McapTimeOrder::Descending] {
        let expected = time_ordered_work(work.clone(), order);
        let window = McapSourceWindow::new(&[work.clone()], 3, Some(order));
        for item in &expected {
            let next = window.next().await.unwrap();
            assert_eq!(identity(&next), identity(item));
            window.complete(&next.object().source);
        }
        assert!(window.next().await.is_none());

        let window = McapSourceWindow::new(&[work.clone()], 1, Some(order));
        let source = expected[0].object().source.clone();
        let pieces = expected
            .iter()
            .filter(|item| item.object().source == source)
            .collect::<Vec<_>>();
        for piece in &pieces {
            let next = window.next().await.unwrap();
            assert_eq!(identity(&next), identity(piece));
        }
        for _ in 1..pieces.len() {
            window.complete(&source);
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(10), window.next())
                .await
                .is_err()
        );
        window.complete(&source);
        assert_ne!(window.next().await.unwrap().object().source, source);
    }
}

#[tokio::test]
async fn ordered_source_window_exec_preserves_rows_and_reset_for_multiple_files() {
    let schema = projected(&["sequence", "log_time_ns"]);
    let mut work = Vec::new();
    for index in 0..9 {
        let mut object = object(large_indexed_fixture()).await;
        object.source = format!("memory://ordered-exec-{index}.mcap");
        work.extend(
            prepare_object(object, &schema, &McapFilter::default())
                .await
                .unwrap(),
        );
    }
    let mut reference = None;
    for width in [1, 2, 4] {
        for order in [McapTimeOrder::Ascending, McapTimeOrder::Descending] {
            let exec = McapExec::new(
                schema.clone(),
                work.clone(),
                McapFilter::default(),
                None,
                4,
                9,
            )
            .with_source_concurrency(width);
            // The public optimizer path also retains SortExec. This unit gate checks the
            // ordered source admission independently of the final sorting operator.
            let sort = PhysicalSortExpr::new(
                col("log_time_ns", &schema).unwrap(),
                SortOptions {
                    descending: order == McapTimeOrder::Descending,
                    nulls_first: false,
                },
            );
            let SortOrderPushdownResult::Inexact { inner } =
                exec.try_pushdown_sort(&[sort]).unwrap()
            else {
                panic!("expected time-order scan hint");
            };
            let mut plan = inner;
            for _ in 0..2 {
                let output = tokio::time::timeout(
                    Duration::from_secs(5),
                    datafusion::physical_plan::collect_partitioned(
                        plan.clone(),
                        Arc::new(TaskContext::default()),
                    ),
                )
                .await
                .unwrap()
                .unwrap();
                let mut rows = output
                    .iter()
                    .flatten()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<UInt32Array>()
                            .unwrap()
                            .values()
                            .to_vec()
                    })
                    .collect::<Vec<_>>();
                rows.sort_unstable();
                assert!(!rows.is_empty());
                match &reference {
                    Some(expected) => assert_eq!(&rows, expected),
                    None => reference = Some(rows),
                }
                plan = plan.reset_state().unwrap();
            }
        }
    }
}

#[tokio::test]
async fn source_window_exec_replays_all_sources_after_reset() {
    let (object, _) = counted_object(fixture(WriteOptions::new())).await;
    for width in [1, 2, 4] {
        let work = (0..9)
            .map(|index| {
                let mut object = object.clone();
                object.source = format!("memory://{index}.mcap");
                McapWork::Metadata {
                    object,
                    count: index + 1,
                }
            })
            .collect();
        let mut exec: Arc<dyn ExecutionPlan> = Arc::new(
            McapExec::new(projected(&[]), work, McapFilter::default(), None, 4, 9)
                .with_source_concurrency(width),
        );
        for _ in 0..2 {
            let output = datafusion::physical_plan::collect_partitioned(
                exec.clone(),
                Arc::new(TaskContext::default()),
            )
            .await
            .unwrap();
            assert_eq!(
                output
                    .iter()
                    .flatten()
                    .map(RecordBatch::num_rows)
                    .sum::<usize>(),
                45
            );
            exec = exec.reset_state().unwrap();
        }
    }
}

#[tokio::test]
async fn indexed_file_repartitions_chunks_and_reads_them_concurrently() {
    let bytes = large_indexed_fixture();
    let (object, store) = delayed_counted_object(bytes, Duration::from_millis(10)).await;
    let schema = projected(&["sequence"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let mut config = ConfigOptions::new();
    config.optimizer.repartition_file_min_size = 0;
    let limited = McapExec::new(schema.clone(), work.clone(), filter.clone(), Some(1), 4, 1);
    assert!(limited.repartitioned(4, &config).unwrap().is_none());

    let exec = McapExec::new(schema, work, filter, None, 4, 1);
    assert_eq!(exec.properties().output_partitioning().partition_count(), 1);
    let repartitioned = exec.repartitioned(4, &config).unwrap().unwrap();
    assert_eq!(
        repartitioned
            .properties()
            .output_partitioning()
            .partition_count(),
        4
    );
    let repartitioned_exec = repartitioned.downcast_ref::<McapExec>().unwrap();
    for work in repartitioned_exec.partitions.iter().flatten() {
        if let McapWork::Indexed { chunks, .. } = work {
            assert!(
                chunks.windows(2).all(|pair| pair[1] == pair[0] + 1),
                "each partition should retain contiguous chunk runs for range coalescing"
            );
        }
    }

    store.reset_concurrency();
    store.range_requests.store(0, Ordering::Relaxed);
    store.bytes_read.store(0, Ordering::Relaxed);
    let partitions = datafusion::physical_plan::collect_partitioned(
        repartitioned,
        Arc::new(TaskContext::default()),
    )
    .await
    .unwrap();
    let mut sequences = partitions
        .iter()
        .flatten()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    sequences.sort_unstable();
    assert_eq!(sequences, (0..8).collect::<Vec<_>>());
    assert!(
        store.max_ranges_in_flight.load(Ordering::Relaxed) > 1,
        "repartitioned MCAP chunks should issue overlapping range reads"
    );
    assert_eq!(
        store.range_requests.load(Ordering::Relaxed),
        4,
        "eight chunks in four contiguous runs should use four object-store requests"
    );
}

#[tokio::test]
async fn validated_summary_is_reused_for_the_same_object_version() {
    let (object, store) = counted_object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    assert!(object.summary_cache_key().is_some());
    let schema = projected(&["topic"]);

    let first = prepare_object(object.clone(), &schema, &McapFilter::default())
        .await
        .unwrap();
    assert!(!first.is_empty());
    assert!(store.bytes_read.load(Ordering::Relaxed) > 0);

    store.bytes_read.store(0, Ordering::Relaxed);
    let second = prepare_object(object, &schema, &McapFilter::default())
        .await
        .unwrap();
    assert!(!second.is_empty());
    assert_eq!(
        store.bytes_read.load(Ordering::Relaxed),
        0,
        "a repeated plan should reuse the already-validated summary"
    );
}

#[tokio::test]
async fn validated_header_is_reused_for_metadata_grouping() {
    let (object, store) = counted_object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["profile", "library", "topic"]);

    let first = prepare_object(object.clone(), &schema, &McapFilter::default())
        .await
        .unwrap();
    assert!(matches!(
        first.as_slice(),
        [McapWork::Indexed {
            header: Some(_),
            ..
        }]
    ));
    assert!(store.bytes_read.load(Ordering::Relaxed) > 0);

    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let second = prepare_object(object, &schema, &McapFilter::default())
        .await
        .unwrap();
    assert!(matches!(
        second.as_slice(),
        [McapWork::Indexed {
            header: Some(_),
            ..
        }]
    ));
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn bounded_summary_prefetch_uses_one_data_range() {
    let bytes = large_summary_fixture();
    let size = bytes.len() as u64;
    let footer_start = bytes.len() - 37;
    let summary_start = u64::from_le_bytes(
        bytes[footer_start + 9..footer_start + 17]
            .try_into()
            .unwrap(),
    );
    let crc_end = size - 12;
    assert!(crc_end - summary_start > 64 * 1024);
    let (object, store) = counted_object(bytes).await;

    let summary = read_summary(&object).await.unwrap().unwrap();

    assert!(summary.chunk_indexes.len() >= 2_000);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 2);
    assert_eq!(
        store.bytes_read.load(Ordering::Relaxed),
        37 + crc_end - summary_start
    );
}

#[tokio::test]
async fn range_read_retries_a_transient_response_body_failure() {
    let bytes = fixture(WriteOptions::new());
    let expected = Bytes::copy_from_slice(&bytes[10..42]);
    let (object, store) = counted_object(bytes).await;
    store.body_failures_remaining.store(1, Ordering::Relaxed);

    let actual = read_range(&object, 10..42).await.unwrap();

    assert_eq!(actual, expected);
    assert_eq!(store.body_failures_remaining.load(Ordering::Relaxed), 0);
    assert_eq!(
        store.bytes_read.load(Ordering::Relaxed),
        64,
        "the exact 32-byte range should be requested twice"
    );
}

#[tokio::test]
async fn range_read_rejects_invalid_headers_without_polling_or_retrying_the_body() {
    for fault in [
        RangeResponseFault::ChangedIdentity,
        RangeResponseFault::WrongRange,
    ] {
        let (object, store) = counted_object(vec![42; 32]).await;
        *store.response_fault.lock().unwrap() = Some(fault);
        let error = read_range(&object, 0..8).await.unwrap_err();
        assert!(error.to_string().contains("read_mcap: range 0..8"));
        assert_eq!(store.range_requests.load(Ordering::Relaxed), 1);
    }
}

#[tokio::test]
async fn range_read_exhausts_body_retries_without_returning_partial_or_unfinished_data() {
    for fault in [
        RangeResponseFault::ShortBody,
        RangeResponseFault::ExcessBody,
        RangeResponseFault::LateFailure,
    ] {
        let (object, store) = counted_object(vec![42; 32]).await;
        *store.response_fault.lock().unwrap() = Some(fault);
        let error = read_range(&object, 0..8).await.unwrap_err();
        assert!(error.to_string().contains("after 3 body attempts"));
        assert_eq!(store.range_requests.load(Ordering::Relaxed), 3);
        assert_eq!(*store.ranges.lock().unwrap(), vec![0..8, 0..8, 0..8]);
    }
}

#[tokio::test]
async fn indexed_scan_rejects_a_chunk_crc_mismatch_before_emitting_rows() {
    let mut bytes = large_indexed_fixture();
    let summary = Summary::read(&bytes).unwrap().unwrap();
    let first = &summary.chunk_indexes[0];
    assert!(first.compression.is_empty());
    let last_payload_byte = usize::try_from(first.compressed_data_offset().unwrap()).unwrap()
        + usize::try_from(first.compressed_size).unwrap()
        - 1;
    bytes[last_payload_byte] ^= 1;

    let error = scan(
        bytes,
        projected(&["sequence", "data"]),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("fixture.mcap"), "{message}");
    assert!(message.contains("Chunk CRC failed"), "{message}");
}

#[tokio::test]
async fn limited_multi_object_scan_advances_lazily_and_stops_before_a_corrupt_tail() {
    let (mut no_match, no_match_store) = counted_object(large_indexed_fixture()).await;
    no_match.source = "memory://a-no-match.mcap".to_string();
    let (mut first_match, first_match_store) = counted_object(fixture(
        WriteOptions::new().compression(None).chunk_size(Some(48)),
    ))
    .await;
    first_match.source = "memory://b-first-match.mcap".to_string();
    let (mut corrupt_tail, tail_store) = counted_object(b"not an mcap".to_vec()).await;
    corrupt_tail.source = "memory://z-corrupt.mcap".to_string();

    let schema = projected(&["sequence"]);
    // The first fixture ends at log_time 7, so it is metadata-pruned; execution must advance
    // lazily to the second object without ever reaching the corrupt third object.
    let filter = McapFilter {
        start: 100,
        ..Default::default()
    };
    // Deliberately provide reverse input order: the limited source queue owns deterministic
    // ordering rather than relying on the caller or racing one object per target partition.
    let work = plan_work(
        vec![corrupt_tail, first_match, no_match],
        &schema,
        &filter,
        Some(1),
        4,
    )
    .await
    .unwrap();
    assert!(work
        .iter()
        .all(|work| matches!(work, McapWork::Deferred { .. })));
    assert_eq!(no_match_store.bytes_read.load(Ordering::Relaxed), 0);
    assert_eq!(first_match_store.bytes_read.load(Ordering::Relaxed), 0);
    assert_eq!(tail_store.bytes_read.load(Ordering::Relaxed), 0);

    let exec = Arc::new(McapExec::new(schema, work, filter, Some(1), 4, 3));
    assert_eq!(exec.properties().output_partitioning().partition_count(), 1);
    let batches =
        datafusion::physical_plan::collect(exec.clone(), Arc::new(TaskContext::default()))
            .await
            .unwrap();
    let sequences = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    assert_eq!(sequences.values(), &[1]);
    assert!(no_match_store.bytes_read.load(Ordering::Relaxed) > 0);
    assert!(first_match_store.bytes_read.load(Ordering::Relaxed) > 0);
    assert_eq!(tail_store.bytes_read.load(Ordering::Relaxed), 0);
    let expected_requests = no_match_store.range_requests.load(Ordering::Relaxed)
        + first_match_store.range_requests.load(Ordering::Relaxed);
    assert_eq!(
        exec.metrics()
            .unwrap()
            .sum_by_name("mcap_range_requests")
            .unwrap()
            .as_usize(),
        expected_requests
    );
}

#[tokio::test]
async fn metadata_count_and_linear_files_remain_indivisible() {
    let config = {
        let mut config = ConfigOptions::new();
        config.optimizer.repartition_file_min_size = 0;
        config
    };

    let indexed = object(large_indexed_fixture()).await;
    let count_schema = Arc::new(Schema::empty());
    let count_filter = McapFilter::default();
    let count_work = prepare_object(indexed, &count_schema, &count_filter)
        .await
        .unwrap();
    let count_exec = McapExec::new(count_schema, count_work, count_filter, None, 4, 1);
    assert!(count_exec.repartitioned(4, &config).unwrap().is_none());

    let linear = object(fixture(
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    ))
    .await;
    let linear_schema = projected(&["sequence"]);
    let linear_filter = McapFilter::default();
    let linear_work = prepare_object(linear, &linear_schema, &linear_filter)
        .await
        .unwrap();
    let linear_exec = McapExec::new(linear_schema, linear_work, linear_filter, None, 4, 1);
    assert!(linear_exec.repartitioned(4, &config).unwrap().is_none());
}

#[tokio::test]
async fn count_distinct_composes_with_native_summary_deduplication() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["schema_name"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let progress = scan.progress.clone();
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            count_distinct_plan(scan, schema, "schema_name"),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(plan_contains::<McapSummaryAggregateExec>(&optimized));
    assert!(!plan_contains::<McapExec>(&optimized));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[1],
        "COUNT(DISTINCT nullable_column) must exclude the Summary-derived NULL group"
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(progress.as_ref()),
        (1, 1, 0, 1, 0)
    );
}

#[tokio::test]
async fn time_filtered_count_distinct_composes_with_message_indexes() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 150,
        end: 205,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let progress = scan.progress.clone();
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            count_distinct_plan(scan, schema, "topic"),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(plan_contains::<McapMessageIndexAggregateExec>(&optimized));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[1]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(progress.as_ref()),
        (1, 1, 0, 1, 0)
    );
}

#[tokio::test]
async fn time_filtered_count_distinct_file_metadata_uses_message_indexes() {
    let bytes = fixture_with_metadata(
        WriteOptions::new().chunk_size(Some(48)),
        &test_file_metadata(),
    );
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&[FILE_METADATA_COLUMN]);
    let filter = McapFilter {
        start: 150,
        end: 205,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            count_distinct_plan(scan, schema, FILE_METADATA_COLUMN),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(plan_contains::<McapMessageIndexAggregateExec>(&optimized));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[1]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
}

#[tokio::test]
async fn count_distinct_calendar_bucket_composes_with_message_indexes() {
    let bytes = calendar_message_index_fixture(true);
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            count_distinct_expr_plan(scan, schema.clone(), log_time_date_expr(&schema), "day"),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(plan_contains::<McapMessageIndexAggregateExec>(&optimized));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[2]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
}

#[tokio::test]
async fn single_date_grouping_uses_summary_without_message_indexes() {
    let bytes = fixture(
        WriteOptions::new()
            .chunk_size(Some(48))
            .emit_message_indexes(false),
    );
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time", "topic"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                Arc::clone(&scan),
                schema.clone(),
                vec![
                    (log_time_date_expr(&schema), "day".to_string()),
                    (col("topic", &schema).unwrap(), "topic".to_string()),
                ],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(
        optimized
            .downcast_ref::<McapSummaryAggregateExec>()
            .is_some(),
        "expected Summary aggregate, got {optimized:?}"
    );
    assert!(!plan_contains::<McapMessageIndexAggregateExec>(&optimized));
    assert!(!plan_contains::<McapExec>(&optimized));

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let days = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Date32Array>()
        .unwrap();
    let topics = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let counts = batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let mut rows = (0..batches[0].num_rows())
        .map(|row| {
            (
                days.value(row),
                topics.value(row).to_string(),
                counts.value(row),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        [
            (0, "/camera/front/compressed".to_string(), 2),
            (0, "/imu".to_string(), 2),
        ]
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);

    let truncated = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                scan,
                schema.clone(),
                vec![(log_time_trunc_expr(&schema, "day"), "day".to_string())],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(
        truncated
            .downcast_ref::<McapSummaryAggregateExec>()
            .is_some(),
        "expected date_trunc Summary aggregate, got {truncated:?}"
    );
    let batches = datafusion::physical_plan::collect(truncated, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let days = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<TimestampNanosecondArray>()
        .unwrap();
    let counts = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(days.values(), &[0]);
    assert_eq!(counts.values(), &[4]);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn many_chunk_single_date_grouping_skips_all_message_index_ranges() {
    let (object, store) = counted_object(large_summary_fixture()).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    assert!(matches!(
        work.as_slice(),
        [McapWork::Indexed {
            summary,
            ..
        }] if summary.chunk_indexes.len() >= 2_000
    ));
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                scan,
                schema.clone(),
                vec![(log_time_date_expr(&schema), "day".to_string())],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(
        optimized
            .downcast_ref::<McapSummaryAggregateExec>()
            .is_some(),
        "expected Summary aggregate, got {optimized:?}"
    );

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let counts = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(counts.values(), &[2_000]);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn single_null_date_bucket_uses_summary_with_sql_null_semantics() {
    let (object, store) = counted_object(unrepresentable_time_fixture()).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                scan,
                schema.clone(),
                vec![(log_time_date_expr(&schema), "day".to_string())],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(
        optimized
            .downcast_ref::<McapSummaryAggregateExec>()
            .is_some(),
        "expected Summary aggregate, got {optimized:?}"
    );

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let days = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Date32Array>()
        .unwrap();
    let counts = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(days.len(), 1);
    assert!(days.is_null(0));
    assert_eq!(counts.values(), &[2]);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn cast_log_time_to_date_groups_from_message_indexes() {
    let bytes = calendar_message_index_fixture(true);
    let object_size = bytes.len() as u64;
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    assert!(scan
        .indexed_aggregate_objects()
        .unwrap()
        .iter()
        .all(|object| object.chunks.iter().all(|index| {
            let chunk = &object.summary.chunk_indexes[*index];
            !chunk.message_index_offsets.is_empty() && chunk.message_index_length > 0
        })));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                scan,
                schema.clone(),
                vec![(log_time_date_expr(&schema), "day".to_string())],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    let indexed = optimized
        .downcast_ref::<McapMessageIndexAggregateExec>()
        .unwrap_or_else(|| panic!("expected Message Index aggregate, got {optimized:?}"));
    assert_eq!(indexed.properties().emission_type, EmissionType::Final);
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let days = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Date32Array>()
        .unwrap();
    let counts = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let mut rows = (0..batches[0].num_rows())
        .map(|row| (days.value(row), counts.value(row)))
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(rows, [(0, 2), (1, 2)]);
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < object_size / 2);
}

#[tokio::test]
async fn date_trunc_and_channel_grouping_use_datafusion_expression_semantics() {
    const HOUR_NS: i64 = 60 * 60 * 1_000_000_000;
    const DAY_NS: i64 = 24 * HOUR_NS;

    let bytes = calendar_message_index_fixture(true);
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["topic", "log_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                scan,
                schema.clone(),
                vec![
                    (col("topic", &schema).unwrap(), "topic".to_string()),
                    (log_time_trunc_expr(&schema, "hour"), "hour".to_string()),
                ],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(
        optimized
            .downcast_ref::<McapMessageIndexAggregateExec>()
            .is_some(),
        "{optimized:?}"
    );
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let topics = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let hours = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<TimestampNanosecondArray>()
        .unwrap();
    let counts = batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let mut rows = (0..batches[0].num_rows())
        .map(|row| {
            (
                topics.value(row).to_string(),
                hours.value(row),
                counts.value(row),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        [
            ("/camera".to_string(), HOUR_NS, 1),
            ("/camera".to_string(), DAY_NS + HOUR_NS, 1),
            ("/imu".to_string(), 2 * HOUR_NS, 1),
            ("/imu".to_string(), DAY_NS + HOUR_NS, 1),
        ]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
}

#[tokio::test]
async fn calendar_grouping_matches_row_scan_for_unrepresentable_timestamps() {
    async fn execute(optimize: bool) -> (Vec<(Option<i32>, i64)>, bool) {
        let object = object(unsigned_time_fixture()).await;
        let schema = projected(&["log_time"]);
        let filter = McapFilter::default();
        let work = prepare_object(object, &schema, &filter).await.unwrap();
        let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
        let plan = grouped_count_plan(
            scan,
            schema.clone(),
            vec![(log_time_date_expr(&schema), "day".to_string())],
        );
        let plan = if optimize {
            McapSummaryAggregateRule::new()
                .optimize(plan, &ConfigOptions::new())
                .unwrap()
        } else {
            plan
        };
        let index_only = plan
            .downcast_ref::<McapMessageIndexAggregateExec>()
            .is_some();
        let batches = datafusion::physical_plan::collect(plan, Arc::new(TaskContext::default()))
            .await
            .unwrap();
        let days = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap();
        let counts = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let mut rows = (0..batches[0].num_rows())
            .map(|row| {
                (
                    (!days.is_null(row)).then(|| days.value(row)),
                    counts.value(row),
                )
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        (rows, index_only)
    }

    let (ordinary, ordinary_index_only) = execute(false).await;
    let (optimized, optimized_index_only) = execute(true).await;
    assert!(!ordinary_index_only);
    assert!(optimized_index_only);
    assert_eq!(optimized, ordinary);
    assert_eq!(optimized.iter().filter(|(day, _)| day.is_none()).count(), 1);
}

#[tokio::test]
async fn calendar_grouping_requires_log_time_message_indexes() {
    let bytes = calendar_message_index_fixture(false);
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(
                scan,
                schema.clone(),
                vec![(log_time_date_expr(&schema), "day".to_string())],
            ),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(!plan_contains::<McapMessageIndexAggregateExec>(&optimized));
    assert!(plan_contains::<McapExec>(&optimized));
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 2);
    assert!(store.bytes_read.load(Ordering::Relaxed) > 0);
}

#[tokio::test]
async fn publish_time_calendar_grouping_conservatively_keeps_the_row_scan() {
    let bytes = calendar_message_index_fixture(true);
    let object = object(bytes).await;
    let schema = projected(&["publish_time"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let publish_date = Arc::new(CastExpr::new(
        col("publish_time", &schema).unwrap(),
        DataType::Date32,
        None,
    ));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(
            grouped_count_plan(scan, schema, vec![(publish_date, "day".to_string())]),
            &ConfigOptions::new(),
        )
        .unwrap();
    assert!(!plan_contains::<McapMessageIndexAggregateExec>(&optimized));
    assert!(plan_contains::<McapExec>(&optimized));
}

#[tokio::test]
async fn exact_summary_aggregate_uses_channel_counts_without_message_chunks() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    assert!(matches!(work.as_slice(), [McapWork::Indexed { .. }]));

    let exec = McapExec::new(schema, work, filter, None, 4, 1);
    assert_eq!(
        exec.exact_summary_aggregate(&topic_count_spec()),
        Some(vec![
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/camera/front/compressed")],
                aggregates: vec![ScalarValue::Int64(Some(2))],
            },
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/imu")],
                aggregates: vec![ScalarValue::Int64(Some(2))],
            },
        ])
    );
}

#[tokio::test]
async fn scalar_filtered_count_uses_summary_and_preserves_zero_row_semantics() {
    for (topic, expected) in [("/imu", 2), ("/missing", 0)] {
        let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
        let (object, store) = counted_object(bytes).await;
        let schema = Arc::new(Schema::empty());
        let filter = McapFilter {
            topics: Some(BTreeSet::from([topic.to_string()])),
            ..Default::default()
        };
        let work = prepare_object(object, &schema, &filter).await.unwrap();
        let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
        let plan = if topic == "/imu" {
            scalar_count_single_partitioned_plan(scan, schema)
        } else {
            scalar_count_plan(scan, schema)
        };
        let optimized = McapSummaryAggregateRule::new()
            .optimize(plan, &ConfigOptions::new())
            .unwrap();
        assert!(optimized
            .downcast_ref::<McapSummaryAggregateExec>()
            .is_some());
        store.bytes_read.store(0, Ordering::Relaxed);
        store.range_requests.store(0, Ordering::Relaxed);

        let batches =
            datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
                .await
                .unwrap();
        let values = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.values(), &[expected]);
        assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    }
}

#[tokio::test]
async fn scalar_time_filtered_count_uses_message_indexes() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = Arc::new(Schema::empty());
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(scalar_count_plan(scan, schema), &ConfigOptions::new())
        .unwrap();
    let index_exec = optimized
        .downcast_ref::<McapMessageIndexAggregateExec>()
        .unwrap();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(
        Arc::clone(&optimized),
        Arc::new(TaskContext::default()),
    )
    .await
    .unwrap();
    let values = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(values.values(), &[2]);
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
    let metrics = index_exec.metrics().unwrap();
    assert_eq!(metrics.output_rows(), Some(1));
    assert_eq!(
        metrics
            .sum_by_name("mcap_range_requests")
            .unwrap()
            .as_usize(),
        store.range_requests.load(Ordering::Relaxed)
    );
    assert_eq!(
        metrics.sum_by_name("mcap_bytes_read").unwrap().as_usize(),
        store.bytes_read.load(Ordering::Relaxed) as usize
    );
    assert_eq!(
        metrics
            .sum_by_name("mcap_message_index_ranges_read")
            .unwrap()
            .as_usize(),
        store.range_requests.load(Ordering::Relaxed)
    );
    assert_eq!(
        metrics
            .sum_by_name("mcap_message_index_fallbacks")
            .unwrap()
            .as_usize(),
        0
    );
}

#[tokio::test]
async fn time_filtered_bounds_use_message_indexes_without_message_chunks() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time_ns"]);
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(scalar_time_bounds_plan(scan, schema), &ConfigOptions::new())
        .unwrap();
    assert!(optimized
        .downcast_ref::<McapMessageIndexAggregateExec>()
        .is_some());
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values(),
        &[200]
    );
    assert_eq!(
        batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values(),
        &[210]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
}

#[tokio::test]
async fn time_filtered_distinct_uses_message_indexes() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 105,
        end: 205,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(topic_distinct_plan(scan, schema), &ConfigOptions::new())
        .unwrap();
    assert!(optimized
        .downcast_ref::<McapMessageIndexAggregateExec>()
        .is_some());
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut topics = batches
        .iter()
        .flat_map(|batch| {
            let topics = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            (0..batch.num_rows())
                .map(|row| topics.value(row).to_string())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    topics.sort_unstable();
    assert_eq!(topics, ["/camera/front/compressed", "/imu"]);
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
}

#[tokio::test]
async fn grouped_unfiltered_time_stats_use_message_indexes() {
    let bytes = fixture(WriteOptions::new());
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["topic", "log_time_ns"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(topic_time_stats_plan(scan, schema), &ConfigOptions::new())
        .unwrap();
    assert!(optimized
        .downcast_ref::<McapMessageIndexAggregateExec>()
        .is_some());
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let topics = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let mins = batch
                .column(2)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let maxes = batch
                .column(3)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            (0..batch.num_rows())
                .map(|row| {
                    (
                        topics.value(row).to_string(),
                        counts.value(row),
                        mins.value(row),
                        maxes.value(row),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        [
            ("/camera/front/compressed".to_string(), 2, 100, 200),
            ("/imu".to_string(), 2, 110, 210),
        ]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(store.bytes_read.load(Ordering::Relaxed) < 1024);
}

#[tokio::test]
async fn scalar_log_time_bounds_use_statistics_without_message_chunks() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["log_time_ns"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let optimized = McapSummaryAggregateRule::new()
        .optimize(scalar_time_bounds_plan(scan, schema), &ConfigOptions::new())
        .unwrap();
    assert!(optimized
        .downcast_ref::<McapSummaryAggregateExec>()
        .is_some());
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let min = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let max = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(min.values(), &[100]);
    assert_eq!(max.values(), &[210]);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn timestamp_max_declines_ambiguous_unsigned_statistics() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter::default();
    let mut work = prepare_object(object, &schema, &filter).await.unwrap();
    let McapWork::Indexed { summary, .. } = &mut work[0] else {
        panic!("fixture should use indexed work")
    };
    let stats = Arc::make_mut(summary).stats.as_mut().unwrap();
    stats.message_start_time = i64::MAX as u64;
    stats.message_end_time = i64::MAX as u64 + 1;
    let exec = McapExec::new(schema, work, filter, None, 1, 1);
    let spec = SummaryAggregateSpec {
        groups: Vec::new(),
        aggregates: vec![
            SummaryAggregate::MinLogTime { raw: false },
            SummaryAggregate::MaxLogTime { raw: false },
        ],
    };

    assert_eq!(exec.exact_summary_aggregate(&spec), None);
}

#[tokio::test]
async fn exact_summary_aggregate_deduplicates_repartitioned_chunk_groups() {
    let object = object(large_indexed_fixture()).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let mut config = ConfigOptions::new();
    config.optimizer.repartition_file_min_size = 0;
    let exec = McapExec::new(schema, work, filter, None, 4, 1);
    let repartitioned = exec.repartitioned(4, &config).unwrap().unwrap();
    let repartitioned = repartitioned.downcast_ref::<McapExec>().unwrap();

    assert!(repartitioned.partitions.len() > 1);
    assert_eq!(
        repartitioned.exact_summary_aggregate(&topic_count_spec()),
        Some(vec![
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/camera")],
                aggregates: vec![ScalarValue::Int64(Some(4))],
            },
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/imu")],
                aggregates: vec![ScalarValue::Int64(Some(4))],
            },
        ])
    );
}

#[tokio::test]
async fn message_indexes_answer_exact_time_filtered_topic_counts() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let objects = exec.indexed_aggregate_objects().unwrap();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let rows = exact_message_index_aggregate(objects, filter, topic_count_spec())
        .await
        .unwrap()
        .unwrap();

    assert_eq!(
        rows,
        vec![
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/camera/front/compressed")],
                aggregates: vec![ScalarValue::Int64(Some(1))],
            },
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/imu")],
                aggregates: vec![ScalarValue::Int64(Some(1))],
            },
        ]
    );
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);
    assert!(
        store.bytes_read.load(Ordering::Relaxed) < 1024,
        "the exact aggregate should read tiny Message Index records, not chunks"
    );
}

#[tokio::test]
async fn parsed_message_indexes_are_reused_across_time_windows() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let (object, store) = counted_object(bytes).await;
    assert!(object.summary_cache_key().is_some());
    let schema = projected(&["topic"]);
    let first_filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &McapFilter::default())
        .await
        .unwrap();
    let exec = McapExec::new(schema, work, McapFilter::default(), None, 1, 1);
    let mut objects = exec.indexed_aggregate_objects().unwrap();
    for object in &mut objects {
        object.chunks.retain(|index| {
            let chunk = &object.summary.chunk_indexes[*index];
            !chunk.message_index_offsets.is_empty() && chunk.message_index_length > 0
        });
    }
    let index_count = objects
        .iter()
        .map(|object| object.chunks.len())
        .sum::<usize>();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    let first = exact_message_index_aggregate(objects.clone(), first_filter, topic_count_spec())
        .await
        .unwrap()
        .unwrap();
    assert!(store.range_requests.load(Ordering::Relaxed) > 0);

    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);
    let metric_set = ExecutionPlanMetricsSet::new();
    let metrics = McapMessageIndexMetrics::new(&metric_set, 0);
    let second = exact_message_index_aggregate_with_metrics(
        objects,
        McapFilter {
            end: 150,
            ..Default::default()
        },
        topic_count_spec(),
        Some(metrics),
        4,
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(first.len(), 2);
    assert_eq!(second.len(), 2);
    assert!(first
        .iter()
        .all(|row| row.aggregates == [ScalarValue::Int64(Some(1))]));
    assert!(second
        .iter()
        .all(|row| row.aggregates == [ScalarValue::Int64(Some(1))]));
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
    assert_eq!(store.bytes_read.load(Ordering::Relaxed), 0);
    let metrics = metric_set.clone_inner();
    assert_eq!(
        metrics
            .sum_by_name("mcap_message_index_cache_hits")
            .unwrap()
            .as_usize(),
        index_count
    );
    assert_eq!(
        metrics
            .sum_by_name("mcap_message_index_cache_misses")
            .unwrap()
            .as_usize(),
        0
    );
}

#[tokio::test]
async fn message_index_analytics_do_not_assume_writer_timestamp_order() {
    let object = object(unsorted_message_index_fixture()).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 15,
        end: 25,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let rows = exact_message_index_aggregate(
        exec.indexed_aggregate_objects().unwrap(),
        filter,
        topic_count_spec(),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(
        rows,
        vec![SummaryAggregateRow {
            groups: vec![SummaryValue::utf8("/events")],
            aggregates: vec![ScalarValue::Int64(Some(1))],
        }]
    );
}

#[tokio::test]
async fn message_indexes_combine_counts_and_time_bounds_per_group() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    let object = object(bytes).await;
    let schema = projected(&["topic", "log_time_ns", "log_time"]);
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let objects = exec.indexed_aggregate_objects().unwrap();
    let spec = SummaryAggregateSpec {
        groups: vec![SummaryGroupExpr::Column(SummaryGroupColumn::Topic)],
        aggregates: vec![
            SummaryAggregate::Count,
            SummaryAggregate::MinLogTime { raw: true },
            SummaryAggregate::MaxLogTime { raw: true },
            SummaryAggregate::MinLogTime { raw: false },
            SummaryAggregate::MaxLogTime { raw: false },
        ],
    };

    let rows = exact_message_index_aggregate(objects, filter, spec)
        .await
        .unwrap()
        .unwrap();

    assert_eq!(
        rows,
        vec![
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/camera/front/compressed")],
                aggregates: vec![
                    ScalarValue::Int64(Some(1)),
                    ScalarValue::UInt64(Some(200)),
                    ScalarValue::UInt64(Some(200)),
                    ScalarValue::TimestampNanosecond(Some(200), Some("UTC".into())),
                    ScalarValue::TimestampNanosecond(Some(200), Some("UTC".into())),
                ],
            },
            SummaryAggregateRow {
                groups: vec![SummaryValue::utf8("/imu")],
                aggregates: vec![
                    ScalarValue::Int64(Some(1)),
                    ScalarValue::UInt64(Some(210)),
                    ScalarValue::UInt64(Some(210)),
                    ScalarValue::TimestampNanosecond(Some(210), Some("UTC".into())),
                    ScalarValue::TimestampNanosecond(Some(210), Some("UTC".into())),
                ],
            },
        ]
    );
}

#[tokio::test]
async fn message_index_timestamp_bounds_ignore_unrepresentable_raw_times() {
    let first_object = object(unsigned_time_fixture()).await;
    let schema = projected(&["log_time", "log_time_ns"]);
    let filter = McapFilter {
        start: i64::MAX as u128,
        ..Default::default()
    };
    let work = prepare_object(first_object, &schema, &filter)
        .await
        .unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let spec = SummaryAggregateSpec {
        groups: Vec::new(),
        aggregates: vec![
            SummaryAggregate::Count,
            SummaryAggregate::MinLogTime { raw: true },
            SummaryAggregate::MaxLogTime { raw: true },
            SummaryAggregate::MinLogTime { raw: false },
            SummaryAggregate::MaxLogTime { raw: false },
        ],
    };

    let rows =
        exact_message_index_aggregate(exec.indexed_aggregate_objects().unwrap(), filter, spec)
            .await
            .unwrap()
            .unwrap();

    assert_eq!(
        rows[0].aggregates,
        vec![
            ScalarValue::Int64(Some(2)),
            ScalarValue::UInt64(Some(i64::MAX as u64)),
            ScalarValue::UInt64(Some(i64::MAX as u64 + 1)),
            ScalarValue::TimestampNanosecond(Some(i64::MAX), Some("UTC".into())),
            ScalarValue::TimestampNanosecond(Some(i64::MAX), Some("UTC".into())),
        ]
    );

    let object = object(unsigned_time_fixture()).await;
    let schema = projected(&["log_time"]);
    let filter = McapFilter {
        start: i64::MAX as u128 + 1,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let spec = SummaryAggregateSpec {
        groups: Vec::new(),
        aggregates: vec![
            SummaryAggregate::MinLogTime { raw: false },
            SummaryAggregate::MaxLogTime { raw: false },
        ],
    };
    let rows =
        exact_message_index_aggregate(exec.indexed_aggregate_objects().unwrap(), filter, spec)
            .await
            .unwrap()
            .unwrap();
    assert_eq!(
        rows[0].aggregates,
        vec![
            ScalarValue::TimestampNanosecond(None, Some("UTC".into())),
            ScalarValue::TimestampNanosecond(None, Some("UTC".into())),
        ]
    );
}

#[tokio::test]
async fn table_summary_preparation_honors_reader_window_not_partition_count() {
    use datafusion::prelude::{SessionConfig, SessionContext};
    use std::num::NonZeroUsize;

    for width in [1, 2, 4] {
        let config = SessionConfig::new()
            .with_target_partitions(16)
            .with_extension(Arc::new(crate::reader_config::ReaderConfig {
                source_concurrency: NonZeroUsize::new(width).unwrap(),
            }));
        let context = SessionContext::new_with_config(config);
        let mut urls = Vec::new();
        let mut stores = Vec::new();
        let mut gates = Vec::new();
        for index in 0..6 {
            let (_, store) = counted_object(fixture(WriteOptions::new())).await;
            let url =
                url::Url::parse(&format!("https://source-{index}.test/fixture.mcap")).unwrap();
            context
                .runtime_env()
                .register_object_store(&url, store.clone());
            urls.push(ListingTableUrl::parse(url.as_str()).unwrap());
            let gate = Arc::new(tokio::sync::Semaphore::new(0));
            *store.range_gate.lock().unwrap() = Some(gate.clone());
            stores.push(store);
            gates.push(gate);
        }
        let task = tokio::spawn(async move {
            let projection = vec![MCAP_SCHEMA.index_of("topic").unwrap()];
            McapTable::new(urls)
                .scan(&context.state(), Some(&projection), &[], None)
                .await
        });
        for store in &stores[..width] {
            store.wait_for_read().await;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(stores[width..]
            .iter()
            .all(|store| store.range_requests.load(Ordering::Relaxed) == 0));
        gates[width - 1].add_permits(1);
        stores[width].wait_for_read().await;
        if width > 1 {
            assert!(stores[0].ranges_in_flight.load(Ordering::Relaxed) > 0);
        }
        for gate in gates {
            gate.add_permits(1);
        }
        let plan = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let scan = plan.downcast_ref::<McapExec>().unwrap();
        assert_eq!(scan.source_concurrency, width);
        assert_eq!(scan.file_count, 6);
        assert!(stores
            .iter()
            .all(|store| store.ranges_in_flight.load(Ordering::Relaxed) == 0));
    }
}

#[tokio::test]
async fn message_index_source_window_replenishes_and_cancels_without_exceeding_w() {
    for width in [1, 2, 4] {
        let mut objects = Vec::new();
        let mut stores = Vec::new();
        let mut gates = Vec::new();
        for index in 0..6 {
            let (mut object, store) =
                counted_object(fixture(WriteOptions::new().chunk_size(None))).await;
            object.source = format!("https://example.test/source-{index}.mcap");
            let schema = projected(&["topic"]);
            let work = prepare_object(object, &schema, &McapFilter::default())
                .await
                .unwrap();
            let exec = McapExec::new(schema, work, McapFilter::default(), None, 1, 1);
            objects.extend(exec.indexed_aggregate_objects().unwrap());
            store.range_requests.store(0, Ordering::Relaxed);
            let gate = Arc::new(tokio::sync::Semaphore::new(0));
            *store.range_gate.lock().unwrap() = Some(gate.clone());
            stores.push(store);
            gates.push(gate);
        }
        // Start the production aggregate path, not a separate model of its scheduler.
        let task = tokio::spawn(exact_message_index_aggregate_with_metrics(
            objects.clone(),
            McapFilter::default(),
            topic_count_spec(),
            None,
            width,
        ));
        for store in &stores[..width] {
            store.wait_for_read().await;
        }
        // All admitted sources are now held in actual object-store reads. No later source may
        // start just because its predecessor submitted a read or populated a future buffer.
        tokio::time::sleep(Duration::from_millis(10)).await;
        for store in &stores[width..] {
            assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
        }
        let finished = width - 1;
        gates[finished].add_permits(1);
        stores[width].wait_for_read().await;
        assert_eq!(stores[finished].ranges_in_flight.load(Ordering::Relaxed), 0);
        if width > 1 {
            assert!(stores[0].ranges_in_flight.load(Ordering::Relaxed) > 0);
        }
        for store in &stores[width + 1..] {
            assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
        }
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(stores
            .iter()
            .all(|store| store.ranges_in_flight.load(Ordering::Relaxed) == 0));
        // A fresh invocation can use the same stores after cancellation. The partial valid index
        // metadata cache may be reused, but must not retain source/read permits from the old run.
        for gate in &gates {
            gate.add_permits(1);
        }
        let rows = tokio::time::timeout(
            Duration::from_secs(2),
            exact_message_index_aggregate_with_metrics(
                objects,
                McapFilter::default(),
                topic_count_spec(),
                None,
                width,
            ),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows
            .iter()
            .all(|row| row.aggregates == [ScalarValue::Int64(Some(12))]));
    }
}

#[tokio::test]
async fn completed_message_indexes_keep_the_shared_read_window_until_consumed() {
    let mut objects = Vec::new();
    let mut stores = Vec::new();
    for index in 0..4 {
        let (mut object, store) = counted_object(many_indexed_chunks_fixture()).await;
        object.source = format!("https://example.test/buffered-{index}.mcap");
        let schema = projected(&["topic"]);
        let work = prepare_object(object, &schema, &McapFilter::default())
            .await
            .unwrap();
        let exec = McapExec::new(schema, work, McapFilter::default(), None, 1, 1);
        objects.extend(exec.indexed_aggregate_objects().unwrap());
        store.range_requests.store(0, Ordering::Relaxed);
        stores.push(store);
    }
    let cap = message_index_read_concurrency(&objects);
    assert_eq!(cap, 16);
    let mut reads = message_index_reads(&objects, None, 4);
    let mut held = Vec::new();
    for _ in 0..cap {
        held.push(
            tokio::time::timeout(Duration::from_secs(2), reads.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap(),
        );
    }
    assert_eq!(
        stores
            .iter()
            .map(|store| store.range_requests.load(Ordering::Relaxed))
            .sum::<usize>(),
        cap
    );
    // Holding completed results is deliberate slow-consumer backpressure. It must prevent a
    // seventeenth read, even though all sixteen prior I/O operations have finished.
    assert!(
        tokio::time::timeout(Duration::from_millis(10), reads.next())
            .await
            .is_err()
    );
    assert_eq!(
        stores
            .iter()
            .map(|store| store.range_requests.load(Ordering::Relaxed))
            .sum::<usize>(),
        cap
    );
    drop(held.pop());
    held.push(
        tokio::time::timeout(Duration::from_secs(2), reads.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
    );
    assert_eq!(
        stores
            .iter()
            .map(|store| store.range_requests.load(Ordering::Relaxed))
            .sum::<usize>(),
        cap + 1
    );
    drop(reads);
    drop(held);
    assert!(stores
        .iter()
        .all(|store| store.ranges_in_flight.load(Ordering::Relaxed) == 0));
}

#[tokio::test]
async fn remote_message_index_reads_use_bounded_parallelism() {
    let bytes = many_indexed_chunks_fixture();
    let (mut object, store) = delayed_counted_object(bytes, Duration::from_millis(5)).await;
    object.source = "https://example.test/run.mcap".to_string();
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 1,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let objects = exec.indexed_aggregate_objects().unwrap();
    assert_eq!(message_index_read_concurrency(&objects), 16);
    store.reset_concurrency();
    store.range_requests.store(0, Ordering::Relaxed);

    let rows = exact_message_index_aggregate(objects, filter, topic_count_spec())
        .await
        .unwrap()
        .unwrap();

    assert_eq!(rows[0].aggregates, [ScalarValue::Int64(Some(39))]);
    let max_in_flight = store.max_ranges_in_flight.load(Ordering::Relaxed);
    assert!(max_in_flight > 1);
    assert!(
        max_in_flight <= 16,
        "remote index reads exceeded the per-query cap: {max_in_flight}"
    );
}

#[tokio::test]
async fn missing_message_indexes_decline_to_the_row_scan_without_extra_io() {
    let bytes = fixture(
        WriteOptions::new()
            .chunk_size(Some(48))
            .emit_message_indexes(false),
    );
    let (object, store) = counted_object(bytes).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    let objects = exec.indexed_aggregate_objects().unwrap();
    store.bytes_read.store(0, Ordering::Relaxed);
    store.range_requests.store(0, Ordering::Relaxed);

    assert_eq!(
        exact_message_index_aggregate(objects, filter, topic_count_spec())
            .await
            .unwrap(),
        None
    );
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn time_filtered_aggregate_plan_uses_indexes_and_falls_back_safely() {
    let mut indexed_bytes = 0;
    for emit_indexes in [true, false] {
        let bytes = fixture(
            WriteOptions::new()
                .chunk_size(Some(48))
                .emit_message_indexes(emit_indexes),
        );
        let (object, store) = counted_object(bytes).await;
        let schema = projected(&["topic"]);
        let filter = McapFilter {
            start: 150,
            end: 211,
            ..Default::default()
        };
        let work = prepare_object(object, &schema, &filter).await.unwrap();
        let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
        let plan = topic_count_plan(scan, schema);
        let optimized = McapSummaryAggregateRule::new()
            .optimize(plan, &ConfigOptions::new())
            .unwrap();
        assert_eq!(
            optimized
                .downcast_ref::<McapMessageIndexAggregateExec>()
                .is_some(),
            emit_indexes,
            "a known-missing optional index should retain the row plan directly"
        );
        store.bytes_read.store(0, Ordering::Relaxed);
        store.range_requests.store(0, Ordering::Relaxed);

        let batches =
            datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
                .await
                .unwrap();
        let mut rows = batches
            .iter()
            .flat_map(|batch| {
                let topics = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                let counts = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                (0..batch.num_rows())
                    .map(|row| (topics.value(row).to_string(), counts.value(row)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(
            rows,
            vec![
                ("/camera/front/compressed".to_string(), 1),
                ("/imu".to_string(), 1),
            ]
        );
        let bytes_read = store.bytes_read.load(Ordering::Relaxed);
        if emit_indexes {
            assert!(bytes_read < 1024);
            indexed_bytes = bytes_read;
        } else {
            assert!(
                bytes_read > indexed_bytes,
                "the retained row-scan aggregate should read more than the Message Index path"
            );
        }
    }
}

#[tokio::test]
async fn malformed_message_index_streams_the_retained_row_aggregate() {
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let scan = malformed_index_scan(schema.clone(), filter).await;
    let plan = final_partitioned_topic_count_plan(scan, schema, 4);
    let optimized = McapSummaryAggregateRule::new()
        .optimize(plan, &ConfigOptions::new())
        .unwrap();
    let repartition = optimized
        .downcast_ref::<RepartitionExec>()
        .unwrap_or_else(|| panic!("expected distribution-preserving repartition: {optimized:?}"));
    assert!(matches!(
        repartition.properties().output_partitioning(),
        Partitioning::Hash(_, 4)
    ));
    let indexed = repartition
        .input()
        .downcast_ref::<McapMessageIndexAggregateExec>()
        .unwrap();
    assert_eq!(
        indexed
            .fallback
            .properties()
            .output_partitioning()
            .partition_count(),
        1
    );
    assert!(matches!(
        indexed.required_input_distribution().as_slice(),
        [Distribution::SinglePartition]
    ));

    // Child-rewriting optimizer rules must not be able to replace the coalesced fallback with
    // a multipartition plan unnoticed. The declared contract makes DataFusion's native final
    // sanity pass reject that invalid shape.
    let coalesced = indexed
        .fallback
        .downcast_ref::<CoalescePartitionsExec>()
        .unwrap();
    let invalid = Arc::clone(repartition.input())
        .with_new_children(vec![Arc::clone(coalesced.input())])
        .unwrap();
    let error = datafusion::physical_optimizer::sanity_checker::SanityCheckPlan::new()
        .optimize(invalid, &ConfigOptions::new())
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("does not satisfy distribution requirements"));

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let topics = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            (0..batch.num_rows())
                .map(|row| (topics.value(row).to_string(), counts.value(row)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        vec![
            ("/camera/front/compressed".to_string(), 1),
            ("/imu".to_string(), 1),
        ]
    );
}

#[tokio::test]
async fn malformed_message_index_coalesces_single_partitioned_fallback() {
    let schema = projected(&["topic"]);
    let filter = McapFilter {
        start: 150,
        end: 211,
        ..Default::default()
    };
    let scan = malformed_index_scan(schema.clone(), filter).await;
    let plan = single_partitioned_topic_count_plan(scan, schema, 4);
    let optimized = McapSummaryAggregateRule::new()
        .optimize(plan, &ConfigOptions::new())
        .unwrap();
    assert!(matches!(
        optimized.properties().output_partitioning(),
        Partitioning::Hash(_, 4)
    ));

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let topics = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            (0..batch.num_rows())
                .map(|row| (topics.value(row).to_string(), counts.value(row)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        vec![
            ("/camera/front/compressed".to_string(), 1),
            ("/imu".to_string(), 1),
        ]
    );
}

#[tokio::test]
async fn summary_aggregate_preserves_final_partitioned_distribution() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 4, 1));
    let plan = final_partitioned_topic_count_plan(scan, schema, 4);
    let optimized = McapSummaryAggregateRule::new()
        .optimize(plan, &ConfigOptions::new())
        .unwrap();

    let repartition = optimized
        .downcast_ref::<RepartitionExec>()
        .unwrap_or_else(|| panic!("expected distribution-preserving repartition: {optimized:?}"));
    assert!(matches!(
        repartition.properties().output_partitioning(),
        Partitioning::Hash(_, 4)
    ));
    assert!(repartition
        .input()
        .downcast_ref::<McapSummaryAggregateExec>()
        .is_some());

    let batches = datafusion::physical_plan::collect(optimized, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let topics = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            (0..batch.num_rows())
                .map(|row| (topics.value(row).to_string(), counts.value(row)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        vec![
            ("/camera/front/compressed".to_string(), 2),
            ("/imu".to_string(), 2),
        ]
    );
}

#[tokio::test]
async fn summary_aggregate_rule_replaces_partial_and_final_aggregates() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 4, 1));
    let group_by = datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(vec![(
        col("topic", &schema).unwrap(),
        "topic".to_string(),
    )]);
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
            .schema(schema.clone())
            .alias("COUNT(1)")
            .build()
            .unwrap(),
    );
    let aggregate = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by.clone(),
            vec![count.clone()],
            vec![None],
            scan,
            schema,
        )
        .unwrap(),
    );

    let optimized = McapSummaryAggregateRule::new()
        .optimize(aggregate, &ConfigOptions::new())
        .unwrap();
    let metadata = optimized
        .downcast_ref::<McapSummaryAggregateExec>()
        .unwrap();
    assert_eq!(metadata.batch.num_rows(), 2);
    assert_eq!(
        metadata
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some("/camera/front/compressed"), Some("/imu")]
    );
    assert_eq!(
        metadata
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[2, 2]
    );
    assert!(metadata
        .try_with_schema(Arc::new(Schema::new(vec![Field::new(
            "incompatible",
            DataType::Int64,
            false,
        )])))
        .is_none());
    datafusion::physical_plan::collect(Arc::clone(&optimized), Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(optimized.metrics().unwrap().output_rows(), Some(2));

    let final_aggregate = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Final,
            group_by.as_final(),
            vec![count],
            vec![None],
            optimized,
            projected(&["topic"]),
        )
        .unwrap(),
    );
    let optimized = McapSummaryAggregateRule::new()
        .optimize(final_aggregate, &ConfigOptions::new())
        .unwrap();
    assert!(optimized
        .downcast_ref::<McapSummaryAggregateExec>()
        .is_some());
}

#[tokio::test]
async fn summary_aggregate_rule_looks_through_input_repartition() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["topic"]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan: Arc<dyn ExecutionPlan> =
        Arc::new(McapExec::new(schema.clone(), work, filter, None, 1, 1));
    let repartition: Arc<dyn ExecutionPlan> =
        Arc::new(RepartitionExec::try_new(scan, Partitioning::RoundRobinBatch(4)).unwrap());
    let group_by = datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(vec![(
        col("topic", &schema).unwrap(),
        "topic".to_string(),
    )]);
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
            .schema(schema.clone())
            .alias("COUNT(1)")
            .build()
            .unwrap(),
    );
    let aggregate = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            vec![count],
            vec![None],
            repartition,
            schema,
        )
        .unwrap(),
    );

    let optimized = McapSummaryAggregateRule::new()
        .optimize(aggregate, &ConfigOptions::new())
        .unwrap();

    let repartition = optimized.downcast_ref::<RepartitionExec>().unwrap();
    assert!(matches!(
        repartition.properties().output_partitioning(),
        Partitioning::RoundRobinBatch(4)
    ));
    assert!(repartition
        .input()
        .downcast_ref::<McapSummaryAggregateExec>()
        .is_some());
}

#[tokio::test]
async fn summary_aggregate_rule_does_not_look_through_a_fetching_coalesce() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["topic"]);
    let work = prepare_object(object, &schema, &McapFilter::default())
        .await
        .unwrap();
    let scan: Arc<dyn ExecutionPlan> = Arc::new(McapExec::new(
        schema.clone(),
        work,
        McapFilter::default(),
        None,
        1,
        1,
    ));
    let coalesce: Arc<dyn ExecutionPlan> =
        Arc::new(CoalescePartitionsExec::new(scan).with_fetch(Some(1)));
    let group_by = GroupBy::new_single(topic_groups(&schema));
    let aggregate: Arc<dyn ExecutionPlan> = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            vec![count_star_expr(&schema)],
            vec![None],
            coalesce,
            schema,
        )
        .unwrap(),
    );

    let optimized = McapSummaryAggregateRule::new()
        .optimize(aggregate, &ConfigOptions::new())
        .unwrap();

    assert!(!plan_contains::<McapSummaryAggregateExec>(&optimized));
    let aggregate = optimized.downcast_ref::<AggregateExec>().unwrap();
    let coalesce = aggregate
        .input
        .downcast_ref::<CoalescePartitionsExec>()
        .unwrap();
    assert_eq!(coalesce.fetch(), Some(1));
}

#[tokio::test]
async fn summary_aggregate_rule_optimizes_distinct_and_channel_dimensions() {
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&[
        "profile",
        "library",
        "topic",
        "channel_id",
        "message_encoding",
    ]);
    let filter = McapFilter::default();
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let scan = Arc::new(McapExec::new(schema.clone(), work, filter, None, 4, 1));
    let group_by = datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(vec![
        (col("profile", &schema).unwrap(), "profile".to_string()),
        (col("library", &schema).unwrap(), "library".to_string()),
        (col("topic", &schema).unwrap(), "topic".to_string()),
        (
            col("channel_id", &schema).unwrap(),
            "channel_id".to_string(),
        ),
        (
            col("message_encoding", &schema).unwrap(),
            "message_encoding".to_string(),
        ),
    ]);
    let aggregate = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            vec![],
            vec![],
            scan,
            schema,
        )
        .unwrap(),
    );

    let optimized = McapSummaryAggregateRule::new()
        .optimize(aggregate, &ConfigOptions::new())
        .unwrap();
    let metadata = optimized
        .downcast_ref::<McapSummaryAggregateExec>()
        .unwrap();
    assert_eq!(metadata.batch.num_rows(), 2);
    assert_eq!(
        metadata
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some("ros2"), Some("ros2")]
    );
    assert_eq!(
        metadata
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some("chowder-test"), Some("chowder-test")]
    );
    assert_eq!(
        metadata
            .batch
            .column(2)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some("/camera/front/compressed"), Some("/imu")]
    );
    assert_eq!(
        metadata
            .batch
            .column(3)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .unwrap()
            .values(),
        &[1, 2]
    );
    assert_eq!(
        metadata
            .batch
            .column(4)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some("cdr"), Some("json")]
    );
}

#[tokio::test]
async fn summary_aggregate_optimization_declines_time_filters_and_linear_files() {
    let indexed = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let schema = projected(&["topic"]);
    let time_filter = McapFilter {
        start: 150,
        ..Default::default()
    };
    let work = prepare_object(indexed, &schema, &time_filter)
        .await
        .unwrap();
    let indexed_exec = McapExec::new(schema.clone(), work, time_filter, None, 1, 1);
    assert_eq!(
        indexed_exec.exact_summary_aggregate(&topic_count_spec()),
        None
    );

    let linear = object(fixture(
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    ))
    .await;
    let filter = McapFilter::default();
    let work = prepare_object(linear, &schema, &filter).await.unwrap();
    let linear_exec = McapExec::new(schema, work, filter, None, 1, 1);
    assert_eq!(
        linear_exec.exact_summary_aggregate(&topic_count_spec()),
        None
    );
}

#[tokio::test]
async fn summary_count_uses_zero_column_batch() {
    let batches = scan(
        fixture(WriteOptions::new()),
        Arc::new(Schema::empty()),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_columns(), 0);
    assert_eq!(batches[0].num_rows(), 4);
}

#[tokio::test]
async fn linear_fallback_and_lz4_files_are_supported() {
    let schema = projected(&["topic", "data"]);
    let indexless = fixture(
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    );
    let batches = scan(indexless, schema.clone(), McapFilter::default(), None, 1024)
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 4);

    let indexes_without_summary_channels = fixture(
        WriteOptions::new()
            .repeat_channels(false)
            .repeat_schemas(false),
    );
    let batches = scan(
        indexes_without_summary_channels,
        schema.clone(),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    assert_eq!(batches[0].num_rows(), 4);

    // Summary Schema and Channel groups are independently optional. A repeated schema-backed
    // Channel without its Schema makes SummaryReader report UnknownSchema; the valid data
    // section must still be readable through the linear fallback.
    let indexes_with_channels_without_summary_schemas =
        fixture(WriteOptions::new().repeat_schemas(false));
    let batches = scan(
        indexes_with_channels_without_summary_schemas,
        schema.clone(),
        McapFilter::default(),
        None,
        1024,
    )
    .await
    .unwrap();
    assert_eq!(batches[0].num_rows(), 4);

    let lz4 = fixture(
        WriteOptions::new()
            .compression(Some(Compression::Lz4))
            .chunk_size(Some(48)),
    );
    let batches = scan(lz4, schema, McapFilter::default(), None, 1024)
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 4);
}

#[tokio::test]
async fn remote_linear_scan_grows_read_ahead_but_keeps_limited_query_small() {
    let (mut object, store) = counted_object(large_linear_fixture()).await;
    object.source = "https://example.test/linear.mcap".to_string();
    let schema = projected(&["sequence"]);
    let (tx, mut rx) = tokio::sync::mpsc::channel(2);

    let emitted = scan_prepared_work(
        McapWork::Linear {
            object,
            file_metadata: None,
        },
        schema,
        McapFilter::default(),
        None,
        None,
        1024,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();

    assert_eq!(emitted.emitted, 100);
    assert_eq!(batch.num_rows(), 100);
    assert!(
        store.range_requests.load(Ordering::Relaxed) <= 10,
        "adaptive read-ahead should scan 6.5 MiB in a small number of serial ranges"
    );

    let bytes = fixture(
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    );
    let (mut object, store) = counted_object(bytes).await;
    object.source = "https://example.test/limited.mcap".to_string();
    let schema = projected(&["sequence"]);
    let (tx, mut rx) = tokio::sync::mpsc::channel(2);
    let emitted = scan_prepared_work(
        McapWork::Linear {
            object,
            file_metadata: None,
        },
        schema,
        McapFilter::default(),
        None,
        Some(1),
        1024,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let batch = rx.recv().await.unwrap().unwrap();

    assert_eq!(emitted.emitted, 1);
    assert_eq!(batch.num_rows(), 1);
    assert!(store.bytes_read.load(Ordering::Relaxed) <= 64 * 1024);
    assert_eq!(store.range_requests.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn message_header_filters_run_before_row_materialization_on_both_paths() {
    let mut filter = McapFilter::default();
    filter.apply_comparison("sequence", Operator::Gt, &ScalarValue::UInt32(Some(1)));
    filter.apply_comparison(
        "publish_time_ns",
        Operator::Lt,
        &ScalarValue::UInt64(Some(210)),
    );
    assert!(filter.has_nonindexed_message_constraints());

    let schema = projected(&["topic"]);
    let object = object(fixture(WriteOptions::new().chunk_size(Some(48)))).await;
    let work = prepare_object(object, &schema, &filter).await.unwrap();
    let exec = McapExec::new(schema, work, filter.clone(), None, 1, 1);
    assert_eq!(exec.exact_summary_aggregate(&topic_count_spec()), None);
    assert!(exec.indexed_aggregate_objects().is_none());

    for options in [
        WriteOptions::new().chunk_size(Some(48)),
        WriteOptions::new()
            .use_chunks(false)
            .emit_summary_records(false)
            .emit_summary_offsets(false),
    ] {
        let batches = scan(
            fixture(options),
            projected(&["sequence"]),
            filter.clone(),
            None,
            1024,
        )
        .await
        .unwrap();
        let sequences = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        assert_eq!(sequences, [2, 3]);
    }
}

#[tokio::test]
async fn header_filters_prune_files_and_preserve_metadata_counts() {
    let bytes = fixture(WriteOptions::new().chunk_size(Some(48)));
    for (profile, expected_count) in [("ros2", 4_u64), ("other", 0)] {
        let (object, store) = counted_object(bytes.clone()).await;
        let mut filter = McapFilter::default();
        filter.apply_comparison(
            "profile",
            Operator::Eq,
            &ScalarValue::Utf8(Some(profile.to_string())),
        );
        let work = prepare_object(object, &Arc::new(Schema::empty()), &filter)
            .await
            .unwrap();
        if expected_count == 0 {
            assert!(work.is_empty());
        } else {
            assert!(matches!(
                work.as_slice(),
                [McapWork::Metadata { count, .. }] if *count == expected_count
            ));
        }
        assert!(!store.full_read.load(Ordering::Relaxed));
    }
}

#[test]
fn header_and_message_header_predicates_are_exact_pushdowns() {
    let expressions = [
        datafusion::logical_expr::col("profile").eq(datafusion::logical_expr::lit("ros2")),
        datafusion::logical_expr::col("library").eq(datafusion::logical_expr::lit("chowder-test")),
        datafusion::logical_expr::col("sequence").gt(datafusion::logical_expr::lit(2_u32)),
        datafusion::logical_expr::col("publish_time_ns").lt(datafusion::logical_expr::lit(210_u64)),
    ];
    assert!(expressions.iter().all(is_pushable_filter));
}

#[test]
fn object_store_cache_identity_is_stable_and_generation_scoped() {
    let first: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let first_id = mcap_store_id(&first);
    assert_eq!(mcap_store_id(&first), first_id);
    assert_eq!(mcap_store_id(&Arc::clone(&first)), first_id);

    let second: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    assert_ne!(mcap_store_id(&second), first_id);
}

#[test]
fn metadata_cache_requires_a_strong_object_identity() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut object = McapObject {
        source: "memory://fixture.mcap".to_string(),
        store,
        object_meta: ObjectMeta {
            location: ObjectPath::from("fixture.mcap"),
            last_modified: std::time::SystemTime::now().into(),
            size: 128,
            e_tag: None,
            version: None,
        },
    };

    assert!(object.summary_cache_key().is_none());
    object.object_meta.e_tag = Some("W/\"weak\"".to_string());
    assert!(object.summary_cache_key().is_none());
    object.object_meta.e_tag = Some("\"strong\"".to_string());
    assert!(object.summary_cache_key().is_some());
}

#[tokio::test]
async fn large_payload_batches_are_bounded_by_projected_bytes() {
    let schema = projected(&["data"]);
    let channel = Channel {
        id: 1,
        topic: "/camera".to_string(),
        schema: None,
        message_encoding: "binary".to_string(),
        metadata: BTreeMap::new(),
    };
    let payload = vec![7; 1024 * 1024];
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(schema, 8192, None, &tx).unwrap();
    for sequence in 0..10 {
        let message = MessageHeader {
            channel_id: channel.id,
            sequence,
            log_time: u64::from(sequence),
            publish_time: u64::from(sequence),
        };
        assert!(sink
            .append(McapRow {
                source: "memory://camera.mcap",
                profile: "",
                library: "",
                file_metadata: None,
                channel: &channel,
                message: &message,
                data: &payload,
                data_view: None,
            })
            .await
            .unwrap());
    }
    sink.finish().await.unwrap();
    drop(sink);
    drop(tx);

    let mut batches = Vec::new();
    while let Some(batch) = rx.recv().await {
        batches.push(batch.unwrap());
    }
    assert!(batches.len() > 1);
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 10);
    for batch in batches {
        let data = batch
            .column(0)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        let payload_bytes = data.iter().flatten().map(<[u8]>::len).sum::<usize>();
        assert!(payload_bytes <= MCAP_BATCH_BYTE_TARGET);
    }
}

#[tokio::test]
async fn decoded_payload_batches_are_bounded_by_projected_bytes() {
    let schema = Arc::new(McapSchema {
        id: 1,
        name: "foxglove.CompressedVideo".to_string(),
        encoding: "protobuf".to_string(),
        data: std::borrow::Cow::Owned(compressed_video_descriptor_set()),
    });
    let channel = Channel {
        id: 1,
        topic: "/camera".to_string(),
        schema: Some(schema),
        message_encoding: "protobuf".to_string(),
        metadata: BTreeMap::new(),
    };
    let encoded = CompressedVideoFixture {
        frame_id: String::new(),
        data: vec![7; 1024 * 1024],
        format: "h264".to_string(),
        sample_count: 0,
        temperature: 0.0,
    }
    .encode_to_vec();

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["payload"]), 8192, None, &tx).unwrap();
    for sequence in 0..10 {
        let message = MessageHeader {
            channel_id: channel.id,
            sequence,
            log_time: u64::from(sequence),
            publish_time: u64::from(sequence),
        };
        assert!(sink
            .append(McapRow {
                source: "memory://camera.mcap",
                profile: "",
                library: "",
                file_metadata: None,
                channel: &channel,
                message: &message,
                data: &encoded,
                data_view: None,
            })
            .await
            .unwrap());
    }
    sink.finish().await.unwrap();
    drop(sink);
    drop(tx);

    let mut batches = Vec::new();
    while let Some(batch) = rx.recv().await {
        batches.push(batch.unwrap());
    }
    assert!(batches.len() > 1);
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 10);
    for batch in batches {
        let payload = batch
            .column(0)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        let payload_bytes = payload.iter().flatten().map(<[u8]>::len).sum::<usize>();
        assert!(payload_bytes <= MCAP_BATCH_BYTE_TARGET);
    }
}

#[test]
fn timestamp_filter_preserves_nullable_arrow_semantics() {
    let channel = Channel {
        id: 1,
        topic: "/camera".to_string(),
        schema: None,
        message_encoding: "cdr".to_string(),
        metadata: BTreeMap::new(),
    };
    let message = MessageHeader {
        channel_id: 1,
        sequence: 1,
        log_time: i64::MAX as u64 + 1,
        publish_time: 0,
    };
    let mut timestamp = McapFilter::default();
    timestamp.apply_comparison(
        "log_time",
        Operator::GtEq,
        &ScalarValue::TimestampNanosecond(Some(0), Some("UTC".into())),
    );
    assert!(!timestamp.matches(None, &channel, &message));

    let mut raw = McapFilter::default();
    raw.apply_comparison(
        "log_time_ns",
        Operator::GtEq,
        &ScalarValue::UInt64(Some(i64::MAX as u64 + 1)),
    );
    assert!(raw.matches(None, &channel, &message));

    let message = MessageHeader {
        publish_time: i64::MAX as u64 + 1,
        ..message
    };
    let mut timestamp = McapFilter::default();
    timestamp.apply_comparison(
        "publish_time",
        Operator::GtEq,
        &ScalarValue::TimestampNanosecond(Some(0), Some("UTC".into())),
    );
    assert!(!timestamp.matches(None, &channel, &message));

    let mut raw = McapFilter::default();
    raw.apply_comparison(
        "publish_time_ns",
        Operator::GtEq,
        &ScalarValue::UInt64(Some(i64::MAX as u64 + 1)),
    );
    assert!(raw.matches(None, &channel, &message));
}

#[tokio::test]
async fn summary_crc_is_validated_and_channel_completeness_is_proven() {
    let original = fixture(WriteOptions::new());
    let mut summary = read_summary(&object(original.clone()).await)
        .await
        .unwrap()
        .unwrap();
    assert!(summary_channels_complete(&summary));
    let channel_id = *summary.channels.keys().next().unwrap();
    summary.channels.remove(&channel_id);
    assert!(!summary_channels_complete(&summary));

    let mut corrupt = original;
    let schema_data = b"uint8[] data";
    let offset = corrupt
        .windows(schema_data.len())
        .rposition(|window| window == schema_data)
        .expect("summary repeats schema data");
    corrupt[offset] ^= 1;
    let error = read_summary(&object(corrupt).await).await.unwrap_err();
    assert!(error.to_string().contains("summary CRC mismatch"));
}

#[tokio::test]
async fn leading_magic_is_validated_for_projected_and_metadata_scans() {
    let mut corrupt = fixture(WriteOptions::new().chunk_size(Some(48)));
    corrupt[0] ^= 1;

    for schema in [projected(&["sequence"]), Arc::new(Schema::empty())] {
        let error = scan(corrupt.clone(), schema, McapFilter::default(), None, 1024)
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("invalid leading magic"), "{message}");
        assert!(message.contains("fixture.mcap"), "{message}");
    }
}

#[tokio::test]
async fn invalid_summary_seek_includes_the_source() {
    const FOOTER_WITH_MAGIC_LEN: usize = 37;
    let mut corrupt = fixture(WriteOptions::new());
    let summary_start = corrupt.len() - FOOTER_WITH_MAGIC_LEN + 9;
    corrupt[summary_start..summary_start + 8].copy_from_slice(&u64::MAX.to_le_bytes());

    let error = read_summary(&object(corrupt).await).await.unwrap_err();
    let message = error.to_string();
    assert!(message.contains("invalid seek"), "{message}");
    assert!(message.contains("memory://fixture.mcap"), "{message}");
}
#[test]
fn progress_settles_one_file_only_after_its_last_partition_piece() {
    let progress = McapProgressRun::new(
        3,
        ["split.mcap", "split.mcap", "whole.mcap"].into_iter(),
        None,
    );

    progress.activate();
    // Three listed sources but only two appear in work: the predicate-pruned file settles at
    // activation. The split file must not settle when just its first chunk group completes.
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(progress.as_ref()),
        (1, 1, 0, 3, 0)
    );
    progress.complete_work("split.mcap");
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(progress.as_ref()).1,
        1
    );
    progress.complete_work("split.mcap");
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(progress.as_ref()).1,
        2
    );
    progress.complete_work("whole.mcap");
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(progress.as_ref()),
        (1, 3, 0, 3, 0)
    );

    let limited = McapProgressRun::new(1, ["limited.mcap"].into_iter(), Some(2));
    limited.add_messages(1);
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(limited.as_ref()).4,
        0
    );
    limited.add_messages(1);
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(limited.as_ref()).4,
        1
    );
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(limited.reset().as_ref()),
        (0, 0, 0, 1, 0),
        "a re-execution must not inherit the previous run's LIMIT edge"
    );

    let disabled =
        McapProgressRun::new_enabled(2, ["first.mcap", "second.mcap"].into_iter(), Some(1), false);
    disabled.activate();
    disabled.add_messages(1);
    disabled.complete_work("first.mcap");
    disabled.settle_all();
    assert_eq!(
        crate::source_progress::SourceProgressRun::counts(disabled.as_ref()),
        (0, 0, 0, 2, 0),
        "disabled progress must not mutate execution-path counters"
    );
}

/// Telemetry rows on one schema-less channel, for the consumer-closure outcome tests.
fn closure_channel() -> Channel<'static> {
    Channel {
        id: 1,
        topic: "/telemetry".to_string(),
        schema: None,
        message_encoding: "binary".to_string(),
        metadata: BTreeMap::new(),
    }
}

async fn append_sequence(
    sink: &mut McapBatchSink<'_>,
    channel: &Channel<'_>,
    sequence: u32,
) -> bool {
    let message = MessageHeader {
        channel_id: channel.id,
        sequence,
        log_time: u64::from(sequence),
        publish_time: u64::from(sequence),
    };
    sink.append(McapRow {
        source: "memory://closure.mcap",
        profile: "",
        library: "",
        file_metadata: None,
        channel,
        message: &message,
        data: b"x",
        data_view: None,
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn a_consumer_closing_after_the_limit_was_delivered_is_not_an_interruption() {
    // The CI race: LIMIT 4 over exactly 4 messages. The fourth row meets the limit and is sent;
    // the satisfied consumer then closes before the scan finishes. The scan completed its work.
    let channel = closure_channel();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(4), &tx).unwrap();
    for sequence in 0..3 {
        assert!(append_sequence(&mut sink, &channel, sequence).await);
    }
    assert!(
        !append_sequence(&mut sink, &channel, 3).await,
        "the limit stops the scan"
    );
    assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 4);
    drop(rx);
    sink.finish().await.unwrap();
    assert!(!sink.interrupted());
    assert_eq!(sink.emitted(), 4);
}

#[tokio::test]
async fn a_consumer_closing_before_the_final_batch_interrupts_the_scan() {
    let channel = closure_channel();
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(4), &tx).unwrap();
    for sequence in 0..3 {
        assert!(append_sequence(&mut sink, &channel, sequence).await);
    }
    drop(rx);
    // The fourth row meets the limit; its batch cannot be delivered.
    assert!(!append_sequence(&mut sink, &channel, 3).await);
    sink.finish().await.unwrap();
    assert!(sink.interrupted());
}

#[tokio::test]
async fn a_consumer_closing_mid_scan_interrupts_it() {
    let channel = closure_channel();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 2, None, &tx).unwrap();
    assert!(append_sequence(&mut sink, &channel, 0).await);
    assert!(
        append_sequence(&mut sink, &channel, 1).await,
        "a full batch is delivered"
    );
    assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 2);
    drop(rx);
    // More input remains: the next continue-scanning check finds the consumer gone.
    assert!(!append_sequence(&mut sink, &channel, 2).await);
    sink.finish().await.unwrap();
    assert!(sink.interrupted());
}

fn settled_sources(progress: &McapProgressRun) -> u64 {
    crate::source_progress::SourceProgressRun::counts(progress).1
}

#[tokio::test]
async fn a_batch_that_meets_the_limit_settles_its_source_before_the_consumer_sees_it() {
    // The CI race: a consumer satisfied by the limit's batch closes the stream and takes the final
    // progress sample before the producer runs another statement, so settlement cannot follow it.
    let channel = closure_channel();
    let progress = McapProgressRun::new(1, ["memory://closure.mcap"].into_iter(), Some(4));
    let work = McapWorkSettlement::new(&progress, "memory://closure.mcap");
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(4), &tx)
        .unwrap()
        .with_settlement(Some(McapSettlementPoint {
            work: &work,
            at_input_end: false,
        }));
    for sequence in 0..3 {
        assert!(append_sequence(&mut sink, &channel, sequence).await);
    }
    assert_eq!(
        settled_sources(&progress),
        0,
        "buffered rows settle nothing"
    );
    assert!(!append_sequence(&mut sink, &channel, 3).await);
    assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 4);
    assert_eq!(settled_sources(&progress), 1, "observed with the batch");
    drop(rx);
    sink.finish().await.unwrap();
    assert!(!sink.interrupted());
    work.settle();
    assert_eq!(settled_sources(&progress), 1, "settlement is exactly once");
}

#[tokio::test]
async fn the_batch_at_input_end_settles_only_the_work_items_last_piece() {
    let channel = closure_channel();
    for (at_input_end, expected) in [(true, 1), (false, 0)] {
        let progress = McapProgressRun::new(1, ["memory://closure.mcap"].into_iter(), None);
        let work = McapWorkSettlement::new(&progress, "memory://closure.mcap");
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, None, &tx)
            .unwrap()
            .with_settlement(Some(McapSettlementPoint {
                work: &work,
                at_input_end,
            }));
        assert!(append_sequence(&mut sink, &channel, 0).await);
        assert!(append_sequence(&mut sink, &channel, 1).await);
        sink.finish().await.unwrap();
        assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 2);
        assert_eq!(
            settled_sources(&progress),
            expected,
            "at_input_end={at_input_end}"
        );
    }
}

#[tokio::test]
async fn a_final_batch_the_departed_consumer_refuses_settles_nothing() {
    let channel = closure_channel();
    let progress = McapProgressRun::new(1, ["memory://closure.mcap"].into_iter(), Some(4));
    let work = McapWorkSettlement::new(&progress, "memory://closure.mcap");
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(4), &tx)
        .unwrap()
        .with_settlement(Some(McapSettlementPoint {
            work: &work,
            at_input_end: true,
        }));
    for sequence in 0..3 {
        assert!(append_sequence(&mut sink, &channel, sequence).await);
    }
    drop(rx);
    assert!(!append_sequence(&mut sink, &channel, 3).await);
    sink.finish().await.unwrap();
    assert!(sink.interrupted());
    assert_eq!(settled_sources(&progress), 0);
}

fn pending_video_row(sequence: u32) -> PendingMcapRow {
    PendingMcapRow {
        row: OwnedMcapRow {
            source: "memory://closure.mcap".into(),
            profile: "".into(),
            library: "".into(),
            file_metadata: None,
            channel: Arc::new(closure_channel()),
            message: MessageHeader {
                channel_id: 1,
                sequence,
                log_time: u64::from(sequence),
                publish_time: u64::from(sequence),
            },
            data: OwnedMessageData::Bytes(Bytes::new()),
        },
        decoded: DecodedRow::default(),
        media: PendingMedia::Video(VideoKey {
            channel_id: 1,
            token: u64::from(sequence),
        }),
        retained_bytes: 0,
        retained_buffer: None,
    }
}

#[tokio::test]
async fn rows_pending_beyond_a_delivered_limit_are_not_an_interruption() {
    // Ordered media can still hold rows past the limit after the limit's rows were delivered;
    // the satisfied consumer closing before finish() must not read as an interruption.
    let channel = closure_channel();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(4), &tx).unwrap();
    for sequence in 0..3 {
        assert!(append_sequence(&mut sink, &channel, sequence).await);
    }
    assert!(!append_sequence(&mut sink, &channel, 3).await);
    assert_eq!(rx.recv().await.unwrap().unwrap().num_rows(), 4);
    sink.pending.push_back(pending_video_row(4));
    drop(rx);
    sink.finish().await.unwrap();
    assert!(!sink.interrupted());
    assert!(
        sink.pending.is_empty(),
        "rows beyond the limit are discarded"
    );
}

#[tokio::test]
async fn rows_pending_before_the_limit_is_met_are_an_interruption() {
    let channel = closure_channel();
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let mut sink = McapBatchSink::new(projected(&["sequence"]), 1024, Some(4), &tx).unwrap();
    for sequence in 0..2 {
        assert!(append_sequence(&mut sink, &channel, sequence).await);
    }
    sink.pending.push_back(pending_video_row(2));
    drop(rx);
    sink.finish().await.unwrap();
    assert!(sink.interrupted());
}
