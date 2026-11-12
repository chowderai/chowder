//! Projection-gated, row-local MCAP message decoding.
//!
//! This is deliberately below the public `read_mcap` table function but separate from container
//! I/O. The scan owns topic/time/chunk pruning and passes only surviving messages here. Every plan
//! is total over rows: unsupported or malformed encodings become nullable decoded outputs plus an
//! optional diagnostic while the parent scan retains the original bytes.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

use arrow::datatypes::Schema;
use base64::Engine as _;
use bytes::Bytes;
use mcap::{Channel, Schema as McapSchema};
use prost_reflect::{
    DescriptorPool, DynamicMessage, FieldDescriptor, Kind as ProtobufKind, MessageDescriptor,
};
use serde::Deserialize as _;

use super::{
    McapByteValue, McapRow, DECODED_COLUMN, DECODE_ERROR_COLUMN, PAYLOAD_COLUMN,
    PAYLOAD_TYPE_COLUMN,
};

mod ros;

use ros::{Ros1Plan, Ros2Plan, RosDecodeProjection};

#[derive(Clone, Copy, Default)]
struct DecodeProjection {
    decoded: bool,
    payload: bool,
    payload_type: bool,
    decode_error: bool,
}

impl DecodeProjection {
    fn from_schema(schema: &Schema) -> Self {
        Self {
            decoded: schema.field_with_name(DECODED_COLUMN).is_ok(),
            payload: schema.field_with_name(PAYLOAD_COLUMN).is_ok(),
            payload_type: schema.field_with_name(PAYLOAD_TYPE_COLUMN).is_ok(),
            decode_error: schema.field_with_name(DECODE_ERROR_COLUMN).is_ok(),
        }
    }

    fn with_media(self) -> Self {
        Self {
            payload: true,
            payload_type: true,
            decode_error: true,
            ..self
        }
    }

    fn any(self) -> bool {
        self.decoded || self.payload || self.payload_type || self.decode_error
    }
}

#[derive(Default)]
pub(super) struct DecodedRow {
    pub(super) decoded: Option<String>,
    pub(super) payload: Option<McapByteValue>,
    pub(super) payload_type: Option<String>,
    pub(super) decode_error: Option<Arc<str>>,
}

impl DecodedRow {
    fn error(projection: DecodeProjection, message: impl FnOnce() -> Arc<str>) -> Self {
        Self {
            decode_error: projection.decode_error.then(message),
            ..Self::default()
        }
    }
}

#[derive(Clone)]
enum DecoderPlan {
    Json { media_payload: bool },
    Protobuf(ProtobufPlan),
    Ros1(Ros1Plan),
    Ros2(Ros2Plan),
    Unsupported(Arc<str>),
}

#[derive(Clone)]
struct ProtobufPlan {
    message: MessageDescriptor,
    payload: Option<FieldDescriptor>,
    format: Option<FieldDescriptor>,
    encoding: Option<FieldDescriptor>,
}

/// The two top-level fields shared by the official Foxglove JSON media schemas. Borrowing avoids
/// copying the usually-large base64 string before decoding it; serde still validates and skips the
/// complete surrounding JSON object.
#[derive(serde::Deserialize)]
struct JsonMediaFields<'a> {
    #[serde(borrow)]
    data: Option<Cow<'a, str>>,
    #[serde(borrow)]
    format: Option<Cow<'a, str>>,
}

/// One cache per prepared MCAP file, shared by every chunk partition. Compilation happens while
/// holding the cold-path lock so two partitions encountering the same schema concurrently cannot
/// stampede descriptor construction. Each DecoderRegistry then caches the returned Arc by Channel,
/// keeping the per-row hot path lock-free.
#[derive(Default)]
pub(super) struct DecoderCache {
    protobuf_schemas: Mutex<HashMap<u16, Arc<DecoderPlan>>>,
    ros1_schemas: Mutex<HashMap<u16, Arc<DecoderPlan>>>,
    ros2_schemas: Mutex<HashMap<u16, Arc<DecoderPlan>>>,
}

impl DecoderCache {
    fn protobuf_plan(&self, schema: &McapSchema<'_>) -> Arc<DecoderPlan> {
        cached_schema_plan(&self.protobuf_schemas, schema.id, || {
            DecoderPlan::compile_protobuf_schema(schema)
        })
    }

    fn ros1_plan(&self, schema: &McapSchema<'_>) -> Arc<DecoderPlan> {
        cached_schema_plan(&self.ros1_schemas, schema.id, || {
            match Ros1Plan::compile(&schema.name, schema.data.as_ref()) {
                Ok(plan) => DecoderPlan::Ros1(plan),
                Err(error) => DecoderPlan::Unsupported(error.into()),
            }
        })
    }

    fn ros2_plan(&self, schema: &McapSchema<'_>) -> Arc<DecoderPlan> {
        cached_schema_plan(&self.ros2_schemas, schema.id, || {
            let compiled = match McapSchemaEncoding::parse(&schema.encoding) {
                McapSchemaEncoding::Ros2Msg => {
                    Ros2Plan::compile_msg(&schema.name, schema.data.as_ref())
                }
                McapSchemaEncoding::Ros2Idl => {
                    Ros2Plan::compile_idl(&schema.name, schema.data.as_ref())
                }
                _ => Err(format!(
                    "CDR message requires schema_encoding \"ros2msg\" or \"ros2idl\", got {:?}",
                    schema.encoding
                )),
            };
            match compiled {
                Ok(plan) => DecoderPlan::Ros2(plan),
                Err(error) => DecoderPlan::Unsupported(error.into()),
            }
        })
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.protobuf_schemas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    #[cfg(test)]
    fn ros1_len(&self) -> usize {
        self.ros1_schemas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    #[cfg(test)]
    fn ros2_len(&self) -> usize {
        self.ros2_schemas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

fn cached_schema_plan(
    cache: &Mutex<HashMap<u16, Arc<DecoderPlan>>>,
    schema_id: u16,
    compile: impl FnOnce() -> DecoderPlan,
) -> Arc<DecoderPlan> {
    let mut schemas = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(
        schemas
            .entry(schema_id)
            .or_insert_with(|| Arc::new(compile())),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum McapMessageEncoding {
    Json,
    Protobuf,
    Ros1,
    Cdr,
    Other,
}

impl McapMessageEncoding {
    pub(super) fn parse(value: &str) -> Self {
        if value.eq_ignore_ascii_case("json") {
            Self::Json
        } else if value.eq_ignore_ascii_case("protobuf") {
            Self::Protobuf
        } else if value.eq_ignore_ascii_case("ros1") {
            Self::Ros1
        } else if value.eq_ignore_ascii_case("cdr") {
            Self::Cdr
        } else {
            Self::Other
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum McapSchemaEncoding {
    Protobuf,
    JsonSchema,
    Ros1Msg,
    Ros2Msg,
    Ros2Idl,
    Other,
}

impl McapSchemaEncoding {
    pub(super) fn parse(value: &str) -> Self {
        if value.eq_ignore_ascii_case("protobuf") {
            Self::Protobuf
        } else if value.eq_ignore_ascii_case("jsonschema") {
            Self::JsonSchema
        } else if value.eq_ignore_ascii_case("ros1msg") {
            Self::Ros1Msg
        } else if value.eq_ignore_ascii_case("ros2msg") {
            Self::Ros2Msg
        } else if value.eq_ignore_ascii_case("ros2idl") {
            Self::Ros2Idl
        } else {
            Self::Other
        }
    }
}

impl ProtobufPlan {
    fn new(message: MessageDescriptor) -> Self {
        let bytes_field = |name| {
            message
                .get_field_by_name(name)
                .filter(|field| matches!(field.kind(), ProtobufKind::Bytes))
        };
        let string_field = |name| {
            message
                .get_field_by_name(name)
                .filter(|field| matches!(field.kind(), ProtobufKind::String))
        };
        Self {
            payload: bytes_field("data"),
            format: string_field("format"),
            encoding: string_field("encoding"),
            message,
        }
    }
}

impl DecoderPlan {
    fn compile_protobuf_schema(schema: &McapSchema<'_>) -> Self {
        let pool = match DescriptorPool::decode(schema.data.as_ref()) {
            Ok(pool) => pool,
            Err(error) => {
                return Self::Unsupported(
                    format!(
                        "invalid protobuf descriptor set for schema {:?}: {error}",
                        schema.name
                    )
                    .into(),
                );
            }
        };
        let name = schema.name.strip_prefix('.').unwrap_or(&schema.name);
        match pool.get_message_by_name(name) {
            Some(descriptor) => Self::Protobuf(ProtobufPlan::new(descriptor)),
            None => Self::Unsupported(
                format!(
                    "protobuf descriptor set does not define schema {:?}",
                    schema.name
                )
                .into(),
            ),
        }
    }
}

pub(super) struct DecoderRegistry {
    projection: DecodeProjection,
    channels: HashMap<u16, Arc<DecoderPlan>>,
    shared: Arc<DecoderCache>,
}

impl DecoderRegistry {
    #[cfg(test)]
    pub(super) fn new(schema: &Schema) -> Self {
        Self::with_cache(schema, Arc::new(DecoderCache::default()))
    }

    pub(super) fn with_cache(schema: &Schema, shared: Arc<DecoderCache>) -> Self {
        Self {
            projection: DecodeProjection::from_schema(schema),
            channels: HashMap::new(),
            shared,
        }
    }

    pub(super) fn is_projected(&self) -> bool {
        self.projection.any()
    }

    fn plan_for_channel(&mut self, channel: &Channel<'_>) -> Arc<DecoderPlan> {
        if let Some(plan) = self.channels.get(&channel.id) {
            return Arc::clone(plan);
        }
        let plan = match McapMessageEncoding::parse(&channel.message_encoding) {
            McapMessageEncoding::Json => Arc::new(DecoderPlan::Json {
                media_payload: super::media::is_json_media_channel(channel),
            }),
            McapMessageEncoding::Protobuf => self.plan_with_schema(
                channel,
                "protobuf",
                Some((McapSchemaEncoding::Protobuf, "protobuf")),
                |schema| self.shared.protobuf_plan(schema),
            ),
            McapMessageEncoding::Ros1 => self.plan_with_schema(
                channel,
                "ROS 1",
                Some((McapSchemaEncoding::Ros1Msg, "ros1msg")),
                |schema| self.shared.ros1_plan(schema),
            ),
            // CDR accepts both `ros2msg` and `ros2idl`; `ros2_plan` picks the grammar and reports
            // any other spelling while compiling.
            McapMessageEncoding::Cdr => {
                self.plan_with_schema(channel, "ROS 2 CDR", None, |schema| {
                    self.shared.ros2_plan(schema)
                })
            }
            McapMessageEncoding::Other => Arc::new(DecoderPlan::Unsupported(
                format!(
                    "unsupported message_encoding {:?}",
                    channel.message_encoding
                )
                .into(),
            )),
        };
        self.channels.insert(channel.id, Arc::clone(&plan));
        plan
    }

    /// Resolve the embedded MCAP schema a family decoder needs before compiling a plan.
    ///
    /// `required` names the single `schema_encoding` the MCAP spec pairs with this channel's
    /// `message_encoding`; families that accept more than one spelling pass `None` and report the
    /// mismatch while compiling. A missing or mismatched schema yields an `Unsupported` plan rather
    /// than an error, so the row is retained with a `decode_error`.
    fn plan_with_schema(
        &self,
        channel: &Channel<'_>,
        family: &str,
        required: Option<(McapSchemaEncoding, &str)>,
        compile: impl FnOnce(&McapSchema<'_>) -> Arc<DecoderPlan>,
    ) -> Arc<DecoderPlan> {
        let Some(schema) = channel.schema.as_deref() else {
            return Arc::new(DecoderPlan::Unsupported(
                format!("{family} message has no embedded MCAP schema").into(),
            ));
        };
        if let Some((encoding, spelling)) = required {
            if McapSchemaEncoding::parse(&schema.encoding) != encoding {
                return Arc::new(DecoderPlan::Unsupported(
                    format!(
                        "{family} message requires schema_encoding {spelling:?}, got {:?}",
                        schema.encoding
                    )
                    .into(),
                ));
            }
        }
        compile(schema)
    }

    pub(super) fn decode(&mut self, row: &McapRow<'_>) -> DecodedRow {
        self.decode_with_projection(row, self.projection)
    }

    pub(super) fn decode_for_media(&mut self, row: &McapRow<'_>) -> DecodedRow {
        self.decode_with_projection(row, self.projection.with_media())
    }

    pub(super) fn retain_output_projection(&self, decoded: &mut DecodedRow) {
        if !self.projection.payload {
            decoded.payload = None;
        }
        if !self.projection.payload_type {
            decoded.payload_type = None;
        }
        if !self.projection.decode_error {
            decoded.decode_error = None;
        }
    }

    fn decode_with_projection(
        &mut self,
        row: &McapRow<'_>,
        projection: DecodeProjection,
    ) -> DecodedRow {
        if !projection.any() {
            return DecodedRow::default();
        }
        let plan = self.plan_for_channel(row.channel);
        self.decode_plan(row, projection, plan.as_ref())
    }

    fn decode_plan(
        &self,
        row: &McapRow<'_>,
        projection: DecodeProjection,
        plan: &DecoderPlan,
    ) -> DecodedRow {
        match plan {
            DecoderPlan::Json { media_payload }
                if *media_payload
                    && (projection.payload
                        || projection.payload_type
                        || projection.decode_error) =>
            {
                self.decode_json_media(row.data, projection)
            }
            DecoderPlan::Json { .. } => self.decode_json(row.data, projection),
            DecoderPlan::Protobuf(plan) => self.decode_protobuf(row, plan, projection),
            DecoderPlan::Ros1(plan) => self.decode_ros(row, projection, |projection| {
                plan.decode(row.data, projection)
            }),
            DecoderPlan::Ros2(plan) => self.decode_ros(row, projection, |projection| {
                plan.decode(row.data, projection)
            }),
            DecoderPlan::Unsupported(error) => DecodedRow::error(projection, || Arc::clone(error)),
        }
    }

    fn decode_ros(
        &self,
        row: &McapRow<'_>,
        projection: DecodeProjection,
        decode: impl FnOnce(RosDecodeProjection) -> Result<ros::RosDecoded, String>,
    ) -> DecodedRow {
        let ros_projection = RosDecodeProjection {
            decoded: projection.decoded,
            payload: projection.payload,
            payload_type: projection.payload_type,
        };
        match decode(ros_projection) {
            Ok(decoded) => DecodedRow {
                decoded: decoded.decoded,
                payload: decoded.payload_range.map(McapByteValue::MessageSlice),
                payload_type: decoded.payload_type,
                decode_error: None,
            },
            Err(error) => DecodedRow::error(projection, || {
                format!(
                    "invalid {} message for channel {}: {error}",
                    row.channel.message_encoding, row.channel.id
                )
                .into()
            }),
        }
    }

    #[cfg(test)]
    pub(super) fn cached_channel_count(&self) -> usize {
        self.channels.len()
    }

    #[cfg(test)]
    pub(super) fn cached_protobuf_schema_count(&self) -> usize {
        self.shared.len()
    }

    #[cfg(test)]
    pub(super) fn cached_ros_schema_counts(&self) -> (usize, usize) {
        (self.shared.ros1_len(), self.shared.ros2_len())
    }

    fn decode_json(&self, data: &[u8], projection: DecodeProjection) -> DecodedRow {
        // JSON has no out-of-line byte scalar, so a payload-only projection can terminate without
        // parsing. Projecting decode_error still validates the message even if decoded is absent.
        if !projection.decoded && !projection.decode_error {
            return DecodedRow::default();
        }
        // Validate all UTF-8 before parsing: serde_json skips decoding ignored strings,
        // which could otherwise carry invalid bytes into compact_json. Keep malformed
        // encoding a row-local diagnostic.
        let text = match std::str::from_utf8(data) {
            Ok(text) => text,
            Err(error) => {
                return DecodedRow::error(projection, || {
                    format!("invalid JSON message: invalid UTF-8: {error}").into()
                });
            }
        };
        let mut deserializer = serde_json::Deserializer::from_str(text);
        if let Err(error) =
            serde::de::IgnoredAny::deserialize(&mut deserializer).and_then(|_| deserializer.end())
        {
            return DecodedRow::error(projection, || {
                format!("invalid JSON message: {error}").into()
            });
        }
        DecodedRow {
            decoded: projection.decoded.then(|| compact_json(text)),
            ..DecodedRow::default()
        }
    }

    fn decode_json_media(&self, data: &[u8], projection: DecodeProjection) -> DecodedRow {
        // The same non-redundant UTF-8 check `decode_json` explains, and needed more here: every
        // field outside `JsonMediaFields` is skipped, so serde decodes only `data` and `format`.
        let text = match std::str::from_utf8(data) {
            Ok(text) => text,
            Err(error) => {
                return DecodedRow::error(projection, || {
                    format!("invalid JSON media message: invalid UTF-8: {error}").into()
                });
            }
        };
        let fields = match serde_json::from_str::<JsonMediaFields<'_>>(text) {
            Ok(fields) => fields,
            Err(error) => {
                return DecodedRow::error(projection, || {
                    format!("invalid JSON media message: {error}").into()
                });
            }
        };
        let decoded = projection.decoded.then(|| compact_json(text));
        let Some(encoded) = fields.data else {
            return DecodedRow {
                decoded,
                decode_error: projection
                    .decode_error
                    .then(|| "JSON media message has no string data field".into()),
                ..DecodedRow::default()
            };
        };
        let payload = match decode_base64_media_payload(encoded.as_bytes(), projection.payload) {
            Ok(payload) => payload,
            Err(error) => {
                return DecodedRow {
                    decoded,
                    decode_error: projection.decode_error.then(|| {
                        format!("invalid base64 data in JSON media message: {error}").into()
                    }),
                    ..DecodedRow::default()
                };
            }
        };
        let payload_type = fields
            .format
            .filter(|format| !format.is_empty())
            .map(Cow::into_owned);
        DecodedRow {
            decoded,
            payload: payload.map(McapByteValue::Owned),
            payload_type: projection.payload_type.then_some(payload_type).flatten(),
            decode_error: None,
        }
    }

    fn decode_protobuf(
        &self,
        row: &McapRow<'_>,
        plan: &ProtobufPlan,
        projection: DecodeProjection,
    ) -> DecodedRow {
        let message = match DynamicMessage::decode(plan.message.clone(), row.data) {
            Ok(message) => message,
            Err(error) => {
                return DecodedRow::error(projection, || {
                    format!(
                        "invalid protobuf message for channel {}: {error}",
                        row.channel.id
                    )
                    .into()
                });
            }
        };

        let payload_value = (projection.decoded || projection.payload || projection.payload_type)
            .then_some(plan.payload.as_ref())
            .flatten()
            .and_then(|field| protobuf_bytes_field(&message, field));
        let payload = if projection.payload {
            payload_value.clone()
        } else {
            None
        };
        let payload_type = if projection.payload_type && payload_value.is_some() {
            plan.format
                .as_ref()
                .and_then(|field| protobuf_string_field(&message, field))
                .or_else(|| {
                    plan.encoding
                        .as_ref()
                        .and_then(|field| protobuf_string_field(&message, field))
                })
                .or_else(|| {
                    row.channel
                        .schema
                        .as_deref()
                        .map(|schema| schema.name.clone())
                })
        } else {
            None
        };
        let decoded = if projection.decoded {
            match protobuf_message_to_json(
                &message,
                plan.payload.as_ref().zip(payload_value.as_ref()),
            ) {
                Ok(json) => Some(json),
                Err(error) => {
                    return DecodedRow::error(projection, || {
                        format!("could not serialize decoded protobuf message: {error}").into()
                    });
                }
            }
        } else {
            None
        };

        DecodedRow {
            decoded,
            payload: payload.map(McapByteValue::Owned),
            payload_type,
            decode_error: None,
        }
    }
}

/// Validate a JSON media payload with bounded scratch space unless its decoded bytes are
/// projected. This preserves malformed-base64 diagnostics without materializing a potentially
/// large temporary `Vec` merely to return `payload_type` or `decode_error`.
fn decode_base64_media_payload(encoded: &[u8], materialize: bool) -> Result<Option<Bytes>, String> {
    if materialize {
        return base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map(Bytes::from)
            .map(Some)
            .map_err(|error| error.to_string());
    }

    let mut decoder = base64::read::DecoderReader::new(
        io::Cursor::new(encoded),
        &base64::engine::general_purpose::STANDARD,
    );
    io::copy(&mut decoder, &mut io::sink())
        .map(|_| None)
        .map_err(|error| error.to_string())
}

/// Compact an already-validated JSON message.
///
/// The `&str` parameter is the contract: callers must have validated the message's UTF-8 encoding
/// themselves, because a JSON parse alone does not establish it for fields the parser skips.
fn compact_json(data: &str) -> String {
    // The caller has validated the complete JSON value. Retaining characters instead of parsing
    // into a value tree preserves arbitrary-precision number lexemes and valid Unicode while
    // removing only JSON's four ASCII whitespace characters outside strings.
    let mut compact = data.to_owned();
    let mut in_string = false;
    let mut escaped = false;
    compact.retain(|character| {
        if in_string {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
            true
        } else if character == '"' {
            in_string = true;
            true
        } else {
            !matches!(character, ' ' | '\t' | '\n' | '\r')
        }
    });
    compact
}

fn protobuf_bytes_field(message: &DynamicMessage, field: &FieldDescriptor) -> Option<Bytes> {
    if field.supports_presence() && !message.has_field(field) {
        return None;
    }
    message.get_field(field).as_bytes().cloned()
}

fn protobuf_string_field(message: &DynamicMessage, field: &FieldDescriptor) -> Option<String> {
    let value = message.get_field(field);
    value
        .as_str()
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn protobuf_message_to_json(
    message: &DynamicMessage,
    payload: Option<(&FieldDescriptor, &Bytes)>,
) -> serde_json::Result<String> {
    let Some((field, bytes)) = payload else {
        // prost-reflect owns canonical ProtoJSON behavior, including well-known types, oneofs,
        // extensions, enum/null handling, 64-bit integers, and non-finite floats.
        return serde_json::to_string(message);
    };

    // Clear the ref-counted root payload before serializing so media bytes are never base64-copied.
    // prost-reflect emits a compact root object; append the one Chowder-specific marker to that
    // object without reparsing it into a second value tree.
    let mut without_payload = message.clone();
    without_payload.clear_field(field);
    let mut json = serde_json::to_string(&without_payload)?;
    if !json.starts_with('{') || !json.ends_with('}') {
        return Err(<serde_json::Error as serde::ser::Error>::custom(
            "protobuf message with a data field did not serialize as a JSON object",
        ));
    }
    let had_fields = json.len() > 2;
    json.pop();
    if had_fields {
        json.push(',');
    }
    json.push_str(&serde_json::to_string(field.json_name())?);
    json.push(':');
    json.push_str(&serde_json::to_string(&PayloadMarker {
        is_payload: true,
        byte_length: bytes.len(),
    })?);
    json.push('}');
    Ok(json)
}

#[derive(serde::Serialize)]
struct PayloadMarker {
    #[serde(rename = "$payload")]
    is_payload: bool,
    #[serde(rename = "byteLength")]
    byte_length: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_media_validation_materializes_only_when_requested() {
        let encoded = b"aGVsbG8=";

        assert_eq!(decode_base64_media_payload(encoded, false).unwrap(), None);
        assert_eq!(
            decode_base64_media_payload(encoded, true).unwrap(),
            Some(Bytes::from_static(b"hello"))
        );
        assert!(decode_base64_media_payload(b"not base64!", false).is_err());
    }

    #[test]
    fn invalid_utf8_json_is_a_row_local_error() {
        let registry = DecoderRegistry::new(&Schema::empty());
        let projection = DecodeProjection {
            decoded: true,
            payload: true,
            payload_type: true,
            decode_error: true,
        };

        let ordinary = registry.decode_json(b"{\"note\":\"caf\xff\"}", projection);
        assert!(ordinary.decoded.is_none());
        assert!(ordinary.payload.is_none());
        assert!(ordinary
            .decode_error
            .as_deref()
            .is_some_and(|error| error.contains("invalid JSON message: invalid UTF-8")));

        // `note` is not one of JsonMediaFields. Explicit whole-message UTF-8 validation must
        // still reject it instead of allowing serde's ignored-field path to reach compaction.
        let media = registry.decode_json_media(
            b"{\"data\":\"aGVsbG8=\",\"format\":\"jpeg\",\"note\":\"caf\xff\"}",
            projection,
        );
        assert!(media.decoded.is_none());
        assert!(media.payload.is_none());
        assert!(media
            .decode_error
            .as_deref()
            .is_some_and(|error| error.contains("invalid JSON media message: invalid UTF-8")));
    }

    #[test]
    fn compact_json_preserves_unicode_and_string_whitespace() {
        assert_eq!(
            compact_json("{ \"note\": \"café ☕\", \"values\": [ 1, 2 ] }"),
            "{\"note\":\"café ☕\",\"values\":[1,2]}"
        );
    }
}
