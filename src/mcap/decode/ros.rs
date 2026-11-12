//! Schema-cached ROS 1 and ROS 2 wire decoding for `read_mcap`.
//!
//! Chowder owns both the schema parsers and message readers below. Embedded schemas and wire data
//! are untrusted input: every parse is fallible, collection bounds are checked before iteration,
//! and payload-only projections do not materialize an intermediate object tree.

mod schema;

use std::collections::HashMap;
use std::ops::Range;

use serde::ser::SerializeMap as _;

use self::schema::{
    parse_ros1_schema, parse_ros2_idl_schema, parse_ros2_msg_schema, DataType, FieldCase,
    FieldInfo, MessagePath, Msg, PrimitiveType, ResolvedField, ResolvedSchema, ResolvedStruct,
    ResolvedType,
};

const MAX_NESTING_DEPTH: usize = 128;
const MAX_ITERATED_COLLECTION_ELEMENTS: usize = 1_000_000;

#[derive(Clone, Copy)]
pub(super) struct RosDecodeProjection {
    pub(super) decoded: bool,
    pub(super) payload: bool,
    pub(super) payload_type: bool,
}

impl RosDecodeProjection {
    fn materializes_root_field(self, name: &str) -> bool {
        self.decoded
            || (self.payload_type && matches!(name, "format" | "encoding"))
            || ((self.payload || self.payload_type) && name == "data")
    }
}

pub(super) struct RosDecoded {
    pub(super) decoded: Option<String>,
    pub(super) payload_range: Option<Range<usize>>,
    pub(super) payload_type: Option<String>,
}

#[derive(Clone)]
pub(super) struct Ros1Plan {
    root: Msg,
    dependencies: HashMap<MessagePath, Msg>,
    schema_name: String,
}

#[derive(Clone)]
pub(super) struct Ros2Plan {
    schema: ResolvedSchema,
    schema_name: String,
}

impl Ros1Plan {
    pub(super) fn compile(schema_name: &str, schema_data: &[u8]) -> Result<Self, String> {
        let (root, dependencies) = parse_ros1_schema(schema_name, schema_data)?;
        Ok(Self {
            root,
            dependencies,
            schema_name: schema_name.to_owned(),
        })
    }

    pub(super) fn decode(
        &self,
        data: &[u8],
        projection: RosDecodeProjection,
    ) -> Result<RosDecoded, String> {
        let mut cursor = Ros1Cursor::new(data);
        let root = cursor.decode_root(self, projection)?;
        cursor.finish()?;
        finish_decoded(root, projection, &self.schema_name)
    }
}

impl Ros2Plan {
    pub(super) fn compile_msg(schema_name: &str, schema_data: &[u8]) -> Result<Self, String> {
        let schema = parse_ros2_msg_schema(schema_name, schema_data)?;
        Ok(Self {
            schema,
            schema_name: schema_name.to_owned(),
        })
    }

    pub(super) fn compile_idl(schema_name: &str, schema_data: &[u8]) -> Result<Self, String> {
        let schema = parse_ros2_idl_schema(schema_name, schema_data)?;
        Ok(Self {
            schema,
            schema_name: schema_name.to_owned(),
        })
    }

    pub(super) fn decode(
        &self,
        data: &[u8],
        projection: RosDecodeProjection,
    ) -> Result<RosDecoded, String> {
        let (representation, body) = CdrRepresentation::parse(data)?;
        let root_name = &self.schema.root;
        let root = self
            .schema
            .structs
            .get(root_name)
            .ok_or_else(|| format!("unknown ROS 2 root struct {}", root_name.join("::")))?;
        if representation.version.is_xcdr2()
            && representation.delimited != root.extensibility.is_appendable()
        {
            return Err(format!(
                "XCDR2 encapsulation does not match the {} root type's {} extensibility",
                root_name.join("::"),
                root.extensibility.as_str(),
            ));
        }
        let mut cursor = CdrCursor::new(body, representation);
        let root = cursor.decode_root(&self.schema, root_name, projection)?;
        cursor.finish()?;
        // Ranges are relative to the CDR body. Account for the four-byte SerializedPayload header.
        let root = RootDecoded {
            payload_range: root
                .payload_range
                .map(|range| range.start + 4..range.end + 4),
            ..root
        };
        finish_decoded(root, projection, &self.schema_name)
    }
}

fn finish_decoded(
    root: RootDecoded,
    projection: RosDecodeProjection,
    schema_name: &str,
) -> Result<RosDecoded, String> {
    let has_payload = root.payload_range.is_some();
    let payload_type = (projection.payload_type && has_payload).then(|| {
        root.format
            .filter(|value| !value.is_empty())
            .or_else(|| root.encoding.filter(|value| !value.is_empty()))
            .unwrap_or_else(|| schema_name.to_owned())
    });
    let decoded = if projection.decoded {
        Some(
            serde_json::to_string(&RosValue::Object(root.fields))
                .map_err(|error| format!("could not serialize decoded ROS message: {error}"))?,
        )
    } else {
        None
    };
    Ok(RosDecoded {
        decoded,
        payload_range: projection.payload.then_some(root.payload_range).flatten(),
        payload_type,
    })
}

struct RootDecoded {
    fields: Vec<(String, RosValue)>,
    payload_range: Option<Range<usize>>,
    format: Option<String>,
    encoding: Option<String>,
}

impl RootDecoded {
    fn new(field_capacity: usize, decoded: bool) -> Self {
        Self {
            fields: if decoded {
                Vec::with_capacity(field_capacity)
            } else {
                Vec::new()
            },
            payload_range: None,
            format: None,
            encoding: None,
        }
    }

    fn push_field(&mut self, name: &str, value: Option<RosValue>, projection: RosDecodeProjection) {
        if matches!(name, "format" | "encoding") {
            let string = value
                .as_ref()
                .and_then(RosValue::as_string)
                .map(str::to_owned);
            if name == "format" {
                self.format = string;
            } else {
                self.encoding = string;
            }
        }
        if projection.decoded {
            self.fields
                .push((name.to_owned(), value.unwrap_or(RosValue::Null)));
        }
    }
}

#[derive(Debug)]
enum RosValue {
    Null,
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    String(String),
    Array(Vec<Self>),
    U8Array(Vec<u8>),
    Object(Vec<(String, Self)>),
    Payload(usize),
}

impl RosValue {
    fn as_string(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }
}

impl serde::Serialize for RosValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Null => serializer.serialize_none(),
            Self::Bool(value) => serializer.serialize_bool(*value),
            Self::I8(value) => serializer.serialize_i8(*value),
            Self::I16(value) => serializer.serialize_i16(*value),
            Self::I32(value) => serializer.serialize_i32(*value),
            Self::I64(value) => serializer.serialize_i64(*value),
            Self::U8(value) => serializer.serialize_u8(*value),
            Self::U16(value) => serializer.serialize_u16(*value),
            Self::U32(value) => serializer.serialize_u32(*value),
            Self::U64(value) => serializer.serialize_u64(*value),
            Self::F32(value) if value.is_finite() => serializer.serialize_f32(*value),
            Self::F64(value) if value.is_finite() => serializer.serialize_f64(*value),
            Self::F32(value) => {
                serializer.serialize_str(non_finite(value.is_nan(), value.is_sign_negative()))
            }
            Self::F64(value) => {
                serializer.serialize_str(non_finite(value.is_nan(), value.is_sign_negative()))
            }
            Self::String(value) => serializer.serialize_str(value),
            Self::Array(values) => values.serialize(serializer),
            Self::U8Array(values) => values.serialize(serializer),
            Self::Object(fields) => {
                let mut map = serializer.serialize_map(Some(fields.len()))?;
                for (name, value) in fields {
                    map.serialize_entry(name, value)?;
                }
                map.end()
            }
            Self::Payload(byte_length) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("$payload", &true)?;
                map.serialize_entry("byteLength", byte_length)?;
                map.end()
            }
        }
    }
}

fn non_finite(is_nan: bool, negative: bool) -> &'static str {
    if is_nan {
        "NaN"
    } else if negative {
        "-Infinity"
    } else {
        "Infinity"
    }
}

struct Ros1Cursor<'a> {
    input: &'a [u8],
    position: usize,
}

impl<'a> Ros1Cursor<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, position: 0 }
    }

    fn decode_root(
        &mut self,
        plan: &Ros1Plan,
        projection: RosDecodeProjection,
    ) -> Result<RootDecoded, String> {
        let mut output = RootDecoded::new(plan.root.fields().len(), projection.decoded);
        for field in plan.root.fields() {
            if matches!(field.case(), FieldCase::Const) {
                continue;
            }
            if field.name() == "data" && is_ros1_u8_collection(field) {
                let range = self.read_ros1_u8_collection(field)?;
                output.payload_range = Some(range.clone());
                if projection.decoded {
                    output.push_field(
                        field.name(),
                        Some(RosValue::Payload(range.len())),
                        projection,
                    );
                }
                continue;
            }
            let materialize = projection.materializes_root_field(field.name());
            let value = self.decode_ros1_field(plan, plan.root.path(), field, materialize, 0)?;
            output.push_field(field.name(), value, projection);
        }
        Ok(output)
    }

    fn decode_ros1_message(
        &mut self,
        plan: &Ros1Plan,
        message: &Msg,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        check_depth(depth)?;
        let mut fields = materialize.then(|| Vec::with_capacity(message.fields().len()));
        for field in message.fields() {
            if matches!(field.case(), FieldCase::Const) {
                continue;
            }
            let value = self.decode_ros1_field(plan, message.path(), field, materialize, depth)?;
            if let Some(fields) = &mut fields {
                fields.push((
                    field.name().to_owned(),
                    value.expect("materialized ROS field returns a value"),
                ));
            }
        }
        Ok(fields.map(RosValue::Object))
    }

    fn decode_ros1_field(
        &mut self,
        plan: &Ros1Plan,
        parent: &MessagePath,
        field: &FieldInfo,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        let count = match field.case() {
            FieldCase::Unit => None,
            FieldCase::Vector => Some(self.read_u32_le()? as usize),
            FieldCase::Array(count) => Some(*count),
            FieldCase::Const => return Ok(None),
        };
        if let Some(count) = count {
            if matches!(field.datatype(), DataType::U8) {
                check_byte_collection_len(count, self.remaining())?;
                let bytes = self.read_bytes(count)?;
                return Ok(materialize.then(|| RosValue::U8Array(bytes.to_vec())));
            }
            check_iterated_collection_len(count)?;
            let mut values = materialize.then(|| Vec::with_capacity(count.min(4096)));
            for _ in 0..count {
                let value = self.decode_ros1_scalar(
                    plan,
                    parent,
                    field.datatype(),
                    materialize,
                    depth + 1,
                )?;
                if let Some(values) = &mut values {
                    values.push(value.expect("materialized ROS scalar returns a value"));
                }
            }
            Ok(values.map(RosValue::Array))
        } else {
            self.decode_ros1_scalar(plan, parent, field.datatype(), materialize, depth + 1)
        }
    }

    fn decode_ros1_scalar(
        &mut self,
        plan: &Ros1Plan,
        parent: &MessagePath,
        datatype: &DataType,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        check_depth(depth)?;
        let value = match datatype {
            DataType::Bool => RosValue::Bool(self.read_u8()? != 0),
            DataType::I8 => RosValue::I8(self.read_u8()? as i8),
            DataType::I16 => RosValue::I16(i16::from_le_bytes(self.read_array()?)),
            DataType::I32 => RosValue::I32(i32::from_le_bytes(self.read_array()?)),
            DataType::I64 => RosValue::I64(i64::from_le_bytes(self.read_array()?)),
            DataType::U8 => RosValue::U8(self.read_u8()?),
            DataType::U16 => RosValue::U16(u16::from_le_bytes(self.read_array()?)),
            DataType::U32 => RosValue::U32(self.read_u32_le()?),
            DataType::U64 => RosValue::U64(u64::from_le_bytes(self.read_array()?)),
            DataType::F32 => RosValue::F32(f32::from_le_bytes(self.read_array()?)),
            DataType::F64 => RosValue::F64(f64::from_le_bytes(self.read_array()?)),
            DataType::String => {
                let length = self.read_u32_le()? as usize;
                let bytes = self.read_bytes(length)?;
                let value = std::str::from_utf8(bytes)
                    .map_err(|error| format!("invalid UTF-8 ROS 1 string: {error}"))?;
                if materialize {
                    RosValue::String(value.to_owned())
                } else {
                    RosValue::Null
                }
            }
            DataType::Time => {
                let sec = self.read_u32_le()?;
                let nsec = self.read_u32_le()?;
                if materialize {
                    RosValue::Object(vec![
                        ("sec".to_owned(), RosValue::U32(sec)),
                        ("nsec".to_owned(), RosValue::U32(nsec)),
                    ])
                } else {
                    RosValue::Null
                }
            }
            DataType::Duration => {
                let sec = i32::from_le_bytes(self.read_array()?);
                let nsec = i32::from_le_bytes(self.read_array()?);
                if materialize {
                    RosValue::Object(vec![
                        ("sec".to_owned(), RosValue::I32(sec)),
                        ("nsec".to_owned(), RosValue::I32(nsec)),
                    ])
                } else {
                    RosValue::Null
                }
            }
            DataType::LocalMessage(name) => {
                let path = parent.peer(name);
                let dependency = plan
                    .dependencies
                    .get(&path)
                    .ok_or_else(|| format!("ROS 1 schema is missing dependency {path:?}"))?;
                return self.decode_ros1_message(plan, dependency, materialize, depth);
            }
            DataType::GlobalMessage(path) => {
                let dependency = plan
                    .dependencies
                    .get(path)
                    .ok_or_else(|| format!("ROS 1 schema is missing dependency {path:?}"))?;
                return self.decode_ros1_message(plan, dependency, materialize, depth);
            }
        };
        Ok(materialize.then_some(value))
    }

    fn read_ros1_u8_collection(&mut self, field: &FieldInfo) -> Result<Range<usize>, String> {
        let length = match field.case() {
            FieldCase::Vector => self.read_u32_le()? as usize,
            FieldCase::Array(length) => *length,
            _ => return Err("payload field is not a ROS 1 byte collection".to_owned()),
        };
        check_byte_collection_len(length, self.remaining())?;
        let start = self.position;
        self.read_bytes(length)?;
        Ok(start..self.position)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.read_bytes(N)?
            .try_into()
            .map_err(|_| "internal ROS read length mismatch".to_owned())
    }

    fn read_bytes(&mut self, length: usize) -> Result<&'a [u8], String> {
        let end = self
            .position
            .checked_add(length)
            .filter(|end| *end <= self.input.len())
            .ok_or_else(|| {
                format!(
                    "unexpected end of ROS 1 message at byte {} while reading {length} bytes",
                    self.position
                )
            })?;
        let bytes = &self.input[self.position..end];
        self.position = end;
        Ok(bytes)
    }

    fn remaining(&self) -> usize {
        self.input.len() - self.position
    }

    fn finish(&self) -> Result<(), String> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(format!(
                "ROS 1 message has {} trailing bytes",
                self.remaining()
            ))
        }
    }
}

fn is_ros1_u8_collection(field: &FieldInfo) -> bool {
    matches!(field.datatype(), DataType::U8)
        && matches!(field.case(), FieldCase::Vector | FieldCase::Array(_))
}

#[derive(Clone, Copy)]
enum Endian {
    Big,
    Little,
}

#[derive(Clone, Copy)]
enum CdrVersion {
    Xcdr1,
    Xcdr2,
}

#[derive(Clone, Copy)]
struct CdrRepresentation {
    endian: Endian,
    version: CdrVersion,
    delimited: bool,
}

impl CdrRepresentation {
    fn parse(data: &[u8]) -> Result<(Self, &[u8]), String> {
        let header: [u8; 4] = data
            .get(..4)
            .ok_or_else(|| "ROS 2 message has an incomplete CDR encapsulation header".to_owned())?
            .try_into()
            .expect("four-byte slice");
        let identifier = u16::from_be_bytes([header[0], header[1]]);
        let representation = match identifier {
            0x0000 => Self {
                endian: Endian::Big,
                version: CdrVersion::Xcdr1,
                delimited: false,
            },
            0x0001 => Self {
                endian: Endian::Little,
                version: CdrVersion::Xcdr1,
                delimited: false,
            },
            0x0006 => Self {
                endian: Endian::Big,
                version: CdrVersion::Xcdr2,
                delimited: false,
            },
            0x0007 => Self {
                endian: Endian::Little,
                version: CdrVersion::Xcdr2,
                delimited: false,
            },
            0x0008 => Self {
                endian: Endian::Big,
                version: CdrVersion::Xcdr2,
                delimited: true,
            },
            0x0009 => Self {
                endian: Endian::Little,
                version: CdrVersion::Xcdr2,
                delimited: true,
            },
            0x0002 | 0x0003 => {
                return Err(format!(
                    "unsupported parameter-list XCDR1 representation 0x{identifier:04x}"
                ));
            }
            0x000a | 0x000b => {
                return Err(format!(
                    "unsupported parameter-list XCDR2 representation 0x{identifier:04x}"
                ));
            }
            _ => {
                return Err(format!(
                    "unsupported CDR representation identifier 0x{identifier:04x}"
                ));
            }
        };
        Ok((representation, &data[4..]))
    }
}

impl CdrVersion {
    fn is_xcdr2(self) -> bool {
        matches!(self, Self::Xcdr2)
    }
}

struct CdrCursor<'a> {
    input: &'a [u8],
    position: usize,
    representation: CdrRepresentation,
}

impl<'a> CdrCursor<'a> {
    fn new(input: &'a [u8], representation: CdrRepresentation) -> Self {
        Self {
            input,
            position: 0,
            representation,
        }
    }

    /// Read one XCDR2 length-delimited block and decode its body in an isolated cursor.
    ///
    /// Returns the decoded value together with the block body's offset in this cursor's input, so
    /// callers that report wire ranges can rebase them without re-deriving the framing.
    fn delimited<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<(T, usize), String> {
        let length = self.read_u32()? as usize;
        let bytes = self.read_bytes(length)?;
        let body_start = self.position - length;
        let mut nested = Self::new(bytes, self.representation);
        let value = body(&mut nested)?;
        nested.finish()?;
        Ok((value, body_start))
    }

    fn decode_root(
        &mut self,
        schema: &ResolvedSchema,
        name: &[String],
        projection: RosDecodeProjection,
    ) -> Result<RootDecoded, String> {
        if self.representation.delimited {
            let (mut root, body_start) =
                self.delimited(|nested| nested.decode_plain_root(schema, name, projection))?;
            root.payload_range = root
                .payload_range
                .map(|range| range.start + body_start..range.end + body_start);
            Ok(root)
        } else {
            self.decode_plain_root(schema, name, projection)
        }
    }

    fn decode_plain_root(
        &mut self,
        schema: &ResolvedSchema,
        name: &[String],
        projection: RosDecodeProjection,
    ) -> Result<RootDecoded, String> {
        let definition = resolve_ros2_struct(schema, name)?;
        let mut output = RootDecoded::new(definition.fields.len(), projection.decoded);
        if definition.fields.is_empty() {
            self.read_u8()?;
        }
        for field in &definition.fields {
            if field.name == "data" && is_ros2_u8_collection(field) {
                let range = self.read_ros2_u8_collection(field)?;
                output.payload_range = Some(range.clone());
                if projection.decoded {
                    output.push_field(
                        &field.name,
                        Some(RosValue::Payload(range.len())),
                        projection,
                    );
                }
                continue;
            }
            let materialize = projection.materializes_root_field(&field.name);
            let value = self.decode_ros2_field(schema, field, materialize, 0)?;
            output.push_field(&field.name, value, projection);
        }
        Ok(output)
    }

    fn decode_ros2_struct(
        &mut self,
        schema: &ResolvedSchema,
        name: &[String],
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        check_depth(depth)?;
        let definition = resolve_ros2_struct(schema, name)?;
        if self.representation.version.is_xcdr2() && definition.extensibility.is_appendable() {
            Ok(self
                .delimited(|nested| {
                    nested.decode_plain_struct(schema, definition, materialize, depth)
                })?
                .0)
        } else {
            self.decode_plain_struct(schema, definition, materialize, depth)
        }
    }

    fn decode_plain_struct(
        &mut self,
        schema: &ResolvedSchema,
        definition: &ResolvedStruct,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        let mut fields = materialize.then(|| Vec::with_capacity(definition.fields.len()));
        if definition.fields.is_empty() {
            self.read_u8()?;
        }
        for field in &definition.fields {
            let value = self.decode_ros2_field(schema, field, materialize, depth + 1)?;
            if let Some(fields) = &mut fields {
                fields.push((
                    field.name.clone(),
                    value.expect("materialized CDR field returns a value"),
                ));
            }
        }
        Ok(fields.map(RosValue::Object))
    }

    fn decode_ros2_field(
        &mut self,
        schema: &ResolvedSchema,
        field: &ResolvedField,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        if let Some(count) = field.fixed_len {
            if self.representation.version.is_xcdr2() && xcdr2_collection_needs_delimiter(&field.ty)
            {
                return Ok(self
                    .delimited(|nested| {
                        nested.decode_ros2_fixed_array_body(
                            schema,
                            &field.ty,
                            count,
                            materialize,
                            depth,
                        )
                    })?
                    .0);
            }
            self.decode_ros2_fixed_array_body(schema, &field.ty, count, materialize, depth)
        } else {
            self.decode_ros2_type(schema, &field.ty, materialize, depth + 1)
        }
    }

    fn decode_ros2_fixed_array_body(
        &mut self,
        schema: &ResolvedSchema,
        datatype: &ResolvedType,
        count: usize,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        if matches!(datatype, ResolvedType::Primitive(primitive) if primitive.is_byte()) {
            check_byte_collection_len(count, self.remaining())?;
            let bytes = self.read_bytes(count)?;
            return Ok(materialize.then(|| RosValue::U8Array(bytes.to_vec())));
        }
        check_iterated_collection_len(count)?;
        let mut values = materialize.then(|| Vec::with_capacity(count.min(4096)));
        for _ in 0..count {
            let value = self.decode_ros2_type(schema, datatype, materialize, depth + 1)?;
            if let Some(values) = &mut values {
                values.push(value.expect("materialized CDR scalar returns a value"));
            }
        }
        Ok(values.map(RosValue::Array))
    }

    fn decode_ros2_type(
        &mut self,
        schema: &ResolvedSchema,
        datatype: &ResolvedType,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        check_depth(depth)?;
        let value = match datatype {
            ResolvedType::Primitive(primitive) => {
                return self.decode_ros2_primitive(primitive, materialize)
            }
            ResolvedType::BoundedString(maximum) => {
                let (value, byte_length) = self.read_cdr_string(materialize)?;
                if byte_length > *maximum {
                    return Err(format!(
                        "ROS 2 bounded string exceeds its {maximum}-byte bound"
                    ));
                }
                return Ok(value.map(RosValue::String));
            }
            ResolvedType::Struct(name) => {
                return self.decode_ros2_struct(schema, name, materialize, depth)
            }
            ResolvedType::Enum => {
                let index = self.read_u32()?;
                RosValue::U32(index)
            }
            ResolvedType::Sequence { elem, max_len } => {
                if self.representation.version.is_xcdr2() && xcdr2_collection_needs_delimiter(elem)
                {
                    return Ok(self
                        .delimited(|nested| {
                            nested.decode_ros2_sequence_body(
                                schema,
                                elem,
                                *max_len,
                                materialize,
                                depth,
                            )
                        })?
                        .0);
                }
                return self.decode_ros2_sequence_body(schema, elem, *max_len, materialize, depth);
            }
        };
        Ok(materialize.then_some(value))
    }

    fn decode_ros2_sequence_body(
        &mut self,
        schema: &ResolvedSchema,
        elem: &ResolvedType,
        max_len: Option<usize>,
        materialize: bool,
        depth: usize,
    ) -> Result<Option<RosValue>, String> {
        let count = self.read_u32()? as usize;
        if max_len.is_some_and(|maximum| count > maximum) {
            return Err(format!(
                "ROS 2 sequence length {count} exceeds its declared bound"
            ));
        }
        // A sequence is a fixed array whose length came off the wire; the bounds, byte-collection,
        // and element-decoding rules are identical from here on.
        self.decode_ros2_fixed_array_body(schema, elem, count, materialize, depth)
    }

    fn decode_ros2_primitive(
        &mut self,
        primitive: &PrimitiveType,
        materialize: bool,
    ) -> Result<Option<RosValue>, String> {
        let value = match primitive {
            PrimitiveType::Bool => {
                let value = self.read_u8()?;
                match value {
                    0 => RosValue::Bool(false),
                    1 => RosValue::Bool(true),
                    _ => return Err(format!("invalid CDR boolean value {value}")),
                }
            }
            PrimitiveType::I8 => RosValue::I8(self.read_u8()? as i8),
            PrimitiveType::I16 => RosValue::I16(self.read_i16()?),
            PrimitiveType::I32 => RosValue::I32(self.read_i32()?),
            PrimitiveType::I64 => RosValue::I64(self.read_i64()?),
            PrimitiveType::U8 | PrimitiveType::Octet => RosValue::U8(self.read_u8()?),
            PrimitiveType::U16 => RosValue::U16(self.read_u16()?),
            PrimitiveType::U32 => RosValue::U32(self.read_u32()?),
            PrimitiveType::U64 => RosValue::U64(self.read_u64()?),
            PrimitiveType::F32 => RosValue::F32(f32::from_bits(self.read_u32()?)),
            PrimitiveType::F64 => RosValue::F64(f64::from_bits(self.read_u64()?)),
            PrimitiveType::String => {
                return Ok(self.read_cdr_string(materialize)?.0.map(RosValue::String));
            }
        };
        Ok(materialize.then_some(value))
    }

    fn read_ros2_u8_collection(&mut self, field: &ResolvedField) -> Result<Range<usize>, String> {
        let length = if let Some(length) = field.fixed_len {
            length
        } else if let ResolvedType::Sequence { max_len, .. } = &field.ty {
            let length = self.read_u32()? as usize;
            if max_len.is_some_and(|maximum| length > maximum) {
                return Err(format!(
                    "ROS 2 sequence length {length} exceeds its declared bound"
                ));
            }
            length
        } else {
            return Err("payload field is not a ROS 2 byte collection".to_owned());
        };
        check_byte_collection_len(length, self.remaining())?;
        let start = self.position;
        self.read_bytes(length)?;
        Ok(start..self.position)
    }

    fn read_cdr_string(&mut self, materialize: bool) -> Result<(Option<String>, usize), String> {
        let length = self.read_u32()? as usize;
        if length == 0 {
            return Err(
                "ROS 2 CDR string has zero encoded length; the length must include its null terminator"
                    .to_owned(),
            );
        }
        let bytes = self.read_bytes(length)?;
        if bytes.last() != Some(&0) {
            return Err("ROS 2 CDR string is missing its null terminator".to_owned());
        }
        let contents = &bytes[..length - 1];
        if contents.contains(&0) {
            return Err("ROS 2 CDR string contains an embedded null byte".to_owned());
        }
        let value = std::str::from_utf8(contents)
            .map_err(|error| format!("invalid UTF-8 ROS 2 string: {error}"))?;
        if materialize {
            Ok((Some(value.to_owned()), value.len()))
        } else {
            Ok((None, value.len()))
        }
    }

    fn alignment(&self, natural: usize) -> usize {
        match self.representation.version {
            CdrVersion::Xcdr1 => natural,
            CdrVersion::Xcdr2 => natural.min(4),
        }
    }

    fn align(&mut self, natural: usize) -> Result<(), String> {
        let alignment = self.alignment(natural);
        let padding = (alignment - self.position % alignment) % alignment;
        self.read_bytes(padding).map(|_| ())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        self.align(2)?;
        let bytes: [u8; 2] = self.read_array()?;
        Ok(match self.representation.endian {
            Endian::Big => u16::from_be_bytes(bytes),
            Endian::Little => u16::from_le_bytes(bytes),
        })
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        self.align(4)?;
        let bytes: [u8; 4] = self.read_array()?;
        Ok(match self.representation.endian {
            Endian::Big => u32::from_be_bytes(bytes),
            Endian::Little => u32::from_le_bytes(bytes),
        })
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(self.read_u64()? as i64)
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        self.align(8)?;
        let bytes: [u8; 8] = self.read_array()?;
        Ok(match self.representation.endian {
            Endian::Big => u64::from_be_bytes(bytes),
            Endian::Little => u64::from_le_bytes(bytes),
        })
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.read_bytes(N)?
            .try_into()
            .map_err(|_| "internal CDR read length mismatch".to_owned())
    }

    fn read_bytes(&mut self, length: usize) -> Result<&'a [u8], String> {
        let end = self
            .position
            .checked_add(length)
            .filter(|end| *end <= self.input.len())
            .ok_or_else(|| {
                format!(
                    "unexpected end of CDR message at byte {} while reading {length} bytes",
                    self.position
                )
            })?;
        let bytes = &self.input[self.position..end];
        self.position = end;
        Ok(bytes)
    }

    fn remaining(&self) -> usize {
        self.input.len() - self.position
    }

    fn finish(&self) -> Result<(), String> {
        // RTPS submessages are four-byte aligned. Their trailing padding contents are unspecified,
        // so accept at most three bytes rather than requiring zero-filled padding.
        if self.remaining() <= 3 {
            Ok(())
        } else {
            Err(format!(
                "CDR message has {} trailing bytes",
                self.remaining()
            ))
        }
    }
}

fn is_ros2_u8_collection(field: &ResolvedField) -> bool {
    let primitive_u8 =
        |datatype: &ResolvedType| matches!(datatype, ResolvedType::Primitive(p) if p.is_byte());
    field.fixed_len.is_some() && primitive_u8(&field.ty)
        || matches!(
            &field.ty,
            ResolvedType::Sequence { elem, .. } if primitive_u8(elem)
        )
}

/// XCDR2 delimits arrays and sequences whose elements are not primitive values. Primitive byte
/// collections remain the compact length-plus-bytes representation used by ROS image payloads.
fn xcdr2_collection_needs_delimiter(datatype: &ResolvedType) -> bool {
    match datatype {
        // String is grouped with scalar wire values in Chowder's decoder representation, but it
        // is a distinct non-primitive type in DDS-XTypes. Collections of strings therefore carry
        // the same XCDR2 delimiter as collections of other non-primitive values.
        ResolvedType::Primitive(PrimitiveType::String) => true,
        ResolvedType::Primitive(_) => false,
        _ => true,
    }
}

fn resolve_ros2_struct<'a>(
    schema: &'a ResolvedSchema,
    name: &[String],
) -> Result<&'a ResolvedStruct, String> {
    schema
        .structs
        .get(name)
        .ok_or_else(|| format!("unknown ROS 2 struct {}", name.join("::")))
}

fn check_depth(depth: usize) -> Result<(), String> {
    if depth > MAX_NESTING_DEPTH {
        Err(format!(
            "ROS message exceeds the maximum nesting depth of {MAX_NESTING_DEPTH}"
        ))
    } else {
        Ok(())
    }
}

fn check_iterated_collection_len(length: usize) -> Result<(), String> {
    if length > MAX_ITERATED_COLLECTION_ELEMENTS {
        return Err(format!(
            "ROS collection length {length} exceeds the iteration safety limit of {MAX_ITERATED_COLLECTION_ELEMENTS}"
        ));
    }
    Ok(())
}

fn check_byte_collection_len(length: usize, remaining_bytes: usize) -> Result<(), String> {
    if length > remaining_bytes {
        return Err(format!(
            "ROS byte collection length {length} cannot fit in {remaining_bytes} remaining bytes"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ros1_bundle_requires_all_dependencies() {
        let error = Ros1Plan::compile("example_msgs/Stamped", b"Header header\nuint32 value\n")
            .err()
            .unwrap();
        assert!(error.contains("std_msgs/Header"), "{error}");
    }

    #[test]
    fn ros1_decodes_nested_arrays_and_hoists_payload() {
        let schema = concat!(
            "Header header\n",
            "string format\n",
            "uint8[] data\n",
            "================================================================================\n",
            "MSG: std_msgs/Header\n",
            "uint32 seq\n",
            "time stamp\n",
            "string frame_id\n",
        );
        let plan = Ros1Plan::compile("sensor_msgs/CompressedImage", schema.as_bytes()).unwrap();
        let mut wire = Vec::new();
        wire.extend_from_slice(&7_u32.to_le_bytes());
        wire.extend_from_slice(&11_u32.to_le_bytes());
        wire.extend_from_slice(&22_u32.to_le_bytes());
        wire.extend_from_slice(&3_u32.to_le_bytes());
        wire.extend_from_slice(b"cam");
        wire.extend_from_slice(&4_u32.to_le_bytes());
        wire.extend_from_slice(b"jpeg");
        wire.extend_from_slice(&3_u32.to_le_bytes());
        wire.extend_from_slice(&[1, 2, 3]);

        let decoded = plan
            .decode(
                &wire,
                RosDecodeProjection {
                    decoded: true,
                    payload: true,
                    payload_type: true,
                },
            )
            .unwrap();
        assert_eq!(
            decoded.payload_range.map(|range| &wire[range]),
            Some(&[1, 2, 3][..])
        );
        assert_eq!(decoded.payload_type.as_deref(), Some("jpeg"));
        assert_eq!(
            decoded.decoded.as_deref(),
            Some(
                r#"{"header":{"seq":7,"stamp":{"sec":11,"nsec":22},"frame_id":"cam"},"format":"jpeg","data":{"$payload":true,"byteLength":3}}"#
            )
        );
    }

    #[test]
    fn ros1_accepts_empty_messages_and_arrays_of_empty_messages() {
        let empty = Ros1Plan::compile("std_msgs/Empty", b"").unwrap();
        let decoded = empty
            .decode(
                &[],
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(decoded.decoded.as_deref(), Some("{}"));

        let schema = concat!(
            "Empty[] values\n",
            "================================================================================\n",
            "MSG: example_msgs/Empty\n",
        );
        let array = Ros1Plan::compile("example_msgs/EmptyArray", schema.as_bytes()).unwrap();
        let decoded = array
            .decode(
                &3_u32.to_le_bytes(),
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(decoded.decoded.as_deref(), Some(r#"{"values":[{},{},{}]}"#));
    }

    #[test]
    fn large_ros_byte_payloads_bypass_the_iteration_limit() {
        let length = MAX_ITERATED_COLLECTION_ELEMENTS + 1;
        let payload = vec![0x5a; length];

        let ros1 = Ros1Plan::compile("sensor_msgs/Image", b"uint8[] data\n").unwrap();
        let mut ros1_wire = Vec::with_capacity(4 + length);
        ros1_wire.extend_from_slice(&(length as u32).to_le_bytes());
        ros1_wire.extend_from_slice(&payload);
        let decoded = ros1
            .decode(
                &ros1_wire,
                RosDecodeProjection {
                    decoded: true,
                    payload: true,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(decoded.payload_range.map(|range| range.len()), Some(length));
        assert_eq!(
            decoded.decoded.as_deref(),
            Some(format!(r#"{{"data":{{"$payload":true,"byteLength":{length}}}}}"#).as_str())
        );

        let ros2 = Ros2Plan::compile_msg("sensor_msgs/msg/Image", b"uint8[] data\n").unwrap();
        let mut ros2_wire = Vec::with_capacity(8 + length);
        ros2_wire.extend_from_slice(&[0, 1, 0, 0]);
        ros2_wire.extend_from_slice(&(length as u32).to_le_bytes());
        ros2_wire.extend_from_slice(&payload);
        let decoded = ros2
            .decode(
                &ros2_wire,
                RosDecodeProjection {
                    decoded: true,
                    payload: true,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(decoded.payload_range.map(|range| range.len()), Some(length));

        // The iteration ceiling protects per-element decode work, not a bounded byte slice. The
        // same large collection must remain valid when it is not the specially-hoisted root field
        // named `data`, including when nested in another message.
        let projection = RosDecodeProjection {
            decoded: false,
            payload: false,
            payload_type: false,
        };
        let ros1_root = Ros1Plan::compile("example_msgs/Bytes", b"uint8[] bytes\n").unwrap();
        ros1_root.decode(&ros1_wire, projection).unwrap();
        let ros1_nested = Ros1Plan::compile(
            "example_msgs/Wrapper",
            concat!(
                "Bytes value\n",
                "================================================================================\n",
                "MSG: example_msgs/Bytes\n",
                "uint8[] bytes\n",
            )
            .as_bytes(),
        )
        .unwrap();
        ros1_nested.decode(&ros1_wire, projection).unwrap();

        let ros2_root =
            Ros2Plan::compile_msg("example_msgs/msg/Bytes", b"uint8[] bytes\n").unwrap();
        ros2_root.decode(&ros2_wire, projection).unwrap();
        let ros2_nested = Ros2Plan::compile_msg(
            "example_msgs/msg/Wrapper",
            concat!(
                "example_msgs/Bytes value\n",
                "================================================================================\n",
                "MSG: example_msgs/msg/Bytes\n",
                "uint8[] bytes\n",
            )
            .as_bytes(),
        )
        .unwrap();
        ros2_nested.decode(&ros2_wire, projection).unwrap();
    }

    #[test]
    fn ros2_msg_decodes_little_and_big_endian_cdr() {
        let plan = Ros2Plan::compile_msg(
            "example_msgs/msg/Sample",
            b"uint32 id\nstring label\nuint8[] data\n",
        )
        .unwrap();
        for (header, integer) in [
            ([0, 1, 0, 0], 42_u32.to_le_bytes()),
            ([0, 0, 0, 0], 42_u32.to_be_bytes()),
        ] {
            let mut wire = Vec::from(header);
            wire.extend_from_slice(&integer);
            let string_length = if header[1] == 1 {
                3_u32.to_le_bytes()
            } else {
                3_u32.to_be_bytes()
            };
            wire.extend_from_slice(&string_length);
            wire.extend_from_slice(b"ok\0");
            while (wire.len() - 4) % 4 != 0 {
                wire.push(0);
            }
            let payload_length = if header[1] == 1 {
                2_u32.to_le_bytes()
            } else {
                2_u32.to_be_bytes()
            };
            wire.extend_from_slice(&payload_length);
            wire.extend_from_slice(&[8, 9]);

            let decoded = plan
                .decode(
                    &wire,
                    RosDecodeProjection {
                        decoded: true,
                        payload: true,
                        payload_type: true,
                    },
                )
                .unwrap();
            assert_eq!(
                decoded.payload_range.map(|range| &wire[range]),
                Some(&[8, 9][..])
            );
            assert_eq!(
                decoded.payload_type.as_deref(),
                Some("example_msgs/msg/Sample")
            );
            assert_eq!(
                decoded.decoded.as_deref(),
                Some(r#"{"id":42,"label":"ok","data":{"$payload":true,"byteLength":2}}"#)
            );
        }
    }

    #[test]
    fn ros2_msg_char_is_unsigned_and_matches_idl_payload_semantics() {
        let msg =
            Ros2Plan::compile_msg("example_msgs/msg/Bytes", b"char status\nchar[] data\n").unwrap();
        let idl = Ros2Plan::compile_idl(
            "example_msgs/msg/Bytes",
            br#"module example_msgs { module msg {
                struct Bytes {
                    char status;
                    sequence<char> data;
                };
            }; };"#,
        )
        .unwrap();
        let wire = [
            &[0, 1, 0, 0, 0xc8, 0, 0, 0][..],
            &2_u32.to_le_bytes(),
            &[0x80, 0xff],
        ]
        .concat();

        for plan in [&msg, &idl] {
            let decoded = plan
                .decode(
                    &wire,
                    RosDecodeProjection {
                        decoded: true,
                        payload: true,
                        payload_type: true,
                    },
                )
                .unwrap();
            assert_eq!(
                decoded.payload_range.map(|range| &wire[range]),
                Some(&[0x80, 0xff][..])
            );
            assert_eq!(
                decoded.decoded.as_deref(),
                Some(r#"{"status":200,"data":{"$payload":true,"byteLength":2}}"#)
            );
        }
    }

    #[test]
    fn ros2_idl_schema_and_cdr2_are_supported() {
        let schema = concat!(
            "================================================================================\n",
            "IDL: example_msgs/msg/Sample\n",
            "module example_msgs {\n",
            "module msg {\n",
            "@final struct Sample {\n",
            "uint64 id;\n",
            "string label;\n",
            "};\n",
            "};\n",
            "};\n",
        );
        let final_plan =
            Ros2Plan::compile_idl("example_msgs/msg/Sample", schema.as_bytes()).unwrap();
        let appendable_plan = Ros2Plan::compile_idl(
            "example_msgs/msg/Sample",
            schema.replace("@final", "@appendable").as_bytes(),
        )
        .unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&42_u64.to_le_bytes());
        body.extend_from_slice(&3_u32.to_le_bytes());
        body.extend_from_slice(b"ok\0");
        for (plan, wire) in [
            (&final_plan, [vec![0, 7, 0, 0], body.clone()].concat()),
            (
                &appendable_plan,
                [
                    vec![0, 9, 0, 0],
                    (body.len() as u32).to_le_bytes().to_vec(),
                    body.clone(),
                ]
                .concat(),
            ),
        ] {
            let decoded = plan
                .decode(
                    &wire,
                    RosDecodeProjection {
                        decoded: true,
                        payload: false,
                        payload_type: false,
                    },
                )
                .unwrap();
            assert_eq!(
                decoded.decoded.as_deref(),
                Some(r#"{"id":42,"label":"ok"}"#)
            );
        }
    }

    #[test]
    fn ros2_idl_preserves_fields_with_inline_safe_annotations() {
        let schema = concat!(
            "================================================================================\n",
            "IDL: example_msgs/msg/Keyed\n",
            "module example_msgs {\n",
            "module msg {\n",
            "struct Keyed {\n",
            "@key uint8 id;\n",
            "};\n",
            "};\n",
            "};\n",
        );
        let plan = Ros2Plan::compile_idl("example_msgs/msg/Keyed", schema.as_bytes()).unwrap();
        let decoded = plan
            .decode(
                &[0, 1, 0, 0, 7],
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(decoded.decoded.as_deref(), Some(r#"{"id":7}"#));

        let annotated = br#"module example_msgs {
module msg {
// @optional is documentation
const string NOTE = "@mutable";
struct Annotated {
@verbatim(language="comment", text="@optional") uint8 value;
};
};
};
"#;
        Ros2Plan::compile_idl("example_msgs/msg/Annotated", annotated).unwrap();
        assert!(Ros2Plan::compile_idl(
            "example_msgs/msg/Bad",
            b"module example_msgs { module msg { struct Bad { @unknown uint8 value; }; }; };",
        )
        .is_err());
        assert!(Ros2Plan::compile_idl(
            "example_msgs/msg/Bad",
            b"module example_msgs { module msg { @extensibility(MUTABLE) struct Bad { uint8 value; }; }; };",
        )
        .is_err());
    }

    #[test]
    fn oversized_schema_bounds_are_returned_as_errors() {
        let oversized = "9".repeat(100);
        let ros1 = format!("uint8[{oversized}] data\n");
        assert!(Ros1Plan::compile("example_msgs/Bad", ros1.as_bytes()).is_err());

        let ros2 = format!(
            "================================================================================\n\
             IDL: example_msgs/msg/Bad\n\
             module example_msgs {{\n\
             module msg {{\n\
             struct Bad {{\n\
             sequence<uint8, {oversized}> data;\n\
             }};\n\
             }};\n\
             }};\n"
        );
        assert!(Ros2Plan::compile_idl("example_msgs/msg/Bad", ros2.as_bytes()).is_err());
    }

    #[test]
    fn ros2_xcdr2_uses_per_type_extensibility() {
        let nested = Ros2Plan::compile_msg(
            "example_msgs/msg/Stamped",
            b"builtin_interfaces/Time stamp\n",
        )
        .unwrap();
        let decoded = nested
            .decode(
                &[
                    0, 9, 0, 0, // D_CDR2, little endian
                    12, 0, 0, 0, // root delimiter
                    8, 0, 0, 0, // appendable builtin Time delimiter
                    1, 0, 0, 0, // sec
                    2, 0, 0, 0, // nanosec
                ],
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(
            decoded.decoded.as_deref(),
            Some(r#"{"stamp":{"sec":1,"nanosec":2}}"#)
        );

        let final_nested = Ros2Plan::compile_idl(
            "example_msgs/msg/Outer",
            br#"module example_msgs { module msg {
                @final struct Inner { uint32 value; };
                @appendable struct Outer { Inner inner; };
            }; };"#,
        )
        .unwrap();
        let decoded = final_nested
            .decode(
                &[
                    0, 9, 0, 0, // D_CDR2, little endian
                    4, 0, 0, 0, // root delimiter; final Inner has no nested delimiter
                    7, 0, 0, 0,
                ],
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(decoded.decoded.as_deref(), Some(r#"{"inner":{"value":7}}"#));

        let sequence = Ros2Plan::compile_idl(
            "example_msgs/msg/Batch",
            br#"module example_msgs { module msg {
                @final struct Item { uint32 value; };
                @appendable struct Batch { sequence<Item> items; };
            }; };"#,
        )
        .unwrap();
        let decoded = sequence
            .decode(
                &[
                    0, 9, 0, 0, // D_CDR2, little endian
                    12, 0, 0, 0, // root delimiter
                    8, 0, 0, 0, // non-primitive sequence delimiter
                    1, 0, 0, 0, // element count
                    9, 0, 0, 0, // final Item has no delimiter
                ],
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .unwrap();
        assert_eq!(
            decoded.decoded.as_deref(),
            Some(r#"{"items":[{"value":9}]}"#)
        );
    }

    #[test]
    fn ros2_xcdr2_delimits_string_collections() {
        let projection = RosDecodeProjection {
            decoded: true,
            payload: false,
            payload_type: false,
        };

        let sequence =
            Ros2Plan::compile_msg("example_msgs/msg/Labels", b"string[] labels\n").unwrap();
        let decoded = sequence
            .decode(
                &[
                    0, 9, 0, 0, // D_CDR2, little endian
                    22, 0, 0, 0, // root delimiter
                    18, 0, 0, 0, // non-primitive sequence delimiter
                    2, 0, 0, 0, // element count
                    2, 0, 0, 0, b'a', 0, // first string, including its terminator
                    0, 0, // alignment before the second string length
                    2, 0, 0, 0, b'b', 0,
                ],
                projection,
            )
            .unwrap();
        assert_eq!(decoded.decoded.as_deref(), Some(r#"{"labels":["a","b"]}"#));

        let fixed =
            Ros2Plan::compile_msg("example_msgs/msg/Labels", b"string[2] labels\n").unwrap();
        let decoded = fixed
            .decode(
                &[
                    0, 9, 0, 0, // D_CDR2, little endian
                    18, 0, 0, 0, // root delimiter
                    14, 0, 0, 0, // non-primitive array delimiter
                    2, 0, 0, 0, b'a', 0, // first string, including its terminator
                    0, 0, // alignment before the second string length
                    2, 0, 0, 0, b'b', 0,
                ],
                projection,
            )
            .unwrap();
        assert_eq!(decoded.decoded.as_deref(), Some(r#"{"labels":["a","b"]}"#));
    }

    #[test]
    fn ros2_rejects_malformed_cdr_strings() {
        let plan = Ros2Plan::compile_msg("example_msgs/msg/Label", b"string label\n").unwrap();
        let projection = RosDecodeProjection {
            decoded: true,
            payload: false,
            payload_type: false,
        };

        let zero_length = plan
            .decode(&[0, 1, 0, 0, 0, 0, 0, 0], projection)
            .err()
            .expect("zero-length CDR string must be rejected");
        assert!(zero_length.contains("zero encoded length"), "{zero_length}");

        let embedded_null = plan
            .decode(&[0, 1, 0, 0, 4, 0, 0, 0, b'a', 0, b'b', 0], projection)
            .err()
            .expect("embedded-null CDR string must be rejected");
        assert!(embedded_null.contains("embedded null"), "{embedded_null}");
    }

    #[test]
    fn ros2_declines_unsupported_wire_layouts_and_annotations() {
        let annotated = concat!(
            "================================================================================\n",
            "IDL: example_msgs/msg/Maybe\n",
            "module example_msgs {\n",
            "module msg {\n",
            "struct Maybe {\n",
            "@optional uint32 value;\n",
            "};\n",
            "};\n",
            "};\n",
        );
        let error = Ros2Plan::compile_idl("example_msgs/msg/Maybe", annotated.as_bytes())
            .err()
            .unwrap();
        assert!(error.contains("@optional"));
    }

    #[test]
    fn corrupt_lengths_and_parameter_lists_fail_without_allocating() {
        let ros1 = Ros1Plan::compile("example_msgs/Bytes", b"uint8[] data\n").unwrap();
        let error = ros1
            .decode(
                &u32::MAX.to_le_bytes(),
                RosDecodeProjection {
                    decoded: true,
                    payload: true,
                    payload_type: false,
                },
            )
            .err()
            .unwrap();
        assert!(error.contains("cannot fit"));

        let ros2 = Ros2Plan::compile_msg("example_msgs/msg/Value", b"uint32 value\n").unwrap();
        let error = ros2
            .decode(
                &[0, 3, 0, 0, 0, 0, 0, 0],
                RosDecodeProjection {
                    decoded: true,
                    payload: false,
                    payload_type: false,
                },
            )
            .err()
            .unwrap();
        assert!(error.contains("parameter-list XCDR1"));
    }
}
