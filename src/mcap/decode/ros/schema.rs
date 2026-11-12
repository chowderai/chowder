//! Chowder-owned, total parsers for the ROS schema formats standardized by MCAP.
//!
//! The parsers deliberately implement the serialization-relevant subset rather than pretending to
//! be general ROS build tools. Every numeric conversion is fallible, unsupported grammar is an
//! explicit error, and resolution succeeds only when every referenced wire type is known.

use std::collections::{HashMap, HashSet};
use std::fmt;

const MAX_SCHEMA_NESTING_DEPTH: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct MessagePath {
    package: String,
    name: String,
}

impl MessagePath {
    pub(super) fn parse(value: &str) -> Result<Self, String> {
        let mut parts = value.split('/');
        let package = parts.next().unwrap_or_default();
        let name = parts.next().unwrap_or_default();
        if package.is_empty() || name.is_empty() || parts.next().is_some() {
            return Err(format!(
                "ROS 1 message path {value:?} must be package/Message"
            ));
        }
        validate_package_name(package)?;
        validate_type_name(name)?;
        Ok(Self {
            package: package.to_owned(),
            name: name.to_owned(),
        })
    }

    pub(super) fn peer(&self, name: &str) -> Self {
        Self {
            package: self.package.clone(),
            name: name.to_owned(),
        }
    }
}

impl fmt::Display for MessagePath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/{}", self.package, self.name)
    }
}

fn validate_package_name(value: &str) -> Result<(), String> {
    let mut chars = value.chars();
    if !chars.next().is_some_and(|first| first.is_ascii_lowercase())
        || !chars.all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_'
        })
        || value.contains("__")
    {
        return Err(format!("invalid ROS package name {value:?}"));
    }
    Ok(())
}

fn validate_type_name(value: &str) -> Result<(), String> {
    let mut chars = value.chars();
    if !chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        || !chars.all(|character| character.is_ascii_alphanumeric() || character == '_')
    {
        return Err(format!("invalid ROS type name {value:?}"));
    }
    Ok(())
}

fn validate_field_name(value: &str) -> Result<(), String> {
    let mut chars = value.chars();
    if !chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        || !chars.all(|character| character.is_ascii_alphanumeric() || character == '_')
    {
        return Err(format!("invalid ROS field name {value:?}"));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(super) enum DataType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    String,
    Time,
    Duration,
    LocalMessage(String),
    GlobalMessage(MessagePath),
}

#[derive(Clone, Debug)]
pub(super) enum FieldCase {
    Unit,
    Vector,
    Array(usize),
    Const,
}

#[derive(Clone, Debug)]
pub(super) struct FieldInfo {
    name: String,
    datatype: DataType,
    case: FieldCase,
}

impl FieldInfo {
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn datatype(&self) -> &DataType {
        &self.datatype
    }

    pub(super) fn case(&self) -> &FieldCase {
        &self.case
    }
}

#[derive(Clone, Debug)]
pub(super) struct Msg {
    path: MessagePath,
    fields: Vec<FieldInfo>,
}

impl Msg {
    pub(super) fn parse(path: MessagePath, source: &str) -> Result<Self, String> {
        let mut fields = Vec::new();
        let mut names = HashSet::new();
        for (line_index, raw) in source.lines().enumerate() {
            let line_number = line_index + 1;
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let code = trimmed.split('#').next().unwrap_or_default().trim();
            if code.is_empty() {
                continue;
            }
            let field = parse_ros1_field(code)
                .map_err(|error| format!("ROS 1 .msg line {line_number}: {error}"))?;
            if !names.insert(field.name.clone()) {
                return Err(format!(
                    "ROS 1 .msg line {line_number}: duplicate declaration {:?}",
                    field.name
                ));
            }
            fields.push(field);
        }
        Ok(Self { path, fields })
    }

    pub(super) fn path(&self) -> &MessagePath {
        &self.path
    }

    pub(super) fn fields(&self) -> &[FieldInfo] {
        &self.fields
    }

    pub(super) fn dependencies(&self) -> Vec<MessagePath> {
        self.fields
            .iter()
            .filter_map(|field| match &field.datatype {
                DataType::LocalMessage(name) => Some(self.path.peer(name)),
                DataType::GlobalMessage(path) => Some(path.clone()),
                _ => None,
            })
            .collect()
    }
}

pub(super) fn parse_ros1_schema(
    schema_name: &str,
    schema_data: &[u8],
) -> Result<(Msg, HashMap<MessagePath, Msg>), String> {
    let text = std::str::from_utf8(schema_data)
        .map_err(|error| format!("ROS 1 schema is not UTF-8: {error}"))?;
    // ROS 1 addresses the root body by position, so the leading section is retained even when the
    // bundle opens with a separator.
    let sections = split_named_bundle(text, "MSG: ", true)?;
    let root_path = MessagePath::parse(schema_name)?;
    let root = Msg::parse(root_path, sections[0].1)
        .map_err(|error| format!("invalid root ROS 1 schema {schema_name:?}: {error}"))?;
    let mut dependencies = HashMap::with_capacity(sections.len().saturating_sub(1));
    for (name, body) in &sections[1..] {
        let path = MessagePath::parse(name)?;
        let definition = Msg::parse(path.clone(), body)
            .map_err(|error| format!("invalid ROS 1 dependency {name:?}: {error}"))?;
        if dependencies.insert(path, definition).is_some() {
            return Err(format!("duplicate ROS 1 dependency schema {name:?}"));
        }
    }
    validate_ros1_dependencies(&root, &dependencies)?;
    Ok((root, dependencies))
}

fn is_mcap_schema_separator(line: &str) -> bool {
    line.len() == 80 && line.bytes().all(|byte| byte == b'=')
}

fn validate_ros1_dependencies(
    root: &Msg,
    dependencies: &HashMap<MessagePath, Msg>,
) -> Result<(), String> {
    let mut stack = vec![root];
    let mut visited = HashSet::new();
    while let Some(message) = stack.pop() {
        if !visited.insert(message.path.clone()) {
            continue;
        }
        for dependency in message.dependencies() {
            let definition = dependencies.get(&dependency).ok_or_else(|| {
                format!(
                    "ROS 1 schema {:?} is missing dependency {dependency}",
                    root.path.to_string()
                )
            })?;
            stack.push(definition);
        }
    }
    Ok(())
}

fn parse_ros1_field(line: &str) -> Result<FieldInfo, String> {
    let split_at = line
        .find(char::is_whitespace)
        .ok_or_else(|| format!("field declaration {line:?} is missing a name"))?;
    let type_token = &line[..split_at];
    let declaration = line[split_at..].trim();
    let (name, case) = if let Some(equals) = declaration.find('=') {
        let name = declaration[..equals].trim();
        validate_field_name(name)?;
        (name, FieldCase::Const)
    } else {
        let mut tokens = declaration.split_ascii_whitespace();
        let name = tokens.next().unwrap_or_default();
        if name.is_empty() || tokens.next().is_some() {
            return Err(format!("invalid ROS 1 field declaration {line:?}"));
        }
        validate_field_name(name)?;
        (name, FieldCase::Unit)
    };
    let (base, array_case) = parse_array_suffix(type_token)?;
    if matches!(case, FieldCase::Const) && array_case.is_some() {
        return Err("ROS 1 constants cannot be arrays".to_owned());
    }
    let datatype = parse_ros1_datatype(base)?;
    if matches!(case, FieldCase::Const)
        && matches!(
            datatype,
            DataType::LocalMessage(_)
                | DataType::GlobalMessage(_)
                | DataType::Time
                | DataType::Duration
        )
    {
        return Err("ROS 1 constants must use a primitive scalar type".to_owned());
    }
    Ok(FieldInfo {
        name: name.to_owned(),
        datatype,
        case: array_case.unwrap_or(case),
    })
}

fn parse_array_suffix(token: &str) -> Result<(&str, Option<FieldCase>), String> {
    let Some(open) = token.find('[') else {
        return Ok((token, None));
    };
    if !token.ends_with(']') || token[open + 1..token.len() - 1].contains(['[', ']']) {
        return Err(format!("invalid ROS array type {token:?}"));
    }
    let base = &token[..open];
    if base.is_empty() {
        return Err(format!("invalid ROS array type {token:?}"));
    }
    let bound = &token[open + 1..token.len() - 1];
    if bound.is_empty() {
        Ok((base, Some(FieldCase::Vector)))
    } else {
        let count = bound
            .parse::<usize>()
            .map_err(|_| format!("ROS array bound {bound:?} does not fit this platform"))?;
        if count == 0 {
            return Err("ROS fixed array bounds must be greater than zero".to_owned());
        }
        Ok((base, Some(FieldCase::Array(count))))
    }
}

fn parse_ros1_datatype(token: &str) -> Result<DataType, String> {
    Ok(match token {
        "bool" => DataType::Bool,
        "byte" | "int8" => DataType::I8,
        "char" | "uint8" => DataType::U8,
        "int16" => DataType::I16,
        "int32" => DataType::I32,
        "int64" => DataType::I64,
        "uint16" => DataType::U16,
        "uint32" => DataType::U32,
        "uint64" => DataType::U64,
        "float32" => DataType::F32,
        "float64" => DataType::F64,
        "string" => DataType::String,
        "time" => DataType::Time,
        "duration" => DataType::Duration,
        "Header" => DataType::GlobalMessage(MessagePath::parse("std_msgs/Header")?),
        name if name.contains('/') => DataType::GlobalMessage(MessagePath::parse(name)?),
        name => {
            validate_type_name(name)?;
            DataType::LocalMessage(name.to_owned())
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrimitiveType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    String,
    Octet,
}

impl PrimitiveType {
    /// IDL `octet` and ROS `uint8`/`byte`/`char` are the same 8-bit unsigned wire type. Every
    /// byte-width decision routes through this predicate, so a new site cannot silently recognize
    /// one spelling and mis-handle the other.
    pub(super) fn is_byte(self) -> bool {
        matches!(self, Self::U8 | Self::Octet)
    }
}

#[derive(Clone, Debug)]
pub(super) enum ResolvedType {
    Primitive(PrimitiveType),
    BoundedString(usize),
    Struct(Vec<String>),
    Enum,
    Sequence {
        elem: Box<Self>,
        max_len: Option<usize>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct ResolvedField {
    pub(super) name: String,
    pub(super) ty: ResolvedType,
    pub(super) fixed_len: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Extensibility {
    Final,
    #[default]
    Appendable,
}

impl Extensibility {
    pub(super) fn is_appendable(self) -> bool {
        matches!(self, Self::Appendable)
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Appendable => "appendable",
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ResolvedStruct {
    pub(super) fields: Vec<ResolvedField>,
    pub(super) extensibility: Extensibility,
}

#[derive(Clone, Debug)]
pub(super) struct ResolvedSchema {
    pub(super) root: Vec<String>,
    pub(super) structs: HashMap<Vec<String>, ResolvedStruct>,
}

#[derive(Clone, Debug)]
enum TypeExpr {
    Primitive(PrimitiveType),
    BoundedString(usize),
    Named {
        path: Vec<String>,
        scope: Vec<String>,
        absolute: bool,
    },
    Sequence {
        elem: Box<Self>,
        max_len: Option<usize>,
    },
}

#[derive(Clone, Debug)]
struct ParsedField {
    name: String,
    ty: TypeExpr,
    fixed_len: Option<usize>,
}

#[derive(Clone, Debug)]
struct ParsedStruct {
    fields: Vec<ParsedField>,
    extensibility: Extensibility,
}

pub(super) fn parse_ros2_msg_schema(
    schema_name: &str,
    schema_data: &[u8],
) -> Result<ResolvedSchema, String> {
    let text = std::str::from_utf8(schema_data)
        .map_err(|error| format!("ROS 2 .msg schema is not UTF-8: {error}"))?;
    let root = normalize_ros2_path(schema_name)?;
    let sections = split_ros2_msg_bundle(&root, text)?;
    let mut structs = HashMap::new();
    for (path, body) in sections {
        let parsed = parse_ros2_msg_struct(&path, body)?;
        if structs.insert(path.clone(), parsed).is_some() {
            return Err(format!(
                "duplicate ROS 2 .msg definition {}",
                path.join("/")
            ));
        }
    }
    insert_ros2_builtin_structs(&mut structs);
    resolve_schema(root, structs, HashSet::new())
}

fn normalize_ros2_path(value: &str) -> Result<Vec<String>, String> {
    let parts = value.split('/').collect::<Vec<_>>();
    let normalized = match parts.as_slice() {
        [package, name] => vec![(*package).to_owned(), "msg".to_owned(), (*name).to_owned()],
        [package, interface, name] if *interface == "msg" => {
            vec![
                (*package).to_owned(),
                (*interface).to_owned(),
                (*name).to_owned(),
            ]
        }
        _ => {
            return Err(format!(
                "ROS 2 schema path {value:?} must be package/Message or package/msg/Message"
            ));
        }
    };
    validate_package_name(&normalized[0])?;
    validate_type_name(&normalized[2])?;
    Ok(normalized)
}

fn split_ros2_msg_bundle<'a>(
    root: &[String],
    text: &'a str,
) -> Result<Vec<(Vec<String>, &'a str)>, String> {
    let raw = split_named_bundle(text, "MSG: ", false)?;
    raw.into_iter()
        .enumerate()
        .map(|(index, (name, body))| {
            let path = if index == 0 && name.is_empty() {
                root.to_vec()
            } else {
                normalize_ros2_path(&name)?
            };
            Ok((path, body))
        })
        .collect()
}

/// Split an MCAP concatenated schema bundle on its 80-`=` separator lines.
///
/// `header` is the name-line prefix each following section carries (`"MSG: "` for ROS 1 and ROS 2
/// `.msg`, `"IDL: "` for IDL). `keep_leading_section` retains a leading section that is empty
/// because the text opens with a separator: ROS 1 reads its root body by position and needs the
/// slot, while the name-keyed callers would only see a nameless empty entry.
fn split_named_bundle<'a>(
    text: &'a str,
    header: &str,
    keep_leading_section: bool,
) -> Result<Vec<(String, &'a str)>, String> {
    let mut sections = Vec::new();
    let mut current_name = String::new();
    let mut body_start = 0usize;
    let mut offset = 0usize;
    let lines = text.split_inclusive('\n').collect::<Vec<_>>();
    let mut index = 0usize;
    while index < lines.len() {
        let line = lines[index].trim_end_matches(['\r', '\n']);
        if is_mcap_schema_separator(line) {
            if keep_leading_section || index > 0 || offset > body_start {
                sections.push((current_name, text[body_start..offset].trim()));
            }
            let name_line = lines
                .get(index + 1)
                .ok_or_else(|| format!("schema delimiter is missing its {header:?} line"))?;
            current_name = name_line
                .trim_end_matches(['\r', '\n'])
                .strip_prefix(header)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| format!("schema delimiter has an invalid {header:?} line"))?
                .to_owned();
            body_start = offset + lines[index].len() + name_line.len();
            offset = body_start;
            index += 2;
            continue;
        }
        offset += lines[index].len();
        index += 1;
    }
    sections.push((current_name, text[body_start..].trim()));
    Ok(sections)
}

fn parse_ros2_msg_struct(path: &[String], source: &str) -> Result<ParsedStruct, String> {
    let mut fields = Vec::new();
    let mut field_names = HashSet::new();
    for (line_index, raw) in source.lines().enumerate() {
        let code = raw.split('#').next().unwrap_or_default().trim();
        if code.is_empty() {
            continue;
        }
        let mut tokens = code.split_ascii_whitespace();
        let type_token = tokens.next().unwrap_or_default();
        let declaration = tokens
            .next()
            .ok_or_else(|| format!("ROS 2 .msg line {} is missing a field name", line_index + 1))?;
        if declaration.contains('=')
            || tokens
                .clone()
                .next()
                .is_some_and(|token| token.starts_with('='))
        {
            continue;
        }
        validate_field_name(declaration)?;
        if !field_names.insert(declaration) {
            return Err(format!(
                "ROS 2 .msg line {} duplicates field {declaration:?}",
                line_index + 1
            ));
        }
        let (ty, fixed_len) = parse_ros2_msg_type(type_token, path)?;
        fields.push(ParsedField {
            name: declaration.to_owned(),
            ty,
            fixed_len,
        });
    }
    Ok(ParsedStruct {
        fields,
        extensibility: Extensibility::Appendable,
    })
}

fn parse_ros2_msg_type(
    token: &str,
    parent: &[String],
) -> Result<(TypeExpr, Option<usize>), String> {
    let (base, array) = if let Some(open) = token.find('[') {
        if !token.ends_with(']') {
            return Err(format!("invalid ROS 2 array type {token:?}"));
        }
        (&token[..open], Some(&token[open + 1..token.len() - 1]))
    } else {
        (token, None)
    };
    let ty = parse_ros2_msg_scalar(base, parent)?;
    match array {
        None => Ok((ty, None)),
        Some("") => Ok((
            TypeExpr::Sequence {
                elem: Box::new(ty),
                max_len: None,
            },
            None,
        )),
        Some(bound) if bound.starts_with("<=") => {
            let maximum = parse_bound(&bound[2..], "ROS 2 sequence")?;
            Ok((
                TypeExpr::Sequence {
                    elem: Box::new(ty),
                    max_len: Some(maximum),
                },
                None,
            ))
        }
        Some(bound) => Ok((ty, Some(parse_bound(bound, "ROS 2 fixed array")?))),
    }
}

fn parse_ros2_msg_scalar(token: &str, parent: &[String]) -> Result<TypeExpr, String> {
    if let Some(bound) = token.strip_prefix("string<=") {
        return Ok(TypeExpr::BoundedString(parse_bound(bound, "ROS 2 string")?));
    }
    if token == "wstring" || token.starts_with("wstring<=") {
        return Err("ROS 2 wstring decoding is not supported".to_owned());
    }
    if let Some(primitive) = primitive_from_ros_name(token) {
        return Ok(TypeExpr::Primitive(primitive));
    }
    let path = if token.contains('/') {
        normalize_ros2_path(token)?
    } else {
        validate_type_name(token)?;
        vec![parent[0].clone(), "msg".to_owned(), token.to_owned()]
    };
    Ok(TypeExpr::Named {
        path,
        scope: Vec::new(),
        absolute: true,
    })
}

fn primitive_from_ros_name(token: &str) -> Option<PrimitiveType> {
    Some(match token {
        "bool" | "boolean" => PrimitiveType::Bool,
        "byte" | "char" | "uint8" => PrimitiveType::U8,
        "int8" => PrimitiveType::I8,
        "int16" => PrimitiveType::I16,
        "int32" => PrimitiveType::I32,
        "int64" => PrimitiveType::I64,
        "uint16" => PrimitiveType::U16,
        "uint32" => PrimitiveType::U32,
        "uint64" => PrimitiveType::U64,
        "float32" => PrimitiveType::F32,
        "float64" => PrimitiveType::F64,
        "string" => PrimitiveType::String,
        _ => return None,
    })
}

fn parse_bound(value: &str, context: &str) -> Result<usize, String> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!(
            "{context} bound {value:?} is not a decimal integer"
        ));
    }
    let bound = value
        .parse::<usize>()
        .map_err(|_| format!("{context} bound {value:?} does not fit this platform"))?;
    if bound == 0 {
        return Err(format!("{context} bounds must be greater than zero"));
    }
    Ok(bound)
}

/// `builtin_interfaces/msg/Time` and `Duration` share one `{int32 sec, uint32 nanosec}` definition;
/// a bundle that omits them still has to decode them identically.
fn insert_ros2_builtin_structs(structs: &mut HashMap<Vec<String>, ParsedStruct>) {
    for name in ["Time", "Duration"] {
        let path = vec![
            "builtin_interfaces".to_owned(),
            "msg".to_owned(),
            name.to_owned(),
        ];
        structs.entry(path).or_insert_with(|| ParsedStruct {
            fields: vec![
                ParsedField {
                    name: "sec".to_owned(),
                    ty: TypeExpr::Primitive(PrimitiveType::I32),
                    fixed_len: None,
                },
                ParsedField {
                    name: "nanosec".to_owned(),
                    ty: TypeExpr::Primitive(PrimitiveType::U32),
                    fixed_len: None,
                },
            ],
            extensibility: Extensibility::Appendable,
        });
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TokenKind {
    Ident(String),
    Number(String),
    Literal,
    Symbol(char),
    Scope,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    line: usize,
    column: usize,
}

fn lex_idl(source: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let mut index = 0usize;
    let mut line = 1usize;
    let mut column = 1usize;
    let mut line_has_token = false;
    while index < source.len() {
        let rest = &source[index..];
        let character = rest.chars().next().expect("index is in source");
        if character.is_whitespace() {
            index += character.len_utf8();
            if character == '\n' {
                line += 1;
                column = 1;
                line_has_token = false;
            } else {
                column += 1;
            }
            continue;
        }
        if rest.starts_with("//") {
            while index < source.len() && !source[index..].starts_with('\n') {
                let current = source[index..].chars().next().expect("index is in source");
                index += current.len_utf8();
                column += 1;
            }
            continue;
        }
        if rest.starts_with("/*") {
            index += 2;
            column += 2;
            let mut closed = false;
            while index < source.len() {
                if source[index..].starts_with("*/") {
                    index += 2;
                    column += 2;
                    closed = true;
                    break;
                }
                let current = source[index..].chars().next().expect("index is in source");
                index += current.len_utf8();
                if current == '\n' {
                    line += 1;
                    column = 1;
                    line_has_token = false;
                } else {
                    column += 1;
                }
            }
            if !closed {
                return Err("ROS 2 IDL has an unterminated block comment".to_owned());
            }
            continue;
        }
        if character == '#' && !line_has_token {
            while index < source.len() && !source[index..].starts_with('\n') {
                let current = source[index..].chars().next().expect("index is in source");
                index += current.len_utf8();
                column += 1;
            }
            continue;
        }
        let token_line = line;
        let token_column = column;
        let kind = if rest.starts_with("::") {
            index += 2;
            column += 2;
            TokenKind::Scope
        } else if character.is_ascii_alphabetic() || character == '_' {
            let start = index;
            while index < source.len() {
                let current = source[index..].chars().next().expect("index is in source");
                if !(current.is_ascii_alphanumeric() || current == '_') {
                    break;
                }
                index += current.len_utf8();
                column += 1;
            }
            TokenKind::Ident(source[start..index].to_owned())
        } else if character.is_ascii_digit() {
            let start = index;
            while index < source.len()
                && source[index..]
                    .chars()
                    .next()
                    .is_some_and(|current| current.is_ascii_digit())
            {
                index += 1;
                column += 1;
            }
            TokenKind::Number(source[start..index].to_owned())
        } else if matches!(character, '\'' | '"') {
            let quote = character;
            index += quote.len_utf8();
            column += 1;
            let mut escaped = false;
            let mut closed = false;
            while index < source.len() {
                let current = source[index..].chars().next().expect("index is in source");
                index += current.len_utf8();
                column += 1;
                if escaped {
                    escaped = false;
                } else if current == '\\' {
                    escaped = true;
                } else if current == quote {
                    closed = true;
                    break;
                } else if current == '\n' {
                    return Err(format!(
                        "ROS 2 IDL line {token_line}:{token_column} has a multiline literal"
                    ));
                }
            }
            if !closed {
                return Err(format!(
                    "ROS 2 IDL line {token_line}:{token_column} has an unterminated literal"
                ));
            }
            TokenKind::Literal
        } else if "{}()<>[];,@=:+-.*%&|^~!?/".contains(character) {
            index += character.len_utf8();
            column += 1;
            TokenKind::Symbol(character)
        } else {
            return Err(format!(
                "unsupported ROS 2 IDL character {character:?} at {line}:{column}"
            ));
        };
        tokens.push(Token {
            kind,
            line: token_line,
            column: token_column,
        });
        line_has_token = true;
    }
    Ok(tokens)
}

#[derive(Default)]
struct ParsedAnnotations {
    extensibility: Option<Extensibility>,
}

struct IdlParser {
    tokens: Vec<Token>,
    position: usize,
    modules: Vec<String>,
    structs: HashMap<Vec<String>, ParsedStruct>,
    enums: HashSet<Vec<String>>,
}

struct ParsedIdl {
    structs: HashMap<Vec<String>, ParsedStruct>,
    enums: HashSet<Vec<String>>,
}

impl IdlParser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            position: 0,
            modules: Vec::new(),
            structs: HashMap::new(),
            enums: HashSet::new(),
        }
    }

    fn parse(mut self) -> Result<ParsedIdl, String> {
        while !self.eof() {
            self.parse_declaration()?;
        }
        Ok(ParsedIdl {
            structs: self.structs,
            enums: self.enums,
        })
    }

    fn parse_declaration(&mut self) -> Result<(), String> {
        let annotations = self.parse_annotations()?;
        let keyword = self.expect_ident("declaration")?;
        match keyword.as_str() {
            "module" => self.parse_module(),
            "struct" => self.parse_struct(annotations),
            "enum" => self.parse_enum(),
            "const" | "import" => self.skip_until_semicolon(&format!("{keyword} declaration")),
            "union" | "typedef" | "bitmask" | "bitset" => {
                Err(self.error_here(format!("unsupported IDL declaration {keyword:?}")))
            }
            other => Err(self.error_here(format!("unexpected IDL declaration {other:?}"))),
        }
    }

    fn parse_module(&mut self) -> Result<(), String> {
        let name = self.expect_ident("module name")?;
        self.expect_symbol('{')?;
        if self.modules.len() >= MAX_SCHEMA_NESTING_DEPTH {
            return Err(self.error_here(format!(
                "IDL module nesting exceeds {MAX_SCHEMA_NESTING_DEPTH} levels"
            )));
        }
        self.modules.push(name);
        while !self.consume_symbol('}') {
            if self.eof() {
                return Err(self.error_here("unterminated IDL module"));
            }
            self.parse_declaration()?;
        }
        self.modules.pop();
        self.consume_symbol(';');
        Ok(())
    }

    fn parse_struct(&mut self, annotations: ParsedAnnotations) -> Result<(), String> {
        let name = self.expect_ident("struct name")?;
        if self.consume_symbol(':') {
            return Err(self.error_here("IDL struct inheritance is not supported"));
        }
        self.expect_symbol('{')?;
        let mut fields = Vec::new();
        let mut field_names = HashSet::new();
        while !self.consume_symbol('}') {
            if self.eof() {
                return Err(self.error_here("unterminated IDL struct"));
            }
            self.parse_annotations()?;
            if self.peek_ident("const") {
                self.position += 1;
                self.skip_until_semicolon("const declaration")?;
                continue;
            }
            let ty = self.parse_type()?;
            loop {
                let field_name = self.expect_ident("field name")?;
                validate_field_name(&field_name)?;
                if !field_names.insert(field_name.clone()) {
                    return Err(self.error_here(format!(
                        "duplicate field {field_name:?} in IDL struct {name:?}"
                    )));
                }
                let fixed_len = if self.consume_symbol('[') {
                    let bound = self.expect_bound("fixed array")?;
                    self.expect_symbol(']')?;
                    if self.peek_symbol('[') {
                        return Err(
                            self.error_here("multidimensional IDL arrays are not supported")
                        );
                    }
                    Some(bound)
                } else {
                    None
                };
                fields.push(ParsedField {
                    name: field_name,
                    ty: ty.clone(),
                    fixed_len,
                });
                if self.consume_symbol('=') {
                    self.skip_initializer()?;
                }
                if self.consume_symbol(',') {
                    continue;
                }
                self.expect_symbol(';')?;
                break;
            }
        }
        self.expect_symbol(';')?;
        let mut path = self.modules.clone();
        path.push(name);
        let definition = ParsedStruct {
            fields,
            extensibility: annotations.extensibility.unwrap_or_default(),
        };
        if self.structs.insert(path.clone(), definition).is_some() || self.enums.contains(&path) {
            return Err(format!("duplicate ROS 2 IDL type {}", path.join("::")));
        }
        Ok(())
    }

    fn parse_enum(&mut self) -> Result<(), String> {
        let name = self.expect_ident("enum name")?;
        self.expect_symbol('{')?;
        while !self.consume_symbol('}') {
            self.parse_annotations()?;
            self.expect_ident("enum variant")?;
            if self.consume_symbol('=') {
                self.skip_expression_until(&[',', '}'])?;
            }
            if self.consume_symbol(',') {
                continue;
            }
            if !self.peek_symbol('}') {
                return Err(self.error_here("expected ',' or '}' in IDL enum"));
            }
        }
        self.expect_symbol(';')?;
        let mut path = self.modules.clone();
        path.push(name);
        if !self.enums.insert(path.clone()) || self.structs.contains_key(&path) {
            return Err(format!("duplicate ROS 2 IDL type {}", path.join("::")));
        }
        Ok(())
    }

    fn parse_annotations(&mut self) -> Result<ParsedAnnotations, String> {
        let mut parsed = ParsedAnnotations::default();
        while self.consume_symbol('@') {
            let name = self.parse_scoped_name(false)?.0;
            let terminal = name.last().map(String::as_str).unwrap_or_default();
            let arguments = if self.consume_symbol('(') {
                Some(self.collect_balanced_parentheses()?)
            } else {
                None
            };
            match terminal {
                "key" | "default" | "verbatim" => {}
                "appendable" => parsed.extensibility = Some(Extensibility::Appendable),
                "final" => parsed.extensibility = Some(Extensibility::Final),
                "extensibility" => {
                    let identifiers = arguments
                        .as_deref()
                        .unwrap_or_default()
                        .iter()
                        .filter_map(|token| match &token.kind {
                            TokenKind::Ident(value) => Some(value.as_str()),
                            _ => None,
                        })
                        .filter(|value| {
                            value.eq_ignore_ascii_case("final")
                                || value.eq_ignore_ascii_case("appendable")
                                || value.eq_ignore_ascii_case("mutable")
                        })
                        .collect::<Vec<_>>();
                    parsed.extensibility = match identifiers.as_slice() {
                        [value] if value.eq_ignore_ascii_case("final") => {
                            Some(Extensibility::Final)
                        }
                        [value] if value.eq_ignore_ascii_case("appendable") => {
                            Some(Extensibility::Appendable)
                        }
                        _ => {
                            return Err(self.error_here(
                                "mutable or malformed @extensibility is not supported",
                            ));
                        }
                    };
                }
                _ => {
                    return Err(self.error_here(format!(
                        "unsupported ROS 2 IDL annotation @{}",
                        name.join("::")
                    )));
                }
            }
        }
        Ok(parsed)
    }

    fn collect_balanced_parentheses(&mut self) -> Result<Vec<Token>, String> {
        let start = self.position;
        let mut depth = 1usize;
        while let Some(token) = self.tokens.get(self.position) {
            match token.kind {
                TokenKind::Symbol('(') => depth += 1,
                TokenKind::Symbol(')') => {
                    depth -= 1;
                    if depth == 0 {
                        let values = self.tokens[start..self.position].to_vec();
                        self.position += 1;
                        return Ok(values);
                    }
                }
                _ => {}
            }
            self.position += 1;
        }
        Err(self.error_here("unterminated IDL annotation arguments"))
    }

    fn parse_type(&mut self) -> Result<TypeExpr, String> {
        self.parse_type_at_depth(0)
    }

    fn parse_type_at_depth(&mut self, depth: usize) -> Result<TypeExpr, String> {
        if depth > MAX_SCHEMA_NESTING_DEPTH {
            return Err(self.error_here(format!(
                "IDL type nesting exceeds {MAX_SCHEMA_NESTING_DEPTH} levels"
            )));
        }
        if self.consume_ident("sequence") {
            self.expect_symbol('<')?;
            let elem = self.parse_type_at_depth(depth + 1)?;
            let max_len = if self.consume_symbol(',') {
                Some(self.expect_bound("sequence")?)
            } else {
                None
            };
            self.expect_symbol('>')?;
            return Ok(TypeExpr::Sequence {
                elem: Box::new(elem),
                max_len,
            });
        }
        if self.consume_ident("string") {
            return if self.consume_symbol('<') {
                let bound = self.expect_bound("string")?;
                self.expect_symbol('>')?;
                Ok(TypeExpr::BoundedString(bound))
            } else {
                Ok(TypeExpr::Primitive(PrimitiveType::String))
            };
        }
        if self.consume_ident("wstring") {
            return Err(self.error_here("ROS 2 wstring decoding is not supported"));
        }
        if self.consume_ident("wchar") {
            return Err(self.error_here("ROS 2 wchar decoding is not supported"));
        }
        if self.consume_ident("unsigned") {
            if self.consume_ident("short") {
                return Ok(TypeExpr::Primitive(PrimitiveType::U16));
            }
            self.expect_keyword("long")?;
            return if self.consume_ident("long") {
                Ok(TypeExpr::Primitive(PrimitiveType::U64))
            } else {
                Ok(TypeExpr::Primitive(PrimitiveType::U32))
            };
        }
        if self.consume_ident("long") {
            if self.consume_ident("double") {
                return Err(self.error_here("IDL long double is not supported"));
            }
            return if self.consume_ident("long") {
                Ok(TypeExpr::Primitive(PrimitiveType::I64))
            } else {
                Ok(TypeExpr::Primitive(PrimitiveType::I32))
            };
        }
        if self.consume_ident("short") {
            return Ok(TypeExpr::Primitive(PrimitiveType::I16));
        }
        if let Some(name) = self.peek_ident_value() {
            if let Some(primitive) = primitive_from_idl_name(name) {
                self.position += 1;
                return Ok(TypeExpr::Primitive(primitive));
            }
        }
        let (path, absolute) = self.parse_scoped_name(true)?;
        Ok(TypeExpr::Named {
            path,
            scope: self.modules.clone(),
            absolute,
        })
    }

    fn parse_scoped_name(&mut self, leading_scope: bool) -> Result<(Vec<String>, bool), String> {
        let absolute = leading_scope && self.consume_scope();
        let mut path = vec![self.expect_ident("type name")?];
        while self.consume_scope() {
            path.push(self.expect_ident("scoped type component")?);
        }
        Ok((path, absolute))
    }

    fn expect_bound(&mut self, context: &str) -> Result<usize, String> {
        let token = self
            .tokens
            .get(self.position)
            .ok_or_else(|| self.error_here(format!("missing {context} bound")))?;
        let TokenKind::Number(value) = &token.kind else {
            return Err(
                self.error_here(format!("{context} bounds must be decimal integer literals"))
            );
        };
        let value = parse_bound(value, context)?;
        self.position += 1;
        Ok(value)
    }

    fn skip_initializer(&mut self) -> Result<(), String> {
        self.skip_expression_until(&[',', ';'])
    }

    fn skip_expression_until(&mut self, delimiters: &[char]) -> Result<(), String> {
        let mut nesting = Vec::new();
        while let Some(token) = self.tokens.get(self.position) {
            match token.kind {
                TokenKind::Symbol(open @ ('(' | '[' | '{')) => nesting.push(open),
                TokenKind::Symbol(')' | ']' | '}') if !nesting.is_empty() => {
                    nesting.pop();
                }
                TokenKind::Symbol(symbol) if nesting.is_empty() && delimiters.contains(&symbol) => {
                    return Ok(())
                }
                _ => {}
            }
            self.position += 1;
        }
        Err(self.error_here("unterminated IDL expression"))
    }

    fn skip_until_semicolon(&mut self, context: &str) -> Result<(), String> {
        while !self.consume_symbol(';') {
            if self.eof() {
                return Err(self.error_here(format!("unterminated {context}")));
            }
            self.position += 1;
        }
        Ok(())
    }

    fn expect_keyword(&mut self, keyword: &str) -> Result<(), String> {
        if self.consume_ident(keyword) {
            Ok(())
        } else {
            Err(self.error_here(format!("expected IDL keyword {keyword:?}")))
        }
    }

    fn expect_ident(&mut self, context: &str) -> Result<String, String> {
        let Some(token) = self.tokens.get(self.position) else {
            return Err(self.error_here(format!("missing {context}")));
        };
        let TokenKind::Ident(value) = &token.kind else {
            return Err(self.error_here(format!("expected {context}")));
        };
        self.position += 1;
        Ok(value.clone())
    }

    fn expect_symbol(&mut self, symbol: char) -> Result<(), String> {
        if self.consume_symbol(symbol) {
            Ok(())
        } else {
            Err(self.error_here(format!("expected {symbol:?}")))
        }
    }

    fn consume_ident(&mut self, expected: &str) -> bool {
        if self.peek_ident(expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn consume_symbol(&mut self, expected: char) -> bool {
        if self.peek_symbol(expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn consume_scope(&mut self) -> bool {
        if matches!(
            self.tokens.get(self.position).map(|token| &token.kind),
            Some(TokenKind::Scope)
        ) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn peek_ident(&self, expected: &str) -> bool {
        self.peek_ident_value() == Some(expected)
    }

    fn peek_ident_value(&self) -> Option<&str> {
        match self.tokens.get(self.position).map(|token| &token.kind) {
            Some(TokenKind::Ident(value)) => Some(value),
            _ => None,
        }
    }

    fn peek_symbol(&self, expected: char) -> bool {
        matches!(
            self.tokens.get(self.position).map(|token| &token.kind),
            Some(TokenKind::Symbol(symbol)) if *symbol == expected
        )
    }

    fn eof(&self) -> bool {
        self.position >= self.tokens.len()
    }

    fn error_here(&self, message: impl fmt::Display) -> String {
        self.tokens.get(self.position).map_or_else(
            || format!("ROS 2 IDL at end of input: {message}"),
            |token| format!("ROS 2 IDL at {}:{}: {message}", token.line, token.column),
        )
    }
}

fn primitive_from_idl_name(token: &str) -> Option<PrimitiveType> {
    Some(match token {
        "bool" | "boolean" => PrimitiveType::Bool,
        "int8" => PrimitiveType::I8,
        "int16" => PrimitiveType::I16,
        "int32" => PrimitiveType::I32,
        "int64" => PrimitiveType::I64,
        "uint8" | "char" => PrimitiveType::U8,
        "uint16" => PrimitiveType::U16,
        "uint32" => PrimitiveType::U32,
        "uint64" => PrimitiveType::U64,
        "float" | "float32" => PrimitiveType::F32,
        "double" | "float64" => PrimitiveType::F64,
        "octet" => PrimitiveType::Octet,
        _ => return None,
    })
}

pub(super) fn parse_ros2_idl_schema(
    schema_name: &str,
    schema_data: &[u8],
) -> Result<ResolvedSchema, String> {
    let text = std::str::from_utf8(schema_data)
        .map_err(|error| format!("ROS 2 IDL schema is not UTF-8: {error}"))?;
    let root = normalize_ros2_path(schema_name)?;
    let bodies = split_idl_bundle(&root, text)?;
    let mut structs = HashMap::new();
    let mut enums = HashSet::new();
    for (_, body) in bodies {
        let parser = IdlParser::new(lex_idl(body)?);
        let section = parser.parse()?;
        for (path, definition) in section.structs {
            if structs.insert(path.clone(), definition).is_some() || enums.contains(&path) {
                return Err(format!("duplicate ROS 2 IDL type {}", path.join("::")));
            }
        }
        for path in section.enums {
            if !enums.insert(path.clone()) || structs.contains_key(&path) {
                return Err(format!("duplicate ROS 2 IDL type {}", path.join("::")));
            }
        }
    }
    resolve_schema(root, structs, enums)
}

fn split_idl_bundle<'a>(
    root: &[String],
    text: &'a str,
) -> Result<Vec<(Vec<String>, &'a str)>, String> {
    if !text.lines().any(is_mcap_schema_separator) {
        return Ok(vec![(root.to_vec(), text)]);
    }
    split_named_bundle(text, "IDL: ", false)?
        .into_iter()
        .map(|(name, body)| {
            if name.is_empty() {
                return Err("ROS 2 IDL bundle section is missing its IDL header".to_owned());
            }
            Ok((normalize_ros2_path(&name)?, body))
        })
        .collect()
}

fn resolve_schema(
    root: Vec<String>,
    parsed: HashMap<Vec<String>, ParsedStruct>,
    enums: HashSet<Vec<String>>,
) -> Result<ResolvedSchema, String> {
    if !parsed.contains_key(&root) {
        return Err(format!(
            "ROS 2 schema does not define root type {}",
            root.join("::")
        ));
    }
    let mut structs = HashMap::with_capacity(parsed.len());
    for (path, definition) in &parsed {
        let fields = definition
            .fields
            .iter()
            .map(|field| {
                Ok(ResolvedField {
                    name: field.name.clone(),
                    ty: resolve_type(&field.ty, &parsed, &enums, 0)?,
                    fixed_len: field.fixed_len,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        structs.insert(
            path.clone(),
            ResolvedStruct {
                fields,
                extensibility: definition.extensibility,
            },
        );
    }
    Ok(ResolvedSchema { root, structs })
}

fn resolve_type(
    ty: &TypeExpr,
    structs: &HashMap<Vec<String>, ParsedStruct>,
    enums: &HashSet<Vec<String>>,
    depth: usize,
) -> Result<ResolvedType, String> {
    if depth > MAX_SCHEMA_NESTING_DEPTH {
        return Err(format!(
            "ROS 2 schema type nesting exceeds {MAX_SCHEMA_NESTING_DEPTH} levels"
        ));
    }
    Ok(match ty {
        TypeExpr::Primitive(value) => ResolvedType::Primitive(*value),
        TypeExpr::BoundedString(maximum) => ResolvedType::BoundedString(*maximum),
        TypeExpr::Sequence { elem, max_len } => ResolvedType::Sequence {
            elem: Box::new(resolve_type(elem, structs, enums, depth + 1)?),
            max_len: *max_len,
        },
        TypeExpr::Named {
            path,
            scope,
            absolute,
        } => {
            let resolved =
                resolve_named_type(path, scope, *absolute, structs, enums).ok_or_else(|| {
                    format!(
                        "ROS 2 schema cannot resolve type {} from scope {}",
                        path.join("::"),
                        scope.join("::")
                    )
                })?;
            if structs.contains_key(&resolved) {
                ResolvedType::Struct(resolved)
            } else {
                ResolvedType::Enum
            }
        }
    })
}

fn resolve_named_type(
    path: &[String],
    scope: &[String],
    absolute: bool,
    structs: &HashMap<Vec<String>, ParsedStruct>,
    enums: &HashSet<Vec<String>>,
) -> Option<Vec<String>> {
    let exists =
        |candidate: &[String]| structs.contains_key(candidate) || enums.contains(candidate);
    if absolute {
        return exists(path).then(|| path.to_vec());
    }
    for prefix in (0..=scope.len()).rev() {
        let candidate = scope[..prefix]
            .iter()
            .cloned()
            .chain(path.iter().cloned())
            .collect::<Vec<_>>();
        if exists(&candidate) {
            return Some(candidate);
        }
    }
    exists(path).then(|| path.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ros1_bounds_are_fallible_and_empty_messages_are_valid() {
        let empty = parse_ros1_schema("std_msgs/Empty", b"").unwrap();
        assert!(empty.0.fields().is_empty());
        let oversized = format!("uint8[{}] data\n", "9".repeat(100));
        assert!(parse_ros1_schema("example_msgs/Bad", oversized.as_bytes()).is_err());
    }

    #[test]
    fn ros2_msg_resolves_local_and_builtin_types() {
        let schema = parse_ros2_msg_schema(
            "example_msgs/msg/Stamped",
            b"builtin_interfaces/Time stamp\nPoint point\n\
              ================================================================================\n\
              MSG: example_msgs/msg/Point\n\
              float64 x\nfloat64 y\n",
        )
        .unwrap();
        assert_eq!(schema.structs[&schema.root].fields.len(), 2);
    }

    #[test]
    fn idl_parser_handles_inline_annotations_and_rejects_unknown_ones() {
        let schema = br#"
            module example_msgs { module msg {
              @appendable struct Keyed {
                @key uint8 id;
                sequence<octet, 8> data;
              };
            }; };
        "#;
        let parsed = parse_ros2_idl_schema("example_msgs/msg/Keyed", schema).unwrap();
        assert_eq!(parsed.structs[&parsed.root].fields.len(), 2);
        assert!(parse_ros2_idl_schema(
            "example_msgs/msg/Bad",
            b"module example_msgs { module msg { struct Bad { @unknown uint8 id; }; }; };"
        )
        .is_err());
    }

    #[test]
    fn idl_bounds_never_panic() {
        let schema = format!(
            "module example_msgs {{ module msg {{ struct Bad {{ sequence<uint8, {}> data; }}; }}; }};",
            "9".repeat(100)
        );
        assert!(parse_ros2_idl_schema("example_msgs/msg/Bad", schema.as_bytes()).is_err());
    }

    #[test]
    fn malformed_schema_prefixes_are_total() {
        let ros1 = b"uint32 value\nstring label\n";
        for end in 0..=ros1.len() {
            let result = std::panic::catch_unwind(|| {
                let _ = parse_ros1_schema("example_msgs/Value", &ros1[..end]);
            });
            assert!(result.is_ok(), "ROS 1 parser panicked at byte {end}");
        }

        let ros2_msg = b"uint32 value\nstring label\n";
        for end in 0..=ros2_msg.len() {
            let result = std::panic::catch_unwind(|| {
                let _ = parse_ros2_msg_schema("example_msgs/msg/Value", &ros2_msg[..end]);
            });
            assert!(result.is_ok(), "ROS 2 .msg parser panicked at byte {end}");
        }

        let idl = b"module example_msgs { module msg { @appendable struct Value { sequence<uint8, 8> data; }; }; };";
        for end in 0..=idl.len() {
            let result = std::panic::catch_unwind(|| {
                let _ = parse_ros2_idl_schema("example_msgs/msg/Value", &idl[..end]);
            });
            assert!(result.is_ok(), "ROS 2 IDL parser panicked at byte {end}");
        }
    }

    #[test]
    fn duplicate_fields_and_zero_bounds_are_rejected() {
        assert!(parse_ros1_schema("example_msgs/Bad", b"uint8 value\nuint16 value\n").is_err());
        assert!(parse_ros1_schema("example_msgs/Bad", b"uint8[0] values\n").is_err());
        assert!(
            parse_ros2_msg_schema("example_msgs/msg/Bad", b"uint8 value\nuint16 value\n").is_err()
        );
        assert!(parse_ros2_msg_schema("example_msgs/msg/Bad", b"uint8[<=0] values\n").is_err());
        assert!(parse_ros2_msg_schema("example_msgs/msg/Bad", b"wstring value\n").is_err());
        assert!(parse_ros2_idl_schema(
            "example_msgs/msg/Bad",
            b"module example_msgs { module msg { struct Bad { uint8 value; uint16 value; }; }; };"
        )
        .is_err());
        assert!(parse_ros2_idl_schema(
            "example_msgs/msg/Bad",
            b"module example_msgs { module msg { struct Bad { wstring value; }; }; };"
        )
        .is_err());

        let commented = parse_ros1_schema(
            "example_msgs/Commented",
            b"string value # documentation includes = punctuation\n",
        )
        .unwrap();
        assert_eq!(commented.0.fields().len(), 1);
    }
}
