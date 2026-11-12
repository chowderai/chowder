//! Canonical Chowder SQL names for Arrow schemas.
//!
//! This module is the one formatting authority for both Python `Relation` metadata and SQL
//! `DESCRIBE`. Arrow and DataFusion spellings are implementation details; callers should see the
//! same logical SQL vocabulary no matter which inspection surface they use.

use std::sync::Arc;

use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Fields, IntervalUnit, Schema, TimeUnit, UnionFields, UnionMode,
};
use datafusion::common::datatype::DataTypeExt;
use datafusion::common::utils::quote_identifier;
use datafusion::common::{plan_datafusion_err, plan_err, Result as DFResult};
use datafusion::logical_expr::planner::TypePlanner;
use datafusion::logical_expr::{col, lit, EmptyRelation, LogicalPlan, LogicalPlanBuilder};
use datafusion::sql::sqlparser::ast::{
    ArrayElemTypeDef, DataType as SqlDataType, ExactNumberInfo, Expr, Ident, IntervalFields,
    SelectItem, SetExpr, Statement, TimezoneInfo, Value,
};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser;

const INDENT: &str = "    ";

fn unit(unit: &TimeUnit) -> &'static str {
    match unit {
        TimeUnit::Second => "SECOND",
        TimeUnit::Millisecond => "MILLISECOND",
        TimeUnit::Microsecond => "MICROSECOND",
        TimeUnit::Nanosecond => "NANOSECOND",
    }
}

fn indent(depth: usize) -> String {
    INDENT.repeat(depth)
}

/// Quote an identifier exactly when an unquoted spelling would not round-trip through Chowder's
/// lowercase-normalizing SQL dialect. This variant is lossless and is therefore suitable for SQL
/// that Chowder reparses as part of planning.
pub(crate) fn format_sql_identifier_lossless(name: &str) -> String {
    let quoted = quote_identifier(name);
    if quoted.as_ref() != name {
        return quoted.into_owned();
    }

    // sqlparser's keyword catalog includes many words that are still legal identifiers in a
    // SELECT projection (for example `id`, `source`, and `output`). Ask the canonical GenericDialect parser whether the spelling is *actually* an unquoted identifier instead
    // of treating membership in that broad catalog as a reason to quote it.
    // Repeat the candidate so the proof covers the first, middle, and final projection positions.
    // Clause-like words such as `select`, `limit`, `order`, and `where` can parse as identifiers
    // immediately before `FROM` yet become syntax beside a comma.
    let sql = format!("SELECT {name}, {name}, {name} FROM t");
    let bare_round_trips = Parser::parse_sql(&GenericDialect {}, &sql)
        .ok()
        .is_some_and(|statements| {
            let [Statement::Query(query)] = statements.as_slice() else {
                return false;
            };
            let SetExpr::Select(select) = query.body.as_ref() else {
                return false;
            };
            matches!(
                select.projection.as_slice(),
                [
                    SelectItem::UnnamedExpr(Expr::Identifier(first)),
                    SelectItem::UnnamedExpr(Expr::Identifier(middle)),
                    SelectItem::UnnamedExpr(Expr::Identifier(last)),
                ] if [first, middle, last].into_iter().all(|identifier| {
                    identifier.quote_style.is_none() && identifier.value == name
                })
            )
        });
    if bare_round_trips {
        name.to_owned()
    } else {
        // `quote_identifier` only considers lexical identifier safety, not whether sqlparser treats
        // a syntactically ordinary word as a keyword in this position. A name containing `"` took
        // the early quoted return above, so this wrapper is exact here.
        format!("\"{name}\"")
    }
}

/// Display-safe identifier formatting for line-oriented relation and `DESCRIBE` output. Control
/// characters become visible Rust escapes so one field cannot corrupt the surrounding rendering;
/// callers needing an executable, exact spelling use [`format_sql_identifier_lossless`].
pub(crate) fn format_sql_identifier(name: &str) -> String {
    if !name.chars().any(char::is_control) {
        return format_sql_identifier_lossless(name);
    }

    let mut visible = String::with_capacity(name.len());
    for character in name.chars() {
        if character.is_control() {
            visible.extend(character.escape_default());
        } else {
            visible.push(character);
        }
    }
    format_sql_identifier_lossless(&visible)
}

fn fields(fields: &[Arc<Field>], depth: usize, name: &str, open: char, close: char) -> String {
    let rows = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let comma = if index + 1 == fields.len() { "" } else { "," };
            format!(
                "{}{} {}{}",
                indent(depth + 1),
                format_sql_identifier(field.name()),
                format_sql_type_inner(field.data_type(), depth + 1),
                comma
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("{name}{open}\n{rows}\n{}{close}", indent(depth))
}

/// Append DataFusion's native fixed-array postfix without exposing sqlparser's `>>[N]` binding
/// bug. One trailing `>` is unambiguous; adjacent closers must be separated so `[N]` binds to the
/// complete rendered inner type when the spelling is pasted back into SQL.
pub(crate) fn format_fixed_size_array(mut inner: String, width: i32) -> String {
    let trailing_angles = inner
        .chars()
        .rev()
        .take_while(|character| *character == '>')
        .count();
    if trailing_angles > 1 {
        inner.truncate(inner.len() - trailing_angles);
        inner.push('>');
        for _ in 1..trailing_angles {
            inner.push_str(" >");
        }
    }
    format!("{inner}[{width}]")
}

fn format_sql_type_inner(data_type: &DataType, depth: usize) -> String {
    match data_type {
        DataType::Null => "NULL".to_owned(),
        DataType::Boolean => "BOOLEAN".to_owned(),
        DataType::Int8 => "TINYINT".to_owned(),
        DataType::Int16 => "SMALLINT".to_owned(),
        DataType::Int32 => "INT".to_owned(),
        DataType::Int64 => "BIGINT".to_owned(),
        DataType::UInt8 => "TINYINT UNSIGNED".to_owned(),
        DataType::UInt16 => "SMALLINT UNSIGNED".to_owned(),
        DataType::UInt32 => "INT UNSIGNED".to_owned(),
        DataType::UInt64 => "BIGINT UNSIGNED".to_owned(),
        DataType::Float16 => "FLOAT16".to_owned(),
        DataType::Float32 => "FLOAT".to_owned(),
        DataType::Float64 => "DOUBLE".to_owned(),
        DataType::Timestamp(unit_value, timezone) => match timezone {
            Some(timezone) => format!(
                "TIMESTAMP_TZ({}, {})",
                precision(unit_value),
                Value::SingleQuotedString(timezone.to_string())
            ),
            None => format!("TIMESTAMP({})", precision(unit_value)),
        },
        DataType::Date32 | DataType::Date64 => "DATE".to_owned(),
        DataType::Time32(unit_value) | DataType::Time64(unit_value) => {
            format!("TIME({})", precision(unit_value))
        }
        DataType::Duration(unit_value) => format!("DURATION({})", unit(unit_value)),
        DataType::Interval(interval) => match interval {
            datafusion::arrow::datatypes::IntervalUnit::YearMonth => {
                "INTERVAL YEAR TO MONTH".to_owned()
            }
            datafusion::arrow::datatypes::IntervalUnit::DayTime => {
                "INTERVAL DAY TO SECOND".to_owned()
            }
            datafusion::arrow::datatypes::IntervalUnit::MonthDayNano => "INTERVAL".to_owned(),
        },
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => "BINARY".to_owned(),
        DataType::FixedSizeBinary(width) => format!("BINARY({width})"),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "VARCHAR".to_owned(),
        DataType::List(field)
        | DataType::ListView(field)
        | DataType::LargeList(field)
        | DataType::LargeListView(field) => {
            format!(
                "ARRAY<{}>",
                format_sql_type_inner(field.data_type(), depth + 1)
            )
        }
        DataType::FixedSizeList(field, width) => {
            format_fixed_size_array(format_sql_type_inner(field.data_type(), depth + 1), *width)
        }
        DataType::Struct(struct_fields) if struct_fields.is_empty() => "STRUCT".to_owned(),
        DataType::Struct(struct_fields) => fields(struct_fields, depth, "STRUCT", '<', '>'),
        DataType::Union(union_fields, mode) => {
            let union_fields = union_fields
                .iter()
                .map(|(_type_id, field)| field.clone())
                .collect::<Vec<_>>();
            // Sparse/dense is an Arrow array-layout choice, not a logical SQL distinction.
            let _ = mode;
            if union_fields.is_empty() {
                "EMPTY_UNION".to_owned()
            } else {
                fields(&union_fields, depth, "UNION", '(', ')')
            }
        }
        // Dictionary and run-end encoding are physical storage choices. Display the logical value
        // type so schema inspection does not leak how a producer happened to encode it.
        DataType::Dictionary(_index, value) => format_sql_type_inner(value, depth),
        DataType::RunEndEncoded(_run_ends, values) => {
            format_sql_type_inner(values.data_type(), depth)
        }
        DataType::Decimal32(precision, scale)
        | DataType::Decimal64(precision, scale)
        | DataType::Decimal128(precision, scale)
        | DataType::Decimal256(precision, scale) => format!("DECIMAL({precision}, {scale})"),
        DataType::Map(entries, _sorted) => match entries.data_type() {
            DataType::Struct(map_fields) if map_fields.len() == 2 => format!(
                "MAP({}, {})",
                format_sql_type_inner(map_fields[0].data_type(), depth + 1),
                format_sql_type_inner(map_fields[1].data_type(), depth + 1)
            ),
            malformed => format!("INVALID_MAP({malformed})"),
        },
    }
}

fn precision(unit: &TimeUnit) -> u8 {
    match unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 3,
        TimeUnit::Microsecond => 6,
        TimeUnit::Nanosecond => 9,
    }
}

fn parse_precision(value: u64) -> DFResult<TimeUnit> {
    match value {
        0 => Ok(TimeUnit::Second),
        3 => Ok(TimeUnit::Millisecond),
        6 => Ok(TimeUnit::Microsecond),
        9 => Ok(TimeUnit::Nanosecond),
        _ => plan_err!("time precision must be one of 0, 3, 6, or 9; got {value}"),
    }
}

fn custom_name(name: &datafusion::sql::sqlparser::ast::ObjectName) -> String {
    name.to_string().to_ascii_uppercase()
}

/// Apply Chowder/DataFusion's public identifier normalization to a parsed SQL identifier.
pub(crate) fn normalize_sql_identifier(ident: &Ident) -> String {
    if ident.quote_style.is_some() {
        ident.value.clone()
    } else {
        ident.value.to_ascii_lowercase()
    }
}

fn custom_type(name: &str, modifiers: &[String]) -> DFResult<Option<DataType>> {
    match name {
        "NULL" if modifiers.is_empty() => Ok(Some(DataType::Null)),
        "FLOAT16" if modifiers.is_empty() => Ok(Some(DataType::Float16)),
        "DURATION" if modifiers.len() == 1 => {
            Ok(Some(DataType::Duration(parse_unit(&modifiers[0])?)))
        }
        "TIMESTAMP_TZ" if modifiers.len() == 2 => {
            let precision = modifiers[0]
                .parse::<u64>()
                .map_err(|_| plan_datafusion_err!("invalid TIMESTAMP_TZ precision"))?;
            Ok(Some(DataType::Timestamp(
                parse_precision(precision)?,
                Some(modifiers[1].clone().into()),
            )))
        }
        _ => Ok(None),
    }
}

fn parse_unit(value: &str) -> DFResult<TimeUnit> {
    match value.to_ascii_uppercase().as_str() {
        "SECOND" => Ok(TimeUnit::Second),
        "MILLISECOND" => Ok(TimeUnit::Millisecond),
        "MICROSECOND" => Ok(TimeUnit::Microsecond),
        "NANOSECOND" => Ok(TimeUnit::Nanosecond),
        _ => plan_err!("unknown Arrow time unit {value}"),
    }
}

fn decimal_type(info: &ExactNumberInfo) -> DFResult<DataType> {
    let (precision, scale) = match *info {
        ExactNumberInfo::None => (38_u8, 10_i8),
        ExactNumberInfo::Precision(precision) => (
            u8::try_from(precision)
                .map_err(|_| plan_datafusion_err!("decimal precision is too large"))?,
            0,
        ),
        ExactNumberInfo::PrecisionAndScale(precision, scale) => (
            u8::try_from(precision)
                .map_err(|_| plan_datafusion_err!("decimal precision is too large"))?,
            i8::try_from(scale).map_err(|_| plan_datafusion_err!("decimal scale is too large"))?,
        ),
    };
    if precision == 0 || precision > 76 || scale.unsigned_abs() > precision {
        return plan_err!(
            "DECIMAL precision and scale must satisfy 0 < precision <= 76 and |scale| <= precision"
        );
    }
    Ok(if precision > 38 {
        DataType::Decimal256(precision, scale)
    } else {
        DataType::Decimal128(precision, scale)
    })
}

fn canonical_data_type(sql_type: &SqlDataType) -> DFResult<Option<DataType>> {
    let data_type = match sql_type {
        SqlDataType::Custom(name, modifiers) => {
            return custom_type(&custom_name(name), modifiers);
        }
        SqlDataType::Boolean | SqlDataType::Bool => DataType::Boolean,
        SqlDataType::TinyInt(_) => DataType::Int8,
        SqlDataType::SmallInt(_) | SqlDataType::Int2(_) => DataType::Int16,
        SqlDataType::Int(_) | SqlDataType::Integer(_) | SqlDataType::Int4(_) => DataType::Int32,
        SqlDataType::BigInt(_) | SqlDataType::Int8(_) => DataType::Int64,
        SqlDataType::TinyIntUnsigned(_) => DataType::UInt8,
        SqlDataType::SmallIntUnsigned(_) | SqlDataType::Int2Unsigned(_) => DataType::UInt16,
        SqlDataType::IntUnsigned(_)
        | SqlDataType::IntegerUnsigned(_)
        | SqlDataType::Int4Unsigned(_) => DataType::UInt32,
        SqlDataType::BigIntUnsigned(_) | SqlDataType::Int8Unsigned(_) => DataType::UInt64,
        SqlDataType::Float(ExactNumberInfo::None) | SqlDataType::Real | SqlDataType::Float4 => {
            DataType::Float32
        }
        SqlDataType::Double(ExactNumberInfo::None)
        | SqlDataType::DoublePrecision
        | SqlDataType::Float8 => DataType::Float64,
        SqlDataType::Varchar(_) => DataType::Utf8,
        SqlDataType::Timestamp(
            precision_value,
            TimezoneInfo::None | TimezoneInfo::WithoutTimeZone,
        ) => DataType::Timestamp(parse_precision(precision_value.unwrap_or(9))?, None),
        SqlDataType::Date => DataType::Date32,
        SqlDataType::Time(Some(precision_value), TimezoneInfo::None) => {
            let unit = parse_precision(*precision_value)?;
            if matches!(unit, TimeUnit::Second | TimeUnit::Millisecond) {
                DataType::Time32(unit)
            } else {
                DataType::Time64(unit)
            }
        }
        SqlDataType::Binary(width) => match width {
            Some(width) => DataType::FixedSizeBinary(i32::try_from(*width).map_err(|_| {
                plan_datafusion_err!("BINARY width must fit in a signed 32-bit integer")
            })?),
            None => DataType::Binary,
        },
        SqlDataType::Decimal(info) | SqlDataType::Numeric(info) => decimal_type(info)?,
        SqlDataType::Interval {
            fields,
            precision: None,
        } => DataType::Interval(match fields {
            Some(IntervalFields::YearToMonth) => IntervalUnit::YearMonth,
            Some(IntervalFields::DayToSecond) => IntervalUnit::DayTime,
            None => IntervalUnit::MonthDayNano,
            _ => return Ok(None),
        }),
        SqlDataType::Array(ArrayElemTypeDef::AngleBracket(inner)) => {
            let Some(inner) = canonical_data_type(inner)? else {
                return Ok(None);
            };
            DataType::List(Arc::new(Field::new_list_field(inner, true)))
        }
        SqlDataType::Array(ArrayElemTypeDef::SquareBracket(inner, width)) => {
            let Some(inner) = canonical_data_type(inner)? else {
                return Ok(None);
            };
            let item = Arc::new(Field::new_list_field(inner, true));
            match width {
                Some(width) => DataType::FixedSizeList(
                    item,
                    i32::try_from(*width).map_err(|_| {
                        plan_datafusion_err!("array width must fit in a signed 32-bit integer")
                    })?,
                ),
                None => DataType::List(item),
            }
        }
        SqlDataType::Struct(sql_fields, _) => {
            let fields = sql_fields
                .iter()
                .enumerate()
                .map(|(index, sql_field)| {
                    let data_type =
                        canonical_data_type(&sql_field.field_type)?.ok_or_else(|| {
                            plan_datafusion_err!("unsupported canonical STRUCT field type")
                        })?;
                    let name = sql_field
                        .field_name
                        .as_ref()
                        .map_or_else(|| format!("c{index}"), normalize_sql_identifier);
                    Ok(Field::new(name, data_type, true))
                })
                .collect::<DFResult<Vec<_>>>()?;
            DataType::Struct(Fields::from(fields))
        }
        SqlDataType::Map(key, value) => {
            let key = canonical_data_type(key)?
                .ok_or_else(|| plan_datafusion_err!("unsupported canonical MAP key type"))?;
            let value = canonical_data_type(value)?
                .ok_or_else(|| plan_datafusion_err!("unsupported canonical MAP value type"))?;
            let entries = DataType::Struct(Fields::from(vec![
                Field::new("key", key, false),
                Field::new("value", value, true),
            ]));
            DataType::Map(Arc::new(Field::new("entries", entries, false)), false)
        }
        SqlDataType::Union(sql_fields) => {
            let fields = sql_fields
                .iter()
                .map(|sql_field| {
                    let data_type =
                        canonical_data_type(&sql_field.field_type)?.ok_or_else(|| {
                            plan_datafusion_err!("unsupported canonical UNION field type")
                        })?;
                    Ok(Field::new(
                        normalize_sql_identifier(&sql_field.field_name),
                        data_type,
                        true,
                    ))
                })
                .collect::<DFResult<Vec<_>>>()?;
            DataType::Union(UnionFields::try_from_fields(fields)?, UnionMode::Dense)
        }
        _ => return Ok(None),
    };
    Ok(Some(data_type))
}

/// DataFusion's supported extension seam for the Arrow-only pieces of Chowder's canonical SQL
/// vocabulary. Standard SQL types pass through the same converter as the extension types when
/// nested in MAP/UNION, so a formatter result is valid in every type position.
#[derive(Debug, Default)]
pub(crate) struct ChowderTypePlanner;

impl TypePlanner for ChowderTypePlanner {
    fn plan_type_field(&self, sql_type: &SqlDataType) -> DFResult<Option<FieldRef>> {
        let extension = match sql_type {
            SqlDataType::Custom(name, modifiers) => custom_type(&custom_name(name), modifiers)?,
            SqlDataType::Time(Some(_), TimezoneInfo::None)
            | SqlDataType::Binary(_)
            | SqlDataType::Interval { .. }
            | SqlDataType::Map(_, _)
            | SqlDataType::Union(_) => canonical_data_type(sql_type)?,
            _ => None,
        };
        Ok(extension.map(DataTypeExt::into_nullable_field_ref))
    }
}

pub(crate) fn format_sql_type(data_type: &DataType) -> String {
    format_sql_type_inner(data_type, 0)
}

pub(crate) fn format_sql_schema(schema: &Schema) -> Vec<(String, String)> {
    schema
        .fields()
        .iter()
        .map(|field| {
            (
                format_sql_identifier(field.name()),
                format_sql_type(field.data_type()),
            )
        })
        .collect()
}

/// Replace DataFusion's `DescribeTable` leaf with an equivalent values relation whose type strings
/// come from the same formatter exported to Python. This is a logical-plan rewrite, so iteration,
/// Arrow C stream export, nested SQL composition, and every materializer observe identical values.
pub(crate) fn normalize_describe(plan: LogicalPlan) -> DFResult<LogicalPlan> {
    let LogicalPlan::DescribeTable(describe) = plan else {
        return Ok(plan);
    };
    let rows = describe
        .schema
        .fields()
        .iter()
        .map(|field| {
            vec![
                lit(field.name().to_owned()),
                lit(format_sql_type(field.data_type())),
                lit(if field.is_nullable() { "YES" } else { "NO" }),
            ]
        })
        .collect::<Vec<_>>();
    if rows.is_empty() {
        return Ok(LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: describe.output_schema,
        }));
    }
    let projection = describe
        .output_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| col(format!("column{}", index + 1)).alias(field.name()))
        .collect::<Vec<_>>();
    LogicalPlanBuilder::values_with_schema(rows, &describe.output_schema)?
        .project(projection)?
        .build()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{
        DataType, Field, Fields, IntervalUnit, TimeUnit, UnionFields, UnionMode,
    };
    use datafusion::execution::context::SessionContext;
    use datafusion::execution::session_state::SessionStateBuilder;

    use super::{
        format_sql_identifier, format_sql_identifier_lossless, format_sql_type, ChowderTypePlanner,
    };
    use crate::ai::schema::parse_infer_schema;

    fn nested_double_lists() -> DataType {
        DataType::List(Arc::new(Field::new_list_field(
            DataType::List(Arc::new(Field::new_list_field(DataType::Float64, true))),
            true,
        )))
    }

    #[test]
    fn identifiers_quote_only_when_round_trip_requires_it() {
        for ordinary in [
            "ordinary_name",
            "id",
            "name",
            "value",
            "type",
            "source",
            "metadata",
            "output",
            "error",
        ] {
            assert_eq!(format_sql_identifier(ordinary), ordinary);
        }
        assert_eq!(format_sql_identifier("customer id"), "\"customer id\"");
        assert_eq!(format_sql_identifier("MixedCase"), "\"MixedCase\"");
        assert_eq!(format_sql_identifier("a\"b"), "\"a\"\"b\"");
        assert_eq!(format_sql_identifier("a$b"), "\"a$b\"");
        for keyword in [
            "null",
            "true",
            "not",
            "exists",
            "current_date",
            "interval",
            "all",
            "distinct",
            "struct",
            "trim",
            "current_timestamp",
            "select",
            "limit",
            "order",
            "where",
        ] {
            assert_eq!(format_sql_identifier(keyword), format!("\"{keyword}\""));
        }
        assert_eq!(format_sql_identifier("line\nbreak"), "\"line\\nbreak\"");
        assert_eq!(format_sql_identifier("a\"b\nbreak"), "\"a\"\"b\\nbreak\"");
        assert_eq!(
            format_sql_identifier_lossless("line\nbreak"),
            "\"line\nbreak\""
        );
        assert_eq!(
            format_sql_identifier_lossless("a\"b\nbreak"),
            "\"a\"\"b\nbreak\""
        );
    }

    #[test]
    fn logical_types_erase_storage_variants_and_format_nested_types() {
        assert_eq!(format_sql_type(&DataType::Int64), "BIGINT");
        assert_eq!(format_sql_type(&DataType::LargeUtf8), "VARCHAR");
        assert_eq!(
            format_sql_type(&DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Utf8),
            )),
            "VARCHAR"
        );
        assert_eq!(
            format_sql_type(&DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                768,
            )),
            "FLOAT[768]"
        );
        assert_eq!(
            format_sql_type(&DataType::FixedSizeList(
                Arc::new(Field::new_list_field(nested_double_lists(), true)),
                3,
            )),
            "ARRAY<ARRAY<DOUBLE> >[3]"
        );
        assert_eq!(
            format_sql_type(&DataType::Struct(Fields::from(vec![
                Field::new("output", DataType::Boolean, true),
                Field::new("input_tokens", DataType::Int64, true),
            ]))),
            "STRUCT<\n    output BOOLEAN,\n    input_tokens BIGINT\n>"
        );
        assert_eq!(
            format_sql_type(&DataType::Timestamp(
                TimeUnit::Microsecond,
                Some("America/New_York".into()),
            )),
            "TIMESTAMP_TZ(6, 'America/New_York')"
        );
        // A malformed Arrow MAP has no SQL type to round-trip. Keep it visibly diagnostic rather
        // than fabricating key/value types; valid MAPs are covered by the fixed-point test below.
        assert_eq!(
            format_sql_type(&DataType::Map(
                Arc::new(Field::new("entries", DataType::Int32, false)),
                false,
            )),
            "INVALID_MAP(Int32)"
        );
        // An empty Arrow union cannot be planned safely as a CAST target. Keep it diagnostic-only
        // instead of advertising a public SQL type that reaches an Arrow physical-planner panic.
        assert_eq!(
            format_sql_type(&DataType::Union(UnionFields::empty(), UnionMode::Dense)),
            "EMPTY_UNION"
        );
    }

    #[tokio::test]
    async fn every_valid_formatter_arm_is_a_plannable_fixed_point() {
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_type_planner(Arc::new(ChowderTypePlanner))
            .build();
        let ctx = SessionContext::new_with_state(state);
        let struct_type = DataType::Struct(Fields::from(vec![
            Field::new("select", DataType::Boolean, true),
            Field::new(
                "nested",
                DataType::List(Arc::new(Field::new_list_field(DataType::UInt16, true))),
                true,
            ),
        ]));
        let union_fields = UnionFields::from_fields(vec![
            Field::new("number", DataType::Int64, true),
            Field::new("text", DataType::Utf8, true),
        ]);
        let map_entries = DataType::Struct(Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", DataType::Int64, true),
        ]));
        let types = vec![
            DataType::Null,
            DataType::Boolean,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::Timestamp(TimeUnit::Second, None),
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/St_John's".into())),
            DataType::Date32,
            DataType::Date64,
            DataType::Time32(TimeUnit::Second),
            DataType::Time32(TimeUnit::Millisecond),
            DataType::Time64(TimeUnit::Microsecond),
            DataType::Time64(TimeUnit::Nanosecond),
            DataType::Duration(TimeUnit::Second),
            DataType::Duration(TimeUnit::Millisecond),
            DataType::Duration(TimeUnit::Microsecond),
            DataType::Duration(TimeUnit::Nanosecond),
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Interval(IntervalUnit::DayTime),
            DataType::Interval(IntervalUnit::MonthDayNano),
            DataType::Binary,
            DataType::LargeBinary,
            DataType::BinaryView,
            DataType::FixedSizeBinary(16),
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true))),
            DataType::ListView(Arc::new(Field::new_list_field(DataType::Int64, true))),
            DataType::LargeList(Arc::new(Field::new_list_field(DataType::Int64, true))),
            DataType::LargeListView(Arc::new(Field::new_list_field(DataType::Int64, true))),
            DataType::FixedSizeList(
                Arc::new(Field::new_list_field(struct_type.clone(), true)),
                3,
            ),
            DataType::FixedSizeList(
                Arc::new(Field::new_list_field(nested_double_lists(), true)),
                3,
            ),
            DataType::Struct(Fields::empty()),
            struct_type,
            DataType::Union(union_fields.clone(), UnionMode::Sparse),
            DataType::Union(union_fields, UnionMode::Dense),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", DataType::Utf8, true)),
            ),
            DataType::Decimal32(9, 2),
            DataType::Decimal64(18, -2),
            DataType::Decimal128(38, 4),
            DataType::Decimal256(76, 8),
            DataType::Map(Arc::new(Field::new("entries", map_entries, false)), true),
        ];

        for input in types {
            let rendered = format_sql_type(&input);
            let sql = format!("SELECT CAST(NULL AS {rendered}) AS value");
            let dataframe = ctx
                .sql(&sql)
                .await
                .unwrap_or_else(|error| panic!("failed to plan {rendered}: {error}"));
            let planned = dataframe.schema().field(0).data_type();
            assert_eq!(
                format_sql_type(planned),
                rendered,
                "canonical type changed after planning {sql}"
            );
        }
    }

    #[tokio::test]
    async fn infer_types_are_logically_equivalent_to_real_cast_plans() {
        let ctx = SessionContext::new();
        for spec in [
            "VARCHAR",
            "TEXT",
            "STRING",
            "BOOLEAN",
            "BOOL",
            "INT",
            "INTEGER",
            "BIGINT",
            "FLOAT",
            "REAL",
            "DOUBLE",
            "ARRAY<VARCHAR>",
            "VARCHAR[]",
            "DOUBLE[3]",
            "STRUCT<a VARCHAR, b ARRAY<INT>>",
        ] {
            let infer = parse_infer_schema(spec)
                .unwrap_or_else(|error| panic!("infer rejected {spec}: {error}"))
                .output_type();
            let cast = ctx
                .sql(&format!("SELECT CAST(NULL AS {spec}) AS value"))
                .await
                .unwrap_or_else(|error| panic!("CAST rejected {spec}: {error}"))
                .schema()
                .field(0)
                .data_type()
                .clone();
            assert_eq!(
                format_sql_type(&infer),
                format_sql_type(&cast),
                "infer and CAST disagree for {spec}: infer={infer:?}, cast={cast:?}"
            );
        }

        let binary = ctx
            .sql("SELECT CAST(NULL AS BYTEA) AS value")
            .await
            .expect("DataFusion accepts BYTEA")
            .schema()
            .field(0)
            .data_type()
            .clone();
        assert_eq!(format_sql_type(&binary), "BINARY");

        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_type_planner(Arc::new(ChowderTypePlanner))
            .build();
        let chowder_ctx = SessionContext::new_with_state(state);
        assert!(
            chowder_ctx
                .sql("SELECT CAST(NULL AS EMPTY_UNION)")
                .await
                .is_err(),
            "diagnostic-only EMPTY_UNION must not reach physical planning as a public CAST type"
        );
    }
}
