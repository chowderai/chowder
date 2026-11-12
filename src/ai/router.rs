//! Planner-level inference routing and decoding decisions.
//!
//! [`InferenceRoute`] selects the model/backend; [`Decoding`] selects classifier logprobs,
//! a JSON grammar or free-form output. Declared output type and input modality choose
//! these decisions: text Boolean uses the specialist, image Boolean the general model.
//! Free-form and structured outputs share the general route.

use std::collections::HashMap;

use datafusion::arrow::datatypes::{DataType, Field};

use super::call::is_image_type;
use super::envelope::infer_envelope_fields;
use super::schema::{GenerativeSchema, InferSchema};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum InputModality {
    Text,
    Image,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum OutputKind {
    Boolean,
    Free,
    Structured,
    Vector,
}

/// Bounded diagnostic identity for a logical AI call before many-to-one resident routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct AiCallShape {
    pub(crate) function: &'static str,
    pub(crate) modality: InputModality,
    pub(crate) output_kind: OutputKind,
}

/// WHICH weights serve the call. Also the key of the configured route/endpoint table, so a variant
/// here is a claim that a SEPARATE model must be resident — never merely that decoding differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum InferenceRoute {
    Boolean,
    Structured,
}

/// HOW the output is produced. Orthogonal to [`InferenceRoute`]: `Constrained` and `Free` share the
/// `Structured` weights and differ only in whether a grammar is imposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Decoding {
    /// Boolean readout follows the route contract: classifier probabilities/restricted label
    /// sampling, or the generative emitted-token fallback.
    Boolean,
    /// A JSON-Schema `response_format` compiled to a GBNF grammar; output decoded into the declared
    /// Arrow type.
    Constrained,
    /// No `response_format` at all — the model's raw content, taken verbatim as `Utf8`.
    Free,
}

/// The planner persists its decision on the resolved UDF return field. DataFusion carries that field
/// unchanged into both the optimized physical expression and the bare UDF invocation, so execution
/// consumes one decision instead of reconstructing routing inputs.
const PLAN_METADATA_KEY: &str = "chowder.infer.plan";

impl InferenceRoute {
    /// The configured-route key — which endpoint/pin serves this route.
    pub(crate) const fn id(self) -> &'static str {
        match self {
            Self::Boolean => "infer:bool",
            Self::Structured => "infer",
        }
    }

    /// The model-identity key: the capability table the server advertises, and the component of the
    /// results-cache identity that makes a model swap a clean miss.
    pub(crate) const fn model_key(self) -> &'static str {
        self.id()
    }
}

impl Decoding {
    /// The metadata spelling. It names the ROUTE as well as the decoding
    /// (`boolean` / `structured/constrained` / `structured/free`) so a field that survived planning
    /// cannot describe half a decision once the two stop being derivable from one another — but the
    /// route is not a stored FIELD, because today the mapping is total and one-directional and
    /// storing both would admit a `(Structured, Boolean-decoding)` pair the domain has no name for.
    /// Image `BOOL` is not that pair: it is `Structured` + `Constrained` decoding whose declared
    /// Arrow output happens to be Boolean.
    const fn id(self) -> &'static str {
        match self {
            Self::Boolean => "boolean",
            Self::Constrained => "structured/constrained",
            Self::Free => "structured/free",
        }
    }

    fn from_id(id: &str) -> Option<Self> {
        match id {
            "boolean" => Some(Self::Boolean),
            "structured/constrained" => Some(Self::Constrained),
            "structured/free" => Some(Self::Free),
            _ => None,
        }
    }
}

pub(crate) fn field_with_inference_plan(field: Field, plan: Decoding) -> Field {
    let mut metadata: HashMap<_, _> = field.metadata().clone();
    metadata.insert(PLAN_METADATA_KEY.to_string(), plan.id().to_string());
    field.with_metadata(metadata)
}

fn inference_plan_from_field(field: &Field) -> Result<Decoding, String> {
    let id = field.metadata().get(PLAN_METADATA_KEY).ok_or_else(|| {
        "infer return field has no planner-selected plan (plan-time routing did not run)"
            .to_string()
    })?;
    Decoding::from_id(id)
        .ok_or_else(|| format!("infer return field has unknown planner-selected plan {id:?}"))
}

/// Reconcile the planned route with its plan-owned output schema.
///
/// The bare UDF and operator rule share this match so new `Decoding` or `InferSchema`
/// variants cannot silently force the operator onto the serial bare-UDF path.
pub(crate) fn resolve_infer_plan(
    field: &Field,
    parsed: &InferSchema,
) -> Result<ResolvedInferPlan, String> {
    let decoding = inference_plan_from_field(field)?;
    let resolved = match (decoding, parsed) {
        (Decoding::Boolean, InferSchema::Boolean) => ResolvedInferPlan::Boolean,
        (Decoding::Free, InferSchema::Text) => ResolvedInferPlan::Generative(
            parsed
                .generative()
                .expect("TEXT always has a generative schema"),
        ),
        (Decoding::Constrained, InferSchema::Boolean | InferSchema::Constrained(_)) => {
            ResolvedInferPlan::Generative(
                parsed
                    .constrained()
                    .expect("BOOL/constrained roots always have a constrained schema"),
            )
        }
        _ => {
            return Err(format!(
                "infer planner-selected decoding {decoding:?} does not match the parsed output schema"
            ));
        }
    };

    // The UDF published this exact envelope type during planning. Execution builds from `parsed`,
    // so accepting a stale or incorrectly propagated return field here would defer the mismatch to
    // Arrow's C-Data import, where it becomes an opaque structural error. Check the whole envelope,
    // not just `output`: every field is part of the registered UDF contract.
    let expected = DataType::Struct(infer_envelope_fields(parsed.output_type()));
    if field.data_type() != &expected {
        return Err(format!(
            "infer return field type does not match its parsed output schema: expected {expected}, got {}",
            field.data_type()
        ));
    }

    Ok(resolved)
}

/// The executable shape selected by the persisted plan. Unlike `(Decoding,
/// Option<GenerativeSchema>)`, this cannot represent a Boolean transport carrying a generative
/// schema or a general-model transport with no schema artifact.
#[derive(Debug)]
pub(crate) enum ResolvedInferPlan {
    Boolean,
    Generative(GenerativeSchema),
}

pub(crate) struct InferenceSignals<'a> {
    pub(crate) output_schema: &'a InferSchema,
    pub(crate) input_type: &'a DataType,
}

pub(crate) fn infer_call_shape(signals: &InferenceSignals<'_>) -> AiCallShape {
    AiCallShape {
        function: "infer",
        modality: if is_image_type(signals.input_type) {
            InputModality::Image
        } else {
            InputModality::Text
        },
        output_kind: match signals.output_schema {
            InferSchema::Boolean => OutputKind::Boolean,
            InferSchema::Text => OutputKind::Free,
            InferSchema::Constrained(_) => OutputKind::Structured,
        },
    }
}

pub(crate) fn embed_call_shape(input_type: &DataType) -> AiCallShape {
    AiCallShape {
        function: "embed",
        modality: if is_image_type(input_type) {
            InputModality::Image
        } else {
            InputModality::Text
        },
        output_kind: OutputKind::Vector,
    }
}

/// Pick the plan from output schema + input modality. A root Boolean normally selects the
/// specialized one-token classifier, but an image selects the general multimodal weights with a
/// Boolean JSON-Schema grammar because the specialist has no vision projector.
pub(crate) fn plan_inference(signals: InferenceSignals<'_>) -> Decoding {
    let shape = infer_call_shape(&signals);
    match (shape.output_kind, shape.modality) {
        (OutputKind::Boolean, InputModality::Text) => Decoding::Boolean,
        (OutputKind::Boolean, InputModality::Image) => Decoding::Constrained,
        // Free-form text rides the SAME weights as a constrained call — only the decoding differs.
        // An image document is fine here: the general model is multimodal, so `infer(image, q, TEXT)`
        // is a VLM caption/description.
        (OutputKind::Free, _) => Decoding::Free,
        (OutputKind::Structured, _) => Decoding::Constrained,
        (OutputKind::Vector, _) => unreachable!("infer call shapes never produce vectors"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::schema::parse_infer_schema;

    fn plan_for(spec: &str, input_type: &DataType) -> Decoding {
        let parsed = parse_infer_schema(spec).expect("spec should parse");
        plan_inference(InferenceSignals {
            output_schema: &parsed,
            input_type,
        })
    }

    /// Text preserves the established output-schema routing policy.
    #[test]
    fn text_routing_is_selected_by_output_schema() {
        let cases = [
            ("BOOL", Decoding::Boolean),
            ("BOOLEAN", Decoding::Boolean),
            ("TEXT", Decoding::Free),
            ("STRING", Decoding::Free),
            ("ENUM('a','b')", Decoding::Constrained),
            ("INT", Decoding::Constrained),
            ("ARRAY<VARCHAR>", Decoding::Constrained),
            ("TEXT[]", Decoding::Constrained),
            ("STRUCT<a VARCHAR>", Decoding::Constrained),
        ];
        for (spec, decoding) in cases {
            assert_eq!(plan_for(spec, &DataType::Utf8), decoding, "{spec}");
        }
    }

    #[test]
    fn call_shapes_are_modality_and_output_aware_without_minting_residents() {
        let parsed = parse_infer_schema("BOOL").unwrap();
        assert_eq!(
            infer_call_shape(&InferenceSignals {
                output_schema: &parsed,
                input_type: &DataType::Utf8,
            }),
            AiCallShape {
                function: "infer",
                modality: InputModality::Text,
                output_kind: OutputKind::Boolean,
            }
        );
        assert_eq!(
            infer_call_shape(&InferenceSignals {
                output_schema: &parsed,
                input_type: &DataType::Binary,
            }),
            AiCallShape {
                function: "infer",
                modality: InputModality::Image,
                output_kind: OutputKind::Boolean,
            }
        );
        assert_eq!(
            embed_call_shape(&DataType::Utf8),
            AiCallShape {
                function: "embed",
                modality: InputModality::Text,
                output_kind: OutputKind::Vector,
            }
        );
        assert_eq!(
            embed_call_shape(&DataType::LargeBinary),
            AiCallShape {
                function: "embed",
                modality: InputModality::Image,
                output_kind: OutputKind::Vector,
            }
        );
    }

    /// Free-form text must not mint a second route: it shares the structured weights, endpoint and
    /// model key, and differs ONLY in decoding.
    #[test]
    fn free_form_text_shares_the_structured_weights() {
        let free = plan_for("TEXT", &DataType::Utf8);
        let constrained = plan_for("STRUCT<a VARCHAR>", &DataType::Utf8);
        assert_ne!(free, constrained);
        // Both metadata spellings name the SAME route, which is the claim: one endpoint, two
        // decodings. (`InferenceRoute::Structured` is what `AiCall` resolves the pin from.)
        assert!(free.id().starts_with("structured/"));
        assert!(constrained.id().starts_with("structured/"));
        assert_eq!(InferenceRoute::Structured.id(), "infer");
        assert_eq!(InferenceRoute::Structured.model_key(), "infer");
    }

    #[test]
    fn image_boolean_uses_the_structured_constrained_plan() {
        assert_eq!(
            plan_for("BOOL", &DataType::LargeBinary),
            Decoding::Constrained
        );
    }

    #[test]
    fn constrained_image_boolean_resolves_a_root_boolean_grammar() {
        let parsed = parse_infer_schema("BOOL").unwrap();
        let field = field_with_inference_plan(
            Field::new(
                "infer",
                DataType::Struct(infer_envelope_fields(DataType::Boolean)),
                true,
            ),
            Decoding::Constrained,
        );
        let ResolvedInferPlan::Generative(schema) = resolve_infer_plan(&field, &parsed).unwrap()
        else {
            panic!("image BOOL must resolve to the generative route")
        };
        assert_eq!(schema.output_type(), DataType::Boolean);
        assert_eq!(
            schema.constraint().unwrap().canonical_json_schema,
            &serde_json::json!({"type": "boolean"})
        );
    }

    /// An IMAGE document is legal on every plan the general (multimodal) model serves — including
    /// free-form, which is how `infer(image, q, TEXT)` captions an image.
    #[test]
    fn image_input_is_accepted_by_the_structured_route() {
        for spec in [
            "BOOLEAN",
            "VARCHAR",
            "STRUCT<caption VARCHAR>",
            "ENUM('cat','dog')",
        ] {
            assert!(
                matches!(
                    plan_for(spec, &DataType::LargeBinary),
                    Decoding::Constrained | Decoding::Free
                ),
                "{spec} should use the general model over an image"
            );
        }
    }

    #[test]
    fn planner_plan_round_trips_through_field_metadata() {
        for spec in ["BOOLEAN", "VARCHAR", "STRUCT<a VARCHAR>"] {
            let plan = plan_for(spec, &DataType::Utf8);
            let field = field_with_inference_plan(
                Field::new("infer", DataType::Boolean, true).with_metadata(HashMap::from([(
                    "existing".to_string(),
                    "value".to_string(),
                )])),
                plan,
            );
            assert_eq!(inference_plan_from_field(&field), Ok(plan), "{spec}");
            assert_eq!(
                field.metadata().get("existing").map(String::as_str),
                Some("value"),
                "{spec}"
            );
        }

        let plain = Field::new("infer", DataType::Boolean, true);
        assert!(inference_plan_from_field(&plain)
            .unwrap_err()
            .contains("plan-time routing did not run"));
    }

    #[test]
    fn resolver_rejects_free_constrained_and_boolean_mismatches() {
        let cases = [
            ("TEXT", Decoding::Constrained),
            ("ENUM('a','b')", Decoding::Free),
            ("BOOL", Decoding::Free),
            ("INT", Decoding::Boolean),
        ];
        for (spec, wrong_plan) in cases {
            let parsed = parse_infer_schema(spec).unwrap();
            let field = field_with_inference_plan(
                Field::new(
                    "infer",
                    DataType::Struct(infer_envelope_fields(parsed.output_type())),
                    true,
                ),
                wrong_plan,
            );
            let err = resolve_infer_plan(&field, &parsed).unwrap_err();
            assert!(err.contains("does not match"), "{spec}: {err}");
        }
    }

    #[test]
    fn resolver_rejects_a_stale_return_field_type() {
        let parsed = parse_infer_schema("INT").unwrap();
        let field = field_with_inference_plan(
            Field::new(
                "infer",
                DataType::Struct(infer_envelope_fields(DataType::Utf8)),
                true,
            ),
            Decoding::Constrained,
        );
        let err = resolve_infer_plan(&field, &parsed).unwrap_err();
        assert!(err.contains("return field type"), "{err}");
    }
}
