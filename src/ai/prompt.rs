//! Build model-independent infer message content and output instructions.

use serde_json::Value;

/// Build model-template-independent instructions followed by the input document.
pub(crate) fn build_infer_content(
    question: &str,
    document: &str,
    instruction: Option<&str>,
) -> String {
    format!(
        "{question}{}\n\n## Document:\n{document}",
        instruction.unwrap_or("")
    )
}

pub(crate) fn build_infer_image_content(question: &str, instruction: Option<&str>) -> String {
    format!(
        "{question}\n\nBase your answer on the attached image.{}",
        instruction.unwrap_or("")
    )
}

/// Render once per schema. Scalar instructions describe the answer rather than the schema object;
/// the unchanged response_format grammar still enforces types, enum membership and numeric bounds.
pub(crate) fn json_instruction(schema: &Value, pretty: &str) -> String {
    let instruction = match schema.get("type").and_then(Value::as_str) {
        Some("boolean") => "Respond with only true or false".to_string(),
        Some("integer") => "Respond with only an integer".to_string(),
        Some("number") => "Respond with only a number".to_string(),
        Some("string") if schema.get("enum").and_then(Value::as_array).is_some() => {
            let labels = schema["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("Respond with exactly one of these JSON strings: {labels}")
        }
        _ => {
            return format!(
                "\n\nRespond with ONLY a JSON value conforming to this JSON Schema \
             (no prose, no markdown fences):\n{pretty}"
            )
        }
    };
    format!("\n\n{instruction} (no prose, no markdown fences).")
}

#[cfg(test)]
mod tests {
    #[test]
    fn scalar_instructions_describe_values_and_container_instructions_are_unchanged() {
        use serde_json::{json, Value};
        for (schema, expected) in [
            (json!({"type":"boolean"}), "Respond with only true or false"),
            (
                json!({"type":"integer","minimum":-100,"maximum":100}),
                "Respond with only an integer",
            ),
            (json!({"type":"number"}), "Respond with only a number"),
        ] {
            let pretty = serde_json::to_string_pretty(&schema).unwrap();
            let instruction = super::json_instruction(&schema, &pretty);
            assert_eq!(
                instruction,
                format!("\n\n{expected} (no prose, no markdown fences).")
            );
            assert!(
                !super::build_infer_image_content("Q", Some(&instruction)).contains("JSON Schema")
            );
        }
        let schema = json!({"type":"string","enum":["a\"b","line\nnext","é"]});
        let instruction = super::json_instruction(&schema, "unused");
        let expected = schema["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(instruction, format!("\n\nRespond with exactly one of these JSON strings: {expected} (no prose, no markdown fences)."));
        for schema in [
            json!({"type":"object","properties":{"a":{"type":"integer"}}}),
            json!({"type":"array","items":{"type":"string"}}),
        ] {
            let pretty = serde_json::to_string_pretty(&schema).unwrap();
            assert_eq!(super::json_instruction(&schema, &pretty), format!("\n\nRespond with ONLY a JSON value conforming to this JSON Schema (no prose, no markdown fences):\n{pretty}"));
        }
    }

    #[test]
    fn infer_content_sews_question_document_and_schema_without_chat_wrapper() {
        use serde_json::json;
        let schema = json!({
            "type": "object",
            "properties": {"sentiment": {"type": "string", "enum": ["positive", "negative"]}},
            "required": ["sentiment"],
        });
        let pretty = serde_json::to_string_pretty(&schema).unwrap();
        let c = super::build_infer_content(
            "Classify the sentiment",
            "the document text",
            Some(&super::json_instruction(&schema, &pretty)),
        );
        assert!(
            c.contains("Classify the sentiment"),
            "question/instruction present"
        );
        assert!(
            c.contains("## Document:\nthe document text"),
            "document sewn under the header"
        );
        assert!(
            c.contains("\"sentiment\""),
            "schema field rendered into the content"
        );
        assert!(
            c.contains("positive") && c.contains("negative"),
            "enum variants explained (the grammar alone can't convey their meaning)"
        );
        assert!(
            c.contains("JSON Schema"),
            "the soft output-format instruction"
        );
        // NO chat wrapper: the model's own template (applied by /v1/chat/completions) supplies the
        // special tokens + assistant turn — we build only the content.
        assert!(
            !c.contains("<|im_start|>") && !c.contains("<think>"),
            "no hardcoded chat wrapper"
        );
    }
}
