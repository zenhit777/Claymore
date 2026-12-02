use claymore_api::{
    anthropic_error, anthropic_response, list_models, openai_error, openai_response,
    parse_anthropic_messages, parse_openai_chat, ApiError, ModelDescriptor,
};
use serde_json::{json, Value};

fn models() -> Vec<ModelDescriptor> {
    vec![ModelDescriptor {
        id: "clover-local".into(),
        owned_by: "claymore".into(),
    }]
}

#[test]
fn openai_chat_request_normalizes_system_and_user_messages() {
    let request = parse_openai_chat(&json!({
        "model": "clover-local",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 24
    }))
    .unwrap();

    assert_eq!(request.model, "clover-local");
    assert_eq!(request.prompt, "System: Be concise.\n\nUser: Hello");
    assert_eq!(request.max_new_tokens, 24);
}

#[test]
fn anthropic_messages_request_normalizes_system_and_user_messages() {
    let request = parse_anthropic_messages(&json!({
        "model": "clover-local",
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 24
    }))
    .unwrap();

    assert_eq!(request.model, "clover-local");
    assert_eq!(request.prompt, "System: Be concise.\n\nUser: Hello");
    assert_eq!(request.max_new_tokens, 24);
}

#[test]
fn both_protocols_reject_tool_use_instead_of_ignoring_it() {
    let openai = parse_openai_chat(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8,
        "tools": [{"type": "function", "function": {"name": "x"}}]
    }));
    assert!(matches!(
        openai,
        Err(ApiError::UnsupportedParameter("tools"))
    ));

    let anthropic = parse_anthropic_messages(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8,
        "tools": [{"name": "x", "input_schema": {"type": "object"}}]
    }));
    assert!(matches!(
        anthropic,
        Err(ApiError::UnsupportedParameter("tools"))
    ));
}

#[test]
fn both_protocols_reject_non_text_content() {
    let openai = parse_openai_chat(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        "max_tokens": 8
    }));
    assert!(matches!(openai, Err(ApiError::UnsupportedContent)));

    let anthropic = parse_anthropic_messages(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}],
        "max_tokens": 8
    }));
    assert!(matches!(anthropic, Err(ApiError::UnsupportedContent)));
}

#[test]
fn request_validation_rejects_missing_fields_and_invalid_limits() {
    assert!(matches!(
        parse_openai_chat(&json!({"messages": [], "max_tokens": 8})),
        Err(ApiError::MissingField("model"))
    ));
    assert!(matches!(
        parse_anthropic_messages(&json!({
            "model": "clover-local", "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 0
        })),
        Err(ApiError::InvalidMaxTokens)
    ));
}

#[test]
fn response_envelopes_follow_openai_and_anthropic_shapes() {
    let openai = openai_response("clover-local", "Hello", "req-1");
    assert_eq!(openai["id"], "chatcmpl-req-1");
    assert_eq!(openai["choices"][0]["message"]["role"], "assistant");
    assert_eq!(openai["choices"][0]["message"]["content"], "Hello");
    assert_eq!(openai["choices"][0]["finish_reason"], "stop");

    let anthropic = anthropic_response("clover-local", "Hello", "req-1", 3, 1);
    assert_eq!(anthropic["id"], "msg_req-1");
    assert_eq!(anthropic["type"], "message");
    assert_eq!(anthropic["content"][0]["type"], "text");
    assert_eq!(anthropic["content"][0]["text"], "Hello");
    assert_eq!(anthropic["stop_reason"], "end_turn");
}

#[test]
fn model_catalog_contains_only_explicitly_available_models() {
    let catalog = list_models(&models());
    assert_eq!(catalog["data"].as_array().unwrap().len(), 1);
    assert_eq!(catalog["data"][0]["id"], "clover-local");
    assert_eq!(catalog["data"][0]["object"], "model");
}

#[test]
fn errors_use_provider_specific_envelopes() {
    let error = ApiError::UnsupportedParameter("tools");
    let openai = openai_error(&error);
    assert_eq!(openai["error"]["type"], "invalid_request_error");
    assert_eq!(openai["error"]["param"], "tools");

    let anthropic = anthropic_error(&error);
    assert_eq!(anthropic["type"], "error");
    assert_eq!(anthropic["error"]["type"], "invalid_request_error");
}

#[test]
fn invalid_json_values_are_not_coerced() {
    let value: Value = json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": "many"
    });
    assert!(matches!(
        parse_openai_chat(&value),
        Err(ApiError::InvalidField("max_tokens"))
    ));
}

#[test]
fn unknown_top_level_and_message_fields_are_rejected() {
    let top_level = parse_openai_chat(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8,
        "vendor_extension": true
    }));
    assert!(matches!(top_level, Err(ApiError::InvalidField("unknown"))));

    let message_field = parse_anthropic_messages(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "Hello", "cache_control": {"type": "ephemeral"}}],
        "max_tokens": 8
    }));
    assert!(matches!(
        message_field,
        Err(ApiError::InvalidField("unknown"))
    ));
}

struct TestBackend;

impl claymore_api::InferenceBackend for TestBackend {
    fn available_models(&self) -> Vec<ModelDescriptor> {
        models()
    }

    fn generate(
        &mut self,
        request: &claymore_api::NormalizedRequest,
    ) -> Result<claymore_api::GeneratedText, ApiError> {
        assert_eq!(request.model, "clover-local");
        Ok(claymore_api::GeneratedText {
            text: "Hello from local inference".into(),
            input_tokens: 4,
            output_tokens: 5,
        })
    }
}

#[test]
fn service_executes_only_models_reported_as_available() {
    let mut service = claymore_api::ApiService::new(TestBackend);
    let response = service.handle_openai_chat(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16
    }));
    assert_eq!(response.status, 200);
    assert_eq!(
        response.body["choices"][0]["message"]["content"],
        "Hello from local inference"
    );

    let missing = service.handle_anthropic_messages(&json!({
        "model": "gemma-not-loaded",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16
    }));
    assert_eq!(missing.status, 404);
    assert_eq!(missing.body["error"]["type"], "invalid_request_error");
}

#[test]
fn service_translates_backend_failures_without_fabricating_output() {
    struct Unavailable;
    impl claymore_api::InferenceBackend for Unavailable {
        fn available_models(&self) -> Vec<ModelDescriptor> {
            models()
        }
        fn generate(
            &mut self,
            _: &claymore_api::NormalizedRequest,
        ) -> Result<claymore_api::GeneratedText, ApiError> {
            Err(ApiError::ModelUnavailable)
        }
    }
    let mut service = claymore_api::ApiService::new(Unavailable);
    let response = service.handle_anthropic_messages(&json!({
        "model": "clover-local",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16
    }));
    assert_eq!(response.status, 503);
    assert_eq!(response.body["error"]["type"], "server_error");
}
