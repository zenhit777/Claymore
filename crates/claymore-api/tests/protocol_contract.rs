use claymore_api::{
    anthropic_error, anthropic_response, list_models, openai_error, openai_response,
    parse_anthropic_messages, parse_openai_chat, ApiError, InferenceBackend, ModelDescriptor,
};
use serde_json::{json, Value};

fn models() -> Vec<ModelDescriptor> {
    vec![ModelDescriptor {
        id: "clover-local".into(),
        owned_by: "claymore".into(),
    }]
}

#[test]
fn openai_chat_request_preserves_system_and_user_messages() {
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
    assert_eq!(request.system, None);
    assert_eq!(request.messages[0].role, "system");
    assert_eq!(request.messages[0].content, "Be concise.");
    assert_eq!(request.messages[1].role, "user");
    assert_eq!(request.messages[1].content, "Hello");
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
    assert_eq!(request.system.as_deref(), Some("Be concise."));
    assert_eq!(request.messages[0].role, "user");
    assert_eq!(request.messages[0].content, "Hello");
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
    let openai = openai_response(
        "clover-local",
        "Hello",
        "req-1",
        3,
        1,
        claymore_api::FinishReason::Length,
    );
    assert_eq!(openai["id"], "chatcmpl-req-1");
    assert_eq!(openai["choices"][0]["message"]["role"], "assistant");
    assert_eq!(openai["choices"][0]["message"]["content"], "Hello");
    assert_eq!(openai["choices"][0]["finish_reason"], "length");
    assert_eq!(openai["usage"]["prompt_tokens"], 3);
    assert_eq!(openai["usage"]["completion_tokens"], 1);

    let anthropic = anthropic_response(
        "clover-local",
        "Hello",
        "req-1",
        3,
        1,
        claymore_api::FinishReason::Length,
    );
    assert_eq!(anthropic["id"], "msg_req-1");
    assert_eq!(anthropic["type"], "message");
    assert_eq!(anthropic["content"][0]["type"], "text");
    assert_eq!(anthropic["content"][0]["text"], "Hello");
    assert_eq!(anthropic["stop_reason"], "max_tokens");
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
        _: &claymore_runtime::CancellationToken,
    ) -> Result<claymore_api::GeneratedText, ApiError> {
        assert_eq!(request.model, "clover-local");
        Ok(claymore_api::GeneratedText {
            text: "Hello from local inference".into(),
            input_tokens: 4,
            output_tokens: 5,
            finish_reason: claymore_api::FinishReason::Stop,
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
            _: &claymore_runtime::CancellationToken,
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

#[test]
fn stream_flag_must_be_boolean_for_both_protocols() {
    let openai = json!({
        "model":"clover-local",
        "messages":[{"role":"user","content":"x"}],
        "max_tokens":1,
        "stream":"false"
    });
    assert_eq!(
        parse_openai_chat(&openai),
        Err(ApiError::InvalidField("stream"))
    );

    let anthropic = json!({
        "model":"clover-local",
        "messages":[{"role":"user","content":"x"}],
        "max_tokens":1,
        "stream":0
    });
    assert_eq!(
        parse_anthropic_messages(&anthropic),
        Err(ApiError::InvalidField("stream"))
    );
}

#[test]
fn openai_response_rejects_ambiguous_token_limit_aliases() {
    let request = json!({
        "model":"clover-local",
        "messages":[{"role":"user","content":"x"}],
        "max_tokens":8,
        "max_completion_tokens":16
    });
    assert_eq!(
        parse_openai_chat(&request),
        Err(ApiError::InvalidField("max_tokens"))
    );
}

#[test]
fn normalized_messages_preserve_roles_without_inventing_a_chat_template() {
    let request = parse_openai_chat(&json!({
        "model":"gemma-local",
        "messages":[
            {"role":"developer","content":"Follow policy"},
            {"role":"user","content":"Explain diffusion"},
            {"role":"assistant","content":"Earlier answer"},
            {"role":"user","content":"Continue"}
        ],
        "max_tokens":32
    }))
    .unwrap();
    assert_eq!(request.system, None);
    assert_eq!(
        request
            .messages
            .iter()
            .map(|m| m.role.as_str())
            .collect::<Vec<_>>(),
        ["developer", "user", "assistant", "user"]
    );
    assert_eq!(request.messages[0].content, "Follow policy");
}

struct RegistryBackend {
    descriptor: ModelDescriptor,
    available: bool,
    text: &'static str,
}

impl claymore_api::ModelBackend for RegistryBackend {
    fn descriptor(&self) -> ModelDescriptor {
        self.descriptor.clone()
    }

    fn is_available(&self) -> bool {
        self.available
    }

    fn generate(
        &mut self,
        _: &claymore_api::NormalizedRequest,
        _: &claymore_runtime::CancellationToken,
    ) -> Result<claymore_api::GeneratedText, ApiError> {
        Ok(claymore_api::GeneratedText {
            text: self.text.into(),
            input_tokens: 2,
            output_tokens: 3,
            finish_reason: claymore_api::FinishReason::Stop,
        })
    }
}

#[test]
fn registry_routes_each_model_and_lists_only_loaded_models() {
    let mut registry = claymore_api::ModelRegistry::new();
    registry
        .register(Box::new(RegistryBackend {
            descriptor: ModelDescriptor {
                id: "clover".into(),
                owned_by: "claymore".into(),
            },
            available: true,
            text: "clover output",
        }))
        .unwrap();
    registry
        .register(Box::new(RegistryBackend {
            descriptor: ModelDescriptor {
                id: "gemma".into(),
                owned_by: "claymore".into(),
            },
            available: true,
            text: "gemma output",
        }))
        .unwrap();
    registry
        .register(Box::new(RegistryBackend {
            descriptor: ModelDescriptor {
                id: "not-loaded".into(),
                owned_by: "claymore".into(),
            },
            available: false,
            text: "must never be returned",
        }))
        .unwrap();

    let available = registry.available_models();
    assert_eq!(
        available
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>(),
        ["clover", "gemma"]
    );

    let mut service = claymore_api::ApiService::new(registry);
    let response = service.handle_openai_chat(&json!({
        "model":"gemma",
        "messages":[{"role":"user","content":"Hi"}],
        "max_tokens":8
    }));
    assert_eq!(response.status, 200);
    assert_eq!(
        response.body["choices"][0]["message"]["content"],
        "gemma output"
    );

    let unavailable = service.handle_openai_chat(&json!({
        "model":"not-loaded",
        "messages":[{"role":"user","content":"Hi"}],
        "max_tokens":8
    }));
    assert_eq!(unavailable.status, 503);

    let unknown = service.handle_openai_chat(&json!({
        "model":"unknown",
        "messages":[{"role":"user","content":"Hi"}],
        "max_tokens":8
    }));
    assert_eq!(unknown.status, 404);
}

#[test]
fn registry_rejects_duplicate_stable_model_ids() {
    let mut registry = claymore_api::ModelRegistry::new();
    let backend = || {
        Box::new(RegistryBackend {
            descriptor: ModelDescriptor {
                id: "clover".into(),
                owned_by: "claymore".into(),
            },
            available: true,
            text: "output",
        }) as Box<dyn claymore_api::ModelBackend>
    };
    registry.register(backend()).unwrap();
    assert!(matches!(
        registry.register(backend()),
        Err(claymore_api::ModelRegistryError::DuplicateModel(id)) if id == "clover"
    ));
}

#[test]
fn cancellation_token_is_forwarded_to_the_selected_model_backend() {
    struct CancelAware;
    impl claymore_api::InferenceBackend for CancelAware {
        fn available_models(&self) -> Vec<ModelDescriptor> {
            models()
        }

        fn generate(
            &mut self,
            _: &claymore_api::NormalizedRequest,
            cancellation: &claymore_runtime::CancellationToken,
        ) -> Result<claymore_api::GeneratedText, ApiError> {
            assert!(cancellation.is_cancelled());
            Err(ApiError::Cancelled)
        }
    }

    let mut service = claymore_api::ApiService::new(CancelAware);
    let cancellation = claymore_runtime::CancellationToken::new();
    cancellation.cancel();
    let response = service.handle_openai_chat_with_cancellation(
        &json!({
            "model":"clover-local",
            "messages":[{"role":"user","content":"Hi"}],
            "max_tokens":8
        }),
        &cancellation,
    );
    assert_eq!(response.status, 499);
    assert_eq!(response.body["error"]["code"], "request_cancelled");
}
