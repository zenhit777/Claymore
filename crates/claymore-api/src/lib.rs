//! Provider-neutral, text-only HTTP API contracts for Claymore.
//!
//! This crate deliberately does not execute models. It validates provider
//! requests and translates them into a small common request contract; a host
//! must connect that contract to a real, loaded model before advertising it.

use claymore_runtime::CancellationToken;
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedRequest {
    pub model: String,
    /// Provider-level system instruction (Anthropic's top-level system field).
    pub system: Option<String>,
    /// Original roles are preserved so the model adapter can apply its own
    /// pinned chat template. The protocol layer must not invent one.
    pub messages: Vec<ChatMessage>,
    pub max_new_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub owned_by: String,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ApiError {
    #[error("missing required field: {0}")]
    MissingField(&'static str),
    #[error("invalid field: {0}")]
    InvalidField(&'static str),
    #[error("max_tokens must be a positive integer")]
    InvalidMaxTokens,
    #[error("at least one message is required")]
    EmptyMessages,
    #[error("message role is not supported: {0}")]
    UnsupportedRole(String),
    #[error("only plain-text message content is supported")]
    UnsupportedContent,
    #[error("parameter is not supported: {0}")]
    UnsupportedParameter(&'static str),
    #[error("model is not available: {0}")]
    ModelNotFound(String),
    #[error("model is not currently loaded")]
    ModelUnavailable,
    #[error("request body is too large")]
    RequestTooLarge,
    #[error("request read deadline was exceeded")]
    RequestTimeout,
    #[error("authentication is required")]
    Unauthorized,
    #[error("request limit has been reached")]
    RateLimited,
    #[error("request execution failed")]
    ExecutionFailed,
    #[error("request was cancelled")]
    Cancelled,
}

fn required_string<'a>(value: &'a Value, field: &'static str) -> Result<&'a str, ApiError> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or(ApiError::MissingField(field))
}

fn max_tokens(value: &Value) -> Result<u32, ApiError> {
    let raw = value
        .get("max_tokens")
        .or_else(|| value.get("max_completion_tokens"))
        .ok_or(ApiError::MissingField("max_tokens"))?;
    let count = raw.as_u64().ok_or(ApiError::InvalidField("max_tokens"))?;
    let count = u32::try_from(count).map_err(|_| ApiError::InvalidField("max_tokens"))?;
    if count == 0 {
        return Err(ApiError::InvalidMaxTokens);
    }
    Ok(count)
}

fn reject_unknown_fields(value: &Value, allowed: &[&str]) -> Result<(), ApiError> {
    let object = value.as_object().ok_or(ApiError::InvalidField("body"))?;
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(ApiError::InvalidField("unknown"));
    }
    Ok(())
}

fn reject_unknown_message_fields(messages: &[Value]) -> Result<(), ApiError> {
    for message in messages {
        let object = message
            .as_object()
            .ok_or(ApiError::InvalidField("messages"))?;
        if object
            .keys()
            .any(|key| !["role", "content"].contains(&key.as_str()))
        {
            return Err(ApiError::InvalidField("unknown"));
        }
    }
    Ok(())
}

fn reject_unsupported(value: &Value, fields: &[(&'static str, bool)]) -> Result<(), ApiError> {
    for (field, false_is_supported) in fields {
        if let Some(setting) = value.get(*field) {
            if !(setting.is_null() || *false_is_supported && setting == &Value::Bool(false)) {
                return Err(ApiError::UnsupportedParameter(field));
            }
        }
    }
    Ok(())
}

fn normalize_messages(messages: &[Value]) -> Result<Vec<ChatMessage>, ApiError> {
    if messages.is_empty() {
        return Err(ApiError::EmptyMessages);
    }
    messages
        .iter()
        .map(|message| {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .ok_or(ApiError::MissingField("messages[].role"))?;
            match role {
                "system" | "developer" | "user" | "assistant" => {}
                other => return Err(ApiError::UnsupportedRole(other.to_owned())),
            }
            let content = message
                .get("content")
                .and_then(Value::as_str)
                .ok_or(ApiError::UnsupportedContent)?;
            Ok(ChatMessage {
                role: role.to_owned(),
                content: content.to_owned(),
            })
        })
        .collect()
}

fn validate_stream_flag(value: &Value) -> Result<(), ApiError> {
    match value.get("stream") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(()),
        Some(Value::Bool(true)) => Err(ApiError::UnsupportedParameter("stream")),
        Some(_) => Err(ApiError::InvalidField("stream")),
    }
}

/// Validate an OpenAI Chat Completions request.
///
/// Supported: text-only messages and max_tokens (or max_completion_tokens).
/// Streaming and sampling/tool/structured-output controls are rejected.
pub fn parse_openai_chat(value: &Value) -> Result<NormalizedRequest, ApiError> {
    reject_unknown_fields(
        value,
        &[
            "model",
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "stop",
            "n",
            "response_format",
            "logprobs",
            "logit_bias",
            "seed",
            "stream_options",
            "parallel_tool_calls",
            "functions",
            "function_call",
            "presence_penalty",
            "frequency_penalty",
        ],
    )?;
    reject_unsupported(
        value,
        &[
            ("tools", false),
            ("tool_choice", false),
            ("temperature", false),
            ("top_p", false),
            ("stop", false),
            ("n", false),
            ("response_format", false),
            ("logprobs", false),
            ("logit_bias", false),
            ("seed", false),
            ("stream_options", false),
            ("parallel_tool_calls", false),
            ("functions", false),
            ("function_call", false),
            ("presence_penalty", false),
            ("frequency_penalty", false),
        ],
    )?;
    validate_stream_flag(value)?;
    if value.get("max_tokens").is_some() && value.get("max_completion_tokens").is_some() {
        return Err(ApiError::InvalidField("max_tokens"));
    }
    let model = required_string(value, "model")?.to_owned();
    let messages = value
        .get("messages")
        .and_then(Value::as_array)
        .ok_or(ApiError::MissingField("messages"))?;
    reject_unknown_message_fields(messages)?;
    let messages = normalize_messages(messages)?;
    Ok(NormalizedRequest {
        model,
        system: None,
        messages,
        max_new_tokens: max_tokens(value)?,
    })
}

/// Validate an Anthropic Messages request. Tool use, streaming, multimodal
/// blocks and sampling controls are not silently discarded.
pub fn parse_anthropic_messages(value: &Value) -> Result<NormalizedRequest, ApiError> {
    reject_unknown_fields(
        value,
        &[
            "model",
            "messages",
            "max_tokens",
            "system",
            "stream",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
            "metadata",
            "thinking",
        ],
    )?;
    reject_unsupported(
        value,
        &[
            ("tools", false),
            ("tool_choice", false),
            ("temperature", false),
            ("top_p", false),
            ("top_k", false),
            ("stop_sequences", false),
            ("metadata", false),
            ("thinking", false),
        ],
    )?;
    validate_stream_flag(value)?;
    let model = required_string(value, "model")?.to_owned();
    let messages = value
        .get("messages")
        .and_then(Value::as_array)
        .ok_or(ApiError::MissingField("messages"))?;
    reject_unknown_message_fields(messages)?;
    for message in messages {
        match message.get("role").and_then(Value::as_str) {
            Some("user" | "assistant") => {}
            Some(role) => return Err(ApiError::UnsupportedRole(role.to_owned())),
            None => return Err(ApiError::MissingField("messages[].role")),
        }
    }
    let system = match value.get("system") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.as_str()),
        Some(_) => return Err(ApiError::UnsupportedContent),
    };
    let messages = normalize_messages(messages)?;
    Ok(NormalizedRequest {
        model,
        system: system.map(str::to_owned),
        messages,
        max_new_tokens: max_tokens(value)?,
    })
}

pub fn openai_response(
    model: &str,
    text: &str,
    request_id: &str,
    input_tokens: u32,
    output_tokens: u32,
    finish_reason: FinishReason,
) -> Value {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default();
    json!({
        "id": format!("chatcmpl-{request_id}"),
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": match finish_reason {
                FinishReason::Stop => "stop",
                FinishReason::Length => "length",
            }
        }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": u64::from(input_tokens) + u64::from(output_tokens)
        }
    })
}

pub fn anthropic_response(
    model: &str,
    text: &str,
    request_id: &str,
    input_tokens: u32,
    output_tokens: u32,
    finish_reason: FinishReason,
) -> Value {
    json!({
        "id": format!("msg_{request_id}"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": match finish_reason {
            FinishReason::Stop => "end_turn",
            FinishReason::Length => "max_tokens",
        },
        "stop_sequence": null,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}
    })
}

/// The caller must pass only models verified as available for inference.
pub fn list_models(models: &[ModelDescriptor]) -> Value {
    let data: Vec<Value> = models
        .iter()
        .map(|model| {
            json!({
                "id": model.id, "object": "model", "owned_by": model.owned_by
            })
        })
        .collect();
    json!({"object": "list", "data": data})
}

pub fn openai_error(error: &ApiError) -> Value {
    let (message, kind, param, code) = error_parts(error);
    json!({"error": {"message": message, "type": kind, "param": param, "code": code}})
}

pub fn anthropic_error(error: &ApiError) -> Value {
    let (message, kind, _param, _code) = error_parts(error);
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

fn error_parts(
    error: &ApiError,
) -> (
    String,
    &'static str,
    Option<&'static str>,
    Option<&'static str>,
) {
    match error {
        ApiError::MissingField(field) => (
            error.to_string(),
            "invalid_request_error",
            Some(field),
            Some("missing_required_parameter"),
        ),
        ApiError::InvalidField(field) => (
            error.to_string(),
            "invalid_request_error",
            Some(field),
            Some("invalid_parameter"),
        ),
        ApiError::InvalidMaxTokens => (
            error.to_string(),
            "invalid_request_error",
            Some("max_tokens"),
            Some("invalid_parameter"),
        ),
        ApiError::EmptyMessages
        | ApiError::UnsupportedRole(_)
        | ApiError::UnsupportedContent
        | ApiError::UnsupportedParameter(_) => {
            let param = match error {
                ApiError::UnsupportedParameter(field) => Some(*field),
                _ => None,
            };
            (
                error.to_string(),
                "invalid_request_error",
                param,
                Some("invalid_request"),
            )
        }
        ApiError::ModelNotFound(_) => (
            error.to_string(),
            "invalid_request_error",
            Some("model"),
            Some("model_not_found"),
        ),
        ApiError::ModelUnavailable => (
            error.to_string(),
            "server_error",
            None,
            Some("model_unavailable"),
        ),
        ApiError::RequestTooLarge => (
            error.to_string(),
            "invalid_request_error",
            None,
            Some("request_too_large"),
        ),
        ApiError::RequestTimeout => (
            error.to_string(),
            "invalid_request_error",
            None,
            Some("request_timeout"),
        ),
        ApiError::Unauthorized => (
            error.to_string(),
            "authentication_error",
            None,
            Some("unauthorized"),
        ),
        ApiError::RateLimited => (
            error.to_string(),
            "rate_limit_error",
            None,
            Some("rate_limit_exceeded"),
        ),
        ApiError::Cancelled => (
            error.to_string(),
            "server_error",
            None,
            Some("request_cancelled"),
        ),
        ApiError::ExecutionFailed => (
            error.to_string(),
            "server_error",
            None,
            Some("internal_error"),
        ),
    }
}

/// Result produced by a real model backend. Token counts are supplied by the
/// backend tokenizer and are never guessed by the protocol layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedText {
    pub text: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub finish_reason: FinishReason,
}

/// A model-specific execution adapter. Implementations must use the model's
/// real tokenizer, generation policy and runtime; they must never synthesize
/// output or advertise an unloaded model.
pub trait ModelBackend {
    fn descriptor(&self) -> ModelDescriptor;
    fn is_available(&self) -> bool;
    fn generate(
        &mut self,
        request: &NormalizedRequest,
        cancellation: &CancellationToken,
    ) -> Result<GeneratedText, ApiError>;
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ModelRegistryError {
    #[error("model identifier is empty")]
    EmptyModelId,
    #[error("duplicate model identifier: {0}")]
    DuplicateModel(String),
}

/// Owner-thread registry that routes requests to independent model adapters.
/// It intentionally uses no Send/Sync bounds: current Claymore runtimes are
/// thread-affine and the HTTP pump must run on their owner thread.
#[derive(Default)]
pub struct ModelRegistry {
    models: Vec<Box<dyn ModelBackend>>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, backend: Box<dyn ModelBackend>) -> Result<(), ModelRegistryError> {
        let descriptor = backend.descriptor();
        if descriptor.id.trim().is_empty() {
            return Err(ModelRegistryError::EmptyModelId);
        }
        if self
            .models
            .iter()
            .any(|existing| existing.descriptor().id == descriptor.id)
        {
            return Err(ModelRegistryError::DuplicateModel(descriptor.id));
        }
        self.models.push(backend);
        self.models.sort_by_key(|model| model.descriptor().id);
        Ok(())
    }

    pub fn is_configured(&self, model_id: &str) -> bool {
        self.models
            .iter()
            .any(|model| model.descriptor().id == model_id)
    }
}

/// Owner-thread protocol execution boundary.
pub trait InferenceBackend {
    fn available_models(&self) -> Vec<ModelDescriptor>;

    /// Distinguishes an unknown identifier (404) from a configured but
    /// currently unloaded/unavailable model (503).
    fn is_configured(&self, model_id: &str) -> bool {
        self.available_models()
            .iter()
            .any(|model| model.id == model_id)
    }

    fn generate(
        &mut self,
        request: &NormalizedRequest,
        cancellation: &CancellationToken,
    ) -> Result<GeneratedText, ApiError>;
}

impl InferenceBackend for ModelRegistry {
    fn available_models(&self) -> Vec<ModelDescriptor> {
        self.models
            .iter()
            .filter(|model| model.is_available())
            .map(|model| model.descriptor())
            .collect()
    }

    fn is_configured(&self, model_id: &str) -> bool {
        ModelRegistry::is_configured(self, model_id)
    }

    fn generate(
        &mut self,
        request: &NormalizedRequest,
        cancellation: &CancellationToken,
    ) -> Result<GeneratedText, ApiError> {
        let backend = self
            .models
            .iter_mut()
            .find(|model| model.descriptor().id == request.model)
            .ok_or_else(|| ApiError::ModelNotFound(request.model.clone()))?;
        if !backend.is_available() {
            return Err(ApiError::ModelUnavailable);
        }
        backend.generate(request, cancellation)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApiResponse {
    pub status: u16,
    pub body: Value,
}

impl ApiResponse {
    fn success(body: Value) -> Self {
        Self { status: 200, body }
    }

    fn failure(error: &ApiError, anthropic: bool) -> Self {
        let status = match error {
            ApiError::ModelNotFound(_) => 404,
            ApiError::ModelUnavailable => 503,
            ApiError::RequestTooLarge => 413,
            ApiError::RequestTimeout => 408,
            ApiError::Unauthorized => 401,
            ApiError::RateLimited => 429,
            ApiError::ExecutionFailed => 500,
            ApiError::Cancelled => 499,
            _ => 400,
        };
        let body = if anthropic {
            anthropic_error(error)
        } else {
            openai_error(error)
        };
        Self { status, body }
    }
}

static REQUEST_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Provider adapters over a single model backend. Methods are synchronous on
/// purpose: the caller must invoke them on the runtime owner thread because
/// current model hosts and schedulers are not Send/Sync.
pub struct ApiService<B: InferenceBackend> {
    backend: B,
}

impl<B: InferenceBackend> ApiService<B> {
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    pub fn handle_models(&self) -> ApiResponse {
        ApiResponse::success(list_models(&self.backend.available_models()))
    }

    pub fn handle_openai_chat(&mut self, body: &Value) -> ApiResponse {
        let cancellation = CancellationToken::new();
        self.handle_openai_chat_with_cancellation(body, &cancellation)
    }

    pub fn handle_openai_chat_with_cancellation(
        &mut self,
        body: &Value,
        cancellation: &CancellationToken,
    ) -> ApiResponse {
        let request = match parse_openai_chat(body) {
            Ok(request) => request,
            Err(error) => return ApiResponse::failure(&error, false),
        };
        self.execute(request, false, cancellation)
    }

    pub fn handle_anthropic_messages(&mut self, body: &Value) -> ApiResponse {
        let cancellation = CancellationToken::new();
        self.handle_anthropic_messages_with_cancellation(body, &cancellation)
    }

    pub fn handle_anthropic_messages_with_cancellation(
        &mut self,
        body: &Value,
        cancellation: &CancellationToken,
    ) -> ApiResponse {
        let request = match parse_anthropic_messages(body) {
            Ok(request) => request,
            Err(error) => return ApiResponse::failure(&error, true),
        };
        self.execute(request, true, cancellation)
    }

    fn execute(
        &mut self,
        request: NormalizedRequest,
        anthropic: bool,
        cancellation: &CancellationToken,
    ) -> ApiResponse {
        let available = self.backend.available_models();
        if !self.backend.is_configured(&request.model) {
            return ApiResponse::failure(&ApiError::ModelNotFound(request.model), anthropic);
        }
        if !available.iter().any(|model| model.id == request.model) {
            return ApiResponse::failure(&ApiError::ModelUnavailable, anthropic);
        }
        let model = request.model.clone();
        let request_id = format!(
            "local-{}-{}",
            std::process::id(),
            REQUEST_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        match self.backend.generate(&request, cancellation) {
            Ok(output) if anthropic => ApiResponse::success(anthropic_response(
                &model,
                &output.text,
                &request_id,
                output.input_tokens,
                output.output_tokens,
                output.finish_reason,
            )),
            Ok(output) => ApiResponse::success(openai_response(
                &model,
                &output.text,
                &request_id,
                output.input_tokens,
                output.output_tokens,
                output.finish_reason,
            )),
            Err(error) => ApiResponse::failure(&error, anthropic),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn false_stream_flag_is_allowed_but_true_is_rejected() {
        let base = json!({"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":1});
        let mut non_stream = base.clone();
        non_stream["stream"] = Value::Bool(false);
        assert!(parse_openai_chat(&non_stream).is_ok());
        let mut stream = base;
        stream["stream"] = Value::Bool(true);
        assert_eq!(
            parse_openai_chat(&stream),
            Err(ApiError::UnsupportedParameter("stream"))
        );
    }
}

pub mod server;
pub use server::{LocalHttpConfig, LocalHttpServer, ServerError};
