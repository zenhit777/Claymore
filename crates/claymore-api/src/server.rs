//! Small synchronous HTTP/1.1 transport for the local API.
//!
//! The listener is deliberately driven by serve_one() on its caller's thread.
//! This preserves the thread affinity of current Claymore runtimes and avoids
//! moving model hosts or schedulers into detached HTTP worker threads.

use crate::{anthropic_error, openai_error, ApiError, ApiResponse, ApiService, InferenceBackend};
use claymore_runtime::CancellationToken;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};
use thiserror::Error;

const MAX_HEADER_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone)]
pub struct LocalHttpConfig {
    pub bind_addr: SocketAddr,
    /// Remote interfaces are refused unless this flag is explicitly enabled.
    pub allow_remote: bool,
    /// Required when allow_remote is true. No shared key is provided by default.
    pub api_key: Option<String>,
    pub max_request_bytes: usize,
    pub rate_limit_per_minute: usize,
    pub read_timeout: Duration,
}

impl Default for LocalHttpConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 8080)),
            allow_remote: false,
            api_key: None,
            max_request_bytes: 1024 * 1024,
            rate_limit_per_minute: 60,
            read_timeout: Duration::from_secs(30),
        }
    }
}

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("remote bind requires allow_remote=true")]
    RemoteBindNotAllowed,
    #[error("remote bind requires a configured local API key")]
    RemoteBindRequiresApiKey,
    #[error("API key must not be empty")]
    InvalidApiKey,
    #[error("max_request_bytes and rate_limit_per_minute must be greater than zero")]
    InvalidRequestLimit,
    #[error("read_timeout must be greater than zero")]
    InvalidTimeout,
    #[error("HTTP server has been stopped")]
    Stopped,
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Owner-thread HTTP server over one model-backed API service.
pub struct LocalHttpServer<B: InferenceBackend> {
    listener: Option<TcpListener>,
    service: ApiService<B>,
    config: LocalHttpConfig,
    recent_requests: VecDeque<Instant>,
}

impl<B: InferenceBackend> LocalHttpServer<B> {
    pub fn bind(config: LocalHttpConfig, backend: B) -> Result<Self, ServerError> {
        if config.api_key.as_deref().is_some_and(str::is_empty) {
            return Err(ServerError::InvalidApiKey);
        }
        if config.max_request_bytes == 0 || config.rate_limit_per_minute == 0 {
            return Err(ServerError::InvalidRequestLimit);
        }
        if config.read_timeout.is_zero() {
            return Err(ServerError::InvalidTimeout);
        }
        if !config.bind_addr.ip().is_loopback() && !config.allow_remote {
            return Err(ServerError::RemoteBindNotAllowed);
        }
        if !config.bind_addr.ip().is_loopback()
            && config.api_key.as_deref().unwrap_or("").is_empty()
        {
            return Err(ServerError::RemoteBindRequiresApiKey);
        }
        let listener = TcpListener::bind(config.bind_addr)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener: Some(listener),
            service: ApiService::new(backend),
            config,
            recent_requests: VecDeque::new(),
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, ServerError> {
        self.listener
            .as_ref()
            .ok_or(ServerError::Stopped)?
            .local_addr()
            .map_err(ServerError::Io)
    }

    /// Accept and process at most one request. Call this on the model runtime's
    /// owner thread; false means no connection was ready.
    pub fn serve_one(&mut self) -> Result<bool, ServerError> {
        self.serve_one_with_cancellation(CancellationToken::new())
    }

    /// Drive one request with a caller-owned cancellation token. The caller may
    /// retain a clone and cancel cooperatively from another thread.
    pub fn serve_one_with_cancellation(
        &mut self,
        cancellation: CancellationToken,
    ) -> Result<bool, ServerError> {
        let listener = self.listener.as_ref().ok_or(ServerError::Stopped)?;
        let (mut stream, _) = match listener.accept() {
            Ok(connection) => connection,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(false),
            Err(error) => return Err(ServerError::Io(error)),
        };
        stream.set_read_timeout(Some(self.config.read_timeout))?;
        stream.set_write_timeout(Some(self.config.read_timeout))?;
        self.serve_stream(&mut stream, &cancellation)?;
        Ok(true)
    }

    /// Stop accepting requests. An in-flight serve_one call has already
    /// completed synchronously before this method can be called.
    pub fn shutdown(&mut self) {
        self.listener.take();
    }

    fn admit_request(&mut self) -> bool {
        let now = Instant::now();
        while self
            .recent_requests
            .front()
            .is_some_and(|timestamp| now.duration_since(*timestamp) >= Duration::from_secs(60))
        {
            self.recent_requests.pop_front();
        }
        if self.recent_requests.len() >= self.config.rate_limit_per_minute {
            return false;
        }
        self.recent_requests.push_back(now);
        true
    }

    fn serve_stream(
        &mut self,
        stream: &mut TcpStream,
        cancellation: &CancellationToken,
    ) -> Result<(), ServerError> {
        // One absolute receive budget per request, monotonic clock: a client
        // that dribbles bytes can hold the owner thread at most read_timeout
        // in total, across the head and the body.
        let deadline = Instant::now() + self.config.read_timeout;
        let mut head = match read_head(stream, self.config.max_request_bytes, deadline) {
            Ok(head) => head,
            Err((status, error, path)) => {
                let anthropic = path
                    .as_deref()
                    .is_some_and(|path| path.split('?').next() == Some("/v1/messages"));
                let response = provider_error(&error, anthropic, status);
                return write_response(stream, response);
            }
        };
        let path = head.path.split('?').next().unwrap_or(&head.path).to_owned();
        let is_anthropic = path == "/v1/messages";

        // Authentication is checked as soon as the head is complete: an
        // unauthenticated connection is rejected before its body is read,
        // so it cannot pin the owner thread with a slow or endless upload.
        if let Some(expected) = self.config.api_key.as_deref() {
            let bearer_ok = head
                .headers
                .get("authorization")
                .and_then(|value| value.strip_prefix("Bearer "))
                .is_some_and(|supplied| constant_time_eq(expected.as_bytes(), supplied.as_bytes()));
            // The official Anthropic SDKs send the key in `x-api-key` by
            // default; accept it on /v1/messages only, with the same
            // constant-time comparison. Wrong values in either header stay
            // unauthorized.
            let api_key_ok = is_anthropic
                && head.headers.get("x-api-key").is_some_and(|supplied| {
                    constant_time_eq(expected.as_bytes(), supplied.as_bytes())
                });
            if !bearer_ok && !api_key_ok {
                return write_response(
                    stream,
                    provider_error(&ApiError::Unauthorized, is_anthropic, 401),
                );
            }
        }

        if !self.admit_request() {
            return write_response(
                stream,
                provider_error(&ApiError::RateLimited, is_anthropic, 429),
            );
        }

        let method = std::mem::take(&mut head.method);
        let content_type = head
            .headers
            .get("content-type")
            .cloned()
            .unwrap_or_default();
        let body = match read_body(stream, head, deadline) {
            Ok(body) => body,
            Err((status, error, path)) => {
                let anthropic = path
                    .as_deref()
                    .is_some_and(|path| path.split('?').next() == Some("/v1/messages"));
                let response = provider_error(&error, anthropic, status);
                return write_response(stream, response);
            }
        };
        let response = match (method.as_str(), path.as_str()) {
            ("GET", "/v1/models") => self.service.handle_models(),
            ("POST", "/v1/chat/completions") | ("POST", "/v1/messages") => {
                if !content_type.split(';').next().is_some_and(|media_type| {
                    media_type.trim().eq_ignore_ascii_case("application/json")
                }) {
                    provider_error(&ApiError::InvalidField("content-type"), is_anthropic, 415)
                } else {
                    match serde_json::from_slice::<Value>(&body) {
                        Ok(body) if is_anthropic => self
                            .service
                            .handle_anthropic_messages_with_cancellation(&body, cancellation),
                        Ok(body) => self
                            .service
                            .handle_openai_chat_with_cancellation(&body, cancellation),
                        Err(_) => {
                            provider_error(&ApiError::InvalidField("json"), is_anthropic, 400)
                        }
                    }
                }
            }
            ("GET", _) | ("POST", _) => {
                provider_error(&ApiError::InvalidField("endpoint"), false, 404)
            }
            _ => provider_error(&ApiError::InvalidField("method"), is_anthropic, 405),
        };
        write_response(stream, response)
    }
}

/// Everything the pipeline needs before the body is read: once the head is
/// complete, authentication and admission can run without waiting for the
/// body to arrive.
struct HttpHead {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body_len: usize,
    /// Bytes already consumed from the socket: the header block plus any
    /// body bytes that arrived with it.
    prefix: Vec<u8>,
    body_start: usize,
}

/// One socket read capped by the request's absolute monotonic deadline:
/// `SO_RCVTIMEO` is re-armed to the remaining budget on every read, so a
/// client that keeps the connection alive but slow cannot extend the total
/// receive time past `read_timeout`.
fn read_with_deadline(
    stream: &mut TcpStream,
    chunk: &mut [u8],
    deadline: Instant,
) -> Result<usize, io::ErrorKind> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(io::ErrorKind::TimedOut);
    }
    stream
        .set_read_timeout(Some(remaining))
        .map_err(|error| error.kind())?;
    stream.read(chunk).map_err(|error| error.kind())
}

fn read_head(
    stream: &mut TcpStream,
    max_body_bytes: usize,
    deadline: Instant,
) -> Result<HttpHead, (u16, ApiError, Option<String>)> {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 2048];
    let header_end = loop {
        if let Some(position) = find_bytes(&bytes, b"\r\n\r\n") {
            break position;
        }
        if bytes.len() > MAX_HEADER_BYTES {
            return Err((400, ApiError::InvalidField("http_headers"), None));
        }
        let count = read_with_deadline(stream, &mut chunk, deadline).map_err(|kind| {
            if matches!(kind, io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) {
                (408, ApiError::RequestTimeout, None)
            } else {
                (400, ApiError::InvalidField("http_request"), None)
            }
        })?;
        if count == 0 {
            return Err((400, ApiError::InvalidField("http_request"), None));
        }
        bytes.extend_from_slice(&chunk[..count]);
    };

    if header_end > MAX_HEADER_BYTES {
        return Err((400, ApiError::InvalidField("http_headers"), None));
    }
    let header_text = std::str::from_utf8(&bytes[..header_end])
        .map_err(|_| (400, ApiError::InvalidField("http_headers"), None))?;
    let mut lines = header_text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or((400, ApiError::InvalidField("http_request"), None))?;
    let mut request_parts = request_line.split_whitespace();
    let method = request_parts
        .next()
        .ok_or((400, ApiError::InvalidField("http_request"), None))?
        .to_owned();
    let path = request_parts
        .next()
        .ok_or((400, ApiError::InvalidField("http_request"), None))?
        .to_owned();
    let path_for_error = Some(path.clone());
    let version = request_parts.next().ok_or((
        400,
        ApiError::InvalidField("http_request"),
        path_for_error.clone(),
    ))?;
    if request_parts.next().is_some() || !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err((400, ApiError::InvalidField("http_request"), path_for_error));
    }

    let mut headers = HashMap::new();
    for line in lines {
        let (name, value) = line.split_once(':').ok_or((
            400,
            ApiError::InvalidField("http_headers"),
            path_for_error.clone(),
        ))?;
        let name = name.trim().to_ascii_lowercase();
        if name.is_empty() || headers.contains_key(&name) {
            return Err((400, ApiError::InvalidField("http_headers"), path_for_error));
        }
        headers.insert(name, value.trim().to_owned());
    }
    if headers.contains_key("transfer-encoding") {
        return Err((
            400,
            ApiError::UnsupportedParameter("transfer-encoding"),
            path_for_error,
        ));
    }
    let body_len = match headers.get("content-length") {
        Some(value) => value.parse::<usize>().map_err(|_| {
            (
                400,
                ApiError::InvalidField("content-length"),
                path_for_error.clone(),
            )
        })?,
        None => 0,
    };
    if body_len > max_body_bytes {
        return Err((413, ApiError::RequestTooLarge, path_for_error));
    }
    let body_start = header_end + 4;
    body_start
        .checked_add(body_len)
        .ok_or((413, ApiError::RequestTooLarge, path_for_error))?;

    Ok(HttpHead {
        method,
        path,
        headers,
        body_len,
        prefix: bytes,
        body_start,
    })
}

fn read_body(
    stream: &mut TcpStream,
    head: HttpHead,
    deadline: Instant,
) -> Result<Vec<u8>, (u16, ApiError, Option<String>)> {
    let HttpHead {
        path,
        body_len,
        mut prefix,
        body_start,
        ..
    } = head;
    let path_for_error = Some(path);
    let expected_len = body_start + body_len;
    let mut chunk = [0_u8; 2048];
    while prefix.len() < expected_len {
        let count = read_with_deadline(stream, &mut chunk, deadline).map_err(|kind| {
            if matches!(kind, io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) {
                (408, ApiError::RequestTimeout, path_for_error.clone())
            } else {
                (
                    400,
                    ApiError::InvalidField("http_body"),
                    path_for_error.clone(),
                )
            }
        })?;
        if count == 0 {
            return Err((400, ApiError::InvalidField("http_body"), path_for_error));
        }
        prefix.extend_from_slice(&chunk[..count]);
    }
    Ok(prefix[body_start..expected_len].to_vec())
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut difference = left.len() ^ right.len();
    let length = left.len().max(right.len());
    for index in 0..length {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        difference |= usize::from(a ^ b);
    }
    difference == 0
}

fn provider_error(error: &ApiError, anthropic: bool, status: u16) -> ApiResponse {
    ApiResponse {
        status,
        body: if anthropic {
            anthropic_error(error)
        } else {
            openai_error(error)
        },
    }
}

fn write_response(stream: &mut TcpStream, response: ApiResponse) -> Result<(), ServerError> {
    let body = serde_json::to_vec(&response.body)
        .map_err(|error| ServerError::Io(io::Error::new(io::ErrorKind::InvalidData, error)))?;
    let reason = match response.status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        499 => "Client Closed Request",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    };
    write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.status, reason, body.len()
    )?;
    stream.write_all(&body)?;
    stream.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_comparison_checks_length_and_content() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secret-long"));
    }

    #[test]
    fn header_delimiter_search_handles_empty_and_partial_buffers() {
        assert_eq!(find_bytes(b"", b"\r\n\r\n"), None);
        assert_eq!(find_bytes(b"GET / HTTP/1.1\r\n", b"\r\n\r\n"), None);
        assert_eq!(find_bytes(b"GET / HTTP/1.1\r\n\r\n", b"\r\n\r\n"), Some(14));
    }
}
