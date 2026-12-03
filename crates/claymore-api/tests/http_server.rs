use claymore_api::server::{LocalHttpConfig, LocalHttpServer, ServerError};
use claymore_api::{ApiError, GeneratedText, InferenceBackend, ModelDescriptor, NormalizedRequest};
use claymore_runtime::CancellationToken;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

struct Backend;

impl InferenceBackend for Backend {
    fn available_models(&self) -> Vec<ModelDescriptor> {
        vec![ModelDescriptor {
            id: "clover-local".into(),
            owned_by: "claymore".into(),
        }]
    }

    fn generate(
        &mut self,
        _: &NormalizedRequest,
        cancellation: &CancellationToken,
    ) -> Result<GeneratedText, ApiError> {
        if cancellation.is_cancelled() {
            return Err(ApiError::Cancelled);
        }
        Ok(GeneratedText {
            text: "local answer".into(),
            input_tokens: 2,
            output_tokens: 2,
            finish_reason: claymore_api::FinishReason::Stop,
        })
    }
}

fn server(key: Option<&str>, max_body: usize) -> LocalHttpServer<Backend> {
    let config = LocalHttpConfig {
        bind_addr: "127.0.0.1:0".parse::<SocketAddr>().unwrap(),
        api_key: key.map(str::to_owned),
        max_request_bytes: max_body,
        read_timeout: Duration::from_secs(2),
        ..Default::default()
    };
    LocalHttpServer::bind(config, Backend).unwrap()
}

fn exchange(server: &mut LocalHttpServer<Backend>, request: &str) -> String {
    exchange_with_cancellation(server, request, CancellationToken::new())
}

fn exchange_with_cancellation(
    server: &mut LocalHttpServer<Backend>,
    request: &str,
    cancellation: CancellationToken,
) -> String {
    let mut client = TcpStream::connect(server.local_addr().unwrap()).unwrap();
    client.write_all(request.as_bytes()).unwrap();
    // The kernel may not have finished processing the handshake ACK when the
    // client has already written, so a single accept can legitimately report no
    // pending connection. Pump until the request is actually served.
    let mut served = false;
    for _ in 0..1_000 {
        if server
            .serve_one_with_cancellation(cancellation.clone())
            .unwrap()
        {
            served = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(served, "server never accepted the client connection");
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    response
}

#[test]
fn server_defaults_to_loopback_and_requires_explicit_remote_security() {
    let mut config = LocalHttpConfig {
        bind_addr: "0.0.0.0:0".parse().unwrap(),
        ..Default::default()
    };
    assert!(matches!(
        LocalHttpServer::bind(config.clone(), Backend),
        Err(ServerError::RemoteBindNotAllowed)
    ));

    config.allow_remote = true;
    assert!(matches!(
        LocalHttpServer::bind(config.clone(), Backend),
        Err(ServerError::RemoteBindRequiresApiKey)
    ));

    config.api_key = Some("local-secret".into());
    assert!(LocalHttpServer::bind(config, Backend).is_ok());
}

#[test]
fn zero_socket_timeout_is_rejected_at_bind_time() {
    let config = LocalHttpConfig {
        read_timeout: Duration::ZERO,
        ..Default::default()
    };
    assert!(matches!(
        LocalHttpServer::bind(config, Backend),
        Err(ServerError::InvalidTimeout)
    ));
}

#[test]
fn empty_api_key_is_rejected_even_for_loopback_binding() {
    let config = LocalHttpConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        api_key: Some(String::new()),
        ..Default::default()
    };
    assert!(matches!(
        LocalHttpServer::bind(config, Backend),
        Err(ServerError::InvalidApiKey)
    ));
}

#[test]
fn models_endpoint_requires_authentication_and_lists_loaded_models() {
    let mut server = server(Some("local-secret"), 1024);
    let unauthorized = exchange(
        &mut server,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(unauthorized.starts_with("HTTP/1.1 401"));

    let authorized = exchange(&mut server, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer local-secret\r\nConnection: close\r\n\r\n");
    assert!(authorized.starts_with("HTTP/1.1 200"));
    assert!(authorized.contains("clover-local"));
}

#[test]
fn chat_completions_route_returns_real_backend_output() {
    let mut server = server(None, 1024);
    let body =
        r#"{"model":"clover-local","messages":[{"role":"user","content":"Hi"}],"max_tokens":8}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 200"));
    assert!(response.contains("local answer"));
}

#[test]
fn request_body_limit_is_enforced_before_json_parsing() {
    let mut server = server(None, 16);
    let body = r#"{"this":"body is too large"}"#;
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 413"));
    assert!(response.contains(r#""type":"error""#));
}

#[test]
fn server_can_be_stopped_and_rejects_further_polls() {
    let mut server = server(None, 1024);
    server.shutdown();
    assert!(matches!(server.serve_one(), Err(ServerError::Stopped)));
}

#[test]
fn configured_rate_limit_returns_429_after_the_allowance() {
    let config = LocalHttpConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        rate_limit_per_minute: 1,
        ..Default::default()
    };
    let mut server = LocalHttpServer::bind(config, Backend).unwrap();

    let first = exchange(
        &mut server,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(first.starts_with("HTTP/1.1 200"));
    let second = exchange(
        &mut server,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(second.starts_with("HTTP/1.1 429"));
}

#[test]
fn oversized_http_headers_are_rejected_even_when_terminator_is_in_same_read() {
    let mut server = server(None, 1024);
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Padding: {}\r\nConnection: close\r\n\r\n",
        "x".repeat(17 * 1024)
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 400"));
}

#[test]
fn content_type_must_be_application_json_not_a_prefix_match() {
    let mut server = server(None, 1024);
    let body =
        r#"{"model":"clover-local","messages":[{"role":"user","content":"Hi"}],"max_tokens":8}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/jsonp\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 415"));
}

#[test]
fn pre_cancelled_http_request_is_rejected_by_the_model_backend() {
    let mut server = server(None, 1024);
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let body =
        r#"{"model":"clover-local","messages":[{"role":"user","content":"Hi"}],"max_tokens":8}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange_with_cancellation(&mut server, &request, cancellation);
    assert!(response.starts_with("HTTP/1.1 499"));
}

#[test]
fn dribbling_headers_are_cut_by_the_absolute_request_deadline() {
    let config = LocalHttpConfig {
        bind_addr: "127.0.0.1:0".parse::<SocketAddr>().unwrap(),
        read_timeout: Duration::from_millis(300),
        ..Default::default()
    };
    let mut server = LocalHttpServer::bind(config, Backend).unwrap();
    let mut client = TcpStream::connect(server.local_addr().unwrap()).unwrap();
    client
        .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n")
        .unwrap();
    // Keep the connection alive while dribbling header lines that never
    // terminate the head. A per-operation socket timeout resets on every
    // fragment, so only an absolute per-request deadline can cut this off;
    // it must fire while the client is still writing.
    let dribbler = std::thread::spawn(move || {
        let started = Instant::now();
        let mut fragments = 0_usize;
        while started.elapsed() < Duration::from_millis(1_200) {
            std::thread::sleep(Duration::from_millis(60));
            let fragment = format!("X-Filler-{fragments}: x\r\n");
            if client.write_all(fragment.as_bytes()).is_err() {
                break;
            }
            fragments += 1;
        }
        (client, fragments)
    });
    let started = Instant::now();
    let mut served = false;
    for _ in 0..2_000 {
        if server.serve_one().unwrap() {
            served = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let elapsed = started.elapsed();
    assert!(served, "server never accepted the client connection");
    let (mut client, fragments_written) = dribbler.join().unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 408"), "{response}");
    assert!(elapsed < Duration::from_secs(1), "elapsed {elapsed:?}");
    assert!(
        fragments_written >= 4,
        "server waited for the whole dribble instead of the deadline: {fragments_written} fragments"
    );
}

#[test]
fn authentication_is_rejected_before_the_body_is_fully_sent() {
    let config = LocalHttpConfig {
        bind_addr: "127.0.0.1:0".parse::<SocketAddr>().unwrap(),
        api_key: Some("local-secret".into()),
        max_request_bytes: 8 * 1024 * 1024,
        read_timeout: Duration::from_secs(5),
        ..Default::default()
    };
    let mut server = LocalHttpServer::bind(config, Backend).unwrap();
    let mut client = TcpStream::connect(server.local_addr().unwrap()).unwrap();
    // A complete head that announces a large body; the body never arrives.
    // Authentication must be decided from the head alone, otherwise this
    // request would hold the owner thread until the socket timeout.
    client
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
               Authorization: Bearer wrong\r\nContent-Type: application/json\r\n\
               Content-Length: 400000\r\n\r\n",
        )
        .unwrap();
    let started = Instant::now();
    let mut served = false;
    for _ in 0..1_000 {
        if server.serve_one().unwrap() {
            served = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let elapsed = started.elapsed();
    assert!(served, "server never accepted the client connection");
    assert!(
        elapsed < Duration::from_secs(1),
        "the server waited for the body before authenticating: {elapsed:?}"
    );
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 401"), "{response}");
}

#[test]
fn anthropic_messages_route_authenticates_with_x_api_key() {
    let mut server = server(Some("local-secret"), 1024);
    let body =
        r#"{"model":"clover-local","messages":[{"role":"user","content":"Hi"}],"max_tokens":8}"#;
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: local-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
}

#[test]
fn wrong_or_misplaced_api_keys_stay_unauthorized() {
    let mut server = server(Some("local-secret"), 1024);
    let body =
        r#"{"model":"clover-local","messages":[{"role":"user","content":"Hi"}],"max_tokens":8}"#;
    // Wrong x-api-key on /v1/messages.
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: not-the-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 401"), "{response}");
    // Correct x-api-key but on the OpenAI route, which only accepts the
    // Authorization bearer header.
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nx-api-key: local-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 401"), "{response}");
    // Both headers present with wrong values.
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer nope\r\nx-api-key: nope\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 401"), "{response}");
    // A correct bearer token keeps working on the Anthropic route.
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer local-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let response = exchange(&mut server, &request);
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
}
