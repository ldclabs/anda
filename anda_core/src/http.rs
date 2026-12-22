//! HTTP utilities for CBOR RPC calls.
//!
//! The main types are:
//! - [`RPCRequest`]: Represents a generic RPC request with CBOR-encoded parameters;
//! - [`RPCResponse`]: Represents a response from an RPC call;
//! - [`HttpRPCError`]: Represents possible errors during RPC operations.
//!
//! The main functions are:
//! - [`http_rpc`]: Makes a generic CBOR-encoded RPC call;
//! - [`cbor_rpc`]: Sends a raw CBOR-encoded request and returns the remote payload;
//! - [`check_http_url`]: Validates an outbound HTTP(S) endpoint.

use cbor2::{from_slice, to_canonical_vec};
use http::header;
use ic_auth_types::ByteBufB64;
use reqwest::Client;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::fmt::{Debug, Display};

use crate::BoxError;

/// MIME type used for CBOR-encoded RPC request and response bodies.
pub const CONTENT_TYPE_CBOR: &str = "application/cbor";
/// MIME type used for JSON HTTP request and response bodies.
pub const CONTENT_TYPE_JSON: &str = "application/json";
/// MIME type used for plain text HTTP response bodies.
pub const CONTENT_TYPE_TEXT: &str = "text/plain";

/// Maximum size, in bytes, accepted for a CBOR RPC success response body.
///
/// `reqwest` does not bound response bodies by default, so this cap protects the
/// calling process against a hostile or misbehaving remote returning an unbounded
/// payload.
pub const MAX_RPC_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of bytes retained from a remote error response body.
const MAX_RPC_ERROR_BYTES: usize = 8 * 1024;

/// Upper bound on the buffer capacity pre-reserved from a remote's (untrusted)
/// `Content-Length` before any body bytes are read.
///
/// Capping this well below [`MAX_RPC_RESPONSE_BYTES`] stops a hostile or
/// misbehaving remote from forcing a large up-front allocation by advertising a
/// big `Content-Length` and then sending little or nothing (e.g. holding the
/// connection open). The buffer still grows as real data arrives, so legitimate
/// large responses are unaffected apart from a few amortized reallocations.
const MAX_RPC_PREALLOC_BYTES: usize = 256 * 1024;

/// Owned RPC request with a method name and CBOR-encoded parameters.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RPCRequest {
    /// The method name to call.
    pub method: String,

    /// CBOR-encoded parameters for the RPC call.
    /// Parameters should be provided as a tuple, where each element represents a single argument.
    /// Examples:
    /// - `()`: No arguments;
    /// - `(1,)`: Single argument;
    /// - `(1, "hello", 3.14)`: Three arguments.
    pub params: ByteBufB64,
}

/// Borrowed RPC request with a method name and CBOR-encoded parameters.
#[derive(Clone, Debug, Serialize)]
pub struct RPCRequestRef<'a> {
    /// The method name to call.
    pub method: &'a str,
    /// CBOR-encoded parameters for the RPC call.
    /// Parameters should be provided as a tuple, where each element represents a single argument.
    /// Examples:
    /// - `()`: No arguments;
    /// - `(1,)`: Single argument;
    /// - `(1, "hello", 3.14)`: Three arguments.
    pub params: &'a ByteBufB64,
}

/// RPC response payload returned by remote engines.
///
/// `Ok` contains the encoded success payload. `Err` contains a
/// remote error message.
pub type RPCResponse = Result<ByteBufB64, String>;

/// Paginated list response.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ListObject<T> {
    /// Items returned on this page.
    pub data: Vec<T>,

    /// Total number of matching items when the backend can report it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_size: Option<u64>,

    /// Opaque token to request the next page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_page_token: Option<String>,
}

/// Errors returned by [`http_rpc`] and [`cbor_rpc`].
#[derive(Debug, thiserror::Error)]
pub enum HttpRPCError {
    /// The request body could not be encoded or the HTTP request failed.
    #[error("http_rpc({endpoint:?}, {path:?}): send error: {error}")]
    RequestError {
        /// Remote endpoint URL used for the RPC request.
        endpoint: String,
        /// RPC path or method associated with the request.
        path: String,
        /// Underlying request or encoding error.
        error: String,
    },

    /// The remote endpoint returned a non-success status code.
    #[error("http_rpc({endpoint:?}, {path:?}): response status {status}, error: {error}")]
    ResponseError {
        /// Remote endpoint URL used for the RPC request.
        endpoint: String,
        /// RPC path or method associated with the response.
        path: String,
        /// HTTP status code returned by the remote endpoint.
        status: u16,
        /// Response body or status parsing error.
        error: String,
    },

    /// The remote endpoint returned an application-level error result.
    ///
    /// This is distinct from [`HttpRPCError::ResultError`]: the transport and
    /// decoding succeeded, but the remote reported a failure in its payload.
    #[error("http_rpc({endpoint:?}, {path:?}): remote error: {error}")]
    RemoteError {
        /// Remote endpoint URL used for the RPC request.
        endpoint: String,
        /// RPC path or method associated with the request.
        path: String,
        /// Error message reported by the remote endpoint.
        error: String,
    },

    /// The response payload could not be decoded into the expected type.
    #[error("http_rpc({endpoint:?}, {path:?}): parse result error: {error}")]
    ResultError {
        /// Remote endpoint URL used for the RPC request.
        endpoint: String,
        /// RPC path or method associated with the result.
        path: String,
        /// Underlying payload decoding error.
        error: String,
    },
}

impl HttpRPCError {
    fn request(endpoint: &str, path: &dyn Display, error: impl Debug) -> Self {
        Self::RequestError {
            endpoint: endpoint.to_string(),
            path: path.to_string(),
            error: format!("{error:?}"),
        }
    }

    fn result(endpoint: &str, path: &dyn Display, error: impl Debug) -> Self {
        Self::ResultError {
            endpoint: endpoint.to_string(),
            path: path.to_string(),
            error: format!("{error:?}"),
        }
    }
}

/// Calls a remote CBOR RPC method and decodes its CBOR response payload.
///
/// # Arguments
/// * `client` - HTTP client to use for the request.
/// * `endpoint` - URL endpoint to send the request to.
/// * `method` - RPC method name to call.
/// * `args` - Arguments to serialize as CBOR and send with the request.
///
/// # Returns
/// Result with either the deserialized response or an [`HttpRPCError`].
pub async fn http_rpc<T>(
    client: &Client,
    endpoint: &str,
    method: &str,
    args: &impl Serialize,
) -> Result<T, HttpRPCError>
where
    T: DeserializeOwned,
{
    let args = to_canonical_vec(args).map_err(|e| HttpRPCError::request(endpoint, &method, e))?;
    let req = to_canonical_vec(&RPCRequestRef {
        method,
        params: &args.into(),
    })
    .map_err(|e| HttpRPCError::request(endpoint, &method, e))?;

    let res = cbor_rpc(client, endpoint, method, None, req).await?;
    from_slice(&res[..]).map_err(|e| HttpRPCError::result(endpoint, &method, e))
}

/// Validates that `url` is a well-formed HTTP(S) endpoint and returns it parsed.
///
/// Only the `https` scheme is accepted unless `allow_http` is set, which is meant
/// for local development. Every other scheme (`file`, `ftp`, `data`, ...) is
/// rejected, and the URL must carry a host.
///
/// Embedded userinfo is rejected: in `https://api.trusted.example@evil.tld/` the
/// authority is `evil.tld`, but the text reads as the trusted host. That mismatch
/// would send the request, and any credential it carries, to the attacker's host.
///
/// This is a syntactic guard, not an SSRF firewall: it does not block private,
/// loopback, or link-local hosts (e.g. cloud metadata at `169.254.169.254`), and
/// it does not re-validate redirect hops.
pub fn check_http_url(url: &str, allow_http: bool) -> Result<reqwest::Url, BoxError> {
    let parsed = reqwest::Url::parse(url).map_err(|err| format!("Invalid url: {err}"))?;
    let scheme = parsed.scheme();
    if scheme != "https" && !(allow_http && scheme == "http") {
        let expected = if allow_http { "http or https" } else { "https" };
        return Err(format!("Invalid url: scheme must be {expected}").into());
    }
    if !parsed.has_host() {
        return Err("Invalid url: missing host".into());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("Invalid url: embedded userinfo is not allowed".into());
    }
    Ok(parsed)
}

/// Sends a raw CBOR RPC request and returns the remote payload.
///
/// Only HTTP `200 OK` is treated as success; any other status (including other
/// `2xx` codes) is reported as [`HttpRPCError::ResponseError`]. The success body
/// is streamed with a [`MAX_RPC_RESPONSE_BYTES`] cap so an oversized response is
/// rejected before it is fully buffered.
///
/// # Arguments
/// * `client` - HTTP client to use for the request.
/// * `endpoint` - URL endpoint to send the request to.
/// * `path` - Path or identifier for the request, used only in error context.
/// * `headers` - Optional headers to include in the request.
/// * `body` - CBOR-encoded request body.
///
/// # Returns
/// Result with either the raw ByteBuf response or an [`HttpRPCError`].
pub async fn cbor_rpc(
    client: &Client,
    endpoint: &str,
    path: impl Display,
    headers: Option<http::HeaderMap>,
    body: Vec<u8>,
) -> Result<ByteBufB64, HttpRPCError> {
    let mut headers = headers.unwrap_or_default();
    let ct = http::HeaderValue::from_static(CONTENT_TYPE_CBOR);
    headers.insert(header::CONTENT_TYPE, ct.clone());
    headers.insert(header::ACCEPT, ct);
    let res = client
        .post(endpoint)
        .headers(headers)
        .body(body)
        .send()
        .await
        .map_err(|e| HttpRPCError::request(endpoint, &path, e))?;
    let status = res.status().as_u16();
    if status != 200 {
        return Err(HttpRPCError::ResponseError {
            endpoint: endpoint.to_string(),
            path: path.to_string(),
            status,
            error: read_error_body(res).await,
        });
    }

    let data = read_body_capped(res)
        .await
        .map_err(|error| HttpRPCError::ResultError {
            endpoint: endpoint.to_string(),
            path: path.to_string(),
            error,
        })?;
    let res: RPCResponse =
        from_slice(&data[..]).map_err(|e| HttpRPCError::result(endpoint, &path, e))?;
    res.map_err(|error| HttpRPCError::RemoteError {
        endpoint: endpoint.to_string(),
        path: path.to_string(),
        error,
    })
}

/// Reads a response body into memory while enforcing [`MAX_RPC_RESPONSE_BYTES`].
///
/// The body is streamed in chunks so an oversized response is rejected before it
/// is fully buffered, even when the remote omits or misreports `Content-Length`.
async fn read_body_capped(mut res: reqwest::Response) -> Result<Vec<u8>, String> {
    let content_length = res.content_length();
    if let Some(len) = content_length
        && len > MAX_RPC_RESPONSE_BYTES as u64
    {
        return Err(format!(
            "response body too large: {len} bytes exceeds limit {MAX_RPC_RESPONSE_BYTES} bytes"
        ));
    }

    // Only pre-reserve a bounded amount: `Content-Length` is remote-controlled,
    // so honoring it up to the full cap would let a remote force a large
    // allocation without sending a matching body.
    let mut data: Vec<u8> = Vec::with_capacity(
        content_length
            .map(|len| (len as usize).min(MAX_RPC_PREALLOC_BYTES))
            .unwrap_or(0),
    );
    while let Some(chunk) = res.chunk().await.map_err(|e| format!("{e:?}"))? {
        if data.len().saturating_add(chunk.len()) > MAX_RPC_RESPONSE_BYTES {
            return Err(format!(
                "response body too large: exceeds limit {MAX_RPC_RESPONSE_BYTES} bytes"
            ));
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

/// Reads a remote error body, truncating it to [`MAX_RPC_ERROR_BYTES`] for
/// diagnostics so a large error payload cannot exhaust memory either.
async fn read_error_body(mut res: reqwest::Response) -> String {
    let mut data: Vec<u8> = Vec::new();
    while data.len() < MAX_RPC_ERROR_BYTES
        && let Ok(Some(chunk)) = res.chunk().await
    {
        let take = chunk.len().min(MAX_RPC_ERROR_BYTES - data.len());
        data.extend_from_slice(&chunk[..take]);
    }
    String::from_utf8_lossy(&data).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, body::Bytes, extract::State, response::IntoResponse, routing::post};
    use http::{HeaderMap, StatusCode};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[derive(Clone)]
    struct ResponseSpec {
        status: StatusCode,
        body: Vec<u8>,
    }

    #[derive(Clone, Debug)]
    struct RecordedRequest {
        headers: HeaderMap,
        body: Vec<u8>,
    }

    type SharedState = Arc<Mutex<(ResponseSpec, Option<RecordedRequest>)>>;

    struct FailingSerialize;

    impl Serialize for FailingSerialize {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom("serialize failed"))
        }
    }

    async fn handler(
        State(state): State<SharedState>,
        headers: HeaderMap,
        body: Bytes,
    ) -> impl IntoResponse {
        let mut state = state.lock().unwrap();
        state.1 = Some(RecordedRequest {
            headers,
            body: body.to_vec(),
        });
        (state.0.status, state.0.body.clone())
    }

    async fn spawn_server(status: StatusCode, body: Vec<u8>) -> (String, SharedState) {
        let state = Arc::new(Mutex::new((
            ResponseSpec { status, body },
            None::<RecordedRequest>,
        )));
        let app = Router::new()
            .route("/", post(handler))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(std::future::IntoFuture::into_future(axum::serve(
            listener, app,
        )));
        (format!("http://{addr}"), state)
    }

    async fn spawn_truncated_body_server() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut req = [0_u8; 1024];
            let _ = stream.read(&mut req).await;
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/cbor\r\ncontent-length: 64\r\n\r\npartial",
                )
                .await
                .unwrap();
            stream.shutdown().await.unwrap();
        });
        format!("http://{addr}")
    }

    /// Advertises a `Content-Length` larger than the cap so the body-size guard
    /// can reject the response without buffering it.
    async fn spawn_oversized_content_length_server() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut req = [0_u8; 1024];
            let _ = stream.read(&mut req).await;
            let header = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/cbor\r\ncontent-length: {}\r\n\r\n",
                MAX_RPC_RESPONSE_BYTES as u64 + 1
            );
            let _ = stream.write_all(header.as_bytes()).await;
            let _ = stream.write_all(b"partial").await;
            let _ = stream.shutdown().await;
        });
        format!("http://{addr}")
    }

    fn rpc_response(result: RPCResponse) -> Vec<u8> {
        to_canonical_vec(&result).unwrap()
    }

    fn rpc_success<T: Serialize>(value: &T) -> Vec<u8> {
        let payload = to_canonical_vec(value).unwrap();
        rpc_response(Ok(ByteBufB64::from(payload)))
    }

    fn client() -> Client {
        Client::builder().no_proxy().build().unwrap()
    }

    fn recorded(state: &SharedState) -> RecordedRequest {
        state.lock().unwrap().1.clone().unwrap()
    }

    #[tokio::test]
    async fn http_rpc_sends_cbor_request_and_decodes_response() {
        let (endpoint, state) =
            spawn_server(StatusCode::OK, rpc_success(&"pong".to_string())).await;
        let output: String = http_rpc(&client(), &endpoint, "ping", &("arg", 7_u8))
            .await
            .unwrap();
        assert_eq!(output, "pong");

        let req = recorded(&state);
        assert_eq!(
            req.headers.get(header::CONTENT_TYPE).unwrap(),
            CONTENT_TYPE_CBOR
        );
        assert_eq!(req.headers.get(header::ACCEPT).unwrap(), CONTENT_TYPE_CBOR);
        let decoded: RPCRequest = from_slice(&req.body[..]).unwrap();
        assert_eq!(decoded.method, "ping");
        let args: (String, u8) = from_slice(&decoded.params.0[..]).unwrap();
        assert_eq!(args, ("arg".to_string(), 7));
    }

    #[tokio::test]
    async fn cbor_rpc_reports_http_remote_and_decode_errors() {
        let (endpoint, _) = spawn_server(StatusCode::BAD_REQUEST, b"bad request".to_vec()).await;
        let err = cbor_rpc(&client(), &endpoint, "path", None, Vec::new())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            HttpRPCError::ResponseError {
                status: 400,
                error,
                ..
            } if error == "bad request"
        ));

        let (endpoint, _) = spawn_server(
            StatusCode::OK,
            rpc_response(Err("remote failed".to_string())),
        )
        .await;
        let err = cbor_rpc(&client(), &endpoint, "path", None, Vec::new())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            HttpRPCError::RemoteError { error, .. } if error == "remote failed"
        ));

        let (endpoint, _) = spawn_server(StatusCode::OK, b"not cbor".to_vec()).await;
        let err = cbor_rpc(&client(), &endpoint, "path", None, Vec::new())
            .await
            .unwrap_err();
        assert!(matches!(err, HttpRPCError::ResultError { .. }));
    }

    #[tokio::test]
    async fn error_body_returns_as_soon_as_the_excerpt_is_full() {
        use futures::{StreamExt, stream};
        let chunks = stream::iter([Ok::<_, std::io::Error>(vec![b'x'; MAX_RPC_ERROR_BYTES])])
            .chain(stream::pending());
        let response =
            reqwest::Response::from(::http::Response::new(reqwest::Body::wrap_stream(chunks)));
        let excerpt =
            tokio::time::timeout(std::time::Duration::from_secs(1), read_error_body(response))
                .await
                .unwrap();
        assert_eq!(excerpt.len(), MAX_RPC_ERROR_BYTES);
    }

    #[tokio::test]
    async fn http_rpc_reports_payload_decode_errors() {
        let (endpoint, _) = spawn_server(StatusCode::OK, rpc_success(&"not a number")).await;
        let err = http_rpc::<u64>(&client(), &endpoint, "number", &()).await;
        assert!(matches!(err, Err(HttpRPCError::ResultError { .. })));
    }

    #[tokio::test]
    async fn request_encoding_errors_are_reported_before_sending() {
        let err = http_rpc::<String>(
            &client(),
            "http://127.0.0.1:1",
            "serialize",
            &FailingSerialize,
        )
        .await
        .unwrap_err();
        assert!(matches!(
            err,
            HttpRPCError::RequestError {
                path,
                error,
                ..
            } if path == "serialize" && error.contains("serialize failed")
        ));
    }

    #[test]
    fn check_http_url_limits_schemes_hosts_and_userinfo() {
        assert_eq!(
            check_http_url("https://engine.example/default", false)
                .unwrap()
                .as_str(),
            "https://engine.example/default"
        );
        assert!(check_http_url("http://127.0.0.1:8042/default", true).is_ok());

        for (url, allow_http, expected) in [
            ("http://engine.example", false, "scheme must be https"),
            ("file:///etc/passwd", true, "scheme must be http or https"),
            ("not-a-url", true, "Invalid url"),
            ("https://trusted@evil.example/", false, "userinfo"),
            ("https://trusted:pw@evil.example/", false, "userinfo"),
            ("http://:pw@evil.example/", true, "userinfo"),
        ] {
            let err = check_http_url(url, allow_http).unwrap_err().to_string();
            assert!(err.contains(expected), "{url}: {err}");
        }
    }

    #[tokio::test]
    async fn cbor_rpc_reports_body_read_errors() {
        let endpoint = spawn_truncated_body_server().await;
        let err = cbor_rpc(&client(), &endpoint, "body", None, Vec::new())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            HttpRPCError::ResultError { ref path, .. } if path == "body"
        ));
    }

    #[tokio::test]
    async fn cbor_rpc_rejects_oversized_response_body() {
        let endpoint = spawn_oversized_content_length_server().await;
        let err = cbor_rpc(&client(), &endpoint, "big", None, Vec::new())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            HttpRPCError::ResultError { ref path, ref error, .. }
                if path == "big" && error.contains("too large")
        ));
    }

    #[tokio::test]
    async fn cbor_rpc_reports_send_errors() {
        let err = cbor_rpc(
            &client(),
            "http://127.0.0.1:1",
            "unreachable",
            None,
            Vec::new(),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HttpRPCError::RequestError { .. }));
        assert!(err.to_string().contains("unreachable"));
    }
}
