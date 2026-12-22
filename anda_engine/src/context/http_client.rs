//! Outbound HTTP client shared by engine contexts.
//!
//! Backs [`HttpFeatures::https_call`](anda_core::HttpFeatures::https_call) on agent
//! and tool contexts, and keeps its URL policy and default transport settings in
//! one place. Model providers and MCP sessions use their own clients.

use anda_core::{BoxError, check_http_url};
use std::{
    sync::{Arc, OnceLock},
    time::Duration,
};

use crate::APP_USER_AGENT;

/// HTTP client plus the URL policy applied before every request.
///
/// Clones share one connection pool. Without a host-supplied client, the default
/// one is built on first use, so an engine that never calls out does not depend
/// on the platform's TLS setup.
#[derive(Clone, Debug, Default)]
pub(crate) struct HttpClient {
    client: Arc<OnceLock<reqwest::Client>>,
    allow_http: bool,
}

impl HttpClient {
    /// Uses `client` when given; `allow_http` also accepts plain `http://` URLs.
    pub(crate) fn new(client: Option<reqwest::Client>, allow_http: bool) -> Self {
        Self {
            client: Arc::new(client.map_or_else(OnceLock::new, OnceLock::from)),
            allow_http,
        }
    }

    /// Validates `url` and sends the request.
    pub(crate) async fn call(
        &self,
        url: &str,
        method: http::Method,
        headers: Option<http::HeaderMap>,
        body: Option<Vec<u8>>,
    ) -> Result<reqwest::Response, BoxError> {
        let url = check_http_url(url, self.allow_http)?;
        let mut req = self.client()?.request(method, url);
        if let Some(headers) = headers {
            req = req.headers(headers);
        }
        if let Some(body) = body {
            req = req.body(body);
        }
        Ok(req.send().await?)
    }

    fn client(&self) -> Result<&reqwest::Client, BoxError> {
        if let Some(client) = self.client.get() {
            return Ok(client);
        }
        let client = default_client(self.allow_http)?;
        Ok(self.client.get_or_init(|| client))
    }
}

/// Builds the client used when the host does not supply one.
///
/// `https_only` also covers redirects, which [`check_http_url`] cannot see.
fn default_client(allow_http: bool) -> Result<reqwest::Client, BoxError> {
    Ok(reqwest::Client::builder()
        .use_rustls_tls()
        .https_only(!allow_http)
        .http2_keep_alive_interval(Some(Duration::from_secs(25)))
        .http2_keep_alive_timeout(Duration::from_secs(15))
        .http2_keep_alive_while_idle(true)
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(120))
        .gzip(true)
        .user_agent(APP_USER_AGENT)
        .build()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, body::Bytes, http::HeaderMap, routing::post};

    #[tokio::test]
    async fn url_policy_is_enforced_before_any_request() {
        let strict = HttpClient::default();
        let relaxed = HttpClient::new(None, true);
        for (client, url, expected) in [
            (&strict, "http://127.0.0.1:1/", "scheme must be https"),
            (&strict, "https://trusted@evil.example/", "userinfo"),
            (
                &relaxed,
                "file:///etc/passwd",
                "scheme must be http or https",
            ),
            (&relaxed, "not-a-url", "Invalid url"),
        ] {
            let err = client
                .call(url, http::Method::GET, None, None)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{url}: {err}");
        }
        // Rejected URLs must not even construct the default transport.
        assert!(strict.client.get().is_none());
    }

    #[tokio::test]
    async fn supplied_client_sends_method_headers_and_body() {
        let app = Router::new().route(
            "/echo",
            post(|headers: HeaderMap, body: Bytes| async move {
                format!(
                    "{}:{}",
                    headers["x-test"].to_str().unwrap(),
                    String::from_utf8_lossy(&body)
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/echo", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let headers = HeaderMap::from_iter([(
            http::HeaderName::from_static("x-test"),
            http::HeaderValue::from_static("header"),
        )]);
        let response = HttpClient::new(Some(client), true)
            .call(
                &url,
                http::Method::POST,
                Some(headers),
                Some(b"body".to_vec()),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.text().await.unwrap(), "header:body");
    }

    #[tokio::test]
    async fn default_client_refuses_plain_http_even_without_the_url_check() {
        // Redirect targets bypass `check_http_url`, so the transport must refuse too.
        let err = default_client(false)
            .unwrap()
            .get("http://127.0.0.1:1/")
            .send()
            .await
            .unwrap_err();
        assert!(err.is_builder(), "{err:?}");
    }
}
