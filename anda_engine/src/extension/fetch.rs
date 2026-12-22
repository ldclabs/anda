//! Fetch Resources Extension for Anda Engine
//!
//! This module provides functionality to fetch resources from URLs, allowing
//! the engine to retrieve content from web endpoints and return it as strings.
//!
//! # Features
//! - Fetch resources from any HTTPS URL
//! - Automatic content type handling
//! - UTF-8 string conversion with base64 fallback for binary content
//! - Integration with Anda's HTTP features
//!
//! # Usage
//! ```rust
//! use anda_engine::{engine::Engine, extension::fetch::FetchWebResourcesTool};
//! use std::sync::Arc;
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<(), anda_core::BoxError> {
//! let engine = Engine::builder()
//!     .register_tool(Arc::new(FetchWebResourcesTool::new()))?
//!     .empty().await?;
//! # assert!(engine.tools(None).iter().any(|tool| tool.definition.name == FetchWebResourcesTool::NAME));
//! # Ok(())
//! # }
//! ```

use anda_core::{
    BoxError, FunctionDefinition, HttpFeatures, Json, Principal, Resource, StateFeatures, Tool,
    ToolEffect, ToolOutput, ToolPresentation,
};
use encoding_rs::Encoding;
use futures_util::StreamExt;
use http::{StatusCode, header};
use ic_auth_types::ByteBufB64;
use mime::Mime;
use moka::future::Cache;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{net::IpAddr, sync::Arc, time::Duration};

mod html;

use crate::{
    context::BaseCtx,
    extension::{
        deserialize_null_default, inline_media_presentation, presented_call, tool_definition,
    },
    hook::DynToolHook,
};

/// Maximum response body size accepted by [`FetchWebResourcesTool::fetch`].
///
/// Fetched content is buffered in memory, so anything larger is rejected
/// instead of exhausting engine memory. Model-facing tool responses are
/// additionally capped by [`DEFAULT_FETCH_INLINE_BYTES`] / `max_bytes`.
pub const MAX_FETCH_BODY_SIZE: usize = 20 * 1024 * 1024; // 20 MB

/// Default inline text budget returned to the model by [`FetchWebResourcesTool`].
pub const DEFAULT_FETCH_INLINE_BYTES: usize = 32 * 1024;

/// Maximum configurable inline text budget for [`FetchWebResourcesTool`].
pub const MAX_FETCH_INLINE_BYTES: usize = 256 * 1024;

const MAX_ERROR_BODY_PREVIEW_BYTES: usize = 2048;

/// How long the rest of a truncated response stays available to later pages.
const PAGE_CACHE_TTL: Duration = Duration::from_secs(10 * 60);
/// Total text the page cache may hold.
const PAGE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

/// Validates that `url` targets a public host before a model-controlled fetch.
///
/// This reduces SSRF exposure: an agent can otherwise ask the fetch tool to reach cloud
/// metadata endpoints (e.g. `169.254.169.254`), loopback services, or other internal hosts.
/// The check rejects non-`http(s)` schemes and any host that resolves to a loopback, private,
/// link-local, unique-local, or unspecified address.
///
/// Note: the host is validated at call time only. HTTP redirect hops are not re-validated, so a
/// public URL that redirects to an internal address can still bypass this check. Deployments that
/// need stronger guarantees should also disable redirects on the HTTP client.
pub async fn validate_public_url(url: &str) -> Result<(), BoxError> {
    let parsed = reqwest::Url::parse(url).map_err(|err| format!("invalid url {url:?}: {err}"))?;
    match parsed.scheme() {
        "http" | "https" => {}
        scheme => {
            return Err(format!("unsupported url scheme {scheme:?} (url: {url})").into());
        }
    }

    let host = match parsed.host() {
        Some(url::Host::Ipv4(ip)) => return reject_non_public_ip(ip.into(), url),
        Some(url::Host::Ipv6(ip)) => return reject_non_public_ip(ip.into(), url),
        Some(url::Host::Domain(host)) => host,
        None => return Err(format!("url {url:?} has no host").into()),
    };
    let port = parsed.port_or_known_default().unwrap_or(0);
    let mut addrs = tokio::net::lookup_host((host, port))
        .await
        .map_err(|err| format!("failed to resolve host {host:?} (url: {url}): {err}"))?
        .peekable();
    if addrs.peek().is_none() {
        return Err(format!("host {host:?} did not resolve to any address (url: {url})").into());
    }
    for addr in addrs {
        reject_non_public_ip(addr.ip(), url)?;
    }
    Ok(())
}

fn reject_non_public_ip(ip: IpAddr, url: &str) -> Result<(), BoxError> {
    if is_non_public_ip(&ip) {
        return Err(
            format!("access to non-public address {ip} is not allowed (url: {url})").into(),
        );
    }
    Ok(())
}

/// Returns true for addresses that must not be reachable through a model-controlled fetch.
fn is_non_public_ip(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local() // includes 169.254.0.0/16 metadata endpoints
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_documentation()
        }
        IpAddr::V6(v6) => {
            if v6.is_loopback() || v6.is_unspecified() {
                return true;
            }
            // IPv4-mapped addresses embed an IPv4 target; validate it as IPv4.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_non_public_ip(&IpAddr::V4(v4));
            }
            let first = v6.segments()[0];
            // Unique-local fc00::/7 or link-local unicast fe80::/10.
            (first & 0xfe00) == 0xfc00 || (first & 0xffc0) == 0xfe80
        }
    }
}

/// Arguments for fetching resources from a URL.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct FetchWebResourcesArgs {
    /// The public HTTP(S) URL to fetch.
    pub url: String,
    /// Output format for HTML pages: `"markdown"` (default for HTML, strips scripts/styles/boilerplate), `"text"` (plain text), or `"raw"` (unmodified decoded body). Non-HTML text/JSON is always returned decoded as-is.
    #[serde(default)]
    #[schemars(extend("enum" = ["markdown", "text", "raw", null]))]
    pub format: Option<String>,
    /// Zero-based byte offset into the extracted text for paging through truncated responses (default: 0). Later pages come from the response the first page was cut from; 0 fetches again.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub offset: usize,
    /// Maximum inline text bytes to return (default: 32768, clamped to 1024..=262144).
    #[serde(default)]
    pub max_bytes: Option<usize>,
}

/// Typed hook for fetch tool calls.
pub type FetchToolHook = DynToolHook<FetchWebResourcesArgs, String>;

/// Fetch Resources Tool implementation
///
/// Fetches public HTTP(S) resources with bounded, agent-friendly output:
/// - HTML pages are converted to clean Markdown by default (`format: "markdown" | "text" | "raw"`)
/// - Text output is capped to an inline byte budget (default 32 KiB) and pageable via `offset`.
///   Later pages are cut from the same response, kept in memory for ten minutes per caller, so
///   they neither fetch again nor shift when the page changes
/// - Supported images and audio are returned as native [`ToolPresentation`] media
/// - Unsupported binary payloads return concise metadata instead of dumping base64 prose
/// - Non-2xx responses include status, `Retry-After` (when present), and a bounded error preview
#[derive(Debug, Clone)]
pub struct FetchWebResourcesTool {
    max_inline_bytes: usize,
    description: String,
    pages: Cache<PageKey, Arc<FetchedText>>,
}

/// Caller, URL and output format of a response kept for paging.
type PageKey = (Principal, String, String);

/// Text extracted from a response, before it is cut into pages.
#[derive(Debug)]
struct FetchedText {
    status: StatusCode,
    final_url: String,
    mime: String,
    text: String,
}

/// What a response holds for the model.
enum Fetched {
    Text(FetchedText),
    /// Media or a binary summary, which has no pages.
    Whole(ToolPresentation),
}

impl Default for FetchWebResourcesTool {
    fn default() -> Self {
        Self::new()
    }
}

impl FetchWebResourcesTool {
    /// Function name used when registering the fetch tool.
    pub const NAME: &'static str = "fetch_web_resources";

    /// Creates a new FetchWebResourcesTool instance with the default 32 KiB inline budget.
    pub fn new() -> Self {
        Self {
            max_inline_bytes: DEFAULT_FETCH_INLINE_BYTES,
            description: format!(
                "Fetch a public URL over HTTP(S) with GET. Hosts resolving to loopback, private, link-local, or non-public addresses are rejected. HTML pages are cleaned and converted to Markdown by default (set `format` to `text` or `raw` if needed). Inline text output is capped (default {} KiB, max {} KiB) and pageable with `offset`. Supported images and audio are returned as inline media; other binaries return metadata instead of raw base64. Bodies over 20 MB are rejected.",
                DEFAULT_FETCH_INLINE_BYTES / 1024,
                MAX_FETCH_INLINE_BYTES / 1024
            ),
            pages: Cache::builder()
                .max_capacity(PAGE_CACHE_BYTES)
                .weigher(|_, page: &Arc<FetchedText>| {
                    u32::try_from(page.text.len()).unwrap_or(u32::MAX)
                })
                .time_to_live(PAGE_CACHE_TTL)
                .build(),
        }
    }

    /// Overrides the default inline text budget (clamped to `1 KiB..=256 KiB`).
    pub fn with_max_inline_bytes(mut self, bytes: usize) -> Self {
        self.max_inline_bytes = bytes.clamp(1024, MAX_FETCH_INLINE_BYTES);
        self
    }

    /// Overrides the model-facing tool description.
    pub fn with_description(mut self, description: String) -> Self {
        self.description = description;
        self
    }

    /// Fetches content from the specified URL, returning status, final URL, headers, and raw bytes.
    ///
    /// When `validate_redirects` is true, if the final response URL differs from `url` it is
    /// re-validated with [`validate_public_url`] before reading either an error or success body.
    async fn fetch_detailed(
        ctx: &impl HttpFeatures,
        url: &str,
        validate_redirects: bool,
    ) -> Result<(StatusCode, String, header::HeaderMap, Vec<u8>), BoxError> {
        let mut headers = header::HeaderMap::new();

        headers.insert(
            header::ACCEPT,
            "text/markdown, application/json, text/plain, text/html;q=0.9, */*;q=0.8"
                .parse()
                .expect("invalid header value"),
        );

        let response = ctx
            .https_call(url, http::Method::GET, Some(headers), None)
            .await?;

        let status = response.status();
        let final_url = response.url().to_string();
        let headers = response.headers().clone();

        if validate_redirects && !final_url.is_empty() && final_url != url {
            validate_public_url(&final_url).await?;
        }

        if !status.is_success() {
            let retry_after = headers
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .map(|v| format!(" (Retry-After: {v})"))
                .unwrap_or_default();
            let mut err_body = Vec::new();
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                if let Ok(chunk) = chunk {
                    let take = chunk
                        .len()
                        .min(MAX_ERROR_BODY_PREVIEW_BYTES.saturating_sub(err_body.len()));
                    err_body.extend_from_slice(&chunk[..take]);
                    if err_body.len() >= MAX_ERROR_BODY_PREVIEW_BYTES {
                        break;
                    }
                } else {
                    break;
                }
            }
            let body_hint = String::from_utf8_lossy(&err_body).trim().to_string();
            let detail = if body_hint.is_empty() {
                String::new()
            } else {
                format!(": {body_hint}")
            };
            return Err(format!("Fetch failed with status: {status}{retry_after}{detail}").into());
        }

        if let Some(content_length) = response.content_length()
            && content_length > MAX_FETCH_BODY_SIZE as u64
        {
            return Err(format!(
                "Fetch failed: content length {} exceeds the limit of {} bytes (url: {})",
                content_length, MAX_FETCH_BODY_SIZE, url
            )
            .into());
        }

        let mut body: Vec<u8> = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| format!("Failed to read response body: {}", e))?;
            if body.len() + chunk.len() > MAX_FETCH_BODY_SIZE {
                return Err(format!(
                    "Fetch failed: response body exceeds the limit of {} bytes (url: {})",
                    MAX_FETCH_BODY_SIZE, url
                )
                .into());
            }
            body.extend_from_slice(&chunk);
        }

        Ok((status, final_url, headers, body))
    }

    /// Fetches content from the specified URL
    ///
    /// # Arguments
    /// * `ctx` - HTTP context for making requests
    /// * `url` - The URL to fetch content from
    ///
    /// # Returns
    /// Response headers and raw bytes of the fetched content or an error
    pub async fn fetch(
        ctx: &impl HttpFeatures,
        url: &str,
    ) -> Result<(header::HeaderMap, Vec<u8>), BoxError> {
        let (_, _, headers, body) = Self::fetch_detailed(ctx, url, false).await?;
        Ok((headers, body))
    }

    /// Fetches a model-supplied public URL as bytes after validating both the initial
    /// target and the final redirected URL against non-public addresses.
    pub(crate) async fn fetch_public_bytes(
        ctx: &impl HttpFeatures,
        url: &str,
    ) -> Result<(header::HeaderMap, ByteBufB64), BoxError> {
        validate_public_url(url).await?;
        let (_, _, headers, body) = Self::fetch_detailed(ctx, url, true).await?;
        let buf = match Self::decode_text(&headers, &body) {
            Some(text) => ByteBufB64(text.into_bytes()),
            None => ByteBufB64(body),
        };
        Ok((headers, buf))
    }

    /// Fetches content from the specified URL and returns it as text (base64-url encoded if not UTF-8)
    ///
    /// # Arguments
    /// * `ctx` - HTTP context for making requests
    /// * `url` - The URL to fetch content from
    ///
    /// # Returns
    /// String content (UTF-8 or base64-url encoded) or an error
    pub async fn fetch_as_text(ctx: &impl HttpFeatures, url: &str) -> Result<String, BoxError> {
        let (headers, body) = Self::fetch(ctx, url).await?;
        match Self::decode_text(&headers, &body) {
            Some(text) => Ok(text),
            None => match String::from_utf8(body) {
                Ok(text) => Ok(text),
                Err(e) => Ok(ByteBufB64(e.into_bytes()).to_string()),
            },
        }
    }

    /// Fetches content from the specified URL and returns it as a byte buffer.
    /// If the content is text and character encoding is not UTF-8, it will be converted to UTF-8.
    ///
    /// # Arguments
    /// * `ctx` - HTTP context for making requests
    /// * `url` - The URL to fetch content from
    ///
    /// # Returns
    /// Base64-url encoded byte buffer or an error
    pub async fn fetch_as_bytes(
        ctx: &impl HttpFeatures,
        url: &str,
    ) -> Result<ByteBufB64, BoxError> {
        let (headers, body) = Self::fetch(ctx, url).await?;
        match Self::decode_text(&headers, &body) {
            Some(text) => Ok(ByteBufB64(text.into_bytes())),
            None => Ok(ByteBufB64(body)),
        }
    }

    /// Decodes text content from bytes using the specified encoding.
    /// If the content is text and character encoding is not UTF-8, it will be converted to UTF-8.
    /// The non-UTF-8 content will be base64-url encoded.
    ///
    /// # Arguments
    /// * `headers` - HTTP headers containing the content type
    /// * `data` - Raw byte data to decode
    ///
    /// # Returns
    /// UTF-8 encoded string if successful, None otherwise
    pub fn decode_text(headers: &header::HeaderMap, data: &[u8]) -> Option<String> {
        let content_type = headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<Mime>().ok());
        if let Some(encoding_name) = content_type
            .as_ref()
            .and_then(|mime| mime.get_param("charset").map(|charset| charset.as_str()))
            && let Some(encoding) = Encoding::for_label(encoding_name.as_bytes())
        {
            let (text, _, had_errors) = encoding.decode(data);
            if !had_errors {
                return Some(text.into_owned());
            }
        }
        None
    }
}

impl Tool<BaseCtx> for FetchWebResourcesTool {
    type Args = FetchWebResourcesArgs;
    type Output = String;

    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn definition(&self) -> FunctionDefinition {
        tool_definition::<Self::Args>(self.name(), self.description())
    }

    fn effect(&self, _args: &Json) -> ToolEffect {
        ToolEffect::ReadOnly
    }

    async fn call(
        &self,
        ctx: BaseCtx,
        args: Self::Args,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<Self::Output>, BoxError> {
        let ctx = &ctx;
        let default_budget = self.max_inline_bytes;
        presented_call(ctx, args, |args| async move {
            let format = args
                .format
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "markdown".to_string());
            if !matches!(format.as_str(), "markdown" | "text" | "raw") {
                return Err(format!(
                    "Unsupported fetch format {format:?}; use \"markdown\", \"text\", or \"raw\""
                )
                .into());
            }

            let budget = args
                .max_bytes
                .unwrap_or(default_budget)
                .clamp(1024, MAX_FETCH_INLINE_BYTES);
            let key = (*ctx.caller(), args.url.clone(), format);
            if args.offset > 0
                && let Some(page) = self.pages.get(&key).await
            {
                return Ok(page_output(ctx, &args, &page, budget).0);
            }

            // The URL here is model-controlled, so reject internal/metadata targets
            // before fetching.
            validate_public_url(&args.url).await?;
            let (status, final_url, headers, body) =
                FetchWebResourcesTool::fetch_detailed(ctx, &args.url, true).await?;
            let fetched = extract_response(&args.url, &key.2, status, final_url, &headers, body);
            Ok(self
                .present_response(ctx, &args, key, fetched, budget)
                .await)
        })
        .await
    }
}

impl FetchWebResourcesTool {
    async fn present_response(
        &self,
        ctx: &BaseCtx,
        args: &FetchWebResourcesArgs,
        key: PageKey,
        fetched: Fetched,
        budget: usize,
    ) -> ToolOutput<String> {
        let output = match fetched {
            Fetched::Text(page) => {
                let (output, more) = page_output(ctx, args, &page, budget);
                if more {
                    self.pages.insert(key, Arc::new(page)).await;
                    return output;
                }
                output
            }
            Fetched::Whole(view) => ToolOutput {
                model_output: Some(view.clone()),
                ..ToolOutput::new(view.text)
            },
        };
        // A fresh response with no more pages supersedes any previously cached text.
        self.pages.invalidate(&key).await;
        output
    }
}

/// Turns a response into the text to page through, or into the one view it has.
fn extract_response(
    url: &str,
    format: &str,
    status: StatusCode,
    final_url: String,
    headers: &header::HeaderMap,
    body: Vec<u8>,
) -> Fetched {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.split(';').next().unwrap_or(v).trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
        .or_else(|| infer2::get(&body).map(|k| k.mime_type().to_string()));
    let mime_str = content_type
        .as_deref()
        .unwrap_or("application/octet-stream");
    let total_raw_bytes = body.len();

    // Check if response is an inline-displayable image or audio payload.
    if let Some(media_view) = inline_media_presentation(
        format_fetch_header(url, &final_url, status, mime_str, total_raw_bytes, None),
        mime_str,
        body.clone(),
    ) {
        return Fetched::Whole(media_view);
    }

    // Decode text using charset header or UTF-8 (rejecting NUL-bearing binaries).
    let decoded_text = match FetchWebResourcesTool::decode_text(headers, &body) {
        Some(text) if !text.contains('\0') => Some(text),
        _ => String::from_utf8(body.clone())
            .ok()
            .filter(|text| !text.contains('\0')),
    };

    let Some(raw_text) = decoded_text else {
        let summary = format!(
            "{}\nBinary response ({} bytes, mime: {mime_str}); raw binary bytes are omitted from model output.",
            format_fetch_header(url, &final_url, status, mime_str, total_raw_bytes, None),
            total_raw_bytes
        );
        return Fetched::Whole(ToolPresentation {
            text: summary,
            media: Vec::new(),
        });
    };

    let is_html = matches!(mime_str, "text/html" | "application/xhtml+xml")
        || (content_type.is_none() && looks_like_html(&raw_text));
    let text = if is_html && format != "raw" {
        html::extract_html(&raw_text, format == "markdown")
    } else {
        raw_text
    };
    Fetched::Text(FetchedText {
        status,
        final_url,
        mime: mime_str.to_string(),
        text,
    })
}

/// Cuts the requested page out of `page`, and says whether text follows it.
fn page_output(
    ctx: &BaseCtx,
    args: &FetchWebResourcesArgs,
    page: &FetchedText,
    budget: usize,
) -> (ToolOutput<String>, bool) {
    let text = page.text.as_str();
    let total_bytes = text.len();
    let start = floor_char_boundary(text, args.offset);
    let slice = &text[start..];
    let (chunk, next_offset) = if slice.len() <= budget {
        (slice, None)
    } else {
        let mut end = crate::grapheme_safe_cutoff(slice, budget);
        if end == 0 {
            end = slice.chars().next().map_or(0, char::len_utf8);
        }
        if let Some(nl) = slice[..end].rfind('\n')
            && nl > end / 2
        {
            end = nl + 1;
        }
        (&slice[..end], Some(start + end))
    };

    let header = format_fetch_header(
        &args.url,
        &page.final_url,
        page.status,
        &page.mime,
        total_bytes,
        Some((start, start + chunk.len())),
    );
    let mut presentation_text = if chunk.is_empty() {
        format!("{header}\n(empty)")
    } else {
        format!("{header}\n{chunk}")
    };
    if let Some(next) = next_offset {
        presentation_text.push_str(&format!(
            "\n[response truncated at {next} of {total_bytes} bytes; call fetch_web_resources with offset={next} to continue]"
        ));
        crate::context::record_truncation(ctx, &presentation_text);
    }

    let output = ToolOutput {
        model_output: Some(ToolPresentation {
            text: presentation_text,
            media: Vec::new(),
        }),
        ..ToolOutput::new(chunk.to_string())
    };
    (output, next_offset.is_some())
}

fn looks_like_html(text: &str) -> bool {
    let head = text.trim_start().as_bytes();
    (head.len() >= 14 && head[..14].eq_ignore_ascii_case(b"<!doctype html"))
        || (head.len() >= 5 && head[..5].eq_ignore_ascii_case(b"<html"))
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn format_fetch_header(
    url: &str,
    final_url: &str,
    status: StatusCode,
    mime: &str,
    total_bytes: usize,
    range: Option<(usize, usize)>,
) -> String {
    let mut parts = vec![
        format!("status={}", status.as_u16()),
        format!("type={mime}"),
    ];
    if let Some((start, end)) = range {
        parts.push(format!("bytes={start}-{end}/{total_bytes}"));
    } else {
        parts.push(format!("bytes={total_bytes}"));
    }
    if !final_url.is_empty() && final_url != url {
        parts.push(format!("final_url={final_url}"));
    } else {
        parts.push(format!("url={url}"));
    }
    format!("[{}]", parts.join(" | "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineBuilder;
    use axum::{Router, routing::get};
    use parking_lot::Mutex;
    use std::sync::Arc;
    use tokio::io::{AsyncBufReadExt, BufReader};

    #[derive(Clone, Default)]
    struct ErrorHttp {
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl HttpFeatures for ErrorHttp {
        async fn https_call(
            &self,
            url: &str,
            method: http::Method,
            headers: Option<header::HeaderMap>,
            body: Option<Vec<u8>>,
        ) -> Result<reqwest::Response, BoxError> {
            assert_eq!(method, http::Method::GET);
            assert!(headers.unwrap().contains_key(header::ACCEPT));
            assert!(body.is_none());
            self.calls.lock().push(url.to_string());
            Err("http disabled".into())
        }
    }

    #[derive(Clone)]
    struct ReqwestHttp {
        client: reqwest::Client,
    }

    impl ReqwestHttp {
        fn new() -> Self {
            Self {
                client: reqwest::Client::builder().no_proxy().build().unwrap(),
            }
        }
    }

    impl HttpFeatures for ReqwestHttp {
        async fn https_call(
            &self,
            url: &str,
            method: http::Method,
            headers: Option<header::HeaderMap>,
            body: Option<Vec<u8>>,
        ) -> Result<reqwest::Response, BoxError> {
            let mut request = self.client.request(method, url);
            if let Some(headers) = headers {
                request = request.headers(headers);
            }
            if let Some(body) = body {
                request = request.body(body);
            }
            Ok(request.send().await?)
        }
    }

    async fn spawn_fetch_server() -> String {
        let app = Router::new()
            .route(
                "/latin1",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "text/plain; charset=windows-1252")],
                        vec![0xE9],
                    )
                }),
            )
            .route(
                "/utf8",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "text/plain")],
                        "plain utf8".as_bytes().to_vec(),
                    )
                }),
            )
            .route(
                "/binary",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/octet-stream")],
                        vec![0xFF, 0xFE],
                    )
                }),
            )
            .route(
                "/missing",
                get(|| async { (http::StatusCode::NOT_FOUND, "missing") }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[test]
    fn decode_text_respects_declared_charset_and_ignores_invalid_headers() {
        let mut headers = header::HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "text/plain; charset=windows-1252".parse().unwrap(),
        );
        assert_eq!(
            FetchWebResourcesTool::decode_text(&headers, &[0xE9]).as_deref(),
            Some("é")
        );

        headers.insert(header::CONTENT_TYPE, "text/plain".parse().unwrap());
        assert!(FetchWebResourcesTool::decode_text(&headers, &[0xE9]).is_none());
        headers.insert(
            header::CONTENT_TYPE,
            "text/plain; charset=unknown".parse().unwrap(),
        );
        assert!(FetchWebResourcesTool::decode_text(&headers, b"plain").is_none());
        headers.insert(
            header::CONTENT_TYPE,
            "text/plain; charset=utf-8".parse().unwrap(),
        );
        assert!(FetchWebResourcesTool::decode_text(&headers, &[0xFF]).is_none());
    }

    #[tokio::test]
    async fn validates_ipv6_literals_without_dns() {
        validate_public_url("https://[2606:4700:4700::1111]/")
            .await
            .unwrap();
        let err = validate_public_url("http://[::1]/").await.unwrap_err();
        assert!(err.to_string().contains("non-public address"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fetch_tool_definition_and_http_error_paths_are_stable() {
        let tool = FetchWebResourcesTool::new();
        assert_eq!(tool.name(), FetchWebResourcesTool::NAME);
        assert!(tool.description().contains("Fetch a public URL"));
        let definition = tool.definition();
        assert_eq!(definition.name, FetchWebResourcesTool::NAME);
        assert_eq!(definition.strict, Some(true));
        assert_eq!(definition.parameters["type"], "object");

        let http = ErrorHttp::default();
        assert!(
            FetchWebResourcesTool::fetch(&http, "https://example.test/data")
                .await
                .unwrap_err()
                .to_string()
                .contains("http disabled")
        );
        assert!(
            FetchWebResourcesTool::fetch_as_text(&http, "https://example.test/text")
                .await
                .unwrap_err()
                .to_string()
                .contains("http disabled")
        );
        assert!(
            FetchWebResourcesTool::fetch_as_bytes(&http, "https://example.test/bin")
                .await
                .unwrap_err()
                .to_string()
                .contains("http disabled")
        );
        assert_eq!(
            http.calls.lock().clone(),
            vec![
                "https://example.test/data",
                "https://example.test/text",
                "https://example.test/bin"
            ]
        );

        // A public IP literal passes SSRF validation without DNS and reaches the engine's HTTP
        // client. A local proxy stub observes the attempt so the test never leaves the machine.
        let proxy = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
        let attempt = tokio::spawn(async move {
            let (mut stream, _) = proxy.accept().await.unwrap();
            let mut line = String::new();
            BufReader::new(&mut stream)
                .read_line(&mut line)
                .await
                .unwrap();
            line
        });
        let client = reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(proxy_url).unwrap())
            .build()
            .unwrap();
        let ctx = EngineBuilder::new()
            .with_http_client(client)
            .mock_ctx()
            .base;
        tool.call(
            ctx,
            FetchWebResourcesArgs {
                url: "https://1.1.1.1/data".to_string(),
                ..Default::default()
            },
            Vec::new(),
        )
        .await
        .unwrap_err();
        let request_line = tokio::time::timeout(std::time::Duration::from_secs(5), attempt)
            .await
            .expect("the request never reached the HTTP client")
            .unwrap();
        assert_eq!(request_line.trim_end(), "CONNECT 1.1.1.1:443 HTTP/1.1");

        // Model-controlled fetches to internal/metadata targets are rejected before any request.
        for (url, expected) in [
            ("https://127.0.0.1/data", "access to non-public address"),
            (
                "https://169.254.169.254/latest/meta-data/",
                "access to non-public address",
            ),
            ("https://[::1]/data", "access to non-public address"),
            ("http://10.0.0.1/data", "access to non-public address"),
            ("ftp://example.com/data", "unsupported url scheme"),
        ] {
            let ctx = EngineBuilder::new().mock_ctx().base;
            let err = tool
                .call(
                    ctx,
                    FetchWebResourcesArgs {
                        url: url.to_string(),
                        ..Default::default()
                    },
                    Vec::new(),
                )
                .await
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(expected),
                "expected {url} to fail with {expected:?} before fetch, got: {err}"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fetch_success_paths_decode_text_bytes_and_status_errors() {
        let endpoint = spawn_fetch_server().await;
        let http = ReqwestHttp::new();

        let (headers, body) = FetchWebResourcesTool::fetch(&http, &format!("{endpoint}/utf8"))
            .await
            .unwrap();
        assert_eq!(body, b"plain utf8");
        assert_eq!(
            headers
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("text/plain")
        );

        assert_eq!(
            FetchWebResourcesTool::fetch_as_text(&http, &format!("{endpoint}/latin1"))
                .await
                .unwrap(),
            "é"
        );
        assert_eq!(
            FetchWebResourcesTool::fetch_as_text(&http, &format!("{endpoint}/utf8"))
                .await
                .unwrap(),
            "plain utf8"
        );
        assert_eq!(
            FetchWebResourcesTool::fetch_as_text(&http, &format!("{endpoint}/binary"))
                .await
                .unwrap(),
            ByteBufB64(vec![0xFF, 0xFE]).to_string()
        );

        assert_eq!(
            FetchWebResourcesTool::fetch_as_bytes(&http, &format!("{endpoint}/latin1"))
                .await
                .unwrap()
                .0,
            "é".as_bytes()
        );
        assert_eq!(
            FetchWebResourcesTool::fetch_as_bytes(&http, &format!("{endpoint}/binary"))
                .await
                .unwrap()
                .0,
            vec![0xFF, 0xFE]
        );

        let err = FetchWebResourcesTool::fetch(&http, &format!("{endpoint}/missing"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("404 Not Found"));
    }

    #[test]
    fn fetch_tool_definition_supports_format_offset_and_max_bytes() {
        let tool = FetchWebResourcesTool::new().with_max_inline_bytes(4096);
        let def = tool.definition();
        assert_eq!(def.strict, Some(true));
        let props = def.parameters["properties"].as_object().unwrap();
        assert!(props.contains_key("url"));
        assert!(props.contains_key("format"));
        assert!(props.contains_key("offset"));
        assert!(props.contains_key("max_bytes"));
        assert_eq!(
            props["format"]["enum"],
            serde_json::json!(["markdown", "text", "raw", null])
        );
    }

    fn extract(content_type: Option<&str>, body: &[u8]) -> Fetched {
        let mut headers = header::HeaderMap::new();
        if let Some(content_type) = content_type {
            headers.insert(header::CONTENT_TYPE, content_type.parse().unwrap());
        }
        extract_response(
            "https://example.com/doc",
            "markdown",
            StatusCode::OK,
            "https://example.com/doc".into(),
            &headers,
            body.to_vec(),
        )
    }

    #[test]
    fn responses_become_clean_text_media_or_a_summary() {
        let body = format!(
            "<html><head><title>Doc</title><script>evil()</script></head><body><p>{}</p></body></html>",
            "hello world line\n".repeat(120)
        );
        let args = FetchWebResourcesArgs {
            url: "https://example.com/doc".into(),
            ..Default::default()
        };
        let Fetched::Text(page) = extract(Some("text/html; charset=utf-8"), body.as_bytes()) else {
            panic!("HTML is text");
        };
        let ctx = EngineBuilder::new().mock_ctx().base;
        let (output, more) = page_output(&ctx, &args, &page, 1024);
        assert!(more);
        assert!(!output.output.contains("evil()"));
        assert!(output.output.len() <= 1024);
        assert!(output.model_output.unwrap().text.contains("offset="));

        // PNG response attaches inline media instead of raw base64 text.
        let png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let Fetched::Whole(view) = extract(Some("image/png"), &png) else {
            panic!("an image has no pages");
        };
        assert_eq!(view.media.len(), 1);
        assert_eq!(view.media[0].mime_type, "image/png");
        assert_eq!(view.media[0].data.0, png);

        // Unsupported binary returns metadata summary without base64 prose.
        let Fetched::Whole(view) =
            extract(Some("application/octet-stream"), &[0x00, 0xff, 0xfe, 0x01])
        else {
            panic!("binary has no pages");
        };
        assert!(view.media.is_empty());
        assert!(view.text.contains("Binary response"));

        // Non-ASCII plain text without Content-Type must not panic when sniffing HTML.
        let cjk_body = "这是一个没有Content-Type头的中文纯文本响应内容，长度超过三十二字节。";
        let Fetched::Text(page) = extract(None, cjk_body.as_bytes()) else {
            panic!("UTF-8 is text");
        };
        let (output, more) = page_output(&ctx, &args, &page, 4096);
        assert_eq!(output.output, cjk_body);
        assert!(!more);
    }

    #[tokio::test]
    async fn later_pages_come_from_the_first_response_and_only_for_its_caller() {
        // Loopback is refused, so a page can only come from the kept response.
        let url = "http://127.0.0.1/doc";
        let tool = FetchWebResourcesTool::new().with_max_inline_bytes(1024);
        let ctx = EngineBuilder::new().mock_ctx().base;
        let text = (0..200).map(|n| format!("line {n}\n")).collect::<String>();
        tool.pages
            .insert(
                (*ctx.caller(), url.into(), "markdown".into()),
                Arc::new(FetchedText {
                    status: StatusCode::OK,
                    final_url: url.into(),
                    mime: "text/plain".into(),
                    text: text.clone(),
                }),
            )
            .await;
        let args = |offset, format: Option<&str>| FetchWebResourcesArgs {
            url: url.into(),
            format: format.map(str::to_owned),
            offset,
            max_bytes: None,
        };

        let page = tool
            .call(ctx.clone(), args(1000, None), Vec::new())
            .await
            .unwrap();
        assert!(text[1000..].starts_with(&page.output));

        // The first page, another format and another caller all need a fetch of their own.
        for (offset, format) in [(0, None), (1000, Some("raw"))] {
            let err = tool
                .call(ctx.clone(), args(offset, format), Vec::new())
                .await
                .unwrap_err();
            assert!(err.to_string().contains("non-public"), "{err}");
        }
        let other = (Principal::from_slice(&[7]), url.into(), "markdown".into());
        assert!(tool.pages.get(&other).await.is_none());

        // A refreshed URL can now return a binary download instead of a long text page.
        let key = (*ctx.caller(), url.into(), "markdown".into());
        let binary = extract(Some("application/octet-stream"), &[0, 0xff, 0xfe]);
        tool.present_response(&ctx, &args(0, None), key.clone(), binary, 1024)
            .await;
        assert!(tool.pages.get(&key).await.is_none());
    }
}
