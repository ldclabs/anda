//! Project remote results without sending application metadata or base64 as prose.

use super::McpLimits;
use crate::context::{BaseCtx, shorten_for_model};
use anda_core::{ByteBufB64, Json, ToolMedia, ToolOutput, ToolPresentation};
use std::str::FromStr;

const TRUNCATION_MARKER: &str = "[tool output truncated; full result retained by host]";

/// Lets the model read the rest of a truncated result through `read_output`, when the calling
/// runner offers it.
pub(super) fn offer_full_text(ctx: &BaseCtx, output: &mut ToolOutput<Json>, limits: &McpLimits) {
    let truncated = output
        .model_output
        .as_ref()
        .is_some_and(|view| view.text.ends_with(TRUNCATION_MARKER));
    if truncated {
        output.model_output = Some(present_result(Some(ctx), &output.output, limits));
    }
}

/// Projects a remote result for the model.
pub(super) fn present_result(
    ctx: Option<&BaseCtx>,
    result: &Json,
    limits: &McpLimits,
) -> ToolPresentation {
    let mut view = ToolPresentation::default();
    let mut media_bytes = 0usize;
    let mut parts: Vec<String> = Vec::new();
    let structured = result.get("structured_content").filter(|v| !v.is_null());
    if let Some(value) = structured {
        parts.push(value.to_string());
    }
    for content in result
        .get("content")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
    {
        match content.get("type").and_then(Json::as_str) {
            Some("text") => {
                if let Some(text) = content.get("text").and_then(Json::as_str)
                    && !repeats_structured(text, structured)
                {
                    parts.push(text.to_string());
                }
            }
            Some("image" | "audio") => {
                let mime = content.get("mimeType").and_then(Json::as_str).unwrap_or("");
                let encoded = content.get("data").and_then(Json::as_str).unwrap_or("");
                let remaining = limits.output_media_bytes.saturating_sub(media_bytes);
                let valid_mime = mime.len() <= 128
                    && (matches!(
                        mime,
                        "image/png" | "image/jpeg" | "image/webp" | "image/gif"
                    ) || mime.starts_with("audio/"));
                let decoded = (valid_mime
                    && view.media.len() < limits.output_media_items
                    && encoded.len()
                        <= remaining
                            .saturating_mul(4)
                            .saturating_div(3)
                            .saturating_add(4))
                .then(|| ByteBufB64::from_str(encoded).ok())
                .flatten();
                if let Some(data) =
                    decoded.filter(|data| !data.is_empty() && data.len() <= remaining)
                {
                    media_bytes += data.len();
                    view.media.push(ToolMedia {
                        mime_type: mime.into(),
                        data,
                    });
                } else {
                    parts.push(
                        "[tool media omitted: invalid encoding, type, or media budget exceeded]"
                            .to_string(),
                    );
                }
            }
            Some("resource") => {
                if let Some(resource) = content.get("resource") {
                    if let Some(text) = resource.get("text").and_then(Json::as_str) {
                        parts.push(text.to_string());
                    } else if let Some(uri) = resource.get("uri").and_then(Json::as_str) {
                        parts.push(format!("Resource: {uri}"));
                    }
                }
            }
            Some("resource_link") => {
                if let Some(uri) = content.get("uri").and_then(Json::as_str) {
                    parts.push(format!("Resource: {uri}"));
                }
            }
            _ => parts.push("[unsupported MCP content retained in raw result]".to_string()),
        }
    }

    view.text = shorten_for_model(
        ctx,
        parts.join("\n"),
        limits.output_text_bytes,
        TRUNCATION_MARKER,
    );
    view
}

/// The MCP spec asks servers returning structured content to repeat it as serialized JSON
/// in a text block for older clients. Showing both would spend the text budget twice.
fn repeats_structured(text: &str, structured: Option<&Json>) -> bool {
    structured.is_some_and(|structured| {
        let text = text.trim();
        text.starts_with(['{', '['])
            && serde_json::from_str::<Json>(text).is_ok_and(|value| &value == structured)
    })
}
