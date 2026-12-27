//! Provider raw-history classification and pruning.
//!
//! `CompletionRequest::raw_history` carries provider-native message JSON
//! (OpenAI Chat, OpenAI Responses, Anthropic, and Gemini shapes all differ), so
//! reclaiming context-window budget from it requires recognizing tool-call and
//! tool-output items in each provider's wire format. That knowledge belongs to
//! the model layer: this module is the single home for it, and
//! [`CompletionFeaturesDyn`](crate::model::CompletionFeaturesDyn) exposes it as
//! overridable default methods so a custom provider whose wire format is not
//! covered here can supply its own classification without any change to the
//! completion runner.
//!
//! The implementation here is a conservative union over all built-in provider
//! shapes. Items are rewritten in place rather than round-tripped through
//! [`Message`](anda_core::Message), which would drop or corrupt
//! provider-specific fields such as reasoning signatures.

use anda_core::Json;
use serde_json::json;

/// Removes unanswered tool-call requests from `raw_history[start..]`.
///
/// Used after an interrupt (steering, discard, stop) so the next request does
/// not inherit a tool-call requirement the provider would reject as unanswered.
/// Visible text and reasoning stay untouched, except reasoning tied to a pruned
/// call (an OpenAI Responses `reasoning` item, Anthropic thinking in the same
/// message); wrapper items left without meaningful content are removed entirely.
pub(crate) fn prune_unanswered_tool_calls(raw_history: &mut Vec<Json>, start: usize) {
    if start >= raw_history.len() {
        return;
    }

    let tail: Vec<Json> = raw_history.drain(start..).collect();
    raw_history.extend(prune_items(tail, is_tool_call_item));
}

/// Removes completed tool interactions (calls and results) from provider raw history.
pub(crate) fn prune_tool_interactions(raw_history: &mut Vec<Json>) {
    let items = std::mem::take(raw_history);
    *raw_history = prune_items(items, |value| {
        is_tool_call_item(value) || is_tool_output_item(value)
    });
}

/// Replaces inline media payloads in provider raw history with a short text note.
///
/// Inline media is anything that carries its bytes in the request: base64 or text sources,
/// `data:` URLs, and audio or file data fields. Media referenced by a remote URL or a provider
/// file id is kept, and so are messages the model wrote: media it generated is its answer, not
/// an attachment, and Gemini signs it. The note takes the text shape of the provider the item
/// belongs to, so the surrounding message keeps valid, non-empty content.
pub(crate) fn prune_inline_media(raw_history: &mut [Json]) {
    for item in raw_history {
        if !matches!(
            item.get("role").and_then(Json::as_str),
            Some("assistant" | "model")
        ) {
            replace_inline_media(item, false);
        }
    }
}

/// Counts non-assistant inline media payloads in provider raw history using the
/// same matching rules as [`prune_inline_media`].
pub(crate) fn count_inline_media(raw_history: &[Json]) -> usize {
    let mut count = 0usize;
    for item in raw_history {
        if !matches!(
            item.get("role").and_then(Json::as_str),
            Some("assistant" | "model")
        ) {
            count_inline_media_value(item, false, &mut count);
        }
    }
    count
}

/// Replaces up to `max_evict` oldest non-assistant inline media payloads in
/// provider raw history with provider-valid text notes. Returns how many items
/// were replaced.
pub(crate) fn prune_oldest_inline_media(raw_history: &mut [Json], max_evict: usize) -> usize {
    if max_evict == 0 {
        return 0;
    }
    let mut remaining = max_evict;
    for item in raw_history {
        if remaining == 0 {
            break;
        }
        if !matches!(
            item.get("role").and_then(Json::as_str),
            Some("assistant" | "model")
        ) {
            replace_inline_media_limited(item, false, &mut remaining);
        }
    }
    max_evict - remaining
}

fn count_inline_media_value(value: &Json, responses: bool, count: &mut usize) {
    match value {
        Json::Array(items) => {
            let responses = responses || items.iter().any(is_responses_content_item);
            for item in items {
                if inline_media_note(item, responses).is_some() {
                    *count += 1;
                } else {
                    count_inline_media_value(item, responses, count);
                }
            }
        }
        Json::Object(map) => {
            let responses = responses
                || matches!(
                    map.get("type").and_then(Json::as_str),
                    Some("message" | "function_call_output")
                );
            for (key, value) in map {
                if matches!(key.as_str(), "functionResponse" | "function_response") {
                    count_function_response_media(value, count);
                    // Traverse non-`parts` fields only, avoiding double-counting `parts`.
                    if let Some(obj) = value.as_object() {
                        for (k, v) in obj {
                            if k != "parts" {
                                count_inline_media_value(v, responses, count);
                            }
                        }
                    }
                } else {
                    count_inline_media_value(value, responses, count);
                }
            }
        }
        _ => {}
    }
}

fn count_function_response_media(response: &Json, count: &mut usize) {
    let Some(parts) = response.get("parts").and_then(Json::as_array) else {
        return;
    };
    for part in parts {
        if inline_media_note(part, false).is_some() {
            *count += 1;
        }
    }
}

fn replace_inline_media_limited(value: &mut Json, responses: bool, remaining: &mut usize) {
    if *remaining == 0 {
        return;
    }
    match value {
        Json::Array(items) => {
            let responses = responses || items.iter().any(is_responses_content_item);
            for item in items {
                if *remaining == 0 {
                    break;
                }
                match inline_media_note(item, responses) {
                    Some(note) => {
                        *item = note;
                        *remaining -= 1;
                    }
                    None => replace_inline_media_limited(item, responses, remaining),
                }
            }
        }
        Json::Object(map) => {
            let responses = responses
                || matches!(
                    map.get("type").and_then(Json::as_str),
                    Some("message" | "function_call_output")
                );
            for (key, value) in map.iter_mut() {
                if *remaining == 0 {
                    break;
                }
                if matches!(key.as_str(), "functionResponse" | "function_response") {
                    drop_function_response_media_limited(value, remaining);
                    if let Some(obj) = value.as_object_mut() {
                        for (k, v) in obj.iter_mut() {
                            if *remaining == 0 {
                                break;
                            }
                            if k != "parts" {
                                replace_inline_media_limited(v, responses, remaining);
                            }
                        }
                    }
                } else {
                    replace_inline_media_limited(value, responses, remaining);
                }
            }
        }
        _ => {}
    }
}

fn drop_function_response_media_limited(response: &mut Json, remaining: &mut usize) {
    let Some(response) = response.as_object_mut() else {
        return;
    };
    let Some(Json::Array(parts)) = response.get_mut("parts") else {
        return;
    };
    let mut notes = String::new();
    parts.retain(|part| {
        if *remaining == 0 {
            return true;
        }
        match inline_media_note(part, false) {
            Some(note) => {
                *remaining -= 1;
                notes.push('\n');
                notes.push_str(note.get("text").and_then(Json::as_str).unwrap_or_default());
                false
            }
            None => true,
        }
    });
    if parts.is_empty() {
        response.remove("parts");
    }
    if !notes.is_empty()
        && let Some(Json::Object(result)) = response.get_mut("response")
    {
        let key = if result.contains_key("output") {
            "output"
        } else {
            "error"
        };
        if let Some(Json::String(text)) = result.get_mut(key) {
            text.push_str(&notes);
        }
    }
}

fn replace_inline_media(value: &mut Json, responses: bool) {
    match value {
        Json::Array(items) => {
            // OpenAI Chat and Responses share the `input_audio` shape but not their text shape;
            // a Responses item among the siblings settles which one this array uses.
            let responses = responses || items.iter().any(is_responses_content_item);
            for item in items {
                match inline_media_note(item, responses) {
                    Some(note) => *item = note,
                    None => replace_inline_media(item, responses),
                }
            }
        }
        Json::Object(map) => {
            let responses = responses
                || matches!(
                    map.get("type").and_then(Json::as_str),
                    Some("message" | "function_call_output")
                );
            for (key, value) in map.iter_mut() {
                if matches!(key.as_str(), "functionResponse" | "function_response") {
                    drop_function_response_media(value);
                }
                replace_inline_media(value, responses);
            }
        }
        _ => {}
    }
}

/// Gemini `FunctionResponsePart`s accept media only, so a text note in their place would be
/// rejected: inline media leaves `parts`, and its note joins the response text instead.
fn drop_function_response_media(response: &mut Json) {
    let Some(response) = response.as_object_mut() else {
        return;
    };
    let Some(Json::Array(parts)) = response.get_mut("parts") else {
        return;
    };
    let mut notes = String::new();
    parts.retain(|part| match inline_media_note(part, false) {
        Some(note) => {
            notes.push('\n');
            notes.push_str(note.get("text").and_then(Json::as_str).unwrap_or_default());
            false
        }
        None => true,
    });
    if parts.is_empty() {
        response.remove("parts");
    }
    // The adapter sends a tool's presentation text as the `output` (or `error`) string.
    if let Some(Json::Object(result)) = response.get_mut("response") {
        let key = if result.contains_key("output") {
            "output"
        } else {
            "error"
        };
        if let Some(Json::String(text)) = result.get_mut(key) {
            text.push_str(&notes);
        }
    }
}

fn is_responses_content_item(value: &Json) -> bool {
    matches!(
        value.get("type").and_then(Json::as_str),
        Some("input_text" | "input_image" | "input_file" | "output_text" | "refusal")
    )
}

/// Returns the replacement for `item` when it is an inline media block.
fn inline_media_note(item: &Json, responses: bool) -> Option<Json> {
    let map = item.as_object()?;

    // Gemini parts carry no `type`; the payload sits under `inlineData`, or under `fileData`
    // as a `data:` URI. (A Responses `input_file` has a string `file_data` instead.)
    if let Some(data) = map.get("inlineData").or_else(|| map.get("inline_data")) {
        let mime = str_at(data.get("mimeType").or_else(|| data.get("mime_type")));
        return Some(json!({ "text": inline_media_text(mime) }));
    }
    if let Some(data) = map
        .get("fileData")
        .or_else(|| map.get("file_data"))
        .filter(|data| data.is_object())
    {
        let uri = str_at(data.get("fileUri").or_else(|| data.get("file_uri")))?;
        return Some(json!({ "text": inline_media_text(Some(&data_url_mime(uri)?)) }));
    }

    let kind = str_at(map.get("type"))?;
    let mime = match kind {
        // Anthropic image and document blocks.
        "image" | "document" => {
            let source = map.get("source")?;
            match str_at(source.get("type"))? {
                "base64" | "text" => str_at(source.get("media_type")).map(str::to_string),
                "url" => Some(data_url_mime(str_at(source.get("url"))?)?),
                _ => return None,
            }
        }
        // OpenAI Chat Completions.
        "image_url" | "video_url" => Some(data_url_mime(str_at(map.get(kind)?.get("url"))?)?),
        "file" => Some(data_url_mime(str_at(map.get("file")?.get("file_data"))?)?),
        // OpenAI Responses (and Chat Completions for `input_audio`).
        "input_image" => Some(data_url_mime(str_at(map.get("image_url"))?)?),
        // The adapter sends a `data:` `FileData` as `file_url`.
        "input_file" => Some(
            ["file_data", "file_url"]
                .into_iter()
                .find_map(|key| data_url_mime(str_at(map.get(key))?))?,
        ),
        "input_audio" => {
            let audio = map.get("input_audio")?;
            str_at(audio.get("data"))?;
            str_at(audio.get("format")).map(|format| format!("audio/{format}"))
        }
        _ => return None,
    };

    let text_kind = match kind {
        "input_image" | "input_file" => "input_text",
        "input_audio" if responses => "input_text",
        _ => "text",
    };
    Some(json!({ "type": text_kind, "text": inline_media_text(mime.as_deref()) }))
}

fn str_at(value: Option<&Json>) -> Option<&str> {
    value.and_then(Json::as_str)
}

/// Returns the MIME type of a `data:` URL, or `None` for any other URL.
fn data_url_mime(url: &str) -> Option<String> {
    let header = url.strip_prefix("data:")?;
    let mime = header
        .split([';', ','])
        .next()
        .filter(|mime| !mime.is_empty())
        .unwrap_or("application/octet-stream");
    Some(mime.to_string())
}

pub(crate) fn inline_media_text(mime: Option<&str>) -> String {
    format!("[inline {} data omitted]", mime.unwrap_or("media"))
}

const STALE_TOOL_OUTPUT_MARKER_PREFIX: &str = "[earlier tool output omitted to save context";

/// Receives the text of an output about to be folded and may return a note on reading it back.
pub(crate) type RetainOutput<'a> = &'a mut dyn FnMut(String) -> Option<String>;

fn stale_tool_output_placeholder(original_bytes: usize, note: Option<String>) -> String {
    let note = note.map(|note| format!("; {note}")).unwrap_or_default();
    format!("{STALE_TOOL_OUTPUT_MARKER_PREFIX}; original size: {original_bytes} bytes{note}]")
}

/// Preserve ordinary JSON, even when the tool returns fields named `text`, `type` or `output`.
fn tool_payload_text(payload: &Json) -> String {
    if let Some(view) = anda_core::ToolPresentation::from_output(payload) {
        return view.text;
    }
    match payload {
        Json::String(text) => text.clone(),
        _ => payload.to_string(),
    }
}

/// Counts tool-output entries in provider raw history using the same rules as
/// [`prune_stale_tool_outputs`].
fn count_tool_outputs(raw_history: &[Json]) -> usize {
    raw_history.iter().map(count_tool_output_slots).sum()
}

/// Folds oversized tool-output payloads older than the most recent `keep_recent` tool outputs in
/// provider raw history into compact placeholders.
///
/// Covers all four built-in provider wire formats (OpenAI Chat Completions, OpenAI Responses,
/// Anthropic Messages, and Gemini Contents) while preserving every tool-call / tool-result ID
/// pairing, `is_error` flag, and assistant/model reasoning item untouched. Returns the number
/// of tool outputs folded.
pub(crate) fn prune_stale_tool_outputs(
    raw_history: &mut [Json],
    keep_recent: usize,
    min_bytes: usize,
    retain: RetainOutput,
) -> usize {
    if raw_history.is_empty() || min_bytes == 0 {
        return 0;
    }
    let total = count_tool_outputs(raw_history);
    let fold_count = total.saturating_sub(keep_recent);
    if fold_count == 0 {
        return 0;
    }

    let mut seen = 0usize;
    let mut folded = 0usize;
    for item in raw_history {
        if seen >= fold_count {
            break;
        }
        fold_stale_tool_output_item(item, fold_count, min_bytes, &mut seen, &mut folded, retain);
    }
    folded
}

fn json_payload_len(value: &Json) -> usize {
    match value {
        Json::String(s) => s.len(),
        _ => serde_json::to_vec(value).map_or(0, |v| v.len()),
    }
}

fn is_already_folded_text(value: &Json) -> bool {
    value
        .as_str()
        .is_some_and(|s| s.starts_with(STALE_TOOL_OUTPUT_MARKER_PREFIX))
}

/// Replaces the payload only, leaving provider-specific pairing and status fields intact.
pub(crate) fn fold_tool_payload(
    payload: &mut Json,
    min_bytes: usize,
    retain: RetainOutput,
) -> bool {
    fold_payload(payload, min_bytes, retain, tool_payload_text)
}

/// Only OpenAI and Anthropic wire payloads use arrays of text and media blocks.
fn fold_provider_content(payload: &mut Json, min_bytes: usize, retain: RetainOutput) -> bool {
    fold_payload(payload, min_bytes, retain, |value| match value {
        Json::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Json::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => tool_payload_text(value),
    })
}

fn fold_payload(
    payload: &mut Json,
    min_bytes: usize,
    retain: RetainOutput,
    text: fn(&Json) -> String,
) -> bool {
    let bytes = json_payload_len(payload);
    if bytes < min_bytes || is_already_folded_text(payload) {
        return false;
    }
    let note = retain(text(payload));
    *payload = Json::String(stale_tool_output_placeholder(bytes, note));
    true
}

fn count_tool_output_slots(item: &Json) -> usize {
    let Some(map) = item.as_object() else {
        return 0;
    };
    let role = map.get("role").and_then(Json::as_str);
    if matches!(role, Some("assistant" | "model")) {
        return 0;
    }
    // OpenAI Chat Completions tool message.
    if role == Some("tool") {
        return 1;
    }
    // OpenAI Responses top-level tool output item.
    if matches!(
        map.get("type").and_then(Json::as_str),
        Some(
            "function_call_output"
                | "custom_tool_call_output"
                | "local_shell_call_output"
                | "shell_call_output"
                | "apply_patch_call_output"
                | "tool_result"
        )
    ) {
        return 1;
    }
    let mut count = 0usize;
    // Anthropic Messages: user message containing `tool_result` blocks.
    if let Some(Json::Array(blocks)) = map.get("content") {
        count += blocks
            .iter()
            .filter(|block| block.get("type").and_then(Json::as_str) == Some("tool_result"))
            .count();
    }
    // Gemini Contents: user/function content containing `functionResponse` parts.
    if let Some(Json::Array(parts)) = map.get("parts") {
        count += parts
            .iter()
            .filter(|part| {
                part.get("functionResponse").is_some() || part.get("function_response").is_some()
            })
            .count();
    }
    count
}

fn fold_stale_tool_output_item(
    item: &mut Json,
    fold_limit: usize,
    min_bytes: usize,
    seen: &mut usize,
    folded: &mut usize,
    retain: RetainOutput,
) {
    let Some(map) = item.as_object_mut() else {
        return;
    };
    let role = map.get("role").and_then(Json::as_str);
    if matches!(role, Some("assistant" | "model")) {
        return;
    }

    // 1. OpenAI Chat Completions (`role: "tool"`).
    if role == Some("tool") {
        if *seen < fold_limit {
            *seen += 1;
            if let Some(content) = map.get_mut("content") {
                *folded += usize::from(fold_provider_content(content, min_bytes, retain));
            }
        }
        return;
    }

    // 2. OpenAI Responses top-level tool output items (and standalone Anthropic tool_result).
    match map.get("type").and_then(Json::as_str) {
        Some("shell_call_output") => {
            // Responses requires an array of per-command outcomes even after pruning.
            *seen += 1;
            let mut changed = false;
            if let Some(Json::Array(commands)) = map.get_mut("output") {
                for command in commands {
                    for stream in ["stdout", "stderr"] {
                        if let Some(text) = command.get_mut(stream) {
                            changed |= fold_tool_payload(text, min_bytes, retain);
                        }
                    }
                }
            }
            *folded += usize::from(changed);
            return;
        }
        Some(
            "function_call_output"
            | "custom_tool_call_output"
            | "local_shell_call_output"
            | "apply_patch_call_output",
        ) => {
            if *seen < fold_limit {
                *seen += 1;
                if let Some(output) = map.get_mut("output") {
                    *folded += usize::from(fold_provider_content(output, min_bytes, retain));
                }
            }
            return;
        }
        Some("tool_result") => {
            if *seen < fold_limit {
                *seen += 1;
                if let Some(content) = map.get_mut("content") {
                    *folded += usize::from(fold_provider_content(content, min_bytes, retain));
                }
            }
            return;
        }
        _ => {}
    }

    // 3. Anthropic Messages (`role: "user"`, `content: [ { "type": "tool_result", ... } ]`).
    if let Some(Json::Array(blocks)) = map.get_mut("content") {
        for block in blocks {
            if *seen >= fold_limit {
                break;
            }
            if let Some(block_map) = block.as_object_mut()
                && block_map.get("type").and_then(Json::as_str) == Some("tool_result")
            {
                *seen += 1;
                if let Some(content) = block_map.get_mut("content") {
                    *folded += usize::from(fold_provider_content(content, min_bytes, retain));
                }
            }
        }
    }

    // 4. Gemini Contents (`parts: [ { "functionResponse": { "name": ..., "response": ... } } ]`).
    if let Some(Json::Array(parts)) = map.get_mut("parts") {
        for part in parts {
            if *seen >= fold_limit {
                break;
            }
            let Some(part_map) = part.as_object_mut() else {
                continue;
            };
            let func_resp = if part_map.contains_key("functionResponse") {
                part_map.get_mut("functionResponse")
            } else {
                part_map.get_mut("function_response")
            };
            if let Some(Json::Object(resp_map)) = func_resp {
                *seen += 1;
                let response_bytes = resp_map.get("response").map_or(0, json_payload_len);
                let parts_bytes = resp_map.get("parts").map_or(0, json_payload_len);
                let total_bytes = response_bytes.saturating_add(parts_bytes);
                let already_folded = resp_map
                    .get("response")
                    .and_then(Json::as_object)
                    .is_some_and(|obj| {
                        obj.get("output")
                            .or_else(|| obj.get("error"))
                            .is_some_and(is_already_folded_text)
                    });
                if total_bytes >= min_bytes && !already_folded {
                    let key = resp_map
                        .get("response")
                        .and_then(Json::as_object)
                        .map(|obj| {
                            if obj.contains_key("error") && !obj.contains_key("output") {
                                "error"
                            } else {
                                "output"
                            }
                        })
                        .unwrap_or("output");
                    let note = resp_map
                        .get("response")
                        .map(|response| match response {
                            Json::Object(obj) if obj.len() == 1 => obj.get(key).unwrap_or(response),
                            _ => response,
                        })
                        .and_then(|response| retain(tool_payload_text(response)));
                    resp_map.remove("parts");
                    resp_map.insert(
                        "response".to_string(),
                        json!({ key: stale_tool_output_placeholder(total_bytes, note) }),
                    );
                    *folded += 1;
                }
            }
        }
    }
}

/// Drops every item `is_pruned` classifies, recursing into wrapper items so a
/// wrapper keeps its non-tool context and disappears only once nothing
/// meaningful is left.
///
/// Walks backwards so an OpenAI Responses `reasoning` item can see whether the item it
/// must immediately precede survived; the API rejects a reasoning item whose required
/// following item is missing, so orphaned reasoning follows its pruned sibling out.
fn prune_items(items: Vec<Json>, is_pruned: impl Fn(&Json) -> bool + Copy) -> Vec<Json> {
    let mut retained: Vec<Json> = Vec::with_capacity(items.len());
    let mut next_kept = true;
    for value in items.into_iter().rev() {
        if !next_kept && value.get("type").and_then(|v| v.as_str()) == Some("reasoning") {
            continue;
        }
        match prune_item(value, is_pruned) {
            Some(value) => {
                retained.push(value);
                next_kept = true;
            }
            None => next_kept = false,
        }
    }
    retained.reverse();
    retained
}

fn prune_item(mut value: Json, is_pruned: impl Fn(&Json) -> bool + Copy) -> Option<Json> {
    if is_pruned(&value) {
        return None;
    }

    prune_nested(&mut value, is_pruned);
    if item_has_context(&value) {
        Some(value)
    } else {
        None
    }
}

fn prune_nested(value: &mut Json, is_pruned: impl Fn(&Json) -> bool + Copy) {
    match value {
        Json::Array(items) => {
            let len = items.len();
            items.retain(|item| !is_pruned(item));
            // Anthropic accepts thinking blocks only as they were in the response that
            // produced them, and a message that lost a tool call is no longer that response.
            // A leftover thinking-only message also merges into the next assistant message
            // once the tool results between them are gone, and the API rejects the merged
            // message ("`thinking` or `redacted_thinking` blocks in the latest assistant
            // message cannot be modified"). Thinking is optional in request input, so it
            // follows the pruned call out.
            if items.len() < len {
                items.retain(|item| {
                    !matches!(
                        item.get("type").and_then(Json::as_str),
                        Some("thinking" | "redacted_thinking")
                    )
                });
            }
            let retained: Vec<Json> = items
                .drain(..)
                .filter_map(|item| prune_item(item, is_pruned))
                .collect();
            *items = retained;
        }
        Json::Object(map) => {
            // OpenAI Chat Completions keeps tool calls as fields on an assistant message.
            // Remove the unanswered calls, but keep any text/reasoning fields on the same
            // message. Provider raw history may also wrap output items under arbitrary fields,
            // so recurse through every remaining value instead of only common content arrays.
            map.remove("tool_calls");
            map.remove("function_call");
            map.remove("functionCall");

            for value in map.values_mut() {
                prune_nested(value, is_pruned);
            }
        }
        _ => {}
    }
}

fn is_tool_call_item(value: &Json) -> bool {
    let Some(map) = value.as_object() else {
        return false;
    };

    if matches!(
        map.get("type").and_then(|v| v.as_str()),
        Some(
            "function_call"
                | "custom_tool_call"
                | "computer_call"
                | "tool_search_call"
                | "local_shell_call"
                | "shell_call"
                | "apply_patch_call"
                | "mcp_approval_request"
                | "tool_call"
                | "tool_use"
                | "ToolCall"
                | "toolCall"
        )
    ) {
        return true;
    }

    // Gemini function-call parts do not use a `type` field. Treat only the part itself as a
    // tool call; wrapper objects that also carry text or metadata should be pruned recursively
    // so their non-tool context survives.
    map.contains_key("functionCall")
        && map.keys().all(|key| {
            matches!(
                key.as_str(),
                "functionCall" | "thought" | "thoughtSignature"
            )
        })
}

fn is_tool_output_item(value: &Json) -> bool {
    let Some(map) = value.as_object() else {
        return false;
    };

    // OpenAI Chat Completions carries tool results as whole messages with the "tool" role.
    if map.get("role").and_then(|v| v.as_str()) == Some("tool") {
        return true;
    }

    if matches!(
        map.get("type").and_then(|v| v.as_str()),
        Some(
            "function_call_output"
                | "custom_tool_call_output"
                | "computer_call_output"
                | "local_shell_call_output"
                | "shell_call_output"
                | "apply_patch_call_output"
                | "mcp_approval_response"
                | "tool_result"
                | "tool_output"
                | "ToolOutput"
                | "toolOutput"
        )
    ) {
        return true;
    }

    // Gemini function-response parts do not use a `type` field; mirror the
    // `is_tool_call_item` handling for `functionCall` parts.
    map.contains_key("functionResponse")
        && map.keys().all(|key| {
            matches!(
                key.as_str(),
                "functionResponse" | "thought" | "thoughtSignature"
            )
        })
}

fn item_has_context(value: &Json) -> bool {
    match value {
        Json::Null => false,
        Json::Bool(_) | Json::Number(_) => true,
        Json::String(text) => !text.is_empty(),
        Json::Array(items) => items.iter().any(item_has_context),
        // An Anthropic-compatible `tool_addition` block names its tool only, yet the tool
        // stays deferred and unusable without it.
        Json::Object(map) if map.get("type").and_then(Json::as_str) == Some("tool_addition") => {
            true
        }
        Json::Object(map) => map.iter().any(|(key, value)| {
            !matches!(
                key.as_str(),
                "role" | "type" | "name" | "id" | "status" | "phase" | "timestamp"
            ) && item_has_context(value)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prunes_contextless_raw_history_items() {
        let mut raw_history = vec![
            json!(null),
            json!(""),
            json!({"role": "assistant", "id": "meta-only", "status": "ok"}),
            json!({"role": "assistant", "content": []}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                    {"text": "kept text"}
                ],
                "tool_calls": [{"id": "call_1"}],
                "function_call": {"name": "lookup"}
            }),
            json!({"type": "function_call", "call_id": "call_1"}),
            json!(42),
        ];

        prune_unanswered_tool_calls(&mut raw_history, 0);

        assert_eq!(raw_history.len(), 2);
        assert_eq!(raw_history[0]["content"], json!([{"text": "kept text"}]));
        assert!(raw_history[0].get("tool_calls").is_none());
        assert!(raw_history[0].get("function_call").is_none());
        assert_eq!(raw_history[1], json!(42));
    }

    #[test]
    fn prunes_deeply_nested_raw_tool_calls() {
        let sentinel = json!({"role": "user", "content": "prior"});
        let mut raw_history = vec![
            sentinel.clone(),
            json!({
                "role": "assistant",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "kept nested text"}
                        ]
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_nested_function",
                        "name": "lookup",
                        "arguments": "{}"
                    },
                    {
                        "type": "local_shell_call",
                        "id": "lsh_1",
                        "action": {"type": "exec", "command": ["pwd"]},
                        "call_id": "call_nested_shell",
                        "status": "completed"
                    },
                    {
                        "type": "apply_patch_call",
                        "id": "ap_1",
                        "call_id": "call_nested_patch",
                        "operation": {"type": "update", "path": "src/lib.rs", "diff": "@@"},
                        "status": "completed"
                    }
                ],
                "metadata": {
                    "items": [
                        {
                            "type": "custom_tool_call",
                            "call_id": "call_nested_custom",
                            "input": "select 1",
                            "name": "sql"
                        },
                        {"note": "keep nested metadata"}
                    ]
                },
                "tool_calls": [{"id": "call_nested_chat"}],
                "function_call": {"name": "legacy"},
                "functionCall": {"name": "gemini"}
            }),
        ];

        prune_unanswered_tool_calls(&mut raw_history, 1);

        assert_eq!(raw_history.len(), 2);
        assert_eq!(raw_history[0], sentinel);
        let pruned = serde_json::to_string(&raw_history[1]).unwrap();
        assert!(pruned.contains("kept nested text"));
        assert!(pruned.contains("keep nested metadata"));
        assert!(!pruned.contains("call_nested"));
        assert!(raw_history[1].get("tool_calls").is_none());
        assert!(raw_history[1].get("function_call").is_none());
        assert!(raw_history[1].get("functionCall").is_none());
    }

    #[test]
    fn prunes_completed_tool_interactions_from_raw_history() {
        let mut raw_history = vec![
            // OpenAI Chat Completions shapes.
            json!({"role": "user", "content": "question"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "chat tool result"}),
            // OpenAI Responses shapes: orphaned reasoning must follow its pruned call out.
            json!({"type": "reasoning", "id": "rs_orphan", "encrypted_content": "opaque"}),
            json!({"type": "function_call", "call_id": "call_2", "name": "lookup", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "call_2", "output": "ok"}),
            // Anthropic shapes: thinking leaves with the pruned call, the text stays.
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "tool round thinking", "signature": "sig"},
                    {"type": "text", "text": "anthropic text"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}
                ]
            }),
            json!({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "anthropic result"}
                ]
            }),
            // Gemini shapes.
            json!({
                "role": "model",
                "parts": [
                    {"text": "gemini text"},
                    {"functionCall": {"name": "lookup", "args": {}}}
                ]
            }),
            json!({
                "role": "user",
                "parts": [{"functionResponse": {"name": "lookup", "response": {"ok": true}}}]
            }),
            // Reasoning followed by a surviving item stays.
            json!({"type": "reasoning", "id": "rs_kept", "encrypted_content": "opaque"}),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "final answer"}]
            }),
        ];

        prune_tool_interactions(&mut raw_history);

        let pruned = serde_json::to_string(&raw_history).unwrap();
        assert_eq!(raw_history.len(), 5);
        assert_eq!(raw_history[0]["content"], json!("question"));
        assert!(!pruned.contains("tool round thinking"));
        assert!(pruned.contains("anthropic text"));
        assert!(pruned.contains("gemini text"));
        assert!(pruned.contains("rs_kept"));
        assert!(pruned.contains("final answer"));
        assert!(!pruned.contains("call_1"));
        assert!(!pruned.contains("call_2"));
        assert!(!pruned.contains("rs_orphan"));
        assert!(!pruned.contains("toolu_1"));
        assert!(!pruned.contains("chat tool result"));
        assert!(!pruned.contains("anthropic result"));
        assert!(!pruned.contains("functionCall"));
        assert!(!pruned.contains("functionResponse"));
    }

    #[test]
    fn pruned_anthropic_tool_rounds_leave_no_thinking_behind() {
        // A Claude turn with two tool rounds. Pruning the calls and results used to keep each
        // round's signed thinking, so the API merged the leftover thinking-only messages into
        // the final answer and rejected the next request with "`thinking` or
        // `redacted_thinking` blocks in the latest assistant message cannot be modified".
        let question = json!({"role": "user", "content": [{"type": "text", "text": "question"}]});
        let answer = json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig_answer"},
                {"type": "text", "text": "final answer"}
            ]
        });
        let mut raw_history = vec![
            question.clone(),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig_1"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                    {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {}}
                ]
            }),
            json!({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "one"},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "two"}
                ]
            }),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "cipher"},
                    {"type": "tool_use", "id": "toolu_3", "name": "lookup", "input": {}}
                ]
            }),
            json!({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_3", "content": "three"}]
            }),
            answer.clone(),
        ];

        prune_tool_interactions(&mut raw_history);

        // The final answer was never modified, so its thinking stays valid and is kept.
        assert_eq!(raw_history, vec![question, answer]);
    }

    #[test]
    fn prunes_only_unanswered_raw_tool_call_items() {
        let sentinel = json!({"role": "user", "content": "prior"});
        let mut raw_history = vec![
            sentinel.clone(),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "plan", "signature": "sig"},
                    {"type": "text", "text": "anthropic text"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}
                ]
            }),
            json!({
                "role": "model",
                "parts": [
                    {"text": "gemini text"},
                    {"functionCall": {"name": "lookup", "args": {}}}
                ]
            }),
            json!({"type": "function_call", "call_id": "call_1"}),
            json!({"type": "custom_tool_call", "call_id": "call_2"}),
        ];

        prune_unanswered_tool_calls(&mut raw_history, 1);

        assert_eq!(raw_history.len(), 3);
        assert_eq!(raw_history[0], sentinel);
        assert_eq!(raw_history[1]["content"].as_array().unwrap().len(), 1);
        assert_eq!(raw_history[1]["content"][0]["text"], "anthropic text");
        assert_eq!(raw_history[2]["parts"].as_array().unwrap().len(), 1);
        assert_eq!(raw_history[2]["parts"][0]["text"], "gemini text");
    }

    #[test]
    fn prunes_reasoning_orphaned_by_an_unanswered_tool_call() {
        // OpenAI Responses emits `[reasoning, function_call]` for a tool turn; dropping the
        // unanswered call must take its reasoning sibling with it, or the next request is
        // rejected for a reasoning item without its required following item.
        let sentinel = json!({"role": "user", "content": "prior"});
        let mut raw_history = vec![
            sentinel.clone(),
            json!({"type": "reasoning", "id": "rs_kept", "encrypted_content": "opaque"}),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "planning"}]
            }),
            json!({"type": "reasoning", "id": "rs_orphan", "encrypted_content": "opaque"}),
            json!({"type": "function_call", "call_id": "call_1", "name": "lookup"}),
        ];

        prune_unanswered_tool_calls(&mut raw_history, 1);

        let pruned = serde_json::to_string(&raw_history).unwrap();
        assert_eq!(raw_history.len(), 3);
        assert_eq!(raw_history[0], sentinel);
        assert!(pruned.contains("rs_kept"));
        assert!(pruned.contains("planning"));
        assert!(!pruned.contains("rs_orphan"));
        assert!(!pruned.contains("call_1"));
    }

    #[test]
    fn replaces_inline_media_in_every_provider_shape() {
        let note = |mime: &str| format!("[inline {mime} data omitted]");
        let mut raw_history = vec![
            // Anthropic: base64 image, text document, and an image inside a tool result.
            json!({"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "body"}},
                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "image", "source": {"type": "url", "url": "data:image/jpeg;base64,BBBB"}}
                ]}
            ]}),
            // OpenAI Chat Completions.
            json!({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/webp;base64,CCCC"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
                {"type": "input_audio", "input_audio": {"data": "DDDD", "format": "wav"}},
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,EEEE", "filename": "a.pdf"}}
            ]}),
            // OpenAI Responses: `input_audio` takes the Responses text shape here.
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": "data:image/gif;base64,FFFF", "detail": "auto"},
                {"type": "input_image", "file_id": "file_1", "detail": "auto"},
                {"type": "input_file", "file_data": "data:text/csv;base64,GGGG"},
                {"type": "input_audio", "input_audio": {"data": "HHHH", "format": "mp3"}}
            ]}),
            // Gemini.
            json!({"role": "user", "parts": [
                {"inlineData": {"mimeType": "video/mp4", "data": "IIII"}},
                {"fileData": {"fileUri": "gs://bucket/v.mp4", "mimeType": "video/mp4"}},
                {"text": "kept"}
            ]}),
        ];

        prune_inline_media(&mut raw_history);

        assert_eq!(
            raw_history[0]["content"],
            json!([
                {"type": "text", "text": "look"},
                {"type": "text", "text": note("image/png")},
                {"type": "text", "text": note("text/plain")},
                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": note("image/jpeg")}
                ]}
            ])
        );
        assert_eq!(
            raw_history[1]["content"],
            json!([
                {"type": "text", "text": note("image/webp")},
                {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
                {"type": "text", "text": note("audio/wav")},
                {"type": "text", "text": note("application/pdf")}
            ])
        );
        assert_eq!(
            raw_history[2]["content"],
            json!([
                {"type": "input_text", "text": note("image/gif")},
                {"type": "input_image", "file_id": "file_1", "detail": "auto"},
                {"type": "input_text", "text": note("text/csv")},
                {"type": "input_text", "text": note("audio/mp3")}
            ])
        );
        assert_eq!(
            raw_history[3]["parts"],
            json!([
                {"text": note("video/mp4")},
                {"fileData": {"fileUri": "gs://bucket/v.mp4", "mimeType": "video/mp4"}},
                {"text": "kept"}
            ])
        );

        // Pruning again finds nothing left to replace.
        let pruned = raw_history.clone();
        prune_inline_media(&mut raw_history);
        assert_eq!(raw_history, pruned);
    }

    #[test]
    fn replaces_data_uri_file_references() {
        let note = |mime: &str| format!("[inline {mime} data omitted]");
        let mut raw_history = vec![
            // OpenAI Responses sends a `data:` `FileData` as `file_url`.
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_file", "file_url": "data:application/pdf;base64,AAAA"},
                {"type": "input_file", "file_url": "https://example.com/a.pdf"}
            ]}),
            // Gemini sends it as `fileData`.
            json!({"role": "user", "parts": [
                {"fileData": {"fileUri": "data:application/pdf;base64,BBBB", "mimeType": "application/pdf"}},
                {"fileData": {"fileUri": "https://example.com/b.pdf", "mimeType": "application/pdf"}}
            ]}),
        ];

        prune_inline_media(&mut raw_history);

        assert_eq!(
            raw_history[0]["content"],
            json!([
                {"type": "input_text", "text": note("application/pdf")},
                {"type": "input_file", "file_url": "https://example.com/a.pdf"}
            ])
        );
        assert_eq!(
            raw_history[1]["parts"],
            json!([
                {"text": note("application/pdf")},
                {"fileData": {"fileUri": "https://example.com/b.pdf", "mimeType": "application/pdf"}}
            ])
        );
    }

    #[test]
    fn gemini_function_response_media_is_dropped_not_turned_into_text() {
        let mut raw_history = vec![json!({"role": "user", "parts": [
            {"functionResponse": {
                "name": "screenshot",
                "response": {"output": "captured"},
                "parts": [{"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]
            }},
            {"functionResponse": {
                "name": "render",
                "response": {"output": "rendered"},
                "parts": [
                    {"inlineData": {"mimeType": "image/jpeg", "data": "BBBB"}},
                    {"fileData": {"fileUri": "gs://bucket/c.png", "mimeType": "image/png"}}
                ]
            }}
        ]})];

        prune_inline_media(&mut raw_history);

        // `FunctionResponsePart` accepts media only, so a text note there would be rejected.
        assert_eq!(
            raw_history[0]["parts"],
            json!([
                {"functionResponse": {
                    "name": "screenshot",
                    "response": {"output": "captured\n[inline image/png data omitted]"}
                }},
                {"functionResponse": {
                    "name": "render",
                    "response": {"output": "rendered\n[inline image/jpeg data omitted]"},
                    "parts": [{"fileData": {"fileUri": "gs://bucket/c.png", "mimeType": "image/png"}}]
                }}
            ])
        );
    }

    #[test]
    fn keeps_media_the_model_generated() {
        let generated = vec![
            json!({"role": "model", "parts": [
                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}, "thoughtSignature": "sig"}
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "BBBB"}}
            ]}),
        ];
        let mut raw_history = generated.clone();

        prune_inline_media(&mut raw_history);

        assert_eq!(raw_history, generated);
    }

    #[test]
    fn pruning_keeps_responses_shell_outcomes_and_streams() {
        let mut history = [json!({
            "type": "shell_call_output", "call_id": "cmd1", "status": "completed",
            "output": [{
                "outcome": {"type": "exit", "exit_code": 1},
                "stdout": "large".repeat(100), "stderr": "error"
            }]
        })];
        assert_eq!(
            prune_stale_tool_outputs(&mut history, 0, 100, &mut |_| None),
            1
        );
        let row = &history[0]["output"][0];
        assert!(is_already_folded_text(&row["stdout"]));
        assert_eq!(row["stderr"], "error");
        assert_eq!(row["outcome"]["exit_code"], 1);
        assert_eq!(
            prune_stale_tool_outputs(&mut history, 0, 100, &mut |_| None),
            0
        );
    }

    #[test]
    fn prunes_stale_large_tool_outputs_across_all_providers_preserving_recent_and_signatures() {
        let big = "payload-line\n".repeat(400);
        let mut raw_history = vec![
            // 1. OpenAI Chat tool output (old, large -> folded)
            json!({"role": "tool", "tool_call_id": "chat_1", "content": big}),
            // 2. OpenAI Responses tool output (old, small -> kept)
            json!({"type": "function_call_output", "call_id": "resp_small", "output": "ok"}),
            // 3. OpenAI Responses tool output (old, large -> folded)
            json!({"type": "function_call_output", "call_id": "resp_big", "output": big}),
            // Assistant thinking & signature must remain completely untouched
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "keep me", "signature": "sig-123"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}}
                ]
            }),
            // 4. Anthropic tool_result (old, large -> folded; tool_use_id & is_error preserved)
            json!({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": [{"type": "text", "text": big}]}
                ]
            }),
            // 5. Gemini functionResponse (old, large -> folded, error key preserved)
            json!({
                "role": "user",
                "parts": [
                    {"functionResponse": {
                        "name": "shell",
                        "response": {"error": big},
                        "parts": [{"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]
                    }}
                ]
            }),
            // 6. Recent OpenAI Responses tool output (within keep_recent=1 -> kept verbatim)
            json!({"type": "function_call_output", "call_id": "resp_recent", "output": big}),
        ];

        let folded = prune_stale_tool_outputs(&mut raw_history, 1, 1024, &mut |_| None);
        assert_eq!(folded, 4);

        // Old large OpenAI Chat folded, call_id preserved
        assert_eq!(raw_history[0]["tool_call_id"], "chat_1");
        assert!(
            raw_history[0]["content"]
                .as_str()
                .unwrap()
                .starts_with(STALE_TOOL_OUTPUT_MARKER_PREFIX)
        );
        // Old small output kept
        assert_eq!(raw_history[1]["output"], "ok");
        // Old large Responses output folded
        assert!(
            raw_history[2]["output"]
                .as_str()
                .unwrap()
                .starts_with(STALE_TOOL_OUTPUT_MARKER_PREFIX)
        );
        // Assistant thinking signature intact
        assert_eq!(raw_history[3]["content"][0]["signature"], "sig-123");
        // Anthropic tool_result folded with tool_use_id & is_error intact
        assert_eq!(raw_history[4]["content"][0]["tool_use_id"], "toolu_1");
        assert_eq!(raw_history[4]["content"][0]["is_error"], true);
        assert!(
            raw_history[4]["content"][0]["content"]
                .as_str()
                .unwrap()
                .starts_with(STALE_TOOL_OUTPUT_MARKER_PREFIX)
        );
        // Gemini functionResponse folded with error key intact and media parts cleared
        assert_eq!(
            raw_history[5]["parts"][0]["functionResponse"]["name"],
            "shell"
        );
        assert!(
            raw_history[5]["parts"][0]["functionResponse"]
                .get("parts")
                .is_none()
        );
        assert!(
            raw_history[5]["parts"][0]["functionResponse"]["response"]["error"]
                .as_str()
                .unwrap()
                .starts_with(STALE_TOOL_OUTPUT_MARKER_PREFIX)
        );
        // Most recent large output kept verbatim
        assert_eq!(raw_history[6]["output"], big);

        // Calling again is idempotent (0 newly folded).
        assert_eq!(
            prune_stale_tool_outputs(&mut raw_history, 1, 1024, &mut |_| None),
            0
        );
    }

    #[test]
    fn folding_preserves_structured_tool_data_inside_and_outside_provider_wrappers() {
        let rows = json!([{"type":"record", "id":1, "text":"a"}, {"id":2, "text":"b"}]);
        let mut retained = Vec::new();
        let mut retain = |text| {
            retained.push(text);
            Some("saved".to_string())
        };
        for mut value in [
            rows.clone(),
            json!({"output":"value"}),
            json!({"error":"failed"}),
        ] {
            assert!(fold_tool_payload(&mut value, 1, &mut retain));
        }
        let mut raw = vec![
            json!({"parts":[{"functionResponse":{"response":{"output":rows}}}]}),
            json!({"parts":[{"functionResponse":{"response":{"error":"failed"}}}]}),
            json!({"type":"function_call_output","output":[
                {"type":"input_text","text":"visible"},
                {"type":"input_image","image_url":"data:image/png;base64,AQID"}
            ]}),
        ];
        assert_eq!(prune_stale_tool_outputs(&mut raw, 0, 1, &mut retain), 3);
        assert_eq!(
            retained,
            [
                rows.to_string(),
                json!({"output":"value"}).to_string(),
                json!({"error":"failed"}).to_string(),
                rows.to_string(),
                "failed".to_string(),
                "visible".to_string()
            ]
        );
    }

    #[test]
    fn fold_tool_payload_unwraps_tool_presentation_without_inline_media() {
        let mut payload = anda_core::ToolPresentation {
            text: "line 1\nline 2\n".repeat(40),
            media: vec![anda_core::ToolMedia {
                mime_type: "image/png".into(),
                data: anda_core::ByteBufB64::from(vec![1u8; 512]),
            }],
        }
        .into_output();
        let mut retained = Vec::new();
        assert!(fold_tool_payload(&mut payload, 256, &mut |text| {
            retained.push(text);
            Some("id-1".into())
        }));
        assert_eq!(retained, vec!["line 1\nline 2\n".repeat(40)]);
        assert!(payload.as_str().unwrap().contains("id-1"));

        let mut media_only = anda_core::ToolPresentation {
            text: String::new(),
            media: vec![anda_core::ToolMedia {
                mime_type: "image/png".into(),
                data: anda_core::ByteBufB64::from(vec![2u8; 512]),
            }],
        }
        .into_output();
        let mut retained_empty = None;
        assert!(fold_tool_payload(&mut media_only, 256, &mut |text| {
            retained_empty = Some(text);
            None
        }));
        assert_eq!(retained_empty.as_deref(), Some(""));
    }

    #[test]
    fn prune_oldest_inline_media_keeps_recent_across_all_provider_wire_shapes() {
        // Anthropic tool_result blocks
        let mut anthropic = vec![
            json!({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [
                        {"type": "text", "text": "obs 1"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": "AAA"}}
                    ]
                }]
            }),
            json!({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "t2",
                    "content": [
                        {"type": "text", "text": "obs 2"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": "BBB"}}
                    ]
                }]
            }),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "ASSIST"}}
                ]
            }),
        ];
        assert_eq!(count_inline_media(&anthropic), 2);
        assert_eq!(prune_oldest_inline_media(&mut anthropic, 1), 1);
        assert_eq!(count_inline_media(&anthropic), 1);
        assert_eq!(
            anthropic[0]["content"][0]["content"][1],
            json!({"type": "text", "text": "[inline image/webp data omitted]"})
        );
        assert_eq!(
            anthropic[1]["content"][0]["content"][1]["source"]["data"],
            "BBB"
        );
        // Assistant media untouched.
        assert_eq!(anthropic[2]["content"][0]["source"]["data"], "ASSIST");

        // OpenAI Responses function_call_output + Chat image_url
        let mut openai = vec![
            json!({
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "step 1"},
                    {"type": "input_image", "image_url": "data:image/webp;base64,AAA"}
                ]
            }),
            json!({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}
                ]
            }),
        ];
        assert_eq!(count_inline_media(&openai), 2);
        assert_eq!(prune_oldest_inline_media(&mut openai, 1), 1);
        assert_eq!(count_inline_media(&openai), 1);
        assert_eq!(
            openai[0]["output"][1],
            json!({"type": "input_text", "text": "[inline image/webp data omitted]"})
        );
        assert_eq!(
            openai[1]["content"][0]["image_url"]["url"],
            "data:image/png;base64,BBB"
        );

        // Gemini functionResponse parts
        let mut gemini = vec![
            json!({
                "role": "user",
                "parts": [{
                    "functionResponse": {
                        "name": "computer_observe",
                        "response": {"output": "obs 1"},
                        "parts": [{"inlineData": {"mimeType": "image/webp", "data": "AAA"}}]
                    }
                }]
            }),
            json!({
                "role": "user",
                "parts": [{
                    "functionResponse": {
                        "name": "computer_observe",
                        "response": {"output": "obs 2"},
                        "parts": [{"inlineData": {"mimeType": "image/webp", "data": "BBB"}}]
                    }
                }]
            }),
        ];
        assert_eq!(count_inline_media(&gemini), 2);
        assert_eq!(prune_oldest_inline_media(&mut gemini, 1), 1);
        assert_eq!(count_inline_media(&gemini), 1);
        assert!(
            gemini[0]["parts"][0]["functionResponse"]
                .get("parts")
                .is_none()
        );
        assert_eq!(
            gemini[0]["parts"][0]["functionResponse"]["response"]["output"],
            "obs 1\n[inline image/webp data omitted]"
        );
        assert_eq!(
            gemini[1]["parts"][0]["functionResponse"]["parts"][0]["inlineData"]["data"],
            "BBB"
        );
    }
}
