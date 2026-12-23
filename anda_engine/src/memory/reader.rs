//! Model-facing access to stored conversations: search matches, message pages, and control.

use super::{
    Conversation, Conversations, MAX_MEMORY_MODEL_OUTPUT_BYTES, MemoryManagement, MemoryTool,
    MemoryToolArgs, memory_tool_group_info,
};
use crate::{
    context::{BaseCtx, shorten_for_model},
    extension::{deserialize_null_default, match_preview, presented_call, tool_definition},
    rfc3339_datetime,
};
use anda_core::{
    BoxError, ContentPart, FunctionDefinition, Json, Message, Resource, StateFeatures, Tool,
    ToolEffect, ToolGroupInfo, ToolOutput, ToolPresentation,
};
use anda_db_tfs::{collect_tokens, jieba_tokenizer};
use anda_kip::Response;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;

/// Matching messages shown per conversation.
const MAX_MATCHES_PER_CONVERSATION: usize = 3;
/// Text shown around a match.
const MATCH_PREVIEW_BYTES: usize = 240;
/// Text of one message in a page of several.
const MAX_LISTED_MESSAGE_BYTES: usize = 4 * 1024;
/// Text of one tool call or tool output in a page of several.
const MAX_LISTED_TOOL_BYTES: usize = 512;

/// Splits a search query the way the conversation index does, longest term first.
pub(super) fn query_patterns(query: &str) -> Vec<regex::Regex> {
    let mut terms: Vec<String> = collect_tokens(&mut jieba_tokenizer(), query, None)
        .into_keys()
        .filter(|term| !matches!(term.as_str(), "and" | "or" | "not"))
        .collect();
    terms.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    terms
        .iter()
        .filter_map(|term| {
            regex::RegexBuilder::new(&regex::escape(term))
                .case_insensitive(true)
                .build()
                .ok()
        })
        .collect()
}

/// Finds the messages that contain the most query terms, in conversation order.
///
/// The index may match a word form that does not occur literally, so the result can be empty.
pub(super) fn find_matches(messages: &[Json], patterns: &[regex::Regex]) -> Vec<Json> {
    // Listings need only the first and last excerpts.
    if patterns.is_empty() {
        return Vec::new();
    }
    let mut found: Vec<(usize, usize, Json)> = messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| {
            let text = message_text(message, usize::MAX);
            let mut hits = patterns.iter().filter_map(|pattern| pattern.find(&text));
            let hit = hits.next()?.range();
            let count = 1 + hits.count();
            let flat = match_preview(&text, hit, MATCH_PREVIEW_BYTES)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let role = message["role"].as_str().unwrap_or("unknown");
            Some((
                count,
                index,
                json!({ "message": index, "role": role, "text": flat }),
            ))
        })
        .collect();
    found.sort_by_key(|(count, index, _)| (std::cmp::Reverse(*count), *index));
    found.truncate(MAX_MATCHES_PER_CONVERSATION);
    found.sort_by_key(|(_, index, _)| *index);
    found.into_iter().map(|(_, _, row)| row).collect()
}

/// Renders what a stored message says, without reasoning. Tool traffic is cut to
/// `max_tool_bytes` per part.
fn message_text(message: &Json, max_tool_bytes: usize) -> String {
    let Ok(message) = Message::deserialize(message) else {
        return message.to_string();
    };
    let clip = |value: &Json| {
        let text = match value {
            Json::String(text) => text.clone(),
            value => anda_core::ToolPresentation::from_output(value)
                .map(|view| view.text)
                .unwrap_or_else(|| value.to_string()),
        };
        if text.len() > max_tool_bytes {
            let cut = crate::grapheme_safe_cutoff(&text, max_tool_bytes);
            format!("{}... ({} bytes)", &text[..cut], text.len())
        } else {
            text
        }
    };
    let parts: Vec<String> = message
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.trim().to_string()),
            ContentPart::Reasoning { .. } => None,
            ContentPart::ToolCall { name, args, .. } => {
                Some(format!("[call {name}] {}", clip(args)))
            }
            ContentPart::ToolOutput { name, output, .. } => {
                Some(format!("[output of {name}] {}", clip(output)))
            }
            ContentPart::FileData { file_uri, .. } if file_uri.starts_with("data:") => {
                Some("[file]".to_string())
            }
            ContentPart::FileData { file_uri, .. } => Some(format!("[file {file_uri}]")),
            ContentPart::InlineData { mime_type, .. } => Some(format!("[inline {mime_type}]")),
            ContentPart::Action { name, payload, .. } => {
                Some(format!("[action {name}] {}", clip(payload)))
            }
            ContentPart::Any(value) => Some(clip(value)),
        })
        .filter(|text| !text.is_empty())
        .collect();
    parts.join("\n")
}

/// A window of messages as the model reads it.
pub(super) struct MessagePage {
    pub(super) text: String,
    /// Messages included, counted from the start of the window.
    pub(super) shown: usize,
}

/// Renders `messages`, the first of which is number `start`, until the size budget is used.
/// `reserved` bytes of it belong to what the caller adds to the page: a view over the budget
/// loses its middle, and the messages there would be skipped by the next offset.
///
/// A single message is rendered in full so the caller can shorten the final view with
/// [`shorten_for_model`].
pub(super) fn render_messages(
    messages: &[Json],
    start: usize,
    offset_field: &str,
    reserved: usize,
) -> MessagePage {
    let budget = (MAX_MEMORY_MODEL_OUTPUT_BYTES - 1024).saturating_sub(reserved);
    if let [message] = messages {
        return MessagePage {
            text: entry(message, start, message_text(message, usize::MAX)),
            shown: 1,
        };
    }
    let mut text = String::new();
    let mut shown = 0;
    for (index, message) in messages.iter().enumerate() {
        let number = start + index;
        let mut body = message_text(message, MAX_LISTED_TOOL_BYTES);
        if body.len() > MAX_LISTED_MESSAGE_BYTES {
            body.truncate(crate::grapheme_safe_cutoff(&body, MAX_LISTED_MESSAGE_BYTES));
            body.push_str(&format!(
                "\n[message cut; read it alone with {offset_field}={number}, limit=1]"
            ));
        }
        let entry = entry(message, number, body);
        if shown > 0 && text.len() + entry.len() > budget {
            break;
        }
        text.push_str(&entry);
        shown += 1;
    }
    MessagePage { text, shown }
}

fn entry(message: &Json, number: usize, body: String) -> String {
    let role = message["role"].as_str().unwrap_or("unknown");
    let time = message["timestamp"]
        .as_u64()
        .and_then(rfc3339_datetime)
        .map(|time| format!(" {time}"))
        .unwrap_or_default();
    format!("#{number} {role}{time}:\n{body}\n")
}

/// Arguments for [`ReadConversationTool`].
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct ReadConversationArgs {
    /// Conversation ID from list_previous_conversations or search_conversations.
    pub _id: u64,
    /// First message to read, counted from 0: `message` of a search match, or next_offset of the previous page.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    #[schemars(with = "Option<usize>")]
    pub offset: usize,
    /// Most messages to read. Null reads as many as fit in 32 KiB. Use 1 for the full message up to that budget.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// One page of a stored conversation.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ConversationPage {
    /// Conversation ID.
    pub _id: u64,
    /// Conversation status.
    pub status: String,
    /// Number of messages in the conversation.
    pub messages_count: usize,
    /// Number of the first message in this page.
    pub offset: usize,
    /// Messages as stored.
    pub messages: Vec<Json>,
    /// First message of the next page, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
    /// Resources and artifacts to read with `get_resource_content`; only on the first page.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resources: Vec<Json>,
}

/// Tool that reads the messages of one stored conversation, page by page.
#[derive(Debug, Clone)]
pub struct ReadConversationTool {
    conversations: Conversations,
}

impl ReadConversationTool {
    /// Function name used when registering this tool.
    pub const NAME: &'static str = "read_conversation";

    /// Creates the tool over a conversation store.
    pub fn new(conversations: Conversations) -> Self {
        Self { conversations }
    }
}

impl Tool<BaseCtx> for ReadConversationTool {
    type Args = ReadConversationArgs;
    type Output = ConversationPage;

    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "Read your previous conversation from a zero-based message offset. Start at a search match or continue with next_offset. Set limit=1 to give one message the full 32 KiB budget.".to_string()
    }

    fn group(&self) -> Option<ToolGroupInfo> {
        Some(memory_tool_group_info())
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
        presented_call(ctx, args, |args| async move {
            let conversation = self.conversations.get_conversation(args._id).await?;
            if &conversation.user != ctx.caller() {
                return Err("permission denied".into());
            }
            Ok(read_page(ctx, conversation, args.offset, args.limit))
        })
        .await
    }
}

fn read_page(
    ctx: &BaseCtx,
    conversation: Conversation,
    offset: usize,
    limit: Option<usize>,
) -> ToolOutput<ConversationPage> {
    let messages_count = conversation.messages.len();
    let offset = offset.min(messages_count);
    let mut messages = conversation.messages;
    messages.drain(..offset);
    messages.truncate(limit.unwrap_or(usize::MAX).max(1));
    let resources = if offset == 0 {
        resource_summaries(&conversation.resources, &conversation.artifacts)
    } else {
        Vec::new()
    };
    let listed = list_resources(&resources);
    let page = render_messages(&messages, offset, "offset", listed.len());
    messages.truncate(page.shown);
    let end = offset + page.shown;
    let next_offset = (end < messages_count).then_some(end);

    let mut text = format!(
        "[conversation {} | {} | {} of {messages_count} messages]\n{}",
        conversation._id, conversation.status, page.shown, page.text
    );
    text.push_str(&listed);
    if let Some(next) = next_offset {
        text.push_str(&format!("[more messages; pass offset={next}]"));
    }
    let text = shorten_for_model(
        Some(ctx),
        text,
        MAX_MEMORY_MODEL_OUTPUT_BYTES,
        "[message truncated]",
    );
    ToolOutput {
        model_output: Some(ToolPresentation {
            text,
            media: Vec::new(),
        }),
        ..ToolOutput::new(ConversationPage {
            _id: conversation._id,
            status: conversation.status.to_string(),
            messages_count,
            offset,
            messages,
            next_offset,
            resources,
        })
    }
}

/// Keep the identifiers needed to request content, without embedding blobs in the message view.
pub(super) fn resource_summaries(resources: &[Resource], artifacts: &[Resource]) -> Vec<Json> {
    let mut summaries = Vec::new();
    for (kind, items) in [("resource", resources), ("artifact", artifacts)] {
        summaries.extend(items.iter().map(|item| {
            json!({
                "_id": item._id,
                "kind": kind,
                "name": item.name,
                "mime_type": item.mime_type,
                "size": item.size,
            })
        }));
    }
    summaries
}

/// Lists resources on one line, using at most half of a page so that messages keep the rest.
pub(super) fn list_resources(resources: &[Json]) -> String {
    if resources.is_empty() {
        return String::new();
    }
    let mut listed = String::new();
    for (index, resource) in resources.iter().enumerate() {
        let resource = resource.to_string();
        if listed.len() + resource.len() > MAX_MEMORY_MODEL_OUTPUT_BYTES / 2 {
            let left = resources.len() - index;
            listed.push_str(&format!("{left} more not listed"));
            break;
        }
        listed.push_str(&resource);
        if index + 1 < resources.len() {
            listed.push_str(", ");
        }
    }
    format!("[resources: {listed}]\n")
}

/// Arguments for [`ConversationControlTool`].
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct ConversationControlArgs {
    /// Conversation ID.
    pub _id: u64,
    /// stop: cancel a running conversation. steer: interrupt it with `message` after the current tool. follow_up: queue `message` for its next turn. delete: remove it permanently.
    #[schemars(extend("enum" = ["stop", "steer", "follow_up", "delete"]))]
    pub action: String,
    /// Required by steer and follow_up; null otherwise.
    #[serde(default)]
    pub message: Option<String>,
}

impl TryFrom<ConversationControlArgs> for MemoryToolArgs {
    type Error = BoxError;

    fn try_from(args: ConversationControlArgs) -> Result<Self, Self::Error> {
        let _id = args._id;
        let message = args.message.filter(|text| !text.trim().is_empty());
        match (args.action.trim(), message) {
            ("stop", None) => Ok(Self::StopConversation { _id }),
            ("delete", None) => Ok(Self::DeleteConversation { _id }),
            ("steer", Some(message)) => Ok(Self::SteerConversation { _id, message }),
            ("follow_up", Some(message)) => Ok(Self::FollowUpConversation { _id, message }),
            ("steer" | "follow_up", None) => Err("steer and follow_up need a message".into()),
            ("stop" | "delete", Some(_)) => Err("stop and delete take no message".into()),
            (other, _) => Err(format!(
                "unsupported action {other:?}; use stop, steer, follow_up, or delete"
            )
            .into()),
        }
    }
}

/// Tool that stops, steers, continues, or deletes a conversation.
///
/// Kept apart from the reading tools so an agent can recall its history without being able to
/// change it.
#[derive(Debug, Clone)]
pub struct ConversationControlTool {
    api: MemoryTool,
}

impl ConversationControlTool {
    /// Function name used when registering this tool.
    pub const NAME: &'static str = "control_conversation";

    /// Creates the tool over the shared memory backend.
    pub fn new(memory: Arc<MemoryManagement>) -> Self {
        Self {
            api: MemoryTool::new(memory),
        }
    }
}

impl Tool<BaseCtx> for ConversationControlTool {
    type Args = ConversationControlArgs;
    type Output = Response;

    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "Stop, steer, follow up on, or permanently delete one of your conversations.".to_string()
    }

    fn group(&self) -> Option<ToolGroupInfo> {
        Some(memory_tool_group_info())
    }

    fn definition(&self) -> FunctionDefinition {
        tool_definition::<Self::Args>(self.name(), self.description())
    }

    fn effect(&self, _args: &Json) -> ToolEffect {
        ToolEffect::Mutating
    }

    async fn call(
        &self,
        ctx: BaseCtx,
        args: Self::Args,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<Self::Output>, BoxError> {
        let ctx = &ctx;
        presented_call(ctx, args, |args| async move {
            self.api.run(ctx, args.try_into()?).await
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineBuilder;

    fn text(role: &str, text: &str) -> Json {
        json!({"role": role, "content": [{"type": "Text", "text": text}]})
    }

    #[test]
    fn matches_point_at_the_messages_with_the_most_terms() {
        let long = format!("{} rollback plan for the database", "padding ".repeat(200));
        let messages = vec![
            text("user", "hello"),
            text("assistant", "the database is fine"),
            text("user", &long),
            json!({"role": "assistant", "content": [
                {"type": "Reasoning", "text": "secret database rollback thoughts"},
                {"type": "ToolCall", "name": "shell", "args": {"command": "pg_dump database"}}
            ]}),
            text("user", "数据库迁移之后需要回滚"),
        ];
        let rows = find_matches(&messages, &query_patterns("database AND rollback"));
        let found: Vec<u64> = rows
            .iter()
            .map(|row| row["message"].as_u64().unwrap())
            .collect();
        assert_eq!(found, [1, 2, 3]);
        let snippet = rows[1]["text"].as_str().unwrap();
        assert!(snippet.contains("rollback plan"), "{snippet}");
        assert!(snippet.len() <= MATCH_PREVIEW_BYTES);
        assert!(!rows[2].to_string().contains("secret"));

        // Chinese has no spaces, so the query is split like the index splits it.
        let rows = find_matches(&messages, &query_patterns("回滚数据库"));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["message"], 4);
        assert!(find_matches(&messages, &query_patterns("unrelated")).is_empty());
    }

    #[test]
    fn pages_cover_every_message_and_one_message_is_uncut() {
        let ctx = EngineBuilder::new().mock_ctx().base;
        let body = "word ".repeat(1_500);
        let conversation = Conversation {
            _id: 7,
            messages: (0..20)
                .map(|i| text("user", &format!("m{i} {body}")))
                .collect(),
            ..Default::default()
        };
        let mut offset = 0;
        let mut seen = Vec::new();
        loop {
            let page = read_page(&ctx, conversation.clone(), offset, None);
            let view = page.model_output.unwrap().text;
            assert!(view.len() <= MAX_MEMORY_MODEL_OUTPUT_BYTES);
            assert!(view.contains("[message cut; read it alone"));
            seen.extend((0..page.output.messages.len()).map(|i| offset + i));
            match page.output.next_offset {
                Some(next) => {
                    assert!(view.contains(&format!("pass offset={next}")));
                    offset = next;
                }
                None => break,
            }
        }
        assert_eq!(seen, (0..20).collect::<Vec<_>>());

        let one = read_page(&ctx, conversation.clone(), 3, Some(1));
        let view = one.model_output.unwrap().text;
        assert!(view.contains(body.trim()));
        assert_eq!(one.output.next_offset, Some(4));
        let end = read_page(&ctx, conversation, 99, None);
        assert_eq!((end.output.offset, end.output.next_offset), (20, None));
    }

    #[test]
    fn control_actions_check_their_message() {
        let convert = |action: &str, message: Option<&str>| {
            MemoryToolArgs::try_from(ConversationControlArgs {
                _id: 1,
                action: action.into(),
                message: message.map(str::to_owned),
            })
        };
        assert_eq!(
            convert("steer", Some("go on")).unwrap(),
            MemoryToolArgs::SteerConversation {
                _id: 1,
                message: "go on".into()
            }
        );
        assert_eq!(
            convert("delete", Some(" ")).unwrap(),
            MemoryToolArgs::DeleteConversation { _id: 1 }
        );
        for (action, message) in [("steer", None), ("stop", Some("x")), ("pause", None)] {
            assert!(convert(action, message).is_err(), "{action}");
        }
    }

    #[test]
    fn a_long_resource_list_never_pushes_messages_out_of_a_page() {
        let ctx = crate::engine::EngineBuilder::new().mock_ctx().base;
        for count in [0, 20, 400] {
            let conversation = Conversation {
                messages: (0..60)
                    .map(|n| text("user", &format!("marker{n}. {}", "word ".repeat(200))))
                    .collect(),
                artifacts: (0..count)
                    .map(|_id| Resource {
                        _id,
                        name: format!("report-{_id}.md"),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            };
            let page = read_page(&ctx, conversation, 0, None);
            let shown = page.output.messages.len();
            let view = page.model_output.unwrap().text;
            assert!(view.len() <= MAX_MEMORY_MODEL_OUTPUT_BYTES, "{count}");
            // The next page starts after `shown`, so every message before it must be here.
            assert_eq!(page.output.next_offset, Some(shown));
            for n in 0..shown {
                assert!(view.contains(&format!("marker{n}.")), "{count}: {n}");
            }
            assert_eq!(view.contains("more not listed"), count == 400);
            assert_eq!(page.output.resources.len(), count as usize);
        }
    }
}
