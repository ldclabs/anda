//! OpenAI API client implementation for Anda Engine
//!
//! This module provides integration with OpenAI's API, including:
//! - Client configuration and management
//! - Completion model handling
//! - Embedding model handling
//! - Response parsing and conversion to Anda's internal formats
//!
//! Public request/response structs in this module mirror OpenAI Chat
//! Completions wire payloads. Detailed per-field semantics are defined by the
//! upstream API, while the adapter methods document how they map into Anda core
//! completion types.
#![allow(missing_docs)]

use anda_core::{
    AgentOutput, BoxError, BoxPinFut, CompletionRequest, ContentPart, FunctionDefinition, Json,
    Message, Usage as ModelUsage, inline_data_from_data_url, normalize_strict_schema,
    part_to_data_url,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

pub mod types;

use super::driver::{SamplingOptions, WireFormat, assign_tool_call_ids, drive_completion};
use super::{CompletionFeaturesDyn, ModelEffort, request_client_builder};
use crate::unix_ms;

// ================================================================
// Main OpenAI Client
// ================================================================
const API_BASE_URL: &str = "https://api.openai.com/v1";

/// Default completion model to use if not specified
pub const DEFAULT_COMPLETION_MODEL: &str = "gpt-5.4-mini";

use super::{null_default, string_enum_serde};

fn is_json_null(value: &Json) -> bool {
    value.is_null()
}

fn json_value_to_string(value: Json) -> String {
    match value {
        Json::Null => String::new(),
        Json::String(text) => text,
        value => serde_json::to_string(&value).unwrap_or_default(),
    }
}

fn deserialize_json_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(json_value_to_string(Json::deserialize(deserializer)?))
}

fn deserialize_optional_json_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<Json>::deserialize(deserializer)?.map(json_value_to_string))
}

/// OpenAI API client for handling completions
#[derive(Clone)]
pub struct Client {
    endpoint: String,
    api_key: String,
    http: reqwest::Client,
}

impl Client {
    /// Creates a new OpenAI client with the given API key
    ///
    /// # Arguments
    /// * `api_key` - OpenAI API key for authentication
    pub fn new(api_key: &str, endpoint: Option<String>) -> Self {
        Self::new_with_client(
            api_key,
            endpoint,
            request_client_builder()
                .build()
                .expect("OpenAI reqwest client should build"),
        )
    }

    /// Creates a client that uses the given HTTP client, without building a default one.
    pub fn new_with_client(api_key: &str, endpoint: Option<String>, http: reqwest::Client) -> Self {
        Self {
            endpoint: super::resolve_endpoint(endpoint, API_BASE_URL),
            api_key: api_key.to_string(),
            http,
        }
    }

    /// Sets a custom HTTP client for the client
    pub fn with_client(self, http: reqwest::Client) -> Self {
        Self { http, ..self }
    }

    /// Creates a POST request builder for the given API path
    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        let url = format!("{}{}", self.endpoint, path);
        self.http.post(url).bearer_auth(&self.api_key)
    }

    /// Creates a completion model with the given name
    ///
    /// # Arguments
    /// * `model` - Name of the completion model to use
    pub fn completion_model(&self, model: &str) -> CompletionModel {
        CompletionModel::new(
            self.clone(),
            if model.is_empty() {
                DEFAULT_COMPLETION_MODEL
            } else {
                model
            },
        )
    }

    /// Completion model with Responses API
    pub fn completion_model_v2(&self, model: &str) -> CompletionModelV2 {
        CompletionModelV2::new(
            self.clone(),
            if model.is_empty() {
                DEFAULT_COMPLETION_MODEL
            } else {
                model
            },
        )
    }
}

/// Token usage information from OpenAI API
#[derive(Clone, Default, Debug, Deserialize, Serialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: usize,
    #[serde(default)]
    pub completion_tokens: usize,
    #[serde(default)]
    pub total_tokens: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub prompt_tokens_details: PromptTokensDetails,
    #[serde(default, deserialize_with = "null_default")]
    pub completion_tokens_details: CompletionTokensDetails,
}

#[derive(Clone, Default, Debug, Deserialize, Serialize)]
pub struct PromptTokensDetails {
    #[serde(default, deserialize_with = "null_default")]
    pub cached_tokens: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub audio_tokens: usize,
}

#[derive(Clone, Default, Debug, Deserialize, Serialize)]
pub struct CompletionTokensDetails {
    #[serde(default, deserialize_with = "null_default")]
    pub accepted_prediction_tokens: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub audio_tokens: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub reasoning_tokens: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub rejected_prediction_tokens: usize,
}

impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Prompt tokens: {}, completion tokens: {}",
            self.prompt_tokens, self.completion_tokens
        )
    }
}

/// Response structure for OpenAI completion API
#[derive(Debug, Deserialize, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,

    #[serde(default, deserialize_with = "null_default")]
    pub usage: Usage,
}

impl CompletionResponse {
    pub fn parse_output(&mut self) {
        for choice in self.choices.iter_mut() {
            if let Ok(msg) = MessageOutput::deserialize(&choice.message) {
                choice.parsed_message = Some(msg);
            }
        }
    }

    fn try_into(
        mut self,
        raw_history: Vec<Json>,
        chat_history: Vec<Message>,
    ) -> Result<AgentOutput, BoxError> {
        let mut output = AgentOutput {
            raw_history,
            chat_history,
            model: Some(self.model.clone()),
            usage: ModelUsage {
                input_tokens: self.usage.prompt_tokens as u64,
                output_tokens: self.usage.completion_tokens as u64,
                cached_tokens: self.usage.prompt_tokens_details.cached_tokens as u64,
                requests: 1,
            },
            ..Default::default()
        };

        let choice = self.choices.pop().ok_or("No completion choice")?;
        let success = is_success_finish_reason(&choice.finish_reason);
        if !success {
            output.failed_reason = Some(choice.finish_reason);
        }

        // Like the Anthropic and Gemini adapters, a failure verdict (e.g.
        // `length`, `content_filter`) still preserves whatever the model
        // produced: the message is recorded in both histories and only the
        // content/thoughts/tool_calls extraction is gated on success, so a
        // truncated draft is not silently lost.
        match choice.parsed_message {
            None if !success => {}
            None => return Err("Failed to parse message output".into()),
            Some(msg) => {
                output.raw_history.push(choice.message);

                if success && let Some(refusal) = msg.refusal() {
                    output.failed_reason = Some(refusal.to_string());
                }

                let mut msg: Message = msg.into();
                msg.name = Some(self.model);
                msg.timestamp = Some(unix_ms());
                if success {
                    output.content = msg.text().unwrap_or_default();
                    output.thoughts = msg.thoughts();
                    output.tool_calls = msg.tool_calls();
                }
                output.chat_history.push(msg);
            }
        }

        Ok(output)
    }

    fn maybe_failed(&self) -> bool {
        !self.choices.iter().any(|choice| {
            is_success_finish_reason(&choice.finish_reason)
                && choice
                    .parsed_message
                    .as_ref()
                    .map(|m| !m.has_refusal() && m.has_output())
                    .unwrap_or(false)
        })
    }
}

/// Parses a tool call's `arguments` string into JSON.
///
/// An empty or whitespace-only string means a no-argument call: the provider can send
/// `"arguments": ""` or `null`, and a stream can finish without any `arguments` delta.
/// `serde_json::from_str("")` errors, so `unwrap_or_default()` would yield `Json::Null` and
/// the tool's own `from_value` then fails with "invalid type: null, expected struct". Map it
/// to `{}` instead, mirroring the official SDKs' `JSON.parse(buf || "{}")`.
pub(crate) fn parse_tool_arguments(arguments: &str) -> Json {
    if arguments.trim().is_empty() {
        return Json::Object(Default::default());
    }

    serde_json::from_str(arguments).unwrap_or_default()
}

/// Reports whether a `finish_reason` indicates a usable completion.
///
/// An empty string means the provider omitted the field or sent `null` (both map to `""` via
/// `null_default`). Streams must separately prove completion with a finish reason or
/// `[DONE]` before reaching this conversion. An omitted reason is an
/// absent verdict, not a failure verdict — several OpenAI-compatible providers omit it — so
/// it is treated as success. Classifying it as a failure would abort the run with a blank
/// failure reason and withhold the turn's text, reasoning, and tool calls from the output.
fn is_success_finish_reason(reason: &str) -> bool {
    matches!(
        reason,
        "" | "stop" | "tool_calls" | "tool_call" | "function_call" | "tool_use"
    )
}

/// Request body shape for OpenAI's Chat Completions API.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<ChatCompletionAudioParam>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub functions: Option<Vec<FunctionDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<ChatCompletionModality>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prediction: Option<ChatCompletionPredictionContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<PromptCacheRetention>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Stop>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<ChatCompletionStreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ChatCompletionToolChoice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<Verbosity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_search_options: Option<WebSearchOptions>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ChatCompletionModality {
    Text,
    Audio,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Verbosity {
    Low,
    Medium,
    High,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
    Other(String),
}

string_enum_serde!(ServiceTier, {
    "auto" => Auto,
    "default" => Default,
    "flex" => Flex,
    "scale" => Scale,
    "priority" => Priority,
}, Other);

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl From<ModelEffort> for ReasoningEffort {
    fn from(value: ModelEffort) -> Self {
        match value {
            ModelEffort::Minimal => Self::Low,
            ModelEffort::Low => Self::Low,
            ModelEffort::Medium => Self::Medium,
            ModelEffort::High => Self::High,
            ModelEffort::Max => Self::XHigh,
        }
    }
}

impl From<ModelEffort> for types::ReasoningEffort {
    fn from(value: ModelEffort) -> Self {
        match value {
            ModelEffort::Minimal => Self::Low,
            ModelEffort::Low => Self::Low,
            ModelEffort::Medium => Self::Medium,
            ModelEffort::High => Self::High,
            ModelEffort::Max => Self::XHigh,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptCacheRetention {
    InMemory,
    #[serde(rename = "24h")]
    TwentyFourHours,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum Stop {
    String(String),
    Strings(Vec<String>),
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ChatCompletionAudioParam {
    pub format: String,
    pub voice: ChatCompletionVoice,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum ChatCompletionVoice {
    Name(String),
    Id { id: String },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ChatCompletionPredictionContent {
    pub content: ChatCompletionMessageContent,
    #[serde(rename = "type")]
    pub r#type: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ChatCompletionStreamOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_obfuscation: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: Json },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct JsonSchemaResponseFormat {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub schema: Map<String, Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct WebSearchOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<UserLocation>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct UserLocation {
    pub r#type: String,
    pub approximate: ApproximateLocation,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ApproximateLocation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum ChatCompletionToolChoice {
    Mode(ChatCompletionToolChoiceMode),
    Object(ChatCompletionToolChoiceObject),
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ChatCompletionToolChoiceMode {
    None,
    Auto,
    Required,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatCompletionToolChoiceObject {
    AllowedTools {
        allowed_tools: ChatCompletionAllowedTools,
    },
    Function {
        function: NamedTool,
    },
    Custom {
        custom: NamedTool,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ChatCompletionAllowedTools {
    pub mode: ChatCompletionAllowedToolsMode,
    pub tools: Vec<ChatCompletionAllowedTool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ChatCompletionAllowedToolsMode {
    Auto,
    Required,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatCompletionAllowedTool {
    Function { function: NamedTool },
    Custom { custom: NamedTool },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct NamedTool {
    pub name: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(untagged)]
pub enum ChatCompletionMessageContent {
    Text(String),
    Parts(Vec<ChatCompletionContentPart>),
}

impl Default for ChatCompletionMessageContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

impl ChatCompletionMessageContent {
    fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Parts(parts) => parts.is_empty(),
        }
    }

    fn refusal(&self) -> Option<&str> {
        match self {
            Self::Text(_) => None,
            Self::Parts(parts) => parts.iter().find_map(|part| match part {
                ChatCompletionContentPart::Refusal { refusal } => Some(refusal.as_str()),
                _ => None,
            }),
        }
    }
}

impl<'de> Deserialize<'de> for ChatCompletionMessageContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Helper {
            Text(String),
            Parts(Vec<ChatCompletionContentPart>),
        }

        Ok(match Option::<Helper>::deserialize(deserializer)? {
            Some(Helper::Text(text)) => Self::Text(text),
            Some(Helper::Parts(parts)) => Self::Parts(parts),
            None => Self::default(),
        })
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(tag = "type")]
pub enum ChatCompletionContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrl },
    #[serde(rename = "input_audio")]
    InputAudio { input_audio: InputAudio },
    #[serde(rename = "file")]
    File { file: FileContent },
    #[serde(rename = "refusal")]
    Refusal { refusal: String },
    #[serde(untagged)]
    Any(Json),
}

impl<'de> Deserialize<'de> for ChatCompletionContentPart {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Json::deserialize(deserializer)?;
        #[derive(Deserialize)]
        #[serde(tag = "type")]
        enum Helper {
            #[serde(rename = "text")]
            Text { text: String },
            #[serde(rename = "image_url")]
            ImageUrl { image_url: ImageUrl },
            #[serde(rename = "input_audio")]
            InputAudio { input_audio: InputAudio },
            #[serde(rename = "file")]
            File { file: FileContent },
            #[serde(rename = "refusal")]
            Refusal { refusal: String },
        }

        match Helper::deserialize(&value) {
            Ok(Helper::Text { text }) => Ok(Self::Text { text }),
            Ok(Helper::ImageUrl { image_url }) => Ok(Self::ImageUrl { image_url }),
            Ok(Helper::InputAudio { input_audio }) => Ok(Self::InputAudio { input_audio }),
            Ok(Helper::File { file }) => Ok(Self::File { file }),
            Ok(Helper::Refusal { refusal }) => Ok(Self::Refusal { refusal }),
            Err(_) => Ok(Self::Any(value)),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct InputAudio {
    pub data: String,
    pub format: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct FileContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct MessageInput {
    pub role: String,

    #[serde(default, skip_serializing_if = "is_json_null")]
    pub content: Json,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallOutput>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<Function>,
}

fn push_message_input(
    messages: &mut Vec<MessageInput>,
    msg: &Message,
    content: &mut Vec<Json>,
    tool_calls: &mut Vec<ToolCallOutput>,
) {
    if content.is_empty() && tool_calls.is_empty() {
        return;
    }

    let mut input = MessageInput {
        role: msg.role.clone(),
        content: Json::Null,
        name: msg.name.clone(),
        ..Default::default()
    };
    if !content.is_empty() {
        input.content = Json::Array(std::mem::take(content));
    }
    if !tool_calls.is_empty() {
        input.tool_calls = Some(std::mem::take(tool_calls));
    }
    messages.push(input);
}

fn tool_output_to_string(output: &Json) -> String {
    anda_core::ToolPresentation::from_output(output)
        .map(|view| view.text_fallback())
        .unwrap_or_else(|| serde_json::to_string(output).unwrap_or_default())
}

/// Builds the Chat Completions content part for a media or file payload given
/// as an `https:` or `data:` URL. Video keeps the `video_url` part accepted by
/// compatible providers (OpenAI itself rejects video input).
fn media_content_part(mime_type: &str, url: &str) -> Result<Json, BoxError> {
    Ok(match mime_type {
        mt if mt.starts_with("image") => json!({
            "type": "image_url",
            "image_url": {
                "url": url,
            },
        }),
        mt if mt.starts_with("video") => json!({
            "type": "video_url",
            "video_url": {
                "url": url,
            },
        }),
        mt if mt.starts_with("audio") => {
            let format = match mt {
                "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
                "audio/mpeg" | "audio/mp3" => "mp3",
                _ => return Err("OpenAI Chat Completions audio input requires WAV or MP3".into()),
            };
            let (data, _) = inline_data_from_data_url(url).ok_or(
                "OpenAI Chat Completions audio input requires inline data, not a remote URL",
            )?;
            json!({"type": "input_audio", "input_audio": {"data": data.to_base64(), "format": format}})
        }
        _ => {
            if !url.starts_with("data:") {
                return Err("OpenAI Chat Completions does not support file URLs; use inline data or the Responses adapter".into());
            }
            json!({"type": "file", "file": {
                "file_data": url,
                "filename": if mime_type == "application/pdf" { "attachment.pdf" } else { "attachment" },
            }})
        }
    })
}

fn chat_completion_text_content_part_from_json(value: &Json) -> Json {
    json!({
        "type": "text",
        "text": serde_json::to_string(value).unwrap_or_default(),
    })
}

fn chat_completion_content_part_from_any(value: &Json) -> Json {
    match ChatCompletionContentPart::deserialize(value) {
        Ok(part) if !matches!(&part, ChatCompletionContentPart::Any(_)) => {
            serde_json::to_value(part)
                .unwrap_or_else(|_| chat_completion_text_content_part_from_json(value))
        }
        _ => chat_completion_text_content_part_from_json(value),
    }
}

fn to_message_inputs(msg: &Message) -> Result<Vec<MessageInput>, BoxError> {
    let mut messages: Vec<MessageInput> = Vec::new();
    let mut content: Vec<Json> = Vec::new();
    let mut tool_calls: Vec<ToolCallOutput> = Vec::new();

    for part in msg.content.iter() {
        match part {
            ContentPart::Text { text } => content.push(json!({
                "type": "text",
                "text": text,
            })),
            ContentPart::ToolCall {
                name,
                args,
                call_id,
            } => tool_calls.push(ToolCallOutput {
                id: call_id.clone().unwrap_or_default(),
                r#type: "function".into(),
                function: Some(Function {
                    name: name.clone(),
                    arguments: serde_json::to_string(args).unwrap_or_default(),
                }),
                custom: None,
            }),
            ContentPart::ToolOutput {
                output, call_id, ..
            } => {
                push_message_input(&mut messages, msg, &mut content, &mut tool_calls);
                messages.push(MessageInput {
                    role: "tool".into(),
                    content: tool_output_to_string(output).into(),
                    tool_call_id: call_id.clone(),
                    ..Default::default()
                });
            }
            ContentPart::FileData {
                file_uri,
                mime_type,
            } if file_uri.starts_with("data:") || file_uri.starts_with("https://") => {
                content.push(media_content_part(
                    mime_type.as_deref().unwrap_or_default(),
                    file_uri,
                )?);
            }
            ContentPart::InlineData { data, mime_type } => {
                content.push(media_content_part(
                    mime_type,
                    &part_to_data_url(data, Some(mime_type)),
                )?);
            }
            ContentPart::Any(json) => content.push(chat_completion_content_part_from_any(json)),
            v => content.push(json!({
                "type": "text",
                "text": serde_json::to_string(v).unwrap_or_default(),
            })),
        }
    }
    push_message_input(&mut messages, msg, &mut content, &mut tool_calls);
    Ok(messages)
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Choice {
    pub index: usize,
    pub message: Json,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
    #[serde(default, deserialize_with = "null_default")]
    pub finish_reason: String,

    #[serde(skip)]
    pub parsed_message: Option<MessageOutput>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatCompletionStreamChunk {
    #[serde(default)]
    error: Option<Json>,
    #[serde(default)]
    id: String,
    #[serde(default)]
    object: String,
    #[serde(default)]
    created: u64,
    #[serde(default)]
    model: String,
    #[serde(default)]
    choices: Vec<ChatCompletionStreamChoice>,
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default)]
    service_tier: Option<ServiceTier>,
    #[serde(default)]
    system_fingerprint: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionStreamChoice {
    #[serde(default)]
    pub index: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub delta: ChatCompletionStreamDelta,
    #[serde(default)]
    pub logprobs: Option<ChoiceLogprobs>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatCompletionStreamDelta {
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: Option<ChatCompletionStreamContent>,
    #[serde(default)]
    function_call: Option<FunctionCallDelta>,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    refusal: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ChatCompletionStreamContent {
    Text(String),
    Parts(Vec<ChatCompletionContentPart>),
}

#[derive(Debug, Default, Deserialize)]
struct FunctionCallDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_json_string")]
    arguments: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct CustomToolCallDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_json_string")]
    input: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ToolCallDelta {
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, rename = "type")]
    pub r#type: Option<String>,
    #[serde(default)]
    pub function: Option<FunctionCallDelta>,
    #[serde(default)]
    pub custom: Option<CustomToolCallDelta>,
}

#[derive(Default)]
struct FunctionCallStreamBuilder {
    name: String,
    arguments: String,
}

#[derive(Default)]
struct CustomToolCallStreamBuilder {
    name: String,
    input: String,
}

#[derive(Default)]
struct ToolCallStreamBuilder {
    id: String,
    r#type: String,
    function: Option<FunctionCallStreamBuilder>,
    custom: Option<CustomToolCallStreamBuilder>,
}

#[derive(Default)]
struct ChatCompletionChoiceStreamBuilder {
    role: Option<String>,
    content_text: String,
    content_parts: Vec<ChatCompletionContentPart>,
    reasoning_content: String,
    refusal: String,
    function_call: Option<FunctionCallStreamBuilder>,
    tool_calls: BTreeMap<usize, ToolCallStreamBuilder>,
    finish_reason: String,
    logprobs: Option<ChoiceLogprobs>,
}

impl ChatCompletionChoiceStreamBuilder {
    fn apply_delta(&mut self, delta: ChatCompletionStreamDelta) {
        if let Some(role) = delta.role {
            self.role = Some(role);
        }
        if let Some(content) = delta.content {
            match content {
                ChatCompletionStreamContent::Text(text) => self.content_text.push_str(&text),
                ChatCompletionStreamContent::Parts(parts) => self.content_parts.extend(parts),
            }
        }
        if let Some(reasoning_content) = delta.reasoning_content {
            self.reasoning_content.push_str(&reasoning_content);
        }
        if let Some(refusal) = delta.refusal {
            self.refusal.push_str(&refusal);
        }
        if let Some(function_call) = delta.function_call {
            let builder = self
                .function_call
                .get_or_insert_with(FunctionCallStreamBuilder::default);
            if let Some(name) = function_call.name {
                builder.name.push_str(&name);
            }
            if let Some(arguments) = function_call.arguments {
                builder.arguments.push_str(&arguments);
            }
        }
        if let Some(tool_calls) = delta.tool_calls {
            for tool_call in tool_calls {
                let builder = self.tool_calls.entry(tool_call.index).or_default();
                if let Some(id) = tool_call.id {
                    builder.id = id;
                }
                if let Some(r#type) = tool_call.r#type {
                    builder.r#type = r#type;
                }
                if let Some(function) = tool_call.function {
                    let function_builder = builder
                        .function
                        .get_or_insert_with(FunctionCallStreamBuilder::default);
                    if let Some(name) = function.name {
                        function_builder.name.push_str(&name);
                    }
                    if let Some(arguments) = function.arguments {
                        function_builder.arguments.push_str(&arguments);
                    }
                }
                if let Some(custom) = tool_call.custom {
                    let custom_builder = builder
                        .custom
                        .get_or_insert_with(CustomToolCallStreamBuilder::default);
                    if let Some(name) = custom.name {
                        custom_builder.name.push_str(&name);
                    }
                    if let Some(input) = custom.input {
                        custom_builder.input.push_str(&input);
                    }
                }
            }
        }
    }

    fn into_choice(self, index: usize) -> Choice {
        let mut message = Map::new();
        message.insert(
            "role".to_string(),
            Json::String(self.role.unwrap_or_else(|| "assistant".to_string())),
        );

        if self.content_parts.is_empty() {
            message.insert("content".to_string(), Json::String(self.content_text));
        } else {
            let mut parts = Vec::new();
            if !self.content_text.is_empty() {
                parts.push(json!({"type": "text", "text": self.content_text}));
            }
            parts.extend(
                self.content_parts
                    .into_iter()
                    .map(|part| serde_json::to_value(part).unwrap_or(Json::Null)),
            );
            message.insert("content".to_string(), Json::Array(parts));
        }

        if !self.reasoning_content.is_empty() {
            message.insert(
                "reasoning_content".to_string(),
                Json::String(self.reasoning_content),
            );
        }
        if !self.refusal.is_empty() {
            message.insert("refusal".to_string(), Json::String(self.refusal));
        }
        if let Some(function_call) = self.function_call {
            message.insert(
                "function_call".to_string(),
                json!(Function {
                    name: function_call.name,
                    arguments: function_call.arguments,
                }),
            );
        }

        let tool_calls = self
            .tool_calls
            .into_values()
            .map(|tool_call| ToolCallOutput {
                id: tool_call.id,
                r#type: if tool_call.r#type.is_empty() {
                    "function".to_string()
                } else {
                    tool_call.r#type
                },
                function: tool_call.function.map(|function| Function {
                    name: function.name,
                    arguments: function.arguments,
                }),
                custom: tool_call.custom.map(|custom| CustomToolCall {
                    name: custom.name,
                    input: custom.input,
                }),
            })
            .collect::<Vec<_>>();
        if !tool_calls.is_empty() {
            message.insert("tool_calls".to_string(), json!(tool_calls));
        }

        Choice {
            index,
            message: Json::Object(message),
            logprobs: self.logprobs,
            finish_reason: self.finish_reason,
            parsed_message: None,
        }
    }
}

fn is_retryable_stream_error_kind(kind: Option<&str>) -> bool {
    matches!(
        kind,
        Some("server_error" | "rate_limit_exceeded" | "rate_limit_error" | "too_many_requests")
    )
}

fn chat_completion_response_from_stream_chunks(
    model_name: &str,
    chunks: Vec<ChatCompletionStreamChunk>,
    done: bool,
) -> Result<CompletionResponse, BoxError> {
    let mut id = String::new();
    let mut object = String::new();
    let mut created = 0;
    let mut model = String::new();
    let mut usage = Usage::default();
    let mut service_tier = None;
    let mut system_fingerprint = None;
    let mut choices = BTreeMap::<usize, ChatCompletionChoiceStreamBuilder>::new();

    for chunk in chunks {
        if let Some(error) = chunk.error {
            // OpenAI reports server errors by `type` with a null `code`.
            let retryable = ["code", "type"]
                .into_iter()
                .any(|key| is_retryable_stream_error_kind(error.get(key).and_then(Json::as_str)));
            return Err(Box::new(
                super::ModelError::new(format!(
                    "Completion stream failed, model: {model_name}, error: {error}"
                ))
                .with_retryable(retryable),
            ));
        }
        if id.is_empty() {
            id = chunk.id;
        }
        if object.is_empty() {
            object = chunk.object;
        }
        if created == 0 {
            created = chunk.created;
        }
        if model.is_empty() {
            model = chunk.model;
        }
        if let Some(chunk_usage) = chunk.usage {
            usage = chunk_usage;
        }
        if chunk.service_tier.is_some() {
            service_tier = chunk.service_tier;
        }
        if chunk.system_fingerprint.is_some() {
            system_fingerprint = chunk.system_fingerprint;
        }

        for choice in chunk.choices {
            let builder = choices.entry(choice.index).or_default();
            builder.apply_delta(choice.delta);
            if let Some(logprobs) = choice.logprobs {
                builder.logprobs = Some(logprobs);
            }
            if let Some(finish_reason) = choice.finish_reason {
                builder.finish_reason = finish_reason;
            }
        }
    }

    if choices.is_empty() {
        return Err("No streamed completion choice".into());
    }
    if !done
        && choices
            .values()
            .any(|choice| choice.finish_reason.is_empty())
    {
        return Err(Box::new(
            super::ModelError::new(format!(
                "Completion stream ended before finish_reason or [DONE], model: {model_name}"
            ))
            .with_retryable(true),
        ));
    }
    if object == "chat.completion.chunk" || object.is_empty() {
        object = "chat.completion".to_string();
    }

    let mut response = CompletionResponse {
        id,
        object,
        created,
        model,
        choices: choices
            .into_iter()
            .map(|(index, choice)| choice.into_choice(index))
            .collect(),
        service_tier,
        system_fingerprint,
        usage,
    };
    response.parse_output();
    Ok(response)
}

fn responses_response_from_stream_events(
    model_name: &str,
    events: Vec<types::StreamEvent>,
) -> Result<types::CompletionResponse, BoxError> {
    let mut last_response = None;
    let mut terminal = false;
    let mut output_items = BTreeMap::<usize, types::MessageItem>::new();

    for event in events {
        match event {
            types::StreamEvent::ResponseCreated { response }
            | types::StreamEvent::ResponseInProgress { response } => {
                last_response = Some(response);
            }
            types::StreamEvent::ResponseCompleted { response }
            | types::StreamEvent::ResponseFailed { response }
            | types::StreamEvent::ResponseIncomplete { response } => {
                terminal = true;
                last_response = Some(response);
            }
            types::StreamEvent::Error {
                code,
                error_type,
                message,
            } => {
                let retryable = [code.as_deref(), error_type.as_deref()]
                    .into_iter()
                    .any(is_retryable_stream_error_kind);
                let detail = match (error_type.as_deref(), code.as_deref()) {
                    (Some(error_type), Some(code)) if error_type != code => {
                        format!("type: {error_type}, code: {code}")
                    }
                    (_, Some(code)) => format!("code: {code}"),
                    (Some(error_type), None) => format!("type: {error_type}"),
                    (None, None) => "code: unknown".to_string(),
                };
                return Err(Box::new(
                    super::ModelError::new(format!(
                        "Completion stream failed, model: {model_name}, {detail}, message: {message}"
                    ))
                    .with_retryable(retryable),
                ));
            }
            types::StreamEvent::ResponseOutputItemDone { output_index, item } => {
                output_items.insert(output_index, item);
            }
            _ => {}
        }
    }

    let mut response = last_response.ok_or("No streamed completion response")?;
    if !terminal {
        return Err(Box::new(
            super::ModelError::new(format!(
                "Completion stream ended before a terminal response, model: {model_name}"
            ))
            .with_retryable(true),
        ));
    }
    if response.output.is_empty() && !output_items.is_empty() {
        // Fill both representations in one pass instead of serializing the
        // typed items and re-parsing them right back in `parse_output`.
        for item in output_items.into_values() {
            response
                .output
                .push(serde_json::to_value(&item).unwrap_or(Json::Null));
            response.parsed_output.push(item);
        }
    } else {
        response.parse_output();
    }
    Ok(response)
}

#[derive(Debug, Default, Deserialize, Serialize)]
pub struct ChoiceLogprobs {
    #[serde(default)]
    pub content: Vec<ChatCompletionTokenLogprob>,
    #[serde(default)]
    pub refusal: Vec<ChatCompletionTokenLogprob>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ChatCompletionTokenLogprob {
    pub token: String,
    #[serde(default)]
    pub bytes: Option<Vec<u8>>,
    pub logprob: f64,
    #[serde(default)]
    pub top_logprobs: Vec<ChatCompletionTopLogprob>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ChatCompletionTopLogprob {
    pub token: String,
    #[serde(default)]
    pub bytes: Option<Vec<u8>>,
    pub logprob: f64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct MessageOutput {
    #[serde(default)]
    pub role: String,

    #[serde(default)]
    pub content: ChatCompletionMessageContent,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MessageAnnotation>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<ChatCompletionAudio>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<Function>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none", alias = "reasoning")]
    pub reasoning_content: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallOutput>>,
}

impl MessageOutput {
    fn refusal(&self) -> Option<&str> {
        self.refusal.as_deref().or_else(|| self.content.refusal())
    }

    fn has_refusal(&self) -> bool {
        self.refusal().is_some()
    }

    fn has_output(&self) -> bool {
        !self.content.is_empty()
            || self.reasoning_content.is_some()
            || self.function_call.is_some()
            || self
                .tool_calls
                .as_ref()
                .map(|v| !v.is_empty())
                .unwrap_or(false)
    }
}

fn file_data_content_part(file_uri: String, mime_type: Option<String>) -> ContentPart {
    if let Some((data, mime_type)) = inline_data_from_data_url(&file_uri) {
        ContentPart::InlineData { mime_type, data }
    } else {
        ContentPart::FileData {
            file_uri,
            mime_type,
        }
    }
}

fn chat_completion_content_part_into(part: ChatCompletionContentPart) -> Option<ContentPart> {
    match part {
        ChatCompletionContentPart::Text { text } => Some(ContentPart::Text { text }),
        ChatCompletionContentPart::ImageUrl { image_url } => {
            Some(file_data_content_part(image_url.url, None))
        }
        ChatCompletionContentPart::InputAudio { input_audio } => {
            let mime_type = Some(format!("audio/{}", input_audio.format));
            Some(file_data_content_part(input_audio.data, mime_type))
        }
        ChatCompletionContentPart::File { file } => {
            let FileContent {
                file_data,
                file_id,
                filename,
            } = file;
            if let Some(file_data) = file_data {
                Some(file_data_content_part(file_data, None))
            } else {
                let mut fields = Map::new();
                if let Some(file_id) = file_id {
                    fields.insert("file_id".into(), file_id.into());
                }
                if let Some(filename) = filename {
                    fields.insert("filename".into(), filename.into());
                }
                if fields.is_empty() {
                    None
                } else {
                    Some(ContentPart::Any(json!({
                        "type": "file",
                        "file": fields,
                    })))
                }
            }
        }
        ChatCompletionContentPart::Refusal { refusal } => Some(ContentPart::Any(json!({
            "type": "refusal",
            "refusal": refusal,
        }))),
        ChatCompletionContentPart::Any(value) => Some(ContentPart::Any(value)),
    }
}

fn chat_completion_content_into_parts(content: ChatCompletionMessageContent) -> Vec<ContentPart> {
    match content {
        ChatCompletionMessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![ContentPart::Text { text }]
            }
        }
        ChatCompletionMessageContent::Parts(parts) => parts
            .into_iter()
            .filter_map(chat_completion_content_part_into)
            .collect(),
    }
}

impl From<MessageOutput> for Message {
    fn from(msg: MessageOutput) -> Self {
        let mut content = Vec::new();
        content.extend(chat_completion_content_into_parts(msg.content));
        if let Some(reasoning_content) = msg.reasoning_content {
            content.push(ContentPart::Reasoning {
                text: reasoning_content,
            });
        }
        if let Some(function_call) = msg.function_call {
            content.push(ContentPart::ToolCall {
                name: function_call.name,
                args: parse_tool_arguments(&function_call.arguments),
                call_id: None,
            });
        }
        if let Some(tool_calls) = msg.tool_calls {
            for tc in tool_calls {
                let ToolCallOutput {
                    id,
                    r#type,
                    function,
                    custom,
                } = tc;
                match (function, custom) {
                    (Some(function), _) => content.push(ContentPart::ToolCall {
                        name: function.name,
                        args: parse_tool_arguments(&function.arguments),
                        call_id: Some(id),
                    }),
                    (None, Some(custom)) => {
                        let CustomToolCall { name, input } = custom;
                        let args = match serde_json::from_str(&input) {
                            Ok(args) => args,
                            Err(_) => Json::String(input),
                        };
                        content.push(ContentPart::ToolCall {
                            name,
                            args,
                            call_id: Some(id),
                        });
                    }
                    (None, None) => content.push(ContentPart::Any(json!({
                        "id": id,
                        "type": r#type,
                    }))),
                }
            }
        }
        Self {
            role: msg.role,
            content,
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MessageAnnotation {
    #[serde(rename = "type")]
    pub r#type: String,
    #[serde(flatten)]
    pub fields: Map<String, Json>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ChatCompletionAudio {
    pub id: String,
    #[serde(default)]
    pub data: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    #[serde(default)]
    pub transcript: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ToolCallOutput {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<Function>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom: Option<CustomToolCall>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDefinition {
    Function { function: FunctionDefinition },
    Custom { custom: CustomToolDefinition },
}

impl From<FunctionDefinition> for ToolDefinition {
    fn from(f: FunctionDefinition) -> Self {
        Self::Function {
            function: f.normalize_strict_parameters(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CustomToolDefinition {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<CustomToolFormat>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum CustomToolFormat {
    Text,
    Grammar { grammar: Json },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CustomToolCall {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_json_string")]
    pub input: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Function {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_json_string")]
    pub arguments: String,
}

/// Completion model implementation for OpenAI API
#[derive(Clone)]
pub struct CompletionModel {
    client: Client,
    default_request: ChatCompletionRequest,
    pub model: String,
}

impl CompletionModel {
    /// Creates a new completion model instance
    ///
    /// # Arguments
    /// * `client` - OpenAI client instance
    /// * `model` - Name of the completion model
    pub fn new(client: Client, model: &str) -> Self {
        Self {
            client,
            model: model.to_string(),
            default_request: ChatCompletionRequest {
                store: Some(false),
                ..Default::default()
            },
        }
    }

    /// Sets whether the completion request should run in streaming mode
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.default_request.stream = Some(stream);
        self
    }

    /// Sets the default reasoning effort for compatible models
    pub fn with_effort(mut self, effort: Option<ModelEffort>) -> Self {
        if let Some(effort) = effort {
            self.default_request.reasoning_effort = Some(effort.into());
        }
        self
    }

    /// Sets a default request template for the model
    ///
    /// Setting only `max_tokens` opts into that legacy budget field. Otherwise
    /// per-request output budgets use `max_completion_tokens` (except DeepSeek).
    pub fn with_default_request(mut self, req: ChatCompletionRequest) -> Self {
        self.default_request = req;
        self
    }
}

impl CompletionFeaturesDyn for CompletionModel {
    fn model_name(&self) -> String {
        self.model.clone()
    }

    fn completion(&self, mut req: CompletionRequest) -> BoxPinFut<Result<AgentOutput, BoxError>> {
        let model = self.model.clone();
        let client = self.client.clone();
        let mut r = self.default_request.clone();
        r.model = model.clone();

        Box::pin(async move {
            assign_tool_call_ids(&mut req);
            drive_completion::<CompletionModel>(model, move |path| client.post(path), r, req).await
        })
    }
}

impl WireFormat for CompletionModel {
    type Request = ChatCompletionRequest;
    type Response = CompletionResponse;
    type StreamItem = ChatCompletionStreamChunk;
    fn observe(item: &Self::StreamItem, sink: &mut impl FnMut(super::CompletionText<'_>)) {
        use super::CompletionText::*;
        for choice in item.choices.iter().filter(|choice| choice.index == 0) {
            let delta = &choice.delta;
            if delta.function_call.is_some()
                || delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
            {
                sink(Suppress);
                continue;
            }
            match &delta.content {
                Some(ChatCompletionStreamContent::Text(s)) if !s.is_empty() => sink(Delta(s)),
                Some(ChatCompletionStreamContent::Parts(parts)) => {
                    for part in parts {
                        if let ChatCompletionContentPart::Text { text } = part
                            && !text.is_empty()
                        {
                            sink(Delta(text));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn set_instructions(r: &mut Self::Request, instructions: String) {
        // Instructions ride in the message container itself, ahead of the
        // raw-history append, so the skip point excludes them.
        r.messages.push(json!(MessageInput {
            role: "system".into(),
            content: instructions.into(),
            ..Default::default()
        }));
    }

    fn append_raw_history(r: &mut Self::Request, mut raw_history: Vec<Json>) -> usize {
        r.messages.append(&mut raw_history);
        r.messages.len()
    }

    fn push_message(r: &mut Self::Request, msg: Message, _model: &str) -> Result<(), BoxError> {
        for input in to_message_inputs(&msg)? {
            r.messages.push(serde_json::to_value(input)?);
        }
        Ok(())
    }

    fn apply_sampling(
        r: &mut Self::Request,
        options: SamplingOptions,
        _model: &str,
    ) -> Result<(), BoxError> {
        if let Some(temperature) = options.temperature {
            r.temperature = Some(temperature);
        }
        if let Some(max_tokens) = options.max_output_tokens {
            // An explicitly configured legacy field is an opt-in for compatible
            // endpoints that have not adopted max_completion_tokens.
            if (r.max_tokens.is_some() && r.max_completion_tokens.is_none())
                || r.model.starts_with("deepseek")
            {
                r.max_tokens = Some(max_tokens as u64);
                r.max_completion_tokens = None;
            } else {
                r.max_completion_tokens = Some(max_tokens as u64);
                r.max_tokens = None;
            }
        }
        if let Some(effort) = options.effort {
            r.reasoning_effort = Some(effort.into());
        }
        if let Some(output_schema) = options.output_schema {
            // The Chat Completions API requires the `json_schema` field to be
            // a `{name, schema, strict?}` wrapper, not a bare JSON schema.
            // Mirror the v2 (Responses) path so structured-output requests are
            // well-formed on the Chat path too.
            let json_schema = serde_json::to_value(JsonSchemaResponseFormat {
                name: "structured_output".to_string(),
                description: None,
                schema: normalize_strict_schema(output_schema)
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
                strict: Some(true),
            })?;
            r.response_format = Some(ResponseFormat::JsonSchema { json_schema });
        }
        if let Some(stop) = options.stop {
            r.stop = Some(Stop::Strings(stop));
        }
        Ok(())
    }

    fn apply_tools(r: &mut Self::Request, tools: Vec<FunctionDefinition>, required: bool) {
        r.tools = tools.into_iter().map(ToolDefinition::from).collect();
        if !r.model.starts_with("deepseek") {
            r.tool_choice = Some(if required {
                ChatCompletionToolChoice::Mode(ChatCompletionToolChoiceMode::Required)
            } else {
                ChatCompletionToolChoice::Mode(ChatCompletionToolChoiceMode::Auto)
            });
        }
    }

    fn finalize_request(r: &mut Self::Request) -> Result<(), BoxError> {
        if r.max_completion_tokens.is_some() {
            r.max_tokens = None;
        }
        // Real OpenAI streaming omits usage unless `stream_options.include_usage`
        // is requested, which would leave billing and context budgeting at 0.
        if r.stream == Some(true) && r.stream_options.is_none() {
            r.stream_options = Some(ChatCompletionStreamOptions {
                include_usage: Some(true),
                ..Default::default()
            });
        }
        Ok(())
    }

    fn is_stream(r: &Self::Request) -> bool {
        r.stream == Some(true)
    }

    fn endpoint(_r: &Self::Request, _model: &str) -> String {
        "/chat/completions".to_string()
    }

    fn aggregate_stream(
        model: &str,
        items: Vec<Self::StreamItem>,
        done: bool,
    ) -> Result<Self::Response, BoxError> {
        chat_completion_response_from_stream_chunks(model, items, done)
    }

    fn parse_response(
        model: &str,
        data: &[u8],
    ) -> Result<(Self::Response, Option<Json>), BoxError> {
        match serde_json::from_slice::<CompletionResponse>(data) {
            Ok(mut res) => {
                res.parse_output();
                Ok((res, None))
            }
            Err(err) => Err(format!(
                "Invalid completion response, model: {}, error: {}, body: {}",
                model,
                err,
                super::error_body_excerpt(data)
            )
            .into()),
        }
    }

    fn maybe_failed(res: &Self::Response) -> bool {
        res.maybe_failed()
    }

    fn sent_messages(mut r: Self::Request, skip_raw: usize) -> Vec<Json> {
        if skip_raw > 0 {
            r.messages.drain(0..skip_raw);
        }
        r.messages
    }

    fn into_output(
        res: Self::Response,
        sent_messages: Vec<Json>,
        chat_history: Vec<Message>,
        _assistant_raw_message: Option<Json>,
    ) -> Result<AgentOutput, BoxError> {
        res.try_into(sent_messages, chat_history)
    }
}

/// Completion model implementation for OpenAI API
#[derive(Clone)]
pub struct CompletionModelV2 {
    client: Client,
    /// Default request template
    default_request: types::CompletionRequest,
    pub model: String,
}

impl CompletionModelV2 {
    /// Creates a new completion model instance
    ///
    /// # Arguments
    /// * `client` - OpenAI client instance
    /// * `model` - Name of the completion model
    pub fn new(client: Client, model: &str) -> Self {
        Self {
            client,
            default_request: types::CompletionRequest {
                model: model.to_string(),
                stream: Some(true),
                additional_parameters: types::AdditionalParameters {
                    store: Some(false),
                    ..Default::default()
                },
                ..Default::default()
            },
            model: model.to_string(),
        }
    }

    /// Retained for source compatibility. The Responses adapter always streams
    /// and aggregates a complete response; this argument has no effect.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.default_request.stream = Some(stream);
        self
    }

    /// Sets the default reasoning effort for compatible models
    pub fn with_effort(mut self, effort: Option<ModelEffort>) -> Self {
        if let Some(effort) = effort {
            let reasoning = self
                .default_request
                .additional_parameters
                .reasoning
                .get_or_insert(types::Reasoning {
                    effort: None,
                    generate_summary: None,
                    summary: None,
                });
            reasoning.effort = Some(effort.into());
        }
        self
    }

    /// Sets a default request template for the model
    pub fn with_default_request(mut self, req: types::CompletionRequest) -> Self {
        self.default_request = req;
        self
    }
}

impl CompletionFeaturesDyn for CompletionModelV2 {
    fn model_name(&self) -> String {
        self.model.clone()
    }

    fn completion(&self, mut req: CompletionRequest) -> BoxPinFut<Result<AgentOutput, BoxError>> {
        let model = self.model.clone();
        let client = self.client.clone();
        let mut r = self.default_request.clone();
        r.model = model.clone();

        Box::pin(async move {
            assign_tool_call_ids(&mut req);
            drive_completion::<CompletionModelV2>(model, move |path| client.post(path), r, req)
                .await
        })
    }
}

/// The OpenAI API routes a request to a prompt cache by `prompt_cache_key`, and
/// ChatGPT's Codex backend by the `session-id` header; the Codex CLI sends the
/// same key as both. Without them, the rounds of one conversation land on
/// unrelated caches and most of a stable prefix is billed again. The
/// instructions and the first input item stay fixed for a conversation, so
/// their digest keeps every round on one cache without a conversation id in the
/// completion request. Neither needs a UUID; the Codex CLI sends other keys too.
fn prompt_cache_key(r: &types::CompletionRequest) -> Option<String> {
    let first = serde_json::to_vec(r.input.first()?).ok()?;
    let mut hasher = Sha256::new();
    hasher.update(r.instructions.as_deref().unwrap_or_default());
    hasher.update([0]);
    hasher.update(first);
    Some(hex::encode(&hasher.finalize()[..16]))
}

impl WireFormat for CompletionModelV2 {
    type Request = types::CompletionRequest;
    type Response = types::CompletionResponse;
    type StreamItem = types::StreamEvent;
    fn observe(item: &Self::StreamItem, sink: &mut impl FnMut(super::CompletionText<'_>)) {
        use super::CompletionText::*;
        match item {
            types::StreamEvent::ResponseOutputTextDelta { delta, .. } if !delta.is_empty() => {
                sink(Delta(delta))
            }
            types::StreamEvent::ResponseOutputItemAdded { item, .. }
            | types::StreamEvent::ResponseOutputItemDone { item, .. }
                if matches!(
                    item,
                    types::MessageItem::FunctionCall { .. }
                        | types::MessageItem::Message {
                            phase: Some(types::MessagePhase::Commentary),
                            ..
                        }
                ) =>
            {
                sink(Suppress)
            }
            _ => {}
        }
    }

    fn set_instructions(r: &mut Self::Request, instructions: String) {
        r.instructions = Some(instructions);
    }

    fn append_raw_history(r: &mut Self::Request, raw_history: Vec<Json>) -> usize {
        for raw in raw_history {
            r.input.extend(types::raw_history_into(raw));
        }
        r.input.len()
    }

    fn push_message(r: &mut Self::Request, msg: Message, _model: &str) -> Result<(), BoxError> {
        r.input.extend(types::message_into(msg));
        Ok(())
    }

    fn apply_sampling(
        r: &mut Self::Request,
        options: SamplingOptions,
        _model: &str,
    ) -> Result<(), BoxError> {
        if let Some(temperature) = options.temperature {
            r.temperature = Some(temperature);
        }
        if let Some(max_tokens) = options.max_output_tokens {
            r.max_output_tokens = Some(max_tokens as u64);
        }
        if let Some(effort) = options.effort {
            let reasoning = r
                .additional_parameters
                .reasoning
                .get_or_insert(types::Reasoning {
                    effort: None,
                    generate_summary: None,
                    summary: None,
                });
            reasoning.effort = Some(effort.into());
        }
        if let Some(output_schema) = options.output_schema {
            r.additional_parameters.text = Some(types::TextConfig::structured_output(
                "structured_output".to_string(),
                output_schema,
            ));
        }
        if options.stop.is_some_and(|stop| !stop.is_empty()) {
            return Err("The OpenAI Responses API does not support stop sequences".into());
        }
        Ok(())
    }

    fn apply_tools(r: &mut Self::Request, tools: Vec<FunctionDefinition>, required: bool) {
        r.tools = tools
            .into_iter()
            .map(|v| {
                let v = v.normalize_strict_parameters();
                types::ToolDefinition::Function {
                    name: v.name,
                    description: if v.description.is_empty() {
                        None
                    } else {
                        Some(v.description)
                    },
                    parameters: v.parameters,
                    strict: v.strict.unwrap_or_default(),
                    defer_loading: None,
                }
            })
            .collect::<Vec<_>>();
        r.tool_choice = Some(if required {
            types::ToolChoice::required()
        } else {
            types::ToolChoice::auto()
        });
    }

    fn finalize_request(r: &mut Self::Request) -> Result<(), BoxError> {
        // The Responses API adapter always streams and never stores responses,
        // regardless of `with_stream` or `with_default_request` overrides.
        r.stream = Some(true);
        r.additional_parameters.store = Some(false);
        if r.additional_parameters.prompt_cache_key.is_none() {
            r.additional_parameters.prompt_cache_key = prompt_cache_key(r);
        }
        Ok(())
    }

    fn request_headers(r: &Self::Request) -> Vec<(&'static str, String)> {
        r.additional_parameters
            .prompt_cache_key
            .iter()
            .map(|key| ("session-id", key.clone()))
            .collect()
    }

    fn is_stream(r: &Self::Request) -> bool {
        r.stream == Some(true)
    }

    fn endpoint(_r: &Self::Request, _model: &str) -> String {
        "/responses".to_string()
    }

    fn aggregate_stream(
        model: &str,
        items: Vec<Self::StreamItem>,
        _done: bool,
    ) -> Result<Self::Response, BoxError> {
        responses_response_from_stream_events(model, items)
    }

    fn parse_response(
        model: &str,
        data: &[u8],
    ) -> Result<(Self::Response, Option<Json>), BoxError> {
        match serde_json::from_slice::<types::CompletionResponse>(data) {
            Ok(mut res) => {
                res.parse_output();
                Ok((res, None))
            }
            Err(err) => Err(format!(
                "Invalid completion response, model: {}, error: {}, body: {}",
                model,
                err,
                super::error_body_excerpt(data)
            )
            .into()),
        }
    }

    fn maybe_failed(res: &Self::Response) -> bool {
        res.maybe_failed()
    }

    fn sent_messages(mut r: Self::Request, skip_raw: usize) -> Vec<Json> {
        if skip_raw > 0 {
            r.input.drain(0..skip_raw);
        }
        r.input.into_iter().map(|v| json!(v)).collect()
    }

    fn into_output(
        res: Self::Response,
        sent_messages: Vec<Json>,
        chat_history: Vec<Message>,
        _assistant_raw_message: Option<Json>,
    ) -> Result<AgentOutput, BoxError> {
        res.try_into(sent_messages, chat_history)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::test_support::{no_proxy_client, recorded, spawn_mock_server, sse_headers};
    use http::{HeaderMap, Method, StatusCode};
    use reqwest::header::ACCEPT;
    use serde_json::{Map, json};

    #[test]
    fn completion_budget_supports_an_explicit_legacy_template() {
        for (legacy, modern) in [(None, None), (Some(12), None), (Some(12), Some(13))] {
            let mut request = ChatCompletionRequest {
                max_tokens: legacy,
                max_completion_tokens: modern,
                ..Default::default()
            };
            <CompletionModel as WireFormat>::apply_sampling(
                &mut request,
                SamplingOptions {
                    max_output_tokens: Some(99),
                    temperature: None,
                    effort: None,
                    output_schema: None,
                    stop: None,
                },
                "o3",
            )
            .unwrap();
            <CompletionModel as WireFormat>::finalize_request(&mut request).unwrap();
            if legacy.is_some() && modern.is_none() {
                assert_eq!(request.max_tokens, Some(99));
                assert!(request.max_completion_tokens.is_none());
            } else {
                assert_eq!(request.max_completion_tokens, Some(99));
                assert!(request.max_tokens.is_none());
            }
        }
    }

    #[test]
    fn chat_stream_eof_is_not_a_completion_but_done_supports_compatible_providers() {
        for delta in [
            json!({"content":"partial"}),
            json!({"tool_calls":[{
                "index":0,"id":"call","type":"function","function":{"name":"lookup","arguments":"{"}
            }]}),
        ] {
            let chunk =
                || serde_json::from_value(json!({"choices":[{"index":0,"delta":delta}]})).unwrap();
            let err = chat_completion_response_from_stream_chunks("test", vec![chunk()], false)
                .unwrap_err();
            assert!(crate::model::is_retryable_box_error(&err));
        }
        let chunk = serde_json::from_value(
            json!({"choices":[{"index":0,"delta":{"role":"assistant","content":"complete"}}]}),
        )
        .unwrap();
        let output = chat_completion_response_from_stream_chunks("test", vec![chunk], true)
            .unwrap()
            .try_into(vec![], vec![])
            .unwrap();
        assert_eq!(output.content, "complete");
        assert!(output.failed_reason.is_none());
        for (error, retryable) in [
            (json!({"code":"server_error","message":"retry"}), true),
            (
                json!({"type":"server_error","code":null,"message":"retry"}),
                true,
            ),
            (
                json!({"type":"too_many_requests","code":null,"message":"retry"}),
                true,
            ),
            (
                json!({"type":"invalid_request_error","code":null,"message":"bad"}),
                false,
            ),
        ] {
            let chunk = serde_json::from_value(json!({ "error": error })).unwrap();
            let err =
                chat_completion_response_from_stream_chunks("gpt-chat-test", vec![chunk], true)
                    .unwrap_err();
            assert!(err.to_string().contains("model: gpt-chat-test"), "{err}");
            assert_eq!(crate::model::is_retryable_box_error(&err), retryable);
        }
    }

    #[tokio::test]
    async fn responses_reject_unsupported_stop_sequences_before_connecting() {
        let model =
            Client::new_with_client("fake", Some("http://127.0.0.1:1".into()), no_proxy_client())
                .completion_model_v2("test");
        let error = model
            .completion(CompletionRequest {
                prompt: "hi".into(),
                stop: Some(vec!["END".into()]),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not support stop sequences")
        );
    }

    #[tokio::test]
    async fn adapters_pair_foreign_idless_tool_history_and_preserve_native_prefix() {
        for responses in [false, true] {
            let body = if responses {
                format!(
                    "data: {}\n\n",
                    json!({"type":"response.completed","response":{"id":"r","created_at":1,"model":"test","output":[],"status":"completed"}})
                )
            } else {
                json!({"id":"r","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}).to_string()
            };
            let (endpoint, state) = spawn_mock_server(
                StatusCode::OK,
                if responses {
                    sse_headers()
                } else {
                    HeaderMap::new()
                },
                body,
            )
            .await;
            let client = Client::new_with_client("fake", Some(endpoint), no_proxy_client());
            let model: Box<dyn CompletionFeaturesDyn> = if responses {
                Box::new(client.completion_model_v2("test"))
            } else {
                Box::new(client.completion_model("test"))
            };
            let prefix = if responses {
                json!({"type":"message","role":"user","content":[{"type":"input_text","text":"original"}]})
            } else {
                json!({"role":"user","content":"original"})
            };
            let call = |id: Option<&str>| ContentPart::ToolCall {
                name: "lookup".into(),
                args: json!({}),
                call_id: id.map(str::to_string),
            };
            let result = |id: Option<&str>| ContentPart::ToolOutput {
                name: "lookup".into(),
                output: json!("ok"),
                call_id: id.map(str::to_string),
                is_error: None,
                remote_id: None,
            };
            model
                .completion(CompletionRequest {
                    raw_history: vec![prefix.clone()],
                    chat_history: vec![Message {
                        role: "assistant".into(),
                        content: vec![call(None), call(None), call(Some("keep"))],
                        ..Default::default()
                    }],
                    role: Some("tool".into()),
                    content: vec![result(None), result(None), result(Some("keep"))],
                    ..Default::default()
                })
                .await
                .unwrap();
            let request: Json = serde_json::from_slice(&recorded(&state).body).unwrap();
            let messages = if responses {
                &request["input"]
            } else {
                &request["messages"]
            };
            assert_eq!(messages[0], prefix);
            let (ids, results): (Vec<_>, Vec<_>) = if responses {
                (
                    (1..=3).map(|i| messages[i]["call_id"].clone()).collect(),
                    (4..=6).map(|i| messages[i]["call_id"].clone()).collect(),
                )
            } else {
                (
                    (0..3)
                        .map(|i| messages[1]["tool_calls"][i]["id"].clone())
                        .collect(),
                    (2..=4)
                        .map(|i| messages[i]["tool_call_id"].clone())
                        .collect(),
                )
            };
            assert_eq!(ids, results);
            assert_ne!(ids[0], ids[1]);
            assert!(!ids[0].as_str().unwrap().is_empty());
            assert_eq!(ids[2], "keep");
        }
    }

    #[test]
    fn client_defaults_usage_display_service_tier_and_effort_mappings() {
        let client = Client::new("test-key", Some(String::new()));
        assert_eq!(client.endpoint, API_BASE_URL);
        assert_eq!(client.completion_model("").model, DEFAULT_COMPLETION_MODEL);
        assert_eq!(
            client.completion_model_v2("").model,
            DEFAULT_COMPLETION_MODEL
        );
        assert_eq!(
            Usage {
                prompt_tokens: 3,
                completion_tokens: 5,
                ..Default::default()
            }
            .to_string(),
            "Prompt tokens: 3, completion tokens: 5"
        );

        for (tier, text) in [
            (ServiceTier::Auto, "auto"),
            (ServiceTier::Default, "default"),
            (ServiceTier::Flex, "flex"),
            (ServiceTier::Scale, "scale"),
            (ServiceTier::Priority, "priority"),
            (ServiceTier::Other("custom".to_string()), "custom"),
        ] {
            assert_eq!(serde_json::to_value(&tier).unwrap(), json!(text));
            let parsed: ServiceTier = serde_json::from_value(json!(text)).unwrap();
            assert_eq!(parsed, tier);
        }

        assert_eq!(
            ReasoningEffort::from(ModelEffort::Minimal),
            ReasoningEffort::Low
        );
        assert_eq!(
            ReasoningEffort::from(ModelEffort::Medium),
            ReasoningEffort::Medium
        );
        assert_eq!(
            ReasoningEffort::from(ModelEffort::Max),
            ReasoningEffort::XHigh
        );
        assert_eq!(
            serde_json::to_value(types::ReasoningEffort::from(ModelEffort::Minimal)).unwrap(),
            json!("low")
        );
        assert_eq!(
            serde_json::to_value(types::ReasoningEffort::from(ModelEffort::Low)).unwrap(),
            json!("low")
        );
        assert_eq!(
            serde_json::to_value(types::ReasoningEffort::from(ModelEffort::High)).unwrap(),
            json!("high")
        );
    }

    #[test]
    fn chat_media_inputs_use_provider_encodings() {
        let msg = Message {
            role: "user".into(),
            content: vec![
                ContentPart::FileData {
                    file_uri: "https://example.test/image.png".into(),
                    mime_type: Some("image/png".into()),
                },
                ContentPart::InlineData {
                    mime_type: "audio/mpeg".into(),
                    data: vec![7, 8, 9].into(),
                },
                ContentPart::FileData {
                    file_uri: "data:audio/wav;base64,AQID".into(),
                    mime_type: Some("audio/wav".into()),
                },
                ContentPart::InlineData {
                    mime_type: "application/pdf".into(),
                    data: b"%PDF-1.4".to_vec().into(),
                },
                ContentPart::FileData {
                    file_uri: "https://example.test/video.mp4".into(),
                    mime_type: Some("video/mp4".into()),
                },
            ],
            ..Default::default()
        };
        let value = serde_json::to_value(to_message_inputs(&msg).unwrap()).unwrap();
        let parts = &value[0]["content"];
        assert_eq!(
            parts[0]["image_url"]["url"],
            "https://example.test/image.png"
        );
        assert_eq!(
            parts[1]["input_audio"],
            json!({"format":"mp3", "data":"BwgJ"})
        );
        assert_eq!(
            parts[2]["input_audio"],
            json!({"format":"wav", "data":"AQID"})
        );
        assert_eq!(
            parts[3]["file"],
            json!({"filename":"attachment.pdf", "file_data":"data:application/pdf;base64,JVBERi0xLjQ="})
        );
        // OpenAI rejects video, but compatible providers accept `video_url`.
        assert_eq!(
            parts[4],
            json!({"type":"video_url", "video_url":{"url":"https://example.test/video.mp4"}})
        );

        for (mime, uri) in [
            ("audio/wav", "https://example.test/audio.wav"),
            ("application/pdf", "https://example.test/file.pdf"),
            ("audio/ogg", "data:audio/ogg;base64,AQID"),
        ] {
            let msg = Message {
                role: "user".into(),
                content: vec![ContentPart::FileData {
                    file_uri: uri.into(),
                    mime_type: Some(mime.into()),
                }],
                ..Default::default()
            };
            assert!(to_message_inputs(&msg).is_err(), "{mime}");
        }
    }

    #[test]
    fn chat_completion_stream_builder_handles_parts_refusals_and_legacy_calls() {
        let chunks = vec![
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_stream_extended",
                "object": "chat.completion.chunk",
                "created": 1741569955,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Part "}],
                        "reasoning": "think ",
                        "refusal": "no",
                        "function_call": {"name": "legacy", "arguments": "{\"x\""},
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_fn",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{\"q\""}
                        }, {
                            "index": 1,
                            "id": "call_custom",
                            "type": "custom",
                            "custom": {"name": "sql", "input": "select"}
                        }]
                    },
                    "finish_reason": null
                }]
            }))
            .unwrap(),
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_stream_extended",
                "object": "chat.completion.chunk",
                "created": 1741569955,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "content": "tail",
                        "reasoning_content": "again",
                        "function_call": {"arguments": ":1}"},
                        "tool_calls": [{
                            "index": 0,
                            "function": {"arguments": ":\"anda\"}"}
                        }, {
                            "index": 1,
                            "custom": {"input": " 1"}
                        }]
                    },
                    "finish_reason": "stop"
                }],
                "service_tier": "priority",
                "system_fingerprint": "fp_stream"
            }))
            .unwrap(),
        ];

        let response = chat_completion_response_from_stream_chunks("test", chunks, false).unwrap();
        assert_eq!(response.service_tier, Some(ServiceTier::Priority));
        assert_eq!(response.system_fingerprint.as_deref(), Some("fp_stream"));
        let choice = &response.choices[0];
        assert_eq!(choice.finish_reason, "stop");
        assert_eq!(choice.message["content"][0]["text"], "tail");
        assert_eq!(choice.message["content"][1]["text"], "Part ");
        assert_eq!(choice.message["reasoning_content"], "think again");
        assert_eq!(choice.message["refusal"], "no");
        assert_eq!(choice.message["function_call"]["name"], "legacy");
        assert_eq!(choice.message["function_call"]["arguments"], "{\"x\":1}");
        assert_eq!(
            choice.message["tool_calls"][0]["function"]["name"],
            "lookup"
        );
        assert_eq!(
            choice.message["tool_calls"][0]["function"]["arguments"],
            "{\"q\":\"anda\"}"
        );
        assert_eq!(
            choice.message["tool_calls"][1]["custom"]["input"],
            "select 1"
        );

        assert!(
            chat_completion_response_from_stream_chunks("test", Vec::new(), false)
                .unwrap_err()
                .to_string()
                .contains("No streamed completion choice")
        );
    }

    #[test]
    fn response_v2_defaults_to_streaming_stateless_requests() {
        let model =
            Client::new("test-key", Some("http://localhost".into())).completion_model_v2("gpt-5.5");

        assert_eq!(model.default_request.stream, Some(true));
        assert_eq!(
            model.default_request.additional_parameters.store,
            Some(false)
        );
    }

    #[test]
    fn chat_completion_model_applies_default_effort() {
        let model = Client::new("test-key", Some("http://localhost".into()))
            .completion_model("deepseek-reasoner")
            .with_effort(Some(ModelEffort::High));

        assert_eq!(
            model.default_request.reasoning_effort,
            Some(ReasoningEffort::High)
        );
    }

    #[test]
    fn response_completion_model_applies_default_effort() {
        let model = Client::new("test-key", Some("http://localhost".into()))
            .completion_model_v2("gpt-5.5")
            .with_effort(Some(ModelEffort::Max));

        let reasoning = model
            .default_request
            .additional_parameters
            .reasoning
            .as_ref()
            .expect("reasoning should be configured");
        assert!(matches!(
            reasoning.effort.as_ref(),
            Some(types::ReasoningEffort::XHigh)
        ));
        assert!(reasoning.summary.is_none());
    }

    #[tokio::test]
    async fn chat_completion_model_posts_request_and_parses_non_stream_response() {
        let body = serde_json::to_vec(&json!({
            "id": "chatcmpl_test",
            "object": "chat.completion",
            "created": 1741569952,
            "model": "gpt-test",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello from chat"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 3}
            }
        }))
        .unwrap();
        let (endpoint, state) = spawn_mock_server(StatusCode::OK, HeaderMap::new(), body).await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model("gpt-test")
            .with_stream(false);

        let output = model
            .completion(CompletionRequest {
                instructions: "system rules".into(),
                prompt: "say hello".into(),
                temperature: Some(0.2),
                max_output_tokens: Some(64),
                output_schema: Some(json!({"type": "object"})),
                stop: Some(vec!["END".into()]),
                effort: Some(ModelEffort::Low),
                tool_choice_required: true,
                tools: vec![FunctionDefinition {
                    name: "lookup".into(),
                    description: "Lookup docs".into(),
                    parameters: json!({"type": "object", "properties": {}}),
                    strict: Some(true),
                }],
                ..Default::default()
            })
            .await
            .unwrap();

        assert_eq!(output.content, "hello from chat");
        assert_eq!(output.model.as_deref(), Some("gpt-test"));
        assert_eq!(output.usage.input_tokens, 10);
        assert_eq!(output.usage.cached_tokens, 3);
        assert_eq!(output.chat_history.len(), 2);

        let req = recorded(&state);
        assert_eq!(req.method, Method::POST);
        assert_eq!(req.uri.path(), "/chat/completions");
        assert_eq!(
            req.headers.get(http::header::AUTHORIZATION).unwrap(),
            "Bearer test-key"
        );
        assert_ne!(
            req.headers.get(ACCEPT).and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );
        let sent: Json = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(sent["model"], "gpt-test");
        assert_eq!(sent["messages"][0]["role"], "system");
        assert_eq!(sent["messages"][1]["role"], "user");
        assert_eq!(sent["temperature"], 0.2);
        assert_eq!(sent["max_completion_tokens"], 64);
        assert!(sent.get("max_tokens").is_none());
        assert_eq!(sent["stop"], json!(["END"]));
        assert_eq!(sent["reasoning_effort"], "low");
        assert_eq!(sent["response_format"]["type"], "json_schema");
        // The Chat path must wrap the schema as `{name, schema, strict}`.
        assert_eq!(
            sent["response_format"]["json_schema"]["name"],
            "structured_output"
        );
        assert_eq!(sent["response_format"]["json_schema"]["strict"], true);
        assert_eq!(
            sent["response_format"]["json_schema"]["schema"]["type"],
            "object"
        );
        assert_eq!(sent["tool_choice"], "required");
        assert_eq!(sent["tools"][0]["function"]["name"], "lookup");
    }

    #[tokio::test]
    async fn chat_completion_model_reports_http_and_invalid_json_errors() {
        let (endpoint, _) = spawn_mock_server(
            StatusCode::TOO_MANY_REQUESTS,
            HeaderMap::new(),
            "rate limited",
        )
        .await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model("gpt-test")
            .with_stream(false);
        let err = model
            .completion(CompletionRequest {
                prompt: "hello".into(),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Completion failed"));
        assert!(err.to_string().contains("rate limited"));

        let (endpoint, _) = spawn_mock_server(StatusCode::OK, HeaderMap::new(), "not json").await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model("gpt-test")
            .with_stream(false);
        let err = model
            .completion(CompletionRequest {
                prompt: "hello".into(),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Invalid completion response"));
        assert!(err.to_string().contains("not json"));
    }

    #[tokio::test]
    async fn chat_completion_model_streams_sse_chunks() {
        let sse = [
            json!({
                "id": "chatcmpl_stream",
                "object": "chat.completion.chunk",
                "created": 1741569952,
                "model": "gpt-stream",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hel"}
                }]
            }),
            json!({
                "id": "chatcmpl_stream",
                "object": "chat.completion.chunk",
                "created": 1741569952,
                "model": "gpt-stream",
                "choices": [{
                    "index": 0,
                    "delta": {"content": "lo"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            }),
        ]
        .into_iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>()
            + "data: [DONE]\n\n";

        let (endpoint, state) =
            spawn_mock_server(StatusCode::OK, sse_headers(), sse.into_bytes()).await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model("gpt-stream")
            .with_stream(true);

        let output = model
            .completion(CompletionRequest {
                prompt: "stream".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(output.content, "Hello");
        assert_eq!(output.usage.input_tokens, 2);

        let req = recorded(&state);
        assert_eq!(req.uri.path(), "/chat/completions");
        assert_eq!(
            req.headers.get(ACCEPT).and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );
        assert_eq!(
            req.headers
                .get(http::header::ACCEPT_ENCODING)
                .and_then(|v| v.to_str().ok()),
            Some("identity")
        );
        let sent: Json = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(sent["stream"], true);
    }

    #[tokio::test]
    async fn chat_completion_model_builds_history_documents_and_auto_tool_choice() {
        let body = serde_json::to_vec(&json!({
            "id": "chatcmpl_history",
            "object": "chat.completion",
            "created": 1741569958,
            "model": "gpt-history",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "history ok"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }))
        .unwrap();
        let (endpoint, state) = spawn_mock_server(StatusCode::OK, HeaderMap::new(), body).await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model("gpt-history")
            .with_stream(false);

        let output = model
            .completion(
                CompletionRequest {
                    raw_history: vec![json!({"role": "system", "content": "raw history"})],
                    chat_history: vec![Message {
                        role: "assistant".into(),
                        content: vec![ContentPart::Text {
                            text: "prior answer".into(),
                        }],
                        ..Default::default()
                    }],
                    prompt: "current prompt".into(),
                    role: Some("developer".into()),
                    tools: vec![FunctionDefinition {
                        name: "lookup".into(),
                        description: "Lookup docs".into(),
                        parameters: json!({"type": "object"}),
                        strict: Some(false),
                    }],
                    tool_choice_required: false,
                    ..Default::default()
                }
                .context("doc-1".into(), "document body".into()),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "history ok");
        assert_eq!(output.raw_history.len(), 4);

        let req = recorded(&state);
        let sent: Json = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(sent["messages"][0]["role"], "system");
        assert_eq!(sent["messages"][1]["role"], "assistant");
        assert_eq!(sent["messages"][2]["name"], "$system");
        assert_eq!(sent["messages"][3]["role"], "developer");
        assert_eq!(sent["tool_choice"], "auto");
    }

    #[tokio::test]
    async fn responses_completion_model_streams_events_and_forces_streaming() {
        fn response(status: &str) -> Json {
            json!({
                "id": "resp_stream",
                "object": "response",
                "created_at": 1741290958,
                "status": status,
                "error": null,
                "incomplete_details": null,
                "instructions": null,
                "model": "gpt-5.5",
                "output": [],
                "parallel_tool_calls": true,
                "reasoning": {"effort": null, "summary": null},
                "text": {"format": {"type": "text"}},
                "tools": [],
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 2,
                    "total_tokens": 7,
                    "input_tokens_details": {"cached_tokens": 1},
                    "output_tokens_details": {"reasoning_tokens": 0}
                },
                "metadata": {}
            })
        }

        let events = [
            json!({"type": "response.created", "response": response("in_progress")}),
            json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hello from responses"}]
                }
            }),
            json!({"type": "response.completed", "response": response("completed")}),
        ]
        .into_iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>()
            + "data: [DONE]\n\n";

        let (endpoint, state) =
            spawn_mock_server(StatusCode::OK, sse_headers(), events.into_bytes()).await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model_v2("gpt-5.5")
            .with_stream(false);

        let output = model
            .completion(CompletionRequest {
                prompt: "respond".into(),
                max_output_tokens: Some(128),
                temperature: Some(0.1),
                output_schema: Some(json!({"type": "object", "properties": {}})),
                effort: Some(ModelEffort::Medium),
                tool_choice_required: false,
                tools: vec![FunctionDefinition {
                    name: "lookup".into(),
                    description: String::new(),
                    parameters: json!({"type": "object"}),
                    strict: Some(false),
                }],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(output.content, "hello from responses");
        assert_eq!(output.usage.input_tokens, 5);
        assert_eq!(output.usage.cached_tokens, 1);

        let req = recorded(&state);
        assert_eq!(req.uri.path(), "/responses");
        assert_eq!(
            req.headers.get(ACCEPT).and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );
        assert_eq!(
            req.headers
                .get(http::header::ACCEPT_ENCODING)
                .and_then(|v| v.to_str().ok()),
            Some("identity")
        );
        let sent: Json = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(sent["stream"], true);
        assert_eq!(sent["store"], false);
        assert_eq!(sent["max_output_tokens"], 128);
        assert_eq!(sent["temperature"], 0.1);
        assert_eq!(sent["tools"][0]["name"], "lookup");
        assert_eq!(sent["tool_choice"], "auto");
        assert_eq!(sent["text"]["format"]["name"], "structured_output");
        let key = sent["prompt_cache_key"].as_str().unwrap();
        assert_eq!(
            req.headers.get("session-id").and_then(|v| v.to_str().ok()),
            Some(key)
        );
    }

    #[test]
    fn responses_prompt_cache_key_holds_across_rounds_of_one_conversation() {
        type V2 = CompletionModelV2;
        let user = |text: &str| Message {
            role: "user".into(),
            content: vec![text.to_string().into()],
            ..Default::default()
        };
        let mut first = types::CompletionRequest::default();
        V2::set_instructions(&mut first, "rules".into());
        V2::push_message(&mut first, user("find it"), "gpt-5.5").unwrap();
        V2::finalize_request(&mut first).unwrap();
        let key = first
            .additional_parameters
            .prompt_cache_key
            .clone()
            .unwrap();
        assert_eq!(key.len(), 32);
        assert!(key.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(V2::request_headers(&first), [("session-id", key.clone())]);

        // The next round replays this round's raw history and adds a tool result.
        let mut raw_history = V2::sent_messages(first, 0);
        raw_history.push(json!({
            "type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"
        }));
        let mut next = types::CompletionRequest::default();
        V2::set_instructions(&mut next, "rules".into());
        V2::append_raw_history(&mut next, raw_history);
        V2::push_message(&mut next, user("and then?"), "gpt-5.5").unwrap();
        V2::finalize_request(&mut next).unwrap();
        assert_eq!(
            next.additional_parameters.prompt_cache_key,
            Some(key.clone())
        );

        // Another conversation gets another key; a caller-chosen key is kept.
        let mut other = types::CompletionRequest::default();
        V2::set_instructions(&mut other, "rules".into());
        V2::push_message(&mut other, user("something else"), "gpt-5.5").unwrap();
        V2::finalize_request(&mut other).unwrap();
        assert_ne!(other.additional_parameters.prompt_cache_key, Some(key));
        let mut chosen = types::CompletionRequest::default();
        chosen.additional_parameters.prompt_cache_key = Some("mine".into());
        V2::push_message(&mut chosen, user("find it"), "gpt-5.5").unwrap();
        V2::finalize_request(&mut chosen).unwrap();
        assert_eq!(
            chosen.additional_parameters.prompt_cache_key.as_deref(),
            Some("mine")
        );

        // Nothing to key on: no header.
        let mut empty = types::CompletionRequest::default();
        V2::finalize_request(&mut empty).unwrap();
        assert!(V2::request_headers(&empty).is_empty());
    }

    #[tokio::test]
    async fn responses_completion_model_reports_http_error_after_full_request_build() {
        let (endpoint, state) =
            spawn_mock_server(StatusCode::BAD_REQUEST, HeaderMap::new(), "bad response").await;
        let model = Client::new("test-key", Some(endpoint))
            .with_client(no_proxy_client())
            .completion_model_v2("gpt-5.5");

        let err = model
            .completion(
                CompletionRequest {
                    instructions: "system".into(),
                    raw_history: vec![json!({
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "raw"}]
                    })],
                    chat_history: vec![Message {
                        role: "assistant".into(),
                        content: vec![ContentPart::Text {
                            text: "prior".into(),
                        }],
                        ..Default::default()
                    }],
                    prompt: "respond".into(),
                    tools: vec![FunctionDefinition {
                        name: "lookup".into(),
                        description: "Lookup docs".into(),
                        parameters: json!({"type": "object"}),
                        strict: Some(true),
                    }],
                    tool_choice_required: true,
                    ..Default::default()
                }
                .context("doc-1".into(), "document body".into()),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Completion failed"));
        assert!(err.to_string().contains("bad response"));

        let req = recorded(&state);
        assert_eq!(req.uri.path(), "/responses");
        let sent: Json = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(sent["instructions"], "system");
        assert_eq!(sent["input"].as_array().unwrap().len(), 4);
        assert_eq!(sent["tools"][0]["description"], "Lookup docs");
        assert_eq!(sent["tool_choice"], "required");
        assert_eq!(sent["stream"], true);
        assert_eq!(sent["store"], false);
    }

    #[test]
    fn serializes_chat_completion_request_core_types() {
        let mut schema = Map::new();
        schema.insert("type".into(), Json::String("object".into()));

        let request = ChatCompletionRequest {
            model: "gpt-5.4".into(),
            messages: vec![json!(MessageInput {
                role: "developer".into(),
                content: "You are helpful.".into(),
                ..Default::default()
            })],
            audio: Some(ChatCompletionAudioParam {
                format: "mp3".into(),
                voice: ChatCompletionVoice::Name("alloy".into()),
            }),
            max_completion_tokens: Some(512),
            modalities: Some(vec![
                ChatCompletionModality::Text,
                ChatCompletionModality::Audio,
            ]),
            reasoning_effort: Some(ReasoningEffort::Low),
            response_format: Some(ResponseFormat::JsonSchema {
                json_schema: json!({
                    "name": "answer",
                    "description": null,
                    "schema": schema,
                    "strict": true,
                }),
            }),
            service_tier: Some(ServiceTier::Priority),
            stop: Some(Stop::Strings(vec!["END".into()])),
            stream_options: Some(ChatCompletionStreamOptions {
                include_obfuscation: Some(false),
                include_usage: Some(true),
            }),
            tool_choice: Some(ChatCompletionToolChoice::Object(
                ChatCompletionToolChoiceObject::AllowedTools {
                    allowed_tools: ChatCompletionAllowedTools {
                        mode: ChatCompletionAllowedToolsMode::Required,
                        tools: vec![ChatCompletionAllowedTool::Function {
                            function: NamedTool {
                                name: "lookup".into(),
                            },
                        }],
                    },
                },
            )),
            tools: vec![
                ToolDefinition::Function {
                    function: FunctionDefinition {
                        name: "lookup".into(),
                        description: "Look up a record".into(),
                        parameters: json!({
                            "type": "object",
                            "properties": {},
                            "required": [],
                            "additionalProperties": false
                        }),
                        strict: Some(true),
                    },
                },
                ToolDefinition::Custom {
                    custom: CustomToolDefinition {
                        name: "sql".into(),
                        description: Some("Run a SQL query".into()),
                        format: Some(CustomToolFormat::Text),
                    },
                },
            ],
            verbosity: Some(Verbosity::Low),
            ..Default::default()
        };

        let value = serde_json::to_value(request).unwrap();
        assert_eq!(value["messages"][0]["role"], "developer");
        assert_eq!(value["modalities"], json!(["text", "audio"]));
        assert_eq!(value["audio"], json!({"format": "mp3", "voice": "alloy"}));
        assert_eq!(value["reasoning_effort"], "low");
        assert_eq!(value["response_format"]["type"], "json_schema");
        assert_eq!(value["response_format"]["json_schema"]["strict"], true);
        assert_eq!(value["service_tier"], "priority");
        assert_eq!(value["stream_options"]["include_usage"], true);
        assert_eq!(value["tool_choice"]["type"], "allowed_tools");
        assert_eq!(value["tool_choice"]["allowed_tools"]["mode"], "required");
        assert_eq!(value["tools"][0]["type"], "function");
        assert_eq!(value["tools"][0]["function"]["strict"], true);
        assert_eq!(value["tools"][1]["type"], "custom");
        assert_eq!(value["tools"][1]["custom"]["format"]["type"], "text");
        assert_eq!(value["verbosity"], "low");
    }

    #[test]
    fn to_message_input_serializes_tool_calls_outside_content() {
        let msg = Message {
            role: "assistant".into(),
            content: vec![
                ContentPart::Text {
                    text: "done".into(),
                },
                ContentPart::ToolCall {
                    name: "lookup".into(),
                    args: json!({"id": 1}),
                    call_id: Some("call_1".into()),
                },
            ],
            ..Default::default()
        };

        let values = to_message_inputs(&msg)
            .unwrap()
            .into_iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(values.len(), 1);
        let value = &values[0];
        assert_eq!(value["role"], "assistant");
        assert_eq!(
            value["content"],
            json!([{ "type": "text", "text": "done" }])
        );
        assert_eq!(value["tool_calls"][0]["id"], "call_1");
        assert_eq!(value["tool_calls"][0]["type"], "function");
        assert_eq!(value["tool_calls"][0]["function"]["name"], "lookup");
        assert_eq!(
            value["tool_calls"][0]["function"]["arguments"],
            r#"{"id":1}"#
        );
    }

    #[test]
    fn to_message_inputs_splits_multiple_tool_outputs() {
        let msg = Message {
            role: "tool".into(),
            content: vec![
                ContentPart::ToolOutput {
                    name: "lookup".into(),
                    output: json!({"temperature": 20}),
                    is_error: None,
                    call_id: Some("call_1".into()),
                    remote_id: None,
                },
                ContentPart::ToolOutput {
                    name: "lookup".into(),
                    output: json!({"temperature": 24}),
                    is_error: None,
                    call_id: Some("call_2".into()),
                    remote_id: None,
                },
            ],
            ..Default::default()
        };

        let values = to_message_inputs(&msg)
            .unwrap()
            .into_iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(values.len(), 2);
        assert_eq!(values[0]["role"], "tool");
        assert_eq!(values[0]["tool_call_id"], "call_1");
        assert_eq!(values[0]["content"], r#"{"temperature":20}"#);
        assert_eq!(values[1]["role"], "tool");
        assert_eq!(values[1]["tool_call_id"], "call_2");
        assert_eq!(values[1]["content"], r#"{"temperature":24}"#);
        assert!(values[0].get("tool_calls").is_none());
        assert!(values[1].get("tool_calls").is_none());
    }

    #[test]
    fn to_message_inputs_serializes_non_remote_file_data_as_text() {
        let file_part = ContentPart::FileData {
            file_uri: "file:///tmp/report.pdf".into(),
            mime_type: Some("application/pdf".into()),
        };
        let msg = Message {
            role: "user".into(),
            content: vec![file_part.clone()],
            ..Default::default()
        };

        let values = to_message_inputs(&msg)
            .unwrap()
            .into_iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(values.len(), 1);
        assert_eq!(values[0]["role"], "user");
        assert_eq!(values[0]["content"][0]["type"], "text");

        let text = values[0]["content"][0]["text"]
            .as_str()
            .expect("text content should be serialized");
        let parsed: Json = serde_json::from_str(text).unwrap();
        assert_eq!(parsed, serde_json::to_value(&file_part).unwrap());
    }

    #[test]
    fn to_message_inputs_only_preserves_known_any_content_parts() {
        let known = json!({
            "type": "image_url",
            "image_url": {"url": "https://example.com/image.png"},
        });
        let unknown = json!({"type": "mystery_part", "foo": "bar"});
        let msg = Message {
            role: "user".into(),
            content: vec![
                ContentPart::Any(known.clone()),
                ContentPart::Any(unknown.clone()),
            ],
            ..Default::default()
        };

        let values = to_message_inputs(&msg)
            .unwrap()
            .into_iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(values.len(), 1);
        assert_eq!(values[0]["content"][0], known);
        assert_eq!(values[0]["content"][1]["type"], "text");
        let parsed: Json =
            serde_json::from_str(values[0]["content"][1]["text"].as_str().unwrap()).unwrap();
        assert_eq!(parsed, unknown);
    }

    #[test]
    fn message_output_preserves_non_text_content_parts() {
        let msg: Message = serde_json::from_value::<MessageOutput>(json!({
            "role": "assistant",
            "content": [
                {"type": "text", "text": "See attached"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                {"type": "input_audio", "input_audio": {"data": "https://example.com/audio.mp3", "format": "mp3"}},
                {"type": "file", "file": {"file_id": "file_123", "filename": "notes.txt"}},
                {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
            ]
        }))
        .unwrap()
        .into();

        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.content.len(), 5);
        assert_eq!(
            msg.content[0],
            ContentPart::Text {
                text: "See attached".into()
            }
        );
        assert_eq!(
            msg.content[1],
            ContentPart::FileData {
                file_uri: "https://example.com/image.png".into(),
                mime_type: None,
            }
        );
        assert_eq!(
            msg.content[2],
            ContentPart::FileData {
                file_uri: "https://example.com/audio.mp3".into(),
                mime_type: Some("audio/mp3".into()),
            }
        );
        assert_eq!(
            msg.content[3],
            ContentPart::Any(json!({
                "type": "file",
                "file": {
                    "file_id": "file_123",
                    "filename": "notes.txt",
                },
            }))
        );
        assert_eq!(
            msg.content[4],
            ContentPart::Any(json!({
                "type": "video_url",
                "video_url": {"url": "https://example.com/video.mp4"},
            }))
        );
    }

    #[test]
    fn deserializes_chat_completion_tool_call_response() {
        let mut response: CompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 1741569952,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_current_weather",
                            "arguments": "{\"location\":\"Boston\",\"unit\":\"celsius\"}"
                        }
                    }],
                    "refusal": null
                },
                "logprobs": null,
                "finish_reason": "tool_calls"
            }],
            "service_tier": "default",
            "system_fingerprint": "fp_123",
            "usage": {
                "prompt_tokens": 82,
                "completion_tokens": 17,
                "total_tokens": 99,
                "prompt_tokens_details": {"cached_tokens": 7, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 2,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0
                }
            }
        }))
        .unwrap();

        response.parse_output();
        assert!(!response.maybe_failed());
        assert_eq!(response.usage.prompt_tokens_details.cached_tokens, 7);
        assert_eq!(response.usage.completion_tokens_details.reasoning_tokens, 2);

        let output = response
            .try_into(vec![json!({"role": "user"})], vec![])
            .unwrap();
        assert_eq!(output.usage.input_tokens, 82);
        assert_eq!(output.usage.output_tokens, 17);
        assert_eq!(output.usage.cached_tokens, 7);
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "get_current_weather");
        assert_eq!(
            output.tool_calls[0].args,
            json!({"location": "Boston", "unit": "celsius"})
        );
        assert_eq!(output.tool_calls[0].call_id.as_deref(), Some("call_1"));
        assert_eq!(output.raw_history.len(), 2);
    }

    #[test]
    fn deserializes_deepseek_chat_completion_compat_response_shapes() {
        let mut response: CompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl_deepseek_1",
            "object": "chat.completion",
            "created": 1777373352,
            "model": "deepseek-v4-pro",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "reasoning": "Need a lookup before answering.",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {
                            "name": "lookup",
                            "arguments": {"query": "anda"}
                        }
                    }]
                },
                "finish_reason": "tool_use"
            }],
            "service_tier": "economy",
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 7,
                "total_tokens": 19,
                "prompt_tokens_details": null,
                "completion_tokens_details": null
            }
        }))
        .unwrap();

        assert!(matches!(
            response.service_tier,
            Some(ServiceTier::Other(ref tier)) if tier == "economy"
        ));

        response.parse_output();
        assert!(!response.maybe_failed());

        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(
            output.thoughts.as_deref(),
            Some("Need a lookup before answering.")
        );
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "lookup");
        assert_eq!(output.tool_calls[0].args, json!({"query": "anda"}));
        assert_eq!(output.tool_calls[0].call_id.as_deref(), Some("call_1"));
        assert_eq!(output.usage.input_tokens, 12);
        assert_eq!(output.usage.output_tokens, 7);
        assert_eq!(output.usage.cached_tokens, 0);
        assert_eq!(
            output.raw_history[0]["reasoning"],
            "Need a lookup before answering."
        );
        assert_eq!(
            output.raw_history[0]["tool_calls"][0]["function"]["arguments"],
            json!({"query": "anda"})
        );
    }

    #[test]
    fn aggregates_chat_completion_stream_chunks() {
        let chunks = vec![
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_stream_1",
                "object": "chat.completion.chunk",
                "created": 1741569955,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hel"},
                    "finish_reason": null
                }],
                "usage": null
            }))
            .unwrap(),
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_stream_1",
                "object": "chat.completion.chunk",
                "created": 1741569955,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "content": "lo",
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{\"q\""}
                        }]
                    },
                    "finish_reason": null
                }]
            }))
            .unwrap(),
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_stream_1",
                "object": "chat.completion.chunk",
                "created": 1741569955,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {"arguments": ":\"anda\"}"}
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8
                }
            }))
            .unwrap(),
        ];

        let response = chat_completion_response_from_stream_chunks("test", chunks, false).unwrap();
        assert!(!response.maybe_failed());

        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.content, "Hello");
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "lookup");
        assert_eq!(output.tool_calls[0].args, json!({"q": "anda"}));
        assert_eq!(output.usage.input_tokens, 5);
        assert_eq!(output.usage.output_tokens, 3);
    }

    #[test]
    fn aggregates_deepseek_compat_chat_completion_stream_chunks() {
        let chunks = vec![
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_stream_deepseek_1",
                "object": "chat.completion.chunk",
                "created": 1777373352,
                "model": "deepseek-v4-pro",
                "choices": [{
                    "delta": {
                        "role": "assistant",
                        "reasoning": "Need lookup.",
                        "tool_calls": [{
                            "id": "call_1",
                            "function": {
                                "name": "lookup",
                                "arguments": {"query": "anda"}
                            }
                        }]
                    },
                    "finish_reason": "tool_call"
                }],
                "service_tier": "economy",
                "usage": {
                    "prompt_tokens": 6,
                    "completion_tokens": 4,
                    "total_tokens": 10,
                    "prompt_tokens_details": null,
                    "completion_tokens_details": null
                }
            }))
            .unwrap(),
        ];

        let response = chat_completion_response_from_stream_chunks("test", chunks, false).unwrap();
        assert!(matches!(
            response.service_tier,
            Some(ServiceTier::Other(ref tier)) if tier == "economy"
        ));
        assert!(!response.maybe_failed());

        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.thoughts.as_deref(), Some("Need lookup."));
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "lookup");
        assert_eq!(output.tool_calls[0].args, json!({"query": "anda"}));
        assert_eq!(output.usage.input_tokens, 6);
        assert_eq!(output.usage.output_tokens, 4);
    }

    #[test]
    fn aggregates_responses_stream_completed_event() {
        let events = vec![
            serde_json::from_value::<types::StreamEvent>(json!({
                "type": "response.created",
                "response": {
                    "id": "resp_stream_1",
                    "created_at": 1741569956,
                    "model": "gpt-5.4",
                    "output": [],
                    "status": "in_progress",
                    "usage": null
                }
            }))
            .unwrap(),
            serde_json::from_value::<types::StreamEvent>(json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_stream_1",
                    "created_at": 1741569956,
                    "model": "gpt-5.4",
                    "output": [{
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hi"}]
                    }],
                    "status": "completed",
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 2,
                        "total_tokens": 6
                    }
                }
            }))
            .unwrap(),
        ];

        let response = responses_response_from_stream_events("test", events).unwrap();
        assert!(!response.maybe_failed());

        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.content, "Hi");
        assert_eq!(output.usage.input_tokens, 4);
        assert_eq!(output.usage.output_tokens, 2);
    }

    #[test]
    fn aggregates_responses_stream_output_item_done_fallback() {
        let events = vec![
            serde_json::from_value::<types::StreamEvent>(json!({
                "type": "response.created",
                "response": {
                    "id": "resp_stream_2",
                    "created_at": 1741569957,
                    "model": "gpt-5.5",
                    "output": [],
                    "status": "streaming",
                    "usage": null
                }
            }))
            .unwrap(),
            serde_json::from_value::<types::StreamEvent>(json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_2",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Streamed"}]
                }
            }))
            .unwrap(),
            serde_json::from_value::<types::StreamEvent>(json!({
                "type": "response.completed",
                "response": { "id": "resp_stream_2", "created_at": 1741569957,
                    "model": "gpt-5.5", "output": [], "status": "completed" }
            }))
            .unwrap(),
        ];

        let response = responses_response_from_stream_events("test", events).unwrap();
        assert!(matches!(response.status, types::ResponseStatus::Completed));
        assert_eq!(response.output.len(), 1);

        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.content, "Streamed");
    }

    #[test]
    fn response_and_message_output_error_edges_are_covered() {
        let empty = CompletionResponse {
            id: "empty".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "gpt-empty".into(),
            choices: Vec::new(),
            service_tier: None,
            system_fingerprint: None,
            usage: Usage::default(),
        };
        assert!(
            empty
                .try_into(vec![], vec![])
                .unwrap_err()
                .to_string()
                .contains("No completion choice")
        );

        let mut failed: CompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl_failed",
            "object": "chat.completion",
            "created": 1741569959,
            "model": "gpt-failed",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "partial draft"},
                "finish_reason": "length"
            }]
        }))
        .unwrap();
        failed.parse_output();
        assert!(failed.maybe_failed());
        let output = failed.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.failed_reason.as_deref(), Some("length"));
        // The failure verdict withholds the extracted content but must keep the
        // truncated draft in both histories, matching Anthropic and Gemini.
        assert!(output.content.is_empty());
        assert_eq!(output.raw_history.len(), 1);
        assert_eq!(output.chat_history.len(), 1);
        assert_eq!(
            output.chat_history[0].text().as_deref(),
            Some("partial draft")
        );

        let msg: Message = serde_json::from_value::<MessageOutput>(json!({
            "role": "assistant",
            "function_call": {"name": "legacy", "arguments": {"x": 1}}
        }))
        .unwrap()
        .into();
        assert_eq!(msg.tool_calls()[0].name, "legacy");
        assert_eq!(msg.tool_calls()[0].args, json!({"x": 1}));

        let msg: Message = serde_json::from_value::<MessageOutput>(json!({
            "role": "assistant",
            "tool_calls": [{
                "id": "custom_json",
                "type": "custom",
                "custom": {"name": "sql", "input": {"select": 1}}
            }, {
                "id": "bare",
                "type": "unknown"
            }]
        }))
        .unwrap()
        .into();
        let calls = msg.tool_calls();
        assert_eq!(calls[0].name, "sql");
        assert_eq!(calls[0].args, json!({"select": 1}));
        assert_eq!(
            msg.content[1],
            ContentPart::Any(json!({"id": "bare", "type": "unknown"}))
        );

        let msg: Message = serde_json::from_value::<MessageOutput>(json!({
            "role": "assistant",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:text/plain;base64,aGk="}},
                {"type": "file", "file": {"file_data": "data:text/plain;base64,Ynll"}},
                {"type": "file", "file": {}}
            ]
        }))
        .unwrap()
        .into();
        assert!(matches!(msg.content[0], ContentPart::InlineData { .. }));
        assert!(matches!(msg.content[1], ContentPart::InlineData { .. }));
        assert_eq!(msg.content.len(), 2);
    }

    #[test]
    fn stream_aggregators_cover_logprobs_status_and_ignored_events() {
        let chunks = vec![
            serde_json::from_value::<ChatCompletionStreamChunk>(json!({
                "id": "chatcmpl_logprobs",
                "object": "custom.chunk",
                "created": 1741569960,
                "model": "gpt-logprobs",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "log"},
                    "logprobs": {
                        "content": [{
                            "token": "log",
                            "bytes": null,
                            "logprob": -0.2,
                            "top_logprobs": [{
                                "token": "lag",
                                "bytes": [108, 97, 103],
                                "logprob": -1.0
                            }]
                        }],
                        "refusal": []
                    },
                    "finish_reason": "stop"
                }]
            }))
            .unwrap(),
        ];
        let chat_response =
            chat_completion_response_from_stream_chunks("test", chunks, false).unwrap();
        assert_eq!(chat_response.object, "custom.chunk");
        assert_eq!(
            chat_response.choices[0].logprobs.as_ref().unwrap().content[0].top_logprobs[0].token,
            "lag"
        );

        fn response(status: &str) -> Json {
            json!({
                "id": "resp_status",
                "created_at": 1741569961,
                "model": "gpt-5.5",
                "output": [],
                "status": status,
                "usage": null
            })
        }

        let events = vec![
            serde_json::from_value::<types::StreamEvent>(
                json!({"type": "response.in_progress", "response": response("in_progress")}),
            )
            .unwrap(),
            serde_json::from_value::<types::StreamEvent>(json!({"type": "unknown.event"})).unwrap(),
            serde_json::from_value::<types::StreamEvent>(
                json!({"type": "response.failed", "response": response("failed")}),
            )
            .unwrap(),
            serde_json::from_value::<types::StreamEvent>(
                json!({"type": "response.incomplete", "response": response("incomplete")}),
            )
            .unwrap(),
        ];
        let response = responses_response_from_stream_events("test", events).unwrap();
        assert!(matches!(response.status, types::ResponseStatus::Incomplete));
        assert!(response.maybe_failed());

        assert!(
            responses_response_from_stream_events("test", Vec::new())
                .unwrap_err()
                .to_string()
                .contains("No streamed completion response")
        );
    }

    #[test]
    fn deserializes_content_parts_custom_tool_calls_and_refusals() {
        let mut response: CompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl_2",
            "object": "chat.completion",
            "created": 1741569953,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Use SQL"}],
                    "tool_calls": [{
                        "id": "call_custom",
                        "type": "custom",
                        "custom": {"name": "sql", "input": "select 1"}
                    }]
                },
                "logprobs": {
                    "content": [{
                        "token": "Use",
                        "bytes": [85, 115, 101],
                        "logprob": -0.1,
                        "top_logprobs": []
                    }],
                    "refusal": []
                },
                "finish_reason": "tool_calls"
            }],
            "usage": null
        }))
        .unwrap();

        response.parse_output();
        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.content, "Use SQL");
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "sql");
        assert_eq!(output.tool_calls[0].args, Json::String("select 1".into()));
        assert!(output.failed_reason.is_none());

        let mut response: CompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl_3",
            "object": "chat.completion",
            "created": 1741569954,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "policy fail"}]
                },
                "finish_reason": "stop"
            }]
        }))
        .unwrap();

        response.parse_output();
        assert!(response.maybe_failed());
        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.failed_reason.as_deref(), Some("policy fail"));
    }

    #[test]
    fn absent_finish_reason_keeps_the_assistant_message() {
        // Several OpenAI-compatible providers omit `finish_reason` or send `null`; both
        // deserialize to `""`. Treating that as a failure verdict would abort the run
        // with a blank reason and withhold the turn's output.
        for finish_reason in [json!(null), Json::Null] {
            let mut response: CompletionResponse = serde_json::from_value(json!({
                "id": "chatcmpl_no_finish",
                "object": "chat.completion",
                "created": 1741569954,
                "model": "compat-model",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "answer",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "sql", "arguments": "{\"q\":1}"}
                        }]
                    },
                    "finish_reason": finish_reason
                }]
            }))
            .unwrap();

            response.parse_output();
            assert!(!response.maybe_failed());
            let output = response.try_into(vec![], vec![]).unwrap();
            assert_eq!(output.content, "answer");
            assert_eq!(output.tool_calls.len(), 1);
            assert!(
                output.failed_reason.is_none(),
                "an absent finish_reason is not a failure"
            );
            assert_eq!(output.raw_history.len(), 1, "the message must be recorded");
        }

        // A real failure verdict is still reported, and the truncated message
        // is preserved instead of extracted.
        let mut response: CompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl_len",
            "object": "chat.completion",
            "created": 1741569954,
            "model": "compat-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "truncated"},
                "finish_reason": "length"
            }]
        }))
        .unwrap();
        response.parse_output();
        let output = response.try_into(vec![], vec![]).unwrap();
        assert_eq!(output.failed_reason.as_deref(), Some("length"));
        assert!(output.content.is_empty());
        assert_eq!(output.chat_history[0].text().as_deref(), Some("truncated"));
    }
    #[test]
    fn responses_stream_requires_a_terminal_event_and_classifies_errors() {
        let created = || {
            serde_json::from_value::<types::StreamEvent>(json!({
            "type": "response.created",
            "response": {"id":"r", "created_at":1,"model":"test","output":[],"status":"in_progress"}
        })).unwrap()
        };
        let error = responses_response_from_stream_events("gpt-test", vec![created()]).unwrap_err();
        assert!(crate::model::is_retryable_box_error(&error));
        assert!(error.to_string().contains("terminal response"));
        assert!(error.to_string().contains("model: gpt-test"), "{error}");

        for (payload, expected_substrings, retryable) in [
            (
                json!({"type": "error", "code": "rate_limit_exceeded", "message": "failed"}),
                vec![
                    "model: gpt-test",
                    "code: rate_limit_exceeded",
                    "message: failed",
                ],
                true,
            ),
            (
                json!({"type": "error", "code": "invalid_request_error", "message": "failed"}),
                vec![
                    "model: gpt-test",
                    "code: invalid_request_error",
                    "message: failed",
                ],
                false,
            ),
            (
                json!({
                    "type": "error",
                    "sequence_number": 2,
                    "error": {
                        "type": "insufficient_quota",
                        "code": "credit_balance_exhausted",
                        "param": null,
                        "message": "You have no credits remaining."
                    }
                }),
                vec![
                    "model: gpt-test",
                    "type: insufficient_quota",
                    "code: credit_balance_exhausted",
                    "message: You have no credits remaining.",
                ],
                false,
            ),
            (
                json!({
                    "type": "error",
                    "sequence_number": 2,
                    "error": {
                        "type": "server_error",
                        "code": null,
                        "message": "upstream reset"
                    }
                }),
                vec![
                    "model: gpt-test",
                    "type: server_error",
                    "message: upstream reset",
                ],
                true,
            ),
            (
                json!({
                    "type": "error",
                    "error": {
                        "type": "server_error",
                        "code": "internal_subcode",
                        "message": "retryable via type"
                    }
                }),
                vec![
                    "model: gpt-test",
                    "type: server_error",
                    "code: internal_subcode",
                    "message: retryable via type",
                ],
                true,
            ),
            (
                json!({
                    "type": "error",
                    "error": {
                        "type": "too_many_requests",
                        "code": "too_many_requests",
                        "message": "slow down"
                    }
                }),
                vec![
                    "model: gpt-test",
                    "code: too_many_requests",
                    "message: slow down",
                ],
                true,
            ),
        ] {
            let event: types::StreamEvent = serde_json::from_value(payload).unwrap();
            let error = responses_response_from_stream_events("gpt-test", vec![created(), event])
                .unwrap_err();
            let rendered = error.to_string();
            for expected in expected_substrings {
                assert!(rendered.contains(expected), "{rendered} missing {expected}");
            }
            assert_eq!(
                crate::model::is_retryable_box_error(&error),
                retryable,
                "{rendered}"
            );
        }
    }

    #[test]
    fn prune_inline_media_covers_openai_chat_and_responses_items() {
        let bytes = b"inline attachment bytes".to_vec();
        let encoded = anda_core::ByteBufB64(bytes.clone()).to_base64();
        let file_encoded = anda_core::ByteBufB64(b"data uri attachment".to_vec()).to_base64();
        let msg = anda_core::Message {
            role: "user".into(),
            content: vec![
                "look".to_string().into(),
                ContentPart::InlineData {
                    mime_type: "image/png".into(),
                    data: anda_core::ByteBufB64(bytes.clone()),
                },
                ContentPart::InlineData {
                    mime_type: "application/pdf".into(),
                    data: anda_core::ByteBufB64(bytes),
                },
                ContentPart::FileData {
                    file_uri: format!("data:application/pdf;base64,{file_encoded}"),
                    mime_type: Some("application/pdf".into()),
                },
            ],
            ..Default::default()
        };
        let chat = to_message_inputs(&msg).unwrap();
        let responses = types::message_into(msg);
        for mut raw in [
            vec![serde_json::to_value(chat).unwrap()],
            vec![serde_json::to_value(responses).unwrap()],
        ] {
            crate::model::raw::prune_inline_media(&mut raw);
            let sent = serde_json::to_string(&raw).unwrap();
            assert!(!sent.contains(&encoded), "{sent}");
            assert!(!sent.contains(&file_encoded), "{sent}");
            assert!(sent.contains("[inline image/png data omitted]"), "{sent}");
            assert!(
                sent.contains("[inline application/pdf data omitted]"),
                "{sent}"
            );
            assert!(sent.contains("look"), "{sent}");
        }
    }
}
