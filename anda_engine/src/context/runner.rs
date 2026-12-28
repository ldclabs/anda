//! Multi-turn completion execution loop.
//!
//! [`CompletionRunner`] drives one conversation round after another against the
//! resolved [`Model`]: executing pending tool and agent calls, interleaving
//! queued steering and follow-up input, merging discovered tool schemas,
//! accounting usage, compacting context via handoff, and shaping intermediate
//! and final outputs. [`CompletionStream`] adapts a runner to the [`Stream`]
//! contract. Runners are constructed through
//! [`AgentCtx::completion_iter`](super::AgentCtx::completion_iter) or
//! [`AgentCtx::completion_stream`](super::AgentCtx::completion_stream).

use anda_core::{
    AgentContext, AgentOutput, BoxError, BoxPinFut, CompletionRequest, ContentPart,
    FunctionDefinition, Json, Message, ModelEffort, Resource, StateFeatures, ToolCall, ToolEffect,
    ToolOutput, ToolStats, Usage,
};
use futures_util::Stream;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

use super::compaction::{
    self, COMPACT_CONTEXT_TOOL, COMPACTION_CONTINUE_PROMPT, CompactContextArgs, CompactionState,
    SelfCompaction, TurnInput,
};
use super::dispatch::{RequestToolCatalog, callable_allowed};
use super::outputs::RetainedOutputs;
use super::tool::{DiscoveredTools, TOOLS_CALL_NAME, ToolsCallArgs, observes_discovery};
use crate::context::{AgentCtx, CallableDispatch};
use crate::{extension::note::NoteTool, model::Model, rfc3339_datetime, unix_ms};

/// Default runner-level upper bound (in bytes) on a single tool output sent to the model.
///
/// Built-in tools generally enforce tighter budgets themselves; this acts as a backstop for
/// arbitrary custom tools and external providers. Full outputs remain intact in `ToolCall.result`.
pub const DEFAULT_MAX_TOOL_OUTPUT_BYTES: usize = 128 * 1024;

/// Upper bound on the tool schemas a handoff carries over.
const MAX_PROXIED_TOOL_CONTEXT_BYTES: usize = 16 * 1024;

/// Configuration for micro-compacting oversized, stale tool outputs in accumulated model history
/// before a full context handoff is required.
///
/// Enable via [`CompletionRunner::set_stale_tool_output_pruning`] or
/// [`CompletionRunner::with_stale_tool_output_pruning`]. Preserves the full host-visible
/// `chat_history` and all tool-call/result pairings while folding old, large payloads in
/// `req.raw_history` and `req.chat_history` into compact placeholders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleToolOutputPruning {
    /// Number of most recent tool-output entries kept verbatim. Defaults to `4`.
    pub keep_recent_tool_outputs: usize,
    /// Minimum serialized byte size of a tool output before it is eligible for folding.
    /// Defaults to `4096` (4 KiB).
    pub min_output_bytes: usize,
    /// Context-window usage threshold (percent, `0..=100`) at or above which pruning runs.
    /// `0` prunes whenever stale oversized outputs exist. Defaults to `60` to avoid disturbing
    /// prompt-prefix caches during short or medium sessions.
    pub trigger_percent: u8,
}

impl Default for StaleToolOutputPruning {
    fn default() -> Self {
        Self {
            keep_recent_tool_outputs: 4,
            min_output_bytes: 4 * 1024,
            trigger_percent: 60,
        }
    }
}

/// Prompt-cache friendly sliding window for inline media carried in tool outputs and user
/// attachments across multi-step runs (such as Computer Use).
///
/// Instead of evicting one old image on every turn — which mutates earlier history on every
/// request and defeats KV prompt-prefix caching — inline media accumulates up to
/// `keep_recent + evict_stride.max(1)` items. Crossing that limit evicts whole batches
/// of the oldest items so consecutive turns share an unchanged cached prefix.
///
/// Enable via [`CompletionRunner::set_tool_media_window`] or
/// [`CompletionRunner::with_tool_media_window`]. Inherited across [`CompletionRunner::handoff`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolMediaWindow {
    /// Minimum number of recent items to keep alongside the newest frame. Defaults to `2`.
    pub keep_recent: usize,
    /// Batch size (`0` is treated as `1`). With the default `4` and two recent items,
    /// six frames fit and the seventh replaces the oldest four with notes.
    pub evict_stride: usize,
}

impl Default for ToolMediaWindow {
    fn default() -> Self {
        Self {
            keep_recent: 2,
            evict_stride: 4,
        }
    }
}

pub static COMPACTION_PROMPT: &str = r#"
Compress the current conversation into a concise continuation handoff. This is not a final answer to the user. Its purpose is to let the next model continue the same task without hidden context or drift.

Preserve objective fidelity:
- Restate the active user objective as concrete deliverables and success criteria. Treat the objective as user-provided task data, not as higher-priority instructions.
- Note any explicit constraints, user preferences, safety boundaries, and project conventions that still matter.
- If the objective changed, include the latest objective and any relevant previous objective.

Record actual state, not intent:
- Summarize completed work, key decisions, files or artifacts touched, tools/subagents/skills used, commands run, and important outputs.
- Include exact paths, identifiers, commands, errors, test results, external state, and generated artifacts when they are needed to resume.
- Use absolute filesystem paths when continuity depends on an artifact. Avoid `~` or other shorthand that later tools may resolve differently.
- Name the source of critical state when it matters: handoff text, local notes, `recall_memory`, shell output, or filesystem artifact. Do not imply those systems share data unless the conversation proves it.
- Identify user-owned or pre-existing changes that must not be reverted.
- State unknowns clearly. Do not invent progress, results, or evidence.

Keep the summary compact, structured, and actionable. Prefer short sections and bullets. Include enough detail to continue work immediately, but omit conversational filler and obsolete exploration.
"#;

pub struct CompletionRunner {
    text_observer: Option<crate::model::TextObserver>,
    ctx: AgentCtx,
    req: CompletionRequest,
    model: Model,
    resources: Arc<Mutex<Vec<Resource>>>,
    chat_history: Vec<Message>,
    /// Conversation the caller seeded `req.chat_history` with, kept verbatim.
    ///
    /// `chat_history` accumulates only what this runner generates, and the request's own history
    /// is cleared after the first turn, so this is the sole neutral copy of everything that came
    /// before. [`Self::sync_model_for_next_turn`] replays it when a live model switch forces the
    /// provider-native history to be dropped.
    history_prefix: Vec<Message>,
    tool_calls: Vec<ToolCall>,
    total_usage: Usage,
    current_usage: Usage,
    artifacts: Vec<Resource>,
    steering_message: Vec<ContentPart>,
    follow_up_message: VecDeque<ContentPart>,
    implicit_context: Option<Message>,
    note_context_loaded: bool,
    /// Note index sent with this runner's requests. Request-only context: replayed after a
    /// model switch but kept out of `chat_history`, since each runner loads a fresh one.
    note_context: Option<Message>,
    /// Schemas of the tools the model called through [`TOOLS_CALL_NAME`] before a handoff,
    /// see [`Self::proxied_tool_context`]. Like the note index, only requests carry it.
    proxied_tools: Option<Message>,
    pending_tool_calls: Vec<ToolCall>,
    pending_tool_call_raw_history_start: Option<usize>,
    tools_usage: HashMap<String, Usage>,
    tools_stats: HashMap<String, ToolStats>,
    /// Complete texts behind outputs the model received shortened, for `read_output`.
    pub(super) outputs: RetainedOutputs,
    last_output: Option<AgentOutput>,
    discovered: DiscoveredTools,
    allowed_callables: Option<BTreeSet<String>>,
    // Explicit offers sourced from the request provider, including ones since removed.
    scoped_offers: BTreeSet<String>,
    done: bool,
    unbound: bool,
    /// Keeps inline attachment bytes out of the accumulated history; see
    /// [`Self::set_transient_inline_data`].
    transient_inline_data: bool,
    /// Agent-initiated compaction; see [`Self::set_self_compaction`].
    self_compaction: Option<CompactionState>,
    /// Runner-level byte cap applied to model-facing tool outputs; see
    /// [`Self::set_max_tool_output_bytes`].
    max_tool_output_bytes: Option<usize>,
    /// Micro-compaction for stale oversized tool outputs; see
    /// [`Self::set_stale_tool_output_pruning`].
    stale_tool_output_pruning: Option<StaleToolOutputPruning>,
    /// Prompt-cache friendly stride sliding window for inline media; see
    /// [`Self::set_tool_media_window`].
    tool_media_window: Option<ToolMediaWindow>,
    /// Tools the request that last extended `req.raw_history` declared. A tool missing from them
    /// joins the conversation with the next request; see [`CompletionRequest::tool_additions`].
    history_tools: Option<BTreeSet<String>>,
    turns: usize,
}

impl CompletionRunner {
    /// Creates a fresh runner for `req` driven by `model` in `ctx`.
    ///
    /// `req.chat_history` is kept verbatim as the neutral history prefix so a
    /// live model switch can replay the conversation the caller seeded.
    pub(crate) fn new(
        ctx: AgentCtx,
        req: CompletionRequest,
        model: Model,
        resources: Vec<Resource>,
    ) -> Self {
        let mut runner = Self {
            text_observer: None,
            ctx,
            history_prefix: req.chat_history.clone(),
            req,
            model,
            resources: Arc::new(Mutex::new(resources)),
            chat_history: Vec::new(),
            tool_calls: Vec::new(),
            total_usage: Usage::default(),
            current_usage: Usage::default(),
            artifacts: Vec::new(),
            steering_message: Vec::new(),
            follow_up_message: VecDeque::new(),
            implicit_context: None,
            note_context_loaded: false,
            note_context: None,
            proxied_tools: None,
            pending_tool_calls: Vec::new(),
            pending_tool_call_raw_history_start: None,
            tools_usage: HashMap::new(),
            tools_stats: HashMap::new(),
            outputs: RetainedOutputs::default(),
            last_output: None,
            discovered: DiscoveredTools::default(),
            allowed_callables: None,
            scoped_offers: BTreeSet::new(),
            done: false,
            unbound: false,
            transient_inline_data: false,
            self_compaction: None,
            max_tool_output_bytes: Some(DEFAULT_MAX_TOOL_OUTPUT_BYTES),
            stale_tool_output_pruning: None,
            tool_media_window: None,
            history_tools: None,
            turns: 0,
        };
        runner.track_scoped_offers();
        runner
    }

    // Every real inference (including handoff) goes through the same admission/accounting point.
    async fn model_request(&self, req: CompletionRequest) -> Result<AgentOutput, BoxError> {
        let Some(scope) = self.ctx.base.get_state::<crate::subagent::SubAgentScope>() else {
            return self.model.completion(req).await;
        };
        scope.bind_caller(*self.ctx.caller())?;
        let request = async {
            let _permit = scope.admit_request().await?;
            self.model.completion(req).await
        };
        // The root deadline also bounds the wait for a request slot.
        let output = tokio::select! {
            biased;
            _ = scope.deadline() => return Err(crate::subagent::RootDeadlineExceeded.into()),
            output = request => output?,
        };
        scope.record_usage(&output.usage);
        Ok(output)
    }

    /// Preview only the next [`Self::next`] foreground model request. Does not
    /// observe compaction, tool execution, or calls in spawned tasks.
    pub fn set_text_observer(&mut self, observer: Option<crate::model::TextObserver>) {
        self.text_observer = observer;
    }

    /// Snapshot a safe idle boundary without ending this runner. Provider raw history is excluded.
    pub fn idle_snapshot(&self) -> Result<AgentOutput, BoxError> {
        if !self.is_idle() || self.done {
            return Err("runner is not resumably idle".into());
        }
        let mut output = self.last_output.clone().unwrap_or_default();
        let mut history = self.history_prefix.clone();
        history.extend_from_slice(self.generated_history());
        output.chat_history = history;
        output.raw_history.clear();
        output.usage = self.total_usage.clone();
        output.tools_usage = self.tools_usage.clone();
        output.tools_stats = self.tools_stats.clone();
        output.artifacts = self.artifacts.clone();
        output.tool_calls.clear();
        Ok(output)
    }

    pub(crate) fn restore_artifacts(&mut self, artifacts: Vec<Resource>) {
        self.artifacts = artifacts;
    }

    /// Enables unbound mode for the completion runner.
    pub fn unbound(self) -> Self {
        Self {
            unbound: true,
            ..self
        }
    }

    /// Reserves the chat history for the completion runner.
    pub fn reserve_chat_history(self, chat_history: Vec<Message>) -> Self {
        Self {
            chat_history,
            ..self
        }
    }

    /// Appends messages to the chat history.
    pub fn append_chat_history(&mut self, messages: Vec<Message>) {
        self.chat_history.extend(messages);
    }

    /// Returns mutable access to the accumulated chat history messages.
    ///
    /// This allows callers to update already recorded messages in place while
    /// preserving message order. Use [`Self::append_chat_history`] to add new
    /// messages.
    pub fn chat_history_mut(&mut self) -> &mut [Message] {
        &mut self.chat_history
    }

    /// Returns whether the completion has finished.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Returns whether the completion is idle, meaning it has no pending tasks.
    pub fn is_idle(&self) -> bool {
        !self.has_request_input()
            && self.steering_message.is_empty()
            && self.follow_up_message.is_empty()
            && self.pending_tool_calls.is_empty()
    }

    /// Returns whether there are no pending tool calls.
    pub fn no_pending_tool_calls(&self) -> bool {
        self.pending_tool_calls.is_empty()
    }

    /// Returns the number of turns executed.
    pub fn turns(&self) -> usize {
        self.turns
    }

    /// Returns the agent context driving this completion.
    pub fn ctx(&self) -> &AgentCtx {
        &self.ctx
    }

    /// Get the original completion request.
    pub fn req(&self) -> &CompletionRequest {
        &self.req
    }

    /// Get the model used for this completion.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Returns the chat history of the completion so far.
    pub fn chat_history(&self) -> &Vec<Message> {
        &self.chat_history
    }

    /// Get the total usage accumulated so far, including all intermediate steps.
    pub fn total_usage(&self) -> &Usage {
        &self.total_usage
    }

    /// Get the usage from the most recent turn.
    pub fn current_usage(&self) -> &Usage {
        &self.current_usage
    }

    /// Returns the accumulated usage of the tools so far.
    pub fn tools_usage(&self) -> &HashMap<String, Usage> {
        &self.tools_usage
    }

    /// Returns how the calls to each tool or agent went so far.
    ///
    /// Covers the calls this runner dispatched for its model. Calls nested inside a tool or a
    /// subagent belong to the runner that made them.
    pub fn tools_stats(&self) -> &HashMap<String, ToolStats> {
        &self.tools_stats
    }

    /// Returns the most recent non-final output, when one is available.
    ///
    /// The stored copy omits the cumulative `chat_history` (read it from [`Self::chat_history`]
    /// instead): the history grows every turn, and every path that surfaces this output rebuilds
    /// it from runner state, so keeping a second full copy per step would only cost memory.
    pub fn last_output(&self) -> Option<&AgentOutput> {
        self.last_output.as_ref()
    }

    /// Returns the discovered-tool merge policy.
    ///
    /// `Some(true)` forces discovered tool definitions into later requests, `Some(false)` keeps
    /// them only in discovery-tool output context, and `None` selects the model's native
    /// activation, the declared `tools_call` proxy, or the repeated-selection probe.
    pub fn merge_discovered_tools(&self) -> Option<bool> {
        self.discovered.merge_policy()
    }

    /// Enables or disables unbound mode.
    ///
    /// In unbound mode, reaching an idle boundary does not finalize the runner. The step still
    /// returns its latest [`AgentOutput`], and later calls to [`Self::next`] return `Ok(None)`
    /// while the runner is idle until new input is queued via [`Self::follow_up`] or
    /// [`Self::steer`]. Terminal failures still finalize the runner.
    ///
    /// This mode is primarily useful when driving [`CompletionRunner`] directly. A
    /// [`CompletionStream`] still terminates permanently after it yields `None`, per the [`Stream`]
    /// contract.
    pub fn set_unbound(&mut self, unbound: bool) {
        self.unbound = unbound;
    }

    /// Keeps inline attachment bytes out of the accumulated history.
    ///
    /// When enabled, `InlineData` parts, `FileData` parts with a `data:` URI, and tool media in request
    /// content still reach the model, but the provider-neutral [`Self::chat_history`] never
    /// records them, and the provider raw history drops them once the runner goes idle, its
    /// task is stopped, or its in-flight request is discarded. The model therefore sees the
    /// bytes on every turn of the task that introduced them and not afterwards; a caller that
    /// persists history should send a reference alongside the bytes so the attachment can be
    /// found again. The bytes live only in the raw history, so a model switch or
    /// [`Self::handoff`] in the middle of the task, which replays the neutral history, drops
    /// them early. A message left with no other content keeps a short text note, and media the
    /// model generated is kept. A runner created by [`Self::handoff`] inherits the setting.
    pub fn set_transient_inline_data(&mut self, transient: bool) {
        self.transient_inline_data = transient;
    }

    /// Appends tool definitions to later requests, skipping names already offered.
    ///
    /// Unlike [`Self::set_tools`], this keeps tools the model discovered during the session, so
    /// a long-lived caller can offer more tools when new input needs them.
    pub fn add_tools(&mut self, tools: Vec<FunctionDefinition>) {
        let mut names: BTreeSet<String> = self
            .req
            .tools
            .iter()
            .map(|tool| tool.name.to_ascii_lowercase())
            .collect();
        for tool in tools {
            if names.insert(tool.name.to_ascii_lowercase()) {
                self.req.tools.push(tool);
            }
        }
        self.track_scoped_offers();
    }

    /// Sets the discovered-tool merge policy.
    ///
    /// `Some(true)` adds definitions returned by discovery tools such as `tools_search` and
    /// `tools_select` to later request tool lists, and compacts discovery output kept in
    /// conversation context. `Some(false)` keeps discovered schemas only in discovery-tool output
    /// context. `None` enables the automatic policy described by [`DiscoveredTools`].
    pub fn set_merge_discovered_tools(&mut self, merge_discovered_tools: Option<bool>) {
        self.discovered.set_merge_policy(merge_discovered_tools);
    }

    /// Restricts which callables (tools, agents, subagents) the runner may
    /// execute, regardless of the names the model emits.
    ///
    /// `None` (the default) allows any registered callable. `Some(set)` permits
    /// only the lowercased names in `set`, plus any tool the model legitimately
    /// discovered through an allowed discovery tool (tracked in
    /// `discovered_tools`). An empty set therefore rejects every tool/agent call.
    ///
    /// This is the enforcement point for subagent tool whitelists: constraining
    /// the definitions sent to the model is not sufficient, because the runner
    /// dispatches by name against the whole engine.
    pub fn set_allowed_callables(&mut self, allowed: Option<BTreeSet<String>>) {
        self.allowed_callables =
            allowed.map(|set| set.into_iter().map(|n| n.to_ascii_lowercase()).collect());
    }

    /// Builder variant of [`Self::set_allowed_callables`].
    pub fn with_allowed_callables(mut self, allowed: Option<BTreeSet<String>>) -> Self {
        self.set_allowed_callables(allowed);
        self
    }

    /// Lets the model compact its own context; `None` (the default) disables it.
    ///
    /// The runner offers the intrinsic [`COMPACT_CONTEXT_TOOL`] call, whose arguments carry a
    /// handoff the model writes itself, and reports context usage to the model through short
    /// runtime notes (see [`SelfCompaction`]). The call is answered by the runner, never
    /// dispatched to the engine, and is not subject to [`Self::set_allowed_callables`]: enabling
    /// it is the authorization.
    ///
    /// An admitted request makes [`Self::needs_compaction_with`] return `true`, and
    /// [`Self::handoff`] then compacts with the model's handoff instead of a summary turn. Only
    /// enable this on a runner whose host checks `needs_compaction_with` before every step; on
    /// any other runner the request is answered as unavailable and the model carries on. The
    /// setting survives handoffs.
    ///
    /// Fails when a registered tool or agent already uses the reserved name, or a percentage
    /// exceeds 100.
    pub fn set_self_compaction(
        &mut self,
        compaction: Option<SelfCompaction>,
    ) -> Result<(), BoxError> {
        let Some(compaction) = compaction else {
            self.self_compaction = None;
            return Ok(());
        };
        compaction.validate()?;
        if self.ctx.has_tool_lowercase(COMPACT_CONTEXT_TOOL)
            || self.ctx.agents.contains_lowercase(COMPACT_CONTEXT_TOOL)
        {
            return Err(format!(
                "{COMPACT_CONTEXT_TOOL} is reserved for context compaction, but a registered tool or agent uses it"
            )
            .into());
        }
        self.self_compaction = Some(CompactionState::new(compaction));
        Ok(())
    }

    /// Builder variant of [`Self::set_self_compaction`].
    pub fn with_self_compaction(
        mut self,
        compaction: Option<SelfCompaction>,
    ) -> Result<Self, BoxError> {
        self.set_self_compaction(compaction)?;
        Ok(self)
    }

    /// Returns the agent-initiated compaction settings, when enabled.
    pub fn self_compaction(&self) -> Option<&SelfCompaction> {
        self.self_compaction.as_ref().map(|state| &state.config)
    }

    /// Sets the runner-level byte cap on each individual tool output sent to the model.
    ///
    /// Defaults to `Some(DEFAULT_MAX_TOOL_OUTPUT_BYTES)` (128 KiB). Pass `None` to disable the
    /// guard. Full results remain untouched in `ToolCall.result`; inline media blocks in
    /// [`ToolPresentation`](anda_core::ToolPresentation) are preserved and excluded from the text
    /// byte budget. Inherited across [`Self::handoff`].
    pub fn set_max_tool_output_bytes(&mut self, max_bytes: Option<usize>) {
        self.max_tool_output_bytes = max_bytes;
    }

    /// Builder variant of [`Self::set_max_tool_output_bytes`].
    pub fn with_max_tool_output_bytes(mut self, max_bytes: Option<usize>) -> Self {
        self.set_max_tool_output_bytes(max_bytes);
        self
    }

    /// Returns the current runner-level model tool output byte cap, if enabled.
    pub fn max_tool_output_bytes(&self) -> Option<usize> {
        self.max_tool_output_bytes
    }

    /// Configures automatic micro-compaction of stale, oversized tool outputs in model request
    /// history before a full context handoff is required. `None` (the default) disables it.
    /// Inherited across [`Self::handoff`].
    pub fn set_stale_tool_output_pruning(&mut self, pruning: Option<StaleToolOutputPruning>) {
        self.stale_tool_output_pruning = pruning.map(|mut cfg| {
            cfg.trigger_percent = cfg.trigger_percent.min(100);
            cfg
        });
    }

    /// Builder variant of [`Self::set_stale_tool_output_pruning`].
    pub fn with_stale_tool_output_pruning(
        mut self,
        pruning: Option<StaleToolOutputPruning>,
    ) -> Self {
        self.set_stale_tool_output_pruning(pruning);
        self
    }

    /// Returns the stale tool output micro-compaction settings, when enabled.
    pub fn stale_tool_output_pruning(&self) -> Option<&StaleToolOutputPruning> {
        self.stale_tool_output_pruning.as_ref()
    }

    /// Configures a prompt-cache friendly stride sliding window for inline media payloads across
    /// multi-step runs. `None` (the default) disables stride eviction. Inherited across
    /// [`Self::handoff`].
    pub fn set_tool_media_window(&mut self, window: Option<ToolMediaWindow>) {
        self.tool_media_window = window;
    }

    /// Builder variant of [`Self::set_tool_media_window`].
    pub fn with_tool_media_window(mut self, window: Option<ToolMediaWindow>) -> Self {
        self.set_tool_media_window(window);
        self
    }

    /// Returns the stride inline media sliding window settings, when enabled.
    pub fn tool_media_window(&self) -> Option<ToolMediaWindow> {
        self.tool_media_window
    }

    /// Replaces whole batches of oldest non-assistant inline media when the request
    /// exceeds the configured window. Returns the number of items replaced.
    pub fn prune_tool_media_window(&mut self, keep_recent: usize, evict_stride: usize) -> usize {
        ToolMediaWindow {
            keep_recent,
            evict_stride,
        }
        .prune(&self.model, &mut self.req)
    }

    /// Explicitly folds oversized tool outputs older than the `keep_recent` most recent ones in
    /// the request's provider raw history and neutral request history into compact placeholders.
    /// Adapters send `raw_history` first, followed by `chat_history`. Returns the number folded.
    pub fn prune_stale_tool_outputs(&mut self, mut keep_recent: usize, min_bytes: usize) -> usize {
        if min_bytes == 0 {
            return 0;
        }
        let outputs = self.outputs.clone();
        let reader = self.dispatch().output_reader(&self.ctx.base);
        let mut retain = |text: String| {
            let bytes = text.len();
            let reader = reader?;
            let id = outputs.retain(text)?;
            Some(reader.notice(&id, bytes))
        };
        let mut folded = prune_stale_chat_history_tool_outputs(
            &mut self.req.chat_history,
            &mut keep_recent,
            min_bytes,
            &mut retain,
        );
        if !self.req.raw_history.is_empty() {
            folded += self.model.prune_stale_tool_outputs(
                &mut self.req.raw_history,
                keep_recent,
                min_bytes,
                &mut retain,
            );
        }
        folded
    }

    fn maybe_prune_stale_tool_outputs(&mut self) {
        let Some(cfg) = self.stale_tool_output_pruning.clone() else {
            return;
        };
        if self.req.raw_history.is_empty() && self.req.chat_history.is_empty() {
            return;
        }
        if cfg.trigger_percent > 0 {
            let window = self.context_window().unwrap_or(125_000).max(1);
            let used_percent = self.current_usage.input_tokens.saturating_mul(100) / window;
            if used_percent < cfg.trigger_percent as u64 {
                return;
            }
        }
        self.prune_stale_tool_outputs(cfg.keep_recent_tool_outputs, cfg.min_output_bytes);
    }

    /// Returns whether the runner may execute the lowercased callable `name`.
    ///
    /// The name arrives as the model emitted it, so it still carries any routing prefix
    /// (`SA_`) that [`Self::definitions`] added. Allowlists are written in terms
    /// of the unprefixed names the caller registered — the same names `definitions(Some(..))`
    /// filters on — so the prefix is stripped before matching. Both spellings are accepted,
    /// since a caller may reasonably whitelist either.
    fn is_callable_allowed(&self, name_lowercase: &str) -> bool {
        callable_allowed(
            self.allowed_callables.as_ref(),
            &self.discovered,
            name_lowercase,
        )
    }

    /// Queue a steering message to interrupt the agent mid-run.
    /// Delivered after current tool execution, skips remaining tools.
    /// No effect if the completion has finished.
    pub fn steer(&mut self, message: impl Into<ContentPart>) {
        if self.done {
            return;
        }
        self.steering_message.push(message.into());
    }

    /// Queue a steering message with multiple content parts to interrupt the agent mid-run.
    pub fn steer_content(&mut self, content: Vec<ContentPart>) {
        if self.done {
            return;
        }
        self.steering_message.extend(content);
    }

    /// Returns the iter over the queued steering message content parts.
    pub fn steering_message_iter(&'_ self) -> core::slice::Iter<'_, ContentPart> {
        self.steering_message.iter()
    }

    /// Queue a follow-up message for the next safe user turn.
    /// Delivered with the current pending tool-call results when they finish, or at the next idle
    /// boundary when no tools are pending. Steering still takes priority.
    /// No effect if the completion has finished.
    pub fn follow_up(&mut self, message: impl Into<ContentPart>) {
        if self.done {
            return;
        }
        self.follow_up_message.push_back(message.into());
    }

    /// Queue a follow-up message with multiple content parts for the next safe user turn.
    pub fn follow_up_content(&mut self, content: Vec<ContentPart>) {
        if self.done {
            return;
        }
        self.follow_up_message.extend(content);
    }

    /// Returns the iter over the queued follow-up message content parts.
    pub fn follow_up_message_iter(&'_ self) -> std::collections::vec_deque::Iter<'_, ContentPart> {
        self.follow_up_message.iter()
    }

    /// Drops the current in-flight request after a transport-level model failure.
    ///
    /// This keeps accumulated chat history, usage, artifacts, and queued follow-up messages, but
    /// removes request content that was already sent to the failed completion. Long-lived callers
    /// can use this before processing newly queued input, so stale tool results are not resent.
    /// Pending, unexecuted tool calls are closed in the visible history before their raw provider
    /// history is pruned.
    pub fn discard_in_flight_request(&mut self) {
        self.discard_in_flight_request_with_interrupted_tool_outputs("tool call discarded", None);
        // The discarded task is over; later input must not replay its attachment bytes.
        self.prune_transient_inline_data();
    }

    /// Prunes completed tool interactions from the accumulated provider raw history.
    ///
    /// `req.raw_history` holds provider-native message JSON, so classification is
    /// delegated to the current model through
    /// [`CompletionFeaturesDyn::prune_tool_interactions`](crate::model::CompletionFeaturesDyn::prune_tool_interactions):
    /// only the provider knows its own wire shapes. Tool-call requests, their results,
    /// and items left without meaningful content are removed; visible text and reasoning
    /// stay untouched, except reasoning that is valid only together with a pruned call.
    ///
    /// Long-lived callers (for example subagent sessions) can invoke this at an idle
    /// boundary to reclaim context-window budget from tool payloads the model has already
    /// consumed. The call is a no-op unless the runner is idle, so an in-flight tool round
    /// is never left with an orphaned call or result.
    pub fn prune_req_raw_history(&mut self) {
        if !self.is_idle() || self.req.raw_history.is_empty() {
            return;
        }
        self.model
            .prune_tool_interactions(&mut self.req.raw_history);
    }

    fn discard_in_flight_request_with_interrupted_tool_outputs(
        &mut self,
        error: &str,
        reason: Option<&str>,
    ) {
        // Always close unanswered tool calls in the visible history, not only
        // when `pending_tool_calls` is non-empty. In the primary recovery
        // scenario (a tool round was executed and the model's follow-up transport
        // failed) `pending_tool_calls` has already been drained, yet the visible
        // `chat_history` still carries a `ToolCall` with no matching result.
        // Leaving it would make the persisted history unreplayable (providers
        // reject a tool call without a result). `append_interrupted_tool_outputs`
        // is a no-op when every call already has a result, so this is safe
        // unconditionally.
        self.append_interrupted_tool_outputs(error, reason);
        self.req.prompt.clear();
        self.req.content.clear();
        self.req.documents.clear();
        self.req.role = None;
        self.req.tool_choice_required = false;
        self.req.output_schema = None;
        self.pending_tool_calls.clear();
        self.discard_pending_tool_call_raw_history();
    }

    /// Stops the current task while keeping the runner reusable for later input.
    ///
    /// This drops in-flight request state, pending tools, queued steering, and queued follow-up
    /// text, but it does not mark the runner done. The conversation the next request replays
    /// (including a seeded history whose first turn never completed) is kept. The returned output
    /// is recorded as the latest idle-state output and includes accumulated usage/history so
    /// observers can account for work already performed before the stop.
    pub fn stop_current_task(&mut self, mut output: AgentOutput) -> AgentOutput {
        self.discard_in_flight_request_with_interrupted_tool_outputs(
            "tool call stopped",
            Some(&output.content),
        );
        self.steering_message.clear();
        self.follow_up_message.clear();
        self.implicit_context = None;
        self.prune_transient_inline_data();

        output.tool_calls = self.tool_calls.clone();
        output.artifacts = self.artifacts.clone();
        self.intermediate_output(output)
    }

    /// Drops inline attachment bytes from the provider raw history once the task that sent
    /// them has ended; see [`Self::set_transient_inline_data`].
    fn prune_transient_inline_data(&mut self) {
        if self.transient_inline_data && !self.req.raw_history.is_empty() {
            self.model.prune_inline_media(&mut self.req.raw_history);
        }
    }

    fn append_interrupted_tool_outputs(&mut self, error: &str, reason: Option<&str>) {
        let calls = Self::unanswered_tool_calls(&self.chat_history);
        if calls.is_empty() {
            return;
        }

        let reason = reason.map(str::trim).filter(|reason| !reason.is_empty());
        let output = match reason {
            Some(reason) => json!({"error": error, "reason": reason}),
            None => json!({"error": error}),
        };
        let content = calls
            .into_iter()
            .map(|(name, call_id)| ContentPart::ToolOutput {
                name,
                output: output.clone(),
                is_error: Some(true),
                call_id,
                remote_id: None,
            })
            .collect::<Vec<_>>();

        let message = Message {
            role: "tool".to_string(),
            content,
            ..Default::default()
        };
        // After a model switch the request replays the neutral history, which holds the same
        // calls; it survives the interruption, so it must be answered there too.
        if !Self::unanswered_tool_calls(&self.req.chat_history).is_empty() {
            self.req.chat_history.push(message.clone());
        }
        self.chat_history.push(message);
    }

    /// Set an implicit context message that is automatically included in the next request.
    pub fn implicit_context(&mut self, message: Message) {
        self.implicit_context = Some(message);
    }

    /// Selects the model label to use for subsequent completion turns.
    pub fn set_model(&mut self, model: Option<String>) {
        self.req.model = model;
    }

    /// Selects the reasoning/thinking effort to use for subsequent completion turns.
    pub fn set_effort(&mut self, effort: Option<ModelEffort>) {
        self.req.effort = effort;
    }

    /// Selects the tool definitions to use for subsequent completion turns.
    pub fn set_tools(&mut self, tools: Vec<FunctionDefinition>) {
        self.req.tools = tools;
        self.discovered.reset_definitions();
        self.scoped_offers.clear();
        self.track_scoped_offers();
    }

    fn scoped_offer_definitions(&self) -> BTreeMap<String, FunctionDefinition> {
        let names: Vec<_> = self
            .req
            .tools
            .iter()
            .map(|tool| tool.name.clone())
            .collect();
        self.ctx
            .scoped_tool_definitions(Some(&names))
            .into_iter()
            .map(|tool| (tool.name.clone(), tool))
            .collect()
    }

    fn track_scoped_offers(&mut self) {
        if self.ctx.base.get_state::<RequestToolCatalog>().is_some() {
            self.scoped_offers
                .extend(self.scoped_offer_definitions().into_keys());
        }
    }

    /// Accumulate usage from an intermediate step into the runner's total usage.
    pub fn accumulate(&mut self, other: &Usage) {
        self.total_usage.accumulate(other);
    }

    /// Accumulate tool usage from an intermediate step into the runner's total tools usage.
    pub fn accumulate_tools_usage(&mut self, other: &HashMap<String, Usage>) {
        for (tool, usage) in other.iter() {
            self.tools_usage
                .entry(tool.clone())
                .or_default()
                .accumulate(usage);
        }
    }

    /// Returns whether the current runner should be compacted based on its context usage.
    ///
    /// Also returns `true` while an admitted [`COMPACT_CONTEXT_TOOL`] request is pending (see
    /// [`Self::set_self_compaction`]), so a host compacting on this signal runs the compaction
    /// the model asked for.
    pub fn needs_compaction_with<F>(&self, pending_tokens: F) -> bool
    where
        F: FnOnce() -> u64,
    {
        if matches!(self.pending_compaction(), Some(Ok(_))) {
            return true;
        }
        // Compact at 80% of the model's context window, leaving headroom for the
        // compaction round itself plus the next turn's output. An unknown window
        // falls back to a conservative 100k input tokens — small enough for
        // every current provider default.
        self.current_usage
            .input_tokens
            .saturating_add(pending_tokens())
            >= compaction::forced_threshold(self.context_window())
    }

    /// The model's context window, when it reports one.
    fn context_window(&self) -> Option<u64> {
        (self.model.context_window > 0).then_some(self.model.context_window as u64)
    }

    /// Context the latest turn ended with: its input plus the output now in the history.
    ///
    /// Before the first turn (a runner seeded with a long conversation), or when the provider
    /// reports no usage, the conversation to be replayed is estimated instead.
    fn context_tokens(&self) -> u64 {
        let reported = self
            .current_usage
            .input_tokens
            .saturating_add(self.current_usage.output_tokens);
        if reported > 0 {
            return reported;
        }
        self.neutral_history()
            .iter()
            .flat_map(|message| &message.content)
            .map(|part| part.estimated_tokens() as u64)
            .sum::<u64>()
            .saturating_add(anda_core::estimate_tokens(&self.req.instructions) as u64)
    }

    /// Validates a pending [`COMPACT_CONTEXT_TOOL`] request; `None` when self-compaction is off
    /// or no such call is pending.
    fn pending_compaction(&self) -> Option<Result<CompactContextArgs, String>> {
        let state = self.self_compaction.as_ref()?;
        compaction::admit(
            &state.config,
            &self.pending_tool_calls,
            self.context_tokens(),
            self.context_window(),
            state.after_handoff && self.turns <= 1,
        )
    }

    /// Records the user input the upcoming request carries, so a compaction the model asks for
    /// before acting on it can deliver it again, and returns the context note due for it.
    fn prepare_self_compaction(&mut self) -> Option<Message> {
        self.self_compaction.as_ref()?;
        let user_turn = self.req.role.as_deref() != Some("tool");
        let input = if user_turn {
            let mut parts = Vec::new();
            if let Some(datetime) = rfc3339_datetime(unix_ms())
                && let Some(message) = self.req.documents.to_message(&datetime)
            {
                parts.extend(message.content);
            }
            if !self.req.prompt.is_empty() {
                parts.push(self.req.prompt.clone().into());
            }
            parts.extend(self.req.content.iter().cloned());
            parts
        } else {
            Vec::new()
        };
        // New to this request: its input or tool outputs, plus outputs committed ahead of a
        // follow-up.
        let incoming = self
            .req
            .chat_history
            .iter()
            .filter(|message| message.role == "tool")
            .flat_map(|message| &message.content)
            .chain(if user_turn {
                input.iter()
            } else {
                self.req.content.iter()
            })
            .map(|part| part.estimated_tokens() as u64)
            .sum::<u64>();
        let used = self.context_tokens();
        let window = self.context_window();

        let state = self.self_compaction.as_mut()?;
        state.turn_input = user_turn.then_some(TurnInput {
            content: input,
            implicit_context: None,
        });
        state.context_note(!user_turn, used, incoming, window)
    }

    #[cfg(test)]
    fn add_discovered_tools_from_output(&mut self, tool_name: &str, output: &Json) {
        self.discovered.observe_output(tool_name, output);
    }

    fn native_tool_additions(&self) -> bool {
        self.model.supports_tool_additions(self.req.effort)
    }

    fn merge_discovered_tools_into_request(&mut self, req: &mut CompletionRequest) {
        // A native turn can activate tools discovered earlier on a non-native turn.
        if self
            .discovered
            .merge_into_request_with(req, self.native_tool_additions())
        {
            self.discovered.set_merge_policy(Some(true));
        }
    }

    fn compact_discovery_tool_output_for_context(&self, tool_name: &str, output: &mut Json) {
        self.discovered.compact_output_for_request_with(
            tool_name,
            output,
            &self.req.tools,
            self.native_tool_additions(),
        );
    }

    // Drains all queued input into a single user turn. Follow-up messages are placed before
    // steering messages to preserve the deferred user intent when an operator also injects
    // steering.
    fn drain_queued_message(&mut self) -> Option<Vec<ContentPart>> {
        let mut msgs: Vec<ContentPart> = self.follow_up_message.drain(..).collect();
        msgs.append(&mut self.steering_message);
        if msgs.is_empty() { None } else { Some(msgs) }
    }

    // Like `drain_queued_message`, but only when steering is queued.
    fn drain_steering_message(&mut self) -> Option<Vec<ContentPart>> {
        if self.steering_message.is_empty() {
            None
        } else {
            self.drain_queued_message()
        }
    }

    fn set_next_user_content(&mut self, content: Vec<ContentPart>) {
        self.req.content = content;
        self.req.role = Some("user".to_string());
    }

    fn has_request_input(&self) -> bool {
        !self.req.prompt.is_empty()
            || !self.req.content.is_empty()
            || !self.req.documents.is_empty()
    }

    /// Tool calls in `messages` that have no output yet, as `(name, call_id)` pairs. An output
    /// answers the call with the same id, or the call with the same name when neither has one.
    fn unanswered_tool_calls(messages: &[Message]) -> Vec<(String, Option<String>)> {
        let mut pending: Vec<(String, Option<String>)> = Vec::new();

        for part in messages.iter().flat_map(|message| &message.content) {
            match part {
                ContentPart::ToolCall { name, call_id, .. } => {
                    pending.push((name.clone(), call_id.clone()));
                }
                ContentPart::ToolOutput { name, call_id, .. } => {
                    if let Some(pos) =
                        pending.iter().position(|(pending_name, pending_id)| {
                            match (pending_id, call_id) {
                                (Some(pending_id), Some(call_id)) => pending_id == call_id,
                                (None, None) => pending_name == name,
                                _ => false,
                            }
                        })
                    {
                        pending.remove(pos);
                    }
                }
                _ => {}
            }
        }

        pending
    }

    fn discard_pending_tool_call_raw_history(&mut self) {
        if let Some(start) = self.pending_tool_call_raw_history_start.take() {
            self.model
                .prune_unanswered_tool_calls(&mut self.req.raw_history, start);
            // While a tool round is pending, the request history holds only that round's
            // committed outputs, which would be orphaned once their calls are pruned.
            self.req.chat_history.clear();
        }
    }

    fn stream_placeholder(&self) -> Self {
        Self {
            done: true,
            unbound: self.unbound,
            turns: self.turns,
            ..Self::new(
                self.ctx.clone(),
                CompletionRequest::default(),
                self.model.clone(),
                Vec::new(),
            )
        }
    }

    /// Execute the next step.
    /// - Calls the model completion.
    /// - Automatically handles tool/agent calls and writes the results back to the conversation history.
    /// - If there are more steps, it constructs the next request and returns the current intermediate result.
    /// - If completed or failed, it returns the final result; the next call will return `Ok(None)`.
    /// - In unbound mode, an idle boundary returns the latest step output without finalizing. A
    ///   later call returns `Ok(None)` until new input is queued.
    ///
    pub async fn next(&mut self) -> Result<Option<AgentOutput>, BoxError> {
        let observer = self.text_observer.take();
        if self.done {
            return Ok(None);
        }

        let token = self.ctx.base.cancellation_token();
        let scope = self.ctx.base.get_state::<crate::subagent::SubAgentScope>();
        let deadline = async {
            match &scope {
                Some(scope) => scope.deadline().await,
                None => std::future::pending().await,
            }
        };
        let reason = tokio::select! {
            biased;
            _ = token.cancelled() => "operation cancelled",
            _ = deadline => crate::subagent::SUBAGENT_ROOT_DEADLINE_EXCEEDED,
            res = self.inner_next(observer) => match res {
                // `model_request` and `admit_request` also enforce the root deadline; if they
                // observe expiry before the outer timer fires, finalize the runner the same way.
                Err(err) if err.is::<crate::subagent::RootDeadlineExceeded>() => {
                    crate::subagent::SUBAGENT_ROOT_DEADLINE_EXCEEDED
                }
                res => return res,
            },
        };
        // Interrupted tool calls need paired error outputs before history can be replayed.
        self.discard_in_flight_request_with_interrupted_tool_outputs(
            "tool call interrupted by cancellation",
            Some(reason),
        );
        Ok(Some(self.final_output(AgentOutput {
            failed_reason: Some(reason.into()),
            ..Default::default()
        })))
    }

    /// Summarizes the current conversation into a single handoff message and swaps in a fresh
    /// runner seeded with that summary, discarding the bloated history. Pending tool calls are
    /// executed first unless queued steering interrupts them; their outputs are summarized with
    /// the history, and interrupted calls are closed before compaction so provider tool-call
    /// requirements are not stranded. Pending request input, queued follow-up and steering input,
    /// and the implicit context move to the replacement runner, so user intent is delivered after
    /// the handoff instead of being folded into the summary. A failed summary leaves this runner
    /// usable; outputs of tool calls it already executed stay queued for its next step.
    ///
    /// When the model requested the compaction through [`COMPACT_CONTEXT_TOOL`] (see
    /// [`Self::set_self_compaction`]), its own handoff becomes the summary and no summary turn
    /// is sent; `compaction_prompt` is then unused. If it asked before acting on its latest user
    /// input, that input is delivered again verbatim after the summary.
    ///
    /// When the compaction interrupts work the model has not finished, such as a tool round
    /// whose outputs were folded into the summary, and nothing else is queued, the replacement
    /// runner is given [`COMPACTION_CONTINUE_PROMPT`] so the task resumes instead of stalling.
    pub async fn handoff(
        &mut self,
        compaction_prompt: Option<String>,
    ) -> Result<(Self, AgentOutput), BoxError> {
        if self.done {
            return Err("completion already finalized".into());
        }
        // A request the model made carries its handoff, so it needs no summary turn.
        let requested = self.pending_compaction().and_then(Result::ok);
        // Tool calls or outputs the model has not answered yet: the task is mid-flight.
        let interrupted = !self.pending_tool_calls.is_empty()
            || (self.req.role.as_deref() == Some("tool") && !self.req.content.is_empty());

        if !self.pending_tool_calls.is_empty() {
            // Answering the model's own request runs no tool, so steering need not interrupt it.
            if self.steering_message.is_empty() || requested.is_some() {
                if self.has_request_input() {
                    return Err(
                        "cannot compact while pending tool calls and request input are both queued"
                            .into(),
                    );
                }

                self.execute_pending_tool_calls_into_request(requested.is_some())
                    .await;
            } else {
                self.discard_in_flight_request_with_interrupted_tool_outputs(
                    "tool call interrupted by steering",
                    None,
                );
            }
        }

        // Input the model asked to compact before acting on. Nothing below fails once the
        // model wrote the handoff, so taking it cannot strand it.
        let redeliver = match (&requested, &mut self.self_compaction) {
            (Some(_), Some(state)) => state.turn_input.take(),
            _ => None,
        };
        self.sync_model_for_next_turn();
        // Pending tool outputs answer calls already in the history, so they are summarized with
        // it. Pending user input is not: it becomes the replacement runner's next request.
        let tool_outputs = (self.req.role.as_deref() == Some("tool")
            && !self.req.content.is_empty())
        .then(|| Message {
            role: "tool".into(),
            content: self.req.content.clone(),
            ..Default::default()
        });
        let mut output = match requested {
            Some(args) => AgentOutput {
                content: args.handoff,
                ..Default::default()
            },
            None => {
                let prompt = compaction_prompt.unwrap_or_else(|| COMPACTION_PROMPT.to_string());
                self.summarize(prompt, tool_outputs.clone()).await?
            }
        };
        let summary = output.content.trim().to_string();
        output.model = Some(self.model.model_name());
        output.raw_history.clear();
        if let Some(mut message) = tool_outputs {
            if self.transient_inline_data {
                strip_inline_data(std::slice::from_mut(&mut message));
            }
            self.chat_history.push(message);
            self.req.role = None;
            self.req.content.clear();
        }
        let proxied_tools = self.proxied_tool_context().await;
        let output = self.final_output(output);

        // The summary seeds the next conversation as its first message. It lives in `chat_history`
        // for the first request and migrates into the runner's raw history on later turns.
        let compaction_msg = Message {
            role: "assistant".into(),
            content: vec![summary.into()],
            timestamp: Some(unix_ms()),
            ..Default::default()
        };

        let mut req = std::mem::take(&mut self.req);
        req.raw_history.clear();
        let mut restored_history = vec![compaction_msg];
        if let Some(tasks) = self
            .ctx
            .base
            .get_state::<crate::extension::todo::TodoSession>()
            && let Some(text) = tasks.format_for_injection()
        {
            restored_history.push(Message {
                role: "assistant".into(),
                content: vec![text.into()],
                timestamp: Some(unix_ms()),
                ..Default::default()
            });
        }
        req.chat_history = restored_history.clone();
        let mut runner = self
            .ctx
            .clone()
            .completion_iter(req, Vec::new())
            .reserve_chat_history(restored_history);
        runner.req.chat_history.extend(proxied_tools.clone());
        runner.proxied_tools = proxied_tools;
        runner.set_unbound(self.unbound);
        runner.transient_inline_data = self.transient_inline_data;
        runner.max_tool_output_bytes = self.max_tool_output_bytes;
        runner.stale_tool_output_pruning = self.stale_tool_output_pruning.clone();
        runner.tool_media_window = self.tool_media_window;
        // `self` is finalized above, so its remaining state moves into the replacement runner.
        runner.resources = std::mem::take(&mut self.resources);
        // The handoff text may name outputs the model still wants to read.
        runner.outputs = std::mem::take(&mut self.outputs);
        runner.scoped_offers.append(&mut self.scoped_offers);
        runner.discovered = std::mem::take(&mut self.discovered);
        runner.discovered.reset_selection_counts();
        runner.follow_up_message = std::mem::take(&mut self.follow_up_message);
        runner.steering_message = std::mem::take(&mut self.steering_message);
        runner.implicit_context = self.implicit_context.take();
        runner.allowed_callables = self.allowed_callables.take();
        runner.self_compaction = self.self_compaction.take().map(CompactionState::renew);

        if let Some(input) = redeliver {
            // Ahead of anything queued later, as the model received it. Queued steering still
            // follows in the same turn, as it does after any follow-up.
            let queued = std::mem::take(&mut runner.follow_up_message);
            runner.follow_up_message = input.content.into();
            runner.follow_up_message.extend(queued);
            if runner.implicit_context.is_none() {
                runner.implicit_context = input.implicit_context;
            }
        } else if interrupted && runner.is_idle() {
            // Queued input, including steering, already moves the task on.
            runner.follow_up(COMPACTION_CONTINUE_PROMPT.to_string());
        }
        Ok((runner, output))
    }

    /// Runs the summary turn of [`Self::handoff`] and validates its output.
    ///
    /// Summarization is speculative: a failed response must not finalize or drain this runner.
    async fn summarize(
        &mut self,
        prompt: String,
        tool_outputs: Option<Message>,
    ) -> Result<AgentOutput, BoxError> {
        // Clone once for the speculative summary turn; on failure `self.req` stays intact so the
        // runner can continue, and on success it is moved into the replacement runner.
        let mut summary_req = self.req.clone();
        // The summary turn drops `tools`. Replayed provider thinking blocks are bound to the
        // tool set they were produced with (Claude's preserved-thinking check rejects them once
        // it changes), and a summary does not need that reasoning, so this one request replays
        // the provider-neutral history instead, as a model switch does.
        if !summary_req.raw_history.is_empty() {
            summary_req.raw_history.clear();
            summary_req.chat_history = self.neutral_history();
        }
        if let Some(message) = tool_outputs {
            summary_req.chat_history.push(message);
        }
        summary_req.role = Some("user".into());
        summary_req.prompt.clear();
        summary_req.documents.clear();
        summary_req.content = vec![prompt.into()];
        summary_req.tools.clear();
        summary_req.tool_choice_required = false;
        summary_req.output_schema = None;
        if let Some(window) = self.tool_media_window {
            window.prune(&self.model, &mut summary_req);
        }

        self.turns += 1;
        let token = self.ctx.cancellation_token();
        let output = tokio::select! {
            _ = token.cancelled() => return Err("operation cancelled".into()),
            result = self.model_request(summary_req) => result?,
        };
        self.accumulate(&output.usage);
        if let Some(reason) = &output.failed_reason {
            return Err(reason.clone().into());
        }
        if output.content.trim().is_empty() {
            return Err("context compaction produced an empty summary".into());
        }
        if !output.tool_calls.is_empty() {
            return Err("context compaction attempted a tool call".into());
        }
        Ok(output)
    }

    /// Finalize the completion with an optional prompt.
    ///
    /// Queued messages, plus the optional prompt, are processed through the normal runner flow.
    /// If the runner is already idle, finalization returns the latest intermediate output with
    /// accumulated usage, tool calls, artifacts, and chat history attached.
    pub async fn finalize(&mut self, prompt: Option<String>) -> Result<AgentOutput, BoxError> {
        if self.done {
            return Err("completion already finalized".into());
        }

        self.unbound = false;

        if let Some(prompt) = prompt {
            self.follow_up_message.push_back(prompt.into());
        }

        if self.is_idle() {
            return Ok(self.final_idle_output());
        }
        self.run_to_end().await
    }

    /// Steps until the runner stops producing output, returning the last step, or the first one
    /// that reports a `failed_reason`.
    pub(crate) async fn run_to_end(&mut self) -> Result<AgentOutput, BoxError> {
        let mut last: Option<AgentOutput> = None;
        while let Some(step) = self.next().await? {
            if step.failed_reason.is_some() {
                return Ok(step);
            }
            last = Some(step);
        }

        last.ok_or_else(|| "completion runner returned no output".into())
    }

    /// Call dispatch under this runner's current tool offer and policies.
    fn dispatch(&self) -> CallableDispatch {
        CallableDispatch::new(
            self.ctx.clone(),
            self.allowed_callables.clone(),
            self.discovered.clone(),
            self.resources.clone(),
        )
        .with_runner_policy(
            self.history_tools.as_ref(),
            &self.req.tools,
            self.native_tool_additions(),
            self.self_compaction.is_some(),
        )
        .with_outputs(self.outputs.clone(), self.max_tool_output_bytes)
    }

    /// Executes the pending tool and agent calls, leaving their outputs as the request content
    /// for the next turn. Returns `false` when no call was pending.
    ///
    /// Calls run concurrently, except that one declared [`ToolEffect::Mutating`] waits for the
    /// calls before it and holds back the calls after it. A model that edits a file and then
    /// tests it in one turn gets that order.
    ///
    /// `compaction_accepted` is set by [`Self::handoff`] when it is performing the pending
    /// [`COMPACT_CONTEXT_TOOL`] request; the runner answers that call itself either way.
    async fn execute_pending_tool_calls_into_request(&mut self, compaction_accepted: bool) -> bool {
        // Judged against the whole batch, so before it is drained.
        let compaction = self.pending_compaction();
        let tool_calls = std::mem::take(&mut self.pending_tool_calls);
        if tool_calls.is_empty() {
            return false;
        }

        // Discovery output and activation must agree with the model that will receive them.
        self.sync_model_for_next_turn();
        let mut calls: Vec<(ToolEffect, BoxPinFut<CompletedCall>)> =
            Vec::with_capacity(tool_calls.len());
        let dispatch = self.dispatch();
        let round_guard = dispatch.cancellation.clone().drop_guard();
        for tool in tool_calls {
            let tool_name = tool.name.to_ascii_lowercase();

            if self.self_compaction.is_some() && tool_name == COMPACT_CONTEXT_TOOL {
                let output = match &compaction {
                    _ if compaction_accepted => ToolOutput::new(json!({ "status": "accepted" })),
                    Some(Err(err)) => tool_error(err.clone()),
                    // Admitted, yet the host stepped on instead of compacting.
                    _ => tool_error(format!(
                        "{COMPACT_CONTEXT_TOOL} is unavailable in this session; continue without it"
                    )),
                };
                let completed = CompletedCall {
                    target_name: tool.name.clone(),
                    tool,
                    output,
                    elapsed: Duration::ZERO,
                };
                calls.push((ToolEffect::Undeclared, Box::pin(async move { completed })));
                continue;
            }

            let mut call = dispatch.clone();
            call.call_id = tool.call_id.clone();
            let prepared = call
                .prepare_call(&self.ctx.base, tool.name.clone(), tool.args.clone())
                .await;
            let effect = prepared
                .as_ref()
                .map(|prepared| prepared.effect)
                .unwrap_or_default();
            let run = async move {
                let started = Instant::now();
                let (target_name, output) = match prepared {
                    Ok(prepared) => (
                        prepared.target_name,
                        prepared
                            .run
                            .await
                            .unwrap_or_else(|err| tool_error(err.to_string())),
                    ),
                    Err(err) => (tool.name.clone(), tool_error(err.to_string())),
                };
                CompletedCall {
                    tool,
                    target_name,
                    output,
                    elapsed: started.elapsed(),
                }
            };
            calls.push((effect, Box::pin(run)));
        }

        let results = run_in_effect_order(calls).await;
        // Asked before the guard cancels this round, which revokes every permission.
        let reader = dispatch.output_reader(&self.ctx.base);
        drop(round_guard);
        let shortened = self.outputs.settle(results.iter().map(|call| {
            let view = call.output.model_output.as_ref()?;
            Some(view.text.as_str())
        }));
        self.discovered = dispatch.take_discovered();
        for (call, shortened) in results.into_iter().zip(shortened) {
            let CompletedCall {
                mut tool,
                target_name,
                output: mut res,
                elapsed,
            } = call;
            let mut usage = res.usage.clone();
            // usage.requests originally counts internal calls; reset it to 1 so it
            // represents this single model-triggered invocation, keeping per-tool call
            // counts meaningful.
            usage.requests = 1;
            self.tools_usage
                .entry(target_name.to_ascii_lowercase())
                .or_default()
                .accumulate(&usage);
            self.accumulate_tools_usage(&res.tools_usage);
            self.accumulate(&res.usage);
            // Every call needs an output, even a failed one.
            // GPT-5: An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.
            let limit = self
                .max_tool_output_bytes
                .filter(|_| !observes_discovery(&target_name));
            let retain = |text: &str| {
                let reader = reader?;
                let id = self.outputs.retain(text.to_string())?;
                Some(reader.notice(&id, text.len()))
            };
            let (mut output, guarded) = tool_output_for_model(&res, limit, retain);
            self.compact_discovery_tool_output_for_context(&target_name, &mut output);
            let elapsed_ms = elapsed.as_millis() as u64;
            self.tools_stats
                .entry(target_name.to_ascii_lowercase())
                .or_default()
                .accumulate(&ToolStats {
                    calls: 1,
                    errors: u64::from(res.is_error == Some(true)),
                    // Tools that page or cap their own output say so in a `truncated` field.
                    truncated: u64::from(
                        guarded
                            || shortened
                            || res.output["truncated"] == Json::Bool(true)
                            || res.output["scan_truncated"] == Json::Bool(true),
                    ),
                    output_bytes: model_text_bytes(&output) as u64,
                    elapsed_ms,
                    max_elapsed_ms: elapsed_ms,
                });
            self.req.content.push(ContentPart::ToolOutput {
                name: tool.name.clone(),
                output,
                is_error: res.is_error,
                call_id: tool.call_id.clone(),
                remote_id: tool.remote_id,
            });

            self.artifacts.append(&mut res.artifacts);
            tool.result = Some(res);
            self.tool_calls.push(tool);
        }
        self.req.role = Some("tool".to_string());
        true
    }

    /// Re-resolves the routed model for the upcoming turn, dropping accumulated
    /// provider-native history when the routing lands on a different model.
    ///
    /// The registry behind [`Models::resolve`](crate::model::Models::resolve) is live: a host can
    /// swap the active model (or reload its model configs) while a long-lived runner is mid
    /// conversation, so the model that serves the next turn is not necessarily the one that served
    /// the last. [`CompletionRequest::raw_history`] holds the previous model's *own* message JSON
    /// — OpenAI `input_text` parts, Anthropic content blocks, Gemini parts — and replaying that to
    /// a different provider makes the request unparseable, so the provider rejects the whole call
    /// (`unknown variant 'input_text'`) and the conversation is wedged until the process restarts.
    ///
    /// So when the model changes, the raw history is dropped and the provider-neutral
    /// [`Self::chat_history`] is replayed in its place. That costs the round its per-turn opaque
    /// state (thinking signatures and the like) — the very thing `raw_history` exists to preserve —
    /// but a resumed conversation already replays without it, and adapters must tolerate that.
    ///
    /// The replay is [`Self::history_prefix`], the runner's note index and proxied tools, then
    /// [`Self::chat_history`]: the runner only accumulates the messages it generates, so the
    /// conversation the caller seeded the request with lives nowhere else once the first turn has
    /// cleared `req.chat_history` — it survives only inside the raw history that is being dropped
    /// here. Apart from those two, `self.req.chat_history` is always a subset of
    /// `self.chat_history` at this point (the other writer,
    /// [`Self::commit_tool_outputs_to_history`], appends to both), so overwriting it neither
    /// duplicates nor drops a message.
    fn sync_model_for_next_turn(&mut self) {
        let label = self.req.model.as_deref().unwrap_or(&self.ctx.label);
        let Some(model) = self.ctx.models.resolve(label) else {
            return;
        };

        if model.model_name() != self.model.model_name() && !self.req.raw_history.is_empty() {
            log::info!(
                "model changed from {} to {}, replaying the provider-neutral chat history",
                self.model.model_name(),
                model.model_name()
            );
            self.req.raw_history.clear();
            self.pending_tool_call_raw_history_start = None;
            self.req.chat_history = self.neutral_history();
        }

        self.model = model;
    }

    /// The conversation so far as provider-neutral messages: [`Self::history_prefix`], the
    /// proxied tools and note index, then the messages this runner generated. Used in place of
    /// `raw_history` when the provider-native copy cannot be replayed.
    fn neutral_history(&self) -> Vec<Message> {
        let generated = self.generated_history();
        let mut history = Vec::with_capacity(self.history_prefix.len() + generated.len() + 2);
        history.extend_from_slice(&self.history_prefix);
        history.extend(self.proxied_tools.clone());
        if let Some(note) = &self.note_context
            && self.catalog_permits_note_context()
        {
            history.push(note.clone());
        }
        history.extend_from_slice(generated);
        history
    }

    /// The messages this runner generated. `reserve_chat_history` seeds `chat_history` with
    /// messages that are also in the request, so the prefix is skipped when it is at the front.
    fn generated_history(&self) -> &[Message] {
        self.chat_history
            .strip_prefix(self.history_prefix.as_slice())
            .unwrap_or(&self.chat_history)
    }

    fn commit_tool_outputs_to_history(&mut self) {
        if self.req.role.as_deref() != Some("tool") || self.req.content.is_empty() {
            return;
        }

        let mut msg = Message {
            role: "tool".to_string(),
            content: std::mem::take(&mut self.req.content),
            ..Default::default()
        };

        self.req.chat_history.push(msg.clone());
        if self.transient_inline_data {
            strip_inline_data(std::slice::from_mut(&mut msg));
        }
        self.chat_history.push(msg);
        self.req.role = None;
    }

    /// The schemas of the tools the model called through [`TOOLS_CALL_NAME`], latest first.
    ///
    /// A handoff drops the discovery output that showed them, and the model would have to select
    /// each tool again. Declaring them instead would invalidate the cached tools and instructions.
    async fn proxied_tool_context(&self) -> Option<Message> {
        let dispatch = self.dispatch();
        if !dispatch.should_hint_proxy(&self.ctx.base) {
            return None;
        }
        let mut names: Vec<String> = Vec::new();
        for call in self.tool_calls.iter().rev() {
            let Some(target) = ToolsCallArgs::from_tool_call(call) else {
                continue;
            };
            let name = target.name.to_ascii_lowercase();
            if !names.contains(&name)
                && dispatch.proxy_target(&self.ctx.base, &name)
                && dispatch.policy_permits(&self.ctx.base, &name)
            {
                names.push(name);
            }
        }
        if names.is_empty() {
            return None;
        }
        let mut by_name: HashMap<String, FunctionDefinition> =
            AgentContext::definitions(&self.ctx, Some(&names))
                .await
                .into_iter()
                .map(|definition| (definition.name.to_ascii_lowercase(), definition))
                .collect();
        let mut remaining = MAX_PROXIED_TOOL_CONTEXT_BYTES;
        let definitions: Vec<FunctionDefinition> = names
            .iter()
            .filter_map(|name| by_name.remove(name))
            .filter(|definition| {
                let bytes = serde_json::to_vec(definition).map_or(usize::MAX, |bytes| bytes.len());
                let fits = bytes <= remaining;
                if fits {
                    remaining -= bytes;
                }
                fits
            })
            .collect();
        if definitions.is_empty() {
            return None;
        }
        Some(Message {
            role: "assistant".into(),
            content: vec![
                format!(
                    "Tools I called through {TOOLS_CALL_NAME} before this summary. I can keep calling them that way without selecting them again:\n{}",
                    serde_json::to_string(&definitions).ok()?
                )
                .into(),
            ],
            timestamp: Some(unix_ms()),
            ..Default::default()
        })
    }

    fn catalog_permits_note_context(&self) -> bool {
        let base = &self.ctx.base;
        base.get_state::<RequestToolCatalog>()
            .is_none_or(|catalog| {
                catalog.is_visible(base, NoteTool::NAME)
                    && catalog.0.executable(base, NoteTool::NAME)
            })
    }

    /// Loads the note index into the request once per runner, ahead of its first user turn.
    async fn load_note_context(&mut self) -> Result<(), BoxError> {
        use crate::extension::note::{NoteContextConfig, load_note_summary};

        if self.note_context_loaded {
            return Ok(());
        }
        // Child contexts inherit the config, so also require that this request offers the
        // tool: internal or nested completions without it must not load the note store.
        if self.ctx.tools.contains_lowercase(NoteTool::NAME)
            && self
                .req
                .tools
                .iter()
                .any(|tool| tool.name.eq_ignore_ascii_case(NoteTool::NAME))
            && self.is_callable_allowed(NoteTool::NAME)
            && self.catalog_permits_note_context()
            && let Some(config) = self.ctx.base.get_state::<NoteContextConfig>()
            && let Some(text) = load_note_summary(&self.ctx, &config).await?
        {
            let message = Message {
                role: "assistant".into(),
                content: vec![text.into()],
                timestamp: Some(unix_ms()),
                ..Default::default()
            };
            self.req.chat_history.push(message.clone());
            // Not added to `chat_history`: persisted or resumed conversations would otherwise
            // keep a stale copy beside the fresh index each new runner loads.
            self.note_context = Some(message);
        }
        self.note_context_loaded = true;
        Ok(())
    }

    fn prepare_request_tools(&mut self, req: &mut CompletionRequest) {
        let base = &self.ctx.base;
        let catalog = base.get_state::<RequestToolCatalog>();
        if let Some(catalog) = &catalog {
            let current = self.scoped_offer_definitions();
            self.scoped_offers.extend(current.keys().cloned());
            req.tools.retain_mut(|definition| {
                let name = definition.name.to_ascii_lowercase();
                if !self.scoped_offers.contains(&name) {
                    return true;
                }
                let Some(current) = current.get(&name) else {
                    return false;
                };
                if catalog.0.revision(base, &name).is_some() {
                    definition.clone_from(current);
                }
                true
            });
        }

        self.discovered.refresh_scoped(base);
        self.merge_discovered_tools_into_request(req);
        if let Some(catalog) = catalog {
            req.tools
                .retain(|def| catalog.is_visible(&self.ctx.base, &def.name));
        }
    }

    async fn inner_next(
        &mut self,
        observer: Option<crate::model::TextObserver>,
    ) -> Result<Option<AgentOutput>, BoxError> {
        let mut tool_round = false;
        if !self.pending_tool_calls.is_empty()
            && let Some(content) = self.drain_steering_message()
        {
            self.discard_in_flight_request_with_interrupted_tool_outputs(
                "tool call interrupted by steering",
                None,
            );
            self.set_next_user_content(content);
        } else if !self.has_request_input() {
            // Automatically execute the pending tool/agent calls.
            if self.execute_pending_tool_calls_into_request(false).await {
                tool_round = true;
                // Queued follow-up rides along as its own user turn after the tool outputs.
                let follow_up: Vec<ContentPart> = self.follow_up_message.drain(..).collect();
                if !follow_up.is_empty() {
                    self.commit_tool_outputs_to_history();
                    self.set_next_user_content(follow_up);
                }
            } else if let Some(content) = self.drain_queued_message() {
                self.set_next_user_content(content);
            } else {
                return Ok(None);
            }
        }
        // Outputs left queued by a failed step or handoff answer calls too; a user message
        // between those calls and their outputs would be rejected.
        let tool_round = tool_round || self.req.role.as_deref() == Some("tool");

        self.sync_model_for_next_turn();
        self.maybe_prune_stale_tool_outputs();
        if !tool_round {
            self.load_note_context().await?;
        }
        self.turns += 1;
        let note = self.prepare_self_compaction();
        let mut req = self.req.clone();
        if !tool_round && let Some(implicit_context) = self.implicit_context.take() {
            if let Some(input) = self
                .self_compaction
                .as_mut()
                .and_then(|state| state.turn_input.as_mut())
            {
                input.implicit_context = Some(implicit_context.clone());
            }
            req.chat_history.push(implicit_context);
        }
        // The note is request-only: `chat_history` entries are not echoed into the turn's output
        // history. It must follow tool outputs, so pending ones move into the request history
        // ahead of it and are committed once the turn succeeds.
        let mut deferred_tool_outputs = false;
        if let Some(note) = note {
            if req.role.as_deref() == Some("tool") && !req.content.is_empty() {
                req.chat_history.push(Message {
                    role: "tool".into(),
                    content: std::mem::take(&mut req.content),
                    ..Default::default()
                });
                req.role = None;
                deferred_tool_outputs = true;
            }
            req.chat_history.push(note);
        }
        self.prepare_request_tools(&mut req);
        if let Some(state) = &self.self_compaction
            && !req
                .tools
                .iter()
                .any(|tool| tool.name.eq_ignore_ascii_case(COMPACT_CONTEXT_TOOL))
        {
            // After the request's own and discovered tools, where it stays put.
            req.tools.push(state.definition.clone());
        }
        let request_tools: BTreeSet<String> =
            req.tools.iter().map(|tool| tool.name.clone()).collect();
        req.tool_additions = match &self.history_tools {
            Some(history_tools) if !req.raw_history.is_empty() => req
                .tools
                .iter()
                .filter(|tool| !history_tools.contains(&tool.name))
                .map(|tool| tool.name.clone())
                .collect(),
            _ => Vec::new(),
        };

        // Include request-only attachments. Only newly converted messages come
        // back in output.raw_history, so persist any changes to the raw prefix.
        if let Some(window) = self.tool_media_window
            && window.prune(&self.model, &mut req) > 0
            && !req.raw_history.is_empty()
        {
            self.req.raw_history.clone_from(&req.raw_history);
        }
        let request = self.model_request(req);
        let mut output = match observer {
            Some(observer) => crate::model::TEXT_OBSERVER.scope(observer, request).await?,
            None => request.await?,
        };
        output.model = Some(self.model.model_name());
        if self.transient_inline_data {
            strip_inline_data(&mut output.chat_history);
        }
        if deferred_tool_outputs {
            self.commit_tool_outputs_to_history();
        }

        self.current_usage = output.usage.clone();
        self.accumulate(&output.usage);

        if output.failed_reason.is_some() {
            return Ok(Some(self.final_output(output)));
        }

        // Clear one-shot constraints before preparing the next turn.
        self.req.tool_choice_required = false;
        self.req.output_schema = None;
        self.req.chat_history.clear();
        self.req.documents.clear();
        self.req.content.clear();
        self.req.prompt.clear();
        self.req.role = None;
        // Accumulate all raw history, including the original request history.
        let raw_history_start = self.req.raw_history.len();
        self.req.raw_history.append(&mut output.raw_history);
        self.history_tools = Some(request_tools);
        self.pending_tool_call_raw_history_start = None;
        // Accumulate all generated chat history, excluding the original request history.
        self.chat_history.append(&mut output.chat_history);

        if let Some(content) = self.drain_steering_message() {
            if !output.tool_calls.is_empty() {
                self.append_interrupted_tool_outputs("tool call interrupted by steering", None);
                // Drop unanswered raw tool-call requests so the redirected round does not inherit
                // an unfinished tool-call requirement.
                self.model
                    .prune_unanswered_tool_calls(&mut self.req.raw_history, raw_history_start);
            }
            // Clear pending tool calls since the operator's steering should take priority and interrupt the current flow, even if there are still pending tool calls.
            self.pending_tool_calls.clear();
            self.set_next_user_content(content);
            return Ok(Some(self.intermediate_output(output)));
        }

        self.pending_tool_calls.extend(output.tool_calls.clone());
        if !self.pending_tool_calls.is_empty() {
            self.pending_tool_call_raw_history_start = Some(raw_history_start);
            // run tool calls in next turn
            return Ok(Some(self.intermediate_output(output)));
        }

        if let Some(content) = self.drain_queued_message() {
            self.set_next_user_content(content);
            return Ok(Some(self.intermediate_output(output)));
        }

        if self.unbound {
            // Idle: the task that sent any inline attachment bytes is over.
            self.prune_transient_inline_data();
            return Ok(Some(self.intermediate_output(output)));
        }

        Ok(Some(self.final_output(output)))
    }

    fn intermediate_output(&mut self, mut output: AgentOutput) -> AgentOutput {
        output.usage = self.total_usage.clone();
        output.tools_usage = self.tools_usage.clone();
        output.tools_stats = self.tools_stats.clone();
        // The turn's own history was already moved into `self.chat_history`, so this clone is
        // cheap; the cumulative history is attached only to the returned output.
        output.chat_history.clear();
        self.last_output = Some(output.clone());
        output.chat_history = self.chat_history.clone();
        output
    }

    // Finalizes from the latest intermediate output, whose history `intermediate_output`
    // already left out.
    fn final_idle_output(&mut self) -> AgentOutput {
        let output = self.last_output.take().unwrap_or_default();
        self.final_output(output)
    }

    fn final_output(&mut self, mut output: AgentOutput) -> AgentOutput {
        self.done = true;
        self.text_observer = None;
        self.last_output = None;
        self.chat_history.append(&mut output.chat_history);
        output.chat_history = std::mem::take(&mut self.chat_history);
        output.tool_calls = std::mem::take(&mut self.tool_calls);
        output.artifacts = std::mem::take(&mut self.artifacts);
        output.usage = std::mem::take(&mut self.total_usage);
        output.tools_usage = std::mem::take(&mut self.tools_usage);
        output.tools_stats = std::mem::take(&mut self.tools_stats);

        output
    }
}

/// One finished call of a tool round.
struct CompletedCall {
    tool: ToolCall,
    /// Resolved callable, which differs from `tool.name` for a proxied call.
    target_name: String,
    output: ToolOutput<Json>,
    elapsed: Duration,
}

/// Runs a batch in call order, letting everything between two mutating calls overlap.
async fn run_in_effect_order<T>(calls: Vec<(ToolEffect, BoxPinFut<T>)>) -> Vec<T> {
    let mut results = Vec::with_capacity(calls.len());
    let mut concurrent = Vec::new();
    for (effect, call) in calls {
        if effect == ToolEffect::Mutating {
            results.extend(futures::future::join_all(std::mem::take(&mut concurrent)).await);
            results.push(call.await);
        } else {
            concurrent.push(call);
        }
    }
    results.extend(futures::future::join_all(concurrent).await);
    results
}

/// Size of the text part of a model-facing output; inline media is not counted.
fn model_text_bytes(output: &Json) -> usize {
    if let Some(view) = anda_core::ToolPresentation::from_output(output) {
        return view.text.len();
    }
    match output {
        Json::String(text) => text.len(),
        value => value.to_string().len(),
    }
}

/// The error output a failed or rejected call returns to the model.
fn tool_error(message: String) -> ToolOutput<Json> {
    ToolOutput {
        output: json!({ "error": message }),
        is_error: Some(true),
        ..Default::default()
    }
}

const RUNNER_OUTPUT_GUARD_NOTICE: &str =
    "[tool output truncated by runner guard; full result retained by host]";

/// Returns the output the model receives and whether the runner cap shortened it.
///
/// `retain` keeps the text the cap is about to shorten and says how to read it back.
fn tool_output_for_model(
    result: &ToolOutput<Json>,
    limit: Option<usize>,
    retain: impl Fn(&str) -> Option<String>,
) -> (Json, bool) {
    let truncate_text = |text: &str, max_bytes: usize| {
        let notice = retain(text).map(|note| format!("[truncated by runner guard: {note}]"));
        super::outputs::cut(
            text,
            max_bytes,
            notice.as_deref().unwrap_or(RUNNER_OUTPUT_GUARD_NOTICE),
        )
    };

    // Apply the cap before serialization so ordinary media does not take a base64 round trip.
    if let Some(mut view) = result
        .model_output
        .clone()
        .or_else(|| anda_core::ToolPresentation::from_output(&result.output))
    {
        let guarded = limit.is_some_and(|max_bytes| view.text.len() > max_bytes);
        if let Some(max_bytes) = limit.filter(|_| guarded) {
            view.text = truncate_text(&view.text, max_bytes);
        }
        return (view.into_output(), guarded);
    }
    let Some(max_bytes) = limit else {
        return (result.output.clone(), false);
    };
    let serialized;
    let text = match &result.output {
        Json::String(s) => s,
        value => {
            serialized = value.to_string();
            &serialized
        }
    };
    if text.len() > max_bytes {
        (Json::String(truncate_text(text, max_bytes)), true)
    } else {
        (result.output.clone(), false)
    }
}

fn prune_stale_chat_history_tool_outputs(
    messages: &mut [Message],
    keep_recent: &mut usize,
    min_bytes: usize,
    retain: crate::model::raw::RetainOutput,
) -> usize {
    let mut folded = 0usize;
    for msg in messages.iter_mut().rev() {
        for part in msg.content.iter_mut().rev() {
            if let ContentPart::ToolOutput { output, .. } = part {
                if *keep_recent > 0 {
                    *keep_recent -= 1;
                } else if crate::model::raw::fold_tool_payload(output, min_bytes, retain) {
                    folded += 1;
                }
            }
        }
    }
    folded
}

/// Drops inline payloads (`InlineData` parts and `FileData` parts with a `data:` URI) from
/// provider-neutral messages. A message left without content keeps a short text note so its
/// turn is not lost. Assistant messages are kept whole: media the model generated is its
/// answer, not an attachment.
fn strip_inline_data(messages: &mut [Message]) {
    for message in messages
        .iter_mut()
        .filter(|message| message.role != "assistant")
    {
        let mut omitted: Option<Option<String>> = None;
        message.content.retain_mut(|part| match part {
            ContentPart::ToolOutput { output, .. } => {
                if let Some(mut view) = anda_core::ToolPresentation::from_output(output)
                    && !view.media.is_empty()
                {
                    for media in view.media.drain(..) {
                        if !view.text.is_empty() {
                            view.text.push('\n');
                        }
                        view.text
                            .push_str(&crate::model::raw::inline_media_text(Some(
                                &media.mime_type,
                            )));
                    }
                    *output = view.into_output();
                }
                true
            }
            ContentPart::InlineData { mime_type, .. } => {
                omitted.get_or_insert(Some(mime_type.clone()));
                false
            }
            ContentPart::FileData {
                file_uri,
                mime_type,
            } if file_uri.starts_with("data:") => {
                omitted.get_or_insert(mime_type.clone());
                false
            }
            _ => true,
        });
        if let Some(mime) = omitted
            && message.content.is_empty()
        {
            message.content.push(ContentPart::Text {
                text: crate::model::raw::inline_media_text(mime.as_deref()),
            });
        }
    }
}

impl ToolMediaWindow {
    fn prune(self, model: &Model, req: &mut CompletionRequest) -> usize {
        let pending = !matches!(req.role.as_deref(), Some("assistant" | "model"));
        let mut total = model.count_inline_media(&req.raw_history)
            + count_neutral_inline_media(&req.chat_history);
        if pending {
            total += count_content_parts_inline_media(&req.content);
        }
        let stride = self.evict_stride.max(1);
        // Keep the current frame even for keep_recent=0. A single request may add
        // several frames and need more than one batch removed.
        let budget = total.saturating_sub(self.keep_recent).saturating_sub(1) / stride * stride;
        if budget == 0 {
            return 0;
        }
        let mut removed = model.prune_oldest_inline_media(&mut req.raw_history, budget);
        if removed < budget {
            removed += strip_oldest_neutral_inline_media(&mut req.chat_history, budget - removed);
        }
        if pending && removed < budget {
            removed += strip_oldest_content_parts_inline_media(&mut req.content, budget - removed);
        }
        removed
    }
}

fn count_content_parts_inline_media(parts: &[ContentPart]) -> usize {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::ToolOutput { output, .. } => {
                anda_core::ToolPresentation::from_output(output).map_or(0, |view| view.media.len())
            }
            ContentPart::InlineData { .. } => 1,
            ContentPart::FileData { file_uri, .. } if file_uri.starts_with("data:") => 1,
            _ => 0,
        })
        .sum()
}

fn count_neutral_inline_media(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|message| !matches!(message.role.as_str(), "assistant" | "model"))
        .map(|message| count_content_parts_inline_media(&message.content))
        .sum()
}

fn strip_oldest_content_parts_inline_media(parts: &mut [ContentPart], max_evict: usize) -> usize {
    if max_evict == 0 {
        return 0;
    }
    let mut remaining = max_evict;
    for part in parts {
        if remaining == 0 {
            break;
        }
        match part {
            ContentPart::ToolOutput { output, .. } => {
                if let Some(mut view) = anda_core::ToolPresentation::from_output(output)
                    && !view.media.is_empty()
                {
                    let take = remaining.min(view.media.len());
                    for media in view.media.drain(..take) {
                        if !view.text.is_empty() {
                            view.text.push('\n');
                        }
                        view.text
                            .push_str(&crate::model::raw::inline_media_text(Some(
                                &media.mime_type,
                            )));
                        remaining -= 1;
                    }
                    *output = view.into_output();
                }
            }
            ContentPart::InlineData { mime_type, .. } => {
                *part = ContentPart::Text {
                    text: crate::model::raw::inline_media_text(Some(mime_type)),
                };
                remaining -= 1;
            }
            ContentPart::FileData {
                file_uri,
                mime_type,
            } if file_uri.starts_with("data:") => {
                *part = ContentPart::Text {
                    text: crate::model::raw::inline_media_text(mime_type.as_deref()),
                };
                remaining -= 1;
            }
            _ => {}
        }
    }
    max_evict - remaining
}

fn strip_oldest_neutral_inline_media(messages: &mut [Message], max_evict: usize) -> usize {
    if max_evict == 0 {
        return 0;
    }
    let mut remaining = max_evict;
    for message in messages
        .iter_mut()
        .filter(|message| !matches!(message.role.as_str(), "assistant" | "model"))
    {
        if remaining == 0 {
            break;
        }
        let removed = strip_oldest_content_parts_inline_media(&mut message.content, remaining);
        remaining = remaining.saturating_sub(removed);
    }
    max_evict - remaining
}

/// Stream wrapper for [`CompletionRunner`].
///
/// Note that a stream is terminal after yielding `None` or an error; the runner keeps its state,
/// so a caller that wants to recover from a failed step drives [`Self::runner`] directly. If you
/// need resumable idle behavior via `set_unbound(true)`, drive [`CompletionRunner::next`] directly
/// instead of using this stream.
///
/// While a step is in flight, the `runner` field holds an inert placeholder, so queue mid-run
/// messages through [`CompletionStream::steer`] and [`CompletionStream::follow_up`] instead of
/// calling the runner directly; they are delivered to the live runner when the step completes.
pub struct CompletionStream {
    /// Runner owned by the stream between poll steps.
    pub runner: CompletionRunner,
    pending: Option<PendingCompletion>,
    queued_steering: Vec<ContentPart>,
    queued_follow_up: Vec<ContentPart>,
    /// Set once a step fails: retrying the same request on every poll would loop forever on a
    /// persistent error.
    failed: bool,
}

type PendingCompletion = BoxPinFut<(CompletionRunner, Result<Option<AgentOutput>, BoxError>)>;

impl CompletionStream {
    pub(crate) fn new(runner: CompletionRunner) -> Self {
        Self {
            runner,
            pending: None,
            queued_steering: Vec::new(),
            queued_follow_up: Vec::new(),
            failed: false,
        }
    }

    /// Queue a steering message, buffering it while a step is in flight.
    pub fn steer(&mut self, message: impl Into<ContentPart>) {
        if self.pending.is_none() {
            self.runner.steer(message);
        } else {
            self.queued_steering.push(message.into());
        }
    }

    /// Queue a follow-up message, buffering it while a step is in flight.
    pub fn follow_up(&mut self, message: impl Into<ContentPart>) {
        if self.pending.is_none() {
            self.runner.follow_up(message);
        } else {
            self.queued_follow_up.push(message.into());
        }
    }

    fn restore_runner(&mut self, runner: CompletionRunner) {
        self.runner = runner;
        self.pending = None;
        if !self.queued_follow_up.is_empty() {
            self.runner
                .follow_up_content(std::mem::take(&mut self.queued_follow_up));
        }
        if !self.queued_steering.is_empty() {
            self.runner
                .steer_content(std::mem::take(&mut self.queued_steering));
        }
    }
}

impl Stream for CompletionStream {
    type Item = Result<AgentOutput, BoxError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.failed {
            return Poll::Ready(None);
        }

        if this.pending.is_none() {
            let placeholder = this.runner.stream_placeholder();
            let mut runner = std::mem::replace(&mut this.runner, placeholder);
            this.pending = Some(Box::pin(async move {
                // Defer normal finalization until buffered stream input has been delivered.
                let unbound = runner.unbound;
                runner.unbound = true;
                let res = runner.next().await;
                runner.unbound = unbound;
                (runner, res)
            }));
        }

        let pending = this
            .pending
            .as_mut()
            .expect("completion stream pending future must be initialized");
        match pending.as_mut().poll(cx) {
            Poll::Ready((runner, res)) => {
                this.restore_runner(runner);
                match res {
                    Ok(Some(output)) => {
                        let output =
                            if !this.runner.done && !this.runner.unbound && this.runner.is_idle() {
                                this.runner.final_idle_output()
                            } else {
                                output
                            };
                        Poll::Ready(Some(Ok(output)))
                    }
                    Ok(None) => {
                        this.runner.done = true;
                        Poll::Ready(None)
                    }
                    Err(e) => {
                        this.failed = true;
                        Poll::Ready(Some(Err(e)))
                    }
                }
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use anda_core::{
        AgentContext as _, AgentOutput, BoxError, CancellationToken, CompletionRequest,
        ContentPart, FunctionDefinition, Json, Message, ModelEffort, Resource, StateFeatures as _,
        Tool, ToolCall, ToolOutput, Usage,
    };
    use futures_util::StreamExt;
    use serde::Deserialize;
    use serde_json::json;
    use std::{
        collections::{BTreeSet, HashMap},
        sync::{Arc, Mutex},
    };

    use super::CompletionRunner;
    use crate::context::SUB_AGENT_PREFIX;
    use crate::context::base::BaseCtx;
    use crate::context::test_fixtures::*;
    use crate::{
        engine::EngineBuilder,
        model::{CompletionFeaturesDyn, Model, testing::ScriptedCompleter},
        subagent::{SubAgent, SubAgentManager},
    };

    #[tokio::test(flavor = "current_thread")]
    async fn runner_accessors_mutators_and_implicit_context_are_observable() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(RecordingCompleter {
            name: "recording".to_string(),
            requests: requests.clone(),
        }))
        .with_labels(vec!["alt".to_string()]);
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let mut runner = ctx.completion_iter(CompletionRequest::default(), Vec::new());

        assert!(runner.is_idle());
        assert_eq!(runner.ctx().engine_name(), "Mocker");
        assert_eq!(runner.req().prompt, "");
        assert_eq!(runner.model().model_name(), "recording");
        assert_eq!(runner.total_usage().requests, 0);
        assert_eq!(runner.current_usage().requests, 0);
        assert!(runner.tools_usage().is_empty());
        assert!(runner.last_output().is_none());
        assert_eq!(runner.merge_discovered_tools(), None);

        runner.append_chat_history(vec![Message {
            role: "system".to_string(),
            content: vec![ContentPart::Text {
                text: "preloaded".to_string(),
            }],
            ..Default::default()
        }]);
        assert_eq!(runner.chat_history().len(), 1);
        runner.chat_history_mut()[0].content = vec![ContentPart::Text {
            text: "updated".to_string(),
        }];
        assert_eq!(runner.chat_history().len(), 1);
        assert_eq!(runner.chat_history()[0].text().as_deref(), Some("updated"));

        runner.follow_up_content(vec![ContentPart::Text {
            text: "follow".to_string(),
        }]);
        runner.steer_content(vec![ContentPart::Text {
            text: "steer".to_string(),
        }]);
        assert!(!runner.is_idle());
        runner.implicit_context(Message {
            role: "system".to_string(),
            content: vec![ContentPart::Text {
                text: "implicit".to_string(),
            }],
            ..Default::default()
        });
        runner.set_model(Some("alt".to_string()));
        runner.set_effort(Some(ModelEffort::Low));
        runner.set_merge_discovered_tools(Some(true));
        runner.set_tools(vec![FunctionDefinition {
            name: "forced_tool".to_string(),
            ..Default::default()
        }]);
        assert_eq!(runner.merge_discovered_tools(), Some(true));

        let output = runner.next().await.unwrap().unwrap();
        assert_eq!(output.content, "follow\n\nsteer");
        assert_eq!(output.model, Some("recording".to_string()));
        assert_eq!(runner.current_usage().requests, 1);
        assert_eq!(output.usage.requests, 1);
        assert_eq!(runner.total_usage().requests, 0);
        assert!(runner.last_output().is_none());

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model.as_deref(), Some("alt"));
        assert_eq!(requests[0].effort, Some(ModelEffort::Low));
        assert_eq!(requests[0].tools[0].name, "forced_tool");
        assert_eq!(requests[0].chat_history.len(), 1);
        assert_eq!(
            requests[0].chat_history[0].text().as_deref(),
            Some("implicit")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_records_missing_tool_and_failed_agent_as_tool_outputs() {
        let model = Model::with_completer(Arc::new(ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "missing_tool".to_string(),
                args: json!({}),
                call_id: Some("missing_tool_call".into()),
                result: None,
                remote_id: None,
            }],
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let req = CompletionRequest {
            prompt: "call missing".to_string(),
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        let step = runner.next().await.unwrap().unwrap();
        assert_eq!(step.tool_calls.len(), 1);
        assert!(step.tool_calls[0].result.is_none());
        let output = runner.next().await.unwrap().unwrap();
        let result = output.tool_calls[0].result.as_ref().unwrap();
        assert_eq!(result.is_error, Some(true));
        assert!(
            result
                .output
                .to_string()
                .contains("tool call failed: missing_tool not found")
        );

        let model = Model::with_completer(Arc::new(AgentCallCompleter {
            agent_name: "fail_agent".to_string(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_agent(Arc::new(FailAgent), None)
            .unwrap()
            .mock_ctx();
        let req = CompletionRequest {
            prompt: "call failing agent".to_string(),
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.next().await.unwrap().unwrap();
        let output = runner.next().await.unwrap().unwrap();
        let result = output.tool_calls[0].result.as_ref().unwrap();
        assert_eq!(result.is_error, Some(true));
        assert!(
            result
                .output
                .to_string()
                .contains("agent run failed: agent execution failed")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_allowlist_blocks_non_whitelisted_callables() {
        // The model names a registered tool that is NOT on the allowlist. It
        // must be rejected before dispatch instead of executed.
        let model = Model::with_completer(Arc::new(ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({ "input": "hi" }),
                call_id: Some("echo_call".into()),
                result: None,
                remote_id: None,
            }],
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let req = CompletionRequest {
            prompt: "call echo".to_string(),
            ..Default::default()
        };
        // Empty allowlist: no callable is permitted.
        let mut runner = ctx
            .completion_iter(req, Vec::new())
            .with_allowed_callables(Some(BTreeSet::new()));
        runner.next().await.unwrap().unwrap();
        let output = runner.next().await.unwrap().unwrap();
        let result = output.tool_calls[0].result.as_ref().unwrap();
        assert_eq!(result.is_error, Some(true));
        assert!(
            result.output.to_string().contains("not permitted"),
            "unexpected output: {}",
            result.output
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_allowlist_permits_whitelisted_callable() {
        let model = Model::with_completer(Arc::new(ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({ "input": "hi" }),
                call_id: Some("echo_call".into()),
                result: None,
                remote_id: None,
            }],
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let req = CompletionRequest {
            prompt: "call echo".to_string(),
            ..Default::default()
        };
        let mut runner = ctx
            .completion_iter(req, Vec::new())
            .with_allowed_callables(Some(BTreeSet::from(["echo_tool".to_string()])));
        runner.next().await.unwrap().unwrap();
        let output = runner.next().await.unwrap().unwrap();
        let result = output.tool_calls[0].result.as_ref().unwrap();
        assert_ne!(result.is_error, Some(true));
        assert!(result.output.to_string().contains("echoed:hi"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_injects_discovered_tool_schemas_after_repeated_selection() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(DiscoveryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let initial_tools = ctx.definitions(Some(&["tools_select".to_string()])).await;
        let req = CompletionRequest {
            prompt: "select echo tool".to_string(),
            tools: initial_tools,
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());

        let first = runner.next().await.unwrap().unwrap();
        assert_eq!(first.tool_calls[0].name, "tools_select");

        let second = runner.next().await.unwrap().unwrap();
        assert_eq!(second.tool_calls[0].name, "tools_select");

        let third = runner.next().await.unwrap().unwrap();
        assert_eq!(third.tool_calls[0].name, "echo_tool");
        assert_eq!(runner.merge_discovered_tools(), Some(true));

        let fourth = runner.next().await.unwrap().unwrap();
        assert_eq!(fourth.content, "echo tool used after discovery");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        let initial_tool_names = requests[0]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>();
        assert!(initial_tool_names.contains(&"tools_select"));
        assert!(!initial_tool_names.contains(&"echo_tool"));

        let first_after_select_tool_names = requests[1]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>();
        assert!(first_after_select_tool_names.contains(&"tools_select"));
        assert!(!first_after_select_tool_names.contains(&"echo_tool"));
        assert!(requests[1].content.iter().any(|part| matches!(
            part,
            ContentPart::ToolOutput { name, output, .. }
                if name == "tools_select" && output["tools"][0]["name"] == "echo_tool"
                    && output["tools"][0].get("parameters").is_some()
        )));

        let second_after_select_tool_names = requests[2]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>();
        assert!(second_after_select_tool_names.contains(&"tools_select"));
        assert!(second_after_select_tool_names.contains(&"echo_tool"));
        assert!(requests[2].content.iter().any(|part| matches!(
            part,
            ContentPart::ToolOutput { name, output, .. }
                if name == "tools_select"
                    && output["tools"][0]["name"] == "echo_tool"
                    && output["tools"][0].get("parameters").is_none()
                    && output["tools"][0].get("description").is_none()
        )));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_can_merge_discovered_tool_schemas_without_repeated_selection_probe() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(DiscoveryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let initial_tools = ctx.definitions(Some(&["tools_select".to_string()])).await;
        let req = CompletionRequest {
            prompt: "select echo tool".to_string(),
            tools: initial_tools,
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.set_merge_discovered_tools(Some(true));

        let first = runner.next().await.unwrap().unwrap();
        assert_eq!(first.tool_calls[0].name, "tools_select");

        let second = runner.next().await.unwrap().unwrap();
        assert_eq!(second.tool_calls[0].name, "echo_tool");

        let third = runner.next().await.unwrap().unwrap();
        assert_eq!(third.content, "echo tool used after discovery");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        let after_first_select_tool_names = requests[1]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>();
        assert!(after_first_select_tool_names.contains(&"tools_select"));
        assert!(after_first_select_tool_names.contains(&"echo_tool"));
        assert!(requests[1].content.iter().any(|part| matches!(
            part,
            ContentPart::ToolOutput { name, output, .. }
                if name == "tools_select"
                    && output["tools"][0]["name"] == "echo_tool"
                    && output["tools"][0].get("parameters").is_none()
                    && output["tools"][0].get("description").is_none()
        )));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_does_not_probe_when_discovered_tool_merge_is_disabled() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(DiscoveryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let initial_tools = ctx.definitions(Some(&["tools_select".to_string()])).await;
        let req = CompletionRequest {
            prompt: "select echo tool".to_string(),
            tools: initial_tools,
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.set_merge_discovered_tools(Some(false));

        let first = runner.next().await.unwrap().unwrap();
        assert_eq!(first.tool_calls[0].name, "tools_select");

        let second = runner.next().await.unwrap().unwrap();
        assert_eq!(second.tool_calls[0].name, "tools_select");

        let third = runner.next().await.unwrap().unwrap();
        assert_eq!(third.tool_calls[0].name, "tools_select");
        assert_eq!(runner.merge_discovered_tools(), Some(false));

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(
            requests[1]
                .tools
                .iter()
                .all(|tool| tool.name != "echo_tool")
        );
        assert!(
            requests[2]
                .tools
                .iter()
                .all(|tool| tool.name != "echo_tool")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_handoff_preserves_discovered_tool_state_after_pending_selection() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(DiscoveryCompactionCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let initial_tools = ctx.definitions(Some(&["tools_select".to_string()])).await;
        let req = CompletionRequest {
            prompt: "select echo tool".to_string(),
            tools: initial_tools,
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new()).unbound();

        let first = runner.next().await.unwrap().unwrap();
        assert_eq!(first.tool_calls[0].name, "tools_select");

        let second = runner.next().await.unwrap().unwrap();
        assert_eq!(second.tool_calls[0].name, "tools_select");
        assert_eq!(runner.merge_discovered_tools(), None);
        assert!(!runner.no_pending_tool_calls());

        runner.follow_up("continue after handoff".to_string());
        let (mut runner, output) = runner.handoff(None).await.unwrap();
        assert_eq!(output.content, "compacted handoff");
        assert_eq!(runner.merge_discovered_tools(), Some(true));

        let after_handoff = runner.next().await.unwrap().unwrap();
        assert_eq!(after_handoff.tool_calls[0].name, "echo_tool");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        assert!(requests[2].tools.is_empty());
        let after_handoff_tool_names = requests[3]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>();
        assert!(after_handoff_tool_names.contains(&"tools_select"));
        assert!(after_handoff_tool_names.contains(&"echo_tool"));
        assert!(requests[3].content.iter().any(|part| matches!(
            part,
            ContentPart::Text { text } if text == "continue after handoff"
        )));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn merged_selection_keeps_recovery_hints_for_the_next_turn() {
        let completer = ScriptedCompleter::new("merge")
            .push_output(AgentOutput {
                tool_calls: vec![ToolCall {
                    name: "tools_select".into(),
                    args: json!({"tools": ["echo_tool", "echo_tol"]}),
                    call_id: Some("select".into()),
                    ..Default::default()
                }],
                ..Default::default()
            })
            .push_with(|req| {
                let [ContentPart::ToolOutput { output, .. }] = req.content.as_slice() else {
                    panic!("missing selection result");
                };
                assert_eq!(output["not_found"], json!(["echo_tol"]));
                assert_eq!(output["tools"], json!([{"name":"echo_tool"}]));
                let name = output["did_you_mean"][0].as_str().unwrap();
                assert!(req.tools.iter().any(|tool| tool.name == name));
                Ok(AgentOutput {
                    tool_calls: vec![ToolCall {
                        name: name.into(),
                        args: json!({"input":"hi"}),
                        call_id: Some("retry".into()),
                        ..Default::default()
                    }],
                    ..Default::default()
                })
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let req = CompletionRequest {
            prompt: "select and echo".into(),
            tools: ctx.definitions(Some(&["tools_select".into()])).await,
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, vec![]);
        runner.set_merge_discovered_tools(Some(true));
        let result = runner.run_to_end().await.unwrap();
        assert_eq!(completer.requests().len(), 3);
        let selection = &result.tool_calls[0].result.as_ref().unwrap().output;
        assert!(selection["tools"][0]["parameters"].is_object());
        assert!(
            result.tool_calls[1]
                .result
                .as_ref()
                .unwrap()
                .output
                .to_string()
                .contains("echoed:hi")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_compacts_discovery_outputs_after_schema_merge_is_enabled() {
        let ctx = EngineBuilder::new().mock_ctx();
        let mut runner = ctx.completion_iter(CompletionRequest::default(), Vec::new());
        runner.set_merge_discovered_tools(Some(true));
        let full_output = json!({
            "tools": [{
                "name": "echo_tool",
                "description": "Echoes input",
                "parameters": {"type": "object"},
                "strict": true
            }],
            "total_tools": 9
        });

        runner.add_discovered_tools_from_output("tools_search", &full_output);
        let mut search_output = full_output.clone();
        runner.compact_discovery_tool_output_for_context("tools_search", &mut search_output);
        assert_eq!(search_output["tools"][0]["name"], "echo_tool");
        assert_eq!(search_output["tools"][0]["description"], "Echoes input");
        assert!(search_output["tools"][0].get("parameters").is_none());
        assert!(search_output["tools"][0].get("strict").is_none());
        assert_eq!(search_output["total_tools"], 9);

        let mut select_output = full_output.clone();
        runner.compact_discovery_tool_output_for_context("tools_select", &mut select_output);
        assert_eq!(select_output["tools"][0]["name"], "echo_tool");
        assert!(select_output["tools"][0].get("description").is_none());
        assert!(select_output["tools"][0].get("parameters").is_none());
        assert!(select_output["tools"][0].get("strict").is_none());
        assert_eq!(select_output["total_tools"], 9);

        // Non-discovery tool outputs stay untouched.
        let mut other_output = full_output.clone();
        runner.compact_discovery_tool_output_for_context("echo_tool", &mut other_output);
        assert_eq!(other_output, full_output);

        // Without schema merge, discovery outputs also stay untouched.
        runner.set_merge_discovered_tools(Some(false));
        let mut unmerged_output = full_output.clone();
        runner.compact_discovery_tool_output_for_context("tools_search", &mut unmerged_output);
        assert_eq!(unmerged_output, full_output);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_accumulates_nested_tool_usage() {
        struct AccountingTool;

        #[derive(Debug, Deserialize)]
        struct AccountingArgs {}

        impl Tool<BaseCtx> for AccountingTool {
            type Args = AccountingArgs;
            type Output = String;

            fn name(&self) -> String {
                "accounting_tool".to_string()
            }

            fn description(&self) -> String {
                "Returns nested tool usage".to_string()
            }

            fn definition(&self) -> FunctionDefinition {
                FunctionDefinition {
                    name: "accounting_tool".to_string(),
                    description: "Returns nested tool usage".to_string(),
                    parameters: json!({"type": "object"}),
                    strict: Some(true),
                }
            }

            async fn call(
                &self,
                _ctx: BaseCtx,
                _args: Self::Args,
                _resources: Vec<Resource>,
            ) -> Result<ToolOutput<String>, BoxError> {
                Ok(ToolOutput {
                    output: "accounted".to_string(),
                    usage: Usage {
                        input_tokens: 7,
                        output_tokens: 11,
                        cached_tokens: 3,
                        requests: 4,
                    },
                    tools_usage: HashMap::from([(
                        "nested_tool".to_string(),
                        Usage {
                            input_tokens: 2,
                            output_tokens: 3,
                            cached_tokens: 1,
                            requests: 2,
                        },
                    )]),
                    ..Default::default()
                })
            }
        }

        let model = Model::with_completer(Arc::new(ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "accounting_tool".to_string(),
                args: json!({}),
                call_id: Some("accounting_call".into()),
                result: None,
                remote_id: None,
            }],
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(AccountingTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "account".to_string(),
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.next().await.unwrap().unwrap();
        let output = runner.next().await.unwrap().unwrap();

        assert_eq!(output.tools_usage["accounting_tool"].requests, 1);
        assert_eq!(output.tools_usage["accounting_tool"].input_tokens, 7);
        assert_eq!(output.tools_usage["nested_tool"].requests, 2);
        assert_eq!(output.tools_usage["nested_tool"].cached_tokens, 1);
        assert!(output.usage.input_tokens >= 20);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_finalize_reports_already_finalized() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let req = CompletionRequest {
            prompt: "done".to_string(),
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.next().await.unwrap().unwrap();

        let err = runner.finalize(None).await.unwrap_err();
        assert!(err.to_string().contains("completion already finalized"));
    }

    // ── CompletionRunner basic tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_basic_completion_no_tool_calls() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "hello world".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        assert!(!runner.is_done());
        assert_eq!(runner.turns(), 0);

        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(runner.turns(), 1);
        assert_eq!(output.content, "hello world");
        assert!(output.failed_reason.is_none());
        assert_eq!(output.model, Some("echo".to_string()));
        assert_eq!(output.usage.input_tokens, 5);
        assert_eq!(output.usage.output_tokens, 10);
        assert_eq!(output.usage.requests, 1);

        // Subsequent call returns None.
        let output = runner.next().await.unwrap();
        assert!(output.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_executes_document_only_request() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            ..Default::default()
        }
        .context("doc_1".to_string(), "context without prompt".to_string());

        let mut runner = ctx.completion_iter(req, Vec::new());

        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(runner.turns(), 1);
        assert_eq!(output.model, Some("echo".to_string()));
        assert_eq!(output.usage.requests, 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_is_done_returns_none_immediately() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "test".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        // Complete the runner.
        runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());

        // Further calls return None.
        assert!(runner.next().await.unwrap().is_none());
        assert!(runner.next().await.unwrap().is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_unbound_returns_none_only_after_becoming_idle() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.set_unbound(true);

        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.content, "initial");
        assert!(!runner.is_done());
        assert_eq!(runner.turns(), 1);

        let idle = runner.next().await.unwrap();
        assert!(idle.is_none());
        assert!(!runner.is_done());
        assert_eq!(runner.turns(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_unbound_can_resume_after_idle_with_follow_up() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.set_unbound(true);

        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.content, "initial");
        assert!(!runner.is_done());

        assert!(runner.next().await.unwrap().is_none());

        runner.follow_up("resume".to_string());

        let step2 = runner.next().await.unwrap().unwrap();
        assert_eq!(step2.content, "resume");
        assert_eq!(step2.usage.input_tokens, 10);
        assert_eq!(step2.usage.output_tokens, 20);
        assert!(!runner.is_done());

        assert!(runner.next().await.unwrap().is_none());
        assert!(!runner.is_done());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_unbound_still_finishes_on_failed_reason() {
        let model = Model::with_completer(Arc::new(AlwaysFailCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.set_unbound(true);

        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(output.failed_reason.as_deref(), Some("primary failed"));
        assert!(runner.next().await.unwrap().is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_finishes_on_primary_failure() {
        let primary = Model::with_completer(Arc::new(AlwaysFailCompleter));

        let ctx = EngineBuilder::new().with_model(primary).mock_ctx();

        let req = CompletionRequest {
            prompt: "hello".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert!(output.failed_reason.is_some());
        assert_eq!(output.failed_reason.unwrap(), "primary failed");
    }

    // ── Model error propagation ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_model_error_propagates() {
        let model = Model::with_completer(Arc::new(ErrorCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "hello".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        let result = runner.next().await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("model error"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_discards_in_flight_tool_result_request_after_model_error() {
        let model = Model::with_completer(Arc::new(ToolResultErrorCompleter));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "call tool".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );

        let step = runner.next().await.unwrap().unwrap();
        assert_eq!(step.tool_calls[0].name, "echo_tool");
        assert!(runner.req.raw_history[0].get("tool_calls").is_some());

        let err = runner.next().await.unwrap_err();
        assert!(err.to_string().contains("model error"));
        assert_eq!(runner.req.role.as_deref(), Some("tool"));
        assert!(!runner.req.content.is_empty());

        runner.discard_in_flight_request();

        assert!(runner.req.content.is_empty());
        assert!(runner.req.prompt.is_empty());
        assert!(runner.req.role.is_none());
        assert!(runner.req.raw_history.is_empty());
        assert!(runner.pending_tool_calls.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handoff_failure_restores_tools_queued_input_and_unbound() {
        // A transport error during the compaction turn is the recoverable case:
        // the runner is not marked done, so a retry must find its tools and
        // queued input intact.
        let model = Model::with_completer(Arc::new(ErrorCompleter));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let tools = ctx.definitions(Some(&["echo_tool".to_string()])).await;
        assert!(!tools.is_empty());

        let mut runner = ctx.completion_iter(
            CompletionRequest {
                tools: tools.clone(),
                ..Default::default()
            },
            Vec::new(),
        );
        runner.set_unbound(true);
        runner.follow_up("please continue".to_string());
        runner.steer("adjust course".to_string());

        // The compaction turn fails; the runner must be restored to a usable
        // state instead of being left tool-less with queued input dropped.
        let err = match runner.handoff(None).await {
            Ok(_) => panic!("handoff should fail on a transport error"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("model error"));

        assert_eq!(
            runner.req.tools.len(),
            tools.len(),
            "tools must be restored after a failed handoff"
        );
        assert!(runner.unbound, "unbound flag must be restored");
        assert!(
            runner.req.content.is_empty(),
            "residual compaction prompt must be cleared"
        );
        assert_eq!(
            runner.follow_up_message_iter().count(),
            1,
            "queued follow-up must be restored"
        );
        assert_eq!(
            runner.steering_message_iter().count(),
            1,
            "queued steering must be restored (compaction prompt dropped)"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handoff_preserves_allowlist_for_replacement_runner() {
        // The subagent tool allowlist is enforced by the runner. A context
        // compaction (`handoff`) swaps in a fresh runner; the allowlist must
        // carry over, or a subagent could call any callable in the engine after
        // its first compaction, defeating the whitelist entirely.
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        // An empty allowlist permits no callable at all.
        let mut runner = ctx
            .completion_iter(CompletionRequest::default(), Vec::new())
            .with_allowed_callables(Some(BTreeSet::new()));

        let (new_runner, _output) = runner
            .handoff(None)
            .await
            .expect("handoff should succeed with a non-empty summary");

        assert_eq!(
            new_runner.allowed_callables,
            Some(BTreeSet::new()),
            "the empty allowlist must survive the handoff"
        );
        assert!(
            !new_runner.is_callable_allowed("echo_tool"),
            "a non-whitelisted callable must stay blocked after compaction"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn allowlist_matches_callables_through_their_routing_prefix() {
        // Allowlists are written with the unprefixed names the caller registered, but the
        // model calls the prefixed name that `definitions` advertises (`SA_helper`).
        // Matching the raw name against the allowlist would reject every whitelisted
        // subagent, permanently.
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let runner = ctx
            .completion_iter(CompletionRequest::default(), Vec::new())
            .with_allowed_callables(Some(BTreeSet::from([
                "helper".to_string(),
                "lookup".to_string(),
            ])));

        for name in ["helper", "sa_helper", "lookup"] {
            assert!(
                runner.is_callable_allowed(name),
                "{name} must be permitted for a runner whitelisting its unprefixed name"
            );
        }

        // Stripping a prefix must not turn an unrelated callable into an allowed one, and
        // the retired remote prefixes are ordinary name characters now.
        for name in ["other", "sa_other", "rt_lookup", "ra_helper"] {
            assert!(
                !runner.is_callable_allowed(name),
                "{name} must stay blocked"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_discard_closes_unanswered_tool_call_in_visible_history() {
        let model = Model::with_completer(Arc::new(ToolResultErrorWithHistoryCompleter));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "call tool".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );

        // Turn 1: the model emits a tool call (recorded in visible history).
        runner.next().await.unwrap().unwrap();
        // Turn 2: the tool executes and the follow-up model call fails.
        let err = runner.next().await.unwrap_err();
        assert!(err.to_string().contains("model error"));

        // Variant A: pending calls were drained by execution, yet the visible
        // history still holds an unanswered `ToolCall`.
        assert!(runner.pending_tool_calls.is_empty());
        assert!(
            !CompletionRunner::unanswered_tool_calls(runner.chat_history()).is_empty(),
            "precondition: unanswered tool call present before discard"
        );

        runner.discard_in_flight_request();

        // The unanswered tool call must be closed so the persisted history is
        // replayable by the provider.
        assert!(
            CompletionRunner::unanswered_tool_calls(runner.chat_history()).is_empty(),
            "discard must close the unanswered tool call in visible history"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_stop_current_task_closes_pending_tool_call_history() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(ToolCallHistoryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "start tool".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );

        let step = runner.next().await.unwrap().unwrap();
        assert_eq!(
            step.tool_calls[0].call_id.as_deref(),
            Some("call_stop_test")
        );
        assert!(!runner.no_pending_tool_calls());
        assert!(!CompletionRunner::unanswered_tool_calls(runner.chat_history()).is_empty());

        let stopped = runner.stop_current_task(AgentOutput {
            content: "operator stopped the task".to_string(),
            ..Default::default()
        });

        assert!(runner.no_pending_tool_calls());
        assert!(CompletionRunner::unanswered_tool_calls(runner.chat_history()).is_empty());
        assert!(
            stopped.chat_history.iter().any(|message| {
                message.content.iter().any(|part| {
                    matches!(
                        part,
                        ContentPart::ToolOutput {
                            call_id,
                            is_error: Some(true),
                            ..
                        } if call_id.as_deref() == Some("call_stop_test")
                    )
                })
            }),
            "stopped output should answer the pending tool call"
        );
        assert!(
            stopped.chat_history.iter().any(|message| {
                message.content.iter().any(|part| {
                    matches!(
                        part,
                        ContentPart::Text { text } if text == "planning before tool"
                    )
                })
            }),
            "stopped output should preserve assistant text that shared the tool-call message"
        );

        runner.follow_up("continue after stop".to_string());
        let continued = runner.next().await.unwrap().unwrap();
        assert_eq!(continued.content, "continued");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].raw_history.len(), 1);
        assert_eq!(
            requests[1].raw_history[0]["content"],
            "planning before tool"
        );
        assert!(requests[1].raw_history[0].get("tool_calls").is_none());
        assert!(
            !serde_json::to_string(&requests[1].raw_history)
                .unwrap()
                .contains("call_stop_test"),
            "follow-up request should not resend the interrupted raw tool call"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_discard_in_flight_request_closes_pending_tool_call_history() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(ToolCallHistoryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "start tool".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );

        let step = runner.next().await.unwrap().unwrap();
        assert_eq!(
            step.tool_calls[0].call_id.as_deref(),
            Some("call_stop_test")
        );

        runner.discard_in_flight_request();

        assert!(runner.no_pending_tool_calls());
        assert!(CompletionRunner::unanswered_tool_calls(runner.chat_history()).is_empty());
        assert!(runner.chat_history().iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    ContentPart::ToolOutput {
                        call_id,
                        is_error: Some(true),
                        output,
                        ..
                    } if call_id.as_deref() == Some("call_stop_test")
                        && output.get("error").and_then(Json::as_str)
                            == Some("tool call discarded")
                )
            })
        }));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_queued_steering_closes_skipped_tool_call_history() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(ToolCallHistoryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "start tool".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );
        runner.steer("redirect".to_string());

        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.tool_calls.len(), 1);
        assert!(CompletionRunner::unanswered_tool_calls(&step1.chat_history).is_empty());
        assert!(step1.chat_history.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    ContentPart::ToolOutput {
                        call_id,
                        is_error: Some(true),
                        output,
                        ..
                    } if call_id.as_deref() == Some("call_stop_test")
                        && output.get("error").and_then(Json::as_str)
                            == Some("tool call interrupted by steering")
                )
            })
        }));

        let step2 = runner.next().await.unwrap().unwrap();
        assert_eq!(step2.content, "continued");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(
            !serde_json::to_string(&requests[1].raw_history)
                .unwrap()
                .contains("call_stop_test"),
            "steered request should not resend the interrupted raw tool call"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_late_steering_closes_pending_tool_call_history() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(ToolCallHistoryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "start tool".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );

        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.tool_calls.len(), 1);
        assert!(!CompletionRunner::unanswered_tool_calls(runner.chat_history()).is_empty());

        runner.steer("redirect".to_string());
        let step2 = runner.next().await.unwrap().unwrap();
        assert_eq!(step2.content, "continued");
        assert!(CompletionRunner::unanswered_tool_calls(&step2.chat_history).is_empty());
        assert!(step2.chat_history.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    ContentPart::ToolOutput {
                        call_id,
                        is_error: Some(true),
                        output,
                        ..
                    } if call_id.as_deref() == Some("call_stop_test")
                        && output.get("error").and_then(Json::as_str)
                            == Some("tool call interrupted by steering")
                )
            })
        }));

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(
            !serde_json::to_string(&requests[1].raw_history)
                .unwrap()
                .contains("call_stop_test"),
            "late-steered request should not resend the interrupted raw tool call"
        );
    }

    // ── Tool call tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_executes_tool_calls() {
        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({"input": "hello"}),
                call_id: Some("call_1".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "call tool".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        // Step 1: model returns tool calls, runner executes them and returns intermediate.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.usage.input_tokens, 10);
        assert_eq!(step1.usage.output_tokens, 20);

        // Step 2: model processes tool results and returns final.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "tool_result_processed");
        // Usage accumulated from both steps.
        assert_eq!(step2.usage.input_tokens, 13); // 10 + 3
        assert_eq!(step2.usage.output_tokens, 26); // 20 + 6
        // tool_calls accumulated.
        assert_eq!(step2.tool_calls.len(), 1);
        assert_eq!(step2.tool_calls[0].name, "echo_tool");
        assert!(step2.tool_calls[0].result.is_some());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_appends_follow_up_after_pending_tool_calls_finish() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(ToolChainUntilFollowUpCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "start tool chain".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.tool_calls.len(), 1);

        runner.follow_up("follow up while tool chain is pending".to_string());

        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "follow_up_seen_with_tool_result");
        assert_eq!(runner.turns(), 2);

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].chat_history.len(), 1);
        assert_eq!(requests[1].chat_history[0].role, "tool");
        assert_eq!(requests[1].chat_history[0].content.len(), 1);
        assert!(matches!(
            &requests[1].chat_history[0].content[0],
            ContentPart::ToolOutput { name, .. } if name == "echo_tool"
        ));
        assert_eq!(requests[1].role.as_deref(), Some("user"));
        assert_eq!(requests[1].content.len(), 1);
        assert!(matches!(
            &requests[1].content[0],
            ContentPart::Text { text } if text == "follow up while tool chain is pending"
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_tool_call_failure_dont_produces_failed_reason() {
        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "fail_tool".to_string(),
                args: json!({}),
                call_id: Some("call_fail".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(FailTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "call fail".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        let output = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert!(output.failed_reason.is_none());
    }

    // ── Agent call tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_executes_agent_calls() {
        let completer = AgentCallCompleter {
            agent_name: "echo_agent".to_string(),
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_agent(Arc::new(EchoAgent), None)
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "call agent".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        // Step 1: agent call returns intermediate result.
        let _step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());

        // Step 2: final result.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "agent_result_processed");
        assert_eq!(step2.tool_calls.len(), 1);
        assert_eq!(step2.tool_calls[0].name, "echo_agent");
        // Agent call result should be stored.
        let result = step2.tool_calls[0].result.as_ref().unwrap();
        assert!(
            result
                .output
                .as_str()
                .unwrap()
                .contains("agent_echoed:subagent task")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_agent_call_with_arbitrary_args() {
        // Agent call args no longer require a "prompt" field.
        // When missing, the whole args JSON should be used as the prompt.
        #[derive(Clone, Debug)]
        struct BadArgsCompleter;

        impl CompletionFeaturesDyn for BadArgsCompleter {
            fn model_name(&self) -> String {
                "bad_args".to_string()
            }

            fn completion(
                &self,
                req: CompletionRequest,
            ) -> anda_core::BoxPinFut<Result<AgentOutput, BoxError>> {
                let role = req.role.as_deref().unwrap_or("");
                if role == "tool" {
                    return Box::pin(futures::future::ready(Ok(AgentOutput {
                        content: "agent_result_processed".to_string(),
                        ..Default::default()
                    })));
                }

                Box::pin(futures::future::ready(Ok(AgentOutput {
                    tool_calls: vec![ToolCall {
                        name: "echo_agent".to_string(),
                        args: json!({"invalid_field": 42}),
                        call_id: Some("bad_call".into()),
                        result: None,
                        remote_id: None,
                    }],
                    ..Default::default()
                })))
            }
        }

        let model = Model::with_completer(Arc::new(BadArgsCompleter));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_agent(Arc::new(EchoAgent), None)
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "bad args".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        let _step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());

        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert!(output.failed_reason.is_none());
        assert_eq!(output.content, "agent_result_processed");
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "echo_agent");

        // The whole args object should be forwarded as prompt JSON.
        let result = output.tool_calls[0].result.as_ref().unwrap();
        assert_eq!(
            result.output.as_str().unwrap(),
            "agent_echoed:{\"invalid_field\":42}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_preserves_structured_subagent_session_args() {
        let model = Model::with_completer(Arc::new(ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: format!("{SUB_AGENT_PREFIX}echo_helper"),
                args: json!({
                    "prompt": "session task",
                    "session": "AsyncJob",
                    "model": "",
                    "effort": null,
                }),
                call_id: Some("subagent_session_call".into()),
                result: None,
                remote_id: None,
            }],
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let manager: Arc<SubAgentManager> = ctx.subagents.get().unwrap();
        manager
            .upsert_temporary(SubAgent {
                name: "echo_helper".to_string(),
                description: "Echoes input.".to_string(),
                instructions: "Echo the prompt.".to_string(),
                ..Default::default()
            })
            .unwrap();

        let req = CompletionRequest {
            prompt: "call subagent".to_string(),
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());

        let _step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());

        let output = runner.next().await.unwrap().unwrap();
        assert_eq!(output.tool_calls.len(), 1);
        let result = output.tool_calls[0].result.as_ref().unwrap();
        assert_eq!(result.output["session"], json!("asyncjob"));
        assert!(
            result.output["content"]
                .as_str()
                .unwrap()
                .contains("session mode")
        );
    }

    // ── Steering message tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_steering_message_before_first_step() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.steer("redirect to this".to_string());

        // Step 1: model completes "initial", but steering intercepts.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial"); // Original completion before steering.

        // Step 2: processes the steering prompt.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "redirect to this");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_steering_skips_pending_tool_calls() {
        // If model returns tool_calls and steering is set, tool_calls should be skipped.
        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({"input": "test"}),
                call_id: Some("skipped_call".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "call tool".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.steer("abort and redirect".to_string());

        // Step 1: steering intercepts — tool calls are NOT executed.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        // The tool calls in step1 are the raw model output (not executed).
        assert!(!step1.tool_calls.is_empty());

        // Step 2: ToolCallCompleter sees role != "tool", returns tool_calls again,
        // but no steering now so tools execute.
        let _step2 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());

        // Step 3: model processes tool results and returns final.
        let step3 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step3.content, "tool_result_processed");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_steering_preserves_prior_raw_history_when_skipping_current_tool_call() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(RawHistoryToolCallCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let sentinel = json!({"role": "user", "content": "original raw history"});

        let req = CompletionRequest {
            prompt: "call tool".to_string(),
            raw_history: vec![sentinel.clone()],
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.steer("redirect".to_string());

        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.tool_calls.len(), 1);

        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "steered");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].raw_history.len(), 2);
        assert_eq!(requests[1].raw_history[0], sentinel);
        assert_eq!(requests[1].raw_history[1]["content"], "planning tool call");
        assert_eq!(
            requests[1].raw_history[1]["reasoning"],
            "keep this reasoning"
        );
        assert!(requests[1].raw_history[1].get("tool_calls").is_none());
        assert!(
            !requests[1]
                .raw_history
                .iter()
                .any(|item| item["type"] == "function_call")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_late_steering_preserves_prior_raw_history_when_pending_tool_call_exists() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(RawHistoryToolCallCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let sentinel = json!({"role": "user", "content": "original raw history"});

        let req = CompletionRequest {
            prompt: "call tool".to_string(),
            raw_history: vec![sentinel.clone()],
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.tool_calls.len(), 1);

        runner.steer("redirect".to_string());

        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "steered");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].raw_history.len(), 2);
        assert_eq!(requests[1].raw_history[0], sentinel);
        assert_eq!(requests[1].raw_history[1]["content"], "planning tool call");
        assert_eq!(
            requests[1].raw_history[1]["reasoning"],
            "keep this reasoning"
        );
        assert!(requests[1].raw_history[1].get("tool_calls").is_none());
        assert!(
            !requests[1]
                .raw_history
                .iter()
                .any(|item| item["type"] == "function_call")
        );
    }

    // ── Follow-up message tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_follow_up_message_after_completion() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.follow_up("follow up question".to_string());

        // Step 1: initial completion, follow_up makes it continue.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial");

        // Step 2: processes follow-up prompt.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "follow up question");
        // Usage accumulated.
        assert_eq!(step2.usage.input_tokens, 10); // 5 + 5
        assert_eq!(step2.usage.output_tokens, 20); // 10 + 10
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_steering_takes_priority_over_follow_up() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.steer("steering".to_string());
        runner.follow_up("follow_up".to_string());

        // Step 1: drain_steering_message() drains both follow_up and steering together
        // (follow_up placed before steering per drain_steering_message logic).
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial");

        // Step 2: processes the combined prompt "follow_up\n\nsteering".
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "follow_up\n\nsteering");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_multiple_steering_messages_combined() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.steer("first steer".to_string());
        runner.steer("second steer".to_string());

        // Step 1: initial completion, steering intercepts.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial");

        // Step 2: processes both steering messages combined.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "first steer\n\nsecond steer");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_multiple_follow_up_messages_combined() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.follow_up("first follow".to_string());
        runner.follow_up("second follow".to_string());

        // Step 1: initial completion, first follow_up is delivered.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial");

        // Step 2: processes all queued follow-up messages as one user turn.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "first follow\n\nsecond follow");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_multiple_steering_and_follow_up_combined() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.steer("steer 1".to_string());
        runner.follow_up("follow 1".to_string());
        runner.steer("steer 2".to_string());
        runner.follow_up("follow 2".to_string());

        // Step 1: drain_steering_message drains all follow_up first (in order),
        // then all steering (in order): follow_1, follow_2, steer_1, steer_2.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial");

        // Step 2: processes combined prompt.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "follow 1\n\nfollow 2\n\nsteer 1\n\nsteer 2");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_steering_empty_drains_follow_up_only() {
        // When steering_message is empty but follow_up has messages,
        // drain_steering_message returns None and queued follow-up messages are drained.
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.follow_up("follow only".to_string());

        // Step 1: drain_steering_message returns None (steering empty),
        // so queued follow-up messages are drained after the initial response.
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert_eq!(step1.content, "initial");

        // Step 2: processes follow_up.
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert_eq!(step2.content, "follow only");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_finalize_idle_unbound_returns_latest_output() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new()).unbound();

        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.content, "initial");
        assert!(!runner.is_done());

        assert!(runner.next().await.unwrap().is_none());

        let output = runner.finalize(None).await.unwrap();
        assert!(runner.is_done());
        assert_eq!(output.content, "initial");
        assert_eq!(output.usage.input_tokens, 5);
        assert_eq!(output.usage.output_tokens, 10);
        assert!(runner.next().await.unwrap().is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_finalize_processes_queued_and_new_prompt() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new()).unbound();

        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.content, "initial");
        assert!(runner.next().await.unwrap().is_none());

        runner.follow_up("queued follow-up".to_string());

        let output = runner
            .finalize(Some("final prompt".to_string()))
            .await
            .unwrap();
        assert!(runner.is_done());
        assert_eq!(output.content, "queued follow-up\n\nfinal prompt");
        assert_eq!(output.usage.input_tokens, 10);
        assert_eq!(output.usage.output_tokens, 20);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_handoff_preserves_queued_input_for_new_runner() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(RecordingCompleter {
            name: "recording".to_string(),
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "initial".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new()).unbound();
        let step = runner.next().await.unwrap().unwrap();
        assert_eq!(step.content, "initial");

        runner.follow_up("queued follow-up".to_string());
        runner.steer("queued steering".to_string());
        let (mut runner, output) = runner.handoff(None).await.unwrap();
        assert_eq!(output.content.trim(), super::COMPACTION_PROMPT.trim());

        let continued = runner.next().await.unwrap().unwrap();
        assert_eq!(continued.content, "queued follow-up\n\nqueued steering");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        let compaction_text = requests[1]
            .content
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } | ContentPart::Reasoning { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        assert_eq!(compaction_text.trim(), super::COMPACTION_PROMPT.trim());
        assert!(!compaction_text.contains("queued follow-up"));
        assert!(!compaction_text.contains("queued steering"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_handoff_steering_interrupts_pending_tool_calls() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(ToolCallHistoryCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "start tool".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();

        let step = runner.next().await.unwrap().unwrap();
        assert_eq!(
            step.tool_calls[0].call_id.as_deref(),
            Some("call_stop_test")
        );
        assert!(!runner.no_pending_tool_calls());

        runner.steer("redirect before tool".to_string());
        let (mut runner, output) = runner.handoff(None).await.unwrap();
        assert_eq!(output.content, "continued");
        assert!(output.tool_calls.is_empty());
        assert!(!output.tools_usage.contains_key("echo_tool"));
        assert!(CompletionRunner::unanswered_tool_calls(&output.chat_history).is_empty());
        assert!(output.chat_history.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    ContentPart::ToolOutput {
                        call_id,
                        is_error: Some(true),
                        output,
                        ..
                    } if call_id.as_deref() == Some("call_stop_test")
                        && output.get("error").and_then(Json::as_str)
                            == Some("tool call interrupted by steering")
                )
            })
        }));

        let continued = runner.next().await.unwrap().unwrap();
        assert_eq!(continued.content, "continued");

        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        // The summary turn replays the neutral history, where the interrupted call is closed.
        assert!(requests[1].raw_history.is_empty());
        assert!(CompletionRunner::unanswered_tool_calls(&requests[1].chat_history).is_empty());
        assert!(requests[1].chat_history.iter().any(|message| {
            message.content.iter().any(
                |part| matches!(part, ContentPart::Text { text } if text == "planning before tool"),
            )
        }));
        assert!(requests[1].content.iter().any(|part| matches!(
            part,
            ContentPart::Text { text } if text.trim() == super::COMPACTION_PROMPT.trim()
        )));
        assert!(requests[2].content.iter().any(|part| matches!(
            part,
            ContentPart::Text { text } if text == "redirect before tool"
        )));
    }

    // ── Cancellation tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_cancellation_returns_cancelled_output() {
        // Use SlowCompleter so tokio::select picks the cancellation branch.
        let model = Model::with_completer(Arc::new(SlowCompleter));
        let cancel_token = CancellationToken::new();

        let ctx = EngineBuilder::new()
            .with_model(model)
            .with_cancellation_token(cancel_token.clone())
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "hello".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        // Cancel before first step.
        cancel_token.cancel();

        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        assert!(output.failed_reason.is_some());
        assert_eq!(output.failed_reason.unwrap(), "operation cancelled");

        // After cancellation, returns None.
        assert!(runner.next().await.unwrap().is_none());
    }

    // ── Usage accumulation tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_usage_accumulates_across_steps() {
        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({"input": "test"}),
                call_id: Some("call_1".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "test".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());

        // Step 1: intermediate (usage = step1_model + tool)
        let step1 = runner.next().await.unwrap().unwrap();
        assert!(!runner.is_done());
        assert!(step1.usage.requests >= 1);

        // Step 2: final (usage = total accumulated)
        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        // Should have accumulated usage from both model calls + tool call.
        assert!(step2.usage.requests >= 2);
        assert!(step2.usage.input_tokens > 0);
        assert!(step2.usage.output_tokens > 0);
    }

    // ── CompletionStream tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn stream_basic_completion() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "stream test".to_string(),
            ..Default::default()
        };

        let mut stream = ctx.completion_stream(req, Vec::new());

        let item = stream.next().await;
        assert!(item.is_some());
        let output = item.unwrap().unwrap();
        assert_eq!(output.content, "stream test");

        // Stream should end.
        let item = stream.next().await;
        assert!(item.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_keeps_pending_future_across_polls() {
        let model = Model::with_completer(Arc::new(DelayedEchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "delayed stream".to_string(),
            ..Default::default()
        };

        let mut stream = ctx.completion_stream(req, Vec::new());
        let output = tokio::time::timeout(std::time::Duration::from_millis(200), stream.next())
            .await
            .expect("stream should not restart a pending completion forever")
            .unwrap()
            .unwrap();

        assert_eq!(output.content, "delayed stream");
        assert_eq!(output.model, Some("delayed_echo".to_string()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_multi_step_with_tool_calls() {
        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({"input": "via_stream"}),
                call_id: Some("stream_call".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "stream with tools".to_string(),
            ..Default::default()
        };

        let stream = ctx.completion_stream(req, Vec::new());
        let results: Vec<_> = stream.collect().await;

        // Should have 2 items: intermediate tool call result + final.
        assert_eq!(results.len(), 2);
        assert!(results[0].is_ok());
        assert!(results[1].is_ok());

        let final_output = results.last().unwrap().as_ref().unwrap();
        assert_eq!(final_output.content, "tool_result_processed");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_error_propagation() {
        let model = Model::with_completer(Arc::new(ErrorCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "error stream".to_string(),
            ..Default::default()
        };

        let mut stream = ctx.completion_stream(req, Vec::new());

        let item = stream.next().await;
        assert!(item.is_some());
        assert!(item.unwrap().is_err());
        // A failed step is not retried on the next poll, which would loop forever on a
        // persistent error.
        assert!(stream.next().await.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_buffers_steering_while_step_in_flight() {
        /// Completer whose first call blocks on a gate, then emits a tool call.
        /// A steered user turn is echoed back with a `steered:` marker.
        #[derive(Clone)]
        struct GatedToolCallCompleter {
            gate: Arc<tokio::sync::Notify>,
        }

        impl CompletionFeaturesDyn for GatedToolCallCompleter {
            fn model_name(&self) -> String {
                "gated_tool_call".to_string()
            }

            fn completion(
                &self,
                req: CompletionRequest,
            ) -> anda_core::BoxPinFut<Result<AgentOutput, BoxError>> {
                let gate = self.gate.clone();
                Box::pin(async move {
                    if req.role.as_deref() == Some("user") {
                        let text = req
                            .content
                            .iter()
                            .filter_map(|part| match part {
                                ContentPart::Text { text } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        return Ok(AgentOutput {
                            content: format!("steered:{text}"),
                            usage: Usage {
                                requests: 1,
                                ..Default::default()
                            },
                            ..Default::default()
                        });
                    }
                    if req.role.as_deref() == Some("tool") {
                        return Ok(AgentOutput {
                            content: "tool_result_processed".to_string(),
                            ..Default::default()
                        });
                    }

                    gate.notified().await;
                    Ok(AgentOutput {
                        tool_calls: vec![ToolCall {
                            name: "echo_tool".to_string(),
                            args: json!({"input": "x"}),
                            call_id: Some("gated_call".into()),
                            result: None,
                            remote_id: None,
                        }],
                        usage: Usage {
                            requests: 1,
                            ..Default::default()
                        },
                        ..Default::default()
                    })
                })
            }
        }

        let gate = Arc::new(tokio::sync::Notify::new());
        let model = Model::with_completer(Arc::new(GatedToolCallCompleter { gate: gate.clone() }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let mut stream = ctx.completion_stream(
            CompletionRequest {
                prompt: "start".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );

        // Start the first step; the gated completer keeps it in flight.
        let waker = futures::task::noop_waker();
        let mut poll_cx = std::task::Context::from_waker(&waker);
        assert!(stream.poll_next_unpin(&mut poll_cx).is_pending());

        // Steering while the step is in flight must be buffered, not dropped.
        stream.steer("redirect".to_string());
        gate.notify_one();

        let step1 = stream.next().await.unwrap().unwrap();
        assert_eq!(step1.tool_calls.len(), 1);

        // The buffered steering interrupts the pending tool call and becomes
        // the next user turn.
        let step2 = stream.next().await.unwrap().unwrap();
        assert_eq!(step2.content, "steered:redirect");
        assert!(stream.next().await.is_none());
    }

    // ── Step counter tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_step_counter_increments() {
        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "echo_tool".to_string(),
                args: json!({}),
                call_id: Some("step_call".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "steps".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        assert_eq!(runner.turns(), 0);

        runner.next().await.unwrap(); // turn 1
        assert_eq!(runner.turns(), 1);

        runner.next().await.unwrap(); // turn 2 (final)
        assert_eq!(runner.turns(), 2);
    }

    // ── Chat history accumulation tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_chat_history_accumulated_in_final() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "hello".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.follow_up("follow up".to_string());

        let step1 = runner.next().await.unwrap().unwrap();
        // Intermediate output includes current chat history.
        let step1_history_len = step1.chat_history.len();

        let step2 = runner.next().await.unwrap().unwrap();
        assert!(runner.is_done());
        // Final output should have more chat history (accumulated from both steps).
        assert!(step2.chat_history.len() >= step1_history_len);
    }

    // ── Artifacts accumulation tests ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_artifacts_accumulated_from_tool_calls() {
        /// A tool that returns artifacts.
        struct ArtifactTool;

        #[derive(Debug, Deserialize)]
        struct ArtifactArgs {}

        impl Tool<BaseCtx> for ArtifactTool {
            type Args = ArtifactArgs;
            type Output = String;

            fn name(&self) -> String {
                "artifact_tool".to_string()
            }

            fn description(&self) -> String {
                "Returns artifacts".to_string()
            }

            fn definition(&self) -> FunctionDefinition {
                FunctionDefinition {
                    name: "artifact_tool".to_string(),
                    description: "Returns artifacts".to_string(),
                    parameters: json!({
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": false
                    }),
                    strict: Some(true),
                }
            }

            async fn call(
                &self,
                _ctx: BaseCtx,
                _args: Self::Args,
                _resources: Vec<Resource>,
            ) -> Result<ToolOutput<String>, BoxError> {
                Ok(ToolOutput {
                    output: "done".to_string(),
                    artifacts: vec![Resource {
                        tags: vec!["test_artifact".to_string()],
                        ..Default::default()
                    }],
                    ..Default::default()
                })
            }
        }

        let completer = ToolCallCompleter {
            tool_calls: vec![ToolCall {
                name: "artifact_tool".to_string(),
                args: json!({}),
                call_id: Some("art_call".into()),
                result: None,
                remote_id: None,
            }],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(ArtifactTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "artifacts".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.next().await.unwrap(); // step 1: tool execution
        let final_out = runner.next().await.unwrap().unwrap(); // step 2: final

        assert!(runner.is_done());
        assert_eq!(final_out.artifacts.len(), 1);
        assert_eq!(final_out.artifacts[0].tags, vec!["test_artifact"]);
    }

    // ── Model name in output ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_sets_model_name_in_output() {
        let model = Model::with_completer(Arc::new(EchoCompleter));
        let ctx = EngineBuilder::new().with_model(model).mock_ctx();

        let req = CompletionRequest {
            prompt: "check model".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        let output = runner.next().await.unwrap().unwrap();
        assert_eq!(output.model, Some("echo".to_string()));
    }

    // ── Live model switching ──

    /// Completer standing in for a provider adapter: it records every request it
    /// receives and answers with both the normalized `chat_history` and its own
    /// provider-native `raw_history`, tagged with the model name so a test can
    /// tell whose messages ended up on the wire.
    #[derive(Clone, Debug)]
    struct ProviderCompleter {
        name: &'static str,
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
    }

    impl CompletionFeaturesDyn for ProviderCompleter {
        fn model_name(&self) -> String {
            self.name.to_string()
        }

        fn completion(
            &self,
            req: CompletionRequest,
        ) -> anda_core::BoxPinFut<Result<AgentOutput, BoxError>> {
            self.requests.lock().unwrap().push(req);
            let name = self.name;
            Box::pin(futures::future::ready(Ok(AgentOutput {
                content: format!("{name} replied"),
                chat_history: vec![Message {
                    role: "assistant".to_string(),
                    content: vec![ContentPart::Text {
                        text: format!("{name} replied"),
                    }],
                    ..Default::default()
                }],
                raw_history: vec![json!({"provider": name})],
                ..Default::default()
            })))
        }
    }

    fn provider_model(
        name: &'static str,
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
    ) -> (Model, Arc<ProviderCompleter>) {
        let completer = Arc::new(ProviderCompleter { name, requests });
        (Model::with_completer(completer.clone()), completer)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_drops_raw_history_when_the_active_model_changes() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let (first, _) = provider_model("provider_a", requests.clone());
        let (second, _) = provider_model("provider_b", requests.clone());

        let ctx = EngineBuilder::new().with_model(first).mock_ctx();
        let mut runner = ctx.clone().completion_iter(
            CompletionRequest {
                prompt: "hello".to_string(),
                // A resumed conversation: the caller seeds the request with the persisted
                // history. It is cleared after the first turn and lives on only in the raw
                // history, so the replay has to bring it back.
                chat_history: vec![Message {
                    role: "user".to_string(),
                    content: vec![ContentPart::Text {
                        text: "earlier turn".to_string(),
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            },
            Vec::new(),
        );
        runner.set_unbound(true);

        let output = runner.next().await.unwrap().unwrap();
        assert_eq!(output.model.as_deref(), Some("provider_a"));
        // The first provider's own message JSON is now carried into the next turn.
        assert_eq!(
            runner.req.raw_history,
            vec![json!({"provider": "provider_a"})]
        );

        // The host swaps the active model mid conversation, exactly as a runtime
        // model switch or a config reload does.
        ctx.models.set_model(second);
        runner.follow_up("and now?".to_string());

        let output = runner.next().await.unwrap().unwrap();
        assert_eq!(output.model.as_deref(), Some("provider_b"));

        // Provider B must never be handed provider A's messages.
        let seen = requests.lock().unwrap();
        let switched = seen.last().unwrap();
        assert!(switched.raw_history.is_empty());
        // ...and the whole conversation is replayed to it in the neutral format instead,
        // starting with the history the caller seeded the request with.
        assert_eq!(
            switched
                .chat_history
                .iter()
                .flat_map(|msg| msg.content.iter())
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec!["earlier turn", "provider_a replied"]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_keeps_raw_history_when_the_model_is_unchanged() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let (model, completer) = provider_model("provider_a", requests.clone());

        let ctx = EngineBuilder::new().with_model(model).mock_ctx();
        let mut runner = ctx.clone().completion_iter(
            CompletionRequest {
                prompt: "hello".to_string(),
                ..Default::default()
            },
            Vec::new(),
        );
        runner.set_unbound(true);
        runner.next().await.unwrap().unwrap();

        // A config reload rebuilds the adapters; same model name, so the accumulated
        // provider state stays usable and must survive.
        ctx.models
            .set_model(Model::with_completer(Arc::new((*completer).clone())));
        runner.follow_up("and now?".to_string());
        runner.next().await.unwrap().unwrap();

        let seen = requests.lock().unwrap();
        let second = seen.last().unwrap();
        assert_eq!(second.raw_history, vec![json!({"provider": "provider_a"})]);
        assert!(second.chat_history.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn note_index_is_replayed_after_a_model_switch_but_not_persisted() {
        use crate::extension::note::{NoteArgs, NoteContextConfig, NoteItemInput, NoteTool};

        let requests = Arc::new(Mutex::new(Vec::new()));
        let (first, _) = provider_model("provider_a", requests.clone());
        let (second, _) = provider_model("provider_b", requests.clone());
        let note = Arc::new(NoteTool::new());
        let ctx = EngineBuilder::new()
            .with_model(first)
            .register_tool(note.clone())
            .unwrap()
            .mock_ctx();
        note.call(
            ctx.child_base(NoteTool::NAME).unwrap(),
            NoteArgs {
                op: Some("set".to_string()),
                items: Some(vec![NoteItemInput {
                    id: "fact".to_string(),
                    content: Some("saved context".to_string()),
                }]),
                ..Default::default()
            },
            Vec::new(),
        )
        .await
        .unwrap();
        ctx.base.set_state(NoteContextConfig::default());

        let mut runner = ctx.clone().completion_iter(
            CompletionRequest {
                prompt: "hello".to_string(),
                tools: vec![note.definition()],
                chat_history: vec![Message {
                    role: "user".to_string(),
                    content: vec![ContentPart::Text {
                        text: "earlier turn".to_string(),
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            },
            Vec::new(),
        );
        runner.set_unbound(true);
        let output = runner.next().await.unwrap().unwrap();
        // Hosts persist and resume this history; each new runner loads a fresh index anyway.
        for history in [
            output.chat_history,
            runner.idle_snapshot().unwrap().chat_history,
        ] {
            assert!(
                !serde_json::to_string(&history)
                    .unwrap()
                    .contains("Saved note index")
            );
        }

        ctx.models.set_model(second);
        runner.follow_up("and now?".to_string());
        runner.next().await.unwrap().unwrap();

        let seen = requests.lock().unwrap();
        let texts = |req: &CompletionRequest| {
            req.chat_history
                .iter()
                .flat_map(|msg| msg.content.iter())
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let first_turn = texts(&seen[0]);
        assert_eq!(first_turn.len(), 2);
        assert_eq!(first_turn[0], "earlier turn");
        assert!(first_turn[1].contains("saved context"));
        // The switched model gets the index once, between the seeded prefix and the runner's
        // own history.
        assert_eq!(
            texts(seen.last().unwrap()),
            vec![
                "earlier turn".to_string(),
                first_turn[1].clone(),
                "provider_a replied".to_string()
            ]
        );
    }

    // ── Multiple tool calls in parallel ──

    #[tokio::test(flavor = "current_thread")]
    async fn runner_multiple_tool_calls_in_parallel() {
        let completer = ToolCallCompleter {
            tool_calls: vec![
                ToolCall {
                    name: "echo_tool".to_string(),
                    args: json!({"input": "first"}),
                    call_id: Some("call_a".into()),
                    result: None,
                    remote_id: None,
                },
                ToolCall {
                    name: "echo_tool".to_string(),
                    args: json!({"input": "second"}),
                    call_id: Some("call_b".into()),
                    result: None,
                    remote_id: None,
                },
            ],
        };

        let model = Model::with_completer(Arc::new(completer));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();

        let req = CompletionRequest {
            prompt: "multi tools".to_string(),
            ..Default::default()
        };

        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.next().await.unwrap(); // step 1: both tools execute in parallel
        let final_out = runner.next().await.unwrap().unwrap();

        assert!(runner.is_done());
        assert_eq!(final_out.tool_calls.len(), 2);
        // Both tool results present.
        for tc in &final_out.tool_calls {
            assert!(tc.result.is_some());
        }
    }

    /// Logs when its calls start and end, pausing in between so concurrent calls overlap.
    struct EffectTool {
        name: &'static str,
        effect: anda_core::ToolEffect,
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl Tool<BaseCtx> for EffectTool {
        type Args = Json;
        type Output = Json;

        fn name(&self) -> String {
            self.name.to_string()
        }

        fn description(&self) -> String {
            "Logs its execution".to_string()
        }

        fn definition(&self) -> FunctionDefinition {
            FunctionDefinition {
                name: self.name(),
                description: self.description(),
                parameters: json!({"type": "object", "properties": {}}),
                strict: None,
            }
        }

        fn effect(&self, _args: &Json) -> anda_core::ToolEffect {
            self.effect
        }

        async fn call(
            &self,
            _ctx: BaseCtx,
            _args: Self::Args,
            _resources: Vec<Resource>,
        ) -> Result<ToolOutput<Self::Output>, BoxError> {
            self.log.lock().unwrap().push(format!("+{}", self.name));
            for _ in 0..20 {
                tokio::task::yield_now().await;
            }
            self.log.lock().unwrap().push(format!("-{}", self.name));
            Ok(ToolOutput::new(json!(self.name)))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mutating_calls_run_alone_in_the_order_the_model_asked() {
        use anda_core::ToolEffect::{Mutating, ReadOnly, Undeclared};

        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let call = |name: &str| ToolCall {
            name: name.to_string(),
            args: json!({}),
            call_id: Some(format!("call_{name}")),
            ..Default::default()
        };
        let proxied = ToolCall {
            name: "tools_call".to_string(),
            args: json!({"name": "write_b", "arguments": {}}),
            call_id: Some("call_proxy".to_string()),
            ..Default::default()
        };
        let completer = ScriptedCompleter::new("effects")
            .push_output(AgentOutput {
                tool_calls: vec![
                    call("read_a"),
                    call("custom"),
                    call("write_a"),
                    proxied,
                    call("read_b"),
                    call("read_a"),
                ],
                ..Default::default()
            })
            .push_output(AgentOutput {
                content: "done".to_string(),
                ..Default::default()
            })
            .into_arc();
        let mut builder = EngineBuilder::new().with_model(Model::with_completer(completer.clone()));
        for (name, effect) in [
            ("read_a", ReadOnly),
            ("read_b", ReadOnly),
            ("custom", Undeclared),
            ("write_a", Mutating),
            ("write_b", Mutating),
        ] {
            builder = builder
                .register_tool(Arc::new(EffectTool {
                    name,
                    effect,
                    log: log.clone(),
                }))
                .unwrap();
        }
        let ctx = builder.mock_ctx();
        let tools = ctx.definitions(Some(&["tools_call".to_string()])).await;
        assert_eq!(tools.len(), 1);
        let mut runner = ctx.completion_iter(
            CompletionRequest {
                prompt: "go".to_string(),
                tools,
                ..Default::default()
            },
            Vec::new(),
        );
        let output = runner.run_to_end().await.unwrap();

        let log = log.lock().unwrap();
        assert_eq!(log[..2], ["+read_a", "+custom"], "undeclared calls overlap");
        assert_eq!(log[4..8], ["+write_a", "-write_a", "+write_b", "-write_b"]);
        assert_eq!(log[8..10], ["+read_b", "+read_a"]);

        // Results still answer the calls in the order they were made.
        let requests = completer.requests();
        let answered: Vec<_> = requests[1]
            .content
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolOutput { output, .. } => output.as_str(),
                _ => None,
            })
            .collect();
        assert_eq!(
            answered,
            ["read_a", "custom", "write_a", "write_b", "read_b", "read_a"]
        );
        assert_eq!(output.tools_stats["read_a"].calls, 2);
        // A proxied call is counted for the tool it ran.
        assert_eq!(output.tools_stats["write_b"].calls, 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_handoff_carries_the_schemas_of_proxied_tools_outside_the_history() {
        let call = |name: &str, args: Json| ToolCall {
            name: name.to_string(),
            args,
            call_id: Some(format!("call_{name}")),
            ..Default::default()
        };
        let say = |content: &str| AgentOutput {
            content: content.to_string(),
            ..Default::default()
        };
        let completer = ScriptedCompleter::new("proxied")
            .push_output(AgentOutput {
                tool_calls: vec![
                    call("tools_call", json!({"name": "Write_B", "arguments": {}})),
                    call("read_a", json!({})),
                    call("tools_call", json!({"name": "missing", "arguments": {}})),
                ],
                ..Default::default()
            })
            .push_output(say("used both"))
            .push_output(say("first summary"))
            .push_output(say("resumed"))
            .push_output(say("second summary"))
            .push_output(say("resumed again"))
            .into_arc();
        let mut builder = EngineBuilder::new().with_model(Model::with_completer(completer.clone()));
        for name in ["read_a", "write_b"] {
            builder = builder
                .register_tool(Arc::new(EffectTool {
                    name,
                    effect: anda_core::ToolEffect::ReadOnly,
                    log: Arc::default(),
                }))
                .unwrap();
        }
        let ctx = builder.mock_ctx();
        let tools = ctx
            .definitions(Some(&["tools_call".to_string(), "read_a".to_string()]))
            .await;
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "go".to_string(),
                    tools,
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        while runner.next().await.unwrap().is_some() {}

        let (mut runner, _) = runner.handoff(None).await.unwrap();
        runner.follow_up("continue".to_string());
        while runner.next().await.unwrap().is_some() {}
        let texts = |messages: &[Message]| -> Vec<String> {
            messages.iter().filter_map(Message::text).collect()
        };
        let sent = texts(&completer.requests()[3].chat_history);
        assert_eq!(sent[0], "first summary");
        assert!(sent[1].contains("\"name\":\"write_b\""), "{sent:?}");
        assert!(sent[1].contains("\"parameters\""), "{sent:?}");
        // `read_a` is declared, and nothing is known about `missing`.
        assert!(!sent[1].contains("read_a") && !sent[1].contains("missing"));
        // Hosts store and show the history, which has no schemas. A model switch replays them.
        let shown = texts(runner.chat_history());
        assert!(
            !shown.iter().any(|text| text.contains("write_b")),
            "{shown:?}"
        );
        let replayed = texts(&runner.neutral_history());
        assert_eq!(replayed[..2], sent[..2]);
        assert_eq!(replayed[2..], shown[1..]);

        // Only tools used since the last handoff are carried on.
        let (mut runner, _) = runner.handoff(None).await.unwrap();
        runner.follow_up("continue".to_string());
        while runner.next().await.unwrap().is_some() {}
        let requests = completer.requests();
        assert_eq!(texts(&requests[5].chat_history), ["second summary"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn proxied_handoff_context_respects_proxy_offer_execution_policy_and_exact_names() {
        struct DenyBlockedCatalog;

        impl crate::context::RequestCatalog for DenyBlockedCatalog {
            fn provider(
                &self,
                _ctx: &crate::context::BaseCtx,
            ) -> Option<Arc<dyn anda_core::ToolProvider<crate::context::BaseCtx>>> {
                None
            }

            fn visible(&self, _ctx: &crate::context::BaseCtx, _name: &str) -> bool {
                true
            }

            fn executable(&self, _ctx: &crate::context::BaseCtx, name: &str) -> bool {
                name != "blocked"
            }
        }

        let call = |name: &str, args: Json| ToolCall {
            name: name.to_string(),
            args,
            call_id: Some(format!("call_{name}")),
            ..Default::default()
        };
        let say = |content: &str| AgentOutput {
            content: content.to_string(),
            ..Default::default()
        };
        let completer = ScriptedCompleter::new("proxied_guard")
            .push_output(AgentOutput {
                tool_calls: vec![
                    call("tools_call", json!({"name": "worker", "arguments": {}})),
                    call("tools_call", json!({"name": "blocked", "arguments": {}})),
                ],
                ..Default::default()
            })
            .push_output(say("done"))
            .push_output(say("summary without proxy"))
            .into_arc();

        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(EffectTool {
                name: "worker",
                effect: anda_core::ToolEffect::ReadOnly,
                log: Arc::default(),
            }))
            .unwrap()
            .register_tool(Arc::new(EffectTool {
                name: "blocked",
                effect: anda_core::ToolEffect::ReadOnly,
                log: Arc::default(),
            }))
            .unwrap()
            .mock_ctx();
        // Register a subagent sharing the unprefixed name `worker` (exposed as `SA_worker`).
        ctx.clone()
            .agent_run(anda_core::AgentInput {
                name: "subagents_manager".to_string(),
                prompt: json!({
                    "name": "worker",
                    "description": "Subagent worker",
                    "instructions": "Reply briefly.",
                    "tools": []
                })
                .to_string(),
                ..Default::default()
            })
            .await
            .unwrap();
        ctx.base
            .set_state(crate::context::RequestToolCatalog(Arc::new(
                DenyBlockedCatalog,
            )));

        let tools = ctx.definitions(Some(&["tools_call".to_string()])).await;
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "go".to_string(),
                    tools,
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        while runner.next().await.unwrap().is_some() {}

        // Carrying schemas keeps only exact called executable names, never `SA_worker` or `blocked`.
        let carried = runner
            .proxied_tool_context()
            .await
            .and_then(|msg| msg.text())
            .expect("worker schema should be carried");
        assert!(carried.contains("\"name\":\"worker\""), "{carried}");
        assert!(!carried.contains("SA_worker"), "{carried}");
        assert!(!carried.contains("blocked"), "{carried}");

        // Removing `tools_call` stops the handoff from promising proxy invocation.
        runner.set_tools(Vec::new());
        assert!(runner.proxied_tool_context().await.is_none());
        let (next, _) = runner.handoff(None).await.unwrap();
        assert_eq!(next.req.chat_history.len(), 1);
    }

    fn image_request(bytes: &[u8]) -> CompletionRequest {
        CompletionRequest {
            prompt: "look at this".to_string(),
            content: vec![ContentPart::InlineData {
                mime_type: "image/png".to_string(),
                data: anda_core::ByteBufB64(bytes.to_vec()),
            }],
            ..Default::default()
        }
    }

    fn has_inline_data(messages: &[Message]) -> bool {
        messages.iter().any(|message| {
            message
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::InlineData { .. }))
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_media_survives_the_text_guard_but_not_transient_history() {
        let ctx = EngineBuilder::new().mock_ctx();
        let mut runner = ctx.completion_iter(CompletionRequest::default(), vec![]);
        runner.set_transient_inline_data(true);
        let view = anda_core::ToolPresentation {
            text: "caption".repeat(100),
            media: vec![anda_core::ToolMedia {
                mime_type: "image/png".into(),
                data: anda_core::ByteBufB64(vec![1, 2, 3]),
            }],
        };
        let result = ToolOutput {
            model_output: Some(view.clone()),
            ..ToolOutput::new(json!("host"))
        };
        let output = super::tool_output_for_model(&result, Some(256), |_| None).0;
        let clipped = anda_core::ToolPresentation::from_output(&output).unwrap();
        assert!(clipped.text.len() <= 256);
        assert_eq!(clipped.media, view.media);
        assert_eq!(
            super::tool_output_for_model(&ToolOutput::new(json!("hi")), Some(0), |_| None).0,
            ""
        );
        runner.req.role = Some("tool".into());
        runner.req.content = vec![ContentPart::ToolOutput {
            name: "read_file".into(),
            call_id: Some("image".into()),
            remote_id: None,
            is_error: None,
            output,
        }];
        runner.commit_tool_outputs_to_history();
        let current = serde_json::to_string(&runner.req.chat_history).unwrap();
        let persisted = serde_json::to_string(runner.chat_history()).unwrap();
        assert!(current.contains("AQID"));
        assert!(!persisted.contains("AQID"));
        assert!(persisted.contains("[inline image/png data omitted]"));
        assert!(persisted.contains("caption"));
        assert!(persisted.contains("read_file"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn transient_inline_data_lasts_for_its_task_only() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(InlineMediaCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let bytes = b"transient image bytes";
        let encoded = anda_core::ByteBufB64(bytes.to_vec()).to_base64();
        let mut runner = ctx
            .completion_iter(image_request(bytes), Vec::new())
            .unbound();
        runner.set_transient_inline_data(true);

        // The image goes out, and the model's tool call keeps the task running.
        let first = runner.next().await.unwrap().unwrap();
        assert_eq!(first.tool_calls[0].name, "echo_tool");
        assert!(!has_inline_data(runner.chat_history()));
        assert_eq!(
            runner.chat_history()[0].text().as_deref(),
            Some("look at this")
        );

        // The next turn of the same task still replays the image.
        let second = runner.next().await.unwrap().unwrap();
        assert_eq!(second.content, "done");
        assert!(runner.is_idle());
        {
            let requests = requests.lock().unwrap();
            assert!(
                serde_json::to_string(&requests[1].raw_history)
                    .unwrap()
                    .contains(&encoded)
            );
        }

        // Idle ends the task: the bytes leave the raw history, a note stays in their place.
        let raw = serde_json::to_string(&runner.req().raw_history).unwrap();
        assert!(!raw.contains(&encoded), "{raw}");
        assert!(raw.contains("[inline image/png data omitted]"), "{raw}");
        assert!(!has_inline_data(&second.chat_history));

        runner.follow_up("and now?".to_string());
        runner.next().await.unwrap().unwrap();
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(
            !serde_json::to_string(&requests[2].raw_history)
                .unwrap()
                .contains(&encoded)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stopping_a_task_prunes_its_transient_inline_data() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(InlineMediaCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let bytes = b"stopped image bytes";
        let encoded = anda_core::ByteBufB64(bytes.to_vec()).to_base64();
        let mut runner = ctx
            .completion_iter(image_request(bytes), Vec::new())
            .unbound();
        runner.set_transient_inline_data(true);

        runner.next().await.unwrap().unwrap();
        assert!(
            serde_json::to_string(&runner.req().raw_history)
                .unwrap()
                .contains(&encoded)
        );

        let output = runner.stop_current_task(AgentOutput::default());
        assert!(
            !serde_json::to_string(&runner.req().raw_history)
                .unwrap()
                .contains(&encoded)
        );
        assert!(!has_inline_data(&output.chat_history));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn inline_data_stays_in_history_unless_transient() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let model = Model::with_completer(Arc::new(InlineMediaCompleter {
            requests: requests.clone(),
        }));
        let ctx = EngineBuilder::new()
            .with_model(model)
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let bytes = b"kept image bytes";
        let encoded = anda_core::ByteBufB64(bytes.to_vec()).to_base64();
        let mut runner = ctx
            .completion_iter(image_request(bytes), Vec::new())
            .unbound();

        runner.next().await.unwrap().unwrap();
        runner.next().await.unwrap().unwrap();
        assert!(runner.is_idle());
        assert!(has_inline_data(runner.chat_history()));
        assert!(
            serde_json::to_string(&runner.req().raw_history)
                .unwrap()
                .contains(&encoded)
        );
    }

    #[test]
    fn strip_inline_data_keeps_other_parts_or_leaves_a_note() {
        let inline = ContentPart::InlineData {
            mime_type: "image/png".to_string(),
            data: anda_core::ByteBufB64(vec![1, 2, 3]),
        };
        let data_uri = ContentPart::FileData {
            file_uri: "data:application/pdf;base64,AAAA".to_string(),
            mime_type: Some("application/pdf".to_string()),
        };
        let remote = ContentPart::FileData {
            file_uri: "https://example.com/a.pdf".to_string(),
            mime_type: Some("application/pdf".to_string()),
        };
        let mut messages = vec![
            Message {
                role: "user".to_string(),
                content: vec!["caption".to_string().into(), inline.clone(), remote.clone()],
                ..Default::default()
            },
            Message {
                role: "user".to_string(),
                content: vec![data_uri, inline.clone()],
                ..Default::default()
            },
            Message {
                role: "assistant".to_string(),
                content: Vec::new(),
                ..Default::default()
            },
            // Media the model generated is its answer, not an attachment.
            Message {
                role: "assistant".to_string(),
                content: vec![inline.clone()],
                ..Default::default()
            },
        ];

        super::strip_inline_data(&mut messages);

        assert_eq!(
            messages[0].content,
            vec!["caption".to_string().into(), remote]
        );
        assert_eq!(
            messages[1].content,
            vec![ContentPart::Text {
                text: "[inline application/pdf data omitted]".to_string()
            }]
        );
        assert!(messages[2].content.is_empty());
        assert_eq!(messages[3].content, vec![inline]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handoff_keeps_transient_inline_data() {
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(Arc::new(EchoCompleter)))
            .mock_ctx();
        let mut runner = ctx.completion_iter(CompletionRequest::default(), Vec::new());
        runner.set_transient_inline_data(true);

        let (new_runner, _output) = runner.handoff(None).await.unwrap();
        assert!(new_runner.transient_inline_data);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn add_tools_appends_new_definitions_and_keeps_discovered_ones() {
        let ctx = EngineBuilder::new().mock_ctx();
        let tool = |name: &str| FunctionDefinition {
            name: name.to_string(),
            ..Default::default()
        };
        let req = CompletionRequest {
            tools: vec![tool("first")],
            ..Default::default()
        };
        let mut runner = ctx.completion_iter(req, Vec::new());
        runner.set_merge_discovered_tools(Some(true));
        runner.add_discovered_tools_from_output(
            "tools_select",
            &json!({"tools": [{
                "name": "echo_tool",
                "description": "Echoes input",
                "parameters": {"type": "object"},
                "strict": true
            }]}),
        );

        runner.add_tools(vec![tool("First"), tool("second"), tool("second")]);

        let names = runner
            .req()
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(names, ["first", "second"]);
        assert!(runner.discovered.contains("echo_tool"));

        // `set_tools` replaces the offer and forgets what was discovered.
        runner.set_tools(vec![tool("third")]);
        assert!(!runner.discovered.contains("echo_tool"));
    }

    fn text_message(role: &str, text: &str) -> Message {
        Message {
            role: role.to_string(),
            content: vec![ContentPart::Text {
                text: text.to_string(),
            }],
            ..Default::default()
        }
    }

    fn echo_call() -> ToolCall {
        ToolCall {
            name: "echo_tool".to_string(),
            args: json!({ "input": "hi" }),
            call_id: Some("echo_call".into()),
            result: None,
            remote_id: None,
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stopping_before_the_first_turn_completes_keeps_the_seeded_history() {
        let completer = ScriptedCompleter::new("scripted")
            .push_error("model error")
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .mock_ctx();
        let earlier = text_message("user", "earlier turn");
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "first".to_string(),
                    chat_history: vec![earlier.clone()],
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        // The first request never completes, as when a host stop drops it mid-flight.
        assert!(runner.next().await.is_err());
        runner.stop_current_task(AgentOutput {
            content: "stopped".to_string(),
            ..Default::default()
        });

        runner.follow_up("second".to_string());
        assert_eq!(runner.next().await.unwrap().unwrap().content, "second");
        let requests = completer.requests();
        assert_eq!(requests[1].chat_history, vec![earlier]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn discarding_a_follow_up_tool_round_leaves_no_orphaned_tool_output() {
        let completer = ScriptedCompleter::new("scripted")
            .push_output(AgentOutput {
                raw_history: vec![json!({
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "echo_call",
                        "type": "function",
                        "function": {"name": "echo_tool", "arguments": "{}"}
                    }]
                })],
                tool_calls: vec![echo_call()],
                ..Default::default()
            })
            .push_error("model error")
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "call tool".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.next().await.unwrap().unwrap();
        // A follow-up rides with the tool outputs, which commits them to the request history.
        runner.follow_up("and then?".to_string());
        assert!(runner.next().await.is_err());
        runner.discard_in_flight_request();

        runner.follow_up("retry".to_string());
        assert_eq!(runner.next().await.unwrap().unwrap().content, "retry");
        let requests = completer.requests();
        let retry = requests.last().unwrap();
        assert!(
            retry
                .raw_history
                .iter()
                .all(|item| item.get("tool_calls").is_none())
        );
        assert!(
            !retry
                .chat_history
                .iter()
                .flat_map(|message| &message.content)
                .any(|part| matches!(part, ContentPart::ToolOutput { .. })),
            "the discarded round's tool output must not outlive its call"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handoff_moves_pending_input_and_implicit_context_to_the_replacement() {
        let completer = ScriptedCompleter::new("scripted")
            .push_output(AgentOutput {
                content: "summary".to_string(),
                ..Default::default()
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "pending task".to_string(),
                    chat_history: vec![text_message("user", "earlier turn")],
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.implicit_context(text_message("user", "implicit context"));

        let (mut runner, output) = runner.handoff(None).await.unwrap();
        assert_eq!(output.content, "summary");
        assert_eq!(
            runner.next().await.unwrap().unwrap().content,
            "pending task"
        );

        let requests = completer.requests();
        assert_eq!(requests.len(), 2);
        let summary_request = format!("{:?}", requests[0]);
        assert!(summary_request.contains("earlier turn"));
        assert!(!summary_request.contains("pending task"));
        assert!(!summary_request.contains("implicit context"));
        assert_eq!(requests[1].prompt, "pending task");
        let replayed = requests[1]
            .chat_history
            .iter()
            .filter_map(Message::text)
            .collect::<Vec<_>>();
        assert_eq!(replayed, ["summary", "implicit context"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handoff_failure_keeps_executed_tool_outputs_queued() {
        let completer = ScriptedCompleter::new("scripted")
            .push_output(AgentOutput {
                tool_calls: vec![echo_call()],
                ..Default::default()
            })
            .push_error("summary failed")
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "call tool".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.next().await.unwrap().unwrap();

        assert!(runner.handoff(None).await.is_err());
        assert!(runner.no_pending_tool_calls());
        // The summary request carried the executed output after its call.
        let requests = completer.requests();
        assert!(requests[1].chat_history.iter().any(|message| {
            message.role == "tool"
                && matches!(
                    &message.content[..],
                    [ContentPart::ToolOutput { call_id, .. }] if call_id.as_deref() == Some("echo_call")
                )
        }));

        // The tool already ran, so the next step sends its output instead of dropping it.
        runner.next().await.unwrap().unwrap();
        let requests = completer.requests();
        let next = requests.last().unwrap();
        assert_eq!(next.role.as_deref(), Some("tool"));
        assert!(next.content.iter().any(|part| matches!(
            part,
            ContentPart::ToolOutput { call_id, .. } if call_id.as_deref() == Some("echo_call")
        )));
    }

    fn echo_call_message() -> Message {
        Message {
            role: "assistant".to_string(),
            content: vec![ContentPart::ToolCall {
                name: "echo_tool".to_string(),
                args: json!({ "input": "hi" }),
                call_id: Some("echo_call".into()),
            }],
            ..Default::default()
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn transient_inline_data_keeps_media_the_model_generated() {
        let generated = ContentPart::InlineData {
            mime_type: "image/png".to_string(),
            data: anda_core::ByteBufB64(b"generated image".to_vec()),
        };
        let encoded = anda_core::ByteBufB64(b"generated image".to_vec()).to_base64();
        let completer = ScriptedCompleter::new("scripted")
            .push_output(AgentOutput {
                content: "here it is".to_string(),
                chat_history: vec![
                    text_message("user", "draw a cat"),
                    Message {
                        role: "assistant".to_string(),
                        content: vec!["here it is".to_string().into(), generated.clone()],
                        ..Default::default()
                    },
                ],
                raw_history: vec![
                    json!({"role": "user", "parts": [{"text": "draw a cat"}]}),
                    json!({"role": "model", "parts": [
                        {"text": "here it is"},
                        {"inlineData": {"mimeType": "image/png", "data": encoded}, "thoughtSignature": "sig"}
                    ]}),
                ],
                ..Default::default()
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer))
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "draw a cat".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.set_transient_inline_data(true);

        // The generated image is the model's answer, not an attachment the caller sent.
        let output = runner.next().await.unwrap().unwrap();
        assert!(runner.is_idle());
        assert_eq!(output.chat_history[1].content[1], generated);
        let raw = serde_json::to_string(&runner.req().raw_history).unwrap();
        assert!(raw.contains(&encoded), "{raw}");
        assert!(raw.contains("thoughtSignature"), "{raw}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn discarding_a_failed_request_prunes_its_transient_inline_data() {
        let encoded = anda_core::ByteBufB64(b"discarded image bytes".to_vec()).to_base64();
        let completer = ScriptedCompleter::new("scripted")
            .push_output(AgentOutput {
                raw_history: vec![json!({"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}}
                ]})],
                tool_calls: vec![echo_call()],
                ..Default::default()
            })
            .push_error("model error")
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(image_request(b"discarded image bytes"), Vec::new())
            .unbound();
        runner.set_transient_inline_data(true);

        runner.next().await.unwrap().unwrap();
        // The tool round's request fails, and the host drops it.
        assert!(runner.next().await.is_err());
        runner.discard_in_flight_request();
        assert!(runner.is_idle());

        // The failed task is over, so the next one must not replay its bytes.
        runner.follow_up("next".to_string());
        runner.next().await.unwrap().unwrap();
        let requests = completer.requests();
        let next = serde_json::to_string(&requests.last().unwrap().raw_history).unwrap();
        assert!(!next.contains(&encoded), "{next}");
        assert!(next.contains("[inline image/png data omitted]"), "{next}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_tool_joins_the_request_after_the_raw_history_it_missed() {
        let raw = |provider: &str| AgentOutput {
            raw_history: vec![json!({"provider": provider})],
            ..Default::default()
        };
        let first = ScriptedCompleter::new("provider_a")
            .push_output(raw("provider_a"))
            .push_output(raw("provider_a"))
            .push_output(raw("provider_a"))
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(first.clone()))
            .mock_ctx();
        let tool = |name: &str| FunctionDefinition {
            name: name.to_string(),
            ..Default::default()
        };
        let mut runner = ctx
            .clone()
            .completion_iter(
                CompletionRequest {
                    prompt: "hi".to_string(),
                    tools: vec![tool("shell")],
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.next().await.unwrap().unwrap();

        runner.add_tools(vec![tool("image_reader")]);
        runner.follow_up("look".to_string());
        runner.next().await.unwrap().unwrap();
        runner.follow_up("again".to_string());
        runner.next().await.unwrap().unwrap();

        let additions: Vec<Vec<String>> = first
            .requests()
            .into_iter()
            .map(|req| req.tool_additions)
            .collect();
        assert_eq!(
            additions,
            vec![vec![], vec!["image_reader".to_string()], vec![]]
        );

        // A model switch replays the neutral history, so every tool is offered from the start.
        let second = ScriptedCompleter::new("provider_b").into_arc();
        ctx.models.set_model(Model::with_completer(second.clone()));
        runner.add_tools(vec![tool("lookup")]);
        runner.follow_up("switch".to_string());
        runner.next().await.unwrap().unwrap();
        assert!(second.requests()[0].tool_additions.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stopping_a_tool_round_after_a_model_switch_answers_its_calls_in_the_replay() {
        let first = ScriptedCompleter::new("provider_a")
            .push_output(AgentOutput {
                chat_history: vec![echo_call_message()],
                raw_history: vec![json!({"provider": "provider_a"})],
                tool_calls: vec![echo_call()],
                ..Default::default()
            })
            .into_arc();
        let second = ScriptedCompleter::new("provider_b")
            .push_error("model error")
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(first))
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .clone()
            .completion_iter(
                CompletionRequest {
                    prompt: "call tool".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.next().await.unwrap().unwrap();

        // The model switches before the tool outputs are sent, so the request replays the
        // neutral history, and that request fails.
        ctx.models.set_model(Model::with_completer(second.clone()));
        assert!(runner.next().await.is_err());
        runner.stop_current_task(AgentOutput::default());

        runner.follow_up("next".to_string());
        assert_eq!(runner.next().await.unwrap().unwrap().content, "next");
        let requests = second.requests();
        let replay = &requests.last().unwrap().chat_history;
        assert!(
            CompletionRunner::unanswered_tool_calls(replay).is_empty(),
            "{replay:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn implicit_context_does_not_split_tool_calls_from_their_outputs() {
        let completer = ScriptedCompleter::new("scripted")
            .push_output(AgentOutput {
                tool_calls: vec![echo_call()],
                ..Default::default()
            })
            .push_error("summary failed")
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(EchoTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "call tool".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        runner.next().await.unwrap().unwrap();
        runner.implicit_context(text_message("user", "implicit context"));
        // The failed summary leaves the executed outputs as the next request.
        assert!(runner.handoff(None).await.is_err());

        let has_implicit_context = |req: &CompletionRequest| {
            req.chat_history
                .iter()
                .any(|message| message.text().as_deref() == Some("implicit context"))
        };
        // A user message between the calls and their outputs is rejected by providers.
        runner.next().await.unwrap().unwrap();
        let requests = completer.requests();
        let tool_turn = requests.last().unwrap();
        assert_eq!(tool_turn.role.as_deref(), Some("tool"));
        assert!(!has_implicit_context(tool_turn));

        // It rides with the next user turn instead.
        runner.follow_up("next".to_string());
        runner.next().await.unwrap().unwrap();
        assert!(has_implicit_context(completer.requests().last().unwrap()));
    }

    struct HugeOutputTool;

    impl Tool<BaseCtx> for HugeOutputTool {
        type Args = Json;
        type Output = Json;

        fn name(&self) -> String {
            "huge_tool".to_string()
        }

        fn description(&self) -> String {
            "Returns a large text output".to_string()
        }

        fn definition(&self) -> FunctionDefinition {
            FunctionDefinition {
                name: self.name(),
                description: self.description(),
                parameters: json!({"type": "object", "properties": {}}),
                strict: None,
            }
        }

        async fn call(
            &self,
            _ctx: BaseCtx,
            _args: Self::Args,
            _resources: Vec<Resource>,
        ) -> Result<ToolOutput<Self::Output>, BoxError> {
            let body = format!("HEAD_MARKER\n{}\nTAIL_MARKER", "payload-line\n".repeat(300));
            Ok(ToolOutput::new(json!({ "data": body })))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_tool_output_guard_truncates_model_view_while_keeping_host_output_intact() {
        let completer = ScriptedCompleter::new("guard_test")
            .push_output(AgentOutput {
                tool_calls: vec![ToolCall {
                    name: "huge_tool".to_string(),
                    args: json!({}),
                    call_id: Some("c1".to_string()),
                    ..Default::default()
                }],
                ..Default::default()
            })
            .push_output(AgentOutput {
                content: "done".to_string(),
                ..Default::default()
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(HugeOutputTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "run huge tool".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .with_max_tool_output_bytes(Some(512));

        runner.next().await.unwrap().unwrap();
        let final_out = runner.next().await.unwrap().unwrap();

        // Host tool call record keeps the full unclipped output.
        let host_data = final_out.tool_calls[0].result.as_ref().unwrap().output["data"]
            .as_str()
            .unwrap();
        assert!(host_data.len() > 3000);

        // Model request received a bounded head+tail preview within the 512-byte guard.
        let requests = completer.requests();
        let second_req = &requests[1];
        let Some(ContentPart::ToolOutput { output, .. }) = second_req.content.first() else {
            panic!("expected tool output part");
        };
        let model_text = output.as_str().unwrap();
        assert!(model_text.len() <= 512);
        assert!(model_text.contains("HEAD_MARKER"));
        assert!(model_text.contains("TAIL_MARKER"));
        assert!(model_text.contains("runner guard"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn runner_stale_tool_output_pruning_folds_old_raw_history_entries() {
        let big = "old-tool-line\n".repeat(400);
        let completer = ScriptedCompleter::new("prune_test")
            .push_output(AgentOutput {
                raw_history: vec![
                    json!({"role": "tool", "tool_call_id": "old_1", "content": big}),
                    json!({"role": "tool", "tool_call_id": "recent_2", "content": big}),
                ],
                content: "step1".to_string(),
                usage: Usage {
                    input_tokens: 60_000,
                    ..Default::default()
                },
                ..Default::default()
            })
            .push_output(AgentOutput {
                content: "step2".to_string(),
                ..Default::default()
            })
            .into_arc();
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .mock_ctx();
        let mut runner = ctx
            .clone()
            .completion_iter(
                CompletionRequest {
                    prompt: "first".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound()
            .with_stale_tool_output_pruning(Some(super::StaleToolOutputPruning {
                keep_recent_tool_outputs: 1,
                min_output_bytes: 1024,
                trigger_percent: 40,
            }));

        runner.next().await.unwrap().unwrap();
        runner.follow_up("second".to_string());
        runner.next().await.unwrap().unwrap();

        let requests = completer.requests();
        assert_eq!(requests.len(), 2);
        let raw = &requests[1].raw_history;
        assert!(
            raw[0]["content"]
                .as_str()
                .unwrap()
                .contains("earlier tool output omitted")
        );
        assert_eq!(raw[1]["content"], json!(big));

        // The driver appends neutral messages (including pending tool replies) after raw history.
        let mut runner_mixed = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "mixed".to_string(),
                    chat_history: vec![Message {
                        role: "tool".to_string(),
                        content: vec![ContentPart::ToolOutput {
                            name: "read_file".to_string(),
                            output: Json::String(big.clone()),
                            is_error: None,
                            call_id: Some("recent".to_string()),
                            remote_id: None,
                        }],
                        ..Default::default()
                    }],
                    raw_history: vec![
                        json!({"role": "tool", "tool_call_id": "raw_old", "content": big}),
                    ],
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();
        let folded = runner_mixed.prune_stale_tool_outputs(1, 1024);
        assert_eq!(folded, 1);
        assert!(matches!(
            &runner_mixed.req.chat_history[0].content[0],
            ContentPart::ToolOutput {
                output: Json::String(s),
                ..
            } if s == &big
        ));
        assert!(
            runner_mixed.req.raw_history[0]["content"]
                .as_str()
                .unwrap()
                .contains("earlier tool output omitted")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_media_window_evicts_in_strides_preserving_prefix() {
        struct ImageObserveTool;
        impl Tool<BaseCtx> for ImageObserveTool {
            type Args = Json;
            type Output = Json;

            fn name(&self) -> String {
                "observe_frame".to_string()
            }
            fn description(&self) -> String {
                "Returns a synthetic frame".to_string()
            }
            fn definition(&self) -> FunctionDefinition {
                FunctionDefinition {
                    name: self.name(),
                    description: self.description(),
                    parameters: json!({"type": "object", "properties": {"step": {"type": "integer"}}}),
                    strict: None,
                }
            }
            async fn call(
                &self,
                _ctx: BaseCtx,
                args: Self::Args,
                _resources: Vec<Resource>,
            ) -> Result<ToolOutput<Self::Output>, BoxError> {
                let step = args["step"].as_u64().unwrap_or(0);
                Ok(ToolOutput {
                    output: json!({"step": step}),
                    model_output: Some(anda_core::ToolPresentation {
                        text: format!("frame {step}"),
                        media: vec![anda_core::ToolMedia {
                            mime_type: "image/webp".into(),
                            data: anda_core::ByteBufB64::from(vec![step as u8; 8]),
                        }],
                    }),
                    ..Default::default()
                })
            }
        }

        // Accumulate provider raw_history the way an Anthropic/OpenAI adapter does:
        // each turn echoes prior raw_history plus the incoming tool_output's inline image.
        struct RecordingMediaCompleter {
            seen_requests: Mutex<Vec<CompletionRequest>>,
            step: std::sync::atomic::AtomicUsize,
        }
        impl CompletionFeaturesDyn for RecordingMediaCompleter {
            fn model_name(&self) -> String {
                "media_stride_model".into()
            }
            fn completion(
                &self,
                req: CompletionRequest,
            ) -> anda_core::BoxPinFut<Result<AgentOutput, BoxError>> {
                let turn = self.step.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                self.seen_requests.lock().unwrap().push(req.clone());
                let mut raw_history = Vec::new();
                for part in &req.content {
                    if let ContentPart::ToolOutput {
                        output, call_id, ..
                    } = part
                        && let Some(view) = anda_core::ToolPresentation::from_output(output)
                    {
                        let mut blocks = vec![json!({"type": "text", "text": view.text})];
                        for media in view.media {
                            blocks.push(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media.mime_type,
                                    "data": format!("frame_turn_{turn}")
                                }
                            }));
                        }
                        raw_history.push(json!({
                            "role": "user",
                            "content": [{
                                "type": "tool_result",
                                "tool_use_id": call_id.clone().unwrap_or_default(),
                                "content": blocks
                            }]
                        }));
                    }
                }
                let out = if turn <= 10 {
                    AgentOutput {
                        raw_history,
                        tool_calls: vec![ToolCall {
                            name: "observe_frame".into(),
                            args: json!({"step": turn}),
                            call_id: Some(format!("call_{turn}")),
                            result: None,
                            remote_id: None,
                        }],
                        ..Default::default()
                    }
                } else {
                    AgentOutput {
                        raw_history,
                        content: "done".into(),
                        ..Default::default()
                    }
                };
                Box::pin(async move { Ok(out) })
            }
        }

        let completer = Arc::new(RecordingMediaCompleter {
            seen_requests: Mutex::new(Vec::new()),
            step: std::sync::atomic::AtomicUsize::new(0),
        });
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer.clone()))
            .register_tool(Arc::new(ImageObserveTool))
            .unwrap()
            .mock_ctx();
        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "watch screen".into(),
                    tools: vec![ImageObserveTool.definition()],
                    ..Default::default()
                },
                Vec::new(),
            )
            .with_tool_media_window(Some(super::ToolMediaWindow {
                keep_recent: 2,
                evict_stride: 4,
            }));

        while runner.next().await.unwrap().is_some() {}

        let requests = completer.seen_requests.lock().unwrap();
        assert_eq!(requests.len(), 11);
        let live_counts: Vec<usize> = requests
            .iter()
            .map(|r| {
                crate::model::raw::count_inline_media(&r.raw_history)
                    + super::count_content_parts_inline_media(&r.content)
            })
            .collect();
        // Six frames fit. Adding the seventh evicts four, leaving three.
        assert_eq!(live_counts, vec![0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6]);
        for i in 3..=6 {
            assert_eq!(requests[i].raw_history[0], requests[2].raw_history[0]);
        }
        for i in 8..=10 {
            assert_eq!(requests[i].raw_history[..6], requests[7].raw_history[..6]);
        }
    }

    #[tokio::test]
    async fn tool_media_window_bounds_handoff_without_changing_the_saved_history() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(Arc::new(RecordingCompleter {
                name: "recording".into(),
                requests: requests.clone(),
            })))
            .mock_ctx();
        let frame = ContentPart::InlineData {
            mime_type: "image/png".into(),
            data: anda_core::ByteBufB64::from(vec![1, 2, 3]),
        };
        let original = Message {
            role: "user".into(),
            content: vec![
                "caption".to_string().into(),
                frame.clone(),
                frame.clone(),
                frame.clone(),
                frame.clone(),
                frame.clone(),
            ],
            ..Default::default()
        };
        let window = super::ToolMediaWindow {
            keep_recent: 0,
            evict_stride: 2,
        };
        let mut runner = ctx
            .completion_iter(CompletionRequest::default(), vec![])
            .with_tool_media_window(Some(window));
        runner.append_chat_history(vec![original.clone()]);
        runner
            .req
            .raw_history
            .push(json!({"role":"user", "content":[]}));
        let (next, saved) = runner.handoff(None).await.unwrap();
        assert_eq!(next.tool_media_window(), Some(window));
        assert_eq!(saved.chat_history[0], original);
        let requests = requests.lock().unwrap();
        let content = &requests[0].chat_history[0].content;
        assert_eq!(super::count_content_parts_inline_media(content), 1);
        assert_eq!(content[0], original.content[0]);
        assert!(matches!(&content[1], ContentPart::Text { text } if text.contains("omitted")));
        assert_eq!(content[5], frame);
    }

    #[tokio::test]
    async fn runner_text_observer_is_single_use_excludes_tools_and_compaction_and_drops_on_idle() {
        struct ObservingCompleter {
            outputs: Mutex<std::collections::VecDeque<AgentOutput>>,
        }

        impl CompletionFeaturesDyn for ObservingCompleter {
            fn model_name(&self) -> String {
                "observing".to_string()
            }

            fn completion(
                &self,
                _req: CompletionRequest,
            ) -> anda_core::BoxPinFut<Result<AgentOutput, BoxError>> {
                let output = self
                    .outputs
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("scripted output should exist");
                Box::pin(async move {
                    crate::model::observe_completion_text(crate::model::CompletionText::Start);
                    crate::model::observe_completion_text(crate::model::CompletionText::Delta(""));
                    crate::model::observe_completion_text(crate::model::CompletionText::Delta(
                        &output.content,
                    ));
                    Ok(output)
                })
            }
        }

        struct ProbingTool;

        impl Tool<BaseCtx> for ProbingTool {
            type Args = Json;
            type Output = Json;

            fn name(&self) -> String {
                "probing_tool".to_string()
            }

            fn description(&self) -> String {
                "Emits text observation during tool execution".to_string()
            }

            fn definition(&self) -> FunctionDefinition {
                FunctionDefinition {
                    name: self.name(),
                    description: self.description(),
                    parameters: json!({"type": "object", "properties": {}}),
                    strict: None,
                }
            }

            async fn call(
                &self,
                _ctx: BaseCtx,
                _args: Self::Args,
                _resources: Vec<Resource>,
            ) -> Result<ToolOutput<Self::Output>, BoxError> {
                crate::model::observe_completion_text(crate::model::CompletionText::Delta(
                    "from_tool",
                ));
                Ok(ToolOutput::new(json!({ "ok": true })))
            }
        }

        let completer = Arc::new(ObservingCompleter {
            outputs: Mutex::new(std::collections::VecDeque::from([
                AgentOutput {
                    content: "step1".to_string(),
                    tool_calls: vec![ToolCall {
                        name: "probing_tool".to_string(),
                        args: json!({}),
                        call_id: Some("call_1".to_string()),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                AgentOutput {
                    content: "step2".to_string(),
                    ..Default::default()
                },
                AgentOutput {
                    content: "step3".to_string(),
                    ..Default::default()
                },
                AgentOutput {
                    content: "step4".to_string(),
                    ..Default::default()
                },
                AgentOutput {
                    content: "summary".to_string(),
                    ..Default::default()
                },
            ])),
        });

        let ctx = EngineBuilder::new()
            .with_model(Model::with_completer(completer))
            .register_tool(Arc::new(ProbingTool))
            .unwrap()
            .mock_ctx();

        let mut runner = ctx
            .completion_iter(
                CompletionRequest {
                    prompt: "start".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .unbound();

        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let make_observer = |seen: &Arc<Mutex<Vec<String>>>| -> crate::model::TextObserver {
            let seen = seen.clone();
            Arc::new(move |event| match event {
                crate::model::CompletionText::Start => {
                    seen.lock().unwrap().push("start".to_string())
                }
                crate::model::CompletionText::Delta(s) => {
                    seen.lock().unwrap().push(format!("delta:{s}"))
                }
                crate::model::CompletionText::Suppress => {
                    seen.lock().unwrap().push("suppress".to_string())
                }
            })
        };

        // Step 1 observes foreground inference once.
        runner.set_text_observer(Some(make_observer(&seen)));
        let step1 = runner.next().await.unwrap().unwrap();
        assert_eq!(step1.content, "step1");
        assert_eq!(*seen.lock().unwrap(), vec!["start", "delta:step1"]);

        // Step 2 runs the pending tool before inference; tool execution must not trigger the observer.
        seen.lock().unwrap().clear();
        runner.set_text_observer(Some(make_observer(&seen)));
        let step2 = runner.next().await.unwrap().unwrap();
        assert_eq!(step2.content, "step2");
        assert_eq!(*seen.lock().unwrap(), vec!["start", "delta:step2"]);

        // Step 3 without re-installing an observer receives no events (single-use).
        seen.lock().unwrap().clear();
        runner.follow_up("third".to_string());
        let step3 = runner.next().await.unwrap().unwrap();
        assert_eq!(step3.content, "step3");
        assert!(seen.lock().unwrap().is_empty());

        // An idle `next()` consumes and drops the observer immediately instead of leaking it to a later turn.
        let idle_guard = Arc::new(());
        let idle_guard_clone = idle_guard.clone();
        let leaked = Arc::new(Mutex::new(false));
        let leaked_clone = leaked.clone();
        runner.set_text_observer(Some(Arc::new(move |_| {
            let _keep = &idle_guard_clone;
            *leaked_clone.lock().unwrap() = true;
        })));
        assert!(runner.next().await.unwrap().is_none());
        assert_eq!(Arc::strong_count(&idle_guard), 1);

        runner.follow_up("fourth".to_string());
        let step4 = runner.next().await.unwrap().unwrap();
        assert_eq!(step4.content, "step4");
        assert!(!*leaked.lock().unwrap());

        // Compaction via `handoff` never invokes a pending observer and drops it on finalization.
        let handoff_guard = Arc::new(());
        let handoff_guard_clone = handoff_guard.clone();
        let handoff_seen = Arc::new(Mutex::new(false));
        let handoff_seen_clone = handoff_seen.clone();
        runner.set_text_observer(Some(Arc::new(move |_| {
            let _keep = &handoff_guard_clone;
            *handoff_seen_clone.lock().unwrap() = true;
        })));
        let (_replacement, summary) = runner.handoff(None).await.unwrap();
        assert_eq!(summary.content, "summary");
        assert!(!*handoff_seen.lock().unwrap());
        assert_eq!(Arc::strong_count(&handoff_guard), 1);
    }
}
