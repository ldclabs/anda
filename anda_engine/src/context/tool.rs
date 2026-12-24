//! Built-in callable discovery tools.
//!
//! The search and select helpers keep large tool schemas out of the prompt
//! until the model asks for them. They are registered as lightweight agents
//! whose outputs carry the matching [`FunctionDefinition`] values.

use anda_core::{
    Agent, AgentContext, AgentOutput, BoxError, CompletionFeatures, CompletionRequest,
    FunctionDefinition, Json, Resource, ToolCall, ToolGroup, ToolOutput, Usage,
};
use anda_db_tfs::{TokenizerChain, collect_tokens, jieba_tokenizer};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

use crate::context::{AgentCtx, strip_routing_prefix};

/// Built-in name for keyword search across available callables.
pub const TOOLS_SEARCH_NAME: &str = "tools_search";
/// Built-in name for selecting callables by exact name.
pub const TOOLS_SELECT_NAME: &str = "tools_select";
/// Built-in name for listing capability groups (the group directory).
pub const TOOLS_GROUPS_NAME: &str = "tools_groups";
/// Built-in proxy callable for invoking discovered callables without mutating
/// [`CompletionRequest::tools`].
pub const TOOLS_CALL_NAME: &str = "tools_call";

/// Always-registered built-in callable names that tools and dynamic providers may not shadow.
pub(crate) const RESERVED_BUILTIN_NAMES: &[&str] = &[
    TOOLS_GROUPS_NAME,
    TOOLS_SEARCH_NAME,
    TOOLS_SELECT_NAME,
    TOOLS_CALL_NAME,
    crate::subagent::SubAgentManager::NAME,
];

/// Returns whether `name` collides with an always-registered built-in callable.
pub(crate) fn is_reserved_builtin_name(name: &str) -> bool {
    RESERVED_BUILTIN_NAMES
        .iter()
        .any(|reserved| name.eq_ignore_ascii_case(reserved))
}

pub(super) fn observes_discovery(name: &str) -> bool {
    name.eq_ignore_ascii_case(TOOLS_SELECT_NAME) || name.eq_ignore_ascii_case(TOOLS_SEARCH_NAME)
}

/// Arguments for [`ToolsSearch`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToolsSearchArgs {
    /// Search terms, or `*` to enumerate every available callable name.
    pub query: String,
    /// Maximum number of results to return. Defaults to `10` (or `64` for `*`).
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub limit: usize,
    /// Zero-based pagination offset into matching results. Defaults to `0`.
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub offset: usize,
}

/// Output returned by callable discovery tools.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToolsOutput {
    /// Matching callable definitions returned as tool-output context.
    ///
    /// These definitions are not dynamically inserted into [`CompletionRequest::tools`].
    pub tools: Vec<FunctionDefinition>,
    /// Capability groups that the returned tools belong to.
    ///
    /// Each group bundles related tools from a single source (for example one
    /// MCP server) and carries the bundle's purpose and usage instructions plus
    /// the full list of sibling member names, so the model can understand how
    /// the tools combine and select additional members it still needs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<ToolGroup>,
    /// Total number of callables to the current model turn.
    #[serde(default)]
    pub total_tools: usize,
}

/// Upper bound on the definitions taken from a *single* discovery-tool output.
///
/// Successive rounds are additionally bounded to 128 definitions and 256 KiB
/// of complete schemas. No schema is weakened to fit the budget.
const MAX_DISCOVERED_REQUEST_TOOLS: usize = 16;
const MAX_ACCUMULATED_TOOLS: usize = 128;
const MAX_DISCOVERY_BYTES: usize = 256 * 1024;

// Keep complete schemas or omit them; never silently weaken their constraints.
fn bounded_discovery(mut output: ToolsOutput) -> ToolsOutput {
    let mut used = 128usize;
    output.tools.retain(|tool| {
        let bytes = serde_json::to_vec(tool).map_or(usize::MAX, |v| v.len().saturating_add(1));
        if bytes > MAX_DISCOVERY_BYTES.saturating_sub(used) {
            false
        } else {
            used += bytes;
            true
        }
    });
    output.groups.retain(|group| {
        let bytes = serde_json::to_vec(group).map_or(usize::MAX, |v| v.len().saturating_add(1));
        if bytes > MAX_DISCOVERY_BYTES.saturating_sub(used) {
            false
        } else {
            used += bytes;
            true
        }
    });
    output
}

/// Whether a discovery result only names a callable, without its parameter schema.
fn is_directory_entry(definition: &FunctionDefinition) -> bool {
    definition.strict.is_none()
        && definition
            .parameters
            .as_object()
            .is_some_and(|parameters| parameters.is_empty())
}

fn directory_entry(definition: &FunctionDefinition) -> FunctionDefinition {
    FunctionDefinition {
        name: definition.name.clone(),
        description: concise_directory_description(&definition.description),
        parameters: json!({}),
        strict: None,
    }
}

/// Encodes the public schema, proxy hints, and optional language hints under one byte budget.
fn discovery_view(
    ctx: &AgentCtx,
    selected: &ToolsOutput,
    is_select: bool,
) -> Result<Json, BoxError> {
    let mut output = serde_json::to_value(selected)?;
    let mut remaining = MAX_DISCOVERY_BYTES.saturating_sub(serde_json::to_vec(&output)?.len() + 32);
    if let Some(dispatch) = ctx.base.get_state::<super::CallableDispatch>()
        && dispatch.should_hint_proxy(&ctx.base)
    {
        let via_proxy: Vec<&str> = selected
            .tools
            .iter()
            .filter(|def| {
                (is_select || !is_directory_entry(def))
                    && dispatch.proxy_target(&ctx.base, &def.name)
            })
            .map(|def| def.name.as_str())
            .collect();
        if !via_proxy.is_empty() {
            let value = json!(via_proxy);
            let bytes = serde_json::to_vec(&value)?.len() + 24;
            if bytes <= remaining {
                output["call_via_tools_call"] = value;
                remaining = remaining.saturating_sub(bytes);
            }
        }
    }
    if let Some(catalog) = ctx.base.get_state::<super::RequestToolCatalog>() {
        let mut interfaces = serde_json::Map::new();
        for def in &selected.tools {
            if def.parameters.as_object().is_some_and(|p| p.is_empty()) {
                continue;
            }
            if let Some(hint) = catalog.0.interface(&ctx.base, def) {
                let bytes = serde_json::to_vec(&hint)?.len() + def.name.len() + 5;
                if bytes <= remaining {
                    interfaces.insert(def.name.clone(), hint.into());
                    remaining -= bytes;
                }
            }
        }
        if !interfaces.is_empty() {
            output["python_interfaces"] = interfaces.into();
        }
    }
    Ok(output)
}

/// Strategy governing how newly discovered tools are surfaced to subsequent model turns.
#[derive(Debug)]
pub(super) enum DiscoveryMode {
    /// Model activates mid-conversation `tool_additions` natively without breaking prefix cache.
    NativeAdditions,
    /// Undeclared targets the next turn can execute through the proxy.
    ProxyActive(BTreeSet<String>),
    /// Legacy probe mode (no native additions, no active proxy).
    LegacyProbe,
}

/// Runner-side state and policy for tool discovery.
///
/// Owns everything the completion runner must otherwise know about the
/// discovery agents: which tool names perform discovery, the shape of their
/// output, when discovered definitions get merged into later request tool
/// lists, and how discovery output is compacted once merged. The runner holds
/// one of these and delegates, so the discovery vocabulary lives entirely in
/// this module.
///
/// The merge policy is `Some(true)` to force request-side merging,
/// `Some(false)` to keep schemas only in discovery-tool output context, and
/// `None` to choose automatically: use native `tool_additions` when supported
/// (the first native discovery then fixes the policy at `Some(true)`, so the
/// activated tools stay declared after a switch to another model or effort),
/// keep `req.tools` static with `tools_call` when the proxy is active (repeat
/// selections only get a reminder note and never enable merging), or probe via
/// repeated `tools_select` otherwise.
#[derive(Debug, Clone, Default)]
pub struct DiscoveredTools {
    definitions: BTreeMap<String, FunctionDefinition>,
    known_names: BTreeSet<String>,
    scoped_revisions: BTreeMap<String, Option<String>>,
    selection_counts: BTreeMap<String, usize>,
    merge: Option<bool>,
}

impl DiscoveredTools {
    /// Returns the current merge policy.
    pub fn merge_policy(&self) -> Option<bool> {
        self.merge
    }

    /// Sets the merge policy (see the type docs for the three states).
    pub fn set_merge_policy(&mut self, merge: Option<bool>) {
        self.merge = merge;
    }

    /// Whether request-side merging is active for a model with `native_tool_additions`.
    pub(super) fn effective_merge(&self, native_tool_additions: bool) -> bool {
        self.merge.unwrap_or(native_tool_additions)
    }

    /// Whether the lowercased name was legitimately discovered this round.
    pub fn contains(&self, lowercase_name: &str) -> bool {
        self.known_names.contains(lowercase_name)
    }

    /// Forgets accumulated definitions and probe counts, keeping the policy.
    pub fn reset_definitions(&mut self) {
        self.definitions.clear();
        self.known_names.clear();
        self.scoped_revisions.clear();
        self.selection_counts.clear();
    }

    /// Resets per-tool repeated-selection counts after a context handoff.
    ///
    /// Prior discovery outputs were folded into the handoff summary, so a model
    /// legitimately re-selecting a tool in the fresh window should not be
    /// penalized as a repeat loop.
    pub(super) fn reset_selection_counts(&mut self) {
        self.selection_counts.clear();
    }

    /// Records definitions returned by a discovery tool's output.
    ///
    /// Non-discovery tools and outputs that do not parse as [`ToolsOutput`]
    /// are ignored. In probe mode (`None`), a repeated `tools_select` of the
    /// same name flips the policy to `Some(true)`.
    pub fn observe_output(&mut self, tool_name: &str, output: &Json) {
        if observes_discovery(tool_name)
            && let Ok(tools) = ToolsOutput::deserialize(output)
        {
            self.observe_scoped(
                tool_name,
                tools,
                &BTreeMap::new(),
                DiscoveryMode::LegacyProbe,
            );
        }
    }

    pub(super) fn observe_scoped(
        &mut self,
        tool_name: &str,
        tools_output: ToolsOutput,
        scoped_revisions: &BTreeMap<String, Option<String>>,
        mode: DiscoveryMode,
    ) -> Vec<String> {
        let is_select = tool_name.eq_ignore_ascii_case(TOOLS_SELECT_NAME);
        let mut added = 0;
        let mut seen = BTreeSet::new();
        let mut repeated_proxy = Vec::new();
        let mut current_size = self.definitions.values().fold(0usize, |size, definition| {
            size.saturating_add(serde_json::to_vec(definition).map_or(usize::MAX, |v| v.len()))
        });
        for definition in tools_output.tools {
            // Search returns directory entries without parameter schemas. They are no use in a
            // request tool list, and calling one takes `tools_select` first.
            if definition.name.trim().is_empty()
                || (tool_name.eq_ignore_ascii_case(TOOLS_SEARCH_NAME)
                    && is_directory_entry(&definition))
            {
                continue;
            }

            let key = definition.name.to_ascii_lowercase();
            if !seen.insert(key.clone()) {
                continue;
            }
            // The model saw this schema in the discovery output, so it stays callable even
            // when the accumulated request-merge budget below cannot retain it.
            self.known_names.insert(key.clone());
            if let Some(revision) = scoped_revisions.get(&key) {
                self.scoped_revisions.insert(key.clone(), revision.clone());
            } else {
                self.scoped_revisions.remove(&key);
            }
            // Natively activated tools stay declared even if a later turn runs on a model or
            // effort without native activation: their discovery output is compacted once merged.
            if matches!(mode, DiscoveryMode::NativeAdditions) && self.merge.is_none() {
                self.merge = Some(true);
            }
            if is_select {
                match &mode {
                    DiscoveryMode::LegacyProbe if self.merge.is_none() => {
                        let count = self
                            .selection_counts
                            .entry(key.clone())
                            .and_modify(|count| *count += 1)
                            .or_insert(1);
                        if *count >= 2 {
                            self.merge = Some(true);
                        }
                    }
                    // The proxy keeps `req.tools` (and the cached prompt prefix) fixed, so a
                    // repeat selection only earns a reminder and never flips the merge policy.
                    // Counts accumulate over the session and include `query` results, so they
                    // would otherwise merge every discovered schema in a long session.
                    DiscoveryMode::ProxyActive(proxy_targets)
                        if self.merge != Some(true)
                            && proxy_targets.contains(definition.name.as_str()) =>
                    {
                        let count = self
                            .selection_counts
                            .entry(key.clone())
                            .and_modify(|count| *count += 1)
                            .or_insert(1);
                        if *count >= 2 {
                            repeated_proxy.push(definition.name.clone());
                        }
                    }
                    _ => {}
                }
            }
            let old_size = self.definitions.get(&key).map_or(0, |definition| {
                serde_json::to_vec(definition).map_or(usize::MAX, |v| v.len())
            });
            let new_size = serde_json::to_vec(&definition).map_or(usize::MAX, |v| v.len());
            if (!self.definitions.contains_key(&key)
                && self.definitions.len() >= MAX_ACCUMULATED_TOOLS)
                || current_size
                    .saturating_sub(old_size)
                    .saturating_add(new_size)
                    > MAX_DISCOVERY_BYTES
            {
                continue;
            }
            if self.definitions.contains_key(&key) || added < MAX_DISCOVERED_REQUEST_TOOLS {
                let is_new = self.definitions.insert(key, definition).is_none();
                current_size = current_size
                    .saturating_sub(old_size)
                    .saturating_add(new_size);
                if is_new {
                    added += 1;
                }
            }
        }
        repeated_proxy
    }

    pub(super) fn refresh_scoped(&mut self, ctx: &super::BaseCtx) {
        if self.scoped_revisions.is_empty() {
            return;
        }
        let catalog = ctx.get_state::<super::RequestToolCatalog>();
        let provider = catalog.as_ref().and_then(|c| c.0.provider(ctx));
        self.scoped_revisions.retain(|name, revision| {
            if let Some(catalog) = &catalog
                && catalog.0.revision(ctx, name) == *revision
                && provider
                    .as_ref()
                    .is_some_and(|p| p.contains_lowercase(name))
            {
                return true;
            }
            self.known_names.remove(name);
            self.definitions.remove(name);
            self.selection_counts.remove(name);
            false
        });
    }

    /// Adds discovered definitions to the request tool list when merging is on.
    pub fn merge_into_request(&self, req: &mut CompletionRequest) {
        self.merge_into_request_with(req, false);
    }

    pub(super) fn merge_into_request_with(
        &self,
        req: &mut CompletionRequest,
        native_tool_additions: bool,
    ) -> bool {
        if !self.effective_merge(native_tool_additions) || self.definitions.is_empty() {
            return false;
        }

        let original_len = req.tools.len();
        let mut seen: BTreeSet<String> = req
            .tools
            .iter()
            .map(|tool| tool.name.to_ascii_lowercase())
            .collect();
        for (name, definition) in &self.definitions {
            if seen.insert(name.clone()) {
                req.tools.push(definition.clone());
            }
        }
        req.tools.len() != original_len
    }

    /// Compacts a discovery tool output in place once discovered definitions
    /// are merged into the request tools, so full schemas are not duplicated
    /// in the conversation context. Non-discovery outputs are left untouched.
    pub fn compact_output_for_context(&self, tool_name: &str, output: &mut Json) {
        self.compact_output_for_request_with(tool_name, output, &[], false);
    }

    #[cfg(test)]
    pub(crate) fn compact_output_for_request(
        &self,
        tool_name: &str,
        output: &mut Json,
        request_tools: &[FunctionDefinition],
    ) {
        self.compact_output_for_request_with(tool_name, output, request_tools, false);
    }

    pub(crate) fn compact_output_for_request_with(
        &self,
        tool_name: &str,
        output: &mut Json,
        request_tools: &[FunctionDefinition],
        native_tool_additions: bool,
    ) {
        if !self.effective_merge(native_tool_additions) {
            return;
        }

        let keep_description = if tool_name.eq_ignore_ascii_case(TOOLS_SEARCH_NAME) {
            true
        } else if tool_name.eq_ignore_ascii_case(TOOLS_SELECT_NAME) {
            false
        } else {
            return;
        };

        let Ok(tools_output) = ToolsOutput::deserialize(&*output) else {
            return;
        };

        let tools = tools_output
            .tools
            .into_iter()
            .map(|definition| {
                let effective = request_tools
                    .iter()
                    .find(|tool| tool.name.eq_ignore_ascii_case(&definition.name))
                    .or_else(|| self.definitions.get(&definition.name.to_ascii_lowercase()));
                if !effective.is_some_and(|tool| {
                    tool.parameters == definition.parameters && tool.strict == definition.strict
                }) {
                    return json!(definition);
                }
                if keep_description {
                    json!({
                        "name": definition.name,
                        "description": definition.description,
                    })
                } else {
                    json!({
                        "name": definition.name,
                    })
                }
            })
            .collect::<Vec<_>>();

        // Compact only the definitions. Selection misses and recovery hints are
        // still needed on the turn that receives the merged schemas.
        if let Some(obj) = output.as_object_mut() {
            obj.insert("tools".into(), Json::Array(tools));
            obj.remove("call_via_tools_call");
        }
    }
}

/// Appends a tail-only guidance note when a model repeatedly selects the same
/// tool while `tools_call` proxy mode is active.
pub(super) fn append_proxy_nudge_note(output: &mut Json, repeated: &[String]) {
    if repeated.is_empty() {
        return;
    }
    if let Some(obj) = output.as_object_mut() {
        obj.insert(
            "note".to_string(),
            json!(format!(
                "This result has the schemas of [{}] again. Call them next with {TOOLS_CALL_NAME}(name=\"...\", arguments={{...}}); selecting them once more returns the same.",
                repeated.join(", ")
            )),
        );
        if serde_json::to_vec(&*obj).is_ok_and(|bytes| bytes.len() > MAX_DISCOVERY_BYTES) {
            obj.remove("note");
        }
    }
}

/// Searches the callable surface currently available to the model.
/// The "tools_search" tool has been registered as a built-in agent with label "flash".
pub struct ToolsSearch {
    tokenizer: TokenizerChain,
}

impl Default for ToolsSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolsSearch {
    /// Function name used when registering the search helper.
    pub const NAME: &'static str = TOOLS_SEARCH_NAME;

    /// Creates a search helper with the default tokenizer.
    pub fn new() -> Self {
        let tokenizer = jieba_tokenizer();
        Self { tokenizer }
    }

    /// Searches candidate definitions by name, description, and token overlap.
    ///
    /// Returns names with one-line descriptions. Schemas are left to [`ToolsSelect`], because a
    /// search usually shows several tools and the model uses one or two of them.
    pub fn search(&self, candidates: &[FunctionDefinition], args: &ToolsSearchArgs) -> ToolsOutput {
        self.search_with_groups(candidates, &[], args)
    }

    fn search_with_groups(
        &self,
        candidates: &[FunctionDefinition],
        groups: &[ToolGroup],
        args: &ToolsSearchArgs,
    ) -> ToolsOutput {
        let normalized_query = args.query.trim().to_lowercase();
        let total_tools = candidates.len();
        if normalized_query == "*" {
            // Listing everything pages through the names in registration order.
            let limit = if args.limit == 0 {
                MAX_SEARCH_RESULTS
            } else {
                args.limit.min(MAX_SEARCH_RESULTS)
            };
            let tools: Vec<FunctionDefinition> = candidates
                .iter()
                .skip(args.offset)
                .take(limit)
                .map(directory_entry)
                .collect();
            return ToolsOutput {
                tools,
                total_tools,
                ..Default::default()
            };
        }

        let normalized_tokens: Vec<(String, usize)> =
            collect_tokens(&mut self.tokenizer.clone(), &normalized_query, None)
                .into_iter()
                .collect();

        let tools_name = rank_search_items_with_groups(
            candidates,
            groups,
            &normalized_query,
            &normalized_tokens,
            false,
        );
        let limit = if args.limit == 0 {
            10
        } else {
            args.limit.min(MAX_SEARCH_RESULTS)
        };
        let mut index = BTreeMap::new();
        for definition in candidates {
            index
                .entry(definition.name.to_ascii_lowercase())
                .or_insert(definition);
        }
        let tools = tools_name
            .iter()
            .skip(args.offset)
            .take(limit)
            .filter_map(|name| index.remove(name).map(directory_entry))
            .collect();
        ToolsOutput {
            tools,
            total_tools,
            ..Default::default()
        }
    }
}

impl Agent<AgentCtx> for ToolsSearch {
    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "Search tools and agents by keyword. Returns names and one-line descriptions, best match first; use * to list everything page by page. Get the schemas of the ones you need with tools_select before calling them."
            .to_string()
    }

    fn definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name(),
            description: self.description(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords or * to browse names and short descriptions.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matches to return. Use 0 for default (`10` for keyword search, `64` for `*`).",
                        "default": 0
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Zero-based pagination offset into matching results (useful when paging through `*`). Defaults to `0`.",
                        "default": 0
                    }
                },
                "required": ["query", "limit", "offset"],
                "additionalProperties": false
            }),
            strict: Some(true),
        }
    }

    async fn run(
        &self,
        ctx: AgentCtx,
        prompt: String,
        _resources: Vec<Resource>,
    ) -> Result<AgentOutput, BoxError> {
        let args: ToolsSearchArgs = match serde_json::from_str(&prompt) {
            Ok(v) => v,
            Err(e) => {
                let message = format!("Invalid input: {e}");
                return Ok(AgentOutput {
                    content: message.clone(),
                    failed_reason: Some(message),
                    ..Default::default()
                });
            }
        };

        let definitions = ctx.definitions(None).await;
        if args.query.trim().is_empty() || definitions.is_empty() {
            return Ok(AgentOutput {
                content: serde_json::to_string(&ToolsOutput {
                    tools: Vec::new(),
                    total_tools: definitions.len(),
                    ..Default::default()
                })?,
                ..Default::default()
            });
        }
        let all_groups = ctx.tool_groups();
        let mut rt = self.search_with_groups(&definitions, &all_groups, &args);
        rt.groups = relevant_groups(all_groups, &rt.tools);
        for group in &mut rt.groups {
            // Usage instructions come with the schemas from `tools_select`.
            group.instructions = None;
        }
        let rt = bounded_discovery(rt);
        Ok(AgentOutput {
            content: serde_json::to_string(&discovery_view(&ctx, &rt, false)?)?,
            ..Default::default()
        })
    }
}

/// Arguments for [`ToolsSelect`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToolsSelectArgs {
    /// Callable names whose schemas should be returned for direct calls.
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub tools: Vec<String>,
    /// Natural-language intent used to select tools when exact names are unknown.
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub query: String,
    /// Capability group id to expand. When set, every member of that group is
    /// returned, on top of any names listed in `tools`. Discover group ids with
    /// `tools_groups`.
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub group: String,
    /// Maximum number of resolved definitions to return. Defaults to `5`, and is capped at `16` to prevent overloading the next model turn.
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub limit: usize,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct ToolsSelectNamesOutput {
    #[serde(default)]
    tools: Vec<String>,
}

/// Returns a subset of callable definitions for direct use in the next reasoning turn.
/// The "tools_select" tool has been registered as a built-in agent with label "flash".
pub struct ToolsSelect {
    tokenizer: TokenizerChain,
}

impl Default for ToolsSelect {
    fn default() -> Self {
        Self::new()
    }
}

const MAX_SELECTOR_LIMIT: usize = 16;
/// Candidates the selector model chooses from when the query matches enough callables by text.
const MAX_SELECTOR_MATCHES: usize = 40;
/// Candidates it chooses from when too few match, since the intent may use other words.
const MAX_SELECTOR_CANDIDATES: usize = 200;
/// Upper bound on the number of matches [`ToolsSearch`] returns, so a single
/// search (including the `*` wildcard) cannot blow up the context window.
const MAX_SEARCH_RESULTS: usize = 64;

impl ToolsSelect {
    /// Function name used when registering the selection helper.
    pub const NAME: &'static str = TOOLS_SELECT_NAME;

    /// Creates a callable selection helper.
    pub fn new() -> Self {
        Self {
            tokenizer: jieba_tokenizer(),
        }
    }

    #[cfg(test)]
    async fn select_requested_definitions_by_query(
        &self,
        ctx: &AgentCtx,
        definitions: Vec<FunctionDefinition>,
        args: &ToolsSelectArgs,
    ) -> (Vec<FunctionDefinition>, Usage) {
        self.select_requested_definitions_by_query_with_groups(ctx, definitions, &[], args)
            .await
    }

    async fn select_requested_definitions_by_query_with_groups(
        &self,
        ctx: &AgentCtx,
        definitions: Vec<FunctionDefinition>,
        groups: &[ToolGroup],
        args: &ToolsSelectArgs,
    ) -> (Vec<FunctionDefinition>, Usage) {
        let normalized_query = args.query.trim().to_lowercase();
        let limit = if args.limit > 0 {
            args.limit.min(MAX_SELECTOR_LIMIT)
        } else {
            5
        };
        let names = self.collect_query_candidates_with_groups(
            &definitions,
            groups,
            &normalized_query,
            limit,
        );
        let candidates = select_requested_definitions(definitions, &names);
        if candidates.is_empty() || normalized_query.len() <= 3 {
            return (
                candidates.into_iter().take(limit).collect(),
                Usage::default(),
            );
        }
        let (requested, usage) =
            select_requested_names_with_model(ctx, &candidates, &normalized_query, limit).await;
        let allowed: BTreeSet<_> = candidates
            .iter()
            .map(|def| def.name.to_ascii_lowercase())
            .collect();
        let requested: Vec<_> = requested
            .into_iter()
            .filter(|name| allowed.contains(&name.trim().to_ascii_lowercase()))
            .collect();
        let tools = if requested.is_empty() {
            candidates.into_iter().take(limit).collect()
        } else {
            select_requested_definitions(candidates, &requested)
                .into_iter()
                .take(limit)
                .collect()
        };
        (tools, usage)
    }

    fn collect_query_candidates_with_groups(
        &self,
        items: &[FunctionDefinition],
        groups: &[ToolGroup],
        query: &str,
        wanted: usize,
    ) -> Vec<String> {
        let mut rt = if !query.is_empty() && query != "*" {
            // (lowercase token, weight)
            let normalized_tokens: Vec<(String, usize)> =
                collect_tokens(&mut self.tokenizer.clone(), query, None)
                    .into_iter()
                    .collect();

            let mut matched =
                rank_search_items_with_groups(items, groups, query, &normalized_tokens, false);
            // Leave the selector model something to reject.
            if matched.len() >= wanted.saturating_mul(2) {
                matched.truncate(MAX_SELECTOR_MATCHES);
                return matched;
            }
            rank_search_items_with_groups(items, groups, query, &normalized_tokens, true)
        } else {
            items
                .iter()
                .take(MAX_SELECTOR_CANDIDATES)
                .map(|item| item.name.clone())
                .collect::<Vec<_>>()
        };

        rt.truncate(MAX_SELECTOR_CANDIDATES);
        rt
    }
}

impl Agent<AgentCtx> for ToolsSelect {
    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "Return the full schemas of callable tools or agents, so you can call them. Pass exact names via `tools`; use `query` only when exact names are unknown; use `group` to expand a capability group (ids come from `tools_groups`). Select each tool once. The output may include `groups`: related tool bundles with their usage instructions and sibling member names.".to_string()
    }

    fn definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name(),
            description: self.description(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "tools": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                        "description": "Exact callable names to select. Use `[]` when selecting by `query` or `group`. After these schemas are returned in this tool output, invoke the selected tools/agents instead of selecting them again.",
                        "default": []
                    },
                    "query": {
                        "type": "string",
                        "description": "Natural-language intent for selecting relevant callables when exact names are unknown. Prefer `tools` when exact names are known; use `\"\"` when unused.",
                        "default": ""
                    },
                    "group": {
                        "type": "string",
                        "description": "Capability group id to expand. Returns member tool schemas within the discovery byte budget; select omitted tools by exact name. Use `\"\"` when not selecting by group.",
                        "default": ""
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of resolved callables to return for `query` selection. Use `0` for the default (`5`, capped at `16`).",
                        "default": 0
                    }
                },
                "required": ["tools", "query", "group", "limit"],
                "additionalProperties": false
            }),
            strict: Some(true),
        }
    }

    async fn run(
        &self,
        ctx: AgentCtx,
        prompt: String,
        _resources: Vec<Resource>,
    ) -> Result<AgentOutput, BoxError> {
        let args: ToolsSelectArgs = match serde_json::from_str(&prompt) {
            Ok(v) => v,
            Err(e) => {
                let message = format!("Invalid input: {e}");
                return Ok(AgentOutput {
                    content: message.clone(),
                    failed_reason: Some(message),
                    ..Default::default()
                });
            }
        };

        if args.tools.is_empty() && args.query.trim().is_empty() && args.group.trim().is_empty() {
            let message =
                "Invalid input: one of `tools`, `query`, or `group` must be provided".to_string();
            return Ok(AgentOutput {
                content: message.clone(),
                failed_reason: Some(message),
                ..Default::default()
            });
        }

        let definitions = ctx.definitions(None).await;
        let total_tools = definitions.len();
        let all_groups = ctx.tool_groups();

        // Explicit names plus, when a group is named, every member of that group.
        let mut requested = args.tools.clone();
        let requested_group = args.group.trim();
        let mut missing_group: Option<String> = None;
        if !requested_group.is_empty() {
            if let Some(group) = all_groups
                .iter()
                .find(|group| group.id.eq_ignore_ascii_case(requested_group))
            {
                requested.extend(group.members.iter().cloned());
            } else {
                missing_group = Some(requested_group.to_string());
            }
        }

        let (tool_definitions, mut not_found, mut did_you_mean, usage) = if !requested.is_empty() {
            let mut missing = Vec::new();
            let mut suggestions = Vec::new();
            if !args.tools.is_empty() {
                let available: BTreeSet<_> = definitions
                    .iter()
                    .map(|def| def.name.to_ascii_lowercase())
                    .collect();
                let mut seen_missing = BTreeSet::new();
                let mut seen_suggestions = BTreeSet::new();
                for name in &args.tools {
                    let trimmed = name.trim();
                    let lower = trimmed.to_ascii_lowercase();
                    if trimmed.is_empty() || available.contains(&lower) {
                        continue;
                    }
                    if seen_missing.insert(lower) {
                        missing.push(trimmed.to_string());
                        if suggestions.len() >= 5 {
                            continue;
                        }
                        for candidate in suggest_similar_names(&definitions, trimmed, 3) {
                            if suggestions.len() < 5
                                && seen_suggestions.insert(candidate.to_ascii_lowercase())
                            {
                                suggestions.push(candidate);
                            }
                        }
                    }
                }
            }
            let found = select_requested_definitions(definitions, &requested);
            (found, missing, suggestions, Usage::default())
        } else if missing_group.is_some() && args.query.trim().is_empty() {
            (Vec::new(), Vec::new(), Vec::new(), Usage::default())
        } else {
            let (found, usage) = self
                .select_requested_definitions_by_query_with_groups(
                    &ctx,
                    definitions,
                    &all_groups,
                    &args,
                )
                .await;
            (found, Vec::new(), Vec::new(), usage)
        };

        if let Some(group_id) = missing_group {
            not_found.push(format!("group:{group_id}"));
            let group_defs: Vec<FunctionDefinition> = all_groups
                .iter()
                .map(|g| FunctionDefinition {
                    name: g.id.clone(),
                    description: g.title.clone(),
                    parameters: json!({}),
                    strict: None,
                })
                .collect();
            for candidate in suggest_similar_names(&group_defs, &group_id, 3) {
                let labeled = format!("group:{candidate}");
                if did_you_mean.len() < 5 && !did_you_mean.contains(&labeled) {
                    did_you_mean.push(labeled);
                }
            }
        }

        let groups = relevant_groups(all_groups, &tool_definitions);
        let selected = bounded_discovery(ToolsOutput {
            tools: tool_definitions,
            groups,
            total_tools,
        });
        let mut output = discovery_view(&ctx, &selected, true)?;
        if !not_found.is_empty()
            && let Some(obj) = output.as_object_mut()
        {
            obj.insert("not_found".to_string(), json!(not_found));
            if !did_you_mean.is_empty() {
                obj.insert("did_you_mean".to_string(), json!(did_you_mean));
            }
            if serde_json::to_vec(&*obj).is_ok_and(|bytes| bytes.len() > MAX_DISCOVERY_BYTES) {
                obj.remove("did_you_mean");
                obj.remove("not_found");
            }
        }
        Ok(AgentOutput {
            content: serde_json::to_string(&output)?,
            usage,
            ..Default::default()
        })
    }
}

/// Arguments for [`ToolsGroups`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToolsGroupsArgs {
    /// Optional keyword filter. Empty or `*` lists every group.
    #[serde(
        default,
        deserialize_with = "crate::extension::deserialize_null_default"
    )]
    pub query: String,
}

/// One entry in the capability group directory returned by [`ToolsGroups`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToolGroupSummary {
    /// Stable group id; pass it to `tools_select`'s `group` to expand the bundle.
    pub id: String,
    /// Human-facing group title.
    pub title: String,
    /// Concise summary of what this bundle of tools does.
    pub description: String,
    /// Number of member tools in the group.
    pub member_count: usize,
}

/// Output returned by [`ToolsGroups`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ToolGroupsOutput {
    /// The matching capability groups, without per-tool schemas.
    pub groups: Vec<ToolGroupSummary>,
    /// Total number of capability groups available this turn.
    #[serde(default)]
    pub total_groups: usize,
}

/// Lists the capability groups available to the model as a compact directory.
///
/// This is the top of the discovery funnel: the model sees which related tool
/// bundles exist (one MCP server, the filesystem tools, …) without paying for
/// every tool schema, then expands a chosen bundle with `tools_select`'s `group`
/// argument. Registered as a built-in agent with label "flash".
pub struct ToolsGroups;

impl Default for ToolsGroups {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolsGroups {
    /// Function name used when registering the group directory helper.
    pub const NAME: &'static str = TOOLS_GROUPS_NAME;

    /// Creates a group directory helper.
    pub fn new() -> Self {
        Self
    }
}

impl Agent<AgentCtx> for ToolsGroups {
    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "List the capability groups available this turn as a compact directory (no tool schemas). A group is a related bundle of tools from one source, such as a single MCP server or the filesystem tools. Use this first to see which bundles exist, then call `tools_select` with the `group` id to expand a bundle into its tool schemas.".to_string()
    }

    fn definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name(),
            description: self.description(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional keyword to filter groups by id, title, or description. Use an empty string or `*` to list every group.",
                        "default": ""
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
            strict: Some(true),
        }
    }

    async fn run(
        &self,
        ctx: AgentCtx,
        prompt: String,
        _resources: Vec<Resource>,
    ) -> Result<AgentOutput, BoxError> {
        let args: ToolsGroupsArgs = match serde_json::from_str(&prompt) {
            Ok(v) => v,
            Err(e) => {
                let message = format!("Invalid input: {e}");
                return Ok(AgentOutput {
                    content: message.clone(),
                    failed_reason: Some(message),
                    ..Default::default()
                });
            }
        };

        let groups = ctx.tool_groups();
        let total_groups = groups.len();
        let normalized = args.query.trim().to_lowercase();
        let terms: Vec<&str> = normalized.split_whitespace().collect();
        let summaries = groups
            .into_iter()
            .filter(|group| {
                if normalized.is_empty() || normalized == "*" {
                    return true;
                }
                let id = group.id.to_lowercase();
                let title = group.title.to_lowercase();
                let desc = group.description.to_lowercase();
                let instr = group
                    .instructions
                    .as_deref()
                    .map(str::to_lowercase)
                    .unwrap_or_default();
                terms.iter().all(|term| {
                    id.contains(term)
                        || title.contains(term)
                        || desc.contains(term)
                        || instr.contains(term)
                })
            })
            .map(|group| ToolGroupSummary {
                id: group.id,
                title: group.title,
                description: group.description,
                member_count: group.members.len(),
            })
            .collect();

        Ok(AgentOutput {
            content: serde_json::to_string(&ToolGroupsOutput {
                groups: summaries,
                total_groups,
            })?,
            ..Default::default()
        })
    }
}

fn default_empty_object() -> Json {
    json!({})
}

/// Parsed arguments for [`ToolsCall`].
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ToolsCallArgs {
    /// Exact callable name to invoke (including any routing prefix such as `SA_`).
    pub name: String,
    /// Normalized arguments payload forwarded to the target callable.
    #[serde(default = "default_empty_object")]
    pub arguments: Json,
}

impl ToolsCallArgs {
    /// Parses a `tools_call` argument payload using the same lenient rules as runtime dispatch.
    pub fn parse(args: &Json) -> Result<Self, String> {
        parse_tools_call_payload(args).map(|(parsed, _)| parsed)
    }

    /// Extracts target name and normalized arguments from a [`ToolCall`] when it invokes
    /// [`TOOLS_CALL_NAME`].
    ///
    /// Uses [`Self::parse`] so host UIs, audit logs, and runtime dispatch stay consistent.
    pub fn from_tool_call(call: &ToolCall) -> Option<Self> {
        call.name
            .eq_ignore_ascii_case(TOOLS_CALL_NAME)
            .then(|| Self::parse(&call.args).ok())
            .flatten()
    }
}

/// Single lenient parser shared by [`ToolsCallArgs`] and runtime dispatch.
///
/// Returns the normalized [`ToolsCallArgs`] and whether `arguments` remained a
/// non-JSON raw string (accepted only when targeting an agent/subagent as its prompt).
pub(super) fn parse_tools_call_payload(args: &Json) -> Result<(ToolsCallArgs, bool), String> {
    let Some(map) = args.as_object() else {
        return Err(format!(
            "invalid {TOOLS_CALL_NAME} arguments: expected a JSON object with \"name\" and \"arguments\""
        ));
    };

    let mut extras: Vec<&str> = map
        .keys()
        .map(String::as_str)
        .filter(|key| *key != "name" && *key != "arguments")
        .collect();
    if !extras.is_empty() {
        extras.sort_unstable();
        let example_name = map
            .get("name")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or("target_tool");
        return Err(format!(
            "invalid {TOOLS_CALL_NAME} arguments: unexpected top-level field(s) [{}]; nest target parameters inside \"arguments\", e.g. {{\"name\": \"{}\", \"arguments\": {{...}}}}",
            extras.join(", "),
            example_name
        ));
    }

    let name = map
        .get("name")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            format!("invalid {TOOLS_CALL_NAME} arguments: \"name\" must be a non-empty string")
        })?
        .to_string();

    let (arguments, is_raw_string) = match map.get("arguments") {
        None | Some(Json::Null) => (json!({}), false),
        Some(obj @ Json::Object(_)) => (obj.clone(), false),
        Some(Json::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                (json!({}), false)
            } else if let Ok(parsed @ Json::Object(_)) = serde_json::from_str::<Json>(trimmed) {
                (parsed, false)
            } else {
                (Json::String(raw.clone()), true)
            }
        }
        Some(_) => {
            return Err(format!(
                "invalid {TOOLS_CALL_NAME} arguments: \"arguments\" must be a JSON object"
            ));
        }
    };

    Ok((ToolsCallArgs { name, arguments }, is_raw_string))
}

/// Built-in proxy callable for invoking discovered callables without mutating
/// [`CompletionRequest::tools`].
///
/// Registered in [`AgentSet`](anda_core::AgentSet) alongside `tools_groups`,
/// `tools_search`, and `tools_select`, but omitted from wildcard listings
/// (`names == None`) so callers opt into it explicitly by name. Inside a
/// [`CompletionRunner`](super::CompletionRunner), `tools_call` is intercepted
/// and unwrapped directly in [`CallableDispatch`](super::CallableDispatch) so
/// resources, typed hooks, usage accounting, and multimodal `model_output`
/// pass through without loss. Direct invocation outside a runner fails closed.
pub struct ToolsCall;

impl Default for ToolsCall {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolsCall {
    /// Function name used when registering the proxy callable.
    pub const NAME: &'static str = TOOLS_CALL_NAME;

    /// Creates a proxy callable instance.
    pub fn new() -> Self {
        Self
    }
}

impl Agent<AgentCtx> for ToolsCall {
    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        "Invoke a discovered tool or agent by name when it is not declared directly in your tool list (for example, callables listed in `call_via_tools_call` from `tools_search` or `tools_select`). Pass the exact callable name (including any `SA_` prefix) and an `arguments` object matching its `parameters` schema. Do not wrap tools already declared directly in your tool list.".to_string()
    }

    fn definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name(),
            description: self.description(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact name of the tool or agent to invoke (including any routing prefix such as `SA_`)."
                    },
                    "arguments": {
                        "type": "object",
                        "description": "JSON object matching the target callable's `parameters` schema. Pass `{}` if the target takes no parameters.",
                        "additionalProperties": true
                    }
                },
                "required": ["name", "arguments"],
                "additionalProperties": false
            }),
            // Strict mode requires closed objects with statically enumerated keys,
            // which cannot express an open target-arguments payload.
            strict: None,
        }
    }

    async fn run(
        &self,
        _ctx: AgentCtx,
        _prompt: String,
        _resources: Vec<Resource>,
    ) -> Result<AgentOutput, BoxError> {
        Err(format!("{TOOLS_CALL_NAME} can only be invoked within a completion runner").into())
    }
}

/// Upper bound on target `parameters` schema bytes embedded in a `tools_call` argument error.
const MAX_ERROR_SCHEMA_BYTES: usize = 4096;

/// Lightweight top-level argument validation against a target tool's JSON Schema.
///
/// Checks missing `required` keys, basic primitive types for declared properties,
/// and unknown keys when `additionalProperties: false` is set alongside explicit
/// `properties`. Returns `Ok(())` when the schema is not a simple object schema.
///
/// For strict definitions, nullable or defaulted properties may be omitted.
/// Strict normalization ([`anda_core::gen_schema_for`]) marks even serde's
/// optional fields as required. Other definitions retain their own required keys.
pub(super) fn validate_top_level_tool_args(
    target: &FunctionDefinition,
    args: &Json,
) -> Result<(), String> {
    let target_name = &target.name;
    let Some(schema_obj) = target.parameters.as_object() else {
        return Ok(());
    };
    if schema_obj.get("type").and_then(Json::as_str) != Some("object")
        || schema_obj.contains_key("oneOf")
        || schema_obj.contains_key("anyOf")
        || schema_obj.contains_key("allOf")
    {
        return Ok(());
    }
    let Some(arg_map) = args.as_object() else {
        return Err(format!(
            "invalid arguments for {target_name}: expected a JSON object"
        ));
    };

    let props = schema_obj.get("properties").and_then(Json::as_object);
    if let Some(required) = schema_obj.get("required").and_then(Json::as_array) {
        let omittable = |key: &str| {
            target.strict == Some(true)
                && props
                    .and_then(|props| props.get(key))
                    .and_then(Json::as_object)
                    .is_some_and(|prop| {
                        prop.contains_key("default")
                            || prop
                                .get("type")
                                .is_some_and(|ty| json_matches_schema_type(&Json::Null, ty))
                    })
        };
        let missing: Vec<&str> = required
            .iter()
            .filter_map(Json::as_str)
            .filter(|key| !arg_map.contains_key(*key) && !omittable(key))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "invalid arguments for {target_name}: missing required field(s): [{}]",
                missing.join(", ")
            ));
        }
    }

    // The target validates pattern-matched keys. They need not appear in `properties`.
    let reject_unknown = schema_obj.get("additionalProperties") == Some(&Json::Bool(false))
        && !schema_obj.contains_key("patternProperties");

    if let Some(props) = props {
        let mut unknown = Vec::new();
        for (key, value) in arg_map {
            if let Some(prop_schema) = props.get(key) {
                if prop_schema == &Json::Bool(false) {
                    return Err(format!(
                        "invalid arguments for {target_name}: field \"{key}\" is not allowed"
                    ));
                }
                if let Some(expected_type) = prop_schema.get("type")
                    && !json_matches_schema_type(value, expected_type)
                {
                    return Err(format!(
                        "invalid arguments for {target_name}: field \"{key}\" does not match expected type {expected_type}"
                    ));
                }
            } else if reject_unknown {
                unknown.push(key.as_str());
            }
        }
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "invalid arguments for {target_name}: unknown field(s): [{}]",
                unknown.join(", ")
            ));
        }
    }

    Ok(())
}

fn json_matches_schema_type(value: &Json, schema_type: &Json) -> bool {
    match schema_type {
        Json::String(ty) => json_matches_single_type(value, ty),
        Json::Array(types) => types
            .iter()
            .filter_map(Json::as_str)
            .any(|ty| json_matches_single_type(value, ty)),
        _ => true,
    }
}

fn json_matches_single_type(value: &Json, ty: &str) -> bool {
    match ty {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "string" => value.is_string(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "number" => value.is_number(),
        "integer" => value.as_f64().is_some_and(|n| n.fract() == 0.0),
        _ => true,
    }
}

/// Builds a `tools_call` error [`ToolOutput`] carrying a bounded target schema when available.
pub(super) fn attach_schema_to_error(
    error: String,
    target: Option<&FunctionDefinition>,
) -> ToolOutput<Json> {
    let mut payload = serde_json::Map::new();
    payload.insert("error".to_string(), Json::String(error));
    if let Some(schema) = target.map(|def| &def.parameters)
        && schema.as_object().is_some_and(|obj| !obj.is_empty())
    {
        if serde_json::to_vec(schema).is_ok_and(|bytes| bytes.len() <= MAX_ERROR_SCHEMA_BYTES) {
            payload.insert("parameters".to_string(), schema.clone());
        } else {
            payload.insert(
                "hint".to_string(),
                Json::String(format!(
                    "Call {TOOLS_SELECT_NAME} with the exact callable name to inspect its full schema."
                )),
            );
        }
    }
    ToolOutput {
        is_error: Some(true),
        ..ToolOutput::new(Json::Object(payload))
    }
}

pub(super) fn is_invalid_args_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("invalid args")
        || lower.contains("invalid params")
        || lower.contains("invalid input")
        || lower.contains("-32602")
}

/// Returns up to `limit` visible/permitted callable names closest to `query`.
pub(super) fn suggest_similar_names(
    candidates: &[FunctionDefinition],
    query: &str,
    limit: usize,
) -> Vec<String> {
    let normalized = query.trim().to_ascii_lowercase();
    if normalized.is_empty() || candidates.is_empty() || limit == 0 {
        return Vec::new();
    }
    // Prefer small spelling mistakes (including adjacent transpositions) over
    // unrelated tools that happen to share a token such as "get" or "file".
    if (3..=66).contains(&normalized.len()) {
        let tolerance = if normalized.len() < 6 { 1 } else { 2 };
        let mut close = candidates
            .iter()
            .filter(|def| def.name.len().abs_diff(normalized.len()) <= tolerance)
            .filter_map(|def| {
                let edits = strsim::osa_distance(&normalized, &def.name.to_ascii_lowercase());
                (edits <= tolerance).then_some((edits, &def.name))
            })
            .collect::<Vec<_>>();
        if !close.is_empty() {
            close.sort_unstable();
            return close
                .into_iter()
                .take(limit)
                .map(|(_, name)| name.clone())
                .collect();
        }
    }
    let tokens: Vec<(String, usize)> = normalized
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|part| part.len() >= 2)
        .map(|part| (part.to_string(), 1usize))
        .collect();
    rank_search_items(candidates, &normalized, &tokens, false)
        .into_iter()
        .take(limit)
        .filter_map(|name| {
            candidates
                .iter()
                .find(|def| def.name.eq_ignore_ascii_case(&name))
        })
        .map(|def| def.name.clone())
        .collect()
}

/// What the selector model sees of each candidate.
#[derive(Debug, Serialize)]
struct ToolItemRef<'a> {
    pub name: &'a str,
    pub description: String,
}

impl<'a> From<&'a FunctionDefinition> for ToolItemRef<'a> {
    fn from(def: &'a FunctionDefinition) -> Self {
        Self {
            name: &def.name,
            description: concise_directory_description(&def.description),
        }
    }
}

async fn select_requested_names_with_model(
    ctx: &AgentCtx,
    candidates: &[FunctionDefinition],
    query: &str,
    limit: usize,
) -> (Vec<String>, Usage) {
    let tools = candidates.iter().map(ToolItemRef::from).collect::<Vec<_>>();
    let req = CompletionRequest {
        instructions: "You are selecting callable tools or agents for the next model turn. Choose only from the provided candidates. Prefer the smallest set that can plausibly help with the user intent. Return exact candidate names only. Never invent names. If no candidate is relevant, return an empty list.".to_string(),
        prompt: format!(
            "# User intent:\n{:?}\n\n---\n\n# Task:\n\nSelect up to {} callable names from the candidate list below. Return JSON only.\n\nCandidate callables:\n{}",
            query,
            limit,
            serde_json::to_string(&tools).unwrap_or_default()
        ),
        output_schema: Some(json!({
            "type": "object",
            "properties": {
                "tools": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    }
                }
            },
            "required": ["tools"],
            "additionalProperties": false
        })),
        ..Default::default()
    };

    match ctx.completion(req, Vec::new()).await {
        Ok(output) => {
            let names = if output.failed_reason.is_none() {
                parse_selector_tool_names(output.content.trim())
            } else {
                Vec::new()
            };
            (names, output.usage)
        }
        Err(_) => (
            Vec::new(),
            Usage {
                requests: 1,
                ..Default::default()
            },
        ),
    }
}

fn parse_selector_tool_names(content: &str) -> Vec<String> {
    for candidate in json_candidates(content) {
        if let Ok(output) = serde_json::from_str::<ToolsSelectNamesOutput>(&candidate) {
            return output.tools;
        }
        if let Ok(output) = serde_json::from_str::<Vec<String>>(&candidate) {
            return output;
        }
    }

    Vec::new()
}

/// Extracts JSON candidates from the input string by applying various heuristics, such as stripping markdown code blocks and extracting JSON-like substrings. This increases the chances of successfully parsing the model output even when it is not perfectly formatted.
pub fn json_candidates(content: &str) -> Vec<String> {
    let mut candidates = Vec::new();
    let mut seen = BTreeSet::new();

    for candidate in [
        Some(content.to_string()),
        strip_markdown_code_block(content),
        extract_json_block(content, '{', '}'),
        extract_json_block(content, '[', ']'),
    ]
    .into_iter()
    .flatten()
    {
        if !candidate.is_empty() && seen.insert(candidate.clone()) {
            candidates.push(candidate);
        }
    }

    candidates
}

fn strip_markdown_code_block(content: &str) -> Option<String> {
    if !content.starts_with("```") || !content.ends_with("```") {
        return None;
    }

    let stripped = content
        .strip_prefix("```json")
        .or_else(|| content.strip_prefix("```JSON"))
        .or_else(|| content.strip_prefix("```"))?
        .strip_suffix("```")?
        .trim();

    Some(stripped.to_string())
}

fn extract_json_block(content: &str, open: char, close: char) -> Option<String> {
    let start = content.find(open)?;
    let end = content.rfind(close)?;
    if end < start {
        return None;
    }

    Some(content[start..=end].trim().to_string())
}

const NAME_EXACT_MATCH_BONUS: usize = 10_000;
const NAME_PREFIX_MATCH_BONUS: usize = 2_500;
const NAME_SUBSTRING_MATCH_BONUS: usize = 500;
const TOKEN_NAME_MATCH_WEIGHT: usize = 120;
const TOKEN_PARAM_MATCH_WEIGHT: usize = 30;
const TOKEN_GROUP_MATCH_WEIGHT: usize = 20;
const TOKEN_DESCRIPTION_MATCH_WEIGHT: usize = 16;
const MAX_DIRECTORY_DESC_BYTES: usize = 240;

fn concise_directory_description(description: &str) -> String {
    let first_line = description
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    let collapsed = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() <= MAX_DIRECTORY_DESC_BYTES {
        return collapsed;
    }
    let mut end = MAX_DIRECTORY_DESC_BYTES.saturating_sub(3);
    while end > 0 && !collapsed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", collapsed[..end].trim_end())
}

fn rank_search_items(
    items: &[FunctionDefinition],
    normalized_query: &str,
    normalized_tokens: &[(String, usize)],
    fallback: bool,
) -> Vec<String> {
    rank_search_items_with_groups(items, &[], normalized_query, normalized_tokens, fallback)
}

fn rank_search_items_with_groups(
    items: &[FunctionDefinition],
    groups: &[ToolGroup],
    normalized_query: &str,
    normalized_tokens: &[(String, usize)],
    fallback: bool,
) -> Vec<String> {
    let mut member_group_text: BTreeMap<String, String> = BTreeMap::new();
    for group in groups {
        let text = format!(
            "{} {} {}",
            group.id.to_lowercase(),
            group.title.to_lowercase(),
            group.description.to_lowercase()
        );
        for member in &group.members {
            member_group_text
                .entry(member.to_ascii_lowercase())
                .and_modify(|existing| {
                    existing.push(' ');
                    existing.push_str(&text);
                })
                .or_insert_with(|| text.clone());
        }
    }

    let mut candidates: Vec<(bool, usize, String)> = Vec::new();
    for item in items {
        // Returned names must stay the full callable names so that definition
        // lookups succeed; the routing prefix is only ignored for matching.
        let normalized_name = item.name.to_lowercase();
        let stripped_name = strip_routing_prefix(&normalized_name).unwrap_or(&normalized_name);
        let normalized_description = item.description.to_lowercase();
        let param_keys: String = item
            .parameters
            .get("properties")
            .and_then(Json::as_object)
            .map(|props| {
                props
                    .keys()
                    .map(|k| k.to_ascii_lowercase())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        let group_text = member_group_text
            .get(&normalized_name)
            .map(String::as_str)
            .unwrap_or("");
        let mut score = 0usize;

        let exact_name_match =
            normalized_name == normalized_query || stripped_name == normalized_query;
        if exact_name_match {
            score += NAME_EXACT_MATCH_BONUS;
        } else if normalized_name.starts_with(normalized_query)
            || stripped_name.starts_with(normalized_query)
        {
            score += NAME_PREFIX_MATCH_BONUS;
        } else if normalized_name.contains(normalized_query) {
            score += NAME_SUBSTRING_MATCH_BONUS;
        }

        // Length normalization dampens raw term-frequency advantage of very long descriptions
        // (BM25-style): a 200-byte description has divisor ~2, a 1000-byte description ~6.
        let desc_norm_divisor = 1 + (normalized_description.len() / 200);
        let mut desc_raw_score = 0usize;
        for (token, weight) in normalized_tokens {
            let name_hits = normalized_name.match_indices(token).count().min(3);
            score += weight * name_hits * TOKEN_NAME_MATCH_WEIGHT;

            if !param_keys.is_empty() && param_keys.contains(token.as_str()) {
                score += weight * TOKEN_PARAM_MATCH_WEIGHT;
            }
            if !group_text.is_empty() && group_text.contains(token.as_str()) {
                score += weight * TOKEN_GROUP_MATCH_WEIGHT;
            }

            let desc_hits = normalized_description.match_indices(token).count().min(3);
            desc_raw_score += weight * desc_hits * TOKEN_DESCRIPTION_MATCH_WEIGHT;
        }
        if desc_raw_score > 0 {
            score += (desc_raw_score * 2).div_ceil(desc_norm_divisor);
        }

        if score > 0 {
            candidates.push((exact_name_match, score, normalized_name));
        } else if fallback {
            candidates.push((false, 0, normalized_name));
        }
    }

    candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    candidates.into_iter().map(|(_, _, name)| name).collect()
}

/// Returns the capability groups that any of the `selected` definitions belong
/// to, so the discovery output can explain the bundle a tool came from and list
/// its sibling members. A group is included when at least one of its members is
/// among the selected definitions.
fn relevant_groups(groups: Vec<ToolGroup>, selected: &[FunctionDefinition]) -> Vec<ToolGroup> {
    if groups.is_empty() || selected.is_empty() {
        return Vec::new();
    }

    let selected_names: BTreeSet<String> = selected
        .iter()
        .map(|def| def.name.to_ascii_lowercase())
        .collect();

    groups
        .into_iter()
        .filter(|group| {
            group
                .members
                .iter()
                .any(|member| selected_names.contains(&member.to_ascii_lowercase()))
        })
        .collect()
}

fn select_requested_definitions(
    definitions: Vec<FunctionDefinition>,
    requested: &[String],
) -> Vec<FunctionDefinition> {
    let mut index = BTreeMap::new();
    for def in definitions {
        index
            .entry(def.name.to_ascii_lowercase())
            .or_insert_with(|| def);
    }

    let mut seen_requests = BTreeSet::new();
    let mut selected = Vec::new();

    for name in requested {
        let lookup = name.trim().to_ascii_lowercase();
        if lookup.is_empty() || !seen_requests.insert(lookup.clone()) {
            continue;
        }

        if let Some(def) = index.remove(&lookup) {
            selected.push(def);
        }
    }

    selected
}

#[cfg(test)]
mod tests {
    use anda_core::{
        Agent, AgentOutput, BoxError, BoxFut, CompletionRequest, FunctionDefinition, Json,
        Principal, Resource, Tool, ToolGroup, ToolGroupInfo, ToolInput, ToolOutput, ToolProvider,
    };
    use serde::Deserialize;
    use serde_json::json;
    use std::sync::Arc;

    use super::*;
    use crate::{
        context::BaseCtx,
        engine::{Engine, EngineBuilder},
        management::{BaseManagement, Visibility},
        model::{CompletionFeaturesDyn, Model, Models},
    };
    use std::collections::BTreeSet;

    struct EchoTool;

    #[derive(Debug, Default, Deserialize)]
    struct EchoToolArgs {
        #[serde(default)]
        input: String,
    }

    impl Tool<BaseCtx> for EchoTool {
        type Args = EchoToolArgs;
        type Output = String;

        fn name(&self) -> String {
            "echo_tool".to_string()
        }

        fn description(&self) -> String {
            "Echoes the input back to the caller".to_string()
        }

        fn definition(&self) -> FunctionDefinition {
            FunctionDefinition {
                name: self.name(),
                description: self.description(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "input": { "type": "string" }
                    },
                    "required": ["input"],
                    "additionalProperties": false
                }),
                strict: Some(true),
            }
        }

        async fn call(
            &self,
            _ctx: BaseCtx,
            args: Self::Args,
            _resources: Vec<Resource>,
        ) -> Result<ToolOutput<Self::Output>, BoxError> {
            Ok(ToolOutput {
                output: args.input,
                ..Default::default()
            })
        }
    }

    struct HelpTool;

    #[derive(Debug, Default, Deserialize)]
    struct HelpToolArgs;

    impl Tool<BaseCtx> for HelpTool {
        type Args = HelpToolArgs;
        type Output = String;

        fn name(&self) -> String {
            "help_tool".to_string()
        }

        fn description(&self) -> String {
            "Useful when the user needs echo-oriented support".to_string()
        }

        fn definition(&self) -> FunctionDefinition {
            FunctionDefinition {
                name: self.name(),
                description: self.description(),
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
        ) -> Result<ToolOutput<Self::Output>, BoxError> {
            Ok(ToolOutput {
                output: "help".to_string(),
                ..Default::default()
            })
        }
    }

    struct EchoAgent;

    impl Agent<AgentCtx> for EchoAgent {
        fn name(&self) -> String {
            "echo_agent".to_string()
        }

        fn description(&self) -> String {
            "Handles echo tasks as an agent".to_string()
        }

        async fn run(
            &self,
            _ctx: AgentCtx,
            prompt: String,
            _resources: Vec<Resource>,
        ) -> Result<AgentOutput, BoxError> {
            Ok(AgentOutput {
                content: prompt,
                ..Default::default()
            })
        }
    }

    /// Two agents bundled into one capability group via [`Agent::group`].
    fn grouped_agent_info() -> ToolGroupInfo {
        ToolGroupInfo {
            id: "agents:media".to_string(),
            title: "Media agents".to_string(),
            description: "Agents that understand media".to_string(),
            instructions: Some("Pick the agent matching the media kind.".to_string()),
        }
    }

    struct GroupedImageAgent;

    impl Agent<AgentCtx> for GroupedImageAgent {
        fn name(&self) -> String {
            "grouped_image".to_string()
        }

        fn description(&self) -> String {
            "Understands image media".to_string()
        }

        fn group(&self) -> Option<ToolGroupInfo> {
            Some(grouped_agent_info())
        }

        async fn run(
            &self,
            _ctx: AgentCtx,
            prompt: String,
            _resources: Vec<Resource>,
        ) -> Result<AgentOutput, BoxError> {
            Ok(AgentOutput {
                content: prompt,
                ..Default::default()
            })
        }
    }

    struct GroupedAudioAgent;

    impl Agent<AgentCtx> for GroupedAudioAgent {
        fn name(&self) -> String {
            "grouped_audio".to_string()
        }

        fn description(&self) -> String {
            "Understands audio media".to_string()
        }

        fn group(&self) -> Option<ToolGroupInfo> {
            Some(grouped_agent_info())
        }

        async fn run(
            &self,
            _ctx: AgentCtx,
            prompt: String,
            _resources: Vec<Resource>,
        ) -> Result<AgentOutput, BoxError> {
            Ok(AgentOutput {
                content: prompt,
                ..Default::default()
            })
        }
    }

    /// A tool provider that exposes two tools bundled into one capability group.
    struct GroupedToolProvider;

    impl GroupedToolProvider {
        fn defs() -> Vec<FunctionDefinition> {
            ["grouped_read", "grouped_write"]
                .into_iter()
                .map(|name| FunctionDefinition {
                    name: name.to_string(),
                    description: format!("{name} from the test bundle"),
                    parameters: json!({
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    }),
                    strict: Some(false),
                })
                .collect()
        }
    }

    impl ToolProvider<BaseCtx> for GroupedToolProvider {
        fn name(&self) -> String {
            "grouped".to_string()
        }

        fn definitions(&self, names: Option<&[String]>) -> Vec<FunctionDefinition> {
            match names {
                Some([]) => Vec::new(),
                Some(names) => Self::defs()
                    .into_iter()
                    .filter(|def| {
                        names
                            .iter()
                            .any(|name| name.eq_ignore_ascii_case(&def.name))
                    })
                    .collect(),
                None => Self::defs(),
            }
        }

        fn groups(&self) -> Vec<ToolGroup> {
            vec![ToolGroup {
                id: "grouped:bundle".to_string(),
                title: "Test bundle".to_string(),
                description: "A related bundle of tools".to_string(),
                instructions: Some("Read before write.".to_string()),
                members: vec!["grouped_read".to_string(), "grouped_write".to_string()],
            }]
        }

        fn call(
            &self,
            _ctx: BaseCtx,
            input: ToolInput<Json>,
        ) -> BoxFut<'_, Result<ToolOutput<Json>, BoxError>> {
            Box::pin(async move { Ok(ToolOutput::new(json!({ "called": input.name }))) })
        }
    }

    /// A provider that advertises a stale group member and a member shadowed by
    /// a static tool. Discovery should only expose the provider-backed member
    /// that is actually visible in the current callable set.
    struct OverlappingToolProvider;

    impl OverlappingToolProvider {
        fn defs() -> Vec<FunctionDefinition> {
            ["echo_tool", "provider_only"]
                .into_iter()
                .map(|name| FunctionDefinition {
                    name: name.to_string(),
                    description: format!("{name} from an overlapping provider"),
                    parameters: json!({
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    }),
                    strict: Some(false),
                })
                .collect()
        }
    }

    impl ToolProvider<BaseCtx> for OverlappingToolProvider {
        fn name(&self) -> String {
            "overlap".to_string()
        }

        fn definitions(&self, names: Option<&[String]>) -> Vec<FunctionDefinition> {
            match names {
                Some([]) => Vec::new(),
                Some(names) => Self::defs()
                    .into_iter()
                    .filter(|def| {
                        names
                            .iter()
                            .any(|name| name.eq_ignore_ascii_case(&def.name))
                    })
                    .collect(),
                None => Self::defs(),
            }
        }

        fn groups(&self) -> Vec<ToolGroup> {
            vec![ToolGroup {
                id: "overlap:bundle".to_string(),
                title: "Overlap bundle".to_string(),
                description: "Contains visible, stale, and shadowed members".to_string(),
                members: vec![
                    "echo_tool".to_string(),
                    "provider_only".to_string(),
                    "missing_provider_member".to_string(),
                ],
                ..Default::default()
            }]
        }

        fn call(
            &self,
            _ctx: BaseCtx,
            input: ToolInput<Json>,
        ) -> BoxFut<'_, Result<ToolOutput<Json>, BoxError>> {
            Box::pin(async move { Ok(ToolOutput::new(json!({ "called": input.name }))) })
        }
    }

    struct SharedGroupProvider {
        provider_name: &'static str,
        tool_name: &'static str,
    }

    impl ToolProvider<BaseCtx> for SharedGroupProvider {
        fn name(&self) -> String {
            self.provider_name.to_string()
        }

        fn definitions(&self, names: Option<&[String]>) -> Vec<FunctionDefinition> {
            if names.is_some_and(|names| {
                !names
                    .iter()
                    .any(|name| name.eq_ignore_ascii_case(self.tool_name))
            }) {
                return Vec::new();
            }

            vec![FunctionDefinition {
                name: self.tool_name.to_string(),
                description: format!("{} from a duplicate group id provider", self.tool_name),
                parameters: json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
                strict: Some(false),
            }]
        }

        fn groups(&self) -> Vec<ToolGroup> {
            vec![ToolGroup {
                id: "shared:bundle".to_string(),
                title: "Shared bundle".to_string(),
                description: "A group id shared across providers".to_string(),
                members: vec![self.tool_name.to_string()],
                ..Default::default()
            }]
        }

        fn call(
            &self,
            _ctx: BaseCtx,
            input: ToolInput<Json>,
        ) -> BoxFut<'_, Result<ToolOutput<Json>, BoxError>> {
            Box::pin(async move { Ok(ToolOutput::new(json!({ "called": input.name }))) })
        }
    }

    #[derive(Clone, Debug)]
    struct SelectorCompleter {
        content: String,
    }

    impl CompletionFeaturesDyn for SelectorCompleter {
        fn model_name(&self) -> String {
            TOOLS_SELECT_NAME.to_string()
        }

        fn completion(
            &self,
            req: CompletionRequest,
        ) -> anda_core::BoxPinFut<Result<AgentOutput, BoxError>> {
            assert!(req.tools.is_empty());
            assert!(req.prompt.contains("Candidate callables:"));

            let content = self.content.clone();
            Box::pin(futures::future::ready(Ok(AgentOutput {
                content,
                ..Default::default()
            })))
        }
    }

    async fn run_search(ctx: AgentCtx, args: ToolsSearchArgs) -> ToolsOutput {
        let output = ToolsSearch::new()
            .run(ctx, serde_json::to_string(&args).unwrap(), Vec::new())
            .await
            .unwrap();
        serde_json::from_str(&output.content).unwrap()
    }

    async fn run_select(ctx: AgentCtx, args: ToolsSelectArgs) -> ToolsOutput {
        let output = ToolsSelect::new()
            .run(ctx, serde_json::to_string(&args).unwrap(), Vec::new())
            .await
            .unwrap();
        serde_json::from_str(&output.content).unwrap()
    }

    async fn run_groups(ctx: AgentCtx, args: ToolsGroupsArgs) -> ToolGroupsOutput {
        let output = ToolsGroups::new()
            .run(ctx, serde_json::to_string(&args).unwrap(), Vec::new())
            .await
            .unwrap();
        serde_json::from_str(&output.content).unwrap()
    }

    async fn build_engine(builder: EngineBuilder) -> Engine {
        // Use a public engine so the anonymous test caller passes the
        // visibility checks now enforced by `ctx_with`.
        builder
            .with_management(Arc::new(BaseManagement {
                controller: Principal::management_canister(),
                managers: BTreeSet::new(),
                visibility: Visibility::Public,
            }))
            .build("echo_agent".to_string())
            .await
            .unwrap()
    }

    #[test]
    fn name_suggestions_prefer_typos_and_preserve_routing_prefixes() {
        let defs: Vec<_> = ["shell", "list_files", "read_file", "SA_writer"]
            .into_iter()
            .map(|name| FunctionDefinition {
                name: name.into(),
                description: "shell file writer".into(),
                parameters: json!({}),
                strict: None,
            })
            .collect();
        assert_eq!(suggest_similar_names(&defs, "hsell", 3), ["shell"]);
        assert_eq!(suggest_similar_names(&defs, "raed_file", 3), ["read_file"]);
        assert_eq!(suggest_similar_names(&defs, "sa_writre", 3), ["SA_writer"]);
    }

    #[test]
    fn tools_search_and_tools_select_definitions_constrain_inputs() {
        let search_definition = ToolsSearch::new().definition();
        assert_eq!(
            search_definition.parameters["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            search_definition.parameters["required"],
            json!(["query", "limit", "offset"])
        );

        let select_definition = ToolsSelect::new().definition();
        assert_eq!(
            select_definition.parameters["required"],
            json!(["tools", "query", "group", "limit"])
        );
        assert_eq!(
            select_definition.parameters["additionalProperties"],
            json!(false)
        );

        let groups_definition = ToolsGroups::new().definition();
        assert_eq!(groups_definition.parameters["required"], json!(["query"]));
        assert_eq!(
            groups_definition.parameters["additionalProperties"],
            json!(false)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_search_wildcard_returns_local_tools_and_agents() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let output = run_search(
            ctx,
            ToolsSearchArgs {
                query: "*".to_string(),
                limit: 0,
                ..Default::default()
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "echo_tool",
                "echo_agent",
                "subagents_manager",
                "tools_groups",
                "tools_search",
                "tools_select"
            ]
        );
        // Wildcard enumerates names only: the full parameter schema is omitted.
        assert!(
            output.tools.iter().all(|tool| tool.parameters == json!({})),
            "wildcard search must not return full schemas"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_search_prioritizes_name_matches_over_description_matches() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_tool(Arc::new(HelpTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let output = run_search(
            ctx,
            ToolsSearchArgs {
                query: "echo".to_string(),
                limit: 0,
                ..Default::default()
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names.first().copied(), Some("echo_agent"));
        assert!(names.contains(&"help_tool"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_resolves_prefixed_agents_and_deduplicates_requests() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let output = run_select(
            ctx,
            ToolsSelectArgs {
                tools: vec![
                    "echo_agent".to_string(),
                    "echo_tool".to_string(),
                    "missing".to_string(),
                ],
                query: String::new(),
                group: String::new(),
                limit: 0,
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, vec!["echo_agent", "echo_tool"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_attaches_capability_group_for_provider_tools() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool_provider(Arc::new(GroupedToolProvider))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        // Selecting one bundle member surfaces the group so the model learns the
        // bundle's purpose, instructions, and the sibling it has not selected.
        let output = run_select(
            ctx,
            ToolsSelectArgs {
                tools: vec!["grouped_read".to_string()],
                query: String::new(),
                group: String::new(),
                limit: 0,
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, vec!["grouped_read"]);
        assert_eq!(output.groups.len(), 1);
        let group = &output.groups[0];
        assert_eq!(group.id, "grouped:bundle");
        assert_eq!(group.instructions.as_deref(), Some("Read before write."));
        assert_eq!(
            group.members,
            vec!["grouped_read".to_string(), "grouped_write".to_string()]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_attaches_capability_group_for_agents() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap()
                .register_agent(Arc::new(GroupedImageAgent), None)
                .unwrap()
                .register_agent(Arc::new(GroupedAudioAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        // Selecting one grouped agent surfaces the agent group so the model
        // learns the bundle's purpose, instructions, and the sibling agent.
        let output = run_select(
            ctx,
            ToolsSelectArgs {
                tools: vec!["grouped_image".to_string()],
                query: String::new(),
                group: String::new(),
                limit: 0,
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, vec!["grouped_image"]);
        assert_eq!(output.groups.len(), 1);
        let group = &output.groups[0];
        assert_eq!(group.id, "agents:media");
        assert_eq!(
            group.instructions.as_deref(),
            Some("Pick the agent matching the media kind.")
        );
        assert_eq!(
            group.members,
            vec!["grouped_audio".to_string(), "grouped_image".to_string()]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_group_expands_all_members() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool_provider(Arc::new(GroupedToolProvider))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        // Naming the group expands every member's schema in one call.
        let output = run_select(
            ctx,
            ToolsSelectArgs {
                tools: Vec::new(),
                query: String::new(),
                group: "grouped:bundle".to_string(),
                limit: 0,
            },
        )
        .await;

        let mut names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        names.sort();
        assert_eq!(names, vec!["grouped_read", "grouped_write"]);
        assert_eq!(output.groups.len(), 1);
        assert_eq!(output.groups[0].id, "grouped:bundle");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_groups_hide_unavailable_provider_members() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_tool_provider(Arc::new(OverlappingToolProvider))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let directory = run_groups(
            ctx.clone(),
            ToolsGroupsArgs {
                query: "overlap".to_string(),
            },
        )
        .await;
        assert_eq!(directory.groups.len(), 1);
        assert_eq!(directory.groups[0].member_count, 1);

        let selected = run_select(
            ctx,
            ToolsSelectArgs {
                tools: Vec::new(),
                query: String::new(),
                group: "overlap:bundle".to_string(),
                limit: 0,
            },
        )
        .await;

        let names: Vec<&str> = selected
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(names, vec!["provider_only"]);
        assert_eq!(selected.groups.len(), 1);
        assert_eq!(
            selected.groups[0].members,
            vec!["provider_only".to_string()]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn duplicate_tool_group_ids_merge_visible_members() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool_provider(Arc::new(SharedGroupProvider {
                    provider_name: "shared_a_provider",
                    tool_name: "shared_a_tool",
                }))
                .unwrap()
                .register_tool_provider(Arc::new(SharedGroupProvider {
                    provider_name: "shared_b_provider",
                    tool_name: "shared_b_tool",
                }))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let directory = run_groups(
            ctx.clone(),
            ToolsGroupsArgs {
                query: "shared".to_string(),
            },
        )
        .await;
        assert_eq!(directory.total_groups, 1);
        assert_eq!(directory.groups.len(), 1);
        assert_eq!(directory.groups[0].member_count, 2);

        let selected = run_select(
            ctx,
            ToolsSelectArgs {
                tools: Vec::new(),
                query: String::new(),
                group: "SHARED:BUNDLE".to_string(),
                limit: 0,
            },
        )
        .await;

        let names: Vec<&str> = selected
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(names, vec!["shared_a_tool", "shared_b_tool"]);
        assert_eq!(selected.groups.len(), 1);
        assert_eq!(
            selected.groups[0].members,
            vec!["shared_a_tool".to_string(), "shared_b_tool".to_string()]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_groups_lists_capability_group_directory() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool_provider(Arc::new(GroupedToolProvider))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        // Wildcard lists the bundle as a compact entry without tool schemas.
        let output = run_groups(
            ctx.clone(),
            ToolsGroupsArgs {
                query: "*".to_string(),
            },
        )
        .await;
        assert_eq!(output.total_groups, 1);
        assert_eq!(output.groups.len(), 1);
        assert_eq!(output.groups[0].id, "grouped:bundle");
        assert_eq!(output.groups[0].member_count, 2);

        // A keyword that matches nothing filters the directory to empty, while
        // the total still reflects every available group.
        let filtered = run_groups(
            ctx,
            ToolsGroupsArgs {
                query: "no_such_group".to_string(),
            },
        )
        .await;
        assert!(filtered.groups.is_empty());
        assert_eq!(filtered.total_groups, 1);
    }

    #[test]
    fn relevant_groups_filters_by_membership_and_ignores_empty_inputs() {
        let groups = vec![
            ToolGroup {
                id: "a".to_string(),
                members: vec!["mcp_a_read".to_string(), "mcp_a_write".to_string()],
                ..Default::default()
            },
            ToolGroup {
                id: "b".to_string(),
                members: vec!["mcp_b_run".to_string()],
                ..Default::default()
            },
        ];
        let selected = vec![FunctionDefinition {
            // Membership matching is case-insensitive.
            name: "MCP_A_READ".to_string(),
            ..Default::default()
        }];

        let relevant = relevant_groups(groups.clone(), &selected);
        assert_eq!(relevant.len(), 1);
        assert_eq!(relevant[0].id, "a");

        assert!(relevant_groups(groups, &[]).is_empty());
        assert!(relevant_groups(Vec::new(), &selected).is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_prioritizes_explicit_tools_over_query_selection() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_tool(Arc::new(HelpTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let output = run_select(
            ctx,
            ToolsSelectArgs {
                tools: vec!["echo_tool".to_string()],
                query: "mirror my text".to_string(),
                group: String::new(),
                limit: 1,
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, vec!["echo_tool"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_query_falls_back_to_ranked_candidates_on_invalid_selector_output() {
        let models = Arc::new(Models::default());
        models.set_model(Model::not_implemented());
        models.set(
            TOOLS_SELECT_NAME.to_string(),
            Model::with_completer(Arc::new(SelectorCompleter {
                content: "not json".to_string(),
            })),
        );

        let engine = build_engine(
            EngineBuilder::new()
                .with_models(models)
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_tool(Arc::new(HelpTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let output = run_select(
            ctx,
            ToolsSelectArgs {
                tools: Vec::new(),
                query: "echo".to_string(),
                group: String::new(),
                limit: 1,
            },
        )
        .await;

        let names: Vec<&str> = output.tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, vec!["echo_agent"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_search_and_select_report_invalid_or_empty_inputs() {
        let _search = ToolsSearch::default();
        let _select = ToolsSelect::default();
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        let output = ToolsSearch::new()
            .run(ctx.clone(), "not json".to_string(), Vec::new())
            .await
            .unwrap();
        assert!(output.content.contains("Invalid input"));

        let output = run_search(
            ctx.clone(),
            ToolsSearchArgs {
                query: "   ".to_string(),
                limit: 4,
                ..Default::default()
            },
        )
        .await;
        assert!(output.tools.is_empty());
        assert!(output.total_tools > 0);

        let output = ToolsSelect::new()
            .run(ctx.clone(), "not json".to_string(), Vec::new())
            .await
            .unwrap();
        assert!(output.content.contains("Invalid input"));

        let output = ToolsSelect::new()
            .run(
                ctx,
                serde_json::to_string(&ToolsSelectArgs::default()).unwrap(),
                Vec::new(),
            )
            .await
            .unwrap();
        assert!(
            output
                .content
                .contains("one of `tools`, `query`, or `group`")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_select_query_covers_empty_candidates_short_queries_and_selector_success() {
        let models = Arc::new(Models::default());
        models.set_model(Model::not_implemented());
        models.set(
            TOOLS_SELECT_NAME.to_string(),
            Model::with_completer(Arc::new(SelectorCompleter {
                content: "```json\n{\"tools\":[\"help_tool\"]}\n```".to_string(),
            })),
        );
        let engine = build_engine(
            EngineBuilder::new()
                .with_models(models)
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_tool(Arc::new(HelpTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                TOOLS_SELECT_NAME,
                Default::default(),
            )
            .unwrap();
        let selector = ToolsSelect::new();

        let (selected, _) = selector
            .select_requested_definitions_by_query(
                &ctx,
                Vec::new(),
                &ToolsSelectArgs {
                    query: "echo".to_string(),
                    limit: 0,
                    ..Default::default()
                },
            )
            .await;
        assert!(selected.is_empty());

        let definitions = vec![EchoTool.definition(), HelpTool.definition()];
        let (selected, _) = selector
            .select_requested_definitions_by_query(
                &ctx,
                definitions.clone(),
                &ToolsSelectArgs {
                    query: "he".to_string(),
                    limit: 1,
                    ..Default::default()
                },
            )
            .await;
        assert_eq!(selected[0].name, "help_tool");

        let (selected, _) = selector
            .select_requested_definitions_by_query(
                &ctx,
                definitions,
                &ToolsSelectArgs {
                    query: "echo support".to_string(),
                    limit: 2,
                    ..Default::default()
                },
            )
            .await;
        assert_eq!(selected[0].name, "help_tool");
    }

    #[test]
    fn selector_json_candidate_parsing_ranking_and_deduping_are_stable() {
        assert_eq!(
            parse_selector_tool_names("```JSON\n[\"echo_tool\", \"help_tool\"]\n```"),
            vec!["echo_tool", "help_tool"]
        );
        assert_eq!(
            parse_selector_tool_names("prefix {\"tools\":[\"echo_tool\"]} suffix"),
            vec!["echo_tool"]
        );
        assert!(parse_selector_tool_names("not json").is_empty());

        let candidates = json_candidates("prefix [\"echo_tool\"] suffix");
        assert!(candidates.contains(&"[\"echo_tool\"]".to_string()));

        let definitions = vec![
            FunctionDefinition {
                name: "alpha".to_string(),
                description: "first".to_string(),
                ..Default::default()
            },
            FunctionDefinition {
                name: "my_echo_tool".to_string(),
                description: "second".to_string(),
                ..Default::default()
            },
        ];
        assert_eq!(
            rank_search_items(&definitions, "alpha", &[], false)[0],
            "alpha"
        );
        assert_eq!(
            rank_search_items(&definitions, "echo", &[], false),
            vec!["my_echo_tool"]
        );

        let selected = select_requested_definitions(
            vec![EchoTool.definition()],
            &[
                String::new(),
                "echo_tool".to_string(),
                "echo_tool".to_string(),
                "missing".to_string(),
            ],
        );
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].name, "echo_tool");
    }

    #[test]
    fn the_selector_model_chooses_from_matches_when_there_are_enough() {
        let mut definitions: Vec<FunctionDefinition> = (0..300)
            .map(|n| FunctionDefinition {
                name: format!("tool_{n}"),
                description: "Unrelated helper".to_string(),
                ..Default::default()
            })
            .collect();
        for (n, definition) in definitions.iter_mut().rev().take(60).enumerate() {
            definition.description = format!("Convert currency table {n}");
        }
        let selector = ToolsSelect::new();
        let matched =
            selector.collect_query_candidates_with_groups(&definitions, &[], "convert currency", 5);
        assert_eq!(matched.len(), MAX_SELECTOR_MATCHES);
        let index: BTreeMap<&str, &str> = definitions
            .iter()
            .map(|item| (item.name.as_str(), item.description.as_str()))
            .collect();
        assert!(
            matched
                .iter()
                .all(|name| index[name.as_str()].contains("currency"))
        );

        // Too few matches to choose from: the intent may be worded differently, so the
        // unrelated ones stay in, after the matches.
        for definition in definitions.iter_mut().rev().skip(3).take(57) {
            definition.description = "Unrelated helper".to_string();
        }
        let widened =
            selector.collect_query_candidates_with_groups(&definitions, &[], "convert currency", 5);
        assert_eq!(widened.len(), MAX_SELECTOR_CANDIDATES);
        assert_eq!(widened[..3], ["tool_297", "tool_298", "tool_299"]);
    }

    #[test]
    fn rank_search_items_keeps_prefixed_names_resolvable() {
        let definitions = vec![
            FunctionDefinition {
                name: "lookup".to_string(),
                description: "Lookup tool".to_string(),
                ..Default::default()
            },
            FunctionDefinition {
                name: "SA_researcher".to_string(),
                description: "Research subagent".to_string(),
                ..Default::default()
            },
        ];

        // The routing prefix is ignored for matching, and the ranked names stay
        // resolvable through select_requested_definitions.
        let ranked = rank_search_items(&definitions, "researcher", &[], false);
        assert_eq!(ranked, vec!["sa_researcher"]);
        let ranked = rank_search_items(&definitions, "lookup", &[], false);
        assert_eq!(ranked.first().map(String::as_str), Some("lookup"));

        let ranked = rank_search_items(&definitions, "researcher", &[], false);
        let selected = select_requested_definitions(definitions, &ranked);
        assert_eq!(selected[0].name, "SA_researcher");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn discovery_reports_missing_names_paginates_wildcard_and_matches_params_and_groups() {
        let engine = build_engine(
            EngineBuilder::new()
                .register_tool(Arc::new(EchoTool))
                .unwrap()
                .register_tool(Arc::new(HelpTool))
                .unwrap()
                .register_agent(Arc::new(EchoAgent), None)
                .unwrap(),
        )
        .await;
        let ctx = engine
            .ctx_with(
                Principal::anonymous(),
                "echo_agent",
                "echo_agent",
                Default::default(),
            )
            .unwrap();

        // Invalid input sets failed_reason so callers see is_error: Some(true).
        let bad = ToolsSearch::new()
            .run(ctx.clone(), "bad json".to_string(), Vec::new())
            .await
            .unwrap();
        assert!(bad.failed_reason.is_some());
        assert_eq!(bad.into_tool_output().is_error, Some(true));

        // Wildcard search supports offset & limit pagination.
        let page1 = run_search(
            ctx.clone(),
            ToolsSearchArgs {
                query: "*".to_string(),
                limit: 2,
                offset: 0,
            },
        )
        .await;
        let page2 = run_search(
            ctx.clone(),
            ToolsSearchArgs {
                query: "*".to_string(),
                limit: 2,
                offset: 2,
            },
        )
        .await;
        assert_eq!(page1.tools.len(), 2);
        assert_eq!(page2.tools.len(), 2);
        assert_ne!(page1.tools[0].name, page2.tools[0].name);

        // ToolsSelect reports not_found and did_you_mean suggestions on explicit name misses.
        let selected = ToolsSelect::new()
            .run(
                ctx.clone(),
                json!({"tools": ["echo_tol"], "query": null, "group": null, "limit": null})
                    .to_string(),
                Vec::new(),
            )
            .await
            .unwrap();
        let payload: Json = serde_json::from_str(&selected.content).unwrap();
        assert_eq!(payload["not_found"], json!(["echo_tol"]));
        assert!(
            payload["did_you_mean"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "echo_tool")
        );

        // ToolsSelect with an unknown group does not fall back to arbitrary query results;
        // it reports the unknown group in `not_found`.
        let bad_group = ToolsSelect::new()
            .run(
                ctx.clone(),
                json!({"tools": [], "query": "", "group": "nonexistent_grp", "limit": 0})
                    .to_string(),
                Vec::new(),
            )
            .await
            .unwrap();
        let bad_group_payload: Json = serde_json::from_str(&bad_group.content).unwrap();
        assert_eq!(bad_group_payload["tools"], json!([]));
        assert_eq!(
            bad_group_payload["not_found"],
            json!(["group:nonexistent_grp"])
        );

        // Parameter-name matching boosts tools whose schema properties match the query token.
        let defs = vec![
            FunctionDefinition {
                name: "generic_verbose".into(),
                description: format!("{} {}", "verbose boilerplate ".repeat(40), "token"),
                parameters: json!({"type": "object", "properties": {}}),
                strict: None,
            },
            FunctionDefinition {
                name: "targeted_tool".into(),
                description: "Short focused helper.".into(),
                parameters: json!({"type": "object", "properties": {"expected_sha256": {"type": "string"}}}),
                strict: None,
            },
        ];
        let ranked = rank_search_items(
            &defs,
            "expected_sha256",
            &[("expected_sha256".to_string(), 1)],
            false,
        );
        assert_eq!(ranked, vec!["targeted_tool".to_string()]);
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    #[test]
    fn a_repeat_reminder_fits_within_the_discovery_output_budget() {
        let mut output = json!({"tools": [], "description": "x".repeat(MAX_DISCOVERY_BYTES - 64)});
        let before = output.clone();
        append_proxy_nudge_note(&mut output, &["tool".into()]);
        assert_eq!(output, before);
    }

    #[test]
    fn discovery_and_accumulated_schemas_stay_bounded() {
        let tool = |n: usize| FunctionDefinition {
            name: format!("tool_{n}"),
            description: "x".repeat(10_000),
            parameters: json!({"type":"object"}),
            strict: Some(false),
        };
        let output = bounded_discovery(ToolsOutput {
            tools: (0..100).map(tool).collect(),
            total_tools: 100,
            ..Default::default()
        });
        assert!(serde_json::to_vec(&output).unwrap().len() <= MAX_DISCOVERY_BYTES);
        let mut discovered = DiscoveredTools::default();
        discovered.set_merge_policy(Some(true));
        for n in 0..200 {
            discovered.observe_output(
                TOOLS_SELECT_NAME,
                &json!(ToolsOutput {
                    tools: vec![tool(n)],
                    ..Default::default()
                }),
            );
        }
        let mut request = CompletionRequest::default();
        discovered.merge_into_request(&mut request);
        assert!(serde_json::to_vec(&request.tools).unwrap().len() <= MAX_DISCOVERY_BYTES);
        assert!(request.tools.len() < 200);
        // Schemas beyond the merge budget were still shown to the model, so allowlisted
        // runners must keep accepting calls to them.
        assert!(!request.tools.iter().any(|tool| tool.name == "tool_199"));
        assert!(discovered.contains("tool_199"));
    }
}

#[cfg(test)]
mod tools_call_tests {
    use super::*;
    use crate::{
        engine::EngineBuilder,
        model::{anthropic, gemini, openai},
    };

    fn assert_union_free(value: &Json) {
        match value {
            Json::Object(map) => {
                for key in ["anyOf", "oneOf", "allOf"] {
                    assert!(!map.contains_key(key), "schema must not contain {key}");
                }
                for child in map.values() {
                    assert_union_free(child);
                }
            }
            Json::Array(items) => {
                for child in items {
                    assert_union_free(child);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn tools_call_definition_is_union_free_and_compatible_with_all_adapters() {
        let def = ToolsCall::new().definition();
        assert_eq!(def.name, TOOLS_CALL_NAME);
        assert_eq!(def.strict, None);
        assert_eq!(def.parameters["additionalProperties"], json!(false));
        assert_eq!(def.parameters["required"], json!(["name", "arguments"]));
        assert_eq!(
            def.parameters["properties"]["arguments"]["type"],
            json!("object")
        );
        assert_eq!(
            def.parameters["properties"]["arguments"]["additionalProperties"],
            json!(true)
        );
        assert_union_free(&def.parameters);

        // OpenAI Chat Completions preserves open `arguments` object.
        let chat_tool = openai::ToolDefinition::from(def.clone());
        let chat_json = serde_json::to_value(&chat_tool).unwrap();
        assert_eq!(
            chat_json["function"]["parameters"]["properties"]["arguments"]["additionalProperties"],
            json!(true)
        );
        assert!(chat_json["function"].get("strict").is_none());

        // OpenAI Responses normalizes strict only when `strict == Some(true)`.
        let resp_def = def.clone().normalize_strict_parameters();
        assert_eq!(
            resp_def.parameters["properties"]["arguments"]["additionalProperties"],
            json!(true)
        );
        assert!(!resp_def.strict.unwrap_or_default());

        // Anthropic Messages keeps open `arguments` and leaves strict unset.
        let anth_tool = anthropic::types::Tool::from(def.clone());
        let anth_json = serde_json::to_value(&anth_tool).unwrap();
        assert_eq!(
            anth_json["input_schema"]["properties"]["arguments"]["additionalProperties"],
            json!(true)
        );
        assert!(anth_json.get("strict").is_none());

        // Gemini sends standard JSON Schema via `parametersJsonSchema`.
        let gem_tool = gemini::types::Tool::from(vec![def]);
        let gem_json = serde_json::to_value(&gem_tool).unwrap();
        assert_eq!(
            gem_json["functionDeclarations"][0]["parametersJsonSchema"]["properties"]["arguments"]
                ["additionalProperties"],
            json!(true)
        );
    }

    #[test]
    fn parse_tools_call_payload_normalizes_leniently_and_matches_from_tool_call() {
        // Standard object.
        let (parsed, raw) =
            parse_tools_call_payload(&json!({"name": " echo_tool ", "arguments": {"x": 1}}))
                .unwrap();
        assert!(!raw);
        assert_eq!(parsed.name, "echo_tool");
        assert_eq!(parsed.arguments, json!({"x": 1}));

        // Omitted and null arguments normalize to `{}`.
        let (omitted, raw) = parse_tools_call_payload(&json!({"name": "ping"})).unwrap();
        assert!(!raw);
        assert_eq!(omitted.arguments, json!({}));
        let (null_args, raw) =
            parse_tools_call_payload(&json!({"name": "ping", "arguments": null})).unwrap();
        assert!(!raw);
        assert_eq!(null_args.arguments, json!({}));

        // Stringified JSON object is unwrapped identically in both parser and `from_tool_call`.
        let stringified_call = ToolCall {
            name: "Tools_Call".to_string(),
            args: json!({"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}),
            ..Default::default()
        };
        let from_call = ToolsCallArgs::from_tool_call(&stringified_call).unwrap();
        assert_eq!(from_call.name, "read_file");
        assert_eq!(from_call.arguments, json!({"path": "a.rs"}));

        // Non-JSON string is flagged as raw string (for agents).
        let (raw_str, is_raw) =
            parse_tools_call_payload(&json!({"name": "echo_agent", "arguments": "hello world"}))
                .unwrap();
        assert!(is_raw);
        assert_eq!(raw_str.arguments, json!("hello world"));

        // Empty string normalizes to `{}`.
        let (empty_str, is_raw) =
            parse_tools_call_payload(&json!({"name": "ping", "arguments": "   "})).unwrap();
        assert!(!is_raw);
        assert_eq!(empty_str.arguments, json!({}));

        // Flattened top-level fields are rejected with an actionable example.
        let err =
            parse_tools_call_payload(&json!({"name": "read_file", "path": "a.rs"})).unwrap_err();
        assert!(err.contains("unexpected top-level field(s) [path]"));
        assert!(err.contains("{\"name\": \"read_file\", \"arguments\": {...}}"));

        // Empty name and non-object arguments are rejected.
        assert!(parse_tools_call_payload(&json!({"name": "  ", "arguments": {}})).is_err());
        assert!(parse_tools_call_payload(&json!({"name": "x", "arguments": [1, 2]})).is_err());
        assert!(parse_tools_call_payload(&json!("not an object")).is_err());
        assert!(
            ToolsCallArgs::from_tool_call(&ToolCall {
                name: "other_tool".to_string(),
                args: json!({"name": "x", "arguments": {}}),
                ..Default::default()
            })
            .is_none()
        );
    }

    #[test]
    fn validate_top_level_tool_args_lets_strict_normalized_optional_fields_be_omitted() {
        // `tool_definition` schemas list every property in `required`, so optional
        // fields must stay omittable for proxied calls, which have no strict decoding.
        let read = crate::extension::tool_definition::<crate::extension::fs::ReadFileArgs>(
            "read_file".into(),
            String::new(),
        );
        let required: BTreeSet<&str> = read.parameters["required"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Json::as_str)
            .collect();
        assert_eq!(required, BTreeSet::from(["limit", "path", "start_line"]));
        assert!(validate_top_level_tool_args(&read, &json!({"path": "a.rs"})).is_ok());
        let missing = validate_top_level_tool_args(&read, &json!({"limit": 1})).unwrap_err();
        assert!(
            missing.contains("missing required field(s): [path]"),
            "{missing}"
        );

        let mut nullable = FunctionDefinition {
            name: "read".into(),
            strict: Some(true),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "encoding": {"type": ["string", "null"]},
                    "format": {"type": "string", "default": "text"}
                },
                "required": ["path", "encoding", "format"],
                "additionalProperties": false
            }),
            ..Default::default()
        };
        assert!(validate_top_level_tool_args(&nullable, &json!({"path": "a.rs"})).is_ok());
        nullable.strict = Some(false);
        let missing =
            validate_top_level_tool_args(&nullable, &json!({"path": "a.rs"})).unwrap_err();
        assert!(missing.contains("[encoding, format]"), "{missing}");
        assert!(
            validate_top_level_tool_args(
                &nullable,
                &json!({"path": "a.rs", "encoding": null, "format": "text"})
            )
            .is_ok()
        );
    }

    #[test]
    fn proxy_precheck_accepts_provider_defined_properties() {
        let target = FunctionDefinition {
            name: "provider_tool".into(),
            parameters: json!({
                "type": "object",
                "properties": {"payload": true, "deprecated": false},
                "patternProperties": {"^tag_": {"type": "string"}},
                "additionalProperties": false
            }),
            ..Default::default()
        };
        assert!(
            validate_top_level_tool_args(&target, &json!({"payload": [1], "tag_id": "a"})).is_ok()
        );
        assert!(validate_top_level_tool_args(&target, &json!({"deprecated": null})).is_err());
    }

    #[test]
    fn validate_top_level_tool_args_and_bounded_error_schema() {
        let read = FunctionDefinition {
            name: "read".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": ["integer", "null"]}
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            ..Default::default()
        };
        assert!(validate_top_level_tool_args(&read, &json!({"path": "a.rs"})).is_ok());
        assert!(
            validate_top_level_tool_args(&read, &json!({"path": "a.rs", "limit": null})).is_ok()
        );
        assert!(
            validate_top_level_tool_args(&read, &json!({"path": "a.rs", "limit": 10.0})).is_ok()
        );
        let missing = validate_top_level_tool_args(&read, &json!({})).unwrap_err();
        assert!(missing.contains("missing required field(s): [path]"));
        let bad_type = validate_top_level_tool_args(&read, &json!({"path": 123})).unwrap_err();
        assert!(bad_type.contains("field \"path\""));
        let bad_int = validate_top_level_tool_args(&read, &json!({"path": "a.rs", "limit": 1.5}))
            .unwrap_err();
        assert!(bad_int.contains("field \"limit\""));
        let extra = validate_top_level_tool_args(&read, &json!({"path": "a.rs", "extra": true}))
            .unwrap_err();
        assert!(extra.contains("unknown field(s): [extra]"));

        // Small schema is embedded; oversized schema degrades to a hint.
        let small = attach_schema_to_error("bad args".into(), Some(&read));
        assert_eq!(small.is_error, Some(true));
        assert_eq!(small.output["parameters"], read.parameters);

        let huge = FunctionDefinition {
            parameters: json!({
                "type": "object",
                "description": "x".repeat(MAX_ERROR_SCHEMA_BYTES + 256),
                "properties": {}
            }),
            ..Default::default()
        };
        let large = attach_schema_to_error("bad args".into(), Some(&huge));
        assert!(large.output.get("parameters").is_none());
        assert!(
            large.output["hint"]
                .as_str()
                .unwrap()
                .contains(TOOLS_SELECT_NAME)
        );
    }

    #[test]
    fn compact_output_for_request_drops_call_via_tools_call_when_merged() {
        let mut discovered = DiscoveredTools::default();
        discovered.set_merge_policy(Some(true));
        let mut output = json!({
            "tools": [{
                "name": "echo_tool",
                "description": "echo",
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}}},
                "strict": true
            }],
            "total_tools": 1,
            "call_via_tools_call": ["echo_tool"]
        });
        discovered.observe_output(TOOLS_SELECT_NAME, &output);
        discovered.compact_output_for_request(TOOLS_SELECT_NAME, &mut output, &[]);
        assert!(output.get("call_via_tools_call").is_none());
        assert_eq!(output["tools"][0], json!({"name": "echo_tool"}));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_call_direct_run_fails_closed_outside_runner() {
        let ctx = EngineBuilder::new().mock_ctx();
        let err = ToolsCall::new()
            .run(
                ctx,
                json!({"name": "echo_tool", "arguments": {}}).to_string(),
                vec![],
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("completion runner"));
    }
}
