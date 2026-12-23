//! Built-in tool and agent extensions.
//!
//! Extensions are optional building blocks that can be registered with an
//! [`EngineBuilder`](crate::engine::EngineBuilder) or used directly in tests.
//! They cover common runtime needs such as web fetching, workspace filesystem
//! access, shell execution, notes, skills, and todos.
//!
//! # Key Components
//! - [`tool_definition`] and [`hooked_call`]: the shared tool-call protocol
//!   every built-in tool goes through (derived schema, hook wiring,
//!   cancellation gate, error policy).
//! - [`fetch`]: HTTP fetching and resource loading.
//! - [`fs`]: workspace-scoped file read, write, search, and edit tools.
//! - [`mcp`]: dynamic tool provider for external MCP servers.
//! - [`note`]: lightweight per-agent note storage.
//! - [`output`]: reading back tool output the model received shortened.
//! - [`shell`]: shell command execution via a pluggable [`shell::Executor`]
//!   runtime (the host [`shell::NativeRuntime`] by default).
//! - [`skill`]: file-backed skill loading and lifecycle management.
//! - [`mod@todo`]: session-scoped task tracking for long-running agents.
//!
//! # Tool protocol
//!
//! The built-in tools share one calling convention, owned by this module:
//!
//! - **Schema**: `definition()` derives the parameter schema from the typed
//!   arguments via [`tool_definition`] with `strict: Some(true)`. Field
//!   descriptions come from doc comments on the argument structs; enum values
//!   and defaults on plain `String` fields are declared with
//!   `#[schemars(extend(...))]`. Instance-dependent details (for example
//!   descriptions computed from runtime configuration) are patched onto the
//!   returned definition (see the shell tool).
//! - **Hooks**: [`hooked_call`] and its internal presentation-aware variant wrap execution with the
//!   [`DynToolHook`] found on [`BaseCtx`] state:
//!   `before_tool_call` may rewrite the arguments, `after_tool_call` may
//!   rewrite the output. When a hook replaces the typed result without updating
//!   its derived presentation, the runner sees the rewritten result.
//! - **Cancellation**: a call whose context token is already cancelled fails
//!   inside [`hooked_call`] before the hook or the tool body execute.
//!   Long-running loops should still poll
//!   [`StateFeatures::cancellation_token`] cooperatively (see the search
//!   tool).
//! - **Error policy**: a tool body returns `Err` only when no meaningful
//!   typed output exists (the runner then feeds `{"error": ...}` with
//!   `is_error` to the model). A domain failure that still has a useful typed
//!   output returns `Ok` with [`ToolOutput::is_error`] set to `Some(true)` so
//!   hooks and providers see both the structured payload and the failure
//!   signal (see the note and shell tools).
//!
//! Truncation signals deliberately stay per-tool: inline-content cuts
//! (`read_file.truncated`), aborted scans (`search_file.scan_truncated`),
//! in-band stream markers plus `raw_output_path` (`shell`), and hard size
//! errors (`fetch`) describe genuinely different conditions, and folding them
//! into one field would lose that meaning. Tools without a way to page their own
//! output hand the full text to [`output`] instead.

use anda_core::{
    BoxError, ByteBufB64, FunctionDefinition, Json, StateFeatures, ToolMedia, ToolOutput,
    ToolPresentation, gen_schema_for,
};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer};
use std::{future::Future, ops::Range};

use crate::{
    context::BaseCtx,
    hook::{DynToolHook, ToolHook},
};

pub mod fetch;
pub mod fs;
pub mod mcp;
pub mod note;
pub mod output;
pub mod shell;
pub mod skill;
pub mod todo;
pub mod workspace;

/// Maximum decoded binary bytes embedded as inline model media in a built-in tool response.
pub(crate) const MAX_INLINE_MEDIA_BYTES: usize = 5 * 1024 * 1024;

/// Clip a matched line around the hit, including when it is far beyond the first screen.
pub(crate) fn match_preview(line: &str, hit: Range<usize>, limit: usize) -> String {
    let Range { start, end } = match_preview_range(line, hit, limit);
    let prefix = if start > 0 { "…" } else { "" };
    let suffix = if end < line.len() { "…" } else { "" };
    format!("{prefix}{}{suffix}", &line[start..end])
}

/// The part of `line` that [`match_preview`] shows.
pub(crate) fn match_preview_range(line: &str, hit: Range<usize>, limit: usize) -> Range<usize> {
    if line.len() <= limit {
        return 0..line.len();
    }
    let width = limit - 2 * "…".len();
    let left = width.saturating_sub(hit.len()) / 2;
    let start = line.ceil_char_boundary(hit.start.saturating_sub(left).min(line.len() - width));
    start..line.floor_char_boundary((start + width).min(line.len()))
}

/// Builds a strict [`FunctionDefinition`] from a typed argument schema.
///
/// The parameter schema is derived from `A` via [`gen_schema_for`], so the
/// argument struct (doc comments, `#[schemars(...)]` attributes) is the single
/// source of truth for the wire schema. Pure range/length keywords that strict
/// providers such as Anthropic reject (`minimum`, `maximum`, `minLength`, etc.)
/// are stripped from schema nodes (runtime validation enforces them instead),
/// keeping built-in tools eligible for strict constrained decoding everywhere.
/// Tools whose schema has instance-dependent parts mutate `parameters` on the
/// returned definition.
pub fn tool_definition<A: JsonSchema>(name: String, description: String) -> FunctionDefinition {
    let mut parameters = gen_schema_for::<A>();
    strip_strict_unsupported_bounds(&mut parameters);
    FunctionDefinition {
        name,
        description,
        parameters,
        strict: Some(true),
    }
}

/// Removes schema bounds rejected by strict structured-output/tool decoders
/// (for example `minimum: 0` emitted by `schemars` for unsigned Rust integers).
/// Literal `default`, `const`, and `enum` payloads are never modified.
pub(crate) fn strip_strict_unsupported_bounds(schema: &mut Json) {
    let Some(map) = schema.as_object_mut() else {
        return;
    };

    for key in [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
    ] {
        map.remove(key);
    }
    if map
        .get("minItems")
        .is_some_and(|value| !matches!(value.as_u64(), Some(0 | 1)))
    {
        map.remove("minItems");
    }

    for key in ["properties", "$defs", "definitions", "patternProperties"] {
        if let Some(Json::Object(children)) = map.get_mut(key) {
            for child in children.values_mut() {
                strip_strict_unsupported_bounds(child);
            }
        }
    }
    for key in ["items", "additionalProperties", "not", "if", "then", "else"] {
        if let Some(child) = map.get_mut(key)
            && child.is_object()
        {
            strip_strict_unsupported_bounds(child);
        }
    }
    for key in ["allOf", "anyOf", "oneOf", "prefixItems"] {
        if let Some(Json::Array(children)) = map.get_mut(key) {
            for child in children {
                strip_strict_unsupported_bounds(child);
            }
        }
    }
}

/// Returns whether `mime` is a bounded inline image or audio type supported by
/// provider adapters inside [`ToolPresentation::media`].
pub(crate) fn is_supported_inline_media_mime(mime: &str) -> bool {
    let normalized = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    normalized.len() <= 128
        && (matches!(
            normalized.as_str(),
            "image/png" | "image/jpeg" | "image/webp" | "image/gif"
        ) || normalized.starts_with("audio/"))
}

/// Builds a [`ToolPresentation`] carrying inline media when `mime_type` and
/// `bytes` fit within provider media support and [`MAX_INLINE_MEDIA_BYTES`].
pub(crate) fn inline_media_presentation(
    text: String,
    mime_type: &str,
    bytes: Vec<u8>,
) -> Option<ToolPresentation> {
    if bytes.is_empty()
        || bytes.len() > MAX_INLINE_MEDIA_BYTES
        || !is_supported_inline_media_mime(mime_type)
    {
        return None;
    }
    let normalized_mime = mime_type
        .split(';')
        .next()
        .unwrap_or(mime_type)
        .trim()
        .to_ascii_lowercase();
    Some(ToolPresentation {
        text,
        media: vec![ToolMedia {
            mime_type: normalized_mime,
            data: ByteBufB64(bytes),
        }],
    })
}

/// Deserializes `null` as `T::default()` alongside normal values.
///
/// Strict schemas mark optional fields as nullable (`["string", "null"]`, etc.)
/// so models can pass `null` instead of dummy empty values; this helper keeps
/// typed Rust fields ergonomic without breaking existing struct definitions.
pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Runs a tool body under the shared tool-call protocol.
///
/// In order: fails fast when `ctx` is already cancelled, applies the
/// [`DynToolHook<I, O>`] found on `ctx` state (`before_tool_call` rewrites the
/// arguments), executes `run`, then gives `after_tool_call` the chance to
/// rewrite the output. See the [module docs](self) for the full protocol.
pub async fn hooked_call<I, O, F, Fut>(
    ctx: &BaseCtx,
    args: I,
    run: F,
) -> Result<ToolOutput<O>, BoxError>
where
    I: Send + Sync + 'static,
    O: Send + Sync + 'static,
    F: FnOnce(I) -> Fut,
    Fut: Future<Output = Result<ToolOutput<O>, BoxError>> + Send,
{
    let (args, hook) = prepare_call(ctx, args).await?;
    let output = run(args).await?;
    match hook {
        Some(hook) => hook.after_tool_call(ctx, output).await,
        None => Ok(output),
    }
}

async fn prepare_call<I, O>(
    ctx: &BaseCtx,
    args: I,
) -> Result<(I, Option<DynToolHook<I, O>>), BoxError>
where
    I: Send + Sync + 'static,
    O: Send + Sync + 'static,
{
    if ctx.cancellation_token().is_cancelled() {
        return Err("call was cancelled".into());
    }

    let hook = ctx.get_state::<DynToolHook<I, O>>();
    let args = match &hook {
        Some(hook) => hook.before_tool_call(ctx, args).await?,
        None => args,
    };

    Ok((args, hook))
}

/// A precomputed view must not bypass a hook that filters the typed result.
/// Compare only when a hook and a derived presentation are both present.
pub(crate) async fn presented_call<I, O, F, Fut>(
    ctx: &BaseCtx,
    args: I,
    run: F,
) -> Result<ToolOutput<O>, BoxError>
where
    I: Send + Sync + 'static,
    O: serde::Serialize + Send + Sync + 'static,
    F: FnOnce(I) -> Fut,
    Fut: Future<Output = Result<ToolOutput<O>, BoxError>> + Send,
{
    let (args, hook) = prepare_call(ctx, args).await?;
    let output = run(args).await?;
    let Some(hook) = hook else {
        return Ok(output);
    };
    let Some(view) = output.model_output.clone() else {
        return hook.after_tool_call(ctx, output).await;
    };
    let original = serde_json::to_vec(&output.output)?;
    let mut result = hook.after_tool_call(ctx, output).await?;
    if result.model_output.as_ref() == Some(&view)
        && serde_json::to_vec(&result.output)? != original
    {
        result.model_output = None;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineBuilder;
    use crate::extension::{
        fetch::FetchWebResourcesTool,
        fs::{EditFileTool, ReadFileTool, SearchContentTool, SearchFileTool, WriteFileTool},
        note::NoteTool,
        shell::{ExecArgs, ExecOutput, Executor, ShellTool},
        skill::{SkillManager, SkillsListTool, SkillsReadTool},
        todo::TodoTool,
    };
    use anda_core::{Json, Tool};
    use async_trait::async_trait;
    use serde_json::json;
    use std::{collections::HashMap, path::PathBuf, sync::Arc};

    struct StubRuntime {
        workspace: PathBuf,
    }

    #[async_trait]
    impl Executor for StubRuntime {
        fn name(&self) -> &str {
            "stub"
        }

        fn workspace(&self) -> &PathBuf {
            &self.workspace
        }

        fn shell(&self) -> &str {
            "sh"
        }

        async fn execute(
            &self,
            _ctx: BaseCtx,
            _input: ExecArgs,
            _envs: HashMap<String, String>,
        ) -> Result<ExecOutput, BoxError> {
            unreachable!("definition-only test")
        }
    }

    fn extension_tool_definitions() -> Vec<FunctionDefinition> {
        let dir = std::env::temp_dir();
        vec![
            FetchWebResourcesTool::new().definition(),
            ReadFileTool::new(dir.clone()).definition(),
            EditFileTool::new(dir.clone()).definition(),
            WriteFileTool::new(dir.clone()).definition(),
            SearchFileTool::new(dir.clone()).definition(),
            SearchContentTool::new(dir.clone()).definition(),
            fs::ApplyPatchTool::new(dir.clone()).definition(),
            shell::ShellCommandTool::new(
                Arc::new(StubRuntime {
                    workspace: dir.clone(),
                }),
                vec![],
            )
            .definition(),
            shell::ShellSessionTool::new(Arc::new(StubRuntime {
                workspace: dir.clone(),
            }))
            .definition(),
            TodoTool::new().definition(),
            NoteTool::new().definition(),
            ShellTool::new(
                Arc::new(StubRuntime {
                    workspace: dir.clone(),
                }),
                HashMap::new(),
                None,
            )
            .definition(),
            output::ReadOutputTool.definition(),
            tool_definition::<crate::memory::ReadConversationArgs>(
                crate::memory::ReadConversationTool::NAME.into(),
                "Read a conversation".into(),
            ),
            tool_definition::<crate::memory::ConversationControlArgs>(
                crate::memory::ConversationControlTool::NAME.into(),
                "Control a conversation".into(),
            ),
            SkillsListTool::new(Arc::new(SkillManager::new(dir.clone()))).definition(),
            SkillsReadTool::new(Arc::new(SkillManager::new(dir))).definition(),
        ]
    }

    /// Rejects the schema-union keywords strict function-calling providers do
    /// not accept. Nullable fields must derive as flat type unions (e.g.
    /// `"type": ["string", "null"]`) instead.
    fn assert_union_free(tool: &str, value: &Json) {
        match value {
            Json::Object(map) => {
                for key in ["anyOf", "oneOf", "allOf"] {
                    assert!(
                        !map.contains_key(key),
                        "tool {tool}: derived schema contains {key}"
                    );
                }
                for child in map.values() {
                    assert_union_free(tool, child);
                }
            }
            Json::Array(items) => {
                for child in items {
                    assert_union_free(tool, child);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn extension_tool_definitions_are_strict_and_union_free() {
        let definitions = extension_tool_definitions();
        assert_eq!(definitions.len(), 17);

        for definition in definitions {
            let tool = &definition.name;
            assert_eq!(definition.strict, Some(true), "tool {tool}");
            assert_eq!(
                definition.parameters["type"],
                json!("object"),
                "tool {tool}"
            );
            assert_eq!(
                definition.parameters["additionalProperties"],
                json!(false),
                "tool {tool}"
            );

            let mut properties: Vec<&str> = definition.parameters["properties"]
                .as_object()
                .unwrap_or_else(|| panic!("tool {tool}: missing properties object"))
                .keys()
                .map(String::as_str)
                .collect();
            let mut required: Vec<&str> = definition.parameters["required"]
                .as_array()
                .unwrap_or_else(|| panic!("tool {tool}: missing required array"))
                .iter()
                .map(|value| value.as_str().unwrap())
                .collect();
            properties.sort_unstable();
            required.sort_unstable();
            assert_eq!(
                required, properties,
                "tool {tool}: strict schemas require every property"
            );

            assert_union_free(tool, &definition.parameters);

            // Every built-in strict extension tool must also pass Anthropic's
            // strict schema normalization without silently degrading `strict`.
            let mut anthropic_schema = definition.parameters.clone();
            crate::model::anthropic::normalize_output_schema(&mut anthropic_schema).unwrap_or_else(
                |err| panic!("tool {tool}: rejected by Anthropic strict mode: {err}"),
            );
        }

        // Verify all additional built-in strict agents/tools (discovery, compaction, subagent)
        // also satisfy union-free Anthropic strict normalization.
        use crate::context::{ToolsGroups, ToolsSearch, ToolsSelect};
        use crate::subagent::{SubAgent, SubAgentManager};
        use anda_core::Agent;
        let extra_strict_defs = vec![
            ToolsSearch::new().definition(),
            ToolsSelect::new().definition(),
            ToolsGroups::new().definition(),
            crate::context::SelfCompaction::default().definition(),
            SubAgent {
                name: "helper".into(),
                description: "Helper".into(),
                instructions: "Help.".into(),
                ..Default::default()
            }
            .definition(),
            SubAgentManager::default().definition(),
            tool_definition::<crate::memory::GetResourceContentArgs>(
                crate::memory::GetResourceContentTool::NAME.into(),
                "Get resource".into(),
            ),
            tool_definition::<crate::memory::ListConversationsArgs>(
                crate::memory::ListConversationsTool::NAME.into(),
                "List conversations".into(),
            ),
            tool_definition::<crate::memory::SearchConversationsArgs>(
                crate::memory::SearchConversationsTool::NAME.into(),
                "Search conversations".into(),
            ),
        ];
        for def in extra_strict_defs {
            assert_eq!(def.strict, Some(true), "extra strict def {}", def.name);
            assert_union_free(&def.name, &def.parameters);
            let mut schema = def.parameters.clone();
            crate::model::anthropic::normalize_output_schema(&mut schema).unwrap_or_else(|err| {
                panic!("def {}: rejected by Anthropic strict: {err}", def.name)
            });
        }

        // Common upfront agent tool bundles must stay within Anthropic's request-wide
        // strict caps (<=20 tools, <=24 optional params, <=16 union parameters) so no
        // tool in the bundle silently loses strict constrained decoding.
        let dir = std::env::temp_dir();
        let stub = Arc::new(StubRuntime {
            workspace: dir.clone(),
        });
        let bundles: [(&str, Vec<FunctionDefinition>); 3] = [
            (
                "coding_tools + todo + fetch + discovery",
                vec![
                    fs::ApplyPatchTool::new(dir.clone()).definition(),
                    shell::ShellCommandTool::new(stub.clone(), vec![]).definition(),
                    shell::ShellSessionTool::new(stub).definition(),
                    TodoTool::new().definition(),
                    FetchWebResourcesTool::new().definition(),
                    ToolsGroups::new().definition(),
                    ToolsSearch::new().definition(),
                    ToolsSelect::new().definition(),
                ],
            ),
            (
                "file_tools + todo + note + fetch",
                vec![
                    ReadFileTool::new(dir.clone()).definition(),
                    SearchFileTool::new(dir.clone()).definition(),
                    SearchContentTool::new(dir.clone()).definition(),
                    EditFileTool::new(dir.clone()).definition(),
                    WriteFileTool::new(dir.clone()).definition(),
                    TodoTool::new().definition(),
                    NoteTool::new().definition(),
                    FetchWebResourcesTool::new().definition(),
                ],
            ),
            (
                "file_tools + skills_list + skills_read + subagents",
                vec![
                    ReadFileTool::new(dir.clone()).definition(),
                    SearchFileTool::new(dir.clone()).definition(),
                    SearchContentTool::new(dir.clone()).definition(),
                    EditFileTool::new(dir.clone()).definition(),
                    WriteFileTool::new(dir.clone()).definition(),
                    SkillsListTool::new(Arc::new(SkillManager::new(dir.clone()))).definition(),
                    SkillsReadTool::new(Arc::new(SkillManager::new(dir))).definition(),
                    SubAgentManager::default().definition(),
                ],
            ),
        ];
        for (label, defs) in bundles {
            let mut total = crate::model::anthropic::StrictCost::default();
            for def in defs {
                let mut schema = def.parameters.clone();
                let cost = crate::model::anthropic::normalize_output_schema(&mut schema)
                    .unwrap_or_else(|err| panic!("bundle {label}, tool {}: {err}", def.name));
                total = total.plus(cost);
            }
            assert!(
                total.within_caps(),
                "bundle `{label}` exceeded Anthropic strict request caps"
            );
        }
    }

    #[test]
    fn built_in_tools_declare_what_a_call_changes() {
        use anda_core::ToolEffect::{Mutating, ReadOnly};
        let dir = std::env::temp_dir();
        let stub = Arc::new(StubRuntime {
            workspace: dir.clone(),
        });
        let none = json!({});
        for (effect, expected) in [
            (ReadFileTool::new(dir.clone()).effect(&none), ReadOnly),
            (SearchFileTool::new(dir.clone()).effect(&none), ReadOnly),
            (SearchContentTool::new(dir.clone()).effect(&none), ReadOnly),
            (EditFileTool::new(dir.clone()).effect(&none), Mutating),
            (WriteFileTool::new(dir.clone()).effect(&none), Mutating),
            (fs::ApplyPatchTool::new(dir).effect(&none), Mutating),
            (FetchWebResourcesTool::new().effect(&none), ReadOnly),
            (
                shell::ShellCommandTool::new(stub.clone(), vec![]).effect(&none),
                Mutating,
            ),
        ] {
            assert_eq!(effect, expected);
        }

        // Tools with several operations go by the one the call asks for, and by the default
        // or the cautious answer when it is missing.
        let session = shell::ShellSessionTool::new(stub);
        for (args, expected) in [
            (json!({"action": "poll"}), ReadOnly),
            (json!({"action": "read_log"}), ReadOnly),
            (json!({"action": "write"}), Mutating),
            (json!({"action": "stop"}), Mutating),
            (json!({}), Mutating),
        ] {
            assert_eq!(session.effect(&args), expected, "{args}");
        }
        for (args, expected) in [
            (json!({"op": "read"}), ReadOnly),
            (json!({"op": null}), ReadOnly),
            (json!({"op": "set"}), Mutating),
            (json!({"op": "delete"}), Mutating),
        ] {
            assert_eq!(TodoTool::new().effect(&args), expected, "{args}");
            assert_eq!(NoteTool::new().effect(&args), expected, "{args}");
        }
    }

    #[test]
    fn nullable_enum_args_derive_flat_type_unions() {
        let todo = TodoTool::new().definition().parameters;
        assert_eq!(todo["properties"]["op"]["type"], json!(["string", "null"]));
        assert_eq!(
            todo["properties"]["op"]["enum"],
            json!(["read", "set", "update", "delete", null])
        );
        assert_eq!(todo["properties"]["op"]["default"], json!("read"));
        assert_eq!(
            todo["properties"]["items"]["type"],
            json!(["array", "null"])
        );
        assert_eq!(
            todo["properties"]["items"]["items"]["properties"]["status"]["enum"],
            json!(["pending", "in_progress", "completed", "cancelled", null])
        );

        let note = NoteTool::new().definition().parameters;
        assert_eq!(
            note["properties"]["op"]["enum"],
            json!(["read", "list", "search", "set", "upsert", "delete", null])
        );
        assert_eq!(
            note["properties"]["items"]["items"]["properties"]["content"]["type"],
            json!(["string", "null"])
        );
    }

    #[test]
    fn instance_dependent_schema_patches_apply() {
        let shell = ShellTool::new(
            Arc::new(StubRuntime {
                workspace: std::env::temp_dir(),
            }),
            HashMap::new(),
            None,
        )
        .definition()
        .parameters;
        assert!(
            shell["properties"]["env_keys"]["description"]
                .as_str()
                .unwrap()
                .contains("environment variable")
        );
        assert!(
            shell["properties"]["background"]["description"]
                .as_str()
                .unwrap()
                .contains("background")
        );

        let dir = std::env::temp_dir();
        let skill = SkillsReadTool::new(Arc::new(SkillManager::new(dir.clone()))).definition();
        assert!(skill.description.contains(&dir.display().to_string()));
    }

    struct RewritingHook;

    #[async_trait]
    impl ToolHook<String, String> for RewritingHook {
        async fn before_tool_call(&self, _ctx: &BaseCtx, args: String) -> Result<String, BoxError> {
            Ok(format!("{args}+before"))
        }

        async fn after_tool_call(
            &self,
            _ctx: &BaseCtx,
            output: ToolOutput<String>,
        ) -> Result<ToolOutput<String>, BoxError> {
            Ok(ToolOutput::new(format!("{}+after", output.output)))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn hooked_call_applies_the_hook_and_gates_on_cancellation() {
        let ctx = EngineBuilder::new().mock_ctx().base;

        // No hook registered: the body runs and its output passes through.
        let output = hooked_call(&ctx, "args".to_string(), |args| async move {
            Ok(ToolOutput::new(format!("{args}+run")))
        })
        .await
        .unwrap();
        assert_eq!(output.output, "args+run");

        // With a hook: arguments are rewritten before the body, output after.
        ctx.set_state(DynToolHook::new(
            Arc::new(RewritingHook) as Arc<dyn ToolHook<String, String>>
        ));
        let output = hooked_call(&ctx, "args".to_string(), |args| async move {
            Ok(ToolOutput::new(format!("{args}+run")))
        })
        .await
        .unwrap();
        assert_eq!(output.output, "args+before+run+after");

        // An already-cancelled context fails before the hook or the body run.
        ctx.cancellation_token().cancel();
        let err = hooked_call(&ctx, "args".to_string(), |_args: String| async move {
            unreachable!("the body must not run on a cancelled context")
                as Result<ToolOutput<String>, BoxError>
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("cancelled"));
    }
}
