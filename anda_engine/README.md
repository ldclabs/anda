# anda_engine

![License](https://img.shields.io/crates/l/anda_engine.svg)
[![Crates.io](https://img.shields.io/crates/d/anda_engine.svg)](https://crates.io/crates/anda_engine)
[![Test](https://github.com/ldclabs/anda/actions/workflows/test.yml/badge.svg)](https://github.com/ldclabs/anda/actions/workflows/test.yml)
[![Docs.rs](https://docs.rs/anda_engine/badge.svg)](https://docs.rs/anda_engine)
[![Latest Version](https://img.shields.io/crates/v/anda_engine.svg)](https://crates.io/crates/anda_engine)

Runtime engine for [Anda](https://github.com/ldclabs/anda), a Rust framework for building autonomous AI agents.

`anda_engine` implements the runtime behind the traits and data contracts in [`anda_core`](https://github.com/ldclabs/anda/tree/main/anda_core). It wires together agent execution, tool dispatch, model providers, persistent storage, hooks, and built-in extensions.

Full API documentation is available on [docs.rs][docs].

## What It Provides

`anda_engine` is designed as the embeddable runtime layer for applications that host Anda agents.

- Agent and tool registration with scoped execution contexts.
- Direct agent runs and direct tool calls with cancellation support.
- Label-based model routing with a primary model.
- Built-in model adapters for OpenAI-compatible APIs, Anthropic, and Gemini.
- Object storage backed by the `object_store` ecosystem.
- Persistent memory tools built on AndaDB, Cognitive Nexus, and KIP.
- Hook APIs for observing and transforming agent and tool execution.
- Workspace tools for filesystem access, shell execution, web fetch, notes, skills, todos, and search.
- MCP client support with versioned catalogs, stable routes, input/output budgets, configurable concurrency/deadlines, OAuth refresh coordination, and opt-in elicitation/resources.

## Installation

```sh
cargo add anda_engine
```

The crate has no default optional features.

```toml
[dependencies]
anda_engine = "0.23"
```

## Quick Start

The example below builds an explicitly public demo engine with the built-in `EchoEngineInfo` agent. Engines remain private by default. The same example is runnable with `cargo run -p anda_engine --example quick_start`. Real applications usually register their own `anda_core::Agent` and `anda_core::Tool` implementations.

```rust
use anda_core::AgentInput;
use anda_engine::{
    ANONYMOUS,
    engine::{AgentInfo, EchoEngineInfo, Engine},
    management::{BaseManagement, Visibility},
};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let echo_info = AgentInfo {
        handle: "echo".to_string(),
        name: "Echo Agent".to_string(),
        description: "Returns engine metadata as JSON.".to_string(),
        ..Default::default()
    };

    // This demo explicitly permits anonymous callers; engines default to private.
    let engine = Engine::builder()
        .with_management(Arc::new(BaseManagement {
            controller: ANONYMOUS,
            managers: Default::default(),
            visibility: Visibility::Public,
        }))
        .register_agent(Arc::new(EchoEngineInfo::new(echo_info)), None)?
        .build("echo".to_string())
        .await?;

    let output = engine
        .agent_run(
            ANONYMOUS,
            AgentInput::new("echo".to_string(), "hello".to_string()),
        )
        .await?;

    println!("{}", output.content);
    Ok(())
}
```

## Core Concepts

### Engine

`Engine` is the top-level runtime. It owns registered agents, tools, models, hooks, storage, management policy, and the engine principal.

Use `EngineBuilder` to configure an engine, then call `build(default_agent)` to initialize tools and agents. The selected default agent is automatically exported.

- `with_id(principal)` sets the engine principal, which is also the controller of
  the default private policy. Without it the engine is anonymous, and the
  anonymous principal never has manager access; supply `with_management` instead.
- `with_http_client(client)` sets the `reqwest` client behind `https_call` on agent
  and tool contexts, including `fetch`. The default client is HTTPS-only with a
  10 second connect and a 120 second total timeout. Only `https://` URLs without
  embedded userinfo are accepted; `with_allow_http(true)` also accepts `http://`
  for local development.

### Contexts

Agents receive `AgentCtx`; tools receive `BaseCtx`. Contexts carry caller identity, request metadata, cancellation tokens, scoped cache and storage, shared state, and HTTP calls.

Context namespaces are derived from agent and tool names so cache and object storage remain isolated between components.
`Engine::ctx_with` and `Engine::base_ctx_with` apply the same engine ID,
user-name and visibility checks as direct RPC execution.

A host can install `RequestToolCatalog` in the request's `BaseCtx` to expose a
scoped provider, filter discovery and check execution policy. Policy callbacks
receive lowercase callable names, including routing prefixes. Tools composing
other calls can retrieve `CallableDispatch` from their own context and pass
that context to `call`. The handle shares the runner's resource pool and
discovery state for the current round and accepts contexts from the same
request and caller. The composing tool can include the nested calls' usage
and artifacts in its own output.

Subagent sessions are isolated by caller, host-created `SubAgentScope`, worker,
and alias. Install the same scope clone to continue a root task across engine
entry contexts. Use `get_session_in_scope` and `session_details_in_scope` for
model-facing access; legacy caller-only lookups are host administration helpers.
Turn-completion hooks and bounded event waits are independent of session closure.
Typed messages distinguish queued notifications from tasks that wake idle workers.
Shared limits govern residency, concurrent inference, queues and optional budgets.
Idle checkpoints and explicit provider-neutral handoffs are opt-in host capabilities.
See [subagent lifecycle and migration](../docs/subagents.md) and the runnable
[subagent_sessions example](examples/subagent_sessions.rs).

`CompletionStream` preserves follow-up and steering input submitted while a
model step is pending, and ends after it yields an error. Context compaction
moves pending and queued input to the replacement runner; a failed compaction
leaves the original runner usable, and a compaction that interrupted unfinished
tool work resumes it with `COMPACTION_CONTINUE_PROMPT`.

`set_self_compaction(Some(SelfCompaction::default()))` lets the model compact its
own context. It is meant for runners whose host checks `needs_compaction_with`
before every step, as subagent sessions do. The runner offers an intrinsic
`compact_context` call and reports usage in short request-only notes from
`notice_percent` (default 50%). The model calls it at a task or phase boundary
with a handoff it writes itself. Accepted requests (sole call, usage at least
`min_percent`, default 30%) make `needs_compaction_with` return `true`, and
`handoff` then uses the model's text instead of a summary turn. Stop/cancel controls interrupt pending
subagent work; native shell cancellation cleans up the process tree and output
readers.

A long-lived runner can send attachment bytes for one task only:
`set_transient_inline_data(true)` keeps `InlineData`, `data:` `FileData`, and inline
tool media out of the neutral `chat_history`, and the provider raw history replaces them
with a short note once the runner goes idle or its task is stopped. Send a
reference alongside the bytes so the attachment can be found later.

For multi-step visual tasks, `set_tool_media_window(Some(ToolMediaWindow::default()))`
keeps up to six inline attachments in model requests. The seventh replaces the oldest
four with omission notes, keeping the prefix stable between batches. This also bounds
handoff summary requests and leaves the host's saved messages intact.
`add_tools` offers more tool definitions mid-session without forgetting the
tools the model discovered, unlike `set_tools`.

`CompletionRunner` also applies a configurable per-tool output guard
(`set_max_tool_output_bytes`, default `Some(128 KiB)`) that head+tail truncates
oversized model-facing tool text while preserving `ToolPresentation.media` and
leaving full host outputs intact in `ToolCall.result`. Register
`extension::output::ReadOutputTool` and offer `read_output` to let the model page
through or search the complete text behind a shortened result. The runner keeps up to
16 MiB of such text in memory. For long multi-step
sessions, `set_stale_tool_output_pruning(Some(StaleToolOutputPruning::default()))`
enables micro-compaction that folds large, older tool results in request
history into compact placeholders before a full `handoff` is needed. The most
recent results are retained in provider request order, including neutral tool
messages appended after raw history. Discovery results use their own schema
budget. Merging keeps `not_found` and `did_you_mean` available to the next turn.

Tool calls of one response overlap unless a tool declares otherwise. A call whose
`Tool::effect` is `ToolEffect::Mutating` runs alone and in the order the model asked, so
an edit never races a test run in the same response. The built-in tools declare
their effect; custom tools are `Undeclared` and overlap as before. `AgentOutput::tools_stats`
reports calls, errors, truncated results, model-facing bytes and elapsed time per tool.

Agent dependencies supplied by dynamic providers are verified after provider
initialization during engine build. Exact `SA_` callable names can be used when
requesting definitions.


### Models

`Models` is a thread-safe model registry. You can register concrete `Model` values under labels such as `primary`, `pro`, `flash`, or `lite`. Agents can route requests by label while applications remain free to change provider-specific model names.

Built-in provider adapters include:

- `openai`: Responses API for model names starting with `gpt`, otherwise Chat Completions.
- `openai-response`: Explicit Responses API selection for any model name.
- `anthropic`: Anthropic Messages API completion.
- `gemini`: Google Gemini completion.

Custom providers can implement `CompletionFeaturesDyn` and be wrapped with `Model::with_completer`.

For a provisional text preview, call `runner.set_text_observer(Some(callback))`
before the next foreground inference. The callback runs inline and must stay
non-blocking. Each streaming attempt emits `CompletionText::Start`, including
retries. Buffer `Delta` text only until `Suppress` or the next `Start`. Treat
previews as disposable. Use the validated `AgentOutput` for history, usage,
actions and completion. The callback excludes compaction and tool execution.
Custom adapters can emit events with `model::observe_completion_text` inside
the observed request.

Completion adapter behavior:

- Chat Completions sends `max_completion_tokens` for an explicit output budget.
  A default request template containing only `max_tokens` opts into the legacy
  field for compatible endpoints; DeepSeek model names also use that field.
- Responses always uses streaming transport and `store: false`, then returns
  the aggregated `AgentOutput`. Its `with_stream` setting is retained for source
  compatibility but has no effect. Non-empty stop sequences return an error.
- Incomplete streams return retryable errors. Chat accepts an explicit finish
  reason or `[DONE]` (for compatible providers omitting the reason); Gemini
  requires a finish reason or prompt blocking; Anthropic requires both a stop
  reason and `message_stop`.
- Anthropic maps minimal/low effort to `low`, and medium/high/max to their
  corresponding API values; on a DeepSeek model, which thinks unless told not
  to, minimal sends `thinking: {"type": "disabled"}` instead.
- Gemini uses `generateContent` and defaults to `gemini-4-hydrogen`. Minimal
  and low effort map to `LOW`, medium to `MEDIUM`, high to `HIGH`, and max to
  `XHIGH` for every model. Choose high for models whose highest supported
  level is `HIGH`, such as Gemini 4 Carbon.
  Use a default request template for other provider-specific settings.
  `ThinkingConfig::thinking_budget` is signed so `-1` can request dynamic
  thinking.
- Anthropic maps `tool_choice_required` to `tool_choice: any`. Claude Opus 5.5,
  Claude Sonnet 5.5, and Claude Fable 5.1 reject forced tool choice with a 400,
  so leave it unset for those models and name the tool in the prompt instead.
- Anthropic forwards `FunctionDefinition::strict` and closes objects in strict
  tool and output schemas while preserving optional properties. A strict tool
  whose schema uses unsupported constraints (including numeric bounds and
  string lengths, such as `minimum: 0` on unsigned integers) is sent as a
  regular tool with its schema unchanged. In an output schema, such
  constraints return a local error rather than being discarded.
- The runner reports the tools that joined a conversation since the request
  behind its raw history in `CompletionRequest::tool_additions`. Models that
  report `CompletionFeaturesDyn::supports_tool_additions` activate discovered
  tools natively while preserving the cached prompt prefix: for `deepseek-flash`
  at max effort the Anthropic adapter declares them with `defer_loading: true`
  after the initial tools and activates them from a system `tool_addition`
  message (beta `mid-conversation-tool-changes-2026-07-01`). Native activation
  sets the merge policy to `Some(true)`, including for tools discovered on an
  earlier turn, so they stay declared across model and effort changes. Below
  max effort the model often answers that an activated tool does not exist, so those
  requests report `supports_tool_additions = false`. `CompletionModel::with_tool_additions`
  switches this for other models; Anthropic's own API accepts no system
  messages. For models without native mid-conversation activation, callers can
  opt into the built-in `tools_call` proxy by declaring it on the calling turn.
  Wildcard `None` listings omit it. The proxy invokes discovered callables
  without changing `CompletionRequest::tools`. Discovery outputs advertise
  executable, undeclared targets via `call_via_tools_call`. Selecting a
  suggested target again adds a reminder, but neither `tools_search` nor
  `tools_select` changes `CompletionRequest::tools` while the proxy is active,
  so the cached prompt prefix survives repeated discovery. Use
  `set_merge_discovered_tools(Some(true))` to force merging instead. Argument or
  lookup errors attach bounded target schemas or visible `did_you_mean` suggestions.
  Proxied calls trade away provider-side `strict` decoding for target arguments;
  `AgentOutput.tool_calls` keeps the wire name `tools_call` (parse with
  `ToolsCallArgs::from_tool_call`) while `AgentOutput.tools_usage` credits the
  resolved target callable.
- Chat audio inputs must contain inline WAV/MP3 data. Remote audio/file URLs
  return errors; use Responses for remote file inputs. Video is sent as a
  `video_url` part for compatible providers; OpenAI itself rejects it.
  Anthropic inline PDFs use Base64 regardless of whether their bytes are UTF-8.
- OpenAI and Anthropic pair missing tool-call IDs when replaying neutral
  history, including repeated calls to the same function. Existing IDs,
  provider-native `raw_history`, and results whose calls exist only in
  `raw_history` remain intact.

### Tools and Extensions

The `extension` module provides reusable tools for common agent capabilities:

- `fetch`: HTTP fetching with HTML-to-Markdown/text extraction, byte-offset pagination over one kept response, and native image/audio media presentation.
- `output`: `read_output`, which reads or searches the complete text behind a shortened tool result.
- `fs`: workspace-scoped file read, write, edit, path search (`search_file`), content search (`search_content`), and multi-file patch (`apply_patch`) tools.
- `shell`: native or sandboxed shell command execution and interactive sessions with ANSI sanitization and head+tail previews.
- `mcp`: MCP servers as runtime-discovered tool providers with head+tail presentation truncation and labeled untrusted remote hints.
- `note`: per-agent persistent notes with bounded ID reads, listings, case-insensitive multi-term search, and `ids`-based deletion.
- `skill`: file-backed skills with bounded discovery, multi-term search, immutable catalog generations, stable identities, package resource listings/reads, optional static catalog descriptions, and optional delegated execution.
- `todo`: validated session tasks with `read`, `set`, `update`, and `delete` operations plus bounded recovery after handoff.

Notes have an opt-in context index; task changes use existing typed hooks with an optional explanation. See [notes and tasks](../docs/note-todo.md) for pagination, limits, context lifecycle, and Rust API migration.

Filesystem tools enforce configured workspace roots. A native shell's working directory alone does not confine the process: use an isolated host or opt into `NativeRuntime::with_sandbox`. Shell commands receive a restricted environment; only allowlisted host variables and explicitly configured keys are forwarded. Configured environment keys are normalized case-insensitively on Windows.

Use `extension::workspace::coding_tools` for a coding agent: it registers `shell`, `shell_session`, and `apply_patch`, with no redundant read/search tools. `readonly_file_tools` registers `read_file`, `search_file`, and `search_content`; `file_tools` registers `read_file`, `edit_file`, `write_file`, `search_file`, and `search_content` for hosts without a shell. Existing tools remain available individually.

Built-in strict extensions omit numeric and length bounds unsupported by Anthropic strict mode. They emit bounded `ToolPresentation` views alongside typed results for hooks and host code. If an `after_tool_call` hook changes the typed payload and leaves the derived view unchanged, the runner uses the rewritten payload. Hooks can supply a replacement `model_output` to customize the view.

`search_content` scans text files up to 2 MiB. It honors `.gitignore` unless `include_ignored` is true or the call names an ignored path itself, and reports the entries and files it left out. Matches are grouped by file, long-line previews show the match, and overlapping context is displayed once. For larger files use `read_file` with a positive `limit` and continue from `next_start_line`; line numbers begin at one everywhere.

The coding bundle uses `ShellCommandTool` in place of the legacy `ShellTool` (both have the name `shell`; do not register both). Its `CommandArgs` supports a scoped `cwd`, a wait duration separate from the process deadline, and a combined stdout/stderr preview budget. Optional stdin and Unix PTYs require host opt-in through `SessionLimits`. Shell selection is host-controlled through `NativeShell`; login profiles are not enabled. Legacy `ExecArgs`, `ExecOutput`, custom `Executor` implementations, and `ShellTool` remain source-compatible. The new session methods on `Executor` default to unsupported.

Before dispatching session tools, the host must install a `ShellSessionScope::new()` in parent context state. Reuse that capability only for the same conversation on subsequent turns. Sessions are also checked against the engine, verified caller, and agent; request metadata is not an authorization source. A session retains its launch runtime policy; changing runtime sandbox, shell, environment inheritance, log directory or session limits invalidates and cancels old sessions. No approval UI or persistent permission grants are implemented by the tool. Argument hooks are typed on the session tools' own types (`ShellCommandToolHook` and `ShellSessionToolHook`). An approval gate installed as `ShellToolHook` for the legacy tool keeps gating `shell` after the switch: its `before_tool_call` sees the legacy fields (`command`, `env_keys`, `background`) just before execution and its rewrites apply, and its `after_tool_call` sees the legacy part of the result. It does not gate `shell_session`, whose `write` needs host-enabled stdin. `ShellToolHook` and `DynToolJsonHook` also receive background events.

Session execution defaults to a 20-second foreground wait (capped by `SessionLimits::max_yield_time`, default 60s; ending early only when the process exits), a 10-minute total runtime limit, a 32KiB combined output preview (25% head / 75% tail aligned on line boundaries, minimum request 128 bytes), 1MiB capture per stream, and a 32MiB combined log quota. Host limits cap caller requests. Output preserves the beginning and tail; `omitted_bytes` distinguishes a non-complete preview, while `log_complete` separately describes raw-log completeness. The log keeps raw chunks in arrival order and labels each switch between stdout and stderr. `shell_session` provides poll (default 5s wait), write, close_stdin, stop, list (with command preview, cwd, elapsed time, and exit code), and bounded log reads by byte offset, `tail`, or case-insensitive `query` filter. The schema omits disabled `stdin` and `tty` parameters. With stdin disabled, `shell_session` also omits `input`, `write`, and `close_stdin`. PTYs combine both streams, and close_stdin is only supported for pipes. A write timeout or cancellation can leave a partially sent input; callers must not blindly retry it.

The default registry retains at most 64 sessions and refuses new launches when all slots are active. Completed sessions expire after five minutes or are evicted to admit a new command; expiration cleanup is lazy on the next session operation. Logs are deleted when their session is released. Dropping the runtime cancels retained sessions, so run a call in a directory the host authorized separately on `NativeRuntime::for_workspace`, which shares the runtime's sessions and policy, rather than on a new runtime. On Windows, session processes start without a console window. Request cancellation also propagates to its processes. On Unix, when the launched shell exits, the session terminates descendants still in its process group. Use `background: true` to keep a supervised command running instead of appending `&`. Legacy shell raw-output files retain their previous caller-managed cleanup behavior, and legacy background commands retain their existing lifecycle; use the session bundle when total runtime limits and polling are required.

`apply_patch` accepts JSON containing a `patch` string, optional `dry_run`, and optional `expected_versions` (path and original SHA-256 or a prefix of at least 12 digits, or `missing`). For a dry run, use each source path and its `original_sha256` as the next call’s `expected_versions` entries. It supports `*** Add File`, `*** Delete File`, `*** Update File`, `*** Move to`, `@@` chunks, and `*** End of File`. Exact context must identify one location. Insertion-only unified hunks with an old range of `-N,0` insert after N original lines. Plain `@@` insertions append. Ambiguous matches and overwriting add/move targets are rejected. The patch is bounded to 1MiB input, 32 source files, 256 chunks per file, 200,000 lines per updated file, a 64MiB prepared byte budget, and a 32KiB diff preview. Existing encoding and LF/CRLF line endings are preserved. All files are prevalidated and locked before the first write; writes are atomic per file, not transactional across files. Commit failures return `is_error`, per-operation `applied` flags, and an explanation; a failed move can leave a written destination. SHA checks detect stale edits but are not an OS compare-and-swap against external writers.

The shared filesystem layer serializes cooperating writes across tool instances, uses validated file handles and limits ordinary reads, writes, and edits to 10 MiB. Windowed text reads support files up to 100 MiB and omit the full-file hash. Unix traversal and replacement use directory descriptors and no-follow operations. Windows checks file handles for reparse points and hardlink counts and pins parent directories during access. Locks do not serialize arbitrary shell scripts or external editors. Metadata workspace hints only prioritize permitted roots; they do not revoke access to the other configured roots.

`SandboxPolicy::workspace(root)` is an optional, host-owned process policy with explicit read/write roots and network denied by default. macOS uses `/usr/bin/sandbox-exec`; Linux requires `/usr/bin/bwrap` and user-namespace support. Common OS runtime paths are readable. Linux provides a private `/tmp`; on macOS, explicitly grant a dedicated scratch directory and configure `TMPDIR` when needed. Paths outside grants are unavailable, so build caches and SDKs may need explicit host grants. Missing or failing backends never trigger an unrestricted retry. Windows currently requires a custom isolated `Executor`; the built-in sandbox constructor fails there. Sandbox enforcement does not add application approval workflows or destination-level network filtering.

A compilable registration and polling example is available in [`examples/workspace_tools.rs`](examples/workspace_tools.rs):

```sh
cargo run -p anda_engine --example workspace_tools
```

### Skill catalogs and resources

Register `SkillManager::tools()` for `skills_list` and `skills_read`, a normal
`skills` capability group. See
[`examples/skills.rs`](examples/skills.rs) for a runnable registration example.
The manager does not grant filesystem writes, shell execution, or install dependencies.
To expose skills declaring `execution: subagent`, additionally insert the same
`Arc<SkillManager>` into `engine.sub_agents_manager()`; inline remains the default.

- `skills_list({"query":null,"cursor":null})` returns at most 20 compact identities
  per page. Pass `next_cursor` back until it is null. Queries match whitespace-separated
  terms across names and descriptions; an exact name or ID also finds explicit-only skills.
- `skills_read({"skill":"my-skill","resource":null,"cursor":null})` reads
  `SKILL.md` (returning `total_bytes` and, on page 0, a bounded list of bundled
  non-hidden package `resources`). Use an ID from the list to distinguish duplicate names. Set
  `resource` to a package-relative text path such as `references/guide.md`.
  Read every page of an instruction document before acting on it. Changed content,
  package metadata, or resource identity invalidates a continuation; restart without
  a cursor. Reads revalidate current admission even when a cursor is supplied.
- The description of `skills_read` carries a bounded catalog of the loaded skills, so
  the model knows them without a search. Call
  `SkillManager::with_embed_catalog_in_description(false)` when you want the tool
  definition to stay static across skill reloads for prompt-prefix cache stability.

`catalog()` returns immutable host metadata, a generation and structured diagnostics.
Generation is unchanged by an identical reload. `reload()` / `load()` rescan membership;
`invalidate()` is a cheap hook for a host-owned filesystem watcher and causes the next
async list/read to refresh. Concurrent lazy refreshes coalesce. Reads revalidate the
selected `SKILL.md` and sidecar; a missing name also triggers a scan. Creating a duplicate
or changing an unrelated file requires invalidation/reload. Synchronous catalog and
callable lookups use the last published generation. Refreshing a completion request's
resident tool definitions remains the caller's responsibility; there is no background
watcher or automatic history rewrite.

Root order determines name precedence. Duplicate names inside the winning root have no
name-based reader or callable; each admitted copy remains readable by ID. Rejected copies
are filtered before resolving precedence. IDs are opaque hashes of the canonical file
location and survive frontmatter renames and root reordering; moving a file changes its ID.
Only unchanged winning identities retain live delegated sessions. A renamed/deleted skill
or a vanished root cannot leave a stale callable after reload. Scan failures omit
unverified files and report diagnostics rather than silently keeping their old callables.
Existing names retain `skill_*` callables; names longer than 58 characters use a stable
`skillh_*` hash so all valid 64-character skill names fit the function-name contract.

Defaults are: 6 descendant directory levels, 2,000 directories and 20,000 entries per root;
1,024 skill files and 32 MiB decoded skill/sidecar content across roots; 512 KiB per
`SKILL.md`, 32 KiB per sidecar, and 1 MiB per bundled text resource. Hidden descendant
directories and directory symlinks are not traversed. Configured root aliases are resolved
before use; descendant symlinks, hardlinks, nonregular files, and parent/path escapes are
rejected on the opened file handle. Actual bytes and decoded text are both bounded.
`SkillLimits` configures scan limits, an 8,000-byte resident catalog budget, and a
32 KiB serialized JSON response budget, within documented hard ceilings in the builder.
Descriptions are shortened before catalog entries are omitted. Host-supplied custom
introductory tool descriptions and hook-rewritten outputs are outside these budgets.

Optional `agents/openai.yaml` sections override corresponding frontmatter `metadata`
sections. Malformed or oversized sidecars reject the skill with a diagnostic, so a broken
explicit-only policy cannot silently become permissive. Supported text metadata includes
`interface.display_name`, `interface.short_description`, and `interface.default_prompt`;
`metadata.short-description` is also supported. UI hints are not automatically executed.

```yaml
policy:
  allow_implicit_invocation: false
interface:
  short_description: Publish a release when explicitly requested.
dependencies:
  tools:
    - type: tool
      value: shell
    - type: mcp
      value: releases
```

Explicit-only policy hides automatic catalog/definition listings; exact selection is still
possible. It is not an authorization boundary. `SkillFilter` controls actual admission.
`SkillSummary::preflight` compares dependencies with host-approved tool and provider name
sets and returns missing requirements. Unknown dependency kinds remain missing. Dependency
metadata never installs, connects, or grants a capability; launcher, OAuth and approval UX
belong to the application. `allowed-tools` continues to constrain delegated callables;
including `tools_select` also allows subsequent discovery under the completion runner's
existing rules. Inline skills retain the calling agent's permissions.

`SkillsListHook` and `SkillsReadHook` observe/customize ordinary tool calls.
The read hook includes the resolved skill identity, resource and content fingerprint, so
hosts can record usage without forwarding conversation history. Old catalog snapshots are
metadata only and do not authorize later reads. Existing copies of already running
subagents are not cancelled by removing their catalog entries; hosts own session shutdown.

### Memory

The `memory` module stores conversations, resources, artifacts, usage, steering messages, and follow-up messages. It uses AndaDB collections and exposes KIP-backed tools for persistent agent memory through the Cognitive Nexus.

The host opens the database and must also flush it periodically and close it on
shutdown. Every write is durable when its call returns, so neither the memory API
nor a Nexus commit flushes; without a periodic flush the next open has to read
again everything written since the last one, and keeps getting slower:

```rust
let stop = CancellationToken::new();
let flusher = tokio::spawn({
    let (db, stop) = (db.clone(), stop.clone());
    async move { db.auto_flush(stop, Duration::from_secs(30)).await }
});
// On shutdown, once the engine has stopped writing. This also closes the database.
stop.cancel();
flusher.await?;
```

The public memory API uses `anda_db` 0.15, `anda_kip` 0.17 and
`anda_cognitive_nexus` 0.18. Update them alongside `anda_engine` 0.23 when passing
their Rust types to or from the engine. Opening a store installs the updated
bundled KIP 2.0 Schema Packages (and upgrades pre-0.15 `anda_db` stores as they
are opened and written); older releases cannot reopen them afterwards, so back up
first.

Give models the narrow tools: `list_previous_conversations`, `search_conversations`,
`read_conversation`, `get_resource_content` and, when they may change a conversation,
`control_conversation`. A search shows the matching messages with their numbers, and
`read_conversation` uses zero-based message offsets. `MemoryTool` (`memory_api`) puts the same
operations behind one call for client applications.

Conversation listings return a continuation cursor when the index contains an
older page. Expiration removes whole hour buckets preceding the cutoff hour
and propagates database errors to the caller.

### Hooks

Engine-level hooks can observe or transform agent and tool execution. Typed hooks can be attached through context state for specific extensions, including background task lifecycle events.

`SingleThreadHook` is included for applications that want to limit each caller to one active prompt at a time.

## Security Notes

- Engines are private by default. Configure `Management` when exposing an engine to external callers.
- Direct agent and tool calls validate request metadata and engine identity.
- Only exported agents and tools appear in `Engine::information` and are available to non-manager callers.
- Filesystem tools resolve paths under the configured workspace and reject unsafe writes through symlinks or multiply linked files.
- Shell output is truncated in responses when it exceeds the inline limit; full output can be written to a temporary file.

## Related Crates

- [`anda_core`](https://github.com/ldclabs/anda/tree/main/anda_core): core traits, request/response types, messages, resources, and tool schemas.
- [`anda_engine_server`](https://github.com/ldclabs/anda/tree/main/anda_engine_server): HTTP server for exposing one or more engines.

## Development

Useful checks while working on this crate:

```sh
cargo check -p anda_engine
cargo test -p anda_engine --lib
cargo clippy -p anda_engine --all-targets -- -D warnings
```

## License

Copyright © 2026 [LDC Labs](https://github.com/ldclabs).

`ldclabs/anda` is licensed under the MIT License. See the [MIT license][license] for the full license text.

## Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in `anda` by you, shall be licensed as MIT, without any
additional terms or conditions.

[docs]: https://docs.rs/anda_engine
[license]: ./../LICENSE-MIT

### MCP runtime policies

Use `McpServerConfig` constructors, then configure `limits`, `timeouts`,
`concurrency`, `required`, and `startup`. Stdio forwards only platform essentials
plus explicit `env` by default (`inherit_env = true` restores full inheritance).
Releasing a session terminates its Unix process group or Windows Job Object.
Both HTTP OAuth flows support `expected_issuer` to pin the authorization server.
Credential stores must retain `StoredCredentials.issuer` to reuse grants and
carry forward scopes when requesting additional permissions.
`routes()` preserves original tool metadata; `server_statuses()` is observational.
Raw MCP outputs remain auditable while the runner uses bounded
`ToolOutput::model_output` presentations, including supported images in tool
responses. Elicitation needs both a handler and per-server opt-in (covering
legacy requests, MRTR tool/resource rounds, and in-task `tasks/update`);
resource APIs (including `resources/directory/read`) and SEP-2640 MCP Skills
(`list_skills`, `get_skill`, `read_skill_resource`) are separately opt-in. See
[MCP_INTEGRATION.md](../MCP_INTEGRATION.md) for defaults, migration notes,
lifecycle guarantees, model compatibility, and an example.
