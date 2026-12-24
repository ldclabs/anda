# Anda Engine Architecture

This document describes the current `anda_engine` runtime architecture from the source code.

The practical center of the system is the `Engine` runtime: it validates callers, creates scoped contexts, dispatches agents and tools, routes model calls, handles tool-call loops, and exposes selected functions to callers.

Preview note: use [markdown-viewer/markdown-viewer-extension](https://github.com/markdown-viewer/markdown-viewer-extension) to preview this document with the embedded HTML architecture diagram and PlantUML sequence diagram rendered.

Source map:

- [`engine.rs`](../anda_engine/src/engine.rs): top-level `Engine`, `EngineBuilder`, exported APIs, management checks, hooks.
- [`context/agent.rs`](../anda_engine/src/context/agent.rs): `AgentCtx`, local and subagent routing.
- [`context/dispatch.rs`](../anda_engine/src/context/dispatch.rs) shares a runner round's allowlist, discovery state and resources with host-composed calls.
- [`context/runner.rs`](../anda_engine/src/context/runner.rs): `CompletionRunner`, `CompletionStream`, queued input and compaction.
- [`context/compaction.rs`](../anda_engine/src/context/compaction.rs): agent-initiated compaction: `SelfCompaction`, the intrinsic `compact_context` call, admission and context-usage notes.
- [`context/base.rs`](../anda_engine/src/context/base.rs): `BaseCtx`, scoped state, cache, store, HTTP, cancellation.
- [`context/tool.rs`](../anda_engine/src/context/tool.rs): built-in discovery and proxy helpers: `tools_groups`, `tools_search`, `tools_select`, and opt-in `tools_call`.
- [`model.rs`](../anda_engine/src/model.rs): `Models` label router, provider adapters, retry and streaming helpers.
- [`subagent.rs`](../anda_engine/src/subagent.rs): reusable subagents, background sessions, compaction and handoff.
- [`memory.rs`](../anda_engine/src/memory.rs): conversation/resource storage and KIP/Cognitive Nexus tools.
- [`extension`](../anda_engine/src/extension.rs): built-in tool libraries such as filesystem, shell, fetch, skills, notes, todos, and memory.

`TodoSession` is a bounded, shared in-memory task list seeded on the runner's
parent context. Handoff preserves its active tasks in a separate bounded
neutral-history message. Optional `NoteContextConfig` loads an agent-scoped note
index once per runner/window, gated by the request offering the local note tool
and the callable allowlist. The index is request-only context, replayed after a
model switch but not added to neutral history. These extensions use existing
tool hooks and object storage; they do not introduce a separate event service.
See [notes and tasks](note-todo.md).

## Runtime View

<style scoped>
.anda-arch{font-family:Inter,Segoe UI,Arial,sans-serif;color:#18202b;background:#f7f9fb;border:1px solid #d9e2ec;border-radius:8px;padding:18px;margin:16px 0;box-shadow:0 10px 28px rgba(24,32,43,.08)}
.anda-arch *{box-sizing:border-box}
.anda-title{font-size:22px;font-weight:760;letter-spacing:0;margin:0 0 4px;color:#101820}
.anda-subtitle{font-size:13px;color:#52606d;margin:0 0 16px}
.anda-layout{display:grid;grid-template-columns:minmax(168px,.75fr) minmax(420px,2.2fr) minmax(190px,.85fr);gap:12px;align-items:stretch}
.anda-panel{background:#ffffff;border:1px solid #d9e2ec;border-radius:8px;padding:10px}
.anda-panel-title{font-size:12px;text-transform:uppercase;letter-spacing:.04em;font-weight:780;color:#52606d;margin-bottom:8px}
.anda-main{display:flex;flex-direction:column;gap:10px}
.anda-layer{border:1px solid #d9e2ec;border-left-width:5px;border-radius:8px;background:#ffffff;padding:10px}
.anda-layer.entry{border-left-color:#3b82f6}
.anda-layer.control{border-left-color:#64748b}
.anda-layer.registry{border-left-color:#22a06b}
.anda-layer.runner{border-left-color:#d97706}
.anda-layer.context{border-left-color:#0f766e}
.anda-layer.model{border-left-color:#b45309}
.anda-layer.storage{border-left-color:#7c3aed}
.anda-layer-title{font-size:14px;font-weight:780;color:#18202b;margin-bottom:8px}
.anda-grid{display:grid;gap:8px}
.anda-grid.two{grid-template-columns:repeat(2,minmax(0,1fr))}
.anda-grid.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.anda-box{background:#f8fafc;border:1px solid #d9e2ec;border-radius:7px;padding:9px;min-height:58px;font-size:12px;line-height:1.35;color:#243b53}
.anda-box strong{display:block;font-size:12.5px;color:#102a43;margin-bottom:3px}
.anda-box small{display:block;color:#627d98}
.anda-pill{display:inline-block;background:#edf2f7;border:1px solid #cbd5e1;border-radius:999px;padding:3px 7px;font-size:11px;color:#334155;margin:2px 3px 2px 0}
.anda-side-list{display:flex;flex-direction:column;gap:7px}
.anda-side-item{border:1px solid #d9e2ec;background:#f8fafc;border-radius:7px;padding:8px;font-size:12px;line-height:1.35;color:#334e68}
.anda-note{margin-top:12px;border-top:1px solid #d9e2ec;padding-top:10px;font-size:12px;color:#52606d}
@media (max-width:900px){.anda-layout{grid-template-columns:1fr}.anda-grid.two,.anda-grid.three{grid-template-columns:1fr}}
</style>
<div class="anda-arch">
<div class="anda-title">Anda Engine Runtime Architecture</div>
<div class="anda-subtitle">Current source-level view: agents, tools, contexts, models, memory, and optional external capabilities.</div>
<div class="anda-layout">
<div class="anda-panel">
<div class="anda-panel-title">Entrypoints</div>
<div class="anda-side-list">
<div class="anda-side-item"><strong>Host apps</strong><br>CLI, HTTP server, bot runtime, or embedded Rust application call the engine API.</div>
<div class="anda-side-item"><strong>Public API</strong><br><span class="anda-pill">agent_run</span><span class="anda-pill">tool_call</span><span class="anda-pill">information</span></div>
<div class="anda-side-item"><strong>Remote callers</strong><br>Clients can discover exported functions and call them through authenticated RPC.</div>
</div>
</div>
<div class="anda-main">
<div class="anda-layer entry">
<div class="anda-layer-title">Engine Boundary</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Engine</strong><small>Owns runtime state, default agent, export lists, hooks, management policy.</small></div>
<div class="anda-box"><strong>EngineBuilder</strong><small>Registers tools, agents, models, store, subagents, and hooks.</small></div>
<div class="anda-box"><strong>EngineCard</strong><small>Publishes exported agent/tool definitions for discovery clients.</small></div>
</div>
</div>
<div class="anda-layer control">
<div class="anda-layer-title">Access Control and Observation</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Management</strong><small>Private, protected, or public visibility; controller and manager principals.</small></div>
<div class="anda-box"><strong>Hooks</strong><small>on_agent_start/end and on_tool_start/end can reject, observe, or transform outputs.</small></div>
<div class="anda-box"><strong>Cancellation</strong><small>Root and child cancellation tokens propagate through contexts and runners.</small></div>
</div>
</div>
<div class="anda-layer registry">
<div class="anda-layer-title">Callable Registries</div>
<div class="anda-grid three">
<div class="anda-box"><strong>AgentSet</strong><small>Local agents, including built-in `tools_groups`, `tools_search`, `tools_select`, `tools_call`, and `subagents_manager`.</small></div>
<div class="anda-box"><strong>ToolSet / ToolProviderSet</strong><small>Static tools and runtime-discovered providers with function definitions, resource tags, and capability groups.</small></div>
<div class="anda-box"><strong>SubAgentSet</strong><small>Subagents routed with the `SA_` prefix, run inline or as background sessions.</small></div>
</div>
</div>
<div class="anda-layer runner">
<div class="anda-layer-title">AgentCtx and CompletionRunner</div>
<div class="anda-grid three">
<div class="anda-box"><strong>AgentCtx</strong><small>Combines BaseCtx with models, tools, agents, subagents, and routing helpers.</small></div>
<div class="anda-box"><strong>CompletionRunner</strong><small>Iterates model turns, executes tool calls, accumulates usage/artifacts, and returns final output.</small></div>
<div class="anda-box"><strong>SubAgent sessions</strong><small>`SA_` workers support blocking calls or background sessions with progress/final hooks.</small></div>
</div>
</div>
<div class="anda-layer context">
<div class="anda-layer-title">BaseCtx Capability Surface</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Scoped state</strong><small>Caller, request meta, elapsed time, typed state extensions, and depth-limited children.</small></div>
<div class="anda-box"><strong>Store and cache</strong><small>Context-path namespaces isolate agent and tool data in object store and cache.</small></div>
<div class="anda-box"><strong>External calls</strong><small>HTTPS through the engine's configured HTTP client.</small></div>
</div>
</div>
<div class="anda-layer model">
<div class="anda-layer-title">Model Routing and Provider Adapters</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Models</strong><small>Label map plus primary model. Labels such as `pro`, `flash`, or `lite` choose provider entries.</small></div>
<div class="anda-box"><strong>Adapters</strong><small>OpenAI-compatible, Anthropic, Gemini, and custom `CompletionFeaturesDyn` providers.</small></div>
<div class="anda-box"><strong>Reliability</strong><small>Request defaults, SSE/NDJSON parsing, bounded retries with backoff, and retryable `ModelError` signals.</small></div>
</div>
</div>
<div class="anda-layer storage">
<div class="anda-layer-title">Optional Extensions and Persistence</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Built-in tools</strong><small>fetch, filesystem, shell, note, skill, todo, and memory tools register like any other tool.</small></div>
<div class="anda-box"><strong>Memory</strong><small>Conversation/resource records in AndaDB; KIP commands backed by Cognitive Nexus.</small></div>
<div class="anda-box"><strong>ObjectStore</strong><small>In-memory by default; local or cloud backends can be supplied.</small></div>
</div>
</div>
</div>
<div class="anda-panel">
<div class="anda-panel-title">External Capabilities</div>
<div class="anda-side-list">
<div class="anda-side-item"><strong>Model providers</strong><br>Completion APIs are reached only through registered model adapters.</div>
<div class="anda-side-item"><strong>HTTP resources</strong><br>Fetch and other outbound calls use the context `HttpFeatures` trait.</div>
<div class="anda-side-item"><strong>Databases</strong><br>AndaDB and Cognitive Nexus are used when memory tools are registered.</div>
</div>
</div>
</div>
<div class="anda-note">Key point: the engine does not require a specific storage backend or model provider to schedule agents. Those are replaceable integrations behind `Store`, model providers, or memory extensions.</div>
</div>

## Request Sequence

```plantuml
@startuml
title Anda Engine agent_run and completion loop
skinparam backgroundColor #FFFFFF
skinparam sequenceArrowColor #334155
skinparam sequenceLifeLineBorderColor #CBD5E1
skinparam sequenceParticipantBorderColor #CBD5E1
skinparam sequenceParticipantBackgroundColor #F8FAFC
skinparam sequenceGroupBorderColor #94A3B8
skinparam sequenceGroupBackgroundColor #F8FAFC
skinparam noteBackgroundColor #FFF7ED
skinparam noteBorderColor #FDBA74
actor Caller
participant "Host API\n(server / CLI / app)" as Host
participant "Engine" as Engine
participant "Management\n+ Hooks" as Guard
participant "AgentCtx\n+ BaseCtx" as Ctx
participant "Agent" as Agent
participant "CompletionRunner" as Runner
participant "Models\nlabel router" as Models
participant "Model adapter\nOpenAI / Anthropic / Gemini" as Model
participant "Tool / Agent\nregistries" as Registry
participant "Local Tool\nor Agent" as Local
participant "SubAgent\nsession runner" as SubSession
Caller -> Host : submit AgentInput
Host -> Engine : agent_run(caller, input)
Engine -> Engine : validate RequestMeta\nnormalize default agent
Engine -> Guard : check_visibility(caller)
Guard --> Engine : visibility accepted
Engine -> Ctx : child_with(caller, agent, label, meta)
Engine -> Guard : on_agent_start(ctx, agent)
Engine -> Agent : run(ctx, prompt, resources)
Agent -> Ctx : completion(req, resources)
Ctx -> Runner : completion_iter(req, resources)
loop until final output, failure, or cancellation
Runner -> Models : resolve(req.model or ctx.label)
Models --> Runner : Model
Runner -> Model : completion(CompletionRequest)
Model --> Runner : AgentOutput\ncontent, usage, raw_history, tool_calls
alt model returned tool_calls
Runner -> Registry : resolve each tool_call name\nlocal or SA_
par each resolved call
alt local tool
Runner -> Ctx : child_base(tool)
Ctx -> Local : Tool::call(BaseCtx, args, selected resources)
Local --> Runner : ToolOutput
else local agent or subagent without session
Runner -> Ctx : child(agent)
Ctx -> Local : Agent::run(AgentCtx, prompt, resources)
Local --> Runner : AgentOutput as ToolOutput
else subagent session mode
Runner -> Local : SubAgent::run(session args)
Local -> SubSession : claim session and spawn background runner
Local --> Runner : ack with session id
SubSession -> Guard : on_background_start
SubSession -> Runner : unbound completion loop
SubSession -> Guard : on_background_progress / on_background_end
end
end
Runner -> Runner : accumulate usage, artifacts, tools_usage\nappend tool outputs to next request
else no tool calls
Runner -> Runner : final_output()
end
opt steering or follow-up queued
Runner -> Runner : insert user content at safe boundary\nprune unanswered tool raw history if needed
end
end
Runner --> Agent : AgentOutput
Agent --> Engine : AgentOutput
Engine -> Guard : on_agent_end(ctx, agent, output)
Guard --> Engine : transformed output
Engine -> Engine : clear provider raw_history
Engine --> Host : AgentOutput
Host --> Caller : response
@enduml
```

## Component Notes

- `Engine` is the public runtime boundary. It enforces exported agent/tool lists for non-manager callers and always exports the default agent.
- `anda_engine_server` validates registry keys against engine identities, authenticates RPC bodies, and releases encoded parameters before awaiting execution. Discovery negotiates JSON/CBOR through `Accept`; caller-bearing responses are not cached. Public engine cards include current exported tool definitions. See the [HTTP and authentication contracts](../anda_engine_server/README.md#http-contract).
- `EngineBuilder` starts with in-memory storage, an anonymous engine principal, an HTTPS-only outbound client, no external model, and built-in discovery/subagent control agents.
- `AgentCtx` is the main scheduling surface. It exposes local tools, dynamic tool providers, local agents, and subagents.
- `CompletionRunner` is iterative. A model turn can return tool calls; the runner executes them and feeds tool outputs into the next model turn. A configurable per-tool output guard (`set_max_tool_output_bytes`, default 128 KiB) bounds oversized model-facing tool text while preserving inline media and full host `ToolCall.result` payloads, and opt-in stale tool output micro-compaction (`set_stale_tool_output_pruning`) folds old, large tool outputs in `req.raw_history` and `req.chat_history` into compact placeholders across all built-in provider wire formats before a full handoff is needed. When the model can call `read_output`, the runner retains the complete text behind these and tool-shortened results (16 MiB, oldest dropped first, moved along on handoff) and names its ID in the notice. A tool stages such a text, and it becomes readable only if its exact shortened view reaches the model after all hooks, so a redacting hook cannot be bypassed. Calls of one response run in the order given by `Tool::effect`: `Mutating` calls run alone and in place, and the `ReadOnly` and `Undeclared` calls between them overlap. `tools_call` takes the effect of its target, and MCP annotations count only under `McpConcurrency::ReadOnlyParallel`. `AgentOutput::tools_stats` reports per-tool calls, errors, truncation, model-facing bytes and time. Long-running runners can compact oversized history into a continuation handoff and resume from that summary. Pending tool outputs are summarized with the history; pending request input, queued follow-up/steering, and the implicit context move to the replacement runner instead. A summary is committed only after validation, so failure leaves the original runner available for retry. When the compaction interrupted work the model had not finished (tool outputs folded into the summary) and nothing else is queued, the replacement runner resumes with `COMPACTION_CONTINUE_PROMPT`. Streams deliver queued input before committing normal completion and end after a failed step.
- Agent-initiated compaction (`set_self_compaction`) splits the decision from the mechanism. The model decides: from usage notes the runner adds once usage passes `notice_percent`, and from what the latest request still needs, it calls the runner-intrinsic `compact_context` with a handoff it writes itself. The runner admits it: only as the sole call of its response and above `min_percent`; otherwise the reason goes back as a tool error. The host executes it: an admitted request makes `needs_compaction_with` true, and `handoff` uses the model's text instead of a summary turn, re-delivering the latest user input verbatim when the model compacted before acting on it. The call is intercepted rather than registered as a `Tool`, because tools see only `BaseCtx`, whose state nested runners share. The usage note is a trailing request-history message, so it reaches the raw history but never the neutral `chat_history`. The forced 80% threshold and host overflow recovery remain the backstop.
- `tools_groups`, `tools_search`, `tools_select`, and `tools_call` are registered built-in agents in `AgentSet` (and reserved against shadowing by custom tools or dynamic providers). `tools_groups` returns a compact directory of visible capability bundles with tokenized keyword filtering; `tools_search` ranks callables with length-normalized description scoring plus parameter-name and group metadata boosts, and returns names with one-line descriptions, leaving schemas to `tools_select`, and pages `*` with `offset`/`limit`; `tools_select` expands one group or exact names into schemas and reports `not_found` + `did_you_mean` hints when requested names miss; `tools_call` is omitted from wildcard listings (`names == None`) and opted into explicitly by name so discovered callables can be invoked without mutating `CompletionRequest::tools` on models that do not natively activate `tool_additions`. Inside a runner, `CallableDispatch` unwraps `tools_call` before execution so resources, typed hooks, multimodal `ToolPresentation` outputs, and cancellation behave identically to direct calls while enforcing both `tools_call` and target permissions; direct `Engine::agent_run("tools_call", ...)` outside a runner fails closed. Both direct and proxied calls surface visible `did_you_mean` suggestions on missing tool names and attach bounded target schemas on argument errors for single-turn self-healing. On `AgentOutput`, `tool_calls` and `chat_history` keep the outer wire name `tools_call` (matching provider `call_id` pairing; use `ToolsCallArgs::from_tool_call` to unwrap), whereas `tools_usage` credits the resolved target callable. Note that proxy invocation trades away provider-side `strict` constrained decoding for the target's arguments; lightweight top-level pre-checking and bounded error-time schema attachment mitigate argument errors. A handoff drops the discovery outputs, so the replacement runner sends the schemas of the tools called through `tools_call` (up to 16 KiB) after the summary; they stay out of `chat_history` and out of the declared tools, whose cached prefix stays valid.
- `BaseCtx` creates namespace-scoped child contexts. Agent paths use `a_<agent>`, tool paths use `t_<tool>`, and all store/cache operations are resolved under that path. A namespace receives its in-memory cache on the first write or initialization.
- `Models` routes by label first and then falls back to the primary/default model. Provider-specific names stay inside adapter configuration.
- Conversation history has two views, and the distinction is load-bearing. `chat_history` (`Vec<Message>` of `ContentPart`) is the provider-neutral view that gets persisted and crosses the RPC boundary. `raw_history` (`Vec<Json>`) holds the provider's own message JSON verbatim and exists so per-turn opaque state — Anthropic `thinking.signature`, Gemini `thoughtSignature` — survives a reasoning round without being modelled in `ContentPart`. Each turn the runner appends the response's `raw_history` onto the request's and clears `chat_history`; every adapter sends `raw_history` before the converted `chat_history`. The engine clears it at the RPC boundary, so it is scoped to one in-process round. A resumed conversation replays from `chat_history` alone and legitimately has no provider intermediate state — adapters must tolerate that rather than emit a block the provider rejects. A runner with `set_transient_inline_data(true)` treats inline attachment bytes as task-scoped: they never enter `chat_history`, and `CompletionFeaturesDyn::prune_inline_media` replaces them in `raw_history` with a text note when the runner goes idle or the task is stopped.
- A runner can install a single-use `TextObserver` for provisional assistant text during foreground inference. Built-in streaming adapters emit text as complete SSE events arrive. They exclude structured reasoning and tool arguments. Retries start a new preview. A later tool call can invalidate text already shown.
- Completion adapters reject unfinished streams before returning an `AgentOutput` to the runner. The shared request retry policy handles these failures. Gemini preserves signed Part boundaries in native history while joining adjacent text fragments in the neutral view. OpenAI and Anthropic assign paired IDs to ID-less neutral tool histories before conversion, leaving existing IDs and native history unchanged. Provider parameter and schema checks happen before sending the request; see the [adapter behavior](../anda_engine/README.md#models).
- `SubAgentManager` turns persisted or temporary `SubAgent` definitions into callable `SA_<name>` agents. Long-running subagent sessions are keyed by caller principal, host-created root scope, and session ID. Runtime identities retain root/parent ownership; per-turn completion events are separate from session closure. Root-scoped admission and budgets are shared through context state. Optional idle checkpoints restore neutral history under current host capabilities; audit recording remains separate. See [subagent lifecycle](subagents.md). They use hooks with consistent task IDs to push progress and final output; priority stop/cancel controls interrupt pending work.
- Memory is an extension layer. Conversation/resource storage uses AndaDB collections in a database the host opens, flushes periodically and closes, and persistent knowledge operations are exposed as KIP tools backed by Cognitive Nexus.
- `HttpFeatures::https_call` is the outbound HTTP path of agent and tool contexts; model providers and MCP sessions use their own clients. The engine checks each URL (HTTPS unless `with_allow_http` is set, no embedded userinfo) before handing it to the client set with `EngineBuilder::with_http_client`.
- `anda_engine_server` authenticates callers with bearer CWTs signed by trusted Ed25519 keys, its only supported credential; the `sub` claim becomes the caller principal. See the [authentication contract](../anda_engine_server/README.md#authentication-contract).


## Workspace execution and editing

`extension::workspace` exposes opt-in registration bundles. `coding_tools` combines
`ShellCommandTool`, `ShellSessionTool`, and `ApplyPatchTool` for the same local
workspace. Read/search/list operations remain shell commands in this bundle.
`readonly_file_tools` (`read_file`, `search_file`, `search_content`) and
`file_tools` (adding `edit_file` and `write_file`) support hosts that do not
grant shell execution. Existing `ShellTool`, filesystem tools and
provider-neutral core contracts remain available; no default engine export or
management permission is broadened.

Session execution is an optional capability on `shell::Executor`. `NativeRuntime`
owns admission, scoped lookup, output buffers, a capped raw log, process deadlines,
and retention. Host-installed `ShellSessionScope` capabilities propagate through
context state; RPC metadata cannot create one. Lookups additionally verify engine,
caller and agent. Input and polling on one process are serialized; different
sessions can run concurrently. As with the legacy shell, hooks publish start,
progress and completion only for commands still running after the foreground
wait, with bounded hook waits so supervision stays responsive. Scoped
cancellation and runtime teardown stop processes. On Unix, session completion
terminates descendants remaining in the launched shell's process group before
draining output. The legacy shell path keeps its previous background lifecycle
for compatibility.

An optional immutable `SandboxPolicy` transforms both legacy and session launches
into platform-sandboxed commands. macOS uses Seatbelt and Linux uses bubblewrap;
unsupported or unavailable backends fail closed. Platform runtime files, declared
roots and networking are explicit host policy. Tool arguments cannot grant more
permissions. Application approval UX, secret configuration and remote execution
remain outside this extension. PTY allocation is opt-in on Unix; the native Windows
executor uses pipes, and Windows process isolation requires a custom executor.

Filesystem reads use opened, validated regular-file handles and bound actual bytes.
Cooperating edit/write/patch calls share bounded lock stripes. Unix writes use a
pinned directory descriptor for temporary creation and atomic rename; Windows
pins directory handles and validates reparse points and link counts. Patch parsing,
path resolution, exact matching, encoding, size limits and optional SHA-256
preconditions are validated before commit. All involved stripes are acquired in
stable order. Each file replacement is atomic; multi-file operations can partially
succeed and report which operations committed. Neither these locks nor optimistic
version checks are a transaction against external editors or shell commands.


## Skill catalogs

`extension::skill::SkillManager` owns a single published registry: immutable catalog
entries and their unambiguous delegated callables are replaced under one lock. Root/path
identities are distinct from frontmatter names and callable names. Host filters apply
before precedence and conflict resolution. Publication retains sessions only for the same
winning identity; renames, deletions and vanished roots remove old registrations.

A serialized refresh scans bounded directory trees, reads files through the shared
no-follow file access layer, parses frontmatter and optional `agents/openai.yaml`, then
publishes a generation with bounded diagnostics. No unbounded parse cache or per-read
whole-tree scan is retained. Hosts explicitly reload or invalidate after file notifications;
known reads validate the selected document and sidecar, and missing names trigger reload.
Incomplete scans publish verified entries and expose errors/truncation to the host.

The static `skills` tool group contains pageable `skills_list` and package-contained
`skills_read`, whose description carries the resident catalog. Resource cursors bind identity,
metadata and content fingerprints and always recheck current admission. Responses are
bounded after JSON serialization; resident catalogs shorten descriptions before omitting
entries. Tools use normal discovery, schema merging, typed hooks and cancellation, without
adding special completion history or a dynamic tool provider. Host snapshots expose
presentation, explicit-only selection policy and dependency preflight metadata. None of
these metadata fields expands the caller's execution permissions or installs providers.

See [the engine skill guide](../anda_engine/README.md#skill-catalogs-and-resources) for
limits, refresh semantics and integration details.

## MCP catalog and result lifecycle

Each MCP registration owns connection/refresh locks, catalog authority, call
concurrency, and cancellation. Fetches retain their registration identity until
publication, which checks both registration and session identity. A cancelled
fetch restores dirty state. Published raw tool metadata is retained alongside
model definitions; local names remain stable for the registration lifetime.
Calls refresh dirty catalogs, revalidate the captured route, and hold catalog
authority through execution. Removal cancels old work; disconnect retires queued
work while allowing requests already sent to finish.

MCP transport/lifecycle and protocol decoding remain in rmcp. Byte readers and
an HTTP backend bound input before decoding; pagination and model presentations
have separate budgets. The runner writes `ToolOutput.model_output` into the
existing neutral tool-output history envelope while retaining full raw results
for callers. Adapters preserve tool IDs and project supported media within the
tool response, with text fallback for unsupported API/model combinations.

The bounded stdio reader wraps a child managed through rmcp's process wrappers.
Dropping the session guard terminates its Unix process group or Windows Job
Object. HTTP OAuth applies an optional issuer pin before metadata discovery.
Credential restoration and step-up scope selection both require the stored
issuer to match the authorization server's issuer or token endpoint.

Application callbacks supply optional elicitation; resource methods use explicit
server/URI selection. Approval UX, secret expansion, persistent credential stores
and launch policy remain outside the MCP protocol layer. No full conversation
history is sent to MCP servers. See [MCP integration](../MCP_INTEGRATION.md).
