# Anda Engine 架构

本文基于当前 `anda_engine` 源码描述运行时架构。

当前引擎的实际核心是 `Engine` 运行时：校验调用者、创建隔离上下文、调度 agents 和 tools、路由模型请求、处理模型返回的 tool calls，并把需要暴露的函数发布给调用方。

预览提示：建议使用 [markdown-viewer/markdown-viewer-extension](https://github.com/markdown-viewer/markdown-viewer-extension) 预览本文档，以正确渲染内嵌 HTML 架构图和 PlantUML 时序图。

源码索引：

- [`engine.rs`](../anda_engine/src/engine.rs)：顶层 `Engine`、`EngineBuilder`、导出 API、管理策略、hooks。
- [`context/agent.rs`](../anda_engine/src/context/agent.rs)：`AgentCtx`、本地与 subagent 路由。
- [`context/runner.rs`](../anda_engine/src/context/runner.rs)：`CompletionRunner`、`CompletionStream`、输入队列与压缩。
- [`context/base.rs`](../anda_engine/src/context/base.rs)：`BaseCtx`、隔离 state、cache、store、HTTP、cancellation。
- [`context/tool.rs`](../anda_engine/src/context/tool.rs)：内置发现与代理助手：`tools_groups`、`tools_search`、`tools_select` 以及显式按名启用的 `tools_call`。
- [`model.rs`](../anda_engine/src/model.rs)：`Models` 标签路由、provider adapters、重试和 streaming 解析。
- [`subagent.rs`](../anda_engine/src/subagent.rs)：可复用 subagents、后台 sessions、compaction 和 handoff。
- [`memory.rs`](../anda_engine/src/memory.rs)：conversation/resource 存储和 KIP/Cognitive Nexus tools。
- [`extension`](../anda_engine/src/extension.rs)：内置工具库，例如 filesystem、shell、fetch、skills、notes、todos、memory。

## 运行时视图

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
<div class="anda-subtitle">当前源码视角：agents、tools、contexts、models、memory，以及可选外部能力。</div>
<div class="anda-layout">
<div class="anda-panel">
<div class="anda-panel-title">入口</div>
<div class="anda-side-list">
<div class="anda-side-item"><strong>宿主应用</strong><br>CLI、HTTP server、bot runtime，或嵌入式 Rust 应用调用 engine API。</div>
<div class="anda-side-item"><strong>公开 API</strong><br><span class="anda-pill">agent_run</span><span class="anda-pill">tool_call</span><span class="anda-pill">information</span></div>
<div class="anda-side-item"><strong>远程调用方</strong><br>客户端可以发现导出的函数，并通过经过认证的 RPC 调用。</div>
</div>
</div>
<div class="anda-main">
<div class="anda-layer entry">
<div class="anda-layer-title">Engine 边界</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Engine</strong><small>持有 runtime state、default agent、export lists、hooks、management policy。</small></div>
<div class="anda-box"><strong>EngineBuilder</strong><small>注册 tools、agents、models、store、subagents、hooks。</small></div>
<div class="anda-box"><strong>EngineCard</strong><small>把已导出的 agent/tool definitions 发布给发现客户端。</small></div>
</div>
</div>
<div class="anda-layer control">
<div class="anda-layer-title">访问控制和观测</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Management</strong><small>Private、protected、public 可见性，以及 controller/manager principals。</small></div>
<div class="anda-box"><strong>Hooks</strong><small>on_agent_start/end 和 on_tool_start/end 可以拒绝、观测或改写输出。</small></div>
<div class="anda-box"><strong>Cancellation</strong><small>根 token 和 child tokens 通过 contexts 与 runners 传递。</small></div>
</div>
</div>
<div class="anda-layer registry">
<div class="anda-layer-title">可调用对象注册表</div>
<div class="anda-grid three">
<div class="anda-box"><strong>AgentSet</strong><small>本地 agents，包括内置 `tools_groups`、`tools_search`、`tools_select`、`tools_call`、`subagents_manager`。</small></div>
<div class="anda-box"><strong>ToolSet / ToolProviderSet</strong><small>静态 tools 和运行时发现的 providers，提供 function definitions、resource tags 和 capability groups。</small></div>
<div class="anda-box"><strong>SubAgentSet</strong><small>通过 `SA_` 前缀路由的 subagents，可内联运行或作为后台会话运行。</small></div>
</div>
</div>
<div class="anda-layer runner">
<div class="anda-layer-title">AgentCtx 和 CompletionRunner</div>
<div class="anda-grid three">
<div class="anda-box"><strong>AgentCtx</strong><small>把 BaseCtx 与 models、tools、agents、subagents、routing helpers 组合起来。</small></div>
<div class="anda-box"><strong>CompletionRunner</strong><small>迭代模型回合，执行 tool calls，累计 usage/artifacts，生成 final output。</small></div>
<div class="anda-box"><strong>SubAgent sessions</strong><small>`SA_` workers 支持同步调用，也支持带 progress/final hooks 的后台 session。</small></div>
</div>
</div>
<div class="anda-layer context">
<div class="anda-layer-title">BaseCtx 能力面</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Scoped state</strong><small>caller、request meta、elapsed time、typed state extensions、depth-limited children。</small></div>
<div class="anda-box"><strong>Store and cache</strong><small>基于 context path 的命名空间隔离 agent/tool 数据。</small></div>
<div class="anda-box"><strong>External calls</strong><small>通过 engine 配置的 HTTP client 发出 HTTPS 请求。</small></div>
</div>
</div>
<div class="anda-layer model">
<div class="anda-layer-title">模型路由和 Provider Adapters</div>
<div class="anda-grid three">
<div class="anda-box"><strong>Models</strong><small>标签映射加 primary model。`pro`、`flash`、`lite` 等标签选择 provider entry。</small></div>
<div class="anda-box"><strong>Adapters</strong><small>OpenAI-compatible、Anthropic、Gemini，以及自定义 `CompletionFeaturesDyn` providers。</small></div>
<div class="anda-box"><strong>Reliability</strong><small>请求默认值、SSE/NDJSON 解析、有上限的退避重试、retryable `ModelError` 信号。</small></div>
</div>
</div>
<div class="anda-layer storage">
<div class="anda-layer-title">可选 Extensions 和持久化</div>
<div class="anda-grid three">
<div class="anda-box"><strong>内置工具</strong><small>fetch、filesystem、shell、note、skill、todo、memory tools 和其他工具一样注册。</small></div>
<div class="anda-box"><strong>Memory</strong><small>Conversation/resource records 存在 AndaDB；KIP commands 由 Cognitive Nexus 支撑。</small></div>
<div class="anda-box"><strong>ObjectStore</strong><small>默认 in-memory；也可以替换为 local 或 cloud backends。</small></div>
</div>
</div>
</div>
<div class="anda-panel">
<div class="anda-panel-title">外部能力</div>
<div class="anda-side-list">
<div class="anda-side-item"><strong>Model providers</strong><br>Completion APIs 只通过已注册 model adapters 访问。</div>
<div class="anda-side-item"><strong>HTTP resources</strong><br>Fetch 和其他出站调用使用 context 的 `HttpFeatures` trait。</div>
<div class="anda-side-item"><strong>Databases</strong><br>只有注册 memory tools 时才会用到 AndaDB 和 Cognitive Nexus。</div>
</div>
</div>
</div>
<div class="anda-note">关键点：engine 调度 agents 并不依赖特定 storage backend 或 model provider。这些都只是 `Store`、model providers、memory extensions 后面的可替换集成。</div>
</div>

## 请求时序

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

## 组件说明

- `Engine` 是公开运行时边界。它对非 manager 调用者执行 exported agent/tool lists 检查，并自动导出 default agent。
- `EngineBuilder` 默认使用 in-memory store、匿名 engine principal、仅限 HTTPS 的出站 client、无外部模型，并注册 discovery/subagent control agents。
- `AgentCtx` 是主要调度面。它暴露本地 tools、动态 tool providers、本地 agents 和 subagents。
- `CompletionRunner` 是迭代式执行器。模型回合可以返回 tool calls；runner 执行它们，再把 tool outputs 回灌到下一轮模型请求。runner 默认启用单次模型侧工具输出字节护栏（`set_max_tool_output_bytes`，默认 128 KiB，采用头尾保留截断且保留内联媒体与宿主完整 `ToolCall.result`），并支持可选的陈旧大工具输出微压缩（`set_stale_tool_output_pruning`），在触发完整 handoff 之前按 Provider 原生格式原地折叠早期超大工具结果。当模型可以调用 `read_output` 时，runner 会保留这些结果以及工具自行截短的结果的完整文本（上限 16 MiB，先淘汰最早的，handoff 时一并移交），并在提示中给出其 ID。工具只是暂存这类文本，只有截短后的内容在所有 hook 之后原样到达模型，完整文本才可读取，因此无法绕过做脱敏的 hook。同一次响应中的调用按 `Tool::effect` 排序：`Mutating` 调用按原顺序单独执行，其间的 `ReadOnly` 与 `Undeclared` 调用可以并行；`tools_call` 采用目标工具的声明，MCP 注解仅在 `McpConcurrency::ReadOnlyParallel` 下生效。`AgentOutput::tools_stats` 按工具统计调用数、错误数、截断数、模型侧字节数与耗时。长任务 runner 可以把过长的历史压缩为 continuation handoff，并从摘要继续：待处理的 tool outputs 随历史一起被摘要；待处理的请求输入、排队的 follow-up/steering 以及 implicit context 则移交给替换 runner。压缩摘要验证成功后才提交状态，失败时原 runner 仍可重试；stream 在正常终态提交前处理等待期间追加的输入，某一步失败后即结束。
- `tools_groups`、`tools_search`、`tools_select` 和 `tools_call` 是注册在 `AgentSet` 中的内置助手（受统一保留名保护，防止被自定义工具或动态 provider 遮蔽）。`tools_groups` 返回当前可见 capability bundles 的紧凑目录并支持多词过滤；`tools_search` 结合描述长度归一化、参数名与分组元数据提升排序精度，只返回名称与单行描述（schema 由 `tools_select` 提供），并支持 `*` 分页；`tools_select` 可按组或精确名称展开 schemas，并在名称未命中时返回 `not_found` 与 `did_you_mean`；`tools_call` 不出现在通配列表（`names == None`）中，仅在显式按名请求时提供。在不支持原生会话中途激活 `tool_additions` 的模型上，`tools_call` 让已发现的 callable 无需修改 `CompletionRequest::tools` 即可被调用，从而避免发现流程破坏前缀缓存（支持原生 `tool_additions` 的模型在自动模式下仍优先走原生激活）。运行时由 `CallableDispatch` 在执行前原地解包 `tools_call`，同时校验 `tools_call` 与目标双重权限、按序预留资源、保留多模态 `ToolPresentation` 输出与 typed hooks，脱离 runner 的直接调用则 fail-closed；直调与代理调用在名称拼写错误或参数错误时均会提供相近名称建议或有界目标 schema 以支持单轮自愈。输出口径上，`AgentOutput.tool_calls` 与 `chat_history` 保留外层名 `tools_call`（宿主可用 `ToolsCallArgs::from_tool_call` 解包），`AgentOutput.tools_usage` 归因到真实目标名。经 `tools_call` 调用会失去目标参数的 Provider 侧 `strict` 约束解码，引擎通过顶层轻量预校验与错误附带有界目标 schema（以及相近名称提示）降低重试成本。`handoff` 会丢弃发现工具的输出，因此接替的 runner 会在摘要之后附上经 `tools_call` 调用过的工具的 schema（最多 16 KiB）；它们不写入 `chat_history`，也不加入已声明的工具列表，已缓存的前缀仍然有效。
- `BaseCtx` 创建命名空间隔离的 child contexts。Agent 路径使用 `a_<agent>`，tool 路径使用 `t_<tool>`，store/cache 操作都在该 path 下解析。首次写入或初始化缓存值时，引擎才为该命名空间分配内存缓存。
- `Models` 先按 label 路由，再回落到 primary/default model。provider 真实模型名留在 adapter 配置内部。
- 对话历史有两套视图，这个区分是有约束意义的。`chat_history`（由 `ContentPart` 组成的 `Vec<Message>`）是 provider-neutral 的视图，用于持久化并跨越 RPC 边界。`raw_history`（`Vec<Json>`）原样保存 provider 自己的消息 JSON，存在的目的就是让每轮的不透明中间态 —— Anthropic 的 `thinking.signature`、Gemini 的 `thoughtSignature` —— 在一轮推理内不丢失，而不必把它们建模进 `ContentPart`。每轮 runner 把响应的 `raw_history` 追加到请求的 `raw_history` 并清空 `chat_history`；所有 adapter 都先发送 `raw_history`，再发送由 `chat_history` 转换出来的消息。engine 在 RPC 边界清空它，因此它的作用域仅限进程内的一轮推理。恢复的对话只能从 `chat_history` 重放，按设计就没有 provider 中间态 —— adapter 必须容忍这一点，而不是发出 provider 会拒绝的块。设置了 `set_transient_inline_data(true)` 的 runner 把内联附件字节限定在当前任务内：它们不会进入 `chat_history`；runner 进入空闲或任务被停止时，`CompletionFeaturesDyn::prune_inline_media` 会把 `raw_history` 中的它们替换为一段文字说明。
- `SubAgentManager` 把持久化或临时 `SubAgent` 定义转成可调用的 `SA_<name>` agents。长任务 session 按 caller principal 和 session ID 隔离，通过使用一致 task ID 的 hooks 推送 progress 和 final output；stop/cancel 控制消息可以中断等待中的工作。
- Memory 是 extension 层。Conversation/resource 存储使用 AndaDB collections，长期知识操作作为 KIP tools 暴露，并由 Cognitive Nexus 支撑。
- Agent 和 tool context 的出站 HTTP 请求走 `HttpFeatures::https_call`；model providers 和 MCP sessions 使用各自的 client。Engine 先校验每个 URL（除非设置 `with_allow_http`，否则只接受 HTTPS；不接受内嵌 userinfo），再交给 `EngineBuilder::with_http_client` 设置的 client。
- `anda_engine_server` 只接受 bearer CWT 作为凭证，令牌须能用受信的 Ed25519 公钥验签，`sub` claim 即 caller principal。
