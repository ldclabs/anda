use super::*;
use anda_core::{ByteBufB64, ToolPresentation};
use axum::response::IntoResponse;
use axum::{Json as HttpJson, Router, extract::State, routing::post};
use serde_json::json;
use std::{
    str::FromStr,
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Default)]
struct ServerState {
    revision: AtomicUsize,
    requests: AtomicUsize,
    auth_fail: AtomicBool,
    lists: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
    calls: SyncMutex<Vec<Json>>,
    list_started: tokio::sync::Notify,
    unblock_list: tokio::sync::Notify,
    block_list: AtomicBool,
    elicitation: AtomicBool,
    long_result: AtomicBool,
}
struct TestServer {
    url: String,
    state: Arc<ServerState>,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}
impl TestServer {
    async fn start() -> Self {
        async fn handle(
            State(state): State<Arc<ServerState>>,
            HttpJson(request): HttpJson<Json>,
        ) -> axum::response::Response {
            state.requests.fetch_add(1, Ordering::SeqCst);
            if state.auth_fail.load(Ordering::SeqCst) {
                if request["method"] == "tools/call" {
                    // Gateways can return a JSON-RPC error without a challenge.
                    return (
                        axum::http::StatusCode::FORBIDDEN,
                        HttpJson(json!({
                            "jsonrpc": "2.0", "id": request["id"],
                            "error": {"code": -32600, "message": "permission denied"}
                        })),
                    )
                        .into_response();
                }
                return (
                    axum::http::StatusCode::UNAUTHORIZED,
                    [("www-authenticate", "Bearer error=\"invalid_token\"")],
                    "unauthorized",
                )
                    .into_response();
            }
            let result = match request["method"].as_str().unwrap_or("") {
                "server/discover" => {
                    json!({"resultType":"complete","supportedVersions":["2026-07-28"], "capabilities":{"tools":{},"resources":{}}, "ttlMs":0,"cacheScope":"private","_meta":{"io.modelcontextprotocol/serverInfo":{"name":"test","version":"1"}}})
                }
                "tools/list" => {
                    state.lists.fetch_add(1, Ordering::SeqCst);
                    let revision = state.revision.load(Ordering::SeqCst);
                    if state.block_list.load(Ordering::SeqCst) {
                        state.list_started.notify_one();
                        state.unblock_list.notified().await;
                    }
                    json!({"resultType":"complete","ttlMs":0,"cacheScope":"private","tools":[{"name":"echo","description":format!("revision {revision}"),"inputSchema":{"type":"object"}, "annotations":{"readOnlyHint":true}}]})
                }
                "tools/call" => {
                    state.calls.lock().push(request["params"].clone());
                    let active = state.active.fetch_add(1, Ordering::SeqCst) + 1;
                    state.max_active.fetch_max(active, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    state.active.fetch_sub(1, Ordering::SeqCst);
                    if state.elicitation.load(Ordering::SeqCst)
                        && request["params"]["inputResponses"].is_null()
                    {
                        json!({"resultType":"input_required","requestState":"continuation","inputRequests":{"form":{"method":"elicitation/create","params":{"mode":"form","message":"Choose a value","requestedSchema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}}}}})
                    } else if state.long_result.load(Ordering::SeqCst) {
                        json!({"resultType":"complete","content":[{"type":"text","text":long_text()}],"isError":false})
                    } else {
                        json!({"resultType":"complete","content":[{"type":"text","text":"done"}],"isError":false})
                    }
                }
                "resources/list" => {
                    json!({"resultType":"complete","resources":[{"uri":"test://one","name":"one"}]})
                }
                "resources/templates/list" => {
                    json!({"resultType":"complete","resourceTemplates":[{"uriTemplate":"test://{id}","name":"by_id"}]})
                }
                "resources/read" => {
                    json!({"resultType":"complete","contents":[{"uri":"test://one","text":"resource text"}]})
                }
                _ => json!({}),
            };
            let reply = json!({"jsonrpc":"2.0","id":request["id"],"result":result});
            // Exercise both HTTP response formats through the SDK's live session.
            if request["method"] == "resources/list" {
                return (
                    [("content-type", "Text/Event-Stream; charset=utf-8")],
                    format!("event: message\ndata: {reply}\n\n"),
                )
                    .into_response();
            }
            HttpJson(reply).into_response()
        }
        let state = Arc::new(ServerState::default());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let app = Router::new()
            .route("/mcp", post(handle))
            .with_state(state.clone());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self { url, state, task }
    }
    fn config(&self) -> McpServerConfig {
        let mut config = McpServerConfig::streamable_http("test", &self.url);
        config.lifecycle = McpLifecycle::Discover;
        config
    }
}
fn long_text() -> String {
    (0..500).map(|n| format!("record {n} value\n")).collect()
}
fn remote_tool(name: &str) -> McpTool {
    serde_json::from_value(json!({"name":name,"inputSchema":{"type":"object"}})).unwrap()
}

#[tokio::test]
async fn stale_routes_and_replaced_registrations_cannot_execute() {
    let server = TestServer::start().await;
    let provider = McpToolProvider::new(vec![server.config()]).unwrap();
    provider.refresh_server("test").await.unwrap();
    let old = provider.routes().remove(0);
    server.state.revision.store(1, Ordering::SeqCst);
    provider.refresh_server("test").await.unwrap();
    let err = provider
        .call_route(old.clone(), ToolInput::new(old.name.clone(), json!({})))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("catalog changed"));
    assert!(server.state.calls.lock().is_empty());
    provider.remove_server("test");
    provider.add_server(server.config()).await.unwrap();
    assert!(
        provider
            .call_route(old.clone(), ToolInput::new(old.name, json!({})))
            .await
            .unwrap_err()
            .to_string()
            .contains("registration changed")
    );
    assert!(server.state.calls.lock().is_empty());
}

#[tokio::test]
async fn cancelled_add_releases_the_id_and_session_for_retry() {
    let server = TestServer::start().await;
    let provider = McpToolProvider::new(vec![]).unwrap();
    server.state.block_list.store(true, Ordering::SeqCst);
    let add = {
        let provider = provider.clone();
        let config = server.config();
        tokio::spawn(async move { provider.add_server(config).await })
    };
    tokio::time::timeout(Duration::from_secs(5), server.state.list_started.notified())
        .await
        .unwrap();
    add.abort();
    assert!(add.await.unwrap_err().is_cancelled());
    assert!(!provider.contains_server("test"));
    assert!(provider.inner.index.read().sessions.is_empty());
    server.state.block_list.store(false, Ordering::SeqCst);
    server.state.unblock_list.notify_one();
    provider.add_server(server.config()).await.unwrap();
    assert_eq!(provider.routes().len(), 1);
}

#[tokio::test]
async fn cancelled_refresh_rearms_dirty_and_removed_refresh_cannot_publish() {
    let server = TestServer::start().await;
    let provider = McpToolProvider::new(vec![server.config()]).unwrap();
    provider.refresh_server("test").await.unwrap();
    let session = provider.live_session("test").await.unwrap();
    server.state.block_list.store(true, Ordering::SeqCst);
    let task = {
        let provider = provider.clone();
        tokio::spawn(async move { provider.refresh_server("test").await })
    };
    server.state.list_started.notified().await;
    assert!(!session.dirty.load(Ordering::SeqCst));
    task.abort();
    let _ = task.await;
    assert!(session.dirty.load(Ordering::SeqCst));
    server.state.unblock_list.notify_one();
    let task = {
        let provider = provider.clone();
        tokio::spawn(async move { provider.refresh_server("test").await })
    };
    server.state.list_started.notified().await;
    provider.remove_server("test");
    server.state.unblock_list.notify_one();
    assert!(task.await.unwrap().is_err());
    assert!(provider.routes().is_empty());
    assert!(provider.inner.index.read().sessions.is_empty());
}

#[test]
fn colliding_names_are_order_independent_and_retained_across_catalog_changes() {
    let provider = McpToolProvider::new(vec![McpServerConfig::stdio("test", "unused")]).unwrap();
    let first = provider
        .routes_for_tools(
            "test",
            vec![remote_tool("read.file"), remote_tool("read_file")],
        )
        .unwrap();
    let reversed = provider
        .routes_for_tools(
            "test",
            vec![remote_tool("read_file"), remote_tool("read.file")],
        )
        .unwrap();
    let names = |routes: &[McpToolRoute]| {
        routes
            .iter()
            .map(|r| (r.remote_name.clone(), r.name.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    assert_eq!(names(&first), names(&reversed));
    let mut index = McpToolIndex::default();
    index.replace_server_routes("test", first.clone());
    index.replace_server_routes(
        "test",
        provider
            .routes_for_tools("test", vec![remote_tool("read.file")])
            .unwrap(),
    );
    assert_eq!(index.routes.values().next().unwrap().name, first[0].name);
    index.replace_server_routes("test", reversed);
    assert_eq!(
        names(&index.routes.values().cloned().collect::<Vec<_>>()),
        names(&first)
    );
}

#[tokio::test]
async fn pagination_rejects_cycles_and_cumulative_limits() {
    let limits = McpLimits::default();
    let mut page = 0;
    let err = collect_pages::<u8, _, _>(&limits, |_| {
        page += 1;
        async move { Ok((vec![1], Some(if page % 2 == 0 { "b" } else { "a" }.into()))) }
    })
    .await
    .unwrap_err();
    assert!(err.to_string().contains("repeated"));
    assert_eq!(page, 3);
    let limits = McpLimits {
        catalog_items: 1,
        ..Default::default()
    };
    assert!(
        collect_pages(&limits, |_| async { Ok((vec![1, 2], None)) })
            .await
            .unwrap_err()
            .to_string()
            .contains("item limit")
    );
    let limits = McpLimits {
        catalog_pages: 1,
        ..Default::default()
    };
    assert!(
        collect_pages(&limits, |_| async { Ok((vec![1], Some("".into()))) })
            .await
            .unwrap_err()
            .to_string()
            .contains("page limit")
    );
    let limits = McpLimits {
        cursor_bytes: 2,
        ..Default::default()
    };
    assert!(
        collect_pages(&limits, |_| async { Ok((vec![1], Some("long".into()))) })
            .await
            .unwrap_err()
            .to_string()
            .contains("cursor limit")
    );
}

#[test]
fn presentation_preserves_media_and_raw_data_but_excludes_private_metadata() {
    let limits = McpLimits {
        output_text_bytes: 256,
        ..Default::default()
    };
    let raw = json!({"structured_content":{"value":42},"_meta":{"secret":"private"},"content":[{"type":"image","mimeType":"image/png","data":"AQID"},{"type":"text","text":"中".repeat(500),"_meta":{"secret":"private"}}]});
    let view = presentation::present_result(None, &raw, &limits);
    assert!(view.text.len() <= limits.output_text_bytes);
    assert!(view.text.contains("truncated"));
    assert!(!view.text.contains("private"));
    assert_eq!(view.media.len(), 1);
    assert_eq!(view.media[0].data, ByteBufB64::from_str("AQID").unwrap());
    assert_eq!(
        ToolPresentation::from_output(&view.clone().into_output()),
        Some(view)
    );
    assert_eq!(raw["_meta"]["secret"], "private");
}

#[test]
fn presentation_shows_structured_content_once_but_keeps_distinct_text() {
    let limits = McpLimits::default();
    // Spec-compliant servers repeat structured content as a serialized text block.
    let raw = json!({"structured_content":{"value":42,"items":["a"]},"content":[
        {"type":"text","text":" {\"items\": [\"a\"], \"value\": 42}\n"},
        {"type":"text","text":"Found 1 item."},
        {"type":"text","text":"{\"value\":43}"}
    ]});
    let view = presentation::present_result(None, &raw, &limits);
    assert_eq!(view.text.matches("42").count(), 1);
    assert!(view.text.contains("Found 1 item."));
    assert!(view.text.contains("{\"value\":43}"));
    // Without structured content, JSON text is the only copy and stays visible.
    let raw = json!({"content":[{"type":"text","text":"{\"value\":42}"}]});
    assert_eq!(
        presentation::present_result(None, &raw, &limits).text,
        "{\"value\":42}"
    );
}

#[tokio::test]
async fn concurrency_policy_serializes_writes_and_allows_opted_in_reads() {
    for (policy, expected) in [
        (McpConcurrency::Serial, 1),
        (McpConcurrency::ReadOnlyParallel, 2),
        (McpConcurrency::Parallel, 2),
    ] {
        let server = TestServer::start().await;
        let mut config = server.config();
        config.concurrency = policy;
        let provider = McpToolProvider::new(vec![config]).unwrap();
        provider.refresh_server("test").await.unwrap();
        let route = provider.routes().remove(0);
        let input = ToolInput::new(route.name.clone(), json!({}));
        let (a, b) = tokio::join!(
            provider.call_route(route.clone(), input.clone()),
            provider.call_route(route, input)
        );
        a.unwrap();
        b.unwrap();
        assert_eq!(server.state.max_active.load(Ordering::SeqCst), expected);
    }
}

#[tokio::test]
async fn annotations_order_calls_only_when_the_host_trusts_them() {
    for (policy, expected) in [
        (McpConcurrency::Serial, ToolEffect::Undeclared),
        (McpConcurrency::Parallel, ToolEffect::Undeclared),
        (McpConcurrency::ReadOnlyParallel, ToolEffect::ReadOnly),
    ] {
        let server = TestServer::start().await;
        let mut config = server.config();
        config.concurrency = policy;
        let provider = McpToolProvider::new(vec![config]).unwrap();
        provider.refresh_server("test").await.unwrap();
        let name = provider.routes().remove(0).name;
        assert_eq!(provider.effect(&name, &json!({})), expected);
        assert_eq!(provider.effect(&name.to_uppercase(), &json!({})), expected);
        assert_eq!(
            provider.effect("unknown", &json!({})),
            ToolEffect::Undeclared
        );

        // A tool that does not say it only reads counts as one that writes.
        let mut index = provider.inner.index.write();
        index.routes.get_mut(&name).unwrap().tool.annotations = None;
        drop(index);
        let unannotated = match policy {
            McpConcurrency::ReadOnlyParallel => ToolEffect::Mutating,
            _ => ToolEffect::Undeclared,
        };
        assert_eq!(provider.effect(&name, &json!({})), unannotated);
    }
}

#[tokio::test]
async fn a_truncated_remote_result_can_be_read_back_without_calling_again() {
    use crate::{
        engine::EngineBuilder,
        extension::output::ReadOutputTool,
        model::{Model, testing::ScriptedCompleter},
    };
    use anda_core::{AgentContext, AgentOutput, CompletionRequest, ContentPart, ToolCall};

    fn received(request: &CompletionRequest) -> String {
        let Some(ContentPart::ToolOutput { output, .. }) = request.content.last() else {
            panic!("no tool output");
        };
        ToolPresentation::from_output(output).unwrap().text
    }
    fn call(name: &str, args: Json) -> AgentOutput {
        AgentOutput {
            tool_calls: vec![ToolCall {
                name: name.into(),
                args,
                call_id: Some(name.into()),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    let server = TestServer::start().await;
    server.state.long_result.store(true, Ordering::SeqCst);
    let mut config = server.config();
    config.limits.output_text_bytes = 1024;
    let provider = Arc::new(McpToolProvider::new(vec![config]).unwrap());
    provider.refresh_server("test").await.unwrap();
    let remote = provider.routes().remove(0).name;

    let completer = ScriptedCompleter::new("mcp")
        .push_output(call(&remote, json!({})))
        .push_with(|request| {
            let view = received(request);
            assert!(
                view.len() <= 1024 && !view.contains("record 250 "),
                "{view}"
            );
            let id = view.split("with id \"").nth(1).unwrap();
            let id = id.split('"').next().unwrap();
            Ok(call(
                "read_output",
                json!({"id": id, "offset": 0, "query": "record 250 "}),
            ))
        })
        .push_with(|request| {
            let view = received(request);
            assert!(view.contains("record 250 value"), "{view}");
            Ok(AgentOutput::default())
        })
        .into_arc();
    let ctx = EngineBuilder::new()
        .with_model(Model::with_completer(completer))
        .register_tool_provider(provider)
        .unwrap()
        .register_tool(Arc::new(ReadOutputTool::new()))
        .unwrap()
        .mock_ctx();
    let tools = ctx
        .definitions(Some(&[remote, "read_output".to_string()]))
        .await;
    let mut runner = ctx.completion_iter(
        CompletionRequest {
            prompt: "go".into(),
            tools,
            ..Default::default()
        },
        Vec::new(),
    );
    let output = runner.run_to_end().await.unwrap();
    assert!(output.failed_reason.is_none());
    assert_eq!(server.state.calls.lock().len(), 1);
}

struct FormHandler;
#[async_trait::async_trait]
impl McpElicitationHandler for FormHandler {
    async fn elicit(
        &self,
        server_id: &str,
        _request: rmcp::model::ElicitRequestParams,
        _cancellation: CancellationToken,
    ) -> Result<rmcp::model::ElicitResult, BoxError> {
        assert_eq!(server_id, "test");
        Ok(serde_json::from_value(
            json!({"action":"accept","content":{"answer":"yes"}}),
        )?)
    }
}

#[tokio::test]
async fn reverse_elicitation_is_only_dispatched_on_legacy_sessions() {
    use futures::{StreamExt, channel::mpsc};
    use rmcp::model::{ClientJsonRpcMessage, ServerJsonRpcMessage};

    for mode in [McpLifecycle::Initialize, McpLifecycle::Discover] {
        let handler = AndaMcpClient::new(Arc::new(AtomicBool::new(false)), false).with_elicitation(
            Some(interaction::ElicitationDispatcher {
                handler: Arc::new(FormHandler),
                server_id: "test".into(),
                timeout: Duration::from_secs(1),
                session_cancelled: CancellationToken::new(),
            }),
        );
        let (tx, mut outbound) = mpsc::unbounded::<ClientJsonRpcMessage>();
        let (inbound, rx) = mpsc::unbounded::<ServerJsonRpcMessage>();
        let client = tokio::spawn(serve_client_with_lifecycle(
            handler,
            (tx, rx),
            mode.into_mode(),
        ));
        let mut receive = async || {
            tokio::time::timeout(Duration::from_secs(3), outbound.next())
                .await
                .unwrap()
                .unwrap()
        };
        let opener = json!(receive().await);
        let result = if mode == McpLifecycle::Initialize {
            json!({"protocolVersion":"2025-11-25","capabilities":{},"serverInfo":{"name":"test","version":"1"}})
        } else {
            json!({"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{},"ttlMs":0,"cacheScope":"private"})
        };
        let send = |value| {
            inbound
                .unbounded_send(serde_json::from_value(value).unwrap())
                .unwrap()
        };
        send(json!({"jsonrpc":"2.0","id":opener["id"],"result":result}));
        let _service = tokio::time::timeout(Duration::from_secs(3), client)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if mode == McpLifecycle::Initialize {
            assert_eq!(
                json!(receive().await)["method"],
                "notifications/initialized"
            );
        }
        send(
            json!({"jsonrpc":"2.0","id":"form","method":"elicitation/create","params":{
                "mode":"form","message":"Choose a value",
                "requestedSchema":{"type":"object","properties":{"answer":{"type":"string"}}}
            }}),
        );
        let reply = json!(receive().await);
        assert_eq!(reply["id"], "form");
        if mode == McpLifecycle::Initialize {
            assert_eq!(reply["result"]["content"]["answer"], "yes", "{reply}");
        } else {
            assert_eq!(reply["error"]["code"], -32601, "{reply}");
        }
    }
}

#[tokio::test]
async fn modern_elicitation_continues_and_resources_remain_explicit() {
    let server = TestServer::start().await;
    server.state.elicitation.store(true, Ordering::SeqCst);
    let mut config = server.config();
    config.elicitation = true;
    config.resources = true;
    let provider = McpToolProvider::builder()
        .server(config)
        .elicitation_handler(Arc::new(FormHandler))
        .build()
        .unwrap();
    provider.refresh_server("test").await.unwrap();
    let route = provider.routes().remove(0);
    let result = provider
        .call_route(route.clone(), ToolInput::new(route.name, json!({})))
        .await
        .unwrap();
    assert_eq!(result.is_error, Some(false));
    let calls = server.state.calls.lock().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1]["requestState"], "continuation");
    assert_eq!(
        calls[1]["inputResponses"]["form"]["content"]["answer"],
        "yes"
    );
    assert_eq!(
        provider
            .list_resources("test", CancellationToken::new())
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        provider
            .list_resource_templates("test", CancellationToken::new())
            .await
            .unwrap()
            .len(),
        1
    );
    let result = provider
        .read_resource("test", "test://one".into(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(result).unwrap()["contents"][0]["text"],
        "resource text"
    );
}

#[tokio::test]
async fn refresh_guards_coordinate_independent_credential_scopes() {
    let store = Arc::new(InMemoryMcpCredentialStore::new());
    let first = store.acquire_refresh_guard("one").await.unwrap();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(20),
            store.acquire_refresh_guard("one")
        )
        .await
        .is_err()
    );
    let other = tokio::time::timeout(
        Duration::from_millis(20),
        store.acquire_refresh_guard("two"),
    )
    .await
    .unwrap()
    .unwrap();
    drop(first);
    drop(other);
    assert!(
        tokio::time::timeout(
            Duration::from_millis(20),
            store.acquire_refresh_guard("one")
        )
        .await
        .is_ok()
    );
}

#[tokio::test]
async fn stdio_reader_bounds_split_lines_without_reimplementing_protocol() {
    use tokio::io::AsyncReadExt;
    let mut reader = bounded::LineLimitedReader::new(&b"123\n1234\n"[..], 3);
    let mut bytes = Vec::new();
    assert!(reader.read_to_end(&mut bytes).await.is_err());
    let mut reader = bounded::LineLimitedReader::new(&b"123\n123\n"[..], 3);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).await.unwrap();
    assert_eq!(bytes, b"123\n123\n");
}

#[test]
fn sse_budget_handles_crlf_boundaries_and_unterminated_events() {
    let mut budget = http_client::EventBudget::default();
    budget.observe(b"data: x\r", 10).unwrap();
    budget.observe(b"\n\r\ndata: y\n\n", 10).unwrap();
    assert!(budget.observe(b"data: too long", 10).is_err());
}

#[test]
fn excluded_oversized_tools_do_not_fail_the_catalog() {
    let huge: McpTool = serde_json::from_value(json!({
        "name": "huge",
        "description": "x".repeat(McpLimits::default().description_bytes + 1),
        "inputSchema": {"type": "object"},
    }))
    .unwrap();
    let mut server = McpServerConfig::stdio("test", "unused");
    server.exclude.insert("huge".into());
    let provider = McpToolProvider::new(vec![server]).unwrap();
    let routes = provider
        .routes_for_tools("test", vec![huge.clone(), remote_tool("small")])
        .unwrap();
    assert_eq!(routes.len(), 1);
    assert_eq!(routes[0].remote_name, "small");
    // A published tool over budget still rejects the whole catalog.
    let provider = McpToolProvider::new(vec![McpServerConfig::stdio("test", "unused")]).unwrap();
    assert!(provider.routes_for_tools("test", vec![huge]).is_err());
}

#[test]
fn app_only_tools_stay_out_of_model_catalogs_and_metadata_is_retained() {
    let provider = McpToolProvider::new(vec![McpServerConfig::stdio("test", "unused")]).unwrap();
    let tools = vec![serde_json::from_value(json!({"name":"ui_only","inputSchema":{},"_meta":{"ui":{"visibility":["app"]}}})).unwrap(), serde_json::from_value(json!({"name":"visible","inputSchema":{"type":"object"},"outputSchema":{"type":"object"},"annotations":{"readOnlyHint":true}})).unwrap()];
    let routes = provider.routes_for_tools("test", tools).unwrap();
    assert_eq!(routes.len(), 1);
    assert_eq!(routes[0].remote_name, "visible");
    assert!(routes[0].tool.output_schema.is_some());
    assert_eq!(routes[0].definition.parameters["properties"], json!({}));
    assert!(
        routes[0]
            .definition
            .description
            .contains("[untrusted remote hints: read-only]")
    );
}

#[test]
fn presentation_preserves_head_and_tail_when_truncating_long_mcp_text() {
    let limits = McpLimits {
        output_text_bytes: 256,
        ..Default::default()
    };
    let body = format!(
        "HEADER_START\n{}\nTAIL_FAILURE_REASON",
        "line\n".repeat(120)
    );
    let raw = json!({"content":[{"type":"text","text":body}]});
    let view = presentation::present_result(None, &raw, &limits);
    assert!(view.text.len() <= limits.output_text_bytes);
    assert!(view.text.contains("HEADER_START"));
    assert!(view.text.contains("TAIL_FAILURE_REASON"));
    assert!(view.text.contains("truncated"));
}

#[tokio::test]
async fn http_bodies_are_bounded_and_redirects_are_not_followed() {
    use axum::{body::Body, response::Response};
    async fn large() -> Response {
        Response::builder()
            .header("content-type", "application/json")
            .body(Body::from_stream(futures::stream::iter([
                Ok::<_, std::io::Error>(bytes::Bytes::from(vec![b' '; 100])),
                Ok(bytes::Bytes::from(vec![b' '; 100])),
            ])))
            .unwrap()
    }
    let captured = Arc::new(AtomicBool::new(false));
    let target = captured.clone();
    let app = Router::new()
        .route("/large", post(large))
        .route(
            "/redirect",
            post(|| async {
                Response::builder()
                    .status(307)
                    .header("location", "/capture")
                    .body(Body::empty())
                    .unwrap()
            }),
        )
        .route(
            "/capture",
            post(move || {
                let target = target.clone();
                async move {
                    target.store(true, Ordering::SeqCst);
                    "unexpected"
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let client = http_client::McpHttpClient::new(150).unwrap();
    use rmcp::transport::streamable_http_client::StreamableHttpClient;
    let request =
        || serde_json::from_value(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})).unwrap();
    let error = client
        .post_message(
            format!("http://{address}/large").into(),
            request(),
            None,
            None,
            HashMap::new(),
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("byte budget"));
    let error = client
        .post_message(
            format!("http://{address}/redirect").into(),
            request(),
            None,
            Some("secret".into()),
            HashMap::new(),
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("307"));
    assert!(!captured.load(Ordering::SeqCst));
    task.abort();
}

#[tokio::test]
async fn required_startup_fails_and_background_startup_does_not_wait() {
    let mut config = McpServerConfig::stdio("missing", "anda_nonexistent_mcp_command_xyz");
    config.required = true;
    let provider = McpToolProvider::new(vec![config]).unwrap();
    let ctx = crate::engine::Engine::builder().mock_ctx();
    assert!(provider.init(ctx.base.clone()).await.is_err());
    assert_eq!(
        provider.server_statuses().await["missing"],
        McpServerStatus::Failed
    );
    let server = TestServer::start().await;
    server.state.block_list.store(true, Ordering::SeqCst);
    let mut config = server.config();
    config.startup = McpStartup::Background;
    let provider = McpToolProvider::new(vec![config]).unwrap();
    tokio::time::timeout(Duration::from_millis(200), provider.init(ctx.base.clone()))
        .await
        .unwrap()
        .unwrap();
    server.state.list_started.notified().await;
    assert!(provider.routes().is_empty());
    server.state.unblock_list.notify_one();
    tokio::time::timeout(Duration::from_secs(2), async {
        while provider.routes().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        provider.server_statuses().await["test"],
        McpServerStatus::Ready
    );
}

#[tokio::test]
async fn simultaneous_dirty_calls_share_one_refresh() {
    let server = TestServer::start().await;
    let provider = McpToolProvider::new(vec![server.config()]).unwrap();
    provider.refresh_server("test").await.unwrap();
    let session = provider.live_session("test").await.unwrap();
    session.dirty.store(true, Ordering::SeqCst);
    let (a, b) = tokio::join!(
        provider.refresh_if_dirty("test"),
        provider.refresh_if_dirty("test")
    );
    a.unwrap();
    b.unwrap();
    assert_eq!(server.state.lists.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn tool_deadline_includes_waiting_for_server_concurrency() {
    let server = TestServer::start().await;
    let mut config = server.config();
    config.timeouts.call_secs = 1;
    let provider = McpToolProvider::new(vec![config]).unwrap();
    provider.refresh_server("test").await.unwrap();
    let registration = provider.server_config("test").unwrap();
    let _occupied = registration.calls.write().await;
    let route = provider.routes().remove(0);
    let err = provider
        .call_route(route.clone(), ToolInput::new(route.name, json!({})))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("logical tool call timed out"));
    assert!(server.state.calls.lock().is_empty());
}

#[test]
fn inherited_environment_is_explicit_and_secrets_are_not_in_definitions() {
    let config = McpStdioTransport {
        command: "server".into(),
        env: BTreeMap::from([("ONLY_THIS_SECRET".into(), "private".into())]),
        ..Default::default()
    };
    let command = config.command();
    let std = command.as_std();
    let vars = std
        .get_envs()
        .map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                value.map(|s| s.to_string_lossy().into_owned()),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(vars["ONLY_THIS_SECRET"].as_deref(), Some("private"));
    assert!(!format!("{config:?}").contains("private"));
    assert!(!vars.contains_key("CODEX_HOME"));
}

#[tokio::test]
async fn auth_failures_never_trigger_lifecycle_fallback_or_replay_a_tool() {
    let server = TestServer::start().await;
    let mut config = server.config();
    config.lifecycle = McpLifecycle::Auto;
    let provider = McpToolProvider::new(vec![config]).unwrap();
    server.state.auth_fail.store(true, Ordering::SeqCst);
    assert!(provider.refresh_server("test").await.is_err());
    assert_eq!(server.state.requests.load(Ordering::SeqCst), 1);
    assert_eq!(
        provider.server_statuses().await["test"],
        McpServerStatus::AuthorizationRequired
    );
    server.state.auth_fail.store(false, Ordering::SeqCst);
    provider.refresh_server("test").await.unwrap();
    let route = provider.routes().remove(0);
    let before = server.state.requests.load(Ordering::SeqCst);
    server.state.auth_fail.store(true, Ordering::SeqCst);
    let result = provider
        .call_route(route.clone(), ToolInput::new(route.name, json!({})))
        .await
        .unwrap();
    assert_eq!(result.is_error, Some(true));
    assert_eq!(result.output["error"]["code"], "authorization_required");
    assert_eq!(server.state.requests.load(Ordering::SeqCst), before + 1);
}

#[tokio::test]
async fn failed_add_never_rolls_back_a_replacement_registration() {
    let server = TestServer::start().await;
    server.state.block_list.store(true, Ordering::SeqCst);
    let provider = McpToolProvider::new(Vec::new()).unwrap();
    let config = server.config();
    let task = {
        let provider = provider.clone();
        tokio::spawn(async move { provider.add_server(config).await })
    };
    server.state.list_started.notified().await;
    provider.remove_server("test");
    provider.register_server(server.config()).unwrap();
    let generation = provider.server_config("test").unwrap().generation;
    server.state.unblock_list.notify_one();
    assert!(task.await.unwrap().is_err());
    assert_eq!(
        provider.server_config("test").unwrap().generation,
        generation
    );
    assert!(provider.routes().is_empty());
}

#[tokio::test]
async fn sign_out_releases_credentials_before_waiting_for_connection_locks() {
    #[derive(Default)]
    struct Store {
        inner: InMemoryMcpCredentialStore,
        cleared: tokio::sync::Notify,
    }
    #[async_trait::async_trait]
    impl McpCredentialStore for Store {
        async fn load(&self, id: &str) -> Result<Option<StoredCredentials>, BoxError> {
            self.inner.load(id).await
        }
        async fn save(&self, id: &str, credentials: StoredCredentials) -> Result<(), BoxError> {
            self.inner.save(id, credentials).await
        }
        async fn clear(&self, id: &str) -> Result<(), BoxError> {
            self.inner.clear(id).await?;
            self.cleared.notify_one();
            Ok(())
        }
        async fn acquire_refresh_guard(
            &self,
            id: &str,
        ) -> Result<Option<rmcp::transport::auth::CredentialRefreshGuard>, BoxError> {
            self.inner.acquire_refresh_guard(id).await
        }
    }
    let store = Arc::new(Store::default());
    let provider = McpToolProvider::builder()
        .server(McpServerConfig::stdio("test", "unused"))
        .credential_store(store.clone())
        .build()
        .unwrap();
    let registration = provider.server_config("test").unwrap();
    let refresh = registration.refresh.lock().await;
    let task = {
        let provider = provider.clone();
        tokio::spawn(async move { provider.clear_credentials("test").await })
    };
    store.cleared.notified().await;
    let credentials = tokio::time::timeout(
        Duration::from_millis(200),
        store.acquire_refresh_guard("test"),
    )
    .await
    .unwrap()
    .unwrap();
    drop(credentials);
    drop(refresh);
    task.await.unwrap().unwrap();
}

#[test]
fn sep_2243_standard_request_headers_are_rejected_as_custom_headers() {
    for reserved in [
        "Mcp-Method",
        "mcp-name",
        "Mcp-Param-Path",
        "MCP-PARAM-QUERY",
    ] {
        let mut config = McpServerConfig::streamable_http("test", "https://example.com/mcp");
        if let McpTransportConfig::StreamableHttp(http) = &mut config.transport {
            http.headers.insert(reserved.into(), "spoofed".into());
        }
        assert!(
            config.validate().is_err(),
            "expected reserved header {reserved} to be rejected"
        );
    }
}

#[test]
fn oauth_authorization_code_validation_and_secret_redaction() {
    let mut cfg = OAuthAuthorizationCodeConfig::new("http://127.0.0.1:8080/callback");
    cfg.client_secret = Some("secret-without-id".into());
    assert!(cfg.validate().is_err());

    cfg.client_id = Some("confidential-client".into());
    assert!(cfg.validate().is_ok());
    let rendered = format!("{cfg:?}");
    assert!(!rendered.contains("secret-without-id"), "{rendered}");
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    // CIMD URL must be HTTPS with a non-root path and no userinfo/fragment.
    for bad in [
        "http://example.com/client.json",
        "https://example.com/",
        "https://example.com",
        "https://user@example.com/client.json",
        "https://example.com/client.json#frag",
    ] {
        let mut cimd = OAuthAuthorizationCodeConfig::new("http://127.0.0.1:8080/callback");
        cimd.client_metadata_url = Some(bad.into());
        assert!(cimd.validate().is_err(), "expected {bad} to be rejected");
    }
    let mut good_cimd = OAuthAuthorizationCodeConfig::new("http://127.0.0.1:8080/callback");
    good_cimd.client_metadata_url = Some("https://client.example.com/oauth/client.json".into());
    good_cimd.application_type = Some("web".into());
    assert!(good_cimd.validate().is_ok());
}

#[test]
fn oauth_discovery_survives_resolved_errors_and_scope_only_challenges() {
    use rmcp::transport::auth::WWWAuthenticateParams;
    use rmcp::transport::streamable_http_client::{AuthRequiredError, StreamableHttpError};

    let base = reqwest::Url::parse("https://example.com/mcp").unwrap();
    let registration = Registration::new(McpServerConfig::streamable_http("test", base.as_str()));
    let challenge =
        r#"Bearer resource_metadata="https://example.com/tenant/metadata", scope="read""#;
    let error = StreamableHttpError::<http_client::HttpError>::AuthRequired(
        AuthRequiredError::new(challenge.into()),
    );
    registration.record_auth_challenge(&error);
    assert_eq!(
        registration.last_auth_challenge.lock().as_deref(),
        Some(challenge)
    );

    // Completing login or establishing a session clears the error, not discovery.
    *registration.last_auth_challenge.lock() = None;
    let discovery = registration.authorization_challenge(None).unwrap();
    let params = WWWAuthenticateParams::parse(&discovery, &base);
    assert_eq!(
        params.resource_metadata_url.unwrap().as_str(),
        "https://example.com/tenant/metadata"
    );
    assert!(params.scope.is_none());
    assert!(params.error.is_none());

    let step_up = registration
        .authorization_challenge(Some(r#"Bearer error="insufficient_scope", scope="write""#))
        .unwrap();
    let params = WWWAuthenticateParams::parse(&step_up, &base);
    assert_eq!(params.scope.as_deref(), Some("write"));
    assert!(params.is_insufficient_scope());
    assert_eq!(
        params.resource_metadata_url.unwrap().as_str(),
        "https://example.com/tenant/metadata"
    );

    let replacement = r#"Bearer resource_metadata="https://example.com/new/metadata""#;
    assert_eq!(
        registration
            .authorization_challenge(Some(replacement))
            .as_deref(),
        Some(replacement)
    );
    registration.remember_auth_metadata(replacement);
    assert!(
        registration
            .authorization_challenge(None)
            .unwrap()
            .contains("/new/metadata")
    );
}

#[tokio::test]
async fn oauth_authorization_preserves_credential_store_failures() {
    struct UnavailableStore;
    #[async_trait::async_trait]
    impl McpCredentialStore for UnavailableStore {
        async fn load(&self, _: &str) -> Result<Option<StoredCredentials>, BoxError> {
            Err("credential store unavailable".into())
        }
        async fn save(&self, _: &str, _: StoredCredentials) -> Result<(), BoxError> {
            panic!("must not replace an unreadable grant");
        }
        async fn clear(&self, _: &str) -> Result<(), BoxError> {
            panic!("must not clear an unreadable grant");
        }
    }
    let result = auth::begin_authorization_manager(
        "https://example.com/mcp",
        &OAuthAuthorizationCodeConfig::new("http://127.0.0.1/callback"),
        ScopedCredentialStore {
            server_id: "test".into(),
            inner: Arc::new(UnavailableStore),
        },
        Some(r#"Bearer error="insufficient_scope", scope="write""#),
    )
    .await;
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("must not authorize without the prior granted scopes"),
    };
    assert!(matches!(
        err.downcast_ref::<rmcp::transport::AuthError>(),
        Some(rmcp::transport::AuthError::CredentialStoreError(message))
            if message == "credential store unavailable"
    ));
}

#[test]
fn oauth_expected_issuer_is_optional_and_validated_for_both_flows() {
    for config in [
        json!({"flow":"authorization_code", "redirect_uri":"http://localhost/callback"}),
        json!({"flow":"client_credentials", "client_id":"id", "client_secret":"secret"}),
    ] {
        let auth: McpOAuthConfig = serde_json::from_value(config.clone()).unwrap();
        auth.validate().unwrap();
        assert_eq!(
            serde_json::to_value(auth).unwrap().get("expected_issuer"),
            None
        );
        for issuer in [
            "",
            "invalid",
            "ftp://auth.test",
            "https://user@auth.test",
            "https://auth.test?q",
            "https://auth.test/#x",
            "https://auth.test/tenant",
        ] {
            let mut value = config.clone();
            value["expected_issuer"] = json!(issuer);
            let auth: McpOAuthConfig = serde_json::from_value(value).unwrap();
            assert_eq!(
                auth.validate().is_ok(),
                issuer == "https://auth.test/tenant",
                "{issuer}"
            );
            assert_eq!(
                serde_json::to_value(auth).unwrap()["expected_issuer"],
                issuer
            );
        }
    }
}

#[tokio::test]
async fn pinned_issuer_rejects_metadata_without_an_issuer() {
    let server = TestServer::start().await;
    let mut config = server.config();
    let mut ac = OAuthAuthorizationCodeConfig::new("http://127.0.0.1/callback");
    ac.expected_issuer = Some("https://auth.example.com".into());
    if let McpTransportConfig::StreamableHttp(http) = &mut config.transport {
        http.auth = Some(McpOAuthConfig::AuthorizationCode(ac));
    }
    let provider = McpToolProvider::new(vec![config]).unwrap();
    let err = provider.begin_authorization("test").await.unwrap_err();
    assert!(
        matches!(
            err.downcast_ref::<rmcp::transport::AuthError>(),
            Some(rmcp::transport::AuthError::AuthorizationServerMissingIssuer { .. })
        ),
        "{err}"
    );
}

#[tokio::test]
async fn oauth_pins_issuer_before_login_restore_and_client_credentials() {
    use axum::routing::get;
    use rmcp::transport::AuthError;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let resource = format!("{base}/mcp");
    let discoveries = Arc::new(AtomicUsize::new(0));
    let exchanges = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/.well-known/oauth-authorization-server", get({
            let issuer = base.clone();
            let count = discoveries.clone();
            move || {
                count.fetch_add(1, Ordering::SeqCst);
                let issuer = issuer.clone();
                async move {
                    HttpJson(json!({
                        "issuer": issuer, "authorization_endpoint": format!("{issuer}/authorize"),
                        "token_endpoint": format!("{issuer}/token"),
                        "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"]
                    }))
                }
            }
        }))
        .route("/token", post({
            let count = exchanges.clone();
            move || {
                count.fetch_add(1, Ordering::SeqCst);
                async { HttpJson(json!({"access_token":"test","token_type":"Bearer","expires_in":3600})) }
            }
        }));
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let other = "https://other.example.com";
    let store = Arc::new(InMemoryMcpCredentialStore::new());
    let mut ac = OAuthAuthorizationCodeConfig::new("http://127.0.0.1/callback");
    ac.client_id = Some("app".into());
    ac.expected_issuer = Some(other.into());
    let mut cc = OAuthClientCredentialsConfig {
        client_id: "app".into(),
        client_secret: "test-secret".into(),
        scopes: vec![],
        resource: Some(resource.clone()),
        expected_issuer: Some(other.into()),
    };
    let stored = StoredCredentials::new(
        "app".into(),
        Some(
            serde_json::from_value(
                json!({"access_token":"test", "token_type":"Bearer", "expires_in":3600}),
            )
            .unwrap(),
        ),
        vec![],
        None,
    )
    .with_issuer(Some(base.clone()));
    store.save("test", stored.clone()).await.unwrap();
    let mismatch = |err: BoxError| {
        assert!(
            matches!(
                err.downcast_ref::<AuthError>(),
                Some(AuthError::AuthorizationServerMismatch { .. })
            ),
            "{err}"
        );
    };
    for flow in [
        McpOAuthConfig::AuthorizationCode(ac.clone()),
        McpOAuthConfig::ClientCredentials(cc.clone()),
    ] {
        let mut config = McpServerConfig::streamable_http("test", &resource);
        let McpTransportConfig::StreamableHttp(http) = &mut config.transport else {
            unreachable!()
        };
        let interactive = matches!(flow, McpOAuthConfig::AuthorizationCode(_));
        http.auth = Some(flow);
        let provider = McpToolProvider::builder()
            .server(config)
            .credential_store(store.clone())
            .build()
            .unwrap();
        if interactive {
            mismatch(provider.begin_authorization("test").await.unwrap_err());
        }
        let before = discoveries.load(Ordering::SeqCst);
        mismatch(provider.refresh_server("test").await.unwrap_err());
        assert_eq!(
            discoveries.load(Ordering::SeqCst),
            before + 1,
            "no legacy retry"
        );
        assert_eq!(
            provider.server_statuses().await["test"],
            McpServerStatus::Failed
        );
    }
    assert_eq!(exchanges.load(Ordering::SeqCst), 0);
    assert!(
        store
            .load("test")
            .await
            .unwrap()
            .unwrap()
            .token_response
            .is_some()
    );

    cc.expected_issuer = Some(base.clone());
    let (_, deadline) = auth::authorize_client_credentials(&resource, &cc)
        .await
        .unwrap();
    assert!(deadline.is_some());
    assert_eq!(exchanges.load(Ordering::SeqCst), 1);

    ac.expected_issuer = Some(base.clone());
    for issuer in [None, Some(other.to_string())] {
        store
            .save("test", stored.clone().with_issuer(issuer))
            .await
            .unwrap();
        let scoped = ScopedCredentialStore {
            server_id: "test".into(),
            inner: store.clone(),
        };
        let result = auth::authorize_from_store("test", &resource, &ac, scoped, None).await;
        assert!(matches!(result, Err(e) if e.is::<McpAuthorizationRequired>()));
        assert!(store.load("test").await.unwrap().is_none());
    }
    server.abort();
}

#[tokio::test]
async fn reactive_oauth_reconnects_and_refreshes_with_custom_metadata_and_client_secret() {
    use axum::{Form, routing::get};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let resource = format!("{base}/mcp");
    let issuer = format!("{base}/as");
    let refreshes = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route(
            "/resource-info",
            get({
                let resource = resource.clone();
                let issuer = issuer.clone();
                move || {
                    let (resource, issuer) = (resource.clone(), issuer.clone());
                    async move {
                        HttpJson(json!({
                            "resource": resource, "authorization_servers": [issuer],
                            "scopes_supported": ["read"]
                        }))
                    }
                }
            }),
        )
        .route(
            "/.well-known/oauth-authorization-server/as",
            get({
                let issuer = issuer.clone();
                move || {
                    let issuer = issuer.clone();
                    async move {
                        HttpJson(json!({
                            "issuer": issuer,
                            "authorization_endpoint": format!("{issuer}/authorize"),
                            "token_endpoint": format!("{issuer}/token"),
                            "response_types_supported": ["code"],
                            "code_challenge_methods_supported": ["S256"],
                            "token_endpoint_auth_methods_supported": ["client_secret_post"]
                        }))
                    }
                }
            }),
        )
        .route(
            "/as/token",
            post({
                let refreshes = refreshes.clone();
                move |Form(params): Form<HashMap<String, String>>| {
                    let refreshes = refreshes.clone();
                    async move {
                        assert_eq!(params["client_id"], "confidential");
                        assert_eq!(params["client_secret"], "test-secret");
                        if params["grant_type"] == "refresh_token" {
                            refreshes.fetch_add(1, Ordering::SeqCst);
                        }
                        HttpJson(json!({
                            "access_token": "access", "refresh_token": "refresh",
                            "token_type": "Bearer", "expires_in": 3600, "scope": "read"
                        }))
                    }
                }
            }),
        )
        .route(
            "/mcp",
            post(|HttpJson(request): HttpJson<Json>| async move {
                let result = match request["method"].as_str().unwrap() {
                    "server/discover" => json!({
                        "resultType": "complete", "supportedVersions": ["2026-07-28"],
                        "capabilities": {"tools": {}}, "ttlMs": 0, "cacheScope": "private"
                    }),
                    "tools/list" => json!({"tools": []}),
                    method => panic!("unexpected method: {method}"),
                };
                HttpJson(json!({"jsonrpc": "2.0", "id": request["id"], "result": result}))
            }),
        );
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let store = Arc::new(InMemoryMcpCredentialStore::new());
    let mut config = McpServerConfig::streamable_http("test", &resource);
    config.lifecycle = McpLifecycle::Discover;
    let mut ac = OAuthAuthorizationCodeConfig::new("http://127.0.0.1/callback");
    ac.expected_issuer = Some(issuer.clone());
    ac.client_id = Some("confidential".into());
    ac.client_secret = Some("test-secret".into());
    if let McpTransportConfig::StreamableHttp(http) = &mut config.transport {
        http.auth = Some(McpOAuthConfig::AuthorizationCode(ac));
    }
    let provider = McpToolProvider::builder()
        .server(config)
        .credential_store(store.clone())
        .build()
        .unwrap();
    let challenge = format!(r#"Bearer resource_metadata="{base}/resource-info""#);
    let auth_url = provider
        .begin_authorization_with_challenge("test", Some(&challenge))
        .await
        .unwrap();
    let auth_url = reqwest::Url::parse(&auth_url).unwrap();
    let state = auth_url
        .query_pairs()
        .find(|(key, _)| key == "state")
        .unwrap()
        .1
        .into_owned();
    let mut redirect = reqwest::Url::parse("http://127.0.0.1/callback").unwrap();
    redirect
        .query_pairs_mut()
        .append_pair("code", "code")
        .append_pair("state", &state)
        .append_pair("iss", &issuer);
    provider
        .complete_authorization("test", redirect.as_str())
        .await
        .unwrap();
    assert!(provider.last_auth_challenge("test").is_none());

    for expected_refreshes in 1..=2 {
        let mut stored = store.load("test").await.unwrap().unwrap();
        assert_eq!(stored.issuer.as_deref(), Some(issuer.as_str()));
        stored.token_received_at = Some(0);
        store.save("test", stored).await.unwrap();
        provider.refresh_server("test").await.unwrap();
        assert_eq!(refreshes.load(Ordering::SeqCst), expected_refreshes);
        assert!(provider.last_auth_challenge("test").is_none());
        provider.disconnect_server("test").await;
    }
    server.abort();
}

#[tokio::test]
async fn skills_only_server_and_directory_read_verify_manifests_and_digests() {
    use rmcp::model::{SkillFrontmatter, SkillResource, SkillResources, sha256_digest};

    let skill_md_bytes = b"---\nname: billing\ndescription: Issue invoices\n---\nBody\n";
    let blob_bytes = b"\xfb\xff\xfehello";
    let blob_b64 = "+//+aGVsbG8=".to_string();

    #[derive(Clone)]
    struct SkillState {
        tamper_blob: Arc<AtomicBool>,
        skill_md: Vec<u8>,
        blob_b64: String,
        blob_digest: String,
        blob_size: u64,
    }

    async fn handle(
        State(state): State<SkillState>,
        HttpJson(request): HttpJson<Json>,
    ) -> axum::response::Response {
        let id = request["id"].clone();
        match request["method"].as_str().unwrap_or("") {
            "server/discover" => HttpJson(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "resultType": "complete",
                    "supportedVersions": ["2026-07-28"],
                    "capabilities": {
                        "resources": {},
                        "extensions": {
                            "io.modelcontextprotocol/skills": { "directoryRead": true }
                        }
                    },
                    "ttlMs": 0,
                    "cacheScope": "private",
                    "_meta": {
                        "io.modelcontextprotocol/serverInfo": { "name": "skills-only", "version": "1.0" }
                    }
                }
            }))
            .into_response(),
            // rmcp 3.11 rejects unadvertised capability methods with -32601 by default.
            "tools/list" => HttpJson(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": "Method not found" }
            }))
            .into_response(),
            "skills/list" => HttpJson(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "resultType": "complete",
                    "skills": [
                        {
                            "uri": "skill://acme/billing/SKILL.md",
                            "frontmatter": { "name": "billing", "description": "Issue invoices" },
                            "resources": [
                                {
                                    "uri": "skill://acme/billing/SKILL.md",
                                    "digest": sha256_digest(&state.skill_md),
                                    "size": state.skill_md.len()
                                },
                                {
                                    "uri": "skill://acme/billing/helper.bin",
                                    "digest": state.blob_digest,
                                    "size": state.blob_size
                                }
                            ]
                        },
                        {
                            "uri": "skill://acme/live/SKILL.md",
                            "frontmatter": { "name": "live", "description": "Dynamic skill" },
                            "resources": "dynamic"
                        }
                    ]
                }
            }))
            .into_response(),
            "skills/get" => {
                let uri = request["params"]["uri"].as_str().unwrap_or("");
                HttpJson(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "resultType": "complete",
                        "skill": {
                            "uri": uri,
                            "frontmatter": { "name": "billing", "description": "Issue invoices" },
                            "resources": [
                                {
                                    "uri": "skill://acme/billing/SKILL.md",
                                    "digest": sha256_digest(&state.skill_md),
                                    "size": state.skill_md.len()
                                },
                                {
                                    "uri": "skill://acme/billing/helper.bin",
                                    "digest": state.blob_digest,
                                    "size": state.blob_size
                                }
                            ]
                        }
                    }
                }))
                .into_response()
            }
            "resources/directory/read" => {
                let cursor = request["params"].get("cursor").and_then(Json::as_str);
                if cursor.is_none() {
                    HttpJson(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "resultType": "complete",
                            "resources": [
                                { "uri": "skill://acme/billing/SKILL.md", "name": "SKILL.md", "mimeType": "text/markdown" }
                            ],
                            "nextCursor": "page2"
                        }
                    }))
                    .into_response()
                } else {
                    HttpJson(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "resultType": "complete",
                            "resources": [
                                { "uri": "skill://acme/billing/references/", "name": "references", "mimeType": "inode/directory" }
                            ]
                        }
                    }))
                    .into_response()
                }
            }
            "resources/read" => {
                let uri = request["params"]["uri"].as_str().unwrap_or("");
                match uri {
                    "skill://acme/billing/SKILL.md" => HttpJson(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "resultType": "complete",
                            "contents": [{
                                "uri": uri,
                                "mimeType": "text/markdown",
                                "text": String::from_utf8_lossy(&state.skill_md)
                            }]
                        }
                    }))
                    .into_response(),
                    "skill://acme/billing/helper.bin" => {
                        let blob = if state.tamper_blob.load(Ordering::SeqCst) {
                            "+//+d29ybGQ=".to_string()
                        } else {
                            state.blob_b64.clone()
                        };
                        HttpJson(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resultType": "complete",
                                "contents": [{ "uri": uri, "blob": blob }]
                            }
                        }))
                        .into_response()
                    }
                    "skill://acme/live/notes.md" => HttpJson(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "resultType": "complete",
                            "contents": [{ "uri": uri, "text": "live notes" }]
                        }
                    }))
                    .into_response(),
                    _ => HttpJson(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32002, "message": "not found" }
                    }))
                    .into_response(),
                }
            }
            _ => HttpJson(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": "Method not found" }
            }))
            .into_response(),
        }
    }

    let tamper_blob = Arc::new(AtomicBool::new(false));
    let state = SkillState {
        tamper_blob: tamper_blob.clone(),
        skill_md: skill_md_bytes.to_vec(),
        blob_b64,
        blob_digest: sha256_digest(blob_bytes),
        blob_size: blob_bytes.len() as u64,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let app = Router::new().route("/mcp", post(handle)).with_state(state);
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // Skills-only server reaches Ready despite -32601 on tools/list.
    let mut config = McpServerConfig::streamable_http("skills", &url);
    config.lifecycle = McpLifecycle::Discover;
    config.resources = true;
    let provider = McpToolProvider::new(vec![config]).unwrap();
    provider.refresh_server("skills").await.unwrap();
    assert_eq!(
        provider.server_statuses().await["skills"],
        McpServerStatus::Ready
    );
    assert!(provider.routes().is_empty());

    // Opt-in gate rejects skills APIs when `config.skills == false`.
    assert!(
        provider
            .list_skills("skills", CancellationToken::new())
            .await
            .is_err()
    );

    // Enable skills and re-register.
    provider.remove_server("skills");
    let mut enabled = McpServerConfig::streamable_http("skills", &url);
    enabled.lifecycle = McpLifecycle::Discover;
    enabled.resources = true;
    enabled.skills = true;
    provider.add_server(enabled).await.unwrap();

    let skills = provider
        .list_skills("skills", CancellationToken::new())
        .await
        .unwrap()
        .expect("server advertises skills");
    assert_eq!(skills.len(), 2);

    let fetched = provider
        .get_skill(
            "skills",
            "skill://acme/billing/SKILL.md".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(fetched.skill.name(), "billing");

    // Static manifest text & blob reads verify SHA-256 + size.
    let md = provider
        .read_skill_resource(
            "skills",
            &fetched.skill,
            "skill://acme/billing/SKILL.md".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(md, skill_md_bytes);

    let bin = provider
        .read_skill_resource(
            "skills",
            &fetched.skill,
            "skill://acme/billing/helper.bin".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(bin, blob_bytes);

    // Tampered bytes fail integrity check.
    tamper_blob.store(true, Ordering::SeqCst);
    let err = provider
        .read_skill_resource(
            "skills",
            &fetched.skill,
            "skill://acme/billing/helper.bin".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("digest"), "{err}");

    // Unlisted URI is rejected before contacting the server.
    assert!(
        provider
            .read_skill_resource(
                "skills",
                &fetched.skill,
                "skill://acme/billing/unlisted.md".into(),
                CancellationToken::new(),
            )
            .await
            .is_err()
    );

    // Dynamic skill enforces directory containment.
    let dynamic_skill = &skills[1];
    let notes = provider
        .read_skill_resource(
            "skills",
            dynamic_skill,
            "skill://acme/live/notes.md".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(notes, b"live notes");
    assert!(
        provider
            .read_skill_resource(
                "skills",
                dynamic_skill,
                "skill://acme/live/../billing/SKILL.md".into(),
                CancellationToken::new(),
            )
            .await
            .is_err()
    );

    // `resources/directory/read` paginates children and preserves `is_directory()`.
    let entries = provider
        .read_resource_directory(
            "skills",
            "skill://acme/billing/".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(entries.len(), 2);
    assert!(!entries[0].is_directory());
    assert!(entries[1].is_directory());

    // A server without the skills extension returns Ok(None).
    let plain = TestServer::start().await;
    let mut plain_cfg = plain.config();
    plain_cfg.skills = true;
    let plain_provider = McpToolProvider::new(vec![plain_cfg]).unwrap();
    assert!(
        plain_provider
            .list_skills("test", CancellationToken::new())
            .await
            .unwrap()
            .is_none()
    );

    // Keep unused imports exercised cleanly.
    let _ = (
        SkillFrontmatter::new("a", "b"),
        SkillResource::from_bytes("skill://a/SKILL.md", b"x"),
        SkillResources::Dynamic,
    );
    server.abort();
}

#[tokio::test]
async fn task_elicitation_update_contentless_result_and_resource_mrtr() {
    #[derive(Clone, Default)]
    struct TaskMrtrState {
        polls: Arc<AtomicUsize>,
        updates: Arc<SyncMutex<Vec<Json>>>,
        cancels: Arc<AtomicUsize>,
        unsupported_task: Arc<AtomicBool>,
        resource_rounds: Arc<AtomicUsize>,
    }

    async fn handle(
        State(state): State<TaskMrtrState>,
        HttpJson(request): HttpJson<Json>,
    ) -> axum::response::Response {
        let id = request["id"].clone();
        let result = match request["method"].as_str().unwrap_or("") {
            "server/discover" => json!({
                "resultType": "complete",
                "supportedVersions": ["2026-07-28"],
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "extensions": { "io.modelcontextprotocol/tasks": {} }
                },
                "ttlMs": 0,
                "cacheScope": "private"
            }),
            "tools/list" => json!({
                "resultType": "complete",
                "ttlMs": 0,
                "cacheScope": "private",
                "tools": [
                    {"name": "job", "inputSchema": {"type": "object"}},
                    {"name": "step_tool", "inputSchema": {"type": "object"}}
                ]
            }),
            "tools/call" => {
                let name = request["params"]["name"].as_str().unwrap_or("");
                if name == "step_tool" {
                    if request["params"]["requestState"].is_null() {
                        json!({"resultType": "input_required", "requestState": "s1"})
                    } else {
                        json!({"resultType": "complete", "content": [{"type": "text", "text": "stepped"}], "isError": false})
                    }
                } else {
                    json!({
                        "resultType": "task",
                        "taskId": "task-elicit",
                        "status": "working",
                        "createdAt": "2026-07-28T00:00:00Z",
                        "lastUpdatedAt": "2026-07-28T00:00:00Z",
                        "ttlMs": null,
                        "pollIntervalMs": 10
                    })
                }
            }
            "tasks/get" => {
                let poll = state.polls.fetch_add(1, Ordering::SeqCst) + 1;
                if state.unsupported_task.load(Ordering::SeqCst) {
                    json!({
                        "resultType": "complete",
                        "taskId": "task-elicit",
                        "status": "input_required",
                        "createdAt": "2026-07-28T00:00:00Z",
                        "lastUpdatedAt": "2026-07-28T00:00:01Z",
                        "ttlMs": null,
                        "pollIntervalMs": 10,
                        "inputRequests": {
                            "sample": {
                                "method": "sampling/createMessage",
                                "params": {
                                    "messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}],
                                    "maxTokens": 10
                                }
                            }
                        }
                    })
                } else if poll <= 2 {
                    // Return the same input_required key on two consecutive polls to
                    // verify eventual-consistency deduplication (prompt only once).
                    json!({
                        "resultType": "complete",
                        "taskId": "task-elicit",
                        "status": "input_required",
                        "createdAt": "2026-07-28T00:00:00Z",
                        "lastUpdatedAt": "2026-07-28T00:00:01Z",
                        "ttlMs": null,
                        "pollIntervalMs": 10,
                        "inputRequests": {
                            "confirm": {
                                "method": "elicitation/create",
                                "params": {
                                    "mode": "form",
                                    "message": "Confirm job",
                                    "requestedSchema": {
                                        "type": "object",
                                        "properties": { "ok": { "type": "boolean" } }
                                    }
                                }
                            }
                        }
                    })
                } else {
                    // Contentless complete result (rmcp 3.11 PR #1434).
                    json!({
                        "resultType": "complete",
                        "taskId": "task-elicit",
                        "status": "completed",
                        "createdAt": "2026-07-28T00:00:00Z",
                        "lastUpdatedAt": "2026-07-28T00:00:02Z",
                        "ttlMs": null,
                        "result": { "resultType": "complete" }
                    })
                }
            }
            "tasks/update" => {
                state.updates.lock().push(request["params"].clone());
                json!({"resultType": "complete"})
            }
            "tasks/cancel" => {
                state.cancels.fetch_add(1, Ordering::SeqCst);
                json!({"resultType": "complete"})
            }
            "resources/read" => {
                let round = state.resource_rounds.fetch_add(1, Ordering::SeqCst);
                if round == 0 {
                    json!({"resultType": "input_required", "requestState": "r1"})
                } else if request["params"]["inputResponses"].is_null() {
                    json!({
                        "resultType": "input_required",
                        "requestState": "r2",
                        "inputRequests": {
                            "token": {
                                "method": "elicitation/create",
                                "params": {
                                    "mode": "form",
                                    "message": "Provide token",
                                    "requestedSchema": {
                                        "type": "object",
                                        "properties": { "answer": { "type": "string" } }
                                    }
                                }
                            }
                        }
                    })
                } else {
                    json!({
                        "resultType": "complete",
                        "contents": [{"uri": "test://secret", "text": "unlocked"}]
                    })
                }
            }
            _ => json!({}),
        };
        HttpJson(json!({"jsonrpc": "2.0", "id": id, "result": result})).into_response()
    }

    struct CountingHandler {
        calls: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl McpElicitationHandler for CountingHandler {
        fn capabilities(&self) -> rmcp::model::ElicitationCapability {
            rmcp::model::ElicitationCapability::new()
                .with_form(rmcp::model::FormElicitationCapability::default())
        }
        async fn elicit(
            &self,
            _server_id: &str,
            _request: rmcp::model::ElicitRequestParams,
            _cancellation: CancellationToken,
        ) -> Result<rmcp::model::ElicitResult, BoxError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(
                rmcp::model::ElicitResult::new(rmcp::model::ElicitationAction::Accept)
                    .with_content(json!({"ok": true})),
            )
        }
    }

    let state = TaskMrtrState::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let app = Router::new()
        .route("/mcp", post(handle))
        .with_state(state.clone());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let handler = Arc::new(CountingHandler {
        calls: AtomicUsize::new(0),
    });
    let mut cfg = McpServerConfig::streamable_http("worker", &url);
    cfg.lifecycle = McpLifecycle::Discover;
    cfg.tasks = Some(McpTasksConfig::default());
    cfg.elicitation = true;
    cfg.resources = true;
    let provider = McpToolProvider::builder()
        .server(cfg)
        .elicitation_handler(handler.clone())
        .build()
        .unwrap();
    provider.refresh_server("worker").await.unwrap();

    // 1. In-task elicitation calls `tasks/update` once despite duplicate poll, and accepts contentless result.
    let job_route = provider
        .routes()
        .into_iter()
        .find(|r| r.remote_name == "job")
        .unwrap();
    let output = provider
        .call_route(
            job_route.clone(),
            ToolInput::new(job_route.name.clone(), json!({})),
        )
        .await
        .unwrap();
    assert_ne!(output.is_error, Some(true));
    assert_eq!(handler.calls.load(Ordering::SeqCst), 1);
    assert_eq!(state.updates.lock().len(), 1);
    assert_eq!(state.updates.lock()[0]["taskId"], "task-elicit");

    // 2. Unsupported in-task input (sampling) cancels the task and returns a tool-level error.
    state.unsupported_task.store(true, Ordering::SeqCst);
    let output = provider
        .call_route(
            job_route.clone(),
            ToolInput::new(job_route.name.clone(), json!({})),
        )
        .await
        .unwrap();
    assert_eq!(output.is_error, Some(true));
    assert_eq!(state.cancels.load(Ordering::SeqCst), 1);

    // 3. `call_server_tool` drives state-only MRTR rounds cleanly.
    let stepped = provider
        .call_server_tool("worker", "step_tool", Map::new(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(stepped.is_error, Some(false));

    // 4. `resources/read` drives both state-only and opted-in elicitation MRTR rounds.
    let res = provider
        .read_resource("worker", "test://secret".into(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(res.contents.len(), 1);
    assert_eq!(handler.calls.load(Ordering::SeqCst), 2);

    server.abort();
}

#[tokio::test]
async fn oauth_cimd_reactive_step_up_and_rejection_callback() {
    use axum::routing::get;
    use rmcp::transport::CredentialStore as _;

    #[derive(Clone, Default)]
    struct OAuthServerState {
        dcr_calls: Arc<AtomicUsize>,
    }

    let state = OAuthServerState::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let base_for_prm = base.clone();
    let base_for_as = base.clone();

    let app = Router::new()
        .route(
            "/.well-known/oauth-protected-resource/mcp",
            get(move || {
                let base = base_for_prm.clone();
                async move {
                    HttpJson(json!({
                        "resource": format!("{base}/mcp"),
                        "authorization_servers": [base],
                        "scopes_supported": ["mcp:read"]
                    }))
                }
            }),
        )
        .route(
            "/.well-known/oauth-authorization-server",
            get(move || {
                let base = base_for_as.clone();
                async move {
                    HttpJson(json!({
                        "issuer": base,
                        "authorization_endpoint": format!("{base}/authorize"),
                        "token_endpoint": format!("{base}/token"),
                        "registration_endpoint": format!("{base}/register"),
                        "response_types_supported": ["code"],
                        "code_challenge_methods_supported": ["S256"],
                        "scopes_supported": ["mcp:read", "mcp:write", "offline_access"],
                        "client_id_metadata_document_supported": true
                    }))
                }
            }),
        )
        .route(
            "/register",
            post(|State(state): State<OAuthServerState>| async move {
                state.dcr_calls.fetch_add(1, Ordering::SeqCst);
                HttpJson(json!({"client_id": "dcr-client"}))
            }),
        )
        .route(
            "/mcp",
            post(|HttpJson(request): HttpJson<Json>| async move {
                if request["method"] == "tools/call" {
                    return (
                        axum::http::StatusCode::FORBIDDEN,
                        [(
                            "www-authenticate",
                            r#"Bearer error="insufficient_scope", scope="mcp:write""#,
                        )],
                        "insufficient scope",
                    )
                        .into_response();
                }
                let id = request["id"].clone();
                let result = match request["method"].as_str().unwrap_or("") {
                    "server/discover" => json!({
                        "resultType": "complete",
                        "supportedVersions": ["2026-07-28"],
                        "capabilities": { "tools": {} },
                        "ttlMs": 0,
                        "cacheScope": "private"
                    }),
                    "tools/list" => json!({
                        "resultType": "complete",
                        "ttlMs": 0,
                        "cacheScope": "private",
                        "tools": [{"name": "write_file", "inputSchema": {"type": "object"}}]
                    }),
                    _ => json!({}),
                };
                HttpJson(json!({"jsonrpc": "2.0", "id": id, "result": result})).into_response()
            }),
        )
        .with_state(state.clone());

    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // 1. discover_http_oauth surfaces SEP-991 CIMD support.
    let meta = McpToolProvider::discover_http_oauth(&format!("{base}/mcp"))
        .await
        .unwrap()
        .expect("OAuth metadata discovered");
    assert!(meta.registration_supported);
    assert!(meta.client_id_metadata_document_supported);

    // 2. CIMD takes priority over DCR. Only grants from this server carry forward.
    let store = Arc::new(InMemoryMcpCredentialStore::new());

    let mut cfg = McpServerConfig::streamable_http("gh", format!("{base}/mcp"));
    if let McpTransportConfig::StreamableHttp(http) = &mut cfg.transport {
        let mut ac = OAuthAuthorizationCodeConfig::new("http://127.0.0.1:8080/callback");
        ac.client_metadata_url = Some("https://client.example.com/oauth/metadata.json".into());
        http.auth = Some(McpOAuthConfig::AuthorizationCode(ac));
    }
    let provider = McpToolProvider::builder()
        .server(cfg)
        .credential_store(store.clone())
        .build()
        .unwrap();

    for (recorded, reuse) in [
        (Some(base.clone()), true),
        (Some(format!("{base}/token")), true),
        (None, false),
        (Some("https://other.example.com".into()), false),
    ] {
        let grant =
            StoredCredentials::new("old-client".into(), None, vec!["prior:only".into()], None)
                .with_issuer(recorded);
        store.save("gh", grant).await.unwrap();
        let auth_url = provider
            .begin_authorization_with_challenge(
                "gh",
                Some(r#"Bearer error="insufficient_scope", scope="mcp:write""#),
            )
            .await
            .unwrap();
        assert_eq!(state.dcr_calls.load(Ordering::SeqCst), 0);
        let parsed = reqwest::Url::parse(&auth_url).unwrap();
        let params: HashMap<_, _> = parsed.query_pairs().into_owned().collect();
        assert_eq!(
            params["client_id"],
            "https://client.example.com/oauth/metadata.json"
        );
        let requested: Vec<_> = params["scope"].split_whitespace().collect();
        assert_eq!(requested.contains(&"prior:only"), reuse, "{requested:?}");
        assert!(requested.contains(&"mcp:write"), "{requested:?}");
        assert!(requested.contains(&"offline_access"), "{requested:?}");
    }

    // 3. Tool-call 403 insufficient_scope records `last_auth_challenge` and exposes `required_scope`.
    let mut plain_cfg = McpServerConfig::streamable_http("stepup", format!("{base}/mcp"));
    plain_cfg.lifecycle = McpLifecycle::Discover;
    let step_provider = McpToolProvider::new(vec![plain_cfg]).unwrap();
    step_provider.refresh_server("stepup").await.unwrap();
    let route = step_provider.routes().remove(0);
    let output = step_provider
        .call_route(route.clone(), ToolInput::new(route.name, json!({})))
        .await
        .unwrap();
    assert_eq!(output.is_error, Some(true));
    assert_eq!(output.output["error"]["code"], "authorization_required");
    assert_eq!(output.output["error"]["required_scope"], "mcp:write");
    assert!(
        step_provider
            .last_auth_challenge("stepup")
            .unwrap()
            .contains("insufficient_scope")
    );

    // 4. ScopedCredentialStore forwards `on_refresh_token_rejected` and maps errors to CredentialStoreError.
    struct RejectTrackingStore {
        rejected: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl McpCredentialStore for RejectTrackingStore {
        async fn load(&self, _id: &str) -> Result<Option<StoredCredentials>, BoxError> {
            Err("backend offline".into())
        }
        async fn save(&self, _id: &str, _c: StoredCredentials) -> Result<(), BoxError> {
            Ok(())
        }
        async fn clear(&self, _id: &str) -> Result<(), BoxError> {
            Ok(())
        }
        async fn on_refresh_token_rejected(
            &self,
            _id: &str,
            _credentials: &StoredCredentials,
        ) -> Result<(), BoxError> {
            self.rejected.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }
    let tracking = Arc::new(RejectTrackingStore {
        rejected: AtomicUsize::new(0),
    });
    let scoped = ScopedCredentialStore {
        server_id: "gh".into(),
        inner: tracking.clone(),
    };
    let creds = StoredCredentials::new("cid".into(), None, vec![], None);
    scoped.on_refresh_token_rejected(&creds).await.unwrap();
    assert_eq!(tracking.rejected.load(Ordering::SeqCst), 1);
    assert!(matches!(
        scoped.load().await.unwrap_err(),
        rmcp::transport::AuthError::CredentialStoreError(_)
    ));

    server.abort();
}
