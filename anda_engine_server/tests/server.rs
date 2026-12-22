use anda_core::{
    AgentInput, AgentOutput, BoxError, ByteBufB64, CONTENT_TYPE_CBOR, CONTENT_TYPE_JSON,
    FunctionDefinition, Json, Principal, RPCRequest, RPCResponse, Resource, Tool, ToolInput,
    ToolOutput, http_rpc,
};
use anda_engine::context::BaseCtx;
use anda_engine::engine::{AgentInfo, EchoEngineInfo, Engine, EngineCard};
use anda_engine::management::{BaseManagement, Visibility};
use anda_engine_server::{ServerBuilder, middleware::ApiKeyMiddleware, types::AppInformation};
use base64::{Engine as _, prelude::BASE64_URL_SAFE_NO_PAD};
use cose2::{Label, Sign1Message, cwt::Claims, iana};
use ed25519_dalek::{Signer, SigningKey};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

async fn build_engine() -> Arc<Engine> {
    build_configured_engine(
        Visibility::Public,
        Principal::anonymous(),
        Principal::anonymous(),
    )
    .await
}

async fn build_configured_engine(
    visibility: Visibility,
    controller: Principal,
    id: Principal,
) -> Arc<Engine> {
    let info = AgentInfo {
        handle: "anda".to_string(),
        name: "Anda".to_string(),
        description: "Test engine".to_string(),
        endpoint: "https://localhost:8443/default".to_string(),
        ..Default::default()
    };
    let engine = Engine::builder()
        .with_id(id)
        .with_info(info.clone())
        .with_management(Arc::new(BaseManagement {
            controller,
            managers: BTreeSet::new(),
            visibility,
        }))
        .register_tool(Arc::new(EchoTool("echo_tool")))
        .unwrap()
        .register_tool(Arc::new(EchoTool("hidden_tool")))
        .unwrap()
        .export_tools(vec!["echo_tool".into()])
        .register_agent(Arc::new(EchoEngineInfo::new(info)), None)
        .unwrap()
        .build("anda".to_string())
        .await
        .unwrap();
    Arc::new(engine)
}

struct EchoTool(&'static str);

impl Tool<BaseCtx> for EchoTool {
    type Args = String;
    type Output = String;

    fn name(&self) -> String {
        self.0.into()
    }
    fn description(&self) -> String {
        "Echoes a string".into()
    }
    fn definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name(),
            description: self.description(),
            parameters: serde_json::json!({"type": "string"}),
            strict: None,
        }
    }
    async fn call(
        &self,
        _ctx: BaseCtx,
        args: String,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<String>, BoxError> {
        if args == "fail" {
            return Err("requested failure".into());
        }
        Ok(ToolOutput::new(args))
    }
}

fn principal(seed: u8) -> Principal {
    Principal::self_authenticating([seed; 32])
}

fn claims(subject: Principal) -> Claims {
    Claims {
        subject: Some(subject.to_text()),
        expiration: Some((structured_logger::unix_ms() / 1000 + 3600).into()),
        ..Default::default()
    }
}

fn token(key: &SigningKey, claims: &Claims) -> String {
    token_with(key, claims, |_| {})
}

/// Signs `claims` after `edit` had a chance to change the message headers.
fn token_with(key: &SigningKey, claims: &Claims, edit: impl FnOnce(&mut Sign1Message)) -> String {
    let mut message = Sign1Message::new(Some(claims.to_vec().unwrap()));
    message.protected.set_alg(iana::AlgorithmEdDSA);
    edit(&mut message);
    let signature = key.sign(&message.prepare_signature(None, None, None).unwrap());
    message
        .set_signature(signature.to_bytes().to_vec())
        .unwrap();
    BASE64_URL_SAFE_NO_PAD.encode(message.to_vec().unwrap())
}

fn encode(json: bool, value: &impl serde::Serialize) -> Vec<u8> {
    if json {
        serde_json::to_vec(value).unwrap()
    } else {
        cbor2::to_canonical_vec(value).unwrap()
    }
}

fn decode<T: serde::de::DeserializeOwned>(json: bool, bytes: &[u8]) -> T {
    if json {
        serde_json::from_slice(bytes).unwrap()
    } else {
        cbor2::from_slice(bytes).unwrap()
    }
}

async fn call_rpc(
    endpoint: &str,
    json: bool,
    method: &str,
    args: &impl serde::Serialize,
    bearer: Option<&str>,
) -> RPCResponse {
    let body = encode(
        json,
        &RPCRequest {
            method: method.into(),
            params: encode(json, args).into(),
        },
    );
    let mut headers = http::HeaderMap::new();
    if let Some(token) = bearer {
        headers.insert("authorization", format!("Bearer {token}").parse().unwrap());
    }
    let content_type = if json {
        CONTENT_TYPE_JSON
    } else {
        CONTENT_TYPE_CBOR
    };
    let response = http_client()
        .post(endpoint)
        .headers(headers)
        .header("content-type", content_type)
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], content_type);
    decode(json, &response.bytes().await.unwrap())
}

async fn spawn_server(builder: ServerBuilder) -> String {
    let app = builder.build_router().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

async fn spawn_default_server() -> (String, Principal) {
    let engine = build_engine().await;
    let id = engine.id();
    let endpoint =
        spawn_server(ServerBuilder::new().with_engines(BTreeMap::from([(id, engine)]), None)).await;
    (endpoint, id)
}

fn http_client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn build_router_validates_engines() {
    let err = ServerBuilder::new().build_router().unwrap_err();
    assert!(err.to_string().contains("no engines registered"));

    let engine = build_engine().await;
    let id = engine.id();
    let other = Principal::from_text("aaaaa-aa").unwrap();
    let err = ServerBuilder::new()
        .with_engines(BTreeMap::from([(id, engine)]), Some(other))
        .build_router()
        .unwrap_err();
    assert!(err.to_string().contains("default engine not found"));

    let engine = build_engine().await;
    let err = ServerBuilder::new()
        .with_engines(BTreeMap::from([(other, engine)]), None)
        .build_router()
        .unwrap_err();
    assert!(err.to_string().contains(&other.to_text()));
    assert!(err.to_string().contains(&id.to_text()));
    assert!(err.to_string().contains("does not match"));
}

#[tokio::test(flavor = "current_thread")]
async fn multiple_engines_resolve_the_selected_default_and_principal_paths() {
    let first =
        build_configured_engine(Visibility::Public, Principal::anonymous(), principal(11)).await;
    let second =
        build_configured_engine(Visibility::Public, Principal::anonymous(), principal(12)).await;
    let default = second.id();
    let ids = [first.id(), second.id()];
    let endpoint = spawn_server(ServerBuilder::new().with_engines(
        BTreeMap::from([(first.id(), first), (second.id(), second)]),
        Some(default),
    ))
    .await;
    let info: AppInformation = http_client()
        .get(format!("{endpoint}/"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info.default_engine, default);
    assert_eq!(info.engines.len(), 2);
    for (path, expected) in [
        ("default".into(), default),
        (ids[0].to_text(), ids[0]),
        (ids[1].to_text(), ids[1]),
    ] {
        let card: EngineCard = http_rpc(
            &http_client(),
            &format!("{endpoint}/{path}"),
            "information",
            &(),
        )
        .await
        .unwrap();
        assert_eq!(card.id, expected);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn discovery_honors_accept_weights_wildcards_and_exclusions() {
    let (endpoint, _) = spawn_default_server().await;
    let client = http_client();
    let cases = [
        (
            "application/json, application/cbor;q=0",
            Some(CONTENT_TYPE_JSON),
        ),
        (
            "application/json;q=0.2, application/cbor;q=0.8",
            Some(CONTENT_TYPE_CBOR),
        ),
        (
            "application/json;q=0.8, application/cbor;q=0.2",
            Some(CONTENT_TYPE_JSON),
        ),
        ("Application/CBOR;Q=1.000", Some(CONTENT_TYPE_CBOR)),
        ("*/*", Some(CONTENT_TYPE_JSON)),
        (
            "application/*;q=0.8, application/json;q=0",
            Some(CONTENT_TYPE_CBOR),
        ),
        ("application/cbor;q=0, */*;q=1", Some(CONTENT_TYPE_JSON)),
        ("application/json;q=0, application/cbor;q=0", None),
        ("text/plain", None),
        ("application/json+xml", None),
        ("application/*+json", None),
        ("application/cbor;q=1.001", None),
    ];
    for path in [
        "/",
        "/.well-known/information",
        "/.well-known/agents",
        "/.well-known/agents/default",
    ] {
        for (accept, expected) in cases {
            let response = client
                .get(format!("{endpoint}{path}"))
                .header("accept", accept)
                .send()
                .await
                .unwrap();
            assert_eq!(response.headers()["vary"], "Accept");
            if path != "/.well-known/agents/default" {
                assert_eq!(response.headers()["cache-control"], "no-store");
            }
            match expected {
                Some(content_type) => {
                    assert_eq!(response.status(), 200, "{path}: {accept}");
                    assert_eq!(response.headers()["content-type"], content_type, "{accept}");
                }
                None => assert_eq!(response.status(), 406, "{path}: {accept}"),
            }
        }
    }
    let response = client
        .get(format!("{endpoint}/"))
        .header("accept", "application/json;q=0.1")
        .header("accept", "application/cbor;q=0.9")
        .send()
        .await
        .unwrap();
    assert_eq!(response.headers()["content-type"], CONTENT_TYPE_CBOR);
}

#[tokio::test(flavor = "current_thread")]
async fn discovery_preserves_metadata_and_vary_under_compression() {
    use anda_engine_server::middleware::CompressionMiddleware;
    let engine = build_engine().await;
    let extra = BTreeMap::from([(
        "nested".into(),
        serde_json::json!({"items": [1, true, "value"]}),
    )]);
    let endpoint = spawn_server(
        ServerBuilder::new()
            .with_engines(BTreeMap::from([(engine.id(), engine)]), None)
            .with_extra_info(extra.clone())
            .with_middleware(CompressionMiddleware::default()),
    )
    .await;
    let client = http_client();
    for json in [false, true] {
        let content_type = if json {
            CONTENT_TYPE_JSON
        } else {
            CONTENT_TYPE_CBOR
        };
        let response = client
            .get(format!("{endpoint}/"))
            .header("accept", content_type)
            .header("accept-encoding", "gzip")
            .send()
            .await
            .unwrap();
        let info: AppInformation = decode(json, &response.bytes().await.unwrap());
        assert_eq!(info.extra_info, extra);
    }
    let response = client
        .get(format!("{endpoint}/.well-known/agents/default"))
        .header("accept-encoding", "gzip")
        .send()
        .await
        .unwrap();
    let vary: Vec<_> = response
        .headers()
        .get_all("vary")
        .iter()
        .flat_map(|value| value.to_str().unwrap().split(',').map(str::trim))
        .collect();
    assert!(
        vary.iter()
            .any(|value| value.eq_ignore_ascii_case("accept"))
    );
    assert!(
        vary.iter()
            .any(|value| value.eq_ignore_ascii_case("accept-encoding"))
    );
    let card: EngineCard = response.json().await.unwrap();
    assert!(
        card.tools
            .iter()
            .any(|tool| tool.definition.name == "echo_tool")
    );
    assert!(
        !card
            .tools
            .iter()
            .any(|tool| tool.definition.name == "hidden_tool")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn tool_rpc_preserves_success_errors_and_visibility_in_both_formats() {
    let (endpoint, _) = spawn_default_server().await;
    for json in [false, true] {
        let input = ToolInput::new("echo_tool".into(), serde_json::json!("hello"));
        let bytes = call_rpc(
            &format!("{endpoint}/default"),
            json,
            "tool_call",
            &(input,),
            None,
        )
        .await
        .unwrap();
        let output: ToolOutput<Json> = decode(json, &bytes);
        assert_eq!(output.output, "hello");
        for (name, args, error) in [
            ("echo_tool", serde_json::json!("fail"), "requested failure"),
            ("echo_tool", serde_json::json!(123), "invalid args"),
            ("missing_tool", Json::Null, "not found"),
            ("hidden_tool", Json::Null, "not found"),
        ] {
            let result = call_rpc(
                &format!("{endpoint}/default"),
                json,
                "tool_call",
                &(ToolInput::new(name.into(), args),),
                None,
            )
            .await;
            assert!(result.unwrap_err().contains(error));
        }
        let result = call_rpc(
            &format!("{endpoint}/default"),
            json,
            "agent_run",
            &(AgentInput::new("missing_agent".into(), "hello".into()),),
            None,
        )
        .await;
        assert!(result.unwrap_err().contains("not found"));
        // Invalid outer argument shape must remain an RPC error in each codec.
        for method in ["tool_call", "agent_run"] {
            let result = call_rpc(&format!("{endpoint}/default"), json, method, &(), None).await;
            assert!(result.unwrap_err().contains("failed to decode params"));
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn private_engine_rejects_anonymous_and_other_users_but_accepts_controller() {
    let issuer = SigningKey::from_bytes(&[20; 32]);
    let controller = token(&issuer, &claims(principal(21)));
    let user = token(&issuer, &claims(principal(22)));
    let engine =
        build_configured_engine(Visibility::Private, principal(21), Principal::anonymous()).await;
    let endpoint = spawn_server(
        ServerBuilder::new()
            .with_engines(BTreeMap::from([(engine.id(), engine)]), None)
            .with_ed25519_pubkeys(vec![issuer.verifying_key()]),
    )
    .await;
    for json in [false, true] {
        for (bearer, allowed) in [
            (None, false),
            (Some(user.as_str()), false),
            (Some(controller.as_str()), true),
        ] {
            let result = call_rpc(
                &format!("{endpoint}/default"),
                json,
                "agent_run",
                &(AgentInput::new("".into(), "hello".into()),),
                bearer,
            )
            .await;
            assert_eq!(result.is_ok(), allowed);
            let result = call_rpc(
                &format!("{endpoint}/default"),
                json,
                "tool_call",
                &(ToolInput::new(
                    "echo_tool".into(),
                    serde_json::json!("hello"),
                ),),
                bearer,
            )
            .await;
            assert_eq!(result.is_ok(), allowed);
        }
    }
    let card: EngineCard = http_rpc(
        &http_client(),
        &format!("{endpoint}/default"),
        "information",
        &(),
    )
    .await
    .unwrap();
    assert!(
        card.tools
            .iter()
            .all(|tool| tool.definition.name != "hidden_tool")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cwt_authentication_checks_signatures_subjects_and_validity() {
    let key = SigningKey::from_bytes(&[41; 32]);
    let other = SigningKey::from_bytes(&[42; 32]);
    let subject = principal(43);
    let now = structured_logger::unix_ms() / 1000;
    let valid = claims(subject);
    let engine =
        build_configured_engine(Visibility::Private, subject, Principal::anonymous()).await;
    let endpoint = spawn_server(
        ServerBuilder::new()
            .with_engines(BTreeMap::from([(engine.id(), engine)]), None)
            .with_ed25519_pubkeys(vec![key.verifying_key()]),
    )
    .await;
    // The last form is the legacy `ByteBufB64` text encoding.
    for prefix in ["Bearer ", "bearer ", "BEARER ", "Bearer  ", "Bearer b64:"] {
        let response = http_client()
            .get(format!("{endpoint}/"))
            .header("authorization", format!("{prefix}{}", token(&key, &valid)))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(
            response.json::<AppInformation>().await.unwrap().caller,
            subject
        );
    }
    for json in [false, true] {
        let body = encode(
            json,
            &RPCRequest {
                method: "agent_run".into(),
                params: encode(json, &(AgentInput::new("".into(), "hello".into()),)).into(),
            },
        );
        let response = http_client()
            .post(format!("{endpoint}/default"))
            .header(
                "content-type",
                if json {
                    CONTENT_TYPE_JSON
                } else {
                    CONTENT_TYPE_CBOR
                },
            )
            .header("authorization", format!("bearer {}", token(&key, &valid)))
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert!(decode::<RPCResponse>(json, &response.bytes().await.unwrap()).is_ok());
    }
    // Fully-specified Ed25519 (RFC 9864, default in cose2) is accepted alongside legacy EdDSA.
    let ed25519_token = token_with(&key, &valid, |message| {
        message.protected.set_alg(iana::AlgorithmEd25519);
    });
    let response = http_client()
        .get(format!("{endpoint}/"))
        .bearer_auth(ed25519_token)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.json::<AppInformation>().await.unwrap().caller,
        subject
    );
    // Tokens just inside the five-minute clock skew are still accepted.
    for skewed in [
        Claims {
            expiration: Some((now - 240).into()),
            ..valid.clone()
        },
        Claims {
            not_before: Some((now + 240).into()),
            ..valid.clone()
        },
    ] {
        let response = http_client()
            .get(format!("{endpoint}/"))
            .bearer_auth(token(&key, &skewed))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
    }
    let invalid = [
        "not-a-token".to_string(),
        token(&other, &valid),
        // Correctly signed, but with headers the server must not ignore.
        token_with(&key, &valid, |message| {
            message.protected.set_alg(iana::AlgorithmES256K);
        }),
        token_with(&key, &valid, |message| {
            message.protected.set_crit(vec![Label::Int(1000)]);
            message.protected.insert(1000, true);
        }),
        token(
            &key,
            &Claims {
                expiration: None,
                ..valid.clone()
            },
        ),
        token(
            &key,
            &Claims {
                expiration: Some((now - 600).into()),
                ..valid.clone()
            },
        ),
        token(
            &key,
            &Claims {
                not_before: Some((now + 600).into()),
                ..valid.clone()
            },
        ),
        token(
            &key,
            &Claims {
                subject: None,
                ..valid.clone()
            },
        ),
        token(
            &key,
            &Claims {
                subject: Some("not-a-principal".into()),
                ..valid
            },
        ),
    ];
    for token in invalid {
        let response = http_client()
            .get(format!("{endpoint}/"))
            .header("authorization", format!("bearer {token}"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 401);
        assert_eq!(response.headers()["cache-control"], "no-store");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn request_body_limit_and_middleware_order_remain_intact() {
    let engine = build_engine().await;
    let events = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut builder =
        ServerBuilder::new().with_engines(BTreeMap::from([(engine.id(), engine)]), None);
    for name in ["A", "B"] {
        let events = events.clone();
        builder = builder.with_request_middleware(move |req, next| {
            let events = events.clone();
            async move {
                events.lock().unwrap().push((name, "before"));
                let response = next.run(req).await;
                events.lock().unwrap().push((name, "after"));
                response
            }
        });
    }
    let endpoint = spawn_server(builder).await;
    assert_eq!(
        http_client()
            .get(format!("{endpoint}/"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        *events.lock().unwrap(),
        [
            ("B", "before"),
            ("A", "before"),
            ("A", "after"),
            ("B", "after")
        ]
    );
    let response = http_client()
        .post(format!("{endpoint}/default"))
        .header("content-type", CONTENT_TYPE_JSON)
        .body(vec![b' '; 2 * 1024 * 1024 + 1])
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 413);
}

#[tokio::test(flavor = "current_thread")]
async fn information_endpoints_serve_json_and_cbor() {
    let (endpoint, id) = spawn_default_server().await;
    let client = http_client();

    // default content type is JSON, caller is anonymous
    for path in ["/", "/.well-known/information", "/.well-known/agents"] {
        let res = client
            .get(format!("{endpoint}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
        let info: AppInformation = res.json().await.unwrap();
        assert_eq!(info.default_engine, id);
        assert_eq!(info.caller, Principal::anonymous());
        assert_eq!(info.engines.len(), 1);
        assert_eq!(info.engines[0].handle, "anda");
    }

    // CBOR via Accept header
    let res = client
        .get(format!("{endpoint}/"))
        .header(http::header::ACCEPT, CONTENT_TYPE_CBOR)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    assert_eq!(
        res.headers().get(http::header::CONTENT_TYPE).unwrap(),
        CONTENT_TYPE_CBOR
    );
    let body = res.bytes().await.unwrap();
    let info: AppInformation = cbor2::from_slice(&body[..]).unwrap();
    assert_eq!(info.default_engine, id);

    // engine information endpoint
    for path in [
        "/.well-known/agents/default".to_string(),
        format!("/.well-known/agents/{}", id.to_text()),
    ] {
        let res = client
            .get(format!("{endpoint}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
        let card: EngineCard = res.json().await.unwrap();
        assert_eq!(card.id, id);
        assert_eq!(card.info.handle, "anda");
        assert!(card.agents.iter().any(|f| f.definition.name == "anda"));
    }

    let res = client
        .get(format!("{endpoint}/.well-known/agents/not-a-principal"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 400);
    assert!(res.text().await.unwrap().contains("invalid engine id"));

    let res = client
        .get(format!("{endpoint}/.well-known/agents/aaaaa-aa"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 404);
    assert!(res.text().await.unwrap().contains("not found"));
}

#[tokio::test(flavor = "current_thread")]
async fn rpc_handles_cbor_requests_and_errors() {
    let (endpoint, id) = spawn_default_server().await;
    let client = http_client();
    let url = format!("{endpoint}/default");

    let card: EngineCard = http_rpc(&client, &url, "information", &()).await.unwrap();
    assert_eq!(card.id, id);

    let output: AgentOutput = http_rpc(
        &client,
        &url,
        "agent_run",
        &(AgentInput::new("".to_string(), "hello".to_string()),),
    )
    .await
    .unwrap();
    assert!(output.content.contains("anda"));

    // engine id in the path is also supported
    let card: EngineCard = http_rpc(
        &client,
        &format!("{endpoint}/{}", id.to_text()),
        "information",
        &(),
    )
    .await
    .unwrap();
    assert_eq!(card.id, id);

    let err = http_rpc::<EngineCard>(&client, &url, "bogus_method", &())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("not implemented"));

    let err = http_rpc::<EngineCard>(&client, &format!("{endpoint}/aaaaa-aa"), "information", &())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("not found"));

    // invalid engine id in the path is rejected before dispatch
    let body = cbor2::to_canonical_vec(&RPCRequest {
        method: "information".to_string(),
        params: ByteBufB64::default(),
    })
    .unwrap();
    let res = client
        .post(format!("{endpoint}/not-a-principal"))
        .header(http::header::CONTENT_TYPE, CONTENT_TYPE_CBOR)
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 400);
    assert!(res.text().await.unwrap().contains("invalid engine id"));
}

#[tokio::test(flavor = "current_thread")]
async fn rpc_handles_json_requests() {
    let (endpoint, id) = spawn_default_server().await;
    let client = http_client();

    let params =
        serde_json::to_vec(&(AgentInput::new("".to_string(), "hello".to_string()),)).unwrap();
    let req = RPCRequest {
        method: "agent_run".to_string(),
        params: ByteBufB64::from(params),
    };
    let res = client
        .post(format!("{endpoint}/default"))
        .header(http::header::CONTENT_TYPE, CONTENT_TYPE_JSON)
        .body(serde_json::to_vec(&req).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    assert_eq!(
        res.headers().get(http::header::CONTENT_TYPE).unwrap(),
        CONTENT_TYPE_JSON
    );
    let body = res.bytes().await.unwrap();
    let res: RPCResponse = serde_json::from_slice(&body).unwrap();
    let output: AgentOutput = serde_json::from_slice(&res.unwrap()).unwrap();
    assert!(output.content.contains("anda"));

    let req = RPCRequest {
        method: "information".to_string(),
        params: ByteBufB64::from(serde_json::to_vec(&()).unwrap()),
    };
    let res = client
        .post(format!("{endpoint}/default"))
        .header(http::header::CONTENT_TYPE, CONTENT_TYPE_JSON)
        .body(serde_json::to_vec(&req).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    let body = res.bytes().await.unwrap();
    let res: RPCResponse = serde_json::from_slice(&body).unwrap();
    let card: EngineCard = serde_json::from_slice(&res.unwrap()).unwrap();
    assert_eq!(card.id, id);
}

#[tokio::test(flavor = "current_thread")]
async fn rpc_body_codec_follows_content_type() {
    let (endpoint, id) = spawn_default_server().await;
    let client = http_client();
    let url = format!("{endpoint}/default");
    let information = RPCRequest {
        method: "information".to_string(),
        params: ByteBufB64::from(cbor2::to_canonical_vec(&()).unwrap()),
    };

    // A structured-syntax suffix selects the codec like the bare media type.
    let res = client
        .post(&url)
        .header(http::header::CONTENT_TYPE, "application/vnd.anda+cbor")
        .body(cbor2::to_canonical_vec(&information).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    assert_eq!(
        res.headers().get(http::header::CONTENT_TYPE).unwrap(),
        CONTENT_TYPE_CBOR
    );
    let res: RPCResponse = cbor2::from_slice(&res.bytes().await.unwrap()).unwrap();
    let card: EngineCard = cbor2::from_slice(&res.unwrap()).unwrap();
    assert_eq!(card.id, id);

    for content_type in [
        None,
        Some("text/plain"),
        Some("application/xml"),
        Some("application/json+xml"),
    ] {
        let mut req = client
            .post(&url)
            .body(cbor2::to_canonical_vec(&information).unwrap());
        if let Some(content_type) = content_type {
            req = req.header(http::header::CONTENT_TYPE, content_type);
        }
        assert_eq!(req.send().await.unwrap().status(), 415, "{content_type:?}");
    }

    for content_type in [CONTENT_TYPE_CBOR, CONTENT_TYPE_JSON] {
        let res = client
            .post(&url)
            .header(http::header::CONTENT_TYPE, content_type)
            .body(vec![0xff, b'{'])
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 400, "{content_type}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn unsupported_credential_is_rejected_not_downgraded_to_anonymous() {
    let issuer = SigningKey::from_bytes(&[51; 32]);
    let valid = token(&issuer, &claims(principal(52)));
    let bearer = format!("Bearer {valid}");
    let authorization = ("authorization", bearer.as_str());
    let client = http_client();
    let body = cbor2::to_canonical_vec(&RPCRequest {
        method: "information".to_string(),
        params: ByteBufB64::default(),
    })
    .unwrap();

    // Falling through to anonymous would turn a call the client believes to be
    // authenticated into an unattributable one that a public engine still runs.
    // This includes the signed envelopes that servers before 0.22 accepted.
    let credentials = [
        ("authorization", "ICP bm90LWFuLWVudmVsb3Bl"),
        ("authorization", "Basic dXNlcjpwYXNz"),
        ("authorization", "Bearer"),
        ("ic-auth-pubkey", "AQEBAQ"),
        ("ic-auth-signature", "AQEBAQ"),
        ("ic-auth-content-digest", "AQEBAQ"),
        ("ic-auth-delegation", "AQEBAQ"),
        ("ic-auth-user", "aaaaa-aa"),
    ];
    for trusted in [vec![], vec![issuer.verifying_key()]] {
        let has_trusted_key = !trusted.is_empty();
        let engine = build_engine().await;
        let endpoint = spawn_server(
            ServerBuilder::new()
                .with_engines(BTreeMap::from([(engine.id(), engine)]), None)
                .with_ed25519_pubkeys(trusted),
        )
        .await;
        let status = async |credentials: &[(&'static str, &str)]| {
            let mut headers = http::HeaderMap::new();
            for &(name, value) in credentials {
                headers.append(name, value.parse().unwrap());
            }
            let rpc = client
                .post(format!("{endpoint}/default"))
                .header(http::header::CONTENT_TYPE, CONTENT_TYPE_CBOR)
                .headers(headers.clone())
                .body(body.clone())
                .send()
                .await
                .unwrap()
                .status();
            let info = client
                .get(format!("{endpoint}/"))
                .headers(headers)
                .send()
                .await
                .unwrap()
                .status();
            assert_eq!(rpc, info);
            rpc.as_u16()
        };
        for credential in credentials {
            assert_eq!(status(&[credential]).await, 401, "{credential:?}");
            // A valid bearer must not hide a second or retired credential.
            if has_trusted_key {
                assert_eq!(
                    status(&[authorization, credential]).await,
                    401,
                    "{credential:?}"
                );
            }
        }
        // A valid token is only usable once its issuer is trusted.
        assert_eq!(
            status(&[authorization]).await,
            if has_trusted_key { 200 } else { 401 }
        );
        // An unrelated header is no credential: anonymous access still works.
        assert_eq!(status(&[("x-request-id", "1")]).await, 200);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn api_key_middleware_guards_requests() {
    let engine = build_engine().await;
    let id = engine.id();
    let endpoint = spawn_server(
        ServerBuilder::new()
            .with_engines(BTreeMap::from([(id, engine)]), None)
            .with_middleware(ApiKeyMiddleware::new("secret-key").exempt_path("/")),
    )
    .await;
    let client = http_client();

    // exempt path works without a key
    let res = client.get(format!("{endpoint}/")).send().await.unwrap();
    assert_eq!(res.status(), 200);

    let guarded = format!("{endpoint}/.well-known/information");
    let res = client.get(&guarded).send().await.unwrap();
    assert_eq!(res.status(), 401);

    let res = client
        .get(&guarded)
        .header("x-api-key", "wrong-key")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 401);

    let res = client
        .get(&guarded)
        .header("x-api-key", "secret-key")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
}

#[tokio::test(flavor = "current_thread")]
async fn api_key_middleware_exempts_prefix() {
    let engine = build_engine().await;
    let id = engine.id();
    let endpoint = spawn_server(
        ServerBuilder::new()
            .with_engines(BTreeMap::from([(id, engine)]), None)
            .with_middleware(ApiKeyMiddleware::new("secret-key").exempt_prefix("/.well-known/")),
    )
    .await;
    let client = http_client();

    // Both the static and the dynamic-segment discovery routes under the
    // exempt prefix bypass the key.
    for path in [
        "/.well-known/information".to_string(),
        "/.well-known/agents".to_string(),
        format!("/.well-known/agents/{}", id.to_text()),
    ] {
        let res = client
            .get(format!("{endpoint}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200, "path {path} should be exempt");
    }

    // A path outside the prefix is still guarded.
    let res = client.get(format!("{endpoint}/")).send().await.unwrap();
    assert_eq!(res.status(), 401);
}
