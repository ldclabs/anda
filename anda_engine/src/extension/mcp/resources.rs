//! Explicit resource access over the same authenticated SDK sessions.

use super::{
    McpToolProvider,
    catalog::{Registration, collect_pages},
    http_client,
    router::MRTR_STATE_ROUND_DELAY,
};
use anda_core::{BoxError, CancellationToken};
use rmcp::model::{
    DEFAULT_MRTR_MAX_ROUNDS, InputRequest, ReadResourceDirectoryRequestParams,
    ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult, Resource,
    ResourceTemplate,
};
use std::{collections::BTreeMap, sync::Arc, time::Duration};

impl McpToolProvider {
    /// Lists a bounded live resource catalog. Requires the server's `resources` opt-in.
    pub async fn list_resources(
        &self,
        server_id: &str,
        cancellation: CancellationToken,
    ) -> Result<Vec<Resource>, BoxError> {
        let config = self.server_config(server_id)?;
        if !config.resources {
            return Err("MCP resources are disabled for this server".into());
        }
        let result: Result<Vec<Resource>, BoxError> = tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err("MCP resource listing cancelled".into()),
            _ = config.cancelled.cancelled() => Err("MCP server removed".into()),
            result = tokio::time::timeout(Duration::from_secs(config.timeouts.setup_secs + config.timeouts.list_secs), async {
                let session = self.ensure_session(&config).await?;
                let peer = session.service.lock().await.peer().clone();
                collect_pages(&config.limits, |params| { let peer = peer.clone(); async move {
                    let page = http_client::retry_read(|| peer.list_resources(params.clone())).await?;
                    Ok((page.resources, page.next_cursor))
                }}).await
            }) => result.map_err(|_| BoxError::from("MCP resource listing timed out"))?,
        };
        if let Err(err) = &result {
            config.record_auth_challenge(err.as_ref());
        }
        result
    }

    /// Lists bounded resource templates. No resource is read implicitly.
    pub async fn list_resource_templates(
        &self,
        server_id: &str,
        cancellation: CancellationToken,
    ) -> Result<Vec<ResourceTemplate>, BoxError> {
        let config = self.server_config(server_id)?;
        if !config.resources {
            return Err("MCP resources are disabled for this server".into());
        }
        let result: Result<Vec<ResourceTemplate>, BoxError> = tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err("MCP resource listing cancelled".into()),
            _ = config.cancelled.cancelled() => Err("MCP server removed".into()),
            result = tokio::time::timeout(Duration::from_secs(config.timeouts.setup_secs + config.timeouts.list_secs), async {
                let session = self.ensure_session(&config).await?;
                let peer = session.service.lock().await.peer().clone();
                collect_pages(&config.limits, |params| { let peer = peer.clone(); async move {
                    let page = http_client::retry_read(|| peer.list_resource_templates(params.clone())).await?;
                    Ok((page.resource_templates, page.next_cursor))
                }}).await
            }) => result.map_err(|_| BoxError::from("MCP resource listing timed out"))?,
        };
        if let Err(err) = &result {
            config.record_auth_challenge(err.as_ref());
        }
        result
    }

    /// Lists direct children of a directory resource via `resources/directory/read`
    /// (SEP-2640). Requires the server's `resources` opt-in and server support for
    /// directory reads.
    pub async fn read_resource_directory(
        &self,
        server_id: &str,
        uri: String,
        cancellation: CancellationToken,
    ) -> Result<Vec<Resource>, BoxError> {
        let config = self.server_config(server_id)?;
        if !config.resources {
            return Err("MCP resources are disabled for this server".into());
        }
        if uri.len() > config.limits.cursor_bytes {
            return Err("MCP resource URI limit exceeded".into());
        }
        let result: Result<Vec<Resource>, BoxError> = tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err("MCP resource directory read cancelled".into()),
            _ = config.cancelled.cancelled() => Err("MCP server removed".into()),
            result = tokio::time::timeout(Duration::from_secs(config.timeouts.setup_secs + config.timeouts.list_secs), async {
                let session = self.ensure_session(&config).await?;
                let peer = session.service.lock().await.peer().clone();
                collect_pages(&config.limits, |params| {
                    let peer = peer.clone();
                    let uri = uri.clone();
                    async move {
                        let mut req = ReadResourceDirectoryRequestParams::new(uri);
                        if let Some(cursor) = params.and_then(|p| p.cursor) {
                            req = req.with_cursor(cursor);
                        }
                        let page = http_client::retry_read(|| {
                            peer.read_resource_directory(req.clone())
                        })
                        .await?;
                        Ok((page.resources, page.next_cursor))
                    }
                })
                .await
            }) => result.map_err(|_| BoxError::from("MCP resource directory read timed out"))?,
        };
        if let Err(err) = &result {
            config.record_auth_challenge(err.as_ref());
        }
        result
    }

    /// Reads an explicit URI from the selected server, driving bounded MRTR
    /// (SEP-2322) continuation and opted-in elicitation rounds when requested.
    /// Does not dereference the URI locally or forward conversation history.
    /// Results remain subject to the transport budget.
    pub async fn read_resource(
        &self,
        server_id: &str,
        uri: String,
        cancellation: CancellationToken,
    ) -> Result<ReadResourceResult, BoxError> {
        let config = self.server_config(server_id)?;
        if !config.resources {
            return Err("MCP resources are disabled for this server".into());
        }
        self.read_resource_inner(&config, uri, &cancellation).await
    }

    pub(super) async fn read_resource_inner(
        &self,
        config: &Arc<Registration>,
        uri: String,
        cancellation: &CancellationToken,
    ) -> Result<ReadResourceResult, BoxError> {
        if uri.len() > config.limits.cursor_bytes {
            return Err("MCP resource URI limit exceeded".into());
        }
        let request_timeout = Duration::from_secs(config.timeouts.request_secs);
        let result: Result<ReadResourceResult, BoxError> = tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err("MCP resource read cancelled".into()),
            _ = config.cancelled.cancelled() => Err("MCP server removed".into()),
            result = tokio::time::timeout(config.timeouts.call(), async {
                let session = self.ensure_session(config).await?;
                let peer = session.service.lock().await.peer().clone();
                let mut params = ReadResourceRequestParams::new(uri.clone());
                for round in 0..DEFAULT_MRTR_MAX_ROUNDS {
                    let response = tokio::select! {
                        biased;
                        _ = cancellation.cancelled() => return Err("MCP resource read cancelled".into()),
                        response = tokio::time::timeout(request_timeout, async {
                            if round == 0 {
                                http_client::retry_read(|| peer.read_resource_once(params.clone())).await
                            } else {
                                Ok(peer.read_resource_once(params.clone()).await?)
                            }
                        }) => response.map_err(|_| format!("MCP resource {uri} request timed out"))??,
                    };
                    match response {
                        ReadResourceResponse::Complete(result) => return Ok(result),
                        ReadResourceResponse::InputRequired(result) => {
                            if let Some(requests) = result
                                .input_requests
                                .as_ref()
                                .filter(|requests| !requests.is_empty())
                            {
                                let Some(dispatcher) = session.elicitation.as_ref().filter(|_| {
                                    requests
                                        .values()
                                        .all(|req| matches!(req, InputRequest::Elicitation(_)))
                                }) else {
                                    let keys: Vec<&str> =
                                        requests.keys().map(String::as_str).collect();
                                    return Err(format!(
                                        "MCP resource {uri} on server {} requires unsupported \
                                         client-side input (requests: {})",
                                        config.id,
                                        keys.join(", ")
                                    )
                                    .into());
                                };
                                let mut responses = BTreeMap::new();
                                for (key, request) in requests {
                                    let InputRequest::Elicitation(request) = request else {
                                        unreachable!()
                                    };
                                    let response = dispatcher
                                        .elicit(request.params.clone(), cancellation)
                                        .await?;
                                    responses.insert(key.clone(), serde_json::to_value(response)?);
                                }
                                params.input_responses = Some(responses);
                                params.request_state = result.request_state;
                                continue;
                            }
                            let Some(request_state) = result.request_state else {
                                return Err(format!(
                                    "MCP resource {uri} returned an input_required result with \
                                     neither input requests nor request state"
                                )
                                .into());
                            };
                            params.request_state = Some(request_state);
                            params.input_responses = None;
                            tokio::select! {
                                biased;
                                _ = cancellation.cancelled() => return Err("MCP resource read cancelled".into()),
                                _ = tokio::time::sleep(MRTR_STATE_ROUND_DELAY) => {}
                            }
                        }
                        other => {
                            return Err(format!(
                                "MCP resource {uri} returned an unsupported response: {other:?}"
                            )
                            .into());
                        }
                    }
                }
                Err(format!(
                    "MCP resource {uri} did not complete within {DEFAULT_MRTR_MAX_ROUNDS} \
                     input_required rounds"
                )
                .into())
            }) => result.map_err(|_| BoxError::from("MCP resource read timed out"))?,
        };
        if let Err(err) = &result {
            config.record_auth_challenge(err.as_ref());
        }
        result
    }
}
