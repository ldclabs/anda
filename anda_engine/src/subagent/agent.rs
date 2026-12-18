use super::*;

/// Configurable worker agent that can be registered at runtime.
#[derive(Clone, Default, Deserialize, Serialize)]
pub struct SubAgent {
    /// Unique lowercase agent name.
    pub name: String,
    /// Short capability summary exposed to the model.
    pub description: String,
    /// System instructions used when running this subagent.
    pub instructions: String,

    /// Tool names this subagent is allowed to call.
    #[serde(default)]
    pub tools: Vec<String>,

    /// Resource tags this subagent can consume.
    #[serde(default)]
    pub tags: Vec<String>,

    /// Optional JSON schema that constrains the subagent's final output.
    #[serde(default)]
    pub output_schema: Option<Json>,

    /// Optional default model label used to run this subagent.
    #[serde(default)]
    pub model: String,

    /// Optional default reasoning/thinking effort used to run this subagent.
    #[serde(default, deserialize_with = "deserialize_optional_model_effort")]
    pub effort: Option<ModelEffort>,

    /// Optional idle timeout, in seconds, for this subagent's sessions.
    ///
    /// When a session has no running background task and receives no new input for this long, its
    /// runner ends and the session is reclaimed. `0` keeps the engine default
    /// (60 seconds); any positive value is clamped to the background-task wait
    /// ceiling (1 hour) so a session can never outlive it. Only
    /// affects session mode; blocking runs ignore it.
    #[serde(default)]
    pub idle_timeout: u64,

    /// Active background sessions owned by this subagent.
    #[serde(skip)]
    pub subsessions: Arc<SubSessions>,
}

impl SubAgent {
    /// Lowercased set of callables this subagent is permitted to execute.
    ///
    /// This is enforced by the completion runner (see
    /// [`CompletionRunner::set_allowed_callables`]), not just used to filter the
    /// definitions sent to the model. An empty `tools` list means the subagent
    /// may not call any tool or agent.
    fn allowed_callables(&self) -> BTreeSet<String> {
        self.tools
            .iter()
            .map(|tool| tool.to_ascii_lowercase())
            .collect()
    }

    fn definition_description(&self) -> String {
        let mut parts = vec![self.description.trim().to_string()];
        if parts[0].is_empty() {
            parts[0] = "Delegated subagent worker.".to_string();
        }

        if !self.tags.is_empty() {
            parts.push(format!(
                "Tags: {}.",
                summarize_items(&self.tags, SUBAGENT_METADATA_LIST_LIMIT)
            ));
        }

        if !self.tools.is_empty() {
            parts.push(format!(
                "Allowed tools: {}.",
                summarize_items(&self.tools, SUBAGENT_METADATA_LIST_LIMIT)
            ));
        }

        if self.output_schema.is_some() {
            parts.push("Returns structured output.".to_string());
        }

        if let Some(model) = selected_model_label(&self.model) {
            parts.push(format!("Default model label: {model}."));
        }

        if let Some(effort) = self.effort {
            parts.push(format!("Default effort: {effort}."));
        }

        if self.idle_timeout > 0 {
            parts.push(format!("Session idle timeout: {}s.", self.idle_timeout));
        }

        parts.join(" ")
    }
}

impl Agent<AgentCtx> for SubAgent {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name(),
            description: self.definition_description(),
            parameters: json!({
                "type": "object",
                "description": "Run this subagent as a focused worker process. The caller acts as the scheduler: use blocking mode for short one-shot work, or session mode for long-running, parallel, asynchronous, or follow-up work. Keep each prompt as a self-contained handoff.",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Self-contained task handoff for this subagent (or the command argument when `action` is a session control action such as `wait`, `message`, `steer`, `stop_task`, `stop`, or `cancel`; may be empty for `status`/`wait`). Include objective, context/resources, constraints, dependencies, expected deliverable, success criteria, and what progress/final output should contain. Legacy `/command` syntax (`/status`, `/wait <after_sequence> [timeout_ms]`, `/message <text>`, `/steer <guidance>`, `/stop_task <task_id>`, `/stop <reason>`, `/cancel <reason>`) also remains supported when `action` is null or `run`."
                    },
                    "action": {
                        "type": ["string", "null"],
                        "enum": ["run", "status", "wait", "message", "steer", "stop_task", "stop", "cancel", null],
                        "description": "Optional structured session control action. Use null or `run` for a normal task (or `/command` prompt). Control actions (`status`, `wait`, `message`, `steer`, `stop_task`, `stop`, `cancel`) require a non-empty `session` ID and read their argument from `prompt`.",
                        "default": null
                    },
                    "session": {
                        "type": "string",
                        "description": "Optional case-insensitive session alias, at most 128 bytes, isolated by caller and host-created root task scope. Leave empty for blocking one-shot work. Provide a stable ID for non-blocking, parallel, asynchronous, or follow-up work; reuse it to continue the same conversation.",
                        "default": ""
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model label for this subagent run. Leave empty to use the subagent default model or the caller context model.",
                        "default": ""
                    },
                    "effort": {
                        "type": ["string", "null"],
                        "enum": ["minimal", "low", "medium", "high", "max", null],
                        "description": "Optional reasoning/thinking effort for this subagent run. Use null to keep the subagent default.",
                        "default": null
                    },
                },
                "required": ["prompt", "action", "session", "model", "effort"],
                "additionalProperties": false
            }),
            strict: Some(true),
        }
    }

    fn tool_dependencies(&self) -> Vec<String> {
        self.tools.clone()
    }

    fn supported_resource_tags(&self) -> Vec<String> {
        self.tags.clone()
    }

    async fn run(
        &self,
        ctx: AgentCtx,
        prompt: String,
        resources: Vec<Resource>,
    ) -> Result<AgentOutput, BoxError> {
        // Direct Agent::run callers may pass a clone; keep per-worker hook/identity writes local.
        let mut ctx = ctx;
        let inherited_state = ctx.base.state.read().clone();
        ctx.base.state = Arc::new(RwLock::new(inherited_state));
        let scope = ctx.base.get_state::<SubAgentScope>().unwrap_or_default();
        ctx.base.set_state(scope.clone());
        scope.bind_caller(*ctx.caller())?;
        let handoff = ctx.base.get_state::<SubAgentHandoff>().unwrap_or_default();
        ctx.base.set_state(SubAgentHandoff::default());
        let agent_hook = ctx.base.get_state::<DynAgentHook>();

        let (prompt, resources) = if let Some(hook) = &agent_hook {
            hook.before_agent_run(&ctx, prompt, resources).await?
        } else {
            (prompt, resources)
        };

        let args = SubAgentArgs::from_prompt(prompt)?;
        let model = selected_model_label(&args.model).or_else(|| selected_model_label(&self.model));
        let effort = args.effort.or(self.effort);

        if args
            .prompt
            .len()
            .saturating_add(serde_json::to_vec(&resources)?.len())
            > scope.limits().max_message_bytes
        {
            return Err("subagent input exceeds byte limit".into());
        }
        let session_id = args.session.trim().to_ascii_lowercase();
        if session_id.len() > 128 {
            return Err("subagent session alias exceeds 128 bytes".into());
        }
        let command = resolve_subagent_command(&args, &session_id)?;
        if session_id.is_empty() {
            if args.prompt.trim().is_empty() && resources.is_empty() {
                return Err("prompt cannot be empty".into());
            }

            // Keep a copy of the inputs only when a recorder will persist them.
            let recorder = ctx.base.get_state::<SubAgentConversationRecorder>();
            let input_resources = recorder.as_ref().map(|_| resources.clone());
            ctx.base
                .set_state(scope.identity(ctx.base.get_state::<ExecutionIdentity>()));
            let req = CompletionRequest {
                chat_history: handoff.messages.clone(),
                instructions: self.instructions.clone(),
                prompt: args.prompt,
                content: resources_into_content(resources),
                tools: ctx.definitions(Some(&self.tools)).await,
                output_schema: self.output_schema.clone(),
                model,
                effort,
                ..Default::default()
            };

            // Enforce the subagent's tool whitelist at execution time, not just
            // in the definitions sent to the model.
            let allowed = self.allowed_callables();
            let mut conversation = match (recorder, input_resources) {
                (Some(recorder), Some(input_resources)) => Some(
                    recorder
                        .start(&ctx, self, "blocking", None, &req, input_resources)
                        .await?,
                ),
                _ => None,
            };
            let mut runner = ctx.clone().completion_iter(req, Vec::new());
            runner.set_allowed_callables(Some(allowed));
            let rt = drive_to_completion(&mut runner, conversation.as_mut()).await?;

            return finish_with_hook(&agent_hook, &ctx, rt).await;
        }

        let agent = self.name();
        let mut input = SubAgentInput {
            command,
            resources,
            usage: Usage::default(),
            model,
            effort,
        };

        let subsessions = self.subsessions.clone();

        // `/status` is a read-only poll: report the session's live snapshot synchronously without
        // enqueuing anything into the runner, so the parent can check progress (elapsed time, token
        // usage, turns, background tasks) without waiting for hook callbacks.
        if let PromptCommand::Command { command, .. } = &input.command
            && command == "status"
        {
            let rt = match subsessions.get_session_in_scope(ctx.caller(), &scope, &session_id) {
                Some(session) => AgentOutput {
                    content: session.detail().to_string(),
                    conversation: session.conversation_id(),
                    session: Some(session_id.clone()),
                    ..Default::default()
                },
                None => AgentOutput {
                    content: scope.terminal(*ctx.caller(), &agent, &session_id).unwrap_or_else(|| json!({
                        "session": session_id, "agent": agent, "active": false,
                        "note": "session is not active (it may have finished or expired); call again with a non-empty prompt to start a new session."
                    })).to_string(),
                    session: Some(session_id.clone()),
                    ..Default::default()
                },
            };
            return finish_with_hook(&agent_hook, &ctx, rt).await;
        }

        if let PromptCommand::Command { command, .. } = &input.command {
            if command == "wait" {
                let words = input
                    .command
                    .command_argument()
                    .unwrap_or_default()
                    .split_whitespace()
                    .collect::<Vec<_>>();
                if words.len() > 2 {
                    return Err("use /wait <after_sequence> [timeout_ms]".into());
                }
                let after = words
                    .first()
                    .map(|s| s.parse::<u64>())
                    .transpose()?
                    .unwrap_or(0);
                let timeout = words
                    .get(1)
                    .map(|s| s.parse::<u64>())
                    .transpose()?
                    .unwrap_or(30_000);
                let identity = subsessions
                    .get_session_in_scope(ctx.caller(), &scope, &session_id)
                    .map(|s| s.execution.id.clone())
                    .or_else(|| {
                        scope
                            .terminal(*ctx.caller(), &agent, &session_id)
                            .and_then(|v| v["execution"]["id"].as_str().map(str::to_string))
                    })
                    .ok_or("subagent session not found in this root scope")?;
                let result = scope
                    .wait(
                        after,
                        &[identity],
                        WaitMode::Any,
                        std::time::Duration::from_millis(timeout),
                        ctx.cancellation_token(),
                    )
                    .await?;
                return finish_with_hook(
                    &agent_hook,
                    &ctx,
                    AgentOutput {
                        content: serde_json::to_string(&result)?,
                        session: Some(session_id),
                        ..Default::default()
                    },
                )
                .await;
            }
            if command == "message" {
                let session = subsessions
                    .get_session_in_scope(ctx.caller(), &scope, &session_id)
                    .ok_or("subagent session not found in this root scope")?;
                let message = SubAgentMessage {
                    sender: ctx
                        .base
                        .get_state::<ExecutionIdentity>()
                        .map(|i| i.id)
                        .unwrap_or_else(|| scope.id().to_string()),
                    id: format!("msg_{:032x}", rand::random::<u128>()),
                    content: input.command.command_argument().unwrap_or_default().into(),
                    resources: input.resources,
                };
                let id = session.send(message, MessageDelivery::QueueOnly)?;
                return finish_with_hook(&agent_hook, &ctx, AgentOutput { content: json!({"accepted": id, "wakes_idle": false, "execution": session.execution}).to_string(), session: Some(session_id), ..Default::default() }).await;
            }
        }

        // `/stop_task <task_id>` stops a single background task running inside the session (a nested
        // tool process or nested subagent) without disturbing the session's own turn or its other
        // background tasks. Handled synchronously so the parent gets immediate found/not-found
        // feedback, mirroring `/status`.
        if let PromptCommand::Command { command, .. } = &input.command
            && command == "stop_task"
        {
            let task_id = input
                .command
                .command_argument()
                .unwrap_or_default()
                .trim()
                .to_string();
            let rt = match subsessions.get_session_in_scope(ctx.caller(), &scope, &session_id) {
                Some(session) if task_id.is_empty() => AgentOutput {
                    content: format!(
                        "subagent {agent} session {session_id}: /stop_task requires a task_id argument (see the session's background_tasks in /status)."
                    ),
                    conversation: session.conversation_id(),
                    session: Some(session_id.clone()),
                    ..Default::default()
                },
                Some(session) => {
                    let stopped = session.stop_background_task(&task_id);
                    let content = if stopped {
                        format!(
                            "Stopped background task {task_id} in subagent {agent} session {session_id}."
                        )
                    } else {
                        format!(
                            "No active background task {task_id} in subagent {agent} session {session_id} (it may have finished or the id is unknown)."
                        )
                    };
                    AgentOutput {
                        content,
                        conversation: session.conversation_id(),
                        session: Some(session_id.clone()),
                        ..Default::default()
                    }
                }
                None => AgentOutput {
                    content: format!(
                        "subagent {agent} session {session_id} is not active (it may have finished or expired); nothing to stop."
                    ),
                    session: Some(session_id.clone()),
                    ..Default::default()
                },
            };
            return finish_with_hook(&agent_hook, &ctx, rt).await;
        }

        let checkpoint_key =
            SubAgentCheckpoints::key(ctx.caller(), scope.id(), &agent, &session_id);
        let checkpoint_store = ctx.base.get_state::<SubAgentCheckpoints>();
        let mut checkpoint = if subsessions
            .get_session_in_scope(ctx.caller(), &scope, &session_id)
            .is_none()
            && (!matches!(&input.command, PromptCommand::Ping) || !input.resources.is_empty())
            && !matches!(&input.command, PromptCommand::Command { command, .. } if command == "stop" || command == "cancel")
        {
            match &checkpoint_store {
                Some(store) => store.load(&checkpoint_key).await?,
                None => None,
            }
        } else {
            None
        };
        if let Some(saved) = &checkpoint {
            let parent = ctx.base.get_state::<ExecutionIdentity>().map(|i| i.id);
            if saved.version != 1
                || &saved.caller != ctx.caller()
                || saved.execution.root_id != scope.id()
                || saved.agent != agent
                || saved.session != session_id
                || saved.execution.parent_id != parent
            {
                return Err("subagent checkpoint ownership or version mismatch".into());
            }
            checkpoint::validate_history(&saved.history)?;
            scope.restore_usage(saved.root_usage.clone(), saved.root_requests);
        }

        // Join the active session when one exists, otherwise atomically claim the session ID.
        // The bounded loop resolves races with concurrent callers using the same session ID, so
        // two callers can never spawn duplicate runners for one session.
        let mut claimed: Option<(Arc<SubSession>, tokio::sync::mpsc::Receiver<SubAgentInput>)> =
            None;
        for _ in 0..8 {
            if let Some(session) =
                subsessions.get_session_in_scope(ctx.caller(), &scope, &session_id)
            {
                // Join existing conversation session if it's active
                let send_result = if matches!(&input.command, PromptCommand::Command { command, .. } if matches!(command.as_str(), "stop" | "cancel"))
                {
                    session.request_control(input);
                    Ok(())
                } else {
                    session.validate_input(&input)?;
                    match session.try_enqueue(input, MessageDelivery::TriggerTurn) {
                        Ok(()) => Ok(()),
                        Err((_, input)) if session.sender.is_closed() => {
                            Err(tokio::sync::mpsc::error::SendError(*input))
                        }
                        Err((err, _)) => return Err(err),
                    }
                };
                match send_result {
                    Ok(_) => {
                        let rt = AgentOutput {
                            content: format!(
                                "prompt queued for subagent {} session {}. Progress and final output will be pushed through the hooks.",
                                session.agent, session_id
                            ),
                            conversation: session.conversation_id(),
                            session: Some(session_id.clone()),
                            ..Default::default()
                        };
                        return finish_with_hook(&agent_hook, &ctx, rt).await;
                    }
                    Err(err) => {
                        log::warn!(
                            "failed to enqueue prompt for subagent {} session {}: receiver closed",
                            session.agent,
                            session_id,
                        );
                        if *session.leased.lock() {
                            return Err("subagent session is closing; retry after cleanup".into());
                        }
                        subsessions.remove_session_if(&session);
                        input = err.0;
                        continue;
                    }
                }
            }

            // No active session, so control commands have nothing to act on. Report the session
            // state instead of starting a new session or returning a misleading error.
            let inactive_op = match &input.command {
                PromptCommand::Ping if input.resources.is_empty() => Some("ping"),
                PromptCommand::Command { command, .. } if command == "stop" => Some("stop"),
                PromptCommand::Command { command, .. } if command == "cancel" => Some("cancel"),
                _ => None,
            };
            if let Some(op) = inactive_op {
                if op == "cancel"
                    && let Some(store) = &checkpoint_store
                {
                    store.remove(&checkpoint_key).await?;
                }
                let rt = AgentOutput {
                    content: format!(
                        "subagent {agent} session {session_id} is not active (it may have finished or expired); nothing to {op}. Call again with a non-empty prompt to start a new session."
                    ),
                    session: Some(session_id.clone()),
                    ..Default::default()
                };
                return finish_with_hook(&agent_hook, &ctx, rt).await;
            }

            let (sender, rx) = tokio::sync::mpsc::channel::<SubAgentInput>(
                scope.limits().max_pending_messages.clamp(1, 4096),
            );
            let mut candidate = SubSession::new(
                session_id.clone(),
                agent.clone(),
                sender,
                resolve_idle_timeout_ms(self.idle_timeout),
            )
            .with_caller(*ctx.caller())
            .with_scope(&ctx);
            if let Some(saved) = &checkpoint {
                candidate.execution = saved.execution.clone();
                candidate.work_turn.store(saved.turn, Ordering::SeqCst);
            }
            let candidate = Arc::new(candidate);
            match subsessions.try_insert_session(candidate.clone()) {
                None => {
                    claimed = Some((candidate, rx));
                    break;
                }
                // Lost the claim to a concurrent caller; join that session on the next pass.
                Some(_) => continue,
            }
        }

        let Some((session, mut rx)) = claimed else {
            return Err(format!(
                "subagent {agent} session {session_id} is restarting concurrently, please retry"
            )
            .into());
        };

        let mut lease = SessionLease::new(subsessions.clone(), session.clone());
        lease.permit = Some(scope.reserve_session()?);
        scope.set_activity(&session.execution.id, true);
        ctx.base.set_state(session.execution.clone());
        if let Some(store) = &checkpoint_store {
            store.remove(&checkpoint_key).await?;
        }

        // The session ID is claimed; start a new session runner with this prompt.
        let SubAgentInput {
            command,
            resources,
            model: input_model,
            effort: input_effort,
            ..
        } = input;

        let prompt = match command {
            // Empty pings and stop/cancel were answered above; a resource-only ping starts the
            // session with the resources as content.
            PromptCommand::Ping => String::new(),
            PromptCommand::Plain { prompt } => prompt,
            PromptCommand::Command { prompt, .. } => prompt,
        };

        // Keep a copy of the inputs only when a recorder will persist them.
        let recorder = ctx.base.get_state::<SubAgentConversationRecorder>();
        let input_resources = recorder.as_ref().map(|_| resources.clone());
        let req = CompletionRequest {
            chat_history: checkpoint
                .as_ref()
                .map(|s| s.history.clone())
                .unwrap_or(handoff.messages),
            instructions: self.instructions.clone(),
            prompt,
            content: resources_into_content(resources),
            tools: ctx.definitions(Some(&self.tools)).await,
            output_schema: self.output_schema.clone(),
            model: input_model,
            effort: input_effort,
            ..Default::default()
        };

        let mut conversation =
            if let (Some(recorder), Some(input_resources)) = (recorder, input_resources) {
                match recorder
                    .start(
                        &ctx,
                        self,
                        "session",
                        Some(&session.id),
                        &req,
                        input_resources,
                    )
                    .await
                {
                    Ok(conversation) => {
                        session.set_conversation_id(conversation.id());
                        Some(conversation)
                    }
                    Err(err) => {
                        subsessions.remove_session_if(&session);
                        return Err(err);
                    }
                }
            } else {
                None
            };

        let rt = AgentOutput {
            content: format!(
                "subagent {} is running in the background with session mode (session: {}, execution: {}). The output will be pushed to you through the hooks.",
                session.agent, session.id, session.execution.id
            ),
            conversation: conversation.as_ref().map(SubAgentConversationLog::id),
            session: Some(session.id.clone()),
            ..Default::default()
        };

        let rt = if let Some(hook) = &agent_hook {
            match hook.after_agent_run(&ctx, rt).await {
                Ok(rt) => rt,
                Err(err) => {
                    if let Some(conversation) = &mut conversation {
                        conversation.record_failure(err.to_string()).await;
                    }
                    // The session never started; release the claimed session ID.
                    subsessions.remove_session_if(&session);
                    return Err(err);
                }
            }
        } else {
            rt
        };

        ctx.base.set_state(DynAgentHook::new(session.clone()));
        ctx.base.set_state(DynToolJsonHook::new(session.clone()));

        // Per-session stop token handed to the parent subscriber. It is a child of the session
        // context token but is NOT the token driving the runner, so cancelling it does not hard
        // abort an in-flight model request. Instead a bridge task translates cancellation into a
        // graceful `/stop`, matching the semantics of the `/stop` control command.
        let session_token = ctx.base.cancellation_token().child_token();
        lease.stop_token = Some(session_token.clone());
        if let Some(hook) = &agent_hook {
            // Namespaced by agent: the parent's registry is shared across subagents, and
            // session ids are only unique within one subagent.
            let handle = BackgroundHandle::new(session.background_task_id(), session_token.clone());
            hook.on_background_start(&ctx, handle, &req).await;
        }

        {
            // Deliver a graceful `/stop` to this session when its stop handle fires. The task is
            // released when `session_token` is cancelled (either by the parent stopping the task or
            // by the runner cancelling it on exit), so it never outlives the session.
            let stop_session = session.clone();
            let stop_token = session_token.clone();
            tokio::spawn(async move {
                stop_token.cancelled().await;
                stop_session.request_control(SubAgentInput {
                    command: PromptCommand::Command {
                        command: "stop".to_string(),
                        prompt: String::new(),
                    },
                    ..Default::default()
                });
            });
        }

        // Enforce the subagent's tool whitelist at execution time for the
        // long-running session runner, mirroring the blocking path.
        let mut runner = ctx
            .clone()
            .completion_iter(req, vec![])
            .unbound()
            .with_allowed_callables(Some(self.allowed_callables()));
        // The session runner checks `needs_compaction_with` before every step, so the model may
        // also compact on its own judgment.
        if let Err(err) = runner.set_self_compaction(Some(SelfCompaction::default())) {
            log::warn!("subagent {} runs without self-compaction: {err}", self.name);
        }
        if let Some(saved) = checkpoint.take() {
            runner.accumulate(&saved.usage);
            runner.accumulate_tools_usage(&saved.tools_usage);
            runner.restore_artifacts(saved.artifacts);
        }
        session.event(SubAgentEventKind::Started, &AgentOutput::default());
        tokio::spawn(async move {
            let _lease = lease;
            let mut runner = SubSessionRunner {
                session: session.clone(),
                agent_hook,
                runner,
                conversation,
                last_output: None,
                carried_artifacts: Vec::new(),
                closing: false,
                raw_history_pruned: false,
            };

            // Publish an initial snapshot so a `/status` poll right after launch reports the
            // session as running even before the first step completes.
            runner.sync_status();

            let mut pending: Vec<SubAgentInput> = Vec::new();
            loop {
                let mut inputs = std::mem::take(&mut pending);
                while let Ok(input) = rx.try_recv() {
                    inputs.push(input);
                }

                if inputs.is_empty()
                    && !runner.closing
                    && runner.runner.is_idle()
                    && !session.has_control()
                {
                    // Wait for input so new prompts are processed without polling latency; the
                    // timeout keeps the idle-timeout bookkeeping in `run` ticking.
                    match tokio::time::timeout(
                        std::time::Duration::from_millis(SESSION_INPUT_POLL_MS),
                        async {
                            tokio::select! {
                                input = rx.recv() => input,
                                _ = session.control_ready.notified() => None,
                            }
                        },
                    )
                    .await
                    {
                        Ok(Some(input)) => {
                            inputs.push(input);
                            while let Ok(input) = rx.try_recv() {
                                inputs.push(input);
                            }
                        }
                        // The channel cannot close while the session holds its own sender.
                        Ok(None) => {}
                        Err(_) => {}
                    }
                }

                let result = runner.run(inputs).await;
                // Refresh the live snapshot after every step so a concurrent `/status` poll sees
                // the latest usage, turn count, and progress.
                runner.sync_status();
                match result {
                    Ok(true) => {
                        // continue the subsession
                    }
                    Ok(false) => {
                        if !runner.closing {
                            runner.closing = true;
                            // Stop accepting new prompts, then finish anything that was queued
                            // (and already acknowledged to callers) before the channel closed.
                            rx.close();
                            while let Ok(input) = rx.try_recv() {
                                pending.push(input);
                            }
                            if !pending.is_empty() {
                                continue;
                            }
                        }

                        let mut output = runner.finalize_output().await;
                        if let Some(conversation) = &mut runner.conversation {
                            let status = if output.failed_reason.is_some() {
                                ConversationStatus::Failed
                            } else {
                                ConversationStatus::Completed
                            };
                            conversation.record_output(&mut output, status).await;
                        }
                        session.finish(&output);
                        if let Some(hook) = &runner.agent_hook {
                            hook.on_background_end(
                                runner.runner.ctx(),
                                session.background_task_id(),
                                output,
                            )
                            .await;
                        }
                        break;
                    }
                    Err(err) => {
                        let mut output = runner.latest_output();
                        output.failed_reason = Some(err.to_string());
                        output = runner.runner.stop_current_task(output);
                        runner.merge_carried_artifacts(&mut output);
                        if let Some(conversation) = &mut runner.conversation {
                            let status = if conversation.conversation.status
                                == ConversationStatus::Cancelled
                            {
                                ConversationStatus::Cancelled
                            } else {
                                ConversationStatus::Failed
                            };
                            conversation.record_output(&mut output, status).await;
                        }
                        session.finish(&output);
                        if let Some(hook) = &runner.agent_hook {
                            hook.on_background_end(
                                runner.runner.ctx(),
                                session.background_task_id(),
                                output,
                            )
                            .await;
                        }
                        log::error!("Error processing session {}: {:?}", session.id, err);
                        break;
                    }
                }
            }

            // Release the stop-bridge task; the session is finished so its stop token is moot.
            session_token.cancel();
            subsessions.remove_session_if(&session);
        });

        Ok(rt)
    }
}

/// Drives a runner until it finishes or fails, optionally recording each step
/// into a conversation log. This is the single blocking drive loop shared by
/// recorded and unrecorded subagent calls.
async fn drive_to_completion(
    runner: &mut CompletionRunner,
    mut conversation: Option<&mut SubAgentConversationLog>,
) -> Result<AgentOutput, BoxError> {
    let mut last: Option<AgentOutput> = None;
    loop {
        match runner.next().await {
            Ok(Some(mut output)) => {
                let terminal = runner.is_done() || output.failed_reason.is_some();
                if let Some(conversation) = conversation.as_deref_mut() {
                    let status = if output.failed_reason.is_some() {
                        ConversationStatus::Failed
                    } else if runner.is_done() {
                        ConversationStatus::Completed
                    } else {
                        ConversationStatus::Working
                    };
                    conversation.record_output(&mut output, status).await;
                }
                last = Some(output);
                if terminal {
                    break;
                }
            }
            Ok(None) => break,
            Err(err) => {
                if let Some(conversation) = conversation.as_deref_mut() {
                    conversation.record_failure(err.to_string()).await;
                }
                return Err(err);
            }
        }
    }

    match last {
        Some(output) => Ok(output),
        None => {
            let reason = "completion runner returned no output".to_string();
            if let Some(conversation) = conversation {
                conversation.record_failure(reason.clone()).await;
            }
            Err(reason.into())
        }
    }
}

/// Applies the optional agent hook's `after_agent_run` transform to a finished
/// output — the shared tail of every synchronous subagent return path.
async fn finish_with_hook(
    agent_hook: &Option<DynAgentHook>,
    ctx: &AgentCtx,
    rt: AgentOutput,
) -> Result<AgentOutput, BoxError> {
    match agent_hook {
        Some(hook) => hook.after_agent_run(ctx, rt).await,
        None => Ok(rt),
    }
}

fn resolve_subagent_command(
    args: &SubAgentArgs,
    session_id: &str,
) -> Result<PromptCommand, BoxError> {
    let Some(action) = args
        .action
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(PromptCommand::from(args.prompt.clone()));
    };
    let normalized = action.to_ascii_lowercase();
    if normalized == "run" {
        return Ok(PromptCommand::from(args.prompt.clone()));
    }
    match normalized.as_str() {
        "status" | "wait" | "message" | "steer" | "stop_task" | "stop" | "cancel" => {
            if session_id.is_empty() {
                return Err(format!(
                    "subagent action `{normalized}` requires a non-empty `session` ID"
                )
                .into());
            }
            Ok(PromptCommand::Command {
                command: normalized,
                prompt: args.prompt.trim().to_string(),
            })
        }
        other => Err(format!(
            "unsupported subagent action `{other}`; expected one of: run, status, wait, message, steer, stop_task, stop, cancel"
        )
        .into()),
    }
}

// Holds admission and registry ownership across initialization awaits and detached execution.
struct SessionLease {
    sessions: Arc<SubSessions>,
    session: Arc<SubSession>,
    permit: Option<runtime::ScopePermit>,
    stop_token: Option<anda_core::CancellationToken>,
}
impl SessionLease {
    fn new(sessions: Arc<SubSessions>, session: Arc<SubSession>) -> Self {
        *session.leased.lock() = true;
        Self {
            sessions,
            session,
            permit: None,
            stop_token: None,
        }
    }
}
impl Drop for SessionLease {
    fn drop(&mut self) {
        if let Some(token) = &self.stop_token {
            token.cancel();
        }
        self.session.finish(&AgentOutput {
            failed_reason: Some("subagent execution dropped before normal closure".into()),
            ..Default::default()
        });
        *self.session.leased.lock() = false;
        self.sessions.remove_session_if(&self.session);
    }
}
