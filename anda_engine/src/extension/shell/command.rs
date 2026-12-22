//! Optional session shell protocol. Legacy shell arguments and results stay stable.

use super::{
    CustomEnv, DEFAULT_OUTPUT_BYTES, ExecArgs, ExecOutput, Executor, MAX_OUTPUT_BYTES, ShellTool,
    ShellToolHook, sanitize_terminal_output,
};
use crate::{
    context::BaseCtx,
    extension::{deserialize_null_default, presented_call, tool_definition},
    hook::{DynToolHook, ToolHook},
};
use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, Tool, ToolEffect, ToolGroupInfo, ToolOutput,
    ToolPresentation,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Duration};

/// Host-created conversation capability. Install in context state before creating
/// tool contexts. Do not derive this scope from untrusted request metadata.
#[derive(Clone, Debug)]
pub struct ShellSessionScope(pub(crate) u128);

impl ShellSessionScope {
    /// Creates an unguessable scope; clones can share sessions across turns.
    pub fn new() -> Self {
        Self(rand::random())
    }
}

impl Default for ShellSessionScope {
    fn default() -> Self {
        Self::new()
    }
}

/// Host limits applied before any model-provided execution options.
#[derive(Clone, Debug)]
pub struct SessionLimits {
    /// Maximum retained sessions, including running processes.
    pub max_sessions: usize,
    /// Maximum command lifetime, including background execution.
    pub max_runtime: Duration,
    /// Maximum model-visible stdout and stderr bytes combined.
    pub max_output_bytes: usize,
    /// Maximum bytes written to each session's combined raw log.
    pub max_log_bytes: usize,
    /// Maximum foreground yield/poll wait duration honored per call (default 60s, max 300s).
    pub max_yield_time: Duration,
    /// Retention after completion; cleanup occurs on the next session operation.
    pub retention: Duration,
    /// Whether commands may keep stdin open for later interaction.
    pub allow_stdin: bool,
    /// Whether commands may allocate a pseudoterminal on supported platforms.
    pub allow_pty: bool,
}

impl Default for SessionLimits {
    fn default() -> Self {
        Self {
            max_sessions: 64,
            max_runtime: Duration::from_secs(600),
            max_output_bytes: MAX_OUTPUT_BYTES,
            max_log_bytes: 32 * 1024 * 1024,
            max_yield_time: Duration::from_secs(60),
            retention: Duration::from_secs(300),
            allow_stdin: false,
            allow_pty: false,
        }
    }
}

/// Model-visible session shell request. All optional limits are capped by the host.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct CommandArgs {
    /// Shell command to execute.
    pub command: String,
    /// Configured environment keys to forward; values never appear in the schema.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub env_keys: Vec<String>,
    /// Relative or absolute working directory. Must resolve inside the configured root.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Return immediately with a session ID.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub background: bool,
    /// Foreground wait in milliseconds; default 20000, capped by host limits (default max 60000). This is not a runtime timeout.
    #[serde(default)]
    pub yield_time_ms: Option<u64>,
    /// Combined stdout/stderr preview budget in bytes; minimum 128, default 32768, capped by host limits.
    #[serde(default)]
    pub max_output_bytes: Option<usize>,
    /// Maximum process lifetime in milliseconds; capped by the host, including background execution.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Keep stdin open for shell_session write/close_stdin actions; requires host permission.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stdin: bool,
    /// Allocate a PTY; requires host permission. PTY output combines stdout and stderr.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tty: bool,
}

impl CommandArgs {
    /// The fields a legacy [`ShellToolHook`] understands.
    pub(crate) fn legacy_args(&self) -> ExecArgs {
        ExecArgs {
            command: self.command.clone(),
            env_keys: self.env_keys.clone(),
            background: self.background,
        }
    }
}

/// State of a supervised shell process.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CommandState {
    /// The process is still running.
    #[default]
    Running,
    /// The process exited, possibly with a nonzero exit code.
    Exited,
    /// Cancellation or an explicit stop terminated the process.
    Cancelled,
    /// The host or caller runtime deadline was reached.
    TimedOut,
    /// The process could not be started or supervised.
    Failed,
}

/// Structured session result; old output fields retain their names and meaning.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CommandOutput {
    /// Legacy workspace, PID, output streams and log path fields.
    #[serde(flatten)]
    pub output: ExecOutput,
    /// Opaque session identifier, scoped to the host-created conversation capability.
    pub task_id: String,
    /// Current process lifecycle state.
    pub state: CommandState,
    /// Numeric exit code, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// Unix termination signal, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<i32>,
    /// Bytes omitted from this response because of capture or preview limits.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub omitted_bytes: usize,
    /// Whether the raw log has captured all process output observed so far.
    pub log_complete: bool,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Operations on an existing shell session.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionAction {
    /// Wait briefly and drain newly available output.
    #[default]
    Poll,
    /// Send bounded input, then drain newly available output.
    Write,
    /// Close piped stdin (PTY callers can send the terminal's EOF character).
    CloseStdin,
    /// Cancel the process group and return its latest state.
    Stop,
    /// Read a bounded byte range from the session log.
    ReadLog,
    /// List sessions owned by this conversation and agent.
    List,
}

/// Request for shell_session; session IDs are capabilities, not operating-system PIDs.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct SessionArgs {
    /// Operation to perform.
    #[schemars(with = "String", extend("enum" = ["poll", "write", "close_stdin", "stop", "read_log", "list"]))]
    pub action: SessionAction,
    /// Session ID returned by shell; omitted only for list.
    #[serde(default)]
    pub task_id: Option<String>,
    /// Text to write; accepted only for write, at most 65536 bytes.
    #[serde(default)]
    pub input: Option<String>,
    /// Wait for new output in milliseconds (default 5000 for poll, 1000 for write/stop; capped by host limits, default max 60000).
    #[serde(default)]
    pub yield_time_ms: Option<u64>,
    /// Combined preview budget; minimum 128, capped by the host.
    #[serde(default)]
    pub max_output_bytes: Option<usize>,
    /// Byte offset in the raw log, used only for read_log when `tail` is false.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub offset: u64,
    /// For read_log: read the newest bytes from the end of the log instead of starting at `offset`.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tail: bool,
    /// For read_log: optional case-insensitive substring filter applied to log lines.
    #[serde(default)]
    pub query: Option<String>,
}

/// Lightweight session listing entry; environment values are never disclosed.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SessionInfo {
    /// Session identifier.
    pub task_id: String,
    /// Current process state.
    pub state: CommandState,
    /// Bounded single-line preview of the command being supervised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_preview: Option<String>,
    /// Working directory where the process runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Elapsed runtime in milliseconds since the session started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// Numeric exit code when the process has exited.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}

/// Decoded preview of a byte range in the raw combined stdout/stderr log.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LogChunk {
    /// Output decoded using the platform shell encoding.
    pub text: String,
    /// Next byte offset, independent of text character count.
    pub next_offset: u64,
    /// Total bytes retained in the session log so far.
    #[serde(default)]
    pub total_bytes: u64,
    /// The current end of the retained log was reached (a running process may append).
    pub eof: bool,
    /// False if the log quota or an I/O error caused output loss.
    pub complete: bool,
}

/// Result of a session action.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SessionOutput {
    /// Present for process interaction operations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<CommandOutput>,
    /// Present for list.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sessions: Vec<SessionInfo>,
    /// Present for read_log.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<LogChunk>,
}

/// Execution capabilities advertised by an executor; unsupported options fail closed.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExecutorCapabilities {
    /// The executor supports the session protocol.
    pub sessions: bool,
    /// Interactive stdin is enabled by the host.
    pub stdin: bool,
    /// PTY allocation is enabled and supported.
    pub tty: bool,
    /// The executor enforces an external process sandbox.
    pub sandboxed: bool,
}

pub(super) fn shell_group() -> ToolGroupInfo {
    ToolGroupInfo { id: "shell_workspace".into(), title: "Shell execution".into(),
        description: "Execute commands and supervise their sessions.".into(),
        instructions: Some("Use shell to build, test, run programs and work with version control. When file tools are registered, prefer them for finding, reading and changing files. Every call starts a new shell, so `cd` and variables do not carry over: use `cwd` or join commands with `&&`. If shell returns a running task_id, use shell_session to poll, stop, read logs (including tail/query), or interact with it. A working directory is not a filesystem sandbox.".into()) }
}

/// Typed hook for [`ShellCommandTool`] calls.
pub type ShellCommandToolHook = DynToolHook<CommandArgs, CommandOutput>;

/// Typed hook for [`ShellSessionTool`] calls.
pub type ShellSessionToolHook = DynToolHook<SessionArgs, SessionOutput>;

/// Session-aware replacement for the legacy ShellTool. Register one, not both;
/// both use the stable name `shell`. Pair with ShellSessionTool using the same executor.
///
/// A [`ShellCommandToolHook`] sees the full arguments first. A [`ShellToolHook`]
/// installed for the legacy tool keeps gating the replacement: its
/// `before_tool_call` receives the legacy fields (`command`, `env_keys`,
/// `background`) just before execution, and its rewrites of those fields apply;
/// its `after_tool_call` receives the legacy part of the result. It also receives
/// the background events of commands that outlive the foreground wait, as does a
/// `DynToolJsonHook`.
#[derive(Clone)]
pub struct ShellCommandTool {
    shell: ShellTool,
}

impl ShellCommandTool {
    /// Builds a session-aware shell with the same explicit environment policy as ShellTool.
    pub fn new(runtime: Arc<dyn Executor>, envs: Vec<CustomEnv>) -> Self {
        Self {
            shell: ShellTool::new_with_custom_envs(runtime, envs, None),
        }
    }
}

impl Tool<BaseCtx> for ShellCommandTool {
    type Args = CommandArgs;
    type Output = CommandOutput;
    fn name(&self) -> String {
        ShellTool::NAME.into()
    }
    fn description(&self) -> String {
        format!(
            "{}\nReturns a scoped session ID for commands still running after the wait. Runtime deadlines also apply in the background.",
            self.shell.description
        )
    }
    fn group(&self) -> Option<ToolGroupInfo> {
        Some(shell_group())
    }
    fn definition(&self) -> FunctionDefinition {
        let mut definition = tool_definition::<CommandArgs>(self.name(), self.description());
        definition.parameters["properties"]["env_keys"]["description"] =
            self.shell.env_keys_parameter_description().into();
        let caps = self.shell.runtime.capabilities();
        for (name, enabled) in [("stdin", caps.stdin), ("tty", caps.tty)] {
            if !enabled {
                if let Some(props) = definition.parameters["properties"].as_object_mut() {
                    props.remove(name);
                }
                if let Some(req) = definition.parameters["required"].as_array_mut() {
                    req.retain(|v| v.as_str() != Some(name));
                }
            }
        }
        definition
    }
    fn effect(&self, _args: &Json) -> ToolEffect {
        ToolEffect::Mutating
    }

    async fn call(
        &self,
        ctx: BaseCtx,
        args: CommandArgs,
        _: Vec<Resource>,
    ) -> Result<ToolOutput<CommandOutput>, BoxError> {
        presented_call(&ctx, args, |mut args| async {
            // A migrated host's approval gate stays in force instead of failing open.
            let legacy = ctx.get_state::<ShellToolHook>();
            if let Some(hook) = &legacy {
                let gated = hook.before_tool_call(&ctx, args.legacy_args()).await?;
                args.command = gated.command;
                args.env_keys = gated.env_keys;
                args.background = gated.background;
            }
            let env = self.shell.collect_shell_env_vars(&args.env_keys);
            let output = self
                .shell
                .runtime
                .execute_session(ctx.clone(), args, env)
                .await?;
            let is_error = matches!(output.state, CommandState::Failed | CommandState::TimedOut);
            let output = ToolOutput {
                is_error: is_error.then_some(true),
                ..ToolOutput::new(output)
            };
            let mut output = match &legacy {
                Some(hook) => legacy_after_tool_call(&ctx, hook, output).await?,
                None => output,
            };
            if output.model_output.is_none() {
                output.model_output = Some(format_command_presentation(&ctx, &output.output));
            }
            Ok(output)
        })
        .await
    }
}

/// Runs a legacy hook's `after_tool_call` on the legacy part of a session result.
async fn legacy_after_tool_call(
    ctx: &BaseCtx,
    hook: &ShellToolHook,
    mut output: ToolOutput<CommandOutput>,
) -> Result<ToolOutput<CommandOutput>, BoxError> {
    let legacy = hook
        .after_tool_call(
            ctx,
            ToolOutput {
                output: std::mem::take(&mut output.output.output),
                model_output: output.model_output.take(),
                is_error: output.is_error,
                artifacts: std::mem::take(&mut output.artifacts),
                usage: std::mem::take(&mut output.usage),
                tools_usage: std::mem::take(&mut output.tools_usage),
            },
        )
        .await?;
    output.output.output = legacy.output;
    output.model_output = legacy.model_output;
    output.is_error = legacy.is_error;
    output.artifacts = legacy.artifacts;
    output.usage = legacy.usage;
    output.tools_usage = legacy.tools_usage;
    Ok(output)
}

/// Bounded, conversation-scoped process interaction tool.
#[derive(Clone)]
pub struct ShellSessionTool {
    runtime: Arc<dyn Executor>,
}

impl ShellSessionTool {
    /// Uses the same executor instance as ShellCommandTool.
    pub fn new(runtime: Arc<dyn Executor>) -> Self {
        Self { runtime }
    }
}

impl Tool<BaseCtx> for ShellSessionTool {
    type Args = SessionArgs;
    type Output = SessionOutput;
    fn name(&self) -> String {
        "shell_session".into()
    }
    fn description(&self) -> String {
        let input = if self.runtime.capabilities().stdin {
            ", write or close stdin"
        } else {
            ""
        };
        format!(
            "Poll, list, stop{input}, or read logs (offset, tail, substring query) for this conversation's shell sessions. Polling does not extend the deadline."
        )
    }
    fn group(&self) -> Option<ToolGroupInfo> {
        Some(shell_group())
    }
    fn definition(&self) -> FunctionDefinition {
        let mut definition = tool_definition::<SessionArgs>(self.name(), self.description());
        if !self.runtime.capabilities().stdin {
            definition.parameters["properties"]["action"]["enum"] =
                serde_json::json!(["poll", "stop", "read_log", "list"]);
            if let Some(props) = definition.parameters["properties"].as_object_mut() {
                props.remove("input");
            }
            if let Some(req) = definition.parameters["required"].as_array_mut() {
                req.retain(|v| v.as_str() != Some("input"));
            }
        }
        definition
    }
    fn effect(&self, args: &Json) -> ToolEffect {
        match args["action"].as_str() {
            Some("poll" | "read_log" | "list") => ToolEffect::ReadOnly,
            _ => ToolEffect::Mutating,
        }
    }

    async fn call(
        &self,
        ctx: BaseCtx,
        args: SessionArgs,
        _: Vec<Resource>,
    ) -> Result<ToolOutput<SessionOutput>, BoxError> {
        presented_call(&ctx, args, |args| async {
            let output = self.runtime.interact_session(ctx.clone(), args).await?;
            let is_error = output.command.as_ref().is_some_and(|output| {
                matches!(output.state, CommandState::Failed | CommandState::TimedOut)
            });
            let model_output = Some(format_session_presentation(&ctx, &output));
            Ok(ToolOutput {
                is_error: is_error.then_some(true),
                model_output,
                ..ToolOutput::new(output)
            })
        })
        .await
    }
}

fn format_command_presentation(ctx: &BaseCtx, output: &CommandOutput) -> ToolPresentation {
    let mut header = vec![format!("state={:?}", output.state).to_ascii_lowercase()];
    if let Some(code) = output.exit_code {
        header.push(format!("exit_code={code}"));
    } else if let Some(signal) = output.signal {
        header.push(format!("signal={signal}"));
    }
    // A finished command whose output is all here leaves nothing to ask its session for.
    if output.state == CommandState::Running || output.omitted_bytes > 0 || !output.log_complete {
        header.push(format!("task_id={}", output.task_id));
    }
    if output.omitted_bytes > 0 {
        header.push(format!("omitted_bytes={}", output.omitted_bytes));
    }
    if !output.log_complete {
        header.push("log_complete=false".into());
    }

    let mut sections = vec![format!("[{}]", header.join(" | "))];
    if let Some(stdout) = &output.output.stdout {
        let cleaned = sanitize_terminal_output(stdout);
        if !cleaned.is_empty() {
            sections.push(cleaned);
        }
    }
    if let Some(stderr) = &output.output.stderr {
        let cleaned = sanitize_terminal_output(stderr);
        if !cleaned.is_empty() {
            sections.push(format!("[stderr]\n{cleaned}"));
        }
    }
    if output.state == CommandState::Running {
        sections.push(format!(
            "[still running; poll with shell_session(action=\"poll\", task_id=\"{}\") or read_log]",
            output.task_id
        ));
    } else if output.omitted_bytes > 0 {
        sections.push(format!(
            "[output truncated; inspect retained log with shell_session(action=\"read_log\", task_id=\"{}\", tail=true)]",
            output.task_id
        ));
    }
    let text = sections.join("\n");
    if output.omitted_bytes > 0 {
        crate::context::record_truncation(ctx, &text);
    }
    ToolPresentation {
        text,
        media: Vec::new(),
    }
}

fn format_session_presentation(ctx: &BaseCtx, output: &SessionOutput) -> ToolPresentation {
    if let Some(cmd) = &output.command {
        return format_command_presentation(ctx, cmd);
    }
    if let Some(log) = &output.log {
        let cleaned = sanitize_terminal_output(&log.text);
        let mut footer = format!(
            "[next_offset={} | total_bytes={} | eof={} | complete={}]",
            log.next_offset, log.total_bytes, log.eof, log.complete
        );
        if cleaned.is_empty() {
            footer.insert_str(0, "(no matching log output)\n");
            return ToolPresentation {
                text: footer,
                media: Vec::new(),
            };
        }
        return ToolPresentation {
            text: format!("{cleaned}\n{footer}"),
            media: Vec::new(),
        };
    }
    if output.sessions.is_empty() {
        return ToolPresentation {
            text: "No active or retained shell sessions.".to_string(),
            media: Vec::new(),
        };
    }
    let lines: Vec<String> = output
        .sessions
        .iter()
        .map(|s| {
            let mut parts = vec![
                s.task_id.clone(),
                format!("state={:?}", s.state).to_ascii_lowercase(),
            ];
            if let Some(code) = s.exit_code {
                parts.push(format!("exit={code}"));
            }
            if let Some(ms) = s.elapsed_ms {
                parts.push(format!("elapsed={}ms", ms));
            }
            if let Some(cwd) = &s.cwd {
                parts.push(format!("cwd={cwd}"));
            }
            if let Some(cmd) = &s.command_preview {
                parts.push(format!("cmd={cmd:?}"));
            }
            format!("- {}", parts.join(" | "))
        })
        .collect();
    ToolPresentation {
        text: lines.join("\n"),
        media: Vec::new(),
    }
}

pub(super) fn budget(requested: Option<usize>, limits: &SessionLimits) -> usize {
    requested
        .unwrap_or(DEFAULT_OUTPUT_BYTES)
        .clamp(128, limits.max_output_bytes.clamp(128, MAX_OUTPUT_BYTES))
}
