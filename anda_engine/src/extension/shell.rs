//! Shell command execution extension.
//!
//! [`ShellTool`] exposes controlled command execution to agents. The tool is
//! runtime-agnostic through the [`Executor`] trait: [`NativeRuntime`] runs
//! commands on the host, and callers can supply an alternative executor (for
//! example, a sandboxed runtime) by implementing [`Executor`].
//!
//! Command output is normalized into [`ExecOutput`]. Large stdout or stderr
//! streams are truncated in the tool response and written to a temporary file
//! referenced by [`ExecOutput::raw_output_path`]. Native commands receive only a
//! small allowlist of host environment variables plus explicit configured keys;
//! arbitrary process environment variables are not forwarded.

#[cfg(target_os = "windows")]
use anda_core::windows_code_page_encoding;
use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, Tool, ToolEffect, ToolGroupInfo, ToolOutput,
    ToolPresentation,
};
use async_trait::async_trait;
use encoding_rs::{Encoding, UTF_8};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    process::Output,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

mod command;
/// Host runtime implementation.
pub mod native;
mod output;
mod sandbox;

pub use command::*;
pub use native::{NativeRuntime, NativeShell};
pub use output::{DEFAULT_OUTPUT_BYTES, OutputPreview, preview_output, sanitize_terminal_output};
pub use sandbox::{SandboxNetwork, SandboxPolicy};

use crate::{
    context::BaseCtx,
    extension::{deserialize_null_default, presented_call, tool_definition},
    hook::DynToolHook,
};

// Re-export the shared, grapheme-cluster-safe truncation helper so the historical
// `extension::shell::truncate_utf8_to_max_bytes` path keeps working.
pub use crate::truncate_utf8_to_max_bytes;

/// Maximum foreground shell command execution time before timeout handling.
pub const SHELL_TIMEOUT_SECS: u64 = 180;
/// Maximum native foreground shell runtime before moving the command to background execution.
pub const SHELL_AUTO_BACKGROUND_SECS: u64 = 42;
/// Maximum inline output size in bytes before writing a raw-output file.
pub const MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Environment variables safe to pass to shell commands.
/// Only functional variables are included — never API keys or secrets.
#[cfg(not(target_os = "windows"))]
const SAFE_ENV_VARS: &[&str] = &[
    "PATH", "HOME", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "USER", "SHELL", "TMPDIR",
];

/// Environment variables safe to pass to shell commands on Windows.
/// Includes Windows-specific variables needed for cmd.exe and program resolution.
#[cfg(target_os = "windows")]
const SAFE_ENV_VARS: &[&str] = &[
    "PATH",
    "PATHEXT",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TERM",
    "LANG",
    "USERNAME",
];

/// Runtime abstraction used by [`ShellTool`] to execute shell commands.
#[async_trait]
pub trait Executor: Send + Sync {
    /// Optional process-session capabilities. Legacy executors remain valid.
    fn capabilities(&self) -> ExecutorCapabilities {
        ExecutorCapabilities::default()
    }

    /// Starts a bounded process session. Executors must reject unsupported options.
    async fn execute_session(
        &self,
        _ctx: BaseCtx,
        _input: CommandArgs,
        _envs: HashMap<String, String>,
    ) -> Result<CommandOutput, BoxError> {
        Err("This executor does not support process sessions".into())
    }

    /// Interacts with a session after verifying its host-created scope and caller.
    async fn interact_session(
        &self,
        _ctx: BaseCtx,
        _input: SessionArgs,
    ) -> Result<SessionOutput, BoxError> {
        Err("This executor does not support process sessions".into())
    }
    /// Return the human-readable name of this runtime environment.
    ///
    /// Used in logs and diagnostics (e.g., `"native"`, `"sandbox"`).
    fn name(&self) -> &str;

    /// Return the operating system name exposed by this runtime.
    ///
    /// By default, this uses the host compile-time OS constant.
    fn os(&self) -> &str {
        std::env::consts::OS
    }

    /// Return the runtime base working directory.
    ///
    /// Runtime implementations resolve command execution relative to this path.
    fn workspace(&self) -> &PathBuf;

    /// Return the shell program name used by this runtime, if any.
    fn shell(&self) -> &str;

    /// Execute a shell command in this runtime environment, returning the output.
    async fn execute(
        &self,
        ctx: BaseCtx,
        input: ExecArgs,
        envs: HashMap<String, String>,
    ) -> Result<ExecOutput, BoxError>;
}

/// Arguments for shell process execution.
///
/// The schema descriptions for `env_keys` and `background` are
/// instance-dependent and are patched in [`ShellTool`]'s `definition()`.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct ExecArgs {
    /// The shell command to execute
    pub command: String,

    /// Additional custom environment variable keys to expose to the command.
    ///
    /// Values are taken from [`CustomEnv`] entries configured on [`ShellTool`].
    /// Variables marked [`CustomEnv::default`] are injected automatically and
    /// do not need to be listed here.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub env_keys: Vec<String>,

    /// Whether to start in background immediately.
    ///
    /// Native foreground commands that are still running after
    /// [`SHELL_AUTO_BACKGROUND_SECS`] are moved to background automatically.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub background: bool,
}

/// Normalized result returned by a shell execution.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ExecOutput {
    /// The working directory the command was executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    /// Process identifier, if provided by the runtime.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_id: Option<u32>,
    /// The status (exit code) of the process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_status: Option<String>,
    /// The data that the process wrote to stdout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stdout: Option<String>,
    /// The data that the process wrote to stderr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr: Option<String>,
    /// Path to the raw-output file when stdout and stderr together exceeded the
    /// model-facing budget ([`DEFAULT_OUTPUT_BYTES`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_output_path: Option<String>,
}

enum RawOutputPersistence {
    NotNeeded,
    Saved(String),
    Failed(String),
}

impl ExecOutput {
    /// Build an [`ExecOutput`] from a process handle and optional captured output.
    ///
    /// Output larger than the model-facing budget ([`DEFAULT_OUTPUT_BYTES`] for both
    /// streams together) is saved in full to `temp_dir`, so whatever a preview leaves out
    /// can still be read. A stream over [`MAX_OUTPUT_BYTES`] is also truncated here.
    pub async fn from_output(
        process_id: Option<u32>,
        output: Option<Output>,
        temp_dir: &Path,
    ) -> Self {
        let mut rt = ExecOutput {
            process_id,
            exit_status: output.as_ref().map(|o| o.status.to_string()),
            ..Default::default()
        };

        if let Some(output) = output {
            let stdout = decode_shell_output(&output.stdout);
            let stderr = decode_shell_output(&output.stderr);
            let raw_output = if output.stdout.len() + output.stderr.len() > DEFAULT_OUTPUT_BYTES
                || stdout.len() + stderr.len() > DEFAULT_OUTPUT_BYTES
            {
                let non_empty = |stream: &'_ [u8]| !stream.is_empty();
                match persist_raw_output(
                    temp_dir,
                    process_id,
                    Some(output.stdout.as_slice()).filter(|stream| non_empty(stream)),
                    Some(output.stderr.as_slice()).filter(|stream| non_empty(stream)),
                )
                .await
                {
                    Ok(Some(path)) => {
                        rt.raw_output_path = Some(path.clone());
                        RawOutputPersistence::Saved(path)
                    }
                    Ok(None) => RawOutputPersistence::NotNeeded,
                    Err(err) => RawOutputPersistence::Failed(err.to_string()),
                }
            } else {
                RawOutputPersistence::NotNeeded
            };

            if output.status.success() || !output.stdout.is_empty() {
                let stdout = format_output_preview("stdout", stdout, &raw_output);
                rt.stdout = Some(stdout);
            }

            if !output.stderr.is_empty() {
                let stderr = format_output_preview("stderr", stderr, &raw_output);
                rt.stderr = Some(stderr);
            }
        }
        rt
    }
}

/// Typed hook for shell tool calls.
pub type ShellToolHook = DynToolHook<ExecArgs, ExecOutput>;

/// Configured environment variable available to shell commands.
///
/// The `key` and `description` are exposed to model providers so callers can
/// discover optional variables. The `value` is only injected into subprocesses
/// and is never included in tool descriptions or JSON schemas.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct CustomEnv {
    /// Environment variable name.
    pub key: String,
    /// Environment variable value injected into the subprocess environment.
    pub value: String,
    /// Human-readable explanation of what this variable enables.
    #[serde(default)]
    pub description: String,
    /// Whether this variable is injected even when it is not requested.
    #[serde(default)]
    pub default: bool,
}

/// Tool implementation that exposes shell command execution to the engine.
#[derive(Clone)]
pub struct ShellTool {
    runtime: Arc<dyn Executor>,
    envs: Vec<CustomEnv>,
    name: String,
    description: String,
}

impl ShellTool {
    /// Tool name used for registration and function definition.
    pub const NAME: &'static str = "shell";

    /// Creates a shell tool with a runtime and a simple configured environment map.
    ///
    /// Each map entry becomes an optional [`CustomEnv`] without a description.
    /// Prefer [`Self::new_with_custom_envs`] when callers need to discover the
    /// available keys or when some variables should be injected by default.
    pub fn new(
        runtime: Arc<dyn Executor>,
        envs: HashMap<String, String>,
        name: Option<String>,
    ) -> Self {
        let envs = envs
            .into_iter()
            .map(|(key, value)| CustomEnv {
                key,
                value,
                description: String::new(),
                default: false,
            })
            .collect();
        Self::new_with_custom_envs(runtime, envs, name)
    }

    /// Creates a shell tool with documented custom environment variables.
    ///
    /// The custom environment list is not forwarded wholesale. Agents must request
    /// optional keys through [`ExecArgs::env_keys`], while variables with
    /// [`CustomEnv::default`] are injected automatically. Invalid environment
    /// variable names are ignored, and values are never exposed in tool metadata.
    pub fn new_with_custom_envs(
        runtime: Arc<dyn Executor>,
        envs: Vec<CustomEnv>,
        name: Option<String>,
    ) -> Self {
        let envs = normalize_custom_envs(envs);
        let name = name.unwrap_or_else(|| Self::NAME.to_string());
        let description = default_tool_description(runtime.as_ref(), &envs);

        Self {
            runtime,
            envs,
            name,
            description,
        }
    }

    /// Overrides the default tool description exposed to model providers.
    ///
    /// Custom environment metadata is appended so available keys remain
    /// discoverable, but values stay hidden.
    pub fn with_description(mut self, description: String) -> Self {
        self.description = append_custom_env_description(description, &self.envs);
        self
    }

    fn env_keys_parameter_description(&self) -> String {
        let Some(optional_envs) = format_optional_custom_env_description(&self.envs) else {
            return "Additional configured environment variable keys to set for the command. Auto-injected keys are already included."
                .to_string();
        };

        format!(
            "Optional custom environment variable keys to set for the command (auto-injected keys are already included; unknown or invalid keys are ignored):\n{optional_envs}"
        )
    }

    fn collect_shell_env_vars(&self, env_keys: &[String]) -> HashMap<String, String> {
        let mut out = HashMap::new();
        if self.runtime.name() == "native" {
            // For native runtime, we allow safe environment variables from the host process
            for key in SAFE_ENV_VARS {
                let candidate = normalized_env_key(key);
                if candidate.is_empty() || !is_valid_env_var_name(candidate.as_ref()) {
                    continue;
                }
                if let Ok(val) = std::env::var(candidate.as_ref()) {
                    out.insert(candidate.to_string(), val);
                }
            }
        }

        for env in self.envs.iter().filter(|env| env.default) {
            if !out.contains_key(&env.key) {
                out.insert(env.key.clone(), env.value.clone());
            }
        }

        for key in env_keys.iter() {
            let candidate = normalized_env_key(key);
            if candidate.is_empty() || !is_valid_env_var_name(candidate.as_ref()) {
                continue;
            }
            if !out.contains_key(candidate.as_ref())
                && let Some(env) = self.envs.iter().find(|env| env.key == candidate.as_ref())
            {
                out.insert(candidate.to_string(), env.value.clone());
            }
        }
        out
    }
}

impl Tool<BaseCtx> for ShellTool {
    type Args = ExecArgs;
    type Output = ExecOutput;

    fn name(&self) -> String {
        self.name.clone()
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn group(&self) -> Option<ToolGroupInfo> {
        Some(command::shell_group())
    }

    fn definition(&self) -> FunctionDefinition {
        let mut definition = tool_definition::<Self::Args>(self.name(), self.description());
        definition.parameters["properties"]["env_keys"]["description"] =
            self.env_keys_parameter_description().into();
        definition.parameters["properties"]["background"]["description"] = format!(
            "Whether to start the command in the background and return immediately. If false, native commands still running after {SHELL_AUTO_BACKGROUND_SECS} seconds move to the background automatically instead of failing with a timeout. Once a command is in the background, its later output and final result are not part of this tool result; the host may report them later as separate progress and completion updates."
        )
        .into();
        definition
    }

    fn effect(&self, _args: &Json) -> ToolEffect {
        ToolEffect::Mutating
    }

    /// Execute a shell command and return structured output.
    ///
    /// # Arguments
    /// * `ctx` - Base context.
    /// * `args` - Command arguments including command string and execution mode.
    /// * `_resources` - Additional resources (currently unused).
    ///
    /// # Returns
    /// A [`ToolOutput`] containing [`ExecOutput`].
    ///
    /// Runtime failures and timeout events still resolve to `Ok` with a typed
    /// [`ExecOutput`] (`stderr` populated, `exit_status` absent) so the model
    /// can react to them as regular tool output, but they are flagged with
    /// `is_error: Some(true)` for hooks, providers, and telemetry. A command
    /// that runs and exits non-zero is regular output, not a tool error.
    async fn call(
        &self,
        ctx: BaseCtx,
        args: Self::Args,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<Self::Output>, BoxError> {
        let ctx = &ctx;
        presented_call(ctx, args, |args| async move {
            let command = args.command.clone();
            let envs = self.collect_shell_env_vars(&args.env_keys);

            let result = tokio::time::timeout(
                Duration::from_secs(SHELL_TIMEOUT_SECS),
                self.runtime.execute(ctx.clone(), args, envs),
            )
            .await;

            let rt = match result {
                Ok(Ok(output)) => {
                    let model_output = Some(format_exec_presentation(ctx, &output));
                    ToolOutput {
                        model_output,
                        ..ToolOutput::new(output)
                    }
                }
                Ok(Err(err)) => {
                    let out = ExecOutput {
                        stderr: Some(format!(
                            "Failed to execute command: {command}, error: {err}"
                        )),
                        ..Default::default()
                    };
                    let model_output = Some(format_exec_presentation(ctx, &out));
                    ToolOutput {
                        is_error: Some(true),
                        model_output,
                        ..ToolOutput::new(out)
                    }
                }
                Err(_) => {
                    let out = ExecOutput {
                        stderr: Some(format!(
                            "Failed to execute command: {command}, error: timed out after {SHELL_TIMEOUT_SECS}s and was killed"
                        )),
                        ..Default::default()
                    };
                    let model_output = Some(format_exec_presentation(ctx, &out));
                    ToolOutput {
                        is_error: Some(true),
                        model_output,
                        ..ToolOutput::new(out)
                    }
                }
            };

            Ok(rt)
        })
        .await
    }
}

fn normalized_env_key(key: &str) -> std::borrow::Cow<'_, str> {
    #[cfg(windows)]
    {
        std::borrow::Cow::Owned(key.trim().to_ascii_uppercase())
    }
    #[cfg(not(windows))]
    {
        std::borrow::Cow::Borrowed(key.trim())
    }
}

fn normalize_custom_envs(envs: Vec<CustomEnv>) -> Vec<CustomEnv> {
    let mut by_key = HashMap::new();
    for mut env in envs {
        env.key = normalized_env_key(&env.key).into_owned();
        env.description = env.description.trim().to_string();
        if env.key.is_empty() || !is_valid_env_var_name(&env.key) {
            continue;
        }
        by_key.entry(env.key.clone()).or_insert(env);
    }

    let mut envs = by_key.into_values().collect::<Vec<_>>();
    envs.sort_by(|left, right| left.key.cmp(&right.key));
    envs
}

fn default_tool_description(runtime: &dyn Executor, envs: &[CustomEnv]) -> String {
    let description = format!(
        "Execute a shell command in the workspace directory (Runtime: {}, OS: {}, Shell: {}). Every call starts a new shell there: `cd` and variables do not carry over to the next call.",
        runtime.name(),
        runtime.os(),
        runtime.shell()
    );

    append_custom_env_description(description, envs)
}

fn append_custom_env_description(mut description: String, envs: &[CustomEnv]) -> String {
    if envs.is_empty() {
        return description;
    }

    let auto_lines: Vec<String> = envs
        .iter()
        .filter(|env| env.default)
        .map(|env| {
            if env.description.is_empty() {
                format!("- {} (auto-injected)", env.key)
            } else {
                format!("- {} (auto-injected): {}", env.key, env.description)
            }
        })
        .collect();
    let optional_keys: Vec<&str> = envs
        .iter()
        .filter(|env| !env.default)
        .map(|env| env.key.as_str())
        .collect();

    description.push_str(
        "\n\nCustom environment variables are listed by key only; values are never exposed.",
    );
    if !auto_lines.is_empty() {
        description.push_str("\nAuto-injected variables:\n");
        description.push_str(&auto_lines.join("\n"));
    }
    if !optional_keys.is_empty() {
        description.push_str(&format!(
            "\nOptional keys (see `env_keys` for details): {}",
            optional_keys.join(", ")
        ));
    }

    description
}

fn format_optional_custom_env_description(envs: &[CustomEnv]) -> Option<String> {
    let optional: Vec<String> = envs
        .iter()
        .filter(|env| !env.default)
        .map(|env| {
            if env.description.is_empty() {
                format!("- {}", env.key)
            } else {
                format!("- {}: {}", env.key, env.description)
            }
        })
        .collect();
    if optional.is_empty() {
        return None;
    }
    Some(optional.join("\n"))
}

fn format_exec_presentation(ctx: &BaseCtx, output: &ExecOutput) -> ToolPresentation {
    let mut header_parts = Vec::new();
    if let Some(status) = &output.exit_status {
        header_parts.push(status.clone());
    }
    if let Some(pid) = output.process_id {
        header_parts.push(format!("pid={pid}"));
    }
    if let Some(ws) = &output.workspace {
        header_parts.push(format!("cwd={ws}"));
    }
    if let Some(path) = &output.raw_output_path {
        header_parts.push(format!("raw_output={path}"));
    }

    // Match the combined stream budget in from_output. The header and labels are extra.
    let mut budget = DEFAULT_OUTPUT_BYTES;
    let mut sections = Vec::new();
    if !header_parts.is_empty() {
        let header = format!("[{}]", header_parts.join(" | "));
        budget += header.len() + 1;
        sections.push(header);
    }
    if let Some(stdout) = &output.stdout {
        let cleaned = sanitize_terminal_output(stdout);
        if !cleaned.is_empty() {
            sections.push(cleaned);
        }
    }
    if let Some(stderr) = &output.stderr {
        let cleaned = sanitize_terminal_output(stderr);
        if !cleaned.is_empty() {
            budget += "[stderr]\n".len() + usize::from(output.stdout.is_some());
            sections.push(format!("[stderr]\n{cleaned}"));
        }
    }
    if sections.is_empty() {
        sections.push("(no output)".to_string());
    }
    let joined = sections.join("\n");
    let text = if joined.len() <= budget {
        joined
    } else {
        let preview = preview_output(&joined, budget);
        crate::context::record_truncation(ctx, &preview.text);
        preview.text
    };
    ToolPresentation {
        text,
        media: Vec::new(),
    }
}

fn is_valid_env_var_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn format_output_preview(
    stream_name: &str,
    mut text: String,
    raw_output: &RawOutputPersistence,
) -> String {
    if text.len() <= MAX_OUTPUT_BYTES {
        return text;
    }

    let detail = match raw_output {
        RawOutputPersistence::NotNeeded => String::new(),
        RawOutputPersistence::Saved(path) => format!("; full output saved to {path}"),
        RawOutputPersistence::Failed(err) => {
            format!("; failed to save full output to temp file: {err}")
        }
    };
    let max_preview_bytes = MAX_OUTPUT_BYTES.saturating_sub(detail.len() + 64);
    let preview = preview_output(&text, max_preview_bytes);
    let cutoff = text.len() - preview.omitted_bytes;
    text = preview.text;
    text.push_str(&format!(
        "\n... [{stream_name} truncated; {cutoff} bytes retained{detail}]"
    ));
    text
}

pub(crate) fn decode_shell_output(bytes: &[u8]) -> String {
    decode_shell_output_with_encoding(bytes, shell_output_encoding())
}

fn decode_shell_output_with_encoding(bytes: &[u8], fallback_encoding: &'static Encoding) -> String {
    if bytes.is_empty() {
        return String::new();
    }

    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }

    let (text, _, _) = fallback_encoding.decode(bytes);
    text.into_owned()
}

pub(crate) fn complete_shell_output_prefix_len(bytes: &[u8]) -> usize {
    // Match decode_shell_output's UTF-8 preference even on a legacy Windows
    // code page. A trailing incomplete UTF-8 sequence belongs to the next read.
    match std::str::from_utf8(bytes) {
        Ok(_) => return bytes.len(),
        Err(error) if error.error_len().is_none() => return error.valid_up_to(),
        Err(_) => {}
    }
    complete_shell_output_prefix_len_with_encoding(bytes, shell_output_encoding())
}

fn complete_shell_output_prefix_len_with_encoding(
    bytes: &[u8],
    encoding: &'static Encoding,
) -> usize {
    match encoding.name() {
        "UTF-8" => complete_utf8_prefix_len(bytes),
        "GBK" | "Big5" | "Shift_JIS" | "EUC-KR" => {
            complete_legacy_multibyte_prefix_len(bytes, encoding)
        }
        _ => bytes.len(),
    }
}

fn complete_utf8_prefix_len(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }

    let mut continuation_start = bytes.len();
    while continuation_start > 0 && is_utf8_continuation_byte(bytes[continuation_start - 1]) {
        continuation_start -= 1;
    }

    if continuation_start == 0 {
        return bytes.len();
    }

    let lead_index = if continuation_start == bytes.len() {
        bytes.len() - 1
    } else {
        continuation_start - 1
    };
    let required_len = utf8_sequence_len(bytes[lead_index]);
    if required_len > 1 && bytes.len() - lead_index < required_len {
        lead_index
    } else {
        bytes.len()
    }
}

fn is_utf8_continuation_byte(byte: u8) -> bool {
    byte & 0b1100_0000 == 0b1000_0000
}

fn utf8_sequence_len(byte: u8) -> usize {
    if byte & 0b1000_0000 == 0 {
        1
    } else if byte & 0b1110_0000 == 0b1100_0000 {
        2
    } else if byte & 0b1111_0000 == 0b1110_0000 {
        3
    } else if byte & 0b1111_1000 == 0b1111_0000 {
        4
    } else {
        1
    }
}

fn complete_legacy_multibyte_prefix_len(bytes: &[u8], encoding: &'static Encoding) -> usize {
    let mut len = 0;
    while len < bytes.len() {
        let byte = bytes[len];
        if legacy_multibyte_lead_byte(encoding, byte) {
            let Some(&trail) = bytes.get(len + 1) else {
                break;
            };
            if legacy_multibyte_trail_byte(encoding, trail) {
                len += 2;
            } else {
                len += 1;
            }
        } else {
            len += 1;
        }
    }
    len
}

fn legacy_multibyte_lead_byte(encoding: &'static Encoding, byte: u8) -> bool {
    match encoding.name() {
        "GBK" | "Big5" | "EUC-KR" => (0x81..=0xfe).contains(&byte),
        "Shift_JIS" => (0x81..=0x9f).contains(&byte) || (0xe0..=0xfc).contains(&byte),
        _ => false,
    }
}

fn legacy_multibyte_trail_byte(encoding: &'static Encoding, byte: u8) -> bool {
    match encoding.name() {
        "GBK" => (0x40..=0x7e).contains(&byte) || (0x80..=0xfe).contains(&byte),
        "Big5" => (0x40..=0x7e).contains(&byte) || (0xa1..=0xfe).contains(&byte),
        "EUC-KR" => {
            (0x41..=0x5a).contains(&byte)
                || (0x61..=0x7a).contains(&byte)
                || (0x81..=0xfe).contains(&byte)
        }
        "Shift_JIS" => (0x40..=0x7e).contains(&byte) || (0x80..=0xfc).contains(&byte),
        _ => false,
    }
}

fn shell_output_encoding() -> &'static Encoding {
    #[cfg(target_os = "windows")]
    {
        windows_code_page_encoding(windows_shell_code_page()).unwrap_or(UTF_8)
    }
    #[cfg(not(target_os = "windows"))]
    {
        UTF_8
    }
}

#[cfg(target_os = "windows")]
fn windows_shell_code_page() -> u32 {
    // `cmd.exe` built-ins such as `dir` emit bytes using the OEM code page
    // when stdout is piped. On Chinese Windows this is typically CP936 (GBK).
    unsafe { windows_sys::Win32::Globalization::GetOEMCP() }
}

async fn persist_raw_output(
    temp_dir: &Path,
    process_id: Option<u32>,
    stdout: Option<&[u8]>,
    stderr: Option<&[u8]>,
) -> std::io::Result<Option<String>> {
    if stdout.is_none() && stderr.is_none() {
        return Ok(None);
    }

    tokio::fs::create_dir_all(temp_dir).await?;

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let process_id = process_id
        .map(|id| id.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let file_name = format!(
        "anda-shell-output-{process_id}-{timestamp}-{:016x}.log",
        rand::random::<u64>()
    );
    let path = temp_dir.join(file_name);

    let mut options = tokio::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(&path).await?;
    tokio::io::AsyncWriteExt::write_all(&mut file, &build_raw_output_bytes(stdout, stderr)).await?;
    // tokio completes the last write in the background; surface its error before
    // handing the path to the caller.
    tokio::io::AsyncWriteExt::flush(&mut file).await?;
    Ok(Some(path.display().to_string()))
}

fn build_raw_output_bytes(stdout: Option<&[u8]>, stderr: Option<&[u8]>) -> Vec<u8> {
    match (stdout, stderr) {
        (Some(stdout), None) => stdout.to_vec(),
        (None, Some(stderr)) => stderr.to_vec(),
        (Some(stdout), Some(stderr)) => {
            let mut content = Vec::with_capacity(stdout.len() + stderr.len() + 40);
            content.extend_from_slice(b"===== stdout =====\n");
            content.extend_from_slice(stdout);
            if !stdout.ends_with(b"\n") {
                content.push(b'\n');
            }
            content.extend_from_slice(b"\n===== stderr =====\n");
            content.extend_from_slice(stderr);
            if !stderr.ends_with(b"\n") {
                content.push(b'\n');
            }
            content
        }
        (None, None) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use std::process::ExitStatus;

    struct TestRuntime {
        name: &'static str,
        workspace: PathBuf,
    }

    impl TestRuntime {
        fn new(name: &'static str) -> Self {
            Self {
                name,
                workspace: PathBuf::from("/tmp/anda-shell-test-workspace"),
            }
        }
    }

    #[async_trait]
    impl Executor for TestRuntime {
        fn name(&self) -> &str {
            self.name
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
            unreachable!("test runtime does not execute commands")
        }
    }

    /// Executor whose `execute` either fails or succeeds, so the tool's error
    /// policy can be observed without spawning a process.
    struct ScriptedRuntime {
        workspace: PathBuf,
        fail: bool,
    }

    #[async_trait]
    impl Executor for ScriptedRuntime {
        fn name(&self) -> &str {
            "scripted"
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
            if self.fail {
                return Err("spawn refused".into());
            }
            // A command that ran and exited non-zero is regular output.
            Ok(ExecOutput {
                exit_status: Some("exit status: 1".to_string()),
                stderr: Some("boom".to_string()),
                ..Default::default()
            })
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn executor_failure_keeps_typed_output_and_flags_is_error() {
        let ctx = crate::engine::EngineBuilder::new().mock_ctx().base;
        let workspace = std::env::temp_dir();

        let failing = ShellTool::new(
            Arc::new(ScriptedRuntime {
                workspace: workspace.clone(),
                fail: true,
            }),
            HashMap::new(),
            None,
        );
        let output = failing
            .call(
                ctx.clone(),
                ExecArgs {
                    command: "true".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(output.is_error, Some(true));
        assert!(
            output
                .output
                .stderr
                .as_deref()
                .is_some_and(|stderr| stderr.contains("spawn refused"))
        );
        assert_eq!(output.output.exit_status, None);

        // A command that runs and exits non-zero stays regular output.
        let running = ShellTool::new(
            Arc::new(ScriptedRuntime {
                workspace,
                fail: false,
            }),
            HashMap::new(),
            None,
        );
        let output = running
            .call(
                ctx,
                ExecArgs {
                    command: "false".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(output.is_error, None);
        assert_eq!(output.output.exit_status.as_deref(), Some("exit status: 1"));
    }

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        async fn new() -> Self {
            let path = std::env::temp_dir()
                .join(format!("anda-process-test-{:016x}", rand::random::<u64>()));
            tokio::fs::create_dir_all(&path).await.unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(unix)]
    fn success_status() -> ExitStatus {
        use std::os::unix::process::ExitStatusExt;

        ExitStatus::from_raw(0)
    }

    #[cfg(windows)]
    fn success_status() -> ExitStatus {
        use std::os::windows::process::ExitStatusExt;

        ExitStatus::from_raw(0)
    }

    fn custom_env(key: &str, value: &str, description: &str, default: bool) -> CustomEnv {
        CustomEnv {
            key: key.to_string(),
            value: value.to_string(),
            description: description.to_string(),
            default,
        }
    }

    #[tokio::test]
    async fn persists_large_stdout_to_temp_file() {
        let temp_dir = TestTempDir::new().await;
        let stdout = vec![b'a'; MAX_OUTPUT_BYTES + 128];
        let output = Output {
            status: success_status(),
            stdout: stdout.clone(),
            stderr: Vec::new(),
        };

        let result = ExecOutput::from_output(Some(7), Some(output), temp_dir.path()).await;

        let raw_output_path = result.raw_output_path.as_ref().unwrap();
        let raw_output = tokio::fs::read(raw_output_path).await.unwrap();
        assert_eq!(raw_output, stdout);
        assert!(
            result
                .stdout
                .as_ref()
                .unwrap()
                .contains("full output saved to")
        );
        assert!(result.stdout.as_ref().unwrap().len() <= MAX_OUTPUT_BYTES);
    }

    #[tokio::test]
    async fn persists_large_stdout_and_stderr_to_shared_temp_file() {
        let temp_dir = TestTempDir::new().await;
        let stdout = vec![b'o'; MAX_OUTPUT_BYTES + 64];
        let stderr = vec![b'e'; MAX_OUTPUT_BYTES + 96];
        let output = Output {
            status: success_status(),
            stdout: stdout.clone(),
            stderr: stderr.clone(),
        };

        let result = ExecOutput::from_output(Some(11), Some(output), temp_dir.path()).await;

        let raw_output_path = result.raw_output_path.as_ref().unwrap();
        let raw_output = tokio::fs::read(raw_output_path).await.unwrap();
        assert!(raw_output.starts_with(b"===== stdout =====\n"));
        assert!(
            raw_output
                .windows(stdout.len())
                .any(|window| window == stdout)
        );
        assert!(
            raw_output
                .windows(stderr.len())
                .any(|window| window == stderr)
        );
        assert!(
            result
                .stdout
                .as_ref()
                .unwrap()
                .contains("full output saved to")
        );
        assert!(
            result
                .stderr
                .as_ref()
                .unwrap()
                .contains("full output saved to")
        );
    }

    #[tokio::test]
    async fn output_beyond_the_model_view_is_saved_and_referenced() {
        let temp_dir = TestTempDir::new().await;
        let stdout: String = (0..6_000).map(|i| format!("line {i}\n")).collect();
        assert!(stdout.len() > DEFAULT_OUTPUT_BYTES && stdout.len() < MAX_OUTPUT_BYTES);
        let output = Output {
            status: success_status(),
            stdout: stdout.clone().into_bytes(),
            stderr: Vec::new(),
        };

        let result = ExecOutput::from_output(Some(17), Some(output), temp_dir.path()).await;
        // Hosts still get the whole stream inline.
        assert_eq!(result.stdout.as_deref(), Some(stdout.as_str()));
        let path = result.raw_output_path.clone().unwrap();
        assert_eq!(tokio::fs::read(&path).await.unwrap(), stdout.as_bytes());
        let ctx = crate::engine::EngineBuilder::new().mock_ctx().base;
        let view = format_exec_presentation(&ctx, &result);
        assert!(view.text.len() <= DEFAULT_OUTPUT_BYTES + 1024);
        assert!(view.text.contains(&path), "the view must name the file");
    }

    #[tokio::test]
    async fn shell_headers_do_not_cut_streams_that_fit_the_budget() {
        let temp_dir = TestTempDir::new().await;
        let ctx = crate::engine::EngineBuilder::new().mock_ctx().base;
        let output = Output {
            status: success_status(),
            stdout: vec![b'x'; DEFAULT_OUTPUT_BYTES - 3],
            stderr: b"end".to_vec(),
        };
        let result = ExecOutput::from_output(Some(1), Some(output), temp_dir.path()).await;
        assert!(result.raw_output_path.is_none());
        let view = format_exec_presentation(&ctx, &result);
        assert!(view.text.contains(result.stdout.as_deref().unwrap()));
        assert!(view.text.ends_with("[stderr]\nend"));
    }

    #[tokio::test]
    async fn keeps_small_output_inline() {
        let temp_dir = TestTempDir::new().await;
        let output = Output {
            status: success_status(),
            stdout: b"ok\n".to_vec(),
            stderr: b"warn\n".to_vec(),
        };

        let result = ExecOutput::from_output(Some(13), Some(output), temp_dir.path()).await;

        assert_eq!(result.raw_output_path, None);
        assert_eq!(result.stdout.as_deref(), Some("ok\n"));
        assert_eq!(result.stderr.as_deref(), Some("warn\n"));
    }

    #[test]
    fn shell_output_decoder_handles_gbk_and_preserves_utf8() {
        let gbk = [0xd6, 0xd0, 0xce, 0xc4, b'.', b't', b'x', b't', b'\n'];

        assert_eq!(
            decode_shell_output_with_encoding(&gbk, encoding_rs::GBK),
            "中文.txt\n"
        );
        assert_eq!(
            decode_shell_output_with_encoding("中文.txt\n".as_bytes(), encoding_rs::GBK),
            "中文.txt\n"
        );
        assert_eq!(
            complete_shell_output_prefix_len_with_encoding(&gbk[..1], encoding_rs::GBK),
            0
        );
        assert_eq!(
            complete_shell_output_prefix_len_with_encoding(&gbk[..3], encoding_rs::GBK),
            2
        );
        assert_eq!(
            complete_shell_output_prefix_len_with_encoding(&gbk, encoding_rs::GBK),
            gbk.len()
        );
    }

    #[test]
    fn collect_shell_env_vars_injects_safe_host_vars_for_native_runtime() {
        // Regression guard: the native runtime must report `name() == "native"` so safe host
        // env vars (PATH/HOME/...) are forwarded. A mismatched name silently dropped them.
        let tool = ShellTool::new(
            Arc::new(NativeRuntime::new(PathBuf::from(
                "/tmp/anda-native-env-test",
            ))),
            HashMap::new(),
            None,
        );

        let collected = tool.collect_shell_env_vars(&[]);

        // PATH is part of SAFE_ENV_VARS on every platform and is set in the test environment.
        if std::env::var_os("PATH").is_some() {
            assert!(
                collected.contains_key("PATH"),
                "native runtime should forward host PATH"
            );
        }
    }

    #[test]
    fn collect_shell_env_vars_uses_configured_keys_once() {
        let mut envs = HashMap::new();
        envs.insert("ANDA_TEST_ENV".to_string(), "configured".to_string());
        envs.insert("INVALID-NAME".to_string(), "ignored".to_string());
        let tool = ShellTool::new(Arc::new(TestRuntime::new("sandbox")), envs, None);

        let collected = tool.collect_shell_env_vars(&[
            " ANDA_TEST_ENV ".to_string(),
            "ANDA_TEST_ENV".to_string(),
            "INVALID-NAME".to_string(),
            "MISSING".to_string(),
        ]);

        assert_eq!(collected.len(), 1);
        assert_eq!(
            collected.get("ANDA_TEST_ENV").map(String::as_str),
            Some("configured")
        );
    }

    #[test]
    fn collect_shell_env_vars_auto_injects_default_custom_envs() {
        let tool = ShellTool::new_with_custom_envs(
            Arc::new(TestRuntime::new("sandbox")),
            vec![
                custom_env(
                    "ANDA_AUTO_ENV",
                    "auto",
                    "Always needed by the runtime",
                    true,
                ),
                custom_env(
                    "ANDA_OPTIONAL_ENV",
                    "optional",
                    "Only needed for optional operations",
                    false,
                ),
            ],
            None,
        );

        let collected = tool.collect_shell_env_vars(&[]);

        assert_eq!(collected.len(), 1);
        assert_eq!(
            collected.get("ANDA_AUTO_ENV").map(String::as_str),
            Some("auto")
        );
        assert!(!collected.contains_key("ANDA_OPTIONAL_ENV"));
    }

    #[test]
    fn collect_shell_env_vars_uses_requested_custom_envs() {
        let tool = ShellTool::new_with_custom_envs(
            Arc::new(TestRuntime::new("sandbox")),
            vec![
                custom_env(
                    "ANDA_AUTO_ENV",
                    "auto",
                    "Always needed by the runtime",
                    true,
                ),
                custom_env(
                    " ANDA_OPTIONAL_ENV ",
                    "optional",
                    "Only needed for optional operations",
                    false,
                ),
                custom_env("INVALID-NAME", "ignored", "Invalid key", true),
            ],
            None,
        );

        let collected = tool.collect_shell_env_vars(&[
            " ANDA_OPTIONAL_ENV ".to_string(),
            "ANDA_OPTIONAL_ENV".to_string(),
            "INVALID-NAME".to_string(),
            "MISSING".to_string(),
        ]);

        assert_eq!(collected.len(), 2);
        assert_eq!(
            collected.get("ANDA_AUTO_ENV").map(String::as_str),
            Some("auto")
        );
        assert_eq!(
            collected.get("ANDA_OPTIONAL_ENV").map(String::as_str),
            Some("optional")
        );
    }

    #[test]
    fn definition_describes_custom_envs_without_exposing_values() {
        let tool = ShellTool::new_with_custom_envs(
            Arc::new(TestRuntime::new("sandbox")),
            vec![
                custom_env("ANDA_AUTO_ENV", "auto-secret", "Always available", true),
                custom_env(
                    "ANDA_OPTIONAL_ENV",
                    "optional-secret",
                    "Request this for optional operations",
                    false,
                ),
                custom_env("INVALID-NAME", "ignored-secret", "Invalid key", true),
            ],
            None,
        );

        let description = <ShellTool as Tool<BaseCtx>>::description(&tool);
        assert!(description.contains("ANDA_AUTO_ENV"));
        assert!(description.contains("Always available"));
        assert!(description.contains("auto-injected"));
        assert!(description.contains("ANDA_OPTIONAL_ENV"));
        // Optional descriptions live on `env_keys` to avoid duplicating the full list twice.
        assert!(!description.contains("Request this for optional operations"));
        assert!(!description.contains("auto-secret"));
        assert!(!description.contains("optional-secret"));
        assert!(!description.contains("INVALID-NAME"));

        let definition = <ShellTool as Tool<BaseCtx>>::definition(&tool);
        let env_keys_description = definition.parameters["properties"]["env_keys"]["description"]
            .as_str()
            .unwrap();
        assert!(env_keys_description.contains("ANDA_OPTIONAL_ENV"));
        assert!(env_keys_description.contains("Request this for optional operations"));
        assert!(!env_keys_description.contains("ANDA_AUTO_ENV"));
        assert!(!env_keys_description.contains("optional-secret"));
    }

    #[test]
    fn custom_description_keeps_custom_env_metadata() {
        let tool = ShellTool::new_with_custom_envs(
            Arc::new(TestRuntime::new("sandbox")),
            vec![custom_env(
                "ANDA_OPTIONAL_ENV",
                "optional-secret",
                "Request this for optional operations",
                false,
            )],
            None,
        )
        .with_description("Run shell commands for tests".to_string());

        let description = <ShellTool as Tool<BaseCtx>>::description(&tool);
        assert!(description.starts_with("Run shell commands for tests"));
        assert!(description.contains("ANDA_OPTIONAL_ENV"));
        assert!(!description.contains("optional-secret"));
    }
}
