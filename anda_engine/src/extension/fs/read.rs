//! File read tool for configured workspaces.
//!
//! Text files are decoded with platform-aware fallbacks, while binary or
//! unsupported files are returned as base64. Large inline output is truncated
//! with paging metadata.

use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, StateFeatures, Tool, ToolEffect, ToolGroupInfo,
    ToolOutput, ToolPresentation,
};
use ic_auth_types::ByteBufB64;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

use super::{
    BASE64_ENCODING, DEFAULT_INLINE_CONTENT_BYTES, MAX_FILE_SIZE_BYTES, MAX_INLINE_CONTENT_BYTES,
    UTF8_ENCODING, WorkspaceScope, decode_file_text, format_workspaces, normalize_workspaces,
    short_digest, truncate_inline_text,
};
use crate::{
    context::BaseCtx,
    extension::{
        deserialize_null_default, inline_media_presentation, presented_call, tool_definition,
    },
    hook::DynToolHook,
};

/// Maximum file size eligible for windowed line streaming when `limit > 0`.
const MAX_STREAMED_WINDOW_FILE_BYTES: u64 = 100 * 1024 * 1024;
/// Maximum single-line byte length tolerated while streaming >10 MiB files.
const MAX_STREAMED_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum bytes shown per line in the model-facing line-numbered view before clipping.
const MAX_MODEL_LINE_BYTES: usize = 4096;

/// Arguments for filesystem read operations.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct ReadFileArgs {
    /// Path to the file. Relative paths resolve from the configured workspaces in priority order; absolute paths must be inside one configured workspace.
    pub path: String,
    /// First line to return, counting from 1 like the line numbers in the output (default: 1). To continue a truncated read, pass the `start_line` the response names.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub start_line: usize,
    /// Maximum number of text lines to return (default: 0, as many as fit in the 64 KiB response budget). Text files over 10 MiB, up to 100 MiB, need a limit.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub limit: usize,
}

/// Normalized result returned by a filesystem read operation.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ReadFileOutput {
    /// File content as decoded text or base64-encoded bytes for unsupported/binary files.
    pub content: String,
    /// The encoding of the file content.
    pub encoding: String,
    /// The size of the file in bytes.
    pub size: u64,
    /// The MIME type of the file content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    /// The number of lines in the file content, if the content is decoded text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_lines: Option<usize>,
    /// True when `content` was truncated to the inline output limit. Page through
    /// large text files with `start_line` and `limit`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// SHA-256 hex digest of the full file bytes (absent for streamed >10 MiB windows).
    /// It, or the prefix shown to the model, can be passed to `edit_file.expected_sha256` and
    /// `apply_patch.expected_versions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// One-based line number of the first returned text line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_line: Option<usize>,
    /// One-based line number of the last returned text line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<usize>,
    /// `start_line` to pass to the next `read_file` call when more lines remain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_start_line: Option<usize>,
}

/// Typed hook for read-file tool calls.
pub type ReadFileHook = DynToolHook<ReadFileArgs, ReadFileOutput>;

/// Tool implementation for reading files inside configured workspaces.
#[derive(Clone)]
pub struct ReadFileTool {
    workspaces: Vec<PathBuf>,
    description: String,
    max_inline_bytes: usize,
}

impl ReadFileTool {
    /// Tool name used for registration and function definition.
    pub const NAME: &'static str = "read_file";

    /// Create a new `ReadFileTool` with the default workspace directory.
    /// A call may narrow the workspace by including `workspace` or `workspaces` in the tool
    /// call's context meta extra. Request metadata is caller-controlled, so a requested
    /// directory is honored only when it resolves inside a configured workspace.
    pub fn new(workspace: PathBuf) -> Self {
        Self::with_workspaces([workspace])
    }

    /// Create a new `ReadFileTool` with the default workspace directories.
    /// A requested workspace that resolves inside one of these takes precedence at call
    /// time; one that does not is ignored, so these bound everything the tool can reach.
    pub fn with_workspaces<I>(workspaces: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        let workspaces = normalize_workspaces(workspaces);
        let description = format!(
            "Read one file in the workspace directories ({}). Text comes back with line numbers (`12: text`; the prefix is not part of the file) and a `sha256` version that `edit_file` and `apply_patch` accept. Up to {} KiB per call; use `start_line` and `limit` for a part of a larger file. Images and audio are shown as media; other binary files return metadata only.",
            format_workspaces(&workspaces),
            DEFAULT_INLINE_CONTENT_BYTES / 1024
        );
        Self {
            workspaces,
            description,
            max_inline_bytes: DEFAULT_INLINE_CONTENT_BYTES,
        }
    }

    /// Overrides the inline content byte budget, clamped to `1 KiB..=256 KiB` (default `64 KiB`).
    pub fn with_max_inline_bytes(mut self, bytes: usize) -> Self {
        self.max_inline_bytes = bytes.clamp(1024, MAX_INLINE_CONTENT_BYTES);
        self
    }

    /// Overrides the function description exposed to the model.
    pub fn with_description(mut self, description: String) -> Self {
        self.description = description;
        self
    }
}

impl Tool<BaseCtx> for ReadFileTool {
    type Args = ReadFileArgs;
    type Output = ReadFileOutput;

    fn name(&self) -> String {
        Self::NAME.to_string()
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn group(&self) -> Option<ToolGroupInfo> {
        Some(super::fs_tool_group_info())
    }

    fn definition(&self) -> FunctionDefinition {
        tool_definition::<Self::Args>(self.name(), self.description())
    }

    fn effect(&self, _args: &Json) -> ToolEffect {
        ToolEffect::ReadOnly
    }

    async fn call(
        &self,
        ctx: BaseCtx,
        args: Self::Args,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<Self::Output>, BoxError> {
        let ctx = &ctx;
        presented_call(ctx, args, |args| async move {
            let scope = WorkspaceScope::for_call(ctx.meta(), &self.workspaces).await;
            let max_inline_bytes = self.max_inline_bytes;
            let offset = args.start_line.saturating_sub(1);
            let mut target = if args.limit > 0 {
                scope
                    .open_read_with_limit(&args.path, MAX_STREAMED_WINDOW_FILE_BYTES)
                    .await?
            } else {
                scope.open_read(&args.path).await?
            };
            let file_size = target.metadata.len();

            // Stream windowed line slices for oversized (>10 MiB) text files so
            // agents can inspect large logs without loading the full file into memory.
            if file_size > MAX_FILE_SIZE_BYTES {
                return read_streamed_text_window(
                    &args.path,
                    target,
                    offset,
                    args.limit,
                    max_inline_bytes,
                )
                .await;
            }

            let data = target.read_bytes().await?;
            let sha256 = hex::encode(Sha256::digest(&data));
            let mut output = ReadFileOutput {
                content: String::new(),
                encoding: UTF8_ENCODING.to_string(),
                size: data.len() as u64,
                sha256: Some(sha256.clone()),
                ..Default::default()
            };
            if let Some(kind) = infer2::get(&data) {
                output.mime_type = Some(kind.mime_type().to_string());
            }
            let model_output = match decode_file_text(data) {
                Ok(decoded) => {
                    output.encoding = decoded.encoding;
                    let text = decoded.text;
                    let total_lines = text.lines().count();
                    output.total_lines = Some(total_lines);

                    let preserve_trailing_newline = offset == 0 && args.limit == 0;
                    let mut returned_lines = 0;
                    if preserve_trailing_newline {
                        output.content = text;
                        output.truncated = truncate_inline_text(&mut output.content, max_inline_bytes);
                        returned_lines = output.content.lines().count();
                    } else {
                        // Count actual lines, including blank ones. Splitting a byte-truncated
                        // join on '\n' would mistake the final separator for another line.
                        let limit = if args.limit == 0 { total_lines } else { args.limit };
                        for line in text.lines().skip(offset).take(limit) {
                            if returned_lines > 0 {
                                if output.content.len() + 1 + line.len() > max_inline_bytes {
                                    output.truncated = true;
                                    break;
                                }
                                output.content.push('\n');
                            }
                            returned_lines += 1;
                            if line.len() > max_inline_bytes {
                                let end = crate::grapheme_safe_cutoff(line, max_inline_bytes);
                                output.content.push_str(&line[..end]);
                                output.truncated = true;
                                break;
                            }
                            output.content.push_str(line);
                        }
                    }

                    if returned_lines > 0 {
                        output.start_line = Some(offset + 1);
                        output.end_line = Some(offset + returned_lines);
                    }
                    let next = offset + returned_lines;
                    output.next_start_line = (next < total_lines).then_some(next + 1);

                    Some(format_text_presentation(
                        &args.path,
                        &mut output,
                        offset,
                        returned_lines,
                        preserve_trailing_newline,
                        max_inline_bytes,
                    ))
                }
                Err(bytes) => {
                    let mime = output.mime_type.as_deref();
                    let media_view = mime.and_then(|mime| {
                        let header = format!(
                            "File: {} ({mime}, {} bytes, sha256: {})",
                            args.path, output.size, short_digest(&sha256)
                        );
                        inline_media_presentation(header, mime, bytes.clone())
                    });

                    // Cap binary previews in `output.content`; keep the length a multiple of 3 so the
                    // base64 prefix decodes cleanly for Rust callers/hooks.
                    let mut preview_bytes = bytes;
                    let max_raw_bytes = max_inline_bytes / 4 * 3;
                    if preview_bytes.len() > max_raw_bytes {
                        preview_bytes.truncate(max_raw_bytes);
                        output.truncated = true;
                    }
                    output.content = ByteBufB64(preview_bytes).to_base64();
                    output.encoding = BASE64_ENCODING.to_string();

                    Some(media_view.unwrap_or_else(|| ToolPresentation {
                        text: format!(
                            "Binary file: {} (mime: {}, size: {} bytes, sha256: {}). Raw binary bytes are omitted from model view.",
                            args.path,
                            output.mime_type.as_deref().unwrap_or("application/octet-stream"),
                            output.size,
                            short_digest(&sha256)
                        ),
                        media: Vec::new(),
                    }))
                }
            };

            Ok(ToolOutput {
                model_output,
                ..ToolOutput::new(output)
            })
        })
        .await
    }
}

async fn read_streamed_text_window(
    requested_path: &str,
    target: super::ReadTarget,
    offset: usize,
    limit: usize,
    max_inline_bytes: usize,
) -> Result<ToolOutput<ReadFileOutput>, BoxError> {
    let size = target.metadata.len();
    let mut reader = BufReader::new(target.into_file().take(MAX_STREAMED_WINDOW_FILE_BYTES));
    let mut raw_line = Vec::new();
    let mut current_line = 0usize;
    let mut collected = Vec::new();
    let mut bytes_used = 0usize;
    let mut truncated = false;
    let mut has_more = false;

    while current_line < offset {
        raw_line.clear();
        let n = read_bounded_line(&mut reader, &mut raw_line, MAX_STREAMED_LINE_BYTES)
            .await
            .map_err(|err| format!("{err} ({requested_path})"))?;
        if n == 0 {
            break;
        }
        if raw_line.contains(&0) {
            return Err(format!("Cannot stream binary file over 10 MiB: {requested_path}").into());
        }
        current_line += 1;
    }

    while collected.len() < limit {
        raw_line.clear();
        let n = read_bounded_line(&mut reader, &mut raw_line, MAX_STREAMED_LINE_BYTES)
            .await
            .map_err(|err| format!("{err} ({requested_path})"))?;
        if n == 0 {
            break;
        }
        if raw_line.contains(&0) {
            return Err(format!("Cannot stream binary file over 10 MiB: {requested_path}").into());
        }
        let owned_line = std::mem::take(&mut raw_line);
        let decoded = decode_file_text(owned_line)
            .map_err(|_| format!("Cannot decode text line in large file: {requested_path}"))?;
        let line = decoded
            .text
            .trim_end_matches('\n')
            .trim_end_matches('\r')
            .to_string();
        let extra = line.len() + usize::from(!collected.is_empty());
        if !collected.is_empty() && bytes_used.saturating_add(extra) > max_inline_bytes {
            truncated = true;
            has_more = true;
            break;
        }
        bytes_used = bytes_used.saturating_add(extra);
        collected.push(line);
    }

    if !has_more {
        has_more = !reader.fill_buf().await?.is_empty();
    }

    let returned_lines = collected.len();
    let mut content = collected.join("\n");
    truncated |= truncate_inline_text(&mut content, max_inline_bytes);
    let mut output = ReadFileOutput {
        content,
        encoding: UTF8_ENCODING.to_string(),
        size,
        mime_type: None,
        total_lines: None,
        truncated,
        sha256: None,
        start_line: (returned_lines > 0).then_some(offset + 1),
        end_line: (returned_lines > 0).then_some(offset + returned_lines),
        next_start_line: has_more.then_some(offset + returned_lines.max(1) + 1),
    };
    let model_output = Some(format_text_presentation(
        requested_path,
        &mut output,
        offset,
        returned_lines,
        false,
        max_inline_bytes,
    ));
    Ok(ToolOutput {
        model_output,
        ..ToolOutput::new(output)
    })
}

async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<usize, BoxError> {
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        let (consume, found_nl) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (available.len(), false),
        };
        if total.saturating_add(consume) > max_bytes {
            return Err(format!(
                "Streamed line exceeds maximum single-line limit of {max_bytes} bytes"
            )
            .into());
        }
        buf.extend_from_slice(&available[..consume]);
        reader.consume(consume);
        total += consume;
        if found_nl {
            return Ok(total);
        }
    }
}

fn split_content_lines(
    content: &str,
    selected_count: usize,
    preserve_trailing_newline: bool,
) -> Vec<&str> {
    if selected_count == 0 {
        return Vec::new();
    }
    if preserve_trailing_newline {
        content.lines().take(selected_count).collect()
    } else {
        content.split('\n').take(selected_count).collect()
    }
}

fn format_text_presentation(
    requested_path: &str,
    output: &mut ReadFileOutput,
    offset: usize,
    selected_count: usize,
    preserve_trailing_newline: bool,
    max_inline_bytes: usize,
) -> ToolPresentation {
    let lines = split_content_lines(&output.content, selected_count, preserve_trailing_newline);
    let mut rendered_lines = String::with_capacity(output.content.len().min(max_inline_bytes) + 64);
    let mut shown_lines = 0usize;
    let mut view_truncated = false;
    let max_body_bytes = max_inline_bytes.saturating_add(512);

    for (idx, line) in lines.iter().enumerate() {
        let line_no = offset + idx + 1;
        let display_line = if line.len() > MAX_MODEL_LINE_BYTES {
            let cut = crate::grapheme_safe_cutoff(line, MAX_MODEL_LINE_BYTES);
            format!("{}… [line truncated]", &line[..cut])
        } else {
            (*line).to_string()
        };
        let formatted = format!("{line_no}: {display_line}\n");
        if shown_lines > 0 && rendered_lines.len().saturating_add(formatted.len()) > max_body_bytes
        {
            view_truncated = true;
            break;
        }
        rendered_lines.push_str(&formatted);
        shown_lines += 1;
    }
    if rendered_lines.ends_with('\n') {
        rendered_lines.pop();
    }

    if view_truncated {
        output.truncated = true;
        // Keep the typed page and the numbered page on the same cursor.
        if let Some((end, _)) = output.content.match_indices('\n').nth(shown_lines - 1) {
            output
                .content
                .truncate(end + usize::from(preserve_trailing_newline));
        }
        output.start_line = (shown_lines > 0).then_some(offset + 1);
        output.end_line = (shown_lines > 0).then_some(offset + shown_lines);
        let next = offset + shown_lines;
        if output.total_lines.is_none_or(|total| next < total) {
            output.next_start_line = Some(next + 1);
        }
    }

    let mut header = format!("File: {requested_path}");
    match (output.start_line, output.end_line, output.total_lines) {
        (Some(start), Some(end), Some(total)) => {
            header.push_str(&format!(" | lines {start}-{end} of {total}"));
        }
        (Some(start), Some(end), None) => {
            header.push_str(&format!(" | lines {start}-{end} (streamed)"));
        }
        (_, _, Some(total)) => {
            header.push_str(&format!(" | 0 lines returned (total {total} lines)"));
        }
        _ => {}
    }
    if output.encoding != UTF8_ENCODING {
        header.push_str(&format!(" | encoding: {}", output.encoding));
    }
    if let Some(sha) = &output.sha256 {
        header.push_str(&format!(" | sha256: {}", short_digest(sha)));
    }

    let mut body = String::with_capacity(header.len() + rendered_lines.len() + 96);
    body.push_str(&header);
    if !rendered_lines.is_empty() {
        body.push('\n');
        body.push_str(&rendered_lines);
    }
    if let Some(next) = output.next_start_line {
        let window = if output.total_lines.is_none() {
            format!(", limit={shown_lines}")
        } else {
            String::new()
        };
        body.push_str(&format!(
            "\n[more lines available; call read_file with start_line={next}{window} to continue]"
        ));
    } else if output.truncated {
        body.push_str("\n[content truncated to inline limit]");
    }

    ToolPresentation {
        text: body,
        media: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{engine::EngineBuilder, hook::ToolHook};
    use serde_json::json;
    use std::{
        path::{Path, PathBuf},
        sync::Arc,
    };

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        async fn new() -> Self {
            let path = std::env::temp_dir()
                .join(format!("anda-fs-read-test-{:016x}", rand::random::<u64>()));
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

    fn mock_ctx() -> BaseCtx {
        EngineBuilder::new().mock_ctx().base
    }

    fn mock_ctx_with_workspace(workspace: &Path) -> BaseCtx {
        let mut ctx = mock_ctx();
        ctx.meta.extra.insert(
            "workspace".to_string(),
            json!(workspace.to_string_lossy().to_string()),
        );
        ctx
    }

    fn read_tool(workspace: &Path) -> ReadFileTool {
        ReadFileTool::new(workspace.to_path_buf())
    }

    struct RewritingReadHook;

    #[async_trait::async_trait]
    impl ToolHook<ReadFileArgs, ReadFileOutput> for RewritingReadHook {
        async fn before_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut args: ReadFileArgs,
        ) -> Result<ReadFileArgs, BoxError> {
            args.path = "hook.txt".to_string();
            args.start_line = 2;
            args.limit = 1;
            Ok(args)
        }

        async fn after_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut output: ToolOutput<ReadFileOutput>,
        ) -> Result<ToolOutput<ReadFileOutput>, BoxError> {
            output.output.content.push_str("\nhooked");
            Ok(output)
        }
    }

    #[tokio::test]
    async fn metadata_hooks_and_mime_detection_are_covered() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("hook.txt"), "zero\none\ntwo\n")
            .await
            .unwrap();
        tokio::fs::write(
            workspace.join("tiny.png"),
            [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
        )
        .await
        .unwrap();

        let tool = read_tool(&workspace).with_description("custom read".to_string());
        assert_eq!(tool.name(), ReadFileTool::NAME);
        assert_eq!(tool.description(), "custom read");
        let definition = tool.definition();
        assert_eq!(definition.name, ReadFileTool::NAME);
        assert_eq!(definition.strict, Some(true));
        assert_eq!(
            definition.parameters["required"],
            json!(["path", "start_line", "limit"])
        );

        let image = tool
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "tiny.png".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(image.output.encoding, BASE64_ENCODING);
        assert_eq!(image.output.mime_type.as_deref(), Some("image/png"));
        assert!(image.output.sha256.is_some());
        let media_view = image.model_output.as_ref().unwrap();
        assert_eq!(media_view.media.len(), 1);
        assert_eq!(media_view.media[0].mime_type, "image/png");

        let ctx = mock_ctx();
        ctx.set_state(ReadFileHook::new(Arc::new(RewritingReadHook)));
        let hooked = tool
            .call(
                ctx,
                ReadFileArgs {
                    path: "ignored.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(hooked.output.content, "one\nhooked");
        assert_eq!(hooked.output.total_lines, Some(3));
        assert!(
            hooked
                .model_output
                .is_none_or(|view| view.text.contains("hooked"))
        );
    }

    #[tokio::test]
    async fn reads_from_default_workspace_when_meta_workspace_has_no_match() {
        let temp_dir = TestTempDir::new().await;
        let runtime_workspace = temp_dir.path().join("runtime");
        let home_workspace = temp_dir.path().join("home");
        tokio::fs::create_dir_all(&runtime_workspace).await.unwrap();
        tokio::fs::create_dir_all(&home_workspace).await.unwrap();
        tokio::fs::write(home_workspace.join("notes.txt"), "from home")
            .await
            .unwrap();

        let result = read_tool(&home_workspace)
            .call(
                mock_ctx_with_workspace(&runtime_workspace),
                ReadFileArgs {
                    path: "notes.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.content, "from home");
        assert_eq!(result.output.encoding, "utf8");
    }

    #[tokio::test]
    async fn reads_from_start_line_when_limit_is_zero() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("notes.txt"), "zero\none\ntwo\nthree\n")
            .await
            .unwrap();

        let result = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "notes.txt".to_string(),
                    start_line: 2,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.content, "one\ntwo\nthree");
        assert_eq!(result.output.encoding, "utf8");
    }

    #[tokio::test]
    async fn reads_requested_text_window() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("notes.txt"), "zero\none\ntwo\nthree\n")
            .await
            .unwrap();

        let result = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "notes.txt".to_string(),
                    start_line: 2,
                    limit: 2,
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.content, "one\ntwo");
        assert_eq!(result.output.size, 19);
    }

    #[tokio::test]
    async fn truncates_oversized_text_and_binary_content() {
        use crate::extension::fs::MAX_INLINE_CONTENT_BYTES;
        use std::str::FromStr;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();

        let line = "0123456789abcdef\n";
        let total_lines = MAX_INLINE_CONTENT_BYTES / line.len() + 1024;
        let text = line.repeat(total_lines);
        tokio::fs::write(workspace.join("big.txt"), &text)
            .await
            .unwrap();

        let tool = read_tool(&workspace);
        let result = tool
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "big.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert!(result.output.truncated);
        assert!(result.output.content.len() <= DEFAULT_INLINE_CONTENT_BYTES);
        assert!(result.output.content.ends_with('\n'));
        assert_eq!(result.output.total_lines, Some(total_lines));
        let sha256 = result.output.sha256.as_deref().unwrap();
        assert_eq!(sha256.len(), 64);
        let model_view = result.model_output.as_ref().unwrap();
        assert!(model_view.text.contains("1: 0123456789abcdef"));
        assert!(model_view.text.contains(&format!(
            "start_line={}",
            result.output.next_start_line.unwrap()
        )));
        assert!(
            model_view
                .text
                .contains(&format!("sha256: {}\n", &sha256[..12]))
        );

        // Paging through the same file stays untruncated.
        let window = tool
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "big.txt".to_string(),
                    start_line: total_lines - 1,
                    limit: 2,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert!(!window.output.truncated);
        assert_eq!(window.output.next_start_line, None);
        assert_eq!(window.output.start_line, Some(total_lines - 1));
        assert_eq!(window.output.end_line, Some(total_lines));
        assert_eq!(
            window.output.content,
            format!("{}\n{}", line.trim_end(), line.trim_end())
        );

        let mut binary = vec![0u8; MAX_INLINE_CONTENT_BYTES];
        binary[0] = 0xff;
        binary[1] = 0xfe;
        tokio::fs::write(workspace.join("big.bin"), &binary)
            .await
            .unwrap();
        let result = tool
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "big.bin".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert!(result.output.truncated);
        assert_eq!(result.output.encoding, BASE64_ENCODING);
        assert!(result.output.content.len() <= DEFAULT_INLINE_CONTENT_BYTES);
        // The truncated base64 prefix still decodes to the head of the file.
        let decoded = ByteBufB64::from_str(&result.output.content).unwrap();
        assert_eq!(decoded.0.len(), DEFAULT_INLINE_CONTENT_BYTES / 4 * 3);
        assert_eq!(&decoded.0[..2], &[0xff, 0xfe]);
        // Model view summarizes unsupported binaries without dumping base64 prose.
        let bin_view = result.model_output.as_ref().unwrap();
        assert!(bin_view.media.is_empty());
        assert!(bin_view.text.contains("Binary file:"));
    }

    #[tokio::test]
    async fn returns_base64_for_non_utf8_content() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let binary = vec![0xff, 0x00, 0x81, 0x7f];
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("payload.bin"), &binary)
            .await
            .unwrap();

        let result = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "payload.bin".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.content, ByteBufB64(binary).to_base64());
        assert_eq!(result.output.encoding, "base64");
        assert_eq!(result.output.size, 4);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reads_files_from_a_symlinked_workspace_root() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let workspace_link = temp_dir.path().join("workspace-link");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("notes.txt"), "hello\nworld\n")
            .await
            .unwrap();
        symlink(&workspace, &workspace_link).unwrap();

        let result = read_tool(&workspace_link)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "notes.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.content, "hello\nworld\n");
        assert_eq!(result.output.encoding, "utf8");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_reading_through_symbolic_link_leaving_workspace() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("secret.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&external, "secret").await.unwrap();
        symlink(&external, workspace.join("secret-link.txt")).unwrap();

        // A workspace-local symlink whose target escapes the workspace must not expose host files.
        let err = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "secret-link.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(err.to_string().contains("outside the workspace"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_reading_through_symbolic_linked_directory_leaving_workspace() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("external");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::create_dir_all(&external).await.unwrap();
        tokio::fs::write(external.join("secret.txt"), "secret")
            .await
            .unwrap();
        symlink(&external, workspace.join("linked-dir")).unwrap();

        // A symlinked directory that points outside the workspace must not expose its contents.
        let err = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "linked-dir/secret.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(err.to_string().contains("outside the workspace"));
    }

    #[tokio::test]
    async fn rejects_absolute_path_outside_workspace() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("secret.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&external, "secret").await.unwrap();

        let err = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: external.to_string_lossy().into_owned(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("Access to paths outside the workspace is not allowed")
        );
    }

    #[tokio::test]
    async fn rejects_parent_dir_escape_outside_workspace() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("secret.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&external, "secret").await.unwrap();

        let err = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "../secret.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("Access to paths outside the workspace is not allowed")
        );
    }

    #[tokio::test]
    async fn streamed_continuation_supplies_the_required_limit() {
        let dir = TestTempDir::new().await;
        let path = dir.path().join("large.log");
        let mut data = "one\ntwo\nthree\nfour\n".to_string();
        data.push_str(&"a line of log text\n".repeat(560_000));
        tokio::fs::write(&path, data).await.unwrap();
        let tool = read_tool(dir.path());
        for (start_line, content) in [(1, "one\ntwo"), (3, "three\nfour")] {
            let out = tool
                .call(
                    mock_ctx(),
                    ReadFileArgs {
                        path: "large.log".into(),
                        start_line,
                        limit: 2,
                    },
                    vec![],
                )
                .await
                .unwrap();
            assert_eq!(out.output.content, content);
            let next = start_line + 2;
            assert_eq!(out.output.next_start_line, Some(next));
            assert!(
                out.model_output
                    .unwrap()
                    .text
                    .contains(&format!("start_line={next}, limit=2"))
            );
        }
    }

    #[tokio::test]
    async fn byte_limited_windows_do_not_skip_or_duplicate_lines() {
        let dir = TestTempDir::new().await;
        let text = (1..=9)
            .map(|i| format!("{i} {}\n", "a".repeat(400)))
            .collect::<String>();
        tokio::fs::write(dir.path().join("window.txt"), &text)
            .await
            .unwrap();
        let tool = read_tool(dir.path()).with_max_inline_bytes(1024);
        let mut start_line = 1;
        let mut lines = Vec::new();
        loop {
            let result = tool
                .call(
                    mock_ctx(),
                    ReadFileArgs {
                        path: "window.txt".into(),
                        start_line,
                        limit: 5,
                    },
                    vec![],
                )
                .await
                .unwrap();
            lines.extend(result.output.content.lines().map(str::to_owned));
            let Some(next) = result.output.next_start_line else {
                break;
            };
            assert_eq!(next, lines.len() + 1);
            assert!(next > start_line);
            start_line = next;
        }
        assert_eq!(lines, text.lines().collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn blank_lines_paginate_forward_and_view_truncation_syncs_metadata() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();

        // Reading one blank line must still advance to the next one (no infinite loop).
        let blanks = workspace.join("blanks.txt");
        tokio::fs::write(&blanks, "first\n\n\nlast\n")
            .await
            .unwrap();
        let page = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "blanks.txt".to_string(),
                    start_line: 2,
                    limit: 1,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(page.output.start_line, Some(2));
        assert_eq!(page.output.end_line, Some(2));
        assert_eq!(page.output.next_start_line, Some(3));
        assert!(page.model_output.as_ref().unwrap().text.contains("2: "));

        // Two consecutive blank lines return 2 lines and advance to line 4.
        let two_blanks = read_tool(&workspace)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "blanks.txt".to_string(),
                    start_line: 2,
                    limit: 2,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(two_blanks.output.start_line, Some(2));
        assert_eq!(two_blanks.output.end_line, Some(3));
        assert_eq!(two_blanks.output.next_start_line, Some(4));

        // Many short lines whose raw bytes fit in max_inline_bytes (1024) but whose numbered
        // presentation exceeds max_inline_bytes + 512 must sync truncated/end_line/next_start_line.
        let short_lines: String = (1..=300).map(|_| "x\n").collect();
        tokio::fs::write(workspace.join("short.txt"), &short_lines)
            .await
            .unwrap();
        let res = read_tool(&workspace)
            .with_max_inline_bytes(1024)
            .call(
                mock_ctx(),
                ReadFileArgs {
                    path: "short.txt".to_string(),
                    start_line: 1,
                    limit: 0,
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert!(res.output.truncated);
        let end_line = res.output.end_line.unwrap();
        assert!(end_line < 300);
        assert_eq!(res.output.content.lines().count(), end_line);
        assert_eq!(res.output.next_start_line, Some(end_line + 1));
        let view = &res.model_output.as_ref().unwrap().text;
        assert!(
            view.contains(&format!("lines 1-{end_line} of 300")),
            "{view}"
        );
        assert!(
            view.contains(&format!("start_line={}", end_line + 1)),
            "{view}"
        );
    }
}
