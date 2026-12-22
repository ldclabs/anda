//! Text replacement tool for files inside configured workspaces.
//!
//! Edits are applied atomically after validating that the target file is regular
//! and stays within the filesystem tool size limit.

use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, StateFeatures, Tool, ToolEffect, ToolGroupInfo,
    ToolOutput, ToolPresentation,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

use super::{
    FileTextEncodeError, MAX_FILE_SIZE_BYTES, WorkspaceScope, compact_unified_diff,
    decode_file_text, digest_matches, encode_file_text, format_workspaces, normalize_workspaces,
    short_digest,
};
use crate::{
    context::BaseCtx,
    extension::{deserialize_null_default, presented_call, shell::preview_output, tool_definition},
    hook::DynToolHook,
};

const MAX_EDIT_DIFF_BYTES: usize = 8 * 1024;

/// Arguments for filesystem edit operations.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct EditFileArgs {
    /// Path to the text file. Relative paths resolve from the configured workspaces in priority order; absolute paths must be inside one configured workspace.
    pub path: String,
    /// Exact text to replace, without the line-number prefixes `read_file` shows. Must match exactly one place unless `replace_all` is true.
    pub old_string: String,
    /// Text to put in its place.
    pub new_string: String,
    /// Replace every non-overlapping occurrence (default: false, which rejects an ambiguous match).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub replace_all: bool,
    /// File version from `read_file` (`sha256`, or at least its first 12 hex digits). The edit is refused if the file has changed since.
    #[serde(default)]
    pub expected_sha256: Option<String>,
}

/// Normalized result returned by a filesystem edit operation.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct EditFileOutput {
    /// Number of non-overlapping replacements applied to the file.
    pub replacements: usize,
    /// Number of matches of the old string found in the file.
    pub total_matches: usize,
    /// Number of bytes in the resulting text file.
    pub size: u64,
    /// SHA-256 hex digest of the file bytes after the operation (or current bytes on failure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Compact unified diff of the applied change, omitted when unchanged or failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    /// Diagnostic explanation when the edit was rejected without modifying the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Typed hook for edit-file tool calls.
pub type EditFileHook = DynToolHook<EditFileArgs, EditFileOutput>;

/// Tool implementation for atomic string replacement in text files.
#[derive(Clone)]
pub struct EditFileTool {
    workspaces: Vec<PathBuf>,
    description: String,
}

impl EditFileTool {
    /// Tool name used for registration and function definition.
    pub const NAME: &'static str = "edit_file";

    /// Create a new `EditFileTool` with the default workspace directory.
    /// A call may narrow the workspace by including `workspace` or `workspaces` in the tool
    /// call's context meta extra. Request metadata is caller-controlled, so a requested
    /// directory is honored only when it resolves inside a configured workspace.
    pub fn new(workspace: PathBuf) -> Self {
        Self::with_workspaces([workspace])
    }

    /// Create a new `EditFileTool` with the default workspace directories.
    /// A requested workspace that resolves inside one of these takes precedence at call
    /// time; one that does not is ignored, so these bound everything the tool can reach.
    pub fn with_workspaces<I>(workspaces: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        let workspaces = normalize_workspaces(workspaces);
        let description = format!(
            "Replace exact text in one text file in the workspace directories ({}). `old_string` is matched literally, whitespace included, and must match exactly one place: copy enough surrounding lines to make it unique, or set `replace_all=true`. An edit that does not apply leaves the file unchanged and says which lines matched or came closest. The file keeps its CRLF or LF line endings. Returns a diff and the new `sha256`.",
            format_workspaces(&workspaces)
        );
        Self {
            workspaces,
            description,
        }
    }

    /// Overrides the function description exposed to the model.
    pub fn with_description(mut self, description: String) -> Self {
        self.description = description;
        self
    }
}

impl Tool<BaseCtx> for EditFileTool {
    type Args = EditFileArgs;
    type Output = EditFileOutput;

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
        ToolEffect::Mutating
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

            if args.old_string.is_empty() {
                return Err(format!(
                    "Old string must not be empty (workspace: {}, path: {})",
                    scope.display(),
                    args.path
                )
                .into());
            }

            let resolved = super::resolve_write_path_in_workspaces(scope.roots(), &args.path).await?;
            let _guards = super::locks::lock_paths([resolved.path.as_path()], &ctx.cancellation_token()).await?;
            let mut target = scope.open_edit(&args.path).await?;
            let workspace_display = target.workspace.display().to_string();
            let resolved_path = target.path.clone();

            let data = target.read_bytes().await?;
            let original_size = data.len() as u64;
            let original_sha256 = hex::encode(Sha256::digest(&data));
            if let Some(expected) = args
                .expected_sha256
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && !digest_matches(expected, &original_sha256)?
            {
                let error = format!(
                    "Stale file version for {}: expected sha256 {expected}, actual {}. Re-read the file before editing.",
                    args.path,
                    short_digest(&original_sha256)
                );
                return Ok(ToolOutput {
                    is_error: Some(true),
                    model_output: Some(ToolPresentation {
                        text: error.clone(),
                        media: Vec::new(),
                    }),
                    ..ToolOutput::new(EditFileOutput {
                        replacements: 0,
                        total_matches: 0,
                        size: original_size,
                        sha256: Some(original_sha256),
                        diff: None,
                        error: Some(error),
                    })
                });
            }

            let decoded = decode_file_text(data).map_err(|_| {
                format!(
                    "Editing binary or unsupported-encoding files is not supported (workspace: {}, requested_path: {}, resolved_path: {})",
                    workspace_display,
                    args.path,
                    resolved_path.display()
                )
            })?;
            let encoding = decoded.encoding;
            let text = decoded.text;
            let mut args = args;
            adopt_line_endings(&text, &mut args);
            let total_matches = text.matches(&args.old_string).count();

            if total_matches == 0 {
                let error = build_no_match_diagnostic(&args.path, &text, &args.old_string);
                return Ok(ToolOutput {
                    is_error: Some(true),
                    model_output: Some(ToolPresentation {
                        text: error.clone(),
                        media: Vec::new(),
                    }),
                    ..ToolOutput::new(EditFileOutput {
                        replacements: 0,
                        total_matches: 0,
                        size: original_size,
                        sha256: Some(original_sha256),
                        diff: None,
                        error: Some(error),
                    })
                });
            }

            if args.old_string == args.new_string {
                let error = format!(
                    "old_string and new_string are identical in {}; no changes applied.",
                    args.path
                );
                return Ok(ToolOutput {
                    is_error: Some(true),
                    model_output: Some(ToolPresentation {
                        text: error.clone(),
                        media: Vec::new(),
                    }),
                    ..ToolOutput::new(EditFileOutput {
                        replacements: 0,
                        total_matches,
                        size: original_size,
                        sha256: Some(original_sha256),
                        diff: None,
                        error: Some(error),
                    })
                });
            }

            if !args.replace_all && total_matches > 1 {
                let lines = text
                    .match_indices(&args.old_string)
                    .take(20)
                    .map(|(offset, _)| (text[..offset].bytes().filter(|&b| b == b'\n').count() + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let suffix = if total_matches > 20 { ", ..." } else { "" };
                let error = format!(
                    "old_string matched {total_matches} times in {} (lines {lines}{suffix}); provide more surrounding context to match uniquely, or set replace_all=true to replace all occurrences.",
                    args.path
                );
                return Ok(ToolOutput {
                    is_error: Some(true),
                    model_output: Some(ToolPresentation {
                        text: error.clone(),
                        media: Vec::new(),
                    }),
                    ..ToolOutput::new(EditFileOutput {
                        replacements: 0,
                        total_matches,
                        size: original_size,
                        sha256: Some(original_sha256),
                        diff: None,
                        error: Some(error),
                    })
                });
            }

            let replacements = total_matches;

            // `old_string` and `new_string` are model-supplied, so the
            // replacement can expand the file without bound: 10 MiB of single-byte matches
            // against an 8 KiB replacement is ~85 GiB, and an allocation failure aborts the
            // whole process rather than failing this one call. The input cap bounds the
            // input, so bound the output the same way and reject before allocating.
            let projected_len = text
                .len()
                .saturating_sub(replacements.saturating_mul(args.old_string.len()))
                .saturating_add(replacements.saturating_mul(args.new_string.len()));
            if projected_len as u64 > MAX_FILE_SIZE_BYTES {
                return Err(format!(
                    "Edit result exceeds the maximum file size (workspace: {}, requested_path: {}, resolved_path: {}, projected_size: {projected_len}, max_size: {MAX_FILE_SIZE_BYTES}, replacements: {replacements})",
                    workspace_display,
                    args.path,
                    resolved_path.display(),
                )
                .into());
            }

            let updated = text.replace(&args.old_string, &args.new_string);
            let updated_bytes = encode_file_text(&updated, &encoding).map_err(|err| match err {
                FileTextEncodeError::UnsupportedEncoding => format!(
                    "Unsupported text encoding while editing file (workspace: {}, requested_path: {}, resolved_path: {}, encoding: {})",
                    workspace_display,
                    args.path,
                    resolved_path.display(),
                    encoding
                ),
                FileTextEncodeError::UnmappableCharacters => format!(
                    "Failed to encode edited file (workspace: {}, requested_path: {}, resolved_path: {}, encoding: {}): {err}",
                    workspace_display,
                    args.path,
                    resolved_path.display(),
                    encoding
                ),
            })?;
            let size = updated_bytes.len() as u64;
            let new_sha256 = hex::encode(Sha256::digest(&updated_bytes));
            target.write_atomic(&updated_bytes).await?;

            let raw_diff = compact_unified_diff(&args.path, None, &text, &updated, 2);
            let diff_preview = preview_output(&raw_diff, MAX_EDIT_DIFF_BYTES).text;
            let model_text = format!(
                "Edited {} ({replacements} match(es) replaced, {size} bytes, sha256: {})\n{diff_preview}",
                args.path,
                short_digest(&new_sha256)
            );
            let output = EditFileOutput {
                replacements,
                total_matches,
                size,
                sha256: Some(new_sha256),
                diff: Some(diff_preview),
                error: None,
            };

            Ok(ToolOutput {
                model_output: Some(ToolPresentation {
                    text: model_text,
                    media: Vec::new(),
                }),
                ..ToolOutput::new(output)
            })
        })
        .await
    }
}

/// Writes the edit in the file's own line endings.
///
/// `read_file` shows lines without their terminators, so the caller cannot know that a
/// file uses CRLF. A file that mixes both endings is still matched literally.
fn adopt_line_endings(text: &str, args: &mut EditFileArgs) {
    let convert = |value: &mut String, crlf: bool| {
        if value.contains('\n') {
            *value = value.replace("\r\n", "\n");
            if crlf {
                *value = value.replace('\n', "\r\n");
            }
        }
    };
    let total = text.matches('\n').count();
    let crlf = text.matches("\r\n").count();
    if total > 0 && crlf == total {
        convert(&mut args.old_string, true);
        convert(&mut args.new_string, true);
    } else if crlf == 0 && (total > 0 || args.old_string.contains("\r\n")) {
        convert(&mut args.old_string, false);
        convert(&mut args.new_string, false);
    }
}

fn build_no_match_diagnostic(path: &str, text: &str, old_string: &str) -> String {
    let mut msg = format!("old_string was not found in {path}; file was left unchanged.");

    // Check line-ending mismatch (CRLF vs LF).
    let norm_text = text.replace("\r\n", "\n");
    let norm_old = old_string.replace("\r\n", "\n");
    if norm_text.contains(&norm_old) {
        msg.push_str(" Hint: the file mixes CRLF and LF line endings, and the text matches apart from them; edit fewer lines at a time.");
        return msg;
    }

    // Check trimmed first non-empty line for indentation / whitespace differences.
    if let Some(needle) = old_string
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
    {
        let mut near_lines = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            if line.trim() == needle || (needle.len() >= 6 && line.contains(needle)) {
                let preview = if line.len() > 120 {
                    let cut = crate::grapheme_safe_cutoff(line, 120);
                    format!("{}…", &line[..cut])
                } else {
                    line.to_string()
                };
                near_lines.push(format!("  L{}: {}", idx + 1, preview));
                if near_lines.len() >= 3 {
                    break;
                }
            }
        }
        if !near_lines.is_empty() {
            msg.push_str("\nClosest matching line(s) in file:\n");
            msg.push_str(&near_lines.join("\n"));
        }
    }

    msg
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
                .join(format!("anda-fs-edit-test-{:016x}", rand::random::<u64>()));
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

    fn edit_tool(workspace: &Path) -> EditFileTool {
        EditFileTool::new(workspace.to_path_buf())
    }

    struct RewritingEditHook;

    #[async_trait::async_trait]
    impl ToolHook<EditFileArgs, EditFileOutput> for RewritingEditHook {
        async fn before_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut args: EditFileArgs,
        ) -> Result<EditFileArgs, BoxError> {
            args.path = "notes.txt".to_string();
            args.old_string = "alpha".to_string();
            args.new_string = "beta".to_string();
            args.replace_all = true;
            Ok(args)
        }

        async fn after_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut output: ToolOutput<EditFileOutput>,
        ) -> Result<ToolOutput<EditFileOutput>, BoxError> {
            output.output.replacements += 10;
            Ok(output)
        }
    }

    #[tokio::test]
    async fn metadata_hooks_missing_files_and_same_string_branch_are_covered() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("notes.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "alpha alpha").await.unwrap();

        let tool = edit_tool(&workspace).with_description("custom edit".to_string());
        assert_eq!(tool.name(), EditFileTool::NAME);
        assert_eq!(tool.description(), "custom edit");
        let definition = tool.definition();
        assert_eq!(definition.name, EditFileTool::NAME);
        assert_eq!(definition.strict, Some(true));
        assert_eq!(
            definition.parameters["required"],
            json!([
                "path",
                "old_string",
                "new_string",
                "replace_all",
                "expected_sha256"
            ])
        );

        let unchanged = tool
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "alpha".to_string(),
                    new_string: "alpha".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(unchanged.is_error, Some(true));
        assert_eq!(unchanged.output.replacements, 0);
        assert_eq!(unchanged.output.total_matches, 2);
        assert!(
            unchanged
                .output
                .error
                .as_deref()
                .unwrap()
                .contains("identical")
        );
        assert_eq!(
            tokio::fs::read_to_string(&target).await.unwrap(),
            "alpha alpha"
        );

        let missing = tool
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "missing.txt".to_string(),
                    old_string: "alpha".to_string(),
                    new_string: "beta".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap_err();
        assert!(
            missing
                .to_string()
                .contains("Path does not point to an existing file")
        );

        let ctx = mock_ctx();
        ctx.set_state(EditFileHook::new(Arc::new(RewritingEditHook)));
        let hooked = tool
            .call(
                ctx,
                EditFileArgs {
                    path: "ignored.txt".to_string(),
                    old_string: "ignored".to_string(),
                    new_string: "ignored".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(hooked.output.replacements, 12);
        assert_eq!(hooked.output.total_matches, 2);
        assert_eq!(
            tokio::fs::read_to_string(&target).await.unwrap(),
            "beta beta"
        );
    }

    #[tokio::test]
    async fn edits_default_workspace_when_meta_workspace_has_no_match() {
        let temp_dir = TestTempDir::new().await;
        let runtime_workspace = temp_dir.path().join("runtime");
        let home_workspace = temp_dir.path().join("home");
        tokio::fs::create_dir_all(&runtime_workspace).await.unwrap();
        tokio::fs::create_dir_all(&home_workspace).await.unwrap();
        tokio::fs::write(home_workspace.join("notes.txt"), "alpha alpha")
            .await
            .unwrap();

        let result = edit_tool(&home_workspace)
            .call(
                mock_ctx_with_workspace(&runtime_workspace),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "alpha".to_string(),
                    new_string: "omega".to_string(),
                    replace_all: true,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.replacements, 2);
        let written = tokio::fs::read_to_string(home_workspace.join("notes.txt"))
            .await
            .unwrap();
        assert_eq!(written, "omega omega");
    }

    #[tokio::test]
    async fn replaces_all_occurrences_when_replace_all_is_true() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("notes.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "alpha beta alpha\nalpha")
            .await
            .unwrap();

        let result = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "alpha".to_string(),
                    new_string: "omega".to_string(),
                    replace_all: true,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.is_error, None);
        assert_eq!(result.output.replacements, 3);
        assert_eq!(result.output.total_matches, 3);
        assert_eq!(result.output.size, 22);
        assert!(result.output.sha256.is_some());
        assert!(
            result
                .output
                .diff
                .as_deref()
                .unwrap()
                .contains("-alpha beta alpha")
        );
        let written = tokio::fs::read_to_string(&target).await.unwrap();
        assert_eq!(written, "omega beta omega\nomega");
    }

    #[tokio::test]
    async fn rejects_ambiguous_multi_match_by_default_with_line_numbers() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("notes.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "alpha beta alpha\nalpha")
            .await
            .unwrap();

        let result = edit_tool(&workspace)
            .call_raw(
                mock_ctx(),
                serde_json::json!({
                    "path": "notes.txt",
                    "old_string": "alpha",
                    "new_string": "omega"
                }),
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.is_error, Some(true));
        assert_eq!(result.output["replacements"], 0);
        assert_eq!(result.output["total_matches"], 3);
        let err = result.output["error"].as_str().unwrap();
        assert!(err.contains("matched 3 times"));
        assert!(err.contains("lines 1, 1, 2"));
        let written = tokio::fs::read_to_string(&target).await.unwrap();
        assert_eq!(written, "alpha beta alpha\nalpha");
    }

    #[tokio::test]
    async fn a_version_can_be_named_by_the_prefix_read_file_shows() {
        let temp_dir = TestTempDir::new().await;
        let target = temp_dir.path().join("notes.txt");
        tokio::fs::write(&target, "alpha").await.unwrap();
        let digest = hex::encode(Sha256::digest("alpha"));
        let edit = |expected: &str| EditFileArgs {
            path: "notes.txt".to_string(),
            old_string: "alpha".to_string(),
            new_string: "beta".to_string(),
            expected_sha256: Some(expected.to_string()),
            ..Default::default()
        };
        let tool = edit_tool(temp_dir.path());

        // Eleven digits are refused as too short, which is not the same as a stale file.
        let err = tool
            .call(mock_ctx(), edit(&digest[..11]), Vec::new())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("at least 12"), "{err}");

        for wrong in ["0123456789ab", "not a digest", &format!("{digest}00")] {
            let stale = tool
                .call(mock_ctx(), edit(wrong), Vec::new())
                .await
                .unwrap();
            assert_eq!(stale.is_error, Some(true), "{wrong}");
            assert!(stale.output.error.unwrap().contains("Stale file version"));
        }
        assert_eq!(tokio::fs::read_to_string(&target).await.unwrap(), "alpha");

        let prefix = digest[..12].to_uppercase();
        let edited = tool
            .call(mock_ctx(), edit(&prefix), Vec::new())
            .await
            .unwrap();
        assert_eq!(edited.output.replacements, 1);
        assert_eq!(tokio::fs::read_to_string(&target).await.unwrap(), "beta");
    }

    #[tokio::test]
    async fn rejects_empty_old_string() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("notes.txt"), "hello")
            .await
            .unwrap();

        let err = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: String::new(),
                    new_string: "world".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(err.to_string().contains("Old string must not be empty"));
    }

    #[tokio::test]
    async fn flags_error_with_diagnostics_when_old_string_is_missing() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("notes.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "  hello world\nsecond line\n")
            .await
            .unwrap();

        let result = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "hello world".to_string(),
                    new_string: "goodbye".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.is_error, None);
        assert_eq!(result.output.replacements, 1);

        let missing = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "    second line".to_string(),
                    new_string: "third line".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(missing.is_error, Some(true));
        assert_eq!(missing.output.replacements, 0);
        assert_eq!(missing.output.total_matches, 0);
        let err = missing.output.error.as_deref().unwrap();
        assert!(err.contains("not found"));
        assert!(err.contains("L2: second line"));
    }

    #[tokio::test]
    async fn enforces_expected_sha256_precondition() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("notes.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "hello").await.unwrap();

        let stale = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "hello".to_string(),
                    new_string: "world".to_string(),
                    expected_sha256: Some("0".repeat(64)),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(stale.is_error, Some(true));
        assert!(
            stale
                .output
                .error
                .as_deref()
                .unwrap()
                .contains("Stale file version")
        );
        let actual_sha = stale.output.sha256.clone().unwrap();

        let ok = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "hello".to_string(),
                    new_string: "world".to_string(),
                    expected_sha256: Some(actual_sha),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(ok.is_error, None);
        assert_eq!(ok.output.replacements, 1);
    }

    #[tokio::test]
    async fn rejects_non_utf8_files() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("payload.bin"), [0x66, 0x00, 0x80, 0x6f])
            .await
            .unwrap();

        let err = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "payload.bin".to_string(),
                    old_string: "foo".to_string(),
                    new_string: "bar".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("Editing binary or unsupported-encoding files is not supported")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn preserves_permissions_when_replacing_existing_file() {
        use std::os::unix::fs::PermissionsExt;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("notes.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "before before").await.unwrap();
        tokio::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o640))
            .await
            .unwrap();

        let result = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "before".to_string(),
                    new_string: "after".to_string(),
                    replace_all: true,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.replacements, 2);
        assert_eq!(result.output.total_matches, 2);

        let mode = tokio::fs::metadata(&target)
            .await
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o640);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn edits_files_from_a_symlinked_workspace_root() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let workspace_link = temp_dir.path().join("workspace-link");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("notes.txt"), "hello hello")
            .await
            .unwrap();
        symlink(&workspace, &workspace_link).unwrap();

        let result = edit_tool(&workspace_link)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "notes.txt".to_string(),
                    old_string: "hello".to_string(),
                    new_string: "world".to_string(),
                    replace_all: true,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.replacements, 2);
        assert_eq!(result.output.total_matches, 2);
        let written = tokio::fs::read_to_string(workspace.join("notes.txt"))
            .await
            .unwrap();
        assert_eq!(written, "world world");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_editing_symbolic_link_target() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let target = workspace.join("real.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&target, "before").await.unwrap();
        symlink(&target, workspace.join("alias.txt")).unwrap();

        let err = edit_tool(&workspace)
            .call(
                mock_ctx(),
                EditFileArgs {
                    path: "alias.txt".to_string(),
                    old_string: "before".to_string(),
                    new_string: "after".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("Writing to symbolic links is not allowed")
        );
    }

    #[tokio::test]
    async fn multi_line_edits_keep_the_line_endings_of_the_file() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().to_path_buf();
        let file = workspace.join("a.txt");
        let edit = async |content: &str, old: &str, new: &str| {
            tokio::fs::write(&file, content).await.unwrap();
            let result = edit_tool(&workspace)
                .call(
                    mock_ctx(),
                    EditFileArgs {
                        path: "a.txt".into(),
                        old_string: old.into(),
                        new_string: new.into(),
                        ..Default::default()
                    },
                    Vec::new(),
                )
                .await;
            (result, tokio::fs::read_to_string(&file).await.unwrap())
        };

        let (_, text) = edit("a\r\nb\r\nc\r\n", "a\nb", "x\ny\nz").await;
        assert_eq!(text, "x\r\ny\r\nz\r\nc\r\n");
        // A one-line match still inserts lines with the right ending.
        let (_, text) = edit("a\r\nb\r\n", "b", "b\nc").await;
        assert_eq!(text, "a\r\nb\r\nc\r\n");
        let (_, text) = edit("a\nb\n", "a\r\nb", "x\r\ny").await;
        assert_eq!(text, "x\ny\n");
        let (_, text) = edit("a\nb\n", "b", "b\r\nc").await;
        assert_eq!(text, "a\nb\nc\n");
        // Mixed endings are ambiguous: nothing is rewritten and the reason is given.
        let mixed = "a\r\nb\nc\n";
        let (result, text) = edit(mixed, "a\nb", "x").await;
        assert_eq!(text, mixed);
        let result = result.unwrap();
        assert_eq!(result.is_error, Some(true));
        assert!(
            result
                .model_output
                .unwrap()
                .text
                .contains("mixes CRLF and LF")
        );
    }
}
