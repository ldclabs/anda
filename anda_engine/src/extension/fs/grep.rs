//! Workspace-scoped text content search (`grep`) tool.
//!
//! Searches regular text files inside configured workspaces using regex or
//! literal matching while honoring `.gitignore`, symlink containment, and
//! strict response byte budgets.

use anda_core::{
    BoxError, FunctionDefinition, Resource, StateFeatures, Tool, ToolGroupInfo, ToolOutput,
    ToolPresentation,
};
use regex::RegexBuilder;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::{
    WorkspaceScope, decode_file_text, format_workspaces, normalize_workspaces,
    walker::{
        collect_workspace_files, compile_relative_globs, load_gitignore_for_dir, matches_any_glob,
    },
};
use crate::{
    context::BaseCtx,
    extension::{deserialize_null_default, presented_call, tool_definition},
    hook::DynToolHook,
};

const DEFAULT_MATCH_LIMIT: usize = 50;
const MAX_MATCH_LIMIT: usize = 200;
const MAX_CONTEXT_LINES: usize = 5;
const MAX_GREP_SCANNED_ENTRIES: usize = 200_000;
const MAX_GREP_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_GREP_LINE_PREVIEW_BYTES: usize = 512;
const MAX_GREP_RESPONSE_BYTES: usize = 32 * 1024;

/// Arguments for workspace content search.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct SearchContentArgs {
    /// Regular expression (or literal text when `literal` is true) to search for in file contents.
    pub pattern: String,
    /// Optional relative or absolute file or directory inside the workspace to restrict the search.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional glob filter on workspace-relative file paths (for example `*.rs` or `src/**/*.{ts,tsx}`).
    #[serde(default)]
    pub glob: Option<String>,
    /// Treat `pattern` as a literal string rather than a regular expression (default: false).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub literal: bool,
    /// Perform case-insensitive matching (default: false).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub case_insensitive: bool,
    /// Number of surrounding context lines before and after each match (0-5, default: 0).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub context_lines: usize,
    /// Maximum number of matching lines to return (default: 50, capped at 200).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub limit: usize,
    /// Include files ignored by `.gitignore` and `.git` (default: false).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub include_ignored: bool,
}

/// A single content match with 1-based line number and optional surrounding context.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ContentMatch {
    /// Workspace-relative file path.
    pub path: String,
    /// One-based line number of the match.
    pub line: usize,
    /// Matched line content (clipped if excessively long).
    pub text: String,
    /// Context lines immediately before the match, when `context_lines > 0`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before: Vec<String>,
    /// Context lines immediately after the match, when `context_lines > 0`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<String>,
}

/// Normalized result returned by workspace content search.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SearchContentOutput {
    /// Matching lines in workspace/path order.
    pub matches: Vec<ContentMatch>,
    /// Number of matches returned in this response.
    pub total_matches: usize,
    /// Distinct files that contained at least one returned match.
    pub files_matched: usize,
    /// True when results were capped by `limit` or the 32 KiB inline output budget.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// True when directory traversal stopped early at the internal entry scan limit.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scan_truncated: bool,
}

/// Typed hook for content-search tool calls.
pub type SearchContentHook = DynToolHook<SearchContentArgs, SearchContentOutput>;

/// Tool implementation for regex and literal text search across workspace files.
#[derive(Clone)]
pub struct SearchContentTool {
    workspaces: Vec<PathBuf>,
    description: String,
}

impl SearchContentTool {
    /// Tool name used for registration and function definition.
    pub const NAME: &'static str = "search_content";

    /// Creates a `SearchContentTool` rooted at one workspace directory.
    pub fn new(workspace: PathBuf) -> Self {
        Self::with_workspaces([workspace])
    }

    /// Creates a `SearchContentTool` rooted at multiple workspace directories in priority order.
    pub fn with_workspaces<I>(workspaces: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        let workspaces = normalize_workspaces(workspaces);
        let description = format!(
            "Search workspace text files up to 2 MiB ({}) using regex or literal matching. Respects `.gitignore` and skips `.git` by default (include_ignored=true to include them). Supports path and glob filters (including `{{a,b}}`), case-insensitive search, and up to 5 context lines. Output is capped at 32 KiB and 200 matches. Narrow with `path` or `glob` when truncated.",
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

impl Tool<BaseCtx> for SearchContentTool {
    type Args = SearchContentArgs;
    type Output = SearchContentOutput;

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

    async fn call(
        &self,
        ctx: BaseCtx,
        args: Self::Args,
        _resources: Vec<Resource>,
    ) -> Result<ToolOutput<Self::Output>, BoxError> {
        let ctx = &ctx;
        presented_call(ctx, args, |args| async move {
            if args.pattern.is_empty() {
                return Err("Search pattern must not be empty".into());
            }
            if args.pattern.len() > 4096 {
                return Err("Search pattern exceeds 4096 bytes".into());
            }

            let raw_pattern = if args.literal {
                regex::escape(&args.pattern)
            } else {
                args.pattern.clone()
            };
            let regex = RegexBuilder::new(&raw_pattern)
                .case_insensitive(args.case_insensitive)
                .size_limit(4 * 1024 * 1024)
                .build()
                .map_err(|err| format!("Invalid search regex {:?}: {err}", args.pattern))?;

            let glob_filters = match args
                .glob
                .as_deref()
                .map(str::trim)
                .filter(|g| !g.is_empty())
            {
                Some(glob) => Some(compile_relative_globs(glob)?),
                None => None,
            };

            let scope = WorkspaceScope::for_call(ctx.meta(), &self.workspaces).await;
            let targets = resolve_search_targets(&scope, args.path.as_deref()).await?;
            let limit = if args.limit == 0 {
                DEFAULT_MATCH_LIMIT
            } else {
                args.limit.min(MAX_MATCH_LIMIT)
            };
            let context_lines = args.context_lines.min(MAX_CONTEXT_LINES);
            let include_ignored = args.include_ignored;

            let cancellation = ctx.cancellation_token().child_token();
            let _cancel_on_drop = cancellation.clone().drop_guard();
            let worker_cancel = cancellation.clone();

            let worker = tokio::task::spawn_blocking(
                move || -> Result<ToolOutput<SearchContentOutput>, BoxError> {
                    let mut matches = Vec::new();
                    let mut files_matched = std::collections::BTreeSet::new();
                    // Reserve space for the match counts and continuation advice.
                    let mut approx_bytes = 128usize;
                    let mut truncated = false;
                    let mut scan_truncated = false;
                    let mut seen_canonical = std::collections::HashSet::new();

                    'targets: for (resolved_workspace, target_path, explicit_file) in targets {
                        if !include_ignored && target_path != resolved_workspace {
                            let rel = super::normalize_relative_path(
                                target_path.strip_prefix(&resolved_workspace)?,
                            );
                            let parent = target_path.parent().unwrap_or(&resolved_workspace);
                            if load_gitignore_for_dir(&resolved_workspace, parent)
                                .is_path_or_ancestor_ignored(&rel, !explicit_file)
                            {
                                continue;
                            }
                        }
                        if explicit_file {
                            let rel = target_path
                                .strip_prefix(&resolved_workspace)
                                .map(super::normalize_relative_path)
                                .unwrap_or_else(|_| target_path.display().to_string());
                            if let Ok(canon) = std::fs::canonicalize(&target_path)
                                && !seen_canonical.insert(canon)
                            {
                                continue;
                            }
                            if glob_filters
                                .as_deref()
                                .is_some_and(|globs| !matches_any_glob(globs, &rel))
                            {
                                continue;
                            }
                            if search_one_file(
                                &target_path,
                                &rel,
                                &regex,
                                context_lines,
                                limit,
                                &mut matches,
                                &mut files_matched,
                                &mut approx_bytes,
                                &mut truncated,
                            ) {
                                break 'targets;
                            }
                            continue;
                        }

                        let hit_scan_cap = collect_workspace_files(
                            &resolved_workspace,
                            &target_path,
                            include_ignored,
                            MAX_GREP_SCANNED_ENTRIES,
                            &worker_cancel,
                            |file_path, rel_path| {
                                if glob_filters
                                    .as_deref()
                                    .is_some_and(|globs| !matches_any_glob(globs, &rel_path))
                                {
                                    return Ok(true);
                                }
                                if let Ok(canon) = std::fs::canonicalize(&file_path)
                                    && !seen_canonical.insert(canon)
                                {
                                    return Ok(true);
                                }
                                let hit_limit = search_one_file(
                                    &file_path,
                                    &rel_path,
                                    &regex,
                                    context_lines,
                                    limit,
                                    &mut matches,
                                    &mut files_matched,
                                    &mut approx_bytes,
                                    &mut truncated,
                                );
                                Ok(!hit_limit)
                            },
                        )?;
                        if hit_scan_cap {
                            scan_truncated = true;
                            break 'targets;
                        }
                        if truncated {
                            break 'targets;
                        }
                    }

                    let output = SearchContentOutput {
                        total_matches: matches.len(),
                        files_matched: files_matched.len(),
                        matches,
                        truncated,
                        scan_truncated,
                    };
                    let presentation = format_grep_presentation(&output);
                    Ok(ToolOutput {
                        model_output: Some(presentation),
                        ..ToolOutput::new(output)
                    })
                },
            );

            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err("search_content cancelled".into()),
                result = worker => result.map_err(|err| -> BoxError { err.into() })?,
            }
        })
        .await
    }
}

async fn resolve_search_targets(
    scope: &WorkspaceScope,
    requested_path: Option<&str>,
) -> Result<Vec<(PathBuf, PathBuf, bool)>, BoxError> {
    let mut targets = Vec::new();
    let mut errors = Vec::new();
    match requested_path.map(str::trim).filter(|p| !p.is_empty()) {
        Some(path) => {
            for workspace in scope.roots() {
                match super::resolve_read_path(workspace, path).await {
                    Ok(resolved) => {
                        let resolved_ws = super::resolve_workspace_path(workspace).await?;
                        let meta = tokio::fs::metadata(&resolved).await?;
                        if meta.is_file() {
                            if meta.len() > MAX_GREP_FILE_BYTES {
                                errors.push(format!("{} exceeds the 2 MiB search limit; use read_file with offset and limit", resolved.display()));
                                continue;
                            }
                            if super::has_multiple_hard_links(&meta) {
                                errors.push(format!(
                                    "{}: reading multiply-linked files is not allowed",
                                    resolved.display()
                                ));
                                continue;
                            }
                            targets.push((resolved_ws, resolved, true));
                        } else if meta.is_dir() {
                            targets.push((resolved_ws, resolved, false));
                        }
                    }
                    Err(err) => errors.push(format!("{}: {err}", workspace.display())),
                }
            }
            if targets.is_empty() {
                return Err(super::workspace_access_error(
                    "Search path",
                    "requested_path",
                    path,
                    scope.roots(),
                    errors,
                ));
            }
        }
        None => {
            for workspace in scope.roots() {
                match super::resolve_workspace_path(workspace).await {
                    Ok(resolved_ws) => targets.push((resolved_ws.clone(), resolved_ws, false)),
                    Err(err) => errors.push(format!("{}: {err}", workspace.display())),
                }
            }
            if targets.is_empty() {
                return Err(super::workspace_access_error(
                    "Workspace",
                    "requested_path",
                    ".",
                    scope.roots(),
                    errors,
                ));
            }
        }
    }
    Ok(targets)
}

#[allow(clippy::too_many_arguments)]
fn search_one_file(
    path: &Path,
    rel_path: &str,
    regex: &regex::Regex,
    context_lines: usize,
    limit: usize,
    matches: &mut Vec<ContentMatch>,
    files_matched: &mut std::collections::BTreeSet<String>,
    approx_bytes: &mut usize,
    truncated: &mut bool,
) -> bool {
    let Ok(bytes) = super::access::read_bounded(path, MAX_GREP_FILE_BYTES) else {
        return false;
    };
    let Ok(decoded) = decode_file_text(bytes) else {
        return false;
    };
    let lines: Vec<&str> = decoded.text.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let Some(hit) = regex.find(line) else {
            continue;
        };
        if matches.len() >= limit {
            *truncated = true;
            return true;
        }
        let clipped =
            crate::extension::match_preview(line, hit.range(), MAX_GREP_LINE_PREVIEW_BYTES);
        let before = if context_lines > 0 {
            let start = idx.saturating_sub(context_lines);
            lines[start..idx].iter().map(|l| clip_line(l)).collect()
        } else {
            Vec::new()
        };
        let after = if context_lines > 0 {
            let end = (idx + 1 + context_lines).min(lines.len());
            lines[idx + 1..end].iter().map(|l| clip_line(l)).collect()
        } else {
            Vec::new()
        };
        // Each rendered context row repeats the path and a 1-based line number.
        let entry_bytes = (rel_path.len() + 12) * (1 + before.len() + after.len())
            + clipped.len()
            + before.iter().map(String::len).sum::<usize>()
            + after.iter().map(String::len).sum::<usize>();
        if approx_bytes.saturating_add(entry_bytes) > MAX_GREP_RESPONSE_BYTES {
            *truncated = true;
            return true;
        }
        *approx_bytes = approx_bytes.saturating_add(entry_bytes);
        files_matched.insert(rel_path.to_string());
        matches.push(ContentMatch {
            path: rel_path.to_string(),
            line: idx + 1,
            text: clipped,
            before,
            after,
        });
    }
    false
}

fn clip_line(line: &str) -> String {
    if line.len() <= MAX_GREP_LINE_PREVIEW_BYTES {
        return line.to_string();
    }
    let cut = crate::grapheme_safe_cutoff(line, MAX_GREP_LINE_PREVIEW_BYTES);
    format!("{}… [line truncated]", &line[..cut])
}

fn format_grep_presentation(output: &SearchContentOutput) -> ToolPresentation {
    if output.matches.is_empty() {
        let mut text = "No matches found.".to_string();
        if output.scan_truncated {
            text.push_str(" (scan stopped early at entry limit; narrow with `path` or `glob`)");
        }
        return ToolPresentation {
            text,
            media: Vec::new(),
        };
    }

    let mut lines = Vec::with_capacity(output.matches.len() + 2);
    let mut shown_through = 0;
    let mut last_path = "";
    for (i, m) in output.matches.iter().enumerate() {
        if m.path != last_path || m.line <= shown_through {
            shown_through = 0;
            last_path = &m.path;
        }
        for (offset, ctx_line) in m.before.iter().enumerate() {
            let line_no = m.line - m.before.len() + offset;
            if line_no > shown_through {
                lines.push(format!("{}:{}- {}", m.path, line_no, ctx_line));
            }
        }
        lines.push(format!("{}:{}: {}", m.path, m.line, m.text));
        shown_through = m.line;
        let next = output.matches.get(i + 1).filter(|next| next.path == m.path);
        for (offset, ctx_line) in m.after.iter().enumerate() {
            let line_no = m.line + 1 + offset;
            if next.is_some_and(|next| line_no >= next.line) {
                break;
            }
            lines.push(format!("{}:{}- {}", m.path, line_no, ctx_line));
            shown_through = line_no;
        }
    }
    let mut footer = format!(
        "[{} matches across {} files]",
        output.total_matches, output.files_matched
    );
    if output.truncated {
        footer.push_str(" (truncated; narrow with `path`, `glob`, or a more specific pattern)");
    } else if output.scan_truncated {
        footer.push_str(" (scan cap reached; narrow with `path` or `glob`)");
    }
    lines.push(footer);

    ToolPresentation {
        text: lines.join("\n"),
        media: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineBuilder;
    use std::path::Path;

    struct TestTempDir(PathBuf);
    impl TestTempDir {
        async fn new() -> Self {
            let path = std::env::temp_dir()
                .join(format!("anda-fs-grep-test-{:016x}", rand::random::<u64>()));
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

    #[tokio::test]
    async fn searches_regex_literal_gitignore_braces_and_context() {
        let dir = TestTempDir::new().await;
        let ws = dir.path().join("ws");
        tokio::fs::create_dir_all(ws.join("src")).await.unwrap();
        tokio::fs::create_dir_all(ws.join("target")).await.unwrap();
        tokio::fs::create_dir_all(ws.join(".git")).await.unwrap();
        tokio::fs::write(ws.join(".gitignore"), "target/\n*.log\n")
            .await
            .unwrap();
        tokio::fs::write(
            ws.join("src/lib.rs"),
            "fn alpha() {}\nfn beta_target() {}\nfn gamma() {}\n",
        )
        .await
        .unwrap();
        tokio::fs::write(ws.join("src/app.ts"), "const beta = 1;\n")
            .await
            .unwrap();
        tokio::fs::write(ws.join("target/gen.rs"), "fn beta_ignored() {}\n")
            .await
            .unwrap();
        tokio::fs::write(ws.join(".git/config"), "beta_git\n")
            .await
            .unwrap();
        tokio::fs::write(ws.join("src/bin.dat"), [0x00, b'b', b'e', b't', b'a'])
            .await
            .unwrap();

        let tool = SearchContentTool::new(ws.clone());
        let res = tool
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "beta".into(),
                    glob: Some("src/*.{rs,ts}".into()),
                    context_lines: 1,
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(res.output.total_matches, 2);
        assert_eq!(res.output.files_matched, 2);
        assert_eq!(res.output.matches[0].path, "src/app.ts");
        assert_eq!(res.output.matches[1].path, "src/lib.rs");
        assert_eq!(res.output.matches[1].line, 2);
        assert_eq!(res.output.matches[1].before, vec!["fn alpha() {}"]);
        assert_eq!(res.output.matches[1].after, vec!["fn gamma() {}"]);
        let view = res.model_output.as_ref().unwrap();
        assert!(view.text.contains("src/lib.rs:2: fn beta_target() {}"));

        // Ignored files excluded by default, included when requested.
        let default_res = tool
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "beta_ignored".into(),
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(default_res.output.total_matches, 0);

        let ignored_res = tool
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "beta_ignored".into(),
                    include_ignored: true,
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(ignored_res.output.total_matches, 1);
        assert_eq!(ignored_res.output.matches[0].path, "target/gen.rs");

        // `src/**/*.{rs,ts}` matches files directly inside `src/` (zero intermediate subdirs),
        // and escaped `\#` in `.gitignore` ignores files literally starting with `#`.
        tokio::fs::write(ws.join(".gitignore"), "target/\n\\#scratch.rs\n")
            .await
            .unwrap();
        tokio::fs::write(ws.join("#scratch.rs"), "fn beta_target() {}\n")
            .await
            .unwrap();
        let zero_depth = tool
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "beta".into(),
                    glob: Some("src/**/*.{rs,ts}".into()),
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(zero_depth.output.total_matches, 2);

        let escaped_hash = tool
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "beta_target".into(),
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        assert!(
            escaped_hash
                .output
                .matches
                .iter()
                .all(|m| m.path != "#scratch.rs")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn skips_symlink_escaping_workspace() {
        use std::os::unix::fs::symlink;
        let dir = TestTempDir::new().await;
        let ws = dir.path().join("ws");
        let external = dir.path().join("secret.txt");
        tokio::fs::create_dir_all(&ws).await.unwrap();
        tokio::fs::write(&external, "TOP_SECRET_TOKEN")
            .await
            .unwrap();
        symlink(&external, ws.join("escape.txt")).unwrap();

        let res = SearchContentTool::new(ws)
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "TOP_SECRET_TOKEN".into(),
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(res.output.total_matches, 0);
    }

    #[tokio::test]
    async fn matches_keep_the_hit_and_bound_repeated_context_paths() {
        let dir = TestTempDir::new().await;
        let path = format!("{}.txt", "a".repeat(160));
        let text = format!("{}needle\n{}", "中文".repeat(200), "needle\n".repeat(200));
        tokio::fs::write(dir.path().join(&path), text)
            .await
            .unwrap();
        let out = SearchContentTool::new(dir.path().to_owned())
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "needle".into(),
                    context_lines: 5,
                    limit: 200,
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap();
        let text = out.model_output.unwrap().text;
        assert!(out.output.matches[0].text.contains("needle"));
        assert!(text.len() <= MAX_GREP_RESPONSE_BYTES, "{}", text.len());
        assert_eq!(text.matches(&format!("{path}:2: ")).count(), 1);
        assert!(!text.contains(&format!("{path}:2- ")));
        assert!(out.output.truncated);
    }

    #[tokio::test]
    async fn scoped_search_respects_ignored_directories_and_file_limits() {
        let dir = TestTempDir::new().await;
        tokio::fs::create_dir(dir.path().join("target"))
            .await
            .unwrap();
        tokio::fs::write(dir.path().join(".gitignore"), "target/\n")
            .await
            .unwrap();
        tokio::fs::write(dir.path().join("target/out.txt"), "needle")
            .await
            .unwrap();
        let tool = SearchContentTool::new(dir.path().to_owned());
        for path in ["target", "target/out.txt"] {
            for include_ignored in [false, true] {
                let out = tool
                    .call(
                        mock_ctx(),
                        SearchContentArgs {
                            pattern: "needle".into(),
                            path: Some(path.into()),
                            include_ignored,
                            ..Default::default()
                        },
                        vec![],
                    )
                    .await
                    .unwrap();
                assert_eq!(out.output.matches.len(), usize::from(include_ignored));
            }
        }
        let path = dir.path().join("large.log");
        tokio::fs::File::create(path)
            .await
            .unwrap()
            .set_len(MAX_GREP_FILE_BYTES + 1)
            .await
            .unwrap();
        let err = tool
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "needle".into(),
                    path: Some("large.log".into()),
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("read_file"));
    }
}
