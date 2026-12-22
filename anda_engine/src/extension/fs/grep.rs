//! Workspace-scoped text content search (`grep`) tool.
//!
//! Searches regular text files inside configured workspaces using regex or
//! literal matching while honoring `.gitignore`, symlink containment, and
//! strict response byte budgets.

use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, StateFeatures, Tool, ToolEffect, ToolGroupInfo,
    ToolOutput, ToolPresentation,
};
use regex::RegexBuilder;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashSet},
    path::{Path, PathBuf},
};

use super::{
    WorkspaceScope,
    access::SkippedFile,
    decode_file_text, format_workspaces, normalize_workspaces,
    walker::{
        IgnoredEntries, RelativeGlobs, WalkOptions, collect_workspace_entries,
        load_gitignore_for_dir,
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
/// Files that could not be searched are listed by name up to this count.
const MAX_SKIPPED_FILE_NAMES: usize = 5;

/// Arguments for workspace content search.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct SearchContentArgs {
    /// Regular expression (or literal text when `literal` is true) to search for in file contents.
    pub pattern: String,
    /// Optional relative or absolute file or directory inside the workspace to restrict the search. A path named here is searched even when `.gitignore` excludes it.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional glob filter on workspace-relative file paths. A bare name such as `*.rs` matches at any depth; a pattern with `/` such as `src/**/*.{ts,tsx}` is anchored at the workspace root.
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
    /// Text files that passed the filters but were not searched, because they exceed
    /// 2 MiB or could not be read.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub skipped_files: usize,
    /// Entries left out because of `.gitignore`. An ignored directory counts once.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ignored_entries: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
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
            "Search workspace text files up to 2 MiB ({}) using regex or literal matching. Respects `.gitignore` and skips `.git` unless `path` names the location or include_ignored=true. Supports path and glob filters (including `{{a,b}}`), case-insensitive search, and up to 5 context lines. Output is capped at 32 KiB and 200 matches. Narrow with `path` or `glob` when truncated.",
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

            let globs = match args
                .glob
                .as_deref()
                .map(str::trim)
                .filter(|g| !g.is_empty())
            {
                Some(glob) => Some(RelativeGlobs::compile(glob)?),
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
                    let mut search = ContentSearch {
                        regex,
                        context_lines,
                        limit,
                        output: SearchContentOutput::default(),
                        files_matched: BTreeSet::new(),
                        skipped: Vec::new(),
                        ignored: IgnoredEntries::default(),
                        // Reserve space for the match counts and continuation advice.
                        approx_bytes: 512,
                    };
                    let mut seen_canonical = HashSet::new();
                    let mut unseen = |path: &Path| match std::fs::canonicalize(path) {
                        Ok(canonical) => seen_canonical.insert(canonical),
                        Err(_) => true,
                    };
                    let selected =
                        |rel: &str| globs.as_ref().is_none_or(|globs| globs.matches(rel));

                    for (resolved_workspace, target_path, explicit_file) in targets {
                        if explicit_file {
                            let rel = target_path
                                .strip_prefix(&resolved_workspace)
                                .map(super::normalize_relative_path)
                                .unwrap_or_else(|_| target_path.display().to_string());
                            if unseen(&target_path)
                                && selected(&rel)
                                && !search.search_file(&target_path, &rel, true)
                            {
                                break;
                            }
                            continue;
                        }

                        // The start directory is walked even when it is ignored: either it is
                        // the workspace root or the caller named it. If a named directory is
                        // itself ignored (including `.git` or a `dir/**` rule), ignore rules
                        // must not filter out everything inside it.
                        let dir_ignored = !include_ignored
                            && target_path != resolved_workspace
                            && target_path
                                .strip_prefix(&resolved_workspace)
                                .ok()
                                .map(super::normalize_relative_path)
                                .is_some_and(|rel| {
                                    load_gitignore_for_dir(&resolved_workspace, &target_path)
                                        .is_path_or_ancestor_ignored(&rel, true)
                                });
                        let hit_scan_cap = collect_workspace_entries(
                            &resolved_workspace,
                            &target_path,
                            WalkOptions {
                                start_rel_override: None,
                                include_ignored: include_ignored || dir_ignored,
                                max_dir_slashes: None,
                                max_scanned: MAX_GREP_SCANNED_ENTRIES,
                            },
                            &worker_cancel,
                            |entry| {
                                if entry.ignored {
                                    if entry.is_dir || selected(&entry.rel_path) {
                                        search.ignored.record(&entry.rel_path, entry.is_dir);
                                    }
                                    return Ok(true);
                                }
                                let Some(path) = entry.resolved_path.filter(|_| entry.is_file)
                                else {
                                    return Ok(true);
                                };
                                if !selected(&entry.rel_path) || !unseen(&path) {
                                    return Ok(true);
                                }
                                Ok(search.search_file(&path, &entry.rel_path, false))
                            },
                        )?;
                        search.output.scan_truncated |= hit_scan_cap;
                        if hit_scan_cap || search.output.truncated {
                            break;
                        }
                    }
                    Ok(search.finish())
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
            let mut unresolved = Vec::new();
            for workspace in scope.roots() {
                match super::try_resolve_read_path(workspace, path).await {
                    Ok(resolved) => {
                        let resolved_ws = super::resolve_workspace_path(workspace).await?;
                        let meta = tokio::fs::metadata(&resolved).await?;
                        if meta.is_file() {
                            if meta.len() > MAX_GREP_FILE_BYTES {
                                errors.push(format!("{} exceeds the 2 MiB search limit; use read_file with start_line and limit", resolved.display()));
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
                    Err(err) => unresolved.push((workspace.clone(), err)),
                }
            }
            if targets.is_empty() && errors.is_empty() {
                return Err(
                    super::read_path_error("Search path", path, scope.roots(), unresolved).await,
                );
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

/// Accumulated state of one content search.
struct ContentSearch {
    regex: regex::Regex,
    context_lines: usize,
    limit: usize,
    output: SearchContentOutput,
    files_matched: BTreeSet<String>,
    /// The first few files that could not be searched, with the reason.
    skipped: Vec<String>,
    ignored: IgnoredEntries,
    approx_bytes: usize,
}

impl ContentSearch {
    /// Searches one file and returns whether the search should continue.
    fn search_file(&mut self, path: &Path, rel_path: &str, explicit: bool) -> bool {
        let text = super::access::read_searchable(path, MAX_GREP_FILE_BYTES)
            .and_then(|bytes| decode_file_text(bytes).map_err(|_| SkippedFile::Binary));
        let text = match text {
            Ok(decoded) => decoded.text,
            // A tree search passes over binaries like any other grep.
            Err(SkippedFile::Binary) if !explicit => return true,
            Err(reason) => {
                self.output.skipped_files += 1;
                if self.skipped.len() < MAX_SKIPPED_FILE_NAMES {
                    self.skipped.push(format!("{rel_path} ({reason})"));
                }
                return true;
            }
        };
        let lines: Vec<&str> = text.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let Some(hit) = self.regex.find(line) else {
                continue;
            };
            if self.output.matches.len() >= self.limit {
                self.output.truncated = true;
                return false;
            }
            let text =
                crate::extension::match_preview(line, hit.range(), MAX_GREP_LINE_PREVIEW_BYTES);
            let clip = |lines: &[&str]| lines.iter().map(|line| clip_line(line)).collect();
            let before: Vec<String> = clip(&lines[idx.saturating_sub(self.context_lines)..idx]);
            let after_end = (idx + 1 + self.context_lines).min(lines.len());
            let after: Vec<String> = clip(&lines[idx + 1..after_end]);
            // The view names each file once; every row carries a line number.
            let first_in_file = !self.files_matched.contains(rel_path);
            let entry_bytes = 12 * (1 + before.len() + after.len())
                + if first_in_file { rel_path.len() + 2 } else { 0 }
                + text.len()
                + before.iter().chain(&after).map(String::len).sum::<usize>();
            if self.approx_bytes.saturating_add(entry_bytes) > MAX_GREP_RESPONSE_BYTES {
                self.output.truncated = true;
                return false;
            }
            self.approx_bytes += entry_bytes;
            if first_in_file {
                self.files_matched.insert(rel_path.to_string());
            }
            self.output.matches.push(ContentMatch {
                path: rel_path.to_string(),
                line: idx + 1,
                text,
                before,
                after,
            });
        }
        true
    }

    fn finish(mut self) -> ToolOutput<SearchContentOutput> {
        self.output.total_matches = self.output.matches.len();
        self.output.files_matched = self.files_matched.len();
        self.output.ignored_entries = self.ignored.count();
        let presentation = self.presentation();
        ToolOutput {
            model_output: Some(presentation),
            ..ToolOutput::new(self.output)
        }
    }

    /// Renders matches grouped by file: the path on its own line, then `line: text` for a
    /// match and `line- text` for context.
    fn presentation(&self) -> ToolPresentation {
        let output = &self.output;
        let mut lines = Vec::with_capacity(output.matches.len() + 4);
        let mut shown_through = 0;
        let mut last_path = None;
        for (i, m) in output.matches.iter().enumerate() {
            if last_path != Some(&m.path) || m.line <= shown_through {
                shown_through = 0;
                lines.push(m.path.clone());
                last_path = Some(&m.path);
            }
            for (offset, text) in m.before.iter().enumerate() {
                let line_no = m.line - m.before.len() + offset;
                if line_no > shown_through {
                    lines.push(format!("{line_no}- {text}"));
                }
            }
            lines.push(format!("{}: {}", m.line, m.text));
            shown_through = m.line;
            let next = output.matches.get(i + 1).filter(|next| next.path == m.path);
            for (offset, text) in m.after.iter().enumerate() {
                let line_no = m.line + 1 + offset;
                if next.is_some_and(|next| line_no >= next.line) {
                    break;
                }
                lines.push(format!("{line_no}- {text}"));
                shown_through = line_no;
            }
        }

        if output.matches.is_empty() {
            lines.push("No matches found in the searched files.".into());
        } else {
            let more = if output.truncated { "first " } else { "" };
            lines.push(format!(
                "[{more}{} matches across {} files]",
                output.total_matches, output.files_matched
            ));
        }
        if output.truncated {
            lines.push(
                "[more matches exist; narrow with `path`, `glob`, or a more specific pattern]"
                    .into(),
            );
        }
        if output.scan_truncated {
            lines.push("[scan stopped early at the entry limit; narrow with `path`]".into());
        }
        if output.skipped_files > 0 {
            let rest = output.skipped_files - self.skipped.len();
            lines.push(format!(
                "[not searched: {}{}]",
                self.skipped.join(", "),
                if rest > 0 {
                    format!(", and {rest} more files")
                } else {
                    String::new()
                }
            ));
        }
        if output.matches.is_empty()
            && let Some(note) = self.ignored.note()
        {
            lines.push(format!("[{note}]"));
        }

        ToolPresentation {
            text: lines.join("\n"),
            media: Vec::new(),
        }
    }
}

fn clip_line(line: &str) -> String {
    if line.len() <= MAX_GREP_LINE_PREVIEW_BYTES {
        return line.to_string();
    }
    let cut = crate::grapheme_safe_cutoff(line, MAX_GREP_LINE_PREVIEW_BYTES);
    format!("{}… [line truncated]", &line[..cut])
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
        assert_eq!(
            view.text,
            "src/app.ts\n1: const beta = 1;\nsrc/lib.rs\n1- fn alpha() {}\n2: fn beta_target() {}\n3- fn gamma() {}\n[2 matches across 2 files]"
        );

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
        assert_eq!(text.matches(&path).count(), 1);
        assert_eq!(
            text.lines().filter(|line| line.starts_with("2: ")).count(),
            1
        );
        assert!(!text.lines().any(|line| line.starts_with("2- ")));
        assert!(out.output.truncated);
    }

    #[tokio::test]
    async fn named_paths_are_searched_and_other_omissions_are_reported() {
        let dir = TestTempDir::new().await;
        let ws = dir.path();
        tokio::fs::create_dir(ws.join("target")).await.unwrap();
        tokio::fs::create_dir(ws.join("dist")).await.unwrap();
        tokio::fs::create_dir(ws.join(".git")).await.unwrap();
        tokio::fs::write(ws.join(".gitignore"), "target/\ndist/**\n*.secret\n")
            .await
            .unwrap();
        tokio::fs::write(ws.join("target/out.txt"), "needle")
            .await
            .unwrap();
        tokio::fs::write(ws.join("dist/bundle.js"), "needle")
            .await
            .unwrap();
        tokio::fs::write(ws.join(".git/config"), "needle")
            .await
            .unwrap();
        tokio::fs::write(ws.join("a.secret"), "needle")
            .await
            .unwrap();
        let tool = SearchContentTool::new(ws.to_owned());
        let search = async |path: Option<&str>, glob: Option<&str>| {
            tool.call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "needle".into(),
                    path: path.map(str::to_owned),
                    glob: glob.map(str::to_owned),
                    ..Default::default()
                },
                vec![],
            )
            .await
        };

        // Naming an ignored location (including `.git` and `dir/**`) is enough to search it.
        for path in ["target", "target/out.txt", "dist", ".git", "a.secret"] {
            let out = search(Some(path), None).await.unwrap();
            assert_eq!(out.output.matches.len(), 1, "{path}");
        }

        // A workspace search says what it left out instead of implying absence.
        let out = search(None, None).await.unwrap();
        assert_eq!(out.output.matches.len(), 0);
        assert_eq!(out.output.ignored_entries, 3);
        let text = out.model_output.unwrap().text;
        assert!(
            text.contains("a.secret") && text.contains("target/") && text.contains("dist/"),
            "{text}"
        );
        assert!(text.contains("include_ignored=true"), "{text}");
        // An ignored file the glob would have rejected anyway is not worth a mention.
        let out = search(None, Some("*.rs")).await.unwrap();
        assert_eq!(out.output.ignored_entries, 2);

        // Oversized text is reported even next to real matches; oversized media is not.
        let mut big = "x\n".repeat(MAX_GREP_FILE_BYTES as usize / 2 + 1);
        big.push_str("needle\n");
        tokio::fs::write(ws.join("big.log"), &big).await.unwrap();
        tokio::fs::write(ws.join("big.bin"), vec![0; big.len()])
            .await
            .unwrap();
        tokio::fs::write(ws.join("hit.txt"), "needle")
            .await
            .unwrap();
        let out = search(None, None).await.unwrap();
        assert_eq!(out.output.matches.len(), 1);
        assert_eq!(out.output.skipped_files, 1);
        let text = out.model_output.unwrap().text;
        assert!(
            text.contains("[not searched: big.log (over 2 MiB)]"),
            "{text}"
        );

        let err = search(Some("big.log"), None).await.unwrap_err().to_string();
        assert!(err.contains("read_file with start_line and limit"), "{err}");
        tokio::fs::write(ws.join("small.bin"), [0, 1, 2])
            .await
            .unwrap();
        let out = search(Some("small.bin"), None).await.unwrap();
        assert!(
            out.model_output
                .unwrap()
                .text
                .contains("small.bin (binary)")
        );
    }

    #[tokio::test]
    async fn missing_search_path_is_reported_briefly() {
        let dir = TestTempDir::new().await;
        tokio::fs::write(dir.path().join("config.toml"), "x")
            .await
            .unwrap();
        let err = SearchContentTool::new(dir.path().to_owned())
            .call(
                mock_ctx(),
                SearchContentArgs {
                    pattern: "x".into(),
                    path: Some("src/config.tmol".into()),
                    ..Default::default()
                },
                vec![],
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("Search path not found: src/config.tmol"));
        assert!(err.ends_with("Similar paths: config.toml"), "{err}");
        assert_eq!(err.matches(&*dir.path().to_string_lossy()).count(), 1);
    }
}
