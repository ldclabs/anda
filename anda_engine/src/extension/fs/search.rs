//! Glob search tool for paths inside configured workspaces.
//!
//! Relative patterns are evaluated against every configured workspace, while
//! absolute patterns must remain inside a workspace boundary.

use anda_core::{
    BoxError, FunctionDefinition, Json, Resource, StateFeatures, Tool, ToolEffect, ToolGroupInfo,
    ToolOutput, ToolPresentation,
};
use glob::{MatchOptions, glob_with};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Component, Path, PathBuf},
    time::SystemTime,
};

use super::{
    WorkspaceScope, ensure_path_in_workspace, ensure_path_in_workspace_namespace,
    format_workspaces, nearest_existing_ancestor, normalize_relative_path, normalize_workspaces,
    path_contains_parent_reference, resolve_workspace_path,
    walker::{
        IgnoredEntries, RelativeGlobs, WalkOptions, collect_workspace_entries, expand_braces,
        is_bare_name_pattern, load_gitignore_for_dir, pattern_mentions_dot_dir,
    },
    workspace_access_error,
};
use crate::{
    context::BaseCtx,
    extension::{deserialize_null_default, presented_call, tool_definition},
    hook::DynToolHook,
};

const DEFAULT_LIMIT: usize = 200;
const MAX_LIMIT: usize = 1000;
const MAX_SEARCH_OUTPUT_BYTES: usize = 32 * 1024;
/// Hard cap on collected matches across all workspaces.
const MAX_GLOB_MATCHES: usize = 10_000;
/// Caps entries yielded by glob before containment filtering. Non-matching directory
/// visits inside the iterator are not counted, so traversal runs on a blocking worker.
const MAX_GLOB_SCANNED: usize = 200_000;

/// Arguments for filesystem glob operations.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
pub struct SearchFileArgs {
    /// Relative or absolute glob pattern (supports `*`, `?`, `[...]`, `**`, and `{a,b}` brace alternatives). A bare name such as `*.rs` or `Cargo.toml` matches at any depth; a pattern with `/` such as `src/*.rs` or `./*.rs` is anchored at the workspace root, and `*` alone lists the root. Relative patterns are expanded in all configured workspace namespaces; absolute patterns must be inside one configured workspace.
    pub pattern: String,
    /// Maximum number of matches to return (default: 0, which applies the built-in default of 200; capped at 1000).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub limit: usize,
    /// Zero-based offset into the sorted match list for pagination (default: 0).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub offset: usize,
    /// Include paths ignored by `.gitignore` and `.git` (default: false).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub include_ignored: bool,
    /// Ordering of returned matches: `"path"` (alphabetical, default) or `"mtime"` (most recently modified first).
    #[serde(default)]
    #[schemars(extend("enum" = ["path", "mtime", null]))]
    pub sort_by: Option<String>,
}

/// Normalized result returned by a filesystem glob operation.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SearchFileOutput {
    /// Matching paths relative to the workspace root.
    pub paths: Vec<String>,
    /// Total matches before applying `offset` and `limit`.
    pub total_matches: usize,
    /// True when more matches exist beyond this page (`next_offset` is set) or output hit the byte cap.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// Zero-based offset for the next page when more matches remain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
    /// True when scanning stopped early at the internal match cap; `total_matches`
    /// is a lower bound. Narrow the pattern to see the rest.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scan_truncated: bool,
    /// Entries left out because of `.gitignore`. An ignored directory counts once.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ignored_entries: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// Typed hook for search-file tool calls.
pub type SearchFileHook = DynToolHook<SearchFileArgs, SearchFileOutput>;

/// Tool implementation for glob-based workspace path search.
#[derive(Clone)]
pub struct SearchFileTool {
    workspaces: Vec<PathBuf>,
    description: String,
}

impl SearchFileTool {
    /// Tool name used for registration and function definition.
    pub const NAME: &'static str = "search_file";

    /// Create a new `SearchFileTool` with the default workspace directory.
    /// A call may narrow the workspace by including `workspace` or `workspaces` in the tool
    /// call's context meta extra. Request metadata is caller-controlled, so a requested
    /// directory is honored only when it resolves inside a configured workspace.
    pub fn new(workspace: PathBuf) -> Self {
        Self::with_workspaces([workspace])
    }

    /// Create a new `SearchFileTool` with the default workspace directories.
    /// A requested workspace that resolves inside one of these takes precedence at call
    /// time; one that does not is ignored, so these bound everything the tool can reach.
    pub fn with_workspaces<I>(workspaces: I) -> Self
    where
        I: IntoIterator<Item = PathBuf>,
    {
        let workspaces = normalize_workspaces(workspaces);
        let description = format!(
            "Find paths that match a glob pattern (`*`, `?`, `[...]`, `**`, and `{{a,b}}` brace alternatives) in the workspace directories ({}). Matches paths only (use `search_content` to search inside file contents). Respects `.gitignore` and skips `.git` unless the pattern names the location or `include_ignored=true`. Supports sorting by `path` or `mtime` and pagination with `offset` and `limit` (default 200, capped at 1000 and 32 KiB inline output).",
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

impl Tool<BaseCtx> for SearchFileTool {
    type Args = SearchFileArgs;
    type Output = SearchFileOutput;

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
            let sort_by = args
                .sort_by
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "path".to_string());
            if !matches!(sort_by.as_str(), "path" | "mtime") {
                return Err(format!("Unsupported sort_by {:?}; use \"path\" or \"mtime\"", sort_by).into());
            }

            let scope = WorkspaceScope::for_call(ctx.meta(), &self.workspaces).await;
            let expanded_patterns = expand_braces(&args.pattern);
            let mut searches = Vec::new();
            let mut errors = Vec::new();
            for workspace in scope.roots() {
                for expanded in &expanded_patterns {
                    match resolve_glob_pattern(workspace, expanded).await {
                        Ok((resolved, pattern, restrict)) => {
                            let scope = PatternScope::new(expanded);
                            searches.push((workspace.clone(), resolved, pattern, restrict, scope));
                        }
                        Err(err) => errors.push(format!("{}: {err}", workspace.display())),
                    }
                }
            }
            if searches.is_empty() {
                return Err(workspace_access_error(
                    "Glob pattern", "requested_pattern", &args.pattern, scope.roots(), errors,
                ));
            }
            let include_ignored = args.include_ignored;
            let limit = if args.limit == 0 {
                DEFAULT_LIMIT
            } else {
                args.limit.min(MAX_LIMIT)
            };
            let offset = args.offset;
            let cancellation = ctx.cancellation_token().child_token();
            let _cancel_on_drop = cancellation.clone().drop_guard();
            let cancellation_token = cancellation.clone();
            let worker = tokio::task::spawn_blocking(move || {
                let mut entries: BTreeMap<String, (bool, Option<SystemTime>)> = BTreeMap::new();
                let mut ignored_entries = IgnoredEntries::default();
                let mut scan_truncated = false;
                let mut scanned = 0usize;
                'workspaces: for (
                    workspace,
                    resolved_workspace,
                    pattern,
                    restrict_to_workspace_targets,
                    scope,
                ) in searches
                {
                    let include_ignored = include_ignored || scope.names_dot_dir;
                    let workspace_display = workspace.display().to_string();
                    if !restrict_to_workspace_targets
                        && let Some(rel_pattern) =
                            workspace_relative_glob_pattern(&pattern, &workspace, &resolved_workspace)
                    {
                        let dir_only = rel_pattern.ends_with('/');
                        let trimmed_pattern = rel_pattern.trim_end_matches('/');
                        let compiled = RelativeGlobs::compile_one(trimmed_pattern, scope.any_depth)
                            .map_err(|err| {
                            format!(
                                "Invalid glob pattern (workspace: {}, requested_pattern: {}, expanded_pattern: {}): {err}",
                                workspace_display, args.pattern, pattern
                            )
                        })?;
                        let prefix_dir = literal_relative_dir_prefix(trimmed_pattern);
                        let start_dir = if prefix_dir.is_empty() {
                            resolved_workspace.clone()
                        } else {
                            let candidate = resolved_workspace.join(&prefix_dir);
                            match std::fs::canonicalize(&candidate) {
                                Ok(canon)
                                    if canon.is_dir()
                                        && ensure_path_in_workspace(&resolved_workspace, &canon)
                                            .is_ok() =>
                                {
                                    canon
                                }
                                _ => continue,
                            }
                        };
                        let dir_ignored = !include_ignored
                            && !prefix_dir.is_empty()
                            && load_gitignore_for_dir(&resolved_workspace, &start_dir)
                                .is_path_or_ancestor_ignored(&prefix_dir, true);
                        let max_dir_slashes = (!scope.any_depth
                            && !trimmed_pattern.contains("**"))
                            .then(|| trimmed_pattern.matches('/').count());
                        let remaining_scan = MAX_GLOB_SCANNED.saturating_sub(scanned);
                        if remaining_scan == 0 {
                            scan_truncated = true;
                            break 'workspaces;
                        }
                        let mut local_scanned = 0usize;
                        let hit_scan_cap = collect_workspace_entries(
                            &resolved_workspace,
                            &start_dir,
                            WalkOptions {
                                start_rel_override: (!prefix_dir.is_empty())
                                    .then_some(prefix_dir.as_str()),
                                include_ignored: include_ignored || dir_ignored,
                                max_dir_slashes,
                                max_scanned: remaining_scan,
                            },
                            &cancellation_token,
                            |entry| {
                                local_scanned += 1;
                                if dir_only && !entry.is_dir {
                                    return Ok(true);
                                }
                                let matched = compiled.matches(&entry.rel_path);
                                // An ignored directory may hide matches; an ignored file only
                                // counts when it would have matched.
                                if entry.ignored && !(matched && scope.names_entry) {
                                    let hides = entry.is_dir
                                        && max_dir_slashes.is_none_or(|limit| {
                                            entry.rel_path.matches('/').count() < limit
                                        });
                                    if hides || matched {
                                        ignored_entries.record(&entry.rel_path, entry.is_dir);
                                    }
                                    return Ok(true);
                                }
                                if !matched {
                                    return Ok(true);
                                }
                                if !entries.contains_key(&entry.rel_path)
                                    && entries.len() >= MAX_GLOB_MATCHES
                                {
                                    scan_truncated = true;
                                    return Ok(false);
                                }
                                let mtime = entry
                                    .resolved_path
                                    .as_ref()
                                    .and_then(|p| std::fs::metadata(p).ok())
                                    .and_then(|m| m.modified().ok());
                                entries
                                    .entry(entry.rel_path)
                                    .or_insert((entry.is_dir, mtime));
                                Ok(true)
                            },
                        )
                        .map_err(|err| -> BoxError { err.into() })?;
                        scanned = scanned.saturating_add(local_scanned);
                        if hit_scan_cap || scan_truncated {
                            scan_truncated = true;
                            break 'workspaces;
                        }
                        continue;
                    }

                    let gitignore = (!include_ignored)
                        .then(|| load_gitignore_for_dir(&resolved_workspace, &resolved_workspace));
                    for entry in glob_with(&pattern, glob_match_options())
                        .map_err(|err| {
                            format!(
                                "Invalid glob pattern (workspace: {}, requested_pattern: {}, expanded_pattern: {}): {err}",
                                workspace_display,
                                args.pattern,
                                pattern
                            )
                        })?
                    {
                        // Bound yielded entries; glob may scan non-matches inside next().
                        scanned += 1;
                        if scanned > MAX_GLOB_SCANNED {
                            scan_truncated = true;
                            break 'workspaces;
                        }
                        if cancellation_token.is_cancelled() {
                            return Err("search_file cancelled".into());
                        }

                        // Unreadable directories or entries removed mid-scan must not fail the
                        // whole search; skip them and keep matching.
                        let Ok(path) = entry else {
                            continue;
                        };

                        // Every match is canonicalized and re-checked against the
                        // workspace root. A workspace-internal directory symlink pointing
                        // outside the workspace would otherwise let a plain pattern (no
                        // `..`) enumerate external filenames, violating the workspace
                        // scope invariant.
                        let resolved_path = match std::fs::canonicalize(&path) {
                            // A match that resolves outside the workspace (via a symlinked
                            // directory component) is skipped, not fatal.
                            Ok(resolved) => {
                                if ensure_path_in_workspace(&resolved_workspace, &resolved).is_err() {
                                    continue;
                                }
                                Some(resolved)
                            }
                            // Dangling symlink or entry removed mid-scan. Parent-traversal
                            // patterns skip it; plain patterns list it as-is, since a
                            // dangling link cannot leak an external path.
                            Err(_) => {
                                if restrict_to_workspace_targets {
                                    continue;
                                }
                                None
                            }
                        };

                        let relative = match relative_match_path(&path, &workspace, &resolved_workspace) {
                            Some(relative) => relative,
                            None => {
                                let resolved = match resolved_path.as_ref() {
                                    Some(resolved) => resolved.clone(),
                                    None => match std::fs::canonicalize(&path) {
                                        Ok(resolved) => resolved,
                                        Err(_) => continue,
                                    },
                                };
                                match resolved.strip_prefix(&resolved_workspace) {
                                    Ok(relative) => normalize_relative_path(relative),
                                    Err(_) => continue,
                                }
                            }
                        };

                        let meta = resolved_path
                            .as_ref()
                            .and_then(|p| std::fs::metadata(p).ok());
                        let is_dir = meta.as_ref().is_some_and(|m| m.is_dir());
                        let mtime = meta.as_ref().and_then(|m| m.modified().ok());

                        if let Some(gitignore) = &gitignore {
                            let canonical_rel = resolved_path
                                .as_ref()
                                .and_then(|p| p.strip_prefix(&resolved_workspace).ok())
                                .map(normalize_relative_path)
                                .unwrap_or_else(|| relative.clone());
                            if gitignore.is_path_or_ancestor_ignored(&canonical_rel, is_dir) {
                                ignored_entries.record(&canonical_rel, is_dir);
                                continue;
                            }
                        }

                        if !entries.contains_key(&relative) && entries.len() >= MAX_GLOB_MATCHES {
                            scan_truncated = true;
                            break 'workspaces;
                        }
                        entries.entry(relative).or_insert((is_dir, mtime));
                    }
                }

                let mut ordered: Vec<(String, bool, Option<SystemTime>)> = entries
                    .into_iter()
                    .map(|(path, (is_dir, mtime))| (path, is_dir, mtime))
                    .collect();
                if sort_by == "mtime" {
                    ordered.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                }

                let total_matches = ordered.len();
                let mut paths = Vec::new();
                let mut display_lines = Vec::new();
                let mut approx_bytes = 0usize;
                let mut hit_byte_cap = false;

                for (path, is_dir, _) in ordered.into_iter().skip(offset).take(limit) {
                    let display = if is_dir {
                        format!("{path}/")
                    } else {
                        path.clone()
                    };
                    let entry_bytes = display.len() + 2;
                    if !paths.is_empty() && approx_bytes.saturating_add(entry_bytes) > MAX_SEARCH_OUTPUT_BYTES {
                        hit_byte_cap = true;
                        break;
                    }
                    approx_bytes = approx_bytes.saturating_add(entry_bytes);
                    paths.push(path);
                    display_lines.push(display);
                }

                let next_offset = offset.saturating_add(paths.len());
                let has_more = next_offset < total_matches;
                let truncated = has_more || hit_byte_cap;
                let output = SearchFileOutput {
                    paths,
                    total_matches,
                    truncated,
                    next_offset: has_more.then_some(next_offset),
                    scan_truncated,
                    ignored_entries: ignored_entries.count(),
                };
                let presentation =
                    format_search_file_presentation(&display_lines, &output, &ignored_entries);

                Ok(ToolOutput {
                    model_output: Some(presentation),
                    ..ToolOutput::new(output)
                })
            });
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err("search_file cancelled".into()),
                result = worker => result.map_err(|err| -> BoxError { err.into() })?,
            }
        })
        .await
    }
}

/// What one brace-free pattern says about where to look.
struct PatternScope {
    /// A bare name matches at any depth, like the `glob` filter of `search_content`.
    /// `*` stays the listing of the workspace root.
    any_depth: bool,
    /// The last segment spells out a name or a dotfile, so an ignored entry it matches
    /// was asked for.
    names_entry: bool,
    /// The pattern goes through a dot directory such as `.git/`.
    names_dot_dir: bool,
}

impl PatternScope {
    fn new(pattern: &str) -> Self {
        let pattern = pattern.trim();
        let bare = is_bare_name_pattern(pattern);
        let name = pattern
            .trim_end_matches(['/', '\\'])
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default();
        Self {
            any_depth: bare && pattern != "*",
            names_entry: name.starts_with('.')
                || !has_glob_metacharacters(std::ffi::OsStr::new(name)),
            names_dot_dir: !bare && pattern_mentions_dot_dir(pattern),
        }
    }
}

fn glob_match_options() -> MatchOptions {
    MatchOptions {
        case_sensitive: !cfg!(windows),
        require_literal_separator: true,
        require_literal_leading_dot: false,
    }
}

async fn resolve_glob_pattern(
    workspace: &Path,
    pattern: &str,
) -> Result<(PathBuf, String, bool), BoxError> {
    if pattern.trim().is_empty() {
        return Err(format!(
            "Glob pattern must not be empty (workspace: {})",
            workspace.display()
        )
        .into());
    }

    let resolved_workspace = resolve_workspace_path(workspace).await?;
    let requested_pattern = Path::new(pattern);
    let absolute_pattern = workspace.join(requested_pattern);
    let literal_prefix = literal_glob_prefix(&absolute_pattern);

    if !path_contains_parent_reference(requested_pattern) {
        ensure_path_in_workspace_namespace(workspace, &resolved_workspace, &literal_prefix)?;

        return Ok((
            resolved_workspace,
            absolute_pattern.to_string_lossy().into_owned(),
            false,
        ));
    }

    let (existing_ancestor, _) = nearest_existing_ancestor(&literal_prefix).await?;
    let resolved_ancestor = tokio::fs::canonicalize(&existing_ancestor)
        .await
        .map_err(|err| {
            format!(
                "Failed to resolve glob path (workspace: {}, requested_pattern: {}, literal_prefix: {}, existing_ancestor: {}): {err}",
                workspace.display(),
                pattern,
                literal_prefix.display(),
                existing_ancestor.display()
            )
        })?;

    ensure_path_in_workspace(&resolved_workspace, &resolved_ancestor)?;

    Ok((
        resolved_workspace,
        absolute_pattern.to_string_lossy().into_owned(),
        true,
    ))
}

fn literal_glob_prefix(pattern: &Path) -> PathBuf {
    let mut prefix = PathBuf::new();

    for component in pattern.components() {
        match component {
            Component::Prefix(value) => prefix.push(value.as_os_str()),
            Component::RootDir => prefix.push(component.as_os_str()),
            Component::CurDir | Component::ParentDir => prefix.push(component.as_os_str()),
            Component::Normal(value) => {
                if has_glob_metacharacters(value) {
                    break;
                }
                prefix.push(value);
            }
        }
    }

    if prefix.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        prefix
    }
}

fn has_glob_metacharacters(component: &std::ffi::OsStr) -> bool {
    let component = component.to_string_lossy();
    component.contains('*')
        || component.contains('?')
        || component.contains('[')
        || component.contains(']')
        || component.contains('{')
        || component.contains('}')
}

/// Strips the workspace prefix without touching the filesystem. Returns `None`
/// when only the canonicalized path can be related to the workspace.
fn relative_match_path(path: &Path, workspace: &Path, resolved_workspace: &Path) -> Option<String> {
    if let Ok(relative) = path.strip_prefix(workspace) {
        return Some(normalize_relative_path(relative));
    }

    path.strip_prefix(resolved_workspace)
        .ok()
        .map(normalize_relative_path)
}

fn workspace_relative_glob_pattern(
    pattern: &str,
    workspace: &Path,
    resolved_workspace: &Path,
) -> Option<String> {
    let path = Path::new(pattern);
    let raw_rel = path
        .strip_prefix(workspace)
        .or_else(|_| path.strip_prefix(resolved_workspace))
        .ok()?;
    let rel = normalize_relative_path(raw_rel);
    let rel = rel.strip_prefix("./").unwrap_or(&rel);
    if rel.is_empty() || rel == "." {
        return None;
    }
    let trailing_slash = pattern.ends_with('/') || pattern.ends_with('\\');
    if trailing_slash && !rel.ends_with('/') {
        Some(format!("{rel}/"))
    } else {
        Some(rel.to_string())
    }
}

/// Returns the longest literal directory prefix before the final segment or first glob metacharacter.
fn literal_relative_dir_prefix(rel_pattern: &str) -> String {
    let parts: Vec<&str> = rel_pattern.split('/').collect();
    if parts.len() <= 1 {
        return String::new();
    }
    let mut prefix = Vec::new();
    for segment in &parts[..parts.len() - 1] {
        if segment.is_empty()
            || *segment == "."
            || *segment == ".."
            || has_glob_metacharacters(std::ffi::OsStr::new(segment))
        {
            break;
        }
        prefix.push(*segment);
    }
    prefix.join("/")
}

fn format_search_file_presentation(
    display_lines: &[String],
    output: &SearchFileOutput,
    ignored: &IgnoredEntries,
) -> ToolPresentation {
    if display_lines.is_empty() {
        let mut text = if output.total_matches > 0 {
            format!("Offset is past the {} matches.", output.total_matches)
        } else {
            "No matching paths found.".to_string()
        };
        if output.scan_truncated {
            text.push_str("\n[scan cap reached; narrow the pattern]");
        }
        if let Some(note) = ignored.note() {
            text.push_str(&format!("\n[{note}]"));
        }
        return ToolPresentation {
            text,
            media: Vec::new(),
        };
    }

    let mut text = display_lines.join("\n");
    let mut footer = format!(
        "\n[showing {} of {} matches",
        display_lines.len(),
        output.total_matches
    );
    if output.scan_truncated {
        footer.push_str("+, scan cap reached");
    }
    if let Some(next_offset) = output.next_offset {
        footer.push_str(&format!("; pass offset={next_offset} for next page"));
    }
    footer.push(']');
    text.push_str(&footer);

    ToolPresentation {
        text,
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
                .join(format!("anda-fs-glob-test-{:016x}", rand::random::<u64>()));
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

    fn mock_ctx_with_workspaces(workspace: &Path, workspaces: &[&Path]) -> BaseCtx {
        let mut ctx = mock_ctx();
        ctx.meta.extra.insert(
            "workspace".to_string(),
            json!(workspace.to_string_lossy().to_string()),
        );
        ctx.meta.extra.insert(
            "workspaces".to_string(),
            json!(
                workspaces
                    .iter()
                    .map(|workspace| workspace.to_string_lossy().to_string())
                    .collect::<Vec<_>>()
            ),
        );
        ctx
    }

    fn glob_tool(workspace: &Path) -> SearchFileTool {
        SearchFileTool::new(workspace.to_path_buf())
    }

    struct RewritingSearchHook;

    #[async_trait::async_trait]
    impl ToolHook<SearchFileArgs, SearchFileOutput> for RewritingSearchHook {
        async fn before_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut args: SearchFileArgs,
        ) -> Result<SearchFileArgs, BoxError> {
            args.pattern = "src/*.rs".to_string();
            args.limit = 1;
            Ok(args)
        }

        async fn after_tool_call(
            &self,
            _ctx: &BaseCtx,
            mut output: ToolOutput<SearchFileOutput>,
        ) -> Result<ToolOutput<SearchFileOutput>, BoxError> {
            output.output.paths.push("hook-added.rs".to_string());
            Ok(output)
        }
    }

    #[tokio::test]
    async fn metadata_hooks_empty_patterns_and_parent_paths_are_covered() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(workspace.join("src"))
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/a.rs"), "a")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/b.rs"), "b")
            .await
            .unwrap();

        let tool = glob_tool(&workspace).with_description("custom search".to_string());
        assert_eq!(tool.name(), SearchFileTool::NAME);
        assert_eq!(tool.description(), "custom search");
        let definition = tool.definition();
        assert_eq!(definition.name, SearchFileTool::NAME);
        assert_eq!(definition.strict, Some(true));
        assert_eq!(
            definition.parameters["required"],
            json!(["pattern", "limit", "offset", "include_ignored", "sort_by"])
        );

        let empty_err = tool
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "   ".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap_err();
        assert!(
            empty_err
                .to_string()
                .contains("Glob pattern must not be empty")
        );

        let parent_result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "src/../src/*.rs".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(
            parent_result.output.paths,
            ["src/../src/a.rs", "src/../src/b.rs"]
        );
        assert_eq!(parent_result.output.total_matches, 2);

        let ctx = mock_ctx();
        ctx.set_state(SearchFileHook::new(Arc::new(RewritingSearchHook)));
        let hooked = glob_tool(&workspace)
            .call(
                ctx,
                SearchFileArgs {
                    pattern: "ignored/*.txt".to_string(),
                    limit: 100,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(hooked.output.total_matches, 2);
        assert_eq!(hooked.output.paths, ["src/a.rs", "hook-added.rs"]);
    }

    #[tokio::test]
    async fn supports_brace_expansion_gitignore_and_pagination() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(workspace.join("src"))
            .await
            .unwrap();
        tokio::fs::create_dir_all(workspace.join("target"))
            .await
            .unwrap();
        tokio::fs::write(workspace.join(".gitignore"), "target/\n")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/a.rs"), "a")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/b.toml"), "b")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/c.txt"), "c")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("target/ignored.rs"), "x")
            .await
            .unwrap();

        let res = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "**/*.{rs,toml}".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(res.output.paths, ["src/a.rs", "src/b.toml"]);
        assert_eq!(res.output.total_matches, 2);
        assert!(!res.output.truncated);

        // Ignored entries appear when explicitly requested.
        let all = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "**/*.rs".to_string(),
                    include_ignored: true,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(all.output.paths, ["src/a.rs", "target/ignored.rs"]);

        // Pagination via offset + limit.
        let page1 = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "src/*".to_string(),
                    limit: 2,
                    offset: 0,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(page1.output.paths, ["src/a.rs", "src/b.toml"]);
        assert!(page1.output.truncated);
        assert_eq!(page1.output.next_offset, Some(2));

        let page2 = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "src/*".to_string(),
                    limit: 2,
                    offset: 2,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(page2.output.paths, ["src/c.txt"]);
        assert!(!page2.output.truncated);
        assert_eq!(page2.output.next_offset, None);

        // Nested `.gitignore` rules and `/**/` zero-subdirectory expansion both work.
        tokio::fs::create_dir_all(workspace.join("pkg/dist"))
            .await
            .unwrap();
        tokio::fs::write(workspace.join("pkg/.gitignore"), "dist/\n")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("pkg/index.ts"), "export {};")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("pkg/dist/bundle.ts"), "ignored")
            .await
            .unwrap();
        let ts = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "pkg/**/*.{ts,tsx}".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(ts.output.paths, ["pkg/index.ts"]);
    }

    #[tokio::test]
    async fn searches_meta_extra_workspaces_only_inside_the_configured_workspace() {
        let temp_dir = TestTempDir::new().await;
        let home_workspace = temp_dir.path().join("home");
        // Nested under the configured workspace: a legitimate narrowing request.
        let nested_workspace = home_workspace.join("nested");
        // Siblings of the configured workspace: requesting these would be an escape.
        let runtime_workspace = temp_dir.path().join("runtime");
        let extra_workspace = temp_dir.path().join("extra");
        for dir in [
            &runtime_workspace,
            &extra_workspace,
            &home_workspace,
            &nested_workspace,
        ] {
            tokio::fs::create_dir_all(dir.join("src")).await.unwrap();
        }
        tokio::fs::write(runtime_workspace.join("src/runtime.rs"), "runtime")
            .await
            .unwrap();
        tokio::fs::write(extra_workspace.join("src/extra.rs"), "extra")
            .await
            .unwrap();
        tokio::fs::write(home_workspace.join("src/home.rs"), "home")
            .await
            .unwrap();
        tokio::fs::write(nested_workspace.join("src/nested.rs"), "nested")
            .await
            .unwrap();

        // Requested roots outside the configured workspace are ignored, so neither
        // `runtime.rs` nor `extra.rs` is reachable.
        let result = glob_tool(&home_workspace)
            .call(
                mock_ctx_with_workspaces(&runtime_workspace, &[&extra_workspace]),
                SearchFileArgs {
                    pattern: "src/*.rs".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.paths, ["src/home.rs"]);
        assert_eq!(result.output.total_matches, 1);

        // A request nested inside the configured workspace is honored and takes priority.
        let result = glob_tool(&home_workspace)
            .call(
                mock_ctx_with_workspaces(&nested_workspace, &[]),
                SearchFileArgs {
                    pattern: "src/*.rs".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.paths, ["src/home.rs", "src/nested.rs"]);
    }

    #[tokio::test]
    async fn matches_requested_paths() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(workspace.join("src"))
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/lib.rs"), "pub fn lib() {}")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("src/main.rs"), "fn main() {}")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("README.md"), "# anda")
            .await
            .unwrap();

        let result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "src/*.rs".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.paths, ["src/lib.rs", "src/main.rs"]);
        assert_eq!(result.output.total_matches, 2);
    }

    #[tokio::test]
    async fn applies_limit_after_sorting_matches() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(workspace.join("logs"))
            .await
            .unwrap();
        tokio::fs::write(workspace.join("logs/c.txt"), "c")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("logs/a.txt"), "a")
            .await
            .unwrap();
        tokio::fs::write(workspace.join("logs/b.txt"), "b")
            .await
            .unwrap();

        let result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "logs/*.txt".to_string(),
                    limit: 2,
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.paths, ["logs/a.txt", "logs/b.txt"]);
        assert_eq!(result.output.total_matches, 3);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn matches_files_from_a_symlinked_workspace_root() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let workspace_link = temp_dir.path().join("workspace-link");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(workspace.join("notes.txt"), "hello")
            .await
            .unwrap();
        symlink(&workspace, &workspace_link).unwrap();

        let result = glob_tool(&workspace_link)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "*.txt".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.output.paths, ["notes.txt"]);
        assert_eq!(result.output.total_matches, 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn skips_file_symlink_escaping_workspace() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("secret.txt");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::write(&external, "secret").await.unwrap();
        symlink(&external, workspace.join("secret-link.txt")).unwrap();

        let result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "*.txt".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        // The symlink resolves outside the workspace, so it must not be listed.
        assert!(result.output.paths.is_empty());
        assert_eq!(result.output.total_matches, 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn skips_files_through_symbolic_linked_directory_escaping_workspace() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("external");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::create_dir_all(&external).await.unwrap();
        tokio::fs::write(external.join("secret.txt"), "secret")
            .await
            .unwrap();
        symlink(&external, workspace.join("escape")).unwrap();

        let result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "escape/*.txt".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();

        // A workspace-internal directory symlink pointing outside must not let
        // the search enumerate external filenames.
        assert!(result.output.paths.is_empty());
        assert_eq!(result.output.total_matches, 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dangling_symlinks_do_not_fail_the_scan() {
        use std::os::unix::fs::symlink;

        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        tokio::fs::create_dir_all(workspace.join("sub"))
            .await
            .unwrap();
        tokio::fs::write(workspace.join("real.txt"), "ok")
            .await
            .unwrap();
        symlink(
            temp_dir.path().join("does-not-exist"),
            workspace.join("broken.txt"),
        )
        .unwrap();

        // Plain patterns list dangling symlinks instead of failing the whole search.
        let result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "*.txt".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(result.output.paths, ["broken.txt", "real.txt"]);
        assert!(!result.output.scan_truncated);

        // Parent-traversal patterns verify targets, so the dangling entry is skipped.
        let result = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "sub/../*.txt".to_string(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(result.output.paths, ["sub/../real.txt"]);
    }

    #[tokio::test]
    async fn rejects_absolute_pattern_outside_workspace() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("external");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::create_dir_all(&external).await.unwrap();
        tokio::fs::write(external.join("secret.txt"), "secret")
            .await
            .unwrap();

        let err = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: external.join("*.txt").to_string_lossy().into_owned(),
                    ..Default::default()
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
    async fn rejects_parent_dir_pattern_escape_outside_workspace() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().join("workspace");
        let external = temp_dir.path().join("external");
        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::create_dir_all(&external).await.unwrap();
        tokio::fs::write(external.join("secret.txt"), "secret")
            .await
            .unwrap();

        let err = glob_tool(&workspace)
            .call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: "../external/*.txt".to_string(),
                    ..Default::default()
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
    async fn bare_names_match_at_any_depth_and_paths_stay_anchored() {
        let temp_dir = TestTempDir::new().await;
        let workspace = temp_dir.path().to_path_buf();
        for (path, text) in [
            (".gitignore", "target/\ndist/**\n.env\n*.log\n"),
            (".env", "x"),
            ("top.rs", "x"),
            ("run.log", "x"),
            ("src/deep/a.rs", "x"),
            ("target/gen.rs", "x"),
            ("dist/gen.rs", "x"),
        ] {
            let path = workspace.join(path);
            tokio::fs::create_dir_all(path.parent().unwrap())
                .await
                .unwrap();
            tokio::fs::write(path, text).await.unwrap();
        }
        let tool = glob_tool(&workspace);
        let search = async |pattern: &str| {
            tool.call(
                mock_ctx(),
                SearchFileArgs {
                    pattern: pattern.into(),
                    ..Default::default()
                },
                Vec::new(),
            )
            .await
            .unwrap()
        };

        for (pattern, expected) in [
            ("*.rs", vec!["src/deep/a.rs", "top.rs"]),
            ("a.rs", vec!["src/deep/a.rs"]),
            ("{a,top}.rs", vec!["src/deep/a.rs", "top.rs"]),
            ("./*.rs", vec!["top.rs"]),
            ("src/*.rs", vec![]),
            ("*", vec![".gitignore", "src", "top.rs"]),
            // A spelled-out name or directory is what the caller asked for.
            (".env", vec![".env"]),
            ("run.log", vec!["run.log"]),
            ("target/*.rs", vec!["target/gen.rs"]),
            ("dist/*.rs", vec!["dist/gen.rs"]),
        ] {
            assert_eq!(search(pattern).await.output.paths, expected, "{pattern}");
        }

        let none = search("*.log").await;
        assert!(none.output.paths.is_empty());
        let text = none.model_output.unwrap().text;
        assert!(
            text.contains("run.log") && text.contains("target/"),
            "{text}"
        );
        // Nothing below the searched depth was hidden by the ignored directory.
        assert_eq!(search("./*.md").await.output.ignored_entries, 0);
    }
}
